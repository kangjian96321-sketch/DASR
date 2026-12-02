"""One fixed test subset shared by Clean and every attack, including AutoAttack."""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader, SequentialSampler, Subset

POLICY = "shared_class_balanced_test_subset_v1_20261120"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def dataset_identity(dataset, dataset_name):
    """Order identity independent of model, training seed, and installation path."""
    from .common import dataset_target
    labels = [dataset_target(dataset, i) for i in range(len(dataset))]
    identity = dict(dataset=dataset_name, size=len(dataset), labels_sha256=digest(labels))
    samples = getattr(dataset, "samples", None)
    if samples is not None:
        root = getattr(dataset, "root", None)
        ordered = []
        for filename, label in samples:
            path = Path(filename)
            if root is not None:
                try:
                    path = path.relative_to(root)
                except ValueError as error:
                    raise ValueError("Test image lies outside the dataset root") from error
            ordered.append((path.as_posix(), int(label)))
        identity["ordered_samples_sha256"] = digest(ordered)
    data = getattr(dataset, "data", None)
    if isinstance(data, np.ndarray):
        identity["image_array_sha256"] = hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()
    # Nested subsets retain their source mapping as well as their label order.
    if isinstance(dataset, Subset):
        identity["parent_identity"], _ = dataset_identity(dataset.dataset, dataset_name)
        identity["parent_indices"] = list(map(int, dataset.indices))
    return identity, labels


class SharedTestSubset(Subset):
    def __init__(self, dataset, indices, manifest, labels):
        super().__init__(dataset, indices)
        self.test_subset_manifest = manifest
        self.targets = [labels[i] for i in indices]
        self.transform = getattr(dataset, "transform", None)
        if getattr(dataset, "samples", None) is not None:
            self.samples = [dataset.samples[i] for i in indices]
            self.root = getattr(dataset, "root", None)


def subset_manifest(loader):
    return getattr(loader.dataset, "test_subset_manifest", None)


def original_test_ids(dataset, positions):
    """Map feature-collector positions to original full-test-set indices."""
    manifest = getattr(dataset, "test_subset_manifest", None)
    if manifest is None:
        return list(map(int, positions))
    return [manifest["indices"][int(i)] for i in positions]


def make_shared_test_loader(loader, cfg):
    """Build once, before the condition loop; never touch train/validation loaders."""
    from .common import class_balanced_indices
    if cfg.test_samples < 0:
        raise ValueError("--test-samples must be nonnegative (0 = full test set)")
    if subset_manifest(loader) is not None:
        old = subset_manifest(loader)
        if old["requested_samples"] != cfg.test_samples or old["subset_seed"] != cfg.test_subset_seed:
            raise ValueError("Do not resample an already prepared test loader; start from the full test loader")
        return loader
    if not isinstance(loader.sampler, SequentialSampler) or loader.drop_last:
        raise ValueError("Shared testing requires a sequential loader without drop_last")
    dataset = loader.dataset
    total = len(dataset)
    if total < 1:
        raise ValueError("The full test dataset is empty")
    identity, labels = dataset_identity(dataset, cfg.dataset)
    count = total if cfg.test_samples == 0 else min(cfg.test_samples, total)
    # Honor an explicitly requested diagnostic limit equally for every condition,
    # including AA. Formal runs leave this training/validation debug flag unset.
    diagnostic_limit = getattr(cfg, "max_eval_batches", None)
    if diagnostic_limit is not None:
        if diagnostic_limit < 1 or loader.batch_size is None:
            raise ValueError("Invalid diagnostic batch limit or test batch size")
        count = min(count, diagnostic_limit * loader.batch_size)
    source_file = getattr(cfg, "test_subset_file", None)
    if source_file:
        saved = json.loads(Path(source_file).read_text(encoding="utf-8-sig"))
        if saved.get("policy") != POLICY or saved.get("dataset_identity") != identity:
            raise ValueError("Saved test subset belongs to a different dataset/order or policy")
        indices = saved.get("indices")
        if not isinstance(indices, list) or any(type(i) is not int for i in indices):
            raise ValueError("Saved test indices must be a list of integers")
        if len(indices) != count or len(set(indices)) != count or any(i < 0 or i >= total for i in indices):
            raise ValueError("Saved test subset size/indices do not match --test-samples and the full dataset")
        expected = digest(dict(dataset_identity=identity, indices=indices))
        if saved.get("subset_sha256") != expected:
            raise ValueError("Saved test subset checksum is inconsistent")
        origin = "imported_manifest"
    else:
        indices = (list(range(total)) if count == total else
                   class_balanced_indices(dataset, count, cfg.num_classes, cfg.test_subset_seed))
        origin = "full_test_set" if count == total else "class_balanced_subset"
    manifest = dict(policy=POLICY, dataset_identity=identity, full_test_size=total,
                    requested_samples=cfg.test_samples, effective_samples=count,
                    subset_seed=cfg.test_subset_seed, selection=origin,
                    diagnostic_max_eval_batches=diagnostic_limit,
                    class_counts={str(k): v for k, v in sorted(Counter(labels[i] for i in indices).items())},
                    indices=indices, index_space="original full test dataset (zero-based)",
                    subset_sha256=digest(dict(dataset_identity=identity, indices=indices)))
    if source_file:
        manifest["imported_from"] = str(Path(source_file).resolve())
        manifest["source_subset_seed"] = saved.get("subset_seed")
    selected = SharedTestSubset(dataset, indices, manifest, labels)
    options = dict(batch_size=loader.batch_size, shuffle=False, drop_last=False,
                   num_workers=loader.num_workers, collate_fn=loader.collate_fn,
                   pin_memory=loader.pin_memory, timeout=loader.timeout,
                   worker_init_fn=loader.worker_init_fn, generator=loader.generator,
                   persistent_workers=loader.persistent_workers)
    if loader.num_workers:
        options["prefetch_factor"] = loader.prefetch_factor
        if loader.multiprocessing_context is not None:
            options["multiprocessing_context"] = loader.multiprocessing_context
    if getattr(loader, "pin_memory_device", ""):
        options["pin_memory_device"] = loader.pin_memory_device
    return DataLoader(selected, **options)


def save_test_subset(loader, directory):
    from .common import save_json
    manifest = subset_manifest(loader)
    if manifest is None:
        raise ValueError("Test subset has not been prepared")
    save_json(Path(directory) / "test_subset.json", manifest)


def prepare_test_loaders(loaders, cfg, *, save=True):
    """Copy only the bundle shell; training and validation objects stay identical."""
    result = copy.copy(loaders)
    result.test = make_shared_test_loader(loaders.test, cfg)
    if save:
        save_test_subset(result.test, cfg.run_dir)
    return result
