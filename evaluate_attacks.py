"""Evaluate the original final selected best, writing to a separate directory."""
from __future__ import annotations

import argparse
import csv
import io
import json
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path

import torch

from dasr_aligned import common
from dasr_aligned.attack_config import (
    add_attack_arguments, apply_attack_arguments, for_test, evaluation_protocol,
)
from dasr_aligned.checkpoint_evaluation import (
    METHODS, read_json, sha256_file, digest_json, identify_method, selected_checkpoint,
    verify_split, check_output_path, atomic_json, atomic_text, state_digest,
)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--expect-method", choices=METHODS)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--autoattack-samples", type=int, default=None,
                        help="Legacy AA-only count; shared final tests use --test-samples instead.")
    parser.add_argument("--autoattack-batch-size", type=int, default=None)
    parser.add_argument("--evaluation-seed", type=int, default=None)
    parser.add_argument("--autoattack-subset-seed", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--progress-every", type=int, default=20)
    add_attack_arguments(parser, training=False)
    # Compatibility with the earlier standalone test commands.
    parser.add_argument("--pgd-test-steps", type=int, default=None)
    parser.add_argument("--patch-test-steps", "--patch-steps", type=int, default=None)
    parser.add_argument("--patch-test-size", "--patch-size", type=int, default=None)
    parser.add_argument("--patch-test-alpha", "--patch-alpha", type=float, default=None)
    parser.add_argument("--patch-only", action="store_true")
    parser.add_argument("--include-patch", action="store_true")
    return parser


def load_evaluation_config(args):
    raw = read_json(args.run_dir / "config.json")
    required = {"method", "dataset", "backbone", "data_root", "seed", "split_seed",
                "evaluation_seed", "val_size", "selection_probe_size", "batch_size",
                "workers", "device", "task_sequence", "task_epochs", "max_eval_batches",
                "eval_attack_steps", "linf_eps", "linf_alpha", "l2_eps", "l2_alpha", "patch_size"}
    if raw.get("backbone") == "wrn":
        required.update(("depth", "widen_factor", "dropout"))
    if required - raw.keys():
        raise ValueError("Saved configuration is incomplete: " + ", ".join(sorted(required - raw.keys())))
    if raw["max_eval_batches"] is not None:
        raise ValueError("The saved run is a batch-limited diagnostic, not a complete experiment")
    method = identify_method(raw["method"])
    if args.expect_method and method != args.expect_method:
        raise ValueError(f"Expected {args.expect_method}, found {method}")
    known = {f.name for f in fields(common.ExperimentConfig)}
    values = {k: v for k, v in raw.items() if k in known}
    values["task_sequence"] = tuple(values["task_sequence"])
    cfg = common.ExperimentConfig(**values)
    # A new independent test starts with saved base budgets, 50 steps and no AA.
    # Saved training/validation fields remain intact; test overrides are explicit.
    cfg.test_attack_overrides = {}
    cfg.plot_final_features = False
    data_root = args.data_root or Path(raw["data_root"])
    if not data_root.is_absolute():
        data_root = (Path.cwd() if args.data_root else Path(__file__).parent) / data_root
    cfg.data_root = str(data_root.resolve())
    if not data_root.is_dir():
        raise FileNotFoundError(f"Data root not found: {data_root}; supply --data-root")
    for name in ("device", "workers", "autoattack_samples", "autoattack_batch_size",
                 "evaluation_seed", "autoattack_subset_seed"):
        if getattr(args, name) is not None:
            setattr(cfg, name, getattr(args, name))
    if cfg.workers < 0 or cfg.batch_size < 1 or cfg.autoattack_samples < 0 or cfg.autoattack_batch_size < 1:
        raise ValueError("Invalid workers/batch size/AutoAttack sample count")
    if args.progress_every < 1:
        raise ValueError("--progress-every must be positive")
    if args.pgd_test_steps is not None:
        for name in ("test_pgd_steps", "test_pgd_l2_steps"):
            if getattr(args, name) is not None:
                raise ValueError("Do not mix --pgd-test-steps with per-PGD step overrides")
            setattr(args, name, args.pgd_test_steps)
    for suffix in ("steps", "size", "alpha"):
        value = getattr(args, "patch_test_" + suffix)
        if value is not None:
            name = "test_patch_" + suffix
            if getattr(args, name) is not None:
                raise ValueError("Duplicate Patch parameter aliases")
            setattr(args, name, value)
    if args.patch_only:
        if args.enable_autoattack or (args.test_attacks and args.test_attacks != ["patch"]):
            raise ValueError("--patch-only conflicts with other test conditions")
        args.test_attacks = ["patch"]
    elif args.include_patch and args.test_attacks is not None and "patch" not in args.test_attacks:
        args.test_attacks.append("patch")
    apply_attack_arguments(cfg, args, training=False)
    return raw, cfg, method


class ProgressLoader:
    def __init__(self, loader, condition, every):
        self.loader, self.condition, self.every = loader, condition, every
    def __getattr__(self, name):
        return getattr(self.loader, name)
    def __iter__(self):
        for i, batch in enumerate(self.loader):
            yield batch
            if (i + 1) % self.every == 0 or i + 1 == len(self.loader):
                print(f"[{self.condition}] batch {i + 1}/{len(self.loader)}", flush=True)


def run(args):
    run_dir = args.run_dir.resolve()
    args.run_dir = run_dir
    raw, base_cfg, method = load_evaluation_config(args)
    state, selected = selected_checkpoint(run_dir, raw, method)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = (args.output_dir.resolve() if args.output_dir else
              run_dir.with_name(run_dir.name + "_retest_" + stamp))
    check_output_path(output, run_dir, Path(__file__).parent)
    # AA writes its own logs/subset indices through cfg.run_dir: redirect all of them.
    base_cfg.run_directory = str(output)
    cfg = for_test(base_cfg)
    common.set_seed(cfg.seed)
    model = common.make_backbone(cfg)
    model.load_state_dict(state, strict=True)
    del state
    from dasr_aligned.test_subset import prepare_test_loaders, subset_manifest, save_test_subset
    source_hashes = {str(p.relative_to(Path(__file__).parent)).replace("\\", "/"): sha256_file(p)
                     for p in [Path(__file__), Path(common.__file__),
                               Path(__file__).parent / "dasr_aligned/attack_config.py",
                               Path(__file__).parent / "dasr_aligned/test_subset.py",
                               Path(__file__).parent / "my_functions/adversary_tools.py"]}
    protocol = dict(method=method, source_run=str(run_dir), selected_checkpoint=selected,
                    original_config=raw, attack_protocol=evaluation_protocol(cfg),
                    requested_methods=list(cfg.final_test_methods),
                    data_root=cfg.data_root, batch_size=cfg.batch_size, workers=cfg.workers,
                    device=cfg.device, evaluation_seed=cfg.evaluation_seed,
                    autoattack_samples=cfg.autoattack_samples,
                    autoattack_batch_size=cfg.autoattack_batch_size,
                    autoattack_subset_seed=cfg.autoattack_subset_seed,
                    code_sha256=source_hashes, torch=torch.__version__, cuda=torch.version.cuda)
    if args.dry_run:
        print(json.dumps(dict(dry_run=True, output_directory=str(output), **protocol), indent=2))
        return 0
    device = torch.device(cfg.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use a CUDA environment or --device cpu")
    model.to(device)
    common.prepare_final_evaluation(model, device)
    loaders = common.build_dataloaders(cfg)
    protocol["data_check"] = verify_split(run_dir, loaders)
    expected = {"cifar10": 10000, "cifar100": 10000, "imagenette": 3925, "tiny_imagenet": 10000}[cfg.dataset]
    if len(loaders.test.dataset) != expected:
        raise ValueError(f"Expected {expected} test images; found {len(loaders.test.dataset)}")
    loaders = prepare_test_loaders(loaders, cfg, save=False)
    protocol["test_subset"] = subset_manifest(loaders.test)
    fingerprint = digest_json(protocol)
    result_path = output / "attack_results.json"
    if output.exists():
        if not args.resume or not result_path.is_file():
            raise FileExistsError("Use a new independent output directory, or --resume with identical settings")
        report = read_json(result_path)
        if report.get("fingerprint") != fingerprint:
            raise ValueError("Saved independent results have different checkpoint/settings/environment")
    else:
        if args.resume:
            raise FileNotFoundError("No independent results to resume")
        output.mkdir(parents=True, exist_ok=False)
        report = dict(fingerprint=fingerprint, protocol=protocol, results={}, complete=False)
    save_test_subset(loaders.test, output)
    results = report["results"]
    def save():
        atomic_json(result_path, report)
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(["method", "dataset", "backbone", "attack", "accuracy_percent", "test_samples", "subset_sha256", "attack_parameters"])
        for attack, accuracy in results.items():
            writer.writerow([method, cfg.dataset, cfg.backbone, attack, accuracy,
                             len(loaders.test.dataset), protocol["test_subset"]["subset_sha256"],
                             json.dumps(protocol["attack_protocol"]["attacks"][attack], sort_keys=True)])
        atomic_text(output / "attack_results.csv", buffer.getvalue())
    save()
    print(f"Selected checkpoint: {selected['path']}\nIndependent results: {output}", flush=True)
    print(f"Shared test subset: {len(loaders.test.dataset)}/{expected}; indices: {output / 'test_subset.json'}", flush=True)
    # Match persistent-worker initialization of the native clean-first final pass.
    if loaders.test.num_workers and loaders.test.persistent_workers:
        with common.isolated_random_seed(cfg.evaluation_seed, device):
            iter(loaders.test)
    for attack in cfg.final_test_methods:
        if attack in results:
            continue
        parameters = protocol["attack_protocol"]["attacks"][attack]
        print(f"Testing {attack}: {parameters}", flush=True)
        if attack.startswith("autoattack"):
            results[attack] = common.evaluate_autoattack(model, loaders.test,
                parameters["norm"], parameters["eps"], cfg, device)
        else:
            results[attack] = common.evaluate_accuracy(model,
                ProgressLoader(loaders.test, attack, args.progress_every), attack, cfg, device)
        save()
        print(f"{attack}: {results[attack]:.4f}%", flush=True)
    if state_digest(model.state_dict()) != selected["model_state_sha256"]:
        raise RuntimeError("Model parameters/buffers changed during testing")
    report["complete"] = True
    save()
    print(f"Completed: {result_path}", flush=True)
    return 0


def main(argv=None):
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
