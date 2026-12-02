"""Strict read-only loading of the final selected checkpoint from DASR-main (3)."""
from pathlib import Path
import hashlib
import json
import os
METHODS = ("dasr", "sseat", "crt", "trades", "mart", "derpp", "gsa", "joint")

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()

def json_metadata(value):
    """Use the native JSON protocol representation (tuple and list are arrays).

    torch.save preserves tuples from dataclasses.asdict; comparison_config.json
    does not. Normalize representation only; do not drop settings or signatures.
    """
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))

def metadata_differences(checkpoint, manifest, path):
    if isinstance(checkpoint, dict) and isinstance(manifest, dict):
        differences = []
        for key in sorted(set(checkpoint) | set(manifest)):
            child = f"{path}.{key}"
            if key not in checkpoint:
                differences.append(f"{child}: missing in checkpoint; metadata={manifest[key]!r}")
            elif key not in manifest:
                differences.append(f"{child}: checkpoint={checkpoint[key]!r}; missing in metadata")
            else:
                differences.extend(metadata_differences(checkpoint[key], manifest[key], child))
        return differences
    if checkpoint != manifest:
        return [f"{path}: checkpoint={checkpoint!r}; metadata={manifest!r}"]
    return []

def verify_dasr_metadata(payload, meta):
    differences = []
    for name in ("identity", "settings"):
        left, right = payload.get(name), meta.get(name)
        if not isinstance(left, dict) or not left or not isinstance(right, dict) or not right:
            raise ValueError(f"DASR checkpoint/metadata must both contain a nonempty {name} object")
        differences.extend(metadata_differences(json_metadata(left), json_metadata(right), name))
    if differences:
        details = "\n  ".join(differences[:12])
        suffix = f"\n  ... and {len(differences) - 12} more differences" if len(differences) > 12 else ""
        raise ValueError("DASR checkpoint and comparison_config.json contain different values:\n  "
                         + details + suffix + "\nNo model/config file was modified; use matching files from the original run.")

def atomic_text(path, text):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)

def atomic_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")

def is_within(path, parent):
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False

def identify_method(name):
    name = str(name).lower()
    if name.startswith("dasr_") or name == "dasr":
        return "dasr"
    if name == "joint_mean":
        return "joint"
    if name in METHODS:
        return name
    raise ValueError(f"Unrecognized saved method: {name!r}")

def load_checkpoint(path):
    import torch
    # These are the user's own training checkpoints; some include optimizer
    # and NumPy RNG objects. Memory mapping avoids loading unused replay data.
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except RuntimeError as error:
        if "mmap" not in str(error).lower():
            raise
        return torch.load(path, map_location="cpu", weights_only=False)

def selected_checkpoint(run, raw, method):
    sequence = raw["task_sequence"]
    if not sequence or len(sequence) != len(set(sequence)):
        raise ValueError("Invalid saved task sequence")
    stage, task = len(sequence) - 1, sequence[-1]
    if method == "joint":
        if task != "joint":
            raise ValueError("Joint training must end in the joint phase")
        filename = "joint_best.pt"
    elif method in ("sseat", "crt"):
        filename = f"stage_{stage:02d}_{task}_best.pt"
    elif method == "dasr":
        filename = f"stage{stage}_{task}_selected.pt"
    else:
        filename = f"stage{stage}_{task}_best.pt"
    path = run / filename
    if not path.is_file():
        raise FileNotFoundError(f"Final-stage selected best is missing: {path}. "
                                "The addon never substitutes last/progress/earlier-stage weights.")
    payload = load_checkpoint(path)
    if not isinstance(payload, dict) or not isinstance(payload.get("model"), dict):
        raise ValueError("Selected checkpoint has no complete model state")
    if "epoch" not in payload:
        raise ValueError("Selected checkpoint has no selected-epoch record")
    if method == "dasr":
        if (payload.get("stage"), payload.get("task"), payload.get("completed")) != (stage, task, True):
            raise ValueError("DASR final stage is not complete")
        meta = read_json(run / "comparison_config.json")
        verify_dasr_metadata(payload, meta)
        if meta.get("status") != "experiment":
            raise ValueError("DASR run is not a real-data experiment")
        reference_cfg = meta["settings"]["config"]
    elif method in ("sseat", "crt"):
        if payload.get("task_index") != stage:
            raise ValueError("Checkpoint stage mismatch")
        expected_method = "regularized_crt" if method == "crt" else "sseat"
        if payload.get("extra", {}).get("method") != expected_method:
            raise ValueError("Checkpoint method mismatch")
        completed = load_checkpoint(run / "completed_stage.pt")
        if completed.get("stage") != stage:
            raise ValueError("Final stage has not completed")
        if state_digest(completed["model"]) != state_digest(payload["model"]):
            raise ValueError("Completed-stage model differs from the final selected best")
        del completed
        reference_cfg = raw
    else:
        meta = read_json(run / ("joint_config.json" if method == "joint" else "baseline_config.json"))
        if payload.get("signature") != meta.get("signature"):
            raise ValueError("Checkpoint/config signature mismatch")
        marker = read_json(run / "run_complete.json")
        if marker.get("training_complete") is not True or marker.get("training_signature") != meta["signature"]:
            raise ValueError("Final training completion has not been confirmed")
        if method == "joint":
            if payload.get("phase") != "joint":
                raise ValueError("Not a joint-phase best checkpoint")
        elif (payload.get("stage"), payload.get("task")) != (stage, task):
            raise ValueError("Not the final-stage best checkpoint")
        reference_cfg = meta["config"]
    # Check independently stored protocol fields, not just checkpoint filenames.
    keys = ("dataset", "seed", "batch_size", "split_seed", "evaluation_seed", "val_size",
            "linf_eps", "linf_alpha", "l2_eps", "l2_alpha", "eval_attack_steps", "task_sequence")
    if "patch_size" in raw:
        keys = (*keys, "patch_size")
    for key in keys:
        if reference_cfg.get(key) != raw[key]:
            raise ValueError(f"config.json disagrees with saved protocol: {key}")
    state = payload["model"]
    metadata = {"path": str(path), "sha256": sha256_file(path), "stage": stage,
                "task": task, "epoch_as_saved": payload["epoch"], "state_key": "model",
                "model_state_sha256": state_digest(state),
                "selection": "original selected best; no checkpoint reselection at the new test steps",
                "weights": "complete saved EMA-selected model, including BN buffers"}
    return state, metadata

def state_digest(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()

def verify_split(run, loaders):
    path = run / "data_split.json"
    if not path.is_file():
        # SSEAT/CRT do not save this file in DASR-main (3).
        return {"checked_saved_indices": False, "test_size": len(loaders.test.dataset)}
    saved = read_json(path)
    train = saved.get("train_indices", saved.get("train"))
    validation = saved.get("val_indices", saved.get("validation"))
    if train != loaders.train_indices or validation != loaders.val_indices:
        raise ValueError("Reconstructed data split differs from the original run")
    if saved.get("test_size", len(loaders.test.dataset)) != len(loaders.test.dataset):
        raise ValueError("Test-set size differs from the original run")
    return {"checked_saved_indices": True, "test_size": len(loaders.test.dataset),
            "data_split_sha256": sha256_file(path)}

def check_output_path(output, run, project):
    if is_within(output, run) or is_within(run, output) or output.resolve() == project.resolve():
        raise ValueError("Output must be a separate directory, not the run directory, its parent or a child")

