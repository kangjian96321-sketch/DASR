"""Optional unified entry: native training or separate completed-model testing."""
import argparse
import runpy
import sys
from pathlib import Path

METHODS = ("dasr", "sseat", "crt", "trades", "mart", "derpp", "gsa", "joint")


def training_entry(method, sequence):
    if sequence == "reverse":
        return f"train_{'DASR' if method == 'dasr' else method}_clean_linf_l2_patch.py"
    if method == "dasr":
        return "train_DASR.py"
    if method in ("sseat", "crt"):
        return f"train_{method}_dasr_aligned.py"
    return f"train_{method}_clean_patch_l2_linf.py"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "test":
        from evaluate_attacks import main as evaluate
        return evaluate(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "test"])
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--sequence", choices=["forward", "reverse"], default="forward")
    args, extra = parser.parse_known_args(argv)
    if "--" in extra:
        extra.remove("--")
    path = Path(__file__).parent / training_entry(args.method, args.sequence)
    previous = sys.argv
    try:
        sys.argv = [str(path), *extra]
        runpy.run_path(str(path), run_name="__main__")
    finally:
        sys.argv = previous
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
