"""Separate training, validation/monitoring, and final-test attack settings.

Only numerical attack parameters are resolved here. No sampler, replay memory,
loss, checkpoint-selection rule, or attack randomization is changed.
"""
from __future__ import annotations

import copy
import math

TEST_ONLY_FIELDS = ("test_attack_steps", "test_attack_overrides", "test_evaluation_seed",
                    "test_samples", "test_subset_seed", "test_subset_file")
BASIC_TEST_METHODS = ("clean", "patch", "cw_l2", "pgd_l2", "pgd")
TEST_METHODS = (*BASIC_TEST_METHODS, "autoattack_l2", "autoattack")
PARAMETERS = {
    "pgd_l2": {"steps": int, "eps": float, "alpha": float},
    "pgd": {"steps": int, "eps": float, "alpha": float},
    "patch": {"steps": int, "size": int, "alpha": float},
    "cw_l2": {"steps": int, "c": float, "kappa": float, "lr": float, "bound_eps": float},
}
ATTACK_FLAGS = {"pgd_l2": "pgd-l2", "pgd": "pgd-linf", "patch": "patch", "cw_l2": "cw"}


def add_attack_arguments(parser, *, training=True):
    if training:
        parser.add_argument("--train-attack-steps", "--train-steps", type=int, default=10)
        parser.add_argument("--eval-attack-steps", "--validation-steps", "--val-steps",
                            type=int, default=50,
                            help="Validation AND historical monitoring iterations (default: 50).")
        parser.add_argument("--cw-eval-steps", type=int, default=None,
                            help="Legacy CW validation override; otherwise validation-steps.")
        for flag in ("l2-eps", "l2-alpha", "linf-eps", "linf-alpha"):
            parser.add_argument("--" + flag, type=float, default=None,
                                help="Base training budget/step size; evaluation inherits unless overridden.")
        parser.add_argument("--patch-size", type=int, default=None)
    parser.add_argument("--test-samples", type=int, default=1000,
                        help="One common class-balanced test subset for ALL conditions; 0 = full test set.")
    parser.add_argument("--test-subset-seed", type=int, default=42,
                        help="Subset selection seed independent of training/attack seeds.")
    parser.add_argument("--test-subset-file", default=None,
                        help="Reuse test_subset.json from another run on the same test dataset.")
    parser.add_argument("--test-steps", dest="test_attack_steps", type=int, default=50,
                        help="Final test iterations, independent of validation (default: 50).")
    parser.add_argument("--test-seed", dest="test_evaluation_seed", type=int, default=None,
                        help="Final test seed; defaults to the saved/common evaluation seed.")
    for phase in (("validation", "test") if training else ("test",)):
        for attack, parameters in PARAMETERS.items():
            for parameter, kind in parameters.items():
                suffix = ATTACK_FLAGS[attack] + "-" + parameter.replace("_", "-")
                flags = ["--" + phase + "-" + suffix]
                if phase == "validation":
                    flags.append("--val-" + suffix)
                parser.add_argument(*flags, dest=f"{phase}_{attack}_{parameter}",
                                    type=kind, default=None)
    parser.add_argument("--test-attacks", nargs="+", choices=TEST_METHODS, default=None,
                        help="Final test conditions; defaults to clean/patch/cw_l2/pgd_l2/pgd.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--enable-autoattack", action="store_true",
                       help="Append AA-L2 and AA-Linf, unchanged standard protocol.")
    group.add_argument("--skip-autoattack", action="store_true",
                       help="Compatibility flag: AutoAttack is already disabled by default.")


def apply_attack_arguments(cfg, args, *, training=True):
    if training:
        cfg.train_attack_steps = args.train_attack_steps
        cfg.eval_attack_steps = args.eval_attack_steps
        cfg.cw_eval_steps = args.cw_eval_steps if args.cw_eval_steps is not None else args.eval_attack_steps
        for name in ("l2_eps", "l2_alpha", "linf_eps", "linf_alpha", "patch_size"):
            if getattr(args, name, None) is not None:
                setattr(cfg, name, getattr(args, name))
    cfg.test_samples = args.test_samples
    cfg.test_subset_seed = args.test_subset_seed
    cfg.test_subset_file = args.test_subset_file
    cfg.test_attack_steps = args.test_attack_steps
    cfg.test_evaluation_seed = args.test_evaluation_seed
    for phase in (("validation", "test") if training else ("test",)):
        # Start with the saved overrides when testing an existing completed run.
        values = copy.deepcopy(getattr(cfg, phase + "_attack_overrides", {}))
        for attack, parameters in PARAMETERS.items():
            for parameter in parameters:
                value = getattr(args, f"{phase}_{attack}_{parameter}", None)
                if value is not None:
                    values.setdefault(attack, {})[parameter] = value
        setattr(cfg, phase + "_attack_overrides", values)
    methods = list(args.test_attacks or BASIC_TEST_METHODS)
    if args.enable_autoattack:
        methods.extend(("autoattack_l2", "autoattack"))
    if args.skip_autoattack:
        if args.test_attacks and any(x.startswith("autoattack") for x in args.test_attacks):
            raise ValueError("--skip-autoattack conflicts with --test-attacks autoattack...")
        methods = [x for x in methods if not x.startswith("autoattack")]
    cfg.final_test_methods = tuple(dict.fromkeys(methods))
    validate_attack_config(cfg)
    return cfg


def attack_parameters(cfg, attack, phase="validation"):
    if phase not in ("validation", "test"):
        raise ValueError(f"Unknown evaluation phase: {phase}")
    root = getattr(cfg, "_attack_base", cfg)
    steps = root.eval_attack_steps if phase == "validation" else root.test_attack_steps
    if attack == "clean":
        return {"steps": 0}
    if attack in ("pgd", "pgd_l2"):
        prefix = "linf" if attack == "pgd" else "l2"
        result = dict(steps=steps, eps=getattr(root, prefix + "_eps"),
                      alpha=getattr(root, prefix + "_alpha"))
    elif attack == "patch":
        result = dict(steps=steps, size=root.patch_size, alpha=0.1)
    elif attack == "cw_l2":
        result = dict(steps=root.cw_eval_steps if phase == "validation" else steps,
                      c=10.0, kappa=0.0, lr=0.05,
                      bound_eps=attack_parameters(root, "pgd_l2", phase)["eps"])
    elif attack in ("autoattack", "autoattack_l2"):
        norm = "pgd" if attack == "autoattack" else "pgd_l2"
        return dict(version="standard", eps=attack_parameters(root, norm, phase)["eps"],
                    norm="Linf" if norm == "pgd" else "L2")
    else:
        raise ValueError(f"Unknown evaluation attack: {attack}")
    result.update(getattr(root, phase + "_attack_overrides", {}).get(attack, {}))
    return result


def validate_attack_config(cfg):
    if type(cfg.test_samples) is not int or cfg.test_samples < 0:
        raise ValueError("test_samples must be a nonnegative integer (0 = full test set)")
    for name in ("train_attack_steps", "eval_attack_steps", "cw_eval_steps", "test_attack_steps"):
        value = getattr(cfg, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("linf_eps", "l2_eps", "linf_alpha", "l2_alpha"):
        if not math.isfinite(getattr(cfg, name)) or getattr(cfg, name) < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if not 1 <= cfg.patch_size <= cfg.image_size:
        raise ValueError("patch_size must be within 1..image_size")
    for phase in ("validation", "test"):
        overrides = getattr(cfg, phase + "_attack_overrides", {})
        for attack, values in overrides.items():
            if attack not in PARAMETERS or not set(values) <= set(PARAMETERS[attack]):
                raise ValueError(f"Unknown {phase} attack/parameter: {attack}: {values}")
        for attack in PARAMETERS:
            for name, value in attack_parameters(cfg, attack, phase).items():
                if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                    raise ValueError(f"{phase}.{attack}.{name} must be finite")
                if name in ("steps", "size") and (not isinstance(value, int) or value < 1):
                    raise ValueError(f"{phase}.{attack}.{name} must be a positive integer")
                if name == "size" and value > cfg.image_size:
                    raise ValueError(f"{phase} patch size exceeds image size")
                if name in ("eps", "alpha", "bound_eps", "c", "kappa") and value < 0:
                    raise ValueError(f"{phase}.{attack}.{name} must be nonnegative")
                if name == "lr" and value <= 0:
                    raise ValueError(f"{phase}.{attack}.{name} must be positive")


def resolved_attack_config(cfg, attack):
    """Local numerical view for one attack; never mutate the training config."""
    phase = getattr(cfg, "_attack_phase", "validation")
    values = attack_parameters(cfg, attack, phase)
    result = copy.copy(cfg)
    if attack in ("pgd", "pgd_l2"):
        prefix = "linf" if attack == "pgd" else "l2"
        setattr(result, prefix + "_eps", values["eps"])
        setattr(result, prefix + "_alpha", values["alpha"])
    elif attack == "patch":
        result.patch_size, result.patch_alpha = values["size"], values["alpha"]
    elif attack == "cw_l2":
        result.cw_eval_steps = values["steps"]
        result.cw_c, result.cw_kappa, result.cw_lr = values["c"], values["kappa"], values["lr"]
        result.l2_eps = values["bound_eps"]
    result.eval_attack_steps = values["steps"]
    return result


def for_test(cfg):
    """Mark a copied config for final testing, also resolve legacy AA epsilon reads."""
    root = getattr(cfg, "_attack_base", cfg)
    result = copy.copy(root)
    result._attack_phase = "test"
    result._attack_base = root
    if root.test_evaluation_seed is not None:
        result.evaluation_seed = root.test_evaluation_seed
    result.eval_attack_steps = root.test_attack_steps
    result.cw_eval_steps = attack_parameters(root, "cw_l2", "test")["steps"]
    result.linf_eps = attack_parameters(root, "pgd", "test")["eps"]
    result.l2_eps = attack_parameters(root, "pgd_l2", "test")["eps"]
    result.linf_alpha = attack_parameters(root, "pgd", "test")["alpha"]
    result.l2_alpha = attack_parameters(root, "pgd_l2", "test")["alpha"]
    result.patch_size = attack_parameters(root, "patch", "test")["size"]
    result.patch_alpha = attack_parameters(root, "patch", "test")["alpha"]
    return result


def evaluation_protocol(cfg, phase=None):
    phase = phase or getattr(cfg, "_attack_phase", "validation")
    root = getattr(cfg, "_attack_base", cfg)
    seed = root.evaluation_seed
    if phase == "test" and root.test_evaluation_seed is not None:
        seed = root.test_evaluation_seed
    methods = TEST_METHODS if phase == "test" else BASIC_TEST_METHODS
    return {"version": "separate_attack_parameters_v1_20261117", "phase": phase, "seed": seed,
            **({"test_samples": root.test_samples, "test_subset_seed": root.test_subset_seed,
                "test_subset_file": root.test_subset_file} if phase == "test" else {}),
            "attacks": {attack: attack_parameters(cfg, attack, phase) for attack in methods}}
