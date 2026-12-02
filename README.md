# DASR: Degradation-Aware Source-Adaptive Replay for Continual Adversarial Training

[中文说明](README_zh.md) · [Attack parameters](ATTACK_PARAMETERS_zh.md) · [Implementation details](docs/protocol.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

DASR learns a sequence of adversarial tasks while retaining defenses against previously observed attacks. This repository provides DASR and seven comparison methods, forward and reverse task sequences, configurable validation/test attacks, and evaluation of completed checkpoints.

## Method and implementations

DASR combines three modules:

- **DTR** selects historical tasks for replay using monitored performance changes.
- **FAR — Forgetting-aware and attack re-optimization-aware replay** chooses between cached historical adversarial inputs and attacks regenerated against the current model.
- **ACD** transfers features from the preceding-stage teacher using contrastive distillation, adaptive temperatures, and dynamic loss weighting.

The code also includes SSEAT-aligned, CRT-aligned, TRADES, MART, DER++, GSA, and Joint-Mean. Their implementations use the common datasets, task interfaces, and validation protocol described below.

| Method | Implementation in this repository |
|---|---|
| SSEAT-aligned | Adversarial data replay and cross-model consistency regularization. |
| CRT-aligned | Sampling of observed attacks and logit regularization; L2/Linf ALR and a local Patch-constrained branch. |
| TRADES | KL inner attack by default, with the corresponding robust objective; `--trades-inner-loss ce` selects the retained CE attack option. |
| MART | Boosted adversarial classification with misclassification-aware KL regularization. |
| DER++ | Fixed adversarial inputs and stored pre-update logits for MSE distillation; replay classification uses attacks regenerated from clean seeds according to their source tasks. The reservoir updates during training. |
| GSA | Accumulated positive/negative gradient statistics weight one CE objective over current and replay examples. Historical replay uses source-task attacks. Memory is frozen within a stage and updated once at its end; selected-epoch statistics are restored with the selected model. |
| Joint-Mean | Equal-mean classification loss over the configured clean/attack conditions within each minibatch. |

GSA and DER++ are adapted to fixed semantic classes and changing attacks. GSA uses one weighted classification objective, avoiding duplication of current-task CE. The source-stage attack routing is implemented in `dasr_aligned/source_replay/`.

## Evaluation defaults

| Setting | Default |
|---|---|
| Training attack iterations | 10 |
| Validation and historical-monitor attack iterations | 50 |
| Final-test attack iterations | 50 |
| Final-test conditions | Clean, Patch, CW-L2, PGD-L2, PGD-Linf |
| Final-test examples | One class-balanced subset of 1,000 images shared by every condition |
| Test-subset seed | 42, independent of the training seed |
| AutoAttack | Disabled; optional standard AA-L2 and AA-Linf |
| Checkpoint selection | Full validation set, after warmup |

`--test-samples 0` evaluates the full test set. AutoAttack retains its standard protocol when enabled; `--test-steps` does not set AutoAttack's internal iteration or query budgets. Validation settings can affect the selected model and subsequent stages. Test-only overrides evaluate the already selected model.

## Installation

Download the source repository and open a terminal in the directory containing `train_DASR.py`. The supplied environment recipes specify Python 3.12, PyTorch 2.4.1, and torchvision 0.19.1.

```bash
# NVIDIA / CUDA 12.1 environment
conda env create -f environment.yml
conda activate dasr
```

For CPU checks:

```bash
conda env create -f environment-cpu.yml
conda activate dasr-cpu
```

Alternatively, install into an existing Python environment:

```bash
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-dev.txt
```

Use the `cpu` wheel index in place of `cu121` for CPU-only use. AutoAttack is optional for the pip setup:

```bash
python -m pip install -r requirements-autoattack.txt
```

Both Conda recipes include the AutoAttack dependency. Its requirements file follows upstream; record the resolved version/commit with experiment results. Dependencies and datasets retain their respective licenses.

## Data preparation

Supported dataset identifiers are `cifar10`, `cifar100`, `imagenette`, and `tiny_imagenet`. Supported backbones are `wrn` (WRN-34-10 by default) and `resnet18`. Models are initialized without pretrained weights.

- **CIFAR-10/100:** torchvision downloads the data under `--data-root`.
- **Imagenette:** prepare the Imagenette-160 ImageFolder layout below. A seeded holdout from `train/` provides validation; `val/` supplies the final test images.
- **Tiny-ImageNet:** prepare `tiny-imagenet-200/train/` and `val/`, with official validation annotations or class-organized validation folders.

```text
data/
  imagenette2-160/
    train/<class_id>/*.JPEG
    val/<class_id>/*.JPEG
```

| Dataset | Input size | Validation holdout | L2 budget / step size | Linf budget / step size | Patch side |
|---|---:|---:|---|---|---:|
| CIFAR-10 / CIFAR-100 | 32 × 32 | 5,000 | 0.5 / 0.1 | 8/255 / 2/255 | 8 |
| Tiny-ImageNet | 64 × 64 | 5,000 | 1.0 / 0.2 | 8/255 / 2/255 | 16 |
| Imagenette | 160 × 160 | 1,000 | 2.5 / 0.5 | 8/255 / 2/255 | 40 |

Perturbations are applied in pixel space `[0, 1]`; input normalization is handled by the model's attack interface. Patch uses a pixel-replacement mask and default sign step size 0.1. Bounded CW-L2 evaluation uses `c=10`, `kappa=0`, `lr=0.05`, and the corresponding L2 budget.

The train/validation split is seeded. Class-balanced monitor/test sampling is applied separately. Validation and test samples have distinct roles; `--test-samples` does not change validation coverage.

## Training

Run commands from the repository root. The following examples use Imagenette, ResNet-18, batch size 32, seed 42, and the forward sequence. Use a distinct run name for every experiment. Append `--dry-run` to a training command to inspect its resolved configuration without training or loading data.

```bash
# Full DASR: DTR + FAR + ACD
python -u run_attack_steps.py train --method dasr --sequence forward \
  --dataset imagenette --backbone resnet18 --data-root ./data --batch-size 32 \
  --policy dtr --ablation full --replay-source-mode fg_adaptive_lazy \
  --drop-threshold-pp 1 --far-monitor-size 500 --far-history-size 500 \
  --train-steps 10 --val-steps 50 --test-steps 50 \
  --test-samples 1000 --test-subset-seed 42 --seed 42 --run-name dasr_forward_s42

python -u run_attack_steps.py train --method sseat --sequence forward \
  --dataset imagenette --backbone resnet18 --data-root ./data --batch-size 32 \
  --test-samples 1000 --test-subset-seed 42 --seed 42 --run-name sseat_forward_s42

python -u run_attack_steps.py train --method crt --sequence forward \
  --dataset imagenette --backbone resnet18 --data-root ./data --batch-size 32 \
  --crt-strategy croce --crt-use-alr --crt-alr-steps 1 \
  --crt-alr-weight-initial 1 --crt-alr-weight-finetune 0.5 \
  --test-samples 1000 --test-subset-seed 42 --seed 42 --run-name crt_forward_s42

python -u run_attack_steps.py train --method trades --sequence forward \
  --dataset imagenette --backbone resnet18 --data-root ./data --batch-size 32 \
  --test-samples 1000 --test-subset-seed 42 --seed 42 --run-name trades_forward_s42

python -u run_attack_steps.py train --method mart --sequence forward \
  --dataset imagenette --backbone resnet18 --data-root ./data --batch-size 32 \
  --test-samples 1000 --test-subset-seed 42 --seed 42 --run-name mart_forward_s42

python -u run_attack_steps.py train --method derpp --sequence forward \
  --dataset imagenette --backbone resnet18 --data-root ./data --batch-size 32 \
  --test-samples 1000 --test-subset-seed 42 --seed 42 --run-name derpp_forward_s42

python -u run_attack_steps.py train --method gsa --sequence forward \
  --dataset imagenette --backbone resnet18 --data-root ./data --batch-size 32 \
  --test-samples 1000 --test-subset-seed 42 --seed 42 --run-name gsa_forward_s42

python -u run_attack_steps.py train --method joint --sequence forward \
  --dataset imagenette --backbone resnet18 --data-root ./data --batch-size 32 \
  --test-samples 1000 --test-subset-seed 42 --seed 42 --run-name joint_forward_s42
```

The examples use the default 10/50/50 iteration settings for every method. For CIFAR experiments, use `--dataset cifar10` or `--dataset cifar100`, `--backbone wrn`, and `--batch-size 64`. Dataset-specific attack budgets are resolved automatically. To select a GPU on Linux, prefix a command with `CUDA_VISIBLE_DEVICES=0`; on PowerShell, set `$env:CUDA_VISIBLE_DEVICES="0"` and put the Python command on one line.

### Task sequences and original entry points

- `forward`: Clean → Patch → PGD-L2 → PGD-Linf.
- `reverse`: Clean → PGD-Linf → PGD-L2 → Patch.

Use `--sequence reverse` and a new run name for reverse-order experiments. Internally, `pgd` denotes PGD-Linf and `pgd_l2` denotes PGD-L2. The unified launcher forwards to these native entries:

| Method | Forward | Reverse |
|---|---|---|
| DASR | `train_DASR.py` | `train_DASR_clean_linf_l2_patch.py` |
| SSEAT | `train_sseat_dasr_aligned.py` | `train_sseat_clean_linf_l2_patch.py` |
| CRT | `train_crt_dasr_aligned.py` | `train_crt_clean_linf_l2_patch.py` |
| TRADES | `train_trades_clean_patch_l2_linf.py` | `train_trades_clean_linf_l2_patch.py` |
| MART | `train_mart_clean_patch_l2_linf.py` | `train_mart_clean_linf_l2_patch.py` |
| DER++ | `train_derpp_clean_patch_l2_linf.py` | `train_derpp_clean_linf_l2_patch.py` |
| GSA | `train_gsa_clean_patch_l2_linf.py` | `train_gsa_clean_linf_l2_patch.py` |
| Joint-Mean | `train_joint_clean_patch_l2_linf.py` | `train_joint_clean_linf_l2_patch.py` |

Joint-Mean runs Clean pretraining followed by joint training. Its two entries control condition-forward order within joint minibatches. Original generic baseline entries remain available.

### Training and selection settings

Continual trainers default to 100 clean epochs and 30 epochs per attack, SGD with momentum 0.9 and weight decay 0.0005, peak learning rates 0.1/0.01, warmup followed by cosine decay, and EMA decay 0.999. Joint-Mean defaults to Clean100 + Joint90. Imagenette examples explicitly set batch size 32; DASR's implicit Imagenette batch default remains 64.

Best selection uses the full validation set over all seen tasks, including Clean and zero-valued accuracies. Selection starts after warmup; ties retain the earlier eligible best. For the default schedules, Clean becomes eligible at epoch 7 and an attack phase at epoch 3. Selected EMA parameters are stored together with the model's buffers. Diagnostic batch limits reduce evaluation coverage and should be left unset for full-validation experiments.

### Replay controls and ablations

Full DASR uses `--policy dtr --ablation full --replay-source-mode fg_adaptive_lazy`.

| Option | Values / default |
|---|---|
| `--replay-source-mode` | `historical`, `regenerated`, `fg_adaptive`, `fg_adaptive_lazy` (default) |
| `--policy` | `dtr` (default), `random`, `uniform`, `lowest_accuracy`; `none` is used with no-replay presets |
| `--drop-threshold-pp` | 1 percentage point; DTR activates above this threshold |
| `--far-monitor-size` | 500 validation examples per task |
| `--far-history-size` | 500 training examples per task |
| `--far-component-threshold-pp` | 0 percentage points for F/G probability clipping |
| `--ablation` | `full`, `only_cls`, `no_distillation`, `no_contrast`, `fixed_weights`, `no_queue`, `fixed_temperature`, `no_dtr` |

Historical adversarial examples are generated from each task's original selected model and retained. Updating the preceding-stage reference accuracy does not refresh these attacks. Lazy mode builds a training attack cache at first historical use, then reuses it. Monitor-cache generation remains eager.

`run_ablations.py`, `run_far_source_modes.py`, and `run_replay_study.py` provide batch launchers. Inspect `--help` and `--dry-run` for the chosen launcher; method-specific settings belong to the corresponding trainer.

## Validation and test attack parameters

All trainers accept common step controls and phase-specific overrides. The original `--eval-attack-steps` now controls validation/monitoring; final testing is controlled independently by `--test-steps`.

| Scope | Options |
|---|---|
| Training | `--train-steps` / `--train-attack-steps` |
| Validation/monitoring | `--val-steps` / `--validation-steps` / `--eval-attack-steps` |
| Test | `--test-steps`; `--test-seed` |
| PGD-L2, PGD-Linf | `--val-pgd-l2-{steps,eps,alpha}`, `--val-pgd-linf-{steps,eps,alpha}`; replace `val` with `test` for testing |
| Patch | `--val-patch-{steps,size,alpha}`; corresponding `--test-patch-*` |
| CW-L2 | `--val-cw-{steps,c,kappa,lr,bound-eps}`; corresponding `--test-cw-*` |
| Conditions | `--test-attacks clean patch cw_l2 pgd_l2 pgd` |
| AutoAttack | `--enable-autoattack`; `--autoattack-batch-size` |

Braces in this table describe separate flag names. For example, `--test-pgd-l2-steps 100 --test-pgd-l2-alpha 0.1` changes those two PGD-L2 test parameters. Base `--l2-eps`, `--l2-alpha`, `--linf-eps`, `--linf-alpha`, and `--patch-size` affect training and inherited evaluation settings; use phase-specific overrides for evaluation-only changes.

### Shared test subset

Every final-test condition uses the same ordered sample IDs. The subset is recorded in `test_subset.json` with dataset identity, class counts, indices, and a checksum.

- `--test-samples 1000 --test-subset-seed 42`: balanced subset.
- `--test-samples 0`: full test set.
- `--test-subset-file /path/to/test_subset.json`: reuse saved IDs; also pass the matching sample count.

`--autoattack-samples` and `--autoattack-subset-seed` are retained legacy options. Shared final testing uses `--test-samples` and `--test-subset-seed` instead. `--tsne-samples` controls visualization sampling, independently of final-test subset construction.

## Evaluate a completed checkpoint

`evaluate_attacks.py` reads the original run configuration and loads its final-stage selected best. It performs no training or checkpoint reselection and writes results to a separate directory. Preserve the complete original run directory, including its configuration and completion metadata.

```bash
python -u evaluate_attacks.py \
  --run-dir /path/to/completed_run --expect-method dasr \
  --data-root ./data --device cuda:0 \
  --test-steps 50 --test-samples 1000 --test-subset-seed 42 \
  --output-dir ./results/dasr_test50_s42
```

Set `--expect-method` to `dasr`, `sseat`, `crt`, `trades`, `mart`, `derpp`, `gsa`, or `joint`. Replace `/path/to/completed_run` with the directory printed by the original trainer. The equivalent unified entry is `python run_attack_steps.py test ...` with the same evaluation arguments. Append `--dry-run` to check configuration and checkpoint loading without attack evaluation; this check does not load and validate the dataset itself.

Examples of extra evaluation options:

```text
# PGD-100, while Patch and CW remain at --test-steps (50 by default)
--test-pgd-l2-steps 100 --test-pgd-linf-steps 100

# Patch-100 with an explicit Patch step size
--test-patch-steps 100 --test-patch-alpha 0.05

# Full test set and standard AutoAttack in addition to the basic conditions
--test-samples 0 --enable-autoattack --autoattack-batch-size 4
```

Use a new output directory for each evaluation protocol. An interrupted independent evaluation can continue with the same command, same explicit `--output-dir`, and `--resume`. Its configuration/checkpoint fingerprint must match. Outputs include `attack_results.json`, `attack_results.csv`, and `test_subset.json`.

The loader verifies method, final stage, completion records, saved configuration, and model shape. SSEAT/CRT additionally require the completed-stage model to match the final best. A mismatch needs matching source files from the original run; the evaluator does not substitute another checkpoint.

## Resume training and migrate older runs

Use the original entry, settings, and run directory for training continuation:

- DASR: `--resume --resume-mode epoch` continues from an epoch checkpoint. Default `--resume-mode task` restarts an unfinished task from its boundary.
- SSEAT/CRT: `--resume` continues from the last completed stage. Keep SSEAT's replay memory with its checkpoints.
- TRADES/MART/DER++/GSA/Joint: `--resume` continues from the stored epoch state.

When upgrading from older releases, retain the original code for unfinished runs. This version adds validation configuration fields and changes default validation strength. GSA's native resume signature also includes source-file hashes; FAR caches validate their configuration. Restoring numerical defaults alone does not ensure native resume compatibility. Completed models can be tested through the independent evaluator when the required original metadata passes its checks.

## Outputs and feature plots

Training folders contain configuration, validation metrics, selected and resume checkpoints, resource records, and final-test outputs. Filenames differ by trainer family. Preserve the entire folder for reproducibility.

To collect final-test features, add `--plot-final-features --tsne-samples 1000 --tsne-dimensions both` to a native training/completed-run command. The independent `evaluate_attacks.py` entry does not collect feature plots. Redraw an existing feature cache with:

```bash
python plot_final_features.py --run-dir /path/to/run_with_feature_cache \
  --tsne-samples 1000 --tsne-dimensions both --feature-distance l2
```

Outputs include t-SNE plots and clean/adversarial feature-distance distributions. Features use matched image IDs across conditions. Projected surrogate-boundary overlays visualize the fitted two-dimensional surrogate. Their geometry does not describe the original classifier's exact high-dimensional boundary.

## Tests and source integrity

```bash
python -B -m pytest -q tests --prune-test-artifacts -p no:cacheprovider
python verify_source_replay_install.py
```

Tests cover attack argument routing, shared test subsets, checkpoint loading, replay behavior, and selection. Tests using synthetic data or mocked attacks do not generate benchmark accuracies. The environment files specify reproducible dependency versions; CUDA experiment results require the corresponding real-data runs.

## Repository structure

```text
train_DASR.py                 DASR trainer
train_*.py                   Native method and task-order entries
run_attack_steps.py          Unified training/testing entry
evaluate_attacks.py          Independent final-best evaluation
dasr_aligned/                Shared models, data, attacks and baseline runners
dasr_aligned/source_replay/  GSA statistics/memory and source-task replay
dasr_components.py          DASR feature-distillation components
far_replay.py               Historical caches and F/G replay routing
replay_policies.py          Historical-task selection
my_functions/              Networks and attack implementations
tests/                     Regression tests
docs/                      Protocol and historical implementation notes
```

## Citation and licensing

The final paper citation will be added when its bibliographic information is available. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for algorithm provenance and external dependencies. This source snapshot does not contain a repository-wide LICENSE file; it does not assign a new license to third-party code. Dataset files and trained checkpoints are distributed separately from the source code.
