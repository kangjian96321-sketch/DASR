# Implementation and parameters / 实现与参数

This document describes this source snapshot, not an assertion of full official
baseline reproduction. 中文与英文 README 中的命令对应本文件列出的实现。

## DASR

- DTR selects a previous task using its accuracy decrease relative to the preceding
  stage's selected model. The default gate is strictly greater than 1 percentage
  point. Clean is included unless `--exclude-clean`; stage epoch 0 does not replay.
- F/G uses fixed historical examples from the original best checkpoint of each
  task. The monitor is eager, while training caches follow the chosen replay mode.
  **The cache generation model is not refreshed at each new stage.**
- With baseline accuracy A, current accuracy B on the fixed historical examples,
  and current fresh-attack accuracy C, the signed decomposition is F=A−B, G=B−C,
  F+G=A−C. The implementation logs `a_ss`, `a_ts`, `a_tt`. The preceding-stage
  baseline update is retained from the source branch; this is not a causal
  decomposition nor a guarantee that historical examples remain optimal attacks.
- Given threshold d (default 0 pp), p(history)=max(F−d,0)/[max(F−d,0)+max(G−d,0)].
  If the denominator is zero, p(history)=0. The regenerated probability is 1−p.
  Signed values are retained in logs; clipping is only for routing probabilities.
- Monitor and train-cache defaults are both 500 per task. Monitor IDs are drawn
  from validation; replay-cache IDs come from training. Fresh monitor evaluation
  is reused from full validation; this does not make monitoring entirely free.
- LACD matches student attacked queries to paired clean keys from the preceding
  stage's teacher. Positive temperatures vary over 0.05–0.15; negative temperature
  is 0.1. Current/replay temperature normalization is separate; negatives remain
  pooled. The class-balanced feature queue has capacity 256, clears at task
  boundaries, and enqueues current clean keys once per minibatch.
- Gradient cosine smoothing: 0.8; adaptive weight floor: 0.2. Base feature weights
  are Patch/L2/Linf = 1/1/3. Clean initialization trains CE only.
- Eight ablation presets and four task selectors remain available. No new routing
  policy, cache refresh, or adaptive attack-strength schedule is introduced here.

## Shared training settings

| Setting | Value |
|---|---|
| Network | WRN-34-10 or ResNet-18, no pretrained weights |
| Inputs | CIFAR 32; Tiny-ImageNet 64; Imagenette 160 |
| Clean / attack epochs | 100 / 30 each |
| Clean / attack peak LR | 0.1 / 0.01 |
| Optimizer | SGD, momentum 0.9, weight decay 0.0005 |
| LR schedule | warmup ratio .05, start factor .1; cosine minimum .001 × phase peak LR |
| EMA | .999, trainable parameters only; current BN buffers retained |
| Seed / split / evaluation seed | 42 / 42 / 42 |
| Validation size | Imagenette 1000; other supported datasets 5000 |
| DASR batch defaults | CIFAR 64, Tiny 16, Imagenette 64 |
| Other continual trainers' batch defaults | CIFAR 64, Tiny 16, Imagenette 32 |
| Joint defaults | Imagenette, ResNet-18, batch32; Clean100 + Joint90 |

Explicit batch32 is used throughout the Imagenette README examples. This release
does not silently replace DASR's previous batch64 default.

## Attacks in pixel space [0,1]

| Parameter | CIFAR | Tiny-ImageNet | Imagenette |
|---|---:|---:|---:|
| Linf epsilon | 8/255 | 8/255 | 8/255 |
| Linf step | 2/255 | 2/255 | 2/255 |
| L2 epsilon | .5 | 1.0 | 2.5 |
| L2 step | .1 | .2 | .5 |
| Patch side | 8 | 16 | 40 |
| Train / validation / test iterations | 10 / 50 / 50 | 10 / 50 / 50 | 10 / 50 / 50 |
| CW-L2 validation / test iterations | 50 / 50 | 50 / 50 | 50 / 50 |

Patch retains the pixel-replacement constraint and default sign step size 0.1; validation/test size, step size and iterations can be overridden separately.
These budgets are inherited experimental settings, not dimension-normalized
equivalent attack strengths. DASR resolves them in `train_DASR.main`;
shared baselines resolve them in `common.config_from_args`. Every trainer now accepts
the shared flags documented in [attack parameters](../ATTACK_PARAMETERS_zh.md).
Validation includes historical monitoring; final tests use a separate copied configuration.
The old --eval-attack-steps flag now controls validation only; --test-steps controls tests.

## Method-specific defaults

| Method | Mechanism / parameters |
|---|---|
| SSEAT | ADR + CRS; memory CIFAR10/Imagenette1000, CIFAR1002000, Tiny4000; replay batch8; 12 uncertainty views; clean reserve .1; temperature1; CRS and replay weights1 |
| CRT | Croce attack sampling; Lp ALR1 step; weight1 for first adversarial stage, .5 thereafter; clean has no ALR |
| TRADES | KL inner objective by default, CE option retained; beta Patch/L2/Linf=1/1/6 |
| MART | boosted adversarial CE + misclassification-aware KL; beta1/1/6 |
| DER++ | exposure reservoir5120 paired clean seeds and fixed adversarial anchors; anchor-logit MSE + source-attack regenerated replay CE; alpha=.5, beta=.5 |
| GSA | historical reservoir5120 clean views; frozen within each stage; source-stage re-attack; one accumulated-PN-weighted CE |
| Joint | equal mean CE over selected conditions, shared BN, no teacher/replay/LACD/ALR |

DER++/GSA replay batch defaults to the host training batch. DER++ retains its final
exposure reservoir when the model rewinds to a stage best. GSA restores the selected
model and same-epoch PN statistics, then commits one training-set pass to its frozen
historical reservoir. GSA adapts Guo et al. (CVPR 2023) to fixed labels with one weighted
objective; it does not use the former gradient-projection routine. See SOURCE_REPLAY_README_zh.txt.

## Checkpoint selection

`dasr_aligned/selection.py` defines the mean, warmup length and eligibility for
every trainer. Means include exactly the specified conditions, including zero;
missing/extra conditions, NaN, infinity and values outside [0,100] are rejected.
Default eligibility: Clean epoch7+, attack epoch3+; one-epoch diagnostics have
zero warmup. Equal scores do not replace the existing eligible best.

The mean formula, time gate and full-validation selection scope are unified:

| Trainer | Selection set |
|---|---|
| DASR, TRADES, MART, DER++, GSA | full validation for every seen task |
| SSEAT, CRT | full validation for every seen task |
| Joint | full validation for phase conditions |

SSEAT/CRT reuse one full-validation pass per seen condition for logging and
selection: `selection_<task> == val_<task>` and `selection_mean == val_mean`.
The FAR monitor/history defaults remain 500/500 and do not limit selection.
An explicitly configured diagnostic `max_eval_batches` still limits evaluation;
leave it unset in formal full-validation runs. The 20261102 policy version
rejects old native resumes rather than mixing subset-selected and full-set
checkpoints. See [migration details](FULL_VALIDATION_20261102.md).

## CRT ALR provenance and scope

`dasr_aligned/crt_lp_alr.py` is the device-portable later alignment of
[official L2Reg(var_reg=False)](https://github.com/inspire-group/continual_robust_training/blob/5a6932430219d531aab5736de94292b149ff73ae/train/reg_utils.py),
pinned to commit `5a6932430219d531aab5736de94292b149ff73ae`.
It preserves training mode, per-step clean forwards, CPU float32 random starts,
Lp projections, zero-gradient handling and adversarial-first outer forwards.
Both clean/adversarial outer branches differentiate model parameters. It avoids
discarded inner weight gradients and redundant upstream double calls.

This is single-call algorithm alignment, not full-training trajectory parity.
Patch ALR is unchanged and is **not** called an official CRT Patch algorithm.
StAdv/ReColor/other attack branches are not added. Optional parity checker:

```bash
python check_crt_lp_alr.py --crt-repo ./external/continual_robust_training --device cpu
```

Use a trusted checkout containing the pinned commit, or `--reference-file` with
the exact upstream file (SHA256 enforced). The external repo is not distributed.

## Evaluation and reporting

Default final-test conditions: Clean, Patch, CW-L2, PGD-L2, PGD-Linf.
AA-L2/AA-Linf are optional (--enable-autoattack), with the unchanged standard protocol.
All final conditions now share one class-balanced test subset (default 1,000, seed 42).
Use --test-samples 0 for the full test set; --test-subset-file can reuse saved indices.
Legacy AA-only count/seed options no longer select a second subset in final-test paths.
Validation coverage remains the full validation set. Compared with DASR-main (3), the default validation iterations increase from 20 to 50. Indices and their checksum are recorded in test_subset.json.

Feature caches store actual paired final-test features on CPU. t-SNE defaults:
1000 balanced source IDs, perplexity30, iterations1000, both2D/3D; distance bins60,
metric raw L2. Matching IDs, not independently sampled adversarial classes, are
used for clean/attack comparison. Surrogate boundaries must not be interpreted
as the true high-dimensional model boundary or as evidence of causal stability.
