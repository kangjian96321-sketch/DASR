# 验证与测试攻击参数版（2026-11-17）

**2026-11-20 补充：**所有最终测试默认共用同一组1,000张类别均衡样本，包含可选AA。使用 `--test-samples 0` 恢复完整测试集；使用 `--test-subset-seed 42` 固定抽样。详见 `统一测试子集使用说明.txt`。以下攻击参数仍适用。

本包是完整项目，基于已经核验的 `DASR-main (3).zip` 解压源码。请解压到新目录，使用原来的 Python 环境和数据目录；不必覆盖原项目或移动原实验结果。代码不包含数据集、训练模型及第三方 AutoAttack 源码。

## 1. 默认设置

| 用途 | 迭代步数 | 作用范围 |
|---|---:|---|
| 训练 | 10 | 当前任务训练攻击、按原机制重新生成的训练重放攻击 |
| 验证 | 50 | 完整验证集选 best，以及原有历史任务监控 |
| 测试 | 50 | 最终 best 的 PGD-L2、PGD-L∞、Patch、CW-L2 测试 |
| AutoAttack | 默认关闭 | 显式启用后保持 standard，不使用上面的 50 步设置 |

默认测试条件为 `clean patch cw_l2 pgd_l2 pgd`。代码中的 `pgd` 表示 PGD-L∞。Clean 不进行攻击；FGSM 若被底层工具调用，仍为单步。CRT 内部 ALR 等正则化计算不属于这里的测试攻击，本次未改变其迭代机制。

其余默认值继承原压缩包：学习率、epoch 数、划分、主干、batch size、扰动预算、EMA、优化器、缓存容量、任务顺序及 best 规则。不同方法原有默认 batch size 不一定相同，本包没有将它们强行统一。正式运行请使用您原来的其余命令参数。

## 2. 所有训练入口共用的参数

原来的训练文件名和入口保持不变；DASR、SSEAT、CRT、TRADES、MART、GSA、DER++、Joint，正序与逆序均接受以下参数。

| 参数 | 含义 |
|---|---|
| `--train-steps 10` | 训练步数，别名 `--train-attack-steps` |
| `--validation-steps 50` | 验证/监控的通用步数；别名 `--val-steps`、旧参数 `--eval-attack-steps` |
| `--test-steps 50` | 最终测试通用步数，与验证独立 |
| `--test-attacks clean patch pgd_l2 pgd` | 自选测试条件；此例跳过 CW 和 AA |
| `--enable-autoattack` | 在测试条件中加入 standard AA-L2 和 AA-L∞ |
| `--skip-autoattack` | 兼容旧命令，默认已经关闭 AA |
| `--evaluation-seed 42` | 原有验证/监控种子；测试默认继承 |
| `--test-seed 43` | 单独覆盖测试种子，不改变验证和训练身份 |

**旧参数 `--eval-attack-steps` 现在只控制验证；需要测试相同步数时，同时传 `--test-steps`。** 单种攻击的步数覆盖优先于通用步数。`--cw-eval-steps` 保留为 CW 验证的旧式参数；更明确的写法是 `--val-cw-steps`。

下面所有 `--val-...` 都有等价的 `--validation-...` 长写法。验证与测试可以分别设置：

| 攻击 | 验证参数 | 测试参数 |
|---|---|---|
| PGD-L2 | `--val-pgd-l2-steps`、`--val-pgd-l2-eps`、`--val-pgd-l2-alpha` | `--test-pgd-l2-steps`、`--test-pgd-l2-eps`、`--test-pgd-l2-alpha` |
| PGD-L∞ | `--val-pgd-linf-steps`、`--val-pgd-linf-eps`、`--val-pgd-linf-alpha` | `--test-pgd-linf-steps`、`--test-pgd-linf-eps`、`--test-pgd-linf-alpha` |
| Patch | `--val-patch-steps`、`--val-patch-size`、`--val-patch-alpha` | `--test-patch-steps`、`--test-patch-size`、`--test-patch-alpha` |
| CW-L2 | `--val-cw-steps`、`--val-cw-c`、`--val-cw-kappa`、`--val-cw-lr`、`--val-cw-bound-eps` | `--test-cw-steps`、`--test-cw-c`、`--test-cw-kappa`、`--test-cw-lr`、`--test-cw-bound-eps` |

`eps` 是扰动半径，`alpha` 是攻击更新步长；输入取值范围为 [0,1]。命令行使用小数，例如 8/255 写作 `0.03137254901960784`。`patch-size` 是方形补丁的边长，单位为像素，并非面积百分比。Patch 仍使用原来的随机位置、随机初值和像素替换约束；只开放步数、边长和步长。PGD 保留原来的单次随机初始化和最终迭代输出，未新增重启或“迭代中最优”选择。

不指定单独预算时，验证和测试继承原训练配置的预算。默认：

| 参数 | CIFAR | Tiny-ImageNet | Imagenette |
|---|---:|---:|---:|
| PGD-L∞ eps / alpha | 8/255 / 2/255 | 同左 | 同左 |
| PGD-L2 eps / alpha | 0.5 / 0.1 | 1.0 / 0.2 | 2.5 / 0.5 |
| Patch 边长 / alpha | 8 / 0.1 | 16 / 0.1 | 40 / 0.1 |
| CW c / kappa / lr | 10 / 0 / 0.05 | 同左 | 同左 |

CW 测试/验证默认边界半径继承该阶段的 L2 测试/验证预算，也可用 `--*-cw-bound-eps` 单独覆盖。AA 保持 standard，L2/L∞ 半径分别继承测试 PGD 的对应半径。`--test-samples 0` 使所有攻击共用完整测试集；`--test-subset-seed` 统一控制抽样。旧 `--autoattack-samples` 和 `--autoattack-subset-seed` 不再单独控制 AA 子集；`--autoattack-batch-size` 仍有效。

原全局参数 `--l2-eps`、`--l2-alpha`、`--linf-eps`、`--linf-alpha`、`--patch-size` 设置训练基础值，也会被未单独覆盖的验证/测试继承。若只想改变测试，请使用带 `--test-` 的参数。

## 3. 从头训练

继续使用原命令即可获得 10/50/50 默认值。建议换一个 run name，避免与旧实验混用。例如：

```bash
CUDA_VISIBLE_DEVICES=0 python train_DASR.py --dataset imagenette --backbone resnet18 --data-root ./data --run-name forward_10_50_50
```

同一配置下，验证保持 50 步，将最终两个 PGD 测试改为 100 步，Patch 保持 50 步：

```bash
CUDA_VISIBLE_DEVICES=0 python train_gsa_clean_patch_l2_linf.py --dataset imagenette --backbone resnet18 --data-root ./data --run-name gsa_10_50_100 --test-pgd-l2-steps 100 --test-pgd-linf-steps 100
```

分别修改 Patch 验证和测试参数：

```bash
CUDA_VISIBLE_DEVICES=0 python train_derpp_clean_patch_l2_linf.py --dataset imagenette --backbone resnet18 --data-root ./data --run-name derpp_patch_custom --val-patch-steps 50 --val-patch-size 40 --val-patch-alpha 0.1 --test-patch-steps 100 --test-patch-size 40 --test-patch-alpha 0.05
```

也可以用统一入口；该入口直接调用对应原训练入口，不另写训练循环：

```bash
CUDA_VISIBLE_DEVICES=0 python run_attack_steps.py train --method derpp --sequence reverse --dataset imagenette --backbone resnet18 --data-root ./data --run-name reverse_10_50_50
```

在任一训练命令后添加 `--dry-run` 可只检查解析后的设置。消融和来源实验的三个批量启动脚本同样转发这些参数；它们的 `--dry-run` 打印将执行的命令。

## 4. 用已完成模型独立测试

独立入口支持原 DASR-main (3) 和本版生成的完整实验目录。必须保留原 `config.json`、最终阶段 selected/best 文件、相应的配置/完成记录；不要只复制一个 `.pt`。

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate_attacks.py --run-dir "./runs_replay/dasr_dtr_fg_adaptive_lazy_resnet18_imagenette_seed42_dasr_forward_s42" --expect-method dasr --device cuda:0 --test-steps 50 --output-dir "./retest_results/dasr_50"
```

等价统一入口：

```bash
CUDA_VISIBLE_DEVICES=0 python run_attack_steps.py test --run-dir "./runs_replay/dasr_dtr_fg_adaptive_lazy_resnet18_imagenette_seed42_dasr_forward_s42" --expect-method dasr --device cuda:0 --test-steps 50 --output-dir "./retest_results/dasr_50"
```

只测两个 PGD，均为 100 步：

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate_attacks.py --run-dir "./YOUR_COMPLETED_RUN" --test-attacks pgd_l2 pgd --test-steps 100 --device cuda:0 --output-dir "./retest_results/pgd100"
```

只测 Patch 并调整其设置：

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate_attacks.py --run-dir "./YOUR_COMPLETED_RUN" --test-attacks patch --test-patch-steps 100 --test-patch-size 40 --test-patch-alpha 0.05 --device cuda:0 --output-dir "./retest_results/patch100"
```

可选完整 standard AutoAttack：

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate_attacks.py --run-dir "./YOUR_COMPLETED_RUN" --test-attacks autoattack_l2 autoattack --test-samples 0 --autoattack-batch-size 4 --device cuda:0 --output-dir "./retest_results/aa_standard"
```

首次使用 AA 需要安装原项目的可选依赖：`python -m pip install -r requirements-autoattack.txt`。不测 AA 时不需要安装它。

独立测试始终读取原实验最终阶段选出的 **完整 best 状态，包括 BN 缓冲区**，不改用 last，不重新选 best。测试步数默认 50，基础预算继承原配置；本次命令中的单独测试覆盖决定实际测试参数。不会继承旧版本日志中的 20 步，也不会自动沿用上一次独立测试的覆盖参数。

输出为 `attack_results.json`、`attack_results.csv`；JSON 记录实际攻击参数、原配置、选中检查点的路径/哈希和代码哈希。AA 日志及子集索引也写入新目录。原模型、`final_test.json`、特征缓存不写入。输出目录必须与原实验目录分开，不能放在原实验目录内部。断点继续独立测试时使用相同命令加 `--resume`；参数/模型不一致会拒绝混合结果。

数据迁移后可加 `--data-root /path/to/data`。测试时保留原 batch size 和预处理，默认共用1,000张测试样本；可用 `--workers`、`--device` 指定运行环境。`--dry-run` 会核对原配置及 best 状态，而不生成新测试结果。

兼容旧测试参数 `--pgd-test-steps`、`--patch-test-steps`、`--patch-test-size`、`--patch-test-alpha`、`--patch-only`。本完整包的独立测试默认条件已扩展为五项；如需旧版“只测试两个 PGD”，显式添加 `--test-attacks pgd_l2 pgd`。

## 5. 保留的机制与实验解释

- GSA：保留累计 PN 类别加权与单个混合样本均值损失；阶段内冻结历史缓存，阶段结束写入；重放按样本来源任务重新生成攻击；选中模型与对应 GSA 统计量一起恢复。
- DER++：保留固定历史对抗输入与对应 logits 的蒸馏；仅重放分类分支按来源任务重新生成攻击；逐 batch reservoir 更新，不改成 GSA 的缓存机制。
- 全部方法继续按完整验证集及原 eligibility/平均分/平局规则选择 best。DASR 的 DTR/FAR、SSEAT、CRT、TRADES、MART、Joint 的损失与调度规则不变。
- 验证从原 20 步变为 50 步会改变验证得分，可能改变 best、DTR/FAR 监控及后续训练轨迹；这是本次默认评估协议变更的实际影响，不能声称准确率应与旧实验完全相同。只改最终测试参数则不改变训练及选模。
- 正式训练不传 `--max-eval-batches` 等诊断限制。DASR 原 `--smoke` 仍使用 1 步的快速检查，并非正式 10/50/50 实验。
- 新版训练使用新的配置/代码身份，旧训练过程不应直接在原目录续训。保留原项目用于原协议续训；新实验使用新 run name。旧的已完成模型则可用本包独立测试入口评估。

检查记录见 `verification_report.json`。运行 `python verify_source_replay_install.py` 可核对本完整包清单；该清单描述本版全部源码，不再指缺失的早期替换包清单。
