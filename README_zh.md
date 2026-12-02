# DASR：面向持续对抗训练的退化感知来源自适应重放

[English](README.md) · [攻击参数](ATTACK_PARAMETERS_zh.md) · [实现细节](docs/protocol.md) · [第三方说明](THIRD_PARTY_NOTICES.md)

DASR 在逐阶段学习新攻击的同时保持对历史攻击的防御能力。本仓库提供 DASR、七种对比方法、正逆序任务入口、可配置的验证和测试攻击，以及对已完成模型的独立评估。

## 方法与对比实现

- **DTR**：根据监控到的表现变化选择需要重放的历史任务。
- **FAR（Forgetting-aware and attack re-optimization-aware replay）**：在历史对抗缓存与针对当前模型重新生成的攻击之间选择重放来源。
- **ACD**：通过对比蒸馏、自适应温度和动态损失权重，传递上一阶段教师模型的特征信息。

| 方法 | 本仓库中的实现 |
|---|---|
| SSEAT-aligned | 对抗数据重放与跨模型一致性正则化。 |
| CRT-aligned | 已见攻击采样与 logit 正则化；包含 L2/L∞ ALR 和局部 Patch 约束分支。 |
| TRADES | 默认 KL 内层攻击及对应鲁棒目标；保留 `--trades-inner-loss ce` 选项。 |
| MART | 对抗分类与误分类感知 KL 正则化。 |
| DER++ | 固定历史对抗输入与更新前 logits 用于 MSE 蒸馏；重放分类依据缓存来源任务，对干净输入重新生成攻击。训练期间逐批更新蓄水池。 |
| GSA | 使用累积正负梯度统计，为当前与重放样本的单一 CE 目标加权；按来源任务重新生成攻击。阶段内冻结历史缓存，阶段结束后更新一次，并恢复所选 best 对应的统计量。 |
| Joint-Mean | 在每个 minibatch 内，对指定干净／攻击条件的分类损失等权求均值。 |

GSA 和 DER++ 适配类别不变、攻击变化的设定。GSA 不再重复叠加当前任务 CE；相关实现位于 `dasr_aligned/source_replay/`。

## 当前默认协议

| 项目 | 默认设置 |
|---|---|
| 训练攻击步数 | 10 |
| 验证及历史监控攻击步数 | 50 |
| 最终测试攻击步数 | 50 |
| 测试条件 | Clean、Patch、CW-L2、PGD-L2、PGD-L∞ |
| 测试样本 | 所有条件共用同一组类别均衡的 1,000 张图像 |
| 测试子集种子 | 42，与训练种子独立 |
| AutoAttack | 默认关闭；可选 standard AA-L2 和 AA-L∞ |
| best 选择 | warmup 结束后，在完整验证集上选取 |

`--test-samples 0` 使用完整测试集。启用 AutoAttack 后仍保留 standard 协议，`--test-steps` 不改变其内部迭代／查询预算。验证参数可能影响 best 选择和后续阶段训练；独立测试参数用于评估已经选出的模型。

## 环境安装

下载仓库源码，在包含 `train_DASR.py` 的目录打开终端。环境文件指定 Python 3.12、PyTorch 2.4.1、torchvision 0.19.1。

```bash
# NVIDIA / CUDA 12.1
conda env create -f environment.yml
conda activate dasr

# CPU 检查环境（二选一）
conda env create -f environment-cpu.yml
conda activate dasr-cpu
```

也可在已有 Python 环境中安装：

```bash
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-dev.txt
```

仅使用 CPU 时，将 `cu121` 改为 `cpu`。使用 pip 安装时，AutoAttack 可单独安装：

```bash
python -m pip install -r requirements-autoattack.txt
```

两个 Conda 环境文件均包含 AutoAttack。其依赖文件跟随上游仓库，实验时应记录实际安装版本／提交号。依赖库和数据集各自保留原有许可。

## 数据准备

支持 `cifar10`、`cifar100`、`imagenette`、`tiny_imagenet`。主干支持 `wrn`（默认 WRN-34-10）和 `resnet18`，均不加载预训练权重。

- CIFAR-10/100：由 torchvision 下载至 `--data-root`。
- Imagenette：使用 Imagenette-160 ImageFolder 目录；从 `train/` 中划分验证集，提供的 `val/` 作为最终测试集。
- Tiny-ImageNet：准备 `tiny-imagenet-200/train/` 和 `val/`；验证目录支持官方标注或按类别整理的目录。

```text
data/
  imagenette2-160/
    train/<class_id>/*.JPEG
    val/<class_id>/*.JPEG
```

| 数据集 | 输入尺寸 | 留出验证样本数 | L2 预算／步长 | L∞ 预算／步长 | Patch 边长 |
|---|---:|---:|---|---|---:|
| CIFAR-10/100 | 32 × 32 | 5,000 | 0.5／0.1 | 8/255／2/255 | 8 |
| Tiny-ImageNet | 64 × 64 | 5,000 | 1.0／0.2 | 8/255／2/255 | 16 |
| Imagenette | 160 × 160 | 1,000 | 2.5／0.5 | 8/255／2/255 | 40 |

攻击作用于 `[0,1]` 像素空间，归一化由模型攻击接口处理。Patch 使用局部像素替换，默认符号更新步长为 0.1。有界 CW-L2 测试使用 `c=10`、`kappa=0`、`lr=0.05` 及对应 L2 预算。

训练／验证划分由随机种子确定；监控集与测试子集分别执行类别均衡采样。`--test-samples` 不改变验证集覆盖范围。

## 训练命令

以下示例均从仓库根目录执行，使用 Imagenette、ResNet-18、batch=32、seed=42 和正序任务。不同实验使用不同 `--run-name`。在任意训练命令末尾添加 `--dry-run`，可只查看配置而不加载数据或训练。

```bash
# 完整 DASR：DTR + FAR + ACD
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

未显式填写步数的示例同样采用训练／验证／测试 10/50/50。CIFAR 实验改为 `--dataset cifar10` 或 `--dataset cifar100`、`--backbone wrn`、`--batch-size 64`；攻击预算随数据集自动设置。

Linux 下可在命令前加 `CUDA_VISIBLE_DEVICES=0` 选择显卡。PowerShell 下先设置 `$env:CUDA_VISIBLE_DEVICES="0"`，再将 Python 命令写为单行。

### 任务顺序与原入口

- 正序 `forward`：Clean → Patch → PGD-L2 → PGD-L∞。
- 逆序 `reverse`：Clean → PGD-L∞ → PGD-L2 → Patch。

逆序实验使用 `--sequence reverse` 并更换运行名。代码中 `pgd` 表示 PGD-L∞，`pgd_l2` 表示 PGD-L2。统一入口转发至以下原脚本：

| 方法 | 正序 | 逆序 |
|---|---|---|
| DASR | `train_DASR.py` | `train_DASR_clean_linf_l2_patch.py` |
| SSEAT | `train_sseat_dasr_aligned.py` | `train_sseat_clean_linf_l2_patch.py` |
| CRT | `train_crt_dasr_aligned.py` | `train_crt_clean_linf_l2_patch.py` |
| TRADES | `train_trades_clean_patch_l2_linf.py` | `train_trades_clean_linf_l2_patch.py` |
| MART | `train_mart_clean_patch_l2_linf.py` | `train_mart_clean_linf_l2_patch.py` |
| DER++ | `train_derpp_clean_patch_l2_linf.py` | `train_derpp_clean_linf_l2_patch.py` |
| GSA | `train_gsa_clean_patch_l2_linf.py` | `train_gsa_clean_linf_l2_patch.py` |
| Joint-Mean | `train_joint_clean_patch_l2_linf.py` | `train_joint_clean_linf_l2_patch.py` |

Joint-Mean 先执行 Clean 预训练，再执行联合训练；正逆序入口控制联合 minibatch 中的条件前向顺序。原有通用训练入口仍可使用。

### 训练与 best 选择

持续训练默认 Clean100 个 epoch、每种攻击 30 个 epoch；使用 SGD、momentum=0.9、weight decay=0.0005，干净／攻击峰值学习率为 0.1／0.01，warmup 后采用余弦调度，EMA decay=0.999。Joint-Mean 默认 Clean100 + Joint90。

Imagenette 示例均显式指定 batch=32；DASR 未指定 batch 时仍默认 64。best 在完整验证集的所有已见任务上按平均准确率选择，包含 Clean 和 0% 项。warmup 后才允许更新 best，分数相同保留更早检查点。默认 Clean 从第 7 个 epoch、攻击阶段从第 3 个 epoch 开始具备资格。保存的模型包含所选 EMA 参数与模型缓冲区。正式实验不要设置截断验证的诊断批次数上限。

### 重放与消融

完整 DASR 使用 `--policy dtr --ablation full --replay-source-mode fg_adaptive_lazy`。

| 参数 | 可选值／默认值 |
|---|---|
| `--replay-source-mode` | `historical`、`regenerated`、`fg_adaptive`、`fg_adaptive_lazy`（默认） |
| `--policy` | `dtr`（默认）、`random`、`uniform`、`lowest_accuracy`；无重放预设使用 `none` |
| `--drop-threshold-pp` | 1 个百分点，超过阈值触发 DTR |
| `--far-monitor-size` | 每任务 500 张验证样本 |
| `--far-history-size` | 每任务 500 张训练样本 |
| `--far-component-threshold-pp` | F/G 来源概率截断阈值，默认 0 个百分点 |
| `--ablation` | `full`、`only_cls`、`no_distillation`、`no_contrast`、`fixed_weights`、`no_queue`、`fixed_temperature`、`no_dtr` |

历史对抗样本由各任务初次学习时所选模型生成并保留。更新上一阶段参考准确率不意味着刷新历史攻击。lazy 模式在首次选用历史来源时建立训练对抗缓存并复用；监控缓存仍提前建立。

批量入口包括 `run_ablations.py`、`run_far_source_modes.py`、`run_replay_study.py`。使用前检查对应 `--help` 和 `--dry-run`；方法专属参数应传给对应训练器。

## 验证与测试攻击参数

原 `--eval-attack-steps` 现在仅控制验证／监控，最终测试通过 `--test-steps` 独立控制。

| 范围 | 参数 |
|---|---|
| 训练 | `--train-steps`／`--train-attack-steps` |
| 验证／监控 | `--val-steps`／`--validation-steps`／`--eval-attack-steps` |
| 测试 | `--test-steps`；`--test-seed` |
| PGD-L2／L∞ | `--val-pgd-l2-{steps,eps,alpha}`、`--val-pgd-linf-{steps,eps,alpha}`；测试将 `val` 换为 `test` |
| Patch | `--val-patch-{steps,size,alpha}` 及对应 `--test-patch-*` |
| CW-L2 | `--val-cw-{steps,c,kappa,lr,bound-eps}` 及对应 `--test-cw-*` |
| 测试条件 | `--test-attacks clean patch cw_l2 pgd_l2 pgd` |
| AutoAttack | `--enable-autoattack`；`--autoattack-batch-size` |

表中大括号表示分别存在的参数名。例如 `--test-pgd-l2-steps 100 --test-pgd-l2-alpha 0.1`。基础参数 `--l2-eps`、`--l2-alpha`、`--linf-eps`、`--linf-alpha`、`--patch-size` 会影响训练及继承这些设置的评估；只调整评估时使用对应的阶段参数。

### 所有攻击共用测试子集

所有最终测试条件共用同一顺序的图像 ID；`test_subset.json` 保存数据集标识、类别计数、样本索引和校验值。

- `--test-samples 1000 --test-subset-seed 42`：类别均衡子集。
- `--test-samples 0`：完整测试集。
- `--test-subset-file /path/to/test_subset.json`：复用已有索引，同时指定相同样本数。

`--autoattack-samples` 和 `--autoattack-subset-seed` 为兼容保留；统一最终测试中改用 `--test-samples` 和 `--test-subset-seed`。`--tsne-samples` 仅控制可视化样本数。

## 已完成模型的独立测试

`evaluate_attacks.py` 从原运行目录读取配置并加载最终阶段选出的 best，不重新训练或重新选 best；结果写入单独目录。请保留完整运行目录及其配置、完成状态文件。

```bash
python -u evaluate_attacks.py \
  --run-dir /path/to/completed_run --expect-method dasr \
  --data-root ./data --device cuda:0 \
  --test-steps 50 --test-samples 1000 --test-subset-seed 42 \
  --output-dir ./results/dasr_test50_s42
```

`--expect-method` 可改为 `dasr`、`sseat`、`crt`、`trades`、`mart`、`derpp`、`gsa`、`joint`。原运行目录以训练时实际打印的位置为准。等价入口为 `python run_attack_steps.py test ...`。追加 `--dry-run` 可核对配置和检查点加载，此时不加载并核验数据集。

附加参数示例：

```text
# 仅两种 PGD 改为 100 步，Patch/CW 仍使用 --test-steps（默认 50）
--test-pgd-l2-steps 100 --test-pgd-linf-steps 100

# Patch 改为 100 步、步长 0.05
--test-patch-steps 100 --test-patch-alpha 0.05

# 完整测试集，并增加 standard AutoAttack
--test-samples 0 --enable-autoattack --autoattack-batch-size 4
```

每套评估协议使用新的输出目录。独立测试中断后，使用相同命令、相同显式 `--output-dir` 并追加 `--resume`；代码会核对配置和检查点指纹。输出包括 `attack_results.json`、`attack_results.csv`、`test_subset.json`。

加载器会检查方法、最终阶段、完成记录、配置和模型形状。SSEAT/CRT 还要求 completed-stage 模型与最终 best 一致；若不一致，应核对原运行目录中的配套文件，加载器不会自动换用另一个检查点。

## 续训及旧版本迁移

使用原入口、原设置和原运行目录继续训练：

- DASR：`--resume --resume-mode epoch` 从 epoch 检查点继续；默认 task 模式从阶段边界重启未完成任务。
- SSEAT/CRT：`--resume` 从最近完成的阶段继续；SSEAT 需保留对应重放缓存。
- TRADES/MART/DER++/GSA/Joint：`--resume` 从已保存的 epoch 状态继续。

旧版本尚未完成的训练应保留原代码继续。本版新增验证配置字段并改变默认验证强度；GSA 的原生续训签名包含源码哈希，FAR 缓存也核对配置。仅将数值恢复为旧设置不足以保证原生续训兼容。已完成模型可通过独立测试入口复测，前提是原始配套元数据通过校验。

## 输出与特征图

训练目录保存配置、验证指标、best／续训检查点、资源记录和最终测试结果；不同训练器的检查点命名不同，建议保留整个运行目录。

需要采集最终测试特征时，在原生训练／已完成运行的评估命令中加入 `--plot-final-features --tsne-samples 1000 --tsne-dimensions both`。独立 `evaluate_attacks.py` 不采集特征图。已有特征缓存可重新绘图：

```bash
python plot_final_features.py --run-dir /path/to/run_with_feature_cache \
  --tsne-samples 1000 --tsne-dimensions both --feature-distance l2
```

输出包括 t-SNE 与干净／对抗特征距离分布，使用跨条件匹配的图像 ID。投影代理边界显示二维拟合代理的几何结构，不代表原分类器的精确高维决策边界。

## 检查与源码校验

```bash
python -B -m pytest -q tests --prune-test-artifacts -p no:cacheprovider
python verify_source_replay_install.py
```

测试覆盖攻击参数路由、统一测试子集、检查点加载、重放和选模。合成数据／模拟攻击测试不产生数据集性能指标；CUDA 性能结果需实际运行对应实验。

## 目录结构

```text
train_DASR.py                 DASR 训练器
train_*.py                   各方法及顺序入口
run_attack_steps.py          统一训练／测试入口
evaluate_attacks.py          独立最终 best 测试
dasr_aligned/                数据、模型、攻击及对比方法
dasr_aligned/source_replay/  GSA 统计／缓存及来源任务重放
dasr_components.py          DASR 特征蒸馏组件
far_replay.py               历史缓存与 F/G 来源路由
replay_policies.py          历史任务选择
my_functions/              网络及攻击实现
tests/                     回归测试
docs/                      协议与历史实现说明
```

## 引用与许可

正式论文引用信息在书目信息确定后补充。算法来源和外部依赖见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。当前源码未包含仓库级 LICENSE，未替第三方代码指定新许可；数据和训练检查点与源码分别提供。
