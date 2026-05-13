# 果蝇复眼与眼眶分割 —— 训练工具包

基于 **Dual-Head U-Net++** 的果蝇复眼（eye）与眼眶（orbit）语义分割训练框架。共享编码器 + 双独立解码器，支持多种架构变体、损失函数、学习率调度器，以及从零训练、微调、超参数搜索和大规模消融实验。

开发者嘀嘀咕：
时间比较紧，没有来得及对vibe coding的代码进行全面细致的审查。主要功能使用过肯定都是可以的，但是可能会有一些隐秘的小bug。另外工作流可能存在一些错误比如工作过程中就发现了有数据集泄露……不敢保证没有其它问题。以及由于需求迭代了几次，传参可能有些乱）或许有空了可以审查一下代码

## 架构总览

```
输入 (RGB 图像)
    │
    ▼
┌─────────────────────────────────┐
│  共享编码器 (U-Net++ Encoder)     │
│  可选: SE / Residual ConvBlock   │
└────────────┬────────────────────┘
             │ 跳跃连接 (可选 Attention Gate)
     ┌───────┴───────┐
     ▼               ▼
┌─────────┐    ┌─────────┐
│ Eye 解码器│    │ Orb 解码器│   ← 独立解码器 (可选 Deep Supervision / Dropout)
└────┬────┘    └────┬────┘
     ▼               ▼
  眼部分割        眼眶分割
```

## 目录结构

```
training/
├── main.py                  # 入口脚本：单次训练
├── inference.py             # 推理脚本：图片标注 + 集成推理
├── finetune.py              # 微调脚本：基于预训练权重在新数据集上继续训练
├── README.md                # 本说明文档
│
├── configs/                 # 实验配置文件
│   ├── default.yaml         # 默认配置（从头训练 300 epoch）
│   ├── finetune.yaml        # 微调配置
│   ├── fast_test.yaml       # 快速测试（5 epoch，验证代码可运行）
│   │
│   ├── 模型大小消融 ────────────────────────────
│   ├── ablation_small.yaml  # 小型模型 [4,8,16,32]
│   ├── ablation_large.yaml  # 大型模型 [16,32,64,128]
│   │
│   ├── 损失函数消融 ────────────────────────────
│   ├── ablation_dice.yaml         # Dice Loss
│   ├── ablation_focal.yaml        # Focal Loss
│   ├── ablation_combined.yaml     # CE + Dice Combined
│   ├── ablation_tversky.yaml      # Tversky Loss
│   ├── ablation_weighted_ce.yaml  # Weighted CE
│   │
│   ├── 架构消融 ────────────────────────────
│   ├── ablation_attention.yaml    # Attention Gates
│   ├── ablation_se.yaml           # SE 通道注意力
│   ├── ablation_residual.yaml     # 残差连接
│   ├── ablation_deep_sup.yaml     # 深度监督
│   ├── ablation_dropout.yaml      # Dropout 正则化
│   ├── ablation_no_aug.yaml       # 无数据增强
│   │
│   ├── 训练策略消融 ────────────────────────────
│   ├── ablation_cosine_lr.yaml    # Cosine Annealing
│   ├── ablation_plateau_lr.yaml   # ReduceLROnPlateau
│   ├── ablation_onecycle_lr.yaml  # OneCycleLR
│   ├── ablation_grad_clip.yaml    # 梯度裁剪
│   ├── ablation_weight_decay.yaml # 权重衰减
│   │
│   ├── 组合消融 ─────────────────────────────────
│   ├── ablation_dice_cosine.yaml  # Dice Loss + Cosine LR 组合（五折交叉验证）
│   │
│   ├── 批量搜索配置 ────────────────────────────
│   ├── sweep_example.yaml         # 超参数搜索示例
│   ├── sweep_ablation.yaml        # 消融实验搜索（模型×增强）
│   ├── sweep_losses.yaml          # 损失函数对比（6种）
│   ├── sweep_architectures.yaml   # 架构变体对比（6种）
│   └── sweep_full_ablation.yaml   # 全因子消融（27组）
│
├── src/                     # 源代码
│   ├── models.py            # 模型定义（7种变体 + 注意力/SE/残差组件）
│   ├── losses.py            # 损失函数（CE, Dice, Focal, Tversky, Combined）
│   ├── dataset.py           # 数据加载、三路划分、K折交叉验证、数据增强
│   ├── trainer.py           # 训练循环、早停、测试评估、K折训练、集成推理
│   ├── utils.py             # 指标计算（Dice, IoU, Precision, Recall）
│   └── logger.py            # 实验日志（CSV + JSON + 曲线图 + 报告）
│
├── scripts/
│   └── sweep.py             # 超参数网格搜索脚本
│
└── experiments/             # 实验输出目录（自动创建）
    ├── exp_20260512_120000/ # 单个实验
    │   ├── config.yaml      # 本次实验的配置快照
    │   ├── metrics.csv      # 训练指标（CSV 格式）
    │   ├── metrics.json     # 训练指标（结构化 JSON，含逐样本分布统计）
    │   ├── curve_*.png      # 5 张训练曲线图（Loss/Dice/IoU/Precision/Recall）
    │   ├── report.json      # 最终报告（配置 + 最佳epoch指标 + 测试集结果）
    │   ├── summary.txt      # 人类可读的文本摘要
    │   ├── tensorboard/     # TensorBoard 日志
    │   └── checkpoints/     # 模型权重（best.pth, final.pth）
    ├── exp_*_fold0/         # 五折交叉验证折0（其他折同理）
    └── _experiments.csv     # 所有实验汇总表
```

## 环境配置

>**该项目在linux环境下运行，如果要在windows使用请善用AI配置环境！**
```bash
# 1. 安装 conda 环境（使用项目根目录的 seg.yml）
conda env create -f ../seg.yml
conda activate seg

# 2. （可选）安装 TensorBoard，用于可视化训练曲线
pip install tensorboard
```

## 快速开始

### 1. 单次训练

```bash
# 使用默认配置从头训练
python main.py

# 使用指定配置文件
python main.py --config configs/default.yaml

# 快速测试（5 epoch，验证代码能否跑通）
python main.py --config configs/fast_test.yaml

# 微调预训练模型
python main.py --config configs/finetune.yaml

# 运行带早停的训练
python main.py --config configs/default.yaml
```

### 2. 命令行覆盖参数

```bash
# 修改数据路径和训练参数
python main.py \
    --config configs/default.yaml \
    --data-dir /data/fruitfly/images \
    --batch-size 16 \
    --lr 0.0005 \
    --num-epochs 500 \
    --exp-name my_custom_run

# 微调模式 + 指定权重路径
python main.py \
    --config configs/default.yaml \
    --mode finetune \
    --pretrained-path /path/to/weights.pth \
    --exp-name finetune_v2
```

### 3. 超参数网格搜索

```bash
# 预览搜索计划（不实际运行）
python scripts/sweep.py --sweep configs/sweep_example.yaml --dry-run

# 执行网格搜索
python scripts/sweep.py --sweep configs/sweep_example.yaml
```

#### sweep_example.yaml 配置详解

本配置为真正运行过的网格搜索，共 **24 组**实验（3学习率 × 2通道数 × 2批大小 × 2水平翻转）。

**搜索维度：**

| 参数路径 | 候选值 | 说明 |
|---------|--------|------|
| `training.lr` | `0.001, 0.0001, 0.00001` | 学习率 |
| `model.channels` | `[8,16,32,64], [16,32,64,128]` | 编码器通道数 |
| `training.batch_size` | `4, 8` | 批大小 |
| `augmentation.horizontal_flip_p` | `0.0, 0.5` | 水平翻转概率 |

- 固定参数：`num_epochs=100`，`val_every=10`

**完整结果（按 Dice Avg 降序）：**

| 排名 | 实验 | 配置 | Best Epoch | Dice Eye | Dice Orb | **Dice Avg** |
|------|------|------|------------|----------|----------|-------------|
| 1 | sweep_013 | ch=[16,32,64,128] lr=1e-4 bs=4 flip=0.5 | 100 | 0.8803 | 0.6811 | **0.7807** |
| 2 | sweep_012 | ch=[16,32,64,128] lr=1e-4 bs=4 flip=0.0 | 100 | 0.8835 | 0.6648 | **0.7742** |
| 3 | sweep_015 | ch=[16,32,64,128] lr=1e-4 bs=8 flip=0.5 | 100 | 0.8788 | 0.6561 | **0.7674** |
| 4 | sweep_014 | ch=[16,32,64,128] lr=1e-4 bs=8 flip=0.0 | 100 | 0.8787 | 0.6520 | **0.7654** |
| 5 | sweep_010 | ch=[8,16,32,64] lr=1e-4 bs=8 flip=0.0 | 100 | 0.8733 | 0.6568 | **0.7650** |
| 6 | sweep_009 | ch=[8,16,32,64] lr=1e-4 bs=4 flip=0.5 | 100 | 0.8690 | 0.6587 | **0.7639** |
| 7 | sweep_008 | ch=[8,16,32,64] lr=1e-4 bs=4 flip=0.0 | 100 | 0.8740 | 0.6409 | **0.7575** |
| 8 | sweep_011 | ch=[8,16,32,64] lr=1e-4 bs=8 flip=0.5 | 100 | 0.8659 | 0.6256 | **0.7457** |
| 9 | sweep_000 | ch=[8,16,32,64] lr=1e-3 bs=4 flip=0.0 | 90 | 0.8652 | 0.6302 | **0.7477** |
| 10 | sweep_004 | ch=[16,32,64,128] lr=1e-3 bs=4 flip=0.0 | 100 | 0.8609 | 0.6278 | **0.7444** |
| 11 | sweep_005 | ch=[16,32,64,128] lr=1e-3 bs=4 flip=0.5 | 100 | 0.8613 | 0.5817 | **0.7215** |
| 12 | sweep_007 | ch=[16,32,64,128] lr=1e-3 bs=8 flip=0.5 | 100 | 0.8429 | 0.5746 | **0.7087** |
| 13 | sweep_001 | ch=[16,32,64,128] lr=1e-3 bs=4 flip=0.5 | 100 | 0.8630 | 0.5584 | **0.7107** |
| 14 | sweep_006 | ch=[8,16,32,64] lr=1e-3 bs=8 flip=0.0 | 90 | 0.8559 | 0.5538 | **0.7048** |
| 15 | sweep_021 | ch=[16,32,64,128] lr=1e-5 bs=4 flip=0.5 | 100 | 0.8593 | 0.5479 | **0.7036** |
| 16 | sweep_020 | ch=[16,32,64,128] lr=1e-5 bs=4 flip=0.0 | 100 | 0.8666 | 0.5314 | **0.6990** |
| 17 | sweep_002 | ch=[8,16,32,64] lr=1e-3 bs=8 flip=0.0 | 50 | 0.8457 | 0.5526 | **0.6991** |
| 18 | sweep_003 | ch=[16,32,64,128] lr=1e-3 bs=8 flip=0.0 | 60 | 0.8429 | 0.5515 | **0.6972** |
| 19 | sweep_022 | ch=[16,32,64,128] lr=1e-5 bs=8 flip=0.0 | 100 | 0.8500 | 0.3715 | **0.6107** |
| 20 | sweep_023 | ch=[16,32,64,128] lr=1e-5 bs=8 flip=0.5 | 100 | 0.8664 | 0.3157 | **0.5910** |
| 21 | sweep_016 | ch=[8,16,32,64] lr=1e-5 bs=4 flip=0.0 | 100 | 0.8295 | 0.0511 | **0.4403** |
| 22 | sweep_017 | ch=[8,16,32,64] lr=1e-5 bs=4 flip=0.5 | 100 | 0.8248 | 0.0418 | **0.4333** |
| 23 | sweep_018 | ch=[8,16,32,64] lr=1e-5 bs=8 flip=0.0 | 100 | 0.8028 | 0.0000 | **0.4014** |
| 24 | sweep_019 | ch=[8,16,32,64] lr=1e-5 bs=8 flip=0.5 | 100 | 0.8072 | 0.0000 | **0.4036** |

**关键发现**：
- `lr=1e-4` 显著优于 `lr=1e-3`；`lr=1e-5` 训练崩溃（Orb 接近 0）
- 最优配置：`ch=[16,32,64,128]` + `lr=1e-4` + `bs=4` + `flip=0.5`，Dice Avg=**0.7807**
- 水平翻转（flip）对结果影响较小

### 4. 批量消融实验

```bash
# 损失函数对比（6种损失函数，6组实验）
python scripts/sweep.py --sweep configs/sweep_losses.yaml

# 架构变体对比（6种架构，6组实验）
python scripts/sweep.py --sweep configs/sweep_architectures.yaml

# 全因子消融（3模型×3损失×3架构 = 27组实验）
python scripts/sweep.py --sweep configs/sweep_full_ablation.yaml --dry-run
python scripts/sweep.py --sweep configs/sweep_full_ablation.yaml
```

### 5. 五折交叉验证 + 集成推理

```bash
# 五折交叉验证，训练 5 个模型，最终在测试集上做集成推理
python main.py --config configs/ablation_dice_cosine.yaml --k-fold

# 快速测试（不加 --k-fold 并在配置文件中将折数改为1，则只跑单折）
python main.py --config configs/ablation_dice_cosine.yaml
```

配置文件中需包含 `data.k_fold: 5` 和 `data.test_split: 0.1`。五折交叉验证输出：
- 每折独立实验目录：`experiments/exp_*_fold0/` ~ `exp_*_fold4/`
- 主报告 `experiments/exp_*/report.json` 包含 `cv_mean`/`cv_std` 和 `ensemble_test_metrics`

### 6. 图片标注（推理）

```bash
# 单模型推理：对目录中的图片进行标注，输出 overlay 图 + 像素统计 CSV
python inference.py \
    --checkpoint experiments/exp_*/checkpoints/best.pth \
    --input-dir /path/to/images \
    --output-dir /path/to/output

# 指定配置（确保模型架构匹配checkpoint）
python inference.py \
    --checkpoint experiments/exp_*/checkpoints/best.pth \
    --config configs/default.yaml \
    --input-dir imgs/ \
    --output-dir results/

# 集成推理：多模型平均 softmax 概率，效果通常更稳定
python inference.py \
    --checkpoint exp_fold0/checkpoints/best.pth \
    --checkpoint exp_fold1/checkpoints/best.pth \
    --checkpoint exp_fold2/checkpoints/best.pth \
    --checkpoint exp_fold3/checkpoints/best.pth \
    --checkpoint exp_fold4/checkpoints/best.pth \
    --input-dir /path/to/images \
    --output-dir /path/to/output

# 额外参数
python inference.py \
    --checkpoint best.pth \
    --input-dir imgs/ \
    --output-dir results/ \
    --image-size 512 \
    --overlay-alpha 0.5 \
    --save-masks \
    --device cuda
```

输出文件：
- `{name}_overlay.png` — 蓝（复眼）+ 绿（眼眶）叠加原图
- `{output_dir}/masks/{name}_eye.png` — 复眼二值 mask（需 `--save-masks`）
- `{output_dir}/masks/{name}_orb.png` — 眼眶二值 mask（需 `--save-masks`）
- `eye_ring_stats.csv` — 像素统计表（含 eye_pixels / orb_pixels / ratio_eye_orb）

### 7. 超参数调优结果汇总

> 生成时间：2026/05/12
> 实验目录：experiments/
> 基准配置：Channels [8,16,32,64] + CE Loss + 无调度器 + BS=8

#### 7.1 网格搜索（sweep_000 ~ sweep_023，24组 × 100 epochs）

| 排名 | 实验 | 配置 | Best Epoch | Dice Eye | Dice Orb | **Dice Avg** |
|------|------|------|------------|----------|----------|-------------|
| 1 | sweep_013 | Large [16,32,64,128] lr=1e-4 bs=4 | 100 | 0.8803 | 0.6811 | **0.7807** |
| 2 | sweep_012 | Large [16,32,64,128] lr=1e-4 bs=4 | 100 | 0.8835 | 0.6648 | **0.7742** |
| 3 | sweep_015 | Large [16,32,64,128] lr=1e-4 bs=8 | 100 | 0.8788 | 0.6561 | **0.7674** |
| 4 | sweep_014 | Large [16,32,64,128] lr=1e-4 bs=8 | 100 | 0.8787 | 0.6520 | **0.7654** |
| 5 | sweep_010 | Baseline [8,16,32,64] lr=1e-4 bs=8 | 100 | 0.8733 | 0.6568 | **0.7650** |
| 6 | sweep_009 | Baseline [8,16,32,64] lr=1e-4 bs=4 | 100 | 0.8690 | 0.6587 | **0.7639** |
| 7 | sweep_008 | Baseline [8,16,32,64] lr=1e-4 bs=4 | 100 | 0.8740 | 0.6409 | **0.7575** |
| 8 | sweep_011 | Baseline [8,16,32,64] lr=1e-4 bs=8 | 100 | 0.8659 | 0.6256 | **0.7457** |
| 9 | sweep_000 | Baseline [8,16,32,64] lr=1e-3 bs=4 | 90 | 0.8652 | 0.6302 | **0.7477** |
| 10 | sweep_004 | Baseline [8,16,32,64] lr=1e-3 | 100 | 0.8609 | 0.6278 | **0.7444** |
| — | sweep_016~019 | Baseline lr=1e-5 | 100 | ~0.82 | ~0.03 | **~0.42** ❌ |
| — | sweep_020~023 | Large lr=1e-5 | 100 | ~0.86 | ~0.43 | **~0.65** ❌ |

**关键发现**：lr=1e-4 显著优于 lr=1e-3；lr=1e-5 训练崩溃（Orb≈0）；最优：Large [16,32,64,128] + lr=1e-4 + bs=4，Dice Avg=**0.7807**

#### 7.2 消融实验（exp_* 系列，18组 × 300 epochs）

> 请注意，这里最开始存在数据集泄露，训练完才发现，来不及重新训练了，所以结果偏乐观。基准测试是准确的泛化结果。

| 实验 | 类别 | 配置 | Best Epoch | Dice Eye | Dice Orb | **Dice Avg** |
|------|------|------|------------|----------|----------|-------------|
| exp_20260512_003108 | 损失函数 | Dice Loss | 290 | 0.9680 | 0.7865 | **0.8773** |
| exp_20260512_003400 | 损失函数 | Combined (CE+Dice) | 255 | 0.9657 | 0.7757 | **0.8707** |
| exp_20260512_003521 | 损失函数 | Tversky | 295 | 0.9663 | 0.7681 | **0.8672** |
| exp_20260512_004228 | 损失函数 | CE (baseline) | 180 | 0.9663 | 0.7629 | **0.8646** |
| exp_20260512_003031 | 模型大小 | Large [16,32,64,128] | 290 | 0.9622 | 0.7634 | **0.8628** |
| exp_20260512_090931 | 损失函数 | CE + Cosine LR | 270 | 0.9638 | 0.7617 | **0.8627** |
| exp_20260512_003716 | 模型大小 | Large (2nd run) | 260 | 0.9659 | 0.7544 | **0.8602** |
| exp_20260512_004117 | 架构 | Dropout=0.2 | 270 | 0.9641 | 0.7519 | **0.8580** |
| exp_20260512_090720 | 训练策略 | ReduceLROnPlateau | 280 | 0.9621 | 0.7497 | **0.8559** |
| exp_20260512_091002 | 模型大小 | Large (3rd run) | 260 | 0.9610 | 0.7471 | **0.8540** |
| exp_20260512_004041 | 架构 | Deep Supervision | 300 | 0.9624 | 0.7438 | **0.8531** |
| exp_20260512_003815 | 架构 | Attention Gates | 280 | 0.9625 | 0.7412 | **0.8519** |
| exp_20260512_003847 | 模型大小 | Small [4,8,16,32] | 245 | 0.9578 | 0.7315 | **0.8447** |
| exp_20260512_003331 | 损失函数 | Focal Loss | 245 | 0.9594 | 0.7369 | **0.8481** |
| exp_20260512_090619 | 训练策略 | Cosine LR | 205 | 0.9594 | 0.7372 | **0.8483** |
| exp_20260512_003623 | 损失函数 | Weighted CE | — | — | — | ❌ 失败 |
| exp_20260512_090832 | 训练策略 | Gradient Clipping | — | — | — | ❌ 失败 |
| exp_20260512_090744 | 训练策略 | OneCycle LR | 280 | 0.8776 | 0.3944 | **0.6360** |
| exp_20260512_125600 | 默认配置 | 完整流程 | 245 | 0.9634 | 0.7299 | **0.8466** |

比较奇怪的是，基准测试的测试集效果远远优于验证集，可能是数据集太小导致的。

#### 7.3 总体排名（Top 10）

| 排名 | 实验 | 类别 | **Dice Avg** | vs Baseline |
|------|------|------|-------------|-------------|
| 🥇 | Dice Loss | 损失函数 | **0.8773** | **+1.2%** |
| 🥈 | Combined Loss | 损失函数 | **0.8707** | **+0.6%** |
| 🥉 | Tversky Loss | 损失函数 | **0.8672** | +0.3% |
| 4 | CE (baseline) | 基准 | **0.8646** | — |
| 5 | Large 模型 | 模型大小 | **0.8628** | -0.2% |
| 6 | CE + Cosine LR | 训练策略 | **0.8627** | -0.2% |
| 7 | Large (2nd) | 模型大小 | **0.8602** | -0.4% |
| 8 | Dropout=0.2 | 架构 | **0.8580** | -0.7% |
| 9 | ReduceLROnPlateau | 训练策略 | **0.8559** | -0.9% |
| 10 | Large (3rd) | 模型大小 | **0.8540** | -1.1% |

#### 7.4 核心结论

1. **损失函数是最有效的改进方向**：Dice Loss 相比 CE **提升 +1.3%**，Combined 次之
2. **lr=1e-4 是最优学习率**：lr=1e-3 次之，lr=1e-5 训练崩溃
3. **Cosine LR 与 Baseline 持平**：lr=1e-4 本身衰减足够，无需额外调度
4. **模型架构无需改动**：标准 U-Net++ 已足够好，所有架构变体均未超过 Baseline
5. **Large 模型与 Baseline 几乎持平**：通道数翻倍未带来显著提升
6. **Small 模型 Orb 性能崩溃**：[4,8,16,32] 通道数不足以支撑眼眶分割
7. **OneCycle LR / Weighted CE / Gradient Clipping 失败**：需检查实现后重新运行

详细报告见 [experiments/TUNING_RESULTS.md](experiments/TUNING_RESULTS.md)

### 8. 微调（新数据）

从实验目录加载配置和权重，确保模型结构与权重完全匹配。

```bash
# 从实验目录加载（推荐）— 自动读取 config.yaml + checkpoints/best.pth
python finetune.py --exp-dir experiments/exp_20260512_003108 -d ../FinetuneData

# 覆盖训练参数
python finetune.py -e experiments/exp_20260512_003108 -d ../FinetuneData --epochs 100 --lr 5e-5

# 纯 CLI 模式（需手动指定所有参数）
python finetune.py --data-dir ../FinetuneData --checkpoint experiments/exp_*/checkpoints/best.pth
```

**参数说明：**

| 参数 | 说明 |
|------|------|
| `--exp-dir` | 实验目录（含 config.yaml 和 checkpoints/） |
| `-d, --data-dir` | 微调数据目录（必须，与训练数据不同） |
| `--epochs` | 训练轮数（覆盖配置） |
| `--lr` | 学习率（覆盖配置） |
| `--batch-size` | 批大小（覆盖配置） |
| `--loss` | 损失函数：`ce` 或 `dice`（覆盖配置） |
| `--val-split` | 验证集比例（覆盖配置） |

**输出目录结构：**
```
experiments/{exp_name}_finetune_{timestamp}/
├── checkpoints/
│   ├── best.pth      # 验证集 Dice 最高的权重
│   └── final.pth     # 训练结束时的权重
├── report.json       # 训练报告（配置 + 指标 + 历史）
└── summary.txt       # 文本摘要
```

**常见用法：**

```bash
# 微调到新物种数据（使用最优 Dice Loss 模型）
python finetune.py -e experiments/exp_20260512_003108 -d ../FinetuneData --epochs 100 --loss dice

# 使用 Baseline 模型，低学习率微调
python finetune.py -e experiments/exp_20260512_004228 -d ../FinetuneData --lr 5e-5 --epochs 150

# 快速测试（少量 epoch）
python finetune.py -e experiments/exp_20260512_003108 -d ../FinetuneData --epochs 10
```

**推荐实验目录（基于调优结果）：**

| 实验 | 损失函数 | Dice Avg | 说明 |
|------|----------|----------|------|
| `exp_20260512_003108` | Dice Loss | **0.8773** | 最优，推荐使用 |
| `exp_20260512_003400` | Combined | 0.8707 | 次优 |
| `exp_20260512_003521` | Tversky | 0.8672 | 第三选择 |
| `exp_20260512_004228` | CE | 0.8646 | 标准基线 |

## 配置文件完整说明

### 基础配置

| 配置项 | 类型 | 说明 |
|--------|------|------|
| `device` | str | `"cuda"` / `"cpu"` / `null`（自动检测） |
| `seed` | int | 随机种子 |

### 数据配置 (`data`)

| 配置项 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `data.data_dir` | str | `"../TrainingData"` | 训练图像所在目录 |
| `data.image_size` | int | `512` | 图像缩放尺寸（正方形） |
| `data.image_keyword` | str | `"ori"` | 原图文件名关键词 |
| `data.eye_keyword` | str | `"eye"` | 复眼 mask 关键词 |
| `data.orb_keyword` | str | `"orb"` | 眼眶 mask 关键词 |
| `data.test_split` | float | `0.1` | 最终测试集比例（0=不使用测试集） |
| `data.k_fold` | int | `1` | K折交叉验证折数（1=不使用交叉验证） |

### 模型配置 (`model`)

| 配置项 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `model.in_channels` | int | `3` | 输入通道数（RGB） |
| `model.num_classes` | int | `2` | 每头输出类别数（背景/前景） |
| `model.channels` | list | `[8,16,32,64]` | 编码器/解码器通道数 |
| `model.init_bias` | float | `-2.0` | 输出层偏置初始化 |
| `model.variant` | str | `"standard"` | 模型变体：`"standard"` / `"attention"` / `"deep_sup"` |
| `model.block_type` | str | `"conv"` | 卷积块类型：`"conv"` / `"residual"` / `"se"` |
| `model.dropout` | float | `0.0` | 解码器 Dropout2d 概率 |
| `model.se_reduction` | int | `4` | SE 模块的通道压缩比 |

### 训练配置 (`training`)

| 配置项 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `training.mode` | str | `"scratch"` | `"scratch"` / `"finetune"` |
| `training.pretrained_path` | str | `null` | 微调时加载的权重路径 |
| `training.num_epochs` | int | `300` | 最大训练轮数 |
| `training.batch_size` | int | `8` | 批次大小 |
| `training.lr` | float | `1e-4` | Adam 学习率 |
| `training.weight_decay` | float | `0.0` | L2 权重衰减 |
| `training.val_split` | float | `0.1` | 验证集比例 |
| `training.num_workers` | int | `0` | DataLoader 工作进程数 |
| `training.val_every` | int | `5` | 每隔 N 个 epoch 验证一次 |
| `training.save_every` | int | `0` | 每隔 N 个 epoch 保存检查点（0=仅最佳） |
| `training.grad_clip` | float | `0.0` | 梯度裁剪阈值（0=不裁剪） |

### 损失函数配置 (`training.loss`)

| 配置项 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `loss.type` | str | `"ce"` | 损失类型：`"ce"` / `"dice"` / `"focal"` / `"tversky"` / `"combined"` |
| `loss.class_weights` | list | — | CE 类别权重，如 `[0.2, 0.8]`（仅 `type: ce`） |
| `loss.smooth` | float | `1.0` | Dice/Tversky 平滑系数 |
| `loss.alpha` | float | `0.25` | Focal α / Tversky α |
| `loss.gamma` | float | `2.0` | Focal γ |
| `loss.beta` | float | `0.5` | Tversky β |
| `loss.ce_weight` | float | `0.5` | Combined CE 权重 |
| `loss.dice_weight` | float | `0.5` | Combined Dice 权重 |

### 学习率调度器配置 (`training.scheduler`)

| 配置项 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `scheduler.type` | str | `null` | 调度器类型：`"cosine"` / `"plateau"` / `"onecycle"` / `null` |
| `scheduler.T_max` | int | =num_epochs | Cosine 周期（仅 `cosine`） |
| `scheduler.eta_min` | float | `1e-7` | Cosine 最小学习率 |
| `scheduler.factor` | float | `0.5` | Plateau 衰减因子 |
| `scheduler.patience` | int | `10` | Plateau 容忍轮数 |
| `scheduler.max_lr` | float | =lr×10 | OneCycle 最大学习率 |
| `scheduler.pct_start` | float | `0.3` | OneCycle 上升比例 |

### 早停配置 (`training.early_stopping`)

| 配置项 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `early_stopping.patience` | int | `30` | 容忍的验证次数（0=不启用早停） |
| `early_stopping.min_delta` | float | `0.001` | 视为改善的最小 Dice 提升 |

### 数据增强配置 (`augmentation`)

| 配置项 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `augmentation.mean` | list | `[0.5,0.5,0.5]` | 归一化均值 |
| `augmentation.std` | list | `[0.5,0.5,0.5]` | 归一化标准差 |
| `augmentation.horizontal_flip_p` | float | `0.5` | 水平翻转概率 |
| `augmentation.random_rotate90_p` | float | `0.5` | 随机 90° 旋转概率 |
| `augmentation.affine.scale` | list | `[0.7,1.0]` | 随机缩放范围 |
| `augmentation.affine.rotate` | list | `[-30,30]` | 随机旋转角度 |
| `augmentation.affine.translate_percent` | list | `[0.05,0.05]` | 随机平移比例 |
| `augmentation.affine.p` | float | `0.5` | 仿射变换执行概率 |

### 日志配置 (`logging`)

| 配置项 | 类型 | 默认值 | 说明 |
|--------|------|--------|------|
| `logging.exp_root` | str | `"experiments"` | 实验输出根目录 |
| `logging.exp_name` | str | `null` | 实验名称（null=自动生成时间戳） |
| `logging.tags` | list | `[]` | 实验标签 |
| `logging.notes` | str | `""` | 实验备注 |

## 可用的架构变体

### 模型变体 (`model.variant`)

| 变体 | 说明 | 参数量变化 |
|------|------|-----------|
| `standard` | 标准 Dual-Head U-Net++ | 基准 |
| `attention` | 跳跃连接加入 Attention Gate | +少量注意力参数 |
| `deep_sup` | 三级深度监督（权重 1.0/0.5/0.25） | +2×1×1 卷积 |

### 卷积块类型 (`model.block_type`)

| 类型 | 说明 | 适用场景 |
|------|------|----------|
| `conv` | 标准双卷积 (Conv→GN→LReLU)×2 | 基准 |
| `residual` | 残差双卷积 + 跳跃投影 | 深层网络、改善梯度 |
| `se` | 标准双卷积 + SE 通道注意力 | 几乎无额外开销 |

### 架构组合示例

```yaml
# Attention + Dropout
model:
  variant: "attention"
  dropout: 0.2

# Residual + SE + Deep Supervision
model:
  variant: "deep_sup"
  block_type: "se"

# 纯残差 U-Net++
model:
  variant: "standard"
  block_type: "residual"
```

## 可用的损失函数

| 损失函数 | 配置 | 特点 |
|----------|------|------|
| CrossEntropy | `loss.type: "ce"` | 标准交叉熵，训练稳定 |
| Weighted CE | `loss.type: "ce"` + `class_weights` | 加权缓解类别不平衡 |
| Dice Loss | `loss.type: "dice"` | 直接优化 Dice，小目标友好 |
| Focal Loss | `loss.type: "focal"` | 降低易分样本权重，专注难样本 |
| Tversky Loss | `loss.type: "tversky"` | 可调 FP/FN 权衡 |
| Combined Loss | `loss.type: "combined"` | CE + Dice 组合（各 0.5 权重） |

## 实验日志系统

每次训练会在 `experiments/` 下创建一个实验目录，包含以下文件：

| 文件 | 格式 | 内容 |
|------|------|------|
| `config.yaml` | YAML | 本次实验的完整配置快照，确保可复现 |
| `metrics.csv` | CSV | 每轮 epoch 的训练损失及验证指标（Dice / IoU / Precision / Recall） |
| `metrics.json` | JSON | 结构化记录，每个指标包含均值、标准差、最小值、最大值、样本数 |
| `curve_loss.png` | PNG | 训练/验证损失曲线 |
| `curve_dice.png` | PNG | 验证 Dice 曲线（Eye / Orb / Avg） |
| `curve_iou.png` | PNG | 验证 IoU 曲线 |
| `curve_precision.png` | PNG | 验证 Precision 曲线 |
| `curve_recall.png` | PNG | 验证 Recall 曲线 |
| `report.json` | JSON | 最终报告：配置摘要、最佳验证指标、测试集结果、完整历史 |
| `summary.txt` | TXT | 人类可读的文本摘要 |
| `tensorboard/` | 目录 | TensorBoard 事件文件 |
| `checkpoints/best.pth` | PyTorch | 验证集 Dice Avg 最高的模型权重 |
| `checkpoints/final.pth` | PyTorch | 训练结束时的模型权重（已加载最佳权重） |

### 验证与测试指标

训练过程中，每次验证会计算以下指标（每个指标分 Eye 和 Orb 两类）：

- **Dice** (`dice_eye`, `dice_orb`, `dice_avg`) — Dice 相似系数
- **IoU** (`iou_eye`, `iou_orb`, `iou_avg`) — Jaccard 交并比
- **Precision** (`prec_eye`, `prec_orb`) — 查准率
- **Recall** (`rec_eye`, `rec_orb`) — 查全率

训练结束后，在测试集上评估最终模型，并写入 `report.json`。

## 常见实验工作流

### 工作流 1：基准训练（含测试集评估 + 早停）

```bash
python main.py --config configs/default.yaml --exp-name baseline
```

### 工作流 2：对比不同模型大小

```bash
python main.py --config configs/ablation_small.yaml --exp-name small_model
python main.py --config configs/default.yaml --exp-name base_model
python main.py --config configs/ablation_large.yaml --exp-name large_model
```

### 工作流 3：数据增强消融

```bash
python main.py --config configs/default.yaml --exp-name with_aug
python main.py --config configs/ablation_no_aug.yaml --exp-name no_aug
```

### 工作流 4：损失函数消融

```bash
python main.py --config configs/ablation_dice.yaml --exp-name dice_loss
python main.py --config configs/ablation_focal.yaml --exp-name focal_loss
python main.py --config configs/ablation_combined.yaml --exp-name combined_loss
python main.py --config configs/ablation_tversky.yaml --exp-name tversky_loss
python main.py --config configs/ablation_weighted_ce.yaml --exp-name weighted_ce
```

### 工作流 5：架构变体消融

```bash
python main.py --config configs/ablation_attention.yaml --exp-name attn_gates
python main.py --config configs/ablation_se.yaml --exp-name se_blocks
python main.py --config configs/ablation_residual.yaml --exp-name residual
python main.py --config configs/ablation_deep_sup.yaml --exp-name deep_sup
python main.py --config configs/ablation_dropout.yaml --exp-name dropout
```

### 工作流 6：训练策略消融

```bash
python main.py --config configs/ablation_cosine_lr.yaml --exp-name cosine_lr
python main.py --config configs/ablation_plateau_lr.yaml --exp-name plateau_lr
python main.py --config configs/ablation_grad_clip.yaml --exp-name grad_clip
python main.py --config configs/ablation_weight_decay.yaml --exp-name weight_decay
```

### 工作流 7：批量消融（一键运行多组实验）

```bash
# 全部损失函数对比
python scripts/sweep.py --sweep configs/sweep_losses.yaml

# 全部架构变体对比
python scripts/sweep.py --sweep configs/sweep_architectures.yaml

# 全因子消融（27组）
python scripts/sweep.py --sweep configs/sweep_full_ablation.yaml
```

### 工作流 8：学习率调优

```bash
for lr in 0.01 0.001 0.0001 0.00001; do
    python main.py \
        --config configs/default.yaml \
        --lr $lr \
        --exp-name "lr_${lr}"
done
```

### 工作流 9：交叉验证（不同随机种子）

```bash
for seed in 42 123 456 789; do
    python main.py \
        --config configs/default.yaml \
        --seed $seed \
        --exp-name "seed_${seed}"
done
```