# Project 2 — Task 1: Train a Neural Network on CIFAR-10

**姓名:**（请填写）  
**学号:**（请填写）  
**GitHub 链接:**（请填写）  
**模型权重链接:**（请填写）

---

## 1. 任务概述

本任务要求在 CIFAR-10 数据集上搭建并训练卷积神经网络，进行图像分类。任务包含以下要点：

- 网络必须包含全连接层、2D 卷积层、2D 池化层、激活函数
- 网络至少选用 BatchNorm / Dropout / 残差连接中的一项
- 系统地进行超参数调优实验：不同滤波器数量、不同正则化/Loss、不同激活函数
- 尝试不同优化器并对比性能
- 可视化滤波器，分析网络学到的特征

---

## 2. 数据集

CIFAR-10 包含 60,000 张 32×32 彩色图像，分为 10 个类别（飞机、汽车、鸟、猫、鹿、狗、青蛙、马、船、卡车），每类 6,000 张。训练集 50,000 张，测试集 10,000 张。

数据预处理：`ToTensor()` + `Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])`，将像素值归一化到 `[-1, 1]`。

![CIFAR-10 Dataset](../PJ2_2026/pic/CIFAR-10.png)

---

## 3. 网络架构（MyCNN）

### 整体结构

| 模块 | 层 | 输入 → 输出 | 空间尺寸 |
|------|-----|-------------|----------|
| Block 1 | Conv→BN→ReLU→Conv→BN→ReLU→MaxPool→Dropout | 3 → c | 32→16 |
| Block 2 | 同上 | c → 2c | 16→8 |
| Block 3 | 同上 | 2c → 4c | 8→4 |
| Block 4 | 同上 | 4c → 8c | 4→2 |
| Block 5 | Conv→BN→ReLU→Conv→BN→ReLU→MaxPool→Dropout | 8c → 8c | 2→1 |
| Classifier | Flatten → Linear(8c, 512) → ReLU → Dropout → Linear(512, 10) | — | — |

其中 `c = base_channels`，默认为 64。

### 满足任务要求

| 要求 | 实现方式 |
|------|---------|
| Fully-Connected Layer | Classifier 中两层 Linear |
| 2D Convolutional Layer | 每个 Block 中两个 Conv2d (kernel=3, padding=1) |
| 2D Pooling Layer | 每个 Block 末尾 MaxPool2d (kernel=2, stride=2) |
| Activations | ReLU / LeakyReLU / GELU / SiLU（可配置） |
| Batch-Norm | 每个 Conv 后接 BatchNorm2d（可开关） |
| Dropout | 每个 Block 末尾 + Classifier 中（可开关） |

---

## 4. 基线实验

### 配置

| 超参数 | 值 |
|--------|-----|
| base_channels | 64 |
| 激活函数 | ReLU |
| BatchNorm | ✓ |
| Dropout (rate=0.3) | ✓ |
| 优化器 | Adam (lr=0.001) |
| 正则化 | L2 (weight_decay=1e-4) |
| 学习率调度 | CosineAnnealingLR (T_max=50) |
| Batch Size | 128 |
| Epochs | 50 |

### 训练曲线

![Baseline Training Curves](training_curves_baseline.png)

### 测试集结果

![Baseline Results](baseline.png)

基线模型在 CIFAR-10 验证集上达到约 **90.2%** 的准确率。下面通过四组对照实验，系统优化各超参数。

---

## 5. 实验 A：不同滤波器数量

固定其他参数，仅改变 `base_channels`，比较 c = 32, 64, 96, 128 的网络性能。

### 参数量对比

| base_channels | 可训练参数量 |
|:-------------:|:-----------:|
| 32 | ~1.7M |
| 64 | ~6.8M |
| 96 | ~15.4M |
| 128 | ~27.3M |

### 验证准确率对比

![Experiment A: Accuracy Comparison](expA_channels/comparison_acc.png)

![Experiment A: Loss Comparison](expA_channels/comparison_loss.png)

### 结果汇总

| base_channels | 最佳验证准确率 |
|:-------------:|:-------------:|
| 32 | 88.33% |
| 64 | 90.21% |
| 96 | 90.95% |
| 128 | **91.57%** |

### 分析

随着通道数增加，模型容量增大，验证准确率持续提升。c=128 达到最高 91.57%，但参数量也增长到 27.3M。c=96 以约一半的参数量（15.4M）达到 90.95%，性价比最高。通道数越多，模型越容易过拟合，但 Dropout 和 BatchNorm 起到了一定的正则化作用。

---

## 6. 实验 B：不同 Loss 函数与正则化

固定 base_channels=64、ReLU、Adam，比较四种正则化策略。

### 验证准确率对比

![Experiment B: Comparison](expB_regularization/comparison.png)

### 结果汇总

| 正则化方式 | 最佳验证准确率 |
|-----------|:-------------:|
| 无正则化 | 90.02% |
| L2 (weight_decay=1e-4) | 90.33% |
| L1 (λ=1e-5) | 90.52% |
| Label Smoothing (0.1) + L2 | **90.54%** |

### 分析

- **无正则化**表现最差（90.02%），说明存在一定过拟合。
- **L2 权重衰减**将准确率提升至 90.33%，通过约束权重范数抑制过拟合。
- **L1 正则化**达到 90.52%，L1 倾向于产生稀疏权重，在本任务中也有效。
- **Label Smoothing + L2** 表现最佳（90.54%），标签平滑通过软化 one-hot 标签（`y_smooth = (1-α)·y + α/K`），减少模型对训练标签的过度自信。

---

## 7. 实验 C：不同激活函数

固定 base_channels=64、Adam、L2，比较四种激活函数。

### 验证准确率对比

![Experiment C: Comparison](expC_activations/comparison.png)

### 结果汇总

| 激活函数 | 最佳验证准确率 |
|---------|:-------------:|
| ReLU | 90.80% |
| LeakyReLU | 90.44% |
| GELU | **91.04%** |
| SiLU (Swish) | 90.90% |

### 分析

- **GELU** 表现最佳（91.04%），其平滑的非线性特性（`x·Φ(x)`）在深层网络中比 ReLU 的硬截断更有利。
- **SiLU/Swish**（90.90%）也优于 ReLU，验证了光滑激活函数的优势。
- **LeakyReLU**（90.44%）略低于 ReLU，说明在本任务中负半轴的小斜率并未带来额外收益。
- GELU 相比 ReLU 提升了约 0.24%，且训练更稳定。

---

## 8. 实验 D：不同优化器

固定 base_channels=64、ReLU、L2，比较四种优化器。

### 验证准确率对比

![Experiment D: Comparison](expD_optimizers/comparison.png)

### 结果汇总

| 优化器 | 学习率 | 最佳验证准确率 |
|--------|:-----:|:-------------:|
| Adam | 0.001 | **90.80%** |
| SGD + Momentum (Nesterov) | 0.01 | 89.44% |
| RMSprop | 0.001 | 86.03% |
| AdamW | 0.001 | 89.99% |

### 分析

- **Adam** 以 90.80% 领先，其自适应学习率机制在训练初期收敛最快。
- **AdamW**（89.99%）将权重衰减与自适应学习率解耦，但本任务中未超过 Adam。
- **SGD + Momentum（Nesterov）**（89.44%）训练初期较慢，但后期趋于稳定，需要更精细的学习率调参。
- **RMSprop**（86.03%）表现最差，可能是 `α=0.99` 的默认衰减率不适合此任务。

---

## 9. 滤波器可视化

对训练后的最佳模型，提取第一层卷积核（64 个 3×3 滤波器，每个有 RGB 3 个通道）进行可视化：

![First Layer Filters](filters_baseline.png)

可以看到，第一层滤波器学到了：
- **边缘检测器**：不同方向的边缘（水平、垂直、斜向）
- **颜色检测器**：对特定颜色敏感的滤波器
- **纹理检测器**：Gabor-like 的纹理模式

这与人类视觉初级皮层（V1）的功能组织类似，说明网络从数据中自动学到了有意义的低级视觉特征。

---

## 10. 总结与最佳模型

### 各实验最佳配置

| 实验 | 最佳配置 | 验证准确率 |
|------|---------|:---------:|
| A: 滤波器数量 | channels=128 | **91.57%** |
| B: 正则化/Loss | LabelSmoothing + L2 | 90.54% |
| C: 激活函数 | GELU | 91.04% |
| D: 优化器 | Adam | 90.80% |

### 最优组合建议

综合所有实验结果，最佳模型配置为：

| 超参数 | 最优选择 |
|--------|---------|
| base_channels | 128（若资源允许）/ 96（性价比最优） |
| 激活函数 | GELU |
| 正则化 | Label Smoothing (0.1) + L2 (weight_decay=1e-4) |
| 优化器 | Adam (lr=0.001) |
| 学习率调度 | CosineAnnealingLR |
| BatchNorm | ✓ |
| Dropout | rate=0.3 |

### 关键发现

1. **模型容量**对性能影响最大——增大通道数从 88.33% 提升到 91.57%（+3.24%）。
2. **激活函数**选择很重要——GELU 比 ReLU 提升 0.24%，光滑激活函数更有优势。
3. **正则化**能稳定提升约 0.5%——Label Smoothing 对 CIFAR-10 尤其有效。
4. **Adam** 是最高效的优化器，自适应学习率大幅简化调参。
5. 第一层滤波器学到了类似 V1 皮层的边缘和颜色特征，验证了 CNN 的表征学习能力。

---

## 附录：实验环境

- **框架:** PyTorch
- **GPU:** NVIDIA GPU (CUDA)
- **代码链接:**（请填写 GitHub 链接）
- **模型权重:**（请填写 Google Drive / 网盘链接）
