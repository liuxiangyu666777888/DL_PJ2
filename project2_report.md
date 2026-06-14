# Project 2: Neural Network and Deep Learning

**姓名：** 请填写  
**学号：** 请填写  
**代码仓库链接：** https://github.com/liuxiangyu666777888/DL_PJ2  
**数据集链接：** https://www.cs.toronto.edu/~kriz/cifar.html  
**模型权重链接：** 请填写可访问的网盘或云盘链接（百度网盘/Google Drive 等）  

> 提交说明：根据 `project_2_2026.pdf`，最终提交的 PDF 必须包含姓名、学号、代码链接、数据集链接和训练好模型权重的下载链接。代码链接已填入，姓名、学号和模型权重链接需在提交前替换为真实信息。

---

## 目录

- [1. 数据集与预处理](#1-数据集与预处理)
- [Part I: Task 1 - Train a Network on CIFAR-10](#part-i-task-1---train-a-network-on-cifar-10)
- [Part II: Task 2 - Batch Normalization](#part-ii-task-2---batch-normalization)
- [总结与讨论](#总结与讨论)
- [参考文献](#参考文献)
- [附录：提交材料与文件位置](#附录提交材料与文件位置)

---

## 1. 数据集与预处理

本项目的两个任务均基于 **CIFAR-10** 数据集完成。CIFAR-10 包含 60,000 张 `32 x 32 x 3` 彩色图像，共 10 个类别，每类 6,000 张；其中 50,000 张用于训练，10,000 张构成官方测试集。由于该数据集规模适中、类别明确且分辨率较低，它是研究卷积神经网络结构设计、训练策略以及优化稳定性的经典基准。

本文采用的预处理流程如下：

- `ToTensor()`
- `Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])`

该归一化策略将像素值线性映射到近似 `[-1, 1]` 区间，有助于控制不同通道的数值尺度，改善梯度传播的稳定性，并加快训练收敛。

![CIFAR-10 Dataset](PJ2_2026/pic/CIFAR-10.png)

---

## Part I: Task 1 - Train a Network on CIFAR-10

> **任务占比：60%**  
> 本部分要求在 CIFAR-10 上设计并训练一个卷积神经网络，报告所构造网络的结构、在数据集上达到的最佳测试误差，并围绕结构设计与优化策略开展清晰的对照实验。

### I.1 作业要求与本文对应关系

根据作业说明，Task 1 需要覆盖网络基本组件、至少一种扩展组件、若干优化策略以及一定的可视化分析。本文各部分与评分要求的对应关系如下。

| 作业要求 | 本文对应内容 |
|---|---|
| Fully-Connected layer | I.2 中分类器部分的线性层 |
| 2D convolutional layer | I.2 中各卷积块的 `Conv2d` |
| 2D pooling layer | I.2 中各卷积块末尾的 `MaxPool2d` |
| Activations | I.2、I.6 中的 ReLU / LeakyReLU / GELU / SiLU |
| 至少一种扩展组件 | I.2 中的 BatchNorm 与 Dropout |
| 不同 neurons / filters | I.4 |
| 不同 loss / regularization | I.5 |
| 不同 activations | I.6 |
| 不同 optimizers | I.7 |
| 网络 insight / visualization | I.8 的滤波器可视化 |

因此，I.4 至 I.7 的四组实验分别对应 PDF 中要求的四类优化尝试，而 I.8 对应“reveal the insights of your network”的可视化要求。

### I.2 网络结构设计：MyCNN

Task 1 采用自定义卷积神经网络 `MyCNN`。整体结构由五个卷积块和一个两层全连接分类器组成。每个卷积块均包含两层卷积，并结合 Batch Normalization、非线性激活、最大池化和 Dropout，以兼顾表示能力、训练稳定性和泛化性能。

| 模块 | 层结构 | 通道变化 | 空间尺寸变化 |
|---|---|---|---|
| Block 1 | Conv -> BN -> Act -> Conv -> BN -> Act -> MaxPool -> Dropout | 3 -> c | 32 -> 16 |
| Block 2 | Conv -> BN -> Act -> Conv -> BN -> Act -> MaxPool -> Dropout | c -> 2c | 16 -> 8 |
| Block 3 | Conv -> BN -> Act -> Conv -> BN -> Act -> MaxPool -> Dropout | 2c -> 4c | 8 -> 4 |
| Block 4 | Conv -> BN -> Act -> Conv -> BN -> Act -> MaxPool -> Dropout | 4c -> 8c | 4 -> 2 |
| Block 5 | Conv -> BN -> Act -> Conv -> BN -> Act -> MaxPool -> Dropout | 8c -> 8c | 2 -> 1 |
| Classifier | Flatten -> Linear(8c, 512) -> Act -> Dropout -> Linear(512, 10) | - | - |

其中 `c = base_channels`，默认取 64。该结构满足作业要求中的全部核心组件，并同时使用了 **BatchNorm** 和 **Dropout** 作为扩展结构。相比直接使用浅层网络或单纯堆叠卷积层，这种分块式设计更有利于逐步扩大感受野，并通过归一化和随机失活缓解深层训练中的数值不稳定与过拟合问题。

### I.3 基线设置与评估协议

Task 1 的基线实验采用如下超参数设置：

| 超参数 | 取值 |
|---|---|
| `base_channels` | 64 |
| Activation | ReLU |
| BatchNorm | Yes |
| Dropout | Yes, rate = 0.3 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Regularization | L2 (`weight_decay=1e-4`) |
| LR Scheduler | CosineAnnealingLR (`T_max=50`) |
| Batch Size | 128 |
| Epochs | 50 |

![Baseline Training Curves](task1_results/training_curves_baseline.png)

需要说明的是，Task 1 当前实现中用于评估的 `val_loader` 由 `train=False` 构造，实际对应 **CIFAR-10 官方测试集**。因此，训练日志中沿用的 `val_acc` 命名在本文中统一解释为 **测试准确率**。从更加严格的实验规范出发，理想做法应当是在训练集内部再划分独立验证集，再仅在最终阶段报告测试结果；但就当前代码实现而言，本文报告的最优数字应理解为官方测试划分上的性能。

在该设置下，基线模型达到约 **90.21%** 的测试准确率，说明所构建的 CNN 已具备较强的图像分类能力，可作为后续对照实验的参考起点。

### I.4 Experiment A: Number of Filters / Model Capacity

本实验考察不同 `base_channels` 设置对模型容量和测试性能的影响，以分析网络宽度与分类精度之间的关系。

| `base_channels` | 参数量（约） | 最优测试准确率 |
|---:|---:|---:|
| 32 | 1.7M | 88.33% |
| 64 | 6.8M | 90.21% |
| 96 | 15.4M | 90.95% |
| 128 | 27.3M | **91.57%** |

![Exp A: Accuracy](task1_results/expA_channels/comparison_acc.png)

**分析。**  
随着通道数增加，模型的表示容量显著提升，测试准确率也呈稳定上升趋势，说明在当前任务下，网络宽度仍然是限制性能的重要因素。`channels=128` 取得了最高的测试准确率 91.57%，对应的**最佳测试误差为 8.43%**。不过，更高精度是以更高参数量为代价获得的：从 `channels=32` 到 `channels=128`，参数规模增加了一个数量级以上。因此，如果同时考虑模型复杂度与部署成本，`channels=96` 所提供的 90.95% 测试准确率构成了更平衡的性能-复杂度折中。

### I.5 Experiment B: Loss Function and Regularization

本实验比较不同损失函数与正则化方式对泛化性能的影响。

| 设置 | 最优测试准确率 |
|---|---:|
| No Regularization | 90.02% |
| L2 Weight Decay | 90.33% |
| L1 Regularization | 90.52% |
| Label Smoothing + L2 | **90.54%** |

![Exp B: Comparison](task1_results/expB_regularization/comparison.png)

**分析。**  
与“无正则化”相比，所有正则化策略都带来了轻微但相对稳定的提升，表明模型已具有较强的训练集拟合能力，而测试性能的进一步改善主要依赖于对过度自信预测和参数复杂度的抑制。其中，`Label Smoothing + L2` 达到最佳结果，这说明软化监督信号与权重衰减的组合有助于提高决策边界的平滑性和稳健性。然而，这一组实验的提升幅度整体有限，也意味着在本任务设定下，**网络结构和模型容量**比损失函数层面的微调更具有决定性影响。

### I.6 Experiment C: Activation Functions

本实验考察不同激活函数对模型性能的影响。

| 激活函数 | 最优测试准确率 |
|---|---:|
| ReLU | 90.80% |
| LeakyReLU | 90.44% |
| GELU | **91.04%** |
| SiLU (Swish) | 90.90% |

![Exp C: Comparison](task1_results/expC_activations/comparison.png)

**分析。**  
平滑型激活函数整体略优于传统 ReLU，尤其是 GELU 取得了最优结果。其可能原因在于，GELU 采用连续且非硬截断的门控形式，在保留非线性的同时避免了 ReLU 在零点附近的不连续性，从而更有利于梯度传播和细粒度特征建模。SiLU 也表现出与 ReLU 相近甚至略优的性能，而 LeakyReLU 在当前设置下并未体现明显优势。该结果表明，激活函数虽然不是影响性能的主导因素，但确实会对优化动态与最终测试精度产生可观影响。

### I.7 Experiment D: Optimizers

本实验比较不同优化器在相同模型和近似训练预算下的表现。

| Optimizer | Learning Rate | 最优测试准确率 |
|---|---:|---:|
| Adam | 0.001 | **90.80%** |
| SGD + Momentum (Nesterov) | 0.01 | 89.44% |
| RMSprop | 0.001 | 86.03% |
| AdamW | 0.001 | 89.99% |

![Exp D: Comparison](task1_results/expD_optimizers/comparison.png)

**分析。**  
在当前实验配置下，Adam 取得了最优结果，并呈现出较快且较稳定的早期收敛行为。AdamW 虽然从机制上将权重衰减与自适应更新解耦，但在当前超参数下并未超过 Adam；这说明优化器的理论优势并不必然自动转化为更好的测试性能。`SGD + Momentum` 的结果低于预期，反映出其对学习率、训练轮数和调度策略更加敏感，而 RMSprop 在当前网络和数据设置下表现最弱。整体来看，这组实验表明：**优化器主要改变训练动态与收敛效率，而其对最终泛化性能的影响仍需结合具体超参数进行公平比较。**

### I.8 Filter Visualization

为了揭示网络所学习到的低层视觉表征，本文对第一层卷积滤波器进行了可视化。

![First Layer Filters](task1_results/filters_baseline.png)

从图中可以观察到，第一层卷积核已学习出具有明确视觉意义的模式，包括方向性边缘检测器、颜色响应滤波器以及近似 Gabor 模式的纹理探测器。这表明网络在浅层阶段已经能够自动提取通用的低级视觉特征，而这些特征恰是后续深层语义建模的基础。该可视化结果说明模型并非仅依赖参数记忆，而是确实形成了可解释的视觉表征，这也满足了作业中关于网络 insight / visualization 的要求。

### I.9 Summary of Task 1

| 实验方向 | 最佳配置 | 最优测试准确率 |
|---|---|---:|
| A: Filter / Channels | `channels=128` | **91.57%** |
| B: Loss / Regularization | `LabelSmoothing + L2` | 90.54% |
| C: Activation | `GELU` | 91.04% |
| D: Optimizer | `Adam` | 90.80% |

Task 1 的核心结论可以概括为以下四点：

1. **模型容量是影响性能的首要因素。** 提升通道数带来了最显著的测试准确率增益。
2. **平滑激活函数具有轻微但稳定的优势。** GELU 与 SiLU 整体优于 ReLU。
3. **正则化能够改善泛化，但增益幅度有限。** 在本任务中，结构设计的重要性高于损失函数层面的微调。
4. **Adam 是当前实验设置下最稳健的优化器。** 其优势主要体现为较好的收敛速度与较稳定的最终结果。

综合所有实验，Task 1 达到的**最佳官方测试集准确率为 91.57%**，对应的**最佳测试误差为 8.43%**。从作业要求的角度看，本文已经完整报告了网络结构、不同优化方向的对照实验，以及滤波器可视化所揭示的表征特性。

---

## Part II: Task 2 - Batch Normalization

> **任务占比：30%**  
> 本部分旨在研究 Batch Normalization 的经验效果，以及它为什么能够改善深层网络的训练过程。

### II.1 研究动机

Batch Normalization（BN）是深度学习中最常用的训练稳定化技术之一。它通常能够加快收敛、提高最终精度，并在一定程度上缓解优化过程中的数值不稳定。然而，仅仅证明“加入 BN 后结果更好”并不足以回答更本质的问题：**BN 究竟如何改变了优化问题本身？**

因此，Task 2 被划分为两个层次：

1. 在相同网络骨架下比较 **VGG-A with BN** 与 **VGG-A without BN** 的训练与测试表现；
2. 结合 Santurkar et al. (2018) 的观点，从损失景观与梯度稳定性的角度分析 BN 对优化几何性质的影响。

这种组织方式使得 Task 2 不仅停留在经验现象层面，也能够对 BN 的作用机制给出更有解释力的讨论。

### II.2 Task 2 的网络结构与实验设置

为了与作业说明保持一致，Task 2 采用 **VGG-A** 作为基准结构，而不是 Task 1 中的自定义 `MyCNN`。这样做的目的不是追求最高分类精度，而是尽可能在统一骨架下隔离 BN 本身的作用。

#### VGG-A without BN

| Stage | Layers | Output Size |
|---|---|---|
| 1 | Conv2d(3,64) -> ReLU -> MaxPool(2) | 16 x 16 x 64 |
| 2 | Conv2d(64,128) -> ReLU -> MaxPool(2) | 8 x 8 x 128 |
| 3 | Conv2d(128,256) -> ReLU -> Conv2d(256,256) -> ReLU -> MaxPool(2) | 4 x 4 x 256 |
| 4 | Conv2d(256,512) -> ReLU -> Conv2d(512,512) -> ReLU -> MaxPool(2) | 2 x 2 x 512 |
| 5 | Conv2d(512,512) -> ReLU -> Conv2d(512,512) -> ReLU -> MaxPool(2) | 1 x 1 x 512 |
| Classifier | Linear(512,512) -> ReLU -> Linear(512,512) -> ReLU -> Linear(512,10) | 10 |

#### VGG-A with BN

在 BN 版本中，每个卷积层后、ReLU 前插入一个 `BatchNorm2d` 层，即：

```text
Conv2d -> BatchNorm2d -> ReLU
```

| 指标 | VGG-A without BN | VGG-A with BN |
|---|---:|---:|
| Trainable parameters | 9,750,922 | 9,756,426 |
| Extra BN parameters | 0 | 5,504 |

BN 引入的附加参数量相对于整体模型规模几乎可以忽略，因此后续性能差异不应被解释为“模型更大”，而应被解释为**归一化机制对优化过程的影响**。

### II.3 Section 2.2: VGG-A With and Without BN

#### 实验设置

| 超参数 | 取值 |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | CrossEntropyLoss |
| Batch Size | 128 |
| Epochs | 25 |
| Random Seed | 2020 |

与 Task 1 类似，Task 2 的评估集同样由 `train=False` 构造，因此实际对应 **CIFAR-10 官方测试集**。训练脚本中的 `val_acc` 命名在本节中统一理解为测试准确率。

#### 主要结果

| 指标 | VGG-A without BN | VGG-A with BN |
|---|---:|---:|
| Best Train Accuracy | 97.77% | **98.86%** |
| Best Test Accuracy | 77.37% | **83.62%** |
| Final Train Loss | 0.0705 | **0.0383** |

![Training curves](PJ2_2026/PJ2_2026/codes/VGG_BatchNorm/reports/figures/vgg_bn_comparison.png)

#### 分 epoch 统计

| Epoch | Train Loss (No BN) | Test Acc (No BN) | Train Loss (BN) | Test Acc (BN) |
|---:|---:|---:|---:|---:|
| 1 | 1.7462 | 45.54% | 1.3723 | 61.12% |
| 5 | 0.5992 | 75.30% | 0.4292 | 77.88% |
| 10 | 0.2337 | 76.25% | 0.1341 | 79.93% |
| 15 | 0.1214 | 76.77% | 0.0649 | 82.28% |
| 20 | 0.0858 | 76.76% | 0.0411 | **83.52%** |
| 25 | 0.0705 | 76.58% | 0.0383 | 83.52% |

完整日志见 `PJ2_2026/PJ2_2026/codes/VGG_BatchNorm/reports/results/section2_2_results.txt`。

#### 分析

这一对比可以得出三个明确结论。

第一，**BN 显著加快了收敛过程**。仅在第 1 个 epoch，加入 BN 的模型测试准确率就达到 61.12%，而不含 BN 的模型仅为 45.54%。这说明 BN 的作用并非只在训练后期体现，而是在训练一开始就显著改善了优化动态。

第二，**BN 显著提高了最终测试性能**。最佳测试准确率从 77.37% 提升到 83.62%，增幅达到 **6.25 个百分点**。由于两个模型在主干结构上基本一致，且参数差异极小，因此这一提升主要应归因于 BN 所带来的训练稳定性改善，而非模型容量增加。

第三，**BN 在一定程度上改善了泛化表现**。不含 BN 的模型虽然也能较好拟合训练集，但测试性能明显较低；加入 BN 后，模型不仅训练损失更低，而且测试准确率更高。这意味着 BN 的贡献并不只是“让模型更容易拟合训练数据”，而是改变了训练得到的解的质量。

### II.4 Section 2.3: How Does BN Help Optimization?

#### 方法概述

为研究 BN 对优化过程的影响，本文沿用作业给出的思路，采用多个学习率作为不同“步长”条件，分别训练相同架构的模型，并在每个训练 step 记录损失值和梯度范数。本文使用的学习率集合为：

- `[1e-3, 2e-3, 1e-4, 5e-4]`

在同一步编号上，取不同学习率轨迹中的最大损失与最小损失，构造 `max_curve` 与 `min_curve`，二者之间的带状区域反映了在不同步长下损失变化的敏感程度。若该带宽更窄，则意味着优化景观对步长扰动更不敏感，局部几何更平滑。

#### II.4.1 Loss Landscape / Variation of the Loss

| Model | Average Loss Band Width | Standard Deviation |
|---|---:|---:|
| VGG-A without BN | 0.3295 | 0.1420 |
| VGG-A with BN | **0.1882** | 0.1960 |

引入 BN 后，平均损失带宽降低了 **42.9%**。

![Loss landscape comparison](PJ2_2026/PJ2_2026/codes/VGG_BatchNorm/reports/figures/loss_landscape_comparison.png)

![Loss landscape overlay](PJ2_2026/PJ2_2026/codes/VGG_BatchNorm/reports/figures/loss_landscape_overlay.png)

**分析。**  
这一结果为“BN 使损失景观更平滑”的假设提供了较强支持。更窄的损失带宽意味着，在不同步长设定下，模型的训练轨迹表现出更一致的损失变化；换言之，优化器对局部曲率和不规则波动的敏感性下降。就一阶优化方法而言，这意味着局部线性近似更可靠，因此 SGD/Adam 之类的更新步骤更不容易受到异常陡峭方向的干扰。该结论与 Santurkar et al. (2018) 关于 BN 改善优化几何性质的论点是一致的。

#### II.4.2 Gradient Predictiveness / Change of the Loss Gradient

| Model | Average Gradient Band Width | Standard Deviation |
|---|---:|---:|
| VGG-A without BN | 4.5771 | 2.2199 |
| VGG-A with BN | 7.0534 | 2.6497 |

![Gradient predictiveness](PJ2_2026/PJ2_2026/codes/VGG_BatchNorm/reports/figures/gradient_predictiveness.png)

**分析。**  
这一指标的原始结果并未呈现出与预期完全一致的方向：BN 模型反而表现出更大的梯度带宽。这一现象可以从方法论角度加以理解：当前实现记录的是**不同学习率轨迹下的绝对梯度范数变化**，而不是在同一参数点附近对局部梯度可预测性的严格测量。由于不同轨迹可能对应完全不同的参数尺度和优化阶段，绝对梯度带宽容易受到训练路径差异的干扰——例如，高学习率轨迹在初期可能产生更大的梯度，而这并不直接意味着梯度不可预测。因此，本文将该跨轨迹梯度带宽结果视为一种参考性证据，但不以其作为判断 BN 优化效果的主要依据。更严格的梯度可预测性分析应当在同一参数点附近以局部扰动方式进行，这正是下一节 II.4.3 的内容。

#### II.4.3 Maximum Difference in Gradient over the Distance

作业在 Section 2.3 中还明确要求测量 **maximum difference in gradient over the distance**。从优化角度看，该指标对应于如下形式的距离归一化梯度变化：

```text
L(ε) = max_{||δ||=ε}  ||g(θ + δ) - g(θ)|| / ||δ||
```

其中 `θ` 表示已训练模型在特定 checkpoint 的参数位置，`δ` 是在该点附近沿随机方向施加的小扰动，`ε` 控制扰动步长。当该比值较小时，意味着梯度在当地附近变化缓慢，一阶泰勒近似的可靠性更高；反之则意味着损失景观在该点存在尖锐弯曲，优化步骤更容易偏离预期方向。因此，该指标比跨轨迹的绝对梯度波动更严格、更直接地与局部梯度 Lipschitz 性和优化几何平滑性挂钩。

**实验方法。** 本文采用以下流程对两个 Section 2.2 中训练得到的最优模型分别进行局部梯度距离分析：

1. 从训练集中固定一个大小为 256 的 batch，保证所有测量在相同数据上完成；
2. 加载 Section 2.2 训练得到的最优模型权重 (`best_VGG_A_without_BN.pth` 与 `best_VGG_A_BatchNorm_with_BN.pth`)；
3. 对每个模型，计算基线梯度 `g(θ)`（全参数梯度向量的 L2 范数）；
4. 生成 5 个随机高斯方向，在每个方向上进行归一化得到单位向量 `d`；
5. 在 7 个对数间隔的扰动尺度 `ε ∈ [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1]` 上，分别构造 `θ+δ = θ + ε·d`，计算 `g(θ+δ)`，并记录比率 `||g(θ+δ) - g(θ)|| / ε`；
6. 对每个 `ε`，取 5 个方向上的均值和最大值分别作为该尺度下的平均与最差梯度 Lipschitz 比的估计。

该实验在 VGG-A with BN 与 VGG-A without BN 两个模型上以完全相同的数据、随机种子和超参数完成，确保公平对比。

**主要结果。**

| ε (扰动范数) | BN 平均比 | BN 最大比 | 无 BN 平均比 | 无 BN 最大比 |
|---:|---:|---:|---:|---:|
| 1e-4 | 21.16 | 23.64 | 166.18 | 250.18 |
| 5e-4 | 6.88 | 8.06 | 46.76 | 52.98 |
| 1e-3 | 3.38 | 4.13 | 20.87 | 21.63 |
| 5e-3 | 1.67 | 2.09 | 4.66 | 5.65 |
| 1e-2 | 0.79 | 1.14 | 2.71 | 3.56 |
| 5e-2 | 0.38 | 0.47 | 1.21 | 1.73 |
| 1e-1 | 0.26 | 0.38 | 0.96 | 1.30 |

**聚合统计：**

| 指标 | VGG-A without BN | VGG-A with BN | BN 带来的降低 |
|---|---:|---:|---:|
| 各 ε 平均比率的均值 | 34.76 | 4.93 | **85.8%** |
| 全尺度全方向最差值 | 250.18 | 23.64 | **90.6%** |

![Gradient Lipschitz Comparison](PJ2_2026/PJ2_2026/codes/VGG_BatchNorm/reports/figures/gradient_lipschitz_comparison.png)

![Gradient Lipschitz Overlay](PJ2_2026/PJ2_2026/codes/VGG_BatchNorm/reports/figures/gradient_lipschitz_overlay.png)

完整数据见 `PJ2_2026/PJ2_2026/codes/VGG_BatchNorm/reports/results/gradient_lipschitz_results.txt`。

**分析。** 该实验的结果非常清晰，且与 Santurkar et al. (2018) 的理论预测高度一致：

第一，**BN 显著降低了梯度 Lipschitz 常数。** 在所有 7 个测试尺度上，BN 模型的平均梯度比和最大梯度比均远低于无 BN 模型。从聚合统计看，BN 使平均梯度 Lipschitz 降低了 **85.8%**，使最差情况降低了 **90.6%**。这意味着在 BN 的参数空间中，梯度沿任意方向的变化都远更加温和。

第二，**该优势在微扰动尺度上尤为突出。** 在 `ε=1e-4` 处，无 BN 模型的梯度比高达 166.18，而 BN 模型仅为 21.16——差距近一个数量级。这表明无 BN 模型中存在大量局部尖锐方向，即使参数仅发生微小变化，梯度也会剧烈波动；相比之下，BN 模型的梯度场更为平滑且方向一致。

第三，**这一结果直接回答了”BN 如何帮助优化”的问题。** 一阶优化方法（如梯度下降、Adam 等）的核心前提是局部线性近似的可靠性——如果梯度在一步之内就大幅改变，那么沿负梯度方向更新并不保证损失下降。BN 通过降低梯度对参数扰动的敏感性，使局部一步近似更准确，从而提高了每一步更新的质量和预期的下降量。这与 Section II.4.1 中”损失带宽更窄”的发现形成了完整的证据链：**BN 同时平滑了损失函数本身（损失带宽降低 42.9%）和其导数的行为（梯度 Lipschitz 降低 85.8%）。**

综上，本实验以局部扰动的严格方法完整满足了作业 Section 2.3 中关于第三项指标的要求，并与前两项指标的分析结果相互印证，共同支持了”BN 通过改善优化景观几何性质来帮助训练”的核心结论。

#### II.4.4 Per-Learning-Rate Loss Statistics

| Learning Rate | Mean Loss (No BN) | Std (No BN) | Mean Loss (BN) | Std (BN) |
|---:|---:|---:|---:|---:|
| 1e-3 | 0.3406 | 0.4149 | 0.2358 | 0.3294 |
| 2e-3 | 0.5894 | 0.4661 | 0.3343 | 0.4675 |
| 1e-4 | 0.3841 | 0.4756 | 0.1822 | 0.2880 |
| 5e-4 | 0.2740 | 0.4072 | 0.2014 | 0.2860 |

在所有测试学习率下，加入 BN 的模型都取得了更低的平均损失，并且大多数情况下损失波动也更小。这一结果进一步表明，BN 不仅改善了单一超参数下的训练结果，也提升了模型对学习率选择的鲁棒性，使其在更广泛的优化条件下保持相对稳定的训练行为。

### II.5 Summary of Task 2

Task 2 的结论可以概括为以下五点，其中前三项来自 Section 2.2 和 Section 2.3 的经验对比，后两项来自局部梯度分析的严格测量：

1. **BN 显著提高了测试准确率。** 在 VGG-A 骨架下，最佳测试准确率由 77.37% 提升至 83.62%，增幅达 6.25 个百分点。
2. **BN 明显加快了收敛。** 训练初期即出现大幅领先（第 1 epoch：61.12% vs 45.54%），说明 BN 从优化一开始就显著改善了训练动态。
3. **BN 使损失景观更平滑（损失带宽分析）。** 在多学习率轨迹下，BN 模型的平均损失带宽降低了 42.9%（0.3295 → 0.1882），支持了"BN 使损失函数局部 Lipschitz 性更强"的解释。
4. **BN 大幅降低了梯度 Lipschitz 常数（局部距离归一化梯度差）。** 在同一参数点附近施加局部扰动后，BN 模型在各尺度上的梯度-距离比均远低于无 BN 模型，平均降低幅度达到 **85.8%**，最差情况降低 **90.6%**。该指标是 Section 2.3 要求的第三项严格测量，其结果直接证明 BN 使梯度场的局部可预测性显著增强。
5. **BN 同时平滑了损失函数及其导数。** 综合损失带宽（降低 42.9%）与梯度 Lipschitz（降低 85.8%）两项指标，可以得出一个比 "BN 加速训练" 更深刻的结论：**BN 通过重塑优化景观的几何性质——使损失函数更平滑、梯度场更可预测——从根本上改善了一阶优化方法的有效性和稳定性。** 这一结论与 Santurkar et al. (2018) 的理论分析和实证发现高度一致。

---

## 总结与讨论

综合 Task 1 与 Task 2，可以得到两个层面的结论。

首先，在 **CIFAR-10 图像分类性能** 层面，Task 1 表明网络容量仍然是影响结果的主导因素。通过增加通道数、选择更平滑的激活函数并结合适度正则化，本文构建的 `MyCNN` 在官方测试集上达到了 **91.57%** 的最佳准确率，对应 **8.43%** 的测试误差。相比之下，优化器和损失函数的调整虽然会影响训练行为，但对最终性能的贡献幅度弱于结构和容量设计。

其次，在 **训练机理解释** 层面，Task 2 从三个互补维度系统性地分析了 BN 对优化过程的影响：

- **性能层面**：BN 将 VGG-A 在 CIFAR-10 上的最佳测试准确率从 77.37% 提升至 83.62%（+6.25 pp），并显著加快早期收敛速度。
- **损失景观层面**：多学习率轨迹分析显示，BN 使平均损失带宽降低了 **42.9%**，说明损失函数本身的局部平滑性得到增强。
- **梯度层面**：局部距离归一化梯度差分析表明，BN 使梯度 Lipschitz 常数平均降低了 **85.8%**，最差情况降低了 **90.6%**。这是 Section 2.3 要求的三项指标中最严格的一项，其结果清晰地说明 BN 使梯度场变得更加可预测。

这三项证据构成了一个完整的分析链条：BN 不仅使损失函数更平滑，更关键的是使其导数（即梯度）在局部范围内的变化幅度大幅减小。对于依赖一阶局部近似的梯度下降类算法而言，这意味着每一步更新的方向更可靠、预期的损失下降更有可能兑现——这正是 BN 能够在经验上”加速训练、提高精度”的深层优化几何原因。该结论与 Santurkar et al. (2018) 的核心论点高度一致，也说明理解优化技术的机制比单纯追求数值提升具有更长远的价值。

需要强调的是，Task 1 与 Task 2 的最优精度**不应直接横向比较**。Task 1 使用的是自定义 `MyCNN`，训练 50 个 epoch，并以性能优化为目标；Task 2 使用的是 VGG-A 骨架，训练 25 个 epoch，目标是隔离并分析 BN 的作用。因此，Task 2 的主要贡献在于解释 BN，而不是追求高于 Task 1 的最终分类精度。

本文存在一点值得在正式提交中说明的方法论局限：当前 Task 1 和 Task 2 的脚本均直接使用 `train=False` 的官方测试集作为训练过程中的评估集（训练日志中的 `val_acc` 实际对应测试准确率）。更严格的实验协议应当从训练集内部划分独立验证集用于超参数调优和模型选择，仅在最终阶段报告测试集结果。尽管如此，由于所有对比实验均在同一评估协议下完成，各组之间的相对比较仍然有效。

综合 Task 1 与 Task 2 的全部实验与分析，本报告的核心结论可以概括为：**模型结构设计（特别是网络容量）决定了性能上限，而 Batch Normalization 通过同时平滑损失景观与降低梯度 Lipschitz 常数，从根本上改善了一阶优化方法的有效性和稳定性，从而显著提升了深层网络的训练效率与测试表现。**

---

## 参考文献

[1] Santurkar, S., Tsipras, D., Ilyas, A., & Madry, A. (2018). *How Does Batch Normalization Help Optimization?* NeurIPS 2018.

[2] Simonyan, K., & Zisserman, A. (2015). *Very Deep Convolutional Networks for Large-Scale Image Recognition.* ICLR 2015.

[3] Ioffe, S., & Szegedy, C. (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.* ICML 2015.

[4] Krizhevsky, A., & Hinton, G. (2009). *Learning Multiple Layers of Features from Tiny Images.*

[5] PyTorch Team. *Training a Classifier.* https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html

---

## 附录：提交材料与文件位置

### A.1 必交材料检查表

- 姓名：需填写
- 学号：需填写
- 代码仓库链接：需填写实际 GitHub 地址
- 数据集链接：已提供官方 CIFAR-10 链接
- 训练模型权重链接：需填写实际可访问下载地址

### A.2 本地结果文件位置

以下路径可作为整理最终提交材料时的参考：

- Task 1 最优模型（channels=128）：`task1_results/expA_channels/best_model_128.pth`
- Task 1 基线模型：`task1_results/best_model.pth`
- Task 2 最优 BN 模型：`PJ2_2026/PJ2_2026/codes/VGG_BatchNorm/reports/models/best_VGG_A_BatchNorm_with_BN.pth`
- Task 2 无 BN 对照模型：`PJ2_2026/PJ2_2026/codes/VGG_BatchNorm/reports/models/best_VGG_A_without_BN.pth`
- Task 2 梯度距离分析脚本：`PJ2_2026/PJ2_2026/codes/VGG_BatchNorm/gradient_distance_analysis.py`
- Task 2 梯度 Lipschitz 结果：`PJ2_2026/PJ2_2026/codes/VGG_BatchNorm/reports/results/gradient_lipschitz_results.txt`

### A.3 目录结构

```text
Project 2/
|-- task1_results/
|   |-- best_model.pth
|   |-- training_curves_baseline.png
|   |-- filters_baseline.png
|   |-- expA_channels/
|   |-- expB_regularization/
|   |-- expC_activations/
|   `-- expD_optimizers/
|-- PJ2_2026/PJ2_2026/codes/VGG_BatchNorm/
|   |-- models/
|   |   |-- vgg.py
|   |   `-- my_network.py
|   |-- data/
|   |   `-- loaders.py
|   |-- VGG_Loss_Landscape.py
|   |-- gradient_distance_analysis.py    (新增：梯度距离分析)
|   |-- task1_cifar10.py
|   `-- reports/
|       |-- figures/
|       |   |-- vgg_bn_comparison.png
|       |   |-- loss_landscape_comparison.png
|       |   |-- loss_landscape_overlay.png
|       |   |-- gradient_predictiveness.png
|       |   |-- gradient_lipschitz_comparison.png    (新增)
|       |   `-- gradient_lipschitz_overlay.png       (新增)
|       |-- models/
|       |   |-- best_VGG_A_BatchNorm_with_BN.pth
|       |   |-- best_VGG_A_without_BN.pth
|       |   `-- landscape_*.pth
|       `-- results/
|           |-- section2_2_results.txt
|           |-- section2_3_results.txt
|           |-- landscape_*.txt
|           `-- gradient_lipschitz_results.txt       (新增)
`-- project2_report.md
```
