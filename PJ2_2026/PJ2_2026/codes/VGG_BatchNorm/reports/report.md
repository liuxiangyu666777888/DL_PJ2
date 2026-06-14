# Project 2 Report: Batch Normalization on CIFAR-10

**Name:** `Please fill in your name`  
**Student ID:** `Please fill in your student ID`  
**GitHub Link:** `Please fill in your GitHub repository link`  
**Dataset Link:** `Please fill in your dataset link if required`  
**Model Weights Link:** `Please fill in your model checkpoint link`

---

## Scope of This Report

This report documents the experiments currently available in the repository for **Task 2: Batch Normalization** in Project 2. In particular, it focuses on:

1. comparing VGG-A with and without Batch Normalization (BN);
2. analyzing how BN affects optimization through loss landscape measurements.

The PDF assignment also includes **Task 1: Train a Network on CIFAR-10 (60%)**. The codebase contains Task 1 model and experiment scripts, but the repository currently does not contain a complete set of Task 1 result summaries in the report directory. Therefore, this document should be understood as the polished report for **Task 2**, not yet as the final full submission for the entire Project 2.

---

## 1. Introduction

Batch Normalization (BN) is one of the most influential techniques in deep learning for improving optimization stability and accelerating training. At a high level, BN normalizes intermediate activations channel-wise within each mini-batch and then applies a learnable affine transformation. Empirically, BN often leads to faster convergence and better final accuracy. However, it is not sufficient to merely observe that BN improves performance; it is also important to understand *why* this improvement occurs.

In this report, we investigate BN from two complementary perspectives. First, we compare the training behavior and classification performance of VGG-A with and without BN on CIFAR-10. Second, following the idea of Santurkar et al. (NeurIPS 2018), we study whether BN improves optimization by smoothing the loss landscape. The central question is whether BN makes the optimization problem easier, more stable, and more predictable.

---

## 2. Dataset

We use the CIFAR-10 dataset, which contains 60,000 color images of size `32 x 32` from 10 object categories. The standard split consists of 50,000 training images and 10,000 test images.

The input preprocessing pipeline is:

- `ToTensor()`
- `Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])`

This normalization maps pixel values approximately into the range `[-1, 1]`, which improves numerical stability during training.

---

## 3. Model Architecture

### 3.1 Baseline: VGG-A without Batch Normalization

The baseline model follows a VGG-A style convolutional architecture adapted for CIFAR-10. Since CIFAR-10 images are much smaller than ImageNet images, the classifier is correspondingly reduced.

| Stage | Layers | Output Size |
|---|---|---|
| 1 | Conv2d(3, 64) -> ReLU -> MaxPool(2) | `16 x 16 x 64` |
| 2 | Conv2d(64, 128) -> ReLU -> MaxPool(2) | `8 x 8 x 128` |
| 3 | Conv2d(128, 256) -> ReLU -> Conv2d(256, 256) -> ReLU -> MaxPool(2) | `4 x 4 x 256` |
| 4 | Conv2d(256, 512) -> ReLU -> Conv2d(512, 512) -> ReLU -> MaxPool(2) | `2 x 2 x 512` |
| 5 | Conv2d(512, 512) -> ReLU -> Conv2d(512, 512) -> ReLU -> MaxPool(2) | `1 x 1 x 512` |
| Classifier | Linear(512, 512) -> ReLU -> Linear(512, 512) -> ReLU -> Linear(512, 10) | `10` |

### 3.2 VGG-A with Batch Normalization

For the BN version, a `BatchNorm2d` layer is inserted after every convolution and before each ReLU activation:

```text
Conv2d -> BatchNorm2d -> ReLU
```

This modification keeps the architecture almost unchanged while allowing us to isolate the effect of BN.

| Metric | VGG-A without BN | VGG-A with BN |
|---|---:|---:|
| Trainable parameters | 9,750,922 | 9,756,426 |
| Parameter increase | - | +5,504 |

The parameter increase is negligible relative to the overall network size. Therefore, any substantial difference in training or validation performance is unlikely to be explained by capacity alone.

---

## 4. Section 2.2: VGG-A with and without BN

### 4.1 Experimental Setup

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Batch size | 128 |
| Epochs | 25 |
| Random seed | 2020 |

The two models were trained under the same optimization setting so that the observed difference can be attributed primarily to the presence or absence of BN.

### 4.2 Overall Results

| Metric | VGG-A without BN | VGG-A with BN |
|---|---:|---:|
| Best Train Accuracy | 97.77% | **98.86%** |
| Best Validation Accuracy | 77.37% | **83.62%** |
| Final Train Loss | 0.0705 | **0.0383** |

![Training curves comparison](figures/vgg_bn_comparison.png)

### 4.3 Epoch-Level Comparison

| Epoch | Train Loss (No BN) | Val Acc (No BN) | Train Loss (BN) | Val Acc (BN) |
|---:|---:|---:|---:|---:|
| 1 | 1.7462 | 45.54% | 1.3723 | 61.12% |
| 5 | 0.5992 | 75.30% | 0.4292 | 77.88% |
| 10 | 0.2337 | 76.25% | 0.1341 | 79.93% |
| 15 | 0.1214 | 76.77% | 0.0649 | 82.28% |
| 20 | 0.0858 | 76.76% | 0.0411 | **83.52%** |
| 25 | 0.0705 | 76.58% | 0.0383 | 83.52% |

Full epoch-by-epoch logs are available in `results/section2_2_results.txt`.

### 4.4 Analysis

The results consistently indicate that BN improves both optimization and generalization.

First, **BN accelerates convergence**. Already in the first epoch, the BN model reaches 61.12% validation accuracy, whereas the model without BN reaches only 45.54%. This large early gap suggests that BN makes optimization easier from the beginning of training rather than only improving late-stage refinement.

Second, **BN improves final validation performance**. The best validation accuracy increases from 77.37% to 83.62%, a gain of **6.25 percentage points**. Given that the two models differ only by the insertion of BN layers and have nearly identical parameter counts, this improvement strongly supports the practical effectiveness of BN.

Third, **BN reduces overfitting to some extent**. The model without BN reaches very high training accuracy but substantially lower validation accuracy, which reveals a pronounced train-validation gap. The BN model still fits the training data extremely well, but the validation performance is significantly stronger, indicating that BN has a stabilizing and mildly regularizing effect in this setting.

Finally, **BN makes training more stable**. The training loss of the BN model decreases more smoothly and remains consistently below that of the non-BN model in later epochs. This empirical observation is aligned with the claim that BN improves optimization by making the underlying objective easier to train.

---

## 5. Section 2.3: How Does BN Help Optimization?

### 5.1 Motivation

It is not enough to observe that BN improves validation accuracy; we also want to understand the mechanism behind this effect. Following the perspective in Santurkar et al. (2018), we study whether BN improves optimization by smoothing the loss landscape. If the local landscape is smoother, then first-order methods should be more stable and their local gradient information should be more predictive.

### 5.2 Experimental Method

We follow the assignment suggestion and train multiple models using different learning rates to represent different step sizes:

- learning rates: `[1e-3, 2e-3, 1e-4, 5e-4]`
- epochs per run: 25
- optimizer: Adam

For each training step, we collect the loss values across the runs with different learning rates. We then compute the maximum and minimum loss at the same step and use their difference as a proxy for the width of the loss band. A narrower band indicates that the loss changes less dramatically under different step sizes, which suggests a smoother optimization landscape.

We apply the same procedure to both VGG-A without BN and VGG-A with BN, and then compare the resulting curves and summary statistics.

### 5.3 Loss Landscape Smoothness

| Model | Average Loss Band Width | Standard Deviation |
|---|---:|---:|
| VGG-A without BN | 0.3295 | 0.1420 |
| VGG-A with BN | **0.1882** | 0.1960 |

This corresponds to a **42.9% reduction** in average loss band width when BN is introduced.

![Loss landscape comparison](figures/loss_landscape_comparison.png)

![Loss landscape overlay](figures/loss_landscape_overlay.png)

### 5.4 Interpretation of Loss Landscape Results

The loss landscape results provide the strongest evidence in this report for why BN helps optimization. The model with BN exhibits a substantially narrower loss band across different step sizes, which suggests that the objective function is smoother and less sensitive to local perturbations during training. In practical terms, this means that the optimizer can take steps that are more reliable and less likely to lead to unstable loss fluctuations.

This observation is consistent with the interpretation that BN improves optimization not merely by changing gradient scale, but by reparameterizing the problem into a smoother landscape. Therefore, the empirical evidence in this experiment supports the central claim of Santurkar et al. that BN helps optimization through landscape smoothing.

### 5.5 Gradient Predictiveness

| Model | Average Gradient Band Width | Standard Deviation |
|---|---:|---:|
| VGG-A without BN | 4.5771 | 2.2199 |
| VGG-A with BN | 7.0534 | 2.6497 |

![Gradient predictiveness](figures/gradient_predictiveness.png)

### 5.6 Interpretation of Gradient Results

The gradient-band result is less aligned with the expected trend: the BN model shows a larger average gradient band width than the non-BN model. This means that, under the current measurement procedure, the raw gradient-based statistic does not directly support the claim that BN improves gradient predictiveness.

However, this does not necessarily contradict the overall conclusion about BN. There are several plausible reasons:

1. The current metric uses an **absolute gradient-based quantity**, which may be sensitive to scale differences between models.
2. The BN model converges to a different region of parameter space, where gradients may have different magnitudes even if the local loss landscape is smoother.
3. A more faithful analysis would likely require **relative gradient variation** or a distance-normalized measure rather than raw gradient band width alone.

Therefore, in this report, the loss-landscape evidence should be treated as the more reliable indicator of BN’s effect on optimization, while the gradient-based result should be interpreted with caution.

### 5.7 Per-Learning-Rate Statistics

**VGG-A without BN**

| Learning Rate | Mean Loss | Std Loss | Min Loss | Max Loss |
|---:|---:|---:|---:|---:|
| 1e-3 | 0.3406 | 0.4149 | 0.0016 | 2.3478 |
| 2e-3 | 0.5894 | 0.4661 | 0.0396 | 5.1299 |
| 1e-4 | 0.3841 | 0.4756 | 0.0009 | 2.3035 |
| 5e-4 | 0.2740 | 0.4072 | 0.0008 | 2.4710 |

**VGG-A with BN**

| Learning Rate | Mean Loss | Std Loss | Min Loss | Max Loss |
|---:|---:|---:|---:|---:|
| 1e-3 | 0.2358 | 0.3294 | 0.0008 | 3.4350 |
| 2e-3 | 0.3343 | 0.4675 | 0.0015 | 5.8127 |
| 1e-4 | 0.1822 | 0.2880 | 0.0015 | 2.4770 |
| 5e-4 | 0.2014 | 0.2860 | 0.0006 | 2.5071 |

Across all tested learning rates, the BN model tends to achieve lower mean loss and smaller loss fluctuations, which further supports the conclusion that BN makes training more stable.

---

## 6. Discussion

The experiments in this report support two major conclusions.

First, BN provides a clear practical benefit for training deep convolutional networks on CIFAR-10. Under the same optimizer, learning rate, and training budget, the BN model converges faster and achieves substantially better validation accuracy than the non-BN model. Because the parameter difference between the two models is minimal, the performance gain cannot be explained by model capacity alone.

Second, the optimization analysis suggests that BN improves training primarily by smoothing the loss landscape. Among the metrics considered here, the loss-band comparison provides the clearest evidence: BN substantially narrows the variation of loss across different step sizes. This result is consistent with the view that BN makes gradient-based optimization more stable by reparameterizing the objective into a smoother local geometry.

At the same time, the gradient-predictiveness experiment does not fully match the expected direction. Rather than ignoring this discrepancy, it is more academically appropriate to state that the current implementation of the gradient-based metric may be too coarse or too sensitive to absolute scale. As a result, the negative or ambiguous result in this metric should not be over-interpreted. A stronger follow-up study would introduce relative gradient variation, distance-normalized gradient comparison, or Hessian-related smoothness measures.

Overall, the evidence in this report supports the conclusion that BN is beneficial not only empirically, in terms of final validation accuracy, but also structurally, in terms of making the optimization problem easier to solve.

---

## 7. Key Takeaways

1. **BN significantly improves validation performance**: validation accuracy increases from 77.37% to 83.62%.
2. **BN accelerates convergence**: the BN model starts with a much stronger validation performance in early epochs.
3. **BN smooths the loss landscape**: the average loss band width decreases by 42.9%.
4. **Gradient-based evidence is inconclusive in the current setup**: further refinement of the metric is needed.
5. **The overall evidence supports the optimization-smoothing interpretation of BN**.

---

## 8. Report Assets

```text
reports/
|-- report.md
|-- figures/
|   |-- vgg_bn_comparison.png
|   |-- loss_landscape_comparison.png
|   |-- loss_landscape_overlay.png
|   `-- gradient_predictiveness.png
|-- models/
|   |-- best_VGG_A_without_BN.pth
|   |-- best_VGG_A_BatchNorm_with_BN.pth
|   `-- landscape_*.pth
`-- results/
    |-- section2_2_results.txt
    |-- section2_3_results.txt
    |-- landscape_VGG_A_without_BN.txt
    `-- landscape_VGG_A_BatchNorm_with_BN.txt
```

---

## References

[1] Santurkar, S., Tsipras, D., Ilyas, A., & Madry, A. (2018). *How Does Batch Normalization Help Optimization?* In NeurIPS 2018.

[2] Simonyan, K., & Zisserman, A. (2015). *Very Deep Convolutional Networks for Large-Scale Image Recognition.* In ICLR 2015.

[3] Ioffe, S., & Szegedy, C. (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.* In ICML 2015.

[4] Krizhevsky, A., & Hinton, G. (2009). *Learning Multiple Layers of Features from Tiny Images.*
