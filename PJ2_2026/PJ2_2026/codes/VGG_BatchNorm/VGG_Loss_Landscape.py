"""
Task 2: Batch Normalization — VGG_A with and without BN + Loss Landscape Analysis

This script:
  2.2  Trains VGG_A and VGG_A_BatchNorm on CIFAR-10, compares performance.
  2.3  Explores how BN helps optimization via loss landscape analysis:
       - Trains models with multiple learning rates
       - Records per-step training loss
       - Plots max/min loss curves and fills between them
"""
# Fix OMP conflict between PyTorch's MKL and matplotlib/numpy's MKL on Windows
import os as _os
_os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import os
import random
from torch import nn
from tqdm import tqdm

from models.vgg import VGG_A, VGG_A_BatchNorm
from data.loaders import get_cifar_loader

# ========================  Configuration  ============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

batch_size = 128
# Windows 上 num_workers > 0 会导致子进程反复 import 模块，建议用 0
num_workers = 0 if os.name == 'nt' else 4

# Paths
module_path = os.path.dirname(os.path.abspath(__file__))
reports_path = os.path.join(module_path, 'reports')
figures_path = os.path.join(reports_path, 'figures')
models_path = os.path.join(reports_path, 'models')
results_path = os.path.join(reports_path, 'results')
def _ensure_dirs():
    """Create report directories (called only from __main__, not by workers)."""
    os.makedirs(figures_path, exist_ok=True)
    os.makedirs(models_path, exist_ok=True)
    os.makedirs(results_path, exist_ok=True)


# ========================  Utility Functions  ========================

def set_random_seeds(seed_value=2020, device='cpu'):
    """Set random seeds for reproducibility."""
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if isinstance(device, torch.device):
        device = device.type
    if device != 'cpu':
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@torch.no_grad()
def get_accuracy(model, data_loader, device=device):
    """Compute classification accuracy on a given data loader."""
    model.eval()
    correct = 0
    total = 0
    for x, y in data_loader:
        x, y = x.to(device), y.to(device)
        outputs = model(x)
        _, predicted = outputs.max(1)
        total += y.size(0)
        correct += predicted.eq(y).sum().item()
    return 100.0 * correct / total


def evaluate_model(model, val_loader, criterion, device=device):
    """Return average loss and accuracy on validation set."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            loss = criterion(outputs, y)
            total_loss += loss.item() * x.size(0)
            _, predicted = outputs.max(1)
            total += y.size(0)
            correct += predicted.eq(y).sum().item()
    return total_loss / total, 100.0 * correct / total


# ========================  Training Function  ========================

def train(model, optimizer, criterion, train_loader, val_loader,
          scheduler=None, epochs_n=100, best_model_path=None,
          record_per_step_loss=True):
    """
    Train the model.

    Args:
        record_per_step_loss: if True, record loss for EVERY batch (step),
            needed for loss landscape analysis.
        epochs_n: number of epochs to train.

    Returns:
        learning_curve: average loss per epoch (length = epochs_n)
        train_acc_curve: train accuracy per epoch
        val_acc_curve: validation accuracy per epoch
        losses_list: list of per-batch losses (list of lists, one per epoch)
        grads_list: list of per-batch gradient norms (list of lists)
    """
    model.to(device)

    learning_curve = [np.nan] * epochs_n
    train_acc_curve = [np.nan] * epochs_n
    val_acc_curve = [np.nan] * epochs_n

    max_val_acc = 0.0

    losses_list = []   # per-batch loss values
    grads_list = []    # per-batch gradient norms

    for epoch in tqdm(range(epochs_n), unit='epoch', desc='Training'):
        if scheduler is not None:
            scheduler.step()

        model.train()

        epoch_loss_sum = 0.0
        epoch_correct = 0
        epoch_total = 0

        batch_losses = []
        batch_grads = []

        for data in train_loader:
            x, y = data
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            prediction = model(x)
            loss = criterion(prediction, y)

            # Record per-step loss
            if record_per_step_loss:
                batch_losses.append(loss.item())

            loss.backward()

            # Record gradient norm of the last classifier layer
            # (useful for gradient predictiveness analysis)
            if record_per_step_loss:
                total_grad_norm = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        total_grad_norm += p.grad.data.norm(2).item() ** 2
                batch_grads.append(total_grad_norm ** 0.5)

            optimizer.step()

            # Accumulate epoch-level stats
            epoch_loss_sum += loss.item() * x.size(0)
            _, predicted = prediction.max(1)
            epoch_total += y.size(0)
            epoch_correct += predicted.eq(y).sum().item()

        # End of epoch
        avg_loss = epoch_loss_sum / epoch_total
        train_acc = 100.0 * epoch_correct / epoch_total

        learning_curve[epoch] = avg_loss
        train_acc_curve[epoch] = train_acc

        losses_list.append(batch_losses)
        grads_list.append(batch_grads)

        # Evaluate on validation set
        val_loss, val_acc = evaluate_model(model, val_loader, criterion, device)
        val_acc_curve[epoch] = val_acc

        # Save best model
        if best_model_path and val_acc > max_val_acc:
            max_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)

    return learning_curve, train_acc_curve, val_acc_curve, losses_list, grads_list


def safe_filename(name):
    """Replace characters that are problematic in file paths."""
    return name.replace(' ', '_').replace('(', '').replace(')', '')


# ====================  Results Saving Utilities  ====================

def save_section2_2_results(results, filepath):
    """Save Section 2.2 training results to a txt file."""
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("  Section 2.2: VGG-A with vs without Batch Normalization\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"{'Epoch':<8}")
        for name in results:
            f.write(f"{name + ' Train Loss':>22}{name + ' Train Acc':>22}{name + ' Val Acc':>22}")
        f.write("\n")
        f.write("-" * (8 + 66 * len(results)) + "\n")

        n_epochs = len(list(results.values())[0]['learning_curve'])
        for ep in range(n_epochs):
            f.write(f"{ep + 1:<8}")
            for name, res in results.items():
                f.write(f"{res['learning_curve'][ep]:>22.6f}"
                        f"{res['train_acc'][ep]:>22.2f}"
                        f"{res['val_acc'][ep]:>22.2f}")
            f.write("\n")

        f.write("\n" + "-" * 60 + "\n")
        f.write("  Summary\n")
        f.write("-" * 60 + "\n")
        for name, res in results.items():
            n_params = sum(1 for _ in name)  # placeholder
            f.write(f"  {name}:\n")
            f.write(f"    Best Train Accuracy: {max(res['train_acc']):.2f}%\n")
            f.write(f"    Best Val Accuracy:   {max(res['val_acc']):.2f}%\n")
            f.write(f"    Final Train Loss:    {res['learning_curve'][-1]:.6f}\n")
            f.write("\n")
    print(f"Section 2.2 results saved to {filepath}")


def save_section2_3_results(landscape_results, comparison_results, filepath):
    """Save Section 2.3 loss landscape results to a txt file."""
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("  Section 2.3: Loss Landscape Analysis\n")
        f.write("=" * 60 + "\n\n")

        f.write("Learning rates used: [1e-3, 2e-3, 1e-4, 5e-4]\n")
        f.write("Epochs per run: 25\n")
        f.write("Optimizer: Adam\n\n")

        f.write("-" * 60 + "\n")
        f.write("  Loss Landscape Smoothness (Lipschitzness)\n")
        f.write("-" * 60 + "\n")
        f.write(f"{'Model':<35} {'Avg Band Width':>18}\n")
        f.write(f"{'':-<35} {'':->18}\n")

        for model_name, res in landscape_results.items():
            band_width = np.mean(res['max_curve'] - res['min_curve'])
            band_std = np.std(res['max_curve'] - res['min_curve'])
            f.write(f"{model_name:<35} {band_width:>14.6f} ± {band_std:.6f}\n")

        f.write("\n")
        f.write("  Interpretation: Smaller band width → smoother loss landscape.\n")
        f.write("  BN should significantly reduce the band width.\n\n")

        f.write("-" * 60 + "\n")
        f.write("  Gradient Predictiveness\n")
        f.write("-" * 60 + "\n")
        f.write(f"{'Model':<35} {'Avg Grad Band Width':>22}\n")
        f.write(f"{'':-<35} {'':->22}\n")

        for model_name, res in landscape_results.items():
            grad_band = np.mean(res['grad_max_curve'] - res['grad_min_curve'])
            grad_band_std = np.std(res['grad_max_curve'] - res['grad_min_curve'])
            f.write(f"{model_name:<35} {grad_band:>18.6f} ± {grad_band_std:.6f}\n")

        f.write("\n")
        f.write("  Interpretation: Smaller gradient band width → better gradient predictiveness.\n")
        f.write("  BN should make gradients more predictable across different step sizes.\n\n")

        # Add comparison with Section 2.2 best accuracies
        f.write("-" * 60 + "\n")
        f.write("  Cross-reference: Best Validation Accuracy (from Section 2.2)\n")
        f.write("-" * 60 + "\n")
        for name, res in comparison_results.items():
            f.write(f"  {name}: {res['best_val_acc']:.2f}%\n")
        f.write("\n")

    print(f"Section 2.3 results saved to {filepath}")


def save_landscape_epoch_results(landscape_results, lr_list):
    """Save per-model, per-learning-rate epoch-level results for Section 2.3."""
    for model_name, res in landscape_results.items():
        filepath = os.path.join(results_path, f'landscape_{safe_filename(model_name)}.txt')

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write(f"  Loss Landscape: {model_name}\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Learning rates: {lr_list}\n")
            f.write(f"Total steps (aligned): {len(res['max_curve'])}\n\n")

            # Per-LR summary
            f.write("-" * 60 + "\n")
            f.write(f"{'Learning Rate':<16} {'Mean Loss':>14} {'Std Loss':>14} {'Min Loss':>14} {'Max Loss':>14}\n")
            f.write("-" * 60 + "\n")
            for i, lr in enumerate(lr_list):
                losses = res['losses_array'][i]
                f.write(f"{lr:<16.0e} {np.mean(losses):>14.6f} {np.std(losses):>14.6f} "
                        f"{np.min(losses):>14.6f} {np.max(losses):>14.6f}\n")

            # Band width stats
            band = res['max_curve'] - res['min_curve']
            f.write("\n" + "-" * 60 + "\n")
            f.write("  Loss Band Statistics (across learning rates)\n")
            f.write("-" * 60 + "\n")
            f.write(f"  Mean band width:     {np.mean(band):.6f}\n")
            f.write(f"  Std of band width:   {np.std(band):.6f}\n")
            f.write(f"  Max band width:      {np.max(band):.6f}\n")
            f.write(f"  Min band width:      {np.min(band):.6f}\n")

            # Gradient band stats
            grad_band = res['grad_max_curve'] - res['grad_min_curve']
            f.write("\n  Gradient Band Statistics (across learning rates)\n")
            f.write("-" * 60 + "\n")
            f.write(f"  Mean grad band:      {np.mean(grad_band):.6f}\n")
            f.write(f"  Std of grad band:    {np.std(grad_band):.6f}\n")
            f.write(f"  Max grad band:       {np.max(grad_band):.6f}\n")

            # Per-step data (every 10th step to keep file manageable)
            f.write(f"\n  Per-step values (sampled every 10 steps):\n")
            f.write(f"{'Step':<8} {'Max Loss':>14} {'Min Loss':>14} {'Mean Loss':>14}\n")
            f.write("-" * 50 + "\n")
            for s in range(0, len(res['max_curve']), 10):
                f.write(f"{s:<8} {res['max_curve'][s]:>14.6f} {res['min_curve'][s]:>14.6f} "
                        f"{res['mean_curve'][s]:>14.6f}\n")

        print(f"Landscape epoch results saved to {filepath}")


# ========================  Section 2.2: Compare VGG_A vs VGG_A_BN  ==

def train_and_compare_models():
    """
    Train VGG_A (without BN) and VGG_A_BatchNorm (with BN)
    using the same hyperparameters, then plot training curves for comparison.
    """
    print("\n" + "=" * 60)
    print("  Section 2.2: VGG-A with vs without Batch Normalization")
    print("=" * 60)

    # Data loaders
    data_root = os.path.join(module_path, 'data')
    train_loader = get_cifar_loader(root=data_root, batch_size=batch_size,
                                     train=True, shuffle=True,
                                     num_workers=num_workers)
    val_loader = get_cifar_loader(root=data_root, batch_size=batch_size,
                                   train=False, shuffle=False,
                                   num_workers=num_workers)

    epochs = 25
    lr = 0.001

    results = {}

    for model_name, model_cls in [('VGG_A (without BN)', VGG_A),
                                   ('VGG_A_BatchNorm (with BN)', VGG_A_BatchNorm)]:
        print(f"\n--- Training {model_name} ---")
        set_random_seeds(seed_value=2020, device=device)

        model = model_cls()
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Trainable parameters: {n_params:,}")

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        lc, ta, va, losses, grads = train(
            model, optimizer, criterion, train_loader, val_loader,
            epochs_n=epochs,
            best_model_path=os.path.join(models_path, f'best_{safe_filename(model_name)}.pth'),
            record_per_step_loss=False  # only need epoch-level for this comparison
        )

        results[model_name] = {
            'learning_curve': lc,
            'train_acc': ta,
            'val_acc': va,
            'best_val_acc': max(va),
        }
        print(f"  Best Val Accuracy: {results[model_name]['best_val_acc']:.2f}%")

    # ---- Plot comparison: Loss and Accuracy curves ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = {'VGG_A (without BN)': '#d62728',
              'VGG_A_BatchNorm (with BN)': '#1f77b4'}

    for name, res in results.items():
        epochs_range = range(1, len(res['learning_curve']) + 1)
        c = colors[name]
        axes[0].plot(epochs_range, res['learning_curve'], color=c, linewidth=1.5, label=name)
        axes[1].plot(epochs_range, res['val_acc'], color=c, linewidth=1.5, label=name)

    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Training Loss')
    axes[0].set_title('Training Loss: VGG-A vs VGG-A+BN')
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Validation Accuracy (%)')
    axes[1].set_title('Validation Accuracy: VGG-A vs VGG-A+BN')
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(figures_path, 'vgg_bn_comparison.png')
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"\nComparison figure saved to {save_path}")

    # ---- Save results to txt ----
    txt_path = os.path.join(results_path, 'section2_2_results.txt')
    save_section2_2_results(results, txt_path)

    return results


# ====================  Section 2.3: Loss Landscape  ==================

def loss_landscape_experiment():
    """
    Train VGG_A and VGG_A_BatchNorm each with MULTIPLE learning rates,
    record per-step loss, and visualize the loss landscape (max/min curves).

    Key idea (from the paper "How does BN help optimization?", NeurIPS 2018):
      - Different learning rates → different "step sizes" → different trajectories
      - At each training step, look at the VARIATION in loss across different LRs
      - BN makes the landscape smoother → less variation → narrower band
    """
    print("\n" + "=" * 60)
    print("  Section 2.3: Loss Landscape Analysis")
    print("=" * 60)

    # Learning rates to try (different step sizes)
    lr_list = [1e-3, 2e-3, 1e-4, 5e-4]

    data_root = os.path.join(module_path, 'data')
    train_loader = get_cifar_loader(root=data_root, batch_size=batch_size,
                                     train=True, shuffle=True,
                                     num_workers=num_workers)
    val_loader = get_cifar_loader(root=data_root, batch_size=batch_size,
                                   train=False, shuffle=False,
                                   num_workers=num_workers)

    epochs = 25  # same as Section 2.2 for consistency

    landscape_results = {}

    for model_name, model_cls in [('VGG_A (without BN)', VGG_A),
                                   ('VGG_A_BatchNorm (with BN)', VGG_A_BatchNorm)]:
        print(f"\n--- Loss Landscape for {model_name} ---")

        # all_models_losses[lr_idx] = list of per-batch losses (flattened across epochs)
        all_losses_per_lr = []
        all_grads_per_lr = []

        for lr in lr_list:
            print(f"  Training with lr={lr} ...")
            set_random_seeds(seed_value=2020, device=device)

            model = model_cls()
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            criterion = nn.CrossEntropyLoss()

            lc, ta, va, losses_list, grads_list = train(
                model, optimizer, criterion, train_loader, val_loader,
                epochs_n=epochs,
                best_model_path=os.path.join(models_path,
                    f'landscape_{safe_filename(model_name)}_lr{lr}.pth'),
                record_per_step_loss=True
            )

            # Flatten per-step losses into a single array (one value per training step)
            flat_losses = []
            flat_grads = []
            for epoch_losses in losses_list:
                flat_losses.extend(epoch_losses)
            for epoch_grads in grads_list:
                flat_grads.extend(epoch_grads)

            all_losses_per_lr.append(flat_losses)
            all_grads_per_lr.append(flat_grads)

        # Align to the minimum length across all LR runs
        min_len = min(len(l) for l in all_losses_per_lr)
        aligned_losses = [l[:min_len] for l in all_losses_per_lr]
        aligned_grads = [g[:min_len] for g in all_grads_per_lr]

        # Compute max and min curves across learning rates at each step
        losses_array = np.array(aligned_losses)  # shape: (n_lrs, n_steps)
        max_curve = np.max(losses_array, axis=0)
        min_curve = np.min(losses_array, axis=0)
        mean_curve = np.mean(losses_array, axis=0)

        # Same for gradients
        grads_array = np.array(aligned_grads)
        grad_max_curve = np.max(grads_array, axis=0)
        grad_min_curve = np.min(grads_array, axis=0)

        landscape_results[model_name] = {
            'aligned_losses': aligned_losses,
            'max_curve': max_curve,
            'min_curve': min_curve,
            'mean_curve': mean_curve,
            'grad_max_curve': grad_max_curve,
            'grad_min_curve': grad_min_curve,
            'losses_array': losses_array,
            'grads_array': grads_array,
        }

        # Save raw data
        np.save(os.path.join(reports_path,
            f'loss_landscape_{safe_filename(model_name)}_losses.npy'), losses_array)
        np.save(os.path.join(reports_path,
            f'loss_landscape_{safe_filename(model_name)}_grads.npy'), grads_array)

    # ---- Plot: Loss Landscape Comparison ----
    plot_loss_landscape(landscape_results)

    # ---- Plot: Gradient Predictiveness ----
    plot_gradient_predictiveness(landscape_results)

    # ---- Save per-model per-lr epoch-level results to txt ----
    save_landscape_epoch_results(landscape_results, lr_list)

    return landscape_results


def plot_loss_landscape(landscape_results):
    """
    Plot the loss landscape: for each model, show the band between
    min and max loss across different learning rates.
    Fill between the two curves to visualize the "sharpness" of the landscape.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, (model_name, res) in zip(axes, landscape_results.items()):
        steps = range(len(res['max_curve']))

        # Fill between max and min
        ax.fill_between(steps, res['min_curve'], res['max_curve'],
                         alpha=0.35, color='#1f77b4',
                         label='Loss range (min–max across LRs)')
        # Mean curve
        ax.plot(steps, res['mean_curve'], color='#d62728', linewidth=1.2,
                label='Mean loss')

        ax.set_xlabel('Training Step', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title(f'{model_name}', fontsize=13)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Loss Landscape: Effect of Batch Normalization', fontsize=14)
    plt.tight_layout()
    save_path = os.path.join(figures_path, 'loss_landscape_comparison.png')
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Loss landscape figure saved to {save_path}")

    # ---- Also plot both on the SAME axes for direct comparison ----
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    colors = {'VGG_A (without BN)': ('#d62728', '#ff9999'),
              'VGG_A_BatchNorm (with BN)': ('#1f77b4', '#99ccff')}

    for model_name, res in landscape_results.items():
        steps = range(len(res['max_curve']))
        line_c, fill_c = colors[model_name]
        ax.fill_between(steps, res['min_curve'], res['max_curve'],
                         alpha=0.25, color=fill_c,
                         label=f'{model_name} (min–max)')
        ax.plot(steps, res['mean_curve'], color=line_c, linewidth=1.5,
                label=f'{model_name} (mean)')

    ax.set_xlabel('Training Step', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Loss Landscape Comparison: With BN vs Without BN', fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(figures_path, 'loss_landscape_overlay.png')
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Overlay loss landscape figure saved to {save_path}")


def plot_gradient_predictiveness(landscape_results):
    """
    Plot the gradient variation across different learning rates.
    This measures gradient predictiveness — how much the gradient
    changes across different step sizes.
    BN should make the gradient more stable (less variation).
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, (model_name, res) in zip(axes, landscape_results.items()):
        steps = range(len(res['grad_max_curve']))

        ax.fill_between(steps, res['grad_min_curve'], res['grad_max_curve'],
                         alpha=0.35, color='#ff7f0e',
                         label='Gradient norm range (min–max across LRs)')
        ax.plot(steps,
                np.mean(res['grads_array'], axis=0),
                color='#d62728', linewidth=1.2, label='Mean gradient norm')

        ax.set_xlabel('Training Step', fontsize=12)
        ax.set_ylabel('Gradient Norm', fontsize=12)
        ax.set_title(f'Gradient Variation: {model_name}', fontsize=13)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Gradient Predictiveness: Effect of Batch Normalization', fontsize=14)
    plt.tight_layout()
    save_path = os.path.join(figures_path, 'gradient_predictiveness.png')
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Gradient predictiveness figure saved to {save_path}")


# ========================  Main Entry Point  ========================

if __name__ == '__main__':
    _ensure_dirs()
    print(f"Using device: {device}")
    if os.name == 'nt':
        print(f"num_workers: {num_workers} (Windows: set to 0 to avoid subprocess re-imports)")
    else:
        print(f"num_workers: {num_workers}")

    # --- Section 2.2: Train VGG-A and VGG-A+BN, compare performance ---
    comparison_results = train_and_compare_models()

    # --- Section 2.3: Loss Landscape Analysis ---
    landscape_results = loss_landscape_experiment()

    # --- Section 2.3 Summary (cross-reference with 2.2) ---
    save_section2_3_results(landscape_results, comparison_results,
                            os.path.join(results_path, 'section2_3_results.txt'))

    # --- Console Summary ---
    print("\n" + "=" * 60)
    print("  Summary")
    print("=" * 60)
    for name, res in comparison_results.items():
        print(f"  {name}: Best Val Acc = {res['best_val_acc']:.2f}%")

    for model_name, res in landscape_results.items():
        band_width = np.mean(res['max_curve'] - res['min_curve'])
        print(f"  {model_name}: Avg loss band width = {band_width:.4f}")

    print(f"\nAll figures saved to:  {figures_path}")
    print(f"All models saved to:   {models_path}")
    print(f"All results saved to:  {results_path}")
    print("Task 2 complete!")
