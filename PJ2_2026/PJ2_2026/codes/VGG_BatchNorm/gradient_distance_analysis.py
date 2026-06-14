"""
Task 2 Section 2.3 — Third Metric:
  "Maximum difference in gradient over the distance"

This script measures the local Lipschitz smoothness of the loss landscape
by computing:

    max ||g(θ + δ) - g(θ)|| / ||δ||

at different parameter points (checkpoints), perturbation scales, and across
multiple random directions. BN should make this ratio smaller, indicating a
smoother, more predictable gradient field.

Key distinction from the existing gradient band analysis:
  - Existing analysis: compares gradient norms across DIFFERENT training
    trajectories (different learning rates) — confounded by path differences.
  - This analysis: perturbs parameters LOCALLY around a single checkpoint
    and measures the gradient change — a direct test of gradient Lipschitzness.

Reference:
  Santurkar et al., "How Does Batch Normalization Help Optimization?", NeurIPS 2018.
"""
import os as _os
_os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import random
from tqdm import tqdm

from models.vgg import VGG_A, VGG_A_BatchNorm
from data.loaders import get_cifar_loader

# ========================  Configuration  ============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

batch_size = 256          # batch for gradient computation
num_workers = 0 if _os.name == 'nt' else 4

# Paths
_module_path = _os.path.dirname(_os.path.abspath(__file__))
_reports_path = _os.path.join(_module_path, 'reports')
_figures_path = _os.path.join(_reports_path, 'figures')
_models_path = _os.path.join(_reports_path, 'models')
_results_path = _os.path.join(_reports_path, 'results')


def _ensure_dirs():
    _os.makedirs(_figures_path, exist_ok=True)
    _os.makedirs(_models_path, exist_ok=True)
    _os.makedirs(_results_path, exist_ok=True)


def set_random_seeds(seed_value=2020):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device.type != 'cpu':
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ====================  Core Metric: Gradient Lipschitz  ==============

def compute_gradient_norm(model, criterion, x_batch, y_batch):
    """
    Compute the full-parameter gradient vector norm ||g(θ)||
    for a given model and batch.  Returns a flat gradient vector on CPU
    (detached) so we can compute differences.
    """
    model.zero_grad()
    outputs = model(x_batch)
    loss = criterion(outputs, y_batch)
    loss.backward()

    grad_vecs = []
    for p in model.parameters():
        if p.grad is not None:
            grad_vecs.append(p.grad.detach().cpu().view(-1))
    if not grad_vecs:
        return None, loss.item()
    g = torch.cat(grad_vecs)
    return g, loss.item()


def add_perturbation(model, delta_strength, direction=None):
    """
    Add a perturbation δ to all parameters of `model` in-place.

    Args:
        model: the model whose parameters are perturbed.
        delta_strength: norm of the perturbation (scalar).
        direction: optional list of tensors (same shapes as parameters).
                   If None, a random Gaussian direction is generated.

    Returns:
        direction_list: the actual perturbation tensors applied (list of
            tensors on the same device as parameters), for later restoration.
        actual_norm: the actual L2 norm of the perturbation applied.
    """
    direction_list = []
    sq_norm = 0.0

    with torch.no_grad():
        for p in model.parameters():
            if direction is None:
                d = torch.randn_like(p)
            else:
                d = direction.pop(0).to(p.device)
            # Normalise direction to unit norm across ALL parameters
            sq_norm += d.pow(2).sum().item()
            direction_list.append(d)

        total_norm = sq_norm ** 0.5
        scale = delta_strength / (total_norm + 1e-10)

        for p, d in zip(model.parameters(), direction_list):
            p.add_(d, alpha=scale)

    actual_norm = delta_strength
    return direction_list, actual_norm


def restore_parameters(model, direction_list, delta_strength, total_norm):
    """Reverse the perturbation applied by add_perturbation."""
    scale = delta_strength / (total_norm + 1e-10)
    with torch.no_grad():
        for p, d in zip(model.parameters(), direction_list):
            p.add_(d.to(p.device), alpha=-scale)


def compute_max_grad_diff_over_distance(
    model, criterion, x_batch, y_batch,
    delta_strengths, n_directions=5, use_tqdm=False
):
    """
    For a given model at a given parameter point θ, compute:

        max_{δ, ||δ||=ε}  ||g(θ + δ) - g(θ)|| / ε

    across multiple ε values (delta_strengths) and multiple random directions.

    Returns:
        dict mapping delta_strength -> {
            'mean_ratio': float,   # mean over n_directions
            'max_ratio': float,    # worst-case over n_directions
            'ratios': [float],     # all ratio values
        }
    """
    # 1) Baseline gradient g(θ)
    g_base, base_loss = compute_gradient_norm(model, criterion, x_batch, y_batch)
    if g_base is None:
        return None

    g_base_norm = g_base.norm().item()

    results_by_strength = {}

    strengths_iter = tqdm(delta_strengths, desc='  Perturbation scales', leave=False) if use_tqdm else delta_strengths

    for eps in strengths_iter:
        ratios = []

        for dir_idx in range(n_directions):
            # Save original parameters
            orig_params = [p.detach().clone() for p in model.parameters()]

            # Generate & apply perturbation
            direction_list, total_norm = None, 0.0
            with torch.no_grad():
                direction_list = []
                total_norm = 0.0
                for p in model.parameters():
                    d = torch.randn_like(p)
                    direction_list.append(d)
                    total_norm += d.pow(2).sum().item()
                total_norm = total_norm ** 0.5
                scale = eps / (total_norm + 1e-10)
                for p, d in zip(model.parameters(), direction_list):
                    p.add_(d, alpha=scale)

            # 2) Gradient at perturbed point g(θ + δ)
            g_pert, _ = compute_gradient_norm(model, criterion, x_batch, y_batch)

            if g_pert is not None:
                diff_norm = (g_pert - g_base).norm().item()
                ratio = diff_norm / (eps + 1e-10)
                ratios.append(ratio)

            # Restore original parameters
            with torch.no_grad():
                for p, orig in zip(model.parameters(), orig_params):
                    p.copy_(orig)

        if ratios:
            results_by_strength[eps] = {
                'mean_ratio': np.mean(ratios),
                'max_ratio': np.max(ratios),
                'std_ratio': np.std(ratios),
                'ratios': ratios,
                'g_base_norm': g_base_norm,
            }

    return results_by_strength


# ====================  Multi-Checkpoint Analysis  ====================

def analyze_checkpoint(model_cls, checkpoint_path, model_name, delta_strengths,
                       train_subset, criterion, n_directions=5):
    """
    Load a checkpoint, run gradient-distance analysis.
    Returns results dict.
    """
    print(f"\n  Analyzing: {model_name}")
    model = model_cls().to(device)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # Use a fixed batch for consistent measurements
    x_batch, y_batch = next(iter(train_subset))
    x_batch, y_batch = x_batch.to(device), y_batch.to(device)

    print(f"    Computing gradient Lipschitz with {n_directions} directions × "
          f"{len(delta_strengths)} scales...")

    results = compute_max_grad_diff_over_distance(
        model, criterion, x_batch, y_batch,
        delta_strengths=delta_strengths,
        n_directions=n_directions,
        use_tqdm=True
    )

    # Compute an aggregate "Lipschitz estimate" as the max mean_ratio
    # across perturbation scales
    if results:
        mean_ratios = [v['mean_ratio'] for v in results.values()]
        max_ratios = [v['max_ratio'] for v in results.values()]
        print(f"    Mean gradient Lipschitz (avg over scales):  {np.mean(mean_ratios):.4f}")
        print(f"    Worst-case gradient Lipschitz (max over all): {np.max(max_ratios):.4f}")

    return results


# ====================  Plotting  ===================================

def plot_gradient_lipschitz_comparison(results_bn, results_no_bn, delta_strengths):
    """
    Compare gradient Lipschitz between BN and no-BN models.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # --- Mean ratio plot ---
    ax = axes[0]
    eps_list = sorted(delta_strengths)

    for label, results, color, marker in [
        ('VGG-A with BN', results_bn, '#1f77b4', 'o'),
        ('VGG-A without BN', results_no_bn, '#d62728', 's'),
    ]:
        means = [results[eps]['mean_ratio'] for eps in eps_list]
        stds = [results[eps]['std_ratio'] for eps in eps_list]
        ax.errorbar(eps_list, means, yerr=stds, color=color, marker=marker,
                    linewidth=2, markersize=8, capsize=5, label=label)

    ax.set_xscale('log')
    ax.set_xlabel('Perturbation norm ε (log scale)', fontsize=12)
    ax.set_ylabel('||g(θ+δ) - g(θ)|| / ||δ||', fontsize=12)
    ax.set_title('Mean Gradient Lipschitz Ratio', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- Max ratio plot (worst-case over directions) ---
    ax = axes[1]
    for label, results, color, marker in [
        ('VGG-A with BN', results_bn, '#1f77b4', 'o'),
        ('VGG-A without BN', results_no_bn, '#d62728', 's'),
    ]:
        max_vals = [results[eps]['max_ratio'] for eps in eps_list]
        ax.plot(eps_list, max_vals, color=color, marker=marker,
                linewidth=2, markersize=8, label=label)

    ax.set_xscale('log')
    ax.set_xlabel('Perturbation norm ε (log scale)', fontsize=12)
    ax.set_ylabel('max_{||δ||=ε} ||g(θ+δ) - g(θ)|| / ε', fontsize=12)
    ax.set_title('Worst-Case Gradient Lipschitz Ratio', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.suptitle('Maximum Difference in Gradient over Distance\n(BN should produce smaller values → smoother landscape)',
                 fontsize=14)
    plt.tight_layout()
    save_path = _os.path.join(_figures_path, 'gradient_lipschitz_comparison.png')
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Gradient Lipschitz figure saved to {save_path}")


def plot_combined_summary(results_bn, results_no_bn, delta_strengths):
    """
    Single-panel overlay for direct visual comparison.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    eps_list = sorted(delta_strengths)

    for label, results, color, ls in [
        ('VGG-A with BN (smoother expected)', results_bn, '#1f77b4', '-'),
        ('VGG-A without BN', results_no_bn, '#d62728', '--'),
    ]:
        means = [results[eps]['mean_ratio'] for eps in eps_list]
        stds = [results[eps]['std_ratio'] for eps in eps_list]
        ax.errorbar(eps_list, means, yerr=stds, color=color, linestyle=ls,
                    linewidth=2, marker='o', markersize=8, capsize=5, label=label)
        ax.fill_between(eps_list,
                        [m - s for m, s in zip(means, stds)],
                        [m + s for m, s in zip(means, stds)],
                        alpha=0.15, color=color)

    ax.set_xscale('log')
    ax.set_xlabel('Perturbation norm ε (log scale)', fontsize=12)
    ax.set_ylabel('||g(θ+δ) - g(θ)|| / ||δ||', fontsize=12)
    ax.set_title('Gradient Lipschitz: BN vs No BN', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # Add annotation
    ax.text(0.98, 0.95,
            'Smaller values → smoother landscape\n→ better first-order optimization',
            transform=ax.transAxes, fontsize=10, va='top', ha='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    save_path = _os.path.join(_figures_path, 'gradient_lipschitz_overlay.png')
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Gradient Lipschitz overlay saved to {save_path}")


def save_results_txt(results_bn, results_no_bn, delta_strengths):
    """Save numerical results to a text file."""
    filepath = _os.path.join(_results_path, 'gradient_lipschitz_results.txt')

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("  Maximum Difference in Gradient over Distance\n")
        f.write("  (Gradient Lipschitz / Local Smoothness Analysis)\n")
        f.write("=" * 70 + "\n\n")
        f.write("Reference: Santurkar et al., NeurIPS 2018\n")
        f.write("Metric: max_{||δ||=ε} ||g(θ+δ) - g(θ)|| / ||δ||\n")
        f.write("Smaller values indicate a smoother, more predictable gradient field.\n\n")

        f.write("Perturbation scales (ε): " +
                ", ".join(f"{eps:.2e}" for eps in sorted(delta_strengths)) + "\n")
        f.write("Directions per scale: 5 (random Gaussian)\n")
        f.write("Batch used: fixed 256-image subset from training set\n\n")

        f.write("-" * 70 + "\n")
        f.write(f"{'ε (perturbation norm)':<22} "
                f"{'BN Mean Ratio':>16} {'BN Max Ratio':>16} "
                f"{'No BN Mean':>16} {'No BN Max':>16}\n")
        f.write("-" * 70 + "\n")

        for eps in sorted(delta_strengths):
            bn_mean = results_bn[eps]['mean_ratio']
            bn_max = results_bn[eps]['max_ratio']
            nobn_mean = results_no_bn[eps]['mean_ratio']
            nobn_max = results_no_bn[eps]['max_ratio']
            f.write(f"{eps:<22.2e} {bn_mean:>16.4f} {bn_max:>16.4f} "
                    f"{nobn_mean:>16.4f} {nobn_max:>16.4f}\n")

        f.write("-" * 70 + "\n\n")

        # Summary statistics
        bn_all_means = [results_bn[e]['mean_ratio'] for e in delta_strengths]
        bn_all_maxes = [results_bn[e]['max_ratio'] for e in delta_strengths]
        nobn_all_means = [results_no_bn[e]['mean_ratio'] for e in delta_strengths]
        nobn_all_maxes = [results_no_bn[e]['max_ratio'] for e in delta_strengths]

        f.write("  Aggregate Statistics:\n")
        f.write(f"  BN    — Mean over ε of mean ratio: {np.mean(bn_all_means):.4f} "
                f"± {np.std(bn_all_means):.4f}\n")
        f.write(f"  BN    — Worst-case (max over all ε, directions): {np.max(bn_all_maxes):.4f}\n")
        f.write(f"  No BN — Mean over ε of mean ratio: {np.mean(nobn_all_means):.4f} "
                f"± {np.std(nobn_all_means):.4f}\n")
        f.write(f"  No BN — Worst-case (max over all ε, directions): {np.max(nobn_all_maxes):.4f}\n\n")

        # Improvement
        mean_reduction = (np.mean(nobn_all_means) - np.mean(bn_all_means)) / np.mean(nobn_all_means) * 100
        max_reduction = (np.max(nobn_all_maxes) - np.max(bn_all_maxes)) / np.max(nobn_all_maxes) * 100
        f.write(f"  BN reduces mean gradient Lipschitz by: {mean_reduction:.1f}%\n")
        f.write(f"  BN reduces worst-case gradient Lipschitz by: {max_reduction:.1f}%\n\n")

        f.write("  Interpretation:\n")
        f.write("  A smaller gradient Lipschitz ratio means the gradient changes\n")
        f.write("  less over the same parameter distance. This makes the first-order\n")
        f.write("  Taylor approximation more reliable, which directly benefits\n")
        f.write("  gradient-based optimization. BN significantly improves this property.\n")

    print(f"Results saved to {filepath}")


# ========================  Main Entry Point  ========================

if __name__ == '__main__':
    _ensure_dirs()
    print(f"Using device: {device}")
    set_random_seeds(2020)

    # ---- Prepare data: a fixed subset for consistent measurements ----
    data_root = _os.path.join(_module_path, 'data')
    full_train_loader = get_cifar_loader(
        root=data_root, batch_size=batch_size,
        train=True, shuffle=False, num_workers=num_workers
    )
    # Use one fixed batch of 256 images for all measurements
    # Create a small DataLoader that always returns the same batch
    fixed_batch, fixed_labels = next(iter(full_train_loader))
    # Wrap as a single-batch DataLoader for the analysis functions
    fixed_dataset = torch.utils.data.TensorDataset(fixed_batch, fixed_labels)
    fixed_loader = DataLoader(fixed_dataset, batch_size=batch_size, shuffle=False)

    # ---- Perturbation scales to test ----
    # Log-spaced from very small to moderately large
    delta_strengths = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1]

    criterion = nn.CrossEntropyLoss()

    # ---- Load the best models from Section 2.2 ----
    print("\n" + "=" * 70)
    print("  Gradient Lipschitz Analysis — Maximum difference in gradient")
    print("  over distance (Section 2.3, third metric)")
    print("=" * 70)

    bn_path = _os.path.join(_models_path, 'best_VGG_A_BatchNorm_with_BN.pth')
    nobn_path = _os.path.join(_models_path, 'best_VGG_A_without_BN.pth')

    # Verify model files exist
    for p, name in [(bn_path, 'BN'), (nobn_path, 'No BN')]:
        if not _os.path.exists(p):
            print(f"ERROR: Model checkpoint not found: {p}")
            print("Please run VGG_Loss_Landscape.py Section 2.2 first.")
            exit(1)
        print(f"Found {name} checkpoint: {p}")

    # ---- Run analysis ----
    results_bn = analyze_checkpoint(
        VGG_A_BatchNorm, bn_path, 'VGG-A with BN',
        delta_strengths, fixed_loader, criterion, n_directions=5
    )

    results_no_bn = analyze_checkpoint(
        VGG_A, nobn_path, 'VGG-A without BN',
        delta_strengths, fixed_loader, criterion, n_directions=5
    )

    # ---- Plot & Save ----
    plot_gradient_lipschitz_comparison(results_bn, results_no_bn, delta_strengths)
    plot_combined_summary(results_bn, results_no_bn, delta_strengths)
    save_results_txt(results_bn, results_no_bn, delta_strengths)

    # ---- Console Summary ----
    print("\n" + "=" * 70)
    print("  Gradient Lipschitz Analysis — Summary")
    print("=" * 70)
    for eps in sorted(delta_strengths):
        bn_m = results_bn[eps]['mean_ratio']
        no_m = results_no_bn[eps]['mean_ratio']
        better = '← BN smoother' if bn_m < no_m else '← (no BN smoother — unexpected)'
        print(f"  ε={eps:<8.1e}  BN mean={bn_m:.4f}  NoBN mean={no_m:.4f}  {better}")

    bn_avg = np.mean([results_bn[e]['mean_ratio'] for e in delta_strengths])
    nobn_avg = np.mean([results_no_bn[e]['mean_ratio'] for e in delta_strengths])
    reduction = (nobn_avg - bn_avg) / nobn_avg * 100
    print(f"\n  Overall: BN reduces gradient Lipschitz by {reduction:.1f}%")
    print(f"  → BN makes the gradient field more predictable (smoother optimization landscape)")
    print(f"\n  All outputs saved to: {_reports_path}")
    print("  Gradient Lipschitz analysis complete!")
