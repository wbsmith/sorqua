"""
Spectral visualization for co-activation SVD analysis.
Assumes SVD factors are cached as:
  cache[task_id][layer][head] = {'U': ..., 'S': ..., 'Vt': ...}
or loaded from disk via torch.load().

All four visualizations described in the brief.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm
import torch
from pathlib import Path

# -----------------------------------------------------------------------
# Load cached SVD factors
# -----------------------------------------------------------------------

def load_svd_cache(cache_path: str) -> dict:
    """
    Load cached SVD factors.
    Expected structure:
      cache[task_id][layer][head] = {'U': Tensor, 'S': Tensor, 'Vt': Tensor}
    """
    return torch.load(cache_path, map_location='cpu')


def effective_rank(S: np.ndarray, tau: float = 0.90) -> int:
    """Minimum k such that top-k singular values explain tau of variance."""
    cumvar = np.cumsum(S**2) / (S**2).sum()
    k = int(np.searchsorted(cumvar, tau)) + 1
    return min(k, len(S))


def principal_angle_similarity(U1: np.ndarray, U2: np.ndarray, k: int = 5) -> float:
    """
    Similarity between two subspaces spanned by leading k singular vectors.
    Returns mean cosine of principal angles in [0, 1].
    1.0 = identical subspaces, 0.0 = orthogonal subspaces.
    """
    k = min(k, U1.shape[1], U2.shape[1])
    V1 = U1[:, :k]
    V2 = U2[:, :k]
    # Singular values of V1^T V2 are cosines of principal angles
    _, svals, _ = np.linalg.svd(V1.T @ V2, full_matrices=False)
    return float(np.clip(svals, 0, 1).mean())


# -----------------------------------------------------------------------
# Figure 1: Singular value decay curves by layer depth
# -----------------------------------------------------------------------

def plot_spectral_decay(cache: dict, task_id: int = 0,
                         n_singular: int = 30,
                         save_path: str = None):
    """
    Overlay singular value decay curves for early, middle, and late layers.
    Averaged across heads within each layer group.
    """
    task = cache[task_id]
    n_layers = len(task)
    n_heads = len(task[0])

    early  = list(range(0, n_layers // 3))
    middle = list(range(n_layers // 3, 2 * n_layers // 3))
    late   = list(range(2 * n_layers // 3, n_layers))

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {'Early layers': '#2196F3', 'Middle layers': '#FF9800',
              'Late layers': '#E91E63'}

    for label, layers in [('Early layers', early),
                           ('Middle layers', middle),
                           ('Late layers', late)]:
        spectra = []
        for ell in layers:
            for h in range(n_heads):
                S = task[ell][h]['S'].numpy()
                # Normalize to fraction of total variance
                s_norm = S**2 / (S**2).sum()
                spectra.append(s_norm[:n_singular])
        spectra = np.array(spectra)
        mean_spec = spectra.mean(axis=0)
        std_spec  = spectra.std(axis=0)
        xs = np.arange(1, len(mean_spec) + 1)

        ax.plot(xs, mean_spec, color=colors[label], label=label, linewidth=2)
        ax.fill_between(xs, mean_spec - std_spec, mean_spec + std_spec,
                         color=colors[label], alpha=0.15)

    ax.set_xlabel('Singular value rank', fontsize=12)
    ax.set_ylabel('Fraction of variance explained', fontsize=12)
    ax.set_title(f'Singular value decay by layer depth (task {task_id})',
                 fontsize=13)
    ax.legend(fontsize=11)
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


# -----------------------------------------------------------------------
# Figure 2: Effective rank heatmap (layer x head)
# -----------------------------------------------------------------------

def plot_effective_rank_heatmap(cache: dict, task_id: int = 0,
                                 tau: float = 0.90,
                                 save_path: str = None):
    """
    Heatmap of effective rank k_tau across layers x heads for one task.
    """
    task = cache[task_id]
    n_layers = len(task)
    n_heads  = len(task[0])

    ranks = np.zeros((n_layers, n_heads))
    for ell in range(n_layers):
        for h in range(n_heads):
            S = task[ell][h]['S'].numpy()
            ranks[ell, h] = effective_rank(S, tau=tau)

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(ranks, aspect='auto', cmap='viridis',
                   interpolation='nearest')
    plt.colorbar(im, ax=ax, label=f'Effective rank (τ={tau})')

    ax.set_xlabel('Attention head', fontsize=12)
    ax.set_ylabel('Layer', fontsize=12)
    ax.set_title(f'Effective rank: layer × head (task {task_id}, τ={tau})',
                 fontsize=13)
    ax.set_xticks(range(n_heads))
    ax.set_yticks(range(n_layers))
    ax.set_xticklabels([f'H{h}' for h in range(n_heads)], fontsize=8)
    ax.set_yticklabels([f'L{ell}' for ell in range(n_layers)], fontsize=8)

    # Annotate cells with rank value
    for ell in range(n_layers):
        for h in range(n_heads):
            ax.text(h, ell, str(int(ranks[ell, h])),
                    ha='center', va='center', fontsize=7,
                    color='white' if ranks[ell, h] > ranks.max() * 0.6 else 'black')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


# -----------------------------------------------------------------------
# Figure 3: Cross-task spectral similarity matrix
# -----------------------------------------------------------------------

def plot_cross_task_similarity(cache: dict, layer: int, head: int,
                                k: int = 5,
                                save_path: str = None):
    """
    Task x task similarity matrix for a specific (layer, head).
    Similarity = mean cosine of principal angles between leading k
    singular vectors across task pairs.
    """
    task_ids = sorted(cache.keys())
    n_tasks  = len(task_ids)
    sim_matrix = np.eye(n_tasks)

    Us = {}
    for t in task_ids:
        Us[t] = cache[t][layer][head]['U'].numpy()

    for i, t1 in enumerate(task_ids):
        for j, t2 in enumerate(task_ids):
            if i < j:
                sim = principal_angle_similarity(Us[t1], Us[t2], k=k)
                sim_matrix[i, j] = sim
                sim_matrix[j, i] = sim

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(sim_matrix, vmin=0, vmax=1, cmap='RdYlGn',
                   interpolation='nearest')
    plt.colorbar(im, ax=ax, label='Subspace similarity (principal angles)')

    ax.set_xticks(range(n_tasks))
    ax.set_yticks(range(n_tasks))
    ax.set_xticklabels([f'T{t}' for t in task_ids], fontsize=9)
    ax.set_yticklabels([f'T{t}' for t in task_ids], fontsize=9)
    ax.set_title(f'Cross-task spectral similarity\nLayer {layer}, Head {head} '
                 f'(top-{k} singular vectors)', fontsize=12)

    # Annotate
    for i in range(n_tasks):
        for j in range(n_tasks):
            ax.text(j, i, f'{sim_matrix[i,j]:.2f}',
                    ha='center', va='center', fontsize=8,
                    color='black')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


# -----------------------------------------------------------------------
# Figure 4: Stability vs. depth profile
# -----------------------------------------------------------------------

def plot_stability_vs_depth(cache: dict, k: int = 5,
                             save_path: str = None):
    """
    Mean cross-task spectral similarity aggregated across heads,
    plotted as a function of layer depth.
    Shows how functional stability varies with depth under sequential
    fine-tuning.
    """
    task_ids = sorted(cache.keys())
    n_layers = len(cache[task_ids[0]])
    n_heads  = len(cache[task_ids[0]][0])
    n_tasks  = len(task_ids)

    layer_stability = np.zeros(n_layers)
    layer_stability_std = np.zeros(n_layers)

    for ell in range(n_layers):
        head_sims = []
        for h in range(n_heads):
            # All pairwise task similarities for this head
            pair_sims = []
            for i, t1 in enumerate(task_ids):
                for j, t2 in enumerate(task_ids):
                    if i < j:
                        U1 = cache[t1][ell][h]['U'].numpy()
                        U2 = cache[t2][ell][h]['U'].numpy()
                        pair_sims.append(
                            principal_angle_similarity(U1, U2, k=k)
                        )
            head_sims.append(np.mean(pair_sims))

        layer_stability[ell]     = np.mean(head_sims)
        layer_stability_std[ell] = np.std(head_sims)

    fig, ax = plt.subplots(figsize=(9, 5))
    xs = np.arange(n_layers)
    ax.plot(xs, layer_stability, 'o-', color='#3F51B5', linewidth=2,
            markersize=6, label='Mean cross-task similarity')
    ax.fill_between(xs,
                    layer_stability - layer_stability_std,
                    layer_stability + layer_stability_std,
                    alpha=0.2, color='#3F51B5', label='±1 std across heads')

    ax.axhline(y=layer_stability.mean(), color='gray', linestyle='--',
               alpha=0.5, label=f'Global mean ({layer_stability.mean():.2f})')

    ax.set_xlabel('Layer depth', fontsize=12)
    ax.set_ylabel('Mean cross-task spectral similarity', fontsize=12)
    ax.set_title('Functional stability vs. layer depth\n'
                 '(1.0 = identical structure across tasks, 0.0 = orthogonal)',
                 fontsize=12)
    ax.set_xticks(xs)
    ax.set_xticklabels([f'L{ell}' for ell in xs], fontsize=9)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


# -----------------------------------------------------------------------
# All-in-one summary figure
# -----------------------------------------------------------------------

def plot_summary(cache: dict, task_id: int = 0, tau: float = 0.90,
                 k: int = 5, save_path: str = None):
    """
    2x2 summary figure with all four visualizations.
    """
    task_ids = sorted(cache.keys())
    task = cache[task_id]
    n_layers = len(task)
    n_heads  = len(task[0])

    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 2, hspace=0.4, wspace=0.3)

    # --- Panel A: Decay curves ---
    ax_a = fig.add_subplot(gs[0, 0])
    n_singular = 20
    early  = list(range(0, n_layers // 3))
    middle = list(range(n_layers // 3, 2 * n_layers // 3))
    late   = list(range(2 * n_layers // 3, n_layers))
    colors = {'Early': '#2196F3', 'Middle': '#FF9800', 'Late': '#E91E63'}
    for label, layers in [('Early', early), ('Middle', middle), ('Late', late)]:
        spectra = []
        for ell in layers:
            for h in range(n_heads):
                S = task[ell][h]['S'].numpy()
                s_norm = S**2 / (S**2).sum()
                spectra.append(s_norm[:n_singular])
        mean_spec = np.array(spectra).mean(axis=0)
        ax_a.plot(range(1, n_singular+1), mean_spec,
                  color=colors[label], label=f'{label} layers', linewidth=2)
    ax_a.set_yscale('log')
    ax_a.set_xlabel('Rank')
    ax_a.set_ylabel('Variance fraction')
    ax_a.set_title(f'A: Spectral decay by depth (task {task_id})')
    ax_a.legend(fontsize=9)
    ax_a.grid(True, alpha=0.3)

    # --- Panel B: Effective rank heatmap ---
    ax_b = fig.add_subplot(gs[0, 1])
    ranks = np.zeros((n_layers, n_heads))
    for ell in range(n_layers):
        for h in range(n_heads):
            S = task[ell][h]['S'].numpy()
            ranks[ell, h] = effective_rank(S, tau=tau)
    im_b = ax_b.imshow(ranks, aspect='auto', cmap='viridis')
    plt.colorbar(im_b, ax=ax_b, label=f'k (τ={tau})')
    ax_b.set_xlabel('Head')
    ax_b.set_ylabel('Layer')
    ax_b.set_title(f'B: Effective rank layer×head (task {task_id})')

    # --- Panel C: Cross-task similarity for a late layer ---
    ax_c = fig.add_subplot(gs[1, 0])
    late_layer = n_layers - 3
    head_0 = 0
    n_tasks = len(task_ids)
    sim_matrix = np.eye(n_tasks)
    Us = {t: cache[t][late_layer][head_0]['U'].numpy() for t in task_ids}
    for i, t1 in enumerate(task_ids):
        for j, t2 in enumerate(task_ids):
            if i < j:
                s = principal_angle_similarity(Us[t1], Us[t2], k=k)
                sim_matrix[i, j] = s
                sim_matrix[j, i] = s
    im_c = ax_c.imshow(sim_matrix, vmin=0, vmax=1, cmap='RdYlGn')
    plt.colorbar(im_c, ax=ax_c, label='Similarity')
    ax_c.set_xticks(range(n_tasks))
    ax_c.set_yticks(range(n_tasks))
    ax_c.set_xticklabels([f'T{t}' for t in task_ids], fontsize=8)
    ax_c.set_yticklabels([f'T{t}' for t in task_ids], fontsize=8)
    ax_c.set_title(f'C: Cross-task similarity\n(Layer {late_layer}, Head {head_0})')

    # --- Panel D: Stability vs depth ---
    ax_d = fig.add_subplot(gs[1, 1])
    layer_stability = np.zeros(n_layers)
    for ell in range(n_layers):
        head_sims = []
        for h in range(n_heads):
            pair_sims = []
            for i, t1 in enumerate(task_ids):
                for j, t2 in enumerate(task_ids):
                    if i < j:
                        U1 = cache[t1][ell][h]['U'].numpy()
                        U2 = cache[t2][ell][h]['U'].numpy()
                        pair_sims.append(
                            principal_angle_similarity(U1, U2, k=k))
            head_sims.append(np.mean(pair_sims))
        layer_stability[ell] = np.mean(head_sims)
    ax_d.plot(range(n_layers), layer_stability, 'o-', color='#3F51B5',
              linewidth=2, markersize=5)
    ax_d.set_ylim(0, 1)
    ax_d.set_xlabel('Layer depth')
    ax_d.set_ylabel('Mean cross-task similarity')
    ax_d.set_title('D: Functional stability vs. depth')
    ax_d.grid(True, alpha=0.3)

    fig.suptitle('Co-Activation Spectral Analysis of Pretrained ViT-B/16',
                 fontsize=14, fontweight='bold', y=1.01)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


# -----------------------------------------------------------------------
# Example usage
# -----------------------------------------------------------------------

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=str, required=True,
                        help='Path to cached SVD factors (torch .pt file)')
    parser.add_argument('--output_dir', type=str, default='./spectral_plots')
    parser.add_argument('--tau', type=float, default=0.90)
    parser.add_argument('--k', type=int, default=5,
                        help='Number of singular vectors for similarity')
    args = parser.parse_args()

    Path(args.output_dir).mkdir(exist_ok=True)
    cache = load_svd_cache(args.cache)
    task_ids = sorted(cache.keys())
    print(f"Loaded cache: {len(task_ids)} tasks, "
          f"{len(cache[task_ids[0]])} layers, "
          f"{len(cache[task_ids[0]][0])} heads")

    # Individual plots
    plot_spectral_decay(cache, task_id=task_ids[0], tau=args.tau,
                        save_path=f'{args.output_dir}/decay_curves.png')

    plot_effective_rank_heatmap(cache, task_id=task_ids[0], tau=args.tau,
                                save_path=f'{args.output_dir}/rank_heatmap.png')

    # Cross-task similarity for early and late layers
    n_layers = len(cache[task_ids[0]])
    plot_cross_task_similarity(cache, layer=2, head=0, k=args.k,
                               save_path=f'{args.output_dir}/similarity_early.png')
    plot_cross_task_similarity(cache, layer=n_layers-3, head=0, k=args.k,
                               save_path=f'{args.output_dir}/similarity_late.png')

    plot_stability_vs_depth(cache, k=args.k,
                            save_path=f'{args.output_dir}/stability_depth.png')

    plot_summary(cache, task_id=task_ids[0], tau=args.tau, k=args.k,
                 save_path=f'{args.output_dir}/summary.png')

    print(f"\nAll plots saved to {args.output_dir}/")
