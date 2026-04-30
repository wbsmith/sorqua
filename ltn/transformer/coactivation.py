"""Co-activation spectral analysis for pretrained ViTs.

Computes, caches, and loads the cross-covariance matrix and its SVD
factors per layer, per head, per task. The cross-covariance is:

    C^(h,l,k)_ij = E_{x~D_k}[ x_i · AttnOut^(l)_j ]

measured on the CLS token through the frozen pretrained model.

Cache format (torch save):
{
    "model_name": str,
    "task_id": int,
    "n_samples": int,
    "n_layers": int,
    "n_heads": int,
    "d_model": int,
    "d_head": int,
    "cross_cov": {(layer, head): Tensor[d_head, d_model]},
    "U": {(layer, head): Tensor[d_head, d_head]},
    "S": {(layer, head): Tensor[min(d_head, d_model)]},
    "Vt": {(layer, head): Tensor[d_head, d_model]},
}
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def compute_cross_covariance(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    n_samples: int = 500,
) -> dict:
    """Compute per-head cross-covariance of CLS token activations.

    Returns dict with cross_cov, U, S, Vt per (layer, head).
    """
    n_layers = len(model.blocks)
    n_heads = model.blocks[0].attn.num_heads
    d_model = model.embed_dim
    d_head = d_model // n_heads

    layer_inputs = {}
    layer_attn_outputs = {}

    def make_hook(idx):
        def hook(module, input, output):
            layer_inputs[idx] = input[0].detach()
            layer_attn_outputs[idx] = output.detach()
        return hook

    hooks = [block.attn.register_forward_hook(make_hook(i))
             for i, block in enumerate(model.blocks)]

    all_inp = {ell: [] for ell in range(n_layers)}
    all_out = {(ell, h): [] for ell in range(n_layers) for h in range(n_heads)}
    n = 0

    model.eval()
    with torch.no_grad():
        for x, _ in loader:
            if n >= n_samples:
                break
            x = x.to(device)
            model(x)
            for ell in range(n_layers):
                all_inp[ell].append(layer_inputs[ell][:, 0, :].cpu())
                out_cls = layer_attn_outputs[ell][:, 0, :].cpu()
                for h in range(n_heads):
                    all_out[(ell, h)].append(out_cls[:, h*d_head:(h+1)*d_head])
            n += x.size(0)

    for hk in hooks:
        hk.remove()

    for ell in range(n_layers):
        all_inp[ell] = torch.cat(all_inp[ell], dim=0)
    for ell in range(n_layers):
        for h in range(n_heads):
            all_out[(ell, h)] = torch.cat(all_out[(ell, h)], dim=0)

    N = all_inp[0].shape[0]

    cross_cov = {}
    U_dict = {}
    S_dict = {}
    Vt_dict = {}

    for ell in range(n_layers):
        inp = all_inp[ell]
        inp_c = inp - inp.mean(dim=0, keepdim=True)
        for h in range(n_heads):
            out = all_out[(ell, h)]
            out_c = out - out.mean(dim=0, keepdim=True)
            C = (out_c.T @ inp_c) / (N - 1)
            U, S, Vt = torch.linalg.svd(C, full_matrices=False)
            cross_cov[(ell, h)] = C
            U_dict[(ell, h)] = U
            S_dict[(ell, h)] = S
            Vt_dict[(ell, h)] = Vt

    return {
        "n_samples": N,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "d_model": d_model,
        "d_head": d_head,
        "cross_cov": cross_cov,
        "U": U_dict,
        "S": S_dict,
        "Vt": Vt_dict,
    }


def cache_path(cache_dir: str, model_name: str, task_id: int) -> Path:
    return Path(cache_dir) / f"{model_name.replace('/', '_')}_task{task_id}_svd.pt"


def compute_and_cache(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    model_name: str,
    task_id: int,
    cache_dir: str = "cache/svd",
    n_samples: int = 500,
) -> dict:
    """Compute cross-covariance SVD, cache to disk, return factors."""
    path = cache_path(cache_dir, model_name, task_id)

    if path.exists():
        data = torch.load(path, weights_only=False)
        if data.get("n_samples", 0) >= n_samples:
            return data

    result = compute_cross_covariance(model, loader, device, n_samples)
    result["model_name"] = model_name
    result["task_id"] = task_id

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, path)

    return result


def load_cached(
    model_name: str,
    task_id: int,
    cache_dir: str = "cache/svd",
) -> dict | None:
    """Load cached SVD factors if available."""
    path = cache_path(cache_dir, model_name, task_id)
    if path.exists():
        return torch.load(path, weights_only=False)
    return None


def seed_from_svd(
    svd_data: dict,
    k: int,
    seed_fraction: float = 0.15,
) -> dict[tuple[int, int], torch.Tensor]:
    """Build committed masks from cached SVD at rank k.

    Returns {(layer, head): bool_mask[d_head, d_model]}.
    """
    committed = {}
    scores = {}

    for (ell, h), U in svd_data["U"].items():
        S = svd_data["S"][(ell, h)]
        Vt = svd_data["Vt"][(ell, h)]
        kk = min(k, len(S))
        C_approx = U[:, :kk] @ torch.diag(S[:kk]) @ Vt[:kk, :]
        scores[(ell, h)] = C_approx

    all_magnitudes = torch.cat([s.abs().flatten() for s in scores.values()])
    threshold = torch.quantile(all_magnitudes, 1.0 - seed_fraction)

    for key, s in scores.items():
        committed[key] = s.abs() >= threshold

    return committed
