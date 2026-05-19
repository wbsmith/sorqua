"""Co-activation spectral analysis for conv networks (ResNet).

Computes, caches, and loads the cross-covariance matrix and its SVD
factors per residual block. The cross-covariance is between input
channels and output channels, averaged over spatial positions:

    C^(l)_ij = Cov_{x~D}[ input_channel_i, output_channel_j ]

For residual blocks, computes BOTH the full block output (F(x) + x)
and the residual-only output (F(x), skip subtracted). The skip
connection contaminates the cross-covariance by mixing the learned
transformation with the identity; the residual-only version isolates
the block's learned co-activation structure.

Cache format (torch save):
{
    "model_name": str,
    "label": str,
    "n_samples": int,
    "n_blocks": int,
    "cross_cov": {block_idx: Tensor[out_c, in_c]},
    "cross_cov_residual": {block_idx: Tensor[out_c, in_c]},
    "U": {block_idx: Tensor[...]},
    "S": {block_idx: Tensor[...]},
    "Vt": {block_idx: Tensor[...]},
    "U_residual": {block_idx: ...},
    "S_residual": {block_idx: ...},
    "Vt_residual": {block_idx: ...},
}
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def compute_conv_cross_covariance(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    n_samples: int = 5000,
    model_type: str = "standard",
) -> dict:
    """Compute per-block cross-covariance for a ResNet.

    Supports:
      model_type="standard" — torchvision ResNet-18
      model_type="ltn" — TernaryNodeResNet18

    Returns dict with cross_cov, cross_cov_residual, and SVD factors.
    """
    model.eval()

    # Identify residual blocks
    if model_type == "standard":
        blocks = []
        for stage in [model.layer1, model.layer2, model.layer3, model.layer4]:
            for block in stage:
                blocks.append(block)
    elif model_type == "ltn":
        blocks = []
        for stage in [model.layer1, model.layer2, model.layer3, model.layer4]:
            for block in stage:
                blocks.append(block)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    n_blocks = len(blocks)

    # Hook to capture block input, residual output (pre-skip), and full output
    block_data = {}

    def make_hooks(block_idx, block):
        data = {"input": [], "residual": [], "full_output": []}
        block_data[block_idx] = data

        def input_hook(module, inp, out):
            data["input"].append(inp[0].detach())

        def output_hook(module, inp, out):
            data["full_output"].append(out.detach())

        # For the residual: hook the bn2 output (before skip addition)
        def residual_hook(module, inp, out):
            data["residual"].append(out.detach())

        hooks = []
        hooks.append(block.register_forward_hook(input_hook))

        # bn2 is the last operation before skip addition in BasicBlock
        if hasattr(block, "bn2"):
            hooks.append(block.bn2.register_forward_hook(residual_hook))

        hooks.append(block.register_forward_hook(
            lambda m, i, o: data["full_output"].append(o.detach()) or o
        ))

        return hooks

    # Wait — the output_hook and the lambda both append to full_output.
    # Let me fix this: use only the forward hook on the block itself.
    block_data = {}
    all_hooks = []

    for idx, block in enumerate(blocks):
        data = {"input": [], "residual": [], "full_output": []}
        block_data[idx] = data

        def make_input_hook(d):
            def hook(module, inp, out):
                d["input"].append(inp[0].detach())
            return hook

        def make_residual_hook(d):
            def hook(module, inp, out):
                d["residual"].append(out.detach())
            return hook

        def make_output_hook(d):
            def hook(module, inp, out):
                d["full_output"].append(out.detach())
            return hook

        all_hooks.append(block.register_forward_pre_hook(
            lambda m, inp, d=data: d["input"].append(inp[0].detach())
        ))

        if hasattr(block, "bn2"):
            all_hooks.append(block.bn2.register_forward_hook(make_residual_hook(data)))

        all_hooks.append(block.register_forward_hook(make_output_hook(data)))

    # Run data through model
    n = 0
    with torch.no_grad():
        for x, _ in loader:
            if n >= n_samples:
                break
            x = x.to(device)
            model(x)
            n += x.size(0)

    for h in all_hooks:
        h.remove()

    # Compute cross-covariance per block
    result = {
        "n_samples": n,
        "n_blocks": n_blocks,
        "cross_cov": {},
        "cross_cov_residual": {},
        "U": {}, "S": {}, "Vt": {},
        "U_residual": {}, "S_residual": {}, "Vt_residual": {},
    }

    for idx in range(n_blocks):
        data = block_data[idx]
        inp = torch.cat(data["input"], dim=0)      # [N, in_c, H, W]
        full = torch.cat(data["full_output"], dim=0)  # [N, out_c, H', W']

        # Spatial average → [N, C]
        inp_avg = inp.mean(dim=(2, 3)).cpu()    # [N, in_c]
        full_avg = full.mean(dim=(2, 3)).cpu()  # [N, out_c]

        # Center
        inp_c = inp_avg - inp_avg.mean(dim=0, keepdim=True)
        full_c = full_avg - full_avg.mean(dim=0, keepdim=True)
        N = inp_c.shape[0]

        # Cross-covariance: [out_c, in_c]
        C_full = (full_c.T @ inp_c) / (N - 1)
        U, S, Vt = torch.linalg.svd(C_full, full_matrices=False)
        result["cross_cov"][idx] = C_full
        result["U"][idx] = U
        result["S"][idx] = S
        result["Vt"][idx] = Vt

        # Residual-only (skip subtracted)
        if data["residual"]:
            res = torch.cat(data["residual"], dim=0)
            res_avg = res.mean(dim=(2, 3)).cpu()
            res_c = res_avg - res_avg.mean(dim=0, keepdim=True)
            C_res = (res_c.T @ inp_c) / (N - 1)
            U_r, S_r, Vt_r = torch.linalg.svd(C_res, full_matrices=False)
            result["cross_cov_residual"][idx] = C_res
            result["U_residual"][idx] = U_r
            result["S_residual"][idx] = S_r
            result["Vt_residual"][idx] = Vt_r

    return result


def cache_conv_path(cache_dir: str, model_name: str, label: str) -> Path:
    return Path(cache_dir) / f"{model_name}_{label}_conv_svd.pt"


def compute_and_cache_conv(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    model_name: str,
    label: str,
    model_type: str = "standard",
    cache_dir: str = "cache/svd_conv",
    n_samples: int = 5000,
) -> dict:
    """Compute conv cross-covariance SVD, cache to disk."""
    path = cache_conv_path(cache_dir, model_name, label)

    if path.exists():
        data = torch.load(path, weights_only=False)
        if data.get("n_samples", 0) >= n_samples:
            return data

    result = compute_conv_cross_covariance(
        model, loader, device, n_samples, model_type
    )
    result["model_name"] = model_name
    result["label"] = label

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, path)

    return result


def print_spectral_summary(result: dict, label: str = ""):
    """Print per-block effective rank and cumulative variance."""
    n_blocks = result["n_blocks"]
    print(f"\n{'=' * 60}")
    print(f"Spectral Summary: {label}")
    print(f"{'=' * 60}")

    for version, prefix in [("", "Full (F(x)+x)"), ("_residual", "Residual (F(x))")]:
        S_key = f"S{version}"
        if not result.get(S_key):
            continue

        print(f"\n  {prefix}:")
        for idx in range(n_blocks):
            if idx not in result[S_key]:
                continue
            S = result[S_key][idx]
            cumvar = torch.cumsum(S ** 2, dim=0) / (S ** 2).sum()
            eff_rank = ((S ** 2).sum() / (S ** 2).max()).item()
            k50 = (cumvar < 0.5).sum().item() + 1
            k90 = (cumvar < 0.9).sum().item() + 1
            k99 = (cumvar < 0.99).sum().item() + 1
            n_dim = len(S)
            print(f"    Block {idx:2d}: eff_rank={eff_rank:5.1f}  "
                  f"k@50%={k50:3d}  k@90%={k90:3d}  k@99%={k99:3d}  "
                  f"(max_rank={n_dim})")
