"""Phase 2 (signed): Seed fidelity ablation with signed co-activation.

Uses signed cross-covariance for seeding — positive scores seed
excitatory commitment, negative scores seed inhibitory. Logs
per-layer excitatory/inhibitory split of committed edges.
"""
import time, sys, os
os.chdir('/Users/bryan/dev/sorqua')
sys.path.insert(0, '.')

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR100
from ltn.transformer.distillation import ExemplarBuffer

k = int(sys.argv[1])
device = torch.device('mps')
num_epochs = 5
num_tasks = 3
distill_lambda = 10.0
lr = 1e-4
seed_fraction = 0.15

print(f'Signed seed ablation k={k}', flush=True)

# --- Data ---
class Sub(Dataset):
    def __init__(self, ds, idx): self.ds, self.idx = ds, idx
    def __len__(self): return len(self.idx)
    def __getitem__(self, i): return self.ds[self.idx[i]]

train_transform = transforms.Compose([
    transforms.Resize(224), transforms.RandomCrop(224, padding=16),
    transforms.RandomHorizontalFlip(), transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
])
test_transform = transforms.Compose([
    transforms.Resize(224), transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
])
train_ds = CIFAR100('./data/cifar100', train=True, transform=train_transform, download=True)
test_ds = CIFAR100('./data/cifar100', train=False, transform=test_transform, download=True)
train_targets = torch.tensor(train_ds.targets)
test_targets = torch.tensor(test_ds.targets)

def get_task(task_id):
    start = task_id * 10
    end = start + 10
    tr = ((train_targets >= start) & (train_targets < end)).nonzero(as_tuple=True)[0].tolist()
    te = ((test_targets >= start) & (test_targets < end)).nonzero(as_tuple=True)[0].tolist()
    return (DataLoader(Sub(train_ds, tr), batch_size=64, shuffle=True),
            DataLoader(Sub(test_ds, te), batch_size=64),
            list(range(start, end)))

# --- Model ---
model = timm.create_model('vit_base_patch16_224.augreg_in21k', pretrained=True).to(device)
model.eval()
n_layers = len(model.blocks)
n_heads = model.blocks[0].attn.num_heads
d_model = model.embed_dim
d_head = d_model // n_heads

model.head = nn.Linear(d_model, 100).to(device)
nn.init.trunc_normal_(model.head.weight, std=0.02)
nn.init.zeros_(model.head.bias)

# --- Compute SIGNED seed from cross-covariance SVD ---
def compute_seed_scores(task_loader, k_components):
    """Compute per-head SIGNED seed scores from SVD of cross-covariance."""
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

    with torch.no_grad():
        for x, _ in task_loader:
            if n >= 500: break
            x = x.to(device)
            model(x)
            for ell in range(n_layers):
                all_inp[ell].append(layer_inputs[ell][:, 0, :].cpu())
                out_cls = layer_attn_outputs[ell][:, 0, :].cpu()
                for h in range(n_heads):
                    all_out[(ell, h)].append(out_cls[:, h*d_head:(h+1)*d_head])
            n += x.size(0)

    for hk in hooks: hk.remove()
    for ell in range(n_layers): all_inp[ell] = torch.cat(all_inp[ell], dim=0)
    for ell in range(n_layers):
        for h in range(n_heads): all_out[(ell, h)] = torch.cat(all_out[(ell, h)], dim=0)

    N = all_inp[0].shape[0]
    scores = {}

    for ell in range(n_layers):
        inp = all_inp[ell]
        inp_c = inp - inp.mean(dim=0, keepdim=True)
        for h in range(n_heads):
            out = all_out[(ell, h)]
            out_c = out - out.mean(dim=0, keepdim=True)
            C = (out_c.T @ inp_c) / (N - 1)  # [d_head, d_model]

            if k_components == 0:
                # Random signed seed
                scores[(ell, h)] = torch.randn(d_head, d_model)
            else:
                U, S, Vt = torch.linalg.svd(C, full_matrices=False)
                kk = min(k_components, len(S))
                # Signed low-rank reconstruction — sign carries
                # excitatory/inhibitory direction
                scores[(ell, h)] = U[:, :kk] @ torch.diag(S[:kk]) @ Vt[:kk, :]

    return scores

def build_committed_masks(scores, fraction):
    """Build committed masks from signed scores.

    Top fraction by MAGNITUDE are committed. Sign is preserved
    for tracking excitatory vs inhibitory.
    """
    committed = {}
    signs = {}
    all_magnitudes = torch.cat([s.abs().flatten() for s in scores.values()])
    threshold = torch.quantile(all_magnitudes, 1.0 - fraction)

    for key, s in scores.items():
        mask = s.abs() >= threshold
        committed[key] = mask
        signs[key] = torch.sign(s)
    return committed, signs

# --- forward_with_intermediates ---
def _fwi(self, x):
    x = self.patch_embed(x)
    x = self._pos_embed(x)
    x = self.norm_pre(x)
    hiddens = []
    for block in self.blocks:
        x = block(x)
        hiddens.append(x)
    x = self.norm(x)
    return self.head(x[:, self.num_prefix_tokens]), hiddens

import types
model.forward_with_intermediates = types.MethodType(_fwi, model)

# --- Compute seeds ---
train0, test0, classes0 = get_task(0)
scores = compute_seed_scores(train0, k)
committed, commit_signs = build_committed_masks(scores, seed_fraction)

total_committed = sum(m.sum().item() for m in committed.values())
total_weights = sum(m.numel() for m in committed.values())

# Count excitatory vs inhibitory committed edges
n_exc = sum((m & (commit_signs[key] > 0)).sum().item()
            for key, m in committed.items())
n_inh = sum((m & (commit_signs[key] < 0)).sum().item()
            for key, m in committed.items())
print(f'  Committed: {total_committed:,.0f}/{total_weights:,.0f} ({100*total_committed/total_weights:.1f}%)', flush=True)
print(f'  Excitatory: {n_exc:,.0f} ({100*n_exc/max(total_committed,1):.1f}%)  '
      f'Inhibitory: {n_inh:,.0f} ({100*n_inh/max(total_committed,1):.1f}%)', flush=True)

# Per-layer inhibitory fraction
for ell in range(n_layers):
    layer_exc = sum((committed[(ell,h)] & (commit_signs[(ell,h)] > 0)).sum().item()
                     for h in range(n_heads))
    layer_inh = sum((committed[(ell,h)] & (commit_signs[(ell,h)] < 0)).sum().item()
                     for h in range(n_heads))
    layer_total = layer_exc + layer_inh
    if layer_total > 0:
        print(f'    L{ell:2d}: {100*layer_inh/layer_total:.0f}% inhibitory', flush=True)

# --- Training ---
buffer = ExemplarBuffer(per_class=20, temperature=2.0,
                        rep_weight=1.0, logit_weight=1.0, cls_only=True)

# AdamW with weight decay protection: silent weights excluded.
# We apply weight decay manually only to committed weights after step.
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

test_loaders = []

for task_id in range(num_tasks):
    train_loader, test_loader, classes = get_task(task_id)
    test_loaders.append(test_loader)
    t0 = time.time()

    if task_id > 0:
        new_scores = compute_seed_scores(train_loader, k)
        new_committed, new_signs = build_committed_masks(new_scores, seed_fraction)
        for key in committed:
            committed[key] = committed[key] | new_committed[key]
            # Update signs for newly committed weights
            newly = new_committed[key] & ~committed[key]
            if newly.any():
                commit_signs[key][newly] = new_signs[key][newly]
        new_total = sum(m.sum().item() for m in committed.values())
        n_exc = sum((m & (commit_signs[key] > 0)).sum().item()
                    for key, m in committed.items())
        n_inh = sum((m & (commit_signs[key] < 0)).sum().item()
                    for key, m in committed.items())
        print(f'  After T{task_id} seeding: {new_total:,.0f}/{total_weights:,.0f} '
              f'({100*new_total/total_weights:.1f}%) '
              f'exc={100*n_exc/max(n_exc+n_inh,1):.0f}% inh={100*n_inh/max(n_exc+n_inh,1):.0f}%',
              flush=True)

    model.train()
    for epoch in range(num_epochs):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            task_loss = F.cross_entropy(logits, y)
            dist_loss = buffer.distillation_loss(model, device)
            (task_loss + distill_lambda * dist_loss).backward()

            # Freeze committed attention weights
            for ell, block in enumerate(model.blocks):
                qkv = block.attn.qkv
                if qkv.weight.grad is not None:
                    grad = qkv.weight.grad
                    for h in range(n_heads):
                        mask = committed.get((ell, h))
                        if mask is None:
                            continue
                        mask_dev = mask.to(device)
                        for proj_idx in range(3):
                            row_start = proj_idx * d_model + h * d_head
                            row_end = row_start + d_head
                            grad[row_start:row_end][mask_dev] = 0.0

            optimizer.step()

    buffer.store_task(model, train_loader, classes, device)

    model.eval()
    accs = []
    with torch.no_grad():
        for tl in test_loaders:
            correct = total_n = 0
            for x, y in tl:
                x, y = x.to(device), y.to(device)
                correct += (model(x).argmax(1) == y).sum().item()
                total_n += y.size(0)
            accs.append(correct / total_n)

    elapsed = time.time() - t0
    avg = sum(accs) / len(accs)
    t0_acc = accs[0]
    print(f'T{task_id}: avg={avg:.4f} T0={t0_acc:.3f} latest={accs[-1]:.3f} time={elapsed:.0f}s', flush=True)
