"""Standard Split CIFAR-100 benchmark: 10 tasks × 10 classes.

Matches L2P/DualPrompt protocol:
- ViT-B/16 pretrained on ImageNet-21k
- 224×224 input (upsampled from 32×32)
- 5 epochs per task
- Class-incremental: no task ID at test time
- Average accuracy across all seen tasks after each task
"""
import time, sys, os
os.chdir('/Users/bryan/dev/sorqua')
sys.path.insert(0, '/Users/bryan/dev/sorqua')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR100

method = sys.argv[1]  # "distill", "full", "lora"
label = sys.argv[2] if len(sys.argv) > 2 else method

device = torch.device('mps')
num_epochs = 5
num_tasks = 10
classes_per_task = 10
distill_lambda = 10.0
lr = 1e-4
batch_size = 64
model_name = 'vit_base_patch16_224.augreg_in21k'

print(f'{label} method={method} model={model_name} tasks={num_tasks}x{classes_per_task}', flush=True)

# --- Data ---
class _ImageSubset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]

train_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.RandomCrop(224, padding=16),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
])
test_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
])
train_ds = CIFAR100('./data/cifar100', train=True, transform=train_transform, download=True)
test_ds = CIFAR100('./data/cifar100', train=False, transform=test_transform, download=True)
train_targets = torch.tensor(train_ds.targets)
test_targets = torch.tensor(test_ds.targets)

def get_task(task_id):
    start = task_id * classes_per_task
    end = start + classes_per_task
    tr_idx = ((train_targets >= start) & (train_targets < end)).nonzero(as_tuple=True)[0].tolist()
    te_idx = ((test_targets >= start) & (test_targets < end)).nonzero(as_tuple=True)[0].tolist()
    return (
        DataLoader(_ImageSubset(train_ds, tr_idx), batch_size=batch_size, shuffle=True),
        DataLoader(_ImageSubset(test_ds, te_idx), batch_size=batch_size),
        list(range(start, end)),
    )

# --- Model setup ---
import timm
from ltn.transformer.distillation import ExemplarBuffer

if method == "distill":
    model = timm.create_model(model_name, pretrained=True, num_classes=100).to(device)

    buffer = ExemplarBuffer(per_class=20, temperature=2.0,
                            rep_weight=1.0, logit_weight=1.0, cls_only=True)

    def _forward_with_intermediates(self, x):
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
    model.forward_with_intermediates = types.MethodType(_forward_with_intermediates, model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

elif method == "full":
    model = timm.create_model(model_name, pretrained=True, num_classes=100).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    buffer = None

elif method == "lora":
    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, rank: int = 8):
            super().__init__()
            self.base = base
            base.weight.requires_grad_(False)
            if base.bias is not None:
                base.bias.requires_grad_(False)
            self.lora_a = nn.Parameter(torch.randn(rank, base.in_features) * 0.01)
            self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        def forward(self, x):
            return self.base(x) + F.linear(x, self.lora_b @ self.lora_a)

    model = timm.create_model(model_name, pretrained=True, num_classes=100)
    for p in model.parameters():
        p.requires_grad_(False)
    model.head.weight.requires_grad_(True)
    model.head.bias.requires_grad_(True)

    lora_params = []
    for block in model.blocks:
        lora_qkv = LoRALinear(block.attn.qkv, rank=8)
        block.attn.qkv = lora_qkv
        lora_params.extend([lora_qkv.lora_a, lora_qkv.lora_b])

    model = model.to(device)
    lora_count = sum(p.numel() for p in lora_params)
    total = sum(p.numel() for p in model.parameters())
    print(f'  LoRA params: {lora_count:,} ({100*lora_count/total:.2f}%)', flush=True)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=0.01,
    )
    buffer = None

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f'  Params: {total:,} (trainable: {trainable:,})', flush=True)

# --- Training loop ---
test_loaders = []

for task_id in range(num_tasks):
    train_loader, test_loader, classes = get_task(task_id)
    test_loaders.append(test_loader)
    t0 = time.time()

    model.train()
    for epoch in range(num_epochs):
        epoch_task = epoch_dist = n_b = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            task_loss = F.cross_entropy(logits, y)

            if buffer is not None:
                dist_loss = buffer.distillation_loss(model, device)
                loss = task_loss + distill_lambda * dist_loss
                epoch_dist += dist_loss.item()
            else:
                loss = task_loss

            loss.backward()
            optimizer.step()
            epoch_task += task_loss.item()
            n_b += 1

    if buffer is not None:
        buffer.store_task(model, train_loader, classes, device)
        print(f'  Buffer: {buffer.num_exemplars} exemplars', flush=True)

    # Evaluate on all seen tasks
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
    latest = accs[-1]
    print(f'T{task_id}: avg={avg:.4f} T0={t0_acc:.3f} latest={latest:.3f} time={elapsed:.0f}s', flush=True)

# Final summary
print(flush=True)
print(f'=== {label} Final ===', flush=True)
print(f'Average accuracy: {avg:.4f}', flush=True)
print(f'T0 retention: {accs[0]:.4f}', flush=True)
acc_str = ' '.join(f'T{i}={a:.3f}' for i, a in enumerate(accs))
print(f'Per-task: {acc_str}', flush=True)
