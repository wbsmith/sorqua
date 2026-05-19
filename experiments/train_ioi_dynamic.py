"""Stage 1: Dynamic graph on IOI task.

Tests whether the three-factor gate discovers the known IOI circuit:
  - S-inhibition head (inhibitory, suppresses repeated name)
  - Name mover head (excitatory, copies indirect object to output)

Success criteria:
  1. Committed subgraph recovers 2-3 heads matching IOI circuit
  2. Accuracy matches or exceeds a standard 2-layer transformer
  3. Committed subgraph uses fewer FLOPs than dense equivalent
"""

import os, sys, time
os.chdir('/Users/bryan/dev/sorqua')
sys.path.insert(0, '.')

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ltn.dynamic import IOIDataset, DynamicGraphTransformer

device = torch.device('mps')

# --- Data ---
print("Generating IOI dataset...", flush=True)
train_data = IOIDataset(n_samples=50000, seed=42)
test_data = IOIDataset(n_samples=5000, seed=99)
train_loader = DataLoader(train_data, batch_size=128, shuffle=True)
test_loader = DataLoader(test_data, batch_size=256)

vocab_size = train_data.vocab_size
max_len = train_data.max_len
print(f"Vocab size: {vocab_size}, Max seq len: {max_len}", flush=True)

# --- Model ---
model = DynamicGraphTransformer(
    vocab_size=vocab_size,
    d_model=64,
    d_head=16,
    n_heads=16,
    n_mlp=64,
    max_seq_len=max_len,
    lambda_decay=0.955,
    theta_head=0.1,
    theta_edge=0.3,
    theta_commit=0.5,
    k_svd=4,
    lambda_depth=0.01,
).to(device)

param_count = sum(p.numel() for p in model.parameters())
print(f"Parameters: {param_count:,}", flush=True)

# Adam — no AdamW (silent weights must not be decayed)
optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
assert not isinstance(optimizer, torch.optim.AdamW)

# --- Training ---
num_epochs = 100
print(f"\nTraining {num_epochs} epochs on IOI task", flush=True)
print(f"Pool: {model.n_heads} heads, {model.n_mlp} MLP neurons", flush=True)
print()

for epoch in range(num_epochs):
    t0 = time.time()
    model.train()
    epoch_loss = 0
    epoch_correct = 0
    epoch_total = 0
    n_batches = 0

    for input_ids, target_ids, lengths in train_loader:
        input_ids = input_ids.to(device)
        target_ids = target_ids.to(device)

        optimizer.zero_grad()
        logits = model(input_ids)  # [B, T, vocab]

        # Loss on the last real token position (predicting the IO name)
        batch_size = input_ids.size(0)
        last_positions = torch.tensor(
            [l - 1 for l in lengths], device=device
        )
        last_logits = logits[torch.arange(batch_size, device=device), last_positions]

        task_loss = F.cross_entropy(last_logits, target_ids)
        depth_loss = model.depth_consistency_loss()
        loss = task_loss + model.lambda_depth * depth_loss

        loss.backward()
        model.zero_silent_gradients()
        optimizer.step()

        # RPE and accumulator updates
        delta = model.compute_rpe(task_loss.item())
        model.update_accumulators(delta)

        # Accuracy (over name tokens only)
        name_ids = set(train_data.vocab.name_ids)
        preds = last_logits.argmax(dim=-1)
        epoch_correct += (preds == target_ids).sum().item()
        epoch_total += batch_size
        epoch_loss += task_loss.item()
        n_batches += 1

    # --- Evaluate ---
    model.eval()
    test_correct = test_total = 0
    with torch.no_grad():
        for input_ids, target_ids, lengths in test_loader:
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)
            logits = model(input_ids)
            batch_size = input_ids.size(0)
            last_positions = torch.tensor(
                [l - 1 for l in lengths], device=device
            )
            last_logits = logits[
                torch.arange(batch_size, device=device), last_positions
            ]
            preds = last_logits.argmax(dim=-1)
            test_correct += (preds == target_ids).sum().item()
            test_total += batch_size

    train_acc = epoch_correct / epoch_total
    test_acc = test_correct / test_total
    elapsed = time.time() - t0
    stats = model.get_stats()

    if epoch % 5 == 0 or epoch == num_epochs - 1:
        h = stats["head_states"]
        v = stats["head_valences"]
        m = stats["mlp_states"]
        print(
            f"E{epoch:3d}: train={train_acc:.3f} test={test_acc:.3f} "
            f"loss={epoch_loss/n_batches:.3f} "
            f"heads=[s={h['silent']} p={h['provisional']} "
            f"c={h['committed']}(+{v['excitatory']}/-{v['inhibitory']})] "
            f"mlp=[s={m['silent']} p={m['provisional']} c={m['committed']}] "
            f"edges={stats['committed_edges']} "
            f"δ={delta:+.3f} time={elapsed:.0f}s",
            flush=True,
        )

    # Print committed graph structure periodically
    if epoch % 20 == 0 and stats["head_states"]["committed"] > 0:
        print("  Committed graph:", flush=True)
        model.print_committed_graph()

print("\n=== Final committed graph ===", flush=True)
model.print_committed_graph()
stats = model.get_stats()
print(f"\nFinal stats: {stats}", flush=True)
