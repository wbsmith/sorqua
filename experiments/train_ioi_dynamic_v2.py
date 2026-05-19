"""Stage 1 v2: Dynamic graph on 4-name IOI task.

Changes from v1:
- 4-name IOI (distractors C, D force inhibitory structure)
- Lower commitment thresholds (θ_head=0.005, θ_commit=0.01)
- Fast bootstrap λ=0.8 for first 10 epochs, then λ=0.955
- Analysis of head circuit structure at convergence
"""

import os, sys, time
os.chdir('/Users/bryan/dev/sorqua')
sys.path.insert(0, '.')

import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader

from ltn.dynamic import IOIDataset, DynamicGraphTransformer

device = torch.device('mps')

# --- Data: 4-name IOI ---
print("Generating 4-name IOI dataset...", flush=True)
train_data = IOIDataset(n_samples=50000, seed=42, n_names=4)
test_data = IOIDataset(n_samples=5000, seed=99, n_names=4)
train_loader = DataLoader(train_data, batch_size=128, shuffle=True)
test_loader = DataLoader(test_data, batch_size=256)

vocab_size = train_data.vocab_size
max_len = train_data.max_len
print(f"Vocab: {vocab_size}, Max len: {max_len}, Names per sentence: 4", flush=True)

# Show a sample
s = train_data.samples[0]
words = train_data.vocab.decode(s["input_ids"])
print(f"Sample: {' '.join(words)} → {s['name_a']}", flush=True)
print(f"  A={s['name_a']} pos={s['a_positions']}")
print(f"  B={s['name_b']} pos={s['b_positions']}")
print(f"  C={s['name_c']} pos={s.get('c_positions')}")
print(f"  D={s['name_d']} pos={s.get('d_positions')}")

# --- Model: lower thresholds ---
model = DynamicGraphTransformer(
    vocab_size=vocab_size,
    d_model=64,
    d_head=16,
    n_heads=16,
    n_mlp=64,
    max_seq_len=max_len,
    n_seed_heads=2,
    epsilon_silent=0.01,
    lambda_decay=0.8,        # fast bootstrap — will switch to 0.955 at epoch 10
    theta_head=0.005,        # lower: fire during learning window
    theta_edge=0.1,          # lower
    theta_commit=0.01,       # much lower: commit before RPE collapses
    k_svd=4,
    lambda_depth=0.01,
).to(device)

print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
assert not isinstance(optimizer, torch.optim.AdamW)

# --- Training ---
num_epochs = 50
bootstrap_epochs = 10

print(f"\nTraining {num_epochs} epochs (bootstrap λ=0.8 for {bootstrap_epochs} epochs)")
print(f"Pool: {model.n_heads} heads, {model.n_mlp} MLP neurons")
print(f"Thresholds: θ_head={model.theta_head} θ_commit={model.theta_commit} θ_edge={model.theta_edge}")
print(flush=True)

for epoch in range(num_epochs):
    t0 = time.time()

    # Switch to slow λ after bootstrap
    if epoch == bootstrap_epochs:
        model.lambda_decay = 0.955
        print(f"  Epoch {epoch}: λ switched to 0.955 (consolidation phase)", flush=True)

    model.train()
    epoch_loss = epoch_correct = epoch_total = n_batches = 0

    for input_ids, target_ids, lengths in train_loader:
        input_ids = input_ids.to(device)
        target_ids = target_ids.to(device)

        optimizer.zero_grad()
        logits = model(input_ids)

        B = input_ids.size(0)
        last_pos = torch.tensor([l - 1 for l in lengths], device=device)
        last_logits = logits[torch.arange(B, device=device), last_pos]

        task_loss = F.cross_entropy(last_logits, target_ids)
        depth_loss = model.depth_consistency_loss()
        loss = task_loss + model.lambda_depth * depth_loss

        loss.backward()
        model.zero_silent_gradients()
        optimizer.step()

        delta = model.compute_rpe(task_loss.item())
        model.update_accumulators(delta)

        epoch_correct += (last_logits.argmax(1) == target_ids).sum().item()
        epoch_total += B
        epoch_loss += task_loss.item()
        n_batches += 1

    # Evaluate
    model.eval()
    test_correct = test_total = 0
    with torch.no_grad():
        for input_ids, target_ids, lengths in test_loader:
            input_ids = input_ids.to(device)
            target_ids = target_ids.to(device)
            logits = model(input_ids)
            B = input_ids.size(0)
            last_pos = torch.tensor([l - 1 for l in lengths], device=device)
            last_logits = logits[torch.arange(B, device=device), last_pos]
            test_correct += (last_logits.argmax(1) == target_ids).sum().item()
            test_total += B

    train_acc = epoch_correct / epoch_total
    test_acc = test_correct / test_total
    elapsed = time.time() - t0
    stats = model.get_stats()
    h = stats["head_states"]
    v = stats["head_valences"]
    m = stats["mlp_states"]

    if epoch % 2 == 0 or epoch == num_epochs - 1:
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

    if epoch % 10 == 0 and h["committed"] > 0:
        print("  Committed graph:", flush=True)
        model.print_committed_graph()

# --- Final analysis ---
print("\n=== Final committed graph ===", flush=True)
model.print_committed_graph()
stats = model.get_stats()
print(f"\nFinal stats: {stats}", flush=True)

# --- Attention pattern analysis ---
print("\n=== Head circuit analysis ===", flush=True)
model.eval()
input_ids, target_ids, lengths = next(iter(test_loader))
input_ids = input_ids.to(device)

with torch.no_grad():
    B, T = input_ids.shape
    positions = torch.arange(T, device=device).unsqueeze(0)
    r = model.token_embed(input_ids) + model.pos_embed(positions)

    active_heads = [i for i, h in enumerate(model.heads) if h.state != "silent"]
    if not active_heads:
        active_heads = [0, 1]

    for idx in active_heads[:6]:
        head = model.heads[idx]
        Q = head.W_Q(r)
        K = head.W_K(r)
        attn = (Q @ K.transpose(-2, -1)) * head.scale
        attn = attn.softmax(dim=-1)

        # Attention from last position to each name type
        a_attn, b_attn, c_attn, d_attn, other_attn = [], [], [], [], []
        for b_idx in range(min(B, 200)):
            s = test_data.samples[b_idx]
            seq_len = lengths[b_idx]
            last_a = attn[b_idx, seq_len - 1]
            a_att = sum(last_a[p].item() for p in s["a_positions"])
            b_att = sum(last_a[p].item() for p in s["b_positions"])
            c_att = sum(last_a[p].item() for p in s.get("c_positions", []))
            d_att = sum(last_a[p].item() for p in s.get("d_positions", []))
            other = 1.0 - a_att - b_att - c_att - d_att
            a_attn.append(a_att)
            b_attn.append(b_att)
            c_attn.append(c_att)
            d_attn.append(d_att)
            other_attn.append(other)

        # OV circuit
        name_embeds = model.token_embed.weight[test_data.vocab.name_ids].detach()
        OV = head.W_O.weight @ head.W_V.weight
        ov_out = name_embeds @ OV.T
        name_logits = ov_out @ model.unembed.weight.T
        name_to_name = name_logits[:, test_data.vocab.name_ids]
        diag = torch.diag(name_to_name).mean().item()
        offdiag = (name_to_name.sum() - torch.diag(name_to_name).sum()).item() / (24 * 23)

        v_str = f"{'+'if head.valence > 0 else '-'}" if head.state == "committed" else "?"
        print(
            f"\nHead {idx} [{head.state}, {v_str}]:"
            f"\n  Attn from last pos → A(IO)={np.mean(a_attn):.3f} "
            f"B(subj)={np.mean(b_attn):.3f} "
            f"C={np.mean(c_attn):.3f} D={np.mean(d_attn):.3f} "
            f"other={np.mean(other_attn):.3f}"
            f"\n  OV: diag={diag:.3f} offdiag={offdiag:.3f} "
            f"(positive=copying, negative=suppressing)",
            flush=True,
        )
