"""Stage 1 v3: Dynamic graph on 4-name IOI — clean selection.

All heads start provisional (structural equality). No fast bootstrap.
λ=0.955 throughout, θ_commit=0.2. The gate must differentiate heads
over 20-30 epochs of sustained activity before committing.

Key diagnostic: per-head accumulator distribution at every epoch.
Should show bimodal emergence — some heads growing fast, others
decaying — before any commitments fire.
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

# --- Data ---
print("Generating 4-name IOI dataset...", flush=True)
train_data = IOIDataset(n_samples=50000, seed=42, n_names=4)
test_data = IOIDataset(n_samples=5000, seed=99, n_names=4)
train_loader = DataLoader(train_data, batch_size=128, shuffle=True)
test_loader = DataLoader(test_data, batch_size=256)

print(f"Vocab: {train_data.vocab_size}, Max len: {train_data.max_len}", flush=True)

# --- Model ---
model = DynamicGraphTransformer(
    vocab_size=train_data.vocab_size,
    d_model=64,
    d_head=16,
    n_heads=16,
    n_mlp=64,
    max_seq_len=train_data.max_len,
    epsilon_silent=0.01,
    lambda_decay=0.955,
    theta_head=0.05,
    theta_edge=0.3,
    theta_commit=0.5,         # moderate — inhibition handles selectivity now
    k_svd=4,
    lambda_depth=0.01,
    beta_lateral=0.5,         # lateral inhibition: similar heads suppress each other
    gamma_global=2.0,         # global inhibition: committed fraction raises the bar
    gamma_noise_std=0.3,      # per-head noise on global inhibition
    # edge_align_method="svd" is the default
).to(device)

print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
print(f"λ={model.lambda_decay}, θ_commit={model.theta_commit}, "
      f"β_lat={model.beta_lateral}, γ_glob={model.gamma_global}±{model.gamma_noise_std}",
      flush=True)

optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
assert not isinstance(optimizer, torch.optim.AdamW)

# --- Training ---
num_epochs = 100
print(f"\nTraining {num_epochs} epochs — no bootstrap phase")
print(f"Pool: {model.n_heads} heads, {model.n_mlp} MLP neurons (all provisional)")
print(flush=True)

for epoch in range(num_epochs):
    t0 = time.time()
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

    # Accumulator distribution diagnostic
    head_accums = sorted([model.heads[i].A_self.item() for i in range(model.n_heads)],
                          reverse=True)

    if epoch % 5 == 0 or epoch == num_epochs - 1 or h["committed"] > 0:
        print(
            f"E{epoch:3d}: train={train_acc:.3f} test={test_acc:.3f} "
            f"loss={epoch_loss/n_batches:.3f} "
            f"heads=[s={h['silent']} p={h['provisional']} "
            f"c={h['committed']}(+{v['excitatory']}/-{v['inhibitory']})] "
            f"edges={stats['committed_edges']} "
            f"δ={delta:+.3f} time={elapsed:.0f}s",
            flush=True,
        )
        # Show accumulator distribution: top 4, bottom 4
        top4 = ' '.join(f'{a:.4f}' for a in head_accums[:4])
        bot4 = ' '.join(f'{a:.4f}' for a in head_accums[-4:])
        print(f"    A_self: top4=[{top4}] ... bot4=[{bot4}]", flush=True)

    # Print committed graph when new commitments happen
    if h["committed"] > 0 and epoch % 10 == 0:
        print("  Committed graph:", flush=True)
        model.print_committed_graph()

# --- Final analysis ---
print("\n=== Final committed graph ===", flush=True)
model.print_committed_graph()
stats = model.get_stats()
print(f"\nFinal stats: {stats}", flush=True)
print(f"\nAll head accumulators:", flush=True)
for i in range(model.n_heads):
    h = model.heads[i]
    print(f"  H{i:2d}: A_self={h.A_self.item():.6f} state={h.state} "
          f"{'v='+str(int(h.valence)) if h.state=='committed' else ''}", flush=True)

# --- Circuit analysis ---
print("\n=== Head circuit analysis ===", flush=True)
model.eval()
input_ids, target_ids, lengths = next(iter(test_loader))
input_ids = input_ids.to(device)

with torch.no_grad():
    B, T = input_ids.shape
    positions = torch.arange(T, device=device).unsqueeze(0)
    r = model.token_embed(input_ids) + model.pos_embed(positions)

    active_heads = [i for i, h in enumerate(model.heads)
                    if h.state in ("committed", "provisional")]

    # Only analyze committed + top provisional by accumulator
    accum_order = sorted(range(model.n_heads),
                          key=lambda i: model.heads[i].A_self.item(), reverse=True)
    analyze = accum_order[:6]

    for idx in analyze:
        head = model.heads[idx]
        Q = head.W_Q(r)
        K = head.W_K(r)
        attn = (Q @ K.transpose(-2, -1)) * head.scale
        attn = attn.softmax(dim=-1)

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

        name_embeds = model.token_embed.weight[test_data.vocab.name_ids].detach()
        OV = head.W_O.weight @ head.W_V.weight
        ov_out = name_embeds @ OV.T
        name_logits = ov_out @ model.unembed.weight.T
        name_to_name = name_logits[:, test_data.vocab.name_ids]
        diag = torch.diag(name_to_name).mean().item()
        offdiag = (name_to_name.sum() - torch.diag(name_to_name).sum()).item() / (24 * 23)

        v_str = f"{'+'if head.valence > 0 else '-'}" if head.state == "committed" else "?"
        print(
            f"\nH{idx:2d} [{head.state[:4]}, {v_str}] A={head.A_self.item():.4f}:"
            f"\n  Attn→ A(IO)={np.mean(a_attn):.3f} B(subj)={np.mean(b_attn):.3f} "
            f"C={np.mean(c_attn):.3f} D={np.mean(d_attn):.3f} "
            f"other={np.mean(other_attn):.3f}"
            f"\n  OV: diag={diag:.3f} offdiag={offdiag:.3f}",
            flush=True,
        )
