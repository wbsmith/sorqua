"""Multi-seed reproducibility check for dynamic graph IOI.

Five seeds, same hyperparameters as the 1-committed-head result.
Reports per seed: which head committed, when, final accuracy,
runner-up accumulator, and ablation confirmation.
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
seeds = [42, 99, 137, 256, 7]
max_epochs = 30

print("=" * 60, flush=True)
print("Multi-seed reproducibility: 4-name IOI with lateral inhibition", flush=True)
print(f"Seeds: {seeds}, max epochs: {max_epochs}", flush=True)
print("=" * 60, flush=True)

results = []

for seed_idx, seed in enumerate(seeds):
    print(f"\n{'='*60}", flush=True)
    print(f"Seed {seed} ({seed_idx+1}/{len(seeds)})", flush=True)
    print(f"{'='*60}", flush=True)

    # Different seed for data AND model init
    torch.manual_seed(seed)
    train_data = IOIDataset(n_samples=50000, seed=seed, n_names=4)
    test_data = IOIDataset(n_samples=5000, seed=seed + 1000, n_names=4)
    train_loader = DataLoader(train_data, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=256)

    model = DynamicGraphTransformer(
        vocab_size=train_data.vocab_size,
        d_model=64, d_head=16, n_heads=16, n_mlp=64,
        max_seq_len=train_data.max_len,
        epsilon_silent=0.01,
        lambda_decay=0.955,
        theta_head=0.05,
        theta_edge=0.3,
        theta_commit=0.5,
        k_svd=4,
        lambda_depth=0.01,
        beta_lateral=0.5,
        gamma_global=2.0,
        gamma_noise_std=0.3,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

    commit_epoch = None
    commit_head_idx = None
    commit_runner_up = None

    for epoch in range(max_epochs):
        t0 = time.time()
        model.train()
        epoch_correct = epoch_total = 0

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
            (task_loss + model.lambda_depth * depth_loss).backward()
            model.zero_silent_gradients()
            optimizer.step()
            delta = model.compute_rpe(task_loss.item())
            model.update_accumulators(delta)
            epoch_correct += (last_logits.argmax(1) == target_ids).sum().item()
            epoch_total += B

        # Test accuracy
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

        # Track first commitment
        if commit_epoch is None and h["committed"] > 0:
            commit_epoch = epoch
            for i, head in enumerate(model.heads):
                if head.state == "committed":
                    commit_head_idx = i
                    break
            # Runner-up: highest A_self among non-committed
            runner_ups = [(i, model.heads[i].A_self.item())
                          for i in range(16) if model.heads[i].state != "committed"]
            runner_ups.sort(key=lambda x: -x[1])
            commit_runner_up = runner_ups[0][1] if runner_ups else 0.0

        head_accums = sorted([model.heads[i].A_self.item() for i in range(16)], reverse=True)
        top2 = f"{head_accums[0]:.4f}, {head_accums[1]:.4f}"

        if epoch % 5 == 0 or (commit_epoch == epoch):
            print(f"  E{epoch:3d}: train={train_acc:.3f} test={test_acc:.3f} "
                  f"c={h['committed']} top2=[{top2}] time={elapsed:.0f}s", flush=True)

        # Early stop: committed + 100% accuracy for 3 consecutive epochs
        if h["committed"] > 0 and test_acc >= 0.99 and epoch >= commit_epoch + 3:
            print(f"  Converged at epoch {epoch}", flush=True)
            break

    # --- Ablation: remove the committed head, check accuracy drops ---
    final_test_acc = test_acc
    ablation_acc = None
    if commit_head_idx is not None:
        saved_state = model.heads[commit_head_idx].state
        model.heads[commit_head_idx].state = "silent"
        model.eval()
        abl_correct = abl_total = 0
        with torch.no_grad():
            for input_ids, target_ids, lengths in test_loader:
                input_ids = input_ids.to(device)
                target_ids = target_ids.to(device)
                logits = model(input_ids)
                B = input_ids.size(0)
                last_pos = torch.tensor([l - 1 for l in lengths], device=device)
                last_logits = logits[torch.arange(B, device=device), last_pos]
                abl_correct += (last_logits.argmax(1) == target_ids).sum().item()
                abl_total += B
        ablation_acc = abl_correct / abl_total
        model.heads[commit_head_idx].state = saved_state

    n_committed = sum(1 for h in model.heads if h.state == "committed")
    result = {
        "seed": seed,
        "committed_head": commit_head_idx,
        "n_committed": n_committed,
        "commit_epoch": commit_epoch,
        "runner_up_A": commit_runner_up,
        "final_test_acc": final_test_acc,
        "ablation_acc": ablation_acc,
    }
    results.append(result)

    print(f"\n  Result: head=H{commit_head_idx}, epoch={commit_epoch}, "
          f"acc={final_test_acc:.3f}, ablation={ablation_acc:.3f}, "
          f"runner_up_A={commit_runner_up:.4f}", flush=True)

# --- Summary ---
print("\n" + "=" * 60, flush=True)
print("SUMMARY", flush=True)
print("=" * 60, flush=True)
print(f"{'Seed':>6} {'Head':>5} {'Epoch':>6} {'Acc':>6} {'Ablation':>9} "
      f"{'Runner-up A':>12} {'N_committed':>12}", flush=True)
print("-" * 60, flush=True)
for r in results:
    print(f"{r['seed']:>6} H{r['committed_head']:>3} {r['commit_epoch']:>6} "
          f"{r['final_test_acc']:>6.3f} {r['ablation_acc']:>9.3f} "
          f"{r['runner_up_A']:>12.4f} {r['n_committed']:>12}", flush=True)

heads_committed = [r["committed_head"] for r in results]
epochs = [r["commit_epoch"] for r in results if r["commit_epoch"] is not None]
print(f"\nHead indices: {heads_committed} ({'vary' if len(set(heads_committed)) > 1 else 'SAME'})")
print(f"Commit epochs: {epochs} (mean={np.mean(epochs):.1f}, std={np.std(epochs):.1f})")
print(f"All 100% accuracy: {all(r['final_test_acc'] >= 0.99 for r in results)}")
print(f"All ablation drops: {all(r['ablation_acc'] < 0.5 for r in results if r['ablation_acc'] is not None)}")
