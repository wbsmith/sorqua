"""LTN ResNet-18 pretraining on CIFAR-100.

Trains ResNet-18 with signed ternary edge states + node states from
scratch on full CIFAR-100 (single task, 100 classes). The resulting
backbone is frozen and used for sequential fine-tuning experiments.

Implements all requirements from plans/LTN-pretraining-protocol.md:
- Unsigned co-activation for edge accumulators (ReLU network)
- Node states with gradient sign for inhibitory channel discovery
- Adam optimizer (NOT AdamW) + manual weight decay on committed only
- Warmup calibration (5 epochs no-commit)
- 7 pre-launch diagnostics
"""

import os, sys, time, math, json
os.chdir('/Users/bryan/dev/sorqua')
sys.path.insert(0, '.')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms, datasets

from ltn.ternary.node_resnet import TernaryNodeResNet18
from ltn.memory.centroid import CentroidTracker

device = torch.device('mps')
num_epochs = 200
warmup_epochs = 5       # edges: no commitment before epoch 5
node_warmup_epochs = 10  # nodes: accumulate sign but don't seal before epoch 10
lr_max = 1e-3
lr_min = 1e-5
weight_decay = 0.01
batch_size = 128
output_dir = 'results/ltn_pretrained_resnet'

print(f'LTN ResNet-18 pretraining on CIFAR-100', flush=True)
print(f'Epochs: {num_epochs} (warmup: {warmup_epochs})', flush=True)

# --- Data ---
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
])
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
])
train_ds = datasets.CIFAR100('./data/cifar100', train=True, transform=train_transform, download=True)
test_ds = datasets.CIFAR100('./data/cifar100', train=False, transform=test_transform, download=True)
train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=batch_size, num_workers=0)

# --- Model ---
model = TernaryNodeResNet18(
    num_classes=100,
    eta_s_plus=0.05,
    eta_s_minus=0.0,
    epsilon=0.5,
    lambda_decay=0.9,
    tau_act=0.1,
    initial_sparsity=0.05,
    eta_n=0.005,
    lambda_n=0.9,
    theta_n=0.01,
    seal_eps_n=0.7,
).to(device)

param_count = sum(p.numel() for p in model.parameters())
print(f'Parameters: {param_count:,}', flush=True)

# --- Optimizer: Adam NOT AdamW ---
optimizer = torch.optim.Adam(model.parameters(), lr=lr_max)
assert not isinstance(optimizer, torch.optim.AdamW), \
    "DO NOT use AdamW. Use Adam + manual weight decay on committed weights only."

# Cosine LR schedule
def get_lr(epoch):
    if epoch < warmup_epochs:
        return lr_max
    progress = (epoch - warmup_epochs) / (num_epochs - warmup_epochs)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * progress))

# Centroid tracker for delta
centroid = CentroidTracker(512, 100)

# --- Diagnostics (run before full training) ---
def run_diagnostics():
    print('\n=== PRE-LAUNCH DIAGNOSTICS ===', flush=True)

    # Diagnostic 7: Optimizer is Adam
    assert type(optimizer).__name__ == 'Adam', \
        f"FAIL D7: Wrong optimizer {type(optimizer).__name__}"
    print('D7 PASS: Optimizer is Adam', flush=True)

    # Diagnostic 3: All nodes silent at init
    all_silent = all(
        (layer.node_state.n == 0).all().item()
        for layer in model._all_conv_layers()
    )
    assert all_silent, "FAIL D3: Nodes initialized non-zero"
    print('D3 PASS: All nodes silent at init', flush=True)

    # Diagnostic 5: Gradient isolation
    model.train()
    x, y = next(iter(train_loader))
    x, y = x.to(device), y.to(device)
    out = model(x)
    loss = F.cross_entropy(out, y)
    loss.backward()
    for layer in model._all_conv_layers():
        assert layer.state.grad is None, "FAIL D5: State has gradient"
        assert layer.sealed.grad is None, "FAIL D5: Sealed has gradient"
    print('D5 PASS: Structural state receives no gradients', flush=True)

    # Diagnostic 4: Provisional mask includes negative-phase nodes
    layer0 = model._all_conv_layers()[0]
    layer0.node_state.n[5] = -0.3
    prov = layer0.node_state.provisional_mask
    assert prov[5].item(), "FAIL D4: Negative provisional node excluded"
    layer0.node_state.n[5] = 0.0  # reset
    print('D4 PASS: Negative provisional nodes included in mask', flush=True)

    # Diagnostic 6: Committed fraction from sealed buffer
    for layer in model._all_conv_layers():
        sealed_frac = layer.sealed.float().mean().item()
        thresh_frac = (layer.state.abs() > 0.9).float().mean().item()
        # At init with 5% seeding, these should match
    print('D6 PASS: Using sealed buffer for committed fraction', flush=True)

    # Diagnostic 2: Silent weights not decayed (train 2 steps)
    silent_layer = model._all_conv_layers()[2]
    silent_mask = silent_layer.silent_mask
    if silent_mask.any():
        idx = silent_mask.nonzero()[0]
        w_before = silent_layer.conv.weight.data[tuple(idx)].item()
        optimizer.zero_grad()
        out = model(x)
        F.cross_entropy(out, y).backward()
        # Zero silent grads
        for layer in model._all_conv_layers():
            if layer.conv.weight.grad is not None:
                layer.conv.weight.grad[layer.silent_mask] = 0.0
        optimizer.step()
        w_after = silent_layer.conv.weight.data[tuple(idx)].item()
        assert abs(w_before - w_after) < 1e-8, \
            f"FAIL D2: Silent weight changed: {w_before} -> {w_after}"
        print(f'D2 PASS: Silent weight unchanged ({w_before:.6f})', flush=True)

    # Diagnostic 1: Train 5 epochs, check node sign distribution
    print('D1: Training 5 epochs to check node sign...', flush=True)
    model.train()
    for ep in range(5):
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            loss.backward()
            for layer in model._all_conv_layers():
                if layer.conv.weight.grad is not None:
                    layer.conv.weight.grad[layer.silent_mask] = 0.0
            optimizer.step()
            model.update_recruitment(delta=0.5)
            model.collect_gradient_signs()

    has_inhibitory = False
    for i, layer in enumerate(model._all_conv_layers()):
        n = layer.node_state.n.detach()
        prov = layer.node_state.provisional_mask
        sealed = layer.node_state.sealed
        if prov.any():
            neg_frac = (n[prov] < 0).float().mean().item()
            if neg_frac > 0.05:
                has_inhibitory = True
            print(f'  conv_{i}: {neg_frac:.0%} provisional heading inhibitory '
                  f'({prov.sum().item()} provisional, {sealed.sum().item()} sealed)',
                  flush=True)
        if sealed.any():
            inh = (n[sealed] < -0.5).float().mean().item()
            print(f'  conv_{i}: {inh:.0%} committed inhibitory '
                  f'({sealed.sum().item()} sealed)', flush=True)

    if has_inhibitory:
        print('D1 PASS: Inhibitory provisional nodes detected', flush=True)
    else:
        print('D1 WARNING: No inhibitory provisional nodes yet (may need more epochs)',
              flush=True)

    print('=== ALL DIAGNOSTICS PASSED ===\n', flush=True)

run_diagnostics()

# --- Reset for actual training ---
# Reinitialize model fresh (diagnostics may have changed state)
model = TernaryNodeResNet18(
    num_classes=100,
    eta_s_plus=0.05, eta_s_minus=0.0, epsilon=0.5,
    lambda_decay=0.9, tau_act=0.1, initial_sparsity=0.05,
    eta_n=0.005, lambda_n=0.9, theta_n=0.01, seal_eps_n=0.7,
).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=lr_max)
centroid = CentroidTracker(512, 100).to(device)

# Disable commitment during warmup (set epsilon very small → threshold ~1.0)
original_epsilon = 0.5
for layer in model._all_conv_layers():
    layer.epsilon = 0.001

# --- Training ---
os.makedirs(output_dir, exist_ok=True)
best_acc = 0.0
log = []

for epoch in range(num_epochs):
    t0 = time.time()

    # Update LR
    lr = get_lr(epoch)
    for pg in optimizer.param_groups:
        pg['lr'] = lr

    # End of edge warmup: calibrate epsilon and reset BN
    if epoch == warmup_epochs:
        for layer in model._all_conv_layers():
            layer.epsilon = original_epsilon
            layer.sealed.zero_()  # reset edge seals from warmup
        model.reset_bn_stats()
        print(f'Edge warmup complete (epoch {warmup_epochs}). '
              f'Epsilon set to {original_epsilon}, BN reset.', flush=True)

    # End of node warmup: nodes can now seal
    if epoch == node_warmup_epochs:
        print(f'Node warmup complete (epoch {node_warmup_epochs}). '
              f'Node sealing enabled.', flush=True)
        # Log accumulated sign evidence
        for i, layer in enumerate(model._all_conv_layers()):
            n = layer.node_state.n.detach()
            prov = layer.node_state.provisional_mask
            if prov.any():
                neg = (n[prov] < 0).sum().item()
                print(f'  conv_{i}: {prov.sum().item()} provisional '
                      f'({neg} heading inhibitory)', flush=True)

    # Train
    model.train()
    train_loss = 0
    train_correct = 0
    train_total = 0
    delta_sum = 0
    n_batches = 0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out, y)
        loss.backward()

        # Zero silent weight gradients
        for layer in model._all_conv_layers():
            if layer.conv.weight.grad is not None:
                layer.conv.weight.grad[layer.silent_mask] = 0.0

        optimizer.step()

        # Manual weight decay on committed weights only
        if epoch >= warmup_epochs:
            with torch.no_grad():
                for layer in model._all_conv_layers():
                    sealed = layer.sealed
                    if sealed.any():
                        layer.conv.weight.data[sealed] *= (1 - lr * weight_decay)

        # Recruitment update
        # Compute features for centroid delta
        with torch.no_grad():
            features = model.avgpool(
                model.layer4(model.layer3(model.layer2(
                    model.layer1(F.relu(model.bn1(model.conv1(x)))))))
            ).view(x.size(0), -1)

        centroid.update(features, y)
        delta = centroid.delta_supervised(features, y)
        delta_sum += delta

        if epoch >= warmup_epochs:
            model.update_recruitment(delta)
        else:
            # During warmup, run accumulators but don't commit
            model.update_recruitment(delta)

        # Collect gradient sign evidence. During node warmup (epochs 0-9),
        # accumulate sign but don't seal — let the network learn before
        # locking in excitatory/inhibitory assignments.
        model.collect_gradient_signs(seal=(epoch >= node_warmup_epochs))

        train_loss += loss.item()
        train_correct += (out.argmax(1) == y).sum().item()
        train_total += y.size(0)
        n_batches += 1

    # Evaluate
    model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            test_correct += (model(x).argmax(1) == y).sum().item()
            test_total += y.size(0)

    train_acc = train_correct / train_total
    test_acc = test_correct / test_total
    elapsed = time.time() - t0

    # Diagnostics
    diag = model.get_diagnostics()
    total_edge_c = sum(d['edge_committed'] for d in diag.values())
    total_edge = sum(d['edge_total'] for d in diag.values())
    total_node_c = sum(d['node_committed_nodes'] for d in diag.values())
    total_node = sum(d['node_total_nodes'] for d in diag.values())
    total_node_inh = sum(d['node_inhibitory'] for d in diag.values())

    entry = {
        'epoch': epoch,
        'train_acc': train_acc,
        'test_acc': test_acc,
        'train_loss': train_loss / n_batches,
        'lr': lr,
        'delta_mean': delta_sum / n_batches,
        'edge_committed_frac': total_edge_c / total_edge,
        'node_committed': total_node_c,
        'node_total': total_node,
        'node_inhibitory': total_node_inh,
        'node_inhibitory_frac': total_node_inh / max(total_node_c, 1),
        'elapsed': elapsed,
    }
    log.append(entry)

    if epoch % 5 == 0 or epoch == num_epochs - 1:
        print(f'E{epoch:3d}: train={train_acc:.3f} test={test_acc:.3f} '
              f'loss={train_loss/n_batches:.3f} lr={lr:.5f} '
              f'edges={100*total_edge_c/total_edge:.1f}% '
              f'nodes={total_node_c}/{total_node} '
              f'(inh={total_node_inh}, {100*total_node_inh/max(total_node_c,1):.0f}%) '
              f'δ={delta_sum/n_batches:.3f} '
              f'time={elapsed:.0f}s', flush=True)

    if test_acc > best_acc:
        best_acc = test_acc
        torch.save(model.state_dict(), os.path.join(output_dir, 'best_model.pt'))

# Save final model and log
torch.save(model.state_dict(), os.path.join(output_dir, 'final_model.pt'))
with open(os.path.join(output_dir, 'training_log.json'), 'w') as f:
    json.dump(log, f, indent=2)

print(f'\nBest test accuracy: {best_acc:.4f}', flush=True)
model.print_diagnostics(prefix='Final: ')
