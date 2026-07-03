# -*- coding: utf-8 -*-
"""
BS-02: Random-Layer Baseline for Surgical Correction
=====================================================
Kill-test for the diagnostic pipeline (Paper 2, arXiv 2603.28921).

Question: is gradient-attribution layer selection better than picking
3 random layer groups? If random ~= diagnostic, the "central experiment"
of the paper is noise and v3 must be reframed around the schedule result.

Design (single kernel, ~2.5h on P100):
  - Load the EXACT paper baseline model from kernel beta-scheduling-v2
    (/kaggle/input/beta-scheduling-v2/beta_results_gpu/model_baseline.pt)
  - Reproduce the diagnostic pick (gradient attribution on errors, median cut)
  - 7 correction arms, identical protocol (30 ep, lr_max*0.1 cosine, physics mu):
      diag   = diagnostic top-3 layer groups   (expect layer3/conv1/layer2)
      anti   = bottom-3 layer groups           (control: "healthy" layers)
      rand-1..5 = random 3-of-7 combos, RNG(2026), != diag, != anti
  - Metric per arm: errors fixed / new errors / net, acc before/after.

Caveat replicated on purpose: surgical unfreeze matches layer names by
SUBSTRING (so 'conv1' also unfreezes layerN.*.conv1) — same as the paper's
protocol (35 tensors for {layer3,conv1,layer2}). Selection semantics are
identical across all arms, so the comparison is fair.
"""

import subprocess, sys, os

def fix_pytorch_if_needed():
    import torch
    if not torch.cuda.is_available():
        return
    cap = torch.cuda.get_device_capability(0)
    print(f"GPU: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]})", flush=True)
    if cap < (7, 0) and 'PYTORCH_FIXED' not in os.environ:
        print("Installing PyTorch 2.4.1 for pre-sm70 GPU...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
            "torch==2.4.1+cu121", "torchvision==0.19.1+cu121",
            "--index-url", "https://download.pytorch.org/whl/cu121"])
        os.environ['PYTORCH_FIXED'] = '1'
        os.execv(sys.executable, [sys.executable] + sys.argv)

fix_pytorch_if_needed()

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
import numpy as np
import json
import math
import time
import copy
import itertools
from pathlib import Path
from collections import defaultdict
import functools
print = functools.partial(print, flush=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
RESULTS_DIR = Path('/kaggle/working/bs02_results')
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

def find_checkpoint():
    """Kernel data source mount layout varies — search for the file."""
    import glob
    print("Contents of /kaggle/input:")
    for p in sorted(glob.glob('/kaggle/input/**/*', recursive=True))[:60]:
        print(f"  {p}")
    hits = glob.glob('/kaggle/input/**/model_baseline.pt', recursive=True)
    return hits[0] if hits else None

CKPT = find_checkpoint()

CONFIG = {'lr_max': 0.1, 'lr_min': 1e-4, 'weight_decay': 5e-4, 'seed': 42}
GROUPS = ['conv1', 'bn1', 'layer1', 'layer2', 'layer3', 'layer4', 'fc']
SURGERY_EPOCHS = 30

# ============================================================
# Data / model (identical to beta-scheduling-v2)
# ============================================================
def get_cifar10_loaders(batch_size=128, num_workers=2):
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    trainset = torchvision.datasets.CIFAR10(root='/kaggle/working/data', train=True, download=True, transform=transform_train)
    testset = torchvision.datasets.CIFAR10(root='/kaggle/working/data', train=False, download=True, transform=transform_test)
    return (
        torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True),
        torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True),
    )

def make_resnet18_cifar(num_classes=10):
    model = models.resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            total_loss += loss.item() * inputs.size(0)
            _, pred = outputs.max(1)
            total += targets.size(0)
            correct += pred.eq(targets).sum().item()
    return total_loss / total, 100.0 * correct / total

def get_predictions(model, testloader, device):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, pred = outputs.max(1)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    return np.array(all_preds), np.array(all_targets)

# ============================================================
# Diagnostic (identical to beta-scheduling-v2)
# ============================================================
def gradient_attribution_per_layer(model, testloader, device, error_indices, max_samples=200):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    layer_grads = defaultdict(list)
    subset = torch.utils.data.Subset(testloader.dataset, error_indices[:max_samples])
    err_loader = torch.utils.data.DataLoader(subset, batch_size=32, shuffle=False)
    for inputs, targets in err_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        model.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        for name, param in model.named_parameters():
            if param.grad is not None:
                layer_grads[name].append(param.grad.norm().item())
    return {name: sum(v)/len(v) for name, v in layer_grads.items()}

def rank_layer_groups(error_grads):
    """Group param grad norms into the 7 layer groups (paper's precedence order)."""
    sums = defaultdict(float)
    counts = defaultdict(int)
    for name, grad in error_grads.items():
        for group in ['layer4', 'layer3', 'layer2', 'layer1', 'conv1', 'fc', 'bn1']:
            if group in name:
                sums[group] += grad
                counts[group] += 1
                break
    avgs = {g: sums[g] / max(counts[g], 1) for g in sums}
    return sorted(avgs.items(), key=lambda x: x[1], reverse=True)

# ============================================================
# Surgical correction (identical protocol, substring unfreeze)
# ============================================================
def surgical_retrain(model, trainloader, testloader, problem_layers, config, device,
                     epochs=SURGERY_EPOCHS, label="surgery"):
    print(f"\n  SURGERY ({label}): layers={problem_layers}, {epochs} epochs")
    for param in model.parameters():
        param.requires_grad = False
    unfrozen = 0
    for name, param in model.named_parameters():
        if any(pl in name for pl in problem_layers):
            param.requires_grad = True
            unfrozen += 1
    print(f"  Unfrozen {unfrozen} parameter tensors")

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.SGD(trainable, lr=config['lr_max'] * 0.1,
                          momentum=0.9, weight_decay=config['weight_decay'])
    criterion = nn.CrossEntropyLoss()
    lr_max, lr_min = config['lr_max'] * 0.1, config['lr_min']

    for epoch in range(epochs):
        lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * epoch / epochs))
        mu = max(0.5, min(0.99, 1.0 - 2.0 * math.sqrt(lr)))
        for pg in optimizer.param_groups:
            pg['lr'] = lr; pg['momentum'] = mu
        model.train()
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 10 == 0 or epoch == 0:
            acc = evaluate(model, testloader, criterion, device)[1]
            print(f"    ep {epoch+1:2d}/{epochs}  lr={lr:.5f}  mu={mu:.4f}  acc={acc:.2f}%")

    for param in model.parameters():
        param.requires_grad = True
    return unfrozen

# ============================================================
# MAIN
# ============================================================
t_start = time.time()
torch.manual_seed(CONFIG['seed'])
torch.cuda.manual_seed_all(CONFIG['seed'])

trainloader, testloader = get_cifar10_loaders()

base_model = make_resnet18_cifar().to(DEVICE)
if CKPT:
    base_model.load_state_dict(torch.load(CKPT, map_location=DEVICE))
    print(f"Loaded paper baseline checkpoint: {CKPT}")
else:
    # Fallback: retrain the paper baseline from scratch (exact protocol:
    # 200 ep, cosine 0.1->1e-4, mu=0.9, seed 42). ~85 min on P100.
    print("WARNING: checkpoint not found in /kaggle/input — retraining baseline")
    optimizer = optim.SGD(base_model.parameters(), lr=CONFIG['lr_max'],
                          momentum=0.9, weight_decay=CONFIG['weight_decay'])
    crit = nn.CrossEntropyLoss()
    for epoch in range(200):
        lr = CONFIG['lr_min'] + 0.5 * (CONFIG['lr_max'] - CONFIG['lr_min']) * \
             (1 + math.cos(math.pi * epoch / 200))
        for pg in optimizer.param_groups:
            pg['lr'] = lr; pg['momentum'] = 0.9
        base_model.train()
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            loss = crit(base_model(inputs), targets)
            loss.backward()
            optimizer.step()
        if (epoch + 1) % 20 == 0:
            acc = evaluate(base_model, testloader, crit, DEVICE)[1]
            print(f"  baseline ep {epoch+1}/200 acc={acc:.2f}%")
    torch.save(base_model.state_dict(), RESULTS_DIR / 'model_baseline_retrained.pt')

criterion = nn.CrossEntropyLoss()
preds_before, targets = get_predictions(base_model, testloader, DEVICE)
errors_before = set(np.where(preds_before != targets)[0])
acc_before = (preds_before == targets).mean() * 100
print(f"Baseline: acc={acc_before:.2f}%, errors={len(errors_before)}")

# --- diagnostic pick (replicates paper) ---
error_grads = gradient_attribution_per_layer(
    base_model, testloader, DEVICE, sorted(errors_before))
ranking = rank_layer_groups(error_grads)
print("\nLayer ranking (grad norm on errors):")
for g, v in ranking:
    print(f"  {g:<8s} {v:.4f}")
diag_pick = tuple(g for g, _ in ranking[:3])
anti_pick = tuple(g for g, _ in ranking[-3:])
print(f"\nDiagnostic pick: {diag_pick}")
print(f"Anti pick (bottom-3): {anti_pick}")

# --- random picks ---
rng = np.random.default_rng(2026)
all_combos = [c for c in itertools.combinations(GROUPS, 3)
              if set(c) != set(diag_pick) and set(c) != set(anti_pick)]
rand_idx = rng.choice(len(all_combos), size=5, replace=False)
rand_picks = [all_combos[i] for i in rand_idx]
print(f"Random picks: {rand_picks}")

arms = [('diag', diag_pick), ('anti', anti_pick)] + [
    (f'rand{i+1}', p) for i, p in enumerate(rand_picks)]

# --- run all arms ---
results = {'acc_before': float(acc_before),
           'errors_before': len(errors_before),
           'ranking': [[g, float(v)] for g, v in ranking],
           'arms': {}}

for label, pick in arms:
    t0 = time.time()
    model = copy.deepcopy(base_model)
    unfrozen = surgical_retrain(model, trainloader, testloader, list(pick),
                                CONFIG, DEVICE, label=label)
    preds_after, _ = get_predictions(model, testloader, DEVICE)
    errors_after = set(np.where(preds_after != targets)[0])
    fixed = len(errors_before - errors_after)
    new = len(errors_after - errors_before)
    acc_after = (preds_after == targets).mean() * 100
    results['arms'][label] = {
        'layers': list(pick), 'unfrozen_tensors': int(unfrozen),
        'acc_after': float(acc_after), 'errors_after': len(errors_after),
        'fixed': int(fixed), 'new': int(new), 'net': int(fixed - new),
        'runtime_s': round(time.time() - t0, 1)}
    print(f"  => {label}: fixed={fixed} new={new} NET={fixed-new:+d} "
          f"acc {acc_before:.2f}->{acc_after:.2f}% [{(time.time()-t0)/60:.1f} min]")
    with open(RESULTS_DIR / 'bs02_results.json', 'w') as f:
        json.dump(results, f, indent=1)

# --- verdict ---
print("\n" + "=" * 64)
print("  BS-02 SUMMARY")
print("=" * 64)
print(f"{'arm':<8s} {'layers':<28s} {'fixed':>5s} {'new':>5s} {'net':>5s}")
for label, r in results['arms'].items():
    print(f"{label:<8s} {','.join(r['layers']):<28s} "
          f"{r['fixed']:>5d} {r['new']:>5d} {r['net']:>+5d}")

rand_nets = [r['net'] for l, r in results['arms'].items() if l.startswith('rand')]
diag_net = results['arms']['diag']['net']
anti_net = results['arms']['anti']['net']
beats = sum(1 for n in rand_nets if diag_net > n)
results['verdict'] = {
    'diag_net': diag_net, 'anti_net': anti_net, 'random_nets': rand_nets,
    'random_mean': float(np.mean(rand_nets)), 'random_max': int(max(rand_nets)),
    'diag_beats_k_of_5_random': int(beats)}
print(f"\ndiag net={diag_net:+d} | anti net={anti_net:+d} | "
      f"random mean={np.mean(rand_nets):+.1f} max={max(rand_nets):+d}")
print(f"Diagnostic beats {beats}/5 random picks.")
if diag_net > max(rand_nets) and diag_net > anti_net:
    print("VERDICT: diagnostic > ALL controls — pipeline claim SUPPORTED")
elif diag_net <= np.mean(rand_nets):
    print("VERDICT: diagnostic <= random mean — pipeline claim REFUTED")
else:
    print("VERDICT: mixed — diagnostic above random mean but not above max")

with open(RESULTS_DIR / 'bs02_results.json', 'w') as f:
    json.dump(results, f, indent=1)
print(f"\nTotal runtime: {(time.time()-t_start)/3600:.2f} h")
