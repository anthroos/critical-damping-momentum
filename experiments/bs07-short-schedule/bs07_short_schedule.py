# -*- coding: utf-8 -*-
"""
BS-07: Short-Schedule Baseline Control (V3 campaign, CRITICAL)
===============================================================
Objection to the v3 headline ("physics mu=1-2*sqrt(alpha) reaches 90% 2.35x
faster than baseline"): the baseline's 200-ep cosine schedule is tuned for
final accuracy — a SHORTER schedule would reach 90% quickly too.

Design: baseline (mu=0.9) with the cosine schedule compressed to
T in {60, 100} epochs, seeds {42, 123, 456}. 6 runs total.
Compare epochs-to-90% against physics under the 200-ep schedule
(BS-01: 46.6 +/- 6.7) and record the best-acc cost of short schedules.

Decision rule (v3 wording):
  - short baseline ep->90 clearly > physics 46.6 AND/OR best acc clearly
    below ~95%  -> headline "2.35x" stands (speed is not schedule-length artifact)
  - short baseline matches physics on ep->90 at comparable best acc
    -> downgrade headline to "faster under a fixed long schedule"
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
from pathlib import Path
import functools
print = functools.partial(print, flush=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
RESULTS_DIR = Path('/kaggle/working/bs07_results')
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

CONFIG = {'lr_max': 0.1, 'lr_min': 1e-4, 'weight_decay': 5e-4}
SCHEDULES = [60, 100]
SEEDS = [42, 123, 456]
THRESHOLDS = [80, 85, 90, 92, 95]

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

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = criterion(model(inputs), targets)
        loss.backward()
        optimizer.step()

def evaluate_acc(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            _, pred = model(inputs).max(1)
            total += targets.size(0)
            correct += pred.eq(targets).sum().item()
    return 100.0 * correct / total

def milestones_from_curve(curve):
    return {str(t): next((i + 1 for i, a in enumerate(curve) if a >= t), None)
            for t in THRESHOLDS}

trainloader, testloader = get_cifar10_loaders()
criterion = nn.CrossEntropyLoss()
results = {'config': CONFIG, 'schedules': SCHEDULES, 'seeds': SEEDS, 'runs': []}
t_start = time.time()

for T in SCHEDULES:
    for seed in SEEDS:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = make_resnet18_cifar().to(DEVICE)
        optimizer = optim.SGD(model.parameters(), lr=CONFIG['lr_max'],
                              momentum=0.9, weight_decay=CONFIG['weight_decay'])
        curve = []
        t0 = time.time()
        for epoch in range(T):
            lr = CONFIG['lr_min'] + 0.5 * (CONFIG['lr_max'] - CONFIG['lr_min']) * \
                 (1 + math.cos(math.pi * epoch / T))
            for pg in optimizer.param_groups:
                pg['lr'] = lr; pg['momentum'] = 0.9
            train_one_epoch(model, trainloader, optimizer, criterion, DEVICE)
            acc = evaluate_acc(model, testloader, DEVICE)
            curve.append(acc)
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"  T={T} seed={seed} ep {epoch+1:3d}/{T} lr={lr:.5f} acc={acc:.2f}%")
        run = {'schedule_T': T, 'seed': seed,
               'best_acc': max(curve), 'final_acc': curve[-1],
               'milestones': milestones_from_curve(curve),
               'test_acc': curve, 'runtime_s': round(time.time() - t0, 1)}
        results['runs'].append(run)
        print(f"=> T={T} seed={seed}: best={run['best_acc']:.2f}% "
              f"ep->90={run['milestones']['90']} [{run['runtime_s']/60:.0f} min, "
              f"total {(time.time()-t_start)/3600:.2f}h]")
        with open(RESULTS_DIR / 'bs07_results.json', 'w') as f:
            json.dump(results, f, indent=1)

# Summary vs BS-01 physics reference
print("\n" + "=" * 60)
print("  BS-07 SUMMARY (physics@200ep reference: ep->90 = 46.6 +/- 6.7, best ~95.0%)")
print("=" * 60)
for T in SCHEDULES:
    rs = [r for r in results['runs'] if r['schedule_T'] == T]
    e90 = [r['milestones']['90'] for r in rs]
    best = [r['best_acc'] for r in rs]
    e90s = [e if e is not None else -1 for e in e90]
    print(f"T={T:3d}: ep->90 = {e90} | best_acc = {[f'{b:.2f}' for b in best]}")
results['reference'] = {'physics_200ep_ep90_mean': 46.6, 'physics_200ep_ep90_std': 6.7}
with open(RESULTS_DIR / 'bs07_results.json', 'w') as f:
    json.dump(results, f, indent=1)
print(f"\nDONE in {(time.time()-t_start)/3600:.2f}h")
