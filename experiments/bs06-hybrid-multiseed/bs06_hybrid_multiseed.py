# -*- coding: utf-8 -*-
"""
BS-06: Hybrid-90 Multi-Seed (V3 campaign)
==========================================
The v3 headline recipe — physics mu=1-2*sqrt(alpha) until test acc >= 90%,
then constant mu=0.9 — currently rests on n=2 seeds (123: 95.50%, 456: 95.43%,
from BS-01 Gen A). This adds seeds {42, 789, 1337} -> n=5.

Protocol identical to BS-01 Gen A Hybrid-90: ResNet-18/CIFAR-10, 200 ep,
cosine LR 0.1 -> 1e-4, switch to mu=0.9 permanently once test acc >= 90.
Metrics: best acc, ep->{80,85,90,92,95}, switch epoch.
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
RESULTS_DIR = Path('/kaggle/working/bs06_results')
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

CONFIG = {'lr_max': 0.1, 'lr_min': 1e-4, 'weight_decay': 5e-4, 'epochs': 200}
SEEDS = [42, 789, 1337]
THRESHOLDS = [80, 85, 90, 92, 95]
SWITCH_AT = 90.0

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
results = {'config': CONFIG, 'seeds': SEEDS, 'switch_at': SWITCH_AT, 'runs': []}
t_start = time.time()

for seed in SEEDS:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = make_resnet18_cifar().to(DEVICE)
    optimizer = optim.SGD(model.parameters(), lr=CONFIG['lr_max'],
                          momentum=0.9, weight_decay=CONFIG['weight_decay'])
    curve, mus = [], []
    switched, switch_epoch = False, None
    t0 = time.time()
    for epoch in range(CONFIG['epochs']):
        lr = CONFIG['lr_min'] + 0.5 * (CONFIG['lr_max'] - CONFIG['lr_min']) * \
             (1 + math.cos(math.pi * epoch / CONFIG['epochs']))
        if switched:
            mu = 0.9
        else:
            mu = max(0.5, min(0.99, 1.0 - 2.0 * math.sqrt(lr)))
        for pg in optimizer.param_groups:
            pg['lr'] = lr; pg['momentum'] = mu
        train_one_epoch(model, trainloader, optimizer, criterion, DEVICE)
        acc = evaluate_acc(model, testloader, DEVICE)
        curve.append(acc); mus.append(mu)
        if not switched and acc >= SWITCH_AT:
            switched, switch_epoch = True, epoch + 1
            print(f"  seed={seed}: SWITCH to mu=0.9 at epoch {switch_epoch} (acc={acc:.2f}%)")
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"  seed={seed} ep {epoch+1:3d}/200 lr={lr:.5f} mu={mu:.4f} acc={acc:.2f}%")
    run = {'seed': seed, 'best_acc': max(curve), 'final_acc': curve[-1],
           'switch_epoch': switch_epoch, 'milestones': milestones_from_curve(curve),
           'test_acc': curve, 'momentum': mus, 'runtime_s': round(time.time() - t0, 1)}
    results['runs'].append(run)
    print(f"=> seed={seed}: best={run['best_acc']:.2f}% switch=ep{switch_epoch} "
          f"ep->90={run['milestones']['90']} ep->95={run['milestones']['95']} "
          f"[{run['runtime_s']/60:.0f} min]")
    with open(RESULTS_DIR / 'bs06_results.json', 'w') as f:
        json.dump(results, f, indent=1)

print("\n" + "=" * 60)
print("  BS-06 SUMMARY (adds to BS-01 GenA: seed123 95.50%/ep59, seed456 95.43%/ep47)")
print("=" * 60)
for r in results['runs']:
    print(f"seed {r['seed']:>5d}: best={r['best_acc']:.2f}% switch=ep{r['switch_epoch']} "
          f"ep->90={r['milestones']['90']} ep->95={r['milestones']['95']}")
print(f"\nDONE in {(time.time()-t_start)/3600:.2f}h")
