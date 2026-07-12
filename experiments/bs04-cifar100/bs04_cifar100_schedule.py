# -*- coding: utf-8 -*-
"""
BS-04': CIFAR-100 Schedule Generalization (V3 campaign, re-scoped from pipeline)
================================================================================
Does the critical-damping speedup hold on a harder dataset? ResNet-18/CIFAR-100
(paper-exact CIFAR adaptation: 3x3 conv1, no maxpool), 200 ep, cosine LR
0.1 -> 1e-4 — identical protocol to BS-01/BS-03'.

Phase 1 (this kernel): {baseline mu=0.9, physics mu=1-2*sqrt(alpha)} for one
seed per kernel (SEED overridden per push).

Metrics: best acc, epochs to {40..70} (CIFAR-100 top-1 ceiling ~75-78%),
full test-acc curve. Results saved incrementally.
"""

SEED = 42  # <-- overridden per kernel push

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
import json
import math
import time
from pathlib import Path
import functools
print = functools.partial(print, flush=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
RESULTS_DIR = Path('/kaggle/working/bs04_results')
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

CONFIG = {'lr_max': 0.1, 'lr_min': 1e-4, 'weight_decay': 5e-4, 'epochs': 200}
THRESHOLDS = [40, 50, 55, 60, 65, 70, 72]

CIFAR100_MEAN = (0.5071, 0.4865, 0.4409)
CIFAR100_STD = (0.2673, 0.2564, 0.2762)

def get_cifar100_loaders(batch_size=128, num_workers=2):
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])
    trainset = torchvision.datasets.CIFAR100(root='/kaggle/working/data', train=True, download=True, transform=transform_train)
    testset = torchvision.datasets.CIFAR100(root='/kaggle/working/data', train=False, download=True, transform=transform_test)
    return (
        torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True),
        torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True),
    )

def resnet18_cifar(num_classes=100):
    """Paper-exact CIFAR adaptation (same as BS-01): 3x3 conv1, no maxpool."""
    try:
        model = torchvision.models.resnet18(weights=None, num_classes=num_classes)
    except TypeError:
        model = torchvision.models.resnet18(pretrained=False, num_classes=num_classes)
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

METHODS = {
    'baseline': lambda lr: 0.9,
    'physics':  lambda lr: max(0.5, min(0.99, 1.0 - 2.0 * math.sqrt(lr))),
}

trainloader, testloader = get_cifar100_loaders()
criterion = nn.CrossEntropyLoss()
results = {'arch': 'resnet18_cifar100', 'seed': SEED, 'config': CONFIG, 'runs': []}
t_start = time.time()

for method, mu_fn in METHODS.items():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model = resnet18_cifar().to(DEVICE)
    optimizer = optim.SGD(model.parameters(), lr=CONFIG['lr_max'],
                          momentum=0.9, weight_decay=CONFIG['weight_decay'])
    curve = []
    t0 = time.time()
    for epoch in range(CONFIG['epochs']):
        lr = CONFIG['lr_min'] + 0.5 * (CONFIG['lr_max'] - CONFIG['lr_min']) * \
             (1 + math.cos(math.pi * epoch / CONFIG['epochs']))
        mu = mu_fn(lr)
        for pg in optimizer.param_groups:
            pg['lr'] = lr; pg['momentum'] = mu
        train_one_epoch(model, trainloader, optimizer, criterion, DEVICE)
        acc = evaluate_acc(model, testloader, DEVICE)
        curve.append(acc)
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"  {method} seed={SEED} ep {epoch+1:3d}/200 lr={lr:.5f} mu={mu:.4f} acc={acc:.2f}%")
    run = {'method': method, 'seed': SEED, 'best_acc': max(curve),
           'final_acc': curve[-1], 'milestones': milestones_from_curve(curve),
           'test_acc': curve, 'runtime_s': round(time.time() - t0, 1)}
    results['runs'].append(run)
    print(f"=> {method} seed={SEED}: best={run['best_acc']:.2f}% "
          f"ep->70={run['milestones']['70']} [{run['runtime_s']/60:.0f} min, "
          f"total {(time.time()-t_start)/3600:.2f}h]")
    with open(RESULTS_DIR / f'bs04_seed{SEED}.json', 'w') as f:
        json.dump(results, f, indent=1)

print(f"\nDONE seed {SEED} in {(time.time()-t_start)/3600:.2f}h")
