# -*- coding: utf-8 -*-
"""
β-Scheduling: Physics-Derived Momentum for Deep Learning
Critical Damping Condition: μ(t) = 1 - 2√α(t)

KAGGLE VERSION — same as Colab lite but with Kaggle-compatible output.
- Model: ResNet-18 (11M params)
- Dataset: CIFAR-10 only
- Epochs: 200
- Seeds: 1 (seed=42)
- Three conditions: Baseline (μ=0.9), 1cycle (Smith), Physics (μ=1-2√α)

Estimated time: ~3.5 hours on T4 GPU

Kaggle Settings: Accelerator → GPU T4 x2 (use 1)
"""

# Check GPU
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using: {DEVICE}")

import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Kaggle output directory (persists and is downloadable)
RESULTS_DIR = Path('/kaggle/working/beta_results_gpu')
RESULTS_DIR.mkdir(exist_ok=True)

# ============================================================
# Data loaders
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

# ============================================================
# Schedulers (same three conditions)
# ============================================================

class CosineConstantMomentum:
    """Condition 1: Cosine LR + constant μ=0.9"""
    def __init__(self, optimizer, lr_max, lr_min, total_epochs):
        self.optimizer = optimizer
        self.lr_max, self.lr_min, self.total_epochs = lr_max, lr_min, total_epochs
        self.name = 'baseline'
        self.label = 'Cosine LR + μ=0.9'
    def step(self, epoch):
        lr = self.lr_min + 0.5 * (self.lr_max - self.lr_min) * (1 + math.cos(math.pi * epoch / self.total_epochs))
        for pg in self.optimizer.param_groups:
            pg['lr'] = lr; pg['momentum'] = 0.9
        return lr, 0.9

class OneCycleScheduler:
    """Condition 2: 1cycle (Leslie Smith)"""
    def __init__(self, optimizer, lr_max, lr_min, total_epochs):
        self.optimizer = optimizer
        self.lr_max, self.lr_min, self.total_epochs = lr_max, lr_min, total_epochs
        self.pct_start = 0.3
        self.mu_max, self.mu_min = 0.95, 0.85
        self.name = 'onecycle'
        self.label = '1cycle (Smith)'
    def step(self, epoch):
        pct = epoch / self.total_epochs
        if pct < self.pct_start:
            t = pct / self.pct_start
            lr = self.lr_min + t * (self.lr_max - self.lr_min)
            mu = self.mu_max - t * (self.mu_max - self.mu_min)
        else:
            t = (pct - self.pct_start) / (1.0 - self.pct_start)
            lr = self.lr_min + 0.5 * (self.lr_max - self.lr_min) * (1 + math.cos(math.pi * t))
            mu = self.mu_min + t * (self.mu_max - self.mu_min)
        for pg in self.optimizer.param_groups:
            pg['lr'] = lr; pg['momentum'] = mu
        return lr, mu

class PhysicsMomentum:
    """Condition 3: Physics-derived μ(t) = 1 - 2√α(t)"""
    def __init__(self, optimizer, lr_max, lr_min, total_epochs):
        self.optimizer = optimizer
        self.lr_max, self.lr_min, self.total_epochs = lr_max, lr_min, total_epochs
        self.name = 'physics'
        self.label = 'Physics: μ = 1−2√α'
    def step(self, epoch):
        lr = self.lr_min + 0.5 * (self.lr_max - self.lr_min) * (1 + math.cos(math.pi * epoch / self.total_epochs))
        mu = max(0.5, min(0.99, 1.0 - 2.0 * math.sqrt(lr)))
        for pg in self.optimizer.param_groups:
            pg['lr'] = lr; pg['momentum'] = mu
        return lr, mu

# ============================================================
# Training loop
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * inputs.size(0)
        _, pred = outputs.max(1)
        total += targets.size(0)
        correct += pred.eq(targets).sum().item()
    return total_loss / total, 100.0 * correct / total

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


def run_single(scheduler_cls, model_fn, trainloader, testloader, config, device):
    """Train one model with one scheduler."""
    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed_all(config['seed'])

    model = model_fn().to(device)
    optimizer = optim.SGD(model.parameters(), lr=config['lr_max'],
                          momentum=0.9, weight_decay=config['weight_decay'])
    criterion = nn.CrossEntropyLoss()
    scheduler = scheduler_cls(optimizer, config['lr_max'], config['lr_min'], config['epochs'])

    history = {
        'name': scheduler.name, 'label': scheduler.label,
        'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': [],
        'lr': [], 'momentum': [], 'epoch_time': [],
    }
    best_acc = 0.0

    print(f"\n{'='*60}")
    print(f"  {scheduler.label} | seed={config['seed']}")
    print(f"  Device: {device}, Epochs: {config['epochs']}")
    print(f"{'='*60}")

    for epoch in range(config['epochs']):
        t0 = time.time()
        lr, mu = scheduler.step(epoch)
        train_loss, train_acc = train_one_epoch(model, trainloader, optimizer, criterion, device)
        test_loss, test_acc = evaluate(model, testloader, criterion, device)
        dt = time.time() - t0
        best_acc = max(best_acc, test_acc)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        history['lr'].append(lr)
        history['momentum'].append(mu)
        history['epoch_time'].append(dt)

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{config['epochs']}  "
                  f"lr={lr:.5f}  μ={mu:.4f}  "
                  f"train_loss={train_loss:.4f}  test_acc={test_acc:.2f}%  "
                  f"best={best_acc:.2f}%  [{dt:.1f}s]")

    history['best_acc'] = best_acc
    history['total_time'] = sum(history['epoch_time'])
    history['seed'] = config['seed']
    print(f"  DONE: best_acc={best_acc:.2f}%  time={history['total_time']:.0f}s")
    return history

# ============================================================
# Model factory: ResNet-18 adapted for CIFAR (32x32)
# ============================================================

def make_resnet18_cifar(num_classes=10):
    """ResNet-18 modified for CIFAR: smaller initial conv, no maxpool."""
    model = models.resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model

# ============================================================
# Run experiment: 3 conditions × 1 seed × CIFAR-10 only
# ============================================================

config = {
    'epochs': 200, 'batch_size': 128, 'lr_max': 0.1, 'lr_min': 1e-4,
    'weight_decay': 5e-4, 'num_workers': 2, 'seed': 42,
}

SCHEDULERS = [CosineConstantMomentum, OneCycleScheduler, PhysicsMomentum]

print("Downloading CIFAR-10...")
trainloader, testloader = get_cifar10_loaders(config['batch_size'], config['num_workers'])

results = []
for sched_cls in SCHEDULERS:
    history = run_single(
        sched_cls, make_resnet18_cifar,
        trainloader, testloader, config, DEVICE
    )
    results.append(history)

    # Save after each condition (crash protection)
    (RESULTS_DIR / 'results.json').write_text(json.dumps(results, indent=2))
    print(f"  Saved to {RESULTS_DIR / 'results.json'}")

print("\nALL DONE!")
print(f"{'='*60}")
print(f"  {'Method':<25s}  {'Best Acc':>8s}  {'Time':>8s}")
print(f"  {'-'*25}  {'-'*8}  {'-'*8}")
for r in results:
    print(f"  {r['label']:<25s}  {r['best_acc']:>7.2f}%  {r['total_time']:>7.0f}s")
print(f"{'='*60}")

# ============================================================
# Results table + key metrics
# ============================================================

thresholds = [80, 85, 90, 92, 93, 94, 95]
print(f"\n{'='*70}")
print(f"  CONVERGENCE SPEED")
print(f"{'='*70}")
print(f"  {'Method':<25s}", end="")
for t in thresholds:
    print(f"  {t}%", end="")
print()
for r in results:
    print(f"  {r['label']:<25s}", end="")
    for t in thresholds:
        ep = next((e+1 for e, a in enumerate(r['test_acc']) if a >= t), '-')
        print(f"  {str(ep):>4s}", end="")
    print()

print(f"\n  EARLY CONVERGENCE:")
for r in results:
    print(f"  {r['label']:<25s}  epoch1={r['test_acc'][0]:.2f}%  epoch10={r['test_acc'][9]:.2f}%  epoch50={r['test_acc'][49]:.2f}%")

# ============================================================
# Plots
# ============================================================

colors = {'baseline': '#2196F3', 'onecycle': '#FF9800', 'physics': '#4CAF50'}
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for r in results:
    c = colors.get(r['name'], '#666')
    epochs = range(1, len(r['test_acc']) + 1)
    axes[0,0].plot(epochs, r['test_acc'], label=f"{r['label']} (best={r['best_acc']:.2f}%)", color=c, linewidth=1.5)
    axes[0,1].plot(epochs, r['train_loss'], label=r['label'], color=c, linewidth=1.5)
    axes[1,0].plot(epochs, r['lr'], label=r['label'], color=c, linewidth=1.5)
    axes[1,1].plot(epochs, r['momentum'], label=r['label'], color=c, linewidth=1.5)

axes[0,0].set_title('Test Accuracy (%)'); axes[0,0].legend(); axes[0,0].grid(True, alpha=0.3)
axes[0,1].set_title('Train Loss'); axes[0,1].legend(); axes[0,1].grid(True, alpha=0.3)
axes[1,0].set_title('Learning Rate α(t)'); axes[1,0].legend(); axes[1,0].grid(True, alpha=0.3)
axes[1,1].set_title('Momentum μ(t)'); axes[1,1].legend(); axes[1,1].grid(True, alpha=0.3)

for ax in axes.flat:
    ax.set_xlabel('Epoch')

plt.suptitle('β-Scheduling: ResNet-18 on CIFAR-10 (200 epochs)\nμ(t) = 1 − 2√α(t) from damped oscillator critical damping',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(str(RESULTS_DIR / 'cifar10_comparison.png'), dpi=150)
plt.show()
print(f"Saved: {RESULTS_DIR / 'cifar10_comparison.png'}")

# ============================================================
# Download results (Kaggle)
# ============================================================
import shutil
shutil.make_archive('/kaggle/working/beta_results_gpu', 'zip', str(RESULTS_DIR))
print(f"\nResults saved to /kaggle/working/beta_results_gpu.zip")
print("Go to: Output tab (right panel) → Download beta_results_gpu.zip")
