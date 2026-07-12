# -*- coding: utf-8 -*-
"""
# BS-08 VGG: Hybrid-90 arm x seeds 42/123/456 (one kernel, ~2.6h). Switch: physics mu until test acc >= 90.0, then mu=0.9 from the next epoch. Switch: physics->0.9 at test acc >= 90 (Hybrid-90).
BS-03': VGG-16 Schedule Generalization (V3 campaign, re-scoped from pipeline)
==============================================================================
Does the critical-damping speedup hold on an architecture WITHOUT skip
connections? VGG-16(BN)/CIFAR-10, 200 ep, cosine LR 0.1 -> 1e-4.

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
import json
import math
import time
from pathlib import Path
import functools
print = functools.partial(print, flush=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
RESULTS_DIR = Path('/kaggle/working/bs08_results')
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

CONFIG = {'lr_max': 0.1, 'lr_min': 1e-4, 'weight_decay': 5e-4, 'epochs': 200}
THRESHOLDS = [80, 85, 90, 92, 93]

def stage_cifar_from_input():
    """Copy cifar tar.gz from an attached kernel data source to skip the slow download."""
    import glob, shutil
    hits = glob.glob('/kaggle/input/**/cifar-10-python.tar.gz', recursive=True)
    if hits:
        os.makedirs('/kaggle/working/data', exist_ok=True)
        shutil.copy(hits[0], '/kaggle/working/data/cifar-10-python.tar.gz')
        print(f"Staged CIFAR from {hits[0]}")

stage_cifar_from_input()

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

def make_vgg16_cifar(num_classes=10):
    """VGG-16 with BN adapted to CIFAR-10: light head instead of the 4096-wide FC stack."""
    model = models.vgg16_bn(weights=None, num_classes=num_classes)
    model.avgpool = nn.AdaptiveAvgPool2d(1)
    model.classifier = nn.Linear(512, num_classes)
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

def physics_mu(lr):
    return max(0.5, min(0.99, 1.0 - 2.0 * math.sqrt(lr)))

# (arm_name, switch_threshold_pct): physics mu until test acc >= threshold, then 0.9
ARMS = [('hybrid90', 90.0)]
SEEDS = (42, 123, 456)

trainloader, testloader = get_cifar10_loaders()
criterion = nn.CrossEntropyLoss()
t_start = time.time()

for SEED in SEEDS:
    env = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}
    results = {'env': env, 'arch': 'vgg16_bn_cifar', 'seed': SEED, 'config': CONFIG, 'experiment': 'bs08', 'runs': []}
    for arm_name, thr in ARMS:
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        model = make_vgg16_cifar().to(DEVICE)
        optimizer = optim.SGD(model.parameters(), lr=CONFIG['lr_max'],
                              momentum=0.9, weight_decay=CONFIG['weight_decay'])
        curve = []
        mus = []
        switched = False
        switch_epoch = None
        t0 = time.time()
        for epoch in range(CONFIG['epochs']):
            lr = CONFIG['lr_min'] + 0.5 * (CONFIG['lr_max'] - CONFIG['lr_min']) * \
                 (1 + math.cos(math.pi * epoch / CONFIG['epochs']))
            mu = 0.9 if switched else physics_mu(lr)
            for pg in optimizer.param_groups:
                pg['lr'] = lr; pg['momentum'] = mu
            mus.append(round(mu, 5))
            train_one_epoch(model, trainloader, optimizer, criterion, DEVICE)
            acc = evaluate_acc(model, testloader, DEVICE)
            curve.append(acc)
            if (not switched) and acc >= thr:
                switched = True
                switch_epoch = epoch + 1  # 1-indexed: switch applies from the NEXT epoch
            if (epoch + 1) % 20 == 0 or epoch == 0:
                print(f"  {arm_name} seed={SEED} ep {epoch+1:3d}/200 lr={lr:.5f} mu={mu:.4f} acc={acc:.2f}% sw={switch_epoch}")
        run = {'method': arm_name, 'seed': SEED, 'switch_threshold': thr,
               'switch_epoch': switch_epoch,  # 1-indexed epoch that CROSSED thr; mu=0.9 applies from switch_epoch+1
               'mus': mus, 'best_acc': max(curve),
               'final_acc': curve[-1], 'milestones': milestones_from_curve(curve),
               'test_acc': curve, 'runtime_s': round(time.time() - t0, 1)}
        results['runs'].append(run)
        print(f"=> {arm_name} seed={SEED}: best={run['best_acc']:.2f}% switch_ep={switch_epoch} "
              f"[{run['runtime_s']/60:.0f} min, total {(time.time()-t_start)/3600:.2f}h]")
        with open(RESULTS_DIR / f'bs08vgg_seed{SEED}.json', 'w') as f:
            json.dump(results, f, indent=1)

print(f"\nDONE all in {(time.time()-t_start)/3600:.2f}h")
