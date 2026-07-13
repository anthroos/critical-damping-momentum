# -*- coding: utf-8 -*-
"""
BS-09: Clamp Ablation — step-0.5->0.9 (seeds 42/123/456) + contemporaneous physics anchor (seed 42), one kernel (~3.4h).
Protocol byte-matched to BS-01 gen-B (cosine denominator EPOCHS-1, BS-01 normalization,
test batch 100). mu = 0.5 while 1-2*sqrt(alpha) <= 0.5 (physics clamp window), then 0.9.
Pre-registered: experiments/bs09-clamp-ablation/PLAN.md.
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
import json
import math
import time
from pathlib import Path
import functools
print = functools.partial(print, flush=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
RESULTS_DIR = Path('/kaggle/working/bs09_results')
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

EPOCHS = 200
BATCH_SIZE = 128
LR_MAX, LR_MIN = 0.1, 1e-4
WEIGHT_DECAY = 5e-4
MU_CLAMP_LO = 0.5
THRESHOLDS = [80, 85, 90, 92, 95]


def stage_cifar_from_input():
    import glob, shutil
    hits = glob.glob('/kaggle/input/**/cifar-10-python.tar.gz', recursive=True)
    if hits:
        os.makedirs('/kaggle/working/data', exist_ok=True)
        shutil.copy(hits[0], '/kaggle/working/data/cifar-10-python.tar.gz')
        print(f"Staged CIFAR from {hits[0]}")

stage_cifar_from_input()


def get_data():
    # BS-01 gen-B normalization stats (NOT the bs03 ones) — comparators are BS-01 arms
    norm = ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(*norm),
    ])
    test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*norm)])
    trainset = torchvision.datasets.CIFAR10(root='/kaggle/working/data', train=True, download=True, transform=train_tf)
    testset = torchvision.datasets.CIFAR10(root='/kaggle/working/data', train=False, download=True, transform=test_tf)
    return (torch.utils.data.DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2),
            torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=2))


def resnet18_cifar10():
    try:
        model = torchvision.models.resnet18(weights=None, num_classes=10)
    except TypeError:
        model = torchvision.models.resnet18(pretrained=False, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def cosine_lr(epoch0):  # 0-indexed, BS-01 convention: denominator EPOCHS-1
    return LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1 + math.cos(math.pi * epoch0 / (EPOCHS - 1)))


def step_mu(lr):
    """0.5 while the physics clamp would bind (1-2*sqrt(alpha) <= 0.5), then 0.9."""
    return 0.5 if (1.0 - 2.0 * math.sqrt(lr)) <= MU_CLAMP_LO else 0.9


def physics_mu(lr):
    """BS-01 physics schedule (contemporaneous anchor, drift gate in PLAN.md)."""
    return max(MU_CLAMP_LO, min(0.99, 1.0 - 2.0 * math.sqrt(lr)))


# (arm, mu_fn, seeds): 3 step runs + 1 physics anchor on seed 42
JOBS = [('step05to09', step_mu, (42, 123, 456)),
        ('physics_anchor', physics_mu, (42,))]


def milestones_from_curve(curve):
    return {str(t): next((i + 1 for i, a in enumerate(curve) if a >= t), None)
            for t in THRESHOLDS}


trainloader, testloader = get_data()
criterion = nn.CrossEntropyLoss()
t_start = time.time()

for ARM_NAME, MU_FN, ARM_SEEDS in JOBS:
  for SEED in ARM_SEEDS:
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    env = {'torch': torch.__version__, 'cuda': torch.version.cuda,
           'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}
    results = {'env': env, 'arch': 'resnet18_cifar10', 'seed': SEED,
               'experiment': 'bs09-step-ablation', 'runs': []}
    model = resnet18_cifar10().to(DEVICE)
    optimizer = optim.SGD(model.parameters(), lr=LR_MAX, momentum=0.5, weight_decay=WEIGHT_DECAY)
    curve, mus = [], []
    release_epoch = None
    t0 = time.time()
    for epoch in range(EPOCHS):
        lr = cosine_lr(epoch)
        mu = MU_FN(lr)
        if mu > MU_CLAMP_LO and release_epoch is None:
            release_epoch = epoch + 1  # 1-indexed first epoch trained at mu=0.9
        for pg in optimizer.param_groups:
            pg['lr'] = lr; pg['momentum'] = mu
        mus.append(round(mu, 5))
        model.train()
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for inputs, targets in testloader:
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                _, pred = model(inputs).max(1)
                total += targets.size(0)
                correct += pred.eq(targets).sum().item()
        acc = 100.0 * correct / total
        curve.append(acc)
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"  {ARM_NAME} seed={SEED} ep {epoch+1:3d}/200 lr={lr:.5f} mu={mu:.2f} acc={acc:.2f}%")
    run = {'method': ARM_NAME, 'seed': SEED,
           'release_epoch': release_epoch,  # 1-indexed first epoch at mu=0.9
           'mus': mus, 'best_acc': max(curve), 'final_acc': curve[-1],
           'milestones': milestones_from_curve(curve), 'test_acc': curve,
           'runtime_s': round(time.time() - t0, 1)}
    results['runs'].append(run)
    print(f"=> {ARM_NAME} seed={SEED}: best={run['best_acc']:.2f}% ep->90={run['milestones']['90']} "
          f"release={release_epoch} [{run['runtime_s']/60:.0f} min]")
    with open(RESULTS_DIR / f'bs09_{ARM_NAME}_seed{SEED}.json', 'w') as f:
        json.dump(results, f, indent=1)

print(f"\nDONE in {(time.time()-t_start)/3600:.2f}h")
