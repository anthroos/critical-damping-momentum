# -*- coding: utf-8 -*-
"""
BS-02b: EXHAUSTIVE Random-Layer Baseline (all 35 combos of 3-of-7)
===================================================================
Follow-up to BS-02: with only 5 random picks, diag ranked 1st but
rank-p ~= 1/6. Here we run the surgery on ALL 35 possible 3-of-7 layer
combos (including the diagnostic pick itself -> free replicate) to get
the EXACT null distribution and exact p-value for the diagnostic rank.

Split across 2 kernels (session limit): PART = 0 -> combos[0:18],
PART = 1 -> combos[18:35]. Protocol identical to BS-02 / the paper:
30 ep, lr = 0.1*lr_max cosine, physics mu, substring unfreeze.
"""

PART = 0  # <-- overridden per kernel push (0 or 1)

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
import functools
print = functools.partial(print, flush=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
RESULTS_DIR = Path('/kaggle/working/bs02b_results')
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

def find_checkpoint():
    import glob
    hits = glob.glob('/kaggle/input/**/model_baseline.pt', recursive=True)
    print("checkpoint search:", hits)
    return hits[0] if hits else None

CKPT = find_checkpoint()
if not CKPT:
    raise SystemExit("FATAL: model_baseline.pt not found in /kaggle/input — "
                     "attach kernel data source beta-scheduling-v2")

CONFIG = {'lr_max': 0.1, 'lr_min': 1e-4, 'weight_decay': 5e-4, 'seed': 42}
GROUPS = ['conv1', 'bn1', 'layer1', 'layer2', 'layer3', 'layer4', 'fc']
SURGERY_EPOCHS = 30

ALL_COMBOS = list(itertools.combinations(GROUPS, 3))  # 35, deterministic order
MY_COMBOS = ALL_COMBOS[:18] if PART == 0 else ALL_COMBOS[18:]
print(f"PART {PART}: {len(MY_COMBOS)} combos")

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

def surgical_retrain(model, trainloader, testloader, problem_layers, config, device,
                     epochs=SURGERY_EPOCHS, label="surgery"):
    print(f"\n  SURGERY ({label}): layers={problem_layers}")
    for param in model.parameters():
        param.requires_grad = False
    unfrozen = 0
    for name, param in model.named_parameters():
        if any(pl in name for pl in problem_layers):
            param.requires_grad = True
            unfrozen += 1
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
base_model.load_state_dict(torch.load(CKPT, map_location=DEVICE))
print(f"Loaded checkpoint: {CKPT}")

criterion = nn.CrossEntropyLoss()
preds_before, targets = get_predictions(base_model, testloader, DEVICE)
errors_before = set(np.where(preds_before != targets)[0])
acc_before = (preds_before == targets).mean() * 100
print(f"Baseline: acc={acc_before:.2f}%, errors={len(errors_before)}")

results = {'part': PART, 'acc_before': float(acc_before),
           'errors_before': len(errors_before), 'arms': {}}

for i, pick in enumerate(MY_COMBOS):
    label = "+".join(pick)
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
        'acc_after': float(acc_after), 'fixed': int(fixed), 'new': int(new),
        'net': int(fixed - new), 'runtime_s': round(time.time() - t0, 1)}
    elapsed = (time.time() - t_start) / 3600
    print(f"  [{i+1}/{len(MY_COMBOS)}] {label}: fixed={fixed} new={new} "
          f"NET={fixed-new:+d} acc={acc_after:.2f}% | elapsed {elapsed:.2f}h")
    with open(RESULTS_DIR / f'bs02b_part{PART}.json', 'w') as f:
        json.dump(results, f, indent=1)

print(f"\nPART {PART} DONE in {(time.time()-t_start)/3600:.2f}h")
