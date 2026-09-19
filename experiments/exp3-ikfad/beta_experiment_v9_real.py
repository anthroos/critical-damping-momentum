# -*- coding: utf-8 -*-
"""
β-Scheduling Phase 3: Per-Parameter Diagnostics Comparison
===========================================================
Compare TWO diagnostic approaches on the same CIFAR-10 / ResNet-18:

A) OUR METHOD (global): μ = 1−2√α → gradient attribution → layer-group surgery
B) YANG et al. (per-param): iKFAD friction ξᵢ → parameter-level attribution → parameter-level surgery

Train 4 models: baseline, physics, iKFAD, CD (cubic damping)
Then: diagnose → correct → compare which approach fixes more errors with fewer side effects.

Estimated time: ~7-8 hours on P100 GPU
"""

# ============================================================
# GPU compatibility fix
# ============================================================
import subprocess, sys, os

def fix_pytorch_if_needed():
    import torch
    if not torch.cuda.is_available():
        return
    cap = torch.cuda.get_device_capability(0)
    print(f"GPU: {torch.cuda.get_device_name(0)} (sm_{cap[0]}{cap[1]})", flush=True)
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB", flush=True)
    if cap < (7, 0) and 'PYTORCH_FIXED' not in os.environ:
        print(f"Installing compatible PyTorch 2.4.1 for sm_{cap[0]}{cap[1]}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
            "torch==2.4.1+cu121", "torchvision==0.19.1+cu121",
            "--index-url", "https://download.pytorch.org/whl/cu121"])
        os.environ['PYTORCH_FIXED'] = '1'
        print("Restarting with new PyTorch...", flush=True)
        os.execv(sys.executable, [sys.executable] + sys.argv)

fix_pytorch_if_needed()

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
import json
import math
import time
from pathlib import Path
from collections import defaultdict
import copy
import functools
print = functools.partial(print, flush=True)

print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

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
        testset,
    )

CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

# ============================================================
# Schedulers (from v5)
# ============================================================
class CosineConstantMomentum:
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

class PhysicsMomentum:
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
# Yang et al. (2602.00334) — iKFAD optimizer
# ============================================================
class iKFAD(optim.Optimizer):
    """
    Individual Kinetic Friction Adaptive Descent (Yang et al., 2026).
    Per-parameter adaptive friction: ξᵢ tracks kinetic energy of each parameter.
    High ξᵢ = parameter oscillated a lot = underdamped.

    Discrete form from the paper:
      ξ_{t+1} = (1 - α_decay * δt) * ξ_t + (δt / ρ) * v_t²
      v_{t+1} = μ * v_t - lr * ∇L - lr * ξ_t * v_t
      θ_{t+1} = θ_t + v_t+1
    """
    def __init__(self, params, lr=0.1, momentum=0.9, weight_decay=5e-4,
                 rho=1.0, alpha_decay=0.1):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                       rho=rho, alpha_decay=alpha_decay)
        super().__init__(params, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            mu = group['momentum']
            wd = group['weight_decay']
            rho = group['rho']
            alpha_decay = group['alpha_decay']

            for p in group['params']:
                if p.grad is None:
                    continue
                d_p = p.grad.data
                if wd != 0:
                    d_p = d_p.add(p.data, alpha=wd)

                param_state = self.state[p]
                if len(param_state) == 0:
                    param_state['velocity'] = torch.zeros_like(p.data)
                    param_state['xi'] = torch.zeros_like(p.data)  # per-parameter friction

                v = param_state['velocity']
                xi = param_state['xi']

                # Update friction: ξ = decay * ξ + (1/ρ) * v²
                xi.mul_(1.0 - alpha_decay * lr).add_(v.square(), alpha=lr / rho)

                # Update velocity: v = μ*v - lr*∇L - lr*ξ*v
                friction_term = xi * v
                v.mul_(mu).add_(d_p, alpha=-lr).add_(friction_term, alpha=-lr)

                # Update parameters
                p.data.add_(v)

        return loss

    def get_per_param_friction(self):
        """Extract per-parameter friction ξᵢ for diagnostics."""
        friction_map = {}
        for group in self.param_groups:
            for p in group['params']:
                if p in self.state and 'xi' in self.state[p]:
                    friction_map[id(p)] = self.state[p]['xi'].clone()
        return friction_map

# ============================================================
# Yang et al. — CD (Cubic Damping mSGD)
# ============================================================
class CubicDampingSGD(optim.Optimizer):
    """
    Cubically Damped mSGD (Yang et al., 2026).
    Adds cubic damping term: v = μ*v - lr*∇L - c*v³
    No extra memory (same as SGD). Negligible compute overhead.
    """
    def __init__(self, params, lr=0.1, momentum=0.9, weight_decay=5e-4,
                 cubic_c=0.1):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                       cubic_c=cubic_c)
        super().__init__(params, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            mu = group['momentum']
            wd = group['weight_decay']
            c = group['cubic_c']

            for p in group['params']:
                if p.grad is None:
                    continue
                d_p = p.grad.data
                if wd != 0:
                    d_p = d_p.add(p.data, alpha=wd)

                param_state = self.state[p]
                if len(param_state) == 0:
                    param_state['velocity'] = torch.zeros_like(p.data)

                v = param_state['velocity']

                # v = μ*v - lr*∇L - c*lr*v³
                cubic_term = v.pow(3)
                v.mul_(mu).add_(d_p, alpha=-lr).add_(cubic_term, alpha=-c * lr)

                p.data.add_(v)

        return loss

# ============================================================
# Model factory
# ============================================================
def make_resnet18_cifar(num_classes=10):
    model = models.resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model

# ============================================================
# Training functions
# ============================================================
def train_one_epoch_custom_opt(model, loader, optimizer, criterion, device):
    """Training loop for custom optimizers (iKFAD, CD) that don't use scheduler."""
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

def get_predictions(model, testloader, device):
    model.eval()
    all_preds, all_targets, all_confs = [], [], []
    with torch.no_grad():
        for inputs, targets in testloader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            conf, pred = probs.max(1)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_confs.extend(conf.cpu().numpy())
    return np.array(all_preds), np.array(all_targets), np.array(all_confs)

# ============================================================
# Training with standard scheduler (baseline, physics)
# ============================================================
def train_standard(scheduler_cls, model_fn, trainloader, testloader, config, device):
    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed_all(config['seed'])
    model = model_fn().to(device)
    optimizer = optim.SGD(model.parameters(), lr=config['lr_max'],
                          momentum=0.9, weight_decay=config['weight_decay'])
    criterion = nn.CrossEntropyLoss()
    scheduler = scheduler_cls(optimizer, config['lr_max'], config['lr_min'], config['epochs'])

    history = {'name': scheduler.name, 'label': scheduler.label,
               'test_acc': [], 'lr': [], 'momentum': []}
    best_acc = 0.0

    print(f"\n{'='*60}")
    print(f"  {scheduler.label}")
    print(f"{'='*60}")

    for epoch in range(config['epochs']):
        t0 = time.time()
        lr, mu = scheduler.step(epoch)
        train_loss, train_acc = train_one_epoch(model, trainloader, optimizer, criterion, device)
        _, test_acc = evaluate(model, testloader, criterion, device)
        best_acc = max(best_acc, test_acc)
        history['test_acc'].append(test_acc)
        history['lr'].append(lr)
        history['momentum'].append(mu)
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{config['epochs']}  lr={lr:.5f}  μ={mu:.4f}  "
                  f"test_acc={test_acc:.2f}%  best={best_acc:.2f}%  [{time.time()-t0:.1f}s]")

    history['best_acc'] = best_acc
    torch.save(model.state_dict(), RESULTS_DIR / f'model_{scheduler.name}.pt')
    print(f"  DONE: best_acc={best_acc:.2f}%")
    return history, model

# ============================================================
# Training with iKFAD — SAVE per-parameter friction ξ
# ============================================================
def train_ikfad(model_fn, trainloader, testloader, config, device):
    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed_all(config['seed'])
    model = model_fn().to(device)
    optimizer = iKFAD(model.parameters(), lr=config['lr_max'],
                      momentum=0.9, weight_decay=config['weight_decay'],
                      rho=1.0, alpha_decay=0.1)
    criterion = nn.CrossEntropyLoss()

    history = {'name': 'ikfad', 'label': 'iKFAD (Yang et al.)',
               'test_acc': [], 'lr': [], 'momentum': []}
    best_acc = 0.0

    # Map param ids to names for later diagnostics
    param_id_to_name = {}
    for name, param in model.named_parameters():
        param_id_to_name[id(param)] = name

    print(f"\n{'='*60}")
    print(f"  iKFAD (Yang et al., 2026) — per-parameter adaptive friction")
    print(f"{'='*60}")

    for epoch in range(config['epochs']):
        t0 = time.time()
        # Use cosine LR schedule (same as baseline/physics)
        lr = config['lr_min'] + 0.5 * (config['lr_max'] - config['lr_min']) * \
             (1 + math.cos(math.pi * epoch / config['epochs']))
        mu = 0.9  # same base momentum as baseline
        for pg in optimizer.param_groups:
            pg['lr'] = lr
            pg['momentum'] = mu

        train_loss, train_acc = train_one_epoch_custom_opt(
            model, trainloader, optimizer, criterion, device)
        _, test_acc = evaluate(model, testloader, criterion, device)
        best_acc = max(best_acc, test_acc)
        history['test_acc'].append(test_acc)
        history['lr'].append(lr)
        history['momentum'].append(mu)

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{config['epochs']}  lr={lr:.5f}  "
                  f"test_acc={test_acc:.2f}%  best={best_acc:.2f}%  [{time.time()-t0:.1f}s]")

    history['best_acc'] = best_acc
    torch.save(model.state_dict(), RESULTS_DIR / 'model_ikfad.pt')

    # Extract per-parameter friction ξ → aggregate by layer group
    print(f"\n  Extracting per-parameter friction ξ...")
    xi_by_layer = defaultdict(list)
    xi_by_param = {}
    for group in optimizer.param_groups:
        for p in group['params']:
            if p in optimizer.state and 'xi' in optimizer.state[p]:
                xi = optimizer.state[p]['xi']
                pid = id(p)
                name = param_id_to_name.get(pid, 'unknown')
                xi_norm = xi.norm().item()
                xi_mean = xi.abs().mean().item()
                xi_by_param[name] = {'norm': xi_norm, 'mean': xi_mean}
                # Group by layer
                for group_name in ['layer4', 'layer3', 'layer2', 'layer1', 'conv1', 'fc', 'bn1']:
                    if group_name in name:
                        xi_by_layer[group_name].append(xi_mean)
                        break

    # Print per-layer friction summary
    print(f"\n  PER-LAYER FRICTION ξ (iKFAD diagnostic):")
    print(f"  {'Layer':<12s}  {'Mean ξ':>10s}  {'Interpretation'}")
    print(f"  {'-'*12}  {'-'*10}  {'-'*30}")
    layer_xi = {}
    for group_name, vals in sorted(xi_by_layer.items(), key=lambda x: sum(x[1])/len(x[1]), reverse=True):
        avg_xi = sum(vals) / len(vals)
        layer_xi[group_name] = avg_xi
    median_xi = sorted(layer_xi.values())[len(layer_xi) // 2] if layer_xi else 0
    ikfad_problem_layers = []
    for group_name, avg_xi in sorted(layer_xi.items(), key=lambda x: x[1], reverse=True):
        is_problem = avg_xi > median_xi
        interp = "HIGH friction (oscillated)" if is_problem else "low friction (stable)"
        print(f"  {group_name:<12s}  {avg_xi:>10.6f}  {interp}")
        if is_problem:
            ikfad_problem_layers.append(group_name)

    print(f"\n  iKFAD problem layers: {ikfad_problem_layers}")
    print(f"  DONE: best_acc={best_acc:.2f}%")

    history['xi_by_layer'] = {k: float(v) for k, v in layer_xi.items()}
    history['xi_by_param'] = {k: v for k, v in xi_by_param.items()}
    history['problem_layers'] = ikfad_problem_layers

    return history, model, ikfad_problem_layers, xi_by_param

# ============================================================
# Training with CD (Cubic Damping)
# ============================================================
def train_cd(model_fn, trainloader, testloader, config, device):
    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed_all(config['seed'])
    model = model_fn().to(device)
    optimizer = CubicDampingSGD(model.parameters(), lr=config['lr_max'],
                                momentum=0.9, weight_decay=config['weight_decay'],
                                cubic_c=0.1)
    criterion = nn.CrossEntropyLoss()

    history = {'name': 'cd', 'label': 'CD (Cubic Damping)',
               'test_acc': [], 'lr': [], 'momentum': []}
    best_acc = 0.0

    print(f"\n{'='*60}")
    print(f"  CD — Cubic Damping mSGD (Yang et al.)")
    print(f"{'='*60}")

    for epoch in range(config['epochs']):
        t0 = time.time()
        lr = config['lr_min'] + 0.5 * (config['lr_max'] - config['lr_min']) * \
             (1 + math.cos(math.pi * epoch / config['epochs']))
        mu = 0.9
        for pg in optimizer.param_groups:
            pg['lr'] = lr
            pg['momentum'] = mu

        train_loss, train_acc = train_one_epoch_custom_opt(
            model, trainloader, optimizer, criterion, device)
        _, test_acc = evaluate(model, testloader, criterion, device)
        best_acc = max(best_acc, test_acc)
        history['test_acc'].append(test_acc)
        history['lr'].append(lr)
        history['momentum'].append(mu)

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{config['epochs']}  lr={lr:.5f}  "
                  f"test_acc={test_acc:.2f}%  best={best_acc:.2f}%  [{time.time()-t0:.1f}s]")

    history['best_acc'] = best_acc
    torch.save(model.state_dict(), RESULTS_DIR / 'model_cd.pt')
    print(f"  DONE: best_acc={best_acc:.2f}%")
    return history, model

# ============================================================
# Training with Adam (industry standard)
# ============================================================
def train_adam(model_fn, trainloader, testloader, config, device):
    torch.manual_seed(config['seed'])
    torch.cuda.manual_seed_all(config['seed'])
    model = model_fn().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=config['weight_decay'])
    criterion = nn.CrossEntropyLoss()

    history = {'name': 'adam', 'label': 'Adam (lr=1e-3)',
               'test_acc': [], 'lr': [], 'momentum': []}
    best_acc = 0.0

    print(f"\n{'='*60}")
    print(f"  Adam — Industry Standard Adaptive Optimizer")
    print(f"{'='*60}")

    for epoch in range(config['epochs']):
        t0 = time.time()
        # Cosine LR decay for Adam too (common practice)
        lr = 1e-5 + 0.5 * (1e-3 - 1e-5) * (1 + math.cos(math.pi * epoch / config['epochs']))
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        train_loss, train_acc = train_one_epoch(model, trainloader, optimizer, criterion, device)
        _, test_acc = evaluate(model, testloader, criterion, device)
        best_acc = max(best_acc, test_acc)
        history['test_acc'].append(test_acc)
        history['lr'].append(lr)
        history['momentum'].append(0.9)  # β₁

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{config['epochs']}  lr={lr:.6f}  "
                  f"test_acc={test_acc:.2f}%  best={best_acc:.2f}%  [{time.time()-t0:.1f}s]")

    history['best_acc'] = best_acc
    torch.save(model.state_dict(), RESULTS_DIR / 'model_adam.pt')
    print(f"  DONE: best_acc={best_acc:.2f}%")
    return history, model

# ============================================================
# Gradient attribution (same as v5)
# ============================================================
def gradient_attribution_per_layer(model, testloader, device, error_indices, max_samples=200):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    layer_grads = defaultdict(list)
    subset = torch.utils.data.Subset(testloader.dataset, error_indices[:max_samples])
    err_loader = torch.utils.data.DataLoader(subset, batch_size=32, shuffle=False)
    for inputs, targets in err_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        inputs.requires_grad_(True)
        model.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        for name, param in model.named_parameters():
            if param.grad is not None:
                layer_grads[name].append(param.grad.norm().item())
    return {name: sum(v)/len(v) for name, v in layer_grads.items()}

# ============================================================
# Surgical correction (generic — works with any layer list)
# ============================================================
def surgical_retrain(model, trainloader, testloader, problem_layers, config, device,
                     epochs=30, label="surgery"):
    print(f"\n  SURGICAL CORRECTION ({label}): layers={problem_layers}, {epochs} epochs")

    # Freeze all
    for param in model.parameters():
        param.requires_grad = False
    # Unfreeze problem layers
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

    lr_max = config['lr_max'] * 0.1
    lr_min = config['lr_min']
    acc_before = evaluate(model, testloader, criterion, device)[1]

    for epoch in range(epochs):
        lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * epoch / epochs))
        mu = max(0.5, min(0.99, 1.0 - 2.0 * math.sqrt(lr)))
        for pg in optimizer.param_groups:
            pg['lr'] = lr; pg['momentum'] = mu

        model.train()
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = nn.CrossEntropyLoss()(outputs, targets)
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 10 == 0 or epoch == 0:
            test_acc = evaluate(model, testloader, criterion, device)[1]
            print(f"    Epoch {epoch+1:3d}/{epochs}  lr={lr:.5f}  μ={mu:.4f}  acc={test_acc:.2f}%")

    acc_after = evaluate(model, testloader, criterion, device)[1]
    print(f"  Result: {acc_before:.2f}% → {acc_after:.2f}% ({acc_after-acc_before:+.2f}%)")

    # Unfreeze all
    for param in model.parameters():
        param.requires_grad = True
    return acc_before, acc_after

# ============================================================
# Per-parameter surgical correction (iKFAD-guided)
# ============================================================
def surgical_retrain_per_param(model, trainloader, testloader, xi_by_param,
                                config, device, top_pct=0.30, epochs=30):
    """Retrain only the TOP top_pct% highest-friction parameters."""
    print(f"\n  PER-PARAMETER SURGERY (top {top_pct*100:.0f}% highest ξ), {epochs} epochs")

    # Rank parameters by friction
    param_xi_list = [(name, info['mean']) for name, info in xi_by_param.items()]
    param_xi_list.sort(key=lambda x: x[1], reverse=True)
    n_total = len(param_xi_list)
    n_unfreeze = max(1, int(n_total * top_pct))
    top_params = set(name for name, _ in param_xi_list[:n_unfreeze])

    print(f"  Total params: {n_total}, unfreezing top {n_unfreeze} ({n_unfreeze/n_total*100:.1f}%)")
    print(f"  Top-5 highest ξ: {[(n, f'{v:.6f}') for n, v in param_xi_list[:5]]}")

    # Freeze all
    for param in model.parameters():
        param.requires_grad = False
    # Unfreeze high-friction params
    unfrozen = 0
    for name, param in model.named_parameters():
        if name in top_params:
            param.requires_grad = True
            unfrozen += 1
    print(f"  Unfrozen {unfrozen} parameter tensors")

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        print("  WARNING: No trainable params! Skipping.")
        acc = evaluate(model, testloader, nn.CrossEntropyLoss(), device)[1]
        return acc, acc

    optimizer = optim.SGD(trainable, lr=config['lr_max'] * 0.1,
                          momentum=0.9, weight_decay=config['weight_decay'])
    criterion = nn.CrossEntropyLoss()

    lr_max = config['lr_max'] * 0.1
    lr_min = config['lr_min']
    acc_before = evaluate(model, testloader, criterion, device)[1]

    for epoch in range(epochs):
        lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * epoch / epochs))
        mu = max(0.5, min(0.99, 1.0 - 2.0 * math.sqrt(lr)))
        for pg in optimizer.param_groups:
            pg['lr'] = lr; pg['momentum'] = mu

        model.train()
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 10 == 0 or epoch == 0:
            test_acc = evaluate(model, testloader, criterion, device)[1]
            print(f"    Epoch {epoch+1:3d}/{epochs}  lr={lr:.5f}  μ={mu:.4f}  acc={test_acc:.2f}%")

    acc_after = evaluate(model, testloader, criterion, device)[1]
    print(f"  Result: {acc_before:.2f}% → {acc_after:.2f}% ({acc_after-acc_before:+.2f}%)")

    for param in model.parameters():
        param.requires_grad = True
    return acc_before, acc_after

# ============================================================
# MAIN EXPERIMENT
# ============================================================
config = {
    'epochs': 200, 'batch_size': 128, 'lr_max': 0.1, 'lr_min': 1e-4,
    'weight_decay': 5e-4, 'num_workers': 2, 'seed': 42,
}

print("=" * 70)
print("  PHASE 1: Training 5 models")
print("=" * 70)

trainloader, testloader, testset = get_cifar10_loaders(config['batch_size'], config['num_workers'])

# Train baseline + physics (standard schedulers)
baseline_hist, baseline_model = train_standard(
    CosineConstantMomentum, make_resnet18_cifar, trainloader, testloader, config, DEVICE)
physics_hist, physics_model = train_standard(
    PhysicsMomentum, make_resnet18_cifar, trainloader, testloader, config, DEVICE)

# Train iKFAD (Yang et al.) — saves per-parameter friction ξ
ikfad_hist, ikfad_model, ikfad_problem_layers, xi_by_param = train_ikfad(
    make_resnet18_cifar, trainloader, testloader, config, DEVICE)

# Train CD (Yang et al.) — cubic damping
cd_hist, cd_model = train_cd(
    make_resnet18_cifar, trainloader, testloader, config, DEVICE)

# Train Adam — industry standard adaptive optimizer
adam_hist, adam_model = train_adam(
    make_resnet18_cifar, trainloader, testloader, config, DEVICE)

all_results = [baseline_hist, physics_hist, ikfad_hist, cd_hist, adam_hist]

print("\n" + "=" * 70)
print("  PHASE 1 SUMMARY")
print("=" * 70)
for r in all_results:
    print(f"  {r['label']:<30s}  best={r['best_acc']:.2f}%")

# ============================================================
print("\n" + "=" * 70)
print("  PHASE 2: Error analysis — all 5 models")
print("=" * 70)

predictions = {}
for name, model in [('baseline', baseline_model), ('physics', physics_model),
                     ('ikfad', ikfad_model), ('cd', cd_model), ('adam', adam_model)]:
    preds, targets, confs = get_predictions(model, testloader, DEVICE)
    predictions[name] = {'preds': preds, 'targets': targets, 'confs': confs}
    acc = (preds == targets).mean() * 100
    errors = (preds != targets).sum()
    print(f"  {name}: {acc:.2f}% accuracy, {errors} errors")

true_labels = predictions['baseline']['targets']
error_sets = {}
for name in predictions:
    error_sets[name] = set(np.where(predictions[name]['preds'] != true_labels)[0])

# Cross-model analysis
all_wrong = error_sets['baseline'] & error_sets['physics'] & error_sets['ikfad'] & error_sets['cd'] & error_sets['adam']
print(f"\n  All 5 methods wrong:          {len(all_wrong)}")
for name in ['baseline', 'physics', 'ikfad', 'cd', 'adam']:
    only_this = error_sets[name] - set().union(*(error_sets[n] for n in error_sets if n != name))
    print(f"  Only {name} wrong:        {len(only_this):>5d}")

# ============================================================
print("\n" + "=" * 70)
print("  PHASE 3: DIAGNOSTIC COMPARISON — Our method vs iKFAD")
print("=" * 70)

# Method A: Our gradient attribution (from v5)
print("\n--- METHOD A: Gradient Attribution (our method) ---")
error_grads = gradient_attribution_per_layer(
    baseline_model, testloader, DEVICE, list(error_sets['baseline']))

layer_groups_grad = defaultdict(float)
layer_counts_grad = defaultdict(int)
for name, grad in error_grads.items():
    for group in ['layer4', 'layer3', 'layer2', 'layer1', 'conv1', 'fc', 'bn1']:
        if group in name:
            layer_groups_grad[group] += grad
            layer_counts_grad[group] += 1
            break

sorted_grad = sorted(layer_groups_grad.items(),
                     key=lambda x: x[1]/max(layer_counts_grad[x[0]], 1), reverse=True)
median_grad = sorted([v/max(layer_counts_grad[k], 1) for k, v in layer_groups_grad.items()])[len(layer_groups_grad)//2]
our_problem_layers = []
print(f"\n  {'Layer':<12s}  {'Grad Norm':>10s}  {'Status'}")
for group, total in sorted_grad:
    avg = total / max(layer_counts_grad[group], 1)
    is_problem = avg > median_grad
    status = "PROBLEM" if is_problem else "ok"
    print(f"  {group:<12s}  {avg:>10.4f}  {status}")
    if is_problem:
        our_problem_layers.append(group)

print(f"\n  Our problem layers: {our_problem_layers}")

# Method B: iKFAD friction ξ (Yang et al.)
print("\n--- METHOD B: iKFAD per-parameter friction ξ ---")
print(f"  iKFAD problem layers: {ikfad_problem_layers}")

# Compare
print(f"\n  COMPARISON:")
print(f"  Our method identifies:  {our_problem_layers}")
print(f"  iKFAD identifies:      {ikfad_problem_layers}")
overlap = set(our_problem_layers) & set(ikfad_problem_layers)
print(f"  Overlap:                {list(overlap)} ({len(overlap)}/{max(len(our_problem_layers), len(ikfad_problem_layers))})")

# ============================================================
print("\n" + "=" * 70)
print("  PHASE 4: SURGICAL CORRECTION COMPARISON")
print("=" * 70)

# Get errors before correction (same baseline model for all)
preds_before = predictions['baseline']['preds']
errors_before = error_sets['baseline']

# Method A: Our approach — retrain layer groups identified by gradient attribution
print("\n--- CORRECTION A: Our method (layer-group surgery) ---")
model_A = make_resnet18_cifar().to(DEVICE)
model_A.load_state_dict(torch.load(RESULTS_DIR / 'model_baseline.pt', map_location=DEVICE))
acc_before_A, acc_after_A = surgical_retrain(
    model_A, trainloader, testloader, our_problem_layers, config, DEVICE,
    epochs=30, label="Our method (gradient attribution)")
preds_after_A, _, _ = get_predictions(model_A, testloader, DEVICE)
errors_after_A = set(np.where(preds_after_A != true_labels)[0])
fixed_A = errors_before - errors_after_A
new_A = errors_after_A - errors_before
torch.save(model_A.state_dict(), RESULTS_DIR / 'model_corrected_ours.pt')

# Method B: iKFAD-guided — retrain layers identified by per-parameter friction
print("\n--- CORRECTION B: iKFAD-guided (per-parameter friction layers) ---")
model_B = make_resnet18_cifar().to(DEVICE)
model_B.load_state_dict(torch.load(RESULTS_DIR / 'model_baseline.pt', map_location=DEVICE))
acc_before_B, acc_after_B = surgical_retrain(
    model_B, trainloader, testloader, ikfad_problem_layers, config, DEVICE,
    epochs=30, label="iKFAD layers")
preds_after_B, _, _ = get_predictions(model_B, testloader, DEVICE)
errors_after_B = set(np.where(preds_after_B != true_labels)[0])
fixed_B = errors_before - errors_after_B
new_B = errors_after_B - errors_before
torch.save(model_B.state_dict(), RESULTS_DIR / 'model_corrected_ikfad.pt')

# Method C: iKFAD per-parameter surgery — top 30% highest-ξ parameters
print("\n--- CORRECTION C: iKFAD per-parameter surgery (top 30% ξ) ---")
model_C = make_resnet18_cifar().to(DEVICE)
model_C.load_state_dict(torch.load(RESULTS_DIR / 'model_baseline.pt', map_location=DEVICE))
acc_before_C, acc_after_C = surgical_retrain_per_param(
    model_C, trainloader, testloader, xi_by_param, config, DEVICE,
    top_pct=0.30, epochs=30)
preds_after_C, _, _ = get_predictions(model_C, testloader, DEVICE)
errors_after_C = set(np.where(preds_after_C != true_labels)[0])
fixed_C = errors_before - errors_after_C
new_C = errors_after_C - errors_before
torch.save(model_C.state_dict(), RESULTS_DIR / 'model_corrected_perparam.pt')

# Method D: iKFAD per-parameter surgery — top 15% (more surgical)
print("\n--- CORRECTION D: iKFAD per-parameter surgery (top 15% ξ) ---")
model_D = make_resnet18_cifar().to(DEVICE)
model_D.load_state_dict(torch.load(RESULTS_DIR / 'model_baseline.pt', map_location=DEVICE))
acc_before_D, acc_after_D = surgical_retrain_per_param(
    model_D, trainloader, testloader, xi_by_param, config, DEVICE,
    top_pct=0.15, epochs=30)
preds_after_D, _, _ = get_predictions(model_D, testloader, DEVICE)
errors_after_D = set(np.where(preds_after_D != true_labels)[0])
fixed_D = errors_before - errors_after_D
new_D = errors_after_D - errors_before
torch.save(model_D.state_dict(), RESULTS_DIR / 'model_corrected_perparam15.pt')

# Method E: Adam model → our gradient attribution → physics surgery
print("\n--- CORRECTION E: Adam model → our diagnostic → physics surgery ---")
# Diagnose Adam model
adam_error_grads = gradient_attribution_per_layer(
    adam_model, testloader, DEVICE, list(error_sets['adam']))
adam_layer_groups = defaultdict(float)
adam_layer_counts = defaultdict(int)
for name, grad in adam_error_grads.items():
    for group in ['layer4', 'layer3', 'layer2', 'layer1', 'conv1', 'fc', 'bn1']:
        if group in name:
            adam_layer_groups[group] += grad
            adam_layer_counts[group] += 1
            break
adam_sorted = sorted(adam_layer_groups.items(),
                     key=lambda x: x[1]/max(adam_layer_counts[x[0]], 1), reverse=True)
adam_median = sorted([v/max(adam_layer_counts[k], 1) for k, v in adam_layer_groups.items()])[len(adam_layer_groups)//2]
adam_problem_layers = []
print(f"\n  Adam model — gradient attribution per layer:")
for group, total in adam_sorted:
    avg = total / max(adam_layer_counts[group], 1)
    is_problem = avg > adam_median
    status = "PROBLEM" if is_problem else "ok"
    print(f"  {group:<12s}  {avg:>10.4f}  {status}")
    if is_problem:
        adam_problem_layers.append(group)
print(f"  Adam problem layers: {adam_problem_layers}")

# Correct Adam model with physics momentum
model_E = make_resnet18_cifar().to(DEVICE)
model_E.load_state_dict(torch.load(RESULTS_DIR / 'model_adam.pt', map_location=DEVICE))
preds_before_E = predictions['adam']['preds']
errors_before_E = error_sets['adam']
acc_before_E, acc_after_E = surgical_retrain(
    model_E, trainloader, testloader, adam_problem_layers, config, DEVICE,
    epochs=30, label="Adam → our diagnostic → physics surgery")
preds_after_E, _, _ = get_predictions(model_E, testloader, DEVICE)
errors_after_E = set(np.where(preds_after_E != true_labels)[0])
fixed_E = errors_before_E - errors_after_E
new_E = errors_after_E - errors_before_E
torch.save(model_E.state_dict(), RESULTS_DIR / 'model_corrected_adam.pt')

# ============================================================
print("\n" + "=" * 70)
print("  PHASE 5: FINAL COMPARISON TABLE")
print("=" * 70)

print(f"""
TABLE 1: SGD Baseline — Diagnostic Comparison
┌────────────────────────────────────────────────────────────────────────────┐
│  Metric                      │ Before │ Ours   │ iKFAD  │ ξ-30%  │ ξ-15%  │
│                              │        │ layers │ layers │ params │ params │
├──────────────────────────────┼────────┼────────┼────────┼────────┼────────┤
│  Accuracy                    │{acc_before_A:6.2f}% │{acc_after_A:6.2f}% │{acc_after_B:6.2f}% │{acc_after_C:6.2f}% │{acc_after_D:6.2f}% │
│  Total errors                │{len(errors_before):>6d} │{len(errors_after_A):>6d} │{len(errors_after_B):>6d} │{len(errors_after_C):>6d} │{len(errors_after_D):>6d} │
│  Errors fixed                │    —   │{len(fixed_A):>6d} │{len(fixed_B):>6d} │{len(fixed_C):>6d} │{len(fixed_D):>6d} │
│  New errors                  │    —   │{len(new_A):>6d} │{len(new_B):>6d} │{len(new_C):>6d} │{len(new_D):>6d} │
│  Net improvement             │    —   │{len(fixed_A)-len(new_A):>+6d} │{len(fixed_B)-len(new_B):>+6d} │{len(fixed_C)-len(new_C):>+6d} │{len(fixed_D)-len(new_D):>+6d} │
│  Fix efficiency (fix/new)    │    —   │{len(fixed_A)/max(len(new_A),1):>6.2f} │{len(fixed_B)/max(len(new_B),1):>6.2f} │{len(fixed_C)/max(len(new_C),1):>6.2f} │{len(fixed_D)/max(len(new_D),1):>6.2f} │
└──────────────────────────────┴────────┴────────┴────────┴────────┴────────┘

TABLE 2: Adam → Our Diagnostic Pipeline (CROSS-OPTIMIZER TRANSFER)
┌────────────────────────────────────────────────────────────────┐
│  Adam model errors before:     {len(errors_before_E):>5d}                        │
│  Problem layers found:         {str(adam_problem_layers):<30s}  │
│  Accuracy before:              {acc_before_E:6.2f}%                       │
│  Accuracy after:               {acc_after_E:6.2f}%                       │
│  Errors fixed:                 {len(fixed_E):>5d}                        │
│  New errors:                   {len(new_E):>5d}                        │
│  Net improvement:              {len(fixed_E)-len(new_E):>+5d}                        │
│  Fix efficiency (fix/new):     {len(fixed_E)/max(len(new_E),1):>6.2f}                       │
└────────────────────────────────────────────────────────────────┘

SGD problem layers: {our_problem_layers}
Adam problem layers: {adam_problem_layers}
iKFAD problem layers: {ikfad_problem_layers}
Layer overlap SGD vs Adam: {list(set(our_problem_layers) & set(adam_problem_layers))}
""")

# ============================================================
# Visualization
# ============================================================

# 1. Training curves — 5 models
colors = {'baseline': '#2196F3', 'physics': '#4CAF50', 'ikfad': '#FF5722', 'cd': '#9C27B0', 'adam': '#FF9800'}
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for r in all_results:
    c = colors.get(r['name'], '#666')
    epochs_range = range(1, len(r['test_acc']) + 1)
    axes[0].plot(epochs_range, r['test_acc'], label=f"{r['label']} ({r['best_acc']:.2f}%)",
                 color=c, linewidth=1.5)
axes[0].set_title('Test Accuracy — 5 Methods')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy (%)')
axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

# 2. Correction comparison bar chart (including Adam)
methods = ['Ours\n(SGD)', 'iKFAD\n(layer)', 'iKFAD\n(30%)', 'iKFAD\n(15%)', 'Adam\n→ours']
fixed_vals = [len(fixed_A), len(fixed_B), len(fixed_C), len(fixed_D), len(fixed_E)]
new_vals = [len(new_A), len(new_B), len(new_C), len(new_D), len(new_E)]
x = np.arange(len(methods))
width = 0.35
axes[1].bar(x - width/2, fixed_vals, width, label='Fixed', color='#4CAF50', alpha=0.8)
axes[1].bar(x + width/2, new_vals, width, label='New errors', color='#FF5722', alpha=0.8)
axes[1].set_title('Surgical Correction Comparison')
axes[1].set_xlabel('Method'); axes[1].set_ylabel('Number of images')
axes[1].set_xticks(x); axes[1].set_xticklabels(methods, fontsize=9)
axes[1].legend(); axes[1].grid(True, alpha=0.3, axis='y')

plt.suptitle('β-Scheduling: Global vs Per-Parameter vs Cross-Optimizer Diagnostics',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(str(RESULTS_DIR / 'diagnostic_comparison.png'), dpi=150)
plt.show()

# 3. Per-layer friction heatmap (iKFAD ξ vs our gradient norms)
if ikfad_hist.get('xi_by_layer'):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Our gradient norms
    our_layers = [g for g, _ in sorted_grad]
    our_values = [v/max(layer_counts_grad[g], 1) for g, v in sorted_grad]
    bar_colors_ours = ['#FF5722' if g in our_problem_layers else '#90CAF9' for g in our_layers]
    axes[0].barh(our_layers, our_values, color=bar_colors_ours)
    axes[0].set_title('Our Method: Gradient Norms\n(on misclassified images)')
    axes[0].set_xlabel('Avg Gradient Norm')

    # iKFAD friction
    xi_layers = sorted(ikfad_hist['xi_by_layer'].items(), key=lambda x: x[1], reverse=True)
    xi_names = [n for n, _ in xi_layers]
    xi_values = [v for _, v in xi_layers]
    bar_colors_xi = ['#FF5722' if n in ikfad_problem_layers else '#90CAF9' for n in xi_names]
    axes[1].barh(xi_names, xi_values, color=bar_colors_xi)
    axes[1].set_title('iKFAD Method: Per-Parameter Friction ξ\n(accumulated during training)')
    axes[1].set_xlabel('Avg Friction ξ')

    plt.suptitle('Diagnostic Attribution Comparison: Which layers are "broken"?',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(str(RESULTS_DIR / 'diagnostic_attribution.png'), dpi=150)
    plt.show()

# ============================================================
# Save full results
# ============================================================
summary = {
    'phase1_accuracy': {r['name']: r['best_acc'] for r in all_results},
    'diagnostic_comparison': {
        'our_problem_layers': our_problem_layers,
        'ikfad_problem_layers': ikfad_problem_layers,
        'overlap': list(overlap),
    },
    'correction_comparison': {
        'errors_before': len(errors_before),
        'method_A_ours': {
            'layers': our_problem_layers,
            'accuracy_after': acc_after_A,
            'fixed': len(fixed_A), 'new_errors': len(new_A),
            'net': len(fixed_A) - len(new_A),
        },
        'method_B_ikfad_layers': {
            'layers': ikfad_problem_layers,
            'accuracy_after': acc_after_B,
            'fixed': len(fixed_B), 'new_errors': len(new_B),
            'net': len(fixed_B) - len(new_B),
        },
        'method_C_perparam_30pct': {
            'accuracy_after': acc_after_C,
            'fixed': len(fixed_C), 'new_errors': len(new_C),
            'net': len(fixed_C) - len(new_C),
        },
        'method_D_perparam_15pct': {
            'accuracy_after': acc_after_D,
            'fixed': len(fixed_D), 'new_errors': len(new_D),
            'net': len(fixed_D) - len(new_D),
        },
        'method_E_adam_cross_optimizer': {
            'original_optimizer': 'Adam',
            'adam_problem_layers': adam_problem_layers,
            'adam_errors_before': len(errors_before_E),
            'accuracy_before': acc_before_E,
            'accuracy_after': acc_after_E,
            'fixed': len(fixed_E), 'new_errors': len(new_E),
            'net': len(fixed_E) - len(new_E),
        },
    },
    'ikfad_xi_by_layer': ikfad_hist.get('xi_by_layer', {}),
    'cross_optimizer_analysis': {
        'sgd_problem_layers': our_problem_layers,
        'adam_problem_layers': adam_problem_layers,
        'ikfad_problem_layers': ikfad_problem_layers,
        'sgd_adam_overlap': list(set(our_problem_layers) & set(adam_problem_layers)),
    },
}
(RESULTS_DIR / 'full_results.json').write_text(json.dumps(summary, indent=2))

print("\n" + "=" * 70)
print("  EXPERIMENT COMPLETE")
print("=" * 70)
print(json.dumps(summary, indent=2))

# Zip for download
import shutil
shutil.make_archive('/kaggle/working/beta_results_gpu', 'zip', str(RESULTS_DIR))
print(f"\nDownload: /kaggle/working/beta_results_gpu.zip")
