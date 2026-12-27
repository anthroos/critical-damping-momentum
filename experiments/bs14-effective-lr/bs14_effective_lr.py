# -*- coding: utf-8 -*-
"""
BS-14: Effective-learning-rate control for the critical-damping schedule.
One kernel = one seed = four arms, all contemporaneous (same GPU session).

  baseline  mu = 0.9,                         lr = cosine 0.1 -> 1e-4
  physics   mu = clamp(1-2*sqrt(lr),0.5,0.99), lr = cosine 0.1 -> 1e-4
  elrmatch  mu = 0.9,  lr'(t) = (1-0.9) * lr(t) / (1-mu_physics(t))   [same lr/(1-mu) as physics, every epoch]
  lowlr     mu = 0.9,                         lr = 0.2 * (cosine 0.1 -> 1e-4)

elrmatch and lowlr are identical while the physics clamp binds (epochs 1-84) and differ only in the tail.
5,000 training images are held out (fixed split, same for all runs); every speed endpoint uses them,
the test set is only read out. Protocol otherwise as BS-01/BS-09. Pre-registered: PLAN.md.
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

SEED = 42  # <-- overridden per kernel push
SMOKE = os.environ.get('BS14_SMOKE') == '1'   # local dry run: tiny subset, few epochs, verifies plumbing only

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
if not SMOKE and DEVICE != 'cuda':
    raise SystemExit("No GPU attached - refusing to run")
ROOT = Path(os.environ.get('BS14_ROOT', '/kaggle/working'))
RESULTS_DIR = ROOT / 'bs14_results'
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

EPOCHS = 200
RUN_EPOCHS = 2 if SMOKE else EPOCHS
BATCH_SIZE = 128
LR_MAX, LR_MIN = 0.1, 1e-4
WEIGHT_DECAY = 5e-4
MU_LO, MU_HI, MU_BASE = 0.5, 0.99, 0.9
N_VAL, SPLIT_SEED = 5000, 20261227


def cosine_lr(e):  # 0-indexed, BS-01 convention: denominator EPOCHS-1
    return LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1 + math.cos(math.pi * e / (EPOCHS - 1)))

def physics_mu(lr):
    return max(MU_LO, min(MU_HI, 1.0 - 2.0 * math.sqrt(lr)))

def arm_baseline(e): return cosine_lr(e), MU_BASE
def arm_physics(e):  return cosine_lr(e), physics_mu(cosine_lr(e))
def arm_elrmatch(e):
    lr = cosine_lr(e)
    return (1 - MU_BASE) * lr / (1 - physics_mu(lr)), MU_BASE
def arm_lowlr(e):    return 0.2 * cosine_lr(e), MU_BASE

ARMS = [('baseline', arm_baseline), ('physics', arm_physics),
        ('elrmatch', arm_elrmatch), ('lowlr', arm_lowlr)]

# Invariants the whole experiment rests on; fail before spending GPU time.
for _e in range(EPOCHS):
    (_l1, _m1), (_l2, _m2), (_l3, _m3) = arm_physics(_e), arm_elrmatch(_e), arm_lowlr(_e)
    assert abs(_l1 / (1 - _m1) - _l2 / (1 - _m2)) < 1e-12
    assert (_m1 > MU_LO) or abs(_l2 - _l3) < 1e-12


def get_data():
    norm = ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize(*norm)])
    eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*norm)])
    root = os.environ.get('BS14_DATA', str(ROOT / 'data'))
    dl = not SMOKE
    train_aug = torchvision.datasets.CIFAR10(root=root, train=True, download=dl, transform=train_tf)
    train_plain = torchvision.datasets.CIFAR10(root=root, train=True, download=False, transform=eval_tf)
    test = torchvision.datasets.CIFAR10(root=root, train=False, download=dl, transform=eval_tf)
    perm = torch.randperm(50000, generator=torch.Generator().manual_seed(SPLIT_SEED)).tolist()
    val_idx, train_idx = sorted(perm[:N_VAL]), sorted(perm[N_VAL:])
    assert not set(val_idx) & set(train_idx) and len(train_idx) == 45000
    if SMOKE:
        val_idx, train_idx = val_idx[:200], train_idx[:512]
        test = torch.utils.data.Subset(test, range(200))
    S, L = torch.utils.data.Subset, torch.utils.data.DataLoader
    w = 0 if SMOKE else 2
    return (L(S(train_aug, train_idx), batch_size=BATCH_SIZE, shuffle=True, num_workers=w),
            L(S(train_plain, val_idx), batch_size=100, shuffle=False, num_workers=w),
            L(test, batch_size=100, shuffle=False, num_workers=w), val_idx[:10])


def resnet18_cifar10():
    model = torchvision.models.resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


@torch.no_grad()
def accuracy(model, loader):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        correct += model(x).argmax(1).eq(y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


trainloader, valloader, testloader, split_check = get_data()
criterion = nn.CrossEntropyLoss()
env = {'torch': torch.__version__, 'cuda': torch.version.cuda,
       'gpu': torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu'}
t_start = time.time()

for ARM, SCHED in ARMS:
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    model = resnet18_cifar10().to(DEVICE)
    lr0, mu0 = SCHED(0)
    opt = optim.SGD(model.parameters(), lr=lr0, momentum=mu0, weight_decay=WEIGHT_DECAY)
    log = {k: [] for k in ('lr', 'mu', 'train_loss', 'val_acc', 'test_acc', 'weight_norm')}
    status, t0 = 'complete', time.time()
    for epoch in range(RUN_EPOCHS):
        lr, mu = SCHED(epoch)
        for pg in opt.param_groups:
            pg['lr'], pg['momentum'] = lr, mu
        model.train()
        loss_sum = torch.zeros((), device=DEVICE)
        for x, y in trainloader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            loss_sum += loss.detach()
        tl = loss_sum.item() / len(trainloader)
        with torch.no_grad():
            wn = math.sqrt(sum(p.pow(2).sum().item() for p in model.parameters() if p.dim() == 4))
        log['lr'].append(lr); log['mu'].append(mu); log['train_loss'].append(round(tl, 5))
        log['val_acc'].append(accuracy(model, valloader)); log['test_acc'].append(accuracy(model, testloader))
        log['weight_norm'].append(round(wn, 4))
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"  {ARM} seed={SEED} ep {epoch+1:3d}/{EPOCHS} lr={lr:.5f} mu={mu:.3f} "
                  f"loss={tl:.3f} val={log['val_acc'][-1]:.2f} test={log['test_acc'][-1]:.2f}")
        if not math.isfinite(tl):
            status = 'diverged'
            break
    out = {'experiment': 'bs14-effective-lr', 'arm': ARM, 'seed': SEED, 'status': status, 'smoke': SMOKE,
           'env': env, 'n_train': len(trainloader.dataset), 'n_val': len(valloader.dataset),
           'split_seed': SPLIT_SEED, 'split_check': split_check,
           'runtime_s': round(time.time() - t0, 1), **log}
    with open(RESULTS_DIR / f'bs14_{ARM}_seed{SEED}.json', 'w') as f:
        json.dump(out, f)
    print(f"=> {ARM} seed={SEED} {status}: final test {log['test_acc'][-1]:.2f}% [{out['runtime_s']/60:.0f} min]")

print(f"\nDONE in {(time.time()-t_start)/3600:.2f}h")
