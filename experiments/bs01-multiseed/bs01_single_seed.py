#!/usr/bin/env python3
"""
BS-01 Single Seed Runner — for Kaggle P100
===========================================
Run one seed at a time to fit within Kaggle GPU quota.
Each seed: 4 methods × 200 epochs ≈ 5-6 hrs on P100.

Usage: Set RUN_SEED below, then run the notebook.
After all 5 seeds done, use aggregate_bs01.py to combine.

Seeds: [42, 123, 456, 789, 1337]
"""

import math, time, json, os, sys, subprocess

# ============================================================
# >>> SET THIS BEFORE EACH RUN <<<
# ============================================================
RUN_SEED = 42  # Change to: 123, 456, 789, 1337

# ============================================================
# GPU compatibility fix (Kaggle P100)
# ============================================================
_test_code = """
import torch
print(f"torch={torch.__version__} from {torch.__file__}")
print(f"CUDA={torch.version.cuda} cuDNN={torch.backends.cudnn.version()}")
cap = torch.cuda.get_device_capability()
print(f"GPU={torch.cuda.get_device_name()} SM={cap[0]}.{cap[1]}")
bn = torch.nn.BatchNorm2d(4).cuda()
bn(torch.randn(2, 4, 8, 8).cuda())
print("BATCH_NORM_OK")
"""
_result = subprocess.run([sys.executable, '-c', _test_code], capture_output=True, text=True, timeout=120)
print(_result.stdout)
if 'BATCH_NORM_OK' in _result.stdout:
    print("GPU test PASSED")
else:
    print(f"GPU test FAILED:\n{_result.stderr[-500:]}")
    print("\nInstalling PyTorch with SM 6.0 support...")
    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', 'torch', 'torchvision', 'torchaudio'],
                   capture_output=True)
    subprocess.check_call([sys.executable, '-m', 'pip', 'install',
        'torch', 'torchvision',
        '--index-url', 'https://download.pytorch.org/whl/cu121',
        '--no-cache-dir'])
    _result2 = subprocess.run([sys.executable, '-c', _test_code], capture_output=True, text=True, timeout=120)
    print(_result2.stdout)
    if 'BATCH_NORM_OK' not in _result2.stdout:
        print(f"STILL FAILED:\n{_result2.stderr[-500:]}")
        subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', 'torch', 'torchvision'], capture_output=True)
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'torch', 'torchvision', '--no-cache-dir'])

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

# ============================================================
# Config
# ============================================================
EPOCHS = 200
BATCH_SIZE = 128
LR_MAX = 0.1
LR_MIN = 1e-4
WEIGHT_DECAY = 5e-4
MU_CLAMP_LO = 0.5
MU_CLAMP_HI = 0.99
OUTPUT_DIR = "bs01_results"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nDevice: {DEVICE}")
print(f"Running seed: {RUN_SEED}")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# Reproducibility
# ============================================================
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


# ============================================================
# Data
# ============================================================
def get_data():
    norm = ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(*norm),
    ])
    test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*norm)])
    trainset = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=train_tf)
    testset = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=test_tf)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)
    return trainloader, testloader


# ============================================================
# Model
# ============================================================
def resnet18_cifar10():
    try:
        model = torchvision.models.resnet18(weights=None, num_classes=10)
    except TypeError:
        model = torchvision.models.resnet18(pretrained=False, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


# ============================================================
# Schedules
# ============================================================
def cosine_lr(epoch):
    return LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1 + math.cos(math.pi * epoch / (EPOCHS - 1)))

def physics_momentum(lr):
    return max(MU_CLAMP_LO, min(MU_CLAMP_HI, 1.0 - 2.0 * math.sqrt(lr)))

def onecycle_momentum(epoch):
    if epoch < EPOCHS // 2:
        return 0.95 - (0.10 * epoch / (EPOCHS // 2 - 1))
    return 0.85 + (0.10 * (epoch - EPOCHS // 2) / (EPOCHS // 2 - 1))


METHODS = {
    "Baseline": lambda epoch, lr, acc: 0.9,
    "Physics": lambda epoch, lr, acc: physics_momentum(lr),
    "1cycle": lambda epoch, lr, acc: onecycle_momentum(epoch),
    "Hybrid-90": None,  # special handling below
}


class Hybrid90Schedule:
    def __init__(self):
        self.switched = False
        self.switch_epoch = None

    def __call__(self, epoch, lr, acc):
        if not self.switched and acc is not None and acc >= 90.0:
            self.switched = True
            self.switch_epoch = epoch
        return 0.9 if self.switched else physics_momentum(lr)


# ============================================================
# Training
# ============================================================
def evaluate(model, testloader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / total


def train_one_method(method_name, momentum_fn, trainloader, testloader):
    set_seed(RUN_SEED)
    model = resnet18_cifar10().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    lr0 = cosine_lr(0)
    mu0 = momentum_fn(0, lr0, None)
    optimizer = optim.SGD(model.parameters(), lr=lr0, momentum=mu0, weight_decay=WEIGHT_DECAY)

    log = []
    best_acc = 0.0
    t_start = time.time()

    for epoch in range(EPOCHS):
        lr = cosine_lr(epoch)
        last_acc = log[-1]["test_acc"] if log else 0.0
        mu = momentum_fn(epoch, lr, last_acc)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
            pg["momentum"] = mu

        model.train()
        running_loss = 0.0
        for images, labels in trainloader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / len(trainloader)
        test_acc = evaluate(model, testloader)
        best_acc = max(best_acc, test_acc)
        log.append({"epoch": epoch, "lr": round(lr, 6), "momentum": round(mu, 4),
                     "train_loss": round(avg_loss, 5), "test_acc": round(test_acc, 2),
                     "best_acc": round(best_acc, 2)})

        if epoch % 25 == 0 or epoch == EPOCHS - 1:
            elapsed = time.time() - t_start
            print(f"  [{method_name}] Epoch {epoch:3d} | Acc={test_acc:.2f}% | Best={best_acc:.2f}% | μ={mu:.3f} | {elapsed:.0f}s")

    total_time = time.time() - t_start
    milestones = {}
    for t in [80, 85, 90, 92, 95]:
        for e in log:
            if e["test_acc"] >= t:
                milestones[t] = e["epoch"]
                break
        else:
            milestones[t] = None

    switch_ep = getattr(momentum_fn, 'switch_epoch', None)

    return {"method": method_name, "seed": RUN_SEED, "best_acc": best_acc,
            "final_acc": log[-1]["test_acc"], "total_time": round(total_time, 1),
            "milestones": milestones, "switch_epoch": switch_ep, "log": log}


# ============================================================
# Main
# ============================================================
def main():
    trainloader, testloader = get_data()

    methods = {
        "Baseline": METHODS["Baseline"],
        "Physics": METHODS["Physics"],
        "1cycle": METHODS["1cycle"],
        "Hybrid-90": Hybrid90Schedule(),
    }

    results = {}
    for i, (name, fn) in enumerate(methods.items()):
        print(f"\n{'='*60}")
        print(f">>> Method {i+1}/{len(methods)}: {name} (seed={RUN_SEED})")
        print(f"{'='*60}")
        result = train_one_method(name, fn, trainloader, testloader)
        results[name] = result

        # Save after each method (crash recovery)
        outfile = os.path.join(OUTPUT_DIR, f"bs01_seed_{RUN_SEED}.json")
        with open(outfile, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  Saved to {outfile}")

    # Print summary
    print(f"\n{'='*80}")
    print(f"SEED {RUN_SEED} — SUMMARY")
    print(f"{'='*80}")
    print(f"{'Method':<20} {'Final@200':>10} {'Best':>8} {'→90%':>6} {'→95%':>6} {'Time':>8}")
    print("-" * 80)
    for name, r in results.items():
        m90 = r["milestones"].get(90, "-")
        m95 = r["milestones"].get(95, "-")
        m90_str = str(m90) if m90 is not None else "-"
        m95_str = str(m95) if m95 is not None else "-"
        print(f"{name:<20} {r['final_acc']:>9.2f}% {r['best_acc']:>7.2f}% {m90_str:>6} {m95_str:>6} {r['total_time']:>7.0f}s")

    # Speedup summary
    physics_90 = results["Physics"]["milestones"].get(90)
    if physics_90 is not None:
        print(f"\nSpeedups to 90% (vs Physics epoch {physics_90}):")
        for name, r in results.items():
            if name == "Physics":
                continue
            other_90 = r["milestones"].get(90)
            if other_90 is not None:
                print(f"  {name}: epoch {other_90} → Physics is {other_90/physics_90:.2f}× faster")

    print(f"\nDone! Output: {os.path.join(OUTPUT_DIR, f'bs01_seed_{RUN_SEED}.json')}")
    print(f"Next: change RUN_SEED and run again. After all 5 seeds, run aggregate_bs01.py")


if __name__ == "__main__":
    main()
