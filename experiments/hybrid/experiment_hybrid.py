#!/usr/bin/env python3
"""
Hybrid momentum experiment: Physics (μ=1−2√α) until 90% accuracy, then Baseline (μ=0.9).

Hypothesis: Combines fast early convergence of physics with exploration benefit of
underdamped baseline for the final 5%. Should reach 95% faster than either method alone.

Run on Kaggle with P100 GPU (~25 min per method, ~2h total for all 5).

Methods:
  1. Baseline     — μ=0.9 (constant)
  2. Physics      — μ=clamp(1−2√α, 0.5, 0.99)
  3. 1cycle       — μ∈[0.85, 0.95], inversely coupled to LR
  4. Hybrid-90    — Physics until 90% test acc, then μ=0.9
  5. Hybrid-ep52  — Physics until epoch 52 (fixed), then μ=0.9
"""

import math
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from collections import OrderedDict

# ============================================================
# Config
# ============================================================
SEED = 42
EPOCHS = 200
BATCH_SIZE = 128
LR_MAX = 0.1
LR_MIN = 1e-4
WEIGHT_DECAY = 5e-4
MU_CLAMP_LO = 0.5
MU_CLAMP_HI = 0.99

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")


# ============================================================
# Reproducibility
# ============================================================
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Note: deterministic=True can cause CUDA arch issues on some Kaggle GPUs
    # Using benchmark=True for compatibility; results may vary slightly across GPUs
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


# ============================================================
# Data
# ============================================================
def get_data():
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    trainset = torchvision.datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
    testset = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)
    return trainloader, testloader


# ============================================================
# Model: ResNet-18 modified for CIFAR-10
# ============================================================
def resnet18_cifar10():
    """ResNet-18 with 3x3 conv1, no maxpool, fc→10."""
    try:
        model = torchvision.models.resnet18(weights=None, num_classes=10)
    except TypeError:
        model = torchvision.models.resnet18(pretrained=False, num_classes=10)
    # Replace 7x7 conv with 3x3
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    # Remove maxpool
    model.maxpool = nn.Identity()
    return model


# ============================================================
# Momentum schedules
# ============================================================
def cosine_lr(epoch):
    """Cosine annealing LR at given epoch."""
    return LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1 + math.cos(math.pi * epoch / (EPOCHS - 1)))


def physics_momentum(lr):
    """μ = clamp(1 - 2√α, 0.5, 0.99)"""
    return max(MU_CLAMP_LO, min(MU_CLAMP_HI, 1.0 - 2.0 * math.sqrt(lr)))


def onecycle_momentum(epoch):
    """1cycle: 0.95→0.85 (first half), 0.85→0.95 (second half)."""
    if epoch < EPOCHS // 2:
        return 0.95 - (0.10 * epoch / (EPOCHS // 2 - 1))
    else:
        return 0.85 + (0.10 * (epoch - EPOCHS // 2) / (EPOCHS // 2 - 1))


class MomentumSchedule:
    """Determines momentum for each epoch based on method and training state."""

    def __init__(self, method, switch_epoch=None, switch_acc=None):
        self.method = method
        self.switch_epoch = switch_epoch   # for hybrid-ep52
        self.switch_acc = switch_acc       # for hybrid-90
        self.switched = False
        self.switch_at_epoch = None

    def get_momentum(self, epoch, lr, current_acc=None):
        # Check if hybrid should switch
        if not self.switched:
            if self.switch_epoch is not None and epoch >= self.switch_epoch:
                self.switched = True
                self.switch_at_epoch = epoch
                print(f"  >>> SWITCH to baseline at epoch {epoch} (fixed)")
            elif self.switch_acc is not None and current_acc is not None and current_acc >= self.switch_acc:
                self.switched = True
                self.switch_at_epoch = epoch
                print(f"  >>> SWITCH to baseline at epoch {epoch} (acc={current_acc:.2f}%)")

        if self.switched:
            return 0.9  # baseline after switch

        if self.method == "baseline":
            return 0.9
        elif self.method == "physics":
            return physics_momentum(lr)
        elif self.method == "1cycle":
            return onecycle_momentum(epoch)
        elif self.method == "hybrid":
            return physics_momentum(lr)  # physics until switch
        else:
            raise ValueError(f"Unknown method: {self.method}")


# ============================================================
# Training loop
# ============================================================
def evaluate(model, testloader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / total


def train_one_method(method_name, schedule, trainloader, testloader):
    """Train ResNet-18 with given momentum schedule. Returns per-epoch log."""
    print(f"\n{'='*60}")
    print(f"Training: {method_name}")
    print(f"{'='*60}")

    set_seed(SEED)
    model = resnet18_cifar10().to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    # Initial LR and momentum
    lr0 = cosine_lr(0)
    mu0 = schedule.get_momentum(0, lr0)
    optimizer = optim.SGD(model.parameters(), lr=lr0, momentum=mu0, weight_decay=WEIGHT_DECAY)

    log = []
    best_acc = 0.0
    t_start = time.time()

    for epoch in range(EPOCHS):
        # Set LR and momentum for this epoch
        lr = cosine_lr(epoch)
        # Get current test acc for hybrid switch decision (use last epoch's acc)
        last_acc = log[-1]["test_acc"] if log else 0.0
        mu = schedule.get_momentum(epoch, lr, current_acc=last_acc)

        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
            param_group["momentum"] = mu

        # Train
        model.train()
        running_loss = 0.0
        for images, labels in trainloader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / len(trainloader)

        # Evaluate
        test_acc = evaluate(model, testloader)
        best_acc = max(best_acc, test_acc)

        entry = {
            "epoch": epoch,
            "lr": lr,
            "momentum": mu,
            "train_loss": round(avg_loss, 5),
            "test_acc": round(test_acc, 2),
            "best_acc": round(best_acc, 2),
        }
        log.append(entry)

        # Progress
        if epoch % 10 == 0 or epoch == EPOCHS - 1 or test_acc >= 90.0 and log[-2]["test_acc"] < 90.0 if len(log) > 1 else False:
            elapsed = time.time() - t_start
            print(f"  Epoch {epoch:3d} | LR={lr:.5f} | μ={mu:.4f} | "
                  f"Loss={avg_loss:.4f} | Acc={test_acc:.2f}% | Best={best_acc:.2f}% | {elapsed:.0f}s")

    total_time = time.time() - t_start
    print(f"  Done: {method_name} — Best={best_acc:.2f}% in {total_time:.0f}s")

    # Compute convergence milestones
    milestones = {}
    for threshold in [80, 85, 90, 92, 95]:
        for entry in log:
            if entry["test_acc"] >= threshold:
                milestones[threshold] = entry["epoch"]
                break
        else:
            milestones[threshold] = None

    return {
        "method": method_name,
        "best_acc": best_acc,
        "total_time": round(total_time, 1),
        "milestones": milestones,
        "switch_epoch": schedule.switch_at_epoch,
        "log": log,
    }


# ============================================================
# Main
# ============================================================
def main():
    trainloader, testloader = get_data()

    methods = OrderedDict([
        ("Baseline (μ=0.9)", MomentumSchedule("baseline")),
        ("Physics (μ=1−2√α)", MomentumSchedule("physics")),
        ("1cycle (Smith)", MomentumSchedule("1cycle")),
        ("Hybrid-90 (physics→baseline@90%)", MomentumSchedule("hybrid", switch_acc=90.0)),
        ("Hybrid-ep52 (physics→baseline@ep52)", MomentumSchedule("hybrid", switch_epoch=52)),
    ])

    results = {}
    for name, schedule in methods.items():
        result = train_one_method(name, schedule, trainloader, testloader)
        results[name] = result

    # ---- Summary ----
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)

    header = f"{'Method':<40} {'Best':>6} {'80%':>5} {'85%':>5} {'90%':>5} {'92%':>5} {'95%':>5} {'Switch':>7}"
    print(header)
    print("-" * 80)
    for name, r in results.items():
        m = r["milestones"]
        sw = f"ep{r['switch_epoch']}" if r["switch_epoch"] is not None else "-"
        vals = [str(m.get(t, "-") or "-") for t in [80, 85, 90, 92, 95]]
        print(f"{name:<40} {r['best_acc']:>5.2f}% {vals[0]:>5} {vals[1]:>5} {vals[2]:>5} {vals[3]:>5} {vals[4]:>5} {sw:>7}")

    # Save full log
    output = {name: {
        "best_acc": r["best_acc"],
        "milestones": r["milestones"],
        "switch_epoch": r["switch_epoch"],
        "total_time": r["total_time"],
        "log": r["log"],
    } for name, r in results.items()}

    with open("hybrid_experiment_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\nFull results saved to hybrid_experiment_results.json")


if __name__ == "__main__":
    main()
