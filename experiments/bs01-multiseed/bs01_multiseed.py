#!/usr/bin/env python3
"""
BS-01: Multi-Seed Validation for Beta-Scheduling Paper
=======================================================
5 seeds × 5 methods × 200 epochs on ResNet-18/CIFAR-10.
Produces mean±std tables, Kruskal-Wallis + pairwise tests.

Target: Kaggle P100 GPU, ~10h total.
Fallback: run CORE_ONLY=True for 3 methods (~6h).

Seeds: [42, 123, 456, 789, 1337]
Methods: Baseline, Physics, 1cycle, Hybrid-90, Hybrid-ep52
"""

import math, time, json, os, sys, subprocess

# CELL 1: Fix Kaggle GPU compatibility BEFORE importing torch
# P100 (SM 6.0) needs PyTorch with SM 6.0 kernels. Kaggle's pre-installed build may lack them.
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
    print("\nUninstalling old PyTorch and installing with SM 6.0 support...")
    # Force uninstall first to avoid pip skipping reinstall
    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', 'torch', 'torchvision', 'torchaudio'],
                   capture_output=True)
    # Install from official PyTorch with CUDA 12.1 (supports SM 5.0+)
    subprocess.check_call([sys.executable, '-m', 'pip', 'install',
        'torch', 'torchvision',
        '--index-url', 'https://download.pytorch.org/whl/cu121',
        '--no-cache-dir'])
    # Verify
    _result2 = subprocess.run([sys.executable, '-c', _test_code], capture_output=True, text=True, timeout=120)
    print(_result2.stdout)
    if 'BATCH_NORM_OK' not in _result2.stdout:
        print(f"STILL FAILED:\n{_result2.stderr[-500:]}")
        # Last resort: try building from source index (default pip, not pytorch index)
        subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', 'torch', 'torchvision'],
                       capture_output=True)
        subprocess.check_call([sys.executable, '-m', 'pip', 'install',
            'torch', 'torchvision', '--no-cache-dir'])
        _result3 = subprocess.run([sys.executable, '-c', _test_code], capture_output=True, text=True, timeout=120)
        print(_result3.stdout)
        if 'BATCH_NORM_OK' not in _result3.stdout:
            print(f"ALL ATTEMPTS FAILED:\n{_result3.stderr[-500:]}")
            print("Falling back to CPU (will be slow)")
# END CELL 1

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from collections import OrderedDict

# ============================================================
# Config
# ============================================================
SEEDS = [42, 123, 456, 789, 1337]
EPOCHS = 200
BATCH_SIZE = 128
LR_MAX = 0.1
LR_MIN = 1e-4
WEIGHT_DECAY = 5e-4
MU_CLAMP_LO = 0.5
MU_CLAMP_HI = 0.99
CORE_ONLY = False  # True = only Baseline/Physics/1cycle (saves ~4h)
OUTPUT_DIR = "bs01_results"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
print(f"Seeds: {SEEDS}")
print(f"Core only: {CORE_ONLY}")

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
# Momentum schedules
# ============================================================
def cosine_lr(epoch):
    return LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1 + math.cos(math.pi * epoch / (EPOCHS - 1)))

def physics_momentum(lr):
    return max(MU_CLAMP_LO, min(MU_CLAMP_HI, 1.0 - 2.0 * math.sqrt(lr)))

def onecycle_momentum(epoch):
    if epoch < EPOCHS // 2:
        return 0.95 - (0.10 * epoch / (EPOCHS // 2 - 1))
    return 0.85 + (0.10 * (epoch - EPOCHS // 2) / (EPOCHS // 2 - 1))


class MomentumSchedule:
    def __init__(self, method, switch_epoch=None, switch_acc=None):
        self.method = method
        self.switch_epoch = switch_epoch
        self.switch_acc = switch_acc
        self.switched = False
        self.switch_at_epoch = None

    def get_momentum(self, epoch, lr, current_acc=None):
        if not self.switched:
            if self.switch_epoch is not None and epoch >= self.switch_epoch:
                self.switched = True
                self.switch_at_epoch = epoch
            elif self.switch_acc is not None and current_acc is not None and current_acc >= self.switch_acc:
                self.switched = True
                self.switch_at_epoch = epoch

        if self.switched:
            return 0.9

        if self.method == "baseline":
            return 0.9
        elif self.method == "physics":
            return physics_momentum(lr)
        elif self.method == "1cycle":
            return onecycle_momentum(epoch)
        elif self.method == "hybrid":
            return physics_momentum(lr)
        else:
            raise ValueError(f"Unknown method: {self.method}")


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


def train_one_run(method_name, schedule, seed, trainloader, testloader):
    set_seed(seed)
    model = resnet18_cifar10().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    lr0 = cosine_lr(0)
    mu0 = schedule.get_momentum(0, lr0)
    optimizer = optim.SGD(model.parameters(), lr=lr0, momentum=mu0, weight_decay=WEIGHT_DECAY)

    log = []
    best_acc = 0.0
    t_start = time.time()

    for epoch in range(EPOCHS):
        lr = cosine_lr(epoch)
        last_acc = log[-1]["test_acc"] if log else 0.0
        mu = schedule.get_momentum(epoch, lr, current_acc=last_acc)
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
        log.append({"epoch": epoch, "lr": lr, "momentum": mu,
                     "train_loss": round(avg_loss, 5), "test_acc": round(test_acc, 2), "best_acc": round(best_acc, 2)})

        if epoch % 50 == 0 or epoch == EPOCHS - 1:
            elapsed = time.time() - t_start
            print(f"  [seed={seed}] Epoch {epoch:3d} | Acc={test_acc:.2f}% | Best={best_acc:.2f}% | {elapsed:.0f}s")

    total_time = time.time() - t_start
    milestones = {}
    for t in [80, 85, 90, 92, 95]:
        for e in log:
            if e["test_acc"] >= t:
                milestones[t] = e["epoch"]
                break
        else:
            milestones[t] = None

    return {"method": method_name, "seed": seed, "best_acc": best_acc,
            "total_time": round(total_time, 1), "milestones": milestones,
            "switch_epoch": schedule.switch_at_epoch, "log": log}


def make_schedule(method_key):
    """Create fresh MomentumSchedule for a method key."""
    if method_key == "baseline":
        return MomentumSchedule("baseline")
    elif method_key == "physics":
        return MomentumSchedule("physics")
    elif method_key == "1cycle":
        return MomentumSchedule("1cycle")
    elif method_key == "hybrid-90":
        return MomentumSchedule("hybrid", switch_acc=90.0)
    elif method_key == "hybrid-ep52":
        return MomentumSchedule("hybrid", switch_epoch=52)


# ============================================================
# Statistical analysis
# ============================================================
def analyze(all_results):
    """Compute mean±std and statistical tests across seeds."""
    import numpy as np

    methods = list(all_results.keys())
    n_seeds = len(SEEDS)

    print("\n" + "=" * 90)
    print("MULTI-SEED RESULTS (mean ± std)")
    print("=" * 90)

    header = f"{'Method':<30} {'Best Acc':>12} {'→80%':>8} {'→85%':>8} {'→90%':>8} {'→92%':>8} {'→95%':>8}"
    print(header)
    print("-" * 90)

    summary = {}
    for m in methods:
        runs = all_results[m]
        accs = np.array([r["best_acc"] for r in runs])
        ms = {t: [] for t in [80, 85, 90, 92, 95]}
        for r in runs:
            for t in ms:
                v = r["milestones"].get(str(t)) if isinstance(r["milestones"].get(str(t)), int) else r["milestones"].get(t)
                if v is not None:
                    ms[t].append(v)

        acc_str = f"{accs.mean():.2f}±{accs.std():.2f}"
        ms_strs = []
        for t in [80, 85, 90, 92, 95]:
            if len(ms[t]) == n_seeds:
                arr = np.array(ms[t])
                ms_strs.append(f"{arr.mean():.0f}±{arr.std():.0f}")
            elif len(ms[t]) > 0:
                arr = np.array(ms[t])
                ms_strs.append(f"{arr.mean():.0f}±{arr.std():.0f}*")
            else:
                ms_strs.append("-")

        print(f"{m:<30} {acc_str:>12} {'':>1}{'':>1}".rstrip() +
              "".join(f" {s:>7}" for s in ms_strs))

        summary[m] = {
            "best_acc_mean": round(float(accs.mean()), 3),
            "best_acc_std": round(float(accs.std()), 3),
            "best_acc_all": [float(a) for a in accs],
            "milestones_mean": {str(t): round(float(np.mean(ms[t])), 1) if ms[t] else None for t in [80, 85, 90, 92, 95]},
            "milestones_std": {str(t): round(float(np.std(ms[t])), 1) if ms[t] else None for t in [80, 85, 90, 92, 95]},
        }

    # Kruskal-Wallis test on best accuracies
    print("\n--- Statistical Tests ---")
    try:
        from scipy import stats
        acc_groups = [np.array([r["best_acc"] for r in all_results[m]]) for m in methods]
        H, p_kw = stats.kruskal(*acc_groups)
        print(f"Kruskal-Wallis (best acc): H={H:.3f}, p={p_kw:.4f} {'***' if p_kw<0.001 else '**' if p_kw<0.01 else '*' if p_kw<0.05 else 'ns'}")
        summary["kruskal_wallis"] = {"H": round(float(H), 4), "p": round(float(p_kw), 6)}

        # Pairwise Mann-Whitney for Physics vs each
        physics_accs = np.array([r["best_acc"] for r in all_results["Physics"]])
        print("\nPairwise Mann-Whitney U (Physics vs each):")
        pairwise = {}
        for m in methods:
            if m == "Physics":
                continue
            other = np.array([r["best_acc"] for r in all_results[m]])
            U, p_mw = stats.mannwhitneyu(physics_accs, other, alternative='two-sided')
            sig = '***' if p_mw < 0.001 else '**' if p_mw < 0.01 else '*' if p_mw < 0.05 else 'ns'
            print(f"  Physics vs {m:<25}: U={U:.1f}, p={p_mw:.4f} {sig}")
            pairwise[m] = {"U": round(float(U), 2), "p": round(float(p_mw), 6)}
        summary["pairwise_physics"] = pairwise

        # Convergence speed: epochs to 90% — Mann-Whitney
        print("\nPairwise Mann-Whitney U (epochs to 90%, Physics vs each):")
        physics_90 = [r["milestones"].get(90) or r["milestones"].get("90") for r in all_results["Physics"]]
        physics_90 = np.array([x for x in physics_90 if x is not None])
        if len(physics_90) > 0:
            conv_pairwise = {}
            for m in methods:
                if m == "Physics":
                    continue
                other_90 = [r["milestones"].get(90) or r["milestones"].get("90") for r in all_results[m]]
                other_90 = np.array([x for x in other_90 if x is not None])
                if len(other_90) > 0:
                    U, p_mw = stats.mannwhitneyu(physics_90, other_90, alternative='two-sided')
                    sig = '***' if p_mw < 0.001 else '**' if p_mw < 0.01 else '*' if p_mw < 0.05 else 'ns'
                    print(f"  Physics vs {m:<25}: U={U:.1f}, p={p_mw:.4f} {sig}")
                    conv_pairwise[m] = {"U": round(float(U), 2), "p": round(float(p_mw), 6)}
            summary["pairwise_convergence_90"] = conv_pairwise
    except ImportError:
        print("scipy not available — skipping statistical tests")
        print("Install: pip install scipy")

    return summary


# ============================================================
# Main
# ============================================================
def main():
    trainloader, testloader = get_data()

    method_keys = ["baseline", "physics", "1cycle"]
    method_names = {"baseline": "Baseline", "physics": "Physics", "1cycle": "1cycle"}
    if not CORE_ONLY:
        method_keys += ["hybrid-90", "hybrid-ep52"]
        method_names["hybrid-90"] = "Hybrid-90"
        method_names["hybrid-ep52"] = "Hybrid-ep52"

    # all_results[method_name] = [run_for_seed0, run_for_seed1, ...]
    all_results = {method_names[k]: [] for k in method_keys}

    total_runs = len(SEEDS) * len(method_keys)
    run_i = 0

    for seed in SEEDS:
        for mk in method_keys:
            run_i += 1
            name = method_names[mk]
            schedule = make_schedule(mk)
            print(f"\n>>> Run {run_i}/{total_runs}: {name}, seed={seed}")
            result = train_one_run(name, schedule, seed, trainloader, testloader)
            all_results[name].append(result)

            # Save incremental results after each run (crash recovery)
            with open(os.path.join(OUTPUT_DIR, "results_incremental.json"), "w") as f:
                json.dump({m: [{"seed": r["seed"], "best_acc": r["best_acc"],
                                "milestones": r["milestones"], "total_time": r["total_time"],
                                "switch_epoch": r["switch_epoch"]}
                               for r in runs] for m, runs in all_results.items()}, f, indent=2)

    # Full results with per-epoch logs
    with open(os.path.join(OUTPUT_DIR, "results_full.json"), "w") as f:
        json.dump({m: [r for r in runs] for m, runs in all_results.items()}, f, indent=2)

    # Statistical analysis
    summary = analyze(all_results)

    # Save summary
    with open(os.path.join(OUTPUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to {OUTPUT_DIR}/")
    print(f"  results_full.json — per-epoch logs for all {total_runs} runs")
    print(f"  results_incremental.json — compact results (crash-safe)")
    print(f"  summary.json — mean±std + statistical tests")


if __name__ == "__main__":
    main()
