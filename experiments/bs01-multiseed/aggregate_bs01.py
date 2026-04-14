"""
Aggregate BS-01 multi-seed results.

Reads per-seed summary.json files from bs01_results/seed_<N>/, combines them,
runs stats, and emits:
  - aggregated.json        (raw combined numbers, machine-readable)
  - aggregated_table.md    (human table for RESULTS.md)
  - comparison_errorbars.png (plot: mean ± std bars for best_acc and epoch@90)
  - stats_report.txt       (Kruskal-Wallis + pairwise Mann-Whitney U tests)

Usage:
    python aggregate_bs01.py --input-dir bs01_results --output-dir .
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

SEEDS = [42, 123, 456, 789, 1337]


def load_per_seed(input_dir: Path):
    runs = []
    missing = []
    for seed in SEEDS:
        path = input_dir / f"seed_{seed}" / "summary.json"
        if not path.exists():
            missing.append(seed)
            continue
        with open(path) as f:
            data = json.load(f)
        for method, stats_d in data.items():
            for acc, milestone_ep in zip(
                stats_d.get("best_acc_all", []),
                stats_d.get("epoch_at_90_all", [None] * len(stats_d.get("best_acc_all", []))),
            ):
                runs.append({
                    "method": method,
                    "seed": seed,
                    "best_acc": acc,
                    "epoch_at_90": milestone_ep,
                })
    return runs, missing


def load_per_run(input_dir: Path):
    """Fallback: read results_full.json which contains per-run dicts."""
    runs = []
    for seed in SEEDS:
        path = input_dir / f"seed_{seed}" / "results_full.json"
        if not path.exists():
            path = input_dir / f"seed_{seed}" / "results_incremental.json"
        if not path.exists():
            continue
        with open(path) as f:
            data = json.load(f)
        for run in data:
            milestones = run.get("milestones", {})
            ep90 = milestones.get(90) or milestones.get("90")
            runs.append({
                "method": run["method"],
                "seed": run["seed"],
                "best_acc": run["best_acc"],
                "epoch_at_90": ep90,
            })
    return runs


def aggregate(runs):
    by_method = {}
    for r in runs:
        by_method.setdefault(r["method"], []).append(r)
    out = {}
    for method, rs in by_method.items():
        accs = np.array([r["best_acc"] for r in rs], dtype=float)
        ep90s = np.array(
            [r["epoch_at_90"] if r["epoch_at_90"] is not None else np.nan for r in rs],
            dtype=float,
        )
        out[method] = {
            "n": len(rs),
            "best_acc_mean": float(np.nanmean(accs)),
            "best_acc_std": float(np.nanstd(accs, ddof=1)) if len(accs) > 1 else 0.0,
            "best_acc_all": accs.tolist(),
            "epoch_at_90_mean": float(np.nanmean(ep90s)),
            "epoch_at_90_std": float(np.nanstd(ep90s, ddof=1)) if np.sum(~np.isnan(ep90s)) > 1 else 0.0,
            "epoch_at_90_all": ep90s.tolist(),
            "seeds": [r["seed"] for r in rs],
        }
    return out


def write_markdown_table(agg, path):
    methods = sorted(agg.keys())
    lines = ["| Method | n | Best Acc (mean ± std) | Epoch → 90% (mean ± std) |",
             "|--------|---|----------------------|---------------------------|"]
    for m in methods:
        a = agg[m]
        acc = f"{a['best_acc_mean']*100:.2f}% ± {a['best_acc_std']*100:.2f}"
        ep = f"{a['epoch_at_90_mean']:.1f} ± {a['epoch_at_90_std']:.1f}"
        lines.append(f"| {m} | {a['n']} | {acc} | {ep} |")
    path.write_text("\n".join(lines) + "\n")


def run_stats(agg):
    report = []
    methods = sorted(agg.keys())
    acc_groups = [np.array(agg[m]["best_acc_all"]) for m in methods]
    ep_groups = [np.array(agg[m]["epoch_at_90_all"]) for m in methods]
    ep_groups = [g[~np.isnan(g)] for g in ep_groups]

    if all(len(g) >= 2 for g in acc_groups):
        h, p = stats.kruskal(*acc_groups)
        report.append(f"Kruskal-Wallis best_acc: H={h:.3f}, p={p:.4f}")
    if all(len(g) >= 2 for g in ep_groups):
        h, p = stats.kruskal(*ep_groups)
        report.append(f"Kruskal-Wallis epoch@90: H={h:.3f}, p={p:.4f}")

    report.append("\nPairwise Mann-Whitney U (best_acc):")
    for i, m1 in enumerate(methods):
        for m2 in methods[i + 1:]:
            a, b = np.array(agg[m1]["best_acc_all"]), np.array(agg[m2]["best_acc_all"])
            if len(a) < 2 or len(b) < 2:
                continue
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            report.append(f"  {m1} vs {m2}: U={u:.1f}, p={p:.4f}")

    report.append("\nPairwise Mann-Whitney U (epoch@90):")
    for i, m1 in enumerate(methods):
        for m2 in methods[i + 1:]:
            a = np.array([x for x in agg[m1]["epoch_at_90_all"] if not np.isnan(x)])
            b = np.array([x for x in agg[m2]["epoch_at_90_all"] if not np.isnan(x)])
            if len(a) < 2 or len(b) < 2:
                continue
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            report.append(f"  {m1} vs {m2}: U={u:.1f}, p={p:.4f}")

    return "\n".join(report)


def plot_errorbars(agg, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    methods = sorted(agg.keys())
    x = np.arange(len(methods))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    accs = [agg[m]["best_acc_mean"] * 100 for m in methods]
    acc_err = [agg[m]["best_acc_std"] * 100 for m in methods]
    ax1.bar(x, accs, yerr=acc_err, capsize=6, color="steelblue")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, rotation=20, ha="right")
    ax1.set_ylabel("Best accuracy (%)")
    ax1.set_title("Final accuracy (mean ± std, 5 seeds)")
    ax1.grid(axis="y", alpha=0.3)

    eps = [agg[m]["epoch_at_90_mean"] for m in methods]
    ep_err = [agg[m]["epoch_at_90_std"] for m in methods]
    ax2.bar(x, eps, yerr=ep_err, capsize=6, color="darkorange")
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, rotation=20, ha="right")
    ax2.set_ylabel("Epoch to reach 90%")
    ax2.set_title("Convergence speed (lower is better)")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="bs01_results")
    ap.add_argument("--output-dir", default=".")
    args = ap.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    runs, missing = load_per_seed(input_dir)
    if not runs:
        runs = load_per_run(input_dir)
        seeds_found = {r["seed"] for r in runs}
        missing = [s for s in SEEDS if s not in seeds_found]
    if missing:
        print(f"WARNING: missing seeds {missing} — aggregating what's available")
    if not runs:
        raise SystemExit(f"No results found under {input_dir}")

    agg = aggregate(runs)

    with open(output_dir / "aggregated.json", "w") as f:
        json.dump({"methods": agg, "missing_seeds": missing}, f, indent=2)

    write_markdown_table(agg, output_dir / "aggregated_table.md")
    (output_dir / "stats_report.txt").write_text(run_stats(agg) + "\n")
    plot_errorbars(agg, output_dir / "comparison_errorbars.png")

    print(f"Wrote: aggregated.json, aggregated_table.md, stats_report.txt, comparison_errorbars.png")
    print(f"Methods: {list(agg.keys())}")


if __name__ == "__main__":
    main()
