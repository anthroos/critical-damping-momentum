"""
BS-01 final aggregation across all 5 seeds (both output generations).

Gen A (4 methods: Baseline/Physics/1cycle/Hybrid-90, 'milestones' dict):
    seeds 123, 456  -> output_seed{N}/[bs01_results/]bs01_seed_{N}.json
Gen B (5 methods: baseline/physics/1cycle/nesterov/heavyball095, 'epoch_90'):
    seeds 42, 789, 1337 -> output_seed{N}/bs01_results/bs01_seed_{N}_results.json
    (per-method *_history.json holds full test_acc curves -> milestones recomputed)

Core comparison (n=5, all seeds): baseline vs physics vs 1cycle.
Extras reported at their own n: Hybrid-90 (n=2), Nesterov/HeavyBall (n=3).

Outputs (in this dir): bs01_aggregated.json, bs01_table.md, bs01_stats.txt
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
THRESHOLDS = [80, 85, 90, 92, 95]


def milestones_from_curve(test_acc):
    out = {}
    for th in THRESHOLDS:
        out[str(th)] = next((i + 1 for i, a in enumerate(test_acc) if a >= th), None)
    return out


def load_gen_a(seed):
    for p in (HERE / f"output_seed{seed}" / "bs01_results" / f"bs01_seed_{seed}.json",
              HERE / f"output_seed{seed}" / f"bs01_seed_{seed}.json"):
        if p.exists():
            d = json.load(open(p))
            runs = {}
            for name, r in d.items():
                runs[name.lower().replace("-", "")] = {
                    "best_acc": r["best_acc"],
                    # gen-A logs are 0-indexed (epoch field from range(EPOCHS));
                    # +1 converts to the 1-indexed convention used by gen-B files
                    "milestones": {str(k): (v + 1 if v is not None else None)
                                   for k, v in r["milestones"].items()},
                }
            return runs
    raise FileNotFoundError(seed)


def load_gen_b(seed):
    base = HERE / f"output_seed{seed}" / "bs01_results"
    runs = {}
    for r in json.load(open(base / f"bs01_seed_{seed}_results.json"))["results"]:
        m = r["method"]
        hist = json.load(open(base / f"bs01_seed_{seed}_{m}_history.json"))
        curve = (hist["test_acc"] if isinstance(hist, dict)
                 else [e["test_acc"] for e in hist])
        runs[m] = {"best_acc": r["best_acc"],
                   "milestones": milestones_from_curve(curve)}
    return runs


def main():
    data = {}  # seed -> method -> {best_acc, milestones}
    for s in (123, 456):
        data[s] = load_gen_a(s)
    for s in (42, 789, 1337):
        data[s] = load_gen_b(s)

    seeds = sorted(data)
    core = ["baseline", "physics", "1cycle"]

    # --- per-seed table ---
    lines = ["# BS-01 aggregated (5 seeds)\n",
             "| Seed | Method | Best Acc | ep→80 | ep→85 | ep→90 | ep→92 | ep→95 |",
             "|------|--------|----------|-------|-------|-------|-------|-------|"]
    for s in seeds:
        for m, r in sorted(data[s].items()):
            ms = r["milestones"]
            row = [str(ms.get(str(t)) or "—") for t in THRESHOLDS]
            lines.append(f"| {s} | {m} | {r['best_acc']:.2f}% | " + " | ".join(row) + " |")

    # --- core aggregate, n=5 ---
    agg = {}
    for m in core:
        best = np.array([data[s][m]["best_acc"] for s in seeds])
        e90 = np.array([data[s][m]["milestones"]["90"] for s in seeds], dtype=float)
        agg[m] = {"best_acc": best.tolist(), "epoch_90": e90.tolist(),
                  "best_mean": best.mean(), "best_std": best.std(ddof=1),
                  "e90_mean": e90.mean(), "e90_std": e90.std(ddof=1)}

    speedups = np.array(agg["baseline"]["epoch_90"]) / np.array(agg["physics"]["epoch_90"])

    lines += ["", "## Core methods, n=5 (mean ± std)", "",
              "| Method | Best Acc | Epochs→90% |", "|---|---|---|"]
    for m in core:
        a = agg[m]
        lines.append(f"| {m} | {a['best_mean']:.2f} ± {a['best_std']:.2f}% "
                     f"| {a['e90_mean']:.1f} ± {a['e90_std']:.1f} |")
    lines += ["", f"**Physics speedup to 90% per seed:** "
              + ", ".join(f"{s:.2f}×" for s in speedups)
              + f" → mean **{speedups.mean():.2f}×** (min {speedups.min():.2f}×)"]

    # --- extras at their own n ---
    lines += ["", "## Extras (partial seeds)", ""]
    for m in ("hybrid90", "nesterov", "heavyball095"):
        ss = [s for s in seeds if m in data[s]]
        if not ss:
            continue
        best = [data[s][m]["best_acc"] for s in ss]
        e90 = [data[s][m]["milestones"]["90"] for s in ss]
        lines.append(f"- **{m}** (n={len(ss)}, seeds {ss}): best "
                     + ", ".join(f"{b:.2f}%" for b in best)
                     + "; ep→90: " + ", ".join(str(e) for e in e90))

    # --- stats ---
    rep = ["BS-01 statistics (n=5 seeds, paired by seed)", "=" * 48]
    b90 = np.array(agg["baseline"]["epoch_90"])
    p90 = np.array(agg["physics"]["epoch_90"])
    c90 = np.array(agg["1cycle"]["epoch_90"])

    fr = stats.friedmanchisquare(b90, p90, c90)
    rep.append(f"Friedman (epochs→90, 3 methods): chi2={fr.statistic:.3f} p={fr.pvalue:.4f}")
    w = stats.wilcoxon(b90, p90, alternative="greater")
    rep.append(f"Wilcoxon paired baseline>physics (epochs→90): W={w.statistic} p={w.pvalue:.4f}"
               f"  [n=5 exact floor p=0.03125]")
    t = stats.ttest_rel(b90, p90, alternative="greater")
    rep.append(f"Paired t-test baseline>physics (epochs→90): t={t.statistic:.3f} p={t.pvalue:.5f}")

    ba = np.array(agg["baseline"]["best_acc"])
    pa = np.array(agg["physics"]["best_acc"])
    t2 = stats.ttest_rel(ba, pa)
    rep.append(f"Paired t-test best_acc baseline vs physics: t={t2.statistic:.3f} p={t2.pvalue:.4f}"
               f"  (Δ={ba.mean()-pa.mean():+.2f} pp)")
    rep.append("")
    rep.append(f"Physics reaches 90% before baseline in {int((p90 < b90).sum())}/5 seeds.")
    rep.append(f"Physics best_acc below baseline in {int((pa < ba).sum())}/5 seeds "
               f"(plateau effect, motivates Hybrid).")

    (HERE / "bs01_aggregated.json").write_text(json.dumps(
        {"seeds": seeds, "core": agg, "speedups": speedups.tolist(),
         "raw": {str(s): data[s] for s in seeds}}, indent=1))
    (HERE / "bs01_table.md").write_text("\n".join(lines) + "\n")
    (HERE / "bs01_stats.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(lines))
    print()
    print("\n".join(rep))


if __name__ == "__main__":
    main()
