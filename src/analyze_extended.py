"""Summaries of the extended (more realistic) experiments: label delay, more drift types, more real data.
Reads results/extended/runs.csv and writes results/extended/*.csv and figures/extended_*.png.
Usage: python -m src.analyze_extended [--no-show]"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RES = os.path.join(os.path.dirname(__file__), "..", "results", "extended")
FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
ACTIVE = ["periodic", "adwin", "drift", "perf", "paced-drift", "paced-perf", "rccda"]
PACED = ["paced-drift", "paced-perf"]
NAMES = {"never": "Never", "random": "Random", "periodic": "Periodic", "adwin": "ADWIN", "drift": "Drift",
         "paced-drift": "Paced drift", "perf": "Perf.", "paced-perf": "Paced perf.", "rccda": "RCCDA-style"}


def boot_ci(d, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    return np.percentile(rng.choice(d, (n, len(d))).mean(axis=1), [2.5, 97.5])


def load():
    runs = pd.read_csv(os.path.join(RES, "runs.csv"))
    runs["group"] = np.where(runs.dataset == "synthetic", "synthetic", "real")
    runs["regime"] = np.where(runs.dataset == "synthetic", runs.segment.str.split("-").str[1], runs.dataset)
    return runs


def per_segment(runs):
    """One number per (label delay, segment, policy): regret averaged over K and D."""
    return (runs.groupby(["label_delay", "group", "regime", "segment", "policy"]).regret.mean()
            .unstack("policy").reset_index())


def paired(seg):
    rows = []
    for (L, g), d in seg.groupby(["label_delay", "group"]):
        for p in PACED:
            diff = (d[p] - d["periodic"]).to_numpy()
            lo, hi = boot_ci(diff)
            try:
                pv = wilcoxon(diff).pvalue
            except ValueError:
                pv = 1.0
            rows.append(dict(label_delay=L, group=g, paced=p, n=len(diff), mean_diff=diff.mean(), lo=lo, hi=hi,
                             paced_better=int((diff < 0).sum()), periodic_better=int((diff > 0).sum()), p=pv))
    out = pd.DataFrame(rows)
    m = len(out)                                   # Holm over all comparisons in this table
    order = out.p.argsort().to_numpy()
    holm = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, out.p.iloc[i] * (m - rank)))
        holm[i] = run
    out["p_holm"] = holm
    return out


def main():
    show = "--no-show" not in sys.argv
    runs = load()
    seg = per_segment(runs)
    os.makedirs(FIG, exist_ok=True)

    # 1) mean regret and ranking per group and label delay
    mean = seg.groupby(["label_delay", "group"])[["never", "random"] + ACTIVE].mean()
    mean.round(3).to_csv(os.path.join(RES, "summary_mean_regret.csv"))
    ranks = mean[ACTIVE].rank(axis=1)
    print("\n=== mean regret (pp), extended runs ===")
    print(mean.round(2).to_string())
    print("\n=== rank among the 7 active policies (1 = best) ===")
    print(ranks.astype(int).to_string())

    # 2) per-regime winners
    reg = seg.groupby(["label_delay", "group", "regime"])[["never"] + ACTIVE].mean()
    reg["best"] = reg[ACTIVE].idxmin(axis=1)
    reg["periodic_rank"] = reg[ACTIVE].rank(axis=1)["periodic"].astype(int)
    reg["paced_drift_rank"] = reg[ACTIVE].rank(axis=1)["paced-drift"].astype(int)
    reg.round(3).to_csv(os.path.join(RES, "summary_by_regime.csv"))
    print("\n=== best active policy per regime and label delay ===")
    print(reg[["best", "periodic_rank", "paced_drift_rank"]].to_string())

    # 3) paired comparison: paced budget vs periodic
    pc = paired(seg)
    pc.round(4).to_csv(os.path.join(RES, "paced_vs_periodic.csv"), index=False)
    print("\n=== paced minus periodic (negative = paced better), mean over segments ===")
    print(pc.round(3).to_string(index=False))

    # 4) which policy wins how often at the segment level (K and D averaged)
    wins = seg.assign(best=seg[ACTIVE].idxmin(axis=1)).groupby(["label_delay", "group", "best"]).size().unstack(fill_value=0)
    wins.to_csv(os.path.join(RES, "segment_wins.csv"))
    print("\n=== number of segments each policy wins ===")
    print(wins.to_string())

    make_figure(pc, mean, show)


def make_figure(pc, mean, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED, GRID, HI, BASE = "#191919", "#666666", "#e6e6e6", "#f47230", "#257de0"
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), sharex=True)
    for ax, g, title in zip(axes, ("real", "synthetic"), ("Real streams (31 segments)", "Synthetic streams (50 streams)")):
        d = pc[pc.group == g]
        labels, y = [], 0
        for L in sorted(d.label_delay.unique()):
            for p, col in zip(PACED, (HI, BASE)):
                r = d[(d.label_delay == L) & (d.paced == p)].iloc[0]
                ax.plot([r.lo, r.hi], [y, y], color=col, lw=3, solid_capstyle="round", zorder=2)
                ax.plot(r.mean_diff, y, "o", color=col, ms=10, mec="white", mew=2, zorder=3)
                ax.text(1.9, y, f"{r.mean_diff:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]", va="center", fontsize=11, color=INK)
                labels.append(f"{NAMES[p]}, label delay {L}")
                y += 1
            y += 0.4
        ax.set_yticks([i for i, _ in enumerate(labels)][:0])
        ys = []
        y = 0
        for L in sorted(d.label_delay.unique()):
            for _ in PACED:
                ys.append(y); y += 1
            y += 0.4
        ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=12)
        ax.axvline(0, color=INK, lw=1.2)
        ax.set_title(title, fontsize=15, loc="left")
        ax.xaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Paced minus periodic, mean regret (pp)  |  left of 0: paced better", fontsize=12, color=MUTED)
        ax.invert_yaxis()
    axes[0].set_xlim(-2.2, 5.2)
    fig.suptitle("Budget pacing vs. periodic retraining under more realistic conditions", x=0.01, ha="left",
                 fontsize=19, fontweight="bold")
    fig.text(0.01, 0.01, "Dot = mean paired difference over segments, line = 95% bootstrap CI. "
             "Source: results/extended/paced_vs_periodic.csv.", fontsize=11, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    path = os.path.join(FIG, "extended_paced_vs_periodic.png")
    fig.savefig(path, dpi=150, facecolor="white")
    print("figure saved:", path)
    if show:
        plt.show()


if __name__ == "__main__":
    main()
