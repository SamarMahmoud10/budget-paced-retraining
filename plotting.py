"""Shared plotting helpers for summary_results.py and trace_policy.py (matplotlib)."""
import os
import numpy as np
import matplotlib
INK, MUTED, GRID, HI, BASE, NEVER = "#191919", "#666666", "#e6e6e6", "#f47230", "#257de0", "#b8b8b8"
NAMES = {"never": "Never", "random": "Random", "periodic": "Periodic", "adwin": "ADWIN", "drift": "Drift",
         "paced-drift": "Paced drift", "perf": "Perf.", "paced-perf": "Paced perf.", "rccda": "RCCDA-style"}


def _plt(show):
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.edgecolor": GRID})
    return plt


def finish(plt, fig, path, show):
    """Always save a PNG; also open a window when a display is available and show=True."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    print(f"figure saved: {path}")
    if show and "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)


def _boot_ci(vals, n=2000, seed=0):
    """95% bootstrap CI of the mean over independent units (segments/streams)."""
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, float)
    means = rng.choice(vals, (n, len(vals))).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main_results(runs, path="figures/main_results.png", show=True):
    """Presentation chart: mean regret per policy, with 95% bootstrap CI over segments."""
    plt = _plt(show)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.2), gridspec_kw={"width_ratios": [1.5, 1]})
    for ax, (title, g) in zip(axes, (("Real streams (15 segments)", runs[runs.dataset != "synthetic"]),
                                      ("Synthetic streams (30 streams)", runs[runs.dataset == "synthetic"]))):
        per_seg = g.groupby(["policy", "segment"]).regret.mean().unstack("policy")
        m = per_seg.mean().sort_values(ascending=False)
        ci = {p: _boot_ci(per_seg[p].values) for p in m.index}
        cols = [HI if p == "paced-drift" else NEVER if p == "never" else BASE for p in m.index]
        y = np.arange(len(m))
        ax.barh(y, m.values, color=cols, height=0.62, zorder=2)
        lo = np.array([m[p] - ci[p][0] for p in m.index]); hi = np.array([ci[p][1] - m[p] for p in m.index])
        ax.errorbar(m.values, y, xerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1.6, capsize=4, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels([NAMES[p] for p in m.index])
        top = max(ci[p][1] for p in m.index)
        for i, p in enumerate(m.index):
            ax.text(ci[p][1] + top * 0.02, i, f"{m[p]:.2f}", va="center", fontsize=15, fontweight="bold")
        ax.set_title(title, fontsize=18, loc="left", pad=14)
        ax.set_xlim(0, top * 1.16)
        ax.tick_params(axis="y", labelsize=15, length=0); ax.tick_params(axis="x", labelsize=12, colors=MUTED)
        ax.xaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        ax.set_xlabel("Mean regret vs. exact oracle (pp, lower is better)", fontsize=13, color=MUTED)
    fig.suptitle("Main setting: paced drift has the lowest mean regret on real data, but not robustly or significantly",
                 x=0.01, ha="left", fontsize=20, fontweight="bold")
    fig.text(0.01, 0.012, "Orange = paced drift (our budget-aware trigger). Grey = never retrain. "
             "Black whiskers = 95% bootstrap CI. Main setting (window 3, boosting); the ranking changes under other windows and learners.",
             fontsize=12, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    finish(plt, fig, path, show)


def difference(path="figures/paced_vs_unpaced.png", show=True, comp_path="results/comparisons.csv"):
    """Presentation chart: paired differences in regret (pp) with 95% CI. Left of zero = first policy better."""
    import pandas as pd
    plt = _plt(show)
    c = pd.read_csv(comp_path)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), sharex=False)
    for ax, (grp, title) in zip(axes, (("real", "Real streams (15 segments)"),
                                       ("synthetic", "Synthetic streams (30 streams)"))):
        d = c[c.group == grp].iloc[::-1].reset_index(drop=True)
        lim = max(abs(d.lo.min()), abs(d.hi.max())) * 1.25
        ax.axvspan(-lim, 0, color="#fdeee6", zorder=0); ax.axvspan(0, lim, color="#f3f3f3", zorder=0)
        ax.axvline(0, color=INK, lw=1.6, zorder=1)
        for i, r in d.iterrows():
            sig = r.lo > 0 or r.hi < 0
            col = HI if sig else (HI if r.a.startswith("paced") else BASE)
            ax.plot([r.lo, r.hi], [i, i], color=col, lw=3.2, solid_capstyle="round", zorder=2)
            ax.plot(r["diff"], i, "o", ms=13, color=col, mec="white", mew=1.8, zorder=3)
            ax.text(lim * 0.98, i + 0.28, f"{r['diff']:+.2f}  [{r.lo:+.2f}, {r.hi:+.2f}]", ha="right",
                    fontsize=11, color=MUTED)
        ax.set_yticks(range(len(d)))
        ax.set_yticklabels([f"{NAMES[a]} vs {NAMES[b]}" for a, b in zip(d.a, d.b)], fontsize=14)
        ax.set_xlim(-lim, lim); ax.set_ylim(-0.6, len(d) - 0.35)
        ax.text(-lim * 0.97, -0.5, "first policy better", fontsize=12, color=HI, fontweight="bold", va="bottom")
        ax.text(lim * 0.97, -0.5, "second policy better", fontsize=12, color=MUTED, fontweight="bold", va="bottom", ha="right")
        ax.set_title(title, fontsize=18, loc="left", pad=12)
        ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", labelsize=12, colors=MUTED)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        ax.set_xlabel("Difference in mean regret (pp)", fontsize=13, color=MUTED)
    fig.suptitle("Pacing helps slightly on average, but no difference is significant after Holm correction",
                 x=0.01, ha="left", fontsize=20, fontweight="bold")
    fig.text(0.01, 0.012, "Dot = mean paired difference, line = 95% CI (paired over segments). "
             "Orange = comparison involves a paced policy. Label: difference [CI]. Source: results/comparisons.csv.", fontsize=12, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    finish(plt, fig, path, show)


def trace(info, path, show=True):
    """info: dict from trace_policy.collect()."""
    plt = _plt(show)
    pol, K, D = info["policy"], info["K"], info["D"]
    two = info["bottom"] is not None
    fig, axes = plt.subplots(2 if two else 1, 1, figsize=(13, 8 if two else 5.2), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]} if two else None)
    top = axes[0] if two else axes
    col = HI if pol.startswith("paced") else BASE
    b = info["batches"]
    for ax in (axes if two else [axes]):
        for c in info["changes"]:
            ax.axvline(c, color=GRID, lw=2.5, zorder=0)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=11, colors=MUTED)
    top.plot(b, info["oracle_acc"], color=INK, lw=1.8, ls=(0, (5, 3)), label=f"Oracle {info['oracle_mean']:.3f}")
    top.plot(b, info["acc"], color=col, lw=2.6, label=f"{NAMES[pol]} {info['mean']:.3f}")
    for i, t in enumerate(info["times"], 1):
        top.plot(t, 0.5, marker="^", ms=13, color=col, mec="white", mew=1.5, clip_on=False, zorder=5)
        top.text(t, 0.525, f"{i}/{K}", ha="center", fontsize=10, color=INK, fontweight="bold")
    for t in info["oracle_times"]:
        top.plot(t, 0.5, marker="v", ms=10, color=INK, mec="white", mew=1.2, clip_on=False, zorder=4)
    for c in info["changes"]:
        top.text(c, 0.955, " drift", fontsize=11, color=MUTED, va="top")
    top.set_ylim(0.5, 0.96); top.set_ylabel("Accuracy of the serving model", fontsize=11, color=MUTED)
    top.legend(loc="lower right", fontsize=11, frameon=False, title="Mean accuracy", title_fontsize=10)
    top.set_title(f"{info['name']}  |  {NAMES[pol]}, K={K}, D={D}  |  retrains at {info['times']}  |  "
                  f"regret {info['regret']:.2f} pp", fontsize=13, loc="left", fontweight="bold", pad=10)
    if two:
        bt = info["bottom"]; ax = axes[1]
        ax.plot(bt["t"], bt["signal"], color=INK, lw=1.8, label=bt["signal_name"])
        ax.step(bt["t"], bt["thr"], where="post", color=HI, lw=2.2, label=bt["thr_name"])
        for t in info["times"]:
            ax.axvline(t, color=col, lw=1.2, alpha=0.7, ls=":")
        ax.set_ylabel(bt["ylabel"], fontsize=11, color=MUTED); ax.set_ylim(bottom=0)
        ax.legend(loc="upper left", fontsize=11, frameon=False, ncol=2)
        ax.set_title("Why it fires: a retrain is requested when the signal crosses the threshold "
                     "(and budget is left and no retrain is pending)", fontsize=11, loc="left", color=MUTED)
        ax.set_xlabel("Batch", fontsize=11, color=MUTED)
    else:
        top.set_xlabel("Batch", fontsize=11, color=MUTED)
    fig.text(0.01, 0.005, "Triangles up = this policy's retrain requests (n/K). Triangles down = oracle's. "
             "Vertical lines = concept changes. One stream is a demo, not the paper's result.", fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    finish(plt, fig, path, show)