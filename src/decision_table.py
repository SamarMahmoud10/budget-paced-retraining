"""Decision table: which retraining policy has the lowest mean regret under which condition.
Built only from existing result files (no new experiments):
  results/extended/runs.csv      drift dynamics, label latency, budget K, deployment delay D, staleness cost
  results/extended/false_alarm_cost.csv   (L = 0, synthetic)
  results/variants/{w5,w10,logreg}, results/runs.csv   data window and learner (main scope, L = 0)
Usage: python -m src.decision_table      writes results/decision_table.csv and results/decision_table.md"""
import os
import numpy as np
import pandas as pd
 
ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
CANDS = ["never", "periodic", "adwin", "drift", "perf", "paced-drift", "paced-perf", "rccda"]
NAMES = {"never": "Never retrain", "periodic": "Periodic", "adwin": "ADWIN", "drift": "Drift",
         "perf": "Perf.", "paced-drift": "Paced drift", "paced-perf": "Paced perf.", "rccda": "RCCDA-style"}
TIE_PP = 0.25          # runner-up closer than this (pp) counts as a tie
 
 
def boot_ci(d, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    return np.percentile(rng.choice(d, (n, len(d))).mean(axis=1), [2.5, 97.5])
 
 
def tag(runs):
    runs = runs[runs.policy.isin(CANDS)].copy()
    syn = runs.dataset == "synthetic"
    runs["group"] = np.where(syn, "synthetic", "real")
    runs["regime"] = np.where(syn, runs.segment.str.split("-").str[1], runs.dataset)
    return runs
 
 
def verdict(runs):
    """Best candidate in a slice. Unit = segment (regret averaged over the other factors in the slice)."""
    seg = runs.groupby(["segment", "policy"]).regret.mean().unstack("policy")[CANDS]
    mean = seg.mean()
    order = mean.sort_values()
    best, second = order.index[0], order.index[1]
    gap = order.iloc[1] - order.iloc[0]
    d = (seg[second] - seg[best]).to_numpy()
    lo, hi = boot_ci(d) if len(d) > 1 else (np.nan, np.nan)
    if gap < TIE_PP:
        call = f"{NAMES[best]} ~ {NAMES[second]}"
    else:
        call = NAMES[best]
    clear = bool(len(d) > 1 and lo > 0)
    periodic_gap = mean["periodic"] - mean["paced-drift"]
    paced_best = min(("paced-drift", "paced-perf"), key=lambda p: mean[p])
    return dict(best=call, best_regret=round(order.iloc[0], 2), runner_up=NAMES[second],
                margin_pp=round(gap, 2), clear=("yes" if clear else "no"), n_units=len(seg),
                periodic_regret=round(mean["periodic"], 2), best_paced=NAMES[paced_best],
                best_paced_regret=round(mean[paced_best], 2),
                paced_minus_periodic=round(mean[paced_best] - mean["periodic"], 2),
                never_regret=round(mean["never"], 2))
 
 
def main():
    ext = tag(pd.read_csv(os.path.join(RES, "extended", "runs.csv")))
    rows = []
    nv = ext[(ext.label_delay == 0) & (ext.policy == "never")].groupby("segment").regret.mean()
    STALE = {}
    for g in ("real", "synthetic"):
        ids = ext[ext.group == g].segment.unique()
        q1, q2 = nv[ids].quantile([1 / 3, 2 / 3])
        parts = {"low": nv[ids] <= q1, "medium": (nv[ids] > q1) & (nv[ids] <= q2), "high": nv[ids] > q2}
        STALE[g] = {f"{k} ({nv[ids][v].min():.1f}-{nv[ids][v].max():.1f} pp)": list(nv[ids][v].index) for k, v in parts.items()}
 
    for L in (0, 2, 4):
        s = ext[ext.label_delay == L]
        # 1. drift dynamics and concept drift (synthetic regimes, then real datasets)
        for r in ["stationary", "virtual", "single", "abrupt", "concept", "frequent", "gradual",
                  "incremental", "seasonal", "recurring"]:
            rows.append(dict(factor="Drift dynamics (synthetic)", level=r, label_delay=L, **verdict(s[s.regime == r])))
        for r in ["electricity", "covertype", "airlines", "weather", "rialto"]:
            rows.append(dict(factor="Real stream", level=r, label_delay=L, **verdict(s[s.regime == r])))
        rows.append(dict(factor="Concept vs. no concept drift", level="no concept drift (stationary, virtual)",
                         label_delay=L, **verdict(s[s.regime.isin(["stationary", "virtual"])])))
        rows.append(dict(factor="Concept vs. no concept drift", level="concept drift (8 other synthetic types)",
                         label_delay=L, **verdict(s[(s.group == "synthetic") & ~s.regime.isin(["stationary", "virtual"])])))
        rows.append(dict(factor="Overall", level="real (31 segments)", label_delay=L, **verdict(s[s.group == "real"])))
        rows.append(dict(factor="Overall", level="synthetic (50 streams)", label_delay=L, **verdict(s[s.group == "synthetic"])))
        # 2. budget K and deployment delay D
        for g in ("real", "synthetic"):
            for K in (2, 4, 8):
                rows.append(dict(factor=f"Budget K ({g})", level=f"K={K}", label_delay=L, **verdict(s[(s.group == g) & (s.K == K)])))
            for D in (0, 1, 2, 4):
                rows.append(dict(factor=f"Deployment delay D ({g})", level=f"D={D}", label_delay=L, **verdict(s[(s.group == g) & (s.D == D)])))
        # 3. cost of staleness: how much a never-retrained model loses against the oracle (tertiles at L = 0,
        #    the same segments are used at every label delay)
        for g in ("real", "synthetic"):
            for name, sel in STALE[g].items():
                rows.append(dict(factor=f"Cost of staleness ({g}, tertiles of never-retrain regret at L=0)",
                                 level=name, label_delay=L, **verdict(s[s.segment.isin(sel)])))
    out = pd.DataFrame(rows)
 
    # 4. data window and learner (main scope, label delay 0)
    extra = []
    for name, path in (("W=3, boosting (paper)", "runs.csv"), ("W=5", "variants/w5/runs.csv"),
                       ("W=10", "variants/w10/runs.csv"), ("logistic regression", "variants/logreg/runs.csv")):
        r = tag(pd.read_csv(os.path.join(RES, path)))
        fam = "Data window" if name.startswith("W") or "paper" in name else "Learner"
        for g in ("real", "synthetic"):
            extra.append(dict(factor=f"{fam} ({g})", level=name, label_delay=0, **verdict(r[r.group == g])))
    out = pd.concat([out, pd.DataFrame(extra)], ignore_index=True)
    out.to_csv(os.path.join(RES, "decision_table.csv"), index=False)
 
    # 5. false-alarm cost (synthetic, label delay 0) and wasted retrains
    fa = pd.read_csv(os.path.join(RES, "extended", "false_alarm_cost.csv"))
    cost = fa.groupby("K").cost.mean().round(2)
    wasted = ext[(ext.label_delay == 0) & ext.policy.isin(CANDS[1:])]
    wasted = wasted.assign(w=wasted.wasted / wasted.live.replace(0, np.nan)).groupby(["group", "policy"]).w.mean().unstack("group").round(2)
    alarms = ext[(ext.label_delay == 0) & ext.policy.isin(CANDS[1:])].groupby(["group", "policy"]).no_drop.mean().unstack("group").round(2)
 
    with open(os.path.join(RES, "decision_table.md"), "w") as f:
        f.write(render(out, cost, wasted, alarms))
    print(render(out, cost, wasted, alarms))
 
 
def render(out, cost, wasted, alarms):
    L = []
    L.append("# Which retraining policy is best, and when?\n")
    L.append("Best = lowest mean regret versus the hindsight oracle (pp) among never-retrain, periodic, ADWIN, drift, perf., "
             "paced drift, paced perf. and the RCCDA-style trigger. Unit = stream segment (regret averaged over the other "
             f"factors). `A ~ B` = the two are within {TIE_PP} pp. **Clear** = the 95% bootstrap CI of (runner-up minus best) "
             "excludes 0; it is exploratory because the best policy was chosen from the same data. Extended experiments "
             "(31 real segments, 50 synthetic streams) unless stated; cells show label delay L = 0 / 2 / 4.\n")
    cols = ["best", "clear"]
    for (factor,), g in out.groupby(["factor"], sort=False):
        L.append(f"\n## {factor}\n")
        if g.label_delay.nunique() > 1:
            L.append("| Level | n | Best at L=0 | Best at L=2 | Best at L=4 | Periodic regret (L=0) | Paced best vs periodic (L=0, pp) |")
            L.append("|---|---:|---|---|---|---:|---:|")
            for level, h in g.groupby("level", sort=False):
                h = h.set_index("label_delay")
                cell = lambda l: f"{h.loc[l, 'best']} ({h.loc[l, 'best_regret']}){'' if h.loc[l, 'clear'] == 'yes' else ' ?'}"
                L.append(f"| {level} | {h.loc[0, 'n_units']} | {cell(0)} | {cell(2)} | {cell(4)} | {h.loc[0, 'periodic_regret']} | "
                         f"{h.loc[0, 'paced_minus_periodic']:+.2f} ({h.loc[0, 'best_paced']}) |")
        else:
            L.append("| Level | n | Best | Runner-up | Margin (pp) | Clear | Periodic | Best paced (regret) |")
            L.append("|---|---:|---|---|---:|---|---:|---|")
            for _, r in g.iterrows():
                L.append(f"| {r.level} | {r.n_units} | {r.best} ({r.best_regret}) | {r.runner_up} | {r.margin_pp} | {r.clear} | "
                         f"{r.periodic_regret} | {r.best_paced} ({r.best_paced_regret}) |")
    L.append("\n`?` after a cell = not clear (CI of the gap to the runner-up includes 0).\n")
    L.append("\n## Cost of a false alarm (synthetic streams, L = 0)\n")
    L.append("Mean cost of one forced false-alarm retrain, in pp of accuracy: " +
             ", ".join(f"K={k}: {v}" for k, v in cost.items()) +
             ". The cost falls as the budget grows, which is why the K rows above matter.\n")
    L.append("Share of live retrains that were wasted (gain below 1 pp) and mean alarms with no accuracy drop (L = 0):\n")
    L.append("| Policy | wasted share, real | wasted share, synthetic | alarms with no drop, real | alarms with no drop, synthetic |")
    L.append("|---|---:|---:|---:|---:|")
    for p in CANDS[1:]:
        na = p in ("periodic", "perf", "paced-perf")     # no alarm without a >=5 pp drop, or no alarms logged
        a_r, a_s = ("n/a", "n/a") if na else (alarms.loc[p, "real"], alarms.loc[p, "synthetic"])
        L.append(f"| {NAMES[p]} | {wasted.loc[p, 'real']} | {wasted.loc[p, 'synthetic']} | {a_r} | {a_s} |")
    L.append("\nn/a: periodic logs no alarms, and the performance triggers fire only after a drop above 5 pp, so a "
             "no-drop alarm is impossible by construction. Counts are per run, so policies that retrain more often have more.")
    return "\n".join(L) + "\n"
 
 
if __name__ == "__main__":
    main()
 