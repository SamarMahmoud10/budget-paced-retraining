"""Turn results/*.csv into statistics, LaTeX tables and figures used in the paper."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from . import config as C
from .data import synthetic_segment

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
GEN = os.path.join(HERE, "..", "paper", "generated")
ORDER = ["never", "random", "periodic", "adwin", "drift", "paced-drift", "perf", "paced-perf", "rccda"]
MAIN = ["periodic", "adwin", "drift", "paced-drift", "perf", "paced-perf"]   # the six policies of the main study
ACTIVE = MAIN + ["rccda"]                                                  # plus the RCCDA-style baseline
NAMES = {"never": "Never retrain", "random": "Random", "periodic": "Periodic",
         "adwin": "ADWIN", "drift": "Drift", "paced-drift": "Paced drift",
         "perf": "Perf.", "paced-perf": "Paced perf.", "rccda": "RCCDA-style"}
PAIRS = [("paced-drift", "drift"), ("paced-perf", "perf"), ("paced-drift", "periodic"),
         ("paced-perf", "periodic"), ("drift", "periodic"), ("paced-drift", "rccda")]
DS = ["electricity", "covertype", "airlines"]
KINDS = ["stationary", "virtual", "concept", "abrupt", "gradual", "recurring"]


def load(name):
    df = pd.read_csv(os.path.join(RES, name + ".csv"))
    if "dataset" in df:
        df["group"] = np.where(df.dataset == "synthetic", "synthetic", "real")
    if "segment" in df:
        df["kind"] = df.segment.str.split("-").str[1]
    return df


def compare(runs, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for group in ("real", "synthetic"):
        g = runs[runs.group == group]
        seg = g.pivot_table(index="segment", columns="policy", values="regret")
        cell = g.pivot_table(index=["segment", "K", "D"], columns="policy", values="regret")
        block = []
        for a, b in PAIRS:
            d = (seg[a] - seg[b]).to_numpy()
            boot = rng.choice(d, (20000, len(d))).mean(axis=1)
            c = cell[a] - cell[b]
            block.append(dict(group=group, a=a, b=b, diff=d.mean(),
                              lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5),
                              better=int((d < -1e-9).sum()), worse=int((d > 1e-9).sum()),
                              n=len(d), p=wilcoxon(d).pvalue,
                              cell_better=float((c < -1e-9).mean()),
                              cell_worse=float((c > 1e-9).mean())))
        # Holm correction within each group
        order = np.argsort([r["p"] for r in block])
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (len(block) - rank) * block[i]["p"]))
            block[i]["p_holm"] = running
        rows += block
    return pd.DataFrame(rows)


def false_trigger_share(runs):
    """Synthetic only (ground truth known): share of retrains requested although the
    concept had not changed since the serving model's training window began."""
    concept = {}
    for k in KINDS:
        for s in C.SYN_SEEDS:
            concept[f"syn-{k}-{s}"] = synthetic_segment(k, s).concept
    out = {}
    for p in ACTIVE:
        false = total = 0
        for r in runs[(runs.group == "synthetic") & (runs.policy == p)].itertuples():
            times = [int(x) for x in str(r.times).split()] if isinstance(r.times, str) or \
                not pd.isna(r.times) else []
            for t in times:
                serving = max([u for u in times if u + 1 + r.D <= t], default=C.W - 1)
                window = concept[r.segment][serving - C.W + 1:t + 1]
                false += int(np.ptp(window) < 0.05)
                total += 1
        out[p] = (false / total if total else np.nan, total)
    return out


def tex(path, header, rows, spec):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    with open(os.path.join(GEN, path), "w") as f:
        f.write(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header} \\\\\n\\midrule\n"
                f"{body}\n\\bottomrule\n\\end{{tabular}}\n")


def bold_min(values, names, fmt="{:.2f}"):
    pool = [v for v, n in zip(values, names) if n in ACTIVE]
    return [("\\textbf{" + fmt.format(v) + "}") if n in ACTIVE and np.isclose(v, min(pool))
            else fmt.format(v) for v, n in zip(values, names)]


def robustness(runs, sens):
    """Window size, learner and RCCDA-gain robustness (tables and a summary CSV)."""
    from scipy.stats import spearmanr
    tags = [("Main (W=3, boosting)", None), ("W=5", "w5"), ("W=10", "w10"), ("Logistic regr.", "logreg")]
    tabs = {}
    for lab, tag in tags:
        path = os.path.join(RES, "variants", tag, "runs.csv") if tag else None
        if tag and not os.path.exists(path):
            print("missing variant", tag); continue
        df = runs if tag is None else pd.read_csv(path)
        df = df.assign(group=np.where(df.dataset == "synthetic", "synthetic", "real"))
        tabs[lab] = df.groupby(["group", "policy"]).regret.mean()
    base = tabs[tags[0][0]]
    rows, summ = [], []
    for g in ("real", "synthetic"):
        for lab in tabs:
            v = tabs[lab][g].reindex(ORDER)
            act = v.loc[ACTIVE]
            rho = spearmanr(base[g].reindex(ACTIVE), act).statistic
            summ.append(dict(group=g, variant=lab, spearman_vs_main=rho,
                             best_active=NAMES[act.idxmin()], paced_minus_unpaced_drift=v["paced-drift"] - v["drift"],
                             paced_minus_periodic=v["paced-drift"] - v["periodic"],
                             **{p: v[p] for p in ORDER}))
    pd.DataFrame(summ).to_csv(os.path.join(RES, "robustness_summary.csv"), index=False)
    for g, fname in (("real", "tab_robust_real.tex"), ("synthetic", "tab_robust_syn.tex")):
        cols = {}
        for lab in tabs:
            v = tabs[lab][g].reindex(ORDER)
            rk = v.loc[ACTIVE].rank()
            cols[lab] = [f"{v[p]:.2f} ({int(rk[p])})" if p in ACTIVE else f"{v[p]:.2f}" for p in ORDER]
        rows = [[NAMES[p]] + [cols[lab][i] for lab in tabs] for i, p in enumerate(ORDER)]
        tex(fname, "Policy & " + " & ".join(tabs), rows, "l" + "c" * len(tabs))
    # RCCDA gains: paper default versus the best grid cell chosen on synthetic streams
    g = sens[sens.param == "kp_kd"].assign(value=lambda d: d.value.astype(str))
    syn_mean = g[g.group == "synthetic"].groupby("value").regret.mean()
    best = syn_mean.idxmin()
    res = g.groupby(["group", "value"]).regret.mean()
    main_ = runs.groupby(["group", "policy"]).regret.mean()
    rows = [["Default $(K_p,K_d)=(1,0.1)$ (main)", f"{main_['real', 'rccda']:.2f}", f"{main_['synthetic', 'rccda']:.2f}"],
            [f"Best on synthetic, ({best.replace('/', ',')})", f"{res['real', best]:.2f}", f"{res['synthetic', best]:.2f}"],
            ["Worst grid cell (real)", f"{res['real'].max():.2f}", "--"],
            ["Paced drift (for reference)", f"{main_['real', 'paced-drift']:.2f}", f"{main_['synthetic', 'paced-drift']:.2f}"]]
    tex("tab_rccda.tex", "RCCDA-style gains & Real & Synthetic", rows, "lcc")
    print("\nRCCDA grid best (synthetic):", best, res["real", best], res["synthetic", best])
    print(pd.DataFrame(summ)[["group", "variant", "spearman_vs_main", "best_active", "paced_minus_unpaced_drift", "paced_minus_periodic"]].round(3).to_string())


def main():
    os.makedirs(GEN, exist_ok=True)
    runs, sens, cost = load("runs"), load("sensitivity"), load("false_alarm_cost")
    seg = load("segments")
    real, syn = runs[runs.group == "real"], runs[runs.group == "synthetic"]

    # Table: regret per dataset, retrains used, wasted share (real streams)
    cols = []
    for d in DS:
        cols.append(bold_min([real[(real.dataset == d) & (real.policy == p)].regret.mean()
                              for p in ORDER], ORDER))
    cols.append(bold_min([real[real.policy == p].regret.mean() for p in ORDER], ORDER))
    rows = []
    for i, p in enumerate(ORDER):
        g = real[real.policy == p]
        wasted = "--" if p in ("never", "random") else f"{100 * g.wasted.sum() / g.live.sum():.0f}"
        rows.append([NAMES[p]] + [c[i] for c in cols] +
                    [f"{100 * g.accuracy.mean():.2f}", f"{g.used.mean():.2f}", wasted])
    tex("tab_real.tex", "Policy & Elec. & Cover. & Airl. & All & Acc. (\\%) & Used & Wasted (\\%)",
        rows, "lccccccc")

    # Table: paired comparisons
    comp = compare(runs)
    comp.to_csv(os.path.join(RES, "comparisons.csv"), index=False)
    rows = []
    for r in comp.itertuples():
        p = "$<$0.001" if r.p_holm < 0.001 else f"{r.p_holm:.3f}"
        rows.append([r.group.capitalize(), f"{NAMES[r.a]} vs. {NAMES[r.b]}", f"{r.diff:+.2f}",
                     f"[{r.lo:+.2f}, {r.hi:+.2f}]", f"{r.better}/{r.worse}", p])
    rows.insert(len(PAIRS), ["\\midrule " + rows.pop(len(PAIRS))[0]] + 
                comp.iloc[[len(PAIRS)]].apply(lambda r: [f"{NAMES[r.a]} vs. {NAMES[r.b]}",
                f"{r['diff']:+.2f}", f"[{r.lo:+.2f}, {r.hi:+.2f}]", f"{r.better}/{r.worse}",
                "$<$0.001" if r.p_holm < 0.001 else f"{r.p_holm:.3f}"], axis=1).iloc[0])
    tex("tab_stats.tex", "Streams & Comparison (A vs. B) & $\\Delta$ & 95\\% CI & Better/worse & $p_{\\mathrm{Holm}}$",
        rows, "llcccc")

    # Table: synthetic by drift type, with ground-truth false-trigger share
    share = false_trigger_share(runs)
    cols = [bold_min([syn[(syn.kind == k) & (syn.policy == p)].regret.mean() for p in ORDER], ORDER)
            for k in KINDS]
    rows = [[NAMES[p]] + [c[i] for c in cols] +
            [f"{100 * share[p][0]:.0f}" if p in share else "--"] for i, p in enumerate(ORDER)]
    tex("tab_syn.tex", "Policy & Station. & Virtual & Concept & Abrupt & Gradual & Recur. & False (\\%)",
        rows, "lccccccc")

    # Table: ranking by delay (real streams)
    rows = []
    piv = real.pivot_table(index="policy", columns="D", values="regret")
    pacc = real.pivot_table(index="policy", columns="D", values="accuracy")
    rank = piv.loc[MAIN].rank()
    for p in MAIN:
        rows.append([NAMES[p]] + [f"{piv.loc[p, d]:.2f} ({int(rank.loc[p, d])})" for d in C.DELAYS]
                    + [f"{100 * (pacc.loc[p, 0] - pacc.loc[p, 4]):.2f}"])
    tex("tab_delay.tex", "Policy & $D{=}0$ & $D{=}1$ & $D{=}2$ & $D{=}4$ & Acc. loss $0{\\to}4$",
        rows, "lccccc")

    # Table: sensitivity and ablation (real and synthetic mean regret)
    main_ = runs.groupby(["group", "policy"]).regret.mean()
    sg = sens.assign(value=sens.value.astype(str)).groupby(["group", "policy", "param", "value"]).regret.mean()
    used = sens[sens.param == "clip"].groupby(["group", "policy", "value"]).used.mean()
    rows = []
    for lab, pol, param, val in [("Threshold multiplier 1.25", "drift", "mult", "1.25"),
                                 ("Threshold multiplier 1.5 (main)", "drift", None, None),
                                 ("Threshold multiplier 2.0", "drift", "mult", "2.0"),
                                 ("$\\delta=0.03$", "perf", "delta", "0.03"),
                                 ("$\\delta=0.05$ (main)", "perf", None, None),
                                 ("$\\delta=0.08$", "perf", "delta", "0.08")]:
        r = [lab]
        for g in ("real", "synthetic"):
            for p in (pol, "paced-" + pol):
                v = main_[g, p] if param is None else sg[g, p, param, val]
                r.append(f"{v:.2f}")
        rows.append(r)
    tex("tab_sens.tex", "Setting & Real unpaced & Real paced & Syn. unpaced & Syn. paced", rows, "lcccc")
    rows = []
    for p in ("drift", "perf"):
        for lab, key in [("No pacing", None), ("Raise threshold only", "raise-only"),
                         ("Lower threshold only", "lower-only"), ("Full pacing", "full")]:
            r = [NAMES[p].rstrip("."), lab]
            for g in ("real", "synthetic"):
                if key is None or key == "full":
                    pol = p if key is None else "paced-" + p
                    v = main_[g, pol]
                    u = runs[(runs.group == g) & (runs.policy == pol)].used.mean()
                else:
                    v = sg[g, "paced-" + p, "clip", key]; u = used[g, "paced-" + p, key]
                r += [f"{v:.2f}", f"{u:.2f}"]
            rows.append(r)
    tex("tab_ablation.tex", "Trigger & Variant & Real regret & Used & Syn. regret & Used", rows, "llcccc")

    # Table: pipeline
    lat = pd.read_csv(os.path.join(RES, "pipeline_latency.csv"))
    med = lat.groupby("dataset").median(numeric_only=True)
    rows = [[d.capitalize()] + [f"{1000 * med.loc[d, c]:.1f}" for c in
             ("train_s", "validate_s", "register_s", "deploy_s")] +
            [f"{med.loc[d, 'cold_start_s']:.2f}"] for d in DS]
    tex("tab_pipeline.tex", "Dataset & Train (ms) & Valid. (ms) & Register (ms) & Deploy (ms) & Fresh process (s)",
        rows, "lccccc")

    robustness(runs, sens)

    # Figures
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42})
    style = {"periodic": ("#000000", "o", "-"), "adwin": ("#999999", "v", "-"),
             "drift": ("#0072B2", "s", "--"), "paced-drift": ("#0072B2", "s", "-"),
             "perf": ("#D55E00", "^", "--"), "paced-perf": ("#D55E00", "^", "-"),
             "rccda": ("#CC79A7", "D", "-")}
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for a, var, vals in ((ax[0], "K", C.BUDGETS), (ax[1], "D", C.DELAYS)):
        for p in ACTIVE:
            y = real[real.policy == p].groupby(var).regret.mean()
            c, m, l = style[p]
            a.plot(vals, y[list(vals)], color=c, marker=m, ls=l, ms=4, lw=1.2, label=NAMES[p])
        a.set_xticks(vals)
        a.set_xlabel("Budget $K$ (retrains)" if var == "K" else "Delay $D$ (batches)")
    ax[0].set_ylabel("Mean regret (pp)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=7, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(GEN, "fig_regret.pdf")); fig.savefig(os.path.join(GEN, "fig_regret.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    piv = cost.pivot_table(index=["segment", "D"], columns="K", values="cost").groupby("D").mean()
    for K, c, m in zip(C.BUDGETS, ("#D55E00", "#0072B2", "#009E73"), "os^"):
        ax.plot(C.DELAYS, piv[K], color=c, marker=m, ms=4, label=f"$K={K}$")
    ax.set_xticks(C.DELAYS); ax.set_xlabel("Delay $D$ (batches)")
    ax.set_ylabel("Cost of one false alarm (pp)"); ax.legend(frameon=False)
    ax.set_ylim(bottom=0); fig.tight_layout()
    fig.savefig(os.path.join(GEN, "fig_cost.pdf")); fig.savefig(os.path.join(GEN, "fig_cost.png"), dpi=150)
    plt.close(fig)

    # Console report: every other number quoted in the text
    print(comp.round(4).to_string())
    print("\nfalse-trigger share", share)
    print("\ncost by K,D (segment-weighted)\n", piv.round(3))
    cs = cost.groupby(["segment", "kind", "K"]).cost.mean().groupby(["kind", "K"]).mean()
    print(cs.unstack().round(3)); 
    print("cost by K", cost.groupby(["segment", "K"]).cost.mean().groupby("K").mean().round(3).to_dict())
    print("n tau positions per segment", cost.groupby(["segment", "K", "D"]).size().groupby("segment").mean().mean(), len(cost), cost.segment.nunique())
    for g, keys in ((real, "dataset"), (syn, "kind")):
        m = g[g.policy.isin(MAIN)].groupby([keys, "K", "D", "policy"]).regret.mean().unstack()
        sp = (m.max(axis=1) - m.min(axis=1))
        print("\nspread by", keys, "\n", sp.groupby(keys).mean().round(2), "\nby K", sp.groupby("K").mean().round(2),
              "\nby D", sp.groupby("D").mean().round(2), "\nsmallest\n", sp.sort_values().head(5).round(2),
              "\nlargest\n", sp.sort_values().tail(5).round(2))
        print("winners\n", m.idxmin(axis=1).value_counts())
    print(seg.groupby("dataset")[["fit_s", "no_change_acc", "best_acc_k8"]].mean().round(3))
    print("no_drop share real", (real.groupby("policy").no_drop.sum() / real.groupby("policy").alarms.sum()).round(3))
    print("wasted syn", (syn.groupby("policy").wasted.sum() / syn.groupby("policy").live.sum()).round(3))
    print(runs.groupby(["group", "policy"])[["accuracy", "regret", "used"]].mean().round(4))
    print("paced-drift used by K\n", real.pivot_table(index="policy", columns="K", values="used").round(2))
    print(real.pivot_table(index=["dataset", "policy"], columns="K", values="regret").round(2))


if __name__ == "__main__":
    main()
