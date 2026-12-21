"""Run the full grid. Usage: python -m src.run_experiments"""
import itertools, json, os, pickle, time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from . import config as C
from .data import all_segments
from .models import build_tables
from .policies import POLICIES
from . import simulate as S

OUT = os.environ.get("BPR_OUT", os.path.join(os.path.dirname(__file__), "..", "results"))
VARIANTS = [("mult", 1.25), ("mult", 2.0), ("delta", 0.03), ("delta", 0.08)]
RCCDA_GRID = [(kp, kd) for kp in (0.25, 0.5, 1.0, 2.0, 4.0) for kd in (0.0, 0.1, 0.5)]


def one_segment(seg):
    tab = build_tables(seg)
    acc = tab["acc"]
    runs, sens, false_cost = [], [], []
    for L, K, D in itertools.product(C.LABEL_DELAYS, C.BUDGETS, C.DELAYS):
        best, _ = S.oracle(acc, K, D, L=L)
        base = dict(dataset=seg.dataset, segment=seg.name, K=K, D=D, label_delay=L, oracle=best)
        for p in POLICIES:
            times, ctl = S.run_policy(tab, p, K, D, L=L)
            a = S.mean_accuracy(acc, times, D, L)
            live, wasted = S.retrain_stats(acc, times, D, L=L)
            runs.append(dict(base, policy=p, accuracy=a, regret=100 * (best - a),
                             used=len(times), live=live, wasted=wasted,
                             alarms=len(ctl.alarms),
                             no_drop=sum(d < 0.02 for _, d in ctl.alarms),
                             exhausted=int(len(times) == K), times=" ".join(map(str, times))))
        a = S.random_policy(acc, K, D, L=L)
        runs.append(dict(base, policy="random", accuracy=a, regret=100 * (best - a), used=K))
        if L > 0:                       # ablations, sensitivity and false-alarm cost only for immediate labels
            continue
        for p in ("paced-drift", "paced-perf"):         # ablation of the pacing factor
            for label, clip in (("raise-only", (1.0, 2.0)), ("lower-only", (0.75, 1.0))):
                times, _ = S.run_policy(tab, p, K, D, clip=clip)
                sens.append(dict(base, policy=p, param="clip", value=label, used=len(times),
                                 regret=100 * (best - S.mean_accuracy(acc, times, D))))
        for key, val in VARIANTS:
            pols = ("drift", "paced-drift") if key == "mult" else ("perf", "paced-perf")
            for p in pols:
                times, _ = S.run_policy(tab, p, K, D, **{key: val})
                sens.append(dict(base, policy=p, param=key, value=val,
                                 regret=100 * (best - S.mean_accuracy(acc, times, D))))
        for kp, kd in RCCDA_GRID:                        # RCCDA gain grid (Kp, Kd)
            times, _ = S.run_policy(tab, "rccda", K, D, rccda=dict(Kp=kp, Kd=kd))
            sens.append(dict(base, policy="rccda", param="kp_kd", value=f"{kp}/{kd}", used=len(times),
                             regret=100 * (best - S.mean_accuracy(acc, times, D))))
        # Cost of one false alarm: force a retrain where the concept has not changed
        if seg.concept is not None:
            for tau in range(C.WARMUP_END, C.T - 1 - D):
                stable = np.ptp(seg.concept[max(0, tau - 6):tau + 1])
                if stable < 0.05:            # no concept change in the last 7 batches
                    forced, _ = S.oracle(acc, K, D, forced=tau)
                    false_cost.append(dict(base, tau=tau, cost=100 * (best - forced)))
    meta = dict(segment=seg.name, dataset=seg.dataset,
                fit_s=float(tab["fit_s"].mean()),
                no_change_acc=float(np.mean(np.concatenate(seg.y[S.EVAL_START:])[1:] ==
                                            np.concatenate(seg.y[S.EVAL_START:])[:-1])),
                best_acc_k8=S.oracle(acc, 8, 0)[0])
    return runs, sens, false_cost, meta


def main():
    t0 = time.time()
    res = Parallel(n_jobs=os.cpu_count(), verbose=5)(
        delayed(one_segment)(s) for s in all_segments())
    os.makedirs(OUT, exist_ok=True)
    for i, name in enumerate(("runs", "sensitivity", "false_alarm_cost")):
        pd.DataFrame([row for r in res for row in r[i]]).to_csv(
            os.path.join(OUT, name + ".csv"), index=False)
    pd.DataFrame([r[3] for r in res]).to_csv(os.path.join(OUT, "segments.csv"), index=False)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
