"""Why a policy retrains where it does, as a chart (and a text summary).
   python trace_policy.py [policy] [kind] [seed] [K] [D] [--no-show]
   e.g. python trace_policy.py paced-drift abrupt 0 4 1
   policies: never periodic adwin drift paced-drift perf paced-perf"""
import sys
import numpy as np
from src.data import synthetic_segment
from src.models import build_tables
from src import simulate as S, config as C
from src.policies import Controller
import plotting

args = [a for a in sys.argv[1:] if not a.startswith("--")]
policy = args[0] if len(args) > 0 else "paced-drift"
kind = args[1] if len(args) > 1 else "abrupt"
seed = int(args[2]) if len(args) > 2 else 0
K = int(args[3]) if len(args) > 3 else 4
D = int(args[4]) if len(args) > 4 else 1

seg = synthetic_segment(kind, seed)
tab = build_tables(seg)
changes = [b for b in range(1, C.T) if seg.concept[b] != seg.concept[b - 1]]

ctl, times, serving = Controller(policy, K, D), [], S.M0
ts, sig, thr = [], [], []
is_drift, is_perf = policy.endswith("drift"), policy.endswith("perf")
for t in range(C.W, C.T):
    for r in times:
        if t >= r + 1 + D:
            serving = r
    acc, score = tab["acc"][serving, t], tab["score"][serving, t]
    f = ctl.pace(t) if policy.startswith("paced") else 1.0           # value used for THIS decision
    go = ctl.observe(t, serving, acc, score, tab["errors"][serving, t])
    if go:
        times.append(t)
    if t >= C.WARMUP_END:
        if is_drift:
            ts.append(t); sig.append(score); thr.append(C.DRIFT_MULT * np.mean(ctl.warm_scores) * f)
        elif is_perf:
            ts.append(t); sig.append(ctl.ref_acc - acc); thr.append(C.PERF_DELTA * f)

b = np.arange(S.EVAL_START, C.T)
mean = S.mean_accuracy(tab["acc"], times, D)
best, opath = S.oracle(tab["acc"], K, D)
bottom = None
if is_drift:
    bottom = dict(t=ts, signal=sig, thr=thr, signal_name="KS drift score", thr_name="threshold (1.5 x warm-up mean x f)", ylabel="Drift score")
elif is_perf:
    bottom = dict(t=ts, signal=sig, thr=thr, signal_name="accuracy drop", thr_name="threshold (0.05 x f)", ylabel="Accuracy drop")
info = dict(policy=policy, K=K, D=D, name=seg.name, changes=changes, batches=b, times=times,
            acc=tab["acc"][S.serving_models(times, D)[b], b], mean=mean,
            oracle_acc=tab["acc"][S.serving_models(opath, D)[b], b], oracle_mean=best, oracle_times=opath,
            regret=100 * (best - mean), bottom=bottom)
print(f"{seg.name}: concept changes at {changes}")
print(f"{policy}: retrains at {times}, mean accuracy {mean:.4f}")
print(f"oracle : retrains at {opath}, mean accuracy {best:.4f}, regret {100*(best-mean):.2f} pp")
plotting.trace(info, f"figures/trace_{policy}_{kind}_{seed}_K{K}_D{D}.png", show="--no-show" not in sys.argv)
