"""Print, batch by batch, why a policy retrains. Usage:
   python trace_policy.py [policy] [kind] [seed] [K] [D]
   e.g. python trace_policy.py paced-drift abrupt 0 4 1"""
import sys
import numpy as np
from src.data import synthetic_segment
from src.models import build_tables
from src import simulate as S, config as C
from src.policies import Controller

policy = sys.argv[1] if len(sys.argv) > 1 else "paced-drift"
kind = sys.argv[2] if len(sys.argv) > 2 else "abrupt"
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
K = int(sys.argv[4]) if len(sys.argv) > 4 else 4
D = int(sys.argv[5]) if len(sys.argv) > 5 else 1

seg = synthetic_segment(kind, seed)
tab = build_tables(seg)
changes = [b for b in range(1, C.T) if seg.concept[b] != seg.concept[b - 1]]
print(f"{seg.name}: concept changes at batches {changes}; policy={policy} K={K} D={D}\n")
ctl, times, serving = Controller(policy, K, D), [], S.M0
print("t  serving  accuracy  ks_score  threshold  f(before)  used  decision")
for t in range(C.W, C.T):
    for r in times:
        if t >= r + 1 + D:
            serving = r
    acc, score = tab["acc"][serving, t], tab["score"][serving, t]
    f = ctl.pace(t) if policy.startswith("paced") else 1.0      # value used for THIS decision
    used_before = ctl.used
    go = ctl.observe(t, serving, acc, score, tab["errors"][serving, t])
    if go:
        times.append(t)
    thr = C.DRIFT_MULT * np.mean(ctl.warm_scores) * f if ctl.warm_scores else float("nan")
    if t >= C.WARMUP_END and (go or t in changes or used_before < K and t % 3 == 0):
        print(f"{t:2d} {serving:7d}  {acc:8.2f}  {score:8.3f}  {thr:9.3f}  {f:9.2f}  {used_before}/{K}   {'RETRAIN' if go else ''}")
best, path = S.oracle(tab["acc"], K, D)
acc = S.mean_accuracy(tab["acc"], times, D)
print(f"\nretrains at {times}; mean accuracy {acc:.4f}; oracle {best:.4f} at {path}; regret {100*(best-acc):.2f} pp")