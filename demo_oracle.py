from src.data import synthetic_segment
from src.models import build_tables
from src import simulate as S

seg = synthetic_segment("abrupt", 0)
tab = build_tables(seg)
K, D = 4, 1

best, path = S.oracle(tab["acc"], K, D)
print(f"oracle: accuracy={best:.4f} retrains at {path}")

for p in ("never", "periodic", "adwin", "paced-drift"):
    times, _ = S.run_policy(tab, p, K, D)
    acc = S.mean_accuracy(tab["acc"], times, D)
    print(f"{p:12s} accuracy={acc:.4f} retrains at {times} regret={100*(best-acc):.2f} pp")