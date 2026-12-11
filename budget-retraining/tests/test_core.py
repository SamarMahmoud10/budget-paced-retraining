import itertools
import numpy as np
from src import config as C, simulate as S
from src.data import synthetic_segment
from src.models import build_tables
from src.policies import POLICIES


def random_acc(seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((C.T, C.T))


def brute(acc, K, D, forced=None):
    pool = range(C.WARMUP_END, C.T - 1 - D)
    best = -1
    for k in range(0, K + 1):
        for times in itertools.combinations(pool, k):
            if all(b - a >= D + 1 for a, b in zip(times, times[1:])) and \
                    (forced is None or forced in times):
                best = max(best, S.mean_accuracy(acc, list(times), D))
    return best


def test_oracle_matches_brute_force():
    for seed, D, forced in [(0, 0, None), (1, 2, None), (2, 4, None), (3, 1, 20), (4, 4, 7)]:
        acc = random_acc(seed)
        value, path = S.oracle(acc, 2, D, forced=forced)
        assert np.isclose(value, brute(acc, 2, D, forced))
        assert np.isclose(value, S.mean_accuracy(acc, path, D))
        assert forced is None or forced in path


def test_policies_respect_budget_delay_and_oracle():
    tab = build_tables(synthetic_segment("abrupt", 0))
    for K, D in itertools.product(C.BUDGETS, C.DELAYS):
        best, _ = S.oracle(tab["acc"], K, D)
        for p in POLICIES:
            times, _ = S.run_policy(tab, p, K, D)
            assert len(times) <= K
            assert all(b - a >= D + 1 for a, b in zip(times, times[1:]))
            assert all(C.WARMUP_END <= t <= C.T - 2 - D for t in times)
            assert S.mean_accuracy(tab["acc"], times, D) <= best + 1e-12


def test_no_leakage_new_model_serves_after_delay():
    s = S.serving_models([10], 3)
    assert s[13] == S.M0 and s[14] == 10
