import itertools
import numpy as np
from src import config as C, simulate as S
from src.data import synthetic_segment
from src.models import build_tables
from src.policies import POLICIES


def random_acc(seed=0):
    rng = np.random.default_rng(seed)
    return rng.random((C.T, C.T))


def brute(acc, K, D, forced=None, L=0):
    pool = range(C.WARMUP_END, C.T - 1 - D)
    best = -1
    for k in range(0, K + 1):
        for times in itertools.combinations(pool, k):
            if all(b - a >= D + 1 for a, b in zip(times, times[1:])) and \
                    (forced is None or forced in times):
                best = max(best, S.mean_accuracy(acc, list(times), D, L))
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


def test_second_learner_and_rccda_run():
    """The logistic-regression learner fits and predicts; RCCDA drains its queue and respects K."""
    X = np.random.default_rng(0).normal(size=(200, 4)); y = (X[:, 0] > 0).astype(int)
    old = C.MODEL_KIND
    try:
        C.MODEL_KIND = "logreg"
        from src.models import fit
        assert (fit(X, y).predict(X) == y).mean() > 0.9
    finally:
        C.MODEL_KIND = old
    from src.policies import Controller
    ctl = Controller("rccda", 4, 1)
    for t in range(C.W, C.T):                 # constant, large error: the trigger must still stop at K
        ctl.observe(t, C.W - 1, 0.5, 0.0, np.zeros(10, dtype=bool))
    assert ctl.used <= 4 and ctl.Q >= 0.0


def test_label_delay_oracle_and_constraints():
    """With label delay L the oracle still equals brute force, and policies respect K, D and the oracle."""
    for seed, D, L, forced in [(0, 1, 2, None), (1, 0, 4, None), (2, 2, 3, 20)]:
        acc = random_acc(seed)
        value, path = S.oracle(acc, 2, D, forced=forced, L=L)
        assert np.isclose(value, brute(acc, 2, D, forced, L))
    assert S.serving_models([10], 3, L=2)[14] == 8          # the model live at 14 was trained on batch 8
    tab = build_tables(synthetic_segment("abrupt", 0))
    for L in (2, 4):
        for K, D in ((2, 0), (4, 1), (8, 4)):
            best, _ = S.oracle(tab["acc"], K, D, L=L)
            for p in POLICIES:
                times, _ = S.run_policy(tab, p, K, D, L=L)
                assert len(times) <= K
                assert all(b - a >= D + 1 for a, b in zip(times, times[1:]))
                assert S.mean_accuracy(tab["acc"], times, D, L) <= best + 1e-12


def test_extended_drift_kinds_are_new_and_original_seeds_unchanged():
    from src.data import SYN_KINDS_EXT
    for k in SYN_KINDS_EXT:
        seg = synthetic_segment(k, 0)
        assert len(seg.X) == C.T and np.ptp(seg.concept) > 0
    a = synthetic_segment("abrupt", 0)
    assert np.allclose(a.concept[:5], 9.0) and a.X[0].shape == (C.BATCH["synthetic"], 3)
