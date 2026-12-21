"""Table-lookup simulator, hindsight-optimal oracle and run-level metrics."""
import numpy as np
from . import config as C
from .policies import Controller

EVAL_START = C.WARMUP_END + 1      # earlier batches are identical for every policy
M0 = C.W - 1                       # initial model is trained on batches 0..W-1


def serving_models(times, D, L=0):
    """Row of the accuracy table that serves each batch. A retrain requested at t goes live at
    t+1+D, but with label delay L its newest labelled batch is t-L, so it is the model trained on t-L."""
    serving = np.full(C.T, M0)
    for t in sorted(times):
        serving[t + 1 + D:] = t - L
    return serving


def mean_accuracy(acc, times, D, L=0):
    s = serving_models(times, D, L)
    b = np.arange(EVAL_START, C.T)
    return float(acc[s[b], b].mean())


def run_policy(tab, policy, K, D, L=0, **kw):
    """Simulate one policy. With label delay L the controller sees the (label-free) drift score of the
    current batch t, but accuracy and errors only for batch t-L, as served by the model that was live then."""
    ctl = Controller(policy, K, D, **kw)
    times, serving, live = [], M0, {}
    for t in range(C.W, C.T):
        for r in times:
            if t >= r + 1 + D:
                serving = r - L
        live[t] = serving
        fb = t - L
        if fb >= C.W:                                   # labels of batch fb have just arrived
            m = live[fb]
            acc_fb, err_fb = tab["acc"][m, fb], tab["errors"][m, fb]
        else:
            m, acc_fb, err_fb = None, None, None
        if ctl.observe(t, m, acc_fb, tab["score"][serving, t], err_fb):
            times.append(t)
    return times, ctl


def oracle(acc, K, D, forced=None, L=0):
    """Exact optimum over at most K feasible retrain times (dynamic programming).
    If `forced` is given, that retrain time must be part of the schedule."""
    first, last = C.WARMUP_END, C.T - 2 - D
    pref = np.concatenate([np.zeros((C.T, 1)),
                           np.cumsum(np.nan_to_num(acc), axis=1)], axis=1)

    def span(m, a, b):           # sum of accuracy of model m over batches [a, b)
        a = max(a, EVAL_START)
        return pref[m, b] - pref[m, a] if b > a else 0.0

    def skips(a, b):             # True if the gap (a, b) jumps over the forced time
        return forced is not None and a < forced < b

    best, best_path = -np.inf, []
    if forced is None:
        best = span(M0, EVAL_START, C.T)
    F = {}
    for t in range(first, last + 1):
        if not skips(-1, t):
            F[1, t] = (span(M0, EVAL_START, t + 1 + D), [t])
    for k in range(1, K + 1):
        for t in range(first, last + 1):
            if (k, t) not in F:
                continue
            val, path = F[k, t]
            if not skips(t, C.T):
                total = val + span(t - L, t + 1 + D, C.T)
                if total > best:
                    best, best_path = total, path
            if k < K:
                for u in range(t + D + 1, last + 1):
                    if skips(t, u):
                        continue
                    v = val + span(t - L, t + 1 + D, u + 1 + D)
                    if (k + 1, u) not in F or v > F[k + 1, u][0]:
                        F[k + 1, u] = (v, path + [u])
    return best / (C.T - EVAL_START), best_path


def retrain_stats(acc, times, D, horizon=5, gain=0.01, L=0):
    """Retrains that went live and gained less than `gain` over the model they replaced."""
    live, wasted, prev = 0, 0, M0
    for t in times:
        a = t + 1 + D
        if a >= C.T:
            continue
        b = np.arange(a, min(a + horizon, C.T))
        live += 1
        wasted += int(acc[t - L, b].mean() - acc[prev, b].mean() < gain)
        prev = t - L
    return live, wasted


def random_policy(acc, K, D, n=100, seed=0, L=0):
    """Mean accuracy of K retrains placed uniformly at random among feasible schedules."""
    rng = np.random.default_rng(seed)
    pool = np.arange(C.WARMUP_END, C.T - 1 - D)
    out = []
    while len(out) < n:
        times = np.sort(rng.choice(pool, K, replace=False))
        if np.all(np.diff(times) >= D + 1):
            out.append(mean_accuracy(acc, times.tolist(), D, L))
    return float(np.mean(out))
