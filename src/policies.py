"""Retraining policies. The same Controller drives the simulator and the pipeline."""
import numpy as np
from . import config as C

POLICIES = ("never", "periodic", "adwin", "drift", "paced-drift", "perf", "paced-perf", "rccda")


def adwin_alarm(window, delta, step=30, min_side=30):
    """ADWIN cut test (Bifet and Gavalda, 2007) for an increase in error rate,
    evaluated on a grid of cut points. Returns the cut index or None."""
    n = len(window)
    if n < 2 * min_side:
        return None
    cs = np.cumsum(window)
    cuts = np.arange(min_side, n - min_side + 1, step)
    n0 = cuts.astype(float); n1 = n - n0
    mu0 = cs[cuts - 1] / n0
    mu1 = (cs[-1] - cs[cuts - 1]) / n1
    var = window.var()
    log_term = np.log(2.0 * np.log(n) / delta)
    inv_m = 1.0 / n0 + 1.0 / n1
    eps = np.sqrt(2.0 * inv_m * var * log_term) + (2.0 / 3.0) * inv_m * log_term
    hit = np.nonzero(mu1 - mu0 > eps)[0]
    return int(cuts[hit[-1]]) if len(hit) else None


def periodic_times(K, D):
    first, last = C.WARMUP_END, C.T - 2 - D
    step = (last - first + 1) / K
    return {int(first + (i + 0.5) * step) for i in range(K)}


class Controller:
    """Decides after each labelled batch t whether to start a retrain."""

    def __init__(self, policy, K, D, mult=C.DRIFT_MULT, delta=C.PERF_DELTA, clip=C.PACE_CLIP, rccda=None):
        self.policy, self.K, self.D = policy, K, D
        self.mult, self.delta, self.clip = mult, delta, clip
        self.used = 0
        self.last_request = None
        self.schedule = periodic_times(K, D) if policy == "periodic" else set()
        self.warm_scores = []
        self.model_id = None
        self.ref_acc = None
        self.window = np.zeros(0)
        self.alarms = []      # (time, accuracy drop since the serving model went live)
        # RCCDA state (Piaseczny et al., 2025), adapted: loss = error rate, unit update cost,
        # time-average budget = K updates spread over the feasible decision times
        self.r = dict(C.RCCDA, **(rccda or {}))
        self.Q, self.min_loss, self.prev_loss = 0.0, None, None
        slots = (C.T - 2 - D) - C.WARMUP_END + 1
        self.rate = K / slots

    def pace(self, t):
        """Threshold factor: above 1 when budget is scarce relative to remaining time."""
        budget_left = (self.K - self.used) / self.K
        horizon = C.T - 2 - self.D - C.WARMUP_END + 1
        time_left = max(C.T - 2 - self.D - t + 1, 1) / horizon
        return float(np.clip(time_left / max(budget_left, 1e-9), *self.clip))

    def observe(self, t, model_id, accuracy, score, errors):
        """Return True to request a retrain on the window ending at batch t.
        `accuracy` and `errors` are the labelled feedback available at time t; with label delay L they
        describe batch t-L (served by `model_id`), and they are None while no feedback exists yet."""
        if accuracy is not None and model_id != self.model_id:   # feedback from a new model has arrived
            self.model_id, self.ref_acc = model_id, accuracy
            self.window = np.zeros(0)
        if t <= C.WARMUP_END:
            self.warm_scores.append(score)
        if self.policy == "rccda" and accuracy is not None:
            loss = 1.0 - accuracy
            self.min_loss = loss if self.min_loss is None else min(self.min_loss, loss)
            self.g_hat = (self.r["Kp"] * (loss - self.min_loss)
                          + self.r["Kd"] * (loss - (loss if self.prev_loss is None else self.prev_loss)))
            self.prev_loss = loss
        if self.policy == "adwin" and errors is not None:
            self.window = np.concatenate([self.window, errors.astype(float)])[-5000:]
        pending = self.last_request is not None and t < self.last_request + self.D + 1
        if t < C.WARMUP_END or t > C.T - 2 - self.D or pending or self.used >= self.K:
            if self.policy == "rccda":
                self.Q = max(0.0, self.Q - self.rate)          # no update possible: queue drains
            return False
        p = self.policy
        factor = self.pace(t) if p.startswith("paced") else 1.0
        drop = 0.0 if accuracy is None or self.ref_acc is None else self.ref_acc - accuracy
        if p == "periodic":
            go = t in self.schedule
        elif p.endswith("drift"):
            # the first decision time only completes the calibration
            go = t > C.WARMUP_END and score > self.mult * np.mean(self.warm_scores) * factor
        elif p.endswith("perf"):
            go = accuracy is not None and drop > self.delta * factor
        elif p == "rccda":
            if accuracy is None:                     # no feedback yet: nothing to estimate
                return False
            # drift-plus-penalty rule with unit cost: update if V * G_hat > Q + (1 - 2 * rate) / 2
            go = self.r["V"] * self.g_hat > self.Q + 0.5 * (1.0 - 2.0 * self.rate)
            self.Q = max(0.0, self.Q + (1.0 if go else 0.0) - self.rate)
        elif p == "adwin":
            cut = adwin_alarm(self.window, C.ADWIN_DELTA)
            go = cut is not None
            if go:
                self.window = self.window[cut:]
        else:
            go = False
        if go:
            if p != "periodic":
                self.alarms.append((t, drop))
            self.used += 1
            self.last_request = t
        return go
