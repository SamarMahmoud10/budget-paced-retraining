"""Model training and the per-segment lookup tables used by the simulator."""
import time
import numpy as np
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from . import config as C


class Constant:
    """Fallback when a training window holds a single class."""
    def __init__(self, label): self.label = label
    def predict(self, X): return np.full(len(X), self.label)


def train_window(seg, t):
    X = np.vstack(seg.X[t - C.W + 1:t + 1])
    y = np.concatenate(seg.y[t - C.W + 1:t + 1])
    return X, y


def fit(X, y):
    if len(np.unique(y)) == 1:
        return Constant(y[0])
    if C.MODEL_KIND == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=200)).fit(X, y)
    return HistGradientBoostingClassifier(**C.MODEL).fit(X, y)


def drift_score(seg, reference, b):
    """Mean two-sample Kolmogorov-Smirnov statistic over the monitored features."""
    return float(np.mean([ks_2samp(reference[:, j], seg.X[b][:, j], method="asymp").statistic
                          for j in seg.drift_cols]))


def build_tables(seg):
    """For every training time m: accuracy, errors and drift score on every later batch."""
    acc = np.full((C.T, C.T), np.nan)
    score = np.full((C.T, C.T), np.nan)
    errors, fit_s = {}, []
    for m in range(C.W - 1, C.T - 1):
        X, y = train_window(seg, m)
        t0 = time.perf_counter()
        model = fit(X, y)
        fit_s.append(time.perf_counter() - t0)
        for b in range(m + 1, C.T):
            wrong = model.predict(seg.X[b]) != seg.y[b]
            errors[m, b] = wrong
            acc[m, b] = 1.0 - wrong.mean()
            score[m, b] = drift_score(seg, X, b)
    return dict(acc=acc, score=score, errors=errors, fit_s=np.array(fit_s))
