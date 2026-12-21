"""Stream segments: three public benchmarks plus controlled synthetic streams."""
import os
from dataclasses import dataclass
import numpy as np
import pandas as pd
from . import config as C

DATA_DIR = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(__file__), "..", "data"))
REAL = {"electricity": ("elec.csv", "class"),
        "covertype": ("covtype.csv", "Cover_Type"),
        "airlines": ("airlines.csv", "Delay"),
        "weather": ("weather.csv", "target"),
        "rialto": ("rialto.data", "rialto.labels")}      # rialto: features and labels are two files
MAIN_REAL = ("electricity", "covertype", "airlines")
SYN_KINDS = ("stationary", "virtual", "concept", "abrupt", "gradual", "recurring")
# extended drift regimes: rare (one change), frequent, incremental (continuous ramp) and seasonal (smooth cycle).
# They are appended, so the random seeds of the original six kinds are unchanged.
SYN_KINDS_EXT = ("single", "frequent", "incremental", "seasonal")
ALL_SYN_KINDS = SYN_KINDS + SYN_KINDS_EXT


def real_names():
    return MAIN_REAL if C.SCOPE == "main" else tuple(C.EXT_SEGMENTS)


def syn_kinds():
    return SYN_KINDS if C.SCOPE == "main" else ALL_SYN_KINDS


@dataclass
class Segment:
    dataset: str
    name: str
    X: list             # T arrays of features
    y: list             # T arrays of labels
    drift_cols: list    # columns monitored by the label-free detector
    concept: np.ndarray = None   # synthetic only: mean decision threshold per batch


def real_segments(dataset):
    fname, target = REAL[dataset]
    if dataset == "rialto":
        Xdf = pd.read_csv(os.path.join(DATA_DIR, fname), sep=r"\s+", header=None)
        y = pd.read_csv(os.path.join(DATA_DIR, target), header=None)[0].to_numpy()
    else:
        df = pd.read_csv(os.path.join(DATA_DIR, fname))
        y = df[target].to_numpy()
        Xdf = df.drop(columns=[target])
    cols = list(Xdf.columns)
    n_seg = C.N_SEGMENTS if C.SCOPE == "main" else C.EXT_SEGMENTS[dataset]
    if dataset == "covertype":
        drift = list(range(10))                       # the ten quantitative attributes
    elif dataset == "airlines":
        drift = [cols.index(c) for c in ("DayOfWeek", "Time", "Length")]
    else:
        drift = list(range(len(cols)))
    X = Xdf.to_numpy(dtype=np.float64)
    bs = C.BATCH[dataset]
    length = C.T * bs
    stride = (len(Xdf) - length) // (n_seg - 1)
    stride = max(stride, 0)
    assert stride >= length or len(Xdf) >= n_seg * length, "segments overlap"
    for s in range(n_seg):
        a = s * stride
        yield Segment(dataset, f"{dataset}-{s}",
                      [X[a + i * bs:a + (i + 1) * bs] for i in range(C.T)],
                      [y[a + i * bs:a + (i + 1) * bs] for i in range(C.T)], drift)


def synthetic_segment(kind, seed):
    """SEA-style stream: y = [x0 + x1 <= theta], 10% label noise, x2 irrelevant."""
    rng = np.random.default_rng(1000 * ALL_SYN_KINDS.index(kind) + seed)
    n = C.BATCH["synthetic"]
    points = [int(p + rng.integers(-3, 4)) for p in (20, 33, 46)]
    thetas = [9.0, 12.0, 8.0, 11.0]
    X, Y, concept = [], [], []
    for b in range(C.T):
        k = sum(b >= p for p in points)
        theta = np.full(n, 9.0)
        shift = np.zeros(n)
        if kind in ("concept", "abrupt"):
            theta[:] = thetas[k]
        elif kind == "gradual":
            # each new concept is phased in over 8 batches
            for j, p in enumerate(points):
                share = np.clip((b - p + 1) / 8.0, 0, 1)
                theta[rng.random(n) < share] = thetas[j + 1]
        elif kind == "recurring":
            theta[:] = 12.0 if (b // 12) % 2 else 9.0
        elif kind == "single":                    # one abrupt change, mid-stream
            theta[:] = 12.0 if b >= 30 + (points[1] - 33) else 9.0
        elif kind == "frequent":                  # an abrupt change every 6 batches
            theta[:] = (9.0, 12.0, 8.0, 11.0)[(b // 6) % 4]
        elif kind == "incremental":               # continuous ramp 9 -> 12 over batches 15..45, then flat
            theta[:] = 9.0 + 3.0 * np.clip((b - 15) / 30.0, 0, 1)
        elif kind == "seasonal":                  # smooth cycle with period 20 batches
            theta[:] = 10.5 + 1.5 * np.sin(2 * np.pi * b / 20.0)
        if kind in ("abrupt", "gradual", "recurring") + SYN_KINDS_EXT:
            shift = (theta - 9.0) * 0.6          # covariates move with the concept
        x = rng.uniform(0, 10, size=(n, 3))
        x[:, 0] += shift
        if kind == "virtual":
            x[:, 2] += (0.0, 3.0, -2.0, 1.5)[k]  # input drift with no effect on y
        label = (x[:, 0] + x[:, 1] <= theta).astype(int)
        flip = rng.random(n) < 0.10
        label[flip] = 1 - label[flip]
        X.append(x); Y.append(label); concept.append(theta.mean())
    return Segment("synthetic", f"syn-{kind}-{seed}", X, Y, [0, 1, 2], np.array(concept))


def all_segments():
    for d in real_names():
        yield from real_segments(d)
    for k in syn_kinds():
        for s in C.SYN_SEEDS:
            yield synthetic_segment(k, s)
