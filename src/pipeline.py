"""A deliberately small, executable retraining pipeline:
data stream -> monitor -> budget controller -> train -> validate -> register -> deploy.

It trains and serves real models, keeps the old model live for D batches, stores every
model as a versioned artifact, swaps an atomic 'current' pointer, logs to JSON lines
(and to MLflow when it is installed), and times every stage.

Usage:  python -m src.pipeline --dataset electricity --policy paced-drift -K 4 -D 1
        python -m src.pipeline --validate      (21 runs, compared with the simulator)
        python -m src.pipeline --smoke         (synthetic data only, used by CI)
"""
import argparse, json, os, pickle, subprocess, sys, tempfile, time
import numpy as np
import pandas as pd
from . import config as C
from .data import real_segments, synthetic_segment
from .models import train_window, fit, drift_score, build_tables
from .policies import Controller
from . import simulate as S

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


class Tracker:
    def __init__(self, root, params):
        self.f = open(os.path.join(root, "events.jsonl"), "a")
        try:
            import mlflow
            self.mlflow = mlflow
            mlflow.start_run()
            mlflow.log_params(params)
        except ImportError:
            self.mlflow = None
        self.log("params", **params)

    def log(self, event, step=None, **values):
        self.f.write(json.dumps(dict(event=event, step=step, **values)) + "\n")
        if self.mlflow and step is not None:
            self.mlflow.log_metrics({f"{event}.{k}": float(v) for k, v in values.items()}, step=step)

    def close(self):
        self.f.close()
        if self.mlflow:
            self.mlflow.end_run()


class Registry:
    def __init__(self, root):
        self.root = os.path.join(root, "registry")
        os.makedirs(self.root, exist_ok=True)

    def register(self, version, model, reference):
        path = os.path.join(self.root, f"model-{version:03d}.pkl")
        with open(path, "wb") as f:
            pickle.dump(dict(version=version, model=model, reference=reference), f)
        return path

    def deploy(self, path):
        tmp = os.path.join(self.root, "current.tmp")
        with open(tmp, "w") as f:
            f.write(path)
        os.replace(tmp, os.path.join(self.root, "current"))      # atomic swap

    def current(self):
        with open(os.path.join(self.root, "current")) as f:
            path = f.read()
        with open(path, "rb") as f:          # artifacts are produced by this process only
            return pickle.load(f)


def build_model(seg, t, registry, tracker):
    timing = {}
    t0 = time.perf_counter()
    X, y = train_window(seg, t)
    model = fit(X, y)
    timing["train_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    sanity = float((model.predict(X) == y).mean())               # non-gating check
    timing["validate_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    path = registry.register(t, model, X)
    timing["register_s"] = time.perf_counter() - t0
    tracker.log("model", t, sanity_accuracy=sanity, **timing)
    return path, timing


def run(seg, policy, K, D, root):
    os.makedirs(root, exist_ok=True)
    tracker = Tracker(root, dict(segment=seg.name, policy=policy, K=K, D=D, **C.MODEL))
    registry = Registry(root)
    timings, scored, times = [], [], []
    path, _ = build_model(seg, C.W - 1, registry, tracker)
    registry.deploy(path)
    ctl, pending = Controller(policy, K, D), None
    for b in range(C.W, C.T):
        if pending and b >= pending[0] + 1 + D:                  # delay has elapsed
            t0 = time.perf_counter()
            registry.deploy(pending[1])
            registry.current()
            pending[2]["deploy_s"] = time.perf_counter() - t0
            timings.append(pending[2])
            pending = None
        live = registry.current()
        errors = live["model"].predict(seg.X[b]) != seg.y[b]     # test, then train
        accuracy = 1.0 - errors.mean()
        score = drift_score(seg, live["reference"], b)
        tracker.log("serve", b, accuracy=accuracy, drift_score=score, model=live["version"])
        if b >= S.EVAL_START:
            scored.append(accuracy)
        if ctl.observe(b, live["version"], accuracy, score, errors):
            path, timing = build_model(seg, b, registry, tracker)
            pending = (b, path, timing)
            times.append(b)
    tracker.close()
    return float(np.mean(scored)), times, timings


def cold_start_latency(seg, repeats=5):
    """Wall-clock time of a fresh process that loads data, trains, validates and deploys."""
    X, y = train_window(seg, 20)
    out = []
    with tempfile.TemporaryDirectory() as d:
        np.savez(os.path.join(d, "w.npz"), X=X, y=y)
        code = ("import sys,numpy as np,pickle,os;from src.models import fit;d=sys.argv[1];"
                "z=np.load(os.path.join(d,'w.npz'));m=fit(z['X'],z['y']);"
                "(m.predict(z['X'])==z['y']).mean();"
                "pickle.dump(m,open(os.path.join(d,'m.tmp'),'wb'));"
                "os.replace(os.path.join(d,'m.tmp'),os.path.join(d,'m.pkl'))")
        for _ in range(repeats):
            t0 = time.perf_counter()
            subprocess.run([sys.executable, "-c", code, d], check=True,
                           cwd=os.path.join(os.path.dirname(__file__), ".."))
            out.append(time.perf_counter() - t0)
    return out


def validate():
    rows, lat = [], []
    for dataset in ("electricity", "covertype", "airlines"):
        seg = next(real_segments(dataset))
        tab = build_tables(seg)
        for policy in ("periodic", "adwin", "drift", "perf", "paced-drift", "paced-perf", "rccda"):
            with tempfile.TemporaryDirectory() as d:
                acc, times, timings = run(seg, policy, 4, 1, d)
            sim_times, _ = S.run_policy(tab, policy, 4, 1)
            sim_acc = S.mean_accuracy(tab["acc"], sim_times, 1)
            rows.append(dict(dataset=dataset, policy=policy, pipeline_acc=acc,
                             simulator_acc=sim_acc, abs_diff=abs(acc - sim_acc),
                             same_times=times == sim_times, retrains=len(times)))
            lat += [dict(dataset=dataset, **t) for t in timings]
        for s in cold_start_latency(seg):
            lat.append(dict(dataset=dataset, cold_start_s=s))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "pipeline_validation.csv"), index=False)
    pd.DataFrame(lat).to_csv(os.path.join(OUT, "pipeline_latency.csv"), index=False)
    print(pd.DataFrame(rows).to_string())
    print(pd.DataFrame(lat).groupby("dataset").median().T.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="electricity")
    ap.add_argument("--segment", type=int, default=0)
    ap.add_argument("--policy", default="paced-drift")
    ap.add_argument("-K", type=int, default=4)
    ap.add_argument("-D", type=int, default=1)
    ap.add_argument("--out", default="pipeline_run")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.validate:
        validate()
    else:
        seg = synthetic_segment("abrupt", 0) if a.smoke else \
            list(real_segments(a.dataset))[a.segment]
        acc, times, _ = run(seg, a.policy, a.K, a.D, a.out)
        print(f"{seg.name} {a.policy} K={a.K} D={a.D}: accuracy={acc:.4f} retrains at {times}")
