# Retraining Under a Budget and Deployment Delay

**A replication and extension with budget-paced triggers.**

Deployed models degrade when data drifts, but retraining is not free: only a limited number of retrains **K** may be affordable, and a retrained model goes live only after a delay of **D** batches. This repository contains the code, results and IEEE-format manuscript (not yet published) that study *when* to spend a fixed retraining budget.

We compare periodic, ADWIN, label-free drift and performance triggers, plus **budget-paced** versions of the last two and an **RCCDA-style** baseline, on 15 segments of three public benchmarks and 30 synthetic streams with known drift (the main setting; an extended set of 31 real segments and 50 synthetic streams with label delay is reported separately below). Every policy is scored by its **regret against an exact hindsight-optimal schedule** that obeys the same K and D.

<p align="center">
  <img src="figures/main_results.png" alt="Mean regret per policy on real and synthetic streams" width="100%">
</p>

---

## Table of contents

1. [Key findings](#key-findings)
   - [Which policy, and when?](#which-policy-and-when)
2. [Repository layout](#repository-layout)
3. [Quick start](#quick-start)
   - [A one-stream example](#a-one-stream-example)
4. [Reproducing the paper](#reproducing-the-paper)
   - [Robustness checks](#robustness-checks)
5. [How it works](#how-it-works)
6. [The executable pipeline](#the-executable-pipeline)
   - [Add your own policy](#add-your-own-policy)
7. [Data](#data)
8. [Result files](#result-files)
9. [Tests, Docker and CI](#tests-docker-and-ci)
10. [Limitations and honest status](#limitations-and-honest-status)
11. [FAQ](#faq)

---

## Key findings

Mean regret versus the exact oracle, in percentage points (pp). Lower is better. Averaged over segments, K ∈ {2, 4, 8} and D ∈ {0, 1, 2, 4}.

| Policy | Real streams (15 segments) | Synthetic (30 streams) |
|---|---:|---:|
| **Paced drift** | **5.62** | 2.26 |
| Periodic | 5.93 | 2.42 |
| RCCDA-style (adapted) | 5.96 | 2.19 |
| Paced perf. | 6.22 | 2.13 |
| Random schedule | 6.50 | 2.76 |
| Perf. | 6.55 | 2.10 |
| ADWIN | 6.99 | 2.03 |
| Drift | 7.14 | 2.28 |
| Never retrain | 12.74 | 2.59 |

- **Any retraining beats never retraining on real data**, roughly halving the regret.
- **Budget pacing has the lowest mean regret on real streams, but the evidence is inconclusive.** Paced drift vs. unpaced drift is −1.52 pp (95% CI [−4.02, +0.93]); no paired comparison is significant after Holm correction.
- **The ordering is not robust.** Re-running with a longer window (W = 5, 10) or a logistic-regression learner makes *periodic* the best policy on real streams in 3 of 4 settings (paced drift is 1st, 5th, 4th, 2nd). Pacing still beats unpaced drift in **all 4** real-stream settings (−1.52, −0.91, −1.53, −0.84 pp). See [Robustness checks](#robustness-checks).
- **An RCCDA-style baseline does not change the picture.** Paced drift vs. RCCDA-style on real streams is −0.34 pp (95% CI [−1.68, +0.89], not significant). Gains tuned on synthetic streams (best cell: Kp = 2, Kd = 0) reach 1.95 pp there but 6.78 pp on real streams.
- **No policy wins everywhere.** The best policy changes with dataset, budget K and delay D. Periodic retraining remains a strong baseline.
- **A false alarm costs more when the budget is small:** 0.84 pp at K=2, 0.36 pp at K=4 and 0.13 pp at K=8. A longer delay does not generally make it costlier.
- **Measured compute latency in the pipeline is below 2 s**, so it corresponds to D = 0 for any batch period longer than that. The policy ranking changes across *assumed* delays.
- **Differences vanish when nothing drifts:** the spread between policies is 0.19 pp on stationary streams versus 1.67–3.97 pp when the concept really changes.

Paired differences with confidence intervals:

<p align="center">
  <img src="figures/paced_vs_unpaced.png" alt="Paired regret differences between paced and unpaced policies" width="100%">
</p>

> The table above is the main setting: histogram gradient boosting, window 3, immediate labels. The robustness checks vary the window and the learner. See [Limitations](#limitations-and-honest-status).

---

## Which policy, and when?

Lowest mean regret (pp) on the extended set, by label delay L. `?` = not clearly better than the runner-up; `A / B` = within 0.25 pp.

| Streams | n | L = 0 | L = 2 | L = 4 |
|---|---:|---|---|---|
| All real | 31 | Paced drift (6.56)? | Drift / Paced drift (6.65)? | ADWIN (6.77)? |
| All synthetic | 50 | RCCDA-style / Drift (2.04)? | Drift / Paced perf. (2.01)? | Drift (2.12)? |
| Electricity | 5 | Paced perf. / Paced drift (4.96)? | Paced perf. / ADWIN (5.38)? | ADWIN (5.37)? |
| Covertype | 9 | Periodic (5.99) | Periodic (6.75)? | Periodic (7.08)? |
| Airlines | 8 | Paced perf. / RCCDA-style (2.87)? | ADWIN (2.88)? | ADWIN (3.07) |
| Weather | 3 | Never retrain / ADWIN (2.02)? | Never retrain / ADWIN (1.76)? | Never retrain / ADWIN (1.76)? |
| Rialto | 6 | Never retrain (9.91)? | Never retrain (8.50)? | Never retrain (8.46) |
| No concept drift | 10 | Paced drift / Periodic (0.38)? | Periodic / RCCDA-style (0.35)? | Periodic / RCCDA-style (0.37)? |
| Concept drift | 40 | RCCDA-style / Drift (2.45)? | Drift / Paced perf. (2.40)? | Drift (2.54)? |

The full breakdown (drift type, dataset, budget K, delay D, cost of staleness, window, learner) is in [`results/decision_table.md`](results/decision_table.md) ([CSV](results/decision_table.csv)). It is **exploratory**: each factor is examined separately, and the best policy was chosen from the same data.

---

## Repository layout

```
.
├── src/
│   ├── config.py            # constants: T, W, K and D grids, thresholds; env switches BPR_W, BPR_MODEL
│   ├── data.py              # real-stream segments and the synthetic generator
│   ├── models.py            # models (boosting, logistic regression), KS drift score, accuracy tables
│   ├── policies.py          # Controller: periodic, ADWIN, drift, perf, paced variants, RCCDA-style
│   ├── simulate.py          # table-lookup simulator and the exact oracle (DP)
│   ├── run_experiments.py   # runs the full grid (and the RCCDA gain grid), writes results/*.csv
│   ├── analyze.py           # statistics, LaTeX tables and paper figures
│   ├── analyze_extended.py  # summaries of the extended (label delay, more data) experiments
│   └── pipeline.py          # executable serve / monitor / retrain / deploy pipeline
├── tests/test_core.py       # oracle vs brute force, constraints, no early deployment, second learner + RCCDA
├── results/                 # CSV outputs behind every table and figure
│   ├── decision_table.md    # which policy wins, by factor (also .csv)
│   └── variants/            # W=5, W=10 and logistic-regression runs (robustness checks)
├── figures/                 # presentation figures (PNG)
├── paper/                   # manuscript: IEEE LaTeX source, generated tables, main.pdf
├── data/                    # download script and checksums (datasets not bundled)
├── plotting.py              # shared matplotlib helpers
├── summary_results.py       # draws the results figures
├── trace_policy.py          # batch-by-batch trace of one policy on one stream
├── demo_oracle.py           # oracle vs. policies on a single stream
├── run_extended.sh          # label delay, more real data, more drift types -> results/extended/
├── run_robustness.sh        # runs the three robustness variants into results/variants/
├── Dockerfile
└── requirements.txt
```

---

## Quick start

Requires Python 3.13 (the version used for the reported results). All dependencies are pinned in `requirements.txt`.

```bash
git clone https://github.com/SamarMahmoud10/budget-paced-retraining
cd budget-paced-retraining

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Try it without any dataset.** The synthetic stream is generated on the fly:

```bash
# Oracle versus four policies on one stream (about a second)
python demo_oracle.py

# Batch-by-batch trace: why a policy retrains, and when
# (prints the decisions and saves figures/trace_paced-drift_abrupt_0_K4_D1.png)
python trace_policy.py paced-drift abrupt 0 4 1

# Run the executable pipeline end to end
python -m src.pipeline --smoke --out pipeline_run
```

**Draw the result figures** from the bundled `results/` files:

```bash
python summary_results.py              # saves figures/main_results.png and figures/paced_vs_unpaced.png
python summary_results.py --no-show    # save only (servers, no display)
python summary_results.py --table      # also print the text table
```

`trace_policy.py` arguments are `policy kind seed K D`, plus `--no-show` to save the figure without opening a window. Policies: `never`, `periodic`, `adwin`, `drift`, `paced-drift`, `perf`, `paced-perf`, `rccda` (`rccda` has no signal panel because its trigger is a queue, not a threshold). Drift kinds: `stationary`, `virtual`, `concept`, `abrupt`, `gradual`, `recurring`.

### A one-stream example

`python trace_policy.py paced-drift abrupt 0 4 1` runs one synthetic stream (concept changes at batches 22, 33 and 44, 10% label noise, K = 4, D = 1) and saves this trace. Grey lines mark the true drifts, triangles up are the policy's retrain requests, triangles down are the oracle's.



`python demo_oracle.py` and `trace_policy.py` give, on that same stream:

| Policy | Mean accuracy | Retrain batches |
|---|---:|---|
| Oracle (hindsight) | 84.1% | 23, 34, 45, 47 |
| ADWIN | 80.5% | 22 |
| Drift | 79.8% | 22, 24, 33, 35 |
| Periodic | 79.5% | 13, 26, 38, 51 |
| Never retrain | 79.5% | none |
| RCCDA-style | 77.6% | 22, 24, 33, 42 |
| Paced drift | 78.3% | 22, 24, 33, 39 |

The oracle retrains one batch after each drift. Periodic spends its first retrain before any drift and its others several batches late. Paced drift spends its budget before the last drift at batch 44, so it has nothing left for it. **One stream is a demonstration, not evidence:** ADWIN wins here partly by luck, and the real comparison is the aggregate in [Key findings](#key-findings).

---

## Reproducing the paper

```bash
sh data/download.sh                                  # needs git; on Windows use Git Bash or WSL
(cd data && sha256sum -c SHA256SUMS)                 # verify the downloaded files

python -m pytest -q tests

OMP_NUM_THREADS=1 python -m src.run_experiments      # full grid, about 9 minutes on 2 vCPUs
OMP_NUM_THREADS=1 python -m src.pipeline --validate  # pipeline vs. simulator, 21 runs
sh run_robustness.sh                                 # optional: window 5/10 and logistic regression, about 45 minutes
python -m src.analyze                                # statistics, tables, paper figures (uses the variants if present)

cd paper && latexmk -pdf main.tex
```

Accuracy results reproduced exactly on a rerun (adding the RCCDA-style policy left all earlier rows identical). Latency numbers depend on the machine.

### More realistic experiments (extended scope)

Three additions make the setting closer to practice. They run separately (`sh run_extended.sh`, about 20 minutes) and do not change the paper's main results:

| Addition | What it is |
|---|---|
| **Label delay L ∈ {0, 2, 4}** | the label of batch t arrives after batch t+L, so a retrain at t trains on the window ending at t−L, and the performance-based triggers (perf., ADWIN, RCCDA-style) see accuracy L batches late. The oracle uses the same rule. Not supported by `src/pipeline.py` (L = 0 only). |
| **More real data** | 31 segments instead of 15: Electricity 5, Covertype 9, Airlines 8, **Weather 3** (scikit-multiflow copy), **Rialto 6** (driftDatasets, V. Losing et al.) |
| **More drift types** | four extra synthetic regimes: `single` (one change), `frequent` (change every 6 batches), `incremental` (slow ramp), `seasonal` (smooth cycle of 20 batches), five seeds each |

Environment variables: `BPR_SCOPE=extended`, `BPR_LABEL_DELAYS=0,2,4`. Outputs: `results/extended/` (`runs.csv`, `summary_mean_regret.csv`, `summary_by_regime.csv`, `paced_vs_periodic.csv`, `segment_wins.csv`) and `figures/extended_paced_vs_periodic.png`; `python -m src.analyze_extended` prints the tables.

### Robustness checks

The paper's main setting (window 3, gradient boosting) is one choice among many, so three variants are rerun with everything else fixed. They are switched by environment variables:

| Variable | Values | Effect |
|---|---|---|
| `BPR_W` | `3` (default), `5`, `10` | training window; warm-up end becomes W + 4 |
| `BPR_MODEL` | `hgb` (default), `logreg` | boosting or standardised logistic regression |
| `BPR_OUT` | a folder | where `run_experiments` writes its CSVs |

`run_robustness.sh` runs the main grid plus the three variants (`results/variants/w5`, `w10`, `logreg`); `python -m src.analyze` then writes `results/robustness_summary.csv` and the robustness tables of the paper.

```bash
BPR_W=5 BPR_OUT=results/variants/w5 OMP_NUM_THREADS=1 python -m src.run_experiments   # one variant by hand
```

Mean regret in pp (real streams) and the rank of each policy among the seven active ones:

| Setting | Best policy | Paced drift (rank) | Periodic | Paced − unpaced drift | Spearman vs. main ranking |
|---|---|---:|---:|---:|---:|
| Main (W=3, boosting) | Paced drift | 5.62 (1) | 5.93 | −1.52 | 1.00 |
| W = 5 | Periodic | 5.73 (5) | 4.89 | −0.91 | 0.61 |
| W = 10 | Periodic | 4.18 (4) | 3.78 | −1.53 | 0.75 |
| Logistic regression | Periodic | 5.91 (2) | 5.66 | −0.84 | 0.57 |

On synthetic streams the winner is ADWIN or perf. in every setting, periodic is last (7th) in all four, and with longer windows pacing *hurts* drift (+0.27 pp at W = 5, +0.55 pp at W = 10). The robust conclusion is therefore small: pacing helps unpaced drift on real streams in every variant, but no policy is reliably best.

---

## How it works

### Problem setting

A stream segment has **T = 60** batches. Each batch is predicted by the serving model first, then its labels are revealed.

- A retrain requested after batch *t* trains on batches *t−2 … t* (window **W = 3**).
- It serves from batch **t + 1 + D**. Until then the old model serves and no new request is accepted.
- At most **K** retrains are allowed (K ∈ {2, 4, 8}, D ∈ {0, 1, 2, 4}).
- Batches 0–2 train the initial model, batches 3–7 are a warm-up, and accuracy is averaged over batches 8–59.

### Policies

| Policy | Trigger |
|---|---|
| `never` | keep the initial model |
| `random` | mean over 100 feasible random schedules with K retrains |
| `periodic` | K requests at the midpoints of K equal parts of the decision range |
| `adwin` | ADWIN cut test on the serving model's error stream (δ = 0.002) |
| `drift` | label-free: mean Kolmogorov–Smirnov score between training window and current batch exceeds 1.5 × the warm-up mean |
| `perf` | accuracy dropped by more than 0.05 below the first batch the serving model answered |
| `paced-drift`, `paced-perf` | same triggers, with the threshold scaled by a pacing factor |
| `rccda` | **RCCDA-style** (adapted from Piaseczny et al., NeurIPS 2025): a Lyapunov drift-plus-penalty rule. See below |

**Budget pacing.** The threshold is multiplied by

```
f_t = clip( time_left / budget_left , 0.75 , 2 )
```

so the threshold rises when budget is scarce relative to the remaining time, and falls when it is plentiful. This is a heuristic with no optimality guarantee.

**RCCDA-style baseline.** A virtual queue Q tracks budget use. The loss estimate is `g = Kp·(loss − min loss) + Kd·(loss − previous loss)` with loss = 1 − accuracy, and a retrain is requested when `V·g > Q + ½(1 − 2λ̄)`, where λ̄ = K / (number of decision slots) is the target rate (V = 10, Kp = 1, Kd = 0.1). After each slot `Q ← max(0, Q + go − λ̄)`; when decisions are blocked (warm-up, pending retrain, budget spent) the queue drains by λ̄. **This is our adaptation to a fixed K and a deployment delay, not a reproduction** of the original method or its guarantees. The gains were also scanned over a grid (Kp ∈ {0.25, 0.5, 1, 2, 4} × Kd ∈ {0, 0.1, 0.5}) and recorded in `results/sensitivity.csv`.

### Oracle and regret

The oracle picks at most K feasible request times that maximize mean accuracy with full hindsight, using dynamic programming over (retrains used, last request time) in O(K·T²). It is a *reference*, not a deployable policy. Unit tests compare it with brute force.

**Regret** = 100 × (oracle accuracy − policy accuracy), in pp.

### Cost of a false alarm

On synthetic streams the concept is known. The cost of one false alarm is the average drop in oracle accuracy when a retrain at a time where nothing changed is *forced* into the schedule and all other retrains are re-planned optimally.

### Synthetic streams

SEA-style generator: `x_i ~ U(0, 10)` for i = 0, 1, 2, label `[x0 + x1 ≤ θ]`, with 10% label noise and 1000 samples per batch. Six types, five seeds each:

| Type | Drift |
|---|---|
| stationary | θ = 9 throughout |
| virtual | only the irrelevant feature `x2` shifts |
| concept | θ moves 9 → 12 → 8 → 11 near batches 20, 33, 46 (±3) |
| abrupt | as concept, with `x0` also shifted by 0.6 (θ − 9) |
| gradual | as abrupt, mixed in over eight batches |
| recurring | θ alternates between 9 and 12 every 12 batches |

### Model

scikit-learn `HistGradientBoostingClassifier` (40 iterations, 15 leaves, learning rate 0.1, fixed seed). The second learner (`BPR_MODEL=logreg`) is `StandardScaler` + `LogisticRegression(max_iter=200)`.

### Statistics

The unit is a segment. We report the paired mean difference, a bootstrap 95% interval and a two-sided Wilcoxon signed-rank test, Holm-corrected over the comparisons of each stream group (six, including paced drift vs. RCCDA-style). Thresholds were fixed before the runs and not tuned afterwards.

---

## The executable pipeline

`src/pipeline.py` is a small MLOps loop that trains and serves real models. It uses **the same `Controller` class as the simulator**, so the two cannot drift apart.

```mermaid
flowchart LR
    A[Serve<br/>predict batch] --> B[Monitor<br/>accuracy + KS drift score]
    B --> C{Budget controller<br/>retrain?}
    C -- no --> A
    C -- yes --> D[Train<br/>last 3 batches]
    D --> E[Validate<br/>sanity check]
    E --> F[Register<br/>model-NNN.pkl]
    F --> G[Wait D batches]
    G --> H[Deploy<br/>atomic swap]
    H --> A
```

| Stage | What happens |
|---|---|
| Serve | the current model predicts the batch; labels arrive afterwards and accuracy is computed |
| Monitor | drift score (KS) and error are computed and logged to `events.jsonl` |
| Decide | the `Controller` decides from the policy and remaining budget |
| Train | a new model is fitted on the last 3 batches |
| Validate | a sanity check on training data, **logged but non-gating** |
| Register | the model is saved as a versioned file `model-NNN.pkl` |
| Deploy | after D batches the `current` pointer is switched with a temp file plus `os.replace`, which is atomic |

Every stage is timed and saved to `results/pipeline_latency.csv`. Typical median latencies on a 2-vCPU VM: train about 16–340 ms (by dataset), validate 1–17 ms, register and deploy about 1–2 ms each, and a cold start (new process loads data, trains, saves) about 1 s.

**Validation.** `python -m src.pipeline --validate` runs 21 configurations (3 datasets × 7 policies: periodic, ADWIN, drift, perf., paced drift, paced perf., RCCDA-style) through the pipeline and through the simulator. Accuracy and retrain times were **identical in all 21 runs** (`results/pipeline_validation.csv`), so the simulator behind every reported number reproduces the pipeline exactly.

```bash
python -m src.pipeline --smoke --out pipeline_run                      # synthetic data, no download
python -m src.pipeline --dataset electricity --policy paced-drift -K 4 -D 1
```

Options: `--dataset` (`electricity`, `covertype`, `airlines`), `--segment`, `--policy`, `-K`, `-D`, `--out`.

> The registry stores models with `pickle`. Only load model files you created yourself.

### Add your own policy

The same `Controller` drives the simulator and the pipeline, so one change is enough for both.

1. Add the name to `POLICIES` in `src/policies.py`.
2. Add a branch in `Controller.observe` that sets `go` (`True` requests a retrain). It receives the batch index `t`, the serving model's accuracy, its drift score and the per-sample errors. The warm-up, the budget K and the delay D are enforced *before* your branch, so a policy cannot overspend.
   ```python
   elif p == "my-policy":
       go = accuracy < 0.70        # example rule
   ```
3. Add the display name to `NAMES` in `plotting.py` and to `NAMES` and `ORDER` in `src/analyze.py`.
4. Run `python -m pytest -q tests`. The tests loop over `POLICIES` and check that your policy respects K and D and never beats the oracle.
5. Compare it with the others: `python demo_oracle.py`, or rerun `python -m src.run_experiments` for the full grid.

---

## Data

Real streams are public copies of **Electricity**, **Covertype** and **Airlines** from the [scikit-multiflow streaming-datasets](https://github.com/scikit-multiflow/streaming-datasets) repository. They are **not bundled**; `data/download.sh` fetches them and `data/SHA256SUMS` lets you verify the files.

Each dataset yields five non-overlapping, evenly spaced segments of 60 batches (150 samples per batch for Electricity, 1000 otherwise). Drift is monitored on all six Electricity inputs, the ten quantitative Covertype attributes, and day, time and length for Airlines.

---

## Result files

| File | Contents |
|---|---|
| `results/runs.csv` | one row per (segment, K, D, policy): accuracy, regret, retrains used, wasted retrains, request times |
| `results/comparisons.csv` | paired differences, bootstrap intervals, Wilcoxon and Holm-corrected p-values |
| `results/false_alarm_cost.csv` | cost of a forced false alarm per synthetic stream, K and D |
| `results/sensitivity.csv` | regret under different threshold settings and the RCCDA Kp/Kd grid |
| `results/robustness_summary.csv` | ranking, paced-vs-unpaced and paced-vs-periodic differences for each window/learner variant |
| `results/extended/` | the extended experiments: runs (with a `label_delay` column) and summaries |
| `results/decision_table.md`, `.csv` | best policy by stream type, budget, delay, label delay, window and learner (exploratory) |
| `results/variants/{w5,w10,logreg}/` | `runs.csv`, `sensitivity.csv`, `false_alarm_cost.csv`, `segments.csv` of each variant |
| `results/segments.csv` | per-segment fit time, no-change predictor accuracy, best oracle accuracy at K=8 |
| `results/pipeline_latency.csv` | per-stage pipeline latency and cold start |
| `results/pipeline_validation.csv` | pipeline vs. simulator, 21 runs |

---

## Tests, Docker and CI

```bash
python -m pytest -q tests
```

| Test | Checks |
|---|---|
| `test_oracle_matches_brute_force` | the DP oracle equals exhaustive search, including forced retrain times |
| `test_policies_respect_budget_delay_and_oracle` | no policy exceeds K, violates the delay or beats the oracle |
| `test_no_leakage_new_model_serves_after_delay` | a new model never serves before `t + 1 + D` |
| `test_label_delay_oracle_and_constraints` | with label delay the oracle equals brute force and policies respect K, D and the oracle |
| `test_extended_drift_kinds_are_new_and_original_seeds_unchanged` | the four new drift types exist and the original streams are unchanged |
| `test_second_learner_and_rccda_run` | the logistic-regression learner fits and predicts; the RCCDA-style queue stays non-negative and respects K |

A `Dockerfile` (runs the pipeline smoke demo) and a GitHub Actions workflow (tests plus smoke run) are provided. The GitHub Actions workflow (install, tests, smoke run) **has run successfully on GitHub** (3 green runs, the latest on commit `e59aaa6`). The **Docker image was built and run successfully** (`docker build` and `docker run` completed without errors).

```bash
docker build -t budget-retraining .
docker run --rm budget-retraining
```

---

## Limitations and honest status

- `.github/workflows/ci.yml` has run successfully on GitHub Actions; the `Dockerfile` was built and run successfully. Both target Python 3.12; reported results used Python 3.13.
- MLflow logging is an optional hook, exercised **once** on the smoke run with a SQLite backend (`MLFLOW_TRACKING_URI=sqlite:///mlflow.db`); the default file store is deprecated in current MLflow. Reported runs log to JSON lines.
- The RCCDA baseline is an **adaptation** (see [Policies](#policies)), not a reproduction. Cara and the forecaster of Regol et al. are **not implemented**.
- Two learners (gradient boosting, logistic regression) and windows 3, 5 and 10 were tested; other model families, adaptive windows and partial updates were not, and non-unit retrain costs were not studied. Label delay (L = 0, 2, 4) is studied only in the extended simulator experiments; the executable pipeline supports L = 0 only. Other hyperparameters were fixed beforehand and not tuned.
- 15 real segments give limited statistical power, and segments from one dataset are not fully independent.
- The oracle uses hindsight (including label noise), so zero regret is not attainable in practice.
- Synthetic results come from one generator family. On real streams, a previous-label predictor beats every model here on Electricity and Covertype, so results compare *retraining policies for one model family*, not the best possible stream predictors.
- Measured latency excludes queueing, human approval, canary periods and label delay.
- `paper/IEEEtran.cls` is version 1.7a from a public GitHub copy. Overleaf and recent TeX distributions ship 1.8b; delete the local copy to use it (page layout may shift).

---


---

## FAQ

**Why a simulator instead of only the pipeline?**
For every segment, the accuracy of a model trained at every possible time on every later batch is computed once. Each policy run is then a table lookup, so the full grid (9 policies × K × D × 45 streams) takes about 9 minutes. The pipeline reproduced the simulator exactly in all 21 validation runs, so nothing is lost.

**Why compare against an oracle that sees the future?**
It gives a fixed ceiling under the same K and D, so "regret" has a clear meaning. It cannot be deployed, and zero regret is not attainable (the oracle also exploits label noise).

**Budget pacing is not significant, so why is it in the paper?**
Reporting a promising but inconclusive result is the honest outcome here. The ablation also shows that part of the gain comes simply from spending budget that the fixed threshold leaves unused.

**Why does a longer delay not always make a false alarm costlier?**
A longer delay also reduces what the oracle itself can gain from well-timed retrains. This explanation is plausible but was not tested separately.

**Can I use my own stream?**
Yes. `src/data.py` builds each segment as an object with per-batch features, labels and the monitored drift columns. Build one the same way, and `build_tables` plus the policies and the oracle work on it unchanged.
