"""All experimental constants. Fixed before the experiments were run.
Robustness runs override three of them through environment variables; the defaults reproduce the paper:
  BPR_W      training window in batches (default 3); the warm-up is W + 4 batches long
  BPR_MODEL  "hgb" (histogram gradient boosting, default) or "logreg" (standardised logistic regression)
  BPR_OUT    directory for the results CSV files (default: results/)
Realism extensions (off by default, so the defaults reproduce the paper):
  BPR_SCOPE         "main" (default) or "extended": more real datasets/segments and more synthetic drift types
  BPR_LABEL_DELAYS  comma-separated label delays L in batches (default "0"): the label of batch t is
                    known only after batch t+L, so models are trained on batches that are L older and
                    performance-based triggers see accuracy L batches late"""
import os
T = 60                  # batches per stream segment
W = int(os.environ.get("BPR_W", 3))      # training window (batches)
WARMUP_END = W + 4      # first decision time; batches W..W+4 calibrate the drift threshold (3..7 for W=3)
BUDGETS = (2, 4, 8)     # K
DELAYS = (0, 1, 2, 4)   # D, in batches
SCOPE = os.environ.get("BPR_SCOPE", "main")
LABEL_DELAYS = tuple(int(x) for x in os.environ.get("BPR_LABEL_DELAYS", "0").split(","))
N_SEGMENTS = 5          # non-overlapping segments per real dataset (main scope)
# extended scope: as many non-overlapping 60-batch segments as each dataset can hold
EXT_SEGMENTS = {"electricity": 5, "covertype": 9, "airlines": 8, "weather": 3, "rialto": 6}
SYN_SEEDS = tuple(range(5))
BATCH = {"electricity": 150, "covertype": 1000, "airlines": 1000, "weather": 100, "rialto": 200, "synthetic": 1000}
DRIFT_MULT = 1.5        # drift threshold = DRIFT_MULT * mean warm-up score
PERF_DELTA = 0.05       # accuracy-drop threshold
PACE_CLIP = (0.75, 2.0)
ADWIN_DELTA = 0.002
MODEL = dict(max_iter=40, max_leaf_nodes=15, learning_rate=0.1,
             early_stopping=False, random_state=0)
MODEL_KIND = os.environ.get("BPR_MODEL", "hgb")
RCCDA = dict(V=10.0, Kp=1.0, Kd=0.1)   # RCCDA trigger: V and (Kp, Kd) as in the paper's PACS setting, untuned
