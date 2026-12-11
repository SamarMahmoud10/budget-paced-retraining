"""All experimental constants. Fixed before the experiments were run."""
T = 60                  # batches per stream segment
W = 3                   # training window (batches)
WARMUP_END = 7          # first decision time; batches 3..7 calibrate the drift threshold
BUDGETS = (2, 4, 8)     # K
DELAYS = (0, 1, 2, 4)   # D, in batches
N_SEGMENTS = 5          # non-overlapping segments per real dataset
SYN_SEEDS = tuple(range(5))
BATCH = {"electricity": 150, "covertype": 1000, "airlines": 1000, "synthetic": 1000}
DRIFT_MULT = 1.5        # drift threshold = DRIFT_MULT * mean warm-up score
PERF_DELTA = 0.05       # accuracy-drop threshold
PACE_CLIP = (0.75, 2.0)
ADWIN_DELTA = 0.002
MODEL = dict(max_iter=40, max_leaf_nodes=15, learning_rate=0.1,
             early_stopping=False, random_state=0)
