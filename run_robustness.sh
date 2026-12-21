#!/bin/sh
# Main grid plus three robustness grids (window 5, window 10, logistic regression).
# Each writes its own CSV files; total runtime is roughly an hour on two cores.
set -e
export OMP_NUM_THREADS=1
python -m src.run_experiments                                          # paper setting -> results/
BPR_W=5  BPR_OUT=results/variants/w5     python -m src.run_experiments
BPR_W=10 BPR_OUT=results/variants/w10    python -m src.run_experiments
BPR_MODEL=logreg BPR_OUT=results/variants/logreg python -m src.run_experiments
