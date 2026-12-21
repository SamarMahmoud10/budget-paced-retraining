#!/bin/sh
# More realistic experiments: 31 real segments (adds Weather and Rialto, more Covertype/Airlines segments),
# 10 synthetic drift types, and label delays of 0, 2 and 4 batches. About 20 minutes on two cores.
# Needs data/weather.csv, data/rialto.data and data/rialto.labels (sh data/download.sh fetches them).
set -e
export OMP_NUM_THREADS=1
BPR_SCOPE=extended BPR_LABEL_DELAYS=0,2,4 BPR_OUT=results/extended python -m src.run_experiments
python -m src.analyze_extended --no-show
