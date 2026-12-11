#!/bin/sh
# Public copies of Electricity, Covertype and Airlines used in this study.
set -e
tmp=$(mktemp -d)
git clone --depth 1 https://github.com/scikit-multiflow/streaming-datasets "$tmp/d"
cp "$tmp/d/elec.csv" "$tmp/d/covtype.csv" "$tmp/d/airlines.csv" "$(dirname "$0")/"
git -C "$tmp/d" rev-parse HEAD
