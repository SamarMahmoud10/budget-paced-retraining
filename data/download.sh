#!/bin/sh
# Public copies of the real streams used in this study.
set -e
here="$(cd "$(dirname "$0")" && pwd)"
tmp=$(mktemp -d)
git clone --depth 1 https://github.com/scikit-multiflow/streaming-datasets "$tmp/d"
cp "$tmp/d/elec.csv" "$tmp/d/covtype.csv" "$tmp/d/airlines.csv" "$tmp/d/weather.csv" "$here/"
git -C "$tmp/d" rev-parse HEAD
# Rialto (extended experiments) comes from the driftDatasets collection of V. Losing et al.
git clone --depth 1 --filter=blob:none --sparse https://github.com/vlosing/driftDatasets "$tmp/v"
git -C "$tmp/v" sparse-checkout set realWorld/rialto
cp "$tmp/v/realWorld/rialto/rialto.data" "$tmp/v/realWorld/rialto/rialto.labels" "$here/"
git -C "$tmp/v" rev-parse HEAD
