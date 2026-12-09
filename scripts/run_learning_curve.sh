#!/bin/bash
# Learning curves for the 4 baselines in parallel (inside one allocation).
source "$(dirname "$0")/../env.sh"; cd "$AGN"
export OMP_NUM_THREADS=16
for b in 3mo 1yr 5yr 10yr; do
  python -W ignore scripts/learning_curve.py --baselines $b > logs/learning_curve_$b.log 2>&1 &
done
wait
