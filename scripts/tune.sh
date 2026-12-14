#!/usr/bin/env bash
# Equal tuning budget: every method gets exactly 3 validation-only trials (seed 0, NO --final_test).
# Decide and freeze the trial lists below BEFORE looking at any test result, then commit this file.
set -e
EPOCHS=${EPOCHS:-30}          # short tuning runs; set from the measured epoch time
DEPTH=${DEPTH:-6}
OUT=${OUT:-results/tuning}

# (lr alpha0) trials for point-wise methods; alpha0 = 0.5 is Derf's published default
PW_TRIALS=("1e-3 0.5" "2e-3 0.5" "1e-3 1.0")
# LayerNorm has no alpha: 3 learning rates instead (still 3 trials)
LN_TRIALS=("1e-3" "2e-3" "5e-4")

for norm in "$@"; do
  if [ "$norm" = "ln" ]; then
    for lr in "${LN_TRIALS[@]}"; do
      python train.py --norm ln --seed 0 --epochs $EPOCHS --depth $DEPTH --lr $lr --out_dir $OUT
    done
  else
    for t in "${PW_TRIALS[@]}"; do
      set -- $t
      python train.py --norm $norm --seed 0 --epochs $EPOCHS --depth $DEPTH --lr $1 --alpha0 $2 --out_dir $OUT
    done
  fi
done
# then:  python scripts/summarize.py --results results/tuning   (pick the best VALIDATION accuracy per method)
