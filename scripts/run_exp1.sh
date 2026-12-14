#!/usr/bin/env bash
# Exp. 1 (main comparison, depth 6): 5 methods x seeds 0,1,2, with each method's tuned (lr, alpha0).
# Fill TUNED after tuning (values from validation only), commit, and only then run with --final_test.
set -e
EPOCHS=${EPOCHS:-100}
DEPTH=${DEPTH:-6}
OUT=${OUT:-results/exp1}
declare -A TUNED=(            # method -> "lr alpha0"   (PLACEHOLDERS: replace after tuning)
  [ln]="1e-3 0.5" [dyt]="1e-3 0.5" [derf]="1e-3 0.5" [softsign]="1e-3 0.5" [mix]="1e-3 0.5"
)
for norm in ln dyt derf softsign mix; do
  set -- ${TUNED[$norm]}
  for seed in 0 1 2; do
    python train.py --norm $norm --seed $seed --epochs $EPOCHS --depth $DEPTH --lr $1 --alpha0 $2 \
        --out_dir $OUT --final_test
  done
done
python scripts/summarize.py --results $OUT --test
