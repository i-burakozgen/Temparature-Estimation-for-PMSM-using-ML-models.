#!/bin/zsh
# Step 4e (2026-12-21): CNN-32 with SpatialDropout1D 0.1, lr 1e-3, CV ONLY (2 seeds x 5 folds).
# Reason: dropout 0.35 underfit (train MSE 17.81 without dropout, CV 22.39). User approved CV only (~1-1.5 h);
# the 10 final seeds run only if CV beats CNN-32 without dropout (7.80).
cd "$(dirname "$0")"
PY=${PYTHON:-python}
LOG=results/cnn_runs/logs
DRV=results/step4e_driver_log.txt
export CNN_THREADS=2 CNN_DROPOUT=0.1 CNN_LR=1e-3
echo "Step 4e CV (dropout 0.1, lr 1e-3): start $(date)" >> $DRV
for f in 0 1 2 3 4; do for s in 0 1; do echo "cv 32 $f $s"; done; done |
  xargs -P 4 -I{} sh -c "$PY cnn_train.py {} >> $LOG/do10_\$(echo {} | tr ' ' _).txt 2>&1"
echo "Step 4e CV done $(date)" >> $DRV
