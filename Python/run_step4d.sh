#!/bin/zsh
# Step 4d (2026-12-21): CNN-32 with SpatialDropout1D 0.35 after every Conv1D (Kirchgassner et al., IEMDC 2019).
# Time estimate before the start (42.5 s/epoch, 4 jobs in parallel): lr 1e-3 + lr 1e-4 ~ 6.9 h > 4 h,
# so by the Step 4d rule ONLY lr = 1e-3 is trained (~2.1 h estimate). 2 CV seeds x 5 folds, then 10 final seeds.
# Same rules as Step 4c otherwise: max 99 epochs, early stopping patience 20 on profile 58.
# Run under `caffeinate -i` (+ nohup) so the Mac does not sleep and the job survives the session.
cd "$(dirname "$0")"
PY=${PYTHON:-python}
LOG=results/cnn_runs/logs
DRV=results/step4d_driver_log.txt
export CNN_THREADS=2 CNN_DROPOUT=0.35 CNN_LR=1e-3
echo "Step 4d CV (dropout 0.35, lr 1e-3): start $(date)" >> $DRV
for f in 0 1 2 3 4; do for s in 0 1; do echo "cv 32 $f $s"; done; done |
  xargs -P 4 -I{} sh -c "$PY cnn_train.py {} >> $LOG/do35_\$(echo {} | tr ' ' _).txt 2>&1"
echo "Step 4d CV done, final 10 seeds: start $(date)" >> $DRV
for s in 0 1 2 3 4 5 6 7 8 9; do echo "final 32 $s"; done |
  xargs -P 4 -I{} sh -c "$PY cnn_train.py {} >> $LOG/do35_\$(echo {} | tr ' ' _).txt 2>&1"
echo "Step 4d all done $(date)" >> $DRV
