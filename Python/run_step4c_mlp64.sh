#!/bin/zsh
# Step 4c extra (user approved 2026-12-21): larger MLP with 64 hidden units on the 3-span features.
# Same grouped 5-fold CV (3 seeds) and 10 final seeds as the CNN, same training rules (early stop 20 on profile 58).
# Then 10 final MLP-16 seeds under the SAME rules, so the comparison table uses identical training rules.
# Run under `caffeinate -i` so the Mac does not sleep.
cd "$(dirname "$0")"
PY=${PYTHON:-python}
LOG=results/cnn_runs/logs
DRV=results/step4c_driver_log.txt
export CNN_THREADS=2 MLP_THREADS=2
echo "MLP-64 CV + final: start $(date)" >> $DRV
{ for f in 0 1 2 3 4; do for s in 0 1 2; do echo "cv_mlp $f $s"; done; done
  for s in 0 1 2 3 4 5 6 7 8 9; do echo "final_mlp $s"; done; } |
  MLP_HIDDEN=64 xargs -P 4 -I{} sh -c "$PY cnn_train.py {} >> $LOG/mlp64_\$(echo {} | tr ' ' _).txt 2>&1"
echo "MLP-64 done, MLP-16 final: start $(date)" >> $DRV
for s in 0 1 2 3 4 5 6 7 8 9; do echo "final_mlp $s"; done |
  MLP_HIDDEN=16 xargs -P 4 -I{} sh -c "$PY cnn_train.py {} >> $LOG/mlp16_\$(echo {} | tr ' ' _).txt 2>&1"
echo "MLP runs all done $(date)" >> $DRV
