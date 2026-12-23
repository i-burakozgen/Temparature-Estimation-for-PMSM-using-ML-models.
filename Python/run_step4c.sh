#!/bin/zsh
# Step 4c driver: grouped-CV search (channels 16 and 32, 3 seeds, 5 folds) + MLP-16 CV,
# then 10 final seeds of the chosen channel count. 4 jobs in parallel, 2 threads each.
# 64 channels skipped: estimated total > 6 h (rule of the Step 4c specification).
# Run under `caffeinate -i` so the Mac does not sleep.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
RUN=${CNN_RUN_NAME:-cnn_runs}
LOG=results/$RUN/logs
mkdir -p $LOG
export CNN_THREADS=2

# phase 1: longest jobs first (32 channels, then 16, then MLP)
JOBS=$LOG/phase1_jobs.txt
: > $JOBS
for c in 32 16; do for f in 0 1 2 3 4; do for s in 0 1 2; do echo "cv $c $f $s" >> $JOBS; done; done; done
for f in 0 1 2 3 4; do for s in 0 1 2; do echo "cv_mlp $f $s" >> $JOBS; done; done
echo "phase 1: $(wc -l < $JOBS) jobs, start $(date)"
cat $JOBS | xargs -P 4 -I{} sh -c "$PY cnn_train.py {} >> $LOG/\$(echo {} | tr ' ' _).txt 2>&1"
$PY cnn_select.py | tee $LOG/selection.txt

# phase 2: 10 final seeds of the chosen setting
C=$($PY cnn_select.py --chosen)
echo "phase 2: channels $C, start $(date)"
for s in 0 1 2 3 4 5 6 7 8 9; do echo "final $C $s"; done | xargs -P 4 -I{} sh -c "$PY cnn_train.py {} >> $LOG/\$(echo {} | tr ' ' _).txt 2>&1"
echo "all done $(date)"
