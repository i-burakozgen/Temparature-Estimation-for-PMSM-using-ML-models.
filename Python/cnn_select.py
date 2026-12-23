"""Step 4c: choose the CNN channel count from grouped-CV results (test set never used).

For every (channels, seed) the held-out predictions of the 5 folds are pooled into one
CV MSE; the setting with the lowest MEAN over its seeds wins.
Usage: python cnn_select.py            -> prints the table
       python cnn_select.py --chosen   -> prints only the chosen channel count
"""
import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "Python", "results", os.environ.get("CNN_RUN_NAME", "cnn_runs"))
DATA = os.path.join(ROOT, "data", "step4b_features.npz")


def cv_table():
    y = np.load(DATA)["y"].astype(np.float64)
    sse, n = {}, {}
    for f in glob.glob(os.path.join(RUNS, "cv_c*_w*_fold*_seed*.json")):
        c, w, fold, seed = map(int, re.search(r"cv_c(\d+)_w(\d+)_fold(\d+)_seed(\d+)", f).groups())
        r = json.load(open(f))
        e = np.array(r["pred"]) - y[np.array(r["eval_rows"])]
        key = (c, w, seed)
        sse[key] = sse.get(key, 0.0) + float(e @ e)
        n.setdefault(key, set()).add(fold)
        n[(key, "rows")] = n.get((key, "rows"), 0) + len(e)
    rows = {}
    for (c, w, seed) in [k for k in sse]:
        if len(n[(c, w, seed)]) == 5:
            rows.setdefault((c, w), []).append(sse[(c, w, seed)] / n[((c, w, seed), "rows")])
    return {k: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"), len(v)) for k, v in rows.items()}


if __name__ == "__main__":
    t = cv_table()
    best = min(t, key=lambda k: t[k][0])
    if "--chosen" in sys.argv:
        print(best[0])
    else:
        for (c, w), (m, s, k) in sorted(t.items()):
            print(f"channels {c:3d} window {w:3d}: CV MSE {m:.3f} +- {s:.3f} over {k} seeds" + ("  <- chosen" if (c, w) == best else ""))
