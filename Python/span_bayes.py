"""Step 4b, independent check: Bayesian optimisation of 3 EWMA spans for OLS.

Same objective as the exhaustive search in span_search.py (grouped 5-fold CV MSE on the
66 train profiles), but spans are free integers instead of a candidate pool.
Settings follow the paper (Kirchgassner et al., IEEE TEC 2021 / arXiv:2001.06246v1, Sec. IV): scikit-optimize,
Gaussian-process surrogate, >= 100 iterations with 30 random initial points.

Usage:  python span_bayes.py SEED [SEED ...]   -> results/span_bayes/seed_XX.json
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from skopt import gp_minimize
from skopt.space import Integer

from span_search import SpanSearch, build_gram, make_folds

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "Python", "results", "span_bayes")
SPACE = [Integer(200, 1200, name="short"), Integer(1200, 4000, name="mid"), Integer(4000, 14400, name="long")]
N_CALLS, N_INITIAL = 100, 30
VAL, TEST = [58], [65, 72]


def main(seeds):
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(os.path.join(ROOT, "data", "measures_v2.csv"))
    train = [p for p in sorted(df.profile_id.unique()) if p not in VAL + TEST]
    folds = make_folds(df, train, k=5)

    for seed in seeds:
        history = []
        t0 = time.time()

        def objective(x):
            spans = [int(v) for v in x]
            if len(set(spans)) < 3:                       # boundaries can coincide: 1200 or 4000 twice
                spans[1] += 1
            gram = build_gram(df, spans, train)
            cv, fold_mse = SpanSearch(gram, folds, spans).cv_mse(spans)
            history.append({"spans": spans, "cv_mse": float(cv), "fold_mse": [float(f) for f in fold_mse]})
            print("seed %d | call %3d | spans %s | CV %.4f | best %.4f" % (
                seed, len(history), spans, cv, min(h["cv_mse"] for h in history)), flush=True)
            return float(cv)

        res = gp_minimize(objective, SPACE, n_calls=N_CALLS, n_initial_points=N_INITIAL,
                          acq_func="gp_hedge", random_state=seed)
        best = history[int(np.argmin([h["cv_mse"] for h in history]))]
        out = {"seed": seed, "n_calls": N_CALLS, "n_initial_points": N_INITIAL,
               "space": {d.name: [int(d.low), int(d.high)] for d in SPACE},
               "best": best, "seconds": time.time() - t0, "history": history}
        with open(os.path.join(OUT_DIR, "seed_%02d.json" % seed), "w") as f:
            json.dump(out, f)
        print("seed %d done: best %s CV %.4f in %.0f s" % (seed, best["spans"], best["cv_mse"], out["seconds"]), flush=True)


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]] or [0])
