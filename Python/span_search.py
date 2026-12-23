"""Step 4b: choose EWMA spans for the OLS model with grouped cross-validation.

Idea (fast exact search): OLS only needs the Gram matrix X'X and X'y. We build ONE big
feature table with every candidate span, then store, for each profile, its Gram blocks.
Any span subset and any CV fold is then just "sum the right profiles, take the right
rows/columns, solve a small linear system": milliseconds instead of minutes.

All EWMA/EWMS features are computed per profile ("rest" initialisation, as in Step 2),
so no memory leaks from one drive into the next.
"""
from itertools import combinations

import numpy as np
import pandas as pd

from features import BASE_SIGNALS, add_derived_signals, ewm_pair


def column_layout(pool):
    """Names of the pool feature table: 12 raw signals, then for each span 12 EWMA + 12 EWMS, then bias."""
    names = list(BASE_SIGNALS)
    for span in pool:
        names += [f"{s}_ewma{span}" for s in BASE_SIGNALS] + [f"{s}_ewms{span}" for s in BASE_SIGNALS]
    return names + ["bias"]


def columns_for(spans, pool):
    """Column indices (into the pool table) of the model that uses `spans`."""
    n_sig = len(BASE_SIGNALS)
    idx = list(range(n_sig))
    for span in spans:
        start = n_sig + pool.index(span) * 2 * n_sig
        idx += list(range(start, start + 2 * n_sig))
    idx.append(n_sig + len(pool) * 2 * n_sig)        # bias
    return np.array(idx)


def profile_features(prof_df, pool):
    """Unstandardised pool features of ONE profile (rows x columns), float64, bias column last."""
    cols = []
    for sig in BASE_SIGNALS:
        cols.append(prof_df[sig].to_numpy(np.float64))
    for span in pool:
        means, stds = [], []
        for sig in BASE_SIGNALS:
            m, s = ewm_pair(prof_df[sig].to_numpy(np.float64), span, sig, "rest")
            means.append(m)
            stds.append(s)
        cols += means + stds
    cols.append(np.ones(len(prof_df)))
    return np.column_stack(cols)


def build_gram(df, pool, train_profiles):
    """Per-profile standardised Gram blocks.

    Returns dict with mu, sigma (train-only, like Step 2), and for every profile:
    G = Z'Z, b = Z'y, yy = y'y, n = rows. Z = standardised features + bias column.
    """
    df = add_derived_signals(df.copy())
    groups = df.groupby("profile_id").indices
    # pass 1: train-only mean and std of every column
    s1 = s2 = 0.0
    n = 0
    for pid in train_profiles:
        X = profile_features(df.iloc[groups[pid]], pool)
        s1 = s1 + X.sum(0)
        s2 = s2 + (X ** 2).sum(0)
        n += len(X)
    mu = s1 / n
    sigma = np.sqrt(np.maximum(s2 / n - mu ** 2, 0.0))
    mu[-1], sigma[-1] = 0.0, 1.0                     # bias column stays 1
    # pass 2: standardised Gram blocks per profile
    blocks = {}
    for pid, rows in groups.items():
        Z = (profile_features(df.iloc[rows], pool) - mu) / sigma
        y = df["pm"].to_numpy(np.float64)[rows]
        blocks[int(pid)] = {"G": Z.T @ Z, "b": Z.T @ y, "yy": float(y @ y), "n": len(y)}
    return {"mu": mu, "sigma": sigma, "blocks": blocks}


def make_folds(df, train_profiles, k=5):
    """Grouped folds: whole profiles only. Profiles sorted by length and dealt round-robin,
    so every fold gets a similar amount of data. Deterministic (no randomness)."""
    lengths = df.groupby("profile_id").size().loc[list(train_profiles)].sort_values(ascending=False)
    folds = [[] for _ in range(k)]
    for i, pid in enumerate(lengths.index):
        folds[i % k].append(int(pid))
    return folds


def _sum(blocks, pids):
    G = sum(blocks[p]["G"] for p in pids)
    b = sum(blocks[p]["b"] for p in pids)
    yy = sum(blocks[p]["yy"] for p in pids)
    n = sum(blocks[p]["n"] for p in pids)
    return G, b, yy, n


def fit(G, b, idx):
    """OLS weights on the chosen columns."""
    return np.linalg.solve(G[np.ix_(idx, idx)], b[idx])


def sse(G, b, yy, w, idx):
    """Sum of squared errors from Gram blocks: y'y - 2 w'Z'y + w'Z'Zw."""
    return yy - 2 * w @ b[idx] + w @ G[np.ix_(idx, idx)] @ w


class SpanSearch:
    """Holds summed Gram blocks for fast CV of many span subsets."""

    def __init__(self, gram, folds, pool):
        self.pool = list(pool)
        self.folds = folds
        blocks = gram["blocks"]
        self.fold_sums = [_sum(blocks, f) for f in folds]
        all_train = [p for f in folds for p in f]
        self.train_sum = _sum(blocks, all_train)
        self.blocks = blocks

    def cv_mse(self, spans):
        """Pooled grouped-CV MSE and the per-fold MSEs."""
        idx = columns_for(spans, self.pool)
        G_all, b_all, _, _ = self.train_sum
        fold_mse, tot_sse, tot_n = [], 0.0, 0
        for G_f, b_f, yy_f, n_f in self.fold_sums:
            w = fit(G_all - G_f, b_all - b_f, idx)
            e = sse(G_f, b_f, yy_f, w, idx)
            fold_mse.append(e / n_f)
            tot_sse += e
            tot_n += n_f
        return tot_sse / tot_n, fold_mse

    def holdout_mse(self, spans, pids):
        """Fit on ALL train profiles, MSE on the given (held-out) profiles."""
        idx = columns_for(spans, self.pool)
        G_all, b_all, _, _ = self.train_sum
        w = fit(G_all, b_all, idx)
        G, b, yy, n = _sum(self.blocks, pids)
        return sse(G, b, yy, w, idx) / n

    def search(self, n_spans_list):
        """Try every subset of the pool with the given sizes; return a sorted table."""
        rows = []
        for k in n_spans_list:
            for spans in combinations(self.pool, k):
                cv, folds = self.cv_mse(spans)
                rows.append({"n_spans": k, "spans": spans, "cv_mse": cv, "cv_fold_std": float(np.std(folds))})
        return pd.DataFrame(rows).sort_values("cv_mse").reset_index(drop=True)
