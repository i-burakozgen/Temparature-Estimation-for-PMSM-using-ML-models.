"""
Step 4b - hardware-aware span search: exhaustive OLS search with grouped 5-fold CV on the 66 train
profiles; chosen spans 330/1920/8700 (84 features); MLP retrained on the new features.

Converted from step4b_spans.ipynb (code cells only). Run from the Python/ folder:
    cd Python && python step4b_spans.py
"""
try:
    from IPython.display import display
except ImportError:  # plain python
    display = print

# %% [1]
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from span_search import SpanSearch, build_gram, make_folds, columns_for, column_layout, profile_features, fit
from features import BASE_SIGNALS, add_derived_signals, build_features

FS = 2
DATA_DIR = Path("..") / "data"
RESULTS_DIR = Path("results")
VAL, TEST = [58], [65, 72]
BASELINE = (840, 1320, 3360, 6360)
COARSE_POOL = [240, 360, 540, 840, 1080, 1320, 1680, 2160, 2700, 3360, 4200, 5160, 6360, 8100, 10800, 14400]

df = pd.read_csv(DATA_DIR / "measures_v2.csv")
profiles = sorted(df.profile_id.unique())
train = [p for p in profiles if p not in VAL + TEST]
folds = make_folds(df, train, k=5)

hours = df.groupby("profile_id").size() / FS / 3600
display(pd.DataFrame({"profiles": [len(f) for f in folds],
                      "hours": [round(hours.loc[f].sum(), 1) for f in folds],
                      "profile ids": [sorted(f) for f in folds]}, index=[f"fold {i+1}" for i in range(5)]))
print("candidate spans (minutes):", [round(s / FS / 60, 1) for s in COARSE_POOL])

# %% [2]
t0 = time.time()
gram_coarse = build_gram(df, COARSE_POOL, train)
search_coarse = SpanSearch(gram_coarse, folds, COARSE_POOL)
print(f"Gram blocks for {len(COARSE_POOL)} spans ({len(column_layout(COARSE_POOL))} columns): {time.time() - t0:.0f} s")

step3 = json.loads((DATA_DIR / "step3_ols_params.json").read_text())["metrics"]
val_b, test_b = search_coarse.holdout_mse(BASELINE, VAL), search_coarse.holdout_mse(BASELINE, TEST)
print(f"baseline spans via Gram: validation MSE {val_b:.4f}, test MSE {test_b:.4f}")
print(f"Step 3 (lstsq on the full table): validation {step3['validation']['MSE (degC^2)']:.4f}, test {step3['test']['MSE (degC^2)']:.4f}")
assert abs(val_b - step3["validation"]["MSE (degC^2)"]) < 1e-3 and abs(test_b - step3["test"]["MSE (degC^2)"]) < 1e-3
cv_base, folds_base = search_coarse.cv_mse(BASELINE)
print(f"baseline grouped-CV MSE: {cv_base:.3f}  (per fold: {np.round(folds_base, 2)})")

# %% [3]
t0 = time.time()
coarse = search_coarse.search([1, 2, 3, 4, 5, 6])
print(f"{len(coarse):,} span sets evaluated in {time.time() - t0:.0f} s")

best_per_k = coarse.groupby("n_spans").head(1).sort_values("n_spans").copy()
best_per_k["minutes"] = best_per_k.spans.apply(lambda s: [round(x / FS / 60, 1) for x in s])
best_per_k["parameters"] = best_per_k.n_spans * 24 + 12 + 1
display(best_per_k[["n_spans", "spans", "minutes", "parameters", "cv_mse"]].round(3))
print("top 10 sets overall:")
display(coarse.head(10).round(3))

# %% [4]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
axes[0].plot(best_per_k.n_spans, best_per_k.cv_mse, "o-", color="tab:blue", label="best set of that size")
axes[0].axhline(cv_base, color="tab:red", ls="--", label=f"current spans {BASELINE}")
axes[0].set(xlabel="number of spans", ylabel="grouped-CV MSE (degC^2)", title="Best CV error per number of spans")
axes[0].legend()
axes[0].grid(alpha=0.3)

top = coarse.head(50)
counts = pd.Series([s for spans in top.spans for s in spans]).value_counts().reindex(COARSE_POOL, fill_value=0)
axes[1].bar([f"{s/FS/60:.0f}" if s >= 240 else f"{s/FS/60:.1f}" for s in COARSE_POOL], counts.values, color="tab:green")
axes[1].set(xlabel="span (minutes)", ylabel="count in top-50 sets", title="Which memory lengths win?")
axes[1].grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "step4b_coarse_search.png", dpi=150)
plt.show()

# %% [5]
FINE_POOL = sorted({270, 300, 330, 360, 400, 440, 480,
                    1260, 1440, 1560, 1680, 1800, 1920, 2160,
                    6360, 7000, 7500, 8100, 8700, 9300, 10000})
t0 = time.time()
gram_fine = build_gram(df, FINE_POOL + [840, 1320, 3360], train)      # + baseline spans for comparison
search_fine = SpanSearch(gram_fine, folds, FINE_POOL + [840, 1320, 3360])
fine_rows = []
from itertools import combinations
for k in (2, 3, 4):
    for spans in combinations(FINE_POOL, k):
        cv, f = search_fine.cv_mse(spans)
        fine_rows.append({"n_spans": k, "spans": spans, "cv_mse": cv, "folds_better_than_current": int(np.sum(np.array(f) < np.array(folds_base)))})
fine = pd.DataFrame(fine_rows).sort_values("cv_mse").reset_index(drop=True)
print(f"{len(fine):,} sets in {time.time() - t0:.0f} s")
display(fine.head(10).round(3))

CHOSEN = tuple(fine.spans.iloc[0])
cv_chosen, folds_chosen = search_fine.cv_mse(CHOSEN)
print(f"chosen spans: {CHOSEN} = {[round(s / FS / 60, 1) for s in CHOSEN]} min, CV MSE {cv_chosen:.3f} (current {cv_base:.3f})")
display(pd.DataFrame({"current spans": folds_base, "chosen spans": folds_chosen}, index=[f"fold {i+1}" for i in range(5)]).T.round(2))

# %% [6]
bayes = {s: json.loads((RESULTS_DIR / "span_bayes" / f"seed_{s:02d}.json").read_text()) for s in range(3)}
rows = {f"Bayesian, seed {s}": {"spans": tuple(b["best"]["spans"]), "minutes": [round(v / FS / 60, 1) for v in b["best"]["spans"]],
                                "CV MSE": b["best"]["cv_mse"], "seconds": round(b["seconds"])} for s, b in bayes.items()}
rows["exhaustive search (chosen)"] = {"spans": CHOSEN, "minutes": [round(v / FS / 60, 1) for v in CHOSEN], "CV MSE": cv_chosen, "seconds": None}
display(pd.DataFrame(rows).T)

fig, ax = plt.subplots(figsize=(8, 4.5))
for s, b in bayes.items():
    best_so_far = np.minimum.accumulate([h["cv_mse"] for h in b["history"]])
    ax.plot(np.arange(1, len(best_so_far) + 1), best_so_far, lw=1.5, label=f"Bayesian, seed {s}")
    first = int(np.argmax(best_so_far <= cv_chosen + 0.01)) + 1
    print(f"seed {s}: within 0.01 of the exhaustive optimum after {first} calls")
ax.axhline(cv_chosen, color="k", ls="--", label="exhaustive search optimum")
ax.axvline(30, color="grey", lw=0.8)
ax.set(xlabel="call", ylabel="best grouped-CV MSE so far (degC^2)", ylim=(6.9, 7.6), title="Bayesian optimisation of 3 spans")
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / "step4b_bayes_convergence.png", dpi=150)
plt.show()

# %% [7]
pool_f = FINE_POOL + [840, 1320, 3360]
mu, sigma = gram_fine["mu"], gram_fine["sigma"]
G_all, b_all, _, _ = search_fine.train_sum
d = add_derived_signals(df.copy())
groups = d.groupby("profile_id").indices

def predict(spans, pids):
    idx = columns_for(spans, pool_f)
    w = fit(G_all, b_all, idx)
    out = {}
    for p in pids:
        Z = (profile_features(d.iloc[groups[p]], pool_f) - mu) / sigma
        out[p] = Z[:, idx] @ w
    return out

def metrics(err):
    return {"MSE (degC^2)": np.mean(err ** 2), "MAE (degC)": np.mean(np.abs(err)),
            "mean error (degC)": np.mean(err), "max |error| (degC)": np.abs(err).max()}

rows = {}
for name, spans in [("current spans", BASELINE), ("chosen spans", CHOSEN)]:
    pred = predict(spans, VAL + TEST)
    for label, pids in [("validation", VAL), ("test", TEST), ("profile 65", [65]), ("profile 72", [72])]:
        err = np.concatenate([pred[p] - d.pm.to_numpy()[groups[p]] for p in pids])
        rows[(name, label)] = metrics(err)
    rows[(name, "CV (train)")] = {"MSE (degC^2)": search_fine.cv_mse(spans)[0]}
    rows[(name, "parameters")] = {"MSE (degC^2)": len(columns_for(spans, pool_f))}
holdout = pd.DataFrame(rows).T
display(holdout.round(2))

# %% [8]
def hw_cost(k):
    states = 12 * 2 * k
    ols = 12 + 24 * k + 1
    mlp = (12 + 24 * k) * 16 + 16 + 17
    return {"EWMA states": states, "EWMA RAM (B)": 4 * states, "OLS params": ols, "OLS Flash (B)": 4 * ols,
            "MLP-16 params": mlp, "MLP-16 Flash (B)": 4 * mlp}

pareto = best_per_k[["n_spans", "spans", "cv_mse"]].copy()
i3 = pareto.index[pareto.n_spans == 3][0]                                    # fine-tuned 3-span winner
pareto.at[i3, "spans"], pareto.at[i3, "cv_mse"] = CHOSEN, cv_chosen
pareto = pd.concat([pareto.reset_index(drop=True), pd.DataFrame([hw_cost(k) for k in pareto.n_spans])], axis=1)
current = {"n_spans": 4, "spans": BASELINE, "cv_mse": cv_base, **hw_cost(4)}
pareto = pd.concat([pareto, pd.DataFrame([current], index=["current"])])
display(pareto.round(3))

fig, ax = plt.subplots(figsize=(8, 4.5))
ram = coarse.n_spans * 96
ax.scatter(ram + np.random.default_rng(0).uniform(-15, 15, len(coarse)), coarse.cv_mse, s=3, color="lightgrey", label="all 14,892 span sets")
p = pareto.drop(index="current")
ax.plot(p["EWMA RAM (B)"], p.cv_mse, "o-", color="tab:blue", label="best set per size (Pareto front)")
ax.plot(current["EWMA RAM (B)"], cv_base, "*", ms=16, color="tab:red", label="current spans")
ax.set(xlabel="EWMA memory in RAM (bytes, float32)", ylabel="grouped-CV MSE (degC^2)", ylim=(6.5, 12), title="Accuracy vs memory cost of the EWMA features")
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / "step4b_pareto.png", dpi=150)
plt.show()

# %% [9]
feat = build_features(add_derived_signals(df.copy()), init="rest", spans=list(CHOSEN))
names = list(feat.columns)
X = feat.to_numpy(np.float64)
y = df.pm.to_numpy(np.float64)
pid = df.profile_id.to_numpy()
split = np.where(np.isin(pid, VAL), "validation", np.where(np.isin(pid, TEST), "test", "train"))
tr = split == "train"
mu_new, sd_new = X[tr].mean(0), X[tr].std(0)
Z = ((X - mu_new) / sd_new).astype(np.float32)

A = np.column_stack([Z[tr].astype(np.float64), np.ones(tr.sum())])
coef = np.linalg.lstsq(A, y[tr], rcond=None)[0]
te = split == "test"
mse_lstsq = np.mean((np.column_stack([Z[te].astype(np.float64), np.ones(te.sum())]) @ coef - y[te]) ** 2)
print(f"{Z.shape[1]} features | OLS via lstsq on the new table: test MSE {mse_lstsq:.4f} (Gram: {holdout.loc[('chosen spans', 'test'), 'MSE (degC^2)']:.4f})")
assert abs(mse_lstsq - holdout.loc[("chosen spans", "test"), "MSE (degC^2)"]) < 1e-3

np.savez(DATA_DIR / "step4b_features.npz", Z=Z, y=y.astype(np.float32), profile_id=pid.astype(np.int16),
         split=split, feature_names=np.array(names))
(DATA_DIR / "step4b_scaler.json").write_text(json.dumps({
    "description": "Step 4b standardisation constants (train profiles only), chosen spans", "spans": list(CHOSEN),
    "base_signals": BASE_SIGNALS, "ewma_init": "rest (as step2_scaler.json)", "feature_names": names,
    "mu": mu_new.tolist(), "sigma": sd_new.tolist()}, indent=2))
(DATA_DIR / "step4b_spans.json").write_text(json.dumps({
    "method": "exhaustive search, grouped 5-fold CV on 66 train profiles, OLS via Gram blocks",
    "coarse_pool": COARSE_POOL, "fine_pool": FINE_POOL, "folds": folds,
    "baseline": {"spans": list(BASELINE), "cv_mse": cv_base},
    "chosen": {"spans": list(CHOSEN), "minutes": [s / FS / 60 for s in CHOSEN], "cv_mse": cv_chosen},
    "holdout": {f"{a} | {b}": {k: float(v) for k, v in r.dropna().items()} for (a, b), r in holdout.iterrows()},
}, indent=2))
print("saved step4b_features.npz, step4b_scaler.json, step4b_spans.json")

# %% [10]
pos = pd.Series(pid).groupby(pid).cumcount().to_numpy()
vt = (split == "validation") | (split == "test")

def mlp_table(folder):
    rows = []
    for s in range(10):
        r = json.loads((RESULTS_DIR / folder / f"seed_{s:02d}.json").read_text())
        e = np.array(r["pred_val_test"]) - y[vt]
        sv, pv = split[vt], pos[vt]
        t, late = sv == "test", (sv == "test") & (pv >= 10 * 60 * FS)
        rows.append({"seed": s, "best epoch": r["best_epoch"], "validation MSE": np.mean(e[sv == "validation"] ** 2),
                     "test MSE": np.mean(e[t] ** 2), "test mean error": np.mean(e[t]),
                     "test max |error|": np.abs(e[t]).max(), "test max |error| after 10 min": np.abs(e[late]).max()})
    return pd.DataFrame(rows).set_index("seed")

mlp_new, mlp_old = mlp_table("mlp_runs_spans3_full99"), mlp_table("mlp_runs_full99")
print("MLP with chosen spans (84 features):")
display(mlp_new.round(2))

def summary(t):
    best = t["validation MSE"].idxmin()
    return {"test MSE, mean of 10 seeds": t["test MSE"].mean(), "test MSE, std": t["test MSE"].std(),
            "val-chosen seed": best, "val-chosen: test MSE": t.loc[best, "test MSE"],
            "val-chosen: test max |error|": t.loc[best, "test max |error|"],
            "val-chosen: max |error| after 10 min": t.loc[best, "test max |error| after 10 min"],
            "corr(validation MSE, test MSE) over seeds": t["validation MSE"].corr(t["test MSE"])}
display(pd.DataFrame({"old spans (108 features)": summary(mlp_old), "chosen spans (84 features)": summary(mlp_new)}).round(2))
