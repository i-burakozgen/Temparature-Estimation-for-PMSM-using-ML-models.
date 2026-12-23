"""
Step 3 - OLS baseline, comparison of the three EWMA initialisation rules (rest / first / adjust),
validation profile 58, test profiles 65 and 72.

Converted from step3_ols.ipynb (code cells only). Run from the Python/ folder:
    cd Python && python step3_ols.py
"""
try:
    from IPython.display import display
except ImportError:  # plain python
    display = print

# %% [1]
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

FS = 2
DATA_DIR = Path("..") / "data"
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
PAPER_OLS_TEST_MSE = 3.10            # Kirchgassner et al., IEEE TEC 36(3) 2021, Table III (arXiv:2001.06246v1), test set (degC^2)
PAPER_OLS = {"MSE (degC^2)": 3.10, "MAE (degC)": 1.46, "R2": 0.98, "max |error| (degC)": 7.47}   # Table III

data = np.load(DATA_DIR / "step2_features.npz")
Z = data["Z"]
y = data["y"].astype(np.float64)
profile_id = data["profile_id"]
split = data["split"]
feature_names = list(data["feature_names"])

masks = {name: split == name for name in ["train", "validation", "test"]}
print("Z shape:", Z.shape, "| features:", len(feature_names))
for name, m in masks.items():
    print(f"{name:10s}: {m.sum():9,d} rows")

# %% [2]
import time

def add_bias(X):
    # Prepend a column of ones so that the first weight acts as the bias
    return np.hstack([np.ones((X.shape[0], 1)), X.astype(np.float64)])

start = time.time()
A_train = add_bias(Z[masks["train"]])
coef, residuals, rank, singular_values = np.linalg.lstsq(A_train, y[masks["train"]], rcond=None)
del A_train
bias, weights = coef[0], coef[1:]

print(f"Training time        : {time.time() - start:.1f} s")
print(f"Number of parameters : {coef.size}  (108 weights + 1 bias)")
print(f"Bias                 : {bias:.3f} degC")
print(f"Rank of the matrix   : {rank} of 109")
print(f"Condition number     : {singular_values.max() / singular_values.min():.2e}")

# %% [3]
sk = LinearRegression().fit(Z[masks["train"]].astype(np.float64), y[masks["train"]])

def predict(X, w=weights, b=bias):
    return X.astype(np.float64) @ w + b

pred_test_np = predict(Z[masks["test"]])
pred_test_sk = sk.predict(Z[masks["test"]].astype(np.float64))
print(f"Max |prediction difference| numpy vs sklearn on test: {np.abs(pred_test_np - pred_test_sk).max():.2e} degC")
print(f"Max |weight difference|                            : {np.abs(weights - sk.coef_).max():.2e}")

# %% [4]
def metrics(y_true, y_pred):
    err = y_pred - y_true
    hot = y_true > 100
    return {
        "MSE (degC^2)": np.mean(err ** 2),
        "RMSE (degC)": np.sqrt(np.mean(err ** 2)),
        "MAE (degC)": np.mean(np.abs(err)),
        "R2": 1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2),
        "mean error (degC)": np.mean(err),
        "max |error| (degC)": np.abs(err).max(),
        "rows with pm > 100": int(hot.sum()),
        "MSE pm>100 (degC^2)": np.mean(err[hot] ** 2) if hot.any() else np.nan,
    }

pred = predict(Z)
rows = {}
for name, m in masks.items():
    rows[name] = metrics(y[m], pred[m])
for pid in [65, 72]:
    m = profile_id == pid
    rows[f"test profile {pid}"] = metrics(y[m], pred[m])

results = pd.DataFrame(rows).T
display(results.round(2))

versus = pd.DataFrame({"this work (test)": results.loc["test", list(PAPER_OLS)], "paper OLS (Table III)": pd.Series(PAPER_OLS)})
print("\nComparison with the paper:")
display(versus.round(2))

# %% [5]
import features as F

raw = pd.read_csv(DATA_DIR / "measures_v2.csv", usecols=F.RAW_SIGNALS + ["pm", "profile_id"])
F.add_derived_signals(raw)
assert (raw["profile_id"].to_numpy() == profile_id).all()     # same row order as the Step 2 file

train = masks["train"]
comparison = []
for init in ["first", "adjust", "rest"]:
    Xi = F.build_features(raw, init).to_numpy()
    Zi = (Xi - Xi[train].mean(axis=0)) / Xi[train].std(axis=0, ddof=1)
    del Xi
    if init == "rest":
        print(f"'rest' features vs. Step 2 file: max |difference| = {np.abs(Zi.astype(np.float32) - Z).max():.1e}")
    A = add_bias(Zi[train])
    c = np.linalg.lstsq(A, y[train], rcond=None)[0]
    del A
    err2 = (Zi @ c[1:] + c[0] - y) ** 2
    del Zi
    comparison.append({
        "EWMA init": init,
        "validation MSE": err2[masks["validation"]].mean(),
        "test MSE": err2[masks["test"]].mean(),
        "profile 65 MSE": err2[profile_id == 65].mean(),
        "profile 72 MSE": err2[profile_id == 72].mean(),
    })
del raw

comparison = pd.DataFrame(comparison).set_index("EWMA init")
comparison.loc["paper (Table III)"] = [np.nan, PAPER_OLS_TEST_MSE, np.nan, np.nan]
display(comparison.round(2))

# %% [6]
fig, ax = plt.subplots(4, 1, figsize=(12, 10), sharex=False,
                       gridspec_kw={"height_ratios": [3, 1.3, 3, 1.3]})
for i, pid in enumerate([65, 72]):
    m = profile_id == pid
    t = np.arange(m.sum()) / FS / 60
    a, b = ax[2 * i], ax[2 * i + 1]
    a.plot(t, y[m], color="green", linewidth=1.5, label="measured pm")
    a.plot(t, pred[m], color="tab:blue", linewidth=1, label="OLS prediction")
    a.set_ylabel("pm (°C)")
    a.set_title(f"Test profile {pid}  (MSE = {results.loc[f'test profile {pid}', 'MSE (degC^2)']:.2f} °C²)")
    a.legend(fontsize=8)
    b.plot(t, pred[m] - y[m], color="indianred", linewidth=1)
    b.axhline(0, color="black", linewidth=0.8)
    b.set_ylabel("error (°C)")
    b.set_xlabel("Time (min)")
    for g in (a, b):
        g.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "step3_test_predictions.png", dpi=150)
plt.show()

# %% [7]
m = masks["test"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].scatter(y[m], pred[m], s=1, alpha=0.2, color="tab:blue")
lims = [y[m].min() - 2, y[m].max() + 2]
ax[0].plot(lims, lims, color="black", linewidth=1, label="perfect prediction")
ax[0].set_xlabel("Measured pm (°C)")
ax[0].set_ylabel("Predicted pm (°C)")
ax[0].set_title("Test set: predicted vs. measured")
ax[0].legend(fontsize=8)
ax[1].hist(pred[m] - y[m], bins=80, color="indianred", edgecolor="white", linewidth=0.3)
ax[1].axvline(0, color="black", linewidth=0.8)
ax[1].set_xlabel("Error = predicted − measured (°C)")
ax[1].set_ylabel("Number of samples")
ax[1].set_title("Test set: error distribution")
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "step3_scatter_and_errors.png", dpi=150)
plt.show()

# %% [8]
w = pd.Series(weights, index=feature_names)
top_w = w.reindex(w.abs().sort_values(ascending=False).index).head(15)[::-1]
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top_w.index, top_w.values, color=["indianred" if v < 0 else "steelblue" for v in top_w.values])
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("OLS weight (°C per 1 std of the feature)")
ax.set_title("15 largest OLS weights (by absolute value)")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "step3_top_weights.png", dpi=150)
plt.show()
print(f"Sum of |weights|: {w.abs().sum():.0f} degC   |   largest |weight|: {w.abs().max():.0f} degC")

# %% [9]
scaler = json.loads((DATA_DIR / "step2_scaler.json").read_text())
mu = np.array(scaler["mu"])
sigma = np.array(scaler["sigma"])
assert scaler["feature_names"] == feature_names

Zt = Z[masks["test"]]
X_raw_test = Zt.astype(np.float64) * sigma + mu                       # undo standardisation

# (a) standardise-then-OLS, everything in float32
pred_f32 = (Zt.astype(np.float32) @ weights.astype(np.float32)) + np.float32(bias)

# (b) folded weights on raw features, everything in float32
w_fold = weights / sigma
b_fold = bias - np.sum(weights * mu / sigma)
pred_fold_f32 = (X_raw_test.astype(np.float32) @ w_fold.astype(np.float32)) + np.float32(b_fold)

ref = pred[masks["test"]]
print(f"(a) standardise + OLS, float32 : max |diff| vs float64 = {np.abs(pred_f32 - ref).max():.4f} degC")
print(f"(b) folded weights,    float32 : max |diff| vs float64 = {np.abs(pred_fold_f32 - ref).max():.4f} degC")

# %% [10]
params = {
    "model": "OLS (ordinary least squares), fitted on train profiles with numpy.linalg.lstsq (float64)",
    "input": "standardised features z = (x - mu) / sigma, constants in step2_scaler.json",
    "feature_names": feature_names,
    "weights": weights.tolist(),
    "bias": float(bias),
    "n_parameters": int(coef.size),
    "metrics": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in results.to_dict("index").items()},
}
(DATA_DIR / "step3_ols_params.json").write_text(json.dumps(params, indent=2))

m = masks["test"]
sample_index = pd.Series(profile_id).groupby(profile_id).cumcount().to_numpy()   # position inside each profile (0, 1, 2, ...)
golden = pd.DataFrame({
    "profile_id": profile_id[m],
    "sample_index": sample_index[m],
    "pm_measured": y[m],
    "pm_pred_python": pred[m],
})
golden.to_csv(DATA_DIR / "step3_ols_test_predictions.csv", index=False)
print("saved:", "step3_ols_params.json", "and", "step3_ols_test_predictions.csv", f"({len(golden):,} rows)")
