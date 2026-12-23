"""
Step 4 - MLP-16 (84/108 -> 16 ReLU -> 1); training runs are done by mlp_train.py, this script
collects and evaluates them.

Converted from step4_mlp.ipynb (code cells only). Run from the Python/ folder:
    cd Python && python step4_mlp.py
"""
try:
    from IPython.display import display
except ImportError:  # plain python
    display = print

# %% [1]
from pathlib import Path
import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf

FS = 2
DATA_DIR = Path("..") / "data"
RESULTS_DIR = Path("results")
RUN_SETS = {"A: early stopping (patience 20)": "mlp_runs_es20", "B: full 99 epochs": "mlp_runs_full99"}
MAIN = "B: full 99 epochs"     # the configuration used for the final model (see section 6)
SEEDS = list(range(10))
PAPER_MLP = {"MSE (degC^2)": 3.20, "MAE (degC)": 1.32, "R2": 0.98, "max |error| (degC)": 8.34}   # Table III
PAPER_OLS = {"MSE (degC^2)": 3.10, "MAE (degC)": 1.46, "R2": 0.98, "max |error| (degC)": 7.47}   # Table III

data = np.load(DATA_DIR / "step2_features.npz")
Z = data["Z"]
y = data["y"].astype(np.float64)
profile_id = data["profile_id"]
split = data["split"]
feature_names = list(data["feature_names"])
masks = {"train": split == "train", "validation": split == "validation", "test": split == "test"}

ols = json.loads((DATA_DIR / "step3_ols_params.json").read_text())
pred_ols = Z.astype(np.float64) @ np.array(ols["weights"]) + ols["bias"]

print("TensorFlow", tf.__version__)
print("features:", Z.shape, "| rows per split:", {k: int(v.sum()) for k, v in masks.items()})

# %% [2]
sys.path.insert(0, ".")
import mlp_train as cfg

model_demo = cfg.build_model(seed=0)
model_demo.summary()
print("total parameters:", model_demo.count_params())
assert model_demo.count_params() == 108 * 16 + 16 + 16 + 1 == 1761

# %% [3]
runs_all = {name: {s: json.loads((RESULTS_DIR / folder / f"seed_{s:02d}.json").read_text()) for s in SEEDS}
            for name, folder in RUN_SETS.items()}
y_mu, y_sd = runs_all[MAIN][0]["y_mu"], runs_all[MAIN][0]["y_sd"]
print(f"target standardisation (train): mean {y_mu:.3f} degC, std {y_sd:.3f} degC")
for name, runs in runs_all.items():
    print(f"\n{name}")
    print("  epochs run per seed:", [runs[s]["epochs_run"] for s in SEEDS])
    print("  best epoch per seed:", [runs[s]["best_epoch"] for s in SEEDS])
    print("  training time per seed (min):", [round(runs[s]["train_seconds"] / 60, 1) for s in SEEDS])

# %% [4]
fig, axes_all = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
for axes, (name, runs) in zip(axes_all, runs_all.items()):
    for s in SEEDS:
        h = pd.DataFrame(runs[s]["history"])
        line, = axes[0].plot(h.epoch, h.loss * y_sd ** 2, lw=1)
        axes[1].plot(h.epoch, h.val_loss * y_sd ** 2, lw=1, color=line.get_color(), label=f"seed {s}")
        b = runs[s]["best_epoch"]
        axes[1].plot(b, h.val_loss[h.epoch == b].iloc[0] * y_sd ** 2, "o", color=line.get_color())
        axes[2].plot(h.epoch, h.lr, lw=1, color=line.get_color())
    axes[0].set(title=f"{name}\nTraining loss (with dropout)", ylabel="MSE (degC^2)", yscale="log")
    axes[1].set(title=f"{name}\nValidation loss (profile 58)", ylabel="MSE (degC^2)", yscale="log")
    axes[2].set(title=f"{name}\nLearning rate", ylabel="learning rate", yscale="log")
    for ax in axes:
        for e in (33, 66):
            ax.axvline(e, color="grey", lw=0.8, ls="--")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7, ncol=2)
for ax in axes_all[1]:
    ax.set_xlabel("epoch")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "step4_learning_curves.png", dpi=150)
plt.show()

# %% [5]
def mlp_forward(Zin, w, dtype=np.float64):
    W1, b1 = np.array(w["W1"], dtype), np.array(w["b1"], dtype)
    W2, b2 = np.array(w["W2"], dtype), np.array(w["b2"], dtype)
    hidden = np.maximum(Zin.astype(dtype) @ W1 + b1, 0)      # ReLU
    return (hidden @ W2 + b2)[:, 0]

vt = masks["validation"] | masks["test"]          # rows stored by mlp_train.py, in file order
preds_all = {}
for name, runs in runs_all.items():
    preds_all[name] = {}
    for s in SEEDS:
        preds_all[name][s] = mlp_forward(Z, runs[s]["weights"]) * y_sd + y_mu
        keras_pred = np.array(runs[s]["pred_val_test"])
        assert np.abs(preds_all[name][s][vt] - keras_pred).max() < 1e-3, (name, s)
print("numpy forward pass == Keras prediction for all 20 trained models (max diff < 0.001 degC)")

runs, preds = runs_all[MAIN], preds_all[MAIN]
w0 = runs[0]["weights"]
p32 = mlp_forward(Z[vt], w0, np.float32).astype(np.float64) * y_sd + y_mu
print(f"float32 vs float64, seed 0, val+test: max diff {np.abs(p32 - preds[0][vt]).max():.5f} degC")

# %% [6]
def mse(m, p):
    return np.mean((p[m] - y[m]) ** 2)

def seed_table(runs, preds):
    return pd.DataFrame({
        "best epoch": [runs[s]["best_epoch"] for s in SEEDS],
        "train MSE": [mse(masks["train"], preds[s]) for s in SEEDS],
        "validation MSE": [mse(masks["validation"], preds[s]) for s in SEEDS],
        "test MSE": [mse(masks["test"], preds[s]) for s in SEEDS],
        "test mean error": [np.mean(preds[s][masks["test"]] - y[masks["test"]]) for s in SEEDS],
    }, index=pd.Index(SEEDS, name="seed"))

tables = {name: seed_table(runs_all[name], preds_all[name]) for name in RUN_SETS}
for name, t in tables.items():
    print(name)
    display(t.round(2))

summary = pd.concat({name: t[["train MSE", "validation MSE", "test MSE"]].agg(["mean", "std", "min", "max"])
                     for name, t in tables.items()})
print("Summary over 10 seeds (degC^2):")
display(summary.round(2))
per_seed = tables[MAIN]

SEED_VAL = int(per_seed["validation MSE"].idxmin())
SEED_TEST = int(per_seed["test MSE"].idxmin())
print(f"chosen by validation (our model): seed {SEED_VAL}")
print(f"best on test (paper-style 'best of 10', optimistic): seed {SEED_TEST}")
pred_mlp = preds[SEED_VAL]

# %% [7]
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
        "MSE pm>100 (degC^2)": np.mean(err[hot] ** 2) if hot.any() else np.nan,
    }

rows = {}
for name, m in masks.items():
    rows[name] = metrics(y[m], pred_mlp[m])
for pid in [65, 72]:
    m = profile_id == pid
    rows[f"test profile {pid}"] = metrics(y[m], pred_mlp[m])
results_mlp = pd.DataFrame(rows).T
print(f"MLP, seed {SEED_VAL} (chosen by validation):")
display(results_mlp.round(2))

m = masks["test"]
cols = list(PAPER_MLP)
versus = pd.DataFrame({
    "OLS, this work": pd.Series(metrics(y[m], pred_ols[m]))[cols],
    **{f"MLP {name[0]}, val-chosen (seed {int(t['validation MSE'].idxmin())})":
       pd.Series(metrics(y[m], preds_all[name][int(t['validation MSE'].idxmin())][m]))[cols] for name, t in tables.items()},
    f"MLP {MAIN[0]}, best on test (seed {SEED_TEST})": pd.Series(metrics(y[m], preds[SEED_TEST][m]))[cols],
    f"MLP {MAIN[0]}, mean of 10 seeds": pd.Series({c: np.mean([metrics(y[m], preds[s][m])[c] for s in SEEDS]) for c in cols}),
    "OLS, paper": pd.Series(PAPER_OLS),
    "MLP, paper": pd.Series(PAPER_MLP),
}).T
print("Test set comparison:")
display(versus.round(2))

# %% [8]
fig, axes = plt.subplots(2, 2, figsize=(15, 7), sharex="col", gridspec_kw={"height_ratios": [2, 1]})
for j, pid in enumerate([65, 72]):
    m = profile_id == pid
    t = np.arange(m.sum()) / FS / 60
    axes[0, j].plot(t, y[m], "k", lw=1.5, label="measured")
    axes[0, j].plot(t, pred_ols[m], color="tab:blue", lw=1, label="OLS")
    axes[0, j].plot(t, pred_mlp[m], color="tab:orange", lw=1, label=f"MLP (seed {SEED_VAL})")
    axes[0, j].set(title=f"Test profile {pid}", ylabel="PM temperature (degC)")
    axes[1, j].plot(t, pred_ols[m] - y[m], color="tab:blue", lw=1, label="OLS")
    axes[1, j].plot(t, pred_mlp[m] - y[m], color="tab:orange", lw=1, label="MLP")
    axes[1, j].axhline(0, color="k", lw=0.8)
    axes[1, j].set(xlabel="time (min)", ylabel="error (degC)")
    for ax in axes[:, j]:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "step4_test_predictions.png", dpi=150)
plt.show()

# %% [9]
pos = pd.Series(profile_id).groupby(profile_id).cumcount().to_numpy()
rows = {}
for name, p in [("OLS", pred_ols), ("MLP", pred_mlp)]:
    r = {}
    for pid in [58, 65, 72]:
        r[f"profile {pid}"] = np.mean(p[profile_id == pid] - y[profile_id == pid])
    for mins in [0, 30, 60, 90]:
        k = masks["test"] & (pos >= mins * 60 * FS)
        r[f"test, after {mins} min"] = np.mean(p[k] - y[k])
    rows[name] = r
display(pd.DataFrame(rows).T.round(2))

# %% [10]
raw = pd.read_csv(DATA_DIR / "measures_v2.csv", usecols=["coolant", "pm", "profile_id"])
first = raw.groupby("profile_id").head(1).set_index("profile_id")
warm_start = first.pm - first.coolant

df = pd.DataFrame({"pid": profile_id, "split": split, "e_ols": pred_ols - y, "e_mlp": pred_mlp - y})
prof = df.groupby("pid").agg(split=("split", "first"), bias_ols=("e_ols", "mean"), bias_mlp=("e_mlp", "mean"))
prof["warm_start"] = warm_start
tr = prof[prof.split == "train"]

table = pd.DataFrame({
    "train profiles: std of per-profile bias": [tr.bias_ols.std(), tr.bias_mlp.std()],
    "train profiles: min bias": [tr.bias_ols.min(), tr.bias_mlp.min()],
    "train profiles: max bias": [tr.bias_ols.max(), tr.bias_mlp.max()],
    "corr(bias, warm start), all 69 profiles": [prof.bias_ols.corr(prof.warm_start), prof.bias_mlp.corr(prof.warm_start)],
    "mean bias, warm start < 5 degC": [prof.bias_ols[prof.warm_start < 5].mean(), prof.bias_mlp[prof.warm_start < 5].mean()],
    "mean bias, warm start >= 5 degC": [prof.bias_ols[prof.warm_start >= 5].mean(), prof.bias_mlp[prof.warm_start >= 5].mean()],
}, index=["OLS", "MLP"]).T
print("profiles with warm start >= 5 degC:", int((prof.warm_start >= 5).sum()), "of", len(prof))
display(table.round(2))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for ax, col, name in [(axes[0], "bias_ols", "OLS"), (axes[1], "bias_mlp", "MLP")]:
    ax.scatter(tr.warm_start, tr[col], s=18, color="grey", label="train profiles")
    for pid, c in [(58, "tab:green"), (65, "tab:red"), (72, "tab:red")]:
        ax.plot(prof.warm_start[pid], prof[col][pid], "*", ms=14, color=c)
        ax.annotate(str(pid), (prof.warm_start[pid], prof[col][pid]), xytext=(5, 5), textcoords="offset points")
    ax.axhline(0, color="k", lw=0.8)
    ax.set(title=f"{name}: per-profile mean error vs warm start", xlabel="warm start = pm - coolant at t=0 (degC)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("mean error of the profile (degC)")
axes[0].legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / "step4_bias_vs_warm_start.png", dpi=150)
plt.show()

# %% [11]
w = runs[SEED_VAL]["weights"]
params = {
    "model": "MLP 108 -> 16 (ReLU) -> 1, Keras, paper hyperparameters (Kirchgassner et al., IEEE TEC 2021 / arXiv:2001.06246v1)",
    "seed": SEED_VAL,
    "selection": "lowest validation (profile 58) MSE among seeds 0-9",
    "input": "standardised features z = (x - mu) / sigma, constants in step2_scaler.json",
    "forward": "pm = (relu(z @ W1 + b1) @ W2 + b2) * y_sd + y_mu",
    "feature_names": feature_names,
    "W1_shape": [108, 16], "W1": w["W1"], "b1": w["b1"], "W2_shape": [16, 1], "W2": w["W2"], "b2": w["b2"],
    "y_mu": y_mu, "y_sd": y_sd,
    "n_parameters": 1761,
    "metrics": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in results_mlp.to_dict("index").items()},
}
(DATA_DIR / "step4_mlp_params.json").write_text(json.dumps(params, indent=2))

m = masks["test"]
golden = pd.DataFrame({"profile_id": profile_id[m], "sample_index": pos[m], "pm_measured": y[m], "pm_pred_python": pred_mlp[m]})
golden.to_csv(DATA_DIR / "step4_mlp_test_predictions.csv", index=False)
back = json.loads((DATA_DIR / "step4_mlp_params.json").read_text())
assert np.allclose(mlp_forward(Z[m], back) * back["y_sd"] + back["y_mu"], pred_mlp[m])
print("saved step4_mlp_params.json and step4_mlp_test_predictions.csv", f"({len(golden):,} rows); read-back check passed")
