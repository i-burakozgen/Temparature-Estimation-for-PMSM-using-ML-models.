"""
Step 4c - causal 1-D CNN (16/32 channels) and MLP-64: grouped CV, 10 final seeds, memory model,
TFLite float32 / int8 export.

Converted from step4c_cnn.ipynb (code cells only). Run from the Python/ folder:
    cd Python && python step4c_cnn.py
"""
try:
    from IPython.display import display
except ImportError:  # plain python
    display = print

# %% [1]
from pathlib import Path
import glob
import json
import os
import re
import subprocess
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

import cnn_train as ct

FS = 2                                   # samples per second
FIRST10 = 10 * 60 * FS                   # first 10 minutes = 1200 samples
DATA_DIR = Path("..") / "data"
RESULTS_DIR = Path("results")
RUNS = RESULTS_DIR / "cnn_runs"
VAL, TEST = [58], [65, 72]

data = ct.load_data()
Z, y, pid, split = data["Z"], data["y"], data["pid"], data["split"]
y_mu, y_sd = data["y_mu"], data["y_sd"]
folds = json.loads((DATA_DIR / "step4b_spans.json").read_text())["folds"]
tr_rows = np.flatnonzero(split == "train")
va_rows = np.flatnonzero(split == "validation")
te_rows = np.flatnonzero(split == "test")
print(f"features: {Z.shape[1]} | rows: train {len(tr_rows):,}, validation {len(va_rows):,}, test {len(te_rows):,}")
print(f"target scaling: mean {y_mu:.2f} degC, std {y_sd:.2f} degC | window W = {ct.W}")
print(f"CV folds: {[len(f) for f in folds]} profiles | rows with pm > 100 degC in train: {(y[tr_rows] > 100).sum():,}")

# %% [2]
out = subprocess.run([sys.executable, "cnn_train.py", "time", "16", "32", "64"], capture_output=True, text=True,
                     env={**os.environ, "CNN_THREADS": "2"})
timing = [l for l in out.stdout.splitlines() if "per epoch" in l]
print("\n".join(timing))
sec = {}
for l in timing:
    c, bs, s = re.search(r"channels\s+(\d+).*batch\s+(\d+) \|\s+([\d.]+) s", l).groups()
    sec.setdefault(int(c), []).append(float(s))

# measured epochs per job in phase 1 (CNN-32) -> estimate of the whole search for each channel count
runs32 = [json.load(open(f)) for f in glob.glob(str(RUNS / "cv_c32_w8_fold*_seed*.json"))]
mean_epochs = np.mean([r["epochs_run"] for r in runs32])
print(f"\nmeasured: CNN-32 CV jobs ran {mean_epochs:.0f} epochs on average (early stopping)")
# epoch time of one job = mean over its batch stages (32 -> 64 -> 128 every 33 epochs)
# BEFORE the start the number of epochs was unknown: we used Step 4 (MLP, same early stopping rule) as the guess.
step4_epochs = np.mean([json.load(open(f))["epochs_run"] for f in glob.glob(str(RESULTS_DIR / "mlp_runs_es20" / "seed_*.json"))])
print(f"\nBEFORE the start: guess = {step4_epochs:.0f} epochs per job (mean of the Step 4 MLP runs, same early stopping)")
cv_cost = {c: 15 * step4_epochs * np.mean(sec[c]) for c in sec}                 # CPU seconds, 15 CV jobs per setting
final_cost = {c: 10 * step4_epochs * np.mean(sec[c]) for c in sec}              # 10 final seeds of the chosen setting
for c in sec:
    print(f"  channels {c:2d}: 15 CV jobs -> {cv_cost[c] / 4 / 3600:.1f} h on 4 cores")
with64 = (sum(cv_cost.values()) + final_cost[64]) / 4 / 3600
without64 = (cv_cost[16] + cv_cost[32] + final_cost[32]) / 4 / 3600
print(f"  plan with 64 channels (worst case: 64 chosen): ~{with64:.1f} h -> {'> 6 h: 64 channels skipped' if with64 > 6 else '<= 6 h'}")
print(f"  plan without 64 channels: ~{without64:.1f} h")
print(f"\nAFTER the runs: CNN-32 CV jobs stopped early after {mean_epochs:.0f} epochs on average")
for c in sec:
    per_job = np.mean(sec[c]) * mean_epochs / 60
    total = (15 + 10) * per_job / 4 / 60                    # 15 CV jobs + 10 final seeds, 4 jobs in parallel
    print(f"  channels {c:2d}: ~{per_job:.0f} min per job -> ~{total:.1f} h for 25 jobs on 4 cores")

# %% [3]
def metrics(pred, rows):
    e = pred - y[rows]
    t = y[rows]
    return {"MSE": float(np.mean(e ** 2)), "MAE": float(np.mean(np.abs(e))),
            "R2": float(1 - np.sum(e ** 2) / np.sum((t - t.mean()) ** 2)),
            "Linf": float(np.max(np.abs(e))), "mean_err": float(np.mean(e))}


def test_report(pred_test):
    # pred_test is aligned with te_rows
    m = metrics(pred_test, te_rows)
    out = {"test MSE": m["MSE"], "test MAE": m["MAE"], "test R2": m["R2"], "test Linf": m["Linf"],
           "test mean err": m["mean_err"]}
    first = []
    for p in TEST:
        sel = pid[te_rows] == p
        mp = metrics(pred_test[sel], te_rows[sel])
        out[f"p{p} MSE"], out[f"p{p} Linf"] = mp["MSE"], mp["Linf"]
        first.append(np.flatnonzero(sel)[:FIRST10])
    first = np.concatenate(first)
    out["first 10 min MSE"] = float(np.mean((pred_test[first] - y[te_rows][first]) ** 2))
    out["first 10 min Linf"] = float(np.max(np.abs(pred_test[first] - y[te_rows][first])))
    hot = y[te_rows] > 100
    out["test rows pm>100"] = int(hot.sum())
    return out


def pooled_cv(pattern):
    # pooled held-out CV predictions per seed -> CV MSE per seed and CV MSE on pm > 100 degC
    per_seed = {}
    for f in glob.glob(str(RUNS / pattern)):
        r = json.load(open(f))
        per_seed.setdefault(r["seed"], []).append((np.array(r["eval_rows"]), np.array(r["pred"])))
    res = []
    for seed, parts in sorted(per_seed.items()):
        if len(parts) != 5:
            continue
        rows = np.concatenate([a for a, _ in parts]); pred = np.concatenate([b for _, b in parts])
        e = pred - y[rows]; hot = y[rows] > 100
        res.append({"seed": seed, "CV MSE": float(np.mean(e ** 2)), "CV MSE pm>100": float(np.mean(e[hot] ** 2)),
                    "CV Linf": float(np.max(np.abs(e))), "CV mean err": float(np.mean(e))})
    return pd.DataFrame(res)


print("helpers ready")

# %% [4]
Xb = np.hstack([Z, np.ones((len(Z), 1), np.float32)]).astype(np.float64)


def ols_fit(rows):
    G, b = np.zeros((85, 85)), np.zeros(85)
    for s in range(0, len(rows), 200_000):
        r = rows[s:s + 200_000]
        G += Xb[r].T @ Xb[r]; b += Xb[r].T @ y[r]
    return np.linalg.solve(G, b)


ols_cv_rows, ols_cv_pred = [], []
for k, f in enumerate(folds):
    held = np.isin(pid, f)
    w = ols_fit(np.flatnonzero((split == "train") & ~held))
    rows = np.flatnonzero(held)
    ols_cv_rows.append(rows); ols_cv_pred.append(Xb[rows] @ w)
rows, pred = np.concatenate(ols_cv_rows), np.concatenate(ols_cv_pred)
e = pred - y[rows]; hot = y[rows] > 100
cv_ols = pd.DataFrame([{"seed": 0, "CV MSE": np.mean(e ** 2), "CV MSE pm>100": np.mean(e[hot] ** 2),
                        "CV Linf": np.max(np.abs(e)), "CV mean err": np.mean(e)}])
step4b_cv = json.loads((DATA_DIR / "step4b_spans.json").read_text())["chosen"]["cv_mse"]
print(f"OLS grouped-CV MSE: {cv_ols['CV MSE'][0]:.4f} (Step 4b: {step4b_cv:.4f})")
assert abs(cv_ols["CV MSE"][0] - step4b_cv) < 1e-3

w_ols = ols_fit(tr_rows)
ols_val, ols_test = Xb[va_rows] @ w_ols, Xb[te_rows] @ w_ols
print(f"OLS (all train): validation MSE {metrics(ols_val, va_rows)['MSE']:.3f}, test MSE {metrics(ols_test, te_rows)['MSE']:.3f}")

# %% [5]
cv = {"OLS": cv_ols, "MLP-16": pooled_cv("cv_mlp16_fold*_seed*.json"), "MLP-64": pooled_cv("cv_mlp64_fold*_seed*.json"),
      "CNN-16": pooled_cv("cv_c16_w8_fold*_seed*.json"), "CNN-32": pooled_cv("cv_c32_w8_fold*_seed*.json")}
rows_cv = []
for name, d in cv.items():
    row = {"model": name, "seeds": len(d)}
    for col in ["CV MSE", "CV MSE pm>100", "CV Linf", "CV mean err"]:
        row[col] = d[col].mean()
        row[col + " std"] = d[col].std(ddof=1) if len(d) > 1 else 0.0
    rows_cv.append(row)
cv_table = pd.DataFrame(rows_cv).set_index("model")
display(cv_table.round(2))
cnn_choice = min(["CNN-16", "CNN-32"], key=lambda k: cv_table.loc[k, "CV MSE"])
print("chosen CNN (lowest mean CV MSE):", cnn_choice)

# %% [6]
def load_final(pattern):
    out = []
    for f in sorted(glob.glob(str(RUNS / pattern)), key=lambda s: int(re.search(r"seed(\d+)", s).group(1))):
        r = json.load(open(f))
        rows, pred = np.array(r["eval_rows"]), np.array(r["pred"])
        full = np.full(len(y), np.nan); full[rows] = pred
        out.append({"seed": r["seed"], "file": f, "n_params": r["n_params"], "best_epoch": r["best_epoch"],
                    "history": r["history"], "val": full[va_rows], "test": full[te_rows]})
    return out


final = {"MLP-16": load_final("final_mlp16_seed*.json"), "MLP-64": load_final("final_mlp64_seed*.json"),
         "CNN-32": load_final("final_c32_w8_seed*.json")}
seed_rows = []
for name, runs in final.items():
    for r in runs:
        seed_rows.append({"model": name, "seed": r["seed"], "best epoch": r["best_epoch"],
                          "val MSE": metrics(r["val"], va_rows)["MSE"], **test_report(r["test"])})
seeds_df = pd.DataFrame(seed_rows)
agg = seeds_df.groupby("model")[["val MSE", "test MSE", "test MAE", "test Linf", "test mean err", "first 10 min MSE"]]
summary10 = agg.mean().round(2).astype(str) + " ± " + agg.std(ddof=1).round(2).astype(str)
display(summary10)
chosen = {name: min(runs, key=lambda r: metrics(r["val"], va_rows)["MSE"]) for name, runs in final.items()}
print("validation-chosen seeds:", {k: v["seed"] for k, v in chosen.items()})
corr = {k: np.corrcoef(seeds_df[seeds_df.model == k]["val MSE"], seeds_df[seeds_df.model == k]["test MSE"])[0, 1] for k in final}
print("correlation(validation MSE, test MSE) over seeds:", {k: round(v, 2) for k, v in corr.items()})

# %% [7]
N_EWMA_STATES = 12 * 3 * 2


def memory(name, n_weights, n_bias, window, largest_act):
    ram = (N_EWMA_STATES + window * 84 + largest_act) * 4
    return {"model": name, "params": n_weights + n_bias, "Flash f32 (B)": (n_weights + n_bias) * 4,
            "Flash int8 (B)": n_weights + 4 * n_bias, "RAM f32 (B)": ram,
            "  EWMA states (B)": N_EWMA_STATES * 4, "  window buffer (B)": window * 84 * 4,
            "  largest activation (B)": largest_act * 4}


def cnn_counts(c):
    w = 84 * 2 * c + c * 2 * c + c * 2 * c + c
    b = 3 * c + 1
    return w, b


mem = [memory("OLS", 84, 1, 1, 1),
       memory("MLP-16", 84 * 16 + 16, 16 + 1, 1, 16),
       memory("MLP-64", 84 * 64 + 64, 64 + 1, 1, 64),
       memory("CNN-16", *cnn_counts(16), ct.W, ct.W * 16),
       memory("CNN-32", *cnn_counts(32), ct.W, ct.W * 32)]
mem_df = pd.DataFrame(mem).set_index("model")
assert mem_df.loc["CNN-32", "params"] == final["CNN-32"][0]["n_params"]
assert mem_df.loc["MLP-64", "params"] == final["MLP-64"][0]["n_params"]
display(mem_df)

# %% [8]
big = []
for name in ["OLS", "MLP-16", "MLP-64", "CNN-32"]:
    if name == "OLS":
        val_m, rep, s10 = metrics(ols_val, va_rows)["MSE"], test_report(ols_test), "-"
    else:
        r = chosen[name]
        val_m, rep = metrics(r["val"], va_rows)["MSE"], test_report(r["test"])
        d = seeds_df[seeds_df.model == name]["test MSE"]
        s10 = f"{d.mean():.2f} ± {d.std(ddof=1):.2f}"
    big.append({"model": name, "params": mem_df.loc[name, "params"], "Flash f32": mem_df.loc[name, "Flash f32 (B)"],
                "Flash int8": mem_df.loc[name, "Flash int8 (B)"], "RAM": mem_df.loc[name, "RAM f32 (B)"],
                "CV MSE": f"{cv_table.loc[name, 'CV MSE']:.2f} ± {cv_table.loc[name, 'CV MSE std']:.2f}",
                "CV MSE pm>100": round(cv_table.loc[name, "CV MSE pm>100"], 1),
                "val MSE": round(val_m, 2), **{k: round(v, 2) for k, v in rep.items() if k != "test rows pm>100"},
                "test MSE (10 seeds)": s10})
big_df = pd.DataFrame(big).set_index("model")
pd.set_option("display.max_columns", 40)
display(big_df.T)
print("test rows with pm > 100 degC:", test_report(ols_test)["test rows pm>100"])

# %% [9]
colors = {"OLS": "#1b6ca8", "MLP-16": "#e07b00", "MLP-64": "#b5179e", "CNN-16": "#5aa469", "CNN-32": "#1e7a3a"}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, xcol, xlabel in [(axes[0], "params", "number of parameters (log scale)"),
                         (axes[1], "RAM f32 (B)", "estimated RAM, float32 (bytes)")]:
    for name in cv_table.index:
        ax.errorbar(mem_df.loc[name, xcol], cv_table.loc[name, "CV MSE"], yerr=cv_table.loc[name, "CV MSE std"],
                    fmt="o", ms=9, capsize=4, color=colors[name], label=name)
        ax.annotate(name, (mem_df.loc[name, xcol], cv_table.loc[name, "CV MSE"]), textcoords="offset points",
                    xytext=(8, 6), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel("grouped 5-fold CV MSE (degC$^2$)")
    ax.grid(alpha=0.3, which="both")
axes[0].set_title("Accuracy vs model size"); axes[1].set_title("Accuracy vs RAM")
plt.tight_layout(); plt.savefig(RESULTS_DIR / "step4c_cost_vs_accuracy.png", dpi=150); plt.show()

# %% [10]
preds_test = {"OLS": ols_test, "MLP-64": chosen["MLP-64"]["test"], "CNN-32": chosen["CNN-32"]["test"]}
fig, axes = plt.subplots(2, 3, figsize=(16, 7), sharex="col", gridspec_kw={"height_ratios": [2, 1]})
for j, (p, limit) in enumerate([(65, None), (72, None), (72, 30)]):
    sel = pid[te_rows] == p
    n = sel.sum() if limit is None else limit * 60 * FS
    t = np.arange(n) / FS / 60
    axes[0, j].plot(t, y[te_rows][sel][:n], "k", lw=2, label="measured pm")
    for name, pr in preds_test.items():
        axes[0, j].plot(t, pr[sel][:n], lw=1, color=colors[name], label=name)
        axes[1, j].plot(t, pr[sel][:n] - y[te_rows][sel][:n], lw=1, color=colors[name])
    axes[1, j].axhline(0, color="gray", lw=0.8)
    axes[0, j].set_title(f"profile {p}" + ("" if limit is None else f", first {limit} min"))
    axes[1, j].set_xlabel("time (min)")
axes[0, 0].set_ylabel("pm (degC)"); axes[1, 0].set_ylabel("error (degC)"); axes[0, 0].legend()
plt.tight_layout(); plt.savefig(RESULTS_DIR / "step4c_test_predictions.png", dpi=150); plt.show()

# %% [11]
fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
for ax, name in zip(axes, ["MLP-16", "MLP-64", "CNN-32"]):
    for r in final[name]:
        h = pd.DataFrame(r["history"])
        ax.plot(h.epoch, h.loss * y_sd ** 2, color="#1b6ca8", alpha=0.5, lw=1)
        ax.plot(h.epoch, h.val_loss * y_sd ** 2, color="#d1495b", alpha=0.5, lw=1)
    ax.plot([], [], color="#1b6ca8", label="train"); ax.plot([], [], color="#d1495b", label="validation (profile 58)")
    ax.set_yscale("log"); ax.set_title(f"{name}, 10 seeds"); ax.set_xlabel("epoch"); ax.grid(alpha=0.3, which="both")
axes[0].set_ylabel("MSE (degC$^2$)"); axes[0].legend()
plt.tight_layout(); plt.savefig(RESULTS_DIR / "step4c_learning_curves.png", dpi=150); plt.show()

# The logged MLP train loss is measured WITH dropout switched on, so it looks worse than it is.
# Fair check: predict the train profiles with the saved final models (dropout off), every 10th row.
sub = tr_rows[::10]
train_vs_cv = [{"model": "OLS", "train MSE (no dropout)": metrics(Xb[sub] @ w_ols, sub)["MSE"],
                "CV MSE": cv_table.loc["OLS", "CV MSE"], "median best epoch": np.nan}]
for name in ["MLP-16", "MLP-64", "CNN-32"]:
    tr_mse = []
    for r in final[name]:
        m = tf.keras.models.load_model(r["file"].replace(".json", ".keras"))
        tr_mse.append(metrics(ct.predict(m, data, sub, window=name.startswith("CNN")), sub)["MSE"])
    train_vs_cv.append({"model": name, "train MSE (no dropout)": np.mean(tr_mse), "CV MSE": cv_table.loc[name, "CV MSE"],
                        "median best epoch": np.median([r["best_epoch"] for r in final[name]])})
tvc = pd.DataFrame(train_vs_cv).set_index("model")
tvc["ratio CV / train"] = tvc["CV MSE"] / tvc["train MSE (no dropout)"]
display(tvc.round(2))

# %% [12]
EXPORT = DATA_DIR
cnn = chosen["CNN-32"]
model = tf.keras.models.load_model(cnn["file"].replace(".json", ".keras"))
model.save(EXPORT / "step4c_cnn.keras")
print(f"chosen CNN-32 = seed {cnn['seed']} | params {model.count_params()}")

f32 = tf.lite.TFLiteConverter.from_keras_model(model).convert()
(EXPORT / "step4c_cnn_f32.tflite").write_bytes(f32)

rng = np.random.default_rng(0)
rep_rows = rng.choice(tr_rows, 1000, replace=False)
offsets = np.arange(-(ct.W - 1), 1)
rep_windows = data["Zpad"][data["end"][rep_rows][:, None] + offsets[None, :]]
assert set(np.unique(pid[rep_rows])) <= set(np.unique(pid[tr_rows]))


def representative():
    for w in rep_windows:
        yield [w[None].astype(np.float32)]


conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = representative
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.int8
conv.inference_output_type = tf.int8
i8 = conv.convert()
(EXPORT / "step4c_cnn_int8.tflite").write_bytes(i8)
print(f"TFLite float32: {len(f32):,} bytes | TFLite int8: {len(i8):,} bytes (file sizes incl. graph overhead)")

# %% [13]
def run_tflite(blob, rows, batch=4096):
    it = tf.lite.Interpreter(model_content=blob)
    inp, outp = it.get_input_details()[0], it.get_output_details()[0]
    s_in, z_in = inp["quantization"]; s_out, z_out = outp["quantization"]
    res = []
    for s in range(0, len(rows), batch):
        r = rows[s:s + batch]
        x = data["Zpad"][data["end"][r][:, None] + offsets[None, :]].astype(np.float32)
        if inp["dtype"] == np.int8:
            x = np.clip(np.round(x / s_in + z_in), -128, 127).astype(np.int8)
        it.resize_tensor_input(inp["index"], x.shape); it.allocate_tensors()
        it.set_tensor(inp["index"], x); it.invoke()
        o = it.get_tensor(outp["index"])[:, 0].astype(np.float64)
        if outp["dtype"] == np.int8:
            o = (o - z_out) * s_out
        res.append(o)
    return np.concatenate(res) * y_sd + y_mu, (s_in, z_in, s_out, z_out)


ev_rows = np.concatenate([va_rows, te_rows])
p_keras = ct.predict(model, data, ev_rows)
p_f32, _ = run_tflite(f32, ev_rows)
p_i8, q = run_tflite(i8, ev_rows)
nv = len(va_rows)
print(f"max |TFLite f32 - Keras| = {np.max(np.abs(p_f32 - p_keras)):.2e} degC")
print(f"max |int8 - f32| = {np.max(np.abs(p_i8 - p_f32)):.3f} degC, mean |int8 - f32| = {np.mean(np.abs(p_i8 - p_f32)):.3f} degC")
s_in, z_in, s_out, z_out = q
lo, hi = (-128 - z_in) * s_in, (127 - z_in) * s_in
print(f"int8 input grid: step {s_in:.4f} (z-units), range [{lo:.2f}, {hi:.2f}] | output step {s_out * y_sd:.3f} degC")
for nm, rr in [("train", tr_rows), ("test", te_rows)]:
    print(f"  {nm}: {np.mean((Z[rr] < lo) | (Z[rr] > hi)) * 100:.3f} % of feature values are clipped by the int8 input grid")

cmp = pd.DataFrame({"Keras float32": {"val MSE": metrics(p_keras[:nv], va_rows)["MSE"], **test_report(p_keras[nv:])},
                    "TFLite float32": {"val MSE": metrics(p_f32[:nv], va_rows)["MSE"], **test_report(p_f32[nv:])},
                    "TFLite int8": {"val MSE": metrics(p_i8[:nv], va_rows)["MSE"], **test_report(p_i8[nv:])}})
display(cmp.round(3))

# %% [14]
hot_rows = tr_rows[y[tr_rows] > 100]
hot_f32, _ = run_tflite(f32, hot_rows)
hot_i8, _ = run_tflite(i8, hot_rows)
d = hot_i8 - hot_f32
print(f"train rows with pm > 100 degC: {len(hot_rows):,}")
print(f"int8 - float32 on these rows: mean {d.mean():+.3f}, mean |.| {np.abs(d).mean():.3f}, max |.| {np.abs(d).max():.3f} degC")
cold = tr_rows[y[tr_rows] <= 100][::20]
dc = run_tflite(i8, cold)[0] - run_tflite(f32, cold)[0]
print(f"for comparison, pm <= 100 degC (every 20th row): mean |.| {np.abs(dc).mean():.3f}, max |.| {np.abs(dc).max():.3f} degC")

# %% [15]
te_pid = pid[te_rows]
sample_index = np.concatenate([np.arange((te_pid == p).sum()) for p in pd.unique(te_pid)])
golden = pd.DataFrame({"profile_id": te_pid, "sample_index": sample_index, "pm_measured": y[te_rows],
                       "pm_pred_keras_f32": p_keras[nv:], "pm_pred_tflite_f32": p_f32[nv:], "pm_pred_tflite_int8": p_i8[nv:]})
golden.to_csv(DATA_DIR / "step4c_cnn_test_predictions.csv", index=False)
meta = {"model": "CNN-32 (causal Conv1D k=2, dilations 1/2/4, ReLU, last step -> Dense(1))",
        "seed": cnn["seed"], "params": int(model.count_params()), "window": ct.W, "n_features": 84,
        "features": "data/step4b_features.npz / data/step4b_scaler.json (spans 330, 1920, 8700, 'rest' init)",
        "padding": "at the start of every profile the window is filled with copies of the first feature row",
        "target_scaling": {"y_mu": y_mu, "y_sd": y_sd},
        "int8": {"input_scale": float(s_in), "input_zero_point": int(z_in), "output_scale": float(s_out),
                 "output_zero_point": int(z_out), "representative_dataset": "1000 random train windows, rng seed 0"},
        "files": {"keras": "data/step4c_cnn.keras", "tflite_f32": "data/step4c_cnn_f32.tflite",
                  "tflite_int8": "data/step4c_cnn_int8.tflite", "golden": "data/step4c_cnn_test_predictions.csv"},
        "metrics_test": {k: cmp[k].to_dict() for k in cmp.columns}}
(DATA_DIR / "step4c_cnn_params.json").write_text(json.dumps(meta, indent=2))
display(golden.head())
print("saved:", ", ".join(meta["files"].values()), "+ data/step4c_cnn_params.json")
