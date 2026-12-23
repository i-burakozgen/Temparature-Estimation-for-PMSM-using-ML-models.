"""
Step 4d - CNN-32 with spatial dropout, seed rule (best-CV seed is deployed), int8 post-training
quantisation of all models, hand-written int8 OLS, deployment exports (step4d_*).

Converted from step4d_dropout_int8.ipynb (code cells only). Run from the Python/ folder:
    cd Python && python step4d_dropout_int8.py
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
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import contextlib

import cnn_train as ct
tf.get_logger().setLevel("ERROR")


@contextlib.contextmanager
def quiet():
    # silence the converter's C++/absl prints (fd 1 and 2) so the notebook stays readable
    import sys
    sys.stdout.flush(); sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    with open(os.devnull, "w") as null:
        os.dup2(null.fileno(), 1); os.dup2(null.fileno(), 2)
        try:
            with contextlib.redirect_stdout(open(os.devnull, "w")):
                yield
        finally:
            os.dup2(saved[0], 1); os.dup2(saved[1], 2)
            os.close(saved[0]); os.close(saved[1])

print("python", __import__("sys").version.split()[0], "| tensorflow", tf.__version__)
FS = 2
FIRST10 = 10 * 60 * FS
DATA_DIR = Path("..") / "data"
RESULTS_DIR = Path("results")
RUNS = RESULTS_DIR / "cnn_runs"
VAL, TEST = [58], [65, 72]
DO = "c32_w8_do35_lr1e-03"                      # file tag of the dropout CNN runs

data = ct.load_data()
Z, y, pid, split = data["Z"], data["y"], data["pid"], data["split"]
y_mu, y_sd = data["y_mu"], data["y_sd"]
folds = json.loads((DATA_DIR / "step4b_spans.json").read_text())["folds"]
tr_rows = np.flatnonzero(split == "train")
va_rows = np.flatnonzero(split == "validation")
te_rows = np.flatnonzero(split == "test")
starts = {int(p): int(np.flatnonzero(pid == p)[0]) for p in np.unique(pid)}
print(f"features {Z.shape[1]} | rows: train {len(tr_rows):,}, validation {len(va_rows):,}, test {len(te_rows):,}")
print(f"train rows with pm > 100 degC: {(y[tr_rows] > 100).sum():,} | test rows with pm > 100 degC: {(y[te_rows] > 100).sum():,}")

# %% [2]
rows_t = []
for kind, pat in [("CV (5 folds x 2 seeds)", f"cv_{DO}_fold*_seed*.json"), ("final (10 seeds)", f"final_{DO}_seed*.json")]:
    js = [json.load(open(f)) for f in glob.glob(str(RUNS / pat))]
    ep = np.array([j["epochs_run"] for j in js]); sec = np.array([j["train_seconds"] for j in js])
    rows_t.append({"jobs": kind, "n": len(js), "epochs run (median)": np.median(ep), "best epoch (median)": np.median([j["best_epoch"] for j in js]),
                   "s per epoch (mean)": (sec / ep).mean(), "CPU hours": sec.sum() / 3600, "wall hours (4 parallel)": sec.sum() / 3600 / 4})
display(pd.DataFrame(rows_t).set_index("jobs").round(2))
log = (RESULTS_DIR / "step4d_driver_log.txt").read_text()
print(log)

# %% [3]
def metrics(pred, rows):
    e = pred - y[rows]
    t = y[rows]
    return {"MSE": float(np.mean(e ** 2)), "MAE": float(np.mean(np.abs(e))),
            "R2": float(1 - np.sum(e ** 2) / np.sum((t - t.mean()) ** 2)),
            "Linf": float(np.max(np.abs(e))), "mean_err": float(np.mean(e))}


def test_report(pred_test):
    m = metrics(pred_test, te_rows)
    out = {"test MSE": m["MSE"], "test MAE": m["MAE"], "test Linf": m["Linf"], "test mean err": m["mean_err"]}
    first = []
    for p in TEST:
        sel = pid[te_rows] == p
        out[f"p{p} MSE"] = metrics(pred_test[sel], te_rows[sel])["MSE"]
        first.append(np.flatnonzero(sel)[:FIRST10])
    first = np.concatenate(first)
    out["first 10 min MSE"] = float(np.mean((pred_test[first] - y[te_rows][first]) ** 2))
    return out


def pooled_cv(pattern):
    # pooled held-out CV predictions per seed; also returns the full prediction vector of every seed
    per_seed = {}
    for f in glob.glob(str(RUNS / pattern)):
        r = json.load(open(f))
        per_seed.setdefault(r["seed"], []).append((np.array(r["eval_rows"]), np.array(r["pred"])))
    res, full = [], {}
    for seed, parts in sorted(per_seed.items()):
        assert len(parts) == 5, (pattern, seed, len(parts))
        rows = np.concatenate([a for a, _ in parts]); pred = np.concatenate([b for _, b in parts])
        e = pred - y[rows]; hot = y[rows] > 100
        res.append({"seed": seed, "CV MSE": float(np.mean(e ** 2)), "CV MSE pm>100": float(np.mean(e[hot] ** 2)),
                    "CV Linf": float(np.max(np.abs(e))), "CV mean err": float(np.mean(e)),
                    "CV mean err pm>100": float(np.mean(e[hot]))})
        v = np.full(len(y), np.nan); v[rows] = pred; full[seed] = v
    return pd.DataFrame(res), full


Xb = np.hstack([Z, np.ones((len(Z), 1), np.float32)]).astype(np.float64)


def ols_fit(rows):
    G, b = np.zeros((85, 85)), np.zeros(85)
    for s in range(0, len(rows), 200_000):
        r = rows[s:s + 200_000]
        G += Xb[r].T @ Xb[r]; b += Xb[r].T @ y[r]
    return np.linalg.solve(G, b)


ols_cv_full = np.full(len(y), np.nan)
for f in folds:
    held = np.isin(pid, f)
    ols_cv_full[held] = Xb[held] @ ols_fit(np.flatnonzero((split == "train") & ~held))
cv_rows = np.flatnonzero(~np.isnan(ols_cv_full))
e = ols_cv_full[cv_rows] - y[cv_rows]; hot = y[cv_rows] > 100
cv_ols = pd.DataFrame([{"seed": 0, "CV MSE": np.mean(e ** 2), "CV MSE pm>100": np.mean(e[hot] ** 2), "CV Linf": np.abs(e).max(),
                        "CV mean err": e.mean(), "CV mean err pm>100": e[hot].mean()}])
w_ols = ols_fit(tr_rows)
ols_val, ols_test = Xb[va_rows] @ w_ols, Xb[te_rows] @ w_ols
print(f"OLS CV MSE {cv_ols['CV MSE'][0]:.4f} (Step 4b: 6.9406) | OLS test MSE {metrics(ols_test, te_rows)['MSE']:.3f}")

# %% [4]
cv_specs = {"OLS": None, "MLP-16": "cv_mlp16_fold*_seed*.json", "MLP-64": "cv_mlp64_fold*_seed*.json",
            "CNN-16": "cv_c16_w8_fold*_seed*.json", "CNN-32": "cv_c32_w8_fold*_seed*.json",
            "CNN-32+DO": f"cv_{DO}_fold*_seed*.json"}
cv, cv_full = {"OLS": cv_ols}, {"OLS": {0: ols_cv_full}}
for name, pat in cv_specs.items():
    if pat:
        cv[name], cv_full[name] = pooled_cv(pat)
cols = ["CV MSE", "CV MSE pm>100", "CV Linf", "CV mean err", "CV mean err pm>100"]
cv_table = pd.DataFrame({name: {"seeds": len(d), **{c: d[c].mean() for c in cols},
                                **{c + " std": (d[c].std(ddof=1) if len(d) > 1 else 0.0) for c in cols}}
                         for name, d in cv.items()}).T
display(cv_table[["seeds", "CV MSE", "CV MSE std", "CV MSE pm>100", "CV Linf", "CV mean err", "CV mean err pm>100"]].astype(float).round(2))
print("per seed:")
display(pd.concat({k: v.set_index("seed")[cols] for k, v in cv.items()}).round(2))

# %% [5]
def load_final(pattern):
    out = []
    for f in sorted(glob.glob(str(RUNS / pattern)), key=lambda s: int(re.search(r"seed(\d+)", s).group(1))):
        r = json.load(open(f))
        full = np.full(len(y), np.nan); full[np.array(r["eval_rows"])] = r["pred"]
        out.append({"seed": r["seed"], "file": f, "n_params": r["n_params"], "best_epoch": r["best_epoch"],
                    "history": r["history"], "val": full[va_rows], "test": full[te_rows]})
    return out


final = {"MLP-16": load_final("final_mlp16_seed*.json"), "MLP-64": load_final("final_mlp64_seed*.json"),
         "CNN-32": load_final("final_c32_w8_seed*.json"), "CNN-32+DO": load_final(f"final_{DO}_seed*.json")}
seed_rows = []
for name, runs in final.items():
    assert len(runs) == 10, name
    for r in runs:
        seed_rows.append({"model": name, "seed": r["seed"], "best epoch": r["best_epoch"],
                          "val MSE": metrics(r["val"], va_rows)["MSE"], **test_report(r["test"])})
seeds_df = pd.DataFrame(seed_rows)

deploy_seed = {name: int(cv[name].loc[cv[name]["CV MSE"].idxmin(), "seed"]) for name in final}
old_seed = {name: min(runs, key=lambda r: metrics(r["val"], va_rows)["MSE"])["seed"] for name, runs in final.items()}
deploy = {name: next(r for r in final[name] if r["seed"] == deploy_seed[name]) for name in final}
pol = []
for name in final:
    s = seeds_df[seeds_df.model == name].set_index("seed")
    pol.append({"model": name, "old rule: seed (best val p58)": old_seed[name], "old: test MSE": s.loc[old_seed[name], "test MSE"],
                "NEW rule: seed (best CV MSE)": deploy_seed[name], "NEW: test MSE": s.loc[deploy_seed[name], "test MSE"],
                "10 seeds test MSE mean": s["test MSE"].mean(), "10 seeds test MSE std": s["test MSE"].std(ddof=1),
                "corr(val, test)": np.corrcoef(s["val MSE"], s["test MSE"])[0, 1]})
display(pd.DataFrame(pol).set_index("model").round(2))

agg = seeds_df.groupby("model", sort=False)[["test MSE", "test MAE", "test Linf", "test mean err", "first 10 min MSE"]]
summary10 = agg.mean().round(2).astype(str) + " ± " + agg.std(ddof=1).round(2).astype(str)
display(summary10)

# %% [6]
N_EWMA_STATES = 12 * 3 * 2


def memory(n_weights, n_bias, window, largest_act):
    return {"params": n_weights + n_bias, "Flash f32 (B)": (n_weights + n_bias) * 4, "Flash int8 (B)": n_weights + 4 * n_bias,
            "RAM f32 (B)": (N_EWMA_STATES + window * 84 + largest_act) * 4,
            "RAM int8 (B)": N_EWMA_STATES * 4 + window * 84 + largest_act}   # EWMA states stay float32


def cnn_counts(c):
    return 84 * 2 * c + c * 2 * c + c * 2 * c + c, 3 * c + 1


mem_df = pd.DataFrame({"OLS": memory(84, 1, 1, 1), "MLP-16": memory(84 * 16 + 16, 17, 1, 16), "MLP-64": memory(84 * 64 + 64, 65, 1, 64),
                       "CNN-16": memory(*cnn_counts(16), ct.W, ct.W * 16), "CNN-32": memory(*cnn_counts(32), ct.W, ct.W * 32),
                       "CNN-32+DO": memory(*cnn_counts(32), ct.W, ct.W * 32)}).T
assert mem_df.loc["CNN-32+DO", "params"] == final["CNN-32+DO"][0]["n_params"]

big = {}
for name in ["OLS", "MLP-16", "MLP-64", "CNN-32", "CNN-32+DO"]:
    col = {**mem_df.loc[name].to_dict(),
           "CV MSE": f"{cv_table.loc[name, 'CV MSE']:.2f} ± {cv_table.loc[name, 'CV MSE std']:.2f}",
           "CV MSE pm>100": f"{cv_table.loc[name, 'CV MSE pm>100']:.1f}",
           "CV mean err pm>100": f"{cv_table.loc[name, 'CV mean err pm>100']:+.2f}",
           "CV Linf": f"{cv_table.loc[name, 'CV Linf']:.1f}"}
    if name == "OLS":
        rep = test_report(ols_test)
        for k in ["test MSE", "test MAE", "test Linf", "test mean err", "first 10 min MSE"]:
            col[k + " (10 seeds)"] = f"{rep[k]:.2f} (no seed)"
        col["STM32 model: seed"] = "-"
        for k in ["test MSE", "test Linf", "p65 MSE", "p72 MSE"]:
            col["STM32 model: " + k] = round(rep[k], 2)
    else:
        for k in ["test MSE", "test MAE", "test Linf", "test mean err", "first 10 min MSE"]:
            col[k + " (10 seeds)"] = summary10.loc[name, k]
        rep = test_report(deploy[name]["test"])
        col["STM32 model: seed"] = deploy_seed[name]
        for k in ["test MSE", "test Linf", "p65 MSE", "p72 MSE"]:
            col["STM32 model: " + k] = round(rep[k], 2)
    big[name] = col
big_df = pd.DataFrame(big)
pd.set_option("display.max_rows", 60)
display(big_df)

# %% [7]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
for ax, name in zip(axes, ["CNN-32", "CNN-32+DO"]):
    for r in final[name]:
        h = pd.DataFrame(r["history"])
        ax.plot(h.epoch, h.loss * y_sd ** 2, color="#1b6ca8", alpha=0.5, lw=1)
        ax.plot(h.epoch, h.val_loss * y_sd ** 2, color="#d1495b", alpha=0.5, lw=1)
    ax.plot([], [], color="#1b6ca8", label="train (logged, dropout on)" if "DO" in name else "train")
    ax.plot([], [], color="#d1495b", label="validation (profile 58)")
    ax.set_yscale("log"); ax.grid(alpha=0.3, which="both"); ax.set_xlabel("epoch"); ax.legend()
    ax.set_title({"CNN-32": "CNN-32 (Step 4c), 10 seeds", "CNN-32+DO": "CNN-32 + SpatialDropout 0.35, lr 1e-3, 10 seeds"}[name])
axes[0].set_ylabel("MSE (degC$^2$)")
plt.tight_layout(); plt.savefig(RESULTS_DIR / "step4d_learning_curves.png", dpi=150); plt.show()

sub = tr_rows[::10]
tvc = [{"model": "OLS", "train MSE (no dropout)": metrics(Xb[sub] @ w_ols, sub)["MSE"], "median best epoch": np.nan}]
for name in ["MLP-16", "MLP-64", "CNN-32", "CNN-32+DO"]:
    tr_mse = [metrics(ct.predict(tf.keras.models.load_model(r["file"].replace(".json", ".keras")), data, sub,
                                 window=name.startswith("CNN")), sub)["MSE"] for r in final[name]]
    tvc.append({"model": name, "train MSE (no dropout)": np.mean(tr_mse),
                "median best epoch": np.median([r["best_epoch"] for r in final[name]])})
tvc = pd.DataFrame(tvc).set_index("model")
tvc["CV MSE"] = cv_table.loc[tvc.index, "CV MSE"].astype(float)
tvc["ratio CV / train"] = tvc["CV MSE"] / tvc["train MSE (no dropout)"]
display(tvc.round(2))

# %% [8]
bins = [-np.inf, 40, 60, 80, 100, np.inf]
labels = ["< 40", "40-60", "60-80", "80-100", "> 100"]
band = pd.cut(y[cv_rows], bins, labels=labels)
out = {}
for name in ["OLS", "MLP-64", "CNN-32", "CNN-32+DO"]:
    e = np.concatenate([v[cv_rows] - y[cv_rows] for v in cv_full[name].values()])
    b = np.tile(np.asarray(band), len(cv_full[name]))
    g = pd.DataFrame({"e": e, "band": b}).groupby("band", observed=True)["e"]
    out[(name, "mean err")] = g.mean(); out[(name, "MSE")] = g.apply(lambda s: np.mean(s ** 2))
band_df = pd.DataFrame(out)
band_df.insert(0, "rows", pd.Series(band).value_counts().reindex(labels).values)
display(band_df.round(2))

# %% [9]
rng = np.random.default_rng(0)
rep_rows = rng.choice(tr_rows, 1000, replace=False)
assert set(np.unique(pid[rep_rows])) <= set(np.unique(pid[tr_rows]))
offsets = np.arange(-(ct.W - 1), 1)


def inputs(rows, window):
    if window:
        return data["Zpad"][data["end"][rows][:, None] + offsets[None, :]].astype(np.float32)
    return Z[rows].astype(np.float32)


# OLS as a Keras Dense(1) that outputs the standardised target, like the networks
ols_keras = tf.keras.Sequential([tf.keras.Input((84,)), tf.keras.layers.Dense(1)])
ols_keras.layers[0].set_weights([(w_ols[:84] / y_sd)[:, None].astype(np.float32), np.array([(w_ols[84] - y_mu) / y_sd], np.float32)])
assert np.allclose(ct.predict(ols_keras, data, te_rows, window=False), ols_test, atol=1e-3)

models = {"OLS": (ols_keras, False)}
for name in ["MLP-16", "MLP-64", "CNN-32+DO", "CNN-32"]:
    models[name] = (tf.keras.models.load_model(deploy[name]["file"].replace(".json", ".keras")), name.startswith("CNN"))
print({k: v[0].count_params() for k, v in models.items()}, "| STM32 seeds:", deploy_seed)


def convert(model, window, variant):
    c = tf.lite.TFLiteConverter.from_keras_model(model)
    if variant != "f32":
        rep = inputs(rep_rows, window)
        c.optimizations = [tf.lite.Optimize.DEFAULT]
        c.representative_dataset = lambda: ([r[None]] for r in rep)
        c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        if variant == "int8":
            c.inference_input_type = tf.int8
            c.inference_output_type = tf.int8
    with quiet():
        return c.convert()


def run_tflite(blob, rows, window, batch=4096):
    it = tf.lite.Interpreter(model_content=blob,
                             experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    inp, outp = it.get_input_details()[0], it.get_output_details()[0]
    s_in, z_in = inp["quantization"]; s_out, z_out = outp["quantization"]
    res = []
    for s in range(0, len(rows), batch):
        x = inputs(rows[s:s + batch], window)
        if inp["dtype"] == np.int8:
            x = np.clip(np.round(x / s_in + z_in), -128, 127).astype(np.int8)
        it.resize_tensor_input(inp["index"], x.shape); it.allocate_tensors()
        it.set_tensor(inp["index"], x); it.invoke()
        o = it.get_tensor(outp["index"])[:, 0].astype(np.float64)
        if outp["dtype"] == np.int8:
            o = (o - z_out) * s_out
        res.append(o)
    return np.concatenate(res) * y_sd + y_mu


def output_step(blob):
    # degC per int8 step of the last int8 tensor (model output in (a), DEQUANTIZE input in (b))
    it = tf.lite.Interpreter(model_content=blob); it.allocate_tensors()
    outp = it.get_output_details()[0]
    if outp["dtype"] == np.int8:
        return outp["quantization"][0] * y_sd
    det = {t["index"]: t for t in it.get_tensor_details()}
    deq = [o for o in it._get_ops_details() if o["op_name"] == "DEQUANTIZE"]
    return det[deq[-1]["inputs"][0]]["quantization"][0] * y_sd


blobs = {name: {v: convert(m, win, v) for v in ["f32", "int8", "int8_fio"]} for name, (m, win) in models.items()}
in_q = {name: tf.lite.Interpreter(model_content=b["int8"]).get_input_details()[0]["quantization"] for name, b in blobs.items()}
print("TFLite sizes (B):", {n: {v: len(b) for v, b in bb.items()} for n, bb in blobs.items()})

# %% [10]
hot_rows = tr_rows[y[tr_rows] > 100]
pred, pred_hot = {}, {}
for name, (m, win) in models.items():
    for v, b in blobs[name].items():
        pred[(name, v)] = run_tflite(b, te_rows, win)
        pred_hot[(name, v)] = run_tflite(b, hot_rows, win)
    keras_te = ct.predict(m, data, te_rows, window=win)
    print(f"{name:10s} max |TFLite f32 - Keras| = {np.abs(pred[(name, 'f32')] - keras_te).max():.1e} degC")

# manual int8 OLS (what the C code on the STM32 will do)
s_x, z_x = in_q["OLS"]
w_std, b_std = w_ols[:84] / y_sd, (w_ols[84] - y_mu) / y_sd
s_w = np.abs(w_std).max() / 127
w_q = np.round(w_std / s_w).astype(np.int8)
b_q = np.int32(np.round(b_std / (s_x * s_w)))
it_a = tf.lite.Interpreter(model_content=blobs["OLS"]["int8"]); s_o, z_o = it_a.get_output_details()[0]["quantization"]


def ols_manual(rows, int8_out):
    x_q = np.clip(np.round(Z[rows] / s_x + z_x), -128, 127).astype(np.int32)
    acc = (x_q - z_x) @ w_q.astype(np.int32) + b_q                    # int32 accumulation
    assert np.abs(acc).max() < 2 ** 31
    ys = acc * (s_x * s_w)
    if int8_out:                                                       # requantise to the int8 output grid of TFLite (a)
        ys = (np.clip(np.round(ys / s_o + z_o), -128, 127) - z_o) * s_o
    return ys * y_sd + y_mu


for v, flag in [("manual int8 (int8 out)", True), ("manual int8 (float out)", False)]:
    pred[("OLS", v)] = ols_manual(te_rows, flag); pred_hot[("OLS", v)] = ols_manual(hot_rows, flag)
manual_flash = 84 + 4 + 4 * 4          # int8 weights + int32 bias + 4 float constants (s_x, z_x, s_w*s_x, y scaling)
print(f"manual OLS: s_x {s_x:.4f}, z_x {z_x}, s_w {s_w:.5f}, b_q {b_q}")
print(f"max |manual (int8 out) - TFLite int8 (a)| = {np.abs(pred[('OLS', 'manual int8 (int8 out)')] - pred[('OLS', 'int8')]).max():.4f} degC")
print(f"max |manual (float out) - TFLite int8 (a)| = {np.abs(pred[('OLS', 'manual int8 (float out)')] - pred[('OLS', 'int8')]).max():.4f} degC "
      f"(half an output step = {s_o * y_sd / 2:.3f} degC)")

# where does the OLS int8 error come from? quantise only the inputs, or only the weights
xq_only = (np.clip(np.round(Z[te_rows] / s_x + z_x), -128, 127) - z_x) * s_x
lo_x, hi_x = (-128 - z_x) * s_x, (127 - z_x) * s_x
src = {"float32 (reference)": Xb[te_rows] @ w_ols,
       "int8 inputs only (float weights)": (xq_only @ w_std + b_std) * y_sd + y_mu,
       "int8 weights only (float inputs)": (Z[te_rows] @ (w_q * s_w) + b_std) * y_sd + y_mu,
       "both (manual int8, float out)": pred[("OLS", "manual int8 (float out)")]}
display(pd.DataFrame({k: {"test MSE": metrics(v, te_rows)["MSE"], "max |diff to f32|": np.abs(v - src["float32 (reference)"]).max()}
                      for k, v in src.items()}).T.round(3))
print(f"int8 input grid: step {s_x:.4f} z-units, range [{lo_x:.2f}, {hi_x:.2f}]; "
      f"clipped feature values: train {np.mean((Z[tr_rows] < lo_x) | (Z[tr_rows] > hi_x)) * 100:.3f} %, "
      f"test {np.mean((Z[te_rows] < lo_x) | (Z[te_rows] > hi_x)) * 100:.3f} %")

vname = {"f32": "float32 (reference)", "int8": "(a) full int8 (int8 in/out)", "int8_fio": "(b) int8 inside, float32 in/out",
         "manual int8 (int8 out)": "manual int8, int32 acc (int8 out)", "manual int8 (float out)": "manual int8, int32 acc (float out)"}
q_rows = []
for (name, v), p in pred.items():
    m = metrics(p, te_rows); ref, ref_hot = pred[(name, "f32")], pred_hot[(name, "f32")]
    d, dh = p - ref, pred_hot[(name, v)] - ref_hot
    if v == "f32":
        step = "-"
    elif v.startswith("manual"):
        step = round(s_o * y_sd, 3) if "int8 out" in v else round(s_x * s_w * y_sd, 6)
    else:
        step = round(output_step(blobs[name][v]), 3)
    q_rows.append({"model": name, "variant": vname[v], "test MSE": m["MSE"], "test MAE": m["MAE"], "test Linf": m["Linf"],
                   "test mean err": m["mean_err"], "int8-f32 mean": d.mean(), "int8-f32 max |.|": np.abs(d).max(),
                   "hot rows int8-f32 mean": dh.mean(), "hot rows int8-f32 worst": dh[np.argmax(np.abs(dh))],
                   "output step (degC)": step, "Flash (B)": manual_flash if v.startswith("manual") else len(blobs[name][v])})
q_df = pd.DataFrame(q_rows).set_index(["model", "variant"])
q_df.loc[q_df.index.get_level_values(1) == vname["f32"], ["int8-f32 mean", "int8-f32 max |.|", "hot rows int8-f32 mean", "hot rows int8-f32 worst"]] = np.nan
print(f"hot rows: {len(hot_rows):,} train rows with pm > 100 degC")
display(q_df.round(3))

# %% [11]
ols_cv_int8 = np.full(len(y), np.nan)
for f in folds:
    held = np.isin(pid, f); rows = np.flatnonzero(held)
    wf = ols_fit(np.flatnonzero((split == "train") & ~held))
    wf_std, bf_std = wf[:84] / y_sd, (wf[84] - y_mu) / y_sd
    swf = np.abs(wf_std).max() / 127
    wq, bq = np.round(wf_std / swf).astype(np.int32), np.int32(np.round(bf_std / (s_x * swf)))
    xq = np.clip(np.round(Z[rows] / s_x + z_x), -128, 127).astype(np.int32)
    ols_cv_int8[rows] = ((xq - z_x) @ wq + bq) * (s_x * swf) * y_sd + y_mu
e8 = ols_cv_int8[cv_rows] - y[cv_rows]
cv_int8_ols = float(np.mean(e8 ** 2))
print(f"OLS CV MSE: float {cv_table.loc['OLS', 'CV MSE']:.3f} -> manual int8 {cv_int8_ols:.3f} degC^2 | "
      f"pm>100: {cv_table.loc['OLS', 'CV MSE pm>100']:.2f} -> {np.mean(e8[y[cv_rows] > 100] ** 2):.2f}")

# %% [12]
te_pid = pid[te_rows]
sample_index = np.concatenate([np.arange((te_pid == p).sum()) for p in pd.unique(te_pid)])
slug = {"OLS": "ols", "MLP-16": "mlp16", "MLP-64": "mlp64", "CNN-32+DO": "cnn32do", "CNN-32": "cnn32"}
deploy_meta = {"seed_rule": "STM32 model = final model of the seed with the best grouped-CV MSE (Step 4d, A2)",
               "representative_dataset": "1000 random train rows/windows, numpy default_rng(0)",
               "target_scaling": {"y_mu": y_mu, "y_sd": y_sd}, "window": ct.W, "models": {}}
for name, s in slug.items():
    g = pd.DataFrame({"profile_id": te_pid, "sample_index": sample_index, "pm_measured": y[te_rows],
                      "pm_pred_f32": pred[(name, "f32")], "pm_pred_int8": pred[(name, "int8")], "pm_pred_int8_floatio": pred[(name, "int8_fio")]})
    if name == "OLS":
        g["pm_pred_manual_int8_floatout"] = pred[("OLS", "manual int8 (float out)")]
    g.to_csv(DATA_DIR / f"step4d_{s}_golden.csv", index=False)
    for v, b in blobs[name].items():
        (DATA_DIR / f"step4d_{s}_{v}.tflite").write_bytes(b)
    it = tf.lite.Interpreter(model_content=blobs[name]["int8"])
    deploy_meta["models"][name] = {"seed": deploy_seed.get(name), "keras_source": deploy[name]["file"] if name in deploy else "OLS lstsq (Step 4b features)",
                                   "params": int(models[name][0].count_params()),
                                   "int8_input_quant": list(map(float, it.get_input_details()[0]["quantization"])),
                                   "int8_output_quant": list(map(float, it.get_output_details()[0]["quantization"])),
                                   "files": [f"data/step4d_{s}_{v}.tflite" for v in blobs[name]] + [f"data/step4d_{s}_golden.csv"]}
deploy_meta["models"]["OLS"]["manual_int8"] = {"s_x": float(s_x), "z_x": int(z_x), "s_w": float(s_w), "b_q": int(b_q),
                                               "w_q": w_q.tolist(), "y = (sum((x_q - z_x) * w_q) + b_q) * s_x * s_w * y_sd + y_mu": True}
(DATA_DIR / "step4d_deploy.json").write_text(json.dumps(deploy_meta, indent=2))
print("saved", len(slug), "golden CSVs,", 3 * len(slug), "tflite files and data/step4d_deploy.json")

# %% [13]
colors = {"OLS": "#1b6ca8", "MLP-16": "#e07b00", "MLP-64": "#b5179e", "CNN-16": "#5aa469", "CNN-32": "#1e7a3a", "CNN-32+DO": "#c1121f"}
fig, axes = plt.subplots(1, 3, figsize=(19, 4.8))
ax = axes[0]
for name in cv_table.index:
    x, yv, ye = mem_df.loc[name, "params"], cv_table.loc[name, "CV MSE"], cv_table.loc[name, "CV MSE std"]
    ax.errorbar(x, yv, yerr=ye, fmt="o", ms=9, capsize=4, color=colors[name])
    ax.annotate(name, (x, yv), textcoords="offset points", xytext=(8, 6), fontsize=9)
ax.plot(mem_df.loc["OLS", "params"], cv_int8_ols, "D", ms=7, color=colors["OLS"])
ax.annotate("OLS manual int8 (CV measured)", (mem_df.loc["OLS", "params"], cv_int8_ols), textcoords="offset points", xytext=(8, 4), fontsize=8)
ax.set_xscale("log"); ax.set_xlabel("number of parameters (log)"); ax.set_ylabel("grouped 5-fold CV MSE (degC$^2$)")
ax.set_title("CV accuracy vs model size"); ax.grid(alpha=0.3, which="both")
ax = axes[1]
for name in cv_table.index:
    x, yv, ye = mem_df.loc[name, "RAM f32 (B)"], cv_table.loc[name, "CV MSE"], cv_table.loc[name, "CV MSE std"]
    ax.errorbar(x, yv, yerr=ye, fmt="o", ms=9, capsize=4, color=colors[name])
    ax.annotate(name, (x, yv), textcoords="offset points", xytext=(8, 6), fontsize=9)
    y8 = cv_int8_ols if name == "OLS" else yv
    ax.plot(mem_df.loc[name, "RAM int8 (B)"], y8, "s", ms=8, mfc="none", mew=1.8, color=colors[name])
ax.plot([], [], "ko", label="float32"); ax.plot([], [], "ks", mfc="none", label="int8 (RAM estimate)")
ax.set_xscale("log"); ax.set_xlabel("estimated RAM (bytes, log)"); ax.set_ylabel("grouped 5-fold CV MSE (degC$^2$)")
ax.set_title("CV accuracy vs RAM"); ax.grid(alpha=0.3, which="both"); ax.legend()
ax = axes[2]
for name in models:
    x0, y0 = len(blobs[name]["f32"]), metrics(pred[(name, "f32")], te_rows)["MSE"]
    x1, y1 = len(blobs[name]["int8"]), metrics(pred[(name, "int8")], te_rows)["MSE"]
    ax.plot(x0, y0, "o", ms=9, color=colors[name]); ax.plot(x1, y1, "s", ms=8, mfc="none", mew=1.8, color=colors[name])
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", color=colors[name], alpha=0.6))
    ax.annotate(name, (x0, y0), textcoords="offset points", xytext=(6, 6), fontsize=9)
x2, y2 = manual_flash, metrics(pred[("OLS", "manual int8 (float out)")], te_rows)["MSE"]
ax.plot(x2, y2, "D", ms=7, color=colors["OLS"]); ax.annotate("OLS manual int8", (x2, y2), textcoords="offset points", xytext=(6, -12), fontsize=9)
ax.plot([], [], "ko", label="TFLite float32"); ax.plot([], [], "ks", mfc="none", label="TFLite int8 (a)"); ax.plot([], [], "kD", label="manual int8 (C)")
ax.set_xscale("log"); ax.set_xlabel("Flash (bytes, log): TFLite file / manual C arrays"); ax.set_ylabel("test MSE of the STM32 model (degC$^2$)")
ax.set_title("Test accuracy vs Flash (STM32 models)"); ax.grid(alpha=0.3, which="both"); ax.legend()
plt.tight_layout(); plt.savefig(RESULTS_DIR / "step4d_cost_vs_accuracy.png", dpi=150); plt.show()

# %% [14]
loc = []
for name in ["OLS", "MLP-16", "MLP-64", "CNN-32", "CNN-32+DO"]:
    for seed, v in cv_full[name].items():
        e = v[cv_rows] - y[cv_rows]; k = np.argmax(np.abs(e)); r = cv_rows[k]; p = int(pid[r])
        loc.append({"model": name, "seed": seed, "CV Linf": abs(e[k]), "error sign": "+" if e[k] > 0 else "-", "profile": p,
                    "minute": (r - starts[p]) / FS / 60, "pm at t=0 of that profile": y[starts[p]]})
loc_df = pd.DataFrame(loc)
display(loc_df.round(1))

prof = []
for p in np.unique(pid[cv_rows]):
    first = np.arange(starts[int(p)], starts[int(p)] + FIRST10)
    rest = np.setdiff1d(np.flatnonzero(pid == p), first)
    row = {"profile": int(p), "pm0": y[starts[int(p)]]}
    for name in ["OLS", "CNN-32"]:
        v = cv_full[name][min(cv_full[name])]
        row[f"{name} first 10 min max |e|"] = np.abs(v[first] - y[first]).max()
        row[f"{name} after 10 min max |e|"] = np.abs(v[rest] - y[rest]).max()
    prof.append(row)
prof_df = pd.DataFrame(prof).sort_values("OLS first 10 min max |e|", ascending=False)
display(prof_df.head(8).round(1))
warm = prof_df.pm0 > 35
print(f"profiles with pm0 > 35 degC: {warm.sum()} of {len(prof_df)}")
for name in ["OLS", "CNN-32"]:
    print(f"{name}: median first-10-min max|e|  warm start {prof_df.loc[warm, f'{name} first 10 min max |e|'].median():.1f} degC, "
          f"cold start {prof_df.loc[~warm, f'{name} first 10 min max |e|'].median():.1f} degC")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
ax = axes[0]
ax.scatter(prof_df.pm0, prof_df["OLS first 10 min max |e|"], s=18, color=colors["OLS"], label="OLS")
ax.scatter(prof_df.pm0, prof_df["CNN-32 first 10 min max |e|"], s=18, color=colors["CNN-32"], marker="^", label="CNN-32 (seed 0)")
ax.set_xlabel("pm at the start of the profile (degC)"); ax.set_ylabel("max |CV error| in the first 10 min (degC)")
ax.set_title("Warm start -> large early error"); ax.grid(alpha=0.3); ax.legend()
ax = axes[1]
p = int(loc_df.profile.mode()[0]); r = np.arange(starts[p], starts[p] + 40 * 60 * FS); t = (r - starts[p]) / FS / 60
ax.plot(t, y[r], "k", lw=2, label="measured pm")
for name in ["OLS", "MLP-64", "CNN-32", "CNN-32+DO"]:
    seed = int(cv[name].loc[cv[name]["CV MSE"].idxmin(), "seed"])
    ax.plot(t, cv_full[name][seed][r], lw=1.2, color=colors[name], label=f"{name} (CV)")
ax.set_xlabel("time (min)"); ax.set_ylabel("pm (degC)"); ax.set_title(f"profile {p}, first 40 min (held-out CV predictions)")
ax.grid(alpha=0.3); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(RESULTS_DIR / "step4d_accuracy_limit.png", dpi=150); plt.show()
