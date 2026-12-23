"""Step 4c: causal CNN (TCN-style) on windows of EWMA features.

Approach after Kirchgassner, Wallscheid & Boecker, "Estimating Electric Motor Temperatures
With Deep Residual Machine Learning", IEEE TPEL 36(7), 7480-7488, 2021 (temporal CNN on
EWMA-filtered inputs). Architecture fixed by the Step 4c specification:
    input (W, 84) -> Conv1D(C, k=2, causal, dilation 1) -> ReLU
                  -> Conv1D(C, k=2, causal, dilation 2) -> ReLU
                  -> Conv1D(C, k=2, causal, dilation 4) -> ReLU
                  -> output of the LAST time step -> Dense(1)
With k=2 and dilations 1, 2, 4 the receptive field is exactly 8 samples (W = 8).

Data rules (same as Steps 1-4b):
  * features = data/step4b_features.npz (3 spans 330/1920/8700, "rest" init, train-only z-score)
  * target pm standardised with train mean/std, as in Step 4
  * windows never cross a profile boundary; at the start of every profile the window is
    filled with copies of that profile's FIRST feature row (= ring buffer initialised with
    the first vector on the board). No row is dropped.
  * windows are built on the fly (tf.data + gather); the full window tensor is never stored.
Training rules (same as Step 4, run A; chosen by the user 2026-12-20 to stay near the 6 h budget):
Adam lr 5.8e-3, batch 32 -> 64 -> 128 every 33 epochs, at most 99 epochs, lr halved after 10 epochs
without train-loss improvement, early stopping after 20 epochs without validation (profile 58)
improvement, and the epoch with the best validation loss is kept.

Usage
  python cnn_train.py time  C [C ...]                 measure seconds per epoch
  python cnn_train.py cv    C FOLD SEED [SEED ...]    train on 4 CV folds, predict the 5th
  python cnn_train.py final C SEED [SEED ...]         train on all train profiles
  python cnn_train.py cv_mlp FOLD SEED [SEED ...]     MLP (Step 4, MLP_HIDDEN units, default 16) on the same CV folds
  python cnn_train.py final_mlp SEED [SEED ...]       MLP (MLP_HIDDEN units) on all train profiles
Results: Python/results/cnn_runs/<mode>_c<C>_..._seed<S>.json
"""
import json
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf

from mlp_train import BATCH_STAGES, EPOCHS_PER_STAGE, LR, PaperSchedule

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "step4b_features.npz")
SPANS_JSON = os.path.join(ROOT, "data", "step4b_spans.json")
OUT_DIR = os.path.join(ROOT, "Python", "results", os.environ.get("CNN_RUN_NAME", "cnn_runs"))
W = int(os.environ.get("CNN_WINDOW", "8"))
THREADS = int(os.environ.get("CNN_THREADS", "2"))
DILATIONS = (1, 2, 4)
KERNEL = 2
# Step 4d (2026-12-21): optional regularisation of the CNN, after Kirchgassner et al. (IEMDC 2019):
# SpatialDropout1D after every Conv1D and a CNN-specific Adam learning rate. Defaults = Step 4c (no dropout, MLP lr).
DROPOUT = float(os.environ.get("CNN_DROPOUT", "0"))
CNN_LR = float(os.environ.get("CNN_LR", str(LR)))
TAG = f"_do{round(DROPOUT * 100)}_lr{CNN_LR:.0e}" if (DROPOUT > 0 or "CNN_LR" in os.environ) else ""


def load_data():
    """Features, standardised target and the padded array used to cut windows."""
    d = np.load(DATA, allow_pickle=True)
    Z, y, pid, split = d["Z"], d["y"].astype(np.float64), d["profile_id"], d["split"]
    tr = split == "train"
    y_mu, y_sd = float(y[tr].mean()), float(y[tr].std())
    ys = ((y - y_mu) / y_sd).astype(np.float32)
    # padded copy: (W-1) copies of the first row in front of every profile (rows are contiguous per profile)
    starts = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1]])
    pad_rows, end_index = [], np.empty(len(Z), dtype=np.int64)
    offset = 0
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else len(Z)
        pad_rows.append(np.repeat(Z[s:s + 1], W - 1, axis=0))
        pad_rows.append(Z[s:e])
        offset += W - 1
        end_index[s:e] = np.arange(s, e) + offset          # position of row i inside the padded array
    Zpad = np.concatenate(pad_rows).astype(np.float32)
    return {"Z": Z, "Zpad": Zpad, "end": end_index, "y": y, "ys": ys, "pid": pid, "split": split,
            "y_mu": y_mu, "y_sd": y_sd}


def make_dataset(data, rows, batch_size, shuffle, seed=0):
    """tf.data pipeline that cuts windows (W, 84) on the fly for the given row indices."""
    Zpad = tf.constant(data["Zpad"])
    offsets = tf.range(-(W - 1), 1, dtype=tf.int64)
    ds = tf.data.Dataset.from_tensor_slices((data["end"][rows], data["ys"][rows]))
    if shuffle:
        ds = ds.shuffle(len(rows), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    ds = ds.map(lambda e, t: (tf.gather(Zpad, e[:, None] + offsets[None, :]), t), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_model(channels, seed=0, n_features=84, window=None):
    tf.keras.utils.set_random_seed(seed)
    window = window or W
    x = inp = tf.keras.Input((window, n_features))
    for d in DILATIONS:
        x = tf.keras.layers.Conv1D(channels, KERNEL, padding="causal", dilation_rate=d, activation="relu")(x)
        if DROPOUT > 0:
            x = tf.keras.layers.SpatialDropout1D(DROPOUT)(x)   # drops whole channels during training only
    x = tf.keras.layers.Cropping1D((window - 1, 0))(x)     # keep only the last time step
    x = tf.keras.layers.Flatten()(x)
    out = tf.keras.layers.Dense(1)(x)
    return tf.keras.Model(inp, out)


def train(data, channels, seed, train_rows, val_rows, epochs_per_stage=EPOCHS_PER_STAGE):
    model = build_model(channels, seed, data["Z"].shape[1])
    model.compile(tf.keras.optimizers.Adam(CNN_LR), loss="mse")
    sched = PaperSchedule(seed, data["y_sd"])
    val_ds = make_dataset(data, val_rows, 4096, shuffle=False)
    for stage, bs in enumerate(BATCH_STAGES):
        model.fit(make_dataset(data, train_rows, bs, shuffle=True, seed=seed + 1000 * stage), verbose=0,
                  initial_epoch=stage * epochs_per_stage, epochs=(stage + 1) * epochs_per_stage,
                  validation_data=val_ds, callbacks=[sched])
        if sched.stopped:
            break
    model.set_weights(sched.best_weights)
    return model, sched


def train_mlp(data, seed, train_rows, val_rows):
    """MLP of Step 4 (MLP_HIDDEN units) on single rows (no window), same schedule."""
    import mlp_train
    model = mlp_train.build_model(seed, data["Z"].shape[1])
    model.compile(tf.keras.optimizers.Adam(LR), loss="mse")
    sched = PaperSchedule(seed, data["y_sd"])
    Z, ys = data["Z"], data["ys"]
    for stage, bs in enumerate(BATCH_STAGES):
        model.fit(Z[train_rows], ys[train_rows], batch_size=bs, shuffle=True, verbose=0,
                  initial_epoch=stage * EPOCHS_PER_STAGE, epochs=(stage + 1) * EPOCHS_PER_STAGE,
                  validation_data=(Z[val_rows], ys[val_rows]), callbacks=[sched])
        if sched.stopped:
            break
    model.set_weights(sched.best_weights)
    return model, sched


def predict(model, data, rows, window=True):
    if not window:
        return model.predict(data["Z"][rows], batch_size=8192, verbose=0)[:, 0] * data["y_sd"] + data["y_mu"]

    p = model.predict(make_dataset(data, rows, 4096, shuffle=False), verbose=0)[:, 0]
    return p * data["y_sd"] + data["y_mu"]


def main(argv):
    tf.config.threading.set_intra_op_parallelism_threads(THREADS)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    os.makedirs(OUT_DIR, exist_ok=True)
    mode = argv[0]
    data = load_data()
    split, pid = data["split"], data["pid"]
    tr_all = np.flatnonzero(split == "train")
    val = np.flatnonzero(split == "validation")
    test = np.flatnonzero(split == "test")

    if mode == "time":
        for c in map(int, argv[1:]):
            model = build_model(c, 0, data["Z"].shape[1])
            model.compile(tf.keras.optimizers.Adam(CNN_LR), loss="mse")
            for bs in BATCH_STAGES:
                n_steps = 1500
                ds = make_dataset(data, tr_all, bs, shuffle=True).take(n_steps + 50)
                it = iter(ds)
                for _ in range(50):                                  # warm-up (graph tracing)
                    model.train_on_batch(*next(it))
                t0 = time.time()
                model.fit(ds.skip(50), verbose=0, epochs=1)
                sec = (time.time() - t0) / n_steps * int(np.ceil(len(tr_all) / bs))
                print(f"channels {c:3d} | params {model.count_params():6d} | batch {bs:3d} | {sec:6.1f} s per epoch "
                      f"(threads {THREADS})", flush=True)
        return

    if mode in ("cv_mlp", "final_mlp"):
        import mlp_train
        h = mlp_train.HIDDEN
        if mode == "cv_mlp":
            fold = int(argv[1])
            folds = json.loads(open(SPANS_JSON).read())["folds"]
            held = np.isin(pid, folds[fold])
            train_rows, eval_rows = np.flatnonzero((split == "train") & ~held), np.flatnonzero(held)
            seeds = argv[2:]
        else:
            fold, seeds = None, argv[1:]
            train_rows, eval_rows = tr_all, np.concatenate([val, test])
        for seed in map(int, seeds):
            t0 = time.time()
            model, sched = train_mlp(data, seed, train_rows, val)
            res = {"mode": mode, "model": f"MLP-{h}", "hidden": h, "fold": fold, "seed": seed,
                   "best_epoch": sched.best_epoch, "epochs_run": len(sched.history), "train_seconds": time.time() - t0,
                   "n_params": int(model.count_params()), "y_mu": data["y_mu"], "y_sd": data["y_sd"],
                   "history": sched.history, "eval_rows": eval_rows.tolist(),
                   "pred": predict(model, data, eval_rows, window=False).astype(float).round(5).tolist()}
            name = f"cv_mlp{h}_fold{fold}_seed{seed}" if mode == "cv_mlp" else f"final_mlp{h}_seed{seed}"
            with open(os.path.join(OUT_DIR, name + ".json"), "w") as f:
                json.dump(res, f)
            if mode == "final_mlp":
                model.save(os.path.join(OUT_DIR, name + ".keras"))
            print(f"{name} done: best epoch {sched.best_epoch}, {res['train_seconds'] / 60:.1f} min", flush=True)
        return

    channels = int(argv[1])
    if mode == "cv":
        fold = int(argv[2])
        folds = json.loads(open(SPANS_JSON).read())["folds"]
        held = np.isin(pid, folds[fold])
        train_rows, eval_rows = np.flatnonzero((split == "train") & ~held), np.flatnonzero(held)
        seeds, tag = argv[3:], f"cv_c{channels}_w{W}{TAG}_fold{fold}"
    else:
        train_rows, eval_rows = tr_all, np.concatenate([val, test])
        seeds, tag = argv[2:], f"final_c{channels}_w{W}{TAG}"
    for seed in map(int, seeds):
        t0 = time.time()
        model, sched = train(data, channels, seed, train_rows, val)
        res = {"mode": mode, "channels": channels, "window": W, "dropout": DROPOUT, "lr": CNN_LR, "seed": seed, "fold": int(argv[2]) if mode == "cv" else None, "best_epoch": sched.best_epoch,
               "epochs_run": len(sched.history), "train_seconds": time.time() - t0,
               "n_params": int(model.count_params()), "y_mu": data["y_mu"], "y_sd": data["y_sd"],
               "history": sched.history, "eval_rows": eval_rows.tolist(),
               "pred": predict(model, data, eval_rows).astype(float).round(5).tolist()}
        name = f"{tag}_seed{seed}"
        with open(os.path.join(OUT_DIR, name + ".json"), "w") as f:
            json.dump(res, f)
        if mode == "final":
            model.save(os.path.join(OUT_DIR, name + ".keras"))
        print(f"{name} done: best epoch {sched.best_epoch}, {res['train_seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
