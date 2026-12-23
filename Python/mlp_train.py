"""Step 4: train the paper's MLP (108 -> 16 ReLU -> 1) for several random seeds.

Usage:  python mlp_train.py SEED [SEED ...]
Each seed writes results/mlp_runs/seed_XX.json (weights, history, predictions on val/test).

Paper (Kirchgassner et al., IEEE TEC 2021 / arXiv:2001.06246v1, Tab. II / Sec. III-D):
  1 hidden layer, 16 units, ReLU, dropout 0.13, L2 1.7e-8, Adam lr 5.8e-3,
  batch size 32 -> 64 -> 128 every 33 epochs (99 epochs max),
  lr halved after 10 epochs without training-loss improvement,
  early stopping on a held-out validation set, best of 10 seeds reported.
Our choice: early stopping uses validation profile 58 (not a random 10 % of rows).
"""
import json
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", os.environ.get("MLP_DATA", "step2_features.npz"))
OUT_DIR = os.path.join(ROOT, "Python", "results", os.environ.get("MLP_RUN_NAME", "mlp_runs_es20"))

HIDDEN = int(os.environ.get("MLP_HIDDEN", "16"))   # 16 = paper; 64 = larger MLP of Step 4c (user, 2026-12-21)
DROPOUT = 0.13
L2 = 1.7e-8
LR = 5.8e-3
BATCH_STAGES = [32, 64, 128]
EPOCHS_PER_STAGE = int(os.environ.get("MLP_EPOCHS_PER_STAGE", "33"))
LR_PATIENCE = 10          # epochs without training-loss improvement -> lr / 2
ES_PATIENCE = int(os.environ.get("MLP_ES_PATIENCE", "20"))   # epochs without val improvement -> stop (not given in paper); 1000 = off
THREADS = int(os.environ.get("MLP_THREADS", "2"))


class PaperSchedule(tf.keras.callbacks.Callback):
    """Early stopping + lr halving whose state survives several fit() calls."""

    def __init__(self, seed=0, y_sd=1.0):
        super().__init__()
        self.seed, self.y_sd = seed, y_sd
        self.best_val = np.inf
        self.best_weights = None
        self.best_epoch = -1
        self.val_wait = 0
        self.best_train = np.inf
        self.train_wait = 0
        self.stopped = False
        self.history = []

    def on_epoch_end(self, epoch, logs=None):
        lr = float(self.model.optimizer.learning_rate.numpy())
        self.history.append({"epoch": epoch + 1, "loss": float(logs["loss"]),
                             "val_loss": float(logs["val_loss"]), "lr": lr})
        if logs["val_loss"] < self.best_val:
            self.best_val, self.best_epoch, self.val_wait = logs["val_loss"], epoch + 1, 0
            self.best_weights = self.model.get_weights()
        else:
            self.val_wait += 1
            if self.val_wait >= ES_PATIENCE:
                self.stopped = True
                self.model.stop_training = True
        if logs["loss"] < self.best_train:
            self.best_train, self.train_wait = logs["loss"], 0
        else:
            self.train_wait += 1
            if self.train_wait >= LR_PATIENCE:
                self.model.optimizer.learning_rate.assign(lr / 2)
                self.train_wait = 0
        h = self.history[-1]
        print("seed %d | epoch %2d | train %.2f | val %.2f degC^2 | best val %.2f @ %d | lr %.1e"
              % (self.seed, h["epoch"], h["loss"] * self.y_sd ** 2, h["val_loss"] * self.y_sd ** 2,
                 self.best_val * self.y_sd ** 2, self.best_epoch, h["lr"]), flush=True)


def build_model(seed, n_inputs=108):
    tf.keras.utils.set_random_seed(seed)
    reg = tf.keras.regularizers.l2(L2)
    return tf.keras.Sequential([
        tf.keras.Input((n_inputs,)),
        tf.keras.layers.Dense(HIDDEN, activation="relu", kernel_regularizer=reg),
        tf.keras.layers.Dropout(DROPOUT),
        tf.keras.layers.Dense(1, kernel_regularizer=reg),
    ])


def main(seeds):
    tf.config.threading.set_intra_op_parallelism_threads(THREADS)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    os.makedirs(OUT_DIR, exist_ok=True)
    d = np.load(DATA, allow_pickle=True)
    Z, y, split = d["Z"], d["y"], d["split"]
    tr, va, te = split == "train", split == "validation", split == "test"
    # The target is standardised with TRAIN statistics (the paper's data set was standardised).
    y_mu, y_sd = float(y[tr].mean()), float(y[tr].std())
    ys = ((y - y_mu) / y_sd).astype(np.float32)

    for seed in seeds:
        t0 = time.time()
        model = build_model(seed, Z.shape[1])
        model.compile(tf.keras.optimizers.Adam(LR), loss="mse")
        sched = PaperSchedule(seed, y_sd)
        for stage, bs in enumerate(BATCH_STAGES):
            model.fit(Z[tr], ys[tr], batch_size=bs, shuffle=True, verbose=0,
                      initial_epoch=stage * EPOCHS_PER_STAGE, epochs=(stage + 1) * EPOCHS_PER_STAGE,
                      validation_data=(Z[va], ys[va]), callbacks=[sched])
            if sched.stopped:
                break
        model.set_weights(sched.best_weights)
        pred = model.predict(Z[va | te], batch_size=8192, verbose=0)[:, 0] * y_sd + y_mu
        w1, b1, w2, b2 = [w.tolist() for w in model.get_weights()]
        res = {"seed": seed, "best_epoch": sched.best_epoch, "epochs_run": len(sched.history),
               "early_stopped": sched.stopped, "train_seconds": time.time() - t0,
               "y_mu": y_mu, "y_sd": y_sd, "history": sched.history,
               "weights": {"W1": w1, "b1": b1, "W2": w2, "b2": b2},
               "pred_val_test": pred.astype(float).round(5).tolist()}
        with open(os.path.join(OUT_DIR, "seed_%02d.json" % seed), "w") as f:
            json.dump(res, f)
        print("seed %d done: best epoch %d, %.0f s" % (seed, sched.best_epoch, res["train_seconds"]), flush=True)


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]] or [0])
