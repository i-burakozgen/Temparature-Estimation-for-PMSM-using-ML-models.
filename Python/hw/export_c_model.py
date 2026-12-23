"""
Export the deployed models to a C header for the NUCLEO-F446RE firmware.

Writes Python/hw/c_export/model_data.h with
  * B1  OLS float32 (84 weights + bias),
  * B2  OLS hand-written int8 (Step 4d: per-tensor input scale, int32 accumulator, float output),
  * B3  MLP-16 float32 (84 -> 16 ReLU -> 1, final model of seed 0),
  * B4  MLP-16 int8 (weights and scales from data/step4d_mlp16_int8.tflite; int8 input and hidden
        layer, int32 accumulators, float output),
  * 64 golden rows (evenly spaced over test profiles 65 and 72) and the expected output of every
    model on them, computed in float32 exactly as the C code does.
B4 is also checked against the TFLite interpreter on the whole test set.

Usage:  python Python/hw/export_c_model.py
"""
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).resolve().parent / "c_export" / "model_data.h"
N_GOLDEN = 64
TEST = (65, 72)


def c_array(name, values, ctype, per_line=8, fmt="{:.9g}f"):
    values = list(np.asarray(values).ravel())
    body = []
    for i in range(0, len(values), per_line):
        chunk = values[i:i + per_line]
        body.append("    " + ", ".join(fmt.format(float(v)) if "f" in fmt else fmt.format(int(v)) for v in chunk))
    return f"static const {ctype} {name}[{len(values)}] = {{\n" + ",\n".join(body) + "\n};\n"


def round_half_away(v):
    """C roundf(): halves go away from zero (numpy's round goes to the even number)."""
    return np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))


def mlp16_int8_params():
    """Read the int8 MLP-16 from the Step 4d TFLite file (int8 weights, per-neuron scales)."""
    import tensorflow as tf
    it = tf.lite.Interpreter(str(ROOT / "data" / "step4d_mlp16_int8.tflite"))
    it.allocate_tensors()
    det = {t["index"]: t for t in it.get_tensor_details()}
    ops = [o for o in it._get_ops_details() if o["op_name"] == "FULLY_CONNECTED"]
    assert len(ops) == 2, "expected two dense layers"
    (i_in, i_w1, i_b1), (i_h,) = ops[0]["inputs"], ops[0]["outputs"]
    (_, i_w2, i_b2) = ops[1]["inputs"]

    def qp(i):
        q = det[i]["quantization_parameters"]
        return np.asarray(q["scales"], np.float64), np.asarray(q["zero_points"], np.int64)

    s_in, z_in = qp(i_in)
    s_w1, _ = qp(i_w1)
    s_h, z_h = qp(i_h)
    s_w2, _ = qp(i_w2)
    return dict(
        s_in=float(s_in[0]), z_in=int(z_in[0]), s_h=float(s_h[0]), z_h=int(z_h[0]),
        w1=it.get_tensor(i_w1).astype(np.int32),            # [16, 84]: neuron j, feature i
        b1=it.get_tensor(i_b1).astype(np.int64),            # int32 bias, scale s_in * s_w1[j]
        s_w1=s_w1, w2=it.get_tensor(i_w2).astype(np.int32)[0], b2=int(it.get_tensor(i_b2)[0]),
        s_w2=float(s_w2[0]), tflite=it, i_in=i_in)


def mlp16_int8_forward(x, q, y_mu, y_sd):
    """Exactly what the C code (B4) does, in float32 / int32 like the MCU. x: [n, 84] z-scored."""
    f32 = np.float32
    v = (x.astype(f32) * f32(1.0 / q["s_in"])).astype(f32)
    x_q = np.clip(round_half_away(v) + q["z_in"], -128, 127).astype(np.int64)
    acc1 = (x_q - q["z_in"]) @ q["w1"].T.astype(np.int64) + q["b1"]                 # int32 accumulator
    m1 = (q["s_in"] * q["s_w1"] / q["s_h"]).astype(f32)                             # one multiplier per neuron
    t = (acc1.astype(f32) * m1).astype(f32)
    h_q = np.clip(round_half_away(t) + q["z_h"], q["z_h"], 127).astype(np.int64)    # lower clamp at z_h = ReLU
    acc2 = (h_q - q["z_h"]) @ q["w2"].astype(np.int64) + q["b2"]
    out_scale = f32(q["s_h"] * q["s_w2"] * y_sd)
    return ((acc2.astype(f32) * out_scale).astype(f32) + f32(y_mu)).astype(f32), m1, out_scale


def main():
    d = np.load(ROOT / "data" / "step4b_features.npz", allow_pickle=True)
    Z, y, pid, split = d["Z"], d["y"].astype(np.float64), d["profile_id"], d["split"]
    deploy = json.load(open(ROOT / "data" / "step4d_deploy.json"))

    # OLS float, same fit as the Step 4d notebook (raw target in degC)
    Xb = np.hstack([Z, np.ones((len(Z), 1), np.float32)]).astype(np.float64)
    tr = np.flatnonzero(split == "train")
    G, b = np.zeros((85, 85)), np.zeros(85)
    for s in range(0, len(tr), 200_000):
        r = tr[s:s + 200_000]
        G += Xb[r].T @ Xb[r]
        b += Xb[r].T @ y[r]
    w_ols = np.linalg.solve(G, b)

    # golden rows: evenly spaced over the two test profiles
    te = np.flatnonzero(np.isin(pid, TEST))
    rows = te[np.linspace(0, len(te) - 1, N_GOLDEN).astype(int)]
    x = Z[rows].astype(np.float32)

    # B1: OLS float32 (computed in float32 like the MCU)
    w32 = w_ols.astype(np.float32)
    y_ols = (x @ w32[:84] + w32[84]).astype(np.float32)

    # B2: manual int8 OLS (Step 4d)
    mi = deploy["models"]["OLS"]["manual_int8"]
    y_mu, y_sd = deploy["target_scaling"]["y_mu"], deploy["target_scaling"]["y_sd"]
    s_x, z_x, s_w, b_q = mi["s_x"], mi["z_x"], mi["s_w"], mi["b_q"]
    w_q = np.array(mi["w_q"], np.int32)
    # exactly what the C code does: float32 multiply by 1/s_x, roundf (half away from zero), clamp
    v = (x * np.float32(1.0 / s_x)).astype(np.float32)
    x_q = np.clip(np.sign(v) * np.floor(np.abs(v) + np.float32(0.5)) + z_x, -128, 127).astype(np.int32)
    acc = ((x_q - z_x) * w_q).sum(axis=1) + b_q
    out_scale = np.float32(s_x * s_w * y_sd)
    y_int8 = (acc.astype(np.float32) * out_scale + np.float32(y_mu)).astype(np.float32)

    # B3: MLP-16 float32, final model of seed 0 (Step 4d seed rule)
    import tensorflow as tf
    model = tf.keras.models.load_model(ROOT / "Python" / "results" / "cnn_runs" / "final_mlp16_seed0.keras", compile=False)
    W1, b1, W2, b2 = [w.astype(np.float32) for w in model.get_weights()]
    meta = json.load(open(ROOT / "Python" / "results" / "cnn_runs" / "final_mlp16_seed0.json"))
    m_mu, m_sd = np.float32(meta["y_mu"]), np.float32(meta["y_sd"])
    h = np.maximum(x @ W1 + b1, 0).astype(np.float32)
    y_mlp = ((h @ W2 + b2).ravel() * m_sd + m_mu).astype(np.float32)
    keras_check = model.predict(x, verbose=0).ravel() * m_sd + m_mu
    assert np.abs(keras_check - y_mlp).max() < 1e-3, "MLP numpy forward pass differs from Keras"

    # B4: MLP-16 int8 (Step 4d TFLite int8 model), hand-written: int8 in, int8 hidden, float out
    q = mlp16_int8_params()
    y_mlp8, m1, out_scale8 = mlp16_int8_forward(x, q, m_mu, m_sd)
    # check on the whole test set against the TFLite interpreter (full int8, output dequantised)
    te_all = np.flatnonzero(split == "test")
    y_b4 = mlp16_int8_forward(Z[te_all], q, m_mu, m_sd)[0].astype(np.float64)
    it = q["tflite"]
    it.resize_tensor_input(q["i_in"], [len(te_all), 84])
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    (si, zi), (so, zo) = inp["quantization"], out["quantization"]
    xq = np.clip(np.round(Z[te_all] / si) + zi, -128, 127).astype(np.int8)
    it.set_tensor(inp["index"], xq)
    it.invoke()
    y_tfl = ((it.get_tensor(out["index"]).ravel().astype(np.float64) - zo) * so) * m_sd + m_mu
    yt = y[te_all]
    print(f"B4 on all {len(te_all)} test rows: MSE {np.mean((y_b4 - yt) ** 2):.3f} | TFLite int8 MSE "
          f"{np.mean((y_tfl - yt) ** 2):.3f} | max |B4 - TFLite| {np.abs(y_b4 - y_tfl).max():.3f} degC "
          f"(TFLite output step {so * m_sd:.3f} degC)")

    # sanity check against the Step 4d golden CSV (same test rows)
    import pandas as pd
    for name, ours, col in [("ols", y_ols, "pm_pred_f32"), ("ols", y_int8, "pm_pred_manual_int8_floatout"),
                            ("mlp16", y_mlp, "pm_pred_f32")]:
        g = pd.read_csv(ROOT / "data" / f"step4d_{name}_golden.csv")
        key = dict(zip(zip(g.profile_id, g.sample_index), g[col]))
        ref = []
        for r in rows:
            p = pid[r]
            ref.append(key[(p, int(r - np.flatnonzero(pid == p)[0]))])
        print(f"{name:6s} {col:30s} max |ours - golden csv| = {np.abs(np.array(ref) - ours).max():.4f} degC")

    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w") as f:
        f.write("/* model_data.h - GENERATED by Python/hw/export_c_model.py, do not edit by hand.\n"
                f" * {N_GOLDEN} golden rows from test profiles {TEST}, 84 z-scored features each.\n"
                " * B1 = OLS float32, B2 = OLS manual int8 (Step 4d), B3 = MLP-16 float32 (seed 0),\n"
                " * B4 = MLP-16 int8 (seed 0, weights from data/step4d_mlp16_int8.tflite). */\n"
                "#ifndef MODEL_DATA_H\n#define MODEL_DATA_H\n\n#include <stdint.h>\n\n"
                f"#define N_FEATURES 84\n#define N_GOLDEN   {N_GOLDEN}\n#define MLP_HIDDEN 16\n\n")
        f.write(c_array("golden_x", x, "float", 6))
        f.write(c_array("golden_y_ols_f32", y_ols, "float"))
        f.write(c_array("golden_y_ols_int8", y_int8, "float"))
        f.write(c_array("golden_y_mlp16_f32", y_mlp, "float"))
        f.write(c_array("golden_y_mlp16_int8", y_mlp8, "float"))
        f.write("\n/* B1: y = sum(x[i] * ols_w[i]) + ols_w[84]   (degC) */\n")
        f.write(c_array("ols_w", w32, "float", 6))
        f.write("\n/* B2: x_q = clamp(round(x / S_X) + Z_X, -128, 127);  acc = sum((x_q - Z_X) * w_q) + B_Q;\n"
                " *     y = acc * OUT_SCALE + Y_MU   (degC) */\n")
        f.write(f"#define OLS_Q_INV_S_X  {1.0 / s_x:.9g}f   /* 1 / s_x = {1.0 / s_x:.6f} (multiply is faster than divide) */\n")
        f.write(f"#define OLS_Q_Z_X      ({z_x})\n#define OLS_Q_B_Q      ({b_q})\n")
        f.write(f"#define OLS_Q_OUT_SCALE {float(out_scale):.9g}f   /* s_x * s_w * y_sd */\n")
        f.write(f"#define OLS_Q_Y_MU     {y_mu:.9g}f\n")
        f.write(c_array("ols_w_q", w_q, "int8_t", 16, fmt="{:d}"))
        f.write("\n/* B3: h = relu(x * W1 + b1) (16);  y = (h * W2 + b2) * MLP_Y_SD + MLP_Y_MU   (degC)\n"
                " *     mlp_w1 is stored row by row: mlp_w1[i * 16 + j] = weight from feature i to neuron j */\n")
        f.write(c_array("mlp_w1", W1, "float", 8))
        f.write(c_array("mlp_b1", b1, "float", 8))
        f.write(c_array("mlp_w2", W2, "float", 8))
        f.write(f"#define MLP_B2   {float(b2[0]):.9g}f\n#define MLP_Y_MU {float(m_mu):.9g}f\n#define MLP_Y_SD {float(m_sd):.9g}f\n")
        f.write("\n/* B4: x_q = clamp(round(x * MLPQ_INV_S_IN) + MLPQ_Z_IN, -128, 127)\n"
                " *     acc1[j] = mlpq_b1[j] + sum_i (x_q[i] - MLPQ_Z_IN) * mlpq_w1[i * 16 + j]        (int32)\n"
                " *     h_q[j]  = clamp(round(acc1[j] * mlpq_m1[j]) + MLPQ_Z_H, MLPQ_Z_H, 127)          (ReLU = lower clamp)\n"
                " *     acc2    = MLPQ_B2 + sum_j (h_q[j] - MLPQ_Z_H) * mlpq_w2[j]                     (int32)\n"
                " *     y = acc2 * MLPQ_OUT_SCALE + MLP_Y_MU   (degC) */\n")
        f.write(f"#define MLPQ_INV_S_IN  {1.0 / q['s_in']:.9g}f   /* 1 / input scale */\n")
        f.write(f"#define MLPQ_Z_IN      ({q['z_in']})\n#define MLPQ_Z_H       ({q['z_h']})\n")
        f.write(f"#define MLPQ_B2        ({q['b2']})\n")
        f.write(f"#define MLPQ_OUT_SCALE {float(out_scale8):.9g}f   /* s_h * s_w2 * y_sd */\n")
        f.write(c_array("mlpq_w1", q["w1"].T, "int8_t", 16, fmt="{:d}"))      # stored row by row, like mlp_w1
        f.write(c_array("mlpq_b1", q["b1"], "int32_t", 8, fmt="{:d}"))
        f.write(c_array("mlpq_m1", m1, "float", 8))
        f.write(c_array("mlpq_w2", q["w2"], "int8_t", 16, fmt="{:d}"))
        f.write("\n#endif /* MODEL_DATA_H */\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KiB)")
    print("golden output range: OLS", y_ols.min().round(1), "-", y_ols.max().round(1), "degC")


if __name__ == "__main__":
    main()
