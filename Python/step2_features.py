"""
Step 2 - feature engineering: 12 base signals (7 raw + 5 derived) x [raw + 4 EWMA + 4 EWMS] = 108
features, spans 840/1320/3360/6360, 'rest' initialisation, train-only z-score.

Converted from step2_features.ipynb (code cells only). Run from the Python/ folder:
    cd Python && python step2_features.py
"""
try:
    from IPython.display import display
except ImportError:  # plain python
    display = print

# %% [1]
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import lfilter

FS = 2                                   # sampling frequency (Hz)
SPANS = [840, 1320, 3360, 6360]          # EWMA spans in samples (from upb-lea/deep-pmsm)

RAW_SIGNALS = ["ambient", "coolant", "u_d", "u_q", "motor_speed", "i_d", "i_q"]
DERIVED_SIGNALS = ["i_s", "u_s", "S_el", "i_s_omega", "S_el_omega"]
TEMP_SIGNALS = ["ambient", "coolant"]          # temperatures: their memory starts at the first measurement
BASE_SIGNALS = RAW_SIGNALS + DERIVED_SIGNALS   # 12 signals in total
TARGET = "pm"

DATA_PATH = Path("..") / "data" / "measures_v2.csv"
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

for span in SPANS:
    print(f"span {span:5d} samples  =  {span / FS / 60:5.1f} min")
print("Number of base signals:", len(BASE_SIGNALS))

# %% [2]
df = pd.read_csv(DATA_PATH, usecols=RAW_SIGNALS + [TARGET, "profile_id"])
print(f"{len(df):,} rows x {df.shape[1]} columns")
df.head()

# %% [3]
df["i_s"] = np.sqrt(df["i_d"] ** 2 + df["i_q"] ** 2)        # current magnitude (A)
df["u_s"] = np.sqrt(df["u_d"] ** 2 + df["u_q"] ** 2)        # voltage magnitude (V)
df["S_el"] = 1.5 * df["u_s"] * df["i_s"]                    # apparent electrical power (VA)
df["i_s_omega"] = df["i_s"] * df["motor_speed"]             # current x speed interaction
df["S_el_omega"] = df["S_el"] * df["motor_speed"]           # power x speed interaction

df[DERIVED_SIGNALS].describe().T.round(1)

# %% [4]
print(f"Share of samples with i_q < 0 (braking): {(df['i_q'] < 0).mean():.1%}")
print(f"Minimum of i_s: {df['i_s'].min():.3f} A   (must be >= 0)")
print()
print(f"corr(i_q, pm) = {df['i_q'].corr(df[TARGET]):+.2f}")
print(f"corr(i_s, pm) = {df['i_s'].corr(df[TARGET]):+.2f}")

# %% [5]
def ewma(x, span, history=0.0):
    # Recursive EWMA: y[k] = alpha*x[k] + (1-alpha)*y[k-1], with y[-1] = history (the assumed past)
    alpha = 2.0 / (span + 1.0)
    x = np.asarray(x, dtype=np.float64)
    zi = [(1.0 - alpha) * history]                    # filter state that encodes y[-1] = history
    y, _ = lfilter([alpha], [1.0, -(1.0 - alpha)], x, zi=zi)
    return y

# Toy input: OFF for 5 min, ON for 60 min, then OFF again (like profile 2)
t_min = np.arange(165 * 60 * FS) / FS / 60
toy = np.where((t_min >= 5) & (t_min < 65), 1.0, 0.0)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t_min, toy, color="black", linewidth=2, label="input (switch)")
for span, c in zip(SPANS, ["tab:red", "tab:orange", "tab:green", "tab:blue"]):
    ax.plot(t_min, ewma(toy, span), color=c, label=f"EWMA span {span} (~{span / FS / 60:.0f} min)")
ax.set_xlabel("Time (min)")
ax.set_ylabel("Value")
ax.set_title("Toy example: how EWMAs with different spans react to a step")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "step2_toy_ewma.png", dpi=150)
plt.show()

# %% [6]
def ewm_features(x, span, history):
    # Return (EWMA, EWMS) of one profile's signal x, assuming the signal equalled `history` before the profile.
    x = np.asarray(x, dtype=np.float64)
    xc = x - history                                # shift so the assumed past is 0 (variance is shift-invariant)
    m = ewma(xc, span, 0.0)                         # EWMA of shifted x
    m2 = ewma(xc ** 2, span, 0.0)                   # EWMA of shifted x^2
    std = np.sqrt(np.maximum(m2 - m ** 2, 0.0))     # EWMS (clip tiny negatives from round-off)
    return m + history, std                         # shift the mean back


def build_features(df, signals, spans):
    # Build the 108-column feature table, computing EWMA/EWMS separately for each profile.
    columns = {}
    groups = df.groupby("profile_id").indices      # {profile_id: row positions}
    for sig in signals:
        values = df[sig].to_numpy(dtype=np.float64)
        columns[sig] = values
        for span in spans:
            mean_col = np.empty_like(values)
            std_col = np.empty_like(values)
            for rows in groups.values():
                history = values[rows][0] if sig in TEMP_SIGNALS else 0.0   # "motor was at rest" rule
                mean_col[rows], std_col[rows] = ewm_features(values[rows], span, history)
            columns[f"{sig}_ewma{span}"] = mean_col
            columns[f"{sig}_ewms{span}"] = std_col
    return pd.DataFrame(columns, index=df.index)


start = time.time()
X = build_features(df, BASE_SIGNALS, SPANS)
y = df[TARGET]
print(f"Feature table: {X.shape[0]:,} rows x {X.shape[1]} columns   ({time.time() - start:.1f} s)")
print("First 9 column names:", list(X.columns[:9]))

# %% [7]
ewma_cols = [c for c in X.columns if "_ewma" in c]
ewms_cols = [c for c in X.columns if "_ewms" in c]

print("1) number of features      :", X.shape[1], "(expected 108)")
print("2) missing values          :", int(X.isna().sum().sum()))
print("3) minimum EWMS            :", float(X[ewms_cols].min().min()))

first_rows = df.groupby("profile_id").head(1).index
ok = True
for s in BASE_SIGNALS:
    for sp in SPANS:
        expected = X.loc[first_rows, s] * (1.0 if s in TEMP_SIGNALS else 2.0 / (sp + 1.0))
        ok &= np.allclose(X.loc[first_rows, f"{s}_ewma{sp}"], expected)
print("4) start rule applied      :", ok)

# 5) slow, step-by-step reference loop (this is what the STM32 will run)
def ewm_reference(x, span, history):
    alpha = 2.0 / (span + 1.0)
    mean, var = history, 0.0                      # memory before the profile: "motor at rest"
    means, stds = [], []
    for v in x:
        delta = v - mean
        mean = mean + alpha * delta
        var = (1.0 - alpha) * (var + alpha * delta * delta)
        means.append(mean)
        stds.append(np.sqrt(var))
    return np.array(means), np.array(stds)

rows = df.index[df["profile_id"] == 2]
ref_mean, ref_std = ewm_reference(df.loc[rows, "i_s"].to_numpy(), 1320, history=0.0)
err_mean = np.abs(ref_mean - X.loc[rows, "i_s_ewma1320"].to_numpy()).max()
err_std = np.abs(ref_std - X.loc[rows, "i_s_ewms1320"].to_numpy()).max()
print(f"5) fast vs. loop, profile 2, i_s, span 1320 -> max diff: EWMA {err_mean:.2e} A, EWMS {err_std:.2e} A")

# %% [8]
rows = df.index[df["profile_id"] == 2]
t = np.arange(len(rows)) / FS / 60
colors = ["tab:red", "tab:orange", "tab:green", "tab:blue"]

fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
ax[0].plot(t, X.loc[rows, "i_s"], color="lightgray", linewidth=2, label="i_s (raw)")
for span, c in zip(SPANS, colors):
    ax[0].plot(t, X.loc[rows, f"i_s_ewma{span}"], color=c, label=f"EWMA span {span} (~{span / FS / 60:.0f} min)")
ax[0].set_ylabel("i_s (A)")
ax[0].set_title("Profile 2: current magnitude and its EWMAs")
ax[0].legend(fontsize=8)
ax[1].plot(t, y.loc[rows], color="green", linewidth=1.5)
ax[1].set_ylabel("pm (°C)")
ax[1].set_xlabel("Time (min)")
ax[1].set_title("Profile 2: permanent-magnet temperature")
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "step2_profile2_ewma.png", dpi=150)
plt.show()

# %% [9]
corr = X.corrwith(y)

# Raw value vs. its four EWMAs, for every base signal
table = pd.DataFrame({"raw": corr[BASE_SIGNALS].to_numpy()}, index=BASE_SIGNALS)
for span in SPANS:
    table[f"ewma{span}"] = [corr[f"{s}_ewma{span}"] for s in BASE_SIGNALS]
print("Correlation with pm: raw signal vs. its EWMAs")
display(table.round(2))

top = corr.reindex(corr.abs().sort_values(ascending=False).index).head(15)[::-1]
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top.index, top.values, color=["indianred" if v < 0 else "steelblue" for v in top.values])
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Pearson correlation with pm (r)")
ax.set_title("Top 15 features by |correlation| with pm")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "step2_correlation_top15.png", dpi=150)
plt.show()

# %% [10]
VAL_IDS = [58]
TEST_IDS = [65, 72]

split = np.where(df["profile_id"].isin(TEST_IDS), "test",
         np.where(df["profile_id"].isin(VAL_IDS), "validation", "train"))
split = pd.Series(split, index=df.index, name="split")

masks = {name: (split == name).to_numpy() for name in ["train", "validation", "test"]}
for name, m in masks.items():
    n_prof = df.loc[m, "profile_id"].nunique()
    print(f"{name:10s}: {m.sum():9,d} rows  ({m.mean():5.1%})  {n_prof:2d} profiles")

# %% [11]
mu = X[masks["train"]].mean()                 # 108 means, TRAIN rows only
sigma = X[masks["train"]].std()               # 108 standard deviations, TRAIN rows only
print("Features with sigma == 0:", int((sigma == 0).sum()))
sigma = sigma.replace(0.0, 1.0)               # guard: a constant feature would cause division by zero

Z = (X - mu) / sigma                          # standardised features (all rows, train statistics)

check = pd.DataFrame({
    "train mean": Z[masks["train"]].mean(),
    "train std": Z[masks["train"]].std(),
    "val mean": Z[masks["validation"]].mean(),
    "test mean": Z[masks["test"]].mean(),
})
print("\nSummary over all 108 features (after standardisation):")
display(check.describe().loc[["mean", "min", "max"]].round(3))

examples = ["ambient", "motor_speed", "i_s_ewma3360", "S_el_omega"]
print("\nFour example features, before -> after:")
display(pd.DataFrame({
    "raw mean": mu[examples], "raw std": sigma[examples],
    "z mean (train)": Z.loc[masks["train"], examples].mean(),
    "z std (train)": Z.loc[masks["train"], examples].std(),
}).round(2))

# %% [12]
order = sigma.sort_values().index
fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
ax[0].bar(range(len(order)), sigma[order], color="indianred")
ax[0].set_yscale("log")
ax[0].set_ylabel("std (log scale)")
ax[0].set_title("Before standardisation: spread of each of the 108 features (train)")
ax[1].bar(range(len(order)), Z.loc[masks["train"], order].std(), color="steelblue")
ax[1].set_ylim(0, 1.5)
ax[1].set_ylabel("std")
ax[1].set_title("After standardisation: every feature has std = 1")
ax[1].set_xlabel("Feature (sorted by original spread)")
for a in ax:
    a.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "step2_standardisation.png", dpi=150)
plt.show()

# %% [13]
import json

DATA_DIR = Path("..") / "data"
features_path = DATA_DIR / "step2_features.npz"
scaler_path = DATA_DIR / "step2_scaler.json"

np.savez(
    features_path,
    Z=Z.to_numpy(dtype=np.float32),
    y=y.to_numpy(dtype=np.float32),
    profile_id=df["profile_id"].to_numpy(dtype=np.int16),
    split=split.to_numpy(dtype="U10"),
    feature_names=np.array(Z.columns, dtype="U32"),
)

scaler = {
    "description": "Step 2 standardisation constants (train profiles only): z = (x - mu) / sigma",
    "spans": SPANS,
    "base_signals": BASE_SIGNALS,
    "omega_source": "motor_speed (rpm)",
    "ewma_init": "motor-at-rest rule: before each profile the memory holds 0 for all signals except "
                 "TEMP_SIGNALS, whose memory holds the first measurement; EWMS memory starts at 0",
    "temp_signals": TEMP_SIGNALS,
    "val_profiles": VAL_IDS,
    "test_profiles": TEST_IDS,
    "feature_names": list(Z.columns),
    "mu": mu.tolist(),
    "sigma": sigma.tolist(),
}
scaler_path.write_text(json.dumps(scaler, indent=2))

# Read back and compare
loaded = np.load(features_path)
same = np.allclose(loaded["Z"], Z.to_numpy(dtype=np.float32)) and list(loaded["feature_names"]) == list(Z.columns)
print(f"{features_path.name}: {features_path.stat().st_size / 1e6:.0f} MB,  Z shape {loaded['Z'].shape},  read-back identical: {same}")
print(f"{scaler_path.name}: {scaler_path.stat().st_size / 1e3:.0f} kB,  {len(json.loads(scaler_path.read_text())['mu'])} mu values")
