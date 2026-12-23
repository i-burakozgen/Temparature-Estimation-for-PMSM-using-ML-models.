"""
Step 1 - load measures_v2.csv, profile summary (durations, split), first time-series plots.

Converted from step1_data.ipynb (code cells only). Run from the Python/ folder:
    cd Python && python step1_data.py
"""
try:
    from IPython.display import display
except ImportError:  # plain python
    display = print

# %% [1]
from pathlib import Path          # to build file paths safely
import numpy as np                # numerical computing
import pandas as pd               # tabular data
import matplotlib.pyplot as plt   # plotting

FS = 2  # sampling frequency: 2 samples per second (one row every 0.5 s)

# The notebook lives in "Python/". The data is in "data/" one level up.
DATA_PATH = Path("..") / "data" / "measures_v2.csv"
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)  # create the output folder if it does not exist

print("Data file exists?", DATA_PATH.exists())

# %% [2]
df = pd.read_csv(DATA_PATH)   # ~300 MB, may take a few seconds
df.head()

# %% [3]
n_rows, n_cols = df.shape
print(f"Number of rows   : {n_rows:,}")
print(f"Number of columns: {n_cols}")
print(f"Total duration   : {n_rows / FS / 3600:.1f} h  (rows / 2 Hz / 3600 s)")
print()
print(df.dtypes)

# %% [4]
missing = df.isna().sum()
print(missing)
print("\nTotal missing values:", missing.sum())

# %% [5]
profiles = df.groupby("profile_id").size().rename("n_samples").to_frame()
profiles["duration_h"] = profiles["n_samples"] / FS / 3600

print(f"Number of profiles: {len(profiles)}")
print(f"Shortest: {profiles['duration_h'].min():.2f} h  (profile {profiles['duration_h'].idxmin()})")
print(f"Longest : {profiles['duration_h'].max():.2f} h  (profile {profiles['duration_h'].idxmax()})")
print(f"Mean    : {profiles['duration_h'].mean():.2f} h")
profiles.head(10)

# %% [6]
fig, ax = plt.subplots(figsize=(13, 4))
ax.bar(profiles.index.astype(str), profiles["duration_h"], color="steelblue")
ax.set_xlabel("profile_id")
ax.set_ylabel("Duration (h)")
ax.set_title("Duration of each measurement session (profile)")
ax.tick_params(axis="x", rotation=90, labelsize=7)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "step1_profile_durations.png", dpi=150)
plt.show()

# %% [7]
df.drop(columns="profile_id").describe().T.round(2)

# %% [8]
fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(df["pm"], bins=80, color="seagreen", edgecolor="white", linewidth=0.3)
ax.set_xlabel("Permanent-magnet temperature pm (°C)")
ax.set_ylabel("Number of samples")
ax.set_title("Distribution of pm")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "step1_pm_histogram.png", dpi=150)
plt.show()

print(f"Share of samples with pm > 100 °C: {(df['pm'] > 100).mean():.2%}")

# %% [9]
correlation = df.drop(columns="profile_id").corr()["pm"].drop("pm").sort_values()

fig, ax = plt.subplots(figsize=(8, 5))
colors = ["indianred" if v < 0 else "steelblue" for v in correlation]
ax.barh(correlation.index, correlation.values, color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Pearson correlation with pm (r)")
ax.set_title("Instantaneous correlation of each signal with PM temperature")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS_DIR / "step1_correlation.png", dpi=150)
plt.show()

correlation.round(2)

# %% [10]
pid = profiles.index[0]                                # smallest profile number
seg = df[df["profile_id"] == pid].reset_index(drop=True)
t_min = np.arange(len(seg)) / FS / 60                  # time (minutes)

fig, ax = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
fig.suptitle(f"Profile {pid} — {t_min[-1]:.0f}-minute experiment", fontsize=13, fontweight="bold")

ax[0].plot(t_min, seg["motor_speed"], color="blue", linewidth=1)
ax[0].set_ylabel("Speed (rpm)")
ax[1].plot(t_min, seg["i_q"], color="red", linewidth=1)
ax[1].set_ylabel("i_q (A)")
ax[2].plot(t_min, seg["pm"], color="green", linewidth=1.5)
ax[2].set_ylabel("pm (°C)")
ax[2].set_xlabel("Time (min)")
for a in ax:
    a.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(RESULTS_DIR / "step1_profile_timeseries.png", dpi=150)
plt.show()

# %% [11]
VAL_IDS  = [58]
TEST_IDS = [65, 72]

split = np.where(df["profile_id"].isin(TEST_IDS), "test",
         np.where(df["profile_id"].isin(VAL_IDS), "validation", "train"))
summary = pd.Series(split).value_counts().to_frame("n_samples")
summary["share"] = (summary["n_samples"] / len(df)).map("{:.1%}".format)
summary["duration_h"] = (summary["n_samples"] / FS / 3600).round(1)
summary
