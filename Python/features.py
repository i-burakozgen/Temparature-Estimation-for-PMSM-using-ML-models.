"""Feature engineering shared by the step notebooks.

Implements the Step 2 features (12 base signals x [raw + 4 EWMA + 4 EWMS] = 108 columns)
with a choice of EWMA initialisation, so that Step 3 can compare initialisation rules.
The default ("rest") is identical to the method in step2_features.ipynb.
"""
import numpy as np
import pandas as pd
from scipy.signal import lfilter

SPANS = [840, 1320, 3360, 6360]
RAW_SIGNALS = ["ambient", "coolant", "u_d", "u_q", "motor_speed", "i_d", "i_q"]
DERIVED_SIGNALS = ["i_s", "u_s", "S_el", "i_s_omega", "S_el_omega"]
BASE_SIGNALS = RAW_SIGNALS + DERIVED_SIGNALS
TEMP_SIGNALS = ["ambient", "coolant"]
INIT_RULES = ("rest", "first", "adjust")


def add_derived_signals(df):
    """Add the five derived signals in place and return df."""
    df["i_s"] = np.sqrt(df["i_d"] ** 2 + df["i_q"] ** 2)
    df["u_s"] = np.sqrt(df["u_d"] ** 2 + df["u_q"] ** 2)
    df["S_el"] = 1.5 * df["u_s"] * df["i_s"]
    df["i_s_omega"] = df["i_s"] * df["motor_speed"]
    df["S_el_omega"] = df["S_el"] * df["motor_speed"]
    return df


def _ewma(x, span, init):
    """EWMA of a zero-history-shifted signal x under one initialisation rule."""
    alpha = 2.0 / (span + 1.0)
    a = [1.0, -(1.0 - alpha)]
    if init == "adjust":                      # pandas adjust=True: weighted mean of the samples seen so far
        return lfilter([1.0], a, x) / lfilter([1.0], a, np.ones_like(x))
    return lfilter([alpha], a, x, zi=[0.0])[0]  # recursive form, assumed past = 0 (after the shift)


def _history(values, sig, init):
    """Value the signal is assumed to have had before the profile started."""
    if init == "rest":
        return values[0] if sig in TEMP_SIGNALS else 0.0
    return values[0]                          # "first" and "adjust": shift by the first sample


def ewm_pair(x, span, sig, init="rest"):
    """Return (EWMA, EWMS) of one profile's signal."""
    x = np.asarray(x, dtype=np.float64)
    h = _history(x, sig, init)
    xc = x - h          # for "first": the shifted signal starts at 0, so a zero past gives EWMA[0] = x[0]
    m = _ewma(xc, span, init)
    m2 = _ewma(xc ** 2, span, init)
    return m + h, np.sqrt(np.maximum(m2 - m ** 2, 0.0))


def build_features(df, init="rest", signals=BASE_SIGNALS, spans=SPANS):
    """108-column feature table, EWMA/EWMS computed separately for each profile."""
    if init not in INIT_RULES:
        raise ValueError(f"init must be one of {INIT_RULES}")
    columns = {}
    groups = df.groupby("profile_id").indices
    for sig in signals:
        values = df[sig].to_numpy(dtype=np.float64)
        columns[sig] = values
        for span in spans:
            mean_col = np.empty_like(values)
            std_col = np.empty_like(values)
            for rows in groups.values():
                mean_col[rows], std_col[rows] = ewm_pair(values[rows], span, sig, init)
            columns[f"{sig}_ewma{span}"] = mean_col
            columns[f"{sig}_ewms{span}"] = std_col
    return pd.DataFrame(columns, index=df.index)
