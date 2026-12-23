"""
Phase-wise power averages from logger.py recordings.

For each recording: keep phase-2 rows (sync pin HIGH) or the whole file if no sync pin was used, drop a
warm-up period, then average current, bus voltage and power (V x I and the INA219 power register).
Recordings are grouped by build (label "B3_r2" -> build "B3"): mean, std (ddof = 1) and sem over
repeats, power difference to a baseline build, and E = P x t_inference if inference times are given.

Usage:
  python Python/hw/analyze_power.py [files ...] [--warmup 30] [--baseline A] [--t-us B1=3.2 B3=18.5]
"""
import argparse
import pathlib
import re

import numpy as np
import pandas as pd

DATA_DIR = pathlib.Path(__file__).resolve().parent / "data"


def build_of(label):
    """'B3_r2' -> 'B3'; a label without '_r<k>' is its own build."""
    m = re.match(r"(.+?)_r\d+$", label)
    return m.group(1) if m else label


def one_recording(path, warmup_s):
    df = pd.read_csv(path)
    label = re.sub(r"_\d{8}_\d{6}$", "", path.stem)         # drop the date stamp added by logger.py
    if (df["phase"] > 0).any():
        df = df[df["phase"] > 0]                              # phase 2 only (sync pin HIGH)
        source = "phase 2"
    else:
        source = "whole recording (no sync pin)"
    t = (df["t_ms"] - df["t_ms"].iloc[0]) / 1000.0           # seconds since the start of the used part
    kept = df[t >= warmup_s]
    if len(kept) < 10:
        raise ValueError(f"{path.name}: only {len(kept)} rows after the {warmup_s:.0f} s warm-up")
    p_calc_mw = kept["bus_mV"] * kept["current_uA"] / 1e6     # mV x uA = nW -> /1e6 = mW
    return {"label": label, "build": build_of(label), "file": path.name, "used": source,
            "rows": len(kept), "seconds": float(t.iloc[-1] - warmup_s),
            "I_mA": kept["current_uA"].mean() / 1000, "I_std_mA": kept["current_uA"].std() / 1000,
            "V_bus_V": kept["bus_mV"].mean() / 1000, "P_mW": p_calc_mw.mean(),
            "P_reg_mW": kept["power_uW"].mean() / 1000}


def main():
    ap = argparse.ArgumentParser(description="Phase-wise power averages from logger.py recordings.")
    ap.add_argument("files", nargs="*", help="CSV files (default: every CSV in Python/hw/data except summary.csv)")
    ap.add_argument("--warmup", type=float, default=30.0, help="seconds of warm-up to drop (default 30)")
    ap.add_argument("--t-us", nargs="*", default=[], help="inference time per build, e.g. B1=3.2 B3=18.5 (µs)")
    ap.add_argument("--baseline", default="A", help="build used for dP_vs_baseline (default A; use AE for EWMA runs)")
    ap.add_argument("--out", default=str(DATA_DIR / "summary.csv"))
    args = ap.parse_args()

    files = [pathlib.Path(f) for f in args.files] or sorted(p for p in DATA_DIR.glob("*.csv") if p.name != "summary.csv")
    if not files:
        raise SystemExit(f"no recordings found in {DATA_DIR}")
    rec = pd.DataFrame([one_recording(f, args.warmup) for f in files])
    pd.set_option("display.width", 160)
    print("per recording:")
    print(rec[["label", "used", "rows", "seconds", "I_mA", "I_std_mA", "V_bus_V", "P_mW", "P_reg_mW"]].round(4).to_string(index=False))

    g = rec.groupby("build")
    summary = pd.DataFrame({"repeats": g.size(),
                            "I_mA_mean": g["I_mA"].mean(), "I_mA_std": g["I_mA"].std(ddof=1),
                            "V_bus_V_mean": g["V_bus_V"].mean(),
                            "P_mW_mean": g["P_mW"].mean(), "P_mW_std": g["P_mW"].std(ddof=1)})
    summary["P_mW_sem"] = summary["P_mW_std"] / np.sqrt(summary["repeats"])
    if args.baseline in summary.index:                        # power difference to the baseline build
        summary[f"dP_vs_{args.baseline}_mW"] = summary["P_mW_mean"] - summary.loc[args.baseline, "P_mW_mean"]
    t_us = dict(item.split("=") for item in args.t_us)
    if t_us:
        summary["t_inference_us"] = [float(t_us[b]) if b in t_us else np.nan for b in summary.index]
        summary["E_inference_uJ"] = summary["P_mW_mean"] * summary["t_inference_us"] / 1000   # mW x µs = nJ -> /1000 = µJ
    print("\nper build (mean over repeats, std with ddof = 1, sem = std / sqrt(n)):")
    print(summary.round(4).to_string())
    summary.to_csv(args.out)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
