"""
Record the CSV rows sent by the F407 INA219 meter board over a serial port.

Each valid row is  t_ms,phase,bus_mV,shunt_uV,current_uA,power_uW ; the host time is prepended and the
row is written to Python/hw/data/<label>_<timestamp>.csv. Lines that are not 6 numbers (boot messages)
are shown as [skip] and not saved.

Usage:
  python Python/hw/logger.py --list
  python Python/hw/logger.py --port /dev/cu.usbserial-XXXX --label B1E_r1 [--duration 90]
"""
import argparse
import csv
import datetime as dt
import pathlib
import sys
import time

import serial
from serial.tools import list_ports

FIELDS = ["t_ms", "phase", "bus_mV", "shunt_uV", "current_uA", "power_uW"]
OUT_DIR = pathlib.Path(__file__).resolve().parent / "data"


def parse_line(text):
    """Return a list of 6 numbers if the line is a valid measurement row, else None."""
    parts = text.strip().split(",")
    if len(parts) != len(FIELDS):
        return None
    try:
        return [float(p) for p in parts]
    except ValueError:
        return None           # e.g. the header line or a boot message


def main():
    ap = argparse.ArgumentParser(description="Log INA219 CSV rows from the F407 board.")
    ap.add_argument("--port", help="serial port of the CP2102 on the F407, e.g. /dev/cu.usbserial-0001")
    ap.add_argument("--label", help="name of this recording, e.g. A_r1")
    ap.add_argument("--duration", type=float, default=90.0, help="seconds to record (default 90)")
    ap.add_argument("--baud", type=int, default=115200, help="must match the firmware UART (default 115200)")
    ap.add_argument("--list", action="store_true", help="list serial ports and exit")
    args = ap.parse_args()

    if args.list:
        for p in list_ports.comports():
            print(f"{p.device:35s} {p.description}")
        return
    if not args.port or not args.label:
        ap.error("--port and --label are required (use --list to find the port)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = OUT_DIR / f"{args.label}_{stamp}.csv"

    n_rows, n_skip = 0, 0
    with serial.Serial(args.port, args.baud, timeout=1) as ser, open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["host_time_s"] + FIELDS)
        ser.reset_input_buffer()          # drop old bytes that waited in the buffer
        t0 = time.time()
        print(f"recording '{args.label}' for {args.duration:.0f} s -> {out_path}")
        try:
            while time.time() - t0 < args.duration:
                raw = ser.readline()
                if not raw:
                    continue              # 1 s timeout without data: keep waiting
                text = raw.decode("ascii", errors="replace")
                values = parse_line(text)
                if values is None:
                    n_skip += 1
                    print(f"[skip] {text.strip()}")
                    continue
                writer.writerow([f"{time.time() - t0:.3f}"] + values)
                n_rows += 1
                if n_rows % 100 == 0:    # show a short progress line now and then
                    print(f"{time.time() - t0:6.1f} s | rows {n_rows} | last I = {values[4] / 1000:.3f} mA")
        except KeyboardInterrupt:
            print("stopped by the user")
    print(f"done: {n_rows} rows saved, {n_skip} lines skipped")
    if n_rows == 0:
        sys.exit("no valid rows: check the port and the CSV format of the firmware")


if __name__ == "__main__":
    main()
