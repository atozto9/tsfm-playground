"""Verify sensor<->prediction x-axis alignment in built occupancy replay artifacts.

The demo's core promise is "this input produced this prediction at this instant", so the sensor
frame and the timeline (predictions/GT) frame must agree: same timestamp grid row-by-row, and every
contact rising edge must sit within --max-offset rows of a door-event row (the residual is the
<=300s as-of bin quantization). The legacy uniform-bin ingest broke this (lead growing 0->47 rows).

Usage:
    python scripts/verify_occupancy_alignment.py \
        src/tsfm_playground/occupancy_demo_artifacts/house_0000 [--max-offset 1]

Exit 0 when every check passes; exit 1 otherwise (usable as a post-build gate). pandas-only.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def _contact_columns(sensors: pd.DataFrame) -> list[str]:
    return [c for c in sensors.columns if c.rsplit("_", 1)[0] == "contact"]


def _rising_edges(values: np.ndarray) -> np.ndarray:
    """Row indices where a state cell turns active (cells are active-fraction means in [0, 1])."""
    active = values > 0.0
    first_active = (np.arange(len(active)) == 0) & active
    return np.flatnonzero(active & ~np.roll(active, 1) | first_active)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("artifacts_dir", type=Path,
                    help="house_xxxx artifacts dir (sensors+timeline parquet)")
    ap.add_argument("--max-offset", type=int, default=1,
                    help="max allowed |contact edge - nearest door row| in steps (default 1)")
    args = ap.parse_args()

    sensors = pd.read_parquet(args.artifacts_dir / "sensors.parquet")
    timeline = pd.read_parquet(args.artifacts_dir / "timeline.parquet")
    ok = True

    s_unix = sensors["timestamp_unix"].to_numpy()
    t_unix = timeline["timestamp_unix"].to_numpy()
    if len(s_unix) != len(t_unix) or not np.array_equal(s_unix, t_unix):
        print(f"[FAIL] grid mismatch: sensors {len(s_unix)} vs timeline {len(t_unix)} rows "
              "(or timestamps differ row-by-row)")
        ok = False
    else:
        t0 = pd.to_datetime(int(s_unix[0]), unit="s")
        t1 = pd.to_datetime(int(s_unix[-1]), unit="s")
        print(f"[ok] grids identical: {len(s_unix)} rows, {t0} .. {t1}")

    door_rows = np.array([], dtype=int)
    if "door_event_exists" in timeline.columns:
        door_rows = np.flatnonzero(timeline["door_event_exists"].to_numpy() > 0)
    contact_cols = _contact_columns(sensors)
    if not len(door_rows) or not contact_cols:
        print(f"[skip] door rows: {len(door_rows)}, contact columns: {contact_cols} — "
              "nothing to align")
        return 0 if ok else 1

    offsets: list[int] = []
    for col in contact_cols:
        for e in _rising_edges(sensors[col].to_numpy()):
            offsets.append(int(e - door_rows[np.argmin(np.abs(door_rows - e))]))
    if not offsets:
        print("[skip] no contact rising edges found")
        return 0 if ok else 1

    mags = np.abs(np.array(offsets))
    hist = Counter(offsets)
    print(f"contact rising edges: {len(offsets)} | door rows: {len(door_rows)}")
    print("signed offset histogram (edge - nearest door row, steps): "
          + ", ".join(f"{k:+d}x{v}" for k, v in sorted(hist.items())))
    print(f"|offset| median: {int(np.median(mags))} | max: {int(mags.max())} "
          f"| within +/-{args.max_offset}: {int((mags <= args.max_offset).sum())}/{len(offsets)}")

    # flat-tail starvation signature (every state-cap channel silent in the final 50 rows)
    state_cols = [c for c in sensors.columns
                  if c.rsplit("_", 1)[0] in ("motion", "contact", "switch")]
    if state_cols and "door_event_exists" in timeline.columns \
            and float(timeline["door_event_exists"].tail(50).sum()) > 0 \
            and float(np.abs(sensors[state_cols].tail(50).to_numpy()).sum()) == 0.0:
        print("[FAIL] flat tail: door events in the final 50 rows but every state-cap cell is 0")
        ok = False

    if int(mags.max()) > args.max_offset:
        print(f"[FAIL] alignment: max |offset| {int(mags.max())} > {args.max_offset} "
              "(legacy uniform-bin artifacts — rebuild with the fixed ingest)")
        ok = False
    else:
        print(f"[ok] alignment within +/-{args.max_offset} steps")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
