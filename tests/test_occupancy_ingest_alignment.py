"""Regression guard for the occupancy ingest binning fix (sensors must not lead predictions).

The export grid is NON-uniform: regular 300 s "stay" rows PLUS door rows inserted at exact event
times. The legacy ingest binned raw sensor events with the uniform formula ((unix-start)//300) used
as a ROW index, so every inserted door row pushed all later sensor values one row earlier (a lead
growing 0->47 rows in the shipped artifacts). This test drives the REAL ingest function over a
synthetic non-uniform grid and pins the as-of behavior: every event lands exactly on its grid row.

Synthetic fixture only — torch-free, no real artifacts required (the committed-artifact alignment
check lives in scripts/verify_occupancy_alignment.py until the artifacts are regenerated).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _ingest():
    space_live = str(Path(__file__).resolve().parents[1] / "space_live")
    if space_live not in sys.path:
        sys.path.insert(0, space_live)
    import occupancy_real_ingest as ing

    return ing


def _non_uniform_grid(start: int, stay_rows: int, door_times: np.ndarray) -> np.ndarray:
    stay = start + np.arange(stay_rows) * 300
    return np.sort(np.concatenate([stay, door_times])).astype("int64")


def test_sensor_events_land_exactly_on_their_grid_rows() -> None:
    ing = _ingest()
    start = 1_000_000
    door_times = np.array([start + 5 * 300 + 120, start + 17 * 300 + 250, start + 29 * 300 + 40,
                           start + 41 * 300 + 200, start + 53 * 300 + 90])
    unix = _non_uniform_grid(start, 60, door_times)
    door_rows = np.searchsorted(unix, door_times)
    merged = pd.DataFrame({
        "unix": door_times,
        "value": [1.0] * len(door_times),
        "cap": ["contact"] * len(door_times),
        "device_longid": ["d1"] * len(door_times),
    })

    out = ing._sensor_frame_per_device(merged, unix, {"contact": {"d1": "contact_1"}})

    landed = np.flatnonzero(out["contact_1"].to_numpy() > 0)
    assert landed.tolist() == door_rows.tolist(), (
        f"events must land AS-OF their true rows; got {landed.tolist()} vs door rows "
        f"{door_rows.tolist()} — a drift here is the uniform-bin lead bug coming back"
    )
    # the legacy uniform formula on this same fixture drifts 1 row per inserted door row
    legacy = np.clip((door_times - start) // 300, 0, len(unix) - 1).astype(int)
    assert np.abs(legacy - door_rows).max() >= len(door_times) - 1


def test_ground_truth_door_events_use_the_actual_grid(tmp_path: Path) -> None:
    ing = _ingest()
    start = 1_000_000
    door_times = np.array([start + 7 * 300 + 60, start + 23 * 300 + 130])
    unix = _non_uniform_grid(start, 40, door_times)
    door_rows = np.searchsorted(unix, door_times)
    ts = pd.to_datetime(door_times, unit="s").strftime("%Y-%m-%d %H:%M:%S")
    pd.DataFrame({"timestamp": ts, "label": ["ENTER", "LEAVE"]}).to_csv(
        tmp_path / "house_0000_door_event.csv", index=False)
    occ_ts = pd.to_datetime([start, int(unix[-1])], unit="s").strftime("%Y-%m-%d %H:%M:%S")
    pd.DataFrame({"timestamp": occ_ts, "occupancy": ["yes", "no"]}).to_csv(
        tmp_path / "house_0000_occupancy.csv", index=False)

    _y_state, door, y_event = ing._ground_truth(tmp_path, unix)

    assert np.flatnonzero(door > 0).tolist() == door_rows.tolist()
    assert y_event[door_rows[0]] == 2 and y_event[door_rows[1]] == 1
