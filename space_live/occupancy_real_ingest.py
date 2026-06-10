"""LOCAL-ONLY real-data ingest for the occupancy demo (gitignored under docs/reference/data/).

NEVER committed: holds the real platform schema (capability ids, device_longid, vendor namespaces) +
the real-model export reader, used to turn the local CSVs into the SAME anonymized schema-v2 the committed
synthetic generator emits. The committed generator imports it via --real-module so no platform-schema string
lives in committed code.

Output is fully anonymized: house_0000, 7 generic capabilities, synthetic PER-DEVICE channel labels
(<capability>_<n>), safe numeric values. Raw device_longid/device_id/device_name + vendor (dotted)
capabilities are read here and DROPPED. predictions come from the real-model export CSVs (door_reset/rolling/
uniform); the committed side calls the model only "the occupancy checkpoint".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tsfm_playground.occupancy_artifacts import EVENT_NAMES, SensorInfo

STEP_SECONDS = 300
_CAP_MAP = {
    "motionSensor": "motion", "contactSensor": "contact", "temperatureMeasurement": "temperature",
    "powerMeter": "power", "energyMeter": "energy", "relativeHumidityMeasurement": "humidity",
    "switch": "switch",
}
_STATE_VALUE = {"active": 1.0, "inactive": 0.0, "open": 1.0, "closed": 0.0, "on": 1.0, "off": 0.0,
                "true": 1.0, "false": 0.0}
_STATE_CAPS = {"motion", "contact", "switch"}
_PROB_COLS = ["p_occupy", "p_stay", "p_leave", "p_enter"]


def _csv_unix(series: pd.Series) -> np.ndarray:
    """Naive timestamp -> epoch SECONDS (UTC), unit-agnostic (pandas may use datetime64[us])."""
    return pd.to_datetime(series).to_numpy().astype("datetime64[s]").astype("int64")


def _coerce_value(v) -> float:
    s = str(v).strip().lower()
    if s in _STATE_VALUE:
        return _STATE_VALUE[s]
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _read_merged(csv_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(Path(csv_dir) / "house_0000_merged.csv")
    df["cap"] = df["capability_id"].map(_CAP_MAP)   # drops battery/color*/vendor (dotted) caps
    df = df[df["cap"].notna()].copy()
    df["unix"] = _csv_unix(df["time"])
    return df


def _device_label_map(merged: pd.DataFrame, caps: list[str]) -> dict[str, dict[str, str]]:
    """Per cap: {real device_longid -> anonymized label <cap>_<n>} (sorted longids; LOCAL only, never emitted)."""
    out: dict[str, dict[str, str]] = {}
    for cap in caps:
        ids = sorted(merged[merged["cap"] == cap]["device_longid"].dropna().astype(str).unique().tolist())
        out[cap] = {lid: f"{cap}_{i + 1}" for i, lid in enumerate(ids)}
    return out


def _sensor_frame_per_device(merged: pd.DataFrame, unix: np.ndarray,
                             label_map: dict[str, dict[str, str]]) -> pd.DataFrame:
    """PER-DEVICE resampling onto the grid: per-cell MEAN (active-fraction for state caps, mean for analog).
    State caps -> empty cell = 0.0 (NO ffill, so idle reads inactive); analog -> ffill/bfill across gaps."""
    n = len(unix)
    start = int(unix[0])
    df = merged[(merged["unix"] >= start) & (merged["unix"] <= int(unix[-1]) + STEP_SECONDS)].copy()
    df["val"] = df["value"].map(_coerce_value)
    # As-of assignment against the ACTUAL export grid (1800 stay rows @300s PLUS door rows inserted at
    # exact event times): each event -> the latest grid row at-or-before its true timestamp. The previous
    # uniform formula ((unix-start)//STEP) used a 300s BIN as a ROW index, so every inserted door row pushed
    # all later sensor values one row EARLIER (lead growing 0->47 rows, median 21) and starved the tail.
    df["cell"] = np.clip(np.searchsorted(unix, df["unix"].to_numpy(), side="right") - 1, 0, n - 1).astype(int)
    cols: dict[str, np.ndarray] = {"timestamp_unix": unix.astype("int64")}
    for cap, lmap in label_map.items():
        analog = cap not in _STATE_CAPS
        for lid, label in lmap.items():
            sub = df[(df["cap"] == cap) & (df["device_longid"].astype(str) == lid)]
            series = pd.Series(np.nan, index=range(n), dtype="float64")
            if len(sub):
                series.loc[sub.groupby("cell")["val"].mean().index] = sub.groupby("cell")["val"].mean().to_numpy()
            series = series.ffill().bfill().fillna(0.0) if analog else series.fillna(0.0)
            cols[label] = series.to_numpy()
    return pd.DataFrame(cols)


def _sensors_eff(sensors, label_map):
    eff = []
    device_capability = {}
    for s in sensors:
        labels = list(label_map.get(s.capability, {}).values())
        eff.append(SensorInfo(s.type_id, s.capability, s.display_name, len(labels), tuple(labels)))
        for lab in labels:
            device_capability[lab] = s.type_id
    return eff, device_capability


# --- GT-proxy path (no real preds): kept for --from-real without --from-real-preds ---
def _ground_truth(csv_dir: Path, unix: np.ndarray):
    n = len(unix)
    start = int(unix[0])
    occ = pd.read_csv(Path(csv_dir) / "house_0000_occupancy.csv")
    occ["unix"] = _csv_unix(occ["timestamp"])
    occ["state"] = (occ["occupancy"].astype(str).str.lower() == "yes").astype(int)
    occ = occ.sort_values("unix")
    grid = pd.DataFrame({"unix": unix.astype("int64")})
    asof = pd.merge_asof(grid, occ[["unix", "state"]], on="unix", direction="backward")
    y_state = asof["state"].fillna(0).astype(int).to_numpy()
    door = np.zeros(n, dtype=float)
    y_event = np.zeros(n, dtype=int)
    de = pd.read_csv(Path(csv_dir) / "house_0000_door_event.csv")
    de["unix"] = _csv_unix(de["timestamp"])
    for u, label in zip(de["unix"].to_numpy(), de["label"].astype(str), strict=True):
        # as-of row on the actual grid (same fix as _sensor_frame_per_device); keep excluding events
        # outside the export window instead of clipping them onto the edge rows.
        if int(u) < start or int(u) > int(unix[-1]) + STEP_SECONDS:
            continue
        cell = int(np.searchsorted(unix, int(u), side="right") - 1)
        if 0 <= cell < n:
            door[cell] = 1.0
            up = label.upper()
            y_event[cell] = 2 if up.startswith("ENTER") else (1 if up.startswith("LEAVE") else 0)
    return y_state, door, y_event


def build_from_real(csv_dir, unix, sensors):
    """--from-real (GT-proxy preds) path: returns (y_state, door, y_event, sensor_df, sensors_eff) with
    PER-DEVICE faithful sensors. predictions stay GT-proxy (the generator's _delta_frame)."""
    merged = _read_merged(csv_dir)
    label_map = _device_label_map(merged, [s.capability for s in sensors])
    y_state, door, y_event = _ground_truth(csv_dir, unix)
    sensor_df = _sensor_frame_per_device(merged, unix, label_map)
    eff, _ = _sensors_eff(sensors, label_map)
    return y_state, door, y_event, sensor_df, eff


# --- REAL-MODEL path (--from-real-preds): timeline + probs from the export CSVs, on the export grid ---
def build_real_artifacts(data_dir, exports_dir, sensors):
    """Read the real-model export CSVs (door_reset/rolling/uniform) -> the timeline + per-mode real probs on
    the model's decision grid, plus PER-DEVICE sensors resampled to that grid. Fully anonymized output."""
    modes = ["door_reset", "rolling", "uniform"]
    dfs = {m: pd.read_csv(Path(exports_dir) / f"predictions_{m}.csv") for m in modes}
    base = dfs["door_reset"]
    unix = base["timestamp_unix"].to_numpy().astype("int64")
    n = len(unix)
    yev = base["y_event"].astype(int).to_numpy()
    door = base["door_event_exists"].astype(float).to_numpy()
    timeline = pd.DataFrame({
        "timestamp": base["timestamp"].astype(str).to_numpy(),
        "timestamp_unix": unix,
        "house_id": "house_0000",
        "y_state": base["y_state"].astype(int).to_numpy(),
        "y_event": yev,
        "y_event_name": (base["y_event_name"].astype(str).to_numpy()
                         if "y_event_name" in base else np.array([EVENT_NAMES[e] for e in yev])),
        "door_event_exists": door,
        "sample_kind": (base["sample_kind"].astype(str).to_numpy()
                        if "sample_kind" in base else np.where(door > 0.5, "door", "stay")),
    })
    mode_probs = {m: dfs[m][_PROB_COLS].reset_index(drop=True).astype("float64") for m in modes}
    merged = _read_merged(data_dir)
    label_map = _device_label_map(merged, [s.capability for s in sensors])
    sensor_df = _sensor_frame_per_device(merged, unix, label_map)
    eff, device_capability = _sensors_eff(sensors, label_map)
    return {
        "unix": unix, "timeline": timeline, "mode_probs": mode_probs, "modes": modes,
        "sensor_df": sensor_df, "sensors_eff": eff, "device_capability": device_capability,
        "predictions_source": "occupancy_checkpoint",
    }
