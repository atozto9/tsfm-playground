"""Occupancy usecase — canonical data-artifact layer (torch-free).

The ONE DataFrame schema both occupancy paths (replay / live) return and the API + frontend use:
the *SampleFrame* — one row per decision step, ordered by time. Keep this module torch-free (pure
pandas/numpy) so the committed replay demo and the tests run with base dependencies only.

See docs/occupancy.md for the architecture + extension guide.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# --- occupancy / event label conventions ---
STATE_NAMES = ["unoccupied", "occupied"]      # y_state 0 / 1
EVENT_NAMES = ["stay", "leave", "enter"]      # y_event 0 / 1 / 2

# --- Schema v2: shared timeline + per-(mode,combo) quantized deltas (keeps the powerset small) ---
# Mode/combo-INVARIANT columns are stored ONCE per house (timeline.parquet); only the probability
# columns vary per (mode,combo), stored as uint8 deltas; pred_*/correct_* are DERIVED on load. v1
# (one full predictions_*.parquet per combo) still loads via the ReplayBackend fallback.
SCHEMA_VERSION = 2
SHARED_TIMELINE_COLUMNS = [
    "timestamp", "timestamp_unix", "house_id",
    "y_state", "y_event", "y_event_name", "door_event_exists", "sample_kind",
]
DELTA_PROB_COLUMNS = ["p_occupy", "p_stay", "p_leave", "p_enter"]
_QUANT_SCALE = 255.0

# --- the SampleFrame schema: column -> short meaning. Order is canonical. ---
# REQUIRED columns must be present to render. OPTIONAL columns enrich the detail panel.
SAMPLE_FRAME_REQUIRED: dict[str, str] = {
    "p_occupy": "model occupancy probability 0..1 (the headline curve)",
    "y_state": "ground-truth occupancy 0/1",
    "y_event": "ground-truth event 0=stay/1=leave/2=enter",
    "pred_state": "p_occupy >= 0.5",
    "door_event_exists": "1.0 at a door (contact-open) decision step else 0.0 (vertical marker)",
}
SAMPLE_FRAME_OPTIONAL: dict[str, str] = {
    "timestamp": "YYYY-MM-DD HH:MM:SS (x-axis; absent if source timestamps were unaligned)",
    "timestamp_unix": "int epoch seconds — the stable key for click/drag x-resolution",
    "house_id": "anonymous house id, e.g. house_0000",
    "sample_kind": "'door' if door_event_exists>0.5 else 'stay'",
    "p_stay": "event probability stay",
    "p_leave": "event probability leave",
    "p_enter": "event probability enter",
    "y_event_name": "stay/leave/enter",
    "pred_event": "argmax(p_stay, p_leave, p_enter)",
    "pred_event_name": "predicted event name",
    "correct_occupancy": "pred_state == y_state",
    "correct_event": "pred_event == y_event",
    # diagnostics: the occupancy prior actually fed to the model under the decode mode (proof
    # the honest modes do not read ground truth).
    "previous_p_occupy_input": "occupancy prior actually fed in",
    "alpha_prev_input_unocc": "prior[unoccupied] fed in",
    "alpha_prev_input_occ": "prior[occupied] fed in",
}


def validate_sample_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Raise if `df` is not a usable SampleFrame; return it (normalized) otherwise."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"SampleFrame must be a DataFrame, got {type(df).__name__}")
    missing = [c for c in SAMPLE_FRAME_REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"SampleFrame missing required columns {missing}; has {list(df.columns)}")
    if len(df) == 0:
        raise ValueError("SampleFrame is empty")
    p = df["p_occupy"].to_numpy(dtype="float64")
    if not np.isfinite(p).all() or p.min() < -1e-6 or p.max() > 1 + 1e-6:
        raise ValueError("p_occupy must be finite in [0, 1]")
    if not set(np.unique(df["y_state"].to_numpy())).issubset({0, 1}):
        raise ValueError("y_state must be 0/1")
    # pred_state is derivable; (re)compute to guarantee consistency with p_occupy >= 0.5.
    df = df.copy()
    df["pred_state"] = (df["p_occupy"] >= 0.5).astype(int)
    if "timestamp_unix" not in df.columns:
        # synthesize a monotonic surrogate so drag/click x-resolution still works (decision index).
        df["timestamp_unix"] = np.arange(len(df), dtype="int64")
    return df


def filter_x_range(df: pd.DataFrame, x_range: tuple[int, int] | None) -> pd.DataFrame:
    """Display-filter a SampleFrame to a selected [t0, t1] (inclusive) on timestamp_unix."""
    if x_range is None:
        return df
    t0, t1 = (min(x_range), max(x_range))
    if "timestamp_unix" not in df.columns:
        return df
    m = (df["timestamp_unix"] >= t0) & (df["timestamp_unix"] <= t1)
    return df.loc[m].reset_index(drop=True)


def load_sample_frame(path: str | Path) -> pd.DataFrame:
    """Load a predictions_*.parquet / .csv as a validated SampleFrame (replay artifacts)."""
    path = str(path)
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    return validate_sample_frame(df)


def save_sample_frame(df: pd.DataFrame, path: str | Path) -> None:
    path = str(path)
    df = validate_sample_frame(df)
    df.to_parquet(path, index=False) if path.endswith(".parquet") else df.to_csv(path, index=False)


def _quantize_probs(values) -> np.ndarray:
    """Quantize a 0..1 probability array to uint8 (0..255). Lossy-by-design for the committed
    example; the live path keeps full-precision frames."""
    arr = np.clip(np.asarray(values, dtype="float64"), 0.0, 1.0)
    return np.rint(arr * _QUANT_SCALE).astype("uint8")


def _dequantize_probs(values) -> np.ndarray:
    return np.asarray(values, dtype="float64") / _QUANT_SCALE


def save_shared_timeline(df: pd.DataFrame, path: str | Path) -> None:
    """Write the mode/combo-invariant timeline columns ONCE per house (schema v2)."""
    cols = [c for c in SHARED_TIMELINE_COLUMNS if c in df.columns]
    df[cols].to_parquet(str(path), index=False)


def load_shared_timeline(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(str(path))


# Non-quantized delta dtypes (anything not in here / not 'uint8' falls back to float64).
_DELTA_FLOAT_DTYPES = {"float16": "float16", "float32": "float32", "float64": "float64"}


def save_delta_frame(df: pd.DataFrame, path: str | Path, cols: list[str] | None = None,
                     dtype: str = "uint8") -> None:
    """Write only the per-(mode,combo) probability columns (schema v2). dtype: 'uint8' (256 levels,
    ~0.004 resolution, smallest), 'float16' (clean curve, 2 bytes), 'float32' (the model's native
    precision, lossless) or 'float64'. load_delta_frame is dtype-aware."""
    cols = cols or [c for c in DELTA_PROB_COLUMNS if c in df.columns]
    if dtype == "uint8":
        out = pd.DataFrame({c: _quantize_probs(df[c]) for c in cols})
    else:
        np_dtype = _DELTA_FLOAT_DTYPES.get(dtype, "float64")
        out = pd.DataFrame({c: np.asarray(df[c], dtype=np_dtype) for c in cols})
    out.to_parquet(str(path), index=False)


def load_delta_frame(path: str | Path) -> pd.DataFrame:
    """Read a delta parquet to float probability columns (schema v2); dtype-aware: uint8 columns are
    dequantized (/255), float columns are returned as-is."""
    raw = pd.read_parquet(str(path))
    out: dict[str, np.ndarray] = {}
    for c in raw.columns:
        col = raw[c]
        if str(col.dtype) == "uint8":
            out[c] = _dequantize_probs(col)
        else:
            out[c] = np.asarray(col, dtype="float64")
    return pd.DataFrame(out)


def reconstruct_sample_frame(timeline: pd.DataFrame, delta: pd.DataFrame) -> pd.DataFrame:
    """Recombine a shared timeline + a quantized delta into the canonical SampleFrame (schema v2).

    pred_state / pred_event / *_name / correct_* are DERIVED here (not stored on disk); the frame
    then goes through validate_sample_frame so the rest of the pipeline is identical to schema v1.
    """
    if len(timeline) != len(delta):
        raise ValueError(f"timeline rows ({len(timeline)}) != delta rows ({len(delta)})")
    df = timeline.reset_index(drop=True).copy()
    for col in delta.columns:
        df[col] = np.asarray(delta[col])
    df["pred_state"] = (df["p_occupy"] >= 0.5).astype(int)
    if {"p_stay", "p_leave", "p_enter"}.issubset(df.columns):
        pred_event = df[["p_stay", "p_leave", "p_enter"]].to_numpy().argmax(axis=1).astype(int)
        df["pred_event"] = pred_event
        df["pred_event_name"] = [EVENT_NAMES[e] for e in pred_event]
        if "y_event" in df.columns:
            df["correct_event"] = (df["pred_event"] == df["y_event"]).astype(int)
    if "y_state" in df.columns:
        df["correct_occupancy"] = (df["pred_state"] == df["y_state"]).astype(int)
    return validate_sample_frame(df)


def save_sensor_frame(df: pd.DataFrame, path: str | Path) -> None:
    """Write the shared per-house sensor signals (timestamp_unix + one column per capability)."""
    df.to_parquet(str(path), index=False)


def load_sensor_frame(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(str(path))


def sensor_to_columns(df: pd.DataFrame) -> dict[str, list]:
    """Serialize a sensor frame to a JSON-safe {column: [values]} dict (NaN/inf -> None)."""
    return {col: [_json_scalar(v) for v in df[col].tolist()] for col in df.columns}


def _json_scalar(v: object) -> object:
    """One cell -> JSON-safe scalar: NaN/inf/NA -> None, numpy -> python, Timestamp -> str."""
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, pd.Timestamp):
        return v.isoformat(sep=" ")
    return v


def frame_to_columns(df: pd.DataFrame) -> dict[str, list]:
    """Serialize a SampleFrame to a JSON-safe ``{column: [values]}`` dict for the API response.

    Float NaN/inf is invalid JSON, so every non-finite value becomes ``None``. This is the
    one helper not ported directly from the source schema; it bridges to ``raw["occupancy"]``.
    """
    df = validate_sample_frame(df)
    return {col: [_json_scalar(v) for v in df[col].tolist()] for col in df.columns}


@dataclass(frozen=True)
class SensorInfo:
    """One sensor capability (sensor_type_id); the MODEL masks per capability, not per device.
    ``devices`` lists ANONYMIZED channel labels (motion_1, motion_2, ...) for per-device UI toggles
    that fold down to the capability mask; raw device ids are never stored."""

    type_id: int
    capability: str            # e.g. 'motion'
    display_name: str          # e.g. 'Motion'
    device_count: int          # physical channels sharing this capability in the house
    devices: tuple[str, ...] = ()   # anonymized channel labels, e.g. ('motion_1', 'motion_2')


def combo_key(type_ids: frozenset[int] | set[int] | None, all_ids: set[int] | None = None) -> str:
    """Canonical filename-safe key for a sensor-type-id combination (shared by replay + precompute).
    None or the full set -> 'all'. Otherwise sorted ids joined by '-', e.g. {0,1,2} -> '0-1-2'."""
    if type_ids is None or (all_ids is not None and set(type_ids) == set(all_ids)):
        return "all"
    return "-".join(str(t) for t in sorted(type_ids))


def parse_combo_key(key: str, all_ids: set[int]) -> frozenset[int]:
    if key == "all":
        return frozenset(all_ids)
    return frozenset(int(t) for t in key.split("-") if t != "")


def write_meta(path: str | Path, *, house_id: str, decode_modes: list[str],
               sensors: list[SensorInfo], combos: list[list[int]], **extra: object) -> None:
    """Write the replay ``meta.json``. ``extra`` carries optional v2 fields
    (schema_version, quantization, steps, has_sensors, sensor_stats)."""
    meta: dict[str, object] = {
        "schema_version": extra.pop("schema_version", 1),
        "house_id": house_id,
        "decode_modes": list(decode_modes),
        "sensors": [asdict(s) for s in sensors],
        "combos": [list(c) for c in combos],
    }
    meta.update(extra)
    Path(path).write_text(json.dumps(meta, indent=2), encoding="utf-8")


# Friendly checkbox labels for the (anonymized, generic) capabilities the occupancy model consumes.
CAPABILITY_DISPLAY: dict[str, str] = {
    "motion": "Motion",
    "contact": "Contact",
    "temperature": "Temperature",
    "power": "Power",
    "energy": "Energy",
    "humidity": "Humidity",
    "switch": "Switch",
}


# === Input-Series upload support (committed, torch-free). The ATTACHABLE format is the
# ANONYMIZED twin of the gitignored ingest -- committed helpers carry NO platform strings. ===
CAPABILITY_STATE = {"motion", "contact", "switch"}  # binary on/off caps (active-fraction; no ffill)
_STATE_TEXT = {
    "active": 1.0, "inactive": 0.0, "open": 1.0, "closed": 0.0, "on": 1.0, "off": 0.0,
    "true": 1.0, "false": 0.0, "yes": 1.0, "no": 0.0, "1": 1.0, "0": 0.0,
}


def _coerce_sensor_value(v: object) -> float:
    """A numeric value, or a small state vocabulary (active/open/on/true/yes -> 1.0) -> float."""
    s = str(v).strip().lower()
    if s in _STATE_TEXT:
        return _STATE_TEXT[s]
    try:
        return float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")


def sensor_frame_from_long(long_df: pd.DataFrame, *, step_seconds: int = 300) -> pd.DataFrame:
    """Resample an ANONYMIZED long table (time/device/capability/value) -> one column per
    device (== sensors.parquet). State caps = per-cell MEAN active-fraction, empty = 0.0 (no
    ffill); analog caps = mean + ffill/bfill. The committed twin of the gitignored ingest rule
    (input already anonymized: `<cap>_<n>` labels + generic caps)."""
    df = long_df.copy()
    df["unix"] = pd.to_datetime(df["time"]).to_numpy().astype("datetime64[s]").astype("int64")
    df["val"] = df["value"].map(_coerce_sensor_value)
    start = int(df["unix"].min())
    end = int(df["unix"].max())
    n = int((end - start) // step_seconds) + 1
    grid = (start + np.arange(n) * step_seconds).astype("int64")
    df["cell"] = ((df["unix"] - start) // step_seconds).clip(0, n - 1).astype(int)
    cols: dict[str, object] = {"timestamp_unix": grid}
    for dev, sub in df.groupby("device", sort=True):
        cap = str(sub["capability"].iloc[0]) if "capability" in sub else str(dev).rsplit("_", 1)[0]
        analog = cap not in CAPABILITY_STATE
        series = pd.Series(np.nan, index=range(n), dtype="float64")
        agg = sub.groupby("cell")["val"].mean()
        series.loc[agg.index] = agg.to_numpy()
        series = series.ffill().bfill().fillna(0.0) if analog else series.fillna(0.0)
        cols[str(dev)] = series.to_numpy()
    return pd.DataFrame(cols)


def validate_sensor_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Require `timestamp_unix` + >=1 device column, all finite (like validate_sample_frame)."""
    if "timestamp_unix" not in df.columns:
        raise ValueError("sensor frame is missing the 'timestamp_unix' column")
    dev_cols = [c for c in df.columns if c != "timestamp_unix"]
    if not dev_cols:
        raise ValueError("sensor frame has no device columns")
    for c in dev_cols:
        if not np.isfinite(pd.to_numeric(df[c], errors="coerce").to_numpy()).all():
            raise ValueError(f"sensor frame column '{c}' has non-finite values")
    return df
