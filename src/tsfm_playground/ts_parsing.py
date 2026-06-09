"""Parse uploaded files into one-or-more time series candidates."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import PurePosixPath
from typing import Any

import numpy as np


class FileParseError(ValueError):
    """Raised when an uploaded file cannot be interpreted as time series."""


def parse_upload(filename: str, data: bytes) -> list[dict[str, Any]]:
    """Dispatch based on file extension. Returns list of {name, values}."""
    suffix = PurePosixPath(filename).suffix.lower()
    if suffix == ".json":
        return _parse_json(data)
    if suffix in {".csv", ".tsv"}:
        delimiter = "," if suffix == ".csv" else "\t"
        return _parse_csv(data, delimiter=delimiter)
    if suffix == ".npy":
        return _parse_npy(data)
    if suffix in {".txt", ""}:
        return _parse_txt(data)
    raise FileParseError(f"Unsupported file extension: {suffix or '<none>'}")


def _is_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return False


def _values_from_sequence(seq: list[Any]) -> list[float]:
    if not all(_is_number(value) for value in seq):
        raise FileParseError("Sequence contains non-finite numeric values.")
    return [float(value) for value in seq]


def _ensure_finite_values(values: list[float]) -> list[float]:
    if any(not math.isfinite(value) for value in values):
        raise FileParseError("Series values must be finite numbers.")
    return values


def _parse_json(data: bytes) -> list[dict[str, Any]]:
    try:
        obj = json.loads(data.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise FileParseError(f"Invalid JSON: {exc}") from exc

    if isinstance(obj, list) and obj and _is_number(obj[0]):
        return [{"name": "series_0", "values": _values_from_sequence(obj)}]

    if isinstance(obj, list) and obj and isinstance(obj[0], list):
        return [
            {"name": f"series_{index}", "values": _values_from_sequence(row)}
            for index, row in enumerate(obj)
        ]

    if isinstance(obj, dict):
        for key in ("values", "ts_values", "target"):
            value = obj.get(key)
            if isinstance(value, list) and value and _is_number(value[0]):
                return [{"name": key, "values": _values_from_sequence(value)}]
            if isinstance(value, list) and value and isinstance(value[0], list):
                return [
                    {"name": f"{key}_{index}", "values": _values_from_sequence(row)}
                    for index, row in enumerate(value)
                ]

        candidates: list[dict[str, Any]] = []
        timestamps = obj.get("timestamps")
        for key, value in obj.items():
            if isinstance(value, list) and value and _is_number(value[0]):
                item: dict[str, Any] = {"name": str(key), "values": _values_from_sequence(value)}
                if isinstance(timestamps, list) and len(timestamps) == len(item["values"]):
                    item["timestamps"] = [str(ts) for ts in timestamps]
                candidates.append(item)
        if candidates:
            return candidates

    raise FileParseError("JSON payload does not contain a recognizable time series.")


def _parse_csv(data: bytes, *, delimiter: str) -> list[dict[str, Any]]:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise FileParseError(f"Could not decode CSV as UTF-8: {exc}") from exc

    rows = [
        row
        for row in csv.reader(io.StringIO(text), delimiter=delimiter)
        if any(cell.strip() for cell in row)
    ]
    if not rows:
        raise FileParseError("Empty CSV file.")

    first = rows[0]
    has_header = not all(_is_floatable(cell) for cell in first)
    if has_header:
        headers = [cell.strip() or f"col_{index}" for index, cell in enumerate(first)]
        body = rows[1:]
    else:
        headers = [f"col_{index}" for index in range(len(first))]
        body = rows

    if not body:
        raise FileParseError("CSV file has no data rows.")

    columns: list[list[float]] = [[] for _ in headers]
    column_is_numeric = [True for _ in headers]
    for row in body:
        for index in range(len(headers)):
            cell = row[index].strip() if index < len(row) else ""
            if not cell or not _is_floatable(cell):
                column_is_numeric[index] = False
                continue
            columns[index].append(float(cell))

    out = []
    for index, name in enumerate(headers):
        if column_is_numeric[index] and columns[index]:
            out.append({"name": name, "values": columns[index]})
    if not out:
        raise FileParseError("CSV file has no numeric columns.")
    return out


def _is_floatable(cell: str) -> bool:
    cell = cell.strip()
    if not cell:
        return False
    try:
        value = float(cell)
    except ValueError:
        return False
    return math.isfinite(value)


def _parse_npy(data: bytes) -> list[dict[str, Any]]:
    try:
        arr = np.load(io.BytesIO(data), allow_pickle=False)
    except ValueError as exc:
        raise FileParseError(f"Invalid .npy file: {exc}") from exc

    arr = np.asarray(arr)
    if arr.ndim == 1:
        values = _ensure_finite_values([float(value) for value in arr.tolist()])
        return [{"name": "series_0", "values": values}]
    if arr.ndim == 2:
        rows, cols = arr.shape
        if rows > cols * 4 and cols > 1:
            arr = arr.T
            rows, _cols = arr.shape
        return [
            {
                "name": f"series_{index}",
                "values": _ensure_finite_values(
                    [float(value) for value in arr[index].tolist()]
                ),
            }
            for index in range(rows)
        ]
    raise FileParseError(f"Unsupported .npy rank: {arr.ndim}")


def _parse_txt(data: bytes) -> list[dict[str, Any]]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise FileParseError(f"Could not decode TXT as UTF-8: {exc}") from exc

    tokens = text.replace(",", " ").split()
    if not tokens:
        raise FileParseError("Empty TXT file.")
    try:
        values = [float(token) for token in tokens]
    except ValueError as exc:
        raise FileParseError(f"Non-numeric token in TXT: {exc}") from exc
    return [{"name": "series_0", "values": _ensure_finite_values(values)}]


# === Occupancy Input-Series upload (ANONYMIZED long/wide sensor format -> a sensor frame) ===
import re as _re  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

_OCC_DEVICE_RE = _re.compile(r"^[a-z]+_[0-9]+$")
_OCC_UUID_RE = _re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)


def parse_occupancy_upload(filename: str, data: bytes) -> dict:
    """Parse an ANONYMIZED occupancy sensor file -> {format, sensor_frame}. Accepts long
    (time,device,capability,value) or wide (timestamp_unix + one <cap>_<n> column per device).
    Rejects un-anonymized input (vendor tokens / UUIDs / unknown capabilities / bad device labels)
    loudly via FileParseError so platform strings never enter the committed pipeline."""
    import pandas as pd

    from .occupancy_artifacts import (
        CAPABILITY_DISPLAY,
        sensor_frame_from_long,
        validate_sensor_frame,
    )

    suffix = _Path(filename or "").suffix.lower()
    if suffix not in {".csv", ".tsv", ".json"}:
        raise FileParseError(f"Unsupported occupancy file extension: {suffix or '<none>'}")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise FileParseError(f"Could not decode occupancy file as UTF-8: {exc}") from exc
    if _OCC_UUID_RE.search(text):   # a UUID is a hard anonymization-failure signal
        raise FileParseError(
            "File contains a UUID; convert it to the anonymized <capability>_<n> format first."
        )
    delim = "\t" if suffix == ".tsv" else ","
    try:
        df = pd.read_csv(io.StringIO(text), sep=delim)
    except Exception as exc:  # noqa: BLE001 (surface any pandas parse failure as a 422)
        raise FileParseError(f"Could not parse occupancy CSV: {exc}") from exc
    caps = set(CAPABILITY_DISPLAY)
    cols = set(map(str, df.columns))

    if {"time", "device", "capability", "value"} <= cols:  # LONG format
        bad_caps = set(df["capability"].astype(str).unique()) - caps
        if bad_caps:
            raise FileParseError(
                f"Unknown capabilities {sorted(bad_caps)}; allowed: {sorted(caps)}."
            )
        for dev in df["device"].astype(str).unique():
            if not _OCC_DEVICE_RE.match(dev) or dev.rsplit("_", 1)[0] not in caps:
                raise FileParseError(
                    f"Bad device label '{dev}'; expected <capability>_<n> with a known capability."
                )
        return {"format": "long", "sensor_frame": validate_sensor_frame(sensor_frame_from_long(df))}

    if "timestamp_unix" in cols:  # WIDE format (already a sensor frame)
        dev_cols = [c for c in df.columns if str(c) != "timestamp_unix"]
        if not dev_cols:
            raise FileParseError("Wide occupancy file has no <cap>_<n> device columns.")
        for dev in dev_cols:
            if not _OCC_DEVICE_RE.match(str(dev)) or str(dev).rsplit("_", 1)[0] not in caps:
                raise FileParseError(f"Bad device column '{dev}'; expected <capability>_<n>.")
        frame = df[["timestamp_unix", *map(str, dev_cols)]].copy()
        return {"format": "wide", "sensor_frame": validate_sensor_frame(frame)}

    raise FileParseError(
        "Unrecognized occupancy format: need long (time,device,capability,value) or "
        "wide (timestamp_unix + <cap>_<n> columns)."
    )
