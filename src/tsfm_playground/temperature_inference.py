"""Sliding-context temperature anomaly inference."""

from __future__ import annotations

import math
from typing import Any

from .schemas import (
    TemperatureAnomalyInferenceRequest,
    TemperatureAnomalyInferenceResponse,
    TimeSeriesIn,
)

_MIN_BAND_WIDTH_C = 0.2


def run_temperature_anomaly_inference(
    req: TemperatureAnomalyInferenceRequest,
) -> TemperatureAnomalyInferenceResponse:
    """Compare each target point against a fixed-size sliding context band."""

    series = _target_series(req)
    values = list(series.values)
    timestamps = (
        list(series.timestamps)
        if series.timestamps and len(series.timestamps) == len(values)
        else []
    )
    if req.target_end_index > len(values):
        raise ValueError("temperature anomaly target range is outside the source series.")
    low_q = req.quantiles[0]
    high_q = req.quantiles[-1]
    low_key = _quantile_key(low_q)
    high_key = _quantile_key(high_q)
    min_breach_c = max(0.0, float(req.min_breach_c))

    comparisons: list[dict[str, Any]] = []
    context_windows: list[dict[str, int]] = []
    max_breach_score = 0.0
    for target_index in range(req.target_start_index, req.target_end_index):
        context_start = target_index - req.context_length
        context_end = target_index
        if context_start < 0:
            raise ValueError(
                "temperature anomaly inference requires a complete fixed context window."
            )
        context_values = values[context_start:context_end]
        if len(context_values) != req.context_length:
            raise ValueError("temperature anomaly context window could not be built.")

        low = _quantile(context_values, low_q)
        high = _quantile(context_values, high_q)
        median = _quantile(context_values, 0.5)
        if high - low < _MIN_BAND_WIDTH_C:
            low = median - (_MIN_BAND_WIDTH_C / 2)
            high = median + (_MIN_BAND_WIDTH_C / 2)
        actual = values[target_index]
        direction = "drop" if actual < low else "rise" if actual > high else "normal"
        breach = 0.0
        if direction == "drop":
            breach = low - actual
        elif direction == "rise":
            breach = actual - high
        if breach < min_breach_c:
            direction = "normal"
            breach = 0.0
        band_width = max(high - low, 1e-6)
        breach_score = breach / band_width
        max_breach_score = max(max_breach_score, breach_score)

        timestamp = timestamps[target_index] if target_index < len(timestamps) else ""
        comparisons.append(
            {
                "index": target_index,
                "timestamp": timestamp,
                "actual": round(actual, 6),
                "context_median": round(median, 6),
                "low": round(low, 6),
                "high": round(high, 6),
                "direction": direction,
                "breach_score": round(breach_score, 6),
                "context_start_index": context_start,
                "context_end_index": context_end,
            }
        )
        context_windows.append(
            {
                "target_index": target_index,
                "context_start_index": context_start,
                "context_end_index": context_end,
            }
        )

    anomaly_points = [item for item in comparisons if item["direction"] != "normal"]
    coverage = {
        "matched_points": len(comparisons),
        "actual_points": req.target_end_index - req.target_start_index,
        "reference_points": len(comparisons),
        "context_length": req.context_length,
        "length_mismatch": False,
    }
    return TemperatureAnomalyInferenceResponse(
        method="sliding_context_quantile_band",
        series_id=series.id or "series_0",
        series_name=series.name,
        target_start_index=req.target_start_index,
        target_end_index=req.target_end_index,
        context_length=req.context_length,
        band={"low_key": low_key, "high_key": high_key},
        coverage=coverage,
        comparisons=comparisons,
        context_windows=context_windows,
        anomaly_segment_count=_segment_count(comparisons),
        anomaly_point_count=len(anomaly_points),
        max_breach_score=max_breach_score,
        raw={
            "mode": "sliding_context_quantile_band",
            "target_start_index": req.target_start_index,
            "target_end_index": req.target_end_index,
            "context_length": req.context_length,
            "min_band_width_c": _MIN_BAND_WIDTH_C,
            "min_breach_c": min_breach_c,
        },
    )


def _target_series(req: TemperatureAnomalyInferenceRequest) -> TimeSeriesIn:
    if req.target_series_id:
        for series in req.series:
            if str(series.id or "") == req.target_series_id:
                return series
        raise ValueError(
            f"temperature anomaly target_series_id {req.target_series_id!r} "
            "does not match any source series."
        )
    if req.target_series_name:
        for series in req.series:
            if series.name == req.target_series_name:
                return series
        raise ValueError(
            f"temperature anomaly target_series_name {req.target_series_name!r} "
            "does not match any source series."
        )
    return req.series[0]


def _quantile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("quantile requires values.")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    lower_value = ordered[lower]
    upper_value = ordered[upper]
    return lower_value + ((upper_value - lower_value) * (position - lower))


def _quantile_key(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _segment_count(comparisons: list[dict[str, Any]]) -> int:
    count = 0
    previous_index: int | None = None
    for comparison in comparisons:
        if comparison.get("direction") == "normal":
            continue
        index = int(comparison["index"])
        if previous_index is None or index != previous_index + 1:
            count += 1
        previous_index = index
    return count
