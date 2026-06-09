"""Forecast request preparation helpers."""

from __future__ import annotations

import math
import statistics
import time

from .schemas import ForecastRequest, TimeSeriesEcho, TimeSeriesIn, TimeSeriesStats


def stats_for(values: list[float]) -> TimeSeriesStats:
    finite_values = [value for value in values if math.isfinite(value)]
    return TimeSeriesStats(
        length=len(values),
        min=min(finite_values) if finite_values else None,
        max=max(finite_values) if finite_values else None,
        mean=statistics.fmean(finite_values) if finite_values else None,
    )


def series_id(series: TimeSeriesIn, index: int) -> str:
    return series.id or f"series_{index}"


def build_input_echo(req: ForecastRequest) -> list[TimeSeriesEcho]:
    return [
        TimeSeriesEcho(
            id=series_id(series, index),
            name=series.name,
            values=[
                value if math.isfinite(value) else None
                for value in series.values
            ],
            timestamps=list(series.timestamps) if series.timestamps is not None else None,
            stats=stats_for(list(series.values)),
        )
        for index, series in enumerate(req.series)
    ]


class Timer:
    def __init__(self) -> None:
        self.started_at = time.perf_counter()

    def elapsed(self) -> float:
        return time.perf_counter() - self.started_at
