"""Pydantic DTOs for request/response payloads."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

LEGACY_TEMPERATURE_MIN_BREACH_C = 0.05
DEFAULT_TEMPERATURE_MIN_BREACH_C = 0.2


class TimeSeriesStats(BaseModel):
    length: int
    min: float | None = None
    max: float | None = None
    mean: float | None = None


class TimeSeriesIn(BaseModel):
    id: str | None = None
    name: str | None = None
    values: list[float] = Field(default_factory=list)
    timestamps: list[str] | None = None

    @field_validator("values")
    @classmethod
    def values_must_be_finite(cls, values: list[float]) -> list[float]:
        if not values:
            raise ValueError("time series values must not be empty.")
        if any(not math.isfinite(value) for value in values):
            raise ValueError("time series values must be finite numbers.")
        return values

    @model_validator(mode="after")
    def timestamps_must_match_values(self) -> TimeSeriesIn:
        if self.timestamps is not None and len(self.timestamps) != len(self.values):
            raise ValueError("timestamps length must match values length.")
        return self


class CovariateIn(BaseModel):
    name: str
    values: list[float] = Field(default_factory=list)
    series_id: str | None = None
    alignment: Literal["past", "future"] = "future"
    timestamps: list[str] | None = None

    @field_validator("values")
    @classmethod
    def values_must_be_finite(cls, values: list[float]) -> list[float]:
        if not values:
            raise ValueError("covariate values must not be empty.")
        if any(not math.isfinite(value) for value in values):
            raise ValueError("covariate values must be finite numbers.")
        return values

    @model_validator(mode="after")
    def timestamps_must_match_values(self) -> CovariateIn:
        if self.timestamps is not None and len(self.timestamps) != len(self.values):
            raise ValueError("covariate timestamps length must match values length.")
        return self


class ForecastContext(BaseModel):
    mode: Literal["full", "tail", "range"] = "full"
    start_index: int | None = Field(default=None, ge=0)
    end_index: int | None = Field(default=None, ge=0)
    original_lengths: dict[str, int] = Field(default_factory=dict)

    @field_validator("original_lengths")
    @classmethod
    def original_lengths_must_be_non_negative(cls, values: dict[str, int]) -> dict[str, int]:
        if any(value < 0 for value in values.values()):
            raise ValueError("original_lengths values must be non-negative.")
        return values

    @model_validator(mode="after")
    def range_bounds_must_be_valid(self) -> ForecastContext:
        if self.mode != "range":
            return self
        if self.start_index is None or self.end_index is None:
            raise ValueError("range context requires start_index and end_index.")
        if self.start_index >= self.end_index:
            raise ValueError("range context requires start_index < end_index.")
        return self


class ForecastRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    series: list[TimeSeriesIn] = Field(default_factory=list)
    horizon: int = Field(gt=0, le=10000)
    quantiles: list[float] = Field(default_factory=lambda: [0.1, 0.5, 0.9])
    target: str = "value"
    covariates: list[CovariateIn] = Field(default_factory=list)
    model_options: dict[str, Any] = Field(default_factory=dict)
    model_id: str | None = None
    context: ForecastContext = Field(default_factory=ForecastContext)

    @field_validator("series")
    @classmethod
    def series_must_not_be_empty(cls, series: list[TimeSeriesIn]) -> list[TimeSeriesIn]:
        if not series:
            raise ValueError("at least one time series is required.")
        return series

    @field_validator("quantiles")
    @classmethod
    def quantiles_must_be_valid(cls, values: list[float]) -> list[float]:
        if not values:
            raise ValueError("quantiles must not be empty.")
        seen: set[float] = set()
        for value in values:
            if value <= 0 or value >= 1:
                raise ValueError("quantiles must be between 0 and 1.")
            if value in seen:
                raise ValueError("quantiles must not contain duplicates.")
            seen.add(value)
        return sorted(values)

    @model_validator(mode="after")
    def future_covariates_must_match_horizon(self) -> ForecastRequest:
        for covariate in self.covariates:
            if covariate.alignment == "future" and len(covariate.values) != self.horizon:
                raise ValueError(
                    f"future covariate {covariate.name!r} length must match horizon."
                )
        if (
            self.context.mode == "range"
            and self.context.start_index is not None
            and self.context.end_index is not None
        ):
            expected_length = self.context.end_index - self.context.start_index
            for series in self.series:
                if len(series.values) != expected_length:
                    name = series.name or series.id or "<unnamed>"
                    raise ValueError(
                        f"range context length for {name!r} must equal end_index - start_index."
                    )
        return self


class ForecastSeriesOut(BaseModel):
    id: str
    name: str | None = None
    point: list[float]
    quantiles: dict[str, list[float]] = Field(default_factory=dict)
    timestamps: list[str] | None = None


class TimeSeriesEcho(BaseModel):
    id: str
    name: str | None = None
    values: list[float | None]
    timestamps: list[str] | None = None
    stats: TimeSeriesStats


class ForecastResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    forecasts: list[ForecastSeriesOut]
    input_echo: list[TimeSeriesEcho]
    backend: str
    model_id: str | None = None
    prep_time_s: float
    forecast_time_s: float
    context: ForecastContext | None = None
    raw: dict[str, Any] | None = None


class TemperatureAnomalyInferenceRequest(BaseModel):
    series: list[TimeSeriesIn] = Field(default_factory=list)
    target_start_index: int = Field(ge=0)
    target_end_index: int = Field(ge=0)
    context_length: int = Field(gt=0)
    quantiles: list[float] = Field(default_factory=lambda: [0.01, 0.5, 0.99])
    min_breach_c: float = Field(default=LEGACY_TEMPERATURE_MIN_BREACH_C, ge=0)
    target_series_id: str | None = None
    target_series_name: str | None = None
    method: Literal["sliding_context_quantile_band"] = "sliding_context_quantile_band"

    @field_validator("series")
    @classmethod
    def series_must_not_be_empty(cls, series: list[TimeSeriesIn]) -> list[TimeSeriesIn]:
        if not series:
            raise ValueError("at least one time series is required.")
        return series

    @field_validator("quantiles")
    @classmethod
    def quantiles_must_be_valid(cls, values: list[float]) -> list[float]:
        if len(values) < 2:
            raise ValueError("temperature anomaly inference requires at least two quantiles.")
        seen: set[float] = set()
        for value in values:
            if value <= 0 or value >= 1:
                raise ValueError("quantiles must be between 0 and 1.")
            if value in seen:
                raise ValueError("quantiles must not contain duplicates.")
            seen.add(value)
        return sorted(values)

    @model_validator(mode="after")
    def target_range_must_be_valid(self) -> TemperatureAnomalyInferenceRequest:
        if self.target_start_index >= self.target_end_index:
            raise ValueError("target range requires target_start_index < target_end_index.")
        return self


class TemperatureAnomalyInferenceResponse(BaseModel):
    method: Literal["sliding_context_quantile_band"]
    series_id: str
    series_name: str | None = None
    target_start_index: int
    target_end_index: int
    context_length: int
    band: dict[str, str]
    coverage: dict[str, Any]
    comparisons: list[dict[str, Any]]
    context_windows: list[dict[str, int]]
    anomaly_segment_count: int
    anomaly_point_count: int
    max_breach_score: float
    raw: dict[str, Any] = Field(default_factory=dict)


class TemperatureAnomalyUsecaseRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    series: list[TimeSeriesIn] = Field(default_factory=list)
    target_start_index: int = Field(ge=0)
    target_end_index: int = Field(ge=0)
    context_length: int = Field(gt=0)
    quantiles: list[float] = Field(default_factory=lambda: [0.01, 0.5, 0.99])
    min_breach_c: float = Field(default=DEFAULT_TEMPERATURE_MIN_BREACH_C, ge=0)
    target_series_id: str | None = None
    target_series_name: str | None = None
    temperature_context: dict[str, Any] = Field(default_factory=dict)
    model_options: dict[str, Any] = Field(default_factory=dict)
    model_id: str | None = None
    method: Literal["sliding_context_quantile_band"] = "sliding_context_quantile_band"

    @field_validator("series")
    @classmethod
    def series_must_not_be_empty(cls, series: list[TimeSeriesIn]) -> list[TimeSeriesIn]:
        if not series:
            raise ValueError("at least one time series is required.")
        return series

    @field_validator("quantiles")
    @classmethod
    def quantiles_must_be_valid(cls, values: list[float]) -> list[float]:
        return TemperatureAnomalyInferenceRequest.quantiles_must_be_valid(values)

    @model_validator(mode="after")
    def target_range_must_be_valid(self) -> TemperatureAnomalyUsecaseRequest:
        if self.target_start_index >= self.target_end_index:
            raise ValueError("target range requires target_start_index < target_end_index.")
        return self


class TemperatureAnomalySegmentDescriptionRequest(BaseModel):
    phase: Literal["start", "end"]
    segment: dict[str, Any] = Field(default_factory=dict)
    assessment: dict[str, Any] = Field(default_factory=dict)
    occupancy_context: dict[str, Any] = Field(default_factory=dict)
    series_name: str | None = None
    fallback_enabled: bool = False


class TemperatureAnomalySegmentDescriptionResponse(BaseModel):
    phase: Literal["start", "end"]
    segment_id: str
    text_description: str
    llm: dict[str, Any] = Field(default_factory=dict)
    fallback: bool = False


_OCCUPANCY_DECODE_MODES = ("door_reset", "rolling", "uniform", "teacher", "trivial")


class OccupancyInferenceRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    series: list[TimeSeriesIn] = Field(default_factory=list)  # advisory; replay ignores uploads
    sensor_type_ids: list[int] | None = None
    decode_mode: str = "door_reset"
    x_range: tuple[int, int] | None = None
    house_id: str | None = None
    model_options: dict[str, Any] = Field(default_factory=dict)
    model_id: str | None = None

    @field_validator("decode_mode")
    @classmethod
    def decode_mode_must_be_known(cls, value: str) -> str:
        if value not in _OCCUPANCY_DECODE_MODES:
            raise ValueError(f"decode_mode must be one of {_OCCUPANCY_DECODE_MODES}.")
        return value

    @model_validator(mode="after")
    def sensor_type_ids_must_not_be_empty(self) -> OccupancyInferenceRequest:
        if self.sensor_type_ids is not None and len(self.sensor_type_ids) == 0:
            raise ValueError("sensor_type_ids must not be empty (keep at least one capability).")
        return self


class OccupancyInferenceResponse(BaseModel):
    label: str
    confidence: float
    decode_mode: str
    house_id: str
    mode: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    events: list[dict[str, Any]] = Field(default_factory=list)
    steps_columns: dict[str, list] = Field(default_factory=dict)
    sensors: list[dict[str, Any]] = Field(default_factory=list)
    available_decode_modes: list[str] = Field(default_factory=list)
    available_combos: list[list[int]] = Field(default_factory=list)
    active_combo: list[int] = Field(default_factory=list)
    # Input-Series upload extras: "replay" / "live" (config-gated) / "stub" (parsed, no model).
    prediction_source: str = "replay"
    has_predictions: bool = True
    sensor_columns: dict[str, list] = Field(default_factory=dict)  # uploaded sensor frame
    device_capability: dict[str, int] = Field(default_factory=dict)


class OccupancyUsecaseRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    series: list[TimeSeriesIn] = Field(default_factory=list)
    sensor_type_ids: list[int] | None = None
    decode_mode: str = "door_reset"
    x_range: tuple[int, int] | None = None
    house_id: str | None = None
    model_options: dict[str, Any] = Field(default_factory=dict)
    model_id: str | None = None

    @field_validator("decode_mode")
    @classmethod
    def decode_mode_must_be_known(cls, value: str) -> str:
        return OccupancyInferenceRequest.decode_mode_must_be_known(value)

    @model_validator(mode="after")
    def sensor_type_ids_must_not_be_empty(self) -> OccupancyUsecaseRequest:
        if self.sensor_type_ids is not None and len(self.sensor_type_ids) == 0:
            raise ValueError("sensor_type_ids must not be empty (keep at least one capability).")
        return self


class OccupancySensorsResponse(BaseModel):
    """Shared per-house input-sensor signals for the (default-hidden) sensor sub-panel. Mode/combo-
    invariant: fetched ONCE when the panel is toggled on."""

    house_id: str
    capabilities: list[str] = Field(default_factory=list)  # back-compat alias of `devices`
    # `devices` = ordered per-device labels (row order); `device_capability` = label -> type_id
    devices: list[str] = Field(default_factory=list)
    device_capability: dict[str, int] = Field(default_factory=dict)
    # columns = timestamp_unix + one series per DEVICE (e.g. motion_1, motion_2)
    columns: dict[str, list] = Field(default_factory=dict)
    sensor_stats: dict[str, Any] = Field(default_factory=dict)
    step_count: int = 0


class UsecaseInfo(BaseModel):
    id: str
    title: str
    kind: Literal["classification", "forecasting", "anomaly"]
    summary: str
    required_series: list[str] = Field(default_factory=list)
    text_description: str
    requires_forecast: bool = False
    llm_description: bool = False


class UsecasesResponse(BaseModel):
    usecases: list[UsecaseInfo]


class UsecaseRequest(ForecastRequest):
    """Legacy usecase request shape for forecast-like and compatibility paths."""


class UsecaseMetric(BaseModel):
    key: str | None = None
    label: str
    value: str
    unit: str | None = None
    status: Literal["info", "ok", "warning", "critical"] = "info"
    status_reason: str | None = None


class UsecaseEvent(BaseModel):
    index: int
    label: str
    display_label: str | None = None
    severity: Literal["info", "ok", "warning", "critical"] = "info"
    value: float | None = None
    timestamp: str | None = None
    time_range: str | None = None
    source: str | None = None
    description: str
    severity_reason: str | None = None


class UsecaseResponse(BaseModel):
    usecase_id: str
    title: str
    kind: Literal["classification", "forecasting", "anomaly"]
    status: Literal["ok", "warning", "critical"]
    label: str
    confidence: float | None = Field(default=None, ge=0, le=1)
    text_description: str
    metrics: list[UsecaseMetric] = Field(default_factory=list)
    events: list[UsecaseEvent] = Field(default_factory=list)
    input_echo: list[TimeSeriesEcho] = Field(default_factory=list)
    forecast: ForecastResponse | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class BackendCapabilities(BaseModel):
    multivariate: bool = False
    covariates: bool = False
    quantiles: bool = True
    local_library_path: bool = True
    remote_download: bool = False


class InfoResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    backend: str
    model_id: str | None = None
    source_ref: str | None = None
    loaded: bool = True
    capabilities: BackendCapabilities = Field(default_factory=BackendCapabilities)
    defaults: dict[str, Any] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)


class ParsedSeries(BaseModel):
    name: str
    values: list[float]
    timestamps: list[str] | None = None


class ParseFileResponse(BaseModel):
    series: list[ParsedSeries]


class HealthResponse(BaseModel):
    status: str = "ok"


class ModelInfo(BaseModel):
    id: str
    label: str
    backend: str
    active: bool
    loaded: bool = False
    source_ref: str | None = None


class ModelsResponse(BaseModel):
    models: list[ModelInfo]


class SwitchRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: str


class SwitchResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    label: str
    backend: str
