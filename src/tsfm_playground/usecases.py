"""Deterministic demo usecase orchestration for classification/forecast/anomaly flows."""

from __future__ import annotations

import math
import statistics
from datetime import datetime, timedelta
from typing import Any

from .forecast import build_input_echo
from .occupancy_usecase import (
    OCCUPANCY_USECASE_SUMMARY,
    OCCUPANCY_USECASE_TITLE,
    run_occupancy_from_usecase_request,
)
from .power_usecase import run_power_tax
from .schemas import (
    LEGACY_TEMPERATURE_MIN_BREACH_C,
    ForecastContext,
    ForecastRequest,
    ForecastResponse,
    TemperatureAnomalyInferenceRequest,
    TemperatureAnomalyUsecaseRequest,
    TimeSeriesIn,
    UsecaseEvent,
    UsecaseInfo,
    UsecaseMetric,
    UsecaseRequest,
    UsecaseResponse,
)
from .temperature_inference import run_temperature_anomaly_inference
from .temperature_prompt import build_temperature_llm_prompt

USECASES = [
    UsecaseInfo(
        id="power_tax_forecast",
        title="전력 사용량 예측",
        kind="forecasting",
        summary="전력 사용량을 예측하고 월간 전기 요금 및 누진 구간 정보를 제공합니다.",
        required_series=["daily_kwh"],
        text_description=(
            "forecasting + text description 슬롯입니다. 예측값과 누진 구간 규칙을 먼저 "
            "계산한 뒤, LLM이 붙을 위치에 설명 문장을 생성합니다."
        ),
        requires_forecast=True,
        llm_description=True,
    ),
    UsecaseInfo(
        id="occupancy_classification",
        title=OCCUPANCY_USECASE_TITLE,
        kind="classification",
        summary=OCCUPANCY_USECASE_SUMMARY,
        required_series=[
            "motion",
            "contact",
            "temperature",
            "power",
            "energy",
            "humidity",
            "switch",
        ],
        text_description=(
            "frozen 시계열 인코더 임베딩과 소형 순환 점유/이벤트 헤드를 결합한 classification "
            "슬롯입니다. 재실 확률과 귀가·외출 이벤트를 추정하고, 예시 "
            "아티팩트로 모델 없이도 실행됩니다."
        ),
        llm_description=True,
    ),
    UsecaseInfo(
        id="temperature_anomaly",
        title="이상 온도 탐지",
        kind="anomaly",
        summary="예측한 정상 온도 범위와 실측 온도를 비교해 이상 온도 구간을 탐지합니다.",
        required_series=["ambient_temperature"],
        text_description=(
            "anomaly 모델 슬롯입니다. 데모에서는 고정 크기 context를 한 포인트씩 "
            "슬라이딩하며 다음 시점의 TSFM 예측 quantile band 밖으로 벗어난 시점과 "
            "원인 후보 컨텍스트를 설명합니다."
        ),
        requires_forecast=False,
        llm_description=True,
    ),
]

USECASE_BY_ID = {item.id: item for item in USECASES}


def list_usecases() -> list[UsecaseInfo]:
    return list(USECASES)


def usecase_exists(usecase_id: str) -> bool:
    return usecase_id in USECASE_BY_ID


def usecase_requires_forecast(usecase_id: str) -> bool:
    usecase = USECASE_BY_ID.get(usecase_id)
    return bool(usecase and usecase.requires_forecast)


def usecase_uses_llm_description(usecase_id: str) -> bool:
    usecase = USECASE_BY_ID.get(usecase_id)
    return bool(usecase and usecase.llm_description)


def forecast_request_for_usecase(req: UsecaseRequest, model_id: str | None) -> ForecastRequest:
    return ForecastRequest.model_validate(req.model_dump()).model_copy(
        update={"model_id": model_id},
    )


def temperature_anomaly_forecast_request(
    req: TemperatureAnomalyUsecaseRequest,
    model_id: str | None,
    *,
    target_indexes: list[int] | None = None,
    masked_indexes: set[int] | None = None,
) -> ForecastRequest:
    target_series = _temperature_anomaly_request_target_series(req)
    if req.target_end_index > len(target_series.values):
        raise ValueError("temperature anomaly target range is outside the source series.")
    rolling_series: list[TimeSeriesIn] = []
    original_lengths: dict[str, int] = {}
    targets = (
        list(range(req.target_start_index, req.target_end_index))
        if target_indexes is None
        else target_indexes
    )
    has_timestamps = (
        target_series.timestamps is not None
        and len(target_series.timestamps) == len(target_series.values)
    )
    regularize_timestamps = _temperature_should_regularize_context_timestamps(req, model_id)
    for target_index in targets:
        if target_index < req.target_start_index or target_index >= req.target_end_index:
            raise ValueError("temperature anomaly target index is outside the target range.")
        context_start = target_index - req.context_length
        if context_start < 0:
            raise ValueError(
                "temperature anomaly usecase requires a complete fixed context window."
            )
        context_end = target_index
        rolling_id = _temperature_rolling_forecast_series_id(target_series, target_index)
        values = _temperature_rolling_context_values(
            target_series,
            context_start=context_start,
            context_end=context_end,
            masked_indexes=masked_indexes or set(),
        )
        timestamps = (
            _temperature_regularized_context_timestamps(
                target_series,
                context_start=context_start,
                context_end=context_end,
            )
            if has_timestamps and regularize_timestamps
            else target_series.timestamps[context_start:context_end]
            if has_timestamps
            else None
        )
        if any(not math.isfinite(value) for value in values):
            rolling_series.append(
                TimeSeriesIn.model_construct(
                    id=rolling_id,
                    name=target_series.name,
                    values=values,
                    timestamps=timestamps,
                )
            )
        else:
            rolling_series.append(
                TimeSeriesIn(
                    id=rolling_id,
                    name=target_series.name,
                    values=values,
                    timestamps=timestamps,
                )
            )
        original_lengths[rolling_id] = len(target_series.values)

    model_options = dict(req.model_options)
    model_options.pop("temperature_context", None)
    return ForecastRequest(
        series=rolling_series,
        horizon=1,
        quantiles=list(req.quantiles),
        target="value",
        model_options=model_options,
        model_id=model_id,
        context=ForecastContext(
            mode="range",
            start_index=0,
            end_index=req.context_length,
            original_lengths=original_lengths,
        ),
    )


def _temperature_should_regularize_context_timestamps(
    req: TemperatureAnomalyUsecaseRequest,
    model_id: str | None,
) -> bool:
    option = req.temperature_context.get("regularize_context_timestamps")
    if isinstance(option, bool):
        return option
    option = req.model_options.get("regularize_context_timestamps")
    if isinstance(option, bool):
        return option
    return "chronos" in (model_id or "").lower()


def _temperature_rolling_context_values(
    series: TimeSeriesIn,
    *,
    context_start: int,
    context_end: int,
    masked_indexes: set[int],
) -> list[float]:
    values: list[float] = []
    for source_index in range(context_start, context_end):
        values.append(
            math.nan
            if source_index in masked_indexes
            else float(series.values[source_index])
        )
    return values


def temperature_anomaly_forecast_comparison(
    req: TemperatureAnomalyUsecaseRequest,
    forecast: ForecastResponse,
    *,
    target_index: int,
) -> dict[str, Any]:
    target_series = _temperature_anomaly_request_target_series(req)
    low_key, high_key = _temperature_band_keys(list(req.quantiles))
    forecasts_by_id = {item.id: item for item in forecast.forecasts}
    rolling_id = _temperature_rolling_forecast_series_id(target_series, target_index)
    forecast_series = forecasts_by_id.get(rolling_id)
    if forecast_series is None:
        raise ValueError(
            f"temperature anomaly forecast response is missing rolling series {rolling_id!r}."
        )
    low = _forecast_quantile_value(forecast_series, low_key)
    high = _forecast_quantile_value(forecast_series, high_key)
    if low is None or high is None:
        raise ValueError("temperature anomaly forecast response is missing required quantile band.")
    if high < low:
        low, high = high, low
    actual = float(target_series.values[target_index])
    direction = "drop" if actual < low else "rise" if actual > high else "normal"
    band_width = max(high - low, 1e-9)
    min_breach_c = _temperature_anomaly_request_min_breach_c(req)
    breach_delta_c = 0.0
    if direction == "drop":
        breach_delta_c = low - actual
    elif direction == "rise":
        breach_delta_c = actual - high
    if breach_delta_c < min_breach_c:
        direction = "normal"
        breach_delta_c = 0.0
    return {
        "index": target_index,
        "forecast_series_id": rolling_id,
        "actual": actual,
        "low": low,
        "high": high,
        "direction": direction,
        "breach_delta_c": breach_delta_c,
        "breach_score": breach_delta_c / band_width,
    }


def run_usecase(
    usecase_id: str,
    req: UsecaseRequest,
    *,
    forecast: ForecastResponse | None = None,
) -> UsecaseResponse:
    if usecase_id == "occupancy_classification":
        return _run_occupancy(req)
    if usecase_id == "power_tax_forecast":
        if forecast is None:
            raise ValueError("power_tax_forecast requires a forecast response.")
        info = USECASE_BY_ID[usecase_id]
        return run_power_tax(req, forecast, usecase_id=info.id, title=info.title)
    if usecase_id == "temperature_anomaly":
        return _run_temperature_anomaly(req, forecast=forecast)
    raise KeyError(f"Unknown usecase_id {usecase_id!r}.")


def run_temperature_anomaly_usecase(
    req: TemperatureAnomalyUsecaseRequest,
    *,
    forecast: ForecastResponse | None = None,
) -> UsecaseResponse:
    return _run_temperature_anomaly(
        _temperature_anomaly_request_to_usecase_request(req),
        forecast=forecast,
    )


def _temperature_anomaly_request_to_usecase_request(
    req: TemperatureAnomalyUsecaseRequest,
) -> UsecaseRequest:
    target_series = _temperature_anomaly_request_target_series(req)
    if req.target_end_index > len(target_series.values):
        raise ValueError("temperature anomaly target range is outside the source series.")
    context_start = req.target_start_index - req.context_length
    context_end = req.target_start_index
    if context_start < 0:
        raise ValueError(
            "temperature anomaly usecase requires a complete fixed context window."
        )
    context_series = [
        _temperature_anomaly_context_slice(
            series,
            context_start=context_start,
            context_end=context_end,
        )
        for series in req.series
    ]
    model_options = dict(req.model_options)
    existing_context = model_options.get("temperature_context")
    temperature_context = (
        dict(existing_context)
        if isinstance(existing_context, dict)
        else {}
    )
    temperature_context.update(req.temperature_context)
    actual_timestamps = (
        target_series.timestamps[req.target_start_index:req.target_end_index]
        if target_series.timestamps
        and len(target_series.timestamps) == len(target_series.values)
        else None
    )
    temperature_context.update(
        {
            "actual_window": {
                "series_id": target_series.id or "",
                "series_name": target_series.name or "",
                "start_index": req.target_start_index,
                "values": target_series.values[
                    req.target_start_index:req.target_end_index
                ],
                **({"timestamps": actual_timestamps} if actual_timestamps else {}),
            },
            "source_series": [
                series.model_dump(mode="json", exclude_none=True)
                for series in req.series
            ],
            "anomaly_inference": {
                "enabled": True,
                "method": req.method,
                "context_length": req.context_length,
                "target_start_index": req.target_start_index,
                "target_end_index": req.target_end_index,
                "min_breach_c": _temperature_anomaly_request_min_breach_c(req),
            },
        }
    )
    model_options["temperature_context"] = temperature_context
    original_lengths = {
        str(series.id or series.name or index): len(series.values)
        for index, series in enumerate(req.series)
    }
    return UsecaseRequest(
        series=_temperature_target_first_series(context_series, target_series),
        horizon=req.target_end_index - req.target_start_index,
        quantiles=list(req.quantiles),
        target="value",
        model_options=model_options,
        model_id=req.model_id,
        context=ForecastContext(
            mode="range",
            start_index=context_start,
            end_index=context_end,
            original_lengths=original_lengths,
        ),
    )


def _temperature_target_first_series(
    series: list[TimeSeriesIn],
    target: TimeSeriesIn,
) -> list[TimeSeriesIn]:
    target_id = str(target.id or "")
    target_name = str(target.name or "")
    matches: list[TimeSeriesIn] = []
    others: list[TimeSeriesIn] = []
    for item in series:
        if (
            (target_id and str(item.id or "") == target_id)
            or (target_name and str(item.name or "") == target_name)
        ):
            matches.append(item)
        else:
            others.append(item)
    return [*matches, *others] if matches else series


def _temperature_anomaly_request_target_series(
    req: TemperatureAnomalyUsecaseRequest,
) -> TimeSeriesIn:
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


def _coerce_temperature_min_breach_c(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)) and value >= 0:
        return float(value)
    return None


def _temperature_min_breach_c_from_context(
    context: dict[str, Any],
    *,
    default: float = LEGACY_TEMPERATURE_MIN_BREACH_C,
) -> float:
    for key in ("anomaly_inference", "detection"):
        options = context.get(key)
        if not isinstance(options, dict):
            continue
        value = _coerce_temperature_min_breach_c(options.get("min_breach_c"))
        if value is not None:
            return value
    return default


def _temperature_anomaly_request_min_breach_c(
    req: TemperatureAnomalyUsecaseRequest,
) -> float:
    return _temperature_min_breach_c_from_context(
        req.temperature_context,
        default=max(0.0, float(req.min_breach_c)),
    )


def _temperature_rolling_forecast_series_id(
    target_series: TimeSeriesIn,
    target_index: int,
) -> str:
    base = target_series.id or target_series.name or "temperature"
    return f"{base}__target_{target_index}"


def _temperature_anomaly_context_slice(
    series: TimeSeriesIn,
    *,
    context_start: int,
    context_end: int,
) -> TimeSeriesIn:
    values = series.values[context_start:context_end]
    if len(values) != context_end - context_start:
        raise ValueError("temperature anomaly context window could not be built.")
    timestamps = (
        series.timestamps[context_start:context_end]
        if series.timestamps and len(series.timestamps) == len(series.values)
        else None
    )
    return TimeSeriesIn(
        id=series.id,
        name=series.name,
        values=values,
        timestamps=timestamps,
    )


def _temperature_regularized_context_timestamps(
    series: TimeSeriesIn,
    *,
    context_start: int,
    context_end: int,
) -> list[str] | None:
    if not series.timestamps or len(series.timestamps) != len(series.values):
        return None
    raw = series.timestamps[context_start:context_end]
    if len(raw) < 2:
        return raw
    parsed_start = _parse_iso_naive(raw[0])
    if parsed_start is None:
        return raw
    step_seconds = _dominant_timestamp_step_seconds(series.timestamps)
    if step_seconds is None:
        step_seconds = _dominant_timestamp_step_seconds(raw)
    if step_seconds is None:
        return raw
    target_timestamp = (
        _parse_iso_naive(series.timestamps[context_end])
        if context_end < len(series.timestamps)
        else None
    )
    # Anchor backward from the actual target timestamp so Chronos-2 predicts
    # the observed point's time.
    start = (
        target_timestamp - timedelta(seconds=step_seconds * len(raw))
        if target_timestamp is not None
        else parsed_start
    )
    return [
        (start + timedelta(seconds=step_seconds * index)).isoformat(timespec="seconds")
        for index in range(len(raw))
    ]


def _dominant_timestamp_step_seconds(timestamps: list[str]) -> int | None:
    parsed = [
        parsed
        for parsed in (_parse_iso_naive(str(timestamp)) for timestamp in timestamps)
        if parsed is not None
    ]
    if len(parsed) < 2:
        return None
    counts: dict[int, int] = {}
    for left, right in zip(parsed, parsed[1:], strict=False):
        diff = int(round((right - left).total_seconds()))
        if diff <= 0:
            continue
        counts[diff] = counts.get(diff, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda item: (item[1], -item[0]))[0]


def _echo(req: UsecaseRequest):
    forecast_req = ForecastRequest.model_validate(req.model_dump())
    return build_input_echo(forecast_req)


def _series_label(series: TimeSeriesIn, fallback: str) -> str:
    return series.name or series.id or fallback


def _matches(series: TimeSeriesIn, tokens: tuple[str, ...]) -> bool:
    name = f"{series.name or ''} {series.id or ''}".lower()
    return any(token in name for token in tokens)


def _series_by_tokens(req: UsecaseRequest, tokens: tuple[str, ...]) -> list[TimeSeriesIn]:
    matches = [series for series in req.series if _matches(series, tokens)]
    return matches or list(req.series)


def _recent_mean(values: list[float], window: int = 3) -> float:
    sample = values[-min(window, len(values)) :]
    return statistics.fmean(sample)


def _normalized_recent_level(values: list[float]) -> float:
    if not values:
        return 0.0
    low = min(values)
    high = max(values)
    if math.isclose(low, high):
        return 0.5
    return max(0.0, min(1.0, (_recent_mean(values) - low) / (high - low)))


def _metric(
    label: str,
    value: str,
    *,
    unit: str | None = None,
    status: str = "info",
    status_reason: str | None = None,
) -> UsecaseMetric:
    return UsecaseMetric(
        label=label,
        value=value,
        unit=unit,
        status=status,
        status_reason=status_reason,
    )


_TEMPERATURE_CRITICAL_BREACH_SCORE = 10.0
_TEMPERATURE_CRITICAL_DEVIATION_C = 3.0


def _temperature_breach_status(
    breach_score: float,
    *,
    delta_c: float | None = None,
) -> str:
    if delta_c is not None:
        return "critical" if delta_c >= _TEMPERATURE_CRITICAL_DEVIATION_C else "warning"
    return "critical" if breach_score >= _TEMPERATURE_CRITICAL_BREACH_SCORE else "warning"


def _temperature_breach_reason(
    breach_score: float,
    *,
    basis_label: str = "정상 context 기준 구간",
    delta_c: float | None = None,
    direction: str = "outlier",
) -> str:
    deviation = _temperature_deviation_reason_text(delta_c, direction)
    status = _temperature_breach_status(breach_score, delta_c=delta_c)
    critical_rule = f"위험 기준은 기준 이탈 {_TEMPERATURE_CRITICAL_DEVIATION_C:.1f} °C 이상입니다."
    if status == "critical":
        if deviation:
            return f"{basis_label}보다 {deviation} {critical_rule} 위험으로 표시합니다."
        return (
            f"{basis_label} 밖 이탈 정도가 위험 기준을 만족해 위험으로 표시합니다."
        )
    if deviation:
        return f"{basis_label}보다 {deviation} 주의로 표시합니다. {critical_rule}"
    return (
        f"{basis_label} 밖으로 벗어났지만 위험 기준보다는 낮아 주의로 표시합니다."
    )


def _temperature_deviation_reason_text(delta_c: float | None, direction: str) -> str:
    if delta_c is None:
        return ""
    if direction == "drop":
        return f"{delta_c:.1f} °C 낮아"
    if direction == "rise":
        return f"{delta_c:.1f} °C 높아"
    return f"{delta_c:.1f} °C 벗어나"


def _temperature_metric_status_reason(
    label: str,
    *,
    status: str = "info",
    band_label: str = "",
    basis_label: str = "정상 context 기준 구간",
    range_label: str = "",
    max_breach_delta_c: float | None = None,
    point_count: int = 0,
    segment_count: int = 0,
) -> str:
    if label == "판정 기준":
        return f"실측 온도가 {band_label} 밖이면 이상온도로 표시합니다."
    if label == "탐지 수행 구간":
        return f"실측 held-out 구간 {range_label}과 {basis_label}을 비교한 범위입니다."
    if label.startswith("관측 온도"):
        if point_count:
            return (
                f"{point_count}개 시점이 {basis_label} 밖으로 벗어나 "
                f"{_status_reason_action_label(status)} 표시합니다."
            )
        return f"탐지 수행 구간의 실측 온도가 {basis_label} 안에 있어 정상으로 표시합니다."
    if label.startswith(("context", "예측")):
        return f"선택한 하위/상위 quantile로 만든 {basis_label}입니다."
    if label == "최대 기준 이탈 온도":
        if max_breach_delta_c is None:
            return f"실측 온도가 {basis_label} 경계 밖으로 벗어난 최대 온도 차이입니다."
        return (
            f"실측 온도가 {basis_label} 경계 밖으로 벗어난 최대 온도 차이입니다. "
            f"현재 최대값은 {max_breach_delta_c:.1f} °C입니다. "
            f"위험 기준은 {_TEMPERATURE_CRITICAL_DEVIATION_C:.1f} °C 이상입니다."
        )
    if label == "어노멀리 구간":
        return (
            f"연속된 이상 시점을 하나로 묶어 {segment_count}개 구간으로 표시합니다."
        )
    return {
        "critical": (
            f"기준 이탈 온도 {_TEMPERATURE_CRITICAL_DEVIATION_C:.1f} °C 이상이라 "
            "즉시 확인 대상으로 표시합니다."
        ),
        "warning": "주의 기준을 만족해 우선 확인 대상으로 표시합니다.",
        "ok": "현재 기준을 벗어나지 않아 정상으로 표시합니다.",
        "info": "판정에 필요한 참고 정보입니다.",
    }.get(status, "판정에 필요한 참고 정보입니다.")


def _temperature_input_context_reason() -> str:
    return (
        "사용자가 입력한 context 이벤트입니다. 탐지 결과가 아니라 "
        "원인 후보 판단에 쓰는 참고 정보입니다."
    )


def _temperature_response_status_reason(
    status: str,
    *,
    segment_count: int,
    point_count: int,
    max_score: float,
    detector: str,
    max_delta_c: float | None = None,
) -> str:
    if status == "critical":
        if detector in {
            "sliding-context-quantile-band",
            "rolling-forecast-quantile-band",
        }:
            delta_text = (
                f" (최대 기준 이탈 {max_delta_c:.1f} °C)"
                if max_delta_c is not None
                else ""
            )
            return (
                f"{segment_count}개 이상 구간, {point_count}개 이상 시점이 있고 "
                f"최대 기준 이탈 온도가 위험 기준 "
                f"{_TEMPERATURE_CRITICAL_DEVIATION_C:.1f} °C 이상이라 "
                f"위험으로 분류됩니다{delta_text}."
            )
        return (
            f"{segment_count}개 이상 구간, {point_count}개 이상 시점이 fallback "
            f"이상 탐지 기준에서 위험으로 분류되었습니다."
        )
    if status == "warning":
        delta_text = (
            f" 최대 기준 이탈 {max_delta_c:.1f} °C는 위험 기준 "
            f"{_TEMPERATURE_CRITICAL_DEVIATION_C:.1f} °C 미만입니다."
            if max_delta_c is not None
            else ""
        )
        return (
            f"{segment_count}개 이상 구간, {point_count}개 이상 시점이 탐지되어 "
            f"우선 확인 대상으로 표시합니다.{delta_text}"
        )
    return "탐지 수행 구간에서 이상 시점이 없어 정상으로 표시합니다."


def _run_occupancy(req: UsecaseRequest) -> UsecaseResponse:
    response = run_occupancy_from_usecase_request(req)
    if response is not None:
        return response
    return _run_occupancy_legacy(req)


def _run_occupancy_legacy(req: UsecaseRequest) -> UsecaseResponse:
    power = _series_by_tokens(req, ("power", "load", "kwh", "plug"))
    co2 = _series_by_tokens(req, ("co2", "carbon"))
    wifi = _series_by_tokens(req, ("wifi", "client", "network"))

    power_score = _normalized_recent_level(power[0].values) if power else 0.0
    co2_score = _normalized_recent_level(co2[0].values) if co2 else 0.0
    wifi_score = _normalized_recent_level(wifi[0].values) if wifi else 0.0
    score = (power_score * 0.42) + (co2_score * 0.32) + (wifi_score * 0.26)
    occupied = score >= 0.55
    confidence = score if occupied else 1.0 - score
    status = "ok" if occupied else "warning"
    label = "occupied" if occupied else "unoccupied"
    description = (
        "최근 전력 부하, CO2, Wi-Fi activity가 기준 구간 대비 높아 재실 상태로 "
        "분류했습니다. 운영 데모에서는 이 설명 필드를 LLM 응답으로 교체할 수 있습니다."
        if occupied
        else "최근 센서 신호가 기준 구간 대비 낮아 부재 상태로 분류했습니다. "
        "운영 데모에서는 이 설명 필드를 LLM 응답으로 교체할 수 있습니다."
    )

    return UsecaseResponse(
        usecase_id="occupancy_classification",
        title=USECASE_BY_ID["occupancy_classification"].title,
        kind="classification",
        status=status,
        label=label,
        confidence=round(confidence, 4),
        text_description=description,
        metrics=[
            _metric("재실 확률", f"{score * 100:.1f}", unit="%", status=status),
            _metric("전력 activity", f"{power_score * 100:.1f}", unit="%"),
            _metric("CO2 activity", f"{co2_score * 100:.1f}", unit="%"),
            _metric("Wi-Fi activity", f"{wifi_score * 100:.1f}", unit="%"),
        ],
        input_echo=_echo(req),
        raw={
            "features": {
                "power_score": power_score,
                "co2_score": co2_score,
                "wifi_score": wifi_score,
            },
            "classifier": "demo-weighted-activity",
        },
    )


def _median_absolute_deviation(values: list[float], median: float) -> float:
    deviations = [abs(value - median) for value in values]
    return statistics.median(deviations) if deviations else 0.0


def _run_temperature_anomaly(
    req: UsecaseRequest,
    *,
    forecast: ForecastResponse | None = None,
) -> UsecaseResponse:
    temperature_context = _temperature_context_with_named_events(
        _temperature_context(req)
    )
    series = _temperature_primary_series(req, temperature_context)
    values = list(series.values)
    median = statistics.median(values)
    mad = _median_absolute_deviation(values, median)
    scale = 1.4826 * mad
    if scale <= 0:
        scale = statistics.pstdev(values) or 1.0

    inference_assessment = _temperature_inference_assessment(
        req,
        temperature_context,
        forecast=forecast,
    )
    if inference_assessment:
        point_events = list(inference_assessment["point_events"])
        events = list(inference_assessment["events"])
        max_score = float(inference_assessment["max_breach_score"])
    else:
        point_events = []
        max_score = 0.0
        for index, value in enumerate(values):
            score = abs(value - median) / scale
            offset = abs(value - median)
            delta = abs(value - values[index - 1]) if index > 0 else 0.0
            max_score = max(max_score, score)
            context_outlier = _temperature_context_outlier(
                series,
                index,
                value,
                temperature_context,
            )
            if not context_outlier and score < 3.5 and (delta < 6.0 or offset < 3.0):
                continue
            context_score = _nested_float(temperature_context, ("observed", "anomaly_score"))
            severity = (
                "critical"
                if score >= 5.0
                or delta >= 9.0
                or (context_outlier and context_score is not None and context_score >= 0.9)
                else "warning"
            )
            severity_reason = (
                "context에서 제공된 이상온도 시점이거나 robust z-score/delta 기준을 넘어 "
                f"{'위험' if severity == 'critical' else '주의'}로 표시합니다."
            )
            point_events.append(
                UsecaseEvent(
                    index=index,
                    label="temperature_outlier",
                    severity=severity,
                    value=value,
                    timestamp=_series_timestamp(series, index),
                    source="detected",
                    description=_temperature_anomaly_event_description(
                        series,
                        index,
                        value,
                        median,
                        temperature_context,
                    ),
                    severity_reason=severity_reason,
                )
            )
        events = _temperature_event_segments(point_events)

    status = (
        "critical"
        if any(event.severity == "critical" for event in events)
        else ("warning" if events else "ok")
    )
    point_event_count = len(point_events)
    segment_count = len(events)
    label = f"{segment_count} anomaly" if events else "normal"
    context_events = _temperature_context_events(temperature_context, series)
    if inference_assessment:
        description = _temperature_inference_description(
            series,
            events,
            temperature_context,
            inference_assessment,
        )
    elif events and temperature_context:
        description = _temperature_context_description(
            series,
            events,
            temperature_context,
        )
    elif events:
        peak = max(events, key=lambda event: abs((event.value or median) - median))
        description = (
            f"{_series_label(series, 'temperature')}에서 {len(events)}개의 이상온도 후보를 "
            f"탐지했습니다. 가장 큰 편차는 step {peak.index}의 {peak.value:.1f}도이며, "
            "설비 이상, 센서 오류, 급격한 외기 유입을 우선 확인하는 설명을 제공합니다."
        )
    else:
        description = (
            f"{_series_label(series, 'temperature')}는 기준 분포 안에서 움직이고 있으며 "
            "현재 이상온도 후보는 없습니다."
        )

    response_events = _temperature_response_events(context_events, events)
    detector = (
        str(inference_assessment.get("detector") or "sliding-context-quantile-band")
        if inference_assessment
        else "demo-robust-zscore-delta"
    )
    llm_prompt = build_temperature_llm_prompt(
        series_name=_series_label(series, "temperature"),
        status=status,
        label=label,
        detector=detector,
        context=temperature_context,
        anomaly_assessment=inference_assessment,
        events=events,
        anomaly_point_count=point_event_count,
    )
    if inference_assessment:
        metrics = _temperature_inference_metrics(inference_assessment, status)
    else:
        metrics = [
            _metric(
                "중앙 온도",
                f"{median:.1f}",
                unit="°C",
                status_reason="입력 시계열의 중앙값으로 fallback 이상 탐지 기준을 계산합니다.",
            ),
            _metric(
                "최대 anomaly score",
                f"{max_score:.2f}",
                status=status,
                status_reason=(
                    "fallback 탐지에서 중앙값 대비 robust z-score로 계산한 최대 편차입니다."
                ),
            ),
            _metric(
                "탐지 이벤트",
                str(segment_count),
                status=status,
                status_reason=f"연속 이상 시점을 묶어 {segment_count}개 이벤트로 계산했습니다.",
            ),
        ]
        context_metrics = _temperature_context_metrics(temperature_context)
        if context_metrics:
            metrics = [*context_metrics, *metrics]
    if inference_assessment and (
        context_metrics := _temperature_inference_context_metrics(temperature_context)
    ):
        metrics = [*context_metrics, *metrics]
    return UsecaseResponse(
        usecase_id="temperature_anomaly",
        title=USECASE_BY_ID["temperature_anomaly"].title,
        kind="anomaly",
        status=status,
        label=label,
        confidence=None,
        text_description=description,
        metrics=metrics,
        events=response_events,
        input_echo=_echo(req),
        forecast=forecast,
        raw={
            "detector": detector,
            "median": median,
            "scale": scale,
            "max_score": max_score,
            "status_reason": _temperature_response_status_reason(
                status,
                segment_count=segment_count,
                point_count=point_event_count,
                max_score=(
                    float(inference_assessment.get("max_breach_score") or 0.0)
                    if inference_assessment
                    else max_score
                ),
                max_delta_c=(
                    float(inference_assessment.get("max_breach_delta_c") or 0.0)
                    if inference_assessment
                    else None
                ),
                detector=detector,
            ),
            "anomaly_segment_count": segment_count,
            "anomaly_point_count": point_event_count,
            "anomaly_segments": [_usecase_event_raw(event) for event in events],
            "anomaly_point_events": [_usecase_event_raw(event) for event in point_events],
            "temperature_context": temperature_context,
            "anomaly_inference": _temperature_inference_raw(inference_assessment),
            "llm_prompt": llm_prompt,
        },
    )


def _temperature_primary_series(
    req: UsecaseRequest,
    context: dict[str, Any],
) -> TimeSeriesIn:
    actual = _temperature_actual_window(context)
    if actual is not None:
        for series in req.series:
            if _temperature_series_matches_actual(series, actual):
                return series
    return _series_by_tokens(req, ("temp", "temperature", "ambient"))[0]


def _temperature_context(req: UsecaseRequest) -> dict[str, Any]:
    raw = req.model_options.get("temperature_context")
    return raw if isinstance(raw, dict) else {}


def _temperature_context_with_named_events(context: dict[str, Any]) -> dict[str, Any]:
    raw_events = context.get("events")
    if not isinstance(raw_events, list):
        return context
    events = [
        dict(event)
        for event in raw_events
        if isinstance(event, dict) and _context_event_label(event)
    ]
    next_context = dict(context)
    if events:
        next_context["events"] = events
    else:
        next_context.pop("events", None)
    return next_context


def _temperature_inference_assessment(
    req: UsecaseRequest,
    context: dict[str, Any],
    *,
    forecast: ForecastResponse | None = None,
) -> dict[str, Any] | None:
    actual = _temperature_actual_window(context)
    if actual is None:
        if _temperature_inference_enabled(context):
            raise ValueError("temperature anomaly inference requires actual_window.")
        return None
    source_series = _temperature_inference_source_series(req, context, actual)
    if not source_series:
        raise ValueError(
            "temperature anomaly inference source_series must match actual_window "
            "series_id or series_name."
        )

    target_start = _temperature_inference_target_start(context, actual)
    target_end = _temperature_inference_target_end(context, actual, target_start)
    if target_start != int(actual["start_index"]) or target_end - target_start != len(
        actual["values"]
    ):
        raise ValueError(
            "temperature anomaly inference target span must match "
            "actual_window start_index and length."
        )
    target_series = _temperature_inference_target_series(source_series, actual)
    if target_series is None:
        raise ValueError(
            "temperature anomaly inference target series must match actual_window "
            "series_id or series_name."
        )

    source_series = _temperature_inference_overlay_actual_window(
        source_series,
        target_series,
        actual,
        target_start=target_start,
        target_end=target_end,
    )
    context_length = _temperature_inference_context_length(req, context)
    min_breach_c = _temperature_min_breach_c_from_context(context)
    if forecast is not None:
        return _temperature_forecast_assessment(
            req,
            forecast,
            actual,
            target_series,
            context_length=context_length,
            min_breach_c=min_breach_c,
            target_start=target_start,
            target_end=target_end,
        )
    inference_req = TemperatureAnomalyInferenceRequest(
        series=source_series,
        target_start_index=target_start,
        target_end_index=target_end,
        context_length=context_length,
        quantiles=list(req.quantiles),
        min_breach_c=min_breach_c,
        target_series_id=target_series.id,
        target_series_name=target_series.name,
    )
    inference = run_temperature_anomaly_inference(inference_req)
    raw = inference.model_dump(mode="json")

    band = raw["band"]
    low_key = band["low_key"]
    high_key = band["high_key"]
    point_events: list[UsecaseEvent] = []
    comparisons = list(raw["comparisons"])
    for comparison in comparisons:
        comparison["breach_delta_c"] = round(
            _temperature_comparison_delta_c(comparison),
            6,
        )
    for comparison in comparisons:
        direction = comparison["direction"]
        if direction == "normal":
            continue
        breach_score = float(comparison.get("breach_score") or 0.0)
        breach_delta_c = _temperature_comparison_delta_c(comparison)
        severity = _temperature_breach_status(breach_score, delta_c=breach_delta_c)
        point_events.append(
            UsecaseEvent(
                index=int(comparison["index"]),
                label="temperature_outlier",
                severity=severity,
                value=float(comparison["actual"]),
                timestamp=str(comparison.get("timestamp") or "") or None,
                source="detected",
                description=_temperature_inference_event_description(
                    comparison,
                    low_key,
                    high_key,
                ),
                severity_reason=_temperature_breach_reason(
                    breach_score,
                    delta_c=breach_delta_c,
                    direction=str(comparison.get("direction") or "outlier"),
                ),
            )
        )
    segments = _temperature_event_segments(point_events)
    segment_summaries = _temperature_inference_segment_summaries(
        comparisons,
        raw["coverage"],
    )

    return {
        "method": raw["method"],
        "series_id": raw["series_id"],
        "series_name": raw["series_name"],
        "actual_window": actual,
        "band": {"low_key": low_key, "high_key": high_key},
        "coverage": raw["coverage"],
        "context_length": raw["context_length"],
        "min_breach_c": raw["raw"].get("min_breach_c", min_breach_c),
        "context_windows": raw["context_windows"],
        "comparisons": comparisons,
        "segment_summaries": segment_summaries,
        "events": segments,
        "point_events": point_events,
        "anomaly_segment_count": len(segments),
        "anomaly_point_count": len(point_events),
        "max_breach_score": raw["max_breach_score"],
        "max_breach_delta_c": max(
            (
                _temperature_comparison_delta_c(item)
                for item in comparisons
            ),
            default=0.0,
        ),
    }


def _temperature_forecast_assessment(
    req: UsecaseRequest,
    forecast: ForecastResponse,
    actual: dict[str, Any],
    target_series: TimeSeriesIn,
    *,
    context_length: int,
    min_breach_c: float,
    target_start: int,
    target_end: int,
) -> dict[str, Any]:
    low_key, high_key = _temperature_band_keys(list(req.quantiles))
    basis_label = "TSFM 예측 구간"
    forecasts_by_id = {item.id: item for item in forecast.forecasts}
    comparisons: list[dict[str, Any]] = []
    context_windows: list[dict[str, Any]] = []
    adaptive_masking = (
        forecast.raw.get("adaptive_nan_masking")
        if isinstance(forecast.raw, dict)
        else None
    )
    mask_records_by_target = {
        int(item["target_index"]): item
        for item in (adaptive_masking or {}).get("records", [])
        if isinstance(item, dict) and item.get("target_index") is not None
    }
    actual_values = list(actual["values"])
    actual_timestamps = list(actual.get("timestamps") or [])
    for offset, target_index in enumerate(range(target_start, target_end)):
        context_start = target_index - context_length
        if context_start < 0:
            raise ValueError(
                "temperature anomaly usecase requires a complete fixed context window."
            )
        rolling_id = _temperature_rolling_forecast_series_id(target_series, target_index)
        forecast_series = forecasts_by_id.get(rolling_id)
        if forecast_series is None:
            raise ValueError(
                f"temperature anomaly forecast response is missing rolling series {rolling_id!r}."
            )
        low = _forecast_quantile_value(forecast_series, low_key)
        high = _forecast_quantile_value(forecast_series, high_key)
        if low is None or high is None:
            raise ValueError(
                "temperature anomaly forecast response is missing required quantile band."
            )
        if high < low:
            low, high = high, low
        median = _forecast_median_value(forecast_series, list(req.quantiles))
        actual_value = float(actual_values[offset])
        direction = "normal"
        breach_score = 0.0
        band_width = max(high - low, 1e-9)
        if actual_value < low:
            direction = "drop"
            breach_score = (low - actual_value) / band_width
            breach_delta_c = low - actual_value
        elif actual_value > high:
            direction = "rise"
            breach_score = (actual_value - high) / band_width
            breach_delta_c = actual_value - high
        else:
            breach_delta_c = 0.0
        if breach_delta_c < min_breach_c:
            direction = "normal"
            breach_score = 0.0
            breach_delta_c = 0.0
        timestamp = (
            actual_timestamps[offset]
            if offset < len(actual_timestamps)
            else _series_timestamp(target_series, target_index)
        )
        mask_record = mask_records_by_target.get(target_index, {})
        comparisons.append(
            {
                "index": target_index,
                "timestamp": timestamp,
                "actual": round(actual_value, 6),
                "low": round(low, 6),
                "high": round(high, 6),
                "context_median": round(median, 6) if median is not None else None,
                "forecast_median": round(median, 6) if median is not None else None,
                "direction": direction,
                "breach_score": round(breach_score, 6),
                "breach_delta_c": round(breach_delta_c, 6),
                "forecast_series_id": rolling_id,
                "context_start_index": context_start,
                "context_end_index": target_index,
                "masked_context_indexes": list(
                    mask_record.get("masked_context_indexes") or []
                ),
                "masked_context_count": int(mask_record.get("masked_context_count") or 0),
            }
        )
        context_windows.append(
            {
                "target_index": target_index,
                "context_start_index": context_start,
                "context_end_index": target_index,
                "forecast_series_id": rolling_id,
                "masked_context_indexes": list(
                    mask_record.get("masked_context_indexes") or []
                ),
                "masked_context_count": int(mask_record.get("masked_context_count") or 0),
            }
        )

    point_events: list[UsecaseEvent] = []
    for comparison in comparisons:
        direction = comparison["direction"]
        if direction == "normal":
            continue
        breach_score = float(comparison.get("breach_score") or 0.0)
        breach_delta_c = _temperature_comparison_delta_c(comparison)
        severity = _temperature_breach_status(breach_score, delta_c=breach_delta_c)
        point_events.append(
            UsecaseEvent(
                index=int(comparison["index"]),
                label="temperature_outlier",
                severity=severity,
                value=float(comparison["actual"]),
                timestamp=str(comparison.get("timestamp") or "") or None,
                source="detected",
                description=_temperature_inference_event_description(
                    comparison,
                    low_key,
                    high_key,
                    basis_label=basis_label,
                ),
                severity_reason=_temperature_breach_reason(
                    breach_score,
                    basis_label=basis_label,
                    delta_c=breach_delta_c,
                    direction=str(comparison.get("direction") or "outlier"),
                ),
            )
        )
    segments = _temperature_event_segments(point_events)
    segment_summaries = _temperature_inference_segment_summaries(
        comparisons,
        {
            "matched_points": len(comparisons),
            "actual_points": len(actual_values),
            "reference_points": len(forecast.forecasts),
            "context_length": context_length,
            "length_mismatch": len(comparisons) != len(actual_values),
        },
        basis_label=basis_label,
    )
    max_breach_score = max(
        (float(item.get("breach_score") or 0.0) for item in comparisons),
        default=0.0,
    )
    max_breach_delta_c = max(
        (_temperature_comparison_delta_c(item) for item in comparisons),
        default=0.0,
    )
    return {
        "method": "rolling_forecast_quantile_band",
        "detector": "rolling-forecast-quantile-band",
        "series_id": str(actual.get("series_id") or target_series.id or ""),
        "series_name": actual.get("series_name") or target_series.name,
        "actual_window": actual,
        "band": {
            "low_key": low_key,
            "high_key": high_key,
            "basis_label": basis_label,
        },
        "band_basis_label": basis_label,
        "coverage": {
            "matched_points": len(comparisons),
            "actual_points": len(actual_values),
            "reference_points": len(forecast.forecasts),
            "context_length": context_length,
            "length_mismatch": len(comparisons) != len(actual_values),
            "forecast_backend": forecast.backend,
            "forecast_model_id": forecast.model_id,
        },
        "context_length": context_length,
        "min_breach_c": min_breach_c,
        "context_windows": context_windows,
        "comparisons": comparisons,
        "segment_summaries": segment_summaries,
        "events": segments,
        "point_events": point_events,
        "anomaly_segment_count": len(segments),
        "anomaly_point_count": len(point_events),
        "max_breach_score": round(max_breach_score, 6),
        "max_breach_delta_c": round(max_breach_delta_c, 6),
        "adaptive_nan_masking": (
            forecast.raw.get("adaptive_nan_masking")
            if isinstance(forecast.raw, dict)
            else None
        ),
        "forecast_metadata": {
            "backend": forecast.backend,
            "model_id": forecast.model_id,
            "forecast_count": len(forecast.forecasts),
            "horizon": 1,
            "prep_time_s": forecast.prep_time_s,
            "forecast_time_s": forecast.forecast_time_s,
            "adaptive_nan_masking": (
                forecast.raw.get("adaptive_nan_masking")
                if isinstance(forecast.raw, dict)
                else None
            ),
        },
    }


def _temperature_band_keys(quantiles: list[float]) -> tuple[str, str]:
    values = sorted(float(value) for value in quantiles)
    return f"{values[0]:g}", f"{values[-1]:g}"


def _forecast_quantile_value(
    forecast: Any,
    key: str,
    *,
    step: int = 0,
) -> float | None:
    target_number = _quantile_number(key)
    for raw_key, values in forecast.quantiles.items():
        if raw_key == key:
            return _forecast_step_value(values, step)
        raw_number = _quantile_number(str(raw_key))
        if (
            target_number is not None
            and raw_number is not None
            and math.isclose(target_number, raw_number, abs_tol=1e-9)
        ):
            return _forecast_step_value(values, step)
    return None


def _forecast_median_value(forecast: Any, quantiles: list[float]) -> float | None:
    median = _forecast_quantile_value(forecast, "0.5")
    if median is not None:
        return median
    nearest_key = f"{min(quantiles, key=lambda value: abs(float(value) - 0.5)):g}"
    median = _forecast_quantile_value(forecast, nearest_key)
    if median is not None:
        return median
    return _forecast_step_value(forecast.point, 0)


def _forecast_step_value(values: list[float], step: int) -> float | None:
    if step >= len(values):
        return None
    value = float(values[step])
    return value if math.isfinite(value) else None


def _temperature_inference_enabled(context: dict[str, Any]) -> bool:
    raw = context.get("anomaly_inference")
    if isinstance(raw, dict):
        return raw.get("enabled", True) is not False
    return False


def _temperature_inference_options(context: dict[str, Any]) -> dict[str, Any]:
    raw = context.get("anomaly_inference")
    return raw if isinstance(raw, dict) else {}


def _temperature_inference_target_start(
    context: dict[str, Any],
    actual: dict[str, Any],
) -> int:
    options = _temperature_inference_options(context)
    raw = options.get("target_start_index")
    return int(raw) if isinstance(raw, int) and raw >= 0 else int(actual["start_index"])


def _temperature_inference_target_end(
    context: dict[str, Any],
    actual: dict[str, Any],
    target_start: int,
) -> int:
    options = _temperature_inference_options(context)
    raw = options.get("target_end_index")
    if isinstance(raw, int) and raw > target_start:
        return raw
    return target_start + len(actual["values"])


def _temperature_inference_context_length(
    req: UsecaseRequest,
    context: dict[str, Any],
) -> int:
    options = _temperature_inference_options(context)
    raw_length = options.get("context_length")
    if isinstance(raw_length, int) and raw_length > 0:
        return raw_length
    if (
        req.context.mode == "range"
        and req.context.start_index is not None
        and req.context.end_index is not None
        and req.context.end_index > req.context.start_index
    ):
        return req.context.end_index - req.context.start_index
    return max(1, min(len(series.values) for series in req.series))


def _temperature_inference_source_series(
    req: UsecaseRequest,
    context: dict[str, Any],
    actual: dict[str, Any],
) -> list[TimeSeriesIn]:
    raw_series = context.get("source_series")
    if isinstance(raw_series, list):
        parsed: list[TimeSeriesIn] = []
        for item in raw_series:
            if not isinstance(item, dict):
                continue
            try:
                parsed.append(TimeSeriesIn.model_validate(item))
            except ValueError:
                continue
        if parsed:
            return parsed

    target_start = int(actual["start_index"])
    actual_values = list(actual["values"])
    actual_timestamps = list(actual.get("timestamps") or [])
    reconstructed: list[TimeSeriesIn] = []
    for series in req.series:
        if not _temperature_series_matches_actual(series, actual):
            continue
        values = list(series.values)
        timestamps = (
            list(series.timestamps)
            if series.timestamps and len(series.timestamps) == len(values)
            else []
        )
        if len(values) == target_start:
            values = [*values, *actual_values]
            if timestamps and actual_timestamps:
                timestamps = [*timestamps, *actual_timestamps]
            else:
                timestamps = []
        elif len(values) < target_start + len(actual_values):
            continue
        reconstructed.append(
            TimeSeriesIn(
                id=series.id,
                name=series.name,
                values=values,
                timestamps=timestamps or None,
            )
        )
    return reconstructed


def _temperature_inference_target_series(
    source_series: list[TimeSeriesIn],
    actual: dict[str, Any],
) -> TimeSeriesIn | None:
    for series in source_series:
        if _temperature_series_matches_actual(series, actual):
            return series
    return None


def _temperature_series_matches_actual(
    series: TimeSeriesIn,
    actual: dict[str, Any],
) -> bool:
    target_id = str(actual.get("series_id") or "")
    target_name = str(actual.get("series_name") or "")
    if target_id:
        return str(series.id or "") == target_id
    if target_name:
        return str(series.name or "") == target_name
    return True


def _temperature_inference_overlay_actual_window(
    source_series: list[TimeSeriesIn],
    target_series: TimeSeriesIn,
    actual: dict[str, Any],
    *,
    target_start: int,
    target_end: int,
) -> list[TimeSeriesIn]:
    actual_values = list(actual["values"])
    actual_timestamps = list(actual.get("timestamps") or [])
    overlaid: list[TimeSeriesIn] = []
    for series in source_series:
        if series is not target_series:
            overlaid.append(series)
            continue
        values = list(series.values)
        if target_end > len(values):
            raise ValueError("temperature anomaly target range is outside the source series.")
        values[target_start:target_end] = actual_values
        timestamps = (
            list(series.timestamps)
            if series.timestamps and len(series.timestamps) == len(series.values)
            else []
        )
        if actual_timestamps and len(actual_timestamps) == len(actual_values):
            if timestamps:
                timestamps[target_start:target_end] = actual_timestamps
            else:
                timestamps = [""] * len(values)
                timestamps[target_start:target_end] = actual_timestamps
        overlaid.append(
            TimeSeriesIn(
                id=series.id,
                name=series.name,
                values=values,
                timestamps=timestamps or None,
            )
        )
    return overlaid


def _temperature_event_segments(events: list[UsecaseEvent]) -> list[UsecaseEvent]:
    if not events:
        return []
    ordered = sorted(events, key=lambda event: event.index)
    groups: list[list[UsecaseEvent]] = []
    for event in ordered:
        if not groups or event.index != groups[-1][-1].index + 1:
            groups.append([event])
            continue
        groups[-1].append(event)
    return [_temperature_segment_event(group) for group in groups]


def _temperature_inference_segment_summaries(
    comparisons: list[dict[str, Any]],
    coverage: dict[str, Any],
    *,
    basis_label: str = "정상 context 기준 구간",
) -> list[dict[str, Any]]:
    groups: list[list[dict[str, Any]]] = []
    for comparison in comparisons:
        if comparison.get("direction") == "normal":
            continue
        index = _coerce_int_or_none(comparison.get("index"))
        if index is None:
            continue
        last_group = groups[-1] if groups else []
        last_index = (
            _coerce_int_or_none(last_group[-1].get("index"))
            if last_group
            else None
        )
        if not last_group or last_index is None or index != last_index + 1:
            groups.append([comparison])
            continue
        last_group.append(comparison)

    if not groups:
        return []

    summaries: list[dict[str, Any]] = []
    for offset, group in enumerate(groups, start=1):
        representative = max(group, key=lambda item: float(item.get("breach_score") or 0.0))
        start = group[0]
        end = group[-1]
        directions = {str(item.get("direction") or "") for item in group}
        direction = directions.pop() if len(directions) == 1 else "mixed"
        max_breach_score = max(float(item.get("breach_score") or 0.0) for item in group)
        max_breach_delta_c = max(_temperature_comparison_delta_c(item) for item in group)
        actual_values = [
            value
            for value in (_coerce_float_or_none(item.get("actual")) for item in group)
            if value is not None
        ]
        start_index = int(start["index"])
        end_index = int(end["index"])
        start_time = str(start.get("timestamp") or "")
        end_time = str(end.get("timestamp") or "")
        duration_text = _temperature_segment_duration_text(group, comparisons)
        summaries.append(
            {
                "segment_id": f"segment_{offset}",
                "ordinal": offset,
                "start_index": start_index,
                "end_index": end_index,
                "index_range": (
                    f"step {start_index}"
                    if start_index == end_index
                    else f"step {start_index}~{end_index}"
                ),
                "start_timestamp": start_time or None,
                "end_timestamp": end_time or None,
                "time_range": _temperature_segment_time_range(start_time, end_time),
                "duration_text": duration_text,
                "point_count": len(group),
                "direction": direction,
                "severity": _temperature_breach_status(
                    max_breach_score,
                    delta_c=max_breach_delta_c,
                ),
                "severity_reason": _temperature_breach_reason(
                    max_breach_score,
                    basis_label=basis_label,
                    delta_c=max_breach_delta_c,
                    direction=direction,
                ),
                "representative": representative,
                "representative_index": representative.get("index"),
                "representative_timestamp": representative.get("timestamp") or None,
                "representative_actual": representative.get("actual"),
                "observed_min": round(min(actual_values), 6) if actual_values else None,
                "observed_max": round(max(actual_values), 6) if actual_values else None,
                "reference_low": representative.get("low"),
                "reference_high": representative.get("high"),
                "max_breach_score": round(max_breach_score, 6),
                "max_breach_delta_c": round(max_breach_delta_c, 6),
            }
        )
    return summaries


def _temperature_comparison_delta_c(comparison: dict[str, Any]) -> float:
    direction = str(comparison.get("direction") or "")
    actual = _coerce_float_or_none(comparison.get("actual"))
    low = _coerce_float_or_none(comparison.get("low"))
    high = _coerce_float_or_none(comparison.get("high"))
    if direction == "drop" and actual is not None and low is not None:
        return max(0.0, low - actual)
    if direction == "rise" and actual is not None and high is not None:
        return max(0.0, actual - high)
    return 0.0


def _temperature_segment_duration_text(
    group: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
) -> str:
    duration = _temperature_segment_duration_seconds(group, comparisons)
    if duration is None:
        return ""
    if duration <= 0:
        return "단일 시점"
    minutes = max(1, round(duration / 60))
    hours, remaining_minutes = divmod(minutes, 60)
    if hours and remaining_minutes:
        return f"{hours}시간 {remaining_minutes}분간"
    if hours:
        return f"{hours}시간 동안"
    return f"{remaining_minutes}분간"


def _temperature_segment_duration_seconds(
    group: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
) -> float | None:
    parsed = [
        parsed
        for parsed in (
            _parse_iso_naive(str(item.get("timestamp") or ""))
            for item in group
        )
        if parsed is not None
    ]
    if not parsed:
        return None
    parsed.sort()
    if len(parsed) == 1:
        return 0
    span_seconds = (parsed[-1] - parsed[0]).total_seconds()
    if span_seconds < 0:
        return None
    return span_seconds


def _temperature_segment_time_range(start_time: str, end_time: str) -> str:
    start = _short_time(start_time) if start_time else ""
    end = _short_time(end_time) if end_time else ""
    if start and end:
        return start if start == end else f"{start}~{end}"
    return start or end


def _temperature_segment_event(group: list[UsecaseEvent]) -> UsecaseEvent:
    if len(group) == 1:
        return group[0]
    representative = _representative_segment_event(group)
    start = group[0].index
    end = group[-1].index
    severity = max((event.severity for event in group), key=_severity_rank)
    value = representative.value
    time_range = _temperature_segment_time_range(
        group[0].timestamp or "",
        group[-1].timestamp or "",
    )
    segment_label = time_range or f"step {start}~{end}"
    duration = _temperature_event_group_duration_text(group)
    duration_label = f"{duration} " if duration else f"{len(group)}개 시점 "
    return UsecaseEvent(
        index=start,
        label="temperature_outlier",
        severity=severity,
        value=value,
        timestamp=group[0].timestamp,
        time_range=time_range or None,
        source="detected",
        description=(
            f"연속 이탈 구간 {segment_label}에서 {duration_label}"
            f"탐지 기준 밖으로 벗어났습니다. 대표 시점: {representative.description}"
        ),
        severity_reason=(
            "연속 구간 안에서 가장 높은 판정이 "
            f"{_status_reason_label(severity)}이라 구간도 같은 상태로 표시합니다."
        ),
    )


def _temperature_event_group_duration_text(group: list[UsecaseEvent]) -> str:
    pseudo_comparisons = [
        {"index": event.index, "timestamp": event.timestamp}
        for event in group
    ]
    pseudo_group = list(pseudo_comparisons)
    return _temperature_segment_duration_text(pseudo_group, pseudo_comparisons)


def _representative_segment_event(group: list[UsecaseEvent]) -> UsecaseEvent:
    return max(
        enumerate(group),
        key=lambda item: (_severity_rank(item[1].severity), -item[0]),
    )[1]


def _severity_rank(severity: str) -> int:
    return {
        "info": 0,
        "ok": 1,
        "warning": 2,
        "critical": 3,
    }.get(severity, 0)


def _status_reason_label(status: str) -> str:
    return {
        "critical": "위험",
        "warning": "주의",
        "ok": "정상",
        "info": "참고",
    }.get(status, status)


def _status_reason_action_label(status: str) -> str:
    return {
        "critical": "위험으로",
        "warning": "주의로",
        "ok": "정상으로",
        "info": "참고로",
    }.get(status, f"{status}로")


def _temperature_actual_window(context: dict[str, Any]) -> dict[str, Any] | None:
    raw = context.get("actual_window")
    if not isinstance(raw, dict):
        return None
    values_raw = raw.get("values")
    if not isinstance(values_raw, list) or not values_raw:
        return None
    values: list[float] = []
    for value in values_raw:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        values.append(number)
    timestamps_raw = raw.get("timestamps")
    timestamps = (
        [item for item in timestamps_raw if isinstance(item, str)]
        if isinstance(timestamps_raw, list)
        else []
    )
    if timestamps and len(timestamps) != len(values):
        timestamps = []
    start_index = _coerce_int_or_none(raw.get("start_index")) or 0
    return {
        "series_id": str(raw.get("series_id") or ""),
        "series_name": raw.get("series_name") if isinstance(raw.get("series_name"), str) else "",
        "start_index": max(0, start_index),
        "values": values,
        "timestamps": timestamps,
    }


def _temperature_response_events(
    context_events: list[UsecaseEvent],
    anomaly_events: list[UsecaseEvent],
    *,
    limit: int = 8,
) -> list[UsecaseEvent]:
    if limit <= 0:
        return []
    anomaly_limit = min(len(anomaly_events), limit)
    selected_anomalies = anomaly_events[:anomaly_limit]
    remaining = max(0, limit - len(selected_anomalies))
    return [*selected_anomalies, *context_events[:remaining]]


def _quantile_number(key: str) -> float | None:
    text = str(key).strip().lower()
    for prefix in ("q", "quantile_"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
    try:
        value = float(text)
    except ValueError:
        return None
    return value if 0 < value < 1 else None


def _quantile_label(key: str) -> str:
    text = str(key).strip()
    return text if text.lower().startswith("q") else f"q{text}"


def _prediction_interval_percent(low_key: str, high_key: str) -> float | None:
    low = _quantile_number(low_key)
    high = _quantile_number(high_key)
    if low is None or high is None or high <= low:
        return None
    return (high - low) * 100


def _format_interval_percent(value: float) -> str:
    rounded = round(value)
    if math.isclose(value, rounded, abs_tol=0.05):
        return str(rounded)
    return f"{value:.1f}".rstrip("0").rstrip(".")


def _prediction_interval_label(
    low_key: str,
    high_key: str,
    *,
    include_quantiles: bool = False,
    basis_label: str = "정상 context 구간",
) -> str:
    quantile_label = f"{_quantile_label(low_key)}~{_quantile_label(high_key)}"
    percent = _prediction_interval_percent(low_key, high_key)
    if percent is None:
        return f"{quantile_label} {basis_label}"
    label = f"{_format_interval_percent(percent)}% {basis_label}"
    return f"{label}({quantile_label})" if include_quantiles else label


def _temperature_band_basis_label(assessment: dict[str, Any]) -> str:
    band = assessment.get("band") if isinstance(assessment.get("band"), dict) else {}
    raw = assessment.get("band_basis_label") or band.get("basis_label")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    if assessment.get("method") == "rolling_forecast_quantile_band":
        return "TSFM 예측 구간"
    return "정상 context 구간"


def _temperature_inference_event_description(
    comparison: dict[str, Any],
    low_key: str,
    high_key: str,
    *,
    basis_label: str = "정상 context 구간",
) -> str:
    timestamp = str(comparison.get("timestamp") or "")
    prefix = f"{timestamp} " if timestamp else f"step {comparison['index']} "
    direction = "하락" if comparison["direction"] == "drop" else "상승"
    interval_label = _prediction_interval_label(
        low_key,
        high_key,
        include_quantiles=True,
        basis_label=basis_label,
    )
    return (
        f"{prefix}실측 {comparison['actual']:.1f}°C가 {interval_label} "
        f"({comparison['low']:.1f}~{comparison['high']:.1f}°C) "
        f"밖으로 벗어난 {direction} 이상온도입니다."
    )


def _temperature_inference_description(
    series: TimeSeriesIn,
    events: list[UsecaseEvent],
    context: dict[str, Any],
    assessment: dict[str, Any],
) -> str:
    window = assessment["actual_window"]
    timestamps = window.get("timestamps") or []
    start_label = _short_time(timestamps[0]) if timestamps else f"step {window['start_index']}"
    end_index = window["start_index"] + len(window["values"]) - 1
    end_label = _short_time(timestamps[-1]) if timestamps else f"step {end_index}"
    band = assessment["band"]
    source_label = _temperature_context_source_label(context)
    event_summary = _primary_context_event_summary(context)
    pieces = []
    if source_label:
        pieces.append(source_label)
    basis_label = _temperature_band_basis_label(assessment)
    interval_label = _prediction_interval_label(
        band["low_key"],
        band["high_key"],
        include_quantiles=True,
        basis_label=basis_label,
    )
    if assessment.get("method") == "rolling_forecast_quantile_band":
        pieces.append(
            f"고정 크기 context를 rolling 1-step forecast로 계산한 "
            f"{interval_label}와 "
            f"{start_label}~{end_label} 실측을 비교했습니다"
        )
    else:
        pieces.append(
            f"고정 크기 sliding context로 계산한 "
            f"{interval_label}와 "
            f"{start_label}~{end_label} 실측을 비교했습니다"
        )
    if event_summary:
        pieces.append(event_summary)
    if events:
        first = events[0]
        point_count = int(assessment.get("anomaly_point_count") or len(events))
        count_text = _temperature_segment_count_text(
            len(events),
            point_count,
            assessment.get("segment_summaries", []),
        )
        representative_label = (
            _short_time(first.timestamp)
            if first.timestamp
            else f"step {first.index}"
        )
        description = (
            f"{', '.join(pieces)}. {_series_label(series, 'temperature')}의 "
            f"{count_text}이 {basis_label} 밖으로 벗어났고, 대표 시점은 "
            f"{representative_label}의 {first.value:.1f}°C입니다."
        )
        if event_summary:
            description += " 입력 이벤트와 온도 이탈의 시간 관계를 원인 후보로 제시합니다."
        return description
    return (
        f"{', '.join(pieces)}. {_series_label(series, 'temperature')} 실측은 "
        f"{basis_label} 안에 있어 현재 이상온도 후보는 없습니다."
    )


def _temperature_inference_metrics(
    assessment: dict[str, Any],
    status: str,
) -> list[UsecaseMetric]:
    band = assessment["band"]
    comparisons = assessment["comparisons"]
    window = assessment["actual_window"]
    timestamps = window.get("timestamps") or []
    range_label = (
        f"{_short_time(timestamps[0])}~{_short_time(timestamps[-1])}"
        if timestamps
        else f"idx {window['start_index']}-{window['start_index'] + len(window['values']) - 1}"
    )
    anomaly_comparisons = [item for item in comparisons if item.get("direction") != "normal"]
    reference_comparisons = anomaly_comparisons or comparisons
    observed_values = [
        value
        for value in (
            _coerce_float_or_none(item.get("actual"))
            for item in reference_comparisons
        )
        if value is not None
    ]
    low_values = [
        value
        for value in (_coerce_float_or_none(item.get("low")) for item in reference_comparisons)
        if value is not None
    ]
    high_values = [
        value
        for value in (_coerce_float_or_none(item.get("high")) for item in reference_comparisons)
        if value is not None
    ]
    point_count = int(assessment.get("anomaly_point_count") or 0)
    segment_count = int(assessment.get("anomaly_segment_count") or 0)
    observed_label = "관측 온도" if point_count == 1 else "관측 온도 범위"
    basis_label = _temperature_band_basis_label(assessment)
    reference_label = (
        "예측 band 범위"
        if assessment.get("method") == "rolling_forecast_quantile_band"
        else "context 기준 범위"
    )
    band_label = _prediction_interval_label(
        band["low_key"],
        band["high_key"],
        basis_label=basis_label,
    )
    band_reason_label = _prediction_interval_label(
        band["low_key"],
        band["high_key"],
        include_quantiles=True,
        basis_label=basis_label,
    )
    max_breach_delta_c = float(assessment.get("max_breach_delta_c") or 0.0)
    return [
        _metric(
            "판정 기준",
            f"{band_label} 밖",
            status_reason=_temperature_metric_status_reason(
                "판정 기준",
                band_label=band_reason_label,
                basis_label=basis_label,
            ),
        ),
        _metric(
            "탐지 수행 구간",
            range_label,
            status_reason=_temperature_metric_status_reason(
                "탐지 수행 구간",
                range_label=range_label,
                basis_label=basis_label,
            ),
        ),
        _metric(
            observed_label,
            _temperature_celsius_range_text(observed_values),
            unit="°C",
            status=status,
            status_reason=_temperature_metric_status_reason(
                observed_label,
                status=status,
                basis_label=basis_label,
                point_count=point_count,
            ),
        ),
        _metric(
            reference_label,
            _temperature_celsius_interval_text(low_values, high_values),
            unit="°C",
            status_reason=_temperature_metric_status_reason(
                reference_label,
                basis_label=basis_label,
            ),
        ),
        _metric(
            "최대 기준 이탈 온도",
            f"{max_breach_delta_c:.1f}",
            unit="°C",
            status=status,
            status_reason=_temperature_metric_status_reason(
                "최대 기준 이탈 온도",
                max_breach_delta_c=max_breach_delta_c,
                basis_label=basis_label,
            ),
        ),
        _metric(
            "어노멀리 구간",
            _temperature_segment_count_text(
                segment_count,
                point_count,
                assessment.get("segment_summaries", []),
            ),
            status=status,
            status_reason=_temperature_metric_status_reason(
                "어노멀리 구간",
                segment_count=segment_count,
                point_count=point_count,
            ),
        ),
    ]


def _temperature_inference_context_metrics(context: dict[str, Any]) -> list[UsecaseMetric]:
    if not context:
        return []
    metrics: list[UsecaseMetric] = []
    context_event = _primary_context_event(context)
    if context_event:
        label = _context_event_label(context_event)
        timestamp = _short_time(_nested_str(context_event, ("timestamp",)) or "")
        value = f"{label} {timestamp}".strip()
        metrics.append(
            _metric(
                "주요 입력 이벤트",
                value,
                status="info",
                status_reason=_temperature_input_context_reason(),
            )
        )
    return metrics


def _temperature_inference_raw(assessment: dict[str, Any] | None) -> dict[str, Any] | None:
    if assessment is None:
        return None
    return {
        "method": assessment["method"],
        "series_id": assessment["series_id"],
        "series_name": assessment["series_name"],
        "actual_window": assessment["actual_window"],
        "band": assessment["band"],
        "coverage": assessment["coverage"],
        "context_length": assessment.get("context_length"),
        "min_breach_c": assessment.get("min_breach_c"),
        "context_windows": assessment.get("context_windows", []),
        "comparisons": assessment["comparisons"],
        "segment_summaries": assessment.get("segment_summaries", []),
        "anomaly_segment_count": assessment.get("anomaly_segment_count", 0),
        "anomaly_point_count": assessment.get("anomaly_point_count", 0),
        "segments": [_usecase_event_raw(event) for event in assessment.get("events", [])],
        "point_events": [
            _usecase_event_raw(event)
            for event in assessment.get("point_events", [])
        ],
        "max_breach_score": assessment["max_breach_score"],
        "max_breach_delta_c": assessment.get("max_breach_delta_c"),
        "adaptive_nan_masking": assessment.get("adaptive_nan_masking"),
        "band_basis_label": assessment.get("band_basis_label"),
        "forecast_metadata": assessment.get("forecast_metadata"),
    }


def _temperature_segment_count_text(
    segment_count: int,
    point_count: int,
    segment_summaries: list[dict[str, Any]] | None = None,
) -> str:
    duration_texts = [
        str(item.get("duration_text") or "").strip()
        for item in (segment_summaries or [])[:segment_count]
        if str(item.get("duration_text") or "").strip()
    ]
    if duration_texts and len(duration_texts) == segment_count:
        if segment_count == 1:
            return f"1개 구간 ({duration_texts[0]})"
        durations = ", ".join(
            f"{index}구간 {duration}"
            for index, duration in enumerate(duration_texts, start=1)
        )
        return f"{segment_count}개 구간 ({durations})"
    if segment_count == point_count:
        return f"{segment_count}개 구간"
    if segment_count == 1:
        return f"1개 구간 ({point_count}개 시점)"
    return f"{segment_count}개 구간 ({point_count}개 시점)"


def _temperature_celsius_range_text(values: list[float]) -> str:
    if not values:
        return "없음"
    low = min(values)
    high = max(values)
    if abs(low - high) < 1e-9:
        return f"{low:.1f}"
    return f"{low:.1f}~{high:.1f}"


def _temperature_celsius_interval_text(low_values: list[float], high_values: list[float]) -> str:
    if not low_values or not high_values:
        return "없음"
    return f"{min(low_values):.1f}~{max(high_values):.1f}"


def _usecase_event_raw(event: UsecaseEvent) -> dict[str, Any]:
    return event.model_dump()


def _temperature_anomaly_event_description(
    series: TimeSeriesIn,
    index: int,
    value: float,
    median: float,
    context: dict[str, Any],
) -> str:
    timestamp = _timestamp_at(series, index)
    expected = _expected_range(context)
    prefix = f"{timestamp} " if timestamp else f"step {index} "
    if expected:
        low, _mid, high = expected
        direction = "하락" if value < low else "상승" if value > high else "이탈"
        return (
            f"{prefix}관측값 {value:.1f}°C가 context 기준 범위 {low:.1f}~{high:.1f}°C를 "
            f"벗어난 {direction} 이상온도입니다."
        )
    return f"{prefix}값이 기준 중앙값 {median:.1f}°C 대비 크게 벗어났습니다."


def _temperature_context_description(
    series: TimeSeriesIn,
    events: list[UsecaseEvent],
    context: dict[str, Any],
) -> str:
    observed = _nested_float(context, ("observed", "value"))
    expected = _expected_range(context)
    direction = _temperature_direction(context, observed, expected)
    peak = _temperature_representative_event(events, direction)
    observed_time = _nested_str(context, ("observed", "timestamp")) or _timestamp_at(
        series,
        peak.index,
    )
    event_summary = _primary_context_event_summary(context)
    source_label = _temperature_context_source_label(context)
    pieces = []
    if source_label:
        pieces.append(source_label)
    if event_summary:
        pieces.append(event_summary)
    if observed is None:
        observed = peak.value
    range_text = (
        f"context 기준 범위 {expected[0]:.1f}~{expected[2]:.1f}°C"
        if expected
        else "기준 분포"
    )
    verb = {
        "drop": "내려가",
        "rise": "올라가",
    }.get(direction, "관측되어")
    observed_phrase = (
        f"{observed:.1f}°C까지 {verb}"
        if direction in {"drop", "rise"}
        else f"{observed:.1f}°C로 {verb}"
    )
    description = (
        f"{', '.join(pieces)} {_series_label(series, 'temperature')}가 {observed_time}에 "
        f"{observed_phrase} {range_text}를 벗어났습니다."
    )
    if event_summary:
        description += " 입력 이벤트와 온도 이탈의 시간 관계를 원인 후보로 제시합니다."
    else:
        description += (
            " 컨텍스트 이벤트와 context 기준 범위 이탈을 함께 확인해 원인 후보를 좁혀야 합니다."
        )
    return description.strip()


def _temperature_context_source_label(context: dict[str, Any]) -> str:
    source = _nested_str(context, ("source", "sample_id")) or _nested_str(
        context,
        ("canonical_sample_id",),
    )
    if not source:
        return ""
    dataset = _nested_str(context, ("source", "dataset"))
    if dataset == "synthetic_corpus":
        return f"합성 코퍼스 `{source}` 기준"
    file_name = _nested_str(context, ("source", "file"))
    if file_name:
        return f"{file_name} `{source}` 기준"
    if dataset:
        return f"{dataset} `{source}` 기준"
    return f"`{source}` 기준"


def _temperature_context_metrics(context: dict[str, Any]) -> list[UsecaseMetric]:
    if not context:
        return []
    metrics: list[UsecaseMetric] = []
    observed = _nested_float(context, ("observed", "value"))
    observed_time = _nested_str(context, ("observed", "timestamp"))
    if observed is not None:
        value = f"{observed:.1f}"
        if observed_time:
            value = f"{value} @ {_short_time(observed_time)}"
        metrics.append(
            _metric(
                "관측 온도",
                value,
                unit="°C",
                status="critical",
                status_reason=(
                    "context에서 제공된 대표 관측 온도이며 context 기준 범위 밖 "
                    "이상 시점으로 표시합니다."
                ),
            )
        )
    expected = _expected_range(context)
    if expected:
        low, mid, high = expected
        metrics.append(
            _metric(
                "context 기준 범위",
                f"{low:.1f}~{high:.1f} / 중앙 {mid:.1f}",
                unit="°C",
                status_reason="context에서 제공된 정상 기준 범위입니다.",
            )
        )
    context_event = _primary_context_event(context)
    if context_event:
        label = _context_event_label(context_event)
        timestamp = _short_time(_nested_str(context_event, ("timestamp",)) or "")
        value = f"{label} {timestamp}".strip()
        metrics.append(
            _metric(
                "주요 입력 이벤트",
                value,
                status="info",
                status_reason=_temperature_input_context_reason(),
            )
        )
    return metrics


def _temperature_context_events(
    context: dict[str, Any],
    series: TimeSeriesIn,
) -> list[UsecaseEvent]:
    raw_events = context.get("events")
    if not isinstance(raw_events, list):
        return []
    events: list[UsecaseEvent] = []
    for raw in raw_events:
        if not isinstance(raw, dict):
            continue
        timestamp = _nested_str(raw, ("timestamp",))
        event_type = _nested_str(raw, ("type",)) or "context_event"
        display_label = _context_event_label(raw)
        if not display_label:
            continue
        index = _temperature_context_event_index(context, series, timestamp)
        events.append(
            UsecaseEvent(
                index=index,
                label=event_type,
                display_label=display_label,
                severity="info",
                value=None,
                timestamp=timestamp or None,
                source="input_context",
                description=_context_event_description(raw),
                severity_reason=_temperature_input_context_reason(),
            )
        )
    return events


def _temperature_context_event_index(
    context: dict[str, Any],
    series: TimeSeriesIn,
    timestamp: str,
) -> int:
    actual = _temperature_actual_window(context)
    if actual and timestamp:
        actual_index = _nearest_timestamp_index_or_none(actual["timestamps"], timestamp)
        if actual_index is not None:
            return int(actual["start_index"]) + actual_index
    return _nearest_timestamp_index(series.timestamps or [], timestamp) if timestamp else 0


def _context_event_description(event: dict[str, Any]) -> str:
    label = _context_event_label(event)
    timestamp = _nested_str(event, ("timestamp",))
    detail = _nested_str(event, ("description",))
    parts = [part for part in [label, _short_time(timestamp or ""), detail] if part]
    return " · ".join(parts)


def _primary_context_event_summary(context: dict[str, Any]) -> str:
    event = _primary_context_event(context)
    if not event:
        return ""
    label = _context_event_label(event)
    timestamp = _short_time(_nested_str(event, ("timestamp",)) or "")
    return f"{timestamp} {label} 이후".strip()


def _primary_context_event(context: dict[str, Any]) -> dict[str, Any] | None:
    raw_events = context.get("events")
    if not isinstance(raw_events, list):
        return None
    for raw in raw_events:
        if isinstance(raw, dict) and _context_event_label(raw):
            return raw
    return None


def _context_event_label(event: dict[str, Any]) -> str:
    event_text = _nested_str(event, ("event",))
    if event_text:
        return event_text
    label = _nested_str(event, ("label",))
    if label:
        base_label = label
    else:
        base_label = _context_event_type_label(_nested_str(event, ("type",)) or "context_event")
    description = _nested_str(event, ("description",))
    if description and base_label and base_label in description:
        return description
    if description and description not in base_label:
        return f"{base_label} {description}".strip()
    return base_label


def _context_event_type_label(event_type: str) -> str:
    if event_type == "context_event":
        return ""
    return {
        "aircon_on": "에어컨 가동",
        "ac_on": "에어컨 가동",
        "appliance_heat": "가전 동작 또는 발열",
        "cooking_heat": "조리 또는 열원 사용",
        "cooling_off": "에어컨 냉방 종료",
        "cooling_on": "에어컨 냉방 시작",
        "door_closed": "현관 또는 방문 닫힘",
        "door_open": "현관 또는 방문 열림",
        "heating_off": "난방 종료",
        "heating_on": "난방 시작",
        "hvac_on": "HVAC 가동",
        "occupancy_enter": "귀가 또는 재실 시작",
        "occupancy_leave": "외출 또는 부재 시작",
        "refrigerator_event": "냉장고 이벤트",
        "sensor_check": "온도 센서 점검",
        "sensor_moved": "온도 센서 위치 변경",
        "window_open": "거실 창문 열림",
        "window_closed": "거실 창문 닫힘",
    }.get(event_type, event_type)


def _series_timestamp(series: TimeSeriesIn, index: int) -> str | None:
    if not series.timestamps or index < 0 or index >= len(series.timestamps):
        return None
    return series.timestamps[index]


def _expected_range(context: dict[str, Any]) -> tuple[float, float, float] | None:
    low = _nested_float(context, ("expected_range", "low"))
    mid = _nested_float(context, ("expected_range", "median"))
    high = _nested_float(context, ("expected_range", "high"))
    if low is None or mid is None or high is None:
        return None
    return low, mid, high


def _temperature_context_outlier(
    series: TimeSeriesIn,
    index: int,
    value: float,
    context: dict[str, Any],
) -> bool:
    expected = _expected_range(context)
    if not expected:
        return False
    anchor_index = _temperature_context_anchor_index(series, context)
    if anchor_index is None or index != anchor_index:
        return False
    low, _mid, high = expected
    return value < low or value > high


def _temperature_context_anchor_index(
    series: TimeSeriesIn,
    context: dict[str, Any],
) -> int | None:
    observed_value = _nested_float(context, ("observed", "value"))
    observed_timestamp = _nested_str(context, ("observed", "timestamp"))
    if observed_timestamp:
        anchor_index = _nearest_timestamp_index_or_none(
            series.timestamps or [],
            observed_timestamp,
        )
        if anchor_index is not None:
            return anchor_index
    if observed_value is None:
        return None
    best_index = 0
    best_distance: float | None = None
    for index, value in enumerate(series.values):
        distance = abs(value - observed_value)
        if best_distance is None or distance < best_distance:
            best_index = index
            best_distance = distance
    return best_index


def _temperature_direction(
    context: dict[str, Any],
    observed: float | None,
    expected: tuple[float, float, float] | None,
) -> str:
    raw_direction = _nested_str(context, ("observed", "direction")).lower()
    if raw_direction in {"drop", "fall", "low", "below"}:
        return "drop"
    if raw_direction in {"rise", "spike", "high", "above"}:
        return "rise"
    if observed is not None and expected:
        low, _mid, high = expected
        if observed < low:
            return "drop"
        if observed > high:
            return "rise"
    return "outlier"


def _temperature_representative_event(
    events: list[UsecaseEvent],
    direction: str,
) -> UsecaseEvent:
    if direction == "drop":
        return min(events, key=lambda event: event.value if event.value is not None else math.inf)
    if direction == "rise":
        return max(
            events,
            key=lambda event: event.value if event.value is not None else -math.inf,
        )
    return events[0]


def _timestamp_at(series: TimeSeriesIn, index: int) -> str:
    if not series.timestamps or index < 0 or index >= len(series.timestamps):
        return ""
    return series.timestamps[index]


def _short_time(timestamp: str) -> str:
    if "T" not in timestamp:
        return timestamp
    return timestamp.split("T", 1)[1][:5]


def _nearest_timestamp_index(timestamps: list[str], target: str | None) -> int:
    return _nearest_timestamp_index_or_none(timestamps, target) or 0


def _nearest_timestamp_index_or_none(
    timestamps: list[str],
    target: str | None,
) -> int | None:
    if not timestamps or not target:
        return None
    parsed_target = _parse_iso_naive(target)
    if parsed_target is None:
        for index, timestamp in enumerate(timestamps):
            if timestamp.startswith(target[:16]):
                return index
        return None
    best_index: int | None = None
    best_distance: float | None = None
    for index, timestamp in enumerate(timestamps):
        parsed = _parse_iso_naive(timestamp)
        if parsed is None:
            continue
        distance = abs((parsed - parsed_target).total_seconds())
        if best_distance is None or distance < best_distance:
            best_index = index
            best_distance = distance
    return best_index


def _parse_iso_naive(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.replace(tzinfo=None)


def _coerce_int_or_none(value: Any) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number


def _coerce_float_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _nested_float(raw: dict[str, Any], path: tuple[str, ...]) -> float | None:
    value: Any = raw
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _nested_str(raw: dict[str, Any], path: tuple[str, ...]) -> str:
    value: Any = raw
    for key in path:
        if not isinstance(value, dict):
            return ""
        value = value.get(key)
    return value if isinstance(value, str) else ""
