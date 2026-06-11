"""FastAPI application factory and CLI entry point."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import anyio
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware

from .backends import BackendLoadError, ModelManager
from .config import Settings, settings_from_args
from .llm import LlmManager, apply_llm_description, response_with_llm_result
from .occupancy_inference import run_occupancy_sensors, run_occupancy_upload
from .occupancy_usecase import run_occupancy_usecase, run_occupancy_usecase_stream
from .schemas import (
    ForecastContext,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    InfoResponse,
    ModelsResponse,
    OccupancyInferenceResponse,
    OccupancySensorsResponse,
    OccupancyUsecaseRequest,
    ParseFileResponse,
    SwitchRequest,
    SwitchResponse,
    TemperatureAnomalyInferenceRequest,
    TemperatureAnomalyInferenceResponse,
    TemperatureAnomalySegmentDescriptionRequest,
    TemperatureAnomalySegmentDescriptionResponse,
    TemperatureAnomalyUsecaseRequest,
    UsecaseRequest,
    UsecaseResponse,
    UsecasesResponse,
)
from .sessions import Session, SessionManager
from .temperature_inference import run_temperature_anomaly_inference
from .temperature_prompt import (
    _compact_occupancy_context,
    _occupancy_attention_text,
    _occupancy_state_text,
)
from .ts_parsing import FileParseError, parse_occupancy_upload, parse_upload
from .usecases import (
    forecast_request_for_usecase,
    list_usecases,
    run_temperature_anomaly_usecase,
    run_usecase,
    temperature_anomaly_forecast_comparison,
    temperature_anomaly_forecast_request,
    usecase_exists,
    usecase_requires_forecast,
    usecase_uses_llm_description,
)

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
SESSION_COOKIE = "tsfm_session"

# Single-concurrency for LIVE occupancy decodes on the shared GPU. An asyncio lock (not a
# threading one) so waiters AWAIT the event loop rather than block AnyIO worker threads -> no
# threadpool deadlock. It also gives single-flight: a 2nd same-(mode,combo) request acquires after
# the 1st cached, so it is a cache hit. REPLAY never takes it. (3.10+ binds the lock lazily.)
_LIVE_DECODE_LOCK = asyncio.Lock()


class SessionCookieMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        if getattr(request.state, "_session_created", False):
            session: Session = request.state._session
            response.set_cookie(
                key=SESSION_COOKIE,
                value=session.id,
                httponly=True,
                samesite="lax",
            )
        return response


def _manager(request: Request) -> ModelManager:
    manager: ModelManager | None = getattr(request.app.state, "model_manager", None)
    if manager is None:
        raise HTTPException(503, "Model manager not initialized")
    return manager


def _llm_manager(request: Request) -> LlmManager:
    manager: LlmManager | None = getattr(request.app.state, "llm_manager", None)
    if manager is None:
        raise HTTPException(503, "LLM manager not initialized")
    return manager


def _release_forecast_backend_before_llm(request: Request, model_id: str) -> None:
    try:
        released = _manager(request).release_for_llm(model_id)
    except Exception:
        logger.warning("Failed to release forecast backend before LLM load.", exc_info=True)
        return
    if released:
        logger.info("Released forecast backend %s before LLM load.", model_id)


def _get_session(request: Request) -> Session:
    if hasattr(request.state, "_session"):
        return request.state._session
    session_mgr: SessionManager | None = getattr(request.app.state, "session_mgr", None)
    if session_mgr is None:
        raise HTTPException(500, "Session manager not initialized")
    cookie_value = request.cookies.get(SESSION_COOKIE)
    session, created = session_mgr.get_or_create(cookie_value)
    request.state._session = session
    request.state._session_created = created
    return session


def _json_stream_event(event: str, **payload: object) -> str:
    return json.dumps({"event": event, **payload}, ensure_ascii=False) + "\n"


def _model_payload(value: object) -> object:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")  # type: ignore[no-any-return, attr-defined]
    return value


def _forecast_for_usecase(
    manager: ModelManager,
    *,
    model_id: str,
    body: UsecaseRequest,
) -> ForecastResponse | None:
    forecast_req = forecast_request_for_usecase(body, model_id)
    return manager.forecast(model_id, forecast_req)


def _forecast_for_temperature_anomaly_usecase(
    manager: ModelManager,
    *,
    model_id: str,
    body: TemperatureAnomalyUsecaseRequest,
) -> ForecastResponse:
    if _temperature_adaptive_nan_masking_enabled(body):
        return _forecast_for_temperature_anomaly_usecase_adaptive(
            manager,
            model_id=model_id,
            body=body,
        )
    forecast_req = temperature_anomaly_forecast_request(body, model_id)
    response = manager.forecast(model_id, forecast_req)
    raw = dict(response.raw or {})
    raw["adaptive_nan_masking"] = {"enabled": False}
    return response.model_copy(update={"raw": raw})


def _temperature_adaptive_nan_masking_enabled(
    body: TemperatureAnomalyUsecaseRequest,
) -> bool:
    options = body.model_options.get("temperature_anomaly")
    if isinstance(options, dict) and options.get("adaptive_nan_masking") is False:
        return False
    context_options = body.temperature_context.get("adaptive_nan_masking")
    if isinstance(context_options, dict) and context_options.get("enabled") is False:
        return False
    return True


def _forecast_for_temperature_anomaly_usecase_adaptive(
    manager: ModelManager,
    *,
    model_id: str,
    body: TemperatureAnomalyUsecaseRequest,
) -> ForecastResponse:
    responses: list[ForecastResponse] = []
    masked_indexes: set[int] = set()
    mask_records: list[dict[str, object]] = []
    for target_index in range(body.target_start_index, body.target_end_index):
        masked_context_indexes = [
            index
            for index in sorted(masked_indexes)
            if target_index - body.context_length <= index < target_index
        ]
        forecast_req = temperature_anomaly_forecast_request(
            body,
            model_id,
            target_indexes=[target_index],
            masked_indexes=masked_indexes,
        )
        response = manager.forecast(model_id, forecast_req)
        responses.append(response)
        comparison = temperature_anomaly_forecast_comparison(
            body,
            response,
            target_index=target_index,
        )
        is_anomaly = comparison["direction"] != "normal"
        if is_anomaly:
            masked_indexes.add(target_index)
        mask_records.append(
            {
                "target_index": target_index,
                "forecast_series_id": comparison["forecast_series_id"],
                "masked_context_indexes": masked_context_indexes,
                "masked_context_count": len(masked_context_indexes),
                "masked_after_forecast": is_anomaly,
                "direction": comparison["direction"],
                "breach_delta_c": round(float(comparison["breach_delta_c"]), 6),
            }
        )
    return _merge_temperature_adaptive_forecasts(
        body,
        responses,
        mask_records=mask_records,
        masked_indexes=masked_indexes,
    )


def _temperature_forecast_progress_message(
    *,
    current: int,
    total: int,
    target_index: int | None = None,
    masked_count: int = 0,
    running: bool = False,
) -> str:
    percent = int(round((current / total) * 100)) if total else 100
    if running and target_index is not None:
        base = f"이상 탐지 진행 중 {current + 1}/{total} · {percent}%"
    else:
        base = f"이상 탐지 진행 중 {current}/{total} · {percent}%"
    if masked_count:
        return f"{base} · 마스킹 {masked_count}개"
    return base


def _iter_temperature_anomaly_forecast_progress_events(
    manager: ModelManager,
    *,
    model_id: str,
    body: TemperatureAnomalyUsecaseRequest,
):
    if not _temperature_adaptive_nan_masking_enabled(body):
        yield _json_stream_event(
            "forecast_progress",
            current=0,
            total=1,
            percent=0,
            message="이상 탐지 실행 중",
        )
        forecast = _forecast_for_temperature_anomaly_usecase(manager, model_id=model_id, body=body)
        yield _json_stream_event(
            "forecast_progress",
            current=1,
            total=1,
            percent=100,
            message="이상 탐지 완료",
        )
        return forecast

    total = body.target_end_index - body.target_start_index
    responses: list[ForecastResponse] = []
    masked_indexes: set[int] = set()
    mask_records: list[dict[str, object]] = []
    for current, target_index in enumerate(
        range(body.target_start_index, body.target_end_index),
        start=1,
    ):
        masked_context_indexes = [
            index
            for index in sorted(masked_indexes)
            if target_index - body.context_length <= index < target_index
        ]
        yield _json_stream_event(
            "forecast_progress",
            current=current - 1,
            total=total,
            percent=int(round(((current - 1) / total) * 100)) if total else 100,
            target_index=target_index,
            masked_context_count=len(masked_context_indexes),
            message=_temperature_forecast_progress_message(
                current=current - 1,
                total=total,
                target_index=target_index,
                masked_count=len(masked_context_indexes),
                running=True,
            ),
        )
        forecast_req = temperature_anomaly_forecast_request(
            body,
            model_id,
            target_indexes=[target_index],
            masked_indexes=masked_indexes,
        )
        response = manager.forecast(model_id, forecast_req)
        responses.append(response)
        comparison = temperature_anomaly_forecast_comparison(
            body,
            response,
            target_index=target_index,
        )
        is_anomaly = comparison["direction"] != "normal"
        if is_anomaly:
            masked_indexes.add(target_index)
        mask_records.append(
            {
                "target_index": target_index,
                "forecast_series_id": comparison["forecast_series_id"],
                "masked_context_indexes": masked_context_indexes,
                "masked_context_count": len(masked_context_indexes),
                "masked_after_forecast": is_anomaly,
                "direction": comparison["direction"],
                "breach_delta_c": round(float(comparison["breach_delta_c"]), 6),
            }
        )
        yield _json_stream_event(
            "forecast_progress",
            current=current,
            total=total,
            percent=int(round((current / total) * 100)) if total else 100,
            target_index=target_index,
            masked_context_count=len(masked_context_indexes),
            masked_point_count=len(masked_indexes),
            anomaly=is_anomaly,
            message=_temperature_forecast_progress_message(
                current=current,
                total=total,
                target_index=target_index,
                masked_count=len(masked_indexes),
            ),
        )
    return _merge_temperature_adaptive_forecasts(
        body,
        responses,
        mask_records=mask_records,
        masked_indexes=masked_indexes,
    )


def _merge_temperature_adaptive_forecasts(
    body: TemperatureAnomalyUsecaseRequest,
    responses: list[ForecastResponse],
    *,
    mask_records: list[dict[str, object]],
    masked_indexes: set[int],
) -> ForecastResponse:
    if not responses:
        raise ValueError("temperature anomaly target range must not be empty.")
    first = responses[0]
    original_lengths: dict[str, int] = {}
    for response in responses:
        if response.context:
            original_lengths.update(response.context.original_lengths)
    raw = dict(first.raw or {})
    raw["adaptive_nan_masking"] = {
        "enabled": True,
        "policy": "mask_detected_anomaly_points_in_later_context",
        "masked_indexes": sorted(masked_indexes),
        "masked_point_count": len(masked_indexes),
        "records": mask_records,
    }
    return ForecastResponse(
        forecasts=[
            forecast
            for response in responses
            for forecast in response.forecasts
        ],
        input_echo=[
            echo
            for response in responses
            for echo in response.input_echo
        ],
        backend=first.backend,
        model_id=first.model_id,
        prep_time_s=sum(response.prep_time_s for response in responses),
        forecast_time_s=sum(response.forecast_time_s for response in responses),
        context=ForecastContext(
            mode="range",
            start_index=0,
            end_index=body.context_length,
            original_lengths=original_lengths,
        ),
        raw=raw,
    )


def _forecast_defaults(settings: Settings) -> dict[str, object]:
    return {
        "horizon": settings.forecast.horizon,
        "quantiles": list(settings.forecast.quantiles),
        "max_horizon": settings.forecast.max_horizon,
        "initial_demo": settings.ui.initial_demo,
        "llm": {
            "enabled": settings.llm.enabled,
            "provider": settings.llm.provider,
            "model_id": settings.llm.model_path or settings.llm.model_id,
            "preload": settings.llm.preload,
            "task": settings.llm.llm_options.get("task"),
            "max_new_tokens": settings.llm.max_new_tokens,
            "temperature": settings.llm.temperature,
            "top_p": settings.llm.top_p,
            "top_k": settings.llm.top_k,
            "repetition_penalty": settings.llm.repetition_penalty,
        },
    }


def _occupancy_settings_kwargs(settings: Settings) -> dict:
    occ = getattr(settings, "occupancy", None)
    if occ is None:
        return {}
    return {
        "artifacts_dir": occ.artifacts_dir,
        "ckpt_path": occ.ckpt_path,
        "chronos_model_path": occ.chronos_model_path,
        "device": occ.device,
        "cache_dir": occ.cache_dir,
        # live-only; replay ignores these (ckpt_path None -> ReplayBackend)
        "adapter_module": occ.adapter_module,
        "data_dir": occ.data_dir,
        "split_result_path": occ.split_result_path,
        "house_id": occ.house_id or occ.default_house_id,
        "adapter_isolated": occ.adapter_isolated,
        "live_timeout_s": occ.live_timeout_s,
        "live_binding": occ.live_binding,
    }


def _occupancy_structured_to_wire(kind: str, body: dict):
    """Translate one ``run_occupancy_usecase_stream`` tuple event -> an NDJSON wire line, keeping
    the M1 wire shape (``ready`` -> ``step``(*N) -> ``summary``). The ("final", {response}) event is
    NOT emitted here -- the endpoint owns the ``done`` after the LLM pass. Returns None for events
    that carry no wire line of their own (``final``)."""
    if kind == "ready":
        return _json_stream_event(
            "ready",
            n_total=body.get("n_total", -1),
            x0=body.get("x0", 0.0),
            x1=body.get("x1", 0.0),
            has_ts=bool(body.get("has_ts", False)),
            decode_mode=body.get("decode_mode"),
        )
    if kind == "step":
        return _json_stream_event(
            "step", i0=body.get("i0", 0), n=body.get("n", 0), columns=body.get("columns", {})
        )
    if kind == "summary":
        return _json_stream_event(
            "summary",
            label=body.get("label"),
            confidence=body.get("confidence"),
            metrics=body.get("metrics"),
            events=body.get("events"),
            decode_mode=body.get("decode_mode"),
            text_description=body.get("text_description"),
        )
    return None


def _temperature_segment_id(segment: dict) -> str:
    raw = str(segment.get("segment_id") or "").strip()
    if raw:
        return raw
    start = segment.get("start_index", "?")
    end = segment.get("end_index", start)
    return f"segment_{start}_{end}"


def _temperature_segment_direction_label(direction: object) -> str:
    if direction == "drop":
        return "하락"
    if direction == "rise":
        return "상승"
    if direction == "mixed":
        return "혼합"
    return "이탈"


def _temperature_segment_observed_text(segment: dict) -> str:
    low = segment.get("observed_min")
    high = segment.get("observed_max")
    try:
        low_f = float(low)
        high_f = float(high)
    except (TypeError, ValueError):
        representative = segment.get("representative_actual")
        try:
            return f"{float(representative):.1f} °C"
        except (TypeError, ValueError):
            return "관측 온도"
    if abs(low_f - high_f) < 1e-9:
        return f"{low_f:.1f} °C"
    return f"{low_f:.1f}~{high_f:.1f} °C"


def _temperature_segment_deviation_text(segment: dict) -> str:
    value = segment.get("max_breach_delta_c")
    try:
        delta = float(value)
    except (TypeError, ValueError):
        return "기준 이탈 온도 확인 필요"
    direction = _temperature_segment_direction_label(segment.get("direction"))
    return f"{direction} 방향으로 기준보다 최대 {delta:.1f} °C 벗어남"


def _temperature_segment_delta_relation(segment: dict) -> str:
    direction = _temperature_segment_direction_label(segment.get("direction"))
    if direction == "상승":
        return "높아"
    if direction == "하락":
        return "낮아"
    return "벗어나"


def _temperature_segment_level_phrase(segment: dict) -> str:
    severity = str(segment.get("severity") or "warning")
    if severity == "critical":
        return "위험 수준"
    if severity == "warning":
        return "주의 수준"
    if severity == "ok":
        return "정상 복귀 확인 대상"
    return "확인 대상"


def _temperature_segment_judgment_phrase(segment: dict, basis: str) -> str:
    value = segment.get("max_breach_delta_c")
    try:
        delta = float(value)
    except (TypeError, ValueError):
        return f"{basis} 대비 이상 온도 여부를 확인합니다."
    relation = _temperature_segment_delta_relation(segment)
    return f"{basis}보다 최대 {delta:.1f} °C {relation} 이상 온도로 판단합니다."


def _temperature_segment_severity_judgment_phrase(segment: dict, basis: str) -> str:
    value = segment.get("max_breach_delta_c")
    try:
        delta = float(value)
    except (TypeError, ValueError):
        return f"{basis} 대비 {_temperature_segment_level_phrase(segment)}으로 판단됩니다."
    relation = _temperature_segment_delta_relation(segment)
    level = _temperature_segment_level_phrase(segment)
    return f"{basis} 대비 최대 {delta:.1f} °C {relation} {level}으로 판단됩니다."


def _temperature_segment_occupancy_context(
    body: TemperatureAnomalySegmentDescriptionRequest,
) -> dict[str, object] | None:
    raw = body.occupancy_context
    if not isinstance(raw, dict) or not raw:
        return None
    context = (
        raw
        if isinstance(raw.get("paired_occupancy_probability"), dict)
        else {"paired_occupancy_probability": raw}
    )
    return _compact_occupancy_context(context)


def _temperature_segment_severity_summary(segment: dict[str, object]) -> str:
    severity = str(segment.get("severity") or "warning")
    if severity == "critical":
        return "위험 수준으로 표시되었습니다."
    if severity == "warning":
        return "주의 수준으로 표시되었습니다."
    if severity == "ok":
        return "정상 범위로 표시되었습니다."
    return "확인 대상으로 표시되었습니다."


_SEGMENT_SAFETY_CONTEXT_TERMS = (
    "화재",
    "연기",
    "탄내",
    "그을음",
    "과열",
    "불꽃",
    "fire",
    "smoke",
    "burn",
    "overheat",
)


def _temperature_segment_safety_policy(
    exact: dict[str, str],
    body: TemperatureAnomalySegmentDescriptionRequest,
) -> dict[str, object]:
    evidence_text = json.dumps(
        {
            "segment": body.segment,
            "assessment": body.assessment,
        },
        ensure_ascii=False,
        default=str,
    ).lower()
    has_safety_signal = any(term in evidence_text for term in _SEGMENT_SAFETY_CONTEXT_TERMS)
    severity = str(exact.get("severity") or "")
    direction = str(exact.get("direction") or "")
    if has_safety_signal:
        return {
            "level": "immediate_safety_escalation",
            "priority": "즉시 알림 및 현장 확인 우선",
            "operator_language": (
                "화재, 연기, 과열 등 안전 관련 입력 단서가 있으면 재실 여부와 무관하게 "
                "즉시 알림과 현장 확인을 우선한다."
            ),
            "fire_language_rule": (
                "화재는 확정하지 말고 '화재 가능성을 배제할 수 없음' 또는 "
                "'안전 위험 가능성'으로만 표현한다."
            ),
            "occupancy_override": (
                "재실 가능성이 높아도 사용자 방해 최소화보다 안전 알림을 우선한다."
            ),
        }
    if severity == "critical" and direction == "상승":
        return {
            "level": "safety_watch",
            "priority": "즉시 확인 우선",
            "operator_language": (
                "상승 방향의 위험 구간은 과열 등 안전 위험 가능성을 배제하지 않고 "
                "즉시 확인 대상으로 설명한다."
            ),
            "fire_language_rule": (
                "TSFM 이탈만으로 화재를 언급하지 않는다. 명시적 화재/연기/과열 단서나 "
                "실내 온도로 보기 어려운 극단적 고온이 있을 때만 가능성으로 언급한다."
            ),
            "occupancy_override": (
                "재실 가능성이 높아도 안전 확인이 필요하면 즉시 알림/현장 확인을 우선한다."
            ),
        }
    if severity == "critical":
        return {
            "level": "urgent_check",
            "priority": "즉시 확인",
            "operator_language": (
                "위험 수준 구간은 원인을 확정하지 않되 즉시 확인 대상으로 설명한다."
            ),
            "fire_language_rule": "화재나 고장으로 단정하지 않는다.",
            "occupancy_override": (
                "재실 가능성이 높은 경우에도 불편 확인과 안전 확인을 함께 고려한다."
            ),
        }
    return {
        "level": "routine",
        "priority": "일반 확인",
        "operator_language": (
            "명시적 안전 단서가 없으면 사용자 방해를 줄이며 체감 불편과 주변 조건을 확인한다."
        ),
        "fire_language_rule": "화재 가능성은 언급하지 않는다.",
        "occupancy_override": "없음",
    }


def _temperature_segment_safety_sentence(policy: dict[str, object]) -> str:
    level = str(policy.get("level") or "routine")
    if level == "immediate_safety_escalation":
        return (
            "안전 관련 입력 단서가 있어 화재 가능성을 배제하지 않고 "
            "즉시 알림과 현장 확인을 우선합니다."
        )
    if level == "safety_watch":
        return (
            "상승 방향의 위험 구간이므로 과열 등 안전 위험 가능성을 배제하지 않고 "
            "즉시 확인 대상으로 다룹니다."
        )
    if level == "urgent_check":
        return "위험 수준 구간이므로 원인을 단정하지 않고 즉시 확인 대상으로 다룹니다."
    return ""


def _temperature_segment_exact_values(
    body: TemperatureAnomalySegmentDescriptionRequest,
) -> dict[str, str]:
    segment = dict(body.segment)
    occupancy_context = _temperature_segment_occupancy_context(body)
    band = body.assessment.get("band")
    band_basis = band.get("basis_label") if isinstance(band, dict) else ""
    phase_label = "이상 시작" if body.phase == "start" else "이상 종료"
    range_label = (
        str(segment.get("time_range") or "").strip()
        or str(segment.get("index_range") or "").strip()
        or _temperature_segment_id(segment)
    )
    duration = str(segment.get("duration_text") or "").strip()
    basis = (
        str(band_basis or "").strip()
        or str(body.assessment.get("band_basis_label") or "").strip()
        or "정상 기준 구간"
    )
    exact = {
        "phase": body.phase,
        "phase_label": phase_label,
        "segment_id": _temperature_segment_id(segment),
        "time_range": range_label,
        "duration": duration or "단일 시점",
        "direction": _temperature_segment_direction_label(segment.get("direction")),
        "observed_temperature": _temperature_segment_observed_text(segment),
        "temperature_deviation": _temperature_segment_deviation_text(segment),
        "reference_basis": basis,
        "severity": str(segment.get("severity") or "warning"),
        "severity_reason": str(segment.get("severity_reason") or "").strip(),
        "severity_summary": _temperature_segment_severity_summary(segment),
        "temperature_judgment_phrase": _temperature_segment_judgment_phrase(segment, basis),
        "severity_judgment_phrase": _temperature_segment_severity_judgment_phrase(
            segment,
            basis,
        ),
        "occupancy_state_key": str(occupancy_context.get("state") if occupancy_context else ""),
        "occupancy_state": _occupancy_state_text(occupancy_context),
        "occupancy_attention": _occupancy_attention_text(occupancy_context),
    }
    safety_policy = _temperature_segment_safety_policy(exact, body)
    exact["safety_escalation"] = (
        _temperature_segment_safety_sentence(safety_policy) or "없음"
    )
    return exact


def _temperature_segment_occupancy_guidance(
    exact: dict[str, str],
    phase: str,
    safety_policy: dict[str, object] | None = None,
) -> dict[str, object] | None:
    state_key = str(exact.get("occupancy_state_key") or "").strip()
    state = str(exact.get("occupancy_state") or "").strip()
    attention = str(exact.get("occupancy_attention") or "").strip()
    safety_policy = safety_policy or {"level": "routine"}
    safety_level = str(safety_policy.get("level") or "routine")
    safety_sentence = _temperature_segment_safety_sentence(safety_policy)
    if not attention or attention == "없음":
        return None
    if state_key == "unoccupied" or (not state_key and "비재실" in state):
        preferred_sentence = (
            (
                safety_sentence
                if phase == "start"
                and safety_level in {"immediate_safety_escalation", "safety_watch"}
                else "비재실 가능성이 높아 원격 알림 및 실내 상태 점검을 우선적으로 수행합니다."
            )
            if phase == "start"
            else (
                "이 구간 내 비재실 가능성이 높았으며, 이후 실내 상태 기록과 "
                "장시간 방치 여부를 후속 점검으로 확인합니다."
            )
        )
        return {
            "state_label": "비재실 가능성 높음",
            "state_scope": "이 이상온도 구간/이벤트 시점 기준",
            "state_sentence": "이 이상온도 구간 당시에는 비재실 가능성이 높았습니다.",
            "user_presence_phrase": "사용자 부재중으로 추정",
            "preferred_sentence": preferred_sentence,
            "recommended_action_phrase": "원격 알림 및 실내 상태 점검을 우선",
            "notification_phrase": "사용자 알림 전송 대상",
            "notification_rule": (
                "실제 알림 전송 여부가 payload에 없으면 '알림을 보냅니다'로 확정하지 말고 "
                "'알림 전송 대상' 또는 '원격 알림 우선'으로 표현한다."
            ),
            "subject_rule": (
                "재실/부재 상태의 주어는 온도 자체가 아니라 이상 구간 또는 당시 실내 상태다."
            ),
            "safety_override": safety_policy,
            "phase_note": (
                (
                    "새 이상 감지 시 안전 위험 가능성이 있으면 즉시 알림 및 현장 확인을 우선하고, "
                    "화재는 가능성으로만 표현한다."
                    if safety_level != "routine"
                    else (
                        "새 이상 감지 시 원격 알림 및 실내 상태 점검을 "
                        "우선적으로 수행한다고 언급한다."
                    )
                )
                if phase == "start"
                else "구간 종료 후 실내 상태 기록과 장시간 방치 여부를 후속 점검으로 언급한다."
            ),
            "keyword_candidates": ["비재실", "부재", "원격", "실내", "방치"],
            "forbidden_phrases": [
                "재실/부재 상태로 전환",
                "재실 또는 부재 상태로 전환",
                "실내 상태가 재실/부재",
                "재실/부재 상태",
                "현재 커서",
                "커서 상태",
                "재실/부재 혼재",
                "재실과 부재가 혼재",
                "혼재",
                "이상 온도는 비재실",
                "이상온도는 비재실",
                "온도는 비재실",
                "이상 온도가 비재실",
                "이상온도가 비재실",
            ],
            "style": (
                "감지와 종료에서 같은 문장을 반복하지 말고 "
                "즉시 확인과 후속 점검으로 다르게 표현한다. "
                "다른 시점이나 전체 타임라인 전환을 섞어 말하지 않는다."
            ),
        }
    if state_key == "occupied" or (not state_key and "재실" in state and "비재실" not in state):
        preferred_sentence = (
            (
                safety_sentence
                if safety_level in {"immediate_safety_escalation", "safety_watch"}
                else (
                    "재실 가능성이 높은 시점이므로 사용자 방해를 최소화하면서 "
                    "체감 불편 여부와 실내 상태를 확인합니다."
                )
            )
            if phase == "start"
            else "재실 상태에서 이어진 구간이므로 사용자 불편 여부와 조치 이력을 확인합니다."
        )
        return {
            "state_label": "재실 가능성 높음",
            "state_scope": "이 이상온도 구간/이벤트 시점 기준",
            "state_sentence": "이 이상온도 구간 당시에는 재실 가능성이 높았습니다.",
            "user_presence_phrase": "사용자 재실 가능성이 높음",
            "preferred_sentence": preferred_sentence,
            "recommended_action_phrase": "사용자 방해를 최소화한 실내 상태 및 체감 불편 여부 확인",
            "notification_phrase": "사용자 확인 필요",
            "notification_rule": (
                "실제 알림 전송 여부가 payload에 없으면 '알림을 보냅니다'로 확정하지 않는다."
            ),
            "subject_rule": (
                "재실/부재 상태의 주어는 온도 자체가 아니라 이상 구간 또는 당시 실내 상태다."
            ),
            "safety_override": safety_policy,
            "phase_note": (
                (
                    "새 이상 감지 시 안전 위험 가능성이 있으면 사용자 방해 최소화보다 "
                    "즉시 알림 및 현장 확인을 우선하고, 화재는 가능성으로만 표현한다."
                    if safety_level != "routine"
                    else (
                        "새 이상 감지 시 사용자 호출이나 알림을 단정하지 말고 "
                        "방해를 최소화한 확인을 언급한다."
                    )
                )
                if phase == "start"
                else "구간 종료 후 사용자 체감 불편 여부와 조치 이력을 확인하도록 언급한다."
            ),
            "keyword_candidates": ["재실", "사용자", "체감", "불편", "방해"],
            "forbidden_phrases": [
                "재실/부재 상태로 전환",
                "재실 또는 부재 상태로 전환",
                "실내 상태가 재실/부재",
                "재실/부재 상태",
                "현재 커서",
                "커서 상태",
                "비재실 가능성이 높",
                "이상 온도는 재실",
                "이상온도는 재실",
                "온도는 재실",
            ],
            "style": (
                "감지와 종료에서 같은 문장을 반복하지 말고 "
                "사용자 방해를 최소화한 현재 확인과 사후 확인으로 다르게 표현한다. "
                "다른 시점이나 전체 타임라인 전환을 섞어 말하지 않는다."
            ),
        }
    return {
        "state_label": state or "재실/부재 참고 정보 있음",
        "state_scope": "이 이상온도 구간/이벤트 시점 기준",
        "phase_note": "재실/부재 정보는 원인이 아니라 사용자 주의 맥락으로만 짧게 반영한다.",
        "safety_override": safety_policy,
        "user_presence_phrase": state or "재실/부재 상태 참고",
        "recommended_action_phrase": "실내 상태와 사용자 주의 맥락 확인",
        "notification_phrase": "사용자 확인 필요",
        "keyword_candidates": ["재실", "부재", "사용자"],
        "forbidden_phrases": [
            "실내 상태가 재실/부재 상태로 전환",
            "현재 커서",
            "커서 상태",
        ],
        "style": (
            "같은 문장을 반복하지 말고 현재 이벤트에 맞게 자연스럽게 표현한다. "
            "다른 시점이나 전체 타임라인 전환을 섞어 말하지 않는다."
        ),
    }


def _temperature_segment_occupancy_note(
    exact: dict[str, str],
    phase: str,
    safety_policy: dict[str, object] | None = None,
) -> str:
    safety_policy = safety_policy or {"level": "routine"}
    safety_level = str(safety_policy.get("level") or "routine")
    safety_sentence = _temperature_segment_safety_sentence(safety_policy)
    guidance = _temperature_segment_occupancy_guidance(exact, phase, safety_policy)
    if not guidance:
        return ""
    state = str(guidance.get("state_label") or "")
    if state == "비재실 가능성 높음":
        if phase == "start":
            if safety_sentence and safety_level in {"immediate_safety_escalation", "safety_watch"}:
                return safety_sentence
            return "비재실 가능성이 높아 원격 알림 및 실내 상태 점검을 우선적으로 수행합니다."
        return (
            "이 구간 내 비재실 가능성이 높았으며, 이후 실내 상태 기록과 "
            "장시간 방치 여부를 후속 점검으로 확인합니다."
        )
    if state == "재실 가능성 높음":
        if phase == "start":
            if safety_sentence and safety_level in {"immediate_safety_escalation", "safety_watch"}:
                return safety_sentence
            return (
                "재실 가능성이 높은 시점이므로 사용자 방해를 최소화하면서 "
                "체감 불편 여부와 실내 상태를 확인합니다."
            )
        return "재실 상태에서 이어진 구간이므로 사용자 불편 여부와 조치 이력을 확인합니다."
    return "재실/부재 정보는 사용자 주의 맥락으로 함께 확인합니다."


def _temperature_segment_fallback_description(
    body: TemperatureAnomalySegmentDescriptionRequest,
) -> str:
    exact = _temperature_segment_exact_values(body)
    safety_policy = _temperature_segment_safety_policy(exact, body)
    severity_summary = exact["severity_summary"]
    reason_sentence = f" {severity_summary}" if severity_summary else ""
    safety_sentence = _temperature_segment_safety_sentence(safety_policy)
    occupancy_attention = _temperature_segment_occupancy_note(exact, body.phase, safety_policy)
    safety_text = (
        f" {safety_sentence}"
        if safety_sentence and safety_sentence not in occupancy_attention
        else ""
    )
    occupancy_sentence = (
        f" {occupancy_attention}" if occupancy_attention and occupancy_attention != "없음" else ""
    )
    if body.phase == "start":
        return (
            f"{exact['time_range']}에 이상온도 구간이 시작되었습니다. "
            f"관측 온도는 {exact['observed_temperature']}이고 "
            f"{exact['reference_basis']} 대비 {exact['temperature_deviation']}입니다."
            f"{reason_sentence}{safety_text}{occupancy_sentence}"
        ).strip()
    return (
        f"{exact['time_range']}의 이상온도 구간이 종료되었습니다. "
        f"{exact['duration']} 동안 {exact['direction']} 이탈이 이어졌고, "
        f"관측 온도는 {exact['observed_temperature']}였으며 "
        f"최대 이탈은 {exact['temperature_deviation']}입니다. "
        "이후 정상 구간 복귀 여부를 이어서 확인합니다."
        f"{occupancy_sentence}"
    ).strip()


def _temperature_segment_llm_prompt(
    body: TemperatureAnomalySegmentDescriptionRequest,
) -> dict[str, object]:
    exact = _temperature_segment_exact_values(body)
    safety_policy = _temperature_segment_safety_policy(exact, body)
    occupancy_guidance = _temperature_segment_occupancy_guidance(
        exact,
        body.phase,
        safety_policy,
    )
    has_occupancy = occupancy_guidance is not None
    has_safety_escalation = str(safety_policy.get("level") or "routine") != "routine"
    phase_purpose = (
        "새 이상 구간이 방금 시작되었음을 현재 시점 기준으로 운영자가 이해하도록 설명"
        if body.phase == "start"
        else "방금 완료된 이상 구간을 누적 결과와 후속 확인 맥락까지 정리"
    )
    prompt_exact = dict(exact)
    prompt_exact.pop("occupancy_state_key", None)
    prompt_exact.pop("occupancy_state", None)
    prompt_exact.pop("occupancy_attention", None)
    prompt_exact.pop("severity_reason", None)
    prompt_occupancy_guidance = dict(occupancy_guidance) if occupancy_guidance else None
    if prompt_occupancy_guidance:
        prompt_occupancy_guidance.pop("forbidden_phrases", None)
    if body.phase == "start":
        sentence_plan = [
            {
                "role": "checkpoint",
                "fact_fields_to_preserve": [
                    "phase_label",
                    "time_range",
                    "observed_temperature",
                ],
                "purpose": "현재 재생 지점에서 새 이상 구간이 감지되었음을 완성된 문장으로 설명",
            },
            {
                "role": "evidence",
                "fact_fields_to_preserve": [
                    "reference_basis",
                    "temperature_deviation",
                    "temperature_judgment_phrase",
                ],
                "purpose": (
                    "기준 구간과 이탈 온도를 운영 판단 근거로 자연스럽게 연결하되, "
                    "가능하면 temperature_judgment_phrase를 문장 재료로 활용"
                ),
            },
            {
                "role": "next_watch",
                "fact_fields_to_preserve": ["severity_summary"],
                "must_use_guidance": ["occupancy_guidance"] if has_occupancy else [],
                "purpose": (
                    "구간이 진행 중이므로 원인과 종료를 단정하지 않되, "
                    "판정 수준과 재실/부재 정보를 현재 확인 필요성 맥락으로 자연스럽게 제시"
                    if has_occupancy
                    else "구간이 진행 중이므로 원인과 종료를 단정하지 않고 현재 확인 필요성을 제시"
                ),
            },
        ]
    else:
        sentence_plan = [
            {
                "role": "checkpoint",
                "fact_fields_to_preserve": [
                    "phase_label",
                    "time_range",
                    "duration",
                ],
                "purpose": "방금 종료된 이상 구간의 시간 범위와 지속 시간을 완성된 문장으로 설명",
            },
            {
                "role": "evidence",
                "fact_fields_to_preserve": [
                    "direction",
                    "observed_temperature",
                    "temperature_deviation",
                    "reference_basis",
                    "severity_judgment_phrase",
                ],
                "purpose": (
                    "누적된 구간 관측값과 기준 이탈을 운영 판단 근거로 자연스럽게 연결하되, "
                    "가능하면 severity_judgment_phrase를 문장 재료로 활용"
                ),
            },
            {
                "role": "next_watch",
                "fact_fields_to_preserve": ["severity_summary"],
                "must_use_guidance": ["occupancy_guidance"] if has_occupancy else [],
                "purpose": (
                    "이후 정상 복귀 여부를 계속 확인하고, 재실/부재 정보는 "
                    "후속 점검 필요성 맥락으로 자연스럽게 제시"
                    if has_occupancy
                    else "이후 정상 복귀 여부를 계속 확인한다고 자연스럽게 표현"
                ),
            },
        ]
    if has_safety_escalation:
        for step in sentence_plan:
            if step.get("role") == "next_watch":
                fields = step.setdefault("fact_fields_to_preserve", [])
                if isinstance(fields, list) and "safety_escalation" not in fields:
                    fields.append("safety_escalation")
    required_fact_fields = [
        "phase_label",
        "time_range",
        "observed_temperature",
        "temperature_deviation",
        "reference_basis",
    ]
    if body.phase == "end":
        required_fact_fields.append("duration")
    if has_safety_escalation:
        required_fact_fields.append("safety_escalation")
    detail_floor = (
        "감지 시점, 관측 온도, 기준 대비 이탈 정도, 판정 수준, "
        "현재 확인 필요성을 모두 자연스럽게 연결한다."
        if body.phase == "start"
        else "구간 시간 범위, 지속 시간, 관측 온도 범위, 최대 이탈, "
        "정상 복귀와 후속 점검 맥락을 모두 자연스럽게 연결한다."
    )
    must_include = [
        exact["phase_label"],
        exact["time_range"],
        exact["observed_temperature"],
        exact["temperature_deviation"],
    ]
    must_address = ["재실/부재 사용자 주의 맥락"] if has_occupancy else []
    if has_safety_escalation:
        must_address.append("안전 위험 가능성과 즉시 알림/현장 확인 우선순위")
    return {
        "schema_version": "temperature_realtime_segment_prompt.v6",
        "system": (
            "You write a Korean real-time operator note for one temperature anomaly "
            "playback checkpoint. Use only the supplied facts, but write like a "
            "human operator explanation rather than a compressed checklist. Preserve "
            "the numeric facts, time, phase, and direction, while freely choosing "
            "natural Korean wording and sentence structure. The playback only knows "
            "points reached so far. Do not mention unseen future points or claim a "
            "confirmed root cause. Use occupancy only as user attention/notification "
            "context, never as a root cause. Apply safety_escalation_policy: if supplied "
            "facts support possible fire, smoke, overheating, or an urgent safety risk, "
            "immediate notification/checking outranks disturbance minimization. Do not "
            "repeat the same occupancy sentence across start and end events."
        ),
        "user": {
            "instruction": (
                "실시간 탐지 재생 중 현재 도달한 이상온도 이벤트를 2~4개의 완성된 "
                "한국어 문장으로 설명하라. fallback 템플릿을 복사하지 말고, "
                "facts.narrative_plan의 순서를 참고해 운영자가 바로 이해할 수 있는 "
                "자연스러운 설명문으로 작성하라. 숫자, 시간, 온도, 방향, 단계는 "
                "정확히 보존하되 exact_output_values 문구를 그대로 복사할 필요는 없다. "
                "시작 이벤트에서는 종료/원인을 단정하지 말고, 종료 이벤트에서는 누적 "
                "구간과 후속 확인 맥락을 분명히 정리하라. 재실/부재 정보가 있으면 "
                "occupancy_guidance의 의미만 반영하고, 해당 이상 구간/이벤트 시점의 "
                "상태로만 말하라. 다른 시점이나 전체 타임라인의 재실 상태를 섞어 "
                "말하지 말고, 감지와 종료에서 같은 문장을 반복하지 말라. "
                "safety_escalation_policy가 routine이 아니면 사용자 방해 최소화보다 "
                "즉시 알림과 현장 확인을 우선순위로 설명하라. 화재는 확정하지 말고 "
                "가능성을 배제하지 않는 수준으로만 표현하라. "
                "'~해야 함' 같은 메모식 종결, 필드명 나열, JSON/Markdown은 "
                "사용하지 말라."
            ),
            "facts": {
                "scenario": "temperature_realtime_segment_event",
                "response_mode": {
                    "language": "ko",
                    "audience": "demo_operator",
                    "format": "plain_text",
                    "length": "2~4 complete Korean sentences",
                    "detail_level": "operator_note_not_terse_summary",
                    "timing": "on_demand_playback_checkpoint",
                },
                "exact_output_values": prompt_exact,
                "writing_guidance": {
                    "autonomy": (
                        "문장 구성과 표현은 자유롭게 선택하되, 수치와 시간, 방향, "
                        "단계 의미는 바꾸지 않는다."
                    ),
                    "detail_floor": detail_floor,
                    "style": (
                        "짧은 키워드 요약이 아니라 관측 사실, 판단 근거, 확인 맥락이 "
                        "이어지는 운영자 설명문으로 쓴다."
                    ),
                    "phrase_materials": (
                        "exact_output_values의 temperature_judgment_phrase와 "
                        "severity_judgment_phrase, occupancy_guidance의 user_presence_phrase, "
                        "recommended_action_phrase, notification_phrase는 그대로 복사해도 되는 "
                        "권장 표현 재료다. 문장 흐름에 맞게 조사와 종결은 자연스럽게 바꿀 수 있다."
                    ),
                    "avoid": [
                        "전보식 요약",
                        "'관리해야 함' 같은 명사형/메모형 종결",
                        "필드명 또는 계약 내용을 그대로 나열",
                        "fallback 템플릿 문장 그대로 복사",
                        "위험 기준 수치나 내부 threshold 노출",
                        "payload에 없는 실제 알림 전송 완료 표현",
                    ],
                },
                "narrative_plan": {
                    "goal": phase_purpose,
                    "sentence_order": sentence_plan,
                    "future_visibility": (
                        "current_and_past_points_only"
                        if body.phase == "start"
                        else "completed_segment_only"
                    ),
                },
                "reference": {
                    "method": body.assessment.get("method"),
                    "basis_label": exact["reference_basis"],
                    "phase": body.phase,
                    "segment_id": exact["segment_id"],
                },
                "occupancy_context": (
                    _temperature_segment_occupancy_context(body) or {"available": False}
                ),
                "occupancy_guidance": prompt_occupancy_guidance or {"available": False},
                "safety_escalation_policy": safety_policy,
                "reasoning_guardrails": [
                    "재실/부재 정보는 온도 이상 원인이 아니라 사용자 주의/알림 맥락이다.",
                    (
                        "occupancy_context와 occupancy_guidance는 이 이상온도 구간/이벤트 "
                        "시점 기준이다. 다른 시점이나 전체 타임라인의 재실 상태를 섞어 "
                        "말하지 않는다."
                    ),
                    (
                        "시작 이벤트에서는 아직 지나가지 않은 종료 시점이나 "
                        "최종 구간 길이를 말하지 않는다."
                    ),
                    "payload에 없는 원인, 조치, 센서명을 만들지 않는다.",
                    (
                        "payload에 실제 알림 전송 결과가 없으면 '알림을 보냈습니다'나 "
                        "'핸드폰으로 알림을 보냅니다'처럼 완료/실행을 단정하지 말고 "
                        "'사용자 알림 전송 대상' 또는 '원격 알림을 우선'으로 표현한다."
                    ),
                    "위험/주의 판정은 수준으로만 설명하고 내부 기준 숫자는 말하지 않는다.",
                    (
                        "재실 중 방해 최소화는 기본 원칙이지만 안전 위험 가능성이 있으면 "
                        "즉시 알림/현장 확인이 우선이다."
                    ),
                    (
                        "화재는 확정 원인으로 쓰지 않는다. 화재/연기/과열 같은 명시적 단서나 "
                        "실내 온도로 보기 어려운 극단적 고온이 있을 때만 '가능성을 배제할 수 없음' "
                        "수준으로 표현한다."
                    ),
                ],
            },
            "output_contract": {
                "tone": "realtime_operator_note",
                "sentence_count": "2~4 complete Korean sentences",
                "required_fact_fields": required_fact_fields,
                "may_rephrase_exact_values": True,
                "writing_guidance": {
                    "preserve": "numbers, units, time/range, phase, direction, severity meaning",
                    "autonomy": "choose natural wording; exact string copy is optional",
                    "minimum_detail": detail_floor,
                    "avoid_terse_summary": True,
                },
                "sentence_plan": sentence_plan,
                "must_include": must_include,
                "must_address": must_address,
                "must_not_include": [
                    "확정 원인",
                    "고장으로 단정",
                    "아직 지나가지 않은 미래 구간",
                    "재실/부재를 원인으로 단정",
                    "위험 기준 수치",
                    "내부 threshold",
                    "실제 전송되지 않은 알림 완료 표현",
                    "필드명",
                    "JSON",
                    "Markdown",
                ],
            },
        },
    }


def _compact_validation_text(value: object) -> str:
    return re.sub(r"\s+", "", str(value or ""))


_SEGMENT_VALIDATION_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_SEGMENT_VALIDATION_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\b")
_SEGMENT_FORBIDDEN_THRESHOLD_RE = re.compile(
    r"(?:위험|주의)\s*기준[^.。\n]*\d+(?:\.\d+)?\s*(?:°?\s*C|도|℃)?|"
    r"\d+(?:\.\d+)?\s*(?:°?\s*C|도|℃)\s*이상(?:으로)?\s*(?:위험|주의)",
)
_SEGMENT_UNSUPPORTED_NOTIFICATION_RE = re.compile(
    r"(?:핸드폰|휴대폰|모바일)?[^.。\n]{0,16}알림(?:을)?\s*"
    r"(?:보냅니다|보냈습니다|전송합니다|전송했습니다|발송합니다|발송했습니다)"
)


def _segment_validation_numbers(value: object) -> set[str]:
    numbers: set[str] = set()
    for match in _SEGMENT_VALIDATION_NUMBER_RE.finditer(str(value or "")):
        try:
            number = float(match.group(0))
        except ValueError:
            continue
        numbers.add(f"{number:g}")
    return numbers


def _segment_validation_text_contains_numbers(text: str, value: object) -> bool:
    expected = _segment_validation_numbers(value)
    if not expected:
        return bool(_compact_validation_text(value) in _compact_validation_text(text))
    observed = _segment_validation_numbers(text)
    return expected.issubset(observed)


def _segment_validation_time_present(text: str, value: object) -> bool:
    compact_text = _compact_validation_text(text)
    compact_value = _compact_validation_text(value)
    if compact_value and compact_value in compact_text:
        return True
    times = _SEGMENT_VALIDATION_TIME_RE.findall(str(value or ""))
    if not times:
        return False
    for raw_time in times:
        hour_raw, minute_raw = raw_time.split(":", 1)
        hour = str(int(hour_raw))
        minute = str(int(minute_raw))
        alternatives = {
            f"{hour}:{minute_raw}",
            f"{hour_raw}:{minute_raw}",
            f"{hour}시{minute}분",
            f"{hour}시{minute_raw}분",
        }
        if int(minute_raw) == 0:
            alternatives.add(f"{hour}시")
            alternatives.add(f"{hour_raw}시")
        if not any(_compact_validation_text(item) in compact_text for item in alternatives):
            return False
    return True


def _segment_validation_phase_present(text: str, exact: dict[str, str]) -> bool:
    compact_text = _compact_validation_text(text)
    phase_label = _compact_validation_text(exact.get("phase_label", ""))
    if phase_label and phase_label in compact_text:
        return True
    phase = exact.get("phase")
    if phase == "start":
        return "시작" in compact_text and ("이상" in compact_text or "구간" in compact_text)
    if phase == "end":
        end_words = ("종료", "완료", "끝", "끝났", "마무리")
        return any(word in compact_text for word in end_words) and (
            "이상" in compact_text or "구간" in compact_text
        )
    return False


def _segment_validation_direction_present(text: str, direction: str) -> bool:
    compact_text = _compact_validation_text(text)
    if not direction:
        return True
    if direction in compact_text:
        return True
    if direction == "하락":
        return any(word in compact_text for word in ("낮", "낮아", "내려", "하한", "저온"))
    if direction == "상승":
        return any(word in compact_text for word in ("높", "높아", "올라", "상한", "고온"))
    if direction == "혼합":
        return any(word in compact_text for word in ("혼합", "상승", "하락", "오르", "내리"))
    return any(word in compact_text for word in ("이탈", "벗어", "밖"))


def _segment_validation_field_present(
    field: str,
    text: str,
    exact: dict[str, str],
) -> bool:
    compact_text = _compact_validation_text(text)
    value = exact.get(field, "")
    compact_value = _compact_validation_text(value)
    if compact_value and compact_value in compact_text:
        return True
    if field == "phase_label":
        return _segment_validation_phase_present(text, exact)
    if field == "time_range":
        return _segment_validation_time_present(text, value)
    if field == "observed_temperature":
        return _segment_validation_text_contains_numbers(text, value)
    if field == "temperature_deviation":
        return _segment_validation_text_contains_numbers(
            text,
            value,
        ) and _segment_validation_direction_present(text, exact.get("direction", ""))
    return False


def _validate_temperature_segment_description_text(
    text: str | None,
    exact: dict[str, str],
) -> dict[str, object]:
    if not text:
        return {"status": "invalid", "reason": "empty_text"}
    required = {
        "phase_label": exact.get("phase_label", ""),
        "time_range": exact.get("time_range", ""),
        "observed_temperature": exact.get("observed_temperature", ""),
        "temperature_deviation": exact.get("temperature_deviation", ""),
    }
    missing = [
        key
        for key, value in required.items()
        if value and not _segment_validation_field_present(key, text, exact)
    ]
    warnings = []
    compact_text = _compact_validation_text(text)
    occupancy_guidance = _temperature_segment_occupancy_guidance(exact, exact.get("phase", ""))
    if occupancy_guidance:
        keywords = [
            _compact_validation_text(keyword)
            for keyword in occupancy_guidance.get("keyword_candidates", [])
            if keyword
        ]
        if keywords and not any(keyword in compact_text for keyword in keywords):
            warnings.append("occupancy_context")
        forbidden = [
            phrase
            for phrase in occupancy_guidance.get("forbidden_phrases", [])
            if phrase and _compact_validation_text(phrase) in compact_text
        ]
        if forbidden:
            return {
                "status": "invalid",
                "reason": "ambiguous_occupancy_state",
                "force_fallback": True,
                "forbidden_phrases": forbidden,
            }
    notification_match = _SEGMENT_UNSUPPORTED_NOTIFICATION_RE.search(text)
    if notification_match:
        return {
            "status": "invalid",
            "reason": "unsupported_notification_claim",
            "force_fallback": True,
            "forbidden_phrases": [notification_match.group(0)],
        }
    threshold_match = _SEGMENT_FORBIDDEN_THRESHOLD_RE.search(text)
    if threshold_match:
        return {
            "status": "invalid",
            "reason": "over_specific_threshold",
            "force_fallback": True,
            "forbidden_phrases": [threshold_match.group(0)],
        }
    if not missing:
        validation: dict[str, object] = {"status": "ok"}
        if warnings:
            validation["warnings"] = warnings
        return validation
    return {
        "status": "invalid",
        "reason": "missing_required_exact_values",
        "missing": missing,
    }


def _temperature_segment_description_response(
    body: TemperatureAnomalySegmentDescriptionRequest,
    llm_result: object,
) -> TemperatureAnomalySegmentDescriptionResponse:
    exact = _temperature_segment_exact_values(body)
    fallback_enabled = bool(body.fallback_enabled)
    use_llm_text = False
    validation = {"status": "invalid", "reason": "llm_not_generated"}
    text = getattr(llm_result, "text", None)
    status = getattr(llm_result, "status", None)
    if status == "generated" and text:
        if str(text).lstrip().startswith(("{", "[")):
            validation = {"status": "invalid", "reason": "contract_echo"}
        else:
            validation = _validate_temperature_segment_description_text(str(text), exact)
        force_fallback = bool(validation.get("force_fallback"))
        use_llm_text = validation["status"] == "ok" or (
            not fallback_enabled and not force_fallback
        )
    fallback_applied = not use_llm_text
    llm_raw = llm_result.to_raw() if hasattr(llm_result, "to_raw") else {}
    llm_extra = dict(llm_raw.get("extra") or {})
    llm_extra["segment_validation"] = validation
    llm_extra["segment_fallback_enabled"] = fallback_enabled
    llm_extra["segment_fallback_applied"] = fallback_applied
    if fallback_applied and text:
        llm_extra["segment_original_text"] = text
    llm_raw["extra"] = llm_extra
    return TemperatureAnomalySegmentDescriptionResponse(
        phase=body.phase,
        segment_id=_temperature_segment_id(body.segment),
        text_description=(
            str(text) if use_llm_text and text else _temperature_segment_fallback_description(body)
        ),
        llm=llm_raw,
        fallback=fallback_applied,
    )


def create_app(
    settings: Settings,
    *,
    model_manager: ModelManager | None = None,
    session_mgr: SessionManager | None = None,
) -> FastAPI:
    """Create the FastAPI app."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.model_manager = model_manager or ModelManager.from_settings(settings)
        app.state.model_manager.load_initial()
        app.state.llm_manager = LlmManager.from_settings(settings)
        app.state.llm_manager.load_initial()
        app.state.session_mgr = session_mgr or SessionManager(
            default_model_id=app.state.model_manager.default_model_id,
            timeout_s=settings.serving.session_timeout_s,
        )
        try:
            yield
        finally:
            app.state.model_manager = None
            app.state.llm_manager = None
            app.state.session_mgr = None

    app = FastAPI(title="tsfm-playground", version="0.1.0", lifespan=lifespan)
    app.add_middleware(SessionCookieMiddleware)

    @app.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse()

    @app.get("/api/info", response_model=InfoResponse)
    async def info(request: Request) -> InfoResponse:
        session = _get_session(request)
        response = _manager(request).info(session.model_id, _forecast_defaults(settings))
        defaults = dict(response.defaults)
        llm_defaults = dict(defaults.get("llm") or {})
        llm_defaults["runtime"] = _llm_manager(request).info()
        defaults["llm"] = llm_defaults
        return response.model_copy(update={"defaults": defaults})

    @app.get("/api/models", response_model=ModelsResponse)
    async def list_models(request: Request) -> ModelsResponse:
        session = _get_session(request)
        return ModelsResponse(models=_manager(request).list_models(session.model_id))

    @app.post("/api/switch", response_model=SwitchResponse)
    async def switch_model(request: Request, body: SwitchRequest) -> SwitchResponse:
        session = _get_session(request)
        try:
            entry = await anyio.to_thread.run_sync(_manager(request).switch_model, body.model_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except (BackendLoadError, ImportError, RuntimeError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        request.app.state.session_mgr.update_model(session.id, body.model_id)
        return SwitchResponse(model_id=entry.id, label=entry.label, backend=entry.backend)

    @app.post("/api/parse-file", response_model=ParseFileResponse)
    async def parse_file(file: Annotated[UploadFile, File(...)]) -> ParseFileResponse:
        if not file.filename:
            raise HTTPException(400, "Missing filename")
        data = await file.read()
        if not data:
            raise HTTPException(400, "Empty upload")
        try:
            parsed = parse_upload(file.filename, data)
        except FileParseError as exc:
            raise HTTPException(422, str(exc)) from exc
        return ParseFileResponse(series=parsed)

    @app.post("/api/forecast", response_model=ForecastResponse)
    async def forecast(request: Request, body: ForecastRequest) -> ForecastResponse:
        session = _get_session(request)
        model_id = body.model_id or session.model_id
        if body.horizon > settings.forecast.max_horizon:
            raise HTTPException(
                422,
                f"horizon must be <= configured max_horizon ({settings.forecast.max_horizon}).",
            )
        body = body.model_copy(update={"model_id": model_id})
        try:
            return await anyio.to_thread.run_sync(_manager(request).forecast, model_id, body)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except (BackendLoadError, ImportError, RuntimeError, ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post(
        "/api/anomaly/temperature/infer",
        response_model=TemperatureAnomalyInferenceResponse,
    )
    async def temperature_anomaly_infer(
        body: TemperatureAnomalyInferenceRequest,
    ) -> TemperatureAnomalyInferenceResponse:
        if body.target_end_index - body.target_start_index > settings.forecast.max_horizon:
            raise HTTPException(
                422,
                "target range must be <= configured max_horizon "
                f"({settings.forecast.max_horizon}).",
            )
        try:
            return await anyio.to_thread.run_sync(run_temperature_anomaly_inference, body)
        except (RuntimeError, ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/usecases", response_model=UsecasesResponse)
    async def usecases() -> UsecasesResponse:
        return UsecasesResponse(usecases=list_usecases())

    @app.post(
        "/api/usecases/temperature_anomaly/infer",
        response_model=UsecaseResponse,
    )
    async def run_temperature_anomaly_infer_usecase_endpoint(
        request: Request,
        body: TemperatureAnomalyUsecaseRequest,
        llm: bool = True,
    ) -> UsecaseResponse:
        if body.target_end_index - body.target_start_index > settings.forecast.max_horizon:
            raise HTTPException(
                422,
                "target range must be <= configured max_horizon "
                f"({settings.forecast.max_horizon}).",
            )
        session = _get_session(request)
        body = body.model_copy(update={"model_id": body.model_id or session.model_id})
        try:
            forecast_result = await anyio.to_thread.run_sync(
                lambda: _forecast_for_temperature_anomaly_usecase(
                    _manager(request),
                    model_id=body.model_id or session.model_id,
                    body=body,
                )
            )
            result = await anyio.to_thread.run_sync(
                lambda: run_temperature_anomaly_usecase(
                    body,
                    forecast=forecast_result,
                )
            )
            if llm:
                await anyio.to_thread.run_sync(
                    _release_forecast_backend_before_llm,
                    request,
                    body.model_id or session.model_id,
                )
                result = await anyio.to_thread.run_sync(
                    apply_llm_description,
                    result,
                    _llm_manager(request),
                )
            return result
        except (RuntimeError, ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/usecases/temperature_anomaly/infer/stream")
    async def run_temperature_anomaly_infer_usecase_stream_endpoint(
        request: Request,
        body: TemperatureAnomalyUsecaseRequest,
        llm: bool = True,
    ) -> StreamingResponse:
        if body.target_end_index - body.target_start_index > settings.forecast.max_horizon:
            raise HTTPException(
                422,
                "target range must be <= configured max_horizon "
                f"({settings.forecast.max_horizon}).",
            )
        session = _get_session(request)
        body = body.model_copy(update={"model_id": body.model_id or session.model_id})

        def events():
            try:
                yield _json_stream_event("stage", message="Running TSFM rolling forecast")
                forecast_result = yield from _iter_temperature_anomaly_forecast_progress_events(
                    _manager(request),
                    model_id=body.model_id or session.model_id,
                    body=body,
                )
                if llm:
                    yield _json_stream_event("forecast", forecast=_model_payload(forecast_result))
                yield _json_stream_event("stage", message="Running anomaly detection")
                result = run_temperature_anomaly_usecase(body, forecast=forecast_result)
                if not llm:
                    yield _json_stream_event("done", response=_model_payload(result))
                    return

                yield _json_stream_event("usecase", response=_model_payload(result))
                prompt = result.raw.get("llm_prompt")
                if llm and isinstance(prompt, dict):
                    _release_forecast_backend_before_llm(request, body.model_id or session.model_id)
                    yield _json_stream_event("llm_start", message="Generating LLM description")
                    final_llm = None
                    for llm_result in _llm_manager(request).stream(prompt):
                        if llm_result.status == "delta":
                            yield _json_stream_event("llm_delta", text=llm_result.text or "")
                        else:
                            final_llm = llm_result
                    if final_llm is not None:
                        result = response_with_llm_result(result, final_llm)
                        yield _json_stream_event(
                            "llm_done",
                            llm=result.raw.get("llm", final_llm.to_raw()),
                            text_description=result.text_description,
                        )

                yield _json_stream_event("done", response=_model_payload(result))
            except (RuntimeError, ValueError, TypeError) as exc:
                yield _json_stream_event("error", detail=str(exc), status_code=422)

        return StreamingResponse(events(), media_type="application/x-ndjson")

    @app.post(
        "/api/usecases/temperature_anomaly/segment-description",
        response_model=TemperatureAnomalySegmentDescriptionResponse,
    )
    async def temperature_anomaly_segment_description_endpoint(
        request: Request,
        body: TemperatureAnomalySegmentDescriptionRequest,
    ) -> TemperatureAnomalySegmentDescriptionResponse:
        prompt = _temperature_segment_llm_prompt(body)
        llm_result = await anyio.to_thread.run_sync(_llm_manager(request).generate, prompt)
        return _temperature_segment_description_response(body, llm_result)

    @app.post("/api/usecases/temperature_anomaly/segment-description/stream")
    async def temperature_anomaly_segment_description_stream_endpoint(
        request: Request,
        body: TemperatureAnomalySegmentDescriptionRequest,
    ) -> StreamingResponse:
        def events():
            try:
                prompt = _temperature_segment_llm_prompt(body)
                yield _json_stream_event(
                    "segment_llm_start",
                    phase=body.phase,
                    segment_id=_temperature_segment_id(body.segment),
                    message="Generating realtime segment description",
                )
                final_llm = None
                for llm_result in _llm_manager(request).stream(prompt):
                    if llm_result.status == "delta":
                        yield _json_stream_event("segment_llm_delta", text=llm_result.text or "")
                    else:
                        final_llm = llm_result
                if final_llm is None:
                    yield _json_stream_event(
                        "error",
                        detail="LLM did not return a segment description result.",
                        status_code=422,
                    )
                    return
                response = _temperature_segment_description_response(body, final_llm)
                yield _json_stream_event("segment_llm_done", response=_model_payload(response))
            except (RuntimeError, ValueError, TypeError) as exc:
                yield _json_stream_event("error", detail=str(exc), status_code=422)

        return StreamingResponse(events(), media_type="application/x-ndjson")

    @app.get(
        "/api/usecases/occupancy_classification/sensors",
        response_model=OccupancySensorsResponse,
    )
    async def occupancy_sensors_endpoint() -> OccupancySensorsResponse:
        try:
            return await anyio.to_thread.run_sync(
                lambda: run_occupancy_sensors(**_occupancy_settings_kwargs(settings))
            )
        except (KeyError, FileNotFoundError) as exc:
            raise HTTPException(404, str(exc)) from exc
        except (RuntimeError, ValueError, TypeError, NotImplementedError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post(
        "/api/usecases/occupancy_classification/infer",
        response_model=UsecaseResponse,
    )
    async def run_occupancy_infer_usecase_endpoint(
        request: Request,
        body: OccupancyUsecaseRequest,
    ) -> UsecaseResponse:
        session = _get_session(request)
        body = body.model_copy(update={"model_id": body.model_id or session.model_id})
        try:
            result = await anyio.to_thread.run_sync(
                lambda: run_occupancy_usecase(body, **_occupancy_settings_kwargs(settings))
            )
            result = await anyio.to_thread.run_sync(
                apply_llm_description,
                result,
                _llm_manager(request),
            )
            return result
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except (RuntimeError, ValueError, TypeError, NotImplementedError, ImportError) as exc:
            # live path unavailable (adapter unset/absent) or a backend error -> 422 (not 500)
            raise HTTPException(422, str(exc)) from exc

    @app.post(
        "/api/usecases/occupancy_classification/infer-with-upload",
        response_model=OccupancyInferenceResponse,
    )
    async def run_occupancy_infer_with_upload(
        file: Annotated[UploadFile, File(...)],
        decode_mode: Annotated[str, Form()] = "door_reset",
        sensor_type_ids: Annotated[str | None, Form()] = None,
    ) -> OccupancyInferenceResponse:
        """Inference on an ATTACHED (anonymized) sensor file: parse -> resample -> infer.
        Torch-free by default (Tier 1 stub); Tier 3 (config-gated ckpt) runs the live model."""
        if not file.filename:
            raise HTTPException(400, "Missing filename")
        data = await file.read()
        if not data:
            raise HTTPException(400, "Empty upload")
        try:
            parsed = parse_occupancy_upload(file.filename, data)
            ids = (
                [int(x) for x in sensor_type_ids.split(",") if x.strip()]
                if sensor_type_ids else None
            )
            kw = _occupancy_settings_kwargs(settings)
            result = await anyio.to_thread.run_sync(
                lambda: run_occupancy_upload(
                    parsed["sensor_frame"],
                    decode_mode=decode_mode,
                    sensor_type_ids=ids,
                    ckpt_path=kw.get("ckpt_path"),
                    chronos_model_path=kw.get("chronos_model_path"),
                    device=kw.get("device"),
                    cache_dir=kw.get("cache_dir"),
                    adapter_module=kw.get("adapter_module"),
                    data_dir=kw.get("data_dir"),
                    split_result_path=kw.get("split_result_path"),
                    house_id=kw.get("house_id"),
                    adapter_isolated=kw.get("adapter_isolated", False),
                    live_timeout_s=kw.get("live_timeout_s", 600.0),
                    live_binding=kw.get("live_binding"),
                )
            )
            return result
        except FileParseError as exc:
            raise HTTPException(422, str(exc)) from exc
        except (NotImplementedError, ImportError) as exc:
            raise HTTPException(422, f"live inference unavailable: {exc}") from exc
        except (KeyError, ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/usecases/occupancy_classification/infer/stream")
    async def run_occupancy_infer_usecase_stream_endpoint(
        request: Request,
        body: OccupancyUsecaseRequest,
    ) -> StreamingResponse:
        session = _get_session(request)
        body = body.model_copy(update={"model_id": body.model_id or session.model_id})
        llm_manager = _llm_manager(request)

        # Cooperative cancel: the LIVE decode polls this between steps. The async wrapper flips it
        # on client disconnect (the frontend's AbortController closes the reader -> the socket drops
        # -> is_disconnected() goes true), so the bound stream_fn stops mid-decode, not runs on.
        cancel = {"flag": False}
        is_live = bool(_occupancy_settings_kwargs(settings).get("ckpt_path"))

        def should_cancel() -> bool:
            return cancel["flag"]

        def events():
            """Sync NDJSON generator. REPLAY chunks an in-memory frame; LIVE streams TRUE per-step
            from the bound stream_fn (run_occupancy_usecase_stream picks the path off ckpt_path)."""
            try:
                yield _json_stream_event("stage", message="Loading occupancy artifacts")
                # P15-M5: a LIVE first run loads embeddings before the first step streams (the
                # latency-to-first-token wall); name that wait so the UI shows progress, not a hang.
                yield _json_stream_event(
                    "stage",
                    message=(
                        f"Preparing model + features for {body.decode_mode}…"
                        if is_live else f"Running {body.decode_mode} decode"
                    ),
                )
                result = None
                for kind, payload in run_occupancy_usecase_stream(
                    body, should_cancel=should_cancel, chunk_size=128,
                    **_occupancy_settings_kwargs(settings),
                ):
                    if kind == "final":
                        result = payload["response"]
                    else:
                        line = _occupancy_structured_to_wire(kind, payload)
                        if line is not None:
                            yield line
                if result is None:  # cancelled before a final frame -> stop quietly (no done)
                    return
                prompt = result.raw.get("llm_prompt")
                if isinstance(prompt, dict) and not should_cancel():
                    yield _json_stream_event("llm_start", message="Generating LLM description")
                    final_llm = None
                    for llm_result in llm_manager.stream(prompt):
                        if llm_result.status == "delta":
                            yield _json_stream_event("llm_delta", text=llm_result.text or "")
                        else:
                            final_llm = llm_result
                    if final_llm is not None:
                        result = response_with_llm_result(result, final_llm)
                        yield _json_stream_event(
                            "llm_done",
                            llm=result.raw.get("llm", final_llm.to_raw()),
                            text_description=result.text_description,
                        )

                yield _json_stream_event("done", response=_model_payload(result))
            except KeyError as exc:
                yield _json_stream_event("error", detail=str(exc), status_code=404)
            except (RuntimeError, ValueError, TypeError, NotImplementedError, ImportError) as exc:
                yield _json_stream_event("error", detail=str(exc), status_code=422)

        async def cancel_aware_events():
            """Pump the sync generator from a worker thread, polling client-disconnect via a
            plain asyncio watcher. NOT an anyio task group: yielding inside a task-group /
            cancel-scope raises an ExceptionGroup on aclose() — the client-abort path the
            AbortController triggers. The watcher flips the cancel flag even while a line is
            being produced, so a disconnect during a long step (e.g. the embedding load before
            the first chunk) stops the LIVE decode promptly."""
            _SENTINEL = object()
            it = events()

            def _next():
                try:
                    return next(it)
                except StopIteration:
                    return _SENTINEL

            async def _watch_disconnect():
                try:
                    while True:
                        if await request.is_disconnected():
                            cancel["flag"] = True
                            return
                        await asyncio.sleep(0.4)
                except asyncio.CancelledError:
                    return

            watcher = asyncio.create_task(_watch_disconnect())
            # LIVE only: serialize the GPU decode under the async lock (deadlock-free; gives
            # single-flight so a concurrent same-(mode,combo) request becomes a cache hit). An
            # asyncio.Lock is safe across these yields (unlike a task group); finally releases it.
            held_lock = False
            try:
                if is_live:
                    await _LIVE_DECODE_LOCK.acquire()
                    held_lock = True
                while True:
                    line = await anyio.to_thread.run_sync(_next)
                    if line is _SENTINEL:
                        break
                    yield line
            finally:
                cancel["flag"] = True  # a partial-consume/abort must also stop the decode
                watcher.cancel()  # fire-and-forget; awaiting here during aclose() can deadlock
                if held_lock:
                    _LIVE_DECODE_LOCK.release()

        return StreamingResponse(cancel_aware_events(), media_type="application/x-ndjson")

    @app.post("/api/usecases/{usecase_id}/run", response_model=UsecaseResponse)
    async def run_usecase_endpoint(
        request: Request,
        usecase_id: str,
        body: UsecaseRequest,
    ) -> UsecaseResponse:
        if not usecase_exists(usecase_id):
            raise HTTPException(404, f"Unknown usecase_id {usecase_id!r}.")
        session = _get_session(request)
        model_id = body.model_id or session.model_id
        if (
            usecase_requires_forecast(usecase_id)
            and body.horizon > settings.forecast.max_horizon
        ):
            raise HTTPException(
                422,
                f"horizon must be <= configured max_horizon ({settings.forecast.max_horizon}).",
            )
        try:
            forecast_result = None
            if usecase_requires_forecast(usecase_id):
                forecast_result = await anyio.to_thread.run_sync(
                    lambda: _forecast_for_usecase(
                        _manager(request),
                        model_id=model_id,
                        body=body,
                    )
                )
            result = run_usecase(usecase_id, body, forecast=forecast_result)
            if usecase_uses_llm_description(usecase_id):
                await anyio.to_thread.run_sync(
                    _release_forecast_backend_before_llm,
                    request,
                    model_id,
                )
                result = await anyio.to_thread.run_sync(
                    apply_llm_description,
                    result,
                    _llm_manager(request),
                )
            return result
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except (BackendLoadError, ImportError, RuntimeError, ValueError, TypeError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/usecases/{usecase_id}/run/stream")
    async def run_usecase_stream_endpoint(
        request: Request,
        usecase_id: str,
        body: UsecaseRequest,
    ) -> StreamingResponse:
        if not usecase_exists(usecase_id):
            raise HTTPException(404, f"Unknown usecase_id {usecase_id!r}.")
        session = _get_session(request)
        model_id = body.model_id or session.model_id
        if (
            usecase_requires_forecast(usecase_id)
            and body.horizon > settings.forecast.max_horizon
        ):
            raise HTTPException(
                422,
                f"horizon must be <= configured max_horizon ({settings.forecast.max_horizon}).",
            )
        body = body.model_copy(update={"model_id": model_id})

        def events():
            try:
                yield _json_stream_event("stage", message="Preparing usecase")
                forecast_result: ForecastResponse | None = None
                if usecase_requires_forecast(usecase_id):
                    yield _json_stream_event("stage", message="Running forecast")
                    forecast_result = _forecast_for_usecase(
                        _manager(request),
                        model_id=model_id,
                        body=body,
                    )
                    yield _json_stream_event("forecast", forecast=_model_payload(forecast_result))

                yield _json_stream_event("stage", message="Calculating usecase")
                result = run_usecase(usecase_id, body, forecast=forecast_result)
                yield _json_stream_event("usecase", response=_model_payload(result))

                if usecase_uses_llm_description(usecase_id):
                    prompt = result.raw.get("llm_prompt")
                    if isinstance(prompt, dict):
                        _release_forecast_backend_before_llm(request, model_id)
                        yield _json_stream_event("llm_start", message="Generating LLM description")
                        final_llm = None
                        for llm_result in _llm_manager(request).stream(prompt):
                            if llm_result.status == "delta":
                                yield _json_stream_event("llm_delta", text=llm_result.text or "")
                            else:
                                final_llm = llm_result
                        if final_llm is not None:
                            result = response_with_llm_result(result, final_llm)
                            yield _json_stream_event(
                                "llm_done",
                                llm=result.raw.get("llm", final_llm.to_raw()),
                                text_description=result.text_description,
                            )

                yield _json_stream_event("done", response=_model_payload(result))
            except KeyError as exc:
                yield _json_stream_event("error", detail=str(exc), status_code=404)
            except (
                BackendLoadError,
                ImportError,
                RuntimeError,
                ValueError,
                TypeError,
            ) as exc:
                yield _json_stream_event("error", detail=str(exc), status_code=422)

        return StreamingResponse(events(), media_type="application/x-ndjson")

    @app.exception_handler(HTTPException)
    async def http_exc_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    @app.exception_handler(Exception)
    async def unhandled_exc_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled request failure")
        return JSONResponse(status_code=500, content={"detail": str(exc)})

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon_ico() -> FileResponse:
        favicon_path = STATIC_DIR / "favicon.svg"
        if not favicon_path.exists():
            raise HTTPException(404, "Favicon not found")
        return FileResponse(favicon_path, media_type="image/svg+xml")

    if STATIC_DIR.exists():
        app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    else:
        logger.warning("Static assets directory missing: %s", STATIC_DIR)

    return app


def main(argv: list[str] | None = None) -> None:
    """Entry point for the ``tsfm-playground`` console script."""
    import uvicorn

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
    )
    settings = settings_from_args(argv)
    uvicorn.run(create_app(settings), host=settings.server.host, port=settings.server.port)
