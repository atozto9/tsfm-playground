"""Occupancy usecase orchestrator: inference -> UsecaseResponse (mirrors power_usecase).

See docs/occupancy.md for the architecture + extension guide.
"""
from __future__ import annotations

from typing import Any

from .occupancy_inference import (
    build_inference_response,
    filter_x_range,
    get_live_backend,
    run_occupancy_inference,
)
from .occupancy_prompt import build_occupancy_llm_prompt
from .schemas import (
    OccupancyInferenceRequest,
    OccupancyUsecaseRequest,
    UsecaseEvent,
    UsecaseMetric,
    UsecaseRequest,
    UsecaseResponse,
)

USECASE_ID = "occupancy_classification"
TITLE = "재실/비재실 판단"
_EVENT_DISPLAY = {"enter": "귀가", "leave": "외출"}


def run_occupancy_usecase(
    req: OccupancyUsecaseRequest,
    *,
    artifacts_dir: str | None = None,
    ckpt_path: str | None = None,
    chronos_model_path: str | None = None,
    device: str | None = None,
    cache_dir: str | None = None,
    adapter_module: str | None = None,
    data_dir: str | None = None,
    split_result_path: str | None = None,
    house_id: str | None = None,
    adapter_isolated: bool = False,
    live_timeout_s: float = 600.0,
    live_binding: dict | None = None,
) -> UsecaseResponse:
    inf_req = OccupancyInferenceRequest(
        series=req.series,
        sensor_type_ids=req.sensor_type_ids,
        decode_mode=req.decode_mode,
        x_range=req.x_range,
        house_id=req.house_id,
        model_options=req.model_options,
        model_id=req.model_id,
    )
    result = run_occupancy_inference(
        inf_req,
        artifacts_dir=artifacts_dir,
        ckpt_path=ckpt_path,
        chronos_model_path=chronos_model_path,
        device=device,
        cache_dir=cache_dir,
        adapter_module=adapter_module,
        data_dir=data_dir,
        split_result_path=split_result_path,
        house_id=house_id,
        adapter_isolated=adapter_isolated,
        live_timeout_s=live_timeout_s,
        live_binding=live_binding,
    )
    return _build_usecase_response(result)


def _build_usecase_response(result: Any) -> UsecaseResponse:
    """Map a (replay or live) OccupancyInferenceResponse -> the usecase UsecaseResponse.

    The SINGLE response builder shared by the one-shot run_occupancy_usecase and the streaming
    run_occupancy_usecase_stream, so metrics/events/text/llm_prompt + the raw payload are identical
    regardless of which path produced ``result``."""
    occupied = result.label == "occupied"
    status = "ok" if occupied else "warning"
    status_label = "재실" if occupied else "비재실"
    metrics_raw = result.metrics
    auroc = metrics_raw.get("auroc")
    auroc_text = "없음" if auroc is None else f"{auroc:.3f}"
    total_sensors = len(result.sensors) or len(result.active_combo)

    metrics = [
        _metric("재실 확률", f"{result.confidence * 100:.1f}", unit="%", status=status),
        _metric(
            "디코딩 모드", result.decode_mode, status_reason=_decode_reason(result.decode_mode)
        ),
        _metric("활성 센서", f"{metrics_raw.get('active_sensor_count', 0)}/{total_sensors}"),
        _metric("문 이벤트", f"{metrics_raw.get('door_event_count', 0)}", unit="회"),
        _metric(
            "정확도(Acc@0.5)",
            f"{metrics_raw.get('occupancy_accuracy', 0.0) * 100:.1f}",
            unit="%",
        ),
        _metric("AUROC", auroc_text),
    ]

    events = []
    for item in result.events:
        name = str(item.get("event", "stay"))
        display = _EVENT_DISPLAY.get(name, "문 이벤트")
        p_occupy = item.get("p_occupy")
        events.append(
            UsecaseEvent(
                index=int(item.get("index", 0)),
                label=name if name in ("enter", "leave") else "door_event",
                display_label=display,
                severity="ok" if name in ("enter", "leave") else "info",
                value=float(p_occupy) if p_occupy is not None else None,
                timestamp=item.get("timestamp"),
                source="detected",
                description=f"{display} 시점 (p_occupy={float(p_occupy or 0.0):.2f})",
            )
        )

    description = _describe(status_label, result, auroc_text)
    llm_prompt = build_occupancy_llm_prompt(
        house_id=result.house_id,
        label=result.label,
        confidence=result.confidence,
        decode_mode=result.decode_mode,
        metrics=metrics_raw,
        events=result.events,
        sensors=result.sensors,
        active_combo=result.active_combo,
    )
    return UsecaseResponse(
        usecase_id=USECASE_ID,
        title=TITLE,
        kind="classification",
        status=status,
        label=result.label,
        confidence=result.confidence,
        text_description=description,
        metrics=metrics,
        events=events,
        raw={
            "classifier": "occupancy-classifier",
            "mode": result.mode,
            "occupancy": {
                "house_id": result.house_id,
                "decode_mode": result.decode_mode,
                "available_decode_modes": result.available_decode_modes,
                "available_combos": result.available_combos,
                "sensors": result.sensors,
                "active_combo": result.active_combo,
                "metrics": metrics_raw,
                "steps_columns": result.steps_columns,
            },
            "llm_prompt": llm_prompt,
        },
    )


def run_occupancy_from_usecase_request(
    req: UsecaseRequest,
    *,
    artifacts_dir: str | None = None,
    **kwargs: Any,
) -> UsecaseResponse | None:
    """Generic /run shim: a UsecaseResponse if model_options['occupancy'] is present, else None."""
    options = req.model_options.get("occupancy") if isinstance(req.model_options, dict) else None
    if not options:
        return None
    usecase_req = OccupancyUsecaseRequest(
        series=req.series,
        sensor_type_ids=options.get("sensor_type_ids"),
        decode_mode=options.get("decode_mode", "door_reset"),
        x_range=tuple(options["x_range"]) if options.get("x_range") else None,
        house_id=options.get("house_id"),
        model_options=req.model_options,
        model_id=req.model_id,
    )
    return run_occupancy_usecase(usecase_req, artifacts_dir=artifacts_dir, **kwargs)


def _step_events_from_columns(steps_columns: dict, *, chunk_size: int, decode_mode=None):
    """Yield ("ready",{...}) then ("step",{i0,n,columns}) by slicing the per-step arrays.

    The chunking + x-axis derivation match the live wire shape so a REPLAY stream is byte-for-byte
    the same as the live one. Only PER-STEP arrays (length n_total)
    stream; ``ready`` carries n_total + the [x0, x1] window from timestamp_unix when present."""
    import math

    steps = steps_columns if isinstance(steps_columns, dict) else {}
    n_total = len(steps.get("p_occupy")) if isinstance(steps.get("p_occupy"), list) else -1
    if n_total < 0:
        for v in steps.values():
            if isinstance(v, list):
                n_total = len(v)
                break
    if n_total < 0:
        n_total = 0
    step_keys = [k for k, v in steps.items() if isinstance(v, list) and len(v) == n_total]

    ts = steps.get("timestamp_unix")
    has_ts = isinstance(ts, list) and len(ts) == n_total and n_total > 0
    x0 = 0.0
    x1 = float(n_total - 1 if n_total > 0 else 0)
    if has_ts:
        first, last = ts[0], ts[-1]
        if isinstance(first, (int, float)) and math.isfinite(first):
            x0 = float(first)
        if isinstance(last, (int, float)) and math.isfinite(last):
            x1 = float(last)

    yield ("ready", {
        "n_total": n_total, "x0": x0, "x1": x1, "has_ts": bool(has_ts),
        "decode_mode": decode_mode,
    })
    for i0 in range(0, n_total, chunk_size):
        columns = {k: steps[k][i0:i0 + chunk_size] for k in step_keys}
        n = len(next(iter(columns.values()))) if columns else 0
        yield ("step", {"i0": i0, "n": n, "columns": columns})


def _summary_event(response: UsecaseResponse):
    occ = response.raw.get("occupancy") if isinstance(response.raw, dict) else None
    occ = occ if isinstance(occ, dict) else {}
    return ("summary", {
        "label": response.label,
        "confidence": response.confidence,
        "metrics": [m.model_dump(mode="json") for m in response.metrics],
        "events": [e.model_dump(mode="json") for e in response.events],
        "decode_mode": occ.get("decode_mode"),
        "text_description": response.text_description,
    })


def run_occupancy_usecase_stream(
    req: OccupancyUsecaseRequest,
    *,
    should_cancel: Any = None,
    chunk_size: int = 128,
    artifacts_dir: str | None = None,
    ckpt_path: str | None = None,
    chronos_model_path: str | None = None,
    device: str | None = None,
    cache_dir: str | None = None,
    adapter_module: str | None = None,
    data_dir: str | None = None,
    split_result_path: str | None = None,
    house_id: str | None = None,
    adapter_isolated: bool = False,
    live_timeout_s: float = 600.0,
    live_binding: dict | None = None,
):
    """Stream a usecase run as events: ("ready") -> ("step")* -> ("summary") -> ("final").

    LIVE (ckpt_path set): drive LiveBackend.stream_predictions for a TRUE per-step decode, emitting
    a ``step`` per chunk as the bound stream_fn yields, then build the UsecaseResponse from the
    assembled full frame. REPLAY (ckpt_path unset, the committed default): compute the frame exactly
    as run_occupancy_usecase does, then chunk its steps_columns -> identical events. Either way the
    final UsecaseResponse is built via the SAME path run_occupancy_usecase uses (numerics match).
    """
    sensor_ids = frozenset(req.sensor_type_ids) if req.sensor_type_ids else None
    if ckpt_path:
        yield from _stream_live(
            req, sensor_ids, should_cancel=should_cancel, chunk_size=chunk_size,
            ckpt_path=ckpt_path, chronos_model_path=chronos_model_path, device=device,
            cache_dir=cache_dir, adapter_module=adapter_module, data_dir=data_dir,
            split_result_path=split_result_path, house_id=house_id,
            adapter_isolated=adapter_isolated, live_timeout_s=live_timeout_s,
            live_binding=live_binding,
        )
    else:
        response = run_occupancy_usecase(req, artifacts_dir=artifacts_dir)
        occ = response.raw.get("occupancy", {}) if isinstance(response.raw, dict) else {}
        yield from _step_events_from_columns(
            occ.get("steps_columns", {}), chunk_size=chunk_size,
            decode_mode=occ.get("decode_mode"),
        )
        yield _summary_event(response)
        yield ("final", {"response": response})


def _stream_live(
    req: OccupancyUsecaseRequest,
    sensor_ids,
    *,
    should_cancel,
    chunk_size: int,
    ckpt_path: str,
    chronos_model_path,
    device,
    cache_dir,
    adapter_module,
    data_dir,
    split_result_path,
    house_id,
    adapter_isolated,
    live_timeout_s,
    live_binding,
):
    """LIVE per-step branch: stream the decode, emit ready/step as chunks arrive, build the final
    response from the assembled SampleFrame. A cancelled stream ends after the last ``step`` (no
    summary/final), so the caller (which flips should_cancel on client disconnect) stops cleanly."""
    backend = get_live_backend(
        ckpt_path=ckpt_path, chronos_model_path=chronos_model_path, device=device,
        cache_dir=cache_dir, adapter_module=adapter_module, data_dir=data_dir,
        split_result_path=split_result_path, house_id=house_id,
        adapter_isolated=adapter_isolated, live_timeout_s=live_timeout_s,
        live_binding=live_binding,
    )
    ready_sent = False
    next_i0 = 0
    for kind, body in backend.stream_predictions(
        sensor_type_ids=(sorted(sensor_ids) if sensor_ids else None),
        decode_mode=req.decode_mode, should_cancel=should_cancel, chunk_size=chunk_size,
    ):
        if kind == "chunk":
            cols = body.get("columns", {})
            n = len(next(iter(cols.values()))) if cols else 0
            if not ready_sent:
                # n_total is unknown until ("final"); the frontend grows the chart as steps arrive.
                yield ("ready", {"n_total": -1, "x0": 0.0, "x1": 0.0, "has_ts": False})
                ready_sent = True
            i0 = body.get("i0", next_i0)
            next_i0 = i0 + n
            yield ("step", {"i0": i0, "n": n, "columns": cols})
        elif kind == "final":
            df = body.get("frame")
            if df is None:
                df = backend._frame_from_columns(body.get("columns", {}))
            # Match non-stream get_predictions(x_range=...) so LIVE `done` agrees with /infer for a
            # selected range. (`step` events stream the full decode; x_range narrows `done`.)
            df = filter_x_range(df, req.x_range)
            if len(df) == 0:  # same guard as run_occupancy_inference (else iloc[-1] raises below)
                raise ValueError("no decision steps in the selected range")
            inf = build_inference_response(
                df, backend, decode_mode=req.decode_mode, sensor_ids=sensor_ids,
                req_house_id=req.house_id,
            )
            response = _build_usecase_response(inf)
            yield _summary_event(response)
            yield ("final", {"response": response})


def _decode_reason(mode: str) -> str | None:
    if mode == "door_reset":
        return "문 이벤트에서 누적 확률을 0.5로 리셋하는 배포-정합 디코드입니다."
    if mode in ("teacher", "trivial"):
        return "GT를 누설하는 참고용 디코드입니다(배포 금지)."
    return None


def _describe(status_label: str, result: Any, auroc_text: str) -> str:
    metrics_raw = result.metrics
    acc = metrics_raw.get("occupancy_accuracy", 0.0) * 100
    text = (
        f"현재 {status_label} 상태로 판단했습니다(재실 확률 {result.confidence * 100:.1f}%). "
        f"{result.decode_mode} 디코드 기준 정확도 {acc:.1f}%, AUROC {auroc_text}입니다."
    )
    door = metrics_raw.get("door_event_count", 0)
    if door:
        text += f" 선택 구간에서 문 이벤트 {door}회를 확인했습니다."
    return text


def _metric(
    label: str,
    value: str,
    *,
    unit: str | None = None,
    status: str = "info",
    status_reason: str | None = None,
) -> UsecaseMetric:
    return UsecaseMetric(
        label=label, value=value, unit=unit, status=status, status_reason=status_reason
    )
