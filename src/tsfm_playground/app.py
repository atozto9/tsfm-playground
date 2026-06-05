"""FastAPI application factory and CLI entry point."""

from __future__ import annotations

import json
import logging
import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import anyio
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware

from .backends import BackendLoadError, ModelManager
from .config import Settings, settings_from_args
from .forecast import build_input_echo, series_id
from .llm import LlmManager, apply_llm_description, response_with_llm_result
from .schemas import (
    ForecastContext,
    ForecastRequest,
    ForecastResponse,
    ForecastSeriesOut,
    HealthResponse,
    InfoResponse,
    ModelsResponse,
    ParseFileResponse,
    SwitchRequest,
    SwitchResponse,
    TimeSeriesIn,
    UsecaseRequest,
    UsecaseResponse,
    UsecasesResponse,
)
from .sessions import Session, SessionManager
from .ts_parsing import FileParseError, parse_upload
from .usecases import (
    forecast_request_for_usecase,
    list_usecases,
    run_usecase,
    usecase_exists,
    usecase_requires_forecast,
    usecase_uses_llm_description,
)

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
SESSION_COOKIE = "tsfm_session"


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


def _finite_float_list(values: object) -> list[float] | None:
    if not isinstance(values, list) or not values:
        return None
    parsed: list[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        parsed.append(number)
    return parsed


def _temperature_context_options(body: UsecaseRequest) -> dict[str, object]:
    raw = body.model_options.get("temperature_context")
    return raw if isinstance(raw, dict) else {}


def _temperature_sliding_enabled(body: UsecaseRequest) -> bool:
    context = _temperature_context_options(body)
    sliding = context.get("sliding_forecast")
    return isinstance(sliding, dict) and sliding.get("enabled") is True


def _temperature_source_series(body: UsecaseRequest) -> list[TimeSeriesIn]:
    context = _temperature_context_options(body)
    raw_series = context.get("source_series")
    if not isinstance(raw_series, list):
        return list(body.series)
    parsed: list[TimeSeriesIn] = []
    for item in raw_series:
        if not isinstance(item, dict):
            continue
        try:
            parsed.append(TimeSeriesIn.model_validate(item))
        except ValueError:
            continue
    return parsed or list(body.series)


def _temperature_actual_target(context: dict[str, object]) -> dict[str, object] | None:
    raw = context.get("actual_window")
    if not isinstance(raw, dict):
        return None
    values = _finite_float_list(raw.get("values"))
    if not values:
        return None
    start_index = raw.get("start_index")
    if not isinstance(start_index, int) or start_index < 0:
        return None
    timestamps_raw = raw.get("timestamps")
    timestamps = (
        [item for item in timestamps_raw if isinstance(item, str)]
        if isinstance(timestamps_raw, list)
        else []
    )
    if timestamps and len(timestamps) != len(values):
        timestamps = []
    return {
        "start_index": start_index,
        "values": values,
        "timestamps": timestamps,
    }


def _temperature_context_length(body: UsecaseRequest) -> int:
    context = _temperature_context_options(body)
    sliding = context.get("sliding_forecast")
    if isinstance(sliding, dict):
        raw_length = sliding.get("context_length")
        if isinstance(raw_length, int) and raw_length > 0:
            return raw_length
    if body.series:
        return max(1, min(len(series.values) for series in body.series))
    return 1


def _model_options_without_temperature_context(body: UsecaseRequest) -> dict[str, object]:
    model_options = dict(body.model_options)
    model_options.pop("temperature_context", None)
    return model_options


def _slice_series_for_context(
    source_series: list[TimeSeriesIn],
    *,
    start_index: int,
    end_index: int,
) -> list[TimeSeriesIn]:
    sliced: list[TimeSeriesIn] = []
    for series in source_series:
        values = list(series.values)
        if end_index > len(values) or start_index >= end_index:
            continue
        timestamps = (
            series.timestamps[start_index:end_index]
            if series.timestamps and len(series.timestamps) == len(values)
            else None
        )
        sliced.append(
            TimeSeriesIn(
                id=series.id,
                name=series.name,
                values=values[start_index:end_index],
                timestamps=timestamps,
            )
        )
    return sliced


def _forecast_for_usecase(
    manager: ModelManager,
    *,
    model_id: str,
    usecase_id: str,
    body: UsecaseRequest,
) -> ForecastResponse | None:
    if usecase_id == "temperature_anomaly" and _temperature_sliding_enabled(body):
        return _temperature_sliding_forecast(manager, model_id=model_id, body=body)
    forecast_req = forecast_request_for_usecase(body, model_id)
    return manager.forecast(model_id, forecast_req)


def _temperature_sliding_forecast(
    manager: ModelManager,
    *,
    model_id: str,
    body: UsecaseRequest,
) -> ForecastResponse:
    context = _temperature_context_options(body)
    actual = _temperature_actual_target(context)
    if actual is None:
        raise ValueError(
            "temperature sliding forecast requires "
            "temperature_context.actual_window with numeric values and start_index."
        )
    source_series = _temperature_source_series(body)
    if not source_series:
        raise ValueError("temperature sliding forecast requires source series.")

    target_start = int(actual["start_index"])
    values = actual["values"]
    if not isinstance(values, list) or not values:
        raise ValueError("temperature sliding actual_window values must be a non-empty list.")
    if len(values) != body.horizon:
        raise ValueError(
            "temperature sliding actual_window values length must match horizon."
        )
    sliding = context.get("sliding_forecast")
    if not isinstance(sliding, dict):
        raise ValueError("temperature sliding forecast requires sliding_forecast options.")
    target_end = target_start + len(values)
    declared_start = sliding.get("target_start_index")
    declared_end = sliding.get("target_end_index")
    if (
        not isinstance(declared_start, int)
        or not isinstance(declared_end, int)
        or declared_start != target_start
        or declared_end != target_end
    ):
        raise ValueError(
            "temperature sliding target span must match actual_window start_index and length."
        )
    source_lengths = [len(series.values) for series in source_series]
    if not source_lengths or min(source_lengths) <= 0:
        raise ValueError("temperature sliding source series must contain values.")
    if target_start <= 0 or target_end > min(source_lengths):
        raise ValueError("temperature sliding target range is outside the source series.")
    target_indexes = list(range(target_start, target_start + len(values)))
    context_length = _temperature_context_length(body)
    original_lengths = {
        series_id(series, index): len(series.values)
        for index, series in enumerate(source_series)
    }

    forecasts_by_id: dict[str, ForecastSeriesOut] = {}
    context_windows: list[dict[str, int]] = []
    forecast_time_s = 0.0
    first_request: ForecastRequest | None = None
    backend_name = ""
    for target_index in target_indexes:
        context_end = target_index
        context_start = max(0, context_end - context_length)
        request_series = _slice_series_for_context(
            source_series,
            start_index=context_start,
            end_index=context_end,
        )
        if not request_series:
            raise ValueError("temperature sliding context window could not be built.")
        forecast_req = ForecastRequest(
            series=request_series,
            horizon=1,
            quantiles=list(body.quantiles),
            target=body.target,
            covariates=[],
            model_options=_model_options_without_temperature_context(body),
            model_id=model_id,
            context=ForecastContext(
                mode="range",
                start_index=context_start,
                end_index=context_end,
                original_lengths=original_lengths,
            ),
        )
        if first_request is None:
            first_request = forecast_req
        point_response = manager.forecast(model_id, forecast_req)
        backend_name = point_response.backend or backend_name
        forecast_time_s += point_response.forecast_time_s
        context_windows.append(
            {
                "target_index": target_index,
                "context_start_index": context_start,
                "context_end_index": context_end,
            }
        )
        for item in point_response.forecasts:
            out = forecasts_by_id.get(item.id)
            if out is None:
                out = ForecastSeriesOut(
                    id=item.id,
                    name=item.name,
                    point=[],
                    quantiles={key: [] for key in item.quantiles},
                    timestamps=[],
                )
                forecasts_by_id[item.id] = out
            out.point.append(float(item.point[0]) if item.point else 0.0)
            for key, series_values in item.quantiles.items():
                out.quantiles.setdefault(key, []).append(
                    float(series_values[0]) if series_values else 0.0
                )

    if first_request is None or not forecasts_by_id:
        raise ValueError("temperature sliding forecast produced no forecast windows.")

    timestamps = actual.get("timestamps")
    if isinstance(timestamps, list) and timestamps:
        for item in forecasts_by_id.values():
            item.timestamps = list(timestamps)
    else:
        for item in forecasts_by_id.values():
            item.timestamps = None

    return ForecastResponse(
        forecasts=list(forecasts_by_id.values()),
        input_echo=build_input_echo(forecast_request_for_usecase(body, model_id)),
        backend=f"{backend_name or 'forecast'}-sliding",
        model_id=model_id,
        prep_time_s=0.0,
        forecast_time_s=forecast_time_s,
        context=body.context,
        raw={
            "mode": "temperature_sliding_forecast",
            "target_start_index": target_start,
            "target_end_index": target_start + len(values),
            "context_length": context_length,
            "context_windows": context_windows,
        },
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
        },
    }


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

    @app.get("/api/usecases", response_model=UsecasesResponse)
    async def usecases() -> UsecasesResponse:
        return UsecasesResponse(usecases=list_usecases())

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
        if body.horizon > settings.forecast.max_horizon:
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
                        usecase_id=usecase_id,
                        body=body,
                    )
                )
            result = run_usecase(usecase_id, body, forecast=forecast_result)
            if usecase_uses_llm_description(usecase_id):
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
        if body.horizon > settings.forecast.max_horizon:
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
                        usecase_id=usecase_id,
                        body=body,
                    )
                    yield _json_stream_event("forecast", forecast=_model_payload(forecast_result))

                yield _json_stream_event("stage", message="Calculating usecase")
                result = run_usecase(usecase_id, body, forecast=forecast_result)
                yield _json_stream_event("usecase", response=_model_payload(result))

                if usecase_uses_llm_description(usecase_id):
                    prompt = result.raw.get("llm_prompt")
                    if isinstance(prompt, dict):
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
