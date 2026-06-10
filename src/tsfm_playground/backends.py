"""Forecast backend registry and runtime model manager."""

from __future__ import annotations

import importlib
import json
import math
import select
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .config import BackendSettings, ModelEntry, Settings
from .forecast import Timer, build_input_echo, series_id
from .schemas import (
    BackendCapabilities,
    ForecastRequest,
    ForecastResponse,
    ForecastSeriesOut,
    InfoResponse,
    ModelInfo,
    TimeSeriesIn,
)


class BackendLoadError(RuntimeError):
    """Raised when a backend cannot be imported or loaded."""


class ForecastBackend(Protocol):
    name: str
    source_ref: str | None
    capabilities: BackendCapabilities

    def load(self, cfg: BackendSettings) -> None:
        raise NotImplementedError

    def forecast(self, req: ForecastRequest) -> ForecastResponse:
        raise NotImplementedError

    def info_extra(self) -> dict[str, Any]:
        return {}


def _quantile_key(value: float) -> str:
    return f"{value:g}"


def _ensure_library_path(path: str | None) -> None:
    if not path:
        return
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise BackendLoadError(f"library_path does not exist: {resolved}")
    path_text = str(resolved)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)


def _import_symbol(spec: str) -> type:
    if ":" not in spec:
        raise BackendLoadError("adapter_class must use 'module:ClassName' format.")
    module_name, symbol_name = spec.split(":", 1)
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise BackendLoadError(f"Could not import adapter module {module_name!r}: {exc}") from exc
    try:
        symbol = getattr(module, symbol_name)
    except AttributeError as exc:
        raise BackendLoadError(
            f"Adapter class {symbol_name!r} not found in {module_name!r}."
        ) from exc
    if not isinstance(symbol, type):
        raise BackendLoadError(f"Adapter symbol {spec!r} is not a class.")
    return symbol


def _source_ref(cfg: BackendSettings) -> str | None:
    return cfg.model_path or cfg.model_id


def _looks_remote_source(source: str | None) -> bool:
    if not source:
        return False
    expanded = Path(source).expanduser()
    if expanded.exists():
        return False
    if source.startswith(("/", "./", "../", "~")):
        return False
    return "/" in source or source.startswith("hf://")


def _guard_remote_source(cfg: BackendSettings) -> None:
    source = _source_ref(cfg)
    if _looks_remote_source(source) and not cfg.allow_remote_download:
        raise BackendLoadError(
            f"{cfg.name} source {source!r} looks remote. Set allow_remote_download=true "
            "to permit adapter-initiated downloads."
        )


def _resolve_chronos_torch_device(
    requested: str | None,
    torch_module: Any | None = None,
) -> str | None:
    if not requested:
        return None
    normalized = requested.strip().lower()
    if normalized == "cpu":
        return "cpu"
    if torch_module is None:
        try:
            import torch as torch_module
        except ImportError as exc:
            raise BackendLoadError(
                f"chronos2 device {requested!r} requires torch in the runtime environment."
            ) from exc
    if normalized == "auto":
        if _torch_cuda_available(torch_module):
            return "cuda"
        if _torch_mps_available(torch_module):
            return "mps"
        return "cpu"
    if normalized.startswith("cuda") and not _torch_cuda_available(torch_module):
        raise BackendLoadError(
            f"chronos2 device is {requested!r} but PyTorch CUDA is not available."
        )
    if normalized == "mps" and not _torch_mps_available(torch_module):
        raise BackendLoadError(
            "chronos2 device is 'mps' but PyTorch MPS is not available."
        )
    return normalized


def _torch_cuda_available(torch_module: Any) -> bool:
    cuda = getattr(torch_module, "cuda", None)
    return bool(cuda is not None and cuda.is_available())


def _torch_mps_available(torch_module: Any) -> bool:
    backends = getattr(torch_module, "backends", None)
    mps = getattr(backends, "mps", None) if backends is not None else None
    return bool(mps is not None and mps.is_available())


def _apply_chronos_device(model_kwargs: dict[str, Any], device: str | None) -> None:
    if not device or device == "mps" or "device_map" in model_kwargs:
        return
    model_kwargs["device_map"] = device


def _move_chronos_pipeline_to_device(pipeline: Any, device: str | None) -> None:
    if device != "mps":
        return
    model = getattr(pipeline, "model", None)
    if model is None or not hasattr(model, "to"):
        raise BackendLoadError("chronos2 pipeline does not expose a movable model for MPS.")
    model.to(device)


def _empty_torch_device_cache(device: str | None) -> None:
    if not device:
        return
    try:
        import torch
    except ImportError:
        return
    if device.startswith("cuda"):
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and hasattr(cuda, "empty_cache"):
            cuda.empty_cache()
        return
    if device == "mps":
        mps = getattr(torch, "mps", None)
        if mps is not None and hasattr(mps, "empty_cache"):
            mps.empty_cache()


def _coerce_response(raw: Any) -> ForecastResponse:
    if isinstance(raw, ForecastResponse):
        return raw
    if isinstance(raw, dict):
        return ForecastResponse.model_validate(raw)
    raise TypeError("backend forecast() must return ForecastResponse or a compatible dict.")


class FakeForecastBackend:
    """Small deterministic backend used by tests and default local development."""

    name = "fake"
    source_ref = "fake://linear-trend"
    capabilities = BackendCapabilities(
        multivariate=True,
        covariates=False,
        quantiles=True,
        local_library_path=False,
        remote_download=False,
    )

    def load(self, _cfg: BackendSettings) -> None:
        return

    def info_extra(self) -> dict[str, Any]:
        return {"mode": "deterministic linear continuation"}

    def forecast(self, req: ForecastRequest) -> ForecastResponse:
        prep = Timer()
        input_echo = build_input_echo(req)
        prep_time_s = prep.elapsed()
        forecast_timer = Timer()
        forecasts: list[ForecastSeriesOut] = []
        for index, series in enumerate(req.series):
            values = list(series.values)
            finite_values = [value for value in values if math.isfinite(value)]
            if not finite_values:
                finite_values = [0.0]
            diffs = [
                values[i] - values[i - 1]
                for i in range(1, len(values))
                if math.isfinite(values[i]) and math.isfinite(values[i - 1])
            ]
            slope = float(np.mean(diffs[-min(8, len(diffs)):])) if diffs else 0.0
            last = finite_values[-1]
            point = [last + slope * (step + 1) for step in range(req.horizon)]
            residuals = [diff - slope for diff in diffs] or [0.0]
            scale = float(np.std(residuals)) or max(abs(last), 1.0) * 0.02
            quantiles: dict[str, list[float]] = {}
            for quantile in req.quantiles:
                if math.isclose(quantile, 0.5):
                    quantiles[_quantile_key(quantile)] = list(point)
                    continue
                offset = (quantile - 0.5) * 2.0
                quantiles[_quantile_key(quantile)] = [
                    value + offset * scale * math.sqrt(step + 1)
                    for step, value in enumerate(point)
                ]
            forecasts.append(
                ForecastSeriesOut(
                    id=series_id(series, index),
                    name=series.name,
                    point=point,
                    quantiles=quantiles,
                    timestamps=None,
                )
            )

        return ForecastResponse(
            forecasts=forecasts,
            input_echo=input_echo,
            backend=self.name,
            model_id=req.model_id,
            prep_time_s=prep_time_s,
            forecast_time_s=forecast_timer.elapsed(),
            context=req.context,
            raw={"mode": "fake"},
        )


class Chronos2ForecastBackend:
    name = "chronos2"
    capabilities = BackendCapabilities(
        multivariate=True,
        covariates=True,
        quantiles=True,
        local_library_path=True,
        remote_download=False,
    )

    def __init__(self) -> None:
        self.source_ref: str | None = None
        self._pipeline: Any = None
        self._cfg: BackendSettings | None = None
        self._device: str | None = None
        self._predict_kwargs: dict[str, Any] = {}
        self._empty_cache_after_predict = False

    def load(self, cfg: BackendSettings) -> None:
        _ensure_library_path(cfg.library_path)
        _guard_remote_source(cfg)
        source = _source_ref(cfg)
        if not source:
            raise BackendLoadError("chronos2 backend requires model_path or model_id.")
        try:
            from chronos import Chronos2Pipeline
        except ImportError as exc:
            raise BackendLoadError(
                "Could not import Chronos2Pipeline. Provide library_path for a local "
                "chronos-forecasting checkout or install it in the environment."
            ) from exc
        options = dict(cfg.backend_options)
        self._empty_cache_after_predict = bool(options.pop("empty_cache_after_predict", False))
        options.pop("release_after_forecast_for_llm", None)
        self._predict_kwargs = dict(options.pop("predict_kwargs", {}))
        kwargs = dict(options.pop("model_kwargs", {}))
        if options:
            kwargs.update(options)
        device = _resolve_chronos_torch_device(cfg.device)
        _apply_chronos_device(kwargs, device)
        self._pipeline = Chronos2Pipeline.from_pretrained(source, **kwargs)
        _move_chronos_pipeline_to_device(self._pipeline, device)
        self.source_ref = source
        self._cfg = cfg
        self._device = device

    def info_extra(self) -> dict[str, Any]:
        return {"adapter": "Chronos2Pipeline.predict_df", "device": self._device}

    def close(self) -> None:
        self._pipeline = None
        _empty_torch_device_cache(self._device)

    def forecast(self, req: ForecastRequest) -> ForecastResponse:
        if self._pipeline is None:
            raise RuntimeError("chronos2 backend is not loaded.")
        prep = Timer()
        input_echo = build_input_echo(req)
        context_df, future_df = _request_to_dataframe(req)
        prep_time_s = prep.elapsed()
        timer = Timer()
        pred_df = self._pipeline.predict_df(
            context_df,
            future_df=future_df,
            prediction_length=req.horizon,
            quantile_levels=req.quantiles,
            id_column="id",
            timestamp_column="timestamp",
            target=req.target,
            **self._predict_kwargs,
        )
        if self._empty_cache_after_predict:
            _empty_torch_device_cache(self._device)
        forecasts = _forecast_series_from_dataframe(pred_df, req)
        return ForecastResponse(
            forecasts=forecasts,
            input_echo=input_echo,
            backend=self.name,
            model_id=req.model_id,
            prep_time_s=prep_time_s,
            forecast_time_s=timer.elapsed(),
            context=req.context,
            raw={"columns": list(getattr(pred_df, "columns", []))},
        )


_CHRONOS2_SUBPROCESS_SCRIPT = r"""
import json
import sys

import pandas as pd
import torch
from chronos import Chronos2Pipeline

def _torch_cuda_available():
    return bool(getattr(torch, "cuda", None) is not None and torch.cuda.is_available())


def _torch_mps_available():
    backends = getattr(torch, "backends", None)
    mps = getattr(backends, "mps", None) if backends is not None else None
    return bool(mps is not None and mps.is_available())


def _resolve_device(requested):
    if not requested:
        return None
    requested = str(requested).strip().lower()
    if requested == "auto":
        if _torch_cuda_available():
            return "cuda"
        if _torch_mps_available():
            return "mps"
        return "cpu"
    if requested.startswith("cuda") and not _torch_cuda_available():
        raise RuntimeError(f"chronos2 device is {requested!r} but PyTorch CUDA is not available.")
    if requested == "mps" and not _torch_mps_available():
        raise RuntimeError("chronos2 device is 'mps' but PyTorch MPS is not available.")
    return requested


def _move_pipeline_to_device(pipeline, device):
    if device != "mps":
        return
    model = getattr(pipeline, "model", None)
    if model is None or not hasattr(model, "to"):
        raise RuntimeError("chronos2 pipeline does not expose a movable model for MPS.")
    model.to(device)


def _empty_device_cache(device):
    if not device:
        return
    if str(device).startswith("cuda") and getattr(torch, "cuda", None) is not None:
        torch.cuda.empty_cache()
        return
    if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


pipeline = None
pipeline_signature = None


def _handle(payload):
    global pipeline
    global pipeline_signature

    context_df = pd.DataFrame(payload["context_records"])
    context_df[payload["timestamp_column"]] = pd.to_datetime(
        context_df[payload["timestamp_column"]]
    )

    future_records = payload.get("future_records") or []
    future_df = None
    if future_records:
        future_df = pd.DataFrame(future_records)
        future_df[payload["timestamp_column"]] = pd.to_datetime(
            future_df[payload["timestamp_column"]]
        )

    model_kwargs = dict(payload.get("model_kwargs") or {})
    device = _resolve_device(payload.get("device"))
    if device and device != "mps" and "device_map" not in model_kwargs:
        model_kwargs["device_map"] = device

    signature = json.dumps(
        {
            "source": payload["source"],
            "device": device,
            "model_kwargs": model_kwargs,
        },
        sort_keys=True,
        default=str,
    )
    if pipeline is None or pipeline_signature != signature:
        pipeline = Chronos2Pipeline.from_pretrained(payload["source"], **model_kwargs)
        _move_pipeline_to_device(pipeline, device)
        pipeline_signature = signature

    pred_df = pipeline.predict_df(
        context_df,
        future_df=future_df,
        prediction_length=payload["horizon"],
        quantile_levels=payload["quantiles"],
        id_column=payload["id_column"],
        timestamp_column=payload["timestamp_column"],
        target=payload["target"],
        **dict(payload.get("predict_kwargs") or {}),
    )
    out = {
        "columns": list(pred_df.columns),
        "device": device,
        "records": pred_df.to_dict(orient="records"),
    }
    del pred_df
    if payload.get("empty_cache_after_predict"):
        _empty_device_cache(device)
    return out


for line in sys.stdin:
    if not line.strip():
        continue
    try:
        print(json.dumps(_handle(json.loads(line)), default=str), flush=True)
    except BaseException as exc:
        print(
            json.dumps(
                {
                    "error": str(exc),
                    "error_type": exc.__class__.__name__,
                }
            ),
            flush=True,
        )
"""


class Chronos2SubprocessForecastBackend:
    name = "chronos2-isolated"
    capabilities = BackendCapabilities(
        multivariate=True,
        covariates=True,
        quantiles=True,
        local_library_path=False,
        remote_download=True,
    )

    def __init__(self) -> None:
        self.source_ref: str | None = None
        self._cfg: BackendSettings | None = None
        self._uv_command = "uv"
        self._chronos_version = "2.2.2"
        self._transformers_version = "4.57.6"
        self._timeout_s = 300.0
        self._persistent_worker = True
        self._empty_cache_after_predict = False
        self._worker: subprocess.Popen[str] | None = None
        self._worker_lock = threading.Lock()
        self._worker_stderr_tail: deque[str] = deque(maxlen=120)
        self._model_kwargs: dict[str, Any] = {}
        self._predict_kwargs: dict[str, Any] = {}

    def load(self, cfg: BackendSettings) -> None:
        self._stop_worker()
        source = _source_ref(cfg)
        if not source:
            raise BackendLoadError("chronos2-isolated backend requires model_path or model_id.")
        _guard_remote_source(cfg)
        options = dict(cfg.backend_options)
        self._uv_command = str(options.pop("uv_command", "uv"))
        if shutil.which(self._uv_command) is None:
            raise BackendLoadError(f"Could not find uv command: {self._uv_command!r}")
        self._chronos_version = str(options.pop("chronos_version", "2.2.2"))
        self._transformers_version = str(options.pop("transformers_version", "4.57.6"))
        self._timeout_s = float(options.pop("timeout_s", 300.0))
        self._persistent_worker = bool(options.pop("persistent_worker", True))
        self._empty_cache_after_predict = bool(options.pop("empty_cache_after_predict", False))
        options.pop("release_after_forecast_for_llm", None)
        self._model_kwargs = dict(options.pop("model_kwargs", {}))
        self._predict_kwargs = dict(options.pop("predict_kwargs", {}))
        if options:
            self._predict_kwargs.update(options)
        self.source_ref = source
        self._cfg = cfg

    def info_extra(self) -> dict[str, Any]:
        return {
            "adapter": "Chronos2Pipeline.predict_df subprocess",
            "chronos_forecasting": self._chronos_version,
            "transformers": self._transformers_version,
            "configured_device": self._cfg.device if self._cfg else None,
            "persistent_worker": self._persistent_worker,
            "empty_cache_after_predict": self._empty_cache_after_predict,
        }

    def forecast(self, req: ForecastRequest) -> ForecastResponse:
        if self._cfg is None or self.source_ref is None:
            raise RuntimeError("chronos2-isolated backend is not loaded.")
        prep = Timer()
        input_echo = build_input_echo(req)
        context_records, future_records = _request_to_chronos2_records(req)
        payload = {
            "source": self.source_ref,
            "device": self._cfg.device,
            "horizon": req.horizon,
            "quantiles": req.quantiles,
            "target": req.target,
            "id_column": "id",
            "timestamp_column": "timestamp",
            "context_records": context_records,
            "future_records": future_records,
            "model_kwargs": self._model_kwargs,
            "predict_kwargs": self._predict_kwargs,
            "empty_cache_after_predict": self._empty_cache_after_predict,
        }
        prep_time_s = prep.elapsed()
        timer = Timer()
        output = self._run_worker(payload)
        forecasts = _forecast_series_from_records(output["records"], output["columns"], req)
        return ForecastResponse(
            forecasts=forecasts,
            input_echo=input_echo,
            backend=self.name,
            model_id=req.model_id,
            prep_time_s=prep_time_s,
            forecast_time_s=timer.elapsed(),
            context=req.context,
            raw={
                "columns": list(output["columns"]),
                "isolated": {
                    "chronos_forecasting": self._chronos_version,
                    "transformers": self._transformers_version,
                    "device": output.get("device"),
                },
            },
        )

    def _run_worker(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self._persistent_worker:
            return self._run_worker_once(payload)
        return self._run_persistent_worker(payload)

    def close(self) -> None:
        self._stop_worker()

    def _worker_command(self) -> list[str]:
        return [
            self._uv_command,
            "run",
            "--quiet",
            "--isolated",
            "--no-project",
            "--with",
            f"chronos-forecasting=={self._chronos_version}",
            "--with",
            f"transformers=={self._transformers_version}",
            "--with",
            "torch",
            "--with",
            "pandas",
            "--with",
            "accelerate",
            "--with",
            "safetensors",
            "python",
            "-c",
            _CHRONOS2_SUBPROCESS_SCRIPT,
        ]

    def _run_worker_once(self, payload: dict[str, Any]) -> dict[str, Any]:
        cmd = self._worker_command()
        try:
            completed = subprocess.run(
                cmd,
                input=json.dumps(payload) + "\n",
                text=True,
                capture_output=True,
                check=True,
                timeout=self._timeout_s,
            )
        except subprocess.CalledProcessError as exc:
            stderr = exc.stderr.strip() or exc.stdout.strip()
            raise RuntimeError(f"chronos2 isolated worker failed: {stderr}") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"chronos2 isolated worker timed out after {self._timeout_s:g}s"
            ) from exc
        return self._decode_worker_line(completed.stdout)

    def _run_persistent_worker(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._worker_lock:
            for attempt in range(2):
                worker = self._ensure_worker()
                if worker.stdin is None or worker.stdout is None:
                    self._stop_worker()
                    raise RuntimeError("chronos2 isolated worker pipes are unavailable.")
                try:
                    worker.stdin.write(json.dumps(payload) + "\n")
                    worker.stdin.flush()
                except (BrokenPipeError, OSError):
                    self._stop_worker()
                    if attempt == 0:
                        continue
                    raise RuntimeError(
                        "chronos2 isolated worker stopped before accepting input."
                    ) from None

                deadline = time.monotonic() + self._timeout_s
                while True:
                    remaining_s = max(0.0, deadline - time.monotonic())
                    readable, _, _ = select.select([worker.stdout], [], [], remaining_s)
                    if not readable:
                        self._stop_worker()
                        raise RuntimeError(
                            f"chronos2 isolated worker timed out after {self._timeout_s:g}s"
                        )
                    line = worker.stdout.readline()
                    if line:
                        output = self._decode_worker_stdout_line(line)
                        if output is not None:
                            return output
                        continue
                    break

                self._stop_worker()
                stderr = self._read_worker_stderr()
                if attempt == 0:
                    continue
                raise RuntimeError(f"chronos2 isolated worker exited without output: {stderr}")
        raise RuntimeError("chronos2 isolated worker did not return a forecast.")

    def _ensure_worker(self) -> subprocess.Popen[str]:
        if self._worker is not None and self._worker.poll() is None:
            return self._worker
        self._worker_stderr_tail.clear()
        self._worker = subprocess.Popen(
            self._worker_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._start_worker_stderr_drain(self._worker)
        return self._worker

    def _stop_worker(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is None or worker.poll() is not None:
            return
        try:
            worker.terminate()
            worker.wait(timeout=2)
        except Exception:
            try:
                worker.kill()
            except Exception:
                pass

    def _start_worker_stderr_drain(self, worker: subprocess.Popen[str]) -> None:
        if worker.stderr is None:
            return

        def drain() -> None:
            assert worker.stderr is not None
            try:
                for line in worker.stderr:
                    self._worker_stderr_tail.append(line.rstrip())
            except Exception:
                return

        threading.Thread(target=drain, daemon=True).start()

    def _read_worker_stderr(self) -> str:
        return "\n".join(self._worker_stderr_tail).strip()

    def _decode_worker_line(self, output_text: str) -> dict[str, Any]:
        lines = [line for line in output_text.splitlines() if line.strip()]
        if not lines:
            raise RuntimeError("chronos2 isolated worker returned no output.")
        output = self._decode_worker_stdout_line(lines[-1])
        if output is None:
            raise RuntimeError(
                f"chronos2 isolated worker returned invalid JSON: {lines[-1][:500]}"
            )
        return output

    def _decode_worker_stdout_line(self, output_text: str) -> dict[str, Any] | None:
        try:
            output = json.loads(output_text)
        except json.JSONDecodeError:
            self._worker_stderr_tail.append(f"stdout: {output_text.rstrip()[:500]}")
            return None
        if "error" in output:
            error_type = output.get("error_type") or "RuntimeError"
            raise RuntimeError(
                f"chronos2 isolated worker failed with {error_type}: {output['error']}"
            )
        return output

    def __del__(self) -> None:
        self._stop_worker()


def _request_to_dataframe(req: ForecastRequest):
    try:
        import pandas as pd
    except ImportError as exc:
        raise BackendLoadError("Chronos-2 dataframe adapter requires pandas.") from exc

    context_rows: list[dict[str, Any]] = []
    future_rows_by_series: dict[str, dict[int, dict[str, Any]]] = {}
    series_by_id: dict[str, TimeSeriesIn] = {}
    for series_index, series in enumerate(req.series):
        sid = series_id(series, series_index)
        series_by_id[sid] = series
        for value_index, value in enumerate(series.values):
            timestamp = (
                series.timestamps[value_index]
                if series.timestamps is not None
                else pd.Timestamp("2000-01-01") + pd.Timedelta(days=value_index)
            )
            context_rows.append(
                {"id": sid, "timestamp": timestamp, req.target: value, "_position": value_index}
            )

    for covariate in req.covariates:
        target_ids = (
            [covariate.series_id]
            if covariate.series_id is not None
            else [series_id(series, index) for index, series in enumerate(req.series)]
        )
        if covariate.alignment == "past":
            for row in context_rows:
                if row["id"] in target_ids:
                    series = series_by_id[row["id"]]
                    pos = min(row["_position"], len(series.values) - 1, len(covariate.values) - 1)
                    row[covariate.name] = covariate.values[pos]
        else:
            for sid in target_ids:
                series = series_by_id[sid]
                for step, value in enumerate(covariate.values):
                    timestamp = (
                        covariate.timestamps[step]
                        if covariate.timestamps is not None
                        else pd.Timestamp("2000-01-01")
                        + pd.Timedelta(days=len(series.values) + step)
                    )
                    future_rows_by_series.setdefault(sid, {}).setdefault(
                        step,
                        {"id": sid, "timestamp": timestamp},
                    )
                    future_rows_by_series[sid][step][covariate.name] = value

    for row in context_rows:
        row.pop("_position", None)
    future_rows = [
        row
        for step_rows in future_rows_by_series.values()
        for _step, row in sorted(step_rows.items())
    ]
    return pd.DataFrame(context_rows), pd.DataFrame(future_rows) if future_rows else None


def _synthetic_timestamp(index: int) -> str:
    return (date(2000, 1, 1) + timedelta(days=index)).isoformat()


def _series_timestamp(series: TimeSeriesIn, index: int) -> str:
    if series.timestamps is not None:
        return series.timestamps[index]
    return _synthetic_timestamp(index)


def _request_to_chronos2_records(
    req: ForecastRequest,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    context_rows: list[dict[str, Any]] = []
    future_rows_by_series: dict[str, dict[int, dict[str, Any]]] = {}
    series_by_id: dict[str, TimeSeriesIn] = {}
    for series_index, series in enumerate(req.series):
        sid = series_id(series, series_index)
        series_by_id[sid] = series
        for value_index, value in enumerate(series.values):
            context_rows.append(
                {
                    "id": sid,
                    "timestamp": _series_timestamp(series, value_index),
                    req.target: value,
                    "_position": value_index,
                }
            )

    for covariate in req.covariates:
        target_ids = (
            [covariate.series_id]
            if covariate.series_id is not None
            else [series_id(series, index) for index, series in enumerate(req.series)]
        )
        if covariate.alignment == "past":
            for row in context_rows:
                if row["id"] in target_ids:
                    series = series_by_id[row["id"]]
                    pos = min(row["_position"], len(series.values) - 1, len(covariate.values) - 1)
                    row[covariate.name] = covariate.values[pos]
        else:
            for sid in target_ids:
                series = series_by_id[sid]
                for step, value in enumerate(covariate.values):
                    timestamp = (
                        covariate.timestamps[step]
                        if covariate.timestamps is not None
                        else _synthetic_timestamp(len(series.values) + step)
                    )
                    future_rows_by_series.setdefault(sid, {}).setdefault(
                        step,
                        {"id": sid, "timestamp": timestamp},
                    )
                    future_rows_by_series[sid][step][covariate.name] = value

    for row in context_rows:
        row.pop("_position", None)
    future_rows = [
        row
        for step_rows in future_rows_by_series.values()
        for _step, row in sorted(step_rows.items())
    ]
    return context_rows, future_rows


def _find_column(columns: list[Any], value: float) -> Any | None:
    candidates = {value, str(value), f"{value:g}", f"q{value:g}", f"quantile_{value:g}"}
    for column in columns:
        if column in candidates or str(column) in candidates:
            return column
    return None


def _forecast_series_from_dataframe(pred_df: Any, req: ForecastRequest) -> list[ForecastSeriesOut]:
    columns = list(pred_df.columns)
    if "predictions" in columns:
        point_column = "predictions"
    elif "mean" in columns:
        point_column = "mean"
    else:
        point_column = _find_column(columns, 0.5) or _find_column(
            columns,
            min(req.quantiles, key=lambda value: abs(value - 0.5)),
        )
    out: list[ForecastSeriesOut] = []
    for index, series in enumerate(req.series):
        sid = series_id(series, index)
        rows = pred_df[pred_df["id"] == sid].head(req.horizon)
        point = [float(value) for value in rows[point_column].tolist()] if point_column else []
        quantiles: dict[str, list[float]] = {}
        for quantile in req.quantiles:
            column = _find_column(columns, quantile)
            if column is not None:
                quantiles[_quantile_key(quantile)] = [
                    float(value) for value in rows[column].tolist()
                ]
        out.append(
            ForecastSeriesOut(
                id=sid,
                name=series.name,
                point=point,
                quantiles=quantiles,
                timestamps=[str(value) for value in rows["timestamp"].tolist()]
                if series.timestamps is not None and "timestamp" in columns
                else None,
            )
        )
    return out


def _forecast_series_from_records(
    records: list[dict[str, Any]],
    columns: list[Any],
    req: ForecastRequest,
) -> list[ForecastSeriesOut]:
    if "predictions" in columns:
        point_column = "predictions"
    elif "mean" in columns:
        point_column = "mean"
    else:
        point_column = _find_column(columns, 0.5) or _find_column(
            columns,
            min(req.quantiles, key=lambda value: abs(value - 0.5)),
        )
    out: list[ForecastSeriesOut] = []
    for index, series in enumerate(req.series):
        sid = series_id(series, index)
        rows = [row for row in records if row.get("id") == sid][: req.horizon]
        point = [float(row[point_column]) for row in rows] if point_column else []
        quantiles: dict[str, list[float]] = {}
        for quantile in req.quantiles:
            column = _find_column(columns, quantile)
            if column is not None:
                quantiles[_quantile_key(quantile)] = [float(row[column]) for row in rows]
        out.append(
            ForecastSeriesOut(
                id=sid,
                name=series.name,
                point=point,
                quantiles=quantiles,
                timestamps=[str(row["timestamp"]) for row in rows]
                if series.timestamps is not None and "timestamp" in columns
                else None,
            )
        )
    return out


class TimesFMForecastBackend:
    name = "timesfm"
    capabilities = BackendCapabilities(
        multivariate=False,
        covariates=False,
        quantiles=True,
        local_library_path=True,
        remote_download=False,
    )

    def __init__(self) -> None:
        self.source_ref: str | None = None
        self._model: Any = None
        self._timesfm: Any = None

    def load(self, cfg: BackendSettings) -> None:
        _ensure_library_path(cfg.library_path)
        _guard_remote_source(cfg)
        source = _source_ref(cfg)
        if not source:
            raise BackendLoadError("timesfm backend requires model_path or model_id.")
        try:
            timesfm = importlib.import_module("timesfm")
        except ImportError as exc:
            raise BackendLoadError(
                "Could not import timesfm. Provide library_path for a local TimesFM checkout "
                "or install it in the environment."
            ) from exc
        class_name = str(cfg.backend_options.get("class_name", "TimesFM_2p5_200M_torch"))
        model_cls = getattr(timesfm, class_name, None)
        if model_cls is None:
            raise BackendLoadError(f"timesfm class {class_name!r} was not found.")
        self._model = model_cls.from_pretrained(source)
        forecast_config = cfg.backend_options.get("forecast_config")
        if forecast_config and hasattr(self._model, "compile"):
            config_cls = getattr(timesfm, "ForecastConfig", None)
            self._model.compile(config_cls(**forecast_config) if config_cls else forecast_config)
        self._timesfm = timesfm
        self.source_ref = source

    def info_extra(self) -> dict[str, Any]:
        return {"adapter": "TimesFM forecast"}

    def forecast(self, req: ForecastRequest) -> ForecastResponse:
        if self._model is None:
            raise RuntimeError("timesfm backend is not loaded.")
        prep = Timer()
        input_echo = build_input_echo(req)
        inputs = [np.asarray(series.values, dtype=float) for series in req.series]
        prep_time_s = prep.elapsed()
        timer = Timer()
        raw = self._model.forecast(inputs=inputs, horizon=req.horizon)
        point_raw, quantile_raw = raw if isinstance(raw, tuple) else (raw, None)
        forecasts = _forecast_series_from_arrays(point_raw, quantile_raw, req)
        return ForecastResponse(
            forecasts=forecasts,
            input_echo=input_echo,
            backend=self.name,
            model_id=req.model_id,
            prep_time_s=prep_time_s,
            forecast_time_s=timer.elapsed(),
            context=req.context,
            raw={"adapter": "timesfm"},
        )


def _forecast_series_from_arrays(
    point_raw: Any,
    quantile_raw: Any,
    req: ForecastRequest,
) -> list[ForecastSeriesOut]:
    points = np.asarray(point_raw, dtype=float)
    quantiles_arr = None if quantile_raw is None else np.asarray(quantile_raw, dtype=float)
    out: list[ForecastSeriesOut] = []
    for index, series in enumerate(req.series):
        sid = series_id(series, index)
        point = (
            points[index, : req.horizon].tolist()
            if points.ndim > 1
            else points[: req.horizon].tolist()
        )
        quantiles: dict[str, list[float]] = {}
        if quantiles_arr is not None and quantiles_arr.ndim >= 3:
            available = [
                round(value, 1)
                for value in np.linspace(0.1, 0.9, quantiles_arr.shape[-1])
            ]
            for quantile in req.quantiles:
                q_index = min(range(len(available)), key=lambda pos: abs(available[pos] - quantile))
                quantiles[_quantile_key(quantile)] = quantiles_arr[
                    index,
                    : req.horizon,
                    q_index,
                ].tolist()
        out.append(ForecastSeriesOut(id=sid, name=series.name, point=point, quantiles=quantiles))
    return out


class CustomForecastBackend:
    name = "custom"
    capabilities = BackendCapabilities(
        multivariate=True,
        covariates=True,
        quantiles=True,
        local_library_path=True,
        remote_download=False,
    )

    def __init__(self) -> None:
        self.source_ref: str | None = None
        self._adapter: Any = None

    def load(self, cfg: BackendSettings) -> None:
        _ensure_library_path(cfg.library_path)
        if not cfg.adapter_class:
            raise BackendLoadError("custom backend requires adapter_class.")
        adapter_cls = _import_symbol(cfg.adapter_class)
        self._adapter = adapter_cls()
        if hasattr(self._adapter, "load"):
            self._adapter.load(cfg)
        self.source_ref = _source_ref(cfg) or cfg.adapter_class
        capabilities = getattr(self._adapter, "capabilities", None)
        if capabilities is not None:
            self.capabilities = BackendCapabilities.model_validate(capabilities)

    def info_extra(self) -> dict[str, Any]:
        if self._adapter is not None and hasattr(self._adapter, "info"):
            info = self._adapter.info()
            return dict(info) if isinstance(info, dict) else {"info": info}
        return {"adapter": "custom"}

    def forecast(self, req: ForecastRequest) -> ForecastResponse:
        if self._adapter is None:
            raise RuntimeError("custom backend is not loaded.")
        return _coerce_response(self._adapter.forecast(req))


BACKENDS: dict[str, type] = {
    "fake": FakeForecastBackend,
    "chronos2": Chronos2ForecastBackend,
    "chronos2-isolated": Chronos2SubprocessForecastBackend,
    "timesfm": TimesFMForecastBackend,
    "custom": CustomForecastBackend,
}


def load_backend_from_settings(cfg: BackendSettings) -> ForecastBackend:
    if cfg.adapter_class and cfg.name not in BACKENDS:
        backend: ForecastBackend = CustomForecastBackend()
    else:
        backend_cls = BACKENDS.get(cfg.name)
        if backend_cls is None:
            raise BackendLoadError(f"Unknown backend {cfg.name!r}. Available: {sorted(BACKENDS)}")
        backend = backend_cls()
    backend.load(cfg)
    return backend


def _close_backend(backend: ForecastBackend) -> None:
    close = getattr(backend, "close", None)
    if callable(close):
        close()


def _capabilities_for_entry(entry: ModelEntry) -> BackendCapabilities:
    backend_cls = BACKENDS.get(entry.backend)
    capabilities = getattr(backend_cls, "capabilities", None)
    if capabilities is None:
        return BackendCapabilities()
    return BackendCapabilities.model_validate(capabilities)


@dataclass
class ModelSlot:
    entry: ModelEntry
    backend: ForecastBackend | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)
    load_error: str | None = None

    @property
    def loaded(self) -> bool:
        return self.backend is not None


class ModelManager:
    def __init__(self, entries: list[ModelEntry]) -> None:
        if not entries:
            raise ValueError("at least one model entry is required.")
        self._slots = {entry.id: ModelSlot(entry=entry) for entry in entries}
        self.default_model_id = entries[0].id

    @classmethod
    def from_settings(cls, settings: Settings) -> ModelManager:
        if settings.models:
            entries = settings.models
        else:
            entries = [
                ModelEntry(
                    id="default",
                    label=settings.backend.name,
                    backend=settings.backend.name,
                    model_path=settings.backend.model_path,
                    model_id=settings.backend.model_id,
                    library_path=settings.backend.library_path,
                    adapter_class=settings.backend.adapter_class,
                    device=settings.backend.device,
                    allow_remote_download=settings.backend.allow_remote_download,
                    backend_options=dict(settings.backend.backend_options),
                    preload=True,
                )
            ]
        return cls(entries)

    def load_initial(self) -> None:
        for model_id, slot in self._slots.items():
            if slot.entry.preload:
                self.ensure_loaded(model_id)

    def ensure_loaded(self, model_id: str) -> ForecastBackend:
        slot = self._slot(model_id)
        with slot.lock:
            if slot.backend is not None:
                return slot.backend
            try:
                slot.backend = load_backend_from_settings(slot.entry.to_backend_settings())
                slot.load_error = None
            except Exception as exc:
                slot.load_error = str(exc)
                raise
            return slot.backend

    def forecast(self, model_id: str, req: ForecastRequest) -> ForecastResponse:
        slot = self._slot(model_id)
        with slot.lock:
            backend = self.ensure_loaded(model_id)
            response = backend.forecast(req)
            if response.context is None:
                response = response.model_copy(update={"context": req.context})
            return response

    def release(self, model_id: str) -> bool:
        slot = self._slot(model_id)
        with slot.lock:
            backend = slot.backend
            if backend is None:
                return False
            _close_backend(backend)
            slot.backend = None
            return True

    def release_for_llm(self, model_id: str) -> bool:
        slot = self._slot(model_id)
        if not bool(slot.entry.backend_options.get("release_after_forecast_for_llm", False)):
            return False
        return self.release(model_id)

    def list_models(self, active_model_id: str) -> list[ModelInfo]:
        return [
            ModelInfo(
                id=model_id,
                label=slot.entry.label,
                backend=slot.entry.backend,
                active=model_id == active_model_id,
                loaded=slot.loaded,
                source_ref=(
                    slot.backend.source_ref
                    if slot.backend is not None
                    else slot.entry.model_path or slot.entry.model_id
                ),
            )
            for model_id, slot in self._slots.items()
        ]

    def switch_model(self, model_id: str) -> ModelEntry:
        self.ensure_loaded(model_id)
        return self._slot(model_id).entry

    def info(self, model_id: str, defaults: dict[str, Any]) -> InfoResponse:
        slot = self._slot(model_id)
        backend = slot.backend
        if backend is not None:
            return InfoResponse(
                backend=backend.name,
                model_id=model_id,
                source_ref=backend.source_ref,
                loaded=True,
                capabilities=backend.capabilities,
                defaults=defaults,
                extra=backend.info_extra(),
            )
        return InfoResponse(
            backend=slot.entry.backend,
            model_id=model_id,
            source_ref=slot.entry.model_path or slot.entry.model_id,
            loaded=False,
            capabilities=_capabilities_for_entry(slot.entry),
            defaults=defaults,
            extra={"load_error": slot.load_error} if slot.load_error else {},
        )

    def _slot(self, model_id: str) -> ModelSlot:
        try:
            return self._slots[model_id]
        except KeyError as exc:
            raise KeyError(
                f"Unknown model_id {model_id!r}. Available: {sorted(self._slots)}"
            ) from exc
