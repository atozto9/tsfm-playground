from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tsfm_playground import backends as backend_module
from tsfm_playground.backends import (
    ModelManager,
    _forecast_series_from_dataframe,
    load_backend_from_settings,
)
from tsfm_playground.config import BackendSettings
from tsfm_playground.schemas import ForecastRequest


class FakeTorchBackend:
    def __init__(self, *, cuda: bool = False, mps: bool = False) -> None:
        self.cuda = type("Cuda", (), {"is_available": staticmethod(lambda: cuda)})()
        self.backends = type(
            "Backends",
            (),
            {
                "mps": type(
                    "Mps",
                    (),
                    {"is_available": staticmethod(lambda: mps)},
                )()
            },
        )()


def test_chronos2_device_auto_prefers_cuda_then_mps_then_cpu():
    assert backend_module._resolve_chronos_torch_device(
        "auto",
        FakeTorchBackend(cuda=True, mps=True),
    ) == "cuda"
    assert backend_module._resolve_chronos_torch_device(
        "auto",
        FakeTorchBackend(cuda=False, mps=True),
    ) == "mps"
    assert backend_module._resolve_chronos_torch_device(
        "auto",
        FakeTorchBackend(cuda=False, mps=False),
    ) == "cpu"


def test_chronos2_mps_device_moves_pipeline_without_device_map(tmp_path: Path, monkeypatch):
    package = tmp_path / "chronos"
    package.mkdir()
    (package / "__init__.py").write_text(
        """
class Model:
    moved_to = None

    def to(self, device):
        self.__class__.moved_to = device


class Chronos2Pipeline:
    calls = []

    def __init__(self):
        self.model = Model()

    @classmethod
    def from_pretrained(cls, source, **kwargs):
        cls.calls.append((source, kwargs))
        return cls()
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "chronos", raising=False)
    monkeypatch.setattr(
        backend_module,
        "_resolve_chronos_torch_device",
        lambda _requested: "mps",
    )

    backend = load_backend_from_settings(
        BackendSettings(
            name="chronos2",
            library_path=str(tmp_path),
            model_path="/tmp/chronos-2",
            device="auto",
        )
    )

    chronos = sys.modules["chronos"]
    assert chronos.Chronos2Pipeline.calls == [("/tmp/chronos-2", {})]
    assert chronos.Model.moved_to == "mps"
    assert backend.info_extra()["device"] == "mps"


def test_custom_backend_loads_from_library_path(tmp_path: Path):
    package = tmp_path / "custom_pkg"
    package.mkdir()
    (package / "__init__.py").write_text(
        """
from tsfm_playground.schemas import BackendCapabilities, ForecastResponse, ForecastSeriesOut
from tsfm_playground.forecast import build_input_echo

class Adapter:
    capabilities = {"multivariate": True, "covariates": False, "quantiles": True}

    def load(self, cfg):
        self.cfg = cfg

    def info(self):
        return {"loaded_from": self.cfg.model_path}

    def forecast(self, req):
        return ForecastResponse(
            forecasts=[
                ForecastSeriesOut(
                    id=req.series[0].id or "series_0",
                    point=[1.0] * req.horizon,
                )
            ],
            input_echo=build_input_echo(req),
            backend="custom",
            model_id=req.model_id,
            prep_time_s=0.0,
            forecast_time_s=0.0,
        )
""",
        encoding="utf-8",
    )

    try:
        backend = load_backend_from_settings(
            BackendSettings(
                name="custom",
                library_path=str(tmp_path),
                adapter_class="custom_pkg:Adapter",
                model_path="/tmp/model",
            )
        )
        resp = backend.forecast(
            ForecastRequest(
                series=[{"id": "a", "values": [1.0, 2.0]}],
                horizon=2,
                quantiles=[0.5],
            )
        )
    finally:
        sys.path = [path for path in sys.path if path != str(tmp_path)]

    assert backend.info_extra()["loaded_from"] == "/tmp/model"
    assert resp.forecasts[0].point == [1.0, 1.0]


def test_chronos2_backend_loads_from_optional_library_path(tmp_path: Path, monkeypatch):
    package = tmp_path / "chronos"
    package.mkdir()
    (package / "__init__.py").write_text(
        """
class Chronos2Pipeline:
    calls = []

    @classmethod
    def from_pretrained(cls, source, **kwargs):
        cls.calls.append((source, kwargs))
        return cls()
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "chronos", raising=False)

    backend = load_backend_from_settings(
        BackendSettings(
            name="chronos2",
            library_path=str(tmp_path),
            model_path="/tmp/chronos-2",
            device="cpu",
            backend_options={"attn_implementation": "eager"},
        )
    )

    chronos = sys.modules["chronos"]
    assert backend.source_ref == "/tmp/chronos-2"
    assert backend.info_extra()["adapter"] == "Chronos2Pipeline.predict_df"
    assert chronos.Chronos2Pipeline.calls == [
        (
            "/tmp/chronos-2",
            {"attn_implementation": "eager", "device_map": "cpu"},
        )
    ]


def test_chronos2_backend_splits_model_and_predict_kwargs(tmp_path: Path, monkeypatch):
    package = tmp_path / "chronos"
    package.mkdir()
    (package / "__init__.py").write_text(
        """
class Chronos2Pipeline:
    load_calls = []
    predict_calls = []

    @classmethod
    def from_pretrained(cls, source, **kwargs):
        cls.load_calls.append((source, kwargs))
        return cls()

    def predict_df(self, df, **kwargs):
        import pandas as pd
        self.__class__.predict_calls.append(kwargs)
        return pd.DataFrame([
            {
                "id": "a",
                "timestamp": "2026-01-03",
                "target_name": "value",
                "predictions": 10.0,
                "0.5": 10.0,
            }
        ])
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "chronos", raising=False)

    backend = load_backend_from_settings(
        BackendSettings(
            name="chronos2",
            library_path=str(tmp_path),
            model_path="/tmp/chronos-2",
            device="cpu",
            backend_options={
                "model_kwargs": {"attn_implementation": "eager"},
                "predict_kwargs": {"batch_size": 16, "context_length": 512},
            },
        )
    )
    resp = backend.forecast(
        ForecastRequest(
            model_id="chronos2-amazon",
            series=[
                {
                    "id": "a",
                    "values": [1.0, 2.0],
                    "timestamps": ["2026-01-01", "2026-01-02"],
                }
            ],
            horizon=1,
            quantiles=[0.5],
        )
    )

    chronos = sys.modules["chronos"]
    assert chronos.Chronos2Pipeline.load_calls == [
        (
            "/tmp/chronos-2",
            {"attn_implementation": "eager", "device_map": "cpu"},
        )
    ]
    assert chronos.Chronos2Pipeline.predict_calls[0]["batch_size"] == 16
    assert chronos.Chronos2Pipeline.predict_calls[0]["context_length"] == 512
    assert resp.forecasts[0].point == [10.0]


def test_chronos2_isolated_backend_uses_pinned_worker(monkeypatch):
    calls = {}

    def fail_dataframe_adapter(_req):
        raise AssertionError("isolated backend must not require pandas in the server process")

    def fake_run(cmd, input, text, capture_output, check, timeout):
        calls["cmd"] = cmd
        calls["input"] = json.loads(input)
        calls["timeout"] = timeout
        output = {
            "columns": ["id", "timestamp", "target_name", "predictions", "0.5"],
            "device": "cpu",
            "records": [
                {
                    "id": "a",
                    "timestamp": "2026-01-03",
                    "target_name": "value",
                    "predictions": 10.0,
                    "0.5": 10.0,
                },
                {
                    "id": "a",
                    "timestamp": "2026-01-04",
                    "target_name": "value",
                    "predictions": 11.0,
                    "0.5": 11.0,
                },
            ],
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(output), stderr="")

    monkeypatch.setattr(backend_module.shutil, "which", lambda _cmd: "/bin/uv")
    monkeypatch.setattr(backend_module.subprocess, "run", fake_run)
    monkeypatch.setattr(backend_module, "_request_to_dataframe", fail_dataframe_adapter)

    backend = load_backend_from_settings(
        BackendSettings(
            name="chronos2-isolated",
            model_id="amazon/chronos-2",
            device="cpu",
            allow_remote_download=True,
            backend_options={
                "chronos_version": "2.2.2",
                "transformers_version": "4.57.6",
                "timeout_s": 123,
                "persistent_worker": False,
                "predict_kwargs": {"batch_size": 16},
                "empty_cache_after_predict": True,
            },
        )
    )
    resp = backend.forecast(
        ForecastRequest(
            model_id="chronos2-amazon",
            series=[
                {
                    "id": "a",
                    "values": [1.0, 2.0],
                    "timestamps": ["2026-01-01", "2026-01-02"],
                }
            ],
            horizon=2,
            quantiles=[0.5],
        )
    )

    assert resp.backend == "chronos2-isolated"
    assert resp.forecasts[0].point == [10.0, 11.0]
    assert resp.forecasts[0].timestamps == ["2026-01-03", "2026-01-04"]
    assert "chronos-forecasting==2.2.2" in calls["cmd"]
    assert "transformers==4.57.6" in calls["cmd"]
    assert calls["input"]["device"] == "cpu"
    assert calls["input"]["context_records"] == [
        {"id": "a", "timestamp": "2026-01-01", "value": 1.0},
        {"id": "a", "timestamp": "2026-01-02", "value": 2.0},
    ]
    assert calls["input"]["predict_kwargs"] == {"batch_size": 16}
    assert calls["input"]["empty_cache_after_predict"] is True
    assert calls["timeout"] == 123
    assert resp.raw["isolated"]["device"] == "cpu"


def test_chronos2_isolated_backend_reuses_persistent_worker(monkeypatch):
    workers = []

    class FakeWorkerStdin:
        def __init__(self, worker):
            self.worker = worker

        def write(self, text):
            self.worker.payloads.append(json.loads(text))
            return len(text)

        def flush(self):
            return None

    class FakeWorkerStdout:
        def __init__(self, worker):
            self.worker = worker

        def readline(self):
            step = len(self.worker.payloads)
            output = {
                "columns": ["id", "timestamp", "target_name", "predictions", "0.5"],
                "device": "mps",
                "records": [
                    {
                        "id": "a",
                        "timestamp": f"2026-01-0{step + 2}",
                        "target_name": "value",
                        "predictions": 20.0 + step,
                        "0.5": 20.0 + step,
                    }
                ],
            }
            return json.dumps(output) + "\n"

        def fileno(self):
            return 0

    class FakeWorker:
        def __init__(self, cmd, **_kwargs):
            self.cmd = cmd
            self.payloads = []
            self.stdin = FakeWorkerStdin(self)
            self.stdout = FakeWorkerStdout(self)
            self.stderr = None
            self.returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

        def wait(self, timeout=None):
            self.returncode = -15

        def kill(self):
            self.returncode = -9

    def fake_popen(cmd, **kwargs):
        worker = FakeWorker(cmd, **kwargs)
        workers.append(worker)
        return worker

    monkeypatch.setattr(backend_module.shutil, "which", lambda _cmd: "/bin/uv")
    monkeypatch.setattr(backend_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        backend_module.select,
        "select",
        lambda readable, _writable, _errors, _timeout: (readable, [], []),
    )

    backend = load_backend_from_settings(
        BackendSettings(
            name="chronos2-isolated",
            model_id="amazon/chronos-2",
            device="auto",
            allow_remote_download=True,
            backend_options={"timeout_s": 123},
        )
    )

    request = ForecastRequest(
        model_id="chronos2-amazon",
        series=[
            {
                "id": "a",
                "values": [1.0, 2.0],
                "timestamps": ["2026-01-01", "2026-01-02"],
            }
        ],
        horizon=1,
        quantiles=[0.5],
    )
    first = backend.forecast(request)
    second = backend.forecast(request)

    assert len(workers) == 1
    assert len(workers[0].payloads) == 2
    assert workers[0].payloads[0]["device"] == "auto"
    assert first.forecasts[0].point == [21.0]
    assert second.forecasts[0].point == [22.0]
    assert second.raw["isolated"]["device"] == "mps"


def test_model_manager_releases_backend_only_when_configured_for_llm(monkeypatch):
    class ReleasableBackend:
        name = "fake"
        source_ref = "fake://release"
        capabilities = backend_module.BackendCapabilities()
        closed = False

        def load(self, _cfg):
            return None

        def close(self):
            self.closed = True

        def forecast(self, req):
            raise AssertionError("forecast is not needed")

    created = []

    def fake_load(_cfg):
        backend = ReleasableBackend()
        created.append(backend)
        return backend

    monkeypatch.setattr(backend_module, "load_backend_from_settings", fake_load)
    manager = ModelManager(
        [
            backend_module.ModelEntry(
                id="hold",
                label="Hold",
                backend="fake",
                backend_options={},
            ),
            backend_module.ModelEntry(
                id="release",
                label="Release",
                backend="fake",
                backend_options={"release_after_forecast_for_llm": True},
            ),
        ]
    )

    manager.ensure_loaded("hold")
    held_backend = created[-1]
    manager.ensure_loaded("release")
    released_backend = created[-1]

    assert manager.release_for_llm("hold") is False
    assert held_backend.closed is False
    assert manager._slot("hold").loaded is True

    assert manager.release_for_llm("release") is True
    assert released_backend.closed is True
    assert manager._slot("release").loaded is False


class FakeColumn(list):
    def __eq__(self, other):
        return [value == other for value in self]

    def tolist(self):
        return list(self)


class FakeDataFrame:
    def __init__(self, rows):
        self.rows = list(rows)
        self.columns = list(self.rows[0]) if self.rows else []

    def __getitem__(self, key):
        if isinstance(key, str):
            return FakeColumn([row.get(key) for row in self.rows])
        return FakeDataFrame([row for row, keep in zip(self.rows, key, strict=True) if keep])

    def head(self, count):
        return FakeDataFrame(self.rows[:count])


def test_chronos2_dataframe_output_prefers_predictions_point_column():
    pred_df = FakeDataFrame(
        [
            {"id": "a", "timestamp": "t0", "predictions": 10.0, "0.1": 8.0, "0.5": 9.0},
            {"id": "a", "timestamp": "t1", "predictions": 11.0, "0.1": 9.0, "0.5": 10.0},
        ]
    )
    req = ForecastRequest(
        series=[{"id": "a", "values": [1.0, 2.0]}],
        horizon=2,
        quantiles=[0.1, 0.5],
    )

    out = _forecast_series_from_dataframe(pred_df, req)

    assert out[0].point == [10.0, 11.0]
    assert out[0].quantiles == {"0.1": [8.0, 9.0], "0.5": [9.0, 10.0]}
    assert out[0].timestamps is None


def test_chronos2_dataframe_output_preserves_timestamps_when_input_has_timestamps():
    pred_df = FakeDataFrame(
        [
            {"id": "a", "timestamp": "2026-01-03", "predictions": 10.0},
            {"id": "a", "timestamp": "2026-01-04", "predictions": 11.0},
        ]
    )
    req = ForecastRequest(
        series=[
            {
                "id": "a",
                "values": [1.0, 2.0],
                "timestamps": ["2026-01-01", "2026-01-02"],
            }
        ],
        horizon=2,
        quantiles=[0.5],
    )

    out = _forecast_series_from_dataframe(pred_df, req)

    assert out[0].point == [10.0, 11.0]
    assert out[0].timestamps == ["2026-01-03", "2026-01-04"]
