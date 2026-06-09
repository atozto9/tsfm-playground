"""Occupancy inference seam — replay (pure pandas) + a lazy live (torch) path.

The committed demo uses REPLAY: pure-pandas reads of precomputed predictions parquet (no torch, no
model files, no network). ``import torch`` happens ONLY in the live path, wired internally later.

See docs/occupancy.md for the architecture + extension guide.
"""
from __future__ import annotations

import dataclasses
import json
import threading
from pathlib import Path

from .occupancy_artifacts import (
    SensorInfo,
    combo_key,
    filter_x_range,
    frame_to_columns,
    load_delta_frame,
    load_sample_frame,
    load_sensor_frame,
    load_shared_timeline,
    reconstruct_sample_frame,
    sensor_to_columns,
)
from .schemas import (
    OccupancyInferenceRequest,
    OccupancyInferenceResponse,
    OccupancySensorsResponse,
)

HONEST_DECODE_MODES = ("door_reset", "rolling", "uniform")
REFERENCE_DECODE_MODES = ("teacher", "trivial")  # GT-leak -- labelled, never the default
DEFAULT_DECODE_MODE = "door_reset"
_ALL_DECODE_MODES = HONEST_DECODE_MODES + REFERENCE_DECODE_MODES

# Packaged example artifacts -> the replay path runs with zero config.
DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "occupancy_demo_artifacts" / "house_0000"

# decode-mode names may contain '_'; combo keys do not. Match a known mode prefix (longest first).
_KNOWN_MODES = tuple(sorted(set(_ALL_DECODE_MODES), key=len, reverse=True))


class ReplayBackend:
    """Mode B -- replay precomputed predictions. PURE PANDAS, NO TORCH."""

    mode = "replay"

    def __init__(self, artifacts_dir: str | Path):
        self.dir = Path(artifacts_dir)
        meta_path = self.dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"replay artifacts missing meta.json in {self.dir}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self._sensors = [SensorInfo(**s) for s in self.meta["sensors"]]
        self.all_ids = {s.type_id for s in self._sensors}
        self._decode_modes = list(self.meta.get("decode_modes", [DEFAULT_DECODE_MODE]))
        self.schema_version = int(self.meta.get("schema_version", 1))
        # v2: shared timeline + per-(mode,combo) quantized deltas; v1: full predictions files.
        self._timeline = None
        prefix = "predictions_"
        if self.schema_version >= 2:
            self._timeline = load_shared_timeline(self.dir / "timeline.parquet")
            prefix = "deltas_"
        self._index: dict[tuple[str, str], Path] = {}
        for path in self.dir.glob(f"{prefix}*.parquet"):
            stem = path.stem[len(prefix):]
            mode = next((m for m in _KNOWN_MODES if stem.startswith(m + "_")), None)
            if mode is None:
                continue
            self._index[(mode, stem[len(mode) + 1:])] = path
        self._cache: dict[tuple[str, str], object] = {}

    @property
    def house_id(self) -> str:
        return self.meta.get("house_id", "house_0000")

    def list_sensors(self) -> list[SensorInfo]:
        return list(self._sensors)

    def available_decode_modes(self) -> list[str]:
        return list(self._decode_modes)

    def available_combos(self) -> list[tuple[int, ...]]:
        out = []
        for ck in {ck for (_mode, ck) in self._index}:
            if ck == "all":
                ids = tuple(sorted(self.all_ids))
            else:
                ids = tuple(int(t) for t in ck.split("-"))
            out.append(ids)
        return sorted(out, key=lambda t: (len(t), t))

    def get_predictions(
        self, *, sensor_type_ids=None, decode_mode=DEFAULT_DECODE_MODE, x_range=None
    ):
        if sensor_type_ids is not None and len(sensor_type_ids) == 0:
            raise ValueError("at least one sensor must be selected")
        ck = combo_key(set(sensor_type_ids) if sensor_type_ids is not None else None, self.all_ids)
        key = (decode_mode, ck)
        if key not in self._index:
            raise KeyError(
                f"replay has no predictions for decode_mode={decode_mode!r} combo={ck!r}"
            )
        if key not in self._cache:
            if self.schema_version >= 2:
                delta = load_delta_frame(self._index[key])
                self._cache[key] = reconstruct_sample_frame(self._timeline, delta)
            else:
                self._cache[key] = load_sample_frame(self._index[key])
        return filter_x_range(self._cache[key], x_range)

    @property
    def has_sensors(self) -> bool:
        return bool(self.meta.get("has_sensors")) and (self.dir / "sensors.parquet").exists()

    def get_sensors(self):
        """The shared per-house input-sensor signals (mode/combo-invariant). PURE PANDAS."""
        if not self.has_sensors:
            raise KeyError("replay artifacts have no sensor signals (sensors.parquet)")
        return load_sensor_frame(self.dir / "sensors.parquet")

    def sensor_stats(self) -> dict:
        return dict(self.meta.get("sensor_stats", {}))

    def device_capability(self) -> dict:
        """{anonymized device label -> capability type_id} so the panel groups per-device rows by
        capability and the model mask folds devices down to capabilities."""
        return dict(self.meta.get("sensor_device_map", {}))


# --- the config-named live adapter seam (committed; anonymized; torch lives in the adapter) ---
# LiveBackend calls a module named by occupancy.adapter_module that implements the
# OccupancyLiveAdapter contract (predict()/sensors()) -- see occupancy_adapter_example.py. The
# committed repo ships NO real adapter; it is provided on the (internal) serving host on PYTHONPATH,
# so NO model symbol, torch import, or internal path ever appears here.


def _load_adapter(module_name: str | None):
    """Soft-import the configured occupancy live adapter. Raises a clear error when it is unset
    (NotImplementedError -> the committed demo uses replay) or cannot be imported / is missing the
    contract (RuntimeError). The committed code never names the adapter -- only its config path."""
    if not module_name:
        raise NotImplementedError(
            "occupancy live backend requires occupancy.adapter_module to be configured; "
            "the committed demo uses the replay path (no ckpt_path)."
        )
    import importlib

    try:
        adapter = importlib.import_module(module_name)
    except ImportError as exc:  # adapter (or its torch/model deps) not on PYTHONPATH
        raise RuntimeError(
            f"occupancy adapter module {module_name!r} could not be imported "
            f"(is the serving env active and on PYTHONPATH?): {exc}"
        ) from exc
    for fn in ("predict", "sensors"):
        if not callable(getattr(adapter, fn, None)):
            raise RuntimeError(f"occupancy adapter {module_name!r} is missing a callable {fn}().")
    return adapter


# Isolated-subprocess worker (the live analog of backend `chronos2-isolated`): run the adapter in a
# separate interpreter (OCCUPANCY_ADAPTER_PYTHON) so a conflicting model/transformers env stays out
# of the server process. The script names NOTHING internal -- it imports the adapter from an arg.
_OCCUPANCY_ADAPTER_SCRIPT = r"""
import importlib, json, sys
payload = json.load(sys.stdin)
mod = importlib.import_module(payload["__module__"])
out = getattr(mod, payload["__fn__"])(**payload["__kwargs__"])
print(json.dumps(out, default=str))
"""


def _run_adapter_subprocess(module_name, fn, kwargs, timeout_s):
    import json
    import os
    import subprocess
    import sys

    if not module_name:
        raise NotImplementedError("occupancy live backend requires occupancy.adapter_module.")
    cmd = [os.environ.get("OCCUPANCY_ADAPTER_PYTHON", sys.executable),
           "-c", _OCCUPANCY_ADAPTER_SCRIPT]
    payload = {"__module__": module_name, "__fn__": fn, "__kwargs__": kwargs}
    try:
        completed = subprocess.run(cmd, input=json.dumps(payload), text=True,
                                   capture_output=True, check=True, timeout=timeout_s)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"occupancy adapter worker failed: {(exc.stderr or exc.stdout).strip()}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"occupancy adapter worker timed out after {timeout_s:g}s") from exc
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"occupancy adapter worker returned invalid JSON: {completed.stdout[:500]}"
        ) from exc


class LiveBackend:
    """Mode A -- the real occupancy model, BEHIND the config-named internal adapter. torch is NEVER
    NEVER happens here; the adapter owns torch + every model symbol. The committed code only imports
    the adapter by its CONFIGURED dotted name and maps its payload to the replay response shape, so
    the same frontend renders a live result unchanged. Live inference is slow -> results are cached
    per (decode_mode, sensor combo)."""

    mode = "live"

    def __init__(
        self,
        *,
        ckpt_path,
        chronos_model_path=None,
        device=None,
        cache_dir=None,
        adapter_module=None,
        data_dir=None,
        split_result_path=None,
        house_id=None,
        adapter_isolated=False,
        live_timeout_s=600.0,
        live_binding=None,
    ):
        self.ckpt_path = ckpt_path
        self.chronos_model_path = chronos_model_path
        self.device = device
        self.cache_dir = cache_dir
        self.adapter_module = adapter_module
        self.isolated = bool(adapter_isolated)
        self.timeout_s = float(live_timeout_s)
        self._default_house_id = house_id or "house_0000"
        # opaque data paths handed to the adapter (never parsed here)
        self.data_paths: dict = {}
        if data_dir:
            self.data_paths["data_dir"] = data_dir
        if split_result_path:
            self.data_paths["split"] = split_result_path
        if house_id:
            self.data_paths["house_id"] = house_id
        # The opaque, config-driven binding the committed occupancy_live_adapter reads to discover
        # every model/data symbol. Threaded verbatim under a reserved key; never parsed here.
        if live_binding:
            self.data_paths["binding"] = dict(live_binding)
        self._pred_cache: dict[tuple[str, str], object] = {}
        self._meta: dict | None = None          # mode/combo-invariant; from a predict() payload
        self._sensors_cache = None

    # --- the call into the adapter (direct import OR isolated subprocess) ---
    def _call_predict(self, *, decode_mode, sensor_type_ids, data_paths):
        payload = {
            "ckpt_path": self.ckpt_path,
            "data_paths": data_paths,
            "decode_mode": decode_mode,
            "sensor_type_ids": (sorted(sensor_type_ids) if sensor_type_ids is not None else None),
            "device": self.device,
            "chronos_model_path": self.chronos_model_path,
            "cache_dir": self.cache_dir,
        }
        if self.isolated:
            return _run_adapter_subprocess(self.adapter_module, "predict", payload, self.timeout_s)
        return _load_adapter(self.adapter_module).predict(**payload)

    def _call_sensors(self):
        payload = {"ckpt_path": self.ckpt_path, "data_paths": self.data_paths,
                   "device": self.device}
        if self.isolated:
            return _run_adapter_subprocess(self.adapter_module, "sensors", payload, self.timeout_s)
        return _load_adapter(self.adapter_module).sensors(**payload)

    def _call_stream(self, *, decode_mode, sensor_type_ids, data_paths, should_cancel):
        """Drive the adapter's streaming entry point -> a generator of ("chunk"/"final", body).

        The bound ``stream_fn`` is opaque; the committed code only knows the adapter's ``stream()``
        contract. The isolated-subprocess worker can't tunnel a live generator, so streaming needs
        the in-process adapter (the live-streaming deploy runs the adapter on PYTHONPATH, not
        isolated). The server stays torch-free: ``import torch`` lives entirely in stream_fn.
        """
        adapter = _load_adapter(self.adapter_module)
        if not callable(getattr(adapter, "stream", None)):
            raise NotImplementedError(
                f"occupancy adapter {self.adapter_module!r} has no stream(); the live per-step "
                "stream requires an adapter exposing stream() (the committed adapter does)."
            )
        return adapter.stream(
            ckpt_path=self.ckpt_path,
            data_paths=data_paths,
            decode_mode=decode_mode,
            sensor_type_ids=(sorted(sensor_type_ids) if sensor_type_ids is not None else None),
            device=self.device,
            chronos_model_path=self.chronos_model_path,
            cache_dir=self.cache_dir,
            should_cancel=should_cancel,
        )

    def _ingest_meta(self, out: dict) -> None:
        """Capture the mode/combo-invariant metadata from a predict() payload once."""
        if self._meta is None:
            self._meta = {
                "house_id": out.get("house_id", self._default_house_id),
                "sensors": [SensorInfo(**s) for s in out.get("sensors", [])],
                "decode_modes": list(out.get("available_decode_modes", list(HONEST_DECODE_MODES))),
                "combos": out.get("available_combos", []),
            }

    # --- the backend surface run_occupancy_inference/sensors read (mirrors ReplayBackend) ---
    @property
    def house_id(self) -> str:
        return (self._meta or {}).get("house_id", self._default_house_id)

    @property
    def all_ids(self) -> set:
        return {s.type_id for s in (self._meta or {}).get("sensors", [])}

    def list_sensors(self) -> list:
        return list((self._meta or {}).get("sensors", []))

    def available_decode_modes(self) -> list:
        return list((self._meta or {}).get("decode_modes", list(HONEST_DECODE_MODES)))

    def available_combos(self) -> list:
        return [tuple(c) for c in (self._meta or {}).get("combos", [])]

    def sensor_stats(self) -> dict:
        return self._sensors_cache[2] if self._sensors_cache else {}

    def device_capability(self) -> dict:
        if self._sensors_cache:
            return self._sensors_cache[1]
        out = {}
        for s in (self._meta or {}).get("sensors", []):
            for dev in s.devices:
                out[dev] = s.type_id
        return out

    def get_predictions(
        self, *, sensor_type_ids=None, decode_mode=DEFAULT_DECODE_MODE, x_range=None, sensors=None
    ):
        import pandas as pd

        from .occupancy_artifacts import validate_sample_frame
        if sensor_type_ids is not None and len(sensor_type_ids) == 0:
            raise ValueError("at least one sensor must be selected")
        ck_ids = set(sensor_type_ids) if sensor_type_ids is not None else None
        # Input-Series (upload): the adapter runs on the posted frame, not on-disk data.
        data_paths = self.data_paths
        if sensors is not None:
            data_paths = {**self.data_paths, "sensor_frame": sensor_to_columns(sensors)}
        # cache hit (combo key needs meta -> only checkable after the first call populates all_ids)
        if self._meta is not None and sensors is None:
            key = (decode_mode, combo_key(ck_ids, self.all_ids))
            if key in self._pred_cache:
                return filter_x_range(self._pred_cache[key], x_range)
        out = self._call_predict(
            decode_mode=decode_mode, sensor_type_ids=sensor_type_ids, data_paths=data_paths
        )
        self._ingest_meta(out)
        df = pd.DataFrame(out["columns"])
        if "pred_state" not in df.columns and "p_occupy" in df.columns:
            # the adapter MAY omit pred_state -- derive it (validate recomputes it anyway).
            df["pred_state"] = (df["p_occupy"] >= 0.5).astype(int)
        df = validate_sample_frame(df)
        if sensors is None:
            self._pred_cache[(decode_mode, combo_key(ck_ids, self.all_ids))] = df
        return filter_x_range(df, x_range)

    def _frame_from_columns(self, columns: dict):
        """Adapter columns -> a validated SampleFrame (the SAME normalization get_predictions does:
        derive pred_state when omitted, then validate). Keeps streamed numerics identical to the
        one-shot path."""
        import pandas as pd

        from .occupancy_artifacts import validate_sample_frame
        df = pd.DataFrame(columns)
        if "pred_state" not in df.columns and "p_occupy" in df.columns:
            df["pred_state"] = (df["p_occupy"] >= 0.5).astype(int)
        return validate_sample_frame(df)

    def _chunk_cached_frame(self, df, *, chunk_size: int):
        """Re-stream an already-cached SampleFrame as ("chunk"/"final") items, so a second request
        for the same (decode_mode, combo) replays instantly WITHOUT re-decoding (cached=True)."""
        from .occupancy_artifacts import frame_to_columns
        full_columns = frame_to_columns(df)
        n = len(df)
        for i0 in range(0, n, chunk_size):
            sl = {k: v[i0:i0 + chunk_size] for k, v in full_columns.items()}
            yield ("chunk", {"i0": i0, "columns": sl})
        yield ("final", {"columns": full_columns, "frame": df, "cached": True})

    def stream_predictions(
        self, *, sensor_type_ids=None, decode_mode=DEFAULT_DECODE_MODE, should_cancel=None,
        chunk_size=128,
    ):
        """TRUE per-step live stream: drive the adapter's stream() and re-yield ("chunk"/"final").

        The terminal ("final", {...}) carries the assembled full SampleFrame (``frame``), the
        adapter meta, and a ``cached`` flag. The full frame is built + cached in ``_pred_cache``
        ONLY on natural completion -- a cancelled/partial stream (no ("final")) never caches. If
        the (decode_mode, combo) is already cached, we replay the cached frame in chunks instead of
        re-decoding. torch stays out of committed code: it lives entirely in the bound stream_fn.
        """
        if sensor_type_ids is not None and len(sensor_type_ids) == 0:
            raise ValueError("at least one sensor must be selected")
        ck_ids = set(sensor_type_ids) if sensor_type_ids is not None else None

        # cache hit needs all_ids -> only resolvable after the first call populates meta.
        if self._meta is not None:
            cached_key = (decode_mode, combo_key(ck_ids, self.all_ids))
            if cached_key in self._pred_cache:
                yield from self._chunk_cached_frame(
                    self._pred_cache[cached_key], chunk_size=chunk_size
                )
                return

        # Single-concurrency on the shared GPU is enforced at the ASYNC endpoint layer (an asyncio
        # lock around the live stream), NOT here: a blocking threading.Lock held across these yields
        # would starve the FastAPI/AnyIO worker pool (each resume needs a worker; enough blocked
        # waiters deadlock the holder). The decode numerics are independent per call (the rolling
        # alpha is call-local), so concurrent decodes never corrupt each other -- serialization is
        # for GPU efficiency only, which the endpoint lock provides deadlock-free.
        # Cancellation ends the adapter generator WITHOUT a ("final") item, so the cache write below
        # (only in the "final" arm) never runs on a partial stream -- nothing to undo.
        for kind, body in self._call_stream(
            decode_mode=decode_mode, sensor_type_ids=sensor_type_ids,
            data_paths=self.data_paths, should_cancel=should_cancel,
        ):
            if kind == "final":
                self._ingest_meta(body)
                df = self._frame_from_columns(body.get("columns", {}))
                key = (decode_mode, combo_key(ck_ids, self.all_ids))
                self._pred_cache[key] = df  # cache ONLY on natural ("final") completion
                from .occupancy_artifacts import frame_to_columns
                yield ("final", {"columns": frame_to_columns(df), "frame": df, "cached": False})
            else:
                yield (kind, body)

    def get_sensors(self):
        import pandas as pd

        from .occupancy_artifacts import validate_sensor_frame
        if self._sensors_cache is None:
            out = self._call_sensors()
            self._sensors_cache = (
                validate_sensor_frame(pd.DataFrame(out["columns"])),
                out.get("device_capability", {}),
                out.get("sensor_stats", {}),
            )
        return self._sensors_cache[0]


def _auroc(scores: list[float], labels: list[int]) -> float | None:
    """Rank-based AUROC (Mann-Whitney). None when one class is absent. No sklearn dependency."""
    n_pos = sum(1 for x in labels if x == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    sum_pos = sum(ranks[idx] for idx in range(len(labels)) if labels[idx] == 1)
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


# A shared LiveBackend per deployment config, so the per-(decode_mode, combo) prediction cache works
# ACROSS requests (re-selecting a combo is an instant cache hit; the endpoint async lock makes
# concurrent same-config streams single-flight). Without it, each request built its own backend, so
# the cache was per-request and dead. Keyed on the identifying config, with live_binding frozen in
# (see get_live_backend) since a different binding is a different model/data surface.
_LIVE_BACKENDS: dict[tuple, LiveBackend] = {}
_LIVE_BACKENDS_LOCK = threading.Lock()


def _freeze(value):
    """Canonical hashable form of a (possibly nested) JSON-ish value, for the registry key."""
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


def get_live_backend(**kwargs) -> LiveBackend:
    """Return the process-shared LiveBackend for this config (created once, then reused)."""
    # live_binding IS part of the effective adapter config (a different binding -> a different
    # model), so freeze it INTO the key; and normalize defaulted fields to the LiveBackend defaults
    # that omits them keys the SAME as the production config (else None != 600.0 -> a miss).
    key = (
        kwargs.get("ckpt_path"), kwargs.get("chronos_model_path"), kwargs.get("device"),
        kwargs.get("cache_dir"), kwargs.get("adapter_module"), kwargs.get("data_dir"),
        kwargs.get("split_result_path"), kwargs.get("house_id"),
        bool(kwargs.get("adapter_isolated", False)),
        float(kwargs.get("live_timeout_s") if kwargs.get("live_timeout_s") is not None else 600.0),
        _freeze(kwargs.get("live_binding") or {}),
    )
    with _LIVE_BACKENDS_LOCK:
        backend = _LIVE_BACKENDS.get(key)
        if backend is None:
            backend = LiveBackend(**kwargs)
            _LIVE_BACKENDS[key] = backend
        return backend


def run_occupancy_inference(
    req: OccupancyInferenceRequest,
    *,
    artifacts_dir: str | Path | None = None,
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
) -> OccupancyInferenceResponse:
    """Replay (default) or live (config-gated) -> a typed OccupancyInferenceResponse."""
    if ckpt_path:
        backend = get_live_backend(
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
    else:
        backend = ReplayBackend(artifacts_dir or DEFAULT_ARTIFACTS_DIR)

    available_modes = getattr(backend, "available_decode_modes", lambda: None)()
    if available_modes is not None and req.decode_mode not in available_modes:
        raise ValueError(
            f"decode_mode={req.decode_mode!r} is not available in this artifact set "
            f"(available: {list(available_modes)})."
        )
    sensor_ids = frozenset(req.sensor_type_ids) if req.sensor_type_ids else None
    df = backend.get_predictions(
        sensor_type_ids=sensor_ids, decode_mode=req.decode_mode, x_range=req.x_range
    )
    if len(df) == 0:
        raise ValueError("no decision steps in the selected range")
    return build_inference_response(
        df, backend, decode_mode=req.decode_mode, sensor_ids=sensor_ids,
        req_house_id=req.house_id,
    )


def build_inference_response(
    df, backend, *, decode_mode: str, sensor_ids, req_house_id: str | None = None,
) -> OccupancyInferenceResponse:
    """Assemble the typed OccupancyInferenceResponse from a validated SampleFrame + backend meta.

    The SINGLE response builder shared by the one-shot run_occupancy_inference and the streaming
    usecase path -- the label/metrics/events/AUROC math is computed here so a frame produced by
    get_predictions or by stream_predictions yields an IDENTICAL response."""
    final = df.iloc[-1]
    occupied = int(final["pred_state"]) == 1
    label = "occupied" if occupied else "unoccupied"
    confidence = min(1.0, max(0.0, float(final["p_occupy"])))

    p = [float(v) for v in df["p_occupy"].tolist()]
    y_state = [int(v) for v in df["y_state"].tolist()]
    if "correct_occupancy" in df.columns:
        correct = [float(v) for v in df["correct_occupancy"].tolist()]
    else:
        correct = [float((pi >= 0.5) == bool(yi)) for pi, yi in zip(p, y_state, strict=True)]
    accuracy = sum(correct) / len(correct) if correct else 0.0
    door_count = int(sum(1 for v in df["door_event_exists"].tolist() if float(v) > 0.5))

    has_event_name = "pred_event_name" in df.columns
    events: list[dict] = []
    for idx, row in df.reset_index(drop=True).iterrows():
        name = str(row["pred_event_name"]) if has_event_name else "stay"
        is_door = float(row.get("door_event_exists", 0.0)) > 0.5
        if name in ("enter", "leave") or is_door:
            ts = row["timestamp"] if "timestamp" in df.columns else None
            events.append(
                {
                    "index": int(idx),
                    "event": name,
                    "p_occupy": float(row["p_occupy"]),
                    "timestamp": None if ts is None else str(ts),
                    "door": is_door,
                }
            )

    sensors = [dataclasses.asdict(s) for s in backend.list_sensors()]
    available_combos = [list(c) for c in backend.available_combos()]
    all_ids = sorted(backend.all_ids)
    active_combo = sorted(sensor_ids) if sensor_ids else all_ids

    return OccupancyInferenceResponse(
        label=label,
        confidence=confidence,
        decode_mode=decode_mode,
        house_id=str(getattr(backend, "house_id", req_house_id or "house_0000")),
        mode=backend.mode,
        metrics={
            "occupancy_accuracy": accuracy,
            "auroc": _auroc(p, y_state),
            "door_event_count": door_count,
            "active_sensor_count": len(active_combo),
            "step_count": int(len(df)),
        },
        events=events,
        steps_columns=frame_to_columns(df),
        sensors=sensors,
        available_decode_modes=backend.available_decode_modes(),
        available_combos=available_combos,
        active_combo=list(active_combo),
    )


def run_occupancy_sensors(
    *, artifacts_dir=None, ckpt_path=None, chronos_model_path=None, device=None, cache_dir=None,
    adapter_module=None, data_dir=None, split_result_path=None, house_id=None,
    adapter_isolated=False, live_timeout_s=600.0, live_binding=None,
) -> OccupancySensorsResponse:
    """Load the shared per-house input-sensor signals for the sensor sub-panel. Replay reads
    sensors.parquet (pure pandas); the live path is wired internally."""
    if ckpt_path:
        backend = get_live_backend(
            ckpt_path=ckpt_path, chronos_model_path=chronos_model_path,
            device=device, cache_dir=cache_dir, adapter_module=adapter_module,
            data_dir=data_dir, split_result_path=split_result_path, house_id=house_id,
            adapter_isolated=adapter_isolated, live_timeout_s=live_timeout_s,
            live_binding=live_binding,
        )
    else:
        backend = ReplayBackend(artifacts_dir or DEFAULT_ARTIFACTS_DIR)
    df = backend.get_sensors()
    columns = sensor_to_columns(df)
    devices = [c for c in columns if c != "timestamp_unix"]  # one column per DEVICE (motion_1..)
    stats = backend.sensor_stats() if hasattr(backend, "sensor_stats") else {}
    dev_cap = backend.device_capability() if hasattr(backend, "device_capability") else {}
    return OccupancySensorsResponse(
        house_id=str(getattr(backend, "house_id", "house_0000")),
        capabilities=devices,            # kept for backward-compat (now = the per-device labels)
        devices=devices,
        device_capability=dev_cap,
        columns=columns,
        sensor_stats=stats,
        step_count=int(len(df)),
    )


def run_occupancy_upload(
    sensor_frame,
    *,
    decode_mode: str = DEFAULT_DECODE_MODE,
    sensor_type_ids=None,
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
) -> OccupancyInferenceResponse:
    """Inference on an UPLOADED (anonymized) sensor frame. Tier 3 (ckpt_path set,
    torch) runs the live model; the committed DEFAULT (no ckpt, torch-free) returns a
    STUB -- the uploaded sensors + a flat timeline (prediction_source='stub',
    has_predictions=False; the neural p_occupy needs the live model)."""
    import dataclasses as _dc

    import numpy as np
    import pandas as pd

    from .occupancy_artifacts import (
        CAPABILITY_DISPLAY,
        SensorInfo,
        frame_to_columns,
        sensor_to_columns,
        validate_sample_frame,
        validate_sensor_frame,
    )

    validate_sensor_frame(sensor_frame)
    if ckpt_path:  # Tier 3: live model on the uploaded sensors (config-gated)
        backend = get_live_backend(
            ckpt_path=ckpt_path, chronos_model_path=chronos_model_path,
            device=device, cache_dir=cache_dir, adapter_module=adapter_module,
            data_dir=data_dir, split_result_path=split_result_path, house_id=house_id,
            adapter_isolated=adapter_isolated, live_timeout_s=live_timeout_s,
            live_binding=live_binding,
        )
        sensor_ids = frozenset(sensor_type_ids) if sensor_type_ids else None
        df = backend.get_predictions(
            sensors=sensor_frame, sensor_type_ids=sensor_ids, decode_mode=decode_mode
        )
        prediction_source, has_predictions = "live", True
    else:  # Tier 1: torch-free stub timeline (sensors shown; prediction = the model)
        unix = pd.to_numeric(sensor_frame["timestamp_unix"]).to_numpy().astype("int64")
        nrow = len(unix)
        ts = pd.to_datetime(unix, unit="s").strftime("%Y-%m-%d %H:%M:%S")
        df = pd.DataFrame({
            "timestamp": ts, "timestamp_unix": unix, "house_id": "uploaded",
            "p_occupy": np.full(nrow, 0.5), "p_stay": np.full(nrow, 1.0),
            "p_leave": np.zeros(nrow), "p_enter": np.zeros(nrow),
            "y_state": np.zeros(nrow, dtype=int), "y_event": np.zeros(nrow, dtype=int),
            "pred_state": np.zeros(nrow, dtype=int), "door_event_exists": np.zeros(nrow),
        })
        prediction_source, has_predictions = "stub", False
    validate_sample_frame(df)

    dev_cols = [c for c in sensor_frame.columns if c != "timestamp_unix"]
    by_cap: dict[str, list[str]] = {}
    for d in dev_cols:
        by_cap.setdefault(str(d).rsplit("_", 1)[0], []).append(str(d))
    sensors: list[dict] = []
    device_capability: dict[str, int] = {}
    tid = 0
    for cap in CAPABILITY_DISPLAY:
        if cap in by_cap:
            devs = sorted(by_cap[cap])
            info = SensorInfo(tid, cap, CAPABILITY_DISPLAY[cap], len(devs), tuple(devs))
            sensors.append(_dc.asdict(info))
            for d in devs:
                device_capability[d] = tid
            tid += 1

    final = df.iloc[-1]
    return OccupancyInferenceResponse(
        label="uploaded",
        confidence=min(1.0, max(0.0, float(final["p_occupy"]))),
        decode_mode=decode_mode, house_id="uploaded", mode="upload",
        metrics={"step_count": int(len(df)), "has_predictions": has_predictions},
        events=[], steps_columns=frame_to_columns(df), sensors=sensors,
        available_decode_modes=[decode_mode], available_combos=[], active_combo=[],
        prediction_source=prediction_source, has_predictions=has_predictions,
        sensor_columns=sensor_to_columns(sensor_frame), device_capability=device_capability,
    )
