"""Committed, anonymized, CONFIG-DRIVEN occupancy live adapter (Mode A — GPU inference).

This is the real ``OccupancyLiveAdapter`` (predict()/sensors()) that ``LiveBackend``
(occupancy_inference.py) ``importlib``-imports when ``occupancy.adapter_module`` points at it.
Unlike ``occupancy_adapter_example.py`` (a NotImplementedError skeleton), this module RUNS a
checkpoint -- but it contains **zero** model-specific literals. Every model/data symbol (the model
module + class, the config dataclasses, the inference function, the dataset builder, the sys.path
root, the config YAML path, the data files, the split window) is supplied at call time as an OPAQUE
STRING read from a ``binding`` dict that lives ONLY in a gitignored ``*.local.yaml`` on the serving
host. So this file is safe to commit to the EXTERNAL repo: it names nothing internal.

How the binding reaches us (no change to the P11 predict()/sensors() signatures): ``LiveBackend``
threads the configured ``occupancy.live_binding`` mapping into the opaque ``data_paths`` dict under
the reserved key ``"binding"`` (data_paths is documented as never-parsed-by-committed-code; we are
the only reader). The committed default (no ``live_binding``) keeps replay behavior unchanged.

torch + every model import happen LAZILY inside the functions, so importing THIS module is
torch-free (it imports with base deps only and passes the model-free test path / ruff).

Binding schema (all values are opaque ``"module:attr"`` / path strings; see configs example below)::

    binding:
      model_src:            "/abs/path/to/model_source_root"   # prepended to sys.path
      model_module:         "pkg.subpkg.model_file"            # the nn.Module module
      model_class:          "TheModelClass"                    # attr in model_module
      model_config_class:   "pkg.subpkg.model_file:TheModelConfig"   # dataclass
      data_config_class:    "pkg.data.builder_file:TheDataConfig"    # dataclass
      dataset_builder:      "pkg.data.builder_file:build_dataset_fn" # -> a torch Dataset
      infer_fn:             "pkg.eval.infer_file:run_inference_fn"    # the decode-mode runner
      model_config_yaml:    "/abs/path/to/model_train_config.yaml"   # {model:{...}, data:{...}}
      ingest:               "pkg.data.builder_file:rebuild_sample_table"  # OPTIONAL (timestamps)
      sensor_ids_kwarg:     "allowed_sensor_type_ids"   # OPTIONAL: pass the combo to infer_fn
      available_combos:     [[0,1,2,3,4,5,6]]           # OPTIONAL: combos served (default: full)
      data:                                                    # OPTIONAL data-config overrides
        sensor_csv:    "/abs/.../house_0000_merged.csv"
        occupancy_csv: "/abs/.../house_0000_merged_occupancy.csv"
        event_csv:     "/abs/.../house_0000_merged_door_event.csv"
      split_start_time:     "2024-02-01"   # OPTIONAL test-window bounds (drive the embedding cache)
      split_end_time:       "2024-02-14"

The infer fn is expected to return parallel arrays (one per decision step, in time order): a 0..1
occupancy probability, a 3-class event distribution, the GT state/event, a door flag, and the
occupancy prior actually fed in. We map those columns -> the playground SampleFrame. The column
NAMES the adapter reads from the infer payload are themselves configurable (``columns:`` in the
binding) so the mapping carries no model-private vocabulary; generic defaults match the contract.
"""
from __future__ import annotations

import importlib
import sys
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any

# Reserved key under which LiveBackend stuffs the (gitignored) binding mapping into data_paths.
_BINDING_KEY = "binding"

# Default infer-payload -> SampleFrame column map. Override per-binding via binding["columns"].
# Keys are the playground SampleFrame columns; values are the column names in the infer payload.
_DEFAULT_COLUMN_MAP: dict[str, str] = {
    "p_occupy": "p_occupy",
    "p_stay": "p_stay",
    "p_leave": "p_leave",
    "p_enter": "p_enter",
    "y_state": "y_state",
    "y_event": "y_event",
    "door_event_exists": "door_event_exists",
    "previous_p_occupy_input": "previous_p_occupy_input",
    "sample_kind": "sample_kind",
}
# Event-name lookup for the 3-class argmax -> pred_event_name (generic occupancy event order).
_EVENT_NAMES = ("stay", "leave", "enter")
# Generic capability display labels (mirror occupancy_artifacts.CAPABILITY_DISPLAY); keyed by the
# numeric sensor-type id the model masks on. Names are generic, never model/platform-private.
_CAPABILITY_BY_TYPE_ID: dict[int, tuple[str, str]] = {
    0: ("motion", "Motion"),
    1: ("contact", "Contact"),
    2: ("temperature", "Temperature"),
    3: ("power", "Power"),
    4: ("energy", "Energy"),
    5: ("humidity", "Humidity"),
    6: ("switch", "Switch"),
}


# --------------------------------------------------------------------------------------------------
# Binding resolution helpers (all opaque-string driven; no internal literal appears anywhere).
# --------------------------------------------------------------------------------------------------
def _extract_binding(data_paths: dict[str, Any]) -> dict[str, Any]:
    binding = (data_paths or {}).get(_BINDING_KEY)
    if not isinstance(binding, dict) or not binding:
        raise RuntimeError(
            "occupancy live adapter requires a 'binding' mapping (occupancy.live_binding) in the "
            "gitignored config; none was threaded through data_paths. The committed demo uses "
            "replay (no ckpt_path)."
        )
    return binding


def _ensure_on_path(model_src: str | None) -> None:
    if model_src:
        p = str(Path(model_src))
        if p not in sys.path:
            sys.path.insert(0, p)


def _import_attr(ref: str) -> Any:
    """Resolve an opaque ``"module:attr"`` (or ``"module"``) string to the live object."""
    module_name, _, attr = str(ref).partition(":")
    module = importlib.import_module(module_name)
    if not attr:
        return module
    try:
        return getattr(module, attr)
    except AttributeError as exc:
        raise RuntimeError(f"binding target {ref!r}: {module_name!r} has no attribute {attr!r}") \
            from exc


def _require(binding: dict[str, Any], key: str) -> str:
    val = binding.get(key)
    if not val:
        raise RuntimeError(f"occupancy live binding is missing required key {key!r}")
    return str(val)


def _filter_to_dataclass(config_cls: Any, values: dict[str, Any]) -> dict[str, Any]:
    """Keep only the keys the (opaque) dataclass actually declares — mirrors how the model repo
    filters a YAML section to its config dataclass fields, but without naming a single field."""
    accepted = {f.name for f in dataclass_fields(config_cls)}
    return {k: v for k, v in values.items() if k in accepted}


def _load_yaml_section(yaml_path: str, section: str) -> dict[str, Any]:
    import yaml  # base dep
    with open(yaml_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    sect = raw.get(section) or {}
    if not isinstance(sect, dict):
        raise RuntimeError(f"config yaml section {section!r} must be a mapping in {yaml_path}")
    return dict(sect)


# --------------------------------------------------------------------------------------------------
# Model + dataset assembly (torch + model imports are all lazy / opaque-string driven).
# --------------------------------------------------------------------------------------------------
def _build_model(binding: dict[str, Any], device: str | None):
    """Instantiate the bound model from its YAML model-section + load the checkpoint."""
    import torch  # lazy

    _ensure_on_path(binding.get("model_src"))
    model_module = _require(binding, "model_module")
    model_class_name = _require(binding, "model_class")
    model_cls = _import_attr(f"{model_module}:{model_class_name}")
    model_config_cls = _import_attr(_require(binding, "model_config_class"))

    yaml_path = _require(binding, "model_config_yaml")
    model_section = _load_yaml_section(yaml_path, binding.get("model_yaml_section", "model"))
    model_cfg = model_config_cls(**_filter_to_dataclass(model_config_cls, model_section))

    dev = torch.device(device if (device and _cuda_ok(torch, device)) else "cpu")
    model = model_cls(model_cfg).to(dev)

    ckpt = torch.load(binding["__ckpt_path__"], map_location=dev, weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model, dev


def _cuda_ok(torch_mod, device: str) -> bool:
    return (not str(device).startswith("cuda")) or torch_mod.cuda.is_available()


def _build_data_config(binding: dict[str, Any], *, sensor_frame=None):
    """Build the bound data-config dataclass from the YAML data-section + binding overrides,
    pinned to the TEST split window so the run hits the pre-extracted embedding cache."""
    data_config_cls = _import_attr(_require(binding, "data_config_class"))
    yaml_path = _require(binding, "model_config_yaml")
    data_section = _load_yaml_section(yaml_path, binding.get("data_yaml_section", "data"))

    overrides: dict[str, Any] = dict(binding.get("data") or {})
    # Pin the cache-driving fields. The embedding cache key encodes the split window + the data
    # timing; passing the test bounds makes resume hit the staged test/*.npz (no live Chronos-2).
    for k in ("split_name", "split_start_time", "split_end_time", "cache_dir",
              "chronos_model_path", "resume"):
        if k in binding and binding[k] is not None:
            overrides[k] = binding[k]
    if binding.get("__cache_dir__"):
        overrides.setdefault("cache_dir", binding["__cache_dir__"])
    if binding.get("__chronos_model_path__"):
        overrides.setdefault("chronos_model_path", binding["__chronos_model_path__"])
    overrides.setdefault("resume", True)

    merged = {**data_section, **overrides}
    cfg = data_config_cls(**_filter_to_dataclass(data_config_cls, merged))
    return cfg


def _build_dataset(binding: dict[str, Any], data_cfg):
    builder = _import_attr(_require(binding, "dataset_builder"))
    return builder(data_cfg)


def _times_to_unix_seconds(times, n_rows: int) -> list[int] | None:
    """A time-like sequence (datetime64 / pandas / iso strings) -> epoch SECONDS, aligned by ORDER.

    The per-decision-step rows are emitted in the SAME order the time source is in (both are the
    one time-sorted decision table; the loader runs shuffle=False so the infer payload keeps it).
    We therefore align POSITIONALLY and only need the lengths to match -- never a join. Returns None
    when the source cannot be coerced or its length disagrees, so the caller degrades cleanly."""
    if times is None:
        return None
    import pandas as pd  # base dep

    ts = pd.to_datetime(pd.Series(list(times)))
    if len(ts) != n_rows or ts.isna().any():
        return None
    return [int(v) for v in ts.to_numpy().astype("datetime64[s]").astype("int64")]


def _times_from_dataset(dataset) -> Any:
    """Token-free probe for a per-step time source on the ALREADY-built dataset, so the real x-axis
    works with NO extra binding. We only read GENERIC, non-model-private attribute names a dataset
    may expose: a 'time' column on a ``samples`` frame, or a flat ``sample_times`` / ``times`` seq.
    Anything else -> None (the bound ``ingest`` below is the explicit, preferred source)."""
    samples = getattr(dataset, "samples", None)
    cols = getattr(samples, "columns", None)
    if samples is not None and cols is not None and "time" in cols:
        return samples["time"]
    for attr in ("sample_times", "times", "decision_times"):
        seq = getattr(dataset, attr, None)
        if seq is not None and hasattr(seq, "__len__"):
            return seq
    return None


def _reconstruct_timestamps(
    binding: dict[str, Any], data_cfg, dataset, n_rows: int
) -> list[int] | None:
    """Real per-decision-step x-axis (epoch SECONDS), in the SAME order the infer payload emits.

    Source order (no internal name appears here): (1) the SAME data build the adapter already ran --
    a generic time-bearing attribute on ``dataset`` -- so the date axis works with NO extra binding;
    (2) an explicitly bound ``ingest`` fn that rebuilds the time-ordered decision table (pure
    pandas, no embeddings) and returns a DataFrame with a 'time' column. Returns None on failure so
    frontend falls back to an index x-axis (NO synthetic 1970 timestamps -> no flicker)."""
    try:
        unix = _times_to_unix_seconds(_times_from_dataset(dataset), n_rows)
        if unix is not None:
            return unix
    except Exception:  # the dataset probe is best-effort; fall through to the bound ingest
        pass
    ingest_ref = binding.get("ingest")
    if not ingest_ref:
        return None
    try:
        ingest = _import_attr(ingest_ref)
        samples = ingest(data_cfg)  # contract: a DataFrame with a 'time' column, time-ordered
        if samples is None or "time" not in getattr(samples, "columns", []):
            return None
        return _times_to_unix_seconds(samples["time"], n_rows)
    except Exception:  # ingest is best-effort; the panel degrades to an index x-axis on failure
        return None


# --------------------------------------------------------------------------------------------------
# Column mapping: infer payload -> the playground SampleFrame {column: [values]} dict.
# --------------------------------------------------------------------------------------------------
def _as_list(values) -> list:
    try:
        return [v.item() if hasattr(v, "item") else v for v in values]
    except TypeError:
        return list(values)


def _rows_to_payload(rows: list[dict[str, Any]]) -> dict[str, list]:
    """Pivot accumulated per-step row dicts -> a column-oriented ``{name: [values]}`` payload, the
    SAME shape ``infer_fn`` returns and ``_map_columns`` consumes. The stream_fn yields ONE dict per
    decision step (the per-row arrays predict() gets as whole columns); collecting them and pivoting
    lets the streaming path reuse the exact column mapping with no second mapper to drift. Keys
    present on any row become columns; missing values on a given row pad with None (the column
    defaults in ``_map_columns`` then fill them in)."""
    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for k in row:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    return {k: [row.get(k) for row in rows] for k in keys}


def _map_columns(binding: dict[str, Any], payload: dict[str, Any],
                 timestamps_unix: list[int] | None) -> dict[str, list]:
    import numpy as np  # base dep

    cmap = {**_DEFAULT_COLUMN_MAP, **(binding.get("columns") or {})}

    def col(name_key: str, default=None):
        src = cmap.get(name_key, name_key)
        if src in payload:
            return _as_list(payload[src])
        return default

    p_occupy = col("p_occupy")
    if p_occupy is None:
        raise RuntimeError("infer payload is missing the occupancy-probability column")
    n = len(p_occupy)
    p_stay = col("p_stay", [1.0] * n)
    p_leave = col("p_leave", [0.0] * n)
    p_enter = col("p_enter", [0.0] * n)
    door = col("door_event_exists", [0.0] * n)
    y_state = col("y_state", [0] * n)
    y_event = col("y_event", [0] * n)
    prev_in = col("previous_p_occupy_input")

    cols: dict[str, list] = {
        "p_occupy": [float(v) for v in p_occupy],
        "p_stay": [float(v) for v in p_stay],
        "p_leave": [float(v) for v in p_leave],
        "p_enter": [float(v) for v in p_enter],
        "y_state": [int(v) for v in y_state],
        "y_event": [int(v) for v in y_event],
        "door_event_exists": [float(v) for v in door],
    }
    # pred_event_name from the 3-class argmax (validate_sample_frame re-derives pred_state).
    ev = np.stack([cols["p_stay"], cols["p_leave"], cols["p_enter"]], axis=1)
    pred_event = ev.argmax(axis=1).astype(int)
    cols["pred_event"] = [int(e) for e in pred_event]
    cols["pred_event_name"] = [_EVENT_NAMES[e] for e in pred_event]
    cols["pred_state"] = [int(v >= 0.5) for v in cols["p_occupy"]]
    cols["sample_kind"] = ["door" if d > 0.5 else "stay" for d in cols["door_event_exists"]]
    if prev_in is not None:
        cols["previous_p_occupy_input"] = [float(v) for v in prev_in]
    if timestamps_unix is not None and len(timestamps_unix) == n:
        import datetime as _dt

        cols["timestamp_unix"] = [int(t) for t in timestamps_unix]
        cols["timestamp"] = [
            _dt.datetime.fromtimestamp(int(t), tz=_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            for t in timestamps_unix
        ]
    return cols


def _sensor_registry(binding: dict[str, Any], data_cfg) -> tuple[list[dict], list[list[int]]]:
    """Build the SensorInfo registry + the served capability-id combos.

    Capability type-ids -> generic display labels come from the committed table above; device labels
    are anonymized ``<capability>_<n>``. If the bound dataset/data-config exposes the active type-id
    set we use it, otherwise we fall back to the full known capability set."""
    type_ids = sorted(_CAPABILITY_BY_TYPE_ID)
    cfg_ids = getattr(data_cfg, "active_sensor_type_ids", None)
    if cfg_ids:
        type_ids = sorted({int(t) for t in cfg_ids if int(t) in _CAPABILITY_BY_TYPE_ID})
    sensors: list[dict] = []
    for tid in type_ids:
        cap, disp = _CAPABILITY_BY_TYPE_ID[tid]
        sensors.append({
            "type_id": tid, "capability": cap, "display_name": disp,
            "device_count": 1, "devices": [f"{cap}_1"],
        })
    # By default the live path advertises ONE combo (the full sensor set the infer fn runs). A model
    # that masks per combo lists the real set via binding["available_combos"] + sensor_ids_kwarg.
    # Shorthand: available_combos == "powerset" expands to every non-empty subset of the present
    # type-ids (2**n - 1). This lets a masking-capable binding offer all combos WITHOUT hand-listing
    # them in the gitignored yaml; the masked infer_fn then runs a real on-demand forward per combo.
    raw_combos = binding.get("available_combos", [type_ids])
    if isinstance(raw_combos, str) and raw_combos.lower() == "powerset":
        from itertools import combinations
        combos = [list(c) for r in range(1, len(type_ids) + 1)
                  for c in combinations(type_ids, r)]
    else:
        combos = [list(c) for c in raw_combos]
    return sensors, combos


# Default rows-per-emitted-chunk for the streaming path (one mapped SampleFrame slice per CHUNK_ROWS
# accumulated steps). Override per-binding via binding["stream_chunk_rows"].
_CHUNK_ROWS = 128


def _build_infer_kwargs(
    binding: dict[str, Any], decode_mode: str, sensor_type_ids: list[int] | None
) -> dict[str, Any]:
    """Assemble the kwargs both the one-shot infer_fn and the streaming stream_fn take (mode +
    optional house id + the per-combo sensor subset). Per-combo masking: pass the requested sensor
    subset ONLY when the bound model accepts it (binding["sensor_ids_kwarg"] names that param). If
    unset, the model runs its full sensor set -- which is what _sensor_registry advertises as the
    single combo, so the frontend never offers a subset the live path would silently ignore."""
    infer_kwargs: dict[str, Any] = {"mode": decode_mode}
    if binding.get("house_id_for_infer"):
        infer_kwargs["house_ids"] = [str(binding["house_id_for_infer"])]
    sensor_ids_kwarg = binding.get("sensor_ids_kwarg")
    if sensor_ids_kwarg and sensor_type_ids:
        infer_kwargs[str(sensor_ids_kwarg)] = sorted(int(t) for t in sensor_type_ids)
    infer_kwargs.update(binding.get("infer_kwargs") or {})
    return infer_kwargs


def _prepare_binding(
    data_paths: dict[str, Any], ckpt_path: str, cache_dir: str | None,
    chronos_model_path: str | None,
) -> dict[str, Any]:
    """Copy the gitignored binding and stamp the per-call runtime paths under reserved keys."""
    binding = dict(_extract_binding(data_paths))
    binding["__ckpt_path__"] = ckpt_path
    binding["__cache_dir__"] = cache_dir
    binding["__chronos_model_path__"] = chronos_model_path
    return binding


def _build_run_context(binding: dict[str, Any], device: str | None):
    """Build (model, dev, data_cfg, dataset, loader) -- the torch/model assembly shared by the
    one-shot predict() and the streaming path. torch is imported lazily here, never at import."""
    try:
        model, dev = _build_model(binding, device)
        data_cfg = _build_data_config(binding)
        dataset = _build_dataset(binding, data_cfg)
    except (RuntimeError, ValueError, TypeError, NotImplementedError, ImportError, KeyError):
        raise  # already-actionable errors pass straight through (the endpoint maps them to 422)
    except Exception as exc:
        # A low-level failure inside the model/feature build (e.g. Chronos-2 fails to load) shows up
        # as a cryptic error like "'NoneType' has no attribute 'endswith'". Re-raise as a clear,
        # actionable RuntimeError so the endpoint returns a 422 with guidance, not a 500 traceback.
        raise RuntimeError(
            f"live model/dataset build failed ({type(exc).__name__}: {exc}). Common causes on a "
            "GPU host: the env's transformers is incompatible with Chronos-2 (it needs "
            "transformers<5); or the offline HF cache (HF_HOME) has no amazon/chronos-2 snapshot "
            "(unset HF_HUB_OFFLINE for one warm-up run, or set occupancy.chronos_model_path to a "
            "local Chronos-2 dir)."
        ) from exc

    from torch.utils.data import DataLoader  # lazy

    loader = DataLoader(dataset, batch_size=int(binding.get("batch_size", 64)), shuffle=False)
    return model, dev, data_cfg, dataset, loader


def _wrap_predict_payload(
    binding: dict[str, Any], data_paths: dict[str, Any], columns: dict[str, list], data_cfg: Any,
) -> dict[str, Any]:
    """Assemble the LiveBackend predict payload (columns + sensor registry + capabilities)."""
    sensors, combos = _sensor_registry(binding, data_cfg)
    house_id = str((data_paths or {}).get("house_id") or binding.get("house_id") or "house_0000")
    return {
        "house_id": house_id,
        "columns": columns,
        "sensors": sensors,
        "available_decode_modes": list(binding.get("decode_modes",
                                                   ["door_reset", "rolling", "uniform"])),
        "available_combos": combos,
    }


# --------------------------------------------------------------------------------------------------
# The OccupancyLiveAdapter callables LiveBackend invokes.
# --------------------------------------------------------------------------------------------------
def predict(
    *,
    ckpt_path: str,
    data_paths: dict[str, Any],
    decode_mode: str,
    sensor_type_ids: list[int] | None,
    device: str | None,
    chronos_model_path: str | None,
    cache_dir: str | None,
) -> dict[str, Any]:
    """Run the bound model for one (decode_mode, sensor combo) and return SampleFrame columns.

    All model-specific names are read from ``data_paths['binding']`` (opaque strings from the
    gitignored config). torch + the model code are imported lazily here, never at module import."""
    binding = _prepare_binding(data_paths, ckpt_path, cache_dir, chronos_model_path)
    model, dev, data_cfg, dataset, loader = _build_run_context(binding, device)

    infer_fn = _import_attr(_require(binding, "infer_fn"))
    infer_kwargs = _build_infer_kwargs(binding, decode_mode, sensor_type_ids)
    payload = infer_fn(model, loader, dev, **infer_kwargs)

    n_rows = len(next(iter(payload.values())))
    timestamps = _reconstruct_timestamps(binding, data_cfg, dataset, n_rows)
    columns = _map_columns(binding, payload, timestamps)
    return _wrap_predict_payload(binding, data_paths, columns, data_cfg)


def predict_stream(
    binding: dict[str, Any],
    model: Any,
    loader: Any,
    dev: Any,
    *,
    sensor_type_ids: list[int] | None,
    timestamps: list[int] | None = None,
    should_cancel: Any = None,
):
    """TRUE per-step streaming sibling of predict(): drive the bound ``stream_fn`` and yield mapped
    SampleFrame-column slices as the decode runs.

    The stream_fn is the M2 producer bound by config (binding["stream_fn"], an opaque
    ``module:attr`` string -- never imported at load). It is called with the SAME kwargs the
    one-shot infer_fn gets (mode + optional house id + the per-combo sensor subset) plus
    ``should_cancel`` (a 0-arg predicate the server flips on disconnect). It yields ONE row dict per
    decision step.

    We accumulate the rows and, every CHUNK_ROWS, pivot the accumulated slice through the SAME
    column mapping predict() uses (``_rows_to_payload`` -> ``_map_columns``) and yield ``("chunk",
    {i0, columns})`` for that slice; at natural completion we map the WHOLE accumulation once and
    yield ``("final", full_columns)`` (the authoritative frame for summary/cache/done). On a
    cooperative cancel (``should_cancel()`` true) we stop WITHOUT a ``("final", ...)`` so we never
    cache a partial frame. torch + the stream_fn are touched only here at call time -- importing
    this module stays torch-free."""
    stream_fn = _import_attr(_require(binding, "stream_fn"))
    decode_mode = str(binding.get("__decode_mode__", "door_reset"))
    infer_kwargs = _build_infer_kwargs(binding, decode_mode, sensor_type_ids)
    chunk_rows = int(binding.get("stream_chunk_rows", _CHUNK_ROWS)) or _CHUNK_ROWS

    rows: list[dict[str, Any]] = []
    emitted = 0  # rows already shipped in a ("chunk", ...)

    def _slice_columns(lo: int, hi: int, ts: list[int] | None) -> dict[str, list]:
        payload = _rows_to_payload(rows[lo:hi])
        sub_ts = None
        if ts is not None and len(ts) >= hi:
            sub_ts = ts[lo:hi]
        return _map_columns(binding, payload, sub_ts)

    gen = stream_fn(model, loader, dev, should_cancel=should_cancel, **infer_kwargs)
    cancelled = False
    for step in gen:
        if step is not None:
            rows.append(dict(step) if not isinstance(step, dict) else step)
        if should_cancel is not None and should_cancel():
            cancelled = True
            break
        while len(rows) - emitted >= chunk_rows:
            i0 = emitted
            columns = _slice_columns(i0, i0 + chunk_rows, timestamps)
            emitted += chunk_rows
            yield ("chunk", {"i0": i0, "columns": columns})

    if cancelled:
        return
    # tail chunk (rows that did not fill a full CHUNK_ROWS window)
    if len(rows) > emitted:
        i0 = emitted
        columns = _slice_columns(i0, len(rows), timestamps)
        yield ("chunk", {"i0": i0, "columns": columns})

    # The authoritative full frame: map the WHOLE accumulation once (timestamps fold in here too).
    full_columns = _map_columns(binding, _rows_to_payload(rows), timestamps) if rows else {}
    yield ("final", full_columns)


def stream(
    *,
    ckpt_path: str,
    data_paths: dict[str, Any],
    decode_mode: str,
    sensor_type_ids: list[int] | None,
    device: str | None,
    chronos_model_path: str | None,
    cache_dir: str | None,
    should_cancel: Any = None,
):
    """LiveBackend-facing streaming entry point (the streaming sibling of predict()).

    Mirrors predict()'s top-level signature so LiveBackend stays torch-free: it builds the torch
    run-context + the per-step x-axis HERE (the adapter owns torch), then drives predict_stream and
    re-yields its ("chunk", {...}) / ("final", full_columns) items. The terminal ("final") item also
    carries the sensor registry + capabilities (the mode/combo-invariant meta LiveBackend ingests),
    so the backend needs no second adapter call. A cancelled stream ends WITHOUT a ("final")."""
    binding = _prepare_binding(data_paths, ckpt_path, cache_dir, chronos_model_path)
    binding["__decode_mode__"] = decode_mode
    model, dev, data_cfg, dataset, loader = _build_run_context(binding, device)

    # The per-step x-axis is data-shape driven (NOT decode driven), so we resolve it up-front from
    # the built dataset's known length -- same source predict() uses, just before the decode runs.
    n_rows = len(dataset) if hasattr(dataset, "__len__") else 0
    timestamps = _reconstruct_timestamps(binding, data_cfg, dataset, n_rows) if n_rows else None

    for kind, body in predict_stream(
        binding, model, loader, dev,
        sensor_type_ids=sensor_type_ids, timestamps=timestamps, should_cancel=should_cancel,
    ):
        if kind == "final":
            yield ("final", _wrap_predict_payload(binding, data_paths, body, data_cfg))
        else:
            yield (kind, body)


def sensors(
    *,
    ckpt_path: str | None,
    data_paths: dict[str, Any],
    device: str | None = None,
) -> dict[str, Any]:
    """Return the per-device input-sensor signals for the sensor sub-panel.

    MVP: this is OPTIONAL. If the binding provides a ``sensors_fn`` (module:fn) we call it to build
    the regularized per-device frame; otherwise we raise NotImplementedError so LiveBackend degrades
    gracefully (the API returns 422 for the sensor panel and the occupancy curve still renders)."""
    binding = _extract_binding(data_paths)
    # Put model_src on sys.path BEFORE the bound sensors_fn runs. A sensors_fn that reads
    # per-device signals from the model repo imports that repo's package; /sensors is usually
    # hit before the first /infer, so without this the first import could resolve+cache a WRONG
    # top-level package, breaking the dataset build on the next /infer. predict() adds it via
    # _build_model; sensors() adds it too so neither request order can poison the import cache.
    _ensure_on_path(binding.get("model_src"))
    sensors_ref = binding.get("sensors_fn")
    if not sensors_ref:
        raise NotImplementedError(
            "occupancy live binding has no 'sensors_fn'; the sensor sub-panel is unavailable in "
            "live mode (the occupancy curve + events still render). Provide binding['sensors_fn'] "
            "to enable it."
        )
    fn = _import_attr(sensors_ref)
    out = fn(ckpt_path=ckpt_path, data_paths=data_paths, device=device)
    if not isinstance(out, dict) or "columns" not in out:
        raise RuntimeError("bound sensors_fn must return a dict with a 'columns' mapping")
    return out
