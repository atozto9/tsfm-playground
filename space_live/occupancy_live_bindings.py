"""LOCAL-ONLY (gitignored) live bindings for the committed occupancy_live_adapter.

NEVER committed. This module supplies the OPTIONAL binding callables the committed adapter
(src/tsfm_playground/occupancy_live_adapter.py) reads from configs/occupancy-space.local.yaml:

    occupancy.live_binding.ingest      -> ingest(data_cfg) -> DataFrame with a 'time' column
    occupancy.live_binding.sensors_fn  -> sensors_fn(ckpt_path, data_paths, device) -> {columns,...}
    occupancy.live_binding.infer_fn    -> masked_predict_and_collect(model, loader, device, *,
                                            mode, allowed_sensor_type_ids=None, ...) -> preds dict

Both render fixes (real date x-axis, sensor panel) need data that ALREADY exists inside the dataset
build (tsm-trainer .../data/neural_hmm_csv.py). The infer wrapper adds per-combo masked inference so
LIVE mode runs the SAME masked path the per-combo replay export uses (any of the 127 capability
combos -> a real ~slow masked forward), consistent with replay — both mask by WRAPPING the dataset's
sensor_mask, DROPPING rows that lose every sensor under the mask (the model REQUIRES >=1 valid sensor
per sample, models/neural_hmm.py:242), and calling the UNCHANGED predict_and_collect. Neither depends
on inference_modes masking internals that may be absent on SPACE. Because the committed adapter needs a
FULL-LENGTH payload (n_rows must equal the dataset length or it drops the timestamps), the LIVE wrapper
SCATTERS the valid-row predictions back to full length N: invalid (all-zero-mask) rows are carry-forward
filled (no observation -> belief unchanged). All internal/platform tokens (capability UUIDs,
SmartThings capability names, device_longid, model module names) stay HERE, never in the committed
adapter.

Drop this file on PYTHONPATH of the serving env, e.g.:
    export PYTHONPATH="/abs/path/to/tsfm-playground-private/space_live:$PYTHONPATH"
then bind it from the gitignored overlay:
    ingest:     "occupancy_live_bindings:rebuild_sample_table"
    sensors_fn: "occupancy_live_bindings:live_sensor_panel"
    infer_fn:   "occupancy_live_bindings:masked_predict_and_collect"   # per-combo masking (live)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# The committed UUID_capability -> <cap>_<n> anonymizer already used for the committed artifacts.
# Reuse it verbatim so live-mode device labels MATCH the replay artifacts (no second mapping to keep
# in sync). occupancy_real_ingest.py lives next to this file (same gitignored dir).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import occupancy_real_ingest as _ingest  # noqa: E402  (gitignored, local-only)

# tsm-trainer capability UUID/name -> generic capability + numeric type-id. INTERNAL TOKENS — never
# committed. The cap names + type-ids mirror gen_example_occupancy_artifacts.SENSORS / the committed
# adapter's _CAPABILITY_BY_TYPE_ID, so live labels line up 1:1 with replay. These are the PLAYGROUND
# type-ids (what the UI sends in `sensor_type_ids`).
_CAP_TYPE_ID = {
    "motion": 0, "contact": 1, "temperature": 2, "power": 3,
    "energy": 4, "humidity": 5, "switch": 6,
}

# CRITICAL: the MODEL numbers capabilities DIFFERENTLY from the playground. The trainer's
# DEFAULT_SENSOR_TYPE_MAP (tsm-trainer .../data/neural_hmm_csv.py:20) is the id space the model's
# `sensor_type_ids` tensor + `_apply_sensor_mask_filter` operate on:
#     motionSensor=0 contactSensor=1 temperatureMeasurement=2 powerMeter=3 energyMeter=4
#     illuminanceMeasurement=5 relativeHumidityMeasurement=6 ... switch=10
# So playground humidity(5) -> model 6, playground switch(6) -> model 10; motion/contact/temperature/
# power/energy already match. Masking by the playground id WITHOUT remapping would mask the wrong
# capability (or nothing) for humidity/switch -> a silently wrong curve. The map below is the DEFAULT;
# the wrapper prefers the bound model's actual `config.sensor_type_map` when the data-config exposes it
# (a retrained model may renumber), and falls back to this. PLAYGROUND_CAP_NAME_BY_ID names each
# playground id so we can look its capability up in the model's own map.
PLAYGROUND_CAP_NAME_BY_ID = {
    0: "motionSensor", 1: "contactSensor", 2: "temperatureMeasurement", 3: "powerMeter",
    4: "energyMeter", 5: "relativeHumidityMeasurement", 6: "switch",
}
# Hardcoded fallback playground_id -> model_id, used only if the bound config has no sensor_type_map.
_DEFAULT_PG_TO_MODEL_TYPE_ID = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 6, 6: 10}


# --------------------------------------------------------------------------------------------------
# 0) infer_fn: per-combo MASKED inference for LIVE mode (the same masked path the per-combo export uses).
# --------------------------------------------------------------------------------------------------
def _model_type_id_map(loader) -> dict[int, int]:
    """Build playground_type_id -> model_type_id, preferring the model's OWN id space.

    The committed adapter passes playground ids (0..6) in `allowed_sensor_type_ids`. The model's
    `sensor_type_ids` tensor + `_apply_sensor_mask_filter` use the trainer's id space (humidity=6,
    switch=10, ...). We translate so a playground toggle masks the RIGHT capability.

    Source of truth, in priority order:
      1. The trainer's DEFAULT_SENSOR_TYPE_MAP (capability_name -> model_id), imported from the bound
         data module — so if a retrain renumbers, we follow it automatically. We look up each
         playground id's capability NAME (PLAYGROUND_CAP_NAME_BY_ID) in that map.
      2. The hardcoded _DEFAULT_PG_TO_MODEL_TYPE_ID fallback (identical to today's trainer defaults).

    AGREEMENT WITH THE PER-COMBO EXPORT: export_occupancy_combos.py reads the remap from the model
    yaml's `data.sensor_type_map` by capability NAME, with a `--type-id-map` override. The current
    checkpoint's yaml carries NO `sensor_type_map`, so the model falls back to DEFAULT_SENSOR_TYPE_MAP
    — which is exactly what this function reads. So LIVE here and the REPLAY export resolve the SAME
    playground->model ids and mask identically. If a retrain ADDS a non-default `data.sensor_type_map`
    to its yaml, the module-level DEFAULT_SENSOR_TYPE_MAP would be stale here; pass the same mapping the
    export used via `binding.infer_kwargs.type_id_map` (playground_id -> model_id) to override entirely.
    """
    name_to_model_id: dict[str, int] | None = None
    try:
        from data import neural_hmm_csv as nh  # internal; on sys.path via model_src
        raw = getattr(nh, "DEFAULT_SENSOR_TYPE_MAP", None)
        if isinstance(raw, dict) and raw:
            name_to_model_id = {str(k): int(v) for k, v in raw.items()}
    except Exception:
        name_to_model_id = None
    out: dict[int, int] = {}
    for pg_id, cap_name in PLAYGROUND_CAP_NAME_BY_ID.items():
        if name_to_model_id is not None and cap_name in name_to_model_id:
            out[pg_id] = name_to_model_id[cap_name]
        else:
            out[pg_id] = _DEFAULT_PG_TO_MODEL_TYPE_ID[pg_id]
    return out


def masked_predict_and_collect(
    model,
    loader,
    device,
    *,
    mode: str = "door_reset",
    allowed_sensor_type_ids=None,
    type_id_map: dict[int, int] | None = None,
    house_ids=None,
    house_boundaries=None,
    **kwargs,
):
    """LIVE per-combo masked inference wrapper around the SPACE predict_and_collect.

    Drop-in `infer_fn` for the committed occupancy_live_adapter (bind it via
    `occupancy.live_binding.infer_fn` + `sensor_ids_kwarg: allowed_sensor_type_ids`). It returns the
    SAME `predict_and_collect`-shaped dict (sample_idx / house_id / sample_kind / p_occupy /
    p_stay/p_leave/p_enter / y_state / y_event / door_event_exists / previous_p_occupy_input / ...),
    so the adapter's column mapping is unchanged — because it IS predict_and_collect's own output.

    Why a wrapper and not `predict_and_collect` directly: the SPACE `predict_and_collect` does NOT
    accept `allowed_sensor_type_ids`, and the SPACE inference_modes may not even expose
    `_evaluate_parallel` / `_apply_sensor_mask_filter`. So instead of reaching into inference_modes
    internals (which differ from the local tsm-trainer copy), this wrapper applies the canonical mask
    by WRAPPING THE DATASET, DROPPING zero-sensor rows, and calling the UNCHANGED predict_and_collect:
      1. maps playground ids (0..6) -> model ids (humidity 5->6, switch 6->10, ...) via _model_type_id_map
         (or an explicit `type_id_map` from the binding),
      2. wraps the loader's dataset so each sample's `sensor_mask` becomes
         `sensor_mask & (sensor_type_ids ∈ allowed_model_ids)` — the EXACT semantics of
         ctx_ablation/inference_modes.py:81 `_apply_sensor_mask_filter`, but applied at the dataset
         layer so it depends only on the sample dict's `sensor_mask` + `sensor_type_ids` keys (both
         confirmed present on SPACE), not on any masking internals,
      3. DROPS rows whose masked sensor_mask is all-False (the model REQUIRES >=1 valid sensor:
         models/neural_hmm.py:242 raises inside forward on an empty mask, exactly why the canonical
         reference filters with has_valid = modified_mask.any(dim=1) before model(**batch)); runs
         predict_and_collect over a torch Subset of the valid rows, with house_boundaries recomputed,
      4. SCATTERS the per-step predictions back to FULL length N: valid rows get their predictions;
         invalid (all-zero-mask) rows are carry-forward filled (ffill of the prob columns; first-row
         fallback 0.5 for p_occupy) so the returned dict has n_rows == N. The GT columns
         (y_state / y_event / door_event_exists) are taken from the FULL dataset so they are exact for
         every row. predict_and_collect is resolved from the bound infer module and works for EVERY
         mode (rolling/door_reset and the parallel teacher/uniform/trivial).

    allowed_sensor_type_ids is None  => the ORIGINAL loader is passed through unchanged => byte-for-byte
    the current full-set behavior (the default live combo is identical to the unmasked path).

    Mask + fill semantics: a sample's sensor_mask is intersected with the allowed-type set; rows that
    keep >=1 sensor are forwarded, rows that lose every sensor are DROPPED before the forward (the model
    cannot pool an empty sensor set). The dropped rows are then refilled by CARRY-FORWARD on the belief
    columns — no observation at this step => the occupancy belief is held at its last value (first-row
    fallback 0.5). This keeps the returned dict full-length and in dataset order, so the adapter maps
    n_rows == N and the reconstructed timestamps align 1:1.
    """
    import torch  # lazy; only imported when the wrapper actually runs (on SPACE)
    from ctx_ablation import inference_modes as im  # internal; on sys.path via model_src
    from torch.utils.data import DataLoader, Subset  # lazy

    # Resolve predict_and_collect WITHOUT touching any masking internals (those may be absent on SPACE).
    predict_and_collect = getattr(im, "predict_and_collect", None)
    if predict_and_collect is None:
        raise AttributeError("ctx_ablation.inference_modes has no predict_and_collect")
    valid_modes = getattr(im, "VALID_MODES", None) or getattr(im, "MODE_REGISTRY", None)
    if valid_modes is not None and mode not in valid_modes:
        raise ValueError(f"unknown mode {mode!r}; choices: {sorted(valid_modes)}")

    dev = device if isinstance(device, torch.device) else torch.device(str(device))

    # allowed_sensor_type_ids is None => no masking => pass the ORIGINAL loader straight through
    # (byte-for-byte the full-length unmasked path; no drop, no scatter).
    if allowed_sensor_type_ids is None:
        return predict_and_collect(
            model, loader, dev, mode=mode,
            house_boundaries=house_boundaries, house_ids=house_ids,
        )

    # 1) translate playground ids -> the model's id space; build the `set[int]` the mask needs.
    pg_ids = [int(t) for t in allowed_sensor_type_ids]
    id_map = dict(type_id_map) if type_id_map else _model_type_id_map(loader)
    try:
        allowed_model_ids = {int(id_map[pg]) for pg in pg_ids}
    except KeyError as exc:
        raise RuntimeError(
            f"masked_predict_and_collect: playground sensor id {exc.args[0]!r} has no model "
            f"type-id mapping (id_map keys={sorted(id_map)}). Pass binding.infer_kwargs.type_id_map "
            "if the model renumbers capabilities."
        ) from exc

    # 2) mask-wrap the dataset, then DROP rows whose masked sensor_mask is all-False — the model
    #    raises ValueError("Each sample must contain at least one valid sensor") inside its pooling
    #    on an empty mask (models/neural_hmm.py:242), exactly what the canonical reference filters with
    #    has_valid = modified_mask.any(dim=1) before model(**batch).
    base_ds = loader.dataset
    n_full = len(base_ds)
    masked_cls = _make_masked_dataset_cls()
    masked_ds = masked_cls(base_ds, allowed_model_ids)
    valid_idx = _valid_indices(base_ds, allowed_model_ids)
    n_kept = int(len(valid_idx))
    if n_kept == 0:
        # No row keeps a sensor under this combo => predict NOTHING; return a full-length carry-forward
        # of the uninformative prior (every belief held at 0.5, GT copied from the dataset).
        return _scatter_to_full_length(None, np.empty(0, dtype=np.int64), base_ds, n_full,
                                       house_boundaries=house_boundaries, house_ids=house_ids)

    run_ds = masked_ds if n_kept == n_full else Subset(masked_ds, valid_idx.tolist())
    sub_bnds = (list(house_boundaries) if house_boundaries else []) if n_kept == n_full \
        else _subset_house_boundaries(house_boundaries, valid_idx, n_full)
    masked_loader = _rebuild_loader_with_masked_dataset(
        DataLoader, loader, masked_ds=run_ds)

    # 3) UNCHANGED predict_and_collect over the valid-row subset — same call shape as the full export.
    preds_valid = predict_and_collect(
        model, masked_loader, dev, mode=mode,
        house_boundaries=sub_bnds, house_ids=house_ids,
    )
    if n_kept == n_full:
        return preds_valid  # nothing dropped => already full-length, no scatter needed.

    # 4) SCATTER the K valid-row predictions back to full length N (carry-forward on the dropped rows)
    #    so the adapter sees n_rows == N and the reconstructed timestamps align 1:1.
    return _scatter_to_full_length(preds_valid, valid_idx, base_ds, n_full,
                                   house_boundaries=house_boundaries, house_ids=house_ids)


def _make_masked_dataset_cls():
    """Define the masked-dataset wrapper lazily (torch import deferred to call time, on SPACE).

    Mirrors export_occupancy_combos._MaskedSensorDataset so LIVE and the per-combo REPLAY export mask
    IDENTICALLY: each sample's sensor_mask -> sensor_mask & (sensor_type_ids ∈ allowed_model_ids),
    every other key untouched, the base dataset unmutated, N + order preserved."""
    import torch
    from torch.utils.data import Dataset

    class _MaskedSensorDataset(Dataset):
        def __init__(self, base, allowed_model_ids):
            self.base = base
            self._allowed = torch.as_tensor(
                sorted(int(t) for t in allowed_model_ids), dtype=torch.long)

        def __len__(self):
            return len(self.base)

        def __getitem__(self, idx):
            sample = self.base[idx]
            if not (isinstance(sample, dict) and "sensor_mask" in sample
                    and "sensor_type_ids" in sample):
                raise KeyError(
                    "masked_predict_and_collect: each sample must be a dict with 'sensor_mask' and "
                    f"'sensor_type_ids'; got "
                    f"{list(sample) if isinstance(sample, dict) else type(sample)}")
            out = dict(sample)  # shallow copy — base sample dict untouched
            type_ids = sample["sensor_type_ids"]
            original = sample["sensor_mask"]
            allowed = self._allowed.to(type_ids.device)
            out["sensor_mask"] = original.bool() & torch.isin(type_ids, allowed)
            return out

    return _MaskedSensorDataset


def _rebuild_loader_with_masked_dataset(DataLoader, loader, *, masked_ds):
    """Return a new DataLoader over `masked_ds` (an already-built mask-wrapped dataset OR a Subset of
    it), copying the original loader's knobs (batch_size, collate_fn, num_workers, pin_memory) and
    forcing shuffle=False so the LIVE decision order is identical to the unmasked path. drop_last is
    forced False so the dropped-row subset is never further truncated."""
    return DataLoader(
        masked_ds,
        batch_size=getattr(loader, "batch_size", 1) or 1,
        shuffle=False,
        collate_fn=getattr(loader, "collate_fn", None),
        num_workers=getattr(loader, "num_workers", 0),
        pin_memory=getattr(loader, "pin_memory", False),
        drop_last=False,
    )


def _stacked_mask_and_types(ds):
    """Bulk-read the dataset's stacked sensor_mask [N, S] (bool) + sensor_type_ids [N, S] (long) in a
    single pass, preferring NeuralHMMFeatureDataset.tensors (confirmed layout). Returns None if the
    dataset has no `.tensors` dict with both keys (-> caller falls back to a per-sample pass)."""
    tensors = getattr(ds, "tensors", None)
    if isinstance(tensors, dict) and "sensor_mask" in tensors and "sensor_type_ids" in tensors:
        return tensors["sensor_mask"].bool(), tensors["sensor_type_ids"].long()
    return None


def _valid_indices(ds, allowed_model_ids) -> np.ndarray:
    """Indices of rows that keep >=1 valid sensor under the combo mask:
    has_valid = (sensor_mask & (sensor_type_ids ∈ allowed_model_ids)).any(), mirroring
    ctx_ablation/inference_modes.py:103. Bulk-reads ds.tensors[...] when available; otherwise walks
    __getitem__ (slower, identical result)."""
    import torch
    n = len(ds)
    allowed = torch.as_tensor(sorted(int(t) for t in allowed_model_ids), dtype=torch.long)
    stacked = _stacked_mask_and_types(ds)
    if stacked is not None:
        masks, type_ids = stacked
        keep = (masks & torch.isin(type_ids, allowed)).any(dim=1)
        return torch.nonzero(keep, as_tuple=False).squeeze(-1).cpu().numpy().astype(np.int64)
    keep_idx = []
    for i in range(n):
        s = ds[i]
        if (s["sensor_mask"].bool() & torch.isin(s["sensor_type_ids"].long(), allowed)).any():
            keep_idx.append(i)
    return np.asarray(keep_idx, dtype=np.int64)


def _subset_house_boundaries(house_boundaries, valid_idx: np.ndarray, n_full: int) -> list[int]:
    """Recompute house_boundaries for the valid-row Subset. `house_boundaries` are the cut indices
    BETWEEN houses in the full dataset (SPACE convention bounds = [0] + house_boundaries + [N]); a
    single-house dataset has []. For each original segment count survivors in valid_idx and emit the
    running cumulative survivor count as the subset's between-house boundaries."""
    if not house_boundaries:
        return []
    edges = [0] + list(house_boundaries) + [n_full]
    sub_bnds: list[int] = []
    running = 0
    vi = np.asarray(valid_idx, dtype=np.int64)
    for h_i in range(len(edges) - 1):
        running += int(np.count_nonzero((vi >= edges[h_i]) & (vi < edges[h_i + 1])))
        if h_i < len(edges) - 2:  # between-house boundary only (no trailing N)
            sub_bnds.append(running)
    return sub_bnds


# Belief columns that carry forward over a no-observation (dropped) row, and their first-row fallback.
_CARRY_PROB_DEFAULTS = {
    "p_occupy": 0.5, "p_stay": 1.0, "p_leave": 0.0, "p_enter": 0.0,
    "previous_p_occupy_input": 0.5, "alpha_prev_input_unocc": 0.5, "alpha_prev_input_occ": 0.5,
}
# GT columns are pulled EXACTLY from the full dataset (independent of masking), else filled with 0.
_GT_FROM_DATASET = {"y_state": 0, "y_event": 0, "door_event_exists": 0.0}


def _dataset_gt_full(ds, n_full: int) -> dict[str, np.ndarray]:
    """Read y_state / y_event / door_event_exists for ALL N rows from the dataset tensors (these do not
    depend on the sensor mask), so scattered rows carry their true GT. Missing keys default to 0."""
    out: dict[str, np.ndarray] = {}
    tensors = getattr(ds, "tensors", None)
    for key, default in _GT_FROM_DATASET.items():
        if isinstance(tensors, dict) and key in tensors:
            out[key] = tensors[key].detach().cpu().numpy()
        else:
            out[key] = np.full(n_full, default)
    return out


def _scatter_to_full_length(preds_valid, valid_idx: np.ndarray, base_ds, n_full: int,
                            *, house_boundaries=None, house_ids=None) -> dict[str, np.ndarray]:
    """Scatter the K valid-row predictions back to full length N. Valid rows take their predicted
    values; dropped (no-observation) rows carry forward the previous belief (ffill on the prob columns;
    first-row fallback from _CARRY_PROB_DEFAULTS). GT columns (y_state/y_event/door_event_exists) are
    taken from the full dataset so every row is exact. sample_idx is 0..N-1; sample_kind is re-derived
    from door_event_exists; house_id is recomputed over the full N from house_boundaries/house_ids.

    preds_valid is None when NO row survived the mask (every belief stays at its prior)."""
    gt = _dataset_gt_full(base_ds, n_full)
    door_full = np.asarray(gt["door_event_exists"], dtype=np.float32)

    # Which prob/belief columns to scatter+ffill: the union of carry defaults and whatever the run
    # produced (so e.g. alpha_prev_input_* present in the SPACE preds are carried too).
    prob_cols = list(_CARRY_PROB_DEFAULTS)
    if preds_valid is not None:
        prob_cols = [c for c in prob_cols if c in preds_valid] or prob_cols

    out: dict[str, np.ndarray] = {}
    vi = np.asarray(valid_idx, dtype=np.int64)
    is_valid = np.zeros(n_full, dtype=bool)
    is_valid[vi] = True
    # Vectorized carry-forward: src_idx[i] = the last valid row at/<= i (-1 before the first valid row).
    pos = np.where(is_valid, np.arange(n_full), -1)
    src_idx = np.maximum.accumulate(pos)

    for col in prob_cols:
        default = float(_CARRY_PROB_DEFAULTS[col])
        if preds_valid is None or col not in preds_valid or len(vi) == 0:
            out[col] = np.full(n_full, default, dtype=np.float32)
            continue
        valid_vals = np.asarray(preds_valid[col], dtype=np.float64)  # length K, in valid-row order
        # rank of each full row among the valid rows it carries from (0..K-1); -1 rows take the default.
        rank = np.cumsum(is_valid) - 1                                # [N] int
        full = np.where(src_idx >= 0, valid_vals[np.clip(rank, 0, len(valid_vals) - 1)], default)
        out[col] = full.astype(np.float32)

    # GT columns: exact from the dataset.
    out["y_state"] = np.asarray(gt["y_state"], dtype=np.int64)
    out["y_event"] = np.asarray(gt["y_event"], dtype=np.int64)
    out["door_event_exists"] = door_full
    # bookkeeping columns over the full grid.
    out["sample_idx"] = np.arange(n_full, dtype=np.int64)
    out["sample_kind"] = np.where(door_full > 0.5, "door", "stay").astype(object)
    out["house_id"] = _house_ids_full(n_full, house_boundaries, house_ids)
    return out


def _house_ids_full(n_full: int, house_boundaries, house_ids) -> np.ndarray:
    """Recreate the per-row house_id array over the full N (same rule as predict_and_collect)."""
    if house_ids and house_boundaries is not None:
        ids = np.empty(n_full, dtype=object)
        edges = [0] + list(house_boundaries) + [n_full]
        for h_i in range(len(edges) - 1):
            ids[edges[h_i]:edges[h_i + 1]] = house_ids[min(h_i, len(house_ids) - 1)]
        return ids
    if house_ids:
        return np.array([house_ids[0]] * n_full, dtype=object)
    return np.array(["all"] * n_full, dtype=object)


# --------------------------------------------------------------------------------------------------
# 1) ingest: rebuild the per-decision-step SAMPLES table (the 'time' column), in sample_idx order.
# --------------------------------------------------------------------------------------------------
def rebuild_sample_table(data_cfg) -> pd.DataFrame:
    """Return a DataFrame with a 'time' column = the per-decision-step times, in the SAME order
    predict_and_collect emits (sample_idx = 0..N-1 = dataset row order).

    This is a PURE-PANDAS slice of build_neural_hmm_dataset_from_csv: we run exactly the sample
    builders it runs, but STOP before _extract_chronos_features (no Chronos-2, no embeddings, no GPU).
    The committed adapter's _reconstruct_timestamps() calls this, reads samples['time'], sorts it, and
    requires len(samples) == n_rows (the infer payload length) before adopting it as the x-axis.

    Order proof (file:line, tsm-trainer .../data/neural_hmm_csv.py):
      - build_neural_hmm_dataset_from_csv:1318 loads sensor_df, then because the live config sets
        occupancy_csv + event_csv (separate-label mode) takes _load_separate_label_samples:1330.
      - _load_separate_label_samples ends with `samples.sort_values("time").reset_index(drop=True)`
        (:984) -> the canonical decision-step order.
      - _extract_chronos_features iterates that same `samples` row order (sample_idx, :1240) to build
        the dataset tensors; DataLoader(shuffle=False) + predict_and_collect emit sample_idx 0..N-1
        in that order (ctx_ablation/inference_modes.py:876). So samples['time'] aligns to the preds.

    We import the builders from the bound data module via the same data_cfg the adapter already built,
    so this stays model-agnostic at the call site; only THIS file knows the function names.
    """
    from data import neural_hmm_csv as nh  # internal module; on sys.path via model_src

    sensor_df = nh._load_sensor_frame(data_cfg)
    if getattr(data_cfg, "occupancy_csv", None) and getattr(data_cfg, "event_csv", None):
        samples = nh._load_separate_label_samples(data_cfg, sensor_df.index)
    else:  # door-event-only fallback (mirrors build_neural_hmm_dataset_from_csv:1332-1333)
        event_samples = nh._load_event_samples(data_cfg, sensor_df.index)
        samples = nh._add_stay_samples(event_samples, sensor_df.index, data_cfg)
    # Defensive: guarantee the exact final ordering the embedding extractor consumes.
    samples = samples.sort_values("time").reset_index(drop=True)
    return samples[["time"]]


# --------------------------------------------------------------------------------------------------
# 2) sensors_fn: the per-device, ANONYMIZED sensor frame for the sensor sub-panel.
# --------------------------------------------------------------------------------------------------
def live_sensor_panel(*, ckpt_path: str | None, data_paths: dict[str, Any],
                      device: str | None = None) -> dict[str, Any]:
    """Return {columns, device_capability, sensor_stats, devices, house_id, step_count} for the
    occupancy sensor sub-panel, built from the bound data-config's sensor CSV and ANONYMIZED via the
    committed-artifact anonymizer (occupancy_real_ingest). Contract: a dict with a 'columns' mapping
    (the committed adapter.sensors() validates `"columns" in out`); OccupancySensorsResponse consumes
    the rest.

    Why we build it HERE (not from neural_hmm_csv._load_sensor_frame directly): _load_sensor_frame
    returns columns named '<device_longid>_<vendorCapability>' (real UUIDs + SmartThings capability
    names = §0 tokens). occupancy_real_ingest._sensor_frame_per_device already maps those to generic
    '<cap>_<n>' labels (energyMeter->energy_1, ...), drops device_longid, and resamples per device onto
    the 300s grid — exactly what the committed sensors.parquet uses. We reuse it so live + replay match.
    """
    binding = (data_paths or {}).get("binding") or {}
    data_section = dict(binding.get("data") or {})
    csv_dir = _resolve_csv_dir(data_section)
    house_id = str((data_paths or {}).get("house_id") or binding.get("house_id") or "house_0000")

    # The decision-step grid (epoch seconds) the predictions live on, so the sensor panel shares the
    # SAME x-axis as the occupancy curve. Rebuild it pure-pandas from the bound data-config.
    unix = _decision_step_unix(binding, data_section)

    merged = _ingest._read_merged(csv_dir)                       # UUID/long-format -> generic caps
    caps = [c for c in _CAP_TYPE_ID if c in set(merged["cap"])]  # only caps actually present
    label_map = _ingest._device_label_map(merged, caps)         # {cap: {longid -> <cap>_<n>}}
    sensor_df = _ingest._sensor_frame_per_device(merged, unix, label_map)  # timestamp_unix + <cap>_<n>

    columns = {c: [float(v) for v in sensor_df[c].to_numpy()] for c in sensor_df.columns
               if c != "timestamp_unix"}
    columns["timestamp_unix"] = [int(v) for v in sensor_df["timestamp_unix"].to_numpy()]
    device_capability = {
        label: _CAP_TYPE_ID[cap]
        for cap, lmap in label_map.items() for label in lmap.values()
    }
    sensor_stats = {
        c: {"min": float(np.min(sensor_df[c])), "max": float(np.max(sensor_df[c]))}
        for c in sensor_df.columns if c != "timestamp_unix"
    }
    devices = [c for c in sensor_df.columns if c != "timestamp_unix"]
    return {
        "house_id": house_id,
        "columns": columns,
        "device_capability": device_capability,
        "sensor_stats": sensor_stats,
        "devices": devices,
        "capabilities": sorted({cap for cap in label_map}),
        "step_count": int(len(unix)),
    }


# --------------------------------------------------------------------------------------------------
# helpers (internal-only)
# --------------------------------------------------------------------------------------------------
def _resolve_csv_dir(data_section: dict[str, Any]) -> Path:
    """The dir holding house_0000_merged.csv / _occupancy.csv / _door_event.csv (what
    occupancy_real_ingest._read_merged expects). Derive it from the bound sensor_csv path."""
    sensor_csv = data_section.get("sensor_csv")
    if not sensor_csv:
        raise RuntimeError("live_sensor_panel: binding.data.sensor_csv is required")
    return Path(sensor_csv).parent


def _decision_step_unix(binding: dict[str, Any], data_section: dict[str, Any]) -> np.ndarray:
    """Recover the per-decision-step epoch-seconds grid the predictions live on, pure-pandas, by
    rebuilding the SAME sample table the model decoded over (so the sensor panel shares the x-axis).
    Falls back to occupancy_real_ingest's 300s grid only if the data module is unreachable."""
    try:
        from data import neural_hmm_csv as nh  # on sys.path via model_src

        data_cfg = _reconstruct_data_cfg(binding)
        samples = nh._load_separate_label_samples(data_cfg, nh._load_sensor_frame(data_cfg).index)
        samples = samples.sort_values("time").reset_index(drop=True)
        t = pd.to_datetime(samples["time"]).to_numpy().astype("datetime64[s]").astype("int64")
        return t
    except Exception:
        # Last-resort regular grid over the test window (matches gen_example_occupancy_artifacts).
        start = _ingest._csv_unix(pd.Series([data_section.get("split_start_time")]))[0]
        end = _ingest._csv_unix(pd.Series([data_section.get("split_end_time")]))[0]
        n = int((end - start) // _ingest.STEP_SECONDS) + 1
        return start + np.arange(n) * _ingest.STEP_SECONDS


def _reconstruct_data_cfg(binding: dict[str, Any]):
    """Rebuild the bound NeuralHMMCSVConfig the same way the committed adapter does, so the sensor
    grid matches the inference grid. Imports the bound data-config class by its opaque name."""
    import importlib

    import yaml

    ref = binding["data_config_class"]
    mod_name, _, attr = str(ref).partition(":")
    data_config_cls = getattr(importlib.import_module(mod_name), attr)
    with open(binding["model_config_yaml"], encoding="utf-8") as f:
        section = (yaml.safe_load(f) or {}).get("data") or {}
    overrides = dict(binding.get("data") or {})
    for k in ("split_start_time", "split_end_time", "split_name"):
        if binding.get(k) is not None:
            overrides[k] = binding[k]
    merged = {**section, **overrides}
    from dataclasses import fields as _f
    accepted = {fld.name for fld in _f(data_config_cls)}
    return data_config_cls(**{k: v for k, v in merged.items() if k in accepted})
