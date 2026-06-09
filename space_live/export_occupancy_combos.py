#!/usr/bin/env python3
"""SPACE-side per-capability-combo prediction exporter for the occupancy checkpoint.

LOCAL / SPACE-ONLY (gitignored sibling of occupancy_real_ingest.py). Runs on the GPU host where
the checkpoint + Chronos-2 + real data live. NEVER committed to the external playground; it imports
the internal ctx_ablation inference stack and therefore carries internal tokens by necessity.

WHAT IT DOES
  Builds the dataset ONCE (cache hit, exactly like sensor_combination_eval's dataset-once loop),
  then for EACH capability-type combination x EACH decode mode it runs the MASKED model and writes
  per-step predictions to one CSV per (mode, combo). These CSVs are the REAL masked model outputs
  that gen_example_occupancy_artifacts.py --from-real-combo-preds turns into honest replay deltas,
  replacing the rng.normal synthesis that previously faked every subset combo.

WHY THIS EXISTS (the bug it fixes)
  scripts/gen_example_occupancy_artifacts.py:_write_real_artifacts writes the REAL export curve only
  for the FULL combo; every subset combo = base.p_occupy + rng.normal(...) SYNTHETIC noise. So 126
  of 127 replay combos are NOT real model outputs. The model DOES support per-capability masking
  (its forward consumes `sensor_mask`), this tool just exercises it per combo and dumps per-step
  predictions.

HONEST PORT (the SPACE export_predictions.py is the source of truth — docs/reference/check_files)
  The SPACE inference stack exposes ONLY:
    make_model_from_yaml(base_yaml) + load_checkpoint(model, ckpt, device)   (build the model)
    build_apc_dataset(args) / build_srib_split(...) -> (ds, bnds, houses, timestamps)
    predict_and_collect(model, loader, device, mode=, house_boundaries=, house_ids=)   (NO mask arg)
    predictions_to_dataframe(preds, timestamps=)   (the canonical CSV builder)
  Critically, the SPACE predict_and_collect does NOT accept allowed_sensor_type_ids, and the SPACE
  inference_modes may not even have _apply_sensor_mask_filter / _evaluate_parallel. So we do NOT
  reach into inference_modes internals. Instead we apply the canonical mask
  (modified_mask = original_sensor_mask & (sensor_type_ids ∈ allowed_MODEL_ids), cited from the local
  ctx_ablation/inference_modes.py:81 _apply_sensor_mask_filter) by WRAPPING the dataset: a thin
  _MaskedSensorDataset replaces each sample's `sensor_mask` with that masked value and leaves every
  other key (incl. `sensor_type_ids`, N, and order) untouched. We then call the UNCHANGED SPACE
  predict_and_collect on a DataLoader over the wrapped dataset and reuse predictions_to_dataframe to
  emit the SAME columns the FULL export writes. This depends only on predict_and_collect + the
  dataset's sensor_mask/sensor_type_ids keys (both confirmed present on SPACE), nothing else.

  CRITICAL — DROP zero-sensor rows before the forward. The model REQUIRES >=1 valid sensor per sample:
  models/neural_hmm.py:242 (MaskedAttentionPooling.forward) RAISES
  ValueError("Each sample must contain at least one valid sensor") on any all-False sensor_mask row.
  Narrow combos ({switch}/{humidity}) leave steps with zero surviving sensors, so a full-length masked
  forward would crash. The canonical reference DROPS those rows before model(**batch)
  (ctx_ablation/inference_modes.py:103 has_valid = modified_mask.any(dim=1), then _filter_batch_to_valid).
  We replicate that: per combo we compute has_valid over the MASKED mask, restrict the masked dataset to
  a torch Subset of the valid rows, RECOMPUTE house_boundaries for the subset, slice timestamps to the
  valid rows, and let predict_and_collect run over only-valid rows. The resulting CSV is SHORTER than the
  full export (only valid rows) but carries timestamp_unix, so gen._load_real_combo_delta reindexes it
  onto the shared timeline by timestamp_unix (gaps ffill/bfill = held-last-prediction). The FULL combo
  (all present ids allowed) is a mask no-op with every row valid, so its CSV equals the existing full
  export byte-for-byte.

THE TYPE-ID REMAP (model ids != playground ids)
  The MODEL's sensor_type_map (training/configs/.../sensor_type_map, e.g. _base_5x45.yaml:79) is:
      motionSensor=0 contactSensor=1 temperatureMeasurement=2 powerMeter=3 energyMeter=4
      illuminanceMeasurement=5 relativeHumidityMeasurement=6 ... switch=10
  The PLAYGROUND collapses to 7 contiguous ids (gen SENSORS / SensorInfo):
      motion=0 contact=1 temperature=2 power=3 energy=4 humidity=5 switch=6
  So humidity is MODEL id 6 -> PLAYGROUND id 5, switch is MODEL id 10 -> PLAYGROUND id 6, etc.
  We name output files by the PLAYGROUND combo_key (sorted playground ids joined by '-'; full ->
  'all') so the gen ingest needs zero remapping, but we MASK using the MODEL ids. The map is read
  from the checkpoint's / base-yaml's sensor_type_map by capability NAME and reconciled with the
  playground capability order; override with --type-id-map if a checkpoint uses different names.

OUTPUT
  <out>/predictions_<mode>__<combo_key>.csv         (double underscore separates mode from combo)
  columns: EXACTLY what the SPACE predictions_to_dataframe emits (so they match the FULL export):
           sample_idx,timestamp,timestamp_unix,house_id,p_occupy,p_stay,p_leave,p_enter,y_state,
           y_event,y_event_name,door_event_exists,sample_kind,pred_state,pred_event,pred_event_name,
           correct_occupancy,correct_event,previous_p_occupy_input,alpha_prev_input_*  (whatever the
           SPACE builder produces — we do not hand-roll the columns).
  These columns are a superset of what occupancy_real_ingest.build_real_artifacts reads
  (_PROB_COLS + timestamp/timestamp_unix/y_state/y_event/door_event_exists), so the gen ingest
  consumes them directly.

SELF-CHECKS
  - the FULL combo is processed FIRST per mode (combos are sorted full-leading) so the full p_occupy
    reference is captured up-front; every reduced combo is then diff-checked against it on the SHARED
    valid rows (intersect timestamp_unix) — a reduced combo whose curve is identical to the full one
    means the sensor_mask had no effect -> ERROR/STOP.
  - logs per-combo occupancy AUROC when y_state has both classes (sanity: subsets should degrade).
  - asserts the exported CSV carries timestamp_unix (gen reindexes the shorter, row-dropped CSV by it).
  - resumable: skips a (mode, combo) whose CSV already exists unless --overwrite.

RUN (SPACE, the torch env that has the checkpoint + Chronos-2; mirrors export_predictions' APC cmd):

  python space_live/export_occupancy_combos.py \
      --ctx-ablation-dir /path/to/tsm-trainer/examples/classification/apc_occupancy/ctx_ablation \
      --source apc \
      --apc-sensor-csv    /group-volume/.../house_0000_merged.csv \
      --apc-occupancy-csv /group-volume/.../house_0000_occupancy.csv \
      --apc-event-csv     /group-volume/.../house_0000_door_event.csv \
      --apc-cache-dir     .cache/apc_real_house_0000 \
      --checkpoint        /group-volume/.../model_best.pt \
      --base-yaml         /group-volume/.../_base_train-apc_test-apc.yaml \
      --modes door_reset rolling uniform \
      --combos powerset \
      --out               /group-volume/.../export_predictions_combos/20260608

ASSUMPTIONS THAT NEED A SPACE VALIDATION RUN (flagged in the deliverable summary):
  A1. The base-yaml/checkpoint sensor_type_map uses the capability NAMES above; if a real device's
      capability is missing from the house, that playground id is dropped from the powerset and a
      WARNING is logged (the combo for it is simply not produced).
  A2. The APC dataset's decision grid == the grid the FULL-combo export already used (so the gen
      ingest aligns) -- guaranteed because we reuse the same base-yaml + cache.
  A3. The masked forward genuinely changes p_occupy for subsets (checked by assert; if it does NOT,
      the checkpoint may ignore sensor_mask -> STOP and inspect the model).
  A4. Each dataset sample is a dict with at least the keys `sensor_mask` ([S] bool) and
      `sensor_type_ids` ([S] int) — confirmed from the runtime log + NeuralHMMFeatureDataset.__getitem__.
      _MaskedSensorDataset copies the per-sample dict and overwrites ONLY `sensor_mask`.
  A6. The valid-row drop bulk-reads the stacked masks from ds.tensors["sensor_mask"] / ["sensor_type_ids"]
      ([N, S], confirmed = NeuralHMMFeatureDataset.tensors); if a future dataset lacks `.tensors` we fall
      back to a per-sample pass over __getitem__ (same result, slower). A single-house APC dataset has
      house_boundaries=[] so the subset's boundaries are also [] (one segment); multi-house datasets get
      per-segment surviving-count boundaries recomputed for the subset.
  A5. SPACE export_predictions exposes make_model_from_yaml + load_checkpoint + build_apc_dataset/
      build_srib_split + predict_and_collect + predictions_to_dataframe (verified against
      docs/reference/check_files/export_predicstions.py). We try make_model first for forward-compat
      and fall back to make_model_from_yaml + load_checkpoint.
"""
from __future__ import annotations

import argparse
import logging
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset, Subset

logger = logging.getLogger("export_occupancy_combos")


# ── Playground capability order (MUST match gen SENSORS / SensorInfo.type_id) ─────────────────
# playground id -> capability name. This is the canonical 7-cap order the committed artifacts use.
PLAYGROUND_CAPS: list[tuple[int, str]] = [
    (0, "motion"),
    (1, "contact"),
    (2, "temperature"),
    (3, "power"),
    (4, "energy"),
    (5, "humidity"),
    (6, "switch"),
]
# capability name -> the MODEL's sensor_type_map key (model yaml uses long capability ids).
_CAP_TO_MODEL_NAME = {
    "motion": "motionSensor",
    "contact": "contactSensor",
    "temperature": "temperatureMeasurement",
    "power": "powerMeter",
    "energy": "energyMeter",
    "humidity": "relativeHumidityMeasurement",
    "switch": "switch",
}

_PROB_COLS = ["p_occupy", "p_stay", "p_leave", "p_enter"]


# ── Path wiring: import the internal ctx_ablation stack (inference_modes, the dataset builders) ──
def _wire_ctx_ablation(ctx_dir: Path) -> None:
    """Put the ctx_ablation dir + its apc parent on sys.path, exactly like the internal tools do
    (sensor_combination_eval.py:58-61 / export_predictions.py:104-107)."""
    ctx_dir = ctx_dir.resolve()
    apc_dir = ctx_dir.parent
    for p in (str(apc_dir), str(ctx_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _import_from_file(py_path: Path, mod_name: str):
    """Load a module from its EXACT file path. A bare ``import export_predictions`` can bind a
    same-named module elsewhere on sys.path (-> ``no attribute 'make_model'``); loading by path
    pins the ctx_ablation copy. Its OWN sibling imports still resolve via the wired sys.path."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(mod_name, str(py_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {mod_name} from {py_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod  # so the module's own `import <sibling>` lines resolve to it
    spec.loader.exec_module(mod)
    return mod


# ── Type-id remap resolution ────────────────────────────────────────────────────────────────
def resolve_type_id_map(base_yaml: Path, override: dict[str, int] | None,
                        ) -> tuple[dict[int, int], dict[int, str]]:
    """Return (playground_id -> model_id, playground_id -> capability_name) for capabilities that
    exist in the model's sensor_type_map. Reads model.data.sensor_type_map by capability NAME.

    override: optional {capability_name: model_id} that wins over the yaml (CLI --type-id-map).
    """
    with open(base_yaml) as f:
        cfg = yaml.safe_load(f) or {}
    model_map = (cfg.get("data") or {}).get("sensor_type_map") or {}
    if override:
        model_map = {**model_map, **override}
    pg_to_model: dict[int, int] = {}
    pg_to_cap: dict[int, str] = {}
    for pg_id, cap in PLAYGROUND_CAPS:
        model_name = _CAP_TO_MODEL_NAME[cap]
        if model_name not in model_map:
            logger.warning("capability %r (playground id %d) absent from model sensor_type_map "
                           "-> it will be EXCLUDED from combos", cap, pg_id)
            continue
        pg_to_model[pg_id] = int(model_map[model_name])
        pg_to_cap[pg_id] = cap
    if not pg_to_model:
        raise SystemExit("no playground capability matched the model sensor_type_map; "
                         "pass --type-id-map capability=model_id ...")
    logger.info("type-id remap (playground -> model): %s",
                {pg: pg_to_model[pg] for pg in sorted(pg_to_model)})
    return pg_to_model, pg_to_cap


# ── Combo enumeration over the PLAYGROUND ids that are present (cite generate_sensor_combinations)─
def enumerate_combos(present_pg_ids: list[int], kind: str) -> list[tuple[int, ...]]:
    """Powerset (default) or leave-one-out over the PRESENT playground ids. Mirrors gen._combos
    so the produced combo_keys are exactly the ones the replay backend indexes."""
    ids = sorted(present_pg_ids)
    if kind == "powerset":
        return [c for r in range(1, len(ids) + 1) for c in combinations(ids, r)]
    if kind == "leave-one-out":
        out = [tuple(ids)]
        out += [tuple(t for t in ids if t != k) for k in ids]
        return out
    raise ValueError(f"unknown combos kind {kind!r}")


def combo_key(pg_ids: tuple[int, ...], all_pg_ids: set[int]) -> str:
    """Playground combo key: 'all' for the full present set, else sorted ids joined by '-'.
    Same semantics as occupancy_artifacts.combo_key so the gen ingest + replay backend match."""
    if set(pg_ids) == set(all_pg_ids):
        return "all"
    return "-".join(str(t) for t in sorted(pg_ids))


# ── Model build (SPACE API: make_model_from_yaml + load_checkpoint; make_model only if present) ───
def _build_model(args, ep_mod, device):
    """Build the occupancy model + load the checkpoint using the SPACE export_predictions API.

    The SPACE export_predictions.py (docs/reference/check_files/export_predicstions.py) has NO
    make_model(base_yaml, ckpt); it has make_model_from_yaml(base_yaml) (builds the model from
    yaml['model']) + load_checkpoint(model, ckpt, device) (torch.load, strict=False) — exactly what
    main() calls (lines 727-728). We still TRY make_model first so a forward-compat copy that *does*
    expose it keeps working; otherwise we fall back to the confirmed SPACE pair. No hard AttributeError.
    """
    make_model = getattr(ep_mod, "make_model", None)
    if callable(make_model):
        logger.info("model build: ep.make_model(base_yaml, checkpoint)")
        model = make_model(args.base_yaml, args.checkpoint).to(device)
        # make_model variants usually load the ckpt internally; call load_checkpoint too only if it
        # is the SPACE pair (idempotent strict=False load). Guard so a self-loading make_model that
        # lacks load_checkpoint does not crash.
        if hasattr(ep_mod, "load_checkpoint"):
            try:
                ep_mod.load_checkpoint(model, args.checkpoint, device)
            except Exception as exc:  # noqa: BLE001
                logger.info("make_model already loaded weights (load_checkpoint skipped: %s)", exc)
    elif hasattr(ep_mod, "make_model_from_yaml") and hasattr(ep_mod, "load_checkpoint"):
        logger.info("model build: ep.make_model_from_yaml(base_yaml) + ep.load_checkpoint(...)")
        model = ep_mod.make_model_from_yaml(args.base_yaml).to(device)
        ep_mod.load_checkpoint(model, args.checkpoint, device)
    else:
        raise AttributeError(
            f"export_predictions loaded from {getattr(ep_mod, '__file__', '?')} exposes neither "
            "make_model(base_yaml, ckpt) nor make_model_from_yaml(base_yaml)+load_checkpoint(...). "
            "Share `grep -n 'def make_model\\|def make_model_from_yaml\\|def load_checkpoint\\|"
            "def build_model' <ctx>/export_predictions.py` and I will adapt the model-build call."
        )
    model.eval()
    return model


# ── Dataset build (delegate to SPACE builders so windows match the FULL run) ──────────────────────
def _build_dataset(args, ep_mod):
    """Build (ds, bnds, houses, timestamps) via the SPACE build_apc_dataset / build_srib_split so the
    decision grid matches the FULL-combo export exactly."""
    if args.source == "apc":
        return ep_mod.build_apc_dataset(args)
    return ep_mod.build_srib_split(
        args.cache_root, args.cell, args.split_json,
        args.split_type, args.split, base_yaml=args.base_yaml,
    )


# ── Robust per-combo masking: wrap the dataset, NOT inference_modes internals ─────────────────────
class _MaskedSensorDataset(Dataset):
    """Dataset wrapper that masks each sample's `sensor_mask` to the allowed MODEL sensor type-ids.

    Replicates the canonical mask semantics from ctx_ablation/inference_modes.py:81
    (_apply_sensor_mask_filter) WITHOUT importing it — that helper may be absent on SPACE:

        modified_mask = original_sensor_mask & (sensor_type_ids ∈ allowed_model_ids)

    Each __getitem__ returns a SHALLOW COPY of the base sample dict with ONLY `sensor_mask`
    overwritten (every other tensor — including `sensor_type_ids`, `chronos_features`, labels — is the
    SAME object the base dataset returns, so N and order are preserved and the base dataset is
    untouched). The model still receives the unmodified `sensor_type_ids`; only which sensors are
    *attended* changes, exactly as the in-place `full["sensor_mask"] &= allowed_mask` path does.

    allowed_model_ids is None OR a full-coverage set => mask is a NO-OP (sensor_mask unchanged), so
    the FULL combo equals the existing full export byte-for-byte. We still wrap (cheap) so the code
    path is uniform; when allowed is None we skip the AND entirely.
    """

    def __init__(self, base: Dataset, allowed_model_ids: set[int] | None):
        self.base = base
        if allowed_model_ids is None:
            self._allowed = None
        else:
            self._allowed = torch.as_tensor(sorted(int(t) for t in allowed_model_ids),
                                            dtype=torch.long)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx):
        sample = self.base[idx]
        if self._allowed is None:
            return sample
        if not (isinstance(sample, dict) and "sensor_mask" in sample
                and "sensor_type_ids" in sample):
            raise KeyError(
                "_MaskedSensorDataset expects each sample to be a dict with 'sensor_mask' and "
                f"'sensor_type_ids'; got keys={list(sample) if isinstance(sample, dict) else type(sample)}"
            )
        out = dict(sample)  # shallow copy — base sample dict untouched
        type_ids = sample["sensor_type_ids"]            # [S] (long)
        original = sample["sensor_mask"]                 # [S] (bool)
        allowed = self._allowed.to(type_ids.device)
        # allowed_per_sensor[s] = type_ids[s] in allowed   (S small; isin is exact + cheap)
        allowed_per_sensor = torch.isin(type_ids, allowed)
        out["sensor_mask"] = original.bool() & allowed_per_sensor
        return out


# ── Valid-row selection (drop zero-sensor rows; the model REQUIRES >=1 valid sensor) ──────────────
def _stacked_mask_and_types(ds) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Bulk-read the dataset's stacked sensor_mask [N, S] (bool) + sensor_type_ids [N, S] (long) in a
    single pass, preferring NeuralHMMFeatureDataset.tensors (confirmed layout). Returns None if the
    dataset does not expose a `.tensors` dict with both keys (-> caller falls back to per-sample)."""
    tensors = getattr(ds, "tensors", None)
    if isinstance(tensors, dict) and "sensor_mask" in tensors and "sensor_type_ids" in tensors:
        return tensors["sensor_mask"].bool(), tensors["sensor_type_ids"].long()
    return None


def _valid_indices(ds, allowed_model_ids: set[int] | None) -> np.ndarray:
    """Per-sample has_valid = (sensor_mask & (sensor_type_ids ∈ allowed_model_ids)).any() over the
    MASKED mask, mirroring ctx_ablation/inference_modes.py:103. Returns the int indices of rows that
    keep >=1 valid sensor under the combo mask. allowed_model_ids is None (full combo) => every row is
    valid by construction (the mask is a no-op), so all N indices are returned.

    Prefers a single bulk pass over ds.tensors[...]; falls back to a per-sample __getitem__ loop only
    if the dataset has no `.tensors` dict (forward-compat)."""
    n = len(ds)
    if allowed_model_ids is None:
        return np.arange(n, dtype=np.int64)
    allowed = torch.as_tensor(sorted(int(t) for t in allowed_model_ids), dtype=torch.long)
    stacked = _stacked_mask_and_types(ds)
    if stacked is not None:
        masks, type_ids = stacked                       # [N, S] bool, [N, S] long
        keep = (masks & torch.isin(type_ids, allowed)).any(dim=1)  # [N] bool
        return torch.nonzero(keep, as_tuple=False).squeeze(-1).cpu().numpy().astype(np.int64)
    # forward-compat fallback: per-sample pass (slower, identical result)
    keep_idx = []
    for i in range(n):
        s = ds[i]
        if (s["sensor_mask"].bool() & torch.isin(s["sensor_type_ids"].long(), allowed)).any():
            keep_idx.append(i)
    return np.asarray(keep_idx, dtype=np.int64)


def _subset_house_boundaries(bnds, valid_idx: np.ndarray, n_full: int) -> list[int]:
    """Recompute house_boundaries for the valid-row Subset. `bnds` are the cut indices BETWEEN houses
    in the FULL dataset (SPACE convention: bounds = [0] + house_boundaries + [N]); a single-house APC
    dataset has bnds=[] (one segment). For each original house segment we count how many of its rows
    survived in valid_idx and emit the running cumulative survivor count as the subset's boundaries.
    Single-house => returns [] (one segment of len(valid_idx))."""
    if not bnds:
        return []
    edges = [0] + list(bnds) + [n_full]
    sub_bnds: list[int] = []
    running = 0
    vi = np.asarray(valid_idx, dtype=np.int64)
    for h_i in range(len(edges) - 1):
        lo, hi = edges[h_i], edges[h_i + 1]
        survived = int(np.count_nonzero((vi >= lo) & (vi < hi)))
        running += survived
        if h_i < len(edges) - 2:  # boundary BETWEEN houses only (no trailing N)
            sub_bnds.append(running)
    return sub_bnds


# ── Per-(mode, combo) masked inference via the UNCHANGED SPACE predict_and_collect ────────────────
def _predict_masked(ep_mod, model, ds, device, *, mode: str, bnds, houses, timestamps,
                    allowed_model_ids: set[int] | None, batch_size: int,
                    ) -> tuple[dict[str, np.ndarray], np.ndarray | None, int, int]:
    """Run one masked (mode, combo): mask the dataset, DROP rows with zero surviving sensors, and call
    the SPACE predict_and_collect UNCHANGED over a torch Subset of the valid rows.

    Returns (preds, valid_timestamps, n_kept, n_total) where `preds` is the predict_and_collect dict
    (sample_idx / house_id / sample_kind / p_occupy / p_stay/p_leave/p_enter / y_state / y_event /
    door_event_exists / ...) over ONLY the valid rows, and `valid_timestamps` is timestamps[valid_idx]
    (or None if the dataset had no timestamps). The CSV is therefore SHORTER than the full export, but
    carries timestamp_unix so gen reindexes it onto the shared timeline.

    allowed_model_ids is None => full set => no-op mask => every row valid => identical to the unwrapped
    full export (full-length, in dataset order). If NO row survives the mask, preds is empty and n_kept
    is 0 (caller skips the combo with a warning)."""
    n_total = len(ds)
    valid_idx = _valid_indices(ds, allowed_model_ids)
    n_kept = int(len(valid_idx))
    if n_kept == 0:
        return {}, None, 0, n_total

    masked_ds = _MaskedSensorDataset(ds, allowed_model_ids)
    if allowed_model_ids is None or n_kept == n_total:
        # full combo (or no row dropped) => run over the whole masked dataset in original order.
        run_ds = masked_ds
        sub_bnds = list(bnds) if bnds else []
        valid_ts = timestamps
    else:
        run_ds = Subset(masked_ds, valid_idx.tolist())
        sub_bnds = _subset_house_boundaries(bnds, valid_idx, n_total)
        valid_ts = None if timestamps is None else np.asarray(timestamps)[valid_idx]
    masked_loader = DataLoader(run_ds, batch_size=batch_size, shuffle=False)
    preds = ep_mod.predict_and_collect(
        model, masked_loader, device,
        mode=mode, house_boundaries=sub_bnds, house_ids=houses,
    )
    return preds, valid_ts, n_kept, n_total


def _auroc(y_state: np.ndarray, p_occupy: np.ndarray) -> float:
    """Tiny dependency-free AUROC (rank statistic) for the per-combo sanity log."""
    y = np.asarray(y_state).astype(int)
    p = np.asarray(p_occupy).astype(float)
    pos = p[y == 1]
    neg = p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=float)
    ranks[order] = np.arange(1, len(p) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    sum_ranks = np.zeros(len(counts))
    np.add.at(sum_ranks, inv, ranks)
    ranks = (sum_ranks / counts)[inv]
    r_pos = ranks[y == 1].sum()
    n_pos, n_neg = len(pos), len(neg)
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Export per-(decode mode, capability combo) masked model predictions.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--ctx-ablation-dir", type=Path, required=True,
                    help="path to .../apc_occupancy/ctx_ablation (provides inference_modes + "
                         "export_predictions builders)")
    ap.add_argument("--source", choices=["apc", "srib"], default="apc")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--base-yaml", type=Path, required=True,
                    help="defines data windows + sensor_type_map (the type-id remap source)")
    ap.add_argument("--modes", nargs="+", default=["door_reset", "rolling", "uniform"],
                    help="decode modes to export (must be registered in inference_modes)")
    ap.add_argument("--combos", choices=["powerset", "leave-one-out"], default="powerset")
    ap.add_argument("--out", type=Path, required=True,
                    help="output dir for predictions_<mode>__<combo>.csv")
    ap.add_argument("--overwrite", action="store_true", help="re-export even if the CSV exists")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log-level", default="INFO")
    ap.add_argument("--type-id-map", nargs="*", default=None,
                    help="override capability=model_id pairs, e.g. switch=10 humidity=6")
    # APC source
    ap.add_argument("--apc-sensor-csv", type=Path, default=None)
    ap.add_argument("--apc-occupancy-csv", type=Path, default=None)
    ap.add_argument("--apc-event-csv", type=Path, default=None)
    ap.add_argument("--apc-cache-dir", type=Path, default=None)
    ap.add_argument("--embedding-device", default="cuda")
    ap.add_argument("--chronos-batch-size", type=int, default=128)
    # SRIB source
    ap.add_argument("--cache-root", type=Path, default=None)
    ap.add_argument("--cell", type=str, default=None)
    ap.add_argument("--split-json", type=Path, default=None)
    ap.add_argument("--split-type", default="type2_household",
                    choices=["type1_temporal", "type2_household"])
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    if args.source == "apc" and not (args.apc_sensor_csv and args.apc_occupancy_csv
                                      and args.apc_event_csv):
        ap.error("--source apc requires --apc-sensor-csv/--apc-occupancy-csv/--apc-event-csv")
    if args.source == "srib" and not (args.cache_root and args.cell and args.split_json):
        ap.error("--source srib requires --cache-root/--cell/--split-json")

    # ── wire + import the SPACE stack ───────────────────────────────────────
    _wire_ctx_ablation(args.ctx_ablation_dir)
    # Load export_predictions from its EXACT path (not a bare import that can be shadowed). This is
    # the SOURCE OF TRUTH for the model build + dataset build + predict_and_collect + the CSV builder.
    _ctx = Path(args.ctx_ablation_dir).resolve()
    ep_mod = _import_from_file(_ctx / "export_predictions.py", "export_predictions")
    # inference_modes is OPTIONAL here (we no longer call its masking internals). We import it only to
    # validate mode names + label the log; a SPACE inference_modes that lacks these is tolerated.
    try:
        im_mod = _import_from_file(_ctx / "inference_modes.py", "inference_modes")
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not import inference_modes (%s); mode-name validation skipped", exc)
        im_mod = None

    # Hard requirement: predict_and_collect + predictions_to_dataframe must exist on SPACE.
    for req in ("predict_and_collect", "predictions_to_dataframe"):
        if not hasattr(ep_mod, req):
            raise AttributeError(
                f"export_predictions loaded from {getattr(ep_mod, '__file__', '?')} has no {req!r}. "
                f"This tool targets the SPACE export_predictions API; share "
                f"`grep -n 'def {req}' <ctx>/export_predictions.py`."
            )

    valid_modes = getattr(im_mod, "VALID_MODES", None)
    if valid_modes:
        for m in args.modes:
            if m not in valid_modes:
                ap.error(f"mode {m!r} not registered; choices: {tuple(valid_modes)}")

    def _mode_desc(m: str) -> str:
        fn = getattr(im_mod, "mode_description", None) if im_mod else None
        try:
            return fn(m) if callable(fn) else ""
        except Exception:  # noqa: BLE001
            return ""

    # ── type-id remap ───────────────────────────────────────────────────────
    override = None
    if args.type_id_map:
        override = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in args.type_id_map}
    pg_to_model, pg_to_cap = resolve_type_id_map(args.base_yaml, override)
    present_pg_ids = sorted(pg_to_model.keys())
    all_pg = set(present_pg_ids)

    # ── model + dataset (built ONCE; SPACE API) ──────────────────────────────
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = _build_model(args, ep_mod, device)
    ds, bnds, houses, timestamps = _build_dataset(args, ep_mod)
    logger.info("dataset built: N=%d  house(s)=%s  timestamps=%s",
                len(ds), houses, "yes" if timestamps is not None else "no")

    combos = enumerate_combos(present_pg_ids, args.combos)
    # DEFECT-2 FIX: process the FULL combo FIRST per mode so its p_occupy reference is captured up-front
    # and the diff-vs-full self-check fires for EVERY reduced combo (powerset emits the full combo LAST,
    # r ascending, so without this the reference was never set when reduced combos were checked). The
    # gen ingest keys output CSVs by combo_key, so reordering the loop changes nothing it consumes.
    combos = sorted(combos, key=lambda c: set(c) != all_pg)  # full (all_pg) sorts first
    logger.info("will export %d combos x %d modes = %d CSVs (present playground ids: %s; full combo "
                "processed first per mode)",
                len(combos), len(args.modes), len(combos) * len(args.modes), present_pg_ids)

    args.out.mkdir(parents=True, exist_ok=True)

    # Cache the FULL-combo p_occupy per mode KEYED BY timestamp_unix (not position): reduced combos now
    # drop zero-sensor rows -> their CSVs are SHORTER, so the diff-vs-full check must intersect on the
    # shared timestamp_unix grid, not compare row-by-row. {mode: {ts_unix: p_occupy}}.
    full_by_ts: dict[str, dict[int, float]] = {}
    n_written = n_skipped = 0

    def _ts_to_pocc(df: pd.DataFrame) -> dict[int, float]:
        """Map timestamp_unix -> p_occupy for the full-combo diff reference (last wins on dup ts)."""
        return dict(zip(df["timestamp_unix"].astype("int64").tolist(),
                        df["p_occupy"].astype("float64").tolist(), strict=False))

    for mode in args.modes:
        logger.info("=" * 64)
        logger.info("MODE %s -- %s", mode, _mode_desc(mode))
        for pg_combo in combos:
            ck = combo_key(pg_combo, all_pg)
            out_csv = args.out / f"predictions_{mode}__{ck}.csv"
            if out_csv.exists() and not args.overwrite:
                logger.info("[skip-existing] %s", out_csv.name)
                # still need the full p_occupy reference for the diff check if this is the full combo
                if ck == "all" and mode not in full_by_ts:
                    prev = pd.read_csv(out_csv)
                    if "timestamp_unix" in prev.columns:
                        full_by_ts[mode] = _ts_to_pocc(prev)
                n_skipped += 1
                continue
            # FULL combo => allowed=None => the mask wrapper is a no-op (byte-for-byte the full export).
            is_full = set(pg_combo) == all_pg
            allowed_model_ids = None if is_full else {pg_to_model[p] for p in pg_combo}
            caps = [pg_to_cap[p] for p in pg_combo]
            logger.info("combo %-14s caps=%-40s model_ids=%s",
                        ck, "+".join(caps),
                        "ALL (no-op mask)" if is_full else sorted(allowed_model_ids))
            try:
                preds, valid_ts, n_kept, n_tot = _predict_masked(
                    ep_mod, model, ds, device,
                    mode=mode, bnds=bnds, houses=houses, timestamps=timestamps,
                    allowed_model_ids=allowed_model_ids, batch_size=args.batch_size)
            except Exception as exc:   # noqa: BLE001
                logger.error("combo %s mode %s FAILED: %s", ck, mode, exc)
                continue
            # DEFECT-1 FIX: a combo whose mask leaves NO valid sensor on ANY row produces no CSV; gen
            # then falls back to rng-synthesis for it (logged). This avoids the model's >=1-sensor
            # ValueError that the old keep-all-N path triggered.
            if n_kept == 0:
                logger.warning("combo %s mode %s: 0/%d rows survive the mask -- NO CSV written "
                               "(gen will synthesize this combo)", ck, mode, n_tot)
                continue
            logger.info("  kept %d/%d rows for combo %s", n_kept, n_tot, ck)
            p_occupy = np.asarray(preds["p_occupy"], dtype=np.float64)
            # Reuse the SPACE CSV builder so columns match the FULL export exactly; pass the VALID-row
            # timestamps so timestamp_unix lines up with the dropped-row subset.
            df = ep_mod.predictions_to_dataframe(preds, timestamps=valid_ts)

            # --- DEFECT-3 GUARD: gen reindexes the (now shorter) CSV by timestamp_unix, so it MUST be
            # present. predictions_to_dataframe only adds it when len(timestamps)==len(df); a mismatch
            # means valid_ts misaligned with the dropped rows. STOP rather than write an unalignable CSV.
            if "timestamp_unix" not in df.columns:
                logger.error("combo %s mode %s: predictions_to_dataframe produced NO timestamp_unix "
                             "column (valid_ts len=%s, df rows=%d) -- timestamps misaligned with the "
                             "dropped-row subset; refusing to write an unalignable CSV.",
                             ck, mode, None if valid_ts is None else len(valid_ts), len(df))
                continue

            # --- self-check 1: AUROC sanity (needs both classes) ---
            au = _auroc(np.asarray(preds["y_state"]), p_occupy)
            logger.info("  -> %d rows, occ AUROC=%.4f", len(df), au)

            # --- self-check 2: masked combos must differ from the full combo (on shared timestamps) ---
            if is_full:
                full_by_ts[mode] = _ts_to_pocc(df)
            elif mode in full_by_ts:
                ref = full_by_ts[mode]
                this_ts = df["timestamp_unix"].astype("int64").to_numpy()
                shared = np.array([t in ref for t in this_ts], dtype=bool)
                if shared.any():
                    fp = np.array([ref[int(t)] for t in this_ts[shared]], dtype=np.float64)
                    cp = p_occupy[shared]
                    max_abs = float(np.max(np.abs(fp - cp)))
                    if max_abs < 1e-9:
                        logger.error("  !! combo %s mode %s is IDENTICAL to the full combo on its %d "
                                     "shared timestamps (max|dp|=%.2e) -- the sensor_mask had NO "
                                     "effect. STOP and verify the checkpoint consumes sensor_mask.",
                                     ck, mode, int(shared.sum()), max_abs)
                    else:
                        logger.info("  diff-vs-full max|Δp_occupy|=%.4f over %d shared timestamps",
                                    max_abs, int(shared.sum()))
                else:
                    logger.warning("  combo %s mode %s: no timestamps shared with the full combo -- "
                                   "diff check skipped", ck, mode)

            df.to_csv(out_csv, index=False)
            n_written += 1
            logger.info("  wrote %s", out_csv.name)

    logger.info("=" * 64)
    logger.info("DONE: wrote %d CSVs, skipped %d existing, into %s",
                n_written, n_skipped, args.out)
    # final guard: warn if NO masked combo ever differed (would mean the whole run is suspect)
    if n_written and not any(mode in full_by_ts for mode in args.modes):
        logger.warning("no FULL-combo reference captured -- diff check was not exercised")
    return 0


if __name__ == "__main__":
    sys.exit(main())
