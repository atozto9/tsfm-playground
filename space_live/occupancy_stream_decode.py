"""P15-M2 — TRUE per-step STREAMING decode for the occupancy live path (space_live, owner-authorized).

The committed playground stays torch-free; this file names model internals and runs ONLY on the GPU
host (SPACE), so it lives in space_live (never imported by the torch-free server/tests).

WHAT THIS IS
------------
``stream_predict_and_collect`` is the streaming sibling of
``ctx_ablation.inference_modes.predict_and_collect``: a GENERATOR that yields ONE per-step row dict as
each decision step is decoded, instead of collecting every step and returning the whole dict at the end.
For the sequential modes (``rolling`` / ``door_reset``) it reproduces the EXACT scalar recurrence of
``inference_modes.evaluate_rolling`` / ``evaluate_door_reset`` (rolling ``alpha``, ``last_change``,
``last_activity``, ``prev_argmax``; door_reset additionally snaps ``alpha -> initial_alpha`` at a door
event) — one ``model(**sample)`` forward per step, in dataset order. The model code is UNTOUCHED; only
the COLLECTION is re-expressed as ``yield``. For a single house (the demo) this is the same recurrence
``predict_and_collect`` runs, so the streamed rows, concatenated, equal its batch output.

Each yielded row mirrors ``predict_and_collect``'s column layout:
    sample_idx, house_id, sample_kind, p_occupy, p_stay, p_leave, p_enter,
    y_state, y_event, door_event_exists, previous_p_occupy_input,
    alpha_prev_input_unocc, alpha_prev_input_occ

``should_cancel: Callable[[], bool]`` is polled every step; returning True stops the decode early and
releases the GPU (this is how the endpoint cancels a stream when the user switches combo/mode).

``stream_masked_predict_and_collect`` is the per-combo masked streaming wrapper (the streaming sibling
of ``occupancy_live_bindings.masked_predict_and_collect``): it masks + drops zero-sensor rows EXACTLY
like the batch wrapper, streams the decode over the surviving rows, and scatters carry-forward fills for
the dropped rows ON THE FLY so the stream is full-length N and in dataset order.

!!! SPACE-VALIDATION REQUIRED !!!
This module CANNOT be exercised off the GPU host. It was authored against the local tsm-trainer copy of
``inference_modes``; the SPACE copy MAY differ (e.g. ``model(**sample)`` output keys, the
``event_probs`` ordering, or whether ``rolling``/``door_reset`` route through ``_evaluate_parallel``).
Run ``python space_live/occupancy_stream_decode.py --selfcheck ...`` (see ``__main__``) on SPACE and
confirm: (1) streamed-then-concatenated == ``predict_and_collect`` batch for each mode + a masked combo;
(2) ``should_cancel`` stops the decode early. Adjust the column/key mapping here if the assert fails.
"""
from __future__ import annotations

from typing import Any, Callable, Iterator

import numpy as np

# Reuse the (already SPACE-proven) masking machinery from the batch wrapper so LIVE stream + LIVE batch
# + the per-combo REPLAY export all mask IDENTICALLY.
from occupancy_live_bindings import (  # noqa: E402  (space_live local module)
    _CARRY_PROB_DEFAULTS,
    _dataset_gt_full,
    _make_masked_dataset_cls,
    _model_type_id_map,
    _rebuild_loader_with_masked_dataset,
    _subset_house_boundaries,
    _valid_indices,
)

_SEQUENTIAL_MODES = {"rolling", "door_reset"}


def _house_id_at(step: int, house_boundaries, house_ids) -> str:
    """The house_id for a full-N step index (same derivation as predict_and_collect)."""
    if not house_ids:
        return "all"
    if not house_boundaries:
        return str(house_ids[0])
    edges = [0, *list(house_boundaries)]
    h_i = sum(1 for e in edges[1:] if step >= e)
    return str(house_ids[min(h_i, len(house_ids) - 1)])


def _row(idx: int, *, p_occupy: float, event_probs, y_state: int, y_event: int,
         door: float, prev_p_occupy_in: float, alpha_unocc: float, alpha_occ: float,
         house_id: str) -> dict[str, Any]:
    """One predict_and_collect-shaped row (a stay/door sample)."""
    ev = [float(x) for x in (event_probs if event_probs is not None else (1.0, 0.0, 0.0))]
    ev = (ev + [0.0, 0.0, 0.0])[:3]
    return {
        "sample_idx": int(idx),
        "house_id": house_id,
        "sample_kind": "door" if float(door) > 0.5 else "stay",
        "p_occupy": float(p_occupy),
        "p_stay": ev[0],
        "p_leave": ev[1],
        "p_enter": ev[2],
        "y_state": int(y_state),
        "y_event": int(y_event),
        "door_event_exists": float(door),
        "previous_p_occupy_input": float(prev_p_occupy_in),
        "alpha_prev_input_unocc": float(alpha_unocc),
        "alpha_prev_input_occ": float(alpha_occ),
    }


def stream_predict_and_collect(
    model,
    loader,
    device,
    *,
    mode: str = "door_reset",
    should_cancel: Callable[[], bool] | None = None,
    house_boundaries: list[int] | None = None,
    house_ids: list[str] | None = None,
    initial_alpha: tuple[float, float] = (0.5, 0.5),
    state_change_threshold: float = 0.5,
) -> Iterator[dict[str, Any]]:
    """Yield one predict_and_collect-shaped row per decision step (sequential modes stream the real
    recurrence; parallel modes fall back to a batch compute then yield rows). should_cancel() stops early.
    """
    import torch  # lazy; SPACE only

    cancel = should_cancel or (lambda: False)
    dev = device if isinstance(device, torch.device) else torch.device(str(device))

    if mode not in _SEQUENTIAL_MODES:
        # teacher / uniform / trivial are parallel + GT-derived; not the real-time demo modes. Compute the
        # batch via the unchanged predict_and_collect, then yield its rows so the wire protocol is uniform.
        from ctx_ablation import inference_modes as im  # internal; on sys.path via model_src

        pac = getattr(im, "predict_and_collect")
        out = pac(model, loader, dev, mode=mode,
                  house_boundaries=house_boundaries, house_ids=house_ids)
        n = int(len(out["p_occupy"]))
        keys = list(out.keys())
        for i in range(n):
            if cancel():
                return
            yield {k: (out[k][i].item() if hasattr(out[k][i], "item") else out[k][i]) for k in keys}
        return

    # --- sequential decode (rolling / door_reset): the exact scalar recurrence, streamed ----------------
    model.eval()
    house_set = set(house_boundaries or [])
    door_reset = mode == "door_reset"
    alpha = torch.tensor([list(initial_alpha)], dtype=torch.float32, device=dev)
    last_change = 0
    last_activity = 0
    prev_argmax = int(alpha[0, 1].item() > state_change_threshold)
    step = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in batch.items()}
            bsz = int(batch["chronos_features"].shape[0])
            for i in range(bsz):
                if cancel():
                    return
                is_boundary = step in house_set
                is_door = float(batch["door_event_exists"][i].item()) > 0.5
                if is_boundary or (door_reset and is_door):
                    alpha = torch.tensor([list(initial_alpha)], dtype=torch.float32, device=dev)
                    last_change = step
                    last_activity = step
                    prev_argmax = int(alpha[0, 1].item() > state_change_threshold)

                p_occ_in = float(alpha[0, 1].item())
                a_unocc_in = float(alpha[0, 0].item())
                occ_dur = max(0.0, float(step - last_change)) if p_occ_in > 0.5 else 0.0
                unocc_dur = max(0.0, float(step - last_change)) if p_occ_in <= 0.5 else 0.0
                since_act = max(0.0, float(step - last_activity))
                sample = {
                    "chronos_features": batch["chronos_features"][i:i + 1],
                    "pre_chronos_features": batch["pre_chronos_features"][i:i + 1],
                    "post_chronos_features": batch["post_chronos_features"][i:i + 1],
                    "sensor_type_ids": batch["sensor_type_ids"][i:i + 1],
                    "sensor_mask": batch["sensor_mask"][i:i + 1],
                    "alpha_prev": alpha,
                    "previous_p_occupy": torch.tensor([p_occ_in], device=dev),
                    "occupy_duration": torch.tensor([occ_dur], device=dev),
                    "unoccupy_duration": torch.tensor([unocc_dur], device=dev),
                    "time_since_last_activity": torch.tensor([since_act], device=dev),
                    "door_event_exists": batch["door_event_exists"][i:i + 1],
                    "y_state": batch["y_state"][i:i + 1],
                    "y_event": batch["y_event"][i:i + 1],
                }
                out = model(**sample)
                new_alpha = out["alpha_next"].detach()
                new_argmax = int(new_alpha[0, 1].item() > state_change_threshold)
                if new_argmax != prev_argmax:
                    last_change = step
                    prev_argmax = new_argmax
                if is_door:
                    last_activity = step

                ev = out["event_probs"][0].detach().cpu().numpy()
                yield _row(
                    step,
                    p_occupy=float(out["p_occupy"][0].item()),
                    event_probs=ev,
                    y_state=int(batch["y_state"][i].item()),
                    y_event=int(batch["y_event"][i].item()),
                    door=float(batch["door_event_exists"][i].item()),
                    prev_p_occupy_in=p_occ_in,
                    alpha_unocc=a_unocc_in,
                    alpha_occ=p_occ_in,
                    house_id=_house_id_at(step, house_boundaries, house_ids),
                )
                alpha = new_alpha
                step += 1


def stream_masked_predict_and_collect(
    model,
    loader,
    device,
    *,
    mode: str = "door_reset",
    allowed_sensor_type_ids=None,
    type_id_map: dict[int, int] | None = None,
    house_ids=None,
    house_boundaries=None,
    should_cancel: Callable[[], bool] | None = None,
    **kwargs,
) -> Iterator[dict[str, Any]]:
    """Streaming sibling of masked_predict_and_collect: mask + DROP zero-sensor rows, stream the decode
    over the survivors, and emit FULL-N rows (dropped rows carry forward the last belief) in dataset
    order — so concatenating the stream equals masked_predict_and_collect's batch output.
    """
    import torch  # lazy; SPACE only
    from torch.utils.data import DataLoader, Subset  # lazy

    cancel = should_cancel or (lambda: False)
    dev = device if isinstance(device, torch.device) else torch.device(str(device))

    # No combo restriction -> stream the full set straight through (matches the unmasked batch path).
    if allowed_sensor_type_ids is None:
        yield from stream_predict_and_collect(
            model, loader, dev, mode=mode, should_cancel=cancel,
            house_boundaries=house_boundaries, house_ids=house_ids)
        return

    pg_ids = [int(t) for t in allowed_sensor_type_ids]
    id_map = dict(type_id_map) if type_id_map else _model_type_id_map(loader)
    allowed_model_ids = {int(id_map[pg]) for pg in pg_ids}

    base_ds = loader.dataset
    n_full = len(base_ds)
    masked_ds = _make_masked_dataset_cls()(base_ds, allowed_model_ids)
    valid_idx = _valid_indices(base_ds, allowed_model_ids)
    valid_set = set(int(x) for x in valid_idx.tolist())
    gt_full = _dataset_gt_full(base_ds, n_full)  # exact y_state / y_event / door_event_exists per full row

    # Decode only the surviving rows (a Subset preserves dataset order); scatter carry-forward inline.
    if len(valid_idx) > 0:
        run_ds = masked_ds if len(valid_idx) == n_full else Subset(masked_ds, valid_idx.tolist())
        sub_bnds = (list(house_boundaries) if house_boundaries else []) \
            if len(valid_idx) == n_full else _subset_house_boundaries(house_boundaries, valid_idx, n_full)
        masked_loader = _rebuild_loader_with_masked_dataset(DataLoader, loader, masked_ds=run_ds)
        valid_stream = stream_predict_and_collect(
            model, masked_loader, dev, mode=mode, should_cancel=cancel,
            house_boundaries=sub_bnds, house_ids=house_ids)
    else:
        valid_stream = iter(())

    # Use the SAME first-row fallbacks the batch scatter uses, so streamed dropped-rows == batch exactly.
    carry = dict(_CARRY_PROB_DEFAULTS)
    for idx in range(n_full):
        if cancel():
            return
        door = float(gt_full["door_event_exists"][idx])
        y_state = int(gt_full["y_state"][idx])
        y_event = int(gt_full["y_event"][idx])
        house_id = _house_id_at(idx, house_boundaries, house_ids)
        if idx in valid_set:
            pred = next(valid_stream)
            for k in carry:
                if k in pred:
                    carry[k] = pred[k]
            # Re-stamp idx / GT / house from the FULL dataset (the subset stream re-indexed 0..K-1).
            pred.update({"sample_idx": idx, "y_state": y_state, "y_event": y_event,
                         "door_event_exists": door, "sample_kind": "door" if door > 0.5 else "stay",
                         "house_id": house_id})
            yield pred
        else:
            yield {"sample_idx": idx, "house_id": house_id,
                   "sample_kind": "door" if door > 0.5 else "stay",
                   "p_occupy": carry["p_occupy"], "p_stay": carry["p_stay"],
                   "p_leave": carry["p_leave"], "p_enter": carry["p_enter"],
                   "y_state": y_state, "y_event": y_event, "door_event_exists": door,
                   "previous_p_occupy_input": carry["previous_p_occupy_input"],
                   "alpha_prev_input_unocc": carry["alpha_prev_input_unocc"],
                   "alpha_prev_input_occ": carry["alpha_prev_input_occ"]}


def _selfcheck(model, loader, device, *, mode: str, allowed=None, **kw) -> None:
    """SPACE-only: assert the stream, concatenated, equals the batch wrapper; cancel stops early."""
    from occupancy_live_bindings import masked_predict_and_collect

    batch = masked_predict_and_collect(model, loader, device, mode=mode,
                                       allowed_sensor_type_ids=allowed, **kw)
    rows = list(stream_masked_predict_and_collect(model, loader, device, mode=mode,
                                                  allowed_sensor_type_ids=allowed, **kw))
    n = int(len(batch["p_occupy"]))
    assert len(rows) == n, f"stream len {len(rows)} != batch {n}"
    sp = np.asarray([r["p_occupy"] for r in rows], dtype=np.float64)
    bp = np.asarray(batch["p_occupy"], dtype=np.float64)
    max_dp = float(np.max(np.abs(sp - bp))) if n else 0.0
    assert max_dp < 1e-4, f"mode={mode} allowed={allowed}: stream vs batch max|Δp_occupy|={max_dp:.2e}"

    seen = 0

    def _stop():
        nonlocal seen
        seen += 1
        return seen >= 5

    early = list(stream_masked_predict_and_collect(model, loader, device, mode=mode,
                                                   allowed_sensor_type_ids=allowed,
                                                   should_cancel=_stop, **kw))
    assert len(early) < n, f"cancel did not stop early ({len(early)} == {n})"
    print(f"  OK mode={mode} allowed={allowed}: {n} steps, max|Δp|={max_dp:.2e}, cancel@{len(early)}")


if __name__ == "__main__":  # pragma: no cover  (SPACE-only selfcheck harness)
    print("This is the SPACE-only streaming-decode selfcheck. Wire it to your live model+loader, e.g.:\n"
          "    from occupancy_stream_decode import _selfcheck\n"
          "    for m in ('door_reset','rolling'):\n"
          "        _selfcheck(model, loader, device, mode=m)\n"
          "        _selfcheck(model, loader, device, mode=m, allowed=[0,1,2])  # a masked combo\n"
          "Assert: streamed==batch per mode + masked combo; cancel stops early.")
