"""Reference contract for the occupancy LIVE backend adapter (the ``OccupancyLiveAdapter``).

The committed demo runs occupancy MODEL-FREE (replay). The live (GPU) path is config-gated: set
``occupancy.ckpt_path`` + ``occupancy.adapter_module`` and ``LiveBackend`` (occupancy_inference.py)
``importlib``-imports the named module and calls its ``predict()`` / ``sensors()``. THIS repo ships
NO real adapter -- the implementation that loads the checkpoint + the time-series embeddings model
and runs inference lives on the (internal) serving host, on ``PYTHONPATH``. This file documents the
exact interface that adapter must satisfy + a copy-paste skeleton; it imports no model code and
raises ``NotImplementedError`` so the committed default never runs a model.

Enable the live path (mirrors how forecasting flips to a real model via ``--config
chronos2-local.yaml``)::

    occupancy:
      adapter_module: "my_occupancy_adapter"    # a module on PYTHONPATH with predict/sensors
      ckpt_path: "/models/occupancy/checkpoint.pt"
      chronos_model_path: "/models/chronos-2-snapshot" # LOCAL snapshot (HF_HUB_OFFLINE=1)
      device: "cuda"
      cache_dir: "/models/occupancy/embedding_cache"
      data_dir: "/data/occupancy/house_0000/"
      split_result_path: "/data/occupancy/house_0000/split_result.json"

Every path is also overridable by env (``TSFM_OCC_CKPT_PATH`` etc.; env wins over YAML), so a
checkpoint or dataset swaps without editing any file. Validate any checkpoint by its HONEST
``door_reset`` AUROC -- never a ground-truth-leaking reference mode.

The return payloads map 1:1 onto the same ``OccupancyInferenceResponse`` the replay path serves, so
 the existing frontend renders the live result UNCHANGED. See docs/occupancy.md
for the architecture.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class OccupancyLiveAdapter(Protocol):
    """The two module-level callables ``LiveBackend`` invokes on the configured adapter module.

    ``predict`` runs the model for one (decode_mode, sensor combo); ``sensors`` returns the
    per-device input signals (mode/combo-invariant). Both return JSON-serializable dicts so the
    same payload works over a direct import OR an isolated subprocess (``adapter_isolated``)."""

    def predict(
        self,
        *,
        ckpt_path: str,
        data_paths: dict[str, Any],
        decode_mode: str,
        sensor_type_ids: list[int] | None,
        device: str | None,
        chronos_model_path: str | None,
        cache_dir: str | None,
    ) -> dict[str, Any]:
        """Run inference and return the SampleFrame columns + the sensor registry.

        Args:
            ckpt_path: filesystem path to the occupancy checkpoint.
            data_paths: ``{"data_dir": ..., "split": ..., "house_id": ...}`` for a house on disk,
                OR ``{"sensor_frame": <records>}`` for an uploaded frame (the Input-Series path).
            decode_mode: one of ``door_reset`` (the honest gate) / ``rolling`` / ``uniform`` /
                ``teacher`` / ``trivial`` (the last two leak ground truth -- never the default).
            sensor_type_ids: the capability-id combo to serve; ``None`` -> all capabilities.
            device: ``"cuda"`` / ``"cuda:0"`` / ``"cpu"`` / ``None`` (the adapter may choose).
            chronos_model_path: LOCAL time-series embeddings snapshot dir (offline).
            cache_dir: dir holding the pre-extracted embedding cache.

        Returns a dict::

            {
              "house_id": "house_0000",
              "columns": {                      # the SampleFrame as {column: [values]}
                 "p_occupy": [float, ...],         # REQUIRED, finite, in [0, 1]
                 "y_state":  [int,   ...],         # REQUIRED, 0/1
                 "y_event":  [int,   ...],         # REQUIRED, 0=stay/1=leave/2=enter
                 "door_event_exists": [float, ...],# REQUIRED, 1.0 at a door step else 0.0
                 # pred_state is re-derived by validate_sample_frame; these enrich the panel:
                 "p_stay": [...], "p_leave": [...], "p_enter": [...],
                 "timestamp": ["YYYY-MM-DD HH:MM:SS", ...], "timestamp_unix": [int, ...],
                 "sample_kind": ["stay"|"door", ...], "previous_p_occupy_input": [...],
              },
              "sensors": [                      # one entry per capability (SensorInfo fields)
                 {"type_id": 0, "capability": "motion", "display_name": "Motion",
                  "device_count": 2, "devices": ["motion_1", "motion_2"]},
                 ...
              ],
              "available_decode_modes": ["door_reset", "rolling", "uniform"],
              "available_combos": [[0], [0, 1], [0, 1, 2]],   # capability-id combos served
            }

        ``columns`` is exactly what ``pd.DataFrame(columns)`` -> ``validate_sample_frame`` consumes
        (required keys: p_occupy, y_state, y_event, pred_state, door_event_exists).
        """
        ...

    def sensors(
        self,
        *,
        ckpt_path: str | None,
        data_paths: dict[str, Any],
        device: str | None = None,
    ) -> dict[str, Any]:
        """Return the per-house input-sensor signals (mode/combo-invariant) for the sensor panel::

            {
              "house_id": "house_0000",
              "columns": {                      # the sensor frame as {column: [values]}
                 "timestamp_unix": [int, ...],
                 "motion_1": [float, ...], "contact_1": [float, ...], ...   # one column per DEVICE
              },
               "device_capability": {"motion_1": 0, "contact_1": 1, ...},  # label->type_id
              "sensor_stats": {...},            # optional, free-form
            }

        ``columns`` is exactly what ``validate_sensor_frame`` consumes (``timestamp_unix`` + >=1
        finite device column).
        """
        ...


# --------------------------------------------------------------------------------------------------
# COPY-PASTE SKELETON. Copy this file to a module named in occupancy.adapter_module, fill in
# the two functions against your model + data pipeline; put it on PYTHONPATH on the serving host.
# This committed file keeps raising NotImplementedError -- it is the reference, not a live impl.
# --------------------------------------------------------------------------------------------------
_GUIDANCE = (
    "occupancy live adapter is a reference skeleton; copy it to a module named in "
    "occupancy.adapter_module on the serving host and implement predict()/sensors() against your "
    "model + data pipeline. The committed demo uses the replay path (no ckpt_path)."
)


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
    """Reference skeleton -- see OccupancyLiveAdapter.predict. Implement on the serving host:

      1. Load the model + checkpoint at ``ckpt_path`` onto ``device`` (load once; keep warm).
      2. Build the dataset from ``data_paths`` (the per-house merged/occupancy/door inputs +
         the split file) -> the model loader; the embeddings come from ``chronos_model_path``
         (cached under ``cache_dir``).
      3. Run inference for ``decode_mode`` on ``sensor_type_ids`` -> per-step predictions.
      4. Map your per-sample outputs to the ``columns`` dict above (a 1:1 rename for most fields) +
         the ``sensors`` registry, and return the dict.
    """
    raise NotImplementedError(_GUIDANCE)


def sensors(
    *,
    ckpt_path: str | None,
    data_paths: dict[str, Any],
    device: str | None = None,
) -> dict[str, Any]:
    """Reference skeleton -- see OccupancyLiveAdapter.sensors. Return the regularized per-device
    sensor frame (one column per device on the decision grid) + the device->capability map."""
    raise NotImplementedError(_GUIDANCE)
