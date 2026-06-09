# Occupancy usecase (`occupancy_classification`) — implementation guide

> For the architecture map + recommendations for future work (LLM/description location, data ingestion,
> sensor system, deferred polish) — for maintainers + AI agents — see **`docs/occupancy_handoff.md`**.

A symbol-anchored map of the home-occupancy usecase (재실/비재실 + enter/leave/stay) for anyone
extending it. The committed demo is **model-free at serve time**: it replays precomputed example artifacts (pure
pandas, no torch, no model files, no network). The `p_occupy` curve is the real occupancy checkpoint's
prediction, produced OFFLINE and committed only as anonymized parquet. A config-gated **live** path (torch + a checkpoint) is
wired but kept as a separate internal integration — it is NOT in this repository.

## TL;DR
- One request → a `SampleFrame` (one row per decision step) → an `OccupancyInferenceResponse` →
  the SPA renders an occupancy timeline + an event sub-panel.
- The committed example ships the FULL sensor powerset (2⁷−1 = 127 combos) × 3 decode modes, spanning the
  real test window (2026-04-20 … 04-26, 1849 steps @ 300s), stored compactly via schema v2 (a shared
  timeline + uint8 deltas). `p_occupy` is the REAL occupancy checkpoint's offline prediction
  (`meta.predictions_source="occupancy_checkpoint"`); honest `door_reset` occupancy AUROC ≈ 0.97. The
  checkpoint, its embeddings model and the export are produced LOCALLY and never committed (only the
  anonymized parquet is).
- Decode modes are split into HONEST (`door_reset`, `rolling`, `uniform`) and GT-leak REFERENCE
  (`teacher`, `trivial`). Only honest modes are shipped; reference modes are labelled and never default.
- The chart sits on a LOCKED epoch-ms date axis with DATE-unit ticks (daily, 04-20 … 04-26); the curves use the SAME UTC-ms basis as the cursor so the
  streaming reveal tracks the cursor flush (no timezone gap). Input sensors are PER-DEVICE rows; a Home-AI
  status card summarizes the current state in plain Korean; clicking a step opens a GT-vs-prediction detail
  card; the forecasting UI is hidden for occupancy.

## File map
| File | Role |
|---|---|
| `src/tsfm_playground/occupancy_artifacts.py` | torch-free data layer: the `SampleFrame` schema + validation, schema-v2 helpers (timeline / quantized deltas / `reconstruct_sample_frame` / sensors), `meta.json` writer, `SensorInfo`, combo keys, JSON-safe serialization. |
| `src/tsfm_playground/occupancy_inference.py` | the inference seam: `ReplayBackend` (pure pandas) + `LiveBackend` (calls a config-named adapter; no torch in the committed path) + `_load_adapter`/`_run_adapter_subprocess` + `run_occupancy_inference` + `run_occupancy_sensors` + rank-based `_auroc`. |
| `src/tsfm_playground/occupancy_adapter_example.py` | the committed, anonymized `OccupancyLiveAdapter` Protocol + a copy-paste skeleton for the live (GPU) adapter. |
| `src/tsfm_playground/occupancy_live_adapter.py` | the committed, anonymized CONFIG-DRIVEN live adapter: runs a checkpoint by resolving every model/data symbol from a gitignored `occupancy.live_binding` (no internal names; torch lazy). |
| `src/tsfm_playground/occupancy_usecase.py` | orchestration: `run_occupancy_usecase` → `UsecaseResponse`; `run_occupancy_from_usecase_request` shim (legacy heuristic fallback). |
| `src/tsfm_playground/occupancy_prompt.py` | `build_occupancy_llm_prompt` — deterministic facts the LLM may only re-word (never compute); GT-not-evidence guardrails. |
| `src/tsfm_playground/schemas.py` | Pydantic v2 DTOs: `OccupancyInferenceRequest/Response`, `OccupancyUsecaseRequest`, `OccupancySensorsResponse`. |
| `src/tsfm_playground/app.py` | FastAPI routes: `POST .../infer[/stream]`, `GET .../sensors`. |
| `src/tsfm_playground/config.py` | `OccupancySettings` (artifacts_dir + live-path knobs: `ckpt_path`/`adapter_module`/`data_dir`/`split_result_path`/`house_id`/`device`/`cache_dir`/`adapter_isolated`/`live_timeout_s`; `TSFM_OCC_*` env overrides win over YAML). |
| `scripts/gen_example_occupancy_artifacts.py` | regenerates the example artifacts (schema v2): synthetic by default, or `--from-real --real-module <local>` (anonymizing) from the real CSVs. |
| `src/tsfm_playground/occupancy_demo_artifacts/house_0000/` | committed example artifacts (anonymized; the real occupancy checkpoint's offline `p_occupy`, per-device sensors, 1849 steps). |
| `src/tsfm_playground/static/occupancy_utils.js` | pure Plotly builders: occupancy traces/layout (locked ms date axis), striding, per-sensor rows, combo + device fold-down (`activeCapabilityIds`), `regionStats`. |
| `src/tsfm_playground/static/occupancy_playback_utils.js` | pure playback math (timeline / frame / cursor / window). |
| `src/tsfm_playground/static/app.js` | DOM controller: the dedicated chart region, playback, sensor sub-panel, sensor/combo toggles. |

## End-to-end flow
1. SPA `POST /api/usecases/occupancy_classification/infer/stream` with `{decode_mode, sensor_type_ids, house_id, model_options}`.
2. `app.py` → `run_occupancy_usecase` (`occupancy_usecase.py`) → `run_occupancy_inference` (`occupancy_inference.py`).
3. A backend is selected: `ReplayBackend` by default; `LiveBackend` only if a checkpoint path is configured.
4. `backend.get_predictions(...)` returns a `SampleFrame`; metrics (accuracy, AUROC, door count) + door events are derived.
5. `OccupancyInferenceResponse.steps_columns` is the JSON-safe `{column: [values]}` of the SampleFrame.
6. `occupancy_usecase.py` wraps it into a `UsecaseResponse` (label/confidence/metrics/events + `raw.occupancy`) and authors a complete deterministic `text_description`; the LLM (if enabled) only re-words it.
7. The SPA renders the timeline (`occupancy_utils.js` + `app.js renderOccupancyChart`); playback/sensor panels are opt-in.

## The SampleFrame schema (the contract)
One row per decision step, time-ordered. REQUIRED: `p_occupy` (0..1 headline curve), `y_state` (GT 0/1),
`y_event` (GT 0=stay/1=leave/2=enter), `pred_state` (=`p_occupy>=0.5`), `door_event_exists`. OPTIONAL enrich
the detail panel: `timestamp[_unix]`, `house_id`, `p_stay/p_leave/p_enter`, `pred_event[_name]`,
`correct_occupancy/correct_event`, `sample_kind`. `validate_sample_frame` enforces the contract;
`frame_to_columns` converts non-finite floats → `None` (NaN/inf is invalid JSON).

## Schema v2 (how the full powerset stays committable)
The full powerset × a realistic length as full float frames is too large to commit. The lever is
**uint8 quantization** of the probability columns, plus de-duplicating the mode/combo-invariant columns:
- `timeline.parquet` — shared once per house (timestamps, `y_*`, doors, `sample_kind`).
- `deltas_<mode>_<combo>.parquet` — per-(mode,combo) probability columns, uint8 (≈ 1/255 resolution).
- `sensors.parquet` — shared per-house input-sensor signals, ONE COLUMN PER DEVICE (e.g. `motion_1`,
  `motion_2`); state caps use per-cell active-fraction (no forward-fill) so idle reads inactive.
- `reconstruct_sample_frame(timeline, delta)` recombines them and DERIVES `pred_*`/`correct_*`, then runs
  `validate_sample_frame` — so everything downstream is identical to a full frame.
- `meta.json` carries `schema_version=2`, `quantization`, `steps`, `window`, `has_sensors`, per-DEVICE
  `sensor_stats`, a `sensor_device_map` (device label → capability `type_id`), `predictions_source`, and the
  anonymized per-device labels (`SensorInfo.devices`, e.g. `motion_1`).
- `ReplayBackend` version-dispatches: v2 reads timeline+deltas+reconstruct; **v1 (one full
  `predictions_*.parquet` per combo) still loads** via a fallback.
- Quantization is lossy-by-design for the SYNTHETIC example only; the live path keeps full-precision frames.

## Replay vs live seam (`occupancy_inference.py`)
`ReplayBackend` is pure pandas (the committed path). `LiveBackend` runs the **real model at serve time**,
but it owns NO torch and NO model code itself — it `importlib`-imports a **config-named adapter module**
(`occupancy.adapter_module`) and calls its `predict()`/`sensors()`, then maps the payload onto the SAME
`OccupancyInferenceResponse` the replay path serves (so the frontend renders a live result unchanged). torch
+ every model symbol live INSIDE the adapter, which is provided on the serving host (never committed) — see
the "Live GPU inference (the adapter contract)" section below + `occupancy_adapter_example.py`.
`run_occupancy_inference`/`run_occupancy_sensors` pick `LiveBackend` iff `ckpt_path` is set, else
`ReplayBackend(artifacts_dir or DEFAULT_ARTIFACTS_DIR)`. Keeping the committed path torch-free is a hard
rule — the tests run on base dependencies (a missing/unset adapter raises → HTTP 422, never imports torch).

## Streaming inference (P15 — true per-step)
`POST /api/usecases/occupancy_classification/infer/stream` is a TRUE per-step stream, not a batch-then-
animate. The NDJSON wire protocol is identical for both modes so ONE frontend path renders them the same:

```
stage("Loading…") → stage("Preparing…"/"Running…") → ready{n_total,x0,x1,has_ts,decode_mode}
  → step{i0,n,columns}(*chunks) → summary{label,confidence,metrics,events} → llm_*(opt) → done{response}
```

- **LIVE** (`ckpt_path` set): `run_occupancy_usecase_stream → LiveBackend.stream_predictions →
  adapter.stream → predict_stream` drives the bound, opaque **`stream_fn`** (a generator over the
  sequential decode — `rolling`/`door_reset` are an online recurrence, so each decision step exists in the
  loop). `predict_stream` accumulates rows and yields a `("chunk", {i0, columns})` every `stream_chunk_rows`
  (128) then a terminal `("final", full_columns)`. The committed code stays torch-free — `stream_fn` is
  named only by config (like `infer_fn`); torch lives in the adapter / the space_live producer.
- **REPLAY** (default): `run_occupancy_usecase_stream` computes the frame (pure pandas), then chunks it
  through the **same** `ready`/`step`/`summary` events — byte-identical wire shape to live.
- **Cache + concurrency**: `get_live_backend()` returns a process-shared `LiveBackend`, so re-selecting a
  `(decode_mode, combo)` is an instant CACHE HIT (re-streamed from `_pred_cache`, `cached:true`), written
  ONLY on a natural `("final")` (a cancelled/partial stream never caches). LIVE decodes are serialized by an
  **asyncio** lock at the endpoint (`_LIVE_DECODE_LOCK`) — async, so waiters don't block AnyIO worker
  threads (no deadlock) and a concurrent same-key request becomes single-flight (a cache hit). REPLAY is
  unserialized.
- **Cancellation**: the frontend `AbortController` aborts the in-flight stream when you switch combo / mode
  / re-run; the server's `cancel_aware_events` polls `request.is_disconnected()` on a concurrent asyncio
  watcher and flips `should_cancel`, so the LIVE decode stops mid-step (frees the GPU), not run on.
- **Frontend** (`handleUsecaseStreamEvent` `ready`/`step`/`summary` arms + `renderOccupancyStreaming`):
  accumulates step chunks into a growing `steps_columns` and re-renders the chart on a coalesced rAF (one
  render/frame). Chunks are CHUNK-paced (live decode ≫ a frame; replay ≈ 15 chunks), so the full re-render
  is adequate; `Plotly.extendTraces` is a noted future micro-optimization, not needed for the committed
  demo. `done` clears the streaming accumulator and renders the authoritative full payload (the reveal
  playback below is then available for re-watching).

## Decode modes
- HONEST: `door_reset` (default; resets the occupancy prior at door/contact events — a fair online proxy),
  `rolling` (laggy online filter, never reset), `uniform` (sensor-only, no prior).
- REFERENCE (GT-leak; labelled, never shipped/default): `teacher`, `trivial`. The availability check in
  `run_occupancy_inference` rejects a non-shipped mode with `ValueError` → HTTP 422. A checkpoint should be
  judged by its HONEST `door_reset` AUROC, not by a GT-leaking reference mode.

## Artifact / combo model
Sensor masking granularity is the CAPABILITY (a `type_id`), not the physical device — devices of one
capability share a type id. `combo_key` maps a capability subset to a filename-safe key (`all` or
`0-1-2…`). The committed example ships every subset (127) so any combination runs. The UI exposes
per-DEVICE checkboxes that fold down to the capability mask (`activeCapabilityIds`), so toggling individual
channels maps to a precomputed capability combo; `isComboAvailable` still gates a partial artifact set.

## Sensor combinations (capability-level)
Toggling sensors changes the SET OF CAPABILITIES the model is allowed to see. The combinatorics and how
each serving mode produces a combo's curve:

- **Combos are over the 7 capability TYPES, not the individual devices.** The capabilities are
  `motion(0) contact(1) temperature(2) power(3) energy(4) humidity(5) switch(6)`. There are
  `2⁷ − 1 = 127` non-empty subsets; the UI ships the full powerset. The model masks at the capability
  level — turning off one of several `motion_*` devices does NOT change the mask while another motion
  device is still on.
- **Per-device → capability fold-down.** Each capability lists per-device checkboxes (`motion_1`,
  `motion_2`, …). `activeCapabilityIds` (`occupancy_utils.js`) folds them: a capability stays in the
  combo while ≥1 of its devices is on, and drops only when ALL of them are off. The resulting capability
  set is the `sensor_type_ids` sent to the backend (or `null` when it equals the full set).
- **LIVE = real, on-demand masked inference (any combo).** In the config-gated live path the bound
  `infer_fn` masks the model's sensor inputs to the selected capability set and runs a real forward, so
  EVERY one of the 127 combos is a genuine model output — exactly the same masked computation the
  per-combo replay artifacts are built from. Each distinct combo is a fresh masked forward over the test
  window (roughly the cost of one decode-mode run; slow — tens of seconds on a GPU), so the live backend
  CACHES the result per `(decode_mode, combo)` — re-selecting a combo is instant, a new combo pays the
  inference cost once. Masking semantics: a decision step is dropped only if NONE of its sensors survive
  the mask; for the single-house full-month stream every step keeps ≥1 sensor under any non-empty subset,
  so the curve stays full-length.
- **REPLAY = precomputed per combo — real IFF built that way.** The replay backend looks up a stored
  curve by `(decode_mode, combo)`. Whether each of the 127 is a real model output depends on HOW the
  artifacts were built:
  - **Real per combo** — built with the per-combo export (run the masked inference once per combo and
    feed all 127 export curves to the generator). Then every combo replays a genuine masked prediction,
    matching live. This is the honest, recommended build for shipping combo comparisons.
  - **Full-combo real + illustrative subsets** (the default lightweight build) — the export covers only
    the FULL combo; the generator writes the real full-combo curve and synthesizes each of the 126
    subsets as the full curve plus a small deterministic variation (it does NOT re-run the model per
    subset). Be explicit when presenting these: the full combo is a real prediction, the subset curves
    are an illustrative variation, not per-combo model outputs. Use this only for UI/perf demos; switch
    to the real-per-combo build before drawing conclusions from subset differences.
- **Capability id spaces differ (live).** The playground numbers capabilities `0..6`; the model uses its
  own training id space (e.g. humidity and switch are NOT 5/6 there). The live masking wrapper TRANSLATES
  the playground ids into the model's ids before masking — masking the playground id directly would mask
  the wrong capability. The replay path has no such issue (it keys on the playground combo).

## Frontend
- `app.js renderOccupancyChart` renders the timeline into the dedicated full-width `#occupancy-region`;
  `occupancy_utils.js buildOccupancyTraces/Layout` build it. The x-axis is an explicit DATE axis LOCKED to
  the test window in epoch MS (`lockedDateRange`) — every overlay (cursor, sensor rows) uses the same ms
  basis so nothing drifts. Continuous curves are decimated (`strideStep`/`decimate`, cap 6000 pts); the GT
  band, door verticals and GT marks stay full-resolution.
- Streaming-reveal playback (`occupancy_playback_utils.js` + the controller in `app.js`): a cursor sweeps
  from the window start; the prediction traces (`p_occupy` + the event-prob stay/enter/leave lines) are
  progressively REVEALED up to the cursor via `Plotly.restyle` while the GT band stays full. ONE shared
  clock drives the chart + the sensor rows (registered with the same reveal engine). Controls: play/pause,
  speed (1×–32×), scrub, follow-window; default paused.
- Sensor sub-panel (default hidden): a toggle fetches `GET .../sensors` ONCE (now returning `devices` +
  `device_capability`), caches it, and plots ONE time-aligned ROW PER *SELECTED* DEVICE (colored by
  capability) on the same locked date axis; unchecking a device drops its row (a view filter on the same
  `deviceState` that drives the model combo), so an arbitrary sensor subset is visible; the rows stream
  with the playback clock.
- Device-level selection: each capability lists per-device checkboxes (anonymized labels `motion_1`,
  `motion_2`, …); the MODEL masks per capability, so `activeCapabilityIds` folds device toggles down (a
  capability leaves the combo only when ALL its devices are off).
- Forecasting UI is occupancy-scoped: `updateOccupancyUiScope()` hides the Input/Forecast/Result panes for
  occupancy only (toggle `.hidden`, never reset) so power/temperature keep their inputs.
- Drag-select a region → `regionStats` reports GT-occupancy / mean `p_occupy` / accuracy for that window
  (the GT stays SHADING — no red 0/1 lines).
- Panels are x-pixel-aligned: the chart and the sensor rows share fixed l/r margins + the locked date range
  + a synced cursor (`pb.cursors`), so a vertical time line matches across every panel. The decode mode is
  a header badge (no in-chart title → no legend overlap).
- Home-AI LIVE status card (`#occupancy-status-card`, `updateOccupancyStatusCard` on the playback clock):
  an ambient "● LIVE · 지금 / 우리 집 지금 상태" hero — a confidence RING (conic-gauge), the 재실/비재실
  state, dwell time ("재실 N시간째"), a time-of-day chip, a "지난 6시간 요약", an inline p_occupy sparkline,
  the latest event in plain Korean, active-sensor chips, a recent-activity strip, a breathing LIVE dot +
  state-colored rail. Cheap parts (ring/%/state/live) update every frame; heavy parts (dwell/spark/summary/
  chips) throttle to integer steps; a state flip pulses. Pure helpers (dwellRun/sparklinePoints/timeOfDayKo/
  recentSummary/…) live in occupancy_utils.js (node-tested). Reduced-motion safe.
- Click a point → `#occupancy-inspect` opens an analytical card, deliberately DISTINCT from the live hero:
  a "🔍 선택 시점 분석" kicker + a big mono inspected-timestamp headline + a "live보다 N분 전/후 · 지금과
  동일" delta chip, a DASHED accent border + left-inset (narrower) "frozen-step lab readout" look. Its body
  is a GT-vs-prediction face-off (confidence bar with a 50% tick + ✓/✗ verdict), a segmented stay/enter/leave
  bar, and the per-device sensor values at that step. The click→step map uses x→nearest `timestamp_unix`
  (`nearestIndex`), not the decimated trace pointIndex.
- During playback a ~400ms pulse flashes as the cursor crosses a door/contact step (one reserved shape,
  opacity folded into the cursor relayout; `doorCrossing` detects the crossing).

## HOW-TO (extension points)
- **Regenerate the example artifacts**: `uv run python scripts/gen_example_occupancy_artifacts.py`
  (flags: `--start/--end` or `--steps`, `--quantize {uint8,float16,float64}`, `--combos {powerset,leave-one-out}`,
  `--modes`). It clears stale prediction files, then writes timeline + sensors + deltas + `meta.json`.
- **Regenerate from real data (LOCAL)**: `--from-real <gitignored csv dir> --real-module <local ingest>`
  reads the local CSVs and emits the SAME anonymized schema-v2 artifacts (drops device ids / vendor
  capability namespaces; synthetic channel labels; GT-proxy `p_occupy`). The real platform-schema knowledge
  lives ONLY in the gitignored local ingest module, never in committed code. Real model frames drop in the
  same way (same window / `type_id`→capability mapping / `house_0000`); the pipeline is length-agnostic.
- **Real model predictions (LOCAL)**: `--from-real-preds <local export dir>` swaps the GT-proxy for the real
  checkpoint's offline export CSVs (per decode mode), reconciling the timeline to the export's grid and
  setting `predictions_source` to a generic label. Validate by the honest `door_reset` AUROC (≈ 0.97); the
  export CSVs + checkpoint stay gitignored.
- **Add a decode mode**: extend `HONEST_DECODE_MODES`/`REFERENCE_DECODE_MODES` + the request validator
  (`schemas.py`) + the generator's `_delta_frame`.
- **Add a usecase panel**: see the repo `CLAUDE.md` "Adding or upgrading a usecase" checklist.

## Integrating a real checkpoint + real data
The committed demo already REPLAYS a real checkpoint's offline predictions over a real test window
(`meta.predictions_source` is a generic model label, not the GT-proxy; honest `door_reset` AUROC ≈ 0.97). To
re-point it at a new checkpoint / new data there are two paths.

**Path A — offline regenerate (recommended; how the committed demo is built; torch-free at serve time).**
1. Run the checkpoint OFFLINE over the test window on its decision grid → per-decode-mode export CSVs
   (columns: `timestamp[_unix]`, `house_id`, `sample_kind`, `p_occupy`/`p_stay`/`p_leave`/`p_enter`, `y_state`,
   `y_event`, `door_event_exists`; one row per decision step) in a LOCAL (gitignored) dir.
2. `uv run python scripts/gen_example_occupancy_artifacts.py --from-real-preds <export dir> --from-real <local
   csv dir> --real-module <local ingest> --quantize uint8 --combos powerset` → writes the shared timeline +
   per-(mode,combo) uint8 deltas + per-device sensors + `meta.json`. The LOCAL ingest holds ALL platform-schema
   knowledge (capability ids, device ids) and is never committed; the generator imports it via `--real-module`.
3. VALIDATE before committing: `meta.steps` == export rows; the window lies inside the data's test split;
   per-capability distinct devices == `meta` device counts; the sensors reproduce from the source CSV; honest
   `door_reset` AUROC ≈ 0.97 (and `rolling` < `door_reset`, `uniform` ≈ 0.5).
4. Stage the explicit `occupancy_demo_artifacts/house_0000/*` paths ONLY (never `git add .`); run the
   anonymization grep gate; commit. (GT-proxy variant: drop `--from-real-preds`.)

**Path B — config-gated live (real GPU inference at serve time; internal only, never the committed default).**
`OccupancySettings` (`config.py`) exposes `ckpt_path` + `adapter_module` + `data_dir`/`split_result_path`/
`house_id` + `chronos_model_path` + `device` + `cache_dir` (+ `adapter_isolated`/`live_timeout_s`); `app.py`
threads them into `run_occupancy_inference`/`run_occupancy_sensors`/`run_occupancy_upload`. When `ckpt_path`
is set, `occupancy_inference.py` selects `LiveBackend`, which imports the **config-named adapter module** and
calls it (see the contract below). The committed repo ships NO adapter; you provide one on the serving host
(on `PYTHONPATH`) that loads the checkpoint + a LOCAL embeddings snapshot (offline) and returns the SAME
`SampleFrame` schema — so the API + frontend are identical to replay. Enable via a LOCAL yaml only (mirrors
`--config chronos2-local.yaml`); never bake a checkpoint path into a committed config. Every path is also
overridable by env (`TSFM_OCC_CKPT_PATH`, `TSFM_OCC_DATA_DIR`, …; env WINS over YAML).

### Live GPU inference (the adapter contract)
The seam is anonymized: the committed `LiveBackend` only knows the adapter by its CONFIGURED dotted name, and
the adapter (with torch + the model) lives on the serving host. The contract — a typing `Protocol` + a
copy-paste skeleton — is committed in `src/tsfm_playground/occupancy_adapter_example.py`:

- `predict(*, ckpt_path, data_paths, decode_mode, sensor_type_ids, device, chronos_model_path, cache_dir)`
  → `{house_id, columns, sensors, available_decode_modes, available_combos}` where `columns` is the
  `SampleFrame` as `{col: [values]}` (required: `p_occupy`/`y_state`/`y_event`/`door_event_exists`; `pred_state`
  is derived if omitted; `p_stay`/`p_leave`/`p_enter`/`timestamp[_unix]`/… enrich the panel) and `sensors` is
  the `SensorInfo` registry.
- `sensors(*, ckpt_path, data_paths, device)` → `{house_id, columns (timestamp_unix + one column per device),
  device_capability, sensor_stats}`.

`LiveBackend` validates the payloads with the SAME `validate_sample_frame`/`validate_sensor_frame` the replay
path uses and caches predictions per `(decode_mode, combo)` (live inference is slow). `data_paths` carries the
on-disk inputs (`{"data_dir", "split", "house_id"}`) or, for an Input-Series upload, the posted frame
(`{"sensor_frame": …}`). Run the adapter in-process (default) or, for an env-conflict deployment, in an
isolated worker (`adapter_isolated: true`, `OCCUPANCY_ADAPTER_PYTHON`) — the live analog of
`chronos2-isolated`.

**The committed config-driven adapter (`occupancy_live_adapter.py`) — the common case, no custom code.**
The repo SHIPS a generic adapter that RUNS a checkpoint while naming nothing internal: every model/data
symbol (the model module + class, the config dataclasses, the inference fn, the dataset builder, the
sys.path root, the config YAML, the data files, the test-split window) arrives at call time as an opaque
string from an `occupancy.live_binding` mapping that lives ONLY in a gitignored `*.local.yaml`.
`LiveBackend` threads `live_binding` into `data_paths["binding"]`; the adapter `importlib`-resolves each
`"module:attr"`, builds the model config from the YAML `model:` section, loads the checkpoint, builds the
test-split dataset (so it reuses a pre-extracted embedding cache — no live embeddings), runs the bound
`infer_fn(model, loader, device, mode=…)`, and maps its payload → the SampleFrame. torch + the model
imports are lazy, so the committed module imports torch-free. To go live you only PULL + drop a gitignored
config:
```yaml
occupancy:
  adapter_module: "tsfm_playground.occupancy_live_adapter"
  ckpt_path: "/abs/checkpoint.pt"
  device: "cuda"
  live_binding:
    model_src: "/abs/model_source_root"        # prepended to sys.path
    model_module: "pkg.model"
    model_class: "TheModel"
    model_config_class: "pkg.model:TheConfig"
    data_config_class: "pkg.data:TheDataConfig"
    dataset_builder: "pkg.data:build_dataset"
    infer_fn: "pkg.eval:run_decode_mode"
    model_config_yaml: "/abs/train_config.yaml"
    data: { sensor_csv: "...", occupancy_csv: "...", event_csv: "..." }
    split_start_time: "YYYY-MM-DD"
    split_end_time: "YYYY-MM-DD"
    # optional: ingest (real timestamps), sensors_fn (the sensor panel), columns (rename the payload)
```
For a model whose API does not fit this generic mold, write a bespoke adapter against the same
`OccupancyLiveAdapter` contract (copy `occupancy_adapter_example.py`). The pull-external flow + the real
binding values live in the gitignored internal handoff.

**Live rendering — real date axis + the sensor panel.** The adapter emits a real x-axis: `predict()`
recovers the per-decision-step times either from the data build it already runs (a generic `time` column on
the dataset, no extra binding) or from an optional bound `ingest` fn, and sets `timestamp_unix`. If neither
is available it omits timestamps; `validate_sample_frame` then synthesizes a monotonic decision-INDEX, and
the frontend renders a plain linear axis (never a synthetic-1970 date axis — `occupancy_utils.js`
`isIndexSurrogate`/`hasRealTimestamps` gate the date axis + the click/drag step-resolution on whether the
times are real). The input-sensor sub-panel is OPTIONAL in live mode: bind a `sensors_fn` that returns the
anonymized per-device frame (`{columns: timestamp_unix + <cap>_<n>, device_capability, sensor_stats}`);
without it `/sensors` returns 422 and the occupancy curve + events still render.

**Honest gate (mandatory).** Accept a checkpoint ONLY by its honest `door_reset` occupancy AUROC (≈ 0.97);
`teacher`/`trivial` are GT-leak REFERENCE modes (labelled, never default). At door steps the carried occupancy
prior resets (`previous_p_occupy_input == 0.5`), so the honest modes do not leak forward GT.

**A different sensor set / capability list.** The READ side adapts automatically: `ReplayBackend` derives the
id set + combos from `meta.json` + the committed delta files, and the frontend
(`comboKeyOf`/`isComboAvailable`/`activeCapabilityIds`, the per-device fold-down, the stacked panel) reads N +
the combo set from `meta.json` at runtime — NO read-side code change for a different combination. What is fixed
to the current capability list (edit for a different one): the generator's `SENSORS`/`ALL_IDS` (the powerset is
`2ᴺ−1` — prefer `--combos leave-one-out` for large N); the LOCAL ingest's capability map; and — the real
constraint — the checkpoint's input-mask ORDER (a brand-new capability needs a mask the checkpoint was trained
with). `SENSOR_PALETTE` carries spare hues for N > 7 (cosmetic).

## Attaching your own data (Input Series upload)

The occupancy region has an **Input Series** panel (source = *Replay (example)* by default, pre-filled with the
committed sensors). Switch to *Upload* / *Attach file* to run on your own data via
`POST /api/usecases/occupancy_classification/infer-with-upload` (multipart). The attachable format is the
**anonymized** twin of a merged sensor export — the committed parser carries no platform/vendor strings, so you
convert a raw export to one of these locally first:

- **Long CSV** (`occupancy_sensors_v1`): `time,device,capability,value`. `capability` ∈ the 7 generic
  (`motion, contact, temperature, power, energy, humidity, switch`); `device` matches `^[a-z]+_[0-9]+$` and its
  prefix equals the capability (`motion_1`, `power_2`); `value` is numeric or a small state vocabulary
  (`active/open/on/true` → 1). Resampled to the 300 s grid (state caps = per-cell active-fraction, no ffill;
  analog caps = mean + ffill/bfill) → one column per device.
- **Wide CSV** (`occupancy_sensor_frame_v1`): `timestamp_unix` + one `<cap>_<n>` column per device (already a
  sensor frame; zero resampling).

Un-anonymized input is rejected loudly (HTTP 422) by structural checks (unknown capability, bad device label)
plus a UUID guard — so platform strings never enter the pipeline.

**Three inference tiers** (selected exactly like the replay-vs-live `ckpt_path` gate; committed default is
torch-free):

| Tier | When | Torch? | Result |
|------|------|--------|--------|
| 1 (default) | no `ckpt_path` | no | parse + resample → the sensor frame + a **flat** timeline (`prediction_source="stub"`, `has_predictions=false`); you SEE your data ingested + validated, the neural `p_occupy` is deferred |
| 2 | upload is a precomputed bundle | no | replay an attached `predictions_*`/bundle via `ReplayBackend` (documented next increment) |
| 3 | `OccupancySettings.ckpt_path` set | yes | `LiveBackend.get_predictions(sensors=…)` runs the real checkpoint on the upload via the config-named adapter (the frame is passed as `data_paths["sensor_frame"]`; config-gated, never the committed default) |

The committed demo + tests stay model-free: only Tier 3 touches torch, behind the same config gate as the live
replay seam. The frontend reuses the unified occupancy renderers for the upload, with the attached sensors
feeding the per-device rows.

## Running it: replay (B) vs live GPU inference (A)
The two serving modes share one gate — `OccupancySettings.ckpt_path`. Absent → **replay**; set → **live**.

- **B · Replay (committed default, torch-free).** Serves the packaged example artifacts (a real
  checkpoint's OFFLINE predictions, anonymized) with pure pandas — zero config, no GPU:
  ```bash
  uv run tsfm-playground --config configs/occupancy-local.yaml
  ```
  To refresh with a different offline export, regenerate the artifacts (Path A, above:
  `gen_example_occupancy_artifacts.py --from-real-preds …`) — still torch-free at serve time.
- **A · Live GPU inference (config-gated, internal).** Provide an adapter module implementing the
  `OccupancyLiveAdapter` contract (copy `occupancy_adapter_example.py` → your module on `PYTHONPATH`;
  it loads the checkpoint + runs the model) and a LOCAL config that sets `ckpt_path` + `adapter_module`
  + the data paths (keep it in a gitignored `*.local.yaml`; never commit real paths):
  ```bash
  PYTHONPATH=<your model src> HF_HUB_OFFLINE=1 \
    uv run tsfm-playground --config configs/occupancy-space.local.yaml
  ```
  Switching is config-only (the same pattern as forecasting's `--config chronos2-local.yaml`).
- **Confirm which mode is live** (and that the GPU is engaged for A):
  ```bash
  curl -s -X POST localhost:7860/api/usecases/occupancy_classification/infer \
    -H 'content-type: application/json' -d '{"decode_mode":"door_reset"}' \
    | python3 -c "import sys,json;print('mode:',json.load(sys.stdin)['raw']['mode'])"   # replay | live
  nvidia-smi   # live -> GPU util/mem > 0; replay -> idle
  ```
  Validate any live checkpoint by its honest `door_reset` AUROC (~0.97), never a teacher/trivial mode.

## Run + verify
```bash
uv run tsfm-playground --host 127.0.0.1 --port 7860      # open http://127.0.0.1:7860/
curl -s localhost:7860/api/usecases/occupancy_classification/infer \
  -H 'content-type: application/json' -d '{"decode_mode":"door_reset"}'
curl -s localhost:7860/api/usecases/occupancy_classification/sensors
```
Quality gates (all must pass):
```bash
uv run ruff check .
uv run pytest tests/ -q          # torch-free; occupancy coverage in tests/test_occupancy.py
node --test tests_js/*.test.js   # occupancy_utils + occupancy_playback_utils pure-function tests
```
