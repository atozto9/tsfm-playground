# Occupancy usecase — maintainer & AI-agent handoff

A companion to `docs/occupancy.md` (the implementation reference) and the project `CLAUDE.md`. This doc is the
**architecture map + recommendations** for anyone — human or an AI coding agent (e.g. Codex) — extending the
`occupancy_classification` (재실/비재실) usecase. It is written to be navigable without reading every commit.

## What it is (in one paragraph)
A home-occupancy demo that, by default, **replays committed example artifacts** (pure pandas, no torch, no
model files) so the API/UI/tests run offline. The same read-side contracts also support a **config-gated live
checkpoint** and an **attach-a-file → infer** path. The UI is a no-build vanilla-JS + Plotly SPA that renders a
single shared-x timeline (occupancy probability + a 3-class door event + per-device sensor rows), a real-time
playback engine, and a LIVE status card — all sharing the project's CSS-variable design system so it reads as
one product with the power/temperature usecases.

## Architecture map (frontend, `src/tsfm_playground/static/`)
- **One Plotly figure** (`#occupancy-chart`): `occupancy_utils.js` `buildUnifiedTraces`/`buildUnifiedLayout`
  stack y-domains — occupancy = `y`, event-prob = `y2`, per-device sensor rows = `y3..` — on ONE shared
  `xaxis`. This makes x-alignment + follow-zoom STRUCTURAL (one `xaxis.range` relayout moves every row). The
  old standalone builders (`buildSensorTraces`/`buildSensorLayout`) remain as thin wrappers over
  `sensorRowTraces(yAxisBase)`/`sensorRowAxes(...)` and are reused for the input Preview.
- **Playback** (`occupancy_playback_utils.js` math + `app.js` controller): a single `requestAnimationFrame`
  loop drives one cursor shape + a streaming "reveal" (the prediction curves clip to the cursor) + a door
  pulse. Default 8×. `applyOccupancyFrame()` is the per-frame hot path: ONE `Plotly.relayout` that also folds
  the daily DATE ticks for the current range (so a "따라가기" follow sub-window survives — without re-asserting
  ticks, the locked `tickmode:"array"` tickvals snap the range back to full). `teardownOccupancyPlayback()`
  cancels the rAF when leaving the usecase.
- **Controls** (`renderOccupancyControls`): a decode `<select>`, speed, scrubber, play, and a "보기 옵션" box of
  THREE orthogonal toggles — 입력 센서 (show the device rows), 정답 표시 (show all ground truth: the occupancy
  band + the 3-class door GT), 따라가기 (a moving real-time window). Each maps to a distinct state field +
  effect; they do not interact.
- **Layout**: the LIVE status card and the Input Series card sit side-by-side 50/50 in `.occupancy-topgrid`
  (collapses to one column when a card is hidden or on narrow viewports); the timeline + controls are
  full-width below; a region-local description sits under the pair (see below). 확대 expands the region to a
  labeled full-viewport region.
- **Input Series card**: mirrors the shared `.input-pane` (a `.series-list` of read-only sensor rows + a static
  Plotly Preview). A Replay/Upload source selector switches between the committed example sensors and an
  attached file.

## Architecture map (backend, `src/tsfm_playground/`)
- `occupancy_inference.py` — `ReplayBackend` (pure pandas over committed artifacts) vs `LiveBackend`
  (torch-lazy, config-gated). `run_occupancy_inference` selects on `OccupancySettings.ckpt_path`.
  `run_occupancy_upload` is the 3-tier attach→infer selector.
- `occupancy_artifacts.py` — the SampleFrame + sensor-frame schema/validators + the anonymized resample
  (`sensor_frame_from_long`). `ts_parsing.py` — `parse_occupancy_upload` (the anonymized long/wide parser).
- `occupancy_usecase.py` / `usecases.py` / `schemas.py` / `app.py` — the usecase orchestration, DTOs, routes.

## Invariants (do not break)
1. **The committed demo stays model-free / torch-free.** Replay + parse + the Tier-1 stub are pure pandas;
   `pytest` must never import torch. `LiveBackend` imports NO torch — it calls a config-named adapter
   (`occupancy.adapter_module`) that owns torch + the model and lives only on the serving host.
2. **Deterministic-first; the LLM only rewrites prose.** The usecase computes a complete `text_description`
   deterministically; an LLM provider (if enabled) upgrades the wording only.
3. **The attachable format is the ANONYMIZED twin.** Committed parsers carry no platform/vendor strings; an
   un-anonymized upload is rejected (HTTP 422). House id is `house_0000`; the model is "the occupancy
   checkpoint".
4. **Validate a checkpoint by its honest `door_reset` AUROC** (~0.97), never by a GT-leaking teacher mode.
5. No frontend build; colors come from CSS variables read in JS; bump the `?v=` cache-bust on any JS/CSS edit.

## Inference model: replay vs the other usecases — and how to unify (IMPORTANT for future integration)

A subtle but important difference for anyone continuing this work:

- **Occupancy (this usecase) serves PRECOMPUTED outputs by default — there is NO model inference at serve
  time.** `ReplayBackend` reads stored parquet (the real occupancy checkpoint's predictions, produced OFFLINE)
  and returns them. This was the deliberate strategy to keep the committed demo model-free/torch-free, because
  the real occupancy model (a checkpoint + a heavy time-series embeddings model) is too large/conflicting to
  run live in the committed environment.
- **The forecasting usecase (power) DOES run inference at serve time.** Its `/run` path calls the forecast
  backend FIRST, then does the bill math. The DEFAULT `fake` backend computes a forecast algorithmically at
  request time (torch-free, a lightweight stand-in — NOT a replay of stored outputs); pointing the config at a
  real model (e.g. `--config chronos2-local.yaml`) runs the REAL model live.
- **The anomaly usecase (temperature) also COMPUTES at serve time**, but with a deterministic PURE-PYTHON
  method (a sliding-context quantile band) — no model backend at all. Live computation, not a replay.

So occupancy is the only usecase that replays precomputed outputs; the other two compute live (a fake/real
forecast, or a statistical band). **The fidelity tradeoff is the opposite of what it looks like**: occupancy's
replay serves the REAL checkpoint's output (high fidelity, just precomputed), whereas the forecasting default
is a *fake* algorithmic forecast.

**The architecture is already PARALLEL** — a torch-free default + a config-gated real-model path:

| | torch-free default (committed) | config-gated real model |
|---|---|---|
| forecasting (power) | `fake` backend (computes live) | `chronos2`/`timesfm` via `--config chronos2-local.yaml` |
| anomaly (temperature) | pure-python quantile band (computes live) | (n/a — statistical) |
| occupancy | `ReplayBackend` (replays the real model's offline output) | `LiveBackend` → config-named adapter, gated on `OccupancySettings.ckpt_path` |

**Real live inference is now WIRED (Phase 11).** `LiveBackend` (`occupancy_inference.py`) no longer stubs out —
it `importlib`-imports the **config-named adapter** (`occupancy.adapter_module`), calls its
`predict()`/`sensors()`, and maps the payload onto the SAME response the replay path serves;
`run_occupancy_inference`/`run_occupancy_sensors`/`run_occupancy_upload` select it whenever `ckpt_path` is set.
That is the EXACT same pattern as flipping forecasting to the real Chronos-2 via `--config chronos2-local.yaml`.
The committed repo ships only the contract (`occupancy_adapter_example.py`: an `OccupancyLiveAdapter` Protocol +
a torch-free skeleton); the real adapter (loads the checkpoint + the embeddings model, runs the masked forward)
is provided on the serving host and is NEVER committed (it names the internal model package). See the gitignored
internal handoff for the pull-external flow + the reference adapter + the SPACE run. Keep `ReplayBackend` as the
committed torch-free default (it is the real model's offline output, so the demo stays faithful + offline);
validate any live checkpoint by its honest `door_reset` AUROC (~0.97), never a GT-leaking teacher mode.

## Recommendations & insights for future work

### LLM / text-description location (READY to wire)
`text_description` renders into a **region-local** `#occupancy-description` (below the LIVE/Input pair), reusing
the shared `.usecase-description` styling 1:1, including the `.streaming` accent. `renderUsecaseResult`'s
occupancy arm un-hides it only when non-empty and hides the shared top description for occupancy (no
duplication); the SSE `llm_delta` handler routes occupancy deltas there so a stream live-updates region-locally.
TO ENABLE an LLM: configure a provider in `llm.py` (the `apply_llm_description` seam already overwrites
`text_description` only when `status=='generated'`); no UI change needed. Keep it deterministic-first — the
committed demo shows the deterministic Korean sentence and must keep doing so with no provider.

### Data ingestion / "run on my data"
- **Format**: anonymized long (`time,device,capability,value`) or wide (`timestamp_unix` + `<cap>_<n>`), 7
  generic capabilities only. Convert a raw export to this locally; never commit the raw merged data.
- **Tiers** (selected like the live gate): Tier 1 (default, torch-free) parses + resamples → the sensor frame +
  a flat stub timeline; Tier 2 (torch-free) replays an attached precomputed prediction bundle; Tier 3
  (config-gated) runs the real checkpoint on the upload via `LiveBackend` → the config-named adapter (the frame
  is passed to `predict()` as `data_paths["sensor_frame"]`). Tiers 1+2 are committed; Tier 3 needs the adapter
  on the serving host (behind `ckpt_path` + `adapter_module`).
- A different sensor combination is fine: the read side adapts from `meta.json`; the 7 fixed capabilities live
  in the generator + the ingest cap-map + the checkpoint's input-mask order.

### Sensor visualization
Per-device rows get an auto-scaled y-range (`sensorRowRange`: analog padded [min,max], state caps a 0/1 lane)
and a capability **color system** (`CAP_HUES` 7 hue families + `shadeForDevice`/`deviceShadeIndex` — a
capability's devices share a hue, light→dark per device, theme-safe). To support >7 capabilities, extend
`CAP_HUES` + `CAPABILITY_DISPLAY` together.

### Deferred polish (candidates, not blockers)
- **Top-summary redundancy**: for occupancy the shared top `.usecase-output` still shows kind/label/confidence
  (+ a now-empty events column) that duplicate the LIVE card. Consider hiding/collapsing the top summary for
  occupancy so the region owns the verdict (touches shared layout → do behind an `isOccupancy` branch).
- **Label-language consistency**: the region mixes English chrome ("decode", "Attach file") with Korean
  ("배속", "보기 옵션"); pick one axis to match power/temperature.
- **Expand focus management**: 확대 is a labeled non-modal `role="region"`. If it should be a true modal, add a
  focus trap + restore + background `inert` before claiming `aria-modal`.
- **`:has()` fallback**: the topgrid auto-collapse uses `:has()`; a `:not([hidden])`-promotion fallback would
  fail safe on engines without it.

## How to extend
- **Add a sensor / decode mode / combo**: see `docs/occupancy.md` HOW-TO; the read side is driven by
  `meta.json`, so regenerate artifacts with the new combo and the UI adapts.
- **Add a usecase**: follow the coordinated edits in `CLAUDE.md` (registry + dispatch + DTOs + routes + LLM
  scenario + a frontend panel hook). Occupancy is the richest worked example.
- **Run + verify**: `uv run tsfm-playground` then quality gates — `uv run ruff check .`, `uv run pytest tests/
  -q`, `node --test tests_js/*.test.js`. Pure frontend helpers are node-tested in `tests_js/`.
