# CLAUDE.md

Guidance for working in this repo (`tsfm-playground`). Keep it accurate — update when commands or structure change.

## What this is
A time-series **foundation-model playground**: a FastAPI backend + a no-build vanilla-JS + Plotly SPA. It compares
forecast backends (Chronos-2, TimesFM, local custom adapters) in one browser UI and demos three **usecases** on top:
`occupancy_classification` (재실/비재실, classification), `power_tax_forecast` (전력+누진세, forecasting),
`temperature_anomaly` (이상온도, anomaly). The default backend is `fake` (torch-free, no model files) so the
API/UI/tests run with zero downloads.

## Commands
Install (base + dev):
```bash
uv sync --extra dev
```
Optional model extras — NOTE `chronos2` and `llm` **conflict** (`[tool.uv].conflicts`): the `llm` extra pins
`transformers>=5.2,<5.3` while Chronos-2 needs `transformers<5`, so install them in separate venvs or use the
isolated-subprocess config (`configs/chronos2-qwen-local.yaml`, backend `chronos2-isolated`):
```bash
uv sync --extra dev --extra chronos2     # real Chronos-2 forecasts
uv sync --extra dev --extra llm          # local LLM (Qwen) descriptions
```
pip fallback: `python -m pip install -e ".[dev]"`.

Run (fake backend — no model files, no network; `scripts/run_server.sh` wraps this):
```bash
uv run tsfm-playground --host 127.0.0.1 --port 7860            # -> http://127.0.0.1:7860/  (config default bind is 0.0.0.0)
uv run tsfm-playground --config configs/chronos2-local.yaml    # real Chronos-2 (lazy-loads on first forecast)
```
Health: `curl http://127.0.0.1:7860/api/health`. One-shot usecase check:
```bash
curl -s localhost:7860/api/usecases/temperature_anomaly/infer -H 'content-type: application/json' \
  -d '{"series":[{"name":"t","values":[20,21,20,40,20]}],"horizon":6}'
```

**Quality gates — run all three before declaring work done:**
```bash
uv run ruff check .              # line-length 100, rules E/F/I/B/UP, target py310
uv run pytest tests/ -q          # fake backend only; must NOT load real models/torch (testpaths=tests, addopts=-ra)
node --test tests_js/*.test.js   # frontend pure-function tests (Node built-in runner; there is no package.json)
```

## Architecture — how a usecase flows
```
config (configs/*.yaml -> config.py Settings)   backend.name=fake by DEFAULT
  -> backends.py: ForecastBackend protocol {load, forecast->ForecastResponse, info_extra}
       BACKENDS = fake | chronos2 | chronos2-isolated | timesfm | custom.
       ModelManager (backends.py) lazy-loads each model_id slot on first use (shared across sessions; honors preload);
       sessions.py tracks the per-session model_id selection. Only FORECASTING usecases touch a backend;
       classification/anomaly usecases bypass it.
  -> per-usecase compute (pure-python, Pydantic in/out): temperature_inference.py ; power_tariff.py (bill math).
  -> usecases.py: USECASES: list[UsecaseInfo] (static registry, no plugins) + run_usecase(id, req, *, forecast=None)
       -> UsecaseResponse. Dispatch = sequential `if usecase_id == ...: return ...` guards (NOT elif), then KeyError.
       NOTE power_tax_forecast REQUIRES a precomputed `forecast` threaded in (run_usecase raises if it is None) —
       the generic /run path runs the forecast first, then calls run_usecase.
  -> prompt builder (power_prompt.py / temperature_prompt.py): build_*_llm_prompt(...) -> dict (NEVER calls the LLM).
  -> app.py (FastAPI): GET /api/usecases ; POST /api/usecases/{id}/run and /run/stream (generic; frontend prefers
       the stream variant) ; POST /api/usecases/temperature_anomaly/infer and /infer/stream (DEDICATED typed pair).
  -> llm.py: LlmManager, providers {fake | transformers} (default `none` = disabled). apply_llm_description
       overwrites text_description ONLY when a provider actually generated one (status=='generated'); else the
       deterministic text stays.
  -> static/ SPA: index.html loads (defer, ordered) plotly -> theme_utils.js -> forecast_utils.js -> app.js.
       app.js: GET /api/usecases -> cards -> activate -> load HARDCODED demo series -> POST /run/stream ->
       render status/label/confidence/metrics/events + a per-usecase-id custom PANEL hook.
```

## Adding or upgrading a usecase (no decorator magic — coordinated edits)
1. `usecases.py`: add/edit the `UsecaseInfo` in `USECASES`.
2. `usecases.py`: add the dispatch arm in `run_usecase` (a `if usecase_id == "...": return ...` guard).
3. `schemas.py`: add the request/response DTOs (Pydantic v2).
4. `app.py`: register routes (for a dedicated typed `/infer[/stream]` endpoint).
5. `llm.py`: add the `FakeTextGenerator` scenario branch (if `llm_description=True`).
6. Frontend: a panel hook in `app.js` + optional `*_utils.js` Plotly module loaded between `forecast_utils.js`
   and `app.js` in `index.html` (bump the `?v=` cache-bust token when you edit a static JS/CSS file).
The per-usecase file split is **asymmetric — copy whichever fits**: temperature = `temperature_inference.py` +
`temperature_prompt.py` with orchestration INLINE in `usecases.py` (`_run_temperature_anomaly`); power =
`power_tariff.py` (compute) + `power_prompt.py` + `power_usecase.py` (`run_power_tax` orchestrator). Only
`power_usecase.py` exists as a `*_usecase.py`. Mirror temperature for the dedicated typed `/infer` endpoint.

## Conventions / hard rules
- **Pydantic v2** throughout. The endpoint `response_model=UsecaseResponse` is the validation gate. Input
  `TimeSeriesIn`/covariate validators REJECT non-finite values; on OUTPUT, **float NaN/inf is invalid JSON — convert
  to `None`**, reusing the existing helpers (`_coerce_float_or_none`/`_finite` in usecases.py/power_tariff.py).
- **Tests stay model-free**: `pytest` runs on base deps with the `fake` backend (see `tests/conftest.py` fixtures);
  never import torch / load real model files in the default test path. New code must import with base deps only.
- **No frontend build**: plain HTML/CSS/vanilla JS + Plotly; colors come from CSS variables read in JS (`getCssVar`)
  at build time; `applyTheme()` re-renders charts so light/dark recolor (Plotly can't read CSS vars).
- **Deterministic facts first; the LLM only rewrites them** (DESIGN principle 3): compute the answer and author a
  complete `text_description` deterministically; the LLM upgrades prose only, never calculates.
- **Lazy model loading**: real backends load on the first forecast, not at startup, unless `preload: true`.
- **Offline models**: load Chronos-2 / local snapshots from a LOCAL dir + `HF_HUB_OFFLINE=1`; never bake remote
  downloads into the committed default config.
- Python 3.10+. ruff line-length 100. Entry point: `tsfm_playground.app:main`.

## Repo layout
- `src/tsfm_playground/` — `app.py` (FastAPI routes), `backends.py`+`forecast.py` (forecast backends + ModelManager;
  `forecast.py` is a thin re-export shim), `usecases.py` (registry + dispatch), `schemas.py` (Pydantic DTOs),
  `config.py` (Settings/YAML), `llm.py`, `sessions.py`, `ts_parsing.py` (file upload/series parsing for
  `/api/parse-file`), per-usecase `temperature_inference.py`/`power_tariff.py`/`*_prompt.py`/`power_usecase.py`,
  `static/` (SPA).
- `configs/` — `default.yaml` (fake; `ui.initial_demo=power_real`), `chronos2-local.yaml`, `chronos2-qwen-local.yaml`.
- `tests/` (pytest, fake backend; `test_api.py` is the big end-to-end suite — mirror it + reuse the `conftest.py`
  client fixture) ; `tests_js/` (Node `--test`).

## Usecase notes
- `occupancy_classification` (재실/비재실) TODAY is a deterministic heuristic placeholder (`_run_occupancy` in
  `usecases.py`). It is being upgraded into a foundation-model-backed classifier that ships **example precomputed
  artifacts** so it runs model-free (replay), with a config-gated live path for real data. Follow the
  temperature/power patterns above and keep the committed demo + tests torch-free.
