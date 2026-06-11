# Design

## Source of truth
- Status: Draft
- Last refreshed: 2026-06-10
- Primary product surfaces: usecase demo panel, forecasting workbench web UI, FastAPI forecast/usecase APIs, model adapter configuration
- Evidence reviewed: `README.md`, `src/tsfm_playground/*`, `src/tsfm_playground/static/*`, `tests/*`

## Brand
- Personality: technical, compact, inspection-friendly
- Trust signals: visible model status, input echo, forecast intervals, raw JSON for reproducibility
- Avoid: marketing pages, decorative visuals, prompt-chat metaphors, hidden model downloads

## Product goals
- Goals: compare time-series foundation model forecasts through one browser UI; demonstrate classification/forecasting/anomaly usecases with concise text descriptions; support Chronos-2, TimesFM, and local custom adapters; run a fake backend without model files
- Non-goals: model training, dataset management, production deployment, automatic benchmark scoring
- Success signals: user can load a 재실/전력/이상온도 demo scenario, inspect its input series, run the usecase, see a result label/confidence/metrics/events/text description, run forecasts where applicable, compare range-context forecasts against visible GT holdout, inspect chart and JSON

## Personas and jobs
- Primary personas: time-series ML researchers, model engineers, applied forecasting experimenters
- User jobs: sanity-check a local model, compare backend behavior, inspect forecast uncertainty, validate file parsing
- Key contexts of use: local workstation, GPU server exposed through a browser, no-build static UI

## Information architecture
- Primary navigation: single workbench screen with a usecase scenario band above the existing input/forecast/result panes
- Core routes/screens: root workbench, API health/info/models/forecast/usecases/parse-file
- Content hierarchy: model/status header, usecase selector/cards/result description, input series panel with source toolbar/text-or-draw editor drawer/series manager/preview, forecast controls, result chart, raw output

## Design principles
- Principle 1: Forecasting is the primary action, so charts and horizon controls replace prompt/generation controls.
- Principle 2: Backend-specific complexity stays behind adapter/config boundaries until it must be exposed.
- Principle 3: Usecase descriptions are output evidence, not a prompt-chat surface; deterministic calculations produce facts before any LLM provider explains them. Do not show shared result placeholders before a run; the power-tax usecase sends tariff facts to the LLM as JSON and never asks the LLM to calculate KEPCO tiers or bill totals.
- Principle 4: Temperature anomaly results default to the final segment summary, preserving the old chart-plus-segment-list inspection flow.
- Principle 5: Real-time anomaly playback must not preview future anomaly state; passed trace and accumulated detections become the live result in a compact full-width live surface inspired by the occupancy follow-card pattern. It defaults to `temp_case2` (`temperature_tmp_1_csv_demo`) on the 2026-04-24..2026-04-25 window (`idx 479-759`, `n=281`, context size 320) paired with resampled occupancy probability, with input events off, hides the final-summary side panel, keeps temperature and occupancy charts inside the live card, and pins the current point near the right edge (`NOW_X = 93`) while earlier history compresses as playback advances. Preserve current temperature facts, accumulated anomaly windows, occupancy probability summary, and segment explanations as structured context for later joint occupancy + temperature LLM inference.
- Principle 6: When one usecase has meaningfully different output modes, the selector card should expose a real mode switch that controls the result view instead of hiding the split until after the run. The temperature anomaly card body defaults to `구간 탐지`, while compact mode buttons select `구간 탐지` or `실시간 탐지` without secondary helper copy or nested interactive controls.
- Principle 7: Temperature anomaly copy treats occupancy as attention context, not cause. Routine occupied-user cases should minimize disturbance, but possible fire, smoke, overheating, or urgent safety risk must override disturbance minimization and allow immediate notification/field check language without claiming a confirmed fire.
- Tradeoffs: compact controls over guided onboarding; local path flexibility over dependency auto-installation; lazy Chronos/Qwen model loading over slower server startup; deterministic fallback over hard-failing the demo when the local LLM is unavailable

## Visual language
- Color: neutral workbench base with blue action, green success, amber warning, red error
- Typography: system sans for UI, system mono for model IDs and raw payloads
- Spacing/layout rhythm: dense two-column desktop workbench, stacked mobile panels
- Shape/radius/elevation: 8px-or-less radius, light borders, minimal shadows
- Motion: no decorative motion; only chart interaction, playback reveal, and button state changes
- Imagery/iconography: Plotly forecast charts are the primary visual asset

## Components
- Existing components to reuse: tsllm-style theme toggle, model selector, file parser, time-series preview cards, Plotly rendering pattern
- New/changed components: usecase selector/cards/result metrics/events/description, optional LLM-generated power description, power tariff JSON context in raw output, input source toolbar, text/draw add/edit series drawer, draw whole/focus scope switch, focus overview brush, compact series manager, context preview chart, forecast controls, context mode/range selector, quantile preset selector, historical+forecast+GT chart, raw forecast/usecase JSON panel, occupancy classifier panel (GT 배경 band + p_occupy chart, capability toggles, decode-mode select), temperature anomaly selector card with compact `구간 탐지` / `실시간 탐지` mode switch, restored final anomaly summary panel, compact temperature anomaly realtime live surface with minimal playback controls and an in-card trace
- Variants and states: loading, empty input, add drawer open, text editing, whole draw editing, focus draw span editing, series editing, validation error, model switching, forecast success, usecase success, usecase warning/critical, range-context GT overlay
- Default demo state: `power_real`, using a 479-day 2025-01-01..2026-04-24 KEPCO personal daily kWh sample as a derived date/value series without copying source files or identifiers into the repo. Power-tariff calculations deliberately use only the latest billing-month tail window, while forecast context can remain longer.
- Chronos-2 local config opens with a multi-series demo (`retail_demand`, `site_traffic`, `ambient_temperature`) while keeping model loading lazy until forecast.
- Chronos-2 + Qwen config keeps `power_real` as the first screen, sets `amazon/chronos-2` as the forecast model, and uses `Qwen/Qwen3.5-0.8B` only to rewrite the deterministic tariff facts into a Korean operator-facing explanation.
- Token/component ownership: static CSS variables in `src/tsfm_playground/static/app.css`

## Accessibility
- Target standard: pragmatic WCAG 2.1 AA for contrast, labels, keyboard operation
- Keyboard/focus behavior: native form controls and visible focus outlines
- Contrast/readability: readable chart labels in light and dark themes
- Screen-reader semantics: labels for controls, status region for async actions
- Reduced motion and sensory considerations: no required animation

## Responsive behavior
- Supported breakpoints/devices: desktop first, usable tablet/mobile stack
- Layout adaptations: two-column grid collapses to one column under 900px
- Touch/hover differences: controls remain native and touch-sized; draw canvas and focus overview brush support pointer/touch input

## Interaction states
- Loading: forecast/usecase and switch buttons disable while request is active
- Empty: selected usecase shows controls and demo data only; shared result panels stay hidden until a run starts or a response exists
- Error: status text shows API validation or backend load messages
- Success: usecase output, chart, and raw JSON refresh together
- Disabled: model selector, usecase controls, and forecast button disable during in-flight work
- Offline/slow network, if applicable: API error text is surfaced directly

## Content voice
- Tone: concise technical labels
- Terminology: use `usecase`, `classification`, `forecasting`, `anomaly`, `series`, `context`, `horizon`, `quantiles`, `backend`, `adapter`, `forecast`
- Microcopy rules: show constraints in validation messages, avoid explanatory blocks in the workbench

## Implementation constraints
- Framework/styling system: FastAPI plus static HTML/CSS/Vanilla JS, no frontend build system
- Design-token constraints: CSS custom properties only
- Performance constraints: fake backend must be fast; real adapters load on demand unless `preload: true`
- Compatibility constraints: Python 3.10+, Pydantic v2, tests must not require real model files
- Test/screenshot expectations: unit/API tests first; browser smoke is useful after major UI changes

## Open questions
- [ ] Decide how much Chronos-2 covariate UI to expose once a real local model is available / owner: product / impact: adapter option surface
- [ ] Decide whether TimesFM XReg controls belong in v1 UI or advanced JSON options / owner: product / impact: UI complexity
- [ ] Replace browser-shaped temperature playback/LLM payloads with a narrow versioned DTO before live occupancy + temperature inference / owner: product+backend / impact: backend contract
- [ ] Lazy-load the fixed temperature/occupancy demo fixtures once they are no longer needed on every workbench load / owner: frontend / impact: asset size
