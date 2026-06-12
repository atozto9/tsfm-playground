from __future__ import annotations

import json
import re

from fastapi.testclient import TestClient

from tsfm_playground.app import create_app
from tsfm_playground.config import BackendSettings, ForecastSettings, LlmSettings, Settings
from tsfm_playground.schemas import (
    ForecastResponse,
    ForecastSeriesOut,
    TemperatureAnomalyUsecaseRequest,
)
from tsfm_playground.usecases import temperature_anomaly_forecast_comparison


def test_health(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_index_serves_forecast_workbench(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "tsfm-playground" in resp.text
    assert 'id="forecast-btn"' in resp.text
    assert 'id="result-chart"' in resp.text
    assert 'id="clear-series-btn"' in resp.text
    assert 'id="drop-zone"' in resp.text
    assert 'id="new-series-btn"' in resp.text
    assert 'id="demo-btn"' not in resp.text
    assert 'id="series-editor"' in resp.text
    assert 'id="lower-panes-reveal"' in resp.text
    assert 'id="lower-panes-reveal-btn"' in resp.text
    assert "하단 패널 펼치기" in resp.text
    assert 'id="input-pane-toggle-btn"' not in resp.text
    assert 'id="result-pane-toggle-btn"' not in resp.text
    assert 'id="editor-mode-draw"' in resp.text
    assert 'id="draw-scope-focus"' in resp.text
    assert 'id="draw-focus-panel"' in resp.text
    assert 'id="draw-overview-canvas"' in resp.text
    assert 'id="draw-span-chip"' in resp.text
    assert 'id="draw-span-start-input"' in resp.text
    assert 'id="draw-span-end-input"' in resp.text
    assert 'id="draw-canvas"' in resp.text
    assert 'id="draw-length-input"' in resp.text
    assert 'id="draw-min-input"' in resp.text
    assert 'id="draw-max-input"' in resp.text
    assert 'id="draw-apply-btn"' in resp.text
    assert 'id="series-list-hint"' in resp.text
    assert 'id="input-context-chip"' in resp.text
    assert 'id="input-target-chip"' in resp.text
    assert 'id="validation-msg"' in resp.text
    assert 'id="context-mode-range"' in resp.text
    assert 'id="context-start-input"' in resp.text
    assert 'id="context-end-input"' in resp.text
    assert 'id="anomaly-context-size-input"' in resp.text
    assert 'id="anomaly-margin-input"' in resp.text
    assert 'id="temperature-segment-fallback-enabled" type="checkbox"' in resp.text
    assert 'id="context-summary"' in resp.text
    assert 'id="usecase-' + 'select"' not in resp.text
    assert 'id="load-usecase-demo-btn"' in resp.text
    assert 'id="run-usecase-btn"' in resp.text
    assert 'id="usecase-description"' in resp.text
    assert 'id="usecase-output-anchor"' in resp.text
    assert 'id="usecase-output-pane"' in resp.text
    assert 'id="usecase-output-host"' in resp.text
    assert '<div class="usecase-output" hidden>' in resp.text
    assert '<span id="usecase-kind" class="usecase-kind"></span>' in resp.text
    assert '<div id="usecase-label" class="usecase-label"></div>' in resp.text
    assert "No usecase run yet." not in resp.text
    assert "Select a scenario and run it." not in resp.text
    assert 'id="cancel-edit-btn"' in resp.text
    assert 'id="temperature-events-control"' in resp.text
    assert 'id="temperature-events-enabled"' in resp.text
    assert resp.text.index('id="series-list"') < resp.text.index('id="temperature-events-control"')
    assert resp.text.index('id="input-chart"') < resp.text.index('id="temperature-events-control"')
    assert resp.text.index('id="temperature-events-control"') < resp.text.index(
        'id="controls-title"'
    )
    assert "시계열 Foundation 모델(TSFM) Usecase Demo" in resp.text
    assert "Forecasting · Classification · Anomaly Detection" in resp.text
    assert 'class="runtime-menu usecase-runtime"' in resp.text
    assert 'class="runtime-summary-label">Engine' in resp.text
    assert 'id="runtime-label"' not in resp.text
    assert 'id="forecast-horizon-field"' in resp.text
    assert 'id="quantiles-label"' in resp.text
    assert 'id="context-mode-label"' in resp.text

    assert "app.css?v=20260611-occ-combo8" in resp.text
    assert "forecast_utils.js?v=20260611-occ-combo8" in resp.text
    assert "occupancy_temperature_1_demo.js?v=20260611-occ-combo8" in resp.text
    assert "occupancy_probability_demo.js?v=20260611-occ-combo8" in resp.text
    assert "temperature_tmp_1_demo.js?v=20260611-occ-combo8" in resp.text
    assert "temperature_occupancy_probability_demo.js?v=20260611-occ-combo8" in resp.text
    assert "app.js?v=20260611-occ-combo8" in resp.text
    assert (
        "temperature_anomaly_playback_utils.js?v=20260611-occ-combo8"
        in resp.text
    )
    assert 'id="forecast-controls-details"' in resp.text
    assert 'class="controls-collapse"' in resp.text
    assert 'class="controls-collapse-body"' in resp.text
    assert '<details id="forecast-controls-details" class="controls-collapse">' in resp.text
    assert '<details id="forecast-controls-details" class="controls-collapse" open' not in resp.text
    assert 'id="raw-json"' not in resp.text
    assert 'class="raw-json"' not in resp.text
    assert "No forecast yet." not in resp.text
    assert "occupancy_utils.js?v=20260611-occ-combo8" in resp.text
    assert 'id="occupancy-region"' in resp.text
    assert 'class="occupancy-main-panel"' in resp.text
    assert 'class="occupancy-side-panel"' in resp.text
    assert 'id="occupancy-status-card"' in resp.text
    assert 'id="occupancy-follow-card"' in resp.text
    assert resp.text.index('id="occupancy-follow-card"') < resp.text.index(
        'id="occupancy-controls-host"'
    )
    assert resp.text.index('id="occupancy-status-card"') < resp.text.index(
        'id="occupancy-description"'
    )
    assert 'id="occupancy-follow-toggle"' not in resp.text
    assert 'id="occupancy-follow-gt"' in resp.text
    assert "GT 재실 구간" in resp.text
    assert "파란 음영은 정답 기준 재실 구간을 재실 확률 행에 표시합니다." in resp.text
    assert "초록 음영 = 예측이 정답과 일치" not in resp.text
    assert 'id="occ-follow-prob-path"' in resp.text
    assert 'id="occ-follow-sensor-rows"' in resp.text
    assert 'id="occupancy-timeline-toggle"' in resp.text
    assert 'aria-controls="occupancy-timeline-body"' in resp.text
    assert 'id="occupancy-timeline-body"' in resp.text
    assert 'id="occupancy-timeline-controls"' in resp.text
    assert 'id="occupancy-chart"' in resp.text
    assert resp.text.index('id="occupancy-timeline-controls"') < resp.text.index(
        'id="occupancy-chart"'
    )
    assert 'id="occupancy-upload"' not in resp.text
    assert 'id="occupancy-sensor-panel"' not in resp.text


def test_favicon_is_served(client):
    resp = client.get("/favicon.ico")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("image/svg+xml")


def test_app_css_preserves_hidden_controls(client):
    resp = client.get("/app.css")
    assert resp.status_code == 200
    assert "[hidden]" in resp.text
    assert "display: none !important" in resp.text
    assert "#run-usecase-btn.primary" in resp.text
    assert "--cta:" in resp.text
    assert ".usecase-card" in resp.text
    assert "white-space: normal" in resp.text
    assert "@media (max-width: 1120px)" in resp.text
    assert ".occupancy-chart {\n  width: 100%;\n  max-width: 100%;\n  min-width: 0;" in resp.text
    assert (
        ".occupancy-region {\n  display: flex;\n  flex-direction: column;\n  gap: 10px;\n"
        "  min-width: 0;\n  max-width: 100%;\n  overflow: hidden;"
    ) in resp.text
    assert ".occupancy-topgrid {\n  display: grid;" in resp.text
    assert "grid-template-columns: minmax(480px, 1.18fr) minmax(300px, 0.82fr);" in resp.text
    assert ".occupancy-main-panel,\n.occupancy-side-panel {\n  display: flex;" in resp.text
    assert ".occupancy-main-panel .occupancy-playback {\n  order: -1;" in resp.text
    assert "grid-template-columns: auto minmax(0, 1fr);" in resp.text
    assert ".occupancy-side-panel > .occupancy-status-card {\n  display: flex;" in resp.text
    assert "grid-template-columns: auto auto minmax(220px, 1fr) minmax(260px, 360px);" in resp.text
    assert (
        ".occupancy-playback-time {\n"
        "  font-family: var(--mono, ui-monospace, monospace);"
    ) in resp.text
    assert "text-overflow: ellipsis;" in resp.text
    assert ".occupancy-speed-select {\n  padding: 3px 8px;\n  width: 128px;" in resp.text
    assert ".temperature-playback {\n  display: grid;" in resp.text
    assert ".temperature-realtime-surface {\n  display: grid;" in resp.text
    assert "grid-template-columns: minmax(460px, 1.14fr) minmax(300px, 0.86fr);" in resp.text
    assert ".temperature-live-card {\n  display: grid;" in resp.text
    assert ".temperature-live-chart {\n  align-self: stretch;" in resp.text
    assert "  gap: 4px;\n  padding: 6px 9px;" in resp.text
    assert (
        ".temperature-live-chart .temperature-anomaly-graph,\n"
        ".temperature-live-chart .temperature-occupancy-graph {\n"
        "  width: min(100%, 520px);"
        in resp.text
    )
    assert ".temperature-anomaly-graph-compact svg {\n  min-height: 0;" in resp.text
    assert (
        ".temperature-live-chart .temperature-compact-flow-spark,\n"
        ".temperature-live-chart .temperature-occupancy-spark {\n"
        "  height: 42px;"
        in resp.text
    )
    assert ".temperature-compact-flow-head {\n  display: flex;" in resp.text
    assert ".temperature-compact-flow-spark {\n  display: block;" in resp.text
    assert ".temperature-compact-legend {\n  display: flex;" in resp.text
    assert ".temperature-compact-legend-prob {\n  color: var(--ok);" in resp.text
    assert ".temperature-compact-legend-gt" not in resp.text
    assert ".temperature-compact-axis-label {\n  fill: var(--muted);" in resp.text
    assert ".temperature-compact-lane-bg {\n  fill:" in resp.text
    assert "temperature-compact-bound" not in resp.text
    assert (
        ".temperature-compact-segment-span {\n"
        "  fill: var(--temperature-anomaly-fill);\n"
        "  stroke: var(--err);"
        in resp.text
    )
    assert ".temperature-compact-segment-span.usecase-status-critical" not in resp.text
    assert ".temperature-compact-window" not in resp.text
    assert ".temperature-compact-now-dot {\n  stroke: var(--accent-strong);" in resp.text
    assert ".temperature-live-windows {\n  display: grid;" in resp.text
    assert ".temperature-live-grid {\n  display: grid;" in resp.text
    assert "grid-auto-rows: max-content;" in resp.text
    assert ".temperature-usecase-realtime {\n  grid-template-columns: minmax(0, 1fr);" in resp.text
    assert ".temperature-usecase-realtime .usecase-metrics {\n  display: none;" in resp.text
    assert ".temperature-stream-description {\n  grid-column: 1 / -1;" in resp.text
    assert "max-height: 420px;" in resp.text
    assert ".temperature-playback-cursor" in resp.text
    assert ".temperature-segment-row.is-active" in resp.text
    assert ".temperature-view-tabs" not in resp.text
    assert ".temperature-reveal-list {\n  display: grid;" in resp.text
    assert ".usecase-card-modes {\n  display: grid;" in resp.text
    assert ".usecase-card-mode.is-selected" in resp.text
    assert ".usecase-card-mode-name" in resp.text
    assert ".usecase-card-mode-detail" not in resp.text
    assert ".usecase-card-default {\n  display: grid;" in resp.text
    assert ".usecase-card-default:focus-visible" in resp.text
    assert "fill: var(--panel-bg);" in resp.text
    assert ".temperature-speed-select" not in resp.text
    assert ".temperature-stream-chip" not in resp.text


def test_info_reports_fake_backend(client):
    resp = client.get("/api/info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["backend"] == "fake"
    assert body["model_id"] == "default"
    assert body["loaded"] is True
    assert body["defaults"]["horizon"] == 6
    assert body["defaults"]["initial_demo"] == "power_real"
    assert body["defaults"]["llm"]["max_new_tokens"] == 180
    assert body["defaults"]["llm"]["temperature"] == 0.2
    assert body["defaults"]["llm"]["top_p"] == 0.9
    assert body["defaults"]["llm"]["top_k"] is None
    assert body["defaults"]["llm"]["repetition_penalty"] == 1.0
    assert body["defaults"]["llm"]["runtime"]["loaded"] is False
    assert body["defaults"]["llm"]["runtime"]["load_error"] is None
    assert body["capabilities"]["quantiles"] is True


def test_app_js_embeds_recent_kepco_power_demo(client):
    resp = client.get("/app.js")
    assert resp.status_code == 200
    assert "daily_kwh_kepco_personal_202604" in resp.text
    assert "2025-01-01,6.99" in resp.text
    assert "2025-12-31,9.66" in resp.text
    assert "2026-03-15,5.66" in resp.text
    assert "2026-04-24,2.78" in resp.text
    assert "12.75" in resp.text
    assert "power_real" in resp.text
    assert "progressiveTierTooltip" in resp.text
    assert "renderPowerTierPositionBar" in resp.text
    assert "power-tier-position" in resp.text
    assert "power-tier-marker-summary" in resp.text
    assert "power-tier-thresholds" in resp.text
    assert "power-usecase-output" in resp.text
    assert "function syncUsecaseOutputPlacement(activeUsecaseId, showUsecaseOutput)" in resp.text
    assert 'activeUsecaseId === "power_tax_forecast" && showUsecaseOutput' in resp.text
    assert "host.appendChild(output)" in resp.text
    assert "anchor.after(output)" in resp.text
    assert 'powerForecastRevealMode: "replay"' in resp.text
    assert "POWER_FORECAST_REPLAY_INTERVAL_MS = 360" in resp.text
    assert "POWER_FORECAST_REPLAY_HOLD_FRAMES = 1" in resp.text
    assert "function syncPowerForecastReplay(chart)" in resp.text
    assert "function powerChartForReplayFrame(chart, visiblePoints)" in resp.text
    assert "function renderPowerForecastRevealControl()" in resp.text
    assert "power-forecast-reveal-segmented" in resp.text
    assert '["replay", "재생"]' in resp.text
    assert "월말 예측 사용량 (GT)" not in resp.text
    assert (
        "const showUsecaseOutput = Boolean(response) || state.isRunningUsecase "
        "|| Boolean(state.occStream);"
    ) in resp.text
    assert "output.hidden = !showUsecaseOutput;" in resp.text
    assert "if (!state.isRunningUsecase) {" in resp.text
    assert "description.replaceChildren();" in resp.text
    assert "power-summary-metrics" in resp.text
    assert "power-kpi-row" in resp.text
    assert "renderPowerTierProjectionPanel(response)" in resp.text
    assert "renderPowerSummaryMetrics(response, powerSummary)" in resp.text
    assert "metric-item-status-${statusClassName}" in resp.text
    assert "metric-item-${keyClass}" in resp.text
    assert "axis_end" in resp.text
    assert "axis-end" in resp.text
    assert 'metric.label === "누진 구간"' in resp.text
    assert 'powerMetricByKey(response, "estimated_bill")' in resp.text
    assert "withPowerRangeTariffPeriod" in resp.text
    assert "function shouldHideUsecaseLowerPanes(usecaseId)" in resp.text
    assert 'return usecaseId === "temperature_anomaly";' in resp.text
    assert (
        'usecaseId === "power_tax_forecast" || usecaseId === "temperature_anomaly"'
        not in resp.text
    )
    assert "function shouldShowLowerPanesReveal(usecaseId)" in resp.text
    assert "function hideUsecaseLowerPanesForRun(usecaseId)" in resp.text
    assert "hideUsecaseLowerPanesForRun(usecase.id);" in resp.text
    assert "state.lowerPanesHidden = true;" in resp.text
    assert (
        "state.activeUsecaseId = usecaseId;\n"
        "  state.lastUsecaseResponse = null;\n"
        "  state.lowerPanesHidden = false;"
    ) in resp.text
    assert (
        "const demo = usecaseDemoConfig(usecase ? usecase.id : \"\");\n"
        "  state.lowerPanesHidden = false;"
    ) in resp.text
    assert "function revealLowerPanes()" in resp.text
    assert "daysInCalendarMonth" in resp.text
    assert "POWER_DEMO_CONTEXT_LENGTH = 150" in resp.text
    assert "POWER_DEMO_CONTEXT_END = 166" in resp.text
    assert (
        "POWER_DEMO_CONTEXT_START = POWER_DEMO_CONTEXT_END - POWER_DEMO_CONTEXT_LENGTH" in resp.text
    )
    assert (
        'initialDemoMode() === "power_real" && activeUsecase()?.id === "power_tax_forecast"'
        in resp.text
    )
    assert "loadUsecaseDemo();" in resp.text
    assert "POWER_DEMO_HORIZON = 15" in resp.text
    assert "POWER_DEMO_TARGET_START = POWER_DEMO_CONTEXT_END - 1" in resp.text
    assert "POWER_DEMO_TARGET_END = POWER_DEMO_CONTEXT_END + POWER_DEMO_HORIZON" in resp.text
    assert "contextStart: POWER_DEMO_CONTEXT_START" in resp.text
    assert "contextEnd: POWER_DEMO_CONTEXT_END" in resp.text
    assert "targetStart: POWER_DEMO_TARGET_START" in resp.text
    assert "targetEnd: POWER_DEMO_TARGET_END" in resp.text
    assert "POWER_INTERVAL_DEFAULT_BAND = \"0.05:0.95\"" in resp.text
    assert "POWER_DEMO_QUANTILES = [0.01, 0.05, 0.1, 0.5, 0.9, 0.95, 0.99]" in resp.text
    assert "quantiles: POWER_DEMO_QUANTILES" in resp.text
    assert "renderPowerIntervalBandSelect(intervalOptions)" in resp.text
    assert "forecastIntervalOptions(response)" in resp.text
    assert "year: 2025" in resp.text
    assert "month: 6" in resp.text
    assert "current_day: 15" in resp.text
    assert "status-badge-tooltip" in resp.text
    assert "node.tabIndex = 0" in resp.text
    assert 'critical: "위험"' in resp.text
    assert 'return "TSFM"' in resp.text
    assert "Chronos" + "-2" not in resp.text
    assert '"usecase-' + 'select"' not in resp.text
    assert '"demo-btn"' not in resp.text
    assert "displayUsecaseKind(usecase.kind)" in resp.text
    assert 'if (kind === "anomaly") return "anomaly detection";' in resp.text
    assert "Forecast ready" in resp.text
    assert "Forecast response invalid" in resp.text
    assert "Array.isArray(state.lastResponse.forecasts)" in resp.text
    assert "state.lastResponse.backend" not in resp.text
    assert "state.lastResponse.model_id" not in resp.text
    assert "state.lastResponse.forecasts || []" not in resp.text


def test_app_js_masks_power_text_until_llm_output(client):
    resp = client.get("/app.js")
    assert resp.status_code == 200
    assert 'USECASE_LLM_PENDING_TEXT = "응답 생성 중입니다."' in resp.text
    assert "function shouldMaskPreLlmUsecaseDescription(response)" in resp.text
    assert 'response?.usecase_id === "power_tax_forecast"' in resp.text
    assert "&& state.isRunningUsecase" in resp.text
    assert "&& !state.usecaseLiveDescription" in resp.text
    assert "&& !usecaseHasLlmResult(response)" in resp.text
    assert "function usecaseDisplayDescription(response)" in resp.text
    assert (
        "renderUsecaseDescription(description, usecaseDisplayDescription(response));"
        in resp.text
    )
    assert 'usecaseLlmStageText(state.lastUsecaseResponse, "Usecase ready")' in resp.text


def test_app_js_unhides_occupancy_ready_preview(client):
    resp = client.get("/app.js")
    assert resp.status_code == 200
    assert "function renderOccupancyReadyState()" in resp.text
    assert "gd.hidden = false;" in resp.text
    assert "function occupancyComboPending" in resp.text
    assert "occupancy-decode-seg" in resp.text
    assert "occupancy-decode-chip" in resp.text
    assert 'const timelineControls = $("occupancy-timeline-controls");' in resp.text
    assert "const timelineHost = timelineControls || host;" in resp.text
    assert "timelineHost.appendChild(decodeWrap);" in resp.text
    assert "timelineHost.appendChild(opts);" in resp.text
    assert 'const body = $("occupancy-timeline-body");' in resp.text
    assert 'const bodyEl = $("occupancy-timeline-body");' in resp.text
    assert "host.insertBefore(pbRow, host.firstChild);" in resp.text
    assert "const lab = code === 2" in resp.text
    assert ': "\\ubb38\\uc5f4\\ub9bc";' in resp.text  # strip GT label: plain door-open
    assert "usecase-description-note-label" in resp.text
    assert "function appendUsecaseDescriptionLine" in resp.text
    assert 'const marker = "[참고]";' in resp.text
    assert 'const gE = $("occ-follow-event-gt"); if (gE) gE.replaceChildren();' in resp.text
    assert "lastAxisRangeKey: null" in resp.text
    assert "const axisRangeChanged = rangeKey !== pb.lastAxisRangeKey;" in resp.text
    assert "if (axisRangeChanged) {" in resp.text
    assert 'occupancyPlaybackState().lastAxisRangeKey = null;' in resp.text
    assert (
        "const deviceCapability = (arg && arg.deviceCapability) || cache.device_capability || {};"
    ) in resp.text
    assert (
        "const range = U.sensorRowRange ? U.sensorRowRange(col, deviceCapability[dev]) : null;"
    ) in resp.text
    assert "pb.followSensorRows.push({ col, path, fill, vmin, vmax });" in resp.text
    assert "point 비교" not in resp.text


def test_power_usecase_summary_kpi_layout_css(client):
    resp = client.get("/app.css")
    assert resp.status_code == 200
    assert "repeat(auto-fit, minmax(min(100%, 250px), 1fr))" in resp.text
    assert "overflow-wrap: anywhere;" in resp.text
    assert '"usecaseOutput usecaseOutput"' in resp.text
    assert ".usecase-output-pane" in resp.text
    assert "grid-area: usecaseOutput;" in resp.text
    assert 'grid-template-areas: "summary detail"' in resp.text
    assert ".power-usecase-output .usecase-metrics" in resp.text
    assert "display: none;" in resp.text
    assert ".power-summary-metrics" in resp.text
    assert ".power-chart-controls" in resp.text
    assert ".power-interval-select" in resp.text
    assert ".power-forecast-reveal-segmented" in resp.text
    assert ".power-forecast-reveal-input" in resp.text
    assert ".power-forecast-reveal-chip" in resp.text
    assert ".power-cumulative-graph.is-replaying" in resp.text
    assert ".power-kpi-row" in resp.text
    assert ".power-kpi-value" in resp.text
    assert ".power-tier-panel" in resp.text
    assert ".power-tier-projected-value" in resp.text
    assert ".usecase-status-critical" in resp.text
    assert "height: fit-content;" in resp.text
    assert ".temperature-summary-rows" in resp.text
    assert "align-content: start;" in resp.text
    assert ".controls-collapse-summary" in resp.text
    assert ".lower-panes-reveal" in resp.text
    assert ".lower-panes-reveal-btn" in resp.text
    assert ".pane-toggle" not in resp.text
    assert ".usecase-description-line.note" in resp.text
    assert ".usecase-description-note-label" in resp.text
    assert ".occupancy-decode-seg" in resp.text
    assert ".occupancy-decode-chip" in resp.text
    assert ".occupancy-decode-badge" not in resp.text
    assert ".occupancy-timeline-body" in resp.text
    assert ".occupancy-timeline-controls" in resp.text
    assert ".occupancy-timeline-controls > .occupancy-decode-seg" in resp.text
    assert ".occ-spark-gt .occ-gt-occupied" in resp.text
    assert ".occ-spark-gt .occ-gt-ok" not in resp.text
    assert ".occ-spark-gt .occ-gt-bad" not in resp.text
    assert 'content: "Open";' in resp.text
    assert 'content: "Close";' in resp.text
    assert "#selection-hint" in resp.text
    assert ".status.warn" in resp.text


def test_app_js_embeds_temperature_demo_sources(client):
    resp = client.get("/app.js")
    assert resp.status_code == 200
    assert "SYNTHETIC_TEMPERATURE_DEMO_SOURCE_ID" in resp.text
    assert "synthetic_temperature_demo" in resp.text
    assert "solo-w1w2-2026-04-19_11-00-00-tempanom" in resp.text
    assert "chunks/synth_csv2_2026-04-13__2026-04-19.json" in resp.text
    assert "window_open" in resp.text
    assert "window_closed" in resp.text
    assert "temperature-spike-csv-2026-04-20__2026-04-26" in resp.text
    assert "temperature_spike_csv_demo" in resp.text
    assert "temperature_spike_20260420_20260426.csv" in resp.text
    assert "temperature_tmp_1_csv_demo" in resp.text
    assert "temp_case1" in resp.text
    assert "temp_case2" in resp.text
    assert "TEMPERATURE_SPIKE_CSV_DEMO_ROWS" in resp.text
    assert "parseTemperatureSpikeCsvDemoRows" in resp.text
    assert "buildTemperatureSpikeCsvDemo" in resp.text
    assert "temperature_spike_start" not in resp.text
    assert "급격한 온도 상승" not in resp.text
    assert "events: []," in resp.text
    assert "임시 CSV 원본에서 빈 줄을 제거하고 timestamp를 초 단위 ISO 형식으로 정규화" in resp.text
    assert "temperature_living" in resp.text
    assert "TEMPERATURE_SPIKE_CSV_SERIES_NAME = \"temp_case1\"" in resp.text
    assert "function temperatureContextWithoutInputEvents" in resp.text
    assert "next.events = [];" in resp.text
    assert (
        "function realtimeTemperatureModelOptions(context = defaultRealtimeTemperatureContext())"
        in resp.text
    )
    assert "function applyTemperatureRealtimeDefaults()" in resp.text
    assert "applyTemperatureRealtimeDefaults();" in resp.text
    assert "resetTemperaturePlayback();" in resp.text
    assert "selectedTemperatureAnomalyView() === \"realtime\"" in resp.text
    assert "enabled: false" in resp.text
    assert "enabled: true" in resp.text
    assert "enabled: options.enabled === true" in resp.text
    assert "modelOptions: realtimeTemperatureModelOptions(" in resp.text
    assert "const occupancyTemperature1Demo = window.TSFMOccupancyTemperature1Demo;" in resp.text
    assert "const occupancyProbabilityDemo = window.TSFMOccupancyProbabilityDemo;" in resp.text
    assert (
        "const temperatureOccupancyProbabilityDemo = "
        "window.TSFMTemperatureOccupancyProbabilityDemo;"
    ) in resp.text
    assert "const temperatureTmp1Demo = window.TSFMTemperatureTmp1Demo;" in resp.text
    assert "function temperatureTmp1DemoDefinition(options = {})" in resp.text
    assert "function temperatureTmp1DemoContext()" in resp.text
    assert "function temperatureTmp1DemoIsUsable()" in resp.text
    assert "const tmp1Temperature = temperatureTmp1DemoDefinition({ enabled: true });" in resp.text
    assert "function defaultTemperatureAnomalyDemoContext()" in resp.text
    assert "temperatureTmp1DemoContext()" in resp.text
    assert "function occupancyTemperature1DemoDefinition(options = {})" in resp.text
    assert "const occupancyTemperature = occupancyTemperature1DemoDefinition" not in resp.text
    assert "function occupancyTemperature1DemoContext()" in resp.text
    assert "function temperatureSpikeCsvDemoContext()" in resp.text
    assert "function occupancyProbabilityTargetSummary" in resp.text
    assert "function nearestOccupancyProbabilityIndexByTimestamp(" in resp.text
    assert "function temperatureOccupancyProbabilityDemoForGrid()" in resp.text
    assert "    : occupancyProbabilityDemo;" not in resp.text
    assert "    : null;" in resp.text
    assert "occupancyProbabilityTimestampMsCache = null;" in resp.text
    assert "function occupancyProbabilityAtPoint(point" in resp.text
    assert "paired_occupancy_probability" in resp.text
    assert "OCCUPANCY_PROBABILITY_DEMO_SOURCE_ID" in resp.text
    assert "TEMPERATURE_OCCUPANCY_PROBABILITY_SOURCE_ID" in resp.text
    assert "occupancy_probability_tmp_csv_temperature_grid" in resp.text
    assert "OCCUPANCY_SENSORS_ENDPOINT" in resp.text
    assert "OCCUPANCY_TEMPERATURE_1_SERIES_NAME" in resp.text
    assert "timestampUnixToIsoSecond" not in resp.text
    assert "occupancyTemperatureSeriesFromSensors" not in resp.text
    assert "loadOccupancyTemperature1DemoSeries" not in resp.text
    assert "upsertUsecaseDemoSeries" in resp.text
    assert "temperatureDemoLoadToken" not in resp.text
    assert "TEMPERATURE_ANOMALY_DEFAULT_MARGIN_C = 0.3" in resp.text
    assert "parseNonNegativeNumber" in resp.text
    assert "min_breach_c" in resp.text
    assert "RAW_JSON_INLINE_CHAR_LIMIT" not in resp.text
    assert "Large JSON payload omitted from live view." not in resp.text
    assert "rawJsonDisplayText" not in resp.text
    assert "renderResultMeta" in resp.text
    assert "Forecast response invalid · raw JSON shown" not in resp.text
    assert "renderUsecaseStreamSnapshot" in resp.text
    assert 'title.textContent = "이상온도 구간";\n  head.appendChild(title);' in resp.text
    assert (
        'head.append(title, renderStatusBadge("event-severity", response.status, '
        'responseStatusReason(response)));'
    ) not in resp.text
    assert (
        "sourceId: occupancyTemperature1Demo.sourceId || OCCUPANCY_TEMPERATURE_1_SOURCE_ID"
    ) in resp.text
    assert "token !== state.temperatureDemoLoadToken" not in resp.text
    assert "setDefaultTemperatureTargetRangeForSeries" in resp.text
    assert "/api/usecases/occupancy_classification/sensors" in resp.text
    assert (
        "name: occupancyTemperature1Demo.name || OCCUPANCY_TEMPERATURE_1_SERIES_NAME"
    ) in resp.text
    assert "enabled: false" in resp.text
    assert "enforceTemperatureAnomalySingleSelection" in resp.text
    assert "temperature-anomaly-series" in resp.text
    assert "const chartSeries = anomalyMode ? selectedSeries() : state.series;" in resp.text
    assert "anomalyMode ? inputChartXAxisForSeries(chartSeries) : { title: \"\" }" in resp.text
    assert "autorange: false" in resp.text
    assert "buildInputContextTraces(traceSeries, anomalyMode ? null : context)" in resp.text
    assert "rangeAxisBounds(chartSeries, targetContext)" in resp.text
    assert "2026-04-20T14:58:08" in resp.text
    assert "2026-04-26T23:52:32" in resp.text
    assert "contextMode: \"range\"" in resp.text
    assert "TEMPERATURE_DEMO_CONTEXT_LENGTH = 512" in resp.text
    assert "OCCUPANCY_TEMPERATURE_1_CONTEXT_LENGTH = TEMPERATURE_DEMO_CONTEXT_LENGTH" in resp.text
    assert "OCCUPANCY_TEMPERATURE_1_TARGET_START = 1340" in resp.text
    assert "OCCUPANCY_TEMPERATURE_1_TARGET_END = 1548" in resp.text
    assert "OCCUPANCY_TEMPERATURE_1_TARGET_HORIZON =" in resp.text
    assert "OCCUPANCY_TEMPERATURE_1_CONTEXT_START =" in resp.text
    assert "defaultRealtimeTemperatureContext" in resp.text
    assert "contextStart: TEMPERATURE_SPIKE_CSV_DEMO_CONTEXT_START" in resp.text
    assert "targetStart: TEMPERATURE_SPIKE_CSV_DEMO_TARGET_START" in resp.text
    assert "defaultTemperatureTargetRangeForSeries" in resp.text
    assert "isOccupancyTemperature1Series" in resp.text
    assert "isTemperatureSpikeCsvSeries" in resp.text
    assert "isTemperatureTmp1CsvSeries" in resp.text
    assert "isTemperatureSpikeResolutionSeries" in resp.text
    assert "defaultTemperatureAnomalyContextLength" in resp.text
    assert "anomalyContextSizeTouched: false" in resp.text
    assert "return TEMPERATURE_ANOMALY_DEMO_CONTEXT_SIZE" in resp.text
    assert "return TEMPERATURE_SPIKE_CSV_DEMO_CONTEXT_SIZE" in resp.text
    assert "!state.anomalyContextSizeTouched" in resp.text
    assert "state.anomalyContextSizeTouched = true" in resp.text
    assert "state.anomalyContextSizeTouched = false" in resp.text
    assert "minTargetStartForUsecase" in resp.text
    assert "preferSeriesDefault" in resp.text
    assert "inputChartPreviewSeriesForAnomaly" in resp.text
    assert "traceSeries = anomalyMode" in resp.text
    assert "inputChartPreviewSeriesForAnomaly(chartSeries) : chartSeries" in resp.text
    assert "inputChartAxisRangeIndex" in resp.text
    assert "TEMPERATURE_DEMO_CONTEXT_START = 280" in resp.text
    assert "TEMPERATURE_DEMO_CONTEXT_END = 473" in resp.text
    assert "TEMPERATURE_DEMO_TARGET_START = TEMPERATURE_DEMO_CONTEXT_END" in resp.text
    assert "TEMPERATURE_SPIKE_CSV_DEMO_CONTEXT_LENGTH = 479" in resp.text
    assert "TEMPERATURE_SPIKE_CSV_DEMO_CONTEXT_START = 0" in resp.text
    assert "TEMPERATURE_SPIKE_CSV_DEMO_DEFAULT_CONTEXT_SIZE = 320" in resp.text
    assert "TEMPERATURE_SPIKE_CSV_DEMO_TARGET_HORIZON = 281" in resp.text
    assert (
        "TEMPERATURE_SPIKE_CSV_DEMO_CONTEXT_END = "
        "TEMPERATURE_SPIKE_CSV_DEMO_CONTEXT_LENGTH"
    ) in resp.text
    assert (
        "TEMPERATURE_SPIKE_CSV_DEMO_TARGET_START = "
        "TEMPERATURE_SPIKE_CSV_DEMO_CONTEXT_END"
    ) in resp.text
    assert (
        "TEMPERATURE_SPIKE_CSV_DEMO_TARGET_END = "
        "TEMPERATURE_SPIKE_CSV_DEMO_TARGET_START"
    ) in resp.text
    assert "context_points: TEMPERATURE_SPIKE_CSV_DEMO_DEFAULT_CONTEXT_SIZE" in resp.text
    assert "contextEnd: TEMPERATURE_SPIKE_CSV_DEMO_CONTEXT_END" in resp.text
    assert "targetStart: TEMPERATURE_SPIKE_CSV_DEMO_TARGET_START" in resp.text
    assert "targetEnd: TEMPERATURE_SPIKE_CSV_DEMO_TARGET_END" in resp.text
    assert "temperatureContext: cloneTemperatureContext(definition.temperatureContext)" in resp.text
    assert "resolveTemperatureContextForTarget(target, existingContext)" in resp.text
    assert "applyTemperatureContextForSeries" in resp.text
    assert "quantiles: [0.01, 0.5, 0.99]" in resp.text
    assert "tmp.csv" not in resp.text
    assert "normalTemperatureBaseline" in resp.text
    assert "temperature_bed1" not in resp.text
    assert "syntheticBedTemperature" not in resp.text
    assert "sliding_context_quantile_band" in resp.text
    assert "이상 구간 --" in resp.text
    assert "월말 계산 --" in resp.text
    assert "월말 ${formatKwh(usage.projected_month_kwh)}" in resp.text
    assert "temperatureSegmentObservedRange" in resp.text
    assert "function temperatureBandLegendLabel(assessment)" in resp.text
    assert "예측 범위" in resp.text
    assert "temperatureBandLabel(assessment, { includeQuantiles: true })" in resp.text
    assert "forecast_progress" in resp.text
    assert "이상 탐지 진행 중" in resp.text
    assert "temperatureSegmentDeviationText" in resp.text
    assert "기준보다 ${formatTemperatureValue" in resp.text
    assert "이탈 배율 ${formatTooltipNumber(segment.max_breach_score" not in resp.text
    assert "eventTitleText" in resp.text
    assert "입력 이벤트" in resp.text
    assert "이벤트" in resp.text
    assert "이벤트 내용" not in resp.text
    assert "이벤트 종류" not in resp.text
    assert "TEMPERATURE_EVENT_PRESETS" in resp.text
    assert "temperature-event-preset-list" in resp.text
    assert "cooling_on" in resp.text
    assert "refrigerator_event" in resp.text
    assert "sensor_moved" in resp.text
    assert "temperatureEventDisplayText" in resp.text
    assert "description.includes(label)" in resp.text
    assert "parseTemperatureEventRowOriginal" in resp.text
    assert "if (!eventText) return null;" in resp.text
    assert "syncModelOptionsFromTemperatureEvents" in resp.text
    assert "refreshAfterTemperatureEventChange" in resp.text
    sync_start = resp.text.index("function syncModelOptionsFromTemperatureEvents()")
    sync_end = resp.text.index("function refreshAfterTemperatureEventChange()", sync_start)
    sync_body = resp.text[sync_start:sync_end]
    assert "refreshAfterControlChange" not in sync_body
    assert "syncTargetRangeToContextChange" not in sync_body
    assert "clampTargetRangeToSelectedLength" not in sync_body
    assert "defaultTemperatureInputEvent" in resp.text
    assert "buildTemperatureAnomalyUsecaseRequest" in resp.text
    assert "/api/usecases/temperature_anomaly/infer" in resp.text
    assert "?llm=false" in resp.text
    assert "await runSelectedUsecase({ llm: false })" in resp.text
    assert 'requestQuery = options.llm === false ? "?llm=false" : ""' in resp.text
    assert "const initialLlm = options.llm !== false" in resp.text
    assert 'usecase.id === "temperature_anomaly"' in resp.text
    assert 'selectedTemperatureAnomalyView() === "realtime"' in resp.text
    assert "runUsecaseWithStream(usecase.id, body, { llm: initialLlm })" in resp.text
    assert "Anomaly Detection" in resp.text
    assert "Run Detection" in resp.text
    assert "runPrimaryAction" in resp.text
    assert "prepareResultChartContainer" in resp.text
    assert "resultRenderMode" in resp.text
    assert "temperature-panel" in resp.text
    assert "forecast-chart" in resp.text
    assert "OPTIONAL_LLM_STREAM_IDLE_TIMEOUT_MS = 30000" in resp.text
    assert "usecase done · LLM timeout" in resp.text
    assert "controller.abort()" in resp.text
    assert 'response.usecase_id === "temperature_anomaly"' in resp.text
    assert 'document.querySelectorAll(".temperature-narrative-description")' in resp.text
    assert '$("forecast-btn").addEventListener("click", runPrimaryAction)' in resp.text
    assert 'usecaseResponse?.usecase_id === "temperature_anomaly"' in resp.text
    assert "renderTemperatureAnomalyPanel(usecaseResponse)" in resp.text
    assert "TSFMTemperatureAnomalyPlayback" in resp.text
    assert "TEMPERATURE_PLAYBACK_MS_PER_POINT = 620" in resp.text
    assert "/api/usecases/temperature_anomaly/segment-description" in resp.text
    assert "/api/usecases/temperature_anomaly/segment-description/stream" in resp.text
    assert "function temperatureSegmentFallbackEnabled()" in resp.text
    assert "fallback_enabled: temperatureSegmentFallbackEnabled()" in resp.text
    assert '$("temperature-segment-fallback-field").hidden = !anomaly;' in resp.text
    assert '"temperature-segment-fallback-enabled",' in resp.text
    assert "abortTemperatureSegmentStreams" in resp.text
    assert "segmentStreamControllers: new Set()" in resp.text
    assert "function scheduleTemperaturePlaybackTick" in resp.text
    assert 'resumeAfterSegmentDescriptionKey: ""' in resp.text
    assert "function temperatureSegmentDescriptionKey(trigger)" in resp.text
    assert "function resumeTemperaturePlaybackAfterSegmentDescription(key)" in resp.text
    assert "resumeTemperaturePlaybackAfterSegmentDescription(key);" in resp.text
    assert (
        "pb.resumeAfterSegmentDescriptionKey = "
        "temperatureSegmentDescriptionKey(transition.trigger);"
        in resp.text
    )
    assert 'pb.resumeAfterSegmentDescriptionKey = "";' in resp.text
    assert "segment_llm_delta" in resp.text
    assert "segment_llm_done" in resp.text
    assert "temperatureContext: null" in resp.text
    assert "pb.temperatureContext = response?.raw?.temperature_context || null;" in resp.text
    assert "occupancy_context: occupancyContext" in resp.text
    assert "renderTemperatureAnomalyPanel(response, { playback: true })" in resp.text
    assert "renderTemperatureRealtimePane" in resp.text
    assert "const isRealtimePlayback =" in resp.text
    assert (
        'options.playback === true && selectedTemperatureAnomalyView() === "realtime";'
        in resp.text
    )
    assert "if (!isRealtimePlayback) {" in resp.text
    assert "appendTemperatureSummaryContent" in resp.text
    assert "TEMPERATURE_SEGMENT_MODE_VISIBLE = false" in resp.text
    assert "TEMPERATURE_DEFAULT_ANOMALY_VIEW = TEMPERATURE_SEGMENT_MODE_VISIBLE" in resp.text
    assert "temperatureAnomalyView: TEMPERATURE_DEFAULT_ANOMALY_VIEW" in resp.text
    assert "temperature-usecase-realtime" in resp.text
    assert "temperature-realtime-surface" in resp.text
    assert "temperature-live-card" in resp.text
    assert "temperature-live-chart" in resp.text
    assert resp.text.index("main.append(head, windows);") < resp.text.index(
        "main.appendChild(chart);"
    )
    assert resp.text.index("main.appendChild(chart);") < resp.text.index(
        "main.appendChild(renderTemperaturePlaybackControls());"
    )
    assert "temperature-anomaly-graph-compact" in resp.text
    assert "renderTemperatureCompactPlaybackGraph" in resp.text
    assert "TEMPERATURE_COMPACT_AXIS_LEFT = 11" in resp.text
    assert "TEMPERATURE_COMPACT_VIEWBOX = { width: 100, height: 38 }" in resp.text
    assert (
        "viewBox: `0 0 ${TEMPERATURE_COMPACT_VIEWBOX.width} "
        "${TEMPERATURE_COMPACT_VIEWBOX.height}`"
    ) in resp.text
    assert "TEMPERATURE_COMPACT_NOW_X = 93" in resp.text
    assert "left: TEMPERATURE_COMPACT_AXIS_LEFT," in resp.text
    assert "width: TEMPERATURE_COMPACT_NOW_X - TEMPERATURE_COMPACT_AXIS_LEFT" in resp.text
    assert (
        "top: 6,\n  width: TEMPERATURE_COMPACT_NOW_X - TEMPERATURE_COMPACT_AXIS_LEFT,\n"
        "  height: 22,"
    ) in resp.text
    assert "valueMin: min," in resp.text
    assert "valueMax: max," in resp.text
    assert "appendTemperatureCompactAxisLabels(svg, chart, box);" in resp.text
    assert "function appendOccupancyCompactAxisLabels" not in resp.text
    assert "appendOccupancyCompactAxisLabels(svg, box);" not in resp.text
    assert "temperatureCompactVisibleWindow" in resp.text
    assert "function temperatureSegmentBoundaryLabel" in resp.text
    assert "temperaturePlaybackSegmentPayload(segment, phase = \"end\", frame = null)" in resp.text
    assert (
        "payload.time_range = temperatureSegmentBoundaryLabel(segment, phase, frame);"
        in resp.text
    )
    assert "function temperatureSegmentOccupancyContext(segment, phase = \"end\")" in resp.text
    assert "occupancyProbabilityTargetSummary(startIndex, endIndex + 1)" in resp.text
    assert (
        "const occupancyContext = "
        "temperatureSegmentOccupancyContext(trigger.segment, trigger.phase);"
        in resp.text
    )
    assert "pb.temperatureContext?.paired_occupancy_probability || null" not in resp.text
    assert (
        "const revealed = pb.segments.filter((segment) => frame.index > segment.endIndex);"
        in resp.text
    )
    assert "temperature-compact-flow-spark" in resp.text
    assert "temperature-compact-axis-label-y" in resp.text
    assert "temperature-compact-flow-current" in resp.text
    assert "temperature-compact-now-dot" in resp.text
    assert "temperature-compact-segment-span" in resp.text
    assert "renderTemperatureCompactLegend" in resp.text
    assert "root.append(head, renderTemperatureCompactLegend([" in resp.text
    assert "예측 범위" in resp.text
    assert "재실 확률" in resp.text
    assert "정답 재실" not in resp.text
    assert "renderTemperatureOccupancyProbabilityGraph" in resp.text
    assert "updateTemperatureOccupancyGraphFrame" in resp.text
    assert "temperature-occupancy-graph" in resp.text
    assert "temperature-occupancy-prob-path" in resp.text
    assert "temperature-occupancy-gt-span" in resp.text
    assert "temperature-occupancy-event-tick" not in resp.text
    assert "temperature-occupancy-event-layer" not in resp.text
    assert "temperature-occupancy-now-dot" not in resp.text
    assert "temperature-compact-window" not in resp.text
    assert 'viewBox: "0 0 100 30"' not in resp.text
    assert 'viewBox: "0 0 100 18"' not in resp.text
    assert 'viewBox: "0 0 360 116"' not in resp.text
    assert '["실측 온도", 24]' not in resp.text
    assert '["정상 범위", 42]' not in resp.text
    assert "renderUsecaseCardModes" in resp.text
    assert "usecase-card-with-modes" in resp.text
    assert "usecase-card-default" in resp.text
    assert "selectTemperatureAnomalyDefault(usecase)" in resp.text
    assert 'setTemperatureAnomalyView("realtime"' in resp.text
    assert "const previous = selectedTemperatureAnomalyView();" in resp.text
    assert "previous !== selected" in resp.text
    assert "options.reloadDemo !== false" in resp.text
    assert "loadUsecaseDemo();" in resp.text
    assert 'item.setAttribute("aria-pressed"' in resp.text
    assert (
        'if (usecase?.id !== "temperature_anomaly" || !TEMPERATURE_SEGMENT_MODE_VISIBLE) '
        "return null;"
    ) in resp.text
    assert "setTemperatureAnomalyView(view" in resp.text
    assert "구간 탐지" in resp.text
    assert "실시간 탐지" in resp.text
    assert "전체 구간 요약" not in resp.text
    assert "usecase-card-mode-detail" not in resp.text
    assert "temperature-view-tab" not in resp.text
    assert "renderTemperaturePlaybackTabs" not in resp.text
    assert "temperature-reveal-list" in resp.text
    assert "transitionForFrame" in resp.text
    assert "temperature-speed-select" not in resp.text
    assert "TEMPERATURE_PLAYBACK_SPEEDS" not in resp.text
    assert "withTemperatureActualWindow" not in resp.text
    assert "actual_window" in resp.text
    assert "source_series" not in resp.text
    assert "clearDemoVentilationScenarioTag" not in resp.text
    assert "temperatureEventsSuggestVentilation" not in resp.text
    assert "scenario_tag" not in resp.text
    assert "Relation" not in resp.text
    assert "relation:" not in resp.text
    assert '"relation"' not in resp.text
    assert "전체 탐지 점수" not in resp.text
    assert "detectionScoreTooltip" not in resp.text
    assert "탐지 점수 계산" not in resp.text
    assert "temperature-segment-list" in resp.text
    assert "temperatureInputEventTimelineItems" in resp.text
    assert "appendTemperatureInputEventLane" in resp.text
    assert "temperature-input-event-lane-bg" in resp.text
    assert "temperature-input-event-caption" in resp.text
    assert '"이상온도 탐지 구간과 입력 이벤트 타임라인 그래프"' in resp.text
    assert "renderTemperatureSummaryPanel" in resp.text
    assert "renderTemperatureNarrativePanel" in resp.text
    assert "temperature-summary-panel" in resp.text
    assert "temperature-narrative-panel" in resp.text
    assert "temperatureDetectedEvents.forEach" in resp.text
    assert "temperature-input-events-panel" not in resp.text
    assert "renderTemperatureInputEventsPanel" not in resp.text
    assert 'label: "required series"' not in resp.text
    assert "usecase.required_series.forEach" not in resp.text
    assert "activateUsecase(usecase.id, { loadDemo: true })" in resp.text
    assert "Canonical authored reasoning text is not used" in resp.text


def test_temperature_demo_sources_full_occupancy_temperature_1(client):
    from datetime import datetime, timezone

    resp = client.get("/api/usecases/occupancy_classification/sensors")
    assert resp.status_code == 200
    columns = resp.json()["columns"]
    values = columns["temperature_1"]
    timestamps = columns["timestamp_unix"]
    assert len(values) == len(timestamps) == 1849
    assert values[0] == 25.02
    assert values[-1] == 25.64
    assert values[1340] == 24.71
    assert values[1454] == 30.05
    assert values[1547] == 25.15
    assert datetime.fromtimestamp(float(timestamps[0]), timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S"
    ) == "2026-04-20T15:14:50"
    assert datetime.fromtimestamp(float(timestamps[1340]), timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S"
    ) == "2026-04-25T04:19:50"
    assert datetime.fromtimestamp(float(timestamps[1547]), timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S"
    ) == "2026-04-25T20:59:50"
    assert datetime.fromtimestamp(float(timestamps[-1]), timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S"
    ) == "2026-04-26T21:21:41"

    static_resp = client.get("/occupancy_temperature_1_demo.js")
    assert static_resp.status_code == 200
    assert "window.TSFMOccupancyTemperature1Demo" in static_resp.text
    assert 'sourceId: "occupancy_temperature_1_demo"' in static_resp.text
    assert 'name: "temperature_1"' in static_resp.text
    assert 'endpoint: "/api/usecases/occupancy_classification/sensors"' in static_resp.text
    values_match = re.search(
        r"values: \[\n(?P<body>.*?)\n  \],\n  timestamps:",
        static_resp.text,
        re.S,
    )
    timestamps_match = re.search(r"timestamps: \[\n(?P<body>.*?)\n  \]", static_resp.text, re.S)
    assert values_match is not None
    assert timestamps_match is not None
    static_values = [
        float(item)
        for item in re.findall(r"-?\d+(?:\.\d+)?", values_match.group("body"))
    ]
    static_timestamps = re.findall(r'"(2026-[^"]+)"', timestamps_match.group("body"))
    assert len(static_values) == len(static_timestamps) == 1849
    assert static_values[0] == 25.02
    assert static_values[-1] == 25.64
    assert static_values[1340] == 24.71
    assert static_values[1454] == 30.05
    assert static_values[1547] == 25.15
    assert static_timestamps[0] == "2026-04-20T15:14:50"
    assert static_timestamps[1340] == "2026-04-25T04:19:50"
    assert static_timestamps[1547] == "2026-04-25T20:59:50"
    assert static_timestamps[-1] == "2026-04-26T21:21:41"


def test_temperature_tmp_1_demo_fixture_matches_spike_resolution(client):
    static_resp = client.get("/temperature_tmp_1_demo.js")
    assert static_resp.status_code == 200
    assert "window.TSFMTemperatureTmp1Demo" in static_resp.text
    assert 'schemaVersion: "temperature_tmp_1_demo.v1"' in static_resp.text
    assert 'sourceId: "temperature_tmp_1_csv_demo"' in static_resp.text
    assert 'name: "temp_case2"' in static_resp.text
    assert 'file: "tmp_1.csv"' in static_resp.text
    assert 'originalPointCount: 911' in static_resp.text
    assert 'interpolatedPointCount: 906' in static_resp.text
    assert 'interpolation: "linear_to_temperature_spike_csv_timestamps"' in static_resp.text
    assert 'edgePolicy: "clamp"' in static_resp.text
    assert 'targetSourceId: "temperature_spike_csv_demo"' in static_resp.text

    values_match = re.search(
        r"values: \[\n(?P<body>.*?)\n  \],\n  timestamps:",
        static_resp.text,
        re.S,
    )
    timestamps_match = re.search(r"timestamps: \[\n(?P<body>.*?)\n  \]", static_resp.text, re.S)
    assert values_match is not None
    assert timestamps_match is not None
    static_values = [
        float(item)
        for item in re.findall(r"-?\d+(?:\.\d+)?", values_match.group("body"))
    ]
    static_timestamps = re.findall(r'"(2026-[^"]+)"', timestamps_match.group("body"))

    assert len(static_values) == len(static_timestamps) == 906
    assert static_timestamps[0] == "2026-04-20T14:58:08"
    assert static_timestamps[159] == "2026-04-21T17:42:57"
    assert static_timestamps[479] == "2026-04-24T00:13:00"
    assert static_timestamps[512] == "2026-04-24T05:46:04"
    assert static_timestamps[569] == "2026-04-24T15:21:22"
    assert static_timestamps[759] == "2026-04-25T23:18:59"
    assert static_timestamps[-1] == "2026-04-26T23:52:32"
    assert static_values[0] == 25.19
    assert static_values[512] == 24.09
    assert static_values[569] == 33.0
    assert static_values[-1] == 26.44
    assert min(static_values) == 22.77
    assert max(static_values) == 33.0


def test_temperature_occupancy_probability_demo_matches_temperature_resolution(client):
    static_resp = client.get("/temperature_occupancy_probability_demo.js")
    assert static_resp.status_code == 200
    assert "window.TSFMTemperatureOccupancyProbabilityDemo" in static_resp.text
    assert 'schemaVersion: "temperature_occupancy_probability_demo.v1"' in static_resp.text
    assert 'sourceId: "occupancy_probability_tmp_csv_temperature_grid"' in static_resp.text
    assert '"temperature_spike_csv_demo"' in static_resp.text
    assert '"temperature_tmp_1_csv_demo"' in static_resp.text
    assert 'originalPointCount: 1849' in static_resp.text
    assert 'resampledPointCount: 906' in static_resp.text
    assert 'interpolation: "linear_to_temperature_spike_csv_timestamps"' in static_resp.text
    assert 'categoricalPolicy: "nearest"' in static_resp.text
    assert (
        'eventPolicy: "nearest_temperature_timestamp_with_original_event_metadata"'
        in static_resp.text
    )
    assert 'edgePolicy: "clamp"' in static_resp.text

    def list_body(key: str) -> str:
        match = re.search(rf"{key}: \[\n(?P<body>.*?)\n  \]", static_resp.text, re.S)
        assert match is not None
        return match.group("body")

    timestamps = re.findall(r'"(2026-[^"]+)"', list_body("timestamps"))
    probabilities = [
        float(item)
        for item in re.findall(r"-?\d+(?:\.\d+)?", list_body("pOccupy"))
    ]
    y_state = [int(item) for item in re.findall(r"\b\d+\b", list_body("yState"))]
    door_events = [
        int(item)
        for item in re.findall(r"\b\d+\b", list_body("doorEventExists"))
    ]

    assert len(timestamps) == len(probabilities) == len(y_state) == len(door_events) == 906
    assert timestamps[0] == "2026-04-20T14:58:08"
    assert timestamps[512] == "2026-04-24T05:46:04"
    assert timestamps[569] == "2026-04-24T15:21:22"
    assert timestamps[-1] == "2026-04-26T23:52:32"
    assert probabilities[0] == 0.8863
    assert probabilities[512] == 0.9461
    assert probabilities[569] == 0.0078
    assert probabilities[-1] == 0.8667
    assert min(probabilities) == 0.0039
    assert max(probabilities) == 0.9961
    assert sum(door_events) == 40
    assert 'Object.freeze({"source_index":0,"target_index":2' in static_resp.text
    assert 'Object.freeze({"source_index":1848,"target_index":890' in static_resp.text


def test_occupancy_probability_demo_fixture_pairs_with_temperature_1(client):
    static_resp = client.get("/occupancy_probability_demo.js")
    assert static_resp.status_code == 200
    assert "window.TSFMOccupancyProbabilityDemo" in static_resp.text
    assert 'sourceId: "occupancy_probability_tmp_csv"' in static_resp.text
    assert 'pairedTemperatureSourceId: "occupancy_temperature_1_demo"' in static_resp.text
    assert '"file": "tmp.csv"' in static_resp.text

    def list_body(key: str) -> str:
        match = re.search(rf"{key}: \[\n(?P<body>.*?)\n  \]", static_resp.text, re.S)
        assert match is not None
        return match.group("body")

    timestamps = re.findall(r'"(2026-[^"]+)"', list_body("timestamps"))
    probabilities = [
        float(item)
        for item in re.findall(r"-?\d+(?:\.\d+)?", list_body("pOccupy"))
    ]
    y_state = [int(item) for item in re.findall(r"\b\d+\b", list_body("yState"))]
    door_events = [
        int(item)
        for item in re.findall(r"\b\d+\b", list_body("doorEventExists"))
    ]

    assert len(timestamps) == len(probabilities) == len(y_state) == len(door_events) == 1849
    assert timestamps[0] == "2026-04-20T15:14:50"
    assert timestamps[1340] == "2026-04-25T04:19:50"
    assert timestamps[1547] == "2026-04-25T20:59:50"
    assert timestamps[-1] == "2026-04-26T21:21:41"
    assert probabilities[0] == 0.8863
    assert probabilities[1340] == 0.9098
    assert probabilities[1454] == 0.9412
    assert probabilities[1468] == 0.4157
    assert probabilities[1480] == 0.9922
    assert probabilities[1487] == 0.4275
    assert probabilities[1513] == 0.9882
    assert probabilities[1547] == 0.9686
    assert y_state[1468] == 0
    assert y_state[1480] == 1
    assert door_events[1468] == 1
    assert door_events[1480] == 1


def test_temperature_usecase_reference_layout_css(client):
    resp = client.get("/app.css")
    assert resp.status_code == 200
    assert ".temperature-usecase-result-ready" in resp.text
    assert 'grid-template-areas: "metrics events";' in resp.text
    assert ".temperature-summary-panel" in resp.text
    assert ".temperature-narrative-panel" in resp.text
    assert ".temperature-summary-row" in resp.text
    assert ".temperature-input-event-lane-bg" in resp.text
    assert ".temperature-input-event-caption" in resp.text
    assert "--temperature-anomaly-fill: rgba(220, 65, 78, 0.22);" in resp.text
    assert "--temperature-anomaly-fill-critical" not in resp.text
    assert "--temperature-band-fill: rgba(79, 178, 134, 0.32);" in resp.text
    assert "fill: var(--temperature-band-fill);" in resp.text
    assert "stroke: var(--temperature-band-border);" in resp.text
    assert (
        ".temperature-anomaly-graph-compact .temperature-anomaly-band {\n  opacity: 0.82;"
        in resp.text
    )
    assert ".temperature-anomaly-range.usecase-status-critical" not in resp.text
    assert ".temperature-anomaly-line {\n  stroke: var(--err);" in resp.text
    assert (
        ".temperature-anomaly-dot {\n  fill: var(--panel-bg);\n  stroke: var(--err);"
        in resp.text
    )
    assert (
        ".temperature-anomaly-graph-compact.is-alert .temperature-compact-now-dot {\n"
        "  stroke: var(--err);"
        in resp.text
    )
    assert (
        ".temperature-compact-flow-current.is-alert,\n"
        ".temperature-anomaly-graph-compact.is-alert .temperature-compact-flow-current {\n"
        "  color: var(--err);"
        in resp.text
    )
    assert ".temperature-live-pill.is-alert {\n  color: var(--err);" in resp.text
    assert ".temperature-anomaly-swatch.temperature-anomaly-event" in resp.text
    assert ".temperature-input-events-panel" not in resp.text
    assert ".temperature-usecase-result-ready .temperature-anomaly-graph svg" in resp.text
    assert ".temperature-occupancy-graph" in resp.text
    assert ".temperature-occupancy-prob-path" in resp.text
    assert ".temperature-occupancy-event-tick" not in resp.text
    assert ".temperature-occupancy-now-dot" not in resp.text
    assert ".temperature-live-chart .temperature-occupancy-spark" in resp.text
    assert 'grid-template-areas:\n      "metrics"\n      "events";' in resp.text


def test_models_reports_active_default(client):
    resp = client.get("/api/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["models"] == [
        {
            "id": "default",
            "label": "fake",
            "backend": "fake",
            "active": True,
            "loaded": True,
            "source_ref": "fake://linear-trend",
        }
    ]


def test_forecast_runs_against_fake_backend(client):
    payload = {
        "series": [{"id": "a", "name": "A", "values": [1, 2, 4, 7]}],
        "horizon": 3,
        "quantiles": [0.1, 0.5, 0.9],
        "target": "value",
    }
    resp = client.post("/api/forecast", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["backend"] == "fake"
    assert body["model_id"] == "default"
    assert body["input_echo"][0]["stats"]["length"] == 4
    assert body["forecasts"][0]["id"] == "a"
    assert len(body["forecasts"][0]["point"]) == 3
    assert set(body["forecasts"][0]["quantiles"]) == {"0.1", "0.5", "0.9"}
    assert body["context"] == {
        "mode": "full",
        "start_index": None,
        "end_index": None,
        "original_lengths": {},
    }


def test_forecast_echoes_range_context(client):
    payload = {
        "series": [{"id": "a", "name": "A", "values": [2, 4, 7]}],
        "horizon": 2,
        "quantiles": [0.5],
        "target": "value",
        "context": {
            "mode": "range",
            "start_index": 1,
            "end_index": 4,
            "original_lengths": {"a": 4},
        },
    }
    resp = client.post("/api/forecast", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["context"]["mode"] == "range"
    assert body["context"]["start_index"] == 1
    assert body["context"]["end_index"] == 4
    assert body["context"]["original_lengths"] == {"a": 4}
    assert body["input_echo"][0]["values"] == [2.0, 4.0, 7.0]


def test_forecast_rejects_inconsistent_range_context(client):
    payload = {
        "series": [{"id": "a", "values": [2, 4]}],
        "horizon": 2,
        "quantiles": [0.5],
        "context": {
            "mode": "range",
            "start_index": 1,
            "end_index": 4,
            "original_lengths": {"a": 4},
        },
    }
    resp = client.post("/api/forecast", json=payload)
    assert resp.status_code == 422
    assert "range context length" in resp.text


def test_forecast_validates_future_covariate_length(client):
    payload = {
        "series": [{"id": "a", "values": [1, 2, 3]}],
        "horizon": 3,
        "quantiles": [0.5],
        "covariates": [{"name": "promo", "values": [1, 0], "alignment": "future"}],
    }
    resp = client.post("/api/forecast", json=payload)
    assert resp.status_code == 422
    assert re.search("future covariate", resp.text)


def test_forecast_respects_max_horizon(client):
    payload = {
        "series": [{"id": "a", "values": [1, 2, 3]}],
        "horizon": 7,
        "quantiles": [0.5],
    }
    resp = client.post("/api/forecast", json=payload)
    assert resp.status_code == 422
    assert "max_horizon" in resp.text


def test_usecases_lists_demo_scenarios(client):
    resp = client.get("/api/usecases")
    assert resp.status_code == 200
    body = resp.json()
    assert [item["id"] for item in body["usecases"]] == [
        "power_tax_forecast",
        "occupancy_classification",
        "temperature_anomaly",
    ]
    assert [item["kind"] for item in body["usecases"]] == [
        "forecasting",
        "classification",
        "anomaly",
    ]
    capabilities = {item["id"]: item for item in body["usecases"]}
    assert capabilities["occupancy_classification"]["title"] == "재실/부재 분류"
    assert capabilities["occupancy_classification"]["summary"] == (
        "다중 센서 임베딩을 기반으로 재실/부재와 귀가/외출 여부를 추정합니다."
    )
    assert capabilities["occupancy_classification"]["requires_forecast"] is False
    assert capabilities["occupancy_classification"]["llm_description"] is True
    assert capabilities["power_tax_forecast"]["title"] == "전력 사용량 예측"
    assert capabilities["power_tax_forecast"]["summary"] == (
        "전력 사용량을 예측하고 월간 전기 요금 및 누진 구간 정보를 제공합니다."
    )
    assert capabilities["power_tax_forecast"]["requires_forecast"] is True
    assert capabilities["power_tax_forecast"]["llm_description"] is True
    assert capabilities["temperature_anomaly"]["title"] == "이상 온도 탐지"
    assert capabilities["temperature_anomaly"]["summary"] == (
        "예측한 정상 온도 범위와 실측 온도를 비교해 이상 온도 구간을 탐지합니다."
    )
    assert capabilities["temperature_anomaly"]["requires_forecast"] is False
    assert capabilities["temperature_anomaly"]["llm_description"] is True


def test_occupancy_usecase_returns_classification_description(client):
    payload = {
        "series": [
            {"id": "load", "name": "plug_load_kw", "values": [0.5, 0.6, 2.2, 3.0, 3.4]},
            {"id": "co2", "name": "co2_ppm", "values": [440, 460, 620, 760, 810]},
            {"id": "wifi", "name": "wifi_clients", "values": [1, 2, 9, 13, 16]},
        ],
        "horizon": 2,
        "quantiles": [0.5],
    }
    resp = client.post("/api/usecases/occupancy_classification/run", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["kind"] == "classification"
    assert body["label"] == "occupied"
    assert "설명" in body["text_description"] or "분류" in body["text_description"]
    assert body["forecast"] is None


def test_power_tax_usecase_runs_forecast_and_description(client):
    payload = {
        "series": [
            {
                "id": "power",
                "name": "daily_kwh",
                "values": [8.0, 9.0, 10.0, 11.0, 12.0],
            }
        ],
        "horizon": 2,
        "quantiles": [0.5],
        "model_options": {
            "tariff": {
                "voltage": "low",
                "year": 2026,
                "month": 6,
                "current_day": 5,
                "days_in_month": 7,
                "climate_rate_krw_per_kwh": 9,
                "fuel_adjustment_rate_krw_per_kwh": 5,
            }
        },
    }
    resp = client.post("/api/usecases/power_tax_forecast/run", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["kind"] == "forecasting"
    assert body["confidence"] is None
    assert body["forecast"]["backend"] == "fake"
    assert len(body["forecast"]["forecasts"][0]["point"]) == 2
    metric_labels = [metric["label"] for metric in body["metrics"]]
    metric_keys = [metric["key"] for metric in body["metrics"]]
    assert "월말 예측 사용량" in metric_labels
    assert "projected_month_kwh" in metric_keys
    assert "estimated_bill" in metric_keys
    assert "progressive_tier" in metric_keys
    assert "예측 구간 사용량" not in metric_labels
    assert body["raw"]["usage"]["forecast_window_kwh"] == 27
    assert body["raw"]["usage"]["projected_month_kwh"] == 77
    assert "2026년 6월 5일 현재" in body["text_description"]
    assert body["raw"]["bill"]["active_tier"] == "1단계"
    assert body["raw"]["bill"]["power_industry_fund_krw"] == 300
    assert body["raw"]["bill"]["rates"]["power_industry_fund_rate"] == 0.027
    assert body["raw"]["bill"]["estimated_bill_krw"] == 12650
    assert body["raw"]["bill"]["tier_schedule"][0]["tier"] == "1단계"
    assert body["raw"]["bill"]["tier_schedule"][1]["tier"] == "2단계"
    assert body["raw"]["bill"]["tier_schedule"][2]["tier"] == "3단계"
    prompt = body["raw"]["llm_prompt"]
    assert prompt["schema_version"] == "power_tax_llm_prompt.v5"
    facts = prompt["user"]["facts"]
    assert facts["exact_output_values"]["estimated_bill"] == "12,650 원"
    assert facts["exact_output_values"]["billing_month"] == "2026년 6월"
    assert facts["exact_output_values"]["billing_current_date"] == "2026년 6월 5일 현재"
    assert facts["exact_output_values"]["current_cumulative"] == "50.0 kWh"
    assert facts["exact_output_values"]["projected_month_total"] == "77.0 kWh"
    assert facts["exact_output_values"]["savings_tip"].startswith("절감 권고:")
    assert facts["copy_verbatim_contract"]["source"] == "facts.exact_output_values"
    assert "billing_current_date" in facts["copy_verbatim_contract"]["fields"]
    assert "estimated_bill" in facts["copy_verbatim_contract"]["fields"]
    assert "savings_tip" in facts["copy_verbatim_contract"]["fields"]
    assert "risk_message" in facts["copy_verbatim_contract"]["fields"]
    assert facts["billing_month"]["current_date"] == "2026년 6월 5일 현재"
    assert facts["monthly_usage_kwh"]["current_cumulative"] == 50.0
    assert facts["monthly_usage_kwh"]["forecast_added_until_month_end"] == 27.0
    assert facts["monthly_usage_kwh"]["projected_month_total"] == 77.0
    assert facts["progressive_tariff"]["active_tier"] == "1단계"
    assert facts["estimated_bill_krw"]["total"] == 12650
    savings = facts["savings_recommendation"]
    assert savings["scenario"] == "reduce_remaining_month_usage_by_5_percent"
    assert savings["reduction_scope"] == "remaining_month_usage"
    assert savings["basis"] == "remaining_month_usage_only_same_tariff_options_as_estimated_bill"
    assert savings["remaining_month_usage_before_reduction_kwh"] == 27.0
    assert savings["usage_reduction_kwh"] == 1.4
    assert savings["remaining_month_usage_after_reduction_kwh"] == 25.6
    assert savings["projected_month_total_after_reduction_kwh"] == 75.6
    assert savings["estimated_bill_before_reduction_krw"] == 12650
    assert savings["estimated_bill_after_reduction_krw"] == 12430
    assert savings["estimated_bill_savings_krw"] == 220
    assert savings["estimated_bill_savings_percent"] == 1.7
    assert savings["tier_change"] == "same_tier"
    assert savings["tip"] == facts["exact_output_values"]["savings_tip"]
    assert "남은 기간 예상 사용량" in savings["tip"]
    component_labels = [
        component["label"] for component in facts["estimated_bill_krw"]["components"]
    ]
    assert component_labels == [
        "기본요금",
        "전력량요금",
        "기후환경요금",
        "연료비조정요금",
        "부가가치세",
        "전력산업기반기금",
    ]
    assert facts["estimated_bill_krw"]["component_label_whitelist"] == component_labels
    evidence_types = {item["type"] for item in facts["evidence_summary"]}
    assert {
        "billing_window",
        "usage_projection",
        "tariff_application",
        "bill_total",
        "bill_components",
        "risk",
        "savings_recommendation",
    } == evidence_types
    assert "공식 고지액" in facts["decision_boundary"]["not_allowed_claims"][0]
    assert facts["operator_next_steps"][0]["label"] == "월말 예측 확인"
    assert facts["small_llm_guidance"]["copy_verbatim_from"] == "facts.exact_output_values"
    assert facts["small_llm_guidance"]["response_template"].endswith(
        "누진 구간은 1단계로 유지됩니다."
    )
    assert "must_copy_exact_values" in prompt["user"]["output_contract"]
    prompt_json = json.dumps(prompt, ensure_ascii=False)
    assert "forecast_window_kwh" not in prompt_json
    assert "화석료" not in prompt_json
    assert "에너지료" not in prompt_json
    assert "전력산업금" not in prompt_json


def test_power_tax_usecase_bills_only_latest_month_window(client):
    payload = {
        "series": [
            {
                "id": "power",
                "name": "daily_kwh",
                "values": [
                    100.0,
                    100.0,
                    100.0,
                    8.0,
                    9.0,
                    10.0,
                    11.0,
                    12.0,
                    13.0,
                    14.0,
                    15.0,
                    16.0,
                    17.0,
                ],
            }
        ],
        "horizon": 2,
        "quantiles": [0.5],
        "model_options": {
            "tariff": {
                "voltage": "low",
                "year": 2026,
                "month": 6,
                "current_day": 5,
                "days_in_month": 7,
                "climate_rate_krw_per_kwh": 9,
                "fuel_adjustment_rate_krw_per_kwh": 5,
            }
        },
    }
    resp = client.post("/api/usecases/power_tax_forecast/run", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["raw"]["billing_window"]["source_series_length"] == 13
    assert body["raw"]["billing_window"]["start_index"] == 8
    assert body["raw"]["billing_window"]["observed_days"] == 5
    assert body["raw"]["usage"]["observed_kwh"] == 75
    assert body["raw"]["usage"]["projected_month_kwh"] == 112
    facts = body["raw"]["llm_prompt"]["user"]["facts"]
    assert facts["billing_month"]["observed_days"] == 5
    assert facts["monthly_usage_kwh"]["current_cumulative"] == 75.0
    assert facts["monthly_usage_kwh"]["projected_month_total"] == 112.0
    assert "start_index" not in json.dumps(facts, ensure_ascii=False)


def test_power_tax_usecase_clamps_days_in_month_to_calendar_month(client):
    payload = {
        "series": [{"id": "power", "name": "daily_kwh", "values": [1.0] * 24}],
        "horizon": 2,
        "quantiles": [0.5],
        "model_options": {
            "tariff": {
                "year": 2026,
                "month": 4,
                "current_day": 24,
                "days_in_month": 31,
            }
        },
    }

    resp = client.post("/api/usecases/power_tax_forecast/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["raw"]["period"]["days_in_month"] == 30
    assert body["raw"]["usage"]["remaining_days"] == 6


def test_power_tax_usecase_can_replace_description_with_configured_llm():
    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.1, 0.5, 0.9], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = {
        "series": [
            {
                "id": "power",
                "name": "daily_kwh",
                "values": [8.0, 9.0, 10.0, 11.0, 12.0],
            }
        ],
        "horizon": 2,
        "quantiles": [0.5],
        "model_options": {
            "tariff": {
                "voltage": "low",
                "year": 2026,
                "month": 6,
                "current_day": 5,
                "days_in_month": 7,
            }
        },
    }

    with TestClient(app) as test_client:
        resp = test_client.post("/api/usecases/power_tax_forecast/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    facts = body["raw"]["llm_prompt"]["user"]["facts"]
    exact = facts["exact_output_values"]
    savings = facts["savings_recommendation"]
    assert savings["reduction_scope"] == "remaining_month_usage"
    assert "월말 예측 전력 사용량" in body["text_description"]
    assert exact["current_cumulative"] in body["text_description"]
    assert exact["projected_month_total"] in body["text_description"]
    assert exact["active_tier"] in body["text_description"]
    assert exact["estimated_bill"] in body["text_description"]
    assert exact["savings_tip"] in body["text_description"]
    assert "남은 기간 예상 사용량" in body["text_description"]
    assert "화석료" not in body["text_description"]
    assert "전력산업금" not in body["text_description"]
    assert body["raw"]["llm"]["status"] == "generated"
    assert body["raw"]["llm"]["provider"] == "fake"
    assert body["raw"]["llm"]["model_id"] == "fake-qwen"
    assert "2026년 6월 5일 현재" in body["text_description"]


def test_power_tax_usecase_streams_llm_description():
    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.1, 0.5, 0.9], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = {
        "series": [
            {
                "id": "power",
                "name": "daily_kwh",
                "values": [8.0, 9.0, 10.0, 11.0, 12.0],
            }
        ],
        "horizon": 2,
        "quantiles": [0.5],
        "model_options": {
            "tariff": {
                "voltage": "low",
                "year": 2026,
                "month": 6,
                "current_day": 5,
                "days_in_month": 7,
            }
        },
    }

    with TestClient(app) as test_client:
        resp = test_client.post("/api/usecases/power_tax_forecast/run/stream", json=payload)

    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    event_names = [event["event"] for event in events]
    assert event_names[0] == "stage"
    assert "forecast" in event_names
    assert "usecase" in event_names
    assert "llm_start" in event_names
    assert "llm_delta" in event_names
    assert event_names[-1] == "done"
    done = events[-1]["response"]
    assert done["raw"]["llm"]["status"] == "generated"
    assert "월말 예측 전력 사용량" in done["text_description"]
    assert "2026년 6월 5일 현재" in done["text_description"]


def test_temperature_segment_duration_matches_displayed_time_range():
    from tsfm_playground.usecases import _temperature_inference_segment_summaries

    comparisons = [
        {
            "index": index,
            "timestamp": f"2026-04-19T11:{minute:02d}:00",
            "actual": 19.7,
            "low": 21.5,
            "high": 21.7,
            "direction": "drop",
            "breach_score": 9.0,
        }
        for index, minute in enumerate(range(0, 60, 10), start=100)
    ]

    summaries = _temperature_inference_segment_summaries(comparisons, {})

    assert summaries[0]["time_range"] == "11:00~11:50"
    assert summaries[0]["duration_text"] == "50분간"


def test_temperature_llm_prompt_uses_mixed_segment_direction_without_comparison_text():
    from tsfm_playground.temperature_prompt import build_temperature_llm_prompt
    from tsfm_playground.usecases import _temperature_inference_segment_summaries

    comparisons = [
        {
            "index": 100,
            "timestamp": "2026-04-19T11:00:00",
            "actual": 19.7,
            "low": 21.5,
            "high": 21.5,
            "direction": "drop",
            "breach_score": 9.0,
        },
        {
            "index": 101,
            "timestamp": "2026-04-19T11:10:00",
            "actual": 21.7,
            "low": 21.5,
            "high": 21.5,
            "direction": "rise",
            "breach_score": 1.0,
        },
    ]
    assessment = {
        "method": "rolling_forecast_quantile_band",
        "band": {"low_key": "0.01", "high_key": "0.99"},
        "band_basis_label": "98% TSFM 예측 구간",
        "coverage": {"matched_points": 2, "length_mismatch": False},
        "comparisons": comparisons,
        "segment_summaries": _temperature_inference_segment_summaries(
            comparisons,
            {"matched_points": 2, "length_mismatch": False},
            basis_label="98% TSFM 예측 구간",
        ),
    }

    prompt = build_temperature_llm_prompt(
        series_name="temperature_living",
        status="warning",
        label="1 anomaly",
        detector="rolling-forecast-quantile-band",
        context={
            "events": [
                {
                    "type": "window_open",
                    "label": "거실 창문 열림",
                    "timestamp": "2026-04-19T11:00:00",
                }
            ]
        },
        anomaly_assessment=assessment,
        events=[],
        anomaly_point_count=2,
    )
    facts = prompt["user"]["facts"]
    exact = facts["exact_output_values"]
    assert exact["direction"] == "혼합"
    assert "혼합 대표" in exact["segment_summary"]
    assert "mixed" not in json.dumps(facts, ensure_ascii=False)
    assert "comparison_channel" not in exact
    assert "comparison_channel" not in facts
    assert "response_template" not in facts["small_llm_guidance"]
    assert "comparison_channel" not in json.dumps(facts["small_llm_guidance"], ensure_ascii=False)
    assert "비교 채널" not in prompt["user"]["instruction"]


def test_temperature_llm_prompt_uses_only_anomaly_adjacent_context_events():
    from tsfm_playground.temperature_prompt import build_temperature_llm_prompt
    from tsfm_playground.usecases import _temperature_inference_segment_summaries

    comparisons = [
        {
            "index": 100,
            "timestamp": "2026-04-19T11:00:00",
            "actual": 19.7,
            "low": 21.5,
            "high": 21.5,
            "direction": "drop",
            "breach_score": 9.0,
        },
        {
            "index": 101,
            "timestamp": "2026-04-19T11:10:00",
            "actual": 19.8,
            "low": 21.5,
            "high": 21.5,
            "direction": "drop",
            "breach_score": 8.0,
        },
    ]
    assessment = {
        "method": "rolling_forecast_quantile_band",
        "band": {"low_key": "0.01", "high_key": "0.99"},
        "band_basis_label": "98% TSFM 예측 구간",
        "coverage": {"matched_points": 2, "length_mismatch": False},
        "comparisons": comparisons,
        "segment_summaries": _temperature_inference_segment_summaries(
            comparisons,
            {"matched_points": 2, "length_mismatch": False},
            basis_label="98% TSFM 예측 구간",
        ),
    }

    prompt = build_temperature_llm_prompt(
        series_name="temperature_living",
        status="warning",
        label="1 anomaly",
        detector="rolling-forecast-quantile-band",
        context={
            "events": [
                {
                    "type": "cleaning_done",
                    "label": "오전 청소 종료",
                    "timestamp": "2026-04-19T07:00:00",
                },
                {
                    "type": "window_open",
                    "label": "거실 창문 열림",
                    "timestamp": "2026-04-19T10:45:00",
                },
            ]
        },
        anomaly_assessment=assessment,
        events=[],
        anomaly_point_count=2,
    )

    facts = prompt["user"]["facts"]
    assert facts["context_events"] == [
        {
            "source": "provided_input_context",
            "event": "거실 창문 열림",
            "timestamp": "2026-04-19T10:45:00",
        }
    ]
    facts_json = json.dumps(facts, ensure_ascii=False)
    assert "오전 청소 종료" not in facts_json
    assert "context_events는 이상 구간 인접 입력 이벤트만 포함" in facts_json


def test_temperature_llm_prompt_uses_occupancy_as_attention_context():
    from tsfm_playground.temperature_prompt import build_temperature_llm_prompt
    from tsfm_playground.usecases import _temperature_inference_segment_summaries

    comparisons = [
        {
            "index": 100,
            "timestamp": "2026-04-19T11:00:00",
            "actual": 19.7,
            "low": 21.5,
            "high": 21.5,
            "direction": "drop",
            "breach_score": 9.0,
        }
    ]
    assessment = {
        "method": "rolling_forecast_quantile_band",
        "band": {"low_key": "0.01", "high_key": "0.99"},
        "band_basis_label": "98% TSFM 예측 구간",
        "coverage": {"matched_points": 1, "length_mismatch": False},
        "comparisons": comparisons,
        "segment_summaries": _temperature_inference_segment_summaries(
            comparisons,
            {"matched_points": 1, "length_mismatch": False},
            basis_label="98% TSFM 예측 구간",
        ),
    }

    prompt = build_temperature_llm_prompt(
        series_name="temperature_living",
        status="warning",
        label="1 anomaly",
        detector="rolling-forecast-quantile-band",
        context={
            "paired_occupancy_probability": {
                "source_id": "occupancy_probability_tmp_csv_temperature_grid",
                "threshold": 0.5,
                "start_index": 100,
                "end_index": 101,
                "average_p_occupy": 0.08,
                "occupied_point_ratio": 0.0,
                "events": [
                    {
                        "timestamp": "2026-04-19T10:50:00",
                        "label": "LEAVE_HOME_LAST",
                        "type": "leave",
                        "p_occupy": 0.1,
                    }
                ],
            }
        },
        anomaly_assessment=assessment,
        events=[],
        anomaly_point_count=1,
    )

    facts = prompt["user"]["facts"]
    exact = facts["exact_output_values"]
    assert facts["occupancy_context"]["state"] == "unoccupied"
    assert facts["occupancy_context"]["state_label"] == "비재실 가능성 높음"
    assert facts["occupancy_context"]["events"][0]["label"] == "외출/부재 전환"
    assert exact["occupancy_state"] == "비재실 가능성 높음(평균 재실 확률 8.0%, 재실 판정 0.0%)"
    assert exact["occupancy_attention"] == (
        "비재실 가능성이 높아 원격 알림과 실내 상태를 확인하고 "
        "장시간 방치 여부를 점검하도록 안내합니다."
    )
    assert "occupancy_attention" in facts["copy_verbatim_contract"]["fields"]
    assert "occupancy_attention" in facts["narrative_plan"]["sentence_order"][2][
        "must_use_exact_fields"
    ]
    evidence_types = {item["type"] for item in facts["evidence_summary"]}
    assert "occupancy_context" in evidence_types
    assert prompt["user"]["output_contract"]["must_include"][-1] == (
        "재실/부재에 따른 사용자 주의 맥락"
    )
    assert any(step["label"] == "부재 상태 알림" for step in facts["operator_next_steps"])
    facts_json = json.dumps(facts, ensure_ascii=False)
    assert "사용자 주의/알림 맥락" in facts_json
    assert "재실/부재 상태만으로 온도 이상 원인 단정" in facts_json


def test_temperature_llm_prompt_prioritizes_safety_escalation_over_occupancy():
    from tsfm_playground.temperature_prompt import build_temperature_llm_prompt
    from tsfm_playground.usecases import _temperature_inference_segment_summaries

    comparisons = [
        {
            "index": 100,
            "timestamp": "2026-04-19T11:00:00",
            "actual": 46.0,
            "low": 21.5,
            "high": 34.0,
            "direction": "rise",
            "breach_score": 12.0,
        }
    ]
    assessment = {
        "method": "rolling_forecast_quantile_band",
        "band": {"low_key": "0.01", "high_key": "0.99"},
        "band_basis_label": "98% TSFM 예측 구간",
        "coverage": {"matched_points": 1, "length_mismatch": False},
        "comparisons": comparisons,
        "segment_summaries": _temperature_inference_segment_summaries(
            comparisons,
            {"matched_points": 1, "length_mismatch": False},
            basis_label="98% TSFM 예측 구간",
        ),
    }

    prompt = build_temperature_llm_prompt(
        series_name="temperature_living",
        status="critical",
        label="1 anomaly",
        detector="rolling-forecast-quantile-band",
        context={
            "events": [
                {
                    "type": "smoke_detected",
                    "label": "연기 감지",
                    "timestamp": "2026-04-19T11:00:00",
                }
            ],
            "paired_occupancy_probability": {
                "threshold": 0.5,
                "start_index": 100,
                "end_index": 101,
                "average_p_occupy": 0.96,
                "occupied_point_ratio": 1.0,
            },
        },
        anomaly_assessment=assessment,
        events=[],
        anomaly_point_count=1,
    )

    facts = prompt["user"]["facts"]
    exact = facts["exact_output_values"]
    contract = prompt["user"]["output_contract"]
    assert facts["safety_escalation_policy"]["level"] == "immediate_safety_escalation"
    assert exact["occupancy_attention"] == (
        "재실 가능성이 높지만 안전 위험 가능성을 배제할 수 없어 "
        "즉시 알림과 현장 확인을 우선하도록 안내합니다."
    )
    assert exact["safety_escalation"] == (
        "안전 관련 입력 단서가 있어 화재 가능성을 배제하지 않고 "
        "즉시 알림과 현장 확인을 우선합니다."
    )
    assert "safety_escalation" in facts["copy_verbatim_contract"]["fields"]
    assert facts["operator_next_steps"][0]["label"] == "안전 알림"
    assert "안전 위험 가능성과 알림 우선순위" in contract["must_include"]
    assert "화재나 과열 가능성을 배제하지 않고" in exact["cause_candidate"]
    prompt_json = json.dumps(prompt, ensure_ascii=False)
    assert "화재는 확정하지 말고" in prompt_json
    assert "사용자 방해 최소화보다 즉시 알림" in prompt_json


def test_temperature_prompt_ignores_blank_generic_context_event():
    from tsfm_playground.temperature_prompt import build_temperature_llm_prompt

    prompt = build_temperature_llm_prompt(
        series_name="temperature_living",
        status="warning",
        label="1 anomaly",
        detector="context-band",
        context={
            "events": [
                {
                    "type": "context_event",
                    "timestamp": "2026-04-19T11:00:00",
                }
            ],
            "observed": {"timestamp": "2026-04-19T11:00:00", "value": 19.7},
            "expected_range": {"low": 21.4, "median": 21.5, "high": 21.6},
        },
        anomaly_assessment={},
        events=[],
        anomaly_point_count=0,
    )

    facts_json = json.dumps(prompt["user"]["facts"], ensure_ascii=False)
    assert prompt["user"]["facts"]["context_events"] == []
    assert '"event": "context_event"' not in facts_json
    assert "context_event 시점" not in facts_json
    assert prompt["user"]["facts"]["exact_output_values"]["primary_context"] == "없음"


def test_temperature_prompt_keeps_arbitrary_adjacent_generic_context_event():
    from tsfm_playground.temperature_prompt import build_temperature_llm_prompt
    from tsfm_playground.usecases import _temperature_inference_segment_summaries

    comparisons = [
        {
            "index": 100,
            "timestamp": "2026-04-19T11:00:00",
            "actual": 19.7,
            "low": 21.5,
            "high": 21.5,
            "direction": "drop",
            "breach_score": 9.0,
        }
    ]
    assessment = {
        "method": "rolling_forecast_quantile_band",
        "band": {"low_key": "0.01", "high_key": "0.99"},
        "band_basis_label": "98% TSFM 예측 구간",
        "coverage": {"matched_points": 1, "length_mismatch": False},
        "comparisons": comparisons,
        "segment_summaries": _temperature_inference_segment_summaries(
            comparisons,
            {"matched_points": 1, "length_mismatch": False},
            basis_label="98% TSFM 예측 구간",
        ),
    }

    prompt = build_temperature_llm_prompt(
        series_name="temperature_living",
        status="warning",
        label="1 anomaly",
        detector="context-band",
        context={
            "events": [
                {
                    "type": "context_event",
                    "event": "안녕",
                    "label": "안녕",
                    "timestamp": "2026-04-19T11:00:00",
                }
            ],
            "observed": {"timestamp": "2026-04-19T11:00:00", "value": 19.7},
            "expected_range": {"low": 21.4, "median": 21.5, "high": 21.6},
        },
        anomaly_assessment=assessment,
        events=[],
        anomaly_point_count=1,
    )

    facts = prompt["user"]["facts"]
    assert facts["context_events"] == [
        {
            "source": "provided_input_context",
            "event": "안녕",
            "timestamp": "2026-04-19T11:00:00",
        }
    ]
    assert "안녕" in facts["exact_output_values"]["primary_context"]


def test_temperature_usecase_ignores_blank_generic_context_event(client):
    payload = _temperature_inference_payload()
    payload["model_options"]["temperature_context"]["events"] = [
        {
            "type": "context_event",
            "timestamp": "2026-04-12T10:30:00",
        }
    ]

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["raw"]["llm_prompt"]["user"]["facts"]["context_events"] == []
    assert [event for event in body["events"] if event["source"] == "input_context"] == []
    assert "주요 입력 이벤트" not in [metric["label"] for metric in body["metrics"]]


def test_temperature_usecase_keeps_arbitrary_generic_context_event(client):
    payload = _temperature_inference_payload()
    payload["model_options"]["temperature_context"]["events"] = [
        {
            "type": "context_event",
            "event": "안녕",
            "label": "안녕",
            "timestamp": "2026-04-12T10:30:00",
        }
    ]

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    input_events = [event for event in body["events"] if event["source"] == "input_context"]
    assert [event["display_label"] for event in input_events] == ["안녕"]
    assert body["raw"]["temperature_context"]["events"] == [
        {
            "type": "context_event",
            "event": "안녕",
            "label": "안녕",
            "timestamp": "2026-04-12T10:30:00",
        }
    ]
    assert body["raw"]["llm_prompt"]["user"]["facts"]["context_events"] == [
        {
            "source": "provided_input_context",
            "event": "안녕",
            "timestamp": "2026-04-12T10:30:00",
        }
    ]


def test_temperature_usecase_keeps_meaningful_generic_context_event(client):
    payload = _temperature_inference_payload()
    payload["model_options"]["temperature_context"]["events"] = [
        {
            "type": "context_event",
            "event": "거실 창문 열림 환기 시작 이벤트",
            "label": "거실 창문 열림 환기 시작 이벤트",
            "timestamp": "2026-04-12T10:30:00",
        }
    ]

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    input_events = [event for event in body["events"] if event["source"] == "input_context"]
    assert [event["display_label"] for event in input_events] == [
        "거실 창문 열림 환기 시작 이벤트"
    ]
    facts = body["raw"]["llm_prompt"]["user"]["facts"]
    assert facts["context_events"] == [
        {
            "source": "provided_input_context",
            "event": "거실 창문 열림 환기 시작 이벤트",
            "timestamp": "2026-04-12T10:30:00",
        }
    ]


def test_temperature_usecase_keeps_appliance_generic_context_event_for_timeline(client):
    payload = _temperature_inference_payload()
    payload["model_options"]["temperature_context"]["events"] = [
        {
            "type": "context_event",
            "event": "냉장고 이벤트",
            "label": "냉장고 이벤트",
            "timestamp": "2026-04-12T07:20:00",
        }
    ]

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    input_events = [event for event in body["events"] if event["source"] == "input_context"]
    assert [event["display_label"] for event in input_events] == ["냉장고 이벤트"]
    assert body["raw"]["temperature_context"]["events"] == [
        {
            "type": "context_event",
            "event": "냉장고 이벤트",
            "label": "냉장고 이벤트",
            "timestamp": "2026-04-12T07:20:00",
        }
    ]
    assert body["raw"]["llm_prompt"]["user"]["facts"]["context_events"] == []


def test_temperature_usecase_labels_structured_context_event_types(client):
    payload = _temperature_inference_payload()
    payload["model_options"]["temperature_context"]["events"] = [
        {
            "type": "cooking_heat",
            "timestamp": "2026-04-12T10:30:00",
        }
    ]

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    input_events = [event for event in body["events"] if event["source"] == "input_context"]
    assert [event["label"] for event in input_events] == ["cooking_heat"]
    assert [event["display_label"] for event in input_events] == ["조리 또는 열원 사용"]
    assert body["raw"]["llm_prompt"]["user"]["facts"]["context_events"] == [
        {
            "source": "provided_input_context",
            "event": "조리 또는 열원 사용",
            "timestamp": "2026-04-12T10:30:00",
        }
    ]


def test_temperature_usecase_reports_anomaly_event(client):
    payload = {
        "series": [
            {
                "id": "temp",
                "name": "ambient_temperature",
                "values": [22.0, 22.2, 21.9, 22.1, 35.0, 22.0, 21.8],
            }
        ],
        "horizon": 2,
        "quantiles": [0.5],
    }
    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["kind"] == "anomaly"
    assert body["status"] in {"warning", "critical"}
    assert body["events"][0]["index"] == 4


def test_temperature_usecase_compares_range_holdout_to_sliding_context_band(client):
    full_timestamps = [
        "2026-04-12T09:40:00",
        "2026-04-12T09:50:00",
        "2026-04-12T10:00:00",
        "2026-04-12T10:10:00",
        "2026-04-12T10:20:00",
        "2026-04-12T10:30:00",
        "2026-04-12T10:40:00",
        "2026-04-12T10:50:00",
        "2026-04-12T11:00:00",
        "2026-04-12T11:10:00",
        "2026-04-12T11:20:00",
    ]
    payload = {
        "series": [
            {
                "id": "living",
                "name": "temperature_living",
                "values": [21.5, 21.5, 21.5, 21.5, 21.5],
                "timestamps": full_timestamps[:5],
            },
            {
                "id": "bed1",
                "name": "temperature_bed1",
                "values": [21.4, 21.4, 21.4, 21.4, 21.4],
                "timestamps": full_timestamps[:5],
            },
        ],
        "horizon": 6,
        "quantiles": [0.01, 0.5, 0.99],
        "context": {
            "mode": "range",
            "start_index": 0,
            "end_index": 5,
            "original_lengths": {"living": 11, "bed1": 11},
        },
        "model_options": {
            "temperature_context": {
                "source": {
                    "dataset": "synthetic_corpus",
                    "sample_id": "solo-w1w2-2026-04-12_10-39-00-tempanom",
                },
                "scenario_tag": "ventilation",
                "observed": {
                    "timestamp": "2026-04-12T10:40:00",
                    "value": 19.7,
                    "direction": "drop",
                    "anomaly_score": 1.0,
                },
                "comparison": {"temperature_bed1_at_anchor": 21.4},
                "actual_window": {
                    "series_id": "living",
                    "series_name": "temperature_living",
                    "start_index": 5,
                    "values": [19.7, 19.7, 19.7, 20.9, 21.5, 21.5],
                    "timestamps": full_timestamps[5:],
                },
                "events": [
                    {
                        "type": "window_open",
                        "label": "거실 창문 열림",
                        "timestamp": "2026-04-12T10:30:00",
                    },
                    {
                        "type": "window_closed",
                        "label": "거실 창문 닫힘",
                        "timestamp": "2026-04-12T10:55:00",
                    },
                ],
            }
        },
    }

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["forecast"] is None
    assert body["raw"]["detector"] == "sliding-context-quantile-band"
    assert body["status"] == "warning"
    assert body["confidence"] is None
    assert body["label"] == "1 anomaly"
    assert "98% 정상 context 구간(q0.01~q0.99)" in body["text_description"]
    assert "10:30~11:20 실측" in body["text_description"]
    assert "1개 구간 (10분간)" in body["text_description"]
    assert "거실 창문" in body["text_description"]
    metric_labels = [metric["label"] for metric in body["metrics"]]
    assert metric_labels[0] == "주요 입력 이벤트"
    assert "TSFM score" not in metric_labels
    assert "판정 기준" in metric_labels
    assert "탐지 수행 구간" in metric_labels
    assert "관측 온도 범위" in metric_labels
    assert "context 기준 범위" in metric_labels
    assert "최대 기준 이탈 온도" in metric_labels
    event_metric = next(metric for metric in body["metrics"] if metric["label"] == "어노멀리 구간")
    assert event_metric["value"] == "1개 구간 (10분간)"
    assert "연속된 이상 시점" in event_metric["status_reason"]
    deviation_metric = next(
        metric for metric in body["metrics"] if metric["label"] == "최대 기준 이탈 온도"
    )
    assert deviation_metric["value"] == "1.7"
    assert deviation_metric["unit"] == "°C"
    assert "최대 온도 차이" in deviation_metric["status_reason"]
    context_metric = body["metrics"][0]
    assert context_metric["status"] == "info"
    assert "사용자가 입력한 context 이벤트" in context_metric["status_reason"]
    anomaly_events = [event for event in body["events"] if event["label"] == "temperature_outlier"]
    assert len(anomaly_events) == 1
    assert anomaly_events[0]["index"] == 5
    assert anomaly_events[0]["value"] == 19.7
    assert "가장 높은 판정" in anomaly_events[0]["severity_reason"]
    assert "연속 이탈 구간 10:30~10:40" in anomaly_events[0]["description"]
    assert "10분간" in anomaly_events[0]["description"]
    assert "98% 정상 context 구간(q0.01~q0.99)" in anomaly_events[0]["description"]
    assert anomaly_events[0]["timestamp"] == "2026-04-12T10:30:00"
    assert anomaly_events[0]["time_range"] == "10:30~10:40"
    assert anomaly_events[0]["source"] == "detected"
    context_events = [
        event for event in body["events"] if event["label"] in {"window_open", "window_closed"}
    ]
    assert [event["index"] for event in context_events] == [5, 7]
    assert [event["timestamp"] for event in context_events] == [
        "2026-04-12T10:30:00",
        "2026-04-12T10:55:00",
    ]
    assert [event["display_label"] for event in context_events] == [
        "거실 창문 열림",
        "거실 창문 닫힘",
    ]
    assert {event["source"] for event in context_events} == {"input_context"}
    assert {event["severity"] for event in context_events} == {"info"}
    assert all(
        "사용자가 입력한 context 이벤트" in event["severity_reason"]
        for event in context_events
    )
    raw = body["raw"]["anomaly_inference"]
    assert body["raw"]["anomaly_segment_count"] == 1
    assert body["raw"]["anomaly_point_count"] == 2
    assert "confidence_basis" not in body["raw"]
    assert [event["index"] for event in body["raw"]["anomaly_segments"]] == [5]
    assert [event["index"] for event in body["raw"]["anomaly_point_events"]] == [5, 6]
    assert raw["band"] == {"low_key": "0.01", "high_key": "0.99"}
    assert raw["coverage"] == {
        "matched_points": 6,
        "actual_points": 6,
        "reference_points": 6,
        "context_length": 5,
        "length_mismatch": False,
    }
    assert raw["method"] == "sliding_context_quantile_band"
    assert raw["context_windows"][0] == {
        "target_index": 5,
        "context_start_index": 0,
        "context_end_index": 5,
    }
    assert raw["actual_window"]["start_index"] == 5
    assert raw["comparisons"][0]["direction"] == "drop"
    assert raw["comparisons"][-1]["direction"] == "normal"
    assert raw["anomaly_segment_count"] == 1
    assert raw["anomaly_point_count"] == 2
    assert raw["segment_summaries"][0]["index_range"] == "step 5~6"
    assert raw["segment_summaries"][0]["time_range"] == "10:30~10:40"
    assert raw["segment_summaries"][0]["point_count"] == 2
    assert raw["segment_summaries"][0]["observed_min"] == 19.7
    assert raw["segment_summaries"][0]["observed_max"] == 19.7
    assert raw["segment_summaries"][0]["max_breach_score"] == 8.5
    assert raw["segment_summaries"][0]["max_breach_delta_c"] == 1.7
    assert raw["segment_summaries"][0]["reference_low"] == 21.4
    assert raw["segment_summaries"][0]["reference_high"] == 21.6
    assert "주의 수준으로 표시" in raw["segment_summaries"][0]["severity_reason"]
    assert "3.0 °C" not in raw["segment_summaries"][0]["severity_reason"]
    assert "위험 수준에는 미치지 않습니다" in body["raw"]["status_reason"]
    assert "3.0 °C" not in body["raw"]["status_reason"]
    assert [event["index"] for event in raw["segments"]] == [5]
    assert [event["index"] for event in raw["point_events"]] == [5, 6]
    prompt = body["raw"]["llm_prompt"]
    assert prompt["schema_version"] == "temperature_anomaly_llm_prompt.v11"
    facts = prompt["user"]["facts"]
    assert facts["scenario"] == "temperature_sliding_context_anomaly"
    assert "detection_score" not in facts["detection"]
    assert "confidence" not in facts["detection"]
    assert "breach_score" not in json.dumps(facts, ensure_ascii=False)
    assert facts["detection"]["temperature_deviation_name"] == (
        "degrees_outside_reference_band"
    )
    assert facts["detection"]["temperature_deviation_semantics"].startswith(
        "실측값이 sliding context quantile 기준 구간 경계 밖으로"
    )
    assert facts["detection"]["max_temperature_deviation_c"] == 1.7
    assert facts["exact_output_values"]["anomaly_count"] == "1개"
    assert facts["exact_output_values"]["anomaly_point_count"] == "2개 시점"
    assert facts["exact_output_values"]["anomaly_duration_summary"] == "1개 구간 (10분간)"
    assert (
        facts["exact_output_values"]["segment_summary"]
        == "1구간 10:30~10:40 10분간 하락 대표 19.7 °C"
    )
    assert (
        facts["exact_output_values"]["segment_evidence_summary"]
        == "1구간 10:30~10:40 관측 19.7 °C, context 기준 범위 "
        "21.4~21.6 °C보다 최대 1.7 °C 낮음"
    )
    assert facts["exact_output_values"]["observed_temperature"] == "19.7 °C"
    assert facts["exact_output_values"]["reference_band"] == "21.4~21.6 °C"
    assert facts["exact_output_values"]["direction"] == "하락"
    assert facts["exact_output_values"]["temperature_deviation"] == "1.7 °C 낮음"
    assert facts["exact_output_values"]["representative_time"] == "2026년 04월 12일 10시 30분"
    assert (
        facts["exact_output_values"]["detection_basis"]
        == "98% 정상 context 구간(q0.01~q0.99) 밖"
    )
    assert facts["exact_output_values"]["cause_candidate"] == (
        "거실 창문 열림 이후 실내 온도 하락이 이어져 환기 영향이 우선 검토할 원인 후보입니다."
    )
    assert facts["exact_output_values"]["cause_certainty"] == "확정 판단 아님"
    assert facts["narrative_plan"]["sentence_order"][0]["role"] == "finding"
    assert facts["narrative_plan"]["sentence_order"][1]["role"] == "evidence"
    assert facts["narrative_plan"]["sentence_order"][2]["role"] == "context_candidate"
    assert facts["copy_verbatim_contract"]["source"] == "facts.exact_output_values"
    assert "observed_temperature" in facts["copy_verbatim_contract"]["fields"]
    assert "reference_band" in facts["copy_verbatim_contract"]["fields"]
    assert "temperature_deviation" in facts["copy_verbatim_contract"]["fields"]
    assert "anomaly_duration_summary" in facts["copy_verbatim_contract"]["fields"]
    assert "segment_summary" in facts["copy_verbatim_contract"]["fields"]
    assert "segment_evidence_summary" in facts["copy_verbatim_contract"]["fields"]
    assert "cause_candidate" in facts["copy_verbatim_contract"]["fields"]
    evidence_types = {item["type"] for item in facts["evidence_summary"]}
    assert {
        "model_detection",
        "temperature_deviation",
        "anomaly_segments",
        "context_event",
        "coverage",
    } <= evidence_types
    assert "comparison_channel" not in evidence_types
    assert facts["anomaly_segments"][0]["index_range"] == "step 5~6"
    assert facts["anomaly_segments"][0]["time_range"] == "10:30~10:40"
    assert facts["anomaly_segments"][0]["observed_temperature_range"] == "19.7 °C"
    assert facts["context_events"][0] == {
        "source": "provided_input_context",
        "event": "거실 창문 열림",
        "timestamp": "2026-04-12T10:30:00",
    }
    assert "relation" not in facts["context_events"][0]
    assert "type" not in facts["context_events"][0]
    assert "description" not in facts["context_events"][0]
    assert (
        "화재, 고장, 위험 확정 표현"
        not in prompt["user"]["output_contract"]["must_not_include"]
    )
    assert "이탈 배율" in prompt["user"]["output_contract"]["must_not_include"]
    assert "band 이탈" in prompt["user"]["output_contract"]["must_not_include"]
    assert "breach_score" in prompt["user"]["output_contract"]["must_not_include"]
    assert "ISO 8601 timestamp" in prompt["user"]["output_contract"]["must_not_include"]
    assert (
        facts["decision_boundary"]["candidate_causes"][0]["candidate"]
        == "거실 창문 열림 이후 실내 온도 하락이 이어져 환기 영향이 우선 검토할 원인 후보입니다."
    )
    assert "확정 원인" in facts["decision_boundary"]["not_allowed_claims"]
    assert facts["data_quality"]["status"] == "usable_for_demo"
    assert (
        facts["data_quality"]["detection_basis_source"]
        == "sliding context band temperature deviation"
    )
    assert facts["data_quality"]["length_mismatch"] is False
    assert facts["operator_next_steps"][0]["label"] == "입력 이벤트 확인"
    assert facts["small_llm_guidance"]["copy_verbatim_from"] == "facts.exact_output_values"
    assert "response_template" not in facts["small_llm_guidance"]
    assert "writing_hints" in facts["small_llm_guidance"]
    assert "관련 공간 상태 변화는 context 기반 후보" in facts["small_llm_guidance"][
        "avoid_phrases"
    ]
    assert "must_copy_exact_values" in prompt["user"]["output_contract"]
    assert facts["representative_anomaly"]["direction"] == "drop"
    assert facts["cause_candidates"][0]["candidate"] == (
        "거실 창문 열림 이후 실내 온도 하락이 이어져 환기 영향이 우선 검토할 원인 후보입니다."
    )
    assert "확정 원인" in json.dumps(prompt["user"]["output_contract"], ensure_ascii=False)


def _temperature_inference_payload():
    full_timestamps = [
        "2026-04-12T09:40:00",
        "2026-04-12T09:50:00",
        "2026-04-12T10:00:00",
        "2026-04-12T10:10:00",
        "2026-04-12T10:20:00",
        "2026-04-12T10:30:00",
        "2026-04-12T10:40:00",
        "2026-04-12T10:50:00",
    ]
    source_values = [21.5, 21.5, 21.5, 21.5, 21.5, 19.7, 19.8, 21.5]
    return {
        "series": [
            {
                "id": "living",
                "name": "temperature_living",
                "values": source_values[:5],
                "timestamps": full_timestamps[:5],
            }
        ],
        "horizon": 2,
        "quantiles": [0.01, 0.5, 0.99],
        "context": {
            "mode": "range",
            "start_index": 0,
            "end_index": 5,
            "original_lengths": {"living": len(source_values)},
        },
        "model_options": {
            "temperature_context": {
                "actual_window": {
                    "series_id": "living",
                    "series_name": "temperature_living",
                    "start_index": 5,
                    "values": source_values[5:7],
                    "timestamps": full_timestamps[5:7],
                },
                "source_series": [
                    {
                        "id": "living",
                        "name": "temperature_living",
                        "values": source_values,
                        "timestamps": full_timestamps,
                    }
                ],
                "anomaly_inference": {
                    "enabled": True,
                    "method": "sliding_context_quantile_band",
                    "context_length": 5,
                    "target_start_index": 5,
                    "target_end_index": 7,
                },
            }
        },
    }


def _temperature_anomaly_usecase_infer_payload():
    source = _temperature_inference_payload()["model_options"]["temperature_context"][
        "source_series"
    ][0]
    return {
        "series": [source],
        "target_start_index": 5,
        "target_end_index": 7,
        "context_length": 5,
        "quantiles": [0.01, 0.5, 0.99],
        "target_series_id": "living",
        "target_series_name": "temperature_living",
        "temperature_context": {
            "events": [
                {
                    "type": "window_open",
                    "label": "거실 창문 열림",
                    "timestamp": "2026-04-12T10:30:00",
                }
            ],
            "comparison": {"temperature_bed1_at_anchor": 21.4},
        },
    }


def test_temperature_usecase_keeps_input_events_but_prompts_only_adjacent_events(client):
    payload = _temperature_inference_payload()
    payload["model_options"]["temperature_context"]["events"] = [
        {
            "type": "cleaning_done",
            "label": "오전 청소 종료",
            "timestamp": "2026-04-12T09:40:00",
        },
        {
            "type": "window_open",
            "label": "거실 창문 열림",
            "timestamp": "2026-04-12T10:30:00",
        },
    ]

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    input_events = [event for event in body["events"] if event["source"] == "input_context"]
    assert [event["display_label"] for event in input_events] == [
        "오전 청소 종료",
        "거실 창문 열림",
    ]
    facts = body["raw"]["llm_prompt"]["user"]["facts"]
    assert facts["context_events"] == [
        {
            "source": "provided_input_context",
            "event": "거실 창문 열림",
            "timestamp": "2026-04-12T10:30:00",
        }
    ]
    assert "오전 청소 종료" not in json.dumps(facts, ensure_ascii=False)


def test_temperature_usecase_sliding_inference_moves_context_window(client):
    payload = _temperature_inference_payload()

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["forecast"] is None
    raw = body["raw"]["anomaly_inference"]
    assert raw["method"] == "sliding_context_quantile_band"
    assert raw["context_windows"] == [
        {"target_index": 5, "context_start_index": 0, "context_end_index": 5},
        {"target_index": 6, "context_start_index": 1, "context_end_index": 6},
    ]
    assert [item["timestamp"] for item in raw["comparisons"]] == [
        "2026-04-12T10:30:00",
        "2026-04-12T10:40:00",
    ]
    assert len(raw["comparisons"]) == 2
    assert all("forecast_median" not in item for item in raw["comparisons"])


def test_temperature_anomaly_usecase_infer_endpoint_uses_dedicated_contract(client):
    payload = _temperature_anomaly_usecase_infer_payload()

    resp = client.post("/api/usecases/temperature_anomaly/infer", json=payload)

    assert "horizon" not in payload
    assert "context" not in payload
    assert resp.status_code == 200
    body = resp.json()
    assert body["usecase_id"] == "temperature_anomaly"
    assert body["forecast"]["backend"] == "fake"
    assert [item["id"] for item in body["forecast"]["forecasts"]] == [
        "living__target_5",
        "living__target_6",
    ]
    assert body["raw"]["detector"] == "rolling-forecast-quantile-band"
    raw = body["raw"]["anomaly_inference"]
    assert raw["method"] == "rolling_forecast_quantile_band"
    assert raw["band"]["basis_label"] == "TSFM 예측 구간"
    assert raw["band_basis_label"] == "TSFM 예측 구간"
    assert raw["actual_window"]["start_index"] == 5
    assert raw["context_length"] == 5
    assert raw["context_windows"] == [
        {
            "target_index": 5,
            "context_start_index": 0,
            "context_end_index": 5,
            "forecast_series_id": "living__target_5",
            "masked_context_indexes": [],
            "masked_context_count": 0,
        },
        {
            "target_index": 6,
            "context_start_index": 1,
            "context_end_index": 6,
            "forecast_series_id": "living__target_6",
            "masked_context_indexes": [5],
            "masked_context_count": 1,
        },
    ]
    assert raw["coverage"]["forecast_backend"] == "fake"
    assert raw["comparisons"][0]["forecast_median"] == raw["comparisons"][0]["context_median"]
    assert raw["comparisons"][0]["forecast_series_id"] == "living__target_5"
    assert raw["comparisons"][1]["masked_context_indexes"] == [5]
    assert body["forecast"]["input_echo"][1]["values"][-1] is None
    second_mask_record = body["forecast"]["raw"]["adaptive_nan_masking"]["records"][1]
    assert second_mask_record["target_index"] == 6
    assert second_mask_record["forecast_series_id"] == "living__target_6"
    assert second_mask_record["masked_context_indexes"] == [5]
    assert second_mask_record["masked_context_count"] == 1
    assert second_mask_record["masked_after_forecast"] is True
    assert second_mask_record["direction"] == "drop"
    assert second_mask_record["breach_delta_c"] > 1.0
    assert raw["adaptive_nan_masking"]["masked_indexes"] == [5, 6]
    assert raw["anomaly_point_count"] == 2
    assert raw["anomaly_segment_count"] == 1
    assert "TSFM 예측 구간" in body["text_description"]
    assert "대표 시점은 step" not in body["text_description"]
    assert "대표 시점은 10:30" in body["text_description"]
    assert body["raw"]["llm_prompt"]["user"]["facts"]["scenario"] == (
        "temperature_forecast_band_anomaly"
    )
    forecast_metadata = body["raw"]["llm_prompt"]["user"]["facts"]["detection"][
        "forecast_metadata"
    ]
    assert forecast_metadata["forecast_count"] == 2
    assert forecast_metadata["adaptive_nan_masking"]["record_count"] == 2
    assert "records" not in forecast_metadata["adaptive_nan_masking"]
    assert "backend" not in forecast_metadata
    assert "model_id" not in forecast_metadata
    assert "prep_time_s" not in forecast_metadata
    assert "forecast_time_s" not in forecast_metadata
    assert body["input_echo"][0]["values"] == [21.5, 21.5, 21.5, 21.5, 21.5]
    assert body["raw"]["temperature_context"]["events"][0]["label"] == "거실 창문 열림"


def test_temperature_anomaly_usecase_infer_endpoint_can_skip_llm():
    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.01, 0.5, 0.99], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = _temperature_anomaly_usecase_infer_payload()

    with TestClient(app) as test_client:
        resp = test_client.post("/api/usecases/temperature_anomaly/infer?llm=false", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["usecase_id"] == "temperature_anomaly"
    assert body["forecast"]["backend"] == "fake"
    assert body["raw"]["detector"] == "rolling-forecast-quantile-band"
    assert "llm" not in body["raw"]
    assert body["raw"]["llm_prompt"]["user"]["facts"]["scenario"] == (
        "temperature_forecast_band_anomaly"
    )


def test_temperature_segment_description_endpoint_uses_configured_llm():
    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.01, 0.5, 0.99], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = {
        "phase": "start",
        "series_name": "temperature_living",
        "segment": {
            "segment_id": "segment_cold",
            "start_index": 5,
            "end_index": 6,
            "time_range": "10:30~10:40",
            "duration_text": "10분",
            "direction": "drop",
            "observed_min": 19.2,
            "observed_max": 19.6,
            "max_breach_delta_c": 1.4,
            "severity": "warning",
            "severity_reason": "예측 하한보다 낮은 온도가 이어졌습니다.",
        },
        "assessment": {
            "series_id": "living",
            "series_name": "temperature_living",
            "band": {"basis_label": "TSFM 예측 구간"},
        },
        "occupancy_context": {
            "source_id": "occupancy_probability_tmp_csv_temperature_grid",
            "threshold": 0.5,
            "start_index": 5,
            "end_index": 7,
            "average_p_occupy": 0.08,
            "occupied_point_ratio": 0.0,
            "events": [
                {
                    "timestamp": "2026-04-12T10:20:00",
                    "label": "LEAVE_HOME_LAST",
                    "type": "leave",
                    "p_occupy": 0.1,
                }
            ],
        },
    }

    with TestClient(app) as test_client:
        start_resp = test_client.post(
            "/api/usecases/temperature_anomaly/segment-description",
            json=payload,
        )
        end_resp = test_client.post(
            "/api/usecases/temperature_anomaly/segment-description",
            json={**payload, "phase": "end"},
        )

    assert start_resp.status_code == 200
    body = start_resp.json()
    assert body["phase"] == "start"
    assert body["segment_id"] == "segment_cold"
    assert body["fallback"] is False
    assert body["llm"]["status"] == "generated"
    assert body["llm"]["provider"] == "fake"
    assert "이상 시작" in body["text_description"]
    assert "10:30~10:40" in body["text_description"]
    assert "19.2~19.6 °C" in body["text_description"]
    assert "TSFM 예측 구간보다 최대 1.4 °C 낮아 이상 온도" in body["text_description"]
    assert "temperature_living" not in body["text_description"]
    repeated_attention = (
        "비재실 가능성이 높아 원격 알림과 실내 상태를 확인하고 "
        "장시간 방치 여부를 점검하도록 안내합니다."
    )
    assert "사용자 부재중으로 추정되는 시점" in body["text_description"]
    assert "사용자 알림 전송 대상" in body["text_description"]
    assert "원격 알림 및 실내 상태 점검을 우선" in body["text_description"]
    assert "알림을 보냅니다" not in body["text_description"]
    assert repeated_attention not in body["text_description"]
    assert end_resp.status_code == 200
    end_body = end_resp.json()
    assert end_body["phase"] == "end"
    assert end_body["fallback"] is False
    assert "구간 종료 이벤트" in end_body["text_description"]
    assert "19.2~19.6 °C" in end_body["text_description"]
    assert "사용자 부재중으로 추정되는 구간" in end_body["text_description"]
    assert "사용자 알림 전송 대상" in end_body["text_description"]
    assert "장시간 방치 여부" in end_body["text_description"]
    assert "알림을 보냅니다" not in end_body["text_description"]
    assert repeated_attention not in end_body["text_description"]
    assert body["text_description"] != end_body["text_description"]
    assert "temperature_living" not in end_body["text_description"]
    assert end_body["llm"]["extra"]["segment_validation"]["status"] == "ok"


def test_temperature_segment_description_endpoint_streams_realtime_llm_text():
    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.01, 0.5, 0.99], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = {
        "phase": "start",
        "series_name": "temperature_living",
        "segment": {
            "segment_id": "segment_cold",
            "start_index": 5,
            "end_index": 6,
            "time_range": "10:30~10:40",
            "duration_text": "10분",
            "direction": "drop",
            "observed_min": 19.2,
            "observed_max": 19.6,
            "max_breach_delta_c": 1.4,
            "severity": "warning",
            "severity_reason": "예측 하한보다 낮은 온도가 이어졌습니다.",
        },
        "assessment": {
            "series_id": "living",
            "series_name": "temperature_living",
            "band": {"basis_label": "TSFM 예측 구간"},
        },
    }

    with TestClient(app) as test_client:
        resp = test_client.post(
            "/api/usecases/temperature_anomaly/segment-description/stream",
            json=payload,
        )

    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    event_names = [event["event"] for event in events]
    assert event_names[0] == "segment_llm_start"
    assert event_names[-1] == "segment_llm_done"
    assert event_names.count("segment_llm_delta") >= 1
    streamed_text = "".join(
        event.get("text", "") for event in events if event["event"] == "segment_llm_delta"
    )
    assert "이상 시작" in streamed_text
    done = events[-1]["response"]
    assert done["phase"] == "start"
    assert done["segment_id"] == "segment_cold"
    assert done["fallback"] is False
    assert "10:30~10:40" in done["text_description"]
    assert "19.2~19.6 °C" in done["text_description"]
    assert done["llm"]["extra"]["segment_validation"]["status"] == "ok"


def test_temperature_segment_description_prompt_allows_natural_rephrasing():
    from tsfm_playground.app import _temperature_segment_llm_prompt
    from tsfm_playground.schemas import TemperatureAnomalySegmentDescriptionRequest

    body = TemperatureAnomalySegmentDescriptionRequest(
        phase="start",
        series_name="temperature_living",
        segment={
            "segment_id": "segment_hot",
            "start_index": 5,
            "end_index": 6,
            "time_range": "08:57",
            "direction": "rise",
            "observed_min": 33.0,
            "observed_max": 33.0,
            "max_breach_delta_c": 8.2,
            "severity": "critical",
            "severity_reason": "위험 기준은 기준 이탈 3.0 °C 이상입니다.",
        },
        assessment={"band": {"basis_label": "TSFM 예측 구간"}},
        occupancy_context={
            "average_p_occupy": 0.08,
            "occupied_point_ratio": 0.0,
            "events": [{"label": "LEAVE_HOME_LAST", "type": "leave"}],
        },
    )

    prompt = _temperature_segment_llm_prompt(body)
    facts = prompt["user"]["facts"]
    contract = prompt["user"]["output_contract"]

    assert prompt["schema_version"] == "temperature_realtime_segment_prompt.v6"
    assert "2~4개의 완성된" in prompt["user"]["instruction"]
    assert "그대로 복사할 필요는 없다" in prompt["user"]["instruction"]
    assert facts["response_mode"]["length"] == "2~4 complete Korean sentences"
    assert facts["response_mode"]["detail_level"] == "operator_note_not_terse_summary"
    assert "전보식 요약" in facts["writing_guidance"]["avoid"]
    assert "fact_fields_to_preserve" in facts["narrative_plan"]["sentence_order"][0]
    assert "must_use_exact_fields" not in json.dumps(facts, ensure_ascii=False)
    assert facts["occupancy_guidance"]["state_scope"] == "이 이상온도 구간/이벤트 시점 기준"
    assert facts["occupancy_guidance"]["preferred_sentence"] == (
        "상승 방향의 위험 구간이므로 과열 등 안전 위험 가능성을 배제하지 않고 "
        "즉시 확인 대상으로 다룹니다."
    )
    assert facts["occupancy_guidance"]["user_presence_phrase"] == "사용자 부재중으로 추정"
    assert facts["occupancy_guidance"]["recommended_action_phrase"] == (
        "원격 알림 및 실내 상태 점검을 우선"
    )
    assert facts["occupancy_guidance"]["notification_phrase"] == "사용자 알림 전송 대상"
    assert facts["exact_output_values"]["severity_summary"] == "위험 수준으로 표시되었습니다."
    assert facts["exact_output_values"]["temperature_judgment_phrase"] == (
        "TSFM 예측 구간보다 최대 8.2 °C 높아 이상 온도로 판단합니다."
    )
    assert facts["exact_output_values"]["severity_judgment_phrase"] == (
        "TSFM 예측 구간 대비 최대 8.2 °C 높아 위험 수준으로 판단됩니다."
    )
    assert "severity_reason" not in facts["exact_output_values"]
    assert facts["exact_output_values"]["safety_escalation"] == (
        "상승 방향의 위험 구간이므로 과열 등 안전 위험 가능성을 배제하지 않고 "
        "즉시 확인 대상으로 다룹니다."
    )
    assert facts["safety_escalation_policy"]["level"] == "safety_watch"
    assert "안전 위험 가능성과 즉시 알림/현장 확인 우선순위" in contract["must_address"]
    assert facts["occupancy_guidance"]["subject_rule"] == (
        "재실/부재 상태의 주어는 온도 자체가 아니라 이상 구간 또는 당시 실내 상태다."
    )
    assert "forbidden_phrases" not in facts["occupancy_guidance"]
    prompt_json = json.dumps(prompt, ensure_ascii=False)
    assert "현재 커서" not in prompt_json
    assert "즉시 확인 대상으로 다룹니다" in prompt_json
    assert "사용자 알림 전송 대상" in prompt_json
    assert "알림 전송 결과가 없으면" in prompt_json
    assert "phrase_materials" in facts["writing_guidance"]
    assert "다른 시점이나 전체 타임라인" in prompt_json
    assert "기준 이탈 3.0 °C" not in prompt_json
    assert "위험 기준은 기준 이탈" not in prompt_json
    assert contract["may_rephrase_exact_values"] is True
    assert contract["writing_guidance"]["avoid_terse_summary"] is True
    assert "must_copy_exact_values" not in contract


def test_temperature_segment_description_rejects_threshold_detail():
    from tsfm_playground.llm import LlmResult

    class ThresholdDetailLlm:
        def generate(self, _prompt):
            return LlmResult(
                status="generated",
                provider="fake",
                model_id="threshold-detail",
                text=(
                    "08:57에 이상 시작 이벤트가 확인되었습니다. 관측 온도는 33.0 °C이며 "
                    "TSFM 예측 구간 대비 상승 방향으로 기준보다 최대 8.2 °C 높음입니다. "
                    "위험 기준은 기준 이탈 3.0 °C 이상입니다."
                ),
            )

    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.01, 0.5, 0.99], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = {
        "phase": "start",
        "fallback_enabled": True,
        "series_name": "temperature_living",
        "segment": {
            "segment_id": "segment_hot",
            "start_index": 5,
            "end_index": 5,
            "time_range": "08:57",
            "direction": "rise",
            "observed_min": 33.0,
            "observed_max": 33.0,
            "max_breach_delta_c": 8.2,
            "severity": "critical",
            "severity_reason": "위험 기준은 기준 이탈 3.0 °C 이상입니다.",
        },
        "assessment": {"band": {"basis_label": "TSFM 예측 구간"}},
    }

    with TestClient(app) as test_client:
        app.state.llm_manager = ThresholdDetailLlm()
        resp = test_client.post(
            "/api/usecases/temperature_anomaly/segment-description",
            json=payload,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["fallback"] is True
    assert "위험 수준으로 표시되었습니다." in body["text_description"]
    assert "기준 이탈 3.0 °C" not in body["text_description"]
    assert "위험 기준" not in body["text_description"]
    validation = body["llm"]["extra"]["segment_validation"]
    assert validation["status"] == "invalid"
    assert validation["reason"] == "over_specific_threshold"
    assert validation["force_fallback"] is True


def test_temperature_segment_description_softens_occupied_start_attention():
    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.01, 0.5, 0.99], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = {
        "phase": "start",
        "series_name": "temperature_living",
        "segment": {
            "segment_id": "segment_cold",
            "start_index": 5,
            "end_index": 5,
            "time_range": "00:16",
            "direction": "drop",
            "observed_min": 22.8,
            "observed_max": 22.8,
            "max_breach_delta_c": 2.0,
            "severity": "warning",
            "severity_reason": "TSFM 예측 구간보다 낮은 온도가 감지되었습니다.",
        },
        "assessment": {"band": {"basis_label": "TSFM 예측 구간"}},
        "occupancy_context": {
            "threshold": 0.5,
            "start_index": 5,
            "end_index": 6,
            "average_p_occupy": 0.94,
            "occupied_point_ratio": 1.0,
        },
    }

    with TestClient(app) as test_client:
        resp = test_client.post(
            "/api/usecases/temperature_anomaly/segment-description",
            json=payload,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["fallback"] is False
    assert "사용자 방해를 최소화" in body["text_description"]
    assert "체감 불편 여부" in body["text_description"]
    assert "즉시 안내" not in body["text_description"]
    assert "즉시 알림" not in body["text_description"]


def test_temperature_segment_description_allows_immediate_safety_escalation():
    from tsfm_playground.llm import LlmResult

    class SafetySegmentLlm:
        def generate(self, _prompt):
            return LlmResult(
                status="generated",
                provider="fake",
                model_id="safety-segment",
                text=(
                    "15:11에 이상 시작 이벤트가 확인되었습니다. 관측 온도는 46.0 °C이며 "
                    "TSFM 예측 구간 대비 상승 방향으로 기준보다 최대 12.0 °C 높음입니다. "
                    "연기 감지 입력이 함께 있어 화재 가능성을 배제하지 않고 즉시 알림과 "
                    "현장 확인을 우선합니다."
                ),
            )

    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.01, 0.5, 0.99], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = {
        "phase": "start",
        "fallback_enabled": True,
        "series_name": "temperature_living",
        "segment": {
            "segment_id": "segment_hot",
            "start_index": 5,
            "end_index": 5,
            "time_range": "15:11",
            "direction": "rise",
            "observed_min": 46.0,
            "observed_max": 46.0,
            "max_breach_delta_c": 12.0,
            "severity": "critical",
            "context_note": "연기 감지 입력",
        },
        "assessment": {"band": {"basis_label": "TSFM 예측 구간"}},
        "occupancy_context": {
            "threshold": 0.5,
            "start_index": 5,
            "end_index": 5,
            "average_p_occupy": 0.96,
            "occupied_point_ratio": 1.0,
        },
    }

    with TestClient(app) as test_client:
        app.state.llm_manager = SafetySegmentLlm()
        resp = test_client.post(
            "/api/usecases/temperature_anomaly/segment-description",
            json=payload,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["fallback"] is False
    assert "화재 가능성을 배제하지 않고" in body["text_description"]
    assert "즉시 알림" in body["text_description"]
    assert body["llm"]["extra"]["segment_validation"]["status"] == "ok"


def test_temperature_segment_description_prompt_keeps_mixed_occupancy_distinct():
    from tsfm_playground.app import _temperature_segment_llm_prompt
    from tsfm_playground.schemas import TemperatureAnomalySegmentDescriptionRequest

    body = TemperatureAnomalySegmentDescriptionRequest(
        phase="end",
        series_name="temperature_living",
        segment={
            "segment_id": "segment_hot",
            "start_index": 5,
            "end_index": 8,
            "time_range": "10:30~11:00",
            "duration_text": "30분",
            "direction": "rise",
            "observed_min": 27.2,
            "observed_max": 33.0,
            "max_breach_delta_c": 6.9,
        },
        assessment={"band": {"basis_label": "TSFM 예측 구간"}},
        occupancy_context={
            "average_p_occupy": 0.5,
            "occupied_point_ratio": 0.5,
            "threshold": 0.5,
        },
    )

    prompt = _temperature_segment_llm_prompt(body)
    facts = prompt["user"]["facts"]
    prompt_json = json.dumps(prompt, ensure_ascii=False)

    assert facts["occupancy_context"]["state"] == "mixed"
    assert facts["occupancy_guidance"]["state_label"].startswith("재실/부재 혼재")
    assert "비재실 가능성이 높았습니다" not in prompt_json


def test_temperature_segment_description_endpoint_accepts_semantic_llm_text():
    from tsfm_playground.llm import LlmResult

    semantic_text = (
        "10시 30분부터 10시 40분까지 이상 구간이 시작됐고, "
        "관측 온도는 19.2도에서 19.6도 사이였습니다. "
        "기준보다 최대 1.4도 낮았습니다."
    )

    class SemanticSegmentLlm:
        def generate(self, _prompt):
            return LlmResult(
                status="generated",
                provider="fake",
                model_id="semantic-segment",
                text=semantic_text,
            )

    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.01, 0.5, 0.99], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = {
        "phase": "start",
        "series_name": "temperature_living",
        "segment": {
            "segment_id": "segment_cold",
            "start_index": 5,
            "end_index": 6,
            "time_range": "10:30~10:40",
            "direction": "drop",
            "observed_min": 19.2,
            "observed_max": 19.6,
            "max_breach_delta_c": 1.4,
        },
        "assessment": {"band": {"basis_label": "TSFM 예측 구간"}},
    }

    with TestClient(app) as test_client:
        app.state.llm_manager = SemanticSegmentLlm()
        resp = test_client.post(
            "/api/usecases/temperature_anomaly/segment-description",
            json=payload,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["fallback"] is False
    assert body["text_description"] == semantic_text
    assert body["llm"]["extra"]["segment_validation"]["status"] == "ok"
    assert body["llm"]["extra"]["segment_fallback_enabled"] is False
    assert body["llm"]["extra"]["segment_fallback_applied"] is False
    assert "segment_original_text" not in body["llm"]["extra"]


def test_temperature_segment_description_endpoint_keeps_invalid_llm_text_by_default():
    from tsfm_playground.llm import LlmResult

    class BadSegmentLlm:
        def generate(self, _prompt):
            return LlmResult(
                status="generated",
                provider="fake",
                model_id="bad-segment",
                text="이상온도 설명입니다.",
            )

    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.01, 0.5, 0.99], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = {
        "phase": "start",
        "series_name": "temperature_living",
        "segment": {
            "segment_id": "segment_cold",
            "start_index": 5,
            "end_index": 6,
            "time_range": "10:30~10:40",
            "direction": "drop",
            "observed_min": 19.2,
            "observed_max": 19.6,
            "max_breach_delta_c": 1.4,
        },
        "assessment": {"band": "malformed"},
    }

    with TestClient(app) as test_client:
        app.state.llm_manager = BadSegmentLlm()
        resp = test_client.post(
            "/api/usecases/temperature_anomaly/segment-description",
            json=payload,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["fallback"] is False
    assert body["text_description"] == "이상온도 설명입니다."
    validation = body["llm"]["extra"]["segment_validation"]
    assert validation["status"] == "invalid"
    assert validation["reason"] == "missing_required_exact_values"
    assert validation["missing"] == [
        "phase_label",
        "time_range",
        "observed_temperature",
        "temperature_deviation",
    ]
    assert body["llm"]["extra"]["segment_fallback_enabled"] is False
    assert body["llm"]["extra"]["segment_fallback_applied"] is False
    assert "segment_original_text" not in body["llm"]["extra"]


def test_temperature_segment_description_rejects_ambiguous_occupancy_transition():
    from tsfm_playground.llm import LlmResult

    bad_text = (
        "15:11~16:11 구간 동안 27.2~33.0 °C의 온도를 관측하며, "
        "상승 방향으로 기준보다 최대 6.9 °C 이상 벗어남했습니다. "
        "이는 TSFM 예측 구간보다 6.9 °C 높은 위험 기준을 초과하여, "
        "3.0 °C 이상으로 위험 구간으로 분류되었습니다. "
        "현재 커서 상태는 재실/부재 혼재이며, "
        "이 이상 구간 당시에는 비재실 가능성이 높았습니다. "
        "이후 실내 상태 기록과 장시간 방치 여부를 후속 점검으로 확인하겠습니다."
    )

    class AmbiguousOccupancySegmentLlm:
        def generate(self, _prompt):
            return LlmResult(
                status="generated",
                provider="fake",
                model_id="ambiguous-occupancy-segment",
                text=bad_text,
            )

    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.01, 0.5, 0.99], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = {
        "phase": "end",
        "series_name": "temperature_living",
        "segment": {
            "segment_id": "segment_hot",
            "start_index": 512,
            "end_index": 569,
            "time_range": "15:11~16:11",
            "duration_text": "1시간",
            "direction": "rise",
            "observed_min": 27.2,
            "observed_max": 33.0,
            "max_breach_delta_c": 6.9,
            "severity": "critical",
            "severity_reason": "위험 기준은 기준 이탈 3.0 °C 이상입니다.",
        },
        "assessment": {
            "series_id": "living",
            "series_name": "temperature_living",
            "band": {"basis_label": "TSFM 예측 구간"},
        },
        "occupancy_context": {
            "source_id": "occupancy_probability_tmp_csv_temperature_grid",
            "threshold": 0.5,
            "start_index": 512,
            "end_index": 570,
            "average_p_occupy": 0.03,
            "occupied_point_ratio": 0.0,
            "events": [
                {
                    "timestamp": "2026-04-24T14:55:00",
                    "label": "LEAVE_HOME_LAST",
                    "type": "leave",
                    "p_occupy": 0.04,
                }
            ],
        },
    }

    with TestClient(app) as test_client:
        app.state.llm_manager = AmbiguousOccupancySegmentLlm()
        resp = test_client.post(
            "/api/usecases/temperature_anomaly/segment-description",
            json=payload,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["fallback"] is True
    assert body["text_description"] != bad_text
    assert "이 구간 내 비재실 가능성이 높았으며" in body["text_description"]
    assert "현재 커서" not in body["text_description"]
    assert "재실/부재 혼재" not in body["text_description"]
    validation = body["llm"]["extra"]["segment_validation"]
    assert validation["status"] == "invalid"
    assert validation["reason"] == "ambiguous_occupancy_state"
    assert validation["force_fallback"] is True
    assert "현재 커서" in validation["forbidden_phrases"]
    assert body["llm"]["extra"]["segment_fallback_enabled"] is False
    assert body["llm"]["extra"]["segment_fallback_applied"] is True
    assert body["llm"]["extra"]["segment_original_text"] == bad_text


def test_temperature_segment_description_rejects_occupancy_as_temperature_property():
    from tsfm_playground.llm import LlmResult

    bad_text = (
        "15:11~16:11 동안 27.2~33.0 °C의 상승 구간이 발생하며, "
        "TSFM 예측 구간보다 최대 6.9 °C 벗어난 위험 기준을 초과했습니다. "
        "이 이상 온도는 비재실 가능성이 높습니다."
    )

    class TemperatureSubjectOccupancyLlm:
        def generate(self, _prompt):
            return LlmResult(
                status="generated",
                provider="fake",
                model_id="temperature-subject-occupancy",
                text=bad_text,
            )

    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.01, 0.5, 0.99], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = {
        "phase": "end",
        "series_name": "temperature_living",
        "segment": {
            "segment_id": "segment_hot",
            "start_index": 512,
            "end_index": 569,
            "time_range": "15:11~16:11",
            "duration_text": "1시간",
            "direction": "rise",
            "observed_min": 27.2,
            "observed_max": 33.0,
            "max_breach_delta_c": 6.9,
            "severity": "critical",
            "severity_reason": "위험 기준은 기준 이탈 3.0 °C 이상입니다.",
        },
        "assessment": {
            "series_id": "living",
            "series_name": "temperature_living",
            "band": {"basis_label": "TSFM 예측 구간"},
        },
        "occupancy_context": {
            "source_id": "occupancy_probability_tmp_csv_temperature_grid",
            "threshold": 0.5,
            "start_index": 512,
            "end_index": 570,
            "average_p_occupy": 0.03,
            "occupied_point_ratio": 0.0,
        },
    }

    with TestClient(app) as test_client:
        app.state.llm_manager = TemperatureSubjectOccupancyLlm()
        resp = test_client.post(
            "/api/usecases/temperature_anomaly/segment-description",
            json=payload,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["fallback"] is True
    assert body["text_description"] != bad_text
    assert "이 구간 내 비재실 가능성이 높았으며" in body["text_description"]
    assert "이상 온도는 비재실" not in body["text_description"]
    validation = body["llm"]["extra"]["segment_validation"]
    assert validation["status"] == "invalid"
    assert validation["reason"] == "ambiguous_occupancy_state"
    assert validation["force_fallback"] is True
    assert "이상 온도는 비재실" in validation["forbidden_phrases"]


def test_temperature_segment_description_rejects_unbacked_notification_claim():
    from tsfm_playground.llm import LlmResult

    bad_text = (
        "15:11~16:11 동안 27.2~33.0 °C 범위의 이상 온도 구간 종료 이벤트가 "
        "확인되었습니다. TSFM 예측 구간보다 최대 6.9 °C 높아 위험 수준으로 "
        "판단됩니다. 사용자 부재중 높은 이상 온도가 감지되어 사용자 핸드폰으로 "
        "알림을 보냅니다."
    )

    class NotificationClaimSegmentLlm:
        def generate(self, _prompt):
            return LlmResult(
                status="generated",
                provider="fake",
                model_id="notification-claim-segment",
                text=bad_text,
            )

    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.01, 0.5, 0.99], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = {
        "phase": "end",
        "series_name": "temperature_living",
        "segment": {
            "segment_id": "segment_hot",
            "start_index": 512,
            "end_index": 569,
            "time_range": "15:11~16:11",
            "duration_text": "1시간",
            "direction": "rise",
            "observed_min": 27.2,
            "observed_max": 33.0,
            "max_breach_delta_c": 6.9,
            "severity": "critical",
        },
        "assessment": {
            "series_id": "living",
            "series_name": "temperature_living",
            "band": {"basis_label": "TSFM 예측 구간"},
        },
        "occupancy_context": {
            "source_id": "occupancy_probability_tmp_csv_temperature_grid",
            "threshold": 0.5,
            "start_index": 512,
            "end_index": 570,
            "average_p_occupy": 0.03,
            "occupied_point_ratio": 0.0,
        },
    }

    with TestClient(app) as test_client:
        app.state.llm_manager = NotificationClaimSegmentLlm()
        resp = test_client.post(
            "/api/usecases/temperature_anomaly/segment-description",
            json=payload,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["fallback"] is True
    assert body["text_description"] != bad_text
    assert "알림을 보냅니다" not in body["text_description"]
    validation = body["llm"]["extra"]["segment_validation"]
    assert validation["status"] == "invalid"
    assert validation["reason"] == "unsupported_notification_claim"
    assert validation["force_fallback"] is True
    assert any("알림을 보냅니다" in phrase for phrase in validation["forbidden_phrases"])


def test_temperature_segment_description_endpoint_falls_back_when_enabled():
    from tsfm_playground.llm import LlmResult

    class BadSegmentLlm:
        def generate(self, _prompt):
            return LlmResult(
                status="generated",
                provider="fake",
                model_id="bad-segment",
                text="이상온도 설명입니다.",
            )

    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.01, 0.5, 0.99], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = {
        "phase": "start",
        "fallback_enabled": True,
        "series_name": "temperature_living",
        "segment": {
            "segment_id": "segment_cold",
            "start_index": 5,
            "end_index": 6,
            "time_range": "10:30~10:40",
            "direction": "drop",
            "observed_min": 19.2,
            "observed_max": 19.6,
            "max_breach_delta_c": 1.4,
        },
        "assessment": {"band": "malformed"},
    }

    with TestClient(app) as test_client:
        app.state.llm_manager = BadSegmentLlm()
        resp = test_client.post(
            "/api/usecases/temperature_anomaly/segment-description",
            json=payload,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["fallback"] is True
    assert body["text_description"].startswith("10:30~10:40에 이상온도 구간이 시작되었습니다.")
    assert "temperature_living" not in body["text_description"]
    assert "정상 기준 구간 대비 하락 방향으로 기준보다 최대 1.4 °C" in body["text_description"]
    validation = body["llm"]["extra"]["segment_validation"]
    assert validation["status"] == "invalid"
    assert validation["reason"] == "missing_required_exact_values"
    assert body["llm"]["extra"]["segment_fallback_enabled"] is True
    assert body["llm"]["extra"]["segment_fallback_applied"] is True
    assert body["llm"]["extra"]["segment_original_text"] == "이상온도 설명입니다."


def test_temperature_anomaly_forecast_request_regularizes_irregular_context_timestamps():
    from tsfm_playground.schemas import TemperatureAnomalyUsecaseRequest, TimeSeriesIn
    from tsfm_playground.usecases import temperature_anomaly_forecast_request

    req = TemperatureAnomalyUsecaseRequest(
        series=[
            TimeSeriesIn(
                id="living",
                name="temperature_living",
                values=[21.5, 21.5, 21.5, 21.5, 21.5, 19.7, 19.8, 21.5],
                timestamps=[
                    "2026-04-12T09:40:00",
                    "2026-04-12T09:45:00",
                    "2026-04-12T09:50:00",
                    "2026-04-12T09:55:00",
                    "2026-04-12T10:00:00",
                    "2026-04-12T10:00:42",
                    "2026-04-12T10:05:00",
                    "2026-04-12T10:10:00",
                ],
            )
        ],
        target_start_index=5,
        target_end_index=7,
        context_length=5,
        quantiles=[0.01, 0.5, 0.99],
        target_series_id="living",
    )

    forecast_req = temperature_anomaly_forecast_request(req, model_id="chronos2-amazon")

    assert [series.id for series in forecast_req.series] == [
        "living__target_5",
        "living__target_6",
    ]
    assert forecast_req.series[0].timestamps == [
        "2026-04-12T09:35:42",
        "2026-04-12T09:40:42",
        "2026-04-12T09:45:42",
        "2026-04-12T09:50:42",
        "2026-04-12T09:55:42",
    ]
    assert forecast_req.series[1].timestamps == [
        "2026-04-12T09:40:00",
        "2026-04-12T09:45:00",
        "2026-04-12T09:50:00",
        "2026-04-12T09:55:00",
        "2026-04-12T10:00:00",
    ]


def test_temperature_anomaly_forecast_request_preserves_non_chronos_timestamps():
    from tsfm_playground.schemas import TemperatureAnomalyUsecaseRequest, TimeSeriesIn
    from tsfm_playground.usecases import temperature_anomaly_forecast_request

    req = TemperatureAnomalyUsecaseRequest(
        series=[
            TimeSeriesIn(
                id="living",
                name="temperature_living",
                values=[21.5, 21.5, 21.5, 21.5, 21.5, 19.7, 19.8, 21.5],
                timestamps=[
                    "2026-04-12T09:40:00",
                    "2026-04-12T09:45:00",
                    "2026-04-12T09:50:00",
                    "2026-04-12T09:55:00",
                    "2026-04-12T10:00:00",
                    "2026-04-12T10:00:42",
                    "2026-04-12T10:05:00",
                    "2026-04-12T10:10:00",
                ],
            )
        ],
        target_start_index=5,
        target_end_index=7,
        context_length=5,
        quantiles=[0.01, 0.5, 0.99],
        target_series_id="living",
    )

    forecast_req = temperature_anomaly_forecast_request(req, model_id="fake")

    assert forecast_req.series[1].timestamps == [
        "2026-04-12T09:45:00",
        "2026-04-12T09:50:00",
        "2026-04-12T09:55:00",
        "2026-04-12T10:00:00",
        "2026-04-12T10:00:42",
    ]


def test_temperature_anomaly_usecase_infer_honors_explicit_target_series(client):
    payload = _temperature_anomaly_usecase_infer_payload()
    payload["series"] = [
        {
            "id": "ambient",
            "name": "ambient_temperature",
            "values": [20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0],
        },
        *payload["series"],
    ]

    resp = client.post("/api/usecases/temperature_anomaly/infer", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["raw"]["anomaly_inference"]["series_id"] == "living"
    assert body["raw"]["anomaly_inference"]["series_name"] == "temperature_living"
    assert body["input_echo"][0]["id"] == "living"
    assert body["raw"]["anomaly_point_events"][0]["value"] == 19.7


def test_temperature_anomaly_usecase_infer_stream_runs_forecast_stage():
    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.01, 0.5, 0.99], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = _temperature_anomaly_usecase_infer_payload()

    with TestClient(app) as test_client:
        resp = test_client.post("/api/usecases/temperature_anomaly/infer/stream", json=payload)

    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    event_names = [event["event"] for event in events]
    progress_events = [event for event in events if event["event"] == "forecast_progress"]
    assert len(progress_events) == 4
    assert [event["current"] for event in progress_events] == [0, 1, 1, 2]
    assert {event["total"] for event in progress_events} == {2}
    assert progress_events[0]["message"] == "이상 탐지 진행 중 1/2 · 0%"
    assert progress_events[-1]["percent"] == 100
    assert progress_events[-1]["masked_point_count"] == 2
    assert progress_events[-1]["message"] == "이상 탐지 진행 중 2/2 · 100% · 마스킹 2개"
    assert "forecast" in event_names
    assert event_names.index("forecast_progress") < event_names.index("forecast")
    assert event_names.index("forecast") < event_names.index("usecase")
    assert "usecase" in event_names
    assert "llm_start" in event_names
    assert "llm_delta" in event_names
    assert event_names[-1] == "done"
    done = events[-1]["response"]
    assert done["raw"]["llm"]["status"] == "generated"
    assert done["forecast"]["backend"] == "fake"
    assert done["raw"]["detector"] == "rolling-forecast-quantile-band"


def test_temperature_anomaly_usecase_infer_stream_can_skip_llm():
    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.01, 0.5, 0.99], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = _temperature_anomaly_usecase_infer_payload()

    with TestClient(app) as test_client:
        resp = test_client.post(
            "/api/usecases/temperature_anomaly/infer/stream?llm=false",
            json=payload,
        )

    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    event_names = [event["event"] for event in events]
    assert "forecast" not in event_names
    assert "usecase" not in event_names
    assert "llm_start" not in event_names
    assert "llm_delta" not in event_names
    assert "llm_done" not in event_names
    assert event_names.count("done") == 1
    assert event_names[-1] == "done"
    done = events[-1]["response"]
    assert "llm" not in done["raw"]
    assert done["raw"]["detector"] == "rolling-forecast-quantile-band"
    assert done["raw"]["llm_prompt"]["user"]["facts"]["scenario"] == (
        "temperature_forecast_band_anomaly"
    )


def test_temperature_anomaly_infer_endpoint_slides_fixed_context(client):
    payload = _temperature_inference_payload()
    source = payload["model_options"]["temperature_context"]["source_series"][0]
    request_body = {
        "series": [source],
        "target_start_index": 5,
        "target_end_index": 7,
        "context_length": 5,
        "quantiles": [0.01, 0.5, 0.99],
        "target_series_id": "living",
        "target_series_name": "temperature_living",
    }

    resp = client.post("/api/anomaly/temperature/infer", json=request_body)

    assert resp.status_code == 200
    body = resp.json()
    assert body["method"] == "sliding_context_quantile_band"
    assert body["context_windows"] == [
        {"target_index": 5, "context_start_index": 0, "context_end_index": 5},
        {"target_index": 6, "context_start_index": 1, "context_end_index": 6},
    ]
    assert len(body["comparisons"]) == 2
    assert all("forecast_median" not in item for item in body["comparisons"])


def test_temperature_anomaly_infer_endpoint_applies_min_breach_margin(client):
    request_body = {
        "series": [
            {
                "id": "living",
                "name": "temperature_living",
                "values": [20.0, 20.0, 20.0, 20.0, 20.0, 20.2],
            }
        ],
        "target_start_index": 5,
        "target_end_index": 6,
        "context_length": 5,
        "quantiles": [0.01, 0.5, 0.99],
        "target_series_id": "living",
    }

    margin_resp = client.post(
        "/api/anomaly/temperature/infer",
        json={**request_body, "min_breach_c": 0.3},
    )
    sensitive_resp = client.post(
        "/api/anomaly/temperature/infer",
        json={**request_body, "min_breach_c": 0.05},
    )

    assert margin_resp.status_code == 200
    margin_body = margin_resp.json()
    assert margin_body["comparisons"][0]["direction"] == "normal"
    assert margin_body["anomaly_point_count"] == 0
    assert margin_body["raw"]["min_breach_c"] == 0.3
    assert sensitive_resp.status_code == 200
    sensitive_body = sensitive_resp.json()
    assert sensitive_body["comparisons"][0]["direction"] == "rise"
    assert sensitive_body["anomaly_point_count"] == 1
    assert sensitive_body["raw"]["min_breach_c"] == 0.05


def test_temperature_anomaly_forecast_comparison_applies_min_breach_margin():
    forecast = ForecastResponse(
        forecasts=[
            ForecastSeriesOut(
                id="living__target_5",
                name="temperature_living",
                point=[20.0],
                quantiles={"0.01": [19.9], "0.5": [20.0], "0.99": [20.1]},
            )
        ],
        input_echo=[],
        backend="fake",
        prep_time_s=0.0,
        forecast_time_s=0.0,
    )
    request = TemperatureAnomalyUsecaseRequest(
        series=[
            {
                "id": "living",
                "name": "temperature_living",
                "values": [20.0, 20.0, 20.0, 20.0, 20.0, 20.2],
            }
        ],
        target_start_index=5,
        target_end_index=6,
        context_length=5,
        quantiles=[0.01, 0.5, 0.99],
        target_series_id="living",
    )

    default_comparison = temperature_anomaly_forecast_comparison(
        request,
        forecast,
        target_index=5,
    )
    explicit_comparison = temperature_anomaly_forecast_comparison(
        request.model_copy(update={"min_breach_c": 0.05}),
        forecast,
        target_index=5,
    )

    assert default_comparison["direction"] == "normal"
    assert default_comparison["breach_delta_c"] == 0.0
    assert explicit_comparison["direction"] == "rise"
    assert explicit_comparison["breach_delta_c"] > 0.09


def test_temperature_anomaly_infer_endpoint_rejects_unknown_target_series(client):
    payload = _temperature_inference_payload()
    source = payload["model_options"]["temperature_context"]["source_series"][0]
    request_body = {
        "series": [source],
        "target_start_index": 5,
        "target_end_index": 7,
        "context_length": 5,
        "quantiles": [0.01, 0.5, 0.99],
        "target_series_id": "unknown-room",
    }

    resp = client.post("/api/anomaly/temperature/infer", json=request_body)

    assert resp.status_code == 422
    assert "target_series_id" in resp.json()["detail"]


def test_temperature_inference_rejects_target_span_mismatch(client):
    payload = _temperature_inference_payload()
    payload["model_options"]["temperature_context"]["anomaly_inference"]["target_end_index"] = 8

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 422
    assert "target span must match actual_window" in resp.json()["detail"]


def test_temperature_inference_rejects_missing_actual_window(client):
    payload = _temperature_inference_payload()
    del payload["model_options"]["temperature_context"]["actual_window"]

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 422
    assert "actual_window" in resp.json()["detail"]


def test_temperature_inference_rejects_out_of_range_target(client):
    payload = _temperature_inference_payload()
    temperature_context = payload["model_options"]["temperature_context"]
    temperature_context["actual_window"]["start_index"] = 7
    temperature_context["actual_window"]["values"] = [19.7, 19.8]
    temperature_context["actual_window"]["timestamps"] = [
        "2026-04-12T10:50:00",
        "2026-04-12T11:00:00",
    ]
    temperature_context["anomaly_inference"]["target_start_index"] = 7
    temperature_context["anomaly_inference"]["target_end_index"] = 9

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 422
    assert "outside the source series" in resp.json()["detail"]


def test_temperature_usecase_keeps_multiple_anomaly_segments_for_llm(client):
    full_timestamps = [
        "2026-04-12T09:40:00",
        "2026-04-12T09:50:00",
        "2026-04-12T10:00:00",
        "2026-04-12T10:10:00",
        "2026-04-12T10:20:00",
        "2026-04-12T10:30:00",
        "2026-04-12T10:40:00",
        "2026-04-12T10:50:00",
        "2026-04-12T11:00:00",
        "2026-04-12T11:10:00",
        "2026-04-12T11:20:00",
    ]
    payload = {
        "series": [
            {
                "id": "living",
                "name": "temperature_living",
                "values": [21.5, 21.5, 21.5, 21.5, 21.5],
                "timestamps": full_timestamps[:5],
            }
        ],
        "horizon": 6,
        "quantiles": [0.01, 0.5, 0.99],
        "context": {
            "mode": "range",
            "start_index": 0,
            "end_index": 5,
            "original_lengths": {"living": 11},
        },
        "model_options": {
            "temperature_context": {
                "scenario_tag": "ventilation",
                "actual_window": {
                    "series_id": "living",
                    "series_name": "temperature_living",
                    "start_index": 5,
                    "values": [19.7, 19.7, 21.5, 23.8, 23.8, 21.5],
                    "timestamps": full_timestamps[5:],
                },
                "events": [
                    {
                        "type": "window_open",
                        "label": "거실 창문 열림",
                        "timestamp": "2026-04-12T10:30:00",
                    }
                ],
            }
        },
    }

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "warning"
    assert body["label"] == "2 anomaly"
    assert body["confidence"] is None
    assert "2개 구간 (1구간 10분간, 2구간 10분간)" in body["text_description"]
    raw = body["raw"]["anomaly_inference"]
    assert raw["anomaly_segment_count"] == 2
    assert raw["anomaly_point_count"] == 4
    assert [event["index"] for event in raw["segments"]] == [5, 8]
    assert [event["index"] for event in raw["point_events"]] == [5, 6, 8, 9]
    assert [
        (
            item["index_range"],
            item["time_range"],
            item["direction"],
            item["observed_min"],
            item["observed_max"],
            item["max_breach_score"],
            item["max_breach_delta_c"],
        )
        for item in raw["segment_summaries"]
    ] == [
        ("step 5~6", "10:30~10:40", "drop", 19.7, 19.7, 8.5, 1.7),
        ("step 8~9", "11:00~11:10", "rise", 23.8, 23.8, 1.277778, 2.3),
    ]
    assert "confidence_basis" not in body["raw"]
    facts = body["raw"]["llm_prompt"]["user"]["facts"]
    assert len(facts["anomaly_segments"]) == 2
    assert facts["anomaly_segments"][0]["direction_label"] == "하락"
    assert facts["anomaly_segments"][1]["direction_label"] == "상승"
    assert (
        facts["exact_output_values"]["anomaly_duration_summary"]
        == "2개 구간 (1구간 10분간, 2구간 10분간)"
    )
    assert (
        facts["exact_output_values"]["segment_summary"]
        == "1구간 10:30~10:40 10분간 하락 대표 19.7 °C; "
        "2구간 11:00~11:10 10분간 상승 대표 23.8 °C"
    )
    assert (
        facts["exact_output_values"]["segment_evidence_summary"]
        == "1구간 10:30~10:40 관측 19.7 °C, context 기준 범위 "
        "21.4~21.6 °C보다 최대 1.7 °C 낮음; "
        "2구간 11:00~11:10 관측 23.8 °C, context 기준 범위 "
        "19.7~21.5 °C보다 최대 2.3 °C 높음"
    )


def test_temperature_aircon_context_changes_llm_cause_candidate(client):
    full_timestamps = [
        "2026-04-12T09:40:00",
        "2026-04-12T09:50:00",
        "2026-04-12T10:00:00",
        "2026-04-12T10:10:00",
        "2026-04-12T10:20:00",
        "2026-04-12T10:30:00",
        "2026-04-12T10:40:00",
        "2026-04-12T10:50:00",
        "2026-04-12T11:00:00",
        "2026-04-12T11:10:00",
        "2026-04-12T11:20:00",
    ]
    payload = {
        "series": [
            {
                "id": "living",
                "name": "temperature_living",
                "values": [21.5, 21.5, 21.5, 21.5, 21.5],
                "timestamps": full_timestamps[:5],
            }
        ],
        "horizon": 6,
        "quantiles": [0.01, 0.5, 0.99],
        "context": {
            "mode": "range",
            "start_index": 0,
            "end_index": 5,
            "original_lengths": {"living": 11},
        },
        "model_options": {
            "temperature_context": {
                "actual_window": {
                    "series_id": "living",
                    "series_name": "temperature_living",
                    "start_index": 5,
                    "values": [19.7, 19.7, 19.7, 21.5, 21.5, 21.5],
                    "timestamps": full_timestamps[5:],
                },
                "events": [
                    {
                        "type": "aircon_on",
                        "label": "에어컨",
                        "timestamp": "2026-04-12T10:30:00",
                        "description": "에어컨 가동",
                    }
                ],
            }
        },
    }

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    facts = body["raw"]["llm_prompt"]["user"]["facts"]
    assert facts["context_events"][0] == {
        "source": "provided_input_context",
        "event": "에어컨 가동",
        "timestamp": "2026-04-12T10:30:00",
    }
    assert (
        facts["exact_output_values"]["primary_context"]
        == "입력 이벤트 · 10:30 · 에어컨 가동"
    )
    assert (
        facts["exact_output_values"]["cause_candidate"]
        == "에어컨 가동 시점과 온도 하락이 겹쳐 냉방 영향이 우선 검토할 원인 후보입니다."
    )
    assert facts["operator_next_steps"][0]["label"] == "입력 이벤트 확인"
    assert "입력 이벤트와 온도 이탈의 시간 관계" in body["text_description"]
    must_include = body["raw"]["llm_prompt"]["user"]["output_contract"]["must_include"]
    assert "primary_context 또는 주요 context 이벤트" in must_include
    assert "response_template" not in facts["small_llm_guidance"]
    assert "입력 이벤트가 있으면 이벤트명과 이상 시점의 시간 관계를 짧게 연결한다." in facts[
        "small_llm_guidance"
    ]["writing_hints"]


def test_temperature_inference_requires_matching_actual_series(client):
    full_timestamps = [
        "2026-04-12T09:40:00",
        "2026-04-12T09:50:00",
        "2026-04-12T10:00:00",
        "2026-04-12T10:10:00",
        "2026-04-12T10:20:00",
        "2026-04-12T10:30:00",
        "2026-04-12T10:40:00",
        "2026-04-12T10:50:00",
    ]
    payload = {
        "series": [
            {
                "id": "living",
                "name": "temperature_living",
                "values": [21.5, 21.5, 21.5, 21.5],
                "timestamps": full_timestamps[:4],
            }
        ],
        "horizon": 4,
        "quantiles": [0.01, 0.5, 0.99],
        "context": {
            "mode": "range",
            "start_index": 0,
            "end_index": 4,
            "original_lengths": {"living": 8},
        },
        "model_options": {
            "temperature_context": {
                "actual_window": {
                    "series_id": "other-room",
                    "series_name": "temperature_other_room",
                    "start_index": 4,
                    "values": [19.7, 19.7, 19.7, 19.7],
                    "timestamps": full_timestamps[4:],
                }
            }
        },
    }

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 422
    assert "source_series must match actual_window" in resp.json()["detail"]


def test_temperature_anomaly_events_are_not_hidden_by_many_input_events(client):
    full_timestamps = [
        "2026-04-12T09:40:00",
        "2026-04-12T09:50:00",
        "2026-04-12T10:00:00",
        "2026-04-12T10:10:00",
        "2026-04-12T10:20:00",
        "2026-04-12T10:30:00",
        "2026-04-12T10:40:00",
        "2026-04-12T10:50:00",
        "2026-04-12T11:00:00",
        "2026-04-12T11:10:00",
        "2026-04-12T11:20:00",
    ]
    payload = {
        "series": [
            {
                "id": "living",
                "name": "temperature_living",
                "values": [21.5, 21.5, 21.5, 21.5, 21.5],
                "timestamps": full_timestamps[:5],
            }
        ],
        "horizon": 6,
        "quantiles": [0.01, 0.5, 0.99],
        "context": {
            "mode": "range",
            "start_index": 0,
            "end_index": 5,
            "original_lengths": {"living": 11},
        },
        "model_options": {
            "temperature_context": {
                "actual_window": {
                    "series_id": "living",
                    "series_name": "temperature_living",
                    "start_index": 5,
                    "values": [19.7, 19.7, 19.7, 21.5, 21.5, 21.5],
                    "timestamps": full_timestamps[5:],
                },
                "events": [
                    {
                        "type": f"context_event_{index}",
                        "label": f"입력 이벤트 {index}",
                        "timestamp": full_timestamps[min(index, len(full_timestamps) - 1)],
                    }
                    for index in range(10)
                ],
            }
        },
    }

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert len(body["events"]) == 8
    assert body["events"][0]["label"] == "temperature_outlier"
    assert body["events"][0]["source"] == "detected"
    assert body["events"][0]["time_range"] == "10:30~10:40"
    assert [event["source"] for event in body["events"][1:]] == ["input_context"] * 7


def test_temperature_usecase_can_replace_description_with_configured_llm():
    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.01, 0.5, 0.99], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    full_timestamps = [
        "2026-04-12T09:40:00",
        "2026-04-12T09:50:00",
        "2026-04-12T10:00:00",
        "2026-04-12T10:10:00",
        "2026-04-12T10:20:00",
        "2026-04-12T10:30:00",
        "2026-04-12T10:40:00",
        "2026-04-12T10:50:00",
    ]
    payload = {
        "series": [
            {
                "id": "living",
                "name": "temperature_living",
                "values": [21.5, 21.5, 21.5, 21.5, 21.5],
                "timestamps": full_timestamps[:5],
            },
            {
                "id": "bed1",
                "name": "temperature_bed1",
                "values": [21.4, 21.4, 21.4, 21.4, 21.4],
                "timestamps": full_timestamps[:5],
            },
        ],
        "horizon": 3,
        "quantiles": [0.01, 0.5, 0.99],
        "context": {
            "mode": "range",
            "start_index": 0,
            "end_index": 5,
            "original_lengths": {"living": 8, "bed1": 8},
        },
        "model_options": {
            "temperature_context": {
                "scenario_tag": "ventilation",
                "actual_window": {
                    "series_id": "living",
                    "series_name": "temperature_living",
                    "start_index": 5,
                    "values": [19.7, 19.7, 21.5],
                    "timestamps": full_timestamps[5:],
                },
                "comparison": {"series": "temperature_bed1", "temperature_bed1_at_anchor": 21.4},
                "events": [
                    {
                        "type": "window_open",
                        "label": "거실 창문 열림",
                        "timestamp": "2026-04-12T10:30:00",
                    }
                ],
            }
        },
    }

    with TestClient(app) as test_client:
        resp = test_client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["raw"]["llm"]["status"] == "generated"
    assert body["raw"]["llm"]["provider"] == "fake"
    exact = body["raw"]["llm_prompt"]["user"]["facts"]["exact_output_values"]
    assert "이상온도" in body["text_description"]
    assert "확정 원인으로 단정하지 않습니다" in body["text_description"]
    assert exact["representative_time"] in body["text_description"]
    assert "T10:" not in body["text_description"]
    assert exact["observed_temperature"] in body["text_description"]
    assert exact["reference_band"] in body["text_description"]
    assert exact["cause_candidate"] in body["text_description"]
    assert "kWh" not in body["text_description"]
    assert "```" not in body["text_description"]
    assert "{" not in body["text_description"]


def test_temperature_usecase_llm_uses_paired_occupancy_attention():
    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=2, quantiles=[0.01, 0.5, 0.99], max_horizon=2),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = _temperature_inference_payload()
    payload["model_options"]["temperature_context"]["paired_occupancy_probability"] = {
        "source_id": "occupancy_probability_tmp_csv_temperature_grid",
        "threshold": 0.5,
        "start_index": 5,
        "end_index": 7,
        "average_p_occupy": 0.96,
        "occupied_point_ratio": 1.0,
        "events": [
            {
                "timestamp": "2026-04-12T10:20:00",
                "label": "ENTER_HOME_NEW",
                "type": "enter",
                "p_occupy": 0.93,
            }
        ],
    }

    with TestClient(app) as test_client:
        resp = test_client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    facts = body["raw"]["llm_prompt"]["user"]["facts"]
    exact = facts["exact_output_values"]
    assert facts["occupancy_context"]["state"] == "occupied"
    assert facts["occupancy_context"]["events"][0]["label"] == "귀가/재실 전환"
    assert exact["occupancy_state"] == "재실 가능성 높음(평균 재실 확률 96.0%, 재실 판정 100.0%)"
    assert exact["occupancy_attention"] == (
        "재실 가능성이 높아 사용자 방해를 최소화하면서 체감 온도 변화와 "
        "불편 여부를 확인하도록 안내합니다."
    )
    assert exact["occupancy_attention"] in body["text_description"]
    assert "occupancy_attention" in facts["copy_verbatim_contract"]["fields"]
    assert any(step["label"] == "재실 사용자 확인" for step in facts["operator_next_steps"])
    assert "원인이 아니라 재실/부재에 따른 사용자 주의" in json.dumps(
        facts,
        ensure_ascii=False,
    )


def test_temperature_usecase_streams_llm_description():
    settings = Settings(
        backend=BackendSettings(name="fake"),
        forecast=ForecastSettings(horizon=6, quantiles=[0.01, 0.5, 0.99], max_horizon=6),
        llm=LlmSettings(enabled=True, provider="fake", model_id="fake-qwen"),
    )
    app = create_app(settings)
    payload = {
        "series": [
            {
                "id": "living",
                "name": "temperature_living",
                "values": [21.5, 21.5, 21.5, 21.5, 21.5],
            }
        ],
        "horizon": 2,
        "quantiles": [0.01, 0.5, 0.99],
        "context": {
            "mode": "range",
            "start_index": 0,
            "end_index": 5,
            "original_lengths": {"living": 7},
        },
        "model_options": {
            "temperature_context": {
                "actual_window": {
                    "series_id": "living",
                    "series_name": "temperature_living",
                    "start_index": 5,
                    "values": [19.7, 21.5],
                }
            }
        },
    }

    with TestClient(app) as test_client:
        resp = test_client.post("/api/usecases/temperature_anomaly/run/stream", json=payload)

    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    event_names = [event["event"] for event in events]
    assert "llm_start" in event_names
    assert "llm_delta" in event_names
    assert event_names[-1] == "done"
    done = events[-1]["response"]
    assert done["raw"]["llm"]["status"] == "generated"
    assert "이상온도" in done["text_description"]
    exact = done["raw"]["llm_prompt"]["user"]["facts"]["exact_output_values"]
    assert "comparison_channel" not in exact
    assert "없음로" not in done["text_description"]
    assert "temperature_bed1" not in done["text_description"]
    assert "침실" not in done["text_description"]


def test_temperature_usecase_uses_synthetic_context(client):
    payload = {
        "series": [
            {
                "id": "living",
                "name": "temperature_living",
                "values": [21.5, 21.5, 21.5, 21.5, 21.5, 19.7, 19.7, 19.7, 20.9],
                "timestamps": [
                    "2026-04-12T09:40:00",
                    "2026-04-12T09:50:00",
                    "2026-04-12T10:00:00",
                    "2026-04-12T10:10:00",
                    "2026-04-12T10:20:00",
                    "2026-04-12T10:30:00",
                    "2026-04-12T10:40:00",
                    "2026-04-12T10:50:00",
                    "2026-04-12T11:00:00",
                ],
            },
            {
                "id": "bed1",
                "name": "temperature_bed1",
                "values": [21.4] * 9,
                "timestamps": [
                    "2026-04-12T09:40:00",
                    "2026-04-12T09:50:00",
                    "2026-04-12T10:00:00",
                    "2026-04-12T10:10:00",
                    "2026-04-12T10:20:00",
                    "2026-04-12T10:30:00",
                    "2026-04-12T10:40:00",
                    "2026-04-12T10:50:00",
                    "2026-04-12T11:00:00",
                ],
            },
        ],
        "horizon": 2,
        "quantiles": [0.5],
        "model_options": {
            "temperature_context": {
                "source": {
                    "dataset": "synthetic_corpus",
                    "sample_id": "solo-w1w2-2026-04-12_10-39-00-tempanom",
                },
                "observed": {
                    "timestamp": "2026-04-12T10:40:00",
                    "value": 19.7,
                    "anomaly_score": 1.0,
                },
                "expected_range": {"low": 21.41, "median": 21.465, "high": 21.57},
                "comparison": {"temperature_bed1_at_anchor": 21.4},
                "events": [
                    {
                        "type": "window_open",
                        "label": "거실 창문 열림",
                        "timestamp": "2026-04-12T10:30:00",
                    },
                    {
                        "type": "window_closed",
                        "label": "거실 창문 닫힘",
                        "timestamp": "2026-04-12T10:55:00",
                    },
                ],
            }
        },
    }

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "critical"
    assert body["confidence"] is None
    assert "거실 창문" in body["text_description"]
    assert "context 기준 범위 21.4~21.6°C" in body["text_description"]
    assert "비교 채널" not in body["text_description"]
    assert body["label"] == "1 anomaly"
    labels = [event["label"] for event in body["events"]]
    assert labels == ["temperature_outlier", "window_open", "window_closed"]
    anomaly_events = [event for event in body["events"] if event["label"] == "temperature_outlier"]
    assert len(anomaly_events) == 1
    assert anomaly_events[0]["index"] == 6
    assert anomaly_events[0]["value"] == 19.7
    assert "2026-04-12T10:40:00" in anomaly_events[0]["description"]
    metric_labels = [metric["label"] for metric in body["metrics"]]
    assert "관측 온도" in metric_labels
    assert "context 기준 범위" in metric_labels
    assert "TSFM score" not in metric_labels
    event_metric = next(metric for metric in body["metrics"] if metric["label"] == "탐지 이벤트")
    assert event_metric["value"] == "1"
    assert body["raw"]["temperature_context"]["source"]["dataset"] == "synthetic_corpus"
    assert "confidence_basis" not in body["raw"]
    prompt_facts = body["raw"]["llm_prompt"]["user"]["facts"]
    assert prompt_facts["exact_output_values"]["reference_band"] == "21.4~21.6 °C"
    assert (
        prompt_facts["exact_output_values"]["primary_context"]
        == "입력 이벤트 · 10:30 · 거실 창문 열림"
    )
    assert "response_template" not in prompt_facts["small_llm_guidance"]
    assert "템플릿처럼 같은 문장 반복" in prompt_facts["small_llm_guidance"]["avoid_phrases"]


def test_temperature_context_describes_rise_without_ventilation(client):
    payload = {
        "series": [
            {
                "id": "probe",
                "name": "temperature_probe",
                "values": [21.0, 21.1, 20.9, 23.4, 21.0],
                "timestamps": [
                    "2026-04-13T10:00:00",
                    "2026-04-13T10:10:00",
                    "2026-04-13T10:20:00",
                    "2026-04-13T10:30:00",
                    "2026-04-13T10:40:00",
                ],
            }
        ],
        "horizon": 2,
        "quantiles": [0.5],
        "model_options": {
            "temperature_context": {
                "source": {"dataset": "synthetic_corpus", "sample_id": "rise-demo"},
                "observed": {
                    "timestamp": "2026-04-13T10:30:00",
                    "value": 23.4,
                    "direction": "rise",
                    "anomaly_score": 0.92,
                },
                "expected_range": {"low": 20.9, "median": 21.0, "high": 21.2},
                "comparison": {"temperature_bed1_at_anchor": 21.0},
                "events": [
                    {
                        "type": "hvac_boost",
                        "label": "난방 출력 상승",
                        "timestamp": "2026-04-13T10:25:00",
                    }
                ],
            }
        },
    }

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "critical"
    assert body["label"] == "1 anomaly"
    assert "23.4°C까지 올라가" in body["text_description"]
    assert "환기" not in body["text_description"]
    assert "외기" not in body["text_description"]
    anomaly_events = [event for event in body["events"] if event["label"] == "temperature_outlier"]
    assert len(anomaly_events) == 1
    assert anomaly_events[0]["index"] == 3
    assert "상승 이상온도" in anomaly_events[0]["description"]


def test_temperature_context_falls_back_to_observed_value_without_timestamps(client):
    payload = {
        "series": [
            {
                "id": "temp",
                "name": "ambient_temperature",
                "values": [21.0, 21.1, 19.4, 21.0],
            }
        ],
        "horizon": 2,
        "quantiles": [0.5],
        "model_options": {
            "temperature_context": {
                "observed": {
                    "timestamp": "2026-04-14T08:30:00",
                    "value": 19.4,
                    "direction": "drop",
                    "anomaly_score": 0.94,
                },
                "expected_range": {"low": 20.8, "median": 21.0, "high": 21.2},
            }
        },
    }

    resp = client.post("/api/usecases/temperature_anomaly/run", json=payload)

    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] == "1 anomaly"
    anomaly_events = [event for event in body["events"] if event["label"] == "temperature_outlier"]
    assert len(anomaly_events) == 1
    assert anomaly_events[0]["index"] == 2
    assert anomaly_events[0]["value"] == 19.4


def test_parse_file_csv(client):
    resp = client.post(
        "/api/parse-file",
        files={"file": ("sample.csv", b"date,y\n2026-01-01,1\n2026-01-02,2\n")},
    )
    assert resp.status_code == 200
    assert resp.json()["series"] == [{"name": "y", "values": [1.0, 2.0], "timestamps": None}]
