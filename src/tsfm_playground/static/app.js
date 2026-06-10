const forecastUtils = window.TSFMForecastUtils;
const themeUtils = window.TSFMThemeUtils;

if (!forecastUtils) {
  throw new Error("forecast_utils.js failed to load.");
}
if (!themeUtils) {
  throw new Error("theme_utils.js failed to load.");
}

const state = {
  nextSeriesId: 1,
  series: [],
  info: null,
  models: [],
  usecases: [],
  activeUsecaseId: "",
  lastResponse: null,
  lastUsecaseResponse: null,
  usecaseLiveStage: "",
  usecaseLiveDescription: "",
  usecaseStreamingLlm: false,
  occStream: null,
  usecaseStreamAbort: null,  // AbortController for the in-flight usecase stream (occupancy live-cancel)
  isForecasting: false,
  isRunningUsecase: false,
  isSwitching: false,
  isUploading: false,
  themeMode: "system",
  defaultsApplied: false,
  horizonTouched: false,
  quantilesTouched: false,
  powerChartMode: "daily",
  powerIntervalBand: "0.05:0.95",
  targetRangeStart: null,
  targetRangeEnd: null,
  anomalyContextSizeTouched: false,
  temperatureDemoLoadToken: 0,
  editingSeriesId: null,
  isEditorOpen: false,
  editorMode: "text",
  drawScope: "whole",
  drawPoints: [],
  drawReferenceValues: [],
  drawPointerId: null,
  focusStart: 0,
  focusEnd: 1,
  focusSpanReady: false,
  focusBrushDrag: null,
  rawJsonCachePayload: null,
  rawJsonCacheText: "",
};

const $ = (id) => document.getElementById(id);
const SERIES_COLORS = ["#2866cc", "#4fb286", "#a46513", "#bd3e49", "#6b5bd6"];
const DRAW_CANVAS_WIDTH = 640;
const DRAW_CANVAS_HEIGHT = 220;
const DRAW_OVERVIEW_WIDTH = 640;
const DRAW_OVERVIEW_HEIGHT = 96;
const DRAW_OVERVIEW_HANDLE_WIDTH = 8;
const STATUS_LABELS = {
  critical: "위험",
  warning: "주의",
  ok: "정상",
  info: "참고",
};
const STATUS_DEFAULT_REASONS = {
  critical: "위험 기준을 만족해 즉시 확인 대상으로 표시합니다.",
  warning: "주의 기준을 만족해 우선 확인 대상으로 표시합니다.",
  ok: "현재 기준을 벗어나지 않아 정상으로 표시합니다.",
  info: "판정에 필요한 참고 정보입니다.",
};
const PROGRESSIVE_TIER_FALLBACK_TOOLTIP = "월별 전력 사용량이 정해진 kWh 범위를 넘을 때 "
  + "단계별 단가와 기본요금이 바뀌는 전기요금 구간입니다. 이 데모는 월말 예측 "
  + "사용량 기준으로 KEPCO 주택용 저압 구간을 계산합니다.";
const POWER_DEMO_CONTEXT_LENGTH = 150;
const POWER_DEMO_CONTEXT_END = 320;
const POWER_DEMO_CONTEXT_START = POWER_DEMO_CONTEXT_END - POWER_DEMO_CONTEXT_LENGTH;
const POWER_DEMO_HORIZON = 14;
const POWER_DEMO_TARGET_START = POWER_DEMO_CONTEXT_END - 1;
const POWER_DEMO_TARGET_END = POWER_DEMO_CONTEXT_END + POWER_DEMO_HORIZON;
const POWER_INTERVAL_DEFAULT_BAND = "0.05:0.95";
const POWER_DEMO_QUANTILES = [0.01, 0.05, 0.1, 0.5, 0.9, 0.95, 0.99];
const OPTIONAL_LLM_STREAM_IDLE_TIMEOUT_MS = 30000;
const RAW_JSON_INLINE_CHAR_LIMIT = 200000;
const REAL_POWER_DEMO_ROWS = `
2025-01-01,6.99
2025-01-02,4.15
2025-01-03,5
2025-01-04,4.75
2025-01-05,2.08
2025-01-06,7.17
2025-01-07,6.42
2025-01-08,6.41
2025-01-09,4.06
2025-01-10,4.92
2025-01-11,4.84
2025-01-12,3.76
2025-01-13,4.14
2025-01-14,5.81
2025-01-15,5.85
2025-01-16,5.89
2025-01-17,6.43
2025-01-18,4.73
2025-01-19,3.57
2025-01-20,6.72
2025-01-21,4.24
2025-01-22,5.14
2025-01-23,2.86
2025-01-24,4.97
2025-01-25,7.64
2025-01-26,5.14
2025-01-27,5.99
2025-01-28,6.71
2025-01-29,6.8
2025-01-30,3.59
2025-01-31,6.69
2025-02-01,3.24
2025-02-02,4.77
2025-02-03,6.49
2025-02-04,9.9
2025-02-05,7.13
2025-02-06,6.16
2025-02-07,5.46
2025-02-08,5.55
2025-02-09,3.35
2025-02-10,5.59
2025-02-11,5.95
2025-02-12,5.38
2025-02-13,5.65
2025-02-14,5.46
2025-02-15,4.03
2025-02-16,3.37
2025-02-17,7.73
2025-02-18,6.15
2025-02-19,6.29
2025-02-20,5.65
2025-02-21,7.26
2025-02-22,6.36
2025-02-23,7.09
2025-02-24,5.3
2025-02-25,6.92
2025-02-26,8.23
2025-02-27,8.39
2025-02-28,8.65
2025-03-01,4.8
2025-03-02,4.05
2025-03-03,5.66
2025-03-04,6.37
2025-03-05,6.4
2025-03-06,3.8
2025-03-07,5.64
2025-03-08,5.9
2025-03-09,6.29
2025-03-10,4.57
2025-03-11,5.33
2025-03-12,5.82
2025-03-13,5.36
2025-03-14,5.44
2025-03-15,4.53
2025-03-16,5.09
2025-03-17,5.51
2025-03-18,7.49
2025-03-19,8.72
2025-03-20,6.97
2025-03-21,7.77
2025-03-22,5.53
2025-03-23,3.44
2025-03-24,5.03
2025-03-25,5.49
2025-03-26,5.69
2025-03-27,7.75
2025-03-28,6.49
2025-03-29,5.56
2025-03-30,5.26
2025-03-31,6.05
2025-04-01,5.73
2025-04-02,4.18
2025-04-03,5.49
2025-04-04,5.81
2025-04-05,6.14
2025-04-06,6.17
2025-04-07,4.95
2025-04-08,7.05
2025-04-09,5.88
2025-04-10,4.4
2025-04-11,4.82
2025-04-12,8.45
2025-04-13,5.63
2025-04-14,5.43
2025-04-15,7.68
2025-04-16,5.21
2025-04-17,7.74
2025-04-18,5.09
2025-04-19,5.87
2025-04-20,3.9
2025-04-21,4.44
2025-04-22,5.76
2025-04-23,6.24
2025-04-24,4.41
2025-04-25,5.5
2025-04-26,4.76
2025-04-27,5.22
2025-04-28,3.74
2025-04-29,2.19
2025-04-30,2.08
2025-05-01,2.12
2025-05-02,2.27
2025-05-03,2.13
2025-05-04,2.1
2025-05-05,2.2
2025-05-06,2.91
2025-05-07,2.21
2025-05-08,2.13
2025-05-09,4.53
2025-05-10,3.09
2025-05-11,6.1
2025-05-12,4.13
2025-05-13,4.98
2025-05-14,4.01
2025-05-15,4.49
2025-05-16,7
2025-05-17,7.1
2025-05-18,6.41
2025-05-19,3.56
2025-05-20,5.19
2025-05-21,3.66
2025-05-22,5.74
2025-05-23,9.25
2025-05-24,5.59
2025-05-25,3.14
2025-05-26,5.12
2025-05-27,6.11
2025-05-28,4.44
2025-05-29,5.71
2025-05-30,7.05
2025-05-31,9.24
2025-06-01,3.01
2025-06-02,4.31
2025-06-03,12.5
2025-06-04,7.12
2025-06-05,6.06
2025-06-06,10.67
2025-06-07,18.91
2025-06-08,15.05
2025-06-09,9.84
2025-06-10,15.27
2025-06-11,6.88
2025-06-12,11
2025-06-13,12.19
2025-06-14,15.03
2025-06-15,9.95
2025-06-16,7.38
2025-06-17,7.33
2025-06-18,7.88
2025-06-19,12.83
2025-06-20,6.47
2025-06-21,11.37
2025-06-22,2.62
2025-06-23,7.37
2025-06-24,8.18
2025-06-25,7.72
2025-06-26,9.11
2025-06-27,8.4
2025-06-28,15.66
2025-06-29,5.55
2025-06-30,18.88
2025-07-01,12.85
2025-07-02,13.57
2025-07-03,8.41
2025-07-04,12.11
2025-07-05,16.38
2025-07-06,16.83
2025-07-07,11.56
2025-07-08,17.42
2025-07-09,14.82
2025-07-10,10.31
2025-07-11,12.75
2025-07-12,11.89
2025-07-13,9.38
2025-07-14,10.38
2025-07-15,13.12
2025-07-16,10.1
2025-07-17,10.07
2025-07-18,11.87
2025-07-19,7.27
2025-07-20,4.09
2025-07-21,9.78
2025-07-22,15.14
2025-07-23,14.1
2025-07-24,10.48
2025-07-25,11.65
2025-07-26,15.12
2025-07-27,4.3
2025-07-28,15.28
2025-07-29,15.36
2025-07-30,24.05
2025-07-31,21.81
2025-08-01,23.37
2025-08-02,15.51
2025-08-03,10.2
2025-08-04,10
2025-08-05,25.97
2025-08-06,12.15
2025-08-07,18.19
2025-08-08,9.54
2025-08-09,16.1
2025-08-10,11.18
2025-08-11,22.53
2025-08-12,17.63
2025-08-13,14.37
2025-08-14,7.77
2025-08-15,17.99
2025-08-16,20.14
2025-08-17,21.12
2025-08-18,8.75
2025-08-19,15.84
2025-08-20,11.45
2025-08-21,13.37
2025-08-22,22.27
2025-08-23,14.05
2025-08-24,11.84
2025-08-25,12.13
2025-08-26,17.8
2025-08-27,18.28
2025-08-28,14.03
2025-08-29,20.5
2025-08-30,11.19
2025-08-31,8.42
2025-09-01,14.3
2025-09-02,15.26
2025-09-03,13.79
2025-09-04,18.22
2025-09-05,21.44
2025-09-06,16.59
2025-09-07,18.22
2025-09-08,10.98
2025-09-09,14.32
2025-09-10,10.27
2025-09-11,7.23
2025-09-12,14.46
2025-09-13,7.33
2025-09-14,10.68
2025-09-15,9.42
2025-09-16,13.85
2025-09-17,13.9
2025-09-18,13.06
2025-09-19,11.59
2025-09-20,7.03
2025-09-21,5.01
2025-09-22,7.4
2025-09-23,8.37
2025-09-24,11.83
2025-09-25,8.55
2025-09-26,12.08
2025-09-27,12.99
2025-09-28,7.47
2025-09-29,8.28
2025-09-30,9.22
2025-10-01,11.52
2025-10-02,8.11
2025-10-03,14.34
2025-10-04,10.14
2025-10-05,12.71
2025-10-06,8.79
2025-10-07,9.72
2025-10-08,4.64
2025-10-09,4.33
2025-10-10,4.41
2025-10-11,4.91
2025-10-12,4.95
2025-10-13,7.03
2025-10-14,10.25
2025-10-15,6.7
2025-10-16,6.8
2025-10-17,7.56
2025-10-18,8.1
2025-10-19,11.37
2025-10-20,5.64
2025-10-21,6.17
2025-10-22,7.08
2025-10-23,6.14
2025-10-24,7.11
2025-10-25,9.36
2025-10-26,7.97
2025-10-27,9
2025-10-28,6.5
2025-10-29,7.68
2025-10-30,6.51
2025-10-31,8.2
2025-11-01,8.06
2025-11-02,9.29
2025-11-03,6.32
2025-11-04,8.93
2025-11-05,7.13
2025-11-06,7.42
2025-11-07,6.4
2025-11-08,5.83
2025-11-09,5.4
2025-11-10,5.68
2025-11-11,9.62
2025-11-12,4.68
2025-11-13,7.68
2025-11-14,6.47
2025-11-15,5.95
2025-11-16,6.4
2025-11-17,6.99
2025-11-18,7.53
2025-11-19,6.98
2025-11-20,9.3
2025-11-21,7.17
2025-11-22,5.67
2025-11-23,5.97
2025-11-24,5.25
2025-11-25,6.48
2025-11-26,5.93
2025-11-27,4.39
2025-11-28,5.79
2025-11-29,8.01
2025-11-30,7.55
2025-12-01,4.94
2025-12-02,7.42
2025-12-03,6.62
2025-12-04,7.29
2025-12-05,6.49
2025-12-06,7.84
2025-12-07,6.8
2025-12-08,7.09
2025-12-09,7.96
2025-12-10,7.82
2025-12-11,6.45
2025-12-12,9.68
2025-12-13,6.13
2025-12-14,4.27
2025-12-15,7.29
2025-12-16,8.72
2025-12-17,9.31
2025-12-18,6.19
2025-12-19,7.39
2025-12-20,6.31
2025-12-21,4.3
2025-12-22,8.82
2025-12-23,9.33
2025-12-24,7.92
2025-12-25,8.1
2025-12-26,9.52
2025-12-27,10.15
2025-12-28,8.84
2025-12-29,7.78
2025-12-30,6.74
2025-12-31,9.66
2026-01-01,8.95
2026-01-02,10.4
2026-01-03,8.68
2026-01-04,5.79
2026-01-05,7.35
2026-01-06,7.48
2026-01-07,8.61
2026-01-08,8.81
2026-01-09,7.94
2026-01-10,7.43
2026-01-11,5.29
2026-01-12,7.08
2026-01-13,9.34
2026-01-14,9.53
2026-01-15,9.41
2026-01-16,7.22
2026-01-17,3.86
2026-01-18,6.23
2026-01-19,6.06
2026-01-20,7.3
2026-01-21,7.55
2026-01-22,8.45
2026-01-23,9.18
2026-01-24,7.57
2026-01-25,3.72
2026-01-26,3.72
2026-01-27,3.86
2026-01-28,3.7
2026-01-29,3.65
2026-01-30,3.67
2026-01-31,3.69
2026-02-01,3.49
2026-02-02,3.5
2026-02-03,3.65
2026-02-04,3.62
2026-02-05,3.6
2026-02-06,4.23
2026-02-07,5.62
2026-02-08,5.14
2026-02-09,6.99
2026-02-10,7.99
2026-02-11,7.69
2026-02-12,6.56
2026-02-13,8.34
2026-02-14,6.59
2026-02-15,4.87
2026-02-16,8.84
2026-02-17,8.9
2026-02-18,9.65
2026-02-19,6.11
2026-02-20,7.48
2026-02-21,6.21
2026-02-22,4.93
2026-02-23,5.73
2026-02-24,7.22
2026-02-25,8.59
2026-02-26,6.85
2026-02-27,8.27
2026-02-28,7.28
2026-03-01,5.51
2026-03-02,8.62
2026-03-03,9.41
2026-03-04,6.55
2026-03-05,7.06
2026-03-06,8.46
2026-03-07,9.2
2026-03-08,8.68
2026-03-09,6.14
2026-03-10,7.94
2026-03-11,8.31
2026-03-12,8.28
2026-03-13,7.02
2026-03-14,9.46
2026-03-15,5.66
2026-03-16,9.24
2026-03-17,7.12
2026-03-18,6.73
2026-03-19,6.9
2026-03-20,11.11
2026-03-21,9.38
2026-03-22,12.75
2026-03-23,5.59
2026-03-24,7.14
2026-03-25,8.35
2026-03-26,8.42
2026-03-27,8.07
2026-03-28,10.66
2026-03-29,8.34
2026-03-30,7.36
2026-03-31,8.49
2026-04-01,8.11
2026-04-02,9.01
2026-04-03,9.45
2026-04-04,9.28
2026-04-05,8.77
2026-04-06,5.95
2026-04-07,8.74
2026-04-08,5.75
2026-04-09,7.02
2026-04-10,6.97
2026-04-11,9.49
2026-04-12,7.5
2026-04-13,6.58
2026-04-14,5.66
2026-04-15,5.57
2026-04-16,6.4
2026-04-17,6.21
2026-04-18,6.56
2026-04-19,7.26
2026-04-20,6.77
2026-04-21,7.44
2026-04-22,7.91
2026-04-23,5.56
2026-04-24,2.78
`;
const TEMPERATURE_DEMO_CONTEXT_LENGTH = 512;
const TEMPERATURE_DEMO_HORIZON = 16;
const TEMPERATURE_DEMO_CONTEXT_START = 280;
const TEMPERATURE_DEMO_CONTEXT_END = 473;
const TEMPERATURE_DEMO_TARGET_START = TEMPERATURE_DEMO_CONTEXT_END;
const TEMPERATURE_ANOMALY_DEFAULT_CONTEXT_LENGTH = 192;
const TEMPERATURE_ANOMALY_DEFAULT_MARGIN_C = 0.2;
const OCCUPANCY_TEMPERATURE_1_CONTEXT_LENGTH = TEMPERATURE_DEMO_CONTEXT_LENGTH;
const OCCUPANCY_TEMPERATURE_1_TARGET_START = 1340;
const OCCUPANCY_TEMPERATURE_1_TARGET_END = 1548;
const TEMPERATURE_ANOMALY_DEMO_CONTEXT_SIZE = TEMPERATURE_DEMO_CONTEXT_END - TEMPERATURE_DEMO_CONTEXT_START;
const TEMPERATURE_DEMO_SOURCE_START_INDEX = 418;
const TEMPERATURE_DEMO_START_TIMESTAMP = "2026-04-15T21:40:00";
const TEMPERATURE_DEMO_END_TIMESTAMP = "2026-04-19T13:30:00";
const OCCUPANCY_SENSORS_ENDPOINT = "/api/usecases/occupancy_classification/sensors";
const OCCUPANCY_TEMPERATURE_1_SERIES_NAME = "temperature_1";
const TEMPERATURE_DEMO_LIVING_OVERRIDES = {
  930: 19.7,
  931: 19.8,
  932: 20.1,
  933: 20.5,
  934: 20.9,
  935: 21.2,
};

function timestampTextToUtcMillis(value) {
  const match = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})$/.exec(value);
  if (!match) return Date.parse(value);
  const [_full, year, month, day, hour, minute, second] = match;
  return Date.UTC(
    Number(year),
    Number(month) - 1,
    Number(day),
    Number(hour),
    Number(minute),
    Number(second),
  );
}

function timestampRange(startTimestamp, length, stepMinutes) {
  const start = timestampTextToUtcMillis(startTimestamp);
  const step = stepMinutes * 60 * 1000;
  return Array.from({ length }, (_item, index) => (
    new Date(start + (index * step)).toISOString().slice(0, 19)
  ));
}

function timestampUnixToIsoSecond(value) {
  const seconds = Number(value);
  if (!Number.isFinite(seconds)) return null;
  return new Date(seconds * 1000).toISOString().slice(0, 19);
}

function occupancyTemperatureSeriesFromSensors(payload) {
  const columns = payload && payload.columns && typeof payload.columns === "object"
    ? payload.columns
    : {};
  const valuesRaw = Array.isArray(columns[OCCUPANCY_TEMPERATURE_1_SERIES_NAME])
    ? columns[OCCUPANCY_TEMPERATURE_1_SERIES_NAME]
    : [];
  const timestampsRaw = Array.isArray(columns.timestamp_unix) ? columns.timestamp_unix : [];
  const values = [];
  const timestamps = [];
  valuesRaw.forEach((rawValue, index) => {
    const value = Number(rawValue);
    const timestamp = timestampUnixToIsoSecond(timestampsRaw[index]);
    if (!Number.isFinite(value) || !timestamp) return;
    values.push(value);
    timestamps.push(timestamp);
  });
  if (!values.length || values.length !== timestamps.length) return null;
  return {
    sourceId: "occupancy_temperature_1_demo",
    name: OCCUPANCY_TEMPERATURE_1_SERIES_NAME,
    values,
    timestamps,
    enabled: false,
  };
}

function normalTemperatureBaseline(sourceIndex, roomOffset = 0) {
  const dayStep = sourceIndex % 144;
  const day = Math.floor(sourceIndex / 144);
  const dailyCycle = Math.sin(((dayStep - 48) / 144) * Math.PI * 2) * 0.28;
  const activityRipple = Math.sin((sourceIndex / 36) * Math.PI * 2) * 0.045;
  const slowDrift = Math.sin((day / 7) * Math.PI * 2) * 0.06;
  return Number((21.38 + roomOffset + dailyCycle + activityRipple + slowDrift).toFixed(2));
}

function syntheticLivingTemperature(sourceIndex) {
  if (Object.prototype.hasOwnProperty.call(TEMPERATURE_DEMO_LIVING_OVERRIDES, sourceIndex)) {
    return TEMPERATURE_DEMO_LIVING_OVERRIDES[sourceIndex];
  }
  return normalTemperatureBaseline(sourceIndex, 0.04);
}

function buildSyntheticTemperatureDemo() {
  const length = TEMPERATURE_DEMO_CONTEXT_LENGTH + TEMPERATURE_DEMO_HORIZON;
  return {
    sourceLabel: "synthetic_corpus ventilation anomaly",
    contextLength: TEMPERATURE_DEMO_CONTEXT_LENGTH,
    horizon: TEMPERATURE_DEMO_HORIZON,
    timestamps: timestampRange(TEMPERATURE_DEMO_START_TIMESTAMP, length, 10),
    living: Array.from({ length }, (_item, index) => (
      syntheticLivingTemperature(TEMPERATURE_DEMO_SOURCE_START_INDEX + index)
    )),
    context: {
      source: {
        dataset: "synthetic_corpus",
        chunk: "chunks/synth_csv2_2026-04-13__2026-04-19.json",
        sample_id: "solo-w1w2-2026-04-19_11-00-00-tempanom",
        canonical: "data/timeline_2week.jsonl",
        source_start_index: TEMPERATURE_DEMO_SOURCE_START_INDEX,
        source_end_index: TEMPERATURE_DEMO_SOURCE_START_INDEX + length - 1,
        start_timestamp: TEMPERATURE_DEMO_START_TIMESTAMP,
        end_timestamp: TEMPERATURE_DEMO_END_TIMESTAMP,
      },
      room: "living",
      context_points: TEMPERATURE_DEMO_CONTEXT_LENGTH,
      holdout_points: TEMPERATURE_DEMO_HORIZON,
      observed: {
        timestamp: "2026-04-19T11:10:00",
        value: 19.7,
        direction: "drop",
        anomaly_score: 1.0,
      },
      expected_range: {
        low: 21.28,
        median: 21.55,
        high: 21.74,
      },
      events: [
        {
          type: "window_open",
          label: "거실 창문 열림",
          timestamp: "2026-04-19T11:00:00",
          sensor_id: "contact_window_living",
          description: "환기 시작 이벤트",
        },
        {
          type: "window_closed",
          label: "거실 창문 닫힘",
          timestamp: "2026-04-19T11:20:00",
          sensor_id: "contact_window_living",
          description: "환기 종료 이벤트",
        },
      ],
      audit_note: "Canonical authored reasoning text is not used because its rise/21.68C claim conflicts with the numeric drop anomaly.",
    },
  };
}

const SYNTHETIC_TEMPERATURE_DEMO = buildSyntheticTemperatureDemo();

function clearRunResults() {
  state.lastResponse = null;
  state.lastUsecaseResponse = null;
  state.usecaseLiveStage = "";
  state.usecaseLiveDescription = "";
  state.usecaseStreamingLlm = false;
}

function getStorage() {
  try {
    return window.localStorage;
  } catch (_err) {
    return null;
  }
}

function getSystemPrefersDark() {
  return !!(
    window.matchMedia &&
    window.matchMedia("(prefers-color-scheme: dark)").matches
  );
}

function getCssVar(name, fallback = "") {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

function isBusy() {
  return state.isForecasting || state.isRunningUsecase || state.isSwitching || state.isUploading;
}

function seriesColor(index) {
  if (index === 0) return getCssVar("--chart-line", SERIES_COLORS[0]);
  return SERIES_COLORS[index % SERIES_COLORS.length];
}

function chartLayout(title) {
  return {
    title: { text: title, font: { size: 13 } },
    margin: { l: 44, r: 18, t: 34, b: 60 },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: getCssVar("--text", "#172033") },
    xaxis: {
      title: "step",
      gridcolor: getCssVar("--chart-grid", "#dbe3ee"),
      zeroline: false,
    },
    yaxis: {
      title: "value",
      gridcolor: getCssVar("--chart-grid", "#dbe3ee"),
      zeroline: false,
    },
    legend: {
      orientation: "h",
      x: 0.5,
      xanchor: "center",
      y: -0.28,
    },
  };
}

function mergeLayout(base, overrides) {
  if (!overrides) return base;
  return {
    ...base,
    ...overrides,
    xaxis: { ...base.xaxis, ...(overrides.xaxis || {}) },
    yaxis: { ...base.yaxis, ...(overrides.yaxis || {}) },
  };
}

function styleTrace(trace, index) {
  if (trace.fill === "toself") {
    return {
      ...trace,
      fillcolor: getCssVar("--chart-band", "rgba(79,178,134,0.18)"),
    };
  }
  const role = trace.meta && trace.meta.role;
  const seriesIndex = trace.meta && Number.isInteger(trace.meta.seriesIndex)
    ? trace.meta.seriesIndex
    : index;
  let color = index % 2 === 0 ? getCssVar("--chart-line", "#2866cc") : "#4fb286";
  if (role === "input-full" || role === "input-context") color = seriesColor(seriesIndex);
  if (role === "ground-truth") color = getCssVar("--gt-line", "#a46513");
  if (role === "ground-truth") {
    const styled = {
      ...trace,
      mode: "lines",
      line: {
        color,
        ...(trace.line || {}),
        dash: "dash",
        width: 1.45,
      },
      opacity: 0.72,
    };
    delete styled.marker;
    return styled;
  }
  return {
    ...trace,
    line: {
      color,
      ...(trace.line || {}),
    },
    marker: {
      color,
      ...(trace.marker || {}),
    },
  };
}

function plot(targetId, traces, title, layoutOverrides = {}) {
  const target = $(targetId);
  if (!target || !window.Plotly) return null;
  const styled = traces.map((trace, index) => styleTrace(trace, index));
  let layout = mergeLayout(chartLayout(title), layoutOverrides);
  if (!styled.length) {
    layout = {
      ...layout,
      annotations: [{
        text: "No data",
        x: 0.5,
        y: 0.5,
        xref: "paper",
        yref: "paper",
        showarrow: false,
        font: { color: getCssVar("--muted", "#657386"), size: 12 },
      }],
    };
  }
  return window.Plotly.react(target, styled, layout, {
    responsive: true,
    displayModeBar: false,
    displaylogo: false,
  });
}

async function api(path, opts = {}) {
  const resp = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  if (!resp.ok) {
    let detail = resp.statusText;
    try {
      const body = await resp.json();
      detail = body.detail || detail;
    } catch (_err) {
      detail = await resp.text();
    }
    throw new Error(detail);
  }
  return resp.json();
}

// An AbortController.abort() we triggered (new run / decode-mode / combo switch) is a deliberate
// stop, not a failure: fetch + reader.read() reject with a DOMException name==="AbortError". We
// swallow exactly that so the in-flight stream closes (dropping the socket -> the server's
// is_disconnected() flips the cancel flag, stopping the LIVE decode) WITHOUT a spurious error toast.
function isAbortError(err) {
  return !!err && (err.name === "AbortError" || err.code === 20);
}

async function apiStream(path, opts = {}, onEvent = () => {}) {
  let resp;
  try {
    resp = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
  } catch (err) {
    if (isAbortError(err)) return;  // aborted before/while connecting -> nothing streamed
    throw err;
  }
  if (!resp.ok) {
    let detail = resp.statusText;
    try {
      const body = await resp.json();
      detail = body.detail || detail;
    } catch (_err) {
      detail = await resp.text();
    }
    throw new Error(detail);
  }
  if (!resp.body || !window.TextDecoder) {
    onEvent(await resp.json());
    return;
  }
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      lines.forEach((line) => {
        const trimmed = line.trim();
        if (trimmed) onEvent(JSON.parse(trimmed));
      });
    }
  } catch (err) {
    if (isAbortError(err)) return;  // mid-stream abort -> stop cleanly, server sees the disconnect
    throw err;
  }
  buffer += decoder.decode();
  const trailing = buffer.trim();
  if (trailing) onEvent(JSON.parse(trailing));
}

function setStatus(message, kind = "") {
  const node = $("status-msg");
  node.textContent = message || "";
  node.className = `status ${kind}`.trim();
}

function setSwitchStatus(message, kind = "") {
  const node = $("switch-status");
  node.textContent = message || "";
  node.className = `switch-status ${kind}`.trim();
}

function setValidation(message, kind = "") {
  const node = $("validation-msg");
  node.textContent = message || "";
  node.className = `validation-msg ${kind}`.trim();
}

function applyTheme(mode, options = {}) {
  state.themeMode = themeUtils.sanitizeThemeMode(mode);
  const resolved = themeUtils.resolveTheme(state.themeMode, getSystemPrefersDark());
  document.documentElement.dataset.theme = resolved;
  document.documentElement.style.colorScheme = resolved;
  document.querySelectorAll(".theme-input").forEach((input) => {
    input.checked = input.value === state.themeMode;
  });
  const storage = getStorage();
  if (storage && options.persist !== false) {
    themeUtils.writeStoredTheme(storage, state.themeMode);
  }
  renderCharts();
}

function wireThemeControls() {
  const storage = getStorage();
  state.themeMode = storage ? themeUtils.readStoredTheme(storage) : "system";
  document.querySelectorAll(".theme-input").forEach((input) => {
    input.addEventListener("change", () => {
      if (input.checked) applyTheme(input.value);
    });
  });
  if (window.matchMedia) {
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
      if (state.themeMode === "system") applyTheme("system", { persist: false });
    });
  }
  applyTheme(state.themeMode, { persist: false });
}

function selectedContextMode() {
  const checked = document.querySelector('input[name="context-mode"]:checked');
  return forecastUtils.normalizeContextMode(checked ? checked.value : "full");
}

function setContextMode(mode) {
  const node = $(`context-mode-${forecastUtils.normalizeContextMode(mode)}`);
  if (node) node.checked = true;
}

function readContextOptions() {
  return {
    contextMode: selectedContextMode(),
    contextTail: $("context-tail-input").value,
    contextStart: $("context-start-input").value,
    contextEnd: $("context-end-input").value,
  };
}

function selectedTargetRange() {
  const length = shortestSelectedLength();
  const start = Number(state.targetRangeStart);
  const end = Number(state.targetRangeEnd);
  if (
    length <= 0
    || !Number.isInteger(start)
    || !Number.isInteger(end)
    || start < 0
    || end <= start
    || end > length
  ) {
    return null;
  }
  return { startIndex: start, endIndex: end };
}

function targetRangeDisplay(range = selectedTargetRange()) {
  if (!range) return "target not set";
  return forecastUtils.formatContextRangeDisplay(
    selectedSeries(),
    { mode: "range", startIndex: range.startIndex, endIndex: range.endIndex },
  ).full;
}

function targetSuffix() {
  const range = selectedTargetRange();
  if (!range) return "";
  const label = forecastUtils.formatContextRangeDisplay(
    selectedSeries(),
    { mode: "range", startIndex: range.startIndex, endIndex: range.endIndex },
  ).compact;
  return ` · target=${label}`;
}

function clearTargetRange() {
  state.targetRangeStart = null;
  state.targetRangeEnd = null;
}

function clampTargetRangeToSelectedLength() {
  const length = shortestSelectedLength();
  if (length <= 0) {
    clearTargetRange();
    return;
  }
  const range = selectedTargetRange();
  if (!range) {
    if (state.targetRangeStart != null || state.targetRangeEnd != null) clearTargetRange();
    return;
  }
  const usecaseId = activeUsecase()?.id || "";
  const minStart = minTargetStartForUsecase(usecaseId, length);
  state.targetRangeStart = Math.max(minStart, Math.min(length - 1, range.startIndex));
  state.targetRangeEnd = Math.max(
    state.targetRangeStart + 1,
    Math.min(length, range.endIndex),
  );
}

function isOccupancyTemperature1Series(series) {
  if (!series) return false;
  return series.sourceId === "occupancy_temperature_1_demo"
    || String(series.name || "").trim() === OCCUPANCY_TEMPERATURE_1_SERIES_NAME;
}

function defaultTemperatureAnomalyContextLength() {
  const target = selectedTemperatureTargetSeries();
  if (isOccupancyTemperature1Series(target)) return OCCUPANCY_TEMPERATURE_1_CONTEXT_LENGTH;
  if (String(target?.name || "").trim() === "temperature_living") {
    return TEMPERATURE_ANOMALY_DEMO_CONTEXT_SIZE;
  }
  return TEMPERATURE_ANOMALY_DEFAULT_CONTEXT_LENGTH;
}

function defaultContextLengthForUsecase(usecaseId = activeUsecase()?.id || "") {
  if (usecaseId === "temperature_anomaly") return defaultTemperatureAnomalyContextLength();
  const range = forecastUtils.resolveContextSpec(selectedSeries(), readContextOptions());
  if (range.ok && range.context && range.context.mode === "range") {
    const start = Number(range.context.startIndex);
    const end = Number(range.context.endIndex);
    if (Number.isInteger(start) && Number.isInteger(end) && end > start) {
      return end - start;
    }
  }
  if (usecaseId === "power_tax_forecast") return 100;
  return Math.min(120, Math.max(1, shortestSelectedLength()));
}

function anomalyContextSizeValue(maxContext = null) {
  const node = $("anomaly-context-size-input");
  const max = Number.isInteger(maxContext) && maxContext > 0 ? maxContext : null;
  const raw = Number(node?.value);
  let value = node && node.value.trim() && Number.isInteger(raw) && raw > 0
    ? raw
    : defaultContextLengthForUsecase("temperature_anomaly");
  if (max != null) value = Math.min(value, max);
  return Math.max(1, value);
}

function minTargetStartForUsecase(usecaseId = activeUsecase()?.id || "", length = shortestSelectedLength()) {
  if (length <= 0 || usecaseId !== "temperature_anomaly") return 0;
  return Math.max(0, Math.min(length - 1, anomalyContextSizeValue(length - 1)));
}

function setContextRange(start, end) {
  const length = shortestSelectedLength();
  if (length <= 0) return;
  const clampedEnd = Math.max(1, Math.min(length, Number(end)));
  const clampedStart = Math.max(0, Math.min(clampedEnd - 1, Number(start)));
  $("context-start-input").value = String(clampedStart);
  $("context-end-input").value = String(clampedEnd);
  setContextMode("range");
}

function datePartsFromTimestamp(timestamp) {
  const match = /^(\d{4})-(\d{2})-(\d{2})/.exec(String(timestamp || ""));
  if (!match) return null;
  return {
    year: Number(match[1]),
    month: Number(match[2]),
    day: Number(match[3]),
  };
}

function sameCalendarMonth(left, right) {
  return Boolean(left && right && left.year === right.year && left.month === right.month);
}

function powerMonthEndExclusiveIndex(anchorIndex) {
  const target = selectedPowerTargetSeries();
  if (
    !target
    || !Array.isArray(target.timestamps)
    || target.timestamps.length !== target.values.length
  ) {
    return null;
  }
  const anchorParts = datePartsFromTimestamp(target.timestamps[anchorIndex]);
  if (!anchorParts) return null;
  let end = anchorIndex + 1;
  while (end < target.timestamps.length) {
    const parts = datePartsFromTimestamp(target.timestamps[end]);
    if (!sameCalendarMonth(anchorParts, parts)) break;
    end += 1;
  }
  return end;
}

function normalizedTargetRangeForUsecase(startIndex, endIndex, usecaseId = activeUsecase()?.id || "") {
  const length = shortestSelectedLength();
  if (length <= 0) return null;
  const minStart = minTargetStartForUsecase(usecaseId, length);
  const start = Math.max(minStart, Math.min(length - 1, Math.min(startIndex, endIndex)));
  let end = Math.min(length, Math.max(startIndex, endIndex) + 1);
  if (usecaseId === "power_tax_forecast") {
    const monthEnd = powerMonthEndExclusiveIndex(start);
    end = monthEnd || end;
  }
  if (end <= start) end = Math.min(length, start + 1);
  return { startIndex: start, endIndex: end };
}

function targetForecastWindowForUsecase(usecaseId = activeUsecase()?.id || "", range = selectedTargetRange()) {
  if (!range) return null;
  const forecastStart = usecaseId === "power_tax_forecast"
    ? range.startIndex + 1
    : range.startIndex;
  const forecastEnd = range.endIndex;
  if (forecastEnd <= forecastStart) return null;
  return { startIndex: forecastStart, endIndex: forecastEnd };
}

function applyDefaultContextForTarget(usecaseId = activeUsecase()?.id || "") {
  const range = selectedTargetRange();
  const forecastWindow = targetForecastWindowForUsecase(usecaseId, range);
  if (!range || !forecastWindow) return;
  const contextEnd = forecastWindow.startIndex;
  if (contextEnd <= 0) return;
  if (usecaseId === "temperature_anomaly") {
    ensureAnomalyContextSizeDefault(contextEnd);
    return;
  }
  const contextLength = defaultContextLengthForUsecase(usecaseId);
  setContextRange(Math.max(0, contextEnd - contextLength), contextEnd);
}

function syncTargetRangeToContextChange() {
  const mode = selectedContextMode();
  if (mode !== "range") return;

  const range = selectedTargetRange();
  if (!range) return;

  const usecaseId = activeUsecase()?.id || "";
  const forecastWindow = targetForecastWindowForUsecase(usecaseId, range);
  if (!forecastWindow) return;

  const oldContextEnd = forecastWindow.startIndex;
  const newContextEnd = Number($("context-end-input").value);
  if (!Number.isInteger(newContextEnd) || newContextEnd <= 0 || newContextEnd === oldContextEnd) return;

  const length = shortestSelectedLength();
  if (length <= 0) return;

  if (usecaseId === "power_tax_forecast") {
    const newTargetStart = Math.max(0, Math.min(length - 1, newContextEnd - 1));
    const monthAnchor = Math.min(newContextEnd, length - 1);
    const monthEnd = powerMonthEndExclusiveIndex(monthAnchor);
    const newTargetEnd = monthEnd != null
      ? Math.max(newTargetStart + 1, monthEnd)
      : Math.min(length, range.endIndex);
    state.targetRangeStart = newTargetStart;
    state.targetRangeEnd = newTargetEnd;
  } else {
    const delta = newContextEnd - oldContextEnd;
    const newTargetStart = Math.max(0, Math.min(length - 1, range.startIndex + delta));
    const newTargetEnd = Math.max(newTargetStart + 1, Math.min(length, range.endIndex + delta));
    state.targetRangeStart = newTargetStart;
    state.targetRangeEnd = newTargetEnd;
  }

  syncHorizonToTargetRange({ force: true, usecaseId });
}

function setTargetRange(range, options = {}) {
  if (!range) {
    clearTargetRange();
    return;
  }
  state.targetRangeStart = range.startIndex;
  state.targetRangeEnd = range.endIndex;
  const usecaseId = options.usecaseId || activeUsecase()?.id || "";
  if (options.applyContext !== false) applyDefaultContextForTarget(usecaseId);
  syncHorizonToTargetRange({ force: options.forceHorizon !== false, usecaseId });
}

function updateContextControls() {
  const anomaly = isTemperatureAnomalyMode();
  const mode = selectedContextMode();
  $("context-mode-control").hidden = anomaly;
  $("anomaly-context-size-field").hidden = !anomaly;
  $("anomaly-margin-field").hidden = !anomaly;
  $("anomaly-context-size-input").placeholder = String(
    defaultContextLengthForUsecase("temperature_anomaly"),
  );
  $("anomaly-margin-input").placeholder = String(TEMPERATURE_ANOMALY_DEFAULT_MARGIN_C);
  if (anomaly) ensureAnomalyMarginDefault();
  $("context-tail-field").hidden = anomaly || mode !== "tail";
  $("context-range-fields").hidden = anomaly || mode !== "range";
}

function ensureAnomalyContextSizeDefault(maxContext = null, options = {}) {
  const node = $("anomaly-context-size-input");
  const max = Number.isInteger(maxContext) && maxContext > 0 ? maxContext : null;
  const fallback = max == null
    ? defaultContextLengthForUsecase("temperature_anomaly")
    : Math.min(defaultContextLengthForUsecase("temperature_anomaly"), max);
  const raw = Number(node.value);
  const shouldPreferSeriesDefault = Boolean(options.preferSeriesDefault)
    && !state.anomalyContextSizeTouched
    && raw !== fallback;
  if (!node.value.trim() || !Number.isInteger(raw) || raw <= 0 || shouldPreferSeriesDefault) {
    node.value = String(Math.max(1, fallback));
    return;
  }
  if (max != null && raw > max) node.value = String(max);
}

function ensureAnomalyMarginDefault() {
  const node = $("anomaly-margin-input");
  const raw = Number(node.value);
  if (!node.value.trim() || !Number.isFinite(raw) || raw < 0) {
    node.value = String(TEMPERATURE_ANOMALY_DEFAULT_MARGIN_C);
  }
}

function applyContextDefaultsForMode() {
  const mode = selectedContextMode();
  const length = shortestSelectedLength();
  if (length <= 0) return;
  if (mode === "tail" && !$("context-tail-input").value.trim()) {
    $("context-tail-input").value = String(length);
  }
  if (mode !== "range") return;
  if (!$("context-start-input").value.trim()) {
    $("context-start-input").value = "0";
  }
  if (!$("context-end-input").value.trim()) {
    $("context-end-input").value = String(length);
  }
}

function clampRangeContextToSelectedLength() {
  if (selectedContextMode() !== "range") return;
  const length = shortestSelectedLength();
  if (length <= 0) return;
  const startInput = $("context-start-input");
  const endInput = $("context-end-input");
  const rawStart = Number(startInput.value);
  const rawEnd = Number(endInput.value);
  const start = Number.isInteger(rawStart) ? Math.max(0, Math.min(length - 1, rawStart)) : 0;
  const end = Number.isInteger(rawEnd) ? Math.max(start + 1, Math.min(length, rawEnd)) : length;
  startInput.value = String(start);
  endInput.value = String(end);
}

function targetForecastLength(usecaseId = activeUsecase()?.id || "") {
  const forecastWindow = targetForecastWindowForUsecase(usecaseId);
  if (!forecastWindow) return null;
  return forecastWindow.endIndex - forecastWindow.startIndex;
}

function syncHorizonToTargetRange(options = {}) {
  if (state.horizonTouched && !options.force) return;
  const holdout = targetForecastLength(options.usecaseId || activeUsecase()?.id || "");
  if (!holdout) return;
  const maxHorizon = state.info && state.info.defaults ? state.info.defaults.max_horizon : 10000;
  $("horizon-input").value = String(Math.max(1, Math.min(holdout, maxHorizon)));
}

function contextSuffix(options) {
  if (!options || !options.context) return "";
  if (isTemperatureAnomalyMode() && options.contextLength) {
    return ` · ctx size=${options.contextLength}`;
  }
  const context = options.context;
  if (context.mode === "range") {
    return ` · ctx=${forecastUtils.formatContextRangeDisplay(selectedSeries(), context).compact}`;
  }
  if (context.mode === "tail") return ` · ctx=last ${context.tailLength}`;
  return " · ctx=full";
}

function contextSummary(options) {
  if (!options || !options.context) return "invalid";
  if (isTemperatureAnomalyMode() && options.contextLength) {
    return `size ${options.contextLength}`;
  }
  const context = options.context;
  if (context.mode === "range") {
    return forecastUtils.formatContextRangeDisplay(selectedSeries(), context).full;
  }
  if (context.mode === "tail") return `last ${context.tailLength}`;
  return "full";
}

function updateInputPanelSummary(validation) {
  const total = state.series.length;
  const selectedCount = selectedSeries().length;
  $("series-count").textContent = total ? `${selectedCount}/${total} selected` : "0 series";
  $("series-list-hint").textContent = total ? `${total} attached` : "none";
  $("input-target-chip").textContent = targetRangeDisplay();
  $("input-context-chip").textContent = validation.ok
    ? `ctx ${contextSummary(validation.options)}`
    : "ctx invalid";
}

function addSeries(name, values, timestamps = null) {
  clearRunResults();
  const next = {
    id: state.nextSeriesId++,
    name: name || `series_${state.nextSeriesId - 1}`,
    values,
    timestamps: timestamps && timestamps.length === values.length ? timestamps : null,
    enabled: true,
    sourceId: null,
  };
  state.series.push(next);
  enforceTemperatureAnomalySingleSelection(next.id);
  if (isTemperatureAnomalyMode()) setDefaultTemperatureTargetRangeForSeries(next);
  clampRangeContextToSelectedLength();
  clampTargetRangeToSelectedLength();
  render();
}

function temperatureDemoTargetLength() {
  return Math.max(1, SYNTHETIC_TEMPERATURE_DEMO.living.length - TEMPERATURE_DEMO_TARGET_START);
}

function defaultTemperatureTargetRangeForSeries(series) {
  if (isOccupancyTemperature1Series(series)) {
    const length = series.values.length;
    const startIndex = Math.max(
      0,
      Math.min(length - 1, OCCUPANCY_TEMPERATURE_1_TARGET_START),
    );
    const endIndex = Math.max(
      startIndex + 1,
      Math.min(length, OCCUPANCY_TEMPERATURE_1_TARGET_END),
    );
    return { startIndex, endIndex };
  }
  const targetLength = Math.min(temperatureDemoTargetLength(), series.values.length);
  const endIndex = series.values.length;
  const startIndex = Math.max(0, endIndex - targetLength);
  return { startIndex, endIndex };
}

function setDefaultTemperatureTargetRangeForSeries(series) {
  if (
    !isTemperatureAnomalyMode()
    || !series
    || !Array.isArray(series.values)
    || !series.values.length
  ) {
    return;
  }
  const { startIndex, endIndex } = defaultTemperatureTargetRangeForSeries(series);
  setTargetRange(
    { startIndex, endIndex },
    { applyContext: false, forceHorizon: true, usecaseId: "temperature_anomaly" },
  );
  ensureAnomalyContextSizeDefault(startIndex, { preferSeriesDefault: true });
  clampTargetRangeToSelectedLength();
}

function upsertUsecaseDemoSeries(definition) {
  if (!definition || !Array.isArray(definition.values) || !definition.values.length) return null;
  const existing = definition.sourceId
    ? state.series.find((series) => series.sourceId === definition.sourceId)
    : state.series.find((series) => series.name === definition.name && !series.sourceId);
  const timestamps = definition.timestamps && definition.timestamps.length === definition.values.length
    ? definition.timestamps
    : null;
  const enabled = existing ? existing.enabled : definition.enabled !== false;
  const next = existing || {
    id: state.nextSeriesId++,
    name: definition.name || `series_${state.nextSeriesId - 1}`,
    values: [],
    timestamps: null,
    enabled,
    sourceId: definition.sourceId || null,
  };
  next.name = definition.name || next.name;
  next.values = definition.values;
  next.timestamps = timestamps;
  next.enabled = enabled;
  next.sourceId = definition.sourceId || next.sourceId || null;
  if (!existing) state.series.push(next);
  if (isTemperatureAnomalyMode()) enforceTemperatureAnomalySingleSelection();
  if (isTemperatureAnomalyMode() && next.enabled) setDefaultTemperatureTargetRangeForSeries(next);
  clearRunResults();
  clampRangeContextToSelectedLength();
  clampTargetRangeToSelectedLength();
  render();
  return next;
}

function clearSeries() {
  state.temperatureDemoLoadToken += 1;
  state.series = [];
  clearTargetRange();
  clearRunResults();
  state.editingSeriesId = null;
  state.isEditorOpen = true;
  setStatus("");
  clearSeriesForm();
  render();
}

function removeSeries(id) {
  state.series = state.series.filter((item) => item.id !== id);
  clearRunResults();
  if (state.editingSeriesId === id) {
    state.editingSeriesId = null;
    state.isEditorOpen = state.series.length === 0;
    clearSeriesForm();
    setStatus("");
  }
  clampRangeContextToSelectedLength();
  clampTargetRangeToSelectedLength();
  render();
}

function setSeriesEnabled(id, enabled) {
  const item = state.series.find((series) => series.id === id);
  if (!item) return;
  if (isTemperatureAnomalyMode()) {
    if (enabled) {
      state.series.forEach((series) => {
        series.enabled = series.id === id;
      });
      setDefaultTemperatureTargetRangeForSeries(item);
    } else {
      const selectedCount = state.series.filter((series) => series.enabled).length;
      item.enabled = selectedCount <= 1;
    }
    clearRunResults();
    clampRangeContextToSelectedLength();
    clampTargetRangeToSelectedLength();
    render();
    return;
  }
  item.enabled = enabled;
  clearRunResults();
  clampRangeContextToSelectedLength();
  clampTargetRangeToSelectedLength();
  render();
}

function selectedSeries() {
  return state.series.filter((series) => series.enabled);
}

function enforceTemperatureAnomalySingleSelection(preferredId = null) {
  if (!isTemperatureAnomalyMode() || !state.series.length) return;
  const preferred = preferredId == null
    ? null
    : state.series.find((series) => series.id === preferredId);
  const selected = selectedTemperatureTargetSeries();
  const fallback = state.series.find((series) => /temperature_living/i.test(series.name || ""))
    || state.series.find((series) => /temp|temperature|ambient/i.test(`${series.name || ""} ${series.id || ""}`))
    || state.series[0];
  const keep = preferred || selected || fallback;
  state.series.forEach((series) => {
    series.enabled = series === keep;
  });
}

function selectedContextSeries() {
  const validation = validateForecastForm({ silent: true });
  if (!validation.ok) return selectedSeries();
  return selectedSeries().map((series) => {
    const selected = forecastUtils.applyContextSelection(
      series.values,
      series.timestamps,
      validation.options.context,
    );
    return {
      ...series,
      values: selected.values,
      timestamps: selected.timestamps,
    };
  });
}

function shortestSelectedLength() {
  const selected = selectedSeries();
  if (!selected.length) return 0;
  return Math.min(...selected.map((series) => series.values.length));
}

function seriesValuesText(values) {
  return values.map((value) => Number(value).toString()).join(", ");
}

function formatDrawNumber(value) {
  if (!Number.isFinite(value)) return "";
  return Number(value.toPrecision(7)).toString();
}

function inferDrawRange(values) {
  const finite = (values || []).filter((value) => Number.isFinite(value));
  if (!finite.length) return { minValue: 0, maxValue: 1 };
  let minValue = Math.min(...finite);
  let maxValue = Math.max(...finite);
  if (minValue === maxValue) {
    const pad = Math.max(1, Math.abs(minValue) * 0.1);
    minValue -= pad;
    maxValue += pad;
  }
  return { minValue, maxValue };
}

function setDrawStatus(message, kind = "") {
  const node = $("draw-status");
  if (!node) return;
  node.textContent = message || "";
  node.className = `status ${kind}`.trim();
}

function readDrawOptions() {
  let length = Number($("draw-length-input").value);
  if (state.drawScope === "focus") {
    const values = currentTextValues();
    const span = clampFocusSpan(values);
    if (span.length > 0) length = span.endIndex - span.startIndex;
  }
  const minValue = Number($("draw-min-input").value);
  const maxValue = Number($("draw-max-input").value);
  if (!Number.isInteger(length) || length <= 0) {
    return { ok: false, error: "Draw length must be a positive integer.", options: null };
  }
  if (!Number.isFinite(minValue) || !Number.isFinite(maxValue)) {
    return { ok: false, error: "Draw range must use numeric min and max.", options: null };
  }
  if (minValue >= maxValue) {
    return { ok: false, error: "Draw min must be less than max.", options: null };
  }
  return { ok: true, error: "", options: { length, minValue, maxValue } };
}

function defaultFocusSpan(length) {
  if (!Number.isInteger(length) || length <= 0) {
    return { startIndex: 0, endIndex: 0, length: 0 };
  }
  const startIndex = Math.min(length - 1, Math.floor(length * 0.25));
  const endIndex = Math.max(startIndex + 1, Math.min(length, Math.ceil(length * 0.75)));
  return { startIndex, endIndex, length };
}

function clampFocusSpan(values, options = {}) {
  const length = (values || []).length;
  if (length <= 0) {
    state.focusStart = 0;
    state.focusEnd = 1;
    state.focusSpanReady = false;
    if (state.drawScope === "focus") state.drawScope = "whole";
    return { startIndex: 0, endIndex: 0, length: 0 };
  }

  if (!state.focusSpanReady || options.forceDefault) {
    const span = defaultFocusSpan(length);
    state.focusStart = span.startIndex;
    state.focusEnd = span.endIndex;
    state.focusSpanReady = true;
    return span;
  }

  let startIndex = Number.isInteger(state.focusStart) ? state.focusStart : 0;
  let endIndex = Number.isInteger(state.focusEnd) ? state.focusEnd : startIndex + 1;
  startIndex = Math.max(0, Math.min(length - 1, startIndex));
  endIndex = Math.max(startIndex + 1, Math.min(length, endIndex));
  if (endIndex > length) {
    endIndex = length;
    startIndex = Math.max(0, endIndex - 1);
  }
  state.focusStart = startIndex;
  state.focusEnd = endIndex;
  return { startIndex, endIndex, length };
}

function activeDrawValues(values) {
  const source = Array.isArray(values) ? values : [];
  if (state.drawScope !== "focus" || !source.length) return source;
  const span = clampFocusSpan(source);
  return source.slice(span.startIndex, span.endIndex);
}

function drawStatusForLength(length) {
  if (state.drawScope === "focus") {
    return `focus ${state.focusStart}:${state.focusEnd} · n=${length}`;
  }
  return `n=${length}`;
}

function setDrawControlsFromValues(values) {
  const source = Array.isArray(values) && values.length ? values : [];
  const range = inferDrawRange(source);
  $("draw-length-input").value = String(source.length || 72);
  $("draw-min-input").value = formatDrawNumber(range.minValue);
  $("draw-max-input").value = formatDrawNumber(range.maxValue);
}

function valuesToDrawPoints(values, minValue, maxValue) {
  const span = Math.max(0.000001, maxValue - minValue);
  return (values || []).map((value, index) => ({
    x: values.length <= 1 ? 0 : index / (values.length - 1),
    y: Math.max(0, Math.min(1, (maxValue - value) / span)),
  }));
}

function drawPointsToSvg(points) {
  return (points || [])
    .map((point) => {
      const x = Math.max(0, Math.min(1, point.x)) * DRAW_CANVAS_WIDTH;
      const y = Math.max(0, Math.min(1, point.y)) * DRAW_CANVAS_HEIGHT;
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    })
    .join(" ");
}

function overviewPointsToSvg(values) {
  const source = Array.isArray(values) ? values : [];
  if (!source.length) return "";
  const range = inferDrawRange(source);
  const span = Math.max(0.000001, range.maxValue - range.minValue);
  return source
    .map((value, index) => {
      const x = source.length <= 1 ? 0 : (index / (source.length - 1)) * DRAW_OVERVIEW_WIDTH;
      const y = Math.max(
        0,
        Math.min(1, (range.maxValue - value) / span),
      ) * DRAW_OVERVIEW_HEIGHT;
      return `${x.toFixed(2)},${y.toFixed(2)}`;
    })
    .join(" ");
}

function currentTextValues() {
  const parsed = forecastUtils.parseSeriesValues($("values-input").value);
  return parsed.ok ? parsed.values : [];
}

function updateEditorDraftStatus() {
  if (!shouldShowSeriesEditor()) return;
  const parsed = forecastUtils.parseSeriesValues($("values-input").value);
  const isEditing = state.editingSeriesId != null;
  const editing = isEditing
    ? state.series.find((series) => series.id === state.editingSeriesId)
    : null;
  if (parsed.ok) {
    $("series-editor-status").textContent = forecastUtils.summarizeSeries(parsed.values);
  } else if (editing) {
    $("series-editor-status").textContent = forecastUtils.summarizeSeries(editing.values);
  } else {
    $("series-editor-status").textContent = "manual";
  }
}

function updateDrawScopeControls(values) {
  const source = Array.isArray(values) ? values : [];
  if (state.drawScope === "focus" && !source.length) state.drawScope = "whole";
  const isFocus = state.drawScope === "focus";
  const span = isFocus ? clampFocusSpan(source) : { startIndex: 0, endIndex: source.length };
  const activeLength = isFocus ? span.endIndex - span.startIndex : source.length;

  $("draw-scope-whole").checked = !isFocus;
  $("draw-scope-focus").checked = isFocus;
  $("draw-scope-whole").disabled = isBusy();
  $("draw-scope-focus").disabled = isBusy() || !source.length;
  $("draw-focus-panel").hidden = !isFocus;
  $("draw-span-chip").textContent = isFocus
    ? `${span.startIndex}:${span.endIndex} · n=${activeLength}`
    : `whole · n=${source.length}`;

  const startInput = $("draw-span-start-input");
  const endInput = $("draw-span-end-input");
  startInput.min = "0";
  startInput.max = String(Math.max(0, source.length - 1));
  startInput.value = String(isFocus ? span.startIndex : 0);
  startInput.disabled = isBusy() || !isFocus;
  endInput.min = "1";
  endInput.max = String(Math.max(1, source.length));
  endInput.value = String(isFocus ? span.endIndex : Math.max(1, source.length));
  endInput.disabled = isBusy() || !isFocus;

  const lengthInput = $("draw-length-input");
  if (isFocus) lengthInput.value = String(Math.max(1, activeLength));
  lengthInput.disabled = isBusy() || isFocus;
}

function renderDrawOverview(values) {
  const line = $("draw-overview-line");
  if (!line) return;
  const source = Array.isArray(values) ? values : [];
  line.setAttribute("points", overviewPointsToSvg(source));
  const maskLeft = $("draw-overview-mask-left");
  const maskRight = $("draw-overview-mask-right");
  const brush = $("draw-overview-brush");
  const leftHandle = $("draw-overview-left-handle");
  const rightHandle = $("draw-overview-right-handle");

  if (!source.length || state.drawScope !== "focus") {
    [maskLeft, maskRight, brush, leftHandle, rightHandle].forEach((node) => {
      node.setAttribute("x", "0");
      node.setAttribute("width", "0");
    });
    return;
  }

  const span = clampFocusSpan(source);
  const left = (span.startIndex / source.length) * DRAW_OVERVIEW_WIDTH;
  const right = (span.endIndex / source.length) * DRAW_OVERVIEW_WIDTH;
  const width = Math.max(1, right - left);

  maskLeft.setAttribute("x", "0");
  maskLeft.setAttribute("width", left.toFixed(2));
  maskRight.setAttribute("x", right.toFixed(2));
  maskRight.setAttribute("width", Math.max(0, DRAW_OVERVIEW_WIDTH - right).toFixed(2));
  brush.setAttribute("x", left.toFixed(2));
  brush.setAttribute("width", width.toFixed(2));
  leftHandle.setAttribute(
    "x",
    Math.max(0, left - DRAW_OVERVIEW_HANDLE_WIDTH / 2).toFixed(2),
  );
  leftHandle.setAttribute("width", String(DRAW_OVERVIEW_HANDLE_WIDTH));
  rightHandle.setAttribute(
    "x",
    Math.min(
      DRAW_OVERVIEW_WIDTH - DRAW_OVERVIEW_HANDLE_WIDTH,
      right - DRAW_OVERVIEW_HANDLE_WIDTH / 2,
    ).toFixed(2),
  );
  rightHandle.setAttribute("width", String(DRAW_OVERVIEW_HANDLE_WIDTH));
}

function renderDrawEditor() {
  const canvas = $("draw-canvas");
  if (!canvas) return;
  const values = currentTextValues();
  updateDrawScopeControls(values);
  renderDrawOverview(values);
  const options = readDrawOptions();
  const range = options.ok ? options.options : { minValue: 0, maxValue: 1 };
  const referencePoints = valuesToDrawPoints(
    state.drawReferenceValues,
    range.minValue,
    range.maxValue,
  );
  $("draw-reference-line").setAttribute("points", drawPointsToSvg(referencePoints));
  $("draw-line").setAttribute("points", drawPointsToSvg(state.drawPoints));
}

function resetDrawEditor(values = []) {
  state.drawScope = "whole";
  state.drawPoints = [];
  state.drawPointerId = null;
  state.focusBrushDrag = null;
  state.focusSpanReady = false;
  const source = Array.isArray(values) ? values : [];
  const activeValues = activeDrawValues(source);
  state.drawReferenceValues = activeValues.slice();
  setDrawControlsFromValues(activeValues);
  if (activeValues.length) {
    const options = readDrawOptions();
    if (options.ok) {
      state.drawPoints = valuesToDrawPoints(
        activeValues,
        options.options.minValue,
        options.options.maxValue,
      );
    }
  }
  setDrawStatus(activeValues.length ? drawStatusForLength(activeValues.length) : "idle");
  renderDrawEditor();
}

function syncDrawFromText() {
  const values = currentTextValues();
  if (!values.length) {
    state.drawPoints = [];
    state.drawReferenceValues = [];
    renderDrawEditor();
    setDrawStatus("idle");
    return;
  }
  const activeValues = activeDrawValues(values);
  state.drawReferenceValues = activeValues.slice();
  setDrawControlsFromValues(activeValues);
  const options = readDrawOptions();
  if (options.ok) {
    state.drawPoints = valuesToDrawPoints(
      activeValues,
      options.options.minValue,
      options.options.maxValue,
    );
    setDrawStatus(drawStatusForLength(activeValues.length), "ok");
  }
  renderDrawEditor();
}

function applyDrawToText(options = {}) {
  const drawOptions = readDrawOptions();
  if (!drawOptions.ok) {
    setDrawStatus(drawOptions.error, "err");
    return false;
  }
  const baseValues = currentTextValues();
  if (state.drawScope === "focus") {
    const span = clampFocusSpan(baseValues);
    const activeValues = baseValues.slice(span.startIndex, span.endIndex);
    const merged = forecastUtils.mergeDrawnSeries(
      activeValues,
      state.drawPoints,
      drawOptions.options,
    );
    if (!merged.ok) {
      setDrawStatus(merged.error, "err");
      return false;
    }
    const replaced = forecastUtils.replaceSeriesSpan(
      baseValues,
      span.startIndex,
      span.endIndex,
      merged.values,
    );
    if (!replaced.ok) {
      setDrawStatus(replaced.error, "err");
      return false;
    }
    $("values-input").value = seriesValuesText(replaced.values);
    state.drawReferenceValues = merged.values.slice();
    if (options.normalize !== false) {
      state.drawPoints = valuesToDrawPoints(
        merged.values,
        drawOptions.options.minValue,
        drawOptions.options.maxValue,
      );
    }
    setDrawStatus(
      `${drawStatusForLength(merged.values.length)} · changed `
        + `${span.startIndex + merged.startIndex}:${span.startIndex + merged.endIndex}`,
      "ok",
    );
    updateEditorDraftStatus();
    renderDrawEditor();
    return true;
  }

  if (baseValues.length === drawOptions.options.length) {
    const merged = forecastUtils.mergeDrawnSeries(
      baseValues,
      state.drawPoints,
      drawOptions.options,
    );
    if (!merged.ok) {
      setDrawStatus(merged.error, "err");
      return false;
    }
    $("values-input").value = seriesValuesText(merged.values);
    state.drawReferenceValues = merged.values.slice();
    if (options.normalize !== false) {
      state.drawPoints = valuesToDrawPoints(
        merged.values,
        drawOptions.options.minValue,
        drawOptions.options.maxValue,
      );
    }
    setDrawStatus(`${drawStatusForLength(merged.values.length)} · changed ${merged.startIndex}:${merged.endIndex}`, "ok");
    updateEditorDraftStatus();
    renderDrawEditor();
    return true;
  }

  const sampled = forecastUtils.resampleDrawnSeries(state.drawPoints, drawOptions.options);
  if (!sampled.ok) {
    setDrawStatus(sampled.error, "err");
    return false;
  }
  $("values-input").value = seriesValuesText(sampled.values);
  state.drawReferenceValues = sampled.values.slice();
  if (options.normalize !== false) {
    state.drawPoints = valuesToDrawPoints(
      sampled.values,
      drawOptions.options.minValue,
      drawOptions.options.maxValue,
    );
  }
  setDrawStatus(drawStatusForLength(sampled.values.length), "ok");
  updateEditorDraftStatus();
  renderDrawEditor();
  return true;
}

function smoothValues(values) {
  return values.map((value, index, source) => {
    const left = source[Math.max(0, index - 1)];
    const right = source[Math.min(source.length - 1, index + 1)];
    return Number(((left + value + right) / 3).toFixed(6));
  });
}

function smoothEditorValues() {
  const parsed = forecastUtils.parseSeriesValues($("values-input").value);
  if (!parsed.ok) {
    setDrawStatus(parsed.error, "err");
    return;
  }
  let values = smoothValues(parsed.values);
  let activeValues = values;
  if (state.drawScope === "focus") {
    const span = clampFocusSpan(parsed.values);
    activeValues = smoothValues(parsed.values.slice(span.startIndex, span.endIndex));
    const replaced = forecastUtils.replaceSeriesSpan(
      parsed.values,
      span.startIndex,
      span.endIndex,
      activeValues,
    );
    if (!replaced.ok) {
      setDrawStatus(replaced.error, "err");
      return;
    }
    values = replaced.values;
  }
  $("values-input").value = seriesValuesText(values);
  state.drawReferenceValues = activeValues.slice();
  const options = readDrawOptions();
  if (options.ok) {
    state.drawPoints = valuesToDrawPoints(
      activeValues,
      options.options.minValue,
      options.options.maxValue,
    );
  }
  setDrawStatus(drawStatusForLength(activeValues.length), "ok");
  updateEditorDraftStatus();
  renderDrawEditor();
}

function clearDrawSketch() {
  state.drawPoints = [];
  if (state.drawScope !== "focus") {
    $("values-input").value = "";
    state.drawReferenceValues = [];
  } else {
    state.drawReferenceValues = activeDrawValues(currentTextValues()).slice();
  }
  setDrawStatus("idle");
  updateEditorDraftStatus();
  renderDrawEditor();
}

function updateEditorModeControls() {
  const mode = state.editorMode === "draw" ? "draw" : "text";
  $("editor-mode-text").checked = mode === "text";
  $("editor-mode-draw").checked = mode === "draw";
  $("drop-zone").hidden = mode !== "text";
  $("draw-editor-panel").hidden = mode !== "draw";
  if (mode === "draw") renderDrawEditor();
}

function switchEditorMode(mode) {
  state.editorMode = mode === "draw" ? "draw" : "text";
  if (state.editorMode === "draw") syncDrawFromText();
  updateEditorModeControls();
}

function drawPointFromEvent(event) {
  const canvas = $("draw-canvas");
  const rect = canvas.getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(1, (event.clientX - rect.left) / Math.max(1, rect.width))),
    y: Math.max(0, Math.min(1, (event.clientY - rect.top) / Math.max(1, rect.height))),
  };
}

function eventIsInsideElement(event, id) {
  const node = $(id);
  if (!node) return false;
  const rect = node.getBoundingClientRect();
  return (
    event.clientX >= rect.left &&
    event.clientX <= rect.right &&
    event.clientY >= rect.top &&
    event.clientY <= rect.bottom
  );
}

function appendDrawPoint(point) {
  const previous = state.drawPoints[state.drawPoints.length - 1];
  if (
    previous &&
    Math.abs(previous.x - point.x) < 0.004 &&
    Math.abs(previous.y - point.y) < 0.004
  ) {
    return;
  }
  state.drawPoints.push(point);
}

function beginDrawStroke(event, pointerId) {
  if (
    state.editorMode !== "draw" ||
    isBusy() ||
    state.drawPointerId != null ||
    state.focusBrushDrag != null
  ) {
    return false;
  }
  state.drawPointerId = pointerId;
  state.drawPoints = [];
  appendDrawPoint(drawPointFromEvent(event));
  renderDrawEditor();
  setDrawStatus("drawing");
  event.preventDefault();
  return true;
}

function moveDrawStroke(event, pointerId) {
  if (state.drawPointerId !== pointerId) return false;
  appendDrawPoint(drawPointFromEvent(event));
  renderDrawEditor();
  event.preventDefault();
  return true;
}

function finishDrawStroke(event, pointerId, shouldAppend = true) {
  if (state.drawPointerId !== pointerId) return false;
  if (shouldAppend) appendDrawPoint(drawPointFromEvent(event));
  state.drawPointerId = null;
  applyDrawToText();
  event.preventDefault();
  return true;
}

function overviewRatioFromEvent(event) {
  const canvas = $("draw-overview-canvas");
  const rect = canvas.getBoundingClientRect();
  return Math.max(0, Math.min(1, (event.clientX - rect.left) / Math.max(1, rect.width)));
}

function setFocusSpanIndexes(startIndex, endIndex, options = {}) {
  const values = currentTextValues();
  if (!values.length) return false;
  const start = Math.max(0, Math.min(values.length - 1, Number(startIndex)));
  const end = Math.max(start + 1, Math.min(values.length, Number(endIndex)));
  const span = forecastUtils.validateEditSpan(values, start, end);
  if (!span.ok) {
    setDrawStatus(span.error, "err");
    return false;
  }
  state.drawScope = "focus";
  state.focusStart = span.startIndex;
  state.focusEnd = span.endIndex;
  state.focusSpanReady = true;
  if (options.sync === false) {
    updateDrawScopeControls(values);
    renderDrawOverview(values);
  } else {
    syncDrawFromText();
  }
  return true;
}

function setFocusSpanFromRatios(startRatio, endRatio, options = {}) {
  const values = currentTextValues();
  if (!values.length) return false;
  const span = forecastUtils.brushToIndexSpan(startRatio, endRatio, values.length);
  if (!span.ok) {
    setDrawStatus(span.error, "err");
    return false;
  }
  return setFocusSpanIndexes(span.startIndex, span.endIndex, options);
}

function beginFocusBrush(event, pointerId) {
  if (
    state.editorMode !== "draw" ||
    state.drawScope !== "focus" ||
    isBusy() ||
    state.focusBrushDrag != null ||
    state.drawPointerId != null
  ) {
    return false;
  }
  const values = currentTextValues();
  if (!values.length) return false;
  const span = clampFocusSpan(values);
  const ratio = overviewRatioFromEvent(event);
  const rect = $("draw-overview-canvas").getBoundingClientRect();
  const leftClient = rect.left + (span.startIndex / values.length) * rect.width;
  const rightClient = rect.left + (span.endIndex / values.length) * rect.width;
  const threshold = 14;
  let mode = "create";
  if (Math.abs(event.clientX - leftClient) <= threshold) {
    mode = "left";
  } else if (Math.abs(event.clientX - rightClient) <= threshold) {
    mode = "right";
  } else if (event.clientX > leftClient && event.clientX < rightClient) {
    mode = "move";
  }
  state.focusBrushDrag = {
    pointerId,
    mode,
    anchorRatio: ratio,
    startIndex: span.startIndex,
    endIndex: span.endIndex,
  };
  if (mode === "create") setFocusSpanFromRatios(ratio, ratio, { sync: true });
  event.preventDefault();
  return true;
}

function moveFocusBrush(event, pointerId) {
  const drag = state.focusBrushDrag;
  if (!drag || drag.pointerId !== pointerId) return false;
  const values = currentTextValues();
  if (!values.length) return false;
  const ratio = overviewRatioFromEvent(event);
  const length = values.length;

  if (drag.mode === "move") {
    const spanLength = Math.max(1, drag.endIndex - drag.startIndex);
    const delta = Math.round((ratio - drag.anchorRatio) * length);
    const start = Math.max(0, Math.min(length - spanLength, drag.startIndex + delta));
    setFocusSpanIndexes(start, start + spanLength, { sync: true });
  } else if (drag.mode === "left") {
    setFocusSpanFromRatios(ratio, drag.endIndex / length, { sync: true });
  } else if (drag.mode === "right") {
    setFocusSpanFromRatios(drag.startIndex / length, ratio, { sync: true });
  } else {
    setFocusSpanFromRatios(drag.anchorRatio, ratio, { sync: true });
  }
  event.preventDefault();
  return true;
}

function finishFocusBrush(event, pointerId) {
  const drag = state.focusBrushDrag;
  if (!drag || drag.pointerId !== pointerId) return false;
  state.focusBrushDrag = null;
  syncDrawFromText();
  event.preventDefault();
  return true;
}

function clearSeriesForm() {
  $("values-input").value = "";
  $("series-name").value = "";
  resetDrawEditor([]);
}

function shouldShowSeriesEditor() {
  return state.isEditorOpen || state.editingSeriesId != null || state.series.length === 0;
}

function openSeriesEditor() {
  state.editingSeriesId = null;
  state.isEditorOpen = true;
  state.editorMode = "text";
  clearSeriesForm();
  setStatus("");
  render();
  $("values-input").focus();
}

function updateSeriesFormControls() {
  const isEditing = state.editingSeriesId != null;
  const visible = shouldShowSeriesEditor();
  const editing = isEditing
    ? state.series.find((series) => series.id === state.editingSeriesId)
    : null;
  $("series-editor").hidden = !visible;
  $("series-editor-title").textContent = isEditing ? `Edit ${editing ? editing.name : "series"}` : "New series";
  updateEditorDraftStatus();
  $("add-series-btn").textContent = isEditing ? "Save Series" : "Add Series";
  $("cancel-edit-btn").hidden = !visible || (!isEditing && state.series.length === 0);
  $("new-series-btn").textContent = visible && !isEditing ? "Adding" : "New";
  $("new-series-btn").disabled = isBusy() || (visible && !isEditing);
  const pane = document.querySelector(".input-pane");
  if (pane) {
    pane.classList.toggle("editing-series", isEditing);
    pane.classList.toggle("editor-open", visible);
  }
}

function startSeriesEdit(id) {
  const series = state.series.find((item) => item.id === id);
  if (!series) return;
  state.editingSeriesId = id;
  state.isEditorOpen = true;
  state.editorMode = "text";
  $("series-name").value = series.name;
  $("values-input").value = seriesValuesText(series.values);
  resetDrawEditor(series.values);
  setStatus("");
  render();
  $("values-input").focus();
}

function cancelSeriesEdit() {
  state.editingSeriesId = null;
  state.isEditorOpen = false;
  state.editorMode = "text";
  clearSeriesForm();
  setStatus("");
  render();
}

function renderSeriesList() {
  const root = $("series-list");
  root.innerHTML = "";
  if (!state.series.length) {
    const empty = document.createElement("div");
    empty.className = "empty-series";
    empty.textContent = "No series";
    root.appendChild(empty);
    return;
  }
  state.series.forEach((series, index) => {
    const item = document.createElement("div");
    item.className = "series-item";
    if (state.editingSeriesId === series.id) item.classList.add("editing");

    const singleSelect = isTemperatureAnomalyMode();
    const checkbox = document.createElement("input");
    checkbox.type = singleSelect ? "radio" : "checkbox";
    if (singleSelect) checkbox.name = "temperature-anomaly-series";
    checkbox.checked = series.enabled;
    checkbox.setAttribute("aria-label", `Select ${series.name}`);
    checkbox.addEventListener("change", () => setSeriesEnabled(series.id, checkbox.checked));

    const swatch = document.createElement("span");
    swatch.className = "series-swatch";
    swatch.style.background = series.enabled ? seriesColor(index) : getCssVar("--border-strong");

    const label = document.createElement("div");
    label.className = "series-label";
    const title = document.createElement("div");
    title.className = "series-title";
    title.textContent = series.name;
    const meta = document.createElement("div");
    meta.className = "series-meta";
    meta.textContent = forecastUtils.summarizeSeries(series.values);
    label.append(title, meta);

    const actions = document.createElement("div");
    actions.className = "series-actions";

    const edit = document.createElement("button");
    edit.type = "button";
    edit.textContent = state.editingSeriesId === series.id ? "Editing" : "Edit";
    edit.disabled = state.editingSeriesId === series.id;
    edit.addEventListener("click", () => startSeriesEdit(series.id));

    const clone = document.createElement("button");
    clone.type = "button";
    clone.textContent = "Clone";
    clone.addEventListener("click", () => addSeries(
      `${series.name} copy`,
      series.values.slice(),
      series.timestamps ? series.timestamps.slice() : null,
    ));

    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Remove";
    remove.addEventListener("click", () => removeSeries(series.id));

    actions.append(edit, clone, remove);
    item.append(checkbox, swatch, label, actions);
    root.appendChild(item);
  });
}

function attachInputChartSelection() {
  const target = $("input-chart");
  if (!target || target.dataset.selectionWired === "true" || !target.on) return;
  target.dataset.selectionWired = "true";
  target.on("plotly_selected", (event) => {
    if (!event || !event.points) return;
    const range = forecastUtils.rangeFromSelectedPoints(event.points);
    if (!range.ok) return;
    setTargetRange(
      normalizedTargetRangeForUsecase(range.startIndex, range.endIndex - 1),
      { forceHorizon: true },
    );
    updateContextControls();
    updateForecastButton();
    renderInputChart();
  });
}

function inputChartPlotArea(target) {
  const fallback = { left: 44, width: Math.max(1, target.getBoundingClientRect().width - 62) };
  const size = target && target._fullLayout && target._fullLayout._size;
  if (!size) return fallback;
  const left = Number(size.l);
  const width = Number(size.w);
  if (!Number.isFinite(left) || !Number.isFinite(width) || width <= 0) return fallback;
  return { left, width };
}

function parseAxisMillis(value) {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  const parsed = Date.parse(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function selectedTimestampMillis() {
  const length = shortestSelectedLength();
  if (length <= 0) return null;
  const timestamped = selectedSeries().find((series) => (
    series.timestamps && series.timestamps.length === series.values.length
  ));
  if (!timestamped) return null;
  const millis = timestamped.timestamps.slice(0, length).map(parseAxisMillis);
  return millis.every((value) => value != null) ? millis : null;
}

function inputChartXAxisForSeries(series) {
  const items = (series || []).filter((item) => Array.isArray(item.values) && item.values.length);
  if (!items.length) return { title: "" };
  const length = Math.min(...items.map((item) => item.values.length));
  if (length < 2) return { title: "" };
  const minSelectableIndex = minTargetStartForUsecase("temperature_anomaly", length);
  const rangeStartIndex = Math.max(0, Math.min(length - 1, minSelectableIndex));
  const axisStartIndex = rangeStartIndex < length - 1
    ? rangeStartIndex
    : Math.max(0, length - 2);
  if (!items.every((item) => item.timestamps && item.timestamps.length === item.values.length)) {
    return {
      title: "",
      autorange: false,
      range: [axisStartIndex, Math.max(axisStartIndex + 1, length - 1)],
    };
  }
  let minItem = null;
  let maxItem = null;
  let parsedCount = 0;
  for (const item of items) {
    for (const timestamp of item.timestamps) {
      const millis = parseAxisMillis(timestamp);
      if (millis == null) continue;
      parsedCount += 1;
      if (!minItem || millis < minItem.millis) minItem = { millis, timestamp };
      if (!maxItem || millis > maxItem.millis) maxItem = { millis, timestamp };
    }
  }
  const timestampCount = items.reduce((total, item) => total + item.timestamps.length, 0);
  if (parsedCount !== timestampCount) return { title: "" };
  if (!minItem || !maxItem || minItem.millis === maxItem.millis) return { title: "" };
  const timestamped = items[0];
  return {
    title: "",
    type: "date",
    autorange: false,
    range: [timestamped.timestamps[axisStartIndex], timestamped.timestamps[length - 1]],
  };
}

function inputChartPreviewSeriesForAnomaly(series) {
  return (series || []).map((item) => {
    const values = Array.isArray(item.values) ? item.values : [];
    const startIndex = Math.max(
      0,
      Math.min(values.length, minTargetStartForUsecase("temperature_anomaly", values.length)),
    );
    const timestamps = item.timestamps && item.timestamps.length === values.length
      ? item.timestamps.slice(startIndex)
      : null;
    return {
      ...item,
      values: values.slice(startIndex),
      timestamps,
      startIndex,
    };
  });
}

function inputChartAxisRangeMillis(target) {
  const range = target && target._fullLayout && target._fullLayout.xaxis
    ? target._fullLayout.xaxis.range
    : null;
  if (!range || range.length < 2) return null;
  const start = parseAxisMillis(range[0]);
  const end = parseAxisMillis(range[1]);
  return start != null && end != null && start !== end ? [start, end] : null;
}

function inputChartAxisRangeIndex(target) {
  const range = target && target._fullLayout && target._fullLayout.xaxis
    ? target._fullLayout.xaxis.range
    : null;
  if (!range || range.length < 2) return null;
  const start = Number(range[0]);
  const end = Number(range[1]);
  return Number.isFinite(start) && Number.isFinite(end) && start !== end ? [start, end] : null;
}

function nearestTimestampIndex(millis, value) {
  let bestIndex = 0;
  let bestDistance = Infinity;
  millis.forEach((item, index) => {
    const distance = Math.abs(item - value);
    if (distance < bestDistance) {
      bestIndex = index;
      bestDistance = distance;
    }
  });
  return bestIndex;
}

function chartIndexFromClientX(clientX) {
  const target = $("input-chart");
  if (!target) return null;
  const length = shortestSelectedLength();
  if (length < 2) return null;
  const rect = target.getBoundingClientRect();
  const plotArea = inputChartPlotArea(target);
  const ratio = Math.max(
    0,
    Math.min(1, (clientX - rect.left - plotArea.left) / plotArea.width),
  );
  const millis = selectedTimestampMillis();
  const axisRange = millis ? inputChartAxisRangeMillis(target) : null;
  if (millis && axisRange) {
    const axisValue = axisRange[0] + (ratio * (axisRange[1] - axisRange[0]));
    return nearestTimestampIndex(millis, axisValue);
  }
  const indexRange = inputChartAxisRangeIndex(target);
  if (indexRange) {
    const axisValue = indexRange[0] + (ratio * (indexRange[1] - indexRange[0]));
    return Math.round(Math.max(0, Math.min(length - 1, axisValue)));
  }
  return Math.round(ratio * (length - 1));
}

function chartXPosition(index) {
  const target = $("input-chart");
  const length = shortestSelectedLength();
  if (!target || length < 2) return null;
  const plotArea = inputChartPlotArea(target);
  const millis = selectedTimestampMillis();
  const axisRange = millis ? inputChartAxisRangeMillis(target) : null;
  if (millis && axisRange) {
    const boundedIndex = Math.max(0, Math.min(length - 1, index));
    const ratio = Math.max(
      0,
      Math.min(1, (millis[boundedIndex] - axisRange[0]) / (axisRange[1] - axisRange[0])),
    );
    return plotArea.left + (ratio * plotArea.width);
  }
  const indexRange = inputChartAxisRangeIndex(target);
  if (indexRange) {
    const boundedIndex = Math.max(0, Math.min(length - 1, index));
    const ratio = Math.max(
      0,
      Math.min(1, (boundedIndex - indexRange[0]) / (indexRange[1] - indexRange[0])),
    );
    return plotArea.left + (ratio * plotArea.width);
  }
  return plotArea.left + (Math.max(0, Math.min(length - 1, index)) / (length - 1)) * plotArea.width;
}

function ensureRangeDragPreview() {
  const target = $("input-chart");
  if (!target) return null;
  let preview = target.querySelector(".range-drag-preview");
  if (!preview) {
    preview = document.createElement("div");
    preview.className = "range-drag-preview";
    preview.hidden = true;
    const badge = document.createElement("span");
    badge.className = "range-drag-badge";
    preview.appendChild(badge);
    target.appendChild(preview);
  }
  return preview;
}

function updateRangeDragPreview(startIndex, currentIndex) {
  const preview = ensureRangeDragPreview();
  if (!preview) return;
  const range = normalizedTargetRangeForUsecase(startIndex, currentIndex);
  if (!range) return;
  const start = range.startIndex;
  const end = range.endIndex;
  const left = chartXPosition(start);
  const right = chartXPosition(Math.max(start, end - 1));
  if (left == null || right == null) return;
  preview.hidden = false;
  preview.style.left = `${Math.min(left, right)}px`;
  preview.style.width = `${Math.max(8, Math.abs(right - left))}px`;
  const badge = preview.querySelector(".range-drag-badge");
  if (badge) {
    badge.textContent = forecastUtils.formatContextRangeDisplay(
      selectedSeries(),
      { mode: "range", startIndex: start, endIndex: end },
    ).compact;
  }
}

function hideRangeDragPreview() {
  const preview = ensureRangeDragPreview();
  if (preview) preview.hidden = true;
}

function applyChartDragRange(startIndex, endIndex) {
  const length = shortestSelectedLength();
  if (length < 2 || startIndex == null || endIndex == null) return;
  setTargetRange(
    normalizedTargetRangeForUsecase(startIndex, endIndex),
    { forceHorizon: true },
  );
  updateContextControls();
  updateForecastButton();
  renderInputChart();
}

function attachInputChartRangeDrag() {
  const target = $("input-chart");
  if (!target || target.dataset.rangeDragWired === "true") return;
  target.dataset.rangeDragWired = "true";
  let dragStart = null;

  target.addEventListener("mousedown", (event) => {
    if (event.button !== 0) return;
    const index = chartIndexFromClientX(event.clientX);
    if (index == null) return;
    dragStart = index;
    updateRangeDragPreview(dragStart, index);
    event.preventDefault();
    event.stopPropagation();
  }, true);

  window.addEventListener("mousemove", (event) => {
    if (dragStart == null) return;
    const dragCurrent = chartIndexFromClientX(event.clientX);
    if (dragCurrent != null) updateRangeDragPreview(dragStart, dragCurrent);
    event.preventDefault();
    event.stopPropagation();
  }, true);

  window.addEventListener("mouseup", (event) => {
    if (dragStart == null) return;
    const dragEnd = chartIndexFromClientX(event.clientX);
    if (dragEnd != null) applyChartDragRange(dragStart, dragEnd);
    dragStart = null;
    hideRangeDragPreview();
    event.preventDefault();
    event.stopPropagation();
  }, true);
}

function renderInputChart() {
  const anomalyMode = isTemperatureAnomalyMode();
  const validation = anomalyMode
    ? validateTemperatureAnomalyForm({ silent: true })
    : validateForecastForm({ silent: true });
  let context = validation.ok ? validation.options.context : null;
  if (!context && !anomalyMode) {
    const fallback = forecastUtils.resolveContextSpec(selectedSeries(), { contextMode: "full" });
    context = fallback.ok ? fallback.context : null;
  }
  const chartSeries = anomalyMode ? selectedSeries() : state.series;
  const traceSeries = anomalyMode ? inputChartPreviewSeriesForAnomaly(chartSeries) : chartSeries;
  const traces = forecastUtils.buildInputContextTraces(traceSeries, anomalyMode ? null : context);
  const target = $("input-chart");
  if (target) target.classList.toggle("range-selecting", selectedSeries().length > 0);
  const rangeLayout = { shapes: [], annotations: [] };
  if (
    !anomalyMode &&
    context &&
    context.mode === "range" &&
    context.startIndex != null &&
    context.endIndex != null
  ) {
    const bounds = forecastUtils.rangeAxisBounds(chartSeries, context);
    if (bounds) {
      const rangeDisplay = forecastUtils.formatContextRangeDisplay(selectedSeries(), context);
      rangeLayout.shapes.push({
        type: "rect",
        xref: "x",
        yref: "paper",
        x0: bounds.x0,
        x1: bounds.x1,
        y0: 0,
        y1: 1,
        fillcolor: getCssVar("--range-fill", "rgba(40,102,204,0.12)"),
        line: { width: 0 },
        layer: "below",
      });
      rangeLayout.annotations.push({
        text: `ctx ${rangeDisplay.compact}`,
        x: bounds.xMid,
        y: 1.04,
        xref: "x",
        yref: "paper",
        showarrow: false,
        bgcolor: getCssVar("--accent-strong", "#194f9e"),
        bordercolor: getCssVar("--accent-strong", "#194f9e"),
        borderpad: 3,
        font: { color: "#ffffff", size: 11 },
      });
    }
  }
  const range = selectedTargetRange();
  if (range) {
    const targetContext = {
      mode: "range",
      startIndex: range.startIndex,
      endIndex: range.endIndex,
    };
    const bounds = forecastUtils.rangeAxisBounds(chartSeries, targetContext);
    if (bounds) {
      const rangeDisplay = forecastUtils.formatContextRangeDisplay(selectedSeries(), targetContext);
      rangeLayout.shapes.push({
        type: "rect",
        xref: "x",
        yref: "paper",
        x0: bounds.x0,
        x1: bounds.x1,
        y0: 0,
        y1: 1,
        fillcolor: getCssVar("--target-fill", "rgba(164,101,19,0.14)"),
        line: {
          color: getCssVar("--target-border", "rgba(164,101,19,0.55)"),
          width: 1,
        },
        layer: "below",
      });
      rangeLayout.annotations.push({
        text: `${anomalyMode ? "탐지" : "target"} ${rangeDisplay.compact}`,
        x: bounds.xMid,
        y: 0.93,
        xref: "x",
        yref: "paper",
        showarrow: false,
        bgcolor: getCssVar("--target-strong", "#a46513"),
        bordercolor: getCssVar("--target-strong", "#a46513"),
        borderpad: 3,
        font: { color: "#ffffff", size: 11 },
      });
    }
  }
  if (!rangeLayout.shapes.length) delete rangeLayout.shapes;
  if (!rangeLayout.annotations.length) delete rangeLayout.annotations;
  const plotted = plot("input-chart", traces, "Attached series", {
    dragmode: "select",
    margin: { l: 44, r: 18, t: 34, b: 54 },
    legend: {
      orientation: "h",
      x: 0.5,
      xanchor: "center",
      y: -0.18,
    },
    xaxis: anomalyMode ? inputChartXAxisForSeries(chartSeries) : { title: "" },
    selectdirection: "h",
    ...rangeLayout,
  });
  if (plotted && plotted.then) {
    plotted.then(() => {
      attachInputChartSelection();
      attachInputChartRangeDrag();
    });
  }
}

function renderResultChart() {
  const usecaseResponse = state.lastUsecaseResponse;
  const target = $("result-chart");
  if (usecaseResponse?.usecase_id === "temperature_anomaly") {
    if (target) {
      prepareResultChartContainer(target, "temperature-panel");
      target.replaceChildren();
      const panel = renderTemperatureAnomalyPanel(usecaseResponse);
      if (panel) {
        target.appendChild(panel);
      } else {
        const empty = document.createElement("div");
        empty.className = "empty-series";
        empty.textContent = "No anomaly result.";
        target.appendChild(empty);
      }
    }
    return;
  }
  if (target) prepareResultChartContainer(target, "forecast-chart");
  if (!state.lastResponse) {
    plot("result-chart", [], "Forecast result");
    return;
  }
  plot(
    "result-chart",
    forecastUtils.buildForecastTraces(state.lastResponse, state.series),
    "Forecast result",
  );
}

function prepareResultChartContainer(target, mode) {
  const previousMode = target.dataset.resultRenderMode || "";
  if (previousMode !== mode) {
    if (window.Plotly) window.Plotly.purge(target);
    target.replaceChildren();
    target.dataset.resultRenderMode = mode;
  }
  target.classList.toggle("result-usecase-panel", mode === "temperature-panel");
}

function renderCharts() {
  renderInputChart();
  renderResultChart();
  renderOccupancyChart(state.lastUsecaseResponse);
  renderOccupancySensors();
  if (occupancyActive() && occupancyState().sensorCache) {
  }
}

function statusClass(status) {
  if (status === "critical") return "usecase-status-critical";
  if (status === "warning") return "usecase-status-warning";
  if (status === "ok") return "usecase-status-ok";
  return "";
}

function statusLabel(status) {
  return STATUS_LABELS[status] || status || "참고";
}

function statusReason(status, reason = "") {
  const trimmed = String(reason || "").trim();
  return trimmed || STATUS_DEFAULT_REASONS[status] || STATUS_DEFAULT_REASONS.info;
}

function responseStatusReason(response) {
  return statusReason(response?.status, response?.raw?.status_reason);
}

function decorateStatusBadge(node, status, reason = "") {
  const text = statusLabel(status);
  const tooltip = statusReason(status, reason);
  node.classList.add("status-badge-tooltip");
  node.tabIndex = 0;
  node.textContent = text;
  node.title = tooltip;
  node.dataset.tooltip = tooltip;
  node.setAttribute("aria-label", `${text}: ${tooltip}`);
  return node;
}

function renderStatusBadge(className, status, reason = "") {
  const badge = document.createElement("span");
  badge.className = `${className} ${statusClass(status)}`.trim();
  return decorateStatusBadge(badge, status, reason);
}

function renderUsecaseCards() {
  const root = $("usecase-cards");
  if (!root) return;
  root.innerHTML = "";
  if (!state.usecases.length) {
    const empty = document.createElement("div");
    empty.className = "empty-series";
    empty.textContent = "No usecases";
    root.appendChild(empty);
    return;
  }
  state.usecases.forEach((usecase) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "usecase-card";
    if (usecase.id === state.activeUsecaseId) card.classList.add("active");
    card.disabled = isBusy();
    card.addEventListener("click", () => {
      activateUsecase(usecase.id, { loadDemo: true });
    });

    const title = document.createElement("div");
    title.className = "usecase-card-title";
    const strong = document.createElement("strong");
    strong.textContent = usecase.title;
    const chip = document.createElement("span");
    chip.className = "usecase-chip";
    chip.textContent = displayUsecaseKind(usecase.kind);
    title.append(strong, chip);

    const summary = document.createElement("p");
    summary.textContent = usecase.summary;
    card.append(title, summary);
    root.appendChild(card);
  });
}

function displayUsecaseKind(kind) {
  if (kind === "anomaly") return "anomaly detection";
  return kind || "";
}

function formatTooltipNumber(value, maximumFractionDigits = 1) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "";
  return number.toLocaleString("ko-KR", { maximumFractionDigits });
}

function tierRangeText(tier) {
  const from = Number(tier.from_kwh);
  const to = tier.to_kwh == null ? null : Number(tier.to_kwh);
  if (!Number.isFinite(from)) return "";
  if (to == null || !Number.isFinite(to)) {
    return `${formatTooltipNumber(from, 0)}kWh 초과`;
  }
  if (from <= 0) {
    return `${formatTooltipNumber(to, 0)}kWh 이하`;
  }
  return `${formatTooltipNumber(from, 0)}~${formatTooltipNumber(to, 0)}kWh`;
}

function progressiveTierTooltip(response) {
  const bill = response && response.raw ? response.raw.bill : null;
  const schedule = bill && Array.isArray(bill.tier_schedule) ? bill.tier_schedule : [];
  if (!bill || !schedule.length) return PROGRESSIVE_TIER_FALLBACK_TOOLTIP;
  const contract = bill.contract && bill.contract.label ? bill.contract.label : "주택용";
  const season = bill.season && bill.season.label ? bill.season.label : "";
  const lines = [
    `${contract}${season ? ` · ${season}` : ""} 누진 구간`,
    "월말 예측 사용량 기준으로 아래 구간 중 하나를 적용합니다.",
  ];
  schedule.forEach((tier) => {
    const basic = formatTooltipNumber(tier.basic_krw, 0);
    const rate = formatTooltipNumber(tier.rate_krw_per_kwh, 1);
    lines.push(`${tier.tier}: ${tierRangeText(tier)} · 기본 ${basic}원 · ${rate}원/kWh`);
  });
  const climate = bill.rates ? formatTooltipNumber(bill.rates.climate_rate_krw_per_kwh, 1) : "";
  const fuel = bill.rates ? formatTooltipNumber(bill.rates.fuel_adjustment_rate_krw_per_kwh, 1) : "";
  if (climate || fuel) {
    lines.push(`기후환경 ${climate || "0"}원/kWh, 연료비조정 ${fuel || "0"}원/kWh는 별도 합산됩니다.`);
  }
  return lines.join("\n");
}

function renderMetricItem(metric, response = null) {
  const item = document.createElement("div");
  item.className = "metric-item";
  if (metric.key) {
    const keyClass = String(metric.key)
      .replace(/_/g, "-")
      .replace(/[^a-z0-9-]/gi, "");
    if (keyClass) item.classList.add(`metric-item-${keyClass}`);
  }
  if (metric.status) {
    const statusClassName = String(metric.status)
      .replace(/_/g, "-")
      .replace(/[^a-z0-9-]/gi, "");
    if (statusClassName) item.classList.add(`metric-item-status-${statusClassName}`);
  }
  const head = document.createElement("div");
  head.className = "metric-head";
  const label = document.createElement("span");
  label.className = "metric-label";
  if (metric.label === "누진 구간") {
    const tooltip = progressiveTierTooltip(response);
    label.classList.add("glossary-term");
    label.tabIndex = 0;
    label.title = tooltip;
    label.dataset.tooltip = tooltip;
    label.setAttribute("aria-label", `${metric.label}: ${tooltip}`);
  }
  label.textContent = metric.label;
  const status = renderStatusBadge("metric-status", metric.status, metric.status_reason);
  head.append(label, status);
  const value = document.createElement("div");
  value.className = "metric-value";
  value.textContent = metric.unit ? `${metric.value} ${metric.unit}` : metric.value;
  item.append(head, value);
  return item;
}

function metricDisplayValue(metric) {
  if (!metric) return "";
  const value = metric.value == null ? "" : String(metric.value);
  return metric.unit ? `${value} ${metric.unit}` : value;
}

function findTemperatureMetric(metrics, predicate) {
  return metrics.find((metric) => predicate(String(metric.label || ""))) || null;
}

function appendTemperatureSummaryRow(root, label, metric, { detail = "" } = {}) {
  if (!metric) return;
  const row = document.createElement("div");
  row.className = "temperature-summary-row";
  if (metric.status) row.classList.add(`temperature-summary-row-${metric.status}`);
  if (metric.status_reason) {
    row.title = metric.status_reason;
    row.setAttribute("aria-label", `${label}: ${metric.status_reason}`);
  }

  const labelNode = document.createElement("div");
  labelNode.className = "temperature-summary-label";
  labelNode.textContent = label;

  const valueNode = document.createElement("div");
  valueNode.className = "temperature-summary-value";
  valueNode.textContent = metricDisplayValue(metric);

  row.append(labelNode, valueNode);
  if (detail) {
    const detailNode = document.createElement("div");
    detailNode.className = "temperature-summary-detail";
    detailNode.textContent = detail;
    row.appendChild(detailNode);
  }
  root.appendChild(row);
}

function renderTemperatureSummaryPanel(metricItems, response) {
  const assessment = response?.raw?.anomaly_inference || response?.raw || {};
  const panel = document.createElement("div");
  panel.className = "temperature-summary-panel";

  const head = document.createElement("div");
  head.className = "temperature-summary-head";
  const kind = document.createElement("span");
  kind.className = `usecase-kind ${statusClass(response.status)}`.trim();
  kind.textContent = response.kind || "anomaly";
  head.append(
    kind,
    renderStatusBadge("event-severity", response.status, responseStatusReason(response)),
  );
  panel.appendChild(head);

  const rows = document.createElement("div");
  rows.className = "temperature-summary-rows";
  appendTemperatureSummaryRow(
    rows,
    "탐지 수행 구간",
    findTemperatureMetric(metricItems, (label) => label === "탐지 수행 구간"),
  );
  appendTemperatureSummaryRow(
    rows,
    "관측 온도 범위",
    findTemperatureMetric(metricItems, (label) => label.startsWith("관측 온도")),
  );
  appendTemperatureSummaryRow(
    rows,
    "정상 온도 기준 범위",
    findTemperatureMetric(
      metricItems,
      (label) => label === "예측 band 범위" || label === "context 기준 범위",
    ),
    { detail: temperatureBandLabel(assessment) },
  );
  appendTemperatureSummaryRow(
    rows,
    "이상 온도 검출 구간",
    findTemperatureMetric(metricItems, (label) => label === "어노멀리 구간"),
  );
  panel.appendChild(rows);
  return panel;
}

function renderTemperatureNarrativePanel(response) {
  const panel = document.createElement("div");
  panel.className = "temperature-narrative-panel";
  const title = document.createElement("div");
  title.className = "temperature-narrative-title";
  title.textContent = displayUsecaseLabel(response);
  const content = document.createElement("div");
  content.className = `usecase-description temperature-narrative-description ${
    state.usecaseStreamingLlm ? "streaming" : ""
  }`.trim();
  renderUsecaseDescription(content, state.usecaseLiveDescription || response.text_description);
  panel.append(title, content);
  return panel;
}

function renderEventItem(event) {
  const item = document.createElement("div");
  item.className = "event-item";
  const head = document.createElement("div");
  head.className = "event-head";
  const label = document.createElement("span");
  label.className = "event-label";
  label.textContent = eventTitleText(event);
  const severity = renderStatusBadge("event-severity", event.severity, event.severity_reason);
  head.append(label, severity);
  const description = document.createElement("div");
  description.className = "event-description";
  description.textContent = event.description;
  item.append(head, description);
  return item;
}

function renderTemperatureInputEventsPanel(events) {
  if (!events.length) return null;
  const panel = document.createElement("div");
  panel.className = "event-item temperature-input-events-panel";
  const head = document.createElement("div");
  head.className = "event-head";
  const label = document.createElement("span");
  label.className = "event-label";
  label.textContent = "입력 이벤트";
  head.append(
    label,
    renderStatusBadge(
      "event-severity",
      "info",
      events[0]?.severity_reason || STATUS_DEFAULT_REASONS.info,
    ),
  );
  panel.appendChild(head);

  const list = document.createElement("div");
  list.className = "temperature-input-events-list";
  events.forEach((event) => {
    const row = document.createElement("div");
    row.className = "temperature-input-event-row";
    const time = eventPositionLabel(event);
    const labelText = event.display_label || event.label || "context event";
    const title = document.createElement("strong");
    title.textContent = compactParts(["입력 이벤트", time, labelText]);
    row.appendChild(title);
    list.appendChild(row);
  });
  panel.appendChild(list);
  return panel;
}

function removePowerSummaryMetrics() {
  document
    .querySelectorAll(
      ".usecase-result .power-summary-metrics",
    )
    .forEach((existing) => existing.remove());
}

function powerMetricByKey(response, key) {
  const metrics = Array.isArray(response?.metrics) ? response.metrics : [];
  return metrics.find((metric) => metric.key === key) || null;
}

function powerMetricValue(metric) {
  if (!metric) return "";
  return metric.unit ? `${metric.value} ${metric.unit}` : String(metric.value || "");
}

function appendPowerKpiRow(root, { label, value, detail = "", status = "", statusReason = "" }) {
  if (!value) return;
  const row = document.createElement("div");
  row.className = "power-kpi-row";
  const labelNode = document.createElement("span");
  labelNode.className = "power-kpi-label";
  labelNode.textContent = label;
  const valueNode = document.createElement("strong");
  valueNode.className = "power-kpi-value";
  valueNode.textContent = value;
  const head = document.createElement("div");
  head.className = "power-kpi-head";
  if (status) {
    head.append(labelNode, renderStatusBadge("power-kpi-status", status, statusReason));
  } else {
    head.appendChild(labelNode);
  }
  row.append(head, valueNode);
  if (detail) {
    const detailNode = document.createElement("span");
    detailNode.className = "power-kpi-detail";
    detailNode.textContent = detail;
    row.appendChild(detailNode);
  }
  root.appendChild(row);
}

function renderPowerSummaryMetrics(response, summary) {
  removePowerSummaryMetrics();
  const description = $("usecase-description");
  if (!description || !description.parentElement) return;
  const observedMetric = powerMetricByKey(response, "observed_month_kwh");
  const projectedMetric = powerMetricByKey(response, "projected_month_kwh");
  const billMetric = powerMetricByKey(response, "estimated_bill");
  const activeTier = summary?.tariff?.active_tier || response.label || "";
  const host = document.createElement("div");
  host.className = "power-summary-metrics";
  appendPowerKpiRow(host, {
    label: "현재 월간 누적 사용량",
    value: powerMetricValue(observedMetric) || (
      summary?.observed?.kwh != null ? formatKwh(summary.observed.kwh) : ""
    ),
  });
  const groundTruthText = summary?.ground_truth?.kwh != null
    ? `GT ${formatKwh(summary.ground_truth.kwh)}`
    : "";
  appendPowerKpiRow(host, {
    label: groundTruthText ? "월말 예측 사용량 (GT)" : "월말 예측 사용량",
    value: powerMetricValue(projectedMetric) || (
      summary?.forecast?.projected_month_kwh != null
        ? formatKwh(summary.forecast.projected_month_kwh)
        : ""
    ),
    detail: groundTruthText,
    status: response.status,
    statusReason: responseStatusReason(response),
  });
  appendPowerKpiRow(host, {
    label: "예상 전기요금",
    value: powerMetricValue(billMetric),
    detail: activeTier ? `누진 구간 ${activeTier}` : "",
    status: response.status,
    statusReason: responseStatusReason(response),
  });
  if (host.childElementCount) description.before(host);
}

function eventTitleText(event) {
  const position = eventPositionLabel(event);
  const label = event.display_label || (
    event.label === "temperature_outlier" ? "이상온도" : event.label
  );
  if (event.source === "input_context") {
    return compactParts(["입력 이벤트", position, label]);
  }
  return compactParts([label, position]);
}

function eventPositionLabel(event) {
  if (event.time_range) return event.time_range;
  const timestamp = shortTimestampLabel(event.timestamp);
  if (timestamp) return timestamp;
  return Number.isFinite(Number(event.index)) ? `step ${event.index}` : "";
}

function numericValue(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function formatTemperatureValue(value, maximumFractionDigits = 1) {
  const number = numericValue(value);
  if (number == null) return "";
  return `${formatTooltipNumber(number, maximumFractionDigits)} °C`;
}

function formatPercentValue(value, maximumFractionDigits = 1) {
  const number = numericValue(value);
  if (number == null) return "";
  return `${(number * 100).toFixed(maximumFractionDigits)}%`;
}

function shortTimestampLabel(value) {
  const text = String(value || "");
  const match = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/.exec(text);
  if (match) return `${match[4]}:${match[5]}`;
  if (/^\d{4}-\d{2}-\d{2}$/.test(text)) return text.slice(5);
  return text || "";
}

function quantileNumber(value) {
  const cleaned = String(value || "").trim().replace(/^q/i, "").replace(/^quantile_/i, "");
  const number = Number(cleaned);
  return Number.isFinite(number) && number > 0 && number < 1 ? number : null;
}

function formatQuantileLabel(value) {
  const text = String(value || "?").trim();
  return /^q/i.test(text) ? text : `q${text}`;
}

function formatIntervalPercent(value) {
  const rounded = Math.round(value);
  if (Math.abs(value - rounded) < 0.05) return String(rounded);
  return value.toFixed(1).replace(/\.0$/, "");
}

function temperatureBandLabel(assessment, { includeQuantiles = false } = {}) {
  const band = assessment && assessment.band ? assessment.band : {};
  const low = band.low_key || "?";
  const high = band.high_key || "?";
  const basisLabel = temperatureBandBasisLabel(assessment);
  const quantileLabel = `${formatQuantileLabel(low)}~${formatQuantileLabel(high)}`;
  const lowNumber = quantileNumber(low);
  const highNumber = quantileNumber(high);
  if (lowNumber == null || highNumber == null || highNumber <= lowNumber) {
    return `${quantileLabel} ${basisLabel}`;
  }
  const label = `${formatIntervalPercent((highNumber - lowNumber) * 100)}% ${basisLabel}`;
  return includeQuantiles ? `${label}(${quantileLabel})` : label;
}

function temperatureAssessmentUsesForecast(assessment) {
  return assessment?.method === "rolling_forecast_quantile_band";
}

function temperatureBandBasisLabel(assessment) {
  const band = assessment && assessment.band ? assessment.band : {};
  if (typeof assessment?.band_basis_label === "string" && assessment.band_basis_label.trim()) {
    return assessment.band_basis_label.trim();
  }
  if (typeof band.basis_label === "string" && band.basis_label.trim()) {
    return band.basis_label.trim();
  }
  return temperatureAssessmentUsesForecast(assessment) ? "TSFM 예측 구간" : "정상 context 구간";
}

function temperatureChartPoint(point, chart, box) {
  const maxOffset = Math.max(1, chart.points.length - 1);
  const ySpan = Math.max(0.001, chart.max - chart.min);
  const xRatio = chart.points.length <= 1 ? 0.5 : point.offset / maxOffset;
  const yRatio = (Number(point.value) - chart.min) / ySpan;
  return {
    x: box.left + (Math.max(0, Math.min(1, xRatio)) * box.width),
    y: box.top + ((1 - Math.max(0, Math.min(1, yRatio))) * box.height),
  };
}

function temperatureChartPath(points, chart, box) {
  return points.map((point, index) => {
    const coord = temperatureChartPoint(point, chart, box);
    return `${index ? "L" : "M"} ${coord.x.toFixed(1)} ${coord.y.toFixed(1)}`;
  }).join(" ");
}

function temperatureBandPath(chart, box) {
  const high = chart.points.map((point) => (
    temperatureChartPoint({ offset: point.offset, value: point.high }, chart, box)
  ));
  const low = chart.points.slice().reverse().map((point) => (
    temperatureChartPoint({ offset: point.offset, value: point.low }, chart, box)
  ));
  return high.concat(low).map((coord, index) => (
    `${index ? "L" : "M"} ${coord.x.toFixed(1)} ${coord.y.toFixed(1)}`
  )).join(" ") + " Z";
}

function temperatureAnomalySegments(assessment, indexToOffset) {
  const summaries = Array.isArray(assessment.segment_summaries)
    ? assessment.segment_summaries
    : [];
  const fromSummaries = summaries
    .map((segment) => {
      const startIndex = Number(segment.start_index);
      const endIndex = Number(segment.end_index);
      if (
        !Number.isInteger(startIndex)
        || !Number.isInteger(endIndex)
        || !indexToOffset.has(startIndex)
        || !indexToOffset.has(endIndex)
      ) {
        return null;
      }
      return {
        startIndex,
        endIndex,
        startOffset: indexToOffset.get(startIndex),
        endOffset: indexToOffset.get(endIndex),
        count: Number(segment.point_count) || 1,
        severity: segment.severity || "warning",
        severityReason: segment.severity_reason || "",
        value: numericValue(segment.representative_actual),
        observedMin: numericValue(segment.observed_min),
        observedMax: numericValue(segment.observed_max),
        maxBreachScore: numericValue(segment.max_breach_score),
        maxBreachDeltaC: numericValue(segment.max_breach_delta_c),
        timeRange: segment.time_range || "",
        durationText: segment.duration_text || "",
      };
    })
    .filter(Boolean);
  if (fromSummaries.length) return fromSummaries;

  const pointEvents = Array.isArray(assessment.point_events) ? assessment.point_events : [];
  const ordered = pointEvents
    .map((event) => ({
      index: Number(event.index),
      severity: event.severity || "warning",
      severityReason: event.severity_reason || "",
      value: numericValue(event.value),
    }))
    .filter((event) => Number.isInteger(event.index) && indexToOffset.has(event.index))
    .sort((left, right) => left.index - right.index);
  if (!ordered.length) return [];
  const groups = [];
  ordered.forEach((event) => {
    const lastGroup = groups[groups.length - 1];
    if (!lastGroup || event.index !== lastGroup[lastGroup.length - 1].index + 1) {
      groups.push([event]);
    } else {
      lastGroup.push(event);
    }
  });
  return groups.map((group) => ({
    startIndex: group[0].index,
    endIndex: group[group.length - 1].index,
    startOffset: indexToOffset.get(group[0].index),
    endOffset: indexToOffset.get(group[group.length - 1].index),
    count: group.length,
    severity: group.some((event) => event.severity === "critical") ? "critical" : "warning",
    severityReason: group.find((event) => event.severity === "critical")?.severityReason
      || group[0].severityReason
      || "",
    value: group.find((event) => event.value != null)?.value,
    observedMin: null,
    observedMax: null,
    maxBreachScore: null,
    timeRange: "",
  }));
}

function buildTemperatureAnomalyChart(assessment) {
  if (!assessment || !Array.isArray(assessment.comparisons)) return null;
  const points = assessment.comparisons
    .map((item, offset) => ({
      offset,
      index: Number(item.index),
      timestamp: item.timestamp || "",
      actual: numericValue(item.actual),
      median: numericValue(item.forecast_median ?? item.context_median),
      low: numericValue(item.low),
      high: numericValue(item.high),
      direction: item.direction || "normal",
    }))
    .filter((point) => (
      Number.isInteger(point.index)
      && point.actual != null
      && point.low != null
      && point.high != null
    ));
  if (!points.length) return null;
  const values = points.flatMap((point) => [
    point.actual,
    point.low,
    point.high,
    point.median,
  ]).filter((value) => value != null);
  const min = Math.min(...values);
  const max = Math.max(...values);
  const padding = Math.max(0.08, (max - min) * 0.18);
  const indexToOffset = new Map(points.map((point) => [point.index, point.offset]));
  return {
    points,
    min: min - padding,
    max: max + padding,
    segments: temperatureAnomalySegments(assessment, indexToOffset),
  };
}

function appendTemperatureSegmentRects(svg, chart, box) {
  if (!chart.segments.length) return;
  const maxOffset = Math.max(1, chart.points.length - 1);
  const cellWidth = chart.points.length <= 1 ? box.width : box.width / maxOffset;
  chart.segments.forEach((segment) => {
    const left = temperatureChartPoint(
      { offset: segment.startOffset, value: chart.min },
      chart,
      box,
    ).x - (cellWidth * 0.45);
    const right = temperatureChartPoint(
      { offset: segment.endOffset, value: chart.min },
      chart,
      box,
    ).x + (cellWidth * 0.45);
    const rect = svgNode("rect", {
      class: `temperature-anomaly-range ${statusClass(segment.severity)}`.trim(),
      x: Math.max(box.left, left).toFixed(1),
      y: box.top,
      width: Math.max(2, Math.min(box.left + box.width, right) - Math.max(box.left, left)).toFixed(1),
      height: box.height,
      rx: 4,
    });
    const title = svgNode("title");
    title.textContent = compactParts([
      segment.timeRange || `step ${segment.startIndex}~${segment.endIndex}`,
      segment.durationText || `${segment.count}개 시점`,
      statusLabel(segment.severity),
      segment.severityReason || "",
    ]);
    rect.appendChild(title);
    svg.appendChild(rect);
  });
}

function appendTemperatureAnomalyLine(svg, chart, box) {
  chart.segments.forEach((segment) => {
    const points = chart.points
      .filter((point) => point.index >= segment.startIndex && point.index <= segment.endIndex)
      .map((point) => ({ offset: point.offset, value: point.actual }));
    if (!points.length) return;
    if (points.length === 1) {
      const coord = temperatureChartPoint(points[0], chart, box);
      svg.appendChild(svgNode("circle", {
        class: `temperature-anomaly-dot ${statusClass(segment.severity)}`.trim(),
        cx: coord.x.toFixed(1),
        cy: coord.y.toFixed(1),
        r: 3.5,
      }));
      return;
    }
    svg.appendChild(svgNode("path", {
      class: `temperature-anomaly-line ${statusClass(segment.severity)}`.trim(),
      d: temperatureChartPath(points, chart, box),
    }));
  });
}

function parseChartTimestampMs(value) {
  const match = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/.exec(String(value || ""));
  if (!match) return null;
  const [, year, month, day, hour, minute] = match.map(Number);
  return Date.UTC(year, month - 1, day, hour, minute);
}

function temperatureAxisIntervalMinutes(spanMinutes) {
  if (spanMinutes <= 150) return 30;
  if (spanMinutes <= 390) return 60;
  if (spanMinutes <= 780) return 120;
  if (spanMinutes <= 1440) return 180;
  if (spanMinutes <= 2880) return 360;
  return 720;
}

function nearestTemperaturePointByTime(points, targetMs) {
  return points.reduce((best, point) => {
    const pointMs = parseChartTimestampMs(point.timestamp);
    if (pointMs == null) return best;
    const distance = Math.abs(pointMs - targetMs);
    if (!best || distance < best.distance) return { point, distance };
    return best;
  }, null)?.point || null;
}

function temperatureOffsetAxisTicks(chart, targetCount = 5) {
  const maxOffset = Math.max(1, chart.points.length - 1);
  const intervals = Math.max(1, Math.min(targetCount - 1, chart.points.length - 1));
  const usedOffsets = new Set();
  return Array.from({ length: intervals + 1 }, (_, index) => {
    const targetOffset = Math.round((maxOffset * index) / intervals);
    return chart.points.reduce((best, point) => {
      const distance = Math.abs(point.offset - targetOffset);
      if (!best || distance < best.distance) return { point, distance };
      return best;
    }, null)?.point || null;
  }).filter((point) => {
    if (!point || usedOffsets.has(point.offset)) return false;
    usedOffsets.add(point.offset);
    return true;
  });
}

function temperatureAxisTicks(chart) {
  const first = chart.points[0];
  const last = chart.points[chart.points.length - 1];
  const firstMs = parseChartTimestampMs(first.timestamp);
  const lastMs = parseChartTimestampMs(last.timestamp);
  if (firstMs == null || lastMs == null || lastMs <= firstMs) {
    return temperatureOffsetAxisTicks(chart);
  }
  const spanMinutes = (lastMs - firstMs) / 60000;
  let intervalMinutes = temperatureAxisIntervalMinutes(spanMinutes);
  let ticks = [];
  for (let attempt = 0; attempt < 4; attempt += 1) {
    const targetTimes = [firstMs];
    for (
      let targetMs = firstMs + (intervalMinutes * 60000);
      targetMs < lastMs;
      targetMs += intervalMinutes * 60000
    ) {
      targetTimes.push(targetMs);
    }
    targetTimes.push(lastMs);
    ticks = targetTimes
      .map((targetMs) => nearestTemperaturePointByTime(chart.points, targetMs))
      .filter(Boolean);
    const uniqueCount = new Set(ticks.map((point) => point.offset)).size;
    if (uniqueCount <= 6) break;
    intervalMinutes *= 2;
  }
  const usedOffsets = new Set();
  const uniqueTicks = ticks.filter((point) => {
    if (usedOffsets.has(point.offset)) return false;
    usedOffsets.add(point.offset);
    return true;
  });
  return uniqueTicks.length >= 2 ? uniqueTicks : temperatureOffsetAxisTicks(chart);
}

function appendTemperatureAxisTicks(svg, chart, box) {
  const ticks = temperatureAxisTicks(chart);
  const maxOffset = Math.max(1, chart.points.length - 1);
  const positionedTicks = ticks.map((point) => {
    const ratio = chart.points.length <= 1 ? 0.5 : point.offset / maxOffset;
    return {
      point,
      x: box.left + (Math.max(0, Math.min(1, ratio)) * box.width),
    };
  });
  const lastPosition = positionedTicks[positionedTicks.length - 1]?.x;
  const labelGap = 48;
  const visibleTicks = [];
  positionedTicks.forEach((tick, index) => {
    if (index === 0 || index === positionedTicks.length - 1) {
      visibleTicks.push(tick);
      return;
    }
    const previous = visibleTicks.at(-1);
    const previousGap = previous ? tick.x - previous.x : labelGap;
    const nextGap = lastPosition == null ? labelGap : lastPosition - tick.x;
    if (previousGap >= labelGap && nextGap >= labelGap) visibleTicks.push(tick);
  });
  visibleTicks.forEach(({ point, x }, index) => {
    if (index > 0 && index < visibleTicks.length - 1) {
      svg.appendChild(svgNode("line", {
        class: "temperature-anomaly-grid temperature-anomaly-grid-x",
        x1: x.toFixed(1),
        x2: x.toFixed(1),
        y1: box.top,
        y2: box.top + box.height,
      }));
    }
    const label = svgNode("text", {
      class: "temperature-anomaly-axis-label temperature-anomaly-axis-label-x",
      x: x.toFixed(1),
      y: 166,
      "text-anchor": index === 0 ? "start" : index === visibleTicks.length - 1 ? "end" : "middle",
    });
    label.textContent = shortTimestampLabel(point.timestamp) || `step ${point.index}`;
    svg.appendChild(label);
  });
}

function renderTemperatureAnomalyGraph(assessment) {
  const chart = buildTemperatureAnomalyChart(assessment);
  if (!chart) return null;
  const root = document.createElement("div");
  root.className = "temperature-anomaly-graph";
  const svg = svgNode("svg", {
    viewBox: "0 0 360 178",
    role: "img",
    "aria-label": "이상온도 탐지 구간 그래프",
  });
  const box = { left: 48, top: 14, width: 302, height: 126 };
  [0, 0.5, 1].forEach((ratio) => {
    const y = box.top + ((1 - ratio) * box.height);
    svg.appendChild(svgNode("line", {
      class: "temperature-anomaly-grid",
      x1: box.left,
      x2: box.left + box.width,
      y1: y.toFixed(1),
      y2: y.toFixed(1),
    }));
  });
  svg.appendChild(svgNode("line", {
    class: "temperature-anomaly-axis",
    x1: box.left,
    x2: box.left,
    y1: box.top,
    y2: box.top + box.height,
  }));
  svg.appendChild(svgNode("line", {
    class: "temperature-anomaly-axis",
    x1: box.left,
    x2: box.left + box.width,
    y1: box.top + box.height,
    y2: box.top + box.height,
  }));
  appendTemperatureAxisTicks(svg, chart, box);
  appendTemperatureSegmentRects(svg, chart, box);
  svg.appendChild(svgNode("path", {
    class: "temperature-anomaly-band",
    d: temperatureBandPath(chart, box),
  }));
  const medianPoints = chart.points
    .filter((point) => point.median != null)
    .map((point) => ({ offset: point.offset, value: point.median }));
  if (medianPoints.length > 1) {
    svg.appendChild(svgNode("path", {
      class: "temperature-anomaly-median",
      d: temperatureChartPath(medianPoints, chart, box),
    }));
  }
  svg.appendChild(svgNode("path", {
    class: "temperature-anomaly-actual",
    d: temperatureChartPath(chart.points.map((point) => ({
      offset: point.offset,
      value: point.actual,
    })), chart, box),
  }));
  appendTemperatureAnomalyLine(svg, chart, box);
  const yTop = svgNode("text", {
    class: "temperature-anomaly-axis-label temperature-anomaly-axis-label-y",
    x: box.left - 8,
    y: box.top + 4,
    "text-anchor": "end",
  });
  yTop.textContent = formatTemperatureValue(chart.max, 1);
  const yBottom = svgNode("text", {
    class: "temperature-anomaly-axis-label temperature-anomaly-axis-label-y",
    x: box.left - 8,
    y: box.top + box.height + 4,
    "text-anchor": "end",
  });
  yBottom.textContent = formatTemperatureValue(chart.min, 1);
  svg.append(yTop, yBottom);
  root.appendChild(svg);

  const legend = document.createElement("div");
  legend.className = "temperature-anomaly-legend";
  [
    ["band", temperatureBandLabel(assessment)],
    ["actual", "실측 온도"],
    ["median", temperatureAssessmentUsesForecast(assessment) ? "예측 중앙값" : "context 중앙값"],
    ["range", "이상 구간"],
  ].forEach(([id, text]) => {
    const item = document.createElement("span");
    item.className = "temperature-anomaly-legend-item";
    const swatch = document.createElement("span");
    swatch.className = `temperature-anomaly-swatch temperature-anomaly-${id}`;
    const label = document.createElement("span");
    label.textContent = text;
    item.append(swatch, label);
    legend.appendChild(item);
  });
  root.appendChild(legend);
  return root;
}

function temperatureAnomalySummary(assessment) {
  const segmentCount = Number(assessment.anomaly_segment_count) || 0;
  const pointCount = Number(assessment.anomaly_point_count) || 0;
  const durations = Array.isArray(assessment.segment_summaries)
    ? assessment.segment_summaries
      .map((segment) => String(segment.duration_text || "").trim())
      .filter(Boolean)
    : [];
  return compactParts([
    temperatureSegmentCountSummary(segmentCount, durations, pointCount),
    `${temperatureBandLabel(assessment)} 밖`,
  ]);
}

function temperatureSegmentCountSummary(segmentCount, durations = [], pointCount = 0) {
  if (!segmentCount) return "정상 온도";
  if (durations.length === segmentCount && durations.length) {
    if (segmentCount === 1) return `1개 구간 (${durations[0]})`;
    const durationSummary = durations
      .map((duration, index) => `${index + 1}구간 ${duration}`)
      .join(", ");
    return `${segmentCount}개 구간 (${durationSummary})`;
  }
  return pointCount ? `${segmentCount}개 구간 (${pointCount}개 시점)` : `${segmentCount}개 구간`;
}

function temperatureSegmentDirectionLabel(direction) {
  if (direction === "drop") return "하락";
  if (direction === "rise") return "상승";
  if (direction === "mixed") return "혼합";
  return "이탈";
}

function temperatureSegmentObservedRange(segment) {
  const low = numericValue(segment.observed_min);
  const high = numericValue(segment.observed_max);
  if (low != null && high != null) {
    if (Math.abs(low - high) < 1e-9) return formatTemperatureValue(low);
    return `${formatTemperatureValue(low)}~${formatTemperatureValue(high)}`;
  }
  const representative = numericValue(segment.representative_actual);
  return representative != null ? formatTemperatureValue(representative) : "";
}

function temperatureSegmentDeviationText(segment) {
  const explicit = numericValue(segment.max_breach_delta_c);
  const direction = segment.direction || "";
  if (explicit != null) {
    if (direction === "drop") return `기준보다 ${formatTemperatureValue(explicit)} 낮음`;
    if (direction === "rise") return `기준보다 ${formatTemperatureValue(explicit)} 높음`;
    return `기준 이탈 ${formatTemperatureValue(explicit)}`;
  }
  const observed = numericValue(segment.representative_actual);
  const low = numericValue(segment.reference_low);
  const high = numericValue(segment.reference_high);
  if (observed == null) return "";
  if (direction === "drop" && low != null) {
    return `기준보다 ${formatTemperatureValue(Math.max(0, low - observed))} 낮음`;
  }
  if (direction === "rise" && high != null) {
    return `기준보다 ${formatTemperatureValue(Math.max(0, observed - high))} 높음`;
  }
  return "";
}

function renderTemperatureSegmentList(assessment) {
  const summaries = Array.isArray(assessment.segment_summaries)
    ? assessment.segment_summaries
    : [];
  if (!summaries.length) return null;
  const list = document.createElement("div");
  list.className = "temperature-segment-list";
  summaries.slice(0, 5).forEach((segment, index) => {
    const row = document.createElement("div");
    row.className = "temperature-segment-row";
    const head = document.createElement("div");
    head.className = "temperature-segment-head";
    const title = document.createElement("span");
    title.className = "temperature-segment-title";
    const rangeLabel = segment.time_range || segment.index_range || `구간 ${index + 1}`;
    title.textContent = `${segment.ordinal || index + 1}구간 · ${rangeLabel}`;
    head.append(
      title,
      renderStatusBadge(
        "event-severity",
        segment.severity || "warning",
        segment.severity_reason,
      ),
    );

    const detail = document.createElement("div");
    detail.className = "temperature-segment-detail";
    const detailRange = segment.time_range || segment.index_range;
    detail.textContent = compactParts([
      detailRange ? `탐지 ${detailRange}` : "",
      segment.duration_text || (segment.point_count ? `${segment.point_count}개 시점` : ""),
      temperatureSegmentDirectionLabel(segment.direction),
      temperatureSegmentObservedRange(segment)
        ? `관측 ${temperatureSegmentObservedRange(segment)}`
        : "",
      temperatureSegmentDeviationText(segment),
    ]);
    row.append(head, detail);
    list.appendChild(row);
  });
  if (summaries.length > 5) {
    const more = document.createElement("div");
    more.className = "temperature-segment-detail";
    more.textContent = `외 ${summaries.length - 5}개 구간`;
    list.appendChild(more);
  }
  return list;
}

function renderTemperatureAnomalyPanel(response) {
  const assessment = response && response.raw ? response.raw.anomaly_inference : null;
  if (!assessment || !Array.isArray(assessment.comparisons) || !assessment.comparisons.length) {
    return null;
  }
  const panel = document.createElement("div");
  panel.className = "temperature-anomaly-panel";
  const head = document.createElement("div");
  head.className = "temperature-anomaly-head";
  const title = document.createElement("span");
  title.className = "temperature-anomaly-title";
  title.textContent = "이상온도 구간";
  head.append(title, renderStatusBadge("event-severity", response.status, responseStatusReason(response)));
  panel.appendChild(head);

  const meta = document.createElement("div");
  meta.className = "temperature-anomaly-meta";
  meta.textContent = temperatureAnomalySummary(assessment);
  panel.appendChild(meta);

  const graph = renderTemperatureAnomalyGraph(assessment);
  if (graph) panel.appendChild(graph);
  const segmentList = renderTemperatureSegmentList(assessment);
  if (segmentList) panel.appendChild(segmentList);
  return panel;
}

function setupOccupancyExpand() {
  const btn = $("occupancy-expand-btn");
  const region = $("occupancy-region");
  if (!btn || !region || btn.dataset.wired) return;
  btn.dataset.wired = "1";
  const setExpanded = (on) => {
    region.classList.toggle("occupancy-region--expanded", on);
    if (on) {
      region.setAttribute("role", "region");
      region.setAttribute("aria-label", "\uc7ac\uc2e4/\ubd80\uc7ac \ud0c0\uc784\ub77c\uc778 \ud655\ub300");
    } else {
      region.removeAttribute("role");
      region.removeAttribute("aria-label");
    }
    btn.setAttribute("aria-pressed", on ? "true" : "false");
    btn.textContent = on ? "\u2935 \uCD95\uC18C" : "\u2934 \uD655\uB300";
    const chart = $("occupancy-chart");
    if (chart) {
      // expand: let the CSS flex own the chart height (clear the P7-M1 row-count inline min-height that would
      // otherwise pin the chart short + overflow the fixed column); collapse: restore the saved inline floor.
      if (on) {
        chart.dataset.savedMinHeight = chart.style.minHeight || "";
        chart.style.minHeight = "";
      } else {
        chart.style.minHeight = chart.dataset.savedMinHeight || "";
      }
    }
    if (window.Plotly && chart && typeof requestAnimationFrame === "function") {
      requestAnimationFrame(() => {   // measure the new flex height before resizing, then re-pin the cursor
        if ($("occupancy-chart")) window.Plotly.Plots.resize($("occupancy-chart"));
        applyOccupancyFrame();
      });
    }
  };
  btn.addEventListener("click", () => {
    setExpanded(!region.classList.contains("occupancy-region--expanded"));
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && region.classList.contains("occupancy-region--expanded")) {
      setExpanded(false);
    }
  });
}

function renderOccupancyControls(response) {
  const host = $("occupancy-controls-host");
  const occ = response && response.raw ? response.raw.occupancy : null;
  if (!host || !occ) return;
  setupOccupancyExpand();
  host.innerHTML = "";
  const occState = occupancyState();

  const decodeWrap = document.createElement("div");
  decodeWrap.className = "occupancy-decode-seg";
  const decodeLabel = document.createElement("span");
  decodeLabel.className = "occupancy-decode-seg-label";
  decodeLabel.textContent = "decode";
  decodeWrap.appendChild(decodeLabel);
  const decodeChips = document.createElement("div");
  decodeChips.className = "occupancy-decode-chips";
  decodeChips.setAttribute("role", "radiogroup");
  decodeChips.setAttribute("aria-label", "decode mode");
  (occ.available_decode_modes || ["door_reset"]).forEach((mode) => {
    const leak = mode === "teacher" || mode === "trivial";
    const selected = mode === occ.decode_mode;
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = `occupancy-decode-chip ${leak ? "is-leak" : "is-honest"}${selected ? " is-selected" : ""}`;
    chip.setAttribute("role", "radio");
    chip.setAttribute("aria-checked", selected ? "true" : "false");
    if (leak) chip.title = `${mode}: GT-leak \uCC38\uACE0\uC6A9, \uBC30\uD3EC \uAE08\uC9C0`;
    const name = document.createElement("span");
    name.className = "occupancy-decode-chip-name";
    name.textContent = mode;
    chip.appendChild(name);
    if (leak) {
      const warn = document.createElement("span");
      warn.className = "occupancy-decode-chip-warn";
      warn.textContent = "\u26A0";
      chip.appendChild(warn);
    }
    chip.disabled = isBusy();
    chip.addEventListener("click", () => {
      if (mode === occ.decode_mode) return;
      occState.decodeMode = mode;
      runSelectedUsecase();
    });
    decodeChips.appendChild(chip);
  });
  decodeWrap.appendChild(decodeChips);
  host.appendChild(decodeWrap);

  const sensors = occ.sensors || [];
  const allIds = sensors.map((s) => s.type_id).sort((a, b) => a - b);
  const availableCombos = occ.available_combos || [];
  const deviceState = occState.deviceState || (occState.deviceState = {});
  // M-rev: sensor selection lives in a collapsible panel (default CLOSED) -> a clean toolbar; expand to pick.
  const sensorPanel = document.createElement("div");
  sensorPanel.className = "occupancy-sensor-panel";
  const sensorBtn = document.createElement("button");
  sensorBtn.type = "button";
  sensorBtn.className = `occupancy-sensor-toggle-btn${occState.sensorPanelOpen ? " is-open" : ""}`;
  sensorBtn.setAttribute("aria-expanded", occState.sensorPanelOpen ? "true" : "false");
  sensorBtn.innerHTML =
    '<span class="occ-sensorbtn-caret" aria-hidden="true">▸</span><span>센서 선택</span>';
  const toggles = document.createElement("div");
  toggles.className = "occupancy-sensor-toggles";
  toggles.hidden = !occState.sensorPanelOpen;
  sensorBtn.addEventListener("click", () => {
    const open = !occupancyState().sensorPanelOpen;
    occupancyState().sensorPanelOpen = open;
    toggles.hidden = !open;
    sensorBtn.classList.toggle("is-open", open);
    sensorBtn.setAttribute("aria-expanded", open ? "true" : "false");
  });
  // One group per capability; per-DEVICE checkboxes (anonymized channel labels). The model masks at the
  // capability level, so device toggles fold down: a capability drops only when ALL its devices are off.
  sensors.forEach((sensor) => {
    const group = document.createElement("div");
    group.className = "occupancy-device-group";
    const cap = document.createElement("span");
    cap.className = "occupancy-device-cap";
    cap.textContent = sensor.display_name || sensor.capability;
    group.appendChild(cap);
    const devices = sensor.devices && sensor.devices.length ? sensor.devices : [sensor.capability];
    devices.forEach((label) => {
      if (deviceState[label] === undefined) deviceState[label] = true;
      const item = document.createElement("label");
      item.className = "occupancy-device-toggle";
      const box = document.createElement("input");
      box.type = "checkbox";
      box.checked = deviceState[label] !== false;
      box.disabled = isBusy();
      box.addEventListener("change", () => {
        const prev = deviceState[label];
        deviceState[label] = box.checked;
        const ids = window.TSFMOccupancyUtils.activeCapabilityIds(sensors, deviceState);
        if (!ids.length) {
          box.checked = true;
          deviceState[label] = true;
          return;
        }
        if (!window.TSFMOccupancyUtils.isComboAvailable(ids, allIds, availableCombos)) {
          setStatus("이 센서 조합은 예시 아티팩트에 없습니다.", "warn");
          box.checked = prev !== false;
          deviceState[label] = prev;
          return;
        }
        occState.sensorTypeIds = ids.length === allIds.length ? null : ids;
        setStatus("센서 선택 변경됨 · Run Usecase를 누르면 반영됩니다.", "warn");
      });
      const txt = document.createElement("span");
      txt.textContent = label;
      item.append(box, txt);
      group.appendChild(item);
    });
    toggles.appendChild(group);
  });
  sensorPanel.append(sensorBtn, toggles);
  host.appendChild(sensorPanel);

  const pbState = occupancyPlaybackState();
  const stepCount = (occ.steps_columns.p_occupy || []).length;
  const pbRow = document.createElement("div");
  pbRow.className = "occupancy-playback";

  const playBtn = document.createElement("button");
  playBtn.type = "button";
  playBtn.id = "occupancy-play-btn";
  playBtn.className = "occupancy-play-btn";
  playBtn.textContent = pbState.playing ? "⏸ 일시정지" : "▶ 재생";
  playBtn.disabled = isBusy();
  playBtn.addEventListener("click", () => {
    const pb = occupancyPlaybackState();
    if (pb.playing) {
      teardownOccupancyPlayback();
      updateFollowPill();
    } else {
      if (pb.timeline && pb.frac >= pb.timeline.n - 1) pb.frac = 0;
      pb.revealActive = true;     // stream-reveal mode: clip prediction traces to the cursor
      pb.lastRevealIdx = -1;
      pb.playing = true;
      pb.lastTs = window.performance ? performance.now() : 0;
      applyOccupancyFrame();      // immediate feedback before the rAF loop
      pb.rafId = requestAnimationFrame(occupancyPlaybackTick);
      syncOccupancyPlayButton();
    }
  });
  pbRow.appendChild(playBtn);

  const speedSel = document.createElement("select");
  speedSel.className = "occupancy-speed-select";
  speedSel.title = "데이터 타임라인 기준 재생 속도입니다.";
  const PB = window.TSFMOccupancyPlayback || {};
  const speedTimeline = PB.playbackTimeline ? PB.playbackTimeline(occ.steps_columns || {}) : null;
  OCCUPANCY_SPEEDS.forEach((s) => {
    const opt = document.createElement("option");
    opt.value = String(s);
    opt.textContent = PB.playbackRateLabel
      ? PB.playbackRateLabel(s, OCCUPANCY_MS_PER_STEP, speedTimeline)
      : `${s}x`;
    opt.title = "데이터 타임라인 기준 재생 속도";
    if (s === pbState.speed) opt.selected = true;
    speedSel.appendChild(opt);
  });
  speedSel.addEventListener("change", () => {
    occupancyPlaybackState().speed = Number(speedSel.value);
  });
  const speedWrap = document.createElement("label");
  speedWrap.className = "occupancy-speed-wrap";
  speedWrap.title = "데이터 타임라인 기준 재생 속도입니다.";
  speedWrap.append(document.createTextNode("재생 속도"), speedSel);
  pbRow.appendChild(speedWrap);


  const scrub = document.createElement("input");
  scrub.type = "range";
  scrub.id = "occupancy-scrub";
  scrub.className = "occupancy-playback-scrub";
  scrub.setAttribute("aria-label", "\uc7ac\uc0dd \uc704\uce58");
  scrub.min = "0";
  scrub.max = String(Math.max(0, stepCount - 1));
  scrub.step = "1";
  scrub.value = String(Math.round(pbState.frac));
  scrub.addEventListener("input", () => {
    const pb = occupancyPlaybackState();
    pb.revealActive = true;   // scrubbing reveals up to the chosen point
    pb.frac = Number(scrub.value);
    applyOccupancyFrame();
  });
  pbRow.appendChild(scrub);

  const readout = document.createElement("span");
  readout.id = "occupancy-playback-time";
  readout.className = "occupancy-playback-time";
  pbRow.appendChild(readout);

  host.appendChild(pbRow);

  // --- Unified "\ubcf4\uae30 \uc635\uc158" (view options) box: input sensors + GT toggles ---
  const opts = document.createElement("div");
  opts.className = "occupancy-options";
  opts.setAttribute("role", "group");
  opts.setAttribute("aria-label", "\ubcf4\uae30 \uc635\uc158");
  const optsTitle = document.createElement("span");
  optsTitle.className = "occupancy-options-title";
  optsTitle.textContent = "\ubcf4\uae30 \uc635\uc158";
  opts.appendChild(optsTitle);
  const optsGrid = document.createElement("div");
  optsGrid.className = "occupancy-options-grid";
  const makeOccOption = (labelText, checked, onChange) => {
    const lab = document.createElement("label");
    lab.className = "occupancy-option";
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = checked;
    box.disabled = isBusy();
    box.addEventListener("change", () => onChange(box.checked));
    const span = document.createElement("span");
    span.textContent = labelText;
    lab.append(box, span);
    return lab;
  };
  // (1) \uc785\ub825 \uc13c\uc11c (input sensors) default ON -> collapses the per-device rows when off
  optsGrid.appendChild(makeOccOption("\uc785\ub825 \uc13c\uc11c", occState.showSensors, (on) => {
    occupancyState().showSensors = on;
    renderOccupancySensors();
  }));
  // (2) \uc815\ub2f5 \ud45c\uc2dc (show GT) default ON -> occupancy band + door 3-class GT, all at once
  optsGrid.appendChild(makeOccOption("\uc815\ub2f5 \ud45c\uc2dc", occState.showGroundTruth !== false, (on) => {
    occupancyState().showGroundTruth = on;
    applyOccupancyGtVisibility();
  }));
  opts.appendChild(optsGrid);
  host.appendChild(opts);
}

// Show/hide ALL ground-truth overlays at once: the occupancy GT shading band (layout rect shapes, layer
// "below") + the event-GT traces (door verticals + GT enter/leave marks). Uses per-shape `visible` (NEVER
// splices shapes) so the cursor=shapes[len-1] / pulse=len-2 / glow=len-3 indices + the name-keyed reveal
// (disjoint from GT) stay valid -- no plot()/init/rAF churn.
function applyOccupancyGtVisibility() {
  const gd = $("occupancy-chart");
  if (!gd || !window.Plotly || !gd.data || !gd.layout) return;
  const show = occupancyState().showGroundTruth !== false;
  const idxs = [];
  gd.data.forEach((tr, i) => { if (OCC_GT_TRACE_NAMES.has(tr.name)) idxs.push(i); });
  if (idxs.length) window.Plotly.restyle(gd, { visible: !!show }, idxs);
  const shapes = gd.layout.shapes || [];
  const patch = {};
  shapes.forEach((sh, i) => {
    if (sh && sh.type === "rect" && sh.layer === "below") patch[`shapes[${i}].visible`] = show;
  });
  if (Object.keys(patch).length) window.Plotly.relayout(gd, patch);
}

function setupOccupancyClickInspect() {
  // Click a point -> show ALL values at that step. Map click->step by x->nearest timestamp_unix (NOT
  // pointIndex: the continuous curves are decimated, so pointIndex is a strided index).
  const gd = $("occupancy-chart");
  if (!gd || !gd.on || gd.dataset.clickWired) return;
  gd.dataset.clickWired = "1";
  const toMs = (v) => (typeof v === "number" ? v : Date.parse(v));
  gd.on("plotly_click", (ev) => {
    if (!ev || !ev.points || !ev.points.length || !window.TSFMOccupancyUtils) return;
    const occ = state.lastUsecaseResponse && state.lastUsecaseResponse.raw
      ? state.lastUsecaseResponse.raw.occupancy : null;
    if (!occ || !occ.steps_columns || !occ.steps_columns.timestamp_unix) return;
    const idx = window.TSFMOccupancyUtils.nearestIndex(occ.steps_columns.timestamp_unix, toMs(ev.points[0].x));
    renderOccupancyInspect(idx);
    const pb = occupancyPlaybackState();
    if (!pb.playing && pb.timeline) {  // snap the cursor to the inspected step when paused
      pb.frac = idx;
      applyOccupancyFrame();
    }
  });
  gd.on("plotly_doubleclick", () => {
    const card = $("occupancy-inspect");
    if (card) {
      card.hidden = true;
      delete card.dataset.stepIdx;
    }
  });
}

function renderOccupancyInspect(idx) {
  // F5: a premium "\uc608\uce21 \uc0c1\uc138" card -- GT vs prediction face-off with confidence + a segmented
  // event-probability bar. Click maps to idx via nearestIndex (curves are decimated); refreshes on decode/combo.
  const card = $("occupancy-inspect");
  const occ = state.lastUsecaseResponse && state.lastUsecaseResponse.raw
    ? state.lastUsecaseResponse.raw.occupancy : null;
  if (!card || !occ || !occ.steps_columns) return;
  const sc = occ.steps_columns;
  const n = (sc.p_occupy || []).length;
  if (!(idx >= 0 && idx < n)) { card.hidden = true; return; }
  const at = (col) => (col && col[idx] != null ? col[idx] : null);
  const num = (v, d) => (v == null ? "--" : Number(v).toFixed(d == null ? 3 : d));
  const occWord = (v) => (v != null && v >= 0.5 ? "\uc7ac\uc2e4" : "\ubd80\uc7ac");
  const EVKO = { stay: "None", enter: "\uadc0\uac00", leave: "\uc678\ucd9c" };
  const evName = (s) => (s == null ? "--" : (EVKO[String(s)] || String(s)));
  const el = (tag, cls, txt) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (txt != null) e.textContent = txt;
    return e;
  };
  const verdictChip = (ok) => el("span", `occupancy-chip ${ok ? "is-ok" : "is-err"}`, ok ? "\u2713" : "\u2717");

  const pOcc = at(sc.p_occupy);
  const occupied = pOcc != null && pOcc >= 0.5;
  const occCorrect = at(sc.correct_occupancy);
  card.hidden = false;
  card.dataset.stepIdx = String(idx);
  card.classList.toggle("is-correct", occCorrect != null && occCorrect >= 0.5);
  card.classList.toggle("is-wrong", occCorrect != null && occCorrect < 0.5);
  card.innerHTML = "";

  // --- header: title + timestamp + step badge + overall verdict + close ---
  // Header is deliberately DISTINCT from the live status card: a "\uc120\ud0dd \uc2dc\uc810 \ubd84\uc11d" kicker + a big
  // mono timestamp (a FROZEN step T) + a "live\uc640\uc758 \ucc28\uc774" delta chip so it never reads as "now".
  const head = el("div", "occupancy-inspect-head");
  const idblk = el("div", "occupancy-inspect-idblk");
  idblk.append(el("span", "occupancy-inspect-kicker", "\ud83d\udd0d \uc120\ud0dd \uc2dc\uc810 \ubd84\uc11d"));
  idblk.append(el("span", "occupancy-inspect-bigts",
    sc.timestamp && sc.timestamp[idx] != null ? String(sc.timestamp[idx]) : `step ${idx}`));
  head.append(idblk);
  head.append(el("span", "occ-pred__step", `${idx + 1}/${n}`));
  const nowIdx = Math.round(occupancyPlaybackState().frac || 0);
  const tu = sc.timestamp_unix;
  if (tu && tu[idx] != null && tu[nowIdx] != null && idx !== nowIdx) {
    const dMin = Math.round((Number(tu[nowIdx]) - Number(tu[idx])) / 60);
    head.append(el("span", "occupancy-inspect-delta",
      dMin > 0 ? `live\ubcf4\ub2e4 ${dMin}\ubd84 \uc804` : `live\ubcf4\ub2e4 ${-dMin}\ubd84 \ud6c4`));
  } else {
    head.append(el("span", "occupancy-inspect-delta is-now", "\uc9c0\uae08\uacfc \ub3d9\uc77c"));
  }
  if (occCorrect != null) {
    head.append(el("span", `occ-pred__verdict ${occCorrect >= 0.5 ? "is-ok" : "is-err"}`,
      occCorrect >= 0.5 ? "\uc815\ub2f5 \uc77c\uce58" : "\uc815\ub2f5 \ubd88\uc77c\uce58"));
  }
  const close = el("button", "occupancy-inspect-close", "\u00d7");
  close.type = "button";
  close.addEventListener("click", () => { card.hidden = true; delete card.dataset.stepIdx; });
  head.append(close);
  card.appendChild(head);

  // --- occupancy face-off: GT vs prediction + confidence bar ---
  const occBlk = el("div", "occ-pred__occ");
  const gtCol = el("div", "occ-pred__col occ-pred__col--gt");
  gtCol.append(el("span", "occ-pred__coltag", "\uc815\ub2f5(GT)"));
  gtCol.append(el("span", "occ-pred__big", occWord(at(sc.y_state))));
  const prCol = el("div", "occ-pred__col occ-pred__col--pred");
  const prTop = el("div", "occ-pred__predtop");
  prTop.append(el("span", "occ-pred__coltag", "\uc608\uce21"));
  prTop.append(el("span", `occ-pred__big ${occupied ? "is-occ" : "is-vac"}`, occWord(pOcc)));
  if (occCorrect != null) prTop.append(verdictChip(occCorrect >= 0.5));
  prCol.append(prTop);
  const bar = el("div", "occ-pred__bar");
  const fill = el("i", occupied ? "is-occ" : "is-vac");
  fill.style.width = `${Math.round((pOcc == null ? 0 : pOcc) * 100)}%`;
  bar.append(fill, el("b", "occ-pred__bartick"));   // <b> = the 50% threshold marker
  prCol.append(bar);
  prCol.append(el("span", "occ-pred__barnote", `\ud655\uc2e0\ub3c4 p=${num(pOcc, 2)}`));
  occBlk.append(gtCol, prCol);
  card.appendChild(occBlk);

  // --- event face-off: GT vs predicted + segmented stay/enter/leave probability bar ---
  const evBlk = el("div", "occ-pred__event");
  const evHead = el("div", "occ-pred__evhead");
  evHead.append(el("span", "occ-pred__evlabel",
    `\uc774\ubca4\ud2b8 \u00b7 \uc815\ub2f5 ${evName(at(sc.y_event_name))} \u2192 \uc608\uce21 ${evName(at(sc.pred_event_name))}`));
  const evCorrect = at(sc.correct_event);
  if (evCorrect != null) evHead.append(verdictChip(evCorrect >= 0.5));
  evBlk.append(evHead);
  const seg = el("div", "occ-pred__segbar");
  const mkSeg = (cls, v, label) => {
    const s = el("i", cls);
    s.style.flex = String(Math.max(0, v == null ? 0 : v));
    s.title = `${label} ${num(v, 2)}`;
    return s;
  };
  seg.append(
    mkSeg("seg-stay", at(sc.p_stay), "\uc815\uc801"),
    mkSeg("seg-enter", at(sc.p_enter), "\uadc0\uac00"),
    mkSeg("seg-leave", at(sc.p_leave), "\uc678\ucd9c"),
  );
  evBlk.append(seg);
  const segLegend = el("div", "occ-pred__seglegend",
    `\uc815\uc801 ${num(at(sc.p_stay), 2)} \u00b7 \uadc0\uac00 ${num(at(sc.p_enter), 2)} \u00b7 \uc678\ucd9c ${num(at(sc.p_leave), 2)}`);
  evBlk.append(segLegend);
  card.appendChild(evBlk);

  // --- sensors at this step (per-device, via nearestIndex on the sensor grid) ---
  const sensBlk = el("div", "occ-pred__sensors");
  const cache = occupancyState().sensorCache;
  if (cache && cache.columns && cache.columns.timestamp_unix && window.TSFMOccupancyUtils) {
    const tMs = (sc.timestamp_unix && window.TSFMOccupancyUtils.isIndexSurrogate(sc.timestamp_unix))
      ? idx   // surrogate: the step IS its own index; match the sensor grid 1:1 (no *1000)
      : (sc.timestamp_unix ? Number(sc.timestamp_unix[idx]) : idx) * 1000;
    const j = window.TSFMOccupancyUtils.nearestIndex(cache.columns.timestamp_unix, tMs);
    (cache.devices || cache.capabilities || []).forEach((dev) => {
      const col = cache.columns[dev];
      const chipEl = el("span", "occ-pred__senschip");
      chipEl.append(el("b", null, dev), document.createTextNode(" " + (col && col[j] != null ? num(col[j], 2) : "--")));
      sensBlk.append(chipEl);
    });
  } else {
    sensBlk.append(el("span", "occ-pred__senshint",
      "(\uc13c\uc11c \ubbf8\ub85c\ub4dc \u2014 '\uc785\ub825 \uc13c\uc11c \ubcf4\uae30'\ub97c \ucf1c\uc138\uc694)"));
  }
  card.appendChild(sensBlk);
}

function occupancyChartColors() {
  return {
    band: getCssVar("--occ-band", "rgba(168, 192, 224, 0.55)"),
    line: getCssVar("--chart-line", "#1f4e79"),
    enter: getCssVar("--ok", "#2e7d32"),
    leave: getCssVar("--err", "#c62828"),
    other: getCssVar("--accent", "#7f3f98"),
    stayLine: getCssVar("--muted", "#9e9e9e"),
    stayFill: "rgba(158, 158, 158, 0.20)",
  };
}

const OCCUPANCY_MS_PER_STEP = 500;  // display cadence at speed 1; 5-min samples become 10 min/sec.
const OCCUPANCY_SPEEDS = [1, 3, 6, 12, 24];
// Streaming reveal: the prediction traces are progressively shown up to the cursor; GT band/door/marks
// stay full. Registered per Plotly div so M5's per-sensor panel plugs into the SAME clock.
const OCCUPANCY_REVEAL_NAMES = ["p_occupy", "stay", "enter", "leave"];
// ground-truth overlays hidden when the GT toggle is off: the door-event verticals + the event GT marks.
const OCC_GT_TRACE_NAMES = new Set(["door\u00b7enter", "door\u00b7leave", "door", "GT enter", "GT leave"]);
// prefers-reduced-motion (read LIVE each frame so a mid-session preference change is honored): drives the
// sensor leading-edge glow (static when reduced) + the conf-number tween.
const OCC_RM_MQ = (typeof window !== "undefined" && window.matchMedia)
  ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
function occReducedMotion() { return !!(OCC_RM_MQ && OCC_RM_MQ.matches); }

function registerOccupancyReveal(gd, names) {
  const traces = [];
  const data = gd && gd.data ? gd.data : [];
  data.forEach((tr, i) => {
    if (names.includes(tr.name) && Array.isArray(tr.x) && Array.isArray(tr.y)) {
      traces.push({ index: i, x: tr.x.slice(), y: tr.y.slice() });  // store the FULL arrays
    }
  });
  return { gd, traces };
}

function revealOccupancyUpTo(idx) {
  const pb = occupancyPlaybackState();
  const n = pb.timeline ? pb.timeline.n : 0;
  (pb.reveals || []).forEach((reg) => {
    if (!reg.gd || !reg.traces.length || !window.Plotly) return;
    const xs = [];
    const ys = [];
    const tis = [];
    reg.traces.forEach((t) => {
      const len = t.x.length;
      const s = n > 1 ? Math.ceil((idx / (n - 1)) * (len - 1)) : len - 1; // ceil: never behind the cursor
      const cut = Math.max(0, Math.min(len - 1, s)) + 1;
      xs.push(t.x.slice(0, cut));
      ys.push(t.y.slice(0, cut));
      tis.push(t.index);
    });
    window.Plotly.restyle(reg.gd, { x: xs, y: ys }, tis);
  });
}

function occupancyPlaybackState() {
  if (!state.occupancyPlayback) {
    state.occupancyPlayback = {
      playing: false, speed: 6, frac: 0, windowSteps: 288,
      rafId: null, lastTs: 0, timeline: null, cursors: [],
      revealActive: false, lastRevealIdx: -1, reveals: [],
      pulse: null, pulseIdx: -1, doorIdxs: [], doorEvent: {},
      lastStatusIdx: -1, lastStatusState: null,
      sensorGd: null, sensorGlowIdx: -1, sensorRowNames: [],
      confShown: null, confLast: null, lastAxisRangeKey: null,
    };
  }
  return state.occupancyPlayback;
}

function cancelOccupancyRaf() {
  const pb = occupancyPlaybackState();
  if (pb.rafId != null) {
    cancelAnimationFrame(pb.rafId);
    pb.rafId = null;
  }
}

function teardownOccupancyPlayback() {
  cancelOccupancyRaf();
  const pb = occupancyPlaybackState();
  pb.playing = false;
  pb.pulse = null;
  applyOccupancyFrame();  // clear the pulse + re-assert the cursor at the paused position
  syncOccupancyPlayButton();
}

// M2: the pre-run "ready" preview in #occupancy-region — a calm, data-less chart with one centered prompt,
// so occupancy leads with its timeline surface even before a run. Static (no animation) → reduced-motion-safe
// by construction. Replaced by the real timeline as soon as renderOccupancyChart runs (it drops .is-ready).
function renderOccupancyReadyState() {
  const region = $("occupancy-region");
  if (region) region.classList.add("is-ready");
  const gd = $("occupancy-chart");
  if (!gd || !window.Plotly) return;
  gd.hidden = false;
  const muted = getCssVar("--muted", "#9e9e9e");
  window.Plotly.react(gd, [], {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    margin: { l: 8, r: 8, t: 8, b: 8 },
    xaxis: { visible: false, fixedrange: true },
    yaxis: { visible: false, fixedrange: true },
    annotations: [{
      text: "Run Usecase 를 누르면 재실/부재 타임라인이 재생됩니다",
      showarrow: false, xref: "paper", yref: "paper", x: 0.5, y: 0.5,
      font: { color: muted, size: 13 },
    }],
  }, { displayModeBar: false, responsive: true });
}

function renderOccupancyChart(response) {
  if (!window.TSFMOccupancyUtils) return;
  const occ = response && response.raw ? response.raw.occupancy : null;
  const region = $("occupancy-region");
  if (!occ || !occ.steps_columns || !$("occupancy-chart")) return;
  if (region && region.hidden) return;  // don't plot into a hidden (0-width) region
  if (region) region.classList.remove("is-ready");  // M2: leave the ready preview for the real timeline
  cancelOccupancyRaf();  // re-render (decode/theme): drop the old rAF; re-armed in init below
  const colors = occupancyChartColors();
  const steps = occ.steps_columns;
  const pb = occupancyPlaybackState();
  const PB = window.TSFMOccupancyPlayback;
  let playback = null;
  if (PB) {
    pb.timeline = PB.playbackTimeline(steps);
    if (pb.frac > pb.timeline.n - 1) pb.frac = pb.timeline.n - 1;
    if (pb.frac < 0) pb.frac = 0;
    pb.doorIdxs = [];          // door/contact step indices (+ GT event code) for the playback pulse
    pb.doorEvent = {};
    const doorCol = steps.door_event_exists || [];
    const yevCol = steps.y_event || [];
    for (let di = 0; di < doorCol.length; di += 1) {
      if (Number(doorCol[di]) > 0.5) {
        pb.doorIdxs.push(di);
        pb.doorEvent[di] = Number(yevCol[di]) || 0;
      }
    }
    playback = {
      // not actively revealing (fresh render): park the cursor at the end so the FULL curve shows
      x: pb.revealActive ? PB.frameAt(pb.timeline, pb.frac).x : pb.timeline.t1,
      cursorColor: getCssVar("--accent", "#2866cc"),
    };
  }
  const sensorArg = occupancySensorArg();   // the SELECTED device rows render INSIDE the unified figure
  pb.sensorRowNames = sensorArg ? sensorArg.devices.slice() : [];
  const chartEl = $("occupancy-chart");
  const nRows = pb.sensorRowNames.length;
  if (chartEl) {
    // Plotly.react can leave ghost y-axes when the row COUNT changes (toggle sensors / device on-off); purge
    // so the next react starts clean. Same-count re-renders (decode/theme) skip the purge -> react preserves.
    if (chartEl.dataset.occRows != null && Number(chartEl.dataset.occRows) !== nRows && window.Plotly) {
      window.Plotly.purge(chartEl);                 // purge drops Plotly event handlers -> clear the wiring
      delete chartEl.dataset.clickWired;            // flags so click-inspect + region-select REATTACH below
      delete chartEl.dataset.regionWired;
    }
    chartEl.dataset.occRows = String(nRows);
    const wouldBe = nRows ? `${window.TSFMOccupancyUtils.occChartMinHeight(nRows)}px` : "";  // occ+event fixed; rows grow
    if (chartEl.closest(".occupancy-region--expanded")) {
      chartEl.dataset.savedMinHeight = wouldBe;   // expanded: CSS flex owns the height; just track for collapse
    } else {
      chartEl.style.minHeight = wouldBe;
    }
  }
  plot(
    "occupancy-chart",
    window.TSFMOccupancyUtils.buildUnifiedTraces(steps, sensorArg, colors),
    "",  // no in-chart title -> no overlap with the legend.
    window.TSFMOccupancyUtils.buildUnifiedLayout(steps, sensorArg, colors, playback),
  );
  initOccupancyPlayback();
  applyOccupancyGtVisibility();   // re-assert the GT on/off toggle after any rebuild
  buildOccupancyStatusCard();
  setupOccupancyRegionSelect();
  setupOccupancyClickInspect();
  const occTlChart = $("occupancy-chart");
  if (occTlChart) occTlChart.hidden = !occupancyState().timelineOpen;   // bottom timeline collapsed by default
  syncTimelineToggle();
  resizeOccupancyCharts();   // first render can paint before the side-by-side layout settles -> resize
  const inspectCard = $("occupancy-inspect");
  if (inspectCard && !inspectCard.hidden && inspectCard.dataset.stepIdx) {
    renderOccupancyInspect(Number(inspectCard.dataset.stepIdx));  // refresh open card on decode/combo change
  }
}

// P15-M1: render the partial frame accumulated so far. We synthesize a minimal UsecaseResponse-shaped
// object from the growing steps_columns (+ summary scalars once they arrive) and hand it to the normal
// renderOccupancyChart, so the GROWING chart reuses the full unified-figure path. The fresh render parks
// the cursor at the data END (revealActive false), so each re-render naturally shows the live edge with
// NO auto-animation. We do NOT start playback. No-op when streaming was cleared (done/error).
function renderOccupancyStreaming() {
  const stream = state.occStream;
  if (!stream) return;
  const summary = stream.summary || {};
  const partial = {
    usecase_id: "occupancy_classification",
    text_description: "",
    raw: {
      occupancy: {
        decode_mode: summary.decode_mode || stream.meta.decode_mode,
        steps_columns: stream.acc,
        label: summary.label,
        confidence: summary.confidence,
        metrics: summary.metrics,
        events: summary.events,
      },
    },
  };
  // Defensive: make sure the region is visible before we render (renderOccupancyChart early-returns on a
  // hidden region). The visibility fix in renderUsecaseResult normally unhid it on `ready`, but guard the
  // render-order here too so a partial frame always paints.
  const reg = $("occupancy-region");
  if (reg && reg.hidden) reg.hidden = false;
  renderOccupancyChart(partial);
}

function setupOccupancyRegionSelect() {
  // Team request: drag-select a region -> a readout of GT occupancy vs p_occupy for that window (GT stays
  // SHADING on the chart). Only responds to a USER zoom to a sub-window when paused, not playback relayouts.
  const gd = $("occupancy-chart");
  if (!gd || !gd.on || gd.dataset.regionWired) return;
  gd.dataset.regionWired = "1";
  gd.on("plotly_relayout", (ev) => {
    const out = $("occupancy-region-stats");
    if (!out || !window.TSFMOccupancyUtils) return;
    const pb = occupancyPlaybackState();
    if (pb.playing) return;  // ignore programmatic relayouts while streaming
    const occ = state.lastUsecaseResponse && state.lastUsecaseResponse.raw
      ? state.lastUsecaseResponse.raw.occupancy : null;
    if (!occ || !occ.steps_columns) return;
    const toMs = (v) => (typeof v === "number" ? v : Date.parse(v));
    let x0 = ev["xaxis.range[0]"];
    let x1 = ev["xaxis.range[1]"];
    if (x0 == null && Array.isArray(ev["xaxis.range"])) {
      x0 = ev["xaxis.range"][0];
      x1 = ev["xaxis.range"][1];
    }
    const t0 = pb.timeline ? pb.timeline.t0 : null;
    const t1 = pb.timeline ? pb.timeline.t1 : null;
    if (ev["xaxis.autorange"] || x0 == null || x1 == null || t0 == null) {
      out.textContent = "";
      return;
    }
    const eps = (t1 - t0) * 0.005;
    if (!(toMs(x0) > t0 + eps || toMs(x1) < t1 - eps)) {  // full window (not a user zoom)
      out.textContent = "";
      return;
    }
    const s = window.TSFMOccupancyUtils.regionStats(occ.steps_columns, toMs(x0), toMs(x1));
    if (!s) {
      out.textContent = "";
      return;
    }
    const pct = (f) => (f == null ? "--" : `${Math.round(f * 100)}%`);
    out.textContent = `선택 구간 · ${s.count} step · GT 재실 ${pct(s.gtOccupiedFrac)}`
      + ` · 평균 p_occupy ${s.meanPOccupy.toFixed(2)} · 정확도 ${pct(s.accuracy)}`;
  });
}

function initOccupancyPlayback() {
  const gd = $("occupancy-chart");
  const pb = occupancyPlaybackState();
  if (!window.TSFMOccupancyPlayback || !gd || !gd.layout || !Array.isArray(gd.layout.shapes)) return;
  pb.cursors = [{ gd, idx: gd.layout.shapes.length - 1 }];  // ONE gd: occupancy + event + device rows share it
  pb.pulseIdx = gd.layout.shapes.length - 2;                // pulse = len-2; the leading glow (when device
  pb.sensorGd = gd;                                         // rows exist) = len-3, both fold into the cursor
  pb.sensorGlowIdx = (pb.sensorRowNames && pb.sensorRowNames.length) ? gd.layout.shapes.length - 3 : -1;
  // ONE reveal registration over the unified figure: the occupancy prediction curves AND every selected row
  pb.reveals = [registerOccupancyReveal(gd, OCCUPANCY_REVEAL_NAMES.concat(pb.sensorRowNames || []))];
  pb.lastRevealIdx = -1;
  pb.lastTickRange = null;   // a rebuild restored full-range ticks -> force the next frame to re-assert them
  pb.lastAxisRangeKey = null;
  applyOccupancyFrame();
  syncOccupancyPlayButton();
  if (pb.playing) {
    pb.lastTs = window.performance ? performance.now() : 0;
    pb.rafId = requestAnimationFrame(occupancyPlaybackTick);
  }
}

function doorPulseColor(code) {
  const c = occupancyChartColors();
  if (code === 2) return c.enter;
  if (code === 1) return c.leave;
  return c.other;
}

// One reserved pulse shape on the main chart; opacity decays over ~400ms. Folded into the cursor relayout.
function occupancyPulsePatch(pb, now) {
  if (pb.pulseIdx < 0) return null;
  const k = `shapes[${pb.pulseIdx}]`;
  if (!pb.pulse) return { [`${k}.opacity`]: 0 };
  const age = now - pb.pulse.t0;
  if (age >= 400) {
    pb.pulse = null;
    return { [`${k}.opacity`]: 0 };
  }
  return {
    [`${k}.opacity`]: 0.55 * (1 - age / 400),
    [`${k}.x0`]: pb.pulse.x,
    [`${k}.x1`]: pb.pulse.x,
    [`${k}.line.color`]: pb.pulse.color,
  };
}

// === M4: live occupancy status follow card (client REPLAY animation — NOT GPU-live) ===============
// The status pill is the SINGLE source of truth that separates GPU-live (server NDJSON, state.occStream)
// from the client follow animation (occupancyPlaybackState().playing). The follow card NEVER reads
// state.occStream for its animation — only the pill text does (INV-7).
function occupancyPillState() {
  if (state.occStream) return { cls: "is-live", text: "● Process · GPU 추론" };
  if (occupancyPlaybackState().playing) return { cls: "is-follow", text: "● Process" };
  return { cls: "is-idle", text: "◌ 대기" };
}

function updateFollowPill() {
  const pill = $("occupancy-follow-pill");
  if (!pill) return;
  const st = occupancyPillState();
  if (pill.dataset.cls !== st.cls) {        // only touch the DOM on an actual state change
    pill.className = `occupancy-follow-pill ${st.cls}`;
    pill.textContent = st.text;
    pill.dataset.cls = st.cls;
  }
}

// Map a numeric series to an SVG path string over the 100x30 viewBox (y inverted; flat if no spread).
function occSparkPath(values, vmin, vmax, w = 100, h = 30) {
  const n = values.length;
  if (!n) return "";
  const span = (vmax - vmin) || 1;
  const dx = n > 1 ? w / (n - 1) : 0;
  let d = "";
  for (let i = 0; i < n; i += 1) {
    const v = values[i];
    const y = h - ((Number.isFinite(v) ? v : vmin) - vmin) / span * h;
    d += `${i === 0 ? "M" : "L"}${(i * dx).toFixed(2)} ${y.toFixed(2)} `;
  }
  return d.trim();
}

// Build/show the follow card for a fresh occupancy response. Picks ONE representative raw sensor column
// (first non-timestamp column of the committed /sensors payload) for the sensor mini-window.
function renderFollowCard(response) {
  const card = $("occupancy-follow-card");
  if (!card) return;
  const occ = response && response.raw ? response.raw.occupancy : null;
  if (!occ || !occ.steps_columns) { card.hidden = true; return; }
  card.hidden = false;
  const pb = occupancyPlaybackState();
  if (pb.followGt === undefined) pb.followGt = true;   // 정답 표시 default ON (follow-local GT shading)
  const gtBox = $("occupancy-follow-gt");
  if (gtBox) {
    if (!gtBox.dataset.wired) {
      gtBox.dataset.wired = "1";
      gtBox.addEventListener("change", () => {
        occupancyPlaybackState().followGt = gtBox.checked;
        const pbn = occupancyPlaybackState();
        updateFollowCardFrame(pbn.lastFollowIdx >= 0 ? pbn.lastFollowIdx : 0);
      });
    }
    gtBox.checked = pb.followGt;
  }
  buildFollowSensorRows();
  pb.lastFollowIdx = -1;
  updateFollowPill();
  updateFollowCardFrame(pb.lastRevealIdx >= 0 ? pb.lastRevealIdx : 0);
}

// One sparkline row per SELECTED sensor device (the SAME set the bottom chart shows -> consistency), into
// the scrollable container; refs cached on pb.followSensorRows for O(1)/step updates. Lazily fetches /sensors.
function buildFollowSensorRows() {
  const host = $("occ-follow-sensor-rows");
  const pb = occupancyPlaybackState();
  pb.followSensorRows = [];
  if (!host) return;
  host.innerHTML = "";
  const cache = occupancyState().sensorCache;
  const cnt = $("occ-follow-sensor-count");
  if (!cache || !cache.columns) {
    ensureOccupancySensorCache();
    host.innerHTML = '<div class="occ-follow-sensor-empty">센서 불러오는 중…</div>';
    if (cnt) cnt.textContent = "…";
    return;
  }
  const arg = occupancySensorArg();
  const rawDevices = (arg && arg.devices && arg.devices.length) ? arg.devices
    : Object.keys(cache.columns).filter((k) => k !== "timestamp_unix");
  const U = window.TSFMOccupancyUtils || {};
  const deviceCapability = (arg && arg.deviceCapability) || cache.device_capability || {};
  // team feedback: order contact > motion > power/energy(<=2) > temperature for the 입력 센서 값 window
  const devices = U.orderFollowDevices ? U.orderFollowDevices(rawDevices, deviceCapability) : rawDevices;
  if (cnt) cnt.textContent = `${devices.length}개`;
  const NS = "http://www.w3.org/2000/svg";
  devices.forEach((dev) => {
    const col = cache.columns[dev];
    if (!col) return;
    const range = U.sensorRowRange ? U.sensorRowRange(col, deviceCapability[dev]) : null;
    const vmin = range && Number.isFinite(range[0]) ? range[0] : 0;
    const vmax = range && Number.isFinite(range[1]) && range[1] !== vmin ? range[1] : vmin + 1;
    const row = document.createElement("div");
    row.className = "occ-follow-sensor-row";
    const name = document.createElement("span");
    name.className = "occ-follow-sensor-rowname";
    name.textContent = dev;
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("class", "occupancy-follow-spark occ-follow-sensor-spark");
    svg.setAttribute("viewBox", "0 0 100 16");
    svg.setAttribute("preserveAspectRatio", "none");
    const fill = document.createElementNS(NS, "path");
    fill.setAttribute("class", "occ-spark-fill occ-spark-sensor-fill");   // single tone via CSS
    const path = document.createElementNS(NS, "path");
    path.setAttribute("class", "occ-spark-path occ-spark-sensor");        // single tone via CSS
    const veil = document.createElementNS(NS, "rect");
    veil.setAttribute("class", "occ-future-veil");
    veil.setAttribute("x", "93"); veil.setAttribute("y", "0");
    veil.setAttribute("width", "7"); veil.setAttribute("height", "16");
    const nowLine = document.createElementNS(NS, "line");
    nowLine.setAttribute("class", "occ-now-line");
    nowLine.setAttribute("x1", "93"); nowLine.setAttribute("y1", "0");
    nowLine.setAttribute("x2", "93"); nowLine.setAttribute("y2", "16");
    svg.append(fill, path, veil, nowLine);
    row.append(name, svg);
    host.appendChild(row);
    pb.followSensorRows.push({ col, path, fill, vmin, vmax });
  });
}

function occGtSpansSvg(yState, m, w = 100, h = 30) {
  if (!m) return "";
  const dx = m > 1 ? w / (m - 1) : w;
  let out = "";
  let start = -1;
  for (let i = 0; i <= m; i += 1) {
    const occ = i < m && Number(yState[i]) === 1;
    if (occ && start < 0) start = i;
    else if (!occ && start >= 0) {
      const x0 = Math.max(0, (start - 0.5) * dx);
      const x1 = Math.min(w, (i - 1 + 0.5) * dx);
      out += `<rect class="occ-gt-occupied" x="${x0.toFixed(2)}" y="0" width="${Math.max(0, x1 - x0).toFixed(2)}" height="${h}" />`;
      start = -1;
    }
  }
  return out;
}

function updateFollowCardFrame(index) {
  const card = $("occupancy-follow-card");
  if (!card || card.hidden) return;
  const occ = state.lastUsecaseResponse && state.lastUsecaseResponse.raw
    ? state.lastUsecaseResponse.raw.occupancy : null;
  if (!occ || !occ.steps_columns) return;
  const sc = occ.steps_columns;
  const pb = occupancyPlaybackState();
  const n = (sc.p_occupy || []).length;
  if (!n) return;
  const idx = Math.max(0, Math.min(index, n - 1));
  const win = Math.max(2, pb.windowSteps || 288);
  const lo = Math.max(0, idx - win + 1);
  const m = idx - lo + 1;
  const slice = (arr) => (arr || []).slice(lo, idx + 1);
  const setPath = (id, path) => { const el = $(id); if (el) el.setAttribute("d", path); };
  // The playhead sits at NOW_X; predictions stop THERE (past+present only), while the GT shading and the
  // raw sensor signals continue into 93..100 at the SAME per-step density as a dimmed "future preview"
  // (replay knows the future), so the window is full-bleed on both edges instead of an empty right margin.
  const NOW_X = 93;
  const dxStep = m > 1 ? NOW_X / (m - 1) : 0;
  const fut = dxStep > 0 ? Math.min(n - 1 - idx, Math.floor((100 - NOW_X) / dxStep)) : 0;
  const mext = m + fut;
  const wext = dxStep > 0 ? dxStep * (mext - 1) : NOW_X;
  const sliceExt = (arr) => (arr || []).slice(lo, idx + fut + 1);
  const probLine = occSparkPath(slice(sc.p_occupy), 0, 1, NOW_X);
  const enterLine = occSparkPath(slice(sc.p_enter), 0, 1, NOW_X);
  const leaveLine = occSparkPath(slice(sc.p_leave), 0, 1, NOW_X);
  setPath("occ-follow-prob-path", probLine);
  setPath("occ-follow-enter-path", enterLine);
  setPath("occ-follow-leave-path", leaveLine);
  // prediction-point tip markers: pin a dot on the newest sample of each curve (the path's last point)
  const tipAt = (d) => { const mt = d && d.match(/(-?[\d.]+) (-?[\d.]+)$/); return mt ? [mt[1], mt[2]] : null; };
  const setNow = (id, tp) => {
    const el = $(id);
    if (!el) return;
    if (!tp) { el.setAttribute("visibility", "hidden"); return; }
    el.setAttribute("visibility", "visible");
    el.setAttribute("x1", tp[0]); el.setAttribute("x2", tp[0]);
    el.setAttribute("y1", tp[1]); el.setAttribute("y2", tp[1]);
  };
  const probTip = tipAt(probLine);
  setNow("occ-follow-prob-now", probTip);
  setNow("occ-follow-prob-now-halo", probTip);
  setNow("occ-follow-enter-now", tipAt(enterLine));
  setNow("occ-follow-leave-now", tipAt(leaveLine));
  const gtRects = pb.followGt !== false ? occGtSpansSvg(sliceExt(sc.y_state), mext, wext) : "";
  const gP = $("occ-follow-prob-gt"); if (gP) gP.innerHTML = gtRects;
  const gE = $("occ-follow-event-gt"); if (gE) gE.replaceChildren();
  const probVal = $("occ-follow-prob-val");
  if (probVal) {
    const p = (sc.p_occupy || [])[idx];
    probVal.textContent = Number.isFinite(p) ? `${Math.round(p * 100)}%` : "--";
    probVal.classList.toggle("is-occupied", Number.isFinite(p) && p >= 0.5);
  }
  (pb.followSensorRows || []).forEach((r) => {
    const col = r.col;
    if (!col || !col.length) { r.path.setAttribute("d", ""); if (r.fill) r.fill.setAttribute("d", ""); return; }
    const map = (i) => Math.max(0, Math.min(col.length - 1, Math.round(i / (n - 1 || 1) * (col.length - 1))));
    const s = col.slice(map(lo), map(Math.min(n - 1, idx + fut)) + 1).map(Number);
    const vmin = Number.isFinite(r.vmin) ? r.vmin : 0;
    const vmax = Number.isFinite(r.vmax) && r.vmax !== vmin ? r.vmax : vmin + 1;
    const wEnd = wext.toFixed(2);   // sensors share the future preview; the veil dims the 93..100 part
    const ld = occSparkPath(s, vmin, vmax, wext, 16);
    r.path.setAttribute("d", ld);
    if (r.fill) r.fill.setAttribute("d", ld ? `${ld} L${wEnd} 16 L0 16 Z` : "");
  });
}

function applyOccupancyFrame() {
  const PB = window.TSFMOccupancyPlayback;
  const pb = occupancyPlaybackState();
  if (!PB || !pb.timeline || !pb.cursors || !pb.cursors.length) return;
  const fr = PB.frameAt(pb.timeline, pb.frac);
  updateFollowPill();                                  // M4: keep the GPU-live/follow pill in sync
  if (fr.index !== pb.lastFollowIdx) {                 // per-step (not per-rAF) follow-card update
    pb.lastFollowIdx = fr.index;
    updateFollowCardFrame(fr.index);
  }
  const now = window.performance ? performance.now() : 0;
  // door/contact pulse: flash on the integer-step crossing while playing, then fade ~400ms
  if (pb.playing && pb.lastRevealIdx >= 0 && fr.index !== pb.lastRevealIdx && PB.doorCrossing) {
    const d = PB.doorCrossing(pb.doorIdxs, pb.lastRevealIdx, fr.index);
    if (d >= 0) {
      pb.pulse = { x: pb.timeline.xs[d], color: doorPulseColor(pb.doorEvent[d]), t0: now };
      flashOccupancyToast(pb.doorEvent[d]);   // P5-M5: mirror the chart pulse as a status-card toast
    }
  }
  const pulsePatch = occupancyPulsePatch(pb, now);
  // window stays LOCKED to [t0,t1] (epoch ms). Re-asserting every frame stops autorange from drifting
  // (e.g. back to 1970) while the removed follow-window UI can no longer narrow the timeline.
  const t0 = pb.timeline.t0;
  const t1 = pb.timeline.t1;
  const win = PB.windowRange(pb.timeline, fr.x, false, pb.windowSteps);
  const range = win ? [Math.max(t0, win[0]), Math.min(t1, win[1])] : [t0, t1];
  // Re-assert daily DATE ticks for the CURRENT range. The locked FULL-range array ticks (P6-M1 bulletproof
  // axis) otherwise snap a follow sub-window back to full on the same relayout -> they must AGREE with `range`.
  // Only recompute/re-apply when the range actually CHANGED (range key) so a constant range (paused, or
  // follow-off playback) never re-draws ticks every frame; a follow window that slides updates each frame.
  const U = window.TSFMOccupancyUtils;
  // Date axis (+ daily ticks, + type:"date" pin) ONLY when steps carry REAL epoch timestamps. With the
  // index surrogate (timestamp_unix 0..N-1) the axis is a plain linear index: forcing type:"date"/ticks
  // over a 0..N-1 (1970) range thrashed the figure every frame (the flicker). Live mode emits real time,
  // so this stays a date axis there; the guard only changes the no-timestamp fallback.
  const occ = state.lastUsecaseResponse && state.lastUsecaseResponse.raw
    ? state.lastUsecaseResponse.raw.occupancy : null;
  const realTime = !!(U && U.hasRealTimestamps && occ && U.hasRealTimestamps(occ.steps_columns));
  const rangeKey = `${range[0]},${range[1]}`;
  const axisRangeChanged = rangeKey !== pb.lastAxisRangeKey;
  const dayTicks = (axisRangeChanged && realTime && U.dailyDateTicks && rangeKey !== pb.lastTickRange)
    ? U.dailyDateTicks(range) : null;
  pb.cursors.forEach((c, i) => {  // sync the "now" cursor + locked range on EVERY panel (main + sensor)
    if (!c || !c.gd || c.idx < 0 || !window.Plotly) return;
    const patch = {};
    patch[`shapes[${c.idx}].x0`] = fr.x;
    patch[`shapes[${c.idx}].x1`] = fr.x;
    if (axisRangeChanged) {
      patch["xaxis.range"] = range;
      patch["xaxis.autorange"] = false;  // pin: a range relayout must never re-enable autorange
      if (realTime) {
        patch["xaxis.type"] = "date";   // pin: a bare range relayout must never let autotype flip to linear
        if (dayTicks) {                 // ticks AGREE with the window -> the follow sub-range survives the relayout
          patch["xaxis.tickmode"] = "array";
          patch["xaxis.tickvals"] = dayTicks.tickvals;
          patch["xaxis.ticktext"] = dayTicks.ticktext;
        }
      }
    }
    if (i === 0 && pulsePatch) Object.assign(patch, pulsePatch);  // the pulse lives on the main chart only
    if (c.gd === pb.sensorGd && pb.sensorGlowIdx >= 0 && PB.glowOpacity) {
      const gi = pb.sensorGlowIdx;   // breathe the sensor "active now" leading-edge glow (O(1)/frame fold-in)
      patch[`shapes[${gi}].x0`] = fr.x;
      patch[`shapes[${gi}].x1`] = fr.x;
      patch[`shapes[${gi}].opacity`] = PB.glowOpacity(now, pb.playing, occReducedMotion());
      patch[`shapes[${gi}].line.color`] = getCssVar("--accent", "#2866cc");
    }
    window.Plotly.relayout(c.gd, patch);
  });
  if (axisRangeChanged) {
    pb.lastAxisRangeKey = rangeKey;
    pb.lastTickRange = rangeKey;
  }
  if (pb.revealActive && fr.index !== pb.lastRevealIdx) {
    pb.lastRevealIdx = fr.index;   // restyle only when the integer step changes (throttle)
    revealOccupancyUpTo(fr.index);
  }
  updateOccupancyReadout(fr.index);
  updateOccupancyStatusCard(fr.index);
}

function occupancyPlaybackTick(now) {
  const PB = window.TSFMOccupancyPlayback;
  const pb = occupancyPlaybackState();
  if (!pb.playing || !pb.timeline || !PB) return;
  const dt = Math.min(250, now - pb.lastTs);  // clamp so a backgrounded tab doesn't teleport the cursor
  pb.lastTs = now;
  pb.frac = PB.advanceFrac(pb.frac, dt, pb.speed, OCCUPANCY_MS_PER_STEP);
  if (pb.frac >= pb.timeline.n - 1) {
    pb.frac = pb.timeline.n - 1;
    pb.playing = false;
    applyOccupancyFrame();
    syncOccupancyPlayButton();
    return;
  }
  applyOccupancyFrame();
  pb.rafId = requestAnimationFrame(occupancyPlaybackTick);
}

function syncOccupancyPlayButton() {
  const btn = $("occupancy-play-btn");
  if (!btn) return;
  const pb = occupancyPlaybackState();
  btn.textContent = pb.playing ? "⏸ 일시정지" : "▶ 재생";
  btn.setAttribute("aria-pressed", pb.playing ? "true" : "false");
  btn.classList.toggle("is-playing", pb.playing);
}

function updateOccupancyReadout(index) {
  const scrub = $("occupancy-scrub");
  const readout = $("occupancy-playback-time");
  const pb = occupancyPlaybackState();
  if (scrub && document.activeElement !== scrub) scrub.value = String(Math.round(pb.frac));
  if (scrub && pb.timeline) {  // gradient progress fill for the premium scrubber track
    scrub.style.setProperty("--scrub-pct", String((pb.frac / Math.max(1, pb.timeline.n - 1)) * 100));
  }
  const occ = state.lastUsecaseResponse && state.lastUsecaseResponse.raw
    ? state.lastUsecaseResponse.raw.occupancy : null;
  if (!readout || !occ || !occ.steps_columns) return;
  const sc = occ.steps_columns;
  const n = (sc.p_occupy || []).length;
  const ts = sc.timestamp && sc.timestamp[index] != null ? sc.timestamp[index] : `step ${index}`;
  const p = sc.p_occupy && sc.p_occupy[index] != null ? sc.p_occupy[index] : null;
  const label = p != null && p >= 0.5 ? "재실" : "부재";
  const pText = p == null ? "--" : p.toFixed(2);
  readout.textContent = `${ts} · ${index + 1}/${n} · ${label} (p=${pText})`;
}

// --- F6: Home-AI real-time status card. Built once; updated from the SAME playback clock as the cursor.
const OCC_STATUS_CAP_NAME = { 0: "\uc6c0\uc9c1\uc784 \uac10\uc9c0", 1: "\ubb38 \uc5f4\ub9bc", 6: "\uc2a4\uc704\uce58 ON" };

let occupancyToastTimer = null;

// P5-M5 (F4): a slide-in toast in the status card when playback crosses a door event -- the moment is
// felt, not just read. Triggered on the SAME doorCrossing detection that drives the chart's door pulse.
function flashOccupancyToast(eventCode) {
  const card = $("occupancy-status-card");
  if (!card || card.hidden || card.dataset.built !== "1") return;
  const toast = card.querySelector(".occ-status__toast");
  if (!toast) return;
  toast.textContent = eventCode === 2 ? "\ubc29\uae08 \ub204\uad70\uac00 \ub4e4\uc5b4\uc654\uc5b4\uc694"
    : eventCode === 1 ? "\ubc29\uae08 \ub204\uad70\uac00 \ub098\uac14\uc5b4\uc694" : "\uc6c0\uc9c1\uc784 \uac10\uc9c0";
  toast.classList.remove("occ-tick--2", "occ-tick--1");
  if (eventCode === 2) toast.classList.add("occ-tick--2");
  else if (eventCode === 1) toast.classList.add("occ-tick--1");
  toast.hidden = false;
  toast.classList.remove("is-show");
  void toast.offsetWidth;          // restart the slide-in animation on a repeat crossing
  toast.classList.add("is-show");
  if (occupancyToastTimer) clearTimeout(occupancyToastTimer);
  occupancyToastTimer = setTimeout(() => { toast.classList.remove("is-show"); }, 2600);
}

function buildOccupancyStatusCard() {
  const card = $("occupancy-status-card");
  if (!card) return;
  if (card.dataset.built !== "1") {
    card.innerHTML =
      '<div class="occ-status__head">'
      + '<span class="occ-status__live"><i class="occ-status__livedot"></i>Process \u00b7 \uc9c0\uae08</span>'
      + '<span class="occ-status__clock">--</span></div>'
      + '<span class="occ-status__sheen" aria-hidden="true"></span>'
      + '<div class="occ-status__hero">'
      + '<div class="occ-status__ring"><div class="occ-status__ring-fill"></div>'
      + '<div class="occ-status__ring-hole"><span class="occ-status__ringpct">--</span></div></div>'
      + '<div class="occ-status__herotext"><div class="occ-status__state"><span class="occ-status__dot"></span>'
      + '<span class="occ-status__word">--</span><span class="occ-status__dwell"></span></div>'
      + '<span class="occ-status__confnote">--</span></div>'
      + '</div>'
      + '<div class="occ-status__meta"><span class="occ-status__tod">--</span>'
      + '<span class="occ-status__summary">--</span></div>'
      + '<div class="occ-status__event" aria-live="polite">--</div>'
      + '<div class="occ-status__chips"></div>'
      + '<div class="occ-status__strip"></div>'
      + '<div class="occ-status__foot"><span class="occ-status__badge">\uc77c\uc2dc\uc815\uc9c0</span></div>'
      + '<div class="occ-status__toast" aria-live="assertive" hidden></div>';
    card.dataset.built = "1";
  }
  card.hidden = false;
  const pb = occupancyPlaybackState();
  pb.lastStatusIdx = -1;
  pb.lastStatusState = null;
  pb.confShown = null;
  pb.confLast = null;
  updateOccupancyStatusCard(Math.round(pb.frac || 0));
}

const OCC_SPARK_WINDOW = 96;     // trailing p_occupy steps shown in the status-card sparkline
const OCC_SUMMARY_HOURS = 6;     // trailing window for the "\uc9c0\ub09c N\uc2dc\uac04 \uc694\uc57d" line

function updateOccupancyStatusCard(idx) {
  const card = $("occupancy-status-card");
  if (!card || card.hidden || card.dataset.built !== "1" || !window.TSFMOccupancyUtils) return;
  const occ = state.lastUsecaseResponse && state.lastUsecaseResponse.raw
    ? state.lastUsecaseResponse.raw.occupancy : null;
  if (!occ || !occ.steps_columns) return;
  const sc = occ.steps_columns;
  const U = window.TSFMOccupancyUtils;
  const pb = occupancyPlaybackState();
  const p = sc.p_occupy && sc.p_occupy[idx] != null ? Number(sc.p_occupy[idx]) : null;
  const occupied = p != null && p >= 0.5;
  const conf = p == null ? null : (occupied ? p : 1 - p);
  // --- cheap (every frame): confidence RING, state word, live dot, clock, event line ---
  card.classList.toggle("occ-home", p != null && occupied);   // drives ring color + left rail + spark hue
  card.classList.toggle("occ-vacant", p != null && !occupied);
  const targetPct = conf == null ? null : Math.round(conf * 100);
  const ring = card.querySelector(".occ-status__ring");
  if (ring) ring.style.setProperty("--p", String(targetPct == null ? 0 : targetPct)); // CSS @property eases --p
  const ringpct = card.querySelector(".occ-status__ringpct");
  if (ringpct) {
    if (targetPct == null) { ringpct.textContent = "--"; pb.confShown = null; pb.confLast = null; }
    else {
      if (pb.confShown == null || occReducedMotion()) pb.confShown = targetPct;
      else pb.confShown += (targetPct - pb.confShown) * 0.18;  // ease toward target (rides the tick; O(1))
      const shown = Math.round(pb.confShown);
      if (shown !== pb.confLast) { ringpct.textContent = `${shown}%`; pb.confLast = shown; }
    }
  }
  const region = $("occupancy-region");
  if (region) {
    region.classList.toggle("occ-home", p != null && occupied);   // share the state hue across the region
    region.classList.toggle("occ-vacant", p != null && !occupied);
  }
  const stateEl = card.querySelector(".occ-status__state");
  if (stateEl) {
    stateEl.classList.toggle("is-occupied", occupied);
    stateEl.classList.toggle("is-vacant", !occupied);
    const w = stateEl.querySelector(".occ-status__word");
    if (w) w.textContent = p == null ? "--" : (occupied ? "\uc7ac\uc2e4" : "\ubd80\uc7ac");
  }
  const note = card.querySelector(".occ-status__confnote");
  if (note) note.textContent = conf == null ? "--" : `\ud655\uc2e0\ub3c4 ${U.confidenceLabel(conf)}`;
  // latest door event at-or-before the cursor -> plain-Korean narration
  let lastDoor = -1;
  for (let k = pb.doorIdxs.length - 1; k >= 0; k -= 1) {
    if (pb.doorIdxs[k] <= idx) { lastDoor = pb.doorIdxs[k]; break; }
  }
  let eventCode = 0;
  let minutesSince = null;
  if (lastDoor >= 0) {
    eventCode = pb.doorEvent[lastDoor] || 0;
    const tu = sc.timestamp_unix;
    if (tu && tu[idx] != null && tu[lastDoor] != null) {
      minutesSince = (Number(tu[idx]) - Number(tu[lastDoor])) / 60;
    }
  }
  const evEl = card.querySelector(".occ-status__event");
  if (evEl) evEl.textContent = U.occupancyStatusText(occupied, eventCode, minutesSince);
  const clockEl = card.querySelector(".occ-status__clock");
  if (clockEl) {
    const ts = sc.timestamp && sc.timestamp[idx] != null ? String(sc.timestamp[idx]) : "";
    clockEl.textContent = ts.length >= 16 ? ts.slice(11, 16) : ts;
  }
  const badge = card.querySelector(".occ-status__badge");
  if (badge) {
    badge.textContent = pb.playing ? "\uc7ac\uc0dd \uc911" : "\uc77c\uc2dc\uc815\uc9c0";
    badge.classList.toggle("is-playing", !!pb.playing);
  }
  card.classList.toggle("is-live", !!pb.playing);   // breathing LIVE dot only while playing
  // state-flip pulse (\uc7ac\uc2e4 <-> \ubd80\uc7ac)
  if (pb.lastStatusState !== null && pb.lastStatusState !== occupied) {
    card.classList.remove("is-flip");
    void card.offsetWidth;
    card.classList.add("is-flip");
  }
  pb.lastStatusState = occupied;
  // --- heavy (integer-step throttle): dwell, time-of-day, summary, sparkline, chips, strip ---
  if (idx === pb.lastStatusIdx) return;
  pb.lastStatusIdx = idx;
  const stepMin = pb.timeline && pb.timeline.stepDt ? pb.timeline.stepDt / 60000 : 5;
  const dwellEl = card.querySelector(".occ-status__dwell");
  if (dwellEl) {
    const run = U.dwellRun(sc.p_occupy || [], idx);
    dwellEl.textContent = run.steps ? U.formatDwell(run.occupied, run.steps * stepMin) : "";
  }
  const todEl = card.querySelector(".occ-status__tod");
  if (todEl) {
    const hour = U.hourOf(sc.timestamp && sc.timestamp[idx] != null ? sc.timestamp[idx] : null);
    todEl.textContent = hour == null ? "--" : `${U.timeOfDayKo(hour)} \u00b7 ${hour}\uc2dc`;
  }
  const sumEl = card.querySelector(".occ-status__summary");
  if (sumEl) {
    const win = Math.max(1, Math.round((OCC_SUMMARY_HOURS * 60) / stepMin));
    sumEl.textContent = U.summaryTextKo(U.recentSummary(sc, idx, win), OCC_SUMMARY_HOURS);
  }
  const chipsEl = card.querySelector(".occ-status__chips");
  if (chipsEl) {
    const cache = occupancyState().sensorCache;
    let sIdx = idx;   // map the prediction step -> the nearest sensor-grid row by TIME (grids may not be 1:1)
    if (cache && cache.columns && cache.columns.timestamp_unix && U.nearestIndex) {
      const tMs = (sc.timestamp_unix && U.isIndexSurrogate(sc.timestamp_unix))
        ? idx   // surrogate: the step IS its own index; match the sensor grid 1:1 (no *1000)
        : (sc.timestamp_unix ? Number(sc.timestamp_unix[idx]) : idx) * 1000;
      sIdx = U.nearestIndex(cache.columns.timestamp_unix, tMs);
    }
    const firing = [];
    if (cache && cache.columns) {
      const seen = {};
      (cache.devices || []).forEach((dev) => {
        const cap = cache.device_capability ? cache.device_capability[dev] : null;
        if (cap !== 0 && cap !== 1 && cap !== 6) return;   // state caps only (motion/contact/switch)
        const col = cache.columns[dev];
        const v = col && col[sIdx] != null ? Number(col[sIdx]) : 0;
        if (v > 0 && !seen[cap]) { seen[cap] = 1; firing.push(cap); }
      });
    }
    chipsEl.innerHTML = firing.length
      ? firing.map((c) => `<span class="occ-status__chip">${OCC_STATUS_CAP_NAME[c] || ("\uc13c\uc11c " + c)}</span>`).join("")
      : '<span class="occ-status__chip is-quiet">\uc870\uc6a9\ud568</span>';
  }
  const stripEl = card.querySelector(".occ-status__strip");
  if (stripEl) {
    const recent = [];
    for (let k = pb.doorIdxs.length - 1; k >= 0 && recent.length < 6; k -= 1) {
      const d = pb.doorIdxs[k];
      if (d > idx) continue;
      const code = pb.doorEvent[d] || 0;
      const ts = sc.timestamp && sc.timestamp[d] != null ? String(sc.timestamp[d]) : "";
      const hm = ts.length >= 16 ? ts.slice(11, 16) : "";
      const lab = code === 2 ? "\uadc0\uac00" : code === 1 ? "\uc678\ucd9c" : "None";
      const ce = sc.correct_event && sc.correct_event[d] != null ? Number(sc.correct_event[d]) : null;
      const ccls = ce == null ? "" : (ce >= 0.5 ? " is-ok" : " is-bad");
      const mark = ce == null ? "" : (ce >= 0.5 ? " \u2713" : " \u2717");
      recent.push(`<span class="occ-status__tick occ-tick--${code}${ccls}">${hm} ${lab}${mark}</span>`);
    }
    stripEl.innerHTML = recent.length
      ? recent.reverse().join("")
      : '<span class="occ-status__tick is-quiet">\ucd5c\uadfc \ud65c\ub3d9 \uc5c6\uc74c</span>';
  }
}

// The unified figure's "sensor" arg: the SELECTED device rows to render INSIDE #occupancy-chart (filtered by
// the per-device checkboxes), or null when the input-sensor view is off. There is no second figure anymore.
function occupancySensorArg() {
  const occState = occupancyState();
  if (!occState.showSensors || !occState.sensorCache) return null;
  const cache = occState.sensorCache;
  const allRows = cache.devices && cache.devices.length ? cache.devices : cache.capabilities || [];
  const deviceState = occState.deviceState || {};
  const selected = allRows.filter((label) => deviceState[label] !== false);
  const rows = selected.length ? selected : allRows;
  return { columns: cache.columns, devices: rows, deviceCapability: cache.device_capability || {} };
}

function rerenderUnifiedOccupancy() {  // re-react the SAME #occupancy-chart with the current device-row set
  if (state.lastUsecaseResponse) renderOccupancyChart(state.lastUsecaseResponse);
}

// ONE figure now (occupancy + event + device rows). A toggle can change page height -> a scrollbar; resize
// the single figure after the layout settles (rAF) then re-pin the cursor/range so the axis never drifts.
function syncTimelineToggle() {
  const btn = $("occupancy-timeline-toggle");
  if (!btn) return;
  const open = !!occupancyState().timelineOpen;
  btn.setAttribute("aria-expanded", open ? "true" : "false");
  btn.classList.toggle("is-open", open);
  const lbl = btn.querySelector("span:last-child");
  if (lbl) lbl.textContent = open ? "타임라인 접기" : "전체 타임라인 보기";
}

function resizeOccupancyCharts() {
  if (typeof requestAnimationFrame !== "function") return;
  requestAnimationFrame(() => {
    if (!window.Plotly) return;
    const chart = $("occupancy-chart");
    if (chart) window.Plotly.Plots.resize(chart);
    occupancyPlaybackState().lastAxisRangeKey = null;
    applyOccupancyFrame();   // re-assert the locked range + cursor + glow at the new pixel width
  });
}

function renderOccupancySensors() {
  // device rows are MERGED into #occupancy-chart (the separate #occupancy-sensor-panel was removed in P10).
  const occState = occupancyState();
  const region = $("occupancy-region");
  if (region && region.hidden) return;
  if (occState.showSensors && !occState.sensorCache) { ensureOccupancySensorCache(); return; }
  rerenderUnifiedOccupancy();
}

function formatKwh(value, maximumFractionDigits = 1) {
  return `${formatTooltipNumber(value, maximumFractionDigits)} kWh`;
}

function compactParts(parts) {
  return parts.filter((part) => part != null && String(part).trim()).join(" · ");
}

function timestampRangeText(start, end) {
  if (start && end) return `${start}~${end}`;
  if (end) return `${end}까지`;
  if (start) return `${start}부터`;
  return "";
}

function powerPeriodLabel(summary) {
  const period = summary.period || {};
  const month = period.year && period.month ? `${period.year}년 ${period.month}월` : "";
  return compactParts([month, period.season_label, period.contract_label]);
}

function appendPowerMonthlyRow(root, {
  label,
  value,
  detail = "",
  status = "",
  statusReason = "",
  labelTooltip = "",
  extraNode = null,
}) {
  const row = document.createElement("div");
  row.className = "power-month-row";
  const head = document.createElement("div");
  head.className = "power-month-row-head";
  const rowLabel = document.createElement("span");
  rowLabel.className = "power-month-row-label";
  if (labelTooltip) {
    rowLabel.classList.add("glossary-term");
    rowLabel.tabIndex = 0;
    rowLabel.title = labelTooltip;
    rowLabel.dataset.tooltip = labelTooltip;
    rowLabel.setAttribute("aria-label", `${label}: ${labelTooltip}`);
  }
  rowLabel.textContent = label;
  if (status) {
    head.append(rowLabel, renderStatusBadge("power-month-row-status", status, statusReason));
  } else {
    head.appendChild(rowLabel);
  }
  const valueNode = document.createElement("div");
  valueNode.className = "power-month-row-value";
  valueNode.textContent = value;
  row.append(head, valueNode);
  if (detail) {
    const detailNode = document.createElement("div");
    detailNode.className = "power-month-row-detail";
    detailNode.textContent = detail;
    row.appendChild(detailNode);
  }
  if (extraNode) row.appendChild(extraNode);
  root.appendChild(row);
}

function powerTierTitle(tier) {
  const parts = [tier.tier, tierRangeText(tier)];
  const basic = tier.basic_krw == null ? "" : formatTooltipNumber(tier.basic_krw, 0);
  const rate = tier.rate_krw_per_kwh == null ? "" : formatTooltipNumber(tier.rate_krw_per_kwh, 1);
  if (basic) parts.push(`기본 ${basic}원`);
  if (rate) parts.push(`${rate}원/kWh`);
  return parts.filter(Boolean).join(" · ");
}

function powerTierVisualData(summary) {
  const tariff = summary.tariff || {};
  const tiers = Array.isArray(tariff.tier_schedule) ? tariff.tier_schedule : [];
  const projectedKwh = Number(summary.forecast && summary.forecast.projected_month_kwh);
  if (!tiers.length || !Number.isFinite(projectedKwh)) return null;

  const observedKwh = Number(summary.observed && summary.observed.kwh);
  const activeTier = tariff.active_tier || "";
  const superuserTier = tiers.find((tier) => tier.tier === "슈퍼유저");
  const includeSuperuser = Boolean(
    superuserTier
      && (
        activeTier === superuserTier.tier
        || projectedKwh >= superuserTier.from_kwh
        || (Number.isFinite(observedKwh) && observedKwh >= superuserTier.from_kwh)
      ),
  );
  const displayTiers = tiers.filter((tier) => includeSuperuser || tier.tier !== "슈퍼유저");
  if (!displayTiers.length) return null;

  const finiteSpans = [];
  let scaleMax = Math.max(projectedKwh, Number.isFinite(observedKwh) ? observedKwh : 0, 1);
  displayTiers.forEach((tier, index) => {
    const nextTier = displayTiers[index + 1];
    const fromKwh = Number(tier.from_kwh);
    const toKwh = tier.to_kwh == null && nextTier ? Number(nextTier.from_kwh) : Number(tier.to_kwh);
    if (Number.isFinite(fromKwh)) scaleMax = Math.max(scaleMax, fromKwh);
    if (Number.isFinite(toKwh) && toKwh > fromKwh) {
      finiteSpans.push(toKwh - fromKwh);
      scaleMax = Math.max(scaleMax, toKwh);
    }
  });

  const fallbackOpenSpan = Math.max(100, finiteSpans[finiteSpans.length - 1] || 100);
  displayTiers.forEach((tier, index) => {
    const nextTier = displayTiers[index + 1];
    const fromKwh = Number(tier.from_kwh);
    const explicitEnd = tier.to_kwh == null ? null : Number(tier.to_kwh);
    if (explicitEnd == null && !nextTier && Number.isFinite(fromKwh)) {
      scaleMax = Math.max(scaleMax, fromKwh + fallbackOpenSpan);
    }
  });
  scaleMax = Math.max(scaleMax, projectedKwh * 1.06, Number.isFinite(observedKwh) ? observedKwh * 1.06 : 0, 1);

  const segments = displayTiers.map((tier, index) => {
    const nextTier = displayTiers[index + 1];
    const fromKwh = Number(tier.from_kwh);
    if (!Number.isFinite(fromKwh) || fromKwh >= scaleMax) return null;
    let toKwh = tier.to_kwh == null ? null : Number(tier.to_kwh);
    if (toKwh == null && nextTier) toKwh = Number(nextTier.from_kwh);
    if (!Number.isFinite(toKwh) || toKwh <= fromKwh || index === displayTiers.length - 1) {
      toKwh = scaleMax;
    }
    toKwh = Math.min(toKwh, scaleMax);
    if (toKwh <= fromKwh) return null;
    return {
      tier,
      from_kwh: fromKwh,
      to_kwh: toKwh,
      width_percent: ((toKwh - fromKwh) / scaleMax) * 100,
      active: tier.tier === activeTier,
    };
  }).filter(Boolean);
  if (!segments.length) return null;

  const percent = (value) => Math.max(0, Math.min(100, (value / scaleMax) * 100));
  const tierForValue = (value) => {
    if (!Number.isFinite(value)) return "";
    const match = segments.find((segment, index) => {
      const isLast = index === segments.length - 1;
      return value >= segment.from_kwh && (value < segment.to_kwh || isLast);
    });
    return match ? match.tier.tier : "";
  };
  const realBoundaryValues = segments.map((segment) => segment.from_kwh);
  const lastSegment = segments[segments.length - 1];
  const axisEnd = lastSegment.to_kwh;
  const lastTierHasFiniteEnd = Number.isFinite(Number(lastSegment.tier.to_kwh));
  const tickValues = lastTierHasFiniteEnd
    ? realBoundaryValues.concat(axisEnd)
    : realBoundaryValues;
  const boundaryTicks = tickValues
    .filter((value, index, values) => Number.isFinite(value) && values.indexOf(value) === index)
    .map((value) => ({
      value,
      percent: percent(value),
      axis_end: false,
    }));
  if (!lastTierHasFiniteEnd && Number.isFinite(axisEnd)) {
    boundaryTicks.push({
      value: axisEnd,
      percent: percent(axisEnd),
      axis_end: true,
    });
  }
  return {
    segments,
    boundary_ticks: boundaryTicks,
    scale_max_kwh: scaleMax,
    observed_kwh: Number.isFinite(observedKwh) ? observedKwh : null,
    observed_percent: Number.isFinite(observedKwh) ? percent(observedKwh) : null,
    observed_tier: Number.isFinite(observedKwh) ? tierForValue(observedKwh) : "",
    projected_kwh: projectedKwh,
    projected_percent: percent(projectedKwh),
    projected_tier: tierForValue(projectedKwh),
    active_tier: activeTier,
  };
}

function renderPowerTierSummary(visual, response) {
  const summary = document.createElement("div");
  summary.className = "power-tier-marker-summary";
  if (visual.observed_kwh != null) {
    const observed = document.createElement("span");
    observed.className = "power-tier-summary-item power-tier-summary-observed";
    observed.textContent = compactParts([
      "현재",
      visual.observed_tier,
      formatKwh(visual.observed_kwh),
    ]);
    summary.appendChild(observed);
  }
  const projected = document.createElement("span");
  const projectedStatus = response && response.status ? response.status : "info";
  projected.className = [
    "power-tier-summary-item",
    "power-tier-summary-projected",
    `usecase-status-${projectedStatus}`,
  ].join(" ");
  projected.textContent = compactParts([
    "월말 예측",
    visual.projected_tier || visual.active_tier,
    formatKwh(visual.projected_kwh),
  ]);
  summary.appendChild(projected);
  return summary;
}

function renderPowerTierThresholds(visual) {
  const scale = document.createElement("div");
  scale.className = "power-tier-thresholds";
  const ticks = Array.isArray(visual.boundary_ticks) ? visual.boundary_ticks : [];
  ticks.forEach((tick, index) => {
    const node = document.createElement("span");
    node.className = [
      "power-tier-threshold",
      index === 0 ? "start" : "",
      tick.axis_end ? "axis-end" : "",
      index === ticks.length - 1 ? "end" : "",
    ].filter(Boolean).join(" ");
    node.style.left = `${tick.percent.toFixed(2)}%`;
    node.title = tick.axis_end ? "표시 축 끝값입니다. 실제 누진 구간 경계는 아닙니다." : "";
    if (tick.axis_end) {
      node.textContent = `~${formatKwh(tick.value, 0)}`;
    } else if (index === ticks.length - 1) {
      node.textContent = formatKwh(tick.value, 0);
    } else {
      node.textContent = formatTooltipNumber(tick.value, 0);
    }
    scale.appendChild(node);
  });
  return scale;
}

function renderPowerTierMarker(track, type, percent, label, value, status = "") {
  if (percent == null) return;
  const marker = document.createElement("span");
  marker.className = [
    "power-tier-marker",
    `power-tier-marker-${type}`,
    status ? `usecase-status-${status}` : "",
  ].filter(Boolean).join(" ");
  marker.style.left = `${percent.toFixed(2)}%`;
  marker.title = `${label}: ${formatKwh(value)}`;
  track.appendChild(marker);
}

function renderPowerTierPositionBar(summary, response) {
  const visual = powerTierVisualData(summary);
  if (!visual) return null;
  const root = document.createElement("div");
  root.className = "power-tier-position";
  root.setAttribute(
    "aria-label",
    compactParts([
      `누진 위치`,
      visual.active_tier ? `적용 ${visual.active_tier}` : "",
      visual.observed_kwh != null ? `현재 ${formatKwh(visual.observed_kwh)}` : "",
      `월말 예측 ${formatKwh(visual.projected_kwh)}`,
    ]),
  );

  root.appendChild(renderPowerTierSummary(visual, response));

  const track = document.createElement("div");
  track.className = "power-tier-track";
  const segments = document.createElement("div");
  segments.className = "power-tier-segments";
  visual.segments.forEach((segment, index) => {
    const node = document.createElement("div");
    node.className = [
      "power-tier-segment",
      `power-tier-segment-${Math.min(index + 1, 4)}`,
      segment.active ? "active" : "",
    ].filter(Boolean).join(" ");
    node.style.width = `${segment.width_percent.toFixed(2)}%`;
    node.title = powerTierTitle(segment.tier);
    const label = document.createElement("span");
    label.textContent = segment.tier.tier;
    node.appendChild(label);
    segments.appendChild(node);
  });
  track.appendChild(segments);
  renderPowerTierMarker(track, "observed", visual.observed_percent, "현재 누적", visual.observed_kwh);
  renderPowerTierMarker(
    track,
    "projected",
    visual.projected_percent,
    "월말 예측",
    visual.projected_kwh,
    response.status || "",
  );
  root.appendChild(track);
  root.appendChild(renderPowerTierThresholds(visual));
  return root;
}

function svgNode(name, attrs = {}) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  Object.entries(attrs).forEach(([key, value]) => {
    if (value != null) node.setAttribute(key, String(value));
  });
  return node;
}

function powerChartPoint(point, chart, box) {
  const maxDay = Math.max(1, Number(chart.max_day) || 1);
  const maxKwh = Math.max(1, Number(chart.max_kwh) || 1);
  const xRatio = maxDay <= 1 ? 0 : (Number(point.day) - 1) / (maxDay - 1);
  const yRatio = Math.max(0, Math.min(1, Number(point.kwh) / maxKwh));
  return {
    x: box.left + (Math.max(0, Math.min(1, xRatio)) * box.width),
    y: box.top + ((1 - yRatio) * box.height),
  };
}

function powerChartPath(points, chart, box) {
  return points.map((point, index) => {
    const coord = powerChartPoint(point, chart, box);
    return `${index ? "L" : "M"} ${coord.x.toFixed(1)} ${coord.y.toFixed(1)}`;
  }).join(" ");
}

function powerChartIntervalPath(interval, chart, box) {
  const high = interval.high_points.map((point) => powerChartPoint(point, chart, box));
  const low = interval.low_points.slice().reverse().map((point) => (
    powerChartPoint(point, chart, box)
  ));
  return high.concat(low).map((coord, index) => (
    `${index ? "L" : "M"} ${coord.x.toFixed(1)} ${coord.y.toFixed(1)}`
  )).join(" ") + " Z";
}

function appendPowerChartInterval(svg, chart, box) {
  const interval = chart.interval;
  if (
    !interval
    || !interval.low_points
    || !interval.high_points
    || interval.low_points.length < 2
    || interval.low_points.length !== interval.high_points.length
  ) {
    return;
  }
  const band = svgNode("path", {
    class: "power-cumulative-interval",
    d: powerChartIntervalPath(interval, chart, box),
  });
  const title = svgNode("title");
  title.textContent = interval.label;
  band.appendChild(title);
  svg.appendChild(band);
}

function appendPowerChartSeries(svg, chart, box, series) {
  if (!series.points.length) return;
  const cssId = series.id.replace(/_/g, "-");
  if (series.points.length > 1) {
    svg.appendChild(svgNode("path", {
      class: `power-cumulative-line power-cumulative-${cssId}`,
      d: powerChartPath(series.points, chart, box),
      "aria-label": series.label,
    }));
  }
  const markerPoints = series.points.length > 1
    ? [series.points[series.points.length - 1]]
    : series.points;
  markerPoints.forEach((point) => {
    const coord = powerChartPoint(point, chart, box);
    const marker = svgNode("circle", {
      class: `power-cumulative-dot power-cumulative-${cssId}`,
      cx: coord.x.toFixed(1),
      cy: coord.y.toFixed(1),
      r: 3,
    });
    const title = svgNode("title");
    title.textContent = `${series.label} ${point.day}일 ${formatKwh(point.kwh)}`;
    marker.appendChild(title);
    svg.appendChild(marker);
  });
}

function renderPowerCumulativeGraph(summary, mode = state.powerChartMode) {
  const chartMode = mode === "cumulative" ? "cumulative" : "daily";
  const chart = summary.charts?.[chartMode] || summary.chart;
  if (!chart || !Array.isArray(chart.series) || !chart.series.length) return null;
  const root = document.createElement("div");
  root.className = "power-cumulative-graph";

  const svg = svgNode("svg", {
    viewBox: "0 0 360 178",
    role: "img",
    "aria-label": chartMode === "cumulative"
      ? "월 누적 전력 사용량 그래프"
      : "월 일별 전력 사용량 그래프",
  });
  const box = { left: 36, top: 14, width: 314, height: 126 };
  const maxKwh = Math.max(1, Number(chart.max_kwh) || 1);
  [0, 0.5, 1].forEach((ratio) => {
    const y = box.top + ((1 - ratio) * box.height);
    svg.appendChild(svgNode("line", {
      class: "power-cumulative-grid",
      x1: box.left,
      x2: box.left + box.width,
      y1: y.toFixed(1),
      y2: y.toFixed(1),
    }));
  });
  svg.appendChild(svgNode("line", {
    class: "power-cumulative-axis",
    x1: box.left,
    x2: box.left,
    y1: box.top,
    y2: box.top + box.height,
  }));
  svg.appendChild(svgNode("line", {
    class: "power-cumulative-axis",
    x1: box.left,
    x2: box.left + box.width,
    y1: box.top + box.height,
    y2: box.top + box.height,
  }));

  const currentDay = summary.observed.days || summary.period.current_day;
  if (currentDay) {
    const marker = powerChartPoint({ day: currentDay, kwh: 0 }, chart, box);
    svg.appendChild(svgNode("line", {
      class: "power-cumulative-current-day",
      x1: marker.x.toFixed(1),
      x2: marker.x.toFixed(1),
      y1: box.top,
      y2: box.top + box.height,
    }));
  }

  appendPowerChartInterval(svg, chart, box);
  chart.series.forEach((series) => appendPowerChartSeries(svg, chart, box, series));
  const yTop = svgNode("text", {
    class: "power-cumulative-axis-label",
    x: 4,
    y: box.top + 4,
  });
  yTop.textContent = formatKwh(maxKwh, 0);
  const yBottom = svgNode("text", {
    class: "power-cumulative-axis-label",
    x: 18,
    y: box.top + box.height + 4,
  });
  yBottom.textContent = "0";
  const xStart = svgNode("text", {
    class: "power-cumulative-axis-label",
    x: box.left,
    y: 166,
  });
  xStart.textContent = "1일";
  const xEnd = svgNode("text", {
    class: "power-cumulative-axis-label",
    x: box.left + box.width,
    y: 166,
    "text-anchor": "end",
  });
  xEnd.textContent = `${chart.max_day}일`;
  svg.append(yTop, yBottom, xStart, xEnd);
  root.appendChild(svg);

  const legend = document.createElement("div");
  legend.className = "power-cumulative-legend";
  if (chart.interval) {
    const item = document.createElement("span");
    item.className = "power-cumulative-legend-item";
    const swatch = document.createElement("span");
    swatch.className = "power-cumulative-swatch power-cumulative-interval";
    const text = document.createElement("span");
    text.textContent = chart.interval.label;
    item.append(swatch, text);
    legend.appendChild(item);
  }
  chart.series.forEach((series) => {
    const item = document.createElement("span");
    item.className = "power-cumulative-legend-item";
    const swatch = document.createElement("span");
    swatch.className = `power-cumulative-swatch power-cumulative-${series.id.replace(/_/g, "-")}`;
    const text = document.createElement("span");
    text.textContent = series.label;
    item.append(swatch, text);
    legend.appendChild(item);
  });
  root.appendChild(legend);
  return root;
}

function renderPowerChartModeControl() {
  const control = document.createElement("div");
  control.className = "power-chart-mode-segmented";
  control.setAttribute("role", "radiogroup");
  control.setAttribute("aria-label", "전력 그래프 표시 방식");
  [
    ["daily", "일별"],
    ["cumulative", "누적"],
  ].forEach(([value, label]) => {
    const id = `power-chart-mode-${value}`;
    const input = document.createElement("input");
    input.className = "power-chart-mode-input";
    input.id = id;
    input.type = "radio";
    input.name = "power-chart-mode";
    input.value = value;
    input.checked = state.powerChartMode === value;
    input.addEventListener("change", () => {
      if (!input.checked) return;
      state.powerChartMode = value;
      renderUsecaseResult();
    });
    const chip = document.createElement("label");
    chip.className = "power-chart-mode-chip";
    chip.htmlFor = id;
    chip.textContent = label;
    control.append(input, chip);
  });
  return control;
}

function powerIntervalBandValue(option) {
  return option ? `${option.low}:${option.high}` : POWER_INTERVAL_DEFAULT_BAND;
}

function powerIntervalBandOption(options) {
  if (!options.length) return null;
  return options.find((option) => powerIntervalBandValue(option) === state.powerIntervalBand)
    || options.find((option) => powerIntervalBandValue(option) === POWER_INTERVAL_DEFAULT_BAND)
    || options[0];
}

function selectedPowerIntervalBand() {
  const [low, high] = String(state.powerIntervalBand || POWER_INTERVAL_DEFAULT_BAND).split(":");
  return { low: Number(low), high: Number(high) };
}

function renderPowerIntervalBandSelect(options) {
  if (options.length <= 1) return null;
  const selected = powerIntervalBandOption(options);
  if (selected) state.powerIntervalBand = powerIntervalBandValue(selected);

  const select = document.createElement("select");
  select.className = "power-interval-select";
  select.setAttribute("aria-label", "전력 예측 구간");
  options.forEach((option) => {
    const value = powerIntervalBandValue(option);
    const item = document.createElement("option");
    item.value = value;
    item.textContent = option.label;
    item.selected = value === state.powerIntervalBand;
    select.appendChild(item);
  });
  select.addEventListener("change", () => {
    state.powerIntervalBand = select.value;
    renderUsecaseResult();
  });
  return select;
}

function renderPowerChartControls(intervalOptions) {
  const controls = document.createElement("div");
  controls.className = "power-chart-controls";
  const intervalSelect = renderPowerIntervalBandSelect(intervalOptions);
  if (intervalSelect) controls.appendChild(intervalSelect);
  controls.appendChild(renderPowerChartModeControl());
  return controls;
}

function renderPowerMonthlyPanel(response) {
  const intervalOptions = forecastUtils.forecastIntervalOptions(response);
  const intervalOption = powerIntervalBandOption(intervalOptions);
  if (intervalOption) state.powerIntervalBand = powerIntervalBandValue(intervalOption);
  const summary = forecastUtils.buildPowerMonthlySummary(response, state.series, {
    intervalBand: selectedPowerIntervalBand(),
  });
  if (!summary) return null;
  const panel = document.createElement("div");
  panel.className = "power-month-panel";

  const head = document.createElement("div");
  head.className = "power-month-head";
  const title = document.createElement("span");
  title.className = "power-month-title";
  title.textContent = "월 누적 계산";
  head.append(
    title,
    renderPowerChartControls(intervalOptions),
    renderStatusBadge("event-severity", response.status, responseStatusReason(response)),
  );
  panel.appendChild(head);

  const meta = document.createElement("div");
  meta.className = "power-month-meta";
  meta.textContent = powerPeriodLabel(summary) || "월 단위 요금 계산";
  panel.appendChild(meta);

  const graph = renderPowerCumulativeGraph(summary);
  if (graph) panel.appendChild(graph);

  return panel;
}

function renderPowerTierProjectionPanel(response) {
  const summary = forecastUtils.buildPowerMonthlySummary(response, state.series);
  if (!summary) return null;
  const panel = document.createElement("div");
  panel.className = "power-month-panel power-tier-panel";

  const head = document.createElement("div");
  head.className = "power-month-head";
  const title = document.createElement("span");
  title.className = "power-month-title";
  title.textContent = "월말 예측 누적";
  head.append(
    title,
    renderStatusBadge("event-severity", response.status, responseStatusReason(response)),
  );
  panel.appendChild(head);

  const projected = document.createElement("div");
  projected.className = "power-tier-projected-value";
  projected.textContent = formatKwh(summary.forecast.projected_month_kwh);
  panel.appendChild(projected);

  const detail = document.createElement("div");
  detail.className = "power-month-meta";
  detail.textContent = compactParts([
    summary.forecast.covered_days != null ? `예측 ${summary.forecast.covered_days}일 반영` : "",
    summary.period.remaining_days != null ? `남은 ${summary.period.remaining_days}일 기준` : "",
  ]);
  if (detail.textContent) panel.appendChild(detail);

  const tierBar = renderPowerTierPositionBar(summary, response);
  if (tierBar) panel.appendChild(tierBar);

  const guide = document.createElement("div");
  guide.className = "power-tier-guide";
  const tiers = Array.isArray(summary.tariff.tier_schedule) ? summary.tariff.tier_schedule : [];
  guide.textContent = tiers
    .filter((tier) => tier.tier !== "슈퍼유저")
    .map((tier) => `${tier.tier} (${tierRangeText(tier)})`)
    .join(", ");
  if (guide.textContent) panel.appendChild(guide);

  return panel;
}

function appendInlineMarkdown(root, text) {
  const source = String(text || "");
  const pattern = /(\*\*([^*]+?)\*\*|__([^_]+?)__|`([^`]+?)`)/g;
  let cursor = 0;
  let match = pattern.exec(source);
  while (match) {
    if (match.index > cursor) {
      root.appendChild(document.createTextNode(source.slice(cursor, match.index)));
    }
    if (match[2] || match[3]) {
      const strong = document.createElement("strong");
      strong.textContent = match[2] || match[3];
      root.appendChild(strong);
    } else {
      const code = document.createElement("code");
      code.textContent = match[4] || "";
      root.appendChild(code);
    }
    cursor = match.index + match[0].length;
    match = pattern.exec(source);
  }
  if (cursor < source.length) {
    root.appendChild(document.createTextNode(source.slice(cursor)));
  }
}

function appendMarkdownLine(root, line) {
  const bullet = line.match(/^\s*[-*]\s+(.+)$/);
  const numbered = line.match(/^\s*(\d+[.)])\s+(.+)$/);
  const note = line.match(/^\s*\[참고\]\s+(.+)$/);
  const row = document.createElement("div");
  row.className = "usecase-description-line";
  if (note) {
    row.classList.add("note");
    const marker = document.createElement("span");
    marker.className = "usecase-description-note-label";
    marker.textContent = "참고";
    const body = document.createElement("span");
    appendInlineMarkdown(body, note[1]);
    row.append(marker, body);
  } else if (bullet || numbered) {
    row.classList.add("list");
    const marker = document.createElement("span");
    marker.className = "usecase-description-marker";
    marker.textContent = bullet ? "•" : numbered[1];
    const body = document.createElement("span");
    appendInlineMarkdown(body, bullet ? bullet[1] : numbered[2]);
    row.append(marker, body);
  } else {
    appendInlineMarkdown(row, line);
  }
  root.appendChild(row);
}

function appendUsecaseDescriptionLine(root, line) {
  const marker = "[참고]";
  const markerIndex = line.indexOf(marker);
  if (markerIndex < 0) {
    appendMarkdownLine(root, line);
    return;
  }
  const before = line.slice(0, markerIndex).trim();
  const note = line.slice(markerIndex + marker.length).trim();
  if (before) appendMarkdownLine(root, before);
  if (note) appendMarkdownLine(root, `${marker} ${note}`);
}

function renderUsecaseDescription(root, text) {
  root.replaceChildren();
  const lines = String(text || "").split(/\r?\n/);
  if (!lines.some((line) => line.trim())) {
    return;
  }
  lines.forEach((line) => {
    if (!line.trim()) {
      const spacer = document.createElement("div");
      spacer.className = "usecase-description-break";
      root.appendChild(spacer);
      return;
    }
    appendUsecaseDescriptionLine(root, line);
  });
}

function displayUsecaseLabel(response) {
  if (!response) return "";
  if (response.usecase_id === "power_tax_forecast") {
    return "월말 전기요금 예측";
  }
  if (response.usecase_id === "temperature_anomaly") {
    const segmentCount = Number(
      response.raw?.anomaly_inference?.anomaly_segment_count
      ?? response.raw?.anomaly_segment_count,
    ) || 0;
    return segmentCount > 0 ? `${segmentCount}개 이상온도 구간` : "정상 온도";
  }
  if (response.usecase_id === "occupancy_classification") {
    return response.label === "occupied" ? "재실" : "부재";
  }
  return response.label;
}

function displayUsecaseScore(response) {
  if (!response) return "confidence --";
  if (response.usecase_id === "power_tax_forecast") {
    const usage = response.raw?.usage || {};
    const bill = response.raw?.bill || {};
    return compactParts([
      numericValue(usage.projected_month_kwh) != null
        ? `월말 ${formatKwh(usage.projected_month_kwh)}`
        : "",
      bill.active_tier || response.label || "",
    ]);
  }
  if (response.usecase_id === "temperature_anomaly") {
    const assessment = response.raw?.anomaly_inference || response.raw || {};
    const segmentCount = Number(
      assessment.anomaly_segment_count,
    ) || 0;
    const pointCount = Number(
      assessment.anomaly_point_count,
    ) || 0;
    const durations = Array.isArray(assessment.segment_summaries)
      ? assessment.segment_summaries
        .map((segment) => String(segment.duration_text || "").trim())
        .filter(Boolean)
      : [];
    return temperatureSegmentCountSummary(segmentCount, durations, pointCount);
  }
  if (response.usecase_id === "occupancy_classification") {
    const occConfidence = numericValue(response.confidence);
    return occConfidence == null
      ? "재실 확률 --"
      : `재실 확률 ${(occConfidence * 100).toFixed(1)}%`;
  }
  const confidenceValue = numericValue(response.confidence);
  return confidenceValue == null
    ? "confidence --"
    : `confidence ${(confidenceValue * 100).toFixed(1)}%`;
}

function renderUsecaseResult() {
  const response = state.lastUsecaseResponse;
  const usecase = activeUsecase();
  const output = document.querySelector(".usecase-output");
  const kind = $("usecase-kind");
  const confidence = $("usecase-confidence");
  const label = $("usecase-label");
  const description = $("usecase-description");
  const metrics = $("usecase-metrics");
  const events = $("usecase-events");
  if (!kind || !confidence || !label || !description || !metrics || !events) return;
  removePowerSummaryMetrics();
  const activeUsecaseId = response?.usecase_id || usecase?.id || "";
  if (output) {
    output.className = [
      "usecase-output",
      activeUsecaseId === "power_tax_forecast" ? "power-usecase-output" : "",
      activeUsecaseId === "temperature_anomaly" ? "temperature-usecase-output" : "",
      activeUsecaseId === "temperature_anomaly" && response ? "temperature-usecase-result-ready" : "",
      activeUsecaseId === "occupancy_classification" ? "occupancy-usecase-output" : "",
    ].filter(Boolean).join(" ");
  }

  metrics.innerHTML = "";
  metrics.hidden = false;
  events.innerHTML = "";
  description.hidden = false;   // default visible EVERY render (incl. the no-response path); the occupancy
                                // arm below hides the shared top one (the narrative is region-local there)
  const occRegion = $("occupancy-region");
  // P15-M1: while a frame is STREAMING (occStream live) lastUsecaseResponse is still null, so keep the
  // region visible off the active stream too — else it hides and renderOccupancyChart early-returns,
  // so the growing chart would not paint until the final `done`.
  const isOccupancy =
    (!!response && response.usecase_id === "occupancy_classification") || !!state.occStream;
  // M2: surface the region (in a READY state) for occupancy even BEFORE the first run, so the timeline is
  // the primary surface from the start. Strictly id-guarded — power/temperature keep a hidden region +
  // their "No usecase run yet." copy. `isOccupancy` (response/stream) still drives the response arm below.
  const occupancyActive = isOccupancy
    || (!response && usecase?.id === "occupancy_classification");
  if (occRegion) occRegion.hidden = !occupancyActive;
  if (!response) {
    metrics.hidden = true;
    if (usecase?.id === "occupancy_classification" && !state.occStream) {
      // occupancy idle: a calm ready preview in the region; the shared chrome is hidden by CSS
      // (.occupancy-usecase-output), so skip the shared idle copy + "No events" entirely.
      if (description) description.hidden = true;   // shared top description is region-local (INV-4)
      renderOccupancyReadyState();
      return;
    }
    kind.textContent = usecase ? usecase.kind : "idle";
    kind.className = "usecase-kind";
    description.className = "usecase-description";
    let emptyScore = "confidence --";
    if (usecase?.id === "temperature_anomaly") emptyScore = "이상 구간 --";
    if (usecase?.id === "power_tax_forecast") emptyScore = "월말 계산 --";
    if (usecase?.id === "occupancy_classification") emptyScore = "재실 확률 --";
    confidence.textContent = state.isRunningUsecase && state.usecaseLiveStage
      ? state.usecaseLiveStage
      : emptyScore;
    label.textContent = state.isRunningUsecase ? "Running usecase" : (
      usecase ? usecase.title : "No usecase run yet."
    );
    renderUsecaseDescription(description, state.usecaseLiveDescription || (
      state.isRunningUsecase && state.usecaseLiveStage
        ? state.usecaseLiveStage
        : (usecase ? usecase.text_description : "Select a scenario and run it.")
    ));
    const empty = document.createElement("div");
    empty.className = "empty-series";
    empty.textContent = "No events";
    events.appendChild(empty);
    return;
  }

  kind.textContent = response.kind;
  kind.className = `usecase-kind ${statusClass(response.status)}`.trim();
  confidence.textContent = state.isRunningUsecase && state.usecaseLiveStage
    ? state.usecaseLiveStage
    : displayUsecaseScore(response);
  label.textContent = displayUsecaseLabel(response);
  renderUsecaseDescription(description, state.usecaseLiveDescription || response.text_description);
  description.className = `usecase-description ${
    state.usecaseStreamingLlm ? "streaming" : ""
  }`.trim();
  const powerMonthlyPanel = response.usecase_id === "power_tax_forecast"
    ? renderPowerMonthlyPanel(response)
    : null;
  const powerTierPanel = response.usecase_id === "power_tax_forecast"
    ? renderPowerTierProjectionPanel(response)
    : null;
  const powerSummary = response.usecase_id === "power_tax_forecast"
    ? forecastUtils.buildPowerMonthlySummary(response, state.series)
    : null;
  const temperatureAnomalyPanel = response.usecase_id === "temperature_anomaly"
    ? renderTemperatureAnomalyPanel(response)
    : null;
  const temperatureDetectedEvents = response.usecase_id === "temperature_anomaly"
    ? response.events.filter((event) => event.source !== "input_context")
    : [];
  const temperatureInputEvents = response.usecase_id === "temperature_anomaly"
    ? response.events.filter((event) => event.source === "input_context")
    : [];
  const metricItems = response.usecase_id === "power_tax_forecast" ? [] : response.metrics;
  if (response.usecase_id === "power_tax_forecast") {
    renderPowerSummaryMetrics(response, powerSummary);
  } else if (response.usecase_id === "temperature_anomaly") {
    metrics.appendChild(renderTemperatureSummaryPanel(metricItems, response));
    metrics.appendChild(renderTemperatureNarrativePanel(response));
    temperatureDetectedEvents.forEach((event) => metrics.appendChild(renderEventItem(event)));
  } else {
    metricItems.forEach((metric) => metrics.appendChild(renderMetricItem(metric, response)));
  }
  if (response.usecase_id !== "power_tax_forecast" && !metricItems.length) {
    const empty = document.createElement("div");
    empty.className = "empty-series";
    empty.textContent = "No metrics";
    metrics.appendChild(empty);
  }
  if (powerMonthlyPanel) {
    events.appendChild(powerMonthlyPanel);
    if (powerTierPanel) events.appendChild(powerTierPanel);
  } else if (temperatureAnomalyPanel) {
    events.appendChild(temperatureAnomalyPanel);
  } else if (isOccupancy) {
    // the occupancy chart + controls live in the dedicated full-width #occupancy-region (not here).
    // render the narrative REGION-LOCALLY (below the LIVE/Input pair) + hide the shared TOP description for
    // occupancy, so the prose sits with the region hero and is ready for a future LLM-upgraded text_description.
    const occDesc = $("occupancy-description");
    const occText = (state.usecaseLiveDescription || response.text_description || "").trim();
    if (occDesc) {
      occDesc.hidden = occText === "";
      if (occText !== "") {
        renderUsecaseDescription(occDesc, state.usecaseLiveDescription || response.text_description);
        occDesc.className = `usecase-description occupancy-description ${
          state.usecaseStreamingLlm ? "streaming" : ""
        }`.trim();
      }
    }
    if (description) description.hidden = true;   // the shared top description is region-local for occupancy
    renderOccupancyControls(response);
    renderOccupancyChart(response);
    renderOccupancySensors();
    renderFollowCard(response);
  }
  if (!powerMonthlyPanel && !isOccupancy && response.events.length) {
    if (response.usecase_id === "temperature_anomaly") {
      const inputPanel = renderTemperatureInputEventsPanel(temperatureInputEvents);
      if (inputPanel) events.appendChild(inputPanel);
    } else {
      response.events.forEach((event) => events.appendChild(renderEventItem(event)));
    }
  } else if (!powerMonthlyPanel && !temperatureAnomalyPanel && !isOccupancy) {
    const empty = document.createElement("div");
    empty.className = "empty-series";
    empty.textContent = "No events";
    events.appendChild(empty);
  }
}

function renderUsecaseControls() {
  const usecase = activeUsecase();
  const summary = $("usecase-summary");
  const loadDemoButton = $("load-usecase-demo-btn");
  const runButton = $("run-usecase-btn");
  if (summary) summary.textContent = usecase ? usecase.summary : "No usecase selected";
  if (loadDemoButton) loadDemoButton.disabled = isBusy() || !usecase;
  const validation = validateUsecaseForm({ silent: true });
  if (runButton) runButton.disabled = isBusy() || !usecase || !validation.ok;
  renderUsecaseCards();
  renderUsecaseResult();
}

function renderModels() {
  const select = $("model-select");
  select.innerHTML = "";
  if (!state.models.length) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "No model";
    select.appendChild(option);
    select.disabled = true;
    return;
  }
  state.models.forEach((model) => {
    const option = document.createElement("option");
    option.value = model.id;
    option.textContent = friendlyModelLabel(model);
    option.title = modelDetailText(model);
    option.selected = model.active;
    select.appendChild(option);
  });
  select.disabled = state.isSwitching || state.isForecasting;
}

function friendlyModelLabel(model) {
  const label = String(model?.label || model?.id || "Forecast model");
  if (/chronos[-\s]?2/i.test(label) || /chronos[-\s]?2/i.test(String(model?.id || ""))) {
    return "TSFM";
  }
  if (/fake|demo/i.test(label) || /fake|demo/i.test(String(model?.backend || ""))) {
    return "Demo TSFM";
  }
  return label
    .replace(/\s*\([^)]*\)\s*/g, " ")
    .replace(/\b(isolated|backend|lazy|loaded)\b/gi, "")
    .replace(/\s{2,}/g, " ")
    .trim()
    || "Forecast model";
}

function modelDetailText(model) {
  if (!model) return "";
  return [
    friendlyModelLabel(model),
    model.loaded ? "ready" : "loads on run",
  ].join(" · ");
}

function quantilePresetValue(values) {
  return (values || [0.1, 0.5, 0.9]).map((value) => Number(value).toString()).join(",");
}

function setQuantilePreset(values) {
  const select = $("quantiles-input");
  const value = quantilePresetValue(values);
  const existingRuntimeOption = select.querySelector("option[data-runtime-default]");
  if (existingRuntimeOption) existingRuntimeOption.remove();
  if (![...select.options].some((option) => option.value === value)) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = `Config default · ${value.replaceAll(",", " / ")}`;
    option.dataset.runtimeDefault = "true";
    select.appendChild(option);
  }
  select.value = value;
}

function renderInfo() {
  const info = state.info;
  if (!info) {
    $("backend-info").textContent = "backend unknown";
    $("runtime-label").textContent = "Runtime";
    return;
  }
  const activeModel = state.models.find((model) => model.active)
    || state.models.find((model) => model.id === info.model_id);
  const caps = info.capabilities || {};
  const modelLabel = friendlyModelLabel(activeModel || { id: info.model_id, backend: info.backend });
  const capText = [
    caps.multivariate ? "multi-series" : "single-series",
    caps.covariates ? "covariates" : "",
    caps.quantiles ? "intervals" : "point forecast",
  ].filter(Boolean).join(" · ");
  const loaded = info.loaded ? "ready" : "loads on run";
  const loadErrorText = info.extra && info.extra.load_error ? " · load failed" : "";
  $("runtime-label").textContent = info.extra && info.extra.load_error
    ? "Runtime issue"
    : "Runtime ready";
  $("backend-info").textContent = `${modelLabel} · ${loaded} · ${capText}${loadErrorText}`;
  $("backend-info").title = [
    modelLabel,
    loaded,
    capText,
  ].filter(Boolean).join(" · ");
  if (info.defaults && !state.defaultsApplied) {
    $("horizon-input").value = info.defaults.horizon || $("horizon-input").value;
    if (!state.quantilesTouched) {
      setQuantilePreset(info.defaults.quantiles || [0.1, 0.5, 0.9]);
    }
    state.defaultsApplied = true;
  }
}

function updateForecastButton() {
  updatePrimaryControlsForUsecase();
  const validation = isTemperatureAnomalyMode()
    ? validateTemperatureAnomalyForm({ silent: true })
    : validateForecastForm({ silent: true });
  const blocked = isBusy() || !validation.ok;
  $("forecast-btn").disabled = blocked;
  $("copy-json-btn").disabled = !currentJsonPayload();
  const selectedCount = selectedSeries().length;
  $("selection-hint").textContent = `${selectedCount} selected${targetSuffix()}${contextSuffix(validation.options)}`;
  $("context-summary").textContent = contextSummary(validation.options);
  updateInputPanelSummary(validation);
  setValidation(validation.ok ? "ready" : validation.error, validation.ok ? "ok" : "err");
}

function updatePrimaryControlsForUsecase() {
  const anomaly = isTemperatureAnomalyMode();
  $("controls-title").textContent = anomaly ? "Anomaly Detection" : "Forecast";
  $("forecast-horizon-field").hidden = anomaly;
  $("quantiles-label").textContent = anomaly ? "Normal band" : "Quantiles";
  $("context-mode-label").textContent = anomaly ? "Context size" : "Context";
  $("forecast-btn").textContent = anomaly ? "Run Detection" : "Run Forecast";
  $("forecast-btn").setAttribute(
    "aria-label",
    anomaly ? "Run anomaly detection" : "Run forecast",
  );
}

function currentJsonPayload() {
  return state.lastUsecaseResponse || state.lastResponse;
}

function formatPayloadBytes(charCount) {
  const size = Number(charCount) || 0;
  if (size >= 1024 * 1024) return `${(size / (1024 * 1024)).toFixed(1)} MB`;
  if (size >= 1024) return `${Math.round(size / 1024)} KB`;
  return `${size} B`;
}

function payloadSummaryLines(payload, compactLength) {
  const lines = [
    "Large JSON payload omitted from live view.",
    `Compact size: ${formatPayloadBytes(compactLength)}`,
    "Copy JSON keeps the complete response.",
  ];
  if (payload?.usecase_id) lines.push(`usecase: ${payload.usecase_id}`);
  if (payload?.status) lines.push(`status: ${payload.status}`);
  const forecastCount = Array.isArray(payload?.forecast?.forecasts)
    ? payload.forecast.forecasts.length
    : (Array.isArray(payload?.forecasts) ? payload.forecasts.length : null);
  if (forecastCount != null) lines.push(`forecasts: ${forecastCount}`);
  const assessment = payload?.raw?.anomaly_inference;
  if (assessment) {
    const comparisons = Array.isArray(assessment.comparisons)
      ? assessment.comparisons.length
      : null;
    const segments = Number(assessment.anomaly_segment_count);
    if (comparisons != null) lines.push(`target points: ${comparisons}`);
    if (Number.isFinite(segments)) lines.push(`anomaly segments: ${segments}`);
    if (assessment.context_length != null) lines.push(`context size: ${assessment.context_length}`);
  }
  return lines.join("\n");
}

function rawJsonDisplayText(payload) {
  if (!payload) return "No forecast yet.";
  if (state.rawJsonCachePayload === payload) return state.rawJsonCacheText;
  const compact = JSON.stringify(payload);
  const text = compact.length > RAW_JSON_INLINE_CHAR_LIMIT
    ? payloadSummaryLines(payload, compact.length)
    : JSON.stringify(payload, null, 2);
  state.rawJsonCachePayload = payload;
  state.rawJsonCacheText = text;
  return text;
}

function renderRawJson() {
  const raw = $("raw-json");
  const payload = currentJsonPayload();
  let text;
  if (state.isForecasting || state.isRunningUsecase) {
    text = state.isRunningUsecase ? "Running usecase..." : "Running forecast...";
  } else {
    text = rawJsonDisplayText(payload);
  }
  if (raw.textContent !== text) raw.textContent = text;
  if (state.lastUsecaseResponse) {
    $("result-meta").textContent = `${state.lastUsecaseResponse.kind} · ${state.lastUsecaseResponse.status}`;
    return;
  }
  if (!state.lastResponse) {
    $("result-meta").textContent = "idle";
    return;
  }
  if (!Array.isArray(state.lastResponse.forecasts)) {
    $("result-meta").textContent = "Forecast response invalid · raw JSON shown";
    return;
  }
  $("result-meta").textContent = "Forecast ready"
    + ` · ${state.lastResponse.forecasts.length} forecast(s)`
    + gtMetaSuffix(state.lastResponse);
}

function gtMetaSuffix(response) {
  const count = forecastUtils.countGroundTruthPoints(response, state.series);
  return count > 0 ? ` · GT ${count} point(s)` : "";
}

// Fetch the committed /sensors payload ONCE (guarded), then refresh the unified chart (if 입력 센서 is on).
function ensureOccupancySensorCache() {
  const occState = occupancyState();
  if (occState.sensorCache || occState.sensorFetching || occState.sensorFetchFailed) return;
  occState.sensorFetching = true;
  api("/api/usecases/occupancy_classification/sensors")
    .then((data) => {
      occupancyState().sensorFetching = false;
      occupancyState().sensorCache = data;
      if (!occupancyActive()) return;
      if (occupancyState().showSensors) rerenderUnifiedOccupancy();
      const fc = $("occupancy-follow-card");
      if (fc && !fc.hidden) {
        buildFollowSensorRows();
        const pbn = occupancyPlaybackState();
        updateFollowCardFrame(pbn.lastFollowIdx >= 0 ? pbn.lastFollowIdx : 0);
      }
    })
    .catch(() => {
      occupancyState().sensorFetching = false;
      occupancyState().sensorFetchFailed = true;   // stop retrying (a reset/reactivate clears it)
      occupancyState().showSensors = false;
      setStatus("입력 센서 데이터를 불러오지 못했습니다.", "warn");
      if (occupancyActive()) {
        if (state.lastUsecaseResponse) renderOccupancyControls(state.lastUsecaseResponse);  // un-check 입력 센서
        rerenderUnifiedOccupancy();
      }
    });
}

function occupancyActive() {
  const usecase = activeUsecase();
  return !!usecase && usecase.id === "occupancy_classification";
}

function updateOccupancyUiScope() {
  // Occupancy is classification (no forecasting): hide the shared Input / Forecast / Result panes for it
  // ONLY -- toggle .hidden, never reset values, so power/temperature keep their inputs on switch-back.
  // All occupancy UI (timeline, controls, playback, sensors) lives full-width in #occupancy-region.
  const occ = occupancyActive();
  if (!occ && occupancyPlaybackState().playing) teardownOccupancyPlayback();  // stop the rAF; don't relayout a hidden chart
  [".input-pane", ".controls-pane", ".result-pane"].forEach((sel) => {
    const pane = document.querySelector(sel);
    if (pane) pane.hidden = occ;
  });
}

function render() {
  renderSeriesList();
  renderUsecaseControls();
  renderModels();
  renderInfo();
  renderRawJson();
  updateContextControls();
  updateTemperatureEventControls();
  updateOccupancyUiScope();
  updateSeriesFormControls();
  updateEditorModeControls();
  updateForecastButton();
  renderCharts();
}

function renderUsecaseStreamSnapshot() {
  renderUsecaseControls();
  renderUsecaseResult();
  renderResultChart();
}

function validateForecastForm(options = {}) {
  if (selectedSeries().length === 0) {
    return { ok: false, error: "Select at least one series.", options: null };
  }
  const maxHorizon = state.info && state.info.defaults ? state.info.defaults.max_horizon : 10000;
  const horizon = forecastUtils.parsePositiveInteger(
    $("horizon-input").value,
    "Horizon",
    { max: maxHorizon },
  );
  if (!horizon.ok) return { ok: false, error: horizon.error, options: null };
  const quantiles = forecastUtils.parseQuantiles($("quantiles-input").value);
  if (!quantiles.ok) {
    return { ok: false, error: quantiles.error, options: null };
  }
  const context = forecastUtils.resolveContextSpec(selectedSeries(), readContextOptions());
  if (!context.ok) return { ok: false, error: context.error, options: null };
  const range = selectedTargetRange();
  if (range) {
    const forecastWindow = targetForecastWindowForUsecase(activeUsecase()?.id || "", range);
    if (!forecastWindow) {
      return {
        ok: false,
        error: "Target range must leave at least one forecast point.",
        options: null,
      };
    }
    if (forecastWindow.startIndex <= 0) {
      return {
        ok: false,
        error: "Target range requires at least one prior context point.",
        options: null,
      };
    }
  }
  const modelOptions = forecastUtils.parseJsonObject($("model-options-input").value, "backend options JSON");
  if (!modelOptions.ok) return { ok: false, error: modelOptions.error, options: null };
  const resolved = {
    horizon: horizon.value,
    quantiles: quantiles.values,
    ...readContextOptions(),
    context: context.context,
    target: $("target-input").value.trim() || "value",
    modelOptions: modelOptions.value,
    modelId: selectedModelId(),
  };
  if (!options.silent) setValidation("ready", "ok");
  return { ok: true, error: "", options: resolved };
}

function selectedModelId() {
  const select = $("model-select");
  return select && select.value ? select.value : null;
}

function readForecastOptions() {
  const validation = validateForecastForm();
  if (!validation.ok) throw new Error(validation.error);
  return validation.options;
}

function validateUsecaseForm(options = {}) {
  const usecase = activeUsecase();
  if (usecase?.id === "temperature_anomaly") {
    return validateTemperatureAnomalyForm(options);
  }
  return validateForecastForm(options);
}

function readUsecaseOptions() {
  const validation = validateUsecaseForm();
  if (!validation.ok) throw new Error(validation.error);
  return validation.options;
}

function validateTemperatureAnomalyForm(options = {}) {
  const selected = selectedSeries();
  if (!selected.length) {
    return { ok: false, error: "Select at least one series.", options: null };
  }
  const quantiles = forecastUtils.parseQuantiles($("quantiles-input").value);
  if (!quantiles.ok) {
    return { ok: false, error: quantiles.error, options: null };
  }
  clampTargetRangeToSelectedLength();
  const range = selectedTargetRange();
  const targetWindow = targetForecastWindowForUsecase("temperature_anomaly", range);
  if (!range || !targetWindow) {
    return {
      ok: false,
      error: "Select a target range for anomaly detection.",
      options: null,
    };
  }
  if (targetWindow.startIndex <= 0) {
    return {
      ok: false,
      error: "Target range requires at least one prior context point.",
      options: null,
    };
  }
  ensureAnomalyContextSizeDefault(targetWindow.startIndex);
  const contextSize = forecastUtils.parsePositiveInteger(
    $("anomaly-context-size-input").value,
    "Context size",
    { max: targetWindow.startIndex },
  );
  if (!contextSize.ok) {
    return {
      ok: false,
      error: contextSize.error,
      options: null,
    };
  }
  ensureAnomalyMarginDefault();
  const minBreach = forecastUtils.parseNonNegativeNumber(
    $("anomaly-margin-input").value,
    "Detection margin",
  );
  if (!minBreach.ok) {
    return {
      ok: false,
      error: minBreach.error,
      options: null,
    };
  }
  const contextLength = contextSize.value;
  const contextStart = targetWindow.startIndex - contextLength;
  const maxHorizon = state.info && state.info.defaults ? state.info.defaults.max_horizon : 10000;
  if (targetWindow.endIndex - targetWindow.startIndex > maxHorizon) {
    return {
      ok: false,
      error: `Target range must be <= configured max_horizon (${maxHorizon}).`,
      options: null,
    };
  }
  const modelOptions = forecastUtils.parseJsonObject($("model-options-input").value, "backend options JSON");
  if (!modelOptions.ok) return { ok: false, error: modelOptions.error, options: null };
  const context = {
    mode: "range",
    startIndex: contextStart,
    endIndex: targetWindow.startIndex,
    originalLengths: Object.fromEntries(
      selected.map((series) => [String(series.id), series.values.length]),
    ),
  };
  const resolved = {
    quantiles: quantiles.values,
    context,
    contextStart,
    contextLength,
    minBreachC: minBreach.value,
    targetWindow,
    modelOptions: modelOptions.value,
    modelId: selectedModelId(),
  };
  if (!options.silent) setValidation("ready", "ok");
  return { ok: true, error: "", options: resolved };
}

function contextStartForTarget(options, forecastStart) {
  if (forecastStart <= 0) return 0;
  const mode = forecastUtils.normalizeContextMode(options.contextMode);
  if (mode === "full") return 0;
  if (mode === "tail") {
    const tail = forecastUtils.parsePositiveInteger(
      options.contextTail,
      "Context length",
      { max: forecastStart },
    );
    const tailLength = tail.ok && tail.value ? tail.value : defaultContextLengthForUsecase();
    return Math.max(0, forecastStart - tailLength);
  }
  const rawStart = Number(options.contextStart);
  if (Number.isInteger(rawStart)) return Math.max(0, Math.min(forecastStart - 1, rawStart));
  return Math.max(0, forecastStart - defaultContextLengthForUsecase());
}

function forecastOptionsForTarget(options, usecaseId = activeUsecase()?.id || "") {
  const range = selectedTargetRange();
  const forecastWindow = targetForecastWindowForUsecase(usecaseId, range);
  if (!range || !forecastWindow) return options;
  const contextStart = contextStartForTarget(options, forecastWindow.startIndex);
  return {
    ...options,
    horizon: forecastWindow.endIndex - forecastWindow.startIndex,
    contextMode: "range",
    contextStart,
    contextEnd: forecastWindow.startIndex,
  };
}

function disableBusyControls(disabled) {
  [
    "new-series-btn",
    "add-series-btn",
    "cancel-edit-btn",
    "editor-mode-text",
    "editor-mode-draw",
    "draw-scope-whole",
    "draw-scope-focus",
    "draw-length-input",
    "draw-min-input",
    "draw-max-input",
    "draw-span-start-input",
    "draw-span-end-input",
    "draw-apply-btn",
    "draw-smooth-btn",
    "draw-clear-btn",
    "paste-btn",
    "load-usecase-demo-btn",
    "run-usecase-btn",
    "clear-series-btn",
    "upload-btn",
    "horizon-input",
    "quantiles-input",
    "target-input",
    "context-mode-full",
    "context-mode-tail",
    "context-mode-range",
    "context-tail-input",
    "context-start-input",
    "context-end-input",
    "anomaly-context-size-input",
    "anomaly-margin-input",
    "clear-context-btn",
    "temperature-events-enabled",
    "add-temperature-event-btn",
    "clear-temperature-events-btn",
    "model-options-input",
  ].forEach((id) => {
    const node = $(id);
    if (node) node.disabled = disabled;
  });
}

async function refreshInfo() {
  state.info = await api("/api/info");
  state.models = (await api("/api/models")).models;
  render();
}

async function refreshUsecases() {
  const body = await api("/api/usecases");
  state.usecases = body.usecases || [];
  if (!state.activeUsecaseId && state.usecases.length) {
    state.activeUsecaseId = state.usecases[0].id;
  }
  render();
}

async function switchModel(modelId) {
  state.isSwitching = true;
  setSwitchStatus("loading...");
  renderModels();
  try {
    await api("/api/switch", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId }),
    });
    await refreshInfo();
    setSwitchStatus("");
  } catch (err) {
    setSwitchStatus(err.message, "err");
  } finally {
    state.isSwitching = false;
    render();
  }
}

async function runForecast() {
  state.isForecasting = true;
  setStatus("running...");
  disableBusyControls(true);
  updateForecastButton();
  try {
    const body = forecastUtils.buildForecastRequest(
      state.series,
      forecastOptionsForTarget(readForecastOptions()),
    );
    state.lastUsecaseResponse = null;
    state.lastResponse = await api("/api/forecast", {
      method: "POST",
      body: JSON.stringify(body),
    });
    setStatus("done", "ok");
  } catch (err) {
    setStatus(err.message, "err");
  } finally {
    state.isForecasting = false;
    disableBusyControls(false);
    render();
  }
}

async function runPrimaryAction() {
  if (isTemperatureAnomalyMode()) {
    await runSelectedUsecase({ llm: false });
    return;
  }
  await runForecast();
}

function handleUsecaseStreamEvent(event) {
  if (event.event === "stage") {
    state.usecaseLiveStage = event.message || "";
    setStatus(state.usecaseLiveStage);
    renderUsecaseControls();
    return;
  }
  if (event.event === "forecast_progress") {
    const current = Number(event.current);
    const total = Number(event.total);
    const percent = Number(event.percent);
    const progressText = event.message || (
      Number.isFinite(current) && Number.isFinite(total) && total > 0
        ? `이상 탐지 진행 중 ${current}/${total} · ${Number.isFinite(percent) ? percent : Math.round((current / total) * 100)}%`
        : "이상 탐지 진행 중"
    );
    state.usecaseLiveStage = progressText;
    setStatus(progressText);
    renderUsecaseControls();
    if (isTemperatureAnomalyMode()) return;
    renderUsecaseResult();
    return;
  }
  if (event.event === "forecast") {
    state.lastResponse = event.forecast || null;
    state.usecaseLiveStage = "Forecast ready";
    if (isTemperatureAnomalyMode()) {
      renderUsecaseControls();
      return;
    }
    render();
    return;
  }
  if (event.event === "usecase") {
    state.lastUsecaseResponse = event.response || null;
    state.lastResponse = state.lastUsecaseResponse
      ? state.lastUsecaseResponse.forecast || state.lastResponse
      : state.lastResponse;
    state.usecaseLiveDescription = "";
    state.usecaseLiveStage = "Usecase ready";
    if (state.lastUsecaseResponse?.usecase_id === "temperature_anomaly") {
      renderUsecaseStreamSnapshot();
      return;
    }
    render();
    return;
  }
  if (event.event === "ready") {
    // P15-M1: the occupancy frame starts streaming as length-K "step" chunks. Open an accumulator;
    // each "step" appends + re-renders the GROWING chart (the fresh render parks the cursor at the
    // live edge). NON-occupancy stream paths never emit "ready", so they are unaffected.
    state.occStream = {
      meta: {
        n_total: event.n_total,
        x0: event.x0,
        x1: event.x1,
        has_ts: event.has_ts,
        decode_mode: event.decode_mode,
      },
      acc: {},
      summary: null,
      rafPending: false,
    };
    state.usecaseLiveStage = "Streaming occupancy frame";
    setStatus(state.usecaseLiveStage);
    renderUsecaseControls();
    return;
  }
  if (event.event === "step") {
    const stream = state.occStream;
    if (!stream) return;  // a stray 'step' with no prior 'ready' -> no-op
    window.TSFMOccupancyUtils.appendStepChunk(stream.acc, event.columns || {});
    if (!stream.rafPending) {  // coalesce bursts: ONE render per animation frame, not one per chunk
      stream.rafPending = true;
      requestAnimationFrame(() => {
        const live = state.occStream;
        if (!live) return;        // 'done' cleared the stream before the frame fired
        live.rafPending = false;
        renderOccupancyStreaming();
      });
    }
    return;
  }
  if (event.event === "summary") {
    const stream = state.occStream;
    if (!stream) return;  // a stray 'summary' with no prior 'ready' -> no-op
    stream.summary = {
      label: event.label,
      confidence: event.confidence,
      metrics: event.metrics,
      events: event.events,
      decode_mode: event.decode_mode,
      text_description: event.text_description,
    };
    state.usecaseLiveStage = event.label || "Usecase ready";
    setStatus(state.usecaseLiveStage);
    renderUsecaseControls();
    return;
  }
  if (event.event === "llm_start") {
    state.usecaseStreamingLlm = true;
    state.usecaseLiveDescription = "";
    state.usecaseLiveStage = event.message || "Generating LLM description";
    setStatus(state.usecaseLiveStage);
    renderUsecaseControls();
    return;
  }
  if (event.event === "llm_delta") {
    state.usecaseStreamingLlm = true;
    state.usecaseLiveDescription += event.text || "";
    const description = $("usecase-description");
    if (description && state.lastUsecaseResponse) {
      const response = state.lastUsecaseResponse;
      const isOcc = response.usecase_id === "occupancy_classification";
      const liveText = state.usecaseLiveDescription || response.text_description;
      if (response.usecase_id === "temperature_anomaly") {
        const targets = [
          description,
          ...document.querySelectorAll(".temperature-narrative-description"),
        ];
        targets.forEach((target) => {
          renderUsecaseDescription(target, liveText);
          target.classList.add("streaming");
        });
        return;
      }
      const target = isOcc ? ($("occupancy-description") || description) : description;
      renderUsecaseDescription(target, liveText);
      target.className = `usecase-description ${isOcc ? "occupancy-description " : ""}streaming`.trim();
      if (isOcc) { target.hidden = false; description.hidden = true; }  // occupancy narrative is region-local
    } else {
      renderUsecaseResult();
    }
    return;
  }
  if (event.event === "llm_done") {
    state.usecaseStreamingLlm = false;
    state.usecaseLiveDescription = event.text_description || state.usecaseLiveDescription;
    state.usecaseLiveStage = "LLM description ready";
    renderUsecaseResult();
    return;
  }
  if (event.event === "done") {
    state.occStream = null;  // stop streaming FIRST so the authoritative full render below owns the chart
    state.lastUsecaseResponse = event.response || state.lastUsecaseResponse;
    state.lastResponse = state.lastUsecaseResponse
      ? state.lastUsecaseResponse.forecast || null
      : null;
    state.usecaseLiveStage = "";
    state.usecaseLiveDescription = "";
    state.usecaseStreamingLlm = false;
    setStatus("usecase done", "ok");
    if (state.lastUsecaseResponse?.usecase_id === "temperature_anomaly") {
      renderUsecaseStreamSnapshot();
      return;
    }
    render();
    return;
  }
  if (event.event === "error") {
    throw new Error(event.detail || "streaming usecase failed");
  }
}

async function runUsecaseWithStream(usecaseId, body, options = {}) {
  let basePath;
  let requestQuery = "";
  if (usecaseId === "temperature_anomaly") {
    basePath = "/api/usecases/temperature_anomaly/infer";
    requestQuery = options.llm === false ? "?llm=false" : "";
  } else if (usecaseId === "occupancy_classification") {
    basePath = "/api/usecases/occupancy_classification/infer";
  } else {
    basePath = `/api/usecases/${usecaseId}/run`;
  }
  const requestPath = `${basePath}${requestQuery}`;
  const streamPath = `${basePath}/stream${requestQuery}`;
  if (!window.ReadableStream || !window.TextDecoder) {
    state.lastUsecaseResponse = await api(requestPath, {
      method: "POST",
      body: JSON.stringify(body),
    });
    state.lastResponse = state.lastUsecaseResponse.forecast || null;
    return { llmTimedOut: false };
  }
  // P15-M3 + LLM idle-timeout: own an AbortController so starting a NEW run / switching decode-mode or
  // combo can ABORT the in-flight stream (via state.usecaseStreamAbort -> abortUsecaseStream()), AND so
  // an idle optional-LLM stream times out. Aborting closes the reader -> drops the socket -> the server's
  // is_disconnected() flips the cancel flag -> the LIVE per-step decode stops mid-flight. REPLAY is fast
  // + uncancellable server-side, so an abort there just discards the tail locally.
  const controller = window.AbortController ? new AbortController() : null;
  state.usecaseStreamAbort = controller;
  let llmTimedOut = false;
  let streamCompleted = false;
  let llmTimer = null;
  const clearLlmTimer = () => {
    if (llmTimer !== null) {
      window.clearTimeout(llmTimer);
      llmTimer = null;
    }
  };
  const armLlmTimer = () => {
    if (!controller) return;
    clearLlmTimer();
    llmTimer = window.setTimeout(() => {
      llmTimedOut = true;
      controller.abort();
    }, OPTIONAL_LLM_STREAM_IDLE_TIMEOUT_MS);
  };
  const streamOptions = {
    method: "POST",
    body: JSON.stringify(body),
  };
  if (controller) streamOptions.signal = controller.signal;
  try {
    await apiStream(streamPath, streamOptions, (event) => {
      if (event.event === "llm_start" || event.event === "llm_delta") {
        armLlmTimer();
      } else if (
        event.event === "llm_done"
        || event.event === "done"
        || event.event === "error"
      ) {
        clearLlmTimer();
      }
      if (event.event === "done") streamCompleted = true;
      handleUsecaseStreamEvent(event);
    });
  } catch (err) {
    if (llmTimedOut && state.lastUsecaseResponse) {
      state.usecaseStreamingLlm = false;
      state.usecaseLiveStage = "";
      state.usecaseLiveDescription = "";
      setStatus("usecase done · LLM timeout", "warn");
      renderUsecaseResult();
      return { llmTimedOut: true };
    }
    throw err;
  } finally {
    clearLlmTimer();
    // Clear our abort registration only if WE are still the active controller (a newer run may have
    // swapped it in already).
    if (state.usecaseStreamAbort === controller) state.usecaseStreamAbort = null;
  }
  return { llmTimedOut, streamCompleted };
}

// Abort any in-flight usecase stream (a new run, a decode-mode change, or a combo change starts a
// fresh stream and must not leave the previous server decode running). Safe to call when idle.
function abortUsecaseStream() {
  const controller = state.usecaseStreamAbort;
  state.usecaseStreamAbort = null;
  if (controller) {
    try { controller.abort(); } catch (_err) { /* AbortController.abort never throws in practice */ }
  }
}

function selectedTemperatureTargetSeries() {
  const selected = selectedSeries();
  return selected.find((series) => /temperature_living/i.test(series.name || ""))
    || selected.find((series) => /temp|temperature|ambient/i.test(`${series.name || ""} ${series.id || ""}`))
    || selected[0]
    || null;
}

function quantileDetectionConfig(quantiles, minBreachC = TEMPERATURE_ANOMALY_DEFAULT_MARGIN_C) {
  const sorted = (quantiles || [])
    .map((value) => Number(value))
    .filter((value) => Number.isFinite(value) && value > 0 && value < 1)
    .sort((a, b) => a - b);
  if (sorted.length < 2) return null;
  return {
    method: "sliding_context_quantile_band",
    low_quantile: sorted[0],
    high_quantile: sorted[sorted.length - 1],
    actual_source: "target_range_holdout",
    min_breach_c: minBreachC,
  };
}

function buildTemperatureAnomalyUsecaseRequest(options) {
  const targetWindow = options.targetWindow;
  const target = selectedTemperatureTargetSeries();
  if (!target || !Array.isArray(target.values)) {
    throw new Error("Select a temperature series for anomaly detection.");
  }
  const start = targetWindow.startIndex;
  const end = Math.min(target.values.length, targetWindow.endIndex);
  if (end <= start) throw new Error("Select a non-empty anomaly target range.");
  const modelOptions = { ...(options.modelOptions || {}) };
  const existingContext = modelOptions.temperature_context
    && typeof modelOptions.temperature_context === "object"
    && !Array.isArray(modelOptions.temperature_context)
    ? modelOptions.temperature_context
    : {};
  delete modelOptions.temperature_context;
  const temperatureContext = {
    ...existingContext,
  };
  const detection = quantileDetectionConfig(options.quantiles, options.minBreachC);
  if (detection) temperatureContext.detection = detection;
  return forecastUtils.buildTemperatureAnomalyUsecaseRequest(selectedSeries(), {
    ...options,
    targetStartIndex: start,
    targetEndIndex: end,
    targetSeriesId: String(target.id),
    targetSeriesName: target.name || "",
    quantiles: options.quantiles,
    minBreachC: options.minBreachC,
    temperatureContext,
    modelOptions,
  });
}

function temperatureEventsVisible() {
  return isTemperatureAnomalyMode();
}

function isTemperatureAnomalyMode() {
  return state.activeUsecaseId === "temperature_anomaly" || activeUsecase()?.id === "temperature_anomaly";
}

function updateTemperatureEventControls() {
  const panel = $("temperature-events-control");
  if (!panel) return;
  const visible = temperatureEventsVisible();
  panel.hidden = !visible;
  if (!visible) return;
  const enabled = $("temperature-events-enabled").checked;
  $("temperature-events-list").hidden = !enabled;
  $("temperature-events-actions").hidden = !enabled;
  panel.querySelectorAll("input, button").forEach((node) => {
    node.disabled = isBusy();
  });
  updateTemperatureEventSummary();
}

function updateTemperatureEventSummary() {
  const summary = $("temperature-events-summary");
  if (!summary) return;
  if (!$("temperature-events-enabled").checked) {
    summary.textContent = "off";
    return;
  }
  const count = readTemperatureEventRows().length;
  summary.textContent = count ? `${count}개` : "0개";
}

function syncTemperatureEventControlsFromModelOptions(options = {}) {
  if (!temperatureEventsVisible()) {
    updateTemperatureEventControls();
    return;
  }
  const parsed = parseModelOptionsText();
  if (!parsed.ok) {
    if (!options.preserveOnInvalid) {
      $("temperature-events-enabled").checked = false;
      renderTemperatureEventRows([]);
    }
    updateTemperatureEventControls();
    return;
  }
  const context = parsed.value.temperature_context;
  const events = context && typeof context === "object" && !Array.isArray(context)
    && Array.isArray(context.events)
    ? context.events
    : [];
  $("temperature-events-enabled").checked = events.length > 0;
  renderTemperatureEventRows(events);
  updateTemperatureEventControls();
}

function parseModelOptionsText() {
  const text = $("model-options-input").value.trim();
  if (!text) return { ok: true, value: {} };
  try {
    const value = JSON.parse(text);
    if (!value || typeof value !== "object" || Array.isArray(value)) {
      return { ok: false, value: {} };
    }
    return { ok: true, value };
  } catch (_err) {
    return { ok: false, value: {} };
  }
}

function syncModelOptionsFromTemperatureEvents() {
  if (!temperatureEventsVisible()) return;
  const parsed = parseModelOptionsText();
  const modelOptions = parsed.ok ? parsed.value : {};
  const existingContext = modelOptions.temperature_context;
  const temperatureContext = existingContext
    && typeof existingContext === "object"
    && !Array.isArray(existingContext)
    ? { ...existingContext }
    : {};
  if ($("temperature-events-enabled").checked) {
    const events = readTemperatureEventRows();
    if (events.length) {
      temperatureContext.events = events;
    } else {
      delete temperatureContext.events;
    }
  } else {
    delete temperatureContext.events;
  }
  modelOptions.temperature_context = temperatureContext;
  $("model-options-input").value = JSON.stringify(modelOptions, null, 2);
  updateTemperatureEventControls();
  refreshAfterControlChange();
}

function renderTemperatureEventRows(events) {
  const list = $("temperature-events-list");
  if (!list) return;
  list.innerHTML = "";
  events.forEach((event) => {
    list.appendChild(createTemperatureEventRow(event));
  });
}

function createTemperatureEventRow(event = {}) {
  const row = document.createElement("div");
  row.className = "temperature-event-row";
  row.dataset.originalEvent = JSON.stringify(event || {});
  const text = temperatureEventDisplayText(event);
  row.append(
    temperatureEventField("이벤트 내용", "event", text),
    temperatureEventField("시간", "timestamp", datetimeLocalValue(event.timestamp), {
      type: "datetime-local",
      step: "60",
    }),
  );
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "temperature-event-remove";
  remove.textContent = "삭제";
  remove.addEventListener("click", () => {
    row.remove();
    syncModelOptionsFromTemperatureEvents();
  });
  row.appendChild(remove);
  return row;
}

function temperatureEventDisplayText(event = {}) {
  const explicit = String(event.event || "").trim();
  if (explicit) return explicit;
  const label = String(event.label || "").trim();
  const description = String(event.description || "").trim();
  if (description && label && description.includes(label)) return description;
  if (description && !label.includes(description)) return `${label} ${description}`.trim();
  return label;
}

function temperatureEventField(labelText, field, value, options = {}) {
  const label = document.createElement("label");
  if (options.className) label.className = options.className;
  label.textContent = labelText;
  const input = document.createElement("input");
  input.dataset.field = field;
  input.value = value || "";
  input.type = options.type || "text";
  if (options.list) input.setAttribute("list", options.list);
  if (options.step) input.step = options.step;
  input.addEventListener("input", syncModelOptionsFromTemperatureEvents);
  label.appendChild(input);
  return label;
}

function readTemperatureEventRows() {
  return Array.from(document.querySelectorAll(".temperature-event-row"))
    .map((row) => {
      const eventText = temperatureEventRowValue(row, "event");
      const timestamp = normalizeEventTimestamp(temperatureEventRowValue(row, "timestamp"));
      if (!eventText) return null;
      const original = parseTemperatureEventRowOriginal(row);
      return {
        ...original,
        type: original.type || "context_event",
        event: eventText,
        label: eventText,
        ...(timestamp ? { timestamp } : {}),
      };
    })
    .filter(Boolean);
}

function parseTemperatureEventRowOriginal(row) {
  try {
    const value = JSON.parse(row.dataset.originalEvent || "{}");
    return value && typeof value === "object" && !Array.isArray(value) ? value : {};
  } catch (_err) {
    return {};
  }
}

function temperatureEventRowValue(row, field) {
  const input = row.querySelector(`[data-field="${field}"]`);
  return input ? input.value.trim() : "";
}

function normalizeEventTimestamp(value) {
  const text = String(value || "").trim();
  if (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$/.test(text)) return `${text}:00`;
  return text;
}

function datetimeLocalValue(value) {
  const text = String(value || "");
  const match = /^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2})/.exec(text);
  return match ? match[1] : "";
}

function addTemperatureEventRow(event = null) {
  const nextEvent = event || {
    type: "context_event",
    timestamp: defaultTemperatureEventTimestamp(),
  };
  $("temperature-events-list").appendChild(createTemperatureEventRow(nextEvent));
  $("temperature-events-enabled").checked = true;
  syncModelOptionsFromTemperatureEvents();
}

function defaultTemperatureInputEvent() {
  return {
    type: "context_event",
    event: "거실 창문 열림",
    label: "거실 창문 열림",
    timestamp: defaultTemperatureEventTimestamp(),
  };
}

function defaultTemperatureEventTimestamp() {
  const target = selectedTemperatureTargetSeries();
  if (!target || !Array.isArray(target.timestamps)) return "";
  const forecastWindow = targetForecastWindowForUsecase("temperature_anomaly");
  const index = forecastWindow ? forecastWindow.startIndex : null;
  if (!Number.isInteger(index) || index < 0 || index >= target.timestamps.length) return "";
  return target.timestamps[index];
}

function selectedPowerTargetSeries() {
  const selected = selectedSeries();
  return selected.find((series) => /daily_kwh|kwh|power|energy/i.test(`${series.name || ""} ${series.id || ""}`))
    || selected[0]
    || null;
}

function daysInCalendarMonth(year, month) {
  return new Date(Date.UTC(year, month, 0)).getUTCDate();
}

function withPowerRangeTariffPeriod(usecaseId, body) {
  if (usecaseId !== "power_tax_forecast") return body;
  const context = body.context || {};
  if (context.mode !== "range" || context.end_index == null) return body;
  const target = selectedPowerTargetSeries();
  if (
    !target
    || !Array.isArray(target.timestamps)
    || target.timestamps.length !== target.values.length
  ) {
    return body;
  }
  const endIndex = Number(context.end_index);
  if (!Number.isInteger(endIndex) || endIndex <= 0 || endIndex > target.timestamps.length) {
    return body;
  }
  const parts = datePartsFromTimestamp(target.timestamps[endIndex - 1]);
  if (!parts) return body;
  const modelOptions = { ...(body.model_options || {}) };
  const existingTariff = modelOptions.tariff
    && typeof modelOptions.tariff === "object"
    && !Array.isArray(modelOptions.tariff)
    ? modelOptions.tariff
    : {};
  return {
    ...body,
    model_options: {
      ...modelOptions,
      tariff: {
        ...existingTariff,
        year: parts.year,
        month: parts.month,
        current_day: parts.day,
        days_in_month: daysInCalendarMonth(parts.year, parts.month),
      },
    },
  };
}

function occupancyState() {
  if (!state.occupancy) {
    state.occupancy = {
      decodeMode: "door_reset", sensorTypeIds: null, showSensors: true, sensorCache: null,
      sensorPanelOpen: false, timelineOpen: false,
      showGroundTruth: true,
    };
  }
  return state.occupancy;
}

function buildOccupancyUsecaseRequest() {
  const occ = occupancyState();
  return {
    decode_mode: occ.decodeMode,
    sensor_type_ids: occ.sensorTypeIds,
    house_id: "house_0000",
    model_options: {
      occupancy: { decode_mode: occ.decodeMode, sensor_type_ids: occ.sensorTypeIds },
    },
  };
}

async function runSelectedUsecase(options = {}) {
  const usecase = activeUsecase();
  if (!usecase) {
    setStatus("No usecase selected.", "err");
    return;
  }
  // P15-M3: a new run (incl. a decode-mode / sensor-combo switch, which re-enters here) must ABORT
  // any stream still in flight -> the server sees the disconnect and stops the previous LIVE decode.
  abortUsecaseStream();
  // P15-M3: a run token so an aborted PREVIOUS run (whose await rejects after we already started this
  // one) cannot clobber the newer run's shared state in its catch/finally below.
  const myRun = (state.usecaseRunToken = (state.usecaseRunToken || 0) + 1);
  state.isRunningUsecase = true;
  state.usecaseLiveStage = "Starting usecase";
  state.usecaseLiveDescription = "";
  state.usecaseStreamingLlm = false;
  setStatus(state.usecaseLiveStage);
  disableBusyControls(true);
  updateForecastButton();
  renderUsecaseControls();
  try {
    let body;
    if (usecase.id === "occupancy_classification") {
      body = buildOccupancyUsecaseRequest();
    } else if (usecase.id === "temperature_anomaly") {
      body = buildTemperatureAnomalyUsecaseRequest(readUsecaseOptions());
    } else {
      body = withPowerRangeTariffPeriod(
        usecase.id,
        forecastUtils.buildForecastRequest(
          state.series,
          forecastOptionsForTarget(readForecastOptions(), usecase.id),
        ),
      );
    }
    state.lastUsecaseResponse = null;
    state.lastResponse = null;
    state.occStream = null;  // P15-M1: drop any stale stream from a prior run before this one starts
    const streamResult = await runUsecaseWithStream(usecase.id, body, {
      llm: options.llm !== false,
    });
    if (state.lastUsecaseResponse) {
      setStatus(
        streamResult?.llmTimedOut ? "usecase done · LLM timeout" : "usecase done",
        streamResult?.llmTimedOut ? "warn" : "ok",
      );
    }
  } catch (err) {
    // A newer run superseded this one (we aborted it) -> swallow its rejection; the active run owns state.
    if (state.usecaseRunToken === myRun) {
      state.usecaseStreamingLlm = false;
      setStatus(err.message, "err");
    }
  } finally {
    // Only the CURRENT run cleans up; a stale run must not clobber the newer run's isRunningUsecase/occStream.
    if (state.usecaseRunToken === myRun) {
      state.isRunningUsecase = false;
      disableBusyControls(false);
      state.usecaseLiveStage = "";
      state.usecaseLiveDescription = "";
      state.usecaseStreamingLlm = false;
      // P15-M1: ALWAYS clear the streaming accumulator (error/disconnect after `ready` would otherwise
      // leave occStream set -> renderUsecaseResult keeps the app "occupancy-active" with a stale partial UI).
      state.occStream = null;
      render();
    }
  }
}

function addFromText() {
  const parsed = forecastUtils.parseSeriesValues($("values-input").value);
  if (!parsed.ok) {
    setStatus(parsed.error, "err");
    return;
  }
  const editing = state.editingSeriesId == null
    ? null
    : state.series.find((series) => series.id === state.editingSeriesId);
  if (editing) {
    editing.name = $("series-name").value.trim() || editing.name;
    editing.timestamps = editing.timestamps && editing.timestamps.length === parsed.values.length
      ? editing.timestamps
      : null;
    editing.values = parsed.values;
    state.editingSeriesId = null;
    state.isEditorOpen = false;
    clearRunResults();
    clampRangeContextToSelectedLength();
    clearSeriesForm();
    setStatus("series updated", "ok");
    render();
    return;
  }
  state.isEditorOpen = false;
  addSeries($("series-name").value.trim(), parsed.values);
  $("values-input").value = "";
  $("series-name").value = "";
  setStatus("");
}

function chronos2MultiseriesDemo() {
  const length = 96;
  return Array.from({ length }, (_item, index) => {
    const weekly = Math.sin((2 * Math.PI * index) / 7);
    const weeklyLag = Math.sin((2 * Math.PI * (index - 2)) / 7);
    const slow = Math.sin((2 * Math.PI * index) / 48);
    const eventLift = index >= 58 && index <= 70 ? 7.5 : 0;
    const demand = 120 + index * 0.18 + weekly * 9 + slow * 4 + eventLift;
    const traffic = 74 + index * 0.11 + weeklyLag * 6 + slow * 3 + eventLift * 0.45;
    const temperature = 18 + slow * 8 - weekly * 1.6 + Math.max(0, index - 72) * 0.05;
    return { demand, traffic, temperature };
  });
}

function parseRealPowerDemoRows() {
  const timestamps = [];
  const values = [];
  REAL_POWER_DEMO_ROWS.trim().split(/\n+/).forEach((line) => {
    const [timestamp, rawValue] = line.split(",");
    const value = Number(rawValue);
    if (!timestamp || !Number.isFinite(value)) return;
    timestamps.push(timestamp);
    values.push(value);
  });
  return { timestamps, values };
}

function realPowerDemoDefinition() {
  const parsed = parseRealPowerDemoRows();
  return {
    name: "daily_kwh_kepco_personal_202604",
    values: parsed.values,
    timestamps: parsed.timestamps,
  };
}

function demoDefinitions(mode) {
  if (mode === "chronos2_multiseries") {
    const rows = chronos2MultiseriesDemo();
    return [
      {
        name: "retail_demand",
        values: rows.map((row) => Number(row.demand.toFixed(4))),
      },
      {
        name: "site_traffic",
        values: rows.map((row) => Number(row.traffic.toFixed(4))),
      },
      {
        name: "ambient_temperature",
        values: rows.map((row) => Number(row.temperature.toFixed(4))),
      },
    ];
  }
  if (mode === "power_real") {
    return [realPowerDemoDefinition()];
  }
  return [{
    name: "demo_wave",
    values: Array.from({ length: 72 }, (_item, index) => {
      const trend = index * 0.08;
      const seasonal = Math.sin(index / 4) * 2.4;
      return Number((20 + trend + seasonal).toFixed(4));
    }),
  }];
}

function activeUsecase() {
  return state.usecases.find((item) => item.id === state.activeUsecaseId) || null;
}

function activateUsecase(usecaseId, options = {}) {
  if (!usecaseId) return;
  state.temperatureDemoLoadToken += 1;
  state.activeUsecaseId = usecaseId;
  state.lastUsecaseResponse = null;
  if (options.loadDemo) {
    loadUsecaseDemo();
    return;
  }
  enforceTemperatureAnomalySingleSelection();
  syncTemperatureEventControlsFromModelOptions();
  render();
}

function occupancyDemoDefinitions() {
  const length = 72;
  return [
    {
      name: "plug_load_kw",
      values: Array.from({ length }, (_item, index) => {
        const hour = index % 24;
        const occupied = hour >= 8 && hour <= 20;
        const base = occupied ? 2.6 : 0.55;
        const variation = Math.sin(index / 3) * (occupied ? 0.4 : 0.12);
        const lateLift = index >= 62 ? 1.0 : 0;
        return Number((base + variation + lateLift).toFixed(3));
      }),
    },
    {
      name: "co2_ppm",
      values: Array.from({ length }, (_item, index) => {
        const hour = index % 24;
        const occupied = hour >= 8 && hour <= 20;
        const base = occupied ? 735 : 455;
        const drift = Math.max(0, index - 58) * 8;
        return Number((base + Math.sin(index / 4) * 26 + drift).toFixed(2));
      }),
    },
    {
      name: "wifi_clients",
      values: Array.from({ length }, (_item, index) => {
        const hour = index % 24;
        const occupied = hour >= 8 && hour <= 20;
        const lateLift = index >= 62 ? 5 : 0;
        return Number((occupied ? 14 + Math.sin(index / 5) * 3 + lateLift : 2).toFixed(2));
      }),
    },
  ];
}

function powerDemoDefinitions() {
  return [realPowerDemoDefinition()];
}

function temperatureDemoDefinitions() {
  return [
    {
      name: "temperature_living",
      values: SYNTHETIC_TEMPERATURE_DEMO.living,
      timestamps: SYNTHETIC_TEMPERATURE_DEMO.timestamps,
    },
  ];
}

async function loadOccupancyTemperature1DemoSeries() {
  if (!isTemperatureAnomalyMode()) return;
  const token = ++state.temperatureDemoLoadToken;
  try {
    const body = await api(OCCUPANCY_SENSORS_ENDPOINT);
    if (!isTemperatureAnomalyMode() || token !== state.temperatureDemoLoadToken) return;
    const definition = occupancyTemperatureSeriesFromSensors(body);
    if (!definition) throw new Error("temperature_1 sensor data is unavailable.");
    upsertUsecaseDemoSeries(definition);
  } catch (err) {
    if (isTemperatureAnomalyMode() && token === state.temperatureDemoLoadToken) {
      setStatus(`temperature_1 데이터를 불러오지 못했습니다: ${err.message}`, "warn");
    }
  }
}

function temperatureDemoModelOptions() {
  const context = JSON.parse(JSON.stringify(SYNTHETIC_TEMPERATURE_DEMO.context));
  return { temperature_context: context };
}

function usecaseDemoConfig(usecaseId) {
  if (usecaseId === "occupancy_classification") {
    return {
      horizon: 6,
      series: occupancyDemoDefinitions(),
    };
  }
  if (usecaseId === "power_tax_forecast") {
    return {
      horizon: POWER_DEMO_HORIZON,
      quantiles: POWER_DEMO_QUANTILES,
      contextMode: "range",
      contextStart: POWER_DEMO_CONTEXT_START,
      contextEnd: POWER_DEMO_CONTEXT_END,
      targetStart: POWER_DEMO_TARGET_START,
      targetEnd: POWER_DEMO_TARGET_END,
      modelOptions: {
        tariff: {
          voltage: "low",
          year: 2025,
          month: 11,
          current_day: 16,
          days_in_month: 30,
          climate_rate_krw_per_kwh: 9,
          fuel_adjustment_rate_krw_per_kwh: 5,
        },
      },
      series: powerDemoDefinitions(),
    };
  }
  if (usecaseId === "temperature_anomaly") {
    return {
      horizon: SYNTHETIC_TEMPERATURE_DEMO.living.length - TEMPERATURE_DEMO_CONTEXT_END,
      quantiles: [0.01, 0.5, 0.99],
      contextMode: "range",
      contextStart: TEMPERATURE_DEMO_CONTEXT_START,
      contextEnd: TEMPERATURE_DEMO_CONTEXT_END,
      contextSize: TEMPERATURE_DEMO_CONTEXT_END - TEMPERATURE_DEMO_CONTEXT_START,
      targetStart: TEMPERATURE_DEMO_TARGET_START,
      targetEnd: SYNTHETIC_TEMPERATURE_DEMO.living.length,
      modelOptions: temperatureDemoModelOptions(),
      series: temperatureDemoDefinitions(),
    };
  }
  return {
    horizon: 6,
    series: demoDefinitions("wave"),
  };
}

function loadUsecaseDemo() {
  const usecase = activeUsecase();
  const demo = usecaseDemoConfig(usecase ? usecase.id : "");
  state.series = demo.series.map((definition) => ({
    id: state.nextSeriesId++,
    name: definition.name,
    values: definition.values,
    timestamps: definition.timestamps || null,
    enabled: definition.enabled !== false,
    sourceId: definition.sourceId || null,
  }));
  enforceTemperatureAnomalySingleSelection();
  clearRunResults();
  state.editingSeriesId = null;
  state.isEditorOpen = false;
  state.editorMode = "text";
  state.powerIntervalBand = POWER_INTERVAL_DEFAULT_BAND;
  $("horizon-input").value = String(demo.horizon);
  state.horizonTouched = false;
  if (demo.quantiles) {
    setQuantilePreset(demo.quantiles);
    state.quantilesTouched = false;
  }
  $("model-options-input").value = demo.modelOptions
    ? JSON.stringify(demo.modelOptions, null, 2)
    : "";
  syncTemperatureEventControlsFromModelOptions();
  $("target-input").value = "value";
  $("context-tail-input").value = demo.contextTail == null ? "" : String(demo.contextTail);
  $("context-start-input").value = demo.contextStart == null ? "" : String(demo.contextStart);
  $("context-end-input").value = demo.contextEnd == null ? "" : String(demo.contextEnd);
  $("anomaly-context-size-input").value = demo.contextSize == null ? "" : String(demo.contextSize);
  state.anomalyContextSizeTouched = false;
  $("anomaly-margin-input").value = demo.minBreachC == null
    ? String(TEMPERATURE_ANOMALY_DEFAULT_MARGIN_C)
    : String(demo.minBreachC);
  setContextMode(demo.contextMode || "full");
  if (demo.targetStart != null && demo.targetEnd != null) {
    setTargetRange(
      { startIndex: demo.targetStart, endIndex: demo.targetEnd },
      { applyContext: false, forceHorizon: true, usecaseId: usecase ? usecase.id : "" },
    );
  } else {
    clearTargetRange();
  }
  clearSeriesForm();
  clampRangeContextToSelectedLength();
  clampTargetRangeToSelectedLength();
  setStatus("");
  render();
  if (usecase?.id === "temperature_anomaly") {
    void loadOccupancyTemperature1DemoSeries();
  }
}

function initialDemoMode() {
  return state.info && state.info.defaults && state.info.defaults.initial_demo
    ? state.info.defaults.initial_demo
    : "wave";
}

function loadConfiguredDemo() {
  const definitions = demoDefinitions(initialDemoMode());
  state.series = definitions.map((definition) => ({
    id: state.nextSeriesId++,
    name: definition.name,
    values: definition.values,
    timestamps: definition.timestamps || null,
    enabled: true,
  }));
  clearTargetRange();
  clearRunResults();
  state.editingSeriesId = null;
  state.isEditorOpen = false;
  state.editorMode = "text";
  state.horizonTouched = false;
  clearSeriesForm();
  clampRangeContextToSelectedLength();
  setStatus("");
  render();
}

async function pasteValues() {
  let text = "";
  try {
    if (navigator.clipboard && navigator.clipboard.readText) {
      text = await navigator.clipboard.readText();
    }
  } catch (_err) {
    text = "";
  }
  if (!text) {
    text = window.prompt("Paste numeric values") || "";
  }
  if (!text.trim()) return;
  $("values-input").value = text;
  addFromText();
}

async function uploadFile(file) {
  const form = new FormData();
  form.append("file", file);
  const resp = await fetch("/api/parse-file", { method: "POST", body: form });
  if (!resp.ok) {
    let detail = resp.statusText;
    try {
      detail = (await resp.json()).detail || detail;
    } catch (_err) {}
    throw new Error(detail);
  }
  const body = await resp.json();
  body.series.forEach((item) => addSeries(item.name, item.values, item.timestamps));
}

async function uploadFiles(files) {
  if (!files.length) return;
  state.isUploading = true;
  disableBusyControls(true);
  setStatus("uploading...");
  updateForecastButton();
  try {
    for (const file of files) {
      await uploadFile(file);
    }
    state.editingSeriesId = null;
    state.isEditorOpen = false;
    state.editorMode = "text";
    clearSeriesForm();
    setStatus(`uploaded ${files.length} file(s)`, "ok");
  } catch (err) {
    setStatus(err.message, "err");
  } finally {
    state.isUploading = false;
    disableBusyControls(false);
    render();
  }
}

function refreshAfterControlChange() {
  updateContextControls();
  syncTargetRangeToContextChange();
  clampTargetRangeToSelectedLength();
  updateForecastButton();
  renderInputChart();
}

function wireContextControls() {
  document.querySelectorAll(".context-mode-input").forEach((input) => {
    input.addEventListener("change", () => {
      applyContextDefaultsForMode();
      refreshAfterControlChange();
    });
  });
  [
    "context-tail-input",
    "context-start-input",
    "context-end-input",
    "anomaly-margin-input",
    "quantiles-input",
    "target-input",
  ].forEach((id) => {
    $(id).addEventListener("input", refreshAfterControlChange);
  });
  $("anomaly-context-size-input").addEventListener("input", () => {
    state.anomalyContextSizeTouched = true;
    refreshAfterControlChange();
  });
  $("model-options-input").addEventListener("input", () => {
    syncTemperatureEventControlsFromModelOptions({ preserveOnInvalid: true });
    refreshAfterControlChange();
  });
  $("temperature-events-enabled").addEventListener("change", () => {
    if ($("temperature-events-enabled").checked && !readTemperatureEventRows().length) {
      renderTemperatureEventRows([defaultTemperatureInputEvent()]);
    }
    syncModelOptionsFromTemperatureEvents();
  });
  $("add-temperature-event-btn").addEventListener("click", () => addTemperatureEventRow());
  $("clear-temperature-events-btn").addEventListener("click", () => {
    $("temperature-events-enabled").checked = false;
    renderTemperatureEventRows([]);
    syncModelOptionsFromTemperatureEvents();
  });
  $("horizon-input").addEventListener("input", () => {
    state.horizonTouched = true;
    refreshAfterControlChange();
  });
  $("quantiles-input").addEventListener("change", () => {
    state.quantilesTouched = true;
    refreshAfterControlChange();
  });
  $("clear-context-btn").addEventListener("click", () => {
    $("context-tail-input").value = "";
    $("context-start-input").value = "";
    $("context-end-input").value = "";
    $("anomaly-context-size-input").value = "";
    state.anomalyContextSizeTouched = false;
    setContextMode("full");
    refreshAfterControlChange();
  });
}

function wireDrawControls() {
  document.querySelectorAll(".editor-mode-input").forEach((input) => {
    input.addEventListener("change", () => {
      if (input.checked) switchEditorMode(input.value);
    });
  });
  document.querySelectorAll(".draw-scope-input").forEach((input) => {
    input.addEventListener("change", () => {
      if (!input.checked) return;
      state.drawScope = input.value === "focus" ? "focus" : "whole";
      if (state.drawScope === "focus") {
        clampFocusSpan(currentTextValues(), { forceDefault: !state.focusSpanReady });
      }
      syncDrawFromText();
    });
  });
  $("values-input").addEventListener("input", () => {
    updateEditorDraftStatus();
  });
  ["draw-length-input", "draw-min-input", "draw-max-input"].forEach((id) => {
    $(id).addEventListener("input", () => {
      if (state.drawPoints.length) {
        applyDrawToText({ normalize: false });
      } else {
        renderDrawEditor();
      }
    });
  });
  $("draw-apply-btn").addEventListener("click", () => applyDrawToText());
  $("draw-smooth-btn").addEventListener("click", smoothEditorValues);
  $("draw-clear-btn").addEventListener("click", clearDrawSketch);
  ["draw-span-start-input", "draw-span-end-input"].forEach((id) => {
    $(id).addEventListener("input", () => {
      setFocusSpanIndexes(
        Number($("draw-span-start-input").value),
        Number($("draw-span-end-input").value),
        { sync: true },
      );
    });
  });

  const canvas = $("draw-canvas");
  canvas.addEventListener("pointerdown", (event) => {
    if (!beginDrawStroke(event, event.pointerId)) return;
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!moveDrawStroke(event, event.pointerId) && event.buttons === 1) {
      beginDrawStroke(event, event.pointerId);
    }
  });
  ["pointerup", "pointercancel"].forEach((eventName) => {
    canvas.addEventListener(eventName, (event) => {
      if (state.drawPointerId !== event.pointerId) return;
      if (canvas.hasPointerCapture(event.pointerId)) {
        canvas.releasePointerCapture(event.pointerId);
      }
      finishDrawStroke(event, event.pointerId, eventName === "pointerup");
    });
  });
  canvas.addEventListener("mousedown", (event) => {
    beginDrawStroke(event, "mouse");
  });
  window.addEventListener("mousemove", (event) => {
    if (
      !moveDrawStroke(event, "mouse") &&
      event.buttons === 1 &&
      eventIsInsideElement(event, "draw-canvas")
    ) {
      beginDrawStroke(event, "mouse");
    }
  }, true);
  window.addEventListener("mouseup", (event) => {
    finishDrawStroke(event, "mouse");
  }, true);

  const overview = $("draw-overview-canvas");
  overview.addEventListener("pointerdown", (event) => {
    if (!beginFocusBrush(event, event.pointerId)) return;
    overview.setPointerCapture(event.pointerId);
  });
  overview.addEventListener("pointermove", (event) => {
    if (!moveFocusBrush(event, event.pointerId) && event.buttons === 1) {
      beginFocusBrush(event, event.pointerId);
    }
  });
  ["pointerup", "pointercancel"].forEach((eventName) => {
    overview.addEventListener(eventName, (event) => {
      if (!state.focusBrushDrag || state.focusBrushDrag.pointerId !== event.pointerId) return;
      if (overview.hasPointerCapture(event.pointerId)) {
        overview.releasePointerCapture(event.pointerId);
      }
      finishFocusBrush(event, event.pointerId);
    });
  });
  overview.addEventListener("mousedown", (event) => {
    beginFocusBrush(event, "mouse");
  });
  window.addEventListener("mousemove", (event) => {
    if (
      !moveFocusBrush(event, "mouse") &&
      event.buttons === 1 &&
      eventIsInsideElement(event, "draw-overview-canvas")
    ) {
      beginFocusBrush(event, "mouse");
    }
  }, true);
  window.addEventListener("mouseup", (event) => {
    finishFocusBrush(event, "mouse");
  }, true);
}

function wireControls() {
  $("new-series-btn").addEventListener("click", openSeriesEditor);
  $("add-series-btn").addEventListener("click", addFromText);
  $("cancel-edit-btn").addEventListener("click", cancelSeriesEdit);
  $("paste-btn").addEventListener("click", () => pasteValues());
  $("load-usecase-demo-btn").addEventListener("click", loadUsecaseDemo);
  $("run-usecase-btn").addEventListener("click", runSelectedUsecase);
  $("clear-series-btn").addEventListener("click", clearSeries);
  $("upload-btn").addEventListener("click", () => $("file-input").click());
  $("file-input").addEventListener("change", async () => {
    const files = Array.from($("file-input").files || []);
    await uploadFiles(files);
    $("file-input").value = "";
  });
  $("forecast-btn").addEventListener("click", runPrimaryAction);
  if ($("occupancy-timeline-toggle")) {
    $("occupancy-timeline-toggle").addEventListener("click", () => {
      const open = !occupancyState().timelineOpen;
      occupancyState().timelineOpen = open;
      const chartEl = $("occupancy-chart");
      if (chartEl) chartEl.hidden = !open;
      syncTimelineToggle();
      if (open) resizeOccupancyCharts();   // size + re-pin the chart now that it is visible
    });
  }
  $("copy-json-btn").addEventListener("click", async () => {
    const payload = currentJsonPayload();
    if (!payload) return;
    await navigator.clipboard.writeText(JSON.stringify(payload, null, 2));
    setStatus("copied", "ok");
  });
  $("model-select").addEventListener("change", (event) => {
    if (event.target.value) switchModel(event.target.value);
  });
  wireContextControls();
  wireDrawControls();
  const dropZone = $("drop-zone");
  ["dragenter", "dragover"].forEach((eventName) => {
    dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropZone.classList.add("dragging");
    });
  });
  ["dragleave", "drop"].forEach((eventName) => {
    dropZone.addEventListener(eventName, () => dropZone.classList.remove("dragging"));
  });
  dropZone.addEventListener("drop", async (event) => {
    event.preventDefault();
    await uploadFiles(Array.from(event.dataTransfer.files || []));
  });
}

async function init() {
  wireThemeControls();
  wireControls();
  await refreshUsecases();
  await refreshInfo();
  loadConfiguredDemo();
  render();
}

init().catch((err) => {
  setStatus(err.message, "err");
  render();
});
