const assert = require("node:assert/strict");
const test = require("node:test");

const utils = require("../src/tsfm_playground/static/forecast_utils.js");

test("parseSeriesValues accepts comma and whitespace separated values", () => {
  const parsed = utils.parseSeriesValues("1, 2 3\n4");
  assert.equal(parsed.ok, true);
  assert.deepEqual(parsed.values, [1, 2, 3, 4]);
});

test("resampleDrawnSeries converts normalized sketch points to values", () => {
  const sampled = utils.resampleDrawnSeries(
    [
      { x: 0, y: 1 },
      { x: 0.5, y: 0 },
      { x: 1, y: 0.5 },
    ],
    { length: 5, minValue: 0, maxValue: 10 },
  );
  assert.equal(sampled.ok, true);
  assert.deepEqual(sampled.values, [0, 5, 10, 7.5, 5]);
});

test("resampleDrawnSeries sorts and clamps drawn points", () => {
  const sampled = utils.resampleDrawnSeries(
    [
      { x: 1.4, y: -1 },
      { x: -0.2, y: 2 },
    ],
    { length: 3, minValue: -5, maxValue: 5 },
  );
  assert.equal(sampled.ok, true);
  assert.deepEqual(sampled.values, [-5, 0, 5]);
});

test("resampleDrawnSeries validates draw options", () => {
  assert.equal(
    utils.resampleDrawnSeries([{ x: 0, y: 0 }], { length: 0, minValue: 0, maxValue: 1 }).ok,
    false,
  );
  assert.equal(
    utils.resampleDrawnSeries([{ x: 0, y: 0 }], { length: 2, minValue: 1, maxValue: 1 }).ok,
    false,
  );
  assert.equal(
    utils.resampleDrawnSeries([], { length: 2, minValue: 0, maxValue: 1 }).ok,
    false,
  );
});

test("mergeDrawnSeries patches a single clicked index", () => {
  const merged = utils.mergeDrawnSeries(
    [0, 1, 2, 3, 4],
    [{ x: 0.5, y: 0 }],
    { length: 5, minValue: 0, maxValue: 10 },
  );
  assert.equal(merged.ok, true);
  assert.deepEqual(merged.values, [0, 1, 10, 3, 4]);
  assert.equal(merged.startIndex, 2);
  assert.equal(merged.endIndex, 3);
});

test("mergeDrawnSeries leaves untouched indexes unchanged", () => {
  const merged = utils.mergeDrawnSeries(
    [10, 10, 10, 10, 10],
    [
      { x: 0.25, y: 1 },
      { x: 0.75, y: 0 },
    ],
    { length: 5, minValue: 0, maxValue: 10 },
  );
  assert.equal(merged.ok, true);
  assert.deepEqual(merged.values, [10, 0, 5, 10, 10]);
  assert.equal(merged.startIndex, 1);
  assert.equal(merged.endIndex, 4);
});

test("mergeDrawnSeries validates active length and patch points", () => {
  assert.equal(
    utils.mergeDrawnSeries([1, 2], [{ x: 0, y: 0 }], { length: 3, minValue: 0, maxValue: 1 }).ok,
    false,
  );
  assert.equal(
    utils.mergeDrawnSeries([1, 2], [], { length: 2, minValue: 0, maxValue: 1 }).ok,
    false,
  );
});

test("brushToIndexSpan maps visual brush ratios to exclusive index spans", () => {
  assert.deepEqual(utils.brushToIndexSpan(0.25, 0.75, 8), {
    ok: true,
    error: "",
    startIndex: 2,
    endIndex: 6,
  });
  assert.deepEqual(utils.brushToIndexSpan(0.8, 0.2, 10), {
    ok: true,
    error: "",
    startIndex: 2,
    endIndex: 8,
  });
  assert.deepEqual(utils.brushToIndexSpan(0.5, 0.5, 4, { minLength: 2 }), {
    ok: true,
    error: "",
    startIndex: 2,
    endIndex: 4,
  });
});

test("replaceSeriesSpan updates only the selected edit span", () => {
  const replaced = utils.replaceSeriesSpan([0, 1, 2, 3, 4], 1, 4, [10, 11, 12]);
  assert.equal(replaced.ok, true);
  assert.deepEqual(replaced.values, [0, 10, 11, 12, 4]);
});

test("replaceSeriesSpan validates span and replacement length", () => {
  assert.equal(utils.replaceSeriesSpan([1, 2, 3], 2, 2, []).ok, false);
  assert.equal(utils.replaceSeriesSpan([1, 2, 3], 1, 3, [9]).ok, false);
  assert.equal(utils.replaceSeriesSpan([1, 2, 3], 1, 3, [9, Number.NaN]).ok, false);
});

test("parseQuantiles validates range and uniqueness", () => {
  assert.deepEqual(utils.parseQuantiles("0.9,0.1,0.5").values, [0.1, 0.5, 0.9]);
  assert.equal(utils.parseQuantiles("0.1,1.2").ok, false);
  assert.equal(utils.parseQuantiles("0.5,0.5").ok, false);
});

test("parsePositiveInteger validates bounds and optional empty values", () => {
  assert.deepEqual(utils.parsePositiveInteger("12", "Horizon", { max: 24 }), {
    ok: true,
    error: "",
    value: 12,
  });
  assert.equal(utils.parsePositiveInteger("25", "Horizon", { max: 24 }).ok, false);
  assert.equal(utils.parsePositiveInteger("", "Context", { optional: true }).value, null);
});

test("parseNonNegativeNumber validates margin-style numeric inputs", () => {
  assert.deepEqual(utils.parseNonNegativeNumber("0.3", "Margin"), {
    ok: true,
    error: "",
    value: 0.3,
  });
  assert.equal(utils.parseNonNegativeNumber("-0.1", "Margin").ok, false);
  assert.equal(utils.parseNonNegativeNumber("", "Margin", { optional: true }).value, null);
});

test("parseJsonObject accepts objects only", () => {
  assert.deepEqual(utils.parseJsonObject('{"frequency": 0}').value, { frequency: 0 });
  assert.equal(utils.parseJsonObject("[1,2]").ok, false);
  assert.equal(utils.parseJsonObject("{bad").ok, false);
});

test("buildForecastRequest includes only enabled tail-windowed series", () => {
  const request = utils.buildForecastRequest(
    [
      { id: 1, name: "A", values: [1, 2, 3, 4], enabled: true },
      { id: 2, name: "B", values: [3, 4], enabled: false },
    ],
    {
      horizon: 2,
      quantiles: [0.5],
      target: "value",
      contextWindow: 2,
      modelId: "chronos2-amazon",
    },
  );
  assert.deepEqual(request.series, [{ id: "1", name: "A", values: [3, 4] }]);
  assert.equal(request.horizon, 2);
  assert.equal(request.model_id, "chronos2-amazon");
  assert.deepEqual(request.context, {
    mode: "tail",
    start_index: null,
    end_index: null,
    original_lengths: { 1: 4 },
  });
});

test("buildForecastRequest slices a common range and preserves timestamps", () => {
  const request = utils.buildForecastRequest(
    [
      {
        id: "a",
        name: "A",
        values: [10, 11, 12, 13],
        timestamps: ["t0", "t1", "t2", "t3"],
        enabled: true,
      },
    ],
    {
      horizon: 2,
      quantiles: [0.5],
      target: "value",
      contextMode: "range",
      contextStart: 1,
      contextEnd: 3,
    },
  );
  assert.deepEqual(request.series, [
    { id: "a", name: "A", values: [11, 12], timestamps: ["t1", "t2"] },
  ]);
  assert.deepEqual(request.context, {
    mode: "range",
    start_index: 1,
    end_index: 3,
    original_lengths: { a: 4 },
  });
});

test("buildTemperatureAnomalyUsecaseRequest creates a non-forecast payload", () => {
  const request = utils.buildTemperatureAnomalyUsecaseRequest(
    [
      {
        id: "other",
        name: "temperature_other",
        values: [20, 20, 20, 20, 20, 20, 20],
        enabled: true,
      },
      {
        id: "living",
        name: "temperature_living",
        values: [21.5, 21.5, 21.5, 21.5, 21.5, 19.7, 19.8],
        timestamps: ["t0", "t1", "t2", "t3", "t4", "t5", "t6"],
        enabled: true,
      },
    ],
    {
      targetStartIndex: 5,
      targetEndIndex: 7,
      contextLength: 5,
      quantiles: [0.01, 0.5, 0.99],
      minBreachC: 0.3,
      targetSeriesId: "living",
      targetSeriesName: "temperature_living",
      temperatureContext: { events: [{ type: "window_open" }] },
      modelOptions: {
        temperature_context: { should_not_leak: true },
        runtime: "demo",
      },
      modelId: "tsfm",
    },
  );

  assert.equal(request.horizon, undefined);
  assert.equal(request.context, undefined);
  assert.equal(request.target, undefined);
  assert.equal(request.target_start_index, 5);
  assert.equal(request.target_end_index, 7);
  assert.equal(request.context_length, 5);
  assert.equal(request.min_breach_c, 0.3);
  assert.equal(request.target_series_id, "living");
  assert.equal(request.target_series_name, "temperature_living");
  assert.equal(request.model_id, "tsfm");
  assert.deepEqual(request.quantiles, [0.01, 0.5, 0.99]);
  assert.deepEqual(request.temperature_context, { events: [{ type: "window_open" }] });
  assert.deepEqual(request.model_options, { runtime: "demo" });
  assert.equal(request.series.length, 2);
  assert.deepEqual(request.series[1], {
    id: "living",
    name: "temperature_living",
    values: [21.5, 21.5, 21.5, 21.5, 21.5, 19.7, 19.8],
    timestamps: ["t0", "t1", "t2", "t3", "t4", "t5", "t6"],
  });
});

test("buildTemperatureAnomalyUsecaseRequest syncs min breach into temperature context", () => {
  const staleContext = {
    anomaly_inference: { enabled: true, min_breach_c: 0.2 },
    detection: { method: "sliding_context_quantile_band", min_breach_c: 0.2 },
  };
  const request = utils.buildTemperatureAnomalyUsecaseRequest(
    [
      {
        id: "living",
        name: "temperature_living",
        values: [21.5, 21.5, 21.5, 21.5, 21.5, 19.7],
        enabled: true,
      },
    ],
    {
      targetStartIndex: 5,
      targetEndIndex: 6,
      contextLength: 5,
      quantiles: [0.01, 0.5, 0.99],
      minBreachC: 999,
      targetSeriesId: "living",
      temperatureContext: staleContext,
    },
  );

  assert.equal(request.min_breach_c, 999);
  assert.equal(request.temperature_context.anomaly_inference.min_breach_c, 999);
  assert.equal(request.temperature_context.detection.min_breach_c, 999);
  assert.equal(staleContext.anomaly_inference.min_breach_c, 0.2);
});

test("resolveContextSpec rejects out-of-bounds ranges", () => {
  const resolved = utils.resolveContextSpec(
    [{ id: "a", values: [1, 2, 3], enabled: true }],
    { contextMode: "range", contextStart: 1, contextEnd: 4 },
  );
  assert.equal(resolved.ok, false);
  assert.match(resolved.error, /shortest selected series length/);
});

test("buildForecastTraces creates history forecast and band traces", () => {
  const traces = utils.buildForecastTraces({
    input_echo: [{ id: "a", name: "A", values: [1, 2, 3] }],
    forecasts: [
      {
        id: "a",
        name: "A",
        point: [4, 5],
        quantiles: { "0.1": [3, 4], "0.9": [5, 6] },
      },
    ],
  });
  assert.equal(traces.length, 3);
  assert.deepEqual(traces[0].x, [0, 1, 2]);
  assert.equal(traces[1].fill, "toself");
  assert.deepEqual(traces[2].x, [3, 4]);
  assert.equal(traces[2].meta.role, "forecast");
});

test("buildForecastTraces offsets numeric axes for range context", () => {
  const traces = utils.buildForecastTraces({
    context: { mode: "range", start_index: 10, end_index: 13, original_lengths: { a: 20 } },
    input_echo: [{ id: "a", name: "A", values: [1, 2, 3] }],
    forecasts: [
      {
        id: "a",
        name: "A",
        point: [4, 5],
        quantiles: { "0.5": [4, 5] },
      },
    ],
  });
  assert.deepEqual(traces[0].x, [10, 11, 12]);
  assert.deepEqual(traces[1].x, [13, 14]);
});

test("buildForecastTraces overlays future ground truth for held-out range context", () => {
  const response = {
    context: { mode: "range", start_index: 0, end_index: 3, original_lengths: { a: 6 } },
    input_echo: [{ id: "a", name: "A", values: [1, 2, 3] }],
    forecasts: [
      {
        id: "a",
        name: "A",
        point: [3.8, 4.8, 5.8, 6.8],
        quantiles: { "0.5": [3.8, 4.8, 5.8, 6.8] },
      },
    ],
  };
  const originalSeries = [{ id: "a", name: "A", values: [1, 2, 3, 4, 5, 6], enabled: true }];
  const traces = utils.buildForecastTraces(response, originalSeries);
  const gt = traces.find((trace) => trace.meta && trace.meta.role === "ground-truth");
  assert.ok(gt);
  assert.equal(gt.name, "A GT");
  assert.equal(gt.mode, "lines");
  assert.equal(gt.line.dash, "dash");
  assert.equal(gt.line.width, 1.45);
  assert.equal(gt.opacity, 0.72);
  assert.equal(gt.marker, undefined);
  assert.deepEqual(gt.x, [3, 4, 5]);
  assert.deepEqual(gt.y, [4, 5, 6]);
  assert.equal(utils.countGroundTruthPoints(response, originalSeries), 3);
});

test("buildGroundTruthTraces skips full context and ranges without future actuals", () => {
  const originalSeries = [{ id: "a", values: [1, 2, 3], enabled: true }];
  assert.deepEqual(
    utils.buildGroundTruthTraces({
      context: { mode: "full", start_index: null, end_index: null, original_lengths: { a: 3 } },
      input_echo: [{ id: "a", values: [1, 2, 3] }],
      forecasts: [{ id: "a", point: [4], quantiles: { "0.5": [4] } }],
    }, originalSeries),
    [],
  );
  assert.deepEqual(
    utils.buildGroundTruthTraces({
      context: { mode: "range", start_index: 1, end_index: 3, original_lengths: { a: 3 } },
      input_echo: [{ id: "a", values: [2, 3] }],
      forecasts: [{ id: "a", point: [4], quantiles: { "0.5": [4] } }],
    }, originalSeries),
    [],
  );
});

test("buildForecastTraces uses timestamps when available", () => {
  const traces = utils.buildForecastTraces({
    input_echo: [{ id: "a", values: [1, 2], timestamps: ["2026-01-01", "2026-01-02"] }],
    forecasts: [
      {
        id: "a",
        point: [3],
        timestamps: ["2026-01-03"],
        quantiles: { "0.5": [3] },
      },
    ],
  });
  assert.deepEqual(traces[0].x, ["2026-01-01", "2026-01-02"]);
  assert.deepEqual(traces[1].x, ["2026-01-03"]);
});

test("buildForecastTraces extends date timestamps when forecast timestamps are missing", () => {
  const traces = utils.buildForecastTraces({
    input_echo: [{ id: "a", values: [1, 2], timestamps: ["2026-01-01", "2026-01-02"] }],
    forecasts: [
      {
        id: "a",
        point: [3, 4],
        quantiles: { "0.5": [3, 4] },
      },
    ],
  });
  assert.deepEqual(traces[0].x, ["2026-01-01", "2026-01-02"]);
  assert.deepEqual(traces[1].x, ["2026-01-03", "2026-01-04"]);
});

test("buildGroundTruthTraces uses original timestamps for range holdout", () => {
  const response = {
    context: { mode: "range", start_index: 1, end_index: 3, original_lengths: { a: 5 } },
    input_echo: [{ id: "a", values: [2, 3], timestamps: ["2026-01-02", "2026-01-03"] }],
    forecasts: [{ id: "a", point: [4, 5], quantiles: { "0.5": [4, 5] } }],
  };
  const originalSeries = [{
    id: "a",
    values: [1, 2, 3, 4, 5],
    timestamps: ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05"],
    enabled: true,
  }];
  const traces = utils.buildGroundTruthTraces(response, originalSeries);
  assert.equal(traces.length, 1);
  assert.deepEqual(traces[0].x, ["2026-01-04", "2026-01-05"]);
  assert.deepEqual(traces[0].y, [4, 5]);
});

test("buildPowerMonthlySummary includes timestamped month ground truth when range holds out actuals", () => {
  const response = {
    usecase_id: "power_tax_forecast",
    label: "1단계",
    raw: {
      period: {
        year: 2026,
        month: 6,
        days_in_month: 7,
        current_day: 5,
        remaining_days: 2,
      },
      billing_window: {
        observed_days: 5,
        start_timestamp: "2026-06-01",
        end_timestamp: "2026-06-05",
      },
      usage: {
        observed_kwh: 60,
        forecast_window_kwh: 31,
        forecast_covered_kwh: 31,
        forecast_covered_days: 2,
        forecast_horizon_days: 2,
        extrapolated_kwh: 0,
        extrapolated_days: 0,
        projected_month_kwh: 91,
        remaining_days: 2,
      },
      bill: {
        contract: { label: "주택용 저압" },
        season: { label: "기타" },
        active_tier: "1단계",
        next_tier: { tier: "2단계", remaining_kwh: 109 },
        tier_schedule: [
          { tier: "1단계", from_kwh: 0, to_kwh: 200, basic_krw: 910, rate_krw_per_kwh: 120 },
          { tier: "2단계", from_kwh: 200, to_kwh: 400, basic_krw: 1600, rate_krw_per_kwh: 214.6 },
          { tier: "3단계", from_kwh: 400, to_kwh: null, basic_krw: 7300, rate_krw_per_kwh: 307.3 },
        ],
      },
    },
    forecast: {
      context: { mode: "range", start_index: 0, end_index: 5, original_lengths: { daily: 7 } },
      forecasts: [{
        id: "daily",
        point: [15, 16],
        quantiles: {
          "0.1": [14, 15],
          "0.5": [15, 16],
          "0.9": [16, 18],
        },
      }],
    },
    input_echo: [{
      id: "daily",
      values: [10, 11, 12, 13, 14],
      timestamps: [
        "2026-06-01",
        "2026-06-02",
        "2026-06-03",
        "2026-06-04",
        "2026-06-05",
      ],
    }],
  };
  const originalSeries = [{
    id: "daily",
    values: [10, 11, 12, 13, 14, 15, 16],
    timestamps: [
      "2026-06-01",
      "2026-06-02",
      "2026-06-03",
      "2026-06-04",
      "2026-06-05",
      "2026-06-06",
      "2026-06-07",
    ],
    enabled: true,
  }];

  const summary = utils.buildPowerMonthlySummary(response, originalSeries);
  assert.equal(summary.period.contract_label, "주택용 저압");
  assert.equal(summary.observed.kwh, 60);
  assert.equal(summary.forecast.projected_month_kwh, 91);
  assert.equal(summary.tariff.next_tier_remaining_kwh, 109);
  assert.deepEqual(summary.tariff.tier_schedule.map((tier) => [
    tier.tier,
    tier.from_kwh,
    tier.to_kwh,
  ]), [
    ["1단계", 0, 200],
    ["2단계", 200, 400],
    ["3단계", 400, null],
  ]);
  assert.deepEqual(summary.ground_truth, {
    kwh: 91,
    days: 7,
    future_days: 2,
    start_timestamp: "2026-06-01",
    end_timestamp: "2026-06-07",
    complete_month: true,
  });
  assert.equal(summary.chart.max_day, 7);
  assert.equal(summary.chart.max_kwh, 94);
  assert.equal(summary.chart.interval.label, "80% 예측 구간");
  assert.deepEqual(
    summary.chart.interval.low_points.map((point) => [point.day, point.kwh]),
    [[5, 60], [6, 74], [7, 89]],
  );
  assert.deepEqual(
    summary.chart.interval.high_points.map((point) => [point.day, point.kwh]),
    [[5, 60], [6, 76], [7, 94]],
  );
  assert.deepEqual(summary.chart.series.map((series) => series.id), [
    "observed",
    "forecast",
    "ground_truth",
  ]);
  assert.deepEqual(
    summary.chart.series[0].points.map((point) => [point.day, point.kwh]),
    [[1, 10], [2, 21], [3, 33], [4, 46], [5, 60]],
  );
  assert.deepEqual(
    summary.chart.series[1].points.map((point) => [point.day, point.kwh]),
    [[5, 60], [6, 75], [7, 91]],
  );
  assert.deepEqual(
    summary.chart.series[2].points.map((point) => [point.day, point.kwh]),
    [[1, 10], [2, 21], [3, 33], [4, 46], [5, 60], [6, 75], [7, 91]],
  );
  assert.equal(summary.charts.cumulative, summary.chart);
  assert.equal(summary.charts.daily.max_day, 7);
  assert.equal(summary.charts.daily.max_kwh, 18);
  assert.deepEqual(
    summary.charts.daily.interval.low_points.map((point) => [point.day, point.kwh]),
    [[6, 14], [7, 15]],
  );
  assert.deepEqual(
    summary.charts.daily.interval.high_points.map((point) => [point.day, point.kwh]),
    [[6, 16], [7, 18]],
  );
  assert.equal(summary.charts.daily.interval.label, "80% 예측 구간");
  assert.deepEqual(summary.charts.daily.series.map((series) => series.label), [
    "관측 일별",
    "예측 일별",
    "실제 일별(GT)",
  ]);
  assert.deepEqual(
    summary.charts.daily.series[0].points.map((point) => [point.day, point.kwh]),
    [[1, 10], [2, 11], [3, 12], [4, 13], [5, 14]],
  );
  assert.deepEqual(
    summary.charts.daily.series[1].points.map((point) => [point.day, point.kwh]),
    [[6, 15], [7, 16]],
  );
  assert.deepEqual(
    summary.charts.daily.series[2].points.map((point) => [point.day, point.kwh]),
    [[1, 10], [2, 11], [3, 12], [4, 13], [5, 14], [6, 15], [7, 16]],
  );
});

test("buildPowerMonthlySummary can select among power forecast intervals", () => {
  const response = {
    usecase_id: "power_tax_forecast",
    raw: {
      period: { year: 2026, month: 6, days_in_month: 4, current_day: 2 },
      billing_window: { observed_days: 2, end_timestamp: "2026-06-02" },
      usage: {
        observed_kwh: 20,
        forecast_covered_days: 2,
        projected_month_kwh: 40,
      },
      bill: { active_tier: "1단계" },
    },
    forecast: {
      forecasts: [{
        id: "daily",
        point: [10, 10],
        quantiles: {
          "0.01": [6, 6],
          "0.05": [7, 7],
          "0.1": [8, 8],
          "0.5": [10, 10],
          "0.9": [12, 12],
          "0.95": [13, 13],
          "0.99": [14, 14],
        },
      }],
    },
    input_echo: [{ id: "daily", values: [10, 10] }],
  };

  assert.deepEqual(
    utils.forecastIntervalOptions(response).map((option) => [option.value, option.label]),
    [
      ["0.1:0.9", "80% 예측 구간"],
      ["0.05:0.95", "90% 예측 구간"],
      ["0.01:0.99", "98% 예측 구간"],
    ],
  );

  const summary = utils.buildPowerMonthlySummary(response, [], {
    intervalBand: { low: 0.05, high: 0.95 },
  });
  assert.equal(summary.chart.interval.label, "90% 예측 구간");
  assert.deepEqual(
    summary.chart.interval.low_points.map((point) => [point.day, point.kwh]),
    [[2, 20], [3, 27], [4, 34]],
  );
  assert.deepEqual(
    summary.chart.interval.high_points.map((point) => [point.day, point.kwh]),
    [[2, 20], [3, 33], [4, 46]],
  );
  assert.equal(summary.charts.daily.interval.label, "90% 예측 구간");
});

test("buildPowerMonthlySummary hides ground truth without timestamped future month data", () => {
  const response = {
    usecase_id: "power_tax_forecast",
    label: "1단계",
    raw: {
      period: { year: 2026, month: 6, days_in_month: 7, current_day: 5 },
      billing_window: {
        observed_days: 5,
        start_timestamp: "2026-06-01",
        end_timestamp: "2026-06-05",
      },
      usage: { observed_kwh: 60, projected_month_kwh: 91 },
      bill: { active_tier: "1단계" },
    },
    forecast: {
      context: { mode: "range", start_index: 0, end_index: 5, original_lengths: { daily: 5 } },
      forecasts: [{ id: "daily", point: [15, 16] }],
    },
  };

  assert.equal(
    utils.buildPowerMonthlySummary(response, [{
      id: "daily",
      values: [10, 11, 12, 13, 14],
      timestamps: [
        "2026-06-01",
        "2026-06-02",
        "2026-06-03",
        "2026-06-04",
        "2026-06-05",
      ],
    }]).ground_truth,
    null,
  );
  assert.equal(
    utils.buildPowerMonthlySummary(response, [{
      id: "daily",
      values: [10, 11, 12, 13, 14, 15, 16],
    }]).ground_truth,
    null,
  );
});

test("buildPowerMonthlySummary avoids cross-month ground truth when period and range differ", () => {
  const observedTimestamps = [
    "2025-11-25",
    "2025-11-26",
    "2025-11-27",
    "2025-11-28",
    "2025-11-29",
    "2025-11-30",
    "2025-12-01",
    "2025-12-02",
  ];
  const response = {
    usecase_id: "power_tax_forecast",
    label: "2단계",
    raw: {
      period: { year: 2026, month: 4, days_in_month: 30, current_day: 8 },
      billing_window: {
        observed_days: 8,
        start_timestamp: "2025-11-25",
        end_timestamp: "2025-12-02",
      },
      usage: { observed_kwh: 80, projected_month_kwh: 220 },
      bill: { active_tier: "2단계" },
    },
    forecast: {
      context: { mode: "range", start_index: 0, end_index: 8, original_lengths: { daily: 12 } },
      forecasts: [{ id: "daily", point: [10, 10, 10, 10] }],
    },
    input_echo: [{
      id: "daily",
      values: [10, 10, 10, 10, 10, 10, 10, 10],
      timestamps: observedTimestamps,
    }],
  };
  const originalSeries = [{
    id: "daily",
    values: Array.from({ length: 12 }, () => 10),
    timestamps: observedTimestamps.concat([
      "2026-04-01",
      "2026-04-02",
      "2026-04-03",
      "2026-04-04",
    ]),
  }];

  const summary = utils.buildPowerMonthlySummary(response, originalSeries);

  assert.equal(summary.ground_truth, null);
  assert.deepEqual(
    summary.chart.series[0].points.map((point) => point.day),
    [1, 2, 3, 4, 5, 6, 7, 8],
  );
  assert.deepEqual(
    summary.chart.series.map((series) => series.id),
    ["observed", "forecast"],
  );
});

test("buildInputContextTraces overlays the selected context", () => {
  const resolved = utils.resolveContextSpec(
    [{ id: "a", values: [1, 2, 3, 4], enabled: true }],
    { contextMode: "range", contextStart: 1, contextEnd: 3 },
  );
  const traces = utils.buildInputContextTraces(
    [{ id: "a", name: "A", values: [1, 2, 3, 4], enabled: true }],
    resolved.context,
  );
  assert.equal(traces.length, 2);
  assert.equal(traces[0].meta.role, "input-full");
  assert.equal(traces[1].meta.role, "input-context");
  assert.deepEqual(traces[1].x, [1, 2]);
  assert.deepEqual(traces[1].y, [2, 3]);
});

test("buildInputContextTraces preserves original indexes for sliced preview series", () => {
  const traces = utils.buildInputContextTraces(
    [{ id: "a", name: "A", values: [3, 4, 5], enabled: true, startIndex: 2 }],
    null,
  );

  assert.equal(traces.length, 1);
  assert.deepEqual(traces[0].x, [2, 3, 4]);
  assert.deepEqual(traces[0].y, [3, 4, 5]);
  assert.equal(traces[0].meta.startIndex, 2);

  const selected = utils.rangeFromSelectedPoints([
    { data: traces[0], pointIndex: 1 },
  ]);
  assert.equal(selected.ok, true);
  assert.equal(selected.startIndex, 3);
  assert.equal(selected.endIndex, 4);
});

test("buildInputContextTraces hides markers for long selected context", () => {
  const values = Array.from({ length: 140 }, (_item, index) => index);
  const traces = utils.buildInputContextTraces(
    [{ id: "a", name: "A", values, enabled: true }],
    { mode: "range", startIndex: 0, endIndex: 140 },
  );
  assert.equal(traces[1].mode, "lines");
  assert.equal(traces[1].marker.size, 0);
});

test("rangeAxisBounds returns numeric bounds for index axes", () => {
  const context = { mode: "range", startIndex: 1, endIndex: 3 };
  const bounds = utils.rangeAxisBounds(
    [{ id: "a", values: [1, 2, 3, 4], enabled: true }],
    context,
  );
  assert.deepEqual(bounds, {
    x0: 0.5,
    x1: 2.5,
    xMid: 1.5,
    axisType: "linear",
  });
});

test("rangeAxisBounds keeps timestamped ranges on the raw date axis", () => {
  const context = { mode: "range", startIndex: 1, endIndex: 3 };
  const bounds = utils.rangeAxisBounds(
    [{
      id: "a",
      values: [1, 2, 3, 4],
      timestamps: ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
      enabled: true,
    }],
    context,
  );
  assert.equal(bounds.axisType, "date");
  assert.equal(bounds.x0, "2026-01-02");
  assert.equal(bounds.x1, "2026-01-03");
  assert.equal(bounds.xMid, "2026-01-02");
});

test("formatContextRangeDisplay shows dates and selected indexes", () => {
  const context = { mode: "range", startIndex: 1, endIndex: 3 };
  const display = utils.formatContextRangeDisplay(
    [{
      id: "a",
      values: [1, 2, 3, 4],
      timestamps: ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
      enabled: true,
    }],
    context,
  );
  assert.equal(display.hasDates, true);
  assert.equal(display.primary, "2026-01-02~2026-01-03");
  assert.equal(display.secondary, "idx 1-2 · n=2");
  assert.equal(display.compact, "2026-01-02~03 · idx 1-2");
  assert.equal(display.full, "2026-01-02~2026-01-03 · idx 1-2 · n=2");
});

test("formatContextRangeDisplay falls back to index display without timestamps", () => {
  const context = { mode: "range", startIndex: 1, endIndex: 3 };
  const display = utils.formatContextRangeDisplay(
    [{ id: "a", values: [1, 2, 3, 4], enabled: true }],
    context,
  );
  assert.equal(display.hasDates, false);
  assert.equal(display.primary, "idx 1-2 · n=2");
  assert.equal(display.compact, "idx 1-2 · n=2");
  assert.equal(display.full, "idx 1-2 · n=2");
});

test("rangeFromSelectedPoints returns an exclusive end index", () => {
  const range = utils.rangeFromSelectedPoints([
    { pointIndex: 4, data: { meta: { startIndex: 0 } } },
    { pointIndex: 2, data: { meta: { startIndex: 10 } } },
  ]);
  assert.deepEqual(range, { ok: true, error: "", startIndex: 4, endIndex: 13 });
});
