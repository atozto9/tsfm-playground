(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  root.TSFMForecastUtils = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  function parseNumberList(text) {
    return String(text || "")
      .replace(/,/g, " ")
      .split(/\s+/)
      .map((item) => item.trim())
      .filter(Boolean)
      .map((item) => Number(item));
  }

  function parseSeriesValues(text) {
    const values = parseNumberList(text);
    if (!values.length) {
      return { ok: false, error: "Enter at least one numeric value.", values: [] };
    }
    if (values.some((value) => !Number.isFinite(value))) {
      return { ok: false, error: "Series contains a non-numeric value.", values: [] };
    }
    return { ok: true, error: "", values };
  }

  function normalizeDrawPoints(points) {
    const normalized = [];
    for (const point of points || []) {
      const x = Number(point && point.x);
      const y = Number(point && point.y);
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      normalized.push({
        x: Math.max(0, Math.min(1, x)),
        y: Math.max(0, Math.min(1, y)),
      });
    }
    normalized.sort((a, b) => a.x - b.x);
    const deduped = [];
    for (const point of normalized) {
      const previous = deduped[deduped.length - 1];
      if (previous && Math.abs(previous.x - point.x) < 0.000001) {
        previous.y = point.y;
      } else {
        deduped.push(point);
      }
    }
    return deduped;
  }

  function drawnValueAt(points, ratio, minValue, maxValue) {
    if (points.length === 1) {
      return maxValue - points[0].y * (maxValue - minValue);
    }
    if (ratio <= points[0].x) {
      return maxValue - points[0].y * (maxValue - minValue);
    }
    const last = points[points.length - 1];
    if (ratio >= last.x) {
      return maxValue - last.y * (maxValue - minValue);
    }
    for (let index = 1; index < points.length; index += 1) {
      const right = points[index];
      if (ratio > right.x) continue;
      const left = points[index - 1];
      const span = Math.max(0.000001, right.x - left.x);
      const localRatio = (ratio - left.x) / span;
      const y = left.y + (right.y - left.y) * localRatio;
      return maxValue - y * (maxValue - minValue);
    }
    return maxValue - last.y * (maxValue - minValue);
  }

  function roundDrawnValue(value) {
    return Number(value.toFixed(6));
  }

  function resampleDrawnSeries(points, options = {}) {
    const length = Number(options.length);
    const minValue = Number(options.minValue);
    const maxValue = Number(options.maxValue);
    if (!Number.isInteger(length) || length <= 0) {
      return { ok: false, error: "Draw length must be a positive integer.", values: [] };
    }
    if (!Number.isFinite(minValue) || !Number.isFinite(maxValue)) {
      return { ok: false, error: "Draw range must use numeric min and max.", values: [] };
    }
    if (minValue >= maxValue) {
      return { ok: false, error: "Draw min must be less than max.", values: [] };
    }
    const normalized = normalizeDrawPoints(points);
    if (!normalized.length) {
      return { ok: false, error: "Draw at least one point.", values: [] };
    }
    const values = Array.from({ length }, (_item, index) => {
      const ratio = length === 1 ? 0 : index / (length - 1);
      return roundDrawnValue(drawnValueAt(normalized, ratio, minValue, maxValue));
    });
    return { ok: true, error: "", values };
  }

  function mergeDrawnSeries(baseValues, points, options = {}) {
    const source = (baseValues || []).map((value) => Number(value));
    const length = Number(options.length == null ? source.length : options.length);
    const minValue = Number(options.minValue);
    const maxValue = Number(options.maxValue);
    if (!Number.isInteger(length) || length <= 0 || source.length !== length) {
      return { ok: false, error: "Draw patch length must match the active series.", values: source };
    }
    if (source.some((value) => !Number.isFinite(value))) {
      return { ok: false, error: "Active series contains a non-numeric value.", values: source };
    }
    if (!Number.isFinite(minValue) || !Number.isFinite(maxValue)) {
      return { ok: false, error: "Draw range must use numeric min and max.", values: source };
    }
    if (minValue >= maxValue) {
      return { ok: false, error: "Draw min must be less than max.", values: source };
    }
    const normalized = normalizeDrawPoints(points);
    if (!normalized.length) {
      return { ok: false, error: "Draw at least one point.", values: source };
    }

    const ratioToIndex = (ratio) => (
      length <= 1 ? 0 : Math.round(Math.max(0, Math.min(1, ratio)) * (length - 1))
    );
    let startIndex = ratioToIndex(normalized[0].x);
    let endIndex = startIndex;
    if (normalized.length > 1) {
      const left = Math.min(...normalized.map((point) => point.x));
      const right = Math.max(...normalized.map((point) => point.x));
      startIndex = Math.max(0, Math.min(length - 1, Math.floor(left * (length - 1))));
      endIndex = Math.max(startIndex, Math.min(length - 1, Math.ceil(right * (length - 1))));
    }

    const values = source.slice();
    for (let index = startIndex; index <= endIndex; index += 1) {
      const ratio = length === 1 ? 0 : index / (length - 1);
      values[index] = roundDrawnValue(drawnValueAt(normalized, ratio, minValue, maxValue));
    }
    return { ok: true, error: "", values, startIndex, endIndex: endIndex + 1 };
  }

  function brushToIndexSpan(startRatio, endRatio, length, options = {}) {
    const size = Number(length);
    const minLength = Number.isInteger(options.minLength) && options.minLength > 0
      ? options.minLength
      : 1;
    if (!Number.isInteger(size) || size <= 0) {
      return { ok: false, error: "Span source length must be a positive integer.", startIndex: 0, endIndex: 0 };
    }
    const left = Math.max(0, Math.min(1, Number(startRatio)));
    const right = Math.max(0, Math.min(1, Number(endRatio)));
    if (!Number.isFinite(left) || !Number.isFinite(right)) {
      return { ok: false, error: "Brush ratios must be numeric.", startIndex: 0, endIndex: 0 };
    }
    let startIndex = Math.floor(Math.min(left, right) * size);
    let endIndex = Math.ceil(Math.max(left, right) * size);
    startIndex = Math.max(0, Math.min(size - 1, startIndex));
    endIndex = Math.max(startIndex + minLength, Math.min(size, endIndex));
    if (endIndex > size) {
      endIndex = size;
      startIndex = Math.max(0, endIndex - minLength);
    }
    return { ok: true, error: "", startIndex, endIndex };
  }

  function validateEditSpan(values, startIndex, endIndex) {
    const length = (values || []).length;
    const start = Number(startIndex);
    const end = Number(endIndex);
    if (!Number.isInteger(start) || !Number.isInteger(end)) {
      return { ok: false, error: "Edit span start and end must be integers.", startIndex: 0, endIndex: 0 };
    }
    if (start < 0 || end > length || start >= end) {
      return {
        ok: false,
        error: `Edit span must satisfy 0 <= start < end <= ${length}.`,
        startIndex: 0,
        endIndex: 0,
      };
    }
    return { ok: true, error: "", startIndex: start, endIndex: end };
  }

  function replaceSeriesSpan(values, startIndex, endIndex, replacement) {
    const source = (values || []).slice();
    const span = validateEditSpan(source, startIndex, endIndex);
    if (!span.ok) return { ok: false, error: span.error, values: source };
    const nextValues = (replacement || []).map((value) => Number(value));
    if (nextValues.some((value) => !Number.isFinite(value))) {
      return { ok: false, error: "Replacement values must be numeric.", values: source };
    }
    const expectedLength = span.endIndex - span.startIndex;
    if (nextValues.length !== expectedLength) {
      return {
        ok: false,
        error: `Replacement length must equal edit span length (${expectedLength}).`,
        values: source,
      };
    }
    return {
      ok: true,
      error: "",
      values: source.slice(0, span.startIndex).concat(nextValues, source.slice(span.endIndex)),
    };
  }

  function parseQuantiles(text) {
    const values = parseNumberList(text);
    if (!values.length) {
      return { ok: false, error: "Enter at least one quantile.", values: [] };
    }
    const seen = new Set();
    for (const value of values) {
      if (!Number.isFinite(value) || value <= 0 || value >= 1) {
        return { ok: false, error: "Quantiles must be between 0 and 1.", values: [] };
      }
      if (seen.has(value)) {
        return { ok: false, error: "Quantiles must be unique.", values: [] };
      }
      seen.add(value);
    }
    return { ok: true, error: "", values: values.slice().sort((a, b) => a - b) };
  }

  function parsePositiveInteger(text, label, options = {}) {
    const raw = String(text || "").trim();
    if (!raw) {
      if (options.optional) return { ok: true, error: "", value: null };
      return { ok: false, error: `${label} is required.`, value: null };
    }
    const value = Number(raw);
    if (!Number.isInteger(value) || value <= 0) {
      return { ok: false, error: `${label} must be a positive integer.`, value: null };
    }
    if (options.max != null && value > options.max) {
      return { ok: false, error: `${label} must be <= ${options.max}.`, value: null };
    }
    return { ok: true, error: "", value };
  }

  function parseNonNegativeNumber(text, label, options = {}) {
    const raw = String(text || "").trim();
    if (!raw) {
      if (options.optional) return { ok: true, error: "", value: null };
      return { ok: false, error: `${label} is required.`, value: null };
    }
    const value = Number(raw);
    if (!Number.isFinite(value) || value < 0) {
      return { ok: false, error: `${label} must be a non-negative number.`, value: null };
    }
    if (options.max != null && value > options.max) {
      return { ok: false, error: `${label} must be <= ${options.max}.`, value: null };
    }
    return { ok: true, error: "", value };
  }

  function parseJsonObject(text, label = "JSON") {
    const raw = String(text || "").trim();
    if (!raw) return { ok: true, error: "", value: {} };
    try {
      const value = JSON.parse(raw);
      if (!value || Array.isArray(value) || typeof value !== "object") {
        return { ok: false, error: `${label} must be an object.`, value: null };
      }
      return { ok: true, error: "", value };
    } catch (err) {
      return { ok: false, error: `Invalid ${label}: ${err.message}`, value: null };
    }
  }

  function plainObject(value) {
    return value && typeof value === "object" && !Array.isArray(value);
  }

  function temperatureContextWithMinBreach(context, minBreachC) {
    const base = plainObject(context) ? { ...context } : {};
    if (!Number.isFinite(minBreachC) || minBreachC < 0) return base;
    ["anomaly_inference", "detection"].forEach((key) => {
      if (!plainObject(base[key])) return;
      base[key] = {
        ...base[key],
        min_breach_c: minBreachC,
      };
    });
    return base;
  }

  function toInteger(value, label, options = {}) {
    const raw = String(value == null ? "" : value).trim();
    if (!raw) {
      if (options.optional) return { ok: true, error: "", value: null };
      return { ok: false, error: `${label} is required.`, value: null };
    }
    const parsed = Number(raw);
    if (!Number.isInteger(parsed)) {
      return { ok: false, error: `${label} must be an integer.`, value: null };
    }
    if (options.min != null && parsed < options.min) {
      return { ok: false, error: `${label} must be >= ${options.min}.`, value: null };
    }
    if (options.max != null && parsed > options.max) {
      return { ok: false, error: `${label} must be <= ${options.max}.`, value: null };
    }
    return { ok: true, error: "", value: parsed };
  }

  function normalizeContextMode(mode) {
    return ["full", "tail", "range"].includes(mode) ? mode : "full";
  }

  function enabledSeries(series) {
    return (series || []).filter((item) => item.enabled);
  }

  function seriesKey(item) {
    return String(item.id);
  }

  function originalLengths(series) {
    const lengths = {};
    for (const item of series) {
      lengths[seriesKey(item)] = (item.values || []).length;
    }
    return lengths;
  }

  function minSeriesLength(series) {
    if (!series.length) return 0;
    return Math.min(...series.map((item) => (item.values || []).length));
  }

  function applyContextWindow(values, contextWindow) {
    if (contextWindow == null) return values.slice();
    return values.slice(Math.max(0, values.length - contextWindow));
  }

  function resolveContextSpec(series, options = {}) {
    const selected = enabledSeries(series);
    if (!selected.length) {
      return { ok: false, error: "Select at least one series.", context: null };
    }

    const mode = normalizeContextMode(
      options.contextMode || (options.contextWindow == null ? "full" : "tail"),
    );
    const context = {
      mode,
      startIndex: null,
      endIndex: null,
      tailLength: null,
      originalLengths: originalLengths(selected),
    };

    if (mode === "full") {
      return { ok: true, error: "", context };
    }

    if (mode === "tail") {
      const tail = toInteger(
        options.contextTail == null ? options.contextWindow : options.contextTail,
        "Context length",
        { min: 1 },
      );
      if (!tail.ok) return { ok: false, error: tail.error, context: null };
      context.tailLength = tail.value;
      return { ok: true, error: "", context };
    }

    const start = toInteger(options.contextStart, "Context start", { min: 0 });
    if (!start.ok) return { ok: false, error: start.error, context: null };
    const end = toInteger(options.contextEnd, "Context end", { min: 1 });
    if (!end.ok) return { ok: false, error: end.error, context: null };
    if (start.value >= end.value) {
      return {
        ok: false,
        error: "Context start must be less than context end.",
        context: null,
      };
    }
    const minLength = minSeriesLength(selected);
    if (end.value > minLength) {
      return {
        ok: false,
        error: `Context end must be <= shortest selected series length (${minLength}).`,
        context: null,
      };
    }
    context.startIndex = start.value;
    context.endIndex = end.value;
    return { ok: true, error: "", context };
  }

  function applyContextSelection(values, timestamps, context) {
    const mode = normalizeContextMode(context && context.mode);
    let start = 0;
    let end = values.length;
    if (mode === "tail") {
      const tailLength = context && context.tailLength;
      if (tailLength != null) start = Math.max(0, values.length - tailLength);
    } else if (mode === "range") {
      start = context.startIndex;
      end = context.endIndex;
    }
    const selectedTimestamps = timestamps && timestamps.length === values.length
      ? timestamps.slice(start, end)
      : null;
    return {
      values: values.slice(start, end),
      timestamps: selectedTimestamps,
      startIndex: start,
      endIndex: end,
    };
  }

  function apiContext(context) {
    return {
      mode: normalizeContextMode(context && context.mode),
      start_index: context && context.startIndex != null ? context.startIndex : null,
      end_index: context && context.endIndex != null ? context.endIndex : null,
      original_lengths: context && context.originalLengths ? context.originalLengths : {},
    };
  }

  function summarizeSeries(values) {
    if (!values.length) return "n=0";
    const min = Math.min(...values);
    const max = Math.max(...values);
    const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
    return `n=${values.length} min=${min.toFixed(3)} max=${max.toFixed(3)} mean=${mean.toFixed(3)}`;
  }

  function quantileKey(value) {
    return Number(value).toString();
  }

  function nearestQuantileKey(quantiles, target) {
    const keys = Object.keys(quantiles || {});
    if (!keys.length) return null;
    return keys.reduce((best, key) => {
      if (best == null) return key;
      return Math.abs(Number(key) - target) < Math.abs(Number(best) - target) ? key : best;
    }, null);
  }

  function sortedQuantileKeys(quantiles) {
    return Object.keys(quantiles || {})
      .map((key) => ({ key, value: Number(key) }))
      .filter((item) => Number.isFinite(item.value))
      .sort((a, b) => a.value - b.value);
  }

  function quantilePairKey(low, high) {
    return `${low}:${high}`;
  }

  function exactQuantileKey(quantiles, target) {
    const keys = sortedQuantileKeys(quantiles);
    const match = keys.find((item) => Math.abs(item.value - target) < 0.000001);
    return match ? match.key : null;
  }

  function intervalKeys(quantiles, preferredBand = null) {
    const keys = sortedQuantileKeys(quantiles);
    if (keys.length < 2) return null;
    if (preferredBand) {
      const low = exactQuantileKey(quantiles, Number(preferredBand.low));
      const high = exactQuantileKey(quantiles, Number(preferredBand.high));
      if (low != null && high != null && Number(low) < Number(high)) return { low, high };
    }
    const below = keys.filter((item) => item.value < 0.5);
    const above = keys.filter((item) => item.value > 0.5);
    if (below.length && above.length) {
      return { low: below[0].key, high: above[above.length - 1].key };
    }
    return { low: keys[0].key, high: keys[keys.length - 1].key };
  }

  function forecastIntervalLabel(bandKeys) {
    const low = Number(bandKeys.low);
    const high = Number(bandKeys.high);
    if (Number.isFinite(low) && Number.isFinite(high) && high > low) {
      const percent = (high - low) * 100;
      const rounded = Math.round(percent);
      const display = Math.abs(percent - rounded) < 0.05
        ? String(rounded)
        : percent.toFixed(1).replace(/\.0$/, "");
      return `${display}% 예측 구간`;
    }
    return `예측 구간 q${bandKeys.low}-q${bandKeys.high}`;
  }

  function forecastIntervalOptions(response) {
    const forecastResponse = response && response.forecast ? response.forecast : response;
    const forecast = forecastResponse && forecastResponse.forecasts
      ? forecastResponse.forecasts[0]
      : null;
    const quantiles = forecast && forecast.quantiles ? forecast.quantiles : null;
    const keys = sortedQuantileKeys(quantiles);
    const options = [];
    for (const item of keys) {
      if (item.value >= 0.5) continue;
      const high = exactQuantileKey(quantiles, 1 - item.value);
      if (high == null) continue;
      const bandKeys = { low: item.key, high };
      options.push({
        value: quantilePairKey(item.key, high),
        label: forecastIntervalLabel(bandKeys),
        low: item.key,
        high,
      });
    }
    return options.sort((left, right) => (
      (Number(left.high) - Number(left.low)) - (Number(right.high) - Number(right.low))
    ));
  }

  function contextStartForSeries(context, seriesId, historyLength) {
    if (!context) return 0;
    if (context.mode === "range" && context.start_index != null) return context.start_index;
    if (context.mode === "tail" && context.original_lengths) {
      const originalLength = context.original_lengths[String(seriesId)];
      if (Number.isInteger(originalLength)) return Math.max(0, originalLength - historyLength);
    }
    return 0;
  }

  function contextEndForSeries(context, seriesId, historyLength) {
    if (context && context.mode === "range" && context.end_index != null) {
      return context.end_index;
    }
    const start = contextStartForSeries(context, seriesId, historyLength);
    return start + historyLength;
  }

  function isDateOnlyText(value) {
    return typeof value === "string" && /^\d{4}-\d{2}-\d{2}$/.test(value);
  }

  function formatTimestampMillis(millis, dateOnly) {
    const iso = new Date(millis).toISOString();
    return dateOnly ? iso.slice(0, 10) : iso;
  }

  function extendTimestampAxis(timestamps, count) {
    if (!timestamps || !timestamps.length || count <= 0) return null;
    const millis = timestamps.map((value) => Date.parse(value));
    if (!millis.every((value) => Number.isFinite(value))) return null;
    const dateOnly = timestamps.every(isDateOnlyText);
    const last = millis[millis.length - 1];
    let step = 24 * 60 * 60 * 1000;
    if (millis.length >= 2) {
      const inferred = millis[millis.length - 1] - millis[millis.length - 2];
      if (Number.isFinite(inferred) && inferred !== 0) step = inferred;
    }
    return Array.from({ length: count }, (_item, index) => (
      formatTimestampMillis(last + (step * (index + 1)), dateOnly)
    ));
  }

  function axisValues(history, forecast, context, seriesId) {
    const start = contextStartForSeries(context, seriesId, history.values.length);
    const end = contextEndForSeries(context, seriesId, history.values.length);
    const xHistory = history.timestamps && history.timestamps.length === history.values.length
      ? history.timestamps
      : history.values.map((_value, index) => start + index);
    const xForecast = forecast.timestamps && forecast.timestamps.length === forecast.point.length
      ? forecast.timestamps
      : extendTimestampAxis(history.timestamps, (forecast.point || []).length)
        || (forecast.point || []).map((_value, index) => end + index);
    return { xHistory, xForecast };
  }

  function originalSeriesById(series) {
    return new Map((series || []).map((item) => [seriesKey(item), item]));
  }

  function groundTruthTraceForForecast(forecast, original, context) {
    if (!original || !context || context.mode !== "range") return null;
    if (context.end_index == null) return null;
    const values = original.values || [];
    const forecastLength = (forecast.point || []).length;
    const start = context.end_index;
    const end = Math.min(values.length, start + forecastLength);
    if (end <= start) return null;
    const timestamps = original.timestamps && original.timestamps.length === values.length
      ? original.timestamps
      : null;
    const x = timestamps
      ? timestamps.slice(start, end)
      : values.slice(start, end).map((_value, index) => start + index);
    const label = forecast.name || original.name || forecast.id;
    return {
      type: "scatter",
      mode: "lines",
      name: `${label} GT`,
      x,
      y: values.slice(start, end),
      line: { dash: "dash", width: 1.45 },
      opacity: 0.72,
      meta: { role: "ground-truth", seriesId: forecast.id, startIndex: start },
    };
  }

  function buildGroundTruthTraces(response, originalSeries = []) {
    const context = response && response.context ? response.context : null;
    if (!context || context.mode !== "range") return [];
    const originals = originalSeriesById(originalSeries);
    const traces = [];
    for (const forecast of response.forecasts || []) {
      const trace = groundTruthTraceForForecast(
        forecast,
        originals.get(String(forecast.id)),
        context,
      );
      if (trace) traces.push(trace);
    }
    return traces;
  }

  function countGroundTruthPoints(response, originalSeries = []) {
    return buildGroundTruthTraces(response, originalSeries).reduce(
      (sum, trace) => sum + (trace.y || []).length,
      0,
    );
  }

  function numberOrNull(value) {
    const number = Number(value);
    return Number.isFinite(number) ? number : null;
  }

  function integerOrNull(value) {
    const number = Number(value);
    return Number.isInteger(number) ? number : null;
  }

  function normalizePowerTierSchedule(schedule) {
    if (!Array.isArray(schedule)) return [];
    return schedule
      .map((tier) => {
        const label = String((tier && (tier.tier || tier.name)) || "").trim();
        const fromKwh = numberOrNull(tier && tier.from_kwh);
        const toKwh = tier && tier.to_kwh == null ? null : numberOrNull(tier && tier.to_kwh);
        if (!label || fromKwh == null || (tier && tier.to_kwh != null && toKwh == null)) {
          return null;
        }
        return {
          tier: label,
          from_kwh: fromKwh,
          to_kwh: toKwh,
          basic_krw: numberOrNull(tier.basic_krw),
          rate_krw_per_kwh: numberOrNull(tier.rate_krw_per_kwh),
        };
      })
      .filter(Boolean)
      .sort((left, right) => left.from_kwh - right.from_kwh);
  }

  function utcDayMillis(year, month, day) {
    if (!Number.isInteger(year) || !Number.isInteger(month) || !Number.isInteger(day)) {
      return null;
    }
    return Date.UTC(year, month - 1, day);
  }

  function timestampDayMillis(value) {
    if (typeof value !== "string") return null;
    const match = /^(\d{4})-(\d{2})-(\d{2})/.exec(value);
    if (match) {
      return utcDayMillis(Number(match[1]), Number(match[2]), Number(match[3]));
    }
    const millis = Date.parse(value);
    return Number.isFinite(millis) ? millis : null;
  }

  function dateOnlyFromMillis(millis) {
    return new Date(millis).toISOString().slice(0, 10);
  }

  function timestampsWithinPeriod(timestamps, period) {
    if (!timestamps || !timestamps.length) return false;
    const year = integerOrNull(period && period.year);
    const month = integerOrNull(period && period.month);
    const daysInMonth = integerOrNull(period && period.days_in_month);
    if (year == null || month == null || daysInMonth == null) return true;
    const monthStart = utcDayMillis(year, month, 1);
    const monthEnd = utcDayMillis(year, month, daysInMonth);
    if (monthStart == null || monthEnd == null) return false;
    return timestamps.every((timestamp) => {
      const millis = timestampDayMillis(timestamp);
      return millis != null && millis >= monthStart && millis <= monthEnd;
    });
  }

  function positiveFiniteValue(value) {
    const number = Number(value);
    return Number.isFinite(number) && number > 0 ? number : 0;
  }

  function dayOfMonthFromTimestamp(value) {
    if (typeof value !== "string") return null;
    const match = /^(\d{4})-(\d{2})-(\d{2})/.exec(value);
    if (match) return Number(match[3]);
    const millis = Date.parse(value);
    return Number.isFinite(millis) ? new Date(millis).getUTCDate() : null;
  }

  function cumulativePointsFromDailyValues(values, options = {}) {
    const timestamps = Array.isArray(options.timestamps) && options.timestamps.length === values.length
      ? options.timestamps
      : null;
    let total = numberOrNull(options.initialKwh) || 0;
    return values.map((value, index) => {
      total += positiveFiniteValue(value);
      const timestamp = timestamps ? timestamps[index] : null;
      const timestampDay = timestamp ? dayOfMonthFromTimestamp(timestamp) : null;
      return {
        day: timestampDay || Number(options.startDay || 1) + index,
        timestamp,
        kwh: total,
      };
    });
  }

  function dailyPointsFromDailyValues(values, options = {}) {
    const timestamps = Array.isArray(options.timestamps) && options.timestamps.length === values.length
      ? options.timestamps
      : null;
    return values.map((value, index) => {
      const timestamp = timestamps ? timestamps[index] : null;
      const timestampDay = timestamp ? dayOfMonthFromTimestamp(timestamp) : null;
      return {
        day: timestampDay || Number(options.startDay || 1) + index,
        timestamp,
        kwh: positiveFiniteValue(value),
      };
    });
  }

  function observedDailyValues(response, period, billingWindow) {
    const echo = (response.input_echo || [])[0] || {};
    const values = Array.isArray(echo.values) ? echo.values : [];
    if (!values.length) return { values: [], timestamps: null };
    const observedDays = integerOrNull(billingWindow.observed_days)
      || integerOrNull(period.current_day)
      || values.length;
    const start = integerOrNull(billingWindow.start_index)
      ?? Math.max(0, values.length - observedDays);
    const end = integerOrNull(billingWindow.end_index) ?? values.length;
    const timestamps = echo.timestamps && echo.timestamps.length === values.length
      ? echo.timestamps.slice(start, end)
      : null;
    return {
      values: values.slice(start, end),
      timestamps: timestampsWithinPeriod(timestamps, period) ? timestamps : null,
    };
  }

  function buildPowerObservedCumulativeSeries(response, period, billingWindow) {
    const { values, timestamps } = observedDailyValues(response, period, billingWindow);
    if (!values.length) return [];
    return cumulativePointsFromDailyValues(values, {
      timestamps,
      startDay: 1,
    });
  }

  function buildPowerObservedDailySeries(response, period, billingWindow) {
    const { values, timestamps } = observedDailyValues(response, period, billingWindow);
    if (!values.length) return [];
    return dailyPointsFromDailyValues(values, {
      timestamps,
      startDay: 1,
    });
  }

  function powerForecastDailyValues(response, summary) {
    const forecastResponse = response && response.forecast ? response.forecast : null;
    const forecast = forecastResponse && forecastResponse.forecasts
      ? forecastResponse.forecasts[0]
      : null;
    const point = forecast && Array.isArray(forecast.point) ? forecast.point : [];
    const coveredDays = summary.forecast.covered_days == null
      ? point.length
      : Math.max(0, Math.min(point.length, summary.forecast.covered_days));
    const extrapolatedDays = Math.max(0, summary.forecast.extrapolated_days || 0);
    const values = point.slice(0, coveredDays);
    for (let index = 0; index < extrapolatedDays; index += 1) {
      values.push(summary.forecast.extrapolated_daily_kwh || 0);
    }
    return values;
  }

  function buildPowerForecastCumulativeSeries(response, summary) {
    const startDay = summary.observed.days || summary.period.current_day || 0;
    const values = powerForecastDailyValues(response, summary);
    const future = cumulativePointsFromDailyValues(values, {
      initialKwh: summary.observed.kwh,
      startDay: startDay + 1,
    });
    return [{
      day: startDay,
      timestamp: summary.observed.end_timestamp,
      kwh: summary.observed.kwh,
    }].concat(future);
  }

  function buildPowerForecastDailySeries(response, summary) {
    const startDay = summary.observed.days || summary.period.current_day || 0;
    return dailyPointsFromDailyValues(powerForecastDailyValues(response, summary), {
      startDay: startDay + 1,
    });
  }

  function powerForecastCoveredDays(summary, pointLength) {
    return summary.forecast.covered_days == null
      ? pointLength
      : Math.max(0, Math.min(pointLength, summary.forecast.covered_days));
  }

  function buildPowerForecastInterval(response, summary, options = {}) {
    const forecastResponse = response && response.forecast ? response.forecast : null;
    const forecast = forecastResponse && forecastResponse.forecasts
      ? forecastResponse.forecasts[0]
      : null;
    const quantiles = forecast && forecast.quantiles ? forecast.quantiles : null;
    const bandKeys = intervalKeys(quantiles, options.intervalBand);
    if (!bandKeys) return null;
    const low = Array.isArray(quantiles[bandKeys.low]) ? quantiles[bandKeys.low] : [];
    const high = Array.isArray(quantiles[bandKeys.high]) ? quantiles[bandKeys.high] : [];
    const pointLength = Array.isArray(forecast.point) ? forecast.point.length : 0;
    const coveredDays = powerForecastCoveredDays(summary, pointLength);
    const usableDays = Math.min(coveredDays, low.length, high.length);
    if (usableDays <= 0) return null;

    const startDay = summary.observed.days || summary.period.current_day || 0;
    const lowPoints = [{ day: startDay, timestamp: summary.observed.end_timestamp, kwh: summary.observed.kwh }];
    const highPoints = [{ day: startDay, timestamp: summary.observed.end_timestamp, kwh: summary.observed.kwh }];
    let lowTotal = summary.observed.kwh;
    let highTotal = summary.observed.kwh;
    for (let index = 0; index < usableDays; index += 1) {
      lowTotal += positiveFiniteValue(low[index]);
      highTotal += positiveFiniteValue(high[index]);
      lowPoints.push({ day: startDay + index + 1, timestamp: null, kwh: lowTotal });
      highPoints.push({ day: startDay + index + 1, timestamp: null, kwh: highTotal });
    }
    return {
      id: "forecast_interval",
      label: forecastIntervalLabel(bandKeys),
      low_points: lowPoints,
      high_points: highPoints,
      quantiles: { low: bandKeys.low, high: bandKeys.high },
    };
  }

  function buildPowerForecastDailyInterval(response, summary, options = {}) {
    const forecastResponse = response && response.forecast ? response.forecast : null;
    const forecast = forecastResponse && forecastResponse.forecasts
      ? forecastResponse.forecasts[0]
      : null;
    const quantiles = forecast && forecast.quantiles ? forecast.quantiles : null;
    const bandKeys = intervalKeys(quantiles, options.intervalBand);
    if (!bandKeys) return null;
    const low = Array.isArray(quantiles[bandKeys.low]) ? quantiles[bandKeys.low] : [];
    const high = Array.isArray(quantiles[bandKeys.high]) ? quantiles[bandKeys.high] : [];
    const pointLength = Array.isArray(forecast.point) ? forecast.point.length : 0;
    const usableDays = Math.min(powerForecastCoveredDays(summary, pointLength), low.length, high.length);
    if (usableDays <= 0) return null;

    const startDay = summary.observed.days || summary.period.current_day || 0;
    return {
      id: "forecast_interval",
      label: forecastIntervalLabel(bandKeys),
      low_points: low.slice(0, usableDays).map((value, index) => ({
        day: startDay + index + 1,
        timestamp: null,
        kwh: positiveFiniteValue(value),
      })),
      high_points: high.slice(0, usableDays).map((value, index) => ({
        day: startDay + index + 1,
        timestamp: null,
        kwh: positiveFiniteValue(value),
      })),
      quantiles: { low: bandKeys.low, high: bandKeys.high },
    };
  }

  function buildPowerGroundTruthCumulativeSeries(response, originalSeries, period, billingWindow) {
    const forecastResponse = response && response.forecast ? response.forecast : null;
    const context = forecastResponse && forecastResponse.context ? forecastResponse.context : null;
    if (!context || context.mode !== "range") return null;

    const forecast = (forecastResponse.forecasts || [])[0];
    const original = forecast
      ? originalSeriesById(originalSeries).get(String(forecast.id))
      : null;
    const values = original && Array.isArray(original.values) ? original.values : [];
    const timestamps = original && original.timestamps && original.timestamps.length === values.length
      ? original.timestamps
      : null;
    if (!values.length || !timestamps) return null;

    const year = integerOrNull(period.year);
    const month = integerOrNull(period.month);
    const daysInMonth = integerOrNull(period.days_in_month);
    const monthStart = utcDayMillis(year, month, 1);
    const monthEnd = utcDayMillis(year, month, daysInMonth);
    const observedStart = timestampDayMillis(billingWindow.start_timestamp) || monthStart;
    const observedEnd = timestampDayMillis(billingWindow.end_timestamp);
    if (monthStart == null || monthEnd == null || observedStart == null || observedEnd == null) {
      return null;
    }
    if (observedEnd < monthStart || observedEnd > monthEnd) return null;

    const entries = timestamps.map((timestamp, index) => ({
      millis: timestampDayMillis(timestamp),
      value: positiveFiniteValue(values[index]),
    })).filter((entry) => entry.millis != null);

    const futureEntries = entries.filter((entry) => (
      entry.millis > observedEnd && entry.millis >= monthStart && entry.millis <= monthEnd
    ));
    if (!futureEntries.length) return null;

    const gtEnd = Math.max(...futureEntries.map((entry) => entry.millis));
    const included = entries.filter((entry) => (
      entry.millis >= observedStart
      && entry.millis >= monthStart
      && entry.millis <= gtEnd
      && entry.millis <= monthEnd
    ));
    if (!included.length) return null;

    let total = 0;
    const points = included.map((entry) => {
      total += entry.value;
      return {
        day: new Date(entry.millis).getUTCDate(),
        timestamp: dateOnlyFromMillis(entry.millis),
        kwh: total,
      };
    });
    return {
      points,
      days: included.length,
      future_days: futureEntries.length,
      start_timestamp: dateOnlyFromMillis(observedStart),
      end_timestamp: dateOnlyFromMillis(gtEnd),
      complete_month: gtEnd >= monthEnd,
    };
  }

  function buildPowerGroundTruthDailySeries(response, originalSeries, period, billingWindow) {
    const forecastResponse = response && response.forecast ? response.forecast : null;
    const context = forecastResponse && forecastResponse.context ? forecastResponse.context : null;
    if (!context || context.mode !== "range") return null;

    const forecast = (forecastResponse.forecasts || [])[0];
    const original = forecast
      ? originalSeriesById(originalSeries).get(String(forecast.id))
      : null;
    const values = original && Array.isArray(original.values) ? original.values : [];
    const timestamps = original && original.timestamps && original.timestamps.length === values.length
      ? original.timestamps
      : null;
    if (!values.length || !timestamps) return null;

    const year = integerOrNull(period.year);
    const month = integerOrNull(period.month);
    const daysInMonth = integerOrNull(period.days_in_month);
    const monthStart = utcDayMillis(year, month, 1);
    const monthEnd = utcDayMillis(year, month, daysInMonth);
    const observedStart = timestampDayMillis(billingWindow.start_timestamp) || monthStart;
    const observedEnd = timestampDayMillis(billingWindow.end_timestamp);
    if (monthStart == null || monthEnd == null || observedStart == null || observedEnd == null) {
      return null;
    }
    if (observedEnd < monthStart || observedEnd > monthEnd) return null;

    const entries = timestamps.map((timestamp, index) => ({
      millis: timestampDayMillis(timestamp),
      value: positiveFiniteValue(values[index]),
    })).filter((entry) => entry.millis != null);

    const futureEntries = entries.filter((entry) => (
      entry.millis > observedEnd && entry.millis >= monthStart && entry.millis <= monthEnd
    ));
    if (!futureEntries.length) return null;

    const gtEnd = Math.max(...futureEntries.map((entry) => entry.millis));
    const included = entries.filter((entry) => (
      entry.millis >= observedStart
      && entry.millis >= monthStart
      && entry.millis <= gtEnd
      && entry.millis <= monthEnd
    ));
    if (!included.length) return null;

    return {
      points: included.map((entry) => ({
        day: new Date(entry.millis).getUTCDate(),
        timestamp: dateOnlyFromMillis(entry.millis),
        kwh: entry.value,
      })),
    };
  }

  function buildPowerGroundTruthSummary(response, originalSeries, period, billingWindow) {
    const series = buildPowerGroundTruthCumulativeSeries(
      response,
      originalSeries,
      period,
      billingWindow,
    );
    if (!series || !series.points.length) return null;
    return {
      kwh: series.points[series.points.length - 1].kwh,
      days: series.days,
      future_days: series.future_days,
      start_timestamp: series.start_timestamp,
      end_timestamp: series.end_timestamp,
      complete_month: series.complete_month,
    };
  }

  function buildPowerCumulativeChart(response, originalSeries, summary, options = {}) {
    const observed = buildPowerObservedCumulativeSeries(
      response,
      summary.period,
      summary.period.billing_window || {},
    );
    const forecast = buildPowerForecastCumulativeSeries(response, summary);
    const interval = buildPowerForecastInterval(response, summary, options);
    const gt = buildPowerGroundTruthCumulativeSeries(
      response,
      originalSeries,
      summary.period,
      summary.period.billing_window || {},
    );
    const series = [
      { id: "observed", label: "현재 누적", points: observed },
      { id: "forecast", label: "예측 누적", points: forecast },
    ];
    if (gt && gt.points.length) {
      series.push({ id: "ground_truth", label: "실제 누적(GT)", points: gt.points });
    }
    const intervalPoints = interval
      ? interval.low_points.concat(interval.high_points)
      : [];
    const allPoints = series.flatMap((item) => item.points).concat(intervalPoints);
    const maxKwh = Math.max(1, ...allPoints.map((point) => point.kwh));
    const maxDay = summary.period.days_in_month
      || Math.max(1, ...allPoints.map((point) => point.day));
    return { mode: "cumulative", series, interval, max_day: maxDay, max_kwh: maxKwh };
  }

  function buildPowerDailyChart(response, originalSeries, summary, options = {}) {
    const observed = buildPowerObservedDailySeries(
      response,
      summary.period,
      summary.period.billing_window || {},
    );
    const forecast = buildPowerForecastDailySeries(response, summary);
    const interval = buildPowerForecastDailyInterval(response, summary, options);
    const gt = buildPowerGroundTruthDailySeries(
      response,
      originalSeries,
      summary.period,
      summary.period.billing_window || {},
    );
    const series = [
      { id: "observed", label: "관측 일별", points: observed },
      { id: "forecast", label: "예측 일별", points: forecast },
    ];
    if (gt && gt.points.length) {
      series.push({ id: "ground_truth", label: "실제 일별(GT)", points: gt.points });
    }
    const intervalPoints = interval
      ? interval.low_points.concat(interval.high_points)
      : [];
    const allPoints = series.flatMap((item) => item.points).concat(intervalPoints);
    const maxKwh = Math.max(1, ...allPoints.map((point) => point.kwh));
    const maxDay = summary.period.days_in_month
      || Math.max(1, ...allPoints.map((point) => point.day));
    return { mode: "daily", series, interval, max_day: maxDay, max_kwh: maxKwh };
  }

  function buildPowerMonthlySummary(response, originalSeries = [], options = {}) {
    if (!response || response.usecase_id !== "power_tax_forecast") return null;
    const raw = response.raw || {};
    const usage = raw.usage || {};
    const bill = raw.bill || {};
    const period = raw.period || {};
    const billingWindow = raw.billing_window || period.billing_window || {};
    const observedKwh = numberOrNull(usage.observed_kwh);
    const projectedMonthKwh = numberOrNull(usage.projected_month_kwh);
    if (observedKwh == null || projectedMonthKwh == null) return null;

    const contract = bill.contract || {};
    const season = bill.season || period.season || {};
    const nextTier = bill.next_tier || null;
    const summary = {
      period: {
        year: integerOrNull(period.year),
        month: integerOrNull(period.month),
        days_in_month: integerOrNull(period.days_in_month),
        current_day: integerOrNull(period.current_day),
        remaining_days: integerOrNull(period.remaining_days),
        season_label: season.label || "",
        contract_label: contract.label || "주택용",
        billing_window: billingWindow,
      },
      observed: {
        kwh: observedKwh,
        days: integerOrNull(billingWindow.observed_days) || integerOrNull(period.current_day),
        start_timestamp: billingWindow.start_timestamp || null,
        end_timestamp: billingWindow.end_timestamp || null,
      },
      forecast: {
        window_kwh: numberOrNull(usage.forecast_window_kwh),
        covered_kwh: numberOrNull(usage.forecast_covered_kwh),
        covered_days: integerOrNull(usage.forecast_covered_days),
        horizon_days: integerOrNull(usage.forecast_horizon_days),
        extrapolated_kwh: numberOrNull(usage.extrapolated_kwh),
        extrapolated_days: integerOrNull(usage.extrapolated_days),
        extrapolated_daily_kwh: numberOrNull(usage.extrapolated_daily_kwh),
        projected_month_kwh: projectedMonthKwh,
        remaining_days: integerOrNull(usage.remaining_days),
      },
      tariff: {
        active_tier: bill.active_tier || response.label || "",
        next_tier: nextTier ? nextTier.tier || "" : "",
        next_tier_remaining_kwh: nextTier ? numberOrNull(nextTier.remaining_kwh) : null,
        tier_schedule: normalizePowerTierSchedule(bill.tier_schedule),
      },
    };
    summary.ground_truth = buildPowerGroundTruthSummary(
      response,
      originalSeries,
      period,
      billingWindow,
    );
    summary.charts = {
      daily: buildPowerDailyChart(response, originalSeries, summary, options),
      cumulative: buildPowerCumulativeChart(response, originalSeries, summary, options),
    };
    summary.chart = summary.charts.cumulative;
    return summary;
  }

  function buildForecastTraces(response, originalSeries = []) {
    const traces = [];
    const context = response.context || null;
    const echoesById = new Map((response.input_echo || []).map((item) => [item.id, item]));
    for (const forecast of response.forecasts || []) {
      const echo = echoesById.get(forecast.id);
      const history = {
        values: echo ? echo.values || [] : [],
        timestamps: echo ? echo.timestamps || null : null,
      };
      const point = forecast.point || [];
      const { xHistory, xForecast } = axisValues(history, forecast, context, forecast.id);
      const label = forecast.name || forecast.id;
      traces.push({
        type: "scatter",
        mode: "lines",
        name: `${label} history`,
        x: xHistory,
        y: history.values,
        meta: { role: "history", seriesId: forecast.id },
      });
      const bandKeys = intervalKeys(forecast.quantiles);
      if (bandKeys) {
        const low = forecast.quantiles[bandKeys.low] || [];
        const high = forecast.quantiles[bandKeys.high] || [];
        if (low.length === point.length && high.length === point.length) {
          traces.push({
            type: "scatter",
            mode: "lines",
            name: `${label} q${bandKeys.low}-q${bandKeys.high}`,
            x: xForecast.concat(xForecast.slice().reverse()),
            y: high.concat(low.slice().reverse()),
            fill: "toself",
            line: { width: 0 },
            hoverinfo: "skip",
            meta: { role: "interval", seriesId: forecast.id },
          });
        }
      }
      traces.push({
        type: "scatter",
        mode: "lines",
        name: `${label} forecast`,
        x: xForecast,
        y: point,
        line: { dash: "solid" },
        meta: { role: "forecast", seriesId: forecast.id },
      });
    }
    return traces.concat(buildGroundTruthTraces(response, originalSeries));
  }

  function buildInputContextTraces(series, context) {
    const traces = [];
    for (const [index, item] of (series || []).entries()) {
      const values = item.values || [];
      const startIndex = Number.isInteger(item.startIndex) && item.startIndex >= 0
        ? item.startIndex
        : 0;
      const timestamps = item.timestamps && item.timestamps.length === values.length
        ? item.timestamps
        : null;
      const xFull = timestamps || values.map((_value, index) => startIndex + index);
      traces.push({
        type: "scatter",
        mode: "lines",
        name: item.name || seriesKey(item),
        x: xFull,
        y: values,
        opacity: item.enabled ? 0.38 : 0.18,
        line: { width: 1 },
        meta: { role: "input-full", seriesId: seriesKey(item), seriesIndex: index, startIndex },
      });
      if (!item.enabled || !context || context.mode === "full") continue;
      const selected = applyContextSelection(values, timestamps, context);
      const xSelected = selected.timestamps || selected.values.map(
        (_value, index) => selected.startIndex + index,
      );
      const showMarkers = selected.values.length <= 120;
      traces.push({
        type: "scatter",
        mode: showMarkers ? "lines+markers" : "lines",
        name: `${item.name || seriesKey(item)} context`,
        x: xSelected,
        y: selected.values,
        opacity: 1,
        line: { width: 3 },
        marker: { size: showMarkers ? 4 : 0 },
        meta: {
          role: "input-context",
          seriesId: seriesKey(item),
          seriesIndex: index,
          startIndex: selected.startIndex,
        },
      });
    }
    return traces;
  }

  function parseDateMillis(value) {
    const millis = Date.parse(value);
    return Number.isFinite(millis) ? millis : null;
  }

  function displayLabelFromTimestamp(value) {
    if (typeof value === "string") {
      const dateMatch = /^(\d{4}-\d{2}-\d{2})/.exec(value);
      if (dateMatch) return dateMatch[1];
      if (value.trim()) return value;
    }
    const millis = Date.parse(value);
    return Number.isFinite(millis) ? dateOnlyFromMillis(millis) : null;
  }

  function compactDateRange(startLabel, endLabel) {
    if (
      /^\d{4}-\d{2}-\d{2}$/.test(startLabel) &&
      /^\d{4}-\d{2}-\d{2}$/.test(endLabel)
    ) {
      if (startLabel.slice(0, 8) === endLabel.slice(0, 8)) {
        return `${startLabel}~${endLabel.slice(8)}`;
      }
      if (startLabel.slice(0, 5) === endLabel.slice(0, 5)) {
        return `${startLabel}~${endLabel.slice(5)}`;
      }
    }
    return `${startLabel}~${endLabel}`;
  }

  function timestampLabelsForRange(series, start, end) {
    const selected = enabledSeries(series);
    const length = minSeriesLength(selected);
    if (end > length) return null;
    const timestamped = selected.find((item) => (
      item.timestamps && item.timestamps.length === (item.values || []).length
    ));
    if (!timestamped) return null;
    const startLabel = displayLabelFromTimestamp(timestamped.timestamps[start]);
    const endLabel = displayLabelFromTimestamp(timestamped.timestamps[end - 1]);
    if (!startLabel || !endLabel) return null;
    return { startLabel, endLabel };
  }

  function formatContextRangeDisplay(series, context) {
    const start = integerOrNull(context && context.startIndex);
    const end = integerOrNull(context && context.endIndex);
    if (start == null || end == null || start < 0 || end <= start) {
      return {
        hasDates: false,
        primary: "invalid range",
        secondary: "",
        compact: "invalid range",
        full: "invalid range",
      };
    }

    const last = end - 1;
    const count = end - start;
    const indexText = `idx ${start}-${last}`;
    const countText = `n=${count}`;
    const labels = timestampLabelsForRange(series, start, end);
    if (!labels) {
      const fallback = `${indexText} · ${countText}`;
      return {
        hasDates: false,
        primary: fallback,
        secondary: countText,
        compact: fallback,
        full: fallback,
      };
    }

    const fullRange = `${labels.startLabel}~${labels.endLabel}`;
    const compactRange = compactDateRange(labels.startLabel, labels.endLabel);
    return {
      hasDates: true,
      primary: fullRange,
      secondary: `${indexText} · ${countText}`,
      compact: `${compactRange} · ${indexText}`,
      full: `${fullRange} · ${indexText} · ${countText}`,
    };
  }

  function rangeAxisBounds(series, context) {
    if (!context || context.mode !== "range") return null;
    const start = Number(context.startIndex);
    const end = Number(context.endIndex);
    const selected = enabledSeries(series);
    const length = minSeriesLength(selected);
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start) {
      return null;
    }
    if (end > length) return null;

    const timestamped = selected.find((item) => (
      item.timestamps && item.timestamps.length === (item.values || []).length
    ));
    if (timestamped) {
      const timestamps = timestamped.timestamps.slice(0, length);
      const millis = timestamps.map(parseDateMillis);
      if (millis.every((value) => value != null)) {
        return {
          x0: timestamps[start],
          x1: timestamps[end - 1],
          xMid: timestamps[Math.floor((start + end - 1) / 2)],
          axisType: "date",
        };
      }
      return {
        x0: timestamps[start],
        x1: timestamps[end - 1],
        xMid: timestamps[Math.floor((start + end - 1) / 2)],
        axisType: "category",
      };
    }

    return {
      x0: start - 0.5,
      x1: end - 0.5,
      xMid: (start + end - 1) / 2,
      axisType: "linear",
    };
  }

  function rangeFromSelectedPoints(points) {
    const indexes = [];
    for (const point of points || []) {
      const meta = point.data && point.data.meta ? point.data.meta : {};
      const pointIndex = Number.isInteger(point.pointIndex)
        ? point.pointIndex
        : point.pointNumber;
      if (!Number.isInteger(pointIndex)) continue;
      const startIndex = Number.isInteger(meta.startIndex) ? meta.startIndex : 0;
      indexes.push(startIndex + pointIndex);
    }
    if (!indexes.length) {
      return { ok: false, error: "No selectable points.", startIndex: null, endIndex: null };
    }
    return {
      ok: true,
      error: "",
      startIndex: Math.min(...indexes),
      endIndex: Math.max(...indexes) + 1,
    };
  }

  function buildForecastRequest(series, options) {
    const selected = enabledSeries(series);
    const resolved = resolveContextSpec(selected, options);
    if (!resolved.ok) throw new Error(resolved.error);
    const request = {
      series: selected.map((item) => {
        const selectedContext = applyContextSelection(
          item.values || [],
          item.timestamps || null,
          resolved.context,
        );
        const out = {
          id: seriesKey(item),
          name: item.name,
          values: selectedContext.values,
        };
        if (selectedContext.timestamps) out.timestamps = selectedContext.timestamps;
        return out;
      }),
      horizon: options.horizon,
      quantiles: options.quantiles,
      target: options.target || "value",
      model_options: options.modelOptions || {},
      context: apiContext(resolved.context),
    };
    if (options.modelId) request.model_id = options.modelId;
    return request;
  }

  function buildTemperatureAnomalyUsecaseRequest(series, options) {
    const selected = enabledSeries(series);
    if (!selected.length) throw new Error("Select at least one series.");
    const target = selected.find((item) => (
      options.targetSeriesId != null && seriesKey(item) === String(options.targetSeriesId)
    )) || selected.find((item) => (
      options.targetSeriesName && item.name === options.targetSeriesName
    )) || selected[0];
    const start = Number(options.targetStartIndex);
    const end = Number(options.targetEndIndex);
    const contextLength = Number(options.contextLength);
    if (!Number.isInteger(start) || !Number.isInteger(end) || end <= start) {
      throw new Error("Select a non-empty anomaly target range.");
    }
    if (!Number.isInteger(contextLength) || contextLength <= 0) {
      throw new Error("Anomaly detection requires a non-empty context window.");
    }
    if (!Array.isArray(target.values) || end > target.values.length) {
      throw new Error("Anomaly target range is outside the selected series.");
    }
    const modelOptions = { ...(options.modelOptions || {}) };
    delete modelOptions.temperature_context;
    const minBreachC = Number(options.minBreachC);
    const temperatureContext = temperatureContextWithMinBreach(
      options.temperatureContext,
      minBreachC,
    );
    const request = {
      series: selected.map((item) => {
        const out = {
          id: seriesKey(item),
          name: item.name || "",
          values: Array.isArray(item.values) ? item.values.slice() : [],
        };
        if (item.timestamps && item.timestamps.length === out.values.length) {
          out.timestamps = item.timestamps.slice();
        }
        return out;
      }),
      target_start_index: start,
      target_end_index: end,
      context_length: contextLength,
      quantiles: options.quantiles,
      target_series_id: seriesKey(target),
      target_series_name: target.name || "",
      temperature_context: temperatureContext,
      model_options: modelOptions,
    };
    if (Number.isFinite(minBreachC) && minBreachC >= 0) request.min_breach_c = minBreachC;
    if (options.modelId) request.model_id = options.modelId;
    return request;
  }

  return {
    applyContextSelection,
    applyContextWindow,
    buildGroundTruthTraces,
    buildPowerMonthlySummary,
    buildForecastRequest,
    forecastIntervalOptions,
    buildTemperatureAnomalyUsecaseRequest,
    buildForecastTraces,
    buildInputContextTraces,
    brushToIndexSpan,
    countGroundTruthPoints,
    formatContextRangeDisplay,
    mergeDrawnSeries,
    normalizeDrawPoints,
    nearestQuantileKey,
    normalizeContextMode,
    parseJsonObject,
    parseNonNegativeNumber,
    parsePositiveInteger,
    parseQuantiles,
    parseSeriesValues,
    quantileKey,
    rangeAxisBounds,
    rangeFromSelectedPoints,
    replaceSeriesSpan,
    resampleDrawnSeries,
    resolveContextSpec,
    summarizeSeries,
    validateEditSpan,
  };
});
