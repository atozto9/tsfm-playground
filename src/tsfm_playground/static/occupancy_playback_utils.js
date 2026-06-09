// See docs/occupancy.md for the occupancy usecase architecture + extension guide.
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  root.TSFMOccupancyPlayback = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  // Pure helpers for the occupancy real-time playback. The chart is rendered ONCE; per frame the
  // controller only Plotly.relayout()s a cursor line + a "future" mask (and optionally the x-window),
  // so cost is O(1) per frame regardless of the timeline length.

  function median(nums) {
    if (!nums.length) return 1;
    const s = nums.slice().sort((a, b) => a - b);
    const m = Math.floor(s.length / 2);
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  }

  // Build the playback timeline from the chart x grid. REAL timestamp_unix is epoch SECONDS; convert to
  // MILLISECONDS so the cursor/mask/range share the chart's Plotly DATE axis (raw seconds would be read
  // as ms -> ~1970). An INDEX-surrogate timestamp_unix (0..N-1) stays a plain index. When timestamp_unix
  // is absent, parse ISO timestamp strings the same way occupancy_utils.hasRealTimestamps accepts them.
  function isIndexSurrogate(u) {
    if (!Array.isArray(u) || u.length === 0) return false;
    for (let i = 0; i < u.length; i += 1) { if (Number(u[i]) !== i) return false; }
    return true;
  }
  function parsedTimestampMs(values, expectedLength) {
    if (!Array.isArray(values) || values.length === 0) return null;
    if (expectedLength > 0 && values.length !== expectedLength) return null;
    const xs = values.map((value) => Date.parse(value));
    return xs.every((value) => !Number.isNaN(value)) ? xs : null;
  }
  function playbackTimeline(steps) {
    const seriesLength = steps && Array.isArray(steps.p_occupy) ? steps.p_occupy.length : 0;
    const ts = steps && steps.timestamp_unix;
    let xs;
    let realTime = false;
    if (Array.isArray(ts) && ts.length && !isIndexSurrogate(ts)) {
      xs = ts.map((v) => Number(v) * 1000);
      realTime = true;
    } else {
      xs = parsedTimestampMs(steps && steps.timestamp, seriesLength);
      if (xs) realTime = true;
      else xs = Array.from({ length: seriesLength }, (_v, i) => i);
    }
    const n = xs.length;
    const diffs = [];
    for (let i = 1; i < n; i += 1) diffs.push(xs[i] - xs[i - 1]);
    return {
      xs,
      n,
      t0: n ? xs[0] : 0,
      t1: n ? xs[n - 1] : 0,
      stepDt: diffs.length ? median(diffs) : 1,
      realTime,
    };
  }

  // Clamp an accumulated fractional step to a concrete {index, x}.
  function frameAt(timeline, frac) {
    if (!timeline || timeline.n <= 0) return { index: 0, x: 0 };
    const f = Math.max(0, Math.min(timeline.n - 1, frac));
    const index = Math.round(f);
    return { index, x: timeline.xs[index] };
  }

  // Advance the fractional-step cursor by wall-clock dtMs at `speed` (msPerStep = display cadence at 1x).
  function advanceFrac(frac, dtMs, speed, msPerStep) {
    const ms = msPerStep > 0 ? msPerStep : 1;
    return frac + (dtMs * speed) / ms;
  }

  function compactNumber(value) {
    if (!Number.isFinite(value)) return "--";
    if (Math.abs(value - Math.round(value)) < 0.05) return String(Math.round(value));
    if (Math.abs(value) >= 10) return String(Math.round(value));
    return String(Math.round(value * 10) / 10);
  }

  function dataDurationLabel(ms) {
    const seconds = Number(ms) / 1000;
    if (!Number.isFinite(seconds) || seconds <= 0) return "0초";
    if (seconds < 60) return `${compactNumber(seconds)}초`;
    const minutes = Math.max(1, Math.round(seconds / 60));
    if (minutes < 60) return `${minutes}분`;
    const hours = Math.floor(minutes / 60);
    const remainder = minutes % 60;
    return remainder ? `${hours}시간 ${remainder}분` : `${hours}시간`;
  }

  function playbackRateLabel(speed, msPerStep, timeline) {
    const cadence = msPerStep > 0 ? msPerStep : 1;
    const stepPerSecond = (Number(speed) || 0) * 1000 / cadence;
    if (!timeline || !timeline.realTime || !(timeline.stepDt > 0)) {
      return `초당 ${compactNumber(stepPerSecond)} step`;
    }
    return `1초 ≈ ${dataDurationLabel(timeline.stepDt * stepPerSecond)}`;
  }

  function cursorShape(x, color) {
    return {
      type: "line", xref: "x", x0: x, x1: x, yref: "paper", y0: 0, y1: 1,
      line: { color: color || "#444444", width: 1.6 }, layer: "above",
    };
  }

  function futureMaskShape(x, xmax, color) {
    return {
      type: "rect", xref: "x", x0: x, x1: xmax, yref: "paper", y0: 0, y1: 1,
      fillcolor: color || "rgba(130, 130, 130, 0.10)", line: { width: 0 }, layer: "above",
    };
  }

  // First door step index in the half-open span (min(a,b), max(a,b)] — used to flash a pulse as the
  // cursor advances past a door/contact event between frames. doorIdxs is small + sorted.
  function doorCrossing(doorIdxs, a, b) {
    if (!doorIdxs || !doorIdxs.length) return -1;
    const lo = Math.min(a, b);
    const hi = Math.max(a, b);
    for (let k = 0; k < doorIdxs.length; k += 1) {
      const d = doorIdxs[k];
      if (d > lo && d <= hi) return d;
    }
    return -1;
  }

  // Follow-window x-range: the last `windowSteps` up to the cursor, or null for the full view.
  function windowRange(timeline, x, follow, windowSteps) {
    if (!follow || !windowSteps || windowSteps <= 0 || !timeline) return null;
    const span = timeline.t1 - timeline.t0;
    const w = windowSteps * timeline.stepDt;
    if (!(w > 0) || w >= span) return [timeline.t0, timeline.t1]; // window covers (or exceeds) the whole range
    // a fixed-WIDTH window ending at the cursor, SHIFTED to stay inside [t0,t1] so it never collapses to
    // zero width at the start (x===t0 used to give [t0,t0]) nor runs past the end.
    let lo = x - w;
    let hi = x;
    if (lo < timeline.t0) { lo = timeline.t0; hi = timeline.t0 + w; }
    if (hi > timeline.t1) { hi = timeline.t1; lo = timeline.t1 - w; }
    return [lo, hi];
  }

  // Leading-edge "active now" glow opacity for the sensor panel. Bounded [0.12, 0.32]; reduced-motion or
  // paused -> a static value; playing -> a gentle breathing (sin). PURE (now is performance.now() ms).
  function glowOpacity(now, playing, reduced) {
    if (reduced) return 0.22;
    if (!playing) return 0.12;
    return 0.18 + 0.14 * Math.abs(Math.sin(Number(now) / 520));
  }

  return {
    median, playbackTimeline, frameAt, advanceFrac, cursorShape, futureMaskShape, windowRange,
    doorCrossing, glowOpacity, playbackRateLabel,
  };
});
