// See docs/occupancy.md for the occupancy usecase architecture + extension guide.
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  root.TSFMOccupancyUtils = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  // Fallback colors (app.js overrides these with CSS-variable values resolved via getCssVar).
  const DEFAULT_COLORS = {
    band: "rgba(168, 192, 224, 0.55)",
    line: "#1f4e79",
    enter: "#2e7d32",
    leave: "#c62828",
    other: "#7f3f98",
    stayFill: "rgba(158, 158, 158, 0.20)",
    stayLine: "#9e9e9e",
  };

  // Cap the rendered point count of the CONTINUOUS curves (p_occupy + event probabilities) so a
  // realistic 2-3 week timeline (~4000-6000+ steps) stays smooth. GT band shapes, door verticals and
  // GT marks stay FULL-resolution (they are sparse and must keep exact positions).
  const MAX_DISPLAY_POINTS = 6000;

  function strideStep(n) {
    return Math.max(1, Math.floor(n / MAX_DISPLAY_POINTS));
  }

  function decimate(arr, step) {
    if (step <= 1 || !Array.isArray(arr)) return arr;
    const out = [];
    for (let i = 0; i < arr.length; i += step) out.push(arr[i]);
    return out;
  }

  // Run-length-encode y_state(0/1) into contiguous occupied [x0, x1] spans.
  function occupiedSpans(x, yState) {
    const spans = [];
    let start = -1;
    for (let i = 0; i < yState.length; i += 1) {
      const on = Number(yState[i]) >= 0.5;
      if (on && start < 0) {
        start = i;
      } else if (!on && start >= 0) {
        spans.push([x[start], x[i]]);
        start = -1;
      }
    }
    if (start >= 0) spans.push([x[start], x[x.length - 1]]);
    return spans;
  }

  // GT occupied background band: ONE fill:'toself' trace, null-separated rectangles.
  function gtBandTrace(x, yState, colors) {
    const xs = [];
    const ys = [];
    occupiedSpans(x, yState).forEach(([x0, x1]) => {
      xs.push(x0, x0, x1, x1, null);
      ys.push(-0.02, 1.02, 1.02, -0.02, null);
    });
    return {
      type: "scatter",
      mode: "lines",
      x: xs,
      y: ys,
      fill: "toself",
      fillcolor: colors.band,
      line: { width: 0 },
      name: "GT occupied",
      hoverinfo: "skip",
      showlegend: true,
    };
  }

  // GT occupied background band as layout rectangles (bypasses styleTrace's toself fill clamp).
  function gtBandShapes(x, yState, colors) {
    return occupiedSpans(x, yState).map(([x0, x1]) => ({
      type: "rect",
      xref: "x",
      yref: "y",
      x0,
      x1,
      y0: -0.02,
      y1: 1.02,
      fillcolor: colors.band,
      line: { width: 0 },
      layer: "below",
    }));
  }

  function pOccupyTrace(x, pOccupy, colors) {
    return {
      type: "scattergl",
      mode: "lines",
      x,
      y: pOccupy,
      name: "p_occupy",
      line: { color: colors.line, width: 1.7 },
      hovertemplate: "p_occupy=%{y:.3f}<extra></extra>",
    };
  }

  // Door verticals colour-coded by GT event: green(enter)/red(leave)/purple(other).
  function doorTraces(x, steps, colors, options) {
    const opts = options || {};
    const door = steps.door_event_exists || [];
    const yEvent = steps.y_event || [];
    const defs = [
      [2, "door·enter", colors.enter],
      [1, "door·leave", colors.leave],
      [0, "door", colors.other],
    ];
    const traces = [];
    defs.forEach(([code, name, color]) => {
      const xs = [];
      const ys = [];
      for (let i = 0; i < door.length; i += 1) {
        if (Number(door[i]) > 0.5 && Number(yEvent[i]) === code) {
          xs.push(x[i], x[i], null);
          ys.push(-0.02, 1.02, null);
        }
      }
      if (xs.length) {
        const trace = {
          type: "scattergl",
          mode: "lines",
          x: xs,
          y: ys,
          line: { color, width: 0.8 },
          opacity: 0.5,
          name,
          hoverinfo: "skip",
          showlegend: !opts.yaxis,
        };
        if (opts.yaxis) trace.yaxis = opts.yaxis;
        traces.push(trace);
      }
    });
    return traces;
  }

  // Event sub-panel (yaxis2): p_stay fill, p_enter/p_leave lines (decimated to xStrided), GT ▲/▼ marks
  // (kept on the full grid `xFull` so event positions stay exact). `step` is the stride from buildOccupancyTraces.
  function eventPanelTraces(xFull, xStrided, step, steps, colors) {
    const traces = [];
    if (steps.p_stay) {
      traces.push({
        type: "scattergl",
        mode: "lines",
        x: xStrided,
        y: decimate(steps.p_stay, step),
        name: "stay",
        yaxis: "y2",
        line: { color: colors.stayLine, width: 0.8 },
        fill: "tozeroy",
        fillcolor: colors.stayFill,
        hovertemplate: "stay=%{y:.3f}<extra></extra>",
      });
    }
    [
      ["p_enter", "enter", colors.enter],
      ["p_leave", "leave", colors.leave],
    ].forEach(([key, name, color]) => {
      if (steps[key]) {
        traces.push({
          type: "scattergl",
          mode: "lines",
          x: xStrided,
          y: decimate(steps[key], step),
          name,
          yaxis: "y2",
          line: { color, width: 1.2 },
        });
      }
    });
    [
      [2, "triangle-up", colors.enter, "GT enter"],
      [1, "triangle-down", colors.leave, "GT leave"],
    ].forEach(([code, symbol, color, name]) => {
      const door = steps.door_event_exists || [];
      const yEvent = steps.y_event || [];
      const xs = [];
      const ys = [];
      for (let i = 0; i < door.length; i += 1) {
        if (Number(door[i]) > 0.5 && Number(yEvent[i]) === code) {
          xs.push(xFull[i]);
          ys.push(1.05);
        }
      }
      if (xs.length) {
        traces.push({
          type: "scattergl",
          mode: "markers",
          x: xs,
          y: ys,
          yaxis: "y2",
          name,
          hoverinfo: "skip",
          marker: { symbol, size: 9, color },
        });
      }
    });
    return traces;
  }

  function hasEventPanel(steps) {
    return Boolean(steps && steps.p_stay && steps.p_enter && steps.p_leave);
  }

  // REAL timestamps vs a synthesized 0..N-1 index surrogate. validate_sample_frame fills a missing
  // timestamp_unix with arange(0..N-1) (the decision index) so drag/click x-resolution still works; that
  // surrogate is NOT time. Treating it as a DATE axis put the window at 1970 and made the per-frame
  // xaxis.range/type/tick relayout THRASH (the flicker). We detect the surrogate by its defining shape --
  // the array IS the row index (u[i] === i): strictly consecutive integers from 0. Real decision steps are
  // spaced ~300s apart, so they never look like 0,1,2,.. (no false positive even for an early-epoch start).
  // The live adapter now emits real epoch seconds, so live mode is a date axis; this only makes the
  // no-timestamp fallback render as a clean index axis instead of 1970.
  function isIndexSurrogate(u) {
    if (!Array.isArray(u) || u.length === 0) return false;
    for (let i = 0; i < u.length; i += 1) { if (Number(u[i]) !== i) return false; }
    return true;
  }
  function hasRealTimestamps(steps) {
    if (!steps) return false;
    const u = steps.timestamp_unix;
    if (Array.isArray(u) && u.length) return !isIndexSurrogate(u);
    const t = steps.timestamp;          // no unix but ISO strings present -> real (parseable) dates
    return Array.isArray(t) && t.length > 0 && !Number.isNaN(Date.parse(t[0]));
  }

  // The fixed display window in epoch MILLISECONDS (Plotly date-axis basis). Locking the axis to this
  // range stops autorange/playback from ever expanding the view (the old bug placed the cursor at 1970
  // because the date axis read raw timestamp_unix SECONDS as milliseconds). Returns null when there are
  // no REAL timestamps (index surrogate) so the caller skips the date axis entirely (no 1970 thrash).
  function lockedDateRange(steps) {
    if (!steps || !hasRealTimestamps(steps)) return null;
    const u = steps.timestamp_unix;
    if (Array.isArray(u) && u.length) return [Number(u[0]) * 1000, Number(u[u.length - 1]) * 1000];
    const t = steps.timestamp;
    if (Array.isArray(t) && t.length) {
      const a = Date.parse(t[0]);
      const b = Date.parse(t[t.length - 1]);
      if (!Number.isNaN(a) && !Number.isNaN(b)) return [a, b];
    }
    return null;
  }

  function xAxisValues(steps) {
    // Prefer timestamp_unix (epoch s -> UTC ms) so the curve x-grid uses the SAME basis as the playback
    // cursor + locked range (both timestamp_unix*1000) and the sensor panel. The naive-local ISO
    // `timestamp` would be parsed as BROWSER-LOCAL on the date axis -> a fixed UTC-offset shift between
    // the curves and the cursor (the "prediction lags the cursor" gap) in any non-UTC timezone.
    // Index-surrogate timestamp_unix (0..N-1) is NOT real time -> fall through to a plain 0..N-1 index so
    // the curve sits on the same linear axis the layout uses (no date axis, no 1970).
    if (steps.timestamp_unix && hasRealTimestamps(steps)) {
      return steps.timestamp_unix.map((v) => Number(v) * 1000);
    }
    if (!steps.timestamp_unix) {
      const ts = steps.timestamp;
      if (Array.isArray(ts) && ts.length && ts.every((value) => value != null)) return ts;
    }
    return (steps.p_occupy || []).map((_value, index) => index);
  }

  function buildOccupancyTraces(steps, colors) {
    const palette = Object.assign({}, DEFAULT_COLORS, colors || {});
    const x = xAxisValues(steps);
    const step = strideStep(x.length);
    const xs = decimate(x, step);
    // Continuous curves are decimated to <= MAX_DISPLAY_POINTS; the GT band (layout shapes), door
    // verticals and GT marks stay full-resolution, indexed against the original (un-strided) x.
    const traces = [pOccupyTrace(xs, decimate(steps.p_occupy || [], step), palette)];
    doorTraces(x, steps, palette).forEach((trace) => traces.push(trace));
    if (hasEventPanel(steps)) {
      eventPanelTraces(x, xs, step, steps, palette).forEach((trace) => traces.push(trace));
    }
    return traces;
  }

  // Assemble layout shapes: GT band + 0.5 threshold + (optional) playback future-mask & cursor (LAST two,
  // so the controller can target them by shapes[len-1] (cursor) / shapes[len-2] (mask) in relayout).
  function occupancyShapes(steps, bandShapes, palette, playback) {
    const shapes = bandShapes.concat([
      {
        type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: 0.5, y1: 0.5,
        line: { color: "#888", width: 0.6, dash: "dot" },
      },
    ]);
    // Playback adds ONLY a cursor line (the LAST shape). Prediction traces are progressively REVEALED up
    // to the cursor by the controller (Plotly.restyle) -- no future-mask -- so the GT band stays full.
    if (playback && playback.x != null) {
      // reserve a fading "door pulse" BEFORE the cursor so the cursor stays the LAST shape (pulse = len-2);
      // the controller drives its opacity/x. Starts invisible.
      shapes.push(pulseShape(playback.x, playback.pulseColor));
      shapes.push(cursorShape(playback.x, playback.cursorColor || palette.line));
    }
    return shapes;
  }

  // playback cursor/mask shapes are inlined here (occupancy_playback_utils.js holds the JS-side controller
  // math); kept dependency-free so this module stays pure + Node-testable.
  function cursorShape(x, color) {
    return {
      type: "line", xref: "x", x0: x, x1: x, yref: "paper", y0: 0, y1: 1,
      line: { color: color || "#444444", width: 2 }, layer: "above",
    };
  }

  // A soft "ping" the controller flashes (opacity 0 -> fade) as the cursor passes a door/contact event.
  function pulseShape(x, color) {
    return {
      type: "line", xref: "x", x0: x, x1: x, yref: "paper", y0: 0, y1: 1,
      line: { color: color || "#888888", width: 8 }, opacity: 0, layer: "below",
    };
  }

  // Explicit daily DATE ticks for the locked window: one tick per UTC day in [t0,t1], labelled "MM-DD".
  // tickmode:"array" + tickvals/ticktext is BULLETPROOF — Plotly never has to derive ticks from tick0/dtick
  // (the numeric-dtick + string-tick0 combo degrades a 2.35.2 date axis to raw epoch-ms and is re-cleaned on
  // every per-frame xaxis.range relayout). UTC math + fixed strings => locale/timezone-proof. The first tick
  // is anchored at the window start so the start date (04-20) always shows even when t0 is mid-day.
  function dailyDateTicks(range) {
    if (!Array.isArray(range) || range.length !== 2) return null;
    const t0 = Number(range[0]);
    const t1 = Number(range[1]);
    if (!Number.isFinite(t0) || !Number.isFinite(t1) || t1 < t0) return null;
    const DAY = 86400000;
    const label = (t) => {
      const d = new Date(t);
      return `${String(d.getUTCMonth() + 1).padStart(2, "0")}-${String(d.getUTCDate()).padStart(2, "0")}`;
    };
    const tickvals = [t0];
    const ticktext = [label(t0)];
    let mid = Math.ceil(t0 / DAY) * DAY;     // first UTC midnight at/after t0
    if (mid === t0) mid += DAY;              // don't duplicate an exact-midnight start
    for (let t = mid; t <= t1 + 1; t += DAY) { tickvals.push(t); ticktext.push(label(t)); }
    return { tickvals, ticktext };
  }

  // Hover basis only; the array tickvals/ticktext above own the tick LABELS (so no tickformat/dtick/tick0).
  const DATE_AXIS_TICKS = { hoverformat: "%Y-%m-%d %H:%M" };

  function buildOccupancyLayout(steps, colors, playback) {
    const palette = Object.assign({}, DEFAULT_COLORS, colors || {});
    const events = hasEventPanel(steps);
    const bandShapes = steps
      ? gtBandShapes(xAxisValues(steps), steps.y_state || [], palette)
      : [];
    const xrange = lockedDateRange(steps);
    const dayTicks = dailyDateTicks(xrange);   // explicit daily DATE ticks (bulletproof vs auto date-ticks)
    const hasTime = hasRealTimestamps(steps);  // date axis ONLY for real epoch time (else index axis, no 1970)
    const layout = {
      uirevision: "keep",
      hovermode: "x unified",
      margin: { l: 60, r: 16, t: 36, b: 40 },  // l/r MATCH buildSensorLayout so the x-axes pixel-align
      yaxis: {
        domain: events ? [0.46, 1] : [0, 1],
        range: [-0.02, 1.02],
        tickvals: [0, 0.5, 1],
        title: { text: "occupancy" },
      },
      xaxis: Object.assign(
        { anchor: events ? "y2" : "y", title: { text: "" } },
        hasTime ? Object.assign({ type: "date" }, DATE_AXIS_TICKS) : {},
        xrange ? { range: xrange, autorange: false } : {},
        hasTime && dayTicks
          ? { tickmode: "array", tickvals: dayTicks.tickvals, ticktext: dayTicks.ticktext }
          : {},
      ),
      shapes: occupancyShapes(steps, bandShapes, palette, playback),
      legend: { orientation: "h", yanchor: "bottom", y: 1.02, xanchor: "right", x: 1, bgcolor: "rgba(0,0,0,0)" },
    };
    if (events) {
      layout.yaxis2 = {
        domain: [0, 0.36],
        range: [-0.02, 1.12],
        anchor: "x",
        title: { text: "event prob" },
      };
    }
    return layout;
  }

  // --- sensor combination (powerset) helpers: the full 2^7-1 powerset is shipped, so every combo runs ---
  function comboKeyOf(ids) {
    return (ids || []).slice().sort((a, b) => a - b).join("-");
  }

  // True if `ids` is runnable: the all-on combo and any advertised combo are; with no advertised set
  // the check is permissive (defensive only -- a partial artifact set would still gate correctly).
  function isComboAvailable(ids, allIds, availableCombos) {
    if (!ids || !ids.length) return false;
    const key = comboKeyOf(ids);
    if (key === comboKeyOf(allIds)) return true;
    if (!availableCombos || !availableCombos.length) return true;
    return availableCombos.map(comboKeyOf).includes(key);
  }

  // Nearest step index for a click x (epoch MS) -> handles decimated curves (plotly pointIndex would be a
  // STRIDED index). Reused to map click->step and to align a separate sensor grid to a step time.
  // Precomputed step->sensor row map: for each step timestamp, the NEAREST sensor row by TIME.
  // Two-pointer over both sorted arrays (O(n+S)); the output is monotone non-decreasing, so window
  // slices [map[lo]..map[hi]] stay valid. Falls back to a CLIPPED IDENTITY when either grid has
  // surrogate/absent timestamps (mirrors the status-card isIndexSurrogate guard). PURE.
  function stepToSensorIndexMap(stepsUnix, sensorUnix) {
    const n = Array.isArray(stepsUnix) ? stepsUnix.length : 0;
    const S = Array.isArray(sensorUnix) ? sensorUnix.length : 0;
    const out = new Int32Array(Math.max(0, n));
    if (!n) return out;
    if (!S || isIndexSurrogate(stepsUnix) || isIndexSurrogate(sensorUnix)) {
      for (let i = 0; i < n; i += 1) out[i] = Math.max(0, Math.min(i, S - 1));
      return out;
    }
    let j = 0;
    for (let i = 0; i < n; i += 1) {
      const t = Number(stepsUnix[i]);
      while (j + 1 < S
             && Math.abs(Number(sensorUnix[j + 1]) - t) <= Math.abs(Number(sensorUnix[j]) - t)) {
        j += 1;
      }
      out[i] = j;
    }
    return out;
  }

  function nearestIndex(unixSeconds, targetMs) {
    if (!Array.isArray(unixSeconds) || !unixSeconds.length) return -1;
    // Real epoch seconds -> compare in MS (the plot x is timestamp_unix*1000). For an index surrogate
    // (0..N-1) the plot x IS the raw index, so the target is already an index -> compare 1:1 (no *1000),
    // else clicks/drag would map to the wrong step.
    const scale = isIndexSurrogate(unixSeconds) ? 1 : 1000;
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < unixSeconds.length; i += 1) {
      const d = Math.abs(Number(unixSeconds[i]) * scale - targetMs);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    return best;
  }

  // Drag-select region detail (team request): GT occupancy + mean p_occupy + accuracy over the selected
  // x-window. x0/x1 are epoch MS (the chart's date axis). GT stays SHADING on the chart; this is a readout.
  function regionStats(steps, x0, x1) {
    if (!steps || !Array.isArray(steps.p_occupy)) return null;
    const unix = steps.timestamp_unix || [];
    // epoch seconds -> MS to match x0/x1; index surrogate -> raw index (x0/x1 are raw indices too).
    const scale = isIndexSurrogate(unix) ? 1 : 1000;
    const lo = Math.min(x0, x1);
    const hi = Math.max(x0, x1);
    const p = steps.p_occupy;
    const ys = steps.y_state || [];
    let n = 0;
    let sumP = 0;
    let gtOcc = 0;
    let nGt = 0;
    let correct = 0;
    for (let i = 0; i < unix.length; i += 1) {
      const ms = Number(unix[i]) * scale;
      if (ms < lo || ms > hi) continue;
      n += 1;
      if (p[i] != null) sumP += p[i];
      if (ys[i] != null) {
        nGt += 1;
        const gt = ys[i] >= 0.5 ? 1 : 0;
        if (gt) gtOcc += 1;
        if ((p[i] >= 0.5 ? 1 : 0) === gt) correct += 1;
      }
    }
    if (!n) return null;
    return {
      count: n,
      gtOccupiedFrac: nGt ? gtOcc / nGt : null,
      meanPOccupy: n ? sumP / n : null,
      accuracy: nGt ? correct / nGt : null,
    };
  }

  // Device fold-down: a capability is active iff it has no listed devices (legacy) or >=1 device is on.
  // The MODEL masks at the capability level, so per-device toggles collapse to the capability combo.
  function activeCapabilityIds(sensors, deviceState) {
    const state = deviceState || {};
    const ids = [];
    (sensors || []).forEach((s) => {
      const devs = (s && s.devices) || [];
      const on = devs.length === 0 || devs.some((d) => state[d] !== false);
      if (on) ids.push(s.type_id);
    });
    return ids.sort((a, b) => a - b);
  }

  // --- input sensor sub-panel (default hidden): ONE time-aligned ROW PER SENSOR, each with its own
  //     raw-unit y-axis, all sharing the main chart's locked date x-axis. Streams via the reveal engine. ---
  // 7 capabilities today, but extra hues give headroom if a different sensor set ships >7 capabilities
  // (capId % length still wraps safely). See docs/occupancy.md "Integrating a real checkpoint + real data".
  const SENSOR_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#17becf",
    "#bcbd22", "#e377c2", "#7f7f7f", "#aec7e8", "#ffbb78",
  ];

  // Per-capability glyph for the row label (motion/contact/temperature/power/energy/humidity/switch).
  const CAP_GLYPH = {
    0: "\u25c7", 1: "\u25ad", 2: "\u223f", 3: "\u2301", 4: "\u2211", 5: "\u2248", 6: "\u23fb",
  };
  const STATE_CAPS = new Set([0, 1, 6]); // binary on/off caps (motion/contact/switch) — match the status chips

  // The occupancy + event-prob block stays a FIXED pixel height; device rows take the rest. So adding sensor
  // rows grows the chart downward without stretching the occupancy/event panels (they'd otherwise become a
  // fixed % of an ever-taller chart). occChartMinHeight(n) is the inline chart min-height the controller sets.
  const OCC_EVENT_PX = 280;   // occupancy + event-prob block (fixed)
  const SENSOR_ROW_PX = 78;   // per device row
  function occChartMinHeight(n) { return n > 0 ? OCC_EVENT_PX + n * SENSOR_ROW_PX : 0; }

  // Per-device y-axis RANGE: STATE caps -> a fixed 0/1 lane; ANALOG caps -> a padded [min,max] window so a
  // near-constant analog signal (e.g. 175-180 W) FILLS its row instead of looking flat. PURE + node-testable.
  function sensorRowRange(values, capId, padFrac) {
    if (STATE_CAPS.has(capId)) return [-0.05, 1.05];
    const pad = padFrac == null ? 0.06 : padFrac;
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i < (values || []).length; i += 1) {
      const v = Number(values[i]);
      if (Number.isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; }
    }
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [-0.05, 1.05];
    const span = hi - lo;
    const p = span > 0 ? span * pad : Math.max(Math.abs(hi), 1) * 0.05; // flat series -> center, not 0-height
    return [lo - p, hi + p];
  }

  // Capability -> base hue family (H,S,L). Each capability = ONE hue; per-device shades vary lightness within
  // a theme-safe band so a capability's N devices stay the same family but stay distinct on light AND dark.
  const CAP_HUES = {
    0: { h: 18, s: 78, l: 52 },   // motion -- warm orange
    1: { h: 268, s: 55, l: 58 },  // contact -- violet
    2: { h: 4, s: 72, l: 56 },    // temperature -- red
    3: { h: 210, s: 80, l: 52 },  // power -- blue
    4: { h: 150, s: 58, l: 42 },  // energy -- green
    5: { h: 190, s: 72, l: 44 },  // humidity -- cyan
    6: { h: 42, s: 85, l: 50 },   // switch -- amber
  };

  function hslToHex(h, s, l) {
    const S = s / 100;
    const L = l / 100;
    const c = (1 - Math.abs(2 * L - 1)) * S;
    const hp = (((h % 360) + 360) % 360) / 60;
    const x = c * (1 - Math.abs((hp % 2) - 1));
    let r = 0;
    let g = 0;
    let b = 0;
    if (hp < 1) { r = c; g = x; }
    else if (hp < 2) { r = x; g = c; }
    else if (hp < 3) { g = c; b = x; }
    else if (hp < 4) { g = x; b = c; }
    else if (hp < 5) { r = x; b = c; }
    else { r = c; b = x; }
    const m = L - c / 2;
    const to = (v) => Math.round((v + m) * 255).toString(16).padStart(2, "0");
    return `#${to(r)}${to(g)}${to(b)}`;
  }

  // Hex line color for device `idx` of `total` in capability `capId`. 1 device -> the base hue; N>1 -> spread
  // lightness over a theme-safe [38,66]% band (light->dark) + a slight saturation nudge. Unknown capId wraps.
  function shadeForDevice(capId, idx, total) {
    const keys = Object.keys(CAP_HUES);
    const base = CAP_HUES[capId] != null ? CAP_HUES[capId] : CAP_HUES[Number(keys[capId % keys.length])];
    const n = Math.max(1, total || 1);
    const i = Math.max(0, Math.min(idx || 0, n - 1));
    if (n === 1) return hslToHex(base.h, base.s, base.l);
    const l = 38 + (66 - 38) * (i / (n - 1));
    const s = base.s + (i / (n - 1)) * 6 - 3;
    return hslToHex(base.h, Math.max(0, Math.min(100, s)), l);
  }

  // {device -> {capId, idx, total}}: per-capability ordinal + count (row order), so shadeForDevice can spread
  // a capability's devices across its hue band. PURE.
  // Follow-card sensor order (team feedback): contact < motion < power/energy < temperature, then the rest.
  // power+energy capped to <=2 (power first). PURE; stable within a rank; graceful when caps are absent.
  // capId: motion0 contact1 temperature2 power3 energy4 humidity5 switch6.
  // Preset combo groups for the 센서 조합 panel (capability-level — the precomputed deltas are keyed by
  // capability subsets). Filtered to the capabilities present in the house. PURE + node-testable.
  function comboPresetGroups(sensors) {
    const KO = { 0: "\ubaa8\uc158", 1: "\ub3c4\uc5b4", 2: "\uc628\ub3c4", 3: "\ud30c\uc6cc",
                 4: "\uc5d0\ub108\uc9c0", 5: "\uc2b5\ub3c4", 6: "\uc2a4\uc704\uce58" };
    const caps = (sensors || [])
      .map((s) => ({ id: s.type_id, n: (s.devices || []).length || 1 }))
      .filter((c) => KO[c.id] != null);
    const have = new Set(caps.map((c) => c.id));
    const solo = caps.map((c) => ({
      label: `${KO[c.id]} \ub2e8\ub3c5${c.n > 1 ? ` \u00d7${c.n}` : ""}`, ids: [c.id],
    }));
    const door = have.has(1)
      ? caps.filter((c) => c.id !== 1).map((c) => ({
          label: `\ub3c4\uc5b4+${KO[c.id]}`, ids: [1, c.id].sort((a, b) => a - b),
        }))
      : [];
    const seenKeys = new Set();
    const recommend = [
      { label: "\uc2a4\uc704\uce58 \uc81c\uc678", ids: [0, 1, 2, 3, 4, 5].filter((i) => have.has(i)) },
      { label: "\uc804\uccb4 \uc13c\uc11c", ids: caps.map((c) => c.id).sort((a, b) => a - b) },
      { label: "\ubaa8\uc158+\ub3c4\uc5b4", ids: [0, 1] },
      { label: "\ubaa8\uc158+\ub3c4\uc5b4+\ud30c\uc6cc", ids: [0, 1, 3] },
      { label: "\ub3c4\uc5b4+\uc628\ub3c4", ids: [1, 2] },
      { label: "\uc2b5\ub3c4 \ub2e8\ub3c5", ids: [5] },
    ].filter((p2) => p2.ids.length && p2.ids.every((i) => have.has(i)))
      .filter((p2) => {   // a house without some capability can collapse two presets into one — dedupe
        const k = p2.ids.join("-");
        if (seenKeys.has(k)) return false;
        seenKeys.add(k);
        return true;
      });
    return { recommend, solo, door };
  }

  function orderFollowDevices(devices, deviceCapability) {
    const RANK = { 1: 0, 0: 1, 3: 2, 4: 2, 2: 3 };   // contact < motion < power/energy < temperature
    const caps = deviceCapability || {};
    const list = Array.isArray(devices) ? devices : [];
    const capOf = (d) => (Object.prototype.hasOwnProperty.call(caps, d) ? caps[d] : undefined);
    const rankOf = (d) => {
      const c = capOf(d);
      if (c === undefined || c === null) return 99;
      if (c in RANK) return RANK[c];
      return 90;
    };
    const ordered = list
      .map((d, i) => ({ d, i, r: rankOf(d) }))
      .sort((a, b) => (a.r - b.r) || (a.i - b.i))
      .map((x) => x.d);
    let kept = 0;   // cap power+energy combined to <=2, power first (step-1 puts all power before all energy)
    return ordered.filter((d) => {
      const c = capOf(d);
      if (c === 3 || c === 4) {
        if (kept >= 2) return false;
        kept += 1;
      }
      return true;
    });
  }

  function deviceShadeIndex(devices, deviceCapability) {
    const dc = deviceCapability || {};
    const seen = {};
    const order = [];
    (devices || []).forEach((dev, i) => {
      const capId = dc[dev] != null ? dc[dev] : i;
      if (seen[capId] == null) seen[capId] = 0;
      order.push({ dev, capId, idx: seen[capId] });
      seen[capId] += 1;
    });
    const out = {};
    order.forEach((o) => { out[o.dev] = { capId: o.capId, idx: o.idx, total: seen[o.capId] }; });
    return out;
  }

  // #rrggbb -> rgba(...,alpha). PURE. Used for the translucent stream area fill (NOT fill:"toself" — styleTrace
  // force-recolors toself to --chart-band, so streams MUST use fill:"tozeroy" + an explicit fillcolor).
  function fillAlpha(hex, alpha) {
    const h = String(hex || "").replace("#", "");
    if (h.length !== 6) return `rgba(128, 128, 128, ${alpha})`;
    const r = parseInt(h.slice(0, 2), 16);
    const g = parseInt(h.slice(2, 4), 16);
    const b = parseInt(h.slice(4, 6), 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }

  function capGlyph(capId) {
    return CAP_GLYPH[capId] || "\u2022";
  }

  // Indices where a signal rises across 0.5 (0->1 transition) — "door opened / motion fired" ticks. PURE.
  function risingEdges(values) {
    const out = [];
    if (!Array.isArray(values)) return out;
    for (let i = 1; i < values.length; i += 1) {
      if (Number(values[i]) > 0.5 && Number(values[i - 1]) <= 0.5) out.push(i);
    }
    return out;
  }

  // A soft wide "active now" leading-edge glow at x (starts invisible; the controller drives opacity/x each
  // frame by folding into the cursor relayout). layer:"below" so the crisp cursor line stays on top. PURE.
  function sensorLeadingGlowShape(x, color, y0, y1) {
    return {
      type: "line", xref: "x", x0: x, x1: x, yref: "paper",
      y0: y0 == null ? 0 : y0, y1: y1 == null ? 1 : y1,   // band; in the unified figure = the device rows only
      line: { color: color || "#2866cc", width: 10 }, opacity: 0, layer: "below",
    };
  }

  // Each capability gets its own stacked y-axis (y, y2, ...) so mixed units keep their real scale.
  // One trace per DEVICE (e.g. motion_1, motion_2), COLORED BY CAPABILITY (via deviceCapability:
  // {label -> type_id}) so devices of the same capability share a hue. `devices` is the row order.
  // One DEVICE -> up to 3 traces (glow underlay, crisp area+line, rising-edge ticks), ALL name===dev so the
  // streaming-reveal engine (registerOccupancyReveal matches by name) slices every layer to the cursor in
  // lock-step. Area fill uses fill:"tozeroy" + an explicit fillcolor (NOT toself; styleTrace recolors toself).
  // Analog caps draw as a smooth spline; binary state caps (motion/contact/switch) stay "hv" so an event reads
  // as a crisp block, not a slope.
  // Per-device trace builder, parametrized by the y-axis base so it works STANDALONE (base=1 -> device 0 on
  // "y") and INSIDE the unified figure (base=2 with no event panel, base=3 with one -> device 0 on "y3").
  function sensorRowTraces(columns, devices, deviceCapability, yAxisBase) {
    const base = yAxisBase || 1;
    const xFull = ((columns && columns.timestamp_unix) || []).map((v) => Number(v) * 1000); // s -> ms
    const step = strideStep(xFull.length);
    const x = decimate(xFull, step);
    const dc = deviceCapability || {};
    const shadeIdx = deviceShadeIndex(devices, dc);
    const traces = [];
    (devices || []).forEach((dev, i) => {
      const capId = dc[dev] != null ? dc[dev] : i;
      const si = shadeIdx[dev] || { capId, idx: 0, total: 1 };
      const color = shadeForDevice(si.capId, si.idx, si.total);
      const axNum = base + i;
      const yaxis = axNum === 1 ? "y" : `y${axNum}`;
      const y = decimate((columns && columns[dev]) || [], step);
      const isState = STATE_CAPS.has(capId);
      const shape = isState ? "hv" : "spline";
      // a crisp THIN signal line (width 1.2) + a light capability-tinted area fill; analog = spline, state = hv.
      traces.push({
        type: "scattergl", mode: "lines", x, y, yaxis, name: dev,
        line: { color, width: 1.2, shape },
        fill: "tozeroy", fillcolor: fillAlpha(color, 0.1),
        hovertemplate: `${dev}=%{y}<extra></extra>`,
      });
      // rising-edge event ticks for state caps, on the FULL grid (nulls at non-edges) so the reveal slices them.
      if (isState) {
        const raw = (columns && columns[dev]) || [];
        const edges = new Set(risingEdges(raw));
        if (edges.size) {
          let top = 0;
          for (let k = 0; k < raw.length; k += 1) { const v = Number(raw[k]); if (v > top) top = v; }
          if (!(top > 0)) top = 1;
          traces.push({
            type: "scattergl", mode: "markers", x: xFull, yaxis, name: dev,
            y: raw.map((_v, j) => (edges.has(j) ? top : null)),
            marker: { symbol: "triangle-up", size: 7, color }, hoverinfo: "skip", showlegend: false,
          });
        }
      }
    });
    return traces;
  }

  // Per-device y-axes + paper-anchored capability-tinted row labels + faint baseline "lane" shapes, for the
  // given row domains + y-axis base. Used BOTH standalone (buildSensorLayout) and merged (buildUnifiedLayout).
  function sensorRowAxes(devices, deviceCapability, rowDomains, yAxisBase, columns) {
    const base = yAxisBase || 1;
    const dc = deviceCapability || {};
    const shadeIdx = deviceShadeIndex(devices, dc);
    const axes = {};
    const annotations = [];
    const baselines = [];
    (devices || []).forEach((dev, i) => {
      const axNum = base + i;
      const key = axNum === 1 ? "yaxis" : `yaxis${axNum}`;
      const axisRef = axNum === 1 ? "y" : `y${axNum}`;
      const dom = rowDomains[i];
      const capId = dc[dev] != null ? dc[dev] : i;
      const si = shadeIdx[dev] || { capId, idx: 0, total: 1 };
      const color = shadeForDevice(si.capId, si.idx, si.total);
      axes[key] = {
        domain: dom, range: sensorRowRange((columns && columns[dev]) || [], capId),
        tickfont: { size: 8 }, nticks: 3, anchor: "x",
      };
      annotations.push({
        xref: "paper", x: 0, xanchor: "left",
        yref: `${axisRef} domain`, y: 1, yanchor: "top",
        text: `${capGlyph(capId)} ${dev}`, showarrow: false,
        font: { size: 9, color },
      });
      baselines.push({
        type: "line", xref: "paper", x0: 0, x1: 1, yref: "paper", y0: dom[0], y1: dom[0],
        line: { color: fillAlpha(color, 0.45), width: 0.6 },
        layer: "below",
      });
    });
    return { axes, annotations, baselines };
  }

  // Stacked y-domains for the UNIFIED figure (occupancy on top, then event-prob, then device rows at the
  // bottom). deviceCount===0 reproduces today's main chart EXACTLY (occ [0.46,1], event [0,0.36]).
  function stackDomains(hasEvent, deviceCount, gap) {
    const g = gap == null ? 0.025 : gap;
    if (!deviceCount) {
      return hasEvent ? { occ: [0.46, 1], event: [0, 0.36], rows: [] } : { occ: [0, 1], event: null, rows: [] };
    }
    const n = deviceCount;
    // device rows take the bottom fraction that matches their fixed pixel height; occ+event keep OCC_EVENT_PX.
    const devTop = (n * SENSOR_ROW_PX) / (OCC_EVENT_PX + n * SENSOR_ROW_PX);
    const rgap = n > 8 ? 0.012 : g;
    const rowH = (devTop - rgap * (n - 1)) / n;
    const rows = [];
    for (let i = 0; i < n; i += 1) {
      const top = devTop - i * (rowH + rgap);
      rows.push([Math.max(0, top - rowH), top]);
    }
    const blockBottom = Math.min(0.92, devTop + 0.03);   // occupancy+event block sits above the device rows
    if (hasEvent) {
      const span = 1 - blockBottom;
      return { occ: [blockBottom + span * 0.42, 1], event: [blockBottom, blockBottom + span * 0.34], rows };
    }
    return { occ: [blockBottom, 1], event: null, rows };
  }

  // STANDALONE per-device sensor panel (kept as a thin wrapper over the shared row builders so the legacy
  // #occupancy-sensor-panel path + its node tests stay green during the unified-figure migration).
  function buildSensorTraces(columns, devices, deviceCapability) {
    return sensorRowTraces(columns, devices, deviceCapability, 1);
  }

  function buildSensorLayout(columns, devices, cursorColor, deviceCapability) {
    const caps = devices || [];
    const n = Math.max(1, caps.length);
    const xrange = lockedDateRange(columns);
    const gap = n > 8 ? 0.012 : 0.025;
    const rowH = (1 - gap * (n - 1)) / n;
    const rowDomains = caps.map((_c, i) => {
      const top = 1 - i * (rowH + gap);
      return [Math.max(0, top - rowH), top];
    });
    const bottomRef = n === 1 ? "y" : `y${n}`;
    const dayTicks = dailyDateTicks(xrange);
    const layout = {
      uirevision: "keep", hovermode: "x unified",
      margin: { l: 60, r: 16, t: 8, b: 26 }, showlegend: false,
      xaxis: Object.assign(
        Object.assign({ type: "date", anchor: bottomRef, title: { text: "" } }, DATE_AXIS_TICKS),
        xrange ? { range: xrange, autorange: false } : {},
        dayTicks ? { tickmode: "array", tickvals: dayTicks.tickvals, ticktext: dayTicks.ticktext } : {},
      ),
    };
    const rowAxes = sensorRowAxes(caps, deviceCapability, rowDomains, 1, columns);
    Object.assign(layout, rowAxes.axes);
    layout.annotations = rowAxes.annotations;
    const shapes = rowAxes.baselines.slice();
    if (xrange) {
      shapes.push(sensorLeadingGlowShape(xrange[1], cursorColor)); // len-2 (controller animates opacity)
      shapes.push(cursorShape(xrange[1], cursorColor));            // len-1 (cursor stays LAST)
    }
    layout.shapes = shapes;
    return layout;
  }

  // === UNIFIED FIGURE (P7-M1) — occupancy + event-prob + per-device sensor ROWS on ONE shared xaxis, so
  // alignment is STRUCTURAL and a single xaxis.range relayout (follow-zoom / drag) moves every row together.
  // `sensor` = {columns, devices, deviceCapability} or null (null == today's occupancy+event main chart).
  function buildUnifiedTraces(steps, sensor, colors) {
    const traces = buildOccupancyTraces(steps, colors);
    if (sensor && sensor.devices && sensor.devices.length) {
      const base = hasEventPanel(steps) ? 3 : 2;
      sensorRowTraces(sensor.columns, sensor.devices, sensor.deviceCapability, base).forEach((tr) => traces.push(tr));
    }
    return traces;
  }

  function buildUnifiedLayout(steps, sensor, colors, playback) {
    const palette = Object.assign({}, DEFAULT_COLORS, colors || {});
    const events = hasEventPanel(steps);
    const deviceCount = sensor && sensor.devices ? sensor.devices.length : 0;
    const dom = stackDomains(events, deviceCount);
    const base = events ? 3 : 2;
    const bandShapes = steps ? gtBandShapes(xAxisValues(steps), steps.y_state || [], palette) : [];
    const xrange = lockedDateRange(steps);
    const dayTicks = dailyDateTicks(xrange);
    const hasTime = hasRealTimestamps(steps);  // date axis ONLY for real epoch time (else index axis, no 1970)
    let bottomRef = events ? "y2" : "y";
    if (deviceCount > 0) { const axNum = base + deviceCount - 1; bottomRef = axNum === 1 ? "y" : `y${axNum}`; }
    const layout = {
      uirevision: "keep", hovermode: "x unified",
      margin: { l: 60, r: 16, t: 36, b: 40 },
      yaxis: { domain: dom.occ, range: [-0.02, 1.02], tickvals: [0, 0.5, 1], title: { text: "occupancy" } },
      xaxis: Object.assign(
        { anchor: bottomRef, title: { text: "" } },
        hasTime ? Object.assign({ type: "date" }, DATE_AXIS_TICKS) : {},
        xrange ? { range: xrange, autorange: false } : {},
        hasTime && dayTicks ? { tickmode: "array", tickvals: dayTicks.tickvals, ticktext: dayTicks.ticktext } : {},
      ),
      legend: { orientation: "h", yanchor: "bottom", y: 1.02, xanchor: "right", x: 1, bgcolor: "rgba(0,0,0,0)" },
    };
    if (events) layout.yaxis2 = { domain: dom.event, range: [-0.02, 1.12], anchor: "x", title: { text: "event prob" } };
    let baselines = [];
    if (deviceCount > 0) {
      const rowAxes = sensorRowAxes(sensor.devices, sensor.deviceCapability, dom.rows, base, sensor.columns);
      Object.assign(layout, rowAxes.axes);
      layout.annotations = rowAxes.annotations;
      baselines = rowAxes.baselines;
    }
    // shapes (order load-bearing): [...gtBand(yref:y), threshold(yref:y), ...baselines, glow, pulse, cursor].
    // cursor LAST (len-1), pulse len-2, glow len-3 (only when device rows + playback).
    const shapes = bandShapes.concat([{
      type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: 0.5, y1: 0.5,
      line: { color: "#888", width: 0.6, dash: "dot" },
    }]);
    baselines.forEach((b) => shapes.push(b));
    if (playback && playback.x != null) {
      if (deviceCount > 0) {  // glow only over the device-row band (not across the occupancy/event panels)
        shapes.push(sensorLeadingGlowShape(
          playback.x, playback.cursorColor || palette.line, dom.rows[deviceCount - 1][0], dom.rows[0][1]));
      }
      shapes.push(pulseShape(playback.x, playback.pulseColor));
      shapes.push(cursorShape(playback.x, playback.cursorColor || palette.line));
    }
    layout.shapes = shapes;
    return layout;
  }

  // --- P15-M1 stream-chunking helpers (DOM-free, node-tested) ---
  // The occupancy /infer/stream endpoint computes the FULL frame, then emits steps_columns as
  // length-K chunks ("step" events) the client accumulates + re-renders. These helpers slice and
  // re-assemble the per-step columns; they are framework-free so both sides + tests share them.

  // The chunkable column length = the max length across array-valued columns (every per-step array is
  // length n_total; this is defensive against a stray scalar/short column).
  function stepsColumnLength(steps) {
    let n = 0;
    Object.keys(steps || {}).forEach((key) => {
      const col = steps[key];
      if (Array.isArray(col) && col.length > n) n = col.length;
    });
    return n;
  }

  // Slice every array-valued column of `steps` into [{i0, n, columns}] chunks of <= k steps. Non-array
  // values are dropped (the stream carries per-step arrays only; scalars travel in the summary event).
  function chunkStepsColumns(steps, k) {
    const size = Math.max(1, Number(k) || 1);
    const n = stepsColumnLength(steps);
    const keys = Object.keys(steps || {}).filter((key) => Array.isArray(steps[key]));
    const chunks = [];
    for (let i0 = 0; i0 < n; i0 += size) {
      const end = Math.min(n, i0 + size);
      const columns = {};
      keys.forEach((key) => { columns[key] = steps[key].slice(i0, end); });
      chunks.push({ i0, n: end - i0, columns });
    }
    return chunks;
  }

  // Append a chunk's columns onto the accumulator in place (acc[key] grows by columns[key]); returns acc.
  function appendStepChunk(acc, columns) {
    const target = acc || {};
    Object.keys(columns || {}).forEach((key) => {
      target[key] = (target[key] || []).concat(columns[key]);
    });
    return target;
  }

  // Current accumulated step count = the longest accumulated column.
  function stepsAccLength(acc) {
    return stepsColumnLength(acc);
  }

  // --- Home-AI status card: pure narration helpers (DOM-free, unit-tested) ---
  // Plain-Korean summary of the current step. occupied = p_occupy>=0.5; lastEventCode 2=enter/1=leave/0=none;
  // minutesSince = minutes since that door event (null if none). Recent door events (<=30min) are narrated;
  // otherwise we describe the standing state so a stale event never reads as "just now".
  function occupancyStatusText(occupied, lastEventCode, minutesSince) {
    const recent = minutesSince != null && minutesSince <= 30;
    if (recent && lastEventCode === 2) {
      return minutesSince < 1 ? "방금 누군가 들어왔어요" : `${Math.round(minutesSince)}분 전 들어왔어요`;
    }
    if (recent && lastEventCode === 1) {
      return minutesSince < 1 ? "방금 누군가 나갔어요" : `${Math.round(minutesSince)}분 전 나갔어요`;
    }
    return occupied ? "집에 사람이 있는 것 같아요" : "집이 비어 있는 것 같아요";
  }

  // Confidence wording from a [0,1] certainty.
  function confidenceLabel(conf) {
    if (conf == null) return "--";
    if (conf >= 0.8) return "매우 확실";
    if (conf >= 0.6) return "비교적 확실";
    return "애매함";
  }

  // --- P5-M7 (status card) pure helpers (DOM-free, node-tested) ---
  // Contiguous same-state run ending at idx (state = p_occupy>=0.5). {steps, occupied}.
  function dwellRun(pOccupy, idx) {
    if (!Array.isArray(pOccupy) || idx == null || idx < 0 || idx >= pOccupy.length) {
      return { steps: 0, occupied: false };
    }
    const occupied = Number(pOccupy[idx]) >= 0.5;
    let steps = 1;
    for (let i = idx - 1; i >= 0; i -= 1) {
      if ((Number(pOccupy[i]) >= 0.5) === occupied) steps += 1;
      else break;
    }
    return { steps, occupied };
  }

  // Korean dwell text from a run length in MINUTES ("\uc7ac\uc2e4 2\uc2dc\uac04\uc9f8" / "30\ubd84\uc9f8 \ube44\uc5b4\uc788\uc74c").
  function formatDwell(occupied, minutes) {
    if (minutes == null || !isFinite(minutes)) return "--";
    const m = Math.max(0, Math.round(minutes));
    const human = m >= 60
      ? (m % 60 ? `${Math.floor(m / 60)}\uc2dc\uac04 ${m % 60}\ubd84` : `${Math.floor(m / 60)}\uc2dc\uac04`)
      : `${m}\ubd84`;
    return occupied ? `\uc7ac\uc2e4 ${human}\uc9f8` : `${human}\uc9f8 \ube44\uc5b4\uc788\uc74c`;
  }

  // Trailing `window` p-values up to idx -> "x,y" point strings in the viewBox; y inverted (p=1 -> top).
  function sparklinePoints(pOccupy, idx, window, dims) {
    if (!Array.isArray(pOccupy) || idx == null || idx < 0) return [];
    const w = (dims && dims.w) || 120;
    const h = (dims && dims.h) || 28;
    const start = Math.max(0, idx - window + 1);
    const n = idx - start + 1;
    if (n <= 0) return [];
    const pts = [];
    for (let i = 0; i < n; i += 1) {
      let p = Number(pOccupy[start + i]);
      p = isFinite(p) ? Math.max(0, Math.min(1, p)) : 0;
      const x = n === 1 ? w : (i / (n - 1)) * w;
      pts.push(`${x.toFixed(1)},${(h * (1 - p)).toFixed(1)}`);
    }
    return pts;
  }

  // Local hour 0..23 from an ISO-ish string (slice, matches the displayed clock) or epoch SECONDS.
  function hourOf(ts) {
    if (typeof ts === "string" && ts.length >= 13) return Number(ts.slice(11, 13));
    if (typeof ts === "number" && isFinite(ts)) return Math.floor(((ts % 86400) + 86400) % 86400 / 3600);
    return null;
  }

  function timeOfDayKo(hour) {
    if (hour == null || !isFinite(hour)) return "--";
    const h = ((hour % 24) + 24) % 24;
    if (h < 6) return "\uc0c8\ubcbd";
    if (h < 11) return "\uc544\uce68";
    if (h < 14) return "\ub0ae";
    if (h < 18) return "\uc624\ud6c4";
    if (h < 22) return "\uc800\ub141";
    return "\ubc24";
  }

  // Trailing-window summary: occupiedFrac + enter/leave counts over [idx-windowSteps+1 .. idx].
  function recentSummary(steps, idx, windowSteps) {
    const p = (steps && steps.p_occupy) || [];
    if (!p.length || idx == null || idx < 0) return null;
    const door = (steps && steps.door_event_exists) || [];
    const yev = (steps && steps.y_event) || [];
    const start = Math.max(0, idx - windowSteps + 1);
    let occ = 0;
    let cnt = 0;
    let enters = 0;
    let leaves = 0;
    for (let i = start; i <= idx && i < p.length; i += 1) {
      cnt += 1;
      if (Number(p[i]) >= 0.5) occ += 1;
      if (Number(door[i]) > 0.5) {
        const e = Number(yev[i]);
        if (e === 2) enters += 1;
        else if (e === 1) leaves += 1;
      }
    }
    return cnt ? { occupiedFrac: occ / cnt, enters, leaves, count: cnt } : null;
  }

  function summaryTextKo(s, hours) {
    if (!s) return "--";
    const parts = [`\uc7ac\uc2e4 ${Math.round(s.occupiedFrac * 100)}%`];
    if (s.enters) parts.push(`\uadc0\uac00 ${s.enters}\ud68c`);
    if (s.leaves) parts.push(`\uc678\ucd9c ${s.leaves}\ud68c`);
    return `\uc9c0\ub09c ${hours}\uc2dc\uac04: ${parts.join(" \u00b7 ")}`;
  }

  return {
    occupiedSpans,
    strideStep,
    decimate,
    chunkStepsColumns,
    appendStepChunk,
    stepsAccLength,
    hasRealTimestamps,
    isIndexSurrogate,
    lockedDateRange,
    dailyDateTicks,
    fillAlpha,
    capGlyph,
    risingEdges,
    sensorRowRange,
    shadeForDevice,
    deviceShadeIndex,
    orderFollowDevices,
    comboPresetGroups,
    stepToSensorIndexMap,
    hslToHex,
    sensorLeadingGlowShape,
    comboKeyOf,
    isComboAvailable,
    activeCapabilityIds,
    regionStats,
    nearestIndex,
    occupancyStatusText,
    confidenceLabel,
    dwellRun,
    formatDwell,
    sparklinePoints,
    hourOf,
    timeOfDayKo,
    recentSummary,
    summaryTextKo,
    buildSensorTraces,
    buildSensorLayout,
    sensorRowTraces,
    sensorRowAxes,
    stackDomains,
    occChartMinHeight,
    buildUnifiedTraces,
    buildUnifiedLayout,
    gtBandTrace,
    gtBandShapes,
    pOccupyTrace,
    doorTraces,
    eventPanelTraces,
    hasEventPanel,
    buildOccupancyTraces,
    buildOccupancyLayout,
  };
});
