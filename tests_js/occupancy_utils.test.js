const assert = require("node:assert/strict");
const test = require("node:test");

const occ = require("../src/tsfm_playground/static/occupancy_utils.js");

function sampleSteps() {
  return {
    timestamp_unix: [300, 600, 900, 1200, 1500, 1800],
    p_occupy: [0.1, 0.9, 0.8, 0.2, 0.7, 0.6],
    y_state: [0, 1, 1, 0, 1, 1],
    y_event: [0, 2, 0, 1, 2, 0],
    door_event_exists: [0, 1, 0, 1, 1, 0],
    p_stay: [0.8, 0.1, 0.6, 0.3, 0.1, 0.5],
    p_enter: [0.1, 0.8, 0.2, 0.1, 0.8, 0.2],
    p_leave: [0.1, 0.1, 0.2, 0.6, 0.1, 0.3],
  };
}

test("chunkStepsColumns slices every column into K-step chunks; reassembly == original", () => {
  const steps = sampleSteps();
  const k = 2;
  const chunks = occ.chunkStepsColumns(steps, k);
  // 6 rows / K=2 -> 3 chunks; offsets + lengths track the source rows
  assert.equal(chunks.length, 3);
  assert.deepEqual(chunks.map((c) => c.i0), [0, 2, 4]);
  assert.deepEqual(chunks.map((c) => c.n), [2, 2, 2]);
  // reassemble via appendStepChunk in a loop -> exactly the original arrays, key by key
  const acc = {};
  chunks.forEach((c) => occ.appendStepChunk(acc, c.columns));
  Object.keys(steps).forEach((key) => {
    assert.deepEqual(acc[key], steps[key], `column ${key} round-trips`);
  });
  assert.equal(occ.stepsAccLength(acc), 6);
});

test("chunkStepsColumns: an uneven tail chunk keeps the remainder length", () => {
  const steps = { p_occupy: [0, 1, 2, 3, 4], y_state: [0, 0, 1, 1, 0] };
  const chunks = occ.chunkStepsColumns(steps, 2);
  assert.deepEqual(chunks.map((c) => c.n), [2, 2, 1]); // 5 rows -> 2+2+1
  const acc = {};
  chunks.forEach((c) => occ.appendStepChunk(acc, c.columns));
  assert.deepEqual(acc.p_occupy, steps.p_occupy);
  assert.deepEqual(acc.y_state, steps.y_state);
});

test("chunkStepsColumns: K >= N yields a single chunk; empty steps -> no chunks", () => {
  const steps = sampleSteps();
  const one = occ.chunkStepsColumns(steps, 9999);
  assert.equal(one.length, 1);
  assert.equal(one[0].i0, 0);
  assert.equal(one[0].n, 6);
  assert.deepEqual(one[0].columns.p_occupy, steps.p_occupy);
  assert.deepEqual(occ.chunkStepsColumns({}, 128), []);     // no array columns -> no chunks
  assert.deepEqual(occ.chunkStepsColumns({ p_occupy: [] }, 128), []); // zero-length -> no chunks
});

test("chunkStepsColumns drops non-array columns (scalars travel in the summary event)", () => {
  const steps = { p_occupy: [0.1, 0.2, 0.3], decode_mode: "door_reset", n_total: 3 };
  const chunks = occ.chunkStepsColumns(steps, 2);
  chunks.forEach((c) => {
    assert.ok(!("decode_mode" in c.columns));
    assert.ok(!("n_total" in c.columns));
    assert.ok(Array.isArray(c.columns.p_occupy));
  });
});

test("appendStepChunk grows the accumulator in place and returns it; stepsAccLength tracks the max", () => {
  const acc = {};
  const ret = occ.appendStepChunk(acc, { p_occupy: [0.1], y_state: [0] });
  assert.equal(ret, acc); // same reference (in-place)
  occ.appendStepChunk(acc, { p_occupy: [0.2, 0.3], y_state: [1, 1] });
  assert.deepEqual(acc.p_occupy, [0.1, 0.2, 0.3]);
  assert.deepEqual(acc.y_state, [0, 1, 1]);
  assert.equal(occ.stepsAccLength(acc), 3);
  assert.equal(occ.stepsAccLength({}), 0);
  // a brand-new key first seen mid-stream starts fresh (acc[key] || [])
  occ.appendStepChunk(acc, { p_enter: [0.9] });
  assert.deepEqual(acc.p_enter, [0.9]);
});

test("occupiedSpans run-length-encodes y_state into contiguous occupied runs", () => {
  const x = [0, 1, 2, 3, 4, 5];
  const spans = occ.occupiedSpans(x, [0, 1, 1, 0, 1, 1]);
  assert.deepEqual(spans, [
    [1, 3],
    [4, 5],
  ]);
});

test("gtBandTrace emits one toself fill with null gap separators", () => {
  const x = [0, 1, 2, 3, 4, 5];
  const trace = occ.gtBandTrace(x, [0, 1, 1, 0, 1, 1], { band: "rgba(0,0,0,0.5)" });
  assert.equal(trace.fill, "toself");
  assert.equal(trace.line.width, 0);
  assert.ok(trace.x.includes(null), "band x should contain null separators");
  assert.equal(trace.x.filter((value) => value === null).length, 2);
});

test("buildOccupancyTraces has p_occupy + door + event traces (band is a layout shape)", () => {
  const traces = occ.buildOccupancyTraces(sampleSteps());
  const names = traces.map((trace) => trace.name);
  assert.ok(!names.includes("GT occupied")); // band moved to layout shapes
  assert.ok(names.includes("p_occupy"));
  assert.ok(names.includes("stay"));
  assert.ok(names.includes("enter") && names.includes("leave"));
  // event-panel traces sit on yaxis2
  assert.ok(traces.some((trace) => trace.yaxis === "y2"));
});

test("buildOccupancyLayout stacks two y-domains when the event panel is present", () => {
  const layout = occ.buildOccupancyLayout(sampleSteps());
  assert.deepEqual(layout.yaxis.domain, [0.46, 1]);
  assert.deepEqual(layout.yaxis2.domain, [0, 0.36]);
  assert.equal(layout.uirevision, "keep");
  assert.ok(layout.shapes.some((shape) => shape.type === "line")); // 0.5 dotted threshold
});

test("buildOccupancyLayout draws the GT band as rect shapes", () => {
  const layout = occ.buildOccupancyLayout(sampleSteps());
  const rects = layout.shapes.filter((shape) => shape.type === "rect");
  assert.ok(rects.length >= 1); // one rect per occupied span
  assert.equal(rects[0].layer, "below");
});

test("buildOccupancyLayout uses a single full-height axis without the event panel", () => {
  const layout = occ.buildOccupancyLayout({ p_occupy: [0.2, 0.8], y_state: [0, 1] });
  assert.deepEqual(layout.yaxis.domain, [0, 1]);
  assert.equal(layout.yaxis2, undefined);
});


test("strideStep caps continuous curves above MAX_DISPLAY_POINTS", () => {
  assert.equal(occ.strideStep(100), 1);
  assert.equal(occ.strideStep(6000), 1);
  assert.equal(occ.strideStep(12001), 2);
  assert.equal(occ.strideStep(13000), 2);
  assert.equal(occ.strideStep(30000), 5);
});

test("decimate keeps every Nth element (step 1 = unchanged)", () => {
  assert.deepEqual(occ.decimate([0, 1, 2, 3, 4, 5, 6], 3), [0, 3, 6]);
  assert.deepEqual(occ.decimate([1, 2, 3], 1), [1, 2, 3]);
});

test("buildOccupancyTraces decimates p_occupy but keeps every door full-resolution", () => {
  const n = 13000;
  const p_occupy = Array.from({ length: n }, (_v, i) => (i % 2 ? 0.8 : 0.2));
  const y_state = Array.from({ length: n }, (_v, i) => (i % 2 ? 1 : 0));
  const y_event = new Array(n).fill(0);
  const door_event_exists = new Array(n).fill(0);
  [10, 2000, 6001, 9000, 12500].forEach((i) => {
    door_event_exists[i] = 1;
    y_event[i] = 2; // enter
  });
  const steps = {
    timestamp_unix: Array.from({ length: n }, (_v, i) => i),
    p_occupy,
    y_state,
    y_event,
    door_event_exists,
  };
  const traces = occ.buildOccupancyTraces(steps);
  const pocc = traces.find((t) => t.name === "p_occupy");
  assert.ok(pocc.y.length < n, "p_occupy is decimated");
  assert.ok(pocc.y.length <= 6500, `p_occupy <= 6500, got ${pocc.y.length}`);
  const enter = traces.find((t) => t.name === "door·enter");
  assert.equal(enter.x.length, 15); // 5 enter doors x (x,x,null) = 15, full-resolution
});


test("buildOccupancyLayout reserves a pulse shape + a cursor (cursor last) when given a cursor", () => {
  const steps = sampleSteps();
  const base = occ.buildOccupancyLayout(steps);
  const withPb = occ.buildOccupancyLayout(steps, {}, { x: steps.timestamp_unix[2] });
  assert.equal(withPb.shapes.length, base.shapes.length + 2); // pulse (len-2) + cursor (last)
  const cursor = withPb.shapes[withPb.shapes.length - 1];
  const pulse = withPb.shapes[withPb.shapes.length - 2];
  assert.equal(cursor.type, "line");
  assert.equal(cursor.x0, steps.timestamp_unix[2]);
  assert.equal(pulse.opacity, 0); // reserved, invisible until the controller flashes it
});


test("buildSensorTraces: a crisp area-line per device (raw values) on stacked y-axes", () => {
  const columns = { timestamp_unix: [0, 300, 600], motion: [0, 1, 0], power: [10, 20, 30] };
  const traces = occ.buildSensorTraces(columns, ["motion", "power"], { motion: 0, power: 3 });
  const lines = traces.filter((t) => t.fill === "tozeroy"); // the crisp signal trace per device
  assert.equal(lines.length, 2);
  assert.equal(lines[0].name, "motion");
  assert.equal(lines[0].yaxis, "y");
  assert.equal(lines[1].name, "power");
  assert.equal(lines[1].yaxis, "y2");
  assert.deepEqual(lines[1].y, [10, 20, 30]); // raw, not normalized
  // every layer (glow/line/ticks) of a device shares its name so the reveal slices them together
  assert.ok(traces.every((t) => t.name === "motion" || t.name === "power"));
});

test("buildSensorLayout stacks one row per capability (row 0 on top), glyph-labelled", () => {
  const layout = occ.buildSensorLayout(
    { timestamp_unix: [0, 300], motion: [0, 1], power: [1, 2] },
    ["motion", "power"], "#000", { motion: 0, power: 3 },
  );
  assert.equal(layout.showlegend, false);
  assert.equal(layout.yaxis.domain[1], 1); // top row reaches the top
  assert.ok(layout.yaxis.domain[0] > layout.yaxis2.domain[1]); // motion stacked above power
  assert.ok(layout.annotations.some((a) => a.text.endsWith("motion"))); // glyph-prefixed paper label
});


test("comboKeyOf sorts ids and joins with '-'", () => {
  assert.equal(occ.comboKeyOf([2, 0, 1]), "0-1-2");
  assert.equal(occ.comboKeyOf([]), "");
});

test("isComboAvailable: all-on + advertised ok; unknown/empty rejected; no-set permissive", () => {
  const all = [0, 1, 2];
  const avail = [[0, 1, 2], [0], [1, 2]];
  assert.equal(occ.isComboAvailable([0, 1, 2], all, avail), true); // all-on always runs
  assert.equal(occ.isComboAvailable([1, 2], all, avail), true); // advertised
  assert.equal(occ.isComboAvailable([2, 1], all, avail), true); // order-independent
  assert.equal(occ.isComboAvailable([0, 2], all, avail), false); // not advertised
  assert.equal(occ.isComboAvailable([], all, avail), false); // empty
  assert.equal(occ.isComboAvailable([0, 2], all, []), true); // no advertised set -> permissive
});


test("buildOccupancyLayout locks a date x-axis to the fixed window (no 1970 / no autorange)", () => {
  const layout = occ.buildOccupancyLayout(sampleSteps()); // real 300s-spaced epoch seconds
  assert.equal(layout.xaxis.type, "date");
  assert.equal(layout.xaxis.autorange, false);
  assert.deepEqual(layout.xaxis.range, [300000, 1800000]); // seconds -> ms
});

test("lockedDateRange converts epoch seconds to a [t0ms, t1ms] window", () => {
  assert.deepEqual(occ.lockedDateRange({ timestamp_unix: [100, 400, 700] }), [100000, 700000]);
  assert.equal(occ.lockedDateRange({ p_occupy: [0, 1] }), null);
});

test("an index surrogate (timestamp_unix = 0..N-1) renders a PLAIN axis, never a 1970 date axis", () => {
  // validate_sample_frame synthesizes timestamp_unix=arange when the live adapter has no real times;
  // that surrogate must NOT become a date axis (which would render as 1970 + thrash/flicker).
  const surrogate = { timestamp_unix: [0, 1, 2, 3, 4, 5], p_occupy: [0.1, 0.9, 0.2, 0.8, 0.5, 0.3],
                      y_state: [0, 1, 0, 1, 1, 0] };
  assert.equal(occ.hasRealTimestamps(surrogate), false);       // detected by its shape u[i]===i
  assert.equal(occ.hasRealTimestamps(sampleSteps()), true);    // real 300s-spaced epoch seconds
  assert.equal(occ.lockedDateRange(surrogate), null);          // no date window for the surrogate
  const layout = occ.buildOccupancyLayout(surrogate);
  assert.notEqual(layout.xaxis.type, "date");                  // plain (index) axis, never 1970
});

test("buildSensorLayout locks the same date x-axis as the main chart", () => {
  const layout = occ.buildSensorLayout(
    { timestamp_unix: [0, 300, 600], motion: [0, 1, 0] }, ["motion"],
  );
  assert.equal(layout.xaxis.type, "date");
  assert.equal(layout.xaxis.autorange, false);
  assert.deepEqual(layout.xaxis.range, [0, 600000]);
  assert.equal(layout.shapes[layout.shapes.length - 1].type, "line"); // synced cursor (last shape)
});

test("occupancy and sensor layouts share left/right margins (panel x-alignment)", () => {
  const occL = occ.buildOccupancyLayout(sampleSteps());
  const senL = occ.buildSensorLayout({ timestamp_unix: [0, 300], motion: [0, 1] }, ["motion"]);
  assert.equal(occL.margin.l, senL.margin.l);
  assert.equal(occL.margin.r, senL.margin.r);
});


test("activeCapabilityIds folds per-device toggles down to capability ids", () => {
  const sensors = [
    { type_id: 0, capability: "motion", devices: ["motion_1", "motion_2"] },
    { type_id: 1, capability: "contact", devices: ["contact_1"] },
  ];
  assert.deepEqual(occ.activeCapabilityIds(sensors, {}), [0, 1]); // default all on
  assert.deepEqual(occ.activeCapabilityIds(sensors, { motion_1: false }), [0, 1]); // motion_2 still on
  assert.deepEqual(occ.activeCapabilityIds(sensors, { motion_1: false, motion_2: false }), [1]); // motion off
  assert.deepEqual(occ.activeCapabilityIds(sensors, { contact_1: false }), [0]); // contact off
});


test("regionStats summarizes GT + p_occupy over a selected ms window", () => {
  const steps = {
    timestamp_unix: [0, 300, 600, 900], // *1000 -> ms
    p_occupy: [0.1, 0.9, 0.8, 0.2],
    y_state: [0, 1, 1, 0],
  };
  const s = occ.regionStats(steps, 300000, 600000); // selects indices 1,2
  assert.equal(s.count, 2);
  assert.equal(s.gtOccupiedFrac, 1); // both occupied
  assert.ok(Math.abs(s.meanPOccupy - 0.85) < 1e-9);
  assert.equal(s.accuracy, 1); // both predicted occupied
  assert.equal(occ.regionStats(steps, 5e9, 6e9), null); // empty window
});


test("nearestIndex maps a click x (ms) to the nearest step (decimation-proof)", () => {
  const unix = [0, 300, 600, 900]; // seconds -> *1000 ms
  assert.equal(occ.nearestIndex(unix, 310000), 1); // closest to 300s
  assert.equal(occ.nearestIndex(unix, 700000), 2); // 700s closer to 600 than 900
  assert.equal(occ.nearestIndex(unix, -50), 0);
  assert.equal(occ.nearestIndex(unix, 9e9), 3);
  assert.equal(occ.nearestIndex([], 0), -1);
});

test("buildSensorTraces emits one trace per DEVICE, colored by the capability shade system", () => {
  const columns = {
    timestamp_unix: [0, 1, 2, 3],
    motion_1: [0, 1, 0, 0], motion_2: [0, 0, 1, 0], contact_1: [0, 0, 0, 1],
  };
  const devices = ["motion_1", "motion_2", "contact_1"];
  const deviceCapability = { motion_1: 0, motion_2: 0, contact_1: 1 };
  const traces = occ.buildSensorTraces(columns, devices, deviceCapability);
  const lines = traces.filter((t) => t.fill === "tozeroy"); // one crisp line per device
  assert.equal(lines.length, 3);
  assert.deepEqual(lines.map((t) => t.name), devices);
  // capability color SYSTEM: motion_1 + motion_2 (same capability) share a hue but get DISTINCT shades;
  // contact_1 (different capability) gets a different hue -> all three colors are distinct, valid hex.
  assert.notEqual(lines[0].line.color, lines[1].line.color);
  assert.notEqual(lines[0].line.color, lines[2].line.color);
  assert.match(lines[0].line.color, /^#[0-9a-f]{6}$/);
  assert.equal(lines[0].yaxis, "y");
  assert.equal(lines[1].yaxis, "y2");
});

test("buildSensorLayout stacks one row per device + a synced cursor (last shape)", () => {
  const columns = { timestamp_unix: [300, 600, 900, 1200], motion_1: [0, 1, 0, 0], motion_2: [0, 0, 1, 0] };
  const layout = occ.buildSensorLayout(columns, ["motion_1", "motion_2"], "#000", { motion_1: 0, motion_2: 0 });
  assert.ok(layout.yaxis && layout.yaxis2); // two device rows
  assert.equal(layout.annotations.length, 2);
  assert.ok(layout.annotations[0].text.endsWith("motion_1")); // glyph + label
  // shapes = per-row baseline lanes + a leading-edge glow (len-2) + the cursor (len-1, stays LAST)
  const s = layout.shapes;
  assert.ok(Array.isArray(s) && s.length >= 3);
  assert.equal(s[s.length - 2].line.width, 10); // leading-edge glow
  assert.equal(s[s.length - 2].opacity, 0);     // starts invisible (controller animates it)
  assert.ok(s[s.length - 1].line.width < 10);   // the cursor line stays last
});

test("xAxisValues uses UTC epoch-ms (timestamp_unix), not the naive-local ISO string (flush playback)", () => {
  const steps = {
    timestamp: ["2026-04-20 15:14:00", "2026-04-20 15:19:00"], // naive-local string (would parse LOCAL)
    timestamp_unix: [1776698040, 1776698340],
    p_occupy: [0.1, 0.9], door_event_exists: [0, 0], y_state: [0, 1],
    p_stay: [0.5, 0.5], p_enter: [0.3, 0.3], p_leave: [0.2, 0.2], y_event: [0, 0],
  };
  const traces = occ.buildOccupancyTraces(steps, {});
  const withX = traces.find((t) => Array.isArray(t.x) && t.x.length);
  // curve x must equal timestamp_unix*1000 (the cursor/range basis) -> flush in every timezone
  assert.equal(withX.x[0], 1776698040 * 1000);
  // identical basis to the sensor panel for the same grid
  const st = occ.buildSensorTraces({ timestamp_unix: steps.timestamp_unix, motion_1: [0, 1] },
    ["motion_1"], { motion_1: 0 });
  assert.equal(withX.x[0], st[0].x[0]);
});

test("occupancyStatusText narrates recent door events but falls back to state when stale", () => {
  assert.equal(occ.occupancyStatusText(true, 2, 0), "방금 누군가 들어왔어요");
  assert.equal(occ.occupancyStatusText(true, 1, 5), "5분 전 나갔어요");
  assert.equal(occ.occupancyStatusText(true, 2, 120), "집에 사람이 있는 것 같아요"); // stale -> state
  assert.equal(occ.occupancyStatusText(false, 0, null), "집이 비어 있는 것 같아요");
});

test("confidenceLabel buckets certainty", () => {
  assert.equal(occ.confidenceLabel(0.92), "매우 확실");
  assert.equal(occ.confidenceLabel(0.7), "비교적 확실");
  assert.equal(occ.confidenceLabel(0.4), "애매함");
});

test("dailyDateTicks gives explicit daily MM-DD ticks across the window (no raw epoch-ms)", () => {
  const r = [Date.UTC(2026, 3, 20), Date.UTC(2026, 3, 26)];
  const dt = occ.dailyDateTicks(r);
  assert.equal(dt.tickvals.length, 7);
  assert.equal(dt.ticktext[0], "04-20");
  assert.equal(dt.ticktext[6], "04-26");
  assert.equal(dt.tickvals[0], Date.UTC(2026, 3, 20)); // first tick is a real epoch-ms value
  assert.equal(occ.dailyDateTicks(null), null);
  // a mid-day window start still anchors the first tick at the start, labelled by its date
  const dt2 = occ.dailyDateTicks([Date.UTC(2026, 3, 20, 15, 14), Date.UTC(2026, 3, 26, 21, 21)]);
  assert.equal(dt2.ticktext[0], "04-20");
  assert.equal(dt2.ticktext[dt2.ticktext.length - 1], "04-26");
});

test("both layouts use tickmode:array date ticks (bulletproof; no dtick/tickformat)", () => {
  const steps = { timestamp_unix: [Date.UTC(2026, 3, 20) / 1000, Date.UTC(2026, 3, 26) / 1000],
    p_occupy: [0.2, 0.8], y_state: [0, 1] };
  const occL = occ.buildOccupancyLayout(steps, {}, null);
  assert.equal(occL.xaxis.tickmode, "array");
  assert.ok(Array.isArray(occL.xaxis.tickvals) && occL.xaxis.ticktext[0] === "04-20");
  assert.equal(occL.xaxis.dtick, undefined);          // the fragile auto-tick spec is gone
  const senL = occ.buildSensorLayout({ timestamp_unix: steps.timestamp_unix, motion_1: [0, 1] },
    ["motion_1"], "#000", { motion_1: 0 });
  assert.equal(senL.xaxis.tickmode, "array");          // identical on both panels
  assert.deepEqual(senL.xaxis.ticktext, occL.xaxis.ticktext);
});

test("dwellRun counts the trailing same-state run and flips at 0.5", () => {
  assert.deepEqual(occ.dwellRun([0.1, 0.9, 0.8, 0.7], 3), { steps: 3, occupied: true });
  assert.deepEqual(occ.dwellRun([0.9, 0.1, 0.2], 2), { steps: 2, occupied: false });
  assert.deepEqual(occ.dwellRun([], 0), { steps: 0, occupied: false });
});

test("formatDwell switches 분/시간 wording by state and is null-safe", () => {
  assert.equal(occ.formatDwell(true, 150), "재실 2시간 30분째");
  assert.equal(occ.formatDwell(true, 45), "재실 45분째");
  assert.equal(occ.formatDwell(false, 30), "30분째 비어있음");
  assert.equal(occ.formatDwell(true, null), "--");
});

test("sparklinePoints maps a trailing window into the viewBox with inverted y", () => {
  const pts = occ.sparklinePoints([0, 0.5, 1], 2, 5, { w: 100, h: 20 });
  assert.equal(pts.length, 3);
  assert.equal(pts[0], "0.0,20.0");   // p=0 -> bottom
  assert.equal(pts[2], "100.0,0.0");  // p=1 -> top
  assert.deepEqual(occ.sparklinePoints([], -1, 5), []);
});

test("hourOf + timeOfDayKo bucket the day", () => {
  assert.equal(occ.hourOf("2026-04-20 15:14:50"), 15);
  assert.equal(occ.timeOfDayKo(2), "새벽");
  assert.equal(occ.timeOfDayKo(14), "오후");
  assert.equal(occ.timeOfDayKo(23), "밤");
});

test("recentSummary + summaryTextKo over a trailing window", () => {
  const s = occ.recentSummary(
    { p_occupy: [1, 1, 0, 1], door_event_exists: [1, 0, 0, 1], y_event: [2, 0, 0, 1] }, 3, 4);
  assert.equal(s.count, 4);
  assert.equal(s.enters, 1);
  assert.equal(s.leaves, 1);
  assert.ok(Math.abs(s.occupiedFrac - 0.75) < 1e-9);
  assert.equal(occ.summaryTextKo(s, 6), "지난 6시간: 재실 75% · 귀가 1회 · 외출 1회");
  assert.equal(occ.summaryTextKo(null, 6), "--");
});

test("buildUnifiedLayout(steps, null) reproduces today's occupancy+event main chart (one xaxis)", () => {
  const steps = sampleSteps();
  const U = occ.buildUnifiedLayout(steps, null, {}, null);
  const M = occ.buildOccupancyLayout(steps, {}, null);
  assert.deepEqual(U.yaxis.domain, M.yaxis.domain);   // occ [0.46,1]
  assert.deepEqual(U.yaxis2.domain, M.yaxis2.domain); // event [0,0.36]
  assert.equal(U.xaxis.tickmode, "array");
  assert.equal(U.yaxis3, undefined);                  // no device rows
});

test("buildUnifiedLayout with devices stacks occ/event/device rows on ONE shared xaxis", () => {
  const steps = sampleSteps();
  const sensor = { columns: { timestamp_unix: steps.timestamp_unix, motion_1: [0, 1, 0, 1, 0, 1], power_1: [10, 12, 11, 13, 12, 14] },
    devices: ["motion_1", "power_1"], deviceCapability: { motion_1: 0, power_1: 3 } };
  const U = occ.buildUnifiedLayout(steps, sensor, {}, { x: 5, cursorColor: "#000", pulseColor: "#888" });
  // occ on top, event below, then 2 device rows (base=3 since hasEvent): y3, y4
  assert.ok(U.yaxis.domain[0] >= U.yaxis2.domain[1]);   // occ above event
  assert.ok(U.yaxis2.domain[0] >= U.yaxis3.domain[1]);  // event above device row 0
  assert.ok(U.yaxis3.domain[0] >= U.yaxis4.domain[1]);  // device rows ordered top->bottom
  assert.equal(U.yaxis3.anchor, "x");
  assert.equal(U.yaxis4.anchor, "x");
  assert.equal(U.xaxis.anchor, "y4");                   // xaxis anchored to the bottom-most device axis
  // exactly ONE xaxis (the regression guard for the two-figure misalignment bug)
  assert.equal(Object.keys(U).filter((k) => k === "xaxis" || /^xaxis[0-9]/.test(k)).length, 1);
  // shapes: cursor LAST (xref:x), pulse len-2, glow len-3
  const s = U.shapes;
  assert.equal(s[s.length - 1].xref, "x");
  assert.equal(s[s.length - 1].line.width, 2);          // cursor
  assert.equal(s[s.length - 3].line.width, 10);         // leading-edge glow
});

test("buildUnifiedTraces appends one device line per selected device on the stacked y-axes", () => {
  const steps = sampleSteps();
  const sensor = { columns: { timestamp_unix: steps.timestamp_unix, motion_1: [0, 1, 0, 1, 0, 1], power_1: [1, 2, 3, 4, 5, 6] },
    devices: ["motion_1", "power_1"], deviceCapability: { motion_1: 0, power_1: 3 } };
  const T = occ.buildUnifiedTraces(steps, sensor, {});
  const devLines = T.filter((t) => t.fill === "tozeroy" && (t.name === "motion_1" || t.name === "power_1"));
  assert.equal(devLines.length, 2);
  assert.deepEqual(devLines.map((t) => t.yaxis), ["y3", "y4"]); // base=3 (hasEvent)
});

test("buildSensorTraces wrapper still maps device 0 -> y (standalone panel unchanged)", () => {
  const cols = { timestamp_unix: [0, 300], motion_1: [0, 1], power_1: [1, 2] };
  const lines = occ.buildSensorTraces(cols, ["motion_1", "power_1"], { motion_1: 0, power_1: 3 })
    .filter((t) => t.fill === "tozeroy");
  assert.deepEqual(lines.map((t) => t.yaxis), ["y", "y2"]);
});

test("GT contract: occupancy traces carry the GT names + the GT band is type:rect/layer:below", () => {
  // a step fixture with door events of ALL THREE kinds (enter=2, leave=1, neutral=0) so every door trace emits
  const steps = {
    timestamp_unix: [0, 1, 2, 3, 4, 5], p_occupy: [0.1, 0.9, 0.8, 0.2, 0.7, 0.6],
    y_state: [0, 1, 1, 0, 1, 1], y_event: [0, 2, 0, 1, 0, 0],
    door_event_exists: [0, 1, 0, 1, 1, 0],
    p_stay: [0.8, 0.1, 0.6, 0.3, 0.1, 0.5], p_enter: [0.1, 0.8, 0.2, 0.1, 0.8, 0.2], p_leave: [0.1, 0.1, 0.2, 0.6, 0.1, 0.3],
  };
  const names = occ.buildOccupancyTraces(steps, {}).map((t) => t.name).filter(Boolean);
  ["door·enter", "door·leave", "door", "GT enter", "GT leave"].forEach((n) =>
    assert.ok(names.includes(n), `missing GT trace ${n}`));
  // predictions must NOT be in the GT set (they stay visible when GT is off)
  ["p_occupy", "stay", "enter", "leave"].forEach((n) => assert.ok(names.includes(n)));
  // the GT occupancy band = rect shapes, layer "below" (the selector applyOccupancyGtVisibility relies on)
  const band = occ.buildUnifiedLayout(steps, null, {}, null).shapes.filter((s) => s.type === "rect" && s.layer === "below");
  assert.ok(band.length >= 1);
});

test("sensorRowRange: state caps lock 0/1, analog caps fit a padded window (flat series centers)", () => {
  assert.deepEqual(occ.sensorRowRange([0, 1, 0, 1], 0), [-0.05, 1.05]); // state cap (motion)
  const r = occ.sensorRowRange([175, 176, 180, 178], 3);                // analog power
  assert.ok(r[0] < 175 && r[1] > 180 && r[1] - r[0] < 8);               // tight padded window
  const flat = occ.sensorRowRange([175, 175, 175], 2);                  // constant analog -> centered, non-zero
  assert.ok(flat[0] < 175 && flat[1] > 175 && flat[1] !== flat[0]);
  assert.deepEqual(occ.sensorRowRange([], 2), [-0.05, 1.05]);           // empty -> state lane fallback
});

test("capability color system: same capability shares a hue (distinct shades), caps differ", () => {
  const a = occ.shadeForDevice(3, 0, 3);  // power dev 0
  const b = occ.shadeForDevice(3, 2, 3);  // power dev 2
  assert.notEqual(a, b);                  // same hue family, different shade
  assert.match(a, /^#[0-9a-f]{6}$/);
  assert.equal(occ.shadeForDevice(3, 0, 1), occ.shadeForDevice(3, 0, 1)); // deterministic
  assert.notEqual(occ.shadeForDevice(3, 0, 1), occ.shadeForDevice(4, 0, 1)); // power vs energy
});

test("deviceShadeIndex groups devices by capability with ordinal + total", () => {
  const si = occ.deviceShadeIndex(["power_1", "power_2", "motion_1"],
    { power_1: 3, power_2: 3, motion_1: 0 });
  assert.deepEqual(si.power_2, { capId: 3, idx: 1, total: 2 });
  assert.deepEqual(si.motion_1, { capId: 0, idx: 0, total: 1 });
});

test("buildUnifiedLayout gives each analog device row its own fitted y-range", () => {
  const steps = sampleSteps();
  const sensor = { columns: { timestamp_unix: steps.timestamp_unix, power_1: [175, 176, 180, 178, 177, 179] },
    devices: ["power_1"], deviceCapability: { power_1: 3 } };
  const U = occ.buildUnifiedLayout(steps, sensor, {}, null);
  // power is analog -> the device axis range fits the data, not the default 0/1 lane
  assert.ok(U.yaxis3.range[0] > 100 && U.yaxis3.range[1] < 250);
});

test("nearestIndex + regionStats are index-surrogate aware (click/drag map to the right step)", () => {
  // REAL epoch seconds: plot x = timestamp_unix*1000 (ms); the target is ms.
  const real = [1776698040, 1776698340, 1776698640]; // 2026-04-20 15:14/15:19/15:24
  assert.equal(occ.nearestIndex(real, 1776698340 * 1000), 1);        // ms target -> step 1
  // INDEX SURROGATE: plot x = raw 0..N-1; the target is the raw index (no *1000).
  const surr = [0, 1, 2, 3, 4];
  assert.equal(occ.isIndexSurrogate(surr), true);
  assert.equal(occ.nearestIndex(surr, 3), 3);                        // raw index 3 -> step 3 (NOT step 0)
  assert.equal(occ.nearestIndex(surr, 0), 0);
  // regionStats over a surrogate drag-range [1,3] selects steps 1..3 (raw indices, not *1000)
  const steps = { timestamp_unix: [0, 1, 2, 3, 4], p_occupy: [0.1, 0.9, 0.8, 0.2, 0.7],
                  y_state: [0, 1, 1, 0, 1] };
  const s = occ.regionStats(steps, 1, 3);
  assert.equal(s.count, 3);                                          // steps 1,2,3 in range (not 0)
});

test("orderFollowDevices: contact < motion < power/energy < temperature; power/energy capped to 2 (power first)", () => {
  // caps = label -> type_id (motion0 contact1 temp2 power3 energy4 humidity5 switch6), house_0000-like
  const caps = {
    motion_1: 0, motion_2: 0, contact_1: 1,
    temperature_1: 2, temperature_2: 2, temperature_3: 2,
    power_1: 3, power_2: 3, energy_1: 4, energy_2: 4, humidity_1: 5, switch_1: 6,
  };
  const raw = ["motion_1", "motion_2", "contact_1", "temperature_1", "temperature_2",
    "temperature_3", "power_1", "power_2", "energy_1", "energy_2", "humidity_1", "switch_1"];
  assert.deepEqual(occ.orderFollowDevices(raw, caps), [
    "contact_1", "motion_1", "motion_2", "power_1", "power_2",
    "temperature_1", "temperature_2", "temperature_3", "humidity_1", "switch_1",
  ]);  // energy_1/2 suppressed: power already filled the <=2 power/energy budget
});

test("orderFollowDevices: graceful — non-array -> [], empty caps -> stable original order, energy-only kept <=2", () => {
  assert.deepEqual(occ.orderFollowDevices(null, {}), []);
  assert.deepEqual(occ.orderFollowDevices(["a", "b"], {}), ["a", "b"]);
  const caps = { energy_1: 4, energy_2: 4, energy_3: 4, contact_1: 1 };
  assert.deepEqual(occ.orderFollowDevices(["energy_1", "energy_2", "energy_3", "contact_1"], caps),
    ["contact_1", "energy_1", "energy_2"]);
});

test("stepToSensorIndexMap: identical grids -> identity; inserted rows -> nearest by time; monotone", () => {
  const steps = [0, 300, 600, 900];
  assert.deepEqual(Array.from(occ.stepToSensorIndexMap(steps, steps)), [0, 1, 2, 3]);
  // sensor grid has an extra row inserted at t=290 (a door row): nearest-by-time must skip past it
  const sensor = [0, 290, 300, 600, 900];
  const m = Array.from(occ.stepToSensorIndexMap(steps, sensor));
  assert.deepEqual(m, [0, 2, 3, 4]);
  for (let i = 1; i < m.length; i += 1) assert.ok(m[i] >= m[i - 1], "monotone");
});

test("stepToSensorIndexMap: shorter sensor grid clamps; surrogate steps -> clipped identity; empty -> []", () => {
  assert.deepEqual(Array.from(occ.stepToSensorIndexMap([0, 300, 600], [0, 300])), [0, 1, 1]);
  // surrogate steps (0..N-1 arange) must NOT be treated as epoch seconds
  assert.deepEqual(Array.from(occ.stepToSensorIndexMap([0, 1, 2], [1776698090, 1776698390, 1776698690])),
    [0, 1, 2]);
  assert.equal(occ.stepToSensorIndexMap([], [0, 300]).length, 0);
  assert.deepEqual(Array.from(occ.stepToSensorIndexMap([0, 300], [])), [0, 0]);
});

test("comboPresetGroups: groups filtered to present capabilities; door needs contact; solo counts devices", () => {
  const sensors = [
    { type_id: 0, capability: "motion", devices: ["motion_1", "motion_2"] },
    { type_id: 1, capability: "contact", devices: ["contact_1"] },
    { type_id: 2, capability: "temperature", devices: ["t1", "t2", "t3"] },
    { type_id: 5, capability: "humidity", devices: ["h1"] },
  ];
  const g = occ.comboPresetGroups(sensors);
  assert.deepEqual(g.solo.map((p) => p.ids), [[0], [1], [2], [5]]);
  assert.ok(g.solo[0].label.includes("×2") && g.solo[2].label.includes("×3"));
  assert.deepEqual(g.door.map((p) => p.ids), [[0, 1], [1, 2], [1, 5]]);
  // power(3)/energy(4) absent -> presets needing them are dropped; the rest survive
  assert.ok(g.recommend.every((p) => p.ids.every((i) => [0, 1, 2, 5].includes(i))));
  assert.ok(g.recommend.some((p) => p.ids.join("-") === "0-1"));
  // no-switch house: 스위치 제외 == 전체 센서 -> deduped to one chip
  const keys = g.recommend.map((p) => p.ids.join("-"));
  assert.equal(new Set(keys).size, keys.length);
});

test("comboPresetGroups: no contact -> empty door group; empty sensors -> all groups empty", () => {
  const g = occ.comboPresetGroups([{ type_id: 0, capability: "motion", devices: ["m"] }]);
  assert.deepEqual(g.door, []);
  const e = occ.comboPresetGroups([]);
  assert.deepEqual([e.recommend, e.solo, e.door], [[], [], []]);
});
