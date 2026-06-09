const assert = require("node:assert/strict");
const test = require("node:test");

const pb = require("../src/tsfm_playground/static/occupancy_playback_utils.js");

test("playbackTimeline uses timestamp_unix and derives stepDt", () => {
  const tl = pb.playbackTimeline({ timestamp_unix: [0, 300, 600, 900], p_occupy: [0, 0, 0, 0] });
  assert.equal(tl.n, 4);
  assert.equal(tl.t0, 0);
  assert.equal(tl.t1, 900000); // epoch SECONDS -> MILLISECONDS
  assert.equal(tl.stepDt, 300000);
  assert.equal(tl.realTime, true);
});

test("playbackTimeline falls back to step index when no timestamp_unix", () => {
  const tl = pb.playbackTimeline({ p_occupy: [0.1, 0.2, 0.3] });
  assert.deepEqual(tl.xs, [0, 1, 2]);
  assert.equal(tl.stepDt, 1);
  assert.equal(tl.realTime, false);
});

test("playbackTimeline treats ISO timestamps as real time when timestamp_unix is absent", () => {
  const tl = pb.playbackTimeline({
    timestamp: ["2026-04-20T00:00:00Z", "2026-04-20T00:05:00Z", "2026-04-20T00:10:00Z"],
    p_occupy: [0.1, 0.2, 0.3],
  });
  assert.deepEqual(tl.xs, [
    Date.parse("2026-04-20T00:00:00Z"),
    Date.parse("2026-04-20T00:05:00Z"),
    Date.parse("2026-04-20T00:10:00Z"),
  ]);
  assert.equal(tl.stepDt, 300000);
  assert.equal(tl.realTime, true);
  assert.equal(pb.playbackRateLabel(6, 500, tl), "1초 ≈ 1시간");
});

test("frameAt clamps to [0, n-1] and maps to x", () => {
  const tl = pb.playbackTimeline({ timestamp_unix: [0, 300, 600], p_occupy: [0, 0, 0] });
  assert.deepEqual(pb.frameAt(tl, -5), { index: 0, x: 0 });
  assert.deepEqual(pb.frameAt(tl, 1.4), { index: 1, x: 300000 });
  assert.deepEqual(pb.frameAt(tl, 99), { index: 2, x: 600000 });
});

test("advanceFrac scales with speed and msPerStep", () => {
  assert.equal(pb.advanceFrac(0, 600, 1, 600), 1);
  assert.equal(pb.advanceFrac(0, 600, 4, 600), 4);
  assert.equal(pb.advanceFrac(2, 300, 2, 600), 3);
});

test("playbackRateLabel describes data time per wall-clock second", () => {
  const tl = pb.playbackTimeline({ timestamp_unix: [0, 300, 600, 900], p_occupy: [0, 0, 0, 0] });
  assert.equal(pb.playbackRateLabel(1, 500, tl), "1초 ≈ 10분");
  assert.equal(pb.playbackRateLabel(3, 500, tl), "1초 ≈ 30분");
  assert.equal(pb.playbackRateLabel(6, 500, tl), "1초 ≈ 1시간");
  assert.equal(pb.playbackRateLabel(24, 500, tl), "1초 ≈ 4시간");
});

test("playbackRateLabel falls back to steps when timestamps are synthetic", () => {
  const tl = pb.playbackTimeline({ p_occupy: [0.1, 0.2, 0.3] });
  assert.equal(pb.playbackRateLabel(1, 500, tl), "초당 2 step");
});

test("windowRange follows the cursor only when enabled", () => {
  const tl = pb.playbackTimeline({ timestamp_unix: [0, 300, 600, 900], p_occupy: [0, 0, 0, 0] });
  assert.equal(pb.windowRange(tl, 600000, false, 2), null);
  assert.deepEqual(pb.windowRange(tl, 600000, true, 2), [0, 600000]); // 600000 - 2*300000 (ms)
});

test("cursorShape / futureMaskShape produce relayout-able shapes", () => {
  const c = pb.cursorShape(600, "#111");
  assert.equal(c.type, "line");
  assert.equal(c.x0, 600);
  assert.equal(c.x1, 600);
  const m = pb.futureMaskShape(600, 900);
  assert.equal(m.type, "rect");
  assert.equal(m.x0, 600);
  assert.equal(m.x1, 900);
});


test("doorCrossing finds the first door index advanced past between frames", () => {
  const doors = [10, 42, 100];
  assert.equal(pb.doorCrossing(doors, 5, 12), 10);   // crossed 10 in (5,12]
  assert.equal(pb.doorCrossing(doors, 10, 10), -1);  // no advance
  assert.equal(pb.doorCrossing(doors, 41, 42), 42);  // inclusive upper
  assert.equal(pb.doorCrossing(doors, 42, 41), 42);  // order-independent
  assert.equal(pb.doorCrossing(doors, 43, 99), -1);  // none in span
  assert.equal(pb.doorCrossing([], 0, 100), -1);
});

test("windowRange anchors a fixed-width follow window inside [t0,t1] (never zero-width)", () => {
  const tl = { t0: 0, t1: 1000000, stepDt: 1000, n: 1001 };
  assert.equal(pb.windowRange(tl, 0, false, 100), null);            // follow off -> no window
  assert.deepEqual(pb.windowRange(tl, 0, true, 100), [0, 100000]);  // at the start: anchored, width 100k (>0)
  assert.deepEqual(pb.windowRange(tl, 500000, true, 100), [400000, 500000]); // mid: ends at the cursor
  assert.deepEqual(pb.windowRange(tl, 1000000, true, 100), [900000, 1000000]); // at the end: anchored
  assert.deepEqual(pb.windowRange(tl, 0, true, 5000), [0, 1000000]); // window >= span -> full range
});
