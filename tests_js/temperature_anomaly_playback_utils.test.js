const assert = require("node:assert/strict");
const test = require("node:test");

const pb = require("../src/tsfm_playground/static/temperature_anomaly_playback_utils.js");

const segments = [
  {
    segment_id: "segment_cold",
    start_index: 5,
    end_index: 6,
    direction: "drop",
    time_range: "10:30~10:40",
  },
];

test("transitionForFrame pauses once when playback enters an anomaly segment", () => {
  const state = pb.createEventState();
  const transition = pb.transitionForFrame(state, segments, 4, 5, { maxIndex: 10 });

  assert.equal(transition.pause, true);
  assert.equal(transition.snapIndex, 5);
  assert.equal(transition.trigger.phase, "start");
  assert.equal(transition.trigger.segmentId, "segment_cold");
  assert.equal(state.activeSegmentId, "segment_cold");
  assert.equal(state.describedStarts.has("segment_cold"), true);
});

test("transitionForFrame does not retrigger while resuming inside the same segment", () => {
  const state = pb.createEventState();
  pb.transitionForFrame(state, segments, 4, 5, { maxIndex: 10 });

  const transition = pb.transitionForFrame(state, segments, 5, 6, { maxIndex: 10 });

  assert.equal(transition.pause, false);
  assert.equal(transition.trigger, null);
  assert.equal(state.activeSegmentId, "segment_cold");
  assert.equal(state.describedStarts.size, 1);
});

test("transitionForFrame pauses once when playback exits an anomaly segment", () => {
  const state = pb.createEventState();
  pb.transitionForFrame(state, segments, 4, 5, { maxIndex: 10 });
  pb.transitionForFrame(state, segments, 5, 6, { maxIndex: 10 });

  const end = pb.transitionForFrame(state, segments, 6, 7, { maxIndex: 10 });
  const after = pb.transitionForFrame(state, segments, 7, 8, { maxIndex: 10 });

  assert.equal(end.pause, true);
  assert.equal(end.snapIndex, 7);
  assert.equal(end.trigger.phase, "end");
  assert.equal(end.trigger.segmentId, "segment_cold");
  assert.equal(state.activeSegmentId, null);
  assert.equal(state.describedEnds.has("segment_cold"), true);
  assert.equal(after.pause, false);
  assert.equal(after.trigger, null);
  assert.equal(state.describedEnds.size, 1);
});

test("playbackTimeline maps comparison offsets to original series indexes", () => {
  const timeline = pb.playbackTimeline([
    { index: 3, actual: 21.0 },
    { index: 5, actual: 19.4 },
    { index: 6, actual: 19.2 },
  ]);

  assert.equal(timeline.n, 3);
  assert.equal(timeline.startIndex, 3);
  assert.equal(timeline.endIndex, 6);
  assert.deepEqual(pb.frameAt(timeline, 1), {
    offset: 1,
    index: 5,
    point: { index: 5, actual: 19.4, offset: 1 },
  });
  assert.equal(pb.offsetForIndex(timeline, 6), 2);
});

test("syncActiveSegment follows the frame index without describing events", () => {
  const state = pb.createEventState();

  assert.equal(pb.syncActiveSegment(state, segments, 5), "segment_cold");
  assert.equal(state.describedStarts.size, 0);
  assert.equal(pb.syncActiveSegment(state, segments, 7), null);
  assert.equal(state.activeSegmentId, null);
});
