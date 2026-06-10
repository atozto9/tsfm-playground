// Pure helpers for temperature anomaly playback. Segment boundaries are inclusive original
// time-series indexes; playback offsets are zero-based positions inside assessment.comparisons.
(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  root.TSFMTemperatureAnomalyPlayback = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  function toInt(value) {
    const number = Number(value);
    return Number.isInteger(number) ? number : null;
  }

  function segmentId(segment) {
    const explicit = String(segment && segment.segment_id ? segment.segment_id : "").trim();
    if (explicit) return explicit;
    const start = toInt(segment && (segment.start_index ?? segment.startIndex));
    const end = toInt(segment && (segment.end_index ?? segment.endIndex));
    if (start == null) return "";
    return `segment_${start}_${end == null ? start : end}`;
  }

  function normalizeSegments(segments) {
    return (Array.isArray(segments) ? segments : [])
      .map((segment, offset) => {
        const startIndex = toInt(segment.start_index ?? segment.startIndex);
        const endIndex = toInt(segment.end_index ?? segment.endIndex ?? startIndex);
        if (startIndex == null || endIndex == null) return null;
        const start = Math.min(startIndex, endIndex);
        const end = Math.max(startIndex, endIndex);
        return {
          ...segment,
          id: segmentId(segment) || `segment_${offset + 1}`,
          startIndex: start,
          endIndex: end,
          raw: segment,
        };
      })
      .filter(Boolean)
      .sort((left, right) => left.startIndex - right.startIndex || left.endIndex - right.endIndex);
  }

  function segmentAtIndex(segments, index) {
    const idx = toInt(index);
    if (idx == null) return null;
    return normalizeSegments(segments).find((segment) => (
      idx >= segment.startIndex && idx <= segment.endIndex
    )) || null;
  }

  function segmentById(segments, id) {
    const target = String(id || "");
    if (!target) return null;
    return normalizeSegments(segments).find((segment) => segment.id === target) || null;
  }

  function ensureSet(value) {
    if (value instanceof Set) return value;
    return new Set(Array.isArray(value) ? value : []);
  }

  function createEventState() {
    return {
      activeSegmentId: null,
      describedStarts: new Set(),
      describedEnds: new Set(),
    };
  }

  function emptyTransition(state) {
    return {
      pause: false,
      trigger: null,
      snapIndex: null,
      activeSegmentId: state.activeSegmentId || null,
    };
  }

  function firstEnteredSegment(segments, previousIndex, nextIndex) {
    const prev = toInt(previousIndex);
    const next = toInt(nextIndex);
    if (prev == null || next == null || next <= prev) return null;
    return normalizeSegments(segments).find((segment) => (
      prev < segment.startIndex && next >= segment.startIndex
    )) || null;
  }

  function transitionForFrame(state, segmentsInput, previousIndex, nextIndex, options) {
    const eventState = state || createEventState();
    eventState.describedStarts = ensureSet(eventState.describedStarts);
    eventState.describedEnds = ensureSet(eventState.describedEnds);
    const segments = normalizeSegments(segmentsInput);
    const previous = toInt(previousIndex);
    const next = toInt(nextIndex);
    if (previous == null || next == null || next <= previous) {
      return emptyTransition(eventState);
    }

    const active = segmentById(segments, eventState.activeSegmentId)
      || segmentAtIndex(segments, previous);
    if (active) {
      if (next <= active.endIndex) {
        eventState.activeSegmentId = active.id;
        return emptyTransition(eventState);
      }
      eventState.activeSegmentId = null;
      if (!eventState.describedEnds.has(active.id)) {
        eventState.describedEnds.add(active.id);
        const maxIndex = toInt(options && options.maxIndex);
        const snapIndex = maxIndex == null
          ? active.endIndex + 1
          : Math.min(maxIndex, active.endIndex + 1);
        return {
          pause: true,
          trigger: { phase: "end", segment: active, segmentId: active.id },
          snapIndex,
          activeSegmentId: null,
        };
      }
    }

    const entered = firstEnteredSegment(segments, previous, next);
    if (!entered) return emptyTransition(eventState);
    eventState.activeSegmentId = entered.id;
    if (eventState.describedStarts.has(entered.id)) {
      return emptyTransition(eventState);
    }
    eventState.describedStarts.add(entered.id);
    return {
      pause: true,
      trigger: { phase: "start", segment: entered, segmentId: entered.id },
      snapIndex: entered.startIndex,
      activeSegmentId: entered.id,
    };
  }

  function syncActiveSegment(state, segments, index) {
    const eventState = state || createEventState();
    const segment = segmentAtIndex(segments, index);
    eventState.activeSegmentId = segment ? segment.id : null;
    return eventState.activeSegmentId;
  }

  function playbackTimeline(comparisons) {
    const points = (Array.isArray(comparisons) ? comparisons : [])
      .map((point, offset) => {
        const index = toInt(point && point.index);
        return index == null ? null : { ...point, offset, index };
      })
      .filter(Boolean);
    return {
      points,
      n: points.length,
      startIndex: points.length ? points[0].index : 0,
      endIndex: points.length ? points[points.length - 1].index : 0,
    };
  }

  function frameAt(timeline, frac) {
    if (!timeline || !timeline.points || timeline.points.length <= 0) {
      return { offset: 0, index: 0, point: null };
    }
    const maxOffset = timeline.points.length - 1;
    const offset = Math.max(0, Math.min(maxOffset, Math.round(Number(frac) || 0)));
    const point = timeline.points[offset];
    return { offset, index: point.index, point };
  }

  function offsetForIndex(timeline, index) {
    if (!timeline || !timeline.points || !timeline.points.length) return 0;
    const idx = Number(index);
    let best = timeline.points[0];
    let bestDistance = Math.abs(best.index - idx);
    timeline.points.forEach((point) => {
      const distance = Math.abs(point.index - idx);
      if (distance < bestDistance) {
        best = point;
        bestDistance = distance;
      }
    });
    return best.offset;
  }

  function advanceFrac(frac, dtMs, speed, msPerStep) {
    const ms = msPerStep > 0 ? msPerStep : 1;
    return (Number(frac) || 0) + ((Number(dtMs) || 0) * (Number(speed) || 0)) / ms;
  }

  function playbackRateLabel(speed, msPerStep) {
    const cadence = msPerStep > 0 ? msPerStep : 1;
    const pointsPerSecond = (Number(speed) || 0) * 1000 / cadence;
    const rounded = Math.abs(pointsPerSecond - Math.round(pointsPerSecond)) < 0.05
      ? String(Math.round(pointsPerSecond))
      : String(Math.round(pointsPerSecond * 10) / 10);
    return `초당 ${rounded} point`;
  }

  function timestampMs(value) {
    const match = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/.exec(String(value || ""));
    if (!match) return null;
    const [, year, month, day, hour, minute] = match.map(Number);
    return Date.UTC(year, month - 1, day, hour, minute);
  }

  function eventTimelineToleranceMs(pointsWithTime, explicitToleranceMs) {
    const explicit = Number(explicitToleranceMs);
    if (Number.isFinite(explicit) && explicit >= 0) return explicit;
    const deltas = pointsWithTime
      .slice(1)
      .map((item, index) => item.ms - pointsWithTime[index].ms)
      .filter((delta) => Number.isFinite(delta) && delta > 0)
      .sort((left, right) => left - right);
    if (!deltas.length) return 0;
    return deltas[Math.floor(deltas.length / 2)] / 2;
  }

  function nearestTimelinePoint(pointsWithTime, eventMs) {
    return pointsWithTime.reduce((best, item) => {
      const distance = Math.abs(item.ms - eventMs);
      return !best || distance < best.distance ? { point: item.point, distance } : best;
    }, null)?.point || null;
  }

  function inputEventTimelineItems(events, chart, options) {
    if (!Array.isArray(events) || !events.length || !chart?.points?.length) return [];
    const points = chart.points;
    const maxOffset = Math.max(1, points.length - 1);
    const pointByIndex = new Map(points.map((point) => [toInt(point.index), point]));
    const pointsWithTime = points
      .map((point) => ({ point, ms: timestampMs(point.timestamp) }))
      .filter((item) => item.ms != null)
      .sort((left, right) => left.ms - right.ms);
    const firstMs = pointsWithTime[0]?.ms;
    const lastMs = pointsWithTime.at(-1)?.ms;
    const toleranceMs = eventTimelineToleranceMs(pointsWithTime, options?.toleranceMs);

    return events
      .map((event) => {
        const eventMs = timestampMs(event?.timestamp);
        let point = null;
        if (eventMs != null && firstMs != null && lastMs != null) {
          if (eventMs < firstMs - toleranceMs || eventMs > lastMs + toleranceMs) {
            return null;
          }
          point = nearestTimelinePoint(pointsWithTime, eventMs);
        } else {
          point = pointByIndex.get(toInt(event?.index)) || null;
        }
        if (!point) return null;
        return {
          event,
          point,
          xRatio: point.offset / maxOffset,
        };
      })
      .filter(Boolean)
      .sort((left, right) => left.point.offset - right.point.offset);
  }

  return {
    normalizeSegments,
    segmentAtIndex,
    segmentById,
    createEventState,
    transitionForFrame,
    syncActiveSegment,
    playbackTimeline,
    frameAt,
    offsetForIndex,
    advanceFrac,
    playbackRateLabel,
    inputEventTimelineItems,
  };
});
