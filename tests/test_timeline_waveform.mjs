import assert from "node:assert/strict";
import {test} from "node:test";
import {waveformColumns, waveformWindows} from "../web/timeline-waveform.js";

test("waveform columns distinguish unmeasured gaps from measured silence in windowed analysis", () => {
  const windows = waveformWindows({audioEnvelopes: [
    {startMs: 20, durationMs: 20, peaks: [0, 128]},
    {startMs: 60, durationMs: 20, peaks: [255, 2]},
  ]});
  assert.deepEqual([...waveformColumns(windows, 10, 10, 8)], [-1, 0, 128, -1, -1, 255, 2, -1]);
});

test("waveform peak pooling keeps transients and tracks the viewport inside a source bin", () => {
  const windows = waveformWindows({audioEnvelope: {startMs: 100, durationMs: 40, peaks: [4, 251, 37, 2]}});
  assert.deepEqual([...waveformColumns(windows, 100, 20, 2)], [251, 37]);
  assert.deepEqual([...waveformColumns(windows, 112, 2, 5)], [251, 251, 251, 251, 37]);
  assert.deepEqual(waveformWindows({}), []);
  assert.deepEqual(waveformWindows({audioEnvelope: {startMs: 0, durationMs: 100, peaks: Array(1025).fill(1)}}), []);
});
