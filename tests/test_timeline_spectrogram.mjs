import assert from "node:assert/strict";
import {test} from "node:test";
import {mountTimelineSpectrogram} from "../web/timeline-spectrogram.js";

/** Capture the actual tile rectangles and canvas lifetime without a browser renderer. */
function fixture(t) {
  const draws = [];
  const context = {
    clearRect() { draws.length = 0; },
    drawImage(...args) { draws.push(args); },
    createImageData(width, height) { return {data: new Uint8ClampedArray(width * height * 4)}; },
    getImageData() { return this.createImageData(256, 1); },
    createLinearGradient() { return {addColorStop() {}}; },
    putImageData() {}, fillRect() {},
  };
  globalThis.window = {devicePixelRatio: 1};
  globalThis.document = {createElement: () => ({getContext: () => context, style: {}, setAttribute() {}})};
  t.after(() => { delete globalThis.document; delete globalThis.window; });
  const canvases = [];
  const track = {append(canvas) { canvases.push(canvas); }};
  return {draws, track, canvases};
}

/** Two equal frequency tiles at different intensities stand for different source tones. */
function tile(startMs, value) {
  return {startMs, durationMs: 1000, columns: 100, pixels: btoa(String.fromCharCode(value).repeat(6400))};
}

test("repeated zoom preserves one canvas and a single transition at the source cursor", t => {
  const {draws, track, canvases} = fixture(t);
  const a = tile(0, 20), b = tile(900, 80);
  const windows = [b, a, a];
  const paint = mountTimelineSpectrogram(track, windows);
  for (let index = 0; index < 10; index++) {
    const scale = index % 2 ? .2 : .1;
    const lead = 60;
    paint(1000 * scale, 240, lead, scale);
    assert.equal(draws.length, 2);
    assert.equal(draws[0][5] + draws[0][7], lead);
    assert.equal(draws[1][5], lead);
    assert.equal(draws[1][1], 10, "skip the first 100 ms of the overlapping tile");
  }
  assert.equal(canvases.length, 1);
  assert.deepEqual(windows, [b, a, a]);
  window.devicePixelRatio = 2;
  paint(200, 240, 60, .2);
  assert.equal(canvases[0].width, 480);
  assert.equal(draws[1][5], 120);
});

test("invalid duplicates and unmeasured gaps do not hide usable measurements", t => {
  const {draws, track} = fixture(t);
  const paint = mountTimelineSpectrogram(track, [{...tile(0, 2), pixels: "?"}, tile(0, 1), tile(1200, 2)]);
  paint(0, 300, 0, .1);
  assert.equal(draws.length, 2);
  assert.equal(draws[0][7], 100);
  assert.equal(draws[1][5], 120);
});
