import assert from "node:assert/strict";
import test from "node:test";
import {paintTextureGrid, prepareTextureGrid} from "../web/video-texture-grid.js";

const flat = {angleDeg: null, coherence: 0, strength: 0};
const cells = Array(16).fill(flat);
cells[1] = {angleDeg: 30, coherence: .89, strength: .75};
const grid = {columns: 4, rows: 4, bounds: [0, .1, 1, .8], cells};

test("the texture overlay uses only valid undirected axes", () => {
  const prepared = prepareTextureGrid({textureGrid: grid});
  assert.deepEqual(prepared.bounds, [0, .1, 1, .8]);
  assert.equal(prepared.axes.length, 1);
  const [axis] = prepared.axes;
  assert.deepEqual([axis.col, axis.row, axis.label], [1, 0, "30°"]);
  assert.equal(Math.round(Math.atan2(axis.dy, axis.dx) * 180 / Math.PI), 30);
  assert.equal(prepareTextureGrid({contrastGrid: grid}), null);
  assert.equal(prepareTextureGrid({textureGrid: {...grid, bounds: [0, .3, 1, .8]}}), null);
});

test("portrait or small previews retain the direction segments without overflowing angle labels", () => {
  const prepared = prepareTextureGrid({textureGrid: grid});
  const segments = [], text = [];
  const ctx = {
    save() {}, restore() {}, beginPath() {}, stroke() {}, strokeText() {},
    moveTo: (...point) => segments.push(point),
    lineTo: (...point) => segments.push(point),
    fillText: value => text.push(value),
  };
  paintTextureGrid(ctx, 120, 100, prepared);
  assert.deepEqual(segments.slice(0, 2), [[0, 10], [0, 90]]);
  assert.deepEqual(text, []);
  segments.length = 0;
  paintTextureGrid(ctx, 480, 240, prepared, {showGrid: false});
  assert.equal(segments.length, 2);
  assert.ok(segments[0][0] < segments[1][0] && segments[0][1] < segments[1][1]);
  assert.deepEqual(text, ["30°"]);
});

test("subdivided texture cells paint the child axes in row-major order", () => {
  const nested = cells.slice();
  nested[1] = {...nested[1], children: [flat, {...nested[1], angleDeg: -10}, flat, {...nested[1], angleDeg: 40}]};
  const prepared = prepareTextureGrid({textureGrid: {...grid, cells: nested}});
  assert.deepEqual(prepared.splits, [{col: 1, row: 0}]);
  assert.deepEqual(prepared.axes.map(({col, row, span, label}) => [col, row, span, label]),
    [[1.5, 0, .5, "-10°"], [1.5, .5, .5, "40°"]]);
  nested[1].children[0] = {angleDeg: 180, coherence: 1, strength: 1};
  const legacy = prepareTextureGrid({textureGrid: {...grid, cells: nested}});
  assert.deepEqual(legacy.splits, []);
  assert.equal(legacy.axes[0].label, "30°");
});
