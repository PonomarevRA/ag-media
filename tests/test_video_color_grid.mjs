import assert from "node:assert/strict";
import test from "node:test";
import {frameAnalysisAt, indexFrameAnalysis} from "../web/video-overlay.js";
import {paintRgbGrid, prepareRgbGrid} from "../web/video-color-grid.js";

const measured = {lumaP10: 12, lumaP50: 24, lumaP90: 42, shadowClip: .1, highlightClip: 0, detail: .2};
const color = {rgb: [50, 100, 150], rgbSpread: [60, 60, 60]};
const grid = {columns: 4, rows: 4, bounds: [0, .1, 1, .8], cells: Array(16).fill(measured)};

test("RGB leaves preserve letterboxing, row-major subdivision, and sample coverage", () => {
  const cells = [...grid.cells];
  cells[0] = {...measured, ...color, children: [color, color, color, color]};
  const rgbGrid = prepareRgbGrid({contrastGrid: {...grid, cells}});
  assert.equal(rgbGrid.length, 4);
  assert.deepEqual(rgbGrid.map(cell => [cell.x, Math.round(cell.y * 100) / 100, cell.width, cell.height]),
    [[0, .1, .125, .1], [.125, .1, .125, .1], [0, .2, .125, .1], [.125, .2, .125, .1]]);
  assert.deepEqual(prepareRgbGrid({contrastGrid: grid}), []);
  assert.deepEqual(prepareRgbGrid({contrastGrid: {...grid, cells, bounds: [0, .1, 1, 1]}}), []);
  const layer = indexFrameAnalysis({samples: [{timeMs: 8050, rgbGrid}], shotStartsMs: [7900, 8350],
    windows: [{startMs: 0, endMs: 9000, status: "ok"}]});
  assert.equal(frameAnalysisAt(layer, [], 8000)?.rgbGrid, rgbGrid);
  assert.equal(frameAnalysisAt(layer, [], 8360), null);
});

test("narrow images retain cell outlines and omit numbers that would overflow", () => {
  const leaves = prepareRgbGrid({contrastGrid: {...grid, cells: [{...measured, ...color}, ...grid.cells.slice(1)]}});
  const strokes = [];
  const texts = [];
  const ctx = {
    save() {}, restore() {}, fillRect() {}, measureText: () => ({width: 6.5}),
    strokeRect: (...rect) => strokes.push(rect),
    fillText: text => texts.push(text),
  };
  paintRgbGrid(ctx, 240, 160, leaves);
  assert.deepEqual(strokes[0], [0, 16, 60, 32]);
  assert.deepEqual(texts, []);
  paintRgbGrid(ctx, 480, 320, leaves);
  assert.deepEqual(texts, ["50 / 100 / 150"]);
});

test("fine cells use their own outlines and video coordinates", () => {
  const cells = [...grid.cells];
  const refined = {...color, colorBoundary: {axis: "vertical", lumaDelta: 4, chromaDelta: 24},
    children: [color, color, color, color]};
  cells[0] = {...measured, ...color, children: [color, refined, color, color]};
  const leaves = prepareRgbGrid({contrastGrid: {...grid, cells}});
  assert.deepEqual(leaves.map(({depth}) => depth), [1, 2, 2, 2, 2, 1, 1]);
  assert.deepEqual(leaves.slice(1, 5).map(({x, y, width, height}) =>
    [x, Math.round(y * 100) / 100, width, height]),
  [[.125, .1, .0625, .05], [.1875, .1, .0625, .05], [.125, .15, .0625, .05], [.1875, .15, .0625, .05]]);
  const styles = [];
  const ctx = {
    save() {}, restore() {}, fillRect() {}, fillText() {}, measureText: () => ({width: 6.5}),
    strokeRect() { if (this.lineWidth === 1) styles.push(this.strokeStyle); },
  };
  paintRgbGrid(ctx, 240, 160, leaves);
  assert.notEqual(styles[0], styles[1]);
  assert.equal(styles.filter(style => style === styles[1]).length, 4);
});
