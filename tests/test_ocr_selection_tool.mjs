import assert from "node:assert/strict";
import test from "node:test";
import {createUiBridge} from "../web/mcp-bridge.js";
import {studioWebTools} from "../web/web-mcp.js";

const quality = {score: .85, sharpness: .9, contrast: .7, strokeSupport: .6, brightFlat: .1, glyphHeightPx: 12};
const screen = {timeMs: 8050, label: "laptop", shot: 2, selected: true, quality, path: "/private crop",
  corners: [[.3, .2], [.8, .2], [.8, .7], [.3, .7]]};
const track = {timeMs: 8070, label: "Sample title", quality, firstObservedMs: 8000,
  candidateCount: 5, selectedTimeMs: [8000, 8070], verified: true, readingMs: 8000};

test("MCP pages expose OCR quality and candidate timestamps with bounded related data", async () => {
  const report = {analysisComplete: false, segments: [{text: "unrelated private transcript"}],
    sceneEvidence: {screenPerspectiveOcr: {windows: [{selectionMode: "legacy", samples: [screen],
      considered: [screen, {...screen, timeMs: 8090, quality: {...quality, score: 2}}, {...screen, timeMs: 8100}]}]}},
    trackRefinement: {ocrFrameSelection: {selectionMode: "quality", samples: [track]}}};
  const lifecycle = new AbortController();
  const ui = {transcript: () => report, inspect: () => ({recording: "unrelated recording"})};
  const definitions = studioWebTools({ui, request: async () => ({})}, lifecycle.signal);
  const bridge = createUiBridge(definitions, ui, () => "/tools");
  const tool = definitions.find(({name}) => name === "ui_ocr_frame_selection");
  const args = {start_ms: 8050, end_ms: 8100, limit: 1};
  const result = await tool.execute(args);
  assert.deepEqual(result.items.map(({kind, timeMs, selected}) => [kind, timeMs, selected]), [["screen", 8050, true]]);
  assert.equal(result.nextOffset, 1);
  assert.equal(result.total, 2);
  assert.equal(result.items[0].quality.glyphHeightPx, 12);
  assert.equal(result.scoreKind, "crop-quality-heuristic");
  const page = await tool.execute({...args, offset: 1});
  assert.deepEqual(page.items[0].selectedTimeMs, [8000, 8070]);
  assert.equal(page.items[0].readingMs, 8000);
  assert.equal(page.items[0].selectionMode, "quality");
  assert.equal((await tool.execute({...args, kind: "track"})).total, 1);
  assert.ok((await tool.execute({start_ms: 2, end_ms: 1})).error);
  assert.ok((await tool.execute({limit: 11})).error);
  const outcome = await bridge.execute({name: tool.name, arguments: args, revision: bridge.inspect().revision,
    expiresAtMs: Date.now() + 5000}, lifecycle.signal);
  assert.equal(outcome.status, "ok");
  assert.deepEqual(outcome.result, result);
  assert.doesNotMatch(JSON.stringify(outcome), /unrelated|private crop/);
});
