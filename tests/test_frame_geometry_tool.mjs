import assert from "node:assert/strict";
import test from "node:test";
import {createUiBridge} from "../web/mcp-bridge.js";
import {studioWebTools} from "../web/web-mcp.js";

const edges = Array.from({length: 64}, () => ({
  x1: .123456789, y1: .234567891, x2: .876543219, y2: .987654321,
}));
const corners = Array.from({length: 24}, () => ({
  x: .123456789, y: .234567891, confidence: .543219876, edgeIndices: [0, 63, 65],
}));
const vanishing = {x: -.8, y: .5, support: 64, confidence: .9, edgeIndices: [...edges.keys()]};
const cameraMotion = {startMs: 1550, endMs: 2000, status: "ok", rollDeg: -2.5, shiftX: .1, shiftY: .05,
  confidence: .8, scale: 1.1, support: 75, basis: "background-features+perspective",
  perspective: {rollDeg: -2.4, support: 2, agrees: true}};
const windows = [{startMs: 0, endMs: 8000, status: "ok"}, {startMs: 48_000, endMs: 56_000, status: "unavailable"}];
const report = {id: "private-report-id", durationMs: 60_000, segments: [{text: "private cue"}],
  mediaFile: {path: "private-source-path"}, analysisComplete: false,
  frameGeometry: {status: "partial", windows, shotStartsMs: [1200, 2000, 5100],
    samples: [100, 200, 1000, 2000, 3000, 4000, 4800, 5000].map(timeMs => ({timeMs, sourceFile: "private-frame-source",
      edges, corners, vanishingPoints: [vanishing, vanishing],
      ...(timeMs === 1000 && {interfaceBlocks: [
        {kind: "filled-control", box: [.1, .2, .3, .4], confidence: .75, basis: "visible-contour"},
        {kind: "grid-cell", box: [.4, .2, .1, .1], basis: "outline-and-panel-rhythm",
          rhythm: {axis: "horizontal", stepPx: 34.1387749, support: 3, trace: "private-trace"}},
        {kind: "grid-cell", box: [.5, .2, .1, .1], basis: "similar-shapes-in-regular-row",
          rhythm: {axis: "unknown", stepPx: 12, support: 3}},
      ]}),
      ...(timeMs === 2000 && {cameraMotion}),
      ...(timeMs === 3000 && {cameraMotion: {startMs: 2550, endMs: 3000, status: "insufficient"}})}))},
  visualRhythm: {status: "ok", windows: windows.slice(0, 1),
    samples: [{timeMs: 2600, rhythms: [{confidence: .7, stepPx: 21, angleDeg: 5, points: [{x: .3, y: .4}]}]}]},
};

/** Use the actual browser tool definition and the same context-fenced bridge adapter. */
function connectedFixture(current = report) {
  const lifecycle = new AbortController();
  const ui = {transcript: () => current, inspect: () => ({recording: "private-window-data"})};
  const definitions = studioWebTools({ui, request: async () => ({})}, lifecycle.signal);
  const bridge = createUiBridge(definitions, ui, () => "/tools");
  const tool = definitions.find(({name}) => name === "ui_frame_geometry");
  return {tool, bridge, signal: lifecycle.signal};
}

test("frame geometry pagination is half-open, compact and scoped to public evidence", async () => {
  const {tool} = connectedFixture();
  const first = await tool.execute({start_ms: 100, end_ms: 5000});
  assert.equal(first.status, "partial");
  assert.equal(first.sourceDurationMs, 60_000);
  assert.equal(first.analysisComplete, false);
  assert.deepEqual(first.windows, windows.slice(0, 1));
  assert.equal(first.total, 7);
  assert.equal(first.nextOffset, 5);
  assert.deepEqual(first.items.map(row => row.timeMs), [100, 200, 1000, 2000, 3000]);
  assert.equal(first.items[0].edges[0].x1, .123457);
  assert.deepEqual(first.items[0].corners[0].edgeIndices, [0, 63]);
  assert.equal(first.items[0].vanishingPoints[0].x, -.8);
  assert.equal(first.items[0].vanishingPoints[0].edgeIndices.length, 64);
  assert.ok(Buffer.byteLength(JSON.stringify(first)) < 48_000);
  assert.doesNotMatch(JSON.stringify(first), /private-/);
  const second = await tool.execute({start_ms: 100, end_ms: 5000, offset: first.nextOffset});
  assert.equal(second.nextOffset, null);
  assert.deepEqual(second.items.map(row => row.timeMs), [4000, 4800]);
  for (const args of [{limit: 6}, {start_ms: 9, end_ms: 9}, {end_ms: 0}, {unknown: 0}, {kind: "all"}]) {
    assert.ok((await tool.execute(args)).error);
  }
});

test("tool separates rhythm, interface blocks, camera interval coverage and cut starts", async () => {
  const {tool} = connectedFixture();
  const rhythm = await tool.execute({kind: "rhythm"});
  assert.equal(rhythm.items[0].rhythms[0].stepPx, 21);
  assert.deepEqual(rhythm.items.map(row => row.timeMs), [2600]);
  const blocks = await tool.execute({kind: "interface"});
  assert.deepEqual(blocks.items, [
    {timeMs: 1000, interfaceBlocks: [
      {kind: "filled-control", box: [.1, .2, .3, .4], confidence: .75, basis: "visible-contour"},
      {kind: "grid-cell", box: [.4, .2, .1, .1], confidence: null, basis: "outline-and-panel-rhythm",
        rhythm: {axis: "horizontal", stepPx: 34.138775, support: 3}},
      {kind: "grid-cell", box: [.5, .2, .1, .1], confidence: null, basis: "similar-shapes-in-regular-row"},
    ]},
  ]);
  const motion = await tool.execute({kind: "camera", start_ms: 1700, end_ms: 2600});
  assert.equal(motion.items.length, 2);
  assert.deepEqual(motion.items[0], cameraMotion);
  assert.deepEqual(motion.items[1], {startMs: 2550, endMs: 3000, status: "insufficient"});
  const cuts = await tool.execute({kind: "cuts", start_ms: 2000, end_ms: 5100});
  assert.deepEqual(cuts.items, [{timeMs: 2000}]);
  const empty = await connectedFixture(null).tool.execute();
  assert.equal(empty.status, "no-report");
  const missing = await connectedFixture({segments: []}).tool.execute();
  assert.equal(missing.status, "not-measured");
  const legacy = await connectedFixture({frameGeometry: {status: "ok", samples: [{timeMs: 0}]}})
    .tool.execute({kind: "interface"});
  assert.equal(legacy.status, "not-measured");
});

test("geometry exposes qualified guide links and the measured road axis", async () => {
  const surface = {kind: "road", polygon: [[.4, .5], [.6, .5], [.8, .9], [.2, .9]],
    axis: [[.5, .9], [.5, .5]], angleDeg: -90, basis: "paired-ruts-trend", confidence: .8, edgeIndices: []};
  surface.textureDirections = [{points: [[.5, .85], [.5, .6]], angleDeg: -84, support: 4, basis: "gabor-texture"}];
  surface.confirmation = {basis: "same-shot-plane", fromMs: 0, support: 10, reprojectionPx: .24, angleDeg: -87};
  const link = {points: [[.4, .5], [.45, .5]], edgeIndices: [0, 1], basis: "measured-across-gap",
    support: .9, angleDeg: 0};
  const {tool} = connectedFixture({frameGeometry: {status: "ok", samples: [{timeMs: 500, edges,
    surfaces: [{...surface, textureDirections: [...surface.textureDirections, {...surface.textureDirections[0], support: 1}]},
      {...surface, polygon: [[99, 99], [0, 0], [0, 1]]}],
    guideLinks: [link, {...link, edgeIndices: [65, 1]}]}]}});
  const [item] = (await tool.execute({kind: "geometry"})).items;
  assert.deepEqual(item.surfaces, [surface]);
  assert.deepEqual(item.guideLinks, [link]);
});

test("geometry preserves family references and the time of same-shot confirmation", async () => {
  const confirmation = {basis: "same-shot-edges", fromMs: 100, support: 3};
  const family = {kind: "parallel", angleDeg: -0.4, confidence: .8, support: 4,
    edgeIndices: [0, 1, 2, 3], confirmation};
  const wall = {kind: "wall", polygon: [[.1, .2], [.4, .2], [.4, .4], [.1, .4]],
    familyIndices: [1], edgeAnglesDeg: [-0.4], edgeIndices: [0]};
  const {tool} = connectedFixture({frameGeometry: {status: "ok", samples: [
    {timeMs: 550, edges, perspectiveFamilies: [{kind: "unknown"}, family], surfaces: [wall]},
  ]}});
  const [item] = (await tool.execute()).items;
  assert.deepEqual(item.perspectiveFamilies, [family]);
  assert.deepEqual(item.surfaces[0].familyIndices, [0]);
  assert.deepEqual(item.surfaces[0].edgeAnglesDeg, [-0.4]);
});

test("connected bridge exposes the same tool and returns just the current revision and requested geometry", async () => {
  const {tool, bridge, signal} = connectedFixture();
  assert.equal(tool.annotations.readOnlyHint, true);
  assert.ok(bridge.catalogue.some(({name}) => name === tool.name));
  const command = {name: tool.name, arguments: {kind: "interface"},
    revision: bridge.inspect().revision, expiresAtMs: Date.now() + 3000};
  const result = await bridge.execute(command, signal);
  assert.deepEqual(Object.keys(result).sort(), ["result", "revision", "status"]);
  assert.equal(result.status, "ok");
  assert.deepEqual(result.result, await tool.execute(command.arguments));
  const stale = await bridge.execute({...command, revision: "stale"}, signal);
  assert.equal(stale.error, "ui_context_changed");
  assert.equal(Object.hasOwn(stale, "ui"), false);
});
