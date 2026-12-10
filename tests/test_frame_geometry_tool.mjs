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

test("texture pages keep row-major axial measurements and omit malformed grids", async () => {
  const cells = Array(16).fill({angleDeg: null, coherence: .02, strength: .06});
  cells[2] = {angleDeg: -90, coherence: .98, strength: .72, hidden: "internal"};
  const grid = {columns: 4, rows: 4, bounds: [.1, .05, .8, .9], cells};
  const samples = [{timeMs: 100}, {timeMs: 200, textureGrid: grid},
    {timeMs: 300, textureGrid: {...grid, cells: [{angleDeg: 180, coherence: 1, strength: 1}, ...cells.slice(1)]}}];
  const {tool} = connectedFixture({frameGeometry: {status: "ok", samples}});
  const result = await tool.execute({kind: "texture", start_ms: 100, end_ms: 400});
  assert.equal(result.status, "ok");
  assert.deepEqual(result.items.map(item => item.timeMs), [200]);
  assert.deepEqual(result.items[0].textureGrid.bounds, grid.bounds);
  assert.deepEqual(result.items[0].textureGrid.cells.slice(0, 3),
    [cells[0], cells[1], {angleDeg: -90, coherence: .98, strength: .72}]);
  assert.equal((await tool.execute({kind: "geometry"})).items[1].textureGrid, undefined);
});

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

test("geometry preserves detailed fence contours on both sides of the road", async () => {
  const polygon = [[.06, .36], [.15, .33], [.24, .36], [.31, .43], [.28, .51],
    [.20, .57], [.10, .60], [.03, .54], [.03, .46]];
  const fence = {kind: "fence", confidence: .73, basis: "lab-grid-masonry-contour", edgeIndices: []};
  const left = {...fence, side: "left", polygon};
  const right = {...fence, side: "right", polygon: polygon.map(([x, y]) => [1 - x, y])};
  const {tool} = connectedFixture({frameGeometry: {status: "ok",
    samples: [{timeMs: 500, surfaces: [left, right]}]}});
  const [item] = (await tool.execute({kind: "geometry"})).items;
  assert.deepEqual(item.surfaces, [left, {...right, polygon: polygon.map(([x, y]) => [
    Math.round((1 - x) * 1e6) / 1e6, y,
  ])}]);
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

test("geometry exposes the visible skyline and a transferred lane with its source timestamp", async () => {
  const points = [[.3, .48], [.5, .34]];
  const visible = {side: "left", points, basis: "measured-lane-paint", support: 9};
  const recovered = {side: "right", points, basis: "same-shot-lane-transfer", fromMs: 250};
  const row = {timeMs: 500, landscape: {basis: "lab-grid-skyline",
    skyline: [points, [[-1, .4], [.5, .4]]]}, roadBoundaries: [visible, recovered]};
  const {tool} = connectedFixture({frameGeometry: {status: "ok", samples: [row]}});
  const [item] = (await tool.execute()).items;
  assert.deepEqual(item.landscape, {basis: "lab-grid-skyline", skyline: [points]});
  assert.deepEqual(item.roadBoundaries, [visible, recovered]);
});

test("contrast is separately paginated and skips missing or malformed measurements", async () => {
  const cell = {lumaP10: 12, lumaP50: 24, lumaP90: 42, shadowClip: .11, highlightClip: 0, detail: .2};
  const grid = {rows: 4, columns: 4, bounds: [.1, .15, .8, .7], cells: Array(16).fill(cell)};
  const samples = [{timeMs: 100}, {timeMs: 200, contrastGrid: grid},
    {timeMs: 300, contrastGrid: {...grid, bounds: [-.1, 0, 1, 1]}}];
  const {tool} = connectedFixture({frameGeometry: {status: "ok", samples}});
  const result = await tool.execute({kind: "contrast", start_ms: 100, end_ms: 400, limit: 1});
  assert.equal(result.status, "ok");
  assert.equal(result.total, 1);
  assert.deepEqual(result.items, [{timeMs: 200, contrastGrid: grid}]);
  assert.equal(result.nextOffset, null);
  const legacy = await connectedFixture({frameGeometry: {status: "ok", samples: samples.slice(0, 1)}})
    .tool.execute({kind: "contrast"});
  assert.equal(legacy.status, "not-measured");
});

test("contrast shares bounded RGB subcells and prunes malformed color evidence", async () => {
  const cell = {lumaP10: 12, lumaP50: 24, lumaP90: 42, shadowClip: .11, highlightClip: 0, detail: .2};
  const color = {rgb: [42, 24, 10], rgbSpread: [11, 21, 12]};
  const children = Array(4).fill(color);
  const cells = [{...cell, ...color, children: children.map(child => ({...child, private: "trace"}))},
    {...cell, ...color, children: [...children.slice(1), {...color, rgb: [300, 0, 0]}]}, ...Array(14).fill(cell)];
  const contrastGrid = {columns: 4, rows: 4, bounds: [0, 0, 1, 1], cells};
  const {tool} = connectedFixture({frameGeometry: {status: "ok", samples: [{timeMs: 200, contrastGrid}]}});
  const {items} = await tool.execute({kind: "contrast"});
  assert.deepEqual(items[0].contrastGrid.cells.slice(0, 2), [{...cell, ...color, children}, {...cell, ...color}]);
});

test("contrast shares up to four qualified fine splits and strips deeper input", async () => {
  const cell = {lumaP10: 12, lumaP50: 24, lumaP90: 42, shadowClip: .11, highlightClip: 0, detail: .2};
  const color = {rgb: [42, 24, 10], rgbSpread: [11, 21, 12]};
  const colorBoundary = {axis: "horizontal", lumaDelta: 10, chromaDelta: 12};
  const children = Array(4).fill(color);
  const fine = {...color, colorBoundary, children: children.map(child => ({...child, children}))};
  const bright = {...fine, colorBoundary: {...colorBoundary, lumaDelta: 11}};
  const cells = [{...cell, ...color, children: [bright, fine, fine, fine]},
    {...cell, ...color, children: [fine, fine, fine, fine]}, ...Array(14).fill(cell)];
  const contrastGrid = {columns: 4, rows: 4, bounds: [0, 0, 1, 1], cells};
  const {tool} = connectedFixture({frameGeometry: {status: "ok", samples: [{timeMs: 200, contrastGrid}]}});
  const {items} = await tool.execute({kind: "contrast"});
  const fineResult = {...color, colorBoundary, children};
  const actual = items[0].contrastGrid.cells.slice(0, 2).map(parent => parent.children);
  assert.deepEqual(actual, [[color, fineResult, fineResult, fineResult], [fineResult, color, color, color]]);
});

test("motion filters overlapping source intervals, paginates, and leaves report coverage explicit", async () => {
  const event = (startMs, endMs, evidence = "candidate") => ({startMs, endMs,
    representativeMs: endMs - 1, evidence, sampleCount: evidence === "confirmed" ? 2 : 1,
    box: [.1, .2, .3, .4], changedPixels: 60, private: "private-region"});
  const motionEvidence = {status: "ok", basis: "stabilized-local-motion", omittedEvents: 1,
    coverage: {sampleCount: 22, pairCount: 21, measuredPairCount: 13, skippedPairs: 8, windows: [
      {startMs: 0, endMs: 1400, private: "private-window"},
      {startMs: 1700, endMs: 3000}, {startMs: 3100, endMs: 3900},
    ]}, events: [event(300, 1000), event(950, 1101, "confirmed"),
      {...event(1101, 1102), representativeMs: 1102}, event(1200, 1201), event(3000, 3100)],
  };
  const {tool, bridge, signal} = connectedFixture({durationMs: 4000, sceneEvidence: {motionEvidence}});
  assert.ok(tool.inputSchema.properties.kind.enum.includes("motion"));
  const first = await tool.execute({kind: "motion", start_ms: 1000, end_ms: 3000, limit: 1});
  assert.equal(first.status, "ok");
  assert.equal(first.basis, "stabilized-local-motion");
  assert.equal(first.omittedEvents, 1);
  assert.equal(first.total, 2);
  assert.equal(first.nextOffset, 1);
  assert.deepEqual(first.coverage, {...motionEvidence.coverage, windows: [
    {startMs: 0, endMs: 1400}, {startMs: 1700, endMs: 3000},
  ]});
  assert.deepEqual(first.items, [{startMs: 950, endMs: 1101, representativeMs: 1100,
    evidence: "confirmed", sampleCount: 2, changedPixels: 60, box: [.1, .2, .3, .4]}]);
  assert.doesNotMatch(JSON.stringify(first), /private-/);
  const second = await tool.execute({kind: "motion", start_ms: 1000, end_ms: 3000, offset: first.nextOffset});
  assert.deepEqual(second.items.map(item => item.startMs), [1200]);
  assert.equal(second.nextOffset, null);
  const result = await bridge.execute({name: "ui_frame_geometry", revision: bridge.inspect().revision,
    expiresAtMs: Date.now() + 3000,
    arguments: {kind: "motion", start_ms: 1000, end_ms: 3000, limit: 1}}, signal);
  assert.equal(result.status, "ok");
  assert.deepEqual(result.result, first);
});

test("motion status distinguishes report absence, unmeasured, measured empty and worker failure", async () => {
  for (const status of ["ok", "unavailable", "failed"]) {
    const coverage = {sampleCount: 2, pairCount: 1, measuredPairCount: Number(status === "ok"),
      skippedPairs: Number(status !== "ok"), windows: []};
    const {tool} = connectedFixture({sceneEvidence: {motionEvidence: {status, coverage, events: []}}});
    const page = await tool.execute({kind: "motion"});
    assert.equal(page.status, status);
    assert.deepEqual(page.coverage, coverage);
    assert.deepEqual(page.items, []);
    assert.equal(page.nextOffset, null);
  }
  assert.equal((await connectedFixture(null).tool.execute({kind: "motion"})).status, "no-report");
  assert.equal((await connectedFixture({}).tool.execute({kind: "motion"})).status, "not-measured");
});
