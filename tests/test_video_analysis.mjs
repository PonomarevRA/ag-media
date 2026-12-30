import test from "node:test";
import assert from "node:assert/strict";
import {mergeAnalysisPartial, readAnalysisStream, analysisStageStatus, pipelineDuration, measuredStageStatus, sceneEngines} from "../web/video-analysis.js";

test("reported scene engines distinguish OCR repairs, skipped detectors and missing evidence", () => {
  assert.equal(sceneEngines(), "");
  const stages = {"apple-vision": "partial", "pp-ocrv5": "ok", tesseract: "unavailable", nanodet: "ok"};
  const label = sceneEngines({stages, objectModelRuns: 350});
  assert.match(label, /Apple Vision \(.+\) \+ PP-OCRv5 \+ NanoDet/);
  assert.equal(sceneEngines({stages: {tesseract: "ok", nanodet: "ok"}, objectModelRuns: 0}), "Tesseract");
  assert.equal(sceneEngines({stages: {"unknown-provider": "ok"}}), "");
  assert.equal(sceneEngines({stages: {picodet: "ok"}, objectModelRuns: 3}), "PicoDet-M 416");
  assert.equal(sceneEngines({stages: {picodet: "ok"}, objectModelRuns: 0}), "");
  const reviewed = {stages: {nanodet: "ok"}, objectModelRuns: 5};
  const verification = {provider: "picodet", runs: 2};
  assert.equal(sceneEngines({...reviewed, objectVerification: verification}), "NanoDet + PicoDet-M 416");
  assert.equal(sceneEngines({...reviewed, objectVerification: {...verification, runs: 0}}), "NanoDet");
});
import {studioWebTools} from "../web/web-mcp.js";
import {visibleSceneFrames} from "../web/video-scene.js";

test("active speaker progress reports real windows and elapsed time, not a serial ETA", () => {
  const row = {id: "light-asd", name: "YuNet + Light-ASD", started: 126240, progress: "Блок 6 из 9"};
  assert.equal(measuredStageStatus(row, 146000), "YuNet + Light-ASD · Блок 6 из 9 · прошло 19 с");
  assert.equal(measuredStageStatus({...row, progress: ""}, 127240), "YuNet + Light-ASD · прошло 1 с");
  assert.equal(measuredStageStatus({...row, id: "scene"}, 146000), "");
  assert.equal(measuredStageStatus({...row, started: undefined}, 146000), "");
});

test("composite vehicle boxes disappear from monitor and selected frame but stay in raw evidence", () => {
  const composite = {label: "truck", box: [.182, .2748, .8181, .632], score: .615};
  const other = {label: "truck", box: [.1, .2, .3, .4], score: .6};
  const frames = [{timeMs: 24267, objects: [composite, other]}, {timeMs: 24533, objects: [composite]}];
  const visible = visibleSceneFrames({frames, ambiguousVehicleBoxes: [
    {timeMs: 24267, label: "truck", box: [.182, .2748, .818, .632], sourceIndex: 0},
  ]});
  assert.deepEqual(visible[0].objects, [other]);
  assert.equal(visible[1], frames[1]);
  assert.deepEqual(frames[0].objects, [composite, other]);
});

test("WebMCP accepts both boolean people count settings and rejects string flags", async () => {
  let selected = true;
  const ui = {peopleCount(value) {
    if (value !== undefined) selected = value;
    return {people_count: selected};
  }};
  const settings = studioWebTools({ui}, new AbortController().signal)
    .find(tool => tool.name === "ui_people_count");
  assert.equal((await settings.execute()).people_count, true);
  assert.equal((await settings.execute({people_count: false})).people_count, false);
  assert.ok((await settings.execute({people_count: "true"})).error);
  assert.equal((await settings.execute()).people_count, false);
  assert.equal((await settings.execute({people_count: true})).people_count, true);
});

function stream(...parts) {
  return new Response(new ReadableStream({
    start(controller) {
      for (const part of parts) controller.enqueue(part);
      controller.close();
    },
  }));
}

test("NDJSON progress survives splitting inside a UTF-8 label", async () => {
  const payload = new TextEncoder().encode('{"stage":"whisper","detail":"Речь"}\n{"result":{"segments":[]}}\n');
  const split = payload.indexOf(208) + 1;
  const events = [];
  const result = await readAnalysisStream(stream(payload.subarray(0, split), payload.subarray(split)),
                                          event => events.push(event));
  assert.deepEqual(events, [{stage: "whisper", detail: "Речь"}]);
  assert.deepEqual(result, {segments: []});
});

test("NDJSON propagates server errors and rejects truncated results", async () => {
  const bytes = message => new TextEncoder().encode(message);
  await assert.rejects(readAnalysisStream(stream(bytes('{"error":"Не удалось"}\n')), () => {}), /Не удалось/);
  await assert.rejects(readAnalysisStream(stream(bytes('{"result":')), () => {}), /прервался/);
});

test("external analysis cancellation is a terminal abort with retained stage details", async () => {
  const pipeline = {status: "cancelled", elapsedMs: 450, stages: [{stage: "geometry", state: "cancelled"}]};
  const payload = new TextEncoder().encode(JSON.stringify({cancelled: true, pipeline}) + "\n");
  const events = [];
  await assert.rejects(readAnalysisStream(stream(payload), event => events.push(event)), {name: "AbortError"});
  assert.deepEqual(events, [{pipeline}]);
});

test("an optional step error reaches the inspector without stopping the stream", async () => {
  const step = {stage: "scene", state: "failed", error: {message: "OCR timed out", type: "TimeoutError"}};
  const payload = new TextEncoder().encode([step, {result: {segments: []}}].map(JSON.stringify).join("\n") + "\n");
  const events = [];
  assert.deepEqual(await readAnalysisStream(stream(payload), event => events.push(event)), {segments: []});
  assert.deepEqual(events, [step]);
});

test("terminal errors preserve pipeline details and wall duration uses a separate clock", async () => {
  const pipeline = {status: "failed", elapsedMs: 63540, stages: [{stage: "whisper", state: "failed"}]};
  const payload = new TextEncoder().encode(JSON.stringify({error: "Stopped", pipeline}) + "\n");
  const events = [];
  await assert.rejects(readAnalysisStream(stream(payload), event => events.push(event)), /Stopped/);
  assert.deepEqual(events, [{pipeline}]);
  assert.equal(pipelineDuration(pipeline.elapsedMs), "1:03");
  assert.equal(pipelineDuration(1200), "1.2 с");
});

test("base, audio and scene reports arrive separately without replacing unrelated layers", async () => {
  const cue = {startMs: 200, endMs: 600, text: "Кадр"};
  const frames = [
    {partial: {phase: "base", report: {segments: [cue], durationMs: 1000}}},
    {partial: {phase: "detail", layer: "audio", report: {audioLayers: [{kind: "music"}], segments: []}}},
    {partial: {phase: "detail", layer: "scene", report: {objectTimeline: [{label: "стол"}]}}},
    {result: {segments: [cue]}},
  ];
  const bytes = new TextEncoder().encode(frames.map(row => JSON.stringify(row)).join("\n") + "\n");
  let current = null;
  const updates = [];
  await readAnalysisStream(stream(bytes), event => {
    current = mergeAnalysisPartial(current, event.partial);
    updates.push(current);
  });
  assert.equal(updates[0].analysisComplete, false);
  assert.deepEqual(updates[0].segments, [cue]);
  assert.equal(updates[1].segments, updates[0].segments);
  assert.equal(updates[2].audioLayers, updates[1].audioLayers);
  assert.deepEqual(updates[2].objectTimeline, [{label: "стол"}]);
});

test("detail errors retain the prior base and malformed or duplicate patches are ignored", async () => {
  const report = {segments: [], durationMs: 1000};
  assert.equal(mergeAnalysisPartial(null, {phase: "detail", layer: "scene", report}), null);
  let current = null;
  const bytes = new TextEncoder().encode(JSON.stringify({partial: {phase: "base", report}})
    + '\n{"error":"Слой недоступен"}\n');
  await assert.rejects(readAnalysisStream(stream(bytes), event => {
    current = mergeAnalysisPartial(current, event.partial);
  }), /Слой недоступен/);
  assert.deepEqual(current, {...report, analysisComplete: false});
  assert.equal(mergeAnalysisPartial(current, {phase: "base", report}), current);
  assert.equal(mergeAnalysisPartial(current, {phase: "detail", layer: "visual", report: {segments: null}}), current);
});

test("change geometry is visible before recognition and final scene replaces the preview", () => {
  const segments = [{text: "Text"}];
  const sceneEvidence = {status: "partial", frameChanges: {rows: [{startMs: 400}]}};
  const base = mergeAnalysisPartial(null, {phase: "base", report: {segments}});
  const preview = mergeAnalysisPartial(base, {phase: "detail", layer: "scene-preview",
    report: {sceneEvidence, segments: []}});
  assert.equal(preview.sceneEvidence, sceneEvidence);
  assert.equal(preview.segments, segments);
  assert.equal(preview.analysisComplete, false);
  const recognized = {status: "ok", frames: [{timeMs: 400, text: ["Menu"]}]};
  const finalScene = mergeAnalysisPartial(preview, {phase: "detail", layer: "scene",
    report: {sceneEvidence: recognized}});
  assert.equal(finalScene.sceneEvidence, recognized);
  assert.equal(finalScene.segments, segments);
});

test("WebMCP distinguishes preliminary transcript pages without changing completed pages", async () => {
  const report = {segments: [], language: "ru", analysisComplete: false};
  const tools = studioWebTools({ui: {transcript: () => report}}, new AbortController().signal);
  const transcript = tools.find(tool => tool.name === "ui_transcript");
  const preliminary = await transcript.execute();
  assert.equal(preliminary.analysisComplete, false);
  delete report.analysisComplete;
  assert.deepEqual(await transcript.execute(), {items: [], language: "ru", nextOffset: null, total: 0});
});


test("Turbo progress shows measured windows and a separate retry pass", async () => {
  const {recoveryProgress} = await import("../web/video-analysis.js");
  assert.equal(recoveryProgress({windowsDone: 5, windowsTotal: 11}), "фрагменты 5 из 11");
  assert.equal(recoveryProgress({windowsDone: 0, windowsTotal: 2, recoveryPass: "alternate"}),
    "другой язык · фрагменты 0 из 2");
  assert.equal(recoveryProgress({windowsDone: 2, windowsTotal: 1}), "");
});

test("checkpoint hits, shared inference and real recomputation have distinct truthful labels", () => {
  assert.equal(analysisStageStatus({state: "done", reused: true, cacheHit: true}), "Из кэша");
  assert.equal(analysisStageStatus({state: "partial", reused: true, cacheHit: true}), "Из кэша · частично");
  assert.equal(analysisStageStatus({state: "skipped", reused: true, cacheHit: true}), "Из кэша · пропущен");
  assert.equal(analysisStageStatus({state: "done", reused: true}, "recompute"), "Готово в общем процессе");
  assert.equal(analysisStageStatus({state: "running"}, "recompute"), "Пересчитывается");
  assert.equal(analysisStageStatus({state: "done", elapsedMs: 1250}, "recompute"), "Пересчитано · 1.3 с");
  assert.equal(analysisStageStatus({state: "failed"}, "recompute"), "Ошибка");
  assert.equal(analysisStageStatus({state: "failed", cacheHit: true}), "Ошибка");
  assert.equal(analysisStageStatus({state: "skipped", reason: "Нет весов Light-ASD"}), "Пропущен · Нет весов Light-ASD");
  const reason = "Одна голосовая группа, коротких реплик для проверки нет";
  assert.equal(analysisStageStatus({state: "skipped", reason}), `Пропущен · ${reason}`);
  assert.equal(analysisStageStatus({state: "skipped", cacheHit: true, reason}), `Из кэша · пропущен · ${reason}`);
});


test("independent geometry and rhythm progress patches retain loaded speech and scene evidence", () => {
  const segments = [{startMs: 0, endMs: 40, text: "Текст"}];
  const sceneEvidence = {status: "ok", frames: []};
  const frameGeometry = {status: "ok", samples: [{timeMs: 0, edges: []}]};
  const visualRhythm = {status: "ok", samples: [{timeMs: 0, rhythms: []}]};
  const base = mergeAnalysisPartial(null, {phase: "base", report: {segments, sceneEvidence}});
  const geometry = mergeAnalysisPartial(base, {phase: "detail", layer: "geometry",
    report: {frameGeometry, visualRhythm: null, segments: []}});
  const rhythm = mergeAnalysisPartial(geometry, {phase: "detail", layer: "rhythm",
    report: {visualRhythm, frameGeometry: null, sceneEvidence: null}});
  assert.equal(rhythm.segments, segments);
  assert.equal(rhythm.sceneEvidence, sceneEvidence);
  assert.equal(rhythm.frameGeometry, frameGeometry);
  assert.equal(rhythm.visualRhythm, visualRhythm);
});
