import assert from "node:assert/strict";
import test from "node:test";
import {buildSearchIndex, changeDraftCues, reviewDuration, reviewEdits, reviewTimecode, searchAnalysis} from "../web/analysis-review-model.js";
import {UI_TOOL_NAMES} from "../web/tool-names.js";
import {studioWebTools} from "../web/web-mcp.js";

const segments = [
  {startMs: 0, endMs: 2000, text: "Вон жёлтый дом.", words: [{startMs: 100}], personMentions: [{start: 0}]},
  {startMs: 2100, endMs: 4000, text: "Это Кафе?"}
];

test("the search returns exact source time, evidence kind and visual hits", () => {
  const box = [.3, .3, .25, .2];
  const report = {segments, sceneEvidence: {frames: [{timeMs: 1700, text: [{text: "Кафе", box}], objects: [{label: "dog", box}]}]},
    objectTimeline: [{startMs: 1000, endMs: 3000, label: "жёлтый dog", trackId: 12}]};
  const index = buildSearchIndex(report);
  assert.deepEqual(searchAnalysis(index, "кафе").items.map(({kind, timeMs}) => [kind, timeMs]), [["text", 1700], ["speech", 2100]]);
  assert.deepEqual(searchAnalysis(index, "DOG желтый").items.map(({trackId}) => trackId), [12]);
  assert.deepEqual(searchAnalysis(index, "желтый дом").items.map(({timeMs}) => timeMs), [0]);
  assert.equal(searchAnalysis(index, "dog").total, 1);
  assert.deepEqual(searchAnalysis(index, "").items, []);
  assert.equal(searchAnalysis(buildSearchIndex({...report, objectTimeline: undefined}), "dog").items[0].box, box);
  assert.equal(reviewDuration({...report, durationMs: 3200, videoEvidence: {editorTimeline: {durationMs: 5000}}}), 5000);
});

test("compact labels preserve exact fractions without redundant zeros", () => {
  const times = [0, 1, 200, 1000, 1800, 72345, 7200000];
  assert.deepEqual(times.map(ms => reviewTimecode(ms, true)),
    ["0:00", "0:00.001", "0:00.2", "0:01", "0:01.8", "1:12.345", "120:00"]);
  assert.equal(reviewTimecode(1800), "00:01.800");
});

test("a batch requires exact before text for each distinct cue and undo restores original metadata", () => {
  const proposed = [{startMs: 2100, before: "Это Кафе?", text: " Это\n кафе?"}, {startMs: 0, before: "Вон жёлтый дом.", text: "Это дом."}];
  const edits = reviewEdits(segments, proposed);
  assert.deepEqual(edits.map(({startMs, text}) => [startMs, text]), [[0, "Это дом."], [2100, "Это кафе?"]]);
  assert.equal(reviewEdits(segments, [...proposed, proposed[0]]), null);
  assert.equal(reviewEdits(segments, [{...proposed[0], before: "старый текст"}]), null);
  assert.equal(reviewEdits(segments, [{...proposed[0], text: "   "}]), null);
  const patched = changeDraftCues(segments, edits);
  assert.equal(patched[0].words, undefined);
  assert.equal(patched[0].personMentions, undefined);
  assert.equal(segments[0].words.length, 1);
  const undo = reviewEdits(patched, edits.map(({startMs, before, text}) => ({startMs, before: text, text: before})));
  const originals = new Map(segments.map(cue => [cue.startMs, cue]));
  assert.deepEqual(changeDraftCues(patched, undo, originals), segments);
});

test("WebMCP and the stdio page catalogue expose staging with validated input", async () => {
  const calls = [];
  const ui = {review: (action, args) => { calls.push({action, args}); return {ok: true}; }};
  const tools = new Map(studioWebTools({ui, browserML: {dispose() {}}}, new AbortController().signal).map(tool => [tool.name, tool]));
  for (const name of ["ui_review_state", "ui_review_note", "ui_review_propose"]) {
    assert(UI_TOOL_NAMES.has(name));
    assert(tools.has(name));
  }
  assert.equal(tools.has("ui_review_apply"), false);
  const propose = tools.get("ui_review_propose");
  const draft = {revision: 3, edits: [{startMs: 0, before: segments[0].text, text: "Замена."}]};
  assert.deepEqual(await propose.execute(draft), {ok: true});
  assert((await propose.execute({revision: 3, edits: [{...draft.edits[0], action: "apply"}]})).error);
  assert.deepEqual(calls, [{action: "propose", args: draft}]);
});
