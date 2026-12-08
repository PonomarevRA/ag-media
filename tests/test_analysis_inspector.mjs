import test from "node:test";
import assert from "node:assert/strict";
import {inspectedCueStart} from "../web/analysis-inspector.js";
import {frameMarkAt} from "../web/video-overlay.js";

test("inspected speech resolves adjacent intervals at their real boundary", () => {
  const rows = [{startMs: 0, endMs: 1000}, {startMs: 1000, endMs: 2000}];
  assert.equal(inspectedCueStart(rows, {kind: "speech", timeMs: 1000}), 1000);
  assert.equal(inspectedCueStart(rows, {kind: "speech", timeMs: 1200}), 1000);
  assert.equal(inspectedCueStart(rows, {kind: "speech", timeMs: 1200, startMs: 0}), 0);
  assert.equal(inspectedCueStart(rows, {kind: "speech", timeMs: 2000}), null);
  assert.equal(inspectedCueStart(rows, {kind: "object", timeMs: 1200}), null);
});

test("overlapping overlay rectangles pin the specific smallest exact mark", () => {
  const face = [11, .2, .2, .15, .15, .9, 3];
  const body = {box: [.1, .1, .7, .8]};
  const otherBody = {box: [.8, .1, .2, .8]};
  const object = {label: "cup", trackId: "cup:2", box: [.26, .24, .08, .08]};
  const panel = {panelType: "ui", box: [.1, .1, .65, .6]};
  const frame = {timeMs: 812, faces: [face], marks: new Map([[11, body], [12, otherBody]]), panels: [panel], objects: [object]};
  assert.equal(frameMarkAt(frame, .05, .05), undefined);
  const picked = frameMarkAt(frame, .28, .26);
  assert.equal(picked.kind, "object");
  assert.equal(picked.trackId, "cup:2");
  assert.deepEqual(picked.frame.objects, [object]);
  assert.equal(picked.frame.timeMs, 812);
  const person = frameMarkAt(frame, .84, .3);
  assert.equal(person.kind, "body");
  assert.deepEqual([...person.frame.marks], [[12, otherBody]]);
  assert.equal(frameMarkAt(frame, .23, .23).faceId, 3);
  assert.equal(frame.marks.size, 2);
});
