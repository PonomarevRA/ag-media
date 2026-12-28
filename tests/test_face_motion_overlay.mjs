import assert from "node:assert/strict";
import test from "node:test";
import {faceMotionLabel, paintFaceMotion} from "../web/face-motion-overlay.js";
import {faceMotionAt, mountVideoOverlay, paintTechnicalFrame} from "../web/video-overlay.js";

const oval = [[.25, .2], [.75, .2], [.5, .8]];
const lips = [[.4, .5], [.6, .5], [.5, .65]];
const inner = [[.45, .53], [.55, .53], [.5, .6]];
const masks = {face: {outer: oval}, lips: {outer: lips, holes: [inner]}, mouth: {outer: inner}};
const gaze = {estimated: true, confidence: .8, origin: [.5, .4], screenVector: [.2, -.2]};
const face = {trackId: "f1", box: [.25, .2, .5, .6], masks, gaze, metrics: {mouthOpen: 0}};
const frame = {timeMs: 900, endMs: 940, faces: [face]};
const report = {status: "ok", startMs: 920, endMs: 1000,
  frames: [frame, {timeMs: 960, endMs: 1000, faces: []}]};

/** Record real canvas arguments and deliberately omit fill operations. */
function drawing() {
  const events = [];
  const context = {events};
  for (const name of ["save", "restore", "beginPath", "closePath", "setLineDash", "rect", "clip", "stroke",
    "moveTo", "lineTo", "arc", "translate", "rotate", "setTransform", "clearRect", "strokeRect"]) {
    context[name] = (...args) => events.push([name, ...args]);
  }
  return context;
}

test("the playhead can be inside the first native frame, without extending across gaps or after the last frame", () => {
  assert.equal(faceMotionAt(report, 899), undefined);
  assert.equal(faceMotionAt(report, 920), frame);
  assert.equal(faceMotionAt(report, 939.9), frame);
  assert.equal(faceMotionAt(report, 940), undefined);
  assert.deepEqual(faceMotionAt(report, 960).faces, []);
  assert.equal(faceMotionAt(report, 1000), undefined);
});

test("unfilled contours preserve the lip hole once and replace only a matching coarse face rectangle", () => {
  for (const mouth of [undefined, masks.mouth]) {
    const ctx = drawing();
    const hit = [99, .26, .22, .45, .59, 0];
    const measured = {...frame, faces: [{...face, masks: {...masks, mouth}}]};
    paintTechnicalFrame(ctx, {timeline: {stepMs: 1000, frames: [[hit]]}}, [], [], [], 920, 400, 200,
      null, [], undefined, undefined, [], null, [], measured);
    assert.ok(!ctx.events.some(([name]) => name === "strokeRect"));
    assert.equal(ctx.events.filter(([name]) => name === "closePath").length, 3);
    assert.ok(ctx.events.some(([name, x, y]) => name === "moveTo" && x === 180 && y === 106));
    assert.ok(ctx.events.some(([name]) => name === "arc"));
    assert.ok(ctx.events.some(([name, angle]) => name === "rotate" && angle === -Math.PI / 4));
  }
});

test("a leftward arrow clears the outside eye corner but leaves measured image positions unchanged", () => {
  const leftEye = {outer: [[.3, .4], [.35, .38], [.4, .4]]};
  const rightEye = {outer: [[.6, .4], [.65, .38], [.7, .4]]};
  const measured = {...face, masks: {...masks, leftEye, rightEye}, gaze: {...gaze, screenVector: [-.2, 0]}};
  const ctx = drawing();
  paintFaceMotion(ctx, {...frame, faces: [measured]}, 200, 100);
  assert.ok(ctx.events.some(([name, x, y]) => name === "moveTo" && x === 60 && y === 40));
  assert.ok(ctx.events.some(([name, x, y]) => name === "translate" && x === 57 && y === 40));
  assert.ok(ctx.events.some(([name, angle]) => name === "rotate" && angle === Math.PI));
});

test("only estimated, supported gaze is drawn and missing apertures stay distinct from measured zero", () => {
  for (const value of [null, {...gaze, confidence: .54}, {...gaze, estimated: false},
    {...gaze, screenVector: [NaN, 0]}, {...gaze, origin: [1.5, 0]}]) {
    const unsupported = {...frame, faces: [{...face, gaze: value}]};
    const ctx = drawing();
    paintFaceMotion(ctx, unsupported, 300, 200);
    assert.ok(!ctx.events.some(([name]) => name === "rotate"));
    assert.match(faceMotionLabel(unsupported), /Взгляд не определён.*\n.*рот 0%, глаза — \/ —/);
  }
  assert.match(faceMotionLabel(frame), /Взгляд ≈ ↗/);
});

test("a standalone interval uses contained image dimensions, respects both switches and clears after a seek", t => {
  const ctx = drawing();
  const video = Object.assign(new EventTarget(), {videoWidth: 400, videoHeight: 200,
    clientWidth: 300, clientHeight: 300, currentTime: .92, paused: true});
  const technical = Object.assign(new EventTarget(), {checked: true});
  const contours = Object.assign(new EventTarget(), {checked: true});
  const canvas = {getContext: () => ctx};
  const oldWindow = globalThis.window, oldObserver = globalThis.ResizeObserver;
  globalThis.window = {devicePixelRatio: 2};
  globalThis.ResizeObserver = class { observe() {} };
  t.after(() => { globalThis.window = oldWindow; globalThis.ResizeObserver = oldObserver; });
  let visible;
  const overlay = mountVideoOverlay(video, canvas, {}, technical, value => { visible = value; },
    null, null, {faceMotion: contours});
  overlay.setFaceMotion(report);
  assert.equal(canvas.width, 600);
  assert.equal(visible.faceMotion, frame);
  assert.ok(ctx.events.some(([name, x, y]) => name === "translate" && x === 0 && y === 75));
  assert.ok(ctx.events.some(([name, x, y]) => name === "moveTo" && x === 75 && y === 30));
  contours.checked = false;
  contours.dispatchEvent(new Event("change"));
  assert.equal(visible.faceMotion, undefined);
  contours.checked = true;
  technical.checked = false;
  technical.dispatchEvent(new Event("change"));
  assert.equal(canvas.hidden, true);
  assert.equal(contours.disabled, true);
  technical.checked = true;
  technical.dispatchEvent(new Event("change"));
  assert.equal(visible.faceMotion, frame);
  const snapshot = drawing();
  overlay.paintSnapshot(snapshot, 400, 200, 920);
  assert.ok(snapshot.events.some(([name]) => name === "closePath"));
  video.currentTime = 1.2;
  video.dispatchEvent(new Event("seeked"));
  assert.equal(visible.faceMotion, undefined);
  overlay.setFaceMotion(null);
  assert.equal(canvas.hidden, true);
});
