import assert from "node:assert/strict";
import test from "node:test";
import {mountReferenceComparison, referenceSourceUrl} from "../web/video-reference-comparison.js";
import {markFrameDifferences} from "../web/video-frame-difference.js";

test("comparison skips codec noise and alpha, outlining only the changed pixel", () => {
  const before = new Uint8ClampedArray(9 * 4);
  const after = before.slice();
  after[2] = 23;
  after[3] = 255;
  after[4 * 4 + 1] = 24;
  const original = after.slice();
  const mask = before.slice();
  assert.equal(markFrameDifferences(before, after, mask, 3), 1);
  assert.deepEqual([...mask.filter((_, i) => i % 4 === 3)], [0,0,0,0,255,0,0,0,0]);
  assert.deepEqual(after, original);
  assert.ok(before.every(channel => channel === 0));
});

test("a scene cut leaves the image visible through the tint, identical copies have no mask", () => {
  const a = new Uint8ClampedArray(8 * 4);
  const b = a.slice().fill(255);
  const mask = a.slice();
  assert.equal(markFrameDifferences(a, a, mask, 2), 0);
  assert.equal(markFrameDifferences(a, b, mask, 2), 8);
  assert.ok(mask.filter((_, i) => i % 4 === 3).every(alpha => alpha > 0 && alpha < 128));
});

/** Keep the capture, canvas and media events explicit without running a decoder in unit tests. */
class Control extends EventTarget {
  constructor(controls, id) { super(); this.controls = controls; this.id = id; }
  value = "";
  attributes = new Map();
  draws = [];
  setAttribute(key, value) { this.attributes.set(key, value); }
  removeAttribute(key) {
    this.attributes.delete(key);
    if (key === "href") delete this.href;
  }
  getContext() { return {getImageData: () => ({data: [0, 0, 0, this.alpha]}), drawImage: (...args) => {
    if (args[0].rejectDraw) throw Error("decoder lost the frame");
    this.alpha = args[0].blankReads > 0 ? 0 : 255;
    if (!this.alpha) args[0].blankReads--;
    this.draws.push(args);
  }}; }
  cloneNode() { return new Control(this.controls, this.id); }
  replaceWith(next) { this.controls.set(this.id, next); }
  click() { if (!this.disabled) this.dispatchEvent(new Event("click")); }
}

test("reference entries bind two decoded frames and clear them with the media source", async () => {
  const controls = new Map();
  const find = id => {
    if (!controls.has(id)) controls.set(id, new Control(controls, id));
    return controls.get(id);
  };
  const video = Object.assign(new EventTarget(), {
    hidden: false, readyState: 0, videoWidth: 0, videoHeight: 0, seeking: false,
    pause() { this.paused = true; },
  });
  const comparison = mountReferenceComparison(find, video);
  const panel = find("media-reference-comparison");
  const captureBefore = find("media-reference-before-capture");
  const captureAfter = find("media-reference-after-capture");
  const enlarge = find("media-reference-enlarge");
  const beforeTime = find("media-reference-before-time");
  const note = find("media-reference-note");
  const source = find("media-reference-url");
  const link = find("media-reference-link");
  assert.equal(panel.hidden, true);

  Object.assign(video, {readyState: 2, videoWidth: 1080, videoHeight: 1920, currentTime: 1.24});
  video.dispatchEvent(new Event("loadeddata"));
  assert.equal(panel.hidden, false);
  captureBefore.click();
  const before = find("media-reference-before-frame");
  assert.equal(video.paused, true);
  assert.equal(enlarge.disabled, true);
  assert.equal(beforeTime.hidden, false);
  assert.deepEqual(before.draws, [[video, 0, 0, 540, 960]]);

  video.seeking = true;
  video.currentTime = 4.5;
  video.dispatchEvent(new Event("seeking"));
  captureAfter.click();
  assert.equal(find("media-reference-after-frame").draws.length, 0);
  video.seeking = false;
  video.dispatchEvent(new Event("seeked"));
  captureAfter.click();
  const after = find("media-reference-after-frame");
  assert.equal(before.draws.length, 1);
  assert.equal(after.draws.length, 1);
  assert.equal(enlarge.disabled, false);
  beforeTime.click();
  assert.equal(video.currentTime, 1.24);
  find("media-reference-after-time").click();
  assert.equal(video.currentTime, 4.5);
  assert.match(before.attributes.get("aria-label"), /0:01\.240/);
  assert.match(after.attributes.get("aria-label"), /0:04\.500/);

  Object.assign(video, {currentTime: 4.7, blankReads: 2});
  captureBefore.click();
  await new Promise(resolve => setTimeout(resolve, 130));
  assert.equal(find("media-reference-before-frame"), before);
  assert.equal(find("media-reference-frame-status").hidden, false);
  Object.assign(video, {currentTime: 4.8, rejectDraw: true});
  captureBefore.click();
  assert.equal(find("media-reference-before-frame"), before);
  assert.equal(find("media-reference-before-time").textContent, "0:01.240");
  assert.equal(before.hidden, false);
  assert.equal(find("media-reference-frame-status").hidden, false);
  beforeTime.click();
  assert.equal(video.currentTime, 1.24);

  note.value = "Same buttons, arranged by action";
  source.value = "https://example.com/reference";
  source.dispatchEvent(new Event("input"));
  assert.equal(link.href, source.value);
  source.value = "javascript:alert(1)";
  source.dispatchEvent(new Event("input"));
  assert.equal(link.hidden, true);
  assert.equal(link.href, undefined);

  comparison.reset();
  assert.equal(note.value, "");
  assert.equal(enlarge.disabled, true);
  assert.equal(beforeTime.hidden, true);
  Object.assign(video, {currentTime: 0, rejectDraw: false, blankReads: 1});
  video.dispatchEvent(new Event("loadeddata"));
  beforeTime.click();
  assert.equal(video.currentTime, 0);
  captureBefore.click();
  await new Promise(resolve => setTimeout(resolve, 130));
  assert.equal(beforeTime.textContent, "0:00.000");
  video.currentTime = .42;
  video.blankReads = 1;
  captureBefore.click();
  comparison.reset();
  await new Promise(resolve => setTimeout(resolve, 130));
  assert.equal(beforeTime.hidden, true);
  assert.equal(source.value, "");
  assert.equal(panel.hidden, true);
  for (const canvas of [before, after]) {
    assert.equal(canvas.hidden, true);
    assert.deepEqual([canvas.width, canvas.height], [1, 1]);
  }
});

test("only explicit HTTP and HTTPS reference URLs are accepted", () => {
  assert.equal(referenceSourceUrl("http://example.com/path?arg=1"), "http://example.com/path?arg=1");
  const credentialedUrl = new URL("https://example.com/video");
  credentialedUrl.username = "name";
  credentialedUrl.password = "password";
  for (const value of ["//example.com/", "https:example.com/", "file:///tmp/video", "javascript:alert(1)",
    credentialedUrl.href, "https://"]) {
    assert.equal(referenceSourceUrl(value), null);
  }
});
