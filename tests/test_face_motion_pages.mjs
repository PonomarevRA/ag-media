import test from "node:test";
import assert from "node:assert/strict";
import {createFaceMotionPages, isFaceMotionManifest} from "../web/face-motion-pages.js";

const manifest = {schema: "face-motion/paged-v1", handle: "a".repeat(32),
  startMs: 0, endMs: 90000, frameCount: 2250, firstFaceMs: 66000, pageCount: 9, status: "ok"};
const flush = () => new Promise(setImmediate);

/** Model empty and non-empty ten-second pages, including a face beyond the first minute. */
function page(startMs, visible = false) {
  return {schema: "face-motion/v1", status: visible ? "ok" : "no-faces", startMs, endMs: startMs + 10000,
    frames: [{timeMs: startMs, endMs: startMs + 40, faces: visible ? [{trackId: "face"}] : []}]};
}

/** Delay all page reads to exercise seeks and cancellation before the response arrives. */
function fixture() {
  const reads = [];
  let time = 0, errors = 0, current;
  const request = (route, {handle, timeMs}, {signal}) => {
    assert.equal(route, "face-motion-page");
    assert.equal(handle, manifest.handle);
    return new Promise((resolve, reject) => reads.push({timeMs, signal, resolve, reject}));
  };
  const refresh = () => { current = pages.pageAt(time, true); };
  const pages = createFaceMotionPages(manifest, request, refresh, () => { errors++; });
  return {reads, pages, get errors() { return errors; }, get current() { return current; },
    tick(ms) { time = ms; refresh(); }};
}

test("only valid full-track manifests supply a download handle", () => {
  assert.equal(isFaceMotionManifest(manifest), true);
  assert.equal(isFaceMotionManifest({...manifest, status: "no-faces"}), true);
  for (const handle of ["a".repeat(31), "../" + "1".repeat(32), "g".repeat(32), null]) {
    assert.equal(isFaceMotionManifest({...manifest, handle}), false);
  }
  assert.equal(isFaceMotionManifest({...manifest, endMs: 0}), false);
});

test("short manual measurements cover only their own half-open interval over the full track", async () => {
  const override = {...page(1000, true), endMs: 1040};
  const full = page(0);
  let reads = 0;
  const pages = createFaceMotionPages(manifest, async () => {
    reads++;
    return full;
  }, () => {}, assert.fail, override);
  assert.equal(pages.pageAt(1000, true), override);
  assert.equal(pages.pageAt(1039, false), override);
  assert.equal(reads, 0);
  assert.equal(pages.pageAt(1040, true), undefined);
  await flush();
  assert.equal(pages.pageAt(1040, false), full);
  assert.equal(pages.pageAt(999, false), full);
  assert.equal(pages.pageAt(1000, false), override);
  assert.equal(reads, 1);
});

test("preload exactly one next page, drop older pages and never move the live track for a snapshot", async () => {
  const f = fixture();
  f.tick(0); f.tick(40); f.tick(80);
  assert.equal(f.reads.length, 1);
  f.reads[0].resolve(page(0));
  await flush();
  assert.equal(f.current.status, "no-faces");
  assert.equal(f.reads[1].timeMs, 10000);
  f.reads[1].resolve(page(10000));
  await flush();
  assert.equal(f.reads.length, 2);
  assert.equal(f.pages.pageAt(66000, false), undefined);
  assert.equal(f.reads.length, 2);
  f.tick(10000);
  assert.equal(f.current.startMs, 10000);
  assert.equal(f.pages.pageAt(0, false), undefined);
  assert.equal(f.reads[2].timeMs, 20000);
  f.pages.cancel();
  assert.equal(f.reads[2].signal.aborted, true);
  f.tick(66000.8);
  assert.equal(f.current, undefined);
  assert.equal(f.reads[3].timeMs, 66000);
  f.reads[3].resolve(page(60000, true));
  f.reads[2].resolve(page(20000));
  await flush();
  assert.equal(f.current.startMs, 60000);
  assert.equal(f.reads[4].timeMs, 70000);
  f.pages.cancel();
  f.tick(89999);
  f.reads[5].resolve(page(80000));
  await flush();
  assert.equal(f.reads.length, 6);
  f.tick(90000);
  assert.equal(f.current, undefined);
});

test("suppress fetch loops on errors and retry a missed prefetch only at its boundary", async () => {
  const f = fixture();
  f.tick(0);
  f.reads[0].resolve(page(0));
  await flush();
  f.reads[1].reject(Error("unavailable"));
  await flush();
  f.tick(200); f.tick(9999);
  assert.equal(f.reads.length, 2);
  assert.equal(f.errors, 0);
  f.tick(10000);
  f.reads[2].resolve(page(0));
  await flush();
  f.tick(10040); f.tick(10080);
  assert.equal(f.current, undefined);
  assert.equal(f.errors, 1);
  assert.equal(f.reads.length, 3);
  f.pages.cancel();
  f.tick(10080);
  f.reads[3].resolve(page(10000));
  await flush();
  assert.equal(f.current.startMs, 10000);
});
