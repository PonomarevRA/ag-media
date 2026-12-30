/** Real editor and FFmpeg endpoints, with analysis metadata substituted to avoid model dependencies. */
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {join} from "node:path";

/** Compare two frozen frames and return to a measured position without requesting new analysis. */
async function checkFramePair(page) {
  const compare = page.locator("#editor-reference-toggle");
  assert(await page.locator("#media-reference-comparison").isHidden());
  await compare.press("Enter");
  assert.equal(await compare.getAttribute("aria-expanded"), "true");
  assert(await page.locator("#media-reference-comparison > summary").isHidden());
  const viewer = page.locator("#media-reference-view");
  const enlarge = page.locator("#media-reference-enlarge");
  assert(await enlarge.isDisabled());
  await page.locator("#media-reference-before-capture").click();
  await page.locator("#media-reference-after-capture").click();
  assert.equal(await page.locator("#media-reference-difference").innerText(), "Заметных различий нет");
  assert(await page.locator("#media-reference-mask").isHidden());
  await page.locator("#media-preview").evaluate(video => { video.currentTime = .2; });
  await page.waitForFunction(() => !document.querySelector("#media-preview").seeking);
  await page.locator("#media-reference-after-capture").click();
  const before = page.locator("#media-reference-before-time");
  assert.equal(await before.innerText(), "0:00.900");
  assert.equal(await page.locator("#media-reference-after-time").innerText(), "0:00.200");
  assert(await page.locator(".editor-preview-secondary").evaluate(el => el.scrollWidth <= el.clientWidth + 1));
  await enlarge.press("Enter");
  assert(await viewer.isVisible());
  assert.equal(await viewer.locator("canvas").count(), 2);
  await page.keyboard.press("Escape");
  await page.waitForFunction(() => !document.querySelector("#media-reference-view canvas"));
  await before.click();
  await page.waitForFunction(() => !document.querySelector("#media-preview").seeking);
  assert.equal(await page.locator("#media-preview").evaluate(video => video.currentTime), .9);
  await compare.click();
  assert(await page.locator("#media-reference-comparison").isHidden());
  await compare.click();
  assert.equal(await before.innerText(), "0:00.900");
  await compare.click();
}

/** Wait for both the disclosure event and the workspace resize pass before sampling the picture. */
async function monitorGeometry(page) {
  return page.evaluate(async () => {
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    const rect = selector => document.querySelector(selector).getBoundingClientRect();
    const rail = rect("#media-frame-details");
    const picture = rect(".media-video");
    return {left: rail.left, rail: rail.width, video: picture.width, height: picture.height, x: picture.left, y: picture.top};
  });
}

/** Reproduce an empty first second and a face after a cut, including the original-only view. */
async function checkContourPlayback(page) {
  const button = page.locator("#editor-face-motion-toggle");
  const panel = page.locator("#media-face-motion");
  const first = page.locator("#media-face-motion-seek");
  await page.locator("#media-preview").evaluate(video => { video.currentTime = 0; });
  await button.click();
  await page.locator("#media-face-motion-submit").click();
  await page.waitForFunction(() => document.querySelector("#media-face-motion-status").textContent.includes("На этом отрезке"));
  assert.match(await first.innerText(), /00:01\.200/);
  await page.locator("#media-face-motion-toggle").uncheck();
  await page.keyboard.press("Escape");
  await page.locator("#editor-overlay-mode").selectOption("original");
  await button.click();
  await first.click();
  await panel.waitFor({state: "hidden"});
  await page.waitForFunction(() => !document.querySelector("#media-preview").seeking &&
    document.querySelector("[data-frame-face-motion]")?.textContent.includes("f1"));
  assert.equal(await button.getAttribute("data-contours"), "on");
  assert.equal(await button.getAttribute("aria-expanded"), "false");
  assert.equal(await page.locator("#editor-overlay-mode").inputValue(), "technical");
  const time = await page.locator("#media-preview").evaluate(video => video.currentTime);
  assert.ok(time > 1.2 && time < 1.24);
  const stage = page.locator('[data-stage="scene"] .pipeline-step');
  assert.match(await stage.getAttribute("aria-label"), /Apple Vision.*PP-OCRv5.*NanoDet/);
  assert.doesNotMatch(await stage.getAttribute("data-hint"), /Tesseract/);
}

/** Keep the picture stable as the user edits contours, enters fullscreen and reads the transcript. */
async function checkMonitorLayout(page) {
  const transcript = page.locator("#editor-inspector-toggle");
  const face = page.locator("#editor-face-motion-toggle");
  const fullscreen = page.locator("#editor-monitor-fullscreen");
  await page.setViewportSize({width: 1150, height: 800});
  await page.locator(".editor-workbench").evaluate(node => node.scrollIntoView({block: "start"}));
  const reading = await monitorGeometry(page);
  assert.ok(reading.rail > 0 && reading.left < reading.x);
  await transcript.click();
  const before = await monitorGeometry(page);
  assert.ok(before.video > reading.video);
  assert.equal(before.left, reading.left);
  await face.press("Enter");
  const panel = page.locator("#media-face-motion");
  await panel.waitFor({state: "visible"});
  assert.equal(await face.getAttribute("aria-expanded"), "true");
  assert.deepEqual(await monitorGeometry(page), before);
  await page.keyboard.press("Escape");
  await panel.waitFor({state: "hidden"});
  assert.equal(await face.getAttribute("aria-expanded"), "false");
  // An asynchronous failure can independently open the retry panel.
  await panel.evaluate(details => { details.open = true; });
  await panel.waitFor({state: "visible"});
  await face.click();
  await panel.waitFor({state: "hidden"});
  assert.deepEqual(await monitorGeometry(page), before);
  await page.waitForSelector(".editor-heading #media-editor-clock");
  assert.equal(await page.locator("#media-editor-clock,.editor-transport-clock").count(), 1);
  await fullscreen.click();
  await page.waitForSelector("#media-panel[data-fullscreen]");
  await page.waitForSelector("#editor-transport #media-editor-clock");
  assert.equal(await page.locator("#media-editor-clock,.editor-transport-clock").count(), 1);
  const full = await monitorGeometry(page);
  assert.ok(full.left < full.x && full.video >= 3 * full.rail);
  await fullscreen.click();
  await page.waitForSelector("#media-panel:not([data-fullscreen])");
  await page.waitForSelector(".editor-heading #media-editor-clock");
  assert.deepEqual(await monitorGeometry(page), before);
  await transcript.click();
  assert.deepEqual(await monitorGeometry(page), reading);
  await page.setViewportSize({width: 1340, height: 960});
}

/** Change the presentation without seeking, moving keyboard focus or requesting new analysis. */
async function checkSignalSwitch(page) {
  const action = page.locator(".review-signal");
  const video = page.locator("#media-preview");
  const before = await video.evaluate(node => node.currentTime);
  assert.equal(await action.innerText(), "");
  const paths = [];
  for (const label of ["Спектр", "Волна"]) {
    assert.equal(await action.getAttribute("aria-label"), label);
    paths.push(await action.locator('svg[aria-hidden="true"] path').getAttribute("d"));
    await action.press("Enter");
    assert.ok(await action.evaluate(node => document.activeElement === node));
    assert.equal(await video.evaluate(node => node.currentTime), before);
  }
  assert.notEqual(paths[0], paths[1]);
  assert.ok(await page.locator(".editor-waveform").isVisible());
}

/** A cue can be reviewed and annotated without filtering the export or replacing the source. */
async function checkNavigation(page) {
  const video = page.locator("#media-preview");
  const clock = page.locator("#media-editor-clock");
  const query = page.locator("#cue-query");
  const time = () => video.evaluate(v => v.currentTime);
  const before = await time();
  await page.locator("#analysis-search-open").click();
  const globalQuery = page.locator("#analysis-search input");
  await globalQuery.fill("10:30");
  const results = page.locator(".analysis-review-result");
  assert.equal(await results.count(), 1);
  await page.locator('.analysis-search-filters [data-source="speech"]').click();
  assert.equal(await results.count(), 0);
  await globalQuery.fill("тест");
  assert.equal(await results.count(), 2);
  await page.keyboard.press("Escape");
  assert(await page.locator("#analysis-search").isHidden());
  assert.equal(await time(), before);
  await page.locator("#media-segments details.transcript-message-details").first().evaluate(node => { node.open = true; });
  await page.locator("#cue-search-toggle").click();
  await query.fill("тЕст");
  assert.equal(await time(), before);
  assert.equal(await page.locator("#media-segments > [data-match]").count(), 2);
  await query.press("Shift+Enter");
  assert.equal(await time(), 1);
  await query.press("Enter");
  assert.equal(await time(), .2);
  await page.locator("#cue-range").click();
  assert.equal(await page.locator("#range-in").inputValue(), "00:00.200");
  assert.equal(await page.locator("#range-out").inputValue(), "00:00.650");
  await page.locator("#range-apply").click();
  assert.equal(await page.locator(".editor-range-band").count(), 1);
  await query.fill("[]");
  assert(await page.locator("#cue-next").isDisabled());
  await query.press("Escape");
  assert.equal(await page.locator("#media-segments > li").count(), 3);
  assert(await page.locator(".transcript-message-details").first().evaluate(node => node.open));
  await clock.click();
  await page.locator("#range-time").fill("0,205");
  await page.locator("#range-time").press("Enter");
  assert.equal(await time(), .205);
  await page.locator("#analysis-review-open").click();
  const fields = page.locator(".analysis-review-interval input");
  assert.deepEqual(await fields.evaluateAll(nodes => nodes.map(n => n.value)), ["0.2", "0.65"]);
  await page.keyboard.press("Escape");
  await clock.click();
  await page.locator("#range-play").click();
  await page.waitForFunction(() => {
    const v = document.querySelector("#media-preview");
    return v.paused && !v.seeking && Math.abs(v.currentTime - .65) < .001;
  });
}

const {chromium} = await import(process.env.VOICE_PLAYWRIGHT_MODULE);
const [origin, folder] = process.argv.slice(2);
const browser = await chromium.launch({executablePath: process.env.VOICE_CHROMIUM});
try {
  const page = await browser.newPage({viewport: {width: 1340, height: 960}});
  page.setDefaultTimeout(6000);
  const errors = [];
  page.on("pageerror", error => { console.error(error.stack); errors.push(error.message); });
  const state = {engines: {}, profiles: [], jobs: [], recordings: [], heldOut: [], checkpoints: [],
    examples: [], trainers: [], testText: ""};
  const responses = {state, "transcript-materials": {items: [], nextOffset: null},
    mods: {mods: []}, "mods/pipeline": {nodes: [], dependencies: {}, revision: "test"}};
  const result = {language: "ru", segments: [
      {startMs: 200, endMs: 650, text: "Тест, тест."},
      {startMs: 700, endMs: 950, text: "Ещё."},
      {startMs: 1000, endMs: 1500, text: "Тест."},
    ], durationMs: 2000, srt: "",
    audioSpectrogram: JSON.parse(await readFile(join(folder, "spectrum.json"), "utf8")),
    audioEnvelope: {startMs: 0, durationMs: 2000, peaks: [0, .5, 1, .5]},
    pipeline: {stages: [{stage: "scene", state: "done", elapsedMs: 102}]},
    faceMotion: {schema: "face-motion/paged-v1", handle: "a".repeat(32), status: "ok",
      startMs: 0, endMs: 2000, frameCount: 50, firstFaceMs: 1200, pageCount: 1},
    sceneEvidence: {status: "ok", objectModelRuns: 1,
      stages: {"apple-vision": "partial", "pp-ocrv5": "ok", nanodet: "ok"},
      frames: [{timeMs: 900, shot: 0, objects: [],
      text: [{text: "10:30", box: [.35, .45, .25, .09]}]}]},
    objectTimeline: [{id: "l1", label: "laptop", startMs: 900, endMs: 901,
      representative: {timeMs: 900, box: [.2, .2, .55, .55], score: .9}, sampleCount: 1,
      boxSamples: [[900, [.2, .2, .55, .55]]]}],
    frameGeometry: {status: "ok", samples: [{timeMs: 100, edges: []}]}};
  let previews = 0;
  let releaseFirst;
  const firstRun = new Promise(resolve => { releaseFirst = resolve; });
  let analyses = 0;
  await page.route("**/*", async route => {
    const url = new URL(route.request().url());
    if (url.origin !== origin) return route.abort();
    if (!url.pathname.startsWith("/api/")) return route.continue();
    const name = url.pathname.slice(5);
    if (name === "face-motion") return route.fulfill({json: {status: "no-faces", frames: []}});
    if (name === "face-motion-page") {
      const face = {trackId: "f1", box: [.3, .2, .2, .3], masks: {face: {outer: [[.3, .2], [.5, .2], [.4, .5]]}}};
      return route.fulfill({json: {schema: "face-motion/v1", status: "ok", startMs: 0, endMs: 2000,
        frames: [{timeMs: 1200, endMs: 1240, faces: [face]}]}});
    }
    if (name === "video-preview") previews++;
    if (name === "video-export" || name === "video-preview") return route.continue();
    if (name === "transcribe-media") {
      if (++analyses === 1) await firstRun;
      return route.fulfill({body: JSON.stringify({result}) + "\n"});
    }
    return route.fulfill({json: responses[name] ?? {}});
  });
  await page.goto(origin + "/tools?ui=ru#media-title");
  await page.locator("#media-face-contours").evaluate(input => { input.checked = true; });
  const cancelled = {name: "old.mkv", mimeType: "video/x-matroska", buffer: await readFile(join(folder, "blue.mkv"))};
  await Promise.all([
    page.waitForRequest(request => request.url().includes("/api/transcribe-media?")),
    page.setInputFiles("#media-upload", cancelled)
  ]);
  const restart = performance.now();
  await page.locator("#media-analysis-cancel").click();
  for (const [index, color] of ["red", "blue", "red"].entries()) {
    const file = {name: "same.mkv", mimeType: "video/x-matroska", buffer: await readFile(join(folder, color + ".mkv"))};
    await Promise.all([
      page.waitForRequest(request => request.url().includes("/api/video-preview?")),
      page.waitForRequest(request => request.url().includes("/api/transcribe-media?")),
      page.setInputFiles("#media-upload", file)
    ]);
    if (index === 0) {
      releaseFirst();
      const elapsed = Math.round(performance.now() - restart);
      console.log("Cancel and next upload ms", elapsed);
      assert.ok(elapsed < 10000);
      continue;
    }
    await page.waitForFunction(() => document.querySelector("#media-preview-status").textContent.includes("готов"));
    await page.locator("#media-preview").evaluate(async video => {
      video.muted = true;
      await video.play();
      video.pause();
    });
    await page.waitForFunction(expected => {
      const video = document.querySelector("#media-preview");
      if (video.readyState < 2 || video.videoWidth === 0) return false;
      const ctx = document.createElement("canvas").getContext("2d");
      ctx.drawImage(video, 0, 0, 1, 1);
      const [red, , blue] = ctx.getImageData(0, 0, 1, 1).data;
      return expected === "red" ? red > 180 && blue < 50 : blue > 180 && red < 50;
    }, color);
  }
  // Changing the pin at one time does not fire seeked. All three labels must still agree.
  assert.equal(await page.locator("#media-preview").evaluate(video => video.controls), false);
  await checkNavigation(page);
  assert.equal(await page.locator('.editor-band-samples[data-kind="object"]').count(), 0);
  assert(await page.locator(".editor-band-objects").count() > 0);
  assert.equal(await page.locator('.editor-band-samples[data-kind="text"]').count(), 0);
  assert.equal(await page.locator(".editor-band-samples .review-track").filter({hasText: "10:30"}).count(), 0);
  await page.locator(".editor-sound button").click();
  assert.equal(await page.locator("#media-preview").evaluate(video => video.muted), false);
  await page.locator(".editor-volume").press("ArrowLeft");
  assert.equal(await page.locator("#media-preview").evaluate(video => video.volume), .99);
  await page.locator(".editor-sound button").click();
  await page.locator(".editor-seek").evaluate(input => {
    input.value = .9;
    input.dispatchEvent(new Event("input"));
  });
  await page.waitForFunction(() => !document.querySelector("#media-preview").seeking);
  for (const label of ["10:30", "laptop", "10:30"]) {
    await page.locator(".review-event").filter({hasText: label}).click();
    assert.equal(await page.locator("#media-editor-selection").innerText(), "00:00.90 · " + label);
    assert.equal(await page.locator("#editor-inspector-selection-title").innerText(), label);
    assert.equal(await page.locator("#media-preview").evaluate(video => video.currentTime), .9);
  }
  await checkMonitorLayout(page);
  await checkSignalSwitch(page);
  await checkFramePair(page);
  await checkContourPlayback(page);
  assert.equal(previews, 3);
  assert.equal(analyses, 4);
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.locator("#media-video-export").click()
  ]).catch(async error => {
    for (const id of ["media-status", "media-video-export-status", "media-video-export"]) {
      console.error(id, await page.locator("#" + id).evaluate(el => [el.hidden, el.textContent, el.offsetWidth]));
    }
    console.error(errors);
    throw error;
  });
  await download.saveAs(join(folder, "out.mp4"));
  const spectrum = JSON.parse(await readFile(join(folder, "spectrum.json"), "utf8"));
  const offsets = await page.evaluate(async data => {
    const {mountTimelineSpectrogram} = await import("/timeline-spectrogram.js");
    const track = document.createElement("div");
    const paint = mountTimelineSpectrogram(track, [data, data]);
    const canvas = track.firstChild;
    const errors = [];
    for (let index = 0; index < 10; index++) {
      const scale = .1 + .02 * index;
      paint(1000 * scale - 80, 160, 0, scale);
      const pixels = canvas.getContext("2d").getImageData(0, 0, 160, 64).data;
      // The brightest band moves up as the tone doubles in frequency.
      const peak = x => {
        let best = 0;
        for (let row = 1; row < 64; row++) {
          if (pixels[(row * 160 + x) * 4 + 1] > pixels[(best * 160 + x) * 4 + 1]) best = row;
        }
        return best;
      };
      const middle = (peak(10) + peak(150)) / 2;
      const switches = [];
      for (let x = 1; x < 160; x++) if (peak(x - 1) > middle && peak(x) <= middle) switches.push(x);
      if (switches.length !== 1) throw Error("Expected one transition, got " + switches);
      errors.push(Math.abs(switches[0] - 80) / scale);
    }
    return errors;
  }, spectrum);
  assert.ok(Math.max(...offsets) <= spectrum.durationMs / spectrum.columns, JSON.stringify(offsets));
  assert.deepEqual(errors, []);
  console.log("WebM previews", previews, "zoom steps", offsets.length, "max offset ms", Math.max(...offsets));
} finally {
  await browser.close();
}
