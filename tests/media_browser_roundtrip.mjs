/** Real editor and FFmpeg endpoints, with analysis metadata substituted to avoid model dependencies. */
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {join} from "node:path";

const {chromium} = await import(process.env.VOICE_PLAYWRIGHT_MODULE);
const [origin, folder] = process.argv.slice(2);
const browser = await chromium.launch({executablePath: process.env.VOICE_CHROMIUM});
try {
  const page = await browser.newPage({viewport: {width: 1340, height: 960}});
  page.setDefaultTimeout(6000);
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  const state = {engines: {}, profiles: [], jobs: [], recordings: [], heldOut: [], checkpoints: [],
    examples: [], trainers: [], testText: ""};
  const responses = {state, "transcript-materials": {items: [], nextOffset: null},
    mods: {mods: []}, "mods/pipeline": {nodes: [], dependencies: {}, revision: "test"}};
  const result = {language: "ru", segments: [], durationMs: 2000, srt: "",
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
    if (name === "video-preview") previews++;
    if (name === "video-export" || name === "video-preview") return route.continue();
    if (name === "transcribe-media") {
      if (++analyses === 1) await firstRun;
      return route.fulfill({body: JSON.stringify({result}) + "\n"});
    }
    return route.fulfill({json: responses[name] ?? {}});
  });
  await page.goto(origin + "/tools?ui=ru#media-title");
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
