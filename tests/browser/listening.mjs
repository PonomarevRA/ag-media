/**
 * Compare two generated WAV files through Chromium's own media controls.
 */
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {extname} from "node:path";

const {chromium} = await import(process.env.VOICE_PLAYWRIGHT_MODULE || "playwright");
const origin = "http://studio-listening.test";
const ids = ["a".repeat(32), "b".repeat(32)];
const types = {".js": "text/javascript", ".css": "text/css", ".html": "text/html", ".svg": "image/svg+xml"};
const tracks = "#trial-panel .trial-take audio";

/**
 * Generate mono PCM and derive the waveform and RMS from the same non-silent samples.
 * @param {number} duration Whole seconds of audio.
 * @param {number} peak Maximum linear amplitude in (0, 1).
 * @returns {object} WAV bytes and the corresponding listening-metrics response.
 */
function tone(duration, peak) {
  const rate = 24000;
  const samples = rate * duration;
  const wav = Buffer.alloc(44 + samples * 2);
  wav.write("RIFF");
  wav.writeUInt32LE(wav.length - 8, 4);
  wav.write("WAVEfmt ", 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(rate, 24);
  wav.writeUInt32LE(rate * 2, 28);
  wav.writeUInt16LE(2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write("data", 36);
  wav.writeUInt32LE(samples * 2, 40);
  const peaks = Array(384).fill(0);
  let energy = 0;
  for (let i = 0; i < samples; i++) {
    const amplitude = i % rate < rate / 2 ? peak : peak / 2;
    const value = Math.round(32767 * amplitude * Math.sin(2 * Math.PI * 440 * i / rate));
    wav.writeInt16LE(value, 44 + i * 2);
    const bin = Math.floor(i * peaks.length / samples);
    peaks[bin] = Math.max(peaks[bin], Math.abs(value / 32768));
    energy += (value / 32768) ** 2;
  }
  const levelDb = 10 * Math.log10(energy / samples);
  return {wav, metrics: {duration, peaks, peak: Math.max(...peaks), levelDb, method: "active-rms"}};
}

/**
 * Resolve the fixture's only comparison, preserving a previous vote on position-only saves.
 * @param {object[]} items Previously saved row, if any.
 * @param {object} entry JSON history save or removal.
 * @returns {object[]} History after the operation.
 */
function updateHistory(items, entry) {
  if (entry.remove) return items.filter(item => item.id !== entry.remove);
  const winner = entry.winner ?? items[0]?.winner ?? null;
  return [{...entry, winner, id: "c".repeat(32), createdAt: new Date().toISOString()}];
}

/**
 * Mirror Studio's seekable media responses. Chromium clamps seeks to zero on a plain streamed WAV.
 * @param {object} route Playwright request, optionally with a Chromium byte range.
 * @param {Buffer} wav Complete PCM file.
 */
async function serveAudio(route, wav) {
  const range = route.request().headers().range;
  const headers = {"Accept-Ranges": "bytes"};
  if (!range) return route.fulfill({body: wav, contentType: "audio/wav", headers});
  const match = /^bytes=(\d+)-(\d*)$/.exec(range);
  if (!match || Number(match[1]) >= wav.length) return route.fulfill({status: 416});
  const first = Number(match[1]);
  const last = Math.min(wav.length - 1, Number(match[2] || wav.length - 1));
  if (first > last) return route.fulfill({status: 416});
  headers["Content-Range"] = `bytes ${first}-${last}/${wav.length}`;
  return route.fulfill({status: 206, body: wav.subarray(first, last + 1), contentType: "audio/wav", headers});
}

/**
 * Keep one comparison in memory across reloads and reject access outside the fixture origin.
 * @param {object} page Fresh Playwright page.
 * @returns {Promise<object>} Recorded metrics requests, history rows and unexpected writes.
 */
async function installFixture(page) {
  const clips = new Map([[ids[0], tone(8, 0.6)], [ids[1], tone(5, 0.15)]]);
  const jobs = ids.map((id, index) => ({id, model: index ? "fish" : "f5", text: "Same sentence.",
    profile: 0, status: "done", kind: "synthesis", seconds: clips.get(id).metrics.duration}));
  const state = {
    engines: {f5: {name: "F5", ready: true}, fish: {name: "Fish", ready: true}},
    profiles: [], recordings: [], jobs, checkpoints: [], heldOut: [], examples: [], trainers: [],
    testText: "Default text.", demo: true, voiceCatalog: [],
  };
  const fixture = {metrics: new Set(), items: [], unexpected: []};
  await page.route("**/*", async route => {
    const request = route.request();
    const url = new URL(request.url());
    const path = url.pathname;
    if (url.origin !== origin) return route.abort();
    if (path === "/api/mods/models") return route.fulfill({json: {providers: []}});
    if (path === "/api/listening-history" && request.method() === "POST") {
      fixture.items = updateHistory(fixture.items, request.postDataJSON());
      return route.fulfill({json: {items: fixture.items}});
    }
    if (request.method() !== "GET") {
      fixture.unexpected.push(path);
      return route.abort();
    }
    if (path === "/api/listening-history") return route.fulfill({json: {items: fixture.items}});
    if (path === "/api/listening-metrics") {
      const id = url.searchParams.get("id");
      if (!clips.has(id)) return route.fulfill({status: 404});
      fixture.metrics.add(id);
      return route.fulfill({json: clips.get(id).metrics});
    }
    if (path === "/api/state") return route.fulfill({json: state});
    if (path.startsWith("/api/")) return route.fulfill({json: {}});
    if (path.startsWith("/media/")) {
      const clip = clips.get(path.slice("/media/".length, -4));
      if (!clip || !path.endsWith(".wav")) return route.fulfill({status: 404});
      return serveAudio(route, clip.wav);
    }
    const file = path === "/" ? "index.html" : path.slice(1);
    if (!types[extname(file)] || file.includes("..")) return route.abort();
    const body = await readFile(new URL("../../web/" + file, import.meta.url));
    return route.fulfill({body, contentType: types[extname(file)]});
  });
  return fixture;
}

/**
 * Check attenuation against the 4:1 RMS ratio of the two tones.
 * @param {object} page Synthesis workspace where matching should be active.
 */
async function expectMatched(page) {
  await page.waitForFunction(selector => {
    const [loud, quiet] = document.querySelectorAll(selector);
    return quiet?.volume > 0 && Math.abs(loud.volume / quiet.volume - 0.25) < 0.02;
  }, tracks);
  assert(await page.isChecked("#trial-panel .listen-match"));
}

/**
 * Check painted pixels and equal effective signal levels, then verify matching is reversible.
 * @param {object} page Synthesis workspace with both completed jobs.
 */
async function checkWavesAndLevels(page) {
  await page.waitForFunction(() => {
    const waves = document.querySelectorAll("#trial-panel canvas.listen-wave");
    if (waves.length !== 2) return false;
    for (const canvas of waves) {
      if (!canvas.clientWidth || !canvas.clientHeight) return false;
      const image = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height);
      const pixels = new Uint32Array(image.data.buffer);
      if (!pixels.some(color => color !== pixels[0])) return false;
    }
    return true;
  });
  const match = page.locator("#trial-panel .listen-match");
  await match.check();
  await expectMatched(page);
  await match.uncheck();
  await page.waitForFunction(selector => [...document.querySelectorAll(selector)].every(a => a.volume === 1), tracks);
  await match.check();
}

/** Re-enable matching after a manual edit without raising either user's volume. */
async function checkManualLevels(page) {
  const match = page.locator("#trial-panel .listen-match");
  const audio = page.locator(tracks);
  for (const [base, expectedA, expectedB] of [[0.5, 0.25, 1], [0.1, 0.1, 0.4], [0, 0, 1]]) {
    await audio.first().evaluate((a, value) => { a.volume = value; }, base);
    await page.waitForFunction(() => !document.querySelector(".listen-match").checked);
    await match.check();
    const levels = await audio.evaluateAll(nodes => nodes.map(a => a.volume));
    assert(Math.abs(levels[0] - expectedA) < 0.001 && Math.abs(levels[1] - expectedB) < 0.001,
      "Unexpected matched levels at " + base + " — " + JSON.stringify(levels));
    await match.uncheck();
    assert.deepEqual(await audio.evaluateAll(nodes => nodes.map(a => a.volume)), [base, 1]);
    await match.check();
  }
  await audio.first().evaluate(a => { a.volume = 1; });
  await page.waitForFunction(() => !document.querySelector(".listen-match").checked);
  await match.check();
  await expectMatched(page);
}

/**
 * Measure the handoff at the native click and playing events, excluding Playwright latency.
 * @param {object} page Active comparison with A playing.
 * @param {string} selector Either the two trial audios or a single shared audition player.
 * @param {object} switchToB Playwright locator for the second version.
 * @returns {Promise<number>} Final paused position on B, in seconds.
 */
async function switchWhilePlaying(page, selector, switchToB) {
  await page.waitForFunction(selector => {
    const a = document.querySelector(selector);
    return !a.paused && a.currentTime > 0 && a.seekable.length && a.seekable.end(0) > 2;
  }, selector);
  const source = page.locator(selector).first();
  const original = await source.getAttribute("src");
  await source.evaluate(audio => { audio.currentTime = 2; });
  await page.waitForFunction(selector => document.querySelector(selector).currentTime > 2.05, selector);
  await page.evaluate(selector => {
    const [a, b = a] = document.querySelectorAll(selector);
    window.handoff = {};
    document.addEventListener("click", () => { window.handoff.from = a.currentTime; }, {capture: true, once: true});
    b.addEventListener("playing", () => { window.handoff.to = b.currentTime; }, {once: true});
  }, selector);
  await switchToB.click();
  await page.waitForFunction(selector => {
    const [a, b = a] = document.querySelectorAll(selector);
    return (a === b || a.paused) && !b.paused && b.currentTime > window.handoff.to + 0.1;
  }, selector);
  const {from, to} = await page.evaluate(() => window.handoff);
  assert(from >= 2 && Math.abs(from - to) < 0.15, `Switched from ${from}s to ${to}s`);
  const target = page.locator(selector).last();
  assert.notEqual(await target.getAttribute("src"), original);
  return target.evaluate(audio => {
    audio.pause();
    return audio.currentTime;
  });
}

/**
 * Verify that the shuffled results dialog can switch its one player without disclosing models.
 * @param {object} page Studio page using the same two synthetic jobs.
 */
async function checkBlindAudition(page) {
  await page.goto(origin + "/?ui=ru#jobs-title");
  await page.getByText("Сравнить последние", {exact: true}).click();
  const dialog = page.locator("#take-audition");
  const buttons = dialog.locator(".dub-comparison-tracks button");
  assert.deepEqual(await buttons.allTextContents(), ["A", "B"]);
  const match = dialog.locator(".listen-match");
  const player = dialog.locator("audio");
  await match.check();
  await player.evaluate(audio => { audio.volume = 0.5; });
  await page.waitForFunction(() => !document.querySelector("#take-audition .listen-match").checked);
  await match.check();
  const firstVolume = await player.evaluate(audio => audio.volume);
  await buttons.first().click();
  await switchWhilePlaying(page, "#take-audition audio", buttons.nth(1));
  const secondVolume = await player.evaluate(audio => audio.volume);
  // Both letters share a single manual base level, regardless of their shuffled order.
  assert(Math.abs(Math.max(firstVolume, secondVolume) - 0.5) < 0.001);
  assert(Math.abs(Math.min(firstVolume, secondVolume) - 0.125) < 0.001);
  await match.uncheck();
  assert.equal(await player.evaluate(audio => audio.volume), 0.5);
  assert.doesNotMatch(await dialog.ariaSnapshot(), /\b(f5|fish)\b/i);
  await page.keyboard.press("Escape");
  await dialog.waitFor({state: "detached"});
}

/**
 * The shorter clip must stop at its end when the requested second does not exist.
 * @param {object} page Restored comparison with the eight-second version first.
 */
async function checkShorterClip(page) {
  await page.locator('#trial-panel .listen-switch[data-index="0"]').click();
  await page.locator(tracks).first().evaluate(audio => { audio.currentTime = 6; });
  await page.waitForFunction(selector => {
    const a = document.querySelector(selector);
    return !a.paused && a.currentTime > 6.05;
  }, tracks);
  // Waiting for the paused end state alone would also accept a full replay from zero.
  await page.locator(tracks).nth(1).evaluate(audio => {
    window.replayed = false;
    audio.addEventListener("play", () => { window.replayed = true; }, {once: true});
  });
  await page.locator('#trial-panel .listen-switch[data-index="1"]').click();
  await page.waitForFunction(selector => {
    const [a, b] = document.querySelectorAll(selector);
    return a.paused && a.currentTime >= 6 && b.paused && !b.seeking && b.currentTime === 5;
  }, tracks);
  assert.equal(await page.evaluate(() => window.replayed), false);
  assert(await page.locator(".listen-status").isVisible());
  await page.locator(".listen-rewind").click();
  const slider = page.locator(".listen-seek").first();
  await slider.focus();
  await page.keyboard.press("ArrowRight");
  await page.waitForFunction(selector => {
    const [a, b] = document.querySelectorAll(selector);
    return a.paused && b.paused && a.currentTime > 0 && a.currentTime < 1;
  }, tracks);
  assert.equal(await page.locator(".listen-switch").first().getAttribute("aria-pressed"), "true");
}

/**
 * Force history to restore the run independently of tab storage and the comparison deep link.
 * @param {object} page Synthesis workspace after listening to B.
 * @param {object} fixture In-memory server state.
 * @param {number} position Last paused playback time in seconds.
 */
async function checkHistory(page, fixture, position) {
  const history = page.locator("#listen-history");
  await Promise.all([
    page.waitForResponse(response => {
      if (new URL(response.url()).pathname !== "/api/listening-history") return false;
      const request = response.request();
      return request.method() === "POST" && request.postDataJSON().winner === ids[1];
    }),
    page.locator("#trial-panel .trial-use").nth(1).click(),
  ]);
  const [entry] = fixture.items;
  assert.deepEqual(entry.ids, ids);
  assert.equal(entry.kind, "comparison");
  assert.equal(entry.winner, ids[1]);
  assert.equal(entry.matched, true);
  assert(Math.abs(entry.position - position) < 0.15);
  await page.evaluate(() => {
    sessionStorage.clear();
    localStorage.clear();
    window.history.replaceState(null, "", "/?lang=en#compare-title");
  });
  await page.reload();
  await history.waitFor();
  if (!await history.evaluate(element => element.open)) await history.locator("summary").click();
  await history.locator(".listen-reopen").waitFor();
  assert.equal(await page.locator(tracks).count(), 0);
  await page.evaluate(selector => {
    window.unexpectedPlay = false;
    document.addEventListener("play", event => {
      if (event.target.matches(selector)) window.unexpectedPlay = true;
    }, true);
  }, tracks);
  await history.locator(".listen-reopen").click();
  await page.waitForFunction(({selector, position}) => {
    const audio = document.querySelector(selector);
    return audio?.readyState >= 1 && Math.abs(audio.currentTime - position) < 0.15;
  }, {selector: tracks, position});
  await expectMatched(page);
  const sources = await page.locator(tracks).evaluateAll(nodes => nodes.map(audio => audio.getAttribute("src")));
  assert.deepEqual(sources, ids.map(id => `/media/${id}.wav`));
  assert(await page.locator(tracks).evaluateAll(nodes => nodes.every(audio => audio.paused)));
  assert.equal(await page.evaluate(() => window.unexpectedPlay), false);
  if (!await history.evaluate(element => element.open)) await history.locator("summary").click();
  await history.locator(".listen-remove").click();
  await history.locator(".listen-reopen").waitFor({state: "detached"});
  assert.deepEqual(fixture.items, []);
}

const browser = await chromium.launch({executablePath: process.env.VOICE_CHROMIUM || undefined});
try {
  const page = await browser.newPage({viewport: {width: 1366, height: 900}, serviceWorkers: "block"});
  page.setDefaultTimeout(7000);
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  const fixture = await installFixture(page);
  await page.goto(origin + "/?lang=en&takes=" + ids.join(",") + "#compare-title");
  await page.locator(tracks).nth(1).waitFor({state: "attached"});
  await checkWavesAndLevels(page);
  await checkManualLevels(page);
  assert.deepEqual(fixture.metrics, new Set(ids));
  await page.locator('#trial-panel .listen-switch[data-index="0"]').click();
  const position = await switchWhilePlaying(page, tracks, page.locator('#trial-panel .listen-switch[data-index="1"]'));
  const durations = await page.locator(tracks).evaluateAll(nodes => nodes.map(audio => audio.duration));
  assert.deepEqual(durations, [8, 5]);
  await checkHistory(page, fixture, position);
  await checkShorterClip(page);
  await checkBlindAudition(page);
  assert.deepEqual(fixture.unexpected, []);
  assert.deepEqual(errors, []);
  console.log("Waveforms, level matching, history, short clip boundary and synchronized trial and blind playback passed");
} finally {
  await browser.close();
}
