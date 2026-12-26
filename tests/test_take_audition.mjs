import test from "node:test";
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {extname} from "node:path";
import {latestTakes, selectedTakes, shuffleTakes} from "../web/take-audition.js";

/** Make a finished job with a server-shaped WAV identifier. */
function take(index, extra = {}) {
  return {id: String(index).padStart(32, "0"), kind: "synthesis", status: "done",
    text: "Одна реплика.", comparison_id: "d".repeat(32), model: "private-" + index, seconds: 1, ...extra};
}

test("the newest complete group wins, limited to three, without mutating the library", () => {
  const jobs = [take(0, {text: "Другая."}), take(1), take(2), take(3), take(4)];
  const group = latestTakes(jobs);
  assert.deepEqual(group, jobs.slice(1, 4));
  assert.deepEqual(shuffleTakes(group, () => 0), [jobs[2], jobs[3], jobs[1]]);
  assert.deepEqual(group, jobs.slice(1, 4));
});

test("manual selection rejects mismatched lines, references, unsafe paths and unavailable jobs", () => {
  const a = take(1);
  const b = take(2, {profile: 3});
  const byId = new Map([[a.id, a], [b.id, b]]);
  const chosen = new Set(byId.keys());
  assert.deepEqual(selectedTakes(byId, chosen), [a, b]);
  for (const change of [{status: "failed"}, {status: "queued"}, {kind: "training"}, {text: "Другое"},
    {text: " "}, {comparison_id: null}, {variant: "word-retry"}, {id: "../file"}]) {
    byId.set(b.id, {...b, ...change});
    assert.deepEqual(selectedTakes(byId, chosen), []);
  }
  byId.delete(b.id);
  assert.deepEqual(selectedTakes(byId, chosen), []);
  assert.deepEqual(selectedTakes(byId, new Set([a.id])), []);
  assert.deepEqual(selectedTakes(byId, new Set([a.id, b.id, "c", "d"])), []);
});

/** Send a second of mono silence to the real browser decoder. */
function wav() {
  const bytes = Buffer.alloc(16044);
  bytes.write("RIFF");
  bytes.writeUInt32LE(bytes.length - 8, 4);
  bytes.write("WAVEfmt ", 8);
  bytes.writeUInt32LE(16, 16);
  bytes.writeUInt16LE(1, 20);
  bytes.writeUInt16LE(1, 22);
  bytes.writeUInt32LE(8000, 24);
  bytes.writeUInt32LE(16000, 28);
  bytes.writeUInt16LE(2, 32);
  bytes.writeUInt16LE(16, 34);
  bytes.write("data", 36);
  bytes.writeUInt32LE(16000, 40);
  return bytes;
}

/** Exercise the real workspace without accessing a user's profiles, files or engines. */
async function fixture(page, jobs, writes) {
  const state = {engines: {}, profiles: [], jobs, recordings: [{id: jobs[0].comparison_id, text: jobs[0].text, seconds: 1}],
    checkpoints: [], heldOut: [], examples: [], trainers: [], testText: "Тест."};
  const responses = {state, "listening-history": {items: []}, "transcript-materials": {items: [], nextOffset: null},
    mods: {mods: []}, "mods/pipeline": {nodes: [], dependencies: {}, revision: "test"}};
  await page.route("**/*", async route => {
    const request = route.request();
    const {pathname, origin} = new URL(request.url());
    if (origin !== "http://audition.test") return route.abort();
    if (request.method() !== "GET") writes.push(pathname);
    if (pathname.startsWith("/api/")) return route.fulfill({json: responses[pathname.slice(5)] ?? {}});
    if (pathname.startsWith("/media/")) return route.fulfill({body: wav(), contentType: "audio/wav"});
    const file = pathname === "/" ? "index.html" : pathname.slice(1);
    const types = {".js": "text/javascript", ".css": "text/css", ".html": "text/html", ".svg": "image/svg+xml"};
    if (!types[extname(file)] || file.includes("..")) return route.abort();
    const body = await readFile(new URL("../web/" + file, import.meta.url));
    return route.fulfill({body, contentType: types[extname(file)]});
  });
}

test("blind selection, playback, reveal, undo and non-winning vote in Chromium",
  {skip: !process.env.VOICE_PLAYWRIGHT_MODULE}, async t => {
    const {chromium} = await import(process.env.VOICE_PLAYWRIGHT_MODULE);
    const browser = await chromium.launch({executablePath: process.env.VOICE_CHROMIUM});
    t.after(() => browser.close());
    const page = await browser.newPage({viewport: {width: 320, height: 800}});
    page.setDefaultTimeout(4500);
    const writes = [];
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    const jobs = [take(1), take(2), take(3), take(4, {text: "Другая."})];
    await fixture(page, jobs, writes);
    await page.goto("http://audition.test/?ui=ru#jobs-title");
    await page.locator("#jobs .take-play").last().click();
    const before = await page.getAttribute("#takes-audio", "src");
    await page.getByText("Сравнить последние", {exact: true}).click();
    const dialog = page.locator("#take-audition");
    const tracks = dialog.locator(".dub-comparison-tracks button");
    assert.deepEqual(await tracks.allTextContents(), ["Исходник", "A", "B", "C"]);
    assert.doesNotMatch(await dialog.ariaSnapshot(), /private-/);
    assert(await dialog.evaluate(item => item.scrollWidth <= item.clientWidth + 1));
    await dialog.locator('input[type="checkbox"]:not(.listen-match)').check();
    await tracks.nth(2).click();
    await page.waitForFunction(() => {
      const audio = document.querySelector("#take-audition audio");
      return audio.loop && !audio.paused && audio.currentTime > 0;
    });
    const candidate = await dialog.locator("audio").getAttribute("src");
    await dialog.locator("select").selectOption({label: "B"});
    await dialog.getByText("Показать версии").click();
    assert.match(await dialog.innerText(), /private-/);
    await dialog.getByText("Открыть B в плеере").click();
    assert.equal(await page.getAttribute("#takes-audio", "src"), candidate);
    await page.getByText("Вернуть прежний выбор").click();
    assert.equal(await page.getAttribute("#takes-audio", "src"), before);
    await page.getByText("Сравнить последние", {exact: true}).click();
    await tracks.nth(2).click();
    assert.equal(await dialog.locator("audio").getAttribute("src"), candidate);
    await page.keyboard.press("Escape");
    await dialog.waitFor({state: "detached"});
    await page.click("#takes-select-mode");
    const boxes = page.locator("#jobs .take-select");
    await boxes.first().check();
    await boxes.last().check();
    const manual = page.locator("#takes-batch").getByText("Сравнить вслепую");
    assert(await manual.isDisabled());
    assert(await page.isEnabled("#takes-delete"));
    await boxes.last().uncheck();
    await boxes.nth(1).check();
    await manual.click();
    assert.equal(await tracks.count(), 3);
    await dialog.locator("select").selectOption({label: "Ни один"});
    await dialog.getByText("Показать версии").click();
    assert.equal(await dialog.getByText(/в плеере/).count(), 0);
    await dialog.getByText("Закрыть").click();
    assert.equal(await page.getAttribute("#takes-audio", "src"), before);
    await manual.click();
    // Simulate a scope change delivered while the modal owns keyboard focus.
    await page.locator("#jobs-profile-filter").evaluate(filter => {
      filter.value = "loose";
      filter.dispatchEvent(new Event("change"));
    });
    await dialog.waitFor({state: "detached"});
    assert.match(await page.innerText("#takes-feedback"), /Сравнение закрыто/);
    assert.deepEqual(errors, []);
    assert.deepEqual(writes, ["/api/listening-history", "/api/listening-history"]);
  });
