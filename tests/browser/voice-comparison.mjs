/** Exercise the real Studio UI against local synthetic data only. No server or weights required. */
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {extname, join} from "node:path";

const {chromium} = await import(process.env.VOICE_PLAYWRIGHT_MODULE || "playwright");
const origin = "http://studio-compare.test";
const types = {".js": "text/javascript", ".css": "text/css", ".html": "text/html", ".svg": "image/svg+xml"};
const draft = "Please keep this sentence. And this one too.";
const id = code => code.repeat(32);

/** One second of silent mono audio, independent of host recording hardware. */
function sample() {
  const wav = Buffer.alloc(44 + 48000);
  wav.write("RIFF");
  wav.writeUInt32LE(wav.length - 8, 4);
  wav.write("WAVEfmt ", 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(24000, 24);
  wav.writeUInt32LE(48000, 28);
  wav.writeUInt16LE(2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write("data", 36);
  wav.writeUInt32LE(48000, 40);
  return wav;
}

/** Serve only local assets, recording one take and one run per isolated browser context. */
async function installFixture(page) {
  const data = {
    engines: {f5: {name: "F5", ready: true}, fish: {name: "Fish", ready: true}},
    profiles: [], recordings: [], jobs: [], checkpoints: [], heldOut: [], examples: [], trainers: [],
    testText: "Default text.", demo: true, voiceCatalog: [],
  };
  const wav = sample();
  await page.route("**/*", async route => {
    const url = new URL(route.request().url());
    if (url.origin !== origin) return route.abort();
    const path = url.pathname;
    if (path.startsWith("/media/")) return route.fulfill({body: wav, contentType: "audio/wav"});
    if (path === "/api/state") return route.fulfill({json: data});
    if (path === "/api/record") {
      const evaluation = url.searchParams.get("evaluation") === "1";
      const recordingId = id(evaluation ? "d" : "c");
      data.recordings.push({id: recordingId, text: "Recorded words.", seconds: 1, evaluation_only: evaluation});
      return route.fulfill({json: {id: recordingId}});
    }
    if (path === "/api/synthesize") {
      const {text, models} = route.request().postDataJSON();
      data.jobs = models.map((model, index) => ({model, id: id(index ? "b" : "a"),
        text, profile: 0, status: "done", kind: "synthesis", seconds: 1}));
      return route.fulfill({json: {ids: data.jobs.map(job => job.id)}});
    }
    if (path === "/api/mods/models") return route.fulfill({json: {providers: []}});
    if (path.startsWith("/api/")) return route.fulfill({json: {}});
    const file = path === "/" ? "index.html" : path.slice(1);
    assert(!file.includes(".."));
    try {
      const body = await readFile(join(process.cwd(), "web", file));
      return route.fulfill({body, contentType: types[extname(file)] ?? "application/octet-stream"});
    } catch {
      return route.fulfill({status: 404, body: ""});
    }
  });
}

/** Both kinds of recording must return to the same editable text. */
async function saveFromDraft(page, evaluation) {
  await page.click("#synthesis-record-link");
  await page.setInputFiles("#upload", {name: "sample.wav", mimeType: "audio/wav", buffer: sample()});
  await page.fill("#transcript", "Recorded words.");
  if (evaluation) await page.check("#evaluation-only");
  await page.check("#consent");
  await page.click("#save-recording");
  await page.waitForSelector("#use-saved-take:enabled");
  assert.equal(await page.inputValue("#test-text"), draft);
  await page.click("#use-saved-take");
  assert.equal(await page.inputValue("#test-text"), draft);
  assert(await page.isEditable("#test-text"));
}

/** A held-out take cannot be a voice sample. Only a regular recording should enable synthesis. */
async function firstRun(page) {
  await page.goto(origin + "/?lang=en#compare-title");
  await page.locator("#test-text").fill(draft);
  await saveFromDraft(page, true);
  assert(await page.isVisible("#synthesis-start"));
  assert(await page.isDisabled("#synthesize"));
  await saveFromDraft(page, false);
  await page.check("#synthesis-compare");
  await page.check('#engines input[value="fish"]');
  const pending = page.waitForRequest(req => req.url().includes("/api/synthesize?"));
  await page.click("#synthesis-preview");
  const request = (await pending).postDataJSON();
  assert.equal(request.text, "Please keep this sentence.");
  assert.deepEqual(request.refs, [id("c")]);
  assert.deepEqual(request.models, ["f5", "fish"]);
  await page.waitForSelector(".trial-use");
}

/** Manual selection supersedes a winner, while the opened comparison survives navigation. */
async function returnToRun(page) {
  // Start from an independent link, not from the stored run in the first test.
  await page.evaluate(() => sessionStorage.clear());
  await page.goto(origin + "/?lang=en&takes=" + id("a") + "," + id("b") + "#compare-title");
  await page.waitForSelector(".trial-use");
  const select = page.locator(".trial-use").first();
  await select.click();
  assert.equal(await page.locator(".is-winner").count(), 1);
  await page.check('#engines input[value="fish"]');
  assert.equal(await page.innerText("#trial-feedback"), "");
  assert.equal(await page.locator(".is-winner").count(), 0);
  await page.click('[data-workspace-link="results"]');
  await page.click('[data-workspace-link="synthesis"]');
  assert(!new URL(page.url()).searchParams.has("takes"));
  await page.reload();
  await page.waitForSelector(".trial-use");
  assert.equal(await page.locator(".trial-take").count(), 2);
  assert.equal(await page.evaluate(() => JSON.stringify(sessionStorage).includes("Please keep")), false);
}

/** A delayed process response must not be orphaned by a new synthesis run. */
async function waitForCopy(page) {
  let finish;
  const held = new Promise(resolve => { finish = resolve; });
  await page.route("**/api/process?*", async route => {
    await held;
    await route.fulfill({body: sample(), contentType: "audio/wav", headers: {
      "X-Voice-Processing": JSON.stringify({gains: [0, 0, 0], gain: 0, denoise: "none"}),
    }});
  });
  await page.locator(".trial-process").first().click();
  const request = page.waitForRequest(req => req.url().includes("/api/process?"));
  await page.click("#eq-apply");
  await request;
  try {
    assert(await page.isDisabled("#synthesize"));
    assert(await page.isDisabled("#synthesis-preview"));
  } finally {
    finish();
  }
  await page.waitForSelector("#eq-download[href]");
}

/** When submission starts first, even a refreshed EQ panel stays locked until the response. */
async function waitForSubmission(page) {
  let finish;
  const held = new Promise(resolve => { finish = resolve; });
  await page.route("**/api/synthesize?*", async route => {
    await held;
    await route.fulfill({status: 503, json: {error: "Temporary test failure"}});
  }, {times: 1});
  await page.waitForSelector("#eq-auto:enabled");
  const request = page.waitForRequest("**/api/synthesize?*");
  await page.click("#synthesize");
  await request;
  try {
    await page.dispatchEvent("#eq-reference", "change");
    assert(await page.isDisabled("#eq-apply"));
    assert(await page.isDisabled("#eq-auto"));
  } finally {
    finish();
  }
  // A rejected submission keeps the old deck available, including its last processed copy.
  await page.waitForSelector("#eq-auto:enabled");
  assert(await page.isEnabled("#eq-apply"));
  assert(await page.isVisible("#eq-download[href]"));
}

const browser = await chromium.launch({executablePath: process.env.VOICE_CHROMIUM || undefined});
try {
  const page = await browser.newPage({viewport: {width: 1366, height: 900}});
  page.setDefaultTimeout(7000);
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  await installFixture(page);
  await firstRun(page);
  await waitForCopy(page);
  await page.waitForSelector("#synthesis-preview:enabled");
  await waitForSubmission(page);
  await returnToRun(page);
  assert.deepEqual(errors, []);
  console.log("Held-out and regular recording, EQ interlocks, manual selection and comparison reload passed");
} finally {
  await browser.close();
}
