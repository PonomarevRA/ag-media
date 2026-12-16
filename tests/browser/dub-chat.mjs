/** Exercise the real header and dubbing panel using a synthetic PCM file and an isolated transport. */
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {extname, join} from "node:path";

const {chromium} = await import(process.env.VOICE_PLAYWRIGHT_MODULE || "playwright");
const origin = "http://studio-dub.test";
const types = {".js": "text/javascript", ".css": "text/css", ".html": "text/html", ".svg": "image/svg+xml"};

/** Install only the header so the rest of Studio cannot access the network or a real project. */
async function serve(route) {
  const url = new URL(route.request().url());
  if (url.origin !== origin || url.pathname.startsWith("/api/")) return route.abort();
  if (url.pathname === "/app.js") {
    return route.fulfill({contentType: types[".js"], body: `
      import {installInterfaceLocale} from "/i18n.js";
      installInterfaceLocale(document, () => Boolean(window.dirty));
    `});
  }
  const file = url.pathname === "/" ? "index.html" : url.pathname.slice(1);
  assert(!file.includes(".."));
  try {
    const body = await readFile(join(process.cwd(), "web", file));
    return route.fulfill({body, contentType: types[extname(file)] || "application/octet-stream"});
  } catch {
    return route.fulfill({status: 404, body: ""});
  }
}

/** Run in the document. Preserve the real DOM, controls, player events and binary request framing. */
async function mountPanel() {
  const {mountVideoDub} = await import("/video-dub.js");
  const find = id => document.getElementById(id);
  const panel = find("media-dub");
  const monitor = find("media-preview");
  document.body.replaceChildren(monitor, panel);
  monitor.hidden = true;
  document.body.style.cssText = "display:block;margin:0;padding:0;min-width:0";

  // Four seconds of silent PCM at 8 kHz. Both the monitor and generated take use native playback.
  const bytes = new Uint8Array(44 + 64000);
  const header = new DataView(bytes.buffer);
  for (const [offset, tag] of [[0, "RIFF"], [8, "WAVEfmt "], [36, "data"]]) {
    bytes.set(new TextEncoder().encode(tag), offset);
  }
  for (const [offset, value] of [[4, bytes.length - 8], [16, 16], [20, 65537], [24, 8000],
    [28, 16000], [32, 1048578], [40, bytes.length - 44]]) header.setUint32(offset, value, true);
  const file = new File([bytes], "fixture.wav", {type: "audio/wav"});
  monitor.src = URL.createObjectURL(file);
  const data = {
    language: "ru", speakerNames: {1: "<b>А</b>", 2: "Б"},
    segments: [
      {startMs: 1000, endMs: 2000, speakerNumber: 1, text: "Привет <img>"},
      {startMs: 2200, endMs: 3600, speakerNumber: 2, text: "Как дела?"},
    ],
  };
  const state = window.qa = {calls: []};
  const editor = mountVideoDub(find, async (path, body) => {
    if (path === "voice-catalog") return {profiles: []};
    if (path === "video-dub-text-translation") {
      if (body === undefined) return {status: "ready", provider: "fixture"};
      state.translated = body.texts;
      return {translations: ["How are you?"]};
    }
    const raw = await body.arrayBuffer();
    const length = new DataView(raw).getUint32(0);
    const payload = JSON.parse(new TextDecoder().decode(raw.slice(4, 4 + length)));
    state.calls.push({path, payload, bytes: raw.byteLength - 4 - length});
    if (path === "video-dub-preview") {
      if (state.delay) await new Promise(resolve => { state.finish = resolve; });
      return file;
    }
    if (path === "video-dub") return new Blob(["fixture"], {type: "application/zip"});
    throw new Error(path);
  });
  state.audioOnly = () => editor.setData(file, data, false);
  editor.setData(file, data);
  panel.open = true;
}

/** Cancel a guarded language change, then switch the UI without changing the project language. */
async function checkHeader(page) {
  const chooser = page.locator("#header-language select");
  await chooser.waitFor();
  const projectLanguage = await page.inputValue("#language");
  assert.equal(await chooser.inputValue(), "ru");
  assert(await chooser.getAttribute("aria-label"));
  await page.evaluate(() => { window.dirty = true; });
  await page.locator("#mcp-open").press("Tab");
  assert(await chooser.evaluate(node => node === document.activeElement));
  const dialog = page.waitForEvent("dialog");
  const key = chooser.selectOption("en");
  await (await dialog).dismiss();
  await key;
  assert.equal(await chooser.inputValue(), "ru");
  assert.equal(await page.inputValue("#interface-language"), "ru");
  await page.evaluate(() => { window.dirty = false; });
  await Promise.all([page.waitForURL(origin + "/?ui=en#compare-title"), chooser.selectOption("en")]);
  await chooser.waitFor();
  assert.equal(await page.getAttribute("html", "lang"), "en");
  assert.equal(await page.inputValue("#interface-language"), "en");
  assert.equal(await page.inputValue("#language"), projectLanguage);
  await page.goto(origin + "/");
  assert.equal(await chooser.inputValue(), "en");
}

/** Check pair alignment and reflow with real font metrics, including the expanded pronunciation controls. */
async function checkLayout(page) {
  for (const width of [1100, 320]) {
    await page.setViewportSize({width, height: 900});
    for (const scale of [100, 200]) {
      const bounds = await page.evaluate(scale => {
        document.documentElement.style.fontSize = scale + "%";
        const rect = name => document.querySelector(name).getBoundingClientRect();
        const source = rect(".dub-source");
        const target = rect(".dub-target");
        const panels = document.querySelectorAll("#media-dub, .dub-dialogue, .dub-source, .dub-target");
        const overflow = [...panels].filter(node => node.scrollWidth > node.clientWidth + 1);
        return {overflow: overflow.map(node => node.className), across: target.left >= source.right,
          stacked: target.top >= source.bottom};
      }, scale);
      assert.deepEqual(bounds.overflow, [], "overflow " + width + "px at " + scale + "%");
      if (width === 1100 && scale === 100) assert(bounds.across);
      if (width === 320) assert(bounds.stacked);
    }
  }
}

/** Validate per-language drafts, single-cue generation and export from the same edited text. */
async function checkEditor(page) {
  await page.evaluate(mountPanel);
  const rows = page.locator("#media-dub-cues > li");
  const first = rows.first();
  const original = first.locator(".dub-source button");
  const edit = first.locator(".dub-edit textarea");
  const create = first.locator(".dub-line-actions > button").first();
  const listen = first.locator(".dub-target .dub-play");
  const target = page.locator("#media-dub-language");
  await page.locator("#media-dub-translate").waitFor();
  assert.equal(await rows.count(), 2);
  assert.equal(await first.locator(".dub-name").innerText(), "<b>А</b>");
  assert.equal(await first.locator(".dub-text").innerText(), "Привет <img>");
  assert.equal(await first.locator(".dub-source img, .dub-source b").count(), 0);
  assert(await listen.isHidden());
  assert.equal(await create.innerText(), "Generate");
  await create.click();
  assert(await edit.evaluate(node => node === document.activeElement));
  await edit.fill("Hello");
  await target.selectOption("ru");
  assert.equal(await edit.inputValue(), "Привет <img>");
  await edit.fill("Добрый день");
  await target.selectOption("en");
  assert.equal(await edit.inputValue(), "Hello");
  await page.click("#media-dub-translate");
  assert.deepEqual(await page.evaluate(() => window.qa.translated), ["Как дела?"]);
  assert.equal(await rows.last().locator(".dub-edit textarea").inputValue(), "How are you?");
  assert.equal(await edit.inputValue(), "Hello");
  await original.press("Enter");
  await page.waitForFunction(() => {
    const audio = document.querySelector("#media-preview");
    return !audio.paused && audio.currentTime >= 1 && audio.currentTime < 2;
  });
  assert.equal(await first.getAttribute("aria-current"), "true");
  await page.waitForFunction(() => document.querySelector("#media-preview").paused);
  assert.equal(await original.getAttribute("aria-pressed"), "false");
  assert.equal(await first.getAttribute("aria-current"), null);

  // A delayed response cannot validate a draft that was changed and then restored.
  await page.evaluate(() => { window.qa.delay = true; });
  await create.click();
  await page.waitForFunction(() => Boolean(window.qa.finish));
  assert(await target.isDisabled());
  await edit.fill("Edited");
  await edit.fill("Hello");
  await page.evaluate(() => { window.qa.delay = false; window.qa.finish(); });
  await page.waitForSelector("#media-dub-submit:enabled");
  assert(await listen.isHidden());
  assert(await first.locator(".dub-feedback").innerText());

  await edit.fill("Hello there");
  await first.locator(".media-dub-spoken summary").click();
  await first.locator(".media-dub-spoken textarea").fill("Hello, there!");
  await first.locator(".media-dub-pace input").last().fill("1.1");
  await create.click();
  await listen.waitFor();
  await listen.press("Enter");
  assert.equal(await listen.getAttribute("aria-pressed"), "true");
  await rows.last().locator(".dub-source button").click();
  assert.equal(await listen.getAttribute("aria-pressed"), "false");
  assert.equal(await rows.last().getAttribute("aria-current"), "true");
  await rows.last().locator(".dub-source button").click();
  await checkLayout(page);
  const [download] = await Promise.all([page.waitForEvent("download"), page.click("#media-dub-submit")]);
  assert.equal(download.suggestedFilename(), "english-dub.zip");
  const calls = await page.evaluate(() => window.qa.calls);
  assert.deepEqual(calls.map(c => c.path), ["video-dub-preview", "video-dub-preview", "video-dub"]);
  assert(calls.every(c => c.bytes === 64044));
  const [preview, archive] = calls.slice(1).map(c => c.payload);
  assert.equal(preview.cues.length, 1);
  assert.equal(archive.cues.length, 2);
  assert.deepEqual(preview.cues[0], archive.cues[0]);
  assert.equal(preview.cues[0].spokenText, "Hello, there!");
  assert.equal(preview.cues[0].englishText, "Hello there");
  assert.equal(preview.cues[0].tempo, 1.1);
  await edit.fill("Another draft");
  assert(await listen.isHidden());
  await target.selectOption("ru");
  assert.equal(await edit.inputValue(), "Добрый день");
  await page.evaluate(() => window.qa.audioOnly());
  assert(await page.isHidden("#media-dub-submit"));
  assert(await create.isVisible());
}

const browser = await chromium.launch({executablePath: process.env.VOICE_CHROMIUM || undefined});
try {
  const page = await browser.newPage({viewport: {width: 1100, height: 900}});
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  page.setDefaultTimeout(5000);
  await page.route("**/*", serve);
  await page.goto(origin + "/?ui=ru#compare-title");
  await checkHeader(page);
  await checkEditor(page);
  assert.deepEqual(errors, []);
  console.log("Header locale, paired dub editing, preview and export passed");
} finally {
  await browser.close();
}
