/** Run the real synthesis workspace against isolated data, without any local profile or engine. */
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {extname, join} from "node:path";

const {chromium} = await import(process.env.VOICE_PLAYWRIGHT_MODULE || "playwright");
const browser = await chromium.launch({executablePath: process.env.VOICE_CHROMIUM || undefined});
const origin = "http://studio-tts.test";
const types = {".js": "text/javascript", ".css": "text/css", ".html": "text/html", ".svg": "image/svg+xml"};
const fixtures = {
  state: {
    engines: {external: {name: "Local TTS API", ready: true, automatic: false}},
    profiles: [], jobs: [], recordings: [], checkpoints: [], heldOut: [], examples: [], trainers: [], testText: "Привет.",
  },
  "external-tts-catalog": {
    models: [{id: "model-1", name: "Model", instruct_vocabulary: "tags", effective_device: "cpu"}],
    voices: [{id: "voice-1", name: "Alex", language: "ru", type: "profile"}],
  },
  "pronunciation-preview": {matches: 1, spokenText: "эй пи ай"},
  "transcript-materials": {items: [], nextOffset: null},
  mods: {mods: []},
  "mods/pipeline": {nodes: [], dependencies: {}, revision: "test"},
};

try {
  for (const [locale, width] of [["ru", 1080], ["en", 360]]) {
    const page = await browser.newPage({viewport: {width, height: 900}});
    page.setDefaultTimeout(5000);
    const errors = [];
    const calls = [];
    const jobs = [];
    let engines = fixtures.state.engines;
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", async route => {
      const {pathname, origin: source} = new URL(route.request().url());
      if (source !== origin) return route.abort();
      if (pathname.startsWith("/api/")) {
        const key = pathname.slice(5);
        calls.push(key);
        if (key === "synthesize") {
          const {externalTts, text} = route.request().postDataJSON();
          jobs.push({externalTts, text, spokenText: "эй пи ай", id: "00000000000000000000000000000001", kind: "synthesis",
            comparison_id: "archived", seed: null, model: "external", status: "done", seconds: 1.1});
          return route.fulfill({json: {ids: [jobs.at(-1).id]}});
        }
        if (key === "state") return route.fulfill({json: {...fixtures.state, engines, jobs}});
        return route.fulfill({json: fixtures[key] ?? {}});
      }
      const file = pathname === "/" ? "index.html" : pathname.slice(1);
      assert(!file.includes(".."));
      try {
        const body = await readFile(join(process.cwd(), "web", file));
        return route.fulfill({body, contentType: types[extname(file)] ?? "application/octet-stream"});
      } catch {
        return route.fulfill({status: 404, body: ""});
      }
    });
    await page.goto(origin + "/?ui=" + locale + "#compare-title");
    const summary = page.locator("summary:has(#external-tts-active)");
    await summary.click();
    assert.equal((await summary.innerText()).trim(), locale === "ru" ? "Локальный TTS API" : "Local TTS API");
    assert.equal(await page.inputValue("#external-tts-mode"), "local");
    assert(await page.isDisabled("#synthesize"));
    assert(!calls.includes("external-tts-catalog"));
    await page.click("#external-tts-discover");
    await page.locator("#external-tts-voices option").waitFor({state: "attached"});
    await page.selectOption("#external-tts-mode", "external");
    await page.fill("#external-tts-voice", "voice-1");
    await page.fill("#external-tts-model", "model-1");
    assert.match(await page.innerText("#external-tts-model-hint"), /Model.*cpu/);
    assert.match(await page.innerText("#external-tts-voice-hint"), /Alex.*ru/);
    assert.match(await page.innerText("#external-tts-instruction-hint"), locale === "ru" ? /теги/ : /tags/);
    await page.fill("#external-tts-instructions", "спокойно");
    assert.equal(await page.inputValue("#external-tts-speed"), "1");
    await page.fill("#external-tts-speed", "4.2");
    assert(await page.isDisabled("#synthesize"));
    await page.fill("#external-tts-speed", "1.15");
    assert(await page.isEnabled("#synthesize"));
    assert(await page.isEnabled("#try-pauses"));
    assert(await page.isEnabled("#try-tone"));
    assert(await page.isHidden("#synthesis-local-profile"));
    await page.click(".prosody-panel > summary");
    await page.check("#try-pauses");
    await page.selectOption("#try-tone", "question");
    assert(await page.locator("#external-tts-settings").evaluate(node => node.scrollWidth <= node.clientWidth + 1));
    await page.fill("#test-text", "API");
    await page.click("#pronunciation-options > summary");
    assert(!(await page.isChecked("#pronunciation-enabled")));
    await page.fill("#pronunciation-rules", "API");
    assert(await page.isEnabled("#synthesize"));
    await page.check("#pronunciation-enabled");
    assert(await page.isDisabled("#synthesize"));
    await page.fill("#pronunciation-rules", "API = эй пи ай");
    const preview = page.waitForRequest(request => request.url().includes("/api/pronunciation-preview?"));
    await page.click("#pronunciation-preview");
    const pronunciation = [{from: "API", to: "эй пи ай"}];
    assert.deepEqual((await preview).postDataJSON(), {text: "API", pronunciation});
    await page.waitForSelector("#pronunciation-output");
    assert.equal(await page.innerText("#pronunciation-output"), "эй пи ай");
    const submitted = page.waitForRequest(request => request.url().includes("/api/synthesize?"));
    await page.click("#synthesize");
    const payload = (await submitted).postDataJSON();
    assert.deepEqual(payload.models, ["external"]);
    assert.equal(payload.text, "API");
    assert.deepEqual(payload.pronunciation, pronunciation);
    assert.deepEqual(payload.refs, []);
    assert.equal(payload.profile, 0);
    assert.deepEqual(payload.prosody, {tone: "question", pauses: true, sequence: false, stress: false});
    assert.deepEqual(payload.externalTts, {model: "model-1", voice: "voice-1", speed: 1.15, instructions: "спокойно"});
    await page.waitForSelector("#trial-panel .trial-take");
    assert.equal(new URL(page.url()).hash, "#compare-title");
    await page.click('[data-workspace-link="results"]');
    await page.click("#jobs .take-details-toggle");
    const details = await page.innerText("#jobs .take-details-body");
    assert(details.includes(locale === "ru" ? "Темп ×1,15" : "Speed ×1.15"));
    assert(!details.includes("Seed"));
    assert(details.includes("эй пи ай"));
    await page.goto(origin + "/?ui=" + locale + "#compare-title");
    // Reopen an archived take after removing the local server configuration.
    engines = {qwen: {name: "Qwen", ready: true}};
    calls.length = 0;
    await page.reload();
    await page.waitForSelector("#engines .engine");
    assert(await page.isHidden("#external-tts-source"));
    assert(await page.isHidden("#external-tts-options"));
    // This fixture has no local recordings. The merged flow offers a first
    // recording instead of a disabled profile selector after the API is removed.
    assert.equal(await page.inputValue("#external-tts-mode"), "local");
    assert(await page.isVisible("#synthesis-record-link"));
    assert(await page.isVisible("#synthesis-local-models"));
    assert(await page.isHidden("#synthesis-local-profile"));
    assert((await page.innerText("#jobs")).includes("voice-1"));
    assert(!calls.includes("external-tts-catalog"));
    await page.click("#pronunciation-options > summary");
    assert(!(await page.isChecked("#pronunciation-enabled")));
    assert.equal(await page.inputValue("#pronunciation-rules"), "API = эй пи ай");
    // Exercise the real video-dub editor on a detached panel without exporting an archive.
    const dub = await page.evaluate(async () => {
      const {mountVideoDub} = await import("/video-dub.js");
      const {mountPronunciation} = await import("/pronunciation.js");
      const dictionary = mountPronunciation(id => document.getElementById(id).cloneNode(true), null, () => {});
      dictionary.setScope("ru", false);
      const root = document.getElementById("media-dub").cloneNode(true);
      const find = id => id === "media-dub" ? root : root.querySelector("#" + id);
      const submissions = [];
      const panel = mountVideoDub(find, async (path, file) => {
        if (path === "video-dub") {
          const bytes = await file.arrayBuffer();
          const size = new DataView(bytes).getUint32(0);
          submissions.push(JSON.parse(new TextDecoder().decode(bytes.slice(4, size + 4))));
        }
        throw new Error("No archive requested in test");
      }, dictionary);
      panel.setData(new Blob(["fixture"]), {language: "ru", segments: [{startMs: 0, endMs: 1000, text: "API"}]});
      const initiallyHidden = find("media-dub-dictionary-field").hidden;
      find("media-dub-language").value = "ru";
      find("media-dub-language").onchange();
      const available = !find("media-dub-dictionary-field").hidden;
      await find("media-dub-submit").onclick();
      find("media-dub-dictionary").checked = true;
      root.querySelector(".media-dub-spoken textarea").value = "ручной текст";
      await find("media-dub-submit").onclick();
      return {initiallyHidden, available, submissions};
    });
    assert(dub.initiallyHidden && dub.available);
    assert(!Object.hasOwn(dub.submissions[0], "pronunciation"));
    assert.deepEqual(dub.submissions[1].pronunciation, pronunciation);
    assert.equal(dub.submissions[1].cues[0].spokenText, "ручной текст");
    assert.deepEqual(errors, []);
    console.log("External synthesis UI passed", locale, width);
    await page.close();
  }
} finally {
  await browser.close();
}
