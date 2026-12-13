import assert from "node:assert/strict";
import test from "node:test";
import {mountPronunciation, parsePronunciation} from "../web/pronunciation.js";

/** Mount the dictionary independently of any TTS provider. */
function controls(request) {
  const fields = {};
  function find(id) {
    return fields[id] ??= {value: "", setAttribute(name, value) { this[name] = value; }};
  }
  find("test-text").value = "API";
  const panel = mountPronunciation(find, request, () => panel.sync(false));
  panel.setScope("ru", false);
  panel.sync(false);
  return {find, panel};
}

test("line parsing allows 50 rules, Unicode words and ignores whitespace", () => {
  assert.deepEqual(parsePronunciation("\n  API  = эй пи ай \r\n\n"), [{from: "API", to: "эй пи ай"}]);
  const lines = Array.from({length: 50}, (_, i) => i + "= test").join("\n");
  assert.equal(parsePronunciation(lines).length, 50);
  assert.throws(() => parsePronunciation(lines + "\nextra = hello"));
  assert.doesNotThrow(() => parsePronunciation("🎵".repeat(64) + "=" + "а".repeat(100)));
  for (const bad of ["API", "=b", "a= ", "a".repeat(65) + "=b", "a=" + "b".repeat(101)]) {
    assert.throws(() => parsePronunciation(bad));
  }
});

test("dictionary drafts are isolated by speech language and demo, with no automatic activation", t => {
  const saved = new Map();
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true, value: {getItem: key => saved.get(key), setItem: (key, value) => saved.set(key, value)},
  });
  t.after(() => { delete globalThis.localStorage; });
  const {find, panel} = controls();
  const editor = find("pronunciation-rules");
  editor.value = "API = эй пи ай";
  editor.oninput();
  assert.deepEqual([...saved.values()], [editor.value]);
  assert.deepEqual(panel.selection(), {});
  find("pronunciation-enabled").checked = true;
  assert.deepEqual(panel.selection().pronunciation, [{from: "API", to: "эй пи ай"}]);
  panel.setScope("en", false);
  assert.equal(editor.value, "");
  panel.setScope("ru", true);
  assert.equal(editor.value, "");
  panel.setScope("ru", false);
  assert.equal(editor.value, "API = эй пи ай");
  assert.deepEqual(panel.selection(), {});
});

test("editing source text while a preview is pending discards the outdated server reply", async () => {
  let resolve;
  const {find, panel} = controls(() => new Promise(done => { resolve = done; }));
  find("pronunciation-rules").value = "API = эй пи ай";
  find("pronunciation-rules").oninput();
  const pending = find("pronunciation-preview").onclick();
  find("test-text").value = "another source";
  panel.sync(false);
  resolve({matches: 1, spokenText: "old"});
  await pending;
  assert.equal(find("pronunciation-output").hidden, true);
  assert.equal(find("pronunciation-preview").disabled, false);
});
