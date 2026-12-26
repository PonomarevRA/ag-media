import test from "node:test";
import assert from "node:assert/strict";
import {mountStudioMods} from "../web/studio-mods.js";
import {mountModelInstall} from "../web/studio-model-install.js";

/** Only implement controls used by the empty catalog and installer. */
function controls(t) {
  const prior = {document: globalThis.document, Option: globalThis.Option};
  t.after(() => {
    for (const [key, value] of Object.entries(prior)) {
      if (value === undefined) delete globalThis[key];
      else globalThis[key] = value;
    }
  });
  const create = () => ({
    dataset: {}, value: "", children: [], add() {}, setAttribute() {}, removeAttribute() {},
    contains: () => false, querySelectorAll: () => [],
    append(...items) { this.children.push(...items); },
    replaceChildren() { this.children = []; },
    addEventListener(name, callback) { this[name] = callback; },
  });
  globalThis.document = {createElement: create};
  globalThis.Option = class {};
  const elements = new Map();
  function find(id) {
    if (!elements.has(id)) elements.set(id, create());
    return elements.get(id);
  }
  find("catalog-filters").elements = {task: create(), language: create(), memoryMiB: create()};
  find("catalog-import").elements = {source: create()};
  return find;
}

/** Hold catalog responses so the order of browser events is deterministic. */
function pendingCatalog(t) {
  const find = controls(t);
  const responses = [];
  let reads = 0;
  let revision = 1;
  function request(route) {
    if (route === "mods") {
      reads++;
      return Promise.resolve({mods: [], revision});
    }
    assert.equal(route, "mods/models");
    return new Promise((resolve, reject) => responses.push({resolve, reject}));
  }
  const mods = mountStudioMods(find, request);
  const form = find("catalog-filters");
  function submit(task) {
    form.elements.task.value = task;
    form.submit({preventDefault() {}});
  }
  return {find, mods, responses, submit, reads: () => reads, advance: () => revision++};
}

const tick = () => new Promise(resolve => setImmediate(resolve));

test("repeated opens and identical filters share outstanding reads only", async t => {
  const {mods, responses, submit, reads} = pendingCatalog(t);
  const opens = Array.from({length: 20}, () => mods.open());
  await tick();
  assert.equal(reads(), 1);
  assert.equal(responses.length, 1);
  responses[0].resolve({providers: []});
  await Promise.all(opens);
  for (let i = 0; i < 20; i++) submit("asr");
  await tick();
  assert.equal(responses.length, 2);
  responses[1].reject(new Error("offline"));
  await tick();
  submit("asr");
  await tick();
  assert.equal(responses.length, 3);
  responses[2].resolve({providers: []});
  await tick();
});

test("changes of filters, revision and installation supersede stale reads", async t => {
  const {find, mods, responses, submit, advance} = pendingCatalog(t);
  submit("asr");
  submit("tts");
  await tick();
  advance();
  const open = mods.open();
  await tick();
  const reload = mods.open({force: true});
  const reopen = mods.open();
  await tick();
  assert.equal(responses.length, 4);
  responses[3].reject(new Error("latest"));
  await Promise.all([reload, reopen]);
  for (const item of responses.slice(0, 3)) item.resolve({providers: []});
  await open;
  assert.equal(find("catalog-status").textContent, "latest");
});

test("post-install refresh keeps an overlapping operation's error visible", async t => {
  const find = controls(t);
  let fail;
  const mods = mountStudioMods(find, route => {
    if (route === "mods/rescan") return new Promise((resolve, reject) => { fail = reject; });
    if (route === "mods") return Promise.resolve({mods: [], revision: 1});
    return Promise.resolve({providers: []});
  });
  const rescan = find("mods-rescan").click();
  await mods.open({force: true});
  fail(new Error("rescan failed"));
  await rescan;
  assert.equal(find("mods-status").textContent, "rescan failed");
});

test("a failed rescan restores the post-install read it interrupted", async t => {
  const find = controls(t);
  let release;
  let inventories = 0;
  const mods = mountStudioMods(find, async route => {
    if (route === "mods/rescan") throw new Error("rescan failed");
    if (route === "mods" && !release) return new Promise(resolve => { release = resolve; });
    if (route === "mods") return {mods: [], revision: 1};
    inventories++;
    return {providers: []};
  });
  const reload = mods.open({force: true});
  await find("mods-rescan").click();
  release({mods: [], revision: 0});
  await reload;
  assert.equal(inventories, 1);
  assert.equal(find("mods-status").textContent, "rescan failed");
});

test("failed post-install mod list cannot revive a stale inventory", async t => {
  const find = controls(t);
  let finish;
  let calls = 0;
  const mods = mountStudioMods(find, async route => {
    if (route === "mods") throw new Error("list failed");
    if (++calls === 1) return new Promise(resolve => { finish = resolve; });
    throw new Error("fresh inventory failed");
  });
  find("catalog-filters").submit({preventDefault() {}});
  await mods.open({force: true});
  finish({providers: []});
  await tick();
  assert.equal(find("mods-status").textContent, "list failed");
  assert.equal(find("catalog-status").textContent, "fresh inventory failed");
});

test("installer reports the completed group once and never refreshes for failed installs", async t => {
  const find = controls(t);
  let completions = 0;
  let report = {active: "qwen", items: []};
  const installer = mountModelInstall(find, async () => report, () => completions++);
  for (const error of ["failed", null]) {
    report = {active: "qwen", items: []};
    await installer.open();
    report = {active: null, items: [{id: "qwen", ready: !error, error}]};
    await installer.open();
    await installer.open();
    assert.equal(completions, error ? 0 : 1);
  }
  const qwen = find("model-install-list").children.find(row => row.children[0].children[2].id === "model-install-qwen");
  report = {active: null, items: [{id: "qwen", ready: false, supported: true}]};
  await installer.open();
  report = {active: null, items: [{id: "qwen", ready: true}]};
  await qwen.children[1].click();
  assert.equal(completions, 2);
});

test("voice pack shows cumulative bytes and can pause or resume without losing selection", async t => {
  const find = controls(t);
  const actions = [];
  const row = {id: "omnivoice", supported: true, ready: false, stage: "transfer",
    artifact: "omnivoice/model.safetensors", received: 524288, total: 2097152};
  const installer = mountModelInstall(find, async (_route, action) => {
    if (!action) return {active: row.id, items: [row]};
    actions.push(action);
    return {active: null, items: [{...row, paused: true, error: "paused"}]};
  }, () => assert.fail("Pausing is not a successful installation"));
  await installer.open();
  const item = find("model-install-list").children.find(r => r.children[0].children[2].id === "model-install-omnivoice");
  const [, , status, progress] = item.children[0].children;
  assert.match(status.textContent, /0.5 \/ 2.0 .*25%/);
  assert.equal(progress.max, row.total);
  assert.equal(progress.value, row.received);
  assert.equal(item.children[1].disabled, false);
  await item.children[1].click();
  assert.equal(progress.hidden, true);
  await item.children[1].click();
  assert.deepEqual(actions, [{id: row.id, cancel: true}, {id: row.id}]);
});
