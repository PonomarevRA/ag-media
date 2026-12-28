import test from "node:test";
import assert from "node:assert/strict";
import {mountTrialCatalog, synthesisEngines} from "../web/synthesis-setup.js";
import {mountModelCatalog} from "../web/studio-model-catalog.js";

const engine = {name: "F5", ready: true};
const state = {language: "ru", data: {engines: {f5: engine}}};
const model = {id: "builtin.f5", name: "F5", capability: "synthesis.tts", origin: "builtin", group: "tts",
  enabled: true, compatible: true, installed: true, languages: ["ru"], sizeBytes: 1048576};

/**
 * Supply the DOM methods used by the real catalog controls.
 * @param t Node test context for restoring globals after each case.
 * @returns A lookup function for controls and a factory for standalone cards.
 */
function controls(t) {
  const previous = {window: globalThis.window, document: globalThis.document, Option: globalThis.Option};
  t.after(() => {
    for (const [key, value] of Object.entries(previous)) {
      if (value === undefined) delete globalThis[key];
      else globalThis[key] = value;
    }
  });
  class Control extends EventTarget {
    children = [];
    dataset = {};
    value = "";
    append(...nodes) { this.children.push(...nodes); }
    replaceChildren() { this.children = []; }
    querySelectorAll() { return []; }
    add() {}
    setAttribute() {}
    closest() { return this; }
  }
  const create = () => new Control();
  globalThis.window = new EventTarget();
  globalThis.document = {createElement: create};
  globalThis.Option = class {};
  const nodes = new Map();
  const find = id => {
    if (!nodes.has(id)) nodes.set(id, create());
    return nodes.get(id);
  };
  find("language").value = "ru";
  find("catalog-filters").elements = {task: create(), language: create()};
  find("catalog-import").elements = {source: create()};
  return {find, create};
}

test("one read per inventory, superseded languages and failures cannot redraw a trial", async t => {
  const {find, create} = controls(t);
  const reads = [];
  const updates = [];
  const request = (path, data, {signal}) => new Promise((resolve, reject) => {
    reads.push({path, data, signal, resolve, reject});
  });
  const trial = mountTrialCatalog(find, request, () => updates.push("render"), message => updates.push(message));
  const old = trial.sync(state);
  assert.equal(trial.sync(state), old);
  assert.equal(reads.length, 1);
  assert.equal(reads[0].path, "mods/models");
  assert.deepEqual(reads[0].data, {task: "tts", language: "ru"});
  const current = trial.sync({...state, language: "en"});
  assert.equal(reads[0].signal.aborted, true);
  reads[1].resolve({providers: [model, {...model, capability: "speech.asr", installed: false}]});
  await current;
  reads[0].resolve({providers: []});
  await old;
  await trial.sync({...state, language: "en"});
  assert.equal(reads.length, 2);
  const row = synthesisEngines(state.data.engines)[0];
  const card = create();
  trial.decorate(card, row);
  assert.deepEqual(card.children[0].children.map(node => node.textContent),
    ["Установлена · Совместима", "На диске · 1 МиБ"]);
  const meta = card.children[0];
  meta.remove = () => card.replaceChildren();
  find("engines").querySelectorAll = selector => selector === ".trial-model-meta" ? card.children : [];
  trial.invalidate();
  assert.equal(card.children.length, 0);
  const empty = create();
  trial.decorate(empty, row);
  assert.deepEqual(empty.children, []);
  const next = trial.sync(state);
  trial.invalidate();
  reads[2].reject(new Error("obsolete"));
  await next;
  const failed = trial.sync(state);
  reads[3].reject(new Error("offline"));
  await failed;
  await trial.sync(state);
  assert.equal(reads.length, 4);
  assert.deepEqual(updates, ["render", "offline"]);
});

test("use actual provider measurements and open its settings without changing them", async t => {
  const {find, create} = controls(t);
  const weightPlan = {mode: "staged", minimumMiB: 54, budgetMiB: 64, retainedLayers: 1, totalLayers: 8};
  const reads = [];
  const trial = mountTrialCatalog(find, async path => {
    reads.push(path);
    return {providers: [{...model, weightPlan, sizeBytes: 140 * 1048576}]};
  }, () => {}, assert.fail);
  const engines = {qwen: {...engine, actualProvider: model.id}};
  await trial.sync({language: "ru", data: {engines}});
  const card = create();
  trial.decorate(card, synthesisEngines(engines)[0]);
  const [notice, meta] = card.children;
  assert.match(meta.children.at(-1).textContent, /1 из 8.*64 МиБ, минимум 54 МиБ/);
  assert.equal(notice.className, "trial-model-override");
  const link = notice.children.at(-1);
  assert.equal(link.href, "/settings#mods-providers");
  let opened = false;
  window.addEventListener("ag-trial-providers", () => { opened = true; });
  link.dispatchEvent(new Event("click"));
  assert.equal(opened, true);
  assert.equal(find("mods-providers").open, true);
  assert.deepEqual(reads, ["mods/models"]);
});

test("the trial action only emits an engine ID, while the separate global action remains versioned", async t => {
  const {find} = controls(t);
  const changes = [];
  const selected = [];
  window.addEventListener("ag-trial-model", event => selected.push(event.detail));
  const providers = [
    {...model, modelId: "fast", choices: [{name: "Fast", id: "fast"}, {name: "Full", id: "full"}]},
    {...model, id: "builtin.user", origin: "user"},
    {...model, id: "builtin.hidden", synthesis: {state: "requires_mode", slots: []}},
    {...model, id: "builtin.routed", synthesis: {state: "ready", slots: ["other"]}},
    {...model, id: "builtin.missing", installed: false},
    {...model, id: "builtin.foreign", languages: ["en"]},
    {...model, id: "builtin.disabled", enabled: false},
    {...model, id: "builtin.incompatible", compatible: false},
    {...model, id: "builtin.blocked", weightPlan: {mode: "blocked", minimumMiB: 42, budgetMiB: 8}},
    {...model, id: "builtin.helper", capability: "synthesis.accent-resource"},
  ];
  const report = {providers, revision: 17, selections: {}};
  const catalog = mountModelCatalog(find, async () => report, (...args) => changes.push(args), assert.fail);
  await catalog.refresh();
  const rows = () => find("catalog-groups").children[0].children.filter(node => node.className === "catalog-row");
  const buttons = () => rows().flatMap(row => row.children).filter(node => node.dataset.trialModel);
  assert.deepEqual(buttons().map(node => node.dataset.trialModel), ["f5"]);
  const variant = rows()[0].children[1];
  variant.value = "full";
  variant.dispatchEvent(new Event("change"));
  assert.equal(buttons()[0].disabled, true);
  variant.value = "fast";
  variant.dispatchEvent(new Event("change"));
  assert.equal(buttons()[0].disabled, false);
  buttons()[0].dispatchEvent(new Event("click"));
  assert.deepEqual(selected, [{id: "f5"}]);
  assert.deepEqual(changes, []);
  const persistent = rows()[0].children.at(-1);
  assert.equal(persistent.textContent, "Для всех запусков");
  persistent.dispatchEvent(new Event("click"));
  assert.deepEqual(changes, [["select", {id: model.id, capability: model.capability, expectedRevision: 17, modelId: "fast"}]]);
  report.selections["synthesis.tts"] = "unlisted.mod";
  await catalog.refresh();
  assert.deepEqual(buttons(), []);
});

test("live weight plans refresh without redrawing the model selection", async t => {
  const {find, create} = controls(t);
  let now = 0;
  t.mock.method(Date, "now", () => now);
  let reads = 0;
  let renders = 0;
  const trial = mountTrialCatalog(find, async () => {
    const budget = ++reads === 1 ? 2000 : 512;
    if (reads === 2) {
      const weightPlan = {budgetSource: "live", mode: "blocked", reason: "budget_unavailable"};
      return {providers: [{...model, weightPlan}]};
    }
    const weightPlan = {mode: budget >= 1628 ? "full" : "blocked", fullMiB: 1628, minimumMiB: 1628,
      budgetMiB: budget, availableMiB: budget + 1024, reserveMiB: 1024};
    return {providers: [{...model, weightPlan}]};
  }, () => renders++, assert.fail);
  await trial.sync(state);
  const card = create();
  trial.decorate(card, synthesisEngines(state.data.engines)[0]);
  const meta = card.children[0];
  const plan = meta.children.at(-1);
  meta.querySelector = () => plan;
  find("engines").querySelectorAll = () => [meta];
  assert.match(plan.textContent, /Полная загрузка/);
  now = 29999;
  await trial.sync(state);
  assert.equal(reads, 1);
  now++;
  await trial.sync(state);
  assert.equal(reads, 2);
  assert.equal(renders, 1);
  assert.match(plan.textContent, /Не удалось проверить доступную память/);
  now += 30000;
  await trial.sync(state);
  assert.equal(reads, 3);
  assert.equal(renders, 1);
  assert.match(plan.textContent, /Недостаточно памяти.*512 МиБ/);
});
