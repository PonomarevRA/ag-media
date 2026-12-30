import test from "node:test";
import assert from "node:assert/strict";
import {filterMediaMods, mediaModProviders, providerOptions} from "../web/studio-mods.js";
import {modSettingValue, readModSetting, modSettingsForm} from "../web/studio-mod-fields.js";

test("PicoDet is selectable only when installed", () => {
  const provider = {id: "builtin.picodet", enabled: true, manifest: {name: "PicoDet-M 416", availability: {ready: false}}};
  assert.equal(providerOptions([provider], "vision.objects")[0].disabled, true);
  provider.manifest.availability.ready = true;
  assert.equal(providerOptions([provider], "vision.objects")[0].disabled, false);
});

const items = [
  {id: "builtin.whisper", origin: "builtin", enabled: true,
    manifest: {name: "Whisper Small", description: "Speech recognition", capabilities: [{id: "asr.decode", kind: "provider"}]}},
  {id: "my.words", origin: "user", enabled: false,
    manifest: {name: "Словарь", capabilities: [{id: "analysis.words", kind: "stage"}]}},
  {id: "my.asr", origin: "user", enabled: true,
    manifest: {name: "Alternative ASR", capabilities: [{id: "asr.decode", kind: "provider"}]}},
  {id: "broken", origin: "user", error: "Invalid manifest"},
];

test("mod catalog search includes capability IDs and safely lists invalid metadata without mutation", () => {
  assert.deepEqual(filterMediaMods(items, "ASR.DECODE").map(item => item.id), ["builtin.whisper", "my.asr"]);
  assert.deepEqual(filterMediaMods(items, "", "user").map(item => item.id), ["my.words", "my.asr", "broken"]);
  assert.deepEqual(filterMediaMods(items, "слОВарь").map(item => item.id), ["my.words"]);
  assert.equal(items.length, 4);
});

test("variant selection distinguishes providers, retains missing choices and supports model search", () => {
  const modelChoices = {"asr.decode": {modelId: "full", choices: [
    {id: "fast", name: "Quick"}, {id: "full", name: "Accurate"}]}};
  const providers = [{...items[0], modelChoices}, {...items[2], modelChoices, enabled: false}];
  const options = providerOptions(providers, "asr.decode", "my.asr");
  assert.equal(options.length, 4);
  assert.deepEqual(options.filter(row => row.selected), [
    {id: "my.asr", modelId: "full", label: "Alternative ASR · Accurate", selected: true, disabled: true}]);
  assert.equal(filterMediaMods(providers, "accurate").length, 2);
  assert.equal(providerOptions([], "asr.decode", "gone")[0].disabled, true);
  assert.equal(providerOptions([items[0]], "asr.decode", "builtin.whisper")[0].selected, true);
});

test("provider choices do not treat additional stages as replacements", () => {
  const providers = mediaModProviders(items);
  assert.deepEqual([...providers.keys()], ["asr.decode"]);
  assert.deepEqual(providers.get("asr.decode").map(item => item.id), ["builtin.whisper", "my.asr"]);
});

test("settings preserve typed enums, zero and false while rejecting empty or nonfinite numeric input", () => {
  assert.equal(modSettingValue("0", {type: "integer"}), 0);
  assert.equal(modSettingValue(false, {type: "boolean"}), false);
  assert.equal(modSettingValue('"0"', {type: "string", enum: ["0", "1"]}), "0");
  assert.deepEqual(modSettingValue('{"rate":2}', {type: "object"}), {rate: 2});
  for (const raw of ["", "  ", "Infinity", "NaN", "1.2"]) {
    assert.throws(() => modSettingValue(raw, {type: "integer"}));
  }
});

test("omitted optional settings stay absent, while explicit zero and false are retained", () => {
  const absent = {required: false, present: false, changed: false};
  for (const [raw, type] of [["", "integer"], ["", "object"], ["", "array"], ["", "string"], [false, "boolean"]]) {
    assert.deepEqual(readModSetting(raw, {type}, absent), {include: false});
  }
  assert.deepEqual(readModSetting("0", {type: "integer"}, {...absent, changed: true}), {include: true, value: 0});
  assert.deepEqual(readModSetting(false, {type: "boolean"}, {...absent, changed: true}), {include: true, value: false});
  assert.deepEqual(readModSetting("", {type: "integer"}, {...absent, present: true, changed: true}), {include: false});
  assert.throws(() => readModSetting("", {type: "integer"}, {...absent, required: true}));
});

test("a selected removed provider keeps its capability available for an explicit reset", () => {
  const providers = mediaModProviders([], {"asr.decode": "removed.mod"});
  assert.deepEqual([...providers.entries()], [["asr.decode", []]]);
});


test("production form preserves explicit and default null values on sibling edits", () => {
  // This DOM boundary drives the real form submit handler; it is not browser/AT evidence.
  class Field extends EventTarget {
    children = []; dataset = {}; value = "";
    append(...nodes) { this.children.push(...nodes); }
    setAttribute() {}
    setCustomValidity(message) { this.error = message; }
    reportValidity() { return !this.error; }
  }
  const previous = globalThis.document;
  globalThis.document = {createElement: () => new Field()};
  try {
    for (const required of [false, true]) {
      for (const variant of ["explicit", "enum", "default"]) {
        const definition = {type: "null"};
        if (variant === "enum") definition.enum = [null];
        if (variant === "default") definition.default = null;
        const settings = variant === "default" ? {count: 2} : {sentinel: null, count: 2};
        const item = {id: "null.settings", settings, manifest: {settingsSchema: {
          type: "object", properties: {sentinel: definition, count: {type: "integer"}},
          required: required ? ["sentinel"] : [],
        }}};
        let saved;
        const form = modSettingsForm(item, value => { saved = value; });
        const sentinel = form.children[0].children[1];
        const sibling = form.children[1].children[1];
        assert.equal(sentinel.value, "null", `${variant}, required=${required}`);
        sibling.value = "3";
        sibling.dispatchEvent(new Event("input"));
        form.dispatchEvent(new Event("submit", {cancelable: true}));
        assert.equal(sentinel.error, undefined);
        assert.deepEqual(saved, {sentinel: null, count: 3});
      }
    }
  } finally {
    if (previous === undefined) delete globalThis.document;
    else globalThis.document = previous;
  }
});

import {importRequest, modelFacts, taskGroups} from "../web/studio-model-catalog.js";

test("task groups keep multi-capability providers distinct and retain unknown tasks", () => {
  const providers = [{id: "local", group: "tts"}, {id: "local", group: "asr"}, {id: "new", group: "experimental"}];
  assert.deepEqual([...taskGroups(providers, "asr")], [["asr", [providers[1]]]]);
  assert.deepEqual(taskGroups(providers).get("other"), [providers[2]]);
});

test("unknown availability is different from missing files and incompatibility", () => {
  assert.match(modelFacts({}), /Установка не проверена.*Совместимость не проверена.*Размер неизвестен/);
  assert.match(modelFacts({installed: false, compatible: false, sizeBytes: 2097152}),
    /Не установлена.*Несовместима.*2 МиБ/);
  assert.match(modelFacts({memoryMiB: 0}), /0 МиБ/);
});

test("changing import source never leaks a local path to a Hub request or uses stale remote fields", () => {
  const common = {id: "custom.test", capability: "speech.asr"};
  const hub = {repo: "owner/name", revision: "v1", filename: "nested/model.bin", sha256: "f".repeat(64)};
  const data = new Map(Object.entries({...common, ...hub, source: "hf", path: " ~/local.bin "}));
  assert.deepEqual(importRequest(data), {...common, ...hub});
  data.set("source", "local");
  data.set("sha256", "");
  assert.deepEqual(importRequest(data), {...common, path: "~/local.bin"});
});

test("catalog distinguishes a staged working set from the checkpoint size", () => {
  const weightPlan = {mode: "staged", minimumMiB: 173, budgetMiB: 256, retainedLayers: 1, totalLayers: 22};
  const text = modelFacts({weightPlan, sizeBytes: 1286 * 1048576});
  assert.match(text, /256 МиБ, минимум 173 МиБ/);
  assert.match(text, /Загрузка по слоям.*1 из 22/);
  assert.doesNotMatch(modelFacts({weightPlan: {...weightPlan, mode: "blocked"}}), /Загрузка по слоям/);
});

test("catalog separates the runtime reserve from an indivisible checkpoint", () => {
  const weightPlan = {mode: "blocked", minimumMiB: 1628, fullMiB: 1628, budgetMiB: 512, reserveMiB: 1024};
  const text = modelFacts({weightPlan});
  assert.match(text, /Недостаточно памяти для полной загрузки/);
  assert.doesNotMatch(text, /одного блока/);
  assert.match(text, /Резерв для работы 1024 МиБ/);
  assert.match(text, /512 МиБ, минимум 1628 МиБ/);
  assert.doesNotMatch(modelFacts({weightPlan: {...weightPlan, reserveMiB: undefined}}), /Резерв/);
});

test("catalog distinguishes disk usage, live launch estimates and manual simulations", () => {
  const weightPlan = {mode: "blocked", budgetSource: "live", requiredMiB: 1089, availableMiB: 1000,
    reserveMiB: 1024, minimumMiB: 65, fullMiB: 65, budgetMiB: 0, reason: "memory"};
  const live = modelFacts({weightPlan, sizeBytes: 1048576});
  assert.match(live, /На диске · 1 МиБ.*Недостаточно памяти.*≈ 1089 МиБ ОЗУ, доступно 1000 МиБ/);
  assert.match(live, /Резерв для работы 1024 МиБ.*Для весов доступно 0 МиБ, минимум 65 МиБ/);
  const manual = modelFacts({weightPlan: {mode: "full", budgetSource: "simulation", minimumMiB: 65, budgetMiB: 65}});
  assert.match(manual, /Расчёт по заданному бюджету весов.*Полная загрузка/);
  assert.doesNotMatch(manual, /ОЗУ|Резерв/);
  const unknown = modelFacts({weightPlan: {mode: "blocked", reason: "budget_unavailable", budgetMiB: 0}});
  assert.match(unknown, /Не удалось проверить доступную память/);
  assert.doesNotMatch(unknown, /доступно 0 МиБ|undefined/);
});

test("fallback OCR stays beside primary OCR and Tesseract selection is independent", () => {
  const repair = "vision.ocr-fallback";
  const primary = "vision.ocr";
  const provider = (id, ...caps) => ({id, enabled: true, manifest: {name: id,
    capabilities: caps.map(id => ({id, kind: "provider"}))}});
  const entries = [provider("apple", primary), ...items, provider("pp", repair), provider("tess", primary, repair)];
  const groups = mediaModProviders(entries);
  assert.deepEqual([...groups.keys()].slice(0, 2), [primary, repair]);
  assert.deepEqual(groups.get(primary).map(item => item.id), ["apple", "tess"]);
  assert.deepEqual(providerOptions(groups.get(repair), repair, "tess").map(item => item.selected), [false, true]);
  assert.deepEqual(filterMediaMods(entries, "Резервный OCR").map(item => item.id), ["pp", "tess"]);
});
