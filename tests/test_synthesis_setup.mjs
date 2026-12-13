import test from "node:test";
import assert from "node:assert/strict";
import {reconcileModels, synthesisEngines, trialText} from "../web/synthesis-setup.js";

const available = {
  external: {name: "Service", ready: true},
  qwen: {name: "Qwen", ready: false},
  chatterbox: {name: "Chatterbox", ready: true},
  f5: {name: "F5", ready: true},
};

test("start with one runnable local engine and preserve explicit choices during refresh", () => {
  const first = reconcileModels(new Set(), null, available, true);
  assert.deepEqual([...first], ["chatterbox"]);
  const installed = {...available, qwen: {name: "Qwen", ready: true}};
  assert.deepEqual(reconcileModels(first, available, installed, false), first);
  const choice = new Set(["f5", "qwen"]);
  assert.deepEqual([...reconcileModels(choice, installed, installed, false)], ["f5", "qwen"]);
  assert.deepEqual([...reconcileModels(choice, installed, available, false)], ["f5"]);
  assert.equal(reconcileModels(new Set(), available, installed, false).size, 0);
});

test("global providers collapse to a single native slot and never inherit selection silently", () => {
  const changed = {};
  for (const id of ["qwen", "chatterbox", "f5"]) {
    changed[id] = {...available[id], actualProvider: "builtin.f5", ready: true};
  }
  const rows = synthesisEngines(changed);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].id, "f5");
  assert.equal(rows[0].name, "F5");
  assert.equal(reconcileModels(new Set(["chatterbox"]), available, changed, false).size, 0);
  for (const engine of Object.values(changed)) engine.actualProvider = "custom.tts";
  assert.deepEqual(synthesisEngines(changed).map(row => row.name), ["custom.tts"]);
  assert.equal(reconcileModels(new Set(["qwen"]), available, changed, false).size, 0);
});

test("trial preserves sentence endings and limits long input at whole words", () => {
  assert.equal(trialText("Первая фраза! Вторая.", "ru"), "Первая фраза!");
  assert.equal(trialText("The price is 3.14. Next line.", "en"), "The price is 3.14.");
  assert.equal(trialText("   ", "ru"), "");
  assert.equal(trialText("x".repeat(145), "en"), "");
  const text = "Слово ".repeat(40);
  const excerpt = trialText(text, "ru");
  assert.ok(excerpt.length > 100 && excerpt.length <= 120);
  assert.ok(text.startsWith(excerpt + " "));
});
