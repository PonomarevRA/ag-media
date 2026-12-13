import assert from "node:assert/strict";
import test from "node:test";
import {engineHints, externalQualitySummary, mountExternalTts} from "../web/external-tts.js";

/** Mount the synthesis controls against a local DOM stub, with no network or installed models. */
function controls(request, onChange = () => {}) {
  const elements = {};
  function find(id) {
    return elements[id] ??= {value: "", replaceChildren(...options) { this.options = options; }};
  }
  const panel = mountExternalTts(find, request, onChange);
  const state = {
    data: {engines: {external: {ready: true}}}, models: new Set(["qwen"]),
    refs: new Set(["recording"]), profile: 5, checkpoints: {qwen: "local"},
  };
  const field = name => find("external-tts-" + name);
  field("voice").value = "  alloy  ";
  field("model").value = "tts-1";
  field("speed").value = "1";
  field("instructions").value = "спокойно";
  panel.reset();
  return {field, panel, state};
}

/** Reproduce the text/value pair of a browser option within one catalog test. */
function mockOptions(t) {
  globalThis.Option = class { constructor(text, value) { Object.assign(this, {text, value}); } };
  t.after(() => { delete globalThis.Option; });
}

test("local default excludes provider settings and never probes a server", () => {
  const {panel, state} = controls(() => assert.fail("unexpected discovery"));
  const {payload} = panel.sync(state, false);
  assert.deepEqual(payload, {models: ["qwen"], refs: ["recording"], profile: 5, checkpoints: {qwen: "local"}});
});

test("external-only drops local references, profile and checkpoint even if selected", () => {
  const {field, panel, state} = controls();
  field("mode").value = "external";
  assert.deepEqual(panel.sync(state, false).payload, {
    models: ["external"], refs: [], profile: 0, checkpoints: {},
    externalTts: {voice: "alloy", model: "tts-1", instructions: "спокойно"},
  });
  state.refs.clear();
  state.models.clear();
  assert.equal(panel.selection(state).missing, "");
  field("voice").value = "   ";
  assert.ok(panel.selection(state).missing);
});

test("speed stays optional, respects both bounds and only affects the external voice", () => {
  const {field, panel, state} = controls();
  field("mode").value = "external";
  for (const speed of ["1", "", "1.00"]) {
    field("speed").value = speed;
    assert(!Object.hasOwn(panel.selection(state).payload.externalTts, "speed"));
  }
  for (const speed of ["0.25", "1.1", "4"]) {
    field("speed").value = speed;
    assert.equal(panel.selection(state).payload.externalTts.speed, Number(speed));
  }
  for (const speed of ["0", "0.24", "4.01", "oops"]) {
    field("speed").value = speed;
    assert.ok(panel.selection(state).missing);
  }
  field("mode").value = "local";
  assert.equal(panel.selection(state).missing, "");
});

test("mixed generation keeps local requirements and drops opt-in after provider removal", () => {
  const {field, panel, state} = controls();
  field("mode").value = "mixed";
  const {payload} = panel.sync(state, false);
  assert.deepEqual(payload.models, ["qwen", "external"]);
  assert.equal(payload.externalTts.voice, "alloy");
  assert.deepEqual(payload.refs, ["recording"]);
  state.refs.clear();
  assert.ok(panel.selection(state).missing);
  delete state.data.engines.external;
  assert.equal(panel.sync(state, false).payload.externalTts, undefined);
  assert.equal(field("mode").value, "local");
  assert.equal(field("settings").hidden, true);
});

test("catalog suggests IDs without overwriting manual input or switching on the provider", async t => {
  const {field} = controls(async (path, body) => {
    assert.equal(path, "external-tts-catalog");
    assert.deepEqual(body, {});
    return {voices: [{id: "other", name: "Other"}], models: []};
  });
  mockOptions(t);
  await field("discover").onclick();
  assert.equal(field("voices").options[0].value, "other");
  assert.equal(field("voice-choice-wrap").hidden, false);
  assert.equal(field("voice-choice").value, "");
  assert.equal(field("model-choice-wrap").hidden, true);
  assert.equal(field("voice").value, "  alloy  ");
  assert.equal(field("mode").value, "local");
});

test("named choices mirror exact IDs, preserve edits during discovery and never trigger a request", async t => {
  mockOptions(t);
  let requests = 0;
  const {field, panel, state} = controls(async () => {
    requests++;
    return {
      models: [{id: "q", name: "Engine"}, {id: "q2", name: "Engine"}],
      voices: [{id: "alloy", name: "Alloy"}, {id: "v", name: "Alex", type: "profile"}],
    };
  });
  const discovery = field("discover").onclick();
  field("model").value = " q2 ";
  field("model").oninput();
  await discovery;
  assert.equal(field("model-choice-wrap").hidden, false);
  assert.deepEqual(field("model-choice").options.slice(1).map(item => item.text), ["Engine (q)", "Engine (q2)"]);
  assert.equal(field("model-choice").value, "q2");
  assert.equal(field("model").value, " q2 ");
  assert.equal(field("voice-choice").value, "alloy");
  field("model-choice").value = "q";
  field("model-choice").onchange();
  field("voice-choice").value = "v";
  field("voice-choice").onchange();
  assert.equal(field("model").value, "q");
  assert.equal(field("voice").value, "v");
  assert.match(field("voice-hint").textContent, /Alex.*профиль/);
  assert.equal(field("mode").value, "local");
  field("mode").value = "external";
  field("voice").value = "private";
  field("voice").oninput();
  assert.equal(field("voice-choice").value, "");
  assert.equal(field("voice-hint").hidden, true);
  assert.deepEqual(panel.sync(state, false).payload.externalTts, {model: "q", voice: "private", instructions: "спокойно"});
  assert.equal(requests, 1);
});

test("only known unsupported instructions block an external take and discovery failure clears this check", async t => {
  mockOptions(t);
  let offline = false;
  let changes = 0;
  const {field, panel, state} = controls(async () => {
    if (offline) throw new Error("offline");
    return {models: [{id: "tts-1", supports_instruct: false, languages: ["en-US"]}], voices: []};
  }, () => { changes++; });
  state.language = "ru";
  field("mode").value = "mixed";
  panel.sync(state, false);
  await field("discover").onclick();
  assert.equal(changes, 1);
  assert.match(panel.selection(state).missing, /не поддерживает инструкции/);
  assert.match(field("model-hint").textContent, /Языка синтеза/);
  field("instructions").value = "   ";
  field("instructions").oninput();
  assert.equal(changes, 2);
  assert.equal(panel.selection(state).missing, "");
  state.language = "en";
  panel.sync(state, false);
  assert.equal(field("model-hint").textContent, "en-US");
  field("instructions").value = "quiet";
  field("mode").value = "local";
  assert.equal(panel.selection(state).missing, "");
  field("mode").value = "external";
  field("model").value = "custom";
  field("model").oninput();
  assert.equal(panel.selection(state).missing, "");
  field("model").value = "tts-1";
  field("model").oninput();
  assert.ok(panel.selection(state).missing);
  offline = true;
  await field("discover").onclick();
  assert.equal(field("model-choice-wrap").hidden, true);
  assert.equal(field("models").options.length, 0);
  assert.equal(field("instruction-hint").hidden, true);
  assert.equal(panel.selection(state).missing, "");
  assert.equal(panel.selection(state).payload.externalTts.instructions, "quiet");
});

test("unknown language metadata and regional matches do not imply a mismatch", () => {
  for (const languages of [undefined, [], ["auto"], ["unknown"], ["ru-RU"], ["RU_ru"]]) {
    assert.doesNotMatch(engineHints({languages}, null, "ru").model, /Языка синтеза/);
  }
  assert.equal(engineHints({languages: ["ru"]}, null, "auto").model, "ru");
});

test("engine hints distinguish runtime, instruction dialect and saved profile from unverified capability", () => {
  const unknown = engineHints({id: "a", name: "a"}, undefined);
  assert.deepEqual(unknown, {model: "", voice: "", instruction: ""});
  const data = engineHints(
    {id: "a", name: "Voice", available: true, languages: ["ru", "en"], instruct_vocabulary: "tags"},
    {id: "b", name: "Alex", language: "ru", type: "profile"},
  );
  assert.match(data.model, /Доступна.*ru, en/);
  assert.doesNotMatch(data.model, /Установлена|Загружена/);
  assert.match(data.voice, /Alex.*профиль.*ru/);
  assert.match(data.instruction, /теги/);
});

test("VoiceStudio variants explain the selection without becoming engine IDs", async t => {
  const model = {id: "tts-1", name: "Engine", active_model_id: "org/Base", curated_models: [
    {key: "base", label: "Base model", repo_id: "org/Base"}, {key: "small", label: "Small"},
  ]};
  const {field, panel, state} = controls(async () => ({models: [model], voices: []}));
  mockOptions(t);
  field("mode").value = "external";
  await field("discover").onclick();
  assert.deepEqual(field("models").options.map(option => option.value), ["tts-1"]);
  assert.match(field("model-hint").textContent, /Base model \(org\/Base\).*VoiceStudio.*Small/);
  assert.equal(panel.selection(state).payload.externalTts.model, "tts-1");
  assert.match(engineHints({...model, active_model_id: "small"}).model, /Small \(small\)/);
  assert.match(engineHints({active_model_id: "custom"}).model, /custom/);
  assert.doesNotMatch(engineHints({...model, active_model_id: null}).model, /Активная/);
});

test("manual IDs still work when discovery fails", async () => {
  const {field, panel, state} = controls(async () => { throw new Error("offline"); });
  field("mode").value = "external";
  await field("discover").onclick();
  assert.equal(field("discover").disabled, false);
  assert.equal(panel.selection(state).missing, "");
});

test("take summary reports measured adjustments and clipping only when available", () => {
  assert.equal(externalQualitySummary(), "");
  const summary = externalQualitySummary({
    after: {peakDbfs: -12}, gainDb: 5, trimStartMs: 200, trimEndMs: 100, warnings: ["clipping"],
  });
  assert.match(summary, /-12.0 dBFS.*\+5.0.*300.*обрезаны/);
});
