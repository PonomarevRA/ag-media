import test from "node:test";
import assert from "node:assert/strict";
import {HUB_EXAMPLES, hubFile, trialModels} from "../web/model-trials.js";

test("Hub links fill only public repo, revision and filename", () => {
  const prefix = "https://huggingface.co/org/repo/";
  for (const kind of ["blob", "resolve"]) {
    assert.deepEqual(hubFile(prefix + kind + "/main/dir/file.bin?download=true"),
      {repo:"org/repo", revision:"main", filename:"dir/file.bin"});
  }
  for (const link of ["https://other.example/org/repo/blob/main/file", prefix + "blob/main/../file.bin",
    prefix + "resolve/main/file.bin?token=secret", prefix + "blob/main/%2e%2e/file"]) {
    assert.equal(hubFile(link), null);
  }
  for (const preset of HUB_EXAMPLES) {
    assert.match(preset.revision, /^[0-9a-f]{40}$/);
    assert.match(preset.sha256, /^[0-9a-f]{64}$/);
  }
});

test("the trial list excludes disabled, missing and incompatible recognizers", () => {
  const base = {enabled:true, capability:"speech.asr"};
  const ru = {...base, capability:"speech.asr.ru"};
  const models = [base, ru, {...base, enabled:false}, {...base, languages:["de"]},
    {...base, compatible:false}, {...base, installed:false}, {...base, capability:"vision.faces"}];
  assert.deepEqual(trialModels(models, "ru"), [base, ru]);
  assert.deepEqual(trialModels(models, "en"), [base]);
});
