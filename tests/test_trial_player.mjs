import assert from "node:assert/strict";
import test from "node:test";
import {mountTrialPlayer} from "../web/trial-player.js";

/**
 * Mount the native player with a minimal DOM that tracks media restarts.
 * @param {object} t Node test context that restores the original document.
 * @returns {object} Panel controls, rendered rows and recorded host calls.
 */
function fixture(t) {
  const original = globalThis.document;
  t.after(() => {
    if (original === undefined) delete globalThis.document;
    else globalThis.document = original;
  });
  globalThis.document = {
    createElement(tag) {
      return {
        tag, children: [], dataset: {}, labels: {}, paused: true, loads: 0,
        append(...nodes) { this.children.push(...nodes); },
        replaceChildren(...nodes) { this.children = nodes; },
        setAttribute(name, value) { this.labels[name] = value; },
        hasAttribute(name) { return this[name] !== undefined; },
        classList: {toggle(name, value) { this[name] = value; }},
        set src(url) { this.url = url; this.loads++; },
        get src() { return this.url; },
        pause() { this.paused = true; },
        play() { this.paused = false; this.onplay(); },
      };
    },
  };
  const root = document.createElement("section");
  const choices = [], processed = [], errors = [], starts = [];
  const panel = mountTrialPlayer(root, {
    useTake: job => choices.push(job), processTake: job => processed.push(job),
    reportError: message => errors.push(message), beforePlay: () => starts.push(true),
    takeName: job => job.model?.toUpperCase(),
  });
  const [head, phrase, list] = root.children;
  const [, count, blind] = head.children;
  /**
   * Read a trial row in the current visual order.
   * @param {number} index Zero-based position after any shuffle.
   * @returns {object} Visible card and its playback controls.
   */
  function row(index) {
    const card = list.children[index];
    const [meta, audio, actions] = card.children;
    const [title, status] = meta.children;
    const [choose, process, download] = actions.children;
    return {card, title, status, audio, choose, process, download};
  }
  return {root, panel, count, blind, phrase, list, row, choices, processed, errors, starts};
}

const a = {id: "first", text: "A phrase.", model: "alpha", seconds: 1.5, status: "done"};
const b = {...a, id: "second", model: "beta"};

test("polling keeps every submitted ID in order and never reloads a playing WAV", t => {
  const {panel, list, count, phrase, row, starts, errors, processed} = fixture(t);
  const ids = [a.id, b.id, "bad", "four", "five", "six", "seven"];
  const bad = {id: "bad", status: "failed", error: "Engine failed"};
  panel.update(ids, [bad, {...b, status: "running"}, a, {...a, id: "other"}]);
  assert.equal(list.children.length, 7);
  assert.equal(count.textContent, "Готово дорожек: 1 из 7 · ошибок: 1");
  assert.equal(phrase.textContent, a.text);
  assert.equal(row(0).title.textContent, "ALPHA");
  assert.equal(row(1).status.textContent, "В работе");
  assert.equal(row(2).audio.hidden, true);
  assert.match(row(2).status.textContent, /Engine failed/);
  assert.equal(row(6).status.textContent, "В очереди");
  const {audio, download} = row(0);
  assert.equal(download.href, "/media/first.wav");
  audio.play();
  panel.update(ids, [b, a, bad]);
  assert.equal(row(0).audio, audio);
  assert.equal(audio.loads, 1);
  assert.equal(audio.paused, false);
  row(1).audio.play();
  assert.equal(audio.paused, true);
  assert.equal(starts.length, 2);
  row(1).process.onclick();
  assert.equal(row(1).audio.paused, true);
  assert.deepEqual(processed, [b]);
  audio.onerror();
  assert.equal(errors.length, 1);
});

test("blind comparison hides identities, keeps its order, then reveals and resets a winner", t => {
  t.mock.method(Math, "random", () => 0);
  const {panel, row, choices, blind, root} = fixture(t);
  const failed = {id: "bad", model: "secret", status: "failed", error: "secret"};
  const ids = [a.id, failed.id, b.id];
  panel.update(ids, [a, b, failed]);
  row(0).audio.play();
  const original = row(0).audio;
  blind.onclick();
  assert.ok(original.paused);
  assert.deepEqual(choices, [null]);
  assert.equal(row(0).status.textContent, "Ошибка");
  const second = row(1);
  assert.equal(second.title.textContent, "Вариант · B");
  assert.equal(second.audio.labels["aria-label"], second.title.textContent);
  assert.ok(second.process.hidden && second.download.hidden);
  assert.doesNotMatch(second.download.download, /beta/i);
  second.audio.play();
  panel.update(ids, [failed, b, a]);
  assert.equal(row(1).audio, second.audio);
  assert.equal(second.audio.src, "/media/second.wav");
  assert.equal(second.audio.paused, false);
  second.choose.onclick();
  assert.equal(choices[1], b);
  assert.equal(second.title.textContent, "BETA");
  assert.ok(second.card.classList["is-winner"]);
  assert.equal(second.download.hidden, false);
  second.choose.onclick();
  assert.equal(choices[2], null);
  assert.equal(second.card.classList["is-winner"], false);
  panel.update([a.id], [a]);
  assert.ok(second.audio.paused);
  assert.ok(blind.hidden);
  row(0).audio.play();
  panel.stop();
  assert.ok(row(0).audio.paused);
  panel.clear();
  assert.ok(root.hidden);
});

test("revealing names does not choose a winner and a removed take loses its selection", t => {
  const {panel, row, choices, blind} = fixture(t);
  const ids = [a.id, b.id];
  panel.update(ids, [a, b]);
  blind.onclick();
  blind.onclick();
  assert.deepEqual(choices, [null]);
  assert.ok([a.model, b.model].includes(row(0).title.textContent.toLowerCase()));
  row(0).choose.onclick();
  const selected = choices.at(-1);
  const other = selected === a ? b : a;
  panel.update(ids, [other]);
  assert.equal(choices.at(-1), null);
  assert.ok(row(0).audio.hidden);
  assert.equal(row(1).audio.hidden, false);
});

test("blind mode requires two playable clips but revealing a round always works", t => {
  const {panel, blind, row} = fixture(t);
  const ids = [a.id, b.id];
  for (const status of ["running", "queued", "failed"]) {
    panel.update(ids, [a, {...b, status}]);
    assert.equal(blind.disabled, true);
    assert.equal(row(0).audio.hidden, false);
    assert.equal(row(0).download.hidden, false);
  }
  panel.update(ids, [a, b]);
  assert.equal(blind.disabled, false);
  blind.onclick();
  panel.update(ids, [a, {...b, status: "failed"}]);
  assert.equal(blind.disabled, false);
  blind.onclick();
  assert.equal(blind.labels["aria-pressed"], "false");
});

test("manual changes clear the highlight without undoing controls or reloading sound", t => {
  const {panel, row, choices, root} = fixture(t);
  panel.update([a.id, b.id], [a, b], "full");
  assert.equal(root.children[0].children[0].textContent, "Полный текст");
  const first = row(0);
  first.choose.onclick();
  first.audio.play();
  panel.forgetChoice();
  assert.equal(first.choose.labels["aria-pressed"], "false");
  assert.equal(first.audio.paused, false);
  assert.equal(first.audio.loads, 1);
  assert.deepEqual(choices, [a]);
  assert.match(first.download.labels["aria-label"], /оригинал WAV · ALPHA/);
});
