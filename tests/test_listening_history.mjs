import assert from "node:assert/strict";
import test from "node:test";
import {mountListeningHistory} from "../web/listening-history.js";

const ids = ["a".repeat(32), "b".repeat(32)];
const item = {id: "c".repeat(32), ids, kind: "trial", winner: ids[1], position: 2.75,
  matched: true, createdAt: "2026-01-02T03:04:05.000Z"};

/** Mount the history with a small text-only DOM and controllable server responses. */
function fixture(t, request) {
  const original = globalThis.document;
  t.after(() => {
    if (original === undefined) delete globalThis.document;
    else globalThis.document = original;
  });
  globalThis.document = {
    createElement(tag) {
      return {
        tag, children: [], textContent: "",
        append(...nodes) { this.children.push(...nodes); },
        replaceChildren(...nodes) { this.children = nodes; },
        setAttribute(name, value) { this[name] = value; },
        set innerHTML(value) { assert.fail("History must never interpret HTML: " + value); },
      };
    },
  };
  const div = document.createElement("div");
  const summary = document.createElement("summary");
  const root = {hidden: true, querySelector: tag => ({div, summary})[tag]};
  const jobs = ids.map((id, index) => ({id, kind: "synthesis", status: "done",
    model: index ? "external" : "f5", text: "Private script"}));
  jobs[1].externalTts = {model: "<model>", voice: "Vocalist"};
  const state = {language: "ru", data: {jobs, engines: {f5: {name: "F5"}}}};
  const choices = [], errors = [];
  const view = mountListeningHistory(root, {state, request,
    reopen: entry => choices.push(entry), reportError: message => errors.push(message)});
  return {state, jobs, root, div, summary, view, choices, errors};
}

test("polling preserves focus, blind listening conceals model names and missing takes hide the group", async t => {
  let requests = 0;
  const {state, jobs, root, div, view, choices} = fixture(t, async () => {
    requests++;
    return {items: [item]};
  });
  await view.sync(true);
  const [open] = div.children[0].children;
  assert.equal(root.hidden, false);
  assert.equal(open.className, "listen-reopen");
  assert.match(open.children[1].textContent, /Выбор · <model> · Vocalist/);
  assert.doesNotMatch(open.children[1].textContent, /Private script/);
  view.sync();
  assert.equal(requests, 1);
  assert.equal(div.children[0].children[0], open);
  open.onclick();
  assert.deepEqual(choices, [item]);
  view.blind(true);
  assert.equal(root.hidden, true);
  assert.deepEqual(div.children, []);
  view.blind(false);
  assert.equal(root.hidden, false);
  state.data.jobs = jobs.slice(1);
  view.sync();
  assert.equal(root.hidden, true);
  assert.deepEqual(div.children, []);
});

test("a new vote wins over a delayed GET and removal cannot send audio or script", async t => {
  const delayed = Promise.withResolvers();
  const calls = [];
  const {root, div, summary, view} = fixture(t, async (path, data, options) => {
    calls.push({path, data, options});
    if (!data) return delayed.promise;
    return {items: data.remove ? [] : [item]};
  });
  const loading = view.sync();
  await Promise.resolve();
  await view.save({...item, text: "Private script"});
  delayed.resolve({items: []});
  await loading;
  assert.equal(root.hidden, false);
  assert.equal(root.open, false);
  assert.match(summary.textContent, /1 · Сохранено/);
  assert.deepEqual(calls[1], {path: "listening-history", options: {language: "ru"},
    data: {ids, kind: item.kind, winner: item.winner, matched: true, position: item.position}});
  const remove = div.children[0].children[1];
  assert.equal(remove.className, "listen-remove");
  await remove.onclick();
  assert.deepEqual(calls[2].data, {remove: item.id});
  assert.equal(root.hidden, true);
  assert.deepEqual(div.children, []);
});

test("language changes discard stale loads and writes remain in click order", async t => {
  const russian = Promise.withResolvers();
  const firstSave = Promise.withResolvers();
  const writes = [];
  const {state, root, view} = fixture(t, async (path, data, {language}) => {
    if (language === "ru") return russian.promise;
    if (!data) return {items: []};
    writes.push(data.winner);
    if (writes.length === 1) return firstSave.promise;
    return {items: [item]};
  });
  const old = view.sync();
  await Promise.resolve();
  state.language = "en";
  await view.sync(true);
  russian.resolve({items: [item]});
  await old;
  assert.equal(root.hidden, true);
  const first = view.save({...item, winner: ids[0]});
  const second = view.save(item);
  await Promise.resolve();
  assert.deepEqual(writes, [ids[0]]);
  firstSave.resolve({items: []});
  await Promise.all([first, second]);
  assert.deepEqual(writes, ids);
  assert.equal(root.hidden, false);
});

test("failed and incomplete saves leave the prior history visible without stale confirmation", async t => {
  const {root, view, errors, summary} = fixture(t, async (path, data) => {
    if (data?.winner === "none") throw new Error("write failed");
    if (data?.winner === "all") return {};
    return {items: [item]};
  });
  await view.sync();
  await view.save(item);
  assert.match(summary.textContent, /Сохранено/);
  await view.save({...item, winner: "none"});
  await view.save({...item, winner: "all"});
  view.sync();
  assert.doesNotMatch(summary.textContent, /Сохранено/);
  assert.deepEqual(errors, ["Не удалось сохранить сравнение.", "Не удалось сохранить сравнение."]);
  assert.equal(root.hidden, false);
});
