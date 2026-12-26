import test from "node:test";
import assert from "node:assert/strict";
import {linkedTakes} from "../web/trial-workspace.js";

const take = {kind: "synthesis", profile: 2, status: "done", text: "Same phrase."};
const data = {
  profiles: [{version: 2, refs: '["original"]'}],
  jobs: [{...take, id: "b"}, {...take, id: "a"}, {...take, id: "other", profile: 3},
    {...take, id: "long", text: "Different phrase."}, {...take, id: "busy", status: "running"},
    {...take, id: "training", kind: "training"}],
};

test("local links preserve submission order and pair only the same text and profile", () => {
  assert.deepEqual(linkedTakes("a,b,other,a,long", data), {ids: ["a", "b"], reference: "original"});
});

test("local links cannot add arbitrary URLs, archived jobs or unfinished synthesis", () => {
  assert.deepEqual(linkedTakes("https://example.invalid,training,busy,archived", data), {ids: []});
  assert.deepEqual(linkedTakes("b", {...data, profiles: []}), {ids: ["b"], reference: undefined});
});
