import test from "node:test";
import assert from "node:assert/strict";
import {parseReviewTime, reviewTime, setReviewMark} from "../web/editor-range.js";
import {cuePattern} from "../web/transcript-search.js";
import {buildSearchIndex, SEARCH_LIMIT, searchAnalysis} from "../web/analysis-review-model.js";

test("scope before paging retains later speech even when the first page is full of OCR matches", () => {
  const frames = Array.from({length: SEARCH_LIMIT + 1}, (_, timeMs) => ({timeMs, text: [{text: "Coffee"}]}));
  const index = buildSearchIndex({sceneEvidence: {frames}, segments: [{startMs: 150, text: "Coffee"}],
    objectTimeline: [{label: "coffee", startMs: 180}]});
  const first = searchAnalysis(index, "coffee");
  assert.equal(first.items.length, SEARCH_LIMIT);
  assert.equal(first.total, SEARCH_LIMIT + 3);
  assert.equal(searchAnalysis(index, "coffee", {kind: "speech"}).items[0].timeMs, 150);
  assert.equal(searchAnalysis(index, "coffee", {kind: "text"}).total, SEARCH_LIMIT + 1);
  const second = searchAnalysis(index, "coffee", {offset: SEARCH_LIMIT});
  assert.deepEqual(second.items.map(item => item.kind), ["text", "speech", "object"]);
  assert.equal(second.total, first.total);
});

test("time entry keeps milliseconds, including positions closer than the scrub tolerance", () => {
  for (const ms of [0, 5, 999, 12010, 3599999, 3600000, 7200123]) {
    assert.equal(parseReviewTime(reviewTime(ms), ms), ms);
  }
  assert.equal(parseReviewTime(" 0:07,84 ", 8000), 7840);
  assert.equal(parseReviewTime("1:02:03.4", 4000000), 3723400);
  assert.equal(parseReviewTime("61.003", 62000), 61003);
});

test("time entry rejects overflow, ambiguous syntax, exponents and positions beyond the source", () => {
  for (const value of ["", "1:5", "1:60", "-0.5", "4e1", "00:02.9999", "62.001", "0:60:00", "0:01:60", "NaN"]) {
    assert.equal(parseReviewTime(value, 62000), null, value);
  }
});

test("range marks cannot invert the preview or overwrite a valid mark at EOF", () => {
  const initial = setReviewMark(null, "out", 2000, 6000);
  assert.deepEqual(initial, {startMs: 0, endMs: 2000});
  const pair = setReviewMark(initial, "in", 500, 6000);
  assert.deepEqual(pair, {startMs: 500, endMs: 2000});
  assert.deepEqual(setReviewMark(pair, "in", 2300, 6000), {startMs: 2300, endMs: 6000});
  assert.deepEqual(setReviewMark(pair, "out", 100, 6000), {startMs: 0, endMs: 100});
  assert.equal(setReviewMark(pair, "in", 6000, 6000), pair);
  assert.equal(setReviewMark(pair, "out", 0, 6000), pair);
});

test("transcript search handles literals, whitespace, Cyrillic and multiple hits inside one cue", () => {
  assert.equal(cuePattern("   "), null);
  assert.equal([..."Ёлка [1]\nелка [1]".matchAll(cuePattern("елка   [1]"))].length, 2);
  assert.equal(cuePattern(".*").test("text"), false);
  assert.equal(cuePattern("C++?").test("Using c++?"), true);
  assert.equal(cuePattern("मेरा").test("मेरा नाम"), true);
});
