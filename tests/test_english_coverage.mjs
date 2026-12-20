/** Guard the source keys used by the Studio shell, label tables and uiText templates. */
import assert from "node:assert/strict";
import {readFileSync, readdirSync} from "node:fs";
import test from "node:test";
import english from "../web/messages-en.js";
import {textFor} from "../web/i18n.js";

const web = new URL("../web/", import.meta.url);
const cyrillic = /\p{Script=Cyrillic}/u;

/** Read one Studio asset as UTF-8 independently of the test runner's working directory. */
function source(file) {
  return readFileSync(new URL(file, web), "utf8");
}

/** Compare numbered placeholders as multisets so translations may change their order. */
function placeholders(text) {
  return (text.match(/\{\d+\}/gu) ?? []).sort();
}

/** Check unique keys per surface and report all missing translations in one run. */
function checkKeys(t, keys) {
  const missing = [...keys].filter(key => !Object.hasOwn(english, key));
  t.diagnostic(`${keys.size} unique keys, ${missing.length} missing`);
  assert.deepEqual(missing, []);
}

/** Decode the entities used by index.html before comparing with DOM text and attributes. */
function decode(value) {
  const entities = {amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", nbsp: "\u00a0"};
  return value.replace(/&(amp|lt|gt|quot|apos|nbsp);/gu, (_, name) => entities[name]);
}

test("English covers initial labels, templates and accessible attributes", t => {
  const html = source("index.html").replace(/<!--[\s\S]*?-->/gu, "");
  const keys = new Set();
  const attrs = /\s(?:aria-label|aria-description|title|placeholder|alt|label)=(["'])(.*?)\1/gu;
  for (const [, , value] of html.matchAll(attrs)) {
    if (cyrillic.test(value)) keys.add(decode(value));
  }
  // Preserve language names and sample text just like the initial DOM translation.
  const labels = html.replace(/<(script|style|textarea)\b[^>]*>[\s\S]*?<\/\1>/gu, "")
    .replace(/<option\b[^>]*data-endonym[^>]*>[^<]*<\/option>/gu, "");
  for (const [, value] of labels.matchAll(/>([^<>]+)</gu)) {
    if (cyrillic.test(value)) keys.add(decode(value).trim().replace(/\s+/gu, " "));
  }
  checkKeys(t, keys);
});

const files = readdirSync(web).filter(file => file.endsWith(".js") && file !== "messages-en.js");

test("English covers Russian JS literals including computed labels and tooltips", t => {
  const keys = new Set();
  for (const file of files) {
    for (const line of source(file).split("\n")) {
      // The stop-word corpus is analysis data, not a label table.
      if (/^\s*(?:\/\/|\/\*|\*|const STOP_WORDS\b)/u.test(line)) continue;
      for (const [, , value] of line.matchAll(/(["'])((?:(?!\1)[^\\]|\\.)*)\1/gu)) {
        if (cyrillic.test(value)) keys.add(value.replace(/\\(["'\\])/gu, "$1"));
      }
    }
  }
  checkKeys(t, keys);
});

test("English covers tagged uiText templates with ordered substitutions", t => {
  const keys = new Set();
  for (const file of files) {
    for (const [, body] of source(file).matchAll(/uiText`((?:[^`\\]|\\.)*)`/gu)) {
      // Mirror uiText without evaluating expressions from the source files.
      let index = 0;
      const key = body.replace(/\$\{(?:[^{}]|\{[^{}]*\})*\}/gu, () => "{" + index++ + "}");
      assert.ok(!key.includes("${"), `Unsupported template in ${file}: ${body}`);
      keys.add(key);
    }
  }
  checkKeys(t, keys);
});

test("English entries are unique, nonempty and preserve all numbered values", t => {
  const pairs = Object.entries(english);
  const declarations = source("messages-en.js").matchAll(/(?:^|,)\s*("(?:[^"\\]|\\.)*")\s*:/gmu);
  const seen = new Set();
  for (const [, literal] of declarations) {
    const key = JSON.parse(literal);
    assert.ok(!seen.has(key), `Duplicate English key: ${key}`);
    seen.add(key);
  }
  t.diagnostic(`${pairs.length} entries, ${pairs.filter(([key]) => placeholders(key).length).length} with variables`);
  assert.equal(seen.size, pairs.length, "Check translation key syntax");
  for (const [key, value] of pairs) {
    assert.ok(value.trim(), key);
    // The Russian stress exercise and letter selector quote their original speech samples.
    const prose = value.replace(/“(?:у лапши́|ё)”/gu, "");
    if (key !== "е" && key !== "ё") assert.doesNotMatch(prose, cyrillic, key);
    assert.deepEqual(placeholders(value), placeholders(key), key);
    assert.equal(textFor("en", key), value, key);
    const values = placeholders(key).map((_, i) => `Запись ${i} $${i}`);
    const formatted = value.replace(/\{(\d+)\}/gu, (_, i) => values[i]);
    assert.equal(textFor("en", key, ...values), formatted, key);
  }
});
