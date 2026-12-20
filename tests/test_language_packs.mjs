import test from "node:test";
import assert from "node:assert/strict";
import {packFile, parsePack, readPack, resolveLocale} from "../web/language-packs.js";
import english from "../web/messages-en.js";

const example = {locale:"es-MX", name:"Español", messages:{"Языки":"Idiomas"}};

test("initial choice follows the presentation URL, workspace and system independently of speech", () => {
  const host = {location:{search:"?lang=ru"}, navigator:{language:"fr-FR"}, localStorage:{getItem:()=>"ru"}};
  const state = {locale:null, packs:new Map([[example.locale,example]]), connected:true};
  assert.equal(resolveLocale(state, host), "en");
  host.navigator.language = "ru-RU";
  assert.equal(resolveLocale(state, host), "ru");
  host.navigator.language = "es-MX";
  assert.equal(resolveLocale(state, host), example.locale);
  state.locale = "ru";
  assert.equal(resolveLocale(state, host), "ru");
  host.location.search = "?ui=en&lang=ru";
  assert.equal(resolveLocale(state, host), "en");
  host.location.search = "?ui=not-installed&lang=en";
  assert.equal(resolveLocale(state, host), "ru");
  state.connected = false;
  state.locale = null;
  host.navigator.language = "de-DE";
  assert.equal(resolveLocale(state, host), "ru");
  host.localStorage.getItem = () => {throw new Error("blocked");};
  assert.equal(resolveLocale(state, host), "en");
});

test("untrusted pack metadata and missing placeholders cannot override built-ins", () => {
  for (const locale of ["en","ru","de,fr","no such language","iw","en-US-x-test"]) {
    assert.throws(()=>parsePack({...example, locale}));
  }
  for (const name of ["", " ", "a".repeat(61), "A\u202eB"]) assert.throws(()=>parsePack({...example,name}));
  for (const messages of [{}, {"Языки":1}, {"Спикер {0}":"Orador"}, {"Языки":"{1}"},
      JSON.parse('{"__proto__":"x","Языки":"Languages"}')]) {
    assert.throws(()=>parsePack({...example,messages}));
  }
  const result = parsePack({...example,messages:{...example.messages, unknown:"x","Спикер {0}":"Orador {0}"}});
  assert.equal(result.unknown,1);
  assert.equal(result.pack.messages["Спикер {0}"], "Orador {0}");
  assert.equal(result.pack.messages.unknown, undefined);
});

test("a full template can round-trip and malformed UTF-8, JSON and oversized files fail", async () => {
  const t = key => key;
  const full = {...example, messages:english};
  const restored = await readPack(packFile(full),t);
  assert.equal(Object.keys(restored.pack.messages).length,Object.keys(english).length);
  for (const value of ["{", new Uint8Array([255]), "x".repeat(1024*1024+1)]) {
    await assert.rejects(readPack(new Blob([value]),t));
  }
});

test("pretty printing preserves the 1 MiB import ceiling", async () => {
  const messages = {};
  const keys = Object.keys(english).filter(key=>!key.includes("{"));
  for (const key of keys.slice(0,600)) messages[key] = "x".repeat(1600);
  const big = {...example,messages};
  const padding = 1024*1024 - packFile(big).size;
  for (const key of keys.slice(0,600)) messages[key] += "y".repeat(Math.floor(padding/600)+1);
  assert(new Blob([JSON.stringify(big,null,2)]).size > 1024*1024);
  const restored = await readPack(packFile(big), key=>key);
  assert.equal(Object.keys(restored.pack.messages).length,600);
});
