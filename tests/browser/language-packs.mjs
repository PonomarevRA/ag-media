/** Exercise language management on a disposable, initially empty Studio only. */
import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";

const {chromium} = await import(process.env.VOICE_PLAYWRIGHT_MODULE || "playwright");
const origin = process.env.STUDIO_EMPTY_TEST_ORIGIN;
assert.match(origin || "", /^http:\/\/127\.0\.0\.1:\d+$/);
const browser = await chromium.launch({executablePath:process.env.VOICE_CHROMIUM});
const errors = [];
const sample = JSON.parse(await readFile(new URL("../../docs/language-pack.de.json", import.meta.url),"utf8"));
const page = await browser.newPage({locale:"fr-FR", viewport:{width:1240,height:920}});
page.setDefaultTimeout(6000);
page.on("pageerror", error=>errors.push(error.message));
const panel = page.locator(".settings-languages");
const select = page.locator("#interface-language");
const globe = page.locator("#header-language select");
const label = page.locator("#settings-language-title");
const status = page.locator("#language-status");

/** Keep all fixtures in memory, with no filesystem access from the tested app. */
async function upload(pack) {
  await page.locator("#language-file").setInputFiles({
    name:"lang.json", mimeType:"application/json", buffer:Buffer.from(JSON.stringify(pack)),
  });
}

/** Wait for both the route and the initialized native select after a locale switch. */
async function choose(control, tag) {
  await Promise.all([page.waitForURL(url=>url.searchParams.get("ui")===tag), control.selectOption(tag)]);
  await page.waitForFunction(code=>document.querySelector("#header-language select")?.value===code,tag);
  assert.equal(await select.inputValue(),tag);
  assert.equal(await page.locator("html").getAttribute("lang"),tag);
  assert.equal(await page.locator("#language").inputValue(),"ru");
  assert.equal(new URL(page.url()).hash,"#settings-language-title");
}

/** Capture overflow in each changed block with actual text enlargement and keyboard focus. */
async function layout() {
  for (const width of [1240,320]) {
    await page.setViewportSize({width,height:920});
    for (const percent of [100,200]) {
      await page.evaluate(n=>document.documentElement.style.fontSize=n+"%",percent);
      await page.evaluate(()=>document.fonts.ready);
      const bad=await panel.evaluate(root=>[root,...root.querySelectorAll("details, summary, button, li, small, label")].
        filter(el=>el.clientWidth && el.scrollWidth > el.clientWidth+1).map(el=>el.id || el.tagName));
      assert.deepEqual(bad,[],width+"px @ "+percent+"%");
      if (process.env.UX_DIR && percent===100) await panel.screenshot({path:process.env.UX_DIR+"/languages-"+width+".png"});
    }
  }
  await page.evaluate(()=>document.documentElement.style.removeProperty("font-size"));
  await page.setViewportSize({width:1240,height:920});
}

try {
  const initial=await (await page.request.get(origin+"/api/interface-language")).json();
  assert.deepEqual(initial.packs,[]);
  assert.equal(initial.locale,null);
  await page.goto(origin+"/settings?lang=ru#settings-language-title");
  await globe.waitFor();
  assert.equal(await globe.inputValue(),"en");
  await globe.focus();
  assert(await globe.evaluate(n=>n===document.activeElement));
  await page.locator("#language-packs summary").press("Enter");
  const saved = page.waitForEvent("download");
  await page.locator("#language-template").click();
  const template=JSON.parse(await readFile(await (await saved).path(),"utf8"));
  assert.equal(template.messages["Языки"],"Languages");
  assert(Object.keys(template.messages).length>1500);
  await upload({...sample,messages:{"Спикер {0}":"Stimme"}});
  await page.waitForFunction(()=>document.querySelector("#language-status").textContent.includes("{0}"));
  assert.equal(await select.locator("option").count(),2);
  await upload(sample);
  await page.locator("#language-list li").waitFor();
  assert.equal(await globe.inputValue(),"en");
  assert.equal(await select.locator("option").count(),3);
  await layout();
  await choose(select,"de");
  assert.equal(await label.textContent(),"Sprachen");
  assert.equal(await globe.getAttribute("aria-label"),"Anzeigesprache");
  assert.equal(await page.locator("#language-add").textContent(),sample.messages["Добавить JSON…"]);
  assert.equal(await page.locator("#mods-rescan").getAttribute("aria-label"),template.messages["Обновить каталог"]);
  const other=await browser.newPage({locale:"ru-RU"});
  await other.goto(origin+"/settings");
  await other.locator("#header-language select").waitFor();
  assert.equal(await other.locator("html").getAttribute("lang"),"de");
  await other.close();
  await page.locator("#language-packs summary").click();
  page.once("dialog",d=>d.dismiss());
  await upload({...sample,name:"Test"});
  await page.waitForFunction(()=>!document.querySelector("#language-status").textContent);
  assert.equal(await select.locator("option:checked").textContent(),"Deutsch");
  page.once("dialog",d=>d.accept());
  await upload({...sample,messages:{...sample.messages,"Языки":"Sprachwahl","Язык интерфейса":" ".repeat(180)+"Anzeigesprache"}});
  await page.waitForFunction(()=>document.querySelector("#settings-language-title").textContent==="Sprachwahl");
  assert.equal(await globe.getAttribute("aria-label"),"Anzeigesprache");
  await page.route("**/api/interface-language",r=>r.fulfill({status:503,json:{}}),{times:1});
  await globe.selectOption("ru");
  await page.locator("#language-error").waitFor();
  assert.equal(await globe.inputValue(),"de");
  assert.equal(await select.inputValue(),"de");
  await choose(globe,"ru");
  await page.locator("#language-packs summary").click();
  page.once("dialog",d=>d.accept());
  await page.locator("#language-list button").last().click();
  await page.locator("#language-list li").waitFor({state:"detached"});
  assert.equal(await select.locator("option").count(),2);
  assert(await status.textContent());
  await upload({locale:"ar", name:"العربية",messages:{"Языки":"اللغات"}});
  await page.locator("#language-list li").waitFor();
  await choose(globe,"ar");
  assert.equal(await page.locator("html").getAttribute("dir"),"rtl");
  assert.equal(await label.textContent(),"اللغات");
  await page.locator("#language-packs summary").click();
  page.once("dialog",d=>d.accept());
  await Promise.all([page.waitForURL(url=>!url.searchParams.has("ui")),page.locator("#language-list button").last().click()]);
  await globe.waitFor();
  assert.equal(await globe.inputValue(),"en");
  await page.goto(origin+"/?lang=ru&ui=en#compare-title");
  await page.locator("#engines input").first().waitFor({state:"attached"});
  await page.locator("#test-text").fill("Uncommitted line");
  const warning=page.waitForEvent("dialog");
  const change=globe.selectOption("ru");
  await (await warning).dismiss();
  await change;
  assert.equal(await globe.inputValue(),"en");
  assert.equal(await page.locator("#test-text").inputValue(),"Uncommitted line");
  assert.deepEqual(errors,[]);
  console.log("PASS fresh browser, template, validation, install, fallback, other context, cancel, switch, removal, four layouts");
} finally { await browser.close(); }
