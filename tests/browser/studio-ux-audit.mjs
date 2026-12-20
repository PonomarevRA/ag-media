/** Check English layout and keyboard journeys with the real Studio frontend and synthetic, request-isolated data. */
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { extname, join } from 'node:path';

const { chromium } = await import(process.env.VOICE_PLAYWRIGHT_MODULE || 'playwright');
const browser = await chromium.launch({ executablePath: process.env.VOICE_CHROMIUM || undefined });
const origin = 'http://studio-design.test';

const recording = { id: '10000000000000000000000000000000', text: 'Speech sample', seconds: 2 };
/** Place two independent stages in a single pipeline column. */
const node = (id) => ({ id, label: id, editable: true, enabled: true, dependsOn: [] });
const results = {
  storage: {
    items: [
      {
        id: 'row-a',
        label: 'Long-file-name-for-existing-archive-0123456789',
        kind: 'exports',
        bytes: 1337,
        lastUsed: 1700000000,
        candidate: true,
      },
    ],
    groups: [{ kind: 'exports', bytes: 1337 }],
    freeBytes: 8096,
    policy: { cacheDays: 7, temporaryDays: 2, exportDays: 31 },
    totalItems: 1,
  },
  'transcript-materials': { items: [], nextOffset: null },
  mods: { mods: [], directory: '/test/mods' },
  'mods/pipeline': { nodes: [node('mod.a'), node('mod.b')], dependencies: {}, revision: 'test' },
  state: {
    modelNames: {'speaker-1': 'Speaker One', 'speaker-2': 'Speaker Two', 'speaker-3': 'Speaker Three'},
    engines: {qwen: {name: 'Qwen3-TTS', ready: true}, f5: {name: 'F5', ready: true}},
    checkpoints: [],
    profiles: [],
    recordings: [recording],
    jobs: [1, 2, 3].map(index => ({kind: 'synthesis', status: 'done', model: 'speaker-' + index,
      id: String(index).padStart(32, '0'), text: 'Repeat the same line', seconds: 1})),
    trainers: [],
    testText: 'test',
    heldOut: [],
    examples: [],
  },
};
const kinds = {
  '.css': 'text/css',
  '.js': 'text/javascript',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.html': 'text/html',
};
/** Measure the document and controls that are actually painted in each route. */
function measure() {
  const overflow = [];
  const elements = 'button,a,summary,select,label,input,textarea,h1,h2,h3,p,span,div,small,fieldset,section,form';
  for (const item of document.querySelectorAll(elements)) {
    const box = item.getBoundingClientRect();
    if (!box.width || !item.checkVisibility() || item.closest('.visually-hidden')) continue;
    const outside = Math.max(box.right - innerWidth, -box.left, 0);
    const clipped = item.clientWidth && !item.matches('input,select,textarea') ? item.scrollWidth - item.clientWidth : 0;
    if (outside > 1 || clipped > 1) {
      const target = item.id || item.className || item.tagName;
      overflow.push({target, outside: Math.ceil(outside), clipped, width: item.clientWidth});
    }
  }
  return {
    page: Math.max(0, document.documentElement.scrollWidth - innerWidth),
    rootSize: parseFloat(getComputedStyle(document.documentElement).fontSize),
    overflow,
  };
}

/** Deny all network calls and supply a synthetic library plus the real frontend. */
async function intercept(route) {
  const {pathname, origin: host} = new URL(route.request().url());
  if (host !== origin) return route.abort();
  if (pathname.startsWith('/api/')) return route.fulfill({json: results[pathname.slice(5)] ?? {}});
  const part = extname(pathname) ? pathname.slice(1) : 'index.html';
  if (!kinds[extname(part)] || part.includes('..')) return route.abort();
  const body = await readFile(join(process.cwd(), 'web', part));
  return route.fulfill({body, contentType: kinds[extname(part)]});
}

const routes = [
  ['/', 'compare-title'], ['/', 'jobs-title'], ['/', 'samples-title'], ['/', 'record-title'],
  ['/settings', 'catalog-title'], ['/history', 'history-title'], ['/storage', 'storage-title'],
  ['/tools', 'media-title'],
];

/** A keyboard visit to the catalog must preserve the text and model selection. */
async function catalogRoundTrip(page) {
  const text = 'One line. A second sentence.';
  await page.check('#synthesis-compare');
  await page.locator('#engines input[value=f5]').check();
  await page.locator('#engines input[value=qwen]').check();
  await page.fill('#test-text', text);
  await page.focus('#synthesis-catalog');
  await page.keyboard.press('Enter');
  await page.locator('#catalog-title:focus').waitFor();
  await page.focus('#synthesis-return');
  await page.keyboard.press('Enter');
  await page.locator('#compare-title:focus').waitFor();
  assert.equal(await page.inputValue('#test-text'), text);
  assert.equal(await page.locator('#engines input:checked').count(), 2);
  const visible = await page.locator('#compare-title').evaluate(el => {
    const style = getComputedStyle(el);
    const bounds = el.getBoundingClientRect();
    const header = document.querySelector('.studio-topbar').getBoundingClientRect();
    return el.matches(':focus-visible') && style.outlineStyle !== 'none' &&
      parseFloat(style.outlineWidth) >= 2 && bounds.top >= header.bottom && bounds.bottom <= innerHeight;
  });
  assert(visible, 'The synthesis heading must show keyboard focus below the sticky bar');
}

/** Open a blind pair from the keyboard and check names, reveal and focus restoration. */
async function blindRound(page) {
  const open = page.getByRole('button', {name: 'Blind comparison', exact: true});
  await open.focus();
  await page.keyboard.press('Enter');
  const modal = page.locator('#take-audition');
  await modal.waitFor();
  assert.doesNotMatch(await modal.ariaSnapshot(), /speaker-[123]/);
  await modal.locator('select').selectOption({label: 'B'});
  await modal.getByText('Reveal versions').click();
  assert.match(await modal.innerText(), /speaker-[12]/);
  assert(await modal.evaluate(el => el.scrollWidth <= el.clientWidth + 1));
  await page.keyboard.press('Escape');
  assert(await open.evaluate(el => el === document.activeElement));
}

/** Expand the controls likely to reflow after English localization. */
async function prepare(page, anchor) {
  if (anchor === 'catalog-title') {
    await page.locator('.pipeline-node').first().waitFor();
    await page.locator('#catalog-download > summary').click();
    const source = page.locator('#catalog-import [name=source]');
    await source.selectOption('local');
    assert(await page.isVisible('#catalog-import [name=path]'));
    await source.selectOption('hf');
    assert(await page.isVisible('#catalog-import [name=repo]'));
    await page.locator('#recognizer-trials > summary').click();
  }
  if (anchor === 'compare-title') await catalogRoundTrip(page);
  if (anchor === 'jobs-title') {
    await page.locator('#takes-select-mode').click();
    const inputs = page.locator('.take-select');
    await inputs.first().check();
    await inputs.nth(1).check();
  }
}

/** Measure all routes after library hydration, using actual root text growth. */
async function checkViewport(width, scale) {
  const page = await browser.newPage({viewport: {width, height: 900}, reducedMotion: 'reduce'});
  page.setDefaultTimeout(3500);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.route('**/*', intercept);
  for (const [path, anchor] of routes) {
    await page.goto(origin + path + '?ui=en#' + anchor);
    await page.addStyleTag({content: ':root {font-size:' + scale * 100 + '% !important}'});
    await page.locator('#jobs .take-play').first().waitFor({state: 'attached'});
    await page.locator('#' + anchor).waitFor();
    await prepare(page, anchor);
    await page.mouse.move(0, 0);
    const report = await page.evaluate(measure);
    assert.equal(report.rootSize, 16 * scale);
    assert.equal(report.page, 0, anchor);
    assert.deepEqual(report.overflow, [], anchor);
    if (anchor === 'jobs-title') await blindRound(page);
  }
  assert.deepEqual(errors, []);
  console.log({width, scale, locale: 'en', routes: routes.length, overflow: 0});
  await page.close();
}

try {
  for (const [width, scale] of [[320, 2], [320, 1], [1280, 2], [1280, 1]]) {
    await checkViewport(width, scale);
  }
} finally {
  await browser.close();
}
