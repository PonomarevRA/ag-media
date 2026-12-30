import {uiText} from "./i18n.js";
import {openCueRange} from "./editor-range.js";

/** Treat pasted text as a literal phrase, tolerating line breaks between words. */
export function cuePattern(query) {
  const words = query.trim().split(/\s+/u);
  if (!words[0]) return null;
  const literal = words.map(word => word.replace(/[.*+?^$()|[\]{}\\]/gu, "\\$&"));
  return new RegExp(literal.join("\\s+").replace(/[ёе]/giu, /[ёе]/u.source), "giu");
}

/** Ranges may cross linked names. Never replace a text node or disrupt a pending edit. */
function highlightText(node, matches, highlights) {
  const walker = node.ownerDocument.createTreeWalker(node, NodeFilter.SHOW_TEXT);
  let offset = 0;
  let text;
  let index = 0;
  while (index < matches.length && (text = walker.nextNode())) {
    const limit = offset + text.length;
    while (index < matches.length && matches[index].index < limit) {
      const match = matches[index];
      const end = match.index + match[0].length;
      const range = node.ownerDocument.createRange();
      range.setStart(text, Math.max(0, match.index - offset));
      range.setEnd(text, Math.min(end, limit) - offset);
      highlights.add(range);
      if (end > limit) break;
      index++;
    }
    offset = limit;
  }
}

/** Search the visible transcript, retaining all chat rows and the complete export. */
export function mountCueSearch(find, list, select) {
  const toggle = find("cue-search-toggle");
  const bar = find("cue-search");
  const input = find("cue-query");
  const count = find("cue-search-count");
  const previous = find("cue-previous");
  const next = find("cue-next");
  const range = find("cue-range");
  const video = find("media-preview");
  const hits = [];
  let active = -1;

  /** Report matching cues, not the number of repeated words inside one cue. */
  function report() {
    previous.disabled = next.disabled = hits.length === 0;
    range.hidden = video.hidden || !video.videoWidth || !Number.isFinite(video.duration);
    range.disabled = !hits.length;
    if (!input.value.trim()) count.value = "";
    else if (!hits.length) count.value = uiText("Совпадений нет");
    else if (active < 0) count.value = uiText("Найдено фраз") + " · " + hits.length;
    else count.value = (active + 1) + " / " + hits.length;
  }

  /** Index only on demand, retaining a selected cue across incremental report updates. */
  function refresh(keepSelection = true) {
    toggle.hidden = !list.childElementCount;
    const retained = keepSelection ? hits[active]?.dataset.cueStart : undefined;
    for (const row of hits) delete row.dataset.match;
    hits.length = 0;
    active = -1;
    const registry = globalThis.CSS?.highlights;
    registry?.delete("transcript-hit");
    const pattern = cuePattern(input.value);
    if (pattern && !bar.hidden) {
      const highlights = registry && globalThis.Highlight ? new Highlight() : null;
      for (const row of list.children) {
        const speech = row.querySelector(".transcript-message-speech");
        if (!speech) continue;
        const matches = [...speech.textContent.matchAll(pattern)];
        if (!matches.length) continue;
        if (retained === row.dataset.cueStart) active = hits.length;
        row.dataset.match = "true";
        hits.push(row);
        if (highlights) highlightText(speech, matches, highlights);
      }
      if (highlights) registry.set("transcript-hit", highlights);
    }
    report();
  }

  /** Use the same selection path as a time stamp. Typing alone never seeks. */
  function move(delta) {
    if (!hits.length) return;
    if (active < 0) active = delta > 0 ? 0 : hits.length - 1;
    else active = (active + hits.length + delta) % hits.length;
    const row = hits[active];
    const startMs = Number(row.dataset.cueStart);
    select({kind: "speech", timeMs: startMs, startMs, endMs: Number(row.dataset.cueEnd),
      text: row.querySelector(".transcript-message-speech").textContent});
    report();
  }

  /** Discard the query on source replacement, restoring focus only on explicit close. */
  function reset() {
    bar.hidden = true;
    input.value = "";
    toggle.setAttribute("aria-expanded", "false");
    refresh(false);
  }

  /** Keep keyboard users on the same toolbar when dismissing search. */
  function close() {
    reset();
    toggle.focus({preventScroll: true});
  }

  toggle.onclick = () => {
    if (!bar.hidden) return close();
    bar.hidden = false;
    toggle.setAttribute("aria-expanded", "true");
    input.focus({preventScroll: true});
    report();
  };
  input.oninput = () => refresh(false);
  find("cue-search-close").onclick = close;
  previous.onclick = () => move(-1);
  next.onclick = () => move(1);
  range.onclick = () => {
    if (active < 0) move(1);
    const row = hits[active];
    if (row) openCueRange(video, Number(row.dataset.cueStart), Number(row.dataset.cueEnd));
  };
  video.addEventListener("loadedmetadata", report);
  bar.onkeydown = event => {
    if (event.isComposing || event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.key === "Escape") close();
    else if (event.key === "Enter" && event.target === input) move(event.shiftKey ? -1 : 1);
    else return;
    event.preventDefault();
    event.stopPropagation();
  };
  return {refresh, reset};
}
