import {uiText} from "./i18n.js";

const headings = {
  shot: "План", speech: "Речь", face: "Лица", body: "Фигуры", "body-count": "Люди (оценка)",
  object: "Предметы", interface: "Интерфейс", text: "Текст", change: "Зоны изменений",
  graphic: "Возможные графические вставки", note: "Заметка", depth: "Глубина",
};

/** Match a pinned phrase to the exact start first, then to the interval containing its position. */
export function inspectedCueStart(rows, target) {
  if (target?.kind !== "speech") return null;
  return rows.find(({startMs}) => startMs === (target.startMs ?? target.timeMs))?.startMs
    ?? rows.find(({startMs, endMs}) => startMs <= target.timeMs && target.timeMs < endMs)?.startMs
    ?? null;
}

/** Show explicit selection independently of the markers that follow the playhead. */
export function mountAnalysisInspector(find, {seek, expanded, onChange}) {
  const body = find("media-result").querySelector(".editor-inspector-body");
  const selection = find("editor-inspector-selection");
  const title = find("editor-inspector-selection-title");
  const time = find("editor-inspector-selection-time");
  const description = find("editor-inspector-selection-text");
  const seekButton = find("editor-inspector-selection-seek");
  const detail = find("editor-inspector-selection-detail");
  const list = find("media-segments");
  let mediaReady = false;
  let target;
  let highlighted;

  /** Keep the cue highlight after report refresh, scrolling only for an explicit navigation. */
  function syncCues(scroll = false, segments) {
    if (!target && !highlighted) return;
    const rows = [...list.querySelectorAll("[data-cue-start]")];
    const start = inspectedCueStart(rows.map(row => ({
      startMs: Number(row.dataset.cueStart), endMs: Number(row.dataset.cueEnd),
    })), target);
    if (start === null && target?.kind !== "speech" && target) {
      const at = rows.find(row => Number(row.dataset.cueStart) <= target.timeMs && target.timeMs < Number(row.dataset.cueEnd));
      markCue(at);
      return;
    }
    const row = start === null ? null : rows.find(item => Number(item.dataset.cueStart) === start);
    markCue(row);
    const updated = segments?.find(cue => cue.startMs === start)?.text;
    if (typeof updated === "string" && description.textContent !== updated) {
      description.textContent = updated;
      description.hidden = !updated;
    }
    if (scroll && row) {
      const bounds = body.getBoundingClientRect();
      const cue = row.getBoundingClientRect();
      if (cue.top < bounds.top) body.scrollTop -= bounds.top - cue.top;
      else if (cue.bottom > bounds.bottom) body.scrollTop += cue.bottom - bounds.bottom;
    }
  }

  /** Use aria-current on the cue control separately from screen-reader focus. */
  function markCue(row) {
    if (highlighted === row) return;
    highlighted?.removeAttribute("data-inspected");
    highlighted?.querySelector(".media-cue-stamp")?.removeAttribute("aria-current");
    highlighted = row;
    row?.setAttribute("data-inspected", "true");
    row?.querySelector(".media-cue-stamp")?.setAttribute("aria-current", "true");
  }

  /** Show the selected evidence and its available seek and detail actions. */
  function select(next) {
    if (!Number.isFinite(next?.timeMs) || next.timeMs < 0 || !Object.hasOwn(headings, next.kind)) return false;
    target = next;
    expanded();
    title.textContent = next.label || uiText(headings[next.kind]);
    const total = Math.floor(next.timeMs / 10);
    time.textContent = `${Math.floor(total / 6000)}:${String(Math.floor(total / 100) % 60).padStart(2, "0")}.${String(total % 100).padStart(2, "0")}`;
    description.textContent = next.text === next.label ? uiText(headings[next.kind]) : next.text ?? "";
    if (next.sampleId) body.scrollTop = 0;
    description.hidden = !description.textContent;
    seekButton.hidden = !mediaReady;
    seekButton.onclick = () => seek(next.timeMs);
    detail.hidden = !next.openDetails;
    detail.onclick = next.openDetails ? () => next.openDetails(detail) : null;
    selection.hidden = false;
    onChange(next);
    seek(next.timeMs);
    syncCues(!next.sampleId);
    return true;
  }

  return {
    select,
    syncCues,
    /** Enable seeking only while the selected source is playable. */
    setMedia(ready) {
      mediaReady = ready;
      seekButton.hidden = !ready;
    },
    /** Clear the previous source’s selection and scroll position. */
    reset() {
      target = undefined;
      markCue(null);
      selection.hidden = true;
      seekButton.onclick = detail.onclick = null;
      body.scrollTop = 0;
    },
  };
}
