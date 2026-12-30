import {uiText} from "./i18n.js";

/** Compare effective request flags, excluding the independent full-video contour layer. */
export function settingsKey(query, language) {
  const {face_contours, ...settings} = query;
  return JSON.stringify([language, settings]);
}

/** Keep the current file action available after leaving the settings tab. */
export function mountAnalysisRerun(find, {read, run, contours, reveal}) {
  const inline = find("media-contour-run");
  const stage = find("media-stage-contours");
  const repeat = find("media-stage-settings");
  const apply = find("media-settings-run");
  const note = find("media-contour-state");
  let baseline;
  let message;
  let showOnlyContours = false;

  /** Only a successful whole-file run acknowledges all settings. */
  function refresh() {
    const {file, busy, key, enabled, layer, tracing, canReveal, hasReport} = read();
    const video = file?.type.startsWith("video/") && hasReport;
    const ready = layer?.status === "ok" || layer?.status === "no-faces";
    const changed = baseline !== undefined && baseline !== key;
    showOnlyContours = !changed && video && enabled && !ready;
    find("media-stage-current").hidden = !file;
    find("media-stage-file").textContent = file?.name ?? "";
    find("media-contour-update").hidden = !video || !enabled;
    stage.hidden = !video;
    inline.disabled = stage.disabled = repeat.disabled = apply.disabled = busy || !file;
    stage.classList.toggle("primary", Boolean(showOnlyContours));
    repeat.classList.toggle("primary", changed);
    stage.textContent = uiText(ready ? "Пересчитать контуры" : "Построить контуры");
    inline.textContent = canReveal && !message ? uiText("К первому контуру") : stage.textContent;
    if (tracing) note.textContent = uiText("Строим контуры для всего видео…");
    else if (message) note.textContent = message;
    else if (layer?.status === "unavailable") note.textContent = uiText("Не удалось построить контуры.");
    else if (layer?.status === "no-faces") note.textContent = uiText("Во всём видео лица не обнаружены.");
    else if (ready) note.textContent = uiText("Контуры готовы.");
    else note.textContent = uiText("Только контуры. Расшифровка и другие слои сохранятся.");

    const bar = find("media-settings-update");
    bar.hidden = !file || !(changed || showOnlyContours);
    if (showOnlyContours) bar.dataset.contours = "true";
    else delete bar.dataset.contours;
    find("media-settings-state").textContent = showOnlyContours
      ? uiText`Контуры для всего видео · ${file.name}` : uiText`Настройки изменены · ${file?.name ?? ""}`;
    apply.textContent = showOnlyContours ? stage.textContent : uiText("Применить настройки");
  }

  inline.onclick = () => read().canReveal && !message ? reveal() : contours();
  stage.onclick = contours;
  repeat.onclick = run;
  apply.onclick = () => showOnlyContours ? contours() : run();
  for (const id of ["media-analysis-options", "media-speech-language", "media-stage-options"]) {
    find(id).addEventListener("change", refresh);
  }
  find("media-preview").addEventListener("loadedmetadata", refresh);
  find("media-speaker-count").addEventListener("input", refresh);
  return {
    refresh,
    commit(key) { baseline = key; message = ""; refresh(); },
    feedback(value) { message = value; refresh(); },
  };
}

export const ANALYSIS_STAGE_CHOICES = [
  ["speech", "Речь и таймкоды"], ["audio", "Музыка, фон и интонация"],
  ["visual", "Лица и говорящие в кадре"], ["people", "Фигуры и взгляд"],
  ["scene", "Надписи, предметы и камера"], ["voice", "Голосовые профили"],
  ["object_review", "Сверка предметов по ракурсам"],
];
const STATES = {
  done: "Готово", reused: "Из кэша", pending: "Ещё не выполнен",
  invalidated: "Нужен пересчёт", failed: "Ошибка",
  skipped: "Пропущен", partial: "Частично", running: "В работе",
};

// Ordinary uploads publish worker measurements instead of the selective stage report.
// Audio extraction alone does not prove that speech recognition finished.
const PRIMARY_STEP = {
  speech: "whisper", audio: "audio-layers", visual: "light-asd", people: "person-layer",
  scene: "scene", voice: "voice-profiles", object_review: "object-review",
};

/** Explicit invalidations and pending states take precedence over worker history. */
export function reportedStage(report, id) {
  const explicit = report?.analysisStages?.[id];
  if (explicit != null) return explicit;
  if (!Array.isArray(report?.pipeline?.stages)) return;
  const row = report.pipeline.stages.find(step => step?.stage === PRIMARY_STEP[id]);
  if (row?.state === "done" && row.cacheHit) return {...row, state: "reused"};
  return row;
}

/** Validate a bounded stage selection before serializing it to the shared API. */
export function stageSelectionQuery(selected, force = false) {
  if (selected === null) return {};
  const allowed = new Set(ANALYSIS_STAGE_CHOICES.map(([id]) => id));
  if (!Array.isArray(selected) || selected.some(id => !allowed.has(id)) || new Set(selected).size !== selected.length) {
    throw new Error("Invalid analysis stage selection");
  }
  const value = selected.join(",");
  return {selected_stages: value, ...(force ? {force_stages: value} : {})};
}

/** Match a manual speaker choice only to the unchanged source cue, never a nearby new phrase. */
export function speakerEditKey(cue) {
  return JSON.stringify([cue.startMs, cue.endMs, cue.text]);
}

/** Carry explicit user choices into a retained-source rerun without pinning automatic model labels. */
export function retainedSpeakerEdits(report) {
  const edits = new Map();
  for (const cue of report?.segments ?? []) {
    if (cue.speakerNumberEvidence?.source === "user" && Number.isSafeInteger(cue.speakerNumber)
        && cue.speakerNumber > 0) edits.set(speakerEditKey(cue), String(cue.speakerNumber));
  }
  return edits;
}

/**
 * Mount the existing settings-style native controls for partial analysis.
 * The host owns the source and execution; this panel only selects stages and shows server states.
 * @param {function(string):HTMLElement} find Host element lookup.
 * @param {function(string[], boolean):Promise<void>} run Execute selected IDs, optionally bypassing their cache.
 * @returns {object} Source/busy/report setters and the selection query for a new upload.
 */
export function mountAnalysisStageSelection(find, run) {
  const manual = find("media-stage-manual");
  const list = find("media-stage-choices");
  const start = find("media-stage-run");
  const force = find("media-stage-force");
  const sourceNote = find("media-stage-source-note");
  const controls = new Map();
  let busy = false;
  let hasSource = false;

  /** Apply source availability and global work ownership without altering saved selections. */
  function refresh() {
    manual.disabled = busy;
    for (const {check, repeat} of controls.values()) {
      check.disabled = busy;
      repeat.disabled = busy || !hasSource;
    }
    const empty = !selected().length;
    start.disabled = force.disabled = busy || !hasSource || empty;
    sourceNote.hidden = hasSource;
  }

  function selected() {
    return [...controls].filter(([, row]) => row.check.checked).map(([id]) => id);
  }

  for (const [id, label] of ANALYSIS_STAGE_CHOICES) {
    const row = document.createElement("div");
    row.className = "media-stage-choice";
    row.dataset.stage = id;
    const field = document.createElement("label");
    field.className = "inline-check";
    const check = document.createElement("input");
    check.type = "checkbox";
    check.checked = id !== "object_review";
    check.value = id;
    check.addEventListener("change", () => { manual.checked = true; refresh(); });
    field.append(check, document.createTextNode(uiText(label)));
    const state = document.createElement("small");
    state.className = "muted";
    state.textContent = uiText("Ещё не выполнен");
    const repeat = document.createElement("button");
    repeat.type = "button";
    repeat.className = "studio-icon media-stage-repeat";
    repeat.textContent = "↻";
    const hint = `${uiText("Пересчитать этап")}: ${uiText(label)}`;
    repeat.setAttribute("aria-label", hint);
    repeat.title = hint;
    repeat.addEventListener("click", () => { if (!busy && hasSource) run([id], true); });
    row.append(field, state, repeat);
    controls.set(id, {check, state, repeat});
    list.append(row);
  }
  start.addEventListener("click", () => { if (!start.disabled) run(selected(), false); });
  force.addEventListener("click", () => { if (!force.disabled) run(selected(), true); });
  refresh();

  return {
    query: () => stageSelectionQuery(manual.checked ? selected() : null),
    setBusy(value) { busy = Boolean(value); refresh(); },
    setSource(value) { hasSource = Boolean(value); refresh(); },
    /** Show authoritative completion separately from a user's next selection. */
    setReport(report) {
      for (const [id, {state}] of controls) {
        const info = reportedStage(report, id);
        const value = typeof info === "string" ? info : info?.state;
        state.textContent = uiText(STATES[value] ?? "Ещё не выполнен");
        state.dataset.state = value ?? "pending";
        state.title = typeof info?.reason === "string" ? info.reason : "";
      }
    },
  };
}
