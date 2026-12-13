import {uiText, whisperLanguageName} from "./i18n.js";

/** Multiple local slots can point to the same global TTS override. Prefer its own native slot. */
export function synthesisEngines(engines) {
  const rows = new Map();
  for (const [id, model] of Object.entries(engines)) {
    if (id === "external") continue;
    const key = model.actualProvider || "builtin." + id;
    if (rows.has(key) && key !== "builtin." + id) continue;
    const name = key.startsWith("builtin.") ? engines[key.slice(8)]?.name || key.slice(8) : key;
    rows.set(key, {id, model, name, key});
  }
  return [...rows.values()];
}

/** Start with one available model. Never add engines or swap providers during polling. */
export function reconcileModels(selected, previous, engines, reset) {
  const ready = synthesisEngines(engines).filter(row => row.model.ready);
  if (reset) return new Set(ready.slice(0, 1).map(row => row.id));
  const keep = new Set();
  for (const id of selected) {
    const prior = previous?.[id]?.actualProvider || "builtin." + id;
    if (ready.some(row => row.id === id && row.key === prior)) keep.add(id);
  }
  return keep;
}

/** Bound a trial to the first sentence or a word boundary. Never split a long token. */
export function trialText(input, language) {
  const text = input.trim();
  if (!text) return "";
  let first;
  if (typeof Intl.Segmenter === "function") {
    const segments = new Intl.Segmenter(language, {granularity: "sentence"}).segment(text);
    first = segments[Symbol.iterator]().next().value.segment.trim();
  } else {
    first = text.split(/(?<=[.!?…])\s+|\n/u)[0];
  }
  if (first.length <= 120) return first;
  const words = first.slice(0, 121).replace(/\s*\S*$/u, "").trim();
  return words.length <= 120 ? words : "";
}

/** Preview a saved reference locally, independently of queueing or changing the profile. */
export function mountSynthesisSetup(find, reportError) {
  const sample = find("synthesis-sample");
  const listen = find("synthesis-listen");
  const mode = find("external-tts-mode");
  let sampleId;
  let previousMode;
  let lastText;
  let language;
  let excerpt = "";
  /** Reflect play, pause and natural end on the same accessible button. */
  function showPlayback() {
    listen.textContent = sample.paused ? uiText("Прослушать образец") : uiText("Пауза");
  }
  sample.onplay = sample.onpause = showPlayback;
  listen.onclick = () => {
    if (!sample.paused) return sample.pause();
    if (!sampleId) return;
    if (!sample.hasAttribute("src")) sample.src = "/media/" + encodeURIComponent(sampleId) + ".wav";
    sample.play().catch(error => {
      if (error.name !== "AbortError") reportError(error.message);
    });
  };

  /** Preserve typed scripts across navigation and keep the preview bound to this language. */
  return function syncSetup(state, selection, working, missing) {
    const names = [];
    for (const row of synthesisEngines(state.data?.engines || {})) {
      if (selection.payload.models.includes(row.id)) names.push(row.name);
    }
    if (selection.payload.externalTts) {
      const {model, voice} = selection.payload.externalTts;
      names.push(`${model} / ${voice}`);
    }
    find("synthesis-hint").textContent = state.data ? missing || uiText`Выбрано для синтеза · ${names.join(" + ")}` : "";
    if (mode.value !== previousMode) {
      find("external-tts-options").open = mode.value !== "local";
      const help = {
        local: uiText("Локальный профиль"),
        external: uiText("VoiceStudio или другой сервис"),
        mixed: uiText("Сравнить локальный и внешний голос"),
      };
      find("synthesis-mode-info").textContent = help[mode.value];
      previousMode = mode.value;
    }
    const profile = state.data?.voiceCatalog?.find(row => row.version === state.profile);
    const nextId = selection.local && profile?.previewId;
    if (sampleId !== nextId) {
      sample.pause();
      sample.removeAttribute("src");
      sampleId = nextId;
      listen.hidden = !sampleId;
      showPlayback();
    }
    const script = find("test-text");
    if (lastText !== script.value || language !== state.language) {
      language = state.language;
      lastText = script.value;
      excerpt = trialText(lastText, language);
      find("synthesis-count").textContent = lastText.length + " / " + script.maxLength;
      find("synthesis-language").textContent = whisperLanguageName(language);
    }
    const preview = find("synthesis-preview");
    preview.hidden = !excerpt || excerpt === lastText.trim();
    preview.disabled = preview.hidden || working || Boolean(missing);
    const hint = find("synthesis-probe-text");
    hint.hidden = preview.hidden;
    hint.textContent = preview.hidden ? "" : uiText`Проба по одному дублю · «${excerpt}»`;
    find("synthesis-local-models").hidden = !selection.local;
    const inputs = find("engines").querySelectorAll("input");
    for (const input of inputs) input.disabled = working || !state.data?.engines[input.value]?.ready;
    find("synthesis-compare").disabled = working || inputs.length < 2;
  };
}
