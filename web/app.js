import {apiText, installInterfaceLocale, uiLocale, uiText, whisperLanguageChoices, whisperLanguageName} from "./i18n.js";
import {monitorTape, TrackDeck} from "./deck.js";
import {ProcessingPanel} from "./processing.js";
import {mountPlayer} from "./player.js";
import {externalQualitySummary, mountExternalTts} from "./external-tts.js";
import {mountTrialWorkspace} from "./trial-workspace.js";
import {mountTrialCatalog, mountSynthesisSetup, reconcileModels, synthesisEngines, trialText} from "./synthesis-setup.js";
import {mountPronunciation} from "./pronunciation.js";
import {mountProsodyPilot, mountStressComparison, stressTakeLabel} from "./stress-comparison.js";
import {mountEditorWorkspace} from "./editor-workspace.js";
import {mountMediaTranscript} from "./media-transcript.js";
import {readAnalysisStream} from "./video-analysis.js";
import {mountStudioWebMcp} from "./web-mcp.js";
import {openMorphemeGraph, renderBlocks} from "./morpheme-graph.js";

import {attachStudioIcon} from "./studio-icons.js";
import {mountStudioNavigation} from "./studio-navigation.js";
import {installStudioDesign} from "./studio-design.js";
import {mountStudioSettings} from "./studio-settings.js";
import {mountStudioStorage} from "./studio-storage.js";
import {createAutoMap} from "./auto-synthesis.js";
import {reportMatches, showVoiceReferenceReport} from "./voice-enrollment.js";
import {mountVoiceCatalog, voiceProfileLabel} from "./voice-catalog.js";
import {mountAccentProfiles} from "./voice-accent-profiles.js";
import {startReferencePreview} from "./reference-live.js";
import {mountStudioDocs} from "./studio-docs.js";
import {mountVoiceTakes} from "./voice-takes.js";
import {mountDubComparison} from "./dub-comparison.js";

const byId = id => document.getElementById(id);
const state = {data: null, language: "ru", refs: new Set(), models: new Set(),
  checkpoints: {}, assembly: [], blocks: [], profile: 0, audio: null, previewUrl: null,
  referenceBatchNumbers: new Set(), referenceBatchReview: [],
  busy: false, toolsCaptureRevision: 0};
const headerLanguage = installInterfaceLocale(document, () =>
  Boolean(state.audio || byId("media-preview").hasAttribute("src") || !byId("media-dub").hidden ||
    (state.data && byId("test-text").value !== state.data.testText)));
installStudioDesign(document);
const navigation = mountStudioNavigation(byId);
mountStudioDocs(byId);
const previewPlayer = mountPlayer(byId("preview"), uiText("Прослушивание записи"));
previewPlayer.root.hidden = true;
const catalogAudio = byId("voice-catalog-preview");
const catalogPlayer = mountPlayer(catalogAudio, uiText("Прослушивание голосового образца"));
catalogPlayer.root.hidden = true;
const catalogView = mountVoiceCatalog(byId, selectVoiceProfile, profile => {
  catalogPlayer.setSource(`/media/${profile.previewId}.wav`);
  catalogAudio.play().catch(error => notice(error.message, true));
});
mountAccentProfiles(byId, request, refresh);
const deck = new TrackDeck(() => processing.syncTracks());
const takes = mountVoiceTakes(byId, removeTakes, deck.audio, {
  request, stop: () => trials.stop(), save: item => trials.save(item),
});
const externalTts = mountExternalTts(byId, request, syncButtons);
const syncSetup = mountSynthesisSetup(byId, message => notice(message, true));
const dictionary = mountPronunciation(byId, request, syncButtons);
mountDubComparison(byId, request, [byId("takes-audio"), deck.audio]);
document.addEventListener("studio-design-change", () => deck.draw());
const processing = new ProcessingPanel(deck, () => state.language, syncButtons);
const trialCatalog = mountTrialCatalog(byId, request, () => {
  renderEngines();
  syncButtons();
}, message => notice(message, true));
const trials = mountTrialWorkspace(byId, {state, request, deck, processing, syncTrackChoices,
  modelsChanged() { renderEngines(); syncButtons(); },
  reportError(message) { notice(message, true); },
});
const jobNames = {queued: uiText("В очереди"), running: uiText("В работе"), done: uiText("Готово"), failed: uiText("Ошибка")};
const autoMap = createAutoMap(byId("auto-map"), audioPlayer, id => act(async () => {
  await request("auto-stop", {id});
  await refresh();
}));
const renderStress = mountStressComparison({request, refresh, act, compare: compareTracks});
const renderProsodyPilot = mountProsodyPilot(request, compareTracks);
const mediaTools = mountMediaTranscript(request, () => state.language, dictionary);
mountEditorWorkspace(document);
const settings = mountStudioSettings(byId, request, {
  materialUrl, openMaterial: openSavedMaterial, dismissMaterial: mediaTools.dismissMaterial,
  context: () => ({language: state.language, recordings: state.data?.recordings || []}),
  installed: () => refresh().catch(error => notice(error.message, true)),
  tryModel: provider => act(async () => {
    await refresh();
    const current = synthesisEngines(state.data.engines).find(row => row.key === provider && row.model.ready);
    if (!current) throw new Error(uiText("Модель сейчас недоступна. Обновите каталог."));
    byId("external-tts-mode").value = "local";
    byId("external-tts-mode").dispatchEvent(new Event("change"));
    if (!byId("synthesis-compare").checked) state.models.clear();
    state.models.add(current.id);
    renderEngines();
    showPage("/", "compare-title", true);
  }),
});
const storage = mountStudioStorage(byId, request);
const transcriptionLanguages = loadTranscriptionLanguages();
const engineDescriptions = {qwen: uiText("Первая выбранная запись с текстом"),
  omnivoice: uiText("Первая выбранная запись с текстом"),
  chatterbox: uiText("Первая выбранная запись"), f5: uiText("Первая выбранная запись"), fish: uiText("Первые пять записей с текстом"), coqui: uiText("Первые пять выбранных записей")};

function element(tag, text, properties = {}) {
  const node = Object.assign(document.createElement(tag), properties);
  if (text) node.textContent = text;
  return node;
}

/** Populate both file-language pickers from the same catalogue the server validates. */
async function loadTranscriptionLanguages() {
  try {
    const {languages} = await request("transcription-languages");
    if (!Array.isArray(languages)) return;
    const other = whisperLanguageChoices(languages.filter(code => /^[a-z]{2,3}$/.test(code) && !["ru", "en"].includes(code)));
    for (const id of ["media-speech-language", "settings-material-language"]) {
      const select = byId(id);
      const selected = select.value;
      const group = select.querySelector("optgroup");
      group.replaceChildren(...other.map(code => element("option", whisperLanguageName(code), {value: code})));
      if ([...select.options].some(option => option.value === selected)) select.value = selected;
    }
  } catch {
    // The initial Russian, English and frequently tested choices are still available.
  }
}

function notice(message, error = false) {
  byId("status").textContent = message;
  byId("status").dataset.error = String(error);
}

async function request(path, body, extra = {}) {
  const {text, onProgress, signal, language = state.language, ...flags} = extra;
  const query = new URLSearchParams({lang: language, ...flags});
  const headers = {"X-Voice-Studio": "1"};
  if (text !== undefined) headers["X-Voice-Transcript"] = encodeURIComponent(text);
  const options = body === undefined ? {} : {method: "POST", headers};
  if (body instanceof Blob) options.body = body;
  else if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  if (onProgress) query.set("progress", "1");
  if (signal) options.signal = signal;
  const response = await fetch(`/api/${path}?${query}`, options);
  if (!response.ok) throw new Error(apiText((await response.json()).error) || uiText("Запрос не выполнен."));
  if (onProgress) return readAnalysisStream(response, onProgress);
  return ["export", "video-preview", "video-export", "video-dub", "video-dub-preview", "person-masks"].includes(path) ? response.blob() : response.json();
}

/** Create a player for a stored WAV with its known server duration. */
function audioPlayer(id, name, seconds) {
  const audio = element("audio", "", {preload: "none", src: `/media/${id}.wav`});
  return mountPlayer(audio, name, seconds).root;
}

function choice(text, checked, disabled, callback) {
  const label = element("label");
  const input = element("input", "", {type: "checkbox", checked, disabled});
  input.onchange = () => callback(input);
  label.append(input, document.createTextNode(text));
  return label;
}

function fillSelect(select, options, value) {
  select.replaceChildren(...options.map(([key, text]) => element("option", text, {value: key})));
  select.value = value;
  if (select.selectedIndex < 0) select.selectedIndex = 0;
}

/** A position and duration distinguish recordings whose transcripts start the same way. */
function recordingName(item, index) {
  const kind = item.evaluation_only ? uiText("Проверка") : uiText("Запись");
  return uiText`${kind} ${index + 1} · ${item.seconds.toFixed(1)} с`;
}

/** Render a titled icon-only action using the Studio's shared hint and keylines. */
function iconAction(node, icon, label) {
  node.classList.add("studio-icon", "studio-quiet-action");
  node.dataset.icon = icon;
  node.setAttribute("data-hint", "");
  node.setAttribute("aria-label", label);
  attachStudioIcon(node);
  return node;
}

/** List the saved versions and the loose-work filter for the active language. */
function libraryProfileOptions() {
  return [["all", uiText("Все профили")], ["loose", uiText("Без профиля")],
    ...state.data.profiles.map(profile => [String(profile.version), voiceProfileLabel(profile)])];
}

/** Render actual providers once, keeping the native request slot as the form value. */
function renderEngines() {
  const expanded = new Set();
  for (const details of byId("engines").querySelectorAll(".trial-specs[open]")) {
    expanded.add(details.closest(".engine").querySelector("input").value);
  }
  const cards = [];
  const rows = synthesisEngines(state.data.engines);
  const compare = byId("synthesis-compare");
  const readyCount = rows.filter(row => row.model.ready).length;
  if (readyCount < 2) compare.checked = false;
  compare.parentElement.hidden = readyCount < 2;
  byId("synthesis-install").hidden = readyCount > 0 && readyCount === rows.length;
  if (!readyCount) cards.push(element("p", uiText("Для этого языка нет готовых моделей."), {className: "muted"}));
  for (const row of rows) {
    const {id, model, name, key} = row;
    const card = element("section", "", {className: "engine"});
    card.dataset.agWidth = "fill";
    const label = choice(name, state.models.has(id), !model.ready, input => {
      if (!compare.checked) state.models.clear();
      if (input.checked) state.models.add(id);
      else state.models.delete(id);
      syncButtons();
    });
    const control = label.querySelector("input");
    control.type = compare.checked ? "checkbox" : "radio";
    control.name = "synthesis-model";
    control.value = id;
    control.setAttribute("aria-describedby", "engine-status-" + id);
    card.append(label, element("small", apiText(model.reason), {
      id: "engine-status-" + id, className: model.ready ? "ready" : "engine-reason",
    }));
    const native = key === "builtin." + id;
    if (native && engineDescriptions[id]) card.append(element("small", engineDescriptions[id]));
    if (native && !model.ready && settings.installers.has(id)) {
      const install = element("button", uiText("Проверить пакет"), {type: "button"});
      install.onclick = () => settings.installers.inspect(id);
      card.append(install);
    }
    if (native && id === "chatterbox") {
      card.append(element("small", uiText("Пилот · лицензия MLX-токенизатора требует подтверждения для поставки")));
    }
    const versions = state.data.checkpoints.filter(item => item.model === id);
    if (native && versions.length && id !== "fish") {
      const label = element("label", uiText("Веса модели"), {className: "select-field weights-field"});
      const select = element("select", "", {id: `weights-${id}`});
      label.htmlFor = select.id;
      select.setAttribute("aria-label", uiText`Веса ${name}`);
      fillSelect(select, [["", uiText("Базовые веса")], ...versions.map(item => [item.id, uiText`Профиль v${item.profile}`])],
        state.checkpoints[id] || "");
      select.onchange = () => { state.checkpoints[id] = select.value; syncButtons(); };
      label.append(select);
      card.append(label);
    }
    trialCatalog.decorate(card, row);
    addModelDetails(card, expanded.has(id));
    cards.push(card);
  }
  byId("engines").replaceChildren(...cards);
}

/** Keep the model list compact while preserving open measurements between refreshes. */
function addModelDetails(card, open) {
  const details = element("details", "", {className: "trial-specs"});
  const size = card.querySelector(".trial-model-size");
  const more = element("summary", size?.textContent || uiText("О модели"));
  const info = card.querySelectorAll(":scope > small:not([id], .trial-model-override)");
  if (info.length) {
    size?.remove();
    details.append(more, ...info);
    details.open = open;
    card.append(details);
  }
}

// A catalogue choice changes only this form. Recheck availability after settings edits.
window.addEventListener("ag-trial-model", event => act(async () => {
  const id = event.detail.id;
  await refresh();
  const rows = synthesisEngines(state.data.engines);
  if (!rows.some(row => row.id === id && row.key === "builtin." + id && !row.model.actualProvider && row.model.ready)) {
    throw new Error(uiText("Модель недоступна для выбранного языка или настроек."));
  }
  state.models.add(id);
  if (byId("external-tts-mode").value === "external") byId("external-tts-mode").value = "mixed";
  byId("synthesis-compare").checked = true;
  renderEngines();
  showPage("/", "compare-title", true);
}));
window.addEventListener("ag-trial-providers", () => showPage("/settings", "mods-providers", true));

byId("synthesis-compare").onchange = event => {
  if (!event.target.checked) state.models = new Set([...state.models].slice(0, 1));
  renderEngines();
  syncButtons();
};

/** Render the page of saved takes with its active filters and latest recordings first. */
function renderHistory() {
  const recordings = state.data.recordings;
  const search = byId("history-search").value.trim().toLocaleLowerCase().replaceAll("ё", "е");
  const kind = byId("history-kind").value;
  const scope = byId("history-profile").value;
  const groups = new Map();
  const memberships = new Map();
  for (const profile of state.data.profiles) {
    for (const id of JSON.parse(profile.refs)) {
      if (!memberships.has(id)) memberships.set(id, []);
      memberships.get(id).push(String(profile.version));
    }
  }
  for (const [index, item] of recordings.entries()) {
    if (kind !== "all" && Boolean(item.evaluation_only) !== (kind === "evaluation")) continue;
    if (!item.text.toLocaleLowerCase().replaceAll("ё", "е").includes(search)) continue;
    const versions = memberships.get(item.id) || ["loose"];
    if (scope !== "all" && !versions.includes(scope)) continue;
    const group = scope === "all" ? versions[0] : scope;
    const row = element("li", "", {className: "take"});
    const name = recordingName(item, index);
    const header = element("div", "", {className: "list-entry-heading"});
    header.dataset.agWidth = "content";
    header.dataset.agWidthMinEm = "7";
    header.append(element("strong", name));
    const prompt = state.data.referenceScript?.prompts.find(prompt => prompt.id === item.reference_prompt);
    if (prompt) header.append(element("span", uiText(prompt.label), {className: "muted"}));
    if (item.created) {
      const when = new Date(item.created.replace(" ", "T") + "Z");
      header.append(element("time", when.toLocaleString(uiLocale, {dateStyle: "medium", timeStyle: "short",
        timeZone: "Europe/Moscow"}), {dateTime: when.toISOString(), className: "muted"}));
    }
    const source = item.evaluation_only ? null :
      choice(uiText("В профиль"), state.refs.has(item.id), false, input => {
        if (input.checked && state.refs.size >= 500) {
          input.checked = false;
          notice(uiText("В один профиль можно включить до 500 записей."), true);
          return;
        }
        if (input.checked) state.refs.add(item.id);
        else state.refs.delete(item.id);
        state.profile = 0;
        catalogView.render(state.data.voiceCatalog || [], 0);
        updateSampleCount();
        renderVoiceReport();
        renderTraining();
        syncButtons();
      });
    if (source) {
      source.className = "profile-choice-toggle";
      source.querySelector("input").setAttribute("aria-label", uiText`В профиль — ${name}`);
      header.append(source);
    }
    row.append(header, element("p", item.text, {className: "take-transcript"}), audioPlayer(item.id, name, item.seconds));
    const actions = element("div", "", {className: "actions entry-actions"});
    actions.dataset.agWidth = "content";
    actions.dataset.agWidthMinEm = "7";
    const use = iconAction(element("button", "", {type: "button", className: "history-use"}),
      "sparkles", uiText("Использовать для синтеза"));
    use.onclick = () => {
      chooseComparison(item.id);
      showPage("/", "compare-title", true);
    };
    const compare = trackChoice(item.id, name + " · " + item.text.slice(0, 42));
    compare.addEventListener("change", event => {
      if (event.target.checked) showPage("/", "track-title", true);
    });
    const remove = iconAction(removeButton("", "recording", item.id), "trash", uiText`Удалить запись — ${name}`);
    remove.hidden = versions[0] !== "loose";
    actions.append(use, compare, remove);
    row.append(actions);
    if (!groups.has(group)) groups.set(group, []);
    groups.get(group).unshift(row);
  }
  const list = byId("recordings");
  const openGroups = new Map([...list.querySelectorAll("details[data-profile]")].map(node => [node.dataset.profile, node.open]));
  list.replaceChildren();
  for (const [key, name] of [...libraryProfileOptions().slice(2), ["loose", uiText("Без профиля")]]) {
    const takes = groups.get(key);
    if (!takes) continue;
    const newest = String(state.data.profiles[0]?.version ?? "loose");
    const details = element("details", "", {open: Boolean(search) || scope !== "all" || (openGroups.get(key) ?? key === newest)});
    details.dataset.profile = key;
    const entries = element("ul", "", {className: "stack studio-list"});
    entries.append(...takes);
    details.append(element("summary", `${name} · ${takes.length}`), entries);
    const group = element("li", "", {className: "voice-library-group"});
    group.append(details);
    list.append(group);
  }
  const empty = byId("recordings-empty");
  empty.hidden = Boolean(groups.size);
  empty.textContent = recordings.length ? uiText("По этим фильтрам записей нет.") : uiText("Здесь появятся сохранённые записи.");
}

/** Mirror the active profile size in the studio. */
function updateSampleCount() {
  const count = state.data.recordings.filter(item => !item.evaluation_only).length;
  byId("sample-count").textContent = uiText`Выбрано ${state.refs.size} из ${count} записей корпуса`;
}

function renderRecordings() {
  updateSampleCount();
  const profileFilter = byId("history-profile");
  const resultFilter = byId("jobs-profile-filter");
  for (const select of [profileFilter, resultFilter]) {
    const options = libraryProfileOptions();
    fillSelect(select, options, options.some(([key]) => key === select.value) ? select.value : "all");
  }
  if (!byId("history-page").hidden) renderHistory();
  catalogView.render(state.data.voiceCatalog || [], state.profile);
  renderReading();
  renderVoiceReport();
  renderTraining();
}

/** Show a saved review or a review of the live selection. */
function renderVoiceReport(open = false) {
  const raw = state.data.profiles.find(row => row.version === state.profile)?.reference_report;
  const report = reportMatches(state.referenceReport, state.refs) ? state.referenceReport : raw ? JSON.parse(raw) : null;
  showVoiceReferenceReport(byId, report, state.data.recordings, state.data.referenceScript?.prompts || [], {open});
  if (!report && state.refs.size > state.data.referenceTakeLimit) {
    byId("voice-reference-status").textContent = uiText`Для сравнения выбери до ${state.data.referenceTakeLimit} записей.`;
  }
}

/** Compare transcripts without treating capitalization or punctuation as content changes. */
function comparableReading(text) {
  return (text || "").toLowerCase().replaceAll("ё", "е").replace(/[^\p{L}\p{N}]+/gu, " ").trim();
}

/** Resolve the recording guide selection independently of the legacy corpus. */
function activeReferencePrompt() {
  if (byId("reading-mode").value !== "voice-reference") return null;
  return state.data?.referenceScript?.prompts[Number(byId("story-part").value)] || null;
}

/** Select the continuous reference workflow only in the voice recorder. */
function batchReferenceMode() {
  return location.pathname !== "/tools" && byId("reading-mode").value === "voice-reference-batch";
}

/** Print numbered text and delivery directions as separate, accessible rows. */
function renderNumberedReference(prompts) {
  const list = byId("numbered-voice-script");
  list.replaceChildren(...prompts.map(prompt => {
    const row = element("li");
    row.append(element("strong", uiText(prompt.label)),
      element("p", uiText(prompt.hint), {className: "muted"}), element("p", prompt.text));
    return row;
  }));
}

/** Present uncertain boundaries for listening and explicit confirmation. */
function renderReferenceBatchReview() {
  const panel = byId("reference-batch-review");
  panel.hidden = !batchReferenceMode() || !state.referenceBatchReview.length;
  byId("reference-batch-review-list").replaceChildren(...state.referenceBatchReview.map(row => {
    const listen = element("button", uiText`Слушать с начала реплики ${row.number}`, {type: "button"});
    listen.onclick = () => {
      const audio = byId("preview");
      audio.currentTime = row.startMs / 1000;
      audio.play().catch(error => notice(error.message, true));
    };
    const confirm = element("button", uiText("Подтвердить текст и сохранить"), {type: "button"});
    confirm.dataset.confirmReference = row.number;
    confirm.onclick = () => act(() => saveReferenceBatch(row.number));
    const item = element("li");
    const controls = element("div", "", {className: "actions"});
    controls.append(listen, confirm);
    item.append(element("strong", uiText`Реплика ${row.number}`), element("p", row.text),
      element("p", uiText`Whisper услышал: ${row.heard}`, {className: "muted"}), controls);
    return item;
  }));
}

/** Return the words shown on the recorder screen. */
function activeReading() {
  const reference = activeReferencePrompt();
  if (reference) return reference.text;
  const story = state.data?.readingStory;
  const mode = byId("reading-mode").value;
  if (story && mode === "story-full") return story.text;
  if (story && mode === "story-parts") return story.parts[Number(byId("story-part").value)]?.text;
  return state.data?.prompt;
}

/** Keep the guided selector and history-derived completion separate from legacy prompt IDs. */
function renderReading(selectNext = false) {
  const {readingStory: story, referenceScript, prompt, promptNumber, promptCount, promptDone, promptBand} = state.data;
  const mode = byId("reading-mode").value;
  const guided = mode === "voice-reference" && referenceScript;
  const batch = Boolean(batchReferenceMode() && referenceScript);
  const useStory = Boolean(story && mode.startsWith("story-"));
  const partsMode = useStory && mode === "story-parts";
  const partSelect = byId("story-part");
  byId("reading-mode-field").hidden = !story && !referenceScript;
  byId("story-part-field").hidden = !partsMode && !guided;
  byId("story-hint").hidden = !useStory && !guided && !batch;
  byId("numbered-voice-script").hidden = !batch;
  byId("next-prompt").hidden = batch;
  byId("record-transcript-fields").hidden = batch;
  if (!batch) byId("reference-live").hidden = true;
  byId("reference-batch-review").hidden = !batch || !state.referenceBatchReview.length;
  if (batch) {
    renderNumberedReference(referenceScript.prompts);
    byId("prompt-progress").textContent = "";
    byId("story-hint").textContent = uiText`Читай реплики подряд. Можно произносить «номер» и её номер. Запись и файл — до ${state.data.referenceBatchSeconds} с.`;
  } else if (guided) {
    const recorded = new Set(state.data.recordings.map(row => row.reference_prompt));
    const next = guided.prompts.findIndex(part => !recorded.has(part.id));
    const count = guided.prompts.filter(part => recorded.has(part.id)).length;
    fillSelect(partSelect, guided.prompts.map(({id, label}, index) =>
      [String(index), `${index + 1}. ${uiText(label)}${recorded.has(id) ? uiText(" · записан") : ""}`]),
      selectNext && next >= 0 ? String(next) : partSelect.value);
    byId("prompt-progress").textContent = uiText`Записано фраз: ${count} из ${guided.prompts.length}`;
    byId("story-hint").textContent = uiText(activeReferencePrompt()?.hint || "");
  } else if (useStory) {
    const recorded = new Set(state.data.recordings.filter(row => !row.evaluation_only)
      .map(row => comparableReading(row.text)));
    const done = text => recorded.has(comparableReading(text));
    const count = story.parts.filter(part => done(part.text)).length;
    const next = story.parts.findIndex(part => !done(part.text));
    const selected = partSelect.value;
    if (partsMode) {
      fillSelect(partSelect, story.parts.map(({label, text}, index) =>
        [String(index), `${index + 1}. ${label}${done(text) ? uiText(" · записан") : ""}`]),
        (selectNext || !selected) && next >= 0 ? String(next) : selected);
    }
    byId("prompt-progress").textContent = partsMode ? uiText`Записано отрывков: ${count} из ${story.parts.length}`
      : (done(story.text) ? uiText("История записана целиком") : uiText("Одна запись"));
    byId("story-hint").textContent = partsMode
      ? uiText("Сохраняй отрывки по одному. Для F5 выбери первым чистый дубль короче 12 секунд.")
      : uiText("Прочитай историю одним дублем, уложившись в 43 секунды. Для F5 лучше выбрать режим по частям.");
  } else {
    byId("prompt-progress").textContent = prompt
      ? uiText`Фраза ${promptNumber} из ${promptCount} · ${apiText(promptBand)} · записано ${promptDone}`
      : uiText`Записано ${promptDone} из ${promptCount}`;
  }
  byId("prompt-check").hidden = batch || Boolean(guided) || useStory || !prompt || location.pathname === "/tools";
  byId("next-prompt").textContent = activeReading() || uiText("Все подготовленные фразы записаны. Можно ввести свой текст.");
}

function renderTraining() {
  const trainers = state.data.trainers;
  byId("train-help").textContent = trainers.length
    ? uiText("Сохрани версию профиля с двумя или более записями. Каждая версия создаёт отдельный checkpoint.")
    : uiText("Для изменения весов подключи локальный рецепт. Записи и версии можно собирать уже сейчас.");
  byId("train-actions").replaceChildren(...trainers.map(model => {
    const button = element("button", uiText`Дообучить ${state.data.engines[model].name}`);
    button.disabled = state.busy || !state.profile;
    button.onclick = () => act(async () => {
      await request("train", {model, profile: state.profile});
      await refresh();
      notice(uiText("Дообучение поставлено в очередь."));
    });
    return button;
  }));
}

function assemblyChanged(id, selected) {
  if (selected && state.assembly.length < 12) state.assembly.push(id);
  else if (selected) notice(uiText("В дорожку можно включить до 12 дублей."), true);
  else state.assembly = state.assembly.filter(key => key !== id);
  renderAssemblyOrder();
  syncButtons();
}

/** Display the current assembly selection in playback order. */
function renderAssemblyOrder() {
  const labels = state.data.jobs.filter(job => job.kind === "synthesis");
  byId("assembly-order").textContent = state.assembly.map(key => {
    const model = labels.find(job => job.id === key)?.model;
    return state.data.modelNames?.[model] || state.data.engines[model]?.name || "";
  }).join(" → ");
}

/** Add the same item to the shared comparison transport. */
function trackChoice(id, name, caption = uiText("В сравнение")) {
  const label = choice(caption, deck.rows.has(id), false, input => {
    if (input.checked && deck.rows.size >= 6) {
      input.checked = false;
      notice(uiText("Для сравнения можно открыть до шести дорожек."), true);
      return;
    }
    deck.select(id, name, input.checked);
    if (input.checked) byId("voice-comparison").open = true;
  });
  label.className = "track-choice";
  label.dataset.audioId = id;
  return label;
}

/** Place the accessible action on a labelled retro key with a visible focus hint. */
function resultKey(control, name, icon) {
  const key = element("span", "", {className: "result-key"});
  key.dataset.hint = name;
  const symbol = element("span", icon === "compare" ? "A/B" : "", {className: `result-icon icon-${icon}`});
  symbol.setAttribute("aria-hidden", "true");
  control.classList.add("result-key-control");
  const action = control.matches("label") ? control.querySelector("input") : control;
  action.setAttribute("aria-label", name);
  control.append(symbol);
  key.append(control);
  return key;
}

/** Keep file-specific actions in the details of their take. */
function resultActions(job) {
  const actions = element("div", "", {className: "result-keys"});
  actions.setAttribute("role", "group");
  actions.setAttribute("aria-label", uiText("Действия с WAV"));
  const download = element("a", "", {className: "download",
    href: `/media/${job.id}.wav`, download: `${job.model}-${job.id.slice(0, 8)}.wav`});
  const remove = removeButton("", "result", job.id);
  actions.append(resultKey(download, uiText("Скачать WAV"), "download"),
    resultKey(remove, uiText("Удалить WAV"), "delete"));
  return actions;
}

/** Remove an item only after the user confirms its scope. */
function removeButton(text, kind, id) {
  const button = element("button", text, {type: "button", className: "delete-item"});
  button.onclick = () => removeItem(kind, id, button);
  return button;
}

/** Confirm deletion and return keyboard focus to a surviving control. */
async function removeItem(kind, id, trigger) {
  const scope = {recording: uiText("эту запись и её расшифровку"), profile: uiText("выбранную версию профиля"), result: uiText("этот результат")};
  if (!confirm(uiText`Удалить ${scope[kind]}?`)) return;
  const restoreFocus = trigger && document.activeElement === trigger;
  await act(async () => {
    await request("delete", {kind, id});
    if (kind === "profile") state.profile = 0;
    await discardVoiceItems(new Set([id]));
    await refresh();
    notice(uiText("Удалено."));
  });
  if (restoreFocus && document.activeElement === document.body) {
    if (trigger.isConnected) trigger.focus({preventScroll: true});
    else if (kind === "result") byId("jobs-title").focus();
    else if (kind === "recording") byId("history-search").focus();
  }
}

/** Drop deleted items from local comparison, assembly and reference state. */
async function discardVoiceItems(removed) {
  if (removed.has(state.comparison)) chooseComparison("");
  if (removed.has(state.lastSaved)) state.lastSaved = "";
  for (const id of removed) state.refs.delete(id);
  state.assembly = state.assembly.filter(id => !removed.has(id));
  state.blocks = state.blocks.filter(part => !removed.has(part.id));
  for (const id of deck.rows.keys()) if (removed.has(id)) await deck.select(id, "", false);
  renderBlockBin();
  renderAssemblyOrder();
}

/** Confirm once, reuse server-side deletion checks per item and refresh once after the batch. */
async function removeTakes(ids) {
  if (!confirm(uiText`Удалить выбранные дубли (${ids.length})?`)) return;
  const language = state.language;
  await act(async () => {
    takes.report(uiText("Удаляем выбранные дубли…"));
    const removed = new Set();
    const errors = [];
    for (const id of ids) {
      try {
        await request("delete", {kind: "result", id}, {language});
        removed.add(id);
      } catch (error) {
        errors.push(error.message);
      }
    }
    await discardVoiceItems(removed);
    const message = uiText`Удалено дублей: ${removed.size}`;
    let feedback = errors.length ? message + ". " +
      uiText`Не удалось подтвердить удаление: ${errors.length}.` + " " + [...new Set(errors)].join(" ") : message;
    try {
      await refresh();
    } catch (error) {
      state.data.jobs = state.data.jobs.filter(job => !removed.has(job.id));
      renderJobs();
      errors.push(error.message);
      feedback += " " + error.message;
    }
    takes.report(feedback, errors.length > 0);
  });
  if (document.activeElement === document.body && !byId("jobs-title").closest("[hidden]")) {
    byId("takes-select-mode").focus({preventScroll: true});
  }
}

/** Render a compact track row. Technical evidence and advanced actions open on demand. */
function resultCard(job, baseline, hasOriginal, detailsOpen) {
  const row = element("li", "", {className: "take-track", tabIndex: -1});
  row.dataset.agWidth = "fill";
  const name = stressTakeLabel(job.variant) || state.data.modelNames?.[job.model] || state.data.engines[job.model]?.name || uiText("Готовая дорожка");
  const heading = job.externalTts ? [name, job.externalTts.model, job.externalTts.voice].join(" · ")
    : job.kind === "training" ? uiText`Дообучение · ${name}` : name;
  const variants = {baseline: "", stress: uiText(" · Ударения"), pauses: uiText(" · Паузы"),
    "voice-sequence": uiText(" · Подбор фраз"),
    "tone-question": uiText(" · Вопрос"), "tone-exclamation": uiText(" · Восклицание"), "word-retry": uiText(" · Пересинтез")};
  const playable = job.status === "done" && job.kind !== "training";
  const trackName = (job.text || "").trim().replace(/\s+/g, " ") || heading;
  const shortName = trackName.length > 90 ? trackName.slice(0, 87) + "…" : trackName;
  const meta = element("div", "", {className: "take-track-meta"});
  meta.dataset.agWidth = "content";
  meta.dataset.agWidthMinEm = "4";
  const subtitle = [heading + (variants[job.variant] || ""), (!playable || !job.seconds) && jobNames[job.status]].filter(Boolean).join(" · ");
  meta.append(element("h3", trackName, {id: `take-title-${job.id}`}), element("span", subtitle, {className: "muted"}));
  const transport = playable ? takes.makePlay(job, row, shortName) : element("span", "", {className: "take-play-space"});
  const checkbox = takes.makeCheckbox(job, heading + " · " + shortName);
  const timing = job.seconds ? uiText`${job.seconds.toFixed(1)} с` : "";
  const duration = element("span", timing, {className: "take-track-duration mono muted"});
  const card = element("div", "", {className: "take-details-body", id: `take-details-${job.id}`, hidden: true});
  card.dataset.agWidth = "content";
  card.dataset.agWidthMinEm = "6";
  const more = iconAction(element("button", "", {type: "button", className: "take-details-toggle"}),
    "chevron-down", uiText`Детали дубля: ${shortName}`);
  more.dataset.hint = uiText("Детали дубля");
  more.setAttribute("aria-controls", card.id);
  const setDetails = opened => {
    if (opened && !card.hasChildNodes()) populateTakeDetails(card, row, job, name, baseline, hasOriginal, variants);
    card.hidden = !opened;
    more.setAttribute("aria-expanded", String(opened));
  };
  more.onclick = () => setDetails(card.hidden);
  setDetails(detailsOpen);
  const compare = playable ? resultKey(trackChoice(job.id, heading + " · " + shortName, ""), uiText("В сравнение"), "compare") : null;
  const actions = element("div", "", {className: "take-track-actions"});
  if (compare) actions.append(compare);
  actions.append(more);
  if (checkbox) row.append(checkbox);
  row.append(transport, meta, duration, actions, card);
  return row;
}

/** Keep ratings, full text, diagnostics and variant comparisons in the disclosure. */
function populateTakeDetails(card, row, job, name, baseline, hasOriginal, variants) {
  if (job.text) card.append(element("p", job.text));
  if (job.spokenText) card.append(element("p", uiText`Текст озвучки: ${job.spokenText}`, {className: "muted"}));
  if (job.externalTts) {
    const {model, voice, speed} = job.externalTts;
    const parts = [model, voice];
    if (speed && speed !== 1) parts.push(uiText`Темп ×${speed.toLocaleString(uiLocale)}`);
    card.append(element("p", parts.join(" · "), {className: "muted"}));
  }
  const quality = externalQualitySummary(job.externalQuality);
  if (quality) card.append(element("p", quality, {className: "muted"}));
  if (job.status === "done" && job.cloneCheck) renderCloneCheck(card, job.cloneCheck);
  if (job.error) card.append(element("p", apiText(job.error), {className: "muted"}));
  if (job.checkpoint_id) {
    card.append(element("p", `Checkpoint v${job.checkpoint_profile} · ${job.checkpoint_id.slice(0, 8)}`,
      {className: "muted"}));
  }
  const encoder = job.speaker_encoder === "eres2net" || (!job.speaker_encoder &&
    ["qwen", "chatterbox", "omnivoice"].includes(job.model)) ? "ERes2Net" : "XTTS";
  if (job.comparison_id && job.status === "done" && job.variant !== "word-retry") {
    const voice = job.speaker_cosine == null ? uiText("нет оценки") : job.speaker_cosine.toFixed(3);
    const words = job.word_error_rate == null ? uiText("нет оценки") : `${(job.word_error_rate * 100).toFixed(1)}%`;
    card.append(element("p", uiText`Косинусная близость голоса: ${voice}${job.speaker_cosine == null ? "" : " · " + encoder}`),
      element("p", uiText`Ошибки слов, Whisper: ${words}`, {className: "muted"}));
    if (job.cloneCheck && job.speaker_encoder === "eres2net" && job.seconds > 30) {
      card.append(element("p", uiText("Сходство голоса измерено по первым 30 с"), {className: "muted"}));
    }
    if (job.seed != null) card.append(element("p", `Seed ${job.seed}`, {className: "muted mono"}));
    if (job.delivery_comparison) {
      const delivery = JSON.parse(job.delivery_comparison);
      const measures = [
        uiText`Длительность к эталону ×${delivery.durationRatio.toFixed(2)}`,
        uiText`Разница в паузах ${delivery.pauseDifferenceMs > 0 ? "+" : ""}${delivery.pauseDifferenceMs} мс`,
        delivery.pitchShapeSemitones == null ? null : uiText`Отклонение F0 ${delivery.pitchShapeSemitones.toFixed(2)} полутона`,
      ];
      card.append(element("p", measures.filter(Boolean).join(" · "), {className: "muted"}));
    }
  }
  if (job.variant === "word-retry" && job.status === "done") {
    if (job.word_error_rate !== null) {
      card.append(element("p", uiText`Ошибки слов, Whisper: ${(job.word_error_rate * 100).toFixed(1)}%`, {className: "muted"}));
    }
    if (job.comparison_id) {
      const score = job.speaker_cosine == null ? uiText("оценка недоступна") : job.speaker_cosine.toFixed(3).replace(".", ",");
      card.append(element("p", uiText`Близость голоса во фрагменте · ${score}${job.speaker_cosine == null ? "" : " · " + encoder}`, {className: "muted"}));
    }
  }
  if (job.status === "failed" && job.kind !== "training") {
    card.append(removeButton(uiText("Удалить результат"), "result", job.id));
  }
  if (job.status !== "done" || job.kind === "training") return;
  if (job.voice_sequence) {
    const {phrases} = JSON.parse(job.voice_sequence);
    const takes = phrases.map(row => row.take).join(" → ");
    card.append(element("p", uiText`Выбранные дубли по порядку: ${takes}`, {className: "muted"}));
  }
  const actions = resultActions(job);
  card.append(actions);
  if (baseline) {
    const excerpt = job.variant === "word-retry";
    const baselineName = excerpt ? uiText("Полный дубль") : uiText("Базовый дубль");
    const label = excerpt ? uiText("A/B · фрагмент и полный дубль") : uiText("A/B с базовым дублем");
    const compare = element("button", label, {type: "button"});
    compare.onclick = () => compareTracks(baseline.id, baselineName, job.id, name + (variants[job.variant] || ""));
    actions.append(compare);
  }
  if (job.kind === "synthesis") {
    const graph = iconAction(element("button", "", {type: "button"}), "graph", uiText("Посмотреть граф морфем"));
    graph.onclick = () => openMorphemeGraph(job, request, (part, label) => approveBlock(part, label, name),
      () => refresh(false, true), () => {
        if (graph.isConnected) graph.focus({preventScroll: true});
        else byId("jobs-title").focus();
      }, focusRetryBatch);
    actions.append(graph);
    if (hasOriginal) {
      const label = job.variant === "word-retry" ? uiText("A/B · фрагмент и полная запись") : uiText("A/B с исходником");
      const compare = element("button", label, {type: "button"});
      compare.onclick = () => compareTake(job, name);
      actions.append(compare);
    }
    const label = element("label", uiText("Сходство с голосом"), {className: "select-field"});
    const select = element("select", "", {className: "rating", id: `rating-${job.id}`});
    label.htmlFor = select.id;
    fillSelect(select, [["", uiText("Оценить")], ...[1, 2, 3, 4, 5].map(score => [String(score), uiText`${score} из 5`])],
      String(job.score || ""));
    select.options[0].disabled = true;
    select.onchange = () => saveRating(row, select, job, baseline, hasOriginal);
    label.append(select);
    const include = choice(uiText("В дорожку"), state.assembly.includes(job.id), false, input => {
      assemblyChanged(job.id, input.checked);
      input.checked = state.assembly.includes(job.id);
    });
    include.className = "include";
    card.append(label, include);
  }
}

/** Save the audition rating and retain keyboard focus across the polling refresh. */
async function saveRating(card, select, job, baseline, hasOriginal) {
  const restoreFocus = document.activeElement === select;
  const previous = String(job.score || "");
  const score = Number(select.value);
  await act(async () => {
    try {
      await request("rate", {id: job.id, score});
      job.score = score;
      card.dataset.signature = jobSignature(job, baseline, hasOriginal);
      notice(uiText("Оценка сохранена в MLflow."));
    } catch (error) {
      select.value = previous;
      throw error;
    }
  });
  if (restoreFocus && document.activeElement === document.body) {
    document.getElementById(select.id)?.focus({preventScroll: true});
  }
}

/** Identify meaningful job changes without replacing stable controls between polls. */
function jobSignature(job, baseline, hasOriginal) {
  return JSON.stringify([job, hasOriginal, Boolean(baseline)]);
}

/** Put a candidate and its source on the shared transport, then move focus there. */
function compareTake(job, name) {
  compareTracks(job.comparison_id, uiText("Исходник"), job.id, name);
}

/** Set up the deck for an original or baseline paired with a new candidate. */
function compareTracks(left, leftName, right, rightName) {
  deck.clear();
  deck.select(left, leftName, true);
  deck.select(right, rightName, true);
  syncTrackChoices();
  showPage("/", "track-title", location.pathname !== "/" || location.hash !== "#track-title");
}

/** Keep the checkboxes aligned after replacing the deck selection. */
function syncTrackChoices() {
  for (const label of document.querySelectorAll(".track-choice")) {
    label.querySelector("input").checked = deck.rows.has(label.dataset.audioId);
  }
}

/** Jump to this batch without searching through unrelated results. */
function focusRetryBatch(ids) {
  const filter = byId("jobs-profile-filter");
  if (filter.value !== "all") {
    filter.value = "all";
    renderJobs();
  }
  const target = [...byId("jobs").children].find(card => ids.includes(card.dataset.key));
  (target || byId("jobs-title")).focus();
}

/** Keep rows keyed by job ID, including open details and focus through polling. */
function renderJobs() {
  const scope = byId("jobs-profile-filter").value;
  const jobs = state.data.jobs.filter(job => scope === "all" ||
    (scope === "loose" ? !job.profile : String(job.profile) === scope));
  const list = byId("jobs");
  const current = new Map([...list.children].map(card => [card.dataset.key, card]));
  const baselines = new Map();
  for (const job of state.data.jobs) if (job.status === "done") baselines.set(job.id, job);
  const recordings = new Set(state.data.recordings.map(item => item.id));
  for (const [position, job] of jobs.entries()) {
    const baseline = baselines.get(job.baseline_id);
    const hasOriginal = recordings.has(job.comparison_id);
    const signature = jobSignature(job, baseline, hasOriginal);
    const existing = current.get(job.id);
    if (existing?.dataset.signature === signature) {
      current.delete(job.id);
      continue;
    }
    const expanded = existing?.querySelector(".take-details-toggle").getAttribute("aria-expanded") === "true";
    const next = resultCard(job, baseline, hasOriginal, expanded);
    next.dataset.key = job.id;
    next.dataset.signature = signature;
    if (existing) {
      const focused = existing.contains(document.activeElement) ? document.activeElement : null;
      existing.replaceWith(next);
      if (focused) {
        // Preserve an unchanged control when possible. A job state change can remove it.
        const selector = [".take-select", ".take-play", ".take-details-toggle"].find(value => focused.matches(value));
        const control = focused.id ? document.getElementById(focused.id) : selector && next.querySelector(selector);
        (control || next).focus({preventScroll: true});
      }
      current.delete(job.id);
    } else {
      list.insertBefore(next, list.children[position] || null);
    }
  }
  for (const item of current.values()) item.remove();
  byId("jobs-empty").hidden = Boolean(jobs.length);
  byId("jobs-empty").textContent = state.data.jobs.length ? uiText("По этому фильтру дублей нет.") :
    uiText("Здесь появятся сгенерированные дубли.");
  takes.update(jobs, state.language + " " + scope, recordings);
  const counts = {queued: 0, running: 0, done: 0, failed: 0};
  for (const job of jobs) counts[job.status]++;
  const waiting = counts.queued + counts.running;
  const summary = [
    waiting && uiText`В работе: ${waiting}`,
    counts.done && uiText`Готово: ${counts.done}`,
    counts.failed && uiText`Ошибки: ${counts.failed}`
  ].filter(Boolean).join(" · ");
  if (byId("jobs-summary").textContent !== summary) byId("jobs-summary").textContent = summary;
}

function syncButtons() {
  const working = state.busy || Boolean(state.recorder);
  takes.setBusy(working);
  const transcript = byId("transcript");
  const length = transcript.value.trim().length;
  const batch = batchReferenceMode();
  byId("transcript-length").hidden = length <= transcript.maxLength;
  byId("save-recording").textContent = batch ? uiText("Разделить реплики и сохранить") : uiText("Сохранить запись");
  byId("save-recording").disabled = working || !state.audio || !byId("consent").checked ||
    (batch ? !state.data?.referenceBatchReady || state.referenceBatchSaved : !length || length > transcript.maxLength);
  for (const button of byId("reference-batch-review-list").querySelectorAll("[data-confirm-reference]")) {
    button.disabled = working || !state.audio || !byId("consent").checked;
  }
  byId("check-transcript").disabled = working || !length;
  byId("review-prosody").disabled = working || !byId("test-text").value.trim();
  const selection = externalTts.sync(state, working);
  const models = selection.payload.models;
  trials.syncSelection();
  byId("try-stress").disabled = working || state.language !== "ru" || !models.includes("f5");
  byId("try-pauses").disabled = byId("try-tone").disabled = working ||
    !["f5", "coqui", "external"].some(model => models.includes(model));
  byId("try-voice-sequence").disabled = working || !models.includes("qwen") || !state.data?.recognition;
  byId("save-profile").disabled = working || !state.refs.size;
  byId("new-voice-profile").disabled = working || !state.data;
  const canCheck = Boolean(state.refs.size && state.refs.size <= state.data?.referenceTakeLimit);
  byId("check-voice-profile").disabled = working || !canCheck;
  byId("save-checked-voice-profile").disabled = working || !canCheck ||
    !reportMatches(state.referenceReport, state.refs) || !state.referenceReport?.referenceIds.length;
  byId("select-voice-reference-takes").disabled = working || !state.data?.recordings.some(
    row => row.reference_prompt && !row.evaluation_only);
  byId("export").disabled = working || !state.refs.size;
  const pronunciationError = dictionary.sync(working);
  const missing = selection.missing || pronunciationError ||
    (!byId("test-text").value.trim() ? uiText("Введи текст для синтеза.") : "");
  byId("engines").hidden = !selection.local;
  // Submitting a new run releases the deck. Wait for an in-flight EQ copy first.
  const wait = processing.pending ? uiText("Обрабатываю дорожку…") : "";
  byId("synthesize").disabled = working || !state.data || Boolean(missing || wait);
  syncSetup(state, selection, working, !state.data || wait || missing);
  updateAutoControls(working);
  const voiceRecord = location.pathname !== "/tools";
  const next = byId("use-saved-take");
  const profileNext = byId("continue-voice-profile");
  next.hidden = !state.lastSaved || !voiceRecord;
  next.textContent = state.returnToScript
    ? uiText("Вернуться к моему тексту") : uiText("Синтез по этой записи");
  next.disabled = working;
  profileNext.hidden = !voiceRecord || !state.refs.size || Boolean(state.profile) ||
    (!state.lastSaved && !state.referenceBatchNumbers.size);
  byId("record-save-fields").hidden = voiceRecord && !state.audio;
  byId("record-editor").hidden = voiceRecord && !state.audio && !byId("record-feedback").textContent;
  byId("synthesize-with-profile").hidden = !state.data?.voiceCatalog?.some(row =>
    row.version === state.profile && row.synthesisReady);
  byId("profile-record-link").hidden = !state.data || Boolean(state.refs.size);
  byId("assembly-actions").hidden = !state.assembly.length;
  byId("assemble").disabled = working || state.assembly.length < 2;
  byId("assemble-blocks").disabled = working || state.blocks.length < 2;
  byId("language").disabled = working;
  headerLanguage.select.disabled = byId("interface-language").disabled = working;
  byId("record").disabled = state.busy || !state.data;
  byId("recognize").disabled = working || !state.audio || !state.data?.recognition;
  byId("delete-profile").disabled = working || !state.profile;
  const archived = state.data?.voiceArchive;
  byId("archive-voice-library").disabled = working || !state.data;
  byId("restore-voice-library").disabled = working || !archived || !(archived.recordings + archived.results);
  byId("voice-archive-status").textContent = archived && archived.recordings + archived.results
    ? uiText`В архиве · записи: ${archived.recordings}, дубли: ${archived.results}` : "";
  for (const button of document.querySelectorAll(".delete-item")) button.disabled = working;
  for (const select of document.querySelectorAll(".rating")) select.disabled = working;
  byId("upload").disabled = working || !state.data;
  catalogView.sync(state.data?.voiceCatalog || [], state.profile, working);
  for (const select of document.querySelectorAll(".weights-field select")) select.disabled = working;
  for (const input of byId("recordings").querySelectorAll("input")) input.disabled = working;
  byId("transcript").readOnly = Boolean(state.recorder || state.recognizing);
  byId("use-prompt").hidden = batch || !state.audio;
  byId("use-prompt").disabled = working || !state.audio || !activeReading() ||
    byId("evaluation-only").checked && !activeReferencePrompt();
  byId("reading-mode").disabled = byId("story-part").disabled = working;
  byId("held-out").disabled = working || !state.data?.heldOut?.length;
  byId("clear-source").disabled = working;
  for (const button of document.querySelectorAll(".history-use")) button.disabled = working;
  byId("repeats").disabled = working || !state.comparison;
  byId("test-text").readOnly = Boolean(state.comparison);
  byId("comparison-help").hidden = !state.comparison;
  byId("mark-prompt").disabled = working || !state.audio || byId("evaluation-only").checked;
  byId("evaluation-only").disabled = working || !state.audio;
  for (const button of byId("train-actions").querySelectorAll("button")) {
    button.disabled = working || !state.profile;
  }
}

let refreshGeneration = 0;
let pollingNow = false;

/** Apply only the newest state response, and leave a foreground action in control. */
async function refresh(reset = false, polling = false) {
  const generation = ++refreshGeneration;
  const language = state.language;
  try {
    const data = await request("state");
    if (generation !== refreshGeneration || language !== state.language) return;
    applyState(data, language, reset, polling);
  } catch (error) {
    if (generation === refreshGeneration && language === state.language) throw error;
  }
}

/** Apply a current response to the active workspace. */
function applyState(data, language, reset, polling) {
  const previousEngines = state.data?.engines;
  const modelChanges = JSON.stringify([previousEngines, state.data?.checkpoints]) !==
    JSON.stringify([data.engines, data.checkpoints]);
  state.data = data;
  dictionary.setScope(language, data.demo);
  if (reset) {
    state.referenceReport = null;
    externalTts.reset();
    byId("synthesis-compare").checked = false;
    state.checkpoints = {};
    const latest = data.profiles.find(profile =>
      !data.voiceCatalog || data.voiceCatalog.some(row => row.version === profile.version && row.synthesisReady));
    state.profile = latest?.version || 0;
    state.refs = new Set(latest ? JSON.parse(latest.refs) : []);
    byId("transcript").value = "";
    byId("mark-prompt").checked = false;
    byId("evaluation-only").checked = false;
    state.testIndex = -1;
    byId("test-text").value = data.testText;
  }
  if (polling) catalogView.render(data.voiceCatalog || [], state.profile);
  if (reset || modelChanges) trialCatalog.invalidate();
  if (reset || modelChanges) state.models = reconcileModels(state.models, previousEngines, data.engines, reset);
  byId("demo").hidden = !data.demo;
  if (reset || modelChanges || !polling) renderEngines();
  if (!polling) {
    renderRecordings();
    const select = byId("media-recording");
    fillSelect(select, [["", uiText("Выбери запись")], ...data.recordings.map((row, index) =>
      [row.id, recordingName(row, index) + " · " + row.text.slice(0, 60)])], select.value);
    select.dispatchEvent(new Event("change"));
  }
  renderJobs();
  trials.sync(reset);
  if (!byId("compare-title").closest("[data-voice-workspace]").hidden && !byId("studio-page").hidden) {
    trialCatalog.sync(state);
  }
  renderStress(data, language);
  renderProsodyPilot(data.jobs);
  byId("stress-jump").hidden = byId("stress-panel").hidden;
  autoMap.render(data.autoRuns || [], data.engines);
  if (reset) chooseComparison(sessionStorage.getItem("voice-studio:source:" + language));
  syncButtons();
}

async function act(callback) {
  if (state.busy) return;
  state.busy = true;
  refreshGeneration++;
  syncButtons();
  try {
    await callback();
  } catch (error) {
    notice(error.message, true);
  } finally {
    state.busy = false;
    syncButtons();
  }
}

function setAudio(blob) {
  showPauses(null);
  byId("transcript-suggestions").replaceChildren();
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.audio = blob;
  state.referenceBatchSaved = false;
  state.referenceBatchNumbers.clear();
  state.referenceBatchReview = [];
  renderReferenceBatchReview();
  state.lastSaved = "";
  byId("record-feedback").textContent = "";
  byId("evaluation-only").checked = false;
  state.previewUrl = blob ? URL.createObjectURL(blob) : null;
  previewPlayer.setSource(state.previewUrl);
  syncButtons();
}

async function toggleRecording() {
  if (state.recorder) {
    if (state.recorder.state === "recording") state.recorder.stop();
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    notice(uiText("Микрофон недоступен в этом браузере. Загрузи аудиофайл."), true);
    return;
  }
  let stream;
  try {
    const tools = !byId("record-denoise-field").hidden;
    const revision = state.toolsCaptureRevision;
    const noiseSuppression = byId("record-denoise").checked;
    stream = await navigator.mediaDevices.getUserMedia({audio: tools ? {noiseSuppression} : true});
    if (tools && revision !== state.toolsCaptureRevision) {
      for (const track of stream.getTracks()) track.stop();
      return;
    }
    if (tools && noiseSuppression && stream.getAudioTracks()[0]?.getSettings?.().noiseSuppression !== true) {
      notice(uiText("Браузер не подтвердил шумоподавление. Запись продолжается."));
    }
    const recorder = new MediaRecorder(stream);
    const chunks = [];
    state.recorder = recorder;
    recorder.ondataavailable = event => chunks.push(event.data);
    recorder.onerror = () => notice(uiText("Запись прервана. Попробуй ещё раз."), true);
    recorder.start();
    const batch = batchReferenceMode();
    const limit = batch ? state.data.referenceBatchSeconds : 43;
    const live = batch && state.data.referenceBatchReady
      ? startReferencePreview(stream, state.language, request, byId("reference-live"),
        byId("reference-live-status"), byId("reference-live-text")) : null;
    if (!live) byId("reference-live").hidden = true;
    const stopTape = monitorTape(stream);
    recorder.onstop = () => {
      live?.();
      stopTape();
      clearTimeout(state.stopTimer);
      stream.getTracks().forEach(track => track.stop());
      state.recorder = null;
      byId("record").lastChild.textContent = uiText(" Записать");
      const blob = new Blob(chunks, {type: recorder.mimeType});
      if (blob.size) {
        setAudio(blob);
        byId("transcript").value = "";
        byId("mark-prompt").checked = false;
        if (!batchReferenceMode()) act(recognize);
      }
      syncButtons();
    };
    state.stopTimer = setTimeout(() => {
      if (recorder.state === "recording") recorder.stop();
    }, limit * 1000);
    byId("record").lastChild.textContent = uiText(" Остановить запись");
  } catch {
    stream?.getTracks().forEach(track => track.stop());
    state.recorder = null;
    notice(uiText("Не удалось открыть микрофон. Проверь разрешения или загрузи файл."), true);
  }
  syncButtons();
}

byId("record").onclick = () => state.recorder ? toggleRecording() : act(toggleRecording);
byId("upload").onchange = event => {
  const file = event.target.files[0];
  if (file) {
    byId("reference-live").hidden = true;
    setAudio(file);
    byId("transcript").value = "";
    byId("mark-prompt").checked = false;
    if (!batchReferenceMode()) act(recognize);
  }
  event.target.value = "";
};
/** Show measured pauses with seek controls and an optional punctuation draft. */
function showPauses(result) {
  const panel = byId("pause-review");
  panel.hidden = !result;
  const review = byId("apply-punctuation");
  const draft = byId("punctuation-draft");
  const suggestion = result?.suggestion;
  review.hidden = draft.hidden = !suggestion || suggestion === result.text || suggestion.length > 500;
  draft.textContent = review.hidden ? "" : suggestion;
  review.onclick = review.hidden ? null : () => {
    if (byId("transcript").value !== result.text) return;
    byId("transcript").value = suggestion;
    byId("transcript-suggestions").replaceChildren();
    review.hidden = draft.hidden = true;
    syncButtons();
  };
  const pauses = result?.pauses || [];
  byId("pause-summary").textContent = pauses.length ? uiText`Паузы от 0,35 с · ${pauses.length}` : uiText("Пауз от 0,35 с не найдено.");
  byId("pause-list").replaceChildren(...pauses.map(pause => {
    const duration = (pause.end - pause.start).toFixed(2).replace(".", ",");
    const start = pause.start.toFixed(2).replace(".", ",");
    const button = element("button", uiText`${start} с · ${duration} с`, {type: "button"});
    button.setAttribute("aria-label", uiText`Пауза на ${start} с, длительность ${duration} с. Перейти к паузе`);
    button.onclick = () => {
      const preview = byId("preview");
      preview.currentTime = pause.start;
      preview.play().catch(() => {});
    };
    return button;
  }));
}

/** Update the editable draft with the local ASR result. */
async function recognize() {
  const status = byId("recognition-status");
  if (!state.data?.recognition) {
    status.textContent = uiText("Whisper недоступен. Введи текст вручную.");
    return;
  }
  showPauses(null);
  status.textContent = uiText("Whisper распознаёт запись…");
  const transcript = byId("transcript");
  state.recognizing = true;
  transcript.readOnly = true;
  try {
    const result = await request("transcribe", state.audio);
    transcript.value = result.text;
    renderTranscriptSuggestions(result.text, result.corrections || []);
    showPauses(result);
    byId("mark-prompt").checked = !byId("evaluation-only").checked && byId("reading-mode").value === "corpus" &&
      Boolean(state.data.prompt) && comparableReading(result.text) === comparableReading(state.data.prompt);
    status.textContent = uiText("Проверь расшифровку перед сохранением.");
  } catch (error) {
    status.textContent = error.message;
  } finally {
    state.recognizing = false;
    transcript.readOnly = false;
  }
}

byId("recognize").onclick = () => act(recognize);
byId("delete-profile").onclick = () => removeItem("profile", state.profile);
/** Prepare a saved take as the source for synthesis and A/B. */
function chooseComparison(id) {
  const source = state.data.recordings.find(item => item.id === id);
  state.comparison = source?.id || "";
  if (source) byId("voice-model-options").open = true;
  byId("comparison-source").textContent = source ? uiText("Исходник: ") + source.text : uiText("Свободный текст");
  byId("clear-source").hidden = !source;
  sessionStorage.setItem("voice-studio:source:" + state.language, state.comparison);
  clearProsodyPreview();
  deck.clear();
  if (source) {
    const repeats = byId("repeats");
    if (!repeats.dataset.userChoice) repeats.value = "2";
    if (!state.refs.size && !source.evaluation_only) {
      state.refs.add(source.id);
      updateSampleCount();
    }
    byId("test-text").value = source.text;
    const index = state.data.recordings.indexOf(source);
    deck.select(source.id, recordingName(source, index) + " · " + source.text.slice(0, 42), true);
  }
  syncTrackChoices();
  syncButtons();
}

byId("repeats").onchange = event => { event.target.dataset.userChoice = "true"; };
byId("clear-source").onclick = () => {
  chooseComparison("");
  byId("test-text").focus();
};
byId("use-saved-take").onclick = () => {
  const keepScript = state.returnToScript;
  state.returnToScript = false;
  chooseComparison(keepScript ? "" : state.lastSaved);
  showPage("/", "compare-title", true);
};
byId("held-out").onclick = () => {
  chooseComparison("");
  const lines = state.data.heldOut;
  state.testIndex = (state.testIndex + 1) % lines.length;
  byId("test-text").value = lines[state.testIndex];
  syncButtons();
};
byId("consent").onchange = syncButtons;
byId("evaluation-only").onchange = () => {
  if (byId("evaluation-only").checked) byId("mark-prompt").checked = false;
  syncButtons();
};
byId("transcript").oninput = () => {
  byId("transcript-suggestions").replaceChildren();
  byId("apply-punctuation").hidden = byId("punctuation-draft").hidden = true;
  syncButtons();
};
/** Preview model annotations without replacing the user's text. */
byId("review-prosody").onclick = () => act(async () => {
  const original = byId("test-text").value;
  const draft = await request("prosody", {text: original});
  if (byId("test-text").value !== original) return;
  byId("prosody-marks").textContent = draft.markedText;
  const shadow = byId("prosody-shadow");
  const proposals = (draft.shadowStress || []).map(mark =>
    mark.proposal + (mark.source === "context-model" ? uiText(" (контекст)") : uiText(" (по буквам)")));
  shadow.hidden = proposals.length === 0;
  shadow.textContent = proposals.length ? uiText("Предложения мини-моделей для проверки · ") + proposals.join(", ") : "";
  const terms = draft.terms.map(term => term.canonical).join(", ");
  const tones = {statement: uiText("утверждение"), question: uiText("вопрос"), exclamation: uiText("восклицание")};
  const phrases = draft.phrases.map(phrase => tones[phrase.tone] +
    (phrase.pauseMs ? uiText` (+${phrase.pauseMs} мс)` : "")).join(" → ");
  byId("prosody-notes").textContent = [terms && uiText("Термины · ") + terms, phrases,
    proposals.length && uiText("Предложения мини-моделей не попадают в синтез."),
    draft.stress.some(mark => mark.source === "abstained") && uiText("В части слов ударение оставлено без поправки")]
    .filter(Boolean).join(" • ");
});

/** Render optional context-backed edits without changing the Whisper draft. */
function renderTranscriptSuggestions(original, fixes, showEmpty = false) {
  const field = byId("transcript");
  const suggestions = byId("transcript-suggestions");
  if (field.value !== original) return;
  suggestions.replaceChildren(...fixes.map(fix => {
    const button = element("button", `${fix.word} → ${fix.replacement}`, {type: "button"});
    if (fix.evidence?.length) button.title = uiText("Слова рядом: ") + fix.evidence.map(link => link.word).join(", ");
    button.onclick = () => {
      if (field.value !== original) return;
      const chars = Array.from(original);
      field.value = [...chars.slice(0, fix.start), fix.replacement, ...chars.slice(fix.end)].join("");
      field.dispatchEvent(new Event("input"));
      byId("mark-prompt").checked = false;
      field.focus();
    };
    return button;
  }));
  if (showEmpty && !fixes.length) suggestions.textContent = uiText("Подсказок по словам нет.");
}

byId("check-transcript").onclick = () => act(async () => {
  const field = byId("transcript");
  const original = field.value;
  const trimmed = original.trim();
  const draft = await request("prosody", {text: trimmed});
  const start = Array.from(original.trimEnd()).length - Array.from(trimmed).length;
  const edits = draft.corrections.map(fix => ({...fix, start: fix.start + start, end: fix.end + start}));
  renderTranscriptSuggestions(original, edits, true);
});

/** Clear annotations when the synthesis source changes. */
function clearProsodyPreview() {
  byId("prosody-marks").textContent = "";
  byId("prosody-shadow").hidden = true;
  byId("prosody-shadow").textContent = "";
  byId("prosody-notes").textContent = "";
}

byId("test-text").oninput = () => {
  clearProsodyPreview();
  syncButtons();
};
byId("language").onchange = event => act(async () => {
  state.comparison = "";
  deck.clear();
  state.returnToScript = false;
  state.language = event.target.value;
  catalogPlayer.setSource(null);
  byId("reading-mode").value = "corpus";
  clearProsodyPreview();
  state.lastSaved = "";
  updatePageLinks();
  const route = new URL(location.href);
  if (state.language === "en") route.searchParams.set("lang", "en");
  else route.searchParams.delete("lang");
  history.replaceState(null, "", route);
  byId("recognition-status").textContent = "";
  state.profile = 0;
  state.assembly = [];
  state.blocks = [];
  renderBlockBin();
  state.checkpoints = {};
  byId("assembly-order").textContent = "";
  setAudio(null);
  await refresh(true);
});
/** Save exact matches or one reviewed line while preserving the source preview. */
async function saveReferenceBatch(number) {
  const status = byId("record-feedback");
  status.textContent = uiText("Whisper ищет реплики по словам и таймкодам…");
  const flags = {consent: "1"};
  if (number) flags.confirmed = number;
  try {
    const {saved, review} = await request("record-reference-batch", state.audio, flags);
    for (const row of saved) state.referenceBatchNumbers.add(row.number);
    const samples = saved.filter(row => !row.evaluationOnly);
    if (samples.length) {
      if (state.profile) state.refs = new Set();
      state.profile = 0;
      for (const row of samples) if (state.refs.size < 500) state.refs.add(row.id);
    }
    state.referenceBatchReview = review.filter(row => !state.referenceBatchNumbers.has(row.number));
    const numbers = [...state.referenceBatchNumbers].sort((left, right) => left - right);
    state.referenceBatchSaved = Boolean(numbers.length || state.referenceBatchReview.length);
    const messages = [];
    if (numbers.length) messages.push(uiText`Сохранены реплики: ${numbers.join(", ")}.`);
    if (state.referenceBatchReview.length) messages.push(uiText`Нужно сверить: ${state.referenceBatchReview.length}.`);
    status.textContent = messages.join(" ") || uiText("Совпадающие реплики не найдены. Проверь текст и повтори запись.");
    renderReferenceBatchReview();
    if (saved.length) await refresh();
  } catch (error) {
    status.textContent = error.message;
    throw error;
  }
}

byId("save-recording").onclick = () => act(async () => {
  if (batchReferenceMode()) return saveReferenceBatch();
  const tools = location.pathname === "/tools";
  const flags = {text: byId("transcript").value, consent: "1"};
  const guide = tools ? null : activeReferencePrompt();
  const evaluationOnly = tools || byId("evaluation-only").checked || guide?.role === "evaluation";
  const storyTake = !evaluationOnly && state.data.readingStory && byId("reading-mode").value.startsWith("story-");
  const advanceStory = storyTake && comparableReading(flags.text) === comparableReading(activeReading());
  if (guide) flags.reference_prompt = guide.id;
  if (evaluationOnly) flags.evaluation = "1";
  else if (!storyTake && !guide && byId("mark-prompt").checked && state.data.promptNumber) flags.prompt = state.data.promptNumber;
  const data = await request("record", state.audio, flags);
  if (!evaluationOnly && state.refs.size < 500) {
    state.refs.add(data.id);
    state.profile = 0;
  }
  setAudio(null);
  await refresh();
  if (advanceStory || guide) renderReading(true);
  // A reference recorded from Synthesis must not replace the user's free-form script.
  if (!tools) chooseComparison(state.returnToScript ? "" : data.id);
  byId("transcript").value = "";
  byId("recognition-status").textContent = "";
  byId("mark-prompt").checked = false;
  byId("evaluation-only").checked = false;
  const advanced = flags.prompt && Number(flags.prompt) !== state.data.promptNumber;
  const message = tools ? uiText("Запись сохранена в историю и доступна для транскрипции.")
    : evaluationOnly ? uiText("Проверочная запись сохранена.")
    : storyTake ? uiText("Запись истории сохранена в корпус.")
    : !state.data.prompt ? uiText("Запись сохранена. Корпус прочитан.")
    : advanced ? uiText("Запись сохранена. Следующая фраза на дисплее.") : uiText("Запись сохранена.");
  state.lastSaved = tools ? "" : data.id;
  byId("record-feedback").textContent = message;
}).then(() => {
  const direct = state.returnToScript || byId("continue-voice-profile").hidden;
  const next = direct ? byId("use-saved-take") : byId("continue-voice-profile");
  if (!next.closest("[hidden]")) next.focus();
});

byId("save-profile").onclick = () => act(async () => {
  const data = await request("profile", {refs: [...state.refs], name: byId("voice-catalog-name").value});
  state.profile = data.version;
  await refresh();
  notice(uiText`Версия ${data.version} сохранена.`);
});
byId("new-voice-profile").onclick = () => {
  state.refs.clear();
  state.profile = 0;
  state.referenceReport = null;
  state.lastSaved = "";
  if (!state.audio) byId("record-feedback").textContent = "";
  byId("voice-catalog-name").value = "";
  renderRecordings();
  showPage("/", "record-title", true);
};
byId("voice-profile-rename").onclick = () => act(async () => {
  await request("voice-profile-rename", {version: state.profile, name: byId("voice-catalog-name").value});
  await refresh();
  const profile = state.data.voiceCatalog.find(row => row.version === state.profile);
  if (profile) notice(uiText`Имя сохранено · ${voiceProfileLabel(profile)}`);
});
byId("select-voice-reference-takes").onclick = () => {
  const latest = new Map();
  for (const row of state.data.recordings) {
    if (row.reference_prompt && !row.evaluation_only) latest.set(row.reference_prompt, row.id);
  }
  state.refs = new Set(latest.values());
  state.profile = 0;
  renderRecordings();
  syncButtons();
};

/** Recheck on save to bind the report to the exact saved audio and ordering. */
function reviewReferences(save) {
  return act(async () => {
    byId("voice-reference-status").textContent = uiText("Сравниваем записи…");
    try {
      const report = await request("voice-profile-check", {
        refs: [...state.refs], save, name: save ? byId("voice-catalog-name").value : undefined,
      });
      state.referenceReport = report;
      if (report.profileVersion) {
        state.profile = report.profileVersion;
        state.refs = new Set(report.referenceIds);
        await refresh();
        notice(uiText`Версия ${report.profileVersion} сохранена.`);
      }
      renderVoiceReport(true);
    } catch (error) {
      byId("voice-reference-status").textContent = error.message;
      throw error;
    }
  });
}

byId("check-voice-profile").onclick = () => reviewReferences(false);
byId("save-checked-voice-profile").onclick = () => reviewReferences(true);
/** Share the selected profile and its exact take order across the workbench and synthesis. */
function selectVoiceProfile(version) {
  state.profile = version;
  const profile = state.data.profiles.find(item => item.version === version);
  if (profile) state.refs = new Set(JSON.parse(profile.refs));
  renderRecordings();
  syncButtons();
}
byId("export").onclick = () => act(async () => {
  const blob = await request("export", {refs: [...state.refs]});
  const url = URL.createObjectURL(blob);
  element("a", "", {href: url, download: "voice-corpus.zip"}).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
/** Auto-synthesis uses an independent evaluation recording and selected local engines. */
function updateAutoControls(working) {
  const models = [...state.models].filter(model => state.data?.engines[model]?.automatic);
  const references = [...state.refs].filter(id => id !== state.comparison).length;
  const active = state.data?.autoRuns?.some(run => run.status !== "stopped");
  const reason = active ? uiText("Автосинтез уже запущен.")
    : !state.comparison ? uiText("Выбери исходник для оценки в истории записей.")
    : references < 2 ? uiText("Добавь в профиль два образца отдельно от исходника.")
    : !models.length ? uiText("Выбери F5-TTS или Coqui.")
    : !state.data?.autoReady ? uiText("Для оценки нужны локальные Whisper и энкодер голоса.") : "";
  byId("auto-start").disabled = working || Boolean(reason);
  byId("auto-hint").textContent = reason || uiText`Образцов: ${references} · моделей: ${models.length}`;
}

byId("auto-form").onsubmit = event => {
  event.preventDefault();
  act(async () => {
    const {id} = await request("auto-synthesize", {
      comparison: state.comparison, refs: [...state.refs], checkpoints: state.checkpoints,
      models: [...state.models].filter(model => state.data?.engines[model]?.automatic),
      target: byId("auto-target").valueAsNumber, max_attempts: byId("auto-limit").valueAsNumber,
      minutes: byId("auto-minutes").valueAsNumber, stress: byId("try-stress").checked,
    });
    autoMap.select(id);
    await refresh();
    byId("auto-map-title").focus();
  });
};

/** Send a short trial as free text. Full takes retain the exact comparison transcript and options. */
async function submitSynthesis(trial) {
  if (processing.pending) throw new Error(uiText("Обрабатываю дорожку…"));
  const route = location.href;
  const {payload, missing, local} = externalTts.selection(state);
  const rules = dictionary.selection();
  if (missing || rules.missing) throw new Error(missing || rules.missing);
  if (rules.pronunciation) payload.pronunciation = rules.pronunciation;
  const script = byId("test-text").value;
  const text = trial ? trialText(script, state.language) : script;
  if (!text.trim()) throw new Error(uiText("Введи текст для синтеза."));
  const comparison = trial ? null : state.comparison || null;
  byId("synthesis-sample").pause();
  const submission = {text, ...payload,
    comparison, prosody: trial ? {} : {
      stress: local && byId("try-stress").checked && state.language === "ru" && state.models.has("f5"),
      pauses: byId("try-pauses").checked, tone: byId("try-tone").value,
      sequence: local && state.models.has("qwen") && Boolean(state.data?.recognition) && byId("try-voice-sequence").checked
    }, repeats: comparison ? Number(byId("repeats").value) : 1};
  // Only the handoff to a new run can release the current EQ source.
  let here;
  processing.setSubmitting(true);
  try {
    const {ids} = await request("synthesize", submission);
    here = location.href === route;
    trials.begin(ids, comparison || payload.refs[0], trial);
  } finally {
    processing.setSubmitting(false);
  }
  const submittedRoute = location.href;
  await refresh();
  if (here && location.href === submittedRoute) trials.focus();
}
byId("synthesize").onclick = () => act(() => submitSynthesis(false));
byId("synthesis-preview").onclick = () => act(() => submitSynthesis(true));
/** Keep approvals in order while moving between graphs and listening to other takes. */
function approveBlock(part, label, model) {
  if (state.blocks.length >= 12) return uiText("В сборке уже 12 фрагментов.");
  const duration = state.blocks.reduce((sum, item) => sum + item.endMs - item.startMs, part.endMs - part.startMs);
  if (duration > 90000) return uiText("Сборка должна быть не длиннее 90 секунд.");
  state.blocks.push({...part, label, model});
  renderBlockBin();
  return uiText`В сборке · ${state.blocks.length} фрагм.`;
}

/** Refresh the selected ranges and keep focus after keyboard edits. */
function renderBlockBin() {
  const list = byId("blocks");
  byId("block-title").parentElement.hidden = !state.blocks.length;
  renderBlocks(list, state.blocks, (index, delta) => {
    const [part] = state.blocks.splice(index, 1);
    if (delta) state.blocks.splice(index + delta, 0, part);
    renderBlockBin();
    const next = Math.min(index + delta, list.children.length - 1);
    (list.children[next]?.querySelector("button:not(:disabled)") || byId("jobs-title")).focus();
  });
  syncButtons();
}

byId("assemble-blocks").onclick = () => act(async () => {
  const {id} = await request("assemble-blocks", {blocks: state.blocks});
  await refresh();
  byId("jobs").querySelector(`[data-key="${id}"] .player-play`)?.focus();
  notice(uiText("Сборка сохранена. Прослушай стыки и скачай WAV."));
});

byId("assemble").onclick = () => act(async () => {
  await request("assemble", {ids: state.assembly});
  state.assembly = [];
  byId("assembly-order").textContent = "";
  byId("jobs").replaceChildren();
  await refresh();
  notice(uiText("Дорожка сохранена. Её можно скачать в списке результатов."));
});
byId("use-prompt").onclick = () => {
  byId("transcript").value = activeReading();
  byId("transcript").dispatchEvent(new Event("input"));
  byId("mark-prompt").checked = byId("reading-mode").value === "corpus";
  byId("transcript").focus();
  syncButtons();
};

for (const id of ["reading-mode", "story-part"]) {
  byId(id).onchange = () => {
    byId("mark-prompt").checked = false;
    renderReading(id === "reading-mode");
    syncButtons();
  };
}

/** Build a shareable local route with independent speech and interface settings. */
function pageUrl(path, anchor = "") {
  const query = new URLSearchParams();
  if (state.language === "en") query.set("lang", "en");
  if (uiLocale !== "ru" || new URLSearchParams(location.search).has("ui")) query.set("ui", uiLocale);
  return path + (query.size ? "?" + query : "") + (anchor ? "#" + anchor : "");
}

/** Keep history links functional even when opened directly in another tab. */
function updatePageLinks() {
  document.querySelector(".brand").href = pageUrl("/");
  byId("studio-link").href = pageUrl("/");
  byId("wiki-link").href = uiLocale === "ru" ? "/wiki/Home-ru.html" : "/wiki/Home.html";
  byId("tools-link").href = pageUrl("/tools");
  byId("storage-link").href = pageUrl("/storage");
  byId("settings-link").href = pageUrl("/settings");
  for (const link of document.querySelectorAll("#history-link, .history-jump")) link.href = pageUrl("/history");
  for (const link of document.querySelectorAll("[data-studio-link]")) {
    const url = new URL(link.href);
    link.href = pageUrl(url.pathname, url.hash.slice(1));
  }
}

const studioRoutes = {
  "/": ["studio", "record-title"], "/tools": ["tools", "media-title"],
  "/storage": ["storage", "storage-title"],
  "/history": ["history", "history-title"], "/settings": ["settings", "settings-title"],
};

/** Include the saved material's language independently of the current speech workspace. */
function materialUrl(id, language) {
  const route = new URL(pageUrl("/tools", "media-title"), location.origin);
  route.searchParams.set("transcript", id);
  route.searchParams.set("material_lang", language);
  return route.pathname + route.search + route.hash;
}

/** Open a saved transcript through the same route used by direct links and browser history. */
function openSavedMaterial(url) {
  if (mediaTools.isBusy()) {
    notice(uiText("Дождись завершения текущей операции."), true);
    return;
  }
  showPage("/tools", "media-title", url);
  return loadRouteMaterial();
}

/** Load the material selected by the URL after the tools panel is mounted. */
async function loadRouteMaterial() {
  if (location.pathname !== "/tools") return;
  const query = new URLSearchParams(location.search);
  const id = query.get("transcript");
  if (!id) return;
  await transcriptionLanguages;
  if (location.pathname !== "/tools" || new URLSearchParams(location.search).toString() !== query.toString()) return;
  const tag = query.get("material_lang");
  const known = [...byId("settings-material-language").options].some(option => option.value === tag);
  const language = known ? tag : state.language;
  const current = mediaTools.currentTranscript();
  if (current?.id === id && current.language === language) return;
  await mediaTools.openMaterial(id, language);
}

/** Show the panel containing the requested anchor, including older deep links. */
function showVoiceWorkspace(anchor) {
  trials.place(anchor);
  const target = byId(anchor);
  const view = target?.closest("[data-voice-workspace]")?.dataset.voiceWorkspace ?? "record";
  const studio = byId("studio-page");
  for (const panel of studio.querySelectorAll("[data-voice-workspace]")) {
    const hidden = panel.dataset.voiceWorkspace !== view;
    if (hidden && !panel.hidden) {
      for (const audio of panel.querySelectorAll("audio")) audio.pause();
    }
    panel.hidden = hidden;
  }
  if (view === "synthesis" && state.data) trialCatalog.sync(state);
  let top = !anchor || anchor === "title";
  for (const link of studio.querySelectorAll("[data-workspace-link]")) {
    if (link.dataset.workspaceLink === view) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
    if (link.hash === "#" + anchor) top = true;
  }
  const disclosure = target?.closest("details");
  if (disclosure && !disclosure.hidden) disclosure.open = true;
  return top;
}

/** Keep the recorder and each workspace mounted while switching pages. */
function showPage(path, anchor, navigate = false) {
  const [page, title] = studioRoutes[path] ?? studioRoutes["/"];
  const historyPage = path === "/history";
  const toolsPage = path === "/tools";
  if (!toolsPage || anchor === "record-title") mediaTools.review.close();
  if (!toolsPage && !byId("tools-page").hidden) {
    state.toolsCaptureRevision++;
    mediaTools.stopCapture();
    if (state.recorder?.state === "recording") state.recorder.stop();
  }
  for (const [name] of Object.values(studioRoutes)) {
    const mounted = byId(name + "-page");
    if (name === page || mounted.hidden) continue;
    for (const audio of mounted.querySelectorAll("audio")) audio.pause();
  }
  if (page !== "studio") deck.audio.pause();
  if (navigate) {
    const url = typeof navigate === "string" ? navigate : pageUrl(path, anchor);
    history.pushState(null, "", url);
  }
  moveAudioTools(toolsPage);
  const topOfWorkspace = page === "studio" ? showVoiceWorkspace(anchor)
    : toolsPage || !anchor || anchor === title;
  if (toolsPage) {
    const transcript = anchor !== "record-title";
    const section = transcript ? "media-title" : "record-title";
    byId("tools-recorder").hidden = transcript;
    byId("tools-transcript").hidden = !transcript;
    for (const link of byId("tools-page").querySelectorAll(".voice-workspace-nav a")) {
      if (link.hash === "#" + section) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    }
  }
  for (const [name] of Object.values(studioRoutes)) byId(name + "-page").hidden = name !== page;
  navigation.select(page + "-link");
  document.title = page === "studio" ? "ag-media-studio" : byId("studio-current-page").textContent + " · ag-media-studio";
  if (historyPage && state.data) renderHistory();
  if (page === "settings") {
    const fromSynthesis = ["catalog-title", "model-install-title", "mods-providers"].includes(anchor);
    byId("synthesis-return").hidden = !fromSynthesis;
    trialCatalog.invalidate();
    if (anchor === "model-install-title" || anchor === "mods-providers") byId(anchor).closest("details").open = true;
    if (anchor === "catalog-title") byId("catalog-filters").dataset.fromSynthesis = "true";
    settings.open(state.language);
  }
  if (page === "storage") storage.open();
  syncButtons();
  if (anchor || navigate) {
    const target = anchor === "title" || anchor === "tools-title" ? title : anchor;
    (byId(target) ?? byId(title)).focus({preventScroll: topOfWorkspace});
  }
  if (topOfWorkspace) window.scrollTo(0, 0);
}

/** Reuse the recorder and transcript panels so edits survive navigation. */
function moveAudioTools(toolsPage) {
  const recorder = byId("record-title").closest(".recorder");
  const media = byId("media-panel");
  if (toolsPage && recorder.parentElement.id !== "tools-recorder") {
    byId("tools-recorder").append(recorder);
    byId("tools-transcript").append(media);
  } else if (!toolsPage && recorder.parentElement.id === "tools-recorder") {
    byId("voice-record-workspace").append(recorder);
    byId("media-home").after(media);
  }
  media.hidden = !toolsPage;
  byId("corpus-reading").hidden = toolsPage;
  if (state.data) renderReading();
  else byId("prompt-check").hidden = toolsPage;
  byId("evaluation-only-field").hidden = toolsPage;
  byId("record-denoise-field").hidden = !toolsPage;
  byId("record-title").textContent = toolsPage ? uiText("Запись с шумоподавлением") : uiText("Студия голоса");
}

byId("history-search").oninput = byId("history-kind").onchange = byId("history-profile").onchange = () => {
  if (state.data) renderHistory();
};
byId("jobs-profile-filter").onchange = () => { if (state.data) renderJobs(); };
byId("archive-voice-library").onclick = () => changeVoiceArchive("archive");
byId("restore-voice-library").onclick = () => changeVoiceArchive("restore");

/** Synchronize all local selections with entries moved to the recoverable archive. */
function changeVoiceArchive(action) {
  if (action === "archive" && !confirm(uiText("Убрать в архив несвязанные записи и дубли этого языка?"))) return;
  return act(async () => {
    const changed = await request("voice-library", {action});
    if (action === "archive") {
      await discardVoiceItems(new Set([...changed.recordings, ...changed.results]));
    }
    await refresh();
    notice(action === "archive" ? uiText`В архиве: ${changed.recordings.length} записей и ${changed.results.length} дублей.`
      : uiText`Восстановлено: ${changed.recordings.length} записей и ${changed.results.length} дублей.`);
  });
}
byId("voice-comparison").addEventListener("toggle", event => {
  if (event.currentTarget.open) requestAnimationFrame(() => deck.draw());
  else deck.audio.pause();
});
for (const link of document.querySelectorAll(".studio-nav a, .brand, .history-jump, [data-studio-link]")) {
  link.onclick = event => {
    if (event.button || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return;
    const {pathname: path, hash} = new URL(link.href);
    // Documentation has its own document and must keep the active recording mounted.
    if (link.target === "_blank" || !Object.hasOwn(studioRoutes, path)) return;
    event.preventDefault();
    if (link.id === "synthesis-record-link") state.returnToScript = true;
    else if (hash === "#record-title" || hash === "#compare-title") state.returnToScript = false;
    if (link.id === "synthesize-with-profile") {
      externalTts.reset();
      if (state.comparison) chooseComparison("");
      syncButtons();
    }
    showPage(path, hash.slice(1) || studioRoutes[path][1], true);
  };
}
addEventListener("popstate", () => {
  const language = speechLanguage();
  const routeLocale = new URLSearchParams(location.search).get("ui");
  if (language !== state.language || (routeLocale && routeLocale !== uiLocale)) {
    location.reload();
    return;
  }
  showPage(location.pathname, location.hash.slice(1));
  loadRouteMaterial();
});

const journeySections = {
  studio: ["/", "title"], settings: ["/settings", "settings-title"], record: ["/tools", "record-title"], history: ["/history", "history-title"],
  storage: ["/storage", "storage-title"], transcript: ["/tools", "media-title"], profiles: ["/", "samples-title"],
  synthesis: ["/", "compare-title"], results: ["/", "jobs-title"],
};

/** Report user-visible journey state using semantic control names and stable IDs. */
function inspectJourney() {
  const report = mediaTools.currentTranscript();
  const controls = {};
  for (const id of ["record", "media-upload", "media-recording-submit", "media-srt", "media-json",
                    "media-overlay-toggle", "media-editor-gaze", "save-recording", "synthesize"]) {
    const control = byId(id);
    if (!control) continue;
    controls[id] = {visible: !control.closest("[hidden]"), enabled: !control.disabled};
  }
  return {
    page: location.pathname, section: location.hash.slice(1) || null, speechLanguage: state.language,
    interfaceLanguage: uiLocale, designProfile: document.documentElement.dataset.designProfile,
    colorMode: document.documentElement.dataset.colorMode, transcriptionLanguage: byId("media-speech-language").value,
    ready: Boolean(state.data), analysisRunning: mediaTools.isBusy(),
    recording: state.recorder?.state === "recording", cueCount: report?.segments.length ?? 0, controls,
    recentRecordings: (state.data?.recordings ?? []).slice(-12).reverse().map(({id, seconds}) => ({id, seconds})),
    recentJobs: (state.data?.jobs ?? []).slice(0, 12).map(({id, kind, status, model}) => ({id, kind, status, model})),
  };
}

/** Use the existing router and preserve sources that are being recorded or analyzed. */
function navigateJourney(target) {
  if (state.recorder?.state === "recording" || mediaTools.isBusy()) {
    throw Error(uiText("Дождись завершения текущей операции."));
  }
  const mcpDialog = byId("mcp-dialog");
  if (mcpDialog.open) {
    mcpDialog.dataset.navigation = "true";
    mcpDialog.close();
  }
  const [path, anchor] = journeySections[target];
  showPage(path, anchor, true);
  return inspectJourney();
}

/** Interpret the local route's language query. */
function speechLanguage() {
  return new URLSearchParams(location.search).get("lang") === "en" ? "en" : "ru";
}
state.language = speechLanguage();
byId("language").value = state.language;
updatePageLinks();
showPage(location.pathname, location.hash.slice(1));
await loadRouteMaterial();
mountStudioWebMcp(byId, {
  request, ui: {
    inspect: inspectJourney, navigate: navigateJourney,
    transcript: () => location.pathname === "/tools" ? mediaTools.currentTranscript() : null,
    contextRevision: () => location.pathname === "/tools" ? mediaTools.contextRevision() : null,
    review: (action, args) => {
      if (location.pathname !== "/tools" || byId("tools-transcript").hidden) throw Error(uiText("Открой результат анализа."));
      return mediaTools.review[action](args);
    },
    peopleCount: enabled => mediaTools.peopleCount(enabled),
    seek: ms => {
      if (location.pathname !== "/tools") throw Error(uiText("Открой раздел транскрипции."));
      return mediaTools.seek(ms);
    },
    transcribe: (id, signal) => {
      if (location.pathname !== "/tools") throw Error(uiText("Открой раздел транскрипции."));
      return mediaTools.transcribeRecording(id, signal);
    },
  },
});
await act(() => refresh(true));
for (const [anchor, panel] of [["stress-title", "stress-panel"], ["prosody-pilot-title", "prosody-pilot"]]) {
  if (location.hash === "#" + anchor && !byId(panel).hidden) byId(anchor).focus();
}
setInterval(async () => {
  if (state.busy || pollingNow || document.hidden) return;
  pollingNow = true;
  try {
    await refresh(false, true);
  } catch (error) {
    notice(error.message, true);
  } finally {
    pollingNow = false;
  }
}, 3000);

/** Report only measured changes between matched controls and explicit sample warnings. */
function renderCloneCheck(card, check) {
  if (check.originalReferenceFallback) {
    card.append(element("p", uiText("Использован исходный образец вместо сохранённой реплики")));
  }
  if (check.referenceIntrusions == null) {
    card.append(element("p", uiText("Слова из образца не проверены"), {className: "muted"}));
  } else if (check.referenceIntrusions > 0) {
    card.append(element("p", uiText`Возможные вставки из образца · ${check.referenceIntrusions}`));
  }
  if (!check.previousJob) return;
  const title = check.status === "regression"
    ? uiText("Проверьте качество после обновления") : uiText("Сравнение с предыдущей версией");
  const signed = new Intl.NumberFormat(uiLocale, {maximumFractionDigits: 3, signDisplay: "exceptZero"});
  const voice = signed.format(check.cosineDelta);
  const wer = signed.format(check.werDelta * 100);
  card.append(element("p", title + " · " + check.previousRevision.slice(0, 8)),
    element("p", uiText`Изменение сходства ${voice} · WER ${wer} п. п.`, {className: "muted"}));
}
