import {dubPlayer, pairMessages} from "./dub-chat.js";
import {apiText, uiText, whisperLanguageName} from "./i18n.js";
import {packMedia} from "./person-layer.js";
import {effectiveSpeaker} from "./speaker-label.js";
import {accentStyleLabel, voiceProfileLabel, voiceProfileSummary} from "./voice-catalog.js";

/** Edit dubbing text for the transcript clock and request a local dub package. */
export function mountVideoDub(find, request, dictionary) {
  const root = find("media-dub");
  const list = find("media-dub-cues");
  const jump = find("dub-jump");
  if (jump) jump.onclick = () => {
    root.open = true;
    root.querySelector("summary").focus({preventScroll: true});
    root.scrollIntoView({block: "start"});
  };
  const status = find("media-dub-status");
  const submit = find("media-dub-submit");
  const translate = find("media-dub-translate");
  const dubLanguage = find("media-dub-language");
  const translationField = find("media-dub-translation-field");
  const method = find("media-dub-translation-method");
  const translationStatus = find("media-dub-translation-status");
  const modOption = method.querySelector('[value="model"]');
  const whisperOption = method.querySelector('[value="whisper"]');
  const reduceAccent = find("media-dub-pronunciation");
  const expandInitialisms = find("media-dub-expand-initialisms");
  const useDictionary = find("media-dub-dictionary");
  const localProsody = find("media-dub-local-prosody");
  const profilePanel = find("media-dub-profiles");
  const player = dubPlayer(find("media-preview"));
  let preview;
  let source;
  let language;
  let target = dubLanguage.value;
  let rows = [];
  let active;
  let profileRequest = 0;
  let translationRequest = 0;
  let translationInfo;
  let preferredMethod;
  let profileLoading = false;
  let profileLoadFailed = false;
  const profileSelects = new Map();
  const profileDrafts = new Map();
  const pronunciationDrafts = new Map();
  let savedRules = [];

  /** A file, language or dictionary change requires a fresh dubbing opt-in. */
  function resetDictionary() {
    if (useDictionary.checked) invalidateTakes();
    savedRules = dictionary?.savedFor(target) || [];
    useDictionary.checked = false;
    find("media-dub-dictionary-field").hidden = !savedRules.length;
    find("media-dub-dictionary-help").hidden = !savedRules.length;
  }
  dictionary?.onSaved(resetDictionary);

  /** Use neutral pronunciation for Russian dubs unless the editor chose otherwise. */
  function setPronunciationDefault() {
    reduceAccent.checked = pronunciationDrafts.get(target) ?? (target === "ru" && language !== "ru");
  }

  function syncButton() {
    const unavailableProfile = [...profileSelects.values()].some(select => select.selectedOptions[0]?.disabled);
    submit.disabled = !source || !rows.length || active === source || profileLoading || profileLoadFailed || unavailableProfile;
    const working = Boolean(active && active === source);
    for (const row of rows) row.create.disabled = submit.disabled;
    const crossLanguage = Boolean(source && language !== target);
    translate.hidden = !crossLanguage || method.value === "manual";
    translate.disabled = working || !rows.length || (method.value === "model" && translationInfo?.status !== "ready");
    translationField.hidden = !crossLanguage;
    const message = crossLanguage && method.value !== "whisper" && translationInfo?.message;
    translationStatus.textContent = message ? apiText(message) : "";
    translationStatus.hidden = !message;
    dubLanguage.disabled = reduceAccent.disabled = expandInitialisms.disabled = method.disabled = working;
    localProsody.disabled = useDictionary.disabled = working;
    for (const select of profileSelects.values()) select.disabled = active === source;
  }

  /** Load verified voices for the delivery language and explicitly marked accent profiles. */
  async function loadProfiles() {
    const revision = ++profileRequest;
    profileSelects.clear();
    profilePanel.replaceChildren();
    profilePanel.hidden = true;
    profileLoading = Boolean(root.open && source && rows.length);
    profileLoadFailed = false;
    syncButton();
    if (!profileLoading) return;
    let profiles;
    try {
      ({profiles} = await request("voice-catalog", undefined, {language: target, purpose: "dubbing"}));
      profiles = profiles.filter(profile => profile.dubbingReady);
    } catch {
      if (revision !== profileRequest) return;
      profileLoading = false;
      profileLoadFailed = [...(profileDrafts.get(target)?.values() || [])].some(Boolean);
      if (profileLoadFailed) {
        profilePanel.hidden = false;
        profilePanel.textContent = uiText("Профили не загрузились. Открой дубляж заново.");
      }
      syncButton();
      return;
    }
    if (revision !== profileRequest) return;
    profileLoading = false;
    const drafts = profileDrafts.get(target) || new Map();
    profileDrafts.set(target, drafts);
    if (!profiles?.length && ![...drafts.values()].some(Boolean)) {
      syncButton();
      return;
    }
    profiles ||= [];
    const speakers = [...new Set(rows.map(row => row.cue.speaker).filter(Number.isInteger))];
    const versions = new Map(profiles.map(row => [String(row.version), row]));
    for (const speaker of speakers.slice(0, 24)) {
      const field = document.createElement("div");
      field.className = "media-dub-voice";
      field.dataset.agWidth = "content";
      field.dataset.agWidthMinEm = "6";
      const label = document.createElement("label");
      label.className = "select-field";
      label.textContent = uiText`Голос · спикер ${speaker}`;
      const select = document.createElement("select");
      select.add(new Option(uiText("Голос из видео"), ""));
      for (const profile of profiles) {
        const accent = accentStyleLabel(profile.accentStyle);
        const label = accent ? `${voiceProfileLabel(profile)} · ${accent}` : voiceProfileLabel(profile);
        const count = target === "ru" && profile.verifiedRussianTakes;
        select.add(new Option(count ? `${label} · RU × ${count}` : label, String(profile.version)));
      }
      const previous = drafts.get(speaker);
      if (previous && !versions.has(previous)) {
        const missing = new Option(uiText`Профиль ${previous} недоступен`, previous);
        missing.disabled = true;
        select.add(missing);
      }
      if (previous) select.value = previous;
      const evidence = document.createElement("p");
      evidence.className = "muted";
      evidence.id = `media-dub-voice-summary-${speaker}`;
      select.setAttribute("aria-describedby", evidence.id);
      const updateEvidence = () => {
        const chosen = versions.get(select.value);
        evidence.textContent = chosen ? voiceProfileSummary(chosen) : "";
        evidence.hidden = !chosen;
      };
      select.onchange = () => {
        drafts.set(speaker, select.value);
        for (const row of rows) if (row.cue.speaker === speaker) invalidate(row);
        updateEvidence();
        syncButton();
      };
      updateEvidence();
      profileSelects.set(speaker, select);
      label.append(select);
      field.append(label, evidence);
      profilePanel.append(field);
    }
    profilePanel.hidden = !profileSelects.size;
    syncButton();
  }

  /** Read the selected mod and whether the system has both languages, without sending cue text. */
  async function loadTranslator() {
    const revision = ++translationRequest;
    translationInfo = undefined;
    const canUseWhisper = target === "en" && ["ru", "zh"].includes(language);
    whisperOption.disabled = whisperOption.hidden = !canUseWhisper;
    modOption.disabled = true;
    method.value = preferredMethod === "manual" || !canUseWhisper ? "manual" : "whisper";
    syncButton();
    if (!root.open || !source || language === target) return;
    try {
      const info = await request("video-dub-text-translation", undefined, {source: language, target});
      if (revision !== translationRequest) return;
      translationInfo = info;
      const installedOrDownloadable = ["ready", "needs-languages"].includes(info.status);
      modOption.disabled = !installedOrDownloadable;
      modOption.textContent = info.provider === "builtin.apple-translation"
        ? uiText("Перевод Apple · офлайн") : uiText("Мод перевода");
      const usablePreference = preferredMethod === "manual" || preferredMethod === "whisper" && canUseWhisper;
      if (installedOrDownloadable && !usablePreference) method.value = "model";
      syncButton();
    } catch {
      if (revision === translationRequest) syncButton();
    }
  }

  method.onchange = () => {
    preferredMethod = method.value;
    status.textContent = "";
    syncButton();
  };
  root.ontoggle = () => {
    if (!root.open) {
      player.stop();
      return;
    }
    void loadProfiles();
    void loadTranslator();
  };

  /** Keep each language draft when switching dubbing language. */
  dubLanguage.onchange = () => {
    player.stop();
    invalidateTakes();
    for (const {cue, input, drafts, speaking, spokenDrafts, pitchDrafts} of rows) {
      drafts[target] = input.value;
      input.value = drafts[dubLanguage.value] ?? (dubLanguage.value === language ? cue.sourceText : "");
      spokenDrafts[target] = speaking.input.value;
      speaking.input.value = spokenDrafts[dubLanguage.value] ?? "";
      pitchDrafts[target] = speaking.pitch.value;
      speaking.pitch.value = pitchDrafts[dubLanguage.value] ?? "";
      speaking.updateSummary();
    }
    target = dubLanguage.value;
    updateHeadings();
    resetDictionary();
    setPronunciationDefault();
    status.textContent = "";
    void loadProfiles();
    void loadTranslator();
    syncButton();
  };

  reduceAccent.onchange = () => pronunciationDrafts.set(target, reduceAccent.checked);
  for (const control of [reduceAccent, expandInitialisms, useDictionary]) {
    control.addEventListener("change", invalidateTakes);
  }

  /** Show direction even with a same-language revoice. Never change the UI locale here. */
  function updateHeadings() {
    if (!rows.length) return;
    find("dub-source-title").textContent = uiText("Оригинал") + " · " + whisperLanguageName(language);
    const title = language === target ? uiText("Переозвучка") : uiText("Перевод");
    find("dub-target-title").textContent = title + " · " + whisperLanguageName(target);
    for (const row of rows) row.input.lang = target;
    progress();
  }

  /** Count actual filled translations, including partially completed manual batches. */
  function progress() {
    const count = rows.filter(row => row.input.value.trim()).length;
    find("dub-progress").textContent = uiText`Заполнено · ${count} из ${rows.length}`;
  }

  /** Keep a pending response from overwriting a newer edit, even if text changes back. */
  function invalidate(row) {
    if (preview?.row === row) preview.stale = true;
    player.discard(row);
  }

  /** Shared pronunciation settings affect every preview, regardless of speaker. */
  function invalidateTakes() {
    for (const row of rows) invalidate(row);
  }

  /** Use the export schema so pitch, tempo and explicit pronunciation match the final track. */
  function editedCue({cue, input, pace, speaking}) {
    const textKey = target === "en" ? "englishText" : "targetText";
    return {...cue, [textKey]: input.value.trim(), tempo: pace.value ? pace.valueAsNumber : undefined,
      spokenText: speaking.input.value.trim() || undefined,
      pitchSemitones: speaking.pitch.value ? speaking.pitch.valueAsNumber : undefined};
  }

  /** Short lines can borrow only a clean prompt from the same identified speaker. */
  function previewPayload(row) {
    const cue = editedCue(row);
    const profile = profileSelects.get(cue.speaker)?.value;
    const suitable = c => !c.overlap && c.endMs - c.startMs >= 800 && c.endMs - c.startMs <= 16000;
    let referenceCue;
    if (!profile && cue.speaker && !suitable(cue)) {
      referenceCue = rows.find(other => other.cue.speaker === cue.speaker && suitable(other.cue))?.cue;
    }
    return packMedia(source, {
      sourceLanguage: language, dubLanguage: target, cues: [cue], referenceCue,
      speakerProfiles: profile ? {[cue.speaker]: Number(profile)} : {},
      pronunciationMode: reduceAccent.checked ? "neutral" : "source",
      pronunciation: useDictionary.checked && savedRules.length ? savedRules : undefined,
      expandInitialisms: expandInitialisms.checked,
    });
  }

  /** Generate on explicit request only. A changed source, text or voice invalidates the take. */
  async function generate(row) {
    if (row.create.disabled || !rows.includes(row)) return;
    if (!row.input.value.trim()) {
      row.feedback.textContent = uiText("Сначала впишите текст дубляжа.");
      row.input.focus();
      return;
    }
    const invalid = [row.pace, row.speaking.pitch].find(field => !field.checkValidity());
    if (invalid) {
      row.speaking.details.open = true;
      invalid.reportValidity();
      return;
    }
    const task = {row, controller: new AbortController()};
    preview = task;
    active = source;
    syncButton();
    row.feedback.textContent = uiText("Создаём дубль…");
    try {
      const wav = await request("video-dub-preview", previewPayload(row), {signal: task.controller.signal});
      if (preview !== task || task.stale) return;
      if (!wav.size || wav.type !== "audio/wav") throw new Error(uiText("Не удалось воспроизвести звук."));
      player.store(row, wav);
    } catch (error) {
      if (preview === task && !task.stale) row.feedback.textContent = error.message;
    } finally {
      if (preview === task) {
        preview = undefined;
        active = undefined;
        syncButton();
        if (task.stale) row.feedback.textContent = uiText("Текст изменён. Создайте дубль заново.");
      }
    }
  }

  /** Apply the ordered translation batch only to the exact still-empty text fields. */
  async function fillTranslation(file, outputLanguage, selectedMethod) {
    const visibleRows = rows;
    const needed = rows.filter(row => !row.input.value.trim());
    if (!needed.length) return true;
    const result = selectedMethod === "model"
      ? await request("video-dub-text-translation", {
        sourceLanguage: language, targetLanguage: outputLanguage, provider: translationInfo?.provider,
        texts: needed.map(row => row.cue.sourceText),
      })
      : await request("video-dub-translate", packMedia(file, {
        sourceLanguage: language, cues: needed.map(row => row.cue),
      }));
    if (source !== file || rows !== visibleRows || target !== outputLanguage) return false;
    for (const [index, {input}] of needed.entries()) {
      if (!input.value.trim()) input.value = result.translations[index] ?? "";
    }
    progress();
    return true;
  }

  translate.onclick = async () => {
    if (translate.disabled) return;
    if (rows.every(row => row.input.value.trim())) {
      status.textContent = uiText("Текст перевода уже заполнен.");
      return;
    }
    const file = source;
    active = file;
    syncButton();
    status.textContent = uiText("Готовим черновой перевод…");
    try {
      if (await fillTranslation(file, target, method.value)) {
        status.textContent = uiText("Проверь перевод перед синтезом.");
      }
    } catch (error) {
      if (source === file) status.textContent = error.message;
    } finally {
      if (active === file) active = undefined;
      syncButton();
    }
  };

  function download(blob) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = target === "en" ? "english-dub.zip" : "russian-dub.zip";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }

  submit.onclick = async () => {
    if (submit.disabled) return;
    const invalid = rows.flatMap(({pace, speaking}) => [pace, speaking.pitch])
      .find(field => !field.checkValidity());
    if (invalid) {
      invalid.closest("details")?.setAttribute("open", "");
      invalid.reportValidity();
      return;
    }
    const file = source;
    const outputLanguage = target;
    const selectedMethod = method.value;
    const speakerProfiles = Object.fromEntries([...profileSelects]
      .filter(([, select]) => select.value).map(([speaker, select]) => [speaker, Number(select.value)]));
    const pronunciationMode = reduceAccent.checked ? "neutral" : "source";
    const pronunciation = useDictionary.checked && savedRules.length ? savedRules : undefined;
    active = file;
    syncButton();
    try {
      if (selectedMethod === "model" && language !== outputLanguage && rows.some(row => !row.input.value.trim())) {
        status.textContent = uiText("Готовим черновой перевод…");
        if (!await fillTranslation(file, outputLanguage, selectedMethod)) return;
      }
      const textKey = outputLanguage === "en" ? "englishText" : "targetText";
      const cues = rows.map(editedCue);
      const missing = cues.findIndex(cue => !cue[textKey]);
      if (missing >= 0) {
        status.textContent = uiText("Заполни текст дубляжа для каждой реплики.");
        rows[missing].input.focus();
        return;
      }
      status.textContent = uiText("Отделяем фон и собираем дорожку дубляжа…");
      const blob = await request("video-dub", packMedia(file, {
        sourceLanguage: language, dubLanguage: outputLanguage, cues,
        pronunciationMode, pronunciation,
        expandInitialisms: expandInitialisms.checked,
        localProsodyMatrix: localProsody.checked,
        speakerProfiles,
      }));
      if (source !== file) return;
      download(blob);
      status.textContent = uiText("Дубляж сохранён.");
    } catch (error) {
      if (source === file) status.textContent = error.message;
    } finally {
      if (active === file) active = undefined;
      syncButton();
    }
  };

  return {setData(file, data, video = true) {
    if (preview) {
      preview.controller.abort();
      preview = undefined;
      active = undefined;
    }
    player.reset(file);
    submit.hidden = !video;
    find("dub-audio-only").hidden = video;
    const previous = new Map();
    if (source === file) {
      for (const {cue, input, pace, drafts, speaking, spokenDrafts, pitchDrafts} of rows) {
        previous.set(cue.startMs + "/" + cue.endMs + "/" + cue.speaker, {drafts: {...drafts, [target]: input.value}, tempo: pace.value,
          sourceText: cue.sourceText, spokenDrafts: {...spokenDrafts, [target]: speaking.input.value},
          pitchDrafts: {...pitchDrafts, [target]: speaking.pitch.value},
          speakingOpen: speaking.details.open});
      }
    } else {
      root.open = false;
      preferredMethod = undefined;
      status.textContent = "";
      profileDrafts.clear();
      pronunciationDrafts.clear();
      resetDictionary();
    }
    source = file;
    language = data?.language;
    setPronunciationDefault();
    const canDub = file && data?.segments?.length && ["ru", "en", "zh", "ja"].includes(language);
    root.hidden = !canDub;
    if (jump) jump.hidden = !canDub;
    list.replaceChildren();
    rows = [];
    for (const segment of canDub ? data.segments : []) {
      const {startMs, endMs, text} = segment;
      const speaker = effectiveSpeaker(segment);
      const row = document.createElement("li");
      const name = speaker ? uiText`Спикер ${speaker}` : uiText("Спикер не определён");
      const alias = data.speakerNames?.[speaker];
      const displayName = typeof alias === "string" && alias.trim() ? alias : name;
      const label = document.createElement("label");
      label.className = "select-field";
      label.classList.add("dub-edit");
      const input = document.createElement("textarea");
      input.rows = 2;
      input.maxLength = 1000;
      input.setAttribute("aria-label", uiText`Текст дубляжа реплики ${rows.length + 1}`);
      const saved = previous.get(startMs + "/" + endMs + "/" + speaker);
      const drafts = saved?.drafts ?? {};
      input.value = drafts[target] ?? (language === target ? text : "");
      label.append(input);
      const spokenDrafts = saved?.sourceText === text ? saved.spokenDrafts : {};
      const pitchDrafts = saved?.sourceText === text ? saved.pitchDrafts : {};
      const speaking = spokenEditor(rows.length + 1, spokenDrafts[target] ?? "", pitchDrafts[target] ?? "",
        saved?.speakingOpen);
      const paceLabel = document.createElement("label");
      paceLabel.className = "select-field media-dub-pace";
      paceLabel.textContent = uiText("Темп (×)");
      const pace = document.createElement("input");
      pace.type = "number";
      pace.min = "0.8";
      pace.max = "1.8";
      pace.step = "0.01";
      pace.placeholder = uiText("Авто");
      pace.setAttribute("aria-label", uiText`Темп реплики ${rows.length + 1} (×, пустое поле — авто)`);
      pace.value = saved?.tempo ?? "";
      paceLabel.append(pace);
      const voiceProfileId = speaker === segment.profileSpeakerNumber ? segment.voiceProfileId : undefined;
      const view = {item: row, label, paceLabel, cue: {startMs, endMs, speaker, voiceProfileId, sourceText: text, overlap: Boolean(segment.overlap)},
        input, pace, drafts, speaking, spokenDrafts, pitchDrafts};
      rows.push(view);
      pairMessages(view, displayName, rows.length, player, generate);
      row.querySelector(".dub-text").lang = language;
      row.addEventListener("input", event => {
        invalidate(view);
        if (event.target === input) progress();
      });
      list.append(row);
    }
    updateHeadings();
    syncButton();
    void loadProfiles();
    void loadTranslator();
  }};
}

/** Add an optional pronunciation edit with a visible indicator when it is applied. */
function spokenEditor(number, value, pitchValue, open) {
  const details = document.createElement("details");
  details.className = "media-dub-spoken";
  details.open = Boolean(open);
  const summary = document.createElement("summary");
  const input = document.createElement("textarea");
  input.rows = 2;
  input.maxLength = 1000;
  input.value = value;
  input.placeholder = uiText("Только для голоса. Субтитры сохраняют текст дубляжа.");
  input.setAttribute("aria-label", uiText`Как произнести реплику ${number}`);
  const pitchLabel = document.createElement("label");
  pitchLabel.className = "select-field media-dub-pace";
  pitchLabel.textContent = uiText("Высота (полутоны)");
  const pitch = document.createElement("input");
  pitch.type = "number";
  pitch.min = "-1.5";
  pitch.max = "1.5";
  pitch.step = "0.1";
  pitch.placeholder = "0";
  pitch.value = pitchValue;
  pitch.setAttribute("aria-label", uiText`Высота реплики ${number} (полутоны)`);
  pitchLabel.append(pitch);
  const updateSummary = () => {
    summary.textContent = uiText(input.value.trim() || Number(pitch.value) ? "Произношение изменено" : "Как произнести");
  };
  input.addEventListener("input", updateSummary);
  pitch.addEventListener("input", updateSummary);
  updateSummary();
  details.append(summary, input, pitchLabel);
  return {details, input, pitch, updateSummary};
}
