import {uiText} from "./i18n.js";

/** Explain what changed in this take without implying a perceptual quality rating. */
export function externalQualitySummary(report) {
  if (!Number.isFinite(report?.after?.peakDbfs)) return "";
  const steps = [uiText`Пик после обработки: ${report.after.peakDbfs.toFixed(1)} dBFS`];
  if (report.gainDb > 0) steps.push(uiText`Усиление: +${report.gainDb.toFixed(1)} дБ`);
  const removed = report.trimStartMs + report.trimEndMs;
  if (removed > 0) steps.push(uiText`Убрано тишины по краям: ${removed} мс`);
  if (report.warnings?.includes("clipping")) steps.push(uiText("Пики исходной записи обрезаны"));
  return steps.join(" · ");
}

/** Build the same selection for button validation and submission. Only local engines use references. */
export function synthesisSelection(state, mode, fields, discoveredModels = []) {
  const external = state.data?.engines.external?.ready && (mode === "external" || mode === "mixed");
  const local = !external || mode === "mixed";
  const models = local ? [...state.models].filter(id => id !== "external") : [];
  const payload = {
    models, refs: local ? [...state.refs] : [], profile: local ? state.profile : 0,
    checkpoints: local ? state.checkpoints : {},
  };
  let missing = "";
  if (local && !payload.refs.length) missing = uiText("Добавь запись в профиль.");
  else if (local && !models.length) missing = uiText("Выбери модель для синтеза.");
  if (external) {
    const model = fields.model.value.trim();
    const voice = fields.voice.value.trim();
    if (!model || !voice) missing = uiText("Укажи ID внешней модели и голоса.");
    payload.externalTts = {model, voice, instructions: fields.instructions.value.trim()};
    const engine = discoveredModels.find(item => item.id === model);
    if (!missing && payload.externalTts.instructions && engine?.supports_instruct === false) {
      missing = uiText("Эта модель не поддерживает инструкции. Удали их или выбери другую модель.");
    }
    const speed = Number(fields.speed.value || 1);
    if (fields.speed.validity?.badInput || !Number.isFinite(speed) || speed < 0.25 || speed > 4) {
      missing = uiText("Выберите темп от 0,25 до 4.");
    } else if (speed !== 1) {
      payload.externalTts.speed = speed;
    }
    models.push("external");
  }
  return {payload, missing, local};
}

/** VoiceStudio controls each engine's variant. Only the engine ID belongs in the speech request. */
function submodelHints(model) {
  const hints = [];
  const variants = model.curated_models || [];
  const active = model.active_model_id;
  if (active) {
    const selected = variants.find(item => item.key === active) || variants.find(item => item.repo_id === active);
    const title = selected?.label && selected.label !== active ? `${selected.label} (${active})` : active;
    hints.push(`${uiText("Активная подмодель")} — ${title}`);
  }
  if (variants.length) {
    const labels = variants.slice(0, 5).map(item => item.label || item.key);
    if (variants.length > labels.length) labels.push("…");
    hints.push(`${uiText("Варианты в VoiceStudio")} — ${labels.join(", ")}`);
  }
  return hints;
}

/** Regional codes share a language. An incomplete list is advisory only. */
function languageNotListed(language, codes) {
  if (!["ru", "en"].includes(language)) return false;
  for (const code of codes) {
    if (!/^[a-z]{2}(?:[-_]|$)/i.test(code) || code.slice(0, 2).toLowerCase() === language) return false;
  }
  return true;
}

/** Keep availability, installation and live runtime state distinct. Unknown features stay unlabelled. */
export function engineHints(model, voice, language) {
  const engine = [];
  const profile = [];
  let instructions = "";
  if (model) {
    if (model.name && model.name !== model.id) engine.push(model.name);
    if (model.active) engine.push(uiText("Активная модель"));
    else if (model.loaded) engine.push(uiText("Загружена в память"));
    else if (model.installed) engine.push(uiText("Установлена"));
    else if (model.available) engine.push(uiText("Доступна"));
    engine.push(...submodelHints(model));
    if (model.effective_device) engine.push(model.effective_device);
    if (model.languages?.length) {
      const languages = model.languages.slice(0, 5).join(", ");
      engine.push(model.languages.length > 5 ? languages + "…" : languages);
      if (languageNotListed(language, model.languages)) {
        engine.push(uiText("Языка синтеза нет в списке модели. Проверь поддержку в VoiceStudio."));
      }
    }
    if (model.supports_cloning) engine.push(uiText("Клонирование голоса"));
    if (model.supports_emotion) engine.push(uiText("Эмоции"));
    if (model.supports_instruct === false) instructions = uiText("Модель не поддерживает инструкции.");
    else if (model.instruct_vocabulary === "tags") instructions = uiText("Укажи теги атрибутов голоса.");
    else if (model.supports_instruct || model.instruct_vocabulary === "freeform") {
      instructions = uiText("Модель поддерживает инструкции.");
    }
  }
  if (voice) {
    if (voice.name && voice.name !== voice.id) profile.push(voice.name);
    if (voice.type === "profile") profile.push(uiText("Голосовой профиль"));
    else if (voice.type === "openai_alias") profile.push(uiText("Псевдоним OpenAI"));
    if (voice.language) profile.push(voice.language);
  }
  return {model: engine.join(" · "), voice: profile.join(" · "), instruction: instructions};
}

/** Load suggestions on demand. Discovery never changes a user's selection or typed IDs. */
export function mountExternalTts(find, request, onChange) {
  const mode = find("external-tts-mode");
  const load = find("external-tts-discover");
  const status = find("external-tts-status");
  const fields = {
    model: find("external-tts-model"), voice: find("external-tts-voice"),
    speed: find("external-tts-speed"), instructions: find("external-tts-instructions"),
  };
  let catalog = {models: [], voices: []};
  let language;
  /** Keep duplicate names distinguishable and leave the manual ID intact when there is no match. */
  function setChoices(kind, items) {
    const prefix = "external-tts-" + kind;
    const suggestions = [];
    const choices = [];
    if (items.length) {
      const prompt = new Option(uiText("Выбери из списка или введи ID"), "");
      prompt.disabled = true;
      choices.push(prompt);
    }
    for (const {id, name} of items) {
      suggestions.push(new Option(name || id, id));
      choices.push(new Option(name && name !== id ? `${name} (${id})` : id, id));
    }
    find(prefix + "s").replaceChildren(...suggestions);
    find(prefix + "-choice").replaceChildren(...choices);
    find(prefix + "-choice-wrap").hidden = !items.length;
  }

  /** Match exact IDs without making catalog discovery a condition of synthesis. */
  function showHints() {
    const model = catalog.models.find(item => item.id === fields.model.value.trim());
    const voice = catalog.voices.find(item => item.id === fields.voice.value.trim());
    find("external-tts-model-choice").value = model?.id ?? "";
    find("external-tts-voice-choice").value = voice?.id ?? "";
    for (const [kind, hint] of Object.entries(engineHints(model, voice, language))) {
      const node = find("external-tts-" + kind + "-hint");
      node.textContent = hint;
      node.hidden = !hint;
    }
  }
  mode.onchange = fields.speed.oninput = fields.instructions.oninput = onChange;
  /** Refresh validation and both hints when a manual or catalog selection changes. */
  function idChanged() {
    showHints();
    onChange();
  }
  for (const kind of ["model", "voice"]) {
    fields[kind].oninput = idChanged;
    const choice = find("external-tts-" + kind + "-choice");
    choice.onchange = () => {
      if (!choice.value) return;
      fields[kind].value = choice.value;
      idChanged();
    };
  }
  load.onclick = async () => {
    load.disabled = true;
    status.textContent = uiText("Загружаем список…");
    try {
      const {models, voices} = await request("external-tts-catalog", {});
      setChoices("model", models);
      setChoices("voice", voices);
      catalog = {models, voices};
      status.textContent = uiText`Моделей: ${models.length} · голосов: ${voices.length}. Можно ввести ID вручную.`;
    } catch {
      catalog = {models: [], voices: []};
      setChoices("model", []);
      setChoices("voice", []);
      status.textContent = uiText("Список недоступен. Проверь запуск сервиса или введи ID вручную.");
    } finally {
      load.disabled = false;
      idChanged();
    }
  };
  return {
    /** A language change or explicit profile action returns to local synthesis. */
    reset() { mode.value = "local"; },
    /** Read current values even if a browser completed them without firing input events. */
    selection(state) { return synthesisSelection(state, mode.value, fields, catalog.models); },
    /** Retain edits across polling, but drop consent when the provider disappears. */
    sync(state, working) {
      const ready = Boolean(state.data?.engines.external?.ready);
      if (language !== state.language) {
        language = state.language;
        showHints();
      }
      if (!ready) mode.value = "local";
      mode.disabled = working || !ready;
      find("external-tts-settings").hidden = !ready;
      find("external-tts-unavailable").hidden = ready || !state.data;
      find("external-tts-active").hidden = mode.value === "local";
      return this.selection(state);
    },
  };
}
