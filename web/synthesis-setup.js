import {modelMeasurements} from "./studio-model-catalog.js";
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

/**
 * Read the local TTS inventory only when the synthesis workspace requests it.
 * @param find Resolve a Studio control by ID.
 * @param request Studio API client with AbortSignal support.
 * @param refreshStudio Redraw the current engines after measurements arrive.
 * @param reportError Display an inventory error without blocking the synthesis controls.
 * @returns Synchronization, card decoration and cache invalidation hooks.
 */
export function mountTrialCatalog(find, request, refreshStudio, reportError) {
  let current = null;
  const providers = new Map();

  /**
   * Drop measurements after installation or provider changes, including any pending read.
   */
  function invalidate() {
    current?.controller.abort();
    current = null;
    providers.clear();
    // Settings may change installation state while the mounted cards stay hidden.
    for (const meta of find("engines").querySelectorAll(".trial-model-meta")) meta.remove();
  }

  /**
   * Keep capability-specific rows only. A superseded read must never repaint the new language.
   * @param read The identity and cancellation handle of one inventory request.
   * @returns Resolves when the request has been handled or superseded.
   */
  async function load(read) {
    try {
      const report = await request("mods/models", {task: "tts", language: read.language}, {signal: read.controller.signal});
      if (read !== current) return;
      providers.clear();
      for (const item of report.providers) {
        if (item.capability === "synthesis.tts") providers.set(item.id, item);
      }
    } catch (error) {
      if (read !== current) return;
      // Avoid a failing network request on every keystroke or job poll.
      read.retryAt = Date.now() + 30000;
      reportError(error.message);
      return;
    }
    // Only live plans can change while installation and provider IDs stay the same.
    if ([...providers.values()].some(item =>
      item.weightPlan?.budgetSource === "live" || item.weightPlan?.availableMiB != null)) {
      read.retryAt = Date.now() + 30000;
    }
    if (read.updateBudget) {
      // Preserve focus, open disclosures and selected voices during a budget refresh.
      for (const meta of find("engines").querySelectorAll(".trial-model-meta")) {
        const item = providers.get(meta.dataset.provider);
        const plan = meta.querySelector(".trial-model-plan");
        if (plan) plan.textContent = item ? modelMeasurements(item).weights : "";
      }
      return;
    }
    refreshStudio();
  }

  /**
   * Share outstanding and completed reads across text edits, selection changes and polling.
   * @param state Studio state for the visible synthesis workspace.
   * @returns The inventory promise or undefined before Studio has loaded the engines.
   */
  function sync(state) {
    if (!state.data?.engines) return;
    const key = [state.language];
    for (const row of synthesisEngines(state.data.engines)) key.push(row.key, row.model.ready);
    const signature = JSON.stringify(key);
    const retryDue = current?.retryAt && Date.now() >= current.retryAt;
    if (current?.signature === signature && !retryDue) return current.promise;
    const updateBudget = current?.signature === signature && providers.size > 0;
    if (current && !updateBudget) invalidate();
    current = {signature, language: state.language, controller: new AbortController(), updateBudget};
    current.promise = load(current);
    return current.promise;
  }

  /**
   * Link to the existing versioned provider selector without changing any preferences.
   * @returns An explanation and a settings link that preserves the mounted workspace.
   */
  function overrideNotice() {
    const note = document.createElement("small");
    note.className = "trial-model-override";
    const link = document.createElement("a");
    link.href = "/settings#mods-providers";
    link.textContent = uiText("Выбор обработчиков");
    link.addEventListener("click", event => {
      // Leave modified clicks to the browser so the settings link works in a new tab.
      if (event.button || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return;
      event.preventDefault();
      const panel = find("mods-providers");
      panel.tabIndex = -1;
      panel.closest("details").open = true;
      window.dispatchEvent(new CustomEvent("ag-trial-providers"));
    });
    note.append(uiText("Для всех запусков выбран один обработчик. Чтобы сравнить модели, верни «По умолчанию»."), " ", link);
    return note;
  }

  /**
   * Annotate a slot with its actual provider's measurements. Readiness remains server-controlled.
   * @param card Newly rendered engine card.
   * @param row One entry returned by synthesisEngines.
   */
  function decorate(card, row) {
    if (row.model.actualProvider) card.append(overrideNotice());
    const item = providers.get(row.key);
    if (!item) return;
    const {status, size, weights} = modelMeasurements(item);
    const meta = document.createElement("small");
    meta.className = "trial-model-meta";
    meta.dataset.provider = row.key;
    meta.dataset.agWidth = "fill";
    const fields = {state: status, size: size && uiText`На диске · ${size}`, plan: weights};
    for (const [field, value] of Object.entries(fields)) {
      if (!value) continue;
      const detail = document.createElement("span");
      detail.className = "trial-model-" + field;
      if (field === "plan") detail.dataset.agWidth = "content";
      detail.textContent = value;
      meta.append(detail);
    }
    card.append(meta);
  }

  return {sync, decorate, invalidate};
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

  /** Offer the shortest valid path for a missing reference; keep usable saved profiles available. */
  function showStart(state, local) {
    const data = state.data;
    const needsSample = local && data && !state.refs.size;
    const canPick = data?.voiceCatalog?.some(profile => profile.synthesisReady);
    find("synthesis-local-profile").hidden = !local || Boolean(needsSample && !canPick);
    find("synthesis-start").hidden = !needsSample;
    find("synthesis-profile-link").hidden = !data?.recordings.some(take => !take.evaluation_only);
  }

  /** Show what the next action runs before asking the user to start it. */
  function showActions(selection, missing, working) {
    const preview = find("synthesis-preview");
    const full = find("synthesize");
    const comparing = selection.payload.models.length > 1;
    preview.hidden = !excerpt;
    preview.textContent = excerpt === lastText.trim() ? uiText("Создать пробы") : uiText("Проба первой фразы");
    preview.disabled = preview.hidden || working || Boolean(missing);
    preview.classList.toggle("primary", comparing && !preview.hidden);
    full.classList.toggle("primary", !comparing || preview.hidden);
    const hint = find("synthesis-probe-text");
    hint.hidden = preview.hidden || Boolean(missing);
    hint.textContent = hint.hidden ? "" : uiText`По одной пробе на модель · «${excerpt}»`;
  }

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
    const needsVoice = selection.local && !state.refs.size;
    const reason = needsVoice ? uiText("Для запуска нужен образец голоса.") : missing;
    const hint = state.data ? reason || uiText`Выбрано для синтеза · ${names.join(" + ")}` : "";
    const statusLine = find("synthesis-hint");
    if (statusLine.textContent !== hint) statusLine.textContent = hint;
    if (mode.value !== previousMode) {
      find("external-tts-options").open = mode.value !== "local";
      const help = {
        local: uiText("Локальный профиль"),
        external: uiText("Локальный TTS API"),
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
    showStart(state, selection.local);
    showActions(selection, missing, working);
    const count = state.models.size;
    const ready = synthesisEngines(state.data?.engines || {}).filter(row => row.model.ready).length;
    const comparing = find("synthesis-compare").checked;
    const summary = comparing && count === 1 && ready >= 2
      ? uiText("Выбери ещё одну модель для сравнения")
      : uiText`Доступно: ${ready} · выбрано: ${count}`;
    const status = find("trial-model-summary");
    if (status.textContent !== summary) status.textContent = summary;
    find("synthesis-local-models").hidden = !selection.local;
    const inputs = find("engines").querySelectorAll("input");
    for (const input of inputs) input.disabled = working || !state.data?.engines[input.value]?.ready;
    find("synthesis-compare").disabled = working || inputs.length < 2;
  };
}
