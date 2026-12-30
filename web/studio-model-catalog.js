import {uiLocale, uiText} from "./i18n.js";
import {mountHubExamples, mountRecognizerTrials} from "./model-trials.js";

const TASKS = {
  tts: "Синтез речи", asr: "Распознавание речи", video: "Видео", objects: "Поиск предметов",
  depth: "Глубина кадра", cleanup: "Очистка звука", audio: "Звук", other: "Прочее",
};

/** Keep unclassified providers visible, preserving server order within a task. */
export function taskGroups(providers, task) {
  const groups = new Map();
  for (const provider of providers) {
    const key = Object.hasOwn(TASKS, provider.group) ? provider.group : "other";
    if (task && task !== key) continue;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(provider);
  }
  return groups;
}

/**
 * Explain a new worker's estimated memory separately from a manual weight budget.
 * @param plan A live forecast or simulated weight ceiling in MiB.
 * @returns Localized facts, excluding any amounts that could not be measured.
 */
function loadingFacts(plan) {
  if (plan.reason === "budget_unavailable") return [uiText("Не удалось проверить доступную память")];
  const facts = [];
  if (plan.budgetSource === "simulation") facts.push(uiText("Расчёт по заданному бюджету весов"));
  if (plan.mode === "staged") {
    facts.push(uiText`Загрузка по слоям, в памяти остаются ${plan.retainedLayers} из ${plan.totalLayers}`);
  } else if (plan.mode === "blocked") {
    if (plan.reason === "weight_limit") {
      facts.push(uiText("Лимит весов ниже минимума для запуска"));
    } else {
      const fullOnly = plan.fullMiB > 0 && plan.minimumMiB === plan.fullMiB;
      facts.push(fullOnly ? uiText("Недостаточно памяти для полной загрузки") : uiText("Недостаточно памяти для одного блока"));
    }
  } else if (plan.mode === "full") facts.push(uiText("Полная загрузка"));
  if (Number.isSafeInteger(plan.requiredMiB) && Number.isSafeInteger(plan.availableMiB)) {
    facts.push(uiText`Для нового запуска нужно ≈ ${plan.requiredMiB} МиБ ОЗУ, доступно ${plan.availableMiB} МиБ`);
  }
  if (Number.isSafeInteger(plan.reserveMiB) && plan.reserveMiB > 0) {
    facts.push(uiText("Резерв для работы {0} МиБ", plan.reserveMiB));
  }
  facts.push(uiText`Для весов доступно ${plan.budgetMiB} МиБ, минимум ${plan.minimumMiB} МиБ`);
  return facts;
}

/**
 * Split catalog measurements so the trial can omit unavailable sizes and language lists.
 * @param item A provider from mods/models. The budget is for weights only.
 * @returns Localized status, local file size and weight estimates, with empty strings for missing data.
 */
export function modelMeasurements(item) {
  const status = [];
  if (item.installed == null) status.push(uiText("Установка не проверена"));
  else status.push(uiText(item.installed ? "Установлена" : "Не установлена"));
  if (item.compatible == null) status.push(uiText("Совместимость не проверена"));
  else status.push(uiText(item.compatible ? "Совместима" : "Несовместима"));

  let size = "";
  if (item.sizeBytes != null) {
    const mib = (item.sizeBytes / 1048576).toLocaleString(uiLocale, {maximumFractionDigits: 2});
    size = item.sizeBytes < 10486 ? uiText`${item.sizeBytes} Б` : uiText`${mib} МиБ`;
  }
  const weights = [];
  // A pinned download estimate is useful before installation, but must not replace measured bytes.
  if (item.memoryMiB != null && !size) weights.push(uiText`Веса ≈ ${item.memoryMiB} МиБ`);
  if (item.weightPlan) weights.push(...loadingFacts(item.weightPlan));
  return {status: status.join(" · "), size, weights: weights.join(" · ")};
}

/**
 * Include unknown measurements explicitly in the full settings catalog.
 * @param item A single provider report, possibly with no known languages.
 * @returns One line of details suitable for plain text.
 */
export function modelFacts(item) {
  const {status, size, weights} = modelMeasurements(item);
  const details = [status, size ? uiText("На диске · {0}", size) : uiText("Размер неизвестен")];
  if (weights) details.push(weights);
  if (item.languages?.length > 5) details.push(uiText`Языков · ${item.languages.length}`);
  else if (item.languages?.length) details.push(item.languages.join(", "));
  return details.join(" · ");
}

/** Send only fields from the chosen source. Hidden paths must never enter a Hub request. */
export function importRequest(data) {
  const names = ["id", "capability", "sha256"];
  if (data.get("source") === "hf") names.push("repo", "revision", "filename");
  else names.push("path");
  const payload = {};
  for (const key of names) {
    const value = data.get(key)?.trim();
    if (value) payload[key] = value;
  }
  return payload;
}

/** Toggle validation along with visibility so switching source preserves the user's draft. */
function mountImport(form, change) {
  const fields = form.elements;
  fields.source.addEventListener("change", () => {
    const remote = fields.source.value === "hf";
    for (const name of ["path", "repo", "revision", "filename"]) {
      const field = fields[name];
      field.disabled = name === "path" ? remote : !remote;
      field.required = !field.disabled && name !== "revision";
      field.parentElement.hidden = field.disabled;
    }
    fields.sha256.required = remote;
  });
  form.addEventListener("submit", event => {
    event.preventDefault();
    if (form.reportValidity()) change("install", importRequest(new FormData(form)));
  });
}

/** Construct plain-text labels even when a provider name comes from a user package. */
function label(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

/** Localize budget explanations while preserving the original language codes and numeric estimates. */
function modelReason(reason) {
  if (uiLocale === "ru") return reason;
  const parts = [];
  for (const part of reason.split(" · ")) {
    const estimate = /^веса ≈ (\d+) МиБ при бюджете (\d+) МиБ$/.exec(part);
    const over = /^Размер весов превышает бюджет (\d+) МиБ$/.exec(part);
    const full = /^Для полной загрузки нужно (\d+) МиБ, доступно (\d+) МиБ$/.exec(part);
    if (full) parts.push(uiText("Для полной загрузки нужно {0} МиБ, доступно {1} МиБ", full[1], full[2]));
    else if (estimate) parts.push(uiText`Веса ≈ ${estimate[1]} МиБ при бюджете ${estimate[2]} МиБ`);
    else if (over) parts.push(uiText`Размер весов превышает бюджет ${over[1]} МиБ`);
    else parts.push(uiText(part));
  }
  return parts.join(" · ");
}

/** Navigate to the existing installer so users can review its full package before downloading. */
function showInstaller(group) {
  const state = document.getElementById("model-install-" + group);
  if (!state) return;
  state.closest("details").open = true;
  const row = state.closest("li");
  row.scrollIntoView({block: "center"});
  row.querySelector("button").focus({preventScroll: true});
}

/**
 * Offer a trial of the current built-in model without changing the saved provider or variant.
 * @param item A catalog provider, not necessarily a speech engine.
 * @param language Active synthesis language, independent of the catalog's search filters.
 * @param variants The persistent variant selector for this provider.
 * @returns A comparison button or null if the model cannot be addressed independently.
 */
function trialButton(item, language, variants) {
  if (item.capability !== "synthesis.tts" || item.origin !== "builtin" || !item.id.startsWith("builtin.")) return null;
  // A present route is authoritative, even when its checkpoint is installed.
  if (item.synthesis && (item.synthesis.state !== "ready" || !item.synthesis.slots?.includes(item.id.slice(8)))) return null;
  if (!item.enabled || !item.installed || item.compatible === false || item.weightPlan?.mode === "blocked") return null;
  if (item.languages?.length && !item.languages.includes(language)) return null;
  const id = item.id.slice(8);
  const button = label("button", uiText("Добавить к сравнению"));
  button.type = "button";
  button.dataset.trialModel = id;
  button.setAttribute("aria-label", button.textContent + " · " + item.name);
  // A trial request carries the engine ID only. Never imply it uses an unsaved variant.
  variants.addEventListener("change", () => { button.disabled = variants.value !== item.modelId; });
  button.addEventListener("click", () => {
    window.dispatchEvent(new CustomEvent("ag-trial-model", {detail: {id}}));
  });
  return button;
}

/**
 * Keep the explicit persistent provider action separate from the optional comparison control.
 * @param item A single catalog entry with any selectable variants.
 * @param revision Revision of the displayed inventory for optimistic concurrency.
 * @param change Save an explicit provider or variant change.
 * @param reveal Open a disabled mod for review.
 * @param view Settings callbacks for testing an available provider.
 * @param trialLanguage Active language, or null while an override prevents local comparisons.
 * @returns A settings row with controls for the applicable actions.
 */
function providerRow(item, revision, change, reveal, view, trialLanguage = null) {
  const row = document.createElement("div");
  row.className = "catalog-row";
  row.dataset.agWidth = "fill";
  const detail = document.createElement("div");
  detail.dataset.agWidth = "content";
  detail.dataset.agWidthMinEm = "7";
  const title = item.capability === "vision.ocr-fallback" ? uiText("Резервный OCR") + " · " + item.name : item.name;
  detail.append(label("strong", title));
  if (item.recommended) detail.append(label("em", uiText("Рекомендуется")));
  if (item.selected) detail.append(label("em", uiText("Выбрана")));
  detail.append(label("small", item.id + " · " + item.capability), label("small", modelFacts(item)));
  if (item.reason) detail.append(label("small", modelReason(item.reason)));
  row.append(detail);
  const variants = document.createElement("select");
  if (item.choices?.length) {
    variants.setAttribute("aria-label", uiText`Вариант · ${item.name}`);
    for (const choice of item.choices) variants.add(new Option(choice.name, choice.id));
    variants.value = item.modelId;
    row.append(variants);
  }
  const slot = item.synthesis?.slots?.[0];
  if (item.synthesis?.state === "ready" && slot && view?.tryModel) {
    const trial = label("button", uiText("Попробовать"));
    trial.type = "button";
    trial.onclick = () => view.tryModel(item.id);
    if (item.choices?.length) {
      // An uncommitted variant cannot be selected silently by a one-shot trial.
      variants.onchange = () => { trial.disabled = variants.value !== item.modelId; };
    }
    row.append(trial);
  }
  const action = label("button", uiText(item.enabled ? "По умолчанию" : "Открыть мод"));
  action.type = "button";
  if (item.enabled && item.capability === "synthesis.tts") action.textContent = uiText("Для всех запусков");
  action.dataset.modsFocus = "catalog:" + item.capability + ":" + item.id;
  const install = item.enabled && item.installed === false && item.installGroup && item.compatible !== false;
  // Opening a disabled mod and inspecting its installer both remain safe when weights are missing.
  const unavailable = item.compatible === false || item.installed === false;
  action.disabled = !install && item.enabled && unavailable;
  if (install) action.textContent = uiText("К установке");
  action.setAttribute("aria-label", action.textContent + " · " + item.name + " · " + item.capability);
  action.addEventListener("click", () => {
    if (install) return showInstaller(item.installGroup);
    if (!item.enabled) return reveal(item.id);
    change("select", {capability: item.capability, id: item.id, modelId: variants.value || undefined, expectedRevision: revision});
  });
  if (trialLanguage) {
    const trial = trialButton(item, trialLanguage, variants);
    if (trial) row.append(trial);
  }
  row.append(action);
  return row;
}

/** Refresh recommendations independently of the mod list and ignore superseded reads. */
export function mountModelCatalog(find, request, change, reveal, view = {}) {
  const form = find("catalog-filters");
  const list = find("catalog-groups");
  const status = find("catalog-status");
  let pending = null;
  let revision = null;
  let criteria = null;
  for (const [id, title] of Object.entries(TASKS)) form.elements.task.add(new Option(uiText(title), id));
  const importer = find("catalog-import");
  mountImport(importer, change);
  if (importer.elements.repo) mountHubExamples(importer, find("hub-presets"));
  const trials = view.context && mountRecognizerTrials(find, request, view.context);

  /**
   * Preserve open tasks and offer local trials only when no global TTS override is active.
   * @param report The settings inventory and selections returned by the same revision.
   */
  function render(report) {
    const open = new Set();
    for (const node of list.querySelectorAll("details[open]")) open.add(node.dataset.group);
    const groups = taskGroups(report.providers, criteria.task);
    trials?.refresh(report.providers);
    list.replaceChildren();
    for (const [key, title] of Object.entries(TASKS)) {
      const items = groups.get(key) ?? [];
      if (!items.length) continue;
      const group = document.createElement("details");
      group.dataset.group = key;
      group.open = Boolean(criteria.task) || open.has(key);
      group.append(label("summary", uiText(title) + " · " + items.length));
      if (key === "tts") {
        const override = report.selections?.["synthesis.tts"] || items.some(item => item.capability === "synthesis.tts" && item.selected);
        const trialLanguage = override ? null : find("language").value || "ru";
        const families = [
          ["MLX Audio", items.filter(item => item.engineFamily === "mlx-audio")],
          [uiText("Другие провайдеры"), items.filter(item => item.engineFamily !== "mlx-audio" && item.capability === "synthesis.tts")],
          [uiText("Вспомогательные модели"), items.filter(item => item.capability !== "synthesis.tts")],
        ];
        for (const [family, members] of families) {
          if (!members.length) continue;
          group.append(label("h4", family));
          for (const item of members) group.append(providerRow(item, report.revision, change, reveal, view, trialLanguage));
        }
      } else {
        for (const item of items) group.append(providerRow(item, report.revision, change, reveal));
      }
      list.append(group);
    }
    status.textContent = list.childElementCount ? "" : uiText("Подходящих моделей нет.");
  }

  /** Preserve the last submitted filters across installations and changes of provider. */
  function refresh({force = false, revision: nextRevision = revision} = {}) {
    if (form.dataset?.fromSynthesis) {
      delete form.dataset.fromSynthesis;
      criteria = {...criteria, task: "tts", language: find("language").value || "ru"};
      form.elements.task.value = criteria.task;
      form.elements.language.value = criteria.language;
    } else if (!criteria) {
      criteria = {language: find("language").value || "ru"};
      form.elements.language.value = criteria.language;
    }
    revision = nextRevision;
    const key = JSON.stringify([revision, criteria.task, criteria.language, criteria.memoryMiB]);
    if (!force && pending?.key === key) return pending.promise;
    const current = {key};
    pending = current;
    current.promise = load(current);
    return current.promise;
  }

  /** A superseded response cannot overwrite a newer selection or clear its pending read. */
  async function load(current) {
    status.textContent = uiText("Загружаем список…");
    try {
      const report = await request("mods/models", criteria);
      if (pending === current) render(report);
    } catch (error) {
      if (pending !== current) return;
      list.replaceChildren();
      status.textContent = error.message;
    } finally {
      if (pending === current) pending = null;
    }
  }
  form.addEventListener("submit", event => {
    event.preventDefault();
    const {task, language, memoryMiB} = form.elements;
    criteria = {};
    if (task.value) criteria.task = task.value;
    if (language.value.trim()) criteria.language = language.value.trim().toLowerCase();
    if (memoryMiB.value) criteria.memoryMiB = memoryMiB.valueAsNumber;
    refresh();
  });
  /** An install can change readiness without changing the saved mod revision. */
  function invalidate() {
    pending = null;
    status.textContent = "";
    list.replaceChildren();
  }
  return {refresh, invalidate};
}
