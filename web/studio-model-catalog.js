import {uiLocale, uiText} from "./i18n.js";
import {engineHints} from "./external-tts.js";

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

/** Distinguish missing measurements from a negative compatibility or installation check. */
export function modelFacts(item) {
  const details = [];
  if (item.installed == null) details.push(uiText("Установка не проверена"));
  else details.push(uiText(item.installed ? "Установлена" : "Не установлена"));
  if (item.compatible == null) details.push(uiText("Совместимость не проверена"));
  else details.push(uiText(item.compatible ? "Совместима" : "Несовместима"));
  if (item.sizeBytes == null) details.push(uiText("Размер неизвестен"));
  else {
    const mib = (item.sizeBytes / 1048576).toLocaleString(uiLocale, {maximumFractionDigits: 2});
    details.push(item.sizeBytes < 10486 ? uiText`${item.sizeBytes} Б` : uiText`${mib} МиБ`);
  }
  if (item.memoryMiB != null && item.sizeBytes == null) details.push(uiText`Веса ≈ ${item.memoryMiB} МиБ`);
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

/** Query the configured external service only after an explicit click. Keep synthesis opt-in. */
function externalEngines(find, request) {
  const panel = document.createElement("div");
  panel.className = "catalog-engines";
  const probe = label("button", uiText("Запросить движки VoiceStudio"));
  probe.type = "button";
  const status = document.createElement("p");
  status.setAttribute("role", "status");
  const list = document.createElement("div");
  panel.append(probe, status, list);
  probe.addEventListener("click", async () => {
    probe.disabled = true;
    list.replaceChildren();
    status.textContent = uiText("Загружаем список…");
    try {
      const {models} = await request("external-tts-catalog", {});
      status.textContent = models.length ? uiText("Выбор заполнит ID модели в синтезе. Внешний режим включается отдельно.") : uiText("Список пуст.");
      for (const engine of models) {
        const row = document.createElement("div");
        row.className = "catalog-row";
        const detail = document.createElement("div");
        detail.append(label("strong", engine.id), label("small", engineHints({...engine, curated_models: []}).model));
        if (engine.curated_models?.length) {
          const variants = document.createElement("details");
          variants.append(label("summary", uiText("Варианты в VoiceStudio") + " · " + engine.curated_models.length));
          for (const variant of engine.curated_models) {
            const active = engine.active_model_id && [variant.key, variant.repo_id].includes(engine.active_model_id);
            const suffix = active ? " · " + uiText("Активная подмодель") : "";
            variants.append(label("small", variant.label + " · " + (variant.repo_id || variant.key) + suffix));
          }
          detail.append(variants);
        }
        const choose = label("button", uiText("Подставить ID"));
        choose.type = "button";
        choose.setAttribute("aria-label", choose.textContent + " · " + engine.id);
        choose.addEventListener("click", () => {
          const field = find("external-tts-model");
          field.value = engine.id;
          field.dispatchEvent(new Event("input", {bubbles: true}));
          status.textContent = uiText`ID модели для синтеза · ${engine.id}`;
        });
        row.append(detail, choose);
        list.append(row);
      }
    } catch (error) {
      status.textContent = error.message;
    } finally {
      probe.disabled = false;
    }
  });
  return panel;
}

/** Localize budget explanations while preserving the original language codes and numeric estimates. */
function modelReason(reason) {
  if (uiLocale === "ru") return reason;
  const parts = [];
  for (const part of reason.split(" · ")) {
    const estimate = /^веса ≈ (\d+) МиБ при бюджете (\d+) МиБ$/.exec(part);
    const over = /^Размер весов превышает бюджет (\d+) МиБ$/.exec(part);
    if (estimate) parts.push(uiText`Веса ≈ ${estimate[1]} МиБ при бюджете ${estimate[2]} МиБ`);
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

/** Apply a specific variant with the revision from the same model report. */
function providerRow(item, revision, change, reveal) {
  const row = document.createElement("div");
  row.className = "catalog-row";
  const detail = document.createElement("div");
  detail.append(label("strong", item.name));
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
  const action = label("button", uiText(item.enabled ? "Выбрать" : "Открыть мод"));
  action.type = "button";
  action.dataset.modsFocus = "catalog:" + item.capability + ":" + item.id;
  const install = item.enabled && item.installed === false && item.installGroup && item.compatible !== false;
  action.disabled = !install && item.enabled && (item.compatible === false || item.installed === false);
  if (install) action.textContent = uiText("К установке");
  action.setAttribute("aria-label", action.textContent + " · " + item.name + " · " + item.capability);
  action.addEventListener("click", () => {
    if (install) return showInstaller(item.installGroup);
    if (!item.enabled) return reveal(item.id);
    change("select", {capability: item.capability, id: item.id, modelId: variants.value || undefined, expectedRevision: revision});
  });
  row.append(action);
  return row;
}

/** Refresh recommendations independently of the mod list and ignore superseded reads. */
export function mountModelCatalog(find, request, change, reveal) {
  const form = find("catalog-filters");
  const list = find("catalog-groups");
  const status = find("catalog-status");
  const engines = externalEngines(find, request);
  let pending = null;
  let revision = null;
  let criteria = null;
  for (const [id, title] of Object.entries(TASKS)) form.elements.task.add(new Option(uiText(title), id));
  mountImport(find("catalog-import"), change);

  /** Keep opened tasks when the selection changes. External engines remain discoverable without a local TTS mod. */
  function render(report) {
    const open = new Set();
    for (const node of list.querySelectorAll("details[open]")) open.add(node.dataset.group);
    const groups = taskGroups(report.providers, criteria.task);
    list.replaceChildren();
    for (const [key, title] of Object.entries(TASKS)) {
      const items = groups.get(key) ?? [];
      if (!items.length && (key !== "tts" || (criteria.task && criteria.task !== "tts"))) continue;
      const group = document.createElement("details");
      group.dataset.group = key;
      group.open = Boolean(criteria.task) || open.has(key);
      group.append(label("summary", uiText(title) + " · " + items.length));
      if (key === "tts") {
        const families = [
          ["MLX Audio", items.filter(item => item.engineFamily === "mlx-audio")],
          [uiText("Другие провайдеры"), items.filter(item => item.engineFamily !== "mlx-audio" && item.capability === "synthesis.tts")],
          [uiText("Вспомогательные модели"), items.filter(item => item.capability !== "synthesis.tts")],
        ];
        group.append(label("h4", "VoiceStudio"), engines);
        for (const [family, members] of families) {
          if (!members.length) continue;
          group.append(label("h4", family));
          for (const item of members) group.append(providerRow(item, report.revision, change, reveal));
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
