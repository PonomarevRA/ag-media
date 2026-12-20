import {apiText, builtInLocale, uiText} from "./i18n.js";
import {imageFileError, imageItems} from "./image-analysis-model.js";

const SVG = "http://www.w3.org/2000/svg";
const ROLES = {button_candidate: "Кнопка · кандидат", field_candidate: "Поле · кандидат",
  block_candidate: "Блок · кандидат", repeated_tile: "Элемент ряда"};

/** Draw a normalized evidence box in the image overlay. */
function imageRect(box, className) {
  const [x, y, width, height] = box;
  const rect = document.createElementNS(SVG, "rect");
  for (const [key, value] of Object.entries({x, y, width, height}))
    rect.setAttribute(key, value * 1000);
  rect.setAttribute("class", className);
  rect.setAttribute("vector-effect", "non-scaling-stroke");
  return rect;
}

/** Own one browser-selected image, its local analysis and object URLs independently of speech results. */
export function mountImageAnalysis(find, request, {onOpen, setBusy, workbench}) {
  const panel = find("image-analysis"), image = find("image-preview"), overlay = find("image-overlay");
  const status = find("image-status"), list = find("image-detections"), summary = find("image-summary");
  const run = find("image-run"), cancel = find("image-cancel"), download = find("image-json");
  const markdown = find("image-markdown");
  const objects = find("image-objects"), ui = find("image-ui"), mode = find("image-detail");
  const qrLayer = find("image-qr-layer");
  const layers = {objects: find("image-layer-objects"), ui: find("image-layer-ui"), text: find("image-layer-text"),
    qr: find("image-layer-qr")};
  const tabs = find("image-tabs"), tabPanel = find("image-tabpanel");
  const entries = [];
  let active = null, operation = null, nextTab = 0;

  /** Release previews and fence off completions when switching away from image analysis. */
  function clear() {
    const previous = operation;
    operation = null;
    previous?.abort.abort();
    for (const entry of entries) if (entry.url) URL.revokeObjectURL(entry.url);
    entries.length = 0;
    active = null;
    image.removeAttribute("src");
    overlay.replaceChildren();
    list.replaceChildren();
    tabs.replaceChildren();
    tabs.hidden = qrLayer.hidden = true;
    panel.hidden = true;
    workbench.hidden = false;
    if (previous) setBusy(false);
  }

  /** Build stable tabs for the opened files. Their reports live independently of the shared view. */
  function renderTabs() {
    tabs.hidden = entries.length < 2;
    tabs.replaceChildren();
    for (const entry of entries) {
      const button = document.createElement("button");
      button.type = "button";
      button.id = entry.id;
      button.textContent = entry.source.name;
      button.title = entry.source.name;
      button.setAttribute("role", "tab");
      button.setAttribute("aria-controls", "image-tabpanel");
      button.onclick = () => select(entry);
      entry.tab = button;
      tabs.append(button);
    }
  }

  /** Reflect the selected file and restore its own analysis settings and display layers. */
  function select(entry) {
    active = entry;
    if (!entry.url) entry.url = URL.createObjectURL(entry.source);
    image.src = entry.url;
    objects.checked = entry.options.objects;
    ui.checked = entry.options.ui;
    mode.value = entry.options.mode;
    for (const [layer, control] of Object.entries(layers)) control.checked = entry.layers[layer];
    for (const item of entries) {
      item.tab.setAttribute("aria-selected", String(item === entry));
      item.tab.tabIndex = item === entry ? 0 : -1;
    }
    tabPanel.setAttribute("role", tabs.hidden ? "group" : "tabpanel");
    tabPanel.setAttribute("aria-labelledby", tabs.hidden ? "image-title" : entry.id);
    updateActive();
    render();
  }

  /** Render status and available actions without disturbing focus or the detection list. */
  function updateActive() {
    if (!active) return;
    const processing = operation?.entry === active;
    const pending = active.queued || (processing && !operation.cancelled);
    run.disabled = objects.disabled = ui.disabled = mode.disabled = active.queued || processing;
    cancel.hidden = !pending;
    panel.setAttribute("aria-busy", String(pending));
    status.textContent = active.status;
    download.disabled = !active.report;
    markdown.disabled = !active.report?.markdown;
    const dimensions = active.report?.imageSize?.join(" × ");
    find("image-source").textContent = dimensions ? `${active.source.name} · ${dimensions}` : active.source.name;
    const count = layer => active.items.filter(item => item.layer === layer).length;
    summary.textContent = active.report
      ? uiText`Предметы: ${count("objects")} · UI: ${count("ui")} · текст: ${count("text")}` : "";
    const qrCount = count("qr");
    qrLayer.hidden = qrCount === 0;
    if (qrCount) summary.textContent += ` · QR: ${qrCount}`;
  }

  tabs.onkeydown = event => {
    const index = entries.findIndex(entry => entry.tab === event.target);
    if (index < 0) return;
    const target = {ArrowLeft: (index + entries.length - 1) % entries.length,
      ArrowRight: (index + 1) % entries.length, Home: 0, End: entries.length - 1}[event.key];
    if (target === undefined) return;
    event.preventDefault();
    select(entries[target]);
    entries[target].tab.focus();
  };

  /** Highlight the isolated marks only for the selected repeated element. */
  function renderMarks(group, item) {
    group.replaceChildren();
    for (const box of item?.marks || []) {
      const mark = imageRect(box, "image-box image-box-ui selected");
      mark.setAttribute("stroke-dasharray", "3 2");
      group.append(mark);
    }
  }

  /** Render a bounded text-only list and matching outline layer; selection never trusts model text as HTML. */
  function render() {
    overlay.replaceChildren();
    list.replaceChildren();
    if (!active) return;
    const selectedMarks = document.createElementNS(SVG, "g");
    for (const item of active.items) {
      if (!layers[item.layer].checked) continue;
      const rect = imageRect(item.box, `image-box image-box-${item.layer}${active.selected === item.id ? " selected" : ""}`);
      overlay.append(rect);
      const button = document.createElement("button");
      button.type = "button";
      button.className = "image-detection";
      button.dataset.layer = item.layer;
      button.setAttribute("aria-pressed", String(active.selected === item.id));
      const label = document.createElement("span");
      if (item.layer === "qr") {
        label.dir = "auto";
        label.textContent = item.label || uiText("Код не прочитан");
      } else {
        const role = ROLES[item.role];
        label.textContent = role && item.label ? `${uiText(role)}: ${item.label}` : (role ? uiText(role) : item.label);
      }
      button.append(label);
      const detail = document.createElement("small");
      if (item.layer === "qr") {
        detail.textContent = "QR";
      } else {
        detail.textContent = item.score === null ? uiText("Кандидат") : `${Math.round(item.score * 1000) / 10}%`;
        detail.title = uiText("Уверенность модели");
      }
      button.append(detail);
      button.onclick = () => {
        active.selected = item.id;
        // Keep keyboard focus and scroll position instead of rebuilding the list on each selection.
        for (const row of list.children) row.setAttribute("aria-pressed", String(row === button));
        for (const box of overlay.children) box.classList.toggle("selected", box === rect);
        renderMarks(selectedMarks, item);
      };
      list.append(button);
    }
    overlay.append(selectedMarks);
    renderMarks(selectedMarks, active.items.find(item => item.id === active.selected && layers[item.layer].checked));
    find("image-empty").hidden = list.children.length > 0 || !active.report;
  }

  /** Start one queued file at a time while keeping other tabs available for inspection. */
  function startNext() {
    if (operation) return;
    const entry = active?.queued ? active : entries.find(item => item.queued);
    if (!entry) return;
    const current = {entry, abort: new AbortController(), cancelled: false};
    operation = current;
    entry.queued = false;
    setBusy(true);
    analyze(current);
  }

  /** Bind a streaming request to its image even if the user switches or closes its tab. */
  async function analyze(current) {
    const {entry, abort} = current;
    const timeout = setTimeout(() => abort.abort(), 130000);
    const isCurrent = () => operation === current && entries.includes(entry) && !current.cancelled;
    const progress = content => {
      entry.status = uiText(content);
      if (entry === active) updateActive();
    };
    progress("Анализируем картинку локально…");
    try {
      const {mode, ui, objects} = entry.options;
      const data = await request("analyze-image", entry.source, {mode, ui: ui ? "1" : "0", markdown: builtInLocale,
        objects: objects ? "1" : "0", signal: abort.signal, onProgress(event) {
          if (!isCurrent()) return;
          if (event.stage === "image_validate") progress("Проверяем изображение…");
          if (event.stage === "image_vision") progress("Ищем предметы, текст и интерфейс…");
        }});
      if (!isCurrent() || abort.signal.aborted) return;
      entry.report = {...data, source: {...data.source, name: entry.source.name}};
      entry.items = imageItems(entry.report);
      entry.selected = null;
      entry.status = resultStatus(data);
      if (entry === active) render();
    } catch (error) {
      if (isCurrent()) entry.status = abort.signal.aborted
        ? uiText("Истёк лимит анализа картинки. Попробуй быстрый режим.") : apiText(error.message);
    } finally {
      clearTimeout(timeout);
      if (operation === current) {
        operation = null;
        startNext();
        if (!operation) setBusy(false);
        updateActive();
      }
    }
  }

  /** Start a new comparison or append valid still images to the current one. */
  function openFiles(files) {
    if (!files.length) return false;
    for (const file of files) {
      const error = imageFileError(file);
      if (error) { find("media-status").textContent = uiText(error); return false; }
    }
    if (!entries.length) onOpen();
    find("media-status").textContent = "";
    const settings = readOptions();
    if (!settings.objects && !settings.ui) settings.ui = true;
    const added = files.map(source => ({
      id: `image-file-tab-${++nextTab}`, source, url: null, report: null, items: [], selected: null,
      options: {...settings},
      layers: Object.fromEntries(Object.keys(layers).map(layer => [layer, true])),
      queued: true, status: uiText("Ожидает анализа…"),
    }));
    entries.push(...added);
    panel.hidden = false;
    workbench.hidden = true;
    renderTabs();
    select(added[0]);
    startNext();
    return true;
  }

  /** Capture the controls for the active file without changing another tab. */
  function readOptions() {
    return {mode: mode.value, objects: objects.checked, ui: ui.checked};
  }

  run.onclick = () => {
    if (!active || active.queued || operation?.entry === active) return;
    if (!objects.checked && !ui.checked) {
      active.status = uiText("Выбери предметы или распознавание интерфейса.");
      updateActive();
      return;
    }
    active.options = readOptions();
    active.queued = true;
    active.status = uiText("Ожидает анализа…");
    startNext();
    updateActive();
  };
  for (const control of [mode, objects, ui]) control.onchange = () => {
    if (active) active.options = readOptions();
  };
  cancel.onclick = () => {
    if (!active) return;
    active.queued = false;
    if (operation?.entry === active) {
      operation.cancelled = true;
      // The worker may still be releasing its slot after a disconnected client.
      if (entries.length === 1) operation.abort.abort();
    }
    active.status = uiText("Запрос отменён. Картинку можно проанализировать снова.");
    updateActive();
  };
  find("image-close").onclick = () => {
    if (entries.length === 1) return clear();
    if (!active) return;
    if (active.url) URL.revokeObjectURL(active.url);
    const index = entries.indexOf(active);
    entries.splice(index, 1);
    renderTabs();
    select(entries[Math.min(index, entries.length - 1)]);
  };
  for (const [layer, control] of Object.entries(layers)) control.onchange = () => {
    if (!active) return;
    active.layers[layer] = control.checked;
    render();
  };
  download.onclick = () => {
    if (!active?.report) return;
    const {markdown: _document, ...measurements} = active.report;
    saveImageReport(JSON.stringify(measurements, null, 2), "application/json", "image-analysis.json");
  };
  markdown.onclick = () => {
    if (active?.report?.markdown) saveImageReport(active.report.markdown, "text/markdown;charset=utf-8", "image-analysis.md");
  };
  return {openFiles, open: file => openFiles([file]), clear, snapshot: () => active?.report ?? null};

}

/** Summarize partial analyses without hiding the available layers. */
function resultStatus(data) {
  const warnings = [];
  if (["unavailable", "failed"].includes(data.objectStatus)) warnings.push(uiText("Модель предметов недоступна."));
  if (data.uiStatus === "unavailable") warnings.push(uiText("OCR недоступен; текст не проверен."));
  if (data.uiStatus === "partial") warnings.push(uiText("OCR завершён частично. Проверь текст или повтори анализ."));
  if (data.qrStatus === "failed") warnings.push(uiText("Не удалось проверить изображение на QR-коды."));
  const seconds = ((data.requestElapsedMs ?? data.elapsedMs ?? 0) / 1000).toFixed(1);
  return warnings.length ? warnings.join(" ") : uiText`Готово · ${seconds} с`;
}

/** Save the requested representation of an already completed image analysis. */
function saveImageReport(content, type, filename) {
  const href = URL.createObjectURL(new Blob([content], {type}));
  const link = document.createElement("a");
  link.href = href;
  link.download = filename;
  try { link.click(); } finally { setTimeout(() => URL.revokeObjectURL(href), 30000); }
}
