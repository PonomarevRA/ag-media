import {apiText, uiText} from "./i18n.js";

const MODELS = {
  transcription: ["Транскрипция", "Whisper Base · субтитры. На поддерживаемом Mac также устанавливается HDemucs для дубляжа."],
  gigaam: ["Распознавание русского (GigaAM-v4)", "Локальная модель · 254 МБ весов. После установки выбирается для русского языка."],
  speakers: ["Разделение говорящих", "Sherpa · определение голосов и границ реплик"],
  sounds: ["Музыка и фоновые звуки", "Zipformer Small INT8 · разметка музыки и шумов"],
  vision: ["Лица, предметы и выражения", "YuNet, SFace, NanoDet и OpenCV"],
  "depth-anything": ["Глубина кадра (Depth Anything V2 Small)", "Локальная модель · 19,1 МБ весов. Уточняет порядок перекрытий и выбор текстуры фона."],
  mediapipe: ["Взгляд и маски одежды", "MediaPipe · взгляд, поворот головы, цвет волос и маски одежды"],
  "light-asd": ["Говорящий в кадре", "Light-ASD · определение того, чьё лицо говорит"],
  "dub-background": ["Фон для дубляжа (HDemucs)", "HDemucs · сохраняет музыку и фон исходной записи в дубляже"],
  qwen: ["Синтез Qwen3-TTS", "MLX · синтез речи по образцу голоса"],
  omnivoice: ["Синтез OmniVoice BF16", "MLX · 2,04 ГБ · клонирование по записи с расшифровкой"],
  chatterbox: ["Синтез Chatterbox", "MLX · многоязычный синтез по образцу голоса"],
};

/** Build stable controls so progress updates preserve focus and reading order. */
export function mountModelInstall(find, request, onComplete) {
  const list = find("model-install-list");
  const notice = find("model-install-status");
  const rows = new Map();
  const preview = find("synthesis-downloads");
  let previewId;
  let pending = false;
  let active = null;
  let timer;
  let sequence = 0;

  for (const [id, [title, description]] of Object.entries(MODELS)) {
    const row = document.createElement("li");
    row.className = "studio-model-install-row";
    row.dataset.agWidth = "fill";
    const detail = document.createElement("div");
    const name = document.createElement("strong");
    name.textContent = uiText(title);
    const summary = document.createElement("p");
    summary.className = "muted";
    summary.textContent = uiText(description);
    const state = document.createElement("p");
    state.id = `model-install-${id}`;
    const progress = document.createElement("progress");
    progress.hidden = true;
    progress.setAttribute("aria-label", uiText(title));
    const button = document.createElement("button");
    button.type = "button";
    button.disabled = true;
    button.setAttribute("aria-describedby", state.id);
    button.textContent = uiText("Установить");
    button.addEventListener("click", () => start(id));
    detail.append(name, summary, state, progress);
    row.append(detail, button);
    list.append(row);
    rows.set(id, {button, name, progress, state});
  }

  /** Show package contents on the synthesis page and wait for a separate confirmation. */
  function inspect(id) {
    const source = rows.get(id);
    if (!source) return;
    previewId = id;
    preview.hidden = false;
    preview.replaceChildren();
    const description = document.createElement("strong");
    description.textContent = source.name.textContent;
    const notes = document.createElement("small");
    notes.textContent = uiText(MODELS[id][1]);
    const progress = document.createElement("progress");
    progress.setAttribute("aria-label", description.textContent);
    progress.hidden = true;
    const status = document.createElement("span");
    status.setAttribute("role", "status");
    status.textContent = uiText("Проверяем доступность…");
    const button = document.createElement("button");
    button.type = "button";
    button.disabled = true;
    button.textContent = uiText("Установить");
    button.onclick = () => start(id);
    preview.append(description, notes, status, progress, button);
    source.preview = {button, status, progress};
    preview.tabIndex = -1;
    preview.focus();
    refresh();
  }

  /** Surface the same progress in both views without moving controls between pages. */
  function mirror(row) {
    const copy = row.preview;
    if (!copy) return;
    copy.status.textContent = row.state.textContent;
    copy.button.disabled = row.button.disabled;
    copy.button.textContent = row.button.textContent;
    copy.progress.hidden = row.progress.hidden;
    if (row.progress.hasAttribute("value")) {
      copy.progress.max = row.progress.max;
      copy.progress.value = row.progress.value;
    } else copy.progress.removeAttribute("value");
  }

  /** Explain dependencies, current file and measured download progress. */
  function describe(item, busy) {
    if (item.ready) return uiText("Готово к работе");
    if (item.error) return apiText(item.error);
    if (!item.supported) {
      if (item.id === "mediapipe") return uiText("Нужен Mac с Apple Silicon либо Windows или Linux x64");
      if (["light-asd", "gigaam", "depth-anything"].includes(item.id)) {
        return uiText("Нужны Python 3.12–3.13 и Windows или Linux x64 либо Mac с Apple Silicon и macOS 14+");
      }
      return uiText("Нужен Mac с Apple Silicon и macOS 26+");
    }
    if (!busy) return uiText("Можно установить");
    if (item.stage !== "weights") return uiText("Установка зависимостей");
    const status = uiText("Загрузка и проверка весов");
    const parts = [status];
    if (item.artifact) parts.push(item.artifact.split("/").at(-1));
    if (Number.isFinite(item.received)) {
      const count = (item.received / 1048576).toFixed(1);
      const total = item.total > 0 ? " / " + (item.total / 1048576).toFixed(1) : "";
      parts.push(count + total + " " + uiText("МиБ"));
    }
    return parts.join(" · ");
  }

  /** Render exact byte progress when available and indeterminate runtime installation. */
  function render(report, previous = active) {
    const completed = report.active ? null : previous;
    active = report.active;
    for (const item of report.items) {
      const row = rows.get(item.id);
      if (!row) continue;
      const busy = active === item.id;
      row.button.disabled = pending || Boolean(active) || item.ready || !item.supported;
      row.button.textContent = uiText(item.ready ? "Установлено" : item.error ? "Повторить установку" : "Установить");
      row.button.setAttribute("aria-label", `${row.button.textContent} · ${row.name.textContent}`);
      row.state.textContent = describe(item, busy);
      row.progress.hidden = !busy;
      if (busy && item.total > 0 && item.received >= 0) {
        row.progress.max = item.total;
        row.progress.value = item.received;
      } else row.progress.removeAttribute("value");
      if (item.id === previewId) mirror(row);
    }
    const result = completed && report.items.find(item => item.id === completed);
    if (result && !result.error && result.ready) onComplete(result.id);
    notice.textContent = result ? apiText(result.error || "Установка завершена.") : "";
    clearTimeout(timer);
    if (active) timer = setTimeout(refresh, 1200);
  }

  /** Recover an active installation when the settings route is reopened. */
  async function refresh() {
    clearTimeout(timer);
    if (pending) return;
    const version = ++sequence;
    try {
      const report = await request("model-install");
      if (version === sequence) render(report);
    } catch (error) {
      if (version !== sequence) return;
      notice.textContent = error.message;
      if (previewId) rows.get(previewId).preview.status.textContent = error.message;
      if (active) timer = setTimeout(refresh, 2500);
    }
  }

  /** A fast install may already be complete before the first status response. */
  async function start(id) {
    if (active || pending) return;
    pending = true;
    sequence++;
    for (const row of rows.values()) row.button.disabled = true;
    if (previewId) rows.get(previewId).preview.button.disabled = true;
    notice.textContent = uiText("Начинаем установку…");
    try {
      const report = await request("model-install", {id});
      pending = false;
      render(report, id);
    } catch (error) {
      pending = false;
      await refresh();
      notice.textContent = error.message;
      if (id === previewId) rows.get(id).preview.status.textContent = error.message;
    }
  }

  return {open: refresh, inspect, has: id => rows.has(id)};
}
