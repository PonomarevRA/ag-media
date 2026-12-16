/** Paired transcript and dub messages share one timeline and one active audio source. */
import {uiText} from "./i18n.js";

const CACHE_LIMIT = 32 * 1024 * 1024;

/** Keep long interviews on a continuous clock rather than wrapping each hour. */
function timestamp(ms) {
  const seconds = Math.floor(ms / 1000);
  return [Math.floor(seconds / 60), seconds % 60].map(n => String(n).padStart(2, "0")).join(":");
}

/** Insert literal text only, including speaker aliases and ASR output. */
function part(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/** Use a text action with a CSS playback indicator so labels remain visible at large text sizes. */
function action(text, accessible, click) {
  const button = part("button", "dub-action", text);
  button.type = "button";
  button.setAttribute("aria-label", accessible);
  button.addEventListener("click", click);
  return button;
}

/** Build one aligned pair. A narrow container places the edit immediately below its source. */
export function pairMessages(row, name, number, player, generate) {
  const {cue, item, input, label, speaking, paceLabel} = row;
  const stamp = timestamp(cue.startMs);
  const source = part("div", "dub-source");
  source.dataset.agWidth = "content";
  source.dataset.agWidthMinEm = "16";
  const meta = part("div", "dub-meta");
  meta.dataset.agWidth = "fill";
  const badge = part("span", "dub-avatar", cue.speaker || "–");
  badge.setAttribute("aria-hidden", "true");
  const original = action(stamp, uiText`Слушать оригинал · ${stamp} · ${name}`, () => player.toggle(row, original));
  original.classList.add("dub-play");
  original.setAttribute("aria-pressed", "false");
  meta.append(badge, part("strong", "dub-name", name), original);
  const text = part("p", "dub-text", cue.sourceText);
  text.dir = "auto";
  source.append(meta, text);
  const right = part("div", "dub-target");
  right.dataset.agWidth = "content";
  right.dataset.agWidthMinEm = "16";
  const tools = part("div", "dub-line-actions");
  tools.dataset.agWidth = "fill";
  const create = action(uiText("Создать дубль"), uiText`Создать дубль реплики ${number}`, () => generate(row));
  const listen = action(uiText("Слушать"), uiText`Слушать дубль реплики ${number}`, () => player.toggle(row, listen, true));
  listen.classList.add("dub-play");
  listen.setAttribute("aria-pressed", "false");
  listen.hidden = true;
  const feedback = part("span", "dub-feedback");
  feedback.setAttribute("role", "status");
  label.dataset.agWidth = "fill";
  input.dir = "auto";
  input.placeholder = uiText("Введите перевод или текст переозвучки");
  speaking.details.append(paceLabel);
  tools.append(create, listen, speaking.details);
  right.append(label, tools, feedback);
  item.append(source, right);
  Object.assign(row, {create, listen, feedback});
}

/** Retain recent WAVs in memory only. Object URLs live just for the active playback. */
export function dubPlayer(monitor) {
  const takes = new Map();
  let bytes = 0;
  let current;
  let source;

  /** Release all callbacks before a late play promise or a pause event can reach another row. */
  function stop() {
    if (!current) return;
    const {audio, row, button, url, controller, timer} = current;
    current = null;
    controller.abort();
    clearInterval(timer);
    audio.pause();
    if (url) URL.revokeObjectURL(url);
    row.item.removeAttribute("aria-current");
    button.setAttribute("aria-pressed", "false");
  }

  /** Invalidate only the affected dub and keep an original recording audible while editing. */
  function discard(row) {
    if (current?.row === row && current.dub) stop();
    if (takes.has(row)) bytes -= takes.get(row).size;
    takes.delete(row);
    row.listen.hidden = true;
    row.create.textContent = uiText("Создать дубль");
    row.feedback.textContent = "";
  }

  /** Cap retained audio independently of the number or duration of source utterances. */
  function store(row, blob) {
    discard(row);
    while (takes.size && bytes + blob.size > CACHE_LIMIT) discard(takes.keys().next().value);
    takes.set(row, blob);
    bytes += blob.size;
    row.listen.hidden = false;
    row.create.textContent = uiText("Пересоздать");
    row.feedback.textContent = uiText("Дубль готов");
  }

  /** Clip only the original. The rendered take has its own fitted duration. */
  async function toggle(row, button, dub = false) {
    const repeat = current?.button === button;
    stop();
    if (repeat || !source || (dub && !takes.has(row))) return;
    monitor?.pause();
    const useMonitor = !dub && monitor?.getAttribute("src") && !monitor.error;
    const url = useMonitor ? null : URL.createObjectURL(dub ? takes.get(row) : source);
    const audio = useMonitor ? monitor : new Audio(url);
    const controller = new AbortController();
    const options = {signal: controller.signal};
    const session = {audio, button, row, url, controller, dub};
    current = session;
    const failed = () => {
      if (current !== session) return;
      stop();
      row.feedback.textContent = uiText("Не удалось воспроизвести звук.");
    };
    row.item.setAttribute("aria-current", "true");
    button.setAttribute("aria-pressed", "true");
    audio.addEventListener("ended", stop, options);
    audio.addEventListener("pause", () => { if (audio.paused) stop(); }, options);
    audio.addEventListener("error", failed, options);
    if (!useMonitor) monitor?.addEventListener("play", stop, options);
    try {
      if (!dub) {
        audio.currentTime = row.cue.startMs / 1000;
        session.timer = setInterval(() => {
          if (audio.currentTime * 1000 >= row.cue.endMs) stop();
        }, 30);
      }
      await audio.play();
    } catch {
      failed();
    }
  }

  /** Source changes also fence callbacks from detached controls. */
  function reset(file) {
    stop();
    takes.clear();
    bytes = 0;
    source = file;
  }
  return {toggle, reset, stop, discard, store};
}
