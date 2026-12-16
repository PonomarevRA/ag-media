import {uiText} from "./i18n.js";
import {mountPlayer} from "./player.js";

const tracks = [["original", "Оригинал · речь"], ["a", "A"], ["b", "B"], ["c", "C"]];
const versionNames = {
  qwen17: "Qwen3-TTS 1.7B",
  omnivoice16: "OmniVoice · 16 шагов",
  "omnivoice16-natural": "OmniVoice · 16 шагов · больше времени на произношение",
  "omnivoice16-localized": "OmniVoice · 16 шагов · русская опора для коротких фраз",
  "omnivoice16-stress": "OmniVoice · 16 шагов · ударения и паузы",
  baseline: "Текущий синтез",
  timing: "Выравнивание пауз и темпа",
  grain: "Локальная коррекция хрипоты",
  level: "Динамика громкости",
  expression: "Интонация и громкость",
  "static-eq": "Мягкий эквалайзер",
  "dynamic-eq": "Динамическое подавление гулкости",
  "spectral-balance": "Баланс тембра",
  "adaptive-resonance": "Адаптивное подавление резонанса",
  "fixed-voices": "Закреплённые голоса персонажей",
  "fixed-voices-pitch": "Закреплённые голоса и коррекция высоты",
  "continuous-bed": "Выделенный фон на всём фрагменте",
  "cue-windows": "Исходный фон между репликами",
  "speech-windows": "Исходный фон с более короткими окнами замены",
  "stereo-residual": "Локальное усиление стереофона",
};

/** Display a source marker to the nearest tenth of a second. */
function timeLabel(ms) {
  const tenths = Math.round(ms / 100);
  const seconds = Math.floor(tenths / 10);
  return `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}.${tenths % 10}`;
}

/** Mount the current local experiment with one transport and an explicit reveal. */
export function mountDubComparison(find, request, otherAudio) {
  const panel = find("dub-comparison");
  const audio = find("dub-comparison-audio");
  const player = mountPlayer(audio, uiText("Плеер сравнения дубляжа"));
  const selector = find("dub-comparison-experiment");
  const picker = find("dub-comparison-tracks");
  const markers = find("dub-comparison-markers");
  const reveal = find("dub-comparison-reveal");
  const labels = find("dub-comparison-labels");
  const status = find("dub-comparison-status");
  const buttons = new Map();
  let comparison;
  let selected;

  /** Keep a shared playhead when switching between complete, time-aligned WAVs. */
  function selectTrack(track) {
    if (selected === track) return;
    const experiment = comparison;
    const wasPlaying = !audio.paused && !audio.ended;
    const position = audio.currentTime;
    selected = track;
    status.textContent = "";
    for (const [key, button] of buttons) button.setAttribute("aria-pressed", String(key === selected));
    player.setSource(`/dub-comparison/${comparison.id}/${track}.wav`, comparison.durationMs / 1000, position);
    if (wasPlaying) {
      audio.play().catch(error => {
        if (error.name !== "AbortError" && comparison === experiment && selected === track) {
          status.textContent = uiText("Не удалось начать воспроизведение.");
        }
      });
    }
  }

  /** Keep the key out of the initial payload and reveal it only on request. */
  async function revealVersions() {
    const experiment = comparison;
    reveal.disabled = true;
    status.textContent = "";
    try {
      const result = await request("dub-comparison/reveal", undefined, {id: experiment.id});
      if (comparison !== experiment) return;
      for (const [key, letter] of tracks.slice(1)) {
        const label = document.createElement("li");
        label.textContent = `${letter} · ${uiText(versionNames[result.labels[key]])}`;
        labels.append(label);
      }
      labels.hidden = false;
      labels.tabIndex = -1;
      labels.focus({preventScroll: true});
    } catch (error) {
      if (comparison !== experiment) return;
      status.textContent = error.message;
      reveal.disabled = false;
      if (document.activeElement === document.body) reveal.focus();
    }
  }
  reveal.onclick = revealVersions;

  panel.addEventListener("toggle", () => {
    if (!panel.open) audio.pause();
  });
  for (const other of otherAudio) {
    audio.addEventListener("play", () => other.pause());
    other.addEventListener("play", () => audio.pause());
  }

  /** Reset all playback and reveal state when changing experiments. */
  function selectExperiment(experiment) {
    const switching = Boolean(comparison);
    // A fresh selection invalidates a pending reveal even after switching back.
    comparison = {...experiment};
    audio.pause();
    if (switching) audio.currentTime = 0;
    selected = null;
    labels.replaceChildren();
    labels.hidden = true;
    reveal.disabled = false;
    status.textContent = "";
    markers.replaceChildren();
    for (const stamp of comparison.markers) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = timeLabel(stamp);
      button.setAttribute("aria-label", uiText`Перейти к ${timeLabel(stamp)}`);
      button.onclick = () => { audio.currentTime = stamp / 1000; };
      markers.append(button);
    }
    markers.hidden = !comparison.markers.length;
    if (panel.open) selectTrack("original");
  }

  /** Load only metadata at startup. Audio is fetched after opening the experiment. */
  async function load() {
    const result = await request("dub-comparison");
    if (!result.comparison) return;
    const experiments = result.comparisons || [result.comparison];
    const source = find("dub-comparison-source");
    source.textContent = result.comparison.title;
    if (experiments.length > 1) {
      for (const experiment of experiments) selector.add(new Option(experiment.title, experiment.id));
      selector.value = result.comparison.id;
      selector.onchange = () => selectExperiment(experiments.find(item => item.id === selector.value));
      source.hidden = true;
      find("dub-comparison-picker").hidden = false;
    }
    for (const [key, label] of tracks) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = uiText(label);
      button.setAttribute("aria-pressed", "false");
      button.onclick = () => selectTrack(key);
      buttons.set(key, button);
      picker.append(button);
    }
    selectExperiment(result.comparison);
    panel.addEventListener("toggle", () => {
      if (panel.open && !selected) selectTrack("original");
    });
    panel.hidden = false;
    if (location.hash === "#dub-comparison-title") panel.open = true;
  }

  load().catch(() => {
    if (comparison) status.textContent = uiText("Сравнение дубляжа недоступно.");
  });
}
