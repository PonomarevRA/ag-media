import {uiText} from "./i18n.js";

/** Create plain controls that cannot submit the surrounding synthesis form. */
function node(tag, style, text = "") {
  const item = document.createElement(tag);
  item.className = style;
  item.textContent = text;
  if (tag === "button") item.type = "button";
  return item;
}

/** Display hundredths on the shared time scale, including subsecond speech samples. */
function clock(seconds) {
  const ticks = Math.round(seconds * 100);
  const minutes = Math.floor(ticks / 6000);
  const whole = String(Math.floor(ticks / 100) % 60).padStart(2, "0");
  return minutes + ":" + whole + "." + String(ticks % 100).padStart(2, "0");
}

/** Paint PCM peak bins after loading or a color change. A separate cursor follows the media clock. */
function paint(canvas, peaks) {
  canvas.width = peaks.length * 3;
  canvas.height = 128;
  const context = canvas.getContext("2d");
  context.fillStyle = getComputedStyle(canvas).color;
  for (const [index, peak] of peaks.entries()) {
    const height = Math.max(2, Math.sqrt(peak) * 124);
    context.fillRect(index * 3, (128 - height) / 2, 2, height);
  }
}

/** Add a keyboard and touch seek surface with the same seconds-per-pixel on every row. */
function mountWave(track, length, seek) {
  const surface = node("div", "listen-surface");
  const wave = node("canvas", "listen-wave");
  const input = node("input", "listen-seek");
  const cursor = node("span", "listen-cursor");
  input.type = "range";
  input.min = 0;
  input.step = "any";
  input.max = track.duration;
  input.setAttribute("aria-label", uiText("Позиция") + " · " + track.label);
  input.oninput = () => seek(track, input.valueAsNumber);
  surface.append(wave, cursor, input);
  surface.style.width = 100 * track.duration / length + "%";
  track.strip.append(surface);
  track.repaint = () => paint(wave, track.metrics.peaks);
  track.repaint();
  return seconds => {
    const time = Math.min(track.duration, seconds);
    input.value = time;
    input.setAttribute("aria-valuetext", clock(time));
    cursor.style.left = time / track.duration * 100 + "%";
  };
}

/**
 * Attach one transport to stable trial audio nodes or a single blind audition player.
 * Tracks carry id, label, audio, duration and host. When load is supplied, the host
 * changes the shared source at the requested time. Never change the stored WAV.
 */
export function mountListening({tracks, toolbar, request, load, save, initial = 0, snapshot}) {
  const lifetime = new AbortController();
  const {signal} = lifetime;
  const levels = new Map();
  let active = tracks.find(track => !track.audio.paused) || tracks[initial];
  if (snapshot && active.duration < snapshot.position) {
    // A saved point may lie beyond the end of the first take.
    active = tracks.find(track => track.duration >= snapshot.position) || active;
  }
  let length = 0;
  let frame = 0;
  const match = node("input", "listen-match");
  match.type = "checkbox";
  match.disabled = true;
  const label = node("label", "inline-check");
  label.append(match, uiText("Выровнять громкость"));
  label.title = uiText("Приглушить более громкие голоса по уровню речи. Файлы не изменятся.");
  const rewind = node("button", "listen-rewind", uiText("С начала"));
  const time = node("span", "listen-time");
  const status = node("small", "listen-status");
  status.setAttribute("role", "status");
  toolbar.classList.add("listen-tools");
  toolbar.dataset.agWidth = "content";
  toolbar.dataset.agWidthMinEm = "6";
  toolbar.append(label, rewind, time);
  if (save) {
    const remember = node("button", "listen-save", uiText("В историю"));
    remember.title = uiText("Сохранить сравнение");
    remember.onclick = () => save(state());
    toolbar.append(remember);
  }
  toolbar.append(status);

  /** Public checkpoint, independent of the currently loaded source and its identity. */
  function state() {
    return {position: active.audio.currentTime, matched: match.checked && !match.disabled};
  }

  /** Sample only the active player. Inactive nodes never need continuous seeks. */
  function refresh() {
    cancelAnimationFrame(frame);
    const seconds = active.audio.currentTime;
    const elapsed = clock(seconds) + (length ? " / " + clock(length) : "");
    if (time.textContent !== elapsed) time.textContent = elapsed;
    for (const track of tracks) track.cursor?.(seconds);
    if (!active.audio.paused) frame = requestAnimationFrame(refresh);
  }

  /** Match actual playback RMS after manual edits. Zero volume stays silent. */
  function applyLevels() {
    let target = Infinity;
    if (match.checked && !match.disabled) {
      for (const track of tracks) {
        const rms = track.rms * levels.get(track.audio).base;
        if (rms > 0) target = Math.min(target, rms);
      }
    }
    for (const track of tracks) {
      if (load && track !== active) continue;
      const level = levels.get(track.audio);
      level.applied = level.base;
      if (track.rms > 0 && Number.isFinite(target)) {
        level.applied = Math.min(level.base, target / track.rms);
      }
      track.audio.volume = level.applied;
    }
  }

  /** Select a new source, pausing the outgoing stream before starting the next one. */
  function activate(track, seconds, play) {
    const previous = active;
    const changed = active !== track;
    if (changed) active.audio.pause();
    active = track;
    const end = track.duration > 0 && seconds >= track.duration;
    const position = end ? track.duration : seconds;
    status.textContent = end ? uiText("Дубль закончился. Выберите более раннюю позицию.") : "";
    if (changed && load) load(track, position);
    else if (Math.abs(track.audio.currentTime - position) > 0.001) track.audio.currentTime = position;
    if (load) applyLevels();
    if (changed) {
      previous.button.setAttribute("aria-pressed", "false");
      track.button.setAttribute("aria-pressed", "true");
      previous.repaint?.();
      track.repaint?.();
    }
    if (end) track.audio.pause();
    else if (play) track.audio.play().catch(error => {
      if (!signal.aborted && active === track && error.name !== "AbortError") {
        status.textContent = uiText("Не удалось начать воспроизведение.");
      }
    });
    refresh();
  }

  /** Dragging a waveform preserves pause. Letter buttons explicitly request playback. */
  function seek(track, seconds) {
    activate(track, seconds, !active.audio.paused);
  }

  rewind.onclick = () => seek(active, 0);
  match.onchange = applyLevels;
  for (const [index, track] of tracks.entries()) {
    const strip = node("div", "listen-strip");
    const button = node("button", "listen-switch", track.label);
    button.dataset.index = String(index);
    button.setAttribute("aria-pressed", String(active === track));
    button.setAttribute("aria-label", uiText("Слушать с текущей позиции") + " · " + track.label);
    button.onclick = () => {
      const replay = active === track && active.audio.ended;
      activate(track, replay ? 0 : active.audio.currentTime, true);
    };
    track.host.append(button, strip);
    Object.assign(track, {button, strip, rms: 0});
    if (!levels.has(track.audio)) bindAudio(track);
  }

  /** Listen once per physical player, even when blind buttons share a source. */
  function bindAudio(track) {
    const {audio} = track;
    const level = {base: audio.volume, applied: audio.volume};
    levels.set(audio, level);
    audio.addEventListener("volumechange", () => {
      if (Math.abs(audio.volume - level.applied) < 0.00001) return;
      // A manual volume edit takes precedence over automatic matching.
      level.base = audio.volume;
      match.checked = false;
      applyLevels();
    }, {signal});
    audio.addEventListener("play", () => {
      if (audio.paused) return;
      if (active.audio !== audio) activate(track, active.audio.currentTime, false);
      else refresh();
    }, {signal});
    for (const event of ["pause", "seeking", "loadedmetadata", "ended"]) {
      audio.addEventListener(event, () => {
        if (active.audio === audio) refresh();
      }, {signal});
    }
  }

  /** Load small peak envelopes, retaining playback when WAV analysis is unavailable. */
  async function prepare() {
    await Promise.all(tracks.map(async track => {
      try {
        const data = await request("listening-metrics", undefined, {id: track.id, signal});
        if (!data?.peaks?.length || !(data.duration > 0)) return;
        track.metrics = data;
        track.duration = data.duration;
        if (Number.isFinite(data.levelDb)) track.rms = 10 ** (data.levelDb / 20);
      } catch { /* The native audio controls remain usable without an envelope. */ }
    }));
    if (signal.aborted) return;
    length = Math.max(...tracks.map(track => track.duration || 0));
    const audible = tracks.filter(track => track.rms > 0);
    if (audible.length >= 2) {
      match.disabled = false;
      applyLevels();
    } else match.checked = false;
    for (const track of tracks) {
      if (track.metrics) track.cursor = mountWave(track, length, seek);
      else track.strip.textContent = uiText("Волна недоступна");
    }
    if (audible.length < tracks.length) {
      status.textContent = uiText("Тишина и недоступные дорожки исключены из выравнивания.");
    }
    refresh();
  }

  document.addEventListener("studio-design-change", () => {
    for (const track of tracks) track.repaint?.();
  }, {signal});
  if (load) load(active, 0);
  if (snapshot) {
    match.checked = snapshot.matched;
    activate(active, snapshot.position, false);
  }
  refresh();
  prepare();
  return {
    state,
    /** Release listeners and original levels even when polling replaces only one track. */
    destroy() {
      lifetime.abort();
      cancelAnimationFrame(frame);
      for (const [audio, level] of levels) audio.volume = level.base;
      for (const track of tracks) track.host.remove();
      toolbar.remove();
    }
  };
}
