import {attachStudioHint, createStudioIcon} from "./studio-icons.js";
import {uiText} from "./i18n.js";
import {mountTimelineWaveform} from "./timeline-waveform.js";
import {mountTimelineSpectrogram} from "./timeline-spectrogram.js";

/** Share one source-clock viewport. Neither renderer is mounted for missing measurements. */
export function mountSignal({track, label}, model) {
  const hasWave = model.waveforms.length > 0;
  const hasSpectrum = model.spectrogram.length > 0;
  if (!hasWave && !hasSpectrum) {
    label.textContent = uiText("Звук не измерен");
    return;
  }
  const switcher = document.createElement("button");
  switcher.type = "button";
  switcher.className = "review-signal studio-icon";
  switcher.dataset.agWidth = "content";
  switcher.dataset.agWidthMinEm = "1";
  let wave = hasWave;
  let paint;
  let viewport;
  /** Replace only the presentation. Preserve the position and never request new analysis. */
  function present() {
    track.replaceChildren();
    track.setAttribute("role", "img");
    track.setAttribute("aria-label", wave ? uiText("Волна") : uiText("Спектрограмма звука по времени"));
    paint = wave ? mountTimelineWaveform(track, model.waveforms) :
      mountTimelineSpectrogram(track, model.spectrogram);
    if (hasWave && hasSpectrum) {
      const action = wave ? uiText("Спектр") : uiText("Волна");
      switcher.setAttribute("aria-label", action);
      switcher.replaceChildren(createStudioIcon(wave ? "spectrogram" : "waveform"));
      switcher.dataset.hint = action;
    }
    if (viewport) paint(...viewport);
  }
  label.prepend(document.createTextNode(uiText("Общий звук")));
  if (hasWave && hasSpectrum) {
    switcher.onclick = () => { wave = !wave; present(); };
    label.append(switcher);
  }
  present();
  if (hasWave && hasSpectrum) attachStudioHint(switcher);
  return (...args) => {
    viewport = args;
    paint(...args);
  };
}

/** Reuse decoded video frames. Do not seek, open a second decoder, or retain full-size pixels. */
export function mountFilmstrip(video) {
  const cache = new Map();
  let shots = [], source, viewport, previous;
  const maxTiles = 36;
  const tileWidth = 86;

  /** Position only the retained thumbnails in view, keeping a single JPEG proportional. */
  function layout(offset, width, lead, scale) {
    viewport = {offset, width, lead, scale};
    const page = Math.floor(offset / tileWidth);
    const key = [page, width, lead, scale].join("/");
    if (key === previous) return;
    previous = key;
    for (const shot of shots) {
      const x = lead + shot.startMs * scale - offset;
      const visible = x <= width + tileWidth && x + (shot.endMs - shot.startMs) * scale >= -tileWidth;
      if (visible && shot.jpeg && !shot.image && /^[A-Za-z0-9+/]+={0,2}$/.test(shot.jpeg)) {
        const image = document.createElement("img");
        image.alt = "";
        image.decoding = "async";
        image.src = "data:image/jpeg;base64," + shot.jpeg;
        shot.button.prepend(image);
        shot.image = image;
      } else if (!visible && shot.image) {
        shot.image.remove();
        shot.image = null;
      }
    }
    const occupied = new Set();
    for (const [time, canvas] of cache) {
      const x = lead + time * scale - offset;
      if (x < -2 * tileWidth || x > width + tileWidth) { canvas.remove(); continue; }
      const shot = shotAt(time);
      if (!shot) { canvas.remove(); continue; }
      const column = Math.floor((time - shot.startMs) * scale / tileWidth);
      const slot = shot.startMs + "/" + column;
      if (occupied.has(slot) || (!column && shot.jpeg)) { canvas.remove(); continue; }
      occupied.add(slot);
      canvas.style.left = column * tileWidth + "px";
      if (canvas.parentNode !== shot.button) shot.button.prepend(canvas);
    }
  }

  /** Shots are sorted and non-overlapping in the measured plan lane. */
  function shotAt(stamp) {
    let low = 0, high = shots.length;
    while (low < high) {
      const mid = (low + high) >>> 1;
      if (shots[mid].endMs <= stamp) low = mid + 1;
      else high = mid;
    }
    const shot = shots[low];
    return shot && stamp >= shot.startMs ? shot : null;
  }

  /** Take at most one small image per displayed cell and sample only the visible source. */
  function capture() {
    if (!viewport || !video.videoWidth || video.seeking || video.readyState < 2 || video.hidden) return;
    // Keep GPU readback off the playback path, including on low-power laptops.
    if (!video.paused || navigator.connection?.saveData) return;
    const time = Math.round(video.currentTime * 1000);
    const shot = shotAt(time);
    if (!shot) return;
    const {offset, width, lead, scale} = viewport;
    const column = Math.floor((time - shot.startMs) * scale / tileWidth);
    if ((column === 0 && shot.jpeg) || time * scale + lead - offset > width) return;
    for (const stamp of cache.keys()) {
      if (stamp >= shot.startMs && stamp < shot.endMs &&
          Math.floor((stamp - shot.startMs) * scale / tileWidth) === column) return;
    }
    if (!shot.button.getClientRects().length) return;
    const canvas = document.createElement("canvas");
    canvas.width = 172;
    canvas.height = 104;
    canvas.dataset.time = time;
    canvas.setAttribute("aria-hidden", "true");
    const ratio = Math.min(canvas.width/video.videoWidth, canvas.height/video.videoHeight);
    const w = video.videoWidth * ratio, h = video.videoHeight * ratio;
    const context = canvas.getContext("2d");
    if (!context) return;
    context.drawImage(video, (canvas.width-w)/2, (canvas.height-h)/2, w, h);
    if (cache.size >= maxTiles) {
      const first = cache.keys().next().value;
      cache.get(first).remove();
      cache.delete(first);
    }
    cache.set(time, canvas);
    previous = null;
    layout(offset, width, lead, scale);
  }
  for (const event of ["seeked", "loadeddata", "pause"]) video.addEventListener(event, capture);
  return {
    layout,
    /** Reset all cached pixels on a new source, even with identical filenames. */
    reset(next) {
      if (!next || source !== video.src) cache.clear();
      source = video.src;
      shots = [];
      previous = viewport = null;
    },
    add(button, clip) {
      button.classList.add("editor-clip-filmstrip");
      shots.push({button, startMs: clip.startMs, endMs: clip.endMs, jpeg: clip.jpeg});
    },
    capture,
  };
}
