// Dimensions of a measurement window from voice_studio.audio.timeline_spectrogram.
const BANDS = 64;
const MAX_COLUMNS = 1024;
const tiles = new WeakMap();
let palette;

/** Retain bounded time-frequency measurements from either analysis path. */
export function spectrogramWindows(data) {
  const windows = Array.isArray(data.audioSpectrograms) ? data.audioSpectrograms : [data.audioSpectrogram];
  return windows.filter(window => Number.isFinite(window?.startMs) && window.startMs >= 0 &&
    Number.isFinite(window.durationMs) && window.durationMs > 0 &&
    Number.isInteger(window.columns) && window.columns >= 2 && window.columns <= MAX_COLUMNS &&
    window.bands === BANDS && Number.isFinite(window.maxHz) && window.maxHz > 0 &&
    typeof window.pixels === "string" && window.pixels.length === 4 * Math.ceil(window.columns * BANDS / 3));
}

/** Intersect a measurement with the viewport in source milliseconds. */
export function spectrogramInterval(window, startMs, endMs) {
  const start = Math.max(startMs, window.startMs);
  const end = Math.min(endMs, window.startMs + window.durationMs);
  return start < end ? [start, end] : null;
}

/** Precompute intensity colors once for the warm timeline surface. */
function intensityColors() {
  const sample = document.createElement("canvas");
  sample.width = 256;
  sample.height = 1;
  const context = sample.getContext("2d");
  const gradient = context.createLinearGradient(0, 0, 256, 0);
  gradient.addColorStop(0, "#241c19");
  gradient.addColorStop(.45, "#85462b");
  gradient.addColorStop(.78, "#eb984a");
  gradient.addColorStop(1, "#ffe5b4");
  context.fillStyle = gradient;
  context.fillRect(0, 0, 256, 1);
  return new Uint32Array(context.getImageData(0, 0, 256, 1).data.buffer);
}

/** Colorize each measured tile once even if progressive updates rebuild the timeline. */
function spectrumTile(window) {
  if (tiles.has(window)) return tiles.get(window);
  let pixels;
  try {
    pixels = atob(window.pixels);
  } catch {
    tiles.set(window, null);
    return null;
  }
  if (pixels.length !== window.columns * BANDS) {
    tiles.set(window, null);
    return null;
  }
  const tile = document.createElement("canvas");
  tile.width = window.columns;
  tile.height = BANDS;
  const context = tile.getContext("2d");
  const image = context.createImageData(tile.width, tile.height);
  palette ??= intensityColors();
  const colors = new Uint32Array(image.data.buffer);
  for (let i = 0; i < colors.length; i++) colors[i] = palette[pixels.charCodeAt(i)];
  context.putImageData(image, 0, 0);
  tiles.set(window, tile);
  return tile;
}

/** Paint only the visible part of measured windows on the timeline's source clock. */
export function mountTimelineSpectrogram(track, windows) {
  const canvas = document.createElement("canvas");
  canvas.className = "editor-spectrogram";
  canvas.setAttribute("aria-hidden", "true");
  track.append(canvas);
  const context = canvas.getContext("2d");
  // Detail reports can arrive out of order. Keep their original arrays immutable.
  const ordered = [...windows].sort((a, b) => a.startMs - b.startMs);
  let previous = "";
  return (offset, width, lead, scale) => {
    if (!context || width <= 0 || scale <= 0) return;
    const backing = Math.min(4096, Math.ceil(width * Math.min(2, window.devicePixelRatio || 1)));
    const key = `${offset}:${width}:${lead}:${scale}:${backing}`;
    if (key === previous) return;
    previous = key;
    canvas.style.left = `${offset}px`;
    canvas.style.width = `${width}px`;
    if (canvas.width !== backing || canvas.height !== BANDS) {
      canvas.width = backing;
      canvas.height = BANDS;
    }
    context.clearRect(0, 0, backing, BANDS);
    const startMs = (offset - lead) / scale;
    const pixelsPerMs = scale * backing / width;
    const endMs = startMs + backing / pixelsPerMs;
    let coveredUntil = startMs;
    for (const window of ordered) {
      // Clip repeated analysis windows on the source clock, before rounding to pixels.
      if (window.startMs >= endMs || coveredUntil >= endMs) break;
      const interval = spectrogramInterval(window, coveredUntil, endMs);
      if (!interval) continue;
      const tile = spectrumTile(window);
      if (!tile) continue;
      const [start, end] = interval;
      coveredUntil = end;
      const samplesPerMs = window.columns / window.durationMs;
      context.drawImage(tile, (start - window.startMs) * samplesPerMs, 0, (end - start) * samplesPerMs, BANDS,
        (start - startMs) * pixelsPerMs, 0, (end - start) * pixelsPerMs, BANDS);
    }
  };
}
