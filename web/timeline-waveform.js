// Matches the maximum window size emitted by voice_studio.audio.timeline_envelope.
const MAX_BINS = 1024;

/** Retain only real source-clock measurements, including independent analysis windows. */
export function waveformWindows(data) {
  const windows = Array.isArray(data.audioEnvelopes) ? data.audioEnvelopes : [data.audioEnvelope];
  return windows.filter(window => Number.isFinite(window?.startMs) && window.startMs >= 0 &&
    Number.isFinite(window.durationMs) && window.durationMs > 0 &&
    Array.isArray(window.peaks) && window.peaks.length > 0 && window.peaks.length <= MAX_BINS);
}

/** Pool measured bins by visible column. A negative column denotes missing evidence. */
export function waveformColumns(windows, startMs, stepMs, count) {
  const columns = new Float32Array(count).fill(-1);
  const endMs = startMs + stepMs * count;
  for (const window of windows) {
    const windowEnd = window.startMs + window.durationMs;
    if (windowEnd <= startMs || window.startMs >= endMs) continue;
    const binMs = window.durationMs / window.peaks.length;
    const firstBin = Math.max(0, Math.floor((startMs - window.startMs) / binMs));
    const lastBin = Math.min(window.peaks.length, Math.ceil((endMs - window.startMs) / binMs));
    for (let bin = firstBin; bin < lastBin; bin++) {
      const left = (window.startMs + bin * binMs - startMs) / stepMs;
      const right = left + binMs / stepMs;
      const peak = window.peaks[bin];
      if (!Number.isInteger(peak) || peak < 0 || peak > 255) continue;
      for (let column = Math.max(0, Math.floor(left)); column < Math.min(count, Math.ceil(right)); column++) {
        columns[column] = Math.max(columns[column], peak);
      }
    }
  }
  return columns;
}

/** Redraw just the visible waveform when the viewport or scale changes. */
export function mountTimelineWaveform(track, windows) {
  const canvas = document.createElement("canvas");
  canvas.className = "editor-waveform";
  canvas.setAttribute("aria-hidden", "true");
  track.append(canvas);
  const context = canvas.getContext("2d");
  const color = getComputedStyle(canvas).color;
  let previous = "";
  return (offset, width, lead, scale) => {
    if (!context || width <= 0) return;
    const key = `${offset}:${width}:${lead}:${scale}`;
    if (key === previous) return;
    previous = key;
    const backing = Math.min(4096, Math.ceil(width * Math.min(2, window.devicePixelRatio || 1)));
    canvas.style.left = `${offset}px`;
    canvas.style.width = `${width}px`;
    if (canvas.width !== backing || canvas.height !== 64) {
      canvas.width = backing;
      canvas.height = 64;
    }
    const middle = canvas.height / 2;
    const columns = waveformColumns(windows, (offset - lead) / scale, width / backing / scale, backing);
    context.clearRect(0, 0, backing, canvas.height);
    context.fillStyle = color;
    for (let x = 0; x < columns.length; x++) {
      if (columns[x] < 0) continue;
      const amplitude = Math.max(.5, columns[x] / 255 * (middle - 2));
      context.fillRect(x, middle - amplitude, 1, amplitude * 2);
    }
  };
}
