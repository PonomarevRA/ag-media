import {apiText, uiText} from "./i18n.js";
import {packMedia} from "./person-layer.js";
import {reviewTimecode} from "./analysis-review-model.js";
import {createFaceMotionPages, isFaceMotionManifest} from "./face-motion-pages.js";

/** Display a whole-video track or a manual interval without replacing the selected file. */
export function mountFaceMotion(find, video, request, overlay) {
  const panel = find("media-face-motion");
  const duration = find("media-face-motion-duration");
  const submit = find("media-face-motion-submit");
  const status = find("media-face-motion-status");
  const controls = find("media-face-motion-result");
  const toggle = find("media-face-motion-toggle");
  const technical = find("media-overlay-toggle");
  const seek = find("media-face-motion-seek");
  const restore = find("media-face-motion-restore");
  const retry = find("media-face-motion-retry");
  const download = find("media-face-motion-json");
  let source, pending, result, fullTrack, pages;
  let manual = false;
  let revision = 0;

  /** Keep the master switch authoritative even if it was turned off during inference. */
  function showStatus() {
    if (!result) return;
    const range = reviewTimecode(result.startMs) + " – " + reviewTimecode(result.endMs);
    const count = result.frameCount ?? result.frames.length;
    status.textContent = uiText`${range} · кадров: ${count}`;
    if (result.status === "no-faces") {
      status.textContent += " · " + uiText("Во всём видео лица не обнаружены.");
    } else if (!technical.checked) {
      status.textContent += " · " + uiText("Включи технический режим для просмотра.");
    }
    if (Number.isInteger(result.nextStartMs)) {
      status.textContent += " · " + uiText`Следующий фрагмент с ${reviewTimecode(result.nextStartMs)}`;
    }
  }

  /** Cancel all reads before changing tracks. The original manifest stays available until source reset. */
  function clear() {
    pending?.abort();
    pages?.cancel();
    pages = pending = result = null;
    submit.disabled = duration.disabled = false;
    controls.hidden = retry.hidden = true;
    restore.hidden = !manual || !fullTrack;
    status.textContent = "";
    overlay.setFaceMotion(null);
  }

  /** Repaint a paused frame as soon as its page arrives, using the current playback clock. */
  function refresh() {
    retry.hidden = true;
    overlay.setFaceMotion(pages);
  }

  /** Stop automatic retries on failure and expose an explicit action for this playhead position. */
  function pageError() {
    status.textContent = uiText("Не удалось загрузить контуры для этого фрагмента.");
    retry.hidden = false;
    panel.open = true;
  }

  /** The full track owns at most two pages. A manual response already contains its bounded frames. */
  function display(report) {
    const paged = isFaceMotionManifest(report);
    if (!paged && report?.status === "no-faces") {
      status.textContent = uiText("На этом отрезке лица не обнаружены.");
      return;
    }
    if (!paged && !(report?.status === "ok" && report.frames?.some(frame => frame.faces.length))) {
      status.textContent = apiText(report?.reason) || uiText("Контуры недоступны. Проверь локальную модель лица.");
      panel.open = true;
      return;
    }
    result = report;
    controls.hidden = false;
    seek.disabled = paged && !Number.isInteger(report.firstFaceMs);
    download.textContent = paged ? uiText("Скачать JSON всего видео") : uiText("Скачать JSON");
    showStatus();
    if (paged && report.status === "ok") {
      pages = createFaceMotionPages(report, request, refresh, pageError);
      refresh();
    } else if (!paged) {
      overlay.setFaceMotion(report);
    }
  }

  /** Check against the media clock when clicked, independent of the transcript timeline. */
  async function analyze() {
    if (!source || pending || panel.hidden) return;
    const startMs = Math.round(video.currentTime * 1000);
    const durationMs = Number(duration.value);
    if (!Number.isInteger(startMs) || startMs < 0 || startMs >= Math.round(video.duration * 1000)
        || ![1000, 2000, 3000].includes(durationMs)) {
      status.textContent = uiText("Выбери кадр до конца видео.");
      return;
    }
    video.pause();
    manual = true;
    clear();
    pending = new AbortController();
    const {signal} = pending;
    submit.disabled = duration.disabled = true;
    status.textContent = uiText`Строим контуры от ${reviewTimecode(startMs)}…`;
    try {
      const body = packMedia(source, {startMs, durationMs, maxFrames: 90, maxFaces: 3});
      const report = await request("face-motion", body, {signal});
      if (!signal.aborted) display(report);
    } catch (error) {
      if (!signal.aborted) status.textContent = error.message || uiText("Запрос не выполнен.");
    } finally {
      if (!signal.aborted) {
        submit.disabled = duration.disabled = false;
        pending = null;
      }
    }
  }

  /** Clear stale errors and allow a new read after a seek or toggling a layer back on. */
  function interruptRead() {
    pages?.cancel();
    retry.hidden = true;
    showStatus();
  }

  submit.addEventListener("click", analyze);
  restore.addEventListener("click", () => {
    if (!fullTrack) return;
    manual = false;
    clear();
    display(fullTrack);
  });
  retry.addEventListener("click", () => {
    if (!pages) return;
    interruptRead();
    refresh();
  });
  technical.addEventListener("change", () => {
    if (!technical.checked) interruptRead();
    else showStatus();
  });
  toggle.addEventListener("change", () => { if (!toggle.checked) interruptRead(); });
  seek.addEventListener("click", () => {
    const first = result?.firstFaceMs ?? result?.frames?.find(item => item.faces.length)?.timeMs;
    if (!Number.isFinite(first)) return;
    video.pause();
    video.currentTime = Math.max(result.startMs, first) / 1000;
  });
  video.addEventListener("seeking", interruptRead);
  video.addEventListener("loadedmetadata", () => { panel.hidden = !source || !video.videoWidth; });
  video.addEventListener("error", () => {
    pages?.cancel();
    panel.hidden = true;
  });

  return {
    get result() { return result; },
    get downloadURL() {
      if (isFaceMotionManifest(result)) return `/api/face-motion-export/${result.handle}.json`;
    },
    /** A late full track can be restored without replacing an interval chosen while it was running. */
    forAnalysis(file) {
      const expected = revision;
      return report => {
        if (file !== source || revision !== expected) return;
        if (isFaceMotionManifest(report) || report.status === "ok" && report.frames?.length) fullTrack = report;
        if (manual) {
          restore.hidden = !fullTrack;
          return;
        }
        display(report);
      };
    },
    /** Each file selection starts fresh, even for the very same File object. */
    setSource(file) {
      revision++;
      manual = false;
      fullTrack = null;
      clear();
      source = file;
      panel.open = false;
      panel.hidden = true;
      toggle.checked = true;
    },
  };
}
