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
  const mode = find("editor-overlay-mode");
  const button = find("editor-face-motion-toggle");
  const hint = find("media-face-motion-hint");
  const intervalHint = hint.textContent;
  const seek = find("media-face-motion-seek");
  const restore = find("media-face-motion-restore");
  const retry = find("media-face-motion-retry");
  const download = find("media-face-motion-json");
  let source, pending, result, fullTrack, pages;
  let manual = false;
  let revision = 0;

  /** The disclosure can close without turning off a measured layer. */
  function indicateLayer() {
    const visible = result?.status === "ok" && technical.checked && toggle.checked;
    if (visible) button.dataset.contours = "on";
    else delete button.dataset.contours;
    hint.textContent = visible
      ? uiText("Закрой панель для просмотра. Контуры останутся на кадрах с лицами. Стрелка показывает оценку направления взгляда.")
      : intervalHint;
  }

  /** A manual interval may start between two decoded frames. */
  function firstContour(report) {
    const first = report?.firstFaceMs ?? report?.frames?.find(frame => frame.faces.length)?.timeMs;
    if (Number.isFinite(first)) return Math.max(report.startMs, first);
  }

  /** Keep the master switch authoritative even if it was turned off during inference. */
  function showStatus() {
    indicateLayer();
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

  /** A new source invalidates both the spot check and the paged reader. */
  function clear() {
    pending?.abort();
    pages?.cancel();
    pages = pending = result = null;
    submit.disabled = duration.disabled = restore.disabled = false;
    controls.hidden = retry.hidden = true;
    restore.hidden = !manual || !fullTrack;
    status.textContent = "";
    indicateLayer();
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

  /** Keep the manual download scoped to its interval even while playing the full track outside it. */
  function connectLayer() {
    pages?.cancel();
    pages = null;
    retry.hidden = true;
    if (isFaceMotionManifest(fullTrack) && fullTrack.status === "ok") {
      pages = createFaceMotionPages(fullTrack, request, refresh, pageError, manual ? result : null);
      refresh();
    } else {
      overlay.setFaceMotion(result.status === "ok" ? result : null);
    }
  }

  /** Commit only usable results. An empty spot check must never detach the current reader. */
  function display(report, interval = false) {
    const paged = isFaceMotionManifest(report);
    if (!paged && report?.status === "no-faces") {
      status.textContent = uiText("На этом отрезке лица не обнаружены.");
      if (fullTrack?.status === "ok") status.textContent += " " + uiText("Доступны контуры всего видео.");
      return;
    }
    if (!paged && !(report?.status === "ok" && report.frames?.some(frame => frame.faces.length))) {
      status.textContent = apiText(report?.reason) || uiText("Контуры недоступны. Проверь локальную модель лица.");
      panel.open = true;
      return;
    }
    manual = interval;
    restore.hidden = !manual || !fullTrack;
    result = report;
    controls.hidden = false;
    const first = firstContour(report);
    seek.disabled = first === undefined;
    seek.textContent = first === undefined ? uiText("К первому контуру")
      : uiText`К первому контуру · ${reviewTimecode(first)}`;
    download.textContent = paged ? uiText("Скачать JSON всего видео") : uiText("Скачать JSON");
    showStatus();
    connectLayer();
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
    pending = new AbortController();
    const {signal} = pending;
    submit.disabled = duration.disabled = restore.disabled = true;
    status.textContent = uiText`Строим контуры от ${reviewTimecode(startMs)}…`;
    try {
      const body = packMedia(source, {startMs, durationMs, maxFrames: 90, maxFaces: 3});
      const report = await request("face-motion", body, {signal});
      if (!signal.aborted) display(report, true);
    } catch (error) {
      if (!signal.aborted) status.textContent = error.message || uiText("Запрос не выполнен.");
    } finally {
      if (!signal.aborted) {
        submit.disabled = duration.disabled = restore.disabled = false;
        pending = null;
        // A full analysis may have finished while the interval was being checked.
        if (!manual && fullTrack && fullTrack !== result) display(fullTrack);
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
    if (!fullTrack || pending) return;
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
  toggle.addEventListener("change", () => {
    if (!toggle.checked) interruptRead();
    else showStatus();
  });
  seek.addEventListener("click", () => {
    const first = firstContour(result);
    if (first === undefined) return;
    video.pause();
    // Only this explicit action may reveal contours over an original or selection-only view.
    if (!technical.checked || mode.value === "selection") {
      mode.value = "technical";
      mode.dispatchEvent(new Event("change", {bubbles: true}));
    }
    if (!toggle.checked) {
      toggle.checked = true;
      toggle.dispatchEvent(new Event("change", {bubbles: true}));
    }
    // A PTS such as 3378.375 ms is stored as 3378. Seek inside the measured
    // frame so the decoder cannot leave the preceding shot under its contour.
    const end = result.frames?.find(frame => frame.faces.length)?.endMs ?? result.endMs;
    const offset = first > 0 && end > first + 1 && video.duration * 1000 > first + 1 ? 1 : 0;
    video.currentTime = (first + offset) / 1000;
    panel.open = false;
    button.focus({preventScroll: true});
  });
  video.addEventListener("seeking", interruptRead);
  video.addEventListener("loadedmetadata", () => { panel.hidden = !source || !video.videoWidth; });
  video.addEventListener("error", () => {
    pages?.cancel();
    panel.hidden = true;
  });

  return {
    get result() { return result; },
    get canReveal() {
      return !pending && fullTrack?.status === "ok" && firstContour(fullTrack) !== undefined && !panel.hidden;
    },
    /** Explicit navigation from settings reuses the monitor's mode and seek handling. */
    revealFirst() {
      if (pending || !fullTrack) return;
      if (manual) display(fullTrack);
      seek.click();
      video.scrollIntoView({block: "center"});
    },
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
          connectLayer();
          return;
        }
        if (!pending) display(report);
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
