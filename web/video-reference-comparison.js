import {uiText} from "./i18n.js";
import {momentTimecode} from "./profile-moment-timeline.js";
import {mountFrameDifference} from "./video-frame-difference.js";

/** Accept a public source link without merging credentials or non-web protocols into the page. */
export function referenceSourceUrl(value) {
  if (!/^https?:\/\//i.test(value)) return null;
  try {
    const url = new URL(value);
    if (!url.hostname || url.username || url.password) return null;
    return url.href;
  } catch {
    return null;
  }
}

/** A decoder can expose dimensions before it supplies pixels. Opaque black still counts as a frame. */
function hasPixels(context, width, height) {
  if (context.getImageData(Math.floor(width / 2), Math.floor(height / 2), 1, 1).data[3]) return true;
  const pixels = context.getImageData(0, 0, width, height).data;
  for (let i = 3; i < pixels.length; i += 4) {
    if (pixels[i]) return true;
  }
  return false;
}

const WAIT_FOR_PIXELS = Symbol("wait-for-pixels");

/** Use the current decoded pixels, with the longest canvas side capped at 960 pixels. */
function captureReferenceFrame(canvas, video) {
  if (video.seeking || video.readyState < 2 || video.error) return null;
  const {videoWidth, videoHeight} = video;
  const context = canvas.getContext("2d", {willReadFrequently: true});
  if (!context || !videoWidth || !videoHeight) return null;
  video.pause();
  const scale = Math.min(1, 960 / Math.max(videoWidth, videoHeight));
  canvas.width = Math.max(1, Math.round(videoWidth * scale));
  canvas.height = Math.max(1, Math.round(videoHeight * scale));
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  return hasPixels(context, canvas.width, canvas.height) ? video.currentTime : WAIT_FOR_PIXELS;
}

/** Keep the manual observation and two frozen frames with the current Studio media source. */
export function mountReferenceComparison(find, video) {
  const panel = find("media-reference-comparison");
  const opener = find("editor-reference-toggle");
  const difference = mountFrameDifference(find);
  const note = find("media-reference-note");
  const source = find("media-reference-url");
  const link = find("media-reference-link");
  const frameStatus = find("media-reference-frame-status");
  const linkStatus = find("media-reference-link-status");
  const enlarge = find("media-reference-enlarge");
  const viewer = find("media-reference-view");
  const notes = find("media-reference-notes");
  const frames = ["before", "after"].map(side => ({
    position: null,
    retry: null,
    side,
    canvas: find(`media-reference-${side}-frame`),
    time: find(`media-reference-${side}-time`),
    capture: find(`media-reference-${side}-capture`),
  }));

  /** Hide the redundant summary only after its keyboard-operable replacement is bound. */
  function syncButton() {
    opener.hidden = panel.hidden;
    opener.setAttribute("aria-expanded", String(!panel.hidden && panel.open));
  }
  opener.addEventListener("click", () => {
    panel.open = !panel.open;
    syncButton();
  });
  panel.addEventListener("toggle", syncButton);
  panel.setAttribute("data-toolbar-disclosure", "true");

  /** Keep capture disabled until the player has decoded a frame at the active position. */
  function refresh() {
    panel.hidden = video.hidden || !video.videoWidth || Boolean(video.error);
    syncButton();
    for (const frame of frames) {
      frame.capture.disabled = panel.hidden || video.seeking || video.readyState < 2;
      frame.time.disabled = panel.hidden || video.seeking;
    }
  }

  /** Copy just the two frozen images into the large view. The player stays at its current time. */
  function showPair() {
    if (viewer.open || frames.some(frame => frame.position === null)) return;
    video.pause();
    const grid = viewer.querySelector(".reference-comparison-frames");
    const doc = viewer.ownerDocument;
    const pair = doc.createDocumentFragment();
    for (const frame of frames) {
      const card = doc.createElement("figure");
      const caption = doc.createElement("figcaption");
      caption.textContent = frame.canvas.getAttribute("aria-label");
      const image = doc.createElement("canvas");
      image.width = frame.canvas.width;
      image.height = frame.canvas.height;
      image.setAttribute("aria-hidden", "true");
      const context = image.getContext("2d");
      if (!context) {
        frameStatus.textContent = uiText("Кадр недоступен");
        frameStatus.hidden = false;
        return;
      }
      if (frame.side === "after") difference.paintLarge(context, frame.canvas);
      else context.drawImage(frame.canvas, 0, 0);
      card.append(caption, image);
      pair.append(card);
    }
    grid.replaceChildren(pair);
    difference.openViewer();
    frameStatus.hidden = true;
    viewer.showModal();
  }

  /** Update the source link only after strict validation and only through DOM properties. */
  function updateSourceLink() {
    const value = source.value.trim();
    const url = referenceSourceUrl(value);
    link.hidden = !url;
    if (url) link.href = url;
    else link.removeAttribute("href");
    const invalid = Boolean(value && !url);
    source.setAttribute("aria-invalid", String(invalid));
    linkStatus.hidden = !invalid;
    linkStatus.textContent = invalid ? uiText("Укажи полную ссылку HTTP или HTTPS.") : "";
  }

  /** Release old pixels and source metadata before the workbench opens another file. */
  function reset() {
    if (viewer.open) viewer.close();
    enlarge.disabled = true;
    notes.open = false;
    panel.open = false;
    panel.hidden = true;
    syncButton();
    difference.clear();
    frameStatus.hidden = true;
    frameStatus.textContent = "";
    note.value = "";
    source.value = "";
    updateSourceLink();
    for (const frame of frames) {
      clearTimeout(frame.retry);
      frame.retry = null;
      frame.position = null;
      const {canvas, time, capture} = frame;
      time.hidden = true;
      time.removeAttribute("aria-label");
      canvas.width = canvas.height = 1;
      canvas.hidden = true;
      canvas.removeAttribute("aria-label");
      time.textContent = "";
      capture.disabled = true;
    }
  }

  /** Freeze a new slot without changing the other slot or seeking the editor. */
  function capture(frame, allowRetry = true) {
    clearTimeout(frame.retry);
    frame.retry = null;
    const next = frame.canvas.cloneNode(false);
    let position;
    try {
      position = captureReferenceFrame(next, video);
    } catch { /* The existing frame and timestamp stay available if drawing fails. */ }
    // WebKit sometimes supplies the first pixels only after the current seek event has returned.
    if (position === WAIT_FOR_PIXELS && allowRetry) {
      const time = video.currentTime;
      const url = video.currentSrc;
      frame.retry = setTimeout(() => {
        frame.retry = null;
        if (video.paused && video.currentTime === time && video.currentSrc === url) capture(frame, false);
      }, 100);
      return;
    }
    if (!Number.isFinite(position)) {
      frameStatus.hidden = false;
      frameStatus.textContent = uiText("Кадр недоступен");
      return;
    }
    frameStatus.hidden = true;
    frameStatus.textContent = "";
    frame.position = position;
    const stamp = momentTimecode(Math.round(position * 1000));
    frame.time.textContent = stamp;
    frame.time.hidden = false;
    const label = frame.side === "before" ? uiText`Кадр «до» · ${stamp}` : uiText`Кадр «после» · ${stamp}`;
    next.setAttribute("aria-label", label);
    next.hidden = false;
    frame.canvas.replaceWith(next);
    frame.canvas = next;
    frame.time.setAttribute("aria-label", uiText("Перейти к кадру") + " · " + label);
    enlarge.disabled = frames.some(item => item.position === null);
    if (!enlarge.disabled) difference.compare(frames[0].canvas, frames[1].canvas);
  }

  for (const frame of frames) {
    frame.capture.addEventListener("click", () => capture(frame));
    frame.time.addEventListener("click", () => {
      if (frame.position === null || panel.hidden || video.seeking) return;
      video.pause();
      video.currentTime = frame.position;
    });
  }
  enlarge.addEventListener("click", showPair);
  viewer.addEventListener("close", () => {
    if (!viewer.open) viewer.querySelector(".reference-comparison-frames").replaceChildren();
  });
  source.addEventListener("input", updateSourceLink);
  for (const event of ["loadedmetadata", "loadeddata", "seeking", "seeked", "emptied", "error"]) {
    video.addEventListener(event, refresh);
  }
  refresh();
  return {reset};
}
