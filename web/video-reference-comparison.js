import {uiText} from "./i18n.js";
import {momentTimecode} from "./profile-moment-timeline.js";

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

/** Use the current decoded pixels, with the longest canvas side capped at 960 pixels. */
function captureReferenceFrame(canvas, video) {
  if (video.seeking || video.readyState < 2 || video.error) return null;
  const {videoWidth, videoHeight} = video;
  const context = canvas.getContext("2d");
  if (!context || !videoWidth || !videoHeight) return null;
  video.pause();
  const scale = Math.min(1, 960 / Math.max(videoWidth, videoHeight));
  canvas.width = Math.max(1, Math.round(videoWidth * scale));
  canvas.height = Math.max(1, Math.round(videoHeight * scale));
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  return momentTimecode(Math.round(video.currentTime * 1000));
}

/** Keep the manual observation and two frozen frames with the current Studio media source. */
export function mountReferenceComparison(find, video) {
  const panel = find("media-reference-comparison");
  const note = find("media-reference-note");
  const source = find("media-reference-url");
  const link = find("media-reference-link");
  const frameStatus = find("media-reference-frame-status");
  const linkStatus = find("media-reference-link-status");
  const frames = ["before", "after"].map(side => ({
    side,
    canvas: find(`media-reference-${side}-frame`),
    time: find(`media-reference-${side}-time`),
    capture: find(`media-reference-${side}-capture`),
  }));

  /** Keep capture disabled until the player has decoded a frame at the active position. */
  function refresh() {
    panel.hidden = video.hidden || !video.videoWidth || Boolean(video.error);
    for (const frame of frames) {
      frame.capture.disabled = panel.hidden || video.seeking || video.readyState < 2;
    }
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
    panel.open = false;
    panel.hidden = true;
    frameStatus.hidden = true;
    frameStatus.textContent = "";
    note.value = "";
    source.value = "";
    updateSourceLink();
    for (const {canvas, time, capture} of frames) {
      canvas.width = canvas.height = 1;
      canvas.hidden = true;
      canvas.removeAttribute("aria-label");
      time.textContent = "";
      capture.disabled = true;
    }
  }

  /** Freeze a new slot without changing the other slot or seeking the editor. */
  function capture(frame) {
    const next = frame.canvas.cloneNode(false);
    let stamp;
    try {
      stamp = captureReferenceFrame(next, video);
    } catch { /* The existing frame and timestamp stay available if drawing fails. */ }
    frameStatus.hidden = Boolean(stamp);
    frameStatus.textContent = stamp ? "" : uiText("Кадр недоступен");
    if (!stamp) return;
    frame.time.textContent = stamp;
    const label = frame.side === "before" ? uiText`Кадр «до» · ${stamp}` : uiText`Кадр «после» · ${stamp}`;
    next.setAttribute("aria-label", label);
    next.hidden = false;
    frame.canvas.replaceWith(next);
    frame.canvas = next;
  }

  for (const frame of frames) frame.capture.addEventListener("click", () => capture(frame));
  source.addEventListener("input", updateSourceLink);
  for (const event of ["loadedmetadata", "loadeddata", "seeking", "seeked", "emptied", "error"]) {
    video.addEventListener(event, refresh);
  }
  refresh();
  return {reset};
}
