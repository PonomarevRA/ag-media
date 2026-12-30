import {uiText} from "./i18n.js";
import {createStudioIcon} from "./studio-icons.js";

const frameLookups = new WeakMap();

/** Share an already decoded frame interval with the seek watcher without starting a page read. */
export function setSeekFrameLookup(video, lookup) {
  frameLookups.set(video, lookup);
}

/** Prefer the actual half-open interval, including for VFR and steps shorter than 100 ms. */
export function matchesSeekFrame(video, target, pts) {
  const lookup = frameLookups.get(video);
  const interval = lookup?.(target * 1000);
  const stamp = Math.round(pts * 1000);
  if (interval) return interval.timeMs <= stamp && stamp < interval.endMs;
  const previous = lookup?.(stamp);
  if (previous) return previous.timeMs <= target * 1000 && target * 1000 < previous.endMs;
  return Math.abs(pts - target) < .1;
}

/** Retain native range keyboard commands without showing a second player over the picture. */
function slider(doc, name, label, max, step) {
  const input = doc.createElement("input");
  input.type = "range";
  input.className = name;
  input.min = 0;
  input.max = max;
  input.step = step;
  input.setAttribute("aria-label", label);
  return input;
}

/** WebKit can stall on the previous decoded frame while a paused local seek reports its new time. */
export function watchPausedSeeks(video, timers = window) {
  let pending;
  let kick;
  let frame;

  /** Stop only our own silent decode, including on rejection, timeout and source changes. */
  function cancel() {
    timers.clearTimeout(pending);
    if (frame !== undefined) video.cancelVideoFrameCallback(frame);
    frame = undefined;
    if (!kick) return;
    const {muted, rate} = kick;
    kick = undefined;
    if (!video.paused) video.pause();
    if (video.playbackRate === 1 / 16) video.playbackRate = rate;
    if (video.muted) video.muted = muted;
  }

  /** Watch one local seek without assigning a different target to the media element. */
  function seeking() {
    cancel();
    const source = video.currentSrc;
    if (!video.paused || !video.videoWidth || !source.startsWith("blob:")) return;
    const target = video.currentTime;
    // An occluded WKWebView sometimes sends seeked while the previous picture
    // is still in the compositor. A presented frame is stronger evidence.
    const checkFrame = "webkitPresentationMode" in video && typeof video.requestVideoFrameCallback === "function";
    // WebKit can still deliver a queued callback for the frame before the seek.
    function presented(_, info) {
      frame = undefined;
      if (video.currentSrc !== source || (!kick && !video.paused)) return cancel();
      if (!video.seeking && matchesSeekFrame(video, target, info.mediaTime)) return cancel();
      frame = video.requestVideoFrameCallback(presented);
    }
    if (checkFrame) frame = video.requestVideoFrameCallback(presented);
    let retried = false;
    /** A heavily throttled view may still be seeking after the first silent decode. */
    function recover() {
      if (!video.paused || (!checkFrame && !video.seeking) || video.readyState < 2 || video.error ||
          video.currentSrc !== source || video.currentTime !== target) return cancel();
      // A zero rate does not wake AVFoundation. Bound the wake-up to a fraction of a frame.
      const attempt = {muted: video.muted, rate: video.playbackRate};
      kick = attempt;
      const finish = () => { if (kick === attempt) cancel(); };
      const timeout = () => {
        if (kick !== attempt) return;
        finish();
        if (!retried && checkFrame && video.seeking && video.currentTime === target && video.currentSrc === source) {
          retried = true;
          frame = video.requestVideoFrameCallback(presented);
          pending = timers.setTimeout(recover, 400);
        }
      };
      // Limit decoder startup independently from the amount of time it may run.
      pending = timers.setTimeout(timeout, 1500);
      try {
        video.muted = true;
        video.playbackRate = 1 / 16;
        video.play().then(() => {
          if (kick !== attempt) return;
          if (!checkFrame) return finish();
          timers.clearTimeout(pending);
          // In a hidden WebView the decoder may start before the compositor wakes up.
          // Normally presented() stops us on the first frame, before this fallback.
          pending = timers.setTimeout(timeout, 650);
        }, finish);
      } catch { finish(); }
    }
    pending = timers.setTimeout(recover, 400);
  }

  const stopEvents = ["emptied", "error", "loadstart", "abort"];
  video.addEventListener("seeking", seeking);
  for (const event of stopEvents) video.addEventListener(event, cancel);
  return () => {
    video.removeEventListener("seeking", seeking);
    for (const event of stopEvents) video.removeEventListener(event, cancel);
    cancel();
  };
}

/** Share one media clock between the scrubber, frame stepping and the analysis timeline. */
export function mountPlaybackControls(root, controls, video) {
  const doc = root.ownerDocument;
  const original = video.controls;
  const stopWatching = watchPausedSeeks(video);
  const seek = slider(doc, "editor-seek", uiText("Перемотка видео"), 0, .01);
  const level = slider(doc, "editor-volume", uiText("Громкость"), 100, 1);
  const sound = doc.createElement("div");
  const mute = doc.createElement("button");
  sound.className = "editor-sound";
  mute.type = "button";
  mute.className = "editor-transport-button studio-icon";
  sound.append(mute, level);
  controls.append(sound);
  root.append(seek);

  /** Muting keeps the selected volume, including when the user adjusts it outside the toolbar. */
  function syncSound() {
    const silent = video.muted || video.volume === 0;
    const label = uiText(silent ? "Включить звук" : "Выключить звук");
    mute.setAttribute("aria-label", label);
    mute.replaceChildren(createStudioIcon(silent ? "muted" : "volume"));
    level.value = String(Math.round(video.volume * 100));
    level.setAttribute("aria-valuetext", level.value + "%");
  }
  syncSound();
  mute.onclick = () => {
    if (!video.volume) {
      video.volume = 1;
      video.muted = false;
    } else video.muted = !video.muted;
  };
  level.oninput = () => {
    video.volume = level.valueAsNumber / 100;
    video.muted = false;
  };
  seek.oninput = () => {
    if (Number.isFinite(video.duration)) video.currentTime = Math.min(seek.valueAsNumber, video.duration);
  };
  video.addEventListener("volumechange", syncSound);

  return {
    /** Audio-only files use the native player because the video toolbar is hidden. */
    update(timecode) {
      const native = !video.videoWidth && video.readyState >= 1;
      if (video.controls !== native) video.controls = native;
      seek.disabled = !(Number.isFinite(video.duration) && video.duration > 0);
      if (seek.disabled) return;
      if (seek.max !== String(video.duration)) seek.max = video.duration;
      seek.value = video.currentTime;
      seek.setAttribute("aria-valuetext", timecode);
    },
    /** The transport owns both sliders and removes them on unmount. */
    dispose() {
      stopWatching();
      video.removeEventListener("volumechange", syncSound);
      video.controls = original;
    },
  };
}
