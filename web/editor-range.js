import {uiText} from "./i18n.js";

const controls = new WeakMap();

/** Parse seconds, m:ss or h:mm:ss as integer milliseconds. Reject ambiguous overflow. */
export function parseReviewTime(value, durationMs) {
  const match = /^(?:(?:(\d+):)?(\d+):)?(\d+)(?:[.,](\d{1,3}))?$/u.exec(value.trim());
  if (!match) return null;
  const [, hours, minutes, seconds, fraction = ""] = match;
  if (hours && (minutes.length !== 2 || Number(minutes) >= 60)) return null;
  if (minutes && (seconds.length !== 2 || Number(seconds) >= 60)) return null;
  const total = (Number(hours || 0) * 3600 + Number(minutes || 0) * 60 + Number(seconds)) * 1000
    + Number(fraction.padEnd(3, "0"));
  return Number.isSafeInteger(total) && total <= durationMs ? total : null;
}

/** Use cumulative minutes so the display still round-trips beyond one hour. */
export function reviewTime(ms) {
  return String(Math.floor(ms / 60000)).padStart(2, "0") + ":"
    + String(Math.floor(ms / 1000) % 60).padStart(2, "0") + "." + String(ms % 1000).padStart(3, "0");
}

/** Leave the opposite mark intact unless the new mark would invert the interval. */
export function setReviewMark(previous, side, ms, durationMs) {
  if (side === "in" && ms >= 0 && ms < durationMs) {
    return {startMs: ms, endMs: previous?.endMs > ms ? previous.endMs : durationMs};
  }
  if (side === "out" && ms > 0 && ms <= durationMs) {
    return {startMs: previous?.startMs < ms ? previous.startMs : 0, endMs: ms};
  }
  return previous;
}

/** A review range is local to one player. It is never a trim or an export instruction. */
export function reviewRange(video) {
  return controls.get(video)?.selection;
}

/** Suggest the matching cue without replacing a user's range until confirmation. */
export function openCueRange(video, startMs, endMs) {
  const limit = Math.round(video.duration * 1000);
  if (startMs >= 0 && startMs < limit && endMs > startMs) {
    controls.get(video)?.open({startMs, endMs: Math.min(endMs, limit)});
  }
}

/** Receive only unmodified transport keys already scoped by the studio shortcut guard. */
export function rangeShortcut(video, event) {
  const controller = controls.get(video);
  if (!controller || !["KeyI", "KeyO", "Slash"].includes(event.code)) return false;
  if (!event.repeat) controller.command(event.code, event.shiftKey);
  return true;
}

/** Stop or loop only an explicitly requested preview. Normal play remains unbounded. */
function previewController(video) {
  let preview;
  let frame;

  /** Release just the range constraint when playback continues outside it. */
  function stop() {
    preview = null;
    cancelAnimationFrame(frame);
    frame = undefined;
  }

  /** A rejected play request from a previous interval must not cancel a newer one. */
  function resume() {
    const request = preview;
    video.play().catch(() => {
      if (preview === request) stop();
    });
  }

  /** Check the boundary during playback and on the last frame of a short source. */
  function check() {
    if (!preview || video.seeking) return;
    const {startMs, endMs, repeat} = preview;
    if (video.currentTime * 1000 >= endMs || video.ended) {
      if (!repeat) {
        stop();
        video.pause();
        video.currentTime = endMs / 1000;
        return;
      }
      video.currentTime = startMs / 1000;
      if (video.paused) resume();
    }
  }

  /** Check short ranges more often than the browser's timeupdate cadence. */
  function tick() {
    check();
    if (preview) frame = requestAnimationFrame(tick);
  }

  /** A manual seek out of the fragment releases the loop without overriding the new target. */
  function onSeek() {
    const ms = Math.round(video.currentTime * 1000);
    if (preview && (ms < preview.startMs || ms >= preview.endMs)) stop();
  }

  /** At EOF the ended handler decides whether to restart. */
  function onPause() {
    if (video.paused && !video.ended) stop();
  }

  const events = {pause: onPause, seeking: onSeek, ended: check, timeupdate: check, error: stop};
  for (const [name, callback] of Object.entries(events)) video.addEventListener(name, callback);
  return {
    start(region, repeat) {
      stop();
      preview = {...region, repeat};
      video.currentTime = region.startMs / 1000;
      resume();
      tick();
    },
    stop,
    dispose() {
      stop();
      for (const [name, callback] of Object.entries(events)) video.removeEventListener(name, callback);
    },
  };
}

/** Bind a clock dialog and the ruler to the same source-scoped interval. */
export function mountReviewRange(video, clock, seek) {
  const get = id => video.ownerDocument.getElementById(id);
  const dialog = get("review-range");
  const stamp = get("range-time");
  const start = get("range-in");
  const end = get("range-out");
  const repeat = get("range-repeat");
  const error = get("range-error");
  const preview = previewController(video);
  const duration = () => Math.round(video.duration * 1000);
  const now = () => Math.round(video.currentTime * 1000);
  const state = {selection: null, command, open};
  controls.set(video, state);

  /** Update both scales only when the boundary pair changes. */
  function commit(region) {
    preview.stop();
    state.selection = region;
    clock.toggleAttribute("data-selected", Boolean(region));
    const label = uiText("Переход и фрагмент");
    clock.title = region ? label + " · " + reviewTime(region.startMs) + " – " + reviewTime(region.endMs) : label;
    clock.setAttribute("aria-label", clock.textContent + " · " + clock.title);
    seek.style.setProperty("--range-start", region ? (100 * region.startMs / duration()) + "%" : "0%");
    seek.style.setProperty("--range-end", region ? (100 * region.endMs / duration()) + "%" : "0%");
    video.dispatchEvent(new Event("reviewrangechange"));
  }

  /** Opening the dialog pauses, but cancelling never changes either boundary. */
  function open(region = state.selection) {
    if (!Number.isFinite(video.duration) || !duration()) return;
    preview.stop();
    video.pause();
    stamp.value = reviewTime(now());
    start.value = reviewTime(region?.startMs ?? 0);
    end.value = reviewTime(region?.endMs ?? duration());
    repeat.checked = false;
    error.textContent = "";
    dialog.showModal();
    stamp.select();
  }

  /** I/O mark the interval, Shift revisits a boundary or repeats the preview. */
  function command(code, shift) {
    const region = state.selection;
    if (code === "Slash") {
      if (region) preview.start(region, shift);
      else open();
      return;
    }
    const isIn = code === "KeyI";
    if (shift) {
      if (!region) return;
      preview.stop();
      video.pause();
      video.currentTime = (isIn ? region.startMs : region.endMs) / 1000;
      return;
    }
    commit(setReviewMark(region, isIn ? "in" : "out", now(), duration()));
  }

  /** Keep the draft open and return focus to the invalid value. */
  function invalid(input) {
    error.textContent = uiText("Укажите время от 00:00 до") + " " + reviewTime(duration());
    input.focus();
  }

  /** Validate both fields before replacing the current range. */
  function apply(play) {
    const startMs = parseReviewTime(start.value, duration());
    const endMs = parseReviewTime(end.value, duration());
    if (startMs === null) return invalid(start);
    if (endMs === null) return invalid(end);
    if (endMs <= startMs) {
      error.textContent = uiText("Конец должен быть позже начала.");
      end.focus();
      return;
    }
    commit({startMs, endMs});
    dialog.close();
    if (play) preview.start(state.selection, repeat.checked);
  }

  /** Clear the draft and selection together when a video is replaced. */
  function reset() {
    if (dialog.open) dialog.close();
    commit(null);
  }

  clock.onclick = () => open();
  get("range-close").onclick = () => dialog.close();
  get("range-clear").onclick = reset;
  dialog.oninput = () => { error.textContent = ""; };
  get("range-start").onclick = () => { start.value = reviewTime(now()); error.textContent = ""; };
  get("range-end").onclick = () => { end.value = reviewTime(now()); error.textContent = ""; };
  get("range-apply").onclick = () => apply(false);
  get("range-edit").onsubmit = event => {
    event.preventDefault();
    apply(true);
  };
  get("range-jump").onsubmit = event => {
    event.preventDefault();
    const ms = parseReviewTime(stamp.value, duration());
    if (ms === null) return invalid(stamp);
    video.currentTime = ms / 1000;
    dialog.close();
  };
  video.addEventListener("emptied", reset);
  video.addEventListener("loadstart", reset);
  commit(null);
  return {dispose() {
    reset();
    controls.delete(video);
    preview.dispose();
    video.removeEventListener("emptied", reset);
    video.removeEventListener("loadstart", reset);
    for (const id of ["range-close", "range-clear", "range-start", "range-end", "range-apply"]) get(id).onclick = null;
    dialog.oninput = get("range-edit").onsubmit = get("range-jump").onsubmit = null;
  }};
}
