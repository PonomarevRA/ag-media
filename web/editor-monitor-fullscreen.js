import {uiText} from "./i18n.js";

/** Keep background controls out of the tab order in the in-window fallback. */
function inertOutside(surface) {
  const changed = [];
  for (let node = surface; node !== surface.ownerDocument.body; node = node.parentElement) {
    for (const sibling of node.parentElement.children) {
      // Native dialogs such as the object photo can still open above the monitor.
      if (sibling === node || sibling.inert || sibling.matches("dialog")) continue;
      sibling.inert = true;
      changed.push(sibling);
    }
  }
  return () => { for (const sibling of changed) sibling.inert = false; };
}

/** Fullscreen removes the editor from flow, which can clamp its scrolling ancestors to zero. */
function rememberScroll(surface) {
  const offsets = [];
  for (let node = surface.parentElement; node; node = node.parentElement) {
    if (node.scrollTop) offsets.push([node, node.scrollTop]);
  }
  return () => {
    for (const [node, top] of offsets) node.scrollTo({top, behavior: "instant"});
  };
}

/** Enlarge the live monitor in place, so the video clock and technical controls keep their state. */
export function mountMonitorFullscreen(preview, video, button) {
  // Floating frame and object windows already live under the Analysis panel.
  const surface = preview.closest("#media-panel");
  if (!button || !surface) return;
  const document = preview.ownerDocument;
  let releaseBackground;
  let restoreScroll;
  let available = false;
  let entering = false;
  let disposed = false;

  /** Report the current browser or in-window mode on the same toolbar button. */
  function sync() {
    const mode = document.fullscreenElement === surface ? "native" : releaseBackground ? "viewport" : "";
    const wasActive = Boolean(surface.dataset.fullscreen);
    if (mode) surface.dataset.fullscreen = mode;
    else delete surface.dataset.fullscreen;
    const label = uiText(mode ? "Выйти из полноэкранного просмотра" : "Полноэкранный просмотр");
    button.setAttribute("aria-pressed", String(Boolean(mode)));
    button.setAttribute("aria-label", label);
    button.dataset.hint = label;
    if (wasActive && !mode && available) {
      button.focus({preventScroll: true});
      restoreScroll?.();
      restoreScroll = undefined;
    }
  }

  /** Release the active presentation without changing the current frame or selected layers. */
  function exit() {
    if (releaseBackground) {
      releaseBackground();
      releaseBackground = undefined;
      sync();
    } else if (document.fullscreenElement === surface) {
      document.exitFullscreen().catch(() => {});
    }
  }

  /** Request element fullscreen in the user gesture, with a fallback for embedded web views. */
  async function toggle() {
    if (surface.dataset.fullscreen) {
      exit();
      return;
    }
    if (!available || entering) return;
    restoreScroll = rememberScroll(surface);
    entering = true;
    try {
      if (document.fullscreenEnabled && surface.requestFullscreen) {
        try {
          await surface.requestFullscreen();
          if (disposed || !available) exit();
          else sync();
          return;
        } catch {}
      }
      if (!available || disposed || !surface.isConnected) return;
      releaseBackground = inertOutside(surface);
      sync();
      button.focus({preventScroll: true});
    } finally {
      entering = false;
    }
  }

  /** Handle Escape locally only when the browser isn't managing fullscreen. */
  function onKeyDown(event) {
    if (!releaseBackground || event.key !== "Escape" || event.defaultPrevented || event.isComposing
        || document.querySelector("dialog[open]")) return;
    if (document.defaultView.CSS.supports("selector(:popover-open)") && document.querySelector(":popover-open")) return;
    event.preventDefault();
    exit();
  }

  /** Keep button state in sync when the browser itself exits fullscreen. */
  function onFullscreenChange() {
    sync();
  }

  button.addEventListener("click", toggle);
  document.addEventListener("fullscreenchange", onFullscreenChange);
  document.addEventListener("keydown", onKeyDown);
  return {
    get active() { return Boolean(surface.dataset.fullscreen); },
    /** Close the monitor when the source or its workspace is cleared. */
    refresh(workspaceVisible) {
      available = workspaceVisible && !video.hidden && Boolean(video.videoWidth);
      button.hidden = !available;
      if (!available && surface.dataset.fullscreen) exit();
    },
    /** Drop document handlers and return background controls to their prior state. */
    dispose() {
      disposed = true;
      available = false;
      button.hidden = true;
      button.removeEventListener("click", toggle);
      document.removeEventListener("fullscreenchange", onFullscreenChange);
      document.removeEventListener("keydown", onKeyDown);
      exit();
      delete surface.dataset.fullscreen;
    },
  };
}
