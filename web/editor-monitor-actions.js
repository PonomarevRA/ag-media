/** Keep the native disclosure usable without resizing the picture or persisting a panel height. */
function mountContourPanel(button, panel) {
  if (!panel?.showPopover || !("popoverTargetElement" in button)) return;
  const view = panel.ownerDocument.defaultView;
  const transport = button.closest(".editor-transport");
  const rail = panel.ownerDocument.getElementById("media-frame-details");
  panel.popover = "auto";
  button.popoverTargetElement = panel;

  /** Prefer the timeline. In fullscreen the technical rail can host the settings beside the picture. */
  function place() {
    const bar = transport.getBoundingClientRect();
    const side = rail?.getBoundingClientRect();
    const below = view.innerHeight - bar.bottom - 12;
    const railTop = Math.max(0, side?.top ?? 0);
    const visibleRail = Math.min(side?.bottom ?? 0, view.innerHeight) - railTop;
    // The same rail moves below the picture in a narrow window. Keep playback visible there too.
    if (below < 180 && side?.width >= 160 && visibleRail >= 120 && side.bottom <= bar.top + 1) {
      position(side.left, railTop, side.width, visibleRail);
      return;
    }
    const width = Math.min(424, view.innerWidth - 16);
    const left = Math.max(8, Math.min(view.innerWidth - width - 8, button.getBoundingClientRect().right - width));
    const above = below < 180 && bar.top > below;
    const top = above ? 8 : Math.max(8, bar.bottom + 4);
    const bottom = above ? Math.min(view.innerHeight - 8, bar.top - 4) : view.innerHeight - 8;
    position(left, top, width, Math.max(96, bottom - top));
  }

  /** Keep settings scrollable in their own rectangle even as status and result controls appear. */
  function position(left, top, width, height) {
    panel.style.setProperty("--contour-width", width + "px");
    panel.style.setProperty("--contour-left", left + "px");
    panel.style.setProperty("--contour-height", height + "px");
    panel.style.setProperty("--contour-top", top + "px");
  }

  const resize = new view.ResizeObserver(place);
  /** Observe layout only while visible. Native outside clicks and Escape also close the disclosure. */
  function stop() {
    resize.disconnect();
    view.removeEventListener("resize", place);
    view.removeEventListener("scroll", place, true);
  }

  /** The popover owns user gestures. The face reader can independently request an error or retry panel. */
  function beforeToggle(event) {
    panel.open = event.newState === "open";
    if (!panel.open) return stop();
    place();
    resize.observe(transport);
    if (rail) resize.observe(rail);
    view.addEventListener("resize", place);
    view.addEventListener("scroll", place, true);
  }
  /** Native toggle runs after the beforetoggle transition, including for asynchronous reader errors. */
  function syncPopover() {
    const visible = panel.matches(":popover-open");
    if (panel.hidden || !panel.open) {
      if (visible) panel.hidePopover();
    } else if (!visible && panel.isConnected && transport.getClientRects().length) {
      panel.showPopover();
    }
  }
  panel.addEventListener("toggle", syncPopover);
  panel.addEventListener("beforetoggle", beforeToggle);
  return {
    /** Release the invoker and restore ordinary details behavior on editor teardown. */
    dispose() {
      panel.removeEventListener("toggle", syncPopover);
      if (panel.matches(":popover-open")) panel.hidePopover();
      panel.removeEventListener("beforetoggle", beforeToggle);
      stop();
      button.popoverTargetElement = null;
      panel.removeAttribute("popover");
      for (const key of ["--contour-width", "--contour-left", "--contour-height", "--contour-top"]) {
        panel.style.removeProperty(key);
      }
    },
  };
}

/** Reuse the existing overlay, export and independent mask disclosures in one monitor action row. */
export function mountMonitorActions(document, controls) {
  const overlay = document.getElementById("media-overlay-options");
  const download = document.getElementById("media-video-export");
  const disclosures = [];
  for (const [id, panel] of [
    ["editor-clothing-toggle", "media-clothing-export"],
    ["editor-face-motion-toggle", "media-face-motion"],
  ]) {
    const button = document.getElementById(id);
    const details = document.getElementById(panel);
    if (!button || !details) continue;
    const toggle = () => { if (!details.hidden) details.open = !details.open; };
    disclosures.push({button, details, toggle});
  }
  const positions = [];
  for (const node of [overlay, download, ...disclosures.map(item => item.button)]) {
    if (!node) continue;
    positions.push({node, parent: node.parentNode, next: node.nextSibling});
    controls.append(node);
  }
  const contour = disclosures.find(item => item.details.id === "media-face-motion");
  const floating = contour && mountContourPanel(contour.button, contour.details);
  const label = overlay?.querySelector("label");
  const restoreHint = () => label?.removeAttribute("data-hint-dismissed");
  label?.addEventListener("focusin", restoreHint);

  /** Each native details element owns its form and readiness, including when the other is absent. */
  function syncDisclosure() {
    for (const {button, details} of disclosures) {
      button.hidden = details.hidden;
      button.setAttribute("aria-expanded", String(!details.hidden && details.open));
    }
  }
  const observer = new document.defaultView.MutationObserver(syncDisclosure);
  for (const {button, details, toggle} of disclosures) {
    if (!floating || details !== contour.details) button.addEventListener("click", toggle);
    details.addEventListener("toggle", syncDisclosure);
    details.dataset.toolbarDisclosure = "true";
    observer.observe(details, {attributes: true, attributeFilter: ["hidden", "open"]});
  }
  syncDisclosure();
  return {
    /** Restore owned nodes so remounting cannot lose their handlers, fields or source state. */
    dispose() {
      observer.disconnect();
      floating?.dispose();
      label?.removeEventListener("focusin", restoreHint);
      for (const {button, details, toggle} of disclosures) {
        button.removeEventListener("click", toggle);
        details.removeEventListener("toggle", syncDisclosure);
        delete details.dataset.toolbarDisclosure;
      }
      // Restore the last moved sibling first; an earlier node may use it as its insertion anchor.
      for (let index = positions.length - 1; index >= 0; index--) {
        const {node, parent, next} = positions[index];
        if (parent) parent.insertBefore(node, next?.parentNode === parent ? next : null);
      }
    },
  };
}
