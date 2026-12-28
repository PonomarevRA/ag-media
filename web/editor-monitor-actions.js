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
    button.addEventListener("click", toggle);
    details.addEventListener("toggle", syncDisclosure);
    details.dataset.toolbarDisclosure = "true";
    observer.observe(details, {attributes: true, attributeFilter: ["hidden"]});
  }
  syncDisclosure();
  return {
    /** Restore owned nodes so remounting cannot lose their handlers, fields or source state. */
    dispose() {
      observer.disconnect();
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
