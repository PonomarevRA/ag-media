import {uiText} from "./i18n.js";
import {observationAt, observationIndex, visibleGroups} from "./editor-observations.js";

/** Display the source timestamp separately from OCR text that may itself contain a clock. */
function stamp(ms) {
  const minutes = Math.floor(ms / 60000);
  return minutes + ":" + (ms % 60000 / 1000).toFixed(3).padStart(6, "0");
}

/** Create a keyboard-accessible action without interpreting media text as markup. */
function action(label, run, className) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  button.className = className;
  button.onclick = run;
  return button;
}

/** Share one explicit pin between the frame list, monitor, inspector and exact timeline points. */
export function mountEditorReview(find, video, select, overlay) {
  const panel = find("media-frame-details");
  const events = find("editor-events");
  const notice = find("editor-measurement-status");
  const reveal = find("editor-show-track");
  const mode = find("editor-overlay-mode");
  const picker = find("editor-mode-picker");
  const toggle = find("media-overlay-toggle");
  const contours = find("media-face-motion-toggle");
  const objects = find("media-editor-objects");
  const timeline = find("media-editor-timeline");
  let lastProjection;
  const dialog = find("editor-measurements");
  const items = dialog.querySelector("div");
  const hidden = new Set();
  let index = observationIndex(null), pin, rows = [], current = [], anchor, page;
  let baseTracks = new Map();
  let measurementRows = [];
  let previousView = "", heldMode = "technical", lastStamp = -1;
  const count = find("editor-hidden-count");

  /** Keep the current track identity when a seek lands on a frame without a measurement. */
  function status() {
    const track = index.tracks.get(pin?.trackKey);
    if (notice.hidden !== !pin?.trackKey) notice.hidden = !pin?.trackKey;
    const concealed = !track || !(hidden.has(track.key) || (track.kind !== "interface" && timeline.hasAttribute("data-ui-only")) ||
      (track.kind === "object" && !objects.checked) || (track.kind === "face" && !contours.checked));
    if (reveal.hidden !== concealed) reveal.hidden = concealed;
    if (notice.hidden) return;
    const sample = observationAt(track, video.currentTime * 1000);
    const text = sample ? uiText("Измерение") + " · " + stamp(sample.timeMs) : uiText("Нет измерения на этом кадре");
    if (notice.textContent !== text) notice.textContent = text;
  }

  /** Restore the selected row without switching on unrelated layers. */
  reveal.onclick = () => {
    if (!pin?.trackKey) return;
    if (pin.kind !== "interface" && timeline.hasAttribute("data-ui-only")) find("media-editor-ui-only").click();
    if (pin.kind === "object" && !objects.checked) objects.click();
    if (pin.kind === "face" && !contours.checked) contours.click();
    hidden.delete(pin.trackKey);
    refresh();
  };

  /** Limit the chooser to an explicit page so a long recording does not create thousands of controls. */
  function choose(points, opener) {
    if (points.length === 1) return select(points[0]);
    anchor = opener;
    items.replaceChildren();
    let cursor = 0;
    const more = action(uiText("Ещё"), appendPage, "review-more");
    items.append(more);
    /** The next set is built only on explicit request. */
    function appendPage() {
      const page = points.slice(cursor, cursor + 48);
      for (const point of page) {
        const button = action(stamp(point.timeMs) + " · " + point.label, () => {
          dialog.close();
          select(point);
        }, "review-choice");
        more.before(button);
      }
      cursor += page.length;
      more.hidden = cursor >= points.length;
    }
    appendPage();
    dialog.showModal();
  }
  dialog.addEventListener("close", () => {
    items.replaceChildren();
    if (anchor?.isConnected) anchor.focus({preventScroll: true});
    else find("media-editor-scroll").focus({preventScroll: true});
    anchor = null;
  });

  /** Display only measured marks. On a moving video the dock follows the existing compact summary. */
  function showFrame(frame) {
    if (count.hidden !== !frame?.suppressed) count.hidden = !frame?.suppressed;
    if (!count.hidden) {
      const label = uiText("Скрыто меток") + " · " + frame.suppressed;
      if (count.textContent !== label) count.textContent = label;
    }
    const points = video.paused ? frame?.observations ?? [] : [];
    const signature = points.map(p => p.sampleId).join("\n");
    if (signature !== previousView) {
      previousView = signature;
      events.replaceChildren();
      for (const point of points) {
        const button = action(point.label, () => select(point), "review-event");
        button.style.setProperty("--mark-ink", point.ink);
        button.dataset.sample = point.sampleId;
        button.title = stamp(point.timeMs) + " · " + (point.text || point.label);
        events.append(button);
      }
      events.hidden = !points.length;
    }
    if (pin && frame?.timeMs !== lastStamp) {
      lastStamp = frame?.timeMs;
      status();
    }
    for (const button of events.children) {
      const selected = String(button.dataset.sample === pin?.sampleId);
      if (button.getAttribute("aria-pressed") !== selected) button.setAttribute("aria-pressed", selected);
    }
  }

  /** Keep the mode switch in sync with the original technical-layer shortcut. */
  function refresh() {
    for (const row of rows) {
      const active = !hidden.has(row.track.key);
      row.switcher.setAttribute("aria-pressed", String(active));
      row.body.hidden = !active;
    }
    picker.hidden = !video.videoWidth || find("media-overlay-options").hidden;
    mode.value = toggle.checked ? heldMode : "original";
    picker.dataset.mode = panel.dataset.reviewMode = mode.value;
    mode.title = uiText("Слой монитора") + " · " + mode.selectedOptions[0].textContent;
    overlay.review({mode: mode.value, index, hidden, objects: objects.checked,
      uiOnly: timeline.hasAttribute("data-ui-only")});
    status();
    lastProjection = null;
    if (current.length) draw(...current);
  }
  mode.onchange = () => {
    if (mode.value !== "original") heldMode = mode.value;
    toggle.checked = mode.value !== "original";
    toggle.dispatchEvent(new Event("change", {bubbles: true}));
  };
  for (const control of [toggle, objects, contours]) control.addEventListener("change", refresh);
  for (const event of ["loadedmetadata", "emptied"]) video.addEventListener(event, refresh);
  for (const event of ["seeked", "timeupdate"]) video.addEventListener(event, status);
  new MutationObserver(refresh).observe(find("media-overlay-options"), {attributes: true, attributeFilter: ["hidden"]});
  new MutationObserver(refresh).observe(timeline, {attributes: true, attributeFilter: ["data-ui-only"]});

  /** A sticky row header can isolate a layer or open its entire list of measurements. */
  function mountRows(makeRow, before) {
    for (const row of rows) row.band.remove();
    rows = [];
    current = [];
    for (const track of measurementRows) {
      const {band, label, track: body} = makeRow("samples");
      band.dataset.kind = track.kind;
      band.toggleAttribute("data-interface-lane", track.kind === "interface");
      band.style.setProperty("--mark-ink", track.ink);
      const switcher = action("●", () => {
        if (hidden.has(track.key)) hidden.delete(track.key);
        else hidden.add(track.key);
        refresh();
      }, "review-switch");
      switcher.setAttribute("aria-label", uiText("Видимость") + " · " + track.label);
      const title = action(track.label, () => choose(track.samples, title), "review-track");
      title.title = track.label + " · " + track.samples.length;
      title.setAttribute("aria-label", title.title);
      label.append(switcher, title);
      if (before) before.before(band);
      const spans = [];
      for (const run of track.runs ?? []) {
        const bar = document.createElement("span");
        bar.className = "review-interval";
        bar.setAttribute("aria-hidden", "true");
        body.append(bar);
        spans.push({bar, ...run});
      }
      rows.push({track, band, body, switcher, spans, nodes: new Map()});
    }
    refresh();
  }

  /** Project the visible portion only and keep focused buttons alive during play and zoom. */
  function draw(offset, width, lead, scale) {
    if (!rows.length) return;
    const hit = matchMedia("(pointer: coarse)").matches ? 44 : 24;
    const key = [Math.round(offset / hit), width, lead, scale, hit, pin?.sampleId].join(":");
    if (lastProjection === key) return;
    lastProjection = key;
    for (const row of rows) {
      const {body, nodes, track} = row;
      if (body.hidden || row.band.hidden) continue;
      if (row.scale !== scale || row.lead !== lead) {
        for (const {bar, startMs, endMs} of row.spans) {
          bar.style.left = lead + startMs * scale + "px";
          bar.style.width = (endMs - startMs) * scale + "px";
        }
        row.lead = lead;
        row.scale = scale;
      }
      const keep = new Set();
      for (const {x, points} of visibleGroups(track.samples, offset, width, lead, scale, hit)) {
        const key = points[0].sampleId + ":" + points.length;
        let button = nodes.get(key);
        if (!button) {
          button = action(points.length > 1 ? String(points.length) : "", () => choose(points, button), "review-dot");
          button.title = stamp(points[0].timeMs) + " · " + track.label + (points.length > 1 ? " × " + points.length : "");
          button.setAttribute("aria-label", button.title);
          button.dataset.time = points[0].timeMs;
          nodes.set(key, button);
          body.append(button);
        }
        const selected = track.key === pin?.trackKey && points.some(p => p.sampleId === pin.sampleId);
        if (selected) button.setAttribute("aria-current", "true");
        else button.removeAttribute("aria-current");
        button.style.left = x + "px";
        keep.add(key);
      }
      for (const [key, button] of nodes) {
        if (keep.has(key) || button === document.activeElement) continue;
        button.remove();
        nodes.delete(key);
      }
    }
    current = [offset, width, lead, scale];
  }

  /** Object clips already occupy the grouped lanes. Keep their samples for picking and pinning. */
  function indexPage(faces) {
    index.tracks = new Map([...baseTracks, ...faces.tracks]);
    measurementRows = [];
    for (const track of index.tracks.values()) {
      // Keep OCR in the frame inspector and search without adding a row per string.
      if (track.kind === "interface" || track.kind === "face") measurementRows.push(track);
    }
    previousView = null;
  }

  return {
    draw, mountRows, showFrame,
    get hasRows() { return measurementRows.length > 0; },
    get hasStructure() { return Boolean(index.structure); },
    get trackCount() { return measurementRows.length; },
    /** Replace just the active face window. Observation boxes are never retained across pages. */
    setContours(next) {
      if (page === next) return false;
      page = next;
      indexPage(observationIndex(null, next, index.cuts));
      return true;
    },
    /** Release the previous report, references to controls and selection on source replacement. */
    setData(data) {
      if (!data) {
        hidden.clear();
        rows = [];
        current = [];
        pin = undefined;
        if (dialog.open) dialog.close();
      }
      index = observationIndex(data, null);
      baseTracks = index.tracks;
      if (!data) page = undefined;
      indexPage(observationIndex(null, page, index.cuts));
      refresh();
    },
    /** Reveal the exact source mark in the dock and on the axis, independently from playback. */
    setPin(target) {
      pin = target;
      if (current.length) draw(...current);
      status();
      if (pin?.sampleId && (pin.kind === "interface" || !timeline.hasAttribute("data-ui-only"))) {
        const row = rows.find(item => item.track.key === pin.trackKey);
        const scroll = find("media-editor-scroll");
        const top = row?.band.offsetTop;
        const rulerHeight = scroll.querySelector(".editor-band-ruler")?.offsetHeight ?? 0;
        if (row && top < scroll.scrollTop + rulerHeight) scroll.scrollTop = top - rulerHeight;
        else if (row && !row.band.hidden && top + row.band.offsetHeight > scroll.scrollTop + scroll.clientHeight) {
          scroll.scrollTop = row.band.offsetTop + row.band.offsetHeight - scroll.clientHeight;
        }
      }
    },
    /** Selecting an object interval also pins the exact representative measurement. */
    selectObject(id, stamp) {
      const track = index.tracks.get("object/" + id);
      const point = observationAt(track, stamp) ?? track?.samples[0];
      return point && select(point);
    },
    pick(points, trigger) { choose(points, trigger); },
  };
}
