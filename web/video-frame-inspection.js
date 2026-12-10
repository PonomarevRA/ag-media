import {uiText} from "./i18n.js";
import {mountEditorWindow} from "./editor-object-window.js";
import {effectiveSpeaker} from "./speaker-label.js";
import {rhythmLabel, sceneMotionLabel} from "./video-frame-details.js";
import {paintRhythmDetails} from "./video-overlay.js";
import {uiComponentLabel} from "./video-ui-components.js";

/** Outline the people that contributed to the count on the measured source frame. */
function drawCountedPeople(context, width, height, people) {
  context.save();
  context.strokeStyle = "#69e0d9";
  context.lineWidth = 1.5;
  for (const person of people ?? []) {
    if (!Array.isArray(person?.box) || person.box.length !== 4 || !person.box.every(Number.isFinite)) continue;
    const [x, y, w, h] = person.box;
    context.strokeRect(x * width, y * height, w * width, h * height);
  }
  context.restore();
}

/** Resolve multiple visible marks into explicit choices, with a pinned annotated frame. */
export function mountFrameInspection(find, video, {paint, openObject, openProfile, getSourceDigest = () => null, countDepthSamples = () => null}) {
  const prefix = "media-frame-inspection";
  const panel = find(prefix);
  const heading = find(prefix + "-title");
  const time = find(prefix + "-time");
  const canvas = find(prefix + "-image");
  const items = find(prefix + "-items");
  const depth = find(prefix + "-depth");
  const depthStatus = find(prefix + "-depth-status");
  const background = find(prefix + "-background");
  const backgroundActions = find(prefix + "-background-actions");
  const backgroundToggle = find(prefix + "-background-toggle");
  const backgroundNote = find(prefix + "-background-note");
  const detail = mountEditorWindow(find, {prefix, panel, heading, onClose: () => close(true)});
  let opener;
  let pending;
  let backgroundRequest;

  /** Cancel stale source lookups before another plan or source is opened. */
  function clearBackground() {
    backgroundRequest?.abort();
    backgroundRequest = undefined;
    background.hidden = backgroundActions.hidden = true;
    background.removeAttribute("src");
    backgroundToggle.setAttribute("aria-pressed", "false");
    backgroundToggle.onclick = null;
    backgroundNote.textContent = "";
  }

  /** Offer the stored plate when its exact source and timecode match this plan. */
  async function loadBackground(timeMs) {
    const source = getSourceDigest();
    if (!/^[a-f0-9]{64}$/.test(source ?? "")) return;
    const controller = backgroundRequest = new AbortController();
    try {
      const query = new URLSearchParams({source, at_ms: Math.round(timeMs)});
      const response = await fetch("/api/shot-background?" + query, {signal: controller.signal});
      if (!response.ok) return;
      const result = (await response.json()).background;
      if (!result || controller.signal.aborted || getSourceDigest() !== source) return;
      backgroundActions.hidden = false;
      backgroundNote.textContent = result.kind === "approximate" ? uiText("Приблизительно восстановленный фон")
        : result.kind === "source-frame" ? uiText("Кадр из исходника") : "";
      backgroundToggle.onclick = () => {
        const show = background.hidden;
        if (show && !background.getAttribute("src")) background.src = result.imageUrl;
        background.hidden = !show;
        canvas.hidden = show || canvas.width <= 1;
        backgroundToggle.setAttribute("aria-pressed", String(show));
      };
      background.onerror = () => {
        if (controller.signal.aborted) return;
        background.hidden = true;
        canvas.hidden = canvas.width <= 1;
        backgroundToggle.setAttribute("aria-pressed", "false");
        background.removeAttribute("src");
        backgroundNote.textContent = uiText("Очищенный фон недоступен.");
      };
    } catch (error) {
      if (!controller.signal.aborted) backgroundActions.hidden = true;
    }
  }

  /** Release the sampled image and return to the originating frame row. */
  function close(restoreFocus = false) {
    detail.clear();
    clearBackground();
    pending = undefined;
    canvas.width = canvas.height = 1;
    if (restoreFocus && opener?.isConnected) opener.focus({preventScroll: true});
    opener = undefined;
  }

  /** Keep playback paused on the source timestamp whose technical marks are shown. */
  function capture() {
    if (!pending || video.seeking || video.readyState < 2 || !video.videoWidth) return;
    if (Math.abs(video.currentTime * 1000 - pending.timeMs) >= 30) return;
    const scale = Math.min(1, 960 / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    const context = canvas.getContext("2d");
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    paint(context, canvas.width, canvas.height, pending.timeMs);
    if (pending.people) drawCountedPeople(context, canvas.width, canvas.height, pending.people);
    if (pending.rhythms) paintRhythmDetails(context, pending.rhythms, canvas.width, canvas.height);
    canvas.hidden = !background.hidden;
    pending = undefined;
  }

  /** Display one measured entity directly, or open the frame window with all choices. */
  function open(kind, label, frame, trigger) {
    // Count outlines belong to the actual sample, even when the live cursor is on a nearby frame.
    const measuredPeople = kind === "body-count" ? frame.personSample : undefined;
    if (measuredPeople && measuredPeople.timeMs !== frame.timeMs) {
      frame = {...frame, timeMs: measuredPeople.timeMs, faces: []};
    }
    const measurementMs = kind === "rhythm" ? frame.rhythmTimeMs
      : kind === "object-motion" ? frame.geometryTimeMs : undefined;
    if (Number.isFinite(measurementMs)) frame = {...frame, timeMs: measurementMs};
    const choices = frameChoices(kind, frame, openObject, openProfile);
    if (choices.length === 1 && choices[0].action && kind !== "speech") {
      choices[0].action(trigger);
      return;
    }
    opener = trigger;
    clearBackground();
    heading.textContent = label;
    detail.setLabel(label);
    const seconds = frame.timeMs / 1000;
    const clock = `${Math.floor(seconds / 60)}:${(seconds % 60).toFixed(2).padStart(5, "0")}`;
    time.textContent = uiText`Кадр ${clock}`;
    const rows = choices.map(({text, action}) => {
      const node = document.createElement(action ? "button" : "p");
      node.textContent = text;
      if (action) {
        node.type = "button";
        node.onclick = () => action(node);
      }
      return node;
    });
    items.replaceChildren(...rows);
    depth.hidden = kind !== "shot";
    if (!depth.hidden) {
      const count = countDepthSamples(Math.round(frame.timeMs));
      depthStatus.textContent = count === null
        ? uiText("Замеры глубины недоступны") : uiText`Замеры глубины · ${count}`;
    }
    canvas.hidden = true;
    canvas.width = canvas.height = 1;
    pending = {timeMs: frame.timeMs, people: measuredPeople?.people,
      rhythms: kind === "rhythm" ? frame.rhythms : undefined};
    video.pause();
    if (Math.abs(video.currentTime - seconds) >= .008) video.currentTime = seconds;
    capture();
    detail.show();
    if (kind === "shot") loadBackground(frame.timeMs);
  }

  for (const event of ["seeked", "loadeddata"]) video.addEventListener(event, capture);
  return {open, reset: close};
}

/** Dispatch the exact marks already drawn in the monitor; text remains plain DOM text. */
function frameChoices(kind, frame, openObject, openProfile) {
  if (kind === "refinement") {
    return (frame.refinedTracks ?? []).map(track => {
      const name = track.kind === "head" ? uiText`Лицо ${track.label}`
        : track.kind === "person" ? uiText`Фигура ${track.label}` : track.label;
      const proof = track.ocrVerification;
      if (!proof?.confirmedAtMs?.length) return {text: name};
      const at = (track.readingMs / 1000).toFixed(2);
      return {text: name + " · " + uiText`прочитано на ${at} с · подтверждений: ${proof.confirmedAtMs.length}`};
    });
  }
  if (kind === "rhythm") {
    const patterns = (frame.rhythms ?? []).map((pattern, index) => ({
      text: rhythmLabel(pattern, index) + (Number.isFinite(pattern.matchScore)
        ? " · " + uiText`сходство фрагментов ${Math.round(pattern.matchScore * 100)}%` : ""),
    }));
    return [...patterns, {text: uiText("Точки отмечают центры похожих фрагментов, расположенных с близким шагом.")}];
  }
  if (kind === "object-motion") {
    return (frame.objectMotion ?? []).slice(0, 3).map(row => ({text: sceneMotionLabel(row)}));
  }
  if (kind === "object" || kind === "interface") {
    return ((kind === "object" ? frame.objects : frame.panels) ?? []).flatMap(row => {
      if (row.panelType !== "graphic-ui") {
        return [{text: uiComponentLabel(row), action: trigger => openObject(row, kind, frame, trigger)}];
      }
      return (row.elements ?? []).map(item => ({
        text: uiComponentLabel(item),
        action: trigger => openObject({...item, timeMs: row.timeMs}, kind, frame, trigger),
      }));
    });
  }
  if (kind === "face" || kind === "body" || kind === "body-count") {
    return characterChoices(kind, frame, openProfile);
  }
  if (kind === "speech" && frame.phrase) {
    const speaker = effectiveSpeaker(frame.phrase);
    return [{text: frame.phrase.text}, ...(speaker ? [{
      text: frame.speechLabel, action: trigger => openProfile(speaker, trigger),
    }] : [])];
  }
  if (kind === "shot") return [{text: uiText`План ${frame.shot}`}];
  if (kind === "change") return [{text: uiText`Зон изменений: ${frame.changes?.length ?? 0}`}];
  if (kind === "graphic") return [{text: uiText`Возможных вставок: ${frame.graphics?.length ?? 0}`},
    {text: uiText("Рамки построены по устойчивым изменениям изображения.")}];
  return (frame.text ?? []).filter(row => row.text).map(row => ({text: row.text}));
}

/** Associate figures only with face IDs measured on the exact displayed frame. */
function characterChoices(kind, frame, openProfile) {
  const faces = new Map((frame.faces ?? []).map(hit => [hit[0], hit[6] ?? hit[0]]));
  const choices = [], presented = new Set();
  if (kind === "body-count") choices.push({text: uiText`Оценка числа людей: ${frame.personCount}`});
  const tracks = kind === "body"
    ? [...(frame.marks ?? [])].filter(([, mark]) => mark.box).map(([track]) => track)
    : faces.keys();
  for (const track of tracks) {
    const faceId = faces.get(track);
    if (faceId === undefined) {
      choices.push({text: uiText`Трек ${track}`});
    } else if (!presented.has(faceId)) {
      presented.add(faceId);
      choices.push({text: uiText`Лицо ${faceId}`, action: trigger => openProfile({faceId}, trigger)});
    }
  }
  return choices;
}
