import {uiText} from "./i18n.js";
import {faceMotionLabel} from "./face-motion-overlay.js";
import {attachStudioIcon} from "./studio-icons.js";
import {FRAME_COLORS, SURFACE_LABELS} from "./video-overlay.js";
import {uiComponentLabel} from "./video-ui-components.js";
import {reviewTimecode} from "./analysis-review-model.js";
import {motionEvidenceData} from "./scene-geometry-tool.js";

/** Describe the front/behind estimates for a sample in the monitor or timeline inspector. */
export function depthPairLabels(pairs, includeValues = false) {
  if (!Array.isArray(pairs)) return [];
  const label = mark => mark?.label || (mark?.kind === "face" ? "Лицо" : "");
  const labels = [];
  for (const pair of pairs) {
    const front = label(pair?.front);
    const behind = label(pair?.behind);
    if (!front || !behind) continue;
    const order = uiText`${uiText(front)} перед ${uiText(behind)}`;
    const depths = [pair.front.depth, pair.behind.depth];
    labels.push(includeValues && depths.every(Number.isFinite)
      ? `${order} · ${depths.map(value => value.toFixed(2)).join(" / ")}` : order);
  }
  return labels;
}

/** Explain the observed transform in image coordinates, with no claim about physical camera motion. */
export function cameraMotionLabel(motion) {
  if (motion?.status !== "ok" || ![motion.rollDeg, motion.shiftX, motion.shiftY].every(Number.isFinite)) return "";
  const roll = Math.abs(motion.rollDeg).toFixed(1);
  let label = uiText`Наклон кадра ${roll}°`;
  if (Number(roll) > 0) {
    label += " " + uiText(motion.rollDeg > 0 ? "по часовой стрелке" : "против часовой стрелки");
  }
  if (Math.hypot(motion.shiftX, motion.shiftY) >= .005) {
    const directions = ["→", "↘", "↓", "↙", "←", "↖", "↑", "↗"];
    const octant = Math.round(Math.atan2(motion.shiftY, motion.shiftX) / (Math.PI / 4));
    label += " · " + uiText`Сдвиг кадра ${directions[(octant + 8) % 8]}`;
  }
  if (Number.isInteger(motion.support) && motion.support > 0) {
    label += " · " + uiText`Опорные точки: ${motion.support}`;
  }
  return label;
}

/** Describe the numbered group with the observations that established its rhythm. */
export function rhythmLabel(pattern, index) {
  const count = pattern.points?.length ?? 0;
  const step = Math.round(pattern.stepPx);
  const angle = Math.abs(pattern.angleDeg);
  const direction = uiText(angle <= 15 ? "Горизонтальный ряд" : angle >= 75 ? "Вертикальный ряд" : "Наклонный ряд");
  return uiText`#${index + 1} · ${direction} · повторов: ${count} · шаг ${step} px`;
}

const SCENE_DIRECTIONS = {
  "toward-convergence": "К точке схода",
  "away-from-convergence": "От точки схода",
  "across-corridor": "Поперёк направления схода",
  "across-verticals": "Поперёк вертикалей сцены",
  oblique: "Под углом к направлению схода",
  "screen-plane": "Смещение в плоскости кадра",
};

/** Keep the image-space arrow distinct from a supported scene-relative direction. */
export function sceneMotionLabel(row) {
  const label = row.kind === "person" ? uiText`Фигура ${row.label}` : uiText(row.label);
  return label + " · " + uiText(SCENE_DIRECTIONS[row.direction] ?? SCENE_DIRECTIONS["screen-plane"]);
}

const rows = [
  ["shot", "film", "План"],
  ["speech", "mic", "Речь"],
  ["face", "face", "Лица"],
  ["body", "person", "Фигуры"],
  ["body-count", "person", "Люди (оценка)"],
  ["interface", "ocr", "Интерфейс"],
  ["change", "frame-changes", "Зоны изменений"],
  ["graphic", "frame-changes", "Возможные графические вставки"],
  ["object", "cube", "Предметы"],
  ["text", "ocr", "Текст"],
  ["edges", "frame-edges", "Грани"],
  ["surfaces", "frame-edges", "Возможные поверхности"],
  ["guide-links", "frame-perspective", "Соединённые грани"],
  ["perspective", "frame-perspective", "Точки схода"],
  ["perspective-families", "frame-perspective", "Семейства направлений"],
  ["perspective-confirmations", "frame-perspective", "Подтверждено соседним кадром"],
  ["corners", "frame-perspective", "Углы"],
  ["blocks", "ocr", "Блоки"],
  ["rhythm", "frame-rhythm", "Ритмы в кадре"],
  ["object-motion", "frame-perspective", "Движение в сцене"],
  ["refinement", "history", "Уточнённые треки"],
];

/** Summarize only the marks the monitor drew at this timestamp. */
export function frameDetailValues(frame) {
  const bodies = [...frame.marks.values()].filter(mark => mark.box).length;
  const surfaces = Array.isArray(frame.surfaces) ? frame.surfaces : [];
  const surfaceNames = new Set(surfaces.map(surface => SURFACE_LABELS[surface?.kind]).filter(Boolean));
  return {
    shot: Number.isInteger(frame.shot) ? String(frame.shot) : "",
    speech: frame.phrase ? [frame.speechLabel, frame.phrase.text].filter(Boolean).join(" · ") : "",
    face: frame.faces.length || "",
    body: bodies || "",
    "body-count": frame.personCount ?? "",
    interface: frame.panels?.map(panel => panel.panelType === "graphic-ui"
      ? uiText`Компоненты интерфейса: ${panel.elements.length}` : uiComponentLabel(panel)).join(" · ") ?? "",
    change: frame.changes?.length || "",
    graphic: frame.graphics?.length || "",
    object: frame.objects?.map(item => uiText(item.label ?? "")).filter(Boolean).join(" · ") ?? "",
    text: frame.text?.map(item => item.text).filter(Boolean).join(" · ") ?? "",
    edges: frame.edgeCount || "",
    surfaces: [...surfaceNames].map(name => uiText(name)).join(" · "),
    "guide-links": frame.guideCount || "",
    perspective: frame.perspectiveCount || "",
    "perspective-families": frame.familyCount || "",
    "perspective-confirmations": frame.perspectiveConfirmations || "",
    corners: frame.cornerCount || "",
    blocks: frame.blockCount || "",
    rhythm: frame.rhythmCount || "",
    "object-motion": frame.objectMotion?.length || "",
    refinement: frame.refinedTrackCount || "",
  };
}

/** Keep DOM writes limited to clock ticks and changed values during playback. */
export function mountFrameDetails(panel, inspect) {
  const workbench = panel.closest(".editor-workbench");
  for (const [kind, color] of Object.entries(FRAME_COLORS)) {
    workbench.style.setProperty("--frame-" + kind, color);
  }
  const time = panel.querySelector("[data-frame-time]");
  const empty = panel.querySelector("[data-frame-empty]");
  const depth = panel.querySelector("[data-frame-depth]");
  const contours = panel.querySelector("[data-frame-face-motion]");
  const camera = panel.querySelector("[data-frame-camera-motion]");
  const list = panel.querySelector("dl");
  const items = new Map();
  let currentFrame;
  for (const [kind, iconName, caption] of rows) {
    const row = document.createElement("div");
    row.dataset.frameKind = kind;
    const label = document.createElement("dt");
    label.dataset.agWidth = "content";
    label.dataset.agWidthMinEm = "3";
    const icon = document.createElement("span");
    icon.dataset.icon = iconName;
    attachStudioIcon(icon);
    const name = document.createElement("span");
    name.className = "frame-detail-caption";
    name.textContent = uiText(caption);
    label.append(icon, name);
    const cell = document.createElement("dd");
    cell.dataset.agWidth = "content";
    cell.dataset.agWidthMinEm = "2";
    const value = document.createElement("button");
    value.type = "button";
    value.className = "frame-detail-button";
    value.setAttribute("aria-haspopup", "dialog");
    value.onclick = () => currentFrame && inspect(kind, uiText(caption), currentFrame, value);
    label.onclick = () => value.click();
    cell.append(value);
    row.append(label, cell);
    list.append(row);
    items.set(kind, {row, value, caption: uiText(caption)});
  }
  let lastSecond = -1;
  let lastDepthPairs;
  let lastContours;
  let lastCameraMotion;

  /** Show the current paint result, or hide the panel with the overlay. */
  return function update(frame) {
    currentFrame = frame;
    const hidePanel = frame === null;
    if (panel.hidden !== hidePanel) panel.hidden = hidePanel;
    if (contours && lastContours !== frame?.faceMotion) {
      lastContours = frame?.faceMotion;
      contours.textContent = faceMotionLabel(lastContours);
      contours.hidden = !contours.textContent;
    }
    if (!frame) return;

    const seconds = Math.floor(frame.timeMs / 1000);
    if (lastSecond !== seconds) {
      const minutes = String(Math.floor(seconds / 60)).padStart(2, "0");
      time.textContent = minutes + ":" + String(seconds % 60).padStart(2, "0");
      lastSecond = seconds;
    }

    const values = frameDetailValues(frame);
    let hasDetails = false;
    for (const [kind, {row, value, caption}] of items) {
      const copy = String(values[kind]);
      const hideRow = copy === "";
      hasDetails ||= !hideRow;
      if (row.hidden !== hideRow) {
        // While playing, a focused row can disappear before the next keyboard action.
        if (hideRow && row.contains(panel.ownerDocument.activeElement)) panel.focus({preventScroll: true});
        row.hidden = hideRow;
      }
      if (kind === "speech") {
        const confirmed = String(frame.speakingFaces.length > 0);
        if (row.dataset.confirmed !== confirmed) row.dataset.confirmed = confirmed;
      }
      if (value.textContent === copy) continue;
      value.textContent = copy;
      value.title = copy;
      value.setAttribute("aria-label", caption + " · " + copy);
    }
    if (depth && lastDepthPairs !== frame.depthPairs) {
      lastDepthPairs = frame.depthPairs;
      const pairs = depthPairLabels(frame.depthPairs).slice(0, 3);
      depth.textContent = pairs.join(" · ");
      if (depth.textContent && Number.isFinite(frame.objectTimeMs)) {
        depth.textContent += " · " + uiText`Кадр ${(frame.objectTimeMs / 1000).toFixed(2)}`;
      }
      depth.hidden = !pairs.length;
    }
    if (camera && lastCameraMotion !== frame.cameraMotion) {
      lastCameraMotion = frame.cameraMotion;
      camera.textContent = cameraMotionLabel(frame.cameraMotion);
      camera.hidden = !camera.textContent;
    }
    hasDetails ||= Boolean((depth && !depth.hidden) || (camera && !camera.hidden) || (contours && !contours.hidden));
    if (empty.hidden !== hasDetails) empty.hidden = hasDetails;
  };
}

/** Present a bounded page of the optional stabilized layer without changing overlay controls. */
export function mountMotionEvidence(owner, seek) {
  if (!owner) return () => {};
  const pageSize = 12;
  const summary = document.createElement("summary");
  summary.textContent = uiText("Локальные изменения");
  const status = document.createElement("p");
  status.className = "muted";
  const coverage = document.createElement("p");
  coverage.className = "muted";
  const list = document.createElement("ol");
  list.className = "motion-evidence-list";
  const more = document.createElement("button");
  more.type = "button";
  more.textContent = uiText("Показать ещё");
  for (const column of [summary, status, coverage, list]) {
    column.dataset.agWidth = "content";
    column.dataset.agWidthMinEm = "6";
  }
  owner.append(summary, status, coverage, list, more);

  let currentLayer;
  let events = [];
  let lastRendered = 0;
  function appendPage() {
    const page = events.slice(lastRendered, lastRendered + pageSize);
    let firstButton;
    for (const event of page) {
      const row = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = reviewTimecode(event.representativeMs);
      button.onclick = () => seek(event.representativeMs);
      firstButton ??= button;
      const description = document.createElement("span");
      description.textContent = event.evidence === "confirmed"
        ? uiText`Подтверждено · кадров: ${event.sampleCount}` : uiText("Кандидат · один кадр");
      row.append(button, description);
      list.append(row);
    }
    lastRendered += page.length;
    if (lastRendered >= events.length && document.activeElement === more) firstButton?.focus();
    more.hidden = lastRendered >= events.length;
  }
  more.onclick = appendPage;

  return function updateMotionEvidence(layer) {
    if (currentLayer === layer) return;
    currentLayer = layer;
    const data = motionEvidenceData(layer);
    owner.hidden = data === null;
    if (!data) owner.open = false;
    events = data?.events ?? [];
    list.replaceChildren();
    list.hidden = !events.length;
    lastRendered = 0;
    appendPage();
    const measured = data?.coverage?.measuredPairCount;
    const total = data?.coverage?.pairCount;
    coverage.hidden = measured == null || total == null;
    coverage.textContent = coverage.hidden ? "" : uiText`Измерено пар кадров: ${measured} из ${total}`;
    const notes = [];
    if (data?.status === "unavailable") notes.push(uiText("Для локальных изменений нет пригодных измерений"));
    else if (data?.status === "failed") notes.push(uiText("Анализ локальных изменений завершился с ошибкой"));
    else if (data?.status === "ok" && !events.length) notes.push(uiText("В измеренных кадрах локальные изменения не найдены"));
    if (data?.omittedEvents) notes.push(uiText`Скрыто из-за лимита: ${data.omittedEvents}`);
    status.textContent = notes.join(" · ");
    status.hidden = !notes.length;
  };
}
