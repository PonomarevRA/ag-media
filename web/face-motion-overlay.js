import {uiText} from "./i18n.js";

const colors = {
  face: "#f9fafb", lips: "#ff95bb", mouth: "#ffdf85",
  leftEye: "#7beaff", rightEye: "#7beaff", leftIris: "#afff9e", rightIris: "#afff9e",
};

/** Never substitute a head angle or a previous frame for an unsupported eye measurement. */
export function estimatedGaze(face) {
  const gaze = face.gaze;
  if (!gaze?.estimated || !Number.isFinite(gaze.confidence) || gaze.confidence < .55 || gaze.confidence > 1) return;
  const {origin, screenVector} = gaze;
  if (!Array.isArray(origin) || origin.length !== 2 ||
      !origin.every(value => Number.isFinite(value) && value >= 0 && value <= 1)) return;
  if (!Array.isArray(screenVector) || screenVector.length !== 2 ||
      !screenVector.every(value => Number.isFinite(value) && Math.abs(value) <= 1)) return;
  return gaze;
}

/** Use the same screen direction in the text alternative and the arrow. */
export function gazeLabel(face) {
  const gaze = estimatedGaze(face);
  if (!gaze) return uiText("Взгляд не определён");
  const [dx, dy] = gaze.screenVector;
  if (Math.hypot(dx, dy) < .05) return uiText("Взгляд ≈ прямо");
  const index = Math.round(Math.atan2(dy, dx) * 4 / Math.PI);
  const arrow = ["→", "↘", "↓", "↙", "←", "↖", "↑", "↗"][(index + 8) % 8];
  return uiText`Взгляд ≈ ${arrow}`;
}

/** Report vertical aperture relative to each feature's width. A missing measurement differs from zero. */
export function faceMotionLabel(frame) {
  if (!frame) return "";
  if (!frame.faces.length) return uiText("Для этого кадра нет контуров лица.");
  const ratio = value => Number.isFinite(value) ? Math.round(value * 100) + "%" : "—";
  const lines = [];
  for (const face of frame.faces) {
    const {mouthOpen, leftEyeOpen, rightEyeOpen} = face.metrics ?? {};
    const openness = uiText`Раскрытие к ширине · рот ${ratio(mouthOpen)}, глаза ${ratio(leftEyeOpen)} / ${ratio(rightEyeOpen)}`;
    lines.push(uiText`Лицо ${face.trackId}` + " · " + gazeLabel(face) + "\n" + openness);
  }
  return lines.join("\n");
}

/** Two thin strokes keep the underlying pixels visible on both bright and dark footage. */
function stroke(ctx, color) {
  ctx.strokeStyle = "rgba(13, 14, 21, .72)";
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.stroke();
}

/** Preserve the measured vertices. Mark them only when the average separation is legible. */
function outline(ctx, ring, width, height, color) {
  if (!Array.isArray(ring) || ring.length < 3) return;
  ctx.beginPath();
  const [firstX, firstY] = ring[0];
  let x = firstX * width, y = firstY * height, perimeter = 0;
  ctx.moveTo(x, y);
  for (let index = 1; index < ring.length; index++) {
    const nextX = ring[index][0] * width, nextY = ring[index][1] * height;
    perimeter += Math.hypot(nextX - x, nextY - y);
    ctx.lineTo(nextX, nextY);
    x = nextX;
    y = nextY;
  }
  perimeter += Math.hypot(firstX * width - x, firstY * height - y);
  ctx.closePath();
  stroke(ctx, color);
  if (perimeter < 5 * ring.length) return;
  ctx.beginPath();
  for (const [u, v] of ring) {
    ctx.moveTo(u * width + 1, v * height);
    ctx.arc(u * width, v * height, 1, 0, 2 * Math.PI);
  }
  ctx.stroke();
}

/** Project both eyelids onto the gaze axis and start beyond the last measured edge in CSS pixels. */
function eyeClearance(masks, origin, width, height, ux, uy) {
  let distance = 0;
  for (const eye of [masks.leftEye, masks.rightEye]) {
    for (const [x, y] of eye?.outer ?? []) {
      const projection = (x - origin[0]) * width * ux + (y - origin[1]) * height * uy;
      distance = Math.max(distance, projection);
    }
  }
  return distance + 3;
}

/** The screen vector uses a single pixel scale for both axes, irrespective of video aspect. */
function drawGaze(ctx, face, width, height) {
  const gaze = estimatedGaze(face);
  if (!gaze) return;
  const [dx, dy] = gaze.screenVector;
  const magnitude = Math.hypot(dx, dy);
  if (magnitude < .05) return;
  const length = Math.min(80, face.box[2] * width * .4);
  if (length < 8) return;
  const ux = dx / magnitude, uy = dy / magnitude;
  const gap = eyeClearance(face.masks, gaze.origin, width, height, ux, uy);
  const x = gaze.origin[0] * width + ux * gap, y = gaze.origin[1] * height + uy * gap;
  const head = Math.min(6, length / 3);
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(Math.atan2(dy, dx));
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.lineTo(length, 0);
  ctx.moveTo(length - head, -head * .6);
  ctx.lineTo(length, 0);
  ctx.lineTo(length - head, head * .6);
  stroke(ctx, "#ffdf85");
  ctx.restore();
}

/** Draw normalized polygons on the contained image, never filling their interiors or holes. */
export function paintFaceMotion(ctx, frame, width, height) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(0, 0, width, height);
  ctx.clip();
  ctx.lineJoin = ctx.lineCap = "round";
  for (const face of frame.faces) {
    const {masks} = face;
    for (const [part, color] of Object.entries(colors)) {
      const mask = masks[part];
      if (!mask) continue;
      outline(ctx, mask.outer, width, height, color);
      // In face-motion/v1 the mouth and the inner edge of the lips share a contour.
      if (part === "lips" && masks.mouth) continue;
      for (const hole of mask.holes ?? []) outline(ctx, hole, width, height, color);
    }
    drawGaze(ctx, face, width, height);
  }
  ctx.restore();
}
