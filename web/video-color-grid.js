import {contrastGrid} from "./scene-geometry-tool.js";

/** Project measured RGB leaves into normalized image coordinates once per report update. */
export function prepareRgbGrid(sample) {
  // Older geometry reports may have luminance measurements only.
  const cells = sample?.contrastGrid?.cells;
  if (!Array.isArray(cells) || !cells.some(cell => Array.isArray(cell?.rgb))) return [];
  const grid = contrastGrid(sample);
  if (!grid) return [];
  const [left, top, width, height] = grid.bounds;
  const cellWidth = width / grid.columns;
  const cellHeight = height / grid.rows;
  const leaves = [];
  for (const [index, cell] of grid.cells.entries()) {
    if (!cell.rgb) continue;
    const x = left + (index % grid.columns) * cellWidth;
    const y = top + Math.floor(index / grid.columns) * cellHeight;
    appendColorLeaves(leaves, cell, x, y, cellWidth, cellHeight, 0);
  }
  return leaves;
}

/** Project only leaf cells of the bounded tree returned by contrastGrid. */
function appendColorLeaves(leaves, cell, x, y, width, height, depth) {
  if (!cell.children) {
    leaves.push(rgbLeaf(cell.rgb, x, y, width, height, depth));
    return;
  }
  const halfWidth = width / 2;
  const halfHeight = height / 2;
  for (const [part, child] of cell.children.entries()) {
    appendColorLeaves(leaves, child, x + (part % 2) * halfWidth, y + Math.floor(part / 2) * halfHeight,
                      halfWidth, halfHeight, depth + 1);
  }
}

/** Store the normalized rectangle and its display values outside the paint loop. */
function rgbLeaf(rgb, x, y, width, height, depth) {
  return {x, y, width, height, depth, color: `rgb(${rgb.join(",")})`, label: rgb.map(Math.round).join(" / ")};
}

const OUTLINES = ["rgba(250, 247, 240, .72)", "rgba(255, 197, 118, .78)", "rgba(117, 223, 218, .88)"];

/** Paint cell bounds, representative colors and RGB values when a label fits. */
export function paintRgbGrid(ctx, width, height, leaves) {
  ctx.save();
  ctx.font = "11px ui-monospace, monospace";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  const characterWidth = ctx.measureText("0").width;
  for (const cell of leaves) {
    const x = cell.x * width;
    const y = cell.y * height;
    const w = cell.width * width;
    const h = cell.height * height;
    // A dark backing stroke keeps the grid visible over bright as well as dark footage.
    ctx.lineWidth = 3;
    ctx.strokeStyle = "rgba(0, 0, 0, .55)";
    ctx.strokeRect(x, y, w, h);
    ctx.lineWidth = 1;
    ctx.strokeStyle = OUTLINES[cell.depth];
    ctx.strokeRect(x, y, w, h);
    if (w < 20 || h < 19) continue;
    const labelWidth = cell.label.length * characterWidth;
    const showLabel = labelWidth + 23 <= w;
    ctx.fillStyle = "rgba(20, 19, 17, .87)";
    ctx.fillRect(x + 2, y + 2, showLabel ? labelWidth + 19 : 16, 16);
    ctx.strokeStyle = "#fff9";
    ctx.strokeRect(x + 5.5, y + 5.5, 9, 9);
    ctx.fillStyle = cell.color;
    ctx.fillRect(x + 6, y + 6, 8, 8);
    if (showLabel) {
      ctx.fillStyle = "#fff";
      ctx.fillText(cell.label, x + 18, y + 10);
    }
  }
  ctx.restore();
}
