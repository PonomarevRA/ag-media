import {textureGrid} from "./scene-geometry-tool.js";

/** Cache one validated, undirected axis per qualified cell for repeated monitor paints. */
export function prepareTextureGrid(sample) {
  const grid = textureGrid(sample);
  if (!grid) return null;
  const axes = [];
  const splits = [];
  for (const [index, cell] of grid.cells.entries()) {
    const col = index % grid.columns;
    const row = Math.floor(index / grid.columns);
    if (!cell.children) {
      addAxis(axes, cell, col, row, 1);
      continue;
    }
    splits.push({col, row});
    for (const [part, child] of cell.children.entries()) {
      addAxis(axes, child, col + (part % 2) / 2, row + Math.floor(part / 2) / 2, .5);
    }
  }
  return {columns: grid.columns, rows: grid.rows, bounds: grid.bounds, axes, splits};
}

/** Convert degrees to a display vector once and keep its parent-relative position. */
function addAxis(axes, cell, col, row, span) {
  if (cell.angleDeg === null) return;
  const radians = cell.angleDeg * Math.PI / 180;
  axes.push({col, row, span, dx: Math.cos(radians), dy: Math.sin(radians),
    length: .22 + .23 * cell.strength, label: `${Math.round(cell.angleDeg)}°`});
}

/** Draw shared grid lines once, within the measured content rather than the letterbox. */
function paintGrid(ctx, grid, left, top, width, height) {
  ctx.beginPath();
  for (let col = 0; col <= grid.columns; col++) {
    const x = left + width * col / grid.columns;
    ctx.moveTo(x, top);
    ctx.lineTo(x, top + height);
  }
  for (let row = 0; row <= grid.rows; row++) {
    const y = top + height * row / grid.rows;
    ctx.moveTo(left, y);
    ctx.lineTo(left + width, y);
  }
  ctx.lineWidth = 1;
  ctx.strokeStyle = "rgba(250, 247, 240, .35)";
  ctx.stroke();
}

/** Draw the two local divisions in each split cell without repeating its outer border. */
function paintSplits(ctx, splits, left, top, cellWidth, cellHeight) {
  if (!splits.length) return;
  ctx.beginPath();
  for (const {col, row} of splits) {
    const x = left + col * cellWidth;
    const y = top + row * cellHeight;
    ctx.moveTo(x + cellWidth / 2, y);
    ctx.lineTo(x + cellWidth / 2, y + cellHeight);
    ctx.moveTo(x, y + cellHeight / 2);
    ctx.lineTo(x + cellWidth, y + cellHeight / 2);
  }
  ctx.lineWidth = 1;
  ctx.strokeStyle = "rgba(255, 206, 134, .52)";
  ctx.stroke();
}

/** Paint an axial bar and angle on measured cells. Empty cells show only the grid. */
export function paintTextureGrid(ctx, width, height, grid, {showGrid = true} = {}) {
  const [x, y, w, h] = grid.bounds;
  const left = x * width, top = y * height;
  const gridWidth = w * width, gridHeight = h * height;
  const cellWidth = gridWidth / grid.columns, cellHeight = gridHeight / grid.rows;
  const cellSide = Math.min(cellWidth, cellHeight);
  ctx.save();
  if (showGrid) paintGrid(ctx, grid, left, top, gridWidth, gridHeight);
  paintSplits(ctx, grid.splits, left, top, cellWidth, cellHeight);
  ctx.lineCap = "round";
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.font = "11px ui-monospace, monospace";
  for (const axis of grid.axes) {
    const cx = left + (axis.col + axis.span / 2) * cellWidth;
    const cy = top + (axis.row + axis.span / 2) * cellHeight;
    const radius = axis.length * cellSide * axis.span / 2;
    const dx = axis.dx * radius, dy = axis.dy * radius;
    ctx.beginPath();
    ctx.moveTo(cx - dx, cy - dy);
    ctx.lineTo(cx + dx, cy + dy);
    ctx.lineWidth = 5;
    ctx.strokeStyle = "rgba(20, 19, 17, .92)";
    ctx.stroke();
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = "#ffce86";
    ctx.stroke();
    if (cellWidth * axis.span >= 32 && cellHeight * axis.span >= 40) {
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#141311";
      ctx.strokeText(axis.label, cx, cy + cellHeight * axis.span * .43);
      ctx.fillStyle = "#fff";
      ctx.fillText(axis.label, cx, cy + cellHeight * axis.span * .43);
    }
  }
  ctx.restore();
}
