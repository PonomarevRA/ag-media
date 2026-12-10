/** Read measured source-frame evidence in bounded pages without opening or changing media. */

export const GEOMETRY_PAGE_LIMIT = 5;
export const GEOMETRY_KINDS = ["geometry", "rhythm", "interface", "camera", "cuts", "contrast", "texture", "motion"];
const MAX_EDGES = 64;
const MAX_CORNERS = 24;
const MAX_VANISHING_POINTS = 2;
const MAX_INTERFACE_BLOCKS = 24;
const surfaceKinds = new Set(["road", "table", "window", "wall", "fence"]);
const guideBases = new Set(["measured-across-gap", "short-low-contrast-gap"]);
const MAX_RHYTHMS = 4;
const MAX_RHYTHM_POINTS = 18;
const MAX_WINDOWS = 12;
const cameraBases = new Set(["background-features", "background-features+perspective"]);
const interfaceKinds = new Set(["screen", "field-shape", "outlined-block", "filled-control", "grid-cell"]);
const interfaceBases = new Set(["vertical-seam-and-interface-shapes", "wide-neutral-control",
  "similar-shapes-in-regular-row", "visible-contour", "visible-shape-on-repeated-grid",
  "low-contrast-outline-in-repeated-row", "outline-and-panel-rhythm", "locally-closed-visible-region"]);
const measuredStatuses = new Set(["ok", "partial", "unavailable"]);
const motionStatuses = new Set(["ok", "unavailable", "failed"]);
const motionCoverageKeys = ["sampleCount", "pairCount", "measuredPairCount", "skippedPairs"];
const MAX_MOTION_EVENTS = 512;
const MAX_MOTION_WINDOWS = 128;

/** Keep serialized geometric values short while preserving subpixel precision at typical frame sizes. */
function compact(value) {
  return Number.isFinite(value) && Math.abs(value) <= 10_000_000 ? Math.round(value * 1_000_000) / 1_000_000 : null;
}

/** Copy just the requested finite values rather than serializing the source report object. */
function numbers(row, keys) {
  return Object.fromEntries(keys.map(key => [key, compact(row?.[key])]));
}

/** Copy the original evidence order up to the published array limit. */
function boundedRows(value, maximum, read) {
  return Array.isArray(value) ? value.slice(0, maximum).map(read) : [];
}

/** The edge indices address the accompanying visible prefix of the source edge array. */
function edgeIndices(row, count, maximum = count) {
  if (!Array.isArray(row?.edgeIndices)) return [];
  return row.edgeIndices.filter(index => Number.isInteger(index) && index >= 0 && index < count).slice(0, maximum);
}

/** Keep polygons and visible links in source bounds for both new and saved reports. */
function measuredPoints(value, minimum, maximum) {
  if (!Array.isArray(value) || value.length < minimum || value.length > maximum) return null;
  const points = value.map(point => Array.isArray(point) && point.length === 2 ? point.map(compact) : null);
  return points.every(point => point && point.every(n => n !== null && n >= 0 && n <= 1)) ? points : null;
}

/** Copy temporal provenance only for the geometry confirmation methods we publish. */
function confirmation(row) {
  if (!["same-shot-edges", "same-shot-plane"].includes(row?.basis)
      || !Number.isSafeInteger(row.fromMs) || row.fromMs < 0 || !Number.isInteger(row.support) || row.support < 2) return {};
  return {confirmation: {basis: row.basis, fromMs: row.fromMs, support: row.support,
    ...(Number.isFinite(row.reprojectionPx) && {reprojectionPx: compact(row.reprojectionPx)}),
    ...(row.basis === "same-shot-plane" && Number.isFinite(row.angleDeg) && {angleDeg: compact(row.angleDeg)})}};
}

/** Return the ranked line, corner and perspective evidence in separate arrays. */
function geometry(row) {
  const edges = boundedRows(row.edges, MAX_EDGES, edge => numbers(edge, ["x1", "y1", "x2", "y2"]));
  const corners = boundedRows(row.corners, MAX_CORNERS, point => ({
    ...numbers(point, ["x", "y", "confidence"]), edgeIndices: edgeIndices(point, edges.length, 2),
  }));
  const vanishingPoints = boundedRows(row.vanishingPoints, MAX_VANISHING_POINTS, point => ({
    ...numbers(point, ["x", "y", "support", "confidence"]), edgeIndices: edgeIndices(point, edges.length),
  }));
  const measuredFamilies = boundedRows(row.perspectiveFamilies, 5, item => {
    if (!["finite", "parallel"].includes(item?.kind)) return null;
    return {kind: item.kind, ...numbers(item, item.kind === "finite" ? ["x", "y"] : ["angleDeg"]),
      ...numbers(item, ["confidence", "support"]), edgeIndices: edgeIndices(item, edges.length),
      ...(item.role === "scene-vertical" && {role: item.role}),
      ...confirmation(item.confirmation)};
  });
  const familyIndices = new Map();
  const families = [];
  measuredFamilies.forEach((item, index) => {
    if (!item) return;
    familyIndices.set(index, families.length);
    families.push(item);
  });
  const surfaces = boundedRows(row.surfaces, 5, item => {
    const polygon = measuredPoints(item?.polygon, 3, item?.kind === "fence" ? 32 : 4);
    const axis = measuredPoints(item?.axis, 2, 2);
    const textureDirections = boundedRows(item?.textureDirections, 4, section => {
      const points = measuredPoints(section?.points, 2, 2);
      const {angleDeg, support} = numbers(section, ["angleDeg", "support"]);
      return points && angleDeg !== null && Number.isInteger(support) && support >= 3
        && section.basis === "gabor-texture" ? {points, angleDeg, support, basis: section.basis} : null;
    }).filter(Boolean);
    return polygon && surfaceKinds.has(item?.kind) ? {
      kind: item.kind, polygon, confidence: compact(item.confidence), basis: String(item.basis ?? "").slice(0, 64),
      edgeIndices: edgeIndices(item, edges.length, 16),
      ...(item.kind === "fence" && ["left", "right"].includes(item.side) && {side: item.side}),
      ...(textureDirections.length && {textureDirections}),
      ...(axis && {axis, angleDeg: compact(item.angleDeg)}),
      ...(Array.isArray(item.familyIndices) && {familyIndices: item.familyIndices
        .filter(index => familyIndices.has(index)).slice(0, 5).map(index => familyIndices.get(index))}),
      ...(Array.isArray(item.edgeAnglesDeg) && {edgeAnglesDeg: item.edgeAnglesDeg.slice(0, 4).map(compact)}),
      ...confirmation(item.confirmation),
    } : null;
  }).filter(Boolean);
  const guideLinks = boundedRows(row.guideLinks, 12, item => {
    const points = measuredPoints(item?.points, 2, 2);
    const indices = edgeIndices(item, edges.length, 2);
    return points && new Set(indices).size === 2 && guideBases.has(item?.basis) ?
      {points, edgeIndices: indices, basis: item.basis, ...numbers(item, ["support", "angleDeg"])} : null;
  }).filter(Boolean);
  const motion = boundedRows(row.objectMotion, 6, item => ({
    ...numbers(item, ["startMs", "endMs", "distance"]), kind: item.kind,
    label: String(item.label ?? "").slice(0, 80), direction: item.direction,
    basis: item.basis,
    from: item.from?.map(compact), to: item.to?.map(compact),
    ...(item.convergence && {convergence: item.convergence.map(compact)}),
    ...(item.horizon && {horizon: item.horizon.map(point => point.map(compact))}),
    edgeIndices: edgeIndices(item, edges.length, 2),
  }));
  const skyline = row.landscape?.basis === "lab-grid-skyline"
    ? boundedRows(row.landscape.skyline, 8, segment => measuredPoints(segment, 2, 8)).filter(Boolean)
    : [];
  const roadBoundaries = boundedRows(row.roadBoundaries, 2, item => {
    const points = measuredPoints(item?.points, 2, 2);
    if (!points || !["left", "right"].includes(item.side)) return null;
    if (item.basis === "measured-lane-paint" && Number.isInteger(item.support) && item.support >= 5) {
      return {side: item.side, points, basis: item.basis, support: item.support};
    }
    if (item.basis === "same-shot-lane-transfer" && Number.isSafeInteger(item.fromMs)
        && item.fromMs >= 0 && item.fromMs < row.timeMs) {
      return {side: item.side, points, basis: item.basis, fromMs: item.fromMs};
    }
    return null;
  }).filter(Boolean);
  return {timeMs: row.timeMs, edges, corners, vanishingPoints,
    ...(skyline.length && {landscape: {basis: "lab-grid-skyline", skyline}}),
    ...(roadBoundaries.length && {roadBoundaries}),
    ...(families.length && {perspectiveFamilies: families}),
    ...(surfaces.length && {surfaces}), ...(guideLinks.length && {guideLinks}),
    ...(motion.length && {objectMotion: motion})};
}

/** Preserve the detected groups and spacings in original source pixels. */
function rhythm(row) {
  return {timeMs: row.timeMs, rhythms: boundedRows(row.rhythms, MAX_RHYTHMS, group => ({
    ...numbers(group, ["stepPx", "angleDeg", "confidence"]),
    points: boundedRows(group?.points, MAX_RHYTHM_POINTS, point => numbers(point, ["x", "y"])),
    ...(Array.isArray(group?.motifBoxes) && {
      ...numbers(group, ["id", "matchScore", "spacingDeviation"]),
      motifBoxes: boundedRows(group.motifBoxes, MAX_RHYTHM_POINTS, box => box.slice(0, 4).map(compact)),
    }),
  }))};
}

/** Publish only known geometric block types and source-relative boxes. */
function interfaceGeometry(row) {
  const interfaceBlocks = boundedRows(row.interfaceBlocks, MAX_INTERFACE_BLOCKS, block => {
    if (!interfaceKinds.has(block?.kind) || !Array.isArray(block?.box) || block.box.length !== 4) return null;
    const box = block.box.map(compact);
    if (!box.every(value => value !== null && value >= 0 && value <= 1)) return null;
    const item = {kind: block.kind, box, confidence: compact(block.confidence)};
    if (interfaceBases.has(block.basis)) item.basis = block.basis;
    const observed = block.rhythm;
    const stepPx = compact(observed?.stepPx);
    if (["horizontal", "vertical"].includes(observed?.axis) && stepPx > 0
      && Number.isInteger(observed.support) && observed.support >= 2 && observed.support <= 128) {
      item.rhythm = {axis: observed.axis, stepPx, support: observed.support};
    }
    return item;
  }).filter(Boolean);
  return {timeMs: row.timeMs, interfaceBlocks};
}

/** Keep weak motion intervals visible without assigning them an angle. */
function camera(row) {
  const motion = row.cameraMotion;
  const interval = {startMs: motion.startMs, endMs: motion.endMs, status: motion.status};
  if (motion.status !== "ok") return interval;
  return {...interval, ...numbers(motion, ["rollDeg", "shiftX", "shiftY", "scale", "support", "confidence"]),
    basis: cameraBases.has(motion.basis) ? motion.basis : null,
    ...(motion.perspective && {perspective: {...numbers(motion.perspective, ["rollDeg", "support"]),
      agrees: motion.perspective.agrees === true}})};
}

/** Check the common 4×4 grid and its normalized source-frame bounds. */
function gridBounds(grid) {
  if (grid?.columns !== 4 || grid.rows !== 4 || !Array.isArray(grid.cells) || grid.cells.length !== 16 ||
      !Array.isArray(grid.bounds) || grid.bounds.length !== 4) return null;
  const bounds = grid.bounds.map(compact);
  const [x, y, width, height] = bounds;
  if (bounds.some(value => value === null || value < 0 || value > 1) ||
      width <= 0 || height <= 0 || x + width > 1.000001 || y + height > 1.000001) return null;
  return bounds;
}

/** Return fixed-size row-major cells with validated source bounds and physical ranges. */
export function contrastGrid(row) {
  const grid = row?.contrastGrid;
  const bounds = gridBounds(grid);
  if (!bounds) return null;
  const cells = grid.cells.map(cell => numbers(cell, ["lumaP10", "lumaP50", "lumaP90", "shadowClip", "highlightClip", "detail"]));
  for (const cell of cells) {
    if (Object.values(cell).includes(null) || cell.lumaP10 < 0 || cell.lumaP90 > 255
        || cell.lumaP10 > cell.lumaP50 || cell.lumaP50 > cell.lumaP90
        || [cell.shadowClip, cell.highlightClip, cell.detail].some(value => value < 0 || value > 1)) return null;
  }
  let splitCells = 0;
  let fineSplits = 0;
  for (const [index, raw] of grid.cells.entries()) {
    const color = contrastColor(raw);
    if (!color) continue;
    Object.assign(cells[index], color);
    if (splitCells < 8 && Array.isArray(raw.children) && raw.children.length === 4) {
      const children = Array.from(raw.children, contrastColor);
      if (children.every(Boolean)) {
        for (const [part, child] of raw.children.entries()) {
          if (fineSplits >= 4) break;
          const refined = contrastRefinement(child);
          if (!refined) continue;
          Object.assign(children[part], refined);
          fineSplits++;
        }
        cells[index].children = children;
        splitCells += 1;
      }
    }
  }
  return {columns: 4, rows: 4, bounds, cells};
}

/** Validate optional RGB evidence while keeping previously saved contrast samples readable. */
function contrastColor(cell) {
  const channels = key => Array.isArray(cell?.[key]) && cell[key].length === 3 &&
    cell[key].every(value => Number.isFinite(value) && value >= 0 && value <= 255);
  if (!channels("rgb") || !channels("rgbSpread")) return null;
  return {rgb: cell.rgb.map(compact), rgbSpread: cell.rgbSpread.map(compact)};
}

/** Read one optional level of chroma boundaries and never traverse deeper report input. */
function contrastRefinement(cell) {
  const boundary = cell.colorBoundary;
  if (!["vertical", "horizontal"].includes(boundary?.axis) ||
      !Array.isArray(cell.children) || cell.children.length !== 4) return null;
  const {lumaDelta, chromaDelta} = numbers(boundary, ["lumaDelta", "chromaDelta"]);
  if (lumaDelta === null || lumaDelta < 0 || lumaDelta > 10 ||
      chromaDelta === null || chromaDelta < 12 || chromaDelta > 361) return null;
  const children = Array.from(cell.children, contrastColor);
  return children.every(Boolean) ? {children, colorBoundary: {axis: boundary.axis, lumaDelta, chromaDelta}} : null;
}

/** Include only measured contrast data for this separate tool view. */
function contrast(row) {
  const grid = contrastGrid(row);
  return grid && {timeMs: row.timeMs, contrastGrid: grid};
}

/** Validate measured axial directions, with null for flat or ambiguous areas. */
function textureCell(cell) {
  const {angleDeg, coherence, strength} = numbers(cell, ["angleDeg", "coherence", "strength"]);
  if ((cell?.angleDeg !== null && (angleDeg === null || angleDeg < -90 || angleDeg >= 90)) ||
      coherence === null || coherence < 0 || coherence > 1 ||
      strength === null || strength < 0 || strength > 1) return null;
  return {angleDeg, coherence, strength};
}

/** Validate the measured texture grid and optional row-major subcells for the monitor and MCP. */
export function textureGrid(row) {
  const grid = row?.textureGrid;
  const bounds = gridBounds(grid);
  if (!bounds) return null;
  const cells = grid.cells.map(textureCell);
  if (!cells.every(Boolean)) return null;
  let count = 0;
  for (const [index, cell] of grid.cells.entries()) {
    if (count >= 8 || !Array.isArray(cell.children) || cell.children.length !== 4) continue;
    const children = cell.children.map(textureCell);
    if (children.every(Boolean)) {
      cells[index].children = children;
      count++;
    }
  }
  return {columns: 4, rows: 4, bounds, cells};
}

/** Publish sampled texture directions with their source-frame time. */
function texture(row) {
  const grid = textureGrid(row);
  return grid && {timeMs: row.timeMs, textureGrid: grid};
}

const gridReaders = new Map([["contrast", contrast], ["texture", texture]]);
const sampleReaders = {geometry, rhythm, interface: interfaceGeometry, camera};

/** Select exact sampled frames or overlapping camera intervals within a half-open source time range. */
function selectedRows(layer, kind, start, end) {
  if (kind === "cuts") {
    const cuts = Array.isArray(layer?.shotStartsMs) ? layer.shotStartsMs : [];
    return cuts.filter(timeMs => Number.isSafeInteger(timeMs) && start <= timeMs && timeMs < end);
  }
  if (!Array.isArray(layer?.samples)) return [];
  if (kind === "camera") {
    return layer.samples.filter(row => {
      const motion = row?.cameraMotion;
      return Number.isFinite(motion?.startMs) && Number.isFinite(motion?.endMs)
        && motion.endMs > start && motion.startMs < end && ["ok", "insufficient"].includes(motion.status);
    });
  }
  const rows = layer.samples.filter(row => Number.isFinite(row?.timeMs) && start <= row.timeMs && row.timeMs < end
    && (kind !== "interface" || Array.isArray(row.interfaceBlocks)));
  const readGrid = gridReaders.get(kind);
  return readGrid ? rows.map(readGrid).filter(Boolean) : rows;
}

/** Preserve safe source milliseconds and counts without numeric coercion. */
function nonnegativeInteger(value) {
  return Number.isSafeInteger(value) && value >= 0 ? value : null;
}

/** A motion observation denotes a visible image region on a measured source frame. */
function motionEvent(row) {
  const startMs = nonnegativeInteger(row?.startMs);
  const endMs = nonnegativeInteger(row?.endMs);
  const representativeMs = nonnegativeInteger(row?.representativeMs);
  const sampleCount = nonnegativeInteger(row?.sampleCount);
  const changedPixels = nonnegativeInteger(row?.changedPixels);
  if (startMs === null || endMs === null || representativeMs === null || endMs <= startMs
      || representativeMs < startMs || representativeMs >= endMs || !sampleCount || !changedPixels) return null;
  const evidence = row.evidence;
  if (evidence !== (sampleCount >= 2 ? "confirmed" : "candidate")
      || !Array.isArray(row.box) || row.box.length !== 4) return null;
  const box = row.box;
  const [x, y, width, height] = box;
  if (!box.every(value => Number.isFinite(value) && value >= 0 && value <= 1)
      || !width || !height || x + width > 1.000001 || y + height > 1.000001) return null;
  return {startMs, endMs, representativeMs, sampleCount, evidence, box: box.map(compact), changedPixels};
}

/** Sanitize a saved or live motion layer for both the monitor and the semantic tool. */
export function motionEvidenceData(layer) {
  if (!motionStatuses.has(layer?.status)) return null;
  const coverage = layer.coverage;
  const windows = boundedRows(coverage?.windows, MAX_MOTION_WINDOWS, row => ({
    startMs: nonnegativeInteger(row?.startMs), endMs: nonnegativeInteger(row?.endMs),
    ...Object.fromEntries(motionCoverageKeys.filter(key => Number.isSafeInteger(row?.[key]))
      .map(key => [key, nonnegativeInteger(row[key])])),
  })).filter(row => row.startMs !== null && row.endMs !== null && row.endMs > row.startMs);
  const events = boundedRows(layer.events, MAX_MOTION_EVENTS, motionEvent).filter(Boolean);
  return {status: layer.status, basis: layer.basis === "stabilized-local-motion" ? layer.basis : null,
    coverage: coverage && typeof coverage === "object" ? {
      ...Object.fromEntries(motionCoverageKeys.map(key => [key, nonnegativeInteger(coverage[key])])),
      windows,
    } : null, events, omittedEvents: nonnegativeInteger(layer.omittedEvents)};
}

/** Paginate overlapping observations while preserving report-wide pair coverage counts. */
function motionEvidencePage(report, start, end, offset, limit) {
  const layer = motionEvidenceData(report?.sceneEvidence?.motionEvidence);
  const overlaps = row => row.endMs > start && row.startMs < end;
  const rows = layer?.events.filter(overlaps) ?? [];
  const coverage = layer?.coverage ? {...layer.coverage, windows: layer.coverage.windows.filter(overlaps)} : null;
  const items = rows.slice(offset, offset + Math.min(GEOMETRY_PAGE_LIMIT, limit));
  const next = offset + items.length;
  return {kind: "motion", status: layer?.status ?? (report ? "not-measured" : "no-report"),
    sourceDurationMs: compact(report?.durationMs), sourceTime: "milliseconds",
    coordinates: "normalized-source-frame", sampled: true,
    ...(report?.analysisComplete === false && {analysisComplete: false}),
    basis: layer?.basis ?? null, coverage, omittedEvents: layer?.omittedEvents ?? null,
    total: rows.length, items, nextOffset: next < rows.length ? next : null};
}

/** Expose report-level coverage alongside each sorted, source-time page. */
export function frameGeometryPage(report, {kind = "geometry", start_ms = 0, end_ms = Infinity,
  offset = 0, limit = GEOMETRY_PAGE_LIMIT} = {}) {
  if (kind === "motion") return motionEvidencePage(report, start_ms, end_ms, offset, limit);
  const layer = kind === "rhythm" ? report?.visualRhythm
    : kind === "cuts" ? report?.frameGeometry ?? report?.visualRhythm : report?.frameGeometry;
  const hasInterface = kind !== "interface" || layer?.samples?.some(row => Array.isArray(row?.interfaceBlocks));
  let status = report ? "not-measured" : "no-report";
  const readGrid = gridReaders.get(kind);
  const hasGrid = !readGrid || (Array.isArray(layer?.samples) && layer.samples.some(readGrid));
  if (measuredStatuses.has(layer?.status) && ((hasInterface && hasGrid) || layer.status === "unavailable")) {
    status = layer.status;
  }
  const windows = boundedRows(layer?.windows, MAX_WINDOWS, row => ({
    ...numbers(row, ["startMs", "endMs"]), status: row?.status === "ok" ? "ok" : "unavailable",
  })).filter(row => row.startMs !== null && row.endMs !== null && row.endMs > start_ms && row.startMs < end_ms);
  const rows = selectedRows(layer, kind, start_ms, end_ms);
  const selected = rows.slice(offset, offset + Math.min(GEOMETRY_PAGE_LIMIT, limit));
  let items = selected;
  if (kind === "cuts") items = selected.map(timeMs => ({timeMs}));
  else if (!readGrid) items = selected.map(sampleReaders[kind]);
  const next = offset + items.length;
  return {kind, status, sourceDurationMs: compact(report?.durationMs),
    sourceTime: "milliseconds", coordinates: "normalized-source-frame", sampled: true,
    ...(report?.analysisComplete === false && {analysisComplete: false}), windows,
    total: rows.length, items, nextOffset: next < rows.length ? next : null};
}
