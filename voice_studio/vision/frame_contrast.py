"""Measure local exposure and fine-scale contrast for sampled video geometry."""

import cv2
import numpy as np

GRID_SIDE = 4
PREVIEW_SIDE = 320
CELL_COUNT = GRID_SIDE ** 2
COLOR_SIDE = GRID_SIDE * 4
MAX_SPLIT_CELLS = 8
FINE_COLOR_SIDE = COLOR_SIDE * 2
MAX_FINE_SPLITS = 4
MAX_BOUNDARY_LUMA_DELTA = 10
MIN_BOUNDARY_CHROMA_DELTA = 12
SUBGRID_SIDE = GRID_SIDE * 2


def preview_size(gray):
    """Choose a bounded preview with equal-size cells in the source proportions."""
    height, width = gray.shape
    scale = min(1., PREVIEW_SIDE / max(height, width))
    return tuple(max(GRID_SIDE, round(size * scale / GRID_SIDE) * GRID_SIDE) for size in (width, height))


class ContrastScratch:
    """Own bounded contrast work buffers within a serial geometry worker."""

    def __init__(self):
        """Allocate raster buffers lazily at the first measured source size."""
        self.size = (0, 0)
        self.buffer_capacity = 0
        self.histogram = np.empty((CELL_COUNT, 256), np.float32)
        self.color = np.empty((COLOR_SIDE, COLOR_SIDE, 3), np.uint8)
        self.lab = np.empty_like(self.color)
        self.color_tiles = self.color.reshape(GRID_SIDE, 4, GRID_SIDE, 4, 3)
        self.lab_tiles = self.lab.reshape(GRID_SIDE, 4, GRID_SIDE, 4, 3)
        self.rgb_mean = np.empty((GRID_SIDE, GRID_SIDE, 3), np.float32)
        self.rgb_min = np.empty(self.rgb_mean.shape, np.uint8)
        self.rgb_max = np.empty_like(self.rgb_min)
        self.rgb_span = np.empty_like(self.rgb_min)
        self.fine_color = np.empty((FINE_COLOR_SIDE, FINE_COLOR_SIDE, 3), np.uint8)
        self.fine_lab = np.empty_like(self.fine_color)
        self.fine_luma = np.empty(self.fine_color.shape[:2], np.uint8)
        self.fine_cells = self.fine_color.reshape(SUBGRID_SIDE, 4, SUBGRID_SIDE, 4, 3)
        self.fine_evidence = self.fine_lab.reshape(self.fine_cells.shape)

    def configure(self, size):
        """Rebind preview views when dimensions change and grow storage only as needed."""
        if self.size == size:
            return
        width, height = size
        shape = (height, width)
        count = width * height
        if count > self.buffer_capacity:
            self.buffers = np.empty((5, count), np.uint8)
            self.buffer_capacity = count
        self.preview, self.smooth, self.residual, self.mask, self.labels = (
            self.buffers[index, :count].reshape(shape) for index in range(5)
        )
        cell_height, cell_width = height // GRID_SIDE, width // GRID_SIDE
        self.cell_area = cell_height * cell_width
        index = 0
        for row in range(0, height, cell_height):
            for col in range(0, width, cell_width):
                self.labels[row:row + cell_height, col:col + cell_width] = index
                index += 1
        self.mask_cells = tuple(self.mask[row:row + cell_height, col:col + cell_width]
                                for row in range(0, height, cell_height) for col in range(0, width, cell_width))
        self.residual_cells = tuple(self.residual[row:row + cell_height, col:col + cell_width]
                                    for row in range(0, height, cell_height) for col in range(0, width, cell_width))
        positions = [(self.cell_area - 1) * fraction for fraction in (.1, .5, .9)]
        self.ranks = np.asarray([rank for position in positions
                                 for rank in (int(position), min(int(position) + 1, self.cell_area - 1))], np.float32)
        self.fractions = [position % 1 for position in positions]
        self.size = size

    def load(self, gray):
        """Smooth luminance and keep the absolute residual in one reusable raster."""
        width, height = self.size
        pixels = gray
        if gray.shape != (height, width):
            pixels = cv2.resize(gray, self.size, dst=self.preview, interpolation=cv2.INTER_AREA)
        cv2.medianBlur(pixels, 3, dst=self.smooth)
        cv2.GaussianBlur(self.smooth, (0, 0), 2.5, dst=self.residual)
        cv2.absdiff(self.smooth, self.residual, dst=self.residual)
        return pixels

    def clip_counts(self, pixels):
        """Count clipping and visible detail using one mask and the residual buffer."""
        cv2.inRange(pixels, 0, 9, dst=self.mask)
        shadows = [cv2.countNonZero(cell) for cell in self.mask_cells]
        cv2.inRange(pixels, 241, 255, dst=self.mask)
        highlights = [cv2.countNonZero(cell) for cell in self.mask_cells]
        cv2.inRange(pixels, 10, 240, dst=self.mask)
        cv2.threshold(self.residual, 5, 255, cv2.THRESH_BINARY, dst=self.residual)
        cv2.bitwise_and(self.residual, self.mask, dst=self.residual)
        detail = [cv2.countNonZero(cell) for cell in self.residual_cells]
        return shadows, highlights, detail

    def luminance_levels(self):
        """Build cumulative luminance frequencies for all cells in one histogram pass."""
        # Pixel counts fit exactly in float32 at the bounded preview size.
        cv2.calcHist([self.labels, self.smooth], [0, 1], None, [CELL_COUNT, 256],
                     [0., CELL_COUNT, 0., 256.], hist=self.histogram)
        np.cumsum(self.histogram, axis=1, out=self.histogram)


def interpolate(low, high, fraction):
    """Match NumPy's linear percentile interpolation, including boundary ranks."""
    delta = high - low
    return high - delta * (1. - fraction) if fraction >= .5 else low + delta * fraction


def color_statistics(mean, spread):
    """Serialize compact RGB means and ranges from BGR channel order."""
    return {"rgb": [round(float(value), 1) for value in mean[::-1]],
            "rgbSpread": spread[::-1].tolist()}


def color_children(cell):
    """Summarize four equal parts of a sampled 4×4 color cell in row-major order."""
    subcells = cell.reshape(2, 2, 2, 2, 3)
    means = subcells.mean(axis=(1, 3)).reshape(4, 3)
    spans = (subcells.max(axis=(1, 3)) - subcells.min(axis=(1, 3))).reshape(4, 3)
    return [color_statistics(mean, span) for mean, span in zip(means, spans)]


def color_boundary_evidence(tiles):
    """Measure a left/right step supported by three of the four parallel samples."""
    # Tile row, tile column, scan line, sample across the edge, channel.
    delta = tiles[..., :2, :].mean(axis=-2, dtype=np.float32)
    delta -= tiles[..., 2:, :].mean(axis=-2, dtype=np.float32)
    average = delta.mean(axis=-2)
    luma = np.abs(average[..., 0])
    chroma = average[..., 1:]
    strength_squared = np.einsum("...i,...i->...", chroma, chroma)
    support = np.einsum("...ji,...i->...j", delta[..., 1:], chroma)
    # Search adjacent pairs in case the boundary is offset from the middle of the cell.
    steps = np.subtract(tiles[..., :-1, :], tiles[..., 1:, :], dtype=np.float32)
    step_support = np.einsum("...jki,...i->...jk", steps[..., 1:], chroma)
    minimum_support = .65 * strength_squared[..., None]
    # Require a sharp step within one sample of the same offset on three parallel scan lines.
    coherent = ((support >= minimum_support)[..., None] & (step_support >= minimum_support[..., None])
                & (np.abs(delta[..., 0]) <= 18)[..., None] & (np.abs(steps[..., 0]) <= 22))
    nearby = coherent[..., :-1] | coherent[..., 1:]
    eligible = ((luma <= MAX_BOUNDARY_LUMA_DELTA)
                & (strength_squared >= MIN_BOUNDARY_CHROMA_DELTA ** 2)
                & np.any(np.count_nonzero(nearby, axis=-2) >= 3, axis=-1))
    return luma, np.where(eligible, strength_squared, 0)


def fine_color_boundaries(bgr, scratch):
    """Rank up to four local chroma edges using a single bounded color preview."""
    size = (FINE_COLOR_SIDE, FINE_COLOR_SIDE)
    cv2.resize(bgr, size, dst=scratch.fine_color, interpolation=cv2.INTER_AREA)
    cv2.cvtColor(scratch.fine_color, cv2.COLOR_BGR2LAB, dst=scratch.fine_lab)
    cv2.cvtColor(scratch.fine_color, cv2.COLOR_BGR2GRAY, dst=scratch.fine_luma)
    # Gate on the Studio's grayscale brightness and compare Lab a/b independently.
    scratch.fine_lab[..., 0] = scratch.fine_luma
    tiles = scratch.fine_evidence.transpose(0, 2, 1, 3, 4)
    vertical_luma, vertical = color_boundary_evidence(tiles)
    horizontal_luma, horizontal = color_boundary_evidence(tiles.swapaxes(2, 3))
    scores = np.maximum(vertical, horizontal).ravel()
    candidates = np.flatnonzero(scores)
    for index in candidates[np.argsort(-scores[candidates], kind="stable")[:MAX_FINE_SPLITS]]:
        row, col = divmod(int(index), SUBGRID_SIDE)
        vertical_wins = vertical[row, col] >= horizontal[row, col]
        luma = vertical_luma if vertical_wins else horizontal_luma
        yield row, col, {"axis": "vertical" if vertical_wins else "horizontal",
                         "lumaDelta": round(float(luma[row, col]), 1),
                         "chromaDelta": round(float(np.sqrt(scores[index])), 1)}


def color_cells(bgr, cells, scratch):
    """Preserve coarse transitions and add one level at qualified color boundaries."""
    cv2.resize(bgr, (COLOR_SIDE, COLOR_SIDE), dst=scratch.color, interpolation=cv2.INTER_AREA)
    cv2.cvtColor(scratch.color, cv2.COLOR_BGR2LAB, dst=scratch.lab)
    scratch.color_tiles.mean(axis=(1, 3), dtype=np.float32, out=scratch.rgb_mean)
    scratch.color_tiles.min(axis=(1, 3), out=scratch.rgb_min)
    scratch.color_tiles.max(axis=(1, 3), out=scratch.rgb_max)
    np.subtract(scratch.rgb_max, scratch.rgb_min, out=scratch.rgb_span)
    lab = scratch.lab_tiles
    # Compare area averages of the two halves along each axis to suppress isolated pixels.
    left_right = lab[:, :, :, :2].mean(axis=(1, 3)) - lab[:, :, :, 2:].mean(axis=(1, 3))
    top_bottom = lab[:, :2].mean(axis=(1, 3)) - lab[:, 2:].mean(axis=(1, 3))
    scores = np.maximum(lab_distance_squared(left_right), lab_distance_squared(top_bottom)).ravel()
    for index, cell in enumerate(cells):
        row, col = divmod(index, GRID_SIDE)
        cell.update(color_statistics(scratch.rgb_mean[row, col], scratch.rgb_span[row, col]))
    candidates = np.flatnonzero(scores >= 11 ** 2)
    ranked = candidates[np.argsort(-scores[candidates], kind="stable")]
    # Below this source size a 16×16 equivalent subdivision has too little support.
    fine = list(fine_color_boundaries(bgr, scratch)) if min(bgr.shape[:2]) >= FINE_COLOR_SIDE else []
    parents = dict.fromkeys((row // 2) * GRID_SIDE + col // 2 for row, col, _ in fine)
    parents.update(dict.fromkeys(ranked[:MAX_SPLIT_CELLS]))
    for index in list(parents)[:MAX_SPLIT_CELLS]:
        row, col = divmod(index, GRID_SIDE)
        cells[index]["children"] = color_children(scratch.color_tiles[row, :, col, :])
    for row, col, boundary in fine:
        parent = cells[(row // 2) * GRID_SIDE + col // 2]
        child = parent["children"][(row % 2) * 2 + col % 2]
        child["colorBoundary"] = boundary
        child["children"] = color_children(scratch.fine_cells[row, :, col, :])


def lab_distance_squared(delta):
    """Approximate squared CIELAB distance using OpenCV's packed lightness scale."""
    return (delta[..., 0] / 2.55) ** 2 + delta[..., 1] ** 2 + delta[..., 2] ** 2


def measure_contrast_grid(gray, bounds, *, bgr=None, scratch=None):
    """Report local luminance and clipping/detail fractions without changing the source.

    Pass a worker-owned scratch instance to reuse pixel buffers across frames.
    """
    if scratch is None:
        scratch = ContrastScratch()
    scratch.configure(preview_size(gray))
    pixels = scratch.load(gray)
    shadows, highlights, detail = scratch.clip_counts(pixels)
    scratch.luminance_levels()
    cells = []
    for sample, shadow, highlight, texture in zip(scratch.histogram, shadows, highlights, detail):
        ranks = sample.searchsorted(scratch.ranks, side="right").tolist()
        low, middle, high = (interpolate(ranks[index], ranks[index + 1], fraction)
                             for index, fraction in zip((0, 2, 4), scratch.fractions))
        cells.append({"lumaP10": round(low, 1), "lumaP50": round(middle, 1), "lumaP90": round(high, 1),
                      "shadowClip": round(shadow / scratch.cell_area, 3),
                      "highlightClip": round(highlight / scratch.cell_area, 3),
                      "detail": round(texture / scratch.cell_area, 3)})
    if bgr is not None:
        color_cells(bgr, cells, scratch)
    return {"columns": GRID_SIDE, "rows": GRID_SIDE, "bounds": bounds, "cells": cells}
