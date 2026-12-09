"""Measure one dominant texture axis per cell of a bounded luminance preview."""

from math import atan2, degrees, hypot, sqrt

import cv2
import numpy as np

from voice_studio.vision.frame_contrast import GRID_SIDE, preview_size


MIN_STRENGTH = .015
MIN_COHERENCE = .30
SOBEL_SCALE = 1 / (4 * 255)
FINE_SIDE = GRID_SIDE * 2
MAX_SPLIT_CELLS = 8


class TextureGridScratch:
    """Reuse the preview, gradients and tensor workspace within a geometry worker."""

    def __init__(self):
        """Initialize fixed-size accumulators and defer raster allocation until use."""
        self.size = (0, 0)
        self.capacity = 0
        self.moments = np.empty((3, GRID_SIDE, GRID_SIDE), dtype=np.float64)
        self.fine_moments = np.empty((3, FINE_SIDE, FINE_SIDE), dtype=np.float64)
        self.parent_blocks = self.fine_moments.reshape(3, GRID_SIDE, 2, GRID_SIDE, 2)
        self.parent_axes = tuple(self.moments.reshape(3, -1))
        self.fine_axes = tuple(self.fine_moments.reshape(3, -1))
        self.child_values = [[None, 0., 0.] for _ in range(FINE_SIDE ** 2)]
        self.parent_values = [None, 0., 0.]
        self.quadrants = tuple(
            tuple((2 * row + dy) * FINE_SIDE + 2 * col + dx for dy in range(2) for dx in range(2))
            for row in range(GRID_SIDE) for col in range(GRID_SIDE)
        )
        self.split_scores = [0.] * (GRID_SIDE ** 2)
        self.split_order = list(range(GRID_SIDE ** 2))

    def configure(self, size):
        """Allocate when the preview grows and bind views on resolution changes."""
        if self.size == size:
            return
        width, height = size
        count = width * height
        if count > self.capacity:
            self.preview_buffer = np.empty(count, dtype=np.uint8)
            self.tensor_buffers = np.empty((3, count), dtype=np.float32)
            self.capacity = count
        shape = (height, width)
        self.preview = self.preview_buffer[:count].reshape(shape)
        self.gx, self.gy, self.product = (
            storage[:count].reshape(shape) for storage in self.tensor_buffers)
        self.product_cells = self.product.reshape(FINE_SIDE, height // FINE_SIDE,
                                                  FINE_SIDE, width // FINE_SIDE)
        self.size = size

    def measure(self, gray, pixel_scale, interior=None):
        """Accumulate squared derivatives and cross-products in source-axis units."""
        height, width = gray.shape
        pixels = gray
        if (width, height) != self.size:
            pixels = cv2.resize(gray, self.size, dst=self.preview, interpolation=cv2.INTER_AREA)
        # Resizes are nearly isotropic. Correct the small aspect error in the gradient basis
        # and keep the normalization symmetric so equally scaled frames give comparable strength.
        ratio = (width * self.size[1] * pixel_scale[0]) / (height * self.size[0] * pixel_scale[1])
        correction = sqrt(ratio)
        cv2.Sobel(pixels, cv2.CV_32F, 1, 0, dst=self.gx, scale=SOBEL_SCALE / correction)
        cv2.Sobel(pixels, cv2.CV_32F, 0, 1, dst=self.gy, scale=SOBEL_SCALE * correction)
        if interior is not None:
            cover = interior if interior.shape == pixels.shape else cv2.resize(
                interior, self.size, interpolation=cv2.INTER_AREA)
            # Sobel must not see pixels outside the valid crop, including at a mask boundary.
            supported = cv2.erode(cover, np.ones((3, 3), np.uint8),
                                  borderType=cv2.BORDER_CONSTANT, borderValue=0) == 255
            np.multiply(self.gx, supported, out=self.gx)
            np.multiply(self.gy, supported, out=self.gy)
        for out, (first, second) in zip(self.fine_moments,
                                        ((self.gx, self.gx), (self.gy, self.gy), (self.gx, self.gy))):
            cv2.multiply(first, second, dst=self.product)
            self.product_cells.mean(axis=(1, 3), dtype=np.float64, out=out)
        self.parent_blocks.mean(axis=(2, 4), out=self.moments)


def texture_values(xx, yy, xy, output):
    """Write the rounded axis, coherence and RMS strength into a reusable cell."""
    energy = xx + yy
    strength = min(1., sqrt(energy))
    coherence = min(1., hypot(xx - yy, 2 * xy) / energy) if energy else 0.
    angle = None
    if strength >= MIN_STRENGTH and coherence >= MIN_COHERENCE:
        # The dominant eigenvector is the normal to the texture. Turn it by 90°
        # and report the tangent as an undirected axis in [-90°, 90°).
        normal = degrees(atan2(2 * xy, xx - yy)) / 2
        angle = round((normal + 180) % 180 - 90, 1)
        if angle == 90:
            angle = -90.
    output[0] = angle
    output[1] = round(coherence, 3)
    output[2] = round(strength, 3)


def texture_cell(values):
    """Snapshot measured values without exposing storage reused on the next frame."""
    angle, coherence, strength = values
    return {"angleDeg": angle, "coherence": coherence, "strength": strength}


def split_score(values, indices):
    """Prefer distinct axes or a strong edge next to a largely unstructured area."""
    strongest, weakest = 0., 1.
    for index in indices:
        strength = values[index][2]
        if strength > strongest:
            strongest = strength
        if strength < weakest:
            weakest = strength
    threshold = strongest * .30
    edge = strongest >= .050 and weakest <= .32 * strongest
    for position, index in enumerate(indices):
        angle, _, strength = values[index]
        if angle is None or strength < threshold:
            continue
        if edge:
            return strongest
        for other_position in range(position + 1, len(indices)):
            other_angle, _, other_strength = values[indices[other_position]]
            if other_angle is not None and other_strength >= threshold:
                if abs((angle - other_angle + 90.) % 180. - 90.) >= 24.:
                    return strongest
    return 0.


def measure_texture_grid(gray, bounds, *, scratch=None, pixel_scale=(1., 1.), interior=None):
    """Return a 4×4 grid with one bounded level of row-major subdivision where useful."""
    scratch = TextureGridScratch() if scratch is None else scratch
    # Equal child areas let both levels reuse the same normalized gradient moments.
    size = tuple(max(FINE_SIDE, round(side / FINE_SIDE) * FINE_SIDE) for side in preview_size(gray))
    scratch.configure(size)
    scratch.measure(gray, pixel_scale, interior)
    cells = []
    for moments in zip(*scratch.parent_axes):
        texture_values(*moments, scratch.parent_values)
        cells.append(texture_cell(scratch.parent_values))
    for index, moments in enumerate(zip(*scratch.fine_axes)):
        texture_values(*moments, scratch.child_values[index])
    for index, quadrants in enumerate(scratch.quadrants):
        scratch.split_scores[index] = split_score(scratch.child_values, quadrants)
        scratch.split_order[index] = index
    # Stable sorting preserves row-major priority for equally strong subdivisions.
    scratch.split_order.sort(key=scratch.split_scores.__getitem__, reverse=True)
    for position in range(MAX_SPLIT_CELLS):
        index = scratch.split_order[position]
        if not scratch.split_scores[index]:
            break
        cells[index]["children"] = [texture_cell(scratch.child_values[child]) for child in scratch.quadrants[index]]
    return {"columns": GRID_SIDE, "rows": GRID_SIDE, "bounds": bounds, "cells": cells}
