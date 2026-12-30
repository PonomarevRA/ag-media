"""Limit synchronous PP-OCR inference without changing normalized line tensors."""

import os

import numpy as np


def _chunk_size(count, width):
    """Budget padded columns across all 48-pixel-high lines in a single call."""
    raw = os.getenv("AG_CONTAINER_REC_COLUMNS", "0")
    if not raw.isdecimal():
        raise ValueError("AG_CONTAINER_REC_COLUMNS must be a nonnegative integer")
    budget = int(raw)
    if not budget:
        return count
    # A single oversized line must still be recognized at the original width.
    return max(1, budget // width)


def _decode_chunk(rec, tensors, ratios, maximum, stats, split):
    """Release the stacked input and predictions before allocating the next chunk."""
    batch = tensors if isinstance(tensors, np.ndarray) else np.stack(tensors)
    if stats is not None:
        pixels = len(batch) * batch.shape[-1]
        stats["rec_peak_pixels"] = max(stats.get("rec_peak_pixels", 0), pixels)
        stats["rec_calls"] = stats.get("rec_calls", 0) + 1
        stats["rec_splits"] = stats.get("rec_splits", 0) + int(split)
    predictions = rec.session.infer_argmax(batch)
    lines, _ = rec.postprocess_op(
        predictions, False, wh_ratio_list=ratios, max_wh_ratio=maximum,
    )
    if len(lines) != len(batch):
        raise ValueError("Expected one REC result per input line")
    return lines


def recognize_tensors(rec, tensors, ratios, maximum, stats=None):
    """Decode a padded NCHW array or list of CHW lines in order.

    Keep the full batch's maximum aspect ratio for every CTC call. Optional
    counters accumulate attempted calls, extra calls and peak padded columns.
    """
    count = len(tensors)
    if not count:
        return []
    size = _chunk_size(count, tensors[0].shape[-1])
    if size >= count:
        return _decode_chunk(rec, tensors, ratios, maximum, stats, False)
    lines = []
    for start in range(0, count, size):
        part = slice(start, start + size)
        lines.extend(_decode_chunk(rec, tensors[part], ratios[part], maximum, stats, start > 0))
    return lines
