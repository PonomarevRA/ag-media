"""Share Light-ASD visual activations without leaking evidence across vote boundaries."""

import torch

# Three centered temporal convolutions with maximum kernel width five.
STEP = 25
RADIUS = 6
MAX_FRAMES = STEP * 6
STRIDE = MAX_FRAMES - STEP
HALO = 2 * RADIUS


def visual_blocks(count):
    """Keep vote boundaries aligned to 25 frames and at least 12 inputs from artificial edges."""
    for start in range(0, count, STRIDE):
        end = min(start + MAX_FRAMES, count)
        left = start + HALO if start else 0
        right = start + STRIDE + HALO if end < count else end
        yield start, end, left, right
        if end == count:
            return


def _boundaries(start, end, count):
    """Locate both sides of every internal cut except short terminal clips scored directly."""
    sides = []
    for cut in range(STEP, end - start, STEP):
        sides.append((cut, False))
        if start + cut + HALO <= count:
            sides.append((cut, True))
    return sides


def _edge_rows(before, bounds, radius, previous):
    """Take only inputs affected by a seam, adding two context frames for this block."""
    width = radius + 2
    pieces = []
    for cut, left in bounds:
        first = cut if left else cut - width
        pieces.append(before[:, :, first:first + width])
    patch = torch.cat(pieces)
    if previous is not None:
        # The previous layer already computed the correct edge with zero padding.
        # Its unaffected interior comes directly from the whole-track activations.
        for i, (_, left) in enumerate(bounds):
            region = slice(0, radius - 2) if left else slice(2 - radius, None)
            patch[i, :, region] = previous[i, :, region]
    return patch


def _visual_block(model, video, bounds):
    """Compute one full block with 4, 6 and 8 frame repairs in independent batch lanes."""
    base = (video.unsqueeze(1) / 255 - 0.4161) / 0.1688
    edges = None
    layers = ((model.block1, model.pool1), (model.block2, model.pool2), (model.block3, None))
    for level, (block, pool) in enumerate(layers, 1):
        if bounds:
            patch = _edge_rows(base, bounds, 2 * level, edges)
            edges = block(patch)
        base = block(base)
        if pool is not None:
            base = pool(base)
            if bounds:
                edges = pool(edges)
    # The pinned model's final adaptive max pool has output size 1 x 1.
    if bounds:
        edges = edges.amax((-1, -2)).transpose(1, 2)
    return base.amax((-1, -2)).transpose(1, 2), edges


def shared_visual(model, video, buffer):
    """Return continuous track embeddings and exact left/right corrections keyed by frame."""
    count = len(video)
    parts, edges = [], {}
    for start, end, left, right in visual_blocks(count):
        bounds = _boundaries(start, end, count)
        view = buffer[:, :end - start]
        view[0].copy_(torch.from_numpy(video[start:end]))
        full, patch = _visual_block(model.visualEncoder, view, bounds)
        parts.append(full[:, left - start:right - start])
        for i, (cut, is_left) in enumerate(bounds):
            section = slice(0, RADIUS) if is_left else slice(-RADIUS, None)
            edges[start + cut, is_left] = patch[i:i + 1, section]
    return torch.cat(parts, dim=1), edges


def embeddings(model, video, schedule, buffer):
    """Restore true vote edges and handle overlapping halos of the final short window."""
    base, edges = shared_visual(model, video, buffer)
    result = {}
    for start, end in dict.fromkeys(pair for vote in schedule for pair in vote):
        if start and end - start < HALO:
            view = buffer[:, :end - start]
            view[0].copy_(torch.from_numpy(video[start:end]))
            result[start, end] = model.forward_visual_frontend(view)
            continue
        current = base[:, start:end].clone()
        if start:
            current[:, :RADIUS] = edges[start, True]
        if end < len(video):
            current[:, -RADIUS:] = edges[end, False]
        result[start, end] = current
    return result
