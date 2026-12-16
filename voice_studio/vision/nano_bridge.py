"""Keep NanoDet's first shuffle on the same MPS stream as its batched suffix.

The host compares the input frames it already owns. The kernels only see device
tensors. One instance serves one ordered stream and retains its last feature maps.
"""
import ctypes as ct
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from voice_studio.vision.nano_gpu import MAX_BATCH
from voice_studio.vision.nano_metal import ALL, FEATURES, INPUT, NATIVE, TILES, _filters


def _compare():
    """Bind the stateless v9 halo test, with no dependence on an in-flight GPU frame."""
    lib = ct.CDLL(str(NATIVE / "build/libnano.dylib"))
    image = np.ctypeslib.ndpointer(np.float32, shape=INPUT[1:], flags="C_CONTIGUOUS, ALIGNED")
    ids = np.ctypeslib.ndpointer(np.uint32, shape=(TILES,), flags="C_CONTIGUOUS, ALIGNED, WRITEABLE")
    lib.nano_compare_169.argtypes = [image, image, ids]
    lib.nano_compare_169.restype = ct.c_int
    return lib.nano_compare_169


def _pack(torch, weights):
    """Transpose the pinned OIHW kernels into the four-output lanes used by v9."""
    raw = _filters(Path(weights).read_bytes())
    packed = []
    offset = 0
    for channels, taps in ((24, 27), (24, 9), (58, 24), (58, 24), (58, 9), (58, 58)):
        padded = (channels + 3) & ~3
        width = 60 if taps == 58 else taps
        values = np.zeros((padded, width), np.float32)
        end = offset + channels * taps
        values[:channels, :taps] = raw[offset:end].reshape(channels, taps)
        bias = np.zeros(padded, np.float32)
        bias[:channels] = raw[end:end+channels]
        offset = end + channels
        blocks = values.reshape(-1, 4, width).transpose(0, 2, 1)
        packed.append(torch.from_numpy(np.concatenate((blocks.ravel(), bias))).to("mps"))
    return packed


class DeviceBridge:
    """Write shuffled features directly into persistent MPS batch rows."""

    def __init__(self, weights):
        """Compile the same Metal source and allocate one private workspace per stream."""
        import torch
        self.torch = torch
        self.compare = _compare()
        source = (NATIVE / "prefix.metal").read_text(encoding="utf-8")
        self.ops = torch.mps.compile_shader("#define NANO_MPS 1\n" + source)
        self.weights = _pack(torch, weights)
        self.work = []
        for channels, side in ((24, 208), (24, 104), (24, 52), (60, 104), (60, 52)):
            self.work.append(torch.empty((channels, side, side), dtype=torch.float32, device="mps"))
        self.maps = torch.empty((MAX_BATCH, *FEATURES[1:]), dtype=torch.float32, device="mps")
        self.staging = np.empty(MAX_BATCH * (np.prod(INPUT) + TILES), np.float32)
        self.reset()

    def reset(self):
        """Require a full first frame before any partial update on a new stream."""
        self.previous = self.last_index = None

    def _dispatch(self, image, ids, count, output):
        """Queue seven ordered kernels without waiting between frames or branches."""
        stem, pooled, left, expanded, right = self.work
        w, op = self.weights, self.ops
        coarse = count * 16
        group = (128, 1)
        op.stem(image, stem, w[0], ids, threads=(count * 256, 6), group_size=group)
        op.pool(stem, pooled, ids, threads=(count * 64, 6), group_size=group)
        op.depthwise(pooled, left, w[1], ids, threads=(coarse, 6), group_size=group)
        op.finish_branch(left, output, w[2], ids, 0, threads=(coarse, 15), group_size=group)
        op.expand_channels(pooled, expanded, w[3], ids, threads=(count * 64, 15), group_size=group)
        op.depthwise(expanded, right, w[4], ids, threads=(coarse, 15), group_size=group)
        op.finish_branch(right, output, w[5], ids, 1, threads=(coarse, 15), group_size=group)

    def _plan(self, batch, ids, stats):
        """Schedule exact changed tiles without synchronizing GPU timestamps."""
        start = perf_counter_ns()
        counts = []
        previous = self.previous
        for index, image in enumerate(batch):
            if previous is None:
                count = TILES
                ids[index] = ALL
            else:
                count = self.compare(previous, image, ids[index])
                if not 0 <= count <= TILES:
                    raise RuntimeError("Invalid Metal tile count")
            counts.append(count)
            previous = image
        stats["diff_ns"] += perf_counter_ns() - start
        return counts

    def encode(self, batch, stats):
        """Upload pixels and tile ids together, then queue the entire batch without a wait."""
        # Complete the input transfer before the caller can recycle its NumPy slots.
        # Nonblocking uploads from borrowed storage can outlive that storage.
        size = batch.size
        packet = self.staging[:size + len(batch) * TILES]
        # Use aligned staging views even for a contiguous but unaligned caller.
        snapshot = packet[:size].reshape(batch.shape)
        snapshot[:] = batch
        ids = packet[size:].view(np.uint32).reshape(len(batch), TILES)
        counts = self._plan(snapshot, ids, stats)
        uploaded = self.torch.from_numpy(packet).to("mps")
        images = uploaded[:size].view(batch.shape)
        tiles = uploaded[size:].view(len(batch), TILES)
        for index, count in enumerate(counts):
            if count < TILES and self.last_index != index:
                # Seed untouched tiles from the preceding frame, never through host memory.
                self.maps[index].copy_(self.maps[self.last_index])
            if count:
                self._dispatch(images[index], tiles[index], count, self.maps[index])
                stats["tiles"] += count
                stats["candidates"] += int(count < TILES)
                stats["device_full" if count == TILES else "device_partial"] += 1
            else:
                stats["repeats"] += 1
            self.last_index = index
        self.previous = snapshot[-1].copy()
        return self.maps[:len(batch)]

    def qualify(self, net):
        """Check sparse edits, batch offsets, repeat routing and the fused channel order."""
        x = np.random.default_rng(1609).standard_normal(INPUT, dtype=np.float32)
        batch = np.repeat(x, 3, axis=0)
        batch[1:, :, 31, 31] += .25
        stats = dict.fromkeys(("tiles", "diff_ns", "device_full", "device_partial", "candidates", "repeats"), 0)
        result = self.encode(batch, stats)
        if stats["device_partial"] != 1 or stats["repeats"] != 1:
            raise ValueError("Invalid sparse MPS schedule")
        actual = net.packed_from_device(result).cpu().numpy()
        expected = net.packed(batch).cpu().numpy()
        if not np.allclose(actual, expected, atol=1e-4, rtol=1e-4):
            raise ValueError("Metal device prefix failed qualification")
        sparse = result[1:].cpu().numpy()
        self.reset()
        full = self.encode(batch[1:2], stats).cpu().numpy()
        if not np.array_equal(sparse[0], full[0]) or not np.array_equal(sparse[1], full[0]):
            raise ValueError("Sparse device frontier differs from fresh Metal")
        self.reset()
