"""Execute independent Light-ASD tracks in shared temporal batches without padding."""
from collections import defaultdict

import numpy as np
import torch

from voice_studio.workers.asd_compute import DeviceScorer, windows
from voice_studio.workers.asd_edges import HALO, MAX_FRAMES, RADIUS, visual_blocks


def _groups(items):
    """Only stack equally long clips and cap each tensor at the normal 150 frames."""
    lengths = defaultdict(list)
    for key in items:
        lane, start, end = key
        lengths[end - start].append(key)
    for length, rows in lengths.items():
        width = MAX_FRAMES // length
        for offset in range(0, len(rows), width):
            yield rows[offset:offset + width]


def _visual_plan(lane, count, votes):
    """Encode continuous blocks and only the two affected sides of each vote seam."""
    for start, end, _, _ in visual_blocks(count):
        yield lane, start, end
    for start, end in votes:
        if end - start < HALO:
            yield lane, start, end
            continue
        if start:
            yield lane, start, start + HALO
        if end < count:
            yield lane, end - HALO, end


def _restore(features, lane, count, votes):
    """Copy six edge rows from clips with the original zero-padded vote boundary."""
    parts = []
    for start, end, left, right in visual_blocks(count):
        parts.append(features[lane, start, end][left-start:right-start])
    base = torch.cat(parts)
    for start, end in votes:
        if end - start < HALO:
            yield (lane, start, end), features[lane, start, end]
            continue
        current = base[start:end].clone()
        if start:
            current[:RADIUS] = features[lane, start, start + HALO][:RADIUS]
        if end < count:
            current[-RADIUS:] = features[lane, end - HALO, end][-RADIUS:]
        yield (lane, start, end), current


class TensorScorer:
    """Keep a qualified FP32 model and batch compatible clips from several connections."""

    def __init__(self, network, classifier, device):
        """Use the CPU recurrent head on MPS where short GRU dispatches dominate."""
        self.scorer = DeviceScorer(network, classifier, device, "fp32", hybrid=device == "mps")
        self.device = device
        self.merged = 0

    def _encode(self, tracks, tasks):
        """Run the GPU frontend on independent rows. Read back all MPS features together."""
        packed, positions = [], {}
        cursor = 0
        for group in _groups(tasks):
            images = np.stack([tracks[lane][0][a:b] for lane, a, b in group])
            pixels = torch.from_numpy(images).to(self.device, dtype=torch.float32)
            batch = self.scorer.model.forward_visual_frontend(pixels)
            packed.append(batch.flatten(0, 1))
            self.merged += int(len({key[0] for key in group}) > 1)
            for key in group:
                width = key[2] - key[1]
                positions[key] = slice(cursor, cursor + width)
                cursor += width
        features = torch.cat(packed).to(self.scorer.head_device)
        return {key: features[span] for key, span in positions.items()}

    def _head(self, tracks, clips):
        """Preserve each GRU sequence on its own batch axis and split results by track."""
        scores = {}
        for group in _groups(clips):
            samples = np.stack([tracks[lane][1][4*a:4*b] for lane, a, b in group])
            audio = torch.from_numpy(samples).to(self.scorer.head_device, dtype=torch.float32)
            sound = self.scorer.model.forward_audio_frontend(audio)
            visual = torch.stack([clips[key] for key in group])
            hidden = self.scorer.model.forward_audio_visual_backend(sound, visual)
            values = self.scorer.fc(hidden)[:, 1].reshape(len(group), -1)
            scores.update(zip(group, values.unbind(), strict=True))
        return scores

    @torch.inference_mode()
    def score(self, tracks):
        """Reuse the exact six votes and average in the original frame and vote order."""
        self.merged = 0
        if len(tracks) == 1:
            return [self.scorer.score(*tracks[0])]
        schedules = [windows(len(video)) for video, _ in tracks]
        votes = [dict.fromkeys(key for vote in schedule for key in vote) for schedule in schedules]
        tasks = {}
        for lane, (video, _) in enumerate(tracks):
            tasks.update(dict.fromkeys(_visual_plan(lane, len(video), votes[lane])))
        features = self._encode(tracks, tasks)
        clips = {}
        for lane, (video, _) in enumerate(tracks):
            clips.update(_restore(features, lane, len(video), votes[lane]))
        scores = self._head(tracks, clips)
        result = []
        for lane, schedule in enumerate(schedules):
            rows = [torch.cat([scores[lane, a, b] for a, b in vote]) for vote in schedule]
            result.append(torch.stack(rows).float().cpu().numpy().mean(axis=0, dtype=np.float64))
        return result

    def qualify(self, network, classifier, margin):
        """Require agreement with CPU on a short tail, dissimilar rows and multiple seams."""
        rng = np.random.default_rng(429)
        tracks = [(rng.integers(0, 256, (n, 112, 112), dtype=np.uint8),
                   rng.standard_normal((4*n, 13), dtype=np.float32)) for n in (28, 52)]
        cpu = DeviceScorer(network, classifier, "cpu", "fp32")
        for inputs, scores in zip(tracks, self.score(tracks), strict=True):
            if not np.allclose(scores, cpu.score(*inputs), atol=margin, rtol=0):
                raise ValueError("Batched Light-ASD disagrees with CPU")
