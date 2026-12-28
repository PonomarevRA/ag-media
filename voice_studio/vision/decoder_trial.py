"""Qualify Metal against the CPU on actual requests before adopting a decoder."""
import os
import subprocess
import sys
from time import monotonic

import numpy as np

from voice_studio.inference_pilot import event
from voice_studio.vision.selective_video import SelectiveReader


def allow_trial():
    """Explicit device restrictions and tight host budgets take precedence."""
    try:
        mib = int(os.getenv("AG_DAG_RSS_MIB", "0"))
    except ValueError:
        return False
    return (sys.platform == "darwin" and os.getenv("AG_MEDIA_PILOT_DEVICE", "auto") not in {"off", "cpu"}
            and os.getenv("AG_DAG_GPU_BGR") == "1" and (mib == 0 or mib >= 3200))


def choose(cpu, metal, identical):
    """Startup was paid for both candidates. Compare remaining warm work with a 5% margin."""
    if not identical or len(cpu) != 3 or len(metal) != 3:
        return "cpu"
    baseline = cpu[1] + cpu[2]
    contender = metal[1] + metal[2]
    return "metal" if contender < .95 * baseline else "cpu"


class DecoderTrial:
    """Sample the same three source positions once per worker and source."""

    def __init__(self, path, source, formats, clock):
        """Open the second backend lazily and release it immediately on failure."""
        self.args = path, source, formats, clock
        self.gpu = None
        self.cpu_times = []
        self.gpu_times = []

    def close(self):
        """Unsuccessful probes never contribute additional demanded frames."""
        if self.gpu:
            self.gpu.close(report=False)
            self.gpu = None

    def compare(self, cpu, index, image, deadline, elapsed):
        """Return the winning reader, the verified image and whether sampling is complete."""
        self.cpu_times.append(elapsed)
        limit = min(monotonic() + 1.5, deadline - .25)
        try:
            if monotonic() >= limit:
                raise TimeoutError("No budget for another decoder")
            start = monotonic()
            if not self.gpu:
                self.gpu = SelectiveReader(*self.args, "metal", adaptive=True)
            candidate = self.gpu.request(index, limit)
            self.gpu_times.append(round((monotonic() - start) * 1e6))
            identical = np.array_equal(image, candidate)
        except (ValueError, OSError, subprocess.SubprocessError, MemoryError):
            identical = False
        if identical and len(self.cpu_times) < 3:
            return cpu, image, False

        winner = choose(self.cpu_times, self.gpu_times, identical)
        event("decoder_choice", selected=winner, matched=identical,
              cpu_us=self.cpu_times, metal_us=self.gpu_times)
        if winner == "metal":
            cpu.close(report=False)
            gpu, self.gpu = self.gpu, None
            gpu.reference_reads = len(self.cpu_times) - 1
            return gpu, candidate, True
        self.close()
        return cpu, image, True
