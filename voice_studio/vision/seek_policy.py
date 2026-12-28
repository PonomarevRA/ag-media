"""Choose continuation or an independent seek for each requested video frame."""
from bisect import bisect_right
import os


class SeekPolicy:
    """Model the cost of decoding intervening frames in one reader's own clock."""

    def __init__(self, keys):
        """Keep timing samples and the keyframe index local to this source."""
        self.keys = keys
        self.prior = None
        self.frame_us = self.restart_us = None
        self.predicted_savings = 0
        try:
            self.busy = os.getloadavg()[0] > 1.5 * (os.cpu_count() or 1)
        except (AttributeError, OSError):
            self.busy = False

    def _replay(self, index):
        """Count display positions from a newer key, including the key itself."""
        key = bisect_right(self.keys, index) - 1
        if key < 0 or self.keys[key] <= self.prior:
            return None
        return index - self.keys[key] + 1

    def seek(self, index):
        """Do not flush within a GOP. Allow headroom for reorder delay and noisy estimates."""
        if self.prior is None or index < self.prior:
            return True
        replay = self._replay(index)
        if replay is None:
            return False
        advance = index - self.prior
        if self.frame_us is None:
            # A cold seek costs more than reading the next few frames in sequence.
            return advance - replay > (4 if self.busy else 8)
        penalty = self.restart_us if self.restart_us is not None else 6 * self.frame_us
        streaming = self.frame_us * advance
        separate = self.frame_us * replay + penalty
        return separate < streaming * (.9 if self.busy else .8)

    def observe(self, index, jumped, count, decode_us):
        """Ignore first startup. Update the marginal cost from completed reads only."""
        if self.prior is not None and index > self.prior and decode_us > 0 and count > 0:
            # Non-reference pictures may never surface. Price both paths per
            # display interval rather than dividing by the number of outputs.
            advance = index - self.prior
            if not jumped:
                self.frame_us = self._smooth(self.frame_us, decode_us / advance)
            else:
                replay = self._replay(index)
                if replay is not None:
                    self.predicted_savings += advance - replay
                    if self.frame_us is not None:
                        delay = max(0, decode_us - self.frame_us * replay)
                        self.restart_us = self._smooth(self.restart_us, delay)
        self.prior = index

    @staticmethod
    def _smooth(prior, value):
        """Adapt to contention while retaining three quarters of the prior estimate."""
        return value if prior is None else .75 * prior + .25 * value
