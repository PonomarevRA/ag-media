"""Checks for the optional, fail-closed local-change veto."""
import json
from unittest import TestCase, skipIf
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError as error:
    if error.name != "numpy":
        raise
    np = None
else:
    from voice_studio.vision.feature_change import ChangeHead, PARAMETERS, FEATURES


@skipIf(np is None, "Requires the optional vision runtime")
class ChangeTests(TestCase):
    """A weak or invalid signal must never become a standalone skip decision."""

    def test_local_change_is_symmetric_for_read_only_inputs(self):
        """Check both text appearance and disappearance on a single activated cell."""
        head = ChangeHead()
        stable = np.zeros(FEATURES, dtype=np.float32)
        flash = stable.copy()
        flash[0, :, 21, 40] = 1
        stable.flags.writeable = flash.flags.writeable = False
        self.assertIs(head.changed(stable, stable), False)
        self.assertIs(head.changed(stable, flash), True)
        self.assertIs(head.changed(flash, stable), True)

    def test_invalid_inputs(self):
        """Reject malformed or nonfinite tensors on either side of the pair."""
        head = ChangeHead()
        valid = np.zeros(FEATURES, dtype=np.float32)
        for invalid in (None, valid[0], valid.astype(np.float16),
                        np.full_like(valid, np.nan), np.full_like(valid, np.inf)):
            with self.assertRaises(ValueError):
                head.changed(valid, invalid)
            with self.assertRaises(ValueError):
                head.changed(invalid, valid)

    def test_unavailable_or_mismatched_parameters(self):
        """Surface errors as ValueError for the caller's full-inference fallback."""
        cfg = json.loads(PARAMETERS.read_text())
        with patch("voice_studio.vision.feature_change.PARAMETERS") as path:
            for field, value in (("frontier", ""), ("model_sha256", ""), ("pooling", ""),
                                 ("weights", [1]), ("weights", [np.inf] * 5), ("bias", None)):
                path.read_text.return_value = json.dumps({**cfg, field: value})
                with self.assertRaises(ValueError):
                    ChangeHead()
            path.read_text.side_effect = FileNotFoundError()
            with self.assertRaises(ValueError):
                ChangeHead()
