"""Check the policy inherited by installed Studio workers without loading models."""
import os
import unittest
from unittest.mock import patch

from voice_paths import application_data
from voice_studio import inference_pilot as policy


class StartupTests(unittest.TestCase):
    """Cover native and CLI defaults and explicit compatibility options."""

    @patch.dict(os.environ, {}, clear=True)
    def test_external_profiles(self):
        """Keep calibration outside the signed application and avoid implicit logging."""
        self.assertFalse(policy.enabled())
        policy.configure_studio()
        self.assertTrue(policy.enabled())
        self.assertEqual(os.environ["AG_MEDIA_SHARED_DECODE"], "1")
        self.assertEqual(policy.home(), application_data() / "Acceleration" / "v1")
        self.assertNotIn("AG_MEDIA_PILOT_EVENTS", os.environ)

    @patch.dict(os.environ, {"AG_MEDIA_PILOT": "0", "AG_MEDIA_SHARED_DECODE": "1"}, clear=True)
    def test_disabled(self):
        """Prevent the shared media pass when the old path is requested."""
        policy.configure_studio()
        self.assertFalse(policy.enabled())
        self.assertEqual(os.environ["AG_MEDIA_SHARED_DECODE"], "0")

    @patch.dict(os.environ, {"AG_MEDIA_SHARED_DECODE": "0", "AG_MEDIA_PILOT_HOME": "local"}, clear=True)
    def test_overrides(self):
        """Keep a custom profile root and per-feature opt-out across repeated setup."""
        policy.configure_studio()
        policy.configure_studio()
        self.assertEqual(os.environ["AG_MEDIA_SHARED_DECODE"], "0")
        self.assertEqual(str(policy.home()), "local")
