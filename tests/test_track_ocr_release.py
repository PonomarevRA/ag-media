"""Verify that the setting works without a pilot launcher or shared process state."""
import os
from unittest import TestCase
from unittest.mock import patch

from voice_studio.mod_runtime import current_snapshot, execution_scope, registry, layer_fingerprint
from voice_studio.vision import track_ocr


class TrackOcrReleaseTests(TestCase):
    """Recreate immutable snapshots as seen by a scene worker."""

    def test_mod_and_container_switches(self):
        """Keep unrelated layers and other jobs unchanged when selecting the new mode."""
        wire = current_snapshot().to_wire()
        mod = wire["mods"]["builtin.frame-changes"]
        mod["enabled"] = True
        mod["settings"].update(mode="assist", trackOcr=False)
        with patch.dict(os.environ, AG_MEDIA_USE_CONTAINER="1"):
            os.environ.pop("AC29_UNIFIED", None)
            with execution_scope(registry().snapshot_from_wire(wire)):
                before = layer_fingerprint("scene"), layer_fingerprint("speech")
                self.assertFalse(track_ocr.enabled())
            mod["settings"]["trackOcr"] = True
            with execution_scope(registry().snapshot_from_wire(wire)):
                self.assertTrue(track_ocr.use_graph())
                self.assertNotEqual(layer_fingerprint("scene"), before[0])
                self.assertEqual(layer_fingerprint("speech"), before[1])
                env = {}
                track_ocr.configure_worker(env, track_ocr.use_graph())
                self.assertEqual(env["AC13_TRACK"], "exact")
                self.assertEqual(env["AC13_MEMORY_MIB"], "1280")
                self.assertNotIn("AC29_UNIFIED", os.environ)
                with patch.dict(os.environ, AG_MEDIA_USE_CONTAINER="0"):
                    self.assertFalse(track_ocr.use_graph())
                    self.assertTrue(track_ocr.enabled())
            mod["settings"]["mode"] = "measure"
            with execution_scope(registry().snapshot_from_wire(wire)):
                self.assertFalse(track_ocr.enabled())

    def test_worker_profile_is_private(self):
        """Use the open implementation only and clear inherited overrides for inactive jobs."""
        env = {"AG_CONTAINER_DELTA_LIB": "/tmp/external.dylib"}
        track_ocr.configure_worker(env, True)
        self.assertEqual(env["AG_CONTAINER_DELTA_MODE"], "exact")
        self.assertNotIn("AG_CONTAINER_DELTA_LIB", env)
        self.assertEqual(env["AG_CONTAINER_ORT_MEMORY"], "both")
        self.assertEqual(env["AG_CONTAINER_REC_COLUMNS"], "2048")
        track_ocr.configure_worker(env, False)
        self.assertFalse(any(key.startswith("AG_CONTAINER_") for key in env))
