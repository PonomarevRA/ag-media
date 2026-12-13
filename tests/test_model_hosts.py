"""Verify that the public address list can extend only the Hub file delivery boundary."""

from io import BytesIO
import json
import unittest
from unittest.mock import patch
from urllib.request import Request

from voice_studio.mods.errors import ModError
from voice_studio.mods.model_hosts import PUBLIC_LIST, _NoRedirect
from voice_studio.mods.model_source import _HubRedirect


class ModelHostTests(unittest.TestCase):
    """Keep local test runs independent of GitHub and the model hub."""

    def setUp(self):
        """Create a fresh transfer with an isolated configuration transport."""
        self.transfer = _HubRedirect()
        opener = patch("voice_studio.mods.model_hosts.build_opener")
        self.fetch = opener.start().return_value.open
        self.addCleanup(opener.stop)

    def redirect(self, host):
        """Exercise the same redirect handler as the checkpoint importer."""
        request = Request("https://huggingface.co/example")
        url = f"https://{host}/file?signature=fixture"
        return self.transfer.redirect_request(request, None, 302, "", {}, url).full_url

    def serve(self, data):
        """Return the raw response to the fixed list request."""
        response = BytesIO(data)
        response.status = 200
        self.fetch.return_value = response

    def test_only_new_hub_hosts_trigger_refresh(self):
        """Keep known CDN downloads independent and reject unrelated hosts immediately."""
        for host in ("us.aws.cdn.hf.co", "us.gcp.cdn.hf.co", "huggingface.co"):
            self.redirect(host)
        host_name = "new.hf.co"
        for host in ("fakehf.co", "hf.co.example.com", f"{host_name}:443", f"x@{host_name}", "*.hf.co"):
            with self.assertRaises(ModError):
                self.redirect(host)
        self.fetch.assert_not_called()

    def test_new_cdn_one_request_per_transfer(self):
        """The URL requested from GitHub contains no signed URL or model identifier."""
        self.serve(b'{"version":1,"huggingFace":{"redirectHosts":["new.cdn.hf.co"]}}')
        self.assertIn("new.cdn.hf.co", self.redirect("new.cdn.hf.co"))
        with self.assertRaises(ModError):
            self.redirect("unlisted.hf.co")
        self.redirect("us.aws.cdn.hf.co")
        self.fetch.assert_called_once_with(PUBLIC_LIST, timeout=4)

    def test_invalid_or_unreachable_list(self):
        """Reject malformed or oversized data and preserve the local fallback."""
        hosts = ["new.hf.co", "untrusted.example"]
        for data in (b"{}", b"x", b" " * 8193, b'{"version":2}',
                     json.dumps({"version": 1, "huggingFace": {"redirectHosts": hosts}}).encode(), None):
            self.transfer = _HubRedirect()
            if data is None:
                self.fetch.side_effect = TimeoutError()
            else:
                self.serve(data)
            with self.subTest(data=data and data[:20]), self.assertRaises(ModError):
                self.redirect("new.hf.co")
            self.redirect("us.aws.cdn.hf.co")

    def test_config_cannot_redirect(self):
        """A moved or redirected raw file cannot introduce a second config origin."""
        with self.assertRaises(ValueError):
            _NoRedirect().redirect_request(None, None, 302, "", {}, "https://other.example/")
