"""Use the bundled Hub list first, consulting GitHub only for unfamiliar Hub hosts."""

from http.client import HTTPException
import json
from pathlib import Path
import re
from urllib.request import HTTPRedirectHandler, build_opener

from .errors import ModError

PUBLIC_LIST = "https://raw.githubusercontent.com/PonomarevRA/ag-media/main/voice_studio/mods/model-hosts.json"
_LIMIT = 8192
_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


def _hub_host(host):
    """Keep the trust boundary in code even if the public list changes."""
    return (isinstance(host, str) and len(host) <= 253
            and (host == "huggingface.co" or host.endswith((".hf.co", ".huggingface.co")))
            and all(_LABEL.fullmatch(part) for part in host.split(".")))


def _decode(data):
    """Accept an entire valid list or reject it without partially applying entries."""
    if len(data) > _LIMIT:
        raise ValueError("Host list too large")
    config = json.loads(data)
    if not isinstance(config, dict) or type(config.get("version")) is not int or config["version"] != 1:
        raise ValueError("Unsupported host list")
    hub = config.get("huggingFace")
    hosts = hub.get("redirectHosts") if isinstance(hub, dict) else None
    if not isinstance(hosts, list) or not 1 <= len(hosts) <= 64 or not all(map(_hub_host, hosts)):
        raise ValueError("Invalid Hub hosts")
    return frozenset(hosts)


class _NoRedirect(HTTPRedirectHandler):
    """The configuration request is independent of model redirects and has a fixed origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Stop on redirects, including repository moves."""
        raise ValueError("Unexpected configuration redirect")


def _public_hosts():
    """Fetch only the static JSON path, without forwarding model URLs or credentials."""
    try:
        with build_opener(_NoRedirect()).open(PUBLIC_LIST, timeout=4) as response:
            if response.status == 200:
                return _decode(response.read(_LIMIT + 1))
    except (OSError, ValueError, HTTPException, RecursionError):
        pass
    return frozenset()


class HubHosts:
    """Allow one refresh per download. Local file imports never construct this policy."""

    def __init__(self):
        """Keep known hosts usable offline, even if GitHub is unreachable."""
        try:
            self.hosts = _decode(Path(__file__).with_name("model-hosts.json").read_bytes())
        except (OSError, ValueError, RecursionError) as error:
            raise ModError("Missing or invalid bundled Hub hosts") from error
        self.refreshed = False

    def allows(self, host):
        """Only consider exact hosts within Hugging Face's namespaces."""
        if host not in self.hosts and not self.refreshed and _hub_host(host):
            self.refreshed = True
            self.hosts |= _public_hosts()
        return host in self.hosts
