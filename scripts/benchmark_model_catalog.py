"""Exercise the shared Studio/MCP model listing path without running any providers.

Run from the checkout with PYTHONPATH=. python scripts/benchmark_model_catalog.py.
Only the private mod directory is synthetic. Installed builtin weights are read-only.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from hashlib import sha256
from http.client import HTTPConnection
import json
from math import ceil
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
import tracemalloc


def fixtures(directory, count):
    """Populate isolated disabled providers sharing an unavailable Python dependency."""
    template = Path("voice_studio/mods/templates/whisper-local")
    manifest = json.loads((template / "mod.json").read_text())
    manifest["requirements"] = {"packages": ["ag-media-fixture-missing"]}
    for index in range(count):
        name = f"fixture-{index}"
        package = directory / "packages" / name
        package.mkdir(parents=True)
        manifest["id"] = name
        (package / "mod.json").write_text(json.dumps(manifest))
        (package / "model.py").write_text("raise AssertionError('discovery executed a provider')\n")


@contextmanager
def loopback_server():
    """Run the real catalog route on a private port, without opening a user database."""
    from voice_studio.app.server import Handler, StudioServer

    with StudioServer(("127.0.0.1", 0), Handler) as server:
        server.studio = None  # The catalog route has no workspace dependency.
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def http_inventory(port, options):
    """Time an independent browser-style POST, including transport and response parsing."""
    connection = HTTPConnection("127.0.0.1", port, timeout=30)
    headers = {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}",
               "X-Voice-Studio": "1"}
    try:
        connection.request("POST", "/api/mods/models", json.dumps(options), headers)
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Catalog returned HTTP {response.status}")
        return json.load(response)
    finally:
        connection.close()


def request(capability, port):
    """Include JSON serialization in latency and compare response digests outside it."""
    from voice_studio.mod_api import mod_operation

    start = perf_counter()
    options = {"capability": capability, "language": "ru"}
    result = http_inventory(port, options) if port else mod_operation("models", options)
    payload = json.dumps(result, ensure_ascii=False).encode()
    elapsed = (perf_counter() - start) * 1000
    return elapsed, sha256(payload).hexdigest(), len(result["providers"])


def measure(capability, calls, workers, port):
    """Report warm service latency, batch throughput and a separate single-call Python peak."""
    _, digest, providers = request(capability, port)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        start = perf_counter()
        samples = list(pool.map(request, [capability] * calls, [port] * calls))
        duration = perf_counter() - start
    if not all(row[1:] == (digest, providers) for row in samples):
        raise RuntimeError("Provider results changed under load")
    times = sorted(row[0] for row in samples)
    tracemalloc.start()
    request(capability, port)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return dict(http=bool(port), capability=capability, providers=providers, workers=workers, calls=calls,
                median_ms=round(median(times), 3), p95_ms=round(times[ceil(0.95 * calls) - 1], 3),
                requests_s=round(calls / duration, 1), peak_bytes=peak, sha256=digest)


def main():
    """Choose one fixture size per process so no registry state leaks between trials."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", type=int, choices=range(65), default=0)
    parser.add_argument("--calls", type=int, default=40)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--capability")
    parser.add_argument("--http", action="store_true", help="Include the loopback HTTP round trip")
    args = parser.parse_args()
    if args.calls < 1 or args.workers < 1:
        parser.error("calls and workers must be positive")
    with TemporaryDirectory() as folder:
        os.environ["VOICE_MEDIA_MODS_DIR"] = folder
        fixtures(Path(folder), args.packages)
        with loopback_server() if args.http else nullcontext() as port:
            print(json.dumps(measure(args.capability, args.calls, args.workers, port)))


if __name__ == "__main__":
    main()
