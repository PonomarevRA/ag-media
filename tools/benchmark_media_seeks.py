"""Compare exact seeks, cached repeats, preview and export on fixed synthetic sources."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import resource
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


def fixtures(folder):
    """Encode the same six-second animation with a long GOP and two timestamp patterns."""
    for name in ("cfr", "vfr"):
        source = folder / f"{name}.mp4"
        select = ["-vf", "select='if(lt(t,3),not(mod(n,5)),1)'"] if name == "vfr" else []
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                        "testsrc2=s=320x180:r=25:d=6", "-f", "lavfi", "-i", "sine=duration=6",
                        *select, "-fps_mode", "vfr", "-g", "125", "-c:v", "libx264", "-threads:v", "1",
                        "-c:a", "aac", source], timeout=20, check=True)


def milliseconds(start):
    """Report wall clock in milliseconds including renderer startup."""
    return round((perf_counter() - start) * 1000, 4)


def peak_mib(who):
    """Return the maximum resident size in MiB for the process or its largest child."""
    divisor = 1024**2 if sys.platform == "darwin" else 1024
    return round(resource.getrusage(who).ru_maxrss / divisor, 1)


def measure(source):
    """Time 100 unique seeks and their immediate repeats in one isolated interpreter."""
    from voice_studio.graph.media_graph_frame import render_frame
    from voice_studio.speech.media_transcript import compatibility_preview
    from voice_studio.vision.video_export import export_video

    times = random.Random(2026).sample(range(6000), 100)
    cold, warm = [], []
    digest = sha256()
    for stamp in times:
        start = perf_counter()
        png = render_frame(source, stamp)
        cold.append(milliseconds(start))
        start = perf_counter()
        repeated = render_frame(source, stamp)
        warm.append(milliseconds(start))
        if repeated != png:
            raise ValueError(f"Unstable cached image at {stamp} ms")
        digest.update(sha256(png).digest())
    with TemporaryDirectory(dir=source.parent) as raw:
        folder = Path(raw)
        start = perf_counter()
        compatibility_preview(source, folder / "proxy.webm")
        preview = milliseconds(start)
        start = perf_counter()
        export_video(source, {}, folder / "result.mp4")
        export = milliseconds(start)
    return dict(firstMs=cold[0], seekP95Ms=sorted(cold)[94], repeatP95Ms=sorted(warm)[94],
                medianMs=median(cold), repeatMedianMs=median(warm), totalSeekMs=round(sum(cold), 2),
                previewMs=preview, exportMs=export, pythonMiB=peak_mib(resource.RUSAGE_SELF),
                childMiB=peak_mib(resource.RUSAGE_CHILDREN), digest=digest.hexdigest())


def main():
    """Interleave the working tree and optional reference checkout on identical files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--rounds", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        sys.path.insert(0, str(Path.cwd()))
        print(json.dumps(measure(args.worker)))
        return
    roots = {"current": Path(__file__).resolve().parents[1]}
    if args.baseline:
        roots["baseline"] = args.baseline.resolve(strict=True)
    with TemporaryDirectory() as raw:
        folder = Path(raw).resolve()
        fixtures(folder)
        checksums = {}
        for number in range(args.rounds):
            for kind in ("cfr", "vfr"):
                order = list(roots) if number % 2 else list(reversed(roots))
                for label in order:
                    command = [sys.executable, "-B", Path(__file__).resolve(), "--worker", folder / f"{kind}.mp4"]
                    result = json.loads(subprocess.check_output(command, cwd=roots[label], timeout=180))
                    print(json.dumps(dict(build=label, source=kind, run=number + 1, **result)), flush=True)
                    if checksums.setdefault(kind, result["digest"]) != result["digest"]:
                        raise ValueError(f"Output drift on {kind}")


if __name__ == "__main__":
    main()
