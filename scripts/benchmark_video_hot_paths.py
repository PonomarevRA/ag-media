"""Measure Studio video paths on POSIX and fingerprint their results.

Each process warms once before timing; its peak RSS excludes child processes
and includes fixture preparation. The end-to-end upload must be measured separately.
"""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from platform import system
import resource
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch


TIMING_FIELDS = frozenset({"elapsedMs", "decodeMs", "sceneStageMs", "sceneReadMs", "earlyScanMs",
                           "previewMs", "wallMs", "cpuMs", "peakRss", "elapsedSeconds", "processUsage",
                           "timingMs", "timings", "profiling"})


def digest(value):
    """Hash stable output facts exactly, excluding only known execution telemetry."""
    def facts(item):
        """Keep data values, array ordering and source timestamps."""
        if isinstance(item, dict):
            return {key: facts(value) for key, value in item.items() if key not in TIMING_FIELDS}
        if isinstance(item, (list, tuple)):
            return [facts(value) for value in item]
        return item

    return sha256(json.dumps(facts(value), sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def frame_changes(path, folder, _):
    """Run native FFmpeg, stable references and frame-change grouping on the source clock."""
    from voice_studio.speech.media_transcript import FORMATS
    from voice_studio.vision.frame_changes import REFERENCE_SAMPLING, measure
    from voice_studio.vision.video_scene import CLOCK_FILTER, scene_source_inputs

    request = folder / "request.json"
    request.write_text(json.dumps({"inputs": scene_source_inputs(path, FORMATS), "clockFilter": CLOCK_FILTER,
                                   "mode": "assist", "threshold": 22, "sampling": REFERENCE_SAMPLING}))
    return measure(request)


def rasters(path, count, seconds):
    """Prepare evenly spaced source rasters outside the measured Python/OCR kernels."""
    import cv2

    video = cv2.VideoCapture(str(path))
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        total = min(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), round(seconds * fps))
        if total < 1:
            raise ValueError(f"No frames in {path}")
        last = -1
        images = []
        for step in range(count):
            position = round(step * (total - 1) / (count - 1))
            if position == last:
                continue
            video.set(cv2.CAP_PROP_POS_FRAMES, position)
            ok, frame = video.read()
            if not ok:
                raise ValueError(f"Cannot read frame {position} from {path}")
            images.append((position, frame))
            last = position
        return images
    finally:
        video.release()


def ocr_jobs(_, folder, frames):
    """Measure crop scheduling at a dense cadence on real, predecoded frames."""
    from voice_studio.vision.video_scene import ocr_jobs as schedule

    jobs, history = [], {}
    for index, (_, image) in enumerate(frames):
        sample = {"timeMs": index * 80, "shot": 0, "faces": [], "phase": "middle", "anchor": False}
        rows = schedule(image, folder / f"scene-{index}.jpg", sample, history)
        jobs.extend((stamp, path.name, bounds, width, height) for stamp, path, bounds, width, height in rows)
    return jobs


def activity(_, _folder, prepared):
    """Measure the frame-cut and feature preparation paths using a bounded test track."""
    import cv2
    import numpy as np
    from voice_studio.workers.light_asd_worker import GrayFrames, build_features, source_frames

    video = cv2.VideoCapture(str(prepared))
    try:
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        with TemporaryDirectory() as spool:
            with (Path(spool) / "gray.pcm").open("w+b") as storage:
                frames = GrayFrames(storage, width, height)
                cuts = [(frame.number, bool(frame.cut), bool(frame.suspect_cut))
                        for frame in source_frames(video, frames, height) if frame.cut or frame.suspect_cut]
                count = len(frames)
                box = (width // 4, height // 5, width // 4, height // 4)
                track = [(index, box) for index in range(count)]
                # The fixture isolates the bounded video crop/spool path from input audio.
                audio = np.zeros(count * 640, dtype=np.int16)
                crops, mfcc = build_features(frames, track, audio)
                return {"cuts": cuts, "frames": count, "crops": sha256(crops.tobytes()).hexdigest(),
                        "mfcc": sha256(mfcc.tobytes()).hexdigest()}
    finally:
        video.release()


def prepare_activity(path, output):
    """Match the worker's 25 fps entry contract before timing video feature preparation."""
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(path), "-an", "-t", "8",
                    "-vf", "fps=25,scale=480:480:force_original_aspect_ratio=decrease:force_divisible_by=2",
                    "-c:v", "libx264", "-threads", "2", str(output)], check=True)
    return output


def geometry(_, _folder, frames):
    """Measure the direct frame geometry entry with one worker-owned scratch object."""
    from voice_studio.vision import frame_texture
    from voice_studio.vision.frame_geometry import analyze_frame_geometry

    scratch_type = getattr(frame_texture, "TextureScratch", None)
    options = {"texture_scratch": scratch_type()} if scratch_type is not None else {}
    return [analyze_frame_geometry(frame, **options) for _, frame in frames]


OPERATIONS = {"frame-change": frame_changes, "ocr": ocr_jobs, "activity": activity, "geometry": geometry}


def run(options):
    """Isolate file outputs and return one stable report for the repeated path."""
    import cv2

    cv2.setNumThreads(1)
    source = options.source.resolve(strict=True)
    with source.open("rb") as stream:
        source_hash = file_digest(stream, "sha256").hexdigest()
    wall = []
    expected = None
    counters = {}
    with TemporaryDirectory(prefix="ag-media-hot-") as work:
        folder = Path(work)
        prepared = None
        if options.kind == "ocr":
            prepared = rasters(source, 64, 8)
        elif options.kind == "geometry":
            prepared = rasters(source, 23, 8)
        elif options.kind == "activity":
            prepared = prepare_activity(source, folder / "activity.mp4")
        operation = OPERATIONS[options.kind]
        for index in range(options.repeats + 1):
            scratch = folder / str(index)
            scratch.mkdir()
            started = perf_counter()
            value = operation(source, scratch, prepared)
            elapsed = (perf_counter() - started) * 1000
            signature = digest(value)
            if expected is None:
                expected = signature
            if signature != expected:
                raise RuntimeError(f"{options.kind} changed output across repeats")
            if index:
                wall.append(round(elapsed, 3))
        if options.kind == "ocr":
            scratch = folder / "counters"
            scratch.mkdir()
            with patch.object(cv2, "cvtColor", wraps=cv2.cvtColor) as color:
                ocr_jobs(source, scratch, prepared)
                counters["signatureColorConversions"] = color.call_count
        if options.kind == "frame-change":
            counters.update(framesCompared=value["framesCompared"], events=len(value.get("events", ())))
        if options.kind == "activity":
            counters["decodedFrames"] = value["frames"]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"kind": options.kind, "source": source.name, "sourceSha256": source_hash, "runsMs": wall,
            "medianMs": round(median(wall), 3), "evidenceSha256": expected,
            "workerPeakRssBytes": rss * (1 if system() == "Darwin" else 1024), **counters}


def main():
    """Accept an explicit checkout so the same probe can compare historical implementations."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=OPERATIONS)
    parser.add_argument("source", type=Path)
    parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--repeats", type=int, default=5)
    options = parser.parse_args()
    if options.repeats < 1:
        parser.error("--repeats must be positive")
    sys.path.insert(0, str(options.checkout.resolve(strict=True)))
    os.chdir(options.checkout)
    print(json.dumps(run(options), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
