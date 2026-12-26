"""Fixed-budget OCR replay on original, generated 25 fps clips. Requires Tesseract eng."""
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
from shutil import which
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice_studio.vision.frame_change_events import group_events, overlap
from voice_studio.vision.frame_changes import scan_pixels, clock_rows
from voice_studio.vision.scene.witnesses import witness_frames
from voice_studio.vision.scene_ocr import read_tesseract
from voice_studio.vision.scene_sampling import evenly_spaced

BUDGET = 16
COUNT = 200
FPS = 25
WORDS = ("SAVE", "EXIT", "LOAD", "OPEN", "PRINT", "RESET")


def fixture(folder, motion):
    """Render known source-frame spans and an extra negative clip with scrolling decoration."""
    truth = []
    if motion != "negative":
        for word, start, duration in zip(WORDS, (8, 38, 66, 96, 132, 164), (1, 1, 2, 4, 5, 12)):
            truth.append(dict(word=word, frame=start, duration=duration))
    source = folder / (motion + ".mkv")
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"FFV1"), FPS, (320, 320))
    if not writer.isOpened():
        raise RuntimeError("FFV1 encoder required")
    try:
        for index in range(COUNT):
            image = np.full((320, 320, 3), 245, dtype=np.uint8)
            if motion in ("scroll", "negative", "pan"):
                step = index * 3 % 40
                for offset in range(step - 40, 320, 40):
                    if motion == "pan":
                        cv2.circle(image, (offset, 65), 8, (160, 160, 160), -1)
                    else:
                        cv2.rectangle(image, (16, offset), (30, offset+12), (180, 180, 180), -1)
            for event in truth:
                if event["frame"] <= index < event["frame"] + event["duration"]:
                    cv2.putText(image, event["word"], (83, 169), cv2.FONT_HERSHEY_SIMPLEX, 1.25,
                                (15, 15, 15), 3, cv2.LINE_AA)
                    x, y, w, h = cv2.boundingRect((image[:, :, 0] < 80).astype("uint8"))
                    event["box"] = [x/320, y/320, w/320, h/320]
            writer.write(image)
    finally:
        writer.release()
    return source, truth


def replay(source, mode, folder):
    """Include decoding, optional change scan and every OCR call in elapsed time."""
    started = perf_counter()
    stamps = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                      "-show_entries", "frame=best_effort_timestamp_time",
                                      "-of", "csv=p=0", str(source)], text=True, timeout=15)
    frames = [(i, round(float(stamp)*1000)) for i, stamp in enumerate(stamps.splitlines())]
    assert [t for _, t in frames] == list(range(0, 8000, 40))
    pixels = subprocess.check_output(["ffmpeg", "-v", "error", "-threads", "1", "-i", str(source),
                                      "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], timeout=15)
    images = np.frombuffer(pixels, dtype="uint8").reshape(COUNT, 320, 320, 3)
    if mode == "uniform":
        indices = evenly_spaced(range(len(frames)), BUDGET)
    else:
        stream = SimpleNamespace(stdout=BytesIO(pixels))
        graphics = SimpleNamespace(observe=lambda image, index: None)
        samples, _, _, _, _ = scan_pixels(stream, 12, graphics, event_sampling=True)
        events, _ = group_events(list(clock_rows(samples, frames, set())), [])
        indices = witness_frames(frames, events, BUDGET)
    assert len(set(indices)) == len(indices) == BUDGET
    observations = []
    image = folder / "read.png"
    for index in indices:
        if not cv2.imwrite(str(image), images[index]):
            raise RuntimeError("Could not prepare OCR input")
        lines = read_tesseract(which("tesseract"), image, 320, 320, 5, page_mode=11, tess_language="eng")
        for line in lines:
            observations.append({"frame": index, **line})
    return dict(ms=1000*(perf_counter()-started), indices=indices, observations=observations)


def score(rows):
    """Score temporal recall and text separately. Timing and IoU require a correct word."""
    counts = Counter()
    found = Counter()
    overlaps, delays = [], []
    wrong, missing, false = 0, 0, 0
    for row in rows:
        for e in row["truth"]:
            bucket = "40-79" if e["duration"] < 2 else "80-169" if e["duration"] < 5 else "170-500"
            counts[bucket] += 1
            window = range(e["frame"], e["frame"] + e["duration"])
            hits = [o for o in row["observations"] if o["frame"] in window and o["text"] == e["word"]]
            if hits:
                found[bucket] += 1
                delays.append(40*(hits[0]["frame"]-e["frame"]))
                overlaps.append(overlap(hits[0]["box"], e["box"]))
            elif set(window).intersection(row["indices"]):
                wrong += 1
            else:
                missing += 1
        if not row["truth"]:
            false += len(row["observations"])
    times = sorted(row["ms"] for row in rows)
    return dict(correct={key: [found[key], value] for key, value in counts.items()},
                not_sampled=missing, sampled_without_correct_word=wrong, negative_lines=false,
                timing_ms=statistics.mean(delays) if delays else None,
                mean_iou=statistics.mean(overlaps) if overlaps else None,
                median_ms=statistics.median(times), p95_ms=times[-1], total_ms=sum(times))


def main():
    """Alternate mode order by clip to limit warm-up bias. Emit all selections and outcomes."""
    cv2.setNumThreads(1)
    results = {"uniform": [], "event": []}
    with TemporaryDirectory() as temporary:
        folder = Path(temporary)
        for n, motion in enumerate(("static", "pan", "scroll", "negative")):
            source, truth = fixture(folder, motion)
            for mode in (reversed(results) if n % 2 else results):
                row = replay(source, mode, folder)
                results[mode].append(dict(clip=motion, truth=truth, **row))
                print(mode, motion, round(row["ms"]), file=sys.stderr)
    print(json.dumps(dict(fps=FPS, frames=COUNT, budget=BUDGET, rows=results,
                          metrics={k: score(v) for k, v in results.items()}), indent=2))


if __name__ == "__main__":
    main()
