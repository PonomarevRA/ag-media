"""Run local bilingual OCR and project sector coordinates back onto the video."""

from voice_studio.mod_runtime import execution_scope, is_replacement, model_provider

from concurrent.futures import ThreadPoolExecutor
import csv
from functools import wraps
from hashlib import sha256
from io import StringIO
import json
import re
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from voice_studio.core.media_resources import stage_threads
from voice_studio.vision.scene_objects import iou
from voice_studio.vision.ocr_fallback import PADDLE, TESSERACT, fallback_provider, ocr_fingerprint, repair_crops
from voice_studio.core.storage_cache import use_cache
from voice_studio.vision.scene_ocr_reuse import current_scope, scene_ocr_scope
from voice_studio.vision.recognition_input_policy import adaptive_inputs_enabled

from voice_paths import RUNTIME_DIR, ensure_temporary_root, model_path

TESSDATA = model_path("vision", "tessdata", "rus.traineddata").parent
FULL = (0, 0, 1, 1)
BOTTOM = (0, .40, 1, .59)
CENTER = (.02, .23, .96, .54)
SIGNATURE_SIZE = (24, 24)
SIGNATURE_CHANGE = 5 * SIGNATURE_SIZE[0] * SIGNATURE_SIZE[1]
ISOLATED_LINE_MODE = 13


class OcrSignatureScratch:
    """Reuse the grayscale raster and thumbnail within one primary OCR pass."""

    def __init__(self):
        """Keep the thumbnail fixed and allocate the raster for the first crop."""
        import numpy as np

        self._buffer = None
        self._gray = None
        self._signature = np.empty(SIGNATURE_SIZE, dtype=np.uint8)

    def prepare(self, crop, previous, cv2):
        """Sample the crop and check the exact L1 threshold without a difference image."""
        from voice_studio.vision.frame_pool import gray_lease

        with gray_lease(crop, cv2, self._local_gray) as gray:
            cv2.resize(gray, SIGNATURE_SIZE, dst=self._signature, interpolation=cv2.INTER_AREA)
        # The old mean absolute difference was over the same 24 × 24 uint8 samples.
        return previous is None or cv2.norm(self._signature, previous, cv2.NORM_L1) >= SIGNATURE_CHANGE

    def _local_gray(self, shape):
        """Reuse the original lane-local raster when the shared pool is disabled or full."""
        if self._gray is None or self._gray.shape != shape:
            height, width = shape
            size = height * width
            if self._buffer is None or size > self._buffer.size:
                import numpy as np

                self._buffer = np.empty(size, dtype=np.uint8)
            self._gray = self._buffer[:size].reshape(shape)
        return self._gray

    def remember(self, previous):
        """Keep one independent thumbnail per history entry after a crop is accepted."""
        if previous is None:
            return self._signature.copy()
        previous[:] = self._signature
        return previous


def parse_lines(raw, width, height, *, min_score=70):
    """Group reliable Tesseract TSV words into independently positioned lines."""
    grouped = {}
    for word in csv.DictReader(StringIO(raw), delimiter="\t", quoting=csv.QUOTE_NONE):
        text = word.get("text", "").strip()
        if word["level"] != "5" or not any(char.isalnum() for char in text):
            continue
        score = float(word["conf"])
        if score < min_score:
            continue
        left, top, w, h = (int(word[key]) for key in ("left", "top", "width", "height"))
        key = tuple(word[k] for k in ("block_num", "par_num", "line_num"))
        grouped.setdefault(key, []).append((text, score, left, top, left + w, top + h))
    lines = []
    for words in grouped.values():
        left, top = min(word[2] for word in words), min(word[3] for word in words)
        right, bottom = max(word[4] for word in words), max(word[5] for word in words)
        lines.append({"text": " ".join(word[0] for word in words),
                      "score": min(word[1] for word in words) / 100,
                      "box": [left / width, top / height, (right - left) / width, (bottom - top) / height]})
    return lines


def pixel_view(image, bounds):
    """Return the crop and its exact normalized origin after rounding to pixels."""
    height, width = image.shape[:2]
    x, y, w, h = bounds
    left, top = round(x * width), round(y * height)
    right, bottom = round((x + w) * width), round((y + h) * height)
    return image[top:bottom, left:right], (left / width, top / height, (right - left) / width, (bottom - top) / height)


def project(box, bounds):
    """Convert coordinates within a crop to the oriented source frame."""
    x, y, w, h = box
    a, b, p, q = bounds
    return [round(value, 4) for value in (a + x * p, b + y * q, w * p, h * q)]


def read_tesseract(command, path, width, height, timeout, *, page_mode=11, tess_language="rus+eng",
                   tess_min_score=70):
    """Recognize a crop with one Tesseract CPU thread."""
    raw = subprocess.check_output(
        [command, str(path), "stdout", "--tessdata-dir", str(TESSDATA),
         "-l", tess_language, "--psm", str(page_mode), "-c", "tessedit_create_tsv=1"],
        env={**os.environ, "OMP_THREAD_LIMIT": "1"}, stderr=subprocess.DEVNULL, timeout=timeout,
    )
    return parse_lines(raw.decode("utf-8"), width, height, min_score=tess_min_score)


def vision_binary(*, compile_missing=True):
    """Compile the miniature Vision helper once per source revision on macOS."""
    if sys.platform != "darwin" or os.environ.get("VOICE_SCENE_OCR", "auto") == "tesseract":
        return None
    swift = shutil.which("swiftc")
    if not swift:
        return None
    source = Path(__file__).with_name("native") / "scene_ocr.swift"
    ensure_temporary_root()
    cache = RUNTIME_DIR / "scene-ocr"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = sha256(source.read_bytes()).hexdigest()[:16]
    target = cache / f"vision-{key}"
    if not target.is_file():
        if not compile_missing:
            return None
        with use_cache(cache, cache / "swift-modules"), TemporaryDirectory(dir=cache) as temporary:
            artifact = Path(temporary) / "vision"
            subprocess.run([swift, "-O", "-module-cache-path", str(cache / "swift-modules"),
                            str(source), "-o", str(artifact)],
                           check=True, timeout=25, capture_output=True)
            artifact.replace(target)
    return target


def merge_lines(lines, *, line_limit=24, keep_numbers=False, min_alnum=3):
    """Keep reliable text and remove repeated reads of the same line across tiles."""
    kept = []
    for line in sorted(lines, key=lambda row: (bool(row.get("adaptiveRead")), -row["score"])):
        text = line["text"].strip()
        numeric = re.fullmatch(r"[+−-]?\d+(?:[.,:]\d+)*(?:\s*[°%])?", text) is not None
        minimum = 1 if keep_numbers and numeric else min_alnum
        if sum(char.isalnum() for char in text) < minimum or (not keep_numbers and text.isdecimal()) or line["score"] < .49:
            continue
        if any(iou(line["box"], row["box"]) >= .35 and
               (line.get("adaptiveRead") or text.casefold() == row["text"].casefold()) for row in kept):
            continue
        result = {"text": text[:160], "box": line["box"]}
        if line.get("adaptiveRead"):
            result["recognitionInput"] = "adaptive"
        kept.append(result)
    return sorted(kept[:line_limit], key=lambda row: (row["box"][1], row["box"][0]))


def stream_crops(sessions, binary, paths, deadline):
    """Keep completed OCR chunks if a native process stalls on a later crop."""
    results = []
    from voice_studio.vision.ocr_session import Sessions
    schedule = sessions.schedule if isinstance(sessions, Sessions) else None
    width = schedule.batch if schedule else 12
    for offset in range(0, len(paths), width):
        now = monotonic()
        if now >= deadline:
            break
        chunk = paths[offset:offset + width]
        # The leased lane budgets initial compilation separately from warm reads.
        rows = sessions.read(binary, chunk, deadline)
        if rows is None:
            break
        results.extend(rows)
    return results


def large_local_start(sessions, count):
    """Reserve a single initialization for long streams with no resident OCR service."""
    from voice_studio.vision.ocr_session import Sessions

    return (isinstance(sessions, Sessions) and sessions.remote is None
            and count >= 48 and not any(lane.starts for lane in sessions.lanes))


def start_local_stream(sessions, binary, paths, deadline, scope):
    """Initialize one lane, allowing a single local recovery within the original deadline."""
    from voice_studio import inference_pilot
    from voice_studio.core.analysis_cancel import check_cancelled
    from voice_studio.vision.ocr_session import CHUNK_SECONDS, recover_vision_start

    recover = recover_vision_start()
    if recover:
        check_cancelled()
    if scope is not None:
        scope.engine_started()
    started = monotonic()
    # The native protocol replies only at the end of a group. Isolate startup
    # from the cost of the other images and keep the first real reading.
    rows = sessions.read(binary, paths[:1], deadline, compiling=recover)
    if recover and rows is None and sessions.startup_stalled():
        # Lane.read has killed and reaped the cold helper. Retry just the first real
        # crop before the automatic provider falls back for the entire scene.
        check_cancelled()
        remaining = deadline - monotonic()
        if remaining > CHUNK_SECONDS:
            if scope is not None:
                scope.engine_started()
            rows = sessions.read(binary, paths[:1], deadline - CHUNK_SECONDS)
            inference_pilot.event("ocr_stream_recovery", recovered=rows is not None)
        # Keep a recovered helper warm instead of starting a sibling under pressure.
        return rows, False
    fast = monotonic() - started < CHUNK_SECONDS
    return rows, fast and len(sessions.lanes) >= 2


def vision_batches(binary, jobs, workers, *, timeout=40, allow_fallback=False):
    """Run up to two native batches while preserving crop order and fallback alignment."""
    from voice_studio import inference_pilot
    from voice_studio.vision.ocr_session import ACTIVE, Sessions, check_vision_cancelled, recover_vision_start

    check_vision_cancelled()
    paths = [str(job[1]) for job in jobs]
    scope = current_scope()
    sessions = ACTIVE.get()
    if sessions and Path(binary) != inference_pilot.ROOT / "bin/scene-ocr":
        sessions = None

    prefix_rows = []
    if isinstance(sessions, Sessions) and sessions.remote is not None and paths:
        deadline = monotonic() + timeout
        if scope is not None:
            scope.engine_started()
        prefix_rows = sessions.remote.prefix(binary, paths, workers, deadline)
        paths = paths[len(prefix_rows):]
        if not paths:
            return prefix_rows
        if allow_fallback and sessions.startup_stalled():
            return prefix_rows + [None] * len(paths)
        timeout = max(0, deadline - monotonic())

    batch_deadline = monotonic() + timeout

    def read(items):
        """Preserve alignment and allow a failed batch to fall back independently."""
        try:
            if scope is not None:
                scope.engine_started()
            remaining = batch_deadline - monotonic()
            if sessions:
                prefix = stream_crops(sessions, binary, items, batch_deadline)
                if len(prefix) == len(items):
                    return prefix
                if allow_fallback and sessions.startup_stalled():
                    return prefix + [None] * (len(items) - len(prefix))
                if scope is not None:
                    scope.engine_started()
                return prefix + read_once(items[len(prefix):], batch_deadline - monotonic())
            return read_once(items, remaining)
        except (OSError, ValueError, subprocess.SubprocessError):
            return [None] * len(items)

    def read_once(items, remaining):
        """Retry the unfinished suffix in a fresh process within the original time limit."""
        check_vision_cancelled()
        if remaining <= 0:
            return [None] * len(items)
        try:
            raw = subprocess.check_output([str(binary)], input=json.dumps(items), text=True,
                                          stderr=subprocess.DEVNULL, timeout=remaining)
            result = json.loads(raw)
            if isinstance(result, list) and len(result) == len(items):
                return result
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        return [None] * len(items)

    # Two fresh Vision processes can both block on the same model compilation.
    # Feed the first batch through one stream, then allow the usual parallel splits.
    can_split = not isinstance(sessions, Sessions) or any(lane.starts for lane in sessions.lanes)
    if allow_fallback and timeout >= 40 and large_local_start(sessions, len(paths)):
        rows, can_split = start_local_stream(sessions, binary, paths, batch_deadline, scope)
        if rows is None:
            if sessions.startup_stalled():
                return prefix_rows + [None] * len(paths)
            return prefix_rows + read_once(paths, batch_deadline - monotonic())
        prefix_rows.extend(rows)
        paths = paths[len(rows):]
        inference_pilot.event("ocr_first_group", crops=len(rows), remaining=len(paths),
                              parallel=can_split and workers > 1 and len(paths) >= 12)
    if not can_split or workers == 1 or len(paths) < 12:
        return prefix_rows + read(paths)
    middle = len(paths) // 2
    with ThreadPoolExecutor(max_workers=2) as pool:
        if recover_vision_start():
            from contextvars import copy_context
            check_vision_cancelled()
            left = pool.submit(copy_context().run, read, paths[:middle])
            check_vision_cancelled()
            right = pool.submit(copy_context().run, read, paths[middle:])
            first, second = left.result(), right.result()
            check_vision_cancelled()
        else:
            first, second = pool.map(read, (paths[:middle], paths[middle:]))
    return prefix_rows + first + second


def native_batch_complete(rows):
    """Treat malformed bundled readings as a failed crop, never as valid evidence."""
    from math import isfinite

    if not isinstance(rows, list):
        return False
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("text"), str):
            return False
        box = row.get("box")
        if not isinstance(box, list) or len(box) != 4:
            return False
        for number in [row.get("score"), *box]:
            if type(number) not in (int, float) or not isfinite(number):
                return False
    return True


def native_readings(jobs, workers, compile_missing, adaptive_retry, *, allow_fallback=False):
    """Try compatible Vision code first, repairing only invalid slots within the deadline."""
    from voice_studio import inference_pilot
    from voice_studio.vision.ocr_session import ACTIVE, Sessions

    sessions = ACTIVE.get()
    can_bypass = allow_fallback and isinstance(sessions, Sessions)
    if can_bypass and sessions.startup_stalled():
        return [None] * len(jobs)
    bundled = None
    if (inference_pilot.enabled() and hasattr(inference_pilot, "bundled_helper") and sys.platform == "darwin"
            and os.getenv("VOICE_SCENE_OCR", "auto") != "tesseract"):
        source = Path(__file__).with_name("native") / "scene_ocr.swift"
        bundled = inference_pilot.bundled_helper(source, "scene-ocr")
    if not bundled:
        binary = vision_binary(compile_missing=compile_missing)
        if not binary:
            return None
        options = {"timeout": 6} if adaptive_retry else {}
        return vision_batches(binary, jobs, workers, **options)

    timeout = 6 if adaptive_retry else 40
    deadline = monotonic() + timeout
    # A long local batch uses one real crop to initialize the helper. Charge
    # startup and both halves to the same pass, still bounded by the lane limit.
    initial = min(25, timeout) if len(jobs) >= 12 else timeout
    if can_bypass and large_local_start(sessions, len(jobs)):
        initial = timeout
    batches = vision_batches(bundled, jobs, workers, timeout=initial, allow_fallback=can_bypass)
    missing = []
    for index, batch in enumerate(batches):
        if not native_batch_complete(batch):
            batches[index] = None
            missing.append(index)
    inference_pilot.event("scene_ocr_bundle", crops=len(jobs), failed=len(missing), workers=workers)
    if not missing or deadline <= monotonic() or (can_bypass and sessions.startup_stalled()):
        return batches
    try:
        # The stock builder can take up to 25 seconds. Keep retries within the batch budget.
        binary = vision_binary(compile_missing=compile_missing and deadline - monotonic() > 25)
        remaining = deadline - monotonic()
        if not binary and remaining > 0 and not adaptive_retry:
            binary = bundled
        if binary and remaining > 0:
            failed = [jobs[index] for index in missing]
            repairs = vision_batches(binary, failed, workers, timeout=remaining)
            for index, rows in zip(missing, repairs):
                if native_batch_complete(rows):
                    batches[index] = rows
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return batches


def tesseract_batch(jobs, command, workers, deadline, page_mode, tess_language, tess_min_score):
    """Use a bounded pool and one shared deadline for the selected crops."""
    scope = current_scope()

    def read(job):
        """Keep individual crop failures from discarding other readings."""
        _, path, _, width, height = job
        remaining = deadline - monotonic()
        if remaining <= 0:
            return None
        try:
            if scope is not None:
                scope.engine_started()
            options = {"tess_language": tess_language} if tess_language else {}
            if tess_min_score is not None:
                options["tess_min_score"] = tess_min_score
            return read_tesseract(command, path, width, height, min(4, remaining), page_mode=page_mode, **options)
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(read, jobs))


def ocr_workers():
    """Keep concurrent native and Tesseract work within the current scene budget."""
    cores = stage_threads(os.cpu_count() or 1)
    setting = os.getenv("VOICE_SCENE_OCR_WORKERS")
    workers = 2 if (setting == "2" and cores >= 4) or (setting is None and cores >= 8) else 1
    if setting is None:
        from voice_studio.vision.ocr_session import ACTIVE
        schedule = getattr(ACTIVE.get(), "schedule", None)
        if schedule:
            workers = min(workers, schedule.workers)
    return workers


def read_batches(jobs, *, page_mode, compile_vision, backend, adaptive_retry=False, tess_language=None,
                 tess_min_score=None):
    """Read crop-relative geometry with native OCR and the configured repair provider."""
    workers = ocr_workers()
    batches = [None] * len(jobs)
    stages = {}
    command = shutil.which("tesseract")
    tess_ready = bool(command) and all((TESSDATA / f"{lang}.traineddata").is_file() for lang in ("rus", "eng"))
    force_tess = backend == "tesseract" or (backend is None and os.getenv("VOICE_SCENE_OCR") == "tesseract")
    if force_tess or backend == "apple-ocr":
        provider, fallback_ready = TESSERACT, tess_ready
    else:
        provider, fallback_ready = fallback_provider(tess_ready)
    try:
        if not force_tess:
            native = native_readings(jobs, workers, compile_vision or not fallback_ready, adaptive_retry,
                                     allow_fallback=bool(fallback_ready) and backend != "apple-ocr")
            if native is not None:
                batches = native
                stages["apple-vision"] = "partial" if None in batches else "ok"
    except (OSError, ValueError, subprocess.SubprocessError):
        stages["apple-vision"] = "partial"
    missing = [index for index, batch in enumerate(batches)
               if batch is None or (page_mode in (7, ISOLATED_LINE_MODE) and not batch)]
    if backend == 'apple-ocr' and missing:
        raise RuntimeError('Explicit Apple OCR provider could not recognize all crops.')
    if not missing:
        return batches, stages
    name = provider.removeprefix("builtin.") if provider in (PADDLE, TESSERACT) else "ocr-fallback"
    if not fallback_ready:
        return batches, {**stages, name: "unavailable"}

    from voice_studio.vision.ocr_session import check_vision_cancelled
    check_vision_cancelled()
    deadline = monotonic() + (6 if adaptive_retry else 36)

    failed = [jobs[index] for index in missing]

    def tesseract():
        """Keep explicit language and confidence overrides on Tesseract-only reads."""
        return tesseract_batch(failed, command, workers, deadline, page_mode, tess_language, tess_min_score)

    if provider == PADDLE and (scope := current_scope()) is not None:
        scope.engine_started()
    if force_tess:
        repairs, complete = tesseract(), True
    else:
        repairs, complete = repair_crops(provider, failed, deadline, tesseract)
    for index, result in zip(missing, repairs, strict=True):
        batches[index] = result
    return batches, {**stages, name: "ok" if complete and None not in batches else "partial"}


def measure_scene_ocr(operation):
    """Account for the shared scene budget without changing the provider API."""
    @wraps(operation)
    def measured(jobs, **options):
        """Preserve the unspecialized OCR path outside a scene scope."""
        scope = current_scope()
        if scope is None or not jobs:
            return operation(jobs, **options)
        with scope.request(len(jobs)), execution_scope():
            if is_replacement("vision.ocr", "builtin.apple-ocr"):
                return scope.read_replacement(jobs, lambda selected: operation(selected, **options))
            return operation(jobs, **options)

    return measured


@measure_scene_ocr
@model_provider('vision.ocr', 'builtin.apple-ocr')
def recognize(jobs, *, line_limit=24, keep_numbers=False, page_mode=11, compile_vision=True, backend=None,
              tess_language=None, tess_min_score=None):
    """Project OCR onto the source, allowing a short label in an isolated-line crop."""
    if not jobs:
        return {}, {}
    scope = current_scope()

    options = {"tess_language": tess_language} if tess_language else {}
    if tess_min_score is not None:
        options["tess_min_score"] = tess_min_score

    def native(selected):
        """Use the existing engine settings on either original or corrected inputs."""
        return read_batches(selected, page_mode=page_mode, compile_vision=compile_vision, backend=backend, **options)

    def retry_batch(selected):
        """Give the optional pass a shorter engine deadline than the primary read."""
        return read_batches(selected, page_mode=page_mode, compile_vision=False, backend=backend, adaptive_retry=True,
                            **options)

    def corrected(selected):
        """Share only successful, byte-identical corrections across timestamps and crops."""
        if scope is None or scope.corrected is None:
            return retry_batch(selected)
        key = (page_mode, backend, os.getenv("VOICE_SCENE_OCR"), tess_language, tess_min_score, ocr_fingerprint())
        return scope.corrected.read_native(selected, retry_batch, key)

    use_adaptive = adaptive_inputs_enabled() and backend is None

    if scope is None:
        batches, statuses = native(jobs)
    else:
        # Crops use local coordinates. Time, offset and final line filtering belong to collect_lines.
        identity = (page_mode, compile_vision, backend, os.getenv("VOICE_SCENE_OCR"), use_adaptive,
                    tess_language, tess_min_score, ocr_fingerprint())
        batches, statuses = scope.read_native(jobs, native, identity)

    # Retry quotas and per-frame evidence belong to the original timeline, including duplicates.
    if use_adaptive and any(state in {"ok", "partial"} for state in statuses.values()):
        from voice_studio.vision.recognition_ocr_retry import retry_empty_ocr, select_retry_policy

        try:
            policy = select_retry_policy(statuses, page_mode)
            batches = retry_empty_ocr(jobs, batches, corrected, scope, policy=policy)
        except (ImportError, OSError, ValueError, subprocess.SubprocessError):
            pass
    minimum = 1 if page_mode == ISOLATED_LINE_MODE else 3
    return collect_lines(jobs, batches, line_limit=line_limit, keep_numbers=keep_numbers, min_alnum=minimum), statuses


def collect_lines(jobs, batches, **options):
    """Merge crop detections into a per-timestamp list in source coordinates."""
    readings = {}
    for (stamp, _, bounds, _, _), lines in zip(jobs, batches):
        for line in lines or []:
            box = line["box"]
            if bounds != FULL and (box[0] < .008 or box[0] + box[2] > .992):
                continue
            readings.setdefault(stamp, []).append({**line, "box": project(box, bounds)})
    return {stamp: merge_lines(lines, **options) for stamp, lines in readings.items()}
