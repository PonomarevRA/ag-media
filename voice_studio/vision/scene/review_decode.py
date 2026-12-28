"""Decode already-selected evidence at original timestamps with bounded read-ahead."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os


def width(capture, cv2):
    """Only overlap independent seeks with sufficient CPU, memory and local decoder support."""
    if os.getenv("AG_DAG_UI_LANE") != "1" or os.getenv("VOICE_VIDEO_PARALLEL") == "0":
        return 1
    from voice_studio.stream_resources import target_mib
    if target_mib() < 4096:
        return 1
    from voice_studio.model_manager import MANAGER
    plan = MANAGER.plan()
    if not plan.overlap or plan.threads < 10 or plan.resident_mib < 4096:
        return 1
    pixels = capture.get(cv2.CAP_PROP_FRAME_WIDTH) * capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    return min(3, plan.vision_batch) if 0 < pixels <= 1920 * 1080 else 1


def seek(capture, stamp, cv2):
    """Keep OpenCV timestamp-based seeking and discard failed reads."""
    capture.set(cv2.CAP_PROP_POS_MSEC, stamp)
    ok, image = capture.read()
    return image if ok else None


def decode_crops(source, capture, stamps, cv2):
    """Own one capture per pending timestamp. Publish frames in the original measurement order."""
    with ExitStack() as stack:
        stack.callback(capture.release)
        readers = [capture]
        if len(stamps) >= 8:
            for _ in range(1, width(capture, cv2)):
                extra = cv2.VideoCapture(str(source))
                stack.callback(extra.release)
                if not extra.isOpened():
                    break
                readers.append(extra)
        if len(readers) == 1:
            for stamp in stamps:
                yield stamp, seek(capture, stamp, cv2)
            return
        queue = deque()
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(readers)))
        for index, stamp in enumerate(stamps):
            reader = readers[index % len(readers)]
            queue.append((stamp, pool.submit(seek, reader, stamp, cv2)))
            if len(queue) == len(readers):
                first, future = queue.popleft()
                yield first, future.result()
        for stamp, future in queue:
            yield stamp, future.result()
