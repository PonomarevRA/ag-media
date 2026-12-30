"""Private line protocol for local PP-OCRv5 inference. No runtime downloads."""

import json
import os
import sys
from time import perf_counter

from voice_studio.provision.assets import PP_OCRV5, check_existing


def _model():
    """Verify both ONNX files before loading the detector and embedded eslav alphabet."""
    for asset in PP_OCRV5:
        check_existing(asset.path, asset)

    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

    params = {
        "Global.use_cls": False,
        "Global.log_level": "error",
        "Global.text_score": .49,
        "EngineConfig.onnxruntime.intra_op_num_threads": 3,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "EngineConfig.onnxruntime.enable_cpu_mem_arena": False,
        "Rec.lang_type": LangRec.ESLAV,
    }
    for stage, asset in zip(("Det", "Rec"), PP_OCRV5, strict=True):
        params[f"{stage}.model_path"] = str(asset.path)
        params[f"{stage}.ocr_version"] = OCRVersion.PPOCRV5
        params[f"{stage}.model_type"] = ModelType.MOBILE
    from voice_studio.vision.ort_memory import build_ocr
    if any(os.environ.get(key) for key in ("AG_CONTAINER_REC_COLUMNS", "AC13_DET_MAX", "AC13_REC_BATCH", "AC13_BUFFERS", "AC13_TRACE", "AC13_TRACK")):
        from voice_studio.vision.pp_ocr_profiles import PilotOCR

        return build_ocr(PilotOCR, params)
    return build_ocr(RapidOCR, params)


def _lines(output, width, height):
    """Enclose quadrilaterals in normalized rectangles relative to the input crop."""
    if not output.txts:
        return []
    lines = []
    for text, score, points in zip(output.txts, output.scores, output.boxes, strict=True):
        left, top = points.min(axis=0).tolist()
        right, bottom = points.max(axis=0).tolist()
        box = [left / width, top / height, (right - left) / width, (bottom - top) / height]
        lines.append({"text": text, "score": float(score), "box": box})
    return lines


def _read(model, cv2, path, width, height, tag=None, *, sequence=None):
    """Reject unreadable crops and dimension mismatches before projecting coordinates."""
    start = perf_counter()
    image = cv2.imread(path)
    if image is None or image.shape[:2] != (height, width):
        if sequence is not None:
            sequence.clear()
        return None
    if sequence is not None:
        return sequence.read(model, cv2, image, tag, (perf_counter() - start) * 1000, _lines)
    if os.environ.get("AC13_TRACE"):
        output = model(image, read_ms=(perf_counter() - start) * 1000)
    else:
        output = model(image)
    return _lines(output, width, height)


def serve():
    """Load once and reserve stdout for replies, including a null for failed images."""
    import cv2
    from voice_studio.core.pp_memory import observe_pp_peak

    cv2.setNumThreads(1)
    model = _model()
    sequence = None
    if mode := os.getenv("AC13_TRACK"):
        from voice_studio.vision.track_sequence import FrameSequence
        sequence = FrameSequence(mode)
    observe_pp_peak()
    while raw := sys.stdin.buffer.readline(65537):
        if not raw.endswith(b"\n"):
            return
        [request] = json.loads(raw)
        try:
            row = _read(model, cv2, *request, sequence=sequence)
            result = json.dumps([row], allow_nan=False)
        except Exception:
            # Native image and inference errors should not invalidate other crops.
            if sequence is not None:
                sequence.clear()
            result = "[null]"
        observe_pp_peak()
        print(result, flush=True)


if __name__ == "__main__":
    serve()
