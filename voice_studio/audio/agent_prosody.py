"""Publish local audio and timing evidence for an agent's prosody comparison."""

import json
from pathlib import Path
from uuid import uuid4

from voice_paths import publish_directory, temporary_directory
from voice_studio.audio.agent_audio import decode_interval, media_interval
from voice_studio.prosody.matrix_semantics import MatrixSemantics
from voice_studio.synthesis.dub_local_prosody import MAX_MS, MIN_MS, shape_local_prosody
from voice_studio.synthesis.prosody_alignment import RATE, read_pcm, write_pcm


def _excerpt(input_path, interval, destination):
    """Decode one bounded local dialogue excerpt and retain the original clock offset."""
    path = Path(input_path).expanduser()
    if not path.is_absolute() or not path.is_file():
        raise ValueError("Укажи абсолютный путь к локальной дорожке.")
    start, end = interval if interval is not None else (0, None)
    path, start, end = media_interval(str(path), start, end)
    if not MIN_MS <= end - start <= MAX_MS:
        raise ValueError("Выбери фрагмент от 440 мс до 24 секунд на каждой дорожке.")
    decode_interval(path, start, end, destination, RATE, codec="pcm_s16le", channels=1)
    return start


def compare_dub_prosody(output, source_path, dub_path, source_lang, dub_lang, source_text, dub_text,
                         source_interval, dub_interval, block_plan):
    """Produce reference, baseline, corrected PCM and a sparse matrix on their separate clocks."""
    with temporary_directory(prefix="dub-local-prosody-") as folder:
        workspace = Path(folder)
        export = workspace / "result"
        export.mkdir()
        original, before, after = (export / name for name in ("source.wav", "before.wav", "after.wav"))
        source_start = _excerpt(source_path, source_interval, original)
        dub_start = _excerpt(dub_path, dub_interval, before)
        semantics = MatrixSemantics(source_lang, dub_lang)
        edited, matrix = shape_local_prosody(read_pcm(original), read_pcm(before), workspace,
                                            source_language=source_lang, dub_language=dub_lang,
                                            source_text=source_text, dub_text=dub_text, semantics=semantics,
                                            block_plan=block_plan)
        write_pcm(after, edited)
        durations = {"sourceStartMs": source_start, "dubStartMs": dub_start}
        report_path = export / "matrix.json"
        report_path.write_text(json.dumps({**durations, **matrix}, ensure_ascii=False, indent=2), encoding="utf-8")
        output.mkdir(mode=0o700, parents=True, exist_ok=True)
        destination = output / f"prosody-{uuid4().hex}"
        publish_directory(export, destination)
        return {**durations, "status": matrix["status"], "anchorCount": len(matrix.get("anchors", ())),
                "pitch": matrix.get("pitch"), "matrixPath": str(destination / report_path.name),
                "sourcePath": str(destination / original.name), "beforePath": str(destination / before.name),
                "afterPath": str(destination / after.name)}
