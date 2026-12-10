"""Recognize native screen-capture audio and join saved observations on the playback clock."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from time import monotonic
import wave

from voice_paths import temporary_directory
from voice_studio.app.live_capture import audio_info, transcribe_chunk
from voice_studio.app.media_pipeline import transcribe_uploaded_media
from voice_studio.mod_runtime import mod_scope, submit_with_context

SESSION = re.compile(r"[0-9a-f]{32}")
MAX_RECORDING_MS = 2 * 60 * 60 * 1000
MAX_TRANSCRIPT_BYTES = 32 * 1024 * 1024
MAX_PCM_BYTES = 16_000 * 2 * 6 + 44
SOURCES = ("system", "microphone")


@mod_scope
def recognize_screen_audio(pcm, start_ms, language, *, labels=None, session=None, source=None, speaker_floor=0):
    """Use the existing local live recognizer on an independent mono PCM window."""
    if language not in ("auto", "ru", "en") or not 0 <= start_ms <= MAX_RECORDING_MS:
        raise ValueError("Некорректный язык или таймкод записи.")
    if labels is not None and (
        not isinstance(session, str) or not SESSION.fullmatch(session) or source not in SOURCES
        or type(speaker_floor) is not int or not 0 <= speaker_floor <= 100_000
    ):
        raise ValueError("Некорректная сессия разделения голосов.")
    with temporary_directory() as folder:
        path = Path(folder) / "capture.wav"
        path.write_bytes(pcm)
        try:
            with wave.open(str(path), "rb") as audio:
                if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
                    raise ValueError("Ожидался WAV PCM, моно, 16 кГц.")
                frames = audio.getnframes()
                if not 0 < frames <= 16_000 * 6 or len(audio.readframes(frames)) != frames * 2:
                    raise ValueError("Некорректная длительность WAV.")
        except (EOFError, wave.Error) as exc:
            raise ValueError("Не удалось открыть звуковой фрагмент.") from exc
        if labels is not None:
            return recognize_labeled_audio(path, start_ms, language, labels, session, source, speaker_floor)
        segments, _, warnings, _ = transcribe_chunk(path, start_ms, language, monotonic() + 30)
        if warnings:
            raise ValueError(warnings[0])
        return {"segments": [{key: row[key] for key in ("startMs", "endMs", "text")} for row in segments]}


def recognize_labeled_audio(path, start_ms, language, labels, session, source, speaker_floor):
    """Decode timed words alongside diarization on one short PCM window."""
    from voice_studio.speech.live_speakers import segment_live_speakers

    duration, audible = audio_info(path)
    if not audible:
        return {"segments": []}
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="capture-diarization") as worker:
        predicted = submit_with_context(worker, segment_live_speakers, path)
        words, _, warnings, _ = transcribe_chunk(path, 0, language, monotonic() + 30, words=True)
        turns, speaker_warning = predicted.result()
    if warnings:
        raise ValueError(warnings[0])
    if not words:
        return {"segments": []}
    cues, matching_warning = labels.label(path, words, turns, duration, start_ms, session, source, speaker_floor)
    return {"segments": cues, "speakerWarning": speaker_warning or matching_warning}


def recording_paths(root, identity):
    """Accept only a saved native session and its two regular, local files."""
    if not isinstance(identity, str) or not SESSION.fullmatch(identity):
        raise ValueError("Неизвестная сессия записи.")
    recordings = root / "screen-recordings"
    folder = recordings / identity
    video, transcript = folder / "screen.mov", folder / "transcript.json"
    if any(path.is_symlink() for path in (recordings, folder, video, transcript)):
        raise ValueError("Ожидалась локальная запись Studio.")
    if not video.is_file() or not transcript.is_file():
        raise ValueError("Сначала сохрани оба файла записи.")
    return video, transcript


def read_transcript(path, identity):
    """Load a versioned transcript written by the capture panel."""
    with path.open("rb") as source:
        payload = source.read(MAX_TRANSCRIPT_BYTES + 1)
    if len(payload) > MAX_TRANSCRIPT_BYTES:
        raise ValueError("Файл расшифровки слишком большой.")
    result = json.loads(payload)
    if not isinstance(result, dict) or result.get("version") != 1 or result.get("session") != identity:
        raise ValueError("Файл расшифровки относится к другой записи или версии.")
    return result


def speech_timeline(transcript):
    """Validate saved cues and retain the source of overlapping speech."""
    rows = transcript.get("segments")
    if not isinstance(rows, list):
        raise ValueError("Нет списка реплик.")
    result = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Некорректная реплика.")
        start, end = row.get("startMs"), row.get("endMs")
        source, text = row.get("source"), row.get("text")
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= MAX_RECORDING_MS + 6000
                or source not in SOURCES or not isinstance(text, str) or not text.strip()):
            raise ValueError("Некорректная реплика или её таймкод.")
        cue = {"source": source, "startMs": start, "endMs": end, "text": text.strip()[:1500]}
        if type(row.get("speaker")) is int and row["speaker"] > 0:
            cue["speaker"] = row["speaker"]
        if row.get("overlap") is True:
            cue["overlap"] = True
        result.append(cue)
    return result


def screen_timeline(scene):
    """Summarize distinct visible OCR and object readings on measured frames."""
    frames = []
    previous = None
    for frame in scene.get("frames", ()):
        text = tuple(dict.fromkeys(
            row["text"].strip() for row in frame.get("text", ()) if row.get("text", "").strip()
        ))
        objects = tuple(dict.fromkeys(
            row["label"] for row in frame.get("objects", ()) if row.get("label")
        ))
        observation = (frame.get("shot"), text, objects)
        if (text or objects) and observation != previous:
            message = " · ".join([*text[:8], *objects[:8]])[:1500]
            frames.append({"source": "screen", "startMs": frame["timeMs"], "text": message})
        # A frame that skipped both detectors says nothing about continuity.
        if frame.get("panelChecked") or frame.get("objectChecked") or text or objects:
            previous = observation
    return frames


def saved_timeline(path, identity):
    """Read speech and any live OCR carried by this version of the transcript."""
    transcript = read_transcript(path, identity)
    rows = speech_timeline(transcript)
    observations = transcript.get("screenUpdates")
    if observations is None:
        return rows
    if not isinstance(observations, list):
        raise ValueError("Некорректный список изменений экрана.")
    for row in observations:
        if not isinstance(row, dict):
            raise ValueError("Некорректное изменение экрана.")
        start, text = row.get("startMs"), row.get("text")
        if (type(start) is not int or not 0 <= start <= MAX_RECORDING_MS
                or not isinstance(text, str) or not text.strip()):
            raise ValueError("Некорректный текст экрана или его таймкод.")
        rows.append({"source": "screen", "startMs": start, "text": text.strip()[:1500]})
    return rows


@mod_scope
def analyze_screen_recording(root, identity):
    """Analyze the video and load the saved speech timeline in parallel, then join by time."""
    video, transcript = recording_paths(root, identity)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="screen-transcript") as worker:
        saved = submit_with_context(worker, saved_timeline, transcript, identity)
        report = transcribe_uploaded_media(root, "auto", video, scene=True, selected_stages=("scene",))
        visual = report.get("sceneEvidence") or {}
        rows = saved.result()
        live = {(row["startMs"], row["text"]) for row in rows if row["source"] == "screen"}
        rows.extend(row for row in screen_timeline(visual) if (row["startMs"], row["text"]) not in live)
    rows.sort(key=lambda row: (row["startMs"], row["source"]))
    return {"rows": rows, "visualStatus": visual.get("status", "unavailable"),
            "durationMs": report.get("durationMs", 0)}
