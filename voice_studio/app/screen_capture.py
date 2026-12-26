"""Recognize native screen-capture audio and join saved observations on the playback clock."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from time import monotonic
import wave

from voice_paths import temporary_directory
from voice_studio.app.live_capture import CAPTURE_MODELS, audio_info, transcribe_chunk
from voice_studio.app.media_pipeline import transcribe_uploaded_media
from voice_studio.mod_runtime import mod_scope, submit_with_context

SESSION = re.compile(r"[0-9a-f]{32}")
MAX_RECORDING_MS = 2 * 60 * 60 * 1000
MAX_TRANSCRIPT_BYTES = 32 * 1024 * 1024
MAX_PCM_BYTES = 16_000 * 2 * 6 + 44
SOURCES = ("system", "microphone")
# Raise quiet speech after cleaning, compress stronger phrases and leave room for AAC peaks.
VOICE_LEVEL = "acompressor=threshold=0.1:ratio=2:attack=8:release=160:makeup=3,alimiter=limit=0.84:level=false:latency=true"
# Recorded microphones can be tens of dB below full scale. Gate residual noise
# first, then raise and compress speech before the AAC encode.
MIC_LEVEL = (
    "agate=threshold=0.0009:range=0.025:ratio=2.8:attack=1:release=110:knee=2,"
    "acompressor=threshold=0.008:ratio=3.3:attack=8:release=120:makeup=20,"
    "alimiter=limit=0.78:level=false:latency=true"
)


def noise_filter(directory, level):
    """Use one noise reduction profile for the saved track and short recognition copies."""
    from voice_studio.audio.audio_processing import DENOISE_MODEL

    neural = DENOISE_MODEL.is_file()
    if neural:
        (directory / "denoise.rnnn").symlink_to(DENOISE_MODEL)
    if level < 3:
        if neural:
            mix = (0, 0.3, 0.6)[level]
            return f"arnndn=m=denoise.rnnn:mix={mix}"
        return f"afftdn=nr={level * 4}:nf=-36"

    # At 48 kHz RNNoise buffers 10 ms and afftdn buffers 25 ms. Flush their tails
    # before trimming the delay so a chunk boundary cannot swallow a final consonant.
    delay = 1200 + (480 if neural else 0)
    filters = [f"apad=pad_len={delay}", "highpass=f=80:p=1"]
    if neural:
        # RNNoise classifies quiet speech more reliably at a typical input level.
        # Keep some of the speech it misses and restore the gain before the gate.
        filters.extend(["volume=4", "arnndn=m=denoise.rnnn:mix=0.72", "volume=0.25",
                        "afftdn=nr=4:nf=-56:gs=5"])
    else:
        filters.append("afftdn=nr=16:nf=-36:gs=5")
    # Gentle expansion between words, with a low threshold for consonants.
    filters.extend([
        "agate=threshold=0.0015:range=0.5:ratio=1.6:attack=1:release=190:knee=4",
        f"atrim=start_sample={delay}", "asetpts=PTS-STARTPTS",
    ])
    return ",".join(filters)


def clean_recognition_copy(path, frames, level):
    """Filter only a temporary ASR copy and preserve the original 16 kHz sample count."""
    from voice_studio.synthesis.engines import ffmpeg

    output = path.with_name("clean.wav")
    effect = f"aresample=48000,{noise_filter(path.parent, level)},{VOICE_LEVEL},aresample=16000"
    ffmpeg(["-i", str(path), "-af", f"{effect},apad,atrim=end_sample={frames}",
            "-c:a", "pcm_s16le", "-ar", "16000", str(output)], cwd=path.parent, timeout=5)
    return output


@mod_scope
def recognize_screen_audio(pcm, start_ms, language, *, labels=None, session=None, source=None, speaker_floor=0,
                           model="auto", cleanup=0, references=None):
    """Use the existing local live recognizer on an independent mono PCM window."""
    if model not in CAPTURE_MODELS or type(cleanup) is not int or not 0 <= cleanup <= 4:
        raise ValueError("Неизвестная модель или уровень очистки речи.")
    if model == "gigaam-v4":
        language = "ru"
    if language not in ("auto", "ru", "en") or not 0 <= start_ms <= MAX_RECORDING_MS:
        raise ValueError("Некорректный язык или таймкод записи.")
    if (labels is not None or (cleanup == 4 and references is not None)) and (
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
                if not 0 < frames <= 16_000 * 6:
                    raise ValueError("Некорректная длительность WAV.")
                raw = audio.readframes(frames)
                if len(raw) != frames * 2:
                    raise ValueError("Некорректная длительность WAV.")
        except (EOFError, wave.Error) as exc:
            raise ValueError("Не удалось открыть звуковой фрагмент.") from exc
        if cleanup == 4:
            from voice_studio.app.capture_isolation import isolate_block
            reference = references.align(session, source, start_ms, raw) if references is not None else None
            cleaned, mode = isolate_block(raw, reference)
            speech = path.with_name("clean.wav")
            with wave.open(str(speech), "wb") as target:
                target.setparams((1, 2, 16000, frames, "NONE", "not compressed"))
                target.writeframes(cleaned)
        else:
            speech = clean_recognition_copy(path, frames, cleanup) if cleanup else path
        if labels is not None:
            result = recognize_labeled_audio(speech, start_ms, language, labels, session, source, speaker_floor,
                                             model=model)
        else:
            segments, _, warnings, _ = transcribe_chunk(speech, start_ms, language, monotonic() + 30, model_id=model)
            if warnings:
                raise ValueError(warnings[0])
            result = {"segments": [{key: row[key] for key in ("startMs", "endMs", "text")} for row in segments]}
        if cleanup == 4:
            result["isolation"] = mode
        return result


def recognize_labeled_audio(path, start_ms, language, labels, session, source, speaker_floor, *,
                            model="auto"):
    """Use one sample-aligned copy for silence checks, ASR, turns and speaker profiles."""
    from voice_studio.speech.live_speakers import segment_live_speakers

    duration, audible = audio_info(path)
    if not audible:
        return {"segments": []}
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="capture-diarization") as worker:
        predicted = submit_with_context(worker, segment_live_speakers, path)
        words, _, warnings, _ = transcribe_chunk(path, 0, language, monotonic() + 30, words=True, model_id=model)
        turns, speaker_warning = predicted.result()
    if warnings:
        raise ValueError(warnings[0])
    if not words:
        return {"segments": []}
    cues, matching_warning = labels.label(path, words, turns, duration, start_ms, session, source, speaker_floor)
    return {"segments": cues, "speakerWarning": speaker_warning or matching_warning}


def recording_paths(root, identity, *, allow_audio=False):
    """Accept only a saved native session and its two regular, local files."""
    if not isinstance(identity, str) or not SESSION.fullmatch(identity):
        raise ValueError("Неизвестная сессия записи.")
    recordings = root / "screen-recordings"
    folder = recordings / identity
    if recordings.is_symlink() or not recordings.is_dir():
        raise ValueError("Ожидалась локальная запись Studio.")
    if not folder.exists() and not folder.is_symlink():
        # Resolve only the full opaque ID, never a path supplied by the caller.
        matches = [item for item in recordings.iterdir() if item.name.endswith(f" [{identity}]")]
        if len(matches) != 1:
            raise ValueError("Не удалось однозначно определить папку записи.")
        folder = matches[0]
    video, transcript = folder / "screen.mov", folder / "transcript.json"
    if allow_audio and not video.exists() and not video.is_symlink():
        video = folder / "audio.mov"
    if any(path.is_symlink() for path in (recordings, folder, video, transcript)):
        raise ValueError("Ожидалась локальная запись Studio.")
    if not video.is_file() or not transcript.is_file():
        raise ValueError("Сначала сохрани оба файла записи.")
    if folder.name != identity:
        read_transcript(transcript, identity)
    return video, transcript


def save_clean_audio(root, identity):
    """Publish a separate AAC file atomically, retaining one synchronized track per recorded input."""
    from tempfile import TemporaryDirectory
    from voice_studio.app.capture_archive import clean_track_metadata
    from voice_studio.core.analysis_cancel import check_cancelled
    from voice_studio.synthesis.engines import ffmpeg

    media, transcript = recording_paths(root, identity, allow_audio=True)
    info = read_transcript(transcript, identity)
    level = info.get("cleanup", 0)
    if type(level) is not int or not 0 <= level <= 4:
        raise ValueError("Некорректная настройка очистки.")
    output = media.with_name("clean.m4a")
    if output.is_symlink():
        raise ValueError("Ожидался файл в папке записи.")
    fallback = False
    if not output.exists():
        with TemporaryDirectory(prefix=".clean-", dir=media.parent) as scratch:
            folder = Path(scratch)
            if level == 4:
                from voice_studio.app.capture_archive import write_isolated_audio
                fallback = write_isolated_audio(media, info.get("sources"), folder)
            else:
                # Even with ASR preprocessing disabled, keep a mild listening copy.
                effect = f"aresample=48000:async=1:first_pts=0,{noise_filter(folder, level or 1)}"
                sources = info.get("sources")
                filters = ["-af", f"{effect},{VOICE_LEVEL}"]
                maps = ["-map", "0:a"]
                if sources is not None:
                    if sources not in (["system"], ["microphone"], ["system", "microphone"], ["microphone", "system"]):
                        raise ValueError("Неверные источники звука записи.")
                    maps = []
                    filters = []
                    for index, name in enumerate(sources):
                        maps.extend(["-map", f"0:a:{index}"])
                        filters.extend(clean_track_metadata(index, name))
                        level_filter = MIC_LEVEL if name == "microphone" else VOICE_LEVEL
                        filters.extend([f"-filter:a:{index}", f"{effect},{level_filter}"])
                ffmpeg(["-protocol_whitelist", "file", "-f", "mov", "-xerror", "-i", str(media), *maps,
                        *filters, "-c:a", "aac", "-b:a", "96k", "clean.m4a"], cwd=folder, timeout=1800)
            check_cancelled()
            (folder / "clean.m4a").replace(output)
    return {"saved": output.is_file(), **({"fallback": True} if fallback else {})}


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
