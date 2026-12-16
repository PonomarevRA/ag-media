"""Expose independently queued dialogue checks and vector-free voice profiles to agents."""

from pathlib import Path
import re
from time import monotonic
from typing import Annotated

from mcp.types import ToolAnnotations
from pydantic import Field

from voice_studio.app.dialogue_audit_service import audit_media, identify_source, read_report, validate_bindings
from voice_studio.core.mcp_lanes import AsyncWorkLane
from voice_studio.mcp.media_graph_mcp import GraphBuildQueue
from voice_studio.speech.visible_speaker_evidence import evidence_window, project_speaker_evidence
from voice_studio.speech.voice_profile_public import public_voice_profile, public_voice_evidence

StrictInteger = Annotated[int, Field(strict=True)]


def register_dialogue_tools(mcp, studio_root):
    """Register independent audit/profile work and return resources for session cleanup."""
    queue = GraphBuildQueue(result_key='audit', label='проверки диалога')
    read_lane = AsyncWorkLane('voice-profile-read', capacity=2)

    @mcp.tool()
    def dialogue_audit(file_path: str, analysis_path: str, turns_path: str | None = None,
                             rerun: bool = False, max_windows: int = 6,
                             max_audio_ms: int = 30000, timeout_seconds: int = 180) -> dict:
        """Queue a separate source-bound audit of speaker boundaries, mixed phrases and missing text.

        The source must fit 2 GiB. For larger media, extract audio within the limit and run
        media_transcribe with speakers=true on that audio. Audit the same audio and its own JSON.
        Audio-only review cannot verify lip movements.
        analysis_path is a saved complete or speech-ready report with speechTurns. For an older
        report supply a measured turns_path JSON, or repeat only speech analysis first.
        rerun=True re-recognizes only bounded clean candidate clips, preserving raw ASR.
        Audio profiles, raw labels and evidence are not speaker-identity probabilities.
        Poll dialogue_audit_job; video and UI tools remain independently callable.
        """
        if not 0 <= max_windows <= 100 or not 0 <= max_audio_ms <= 600000 or not 1 <= timeout_seconds <= 3600:
            raise ValueError('Проверь бюджет проверки: 0–100 окон, до 600 секунд аудио и до 3600 секунд работы.')
        return queue.submit(audit_media_job, studio_root, file_path, analysis_path, turns_path,
                            rerun, max_windows, max_audio_ms, timeout_seconds)

    @mcp.tool()
    def dialogue_audit_job(job_id: str) -> dict:
        """Read the separate dialogue audit job, artifact path and review-required ASR suggestions."""
        return queue.status(job_id)

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
    @read_lane.offload
    def media_speaker_evidence(file_path: str, analysis_path: str,
                               start_ms: StrictInteger = 0, end_ms: StrictInteger | None = None,
                               limit: StrictInteger = 50, offset: StrictInteger = 0) -> dict:
        """Inspect saved speech, visual attribution and measured face coverage on one source clock.

        Pass absolute paths to the original media and its SHA-256-bound Studio JSON report.
        Reads up to 120 seconds starting at start_ms, with at most 100 cues per page.
        Unknown frames, no-face frames and faces without a saved active marker have separate
        counts. The report cannot distinguish unscored tracks from negative per-face scores.
        A sampled active box is a candidate reference. No inference, identity merge or edit runs.
        """
        report = read_report(analysis_path)
        start, end = evidence_window(report, start_ms, end_ms, limit, offset)
        hashes = validate_bindings(report)
        if not hashes:
            raise ValueError("В отчёте отсутствует SHA-256 исходника.")
        deadline = monotonic() + 30

        def check():
            """Keep source verification bounded even on a slow disk."""
            if monotonic() >= deadline:
                raise TimeoutError("Не удалось проверить исходник за 30 секунд.")

        identity = identify_source(file_path, check)
        if identity["sha256"] != hashes[0]:
            raise ValueError("Отчёт относится к другому исходнику.")
        return project_speaker_evidence(report, identity["sha256"], start, end, limit, offset)

    @mcp.tool()
    @read_lane.offload
    def speaker_profiles(analysis_path: str, profile_id: str | None = None) -> dict:
        """Read bounded vector-free digital voice profiles and their source-clock cue evidence.

        Explicit speaking-video takes priority when available; weak video falls back to audio.
        Status is provisional. An abstention is not another person. No private embeddings return.
        """
        report = read_report(analysis_path)
        layer = report.get('voiceProfiles')
        layer = layer if isinstance(layer, dict) else {}
        profiles = layer.get('profiles')
        profiles = profiles if isinstance(profiles, list) else []
        profiles = [clean for row in profiles[:64] if (clean := public_voice_profile(row)) is not None
                    and (profile_id is None or clean['id'] == profile_id)]
        ids = {row['id'] for row in profiles}
        cues = []
        matched_count = 0
        for row in report['segments']:
            if not isinstance(row, dict) or not isinstance(row.get('voiceProfileId'), str) or row['voiceProfileId'] not in ids:
                continue
            start, end = row.get('startMs'), row.get('endMs')
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= 7200000:
                continue
            matched_count += 1
            if len(cues) < 500:
                raw = row.get('speaker')
                cues.append({'startMs': start, 'endMs': end,
                             'rawSpeaker': raw if type(raw) is int else None, 'voiceProfileId': row['voiceProfileId'],
                             'evidence': public_voice_evidence(row.get('voiceProfileEvidence'))})
        digest = report.get('sourceDigest')
        digest = digest if isinstance(digest, str) and re.fullmatch(r'[a-f0-9]{64}', digest) else None
        version = layer.get('version')
        version = version[:80] if isinstance(version, str) else None
        return {'version': version, 'sourceDigest': digest,
                'profiles': profiles, 'cues': cues, 'truncated': matched_count > 500,
                'meaning': 'provisional-model-evidence; not identity probability'}

    return queue, read_lane


def audit_media_job(root, file_path, analysis_path, turns_path, rerun, max_windows, max_audio_ms, timeout_seconds):
    """Translate positional queue parameters into the service's explicit bounded options."""
    return audit_media(Path(root), file_path, analysis_path, turns_path=turns_path, rerun=rerun,
                       max_windows=max_windows, max_audio_ms=max_audio_ms, timeout_seconds=timeout_seconds)
