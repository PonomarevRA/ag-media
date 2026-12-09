---
name: ag-media-speaker-evidence
description: Check who appears to speak in a saved AG Media analysis by reviewing acoustic turns, visible speech, and face coverage at source timecodes.
---

# Review visible speakers

1. For a repeat review, use `agent-memory` to look up the source, report revision
   and interval. Reuse matching evidence. Discover `media_speaker_evidence`
   with `media_catalog(query="media_speaker_evidence", include_schema=true)`.
   If it is missing, verify the connected Studio MCP build.
2. Supply the original local `file_path` and its Studio JSON `analysis_path`,
   both absolute. The report must hold a matching source SHA-256. Set
   `start_ms` and `end_ms` to a half-open interval of up to 120 seconds on the
   source clock. Use `nextOffset` for additional cue pages on the same interval.
3. Compare each cue's `rawSpeaker`, `audioTurns` and `audioOverlaps` with
   `visualFace` and `visibleSpeechIntervals`. Read the timeline coverage before
   interpreting gaps. `noFaceFrames` counts covered samples without a
   detected face. `faceWithoutActiveFrames` counts samples with a face and
   no saved active marker, which can include gaps in per-face scoring.
   `unscoredFaceFrames` and `unknownFrames` identify other coverage gaps.
4. For a disputed cue, review the original picture and audio at its timecode.
   `activeFaceSample` provides a candidate frame and box when available.
   For possible duplicate face IDs, use `ag-media-track-review`. For missing
   words, mixed speech or boundary errors, use `ag-media-dialogue-audit`.

Report the source time, recorded acoustic label, visual evidence and any
unresolved gap. A raw label can span multiple voices. A count of visual
links measures attribution coverage. Confirm speaker assignments against
the source before proposing edits.
