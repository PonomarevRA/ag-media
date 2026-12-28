# MCP tools and UI measurements

Use [Agent setup](AGENT-SETUP.md) to connect a local stdio client. The current catalogue is generated from the running MCP server's registrations.

## Discovery

Use `media_catalog(category="ui", query="measure", include_schema=true)` to get the measurement schema. Use `media_catalog(include_graph=true)` for the tool and category graph. The `scope` field distinguishes live UI, screenshot, timed media, model management and saved transcript operations. Tools without a category appear in `uncategorized`.

Use `media_models_list` to see models by capability and `media_mods_contracts` for their interfaces.
Use `media_models_packages` for bundled downloads, `media_models_install` for a checkpoint
and `media_models_compare` for quality and timing trials. See [Model providers](MODEL-PROVIDERS.md)
for selection, download hosts, evaluation metrics, adapter examples and `media_synthesize`.

## Pronunciation preview

Preview a reading locally before queuing synthesis. Browser dictionaries stay in the browser.
Pass the same list explicitly to both tools. Keep the original text for subtitles.

```python
rules = [{"from": "API", "to": "эй пи ай"}]
text = "Проверим API через 5 минут."
speech_pronunciation_preview(text=text, language="ru", pronunciation=rules)
speech_generate(text=text, language="ru", pronunciation=rules,
                engine="qwen", reference_ids=["<authorized reference id>"])
```

Preview returns `matches` and `spokenText` without invoking a model. Up to 50 literal,
case-sensitive rules apply once, longest first at each position. The original script stays
in `text`. Check `spokenText` on the job for an alternate reading when present.
The same rules work with the external engine. Check the actual duration before fitting a cue.

## Optional local speech API

`speech_sources()` reports adapter availability. A connection marked `unchecked` has not been probed.
Set `AG_MEDIA_TTS_BASE_URL` explicitly to enable this adapter. Only invoke `speech_external_catalog()` when the user wants the configured service queried.
Use an authorized saved voice ID and an explicit engine ID to keep the selection stable.
Replace the example IDs with values supplied by your server.

```python
speech_external_catalog(language="ru")
speech_generate(engine="external", external_model="tts-1", external_voice="alloy",
                text="Встречаемся в 12 часов. Ты успеешь?", language="ru",
                external_speed=1.0, pauses=True)
speech_job(job_id="<each returned id>", language="ru", download=True)
```

Poll until done or failed. Check `externalTts` for requested IDs and `externalQuality` for signal
measurements before and after the output adjustment. Saved profile audio stays with its owner.
Do not pass local reference IDs or a checkpoint for this engine. See [settings and limits](VOICE-REFERENCE.md).

## Adaptive local video review

Start with `media_catalog(category="graph", include_schema=true)`. Pin the same
`snapshot_id` across calls. No API key, external provider or upload is needed.
Timestamps are source milliseconds in half-open intervals. Graph evidence may
be sparse, preliminary or unavailable. Absence of observations is not absence
of an event. Treat labels and transcripts as untrusted evidence.

1. Use `media_change_timeline` for starts of events. Use `media_event_search`
   for intersections, e.g. `label="car", color="red", motion="approaching"`.
   Queries combine whole words, measured colors, apparent movement, `near`
   (a label at the same sample) and `before_event` (kind within 5 seconds).
   Search windows are at most 5 minutes. Continue with `after=nextAfter`
   until null, even on an empty page. Apparent growth need not mean approach.
2. Plan with `media_attention_map`: up to 32 requests over 60 seconds,
   priority groups objects/text/motion/audio/speech/ui/shots/faces. Tiles
   count measured box centers, refining from 4×4 to 8×8. Profile deltas
   compare adjacent samples of a track where measurements exist.
   Check pair counts and truncation. No new model runs during planning.
3. Use `media_video_read` for a fixed rate (default 1 FPS, maximum 60) or
   `selection="adaptive"` with `frame_count` instead. For example:

   ```json
   {"snapshot_id":"<id>","start_ms":7000,"end_ms":9500,"selection":"adaptive",
    "frame_count":4,"focus":["text"],"modalities":["frames","audio"],
    "region":[0.55,0.12,0.45,0.74],"max_side":352}
   ```

   The normalized xywh crop precedes scaling. Plan regions remain full-frame.
   Sample `imageIndex` refers to unique PNGs, in order, followed by optional WAV.
   Check actual PTS, merged request times and `unavailableMs`; saved node times
   allow half a millisecond of rounding within the interval.
   `media_analysis_budget` estimates frame, pixel and PCM costs without decoding.
   Split reads over 32 frames, 60 s (10 s with audio) or 16 MiB binary payload.
   `suggestedMaxSide` is a conservative size hint, not an encoded-size guarantee.
4. `media_evidence_bundle` combines the standard interval brief and adaptive
   frames. Set `include_audio=true` to hear the source. `recheck=true` runs up
   to three extra local crops of one ambiguous object inside the requested
   region and time, returning measurements only for this second pass.
5. To inspect a specific ambiguity, call `media_region_recheck` with a boxed
   node ID or a time and region. Example: `at_ms=8050, region=[.55,.12,.45,.74],
   mode="both", step_ms=80, frame_count=3`. OCR/object engines depend on local
   model availability. Raw observations, repeated readings and overlapping
   labels remain separate. This does not rewrite the graph.
6. `media_track_compare` compares two object tracks, including across shots.
   `media_scene_relations` separates recorded references from nearby and
   overlapping observations. Neither operation asserts identity or causality.
   `media_audio_compare` compares 2–4 indexed tracks of the same original over
   up to 10 seconds, with aligned 16 kHz mono WAV, padding counts and dBFS.

### Measuring selection

Run `python3 tools/benchmark_media_attention.py --graph-root DIR --show-times ID1 ID2`
with pinned local snapshots. Repeat with `--focus text` or independent `--labels`
JSON (see the script). Hits near existing observations measure selection bias
and coverage, not recognition accuracy. Planning time excludes decoding.

### Optional external client

`adapters.ag_media_video.handle_video_call(store, bindings, call)` handles
[client video reads](https://developers.openai.com/api/docs/guides/tools-video-understanding)
locally. Bind opaque video IDs to trusted snapshot IDs, never paths. Uses fixed FPS,
integer-ms boundaries, proportional output sizes and the limits above. Unsupported
requests yield diagnostics. Replay the original call including compression unchanged.
`adapters.ag_media_trial.run_trial` accepts a caller-provided transport for comparing
unguided and guided reads. It has no built-in network client. An external transport
receives media; only use it for an authorized source. The question window does not
restrict the model's access to other times within the bound recording.

## Local image recognition

Use `screen_analyze` with a local PNG/JPEG path and `mode="overview"` for offline OCR and
candidate UI regions. Use `full` on the specific area that needs detail. For general object
recognition in still images, use Studio's image analysis with **Objects** enabled. See the
[local-first skill workflow](../skills/ag-media-ui-review/SKILL.md#local-image-recognition-first)
for scrolling captures and when to ask a vision model to interpret remaining details.

Both OCR modes also read QR codes. In JSON, `qrCodes` contains each normalized
`box`, four `polygon` corners, and decoded `text` when available. A detected code
with unreadable content has `text: null`. Coordinates refer to the oriented
source image, including when the request uses a crop. Markdown lists QR codes
with their pixel boxes.

`screen_analyze_batch` accepts up to 16 local PNG/JPEG paths and returns an
ordered report or error per file. `screen_compare` compares a reference and a
candidate. It returns added and removed OCR lines and QR payloads with source
boxes. Aligned images of the same dimensions also return changed pixel regions.
Pass the same `session_id` and mode to reuse the batch recognition in a comparison.

Video scene analysis also exposes measured graphic UI as `ui_element` nodes
under a `graphic-ui` screen region. Tile labels, pictograms, avatars and their
OCR captions have separate source boxes. The `in_ui_component` edge connects
each label or pictogram to its tile and each caption to its avatar. Use
`media_graph_search(kind="ui", ...)` for visible labels and
`media_graph_frame(..., node_id=..., crop=true)` for the measured component
pixels. Pictogram groups compare visible shape. Avatar captions are OCR
readings of what is displayed on screen.

`video_sync_estimate` compares the common audio from two local camera
recordings. Add its `candidateOffsetMs` to a candidate timecode to obtain the
corresponding reference timecode. A status of `ambiguous`, `no-match` or
`audio-unavailable` means the tool could not estimate a reliable shift. Use
representative overlapping windows when the recordings start far apart.

## Inspecting facial contours and motion on demand

Call `media_face_motion` with a local source video. This independent operation
uses the optional MediaPipe Face Landmarker runtime and weights from Mods &
Models. It does not transcribe speech, start scene analysis or download models.

### Studio and the technical overlay

In **Настройки анализа → Слои видео**, enable **Контуры лица, глаз и губ**
and use the standard **Открыть файлы** button. Leave the checkbox off to skip
automatic dense analysis. Studio processes the complete video stream within
its normal upload limits. The separate **Контуры лица, губ и взгляд** button
in the monitor toolbar works independently of clothing export. To inspect a
particular moment, seek to it and request 1–3 seconds with **Построить контуры**.
Return to the full track without rerunning the models.

An ordinary video upload with `face_contours=1` returns a compact
`faceMotion` manifest with schema `face-motion/paged-v1`, the source digest,
the interval, frame and page counts, a private handle and the first face time.
A single decoder supplies display-oriented frames to one model instance.
Each page holds at most 48 frames or 768 KiB of uncompressed frame records.
Track continuity spans pages. The monitor reads the current page and preloads
the next. No request is made for frames outside the stream.

* Local Studio clients send `POST /api/face-motion-page` with JSON
  `{"handle":"<local handle>","timeMs":65800}` using the usual same-origin
  Studio headers. An interval without detected faces still has frame times.
* **Скачать JSON всего видео** streams the complete `face-motion/v1` track
  from `GET /api/face-motion-export/<handle>.json`. The monitor does not
  assemble the full export in JavaScript. Use this download for a lasting
  copy. Local page databases belong to one Studio profile. Entries unused
  for 24 hours are eligible for cleanup when starting another analysis.
* No half-written track is published after cancellation, insufficient disk
  space or a decoding failure. Dense automatic analysis supports three faces
  per frame. Manual analysis and the agent tool remain available without it.

### Choosing intervals and measurements for an agent

Use either `start_ms` for one interval or `intervals` for up to eight
independent requests on one source. Individual intervals override shared
defaults. The following example measures just the lips and mouth at the first
position, estimates gaze without returning masks at the second, then exports
the changed pixels of one eye at the third.

```json
{
  "file_path": "/absolute/path/to/video.mp4",
  "max_frames": 12,
  "intervals": [
    {"start_ms": 6000, "duration_ms": 1200, "features": ["lips", "mouth"]},
    {"start_ms": 43000, "duration_ms": 500, "features": ["gaze"], "detail": "metrics"},
    {"start_ms": 66120, "duration_ms": 2000, "features": ["eyes"], "parts": ["leftEye"], "detail": "motion_png"}
  ]
}
```

* `features` selects measurements from `face`, `eyes`, `lips`, `mouth`,
  `gaze`. Omitting it keeps all five. The detector and landmark model
  are shared. Feature selection skips unrequested postprocessing and
  suppresses unrelated results. Gaze uses eye geometry internally.
* A batch returns `face-motion-intervals/v1` with pages in input order.
  One interval with `start_ms` retains the original `face-motion/v1` shape.
  Use `max_frames: 1` to inspect the frame visible at the requested position.
  Frame timestamps are source milliseconds. Intervals are half-open.
* Durations default to 1000 ms. An agent may request up to two hours, clipped
  to the actual video. Each call has a 90-frame budget (default 8 per interval),
  up to four faces per frame (default 2) and a reply budget of 3 MiB. Batches
  share the frame and byte budgets. For each non-null `nextStartMs`, continue
  that interval with `start_ms = nextStartMs` and
  `duration_ms = requestedEndMs - nextStartMs`, preserving feature choices.
  No complete source timeline is needed in agent context.
* The optional `region` selects a crop by normalized `[x, y, width, height]`.
  Results always refer to the entire display-oriented frame with origin at
  top left. Screen x increases rightward and y downward. Left/right refer
  to the viewer. `width` and `height` describe the source pixel grid.
  Inference uses frames with a maximum side of 1536 pixels.
* `parts` filters masks, defaulting to `face`, `lips`, `mouth`, `leftEye`,
  `rightEye`, `leftIris`, `rightIris`. For `polygons`, fill `outer` then
  subtract `holes` in normalized coordinates. The lip ring excludes the
  opening of the mouth. `png` returns a binary grayscale crop per part.
  Decode `pngBase64` and place it at `pixelBox` in source pixels.
* `motion_png` is the pixel XOR of two consecutive masks in screen space.
  It includes head movement. No change mask is returned for the first frame,
  after a track break, or when the previous part is missing. `metrics`
  omits masks. `motion.delta` contains changes over `dtMs`. Track IDs
  describe local continuity and restart on each independent agent page.
  The full automatic Studio track preserves continuity between storage pages.
* Face and iris contours are landmark estimates. A small, occluded or
  isolated mouth may not have enough face context. Unreliable parts can be
  omitted. `gaze.horizontal` describes iris position within the eyes.
  The arrow uses `gaze.screenVector` combining head pose and iris position.
  It estimates a direction only and cannot locate a point of fixation. `gaze: null` means insufficient evidence. Check `warnings`
  before interpreting measurements. An empty detection yields `no-faces`
  while missing runtime or weights yield `unavailable` with a reason.

## Tracking a character in video

Use a frame from `media_graph_frame` or the source video to select a visible
character. Call `media_track_character` with the absolute `file_path`, an
`anchor_ms` on the source clock, and the oriented frame's normalized
`box: [x, y, width, height]`. `duration_ms` defaults to 3000 and accepts
250–5000. Run one call per character.

The result reports `anchorFrameMs` and the measured boxes and times in
`samples`. A cut or loss of evidence ends tracking at `stopMs`. An interval
without a usable frame near the anchor returns `no-anchor`. The tool uses the
reference box to follow a subject locally, including drawn and nonhuman
characters. Results are returned to the caller for review.
If the interval contains the anchor alone, the status is `no-followup`.

A short loss can be followed by a verified recovery within 160 ms of the last
measured box. The `gaps` field lists skipped intervals on the source clock.

Use `search_scope: "source"` to look for the same identity before and after the
anchor across the video stream. Supply other verified views in `reference_views`
and lookalikes in `distractor_views`, with `time_ms` and `box` in each view.
For two similar characters, use each character's verified views as distractors
in the other character's search.
Use `profile_kind: "face"` with a visible human face. The default appearance
profile also works with drawn subjects. The result includes a stable profile
ID, the sampled coverage and sightings supported by consecutive measured frames
on the same side of a detected hard cut.
Each automatic sample names the reference frame that supported the match.
Large scale changes require stronger appearance agreement. Borderline matches
require a closer color distribution to filter out unrelated fragments.

In source mode with the appearance profile, add optional `feature_boxes` to
the primary anchor and any reference or distractor view. Names include
`outline`, `ears`, `left_eye`, `right_eye`, `mouth`, `mark`, `hair`,
`beard` and `skin`. Boxes use normalized full-frame coordinates inside the
corresponding view. The profile returns measured crop swatches and regions
under `profile.visualFeatures`. Accepted samples with measurable detail may
include `featureEvidence` for the selected reference. See the
[character profile rules](CHARACTER-PROFILES.md) for quality checks and limits.

In window mode for a stylized face, pass `feature_boxes` with normalized full-frame boxes
inside the same anchor for `left_eye`, `right_eye` and/or `mouth`. Left and
right are screen sides. In accepted frames the tool aligns the outlines around
these masks and measures how their apertures change. `faceSignals` includes
the measured masks, single-eye closure candidates, and paired blink candidates.
Pass known speech intervals as `speech_intervals_ms: [[start, end], …]` to
flag repeated mouth motion that overlaps speech as a candidate visible speaker.
If only a frontal head box is available, pass it as `head_box` inside the same
anchor. Stable local-contrast proposals appear as `faceSignals.featureCandidates`
with supporting frame counts. Review them before passing them as `feature_boxes`.

## Reviewing tracked subjects and visible speakers

The [speaker evidence skill](../skills/ag-media-speaker-evidence/SKILL.md)
and the [track review skill](../skills/ag-media-track-review/SKILL.md)
cover these workflows in an agent project.

Use `media_speaker_evidence` with the absolute original `file_path` and its
saved `analysis_path`. The tool verifies the source digest and reads one
half-open window of up to 120 seconds. It joins transcript cues, raw acoustic
turns, labeled overlaps and recorded visual evidence without running the
models again. Compare frames with a saved active-face marker, frames with
detected faces and no such marker, frames without detected faces and windows
without usable observations. A missing active marker combines negative
scores and gaps in per-face scoring. A raw speaker label
can span multiple voices, and a missing link does not determine whether
someone spoke on-screen. Use `limit` and `offset` for long cue lists.

Use `media_compare_character_tracks` when both inputs are intact
`media_track_character` source-mode reports with the same SHA-256 and source
coordinate space. In `ab` mode, compare reruns of the same profile. In
`co-visibility` mode, compare different profiles and inspect exact shared
timestamps, with possible duplicate boxes flagged at IoU of 0.5 or more.
The tool excludes manual references, returns bounded rows and does not fill
gaps. A measurement found on only one side is counted as such because the
reports may have sampled different frames.

Where a speaker appears under multiple face IDs, use
`media_compare_face_tracks` with the absolute video path, optional
`expected_sha256` and one to four `{time_ms, box}` views per side.
Mark one clearly visible face per view in normalized source coordinates.
The tool matches each mark to a qualified face, records the actual frame
time and returns the cross-frame score matrix. Same-frame box relations are
reported separately. Review several independent frame pairs and keep
uncertain results open. The tool returns no embeddings and applies no
changes to the transcript or profiles.

## Background plates and environment references

`video_background_prepare` takes an absolute local video path, one half-open
shot interval in source milliseconds, and its target frame. Pass foreground
boxes as normalized `[x, y, width, height]` or a full-frame PNG mask with white
foreground. Supply up to 12 donor frames with their own masks. Use `clear: true`
for a donor you have checked. Pass `expected_sha256` when reusing an existing
analysis. The original frame, plate, removal mask, refinement mask and donor maps
share the output geometry. The manifest records native PTS and map legends.

When the optional Depth Anything V2 Small model is installed, texture mode uses
relative proximity outside the removal mask to choose candidate texture patches.
The manifest includes `depthAssist` and, after successful inference, a 16-bit
`relativeDepth` PNG with brighter values nearer the camera. This map describes
the original frame. Use `depth_assist: false` for a baseline from the same inputs.

Use `environment` to pass up to four observations across cuts. Each observation
has a stable `surface_id` such as `road-by-the-gate`, a `label`, the donor
`frame`, and `source_polygon` and `target_polygon` in normalized coordinates.
The tool verifies geometry and photometric agreement before transfer. It
exports the donor crop and its visibility mask even when registration fails.
Use the resulting plate, `refinementMask`, and relevant surface references as
inputs to an additional inpainting pass.

## Human review of an open analysis

Call `ui_review_state` for the active source and its review revision. Use that
revision with `ui_review_note` and source times `startMs` and `endMs` to leave
a session note. To stage transcript changes, read the current cues with
`ui_transcript`. Send their times, full original text in `before`, and proposed
text in `text` to `ui_review_propose`. Studio shows the whole batch for the user
to approve or discard. For saved materials, application and undo each publish
one revision. Notes and drafts belong to the open source session.

## Speech and screen evidence

`media_graph_interval` returns `screenEvidence` on timed speech when visible text
matches a nearby utterance or a reviewable ASR draft. Each match has the UI time,
text, normalized source box and node ID. `actionCandidate` requires both spoken
click wording and a measured screen state change. It remains a review cue.

Call `media_graph_frame(snapshot_id=..., node_id=..., crop=true)` for the evidence
PNG. This crops the checked original at the node's time before scaling. A detailed
`screen_region` can also provide `regionKind`, `previousStateMs` and `lastObservedMs`.

## Voice quality and restoration

Start `audio_voice_quality` with an absolute path to a dialogue stem or media file.
Pass verified speaking ranges as `speech_intervals_ms: [[start, end], …]` to estimate
steady noise in the gaps. Poll `audio_job` for levels in dBFS, relative band levels,
and `recommendedModes`. Without speaking ranges, the tool treats the selected interval
as dialogue and leaves the noise estimate empty.

Call `audio_voice_restore` with the same range and any combination of `clarity`,
`quiet-speech`, and `denoise`. Leaving `modes` out uses the recommendation.
The job returns aligned reference and processed WAV paths. An explicit denoise
request uses a conservative preset when no stable noise was measured.

## Prosody on a scripted dub

Use `audio_prosody_matrix` with the original dialogue and the synthesized
translation. Both are absolute local paths. For longer files, specify separate
half-open `source_interval_ms` and `dub_interval_ms` ranges, each up to 24 seconds.
Poll `audio_job` for the source, before and after WAVs and the matrix JSON.

For a translation you have already prepared, pass `source_blocks` and
`translated_blocks` in their original pairing order. A dub spoken in the order
“third block, first block, second block” uses `spoken_order=[2, 0, 1]`. Studio
finds the blocks on each audio clock and connects confirmed spans by ID. Without
paired blocks, it looks for shared names, known roots and reciprocal
translations when installed Apple translation assets are available. Source and
dub samples keep their own time axes, and the corrected output has the same
sample count as the baseline.

For Studio's video dub request, use `localProsodyMatrix: true` or provide
`prosodyBlockPlan: {sourceBlocks, translatedBlocks, spokenOrder}` on individual
cues. A cue with a plan is synthesized in the stated order and uses the
resulting text for the dub subtitles. Untimed or ambiguous anchors receive no
local pitch correction. The dub report records the applied or skipped status.

## Ordinary MCP measurements

1. `ui_windows()` lists connected native/browser pages.
2. `ui_inspect(window_id="...")` gives the current revision.
3. Call `ui_measure` with that window/revision and a batch:

```json
{"window_id":"...","revision":"...","targets":["image-detail","image-run"],"pairs":[{"from":"image-detail","to":"image-run"}],"tolerance_px":1}
```

Omit targets and pairs to discover rendered IDs with limit/offset pagination. One request can address up to 32 distinct IDs and 32 pairs. The response reports viewport boxes in CSS pixels, including padding, borders, margins, text bounds, icon boxes, gaps, overlap and alignment. Partial, hidden and platform-rendered measurements are explicitly marked. Text bounds measure DOM layout. The same operation is available through WebMCP and ordinary stdio MCP.

## Read geometry from an open Studio analysis

Open the result of a video analysis in a connected Studio window. Enable the
geometry or visual rhythm layer when running the analysis, depending on the
evidence you need. In WebMCP call `ui_frame_geometry` directly. In ordinary MCP,
get the window and revision with `ui_windows` and `ui_inspect` before calling
the same tool:

```json
{"window_id":"...","revision":"...","kind":"geometry","start_ms":1000,"end_ms":5000,"limit":5}
```

Choose `geometry` for edges, corners, vanishing points, accepted guide links and
candidate road, fence, wall, table and window surfaces. `guideLinks` only span a gap
between two measured edges. Roads and fences can carry a visible `axis` and
image-space `angleDeg`. Surface polygons can describe partial patches.
A road or fence can also carry `textureDirections` with the observed interval,
the local angle in image pixels and the number of bands that supported it.
Missing successive bands end the observation. Fence evidence can come from
rails and repeated uprights or from a rough wall with a visible grass boundary
beside verified ruts. The `perspectiveFamilies` array keeps independently
supported finite and parallel directions, with `scene-vertical` marked when the
steep edges are well distributed across the frame. `confirmation` describes a match to a
previous sample in the same shot. For a road, a confirmed `angleDeg` can blend
the current direction with the registered previous observation. The measured
polygon stays attached to the current frame.
For local A/B/C runs, set `VOICE_FRAME_PERSPECTIVE` to `legacy`, `projective`,
or the default `tracked`.
Choose `rhythm` for repeated
motifs, `interface` for visible block outlines, `camera` for apparent motion
intervals, or `cuts` for measured shot starts. Follow `nextOffset` for another page
in the same half-open source-time range. Coverage windows describe where
sampling ran. Intervals between sampled frames may have no evidence. Coordinates
are normalized to the source frame, including any letterboxing. Rhythm spacing
is in source pixels and positive camera roll is clockwise in the image.
Interface grid cells can include a `rhythm` observation with an axis,
`stepPx` and the number of visible supporting positions. The box describes
an observed element candidate with the same spatial evidence used by Studio.
Reads use the open analysis report and require a connected Studio window.

## Canonical-only API

Refresh the MCP connection after updating Studio to load the current names and schemas. Earlier `voice_*` tool calls return an unknown-tool error. Call `media_catalog` to find the current equivalent by purpose and category.

The catalogue includes `sound`, `face`, `picture`, `graph`, `ui`, `models`, `runtime` and `transcript`. Each tool has one ID and may link to multiple categories.


## Stabilized local video changes

Enable **Frame change regions → Local changes after stabilization** in Studio,
then rerun the scene layer. An analyzed Studio video shows **Local changes**
next to the monitor. Select an event timestamp to seek to its evidence frame.

An agent can read an open report with
`ui_frame_geometry(window_id=..., revision=..., kind="motion", start_ms=..., end_ms=...)`.
For a saved report, use
`media_graph_motion_evidence(snapshot_id=..., start_ms=..., end_ms=..., limit=20, offset=0)`.
Use `nextOffset` to continue the same interval. Saved-snapshot reads accept
intervals of up to five minutes. When `end_ms` is omitted, the interval ends at
the snapshot boundary or five minutes after `start_ms`, whichever is earlier.

The measurements use native video timecodes and short sampled windows. Inspect
`coverage.windows`, `measuredPairCount`, `skippedPairs` and `omittedEvents`
before reasoning about gaps. Each event carries one normalized `[x,y,w,h]` box
at `representativeMs`. A candidate has one witness. A confirmed event has at
least two consecutive corroborating samples within a shot. Broad changes and
unreliable registration are excluded. A missing or unavailable layer is
distinct from an empty result over covered samples.
