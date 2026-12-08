# MCP tools and UI measurements

Use [Agent setup](AGENT-SETUP.md) to connect a local stdio client. The current catalogue is generated from the running MCP server's registrations.

## Discovery

Use `media_catalog(category="ui", query="measure", include_schema=true)` to get the measurement schema. Use `media_catalog(include_graph=true)` for the tool and category graph. The `scope` field distinguishes live UI, screenshot, timed media, model management and saved transcript operations. Tools without a category appear in `uncategorized`.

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

`video_sync_estimate` compares the common audio from two local camera
recordings. Add its `candidateOffsetMs` to a candidate timecode to obtain the
corresponding reference timecode. A status of `ambiguous`, `no-match` or
`audio-unavailable` means the tool could not estimate a reliable shift. Use
representative overlapping windows when the recordings start far apart.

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
