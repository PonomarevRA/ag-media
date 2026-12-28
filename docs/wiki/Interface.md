# Read object tracks, OCR and facial contours in the editor

[Русский](Interface-ru.md) · [All guides](Home.md) · [AG Media Studio](../../README.md) · [Download](https://github.com/PonomarevRA/ag-media/releases/latest)

Select a cue or seek on the timeline. Turn on the technical overlay and check the source time and track ID. A box marks a detection at one time. A track links observations across frames. Camera motion can move a box even when the object is still.

For OCR, compare the recognized text with the frame. For eye and lip contours, enable the optional facial layer for the video or use the separate face control under the monitor for a short interval. This requires MediaPipe Face Landmarker. A missing arrow means a direction may be unavailable.

![Schematic editor screen regions and tracks.](assets/workspace.svg)

Colours indicate data types; this is not a recognition result.

| Region | Responsibility and source |
| --- | --- |
| Navigation | Studio, recording/transcription, history, storage, settings: `studio-navigation.js`, `studio-shell.js` |
| Monitor | Native video and source-clock overlays: `editor-workspace.js`, `video-overlay.js` |
| Transport | Playback, labelled analysis-grid step and technical-overlay, download and clothing-mask icons below the video: `video-shortcuts.js` |
| Transcript | Collapsible inspector and cue editing: `transcript-inspector.js`, `transcript-editor.js` |
| Timeline | Layers, seeking, fit, zoom and density: `video-timeline.js` |
| Profiles | Speaker/object evidence and appearance timelines: `speaker-profile-dialog.js`, `video-object-profile.js` |

## Read the technical layer

![Schematic head, body, gaze, object and UI boxes.](assets/frame-layers.svg)

Orange: head/face. Teal: body. Green: object. Purple: interface. Use IDs and source time as well as colour.

- Head and body boxes are different. Gaze is a direction estimate, not an attention point.
- The cue, profile and active overlay should agree on speaker identity.
- Classifier-estimated facial expressions do not establish internal feelings, intent or truthfulness.
- For uncertain objects inspect the original label, confidence, other appearances and contained objects.
- Open the original frame when inspecting an expression or object. A bounding box is not a segmentation mask.

## Controls

- Space plays/pauses when focus is outside text editing.
- Transport arrows use the labelled analysis grid; Shift + arrow seeks one second.
- Escape closes an active dialog while preserving the workspace.
- Use the globe to switch languages. In Settings → Languages → Language packs download the JSON template, fill in `locale` and `name`, translate the values under `messages`, then add the file and select the language. Keep keys and placeholders like `{0}` unchanged. Missing entries use English. The speech language is independent.
- App settings offer retro/modern/editor with light/dark modes. The wiki follows the system light/dark theme.

- [Audio and processing](Pipeline.md)
