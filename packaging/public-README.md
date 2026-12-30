# AG Media Studio

**English** · [Русский](README.ru.md)　|　[Download](https://github.com/PonomarevRA/ag-media/releases/latest) · [Quick start](https://github.com/PonomarevRA/ag-media/wiki/Quickstart) · [Wiki](https://github.com/PonomarevRA/ag-media/wiki) · [Connect an AI agent](docs/AGENT-SETUP.md)

**Local video analysis, speech transcription and an MCP server for AI agents.**
Find a line in an interview, jump to the frame where it was spoken and check
who was visible. In a screen recording, compare the instructions with the text
that actually appeared. Studio puts speech, speakers, objects and OCR results
on the same timeline.

![Two face tracks with measured contours. The right subject has a leftward gaze estimate. The left subject has no reliable estimate.](docs/examples/dialogue.jpg)

**Two faces, one gaze estimate.** Studio estimated a leftward gaze for F2.
One iris was unavailable for F1, so there is no arrow. The direction is
relative to the frame. It cannot establish what someone is looking at.

## What can I do with Studio?

| Task | Try this |
| --- | --- |
| Transcribe an interview | Use [Whisper for speech-to-text and speaker diarization tools](docs/wiki/Models-and-storage.md) to review who spoke when. Check short turns against the audio. |
| Review a product demo | Match narration to [on-screen text and object tracks](#follow-objects-across-frames). Open a source frame to verify a label. |
| Compare voice samples | Generate the same line with different text-to-speech models, then [switch voices at the same playback position](docs/wiki/Pipeline.md). |
| Give an agent evidence | Connect via the [Model Context Protocol (MCP)](docs/wiki/Agents.md). Ask for a time range, source frames and any gaps in coverage. |

Studio runs on macOS, Windows and Linux. Local inference needs the corresponding
engines and model files. Downloads and external AI clients have separate data
flows. Check what you share before connecting a client.

## What Studio measured

These examples use AI-generated photos. We made short clips by holding a
portrait still or panning across a photo. Studio 0.1.24 analyzed the clips
locally. The figures show selected measurements with labels added for this
guide. They illustrate the output on these inputs, without testing accuracy
on real footage.

### Follow objects across frames

![Three samples at 0.2, 1.8 and 3.8 seconds showing a bicycle in blue and a backpack in yellow. Ten detections appear on each track.](docs/examples/bike.jpg)

The bicycle and backpack each kept a single track ID across ten samples in a
four-second pan. The rings mark the three frames shown above. The pan moves
both objects across the image, so the tracks alone cannot establish their
speed in the real world.

### Locate text and objects together

![At 0.9 seconds the laptop, cup and bottle are outlined in blue. The two text regions read DESIGN REVIEW and 10:30.](docs/examples/desk.jpg)

At **0.9 s**, the blue boxes locate the cup, laptop and bottle. The yellow
boxes locate two lines read by OCR. Studio read both `DESIGN REVIEW` and
`10:30` again at **1.9 s** and **3.0 s**. These are sampled observations.
The time on the laptop is text in the scene, independent of the video clock.

### Inspect eyes, lips and head movement

![A close-up with separate outlines for the face, eyelids, irises, lips and mouth. Head yaw is 4.5 degrees and estimated gaze yaw is 17.2 degrees.](docs/examples/portrait.jpg)

The head faces almost forward, while the estimated gaze points right. The
white contour follows the face, cyan and green mark the eyes and irises,
and pink and yellow separate the lips from the mouth opening.

Enable **Face, eye and lip contours** in **Video layers** for a whole clip.
For a short interval, agents can call [`media_face_motion`](docs/MCP-TOOLS.md#inspecting-facial-contours-and-motion-on-demand)
with a local video path and request just the layers they need. For example,
these arguments inspect eyes and gaze during the first two seconds.

```json
{
  "file_path": "/path/to/interview.mp4",
  "start_ms": 0,
  "duration_ms": 2000,
  "features": ["eyes", "gaze"],
  "detail": "polygons"
}
```

The optional MediaPipe Face Landmarker runtime and model must be installed.
This request runs independently of transcription. Agents can also use
[`media_graph_interval` and `media_graph_frame`](docs/MCP-TOOLS.md) to check
a time range against the underlying frames before reporting a finding.

## AG Container for Studio

Studio 0.1.26 installers include the AG Container 0.3.1 workers.
**Settings → Mods and models → Use ag-container** is on by default.
You can run Studio without installing the standalone AG Container app,
an SDK or Docker. Models still require their own weights.

macOS and Linux use the resident planner. Windows uses the pipe-based
planner. All three builds include memory-aware model launch selection for
compatible models. The planner receives numeric costs, dependencies and
time estimates. Studio verifies its schedule before executing the work.
On macOS, Whisper Base setup can reuse a verified copy from the optional
AG Container catalog. Studio checks both file size and SHA-256.

The [worker source](workers/ag_container) and [module checksums](packaging/container-runtime.json)
ship with Studio. New worker versions arrive through Studio updates. The full
developer SDK and standalone generation tools are separate products.
For optional [Track-OCR](docs/FRAME-CHANGES.md), Studio can reuse the detector
output on identical inputs and limit the size of text recognition batches.

Switch it off to close the planner and schedule locally. The choice is stored
in the workspace and survives restart. An unavailable or busy worker falls
back to local planning. Explicit runtime overrides may select another backend.
Compatible SDK installations can still use their own resident service.

## Install and run

[Download a desktop build](https://github.com/PonomarevRA/ag-media/releases/latest)
and check the [model requirements](docs/wiki/Models-and-storage.md) for the layers you need.

To run from source, open the repository root with Python 3.12 or later.
This command sets up transcription and launches Studio.

```sh
python -m voice_studio.app.first_run
```

On macOS the command can install missing tools via Homebrew. On Windows and
Linux, put FFmpeg and whisper.cpp on PATH first. The launcher downloads and
verifies the Whisper Base checkpoint and reuses it on later runs.
See the [demo instructions](docs/wiki/Quickstart.md) or the [detailed setup guide in Russian](docs/GETTING-STARTED.md).

Optional features need their own engines and model files. This source package
excludes weights, FFmpeg, downloaded engines, training datasets and recorded media.
Check [third-party conditions](THIRD-PARTY.md) before downloading or redistributing them.

## Documentation and development

- [Wiki](https://github.com/PonomarevRA/ag-media/wiki) covers the editor, analysis layers, models and storage. An offline edition is available in Studio under **Documentation**.
- [Agent setup](docs/AGENT-SETUP.md) covers desktop MCP, local stdio, the UI bridge and smoke checks. [Agent skills](skills/README.md) cover interval review, UI review and dialogue audits.
- [Architecture](docs/ARCHITECTURE.md) and [native distribution](docs/NATIVE-DISTRIBUTION.md) explain module boundaries, launchers and platform build requirements. Check the release notes for available builds and signing status.
- Keep recordings, credentials, transcripts and weights outside Git. See `voice_paths.py` for `VOICE_MODELS_DIR`, `VOICE_DEPENDENCIES_DIR` and `VOICE_TEMP_DIR`.

Run the tests for the capability you change. To check the source exporter, run

```sh
python3 -B -m unittest discover -s tests -p test_repository_export.py
```

Some integration and training checks need extra resources.
See [contributing](CONTRIBUTING.md), [security reporting](SECURITY.md)
and [preparing scanned source archives](PUBLISHING.md).

## License

Original project code is licensed under [MIT](LICENSE). Third-party code,
packages, models and operating-system frameworks retain their own terms and
notices. See [third-party notices](THIRD_PARTY_NOTICES.md), the preserved
[resource record](THIRD-PARTY.md), and
[resource inventory](packaging/resource-license-inventory.json).
