# AG Media Studio

Analyze video and audio locally. Find a line of dialogue, see what was on screen
when it was spoken, and return to the exact frame. Studio brings transcripts,
speaker tracks, objects and on-screen text onto one timeline. You can also
record, edit audio, compare voices and generate speech.

[Download Studio for macOS, Windows or Linux](https://github.com/PonomarevRA/ag-media/releases/latest) · [Set up models](docs/GETTING-STARTED.md) · [Connect an AI agent](docs/AGENT-SETUP.md)

![Two face tracks with measured contours. The right subject has a leftward gaze estimate. The left subject has no reliable estimate.](docs/examples/dialogue.jpg)

**Two faces, one gaze estimate.** Studio detected both faces. For F2 it estimated
a leftward gaze. For F1 one iris was unavailable, so there is no arrow. The
direction is relative to the frame and cannot tell you what someone is looking at.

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

**Settings → Mods and models → Use ag-container** is on by default. Studio
starts the open [AG Container module](voice_studio/ag_container.py) on demand.
It plans eligible parallel analysis stages against CPU, memory and GPU budgets.
A persistent process receives only numeric dependencies, resource costs and
time estimates. Studio verifies plans before executing its own model handlers.
The module requires neither Docker nor a separate SDK. It does not sandbox
untrusted code or run the models inside a Linux container.

Switch it off to close the planner and schedule locally. The choice is stored
in the workspace and survives restart. An unavailable or busy worker falls
back to local planning. Explicit runtime overrides may select another backend.
Compatible SDK installations can still use their own resident service.

## Install and run

To prepare the transcription workflow and open the Studio, run this command
from the extracted or cloned repository with Python 3.12 or later:

```sh
python -m voice_studio.app.first_run
```

On macOS the command can obtain missing tools through Homebrew. On Windows and
Linux it uses FFmpeg and whisper.cpp already available in PATH. The command
downloads the verified Whisper Base checkpoint and reuses it on later runs.
[Setup and platform prerequisites](docs/GETTING-STARTED.md)

The same guide covers a manual installation and the demonstration mode.

Optional media tools and model workers require separately provisioned engines
and model files. This source package does not include weights, FFmpeg, downloaded
engines, training datasets or recorded media. Features that depend on an absent
engine or model require that resource before processing. Review the model and
binary conditions in `THIRD-PARTY.md` before provisioning or redistribution.

## Native application

See [native distribution](docs/NATIVE-DISTRIBUTION.md) for packaging, build
prerequisites and platform status. A native package must own its local server
process and keep durable state outside its application bundle. The application
source and its platform CI templates do not establish that an installer for every
platform has been built, signed or qualified. Check the actual release artifacts
and qualification evidence for macOS, Windows and Linux separately.

## MCP and agent skills

[Agent setup](docs/AGENT-SETUP.md) covers local stdio from source, desktop MCP,
the UI bridge and smoke checks. [Agent skills](skills/README.md) contains
installation instructions for your own project and workflows for project memory,
setup, interval review, UI review and dialogue audit.

## Data and development

Keep user media, model weights and generated state outside the source repository.
`voice_paths.py` defines platform data locations and operator overrides, including
`VOICE_MODELS_DIR`, `VOICE_DEPENDENCIES_DIR` and `VOICE_TEMP_DIR`. Do not commit
local environment files, recordings, transcripts, credentials or model weights.

The [architecture guide](docs/ARCHITECTURE.md) covers package boundaries and launchers.
The [local documentation](docs/wiki/Home.md) covers the interface, models and storage. Run focused tests for the capability being changed.
For the source exporter safety contracts:

```sh
python3 -B -m unittest discover -s tests -p test_repository_export.py
```

Some integration and training checks require separately provisioned resources.
See [contributing](CONTRIBUTING.md) and [security reporting](SECURITY.md).

## Repository preparation and license

[Publishing](PUBLISHING.md) describes preparing scanned source archives for
private and public repositories. Both profiles include installation guides,
agent skills and MIT-licensed project code. The private profile adds two internal
design guides.

Original project code is licensed under [MIT](LICENSE). Third-party code,
packages, models and operating-system frameworks retain their own terms and
notices. See [third-party notices](THIRD_PARTY_NOTICES.md), the preserved
[resource record](THIRD-PARTY.md), and
[resource inventory](packaging/resource-license-inventory.json).
