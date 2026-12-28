# AG Media Studio for local video and audio analysis

[Русский](Home-ru.md) · [AG Media Studio](../../README.md) · [Download](https://github.com/PonomarevRA/ag-media/releases/latest)

What was on screen when the speaker mentioned a deadline? Transcribe the recording with Whisper, open the matching cue and check the text in the frame with OCR. Studio aligns speech, speaker tracks, objects and on-screen text by source time.

## Choose a task

- [Install Studio and transcribe your first clip](Quickstart.md)
- [Check face contours, gaze estimates, object tracks and OCR](Interface.md)
- [Compare speech synthesis models and edit audio](Pipeline.md)
- [Connect an AI agent via MCP and verify a time range](Agents.md)

![Schematic editor: navigation, monitor, transcript, transport and tracks.](assets/workspace.svg)

Use the monitor (02) to check a line from the transcript (03) at the selected time on the timeline (05). Open the schematic to zoom in.

## How to check a result

Open the original frame and play the surrounding audio. A speaker label groups similar voices. A face track shows who was visible. Check both before attributing a line. If a layer was skipped, record that gap when sharing findings.

## Setup and source code

- [Choose models and locate stored data](Models-and-storage.md)
- [Understand the architecture](Architecture.md)
- [Find a source module](Modules.md)
- [Run checks and rebuild the documentation](Development.md)

Open Documentation from the Studio menu for offline help in English and Russian. The diagrams use synthetic examples.
