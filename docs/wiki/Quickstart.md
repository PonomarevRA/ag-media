# Quick start for video analysis and Whisper transcription

[Русский](Quickstart-ru.md) · [All guides](Home.md) · [AG Media Studio](../../README.md) · [Download](https://github.com/PonomarevRA/ag-media/releases/latest)

## First recording in the desktop app

- Install a build for your operating system. Check that Whisper and the models for the selected layers are available in Settings.
- Open Analysis and select a short video with speech and a visible caption. Choose transcription and the scene layer for text and objects.
- Wait for the relevant layers to finish. Pick a transcript line, play the audio and compare the caption with the source frame. Inspect track details on the timeline.

## Transcribe from source

From the project root, run this with Python 3.12 or later. On Windows use `py -3` in place of `python3`. The launcher downloads Whisper Base on first use. On macOS it can use Homebrew. On Windows and Linux install FFmpeg and whisper.cpp on PATH first.

```text
python3 -m voice_studio.app.first_run
```

## Try the demo from source on macOS or Linux

Use Python 3.12 or later. Run the commands for your platform from the repository root and open `http://127.0.0.1:8767/`. Demo mode uses test tones.

```text
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-core.txt
.venv/bin/python ag_media_studio.py --demo --port 8767
```

## Try the demo in Windows PowerShell

```text
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-core.txt
.\.venv\Scripts\python.exe ag_media_studio.py --demo --port 8767
```

## Identity and compatibility

| Surface | Behaviour |
| --- | --- |
| Product / MCP server | `ag-media-studio` |
| New entry points | `ag_media_studio.py`, `ag_media_studio_mcp.py` |
| Project directory | Choose the directory name when cloning or extracting the source |
| Existing entry points | `server.py`, `voice_mcp.py` remain valid |
| Python imports | The `voice_studio` namespace remains compatible |
| Assets and settings | Existing `Voice Studio` folders, `VOICE_*` variables and browser keys remain valid |

For production work, omit `--demo` and select a separate workspace with `--data`. Read `docs/AGENT-SETUP.md` and `skills/README.md` in the repository to connect agents.

- [Models and storage](Models-and-storage.md)
- [Interface guide](Interface.md)
