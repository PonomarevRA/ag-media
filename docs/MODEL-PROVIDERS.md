# Connecting a model to AG Media Studio

See the [voice and model selection guide](VOICE-SYNTHESIS-JOURNEY.md) for a first take and a listening comparison.

A capability identifies the work. A provider implements it. Each provider can offer
multiple models, for example Base and Small for one Whisper executable. The Studio
settings panel and MCP share one local mod registry. Existing single-model providers
keep their v1 manifests and default routing.

## Find and install a model

Open **Моды и модели → Модели по задачам**. Built-in IDs and capabilities come from
[catalog.yaml](../voice_studio/builtin_mods/catalog.yaml), using the JSON-compatible
subset of YAML 1.2. Keep IDs stable across upgrades. Studio combines these definitions
with discovered providers, local files and platform requirements.

`media_models_list(language="ru", task="asr", memoryMiB=2048)` marks recommendations.
Use a capability or a group (`tts`, `asr`, `video`, `objects`, `depth`, `cleanup`, `audio`, `other`).
The budget covers estimated weight size. Peak working memory can be higher.
`media_models_list(capability="synthesis.tts", includeExternal=True)` also queries
VoiceStudio on loopback for active and curated models. Studio leaves VoiceStudio's
global model selection unchanged.

Call `media_models_packages()` for bundled downloads and progress through the local
Studio server. Pass an advertised `installGroup` to start a download. For independent
weights, choose a new ID and a single file up to 4 GiB.

```python
media_models_install(id="local.base", capability="speech.asr", path="~/Models/ggml-base.bin")
media_models_install(
    id="local.depth", capability="vision.depth",
    repo="onnx-community/depth-anything-v2-small",
    revision="34f40a4c93991327074907b51792dbc27e7d6f1c",
    filename="onnx/model_q4f16.onnx",
    sha256="eca72971aea64216d767c70c534160de53b5435b588d362bac6dbd5a73f9bf1e",
)
```

The importer accepts Whisper GGML `.bin` for whisper.cpp and compatible single-file ONNX
for `vision.objects` (NanoDet), `vision.faces` (YuNet), `vision.face-embedding` (SFace),
`vision.expressions`, `vision.depth` and `speech.embedding-resource`. The native loader
must support the graph's inputs and outputs. A matching hash verifies the file's bytes.
Review its license and the disabled adapter before enabling and selecting it as below.

### Update download addresses

Edit [model-hosts.json](https://github.com/PonomarevRA/ag-media/blob/main/voice_studio/mods/model-hosts.json)
on public main. Add an exact lowercase host from the
[Hub documentation](https://huggingface.co/docs/hub/main/models-downloading) to
`huggingFace.redirectHosts`. Exclude paths, ports, credentials and wildcards.
The checkpoint importer uses the bundled list first. On an unfamiliar HTTPS redirect
within Hugging Face's namespaces it checks that fixed GitHub raw file once per transfer.
The request contains no model URL. An unavailable or malformed list leaves only the
bundled hosts enabled. Changes can add addresses to existing installations with this
loader. Removing a bundled address requires shipping an updated bundle. Public imports
always require SHA-256. Local file imports make no host list requests.

## Compare providers without changing settings

```python
media_models_compare(
    capability="speech.asr", language="ru", repeats=2,
    candidates=[{"id": "builtin.whisper-small"},
                {"id": "builtin.gigaam-v4", "capability": "speech.asr.ru"}],
    source="/absolute/test.wav", reference="Сегодня мы сравниваем две модели распознавания речи.",
)
```

Use 2–6 distinct enabled candidates with optional `modelId`, 1–3 repeats and a local
input up to 64 MiB. Keep audio within 30 seconds and text within 500 characters.
MCP reports per-run timing and median latency, including worker startup and loading
where applicable. Input normalization and the subsequent speech judge are excluded.
Audio results include the ratio of processing time to audio duration. At least two
successful candidates are required to rank by median loss, breaking ties by speed.
The winner does not change settings.

| Task | Reference and loss |
| --- | --- |
| `speech.asr`, `vision.ocr` | Expected text and word error rate (WER). |
| `synthesis.tts` | Supply voice audio in `source`, its transcript in `referenceText` and the script in `reference`. A fixed ASR measures intelligibility by WER. Naturalness requires listening. |
| `audio.denoise` | Expected transcript and WER after cleanup using the same ASR. |
| `vision.objects` | Comma-separated labels including repeats, or `[]` for none. Loss is one minus count-aware F1. Box location is unscored. |
| `vision.depth` | Absolute path to a matching grayscale PNG with nearer pixels brighter. Loss is relative depth mean absolute error. |

## Try a local speech recognizer

1. In **Моды и модели**, create a disabled **Whisper · локальные модели GGML**
   template. The equivalent MCP call is `media_mods_template(id="local.whisper", template="whisper-local")`.
2. Review [the adapter](../voice_studio/mods/templates/whisper-local/model.py)
   and [its manifest](../voice_studio/mods/templates/whisper-local/mod.json).
   It uses the installed whisper.cpp CLI and existing files under `Models/whisper`.
   Check the filenames before selecting a model. No weights are installed.
3. Use `media_mods_list()` to find the package directory and fingerprint. Enable the
   reviewed copy in Studio or call `media_mods_enable(id="local.whisper", fingerprint=reviewed_hash)`.
4. Choose the provider and model under `speech.asr`, or make these MCP calls.

```python
catalog = media_models_list(capability="speech.asr")
media_mods_select(capability="speech.asr", id="local.whisper",
                  modelId="ggml-small-q5_1.bin", expectedRevision=catalog["revision"])
```

An explicit ASR replacement handles the supplied language, including automatic
detection. It takes precedence over Russian routing. Clear the override with
`media_mods_select(capability="speech.asr", id=None)` to restore host routing,
including the optional Russian provider. This preserves the adapter's saved settings.

## Choose an integration boundary

| Capability | Adapter responsibility |
| --- | --- |
| `speech.asr` | Return one transcription per input job, in order, with segment offsets in milliseconds. |
| `speech.asr.ru`, `audio.classification` | Implement the Russian speech pass or the sound classification stage using its published contract. |
| `synthesis.tts` | Render the speech job into the WAV path in `payload["job"]["output"]` for the Studio speech pipeline. |
| `vision.ocr` | Return readings keyed by the integer job IDs encoded as decimal strings, plus stage statuses. Boxes use normalized source coordinates. |
| `vision.objects` | Return `{"modelPath": "/absolute/path/to/weights"}` compatible with the native detector and its decoder. |
| `vision.scene-batch`, `vision.visual-batch` | Supply complete stage results for a different inference pipeline. Consult `studio.scene` or `studio.visual`. |
| `synthesis.audio`, `synthesis.video` | Render a prompt to a new WAV or MP4 via MCP. Supply your own generator. |

Use `media_mods_contracts()` for versioned schemas, units and supported conversions.
For example, one OCR job with ID 10 could return
`[{"10":[{"text":"Studio","box":[0.2,0.3,0.1,0.1]}]},{"local":"ok"}]`.
Unrequested IDs and boxes extending outside the image are rejected.
The [ASR seconds example](../voice_studio/mods/templates/asr-seconds/mod.json)
demonstrates how to convert a vendor-specific format.

## Write an adapter

Place a unique package in the application data directory under
`MediaMods/packages/<id>/`. The environment variable `VOICE_MEDIA_MODS_DIR`
overrides the parent of `packages`. A package contains `mod.json` and the Python
entrypoint. Here is an example manifest for an adapter you supply.

```json
{
  "apiVersion": 1,
  "id": "local.render",
  "name": "Local renderer",
  "version": "1.0.0",
  "capabilities": [{
    "id": "synthesis.video",
    "entrypoint": "model.py:run",
    "modelSetting": "checkpoint",
    "contract": {"id": "studio.generated-media", "version": 1}
  }],
  "settingsSchema": {
    "type": "object",
    "properties": {
      "checkpoint": {"type": "string", "enum": ["fast", "full"],
                     "enumLabels": ["Preview", "Full quality"]}
    }
  },
  "settings": {"checkpoint": "fast"},
  "license": "MIT (example adapter)",
  "provenance": "Local renderer example"
}
```

Bind each model selector to a separate string setting with a default. List 1–64
distinct IDs of up to 160 characters in `enum`. Optional `enumLabels` provide
display names in the same order. The manifest's `models` metadata is descriptive.
The adapter maps each declared ID to a trusted model or runtime. Replace
`render_with_your_backend` below with the actual inference call.

```python
def run(payload, settings):
    """Render the requested clip to the host-owned destination."""
    render_with_your_backend(model=settings["checkpoint"], prompt=payload["prompt"],
                             duration_ms=payload["durationMs"], output=payload["output"])
    return {"status": "ok"}
```

Rescan, review the package and enable its exact fingerprint. Then select
`local.render` for `synthesis.video` and call
`media_synthesize(kind="video", prompt="Clouds over hills", durationMs=3000)`.
For audio, select a provider for `synthesis.audio` and use `kind="audio"`.
The duration is a target from 1 to 120000 ms. The worker has a 900-second budget.
Studio checks the staged file's type, stream, size (up to 2 GiB) and duration
(up to 120 seconds) before publishing under `generated/` in the workspace.
The tool returns the path, measured metadata, provider and model ID.
`media_mods_test` invokes an enabled adapter with a supplied payload and checks its
response. Use `media_synthesize` to verify and publish the actual generated file.

## Selection and trust

- Discovery reads metadata without executing the adapter. Python workers can
  access local files and the network. Enable only trusted code. Changed packages
  require a fresh review. External weight files remain outside the package hash.
- `GET /api/mods/models` lists provider status, explicit selections and available
  choices. `modelId` is the configured variant. Built-in `artifactReady` describes
  local prerequisites. A successful inference requires a working runtime and weights.
- `POST /api/mods/select` accepts the same fields as `media_mods_select`. Provider
  and variant are saved together. On a stale revision, refresh before retrying.
  Running analyses and queued speech takes retain their captured settings.
  The settings hash contributes to the relevant analysis cache key.
- External VoiceStudio engines have their own selection state. Studio shows
  `active_model_id` and the provider's `curated_models` when reported. Speech
  requests use the engine ID and leave the remote global selection unchanged.
