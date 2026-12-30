# Connecting a model to AG Media Studio

See the [voice and model selection guide](VOICE-SYNTHESIS-JOURNEY.md) for a first take and a listening comparison.

A capability identifies the work. A provider implements it. Each provider can offer
multiple models, for example Base and Small for one Whisper executable. The Studio
settings panel and MCP share one local mod registry. Existing single-model providers
keep their v1 manifests and default routing.

## Choose fallback OCR for video and screenshots

Open **Настройки → Моды и модели → Установка моделей** and install
**Резервный OCR (PP-OCRv5 Mobile)** once. The two ONNX weights total 12.7 MB.
Studio also installs a separate CPU runtime. Analysis works offline.

Under **Выбор обработчиков**, keep **Текст в кадре** on its default for Apple
Vision with repair. **Резервный OCR** selects the repair provider independently.

- **Авто** prefers the enabled PP-OCRv5 Mobile detector with
  `eslav_PP-OCRv5_mobile_rec`. Until installed, it uses an available Tesseract
  with Russian and English data.
- Pick **Tesseract Russian + English** to restore the previous repair path.
- An explicit PP-OCRv5 selection reports missing resources as unavailable.
  Explicit primary OCR choices retain their strict behavior.

Only failed crops and blank isolated lines (modes 7 and 13) enter repair.
A valid blank on an ordinary frame stays blank. Specialized Tesseract-only
checks retain their own language and confidence thresholds.

User mods can provide `vision.ocr-fallback` with the `studio.ocr` result contract.
Each job contains a zero-based batch index, local crop path, unit bounds,
width and height. Return normalized crop-relative boxes keyed by index.
Studio projects them onto the original frame and preserves successful readings.

## Clone a recorded voice with OmniVoice

On Apple Silicon, install **OmniVoice BF16 MLX** under **Моды и модели**.
Choose a Russian or English recording with an accurate transcript. The first
selected clip supplies the voice and speaking pace for the whole take.
The audio stays local. The model and its audio tokenizer require about 2.04 GB
of downloads. See [third-party notices](../THIRD-PARTY.md).

Use the **Синтез** page to compare OmniVoice and Qwen with the same sample.
Leave global provider selection unset during a comparison. A global selection
overrides the engine requested by a job, including video dubbing.

OmniVoice video dubbing preserves the generated tempo unless a cue specifies
`tempo`. Studio can use the full cue interval. Shorten the translation or
set an explicit tempo if no complete take fits. Automatic vowel and phrase
acceleration are disabled for this provider.

When a Japanese reference transcript contains kana, Russian dubbing allows
extra generation time. For lines of up to six Russian words, Studio tries a
longer Russian take by the same speaker from the current export. It checks
the words and speaker similarity locally before reuse. The report records
the one-based `russianReferenceCue` only when this succeeds. Without a verified
take Studio keeps the source reference. Check the result by ear for timbre.

### Automatic Russian dub selection

OmniVoice compares up to three complete takes per cue when local GigaAM v4,
ERes2Net and a separated source track are available. The comparison requires
at least 800 ms of source speech window and a cue of at most 16 seconds.
Setting a cue's `tempo` skips the comparison. Set `omniTakeSelection` to
`false` in the video dub metadata to use the first fitting take throughout.
Trying more takes costs extra synthesis time.

The selector minimizes GigaAM word error against the spoken text. Local
Whisper can help break ties. For one or two words, a take that both recognizers
read exactly wins over a disputed reading. At equal GigaAM word accuracy the score is speaker
cosine minus 0.02 per dB of mean spectral deviation (capped at 12 dB) and
0.10 times the Whisper word error rate (capped at 1). Nine bands
cover 90–7000 Hz on active frames. The score ranks candidates within one
cue and does not measure a probability. It does not apply EQ to the audio.

### Russian character references

For Russian OmniVoice exports, select the same reviewed profile for the character
across episodes. The picker shows the number of retained samples as `RU × N`.
Automatic matches use an unambiguous source voice ID or the exact audio fingerprint
when no ID exists. A changed excerpt requires a fresh speaker check. Speaker numbers
and display names never link characters across videos.

Studio stores up to six distinct dry WAVs per identity in the local workspace
database, separate from the human recording corpus. A ranked winner needs
4–24 Russian words, 2–12 seconds of audio, matching GigaAM and Whisper readings,
speaker cosine of at least 0.50 against both the scene and the original prompt,
and at most 4 dB mean band error. These are conservative defaults. Manual tempo,
pitch changes and the pitch-shifted anime style are excluded from learning.
Deleting a saved profile removes its samples.

After a successful export the next job can reuse the best checked voice, with
the original available for the final attempt. Look for `russianProfileReference`
in the cue report. Generated descendants never enter the library. Set
`omniRussianHistory` to `false` in the video dub request to bypass saved samples
and learning for that export. Ordinary single-phrase Russian OmniVoice synthesis
with a saved profile also checks the dry baseline against the recorded sample.
Comparison jobs keep their original reference.

Check `cues[].takeSelection` in `dub-report.json`. The one-based `selected`
index refers to fitting candidates. The report lists each candidate's seed,
word errors and acoustic measurements when available. `needsReview` flags
observed text mismatches or an incomplete comparison. Even exact ASR
matches can miss a foreign accent or a mispronounced name.

```python
media_models_packages(installGroup="omnivoice")
# Once installed, use the version of an existing Russian profile.
speech_generate(engine="omnivoice", language="ru", profile_version=1,
                text="Уже утро? А я думал, у нас ещё есть время.")
```

The default mode uses 32 steps. For a faster preview select
`media_mods_select(capability="synthesis.tts", id="builtin.omnivoice", modelId="preview")`
(16 steps). Use `modelId="quality"` for 32 steps. Restore per-job routing with
`media_mods_select(capability="synthesis.tts", id=None)`.

## Find and install a model

Open **Моды и модели → Модели по задачам**. Built-in IDs and capabilities come from
[catalog.yaml](../voice_studio/builtin_mods/catalog.yaml), using the JSON-compatible
subset of YAML 1.2. Keep IDs stable across upgrades. Studio combines these definitions
with discovered providers, local files and platform requirements.

`media_models_list(language="ru", task="asr", memoryMiB=2048)` marks recommendations.
Use a capability or a group (`tts`, `asr`, `video`, `objects`, `depth`, `cleanup`, `audio`, `other`).
The budget covers estimated weight size. Peak working memory can be higher.
`media_models_list(capability="synthesis.tts", includeExternal=True)` also queries
the loopback server specified by `AG_MEDIA_TTS_BASE_URL`. No endpoint is assumed.
Only the built-in models and installed providers appear in the Studio model manager.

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
| `synthesis.tts` | Supply voice audio in `source`, its transcript in `referenceText` and the script in `reference`. A fixed ASR measures intelligibility by WER. Optional `speakerCosine` measures voice similarity against the source with `speakerEncoder`. Higher is closer. This value does not affect the WER ranking. Naturalness requires listening. |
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
