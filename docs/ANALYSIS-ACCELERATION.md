# Studio analysis acceleration

The native desktop service and the loopback server initialize the same policy
in `voice_studio/inference_pilot.py` before starting workers. MCP connects to
that service. Importing the package alone leaves the caller's environment alone.

## Adaptive analysis in 0.1.24

Studio enables ag-container by default. In Settings → Mods and models,
clear **Use ag-container** to use local scheduling. The public packages work without
Docker or the private worker SDK.

To try adaptive video analysis in a source checkout, stop the existing server and run

```sh
AG_MEDIA_SUSTAINED=1 AG_MEDIA_WINDOW_RELEASE=1 \
AG_MEDIA_DEVICE_GRAPH=1 AG_MEDIA_RESIDENT_SCAN=1 \
AG_MEDIA_PROXY_PACK=1 AG_MEDIA_RECOVERY_REUSE=1 AG_MEDIA_RECOVERY_QUEUE=1 \
./run.sh
```

These switches apply to this launch. Restart without them to restore normal settings.
The controller samples process-tree RSS during video analysis. macOS also supplies
thermal pressure. After thermal throttling, each increase in concurrency requires
ten seconds of low memory usage and normal thermal readings. Loss of the signal
pauses recovery. On a host without a thermal sensor, memory pressure alone can
reduce and restore concurrency. If RSS is unavailable, affected work runs serially.

Set `AG_MEDIA_RSS_TARGET_MIB` to lower the scheduling target in MiB. Active work can
finish above the target. Each mapped range of grayscale frames for active-speaker
analysis is at most 8 MiB. A borrowed frame can remain valid after its window ends.

The optional Core ML paths for the Light-ASD visual encoder and ERes2Net voice
embeddings require separately prepared, verified graphs. These graphs and model
weights are outside this release. The standard paths remain available without
them. Primary speaker diarization still runs through Sherpa.

## Operation

* Existing project storage, installed model directories and upload routes stay
  in place. There is no separate pilot workspace or automatic model download.
* Studio shares decoded frames for compatible constant-rate clips. The temporary
  file may use up to 4 GiB. Another 4 GiB of free space must remain. Unsupported
  clocks, inadequate space and failed verification use the original video.
* Light-ASD can reuse face tracks, aligned audio features and proxy clips.
  A verified host and model profile selects the execution device. In the absence
  of an approved profile, the reference path remains available.
* OCR keeps exact crop results within one analysis. Native streaming requests
  process up to 12 images at a time. A valid empty list means no text. An entire
  batch of failed images retires the child. A new process retries the unfinished
  suffix within the remaining deadline. The existing repair path handles any
  unresolved images.
* Geometric UI hypotheses describe candidate shapes. They do not establish
  clickability or confirm that an element is a real control.

## Scheduling scene and geometry

Studio selects scene, geometry and rhythm by default. For videos with sound up
to 120 seconds, the scheduler can start geometry when the scene clock and shot
boundaries are available. It requires a verified shared frame store, at least ten
CPU slots, an 8 GiB memory budget and permission to overlap stages. It checks
memory again at launch and allows one background pass with one to three workers
per Studio process. The final report checks source identity, frame times, cuts,
face masks and sample order. Stale or incomplete work triggers the ordinary
pass. Cancellation drains the child before releasing shared frames.

The geometry layer reports compute time even if the final stage only waited a
millisecond. Overlapping stage times cannot be added to estimate total latency.
Peak memory can increase while scene and geometry workers are both active.
Whisper accounts for unfinished face preparation. The UI pass can reuse tile
counts from decoded frames, with up to two pending grayscale images. Current
OCR readings still determine whether a screen qualifies.

## Configuration

The standard profile directory is `Acceleration/v1` below the per-user
`voice_paths.application_data()` directory. On macOS this is
`~/Library/Application Support/Voice Studio/Acceleration/v1`. Profiles are
machine specific. Keep them and any compiled helpers outside Git. The local
macOS build includes validated helpers under `Contents/Resources/bin`.
A regular source install can use the existing native build and CPU paths.
Never copy binaries from a different OS or hardware target into the app.

To calibrate Light-ASD, run `python3 -B tools/bench_asd.py --apply --repeats 3`
with the same Studio Python runtime and installed Light-ASD and vision models.
This compares synthetic inputs against real weights. Recheck a real upload
before drawing conclusions about total throughput.

Set overrides before launching the service. Restart the process to apply them.

| Variable | Effect |
| --- | --- |
| `AG_MEDIA_PILOT=0` | Disable the acceleration policy and shared decode. |
| `AG_MEDIA_PILOT_DEVICE=cpu` | Disable automatic GPU selection. |
| `AG_MEDIA_SHARED_DECODE=0` | Skip the temporary shared frame file. |
| `AG_MEDIA_GEOMETRY_OVERLAP=0` | Run geometry after scene completion. |
| `AG_MEDIA_ASR_BUDGET=0` | Restore the earlier speech budget during face preparation. |
| `AG_MEDIA_UI_PREFETCH=0` | Compute tile counts during regular UI selection. |
| `AG_MEDIA_OCR_STREAM=0` | Run native OCR without persistent workers. |
| `AG_MEDIA_OCR_REUSE=0` | Disable the exact crop cache. |
| `AG_MEDIA_PILOT_HOME` | Override the per-user calibration directory. |

## Verification

Run `python3 -B -m unittest discover -s tests -p 'test_acceleration_*.py'`
and `python3 -B scripts/build_wiki.py --check`. Full regression tests require
the vision dependencies. For A/B uploads use separate temporary workspaces
and identical input bytes and query options. Check the model stage statuses,
speech timestamps, OCR text, scene data and geometry in addition to elapsed
time. Summed child RSS can count shared pages multiple times.

## Runtime scheduling

Studio can start scene analysis while speech is running on eligible short
videos. It checks the final source, face regions and shot boundaries before
accepting early results. Light-ASD and geometry share a CPU gate within each
Studio process. On supported POSIX systems, geometry can read selected frames
through a bounded, read-only mapping. Ordinary decoding remains available.

The default `AG_MEDIA_RUNTIME_MODE=auto` compares complete, uncached runs of
the same input and settings on this host. Two slow runs with the same set
of changes trigger a local fallback when each exceeds the median of the
last two controls by more than both 10 percent and 500 ms. For comparisons
use `control` or `trial` without updating the history. To disable individual
features, set `AG_MEDIA_SCENE_OVERLAP=0`, `AG_MEDIA_FRAME_SHARE=0`,
`AG_MEDIA_GEOMETRY_EXTRA=0` or `AG_MEDIA_SCENE_WARMUP=0`.

## Running without Docker

Studio and the adaptive pilot use `AG_MEDIA_GRAPH_BACKEND=auto`. No engine
probe, VM, image pull or Docker installation is part of automatic startup.
A Studio user does not need an SDK checkout when the desktop package includes
the Studio worker modules. Models, weights, FFmpeg and accelerator support
retain their own requirements.

| Mode | What runs | Where it works |
|---|---|---|
| `auto` | Use a configured native runtime first on Linux, otherwise the resident SDK if available, otherwise the built-in planner. | All desktop hosts |
| `resident` | A trusted Python worker from the ag-container SDK over a private Unix socket. | macOS and Linux with the SDK |
| `native` | The Linux ag-container executable with a dedicated read-only root, network namespace and 96 MiB address-space limit per payload process. | Qualified Linux hosts only |
| `local` | Studio's in-process numeric scheduler. | All desktop hosts, including Windows |
| `docker` | The original, separately prepared Linux image. | Explicit selection on a host with a local Unix engine socket |

The planner only receives numbers for dependencies, estimated durations and
CPU, memory and GPU capacity. Models and media processing stay on the host.
The resident process runs as the current user. It cannot provide Linux
container isolation and must only run built-in trusted work. No mode accepts
scripts or commands over the planning channel. Do not use the scheduler
as an isolation boundary for arbitrary code. Experimental model queues
are separate opt-ins and retain their previous defaults.

A busy planner, oversized message, invalid response, missing service or
deadline can select `local`. Service failures trigger a 30-second cooldown.
Studio checks dependencies and capacity before accepting a plan. It retains
at most 16 verified numeric graphs in memory for the resident mode. A cache
hit is labelled `ag-container-resident-cache`. The worker retires after five
idle seconds. A new graph can restart it. Set `AG_MEDIA_PILOT_EVENTS` to a
private file for `graph_service`, `graph_cache` and `graph_fallback` events.
Windows stays local for graph scheduling. Setting `AG_MEDIA_PILOT=0` also
keeps automatic planning in process.

### Build and verify a private desktop package

The standard local desktop build uses ag-container automatically when the
pinned wheel is staged in this checkout. Provision the private 0.2.0a8 wheel
from ag-container on the build machine. End users need no wheel or setup.

```sh
mkdir -p build/ag-container
cp "$AG_CONTAINER_HOME/dist/ag_container_sdk-0.2.0a8-py3-none-any.whl" build/ag-container/
```

The new wheel includes the resource planner for supported speech models.
If absent, a pinned 0.2.0a7 wheel retains monitoring and the previous launch logic.
A pinned 0.2.0a6 wheel remains supported without queue monitoring. The builder never searches the home
directory, sibling repositories or package indexes. A mismatched digest fails
the build. An absolute `AG_MEDIA_BUNDLE_SDK_WHEEL` overrides the local path.
Set it to `off` for a standalone build even on a prepared machine. Public
source exports omit the private wheel and remain standalone by default.
The desktop source copier checks the pinned SHA-256 and
copies only the resident, batching, observation, launch and adaptive modules selected for that version. On macOS the private
build also compiles the opt-in NanoDet Metal provider with its matching shader.
Using this provider still requires the optional ONNX environment. Use clean
site-packages. Keep SDK builds private. Do not add SDK files to public exports.
The desktop readiness response exposes `capabilities.graphPlanner` for the
selected mode. An actual plan request is needed to rule out runtime fallback.

Run this check from the Studio source directory. Supply the directory
containing the packaged `voice_studio` and `ag_container` packages.
A requested service must handle **both** plans or the check exits nonzero.

```sh
python3 -I -B runtime/check.py resident --studio "/path/to/Contents/Resources/studio"
```

For a source checkout instead, set `AG_CONTAINER_SDK` to the absolute
`sdk/python` directory and run `sh runtime/check.sh resident`.
Use `sh runtime/check.sh local` for the reference. The expected start
times are `[30, 0, 40]` and `[0]`. Use Python 3.12 or later.

### Native Linux runtime without Docker

Prepare an empty destination on the target host under a trusted parent.
Build the binary with the ag-container Makefile. Run as a dedicated
unprivileged user without supplementary groups. The kernel must allow
unprivileged user, PID, mount, IPC, UTS and network namespaces and seccomp.
Use a trusted CPython installation and the system ELF loader. Keep the
runtime tree under the operator's control. The native resource limits
do not reproduce Docker's outer cgroup memory and process caps.

```sh
make -C "$AG_CONTAINER_HOME" ag-container
export AG_MEDIA_CONTAINER_HOME="$HOME/ag-media-planner-v1"
python3 -I -B runtime/prepare_linux.py "$AG_CONTAINER_HOME/ag-container" "$AG_MEDIA_CONTAINER_HOME"
sh runtime/check.sh native
```

The preparer copies the trusted interpreter, standard library Python
sources, linked libraries and Studio planner. It refuses to replace
an existing destination and runs both checks inside the actual container
before publishing. Build a fresh directory when the interpreter, system
libraries or `voice_studio/task_graph.py` change. If the host disallows
namespaces, use the resident SDK for trusted tasks.

### Optional Docker comparison

Only for the original lab with a prebuilt `ag-container-lab:local` image.

```sh
docker build --network=none --pull=false -f runtime/Dockerfile -t ag-media-graph:pilot .
sh runtime/check.sh docker
```

Set `AG_MEDIA_GRAPH_BACKEND=docker` to run this comparison in Studio.
Override `AG_MEDIA_DOCKER_SOCKET` only for a trusted local engine.
Rebuild the image after changing `task_graph.py`.

## Runtime v8

The default scene path keeps the existing batch scheduler. The experimental
NanoDet modes are opt-in. Set the process environment before launching Studio.

| Variable | Effect |
|---|---|
| `AG_MEDIA_TEMPORAL=features` | Recompute changed tiles in the first 12 operations of the qualified graph. |
| `AG_MEDIA_TEMPORAL=windows` | Also reuse unchanged margins via one aligned crop after an exact geometry check. |
| `AG_MEDIA_TEMPORAL=shadow` | Audit optical flow and early exits while reporting the usual detections. |
| `AG_MEDIA_TEMPORAL_ONNX` | Absolute trusted Python package directory containing `onnx/__init__.py`. Only the scene worker uses it. |
| `AG_WHISPER_KNOWN=1` | Try the local CPU sampler for Base word timestamps on explicit hi or ru requests with four threads. |

The scene path needs compatible NumPy, OpenCV, ONNX and ONNX Runtime packages
in the worker environment. Without the required model or packages it falls back
to ordinary detection. Protected observations and OCR retain their original
sampling. Tests on two videos found matching evidence but longer processing
times with the experimental modes. Keep them disabled unless measuring a workload.

A local macOS build with `AG_MEDIA_WHISPER_SOURCE` pointing to the pinned
whisper.cpp 1.8.3 source builds both CPU helpers. To build just the known-language
helper for a checkout, run `python3 scripts/build_whisper_reuse.py SOURCE --known`.
A user-selected Whisper CLI takes precedence. The separate command
`python3 scripts/known_words.py INPUT.wav ru --available 4` uses the standard
CLI within an explicit CPU allowance. It does not increase the concurrent Studio budget.

## Runtime v9

On a Mac with the developer tools, build the optional NanoDet provider from the
checkout with `make -C voice_studio/vision/metal_nano`. The library stays in the
ignored build directory. Use the v8 ONNX environment, keep device selection on
`auto` and set `AG_MEDIA_TEMPORAL=metal` for the Studio process. Unset the variable
to restore normal detection.

The Metal prefix keeps feature maps across frames within one ordered stream.
It batches changed tiles, measures partial and full passes and can overlap the
next prefix with the CPU tail. Protected frames and replacement detectors retain
their normal paths. Unsupported configurations fall back to the usual detector.
The measured benefit varied by recording, so the experimental mode remains opt-in.

## Runtime v10

The optional NanoDet service retains weights across uploads on a local POSIX host.
Use the v9 setup, install PyTorch and point `AG_CONTAINER_SDK` to the absolute
directory containing the Python package from ag-container SDK 0.2.0a2.
Select `AG_MEDIA_TEMPORAL=resident-gpu` for the full graph, `resident-hybrid` for
the v9 Metal prefix with the batched MPS suffix, or `resident-auto` to measure
the full graph against the CPU. Optional `AG_MEDIA_GPU_PRELOAD=1` overlaps startup
with scene preparation. Unset these variables to return to the normal detector.
Use `AG_CONTAINER_ADAPTIVE=auto` separately to measure exact tensor reuse.

The resident modes are experimental. On two recordings the warm detector improved,
but the whole analysis did not consistently finish sooner. See the
[replay instructions and measurements](../experiments/adaptive/README.md).

### Optional shared inference services

Use the bundled SDK or set `AG_CONTAINER_SDK` to the absolute
`sdk/python` directory of ag-container SDK 0.2.0a6. The Studio pilot supports separate opt-ins for
`AG_MEDIA_GPU_BATCH`, `AG_MEDIA_GPU_BRIDGE` and `AG_MEDIA_GPU_NMS` on
compatible NanoDet paths. Set `AG_MEDIA_ASD_BATCH=1` to group compatible
Light-ASD tracks or `AG_MEDIA_OCR_BATCH=1` to pool macOS Vision helpers.

For the optional Whisper Base service on macOS build the adapter with
`python3 scripts/build_whisper_batch.py SOURCE STATIC_BUILD` using
whisper.cpp 1.8.3 and a static Metal build. Set `AG_MEDIA_WHISPER_BATCH=1`
and `AG_MEDIA_WHISPER_DEVICE=cpu`. Each clip has its own decoder state.
Metal only runs as a comparison and keeps the stock transcript. Full
two-video processing regressed in the pilot, so these flags default to off.

## Machine-local calibration

The optional macOS pilot qualifies the bundled Apple Vision helper, the
offline Hindi Whisper Base CPU word pass and OmniVoice. It requires the
same local SDK and model assets as [the observed services trial](../experiments/adaptive/OBSERVED.md).
Run the three modes on the **same** prepared Studio tree, with the same
video and authorized reference, an empty private output directory, and
the isolated environment described there. Keep the default three uploads
per mode. The speech-only option refers to the resident service and still
runs the entire analysis.

```sh
umask 077
lab=experiments/adaptive
AG_MEDIA_PILOT_EVENTS="$OUT/control.events" "$PYTHON" -B "$lab/bench_observed.py" "$PILOT" "$VIDEO" "$REF" "$OUT/control.json"
AG_MEDIA_PILOT_EVENTS="$OUT/resident.events" "$PYTHON" -B "$lab/bench_observed.py" "$PILOT" "$VIDEO" "$REF" "$OUT/resident.json" --resident
AG_MEDIA_PILOT_EVENTS="$OUT/tts.events" "$PYTHON" -B "$lab/bench_observed.py" "$PILOT" "$VIDEO" "$REF" "$OUT/tts.json" --tts-only
"$PYTHON" -B "$lab/calibrate_hardware.py" "$PILOT" "$OUT/control.json" "$OUT/resident.json" "$OUT/tts.json" "$OUT/hardware-v1.json"
AG_MEDIA_PILOT_EVENTS="$OUT/auto.events" "$PYTHON" -B "$lab/bench_observed.py" "$PILOT" "$VIDEO" "$REF" "$OUT/auto.json" --hardware "$OUT/hardware-v1.json"
"$PYTHON" -B "$lab/check_hardware.py" "$OUT/control.json" "$OUT/auto.json"
```

The calibrator compares fresh events and reports (under 24 hours old),
normalized evidence, speech timing and PCM. It excludes the first upload
from speed comparisons. A measured route must improve the median paired
ratio by at least 5% and win a majority of warm trials. The two analysis
queues were measured together, so they qualify together only if both stages
and full latency improve over TTS alone. The optional `--legacy-host-only`
import accepts older trial files carrying only the local host prefix.
Those files cannot attest to the runtime version used for the original run.

To enable a verified profile, set `AG_MEDIA_PILOT_HOME` to the private
directory containing `hardware-v1.json` before starting Studio. Keep the lane
flags and `AG_MEDIA_OBSERVED_QUEUE` unset. Explicit lane flags take priority.
Set `AG_MEDIA_HARDWARE=off` to disable profile use. Missing, malformed,
expired (30 days), replaced-binary and other-machine profiles leave the
ordinary pipeline in place. Profiles contain numerical limits, booleans, a
timestamp and a runtime digest. Benchmark files stay private.

Studio samples headroom and load at each stage. Pressure reduces OCR chunks,
workers and exact-crop cache capacity. Sustained CPU saturation also reduces
Whisper threads. The manager reserves a measured whole-tree envelope for
eligible detached queues and accounts for automatic TTS through its idle
lifetime. Idle synthesis can be released early. In-flight takes keep their
original deadline and memory safeguards. Admission estimates do not enforce
an operating-system RSS limit.

## Observed resident services

With the bundled workers on POSIX, set `AG_MEDIA_OBSERVED_QUEUE=1`
before starting Studio. This enables the eligible Whisper Base, OCR and
synthesis workers. An explicit zero for `AG_MEDIA_WHISPER_BATCH`,
`AG_MEDIA_OCR_BATCH` or `AG_MEDIA_RESIDENT_TTS` still disables that lane.
Unset the master switch to keep the existing independent controls.
A standalone installation or an older SDK keeps the previous defaults.
For macOS packaging supply `AG_MEDIA_WHISPER_SOURCE` and
`AG_MEDIA_WHISPER_STATIC` for the optional v1.8.3 resident adapter.
Without it the ordinary speech route remains available.

The local Studio route `GET /api/inference-queue` returns `enabled` and
a `lanes` object with `whisper`, `ocr` and `tts`. Each lane exposes
active request numbers scoped to a worker epoch, queued/running counts,
completion and error totals, and cumulative queue and compute milliseconds.
A configured lane can be idle or unsupported for a particular job. Check
actual completions and fallback events before drawing performance conclusions.
Polling reads private snapshots and does not start a model or reset its idle timer.

Each Whisper and OCR profile retains the AGC1 limit of four clients. A
Whisper group runs serially with individual decoder state. OCR keeps
ordered crop batches. TTS uses one FIFO queue per host, with up to eight
outstanding requests including the active take. The TTS epoch describes
the admission queue. Model reloads inside it are logged separately.
A successful handler reply does not certify that every crop was legible,
that a client received the result or that downstream validation succeeded.
The counters contain no audio, text, filenames or model results.

See [the local benchmark](../experiments/adaptive/OBSERVED.md) for the
comparison protocol, measured results and limits.

## Calibrating speech synthesis on low-memory machines

Studio reads the local safetensors header before synthesis. The catalog shows
the working weight budget, minimum and number of layers that can stay in
memory. The catalog input simulates a budget for model selection only.
For an actual run, Studio samples available memory again in the worker.
The default allowance is the smaller of half of physical RAM and available
memory minus 1024 MiB, bounded below by zero. Linux cgroup limits apply.
Positive integer values of `VOICE_MEMORY_MIB` and `AG_MEDIA_WEIGHT_MIB` can
lower this allowance. Set the latter in the environment of the Studio process
to exercise a tighter weight budget. It does not require pilot logging.

One Studio process shares the weight allowance across its concurrent CPU F5
and OmniVoice launches. Each worker reserves up to its full weights plus
1024 MiB for runtime and activations. Increase the latter with
`AG_MEDIA_RUNTIME_RESERVE_MIB` for larger working buffers. The scheduler
checks both the space available at the first launch and the current OS
sample. It allows a smaller staged plan when possible. If the remaining
space is insufficient, a worker waits within the original synthesis timeout
and checks again on release. Separate Studio processes and direct worker
invocations rely on the OS sample and have no shared reservation ledger.

* **Full** keeps every layer. On supported CPU F5 checkpoints, the loader
  maps all EMA weights directly, avoiding a second copy during initialization.
* **Staged** keeps fixed tensors, a prefix and room for any remaining block.
  Every pass still runs every layer, in order. Slower storage can increase
  latency because cold weights are read again. No model files are rewritten.
* **Blocked** reports the minimum if a mandatory phase cannot fit. The worker
  never retries the same request by loading the entire model.

The CPU adapter covers local F5TTS_Base and F5TTS_v1_Base FP32 EMA checkpoints
with Vocos. It uses PyTorch functional calls, Accelerate and safetensors from
the F5 environment. It serializes concurrent sampling on the same backbone.
The local reference pass uses the configured transcript. The existing research
engine switch and checkpoint licensing still apply.

The Apple Silicon adapter covers the pinned OmniVoice BF16 model with MLX.
The codec encodes the reference once. Only its decode path is needed from
then on. MLX evaluates cold transformer layers and waveform upsampling stages
separately so intermediate buffers can be released across a long take.
Other engines retain their existing memory and device policies.

These are weight estimates. They include a 64 MiB Vocos reserve for F5 and
a 96 MiB retained codec reserve for OmniVoice. Runtime libraries, activations,
audio length, allocator caches and other processes affect actual memory use.
The policy does not enforce a process RSS or GPU limit. Do not add MLX peak
allocation to RSS on a unified-memory device.

For verification, set `AG_MEDIA_PILOT=1` and point `AG_MEDIA_PILOT_EVENTS`
at a writable local log. Inspect the `weight_plan` event before comparing WAV
files using the same reference, text, quality, seed and model version.
Run `python3 -m unittest discover -s tests -p test_weight_plan.py` to check
budget boundaries and dispatch without downloading a model.

## Building Studio with AG Container 0.3.1

The native builders package [the Studio subset](../workers/ag_container/)
from this repository. Each module is checked against
[the pinned hashes](../packaging/container-runtime.json). The shared memory
admission code already lives in [Studio](../voice_studio/core/memory_budget.py).
POSIX builds also include the resident server, batching and queue metrics.
Windows uses the pipe planner and the same memory-aware launch policy.

A clean build needs no SDK wheel, engine archive, token or standalone app.
Set `AG_MEDIA_PUBLIC_BUILD=1` to ignore local development wheels explicitly.
Packaging runs [an isolated probe](../packaging/check_container_runtime.py)
that starts Studio with fresh preferences, checks model selection under a
memory limit, schedules a graph and tests the saved opt-out. No weights or
user media are involved.
