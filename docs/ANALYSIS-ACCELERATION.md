# Studio analysis acceleration

The native desktop service and the loopback server initialize the same policy
in `voice_studio/inference_pilot.py` before starting workers. MCP connects to
that service. Importing the package alone leaves the caller's environment alone.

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

The task planner runs locally by default. The optional ag-container service
receives only numeric task graphs. Model execution stays on the host.
From the repository root, with the local `ag-container-lab:local` image
and Docker available, run the following commands.

```sh
docker build --network=none --pull=false -f runtime/Dockerfile -t ag-media-graph:pilot .
sh runtime/check.sh
```

Expect `[30,0,40]` and `[0]`. Set `AG_MEDIA_GRAPH_BACKEND=docker` before
starting Studio. If needed set `AG_MEDIA_DOCKER_SOCKET` to the absolute
path of the local socket. Missing resources or a failed plan fall back
to the in-process scheduler. Rebuild the image when task_graph.py changes.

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

Use ag-container SDK 0.2.0a4 with `AG_CONTAINER_SDK` pointing to its
`sdk/python` directory. The Studio pilot supports separate opt-ins for
`AG_MEDIA_GPU_BATCH`, `AG_MEDIA_GPU_BRIDGE` and `AG_MEDIA_GPU_NMS` on
compatible NanoDet paths. Set `AG_MEDIA_ASD_BATCH=1` to group compatible
Light-ASD tracks or `AG_MEDIA_OCR_BATCH=1` to pool macOS Vision helpers.

For the optional Whisper Base service on macOS build the adapter with
`python3 scripts/build_whisper_batch.py SOURCE STATIC_BUILD` using
whisper.cpp 1.8.3 and a static Metal build. Set `AG_MEDIA_WHISPER_BATCH=1`
and `AG_MEDIA_WHISPER_DEVICE=cpu`. Each clip has its own decoder state.
Metal only runs as a comparison and keeps the stock transcript. Full
two-video processing regressed in the pilot, so these flags default to off.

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

* **Full** keeps every layer. On CPU, when F5 initialization would require
  space for a second copy, the loader maps the EMA weights directly.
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
