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
