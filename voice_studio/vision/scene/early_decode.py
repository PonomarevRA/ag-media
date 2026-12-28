"""Stage only mask-independent scene pixels until the final windows are available."""

from copy import deepcopy
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
from time import perf_counter

from voice_paths import temporary_directory
from voice_studio import runtime_policy
from voice_studio.core.analysis_cancel import check_cancelled
from voice_studio.inference_pilot import event
from voice_studio.vision.geometry_reuse import identity
from voice_studio.vision.scene.selection import scene_source_inputs


def window_shots(window, start, end, offset):
    """
    Yield source-clock shot starts from window's core [start, end) in milliseconds.

    An overlapping scan starts at offset. Its synthetic first cut isn't a real edit.
    """
    for shot in window["editorTimeline"]["shots"]:
        stamp = shot["startMs"] + offset
        if start <= stamp < end and (shot["startMs"] or not offset):
            yield {"startMs": stamp}


@dataclass
class DecodedSamples:
    """One private JPEG batch with the exact pre-mask plan used to create it."""

    folder: Path
    inputs: list
    source_id: tuple
    starts: list
    plan: list

    def matches(self, source, inputs, starts, plan):
        """
        Verify source identity, decoder inputs, shot starts and every ordered plan row.

        Face boxes enter only after this check. No inferred metadata is ever reused.
        """
        return (self.source_id == identity(source) and self.inputs == inputs
                and self.starts == starts and self.plan == plan)

    def resolve(self, source, inputs, starts, plan, scratch):
        """
        Return the JPEG directory and reuse count for the final plan, or (None, 0).

        Only pixels cross the boundary. Preserve starts and all routing in the caller's
        canonical plan. Build changed selections in private scratch to keep fallback clean.
        """
        if self.matches(source, inputs, starts, plan):
            return self.folder, len(plan)
        if os.getenv("AG_DAG_DELTA") != "1" or self.inputs != inputs or identity(source) != self.source_id:
            return None, 0
        prior = native_keys(self.plan)
        final = native_keys(plan)
        if not prior or not final:
            return None, 0
        missing = [plan[index] for key, index in final.items() if key not in prior]
        reused = len(plan) - len(missing)
        # With little overlap the second seek and file staging compete with a full pass.
        if reused * 2 < len(plan):
            return None, 0
        try:
            resolved = self.assemble(inputs, prior, final, missing, scratch)
        except (BrokenPipeError, ConnectionResetError):
            raise
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            event("scene_early_delta_skip", reason=type(exc).__name__)
            return None, 0
        check_cancelled()
        if identity(source) != self.source_id:
            return None, 0
        return resolved, reused

    def assemble(self, inputs, prior, final, missing, scratch):
        """
        Decode missing rows with the same inputs, then link prior and new JPEGs in final order.

        The two key maps hold native ordinal/time pairs and file indices. Both staging
        directories belong to scratch. A failed link leaves the ordinary output path unused.
        """
        from voice_studio.vision.video_scene import decode_samples

        check_cancelled()
        delta = scratch / "delta"
        if missing:
            delta.mkdir()
            decode_samples(inputs, delta, missing)
        resolved = scratch / "resolved"
        resolved.mkdir()
        new_index = 0
        for key, index in final.items():
            check_cancelled()
            if key in prior:
                path = self.folder / f"{prior[key]:04}.jpg"
            else:
                path = delta / f"{new_index:04}.jpg"
                new_index += 1
            if not path.stat().st_size:
                raise ValueError("Empty scene sample")
            os.link(path, resolved / f"{index:04}.jpg")
        from voice_studio.vision.scene.frame_pages import inherit_pages
        inherit_pages(self.folder, resolved)
        return resolved


def native_keys(plan):
    """
    Map each native (sourceFrame, timeMs) in plan to its JPEG index in decode order.

    FFmpeg selects ordinals in strictly increasing order. Reject duplicate or reordered
    inputs, which could otherwise associate pixels with the wrong timestamp.
    """
    keys = {}
    last = -1
    for index, row in enumerate(plan):
        frame = row["sourceFrame"]
        if frame <= last:
            return None
        keys[frame, row["timeMs"]] = index
        last = frame
    return keys


def prepare_samples(stack, state, video, formats, sampling, scan):
    """
    Decode a tentative batch into stack-owned scratch while state still lacks windows.

    Use video and formats with the ordinary sampling policy on a private copy of scan.
    A failed or incomplete decode leaves the normal path available. Propagate cancellation.
    """
    from voice_studio.vision.video_scene import decode_samples, scene_plan

    total = len(state["plan"])
    ready = 0
    shots = []
    workers = state["workers"]
    for index, (start, end, offset, _) in enumerate(state["plan"]):
        worker = workers[index % len(workers)]
        window = worker.scene_masks.get(offset)
        if window:
            ready += 1
            shots.extend(window_shots(window, start, end, offset))
    if ready == total or state["cancel"].is_set():
        return None
    check_cancelled()
    source_id = identity(video)
    if source_id is None:
        return None
    inputs = scene_source_inputs(Path(video).resolve(), formats)
    # augment_samples mutates change evidence. The final pass owns the original.
    _, starts, plan = scene_plan(deepcopy(scan), shots, sampling)
    if not plan:
        return None
    try:
        root = Path(stack.enter_context(temporary_directory()))
        event("scene_early_decode_started", ready_windows=ready, windows=total, samples=len(plan))
        begin = perf_counter()
        decode_samples(inputs, root, plan)
        end = perf_counter()
        runtime_policy.span("early_decode", begin, end)
        check_cancelled()
        complete = all((root / f"{i:04}.jpg").stat().st_size for i in range(len(plan)))
        event("scene_early_decode", ready_windows=ready, windows=total, samples=len(plan),
              elapsed_ms=round((end - begin) * 1000), complete=complete)
        if complete:
            return DecodedSamples(root, inputs, source_id, starts, plan)
    except (BrokenPipeError, ConnectionResetError):
        raise
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        event("scene_early_decode_skip", reason=type(exc).__name__)
    return None
