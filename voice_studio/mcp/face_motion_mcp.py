"""Bounded, read-only source-video queries independent of full speech/scene analysis."""

from typing import Annotated

from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

from voice_studio.mcp.face_motion_pages import read_pages
from voice_studio.vision.face_motion import MAX_FACES, MAX_FRAMES, Detail, Part, measure_video
from voice_studio.vision.face_motion_features import Feature

Coordinate = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
Region = Annotated[list[Coordinate], Field(min_length=4, max_length=4)]
Start = Annotated[int, Field(strict=True, ge=0, le=7_200_000)]
Duration = Annotated[int, Field(strict=True, ge=1, le=7_200_000)]
Frames = Annotated[int, Field(strict=True, ge=1, le=MAX_FRAMES)]
Faces = Annotated[int, Field(strict=True, ge=1, le=MAX_FACES)]
Parts = Annotated[list[Part], Field(min_length=1, max_length=7)]
Features = Annotated[list[Feature], Field(min_length=1, max_length=5)]


class Interval(BaseModel):
    """Override the shared options for one source interval in milliseconds."""

    model_config = ConfigDict(extra="forbid")
    start_ms: Start
    duration_ms: Duration | None = None
    max_frames: Frames | None = None
    max_faces: Faces | None = None
    features: Features | None = None
    parts: Parts | None = None
    detail: Detail | None = None
    region: Region | None = None

    def options(self, defaults):
        """Map explicit settings into the same allowlisted options as a single request."""
        keys = {"start_ms": "startMs", "duration_ms": "durationMs",
                "max_frames": "maxFrames", "max_faces": "maxFaces"}
        spec = defaults.copy()
        for key, value in self.model_dump(exclude_none=True).items():
            spec[keys.get(key, key)] = value
        return spec


def register_face_motion(mcp, lane):
    """Share existing mask admission and shutdown with the Studio connection."""

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
    async def media_face_motion(
        file_path: str,
        start_ms: Start | None = None,
        duration_ms: Duration = 1000,
        max_frames: Frames = 8,
        max_faces: Faces = 2,
        parts: Parts | None = None,
        detail: Detail = "polygons",
        region: Region | None = None,
        features: Features | None = None,
        intervals: Annotated[list[Interval], Field(min_length=1, max_length=8)] | None = None,
    ) -> dict:
        """Read measured face, lip, mouth, eye and iris contours from a local video.

        Give an absolute path and either start_ms or up to eight intervals.
        Each interval overrides the shared options, e.g. [{"start_ms":2000,
        "duration_ms":6000,"features":["gaze"]},{"start_ms":42000,
        "features":["lips","mouth"]}]. Measurements use source milliseconds.
        Set features to any subset of face, eyes (including irises), lips,
        mouth, gaze. Omission enables all. Gaze alone emits no masks.
        Return one page per interval, in request order. The default is eight
        frames each, limited to 90 divided by the number of intervals and
        3 MiB per reply. Set max_frames=1 for a single observation.
        Use detail=metrics for a compact trajectory, polygons for normalized
        outer rings and holes, png for binary crops, motion_png for screen-space
        XOR changes including head motion. PNG pixelBox is [x,y,width,height].
        Optional region uses the same box order in normalized display coordinates.
        Parts filter masks only. Left/right refer to the screen. A missing part
        or null gaze means unavailable, never infer fixation, identity or words.
        The gaze vector is approximate (+x right, +y down). Track IDs are local
        to each page. When nextStartMs is set, use it as start_ms and set
        duration_ms to requestedEndMs minus nextStartMs with the same options.
        """
        if (start_ms is None) == (intervals is None):
            raise ValueError("Передайте либо start_ms, либо intervals.")
        options = dict(durationMs=duration_ms, maxFrames=max_frames, maxFaces=max_faces,
                       detail=detail, region=region)
        if parts is not None:
            options["parts"] = parts
        if features is not None:
            options["features"] = features
        if intervals is None:
            requests = [dict(options, startMs=start_ms)]
        else:
            requests = [interval.options(options) for interval in intervals]
        return await lane.run(read_pages, measure_video, file_path, requests, batch=intervals is not None)
