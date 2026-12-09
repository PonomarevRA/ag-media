"""Expose local face comparison as evidence for transcript and tracking review."""

from typing import Annotated

from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from voice_studio.mcp.character_tracking_mcp import Box, Timestamp
from voice_studio.vision.face_track_comparison import MAX_VIEWS, compare_face_tracks


class FaceView(BaseModel):
    """One marked face on the oriented source frame."""

    time_ms: Timestamp
    box: Box


def register_face_comparison(mcp, lane):
    """Share the bounded character lane with other local vision requests."""
    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
    async def media_compare_face_tracks(
        file_path: str,
        left_views: Annotated[list[FaceView], Field(min_length=1, max_length=MAX_VIEWS)],
        right_views: Annotated[list[FaceView], Field(min_length=1, max_length=MAX_VIEWS)],
        expected_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")] | None = None,
    ) -> dict:
        """Compare marked face views from one local source video with the installed face models.

        Use an absolute source path and marks with time_ms and normalized full-frame box.
        Mark one face per view. Each side can carry up to four views. Supply the expected
        source SHA-256 when reusing recorded evidence. The result includes native presented
        times, a cross-frame pair matrix, threshold counts and same-frame box relations.
        Unqualified views are reported explicitly. Scores are supporting measurements, not
        identity probabilities. The tool returns no embeddings and applies no profile edits.
        """
        return await lane.run(compare_face_tracks, file_path, [view.model_dump() for view in left_views],
                              [view.model_dump() for view in right_views], expected_sha256)
