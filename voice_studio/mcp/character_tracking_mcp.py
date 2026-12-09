"""Expose seeded character tracking through the local Studio MCP server."""

from typing import Annotated, Literal

from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from voice_studio.core.mcp_lanes import AsyncWorkLane
from voice_studio.vision.character_track_comparison import MAX_COMPARE_PAGE, compare_character_tracks
from voice_studio.vision.character_track_service import (
    MAX_DURATION_MS, MAX_PROFILE_VIEWS, MIN_DURATION_MS, ProfileRegion, track_source_character,
)

Coordinate = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
Box = Annotated[list[Coordinate], Field(min_length=4, max_length=4)]
Timestamp = Annotated[int, Field(strict=True, ge=0, le=7_200_000)]


class CharacterView(BaseModel):
    """One manually verified view of the target or a similar character."""

    time_ms: Timestamp
    box: Box
    feature_boxes: dict[ProfileRegion, Box] | None = None


def register_character_tracking(mcp):
    """Give bounded video tracking a dedicated worker lane."""
    lane = AsyncWorkLane("character-tracking")

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
    async def media_track_character(
        file_path: str,
        anchor_ms: Annotated[int, Field(strict=True, ge=0)],
        box: Box,
        duration_ms: Annotated[int, Field(strict=True, ge=MIN_DURATION_MS, le=MAX_DURATION_MS)] = 3000,
        feature_boxes: dict[ProfileRegion, Box] | None = None,
        speech_intervals_ms: Annotated[list[tuple[Timestamp, Timestamp]], Field(max_length=32)] | None = None,
        head_box: Box | None = None,
        search_scope: Literal["window", "source"] = "window",
        reference_views: Annotated[list[CharacterView], Field(max_length=MAX_PROFILE_VIEWS)] | None = None,
        distractor_views: Annotated[list[CharacterView], Field(max_length=MAX_PROFILE_VIEWS)] | None = None,
        profile_kind: Literal["appearance", "face"] = "appearance",
    ) -> dict:
        """Track a selected character or arbitrary drawn subject in a local video.

        Use an absolute file path. Select a source time in milliseconds and a box
        [x, y, width, height] normalized to the oriented frame. The result lists
        the original frame times and supported boxes until a cut or loss of evidence.
        Run separately for each character. Optional feature_boxes use full-frame normalized boxes
        inside the reference box. In window mode they measure eye and mouth motion without a face
        detector. Use head_box for unconfirmed proposals on a front-facing head.
        Pass speech_intervals_ms
        from the transcript/audio for overlap with mouth activity. Events are candidates for review.
        Set search_scope=source to search before and after the anchor across the source.
        Give reference_views for other verified poses and distractor_views for similar identities
        using {time_ms, box, feature_boxes?}. Source mode returns a profile and verified sampled
        appearances. In appearance mode, feature_boxes add visible contour and color evidence
        from labeled regions such as eyes, skin, beard, mouth, ears or outline. Mark only
        visible features on each reference and use screen sides for left_eye and right_eye.
        For human faces use profile_kind=face and give an anchor box around one clearly visible face.
        """
        return await lane.run(track_source_character, file_path, anchor_ms, box, duration_ms,
                              feature_boxes=feature_boxes, speech_intervals_ms=speech_intervals_ms, head_box=head_box,
                              search_scope=search_scope, profile_kind=profile_kind,
                              reference_views=[view.model_dump() for view in reference_views or ()],
                              distractor_views=[view.model_dump() for view in distractor_views or ()])

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
    def media_compare_character_tracks(
        left: dict,
        right: dict,
        mode: Literal["ab", "co-visibility"] = "ab",
        start_ms: Annotated[int, Field(strict=True, ge=0)] | None = None,
        end_ms: Annotated[int, Field(strict=True, ge=0)] | None = None,
        limit: Annotated[int, Field(strict=True, ge=1, le=MAX_COMPARE_PAGE)] = 50,
        offset: Annotated[int, Field(strict=True, ge=0)] = 0,
    ) -> dict:
        """Compare two media_track_character source-mode results for the same source SHA-256.

        A/B needs the same profile. Co-visibility needs different profile IDs and lists only exact shared
        measured frame timestamps, with high-IoU boxes flagged for review. The optional half-open source
        interval must be inside both scan ranges. Manual anchors are excluded in both modes. A measurement
        returned by just one report does not prove absence at that time. No inference or interpolation.
        """
        return compare_character_tracks(left, right, mode=mode, start_ms=start_ms, end_ms=end_ms,
                                        limit=limit, offset=offset)

    return lane
