"""Expose bounded second-pass evidence on the graph render lane."""

from base64 import b64encode
from typing import Literal

from mcp.types import AudioContent, ImageContent, TextContent
from pydantic import StrictBool, StrictFloat, StrictInt

from voice_studio.graph.media_graph_store import encode


def register_recheck_tools(mcp, store, render_lane):
    """Attach the read-only region and audio tools to the same snapshot store."""

    @mcp.tool(structured_output=False)
    @render_lane.offload
    def media_region_recheck(
        snapshot_id: str, at_ms: StrictInt | None = None,
        region: list[StrictFloat | StrictInt] | None = None, node_id: str | None = None,
        mode: Literal["ocr", "objects", "both"] = "both", step_ms: StrictInt = 80,
        frame_count: StrictInt = 3,
    ) -> list[TextContent | ImageContent]:
        """Re-read one fixed area on 1, 3 or 5 nearby source frames without editing the graph.

        Specify a boxed node_id OR at_ms and normalized region [x,y,width,height].
        Step is 1–400 ms; known shot boundaries limit the window. Returns unique
        timed PNG crops and crop-relative OCR/object observations. Repeated labels
        in the same area are review evidence, not proof of identity.
        """
        from voice_studio.graph.media_recheck import recheck_region

        details, images = recheck_region(store, snapshot_id, at_ms, region, node_id, mode, step_ms, frame_count)
        return [TextContent(type="text", text=encode(details)),
                *[ImageContent(type="image", mimeType="image/png", data=b64encode(png).decode("ascii"))
                  for png in images]]

    @mcp.tool(structured_output=False)
    @render_lane.offload
    def media_audio_compare(
        snapshot_id: str, start_ms: StrictInt, end_ms: StrictInt,
        track_ids: list[str], include_audio: StrictBool = True,
    ) -> list[TextContent | AudioContent]:
        """Compare 2–4 distinct indexed audio_track IDs on one source interval [start_ms,end_ms), ≤10 s.

        Return per-track RMS and peak dBFS, RMS differences from the first track
        and optional time-aligned mono 16 kHz WAVs in requested order.
        """
        from voice_studio.graph.media_recheck_audio import compare_audio

        details, clips = compare_audio(store, snapshot_id, start_ms, end_ms, track_ids, include_audio)
        return [TextContent(type="text", text=encode(details)),
                *[AudioContent(type="audio", mimeType="audio/wav", data=b64encode(wav).decode("ascii"))
                  for wav in clips]]
