---
name: ag-media-track-review
description: Compare AG Media character tracks between runs, check when similar subjects appear together, or review possible duplicate human face IDs.
---

# Compare subject tracks

For a repeat review, use `agent-memory` to look up the original media, run
revisions and checked intervals. Discover the current comparison schemas
with `media_catalog(category="face", include_schema=true)`.

## Character tracks

- Pass two complete `media_track_character` results from `search_scope="source"`
  as `left` and `right` to `media_compare_character_tracks`. Both must come
  from the same source SHA-256. Keep both reports intact.
- Use `mode="ab"` for two runs of the same profile. When rerunning, preserve
  the primary anchor, box and profile kind to retain the same profile ID.
  Compare shared measurements and those exclusive to each run, then review
  changed boxes on the original frame.
- Use `mode="co-visibility"` for different profile IDs. Inspect exact shared
  source timestamps and review boxes flagged at IoU of 0.5 or higher.
  Box overlap is geometric evidence. A measurement on one side can come
  from a frame sampled only by that run. Manual anchors are excluded.
- For a focused review, use source milliseconds within both scan windows.
  Use `nextOffset` to continue reading measurements.

## Possible duplicate human face IDs

- Call `media_compare_face_tracks` with the absolute original `file_path`,
  one to four independent, clearly visible face views per side in
  `left_views` and `right_views`, and the known `expected_sha256` when
  reusing saved evidence. Each view is `{time_ms, box}`. Use
  `[x, y, width, height]` normalized to the full oriented source frame.
- Use the returned presentation times and view statuses. Report the ratio
  of qualified cross-frame pairs above the threshold, the median score, and
  any distinct face boxes seen simultaneously. A score is a similarity
  measurement. Keep uncertain matches open and review the original frames
  before recommending a merge.

Report source timecodes, supporting frames and the limits of the comparison.
These tools read evidence. Profile changes require a separate edit request.
