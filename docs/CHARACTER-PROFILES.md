# Character appearance profiles

AG Media keeps one stable profile ID for a source video and a selected primary view. Add verified side, rear, close-up or wide views when the visible evidence changes. Keep the same primary view to compare runs. A reference for a similar character can also be marked as a distractor.

| Problem | Algorithm rule | Regression evidence |
| --- | --- | --- |
| A sleeve, face or shadow resembles a resized character crop | Keep the minimum texture and palette checks. Strong scale changes require a higher whole-crop score. A borderline whole-crop match also requires a closer palette. | The S1E14 examples at 05:43.510 and 06:32.860. Tests for large scale changes and borderline palettes. |
| Two locations or characters have nearly the same colors and general appearance | Check the labeled lookalike views. Score visible details only after the whole-crop checks pass. One group of details cannot break a tie. Keep ambiguous results unassigned. | S1E14 joint plan around 07:54.141. Tests for reciprocal lookalikes and for a matching eye and distinct mark. |
| An eye closes, a mouth moves or lighting changes the look of a beard or skin | Keep measurements per verified view. Treat small or missing details as unavailable. Compare the visible local contours and chroma. Different expression or color evidence alone is insufficient to exclude or promote a match. | Tests for an undersized eye and for skin and beard patches from the same group. |
| Single detections on either side of a cut produce a false continuous interval | Start separate evidence intervals at hard cuts. Source-mode sightings require consecutive compatible measurements. | Test for a cut with one measurement on either side. |
| A turn, split screen, overlap or a small distant subject loses most of the expected shape | Use a verified reference with the visible view if available. Leave uncovered frames as gaps. Local detail comparison ranks passing proposals and cannot supply a missing whole-box proposal. | S1E14 examples at 08:44.458, 16:56.984 and 19:24.064. |

## What a profile records

- The whole crop supplies an HSV palette and spatial color layout for matching. The annotated reference reports up to three sampled color swatches and their shares. A crop can still include background.
- A caller can mark an approximate outline, ears, eyes, mouth or a distinguishing mark inside each view. `outline` captures the spatial arrangement of edges from the marked crop. Tight reference boxes make this measurement more useful.
- `skin`, `hair` and `beard` describe manually marked visible regions. Their measured color reflects the frame and its lighting. They form one category of evidence. The reported swatch is a color observation.
- Left and right refer to screen sides. Include only visible features. For a side or rear view, omit the regions that cannot be seen. Region boxes are projected relative to their own reference view.
- A detail bonus requires two different region groups with limited overlap. At least one must represent eyes, a distinguishing mark or general shape. Positive and lookalike references can both carry details. The existing whole-crop lookalike veto still applies.
- Marked visual details are available in the `appearance` mode for manually selected human or animated subjects. The `face` mode uses the existing face model. Short-window `faceSignals` measures changes such as blinking and mouth activity.

The model uses only explicitly supplied views as permanent evidence. Keep sampled sightings separate from editorial speaker assignments, especially when a scene contains overlapping or rapidly changing faces.

## Regression checks

Run the local vision tests in [test_character_tracking.py](../tests/test_character_tracking.py) and the [MCP entry-point tests](../tests/test_character_tracking_mcp.py). For a source comparison, keep the video digest, the source clock and reference boxes identical. Report verified, ambiguous, false and missed observations separately. Joint detections in a single shot establish separation only in that shot.
