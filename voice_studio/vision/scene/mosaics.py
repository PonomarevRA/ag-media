"""Convert worker-only scroll mosaic references into optional preview links."""

import re


def mosaic_markdown(page):
    """Format a screenshot page from saved OCR without running its vision models again."""
    from voice_studio.vision.screen_markdown import scroll_markdown

    return scroll_markdown([page]) if "mosaicText" in page else None


def publish_mosaics(result, root, publish_mosaic, markdown):
    """
    Remove private filenames from result, even without a publish_mosaic callback.

    Only offer numbered scroll PNGs within root, paired with the text from markdown.
    Keep the original order and add a preview URL only when the callback provides one.
    """
    for index, page in enumerate(result.get("interfaceScrolls", [])):
        filename = page.pop("_mosaicFile", None)
        if publish_mosaic and isinstance(filename, str) and re.fullmatch(r"screen-scroll-[0-9]+\.png", filename):
            url = publish_mosaic(index, root / filename, markdown(page))
            if url:
                page["previewUrl"] = url
