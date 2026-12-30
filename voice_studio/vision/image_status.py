"""Reduce screenshot OCR coverage without hiding failed crops behind successful control-label reads."""


REPAIR_KEYS = ("pp-ocrv5", "tesseract", "ocr-fallback")


def ocr_status(statuses, prefix="", default="ok"):
    """Report a failed repair even if a different repair in the same group succeeded."""
    repairs = [statuses[prefix + key] for key in REPAIR_KEYS if prefix + key in statuses]
    if not repairs:
        return statuses.get(prefix + "apple-vision", default)
    return repairs[0] if len(set(repairs)) == 1 else "partial"


def ocr_coverage(statuses, *, has_lines=False):
    """Prefer each group's final fallback, then preserve incomplete but useful observations as partial."""
    groups = []
    for prefix in ("", "controls-", "tiles-"):
        apple = statuses.get(prefix + "apple-vision")
        final = ocr_status(statuses, prefix, default=None)
        if prefix and final is None:
            continue  # This optional group did not submit any OCR crops.
        if final == "ok":
            groups.append("ok")
        elif final == "partial" or apple == "partial":
            groups.append("partial")
        else:
            groups.append("unavailable")
    if groups and all(value == "ok" for value in groups):
        return "ok"
    if has_lines or any(value in {"ok", "partial"} for value in groups):
        return "partial"
    return "unavailable"
