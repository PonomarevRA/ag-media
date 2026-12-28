"""Shared selectors for face measurements and their independently optional polygons."""

from typing import Literal, get_args

Feature = Literal["face", "eyes", "lips", "mouth", "gaze"]
FEATURES = get_args(Feature)
_MASK_FEATURE = {"face": "face", "lips": "lips", "mouth": "mouth",
                 "leftEye": "eyes", "rightEye": "eyes", "leftIris": "eyes", "rightIris": "eyes"}


def mask_parts(features=None, parts=None):
    """Keep requested masks in order, omitting any disabled features. Gaze has no polygon."""
    enabled = FEATURES if features is None else features
    requested = _MASK_FEATURE if parts is None else parts
    return [part for part in requested if _MASK_FEATURE[part] in enabled]
