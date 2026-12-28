"""Local observation continuity. Tracks do not identify people across requests."""

from voice_studio.vision.track_clarity_plan import overlap


def _match(box, observations):
    """Require a clear overlap margin so crossing faces do not exchange motion."""
    candidates = sorted(((overlap(box, row["box"]), i) for i, row in enumerate(observations)), reverse=True)
    if not candidates or candidates[0][0] < .38:
        return None
    if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < .16:
        return None
    return candidates[0][1]


class Tracks:
    """Link reciprocal, unambiguous neighbors on consecutive source frames."""

    def __init__(self):
        """Start each analysis with an independent track sequence."""
        self.last_ms = None
        self.last_faces = []
        self.serial = 0

    def attach(self, faces, time_ms, *, cut=False):
        """Drop history on cuts, detection gaps and sparse or out-of-order samples."""
        from voice_studio.vision.face_motion_geometry import motion_delta

        previous = self.last_faces
        if cut or self.last_ms is None or not 0 < time_ms - self.last_ms <= 150:
            previous = []
        for index, face in enumerate(faces):
            match = _match(face["box"], previous)
            if match is not None and _match(previous[match]["box"], faces) == index:
                before = previous[match]
                face["trackId"] = before["trackId"]
                face["motion"] = {"dtMs": time_ms - self.last_ms, "delta": motion_delta(before, face)}
            else:
                self.serial += 1
                face.update(trackId=f"f{self.serial}", motion=None)
        self.last_ms = time_ms
        self.last_faces = faces
