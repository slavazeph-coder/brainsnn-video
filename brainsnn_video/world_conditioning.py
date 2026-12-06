"""Bounded observed-only spatial memory contract for future renderer adapters."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Anchor:
    entity_id: str
    position_m: tuple[float, float, float]
    confidence: float
    frame: int
    reference_id: str


class WorldMemory:
    """Consumes authorized upstream tracked observations, not raw RGB or oracle labels.

    Missing observations never imply deletion or current visibility. The adapter
    does not discover objects, estimate depth, or render video.
    """
    def __init__(self, scene_id, max_entities=256, confidence_floor=.8):
        if not scene_id or not isinstance(max_entities, int) or max_entities < 1 or not 0 < confidence_floor <= 1:
            raise ValueError("invalid memory configuration")
        self.scene_id = scene_id
        self.max_entities = max_entities
        self.confidence_floor = confidence_floor
        self.last_frame = -1
        self.anchors = {}
        self.visible = set()

    def observe(self, frame, observations):
        if not isinstance(frame, int) or frame <= self.last_frame:
            raise ValueError("frames must increase")
        accepted, visible, seen = dict(self.anchors), set(), set()
        for anchor in observations:
            if not isinstance(anchor, Anchor) or anchor.frame != frame or not anchor.entity_id or not anchor.reference_id:
                raise ValueError("invalid anchor provenance")
            if anchor.entity_id in seen:
                raise ValueError("duplicate entity in frame")
            seen.add(anchor.entity_id)
            if len(anchor.position_m) != 3 or not all(math.isfinite(x) for x in anchor.position_m):
                raise ValueError("position must be finite XYZ in metres")
            if not math.isfinite(anchor.confidence) or not 0 <= anchor.confidence <= 1:
                raise ValueError("invalid confidence")
            if anchor.confidence >= self.confidence_floor:
                accepted[anchor.entity_id] = anchor
                visible.add(anchor.entity_id)
        # Refuse rather than silently evicting persistent evidence.
        if len(accepted) > self.max_entities:
            raise ValueError("world memory capacity exceeded")
        self.anchors, self.visible, self.last_frame = accepted, visible, frame

    def conditioning(self, scene_id, frame):
        if scene_id != self.scene_id or not isinstance(frame, int) or frame < self.last_frame:
            raise ValueError("scene mismatch or noncausal query")
        return {"scene_id": scene_id, "query_frame": frame, "coordinate_units": "metres",
                "anchors": [{"entity_id": a.entity_id, "position_m": list(a.position_m),
                             "confidence": a.confidence, "reference_id": a.reference_id,
                             "observed_at": a.frame, "age_frames": frame - a.frame,
                             "status": "observed" if a.entity_id in self.visible and frame == self.last_frame
                             else "historical_unverified"} for _, a in sorted(self.anchors.items())]}
