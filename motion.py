"""Motion gestures: swipes made by moving the hand, instead of holding a pose.

Each hand gets a `MotionTracker` fed with the palm centre every frame. A swipe is a
fast, mostly straight movement of at least `min_travel` hand sizes within
`max_seconds`, made with the hand in `pose` (an open palm by default, so reaching
for the mouse does not count). Measuring in hand sizes makes it independent of how
far you sit from the camera. After a swipe the tracker ignores motion for
`refractory_seconds`, so bringing the hand back does not fire the opposite swipe.

Directions are as the user sees them: the frame is mirrored to a selfie view before
detection, so moving the hand to your right is `swipe_right`.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

MOTION_GESTURES = frozenset({"swipe_left", "swipe_right", "swipe_up", "swipe_down"})

DEFAULTS = {
    "enabled": True,
    "pose": "open_palm",        # static gesture required while swiping (null = any)
    "min_travel": 1.6,          # hand sizes
    "max_seconds": 0.45,        # the movement must happen within this window
    "straightness": 1.8,        # main axis at least this many times the other one
    "refractory_seconds": 0.6,  # ignore motion after a swipe (the return stroke)
    "still_speed": 3.0,         # hand sizes/s: faster than this = moving, no pose holds
}


def settings(cfg: dict) -> dict:
    return {**DEFAULTS, **(cfg.get("motion") or {})}


@dataclass
class Sample:
    t: float
    x: float          # palm centre, in frame heights (x scaled by the aspect ratio)
    y: float
    size: float       # hand size, in frame heights
    pose: str | None
    px: float = 0.0   # palm centre in normalised image coordinates (for drawing)
    py: float = 0.0


class MotionTracker:
    """Detects swipes for one hand."""

    TRAIL_SECONDS = 0.6

    def __init__(self):
        self.samples: deque[Sample] = deque()
        self.blocked_until = 0.0
        self.last_swipe: str | None = None
        self.last_swipe_t = -1e9

    def update(self, now: float, x: float, y: float, size: float, pose: str | None,
               cfg: dict, px: float = 0.0, py: float = 0.0) -> str | None:
        """Add a sample; return a swipe name if one was just completed."""
        self.samples.append(Sample(now, x, y, size, pose, px, py))
        keep = max(cfg["max_seconds"], self.TRAIL_SECONDS)
        while self.samples and now - self.samples[0].t > keep:
            self.samples.popleft()
        if not cfg["enabled"] or now < self.blocked_until:
            return None

        window = [s for s in self.samples if now - s.t <= cfg["max_seconds"]]
        if len(window) < 3:
            return None
        if cfg["pose"]:
            # Fast hands blur and get misclassified: most of the stroke must be in pose.
            in_pose = sum(1 for s in window if s.pose == cfg["pose"])
            if in_pose * 2 < len(window):
                return None
        ref = sorted(s.size for s in window)[len(window) // 2]
        if ref <= 0:
            return None
        end = window[-1]
        for start in window[:-2]:
            dx, dy = end.x - start.x, end.y - start.y
            if math.hypot(dx, dy) < cfg["min_travel"] * ref:
                continue
            if abs(dx) >= cfg["straightness"] * abs(dy):
                name = "swipe_right" if dx > 0 else "swipe_left"
            elif abs(dy) >= cfg["straightness"] * abs(dx):
                name = "swipe_down" if dy > 0 else "swipe_up"
            else:
                continue
            self.blocked_until = now + cfg["refractory_seconds"]
            self.last_swipe, self.last_swipe_t = name, now
            return name
        return None

    def speed(self, now: float, span: float = 0.15) -> float:
        """Recent palm speed, in hand sizes per second."""
        recent = [s for s in self.samples if now - s.t <= span]
        if len(recent) < 2 or recent[-1].t <= recent[0].t:
            return 0.0
        a, b = recent[0], recent[-1]
        ref = max(b.size, 1e-6)
        return math.hypot(b.x - a.x, b.y - a.y) / ref / (b.t - a.t)

    def trail(self) -> list[tuple[float, float]]:
        """Recent palm positions in normalised image coordinates, oldest first."""
        return [(s.px, s.py) for s in self.samples]

    def recent_swipe(self, now: float, within: float = 0.7) -> str | None:
        return self.last_swipe if now - self.last_swipe_t <= within else None
