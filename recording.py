"""Record and replay hand-tracking sessions (landmarks only, no video).

A recording is a JSON Lines file: a header line followed by one line per frame:

    {"gesturedesk_recording": 1, "created": "...", "size": [640, 480]}
    {"t": 0.033, "hands": [{"hand": "Right", "score": 0.97,
                            "img": [[x, y, z], ...21], "world": [[x, y, z], ...21]}]}

Replaying a session runs the exact same gesture pipeline and HUD without a
camera, which makes it possible to tune thresholds and write regression tests
from real data.
"""
from __future__ import annotations

import json
import time
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path

FORMAT_VERSION = 1

Landmark = namedtuple("Landmark", "x y z")


@dataclass
class DetectedHand:
    """One hand as returned by the detector (or loaded from a recording)."""
    hand: str          # "Left" / "Right"
    score: float       # handedness confidence
    lm_img: list       # 21 normalised image landmarks (.x .y .z)
    lm_world: list     # 21 world landmarks in metres (.x .y .z)


@dataclass
class Frame:
    t: float                   # seconds since the start of the recording
    hands: list[DetectedHand]


def _pack(landmarks) -> list[list[float]]:
    return [[round(p.x, 5), round(p.y, 5), round(p.z, 5)] for p in landmarks]


def _unpack(rows) -> list[Landmark]:
    return [Landmark(*row) for row in rows]


class Recorder:
    """Appends frames to a recording file."""

    def __init__(self, path: str | Path, size: tuple[int, int]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Line-buffered: every frame reaches the disk even if the app is killed.
        self._f = open(self.path, "w", encoding="utf-8", buffering=1)  # noqa: SIM115 (closed in close())
        self._t0: float | None = None
        self.frames = 0
        header = {"gesturedesk_recording": FORMAT_VERSION,
                  "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "size": list(size)}
        self._f.write(json.dumps(header) + "\n")

    def write(self, hands: list[DetectedHand], now: float) -> None:
        if self._t0 is None:
            self._t0 = now
        line = {"t": round(now - self._t0, 4),
                "hands": [{"hand": h.hand, "score": round(h.score, 3),
                           "img": _pack(h.lm_img), "world": _pack(h.lm_world)}
                          for h in hands]}
        self._f.write(json.dumps(line, separators=(",", ":")) + "\n")
        self.frames += 1

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()


def load_recording(path: str | Path) -> tuple[dict, list[Frame]]:
    """Return (header, frames). Raises ValueError if the file is not a recording."""
    with open(path, encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip()]
    if not lines:
        raise ValueError(f"{path}: empty file")
    header = json.loads(lines[0])
    if header.get("gesturedesk_recording") != FORMAT_VERSION:
        raise ValueError(f"{path}: not a gesturedesk recording (v{FORMAT_VERSION})")
    frames = []
    for ln in lines[1:]:
        d = json.loads(ln)
        frames.append(Frame(d["t"], [DetectedHand(h["hand"], h["score"],
                                                  _unpack(h["img"]), _unpack(h["world"]))
                                     for h in d["hands"]]))
    return header, frames
