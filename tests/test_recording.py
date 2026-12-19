"""Tests for recording/replay: file round trip and replaying through the pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_gestures import make_hand  # noqa: E402

from main import App, process_hands  # noqa: E402
from recording import DetectedHand, Recorder, load_recording  # noqa: E402

CFG = {
    "hold_seconds": 0.6,
    "cooldown_seconds": 0.8,
    "debounce_seconds": 0.08,
    "lost_hand_grace_seconds": 0.3,
    "arm_toggle": {"gesture": "rock", "hand": "any", "hold_seconds": 1.2},
    "bindings": [{"gesture": "victory", "hand": "Right", "label": "Next tab",
                  "action": {"type": "hotkey", "keys": ["ctrl", "tab"]}}],
}


def _hand(states: str, side: str = "Right") -> DetectedHand:
    world, image = make_hand(states)
    return DetectedHand(side, 0.95, image, world)


def _write_session(path: Path) -> None:
    """2 s of 'rock' (arms), a short gap, then 1 s of 'victory' (fires), at 30 fps."""
    rec = Recorder(path, (640, 480))
    t = 0.0
    for states, seconds in (("01001", 1.5), (None, 0.2), ("01100", 1.0)):
        for _ in range(int(seconds * 30)):
            rec.write([] if states is None else [_hand(states)], 1000.0 + t)
            t += 1 / 30
    rec.close()


def test_round_trip(tmp_path):
    path = tmp_path / "session.jsonl"
    _write_session(path)
    header, frames = load_recording(path)
    assert header["size"] == [640, 480]
    assert len(frames) == 81
    assert frames[0].t == 0.0 and frames[-1].t == pytest.approx(80 / 30, abs=1e-3)
    first = frames[0].hands[0]
    original = _hand("01001")
    assert first.hand == "Right" and len(first.lm_world) == 21
    assert first.lm_world[8].x == pytest.approx(original.lm_world[8].x, abs=1e-5)
    assert frames[46].hands == []  # the gap


def test_replay_arms_and_fires_in_dry_run(tmp_path):
    path = tmp_path / "session.jsonl"
    _write_session(path)
    _, frames = load_recording(path)
    app = App(cfg=CFG, armed=False, dry_run=True)  # dry run: no real key presses
    for fr in frames:
        process_hands(app, fr.hands, 1000.0 + fr.t)
    kinds = [(kind, msg) for _, msg, kind in app.events]
    assert ("arm", "ARMED") in kinds
    actions = [msg for kind, msg in kinds if kind == "action"]
    assert actions == ["victory (R) -> Next tab [dry run]"]


def test_rejects_other_files(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"hello": 1}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_recording(bad)
