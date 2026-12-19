"""Tests for the active zone: hands low in the frame or too small are ignored."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_gestures import make_hand  # noqa: E402

from main import App, process_hands  # noqa: E402
from recording import DetectedHand, Landmark  # noqa: E402

CFG = {
    "hold_seconds": 0.6, "cooldown_seconds": 0.8, "debounce_seconds": 0.0,
    "active_zone": {"max_y": 0.8, "min_hand_size": 0.07},
    "bindings": [{"gesture": "victory", "action": {"type": "print", "text": "tab"}}],
}
T = 1000.0


def _hand(dy: float = 0.0, scale: float = 1.0, side: str = "Right") -> DetectedHand:
    """'victory' hand; image landmarks shifted down by dy and scaled about the wrist."""
    world, image = make_hand("01100")
    w = image[0]
    moved = [Landmark(w.x + (p.x - w.x) * scale, w.y + (p.y - w.y) * scale + dy, p.z) for p in image]
    return DetectedHand(side, 0.9, moved, world)


def _run(hand: DetectedHand) -> tuple[App, list]:
    app = App(cfg=CFG, armed=True, dry_run=True)
    views = []
    for dt in (0.0, 0.3, 0.7):
        views = process_hands(app, [hand], T + dt)
    return app, views


def test_hand_in_zone_fires():
    app, views = _run(_hand())
    assert views[0].info.status == "fired"
    assert views[0].size > 0.07


def test_hand_low_in_frame_is_ignored():
    app, views = _run(_hand(dy=0.55))  # palm centre ends up near the bottom
    assert views[0].info.status == "ignored"
    assert "active zone" in views[0].info.action
    assert views[0].info.gesture == "victory"  # still analysed and shown
    assert not [m for _, m, k in app.events if k == "action"]
    assert app.holds == {}


def test_small_far_hand_is_ignored():
    _app, views = _run(_hand(scale=0.25))
    assert views[0].info.status == "ignored" and "small" in views[0].info.action


def test_ignored_hand_does_not_block_active_one_with_same_label():
    app = App(cfg=CFG, armed=True, dry_run=True)
    for dt in (0.0, 0.3, 0.7):
        views = process_hands(app, [_hand(dy=0.55), _hand()], T + dt)
    assert [v.info.status for v in views] == ["ignored", "fired"]


def test_no_zone_configured_means_everything_is_active():
    app = App(cfg={k: v for k, v in CFG.items() if k != "active_zone"}, armed=True, dry_run=True)
    for dt in (0.0, 0.3, 0.7):
        views = process_hands(app, [_hand(dy=0.55)], T + dt)
    assert views[0].info.status == "fired"
