"""Motion gestures (swipes): the tracker alone and through process_hands."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_gestures import make_hand  # noqa: E402

import motion  # noqa: E402
import settings  # noqa: E402
from main import App, process_hands  # noqa: E402
from recording import DetectedHand, Landmark  # noqa: E402

MCFG = motion.settings({})
SIZE = 0.15          # hand size in frame heights
T = 1000.0


def run_path(points, pose="open_palm", dt=1 / 30, cfg=MCFG, tracker=None):
    """Feed (x, y) palm positions every dt seconds; return the swipes detected."""
    tr = tracker or motion.MotionTracker()
    out = []
    for i, (x, y) in enumerate(points):
        swipe = tr.update(T + i * dt, x, y, SIZE, pose, cfg)
        if swipe:
            out.append(swipe)
    return out, tr


def line(dx, dy, frames=9, x0=0.6, y0=0.5):
    return [(x0 + dx * i / (frames - 1), y0 + dy * i / (frames - 1)) for i in range(frames)]


def test_swipes_in_each_direction():
    travel = 2.2 * SIZE
    assert run_path(line(travel, 0))[0] == ["swipe_right"]
    assert run_path(line(-travel, 0))[0] == ["swipe_left"]
    assert run_path(line(0, -travel))[0] == ["swipe_up"]
    assert run_path(line(0, travel))[0] == ["swipe_down"]


def test_short_movement_is_not_a_swipe():
    assert run_path(line(1.0 * SIZE, 0))[0] == []


def test_slow_movement_is_not_a_swipe():
    # Same distance, spread over 1.5 s: never within max_seconds (0.45 s).
    assert run_path(line(2.2 * SIZE, 0, frames=45))[0] == []


def test_diagonal_movement_is_not_a_swipe():
    assert run_path(line(2.2 * SIZE, 2.0 * SIZE))[0] == []


def test_wrong_pose_is_not_a_swipe():
    assert run_path(line(2.2 * SIZE, 0), pose="fist")[0] == []
    # ...unless any pose is allowed
    assert run_path(line(2.2 * SIZE, 0), pose="fist", cfg={**MCFG, "pose": None})[0] == [
        "swipe_right"]


def test_a_few_blurred_frames_do_not_break_the_pose():
    tr = motion.MotionTracker()
    pts = line(2.2 * SIZE, 0)
    swipes = [tr.update(T + i / 30, x, y, SIZE, None if i in (3, 4) else "open_palm", MCFG)
              for i, (x, y) in enumerate(pts)]
    assert "swipe_right" in swipes


def test_return_stroke_is_ignored():
    go = line(2.2 * SIZE, 0)
    back = line(-2.2 * SIZE, 0, x0=go[-1][0])
    swipes, _ = run_path(go + back[1:])
    assert swipes == ["swipe_right"]


def test_disabled():
    assert run_path(line(2.2 * SIZE, 0), cfg={**MCFG, "enabled": False})[0] == []


def test_speed_and_trail():
    _, tr = run_path(line(1.0 * SIZE, 0))
    assert tr.speed(T + 8 / 30) > 3.0          # 1 hand size in ~0.27 s
    assert len(tr.trail()) == 9


# ----------------------------------------------------------- through the app

CFG = {
    "hold_seconds": 0.3, "cooldown_seconds": 0.4, "debounce_seconds": 0.0,
    "bindings": [
        {"gesture": "swipe_right", "action": {"type": "print", "text": "next"}, "label": "Next"},
        {"gesture": "open_palm", "action": {"type": "print", "text": "palm"}, "label": "Palm"},
    ],
}


def palm_at(dx: float) -> DetectedHand:
    world, image = make_hand("11111")
    return DetectedHand("Right", 0.9, [Landmark(p.x + dx, p.y, p.z) for p in image], world)


def test_swipe_fires_its_binding_once():
    app = App(cfg=CFG, armed=True, dry_run=True)
    views = []
    for i in range(10):
        views = process_hands(app, [palm_at(0.05 * i)], T + i / 30)
    actions = [m for _, m, k in app.events if k == "action"]
    assert actions == ["swipe_right (R) -> Next [dry run]"]
    assert views[-1].swipe == "swipe_right"


def test_moving_hand_does_not_hold_its_pose():
    app = App(cfg=CFG, armed=True, dry_run=True)
    # Moving steadily (fast) for 0.5 s with an open palm: the "Palm" hold never fires.
    for i in range(15):
        views = process_hands(app, [palm_at(0.02 * i)], T + i / 30)
        if i >= 2:  # speed needs a couple of frames
            assert views[-1].info.status == "moving"
    assert not [m for _, m, k in app.events if "Palm" in m]
    # Once still, the pose fires after its hold time.
    for i in range(15):
        process_hands(app, [palm_at(0.3)], T + 1.0 + i / 30)
    assert [m for _, m, k in app.events if "Palm" in m]


def test_swipe_while_disarmed_is_only_reported():
    app = App(cfg=CFG, armed=False, dry_run=True)
    for i in range(10):
        process_hands(app, [palm_at(0.05 * i)], T + i / 30)
    assert not [m for _, m, k in app.events if k == "action"]
    assert any("(disarmed)" in m for _, m, _k in app.events)


def test_config_validation_for_motion():
    base = {"bindings": [{"gesture": "swipe_up", "action": {"type": "print", "text": "x"}}]}
    assert settings.validate(base) == []
    bad = {
        "motion": {"min_travel": 0, "pose": "nope", "speed": 1},
        "arm_toggle": {"gesture": "swipe_left"},
        "bindings": [{"gesture": "swipe_up", "hold_seconds": 0.3,
                      "action": {"type": "print", "text": "x"}}],
    }
    problems = "\n".join(settings.validate(bad))
    for expected in ("motion.min_travel", "motion.pose", "motion.speed",
                     "swipes cannot arm/disarm", "bindings[0].hold_seconds"):
        assert expected in problems, expected
