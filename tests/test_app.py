"""Tests for the App.update state machine (arming, holding, cooldown, repeat, debounce)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main import App  # noqa: E402

CFG = {
    "hold_seconds": 0.6,
    "cooldown_seconds": 0.8,
    "debounce_seconds": 0.0,   # timing tests run without debouncing
    "lost_hand_grace_seconds": 0.3,
    "arm_toggle": {"gesture": "rock", "hand": "any", "hold_seconds": 1.2},
    "bindings": [
        {"gesture": "point", "hand": "Right", "label": "Vol +",
         "action": {"type": "print", "text": "vol+"}, "repeat_seconds": 0.2},
        {"gesture": "victory", "hand": "any", "action": {"type": "print", "text": "tab"}},
    ],
}


T = 1000.0  # time base (real time.monotonic() never starts at 0)


def fired(app: App) -> list[str]:
    return [msg for _, msg, kind in app.events if kind == "action"]


def test_disarmed_never_fires():
    app = App(cfg=CFG, armed=False)
    app.update("Right", "victory", T)
    info = app.update("Right", "victory", T + 5)
    assert info.status == "disarmed" and info.action == "tab"
    assert fired(app) == []


def test_hold_then_fire_once():
    app = App(cfg=CFG, armed=True)
    assert app.update("Left", "victory", T).status == "holding"
    info = app.update("Left", "victory", T + 0.3)
    assert info.status == "holding" and abs(info.progress - 0.5) < 1e-6
    assert app.update("Left", "victory", T + 0.65).status == "fired"
    app.update("Left", "victory", T + 3)
    assert len(fired(app)) == 1  # no repeat_seconds: fires only once


def test_repeat_while_held():
    app = App(cfg=CFG, armed=True)
    for dt in (0.0, 0.65, 0.75, 0.9, 1.15, 1.25):  # repeat every 0.2 s
        info = app.update("Right", "point", T + dt)
    assert info.status == "repeating" and info.action == "Vol +"
    assert len(fired(app)) == 3  # 0.65, 0.9, 1.15


def test_binding_respects_hand():
    app = App(cfg=CFG, armed=True)
    assert app.update("Left", "point", T).status == "unbound"


def test_global_cooldown_between_gestures():
    app = App(cfg=CFG, armed=True)
    app.update("Left", "victory", T)
    app.update("Left", "victory", T + 0.65)       # fires
    app.update("Left", None, T + 0.7)
    app.update("Left", "victory", T + 0.75)
    assert app.update("Left", "victory", T + 1.4).status == "cooldown"  # 0.75 s < 0.8
    assert app.update("Left", "victory", T + 1.5).status == "fired"
    assert len(fired(app)) == 2


def test_toggle_arms_and_disarms():
    app = App(cfg=CFG, armed=False)
    assert app.update("Left", "rock", T).status == "toggle"
    info = app.update("Left", "rock", T + 1.25)
    assert app.armed and info.status == "fired"
    app.update("Left", "rock", T + 3)              # holding longer does not toggle again
    assert app.armed
    app.update("Left", None, T + 3.1)
    app.update("Left", "rock", T + 3.2)
    app.update("Left", "rock", T + 4.5)
    assert not app.armed


def test_debounce_ignores_single_frame_flicker():
    app = App(cfg={**CFG, "debounce_seconds": 0.1}, armed=True)
    app.update("Left", "victory", T)
    info = app.update("Left", "victory", T + 0.1)          # becomes stable
    assert info.gesture == "victory"
    info = app.update("Left", "three", T + 0.4)            # one-frame flicker
    assert info.gesture == "victory" and info.raw == "three"
    info = app.update("Left", "victory", T + 0.43)
    assert app.update("Left", "victory", T + 0.75).status == "fired"  # hold was not reset
    assert len(fired(app)) == 1


def test_debounce_accepts_persistent_change():
    app = App(cfg={**CFG, "debounce_seconds": 0.1}, armed=True)
    app.update("Left", "victory", T)
    app.update("Left", "victory", T + 0.1)
    app.update("Left", "fist", T + 0.2)
    assert app.update("Left", "fist", T + 0.31).gesture == "fist"


def test_short_hand_loss_keeps_hold():
    app = App(cfg=CFG, armed=True)
    app.update("Left", "victory", T)
    app.forget_missing(set(), T + 0.4)                     # unseen for 0.4 s > grace
    assert "Left" not in app.holds
    app.update("Left", "victory", T + 1.0)
    app.update("Left", "victory", T + 1.3)
    app.forget_missing(set(), T + 1.45)                    # lost for 0.15 s < 0.3 s grace
    assert "Left" in app.holds
    assert app.update("Left", "victory", T + 1.65).status == "fired"


def test_auto_disarm_after_idle():
    app = App(cfg={**CFG, "auto_disarm_seconds": 60}, armed=True)
    app.check_idle(T, hand_present=False)          # starts the idle timer
    app.check_idle(T + 30, hand_present=True)      # a hand resets it to T+30
    app.check_idle(T + 80, hand_present=False)
    assert app.armed and abs(app.idle_for - 50) < 1e-6
    app.check_idle(T + 89, hand_present=False)     # 59 s idle: still armed
    assert app.armed
    app.check_idle(T + 91, hand_present=False)     # 61 s idle: disarmed
    assert not app.armed
    assert any("auto-disarmed" in m for _, m, _k in app.events)


def test_auto_disarm_disabled_by_default():
    app = App(cfg=CFG, armed=True)
    app.check_idle(T, hand_present=False)
    app.check_idle(T + 10_000, hand_present=False)
    assert app.armed
