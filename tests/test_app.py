"""Tests de la máquina de estados de App.update (armado, sostener, cooldown, repetición)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main import App  # noqa: E402

CFG = {
    "hold_seconds": 0.6,
    "cooldown_seconds": 0.8,
    "arm_toggle": {"gesture": "rock", "hand": "any", "hold_seconds": 1.2},
    "bindings": [
        {"gesture": "point", "hand": "Right", "label": "Vol +",
         "action": {"type": "print", "text": "vol+"}, "repeat_seconds": 0.2},
        {"gesture": "victory", "hand": "any", "action": {"type": "print", "text": "tab"}},
    ],
}


T = 1000.0  # base de tiempo (time.monotonic() real nunca empieza en 0)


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
    assert len(fired(app)) == 1  # sin repeat_seconds: una sola vez


def test_repeat_while_held():
    app = App(cfg=CFG, armed=True)
    for dt in (0.0, 0.65, 0.75, 0.9, 1.15, 1.25):  # repeat cada 0.2 s
        info = app.update("Right", "point", T + dt)
    assert info.status == "repeating" and info.action == "Vol +"
    assert len(fired(app)) == 3  # 0.65, 0.9, 1.15


def test_binding_respects_hand():
    app = App(cfg=CFG, armed=True)
    assert app.update("Left", "point", T).status == "unbound"


def test_global_cooldown_between_gestures():
    app = App(cfg=CFG, armed=True)
    app.update("Left", "victory", T)
    app.update("Left", "victory", T + 0.65)       # dispara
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
    app.update("Left", "rock", T + 3)              # mantener más no vuelve a conmutar
    assert app.armed
    app.update("Left", None, T + 3.1)
    app.update("Left", "rock", T + 3.2)
    app.update("Left", "rock", T + 4.5)
    assert not app.armed
