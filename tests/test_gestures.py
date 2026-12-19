"""Tests de classify() con poses de mano sintéticas.

Se construye una mano esquemática en 3D (metros, como los world landmarks de
MediaPipe) con cada dedo extendido o doblado. Los landmarks de imagen se
derivan proyectando x/y (y crece hacia abajo, igual que en la imagen).
"""
from __future__ import annotations

import math
import sys
from collections import namedtuple
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gestures import classify, finger_states  # noqa: E402

P = namedtuple("P", "x y z")

# Base de cada dedo (MCP); los dedos apuntan hacia -y (arriba en la imagen).
_MCP_X = {"index": 0.03, "middle": 0.01, "ring": -0.01, "pinky": -0.03}
_MCP_Y = -0.09


def _finger(x: float, extended: bool) -> list[P]:
    mcp = P(x, _MCP_Y, 0.0)
    if extended:
        pip = P(x, mcp.y - 0.040, 0.0)
        dip = P(x, pip.y - 0.025, 0.0)
        tip = P(x, dip.y - 0.022, 0.0)
    else:  # doblado hacia la palma
        pip = P(x, mcp.y - 0.035, -0.005)
        dip = P(x, pip.y + 0.005, -0.025)
        tip = P(x, pip.y + 0.020, -0.020)
    return [mcp, pip, dip, tip]


def _thumb(extended: bool) -> list[P]:
    cmc = P(0.025, -0.020, 0.0)
    mcp = P(0.045, -0.045, 0.0)
    if extended:
        ip = P(0.065, -0.070, 0.0)
        tip = P(0.080, -0.090, 0.0)
    else:  # cruzado sobre la palma
        ip = P(0.030, -0.070, -0.015)
        tip = P(0.010, -0.075, -0.025)
    return [cmc, mcp, ip, tip]


def make_hand(states: str, *, rotate_deg: float = 0.0, pinch: bool = False):
    """states: '01100' -> [pulgar, índice, corazón, anular, meñique].

    pinch=True dobla el índice y pone la punta del pulgar sobre su punta.
    Devuelve (world_landmarks, image_landmarks).
    """
    t, i, m, r, p = (c == "1" for c in states)
    pts = [P(0.0, 0.0, 0.0)] + _thumb(t)
    pts += _finger(_MCP_X["index"], i and not pinch)
    pts += _finger(_MCP_X["middle"], m)
    pts += _finger(_MCP_X["ring"], r)
    pts += _finger(_MCP_X["pinky"], p)
    if pinch:
        itip = pts[8]
        pts[3] = P(0.050, -0.075, -0.010)
        pts[4] = P(itip.x + 0.004, itip.y + 0.004, itip.z + 0.004)

    a = math.radians(rotate_deg)
    ca, sa = math.cos(a), math.sin(a)
    world = [P(q.x * ca - q.y * sa, q.x * sa + q.y * ca, q.z) for q in pts]
    image = [P(0.5 + 2.5 * q.x, 0.5 + 2.5 * q.y, q.z) for q in world]
    return world, image


def _thumb_up_angle() -> float:
    """Rotación que deja el pulgar extendido apuntando hacia arriba (-y)."""
    w, _ = make_hand("10000")
    dx, dy = w[4].x - w[2].x, w[4].y - w[2].y
    return math.degrees(math.atan2(-1, 0) - math.atan2(dy, dx))


@pytest.mark.parametrize("states,expected", [
    ("00000", "fist"),
    ("11111", "open_palm"),
    ("01111", "four"),
    ("01000", "point"),
    ("01100", "victory"),
    ("01110", "three"),
    ("01001", "rock"),
    ("11001", "spiderman"),
    ("10001", "call"),
    ("11000", "L"),
])
def test_static_gestures(states, expected):
    world, image = make_hand(states)
    gesture, s = classify(world, image)
    assert "".join("1" if x else "0" for x in s) == states
    assert gesture == expected


@pytest.mark.parametrize("rotate_deg", [-60, -25, 0, 30, 75, 180])
def test_finger_states_rotation_invariant(rotate_deg):
    for states in ("00000", "11111", "01100", "10001", "01001"):
        world, _ = make_hand(states, rotate_deg=rotate_deg)
        assert "".join("1" if x else "0" for x in finger_states(world)) == states


def test_thumbs_up_and_down():
    up = _thumb_up_angle()
    assert classify(*make_hand("10000", rotate_deg=up))[0] == "thumbs_up"
    assert classify(*make_hand("10000", rotate_deg=up + 180))[0] == "thumbs_down"


def test_thumb_sideways_is_not_a_gesture():
    up = _thumb_up_angle()
    assert classify(*make_hand("10000", rotate_deg=up + 90))[0] is None


def test_ok_and_pinch():
    assert classify(*make_hand("00111", pinch=True))[0] == "ok"
    assert classify(*make_hand("00000", pinch=True))[0] == "pinch"


def test_unknown_combination_returns_none():
    # anular solo: no está en la tabla
    assert classify(*make_hand("00010"))[0] is None
