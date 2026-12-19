"""Tests for config.json validation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from settings import ConfigError, load_config, validate  # noqa: E402

VALID = {
    "hold_seconds": 0.6,
    "arm_toggle": {"gesture": "rock", "hand": "any", "hold_seconds": 1.2},
    "bindings": [
        {"gesture": "point", "hand": "Right", "action": {"type": "key", "key": "media_volume_up"}},
        {"gesture": "victory", "action": {"type": "hotkey", "keys": ["ctrl", "shift", "tab"]}},
        {"gesture": "call", "action": {"type": "open", "target": "https://example.com"}},
    ],
}


def _with_binding(**binding) -> dict:
    return {**VALID, "bindings": [binding]}


def test_shipped_config_is_valid():
    load_config(ROOT / "config.json")


def test_valid_config_has_no_problems():
    assert validate(VALID) == []


@pytest.mark.parametrize("cfg,expected", [
    (_with_binding(gestur="victory", action={"type": "key", "key": "a"}), "bindings[0].gesture"),
    (_with_binding(gesture="victoria", action={"type": "key", "key": "a"}), "unknown gesture 'victoria'"),
    (_with_binding(gesture="fist", hand="right", action={"type": "key", "key": "a"}), "bindings[0].hand"),
    (_with_binding(gesture="fist"), "bindings[0].action: missing"),
    (_with_binding(gesture="fist", action={"type": "keypress"}), "unknown action type 'keypress'"),
    (_with_binding(gesture="fist", action={"type": "key", "key": "volumen_up"}), "unknown key 'volumen_up'"),
    (_with_binding(gesture="fist", action={"type": "hotkey", "keys": ["ctrl", "tabb"]}),
     "bindings[0].action.keys[1]: unknown key 'tabb'"),
    (_with_binding(gesture="fist", action={"type": "command"}), "action.cmd: required"),
    (_with_binding(gesture="fist", action={"type": "key", "key": "a"}, repeat_seconds=0),
     "repeat_seconds: must be a positive number"),
    (_with_binding(gesture="rock", action={"type": "key", "key": "a"}), "is the arm toggle gesture"),
    ({**VALID, "hold_seconds": "0.6"}, "hold_seconds: must be a positive number"),
    ({**VALID, "bindings": {}}, "bindings: must be a list"),
])
def test_problems_are_reported_with_location(cfg, expected):
    problems = validate(cfg)
    assert any(expected in p for p in problems), problems


def test_duplicate_binding_is_reported():
    b = {"gesture": "fist", "action": {"type": "key", "key": "a"}}
    problems = validate({**VALID, "bindings": [b, dict(b)]})
    assert any("duplicates bindings[0]" in p for p in problems)


def test_all_problems_reported_at_once():
    cfg = {**VALID, "hold_seconds": -1,
           "bindings": [{"gesture": "nope", "action": {"type": "key", "key": "zzz"}}]}
    assert len(validate(cfg)) == 3


def test_invalid_json_reports_line(tmp_path):
    p = tmp_path / "config.json"
    p.write_text('{\n  "hold_seconds": 0.6,\n  "bindings": [,]\n}\n', encoding="utf-8")
    with pytest.raises(ConfigError) as e:
        load_config(p)
    assert "line 3" in str(e.value)


def test_load_returns_config(tmp_path):
    p = tmp_path / "config.json"
    p.write_text(json.dumps(VALID), encoding="utf-8")
    assert load_config(p)["hold_seconds"] == 0.6
