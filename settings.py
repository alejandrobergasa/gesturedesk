"""Loading and validation of config.json.

Every problem is collected and reported at once with its location (e.g.
`bindings[3].action.keys[1]`), so a typo is caught at startup or on reload
instead of crashing the app the first time a gesture fires.
"""
from __future__ import annotations

import json
from pathlib import Path

from actions import ACTION_TYPES, parse_key
from gestures import GESTURES
from motion import DEFAULTS as MOTION_DEFAULTS
from motion import MOTION_GESTURES

HANDS = ("any", "Left", "Right")


class ConfigError(Exception):
    """config.json is unreadable or invalid. `problems` lists every issue."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("\n".join(problems))


def _positive(cfg: dict, key: str, where: str, problems: list[str], *, allow_zero=False) -> None:
    if key not in cfg:
        return
    v = cfg[key]
    ok = isinstance(v, (int, float)) and not isinstance(v, bool) and (v > 0 or (allow_zero and v == 0))
    if not ok:
        need = "a number >= 0" if allow_zero else "a positive number"
        problems.append(f"{where}{key}: must be {need}, got {v!r}")


def _gesture_and_hand(d: dict, where: str, problems: list[str], motion: bool = True) -> None:
    g = d.get("gesture")
    valid = GESTURES | MOTION_GESTURES if motion else GESTURES
    if g is None:
        problems.append(f"{where}.gesture: missing")
    elif g not in valid:
        extra = " (swipes cannot arm/disarm)" if g in MOTION_GESTURES else ""
        problems.append(f"{where}.gesture: unknown gesture {g!r}{extra} "
                        f"(valid: {', '.join(sorted(valid))})")
    if d.get("hand", "any") not in HANDS:
        problems.append(f"{where}.hand: must be one of {HANDS}, got {d.get('hand')!r}")


def _action(a, where: str, problems: list[str]) -> None:
    if not isinstance(a, dict):
        problems.append(f"{where}: must be an object")
        return
    kind = a.get("type")
    if kind not in ACTION_TYPES:
        problems.append(f"{where}.type: unknown action type {kind!r} "
                        f"(valid: {', '.join(ACTION_TYPES)})")
        return
    if kind in ("key", "hotkey"):
        keys = a.get("keys") if "keys" in a else [a.get("key")]
        field = "keys" if "keys" in a else "key"
        if not isinstance(keys, list) or not keys:
            problems.append(f"{where}.{field}: must be a non-empty list of key names")
            return
        for i, k in enumerate(keys):
            try:
                parse_key(k if isinstance(k, str) else "")
            except ValueError:
                loc = f"{where}.keys[{i}]" if field == "keys" else f"{where}.key"
                problems.append(f"{loc}: unknown key {k!r}")
    else:
        required = {"type": "text", "command": "cmd", "open": "target"}.get(kind)
        if required and not (isinstance(a.get(required), str) and a[required]):
            problems.append(f"{where}.{required}: required for '{kind}' actions")


def validate(cfg) -> list[str]:
    """Return a list of human-readable problems (empty if the config is valid)."""
    if not isinstance(cfg, dict):
        return ["the top level must be a JSON object"]
    problems: list[str] = []
    for key in ("hold_seconds", "cooldown_seconds", "width", "height", "max_hands"):
        _positive(cfg, key, "", problems)
    for key in ("tray", "start_armed", "always_on_top", "mirror"):
        if key in cfg and not isinstance(cfg[key], bool):
            problems.append(f"{key}: must be true or false, got {cfg[key]!r}")
    for key in ("debounce_seconds", "lost_hand_grace_seconds", "auto_disarm_seconds"):
        _positive(cfg, key, "", problems, allow_zero=True)

    zone = cfg.get("active_zone")
    if zone is not None:
        if not isinstance(zone, dict):
            problems.append("active_zone: must be an object")
        else:
            y = zone.get("max_y", 1.0)
            if not (isinstance(y, (int, float)) and 0 < y <= 1):
                problems.append(f"active_zone.max_y: must be between 0 and 1, got {y!r}")
            _positive(zone, "min_hand_size", "active_zone.", problems, allow_zero=True)

    mcfg = cfg.get("motion")
    if mcfg is not None:
        if not isinstance(mcfg, dict):
            problems.append("motion: must be an object")
        else:
            for key in mcfg:
                if key not in MOTION_DEFAULTS:
                    problems.append(f"motion.{key}: unknown setting "
                                    f"(valid: {', '.join(MOTION_DEFAULTS)})")
            if "enabled" in mcfg and not isinstance(mcfg["enabled"], bool):
                problems.append(f"motion.enabled: must be true or false, got {mcfg['enabled']!r}")
            pose = mcfg.get("pose")
            if pose is not None and pose not in GESTURES:
                problems.append(f"motion.pose: unknown gesture {pose!r} (or null for any)")
            for key in ("min_travel", "max_seconds", "straightness", "still_speed"):
                _positive(mcfg, key, "motion.", problems)
            _positive(mcfg, "refractory_seconds", "motion.", problems, allow_zero=True)

    toggle = cfg.get("arm_toggle")
    if toggle is not None:
        if not isinstance(toggle, dict):
            problems.append("arm_toggle: must be an object")
        else:
            _gesture_and_hand(toggle, "arm_toggle", problems, motion=False)
            _positive(toggle, "hold_seconds", "arm_toggle.", problems)

    bindings = cfg.get("bindings", [])
    if not isinstance(bindings, list):
        return problems + ["bindings: must be a list"]
    seen: dict[tuple, int] = {}
    for i, b in enumerate(bindings):
        where = f"bindings[{i}]"
        if not isinstance(b, dict):
            problems.append(f"{where}: must be an object")
            continue
        _gesture_and_hand(b, where, problems)
        if "action" not in b:
            problems.append(f"{where}.action: missing")
        else:
            _action(b["action"], f"{where}.action", problems)
        for key in ("hold_seconds", "repeat_seconds"):
            _positive(b, key, f"{where}.", problems)
            if key in b and b.get("gesture") in MOTION_GESTURES:
                problems.append(f"{where}.{key}: swipes fire once when made, they have no {key}")
        if "label" in b and not isinstance(b["label"], str):
            problems.append(f"{where}.label: must be a string")
        sig = (b.get("gesture"), b.get("hand", "any"))
        if sig in seen:
            problems.append(f"{where}: duplicates bindings[{seen[sig]}] "
                            f"({sig[0]}, hand {sig[1]}); only the first one would ever fire")
        seen.setdefault(sig, i)
        if isinstance(toggle, dict) and b.get("gesture") == toggle.get("gesture"):
            problems.append(f"{where}: gesture {b.get('gesture')!r} is the arm toggle gesture")
    return problems


def load_config(path: str | Path) -> dict:
    """Read and validate config.json. Raises ConfigError listing every problem."""
    try:
        with open(path, encoding="utf-8") as f:
            cfg = json.load(f)
    except OSError as e:
        raise ConfigError([f"cannot read {path}: {e.strerror}"]) from e
    except json.JSONDecodeError as e:
        raise ConfigError([f"{path}: invalid JSON at line {e.lineno}, column {e.colno}: {e.msg}"]) from e
    problems = validate(cfg)
    if problems:
        raise ConfigError(problems)
    return cfg
