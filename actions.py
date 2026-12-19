"""Execution of the actions defined in config.json."""
from __future__ import annotations

import os
import subprocess
import webbrowser

from pynput.keyboard import Controller, Key, KeyCode

_kb = Controller()

ACTION_TYPES = ("key", "hotkey", "type", "command", "open", "print")


def parse_key(name: str):
    """pynput key for a name such as "ctrl", "media_next" or "a"; ValueError if unknown."""
    name = name.strip().lower()
    aliases = {"win": "cmd", "windows": "cmd", "control": "ctrl", "escape": "esc",
               "return": "enter", "del": "delete"}
    name = aliases.get(name, name)
    if hasattr(Key, name):
        return getattr(Key, name)
    if len(name) == 1:
        return KeyCode.from_char(name)
    raise ValueError(f"Unknown key: {name!r}")


def _press_combo(keys: list[str]) -> None:
    parsed = [parse_key(k) for k in keys]
    pressed = []
    try:
        for k in parsed:
            _kb.press(k)
            pressed.append(k)
    finally:
        # Always release what was pressed: a stuck Ctrl/Win would hijack the keyboard.
        for k in reversed(pressed):
            _kb.release(k)


def describe_action(action: dict) -> str:
    """Short description of an action without running it (for the HUD)."""
    kind = action.get("type")
    if kind in ("hotkey", "key"):
        return "+".join(action.get("keys") or [action.get("key", "?")])
    if kind == "type":
        return f'type "{action.get("text", "")[:20]}"'
    if kind == "command":
        return f"cmd: {action.get('cmd', '')[:30]}"
    if kind == "open":
        return f"open: {action.get('target', '')[:30]}"
    if kind == "print":
        return action.get("text", "")
    return f"? {kind}"


def run_action(action: dict) -> str:
    """Run an action and return a short description to show on screen."""
    kind = action.get("type")
    if kind in ("hotkey", "key"):
        _press_combo(action.get("keys") or [action["key"]])
    elif kind == "type":
        _kb.type(action["text"])
    elif kind == "command":
        subprocess.Popen(action["cmd"], shell=True)
    elif kind == "open":
        target = action["target"]
        if target.startswith(("http://", "https://")):
            webbrowser.open(target)
        else:
            os.startfile(target)  # type: ignore[attr-defined]  (Windows only)
    elif kind == "print":
        print(action.get("text", ""))
    else:
        raise ValueError(f"Unknown action type: {kind!r}")
    return describe_action(action)
