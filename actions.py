"""Ejecución de acciones definidas en config.json."""
from __future__ import annotations

import os
import subprocess
import webbrowser

from pynput.keyboard import Controller, Key, KeyCode

_kb = Controller()


def _parse_key(name: str):
    name = name.strip().lower()
    aliases = {"win": "cmd", "windows": "cmd", "control": "ctrl", "escape": "esc",
               "return": "enter", "del": "delete"}
    name = aliases.get(name, name)
    if hasattr(Key, name):
        return getattr(Key, name)
    if len(name) == 1:
        return KeyCode.from_char(name)
    raise ValueError(f"Tecla desconocida: {name!r}")


def _press_combo(keys: list[str]) -> None:
    parsed = [_parse_key(k) for k in keys]
    for k in parsed:
        _kb.press(k)
    for k in reversed(parsed):
        _kb.release(k)


def describe_action(action: dict) -> str:
    """Descripción corta de una acción, sin ejecutarla (para el HUD)."""
    kind = action.get("type")
    if kind in ("hotkey", "key"):
        return "+".join(action.get("keys") or [action.get("key", "?")])
    if kind == "type":
        return f'escribir "{action.get("text", "")[:20]}"'
    if kind == "command":
        return f"cmd: {action.get('cmd', '')[:30]}"
    if kind == "open":
        return f"abrir: {action.get('target', '')[:30]}"
    if kind == "print":
        return action.get("text", "")
    return f"? {kind}"


def run_action(action: dict) -> str:
    """Ejecuta una acción y devuelve una descripción corta para mostrar en pantalla."""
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
            os.startfile(target)  # type: ignore[attr-defined]  (solo Windows)
    elif kind == "print":
        print(action.get("text", ""))
    else:
        raise ValueError(f"Tipo de acción desconocido: {kind!r}")
    return describe_action(action)
