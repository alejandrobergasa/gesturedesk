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


def run_action(action: dict) -> str:
    """Ejecuta una acción y devuelve una descripción corta para mostrar en pantalla."""
    kind = action.get("type")
    if kind in ("hotkey", "key"):
        keys = action.get("keys") or [action["key"]]
        _press_combo(keys)
        return "+".join(keys)
    if kind == "type":
        _kb.type(action["text"])
        return f'escribir "{action["text"][:20]}"'
    if kind == "command":
        subprocess.Popen(action["cmd"], shell=True)
        return f"cmd: {action['cmd'][:30]}"
    if kind == "open":
        target = action["target"]
        if target.startswith(("http://", "https://")):
            webbrowser.open(target)
        else:
            os.startfile(target)  # type: ignore[attr-defined]  (solo Windows)
        return f"abrir: {target[:30]}"
    if kind == "print":
        print(action.get("text", ""))
        return action.get("text", "")
    raise ValueError(f"Tipo de acción desconocido: {kind!r}")
