"""requirements.txt and pyproject.toml must declare the same dependencies."""
from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _requirements(path: Path) -> set[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {ln.replace(" ", "") for ln in lines if ln.strip() and not ln.startswith("#")}


def test_requirements_match_pyproject():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert _requirements(ROOT / "requirements.txt") == {d.replace(" ", "") for d in project["dependencies"]}
    dev = {d.replace(" ", "") for d in project["optional-dependencies"]["dev"]}
    assert _requirements(ROOT / "requirements-dev.txt") == dev


def test_every_module_is_packaged():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    modules = set(project["tool"]["setuptools"]["py-modules"])
    assert modules == {p.stem for p in ROOT.glob("*.py")}
