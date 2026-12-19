"""Download and verification of the MediaPipe hand model.

The model is fetched to a temporary `.part` file, checked (a `.task` file is a
zip archive) and only then moved into place, so an interrupted download can
never leave a corrupt model that breaks every later start.
"""
from __future__ import annotations

import os
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")


class ModelError(Exception):
    """The model could not be downloaded or is not usable."""


def is_valid_model(path: Path) -> bool:
    return path.is_file() and zipfile.is_zipfile(path)


def download(url: str, dest: Path, timeout: float = 30.0) -> None:
    """Download `url` to `dest` atomically. Raises ModelError on any failure."""
    tmp = dest.with_name(dest.name + ".part")
    show_progress = sys.stdout.isatty()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp, open(tmp, "wb") as f:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while chunk := resp.read(64 * 1024):
                f.write(chunk)
                done += len(chunk)
                if show_progress and total:
                    print(f"\r  {done / 1e6:4.1f} / {total / 1e6:.1f} MB", end="", flush=True)
        if show_progress and total:
            print()
        if not zipfile.is_zipfile(tmp):
            raise ModelError("the downloaded file is not a valid model")
        os.replace(tmp, dest)
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        raise ModelError(f"download failed: {getattr(e, 'reason', e)}") from e
    finally:
        tmp.unlink(missing_ok=True)


def ensure_model(path: Path, url: str = MODEL_URL) -> Path:
    """Return `path`, downloading (or re-downloading a corrupt file) if needed."""
    if is_valid_model(path):
        return path
    if path.exists():
        print("The hand model file is corrupt, downloading it again...")
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading hand model (~8 MB)...")
    download(url, path)
    return path
