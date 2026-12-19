"""Tests for the model download: atomic writes, corrupt files and failures."""
from __future__ import annotations

import io
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import model  # noqa: E402


def _zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("hand_landmarker.tflite", b"\x00" * 1000)
    return buf.getvalue()


GOOD = _zip_bytes()
ROUTES = {"/good.task": (200, GOOD), "/truncated.task": (200, GOOD[: len(GOOD) // 2])}


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        code, body = ROUTES.get(self.path, (404, b"not found"))
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_downloads_when_missing(server, tmp_path):
    dest = tmp_path / "models" / "hand.task"
    model.ensure_model(dest, server + "/good.task")
    assert dest.read_bytes() == GOOD
    assert not (dest.parent / "hand.task.part").exists()


def test_valid_model_is_not_downloaded_again(server, tmp_path):
    dest = tmp_path / "hand.task"
    dest.write_bytes(GOOD)
    model.ensure_model(dest, server + "/missing.task")  # would fail if it tried
    assert dest.read_bytes() == GOOD


def test_corrupt_model_is_replaced(server, tmp_path):
    dest = tmp_path / "hand.task"
    dest.write_bytes(b"half a download")
    model.ensure_model(dest, server + "/good.task")
    assert dest.read_bytes() == GOOD


def test_truncated_download_leaves_nothing_behind(server, tmp_path):
    dest = tmp_path / "hand.task"
    with pytest.raises(model.ModelError, match="not a valid model"):
        model.ensure_model(dest, server + "/truncated.task")
    assert list(tmp_path.iterdir()) == []


def test_http_error_raises_model_error(server, tmp_path):
    with pytest.raises(model.ModelError, match="download failed"):
        model.ensure_model(tmp_path / "hand.task", server + "/missing.task")
    assert list(tmp_path.iterdir()) == []
