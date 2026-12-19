"""Camera discovery, thumbnails and live switching.

- `list_sources()` lists the local cameras by name (DirectShow order on Windows, so the
  position is the index OpenCV opens) plus the phone.
- `LiveCamera` owns the capture in use. `switch()` opens the new source on a background
  thread so the window never freezes, and keeps the old one until the new one works.
- The camera picked in the window or the tray is remembered in `state.json` (git-ignored).
"""
from __future__ import annotations

import contextlib
import json
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent
STATE_PATH = ROOT / "state.json"
PHONE = "phone"


# ------------------------------------------------------------------ sources

def parse_source(value) -> int | str:
    """Camera index (0, "1"), "phone" or stream URL ("http://...", "rtsp://...")."""
    if isinstance(value, int):
        return value
    value = str(value).strip()
    return int(value) if value.isdigit() else value


def open_camera(source: int | str, width: int, height: int,
                phone_cfg: dict | None = None) -> cv2.VideoCapture:
    if source == PHONE:
        from phone import PhoneCamera  # lazy import: only needed in this mode
        opts = phone_cfg or {}
        return PhoneCamera(port=opts.get("port", 8443), host=opts.get("host"),
                           width=width, height=height)
    if isinstance(source, int):
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(source, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    else:
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    # Minimal buffer: we want the newest frame, not a backlog of old ones.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


@dataclass(frozen=True)
class CameraInfo:
    source: int | str
    name: str


def source_label(source: int | str, names: dict[int, str] | None = None) -> str:
    if source == PHONE:
        return "Phone (browser)"
    if isinstance(source, int):
        name = (names or {}).get(source)
        return f"{name} [{source}]" if name else f"Camera {source}"
    return str(source)


def camera_names() -> dict[int, str]:
    """{index: device name}; empty if the names cannot be read."""
    try:
        from cv2_enumerate_cameras import enumerate_cameras
    except ImportError:
        return {}
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    try:
        # Some versions report indices offset by the backend id (700 + i for DSHOW).
        return {c.index - backend if c.index >= backend > 0 else c.index: c.name
                for c in enumerate_cameras(backend)}
    except Exception:  # noqa: BLE001 - names are a nicety, never fatal
        return {}


def list_sources(max_index: int = 8, names: dict[int, str] | None = None,
                 extra: int | str | None = None, probe: bool = True) -> list[CameraInfo]:
    """Local cameras + the phone (+ `extra`, e.g. the stream URL in use).

    Without device names, `probe` opens each index to see which exist (slow);
    with probe=False the first few indices are listed unchecked."""
    names = camera_names() if names is None else names
    if names:
        indices = sorted(names)
    elif not probe:
        indices = list(range(4))
    else:
        silence_opencv()
        indices = []
        for i in range(max_index):
            cap = open_camera(i, 640, 480)
            if cap.isOpened() and cap.read()[0]:
                indices.append(i)
            cap.release()
    sources: list[CameraInfo] = [CameraInfo(i, source_label(i, names)) for i in indices]
    if isinstance(extra, str) and extra != PHONE:
        sources.append(CameraInfo(extra, source_label(extra)))
    sources.append(CameraInfo(PHONE, source_label(PHONE)))
    return sources


def silence_opencv() -> None:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)


def grab_frame(source: int | str, width: int = 640, height: int = 480,
               tries: int = 10) -> np.ndarray | None:
    """One frame for a thumbnail (the first frames of some cameras are black)."""
    if source == PHONE:
        return None  # would start the phone server
    cap = open_camera(source, width, height)
    frame = None
    try:
        if cap.isOpened():
            for _ in range(tries):
                ok, f = cap.read()
                if ok and f is not None:
                    frame = f
    finally:
        cap.release()
    return frame


def is_static(source: int | str) -> bool | None:
    """True if the camera sends a frozen image (typically a virtual camera whose app is
    not running). None if it gives no frames."""
    cap = open_camera(source, 640, 480)
    try:
        frames = []
        for _ in range(12):
            ok, f = cap.read()
            if ok and f is not None:
                frames.append(cv2.resize(f, (64, 48)))
            time.sleep(0.03)
    finally:
        cap.release()
    if len(frames) < 2:
        return None
    return all(np.array_equal(frames[0], f) for f in frames[1:])


def list_cameras() -> None:
    """--list-cameras: names, resolution and whether the image is frozen."""
    silence_opencv()
    print("Looking for cameras...")
    found = 0
    for cam in list_sources():
        if cam.source == PHONE:
            continue
        frame = grab_frame(cam.source)
        if frame is None:
            print(f"  {cam.name}: no image")
            continue
        found += 1
        h, w = frame.shape[:2]
        note = "  <- frozen image: is its app running?" if is_static(cam.source) else ""
        print(f"  {cam.name}  {w}x{h}{note}")
    if not found:
        print("  None found.")
    print("Pick one in the window with the C key, or use --camera N.")
    print("To use your phone without installing apps: --camera phone")


# -------------------------------------------------------------------- state

def remembered_source(path: Path = STATE_PATH) -> int | str | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8")).get("camera")
    except (OSError, ValueError, AttributeError):
        return None
    return None if value is None else parse_source(value)


def _load_state(path: Path) -> dict:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def _save_state(state: dict, path: Path) -> None:
    with contextlib.suppress(OSError):  # remembering is best effort
        path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def remember_source(source: int | str, path: Path = STATE_PATH) -> None:
    state = _load_state(path)
    state["camera"] = source
    _save_state(state, path)


def remembered_mirror(source: int | str, path: Path = STATE_PATH) -> bool | None:
    """Per-camera mirror setting chosen with the M key (None = use config.json)."""
    value = (_load_state(path).get("mirror") or {}).get(str(source))
    return value if isinstance(value, bool) else None


def remember_mirror(source: int | str, mirror: bool, path: Path = STATE_PATH) -> None:
    state = _load_state(path)
    if not isinstance(state.get("mirror"), dict):
        state["mirror"] = {}
    state["mirror"][str(source)] = mirror
    _save_state(state, path)


# ---------------------------------------------------------------- live camera

class LiveCamera:
    """The capture in use, switchable at runtime without blocking the caller.

    OpenCV's DirectShow backend is not thread-safe: opening one device while another
    is read from a different thread corrupts the heap. So a single worker thread owns
    every capture: it reads frames into a latest-frame slot and runs the requests
    (switch camera, grab thumbnails, reconnect) between reads. Callers never touch a
    capture directly."""

    STATIC_AFTER = 3.0  # seconds of identical frames before calling the image frozen

    def __init__(self, width: int, height: int, phone_cfg: dict | None = None,
                 opener=open_camera, state_path: Path | None = STATE_PATH,
                 thumb_grabber=None, mirror: bool = True):
        self.width, self.height, self.phone_cfg = width, height, phone_cfg
        self._open = opener
        self._grab = thumb_grabber or (lambda s: grab_frame(s, width, height))
        self._state_path = state_path
        self.cap = None                      # owned by the worker thread
        self.source: int | str | None = None
        self.names: dict[int, str] = {}
        self.thumbs: dict = {}               # source -> frame (for the picker)
        self.thumbs_loading: set = set()
        self.last_frame: np.ndarray | None = None
        # Mirror = flip the image before detection, so MediaPipe sees a selfie view and the
        # Left/Right labels match the user's hands. Cameras that already mirror need False.
        self.mirror_default = mirror
        self.mirror = mirror

        self._cond = threading.Condition()
        self._requests: deque = deque()
        self._frame: np.ndarray | None = None
        self._seq = self._read_seq = 0
        self._pending: int | str | None = None
        self._results: deque = deque()
        self._stopping = False
        self._last_small: np.ndarray | None = None
        self._static_since: float | None = None
        self._worker = threading.Thread(target=self._run, name="camera-worker", daemon=True)
        self._worker.start()

    # --- worker thread
    def _run(self) -> None:
        while True:
            with self._cond:
                if self._stopping:
                    break
                req = self._requests.popleft() if self._requests else None
            if req is not None:
                self._handle(req)
                continue
            if self.cap is None:
                time.sleep(0.03)
                continue
            ok, frame = self.cap.read()
            if ok and frame is not None:
                with self._cond:
                    self._frame, self._seq = frame, self._seq + 1
                    self._cond.notify_all()
            else:
                time.sleep(0.01)
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _handle(self, req: tuple) -> None:
        kind = req[0]
        if kind == "open":
            _, source, remember, done = req
            cap, err = self._try_open(source)
            if cap is not None:
                old, self.cap = self.cap, cap
                if old is not None:
                    old.release()
            with self._cond:
                if cap is not None:
                    self.source = source
                    self.mirror = self._mirror_for(source)
                    self._frame, self._last_small, self._static_since = None, None, None
                self._pending = None
                self._results.append((source, cap is not None, err, remember))
            done.set()
        elif kind == "thumb":
            source = req[1]
            frame = self.last_frame if source == self.source else self._grab(source)
            self.thumbs[source] = frame
            self.thumbs_loading.discard(source)
        elif kind == "reopen" and self.source is not None:
            if self.cap is not None:
                self.cap.release()
            self.cap = self._open(self.source, self.width, self.height, self.phone_cfg)

    def _try_open(self, source):
        cap = self._open(source, self.width, self.height, self.phone_cfg)
        if not cap.isOpened():
            cap.release()
            return None, f"could not open {self.label_for(source)}"
        if source != PHONE and not isinstance(source, str):
            # A local camera must deliver a frame; the phone/streams may take a while.
            for _ in range(20):
                if cap.read()[0]:
                    break
                time.sleep(0.05)
            else:
                cap.release()
                return None, f"{self.label_for(source)} gives no image"
        return cap, None

    def _submit(self, req: tuple, urgent: bool = False) -> None:
        with self._cond:
            if urgent:
                self._requests.appendleft(req)
            else:
                self._requests.append(req)

    # --- requests (any thread)
    def open(self, source, timeout: float = 15.0) -> str | None:
        """Open synchronously (startup). Returns an error message or None."""
        done = threading.Event()
        with self._cond:
            self._pending = source
        self._submit(("open", source, False, done), urgent=True)
        done.wait(timeout)
        result = self._take_result()
        return None if result and result[1] else (result[2] if result else "timed out")

    def switch(self, source, remember: bool = True) -> bool:
        """Start opening `source` in the background. False if nothing to do."""
        with self._cond:
            if source == self.source or self._pending is not None:
                return False
            self._pending = source
        self._submit(("open", source, remember, threading.Event()), urgent=True)
        return True

    def load_thumbnails(self, sources: list) -> None:
        todo = [s for s in sources if s != PHONE and s not in self.thumbs_loading]
        self.thumbs_loading.update(todo)
        for s in todo:
            self._submit(("thumb", s))

    def reopen(self) -> None:
        """Reconnect the current source (lost stream)."""
        self._submit(("reopen",))

    @property
    def switching(self) -> int | str | None:
        return self._pending

    def _take_result(self):
        with self._cond:
            return self._results.popleft() if self._results else None

    def poll(self) -> tuple[str, str] | None:
        """Report a finished switch. Returns (message, kind) to show, or None."""
        result = self._take_result()
        if result is None:
            return None
        source, ok, err, remember = result
        if not ok:
            return f"Camera not changed: {err}", "error"
        if remember and self._state_path is not None:
            remember_source(source, self._state_path)
        return f"Camera: {self.label}", "info"

    # --- reading (main thread)
    def read(self, timeout: float = 0.1):
        """Newest frame not returned before, waiting up to `timeout`."""
        with self._cond:
            if self._seq == self._read_seq:
                self._cond.wait(timeout)
            if self._seq == self._read_seq or self._frame is None:
                return False, None
            self._read_seq = self._seq
            frame = self._frame
        self.last_frame = frame
        return True, frame

    @property
    def opened(self) -> bool:
        return self.source is not None

    def note_frame(self, frame: np.ndarray, now: float) -> None:
        """Track whether the image is frozen (see `static_for`)."""
        small = cv2.resize(frame, (64, 48), interpolation=cv2.INTER_AREA)
        if self._last_small is not None and np.array_equal(small, self._last_small):
            self._static_since = self._static_since or now
        else:
            self._static_since = None
        self._last_small = small

    def static_for(self, now: float) -> float:
        return now - self._static_since if self._static_since else 0.0

    def is_frozen(self, now: float) -> bool:
        return self.source != PHONE and self.static_for(now) >= self.STATIC_AFTER

    # --- mirror (left/right)
    def _mirror_for(self, source) -> bool:
        saved = remembered_mirror(source, self._state_path) if self._state_path else None
        return self.mirror_default if saved is None else saved

    def toggle_mirror(self) -> bool:
        """Swap left and right for the current camera (remembered per camera)."""
        self.mirror = not self.mirror
        if self.source is not None and self._state_path is not None:
            remember_mirror(self.source, self.mirror, self._state_path)
        return self.mirror

    @property
    def needs_flip(self) -> bool:
        """Flip this frame? The phone's QR placeholder is drawn for a flipped image."""
        if self.source == PHONE and not getattr(self.cap, "connected", True):
            return True
        return self.mirror

    # --- labels
    def label_for(self, source) -> str:
        return source_label(source, self.names)

    @property
    def label(self) -> str:
        return "no camera" if self.source is None else self.label_for(self.source)

    def release(self, timeout: float = 5.0) -> None:
        with self._cond:
            self._stopping = True
            self._requests.clear()
        self._worker.join(timeout)
