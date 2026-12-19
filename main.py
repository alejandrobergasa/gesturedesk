"""Control your computer with hand gestures through the webcam.

Usage:
    python main.py                           # with preview window
    python main.py --no-preview              # headless (Ctrl+C in the terminal to quit)
    python main.py --list-cameras            # show the index of each camera
    python main.py --camera 1                # use another camera
    python main.py --camera http://IP:4747/video   # network stream (MJPEG/RTSP)
    python main.py --camera phone            # phone through the browser (scan the QR)

Keys (with the window focused):
    q / Esc  quit            a  arm/disarm
    t        always on top   r  reload config.json
    i        numbers of the 21 landmarks
    p        show/hide the diagnostics panel
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

import hud
from actions import describe_action, run_action
from gestures import analyze
from hud import HandView, HoldInfo, Stats

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
CONFIG_PATH = ROOT / "config.json"
WINDOW = "gesturedesk"


def ensure_model() -> None:
    if MODEL_PATH.exists():
        return
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading hand model (~8 MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


@dataclass
class HoldState:
    """Tracks how long a (stable) gesture has been held on one hand."""
    gesture: str | None = None      # stable gesture (after debouncing)
    since: float = 0.0
    fired_at: float = 0.0
    fired: bool = False
    candidate: str | None = None    # raw gesture trying to replace the stable one
    candidate_since: float = 0.0
    last_seen: float = 0.0


@dataclass
class App:
    cfg: dict
    armed: bool = False
    holds: dict = field(default_factory=dict)  # "Left"/"Right" -> HoldState
    last_fire: float = 0.0
    last_msg_t: float = 0.0
    events: deque = field(default_factory=lambda: deque(maxlen=20))  # (time, msg, kind)

    def find_binding(self, gesture: str, hand: str) -> dict | None:
        for b in self.cfg.get("bindings", []):
            if b["gesture"] == gesture and b.get("hand", "any") in ("any", hand):
                return b
        return None

    def is_toggle(self, gesture: str, hand: str) -> bool:
        t = self.cfg.get("arm_toggle")
        return bool(t) and t["gesture"] == gesture and t.get("hand", "any") in ("any", hand)

    def notify(self, msg: str, kind: str = "info") -> None:
        stamp = time.strftime("%H:%M:%S")
        print(f"[{stamp}] {msg}")
        self.events.append((stamp, msg, kind))
        self.last_msg_t = time.time()

    def set_armed(self, armed: bool) -> None:
        self.armed = armed
        self.notify("ARMED" if armed else "DISARMED", "arm")

    def _debounce(self, st: HoldState, raw: str | None, now: float) -> str | None:
        """A new gesture must be seen for debounce_seconds before it becomes stable,
        so a single flickering frame does not reset the hold timer."""
        if raw == st.gesture:
            st.candidate = raw
            return raw
        if raw != st.candidate:
            st.candidate, st.candidate_since = raw, now
        if now - st.candidate_since >= self.cfg.get("debounce_seconds", 0.08):
            return raw
        return st.gesture

    def update(self, hand: str, raw: str | None, now: float) -> HoldInfo:
        """Update the hand's state and report what is happening with its gesture."""
        st = self.holds.setdefault(hand, HoldState())
        st.last_seen = now
        gesture = self._debounce(st, raw, now)
        info = self._hold(st, hand, gesture, now)
        info.gesture, info.raw = gesture, raw
        return info

    def _hold(self, st: HoldState, hand: str, gesture: str | None, now: float) -> HoldInfo:
        if gesture != st.gesture:
            st.gesture, st.since, st.fired = gesture, now, False
        if gesture is None:
            return HoldInfo("none")

        held = now - st.since
        if self.is_toggle(gesture, hand):
            need = self.cfg["arm_toggle"].get("hold_seconds", 1.2)
            label = "disarm" if self.armed else "arm"
            if not st.fired and held >= need:
                st.fired = True
                self.set_armed(not self.armed)
            status = "fired" if st.fired else "toggle"
            return HoldInfo(status, min(held / need, 1.0), held, need, label)

        binding = self.find_binding(gesture, hand)
        if binding is None:
            return HoldInfo("unbound", held=held)
        label = binding.get("label") or describe_action(binding["action"])
        need = binding.get("hold_seconds", self.cfg.get("hold_seconds", 0.6))
        if not self.armed:
            return HoldInfo("disarmed", 0.0, held, need, label)
        repeat = binding.get("repeat_seconds")

        if not st.fired:
            cooldown = self.cfg.get("cooldown_seconds", 1.0)
            if held >= need and now - self.last_fire >= cooldown:
                self.fire(binding, hand, gesture, now)
                st.fired, st.fired_at = True, now
        elif repeat and now - st.fired_at >= repeat:
            self.fire(binding, hand, gesture, now)
            st.fired_at = now

        if st.fired:
            status = "repeating" if repeat else "fired"
        else:
            status = "cooldown" if held >= need else "holding"
        return HoldInfo(status, min(held / need, 1.0), held, need, label)

    def fire(self, binding: dict, hand: str, gesture: str, now: float) -> None:
        self.last_fire = now
        side = "R" if hand == "Right" else "L"
        try:
            desc = run_action(binding["action"])
            self.notify(f"{gesture} ({side}) -> {binding.get('label') or desc}", "action")
        except Exception as e:  # noqa: BLE001 - surface any action error
            self.notify(f"Error in {gesture}: {e}", "error")

    def forget_missing(self, present: set[str], now: float) -> None:
        """Forget hands unseen for more than lost_hand_grace_seconds
        (MediaPipe drops the odd frame: do not reset because of that)."""
        grace = self.cfg.get("lost_hand_grace_seconds", 0.3)
        for h, st in list(self.holds.items()):
            if h not in present and now - st.last_seen > grace:
                del self.holds[h]


def parse_source(value) -> int | str:
    """Camera index (0, "1"), "phone" or stream URL ("http://...", "rtsp://...")."""
    if isinstance(value, int):
        return value
    value = str(value).strip()
    return int(value) if value.isdigit() else value


def open_camera(source: int | str, width: int, height: int,
                phone_cfg: dict | None = None) -> cv2.VideoCapture:
    if source == "phone":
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


def list_cameras(max_index: int = 8) -> None:
    # Silence OpenCV warnings while probing indices that do not exist.
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    print("Looking for cameras...")
    found = 0
    for i in range(max_index):
        cap = open_camera(i, 640, 480)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        cap.release()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            print(f"  [{i}] {w}x{h}")
            found += 1
    if not found:
        print("  None found.")
    else:
        print('Put the index in "camera_index" in config.json or use --camera N.')
    print("To use your phone without installing apps: --camera phone")


def fit_frame(frame, width: int, height: int):
    """Scale keeping the aspect ratio and pad with black up to width x height."""
    fh, fw = frame.shape[:2]
    if (fw, fh) == (width, height):
        return frame
    s = min(width / fw, height / fh)
    nw, nh = max(1, round(fw * s)), max(1, round(fh * s))
    frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    if (nw, nh) == (width, height):
        return frame
    x, y = (width - nw) // 2, (height - nh) // 2
    return cv2.copyMakeBorder(frame, y, height - nh - y, x, width - nw - x,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


def main() -> int:
    parser = argparse.ArgumentParser(description="Control your computer with hand gestures")
    parser.add_argument("--no-preview", action="store_true", help="do not show the window")
    parser.add_argument("--camera", metavar="N|URL|phone",
                        help="camera index, stream URL or 'phone' (overrides camera_index)")
    parser.add_argument("--list-cameras", action="store_true",
                        help="list available cameras and exit")
    args = parser.parse_args()

    if args.list_cameras:
        list_cameras()
        return 0

    ensure_model()
    cfg = load_config()
    app = App(cfg=cfg, armed=cfg.get("start_armed", False))

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=cfg.get("max_hands", 2),
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    source = parse_source(args.camera if args.camera is not None else cfg.get("camera_index", 0))
    width, height = cfg.get("width", 640), cfg.get("height", 480)
    is_stream = isinstance(source, str) and source != "phone"
    cap = open_camera(source, width, height, cfg.get("phone"))
    if not cap.isOpened():
        print(f"Could not open camera {source!r}. "
              "Try --list-cameras or another camera_index in config.json.")
        landmarker.close()
        return 1

    preview = not args.no_preview
    on_top = cfg.get("always_on_top", True)
    show_panel, show_indices = True, False
    canvas_size = None
    if preview:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1 if on_top else 0)

    toggle = cfg.get("arm_toggle", {}).get("gesture", "?")
    app.notify(f"Ready. {'ARMED' if app.armed else 'DISARMED'} - "
               f"hold '{toggle}' to arm/disarm.")

    t0 = time.monotonic()
    last_ts = -1
    fps, fps_t, fps_n = 0.0, time.monotonic(), 0
    lost_since = 0.0
    stats = Stats(source=str(source), size=(width, height))

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                lost_since = lost_since or time.monotonic()
                if is_stream and time.monotonic() - lost_since > 2.0:
                    print("Stream lost, reconnecting...")
                    cap.release()
                    cap = open_camera(source, width, height, cfg.get("phone"))
                    lost_since = time.monotonic()
                else:
                    time.sleep(0.05)
                continue
            if lost_since and is_stream:
                print("Stream recovered.")
            lost_since = 0.0
            frame = fit_frame(frame, width, height)
            frame = cv2.flip(frame, 1)  # mirror: MediaPipe expects a selfie-style image
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            ts = int((time.monotonic() - t0) * 1000)
            if ts <= last_ts:
                ts = last_ts + 1
            last_ts = ts
            t_det = time.perf_counter()
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            det_ms = (time.perf_counter() - t_det) * 1000
            stats.det_ms = det_ms if not stats.det_ms else 0.9 * stats.det_ms + 0.1 * det_ms

            now = time.monotonic()
            present = set()
            hands: list[HandView] = []
            for lm_img, lm_world, handed in zip(result.hand_landmarks,
                                                result.hand_world_landmarks,
                                                result.handedness):
                hand = handed[0].category_name  # "Left" / "Right"
                if hand in present:  # two hands with the same label: skip the second
                    continue
                present.add(hand)
                analysis = analyze(lm_world, lm_img)
                info = app.update(hand, analysis.gesture, now)
                hands.append(HandView(hand, handed[0].score, analysis, info, lm_img))
            app.forget_missing(present, now)

            fps_n += 1
            if now - fps_t >= 0.5:
                fps, fps_t, fps_n = fps_n / (now - fps_t), now, 0
                stats.fps = fps

            if preview:
                canvas = hud.render(frame, app, hands, stats, show_indices, show_panel)
                if canvas.shape[:2] != canvas_size:
                    canvas_size = canvas.shape[:2]
                    cv2.resizeWindow(WINDOW, canvas.shape[1], canvas.shape[0])
                cv2.imshow(WINDOW, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("a"):
                    app.set_armed(not app.armed)
                elif key == ord("i"):
                    show_indices = not show_indices
                elif key == ord("p"):
                    show_panel = not show_panel
                elif key == ord("t"):
                    on_top = not on_top
                    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1 if on_top else 0)
                elif key == ord("r"):
                    try:
                        app.cfg = load_config()
                        app.notify("config.json reloaded")
                    except Exception as e:  # noqa: BLE001
                        app.notify(f"Error in config.json: {e}", "error")
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
