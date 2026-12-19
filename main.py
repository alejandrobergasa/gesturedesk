"""Control your computer with hand gestures through the webcam.

Usage:
    python main.py                           # with preview window
    python main.py --no-preview              # headless (Ctrl+C in the terminal to quit)
    python main.py --list-cameras            # show the index of each camera
    python main.py --camera 1                # use another camera
    python main.py --camera http://IP:4747/video   # network stream (MJPEG/RTSP)
    python main.py --camera phone            # phone through the browser (scan the QR)
    python main.py --record session.jsonl    # also save the detected landmarks
    python main.py --replay session.jsonl    # replay a recording (no camera, dry run)
    python main.py --dry-run                 # log actions instead of running them

Keys (with the window focused):
    q / Esc  quit            a  arm/disarm
    t        always on top   r  reload config.json
    i        numbers of the 21 landmarks
    p        show/hide the diagnostics panel
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

import cameras
import hud
import model
import motion
import settings
from actions import describe_action, run_action
from gestures import analyze
from hud import HandView, HoldInfo, Stats
from recording import DetectedHand, Recorder, load_recording

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
CONFIG_PATH = ROOT / "config.json"
WINDOW = "gesturedesk"


def create_landmarker(cfg: dict):
    """Create the hand detector, downloading the model and recovering from a
    corrupt file (one automatic re-download). Raises model.ModelError."""
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=cfg.get("max_hands", 2),
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    for attempt in (1, 2):
        model.ensure_model(MODEL_PATH)
        try:
            return vision.HandLandmarker.create_from_options(options)
        except RuntimeError as e:
            if attempt == 2:
                raise model.ModelError(f"the hand model cannot be loaded: {e}") from e
            print("The hand model could not be loaded, downloading it again...")
            MODEL_PATH.unlink(missing_ok=True)


def load_config() -> dict:
    return settings.load_config(CONFIG_PATH)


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
    dry_run: bool = False                      # log actions instead of running them
    holds: dict = field(default_factory=dict)  # "Left"/"Right" -> HoldState
    last_fire: float = 0.0
    last_msg_t: float = 0.0
    events: deque = field(default_factory=lambda: deque(maxlen=20))  # (time, msg, kind)
    idle_since: float | None = None            # armed and no active hand since...
    idle_for: float = 0.0                      # seconds without an active hand while armed
    trackers: dict = field(default_factory=dict)  # "Left"/"Right" -> motion.MotionTracker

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

    def motion_gesture(self, hand: str, gesture: str, now: float) -> str:
        """A swipe was made: fire its binding at once (no hold). Returns the status."""
        side = "R" if hand == "Right" else "L"
        binding = self.find_binding(gesture, hand)
        if binding is None:
            self.notify(f"{gesture} ({side}): no action bound")
            return "unbound"
        if not self.armed:
            label = binding.get("label") or describe_action(binding["action"])
            self.notify(f"{gesture} ({side}) -> {label} (disarmed)")
            return "disarmed"
        if now - self.last_fire < self.cfg.get("cooldown_seconds", 1.0):
            return "cooldown"
        self.fire(binding, hand, gesture, now)
        return "fired"

    def fire(self, binding: dict, hand: str, gesture: str, now: float) -> None:
        self.last_fire = now
        side = "R" if hand == "Right" else "L"
        try:
            if self.dry_run:
                desc = describe_action(binding["action"])
                suffix = " [dry run]"
            else:
                desc, suffix = run_action(binding["action"]), ""
            self.notify(f"{gesture} ({side}) -> {binding.get('label') or desc}{suffix}", "action")
        except Exception as e:  # noqa: BLE001 - surface any action error
            self.notify(f"Error in {gesture}: {e}", "error")

    def check_idle(self, now: float, hand_present: bool) -> None:
        """Disarm after auto_disarm_seconds without any active hand (0 = never), so
        an armed session left behind cannot fire hours later."""
        limit = self.cfg.get("auto_disarm_seconds", 0)
        if not self.armed or hand_present or self.idle_since is None:
            self.idle_since, self.idle_for = now, 0.0
            return
        self.idle_for = now - self.idle_since
        if limit and self.idle_for >= limit:
            self.set_armed(False)
            self.notify(f"auto-disarmed after {limit:g} s without hands", "arm")

    def forget_missing(self, present: set[str], now: float) -> None:
        """Forget hands unseen for more than lost_hand_grace_seconds
        (MediaPipe drops the odd frame: do not reset because of that)."""
        grace = self.cfg.get("lost_hand_grace_seconds", 0.3)
        for h, st in list(self.holds.items()):
            if h not in present and now - st.last_seen > grace:
                del self.holds[h]
        for h, tr in list(self.trackers.items()):
            if h not in present and (not tr.samples or now - tr.samples[-1].t > grace):
                del self.trackers[h]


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


PALM = (0, 5, 9, 13, 17)  # wrist + finger bases


def hand_size(lm_img, aspect: float) -> float:
    """Wrist to middle-finger base distance, in units of the frame height."""
    w, m = lm_img[0], lm_img[9]
    return math.hypot((w.x - m.x) * aspect, w.y - m.y)


def ignore_reason(cfg: dict, lm_img, size: float) -> str | None:
    """Why a hand must not trigger anything (None if it is in the active zone).

    Hands low in the frame are usually on the keyboard, and tiny hands belong to
    someone far away: both are a source of false positives while working."""
    zone = cfg.get("active_zone") or {}
    palm_y = sum(lm_img[i].y for i in PALM) / len(PALM)
    if palm_y > zone.get("max_y", 1.0):
        return "below the active zone"
    if size < zone.get("min_hand_size", 0.0):
        return "too small / far away"
    return None


def process_hands(app: App, detected: list[DetectedHand], now: float,
                  aspect: float = 4 / 3) -> list[HandView]:
    """Gesture pipeline for one frame: analyse each hand and update the app state.

    Hands outside the active zone are analysed and shown, but never reach the
    state machine (and so cannot fire or keep a hold alive)."""
    present = set()
    active: list[HandView] = []
    ignored: list[HandView] = []
    mcfg = motion.settings(app.cfg)
    for d in detected:
        analysis = analyze(d.lm_world, d.lm_img)
        size = hand_size(d.lm_img, aspect)
        reason = ignore_reason(app.cfg, d.lm_img, size)
        if reason:
            info = HoldInfo("ignored", action=reason, gesture=analysis.gesture, raw=analysis.gesture)
            ignored.append(HandView(d.hand, d.score, analysis, info, d.lm_img, size))
            continue
        if d.hand in present:  # two hands with the same label: skip the second
            continue
        present.add(d.hand)
        tracker = app.trackers.setdefault(d.hand, motion.MotionTracker())
        px = sum(d.lm_img[i].x for i in PALM) / len(PALM)
        py = sum(d.lm_img[i].y for i in PALM) / len(PALM)
        swipe = tracker.update(now, px * aspect, py, size, analysis.gesture, mcfg, px, py)
        speed = tracker.speed(now)
        # A hand moving fast is not holding a pose: do not let it build up a hold.
        moving = mcfg["enabled"] and speed > mcfg["still_speed"]
        info = app.update(d.hand, None if moving else analysis.gesture, now)
        if moving:
            info.raw, info.status, info.action = analysis.gesture, "moving", ""
        if swipe:
            app.motion_gesture(d.hand, swipe, now)
        active.append(HandView(d.hand, d.score, analysis, info, d.lm_img, size,
                               speed=speed, trail=tracker.trail(),
                               swipe=tracker.recent_swipe(now)))
    app.forget_missing(present, now)
    app.check_idle(now, bool(present))
    return ignored + active  # active last: it wins in the per-hand panel


def no_signal_frame(width: int, height: int, label: str, opening: str | None = None) -> np.ndarray:
    img = np.full((height, width, 3), (24, 20, 18), np.uint8)
    lines = ([(f"Opening {opening}...", height // 2, 0.6, hud.TEXT)] if opening else
             [(f"No image from {label}", height // 2 - 10, 0.6, hud.TEXT),
              ("Press C or click the camera name to choose another", height // 2 + 20, 0.45,
               hud.DIM)])
    for text, y, scale, color in lines:
        tw = cv2.getTextSize(hud._ascii(text), hud.FONT, scale, 1)[0][0]
        hud.text(img, text, ((width - tw) // 2, y), scale, color)
    return img


def camera_frames(live: cameras.LiveCamera, landmarker):
    """Yield (frame, detected_hands, detection_ms, now) from the live camera.

    When the camera gives nothing, yields a "no image" frame so the window stays
    responsive (and the camera picker usable)."""
    t0 = time.monotonic()
    last_ts = -1
    lost_since = 0.0
    try:
        while True:
            ok, frame = live.read()
            now = time.monotonic()
            if not ok or frame is None:
                lost_since = lost_since or now
                is_stream = isinstance(live.source, str) and live.source != cameras.PHONE
                if is_stream and now - lost_since > 2.0:
                    print("Stream lost, reconnecting...")
                    live.reopen()
                    lost_since = now
                if not live.opened or now - lost_since > 0.5:
                    label = live.label_for(live.switching) if live.switching is not None else None
                    yield no_signal_frame(live.width, live.height, live.label, label), [], 0.0, now
                continue
            if lost_since and isinstance(live.source, str) and live.source != cameras.PHONE:
                print("Stream recovered.")
            lost_since = 0.0
            frame = fit_frame(frame, live.width, live.height)
            live.note_frame(frame, now)
            if live.needs_flip:  # MediaPipe expects a selfie-style (mirrored) image
                frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            ts = int((time.monotonic() - t0) * 1000)
            if ts <= last_ts:
                ts = last_ts + 1
            last_ts = ts
            t_det = time.perf_counter()
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            det_ms = (time.perf_counter() - t_det) * 1000
            detected = [DetectedHand(handed[0].category_name, handed[0].score, lm_img, lm_world)
                        for lm_img, lm_world, handed in zip(result.hand_landmarks,
                                                            result.hand_world_landmarks,
                                                            result.handedness, strict=True)]
            yield frame, detected, det_ms, time.monotonic()
    finally:
        live.release()
        landmarker.close()


def replay_frames(frames, width: int, height: int, realtime: bool):
    """Yield (frame, detected_hands, 0, now) from a recording.

    `now` follows the recording's own clock, so holds and cooldowns behave exactly
    as they did live even when replaying faster than real time."""
    base = time.monotonic()
    blank = np.full((height, width, 3), (40, 34, 30), np.uint8)
    total = frames[-1].t if frames else 0.0
    for fr in frames:
        if realtime:
            delay = fr.t - (time.monotonic() - base)
            if delay > 0:
                time.sleep(delay)
        frame = blank.copy()
        hud.text(frame, f"REPLAY  {fr.t:6.2f} / {total:.2f} s", (12, height - 14), 0.5, hud.CYAN)
        yield frame, fr.hands, 0.0, base + fr.t


def print_summary(counts: Counter, app: App, frames: int) -> None:
    print(f"\nReplay summary ({frames} frames)")
    for (hand, gesture), n in sorted(counts.items(), key=lambda kv: (kv[0][0], -kv[1])):
        print(f"  {hand:<5} {gesture or '-':<12} {n:5d} frames  {100 * n / max(frames, 1):5.1f}%")
    actions = [msg for _, msg, kind in app.events if kind == "action"]
    print(f"  actions fired: {len(actions)}")
    for msg in actions:
        print(f"    {msg}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Control your computer with hand gestures")
    parser.add_argument("--no-preview", action="store_true", help="do not show the window")
    parser.add_argument("--camera", metavar="N|URL|phone",
                        help="camera index, stream URL or 'phone' (overrides camera_index)")
    parser.add_argument("--list-cameras", action="store_true",
                        help="list available cameras and exit")
    parser.add_argument("--record", metavar="FILE", help="save detected landmarks to a .jsonl file")
    parser.add_argument("--replay", metavar="FILE",
                        help="replay a recording instead of using a camera (implies --dry-run)")
    parser.add_argument("--dry-run", action="store_true",
                        help="log actions instead of running them")
    parser.add_argument("--no-tray", action="store_true", help="do not show the tray icon")
    args = parser.parse_args()

    if args.list_cameras:
        cameras.list_cameras()
        return 0

    try:
        cfg = load_config()
    except settings.ConfigError as e:
        print("config.json has problems:")
        for problem in e.problems:
            print(f"  - {problem}")
        return 1
    width, height = cfg.get("width", 640), cfg.get("height", 480)
    live: cameras.LiveCamera | None = None
    pick_on_start = False
    app = App(cfg=cfg, armed=cfg.get("start_armed", False),
              dry_run=args.dry_run or bool(args.replay))
    preview = not args.no_preview

    if args.replay:
        try:
            _header, rec_frames = load_recording(args.replay)
        except (OSError, ValueError) as e:
            print(f"Could not load the recording: {e}")
            return 1
        source_label = "replay"
        frames = replay_frames(rec_frames, width, height, realtime=preview)
    else:
        try:
            landmarker = create_landmarker(cfg)
        except model.ModelError as e:
            print(f"Error: {e}")
            print(f"Check your internet connection, or download {model.MODEL_URL}")
            print(f"manually and save it as {MODEL_PATH}")
            return 1
        cameras.silence_opencv()
        live = cameras.LiveCamera(
            width, height, cfg.get("phone"), mirror=cfg.get("mirror", True),
            thumb_grabber=lambda s: _flipped(cameras.grab_frame(s, width, height)))
        live.names = cameras.camera_names()
        # --camera wins; otherwise the camera last picked in the window, then config.json.
        if args.camera is not None:
            candidates = [cameras.parse_source(args.camera)]
        else:
            candidates = [cameras.remembered_source(),
                          cameras.parse_source(cfg.get("camera_index", 0))]
        for source in dict.fromkeys(c for c in candidates if c is not None):
            error = live.open(source)
            if error is None:
                break
            print(f"Camera: {error}")
        if live.source is None:
            if not preview:
                print("No camera could be opened. Try --list-cameras or --camera N.")
                live.release()
                landmarker.close()
                return 1
            pick_on_start = True
        source_label = live.label
        frames = camera_frames(live, landmarker)

    recorder = Recorder(args.record, (width, height)) if args.record else None

    on_top = cfg.get("always_on_top", True)
    show_panel, show_indices = True, False
    canvas_size = None
    window_open = False

    clicks: list[tuple[int, int]] = []

    def on_mouse(event, x, y, _flags, _param) -> None:
        if event == cv2.EVENT_LBUTTONUP:
            clicks.append((x, y))

    def open_window() -> None:
        nonlocal window_open, canvas_size
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1 if on_top else 0)
        cv2.setMouseCallback(WINDOW, on_mouse)
        window_open, canvas_size = True, None

    # Camera picker (C key, click on the camera name, or the tray's Camera menu).
    picker: dict | None = None

    def open_picker() -> None:
        nonlocal picker
        if live is None:
            return
        live.names = cameras.camera_names() or live.names
        extra = live.source if isinstance(live.source, str) else None
        cams = cameras.list_sources(names=live.names, extra=extra, probe=False)
        live.load_thumbnails([c.source for c in cams if c.source != live.source])
        current = next((i for i, c in enumerate(cams) if c.source == live.source), 0)
        picker = {"cams": cams, "sel": current, "rects": [], "msg": ""}

    def swap_hands() -> None:
        mirrored = live.toggle_mirror()
        app.holds.clear()  # the hands just swapped labels: start their holds again
        app.notify(f"Left/right {'normal' if mirrored else 'swapped'} for {live.label} (M)")

    def choose_camera(source) -> None:
        nonlocal picker
        if live is None:
            return
        if source == live.source:
            picker = None
        elif live.switch(source):
            app.notify(f"Opening {live.label_for(source)}...")
            if picker:
                picker["msg"] = ""

    def close_window() -> None:
        nonlocal window_open
        cv2.destroyWindow(WINDOW)
        cv2.waitKey(1)  # let HighGUI process the close
        window_open = False

    if preview:
        open_window()
        if pick_on_start:
            open_picker()

    tray = None
    if cfg.get("tray", True) and not args.no_tray and not args.replay:
        try:
            from tray import Tray
            tray_cams = ([(c.source, c.name) for c in
                          cameras.list_sources(names=live.names, extra=live.source, probe=False)]
                         if live else [])
            tray = Tray(lambda: app.armed, lambda: window_open,
                        is_swapped=lambda: bool(live) and not live.mirror,
                        cameras=lambda: tray_cams,
                        current_camera=lambda: live.source if live else None)
        except Exception as e:  # noqa: BLE001 - the tray is optional
            print(f"Tray icon unavailable ({e}); continuing without it.")

    toggle = cfg.get("arm_toggle", {}).get("gesture", "?")
    app.notify(f"Ready. {'ARMED' if app.armed else 'DISARMED'} - "
               f"hold '{toggle}' to arm/disarm.")
    if recorder:
        app.notify(f"Recording landmarks to {args.record}")
    if tray and not window_open:
        print("Running in the background: use the tray icon to show the window or quit.")

    modes = [m for m, on in (("REC", recorder), ("REPLAY", args.replay),
                             ("DRY RUN", app.dry_run and not args.replay)) if on]
    stats = Stats(source=source_label, size=(width, height), modes=modes)
    fps_t, fps_n = time.monotonic(), 0
    counts: Counter = Counter()
    n_frames = 0

    try:
        for frame, detected, det_ms, now in frames:
            if recorder:
                recorder.write(detected, now)
            stats.det_ms = det_ms if not stats.det_ms else 0.9 * stats.det_ms + 0.1 * det_ms
            hands = process_hands(app, detected, now, width / height)
            n_frames += 1
            for hv in hands:
                ignored = hv.info.status == "ignored"
                counts[(hv.hand, "(ignored)" if ignored else hv.info.gesture)] += 1

            fps_n += 1
            wall = time.monotonic()
            if wall - fps_t >= 0.5:
                stats.fps, fps_t, fps_n = fps_n / (wall - fps_t), wall, 0

            if live is not None:
                switched = live.poll()
                if switched:
                    msg, kind = switched
                    app.notify(msg, kind)
                    if kind == "info":
                        picker = None
                    elif picker:
                        picker["msg"] = msg
                stats.source = live.label
                stats.swapped = not live.mirror
                stats.warning = ""
                if live.is_frozen(now):
                    stats.warning = (f"The image from {live.label} is frozen - is its app "
                                     "running? Press C to pick another camera")

            if tray:
                quit_requested = False
                while not tray.commands.empty():
                    cmd = tray.commands.get()
                    if cmd == "arm":
                        app.set_armed(not app.armed)
                    elif cmd == "window" and window_open:
                        close_window()
                    elif cmd == "window":
                        open_window()
                    elif cmd == "quit":
                        quit_requested = True
                    elif cmd == "mirror" and live is not None:
                        swap_hands()
                    elif isinstance(cmd, tuple) and cmd[0] == "camera":
                        choose_camera(cmd[1])
                tray.refresh()
                if quit_requested:
                    break

            if window_open:
                clean = frame.copy() if picker else None
                canvas = hud.render(frame, app, hands, stats, show_indices, show_panel)
                if picker:
                    picker["rects"] = hud.draw_picker(canvas, _picker_entries(picker, live, clean),
                                                      picker["sel"], picker["msg"])
                if canvas.shape[:2] != canvas_size:
                    canvas_size = canvas.shape[:2]
                    cv2.resizeWindow(WINDOW, canvas.shape[1], canvas.shape[0])
                cv2.imshow(WINDOW, canvas)
                key_ex = cv2.waitKeyEx(1)
                key = key_ex if 0 <= key_ex < 256 else -1

                pending_clicks, clicks[:] = clicks[:], []
                if picker:
                    n = len(picker["cams"])
                    for x, y in pending_clicks:
                        for i, (x0, y0, x1, y1) in enumerate(picker["rects"]):
                            if x0 <= x <= x1 and y0 <= y <= y1:
                                picker["sel"] = i
                                choose_camera(picker["cams"][i].source)
                    if key == ord("q"):
                        break
                    if key in (27, ord("c")) and live.source is not None:
                        picker = None
                    elif ord("1") <= key <= ord("9") and key - ord("1") < n:
                        picker["sel"] = key - ord("1")
                        choose_camera(picker["cams"][picker["sel"]].source)
                    elif key == 13:
                        choose_camera(picker["cams"][picker["sel"]].source)
                    elif key_ex in ARROWS:
                        step = ARROWS[key_ex]
                        picker["sel"] = (picker["sel"] + step) % n
                    key = -1  # the picker consumes the other keys
                else:
                    fw = frame.shape[1]
                    x0, y0, x1, y1 = hud.CAMERA_CHIP
                    if live is not None and show_panel and any(
                            x0 <= x - fw <= x1 and y0 <= y <= y1 for x, y in pending_clicks):
                        open_picker()
                if key in (ord("q"), 27):
                    break
                if key == ord("c") and not picker:
                    open_picker()
                elif key == ord("m") and live is not None:
                    swap_hands()
                elif key == ord("a"):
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
                    except settings.ConfigError as e:
                        # Keep running with the previous, valid config.
                        for problem in e.problems:
                            print(f"  config.json: {problem}")
                        app.notify(f"config.json invalid, kept previous: {e.problems[0]}", "error")
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    if not tray:
                        break  # closing the window quits...
                    window_open = False  # ...unless the tray keeps the app alive
    except KeyboardInterrupt:
        pass
    finally:
        if tray:
            tray.stop()
        frames.close()  # releases the camera and the detector
        if recorder:
            recorder.close()
            print(f"Saved {recorder.frames} frames to {args.record}")
        cv2.destroyAllWindows()
    if args.replay:
        print_summary(counts, app, n_frames)
    return 0


# waitKeyEx codes for the arrow keys on Windows (left/up: previous, right/down: next).
ARROWS = {2424832: -1, 2490368: -1, 2555904: 1, 2621440: 1}


def _flipped(frame):
    return None if frame is None else cv2.flip(frame, 1)


def _picker_entries(picker: dict, live: cameras.LiveCamera, current_frame) -> list[hud.PickerEntry]:
    return [hud.PickerEntry(
        source=c.source, name=c.name,
        thumb=current_frame if c.source == live.source else live.thumbs.get(c.source),
        loading=c.source in live.thumbs_loading,
        current=c.source == live.source,
        switching=live.switching == c.source) for c in picker["cams"]]


if __name__ == "__main__":
    sys.exit(main())
