# AGENTS.md — gesturedesk

Context for AI agents (Claude Code, Codex, etc.) continuing this project.

## What it is

**gesturedesk**: a Python desktop app that uses the webcam to track hands in real time
(21 landmarks per hand, every finger) and turns gestures into system commands while the user
works: volume, switching tabs, media, screenshots, shortcuts, commands, URLs.

- User's goal: a tool for daily use **and a portfolio piece on GitHub**. Prioritise visible
  quality: a polished README, a demo GIF, clean code.
- **Everything in the repo is in English** (code, comments, UI strings, docs, commits, PRs).
  The user speaks **Spanish**: talk to them in Spanish.
- Main platform: **Windows 10** (uses `os.startfile`, `cv2.CAP_DSHOW`).

## Stack and why

- Python 3.11 (venv in `.venv`), **MediaPipe Tasks API** (`HandLandmarker`, VIDEO mode),
  OpenCV (capture + drawing), pynput (keyboard).
- C++/Rust were ruled out: the heavy lifting already runs in C++ inside MediaPipe/OpenCV; Python
  is just glue (<1 ms/frame). Rust has no mature MediaPipe bindings.
- **mediapipe 1.5.0 no longer ships `mp.solutions`** (legacy API removed). Use
  `mediapipe.tasks.python.vision.HandLandmarker`; hand connections are defined by hand in
  `gestures.HAND_CONNECTIONS`.
- The model `models/hand_landmarker.task` (~8 MB) is downloaded on first run
  (`model.ensure_model`, atomic + verified) and is git-ignored.

## Layout

| File | Role |
|---|---|
| `main.py` | Frame sources `camera_frames()` / `replay_frames()` yield `(frame, detected, det_ms, now)` → `process_hands()` → `App.update` (debounce, arming, hold, cooldown, repeat) → HUD. `--record`, `--replay` (recording clock, always dry run, summary), `--dry-run` |
| `gestures.py` | `analyze()` → `HandAnalysis` (gesture, finger states, per-finger metrics, pinch, thumb direction); thresholds as constants (`THUMB_FAR_RATIO`, …); `finger_states()` uses 3D world landmarks (PIP angle + distance to wrist; thumb relative to palm width); `classify()` → gesture name |
| `model.py` | `ensure_model()`: atomic download to `.part`, zip check, corrupt files re-downloaded; `main.create_landmarker()` retries once if MediaPipe cannot load it |
| `tray.py` | pystray icon on its own thread; menu clicks queued in `Tray.commands` (`arm`/`window`/`quit`) and drained by the main loop. Optional: failures fall back to no tray; disabled in `--replay` |
| `cameras.py` | `list_sources()` (names via `cv2-enumerate-cameras`, DSHOW order = OpenCV index), `LiveCamera`: **one worker thread owns every capture** (OpenCV's DSHOW backend corrupts the heap if devices are opened/read from different threads) — reads into a latest-frame slot and runs requests (switch, thumbnails, reconnect); `state.json` remembers the picked camera; frozen-image detection |
| `motion.py` | `MotionTracker` per hand (palm centre history): swipes = travel ≥ `min_travel` hand sizes within `max_seconds`, mostly straight, in `pose` (most of the stroke), then `refractory_seconds`; `speed()` in hand sizes/s. `process_hands` feeds it, calls `App.motion_gesture()` (fires at once, respects armed + global cooldown) and blanks the pose while `speed > still_speed` (status `moving`) |
| `settings.py` | `load_config()` + `validate()`: every problem reported with its location (`bindings[3].action.keys[1]`); startup exits on errors, reload (`r`) keeps the previous config |
| `actions.py` | `run_action()` / `describe_action()`: types `key`, `hotkey`, `type`, `command`, `open`, `print` (pynput) |
| `config.json` | Camera, timings, arm gesture and `bindings` gesture+hand → action (optional `label`) |
| `hud.py` | UI: annotated video + side panel (`render()`), `HoldInfo`/`HandView`/`Stats`. Hershey fonts are ASCII-only (`_ascii` strips accents) |
| `phone.py` + `web/phone.html` | Phone as camera through the browser: HTTPS server (stdlib, self-signed cert in `certs/`, token in the URL); `PhoneCamera` mimics `cv2.VideoCapture` |
| `recording.py` | `Recorder` / `load_recording` (JSONL, landmarks only, line-buffered), `DetectedHand`, `Landmark` |
| `tests/test_recording.py` | Round trip + replay through `process_hands` in dry run |
| `tests/test_app.py` | `App.update` state machine (uses `print` actions; time base 1000 because `last_fire` starts at 0) |
| `tests/test_gestures.py` | `classify()` with synthetic 3D hands (`make_hand('01100', rotate_deg=…, pinch=…)`) |

## Design decisions (do not break)

- **Used while working → avoid false positives**: starts DISARMED; holding `rock` for 0.8 s
  arms/disarms; each gesture must be held `hold_seconds` (0.3 s, user asked for faster
  gestures) before firing; global cooldown;
  optional `repeat_seconds` for continuous actions (volume).
- **Motion gestures** (user request): swipes fire immediately; a moving hand never builds a
  hold, so a swipe made with an open palm does not also trigger the `open_palm` pose.
- **Stability**: a raw gesture must persist `debounce_seconds` (0.05 s) to become stable; hands
  lost for less than `lost_hand_grace_seconds` (0.3 s) keep their hold state.
- **Active zone** (`active_zone.max_y`, `min_hand_size`): `main.ignore_reason()` drops hands low in
  the frame (keyboard) or too small (background) before `App.update`; they are still analysed and
  drawn grey with the reason (`HoldInfo.status == "ignored"`).
- **Background mode**: the window can be closed/hidden and reopened from the tray (`open_window`/
  `close_window` in `main`); without a tray, closing the window quits. `App.check_idle()` disarms
  after `auto_disarm_seconds` (300) without an active hand.
- The image is mirrored **before** detection: MediaPipe assumes a selfie image, so the
  Left/Right label matches the user's real hand.
- Per-hand bindings: right/left do opposite actions (vol+/vol−, next/previous tab).
- **The UI must show everything that is detected, in real time** (user request): panel with
  per-finger metrics vs threshold, firing state of each hand and events. `App.update` returns
  `HoldInfo` (none/unbound/disarmed/toggle/holding/cooldown/fired/repeating) with the stable and
  raw gesture.
- **Camera picker** (`c`, click on the panel's camera chip, tray submenu): `hud.draw_picker` over
  the canvas, tiles hit-tested on mouse clicks (`cv2.setMouseCallback`). Source priority:
  `--camera` > `state.json` > `camera_index`; if nothing opens the window starts on the picker
  and `camera_frames` yields "no image" frames so the UI stays responsive.
- **Left/right swap** (`m`, tray): `LiveCamera.mirror` decides whether the frame is flipped
  before detection; remembered per camera in `state.json`, default `mirror` in config. The
  phone's QR placeholder is always flipped (`needs_flip`) so it stays scannable.
- Window keys: `c` camera picker, `m` swap left/right, `q`/Esc quit, `a` arm, `t` always on top, `r` reload config, `i` landmark
  indices, `p` panel. `--no-preview` for headless mode.
- Video source: `camera_index` (config) or `--camera` accepts an index (DirectShow on Windows) or
  a URL (`CAP_FFMPEG`, buffer 1, reconnects after 2 s without frames). Every frame is fitted to
  `width`×`height` with letterboxing (`fit_frame`). `--list-cameras` probes indices 0–7.
- **Phone as camera** (`--camera phone` or `"camera_index": "phone"`): QR code in the terminal
  and in the window while no phone is connected (the placeholder is pre-flipped because main
  mirrors). The page sends un-mirrored JPEGs via **`fetch` POST, not WebSocket** (iOS Safari
  does not apply the self-signed cert exception to WS). HTTP/1.1 keep-alive; TLS handshake on the
  request thread. The cert is regenerated if the IP changes. No frames for 2 s → "disconnected"
  and the placeholder returns. Verified with a Python client and with the real page in headless
  Edge + fake camera (~28 fps); **not yet tested with a real iPhone**.

## Git workflow (delegated to the agent)

The user delegates commits, branches and PRs to the agent. One branch per change (`feat/…`,
`fix/…`, `docs/…`, `chore/…`), conventional-commit messages in English, PR with `gh pr create`,
squash merge once verified (`gh pr merge --squash --delete-branch`), then back to an updated
`main`. **No `Co-Authored-By` trailer or any AI attribution in commits or PRs.** Never commit
`certs/`, `models/`, `.venv/`. Ask before force-pushing `main` or rewriting history.

## Run

```
.venv\Scripts\python main.py
```

If the venv is missing or the folder moved: `py -3.11 -m venv .venv` and
`.venv\Scripts\python -m pip install -e ".[dev]"` (gives the `gesturedesk` command).
Before committing: `.venv\Scripts\ruff check .` and `.venv\Scripts\python -m pytest -q` (CI runs both).
Dependencies live in `pyproject.toml` **and** `requirements.txt`; `tests/test_packaging.py` fails if
they drift or if a new top-level module is missing from `py-modules`.

## Status (2026-12-19)

- Complete and verified **without a camera**: 64 tests + ruff in CI; config validation, atomic
  model download, active zone, tray icon + auto-disarm, record/replay, phone camera (tested with
  headless Edge + fake camera). **Not yet tested with the user's real webcam or iPhone**:
  thresholds in `gestures.py` (1.45, 145°, 150°, pinch 0.35) and `active_zone` (0.8, 0.07) may
  need tuning — the panel shows each value against its threshold. Ask for a recording
  (`--dry-run --record recordings/x.jsonl`) and tune from it.
- Public on GitHub: `git@github.com:alejandrobergasa/gesturedesk.git`. No LICENSE yet (user's call).

## To do / ideas

- [ ] Test with the real camera and tune thresholds.
- [ ] Test `--camera phone` with the real iPhone (Safari cert warning, latency, L/R mirroring).
- [x] Record/replay landmark sessions (`--record`, `--replay`) and a `--dry-run` mode.
- [x] CI (GitHub Actions, windows-latest, `.github/workflows/tests.yml`) + README badge.
- [ ] Demo GIF for the README.
- [ ] Continuous gestures: volume proportional to thumb–index distance, scroll by moving the hand.
- [x] Dynamic gestures: swipes (`motion.py`).
- [x] System tray icon (pystray) + auto-disarm when idle.
- [ ] Ask the user for real recordings (`recordings/` is git-ignored), tune thresholds and add
  trimmed ones as fixtures in `tests/fixtures/`.
- [ ] Optional: the phone runs MediaPipe JS and sends only landmarks.
