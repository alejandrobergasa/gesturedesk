# gesturedesk

[![tests](https://github.com/alejandrobergasa/gesturedesk/actions/workflows/tests.yml/badge.svg)](https://github.com/alejandrobergasa/gesturedesk/actions/workflows/tests.yml)

Control your computer with hand gestures while you work: volume, tabs, music, screenshots…
Real-time hand tracking with MediaPipe (21 landmarks per hand) and OpenCV — using your webcam
or your phone's camera.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .          # installs the dependencies and a `gesturedesk` command
gesturedesk               # or: python main.py
```

(`pip install -r requirements.txt` + `python main.py` also works.)

The hand model (~8 MB) is downloaded automatically on first run.

## Usage

It starts **disarmed** (nothing is triggered). Hold 🤘 (`rock`) for ~0.8 s to arm/disarm.
A gesture has to be held for ~0.3 s before it fires (progress bar on screen); tune
`hold_seconds`, `cooldown_seconds` and `debounce_seconds` in `config.json` (lower = faster,
but more accidental triggers).

| Gesture | Right hand | Left hand |
|---|---|---|
| ☝️ `point` (hold) | Volume up | Volume down |
| 🤙 `call` | Mute | Mute |
| ✌️ `victory` | Next tab | Previous tab |
| 👍 `thumbs_up` | Play/Pause | Play/Pause |
| 3 fingers `three` | Next track | Previous track |
| 👌 `ok` | Screenshot (Win+Shift+S) | same |
| 👎 `thumbs_down` | Show desktop | same |

### Motion gestures (swipes)

Besides holding a pose, you can **move** an open hand 🖐️ quickly in a straight line:

| Swipe (open palm) | Action |
|---|---|
| ➡️ `swipe_right` | Forward (Alt+Right) |
| ⬅️ `swipe_left` | Back (Alt+Left) |
| ⬆️ `swipe_up` | Task view (Win+Tab) |
| ⬇️ `swipe_down` | Minimize window (Win+Down) |

Directions are as you see them (your right). A swipe fires as soon as it is made, no hold. The
movement is measured in hand sizes, so it works at any distance from the camera; bringing the
hand back is ignored for a moment (`refractory_seconds`), and a hand that is moving never builds
up a hold, so poses only fire when the hand is still. The video shows the palm's trail and the
swipe; the panel shows the hand speed. Tune it in the `motion` section of `config.json`
(`min_travel`, `max_seconds`, `pose` — `null` allows any hand shape — or `"enabled": false`).
Swipes can be bound per hand like any gesture, but cannot arm/disarm.

### Active zone

To avoid false positives while you type, hands whose palm is in the bottom strip of the image
(`active_zone.max_y`, 0.8 by default — usually your hands on the keyboard) and hands smaller than
`active_zone.min_hand_size` (someone in the background) are **ignored**: they are drawn in grey
with the reason, and the ignored strip is shaded. Raise your hand into the active area to
gesture. The panel shows each hand's `size` to help tune it.

### Diagnostics panel

The window shows everything that is detected, in real time:

- **Annotated video**: each hand's skeleton coloured by finger, a box with the hand and its
  gesture, the thumb–index pinch line and, with `i`, the number of each of the 21 landmarks.
- **Side panel**: armed/disarmed, fps and detection latency; for each hand, confidence, gesture,
  the action it would fire (or why not: disarmed, unbound, cooldown), hold progress and the
  **metrics of every finger** (angle and distance) against their thresholds; pinch and thumb
  direction; event log.

### Running in the background

A tray icon (green = armed, red = disarmed) lets you arm/disarm, show or hide the window and
quit. With the tray, closing the window keeps gesturedesk running; start it hidden with
`python main.py --no-preview`. `--no-tray` (or `"tray": false`) disables it.
For safety it **disarms itself after 5 minutes without hands** (`auto_disarm_seconds`, 0 = never);
the window warns you before it happens.

Window keys: `c` camera picker, `m` swap left/right, `q` quit · `a` arm · `t` always on top · `r` reload config ·
`i` landmark numbers · `p` show/hide panel.

## Use your phone as the camera (no apps needed)

```bash
python main.py --camera phone
```

gesturedesk shows a **QR code** in the terminal and in the window. Scan it with your iPhone (or
Android) camera: a page opens in the browser and streams the phone's camera to the PC over the
local network.

1. Phone and PC on the same Wi-Fi.
2. The first time, the browser warns about the certificate (a self-signed one that gesturedesk
   generates in `certs/`). In Safari: *Show Details → visit this website*.
3. Tap **Start** and allow the camera. Keep the page open; the screen will not lock by itself.

If the page does not load, allow Python through Windows Firewall (private networks). If the PC
has several networks (VPN, virtual machines) and the IP in the QR code is wrong, set it in
`config.json`: `"phone": { "port": 8443, "host": "192.168.1.50" }`.

<details><summary>How it works</summary>

The page uses `getUserMedia`, draws each frame on a canvas and sends it as a JPEG with `fetch`
(up to 30 fps, at most 2 requests in flight). The server (`phone.py`, standard library only plus
`cryptography` for the certificate) decodes the frame and hands it to the main loop through the
same interface as `cv2.VideoCapture`. A random token in the QR URL prevents other devices on the
network from sending frames. `fetch` is used instead of WebSocket because iOS Safari does not
apply the self-signed certificate exception to WebSocket connections.
</details>

## Choosing a camera

Press **`C`** in the window (or click the camera name at the top of the panel) to open the
camera picker: every camera with its name and a live thumbnail, plus the phone. Click one, press
its number, or use the arrows + Enter. It also lives in the tray menu (**Camera**). The camera
you pick is remembered for the next run (`state.json`, git-ignored). If a camera only sends a
frozen picture (typically a virtual camera whose app is closed, e.g. "Please run iVCam"), the
window tells you so.

```bash
python main.py --list-cameras            # names, resolution, frozen images
python main.py --camera 1                # use camera 1 for this run
python main.py --camera http://192.168.1.50:4747/video   # MJPEG/RTSP network stream
```

Priority: `--camera`, then the camera picked in the window, then `camera_index` in
`config.json` (an index, `"phone"` or a URL). If none opens, the window starts on the picker.
### Left and right swapped?

Some cameras (phone apps, the phone's front camera) already send a mirrored image, so your right
hand shows up as LEFT. Press **`M`** (or tray → **Swap left/right**) to fix it: the choice is
remembered per camera and the panel shows an `L/R SWAPPED` badge. `"mirror": false` in
`config.json` changes the default for every camera.

## Record and replay sessions

```bash
python main.py --record recordings/session.jsonl   # use it normally, landmarks are saved
python main.py --replay recordings/session.jsonl   # replay with the full HUD, no camera
python main.py --replay recordings/session.jsonl --no-preview   # instant summary
```

A recording stores only the detected landmarks (no video), one JSON line per frame. Replaying
runs the exact same gesture pipeline on the recording's own clock and always in **dry run**
(actions are logged, never executed), then prints how many frames each gesture was seen and
which actions would have fired. Useful to tune thresholds and to turn real sessions into tests.
`--dry-run` also works with a live camera.

## Configuration

Everything lives in `config.json`. Each binding accepts an optional `label` (the text shown in
the panel). Action types: `key`, `hotkey`, `type`, `command`, `open`.
Available gestures: `fist`, `open_palm`, `point`, `victory`, `three`, `four`, `rock`,
`spiderman`, `call`, `L`, `thumbs_up`, `thumbs_down`, `pinch`, `ok`.

config.json is validated at startup and on reload (`r`): unknown gestures, keys or action
types, missing fields and duplicate bindings are reported with their location, and an invalid
reload keeps the previous config running.

Timing: `hold_seconds` (how long to hold before firing), `cooldown_seconds` (between actions),
`repeat_seconds` per binding (repeat while held), `debounce_seconds` (a new gesture must persist
this long before it counts) and `lost_hand_grace_seconds` (brief tracking losses are ignored).

## Development

```bash
pip install -e ".[dev]"
ruff check .
python -m pytest
```

CI runs both on every push and pull request (Windows, Python 3.11).

The tests build synthetic 3D hands (each finger extended or curled, with rotations) to check that
`classify()` recognises every gesture without a camera, and cover the arming / hold / cooldown /
debounce state machine.
