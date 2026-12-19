"""Real-time interface: annotated video + side diagnostics panel.

Shows everything the system detects: hands and their confidence, gesture, the
action it would fire (or why not), hold progress, per-finger metrics against
their thresholds, pinch, thumb direction and an event log.
"""
from __future__ import annotations

import time
import unicodedata
from dataclasses import dataclass, field

import cv2
import numpy as np

import gestures as g

PANEL_W = 400
MIN_H = 540            # minimum canvas height (video is anchored at the top)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# BGR colours
BG = (22, 18, 15)
CARD = (38, 33, 29)
TEXT = (235, 235, 235)
DIM = (140, 140, 140)
FAINT = (85, 85, 85)
GREEN = (90, 205, 90)
RED = (80, 80, 230)
YELLOW = (60, 215, 255)
ORANGE = (40, 150, 255)
CYAN = (230, 200, 60)
FINGER_COLORS = [(0, 170, 255), (80, 220, 80), (255, 180, 0), (220, 80, 220), (80, 80, 255)]
HAND_COLORS = {"Right": (255, 170, 60), "Left": (60, 170, 255)}
HAND_NAMES = {"Right": "RIGHT", "Left": "LEFT"}


@dataclass
class HoldInfo:
    """Firing state of a hand's current gesture (filled in by App.update)."""
    status: str = "none"   # none|ignored|unbound|disarmed|toggle|holding|cooldown|fired|repeating
    progress: float = 0.0
    held: float = 0.0
    need: float = 0.0
    action: str = ""
    gesture: str | None = None   # stable gesture (the one that counts for firing)
    raw: str | None = None       # gesture in the current frame, before debouncing


@dataclass
class HandView:
    hand: str              # "Left" / "Right"
    score: float           # handedness confidence (0..1)
    analysis: g.HandAnalysis
    info: HoldInfo
    lm_img: list
    size: float = 0.0      # wrist to middle-finger base, in frame heights
    speed: float = 0.0     # palm speed, hand sizes per second
    trail: list = field(default_factory=list)   # recent palm positions (normalised)
    swipe: str | None = None                    # swipe made in the last moments


@dataclass
class Stats:
    fps: float = 0.0
    det_ms: float = 0.0
    source: str = ""
    size: tuple[int, int] = (0, 0)
    modes: list[str] = field(default_factory=list)   # e.g. ["REC"], ["REPLAY"], ["DRY RUN"]
    warning: str = ""      # shown under the video (e.g. frozen camera image)
    swapped: bool = False  # left/right swapped for this camera (M key)


# ------------------------------------------------------------------- primitives

def _ascii(text: str) -> str:
    """OpenCV's Hershey fonts are ASCII-only: strip accents."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def _clip(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 3] + "..."


def text(img, s: str, org, scale=0.45, color=TEXT, thick=1, outline=False) -> int:
    s = _ascii(s)
    if outline:
        cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)
    return cv2.getTextSize(s, FONT, scale, thick)[0][0]


def text_right(img, s: str, right_x: int, y: int, scale=0.45, color=TEXT, thick=1) -> None:
    w = cv2.getTextSize(_ascii(s), FONT, scale, thick)[0][0]
    text(img, s, (right_x - w, y), scale, color, thick)


def bar(img, x, y, w, h, frac, color, track=FAINT, tick: float | None = None) -> None:
    frac = max(0.0, min(1.0, frac))
    cv2.rectangle(img, (x, y), (x + w, y + h), track, -1)
    if frac > 0:
        cv2.rectangle(img, (x, y), (x + int(w * frac), y + h), color, -1)
    if tick is not None:
        tx = x + int(w * max(0.0, min(1.0, tick)))
        cv2.line(img, (tx, y - 2), (tx, y + h + 2), TEXT, 1)


# ------------------------------------------------------------- annotated video

def draw_overlay(frame, hands: list[HandView], show_indices: bool) -> None:
    h, w = frame.shape[:2]
    for hv in hands:
        pts = [(int(p.x * w), int(p.y * h)) for p in hv.lm_img]
        a = hv.analysis
        ignored = hv.info.status == "ignored"

        # Skeleton coloured by finger (grey if the hand is ignored).
        for i0, i1 in g.HAND_CONNECTIONS:
            finger = next((i for i, f in enumerate(g.FINGERS) if i1 in f), None)
            col = FINGER_COLORS[finger] if finger is not None else (200, 200, 200)
            cv2.line(frame, pts[i0], pts[i1], DIM if ignored else col, 2, cv2.LINE_AA)
        if ignored:
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            text(frame, f"{'R' if hv.hand == 'Right' else 'L'}: ignored ({hv.info.action})",
                 (max(min(xs) - 10, 2), max(min(ys) - 10, 12)), 0.42, DIM, outline=True)
            continue
        # Motion trail of the palm (fades towards the oldest point) + swipe flash.
        trail = [(int(x * w), int(y * h)) for x, y in hv.trail]
        for i in range(1, len(trail)):
            fade = i / len(trail)
            col = tuple(int(c * fade) for c in CYAN)
            cv2.line(frame, trail[i - 1], trail[i], col, max(1, int(5 * fade)), cv2.LINE_AA)
        if hv.swipe:
            arrow = {"swipe_left": "<<", "swipe_right": ">>", "swipe_up": "^^",
                     "swipe_down": "vv"}[hv.swipe]
            cx, cy = trail[-1] if trail else pts[9]
            text(frame, f"{arrow} {hv.swipe.replace('_', ' ').upper()}", (cx - 70, cy - 40),
                 0.8, CYAN, 2, outline=True)
        for x, y in pts:
            cv2.circle(frame, (x, y), 3, (255, 255, 255), -1, cv2.LINE_AA)
        for i, f in enumerate(g.FINGERS):
            x, y = pts[f[3]]
            if a.states[i]:
                cv2.circle(frame, (x, y), 9, FINGER_COLORS[i], -1, cv2.LINE_AA)
            cv2.circle(frame, (x, y), 9, (255, 255, 255), 1, cv2.LINE_AA)

        # Pinch: thumb-index line.
        t, ix = pts[g.THUMB[3]], pts[g.INDEX[3]]
        pinching = a.pinch_ratio < g.PINCH_RATIO
        if a.pinch_ratio < 0.9:
            cv2.line(frame, t, ix, GREEN if pinching else DIM, 2 if pinching else 1, cv2.LINE_AA)
            mid = ((t[0] + ix[0]) // 2 + 8, (t[1] + ix[1]) // 2)
            text(frame, f"{a.pinch_ratio:.2f}", mid, 0.4, GREEN if pinching else TEXT, outline=True)

        if show_indices:
            for i, (x, y) in enumerate(pts):
                text(frame, str(i), (x + 5, y - 4), 0.33, YELLOW, outline=True)

        # Box + label + progress.
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        x0, y0 = max(min(xs) - 14, 0), max(min(ys) - 14, 0)
        x1, y1 = min(max(xs) + 14, w - 1), min(max(ys) + 14, h - 1)
        col = HAND_COLORS.get(hv.hand, TEXT)
        cv2.rectangle(frame, (x0, y0), (x1, y1), col, 1, cv2.LINE_AA)
        label = f"{'R' if hv.hand == 'Right' else 'L'}: {hv.info.gesture or '-'}"
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        ly = y0 - 6 if y0 - th - 10 > 0 else y1 + th + 8
        cv2.rectangle(frame, (x0, ly - th - 5), (x0 + tw + 8, ly + 4), col, -1)
        text(frame, label, (x0 + 4, ly), 0.5, (20, 20, 20))
        if hv.info.progress > 0:
            pcol = GREEN if hv.info.progress >= 1 else YELLOW
            bar(frame, x0, y1 + 3 if ly < y0 else y0 - 4, x1 - x0, 3, hv.info.progress, pcol, (60, 60, 60))


def draw_zone(frame, zone: dict) -> None:
    """Shade the strip below active_zone.max_y, where hands are ignored."""
    max_y = zone.get("max_y", 1.0)
    if max_y >= 1.0:
        return
    h, w = frame.shape[:2]
    y = int(max_y * h)
    shade = frame[y:].copy()
    shade[:] = (30, 30, 30)
    frame[y:] = cv2.addWeighted(frame[y:], 0.55, shade, 0.45, 0)
    cv2.line(frame, (0, y), (w, y), ORANGE, 1, cv2.LINE_AA)
    text(frame, "hands below this line are ignored", (8, y + 16), 0.4, ORANGE, outline=True)


# ------------------------------------------------------------------- panel

_STATUS_STYLE = {
    "toggle": ("", CYAN),
    "holding": ("", TEXT),
    "cooldown": ("  (cooldown)", ORANGE),
    "fired": ("  OK", GREEN),
    "repeating": ("  repeating", GREEN),
    "disarmed": ("  (disarmed)", DIM),
}


def _hand_card(p, x0, y0, w, hand: str, hv: HandView | None) -> None:
    hh = 170
    cv2.rectangle(p, (x0, y0), (x0 + w, y0 + hh), CARD, -1)
    col = HAND_COLORS[hand]
    cv2.rectangle(p, (x0, y0), (x0 + 3, y0 + hh), col if hv else FAINT, -1)
    tx = x0 + 12
    title_w = text(p, f"{HAND_NAMES[hand]} HAND", (tx, y0 + 22), 0.5, TEXT if hv else DIM)
    if hv is None:
        text_right(p, "not detected", x0 + w - 10, y0 + 22, 0.45, FAINT)
        return

    a, info = hv.analysis, hv.info
    text(p, f"{hv.score * 100:.0f}%  size {hv.size:.2f}", (tx + title_w + 8, y0 + 22), 0.4, DIM)
    stable = info.gesture
    text_right(p, stable or "-", x0 + w - 10, y0 + 24, 0.7, YELLOW if stable else DIM, 2)
    if info.raw != stable:  # the frame's gesture has not passed debouncing yet
        text_right(p, f"seeing: {info.raw or '-'}", x0 + w - 10, y0 + 44, 0.38, ORANGE)

    # Action and progress.
    if info.status == "ignored":
        line, lcol = f"ignored: {info.action}", ORANGE
    elif info.status == "none":
        line, lcol = "no gesture recognised", DIM
    elif info.status == "unbound":
        line, lcol = "gesture has no action bound", DIM
    elif info.status == "moving":
        line, lcol = "moving (poses only count when still)", CYAN
    else:
        suffix, lcol = _STATUS_STYLE.get(info.status, ("", TEXT))
        line = f"-> {info.action}{suffix}"
    text(p, line, (tx, y0 + 45), 0.45, lcol)
    if info.need > 0:
        pcol = GREEN if info.progress >= 1 else YELLOW
        if info.status == "disarmed":
            pcol = FAINT
        bar(p, tx, y0 + 53, w - 110, 7, info.progress, pcol)
        text_right(p, f"{min(info.held, 99):.1f}/{info.need:.1f}s", x0 + w - 10, y0 + 61, 0.4, DIM)

    # Per-finger metrics: angle and distance against their threshold (white tick).
    ax, aw = tx + 84, 110       # angle bar (0..180)
    rx, rw = tx + 250, 70       # distance bar
    text(p, "angle", (ax, y0 + 76), 0.35, DIM)
    text(p, "distance", (rx, y0 + 76), 0.35, DIM)
    for i, fm in enumerate(a.fingers):
        y = y0 + 91 + i * 14
        text(p, g.FINGER_NAMES[i], (tx, y), 0.4, TEXT if fm.extended else DIM)
        cx = tx + 70
        if fm.extended:
            cv2.circle(p, (cx, y - 4), 5, FINGER_COLORS[i], -1, cv2.LINE_AA)
        else:
            cv2.circle(p, (cx, y - 4), 5, FAINT, 1, cv2.LINE_AA)
        if i == 0:
            a_thr, r_thr, r_lo, r_hi = g.THUMB_STRAIGHT_DEG, g.THUMB_FAR_RATIO, 0.5, 2.5
        else:
            a_thr, r_thr, r_lo, r_hi = g.FINGER_STRAIGHT_DEG, g.FINGER_FAR_RATIO, 0.5, 1.5
        a_ok, r_ok = fm.angle > a_thr, fm.ratio > r_thr
        bar(p, ax, y - 8, aw, 6, fm.angle / 180, GREEN if a_ok else RED, tick=a_thr / 180)
        text(p, f"{fm.angle:3.0f}", (ax + aw + 6, y), 0.38, TEXT if a_ok else DIM)
        rf = (fm.ratio - r_lo) / (r_hi - r_lo)
        bar(p, rx, y - 8, rw, 6, rf, GREEN if r_ok else RED, tick=(r_thr - r_lo) / (r_hi - r_lo))
        text(p, f"{fm.ratio:.2f}", (rx + rw + 6, y), 0.38, TEXT if r_ok else DIM)

    pinching = a.pinch_ratio < g.PINCH_RATIO
    text(p, f"pinch {a.pinch_ratio:.2f} (<{g.PINCH_RATIO})", (tx, y0 + 163), 0.4,
         GREEN if pinching else DIM)
    text(p, f"thumb: {a.thumb_dir}", (tx + 175, y0 + 163), 0.4, DIM)
    if hv.swipe:
        text(p, hv.swipe.replace("_", " "), (tx + 270, y0 + 163), 0.42, CYAN)
    else:
        text(p, f"speed {hv.speed:3.1f}", (tx + 270, y0 + 163), 0.4,
             CYAN if hv.info.status == "moving" else DIM)


def draw_panel(height: int, app, hands: list[HandView], stats: Stats) -> np.ndarray:
    p = np.full((height, PANEL_W, 3), BG, np.uint8)
    w = PANEL_W

    # Header.
    col = GREEN if app.armed else RED
    cv2.circle(p, (18, 20), 7, col, -1, cv2.LINE_AA)
    text(p, "ARMED" if app.armed else "DISARMED", (32, 27), 0.7, col, 2)
    text_right(p, f"{stats.fps:4.1f} fps", w - 12, 27, 0.55)
    # Camera chip: click it (or press C) to open the camera picker.
    x0, y0, x1, y1 = CAMERA_CHIP
    cv2.rectangle(p, (x0, y0), (x1, y1), CARD, -1)
    cw = text(p, _clip(stats.source, 30), (x0 + 6, y1 - 6), 0.42, TEXT)
    text(p, "[C] change", (min(x0 + 14 + cw, x1 - 78), y1 - 6), 0.38, CYAN)
    text_right(p, f"{stats.det_ms:4.1f} ms  {stats.size[0]}x{stats.size[1]}", w - 12, y1 - 6,
               0.38, DIM)
    # Mode badges (REC / REPLAY / DRY RUN) next to the armed state.
    bx = 32 + cv2.getTextSize("DISARMED", FONT, 0.7, 2)[0][0] + 14
    for mode in stats.modes + (["L/R SWAPPED"] if stats.swapped else []):
        mcol = {"REC": RED, "REPLAY": CYAN, "L/R SWAPPED": YELLOW}.get(mode, ORANGE)
        (tw, _), _ = cv2.getTextSize(mode, FONT, 0.4, 1)
        cv2.rectangle(p, (bx, 12), (bx + tw + 10, 30), mcol, 1, cv2.LINE_AA)
        text(p, mode, (bx + 5, 26), 0.4, mcol)
        bx += tw + 16

    by_hand = {hv.hand: hv for hv in hands}
    _hand_card(p, 8, 62, w - 16, "Right", by_hand.get("Right"))
    _hand_card(p, 8, 238, w - 16, "Left", by_hand.get("Left"))

    # Event log (newest first).
    text(p, "EVENTS", (12, 428), 0.45, DIM)
    y = 446
    for t, msg, kind in reversed(app.events):
        if y > height - 24:
            break
        ecol = {"action": GREEN, "arm": CYAN, "error": RED}.get(kind, TEXT)
        text(p, t, (12, y), 0.38, FAINT)
        text(p, _clip(msg, 44), (78, y), 0.4, ecol)
        y += 17

    text(p, "q quit a arm c camera m L/R t top r reload i idx p panel",
         (12, height - 9), 0.36, FAINT)
    return p


def render(frame, app, hands: list[HandView], stats: Stats,
           show_indices: bool = False, show_panel: bool = True) -> np.ndarray:
    """Return the full canvas to display (the frame is annotated in place)."""
    draw_zone(frame, app.cfg.get("active_zone") or {})
    draw_overlay(frame, hands, show_indices)
    fh, fw = frame.shape[:2]
    height = max(fh, MIN_H) if show_panel else fh + 40
    canvas = np.full((height, fw + (PANEL_W if show_panel else 0), 3), BG, np.uint8)
    canvas[:fh, :fw] = frame

    # Strip under the video: latest event or a usage hint.
    sy = fh + (height - fh) // 2 + 7
    recent = app.events[-1] if app.events else None
    if stats.warning:
        text(canvas, _clip(stats.warning, 64), (12, sy), 0.48, ORANGE, 1)
    elif recent and time.time() - app.last_msg_t < 3:
        _, msg, kind = recent
        ecol = {"action": GREEN, "arm": CYAN, "error": RED}.get(kind, YELLOW)
        text(canvas, _clip(msg, 52), (12, sy), 0.6, ecol, 2)
    elif app.armed and app.idle_for >= 10 and app.cfg.get("auto_disarm_seconds", 0):
        left = app.cfg["auto_disarm_seconds"] - app.idle_for
        text(canvas, f"No hands for {app.idle_for:.0f} s - auto-disarm in {max(left, 0):.0f} s",
             (12, sy), 0.45, ORANGE)
    else:
        toggle = app.cfg.get("arm_toggle", {})
        text(canvas, f"Hold '{toggle.get('gesture', '?')}' for "
                     f"{toggle.get('hold_seconds', 1.2)} s to arm/disarm",
             (12, sy), 0.45, DIM)

    if show_panel:
        canvas[:, fw:] = draw_panel(height, app, hands, stats)
    return canvas


# --------------------------------------------------------------- camera picker

# Clickable camera name in the panel header (panel coordinates).
CAMERA_CHIP = (8, 36, 300, 56)


@dataclass
class PickerEntry:
    source: object
    name: str
    thumb: np.ndarray | None = None
    loading: bool = False
    current: bool = False
    switching: bool = False


def _phone_tile(w: int, h: int) -> np.ndarray:
    t = np.full((h, w, 3), CARD, np.uint8)
    cx, cy, pw, ph = w // 2, h // 2, max(h // 4, 12), max(h // 2, 24)
    cv2.rectangle(t, (cx - pw // 2, cy - ph // 2), (cx + pw // 2, cy + ph // 2), DIM, 2, cv2.LINE_AA)
    cv2.circle(t, (cx, cy + ph // 2 - 6), 2, DIM, -1, cv2.LINE_AA)
    text(t, "scan a QR code", (cx - 52, min(h - 8, cy + ph // 2 + 18)), 0.4, DIM)
    return t


def _fit_thumb(img: np.ndarray, w: int, h: int) -> np.ndarray:
    ih, iw = img.shape[:2]
    scale = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
    out = np.zeros((h, w, 3), np.uint8)
    x, y = (w - nw) // 2, (h - nh) // 2
    out[y:y + nh, x:x + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def picker_layout(width: int, height: int, n: int) -> list[tuple[int, int, int, int]]:
    """Tile rectangles (x0, y0, x1, y1) for n entries, centred in the canvas."""
    if n <= 0:
        return []
    cols = 1 if n == 1 else 2 if n <= 4 else 3
    rows = -(-n // cols)
    gap, top, label_h = 14, 64, 34
    tile_w = min(300, (width - gap * (cols + 1)) // cols)
    thumb_h = tile_w * 9 // 16
    while rows * (thumb_h + label_h + gap) > height - top - 30 and thumb_h > 40:
        thumb_h -= 8
        tile_w = thumb_h * 16 // 9
    tile_h = thumb_h + label_h
    x_start = (width - (cols * tile_w + (cols - 1) * gap)) // 2
    rects = []
    for i in range(n):
        r, c = divmod(i, cols)
        x0 = x_start + c * (tile_w + gap)
        y0 = top + r * (tile_h + gap)
        rects.append((x0, y0, x0 + tile_w, y0 + tile_h))
    return rects


def draw_picker(canvas: np.ndarray, entries: list[PickerEntry], selected: int,
                message: str = "") -> list[tuple[int, int, int, int]]:
    """Draw the camera picker over the canvas; returns the tile rectangles."""
    h, w = canvas.shape[:2]
    canvas[:] = (canvas * 0.25).astype(np.uint8)
    text(canvas, "CHOOSE A CAMERA", (20, 34), 0.7, TEXT, 2)
    text_right(canvas, "click or press 1-9   arrows + Enter   Esc close", w - 20, 32, 0.45, DIM)
    rects = picker_layout(w, h, len(entries))
    for i, (e, (x0, y0, x1, y1)) in enumerate(zip(entries, rects, strict=True)):
        tw, th = x1 - x0, y1 - y0 - 34
        if e.source == "phone":
            tile = _phone_tile(tw, th)
        elif e.thumb is not None:
            tile = _fit_thumb(e.thumb, tw, th)
        else:
            tile = np.full((th, tw, 3), CARD, np.uint8)
            text(tile, "loading..." if e.loading else "no image", (tw // 2 - 40, th // 2 + 5),
                 0.5, DIM)
        canvas[y0:y0 + th, x0:x1] = tile
        cv2.rectangle(canvas, (x0, y0 + th), (x1, y1), CARD, -1)
        border = GREEN if e.current else YELLOW if i == selected else FAINT
        cv2.rectangle(canvas, (x0, y0), (x1, y1), border, 3 if i == selected or e.current else 1)
        if i < 9:
            cv2.rectangle(canvas, (x0, y0), (x0 + 26, y0 + 24), (0, 0, 0), -1)
            text(canvas, str(i + 1), (x0 + 7, y0 + 18), 0.55, TEXT, 2)
        text(canvas, _clip(e.name, max(8, tw // 9)), (x0 + 8, y0 + th + 15), 0.45, TEXT)
        status = ("in use" if e.current else "opening..." if e.switching else
                  f"{e.thumb.shape[1]}x{e.thumb.shape[0]}" if e.thumb is not None else "")
        text(canvas, status, (x0 + 8, y0 + th + 29), 0.38,
             GREEN if e.current else YELLOW if e.switching else DIM)
    if message:
        text(canvas, _clip(message, 90), (20, h - 14), 0.5, RED, 1)
    return rects
