"""Interfaz en tiempo real: vídeo con anotaciones + panel lateral de diagnóstico.

Muestra todo lo que detecta el sistema: manos y su confianza, gesto, acción que
dispararía (o por qué no), progreso de sostener, métricas de cada dedo frente a
sus umbrales, pinza, dirección del pulgar y un registro de eventos.
"""
from __future__ import annotations

import time
import unicodedata
from dataclasses import dataclass

import cv2
import numpy as np

import gestures as g

PANEL_W = 400
MIN_H = 540            # alto mínimo del lienzo (el vídeo se ancla arriba)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Colores BGR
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
HAND_NAMES = {"Right": "DERECHA", "Left": "IZQUIERDA"}
FINGER_LABELS = ("pulgar", "indice", "corazon", "anular", "menique")


@dataclass
class HoldInfo:
    """Estado de disparo del gesto actual de una mano (lo rellena App.update)."""
    status: str = "none"   # none|unbound|disarmed|toggle|holding|cooldown|fired|repeating
    progress: float = 0.0
    held: float = 0.0
    need: float = 0.0
    action: str = ""
    gesture: str | None = None   # gesto estable (el que cuenta para disparar)
    raw: str | None = None       # gesto del frame actual, antes del antirrebote


@dataclass
class HandView:
    hand: str              # "Left" / "Right"
    score: float           # confianza de la lateralidad (0..1)
    analysis: g.HandAnalysis
    info: HoldInfo
    lm_img: list


@dataclass
class Stats:
    fps: float = 0.0
    det_ms: float = 0.0
    source: str = ""
    size: tuple[int, int] = (0, 0)


# ------------------------------------------------------------------- primitivas

def _ascii(text: str) -> str:
    """Las fuentes Hershey de OpenCV solo tienen ASCII: quita tildes y eñes."""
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


# ------------------------------------------------------------- vídeo anotado

def draw_overlay(frame, hands: list[HandView], show_indices: bool) -> None:
    h, w = frame.shape[:2]
    for hv in hands:
        pts = [(int(p.x * w), int(p.y * h)) for p in hv.lm_img]
        a = hv.analysis

        # Esqueleto coloreado por dedo.
        for i0, i1 in g.HAND_CONNECTIONS:
            finger = next((i for i, f in enumerate(g.FINGERS) if i1 in f), None)
            col = FINGER_COLORS[finger] if finger is not None else (200, 200, 200)
            cv2.line(frame, pts[i0], pts[i1], col, 2, cv2.LINE_AA)
        for x, y in pts:
            cv2.circle(frame, (x, y), 3, (255, 255, 255), -1, cv2.LINE_AA)
        for i, f in enumerate(g.FINGERS):
            x, y = pts[f[3]]
            if a.states[i]:
                cv2.circle(frame, (x, y), 9, FINGER_COLORS[i], -1, cv2.LINE_AA)
            cv2.circle(frame, (x, y), 9, (255, 255, 255), 1, cv2.LINE_AA)

        # Pinza: línea pulgar-índice.
        t, ix = pts[g.THUMB[3]], pts[g.INDEX[3]]
        pinching = a.pinch_ratio < g.PINCH_RATIO
        if a.pinch_ratio < 0.9:
            cv2.line(frame, t, ix, GREEN if pinching else DIM, 2 if pinching else 1, cv2.LINE_AA)
            mid = ((t[0] + ix[0]) // 2 + 8, (t[1] + ix[1]) // 2)
            text(frame, f"{a.pinch_ratio:.2f}", mid, 0.4, GREEN if pinching else TEXT, outline=True)

        if show_indices:
            for i, (x, y) in enumerate(pts):
                text(frame, str(i), (x + 5, y - 4), 0.33, YELLOW, outline=True)

        # Caja + etiqueta + progreso.
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        x0, y0 = max(min(xs) - 14, 0), max(min(ys) - 14, 0)
        x1, y1 = min(max(xs) + 14, w - 1), min(max(ys) + 14, h - 1)
        col = HAND_COLORS.get(hv.hand, TEXT)
        cv2.rectangle(frame, (x0, y0), (x1, y1), col, 1, cv2.LINE_AA)
        label = f"{'Der' if hv.hand == 'Right' else 'Izq'}: {hv.info.gesture or '-'}"
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        ly = y0 - 6 if y0 - th - 10 > 0 else y1 + th + 8
        cv2.rectangle(frame, (x0, ly - th - 5), (x0 + tw + 8, ly + 4), col, -1)
        text(frame, label, (x0 + 4, ly), 0.5, (20, 20, 20))
        if hv.info.progress > 0:
            pcol = GREEN if hv.info.progress >= 1 else YELLOW
            bar(frame, x0, y1 + 3 if ly < y0 else y0 - 4, x1 - x0, 3, hv.info.progress, pcol, (60, 60, 60))


# ------------------------------------------------------------------- panel

_STATUS_STYLE = {
    "toggle": ("", CYAN),
    "holding": ("", TEXT),
    "cooldown": ("  (espera)", ORANGE),
    "fired": ("  OK", GREEN),
    "repeating": ("  repitiendo", GREEN),
    "disarmed": ("  (desarmado)", DIM),
}


def _hand_card(p, x0, y0, w, hand: str, hv: HandView | None) -> None:
    hh = 170
    cv2.rectangle(p, (x0, y0), (x0 + w, y0 + hh), CARD, -1)
    col = HAND_COLORS[hand]
    cv2.rectangle(p, (x0, y0), (x0 + 3, y0 + hh), col if hv else FAINT, -1)
    tx = x0 + 12
    title_w = text(p, f"MANO {HAND_NAMES[hand]}", (tx, y0 + 22), 0.5, TEXT if hv else DIM)
    if hv is None:
        text_right(p, "no detectada", x0 + w - 10, y0 + 22, 0.45, FAINT)
        return

    a, info = hv.analysis, hv.info
    text(p, f"{hv.score * 100:.0f}%", (tx + title_w + 8, y0 + 22), 0.4, DIM)
    stable = info.gesture
    text_right(p, stable or "-", x0 + w - 10, y0 + 24, 0.7, YELLOW if stable else DIM, 2)
    if info.raw != stable:  # el gesto del frame aún no ha pasado el antirrebote
        text_right(p, f"viendo: {info.raw or '-'}", x0 + w - 10, y0 + 44, 0.38, ORANGE)

    # Acción y progreso.
    if info.status == "none":
        line, lcol = "sin gesto reconocido", DIM
    elif info.status == "unbound":
        line, lcol = "gesto sin accion asignada", DIM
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

    # Métricas por dedo: ángulo y distancia frente a su umbral (marca blanca).
    ax, aw = tx + 84, 110       # barra de ángulo (0..180)
    rx, rw = tx + 250, 70       # barra de distancia
    text(p, "angulo", (ax, y0 + 76), 0.35, DIM)
    text(p, "distancia", (rx, y0 + 76), 0.35, DIM)
    for i, fm in enumerate(a.fingers):
        y = y0 + 91 + i * 14
        text(p, FINGER_LABELS[i], (tx, y), 0.4, TEXT if fm.extended else DIM)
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
    text(p, f"pinza {a.pinch_ratio:.2f} (<{g.PINCH_RATIO})", (tx, y0 + 163), 0.4,
         GREEN if pinching else DIM)
    text(p, f"pulgar: {a.thumb_dir}", (tx + 190, y0 + 163), 0.4, DIM)


def draw_panel(height: int, app, hands: list[HandView], stats: Stats) -> np.ndarray:
    p = np.full((height, PANEL_W, 3), BG, np.uint8)
    w = PANEL_W

    # Cabecera.
    col = GREEN if app.armed else RED
    cv2.circle(p, (18, 20), 7, col, -1, cv2.LINE_AA)
    text(p, "ARMADO" if app.armed else "DESARMADO", (32, 27), 0.7, col, 2)
    text_right(p, f"{stats.fps:4.1f} fps", w - 12, 27, 0.55)
    text(p, f"deteccion {stats.det_ms:4.1f} ms   camara {stats.source}   "
            f"{stats.size[0]}x{stats.size[1]}", (12, 50), 0.4, DIM)

    by_hand = {hv.hand: hv for hv in hands}
    _hand_card(p, 8, 62, w - 16, "Right", by_hand.get("Right"))
    _hand_card(p, 8, 238, w - 16, "Left", by_hand.get("Left"))

    # Registro de eventos (más reciente arriba).
    text(p, "EVENTOS", (12, 428), 0.45, DIM)
    y = 446
    for t, msg, kind in reversed(app.events):
        if y > height - 24:
            break
        ecol = {"action": GREEN, "arm": CYAN, "error": RED}.get(kind, TEXT)
        text(p, t, (12, y), 0.38, FAINT)
        text(p, _clip(msg, 44), (78, y), 0.4, ecol)
        y += 17

    text(p, "q salir  a armar  t encima  r recargar  i indices  p panel",
         (12, height - 9), 0.36, FAINT)
    return p


def render(frame, app, hands: list[HandView], stats: Stats,
           show_indices: bool = False, show_panel: bool = True) -> np.ndarray:
    """Devuelve el lienzo completo a mostrar (el frame se anota in situ)."""
    draw_overlay(frame, hands, show_indices)
    fh, fw = frame.shape[:2]
    height = max(fh, MIN_H) if show_panel else fh + 40
    canvas = np.full((height, fw + (PANEL_W if show_panel else 0), 3), BG, np.uint8)
    canvas[:fh, :fw] = frame

    # Franja bajo el vídeo: último evento o pista de uso.
    sy = fh + (height - fh) // 2 + 7
    recent = app.events[-1] if app.events else None
    if recent and time.time() - app.last_msg_t < 3:
        _, msg, kind = recent
        ecol = {"action": GREEN, "arm": CYAN, "error": RED}.get(kind, YELLOW)
        text(canvas, _clip(msg, 52), (12, sy), 0.6, ecol, 2)
    else:
        toggle = app.cfg.get("arm_toggle", {})
        text(canvas, f"Manten '{toggle.get('gesture', '?')}' "
                     f"{toggle.get('hold_seconds', 1.2)} s para armar/desarmar",
             (12, sy), 0.45, DIM)

    if show_panel:
        canvas[:, fw:] = draw_panel(height, app, hands, stats)
    return canvas
