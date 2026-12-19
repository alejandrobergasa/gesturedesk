"""Clasificación de dedos y gestos a partir de los 21 landmarks de MediaPipe.

Se usan los "world landmarks" (coordenadas 3D en metros centradas en la mano),
así la detección no depende de la distancia a la cámara ni de la rotación.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# Índices de landmarks de MediaPipe Hands
WRIST = 0
THUMB = (1, 2, 3, 4)        # CMC, MCP, IP, TIP
INDEX = (5, 6, 7, 8)        # MCP, PIP, DIP, TIP
MIDDLE = (9, 10, 11, 12)
RING = (13, 14, 15, 16)
PINKY = (17, 18, 19, 20)
FINGERS = (THUMB, INDEX, MIDDLE, RING, PINKY)
FINGER_NAMES = ("pulgar", "indice", "corazon", "anular", "menique")

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def _dist(a, b) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def _angle(a, b, c) -> float:
    """Ángulo en grados en el vértice b (180 = recto)."""
    v1 = (a.x - b.x, a.y - b.y, a.z - b.z)
    v2 = (c.x - b.x, c.y - b.y, c.z - b.z)
    n1 = math.sqrt(sum(v * v for v in v1))
    n2 = math.sqrt(sum(v * v for v in v2))
    if n1 == 0 or n2 == 0:
        return 0.0
    cos = sum(p * q for p, q in zip(v1, v2)) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


# Umbrales (ajustables tras probar con la cámara real; el HUD los muestra).
THUMB_FAR_RATIO = 1.45      # dist(punta pulgar, base meñique) / ancho de palma
THUMB_STRAIGHT_DEG = 145    # ángulo en la articulación IP del pulgar
FINGER_STRAIGHT_DEG = 150   # ángulo MCP-PIP-TIP del resto de dedos
FINGER_FAR_RATIO = 1.0      # dist(muñeca, punta) / dist(muñeca, PIP)
PINCH_RATIO = 0.35          # dist(punta pulgar, punta índice) / tamaño de palma


@dataclass
class FingerMetrics:
    angle: float      # grados, 180 = recto
    ratio: float      # criterio de distancia (ver umbrales)
    extended: bool


@dataclass
class HandAnalysis:
    gesture: str | None
    states: list[bool]
    fingers: list[FingerMetrics]
    pinch_ratio: float
    thumb_dir: str    # "arriba" | "abajo" | "lado" (solo con landmarks de imagen)


def finger_metrics(lm) -> list[FingerMetrics]:
    """Métricas de [pulgar, índice, corazón, anular, meñique] con world landmarks."""
    out = []

    # Pulgar: la punta debe estar lejos de la base del meñique (relativo al ancho
    # de la palma) y el dedo razonablemente recto.
    palm_width = _dist(lm[INDEX[0]], lm[PINKY[0]]) or 1e-6
    ratio = _dist(lm[THUMB[3]], lm[PINKY[0]]) / palm_width
    angle = _angle(lm[THUMB[1]], lm[THUMB[2]], lm[THUMB[3]])
    out.append(FingerMetrics(angle, ratio, ratio > THUMB_FAR_RATIO and angle > THUMB_STRAIGHT_DEG))

    # Resto de dedos: recto en la articulación PIP y la punta más lejos de la
    # muñeca que la PIP.
    for mcp, pip, _dip, tip in FINGERS[1:]:
        angle = _angle(lm[mcp], lm[pip], lm[tip])
        ratio = _dist(lm[WRIST], lm[tip]) / (_dist(lm[WRIST], lm[pip]) or 1e-6)
        out.append(FingerMetrics(angle, ratio,
                                 angle > FINGER_STRAIGHT_DEG and ratio > FINGER_FAR_RATIO))
    return out


def finger_states(lm) -> list[bool]:
    """Devuelve [pulgar, índice, corazón, anular, meñique] -> True si está extendido."""
    return [f.extended for f in finger_metrics(lm)]


def _thumb_points_up(lm_img) -> bool:
    """Usa landmarks de imagen (y crece hacia abajo)."""
    tip, mcp = lm_img[THUMB[3]], lm_img[THUMB[1]]
    return (mcp.y - tip.y) > 0.6 * abs(mcp.x - tip.x) and tip.y < lm_img[INDEX[0]].y


def _thumb_points_down(lm_img) -> bool:
    tip, mcp = lm_img[THUMB[3]], lm_img[THUMB[1]]
    return (tip.y - mcp.y) > 0.6 * abs(mcp.x - tip.x) and tip.y > lm_img[PINKY[0]].y


_TABLE = {
    (False, False, False, False, False): "fist",
    (True, True, True, True, True): "open_palm",
    (False, True, True, True, True): "four",
    (False, True, False, False, False): "point",
    (False, True, True, False, False): "victory",
    (False, True, True, True, False): "three",
    (False, True, False, False, True): "rock",
    (True, True, False, False, True): "spiderman",
    (True, False, False, False, True): "call",
    (True, True, False, False, False): "L",
}


def analyze(lm_world, lm_img) -> HandAnalysis:
    """Análisis completo de una mano: gesto, estados y métricas para el HUD."""
    fingers = finger_metrics(lm_world)
    s = [f.extended for f in fingers]
    _t, _i, m, r, p = s

    palm = _dist(lm_world[WRIST], lm_world[MIDDLE[0]]) or 1e-6
    pinch_ratio = _dist(lm_world[THUMB[3]], lm_world[INDEX[3]]) / palm
    pinch = pinch_ratio < PINCH_RATIO
    up, down = _thumb_points_up(lm_img), _thumb_points_down(lm_img)
    thumb_dir = "arriba" if up else "abajo" if down else "lado"

    if pinch and m and r and p:
        gesture = "ok"
    elif pinch and not m and not r and not p:
        gesture = "pinch"
    elif s == [True, False, False, False, False]:
        gesture = "thumbs_up" if up else "thumbs_down" if down else None
    else:
        gesture = _TABLE.get(tuple(s))
    return HandAnalysis(gesture, s, fingers, pinch_ratio, thumb_dir)


def classify(lm_world, lm_img) -> tuple[str | None, list[bool]]:
    """Devuelve (nombre_del_gesto | None, estados_de_dedos)."""
    a = analyze(lm_world, lm_img)
    return a.gesture, a.states
