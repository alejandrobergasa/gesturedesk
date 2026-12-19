"""Control por gestos de la mano con la webcam.

Uso:
    python main.py              # con ventana de vista previa
    python main.py --no-preview # sin ventana (Ctrl+C en la terminal para salir)
    python main.py --list-cameras            # ver qué índice tiene cada cámara
    python main.py --camera 1                # usar otra cámara (p. ej. el móvil)
    python main.py --camera http://IP:4747/video   # stream de red (MJPEG/RTSP)
    python main.py --camera phone            # móvil vía navegador (escanear QR)

Teclas (con la ventana enfocada):
    q / Esc  salir          a  armar/desarmar
    t        siempre encima  r  recargar config.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from actions import run_action
from gestures import FINGERS, HAND_CONNECTIONS, classify

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
CONFIG_PATH = ROOT / "config.json"
WINDOW = "Gestos"

# Colores BGR por dedo
FINGER_COLORS = [(0, 170, 255), (80, 220, 80), (255, 180, 0), (220, 80, 220), (80, 80, 255)]


def ensure_model() -> None:
    if MODEL_PATH.exists():
        return
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Descargando modelo de manos (~8 MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


@dataclass
class HoldState:
    """Seguimiento de cuánto tiempo se mantiene un gesto en una mano."""
    gesture: str | None = None
    since: float = 0.0
    fired_at: float = 0.0
    fired: bool = False


@dataclass
class App:
    cfg: dict
    armed: bool = False
    holds: dict = field(default_factory=dict)  # "Left"/"Right" -> HoldState
    last_fire: float = 0.0
    last_msg: str = ""
    last_msg_t: float = 0.0

    def find_binding(self, gesture: str, hand: str) -> dict | None:
        for b in self.cfg.get("bindings", []):
            if b["gesture"] == gesture and b.get("hand", "any") in ("any", hand):
                return b
        return None

    def is_toggle(self, gesture: str, hand: str) -> bool:
        t = self.cfg.get("arm_toggle")
        return bool(t) and t["gesture"] == gesture and t.get("hand", "any") in ("any", hand)

    def notify(self, msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}")
        self.last_msg, self.last_msg_t = msg, time.time()

    def update(self, hand: str, gesture: str | None, now: float) -> float:
        """Actualiza el estado de la mano; devuelve progreso 0..1 del gesto actual."""
        st = self.holds.setdefault(hand, HoldState())
        if gesture != st.gesture:
            st.gesture, st.since, st.fired = gesture, now, False
        if gesture is None:
            return 0.0

        held = now - st.since
        if self.is_toggle(gesture, hand):
            need = self.cfg["arm_toggle"].get("hold_seconds", 1.2)
            if not st.fired and held >= need:
                st.fired = True
                self.armed = not self.armed
                self.notify("ARMADO" if self.armed else "DESARMADO")
            return min(held / need, 1.0)

        binding = self.find_binding(gesture, hand)
        if binding is None or not self.armed:
            return 0.0
        need = binding.get("hold_seconds", self.cfg.get("hold_seconds", 0.6))
        repeat = binding.get("repeat_seconds")

        if not st.fired:
            cooldown = self.cfg.get("cooldown_seconds", 1.0)
            if held >= need and now - self.last_fire >= cooldown:
                self.fire(binding, hand, gesture, now)
                st.fired, st.fired_at = True, now
        elif repeat and now - st.fired_at >= repeat:
            self.fire(binding, hand, gesture, now)
            st.fired_at = now
        return min(held / need, 1.0)

    def fire(self, binding: dict, hand: str, gesture: str, now: float) -> None:
        self.last_fire = now
        try:
            desc = run_action(binding["action"])
            self.notify(f"{gesture} ({hand}) -> {desc}")
        except Exception as e:  # noqa: BLE001 - mostrar cualquier error de acción
            self.notify(f"Error en acción {gesture}: {e}")

    def forget_missing(self, present: set[str]) -> None:
        for h in list(self.holds):
            if h not in present:
                del self.holds[h]


def draw_hand(frame, lm_img, states, color_tip_on=(255, 255, 255)) -> None:
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in lm_img]
    for a, b in HAND_CONNECTIONS:
        finger = next((i for i, f in enumerate(FINGERS) if b in f), None)
        color = FINGER_COLORS[finger] if finger is not None else (200, 200, 200)
        cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(pts):
        cv2.circle(frame, (x, y), 3, (255, 255, 255), -1, cv2.LINE_AA)
    for i, f in enumerate(FINGERS):
        x, y = pts[f[3]]
        if states[i]:
            cv2.circle(frame, (x, y), 9, FINGER_COLORS[i], -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 9, color_tip_on, 1, cv2.LINE_AA)


def parse_source(value) -> int | str:
    """Índice de cámara (0, "1"), "phone" o URL de stream ("http://...", "rtsp://...")."""
    if isinstance(value, int):
        return value
    value = str(value).strip()
    return int(value) if value.isdigit() else value


def open_camera(source: int | str, width: int, height: int,
                phone_cfg: dict | None = None) -> cv2.VideoCapture:
    if source == "phone":
        from phone import PhoneCamera  # import perezoso: solo hace falta en este modo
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
    # Buffer mínimo: preferimos el frame más reciente a procesar frames viejos.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def list_cameras(max_index: int = 8) -> None:
    # Silencia los avisos de OpenCV al probar índices que no existen.
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    print("Buscando cámaras...")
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
        print("  Ninguna.")
    else:
        print('Pon el índice en "camera_index" de config.json o usa --camera N.')
    print("Para usar el móvil sin instalar apps: --camera phone")


def fit_frame(frame, width: int, height: int):
    """Escala manteniendo la proporción y rellena con negro hasta width x height."""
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


def put_text(frame, text, org, scale=0.6, color=(255, 255, 255), thick=1) -> None:
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def main() -> int:
    parser = argparse.ArgumentParser(description="Control por gestos con la webcam")
    parser.add_argument("--no-preview", action="store_true", help="no mostrar ventana")
    parser.add_argument("--camera", metavar="N|URL",
                        help="índice de cámara o URL de stream (sobrescribe camera_index)")
    parser.add_argument("--list-cameras", action="store_true",
                        help="listar las cámaras disponibles y salir")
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
        print(f"No se pudo abrir la cámara {source!r}. "
              "Prueba --list-cameras u otro camera_index en config.json.")
        landmarker.close()
        return 1

    preview = not args.no_preview
    on_top = cfg.get("always_on_top", True)
    if preview:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, cfg.get("width", 640), cfg.get("height", 480))
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1 if on_top else 0)

    toggle = cfg.get("arm_toggle", {}).get("gesture", "?")
    app.notify(f"Listo. {'ARMADO' if app.armed else 'DESARMADO'} - "
               f"mantén '{toggle}' para armar/desarmar.")

    t0 = time.monotonic()
    last_ts = -1
    fps, fps_t, fps_n = 0.0, time.monotonic(), 0
    lost_since = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                lost_since = lost_since or time.monotonic()
                if is_stream and time.monotonic() - lost_since > 2.0:
                    print("Stream perdido, reconectando...")
                    cap.release()
                    cap = open_camera(source, width, height, cfg.get("phone"))
                    lost_since = time.monotonic()
                else:
                    time.sleep(0.05)
                continue
            if lost_since and is_stream:
                print("Stream recuperado.")
            lost_since = 0.0
            frame = fit_frame(frame, width, height)
            frame = cv2.flip(frame, 1)  # espejo: MediaPipe espera imagen tipo selfie
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            ts = int((time.monotonic() - t0) * 1000)
            if ts <= last_ts:
                ts = last_ts + 1
            last_ts = ts
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)

            now = time.monotonic()
            present = set()
            hud = []
            for lm_img, lm_world, handed in zip(result.hand_landmarks,
                                                result.hand_world_landmarks,
                                                result.handedness):
                hand = handed[0].category_name  # "Left" / "Right"
                if hand in present:  # dos manos con la misma etiqueta: ignora la segunda
                    continue
                present.add(hand)
                gesture, states = classify(lm_world, lm_img)
                progress = app.update(hand, gesture, now)
                hud.append((hand, gesture, states, progress, lm_img))
                if preview:
                    draw_hand(frame, lm_img, states)
            app.forget_missing(present)

            fps_n += 1
            if now - fps_t >= 0.5:
                fps, fps_t, fps_n = fps_n / (now - fps_t), now, 0

            if preview:
                h, w = frame.shape[:2]
                status_col = (60, 200, 60) if app.armed else (60, 60, 220)
                cv2.rectangle(frame, (0, 0), (w, 30), (30, 30, 30), -1)
                cv2.circle(frame, (15, 15), 7, status_col, -1)
                put_text(frame, "ARMADO" if app.armed else "DESARMADO", (28, 21), 0.55, status_col, 2)
                put_text(frame, f"{fps:4.1f} fps", (w - 95, 21), 0.55)

                for hand, gesture, states, progress, lm_img in hud:
                    wx = int(lm_img[0].x * w)
                    wy = min(int(lm_img[0].y * h) + 30, h - 25)
                    fingers = "".join("1" if s else "0" for s in states)
                    label = f"{'Der' if hand == 'Right' else 'Izq'}: {gesture or '-'} [{fingers}]"
                    put_text(frame, label, (max(wx - 80, 5), wy), 0.55)
                    if progress > 0:
                        x0, y0 = max(wx - 80, 5), wy + 8
                        cv2.rectangle(frame, (x0, y0), (x0 + 120, y0 + 7), (80, 80, 80), -1)
                        cv2.rectangle(frame, (x0, y0), (x0 + int(120 * progress), y0 + 7),
                                      (0, 220, 255) if progress < 1 else (60, 220, 60), -1)

                if app.last_msg and time.time() - app.last_msg_t < 2.5:
                    put_text(frame, app.last_msg, (10, h - 12), 0.6, (0, 255, 255), 2)

                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("a"):
                    app.armed = not app.armed
                    app.notify("ARMADO" if app.armed else "DESARMADO")
                elif key == ord("t"):
                    on_top = not on_top
                    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1 if on_top else 0)
                elif key == ord("r"):
                    try:
                        app.cfg = load_config()
                        app.notify("config.json recargado")
                    except Exception as e:  # noqa: BLE001
                        app.notify(f"Error en config.json: {e}")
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
