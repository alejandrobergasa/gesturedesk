# AGENTS.md — gesturedesk

Contexto para agentes de IA (Claude Code, Codex, etc.) que continúen este proyecto.

## Qué es

**gesturedesk**: app de escritorio en Python que usa la webcam para detectar las manos en tiempo
real (21 landmarks por mano, cada dedo) y convierte gestos en comandos del sistema mientras el
usuario trabaja: volumen, cambiar de pestaña, multimedia, capturas, atajos, comandos, URLs.

- Objetivo del usuario: herramienta útil para su día a día **y pieza de portfolio en GitHub**.
  Prioriza calidad visible: README cuidado, GIF de demo, código limpio.
- El usuario habla **español**; responde en español.
- Plataforma principal: **Windows 10** (se usan `os.startfile`, `cv2.CAP_DSHOW`).

## Stack y por qué

- Python 3.11 (venv en `.venv`), **MediaPipe Tasks API** (`HandLandmarker`, modo VIDEO),
  OpenCV (captura + dibujo), pynput (teclado).
- Se descartó C++/Rust: el trabajo pesado ya corre en C++ dentro de MediaPipe/OpenCV; Python solo
  es pegamento (<1 ms/frame). Rust no tiene bindings maduros de MediaPipe.
- **mediapipe 1.5.0 ya no trae `mp.solutions`** (API legacy eliminada). Usar
  `mediapipe.tasks.python.vision.HandLandmarker`; las conexiones de la mano están definidas a mano
  en `gestures.HAND_CONNECTIONS`.
- El modelo `models/hand_landmarker.task` (~8 MB) se descarga solo en el primer arranque
  (`main.ensure_model`) y está en `.gitignore`.

## Estructura

| Archivo | Rol |
|---|---|
| `main.py` | Bucle cámara → detección → `App.update` (armado, sostener, cooldown, repetición) → HUD |
| `gestures.py` | `analyze()` → `HandAnalysis` (gesto, estados, métricas por dedo, pinza, pulgar); umbrales como constantes `THUMB_FAR_RATIO`… ; `finger_states()` (dedos extendidos con world landmarks 3D: ángulo en PIP + distancia a muñeca; pulgar relativo al ancho de palma) y `classify()` → nombre de gesto |
| `actions.py` | `run_action()`: tipos `key`, `hotkey`, `type`, `command`, `open`, `print` (pynput) |
| `config.json` | Cámara, tiempos, gesto de armado y `bindings` gesto+mano → acción |
| `hud.py` | Interfaz: vídeo anotado + panel lateral (`render()`), `HoldInfo`/`HandView`/`Stats`. Fuentes Hershey = solo ASCII (`_ascii` quita tildes) |
| `phone.py` + `web/phone.html` | Móvil como cámara vía navegador: servidor HTTPS (stdlib, cert autofirmado en `certs/`, token en URL), `PhoneCamera` imita `cv2.VideoCapture` |
| `tests/test_app.py` | Máquina de estados de `App.update` (usa acciones `print`, tiempos base 1000 porque `last_fire` arranca en 0) |
| `tests/test_gestures.py` | Tests de `classify()` con manos sintéticas 3D (`make_hand('01100', rotate_deg=…, pinch=…)`). `python -m pytest` |

## Decisiones de diseño (no romper)

- **Uso mientras se trabaja → evitar falsos positivos**: arranca DESARMADO; gesto `rock` sostenido
  1,2 s arma/desarma; cada gesto debe sostenerse `hold_seconds` (0,6 s) antes de disparar; cooldown
  global; `repeat_seconds` opcional para acciones continuas (volumen).
- La imagen se voltea (espejo) **antes** de detectar: MediaPipe asume imagen tipo selfie, así la
  etiqueta Left/Right corresponde a la mano real del usuario.
- Bindings por mano: derecha/izquierda hacen acciones opuestas (vol+/vol−, pestaña sig./ant.).
- **La interfaz debe mostrar todo lo que se detecta en tiempo real** (petición del usuario): panel
  con métricas por dedo vs umbral, estado de disparo de cada mano y eventos. `App.update` devuelve
  `HoldInfo` (none/unbound/disarmed/toggle/holding/cooldown/fired/repeating).
- Teclas de la ventana: `q`/Esc salir, `a` armar, `t` siempre encima, `r` recargar config,
  `i` índices de landmarks, `p` panel.
  `--no-preview` para modo sin ventana.
- Fuente de vídeo: `camera_index` (config) o `--camera` acepta índice (DirectShow en Windows) o URL
  (`CAP_FFMPEG`, buffer 1, reconexión tras 2 s sin frames). Todo frame se redimensiona a
  `width`×`height` con letterbox (`fit_frame`, sin deformar). `--list-cameras` prueba índices 0–7.
- **Móvil como cámara** (`--camera phone` o `"camera_index": "phone"`): QR en terminal y en la
  ventana mientras no hay móvil (el placeholder se pre-voltea porque main hace espejo). La página
  envía JPEG sin espejo por **`fetch` POST, no WebSocket** (iOS Safari no aplica la excepción del
  cert autofirmado a WS). Keep-alive HTTP/1.1; handshake TLS en el hilo de la petición. Cert se
  regenera si cambia la IP. Sin frames 2 s → "desconectado" y vuelve el placeholder.
  Verificado con cliente Python y con la página real en Edge headless + cámara falsa (~28 fps);
  **aún no probado con el iPhone real**.

## Flujo de git (delegado al agente)

El usuario delega commits, ramas y PRs al agente. Una rama por cambio (`feat/…`, `fix/…`,
`docs/…`), mensajes estilo conventional commits en español, PR con `gh pr create`, merge squash
cuando esté verificado (`gh pr merge --squash --delete-branch`) y volver a `main` actualizado.
Nunca commitear `certs/`, `models/`, `.venv/`. Preguntar antes de force-push a `main` o reescribir
historia.

## Ejecutar

```
.venv\Scripts\python main.py
```

Si el venv no existe o se movió la carpeta: `py -3.11 -m venv .venv` y
`.venv\Scripts\python -m pip install -r requirements.txt`.

## Estado (2026-12-19)

- Prototipo completo y verificado **sin cámara** (modelo carga, detector corre, teclas del config
  válidas). **Aún no probado con la webcam real del usuario**: los umbrales de `finger_states`
  (1.45, 145°, 150°, pinch 0.35) pueden necesitar ajuste. La etiqueta `[01100]` del HUD muestra
  qué dedos cree ver.
- Publicado en GitHub (público): `git@github.com:alejandrobergasa/gesturedesk.git`.
- La carpeta se llamaba `camera-effects`; se renombra a `gesturedesk`.

## Pendiente / ideas

- [ ] Decidir idioma del repo (README y comentarios en inglés recomendado para portfolio).
- [ ] Probar con cámara real y ajustar umbrales.
- [ ] Probar `--camera phone` con el iPhone real (aviso de cert en Safari, latencia, espejo L/R).
- [ ] Opcional: modo en que el móvil ejecuta MediaPipe JS y envía solo landmarks.
- [x] Primer commit y publicar en GitHub.
- [ ] GIF de demo para el README.
- [ ] Gestos continuos: volumen proporcional a la distancia pulgar-índice (pinch), scroll moviendo la mano.
- [ ] Gestos dinámicos (swipe izquierda/derecha para cambiar pestaña).
- [ ] Icono en bandeja del sistema (pystray) para ejecutar en segundo plano sin ventana.
- [x] Tests unitarios de `classify()` con manos sintéticas (20 tests, pytest en `requirements-dev.txt`).
- [ ] Añadir a los tests landmarks grabados con la cámara real (fixtures JSON).
