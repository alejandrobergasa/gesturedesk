# gesturedesk

Control por gestos con la webcam.

Controla el ordenador con gestos de la mano mientras trabajas: volumen, pestañas, música, capturas...
Detección en tiempo real con MediaPipe (21 puntos por mano) y OpenCV.

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

El modelo de manos se descarga solo la primera vez.

## Uso

Arranca **desarmado** (no ejecuta nada). Mantén el gesto 🤘 (`rock`) ~1 s para armar/desarmar.
Un gesto tiene que sostenerse ~0,6 s para dispararse (barra de progreso en pantalla).

| Gesto | Mano derecha | Mano izquierda |
|---|---|---|
| ☝️ `point` (mantener) | Subir volumen | Bajar volumen |
| 🤙 `call` | Silenciar | Silenciar |
| ✌️ `victory` | Pestaña siguiente | Pestaña anterior |
| 👍 `thumbs_up` | Play/Pausa | Play/Pausa |
| 3 dedos `three` | Siguiente canción | Anterior canción |
| 👌 `ok` | Captura (Win+Shift+S) | ídem |
| 👎 `thumbs_down` | Mostrar escritorio | ídem |

### Panel de diagnóstico

La ventana muestra en tiempo real todo lo que se detecta:

- **Vídeo anotado**: esqueleto de cada mano coloreado por dedo, caja con la mano y el gesto,
  línea de pinza pulgar-índice y, con `i`, el número de cada uno de los 21 landmarks.
- **Panel lateral**: armado/desarmado, fps y latencia de detección; por cada mano, confianza,
  gesto, acción que dispararía (o por qué no: desarmado, sin acción, cooldown), progreso de
  sostener y las **métricas de cada dedo** (ángulo y distancia) frente a su umbral; pinza y
  dirección del pulgar; registro de eventos.

Teclas en la ventana: `q` salir · `a` armar · `t` siempre encima · `r` recargar config ·
`i` números de landmarks · `p` mostrar/ocultar panel.
`python main.py --no-preview` lo ejecuta sin ventana.

## Usar el móvil como cámara (sin instalar apps)

```bash
python main.py --camera phone
```

gesturedesk muestra un **código QR** en el terminal y en la ventana. Escanéalo con la cámara del
iPhone (o Android): se abre una página en el navegador que envía la cámara del móvil al PC por la
red local.

1. Móvil y PC en la misma WiFi.
2. La primera vez el navegador avisa del certificado (es uno autofirmado que gesturedesk genera
   en `certs/`): en Safari, *Mostrar detalles → visitar este sitio web*.
3. Pulsa **Iniciar** y permite la cámara. Mantén la página abierta; la pantalla no se bloquea sola.

Si la página no carga, permite Python en el Firewall de Windows (redes privadas). Si el PC tiene
varias redes (VPN, máquinas virtuales) y la IP del QR no es la buena, fíjala en `config.json`:
`"phone": { "port": 8443, "host": "192.168.1.50" }`.

<details><summary>Cómo funciona</summary>

La página usa `getUserMedia`, dibuja cada frame en un canvas y lo envía como JPEG con `fetch`
(hasta 30 fps, máx. 2 peticiones en vuelo). El servidor (`phone.py`, solo librería estándar +
`cryptography` para el certificado) decodifica el frame y lo entrega al bucle principal con la
misma interfaz que `cv2.VideoCapture`. Un token aleatorio en la URL del QR impide que otros
equipos de la red envíen frames. Se usa `fetch` y no WebSocket porque iOS Safari no aplica la
excepción del certificado autofirmado a los WebSocket.
</details>

## Elegir cámara

```bash
python main.py --list-cameras            # muestra el índice de cada cámara
python main.py --camera 1                # usa la cámara 1
python main.py --camera http://192.168.1.50:4747/video   # stream de red MJPEG/RTSP
```

Para dejarlo fijo, pon el índice, `"phone"` o la URL en `camera_index` de `config.json`.
Si usas una app de webcam en el móvil, desactiva su modo espejo: gesturedesk ya voltea la imagen
(si el HUD dice `Left` al levantar la mano derecha, está volteada dos veces).

## Configuración

Todo está en `config.json`. Cada binding admite un `label` opcional (el texto que se ve en el
panel). Tipos de acción: `key`, `hotkey`, `type`, `command`, `open`.
Gestos disponibles: `fist`, `open_palm`, `point`, `victory`, `three`, `four`, `rock`,
`spiderman`, `call`, `L`, `thumbs_up`, `thumbs_down`, `pinch`, `ok`.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Los tests construyen manos sintéticas en 3D (cada dedo extendido o doblado, con rotaciones)
y comprueban que `classify()` reconoce cada gesto sin necesidad de cámara.
