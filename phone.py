"""Usar el móvil como cámara a través del navegador, sin instalar ninguna app.

gesturedesk sirve una página por HTTPS en la red local. El móvil la abre (escaneando
un QR), captura la cámara con getUserMedia y envía cada frame como JPEG con
`fetch` POST. `PhoneCamera` imita la interfaz de `cv2.VideoCapture`
(`isOpened`, `read`, `set`, `release`), así el bucle principal no cambia.

Notas:
- Safari solo da acceso a la cámara en un contexto seguro (HTTPS), por eso se
  genera un certificado autofirmado en `certs/`. La primera vez Safari avisa y hay
  que aceptarlo ("Mostrar detalles" -> "visitar este sitio web").
- Se usa `fetch` y no WebSocket: iOS Safari no aplica la excepción del certificado
  autofirmado a las conexiones WebSocket, pero sí a las peticiones del mismo origen.
- Un token aleatorio (persistido en `certs/`) va en la URL del QR; sin él el
  servidor rechaza la página y los frames.
"""
from __future__ import annotations

import datetime as dt
import ipaddress
import secrets
import socket
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

ROOT = Path(__file__).parent
CERT_DIR = ROOT / "certs"
CERT_FILE = CERT_DIR / "phone.crt"
KEY_FILE = CERT_DIR / "phone.key"
TOKEN_FILE = CERT_DIR / "phone_token.txt"
PAGE_FILE = ROOT / "web" / "phone.html"

MAX_FRAME_BYTES = 2_000_000
STALE_SECONDS = 2.0      # sin frames durante este tiempo -> móvil desconectado
READ_TIMEOUT = 0.25      # espera máxima de un frame nuevo en read()


# --------------------------------------------------------------------------- red

def local_ip() -> str:
    """IP de la interfaz con ruta por defecto (normalmente la WiFi/Ethernet)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # UDP connect no envía paquetes: solo hace que el SO elija la interfaz.
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def _cert_covers(ip: str) -> bool:
    from cryptography import x509

    try:
        cert = x509.load_pem_x509_certificate(CERT_FILE.read_bytes())
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        expires = cert.not_valid_after_utc
    except Exception:
        return False
    still_valid = expires - dt.datetime.now(dt.timezone.utc) > dt.timedelta(days=7)
    return still_valid and ipaddress.ip_address(ip) in san.get_values_for_type(x509.IPAddress)


def ensure_cert(ip: str) -> None:
    """Crea (o renueva si cambió la IP) un certificado autofirmado para `ip`."""
    if CERT_FILE.exists() and KEY_FILE.exists() and _cert_covers(ip):
        return
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "gesturedesk")])
    ips = {ipaddress.ip_address(ip), ipaddress.ip_address("127.0.0.1")}
    san = x509.SubjectAlternativeName(
        [x509.DNSName("localhost")] + [x509.IPAddress(a) for a in sorted(ips, key=str)])
    now = dt.datetime.now(dt.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=825))  # máximo que acepta iOS
        .add_extension(san, critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(key, hashes.SHA256())
    )
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    KEY_FILE.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption()))
    CERT_FILE.write_bytes(cert.public_bytes(serialization.Encoding.PEM))


def load_token() -> str:
    if TOKEN_FILE.exists():
        token = TOKEN_FILE.read_text(encoding="utf-8").strip()
        if token:
            return token
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(9)
    TOKEN_FILE.write_text(token, encoding="utf-8")
    return token


# ------------------------------------------------------------------------ QR

def qr_matrix(text: str) -> np.ndarray:
    """Matriz booleana del QR (True = módulo oscuro), con zona de silencio."""
    img = cv2.QRCodeEncoder.create().encode(text)  # 1 px por módulo, fondo blanco
    return img < 128


def print_qr(text: str) -> None:
    """Dibuja el QR en el terminal con medios bloques (2 filas por línea)."""
    m = np.pad(qr_matrix(text), 1, constant_values=False)
    if m.shape[0] % 2:
        m = np.vstack([m, np.zeros((1, m.shape[1]), bool)])
    # Terminal oscuro: los módulos claros se pintan con bloque, los oscuros vacíos.
    chars = {(False, False): "█", (False, True): "▀", (True, False): "▄", (True, True): " "}
    lines = ["  " + "".join(chars[(bool(m[y, x]), bool(m[y + 1, x]))] for x in range(m.shape[1]))
             for y in range(0, m.shape[0], 2)]
    try:
        print("\n".join(lines))
    except UnicodeEncodeError:  # consola sin UTF-8: basta con la URL
        pass


# -------------------------------------------------------------------- servidor

class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"   # keep-alive: una conexión TLS para todos los frames
    server_version = "gesturedesk"
    timeout = 30

    def log_message(self, *args) -> None:
        pass

    def _token_ok(self, query: dict) -> bool:
        return secrets.compare_digest(query.get("t", [""])[0], self.server.camera.token)

    def _send(self, code: int, body: bytes = b"", ctype: str = "text/plain; charset=utf-8") -> None:
        self.send_response(code)
        self.send_header("Cache-Control", "no-store")
        if code != 204:
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        if url.path != "/":
            return self._send(404, b"not found")
        if not self._token_ok(parse_qs(url.query)):
            return self._send(403, "Token inválido: escanea de nuevo el QR.".encode())
        self._send(200, self.server.camera.page, "text/html; charset=utf-8")

    def do_POST(self) -> None:
        url = urlsplit(self.path)
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if not 0 < length <= MAX_FRAME_BYTES:
            self.close_connection = True
            return self._send(413, b"bad length")
        data = self.rfile.read(length)
        if url.path != "/frame":
            return self._send(404, b"not found")
        if not self._token_ok(parse_qs(url.query)):
            return self._send(403, b"bad token")
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return self._send(400, b"bad jpeg")
        self.server.camera._push(frame, self.client_address[0])
        self._send(204)


class _TLSServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # en Windows permitiría dos servidores en el mismo puerto

    def __init__(self, addr, handler, ssl_ctx: ssl.SSLContext, camera: "PhoneCamera"):
        super().__init__(addr, handler)
        self.ssl_ctx = ssl_ctx
        self.camera = camera

    def finish_request(self, request, client_address) -> None:
        # El handshake TLS se hace aquí, en el hilo de la petición, para que un
        # cliente lento (o Safari rechazando el certificado) no bloquee el accept.
        request.settimeout(10)
        try:
            tls = self.ssl_ctx.wrap_socket(request, server_side=True)
        except (ssl.SSLError, OSError):
            return
        try:
            self.RequestHandlerClass(tls, client_address, self)
        finally:
            tls.close()

    def handle_error(self, request, client_address) -> None:
        pass  # desconexiones del móvil (pantalla bloqueada, WiFi): no ensuciar la consola


# ---------------------------------------------------------------------- cámara

class PhoneCamera:
    """Fuente de vídeo con la interfaz mínima de cv2.VideoCapture."""

    def __init__(self, port: int = 8443, host: str | None = None,
                 width: int = 640, height: int = 480):
        self.width, self.height = width, height
        self.ip = host or local_ip()
        self.token = load_token()
        self.url = f"https://{self.ip}:{port}/?t={self.token}"
        self.page = PAGE_FILE.read_bytes()

        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._read_seq = 0
        self._last_frame_at = 0.0
        self._client: str | None = None
        self._announced = False
        self._server: _TLSServer | None = None

        ensure_cert(self.ip)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(CERT_FILE, KEY_FILE)
        try:
            self._server = _TLSServer(("0.0.0.0", port), _Handler, ctx, self)
        except OSError as e:
            print(f"No se pudo abrir el puerto {port} para el móvil: {e}")
            return
        threading.Thread(target=self._server.serve_forever, name="phone-server",
                         daemon=True).start()
        self._placeholder = self._make_placeholder()
        self._print_instructions()

    # --- interfaz tipo VideoCapture
    def isOpened(self) -> bool:  # noqa: N802 (mismo nombre que OpenCV)
        return self._server is not None

    def set(self, *_args) -> bool:
        return False

    def release(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._cond:
            self._cond.wait_for(lambda: self._seq != self._read_seq, timeout=READ_TIMEOUT)
            if self._seq != self._read_seq:
                self._read_seq = self._seq
                return True, self._frame
        if not self.connected:
            if self._announced:
                self._announced = False
                print("Móvil desconectado. Vuelve a abrir la página para continuar.")
            # Mientras no hay móvil se muestra el QR en la ventana de vista previa.
            return True, self._placeholder.copy()
        return False, None

    # --- estado
    @property
    def connected(self) -> bool:
        return time.monotonic() - self._last_frame_at < STALE_SECONDS

    def _push(self, frame: np.ndarray, client: str) -> None:
        with self._cond:
            self._frame = frame
            self._seq += 1
            self._last_frame_at = time.monotonic()
            self._client = client
            self._cond.notify_all()
        if not self._announced:
            self._announced = True
            h, w = frame.shape[:2]
            print(f"Móvil conectado ({client}, {w}x{h}).")

    # --- presentación
    def _print_instructions(self) -> None:
        print("\nCámara del móvil: escanea este QR con la cámara del iPhone")
        print_qr(self.url)
        print(f"  {self.url}\n")
        print("  1. La primera vez Safari avisa del certificado: 'Mostrar detalles' ->")
        print("     'visitar este sitio web'. Es el certificado que gesturedesk acaba de crear.")
        print("  2. Pulsa 'Iniciar' y permite la cámara. Mantén Safari abierto.")
        print("  El móvil y el PC tienen que estar en la misma WiFi. Si la página no carga,")
        print("  permite Python en el Firewall de Windows (redes privadas).\n")

    def _make_placeholder(self) -> np.ndarray:
        w, h = self.width, self.height
        img = np.full((h, w, 3), (24, 20, 16), np.uint8)
        m = qr_matrix(self.url)
        side = min(h - 140, w // 2)
        qr = np.where(m, 0, 255).astype(np.uint8)
        qr = cv2.resize(qr, (side, side), interpolation=cv2.INTER_NEAREST)
        x0, y0 = (w - side) // 2, 24
        img[y0:y0 + side, x0:x0 + side] = cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR)

        def center(text: str, y: int, scale: float, color=(235, 235, 235), thick=1) -> None:
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
            cv2.putText(img, text, ((w - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                        color, thick, cv2.LINE_AA)

        center("Escanea el QR con el iPhone", y0 + side + 38, 0.75, thick=2)
        center(self.url, y0 + side + 68, 0.5, (170, 200, 255))
        center("Misma WiFi - acepta el aviso del certificado - pulsa Iniciar",
               y0 + side + 96, 0.45, (160, 160, 160))
        # main.py voltea cada frame (espejo); se pre-voltea para que se lea bien.
        return cv2.flip(img, 1)
