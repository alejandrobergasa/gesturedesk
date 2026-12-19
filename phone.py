"""Use your phone as the camera through its browser, without installing any app.

gesturedesk serves a page over HTTPS on the local network. The phone opens it
(by scanning a QR code), captures the camera with getUserMedia and sends each
frame as a JPEG with `fetch` POST. `PhoneCamera` mimics the `cv2.VideoCapture`
interface (`isOpened`, `read`, `set`, `release`), so the main loop is unchanged.

Notes:
- Safari only grants camera access in a secure context (HTTPS), so a
  self-signed certificate is generated in `certs/`. The first time Safari shows
  a warning that has to be accepted ("Show Details" -> "visit this website").
- `fetch` is used instead of WebSocket: iOS Safari does not apply the
  self-signed certificate exception to WebSocket connections, but it does to
  same-origin requests.
- A random token (persisted in `certs/`) is part of the QR URL; without it the
  server rejects both the page and the frames.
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
STALE_SECONDS = 2.0      # no frames for this long -> phone disconnected
READ_TIMEOUT = 0.25      # max wait for a new frame in read()


# --------------------------------------------------------------------- network

def local_ip() -> str:
    """IP of the interface with the default route (usually Wi-Fi/Ethernet)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # A UDP connect sends no packets: it only makes the OS pick the interface.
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
    """Create (or renew, if the IP changed) a self-signed certificate for `ip`."""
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
        .not_valid_after(now + dt.timedelta(days=825))  # the maximum iOS accepts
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


# -------------------------------------------------------------------------- QR

def qr_matrix(text: str) -> np.ndarray:
    """Boolean QR matrix (True = dark module), including the quiet zone."""
    img = cv2.QRCodeEncoder.create().encode(text)  # 1 px per module, white background
    return img < 128


def print_qr(text: str) -> None:
    """Draw the QR code in the terminal with half blocks (2 rows per line)."""
    m = np.pad(qr_matrix(text), 1, constant_values=False)
    if m.shape[0] % 2:
        m = np.vstack([m, np.zeros((1, m.shape[1]), bool)])
    # Dark terminal: light modules are drawn as blocks, dark ones left empty.
    chars = {(False, False): "█", (False, True): "▀", (True, False): "▄", (True, True): " "}
    lines = ["  " + "".join(chars[(bool(m[y, x]), bool(m[y + 1, x]))] for x in range(m.shape[1]))
             for y in range(0, m.shape[0], 2)]
    try:
        print("\n".join(lines))
    except UnicodeEncodeError:  # console without UTF-8: the URL is enough
        pass


# ---------------------------------------------------------------------- server

class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"   # keep-alive: one TLS connection for every frame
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
            return self._send(403, b"Invalid token: scan the QR code again.")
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
    allow_reuse_address = False  # on Windows it would allow two servers on the same port

    def __init__(self, addr, handler, ssl_ctx: ssl.SSLContext, camera: "PhoneCamera"):
        super().__init__(addr, handler)
        self.ssl_ctx = ssl_ctx
        self.camera = camera

    def finish_request(self, request, client_address) -> None:
        # The TLS handshake happens here, on the request's thread, so a slow client
        # (or Safari rejecting the certificate) does not block accept().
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
        pass  # phone disconnects (screen locked, Wi-Fi): keep the console clean


# ---------------------------------------------------------------------- camera

class PhoneCamera:
    """Video source with the minimal cv2.VideoCapture interface."""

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
            print(f"Could not open port {port} for the phone: {e}")
            return
        threading.Thread(target=self._server.serve_forever, name="phone-server",
                         daemon=True).start()
        self._placeholder = self._make_placeholder()
        self._print_instructions()

    # --- VideoCapture-like interface
    def isOpened(self) -> bool:  # noqa: N802 (same name as OpenCV)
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
                print("Phone disconnected. Open the page again to continue.")
            # While no phone is connected the preview window shows the QR code.
            return True, self._placeholder.copy()
        return False, None

    # --- state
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
            print(f"Phone connected ({client}, {w}x{h}).")

    # --- presentation
    def _print_instructions(self) -> None:
        print("\nPhone camera: scan this QR code with your phone's camera")
        print_qr(self.url)
        print(f"  {self.url}\n")
        print("  1. The first time, the browser warns about the certificate. In Safari:")
        print("     'Show Details' -> 'visit this website'. gesturedesk just created it.")
        print("  2. Tap 'Start' and allow the camera. Keep the page open.")
        print("  Phone and PC must be on the same Wi-Fi. If the page does not load,")
        print("  allow Python through Windows Firewall (private networks).\n")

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

        center("Scan the QR code with your phone", y0 + side + 38, 0.75, thick=2)
        center(self.url, y0 + side + 68, 0.5, (170, 200, 255))
        center("Same Wi-Fi - accept the certificate warning - tap Start",
               y0 + side + 96, 0.45, (160, 160, 160))
        # main.py mirrors every frame; pre-flip so the text reads correctly.
        return cv2.flip(img, 1)
