"""Loopback-only HTTP server for the FaceID visualization.

Run from the project root:
    python -B HTML/server.py --no-browser
"""
from __future__ import annotations

import argparse
import errno
import json
import os
from pathlib import Path
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
from urllib.request import ProxyHandler, build_opener
import webbrowser

WEB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_DIR.parent
if str(WEB_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_DIR))

from dashboard import Dashboard, RequestError

MAX_BODY_BYTES = 64 * 1024
PHOTO_BODY_BYTES = 12 * 1024 * 1024
PHOTO_BODY_LIMITS = {
    "/api/photo/enroll": PHOTO_BODY_BYTES,
    "/api/photo/identify": PHOTO_BODY_BYTES,
    "/api/photo/liveness/start": 16 * 1024,
    "/api/photo/liveness/frames": PHOTO_BODY_BYTES,
}
DEFAULT_PORT = 8765

STATIC_ROUTES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/css/style.css": ("css/style.css", "text/css; charset=utf-8"),
    "/js/app.js": ("js/app.js", "text/javascript; charset=utf-8"),
    "/js/photo.js": ("js/photo.js", "text/javascript; charset=utf-8"),
    "/js/face.js": ("js/face.js", "text/javascript; charset=utf-8"),
    "/js/snapshot.js": ("js/snapshot.js", "text/javascript; charset=utf-8"),
    "/assets/logo.svg": ("assets/logo.svg", "image/svg+xml"),
}

CSP = (
    "default-src 'self'; script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
    "media-src 'self' blob:; connect-src 'self'; font-src 'self'; object-src 'none'; "
    "base-uri 'self'; frame-ancestors 'none'; form-action 'self'"
)


class FaceIDHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows SO_REUSEADDR may allow two processes to bind one port.
    allow_reuse_address = os.name != "nt"

    def __init__(self, address: tuple[str, int], dashboard: Dashboard | None = None) -> None:
        self.dashboard = dashboard if dashboard is not None else Dashboard()
        super().__init__(address, FaceIDHandler)


class FaceIDHandler(BaseHTTPRequestHandler):
    server_version = "FaceIDLocal/1.0"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    @property
    def app(self) -> Dashboard:
        return self.server.dashboard  # type: ignore[attr-defined]

    def _security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")

    def _send_bytes(self, status: int, body: bytes, content_type: str, *, csp: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        self._security_headers()
        if csp:
            self.send_header("Content-Security-Policy", CSP)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, status: int, payload: object) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _send_text(self, status: int, message: str) -> None:
        self._send_bytes(status, message.encode("utf-8"), "text/plain; charset=utf-8")

    def _serve_static(self, path: str) -> None:
        route = STATIC_ROUTES.get(path)
        if route is None:
            self._send_text(404, "未找到资源")
            return
        filename, content_type = route
        target = (WEB_DIR / filename).resolve()
        try:
            target.relative_to(WEB_DIR.resolve())
            if not target.is_file():
                raise FileNotFoundError(filename)
            body = target.read_bytes()
        except (OSError, ValueError):
            self._send_text(404, "资源尚未生成")
            return
        self._send_bytes(200, body, content_type, csp=(content_type.startswith("text/html")))

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        parsed = urlsplit(self.path)
        if parsed.path.startswith("/api/"):
            params = {
                key: values[-1] if values else ""
                for key, values in parse_qs(parsed.query, keep_blank_values=True).items()
            }
            try:
                self._send_json(200, self.app.get(parsed.path, params))
            except RequestError as exc:
                self._send_json(exc.status, {"ok": False, "error": exc.message})
            except Exception:
                traceback.print_exc()
                self._send_json(500, {"ok": False, "error": "本地服务内部错误，请查看启动窗口。"})
            return
        self._serve_static(parsed.path)

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        parsed = urlsplit(self.path)
        if not parsed.path.startswith("/api/"):
            self._send_text(405, "该地址不接受 POST 请求")
            return
        if not self._origin_allowed():
            self.close_connection = True
            self._send_json(403, {"ok": False, "error": "仅接受来自本机页面的请求"})
            return
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            self.close_connection = True
            self._send_json(411, {"ok": False, "error": "缺少 Content-Length"})
            return
        try:
            length = int(raw_length)
        except ValueError:
            self.close_connection = True
            self._send_json(400, {"ok": False, "error": "Content-Length 无效"})
            return
        body_limit = PHOTO_BODY_LIMITS.get(parsed.path, MAX_BODY_BYTES)
        if length < 0 or length > body_limit:
            self.close_connection = True
            self._send_json(413, {"ok": False, "error": "请求体过大或长度无效"})
            return
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            self.close_connection = True
            self._send_json(415, {"ok": False, "error": "Content-Type 必须是 application/json"})
            return
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"ok": False, "error": "请求体不是有效的 UTF-8 JSON"})
            return
        try:
            self._send_json(200, self.app.post(parsed.path, body))
        except RequestError as exc:
            self._send_json(exc.status, {"ok": False, "error": exc.message})
        except Exception:
            traceback.print_exc()
            self._send_json(500, {"ok": False, "error": "本地服务内部错误，请查看启动窗口。"})

    def _origin_allowed(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        parsed = urlsplit(origin)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"127.0.0.1", "localhost"}:
            return False
        try:
            port = parsed.port
        except ValueError:
            return False
        return port == self.server.server_address[1]

    def log_message(self, format: str, *args: object) -> None:
        # Keep logs to method/path/status only; never log request bodies or vectors.
        print(f"[FaceID] {self.log_date_time_string()} {format % args}")


def make_server(port: int = DEFAULT_PORT, *, dashboard: Dashboard | None = None) -> FaceIDHTTPServer:
    """Create a loopback HTTP server bound to an explicit port (0 picks a free one)."""
    if not isinstance(port, int) or not 0 <= port <= 65535:
        raise ValueError("port 必须在 0 到 65535 之间")
    return FaceIDHTTPServer(("127.0.0.1", port), dashboard=dashboard)


def _existing_service_url(port: int) -> str | None:
    """Return the URL when this FaceID server is already running on port."""
    if not port:
        return None
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/api/health", timeout=0.65) as response:
            if response.status != 200:
                return None
            data = json.loads(response.read(8192).decode("utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if data.get("ok") is True and data.get("service") == "FaceID local API":
        return f"http://127.0.0.1:{port}/"
    return None


def _bind_with_fallback(start_port: int, tries: int) -> FaceIDHTTPServer:
    dashboard = Dashboard()
    last_error: OSError | None = None
    attempts = 1 if start_port == 0 else max(1, tries)
    for offset in range(attempts):
        candidate = start_port if start_port == 0 else start_port + offset
        if candidate > 65535:
            break
        try:
            return make_server(candidate, dashboard=dashboard)
        except OSError as exc:
            last_error = exc
            if exc.errno not in {errno.EADDRINUSE, 10048, errno.EACCES, 13}:
                raise
    raise RuntimeError(
        f"无法在端口 {start_port} 起的 {attempts} 个端口启动本地服务"
    ) from last_error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FaceID 本地可视化网站")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="起始端口，默认 8765；0 表示自动分配")
    parser.add_argument("--tries", type=int, default=12, help="端口被占用时最多尝试的连续端口数")
    parser.add_argument("--no-browser", action="store_true", help="只启动服务，不自动打开浏览器")
    args = parser.parse_args(argv)

    existing_url = _existing_service_url(args.port)
    if existing_url is not None:
        print("FaceID 本地可视化网站已经在运行，无需重复启动。")
        print(f"打开地址：{existing_url}")
        print("如果浏览器没有弹出，请手动复制上面的地址到浏览器打开。")
        if not args.no_browser:
            try:
                webbrowser.open(existing_url)
            except Exception:
                pass
        return 0

    try:
        httpd = _bind_with_fallback(args.port, args.tries)
    except Exception as exc:
        print(f"启动失败：{exc}", file=sys.stderr)
        return 1
    host, port = httpd.server_address[:2]
    url = f"http://{host}:{port}/"
    print("FaceID 本地可视化网站已启动")
    print(f"打开地址：{url}")
    print("如果浏览器没有自动出现，请手动复制上面的地址到浏览器打开。")
    print("数据说明：实时演示使用合成 Embedding；历史 LFW / CKKS 结果单列。")
    print("保留此窗口，按 Ctrl+C 停止网站。")
    if not args.no_browser:
        threading.Timer(0.35, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n正在停止 FaceID 本地服务…")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
