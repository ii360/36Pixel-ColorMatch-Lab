"""Standalone desktop application entry point for 36Pixel · 多算法仿色实验室.

Fast-start architecture:
  1. If an instance is already running on port 8765, immediately open it in the browser and exit.
  2. Otherwise bind the HTTP server within <0.2s, open the browser immediately with a sleek
     loading screen, and import heavy AI libraries (PyTorch / MediaPipe / OpenCV) in a background thread.
  3. Once AI modules finish loading, seamlessly delegate all HTTP requests to ColorMatchHandler.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import socket
import tempfile
import threading
import time
import urllib.request
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

LOG_PATH = Path(tempfile.gettempdir()) / "36pixel_lut_lab.log"
logging.basicConfig(
    filename=str(LOG_PATH),
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)

_READY_EVENT = threading.Event()
_REAL_HANDLER_CLS: type[BaseHTTPRequestHandler] | None = None
_LOAD_ERROR: str | None = None

_LOADING_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>多算法仿色实验室 · 正在启动</title>
  <style>
    body {
      margin: 0; height: 100vh; background: #131314; color: #e3e3e3;
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif;
      display: flex; align-items: center; justify-content: center;
    }
    .box {
      text-align: center; padding: 36px 44px; background: #1e1f20;
      border: 1px solid rgba(255,255,255,0.08); border-radius: 22px;
      box-shadow: 0 20px 50px rgba(0,0,0,0.45); max-width: 420px;
    }
    .spinner {
      width: 36px; height: 36px; margin: 0 auto 18px;
      border: 3px solid rgba(168,199,250,0.18); border-top-color: #a8c7fa;
      border-radius: 50%; animation: spin 0.85s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    h1 { font-size: 18px; font-weight: 500; margin: 0 0 8px; }
    p { font-size: 13px; color: #9aa0a6; margin: 0; line-height: 1.6; }
  </style>
</head>
<body>
  <div class="box">
    <div class="spinner"></div>
    <h1>正在启动多算法仿色实验室…</h1>
    <p id="msg">首次加载 PyTorch 与 MediaPipe AI 引擎需要几秒钟，就绪后将自动进入工作台。</p>
  </div>
  <script>
    async function poll() {
      try {
        const r = await fetch('/__ready');
        const d = await r.json();
        if (d.ready) { window.location.reload(); return; }
        if (d.error) { document.getElementById('msg').textContent = '启动失败：' + d.error; return; }
      } catch (e) {}
      setTimeout(poll, 350);
    }
    setTimeout(poll, 300);
  </script>
</body>
</html>
""".encode("utf-8")


def _check_existing_server(host: str, port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/status", timeout=0.6) as resp:
            return resp.status == 200
    except Exception:
        return False


def _find_free_port(host: str, start_port: int = 8765, max_tries: int = 20) -> int:
    for p in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, p))
                return p
            except OSError:
                continue
    return start_port


def _load_backend_async() -> None:
    global _REAL_HANDLER_CLS, _LOAD_ERROR
    try:
        logging.info("Background loading web_app and AI engines...")
        from web_app import ColorMatchHandler

        _REAL_HANDLER_CLS = ColorMatchHandler
        logging.info("Backend ready.")
    except Exception as exc:
        _LOAD_ERROR = str(exc)
        logging.exception("Backend failed to load")
    finally:
        _READY_EVENT.set()


class FastStartHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _dispatch(self, method: str) -> None:
        if self.path == "/__ready":
            payload = json.dumps(
                {"ready": _REAL_HANDLER_CLS is not None, "error": _LOAD_ERROR},
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
            return

        if _REAL_HANDLER_CLS is None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(_LOADING_HTML)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(_LOADING_HTML)
            return

        # Delegate seamlessly to the real ColorMatchHandler
        self.__class__ = _REAL_HANDLER_CLS
        getattr(self, f"do_{method}")()

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")


def run_desktop() -> None:
    host = "127.0.0.1"
    # If already running on 8765, just pop open the browser immediately
    if _check_existing_server(host, 8765):
        logging.info("Existing instance found on 8765; opening browser.")
        webbrowser.open(f"http://{host}:8765")
        return

    port = _find_free_port(host, 8765)
    server = ThreadingHTTPServer((host, port), FastStartHandler)
    url = f"http://{host}:{port}"
    print(f"多算法仿色实验室已启动: {url}", flush=True)
    logging.info("Fast-start server listening at %s", url)

    # Start heavy AI module imports in background while opening browser immediately
    threading.Thread(target=_load_backend_async, daemon=True).start()
    threading.Timer(0.25, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    run_desktop()
