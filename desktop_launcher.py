"""Standalone desktop application entry point for 36Pixel的多算法仿色实验室.

Packaged via PyInstaller into macOS .app and Windows .exe.
Starts the local HTTP server on an available port and automatically opens the UI in the default browser.
"""

from __future__ import annotations

import multiprocessing
import sys

from web_app import ColorMatchHandler, _find_available_port
from http.server import ThreadingHTTPServer
import threading
import webbrowser


def run_desktop() -> None:
    host = "127.0.0.1"
    port = _find_available_port(host, 8765)
    server = ThreadingHTTPServer((host, port), ColorMatchHandler)
    url = f"http://{host}:{port}"
    print(f"36Pixel的多算法仿色实验室已启动: {url}", flush=True)
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    run_desktop()
