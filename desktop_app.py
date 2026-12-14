"""Standalone Desktop App Launcher for AETHER-GNC (starts FastAPI + opens native app window)."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser

import uvicorn


def _start_server() -> None:
    uvicorn.run("backend.api_server:app", host="127.0.0.1", port=8000, log_level="warning")


def _wait_for_server(url: str = "http://127.0.0.1:8000/api/health", timeout: float = 10.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.2)


def main() -> None:
    t = threading.Thread(target=_start_server, daemon=True)
    t.start()
    _wait_for_server()

    try:
        import webview  # type: ignore

        webview.create_window("AETHER-GNC | Mission Control & 6-DOF Simulator", "http://127.0.0.1:8000", width=1440, height=900)
        webview.start()
    except ImportError:
        # Native-window fallback using Edge/Chrome app mode (no address bar or browser tabs)
        for browser in ["msedge", "chrome"]:
            try:
                subprocess.Popen([browser, "--app=http://127.0.0.1:8000", "--window-size=1440,900"])
                break
            except FileNotFoundError:
                continue
        else:
            webbrowser.open("http://127.0.0.1:8000")

        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            sys.exit(0)


if __name__ == "__main__":
    main()
