# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Headless Chrome over CDP for the browser tests of shared packages (plain static server, no foreign requests)."""

from __future__ import annotations

import base64
import contextlib
import functools
import json
import os
import subprocess
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator
from urllib.request import urlopen

import cv2
import numpy as np

CHROME = Path(os.environ.get("PROGRAMFILES", "")) / "Google/Chrome/Application/chrome.exe"


class _Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}

    def log_message(self, *_args: Any) -> None:
        pass

    def do_GET(self) -> None:
        """Byte ranges like every web host: Potree reads its octree in parts (http.server alone ignores them)."""
        path = Path(self.translate_path(self.path))
        header = self.headers.get("Range", "")
        if not header.startswith("bytes=") or not path.is_file():
            super().do_GET()
            return
        first, last = header.removeprefix("bytes=").split("-")
        size = path.stat().st_size
        end = min(int(last or size - 1), size - 1)
        with open(path, "rb") as handle:
            handle.seek(int(first))
            data = handle.read(end - int(first) + 1)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Content-Range", f"bytes {first}-{end}/{size}")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


_TRANSIENT_CDP_ERRORS = frozenset({
    "Inspected target navigated or closed",
    "Execution context was destroyed",
    "Cannot find context with specified id",
})


class Page:
    def __init__(self, socket: Any, origin: str) -> None:
        self.socket, self.origin, self.number = socket, origin, 0
        self.requests: list[str] = []
        self.errors: list[str] = []

    def send(self, method: str, **params: Any) -> dict[str, Any]:
        self.number += 1
        self.socket.send(json.dumps({"id": self.number, "method": method, "params": params}))
        while True:
            event = json.loads(self.socket.recv(timeout=90))
            if event.get("method") == "Network.requestWillBeSent":
                self.requests.append(event["params"]["request"]["url"])
            if event.get("method") == "Runtime.exceptionThrown":
                self.errors.append(json.dumps(event["params"]["exceptionDetails"])[:600])
            if event.get("id") == self.number:
                assert "error" not in event, event
                return event["result"]

    def open(self, path: str, width: int, height: int, *, phone: bool = False, media: dict[str, str] | None = None) -> None:
        for domain in ("Page", "Runtime", "Network"):
            self.send(f"{domain}.enable")
        self.send("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=2 if phone else 1, mobile=phone)
        self.send("Emulation.setTouchEmulationEnabled", enabled=phone, maxTouchPoints=2 if phone else 1)
        self.send("Emulation.setEmulatedMedia", features=[{"name": name, "value": value} for name, value in (media or {}).items()])
        self.send("Page.navigate", url=f"{self.origin}/{path}")

    def js(self, expression: str) -> Any:
        result = self.send("Runtime.evaluate", expression=expression, awaitPromise=True, returnByValue=True)
        assert "exceptionDetails" not in result, result
        return result["result"].get("value")

    def wait(self, expression: str, timeout: float = 90) -> None:
        end = time.monotonic() + timeout
        while True:
            try:
                if self.js(f"Boolean({expression})"):
                    return
            except AssertionError as error:
                detail = error.args[0] if error.args else None
                err = detail.get("error", detail) if isinstance(detail, dict) else None
                message = err.get("message", "") if isinstance(err, dict) else ""
                if message.rstrip(".") not in _TRANSIENT_CDP_ERRORS:
                    raise
            assert time.monotonic() < end, f"timeout: {expression}; {self.errors}"
            time.sleep(0.1)

    def screenshot(self, path: Path | None = None) -> np.ndarray:
        data = base64.b64decode(self.send("Page.captureScreenshot", format="png")["data"])
        if path is not None:
            path.write_bytes(data)
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

    def mouse(self, *points: tuple[float, float]) -> None:
        """Press at the first point, move along the others, release."""
        x, y = points[0]
        self.send("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
        self.send("Input.dispatchMouseEvent", type="mousePressed", x=x, y=y, button="left", clickCount=1)
        for x, y in points[1:]:
            self.send("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y, button="left", buttons=1)
        self.send("Input.dispatchMouseEvent", type="mouseReleased", x=x, y=y, button="left", clickCount=1)

    def touch(self, *steps: list[tuple[float, float]]) -> None:
        """One touch gesture; every step lists the positions of all fingers."""
        for index, step in enumerate(steps):
            self.send("Input.dispatchTouchEvent", type="touchMove" if index else "touchStart",
                      touchPoints=[{"x": x, "y": y, "id": finger} for finger, (x, y) in enumerate(step)])
        self.send("Input.dispatchTouchEvent", type="touchEnd", touchPoints=[])

    def key(self, name: str) -> None:
        self.send("Input.dispatchKeyEvent", type="keyDown", key=name)
        self.send("Input.dispatchKeyEvent", type="keyUp", key=name)

    def centre(self, selector: str) -> tuple[float, float]:
        return tuple(self.js(f"(() => {{ const b = document.querySelector({json.dumps(selector)}).getBoundingClientRect(); return [b.x + b.width / 2, b.y + b.height / 2]; }})()"))

    def tap(self, selector: str) -> None:
        self.touch([self.centre(selector)])


@contextlib.contextmanager
def browse(root: Path, profile: Path, port: int = 0) -> Iterator[Page]:
    """Serve ``root`` on localhost and open a headless Chrome page for it."""
    from websockets.sync.client import connect

    profile.mkdir(parents=True)
    server = ThreadingHTTPServer(("127.0.0.1", port), functools.partial(_Handler, directory=str(root)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    process = subprocess.Popen(
        [str(CHROME), "--headless=new", "--no-first-run", "--disable-background-networking", "--disable-breakpad", "--disable-crash-reporter",
         "--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--hide-scrollbars", "--remote-debugging-port=0", f"--user-data-dir={profile}", "about:blank"],
        env={**os.environ, "APPDATA": str(profile / "appdata")}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        port_file = profile / "DevToolsActivePort"
        end = time.monotonic() + 30
        while not (port_file.exists() and port_file.read_text().strip()):
            assert process.poll() is None and time.monotonic() < end, "Chrome did not start"
            time.sleep(0.1)
        with urlopen(f"http://127.0.0.1:{port_file.read_text().splitlines()[0]}/json/list", timeout=10) as response:
            target = next(item for item in json.load(response) if item["type"] == "page")
        with connect(target["webSocketDebuggerUrl"], max_size=None, proxy=None) as socket:
            page = Page(socket, f"http://127.0.0.1:{server.server_port}")
            yield page
            socket.send(json.dumps({"id": 10**6, "method": "Browser.close"}))
    finally:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
        server.shutdown()
        server.server_close()
