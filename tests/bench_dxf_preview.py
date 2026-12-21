# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""CPU-only Chrome frame benchmark. Run from the repository root with
PYTHONPATH=. python tests/bench_dxf_preview.py drawing.dxf --baseline <git-revision> --profile <new-directory>
"""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
from threading import Thread
import time
from urllib.request import urlopen

from websockets.sync.client import connect

from samcloud.drone.dxf_preview import build_dxf_svg

VIEWER = "samcloud/app/dxf_preview_svg.js"
MEASURE = """
async (url, frames) => {
  document.body.style.margin = '0';
  document.body.innerHTML = '<style>.sam-dxfp-svgbox,svg,canvas{display:block;width:100%;height:100%}</style><div id="view" class="sam-dxfp" style="width:1200px;height:800px;overflow:hidden;background:#0d1b2a"><div class="sam-dxfp-svgbox"></div></div>';
  const vp = document.getElementById('view');
  if (!await samDxfpLoad('view', url)) throw Error('Preview did not load');
  const tick = () => new Promise(resolve => requestAnimationFrame(() => resolve(performance.now())));
  const pointer = (type, x, y) => vp.dispatchEvent(new PointerEvent(type, {bubbles:true,clientX:x,clientY:y}));
  const zoom = deltaY => vp.dispatchEvent(new WheelEvent('wheel', {bubbles:true,cancelable:true,clientX:600,clientY:400,deltaY}));
  const results = {renderer: vp.querySelector('canvas') ? 'canvas' : 'svg'};
  const deadline = performance.now() + 10000;
  while (vp._worker && !vp._overview) {
    if (performance.now() > deadline) throw Error('Overview did not render');
    await tick();
  }
  for (const mode of ['pan', 'zoom']) {
    samDxfpFit('view');
    await new Promise(resolve => setTimeout(resolve, 300));
    const times = [], start = vp._box;
    if (mode === 'pan') pointer('pointerdown', 600, 400);
    let last = await tick();
    for (let i = -8; i < frames; i++) {
      if (mode === 'pan') pointer('pointermove', 600 + 90*Math.sin(i/12), 400 + 60*Math.sin(i/15));
      else zoom(i < frames/2 ? -22 : 22);
      const now = await tick();
      if (i === Math.floor(frames / 3) && vp._box.x === start.x && vp._box.w === start.w)
        throw Error('View did not move');
      if (i >= 0) times.push(now - last);
      last = now;
    }
    if (mode === 'pan') pointer('pointerup', 600, 400);
    await tick();
    const canvas = vp.querySelector('canvas');
    if (canvas) {
      const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
      if (!pixels.some(value => value)) throw Error('Canvas is empty');
    }
    times.sort((a,b) => a-b);
    const mean = times.reduce((a,b) => a+b,0)/times.length;
    results[mode] = {mean_ms:mean, p95_ms:times[Math.ceil(0.95*frames)-1], fps:1000/mean};
  }
  return results;
}
"""


class _Page(BaseHTTPRequestHandler):
    """A loopback origin for the worker. No files or project data are served."""

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(b"<!doctype html><body></body>")


def measure(chrome: Path, profile: Path, script: str, svg: str, frames: int, scenario: str = MEASURE) -> dict:
    with HTTPServer(("127.0.0.1", 0), _Page) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            return _run(chrome, profile, script, svg, frames, scenario, server.server_port)
        finally:
            server.shutdown()


def _run(chrome: Path, profile: Path, script: str, svg: str, frames: int, scenario: str, origin_port: int) -> dict:
    profile.mkdir(parents=True, exist_ok=False)
    process = subprocess.Popen(
        [str(chrome), "--headless", "--disable-gpu", "--no-first-run", "--disable-background-networking",
         "--disable-breakpad", "--disable-crash-reporter",
         "--window-size=1280,960", "--remote-debugging-port=0", f"--user-data-dir={profile}", "about:blank"],
        env={**os.environ, "APPDATA": str(profile / "appdata")}, stdout=subprocess.DEVNULL,
    )
    try:
        port_file = profile / "DevToolsActivePort"
        for _ in range(200):
            if port_file.exists():
                break
            if process.poll() is not None:
                raise RuntimeError(f"Chrome exited with code {process.returncode}")
            time.sleep(.05)
        port = int(port_file.read_text().splitlines()[0])
        for _ in range(100):
            with urlopen(f"http://127.0.0.1:{port}/json/list", timeout=5) as response:
                page = next((t for t in json.load(response) if t["type"] == "page"), None)
            if page:
                break
            time.sleep(.05)
        else:
            raise RuntimeError("Chrome did not open a page")
        with connect(page["webSocketDebuggerUrl"], max_size=None, proxy=None) as socket:
            # Navigate over CDP and wait for the load event, so no later navigation destroys the context.
            socket.send(json.dumps({"id": 10, "method": "Page.enable"}))
            socket.send(json.dumps({"id": 11, "method": "Page.navigate", "params": {"url": f"http://127.0.0.1:{origin_port}/"}}))
            while json.loads(socket.recv(timeout=30)).get("method") != "Page.loadEventFired":
                pass
            expression = ("(async () => {\n"
                          + script + "\n;\nreturn (" + scenario + ")(URL.createObjectURL(new Blob(["
                          + json.dumps(svg) + "], {type:'image/svg+xml'})), " + str(frames) + ")})()")
            socket.send(json.dumps({"id": 1, "method": "Runtime.evaluate", "params": {
                "expression": expression, "awaitPromise": True, "returnByValue": True}}))
            while True:
                event = json.loads(socket.recv(timeout=180))
                if event.get("id") == 1:
                    result = event.get("result", {})
                    if "exceptionDetails" in result or "error" in event:
                        raise RuntimeError(event)
                    socket.send(json.dumps({"id": 2, "method": "Browser.close"}))
                    return result["result"]["value"]
    finally:
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dxf", type=Path)
    parser.add_argument("--baseline", help="Git revision of the original SVG viewer")
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--chrome", type=Path, default=Path(os.environ.get("PROGRAMFILES", "")) / "Google/Chrome/Application/chrome.exe")
    parser.add_argument("--frames", type=int, default=120)
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("At least two frames are required.")
    svg, meta = build_dxf_svg(args.dxf)
    print(len(meta["layers"]), "layers,", sum(svg.count("<" + tag) for tag in ("path", "circle", "text")), "elements", flush=True)
    scripts = {}
    if args.baseline:
        scripts["before"] = subprocess.check_output(["git", "show", f"{args.baseline}:{VIEWER}"]).decode()
    scripts["current"] = Path(VIEWER).read_text(encoding="utf-8")
    for name, script in scripts.items():
        print(name, measure(args.chrome, args.profile.resolve() / name, script, svg, args.frames), flush=True)


if __name__ == "__main__":
    main()
