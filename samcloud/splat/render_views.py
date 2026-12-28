# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Pictures of a finished splat from given cameras, drawn with gsplat.

From SAMcloud: :func:`render_views`. As a command, with the Python of the trainer:
``python samcloud/splat/render_views.py --project DIR --cameras cameras.json --out DIR``.
A camera is ``{"name": "a", "camera": [width, height, fx, fy, cx, cy], "pose": 3 x 4 camera-from-world}``.
A project without a current splat gives no pictures and no error; unusable cameras end with a message and exit code 1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

if __name__ == "__main__":  # this folder: its modules would hide others of the same name
    sys.path[0] = str(Path(__file__).resolve().parents[2])


def finished_splat(project_dir: Path | str, quality: str | None = None) -> Path | None:
    """The browser file of the current splat (``quality``, else the one shown). Only the standard library: also runs in
    the trainer's Python."""
    folder = Path(project_dir) / "products" / "splat"
    try:
        meta = json.loads((folder / "splat_meta.json").read_text(encoding="utf-8"))
        path = (folder / meta["files"][quality or meta["default_file"]]["path"]).resolve()
        if not path.is_file() or not path.is_relative_to(folder.resolve()) or meta.get("photos_changed"):
            return None
        cameras = Path(project_dir) / "products" / "dense" / "sparse" / "images.bin"
        if "source" in meta and cameras.is_file():
            current = meta["source"][1] == hashlib.sha256(cameras.read_bytes()).hexdigest()
        else:
            current = not meta.get("outdated") or meta.get("outdated_reason") == "trainer"
        return path if current else None
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def checked(cameras: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The cameras with safe, different file names; raises ValueError for one that cannot be drawn."""
    if not isinstance(cameras, list):
        raise ValueError("The cameras must be a list")
    result, names = [], set()
    for number, camera in enumerate(cameras, 1):
        try:
            lens, pose = [float(v) for v in camera["camera"]], [[float(v) for v in row] for row in camera["pose"]]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f'Camera {number}: "camera" (six lens values) and "pose" (3 x 4) are needed') from error
        if len(lens) != 6 or len(pose) != 3 or any(len(row) != 4 for row in pose) or not all(map(math.isfinite, [*lens, *sum(pose, [])])):
            raise ValueError(f"Camera {number}: six lens values and a 3 x 4 pose are needed")
        if not (16 <= lens[0] <= 8192 and 16 <= lens[1] <= 8192 and lens[2] > 0 and lens[3] > 0):
            raise ValueError(f"Camera {number}: unusable size or focal length")
        name = re.sub(r"[^\w-]+", "_", str(camera.get("name") or f"view_{number}")).strip("_") or f"view_{number}"
        if name.lower() in names:
            name = f"{name}_{number}"
        names.add(name.lower())
        result.append({"name": name, "camera": lens, "pose": pose})
    return result


def draw(splat: Path, cameras: list[dict[str, Any]], out_dir: Path) -> list[Path]:
    """In the trainer's Python: one PNG per camera."""
    import cv2

    from samcloud.splat.gsplat_trainer import Renderer

    render, paths = Renderer(splat), []
    out_dir.mkdir(parents=True, exist_ok=True)
    for number, camera in enumerate(cameras, 1):
        picture = cv2.cvtColor((render(camera) * 255 + 0.5).astype("uint8"), cv2.COLOR_RGB2BGR)
        path = out_dir / f"{camera['name']}.png"
        ok, data = cv2.imencode(".png", picture)
        if not ok:
            raise OSError(f"Could not encode {path}")
        data.tofile(path)
        paths.append(path)
        print(f"photo {number}/{len(cameras)}", flush=True)
    return paths


def render_views(project_dir: Path | str, cameras: list[dict[str, Any]], out_dir: Path | str, *, quality: str | None = None,
                 timeout_s: float = 1800) -> list[Path]:
    """Draw the finished splat of a project from ``cameras``; returns the PNG files in their order.

    Empty without a current splat, without cameras and without gsplat on this computer; the log says why. Unusable cameras
    raise ValueError, a failed drawing raises SplatError."""
    from samcloud.splat import trainer

    splat = finished_splat(project_dir, quality)
    if splat is None or not cameras:
        LOGGER.info("No splat pictures of %s: %s", project_dir, "no cameras given" if splat else "no current splat")
        return []
    out_dir, cameras, available = Path(out_dir).resolve(), checked(cameras), trainer.usable("gsplat")
    if not available["ok"]:
        LOGGER.warning("No splat pictures of %s: gsplat cannot be used (%s, %s)", project_dir, available["reason_key"], available["path"])
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="splat_views_") as folder:  # the job file only
        job = Path(folder) / "job.json"
        job.write_text(json.dumps({"splat": str(splat), "cameras": cameras, "out": str(out_dir)}), encoding="utf-8")
        trainer.run_worker(["render", str(job)], Path(folder) / "render.log", cwd=out_dir, trainer="gsplat", timeout_s=timeout_s)
    return [out_dir / f"{camera['name']}.png" for camera in cameras]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--cameras", type=Path, required=True, help="JSON list of cameras")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quality")
    args = parser.parse_args()
    try:
        cameras = checked(json.loads(args.cameras.read_text(encoding="utf-8")))
        splat = finished_splat(args.project, args.quality)
        if splat is None:
            print("This project has no current splat, nothing was drawn.")
            return 0
        for path in draw(splat, cameras, args.out) if cameras else []:
            print(path)
    except ImportError as error:
        print(f"This Python cannot draw splats, use the one of the trainer (tools/gsplat/.venv): {error}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"Nothing was drawn: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
