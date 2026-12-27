# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Runs with the Python of the external trainer, not SAMcloud's: ``trainer_worker.py PARENT_PID train|gains|score|render|check ...``.

``gains JOB`` compares renders with photos and writes one colour gain per photo; ``score JOB`` measures PSNR and SSIM
and saves pictures (photo left, render right; views without a photo alone); ``render JOB`` only draws. JOB is a JSON
file, see samcloud.splat.run. ``check`` (gsplat) draws a small test picture. SAMCLOUD_SPLAT_TRAINER tells whose Python this is.
"""

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


sys.path.pop(0)  # this folder: its trainer.py would hide the package "trainer"
GSPLAT = os.environ.get("SAMCLOUD_SPLAT_TRAINER") == "gsplat"


def end_with_parent(pid):
    """A trainer without its run would block the graphics card for an hour."""
    def wait():
        if os.name == "nt":
            import ctypes

            kernel = ctypes.WinDLL("kernel32")
            kernel.OpenProcess.restype = ctypes.c_void_p
            handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
            if handle:
                kernel.WaitForSingleObject(ctypes.c_void_p(handle), 0xFFFFFFFF)
        else:
            while True:
                try:
                    os.kill(pid, 0)
                except OSError:
                    break
                time.sleep(2)
        os._exit(3)

    threading.Thread(target=wait, daemon=True).start()


class PerfRenderer:
    def __init__(self, ply, width, height):
        from trainer.backend.compute.device import create_device
        from trainer.backend.render.pipeline import TrainingPipeline
        from trainer.common.sh import sh_degree_from_rest_floats
        from trainer.config.config import AppearanceConfig
        from trainer.data.ply import load_ply

        state = load_ply(ply)
        rest = state.get("features_rest")
        degree = sh_degree_from_rest_floats(rest.shape[1]) if rest is not None else 0
        self.size = (width, height)
        self.pipeline = TrainingPipeline(device=create_device(backend="vulkan"), width=width, height=height,
                                         max_splats=len(state["means"]), appearance_config=AppearanceConfig(sh_degree=degree),
                                         initial_state=state, viewer_only=True, max_sort_pairs=60_000_000)
        if degree:
            self.pipeline.set_active_sh_degree(state.get("active_sh_degree", degree))

    def __call__(self, photo):
        import numpy as np
        from trainer.data.colmap import _projection_matrix
        from trainer.data.dataset import Camera

        width, height, fx, fy, cx, cy = photo["camera"]
        kx, ky = self.size[0] / width, self.size[1] / height
        view = np.eye(4, dtype=np.float32)
        view[:3] = np.array(photo["pose"], np.float32)
        self.pipeline.render(Camera(view, _projection_matrix(fx * kx, fy * ky, cx * kx, cy * ky, *self.size), self.size))
        return np.clip(self.pipeline.read_output_image()[..., :3], 0, 1).astype(np.float32)


def load(photo, size):
    """(RGB 0..1, True where no person is)"""
    import cv2
    import numpy as np

    image = cv2.imdecode(np.fromfile(photo["path"], np.uint8), cv2.IMREAD_COLOR)
    image = cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    mask = cv2.imdecode(np.fromfile(photo["mask"], np.uint8), cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
    return image.astype(np.float32) / 255, mask > 254


def linear(value):
    import numpy as np

    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4).astype(np.float32)


def gain_of(render, photo, mask):
    """Per channel: factor that maps the photo to the render, from well exposed pixels without persons."""
    import numpy as np

    good = mask & (photo.max(axis=2) < 0.95) & (photo.min(axis=2) > 0.04)
    if good.sum() < 3000:
        return [1.0, 1.0, 1.0]
    ratio = np.log(np.maximum(linear(render)[good], 1e-3) / linear(photo)[good])
    return np.clip(np.exp(np.median(ratio, axis=0)), 0.4, 2.5).tolist()


def measures(render, photo, mask, sky):
    import cv2
    import numpy as np

    def blur(value):
        return cv2.GaussianBlur(value, (11, 11), 1.5, borderType=cv2.BORDER_CONSTANT)

    a, b = blur(render), blur(photo)
    va, vb, vab = blur(render * render) - a * a, blur(photo * photo) - b * b, blur(render * photo) - a * b
    ssim = ((2 * a * b + 1e-4) * (2 * vab + 9e-4) / ((a * a + b * b + 1e-4) * (va + vb + 9e-4))).mean(axis=2)
    error = ((render - photo) ** 2).mean(axis=2)
    result = {}
    for name, part in (("all", np.ones_like(mask)), ("no_persons", mask), ("no_persons_no_sky", mask & ~sky)):
        if part.mean() > 0.05:
            result[name] = {"psnr": float(-10 * np.log10(max(float(error[part].mean()), 1e-10))), "ssim": float(ssim[part].mean())}
    return result


def compare(job, score):
    import cv2
    import numpy as np

    if GSPLAT:
        from samcloud.splat.gsplat_trainer import Renderer
    else:
        Renderer = PerfRenderer
    size = tuple(job["size"])
    render = Renderer(job["ply"], *size)
    results = {}

    def finish(photo, picture):
        if "path" not in photo:
            real = None
        else:
            real, mask = load(photo, size)
        if not score:
            return gain_of(picture, real, mask)
        result = {}
        if real is not None:
            label = cv2.imdecode(np.fromfile(photo["label"], np.uint8), cv2.IMREAD_GRAYSCALE)
            sky = cv2.resize(label, size, interpolation=cv2.INTER_NEAREST) == 3
            result = measures(picture, real, mask, sky)
            gain = np.float32(gain_of(real, picture, mask))  # the exposure of the held-out photo is unknown to the splat
            light = linear(picture) * gain
            even = np.where(light <= 0.0031308, light * 12.92, 1.055 * np.maximum(light, 1e-6) ** (1 / 2.4) - 0.055)
            result["even"] = measures(np.clip(even, 0, 1).astype(np.float32), real, mask, sky)
        shown = picture if real is None else np.hstack([real, picture])
        ok, data = cv2.imencode(".jpg", cv2.cvtColor((shown * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        target = Path(job["pictures"]) / f"{photo['index']}.jpg"
        target.parent.mkdir(parents=True, exist_ok=True)
        data.tofile(target)
        return result

    photos = job["photos"]
    with ThreadPoolExecutor(6) as pool:
        waiting = []
        for n, photo in enumerate(photos, 1):
            waiting.append((str(photo["index"]), pool.submit(finish, photo, render(photo))))
            if len(waiting) > 24:  # renders wait in RAM
                key, future = waiting.pop(0)
                results[key] = future.result()
            if n % 20 == 0:
                print(f"photo {n}/{len(photos)}", flush=True)
        for key, future in waiting:
            results[key] = future.result()
    Path(job["out"]).write_text(json.dumps(results), encoding="utf-8")


def main():
    end_with_parent(int(sys.argv[1]))
    kind = sys.argv[2]
    if kind == "render":
        from samcloud.splat.render_views import draw

        job = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
        draw(Path(job["splat"]), job["cameras"], Path(job["out"]))
    elif kind == "check":
        from samcloud.splat.gsplat_trainer import check

        check()
    elif kind == "train" and GSPLAT:
        from samcloud.splat.gsplat_trainer import train

        train(sys.argv[3:])
    elif kind == "train":
        from trainer.frontend.app import main as train

        sys.argv = ["trainer", *sys.argv[3:]]
        train()
    else:
        compare(json.loads(Path(sys.argv[3]).read_text(encoding="utf-8")), kind == "score")


if __name__ == "__main__":
    main()
