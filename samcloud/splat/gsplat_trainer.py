# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""SAMcloud's own splat training and rendering on the public ``gsplat.rasterization`` (Apache-2.0).

Runs with the Python of the trainer (torch + gsplat), started by trainer_worker.py. Own code: no strategy of gsplat and
no code of another trainer is used. One packed table holds all splats; a step reads only those in the view cone of its
photo, trains them (Adam) and writes them back, so the graphics memory follows the view and not the whole scene.

Columns: 0:3 position, 3:6 log size, 6:10 rotation wxyz, 10 opacity logit, 11:14 colour, 14: view dependent colour.
"""

import argparse
import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from gsplat import rasterization

from samcloud.splat.export import SH_C0, load

DEVICE = "cuda"
STEP_PX = 0.36          # position step at the start, in pixels of the nearest photo
FLOOR_PX = 0.5          # smallest splat (sigma) in pixels of the nearest photo: nothing finer than the photos show
INVISIBLE = 0.02        # opacity below which a splat is moved or removed
DEPTH_CELLS = 205       # width of the depth images made from the start points
CHUNK = 1_000_000


# ---- input ----------------------------------------------------------------------------------------------------------


def read_scene(folder, downsample):
    """(names, 4x4 camera-from-world, [width, height, fx, fy, cx, cy] at the training size) of a COLMAP text scene."""
    sparse = Path(folder) / "sparse" / "0"
    cameras = {}
    for line in (sparse / "cameras.txt").read_text(encoding="utf-8").splitlines():
        part = line.split()
        width, height = (max(16, round(int(v) / downsample)) for v in part[2:4])
        kx, ky = width / int(part[2]), height / int(part[3])
        fx, fy, cx, cy = map(float, part[4:8])
        cameras[part[0]] = (width, height, fx * kx, fy * ky, cx * kx, cy * ky)
    names, poses, table = [], [], []
    for line in (sparse / "images.txt").read_text(encoding="utf-8").splitlines()[::2]:
        part = line.split()
        w, x, y, z = map(float, part[1:5])
        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
        pose[:3, 3] = list(map(float, part[5:8]))
        names.append(part[9])
        poses.append(pose)
        table.append(cameras[part[8]])
    return names, np.stack(poses), table


def load_photo(folder, name, size):
    """RGB plus mask (255 = train on it), 8 bit."""
    def read(path, flags):
        image = cv2.imdecode(np.fromfile(path, np.uint8), flags)
        if image is None:
            raise OSError(f"Unreadable: {path}")
        return image if image.shape[1::-1] == tuple(size) else cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    photo = cv2.cvtColor(read(Path(folder) / "images" / name, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    path = (Path(folder) / "masks" / name).with_suffix(".png")
    mask = read(path, cv2.IMREAD_GRAYSCALE) if path.is_file() else np.full(photo.shape[:2], 255, np.uint8)
    return np.dstack([photo, mask])


def nearest_camera(xyz, centres):
    return torch.cat([torch.cdist(part, centres).amin(1) for part in xyz.split(50_000)])


def view_dependent(degree):
    return 3 * ((degree + 1) ** 2 - 1)


def start_table(path, degree, opacity, centres, focal):
    """(table, smallest sigma, largest log sigma, distance to the nearest camera) from start points or a trained PLY."""
    if str(path).endswith(".ply"):
        xyz, quat, size, alpha, colour = load_splats(path, degree)
        near = nearest_camera(xyz, centres)
        floor = FLOOR_PX * near / focal
        size = torch.sqrt((size**2 - floor[:, None] ** 2).clamp(min=(0.1 * floor[:, None]) ** 2))
        table = torch.cat([xyz, size.log(), quat, torch.logit(alpha.clamp(1e-4, 1 - 1e-4))[:, None], colour.flatten(1)], 1)
        return table, floor, table[:, 3:6].amax(1) + 1.0, near
    with np.load(path) as stored:
        xyz, rgb, size = (torch.tensor(stored[key], device=DEVICE).float() for key in ("xyz", "rgb", "size"))
    near = nearest_camera(xyz, centres)
    table = torch.zeros(len(xyz), 14 + view_dependent(degree), device=DEVICE)
    table[:, :3] = xyz
    table[:, 3:6] = torch.log(0.6 * size)[:, None]
    table[:, 6:10] = torch.randn(len(xyz), 4, device=DEVICE)
    table[:, 10] = float(np.log(opacity / (1 - opacity)))
    table[:, 11:14] = (rgb / 255 - 0.5) / SH_C0
    return table, FLOOR_PX * near / focal, torch.log(8 * size), near


# ---- training -------------------------------------------------------------------------------------------------------


class Similarity:
    """Structural similarity (Wang et al. 2004): Gaussian window of 11 pixels, sigma 1.5."""

    def __init__(self):
        x = torch.arange(11, device=DEVICE) - 5.0
        window = torch.exp(-x**2 / 4.5)
        self.window = (window / window.sum()).repeat(15, 1)

    def __call__(self, a, b):
        stack = torch.cat([a, b, a * a, b * b, a * b])[None]
        stack = F.conv2d(stack, self.window[:, None, :, None], padding=(5, 0), groups=15)
        stack = F.conv2d(stack, self.window[:, None, None, :], padding=(0, 5), groups=15)[0]
        ma, mb, aa, bb, ab = stack.split(3)
        return ((2 * ma * mb + 1e-4) * (2 * (ab - ma * mb) + 9e-4)
                / ((ma * ma + mb * mb + 1e-4) * (aa - ma * ma + bb - mb * mb + 9e-4))).mean()


def in_view(xyz, reach, view, camera):
    """Rows of the splats whose three-sigma ball touches the view cone."""
    width, height, fx, fy, cx, cy = camera
    local = xyz @ view[:3, :3].T + view[:3, 3]
    depth = local[:, 2]
    front, wide, high = depth.clamp(min=0), max(cx, width - cx) / fx, max(cy, height - cy) / fy
    return ((depth + reach > 0) & (local[:, 0].abs() < front * wide + reach * (1 + wide * wide) ** 0.5)
            & (local[:, 1].abs() < front * high + reach * (1 + high * high) ** 0.5)).nonzero()[:, 0]


def in_browser(rows, xyz, view, camera):
    """The ``rows`` the browser draws: centre at most 1.4 pictures from the middle (clipXY of the viewer). Splats beside the
    camera cover the whole picture with a veil otherwise, their flat projection grows without limit there."""
    width, height, fx, fy, cx, cy = camera
    local = xyz[rows] @ view[:3, :3].T + view[:3, 3]
    x, y = local[:, 0] * fx + (cx - width / 2) * local[:, 2], local[:, 1] * fy + (cy - height / 2) * local[:, 2]
    return rows[(local[:, 2] > 0) & (x.abs() < 0.7 * width * local[:, 2]) & (y.abs() < 0.7 * height * local[:, 2])]


def nearest_surface(xyz, view, camera):
    """Small depth image of the start points (inf where there are none), one cell wider so that it closes gaps."""
    width, height, fx, fy, cx, cy = camera
    lines = max(1, round(DEPTH_CELLS * height / width))
    local = xyz @ view[:3, :3].T + view[:3, 3]
    local = local[local[:, 2] > 1e-6]
    u, v = local[:, 0] / local[:, 2] * fx + cx, local[:, 1] / local[:, 2] * fy + cy
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    # CUDA divides by a number as a product with its rounded inverse: 479.99997 * 205 / 480 becomes 205, one cell too far
    line, column = (v[inside] * lines / height).long().clamp(max=lines - 1), (u[inside] * DEPTH_CELLS / width).long().clamp(max=DEPTH_CELLS - 1)
    cell = line * DEPTH_CELLS + column
    image = torch.full((lines * DEPTH_CELLS,), torch.inf, device=xyz.device)
    image.scatter_reduce_(0, cell, local[inside, 2], "amin")
    return -F.max_pool2d(-image.view(1, 1, lines, DEPTH_CELLS), 3, 1, 1)[0, 0]


def draw(table, floor, view, camera, active, clip, depth=False):
    width, height, fx, fy, cx, cy = camera
    size = torch.sqrt(torch.exp(2 * table[:, 3:6]) + floor[:, None] ** 2)
    matrix = torch.tensor([[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]], device=table.device, dtype=torch.float32)
    image, alpha, _ = rasterization(
        table[:, :3], table[:, 6:10], size, torch.sigmoid(table[:, 10]), table[:, 11:].reshape(len(table), -1, 3), view[None], matrix,
        width, height, sh_degree=active, near_plane=clip, render_mode="RGB+ED" if depth else "RGB")
    return image[0].permute(2, 0, 1), alpha[0, :, :, 0]


def check():
    """Draw a few splats and train on the picture once: importing gsplat works even when parts it needs are missing."""
    table = torch.zeros(1000, 14 + view_dependent(1), device=DEVICE)
    table[:, :3] = torch.rand(1000, 3, device=DEVICE) + torch.tensor([-0.5, -0.5, 2.0], device=DEVICE)
    table[:, 3:6], table[:, 6], table[:, 10], table[:, 11:14] = float(np.log(0.02)), 1.0, 1.0, 1.0
    table.requires_grad_()
    picture, alpha = draw(table, torch.full((1000,), 0.001, device=DEVICE), torch.eye(4, device=DEVICE),
                          (480, 480, 300.0, 300.0, 240.0, 240.0), 1, 0.02, depth=True)
    picture.sum().backward()
    if not (torch.isfinite(picture).all() and alpha.max() > 0 and torch.isfinite(table.grad).all() and table.grad[:, :3].any()):
        raise RuntimeError("gsplat drew an empty or broken picture")
    print("Drawing works", flush=True)


def move_invisible(state, error, limit):
    """Give splats nobody sees a new place: next to a visible one where the picture is still wrong. Returns their number.

    Both halves together cover what the one splat covered (idea of the published MCMC view of splatting, own code)."""
    table = state["table"]
    alpha = torch.sigmoid(table[:, 10])
    free = (alpha < INVISIBLE).nonzero()[:, 0]
    weight = torch.where(alpha > 0.1, error, torch.zeros_like(error))
    if not len(free) or float(weight.sum()) <= 0:
        return 0
    if len(free) > limit:
        free = free[torch.randperm(len(free), device=free.device)[:limit]]
    free = free[: int((weight > 0).sum())]
    chosen = torch.multinomial(weight, len(free), replacement=False)
    rows = table[chosen]
    w, x, y, z = F.normalize(rows[:, 6:10], dim=1).T
    turn = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).view(-1, 3, 3)
    sigma = torch.sqrt(torch.exp(2 * rows[:, 3:6]) + state["floor"][chosen][:, None] ** 2)
    offset = 0.6 * (turn @ (sigma * torch.randn_like(sigma))[..., None])[..., 0]
    rows[:, 10] = torch.logit((1 - torch.sqrt(1 - alpha[chosen])).clamp(1e-4, 1 - 1e-4))
    rows[:, 3:6] -= 0.2
    for name, value in state.items():
        value[free] = rows if name == "table" else value[chosen]
    table[chosen, 3:6], table[chosen, 10] = rows[:, 3:6], rows[:, 10]
    table[free, :3] += offset
    table[chosen, :3] -= offset
    for name in ("mean", "square", "count"):
        state[name][free] = 0
    error[free] = error[chosen] = 0
    return len(free)


def write_ply(path, table, floor):
    """The trained splats with their smallest size baked in; colours channel by channel, as usual in splat files."""
    rows = table.cpu().numpy()
    size = 0.5 * np.log(np.exp(2 * rows[:, 3:6]) + floor.cpu().numpy()[:, None] ** 2)
    rest = rows[:, 14:].reshape(len(rows), -1, 3).transpose(0, 2, 1).reshape(len(rows), -1)
    turn = rows[:, 6:10] / np.maximum(np.linalg.norm(rows[:, 6:10], axis=1, keepdims=True), 1e-12)
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", *(f"f_rest_{i}" for i in range(rest.shape[1])), "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    header = f"ply\nformat binary_little_endian 1.0\ncomment SAMcloud, gsplat\nelement vertex {len(rows)}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as file:
        file.write((header + "".join(f"property float {name}\n" for name in names) + "end_header\n").encode())
        for part in np.array_split(np.arange(len(rows)), len(rows) // CHUNK + 1):
            file.write(np.concatenate([rows[part, :3], rows[part, 11:14], rest[part], rows[part, 10:11], size[part], turn[part]],
                                      1).astype("<f4").tobytes())
    temporary.replace(path)


def train(arguments):
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iters", type=int, required=True)
    parser.add_argument("--downsample", type=int, default=1)
    parser.add_argument("--vram-budget-gib", type=float)
    parser.add_argument("--exposure", action="store_true", help="also estimate the brightness of every photo")
    parser.add_argument("--fine-tune", action="store_true", help="start is a trained splat: small position steps")
    parser.add_argument("--sh-degree", type=int, default=1)
    parser.add_argument("--opacity", type=float, default=0.15)
    parser.add_argument("--half", type=float, default=0.5, help="share of the steps at half resolution")
    parser.add_argument("--ssim", type=float, default=0.3)
    parser.add_argument("--move-until", type=float, default=0.6, help="share of the steps with moving of invisible splats, 0 = never")
    parser.add_argument("--depth-until", type=float, default=0.4, help="share of the steps with the fog penalty, 0 = never")
    a = parser.parse_args(arguments)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    if a.vram_budget_gib:
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.vram_budget_gib * 2**30 / torch.cuda.mem_get_info()[1]))
    began = time.time()
    names, poses, cameras = read_scene(a.scene, a.downsample)
    views = torch.tensor(poses, device=DEVICE)
    centres = -(views[:, :3, :3].transpose(1, 2) @ views[:, :3, 3:])[..., 0]
    focal = float(np.median([camera[2] for camera in cameras]))
    table, floor, largest, near = start_table(a.start, a.sh_degree, a.opacity, centres, focal)
    a.clip = 0.03 * float(near.median())  # 2 cm in a room
    # surfaces of the start points: a splat floating in front of them is fog
    if a.fine_tune:
        a.depth_until = a.move_until = 0.0
    surfaces = [nearest_surface(table[:, :3], view, camera).half() for view, camera in zip(views, cameras)] if a.depth_until else []
    state = {"table": table, "mean": torch.zeros_like(table, dtype=torch.bfloat16), "square": torch.zeros_like(table),
             "count": torch.zeros(len(table), device=DEVICE), "floor": floor, "largest": largest,
             "step": STEP_PX * near / focal * (0.1 if a.fine_tune else 1.0)}
    del table, floor, largest, near
    error = torch.zeros(len(state["table"]), device=DEVICE)
    seeds, light = len(error), torch.zeros(len(names), 3, device=DEVICE)
    rates = torch.tensor([0.0] * 3 + [5e-3] * 3 + [1e-3] * 4 + [0.05] + [2.5e-3] * 3 + [2.5e-3 / 8] * view_dependent(a.sh_degree), device=DEVICE)
    similarity, steps = Similarity(), a.iters
    ready: queue.Queue = queue.Queue(24)
    readers = ThreadPoolExecutor(12)  # from the disk every time: all photos of a large project do not fit the main memory

    def feed():
        for step in range(steps):
            if step % len(names) == 0:
                order = rng.permutation(len(names))
            i = int(order[step % len(names)])
            ready.put((i, readers.submit(load_photo, a.scene, names[i], cameras[i][:2])))

    threading.Thread(target=feed, daemon=True).start()
    halves, short = np.random.default_rng(7), 0
    print(f"{len(names)} photos, {seeds} splats, ready after {time.time() - began:.0f} s", flush=True)
    started, losses = time.time(), []
    for step in range(1, steps + 1):
        i, photo = ready.get()
        target = torch.from_numpy(photo.result()).to(DEVICE).permute(2, 0, 1).float() / 255
        camera, share = cameras[i], step / steps
        if halves.random() < a.half and min(camera[:2]) >= 64:
            target = F.avg_pool2d(target[None], 2)[0]
            camera = (target.shape[2], target.shape[1], *(value / 2 for value in camera[2:]))  # an odd last column is cut off
        valid, real = target[3:] > 0.999, target[:3]
        try:
            loss, picture = _step(state, error, views[i], camera, real, valid, light[i], similarity, a, rates, share,
                                  surfaces[i] if surfaces and share < a.depth_until else None, step)
        except torch.cuda.OutOfMemoryError:
            short += 1
            print(f"iter {step}: too little graphics memory for photo {names[i]}, skipped", flush=True)
            if short > 0.01 * steps + 5:
                raise
            loss = picture = None
            torch.cuda.empty_cache()
            continue
        losses.append(loss)
        with torch.no_grad():
            if a.exposure and step > 300:  # median ratio of well exposed pixels, blended over the visits
                good = valid[0] & (real.amax(0) < 0.95) & (real.amin(0) > 0.04) & (picture.amin(0) > 0.02)
                if good.sum() > 3000:
                    light[i].lerp_(torch.log(real[:, good] / picture[:, good]).median(1).values.clamp(-0.7, 0.7), 0.5)
                if step % 200 == 0:  # the scene keeps the mean brightness of all photos
                    light -= torch.log(torch.exp(light).mean(0))
            if a.move_until and step % 500 == 0 and 0.05 < share < a.move_until:
                move_invisible(state, error, int(0.05 * len(error)))
                error *= 0.5
            if step == steps or (step == int(0.8 * steps) and not a.fine_tune):
                keep = torch.sigmoid(state["table"][:, 10]) > (0.005 if a.fine_tune else INVISIBLE)
                for name in state:
                    state[name] = state[name][keep]
                error = error[keep]
                torch.cuda.empty_cache()
        if step % 100 == 0 or step == steps:
            print(f"iter {step}: train step", flush=True)
        if step % 2000 == 0 or step == steps:
            print(f"loss {float(torch.stack(losses).mean()):.4f}, {len(error)} splats, {step / (time.time() - started):.1f} steps/s, "
                  f"at most {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB used, {torch.cuda.memory_reserved() / 2**30:.1f} GiB held", flush=True)
            losses = []
    write_ply(a.output, state["table"], state["floor"])
    print(json.dumps({"photos": len(names), "start": seeds, "splats": len(error), "seconds": round(time.time() - began, 1), "skipped": short,
                      "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}), flush=True)


def _step(state, error, view, camera, real, valid, light, similarity, a, rates, share, surface, step):
    """One photo: draw, compare, train the splats in view. Returns the loss and the picture before the brightness."""
    table, floor = state["table"], state["floor"]
    if torch.cuda.memory_reserved() > max(4 * 2**30, 2.5 * torch.cuda.max_memory_allocated()):
        torch.cuda.empty_cache()  # every view has other sizes, so unused blocks pile up
    rows = in_view(table[:, :3], 3 * torch.exp(table[:, 3:6].amax(1)) + 3 * floor, view, camera)
    if not len(rows):
        return torch.zeros((), device=DEVICE), torch.zeros_like(real)
    seen = table[rows].requires_grad_()
    full = 1 if a.fine_tune else max(1, min(1500, a.iters // 20))
    active = min(a.sh_degree, a.sh_degree if a.fine_tune else step // full)
    channels, alpha = draw(seen, floor[rows], view, camera, active, a.clip, depth=surface is not None)
    picture = channels[:3] * torch.exp(light)[:, None, None] if a.exposure else channels[:3]
    picture = torch.where(valid, picture, real)  # masked pixels: no error, no gradient
    loss = (1 - a.ssim) * (picture - real).abs().mean() + a.ssim * (1 - similarity(picture, real))
    if surface is not None:
        depth = F.adaptive_avg_pool2d(channels[3:], surface.shape)[0]
        known = torch.isfinite(surface) & (F.adaptive_avg_pool2d(alpha[None], surface.shape)[0] > 0.5) & (
            F.adaptive_avg_pool2d(valid.float(), surface.shape)[0] > 0.99)
        fog = (torch.log(torch.where(known, surface.float(), torch.ones_like(depth)) / depth.clamp(min=1e-6)) - 0.05).clamp(0, 1)
        loss = loss + 0.2 * (1 - share / a.depth_until) * (fog * known).mean()
    loss.backward()
    fade = 1.0 if share < 0.5 or a.fine_tune else 0.55 + 0.45 * float(np.cos(np.pi * (share - 0.5) * 2))
    place = 0.01**share  # positions settle to 1 %, everything else to 10 % in the second half
    with torch.no_grad():
        count = state["count"][rows] + 1
        state["count"].index_copy_(0, rows, count)
        for first in range(0, len(rows), CHUNK):  # Adam in pieces: no full-size temporary tables
            part = slice(first, first + CHUNK)
            index, slope, visits = rows[part], seen.grad[part], count[part][:, None]
            mean = state["mean"][index].float().lerp_(slope, 0.1)
            square = state["square"][index].mul_(0.999).addcmul_(slope, slope, value=0.001)
            state["mean"].index_copy_(0, index, mean.bfloat16())
            state["square"].index_copy_(0, index, square)
            rate = (rates * fade).repeat(len(index), 1)
            rate[:, :3] = state["step"][index][:, None] * place
            new = seen.detach()[part] - rate * (mean / (1 - 0.9**visits)) / (torch.sqrt(square / (1 - 0.999**visits)) + 1e-15)
            new[:, 3:6] = torch.minimum(new[:, 3:6], state["largest"][index][:, None])
            table.index_copy_(0, index, new)
            if a.move_until:  # how much the picture wants this splat to move, in pixels of its nearest photo
                error.index_add_(0, index, slope[:, :3].norm(dim=1) * state["step"][index])
    return loss.detach(), channels[:3].detach()


# ---- rendering ------------------------------------------------------------------------------------------------------


def load_splats(path, degree=None):
    """(position, rotation, sigma, opacity, colour [n, k, 3]) on the graphics card from a trained PLY or a browser file."""
    data = load(path)
    xyz, turn, log_size, alpha, colour = (data[key] for key in ("xyz", "rotation", "log_scale", "opacity", "colour"))
    if degree is not None:
        wanted = (degree + 1) ** 2
        colour = np.pad(colour[:, :wanted], ((0, 0), (0, max(0, wanted - colour.shape[1])), (0, 0)))
    return tuple(torch.tensor(np.ascontiguousarray(value, np.float32), device=DEVICE) for value in
                 (xyz, turn, np.exp(log_size), alpha, colour))


class Renderer:
    """Pictures of a finished splat; ``size`` None keeps the size of every camera."""

    def __init__(self, path, width=None, height=None):
        self.splats, self.size = load_splats(path), (width, height) if width else None

    @torch.no_grad()
    def __call__(self, photo):
        width, height, fx, fy, cx, cy = photo["camera"]
        out_width, out_height = self.size or (round(width), round(height))
        kx, ky = out_width / width, out_height / height
        view = torch.eye(4, device=DEVICE)
        view[:3] = torch.tensor(photo["pose"], device=DEVICE)[:3]
        matrix = torch.tensor([[[fx * kx, 0, cx * kx], [0, fy * ky, cy * ky], [0, 0, 1]]], device=DEVICE, dtype=torch.float32)
        xyz, turn, size, alpha, colour = self.splats
        camera = (out_width, out_height, fx * kx, fy * ky, cx * kx, cy * ky)
        rows = in_view(xyz, 3 * size.amax(1), view, camera)
        if "path" not in photo:  # a free view; exposure and quality compare a photo with all the training drew
            rows = in_browser(rows, xyz, view, camera)
        if not len(rows):
            return np.zeros((out_height, out_width, 3), np.float32)
        image = rasterization(xyz[rows], turn[rows], size[rows], alpha[rows], colour[rows], view[None], matrix, out_width, out_height,
                              sh_degree=round(colour.shape[1] ** 0.5) - 1)[0][0]
        return image.clamp(0, 1).cpu().numpy()
