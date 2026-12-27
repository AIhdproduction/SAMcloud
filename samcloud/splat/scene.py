# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Training photos, person masks and start points of a splat.

Start points come from the dense cloud: geometry from the project, colour from the training photos. Outdoors three
things would otherwise turn into fog: bright fringes around roofs and trees that show sky (dropped), big blank walls
the cloud has no points on (filled from their surroundings where several photos agree) and everything without
geometry, sky included (gets its own shell of points far outside the scene).
"""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from samcloud.splat.plan import EXTRA_SHARE, local_spacing, voxel_first
from samcloud.splat.source import Cameras, Photo, SplatError

Progress = Callable[[float], None]
PERSON, PET, SKY = 1, 2, 3
HELD_OUT = 8               # every 8th photo is never trained on
_GRID = 205                # width of the depth image used to decide what a photo sees
_BATCH = 64


def read_image(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, np.uint8), flags)  # imread cannot open every Windows path
    if image is None:
        raise SplatError("splat.error.photo", f"Unreadable photo: {path}")
    return image


def write_image(path: Path, image: np.ndarray, options: list[int] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix, image, options or [])
    if not ok:
        raise OSError(f"Could not encode {path}")
    temporary = path.with_name(path.name + ".tmp")
    data.tofile(temporary)
    os.replace(temporary, path)


def link(source: Path, target: Path) -> None:
    """Hard link (both sides only read), else a copy. A target of an earlier run with another source is replaced."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if os.path.samefile(source, target):
            return
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def photo_digests(folder: Path, names: list[str]) -> list[str]:
    """SHA-256 of every photo. Always read: a changed copy can have the size and the time of the original."""
    def digest(name: str) -> str:
        with (folder / name).open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(digest, names))


def identity_of(names: list[str], digests: list[str]) -> str:
    return hashlib.sha256("\n".join(f"{name} {digest}" for name, digest in zip(names, digests)).encode()).hexdigest()


class Photos:
    """The photos under short names without spaces or repeated names, as the trainer needs them."""

    def __init__(self, cameras: Cameras, folder: Path, work: Path, indoor: bool) -> None:
        self.cameras, self.items = cameras, cameras.photos
        self.originals, self.labels, self.masks, self.even = folder, work / "labels", work / "masks", work / "even"
        self.held_out = list(range(0, len(self.items), HELD_OUT)) if len(self.items) >= 40 else []
        held = set(self.held_out)
        self.train = [i for i in range(len(self.items)) if i not in held]
        names = [photo.name for photo in self.items]
        digests = photo_digests(folder, names)
        # Named by the content of the photo: the label of one photo can never cover another. Indoors there is no sky.
        self._labels = [self.labels / f"{digest[:32]}_{'in' if indoor else 'out'}.png" for digest in digests]
        self._mirrors = [work / "mirrors" / f"{digest[:32]}.png" for digest in digests]
        self.identity = identity_of(names, digests)

    def original(self, index: int) -> Path:
        return self.originals / self.items[index].name

    def mask(self, index: int) -> Path:
        return self.masks / f"{index:05d}.png"

    def label(self, index: int) -> Path:
        return self._labels[index]

    def mirror(self, index: int) -> Path:
        """Mirror mask of the photo; only photos that show a mirror have one."""
        return self._mirrors[index]

    def even_photo(self, index: int) -> Path:
        return self.even / f"{index:05d}.jpg"

    def camera(self, index: int) -> tuple:
        return self.cameras.table[self.items[index].camera_id]

    def job(self, index: int, path: Path) -> dict:
        """Everything the trainer's worker needs to render or read one photo."""
        photo = self.items[index]
        return {"index": index, "path": str(path), "mask": str(self.mask(index)), "camera": list(self.camera(index)),
                "pose": photo.pose.tolist()}

    def write_scene(self, folder: Path, chosen: list[int], even: bool) -> Path:
        """COLMAP text scene of the chosen photos; points are passed separately."""
        sparse = folder / "sparse" / "0"
        sparse.mkdir(parents=True, exist_ok=True)
        with (sparse / "cameras.txt").open("w", encoding="utf-8", newline="\n") as file:
            for key, (width, height, *rest) in sorted(self.cameras.table.items()):
                file.write(f"{key} PINHOLE {width} {height} {' '.join(repr(float(v)) for v in rest)}\n")
        with (sparse / "images.txt").open("w", encoding="utf-8", newline="\n") as file:
            for i in chosen:
                photo = self.items[i]
                source = self.even_photo(i) if even else self.original(i)
                name = f"{i:05d}{source.suffix.lower()}"
                link(source, folder / "images" / name)
                link(self.mask(i), folder / "masks" / f"{i:05d}.png")
                pose = " ".join(repr(float(v)) for v in (*photo.quat_wxyz, *photo.pose[:, 3]))
                # the trainer drops blank lines: an empty observation line would lose every second photo
                file.write(f"{photo.image_id} {pose} {photo.camera_id} {name}\n0 0 -1\n")
        # only read for the extent of the scene; the real start points come through trainer.train
        low, high = self.cameras.centres.min(axis=0), self.cameras.centres.max(axis=0)
        with (sparse / "points3D.txt").open("w", encoding="utf-8", newline="\n") as file:
            for n, point in enumerate(np.linspace(low - 1e-3, high + 1e-3, 16), 1):
                file.write(f"{n} {point[0]:.6f} {point[1]:.6f} {point[2]:.6f} 128 128 128 0\n")
        return folder


# ---- masks ----------------------------------------------------------------------------------------------------------


def label_photos(photos: Photos, indoor: bool, progress: Progress) -> None:
    """One SAM pass per photo: persons, pets and outdoors the sky. Photos that have their label file are skipped."""
    todo = [i for i in range(len(photos.items)) if not photos.label(i).is_file()]
    if not todo:
        return
    from samcloud.core.gpu_memory import release_cuda_memory
    from samcloud.engine.sam_labeler import SemanticLabeler

    prompts = [["person", "face"], ["cat", "dog"]] + ([] if indoor else [["sky"]])
    labeler = SemanticLabeler(["person", "pet", "sky"][: len(prompts)], prompts=prompts)
    try:
        for n, i in enumerate(todo, 1):
            labels, _ = labeler.label_image_scores(read_image(photos.original(i))[..., ::-1])
            write_image(photos.label(i), np.asarray(labels, np.uint8))
            progress(n / len(todo))
    finally:
        del labeler
        release_cuda_memory()


def keep_mirrors(photos: Photos, folder: Path) -> int:
    """Copy the mirror masks of the classification, which the pipeline removes; returns how many photos show a mirror."""
    from samcloud.colmap.mirror_filter import read_mirror_mask

    def keep(i: int) -> bool:
        mask = read_mirror_mask(folder, photos.items[i].name)
        if mask is None:
            return photos.mirror(i).is_file()
        if mask.any() or photos.mirror(i).is_file():  # the classification found none any more: an empty mask says so
            write_image(photos.mirror(i), mask.astype(np.uint8) * 255)
        return bool(mask.any())

    with ThreadPoolExecutor(8) as pool:
        return sum(pool.map(keep, range(len(photos.items))))


def static_share(photos: Photos, xyz: np.ndarray, unit: float, progress: Progress) -> np.ndarray:
    """Per point: in which share of the photos that see it, it lies on a person or pet (0 when rarely seen)."""
    seen, hit = np.zeros(len(xyz), np.int32), np.zeros(len(xyz), np.int32)
    for i, view, label in _views(photos, range(len(photos.items)), xyz, unit, lambda k: read_image(photos.label(k), 0), progress):
        rows, u, v = view.visible(label.shape)
        seen[rows] += 1
        hit[rows] += (label[v, u] == PERSON) | (label[v, u] == PET)
    return np.where(seen > 4, hit / np.maximum(seen, 1), 0)


def write_masks(photos: Photos, xyz: np.ndarray, unit: float, progress: Progress) -> int:
    """White = train on it, black = person or pet with a margin. Returns the number of photos with black parts.

    Kept in the picture are finds that belong to the place: a blank surface, or a portrait or clock, whose points are
    "a person" in most photos."""
    static = static_share(photos, xyz, unit, lambda p: progress(0.5 * p))

    def load(i: int) -> tuple[np.ndarray, np.ndarray]:
        return read_image(photos.label(i), 0), read_image(photos.original(i), cv2.IMREAD_GRAYSCALE)

    count = 0
    for i, view, (label, grey) in _views(photos, range(len(photos.items)), xyz, unit, load, lambda p: progress(0.5 + 0.5 * p)):
        height, width = label.shape
        margin = np.ones((max(3, round(0.02 * width)),) * 2, np.uint8)
        black = np.zeros(label.shape, bool)
        for kind in (PERSON, PET):
            found = cv2.dilate((label == kind).astype(np.uint8), margin)
            if not found.any():
                continue
            number, parts = cv2.connectedComponents(found)
            rows, u, v = view.visible(label.shape)
            part, share = parts[v, u], static[rows]
            for k in range(1, number):
                on_part = share[part == k]
                if grey[parts == k].std() >= 7 and not (len(on_part) > 5 and np.median(on_part) > 0.5):
                    black |= parts == k
        write_image(photos.mask(i), np.where(black, 0, 255).astype(np.uint8))
        count += bool(black.any())
    return count


# ---- what a photo sees ------------------------------------------------------------------------------------------------


class _View:
    """Points in front of one camera and a small depth image of them."""

    def __init__(self, points, photo: Photo, camera: tuple, unit: float) -> None:
        import torch

        width, height, fx, fy, cx, cy = camera
        self.torch, self.columns, self.lines = torch, _GRID, max(1, round(_GRID * height / width))
        pose = torch.tensor(photo.pose, dtype=torch.float32, device=points.device)
        local = points @ pose[:, :3].T + pose[:, 3]
        rows = (local[:, 2] > 0.05 * unit).nonzero()[:, 0]
        depth = local[rows, 2]
        u = (local[rows, 0] / depth * fx + cx) / width   # 0..1
        v = (local[rows, 1] / depth * fy + cy) / height
        inside = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        self.rows, self.u, self.v, self.depth = rows[inside], u[inside], v[inside], depth[inside]
        self.cell = (self.v * self.lines).long() * self.columns + (self.u * self.columns).long()
        nearest = torch.full((self.lines * self.columns,), torch.inf, device=points.device)
        nearest.scatter_reduce_(0, self.cell, self.depth, "amin")
        # one cell wider: a loose front surface still hides what is behind it
        self.nearest = -torch.nn.functional.max_pool2d(-nearest.view(1, 1, self.lines, self.columns), 3, 1, 1)[0, 0]
        self.front = self.depth < self.nearest.view(-1)[self.cell] * 1.05 + 0.03 * unit

    def visible(self, shape: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(point rows, column, line) of the points this photo shows, for an image of ``shape``."""
        u, v = (self.u[self.front] * shape[1]).long(), (self.v[self.front] * shape[0]).long()
        return self.rows[self.front].cpu().numpy(), u.cpu().numpy(), v.cpu().numpy()


def _views(photos: Photos, chosen, xyz: np.ndarray, unit: float, load: Callable, progress: Progress) -> Iterator[tuple]:
    """(photo index, _View, loaded image data) for every chosen photo; files are read in parallel, ahead of the GPU."""
    import torch

    from samcloud.core.gpu_memory import release_cuda_memory

    points = torch.tensor(np.asarray(xyz, np.float32), device="cuda" if torch.cuda.is_available() else "cpu")
    chosen = list(chosen)
    try:
        with ThreadPoolExecutor(8) as pool:
            for start in range(0, len(chosen), _BATCH):
                batch = chosen[start:start + _BATCH]
                for i, data in zip(batch, pool.map(load, batch)):
                    yield i, _View(points, photos.items[i], photos.camera(i), unit), data
                progress(min(1.0, (start + _BATCH) / len(chosen)))
    finally:
        del points
        release_cuda_memory()


def visibility(photos: Photos, chosen: list[int], xyz: np.ndarray, unit: float) -> np.ndarray:
    """Bool, chosen photos x points."""
    table = np.zeros((len(chosen), len(xyz)), bool)
    for row, (_, view, _) in enumerate(_views(photos, chosen, xyz, unit, lambda k: None, lambda p: None)):
        table[row, view.visible((1, 1))[0]] = True
    return table


# ---- start points -----------------------------------------------------------------------------------------------------


def base_points(cloud: np.ndarray, near: np.ndarray, focal: float, spacing: float) -> np.ndarray:
    return cloud[voxel_first(cloud, local_spacing(near, focal, spacing))]


def drop_sky_fringe(photos: Photos, xyz: np.ndarray, unit: float, progress: Progress) -> np.ndarray:
    """True for points that are not sky in most photos showing them."""
    seen, sky = np.zeros(len(xyz), np.int32), np.zeros(len(xyz), np.int32)
    for _, view, label in _views(photos, photos.train, xyz, unit, lambda k: read_image(photos.label(k), 0), progress):
        rows, u, v = view.visible(label.shape)
        seen[rows] += 1
        sky[rows] += label[v, u] == SKY
    return sky <= 0.5 * np.maximum(seen, 1)


def _spread(inverse, known, open_):
    """Fill ``open_`` cells of an inverse depth image from the ``known`` ones, smoothly (exact for planes)."""
    import torch
    import torch.nn.functional as F

    usable = (known | open_).float()
    if min(inverse.shape) > 8:  # start from a coarser solution
        weight = known.float()[None, None]
        total = F.avg_pool2d(weight, 2, ceil_mode=True)
        small = F.avg_pool2d(inverse[None, None] * weight, 2, ceil_mode=True) / total.clamp(min=1e-6)
        room = F.max_pool2d(usable[None, None], 2, ceil_mode=True) > 0
        guess = _spread(small[0, 0], total[0, 0] > 0, (room & (total == 0))[0, 0])
        guess = F.interpolate(guess[None, None], size=inverse.shape, mode="nearest")[0, 0]
        inverse = torch.where(known, inverse, guess)
    kernel = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=torch.float32, device=inverse.device)[None, None]
    share = F.conv2d(usable[None, None], kernel, padding=1).clamp(min=1e-6)
    for _ in range(60):
        mean = (F.conv2d((inverse * usable)[None, None], kernel, padding=1) / share)[0, 0]
        inverse = torch.where(open_, mean, inverse)
    return inverse


def fill_holes(photos: Photos, xyz: np.ndarray, unit: float, reach: float, spacing: float, progress: Progress,
               limit: int = 600) -> np.ndarray:
    """Points on surfaces the cloud misses (blank walls), where at least three places agree and no photo looks through."""
    import torch

    chosen = photos.train[:: max(1, len(photos.train) // limit)]
    found, origin = [], []
    for i, view, label in _views(photos, chosen, xyz, unit, lambda k: read_image(photos.label(k), 0), lambda p: progress(0.6 * p)):
        label = torch.tensor(cv2.resize(label, (view.columns, view.lines), interpolation=cv2.INTER_NEAREST), device=view.nearest.device)
        known = torch.isfinite(view.nearest)
        open_ = ~known & (label != SKY)
        if open_.float().mean() < 0.003 or not known.any():
            continue
        inverse = _spread(torch.where(known, 1 / view.nearest, torch.zeros_like(view.nearest)), known, open_)
        rows, columns = (open_ & (label == 0) & (inverse > 1 / reach)).nonzero().T
        depth = 1 / inverse[rows, columns]
        width, height, fx, fy, cx, cy = photos.camera(i)
        local = torch.stack([((columns + 0.5) / view.columns * width - cx) / fx * depth,
                             ((rows + 0.5) / view.lines * height - cy) / fy * depth, depth], 1)
        pose = torch.tensor(photos.items[i].pose, dtype=torch.float32, device=local.device)
        found.append(((local - pose[:, 3]) @ pose[:, :3]).cpu().numpy())
        origin.append(np.full(len(rows), i))
    if not found:
        return np.empty((0, 3), np.float32)
    points, origin = np.concatenate(found), np.concatenate(origin)
    centres = photos.cameras.centres
    _, place = np.unique(np.round(centres / (0.05 * unit)).astype(np.int64), axis=0, return_inverse=True)
    if not len(points):
        return np.empty((0, 3), np.float32)
    # agreement: the same 15 cm block was filled from three different places
    block = np.floor((points - points.min(axis=0)) / (0.15 * unit)).astype(np.int64)
    key = (block[:, 0] << 42) | (block[:, 1] << 21) | block[:, 2]
    pairs = np.unique(np.stack([key, place.ravel()[origin]], 1), axis=0)
    blocks, votes = np.unique(pairs[:, 0], return_counts=True)
    points = points[votes[np.searchsorted(blocks, key)] >= 3]
    if not len(points):
        return points
    points = points[voxel_first(points, spacing)]
    # free space: a filled point must not stand in front of a surface that photos really see
    inside, crossed = np.zeros(len(points), np.int32), np.zeros(len(points), np.int32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    solid, added = torch.tensor(xyz, dtype=torch.float32, device=device), torch.tensor(points, dtype=torch.float32, device=device)
    for n, i in enumerate(chosen):
        behind = _View(solid, photos.items[i], photos.camera(i), unit)
        view = _View(added, photos.items[i], photos.camera(i), unit)
        surface = behind.nearest.view(-1)[view.cell]
        rows = view.rows.cpu().numpy()
        inside[rows] += 1
        crossed[rows] += (torch.isfinite(surface) & (view.depth < 0.9 * surface - 0.05 * unit)).cpu().numpy()
        progress(0.6 + 0.4 * (n + 1) / len(chosen))
    return points[crossed <= 0.15 * np.maximum(inside, 1)]


def shell(centre: np.ndarray, radius: float, degrees: float) -> np.ndarray:
    """Even points on a sphere, about ``degrees`` apart."""
    count = int(41_253 / degrees**2)
    n = np.arange(count) + 0.5
    z, turn = 1 - 2 * n / count, np.pi * (1 + 5**0.5) * n
    ring = np.sqrt(1 - z * z)
    return (centre + radius * np.stack([ring * np.cos(turn), ring * np.sin(turn), z], 1)).astype(np.float32)


def colour_points(photos: Photos, xyz: np.ndarray, unit: float, even: bool, progress: Progress) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(colour uint8, number of training photos that show the point, share of them where it is sky)."""
    import torch

    def load(i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        photo = read_image(photos.even_photo(i) if even else photos.original(i))
        size = (max(1, photo.shape[1] // 2), max(1, photo.shape[0] // 2))
        return (cv2.resize(photo, size, interpolation=cv2.INTER_AREA)[..., ::-1].copy(),
                cv2.resize(read_image(photos.mask(i), 0), size, interpolation=cv2.INTER_AREA),
                cv2.resize(read_image(photos.label(i), 0), size, interpolation=cv2.INTER_NEAREST))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    total, weight = torch.zeros(len(xyz), 3, device=device), torch.zeros(len(xyz), device=device)
    seen, sky = torch.zeros(len(xyz), device=device), torch.zeros(len(xyz), device=device)
    for _, view, (photo, mask, label) in _views(photos, photos.train, xyz, unit, load, progress):
        front = view.front
        u, v = (view.u[front] * photo.shape[1]).long(), (view.v[front] * photo.shape[0]).long()
        good = torch.tensor(mask, device=device)[v, u] > 254
        rows, u, v = view.rows[front][good], u[good], v[good]
        near = 1 / view.depth[front][good].clamp(min=0.3 * unit) ** 2  # the nearest photo is the sharpest
        total[rows] += torch.tensor(photo, device=device)[v, u].float() * near[:, None]
        weight[rows] += near
        seen[rows] += 1
        sky[rows] += (torch.tensor(label, device=device)[v, u] == SKY).float()
    colour = (total / weight.clamp(min=1e-12)[:, None]).round().clamp(0, 255).byte().cpu().numpy()
    return colour, seen.int().cpu().numpy(), (sky / seen.clamp(min=1)).cpu().numpy()


def save_points(path: Path, xyz: np.ndarray, rgb: np.ndarray, shell_from: int) -> None:
    """``size``: mean distance to the three nearest points, the size a splat starts with."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    xyz = np.asarray(xyz, np.float32)
    apart = cKDTree(xyz).query(xyz, k=4, workers=-1)[0][:, 1:]
    size = np.sqrt(np.maximum((apart**2).mean(axis=1), 1e-7)).astype(np.float32)
    with temporary.open("wb") as file:
        np.savez(file, xyz=xyz, rgb=rgb, size=size, shell_from=shell_from)
    os.replace(temporary, path)


def start_points(photos: Photos, base: np.ndarray, filled: np.ndarray, target: Path, *, unit: float, indoor: bool,
                 radius: float, even: bool, limit: int, progress: Progress) -> dict[str, int]:
    """Colour ``base`` + ``filled`` + background shell, keep what two photos show, write ``target``."""
    parts = [base, filled]
    if not indoor:
        centre = np.median(photos.cameras.centres, axis=0)
        parts += [shell(centre, radius, 0.2), shell(centre, radius, 0.5)]
    ends = np.cumsum([len(part) for part in parts])
    xyz = np.concatenate(parts).astype(np.float32)
    rgb, seen, sky = colour_points(photos, xyz, unit, even, progress)
    keep = seen >= 2
    scene_end = ends[1]
    if not indoor:
        keep[:scene_end] &= sky[:scene_end] <= 0.5
        keep[scene_end:ends[2]] &= sky[scene_end:ends[2]] <= 0.5   # fine shell: distant buildings and trees
        keep[ends[2]:] &= sky[ends[2]:] > 0.5                      # coarse shell: sky
        fine = scene_end + np.flatnonzero(keep[scene_end:ends[2]])
        room = int(EXTRA_SHARE * limit)
        if len(fine) > room:
            keep[np.random.default_rng(0).permutation(fine)[room:]] = False
    chosen = np.flatnonzero(keep)
    if len(chosen) > limit:  # the estimate was a little low: thin the scene evenly
        inside = chosen[chosen < scene_end]
        drop = np.random.default_rng(0).permutation(inside)[: len(chosen) - limit]
        keep[drop] = False
        chosen = np.flatnonzero(keep)
    if len(chosen) < 1000:
        raise SplatError("splat.error.no_points", "The photos show too few points of the dense cloud")
    save_points(target, xyz[chosen], rgb[chosen], int(np.searchsorted(chosen, scene_end)))
    return {"cloud": int((chosen < ends[0]).sum()), "filled": int(((chosen >= ends[0]) & (chosen < scene_end)).sum()),
            "background": int((chosen >= scene_end).sum())}


def write_even_photos(photos: Photos, gains: dict[str, list[float]], progress: Progress) -> None:
    """Training photos with one common exposure: three gains per photo in linear light."""
    steps = np.arange(256) / 255.0
    linear = np.where(steps <= 0.04045, steps / 12.92, ((steps + 0.055) / 1.055) ** 2.4)

    def write(i: int) -> None:
        photo = read_image(photos.original(i))
        light = linear[:, None] * np.array(gains[str(i)])
        table = np.where(light <= 0.0031308, light * 12.92, 1.055 * np.maximum(light, 1e-6) ** (1 / 2.4) - 0.055)
        table = (np.clip(table, 0, 1) * 255 + 0.5).astype(np.uint8)[:, ::-1]  # OpenCV order
        write_image(photos.even_photo(i), cv2.merge([cv2.LUT(photo[..., c], table[:, c]) for c in range(3)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 98])

    with ThreadPoolExecutor(8) as pool:
        for n, _ in enumerate(pool.map(write, photos.train), 1):
            progress(n / len(photos.train))
