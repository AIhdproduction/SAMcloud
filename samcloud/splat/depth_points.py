# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Points on surfaces the stereo cloud misses, from MoGe-2 depth (MIT) of the training photos.

Only for projects whose own depth step used a model that forbids commercial use (Depth Anything V2 Large): its points
must not get into a splat that may be used commercially. The depth of every photo is scaled to the stereo cloud, the
photos are brought to agree with each other, and only what at least two photos confirm and no majority looks through
is kept. Works in metres around the middle of the cameras.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from samcloud.splat import scene

SIZE = 616          # longest side of the depth images
CELLS = 11          # the correction of a photo is a smooth field of so many cells
GRID = 154          # depth images for the comparison of the photos
FAR_M = 30.0        # beyond, a depth estimate says too little
HALF_BOX_M = 390.0  # 16 bits per axis at 12 mm
KEEP_FREE_GB = 3.0  # graphics memory for the other programs
MAX_PHOTOS = 3000   # shortcut: more photos do not fit a 24 GB card at once, take blocks of photos if that is ever needed


def available() -> str | None:
    """None when MoGe-2 can run, else the reason."""
    from samcloud.colmap.depth_prior import availability

    return availability({"provider": "moge2", "model": "large"})


def _predict(photos: scene.Photos, chosen: list[int], shape: tuple[int, int], progress: Callable[[float], None]) -> np.ndarray:
    """MoGe-2 depth of the chosen photos, 0 on persons and pets and where the model says "invalid"."""
    from samcloud.colmap.depth_prior import MoGe2Provider
    from samcloud.core.gpu_memory import release_cuda_memory

    model = MoGe2Provider("large")
    found = np.zeros((len(chosen), *shape), np.float16)

    def load(i: int) -> tuple[np.ndarray, np.ndarray]:
        label = cv2.resize(scene.read_image(photos.label(i), 0), shape[::-1], interpolation=cv2.INTER_NEAREST)
        body = ((label == scene.PERSON) | (label == scene.PET)).astype(np.uint8)
        return scene.read_image(photos.original(i)), cv2.dilate(body, np.ones((13, 13), np.uint8)) > 0

    try:
        with ThreadPoolExecutor(4) as pool:
            for first in range(0, len(chosen), 32):
                part = chosen[first:first + 32]
                for row, (i, (image, body)) in enumerate(zip(part, pool.map(load, part)), first):
                    width, _, fx = photos.camera(i)[:3]
                    depth = model.predict(image, float(np.degrees(2 * np.arctan(width / (2 * fx)))))
                    depth = cv2.resize(depth, shape[::-1], interpolation=cv2.INTER_NEAREST)
                    found[row] = np.where(body | (depth > 1000), 0, depth)
                progress(min(1.0, (first + 32) / len(chosen)))
    finally:
        del model
        release_cuda_memory()
    return found


def depth_points(photos: scene.Photos, cloud: np.ndarray, unit: float, spacing_m: float, progress: Callable[[float], None]) -> np.ndarray:
    """Points (cloud units) next to the stereo ``cloud``, about ``spacing_m`` apart, coarser on far surfaces."""
    import torch

    from samcloud.core.gpu_memory import release_cuda_memory

    chosen = photos.train[:: -(-len(photos.train) // MAX_PHOTOS)]
    width, height = photos.camera(chosen[0])[:2]
    shape = (round(SIZE * min(1, height / width)), round(SIZE * min(1, width / height)))
    depth = _predict(photos, chosen, shape, lambda p: progress(0.6 * p))
    on_card = torch.cuda.is_available()
    try:
        if on_card:  # blocks of ever new sizes: without a limit Windows moves them to the slow shared memory instead of freeing
            free, total = torch.cuda.mem_get_info()
            torch.cuda.set_per_process_memory_fraction(max(0.1, (torch.cuda.memory_reserved() + free - KEEP_FREE_GB * 2**30) / total))
        with torch.no_grad():
            return _Agreement(photos, chosen, depth, cloud, unit).points(spacing_m, lambda p: progress(0.6 + 0.4 * p))
    finally:
        release_cuda_memory()
        if on_card:
            torch.cuda.set_per_process_memory_fraction(1.0)


class _Agreement:
    """Depth images on the graphics card with one smooth correction (log) per photo."""

    def __init__(self, photos: scene.Photos, chosen: list[int], depth: np.ndarray, cloud: np.ndarray, unit: float) -> None:
        import torch

        self.torch, self.device = torch, "cuda" if torch.cuda.is_available() else "cpu"
        self.unit, self.count, self.shape = unit, len(chosen), depth.shape[1:]
        centres = photos.cameras.centres[chosen]
        self.middle = np.median(centres, axis=0)
        self.depth = torch.tensor(depth, device=self.device)
        pose = np.stack([photos.items[i].pose for i in chosen])
        turn = pose[:, :, :3]
        shift = (pose[:, :, 3] + turn @ self.middle) / unit
        self.turn, self.shift = (torch.tensor(value, dtype=torch.float32, device=self.device) for value in (turn, shift))
        self.centre = -(self.turn.transpose(1, 2) @ self.shift[..., None])[..., 0]
        table = np.array([photos.camera(i) for i in chosen], float)
        lines, columns = self.shape
        table[:, [2, 4]] *= (columns / table[:, 0])[:, None]
        table[:, [3, 5]] *= (lines / table[:, 1])[:, None]
        self.lens = torch.tensor(table[:, 2:], dtype=torch.float32, device=self.device)
        self.grid = (max(1, round(GRID * lines / SIZE)), max(1, round(GRID * columns / SIZE)))
        near = np.asarray(cloud, float) - self.middle
        near = torch.tensor(near / unit, dtype=torch.float32, device=self.device)
        self.cloud = near[(near.abs() < HALF_BOX_M).all(1)]
        self.field = torch.zeros(self.count, CELLS, CELLS, device=self.device)
        v, u = torch.meshgrid(torch.arange(lines, device=self.device) + 0.5, torch.arange(columns, device=self.device) + 0.5, indexing="ij")
        self.u, self.v = u, v
        _, self.place = np.unique(np.round(centres / (0.05 * unit)).astype(np.int64), axis=0, return_inverse=True)

    def own(self, i: int):
        """Corrected depth image of a photo in metres, 0 = unknown."""
        field = self.torch.nn.functional.interpolate(self.field[i][None, None], self.shape, mode="bilinear", align_corners=True)
        return self.depth[i].float() * self.torch.exp(field[0, 0])

    def lift(self, i: int, step: int):
        """(points, depths, mask) of every ``step``-th pixel."""
        part = (slice(step // 2, None, step),) * 2
        depth, (fx, fy, cx, cy) = self.own(i)[part], self.lens[i]
        local = self.torch.stack([(self.u[part] - cx) / fx * depth, (self.v[part] - cy) / fy * depth, depth], -1)
        known = depth > 0
        return ((local - self.shift[i]) @ self.turn[i])[known], depth[known], known

    def project(self, i: int, xyz, shape: tuple[int, int]):
        """(rows, cell line, cell column, depth) of the points inside the photo, for an image of ``shape``."""
        local = xyz @ self.turn[i].T + self.shift[i]
        rows = (local[:, 2] > 0.1).nonzero()[:, 0]
        local, (fx, fy, cx, cy) = local[rows], self.lens[i]
        u, v = local[:, 0] / local[:, 2] * fx + cx, local[:, 1] / local[:, 2] * fy + cy
        inside = (u >= 0) & (u < self.shape[1]) & (v >= 0) & (v < self.shape[0])
        # on the graphics card the last value below the size can be rounded up to it
        line = (v[inside] * shape[0] / self.shape[0]).long().clamp(max=shape[0] - 1)
        column = (u[inside] * shape[1] / self.shape[1]).long().clamp(max=shape[1] - 1)
        return rows[inside], line, column, local[inside, 2]

    def ratios(self, i: int, xyz, own):
        """(cell of the correction field, log ratio) of points against the photo's own depth ``own`` (size of the grid)."""
        torch = self.torch
        _, v, u, depth = self.project(i, xyz, self.grid)
        mine = own[v, u]
        ratio = torch.log(depth / mine.clamp(min=0.05))
        good = (mine > 0) & (ratio.abs() < 0.12)
        return (v[good] * CELLS // self.grid[0]) * CELLS + u[good] * CELLS // self.grid[1], ratio[good]

    def small(self, i: int):
        step = self.torch.nn.functional.interpolate(self.own(i)[None, None], self.grid, mode="nearest")
        return step[0, 0]

    def scale(self, sample) -> None:
        """One factor per photo from the front surface of the stereo cloud; without enough of it from photos of the same place."""
        torch, found = self.torch, np.full(self.count, np.nan)
        for i in range(self.count):
            _, v, u, depth = self.project(i, sample, self.grid)
            front = torch.full((self.grid[0] * self.grid[1],), torch.inf, device=self.device)
            front.scatter_reduce_(0, v * self.grid[1] + u, depth, "amin")
            mine = self.small(i).view(-1)
            good = torch.isfinite(front) & (mine > 0)
            if int(good.sum()) >= 300:
                found[i] = float(torch.log(front[good] / mine[good]).median())
        if np.isnan(found).all():
            raise scene.SplatError("splat.error.no_points", "The depth of the photos does not fit the cloud")
        overall = np.nanmedian(found)
        for i in np.flatnonzero(np.isnan(found)):
            same = found[(self.place.ravel() == self.place.ravel()[i])]
            found[i] = np.nanmedian(same) if np.isfinite(same).any() else overall
        self.field += torch.tensor(found, dtype=torch.float32, device=self.device)[:, None, None]

    def agree(self, sample, progress: Callable[[float], None], rounds: int = 6) -> float:
        """Photos follow the stereo cloud where it is, elsewhere the surfaces the other photos see. Returns the last median gap."""
        torch, pool = self.torch, self.torch.nn.functional.avg_pool2d
        gap = 0.0
        for turn in range(rounds):
            parts = [self.lift(i, 8)[0] for i in range(self.count)]
            source = torch.repeat_interleave(torch.arange(self.count, device=self.device), torch.tensor([len(p) for p in parts], device=self.device))
            others, changed, gaps = torch.cat(parts), self.field.clone(), []
            for i in range(self.count):
                near = ((others - self.centre[i]).square().sum(1) < 64) & (source != i)
                own, total, weight = self.small(i), 0.0, 0.0
                for xyz, enough, trust in ((others[near], 200, 1.0), (sample, 60, 4.0)):
                    cell, ratio = self.ratios(i, xyz, own)
                    number = torch.bincount(cell, minlength=CELLS * CELLS).float()
                    mean = torch.zeros(CELLS * CELLS, device=self.device).scatter_add_(0, cell, ratio) / number.clamp(min=1)
                    share = number.clamp(max=enough) / enough * trust
                    total, weight = total + mean * share, weight + share
                    if trust == 1.0 and len(ratio):
                        gaps.append(ratio.abs().median())
                smooth = [pool(value.view(1, 1, CELLS, CELLS), 3, 1, 1)[0, 0] for value in (total, weight)]
                changed[i] += 0.6 * smooth[0] / (smooth[1] + 0.05)
            self.field = changed
            gap = float(torch.stack(gaps).median()) if gaps else 0.0
            print(f"Depth of the photos, round {turn + 1}: median gap {100 * gap:.1f} %", flush=True)
            progress((turn + 1) / rounds)
        return gap

    def _key(self, xyz, size, level):
        cell = self.torch.floor((xyz + HALF_BOX_M) / size[:, None]).long()
        return (level << 48) | (cell[:, 0] << 32) | (cell[:, 1] << 16) | cell[:, 2]

    def _sum(self, keys, values):
        unique, index = self.torch.unique(keys, return_inverse=True)
        return unique, self.torch.zeros(len(unique), values.shape[1], dtype=values.dtype, device=self.device).index_add_(0, index, values)

    def collect(self, voxel: float, progress: Callable[[float], None]):
        """(points, cell size) of all photos in voxels; surfaces seen from afar get coarser ones. Lonely voxels are dropped."""
        torch, waiting, kept = self.torch, [], None
        for i in range(self.count):
            xyz, depth, _ = self.lift(i, 2)
            good = (depth < FAR_M) & (xyz.abs() < HALF_BOX_M).all(1)
            xyz, depth = xyz[good], depth[good]
            level = torch.ceil(torch.log2((2 * depth / self.lens[i, 0] / voxel).clamp(min=1))).long()
            weight = 1 / depth.clamp(min=0.4).double()[:, None] ** 2
            keys, sums = self._sum(self._key(xyz, voxel * 2.0**level, level), torch.cat([xyz.double() * weight, weight], 1))
            waiting.append((keys, torch.cat([sums, torch.ones(len(keys), 1, dtype=torch.float64, device=self.device)], 1)))
            if len(waiting) == 64 or i == self.count - 1:
                parts = waiting + ([kept] if kept else [])
                kept, waiting = self._sum(torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])), []
                progress((i + 1) / self.count)
        keys, sums = kept
        level = keys >> 48
        size, xyz, seen = voxel * 2.0**level, (sums[:, :3] / sums[:, 3:4]).float(), sums[:, 4]
        _, index = torch.unique(self._key(xyz, 2 * size, level), return_inverse=True)
        blocks = int(index.max()) + 1
        support = torch.zeros(blocks, dtype=torch.float64, device=self.device).index_add_(0, index, seen)[index]
        most = torch.zeros(blocks, dtype=torch.float64, device=self.device).scatter_reduce_(0, index, seen, "amax")[index]
        good = (support >= 3) & (seen >= 0.12 * most)  # thin noise beside the well-seen layer
        xyz, size, weight, fine = xyz[good], size[good], sums[good, 3:4].float(), level[good] == 0
        if fine.any():
            xyz[fine] = self.flatten(xyz[fine], weight[fine])
        return xyz, size

    def flatten(self, xyz, weight):
        """Pull points onto the local mean plane; cells that are not flat stay as they are."""
        torch = self.torch
        for width in (0.3, 0.2, 0.14):
            move, times = torch.zeros_like(xyz), torch.zeros(len(xyz), 1, device=self.device)
            for shift in ((0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)):
                offset = torch.tensor(shift, device=self.device) * width
                keys = self._key(xyz + offset, torch.full((len(xyz),), width, device=self.device), torch.zeros(len(xyz), dtype=torch.long, device=self.device))
                _, index = torch.unique(keys, return_inverse=True)
                number = int(index.max()) + 1
                total = torch.zeros(number, 1, device=self.device).index_add_(0, index, weight)
                away = xyz - (torch.zeros(number, 3, device=self.device).index_add_(0, index, xyz * weight) / total)[index]
                spread = torch.stack([torch.zeros(number, device=self.device).index_add_(0, index, away[:, a] * away[:, b] * weight[:, 0])
                                      for a in range(3) for b in range(3)], 1).view(number, 3, 3) / total[..., None]
                values, axes = (torch.cat(t) for t in zip(*[torch.linalg.eigh(part) for part in spread.split(20_000)]))
                flat = (values[:, 0].clamp(min=0).sqrt() < 0.45 * values[:, 1].clamp(min=1e-9).sqrt()) & (torch.bincount(index, minlength=number) > 12)
                normal, use = axes[:, :, 0][index], flat[index].float()[:, None]
                move -= (away * normal).sum(1, keepdim=True) * normal * use
                times += use
            xyz = xyz + move / times.clamp(min=1)
        return xyz

    def confirmed(self, xyz, progress: Callable[[float], None]):
        """True where at least two photos show the point and not more photos look through it."""
        torch = self.torch
        seen, through = (torch.zeros(len(xyz), dtype=torch.int32, device=self.device) for _ in range(2))
        for i in range(self.count):
            rows, v, u, depth = self.project(i, xyz, self.shape)
            mine = self.own(i)[v, u]
            ratio = torch.log(depth / mine.clamp(min=0.05))
            through[rows[(mine > 0) & (ratio < -0.1)]] += 1
            seen[rows[(mine > 0) & (ratio.abs() < 0.05)]] += 1
            if i % 64 == 0:
                progress(i / self.count)
        return (seen >= 2) & (seen >= through)

    def beside_cloud(self, xyz, reach: float):
        """True for points next to the stereo cloud, which is more exact."""
        torch = self.torch

        def keys(points):
            zero = torch.zeros(len(points), dtype=torch.long, device=self.device)
            return self._key(points, torch.full((len(points),), reach, device=self.device), zero)

        have, beside = torch.unique(keys(self.cloud)), torch.zeros(len(xyz), dtype=torch.bool, device=self.device)
        steps = (-0.6 * reach, 0.0, 0.6 * reach)
        for shift in ((x, y, z) for x in steps for y in steps for z in steps):
            beside |= torch.isin(keys(xyz + torch.tensor(shift, device=self.device)), have)
        return beside

    def points(self, spacing: float, progress: Callable[[float], None]) -> np.ndarray:
        torch = self.torch
        sample = self.cloud[torch.randperm(len(self.cloud), device=self.device)[:3_000_000]]
        self.scale(sample)
        progress(0.1)
        self.agree(sample, lambda p: progress(0.1 + 0.6 * p))
        xyz, _ = self.collect(spacing, lambda p: progress(0.7 + 0.1 * p))
        if len(self.cloud):
            xyz = xyz[~self.beside_cloud(xyz, max(0.05, 2 * spacing))]
        if len(xyz):
            xyz = xyz[self.confirmed(xyz, lambda p: progress(0.8 + 0.2 * p))]
        return (xyz.double().cpu().numpy() * self.unit + self.middle).astype(np.float32)
