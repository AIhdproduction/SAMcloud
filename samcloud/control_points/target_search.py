# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Search the whole photos for survey targets and merge the finds to 3D candidates of the aligned model.

The detector of :mod:`targets` looks into small predicted windows; on whole photos its blobs give hundreds of false finds.
Here a find needs the pattern all black-and-white targets share: around the centre two bright and two dark sectors, seen
on several circles in the same direction. Round targets have a dark dot in an even white ring. What remains wrong (flowers, tiles, markings) rarely sits on the surface of the
model at the same place in photo after photo.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np

RADII = (3.0, 4.5, 6.5, 9.0, 13.0, 18.0, 26.0)
SCALES = (1.0, 0.7, 0.5, 0.35, 0.25)  # large overexposed targets have a blurred centre and only show in a smaller picture
MIN_RINGS = 3
MIN_CONTRAST = 18.0  # grey values; white paint on bright ground in the sun has no more
SATURATION_LIMIT = 100.0  # the bright sectors of a target are white
MAX_PER_PHOTO = 400  # grass of a large photo gives hundreds
WORKERS = 4  # each holds one photo with its filters in memory
PLAIN_DOT = 0.7  # holes, pipes and lids look like a dot without a code
CLUSTER_PX = 25.0  # how far the surface of the sparse points may put the same target apart
INLIER_PX = 3.0
MIN_PHOTOS = 3

_ANGLES = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
_COSINES, _SINES = np.cos(_ANGLES).astype(np.float32), np.sin(_ANGLES).astype(np.float32)
_SECOND_HARMONIC = np.exp(-2j * _ANGLES).astype(np.complex64)


class TargetCandidate(NamedTuple):
    xyz: np.ndarray  # model units
    observations: list[dict[str, Any]]
    visible: int  # photos that show this place
    score: float  # 0..1: pattern quality times how regularly it was found


def find_patterns(image: np.ndarray) -> np.ndarray:
    """(N, 5) finds of a BGR or grey photo: u, v (COLMAP convention), quality 0..1, radius in pixels, 1 for a round target; best first."""
    colour = image if image.ndim == 3 else None
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if colour is not None else image
    saturation = cv2.cvtColor(colour, cv2.COLOR_BGR2HSV)[:, :, 1] if colour is not None else None
    found = []
    for scale in SCALES:
        if scale != 1.0:
            size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
            if min(size) < 64:
                break
            level = cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
            level_saturation = None if saturation is None else cv2.resize(saturation, size, interpolation=cv2.INTER_AREA)
        else:
            level, level_saturation = grey, saturation
        finds = np.vstack((_find_at_scale(level, level_saturation, recentre=scale <= 0.5), _find_dots(level, level_saturation)))
        finds[:, :2] = (finds[:, :2] + 0.5) / scale
        finds[:, 3] /= scale
        found.append(finds)
    result = np.vstack(found) if found else np.zeros((0, 5))
    result = result[np.argsort(-result[:, 2], kind="stable")]
    kept: list[int] = []
    if len(result):
        from scipy.spatial import cKDTree

        tree = cKDTree(result[:, :2])
        free = np.ones(len(result), dtype=bool)
        for index in range(len(result)):
            if free[index]:
                kept.append(index)
                free[tree.query_ball_point(result[index, :2], max(4.0, 0.5 * result[index, 3]))] = False
                if len(kept) >= MAX_PER_PHOTO:
                    break
    result = result[kept]
    for row in result:
        if row[4]:
            row[:2] = _dot_centre(grey, row[0], row[1], row[3])
        else:
            row[:2] = _refine(grey, row[0], row[1], row[3])
    return result


def _middle_by_symmetry(smooth: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Overexposed sectors flow together in the middle, the saddle then lies at the notch beside it: move to the point of symmetry."""
    best, best_x, best_y = np.full(len(xs), -np.inf), xs, ys
    turn = _SECOND_HARMONIC[::2]
    for reach, directions in ((0.0, 1), (1.5, 8), (3.0, 8)):
        for angle in np.arange(directions) * (2.0 * np.pi / directions):
            x, y = xs + np.float32(reach * np.cos(angle)), ys + np.float32(reach * np.sin(angle))
            score = np.zeros(len(xs))
            for radius in (4.5, 7.0):
                values = _circle(smooth, x, y, radius, step=2)
                values -= values.mean(axis=1, keepdims=True)
                variance = (values ** 2).mean(axis=1) + 1e-6
                score += 2.0 * np.abs((values * turn).mean(axis=1)) ** 2 / variance + (values * np.roll(values, 8, axis=1)).mean(axis=1) / variance
            better = score > best
            best, best_x, best_y = np.where(better, score, best), np.where(better, x, best_x), np.where(better, y, best_y)
    return best_x, best_y


def _find_at_scale(grey: np.ndarray, saturation: np.ndarray | None, *, recentre: bool = False) -> np.ndarray:
    smooth = cv2.GaussianBlur(grey, (0, 0), 1.2).astype(np.float32)
    ixx, iyy = cv2.Sobel(smooth, cv2.CV_32F, 2, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 2)
    saddle = cv2.Sobel(smooth, cv2.CV_32F, 1, 1) ** 2 - ixx * iyy
    del ixx, iyy
    ys, xs = np.nonzero((saddle == cv2.dilate(saddle, np.ones((7, 7), np.uint8))) & (saddle > 100.0))
    inside = (xs > 8) & (ys > 8) & (xs < grey.shape[1] - 8) & (ys < grey.shape[0] - 8)
    xs, ys = xs[inside].astype(np.float32), ys[inside].astype(np.float32)
    if not len(xs):
        return np.zeros((0, 5))
    # Quick look at two circles first: every target that three circles can confirm shows on one of them.
    likely = np.zeros(len(xs), dtype=bool)
    for radius in (4.5, 9.0):
        values = _circle(smooth, xs, ys, radius, step=4)
        values -= values.mean(axis=1, keepdims=True)
        power = (values ** 2).sum(axis=1)
        across = (values[:, 0] - values[:, 2] + values[:, 4] - values[:, 6]) ** 2 + (values[:, 1] - values[:, 3] + values[:, 5] - values[:, 7]) ** 2
        likely |= (across > 1.4 * power) & (power > 2.0 * MIN_CONTRAST ** 2 * 0.8)
    xs, ys = xs[likely], ys[likely]
    if recentre and len(xs):
        xs, ys = _middle_by_symmetry(smooth, xs, ys)
    count = len(xs)
    best_run, run = np.zeros(count, dtype=int), np.zeros(count, dtype=int)
    best_quality, total, radius_at = np.zeros(count), np.zeros(count), np.zeros(count)
    phase_before = np.zeros(count)
    narrow, wide, best_change = np.zeros(count), np.zeros(count), np.zeros(count)
    alive = np.arange(count)
    for step, radius in enumerate(RADII):
        if not len(alive):
            break
        values = _circle(smooth, xs[alive], ys[alive], radius)
        centred = values - values.mean(axis=1, keepdims=True)
        variance = (centred ** 2).mean(axis=1) + 1e-6
        harmonic = (centred * _SECOND_HARMONIC).mean(axis=1)
        share = 2.0 * np.abs(harmonic) ** 2 / variance
        symmetry = (centred * np.roll(centred, 16, axis=1)).mean(axis=1) / variance
        good = (share > 0.5) & (symmetry > 0.6) & (2.0 * np.sqrt(variance) > MIN_CONTRAST)
        phase = np.angle(harmonic)
        same = np.abs(np.angle(np.exp(1j * (phase - phase_before[alive])))) < 0.5
        going_on = good & same & (run[alive] > 0)
        # 0.68 (narrow triangles) to 0.81 (squares) is what an ideal target reaches
        quality = np.minimum(1.0, share / 0.7) * np.clip(symmetry, 0.0, 1.0)
        total[alive] = np.where(good, np.where(going_on, total[alive], 0.0) + quality, 0.0)
        run[alive] = np.where(good, np.where(going_on, run[alive], 0) + 1, 0)
        phase_before[alive] = phase
        # Bright share of the circle: constant for the sectors of a target, smaller with every circle for a line.
        bright = (values > (values.max(axis=1, keepdims=True) + values.min(axis=1, keepdims=True)) / 2.0).mean(axis=1)
        change = (wide - narrow)[alive]  # up to the circle before: the last one may already leave the target
        narrow[alive] = np.where(going_on, np.minimum(narrow[alive], bright), bright)
        wide[alive] = np.where(going_on, np.maximum(wide[alive], bright), bright)
        change = np.where(run[alive] > MIN_RINGS, change, (wide - narrow)[alive])
        ahead = run[alive] > best_run[alive]
        longer = alive[ahead]
        best_run[longer], best_quality[longer], radius_at[longer] = run[longer], total[longer] / run[longer], radius
        best_change[longer] = change[ahead]
        if step >= 3:  # a target starts near its centre
            alive = alive[run[alive] > 0]
    keep = np.flatnonzero(best_run >= MIN_RINGS)
    if not len(keep):
        return np.zeros((0, 5))
    xs, ys, radius_at = xs[keep], ys[keep], radius_at[keep]
    quality = best_quality[keep] * np.minimum(1.0, 0.7 + 0.1 * (best_run[keep] - MIN_RINGS + 1))
    quality = quality * np.clip(1.3 - 4.0 * best_change[keep], 0.0, 1.0)
    if saturation is not None:
        middle = np.asarray([RADII[max(0, RADII.index(radius) - 1)] for radius in radius_at], dtype=np.float32)
        values, colour = _circle(smooth, xs, ys, middle), _circle(saturation.astype(np.float32), xs, ys, middle)
        bright = values > values.mean(axis=1, keepdims=True)
        white = (colour * bright).sum(axis=1) / np.maximum(bright.sum(axis=1), 1)
        quality = quality * np.clip((SATURATION_LIMIT - white) / 40.0, 0.0, 1.0)
    result = np.column_stack((xs, ys, quality, radius_at, np.zeros(len(xs))))
    return result[result[:, 2] > 0.4]


def _find_dots(grey: np.ndarray, saturation: np.ndarray | None) -> np.ndarray:
    """Dark dots of four to seven pixels radius in a white ring; the scales of the picture cover the larger ones."""
    smooth = cv2.GaussianBlur(grey, (0, 0), 1.0).astype(np.float32)
    dark = cv2.GaussianBlur(smooth, (0, 0), 5.0) - cv2.GaussianBlur(smooth, (0, 0), 2.0)
    ys, xs = np.nonzero((dark == cv2.dilate(dark, np.ones((9, 9), np.uint8))) & (dark > 12.0))
    inside = (xs > 12) & (ys > 12) & (xs < grey.shape[1] - 12) & (ys < grey.shape[0] - 12)
    xs, ys = xs[inside].astype(np.float32), ys[inside].astype(np.float32)
    if not len(xs):
        return np.zeros((0, 5))
    inner = _circle(smooth, xs, ys, 2.0).mean(axis=1)
    best, radius_at = np.zeros(len(xs)), np.zeros(len(xs), dtype=np.float32)
    for radius in (6.0, 7.5, 9.0):
        ring = _circle(smooth, xs, ys, radius)
        contrast = ring.mean(axis=1) - inner
        # even and white all around; a gap in the ring belongs to a letter, a shadow or a joint
        even = 1.0 - (ring.max(axis=1) - ring.min(axis=1)) / np.maximum(contrast, 1.0)
        quality = np.clip((contrast - 50.0) / 50.0, 0.0, 1.0) * np.clip(1.4 * even, 0.0, 1.0)
        better = quality > best
        best[better], radius_at[better] = quality[better], radius
    keep = best > 0.4
    xs, ys, best, radius_at = xs[keep], ys[keep], best[keep], radius_at[keep]
    if saturation is not None and len(xs):
        colour = _circle(saturation.astype(np.float32), xs, ys, radius_at).mean(axis=1)
        best = best * np.clip((SATURATION_LIMIT - colour) / 40.0, 0.0, 1.0)
    code = np.asarray([_ring_code(smooth, int(x), int(y), float(r)) if q > 0.4 else 0.0 for x, y, r, q in zip(xs, ys, radius_at, best, strict=True)])
    best = best * code
    for index in np.flatnonzero((code == 1.0) & (best > 0.4)):  # the segments of this target are no targets
        best[(code < 1.0) & (np.hypot(xs - xs[index], ys - ys[index]) < 3.3 * radius_at[index])] = 0.0
    result = np.column_stack((xs, ys, best, radius_at, np.ones(len(xs))))
    return result[result[:, 2] > 0.4]


def _ring_code(smooth: np.ndarray, x: int, y: int, radius: float) -> float:
    """1 for the dot in the middle of a ring code, 0 for one of its segments, less than 1 for a dot without a code."""
    reach = int(round(3.3 * radius))
    if x < reach or y < reach or x + reach >= smooth.shape[1] or y + reach >= smooth.shape[0]:
        return PLAIN_DOT
    patch = smooth[y - reach:y + reach + 1, x - reach:x + reach + 1]
    white = float(np.median(_circle(patch, np.float32([reach]), np.float32([reach]), radius)))
    dark = float(patch[reach - 1:reach + 2, reach - 1:reach + 2].mean())
    count, labels, stats, _ = cv2.connectedComponentsWithStats((patch < (white + dark) / 2.0).astype(np.uint8), connectivity=8)
    own = labels[reach, reach]
    if not own:
        return PLAIN_DOT
    ys, xs = np.nonzero(labels)
    away, label = np.hypot(xs - reach, ys - reach), labels[ys, xs]
    edge = patch.shape[0]
    distances = []
    for other in range(1, count):
        left, top, width, height, area = stats[other]
        if other == own or area < 0.3 * stats[own, cv2.CC_STAT_AREA]:
            continue
        if left == 0 or top == 0 or left + width >= edge or top + height >= edge:
            continue  # the ground beside the sheet
        distances.append(float(away[label == other].min()))
    if len(distances) < 2:
        return PLAIN_DOT
    return 1.0 if max(distances) - min(distances) <= 0.35 * float(np.mean(distances)) else 0.0


def _dot_centre(grey: np.ndarray, u: float, v: float, radius: float) -> tuple[float, float]:
    """Centre of gravity of the darkness inside the white ring."""
    reach = int(np.ceil(radius))
    x0, y0 = int(round(u - 0.5)), int(round(v - 0.5))
    patch = grey[max(0, y0 - reach):y0 + reach + 1, max(0, x0 - reach):x0 + reach + 1].astype(float)
    ys, xs = np.mgrid[max(0, y0 - reach):max(0, y0 - reach) + patch.shape[0], max(0, x0 - reach):max(0, x0 - reach) + patch.shape[1]]
    inside = np.hypot(xs - x0, ys - y0) <= radius
    if not inside.any():
        return u, v
    weight = np.clip((patch.min() + np.percentile(patch[inside], 95)) / 2.0 - patch, 0.0, None) * inside
    if weight.sum() <= 0:
        return u, v
    return float((weight * xs).sum() / weight.sum()) + 0.5, float((weight * ys).sum() / weight.sum()) + 0.5


def _circle(image: np.ndarray, xs: np.ndarray, ys: np.ndarray, radius: float | np.ndarray, *, step: int = 1) -> np.ndarray:
    radius = np.broadcast_to(np.asarray(radius, dtype=np.float32), xs.shape)[:, None]
    us = (xs[:, None] + radius * _COSINES[::step]).astype(np.float32)
    vs = (ys[:, None] + radius * _SINES[::step]).astype(np.float32)
    return np.vstack([
        cv2.remap(image, us[start:start + 30000], vs[start:start + 30000], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        for start in range(0, len(xs), 30000)  # remap takes at most 32767 rows
    ])


def _symmetry_centre(grey: np.ndarray, u: float, v: float, radius: float) -> tuple[float, float]:
    """Point about which the pattern turned by 180 degrees looks the same; also right where white sectors have flowed together."""
    reach, play = int(round(np.clip(radius, 6, 30))), int(np.ceil(np.clip(0.6 * radius, 3, 16)))
    x, y = int(round(u - 0.5)), int(round(v - 0.5))
    outer = reach + play
    if x < outer or y < outer or x + outer >= grey.shape[1] or y + outer >= grey.shape[0]:
        return u, v
    patch = grey[y - outer:y + outer + 1, x - outer:x + outer + 1]
    turned = patch[play:-play, play:-play][::-1, ::-1]
    match = cv2.matchTemplate(patch, turned.copy(), cv2.TM_CCOEFF_NORMED)
    _, _, _, (column, row) = cv2.minMaxLoc(match)
    if not (0 < column < match.shape[1] - 1 and 0 < row < match.shape[0] - 1):
        return u, v

    def peak(before: float, middle: float, after: float) -> float:
        bend = before - 2.0 * middle + after
        return 0.0 if bend >= 0 else 0.5 * (before - after) / bend

    across = column + peak(*match[row, column - 1:column + 2].tolist())
    down = row + peak(*match[row - 1:row + 2, column].tolist())
    return x + 0.5 + (across - play) / 2.0, y + 0.5 + (down - play) / 2.0


def _refine(grey: np.ndarray, u: float, v: float, radius: float) -> tuple[float, float]:
    u, v = _symmetry_centre(grey, u, v, radius)
    window = int(np.clip(round(0.35 * radius), 3, 9))
    point = np.array([[[u - 0.5, v - 0.5]]], dtype=np.float32)
    try:
        cv2.cornerSubPix(grey, point, (window, window), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 40, 1e-3))
    except cv2.error:
        return u, v
    x, y = float(point[0, 0, 0]) + 0.5, float(point[0, 0, 1]) + 0.5
    return (x, y) if np.hypot(x - u, y - v) <= 1.0 else (u, v)


class PhotoView(NamedTuple):
    name: str
    centre: np.ndarray
    rotation: np.ndarray  # world -> camera
    shift: np.ndarray
    camera: Any
    focal: float
    tree: Any  # photo positions of the sparse points
    depths: np.ndarray


def photo_views(reconstruction: Any, names: set[str] | None = None) -> dict[str, PhotoView]:
    from scipy.spatial import cKDTree

    ids = np.fromiter(reconstruction.points3D.keys(), dtype=np.int64, count=len(reconstruction.points3D))
    xyz = np.asarray([point.xyz for point in reconstruction.points3D.values()], dtype=float).reshape(-1, 3)
    order = np.argsort(ids)
    ids, xyz = ids[order], xyz[order]
    views = {}
    for image_id in sorted(reconstruction.reg_image_ids()):
        image = reconstruction.image(image_id)
        if names is not None and image.name not in names:
            continue
        pairs = [(point.xy, point.point3D_id) for point in image.points2D if point.has_point3D()]
        if len(pairs) < 8:
            continue
        matrix = np.asarray(image.cam_from_world().matrix(), dtype=float)
        world = xyz[np.searchsorted(ids, np.fromiter((int(pair[1]) for pair in pairs), dtype=np.int64, count=len(pairs)))]
        camera = reconstruction.camera(image.camera_id)
        views[image.name] = PhotoView(
            image.name, np.asarray(image.projection_center(), dtype=float), matrix[:, :3], matrix[:, 3], camera,
            float(camera.mean_focal_length()), cKDTree(np.asarray([pair[0] for pair in pairs], dtype=float)),
            world @ matrix[2, :3] + matrix[2, 3],
        )
    return views


def _surface_depth(view: PhotoView, uv: np.ndarray) -> np.ndarray:
    _, nearest = view.tree.query(uv, k=8)
    return np.median(view.depths[nearest], axis=-1)


def search_photos(image_paths: dict[str, Path], names: list[str], *, progress: Any = None) -> dict[str, np.ndarray]:
    """Finds of every photo (see :func:`find_patterns`); an unreadable photo has none."""
    def one(name: str) -> tuple[str, np.ndarray]:
        path = image_paths.get(name)
        image = None if path is None else cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        return name, np.zeros((0, 5)) if image is None else find_patterns(image)

    found = {}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for name, finds in pool.map(one, names):
            found[name] = finds
            if progress is not None:
                progress(len(found), len(names))
    return found


def merge_finds(reconstruction: Any, finds: dict[str, np.ndarray]) -> list[TargetCandidate]:
    """Finds of several photos that meet in one point of the model surface, best first."""
    from scipy.spatial import cKDTree

    views = photo_views(reconstruction, {name for name, rows in finds.items() if len(rows)})
    names, uv, quality, centres, rays, focal, places, pixel = [], [], [], [], [], [], [], []
    for name, view in views.items():
        rows = finds[name]
        normalized = np.asarray(view.camera.cam_from_img(rows[:, :2].astype(float)), dtype=float).reshape(-1, 2)
        direction = np.column_stack((normalized, np.ones(len(rows)))) @ view.rotation
        depth = _surface_depth(view, rows[:, :2])
        names += [name] * len(rows)
        uv.append(rows[:, :2]); quality.append(rows[:, 2])
        centres.append(np.repeat(view.centre[None], len(rows), axis=0))
        rays.append(direction / np.linalg.norm(direction, axis=1, keepdims=True))
        focal.append(np.full(len(rows), view.focal))
        places.append(view.centre + direction * depth[:, None])
        pixel.append(depth / view.focal)
    if not names:
        return []
    uv, quality, centres, rays, focal, places, pixel = (
        np.concatenate(value) for value in (uv, quality, centres, rays, focal, places, pixel))
    usable = np.isfinite(places).all(axis=1) & (pixel > 0)
    index = np.flatnonzero(usable)
    if len(index) < MIN_PHOTOS:
        return []
    image_of = np.unique(np.asarray(names), return_inverse=True)[1]
    tree = cKDTree(places[index])
    around = tree.query_ball_point(places[index], CLUSTER_PX * pixel[index], workers=WORKERS)
    weight = np.asarray([quality[index[members]].sum() if len(members) >= MIN_PHOTOS else 0.0 for members in around])
    used = np.zeros(len(names), dtype=bool)
    met: list[tuple[np.ndarray, np.ndarray]] = []
    for seed in np.argsort(-weight, kind="stable"):
        if weight[seed] <= 0:
            break
        members = index[around[seed]]
        members = members[~used[members]]
        if used[index[seed]] or len(np.unique(image_of[members])) < MIN_PHOTOS:
            continue
        meeting = _meet(places[index[seed]], members, uv, centres, rays, focal, image_of)
        if meeting is None:
            continue
        xyz, inliers = meeting
        used[inliers] = True
        met.append((xyz, inliers))
    if not met:
        return []
    visible = visible_photos(views, np.asarray([xyz for xyz, _ in met]))
    result = []
    for (xyz, inliers), seen in zip(met, visible, strict=True):
        seen = max(int(seen), len(inliers))
        # Few photos may agree by chance; three of three count less than eight of ten.
        regular = (len(inliers) - 1.0) / seen if len(inliers) < 6 else len(inliers) / seen
        result.append(TargetCandidate(xyz, [
            {"image": names[row], "u": float(uv[row, 0]), "v": float(uv[row, 1]), "score": float(quality[row]), "source": "auto", "enabled": True}
            for row in inliers
        ], seen, float(np.mean(quality[inliers]) * np.sqrt(regular))))
    result.sort(key=lambda item: -item.score)
    return result


def _meet(
    start: np.ndarray, members: np.ndarray, uv: np.ndarray, centres: np.ndarray, rays: np.ndarray, focal: np.ndarray, image_of: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Point where most rays meet and one find per photo that belongs to it."""
    projectors = np.eye(3) - rays[members, :, None] * rays[members, None, :]
    offsets = np.einsum("nij,nj->ni", projectors, centres[members])

    def pixels_off(xyz: np.ndarray) -> np.ndarray:
        away = xyz - centres[members]
        along = np.einsum("ij,ij->i", away, rays[members])
        return np.linalg.norm(away - along[:, None] * rays[members], axis=1) / np.maximum(along, 1e-12) * focal[members]

    def solve(chosen: np.ndarray) -> np.ndarray | None:
        matrix = projectors[chosen].sum(axis=0)
        return None if np.linalg.cond(matrix) > 1e5 else np.linalg.solve(matrix, offsets[chosen].sum(axis=0))

    best, best_count = None, 0
    # Starts: pairs of rays of the finds nearest to the seed; false finds in the neighbourhood must not pull the point.
    near = np.argsort(pixels_off(start), kind="stable")[:10]
    pairs = [(a, b) for position, a in enumerate(near) for b in near[position + 1:] if image_of[members[a]] != image_of[members[b]]]
    for pair in pairs:
        xyz = solve(np.asarray(pair))
        if xyz is None:
            continue
        count = len(np.unique(image_of[members[pixels_off(xyz) <= INLIER_PX]]))
        if count > best_count:
            best, best_count = xyz, count
    if best is None or best_count < MIN_PHOTOS:
        return None
    for _ in range(3):
        off = pixels_off(best)
        order = np.argsort(off, kind="stable")
        order = order[off[order] <= INLIER_PX]
        _, first = np.unique(image_of[members[order]], return_index=True)
        chosen = order[np.sort(first)]
        if len(chosen) < MIN_PHOTOS:
            return None
        refined = solve(chosen)
        if refined is None:
            return None
        best = refined
    # Nearly parallel rays say nothing about the depth: at least one pair has to open by about three degrees.
    directions = rays[members[chosen]]
    if np.min(directions @ directions.T) > 0.9986:
        return None
    return best, members[chosen]


def visible_photos(views: dict[str, PhotoView], places: np.ndarray, *, margin_px: float = 15.0) -> np.ndarray:
    """Number of photos that show each place: inside the picture and not hidden behind a nearer surface."""
    count = np.zeros(len(places), dtype=int)
    for view in views.values():
        local = places @ view.rotation.T + view.shift
        front = np.flatnonzero(local[:, 2] > 1e-9)
        if not len(front):
            continue
        uv = np.asarray(view.camera.img_from_cam(local[front]), dtype=float).reshape(-1, 2)
        inside = np.isfinite(uv).all(axis=1) & (uv >= margin_px).all(axis=1)
        inside &= (uv[:, 0] <= view.camera.width - margin_px) & (uv[:, 1] <= view.camera.height - margin_px)
        front, uv = front[inside], uv[inside]
        if not len(front):
            continue
        # A strongly distorted camera folds far points back into the picture.
        back = np.asarray(view.camera.cam_from_img(uv), dtype=float).reshape(-1, 2)
        straight = np.linalg.norm(back - local[front, :2] / local[front, 2:], axis=1) < 0.01
        shown = straight & (local[front, 2] <= 1.05 * _surface_depth(view, uv))
        count[front[shown]] += 1
    return count
