# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Start points from the classified, refined and filtered cloud (the default; ``settings.splat.start_cloud: dense`` turns it off).

The finished cloud has filled walls and ceilings but no far surroundings and few thin parts. Points of the dense cloud
(and of the depth maps, if the project has them) that lie away from it are candidates. Nothing records why a filter removed
a point, so every candidate has to prove itself in the training photos. A photo counts for a point when no surface of the
finished cloud hides it; window panes hide nothing, what is seen through them is wanted here. A candidate comes back when

* at least MIN_PHOTOS photos count: an image behind a mirror, wall or cabinet is hidden by that surface,
* at most MAX_SHARE of them have it on a mirror mask: images in a mirror whose surface has no points,
* at most MAX_SHARE of them have it on a person or pet,
* enough of them have its colour there. MATCH_EMPTY when nothing of the finished cloud lies behind it (in at most MAX_SHARE
  of the photos): the view outside, where missing things also hide each other. MATCH before a finished surface: that is where
  points float, and the photos show the surface instead of them,
* within LAYER_M of the finished cloud it has another colour than the cloud there: otherwise it is a second layer of the
  same surface, not a thin part before it.

Points of the depth maps have no colour. They only fill what is empty: not within LAYER_M of the finished cloud, and in at
most MAX_SHARE of the photos before one of its surfaces, and seen by DEPTH_SHARE of all photos looked at: a few photos see
through gaps of a wall.

From the finished cloud only persons and pets are taken out, by the same rule the masks use.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

from samcloud.splat import plan, scene, source

GAP_M, GAP_SHARE = 0.05, 0.015  # nearer to the finished cloud (or this share of the distance to the camera): only moved or merged
MIN_PHOTOS, MAX_SHARE, MATCH, MATCH_EMPTY = 3, 0.2, 0.8, 0.3
COLOUR = 40.0                   # mean difference of the channels, the exposure of the photos differs
LAYER_M = 0.25
DEPTH_SHARE = 0.015
MAX_PHOTOS = 1500


def _read(path: Path) -> np.ndarray:
    from samcloud.engine.geometry.outdoor_cleanup.cli import read_ply

    return read_ply(path)[0]


def _xyz(vertex: np.ndarray) -> np.ndarray:
    return np.stack([vertex[k] for k in "xyz"], 1).astype(np.float32)


def _classes(project_dir: Path) -> list[str]:
    from samcloud.classification.custom import class_name, cloud_classes

    indoor = source.is_indoor(source.load_project(project_dir))
    return ["", *(class_name(entry) for entry in cloud_classes(project_dir)["indoor" if indoor else "outdoor"])]


def candidates(project_dir: Path, finished: np.ndarray, shade: np.ndarray, centres: np.ndarray,
               unit: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(xyz, colour, second layer) of the dense cloud and the depth points away from the ``finished`` cloud with the colours
    ``shade``; colour -1 = unknown."""
    dense = _read(source.cloud_file(project_dir))
    xyz, colour = [_xyz(dense)], [np.stack([dense[k] for k in ("red", "green", "blue")], 1).astype(np.float32)]
    depth = source.depth_points_file(project_dir)
    if depth:
        with np.load(depth) as stored:
            if {"xyz", "n_views"} <= set(stored.files):
                xyz.append(stored["xyz"][stored["n_views"] >= 3].astype(np.float32))
                colour.append(np.full((len(xyz[-1]), 3), -1, np.float32))
    points, colours = np.concatenate(xyz), np.concatenate(colour)
    inside = plan.within_scene(points)
    points, colours = points[inside], colours[inside]
    gap = np.maximum(GAP_M * unit, GAP_SHARE * cKDTree(centres).query(points, workers=-1)[0])
    away, nearest = cKDTree(finished).query(points, workers=-1, distance_upper_bound=max(LAYER_M * unit, float(gap.max())))
    layer = away < LAYER_M * unit
    layer[layer] = (colours[layer][:, 0] < 0) | (np.abs(colours[layer] - shade[nearest[layer]]).mean(axis=1) < COLOUR)
    apart = away > gap
    return points[apart], colours[apart], layer[apart]


def judge(photos: scene.Photos, solid: np.ndarray, extra: np.ndarray, colour: np.ndarray, unit: float,
          progress: Callable[[float], None]) -> dict[str, np.ndarray]:
    """Per point of ``solid`` + ``extra``: photos that count, and the shares of them on a mirror, on a person, with its
    colour, before a surface of ``solid``."""
    import torch

    chosen = photos.train[:: -(-len(photos.train) // MAX_PHOTOS)]
    points = np.concatenate([solid, extra])

    def load(i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        photo = scene.read_image(photos.original(i))
        size = (max(1, photo.shape[1] // 4), max(1, photo.shape[0] // 4))
        mirror = np.zeros(size[::-1], np.uint8)
        if photos.mirror(i).is_file():
            mirror = cv2.resize((scene.read_image(photos.mirror(i), 0) > 0).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        label = cv2.resize(scene.read_image(photos.label(i), 0), size, interpolation=cv2.INTER_NEAREST)
        body = ((label == scene.PERSON) | (label == scene.PET)).astype(np.uint8)
        margin = np.ones((max(3, round(0.02 * size[0])),) * 2, np.uint8)
        return cv2.resize(photo, size, interpolation=cv2.INTER_AREA)[..., ::-1].copy(), cv2.dilate(mirror, margin), cv2.dilate(body, margin)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seen, mirrored, person, match, before = (torch.zeros(len(points), device=device) for _ in range(5))
    surfaces = torch.tensor(solid, device=device)
    wanted = torch.tensor(np.concatenate([np.full((len(solid), 3), -1, np.float32), colour]), device=device)
    for i, view, (photo, mirror, body) in scene._views(photos, chosen, points, unit, load, progress):
        behind = scene._View(surfaces, photos.items[i], photos.camera(i), unit).nearest.view(-1)[view.cell]
        front = view.depth < behind * 1.05 + 0.03 * unit  # candidates hide nothing: most of the haze is no surface
        rows, behind = view.rows[front], behind[front]
        # float32 can round the last value below the edge up to it
        u = (view.u[front] * photo.shape[1]).long().clamp(max=photo.shape[1] - 1)
        v = (view.v[front] * photo.shape[0]).long().clamp(max=photo.shape[0] - 1)
        before[rows] += (torch.isfinite(behind) & (view.depth[front] < 0.95 * behind - 0.03 * unit)).float()
        seen[rows] += 1
        mirrored[rows] += torch.tensor(mirror, device=device)[v, u].float()
        person[rows] += torch.tensor(body, device=device)[v, u].float()
        there = torch.tensor(photo, device=device)[v, u].float()
        match[rows] += ((there - wanted[rows]).abs().mean(1) < COLOUR).float()
    seen = seen.cpu().numpy()
    return {"photos": seen, "seen": seen / len(chosen), **{name: value.cpu().numpy() / np.maximum(seen, 1)
                               for name, value in (("mirror", mirrored), ("person", person), ("match", match), ("before", before))}}


def accepted(votes: dict[str, np.ndarray], coloured: np.ndarray, layer: np.ndarray) -> np.ndarray:
    """Candidates that come back."""
    empty = votes["before"] <= MAX_SHARE
    return (~layer & (votes["photos"] >= MIN_PHOTOS) & (votes["mirror"] <= MAX_SHARE) & (votes["person"] <= MAX_SHARE)
            & np.where(coloured, votes["match"] >= np.where(empty, MATCH_EMPTY, MATCH), empty & (votes["seen"] >= DEPTH_SHARE)))


def unavailable(project_dir: Path, own_depth: bool) -> str | None:
    """Why a splat cannot start from the finished cloud, None when it can. ``own_depth``: see source.own_depth."""
    return "it holds depth points of a model that forbids commercial use" if own_depth else source.classified_problem(project_dir)


def finished_cloud(project_dir: Path, photos: scene.Photos, unit: float,
                   progress: Callable[[float], None]) -> tuple[np.ndarray, dict[str, Any]]:
    """The start cloud and how it was put together."""
    project_dir = Path(project_dir)
    vertex = _read(source.classified_file(project_dir))
    vertex = vertex[plan.within_scene(_xyz(vertex))]
    names = _classes(project_dir)
    glass = np.isin(vertex["scalar_class"], [n for n, name in enumerate(names) if name == "window"])
    cloud, panes = _xyz(vertex[~glass]), _xyz(vertex[glass])
    rgb = np.stack([vertex[k] for k in ("red", "green", "blue")], 1).astype(np.float32)
    extra, colour, layer = candidates(project_dir, np.concatenate([cloud, panes]), np.concatenate([rgb[~glass], rgb[glass]]), photos.cameras.centres, unit)
    votes = judge(photos, cloud, extra, colour, unit, progress)
    first, last = ({name: value[part] for name, value in votes.items()} for part in (slice(len(cloud)), slice(len(cloud), None)))
    # more than half: a portrait or clock, see scene.write_masks
    bodies = (first["photos"] > 4) & (first["person"] > MAX_SHARE) & (first["person"] <= 0.5)
    back = accepted(last, colour[:, 0] >= 0, layer)
    report = {"finished": len(vertex), "persons_removed": int(bodies.sum()), "candidates": len(extra), "brought_back": int(back.sum()),
              "second_layer": int(layer.sum()),
              "hidden_or_rare": int((last["photos"] < MIN_PHOTOS).sum()), "mirror": int((last["mirror"] > MAX_SHARE).sum()),
              "person": int((last["person"] > MAX_SHARE).sum()),
              "other_colour": int(((last["match"] < np.where(last["before"] <= MAX_SHARE, MATCH_EMPTY, MATCH)) & (colour[:, 0] >= 0)).sum()),
              "mirror_masks": sum(photos.mirror(i).is_file() for i in range(len(photos.items))), "depth_points": source.depth_points_file(project_dir) is not None}
    return np.concatenate([cloud[~bodies], panes, extra[back]]), report
