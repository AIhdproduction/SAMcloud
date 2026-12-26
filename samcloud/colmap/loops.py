# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Recognise places a long 360 degree recording comes back to (loop closure).

Usage: ``python -m samcloud.colmap.loops <colmap> <database>``, in place of matching all cube faces with each other.

Neighbouring panoramas are matched in full. Every panorama is also compared with every other one by its largest
features; the most similar ones are matched in full and verified with the rig geometry.

Some of these pairs are wrong: the same stairs one storey higher match well. Counting matches cannot tell them apart. On a
stairwell a strict limit removed so many right pairs that the building broke apart and one part ended on the wrong storey,
while all pairs together outvoted the wrong ones except for 8 of 233 panoramas. ``repair`` finds those after the camera
alignment, because a recording never jumps, and places them again without their distant pairs.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from samcloud.colmap import matching
from samcloud.colmap.alignment import (
    PANORAMA_EXHAUSTIVE_MAX_IMAGES, PANORAMA_NEIGHBORING_FRAMES, pairs_matching_command, panorama_matching_command,
)

COARSE_FEATURES = 3000  # largest features of a panorama, all six faces together
MIN_COARSE_MATCHES = 15
CANDIDATES = 10  # most similar distant panoramas of each panorama
MAX_STEP = 4.0  # times the median distance of consecutive panoramas; correct recordings (home, office, playground) reach 2.1, one storey is 8


def panoramas(images) -> list[list[int]]:
    """Image ids per panorama in recording order (faces of a panorama share a frame, names carry its number)."""
    frames: dict[int, list] = {}
    for image in images:
        frames.setdefault(image.frame_id, []).append(image)
    ordered = [sorted(faces, key=lambda image: image.name) for faces in frames.values()]
    return [[image.image_id for image in faces] for faces in sorted(ordered, key=lambda faces: Path(faces[0].name).name)]


def _scales(keypoints: np.ndarray) -> np.ndarray:
    """Size of COLMAP keypoints: (x, y, scale, angle) or (x, y, affine 2 x 2)."""
    if keypoints.shape[1] == 6:
        return np.sqrt(np.abs(keypoints[:, 2] * keypoints[:, 5] - keypoints[:, 3] * keypoints[:, 4]))
    return keypoints[:, 2]


def _coarse_descriptors(database, faces: list[int]) -> np.ndarray:
    sizes, descriptors = [np.empty(0)], [np.empty((0, 128), dtype=np.uint8)]
    for image_id in faces:
        if database.num_descriptors_for_image(image_id):
            sizes.append(_scales(np.asarray(database.read_keypoints(image_id))))
            descriptors.append(np.asarray(database.read_descriptors(image_id).data, dtype=np.uint8).reshape(-1, 128))
    largest = np.argsort(-np.concatenate(sizes), kind="stable")[:COARSE_FEATURES]
    return np.concatenate(descriptors)[largest]


def coarse_scores(database, frames: list[list[int]], device: str = "cuda") -> np.ndarray:
    """Matches between the largest features of every two panoramas further apart than the neighbours."""
    import torch

    descriptors = [torch.from_numpy(_coarse_descriptors(database, faces)).to(device) for faces in frames]
    buffer = torch.empty(COARSE_FEATURES**2, device=device)
    scores = np.zeros((len(frames), len(frames)), dtype=np.int32)
    for first in range(len(frames)):
        print(f"Comparing panorama [{first + 1}/{len(frames)}]", flush=True)
        for second in range(first + PANORAMA_NEIGHBORING_FRAMES + 1, len(frames)):
            scores[first, second] = len(matching.match_descriptors(descriptors[first], descriptors[second], buffer=buffer))
    return scores + scores.T


def loop_candidates(scores: np.ndarray) -> list[tuple[int, int]]:
    """Pairs in which one panorama is among the ``CANDIDATES`` most similar distant ones of the other."""
    pairs = set()
    for index, row in enumerate(scores):
        for other in np.argsort(-row, kind="stable")[:CANDIDATES]:
            if row[other] >= MIN_COARSE_MATCHES:
                pairs.add((min(index, int(other)), max(index, int(other))))
    return sorted(pairs)


def folded(positions: dict[int, np.ndarray]) -> set[int]:
    """Panoramas (recording number: camera position) that lie apart from the rest although the recording is continuous.

    A wrong loop moves a part of the recording to another place, mostly by one storey. The path then jumps there and back.
    The parts between jumps that fit together and hold the most panoramas are kept.
    """
    numbers = sorted(positions)
    if len(numbers) < 3:
        return set()
    steps = {(a, b): float(np.linalg.norm(positions[b] - positions[a])) / (b - a) for a, b in zip(numbers, numbers[1:])}
    limit = MAX_STEP * float(np.median(list(steps.values())))
    parts = [[numbers[0]]]
    for pair, step in steps.items():
        parts.append([pair[1]]) if step > limit else parts[-1].append(pair[1])
    best: list[tuple[int, list[int]]] = []  # panoramas kept and the parts used, when the last part kept is this one
    for index, part in enumerate(parts):
        chains = [(0, [])] + [
            best[other] for other in range(index)
            if np.linalg.norm(positions[part[0]] - positions[parts[other][-1]]) <= limit * (part[0] - parts[other][-1])]
        count, used = max(chains, key=lambda chain: chain[0])
        best.append((count + len(part), [*used, index]))
    kept = max(best, key=lambda chain: chain[0])[1]
    return {number for index, part in enumerate(parts) if index not in kept for number in part}


def _positions(model) -> dict[int, np.ndarray]:
    """Mean camera position per panorama; the number is part of the file name."""
    faces: dict[int, list] = {}
    for image in model.images.values():
        if image.has_pose:
            faces.setdefault(int(Path(image.name).stem.rsplit("_", 1)[-1]), []).append(image.projection_center())
    return {number: np.mean(centers, axis=0) for number, centers in faces.items()}


def _without(model, numbers: set[int]):
    for frame_id in {image.frame_id for image in model.images.values()
                     if image.has_pose and int(Path(image.name).stem.rsplit("_", 1)[-1]) in numbers}:
        model.deregister_frame(frame_id)
    return model


def repair(model_dir: Path, database_path: Path, continue_mapper) -> dict[str, int]:
    """Place the parts of a long recording again that a wrong loop moved elsewhere, this time without their loops.

    ``continue_mapper(input, output)`` registers the missing panoramas of a model. Parts that still do not fit are left out:
    a gap is better than a second copy of a room.
    """
    import pycolmap

    model = pycolmap.Reconstruction(model_dir)
    moved = folded(_positions(model))
    if not moved:
        return {"moved": 0, "left_out": 0}
    print(f"WARNING: {len(moved)} panoramas jumped to another place ({min(moved)}-{max(moved)}). Placing them again.", flush=True)
    with pycolmap.Database.open(database_path) as database:
        number = {image.image_id: int(Path(image.name).stem.rsplit("_", 1)[-1]) for image in database.read_all_images()}
        with pycolmap.DatabaseTransaction(database):
            for pair_id in database.read_two_view_geometry_num_inliers()[0]:
                a, b = pycolmap.pair_id_to_image_pair(pair_id)
                if abs(number[a] - number[b]) > PANORAMA_NEIGHBORING_FRAMES and {number[a], number[b]} & moved:
                    database.update_two_view_geometry(a, b, pycolmap.TwoViewGeometry())
    start, result = (model_dir.with_name(f"{model_dir.name}_{name}") for name in ("without_moved", "placed_again"))
    for folder in (start, result):
        folder.mkdir(exist_ok=True)
    _without(model, moved).write(start)
    continue_mapper(start, result)
    model = pycolmap.Reconstruction(result)
    left_out = folded(_positions(model))
    _without(model, left_out).write(model_dir)
    print(f"Placed again: {len(moved - left_out)} panoramas, left out: {len(left_out)}.", flush=True)
    return {"moved": len(moved), "left_out": len(left_out)}


def run(colmap: str, database_path: str) -> int:
    import pycolmap

    if not matching.cuda_usable():
        print("WARNING: No CUDA device: places the recording comes back to are not recognised.", flush=True)
        command = panorama_matching_command(colmap, Path(database_path), gpu=False, image_count=PANORAMA_EXHAUSTIVE_MAX_IMAGES + 1)
        return subprocess.run(command).returncode
    with pycolmap.Database.open(database_path) as database:
        images = {image.image_id: image.name for image in database.read_all_images()}
        frames = panoramas(database.read_all_images())
        candidates = loop_candidates(coarse_scores(database, frames))
    neighbours = [(first, second) for first in range(len(frames))
                  for second in range(first + 1, min(first + PANORAMA_NEIGHBORING_FRAMES + 1, len(frames)))]
    pairs_path = Path(database_path).with_name("loop_pairs.txt")
    pairs_path.write_text("".join(f"{images[a]} {images[b]}\n" for first, second in [*neighbours, *candidates]
                                  for a in frames[first] for b in frames[second]), encoding="utf-8")
    print(f"Matching {len(neighbours)} neighbouring and {len(candidates)} similar panorama pairs.", flush=True)
    return subprocess.run(pairs_matching_command(colmap, Path(database_path), pairs_path, gpu=True, rig=True)).returncode


if __name__ == "__main__":
    sys.exit(run(*sys.argv[1:]))
