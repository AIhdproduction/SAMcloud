# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Recognise places a long 360 degree recording comes back to (loop closure).

Usage: ``python -m samcloud.colmap.loops <colmap> <database>``, in place of matching all cube faces with each other.

Neighbouring panoramas are matched in full. Every panorama is also compared with every other one by its largest
features; the most similar ones are matched in full and verified with the rig geometry. A place only counts as recognised
when several cube faces agree and the panoramas beside it match too; other pairs are taken out again.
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
# A stairwell of 234 panoramas showed what the check may ask for. About every fourth similar pair is wrong there (same
# stairs, exactly one storey apart). A strict check (150 matches, 3 faces, spread over the picture) kept 50 pairs with one
# wrong among them: the model broke into four parts, one of them folded onto the wrong storey. With these limits the many
# right pairs outvote the wrong ones, as they do when every image is compared with every other one.
MIN_INLIERS = 30
MIN_FACES = 2  # of each panorama
MIN_SUPPORT = 2  # other safe pairs at most SUPPORT_FRAMES panoramas away on both sides: a real return lasts longer
SUPPORT_FRAMES = 2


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


def supported(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Pairs with enough other pairs beside them, repeated until nothing changes."""
    while True:
        kept = [(a, b) for a, b in pairs
                if sum(abs(a - c) <= SUPPORT_FRAMES and abs(b - d) <= SUPPORT_FRAMES for c, d in pairs) > MIN_SUPPORT]
        if len(kept) == len(pairs):
            return kept
        pairs = kept


def reject_doubtful(database, frames: list[list[int]], candidates: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Empty the verified matches of doubtful candidates, so that the camera alignment ignores them; returns the safe pairs."""
    import pycolmap

    safe, verified = [], {}
    with pycolmap.DatabaseTransaction(database):
        for first, second in candidates:
            matches = {(a, b): len(database.read_two_view_geometry(a, b).inlier_matches)
                       for a in frames[first] for b in frames[second] if database.exists_two_view_geometry(a, b)}
            verified[first, second] = found = [pair for pair, count in matches.items() if count]
            faces = min(len({a for a, _ in found}), len({b for _, b in found}))
            if sum(matches.values()) >= MIN_INLIERS and faces >= MIN_FACES:
                safe.append((first, second))
        safe = supported(safe)
        for pair in set(candidates) - set(safe):
            for a, b in verified[pair]:
                database.update_two_view_geometry(a, b, pycolmap.TwoViewGeometry())
    return safe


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
    code = subprocess.run(pairs_matching_command(colmap, Path(database_path), pairs_path, gpu=True, rig=True)).returncode
    if code:
        return code
    with pycolmap.Database.open(database_path) as database:
        safe = reject_doubtful(database, frames, candidates)
    print(f"Recognised places: {len(safe)} safe panorama pairs of {len(candidates)} similar ones.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(run(*sys.argv[1:]))
