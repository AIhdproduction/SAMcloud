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

import contextlib
import itertools
import json
import math
import re
import sqlite3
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
MAX_STEP = 4.0  # times the usual step; correct recordings (home, office, playground) reach 2.0, one storey is 7.7
REAL_JUMP = 3.0  # times the 99.5th percentile of the other steps; false alarms reach 1.9, moved parts start at 3.9
WRONG_PLACES_RECORD = "wrong_places.json"  # beside the sparse models, for the project page
MAX_MOVED_SHARE = 0.3  # of a video; above that the check is more likely wrong than the model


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


def video_tracks(manifest_path: Path) -> list[list[int]]:
    """Panorama numbers of every 360 degree video in recording order. Photos are single stations and belong to none."""
    if not Path(manifest_path).is_file():
        return []
    tracks: dict[tuple, list[int]] = {}
    for entry in json.loads(Path(manifest_path).read_text(encoding="utf-8"))["panoramas"]:
        if entry.get("video"):
            tracks.setdefault((entry.get("recording"), entry["video"]), []).append(_number(entry["source_id"]))
    return list(tracks.values())


def _number(name: str) -> int | None:
    """Number of the panorama a cube face belongs to, None for other images."""
    found = re.fullmatch(r"panorama_(\d+)", Path(name).stem)
    return int(found[1]) if found else None


def _usual_step(path: np.ndarray, steps: np.ndarray) -> float:
    """Usual step while the camera moves. ``steps[i]`` leads from ``path[i]`` to ``path[i + 1]``.

    A camera that stands still trembles a little. A step therefore only counts once the camera is half a usual step away
    from the last place that counted. The two largest steps (there and back) or 2 percent do not set the first guess.
    """
    ordered = np.sort(steps)
    usual = float(ordered[max(0, len(steps) - 1 - max(2, math.ceil(0.02 * len(steps))))])
    for _ in range(20):
        place, counted = path[0], []
        for position, step in zip(path[1:], steps):
            if step > 0 and np.linalg.norm(position - place) >= usual / 2:
                place = position
                counted.append(step)
        found = float(np.median(counted)) if counted else usual
        if found >= usual:
            break
        usual = found
    return usual


def _jump_limit(positions: dict[int, np.ndarray]) -> float:
    """Longest step per panorama that still belongs to a continuous recording."""
    numbers = sorted(positions)
    path = np.array([positions[number] for number in numbers])
    return MAX_STEP * _usual_step(path, np.linalg.norm(np.diff(path, axis=0), axis=1) / np.diff(numbers))


def folded(positions: dict[int, np.ndarray]) -> set[int]:
    """Panoramas of one video (number: camera position) that lie apart from the rest although the recording is continuous.

    A wrong loop moves a part of the recording to another place, mostly by one storey. The path then jumps there and back.
    The parts between jumps that fit together and hold the most panoramas are kept.
    """
    numbers = sorted(positions)
    if len(numbers) < 3:
        return set()
    steps = {(a, b): float(np.linalg.norm(positions[b] - positions[a])) / (b - a) for a, b in zip(numbers, numbers[1:])}
    limit = _jump_limit(positions)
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


def moved_parts(positions: dict[int, np.ndarray], tracks: list[list[int]]) -> tuple[set[int], set[int]]:
    """Moved panoramas of all videos, and those of videos where so many stand out that the check itself is in doubt."""
    moved, unclear = set(), set()
    for track in tracks:
        own = {number: positions[number] for number in track if number in positions}
        found = folded(own)
        (unclear if len(found) > MAX_MOVED_SHARE * len(own) else moved).update(found)
    return moved, unclear


def unsolved_places(project_directory: Path) -> int:
    """Panoramas of the last camera alignment that stand apart from their video and could not be corrected."""
    try:
        record = json.loads((Path(project_directory) / "products" / "sparse" / WRONG_PLACES_RECORD).read_text(encoding="utf-8"))
        return record["moved"] - record["placed_again"] + record["unclear"]
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def _shifted(before: dict[int, np.ndarray], after: dict[int, np.ndarray], moved: set[int], tracks: list[list[int]]) -> set[int]:
    """The ``moved`` panoramas that stand clearly elsewhere in the new model: by more than half a jump."""
    from samcloud.drone.quality import umeyama

    kept = sorted((before.keys() & after.keys()) - moved)
    scale, rotation, offset = umeyama(np.array([after[number] for number in kept]), np.array([before[number] for number in kept]))
    shifted = set()
    for track in tracks:
        if own := {number for number in track if number in moved and number in after}:
            limit = _jump_limit({number: before[number] for number in track if number in before}) / 2
            shifted |= {number for number in own
                        if np.linalg.norm(scale * rotation @ after[number] + offset - before[number]) > limit}
    return shifted


def _real_jumps(positions: dict[int, np.ndarray], tracks: list[list[int]], suspects: set[int]) -> set[int]:
    """The ``suspects`` whose part is reached by a jump that no trembling or fast walking explains."""
    real = set()
    for track in tracks:
        numbers = [number for number in sorted(track) if number in positions]
        steps = [(a, b, float(np.linalg.norm(positions[b] - positions[a])) / (b - a)) for a, b in zip(numbers, numbers[1:])]
        rest = [step for a, b, step in steps if (a in suspects) == (b in suspects)]
        for a, b, step in steps:
            if rest and (a in suspects) != (b in suspects) and step > REAL_JUMP * np.percentile(rest, 99.5):
                part = numbers.index(a if a in suspects else b)
                for side in (numbers[part:], numbers[part::-1]):
                    real.update(itertools.takewhile(suspects.__contains__, side))
    return real


def _positions(model) -> dict[int, np.ndarray]:
    """Mean camera position per panorama."""
    faces: dict[int, list] = {}
    for image in model.images.values():
        if image.has_pose and (number := _number(image.name)) is not None:
            faces.setdefault(number, []).append(image.projection_center())
    return {number: np.mean(centers, axis=0) for number, centers in faces.items()}


def _error(model) -> float:
    model.update_point_3d_errors()
    return model.compute_mean_reprojection_error()


def _right_images(model, wrong: set[int]) -> int:
    return sum(image.has_pose and _number(image.name) not in wrong for image in model.images.values())


def _database_without_loops(source: Path, target: Path, moved: set[int], tracks: list[list[int]]) -> None:
    """Copy what the mapper needs, without the distant pairs of the moved panoramas. The source stays as it is."""
    import pycolmap

    track_of = {number: index for index, track in enumerate(tracks) for number in track}
    for suffix in ("", "-wal", "-shm"):  # left over from an interrupted repair
        target.with_name(target.name + suffix).unlink(missing_ok=True)
    with contextlib.closing(sqlite3.connect(target)) as database:
        database.execute("ATTACH ? AS source", (str(source),))
        tables = database.execute("SELECT name, sql FROM source.sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'").fetchall()
        for name, statement in tables:
            database.execute(statement)
            if name not in ("descriptors", "matches"):
                database.execute(f'INSERT INTO main."{name}" SELECT * FROM source."{name}"')
        for (statement,) in database.execute("SELECT sql FROM source.sqlite_master WHERE type = 'index' AND sql IS NOT NULL").fetchall():
            database.execute(statement)
        version = database.execute("PRAGMA source.user_version").fetchone()[0]
        database.execute(f"PRAGMA main.user_version = {int(version)}")
        number = {image_id: _number(name) for image_id, name in database.execute("SELECT image_id, name FROM main.images")}
        distant = []
        for (pair_id,) in database.execute("SELECT pair_id FROM main.two_view_geometries"):
            a, b = (number[image_id] for image_id in pycolmap.pair_id_to_image_pair(pair_id))
            near = (a is not None and b is not None and track_of.get(a) == track_of.get(b)
                    and abs(a - b) <= PANORAMA_NEIGHBORING_FRAMES)
            if {a, b} & moved and not near:
                distant.append((pair_id,))
        database.executemany("DELETE FROM main.two_view_geometries WHERE pair_id = ?", distant)
        database.commit()


def repair(model_dir: Path, database_path: Path, tracks: list[list[int]], continue_mapper) -> tuple[Path, dict[str, int]]:
    """Place the parts of a video again that a wrong loop moved elsewhere, this time without their loops.

    ``continue_mapper(database, input, output)`` registers the missing panoramas of a model. Neither the model nor the
    database is changed: the repaired model lies beside the old one and is only returned when it is better. Otherwise the
    old model is returned: a real jump (a lift, a cut in the video) must not cost a part of the building. Panoramas that come
    back to the same place without their loops are taken to be right (``in_place``), unless a large jump leads there: then
    they still count as not corrected.
    """
    if not tracks:  # photos only: every station may lie anywhere
        return model_dir, {"moved": 0, "placed_again": 0, "unclear": 0}
    import pycolmap

    model = pycolmap.Reconstruction(model_dir)
    before = _positions(model)
    moved, unclear = moved_parts(before, tracks)
    record = {"moved": len(moved), "placed_again": 0, "unclear": len(unclear)}
    if unclear:
        print(f"WARNING: {len(unclear)} panoramas seem to lie apart from the rest of their video. That is too many for wrong "
              "loops, so nothing was changed. Please check the camera positions.", flush=True)
    if not moved:
        return model_dir, record
    print(f"WARNING: {len(moved)} panoramas jumped to another place ({min(moved)}-{max(moved)}). Placing them again.", flush=True)
    right, error = _right_images(model, moved | unclear), _error(model)
    wrong_images = _right_images(model, unclear) - right
    start, result, repaired = (model_dir.with_name(f"{model_dir.name}_{name}")
                               for name in ("without_moved", "placed_again", "repaired"))
    for folder in (start, result, repaired):
        folder.mkdir(exist_ok=True)
        for old in folder.glob("*.bin"):  # of an earlier, interrupted repair
            old.unlink()
    for frame_id in {image.frame_id for image in model.images.values() if image.has_pose and _number(image.name) in moved}:
        model.deregister_frame(frame_id)
    model.write(start)
    reduced = Path(database_path).with_name("wrong_places.db")
    try:
        _database_without_loops(Path(database_path), reduced, moved, tracks)
        continue_mapper(reduced, start, result)
        model = pycolmap.Reconstruction(result)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as failure:  # the old model is still there
        print(f"WARNING: The panoramas could not be placed again: {failure}", flush=True)
        return model_dir, record
    finally:
        reduced.unlink(missing_ok=True)
    after = _positions(model)
    shifted = _shifted(before, after, moved, tracks)
    stayed = (moved & after.keys()) - shifted
    still, still_unclear = moved_parts(after, tracks)
    jumping = _real_jumps(after, tracks, (still | still_unclear) & stayed)  # back at the old place, but still a jump
    if not shifted and len(stayed) >= len(moved) / 2:
        print(f"{'WARNING: ' if jumping else ''}The {len(moved)} panoramas stand at the same place without their loops, "
              f"{len(jumping)} of them after a large jump. The old model stays.", flush=True)
        return model_dir, {**record, "moved": len(jumping), "in_place": len(moved) - len(jumping)}
    still -= stayed
    now, new_error = _right_images(model, still | still_unclear), _error(model)
    needed = 1.0 if stayed else 0.8  # if some came back to their old place, they may be right: then no image may get lost
    better = (not still and len(still_unclear) <= len(unclear) and now >= right + needed * wrong_images
              and new_error <= 1.1 * error)
    print(f"{'Placed again' if better else 'WARNING: Repair rejected, the old model stays'}: jumping panoramas {len(moved)} -> "
          f"{len(still | jumping)}, images that fit {right} -> {now}, error {error:.3f} -> {new_error:.3f} px.", flush=True)
    if not better:
        return model_dir, record
    model.write(repaired)
    return repaired, {**record, "placed_again": len(moved) - len(jumping)}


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
