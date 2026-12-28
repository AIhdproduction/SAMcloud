# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Photos without usable GPS: find the control points without help and keep the proposal until the user has decided.

``target_proposals.json`` beside the control point file holds the different solutions, best first. The active one fills
``detections.json``; nothing is adjusted before the user has confirmed it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.control_points.georeference import coordinates_to_ecef, enu_rotation_at_ecef
from samcloud.control_points.manual_marks import marks_of
from samcloud.control_points.repository import write_text_at_once
from samcloud.control_points.target_match import WEAK_LOG_CHANCE, Prior, Solution, match_points
from samcloud.control_points.target_search import TargetCandidate, merge_finds, photo_views, search_photos, visible_photos

PROPOSALS_NAME = "target_proposals.json"
# A manual click within this distance still means the same proposed target when switching back to a solution.
SAME_MARK_PX = 40.0


def model_cameras(reconstruction: Any) -> tuple[np.ndarray, np.ndarray]:
    """Camera positions and the rough vertical of the model (against the mean viewing direction)."""
    images = [reconstruction.image(image_id) for image_id in reconstruction.reg_image_ids()]
    centres = np.asarray([image.projection_center() for image in images], dtype=float)
    down = np.mean([np.asarray(image.cam_from_world().matrix(), dtype=float)[2, :3] for image in images], axis=0)
    return centres, -down / max(float(np.linalg.norm(down)), 1e-12)


def survey_frame(points: Any, crs: str, *, local: bool) -> dict[str, np.ndarray]:
    """Control points in metres with z up, around their middle."""
    coordinates = points[["x", "y", "z"]].to_numpy(dtype=float)
    if not local:
        coordinates = coordinates_to_ecef(coordinates, crs)
    middle = coordinates.mean(axis=0)
    axes = np.eye(3) if local else enu_rotation_at_ecef(middle)
    return dict(zip(points["name"].astype(str), (coordinates - middle) @ axes.T, strict=True))


def find_candidates(reconstruction: Any, image_paths: dict[str, Path]) -> list[TargetCandidate]:
    names = sorted(str(reconstruction.image(image_id).name) for image_id in reconstruction.reg_image_ids())

    def progress(done: int, total: int) -> None:
        if done % 50 == 0 or done == total:
            print(f"Searching the photos for targets: {done} of {total}.", flush=True)

    return merge_finds(reconstruction, search_photos(image_paths, names, progress=progress))


def match_candidates(
    reconstruction: Any, candidates: list[TargetCandidate], survey: dict[str, np.ndarray], *, prior: Prior | None = None,
    up: np.ndarray | None = None,
) -> list[Solution]:
    if not candidates:
        return []
    cameras, looked_up = model_cameras(reconstruction)
    views = photo_views(reconstruction)
    return match_points(
        survey, np.asarray([item.xyz for item in candidates]), np.asarray([item.score for item in candidates]),
        cameras, looked_up if up is None else up, prior=prior,
        visible=lambda xyz: int(visible_photos(views, np.asarray(xyz, dtype=float)[None])[0]),
    )


def match_metric_candidates(
    reconstruction: Any, candidates: list[TargetCandidate], survey: dict[str, np.ndarray], model_to_enu: np.ndarray,
) -> list[Solution]:
    """Match in the metric frame the GPS of the cameras gives: scale, direction and position are roughly known."""
    if not candidates:
        return []
    return match_points(
        survey, np.asarray([item.xyz for item in candidates]), np.asarray([item.score for item in candidates]),
        model_cameras(reconstruction)[0] @ model_to_enu.T, np.array([0.0, 0.0, 1.0]), prior=Prior(),
    )


def proposal_key(points: Any, reconstruction: Any) -> str:
    """Changes with the coordinate file and the photos, not with a repeated alignment."""
    names = sorted(str(reconstruction.image(image_id).name) for image_id in reconstruction.reg_image_ids())
    rows = [[str(row.name), float(row.x), float(row.y), float(row.z)] for row in points.itertuples(index=False)]
    return hashlib.sha256(json.dumps([rows, names]).encode("utf-8")).hexdigest()


def propose(reconstruction: Any, points: Any, crs: str, *, local: bool, image_paths: dict[str, Path]) -> dict[str, Any]:
    """Search, match and describe the solutions as they are stored."""
    candidates = find_candidates(reconstruction, image_paths)
    survey = survey_frame(points, crs, local=local)
    solutions = [item for item in match_candidates(reconstruction, candidates, survey) if item.log_chance <= WEAK_LOG_CHANCE]
    print(f"Targets: {len(candidates)} places in the photos look like one, {len(solutions)} arrangements fit the control points"
          + (f"; the best one has {len(solutions[0].pairs)} of {len(survey)} points." if solutions else "."), flush=True)
    return {
        "key": proposal_key(points, reconstruction), "active": 0, "confirmed": False,
        "solutions": [{
            "safe": item.safe, "log_chance": item.log_chance, "missing": item.missing,
            "scale": float(np.cbrt(np.linalg.det(item.matrix[:, :3]))),
            "points": {name: {"residual_m": item.residuals[name], "observations": candidates[index].observations}
                       for name, index in item.pairs.items()},
        } for item in solutions],
    }


def load_proposals(directory: Path) -> dict[str, Any] | None:
    try:
        value = json.loads((directory / PROPOSALS_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) and isinstance(value.get("solutions"), list) else None


def save_proposals(directory: Path, proposals: dict[str, Any]) -> None:
    write_text_at_once(directory / PROPOSALS_NAME, json.dumps(proposals, indent=1) + "\n")


def active_solution(proposals: dict[str, Any] | None) -> dict[str, Any] | None:
    """The solution shown to the user; None when none was found or all were refused."""
    if proposals is None or not 0 <= int(proposals.get("active", 0)) < len(proposals["solutions"]):
        return None
    return proposals["solutions"][int(proposals.get("active", 0))]


def apply_solution(detections: dict[str, dict[str, Any]], solution: dict[str, Any] | None) -> None:
    """Replace proposed observations by those of ``solution``; what the user marked stays."""
    for name, entry in detections.items():
        entry.pop("proposed", None)
        entry.pop("residual_m", None)
        entry["observations"] = [item for item in entry["observations"] if item.get("source") == "manual"]  # also those switched off
        entry["triangulated_model_xyz"] = None
        found = (solution or {}).get("points", {}).get(name)
        if not found:
            continue
        by_image = {item["image"]: item for item in found["observations"]}
        marks = marks_of(entry)
        distances = [
            float(np.hypot(item["u"] - by_image[item["image"]]["u"], item["v"] - by_image[item["image"]]["v"]))
            for item in marks if item["image"] in by_image
        ]
        if not marks or (distances and max(distances) <= SAME_MARK_PX):
            clicked = {item["image"] for item in entry["observations"]}
            entry["observations"] += [dict(item) for item in found["observations"] if item["image"] not in clicked]
            entry["proposed"], entry["residual_m"] = True, float(found["residual_m"])
