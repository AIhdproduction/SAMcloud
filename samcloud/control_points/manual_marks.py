# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Control points of photos without usable GPS: the user marks a few by hand, they place the whole model.

A model without GPS has an unknown scale, position and orientation. Three points marked in two photos each, not on one
line, give the similarity to the survey coordinates; from then on every other point can be predicted in the photos.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from samcloud.control_points.adjustment import robust_helmert
from samcloud.control_points.apriltags import tags_are_non_collinear
from samcloud.control_points.auto_detect import project_point, triangulate_observations
from samcloud.control_points.georeference import coordinates_to_ecef, enu_rotation_at_ecef
from samcloud.control_points.point_check import check_proposal

MIN_MARKED_POINTS = 3
MIN_MARKED_PHOTOS = 2
MARK_INLIER_PX = 6.0  # a click by hand on a large photo is less exact than a detected target
# Two photos nearly side by side place a point badly, and a model without coordinates may be bent a little:
# one metre, on large sites one percent of the size.
MARK_FIT_M = 1.0
MARK_FIT_RATIO = 0.01


class MarksNeeded(ValueError):
    """The marked points do not place the model yet. ``reason``: few, inconsistent, collinear, mismatch."""

    def __init__(self, reason: str, names: list[str] | None = None) -> None:
        super().__init__(f"{reason}: {', '.join(names or [])}")
        self.reason, self.names = reason, list(names or [])


class MarkedSeed(NamedTuple):
    matrix: np.ndarray  # model -> references, [sR | t]
    references: dict[str, np.ndarray]  # metres around the middle of the marked points
    targets: dict[str, np.ndarray]  # ECEF, or the local survey coordinates
    marked: dict[str, np.ndarray]  # marked points, triangulated in the model


def marks_of(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Active clicks of one point; where SAMcloud proposed the point also the targets it found."""
    return [item for item in entry.get("observations", [])
            if item.get("enabled", True) and (item.get("source") == "manual" or entry.get("proposed"))]


def usable_marks(detections: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Number of marked photos per point that may place the model (check points and switched-off points do not)."""
    return {name: len(marks_of(entry)) for name, entry in detections.items()
            if entry.get("role") == "pass" and not entry.get("disabled_by_reviewer")}


def unmarked_detections(points: Any, existing: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """One entry per point of the coordinate file; what the user marked or switched off stays, the rest starts empty."""
    result = {}
    for row in points.itertuples(index=False):
        old = existing.get(str(row.name), {})
        off = bool(old.get("disabled_by_reviewer", False))
        result[str(row.name)] = {
            "role": str(row.role), "enabled": not off, "status": "disabled" if off else "needs_review",
            "disabled_by_reviewer": off, "triangulated_model_xyz": None,
            "observations": [dict(item) for item in old.get("observations", []) if item.get("source") == "manual" or old.get("proposed")],
        }
        if old.get("proposed"):
            result[str(row.name)]["proposed"] = True
    return result


def _some_marks(entry: dict[str, Any], *, limit: int = 10) -> list[dict[str, Any]]:
    """Clicks first, then targets found in photos spread over the flight; ten place a point as well as eighty."""
    marks = marks_of(entry)
    clicks = [item for item in marks if item.get("source") == "manual"]
    found = [item for item in marks if item.get("source") != "manual"]
    room = max(0, limit - len(clicks))
    if len(found) > room:
        found = [found[int(index)] for index in np.linspace(0, len(found) - 1, room)] if room else []
    return clicks + found


def settle_corrections(reconstruction: Any, detections: dict[str, dict[str, Any]], *, limit_px: float = 25.0) -> None:
    """A click far from the proposed target means another place: the targets found for this point are dropped."""
    for entry in detections.values():
        if not entry.get("proposed"):
            continue
        clicks = [item for item in entry["observations"] if item.get("source") == "manual" and item.get("enabled", True)]
        found = [item for item in _some_marks(entry) if item.get("source") != "manual"]
        if not clicks or not found:
            continue
        agrees = False
        try:
            xyz = triangulate_observations(reconstruction, found, inlier_px=MARK_INLIER_PX)[0]
        except ValueError:
            xyz = None
        for item in clicks if xyz is not None else []:
            image = reconstruction.find_image_with_name(str(item["image"]))
            uv = None if image is None else project_point(image, reconstruction.camera(image.camera_id), xyz, margin_px=float("inf"))
            agrees = uv is not None and bool(np.hypot(uv[0] - item["u"], uv[1] - item["v"]) <= limit_px)
            if not agrees:
                break
        if not agrees:
            entry["observations"] = [item for item in entry["observations"] if item.get("source") == "manual"]
            entry.pop("proposed", None)
            entry.pop("residual_m", None)


def seed_from_marks(reconstruction: Any, points: Any, detections: dict[str, dict[str, Any]], crs: str, *, local: bool) -> MarkedSeed:
    """Similarity model -> survey coordinates from the marked points; raises :class:`MarksNeeded` with the reason."""
    ready = [name for name, count in usable_marks(detections).items() if count >= MIN_MARKED_PHOTOS]
    if len(ready) < MIN_MARKED_POINTS:
        raise MarksNeeded("few")
    marked, failed = {}, []
    for name in ready:
        try:
            marked[name] = triangulate_observations(reconstruction, _some_marks(detections[name]), inlier_px=MARK_INLIER_PX)[0]
        except ValueError:
            failed.append(name)
    if len(marked) < MIN_MARKED_POINTS:
        raise MarksNeeded("inconsistent", failed)
    names = [str(name) for name in points["name"]]
    coordinates = points[["x", "y", "z"]].to_numpy(dtype=float)
    # Around the middle of the marked points: large survey coordinates would cost the adjustment its precision.
    targets = dict(zip(names, coordinates if local else coordinates_to_ecef(coordinates, crs), strict=True))
    centre = np.mean([targets[name] for name in marked], axis=0)
    axes = np.eye(3) if local else enu_rotation_at_ecef(centre)
    references = {name: axes @ (targets[name] - centre) for name in names}
    placed = np.asarray([references[name] for name in marked])
    if not tags_are_non_collinear(placed):
        raise MarksNeeded("collinear", list(marked))
    fit = robust_helmert(marked, references, inlier_m=max(MARK_FIT_M, MARK_FIT_RATIO * float(np.linalg.norm(np.ptp(placed, axis=0)))))
    if fit is None:
        raise MarksNeeded("mismatch", list(marked))
    if fit["outliers"]:
        raise MarksNeeded("mismatch", fit["outliers"])
    for name, residual in fit["residuals_m"].items():
        detections[name]["residual_m"] = residual
    checked = check_proposal(marked, references, _pixel_on_ground(reconstruction, marked) * float(np.cbrt(np.linalg.det(fit["matrix"][:, :3]))))
    for name, entry in detections.items():
        entry.pop("check_m", None)
        entry.pop("check_limit_m", None)
        if name in checked:
            entry["check_m"], entry["check_limit_m"] = checked[name]
    return MarkedSeed(fit["matrix"], references, targets, marked)


def _pixel_on_ground(reconstruction: Any, marked: dict[str, np.ndarray]) -> float:
    """Size of a photo pixel at the marked points, in model units."""
    middle = np.mean(list(marked.values()), axis=0)
    images = [reconstruction.image(image_id) for image_id in reconstruction.reg_image_ids()]
    return float(np.median([np.linalg.norm(image.projection_center() - middle) / reconstruction.camera(image.camera_id).mean_focal_length()
                            for image in images]))


def predict_from_marks(reconstruction: Any, seed: MarkedSeed, detections: dict[str, dict[str, Any]]) -> None:
    """Suggest where every point lies in the photos (``predictions`` of the detections)."""
    linear, shift = seed.matrix[:, :3], seed.matrix[:, 3]
    images = [reconstruction.image(image_id) for image_id in sorted(reconstruction.reg_image_ids())]
    for name, entry in detections.items():
        if name not in seed.references:
            continue
        xyz = np.linalg.solve(linear, seed.references[name] - shift)
        found = ((image.name, project_point(image, reconstruction.camera(image.camera_id), xyz, margin_px=0.0)) for image in images)
        entry["predictions"] = [{"image": str(image), "u": uv[0], "v": uv[1]} for image, uv in found if uv is not None]
        expected = {item["image"]: item for item in entry["predictions"]}
        for item in entry["observations"]:
            for key in ("reprojected_u", "reprojected_v", "reprojection_px"):
                item.pop(key, None)
            if (place := expected.get(item["image"])) is not None:
                item.update(reprojected_u=place["u"], reprojected_v=place["v"],
                            reprojection_px=float(np.hypot(place["u"] - item["u"], place["v"] - item["v"])))


def drop_contradicting_detections(reconstruction: Any, seed: MarkedSeed, detections: dict[str, dict[str, Any]], *, limit_px: float = 25.0) -> None:
    """What the user marked decides: an automatic find of such a point somewhere else is another object."""
    for name, xyz in seed.marked.items():
        for item in detections[name]["observations"]:
            image = reconstruction.find_image_with_name(str(item["image"])) if item.get("source") == "auto" else None
            if image is None:
                continue
            uv = project_point(image, reconstruction.camera(image.camera_id), xyz, margin_px=float("inf"))
            if uv is None or np.hypot(uv[0] - item["u"], uv[1] - item["v"]) > limit_px:
                item["enabled"] = False
