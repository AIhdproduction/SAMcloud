# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Validated data helpers for the sparse-cloud control-point review."""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image

from samcloud.acquisition.video import effective_image_directory
from samcloud.app.i18n import t
from samcloud.control_points.apriltags import load_tag_detections
from samcloud.control_points.manual_marks import (
    MIN_MARKED_PHOTOS, MIN_MARKED_POINTS, MarksNeeded, predict_from_marks, seed_from_marks, settle_corrections, usable_marks,
)
from samcloud.control_points.point_check import final_levels, noticeable_points, searched_height
from samcloud.control_points.repository import load_detections, read_control_points, save_detections, write_text_at_once
from samcloud.control_points.target_proposal import active_solution, apply_solution, load_proposals, save_proposals
from samcloud.core.images import read_stored


MIN_CROP_SIZE = 16
MAX_CROP_SIZE = 512
DEFAULT_CROP_SIZE = 96


def displayed_pixel_to_original(
    display_x: float, display_y: float, *, origin_x: float, origin_y: float, zoom: float,
) -> tuple[float, float]:
    """Map a displayed pixel-centre click to original top-left pixel coordinates."""
    if not math.isfinite(zoom) or zoom <= 0:
        raise ValueError("Zoom must be a positive finite number")
    return ((float(display_x) - float(origin_x)) / zoom, (float(display_y) - float(origin_y)) / zoom)


def _json_safe(value: Any) -> Any:
    """Replace NaN/inf (not valid JSON) with None, recursively."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    return value


def marker_payload(project_directory: Path) -> dict[str, object]:
    """Return every persisted marker in the final sparse-model coordinate frame."""
    control_directory = project_directory / "control_points"
    detections = load_detections(control_directory / "detections.json")
    report = _load_report(project_directory / "reports" / "control_points_report.json")
    report_points = {str(point.get("name")): point for point in report.get("points", []) if isinstance(point, dict)}
    tag_report = _load_report(project_directory / "reports" / "apriltag_report.json")
    tag_entries = {}
    for tag in tag_report.get("tags", []):
        if isinstance(tag, dict):
            try:
                tag_entries[int(tag.get("id"))] = tag
            except (TypeError, ValueError):
                continue
    markers = []
    for name, entry in detections.items():
        report_point = report_points.get(name, {})
        enabled = bool(entry.get("enabled", report_point.get("enabled", True)))
        status = str(entry.get("status", report_point.get("status", "needs_review")))
        xyz = entry.get("triangulated_model_xyz")
        photos: list[dict[str, Any]] = []
        observed_images: set[str] = set()
        for obs in entry.get("observations", []):
            if not isinstance(obs, dict):
                continue
            image_name = obs.get("image")
            if image_name is not None:
                observed_images.add(str(image_name))
            photos.append({
                "image": image_name,
                "u": obs.get("u"),
                "v": obs.get("v"),
                "kind": "manual" if obs.get("source") == "manual" else "auto",
                "enabled": bool(obs.get("enabled", True)),
                "reprojected_u": obs.get("reprojected_u"),
                "reprojected_v": obs.get("reprojected_v"),
                "reprojection_px": obs.get("reprojection_px"),
                "score": obs.get("score"),
            })
        seen_predicted_images: set[str] = set()
        for pred in entry.get("predictions") or []:
            if not isinstance(pred, dict):
                continue
            image_name = pred.get("image")
            if image_name is None:
                continue
            image_str = str(image_name)
            if image_str in observed_images or image_str in seen_predicted_images:
                continue
            seen_predicted_images.add(image_str)
            pred_u = pred.get("u")
            pred_v = pred.get("v")
            photos.append({
                "image": image_name,
                "u": pred_u,
                "v": pred_v,
                "kind": "predicted",
                "enabled": False,
                "reprojected_u": pred_u,
                "reprojected_v": pred_v,
                "reprojection_px": None,
                "score": None,
            })
        marker_entry = {
            "name": name,
            "role": str(entry.get("role", report_point.get("role", "pass"))),
            "enabled": enabled,
            "state": status,
            "state_color": _state_color(enabled, status, str(entry.get("role", "pass"))),
            "coordinates": xyz if isinstance(xyz, list) and len(xyz) == 3 else None,
            "errors": {
                "x_m": _finite_or_none(report_point.get("error_x_m")),
                "y_m": _finite_or_none(report_point.get("error_y_m")),
                "z_m": _finite_or_none(report_point.get("error_z_m")),
                "total_m": _finite_or_none(report_point.get("error_3d_m", report_point.get("residual_m", entry.get("residual_m")))),
                "reprojection_px": _finite_or_none(report_point.get("reprojection_rms_px")),
            },
            "projections": int(report_point.get("projections", len(entry.get("observations", [])))),
            "observations": entry.get("observations", []),
            "photos": photos,
        }
        tag_match = re.fullmatch(r"TAG(\d+)", str(name))
        if tag_match:
            tag_id = int(tag_match.group(1))
            tag_info = tag_entries.get(tag_id, {})
            marker_entry.update(kind="apriltag", tag_id=tag_id)
            if tag_info.get("size_mm_after") is not None:
                marker_entry["tag_size_mm"] = tag_info.get("size_mm_after")
            if tag_info.get("deviation_pct") is not None:
                marker_entry["tag_deviation_pct"] = tag_info.get("deviation_pct")
        markers.append(marker_entry)
    present = {str(marker["name"]) for marker in markers}
    markers.extend(marker for marker in apriltag_marker_payload(project_directory) if marker["name"] not in present)
    payload = {"gate": report.get("gate", {"passed": False, "reasons": []}), "totals": report.get("totals", {}), "markers": markers}
    if marks := _manual_marks(report):
        payload.update(images=marks["images"], message=marks_text(project_directory), marks_ready=marks_ready(project_directory))
        payload["can_go_back"] = _waits_for_marks(report) and _can_go_back(load_proposals(control_directory))
        if proposal := proposal_state(project_directory):
            payload["proposal"] = proposal
            for marker in markers:
                entry = detections.get(marker["name"], {})
                off, limit = entry.get("check_m"), entry.get("check_limit_m")
                used = entry.get("residual_m") is not None and marker["enabled"]
                # with three points nothing is left to measure against: look at them
                marker["light"] = "none" if not used else "green" if off is not None and off <= limit else "yellow"
    if report.get("points"):
        levels = final_levels(report["points"])
        for marker in markers:
            marker.setdefault("light", levels.get(marker["name"], "none") if marker["enabled"] else "none")
        payload["notice"] = " ".join(result_notices(project_directory))
    return _json_safe(payload)


def result_notices(project_directory: Path) -> list[str]:
    """What the user should know about the control points of a finished adjustment: a corrected height, points far off."""
    report = _load_report(Path(project_directory) / "reports" / "control_points_report.json")
    lines = []
    if height := searched_height(report):
        lines.append(t("gcp_review.result.height", metres=f"{height[0]:+.2f}", count=height[1]))
    if (report.get("gate") or {}).get("passed") and (points := noticeable_points(report.get("points") or [])):
        lines.append(t("gcp_review.result.noticeable", points="; ".join(
            t("gcp_review.result.point", name=name, position=f"{position * 100:.1f}", height=f"{height * 100:+.1f}")
            for name, position, height in points)))
    return lines


def too_few_points_text(project_directory: Path) -> str:
    """A coordinate file with fewer than three points places no model; the run goes on without it."""
    try:
        count = len(read_control_points(Path(project_directory) / "control_points" / "control_points.csv"))
    except (OSError, ValueError):
        return ""  # no file, or one with its own message
    return t("gcp_review.result.too_few", count=count) if count < MIN_MARKED_POINTS else ""


MARKS_LOCK = RLock()  # every click reads and writes detections.json


def _manual_marks(report: dict[str, Any]) -> dict[str, Any] | None:
    """Record of a run whose photos have no usable GPS: the points marked by hand place its model."""
    marks = report.get("manual_marks")
    return marks if isinstance(marks, dict) and isinstance(marks.get("images"), list) else None


def _waits_for_marks(report: dict[str, Any]) -> bool:
    return _manual_marks(report) is not None and "manual seeds needed" in ((report.get("gate") or {}).get("reasons") or [])


def _marks_state(project_directory: Path) -> tuple[dict[str, Any], dict[str, int]]:
    report = _load_report(project_directory / "reports" / "control_points_report.json")
    if not _waits_for_marks(report):
        return {}, {}
    return report["manual_marks"], usable_marks(load_detections(project_directory / "control_points" / "detections.json"))


def search_open(project_directory: Path) -> bool:
    """Whether the search for the control points was stopped: a continued run repeats it unless enough points are marked."""
    marks, counts = _marks_state(Path(project_directory))
    return bool(marks.get("search_open")) and sum(count >= MIN_MARKED_PHOTOS for count in counts.values()) < MIN_MARKED_POINTS


def marks_ready(project_directory: Path) -> bool:
    """Whether the points marked so far place the model."""
    marks, counts = _marks_state(Path(project_directory))
    if proposal_state(project_directory):
        return False  # what SAMcloud found itself is only used after the user has agreed
    return bool(marks) and not marks.get("reason") and sum(count >= MIN_MARKED_PHOTOS for count in counts.values()) >= MIN_MARKED_POINTS


def proposal_state(project_directory: Path) -> dict[str, Any] | None:
    """The control points SAMcloud found without help, as long as the user has neither confirmed nor refused them."""
    project_directory = Path(project_directory)
    marks, counts = _marks_state(project_directory)
    proposals = load_proposals(project_directory / "control_points") if marks else None
    solution = active_solution(proposals)
    if solution is None or proposals.get("confirmed"):
        return None
    detections = load_detections(project_directory / "control_points" / "detections.json")
    used = {name for name, count in counts.items() if count >= MIN_MARKED_PHOTOS}
    residuals = [float(detections[name]["residual_m"]) for name in used if detections[name].get("residual_m") is not None]
    return {
        "safe": bool(solution.get("safe")) and marks.get("reason") in {None, "unconfirmed"} and len(used) > MIN_MARKED_POINTS,
        "matched": len(used), "total": len(detections), "rms_m": float(np.sqrt(np.mean(np.square(residuals)))) if residuals else 0.0,
        "missing": [name for name in solution.get("missing", []) if name not in used and not detections.get(name, {}).get("disabled_by_reviewer")],
        "others": len(proposals["solutions"]) - int(proposals.get("active", 0)) - 1,
    }


def _can_go_back(proposals: dict[str, Any] | None) -> bool:
    return bool(proposals and not proposals.get("confirmed") and 0 < int(proposals.get("active", 0)) <= len(proposals["solutions"]))


def decide_proposal(project_directory: Path, accept: bool, *, previous: bool = False) -> None:
    """Confirm the current proposal or switch proposals, keeping any manual clicks."""
    project_directory = Path(project_directory)
    directory = project_directory / "control_points"
    with MARKS_LOCK:
        proposals = load_proposals(directory)
        proposal = proposal_state(project_directory)
        if previous:
            if accept or not _can_go_back(proposals) or not _marks_state(project_directory)[0]:
                raise ValueError(t("gcp_review.marks.no_proposal"))
        elif proposal is None:
            raise ValueError(t("gcp_review.marks.no_proposal"))
        if accept:
            if proposal["matched"] < MIN_MARKED_POINTS or _marks_state(project_directory)[0].get("reason") not in {None, "unconfirmed"}:
                raise ValueError(marks_text(project_directory))
            proposals["confirmed"] = True
            save_proposals(directory, proposals)
        else:
            proposals["active"] = int(proposals.get("active", 0)) + (-1 if previous else 1)
            detections = load_detections(directory / "detections.json")
            apply_solution(detections, active_solution(proposals))
            save_proposals(directory, proposals)
            save_detections(directory / "detections.json", detections)
    refresh_marks(project_directory)


def withdraw_confirmation(project_directory: Path) -> None:
    """The run could not go on after the confirmation: the question stays open."""
    directory = Path(project_directory) / "control_points"
    with MARKS_LOCK:
        if (proposals := load_proposals(directory)) is not None:
            save_proposals(directory, {**proposals, "confirmed": False})


def _proposal_text(proposal: dict[str, Any], marks: dict[str, Any]) -> str:
    lines = [t("gcp_review.marks.found", matched=proposal["matched"], total=proposal["total"], metres=f"{proposal['rms_m']:.2f}")]
    if marks.get("reason") in {"inconsistent", "collinear", "mismatch"}:
        lines.append(t(f"gcp_review.marks.{marks['reason']}", names=", ".join(marks.get("names") or [])))
    elif proposal["matched"] < MIN_MARKED_POINTS:
        lines.append(t("gcp_review.marks.progress", ready=proposal["matched"], needed=MIN_MARKED_POINTS))
    else:
        lines.append(t("gcp_review.marks.sure" if proposal["safe"] else "gcp_review.marks.unsure"))
        if proposal["matched"] == MIN_MARKED_POINTS:
            lines.append(t("gcp_review.marks.no_check"))
    if proposal["missing"]:
        lines.append(t("gcp_review.marks.missing", names=", ".join(proposal["missing"])))
    lines.append(t("gcp_review.marks.decide"))
    if proposal["others"] > 0:
        lines.append(t("gcp_review.marks.others", count=proposal["others"]))
    return " ".join(lines)


def marks_text(project_directory: Path) -> str:
    """What the user has to do before a run without usable GPS can go on; empty when it does not wait for that."""
    marks, counts = _marks_state(Path(project_directory))
    if not marks:
        return ""
    if proposal := proposal_state(project_directory):
        return _proposal_text(proposal, marks)
    ready = sum(count >= MIN_MARKED_PHOTOS for count in counts.values())
    if search_open(project_directory):
        return t("gcp_review.marks.search_stopped")
    proposals = load_proposals(Path(project_directory) / "control_points")
    if proposals and proposals.get("confirmed") and ready >= MIN_MARKED_POINTS and not marks.get("reason"):
        return t("gcp_review.marks.confirmed", ready=ready)
    lines = [t("gcp_review.marks.intro")]
    if proposals is not None and not proposals.get("confirmed") and ready < MIN_MARKED_POINTS:
        lines.insert(0, t("gcp_review.marks.refused" if proposals["solutions"] else "gcp_review.marks.not_found"))
    if ready < MIN_MARKED_POINTS:
        lines.append(t("gcp_review.marks.progress", ready=ready, needed=MIN_MARKED_POINTS))
        started = [name for name, count in counts.items() if 0 < count < MIN_MARKED_PHOTOS]
        if started:
            lines.append(t("gcp_review.marks.one_more", names=", ".join(started)))
    elif marks.get("reason") in {"inconsistent", "collinear", "mismatch"}:
        lines.append(t(f"gcp_review.marks.{marks['reason']}", names=", ".join(marks.get("names") or [])))
    else:
        lines.append(t("gcp_review.marks.ready", ready=ready))
    return " ".join(lines)


@lru_cache(maxsize=1)
def _marking_model(directory: Path, _stamp: int) -> Any:
    import pycolmap

    return pycolmap.Reconstruction(directory)


def refresh_marks(project_directory: Path) -> None:
    """After a click: check whether the marked points place the model and suggest the other points in the photos."""
    project_directory = Path(project_directory)
    report_path = project_directory / "reports" / "control_points_report.json"
    detections_path = project_directory / "control_points" / "detections.json"
    with MARKS_LOCK:
        report = _load_report(report_path)
        if not _waits_for_marks(report):
            return
        detections = load_detections(detections_path)
        model = project_directory / "products" / "sparse" / "pre_gcp"
        for entry in detections.values():
            entry.pop("predictions", None)
            for key in ("residual_m", "check_m", "check_limit_m"):
                entry.pop(key, None)
        if any(entry.get("proposed") for entry in detections.values()):
            settle_corrections(_marking_model(model, (model / "images.bin").stat().st_mtime_ns), detections)
        reason, names = "few", []
        if sum(count >= MIN_MARKED_PHOTOS for count in usable_marks(detections).values()) >= MIN_MARKED_POINTS:
            reconstruction = _marking_model(model, (model / "images.bin").stat().st_mtime_ns)
            project = yaml.safe_load((project_directory / "project.samcloud.yml").read_text(encoding="utf-8")) or {}
            crs = str((project.get("settings", {}).get("control_points") or {}).get("crs") or "EPSG:2056+5728")
            points = read_control_points(project_directory / "control_points" / "control_points.csv")
            try:
                seed = seed_from_marks(reconstruction, points, detections, crs, local=crs.upper() == "LOCAL")
            except MarksNeeded as needed:
                reason, names = needed.reason, needed.names
            else:
                reason = None
                predict_from_marks(reconstruction, seed, detections)
        save_detections(detections_path, detections)
        report["manual_marks"].update(reason=reason, names=names)
        write_text_at_once(report_path, json.dumps(report, indent=2))


def apriltag_marker_payload(project_directory: Path) -> list[dict[str, Any]]:
    """One marker per usable AprilTag of reports/apriltag_report.json (empty without a report).

    Coordinate frame: centre and corners are stored in the frame of the final model. For scale-only
    panorama runs the pipeline moves the report into the gravity-aligned frame right after the gravity
    step (report["frame"] == "gravity_aligned", see transform_tag_report); in georeference mode the
    report is already in the final frame. The viewers place their points raw in the final frame, so the
    coordinates are served unchanged.

    Photos: every image of control_points/apriltag_detections.json that shows the tag becomes a
    read-only photo entry (source "apriltag"); a missing or corrupt detections file yields no photos.
    """
    tag_report = _load_report(Path(project_directory) / "reports" / "apriltag_report.json")
    tag_photos = _apriltag_photos(Path(project_directory))
    markers: list[dict[str, Any]] = []
    for tag in tag_report.get("tags", []):
        if not isinstance(tag, dict) or tag.get("status") == "insufficient":
            continue
        center = tag.get("center_xyz")
        try:
            tag_id = int(tag.get("id"))
        except (TypeError, ValueError):
            continue
        if not (isinstance(center, (list, tuple)) and len(center) == 3):
            continue
        state = "needs_review" if tag.get("status") == "outlier" else "apriltag"
        error_total = _finite_or_none(tag.get("error_3d_m"))
        photos = tag_photos.get(tag_id, [])
        marker: dict[str, Any] = {
            "name": f"TAG{tag_id}", "kind": "apriltag", "tag_id": tag_id, "role": "apriltag", "enabled": True,
            "state": state, "state_color": state,
            "coordinates": [float(value) for value in center], "corners": tag.get("corners_xyz"),
            "tag_size_mm": tag.get("size_mm_after"), "tag_deviation_pct": tag.get("deviation_pct"),
            "images": tag.get("images"), "status": tag.get("status"),
            "photos": [dict(photo) for photo in photos], "observations": [dict(photo) for photo in photos],
        }
        if error_total is not None:
            marker["errors"] = {"total_m": error_total}
        markers.append(marker)
    return _json_safe(markers)


def _apriltag_photos(project_directory: Path) -> dict[int, list[dict[str, Any]]]:
    """Photo entries per tag id from control_points/apriltag_detections.json (empty on any problem)."""
    path = project_directory / "control_points" / "apriltag_detections.json"
    if not path.is_file():
        return {}
    try:
        detections = load_tag_detections(path)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return {}
    by_tag: dict[int, list[dict[str, Any]]] = {}
    for image_name in sorted(detections):
        for observation in detections[image_name]:
            by_tag.setdefault(observation.tag_id, []).append({
                "image": image_name, "u": observation.center[0], "v": observation.center[1],
                "kind": "auto", "enabled": True,
                "corners": [[float(u), float(v)] for u, v in observation.corners], "source": "apriltag",
            })
    return by_tag


def has_apriltag_review_data(project_directory: Path) -> bool:
    """True when an AprilTag report or detection file exists, so the tag photos can be reviewed."""
    root = Path(project_directory)
    return (root / "reports" / "apriltag_report.json").is_file() or (root / "control_points" / "apriltag_detections.json").is_file()


def apriltag_warnings(project_directory: Path) -> list[str]:
    """Warnings of the AprilTag report (for the viewer info card)."""
    report = _load_report(Path(project_directory) / "reports" / "apriltag_report.json")
    return [str(item) for item in report.get("warnings", []) if isinstance(item, str)]


def image_crop(
    project_directory: Path, image: str, u: object, v: object, size: object, source: str,
) -> tuple[bytes, int, int, int]:
    """Encode an exact, unclamped integer-sliced crop without interpolation."""
    image_path = resolve_project_image(project_directory, image, source)
    try:
        center_u, center_v = float(u), float(v)
    except (TypeError, ValueError) as error:
        raise ValueError("Crop coordinates must be numbers") from error
    if not all(math.isfinite(value) for value in (center_u, center_v)):
        raise ValueError("Crop coordinates must be finite")
    crop_size = clamp_crop_size(size)
    pixels = read_stored(image_path)  # u/v are stored pixels
    if pixels is None:
        raise FileNotFoundError("Image cannot be read")
    height, width = pixels.shape[:2]
    origin_u = math.floor(center_u - crop_size / 2.0)
    origin_v = math.floor(center_v - crop_size / 2.0)
    crop = np.zeros((crop_size, crop_size, 3), dtype=np.uint8)
    img_v_min = max(0, origin_v)
    img_v_max = min(height, origin_v + crop_size)
    img_u_min = max(0, origin_u)
    img_u_max = min(width, origin_u + crop_size)
    if img_v_min < img_v_max and img_u_min < img_u_max:
        crop_v_min = img_v_min - origin_v
        crop_v_max = img_v_max - origin_v
        crop_u_min = img_u_min - origin_u
        crop_u_max = img_u_max - origin_u
        crop[crop_v_min:crop_v_max, crop_u_min:crop_u_max] = pixels[img_v_min:img_v_max, img_u_min:img_u_max]
    rendered = cv2.resize(crop, (crop_size * 2, crop_size * 2), interpolation=cv2.INTER_NEAREST)
    success, encoded = cv2.imencode(".png", rendered)
    if not success:
        raise OSError("Could not encode image crop")
    return bytes(encoded), crop_size, origin_u, origin_v


def image_overview(project_directory: Path, image: str, size: object) -> tuple[bytes, int, int, int]:
    """The whole photo as a small square picture with the meaning of :func:`image_crop` (edge length and origin in photo pixels)."""
    path = resolve_project_image(project_directory, image, "original")
    try:
        edge = max(64, min(2400, int(float(size))))
    except (TypeError, ValueError) as error:
        raise ValueError("Image size must be a number") from error
    with Image.open(path) as header:
        width, height = header.size  # as stored, like the pixels below
    square = max(width, height)
    flag = next((value for part, value in ((8, cv2.IMREAD_REDUCED_COLOR_8), (4, cv2.IMREAD_REDUCED_COLOR_4),
                                           (2, cv2.IMREAD_REDUCED_COLOR_2)) if square >= part * edge), cv2.IMREAD_COLOR)
    pixels = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), flag | cv2.IMREAD_IGNORE_ORIENTATION)
    if pixels is None:
        raise FileNotFoundError("Image cannot be read")
    edge = min(edge, square)
    shown = (max(1, round(width * edge / square)), max(1, round(height * edge / square)))
    canvas = np.zeros((edge, edge, 3), dtype=np.uint8)
    canvas[:shown[1], :shown[0]] = cv2.resize(pixels, shown, interpolation=cv2.INTER_AREA)
    success, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not success:
        raise OSError("Could not encode image")
    return bytes(encoded), square, 0, 0


def clamp_crop_size(value: object) -> int:
    """Keep thumbnail and zoom crop reads bounded for large source images."""
    try:
        numeric = int(float(value))
    except (TypeError, ValueError):
        numeric = DEFAULT_CROP_SIZE
    return max(MIN_CROP_SIZE, min(MAX_CROP_SIZE, numeric))


def resolve_project_image(project_directory: Path, image: str, source: str) -> Path:
    """Resolve a project image only below the selected known image roots."""
    if not isinstance(image, str) or not image or Path(image).is_absolute():
        raise ValueError("Invalid image path")
    if source not in {"original", "undistorted"}:
        raise ValueError("Invalid image source")
    roots = _image_roots(project_directory, source)
    for root in roots:
        candidate = (root / image).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            continue
        if candidate.is_file():
            return candidate
    if any(part == ".." for part in Path(image).parts):
        raise ValueError("Invalid image path")
    raise FileNotFoundError("Image not found")


def _image_roots(project_directory: Path, source: str) -> list[Path]:
    dense = project_directory / "products" / "dense" / "images"
    if source == "undistorted" and dense.is_dir():
        return [dense.resolve()]
    roots = [project_directory / "inputs" / "images", project_directory / "inputs" / "cubemap", project_directory / "inputs"]
    project_path = project_directory / "project.samcloud.yml"
    try:
        project = yaml.safe_load(project_path.read_text(encoding="utf-8")) or {}
        configured = effective_image_directory(project_directory, project)
        if configured is not None:
            roots.insert(0, configured)
    except (OSError, ValueError, TypeError):
        pass
    return [root.resolve() for root in roots if root.exists() and root.is_dir()]


def _load_report(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _state_color(enabled: bool, status: str, role: str) -> str:
    if not enabled:
        return "disabled"
    if status in {"needs_review", "not_found", "disabled"}:
        return "needs_review"
    return "pass" if role == "pass" else "control"


def _finite_or_none(value: object) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if np.isfinite(numeric) else None
