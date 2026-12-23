# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
# Idea (scene from sky, ceiling, openness and neighbours) from our own project Nomivox, commit 8ad43b41.
"""Decide per scanner station whether it stands indoors or outdoors, before the import::

    python -m samcloud.scan.scene --project projects/house scan_1.e57 [scan_2.e57 ...]

The evidence is measured from points and panoramas. Station names count as an extra hint, a manual override always
wins. ``products/scan_scenes.json`` holds method and evidence; ``products/scan_scene_map.json`` is the file for
``samcloud.scan.import_scan --scene``.
"""

import argparse
import json
from pathlib import Path
import re

import numpy as np

SCENES = ("indoor", "outdoor")
NAME_WEIGHT = .6  # a clear name against measured evidence between -1 (indoor) and 1 (outdoor)
UNCLEAR = .15  # below this strength the neighbours decide
NEIGHBOURS = (15., 1.5)  # metres in plan and height; 1.5 m keeps other storeys out
_REACH = 3.  # metres around the scanner that are searched for something overhead
_SAMPLE = 400_000  # points per station
_VIEW = 644  # px, the canvas of SAM3
_COVERAGE = .02  # share of the upward views; a photo that hardly looks up says nothing about sky or ceiling
_OUTDOOR = re.compile(r"(?<![a-z])(?:au(?:ss|ß)en\w*|aus|outdoors?|outside|exterior|fa(?:ss|ç|c)ade\w*|innenhof"
                      r"|umgebung|garten|garden|yard|street|strasse|straße)(?![a-z])")
_INDOOR = re.compile(r"(?<![a-z])(?:innen(?!hof)\w*|indoors?|inside|interior|keller\w*|basement|\w*geschoss|etage"
                     r"|treppenhaus|floor|storey|\d{0,2}\.?(?:ug|kg|eg|og|dg|zg|sg)\d{0,3})(?![a-z])")


def name_hint(name: str) -> str | None:
    """The scene a station name states clearly (German or English), otherwise None."""
    text = re.sub(r"[_\-/ ]+", " ", name.casefold().replace("ß", "ss"))
    outdoor, indoor = bool(_OUTDOOR.search(text)), bool(_INDOOR.search(text))
    return None if outdoor == indoor else "outdoor" if outdoor else "indoor"


def geometry_evidence(xyz: np.ndarray) -> dict:
    """What surrounds a scanner at the origin (z up, metres).

    ``overhead``: share of the 25 cm squares within 3 m with something 0.5 to 8 m above the scanner.
    ``upper_returns``: share of the directions 15 to 55 degrees upwards that hit anything.
    ``open_horizon``: share of the compass directions without anything within 15 m up to 25 degrees upwards.
    """
    distance = np.linalg.norm(xyz, axis=1)
    keep = distance > .1
    xyz, distance = xyz[keep], distance[keep]
    if not len(xyz):
        return {}
    above = xyz[(xyz[:, 2] > .5) & (xyz[:, 2] < 8) & (np.abs(xyz[:, :2]) < _REACH).all(axis=1)]
    cells = int(2 * _REACH / .25)
    column, row = np.floor((above[:, :2] + _REACH) / .25).astype(int).T
    hits = np.bincount(np.clip(column, 0, cells - 1) * cells + np.clip(row, 0, cells - 1), minlength=cells * cells)
    centre = (np.arange(cells) + .5) * .25 - _REACH
    radius = np.hypot(centre[:, None], centre[None]).ravel()
    overhead = (hits > 0)[(radius > .5) & (radius < _REACH)].mean()

    azimuth = ((np.arctan2(xyz[:, 1], xyz[:, 0]) / (2 * np.pi) + 1) % 1 * 72).astype(int) % 72
    elevation = np.floor(np.degrees(np.arcsin(xyz[:, 2] / distance)) / 5).astype(int)
    upper = np.zeros((72, 8), bool)
    rows = (elevation >= 3) & (elevation < 11)
    upper[azimuth[rows], elevation[rows] - 3] = True
    near = np.zeros((72, 5), bool)
    rows = (elevation >= 0) & (elevation < 5) & (distance < 15)
    near[azimuth[rows], elevation[rows]] = True
    return {"overhead": round(float(overhead), 3), "upper_returns": round(float(upper.mean()), 3),
            "open_horizon": round(float((near.sum(axis=1) <= 1).mean()), 3)}


def _ramp(value: float, indoor: float, outdoor: float) -> float:
    """-1 at the indoor value, 1 at the outdoor value, linear between."""
    return float(np.clip(2 * (value - indoor) / (outdoor - indoor) - 1, -1, 1))


def score(evidence: dict) -> float | None:
    """Strength between -1 (indoor) and 1 (outdoor), None without evidence."""
    votes = []
    if "sky" in evidence:
        # A ceiling in the picture excludes sky seen through a window; neither of them says nothing.
        votes.append((2., float(np.clip(_ramp(evidence["sky"], 0, .3) + 1 - 2.5 * evidence["ceiling"], -1, 1))))
    if "upper_returns" in evidence:
        votes += [(1., _ramp(evidence["upper_returns"], .95, .45)), (1., _ramp(evidence["overhead"], .45, .1)),
                  (.5, _ramp(evidence["open_horizon"], 0, .35))]
    if not votes:
        return None
    return sum(weight * value for weight, value in votes) / sum(weight for weight, _ in votes)


def decide(stations: list[dict], *, use_names: bool = True, override: dict | None = None) -> list[dict]:
    """Add ``scene``, ``confidence`` (0..1) and ``reason`` to stations with name, position and evidence."""
    override = override or {}
    unknown = set(override) - {str(station["index"]) for station in stations}
    if unknown or not set(override.values()) <= set(SCENES):
        raise ValueError(f"The override needs known station numbers and indoor or outdoor: {override}")
    result, unclear = [], []
    for station in stations:
        entry = {**station, "score": score(station["evidence"]), "name_hint": name_hint(station.get("label") or station["name"])}
        value = entry["score"] or 0.
        if use_names and entry["name_hint"]:
            value += NAME_WEIGHT if entry["name_hint"] == "outdoor" else -NAME_WEIGHT
        entry["score"] = None if entry["score"] is None else round(entry["score"], 3)
        entry["scene"] = "outdoor" if value > 0 else "indoor"
        entry["confidence"] = round(min(abs(value), 1.), 3)
        entry["reason"] = "measured" if entry["score"] is not None else "name"
        if use_names and entry["name_hint"] and entry["score"] is not None:
            opposed = (entry["score"] > 0) != (entry["name_hint"] == "outdoor") and abs(entry["score"]) >= UNCLEAR
            entry["reason"] = "measured_and_name_disagree" if opposed else "measured_and_name"
        if str(station["index"]) in override:
            entry.update(scene=override[str(station["index"])], confidence=1., reason="override")
        elif abs(value) < UNCLEAR:
            unclear.append(entry)
        result.append(entry)
    decided = [entry for entry in result if not any(entry is item for item in unclear)]
    for entry in unclear:
        around = [other for other in decided if entry["position"] and other["position"]
                  and np.hypot(*np.subtract(other["position"], entry["position"])[:2]) <= NEIGHBOURS[0]
                  and abs(other["position"][2] - entry["position"][2]) <= NEIGHBOURS[1]]
        balance = sum((1 if other["scene"] == "outdoor" else -1) * other["confidence"] for other in around)
        if balance:
            entry["scene"] = "outdoor" if balance > 0 else "indoor"
        entry["reason"] = "neighbours" if balance else "unclear"  # "unclear" keeps the weak tendency, please check
    return result


def _upward_views(image: np.ndarray, camera, mask: np.ndarray | None,
                  rotation: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Four small views tilted up by 40 degrees, each with the pixels that the image and its ``imageMask`` cover.

    ``rotation`` maps the frame of the image to the world. Panoramas are level in their own frame, a photo looks
    anywhere; it usually fills only a small part of these views.
    """
    import cv2

    from .cameras import Camera
    from .views import View, image_covers, pad_image, render_view

    factor = min(1., 4096 / image.shape[1])
    small = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    height, width = small.shape[:2]
    scaled = Camera(camera.kind, {**camera.params, "imageWidth": width, "imageHeight": height,
                                  "pixelWidth": camera.params["pixelWidth"] * image.shape[1] / width,
                                  "pixelHeight": camera.params["pixelHeight"] * image.shape[0] / height})
    padded, tilt, result = pad_image(small, scaled), np.radians(40), []
    for yaw in np.arange(4) * np.pi / 2:
        forward = np.array([np.cos(tilt) * np.cos(yaw), np.cos(tilt) * np.sin(yaw), np.sin(tilt)])
        right = np.array([np.sin(yaw), -np.cos(yaw), 0.])
        axes = np.column_stack((right, np.cross(forward, right), forward))
        if camera.kind == "pinholeRepresentation":
            axes = rotation.T @ axes
        view = View("up", axes, 90., _VIEW)
        covered = image_covers(camera, mask, view.rays(_VIEW).reshape(-1, 3)).reshape(_VIEW, _VIEW)
        result.append((render_view(padded, scaled, view), covered))
    return result


class SkyDetector:
    """Share of sky and ceiling in the upward views of a panorama, found by SAM3."""

    def __init__(self):
        from samcloud.engine.sam_labeler import HeadFusionLabeler

        self.labeler = HeadFusionLabeler(["sky", "ceiling"], prompts=["sky", ["ceiling", "roof underside"]])

    def __call__(self, views: list[tuple[np.ndarray, np.ndarray]]) -> dict:
        counts, valid = np.zeros(2), 0
        for image, covered in views:
            probabilities = self.labeler._score_tile(image).float().cpu().numpy()
            best = np.where(probabilities.max(axis=0) >= .5, probabilities.argmax(axis=0), 2)
            counts += np.bincount(best[covered], minlength=3)[:2]
            valid += int(covered.sum())
        if not valid:
            return {}
        return {name: round(float(count / valid), 3) for name, count in zip(("sky", "ceiling"), counts)}


def _sampled_points(reader, scan: int) -> np.ndarray:
    """An evenly strided sample of one scan in world orientation, relative to its scanner."""
    from .cameras import scan_pose

    metadata = reader.scan_metadata(scan)
    pose, stride, parts = scan_pose(metadata), None, []
    for chunk in reader.chunks(scan, 1_000_000, fields=("xyz",)):
        if stride is None:
            stride = max(1, int(np.ceil(metadata["points"]["record_count"] / _SAMPLE)))
        parts.append(chunk.xyz[chunk.valid][::stride] @ pose.rotation.T)
    return np.concatenate(parts) if parts else np.empty((0, 3))


def _measure(task: dict) -> tuple[dict, list, str]:
    """Worker: geometry of one station, its upward views and the readable name in the guid."""
    from .e57_reader import E57Reader

    points, views, label = [], [], ""
    for scan in task["scans"]:
        with E57Reader(scan["file"]) as reader:
            points.append(_sampled_points(reader, scan["scan"]))
            guid = reader.scan_metadata(scan["scan"]).get("guid", "")
            label = guid.partition("/SCANS/")[2].split("/")[0]
    picture = task["picture"]
    if picture:
        with E57Reader(picture["file"]) as reader:
            views = _upward_views(reader.read_image(picture["image"]), picture["camera"],
                                  reader.read_mask(picture["image"]), picture["pose"].rotation)
            if np.mean([covered for _, covered in views]) < _COVERAGE:
                views = []
    return geometry_evidence(np.concatenate(points)) if points else {}, views, label


def detect(files, *, mode: str = "auto", images: bool = True, use_names: bool = True, override: dict | None = None,
           workers: int = 6, progress=print) -> list[dict]:
    """Scene of every station the import will create for these files, in the same numbering."""
    from .cameras import scan_pose
    from .e57_reader import E57Reader
    from .import_scan import _collect, _worker_pool
    from .inspector import inspect_files

    inspection = inspect_files(files, mode)
    if not inspection["importable"]:
        raise ValueError(f"The scan cannot be imported: {inspection['errors']}")
    stations, scans, pictures = _collect(inspection, None, [])
    slam = inspection["mode"] == "slam"
    first_picture, by_station, clouds, result = {}, {}, {}, []
    # a panorama says more than a photo
    for picture in sorted(pictures, key=lambda p: p["camera"].kind != "sphericalRepresentation") if images else ():
        first_picture.setdefault(picture["station"], picture)
    for scan in scans:
        by_station.setdefault(scan["station"], []).append(scan)
        if slam:  # one block for all stations: it is searched around every camera position
            with E57Reader(scan["file"]) as reader:
                offset = scan_pose(reader.scan_metadata(scan["scan"])).translation
                clouds.setdefault(scan["file"], []).append(_slam_points(reader, scan["scan"]) + offset)
    # the names in the files: the import adds the file name to names that repeat
    original = [] if slam else [station["name"] for file in inspection["files"] for station in file["stations"]]
    clouds = {file: np.concatenate(parts) for file, parts in clouds.items()}
    detector = SkyDetector() if first_picture else None
    tasks = [{"scans": [] if slam else by_station.get(station["index"], []),
              "picture": first_picture.get(station["index"])} for station in stations]
    with _worker_pool(min(workers, len(stations))) as pool:
        for station, (evidence, views, label) in zip(stations, pool.map(_measure, tasks)):
            position = station["scanner_position"] or station.get("camera_position")
            if slam:
                local = clouds[station["file"]] - position
                evidence = geometry_evidence(local[(np.abs(local) < 20).all(axis=1)])
            if views:
                evidence.update(detector(views))
            name = station["name"]
            own = name if slam else original[station["index"]]
            if label and label not in name:  # some programs keep the readable name only in the guid
                name, own = f"{name} ({label})", f"{own} ({label})"
            result.append({"index": station["index"], "name": name, "label": own, "position": position, "evidence": evidence})
            progress(f"[scan scene] station {len(result)}/{len(stations)} {name}: {evidence}")
    return decide(result, use_names=use_names and not slam, override=override)


def _slam_points(reader, scan: int) -> np.ndarray:
    """One point per 10 cm voxel of a mobile scan, in the rotation of the world."""
    from .cameras import scan_pose

    rotation, parts = scan_pose(reader.scan_metadata(scan)).rotation, []
    for chunk in reader.chunks(scan, 2_000_000, fields=("xyz",)):
        xyz = chunk.xyz[chunk.valid] @ rotation.T
        if len(xyz):
            _, first = np.unique(np.floor((xyz - xyz.min(axis=0)) / .1).astype(np.int64)
                                 @ np.array([1 << 42, 1 << 21, 1]), return_index=True)
            parts.append(xyz[first])
    return np.concatenate(parts) if parts else np.empty((0, 3))


def scene_map(stations: list[dict]) -> dict[str, str]:
    return {str(station["index"]): station["scene"] for station in stations}


def main(arguments=None) -> int:
    from .import_scan import _write_json

    parser = argparse.ArgumentParser(description="Indoor or outdoor for every station of E57 scans.")
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--mode", choices=("auto", "static", "slam"), default="auto")
    parser.add_argument("--no-images", action="store_true", help="points only, without SAM3")
    parser.add_argument("--no-names", action="store_true", help="ignore the station names")
    parser.add_argument("--override", type=Path, help="JSON file {station number: indoor or outdoor}")
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args(arguments)
    try:
        override = json.loads(args.override.read_text(encoding="utf-8")) if args.override else None
        stations = detect(args.files, mode=args.mode, images=not args.no_images, use_names=not args.no_names,
                          override=override)
    except (ValueError, OSError) as error:
        print(f"[scan scene] ERROR: {error}")
        return 1
    products = args.project / "products"
    _write_json(products / "scan_scenes.json", {
        "method": {"names_used": not args.no_names, "images_used": not args.no_images, "name_weight": NAME_WEIGHT,
                   "unclear_below": UNCLEAR, "neighbours_m": NEIGHBOURS, "scale": "-1 indoor .. 1 outdoor"},
        "stations": stations})
    _write_json(products / "scan_scene_map.json", scene_map(stations))
    doubtful = [station for station in stations if station["reason"] in ("unclear", "measured_and_name_disagree")]
    counts = {scene: sum(station["scene"] == scene for station in stations) for scene in SCENES}
    print(f"[scan scene] {counts}; please check: {', '.join(station['name'] for station in doubtful) or 'nothing'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
