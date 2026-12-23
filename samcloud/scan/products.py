# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Turn the result of the scan classifier into the product files every later step reads.

``products/classified/classified.ply`` has the local coordinates of the images and the class ids of
``custom.cloud_classes``; ``classified.las`` has the coordinates of the scan and LAS codes. Reflections and moving
persons are unknown in both, so nothing is drawn from them; ``scan_delivery.laz`` keeps their class and the flag.
Everything is streamed.
"""

import json
import os
from pathlib import Path

import numpy as np

from samcloud.classification.custom import class_name, cloud_classes

UNKNOWN = 1  # LAS code
_CHUNK = 5_000_000
_VERTEX = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"),
                    ("scalar_class", "u1"), ("instance_id", "<u4"), ("fine_term", "u1"), ("intensity", "u1")])
_PLY_TYPES = {"<f4": "float", "|u1": "uchar", "<u4": "uint"}


def result_folder(project: Path | str, tiling: str) -> Path:
    return Path(project) / "products" / "scan_classes" / tiling


def _parts(path: Path):
    import laspy

    with laspy.open(path, laz_backend=laspy.LazBackend.LazrsParallel) as reader:
        yield from reader.chunk_iterator(_CHUNK)


def _codes(points) -> np.ndarray:
    return np.where(np.asarray(points["flags"]) != 0, UNKNOWN, np.asarray(points.classification)).astype(np.uint8)


def _instances(points) -> np.ndarray:
    return np.where(np.asarray(points["flags"]) != 0, 0, np.asarray(points["instance_id"]))


def _statistics(source: Path, progress) -> dict:
    """Points per station, zone and LAS code, and the range that holds 98 % of the intensities."""
    import laspy

    counts, intensity = np.zeros((0, 3, 256), np.int64), np.zeros(65536, np.int64)
    flags = {"reflection": 0, "moving_person": 0}
    with laspy.open(source) as reader:
        total = reader.header.point_count
    done = 0
    for points in _parts(source):
        station, zone = np.asarray(points.point_source_id, np.int64), np.asarray(points["zone"], np.int64)
        size = max(int(station.max(initial=0)) + 1, len(counts))
        part = np.bincount((station * 3 + zone) * 256 + _codes(points), minlength=size * 768).reshape(size, 3, 256)
        part[:len(counts)] += counts
        counts = part
        intensity += np.bincount(np.asarray(points.intensity), minlength=65536)
        for bit, name in ((1, "reflection"), (2, "moving_person")):
            flags[name] += int(np.count_nonzero(np.asarray(points["flags"]) & bit))
        done += len(points)
        progress(done / max(total, 1) / 3)
    share = np.cumsum(intensity) / max(done, 1)
    low, high = np.searchsorted(share, (.01, .99))
    return {"counts": counts, "intensity": (int(low), max(int(high), int(low) + 1)), "flags": flags, "points": done}


def _write_ply(target: Path, source: Path, origin: np.ndarray, internal: np.ndarray, statistics: dict, progress) -> None:
    total = statistics["points"]
    low, high = statistics["intensity"]
    partial, done = target.with_name(".classified.tmp.ply"), 0
    with open(partial, "wb") as handle:
        handle.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {total}\n" + "".join(
            f"property {_PLY_TYPES[_VERTEX[name].str]} {name}\n" for name in _VERTEX.names) + "end_header\n").encode("ascii"))
        for points in _parts(source):
            data = np.empty(len(points), _VERTEX)
            for axis, name in enumerate("xyz"):
                data[name] = np.asarray(points[name], np.float64) - origin[axis]
            for name in ("red", "green", "blue"):
                data[name] = np.asarray(points[name]) >> 8
            data["scalar_class"] = internal[_codes(points)]
            data["instance_id"], data["fine_term"] = _instances(points), points["fine_term"]
            data["intensity"] = np.clip((np.asarray(points.intensity, np.float32) - low) / (high - low) * 255, 0, 255)
            data.tofile(handle)
            done += len(points)
            progress((1 + done / max(total, 1)) / 3)
    os.replace(partial, target)


def _write_las(target: Path, source: Path, total: int, progress) -> None:
    import laspy

    partial, done = target.with_name(".classified.tmp.las"), 0
    with laspy.open(source) as reader:
        header = reader.header
    with laspy.open(partial, mode="w", header=header, do_compress=False) as writer:
        for points in _parts(source):
            points.classification, points["instance_id"] = _codes(points), _instances(points)
            writer.write_points(points)
            done += len(points)
            progress((2 + done / max(total, 1)) / 3)
    os.replace(partial, target)


def _unknown(counts: np.ndarray, internal: np.ndarray) -> int:
    """Points without a class in one row of counts per LAS code."""
    return counts[internal == 0].sum()


def publish(project: Path | str, tiling: str, class_set: str, progress=lambda share: None) -> dict:
    """Write the classified cloud, its side files and ``reports/classification_summary.json``; returns the summary."""
    from samcloud.classification.profiles import sam3_profile, write_profile_sidecar
    from samcloud.engine.fine_terms import write_fine_labels_json
    from samcloud.engine.instances import write_instances_json

    from .import_scan import _write_json

    project = Path(project)
    folder, target = result_folder(project, tiling), project / "products" / "classified"
    source, target_ply = folder / "scan_1cm.laz", target / "classified.ply"
    origin = np.array(json.loads((project / "products" / "scan_origin.json").read_text(encoding="utf-8"))["origin"])
    described = json.loads((folder / "scan_classes.json").read_text(encoding="utf-8"))
    config = cloud_classes(project)
    codes = config["las_codes"][class_set]
    internal = np.zeros(256, np.uint8)
    internal[codes] = np.arange(len(codes))
    target.mkdir(parents=True, exist_ok=True)

    statistics = _statistics(source, progress)
    # The LAS comes last: the DXF export prefers it to the PLY only if it is not older.
    _write_ply(target_ply, source, origin, internal, statistics, progress)
    records = json.loads((folder / "instances.json").read_text(encoding="utf-8"))["instances"]
    write_instances_json(target / "instances.json", [
        {**record, "class_id": int(internal[record["las_code"]])} for record in records])
    labels = list(described["fine_terms"].get("indoor", {}).values())
    owners = config["fine_term_classes"]["indoor"]
    write_fine_labels_json(target / "fine_labels.json", class_set, labels,
                           [int(internal[owners.get(label, UNKNOWN)]) for label in labels], config)
    _write_las(target_ply.with_suffix(".las"), source, statistics["points"], progress)
    write_profile_sidecar(target_ply.with_suffix(".las"), sam3_profile(class_set, config), class_set, class_set)

    names = ["Unknown", *(class_name(entry) for entry in config[class_set])]
    per_class = np.bincount(internal, weights=statistics["counts"].sum(axis=(0, 1)), minlength=len(names)).astype(int)
    per_station = statistics["counts"].sum(axis=1)
    per_zone = statistics["counts"].sum(axis=0)
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    summary = {
        "mode": "scan_segearth_ov3", "engine": "sam3", "class_set": class_set, "point_count": statistics["points"],
        "unknown_points": int(per_class[0]), "images_processed": report["panoramas"], "tiling": tiling,
        "class_counts": {name: int(count) for name, count in zip(names[1:], per_class[1:]) if count},
        "instances": {"count": len(records), "per_class": {
            name: count for name in names[1:] if (count := sum(r["class_name"] == name for r in records))}},
        "flagged_points": statistics["flags"], "rules": described["rules"],
        "zones": {name: {"points": int(per_zone[number].sum()), "unknown": int(_unknown(per_zone[number], internal))}
                  for number, name in ((1, "indoor"), (2, "outdoor")) if per_zone[number].any()},
        "stations": {str(number): {"points": int(row.sum()), "unknown": int(_unknown(row, internal))}
                     for number, row in enumerate(per_station) if row.any()},
    }
    _write_json(project / "reports" / "classification_summary.json", summary)
    return summary

