# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
# Ported from our own project Nomivox, commit 8ad43b41.
"""Detection of static TLS and mobile/kinematic E57 input layouts.

The metadata rules are deliberately independent of point sampling.  The
optional depth test runs separately on point chunks.
"""

import math

import numpy as np

from .cameras import scan_pose
from .e57_reader import E57Reader


def _translation(item):
    try:
        return np.array([item[axis] for axis in "xyz"], np.float64)
    except (KeyError, TypeError, ValueError):
        return None


def _image_positions(images):
    result = []
    for image in images:
        if image.get("pose_status") != "valid":
            continue
        position = _translation(image.get("metadata", {}).get("pose", {}).get("translation", {}))
        if position is not None and np.isfinite(position).all():
            result.append((image, position))
    return result


def _spatially_separated_count(positions, distance=1.5):
    """Return a deterministic greedy count of positions separated by distance."""
    selected = []
    for position in positions:
        if all(np.linalg.norm(position-other) > distance for other in selected):
            selected.append(position)
    return len(selected)


def _bounds(scan):
    metadata = scan.get("metadata", {})
    value = metadata.get("cartesianBounds")
    if not isinstance(value, dict):
        return None
    axes = "xyz" if "xMinimum" in value else ("cartesianX", "cartesianY", "cartesianZ")
    try:
        low = np.array([value[axis + "Minimum"] for axis in axes], np.float64)
        high = np.array([value[axis + "Maximum"] for axis in axes], np.float64)
    except (KeyError, TypeError, ValueError):
        try:
            low = np.asarray(value["min"], np.float64)
            high = np.asarray(value["max"], np.float64)
        except (KeyError, TypeError, ValueError):
            return None
    if low.shape != (3,) or high.shape != (3,) or not np.isfinite([low, high]).all() or np.any(low > high):
        return None
    return low, high


def _identity_pose(pose):
    if pose is None:
        return True
    try:
        rotation = np.array([pose["rotation"][axis] for axis in ("w", "x", "y", "z")], np.float64)
        translation = _translation(pose["translation"])
    except (KeyError, TypeError, ValueError):
        return False
    return translation is not None and np.allclose(rotation, [1., 0., 0., 0.], atol=1e-6) and np.allclose(translation, 0., atol=1e-6)


def _rule(identifier, value, threshold, hit, detail):
    return {"id": identifier, "value": value, "threshold": threshold, "hit": bool(hit), "detail": detail}


def detect_input_mode(inspection: dict, mode: str = "auto", points_check=None) -> dict:
    """Classify an inspection as ``static`` or ``slam`` and retain all evidence.

    An optional callback supplies rule d after point sampling.
    """
    requested = mode
    if requested not in ("auto", "static", "slam"):
        raise ValueError("Invalid input mode")
    scans = inspection.get("scans", [])
    images = inspection.get("images", [])
    positioned = _image_positions(images)
    valid_images = len(positioned)
    scan_count = len(scans)
    ratio = valid_images/max(1, scan_count)
    rules = [_rule("a", {"valid_images": valid_images, "data3d_blocks": scan_count, "ratio": ratio}, 4,
                   ratio > 4, f"{valid_images} posed images for {scan_count} blocks (ratio {ratio:.2f})")]

    grouped = {}
    missing_association = []
    empty_association = []
    scan_by_index = {item.get("index"): item for item in scans}
    for image, position in positioned:
        scan_index = image.get("scan_index")
        scan = scan_by_index.get(scan_index)
        if image.get("association_status") != "explicit_guid" or scan_index is None:
            missing_association.append(image.get("index"))
        elif not scan or scan.get("record_count", 0) <= 0:
            empty_association.append(image.get("index"))
        else:
            grouped.setdefault(scan_index, []).append(position)
    separated = {str(index): _spatially_separated_count(points) for index, points in grouped.items()}
    shared = {index: count for index, count in separated.items() if count > 4}
    affected_images = [*missing_association, *empty_association]
    affected_image_share = len(affected_images)/max(1, valid_images)
    blocks_with_images = sorted(grouped)
    separated_blocks = [int(index) for index in shared]
    separated_block_share = len(separated_blocks)/max(1, len(blocks_with_images))
    b_hit = affected_image_share >= .50 or separated_block_share >= .50
    rules.append(_rule("b", {"without_association": len(missing_association), "without_points": len(empty_association),
                              "affected_images": affected_images, "affected_image_share": affected_image_share,
                              "separated_images_by_block": separated, "separated_blocks": separated_blocks,
                              "blocks_with_images": blocks_with_images, "separated_block_share": separated_block_share},
                       {"affected_image_share": .50, "separated_block_share": .50}, b_hit,
                       f"{affected_image_share:.0%} of posed images lack an association or matching points. "
                       f"{separated_block_share:.0%} of linked blocks have over four separate camera locations."))

    c_matches = []
    for scan in scans:
        box = _bounds(scan)
        if not box or not _identity_pose(scan.get("metadata", {}).get("pose")):
            continue
        low, high = box
        span = float(np.max(high-low))
        inside = sum(bool(np.all(position >= low) and np.all(position <= high)) for _, position in positioned)
        if span > 30 and inside >= 2:
            c_matches.append({"scan": scan.get("index"), "span_m": span, "image_poses_inside": inside})
    rules.append(_rule("c", c_matches, {"span_m": 30, "image_poses_inside": 2}, bool(c_matches),
                       "Large identity-pose block containing at least two camera positions"))

    without_origin = [scan.get("index") for scan in scans if scan.get("metadata", {}).get("pose") is None]
    without_origin_share = len(without_origin)/max(1, scan_count)
    rules.append(_rule("e", {"without_scanner_pose": without_origin, "without_scanner_pose_share": without_origin_share,
                              "scan_count": scan_count}, .50, without_origin_share >= .50,
                       f"{len(without_origin)} of {scan_count} blocks without a scanner position ({without_origin_share:.0%})"))

    if points_check is not None:
        checked = points_check(inspection)
        if not isinstance(checked, dict):
            raise ValueError("Pseudo-setup point check must return a dictionary")
        value = checked.get("value", checked)
        hit = bool(checked.get("hit", False))
        detail = checked.get("detail", "Depth test from the scan origin")
        rule = _rule("d", value, checked.get("threshold", .60), hit, detail)
        rule.update({key: checked[key] for key in ("flagged", "flagged_share", "without_origin") if key in checked})
        rules.append(rule)

    detected_slam = any(rule["hit"] for rule in rules)
    associated = sum(1 for image, _ in positioned if image.get("association_status") == "explicit_guid")
    mixed = detected_slam and associated > 0 and associated < valid_images
    warnings = []
    if affected_images and not b_hit:
        warnings.append({"code": "uncertain_image_association", "images": affected_images})
    if separated_blocks and not b_hit:
        warnings.append({"code": "separated_images", "scans": separated_blocks})
    if without_origin and without_origin_share < .50:
        warnings.append({"code": "missing_scanner_pose", "scans": without_origin})
    if points_check is not None and checked.get("flagged") and not checked.get("hit"):
        warnings.append({"code": "suspected_partial_scans", "scans": checked["flagged"]})
    if mixed:
        warnings.append({"code": "mixed_mode_evidence"})
    detected = "slam" if detected_slam else "static"
    return {"mode": detected if requested == "auto" else requested, "detected_mode": detected,
            "requested": requested, "rules": rules, "warnings": warnings}


def _origin_depth_width(point_count, maximum=1024, pixels_per_sample=7) -> int:
    """Choose an origin-map width proportional to the sampled point count.

    A spherical map has roughly ``width**2 / 2`` pixels.  Seven pixels per
    sample preserve the depth slope of an ordinary static scan (including
    room corners) while still lowering the 1024-pixel map for small samples.
    The 64-pixel floor preserves detail on small samples.
    """
    if int(point_count) < 0 or int(maximum) < 64 or int(pixels_per_sample) < 1:
        raise ValueError("Invalid origin depth-map settings")
    target = max(1, int(math.ceil(point_count*int(pixels_per_sample))))
    return min(int(maximum), max(64, int(math.ceil(math.sqrt(2*target)))))


def _origin_window(points, maximum, pixels_per_sample=7):
    """Return a bounded angular crop with roughly seven pixels per sample."""
    values = np.asarray(points, np.float64)
    depth = np.linalg.norm(values, axis=1)
    values = values[np.isfinite(values).all(axis=1) & (depth > 0)]
    if not len(values):
        width = _origin_depth_width(0, maximum, pixels_per_sample)
        return width, max(64, width//2), None, None
    azimuth = np.mod(np.arctan2(values[:, 1], values[:, 0]), 2*np.pi)
    ordered = np.sort(azimuth)
    gaps = np.diff(np.r_[ordered, ordered[0]+2*np.pi])
    gap = int(np.argmax(gaps))
    azimuth_start = ordered[(gap+1) % len(ordered)]
    azimuth_span = 2*np.pi-gaps[gap]
    elevation = np.arctan2(values[:, 2], np.hypot(values[:, 0], values[:, 1]))
    elevation_low, elevation_high = float(elevation.min()), float(elevation.max())
    # Keep a small raster margin so points on the measured window boundary
    # remain inside after floor-based pixel conversion.
    margin = .01
    azimuth_start = (azimuth_start-margin) % (2*np.pi)
    azimuth_span = min(2*np.pi, azimuth_span+2*margin)
    elevation_low = max(-np.pi/2, elevation_low-margin)
    elevation_high = min(np.pi/2, elevation_high+margin)
    elevation_span = max(.01, elevation_high-elevation_low)
    if azimuth_span >= 2*np.pi-.02 and elevation_span >= np.pi-.02:
        width = _origin_depth_width(len(values), maximum, pixels_per_sample)
        return width, max(64, width//2), None, None
    aspect = azimuth_span/elevation_span
    target = max(1, len(values)*int(pixels_per_sample))
    width = max(64, int(math.ceil(math.sqrt(target*aspect))))
    height = max(64, int(math.ceil(math.sqrt(target/aspect))))
    scale = min(1., int(maximum)/max(width, height))
    width, height = max(64, int(math.floor(width*scale))), max(64, int(math.floor(height*scale)))
    return width, height, (azimuth_start, azimuth_span), (elevation_low, elevation_span)


def _origin_spacing(values):
    """Estimate a bounded local sample spacing for the one-off origin test."""
    from scipy.spatial import cKDTree

    if len(values) < 2:
        return np.full(len(values), .005, np.float64)
    distance, _ = cKDTree(values).query(values, k=2, workers=-1)
    # The floor retains a finite splat for duplicate samples.  The 25 cm cap
    # prevents a single sparse gap from accepting an unrelated background.
    return np.clip(distance[:, 1], .005, .25)


def _visible_share(local, width):
    """One-pixel depth test in the occupied angular window, with local spacing tolerance."""
    w, h, azimuth, elevation = _origin_window(local, width)
    x, y, z = local.T
    depth = np.linalg.norm(local, axis=1)
    theta = np.arctan2(y, x)
    phi = np.arctan2(z, np.hypot(x, y))
    if azimuth is None:
        u = w / 2 - theta * w / (2 * np.pi)
        v = h / 2 - phi * h / np.pi
    else:
        u = ((theta - azimuth[0]) % (2 * np.pi)) / azimuth[1] * w
        v = (sum(elevation) - phi) / elevation[1] * h
    scale = min(1., w / h)
    width, height = round(w * scale), round(h * scale)
    px = np.floor(u * (width / w)).astype(np.int64)
    py = np.floor(v * (height / h)).astype(np.int64)
    inside = (depth >= .3) & (px >= 0) & (px < width) & (py >= 0) & (py < height)
    pixel = py[inside] * width + px[inside]
    nearest = np.full(width * height, np.inf)
    np.minimum.at(nearest, pixel, depth[inside])
    tolerance = .02 + _origin_spacing(local)[inside] + .01 * depth[inside]
    return float(np.count_nonzero(depth[inside] - nearest[pixel] <= tolerance) / len(local))


def pseudo_setup_points_check(reader: E57Reader, sample_limit: int = 200_000, width: int = 1024) -> dict:
    """Run rule d on a bounded, evenly spaced sample per positioned scan."""
    if sample_limit < 1 or width < 64:
        raise ValueError("Invalid sample limit or depth map width")
    results, without_origin = [], []
    scans = reader.vector("data3D")
    for index in range(scans.childCount() if scans else 0):
        item = reader.scan_metadata(index)
        if item.get("pose") is None:
            without_origin.append(index)
            continue
        pose = scan_pose(item)
        stride = max(1, math.ceil(item["points"]["record_count"] / sample_limit))
        samples = []
        for chunk in reader.chunks(index, fields=("xyz",)):
            ids = np.arange(-chunk.start % stride, len(chunk.xyz), stride)
            ids = ids[chunk.valid[ids]]
            if len(ids):
                samples.append(chunk.xyz[ids])
        if not samples:
            continue
        # Translation cancels when measuring from the scanner origin.
        local = np.concatenate(samples) @ pose.rotation.T
        results.append({"scan": index, "sampled_points": len(local),
                        "depth_width": _origin_depth_width(len(local), width),
                        "visible_share": _visible_share(local, width)})
    if without_origin and not results:
        return {"value": "not_applicable", "without_origin": without_origin, "hit": False,
                "detail": "No scanner position for the depth test."}
    flagged = [item for item in results if item["visible_share"] < .60]
    flagged_share = len(flagged)/max(1, len(results))
    threshold = {"visible_share": .60, "flagged_share": .50}
    hit = flagged_share >= threshold["flagged_share"]
    return {"value": results, "without_origin": without_origin, "flagged": flagged, "flagged_share": flagged_share,
            "threshold": threshold, "hit": hit,
            "detail": "Less than 60% of points visible from the origin in at least half the blocks"}
