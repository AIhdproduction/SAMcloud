# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Exercise header-only import decisions, independent depth checks and reporting."""

import json

import numpy as np
import pytest

from samcloud.scan.e57_reader import E57Reader
from samcloud.scan.input_mode import detect_input_mode, pseudo_setup_points_check
from samcloud.scan.inspector import inspect_files, write_inspection
from scan_fixtures import CRS, LV95, write_slam, write_tls


def _codes(issues):
    return {issue["code"] for issue in issues}


def test_header_only_tls_and_report(tmp_path, monkeypatch):
    source = write_tls(tmp_path / "tls.e57")

    def forbidden(*args, **kwargs):
        pytest.fail("Inspection must not read point records or decode images")

    for name in ("chunks", "read_image", "read_mask"):
        monkeypatch.setattr(E57Reader, name, forbidden)
    monkeypatch.setattr("samcloud.scan.e57_reader.cv2.imdecode", forbidden)
    result = inspect_files([source])
    for report in (result, result["files"][0]):
        assert report["importable"] and report["mode"] == "static"
        assert report["scan_count"] == 2 and report["point_count"] == 14 and report["image_count"] == 2
        assert report["coordinate_metadata"] == CRS
        assert not report["warnings"] and not report["errors"]
        assert [rule["id"] for rule in report["rules"]] == ["a", "b", "c", "e"]
        assert all(rule["detail"] and not rule["hit"] for rule in report["rules"])
        first, second = report["stations"]
        assert first == {"file": str(source), "name": "Entrance – East", "label": "Station 1", "index": 0,
                         "point_count": 7, "pose_status": "valid", "has_image": True, "position": list(LV95)}
        assert second["name"] == "Station 2" and second["index"] == 1
    path = write_inspection(tmp_path / "project", result)
    assert path == tmp_path / "project" / "scan_inspection.json"
    text = path.read_text(encoding="utf-8")
    assert "Entrance – East" in text
    assert json.loads(text) == result
    with pytest.raises(ValueError):
        write_inspection(path.parent, {"invalid": float("nan")})
    assert path.read_text(encoding="utf-8") == text


def test_incomplete_tls_is_importable(tmp_path):
    result = inspect_files([write_tls(tmp_path / "partial.e57", image_count=1)])
    for report in (result, result["files"][0]):
        assert report["importable"] and not report["errors"]
        warning, = report["warnings"]
        assert warning["code"] == "stations_without_image"
        assert warning["stations"] == [report["stations"][1]]
        assert [s["has_image"] for s in report["stations"]] == [True, False]
        assert report["point_count"] == 14


@pytest.mark.parametrize("writer", [write_tls, write_slam])
def test_no_images(tmp_path, writer):
    result = inspect_files([writer(tmp_path / "empty.e57", image_count=0)])
    assert not result["importable"]
    assert "no_usable_images" in _codes(result["errors"])


def test_slam_uses_camera_poses_without_scanner_pose(tmp_path):
    source = write_slam(tmp_path / "mobile.e57")
    result = inspect_files([source])
    assert result["mode"] == "slam" and result["importable"]
    assert result["image_count"] == 12 and result["point_count"] == 7
    assert not result["warnings"] and not result["errors"]
    block, = result["stations"]
    assert block["position"] is None and block["pose_status"] == "missing" and block["has_image"]
    assert {r["id"] for r in result["rules"] if r["hit"]} == {"a", "b", "c", "e"}
    forced = inspect_files([source], mode="static")
    assert not forced["importable"] and "no_scanner_positions" in _codes(forced["errors"])
    with pytest.raises(ValueError):
        inspect_files([source], mode="other")


def test_unusable_image_headers_and_poses(tmp_path, monkeypatch):
    source = write_tls(tmp_path / "images.e57")

    def broken_header(self, index):
        raise ValueError("Mismatched image dimensions")

    with monkeypatch.context() as patch:
        patch.setattr(E57Reader, "image_camera", broken_header)
        result = inspect_files([source])
        assert not result["importable"] and "unusable_image" in _codes(result["warnings"])
    mobile = write_slam(tmp_path / "mobile.e57")
    read_metadata = E57Reader.image_metadata

    def without_pose(self, index):
        item = read_metadata(self, index)
        item.pop("pose")
        return item

    monkeypatch.setattr(E57Reader, "image_metadata", without_pose)
    result = inspect_files([mobile])
    assert not result["importable"] and "no_usable_images" in _codes(result["errors"])


def test_static_needs_pose_and_image_on_the_same_scan(tmp_path, monkeypatch):
    source = write_tls(tmp_path / "partial.e57", image_count=1)
    read_metadata = E57Reader.scan_metadata

    def invalid_rotation(self, index):
        item = read_metadata(self, index)
        if index == 0:
            item["pose"]["rotation"]["w"] = 0.
        return item

    monkeypatch.setattr(E57Reader, "scan_metadata", invalid_rotation)
    result = inspect_files([source])
    assert result["mode"] == "static" and not result["importable"]
    assert _codes(result["errors"]) == {"no_usable_images"}
    assert [s["pose_status"] for s in result["stations"]] == ["invalid", "valid"]
    assert [s["has_image"] for s in result["stations"]] == [True, False]
    assert result["stations"][0]["position"] is None and result["stations"][1]["position"] is not None


def test_mobile_images_need_no_scan_association(tmp_path, monkeypatch):
    source = write_slam(tmp_path / "mobile.e57", image_count=1)
    read_metadata = E57Reader.image_metadata

    def unlinked(self, index):
        item = read_metadata(self, index)
        item.pop("associatedData3DGuid")
        return item

    monkeypatch.setattr(E57Reader, "image_metadata", unlinked)
    result = inspect_files([source])
    assert result["mode"] == "slam" and result["importable"]
    assert not result["warnings"]
    assert [rule["id"] for rule in result["rules"] if rule["hit"]] == ["b", "e"]


def test_registration_uses_world_bounds_and_allows_chains(tmp_path):
    # Each rotated pair of station boxes spans eight metres on X.
    sources = [write_tls(tmp_path / f"scan{i}.e57", origin=np.array(LV95) + [i * 58., 0., 0.])
               for i in range(3)]
    result = inspect_files([sources[0], sources[2]])
    assert result["importable"] and _codes(result["warnings"]) == {"files_not_registered"}
    assert result["point_count"] == 28 and result["image_count"] == result["scan_count"] == 4
    assert len(result["stations"]) == 4
    assert not inspect_files(sources)["warnings"]
    path = write_tls(tmp_path / "gap.e57", origin=np.array(LV95) + [58.01, 0., 0.])
    assert "files_not_registered" in _codes(inspect_files([sources[0], path])["warnings"])


def test_mixed_modes_and_unreadable_file(tmp_path):
    tls = write_tls(tmp_path / "tls.e57")
    slam = write_slam(tmp_path / "mobile.e57")
    mixed = inspect_files([tls, slam])
    assert not mixed["importable"] and _codes(mixed["errors"]) == {"mixed_modes"}
    assert [f["mode"] for f in mixed["files"]] == ["static", "slam"]
    forced = inspect_files([tls, slam], mode="slam")
    assert forced["importable"] and forced["mode"] == "slam"
    assert "mixed_modes" not in _codes(inspect_files([tls, slam], mode="static")["errors"])
    bad = tmp_path / "bad.e57"
    bad.write_bytes(b"Invalid E57")
    result = inspect_files([bad, tls, tmp_path / "missing.e57"])
    assert not result["importable"] and result["files"][1]["importable"]
    assert [e["code"] for e in result["errors"]] == ["unreadable_file"] * 2
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert not inspect_files([])["importable"]


def test_rule_thresholds_and_ambiguous_associations():
    pose = {"rotation": dict(w=1., x=0., y=0., z=0.), "translation": dict(x=0., y=0., z=0.)}
    scans = [{"index": i, "record_count": 2, "metadata": {"pose": pose}} for i in range(2)]
    images = [{"index": i, "pose_status": "valid", "metadata": {"pose": pose},
               "association_status": "explicit_guid", "scan_index": 0} for i in range(8)]
    inspection = {"scans": scans, "images": images}
    images[0]["association_status"] = "uncertain"
    static = detect_input_mode(inspection)
    assert static["mode"] == "static" and _codes(static["warnings"]) == {"uncertain_image_association"}
    for image in images[:4]:
        image["association_status"] = "uncertain"
    mobile = detect_input_mode(inspection)
    assert mobile["mode"] == "slam" and _codes(mobile["warnings"]) == {"mixed_mode_evidence"}
    assert [r["id"] for r in mobile["rules"] if r["hit"]] == ["b"]


def test_separate_depth_rule(tmp_path, monkeypatch):
    with E57Reader(write_tls(tmp_path / "tls.e57")) as reader:
        sampled = pseudo_setup_points_check(reader, sample_limit=4)
        assert not sampled["hit"]
        assert all(0 < item["sampled_points"] <= 4 for item in sampled["value"])
        original = reader.chunks

        def layers(*args, **kwargs):
            for chunk in original(*args, **kwargs):
                chunk.xyz[:] = np.arange(1, len(chunk.xyz) + 1)[:, None] * [1., 0., 0.]
                yield chunk

        monkeypatch.setattr(reader, "chunks", layers)
        checked = pseudo_setup_points_check(reader)
        assert checked["hit"] and checked["flagged_share"] == 1.
        result = detect_input_mode({}, points_check=lambda _: checked)
        assert result["mode"] == "slam" and result["rules"][-1]["id"] == "d"
    with E57Reader(write_slam(tmp_path / "slam.e57")) as reader:
        skipped = pseudo_setup_points_check(reader)
        assert not skipped["hit"] and skipped["without_origin"] == [0]
