# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""End-to-end: the indoor clean plan with the 3D-line snap enabled (overlay) gives a snapped DXF result and plan_model.json
from the same geometry; disabled, the plan and its fingerprint are exactly the same as without the snap."""

from __future__ import annotations

import json

import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from samcloud.ortho.plan import clean_plan_cache_dir, generate_clean_plan
from test_ortho_plan import _build_indoor_wall_face_scene


def _plan_model(project, level):
    return json.loads((clean_plan_cache_dir(project, level) / "plan_model.json").read_text(encoding="utf-8"))


def test_indoor_clean_plan_snap_end_to_end(tmp_path, monkeypatch):
    disabled = tmp_path / "snap_off.yml"  # the snap is on by default: the baseline switches it off explicitly
    disabled.write_text("cad_snap:\n  enabled: false\n", encoding="utf-8")
    monkeypatch.setenv("SAMCLOUD_CONFIG_OVERLAY", str(disabled))
    project = tmp_path / "indoor_snap"
    level, _room = _build_indoor_wall_face_scene(project, units_per_metre=1.0)
    base = generate_clean_plan(project, level=level, mode="indoor")
    base_model = _plan_model(project, level)
    assert not (clean_plan_cache_dir(project, level) / "snap_report.json").exists()

    # a wall-floor line 6.1 cm in front of the room face of the northernmost wall (the face lies 6 cm too far out)
    north = max(base_model["walls"], key=lambda wall: (round(float(np.mean(np.asarray(wall["face_a"])[:, 1])), 3),
                                                       float(np.ptp(np.asarray(wall["face_a"])[:, 0]))))
    face = np.asarray(north["face_a"], dtype=float)
    other = np.asarray(north["face_b"], dtype=float)
    outward = 1.0 if other[:, 1].mean() > face[:, 1].mean() else -1.0
    y = float(face[:, 1].mean()) - outward * 0.061
    x0, x1 = sorted(face[:, 0])
    segment = [[x0 + 0.2 * (x1 - x0), y + 0.002, 0.031], [x0 + 0.8 * (x1 - x0), y - 0.002, 0.027]]
    (project / "lines3d").mkdir()
    np.savez(project / "lines3d" / "lines3d.npz", endpoints=np.asarray([segment]), n_views=np.asarray([5]), reproj_px=np.asarray([0.4]),
             cloud_dist_m=np.asarray([0.01]), class_a=np.asarray([100]), class_b=np.asarray([102]), class_share_b=np.asarray([0.3]))
    (project / "lines3d" / "lines3d.json").write_text(json.dumps({"frame_kind": "cloud_file", "class_id_space": "las_code"}), encoding="utf-8")
    overlay = tmp_path / "overlay.yml"
    overlay.write_text("cad_snap:\n  enabled: true\n", encoding="utf-8")
    monkeypatch.setenv("SAMCLOUD_CONFIG_OVERLAY", str(overlay))
    snapped = generate_clean_plan(project, level=level, mode="indoor")
    snapped_model = _plan_model(project, level)
    report = json.loads((clean_plan_cache_dir(project, level) / "snap_report.json").read_text(encoding="utf-8"))
    assert report["summary"]["wall"]["snapped"] >= 1
    assert snapped.settings_fingerprint != base.settings_fingerprint
    assert snapped.fingerprint_inputs["cad_snap"]["applied"] is True
    moved = next(wall for wall in snapped_model["walls"] if wall["id"] == north["id"])
    assert np.mean(np.asarray(moved["face_a"])[:, 1]) == pytest.approx(y, abs=0.004)
    # default: only the face with the line moves, the outer face stays and the thickness (DXF + IFC) grows by the shift
    assert np.allclose(np.asarray(moved["face_b"])[:, 1], other[:, 1], atol=1e-9)
    assert moved["thickness_m"] == pytest.approx(north["thickness_m"] + 0.061, abs=0.004)
    # DXF and IFC inputs agree: every plan_model wall lies inside a DXF wall body, every room equals an A-AREA outline
    bodies = [Polygon(entity["points"], entity.get("holes", [])) for entity in snapped.layers["A-WALL"]]
    for wall in snapped_model["walls"]:
        middle = Point(np.asarray(wall["centreline"], dtype=float).mean(axis=0))
        assert any(body.buffer(1e-6).contains(middle) for body in bodies)
    areas = [Polygon(entity["points"]) for entity in snapped.layers["A-AREA"]]
    for room in snapped_model["rooms"]:
        polygon = Polygon(room["polygon"]["exterior"])
        assert polygon.is_valid and any(polygon.symmetric_difference(area).area < 1e-6 for area in areas)

    monkeypatch.setenv("SAMCLOUD_CONFIG_OVERLAY", str(disabled))
    again = generate_clean_plan(project, level=level, mode="indoor")
    assert again.settings_fingerprint == base.settings_fingerprint
    assert again.layers == base.layers
    assert "cad_snap" not in again.fingerprint_inputs
    assert _plan_model(project, level)["walls"] == base_model["walls"]
