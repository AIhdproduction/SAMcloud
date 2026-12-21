# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Optional AI dossiers for unproven outdoor canopy candidates."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import numpy as np

from assistant_outdoor_synthetic import copy_project


def _scene_with_canopy_candidate(tmp_path: Any) -> tuple[Any, Any]:
    from samcloud.assistant.domains.outdoor import OutdoorDomain

    domain = OutdoorDomain(copy_project(tmp_path), "site", mode="outdoor")
    scene = domain.load_base()
    building = scene.elements["building-1"]
    candidate = {
        "id": "building-1-canopy-candidate-1",
        "outline": [[23.1, 9.3], [26.5, 9.3], [26.5, 10.3], [23.1, 10.3]],
        "top_z": 5.1,
        "plane": [0.0, 0.0, 5.1],
        "slope_deg": 0.0,
        "thickness": 0.2,
        "underside_z": 4.9,
        "clearance_m": 4.3,
        "area_m2": 3.4,
        "reason": "free space below not seen (no ground, no supports)",
        "evidence": {"top_points": 84, "plane_rmse_m": 0.03, "ground_share": 0.0, "wall_share": 0.0},
    }
    params = type(building.params).model_validate({**building.params.model_dump(mode="json"), "canopy_candidates": [candidate]})
    scene.elements[building.id] = building.model_copy(update={"params": params})
    return domain, scene


def test_canopy_candidate_dossier_has_photos_lines_and_a_roof_part_call(tmp_path: Any, monkeypatch: Any) -> None:
    from samcloud.assistant.review_tools_dossier import _adapter, dossier_read_tools

    domain, scene = _scene_with_canopy_candidate(tmp_path)
    ctx = domain.tool_context(scene, settings=SimpleNamespace(dossier_canopy_candidates=True), images_allowed=True, tier="full")
    adapter = _adapter(ctx)
    adapter._lines = {
        "endpoints": np.asarray([[[23.1, 9.3, 5.1], [26.5, 9.3, 5.1]]]),
        "n_views": np.asarray([4]),
        "class_a": np.asarray([6]),
        "class_b": np.asarray([6]),
        "names": lambda code: f"class {code}",
    }
    monkeypatch.setattr(adapter, "photos", lambda item, count: {
        "images": [b"candidate-photo-1", b"candidate-photo-2"][:count],
        "views": [{"direction_deg": 10.0}, {"direction_deg": 190.0}][:count],
    })
    tools = {tool.name: tool for tool in dossier_read_tools("outdoor")}

    listed = json.loads(tools["unmodelled_clusters"].handler(ctx, None, {}).content)
    candidate = next(row for row in listed["clusters"] if row["id"] == "building-1-canopy-candidate-1")
    assert candidate["group"] == "canopy_candidate"
    assert candidate["z_ln02"][1] == 505.1
    assert candidate["suggested_fix"][0]["tool"] == "set_roof_part"

    result = tools["object_dossier"].handler(ctx, None, {"element_id": candidate["id"], "max_images": 4})
    dossier = json.loads(result.content)
    assert dossier["kind"] == "canopy_candidate"
    assert dossier["candidate"]["reason"].startswith("free space below")
    assert dossier["candidate"]["evidence"]["top_points"] == 84
    assert dossier["model"]["z"] == [504.9, 505.1]
    assert dossier["lines"]["count"] == 1
    assert len(dossier["photos"]) == 2 and len(result.images) == 4
    assert result.images[0][:4] == b"\x89PNG" and result.images[-1] == b"candidate-photo-2"


def test_canopy_candidate_dossiers_are_hidden_when_the_switch_is_off(tmp_path: Any) -> None:
    from samcloud.assistant.review_tools_dossier import dossier_read_tools

    domain, scene = _scene_with_canopy_candidate(tmp_path)
    ctx = domain.tool_context(scene, settings=SimpleNamespace(dossier_canopy_candidates=False), images_allowed=False, tier="full")
    tools = {tool.name: tool for tool in dossier_read_tools("outdoor")}

    listed = json.loads(tools["unmodelled_clusters"].handler(ctx, None, {}).content)
    assert not any(row["id"] == "building-1-canopy-candidate-1" for row in listed["clusters"])
    missing = json.loads(tools["object_dossier"].handler(
        ctx, None, {"element_id": "building-1-canopy-candidate-1", "max_images": 0}).content)
    assert missing == {"id": "building-1-canopy-candidate-1", "found": False}
