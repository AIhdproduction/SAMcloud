# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Outdoor review tools (element_fit / element_photos of the drone site domain) on the synthetic outdoor project and on
synthetic building points.  No network, no GPU."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from assistant_outdoor_synthetic import make_building, shared_project
from samcloud.assistant.domains.outdoor import OutdoorDomain
from samcloud.assistant.providers.base import ToolCall
from samcloud.assistant.review_tools_outdoor import _building_fit, element_fit_outdoor, point_triangle_distance
from samcloud.assistant.tools import dispatch


@pytest.fixture(scope="module")
def ctx() -> Any:
    domain = OutdoorDomain(shared_project(), "site", mode="outdoor")
    return domain.tool_context(domain.load_base(), tier="full")


def _id_of(ctx: Any, kind: str) -> str:
    from samcloud.assistant.domains.outdoor_edits import kind_of

    return next(element.id for element in ctx.proposal.plan.elements.values() if kind_of(element) == kind)


def test_point_triangle_distance_regions() -> None:
    triangle = np.asarray([[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]])
    points = np.asarray([[0.5, 0.5, 1.0],    # above the face
                         [-1.0, -1.0, 0.0],  # beyond vertex a
                         [3.0, 0.0, 0.0],    # beyond vertex b
                         [1.0, -1.0, 0.0],   # beside edge ab
                         [2.0, 2.0, 0.0]])   # beside edge bc
    distance, index = point_triangle_distance(points, triangle)
    assert distance == pytest.approx([1.0, np.sqrt(2.0), 1.0, 1.0, np.sqrt(2.0)])
    assert set(index) == {0}
    two = np.concatenate([triangle, triangle + np.asarray([0.0, 0.0, 5.0])])
    assert point_triangle_distance(np.asarray([[0.5, 0.5, 4.0]]), two)[1][0] == 1


def test_fence_tree_manhole_and_missing_evidence(ctx: Any) -> None:
    fence = element_fit_outdoor(ctx, _id_of(ctx, "fence"))
    assert fence["kind"] == "fence" and fence["points"] > 100 and fence["coverage"] > 0.8 and "rms_m" in fence
    assert fence["classes_in_band"]
    tree = element_fit_outdoor(ctx, _id_of(ctx, "tree"))
    assert tree["kind"] == "tree" and tree["points"] > 30 and "measured_height_m" in tree
    manhole = element_fit_outdoor(ctx, _id_of(ctx, "manhole"))
    assert manhole["kind"] == "manhole" and manhole["points"] >= 8 and manhole["doubtful"] is False
    building = element_fit_outdoor(ctx, "building-1")  # the synthetic cloud has no building points
    assert building["doubtful"] is True and "phantom" in building["reasons"][0]
    wall = element_fit_outdoor(ctx, _id_of(ctx, "site_wall"))  # nor garden-wall points
    assert wall["doubtful"] is True and any("site wall points" in reason for reason in wall["reasons"])
    assert element_fit_outdoor(ctx, "nope")["found"] is False


def test_building_fit_with_points_on_the_envelope() -> None:
    from samcloud.assistant.domains.outdoor_cloud import OutdoorCloud

    building = make_building()
    vertices = np.asarray(building.params.vertices)
    triangles = np.asarray(building.params.triangles)
    roles = np.asarray(building.params.face_roles)
    rng = np.random.default_rng(3)
    samples = []
    for tri, role in zip(vertices[triangles], roles):
        if role == 0:
            continue
        r = rng.uniform(0, 1, (300, 2))
        r[r.sum(axis=1) > 1] = 1 - r[r.sum(axis=1) > 1]
        samples.append(tri[0] + r[:, :1] * (tri[1] - tri[0]) + r[:, 1:] * (tri[2] - tri[0]))
    points = np.vstack(samples) + rng.normal(0, 0.02, (sum(len(s) for s in samples), 3))
    cloud = OutdoorCloud(points, np.full(len(points), 6))
    fit = _building_fit(cloud, building)
    assert fit["wall_rms_m"] < 0.05 and fit["roof_rms_m"] < 0.05 and fit["coverage"] > 0.8
    assert fit["doubtful"] is False and abs(fit["measured_top_m"] - fit["top_m"]) < 0.3
    shifted = OutdoorCloud(points + np.asarray([2.0, 0.0, 0.0]), np.full(len(points), 6))
    moved = _building_fit(shifted, building)
    assert moved["doubtful"] is True and moved["wall_p90_m"] > 0.6


def test_outdoor_full_tier_has_the_review_tools_and_photos_are_gated() -> None:
    domain = OutdoorDomain(shared_project(), "site", mode="outdoor")
    names = [tool.name for tool in domain.tools("full")]
    assert "element_fit" in names and "element_photos" in names
    assert "element_fit" not in [tool.name for tool in domain.tools("elements")]
    blind = domain.tool_context(domain.load_base(), tier="full", images_allowed=False)
    result = dispatch(blind, ToolCall("p1", "element_photos", {"element_id": "building-1"}))
    assert not result.images and "cannot see images" in result.content
    seeing = domain.tool_context(domain.load_base(), tier="full", images_allowed=True)
    result = dispatch(seeing, ToolCall("p2", "element_photos", {"element_id": "building-1"}))
    assert not result.error and not result.images and "no dense photo model" in result.content


def test_review_precomputes_outdoor_fits() -> None:
    from samcloud.assistant import review

    domain = OutdoorDomain(shared_project(), "site", mode="outdoor")
    base = domain.load_base()
    fits = review._fits(domain, base, ["building-1"], None, "outdoor")
    assert fits["building-1"]["kind"] == "building" and "doubtful" in fits["building-1"]


def test_site_photos_use_lv95_points_and_the_georeference(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from samcloud.assistant import photos

    products = tmp_path / "products"
    products.mkdir()
    (products / "georeference.json").write_text(
        '{"scale": 1, "rotation": [[1,0,0],[0,1,0],[0,0,1]], "translation": [0,0,0]}', encoding="utf-8"
    )
    seen: dict[str, Any] = {}

    class Model:
        views: list = []
        transforms: dict = {}

    monkeypatch.setattr(photos, "_model", lambda project: Model())
    monkeypatch.setattr(photos, "_world_to_camera", lambda model, project, world, key: seen.update(world=world, key=key) or world)
    monkeypatch.setattr(photos, "_photos", lambda model, points, *, max_images, max_distance: seen.update(
        max_distance=max_distance) or {"views": [], "images": [], "reason": "x"})
    photos.site_element_photos(tmp_path, [[2600010.0, 1200010.0], [2600020.0, 1200010.0], [2600020.0, 1200020.0]],
                               (500.0, 510.0))
    assert seen["key"] == "lv95" and seen["max_distance"] is None
    assert seen["world"][:, 0].min() > 2.6e6 and seen["world"][:, 2].min() == 500.0 and seen["world"][:, 2].max() == 510.0


def test_site_photos_convert_local_metres_to_camera_units(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from unittest.mock import Mock

    from samcloud.assistant import photos

    (tmp_path / "project.samcloud.yml").write_text("settings: {scale: {units_per_metre: 4}}", encoding="utf-8")
    capture = Mock()
    monkeypatch.setattr(photos, "_model", lambda project: object())
    monkeypatch.setattr(photos, "_world_to_camera", lambda *args: pytest.fail("Unexpected LV95 conversion"))
    monkeypatch.setattr(photos, "_photos", capture)
    photos.site_element_photos(tmp_path, [[1, -2], [3, -2], [2, 1]], (0.5, 2.5))
    points = capture.call_args.args[1]
    np.testing.assert_array_equal(points[:3], [[4, -8, 2], [12, -8, 2], [8, 4, 2]])
    np.testing.assert_array_equal(points[6:9, 2], [10, 10, 10])


def test_dossier_georeferenced_lines_subtract_the_scene_origin(ctx: Any, tmp_path: Path) -> None:
    from assistant_outdoor_synthetic import FAKE_ORIGIN
    from samcloud.assistant.dossier.adapters import OutdoorAdapter

    folder = tmp_path / "lines3d"
    folder.mkdir()
    endpoints = np.array([[[2600004.125, 1199995.25, 498.5], [2599997.75, 1200002.5, 505.0]]])
    np.savez(folder / "lines3d.npz", endpoints=endpoints)
    (folder / "lines3d.json").write_text('{"frame_kind":"lv95","class_id_space":"las_code"}', encoding="utf-8")

    lines = OutdoorAdapter(tmp_path, "site", ctx.proposal.plan).lines()
    assert lines is not None
    np.testing.assert_array_equal(lines["endpoints"], endpoints - FAKE_ORIGIN)
