# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Tree position at the trunk base and a crown profile measured from the points (synthetic leaning tree, one-sided crown)."""
from __future__ import annotations

import numpy as np
import pytest

from samcloud.bim.core.ifc import shapes
from samcloud.bim.core.model import ParamOrigin
from samcloud.drone.contracts import Evidence, TreeInstance
from samcloud.outdoor_model import vegetation as veg
from samcloud.outdoor_model.tree_fit import crown_coverage, crown_profile, refine_tree, trunk_base


def _dtm(xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    return 0.02 * xy[:, 0] + 0.01 * xy[:, 1]


def _leaning_tree(rng: np.random.Generator):
    """Trunk base at (0, 0) leaning +x by 1.6 m over 4 m; one-sided crown (reaches 3 m to +x, 1 m to -x of its axis)."""
    n = 1500
    z = rng.uniform(0.0, 4.0, n)
    a = rng.uniform(0.0, 2.0 * np.pi, n)
    trunk = np.column_stack([0.4 * z + 0.1 * np.cos(a), 0.1 * np.sin(a), _dtm(np.zeros((n, 2))) + z])
    v = rng.normal(size=(4000, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    crown = np.column_stack([1.6 + 1.0 * v[:, 0] + 1.0 * (v[:, 0] > 0) * v[:, 0], 1.2 * v[:, 1], 3.5 + 2.5 + 2.5 * v[:, 2]])
    xyz = np.vstack([trunk, crown])
    xyz[len(trunk):, 2] += 0.0
    mean_trunk = trunk[:, :2].mean(axis=0)
    centre = crown[:, :2].mean(axis=0)
    top = float(np.percentile(crown[:, 2], 99))
    tree = TreeInstance(0, (float(mean_trunk[0]), float(mean_trunk[1])), 0.0, top, 4.0, 0.2, np.arange(len(xyz)),
                        Evidence(views=5, points=len(xyz), notes={"trunk_xy": "trunk_points"}), "ok", "",
                        crown_offset_xy=(float(centre[0] - mean_trunk[0]), float(centre[1] - mean_trunk[1])),
                        crown_shape_status="measured", crown_base_z=3.5)
    return tree, xyz


def test_trunk_base_is_the_lowest_slice_not_the_trunk_mean() -> None:
    tree, xyz = _leaning_tree(np.random.default_rng(3))
    assert tree.trunk_xy[0] == pytest.approx(0.8, abs=0.1)                       # the detected mean is half way up the lean
    found = trunk_base(xyz[tree.point_indices], tree.trunk_xy, float(_dtm(np.zeros((1, 2)))[0]))
    assert found is not None
    (x, y), n = found
    assert (x, y) == pytest.approx((0.1, 0.0), abs=0.1) and n >= 8


def test_trunk_base_not_seen_or_not_a_trunk() -> None:
    rng = np.random.default_rng(4)
    ring = np.column_stack([1.5 * np.cos(a := rng.uniform(0, 2 * np.pi, 200)), 1.5 * np.sin(a), 0.1 + rng.uniform(0, 0.3, 200)])
    assert trunk_base(ring, (0.0, 0.0), 0.0) is None                              # a wide skirt of branches is no trunk
    high = np.column_stack([rng.normal(0, 0.1, 100), rng.normal(0, 0.1, 100), 2.5 + rng.uniform(0, 1, 100)])
    assert trunk_base(high, (0.0, 0.0), 0.0) is None                              # nothing near the ground: base hidden
    assert trunk_base(high[:5], (0.0, 0.0), 0.0) is None


def test_refined_tree_stands_at_trunk_base_with_unchanged_top_and_crown_centre() -> None:
    tree, xyz = _leaning_tree(np.random.default_rng(5))
    top = tree.base_z + tree.height_m
    crown_centre = np.array(tree.trunk_xy) + np.array(tree.crown_offset_xy)
    fixed = refine_tree(tree, xyz, _dtm)
    assert fixed.trunk_xy == pytest.approx((0.1, 0.0), abs=0.1)
    assert fixed.base_z == pytest.approx(float(_dtm(np.array([fixed.trunk_xy]))[0]), abs=1e-9)   # snapped to the terrain
    assert fixed.base_z + fixed.height_m == pytest.approx(top)
    assert np.array(fixed.trunk_xy) + np.array(fixed.crown_offset_xy) == pytest.approx(crown_centre)
    assert fixed.evidence.notes["trunk_xy"] == "trunk_base" and tree.evidence.notes["trunk_xy"] == "trunk_points"


def test_crown_profile_follows_a_one_sided_crown_better_than_the_stylised_shape() -> None:
    tree, xyz = _leaning_tree(np.random.default_rng(6))
    fixed = refine_tree(tree, xyz, _dtm)
    assert fixed.crown_profile is not None and len(fixed.crown_profile) in (5, 6)
    pts = xyz[fixed.point_indices]
    crown_pts = pts[pts[:, 2] >= fixed.crown_base_z]
    centre = np.array(fixed.trunk_xy) + np.array(fixed.crown_offset_xy)
    top = fixed.base_z + fixed.height_m
    height = top - fixed.crown_base_z
    measured = crown_coverage(crown_pts, centre, fixed.crown_base_z, height, fixed.crown_profile)
    radius = fixed.crown_diameter_m / 2.0                                        # the best centred ellipsoid of the same width
    stylised = [(h, radius * r, radius * r, 0.0, 0.0) for h, r in shapes._CROWN_PROFILES["ellipsoid"]]
    baseline = crown_coverage(crown_pts, centre, fixed.crown_base_z, height, stylised)
    assert measured >= 0.9 and measured > baseline
    assert fixed.crown_diameter_m == pytest.approx(2.0 * max(max(r[1], r[2]) for r in fixed.crown_profile))
    assert fixed.crown_width_xy[0] > fixed.crown_width_xy[1]                       # longer along the lean (x) than along y


def test_too_few_crown_points_keep_the_stylised_crown() -> None:
    tree, xyz = _leaning_tree(np.random.default_rng(7))
    keep = np.arange(len(xyz))[xyz[:, 2] < 3.4]                                    # trunk only
    sparse = TreeInstance(**{**tree.__dict__, "point_indices": keep})
    fixed = refine_tree(sparse, xyz, _dtm)
    assert fixed.crown_profile is None and fixed.crown_diameter_m == sparse.crown_diameter_m
    assert crown_profile(xyz[:50], (0.0, 0.0), 0.0, 5.0) is None


def test_builder_uses_points_marks_measured_and_exports_the_profile(tmp_path) -> None:
    from samcloud.bim.core.ifc import write_ifc
    from samcloud.bim.core.model import Scene
    tree, xyz = _leaning_tree(np.random.default_rng(8))
    plain = veg.build_vegetation([tree], [], dtm_sampler=_dtm).elements[0]
    refined = veg.build_vegetation([tree], [], dtm_sampler=_dtm, points=xyz).elements[0]
    assert plain.params.crown_profile is None and plain.params.trunk_xy == pytest.approx(tree.trunk_xy)
    assert refined.params.trunk_xy == pytest.approx((0.1, 0.0), abs=0.1)
    assert refined.param_origin["crown_profile"] is ParamOrigin.MEASURED and refined.param_origin["trunk_xy"] is ParamOrigin.MEASURED
    trunk, crown = shapes.stylised_tree(
        __import__("ifcopenshell").file(schema="IFC4"), refined.params.trunk_xy, refined.params.base_z, refined.params.height,
        refined.params.crown_diameter, refined.params.trunk_diameter, "ellipsoid", refined.params.crown_base_z,
        refined.params.crown_offset, refined.params.crown_profile)
    assert len(crown.CoordIndex) + len(trunk.CoordIndex) <= 140                    # the crown + trunk triangle budget (4 rings)
    cv = np.asarray(crown.Coordinates.CoordList, dtype=float)
    assert cv[:, 0].max() - cv[:, 0].min() == pytest.approx(refined.params.crown_width_x, abs=0.2)   # the mesh has the measured width
    scene = Scene()
    scene.add(refined)
    out = tmp_path / "t.ifc"
    write_ifc(scene, out)
    assert out.stat().st_size > 0


def test_old_pickles_without_crown_profile_still_load_and_export(tmp_path) -> None:
    """A resumed run reads a vegetation.pkl written before ``crown_profile`` existed: pydantic skips __init__ on unpickling."""
    import pickle

    from samcloud.bim.core.ifc import write_ifc
    from samcloud.bim.core.model import Scene
    tree, xyz = _leaning_tree(np.random.default_rng(9))
    element = veg.build_vegetation([tree], [], dtm_sampler=_dtm, points=xyz).elements[0]
    old = element.model_copy()
    old_params = pickle.loads(pickle.dumps(old.params))
    old_params.__dict__.pop("crown_profile")                                      # state of an old pickle
    legacy = pickle.loads(pickle.dumps(old.model_copy(update={"params": old_params})))
    assert legacy.params.crown_profile is None and "crown_profile" in legacy.params.__dict__
    scene = Scene()
    scene.add(legacy)
    write_ifc(scene, tmp_path / "old.ifc")
    assert (tmp_path / "old.ifc").stat().st_size > 0
    # a TreeInstance pickled before the new fields: dataclass class defaults answer
    instance = TreeInstance(**{**tree.__dict__})
    for key in ("crown_profile", "trunk_base_n"):
        instance.__dict__.pop(key, None)
    revived = pickle.loads(pickle.dumps(instance))
    assert revived.crown_profile is None and revived.trunk_base_n == 0
    assert veg.build_vegetation([revived], [], dtm_sampler=_dtm, points=xyz).elements


def test_qa_rule_7_budget_fits_stylised_and_measured_crowns(tmp_path) -> None:
    """Rule 7 (tree body triangles): a measured 4-ring crown + trunk (140) passes, a stylised one keeps the 60..120 budget,
    and the measured allowance is its own limit (not a free pass)."""
    import ifcopenshell

    from samcloud.bim.core.ifc import write_ifc
    from samcloud.bim.core.model import Scene
    from samcloud.drone import qa_cad
    tree, xyz = _leaning_tree(np.random.default_rng(10))
    measured = veg.build_vegetation([tree], [], dtm_sampler=_dtm, points=xyz).elements[0]
    stylised = veg.build_vegetation([tree], [], dtm_sampler=_dtm).elements[0]
    assert measured.params.crown_profile and stylised.params.crown_profile is None
    results = {}
    for name, element in (("measured", measured), ("stylised", stylised)):
        scene = Scene()
        scene.add(element)
        write_ifc(scene, tmp_path / f"{name}.ifc")
        results[name] = ifcopenshell.open(str(tmp_path / f"{name}.ifc"))
    rule = qa_cad._rule_trees(results["measured"], {})
    assert rule["ok"] and rule["value"]["max"] == 140, rule
    assert qa_cad._rule_trees(results["stylised"], {})["ok"]
    tight = {"vegetation": {"crown_triangles": {"min": 60, "max": 100, "max_measured": 130}}}
    assert not qa_cad._rule_trees(results["measured"], tight)["ok"]               # 140 > the measured limit
    assert not qa_cad._rule_trees(results["stylised"], tight)["ok"]               # 116 > 100: the stylised limit still applies
    # the measured mesh is a proper closed lathe: no zero-area triangle
    trunk, crown = shapes.stylised_tree(__import__("ifcopenshell").file(schema="IFC4"), measured.params.trunk_xy, measured.params.base_z,
                                        measured.params.height, measured.params.crown_diameter, measured.params.trunk_diameter, "ellipsoid",
                                        measured.params.crown_base_z, measured.params.crown_offset, measured.params.crown_profile)
    v = np.asarray(crown.Coordinates.CoordList, dtype=float)
    tri = np.asarray(crown.CoordIndex, dtype=int) - 1
    area = np.linalg.norm(np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]), axis=1) / 2.0
    assert len(tri) == 96 and area.min() > 1e-6
