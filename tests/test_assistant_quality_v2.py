# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Good / bad tests of the quality checks v2 (samcloud.assistant.quality.indoor_fit / indoor_layout / outdoor_fit).

Synthetic plans, clouds and scenes only: points carry a few millimetres of noise and no coordinate lies on a grid line,
every bad case is clearly beyond its threshold.  Nothing here comes from a real project.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from samcloud.assistant.domains.outdoor_cloud import OutdoorCloud
from samcloud.assistant.pointcloud import ProjectCloud
from samcloud.assistant.quality import indoor as Q
from samcloud.assistant.quality import indoor_fit as F
from samcloud.assistant.quality import indoor_layout as L
from samcloud.assistant.quality import outdoor as O
from samcloud.assistant.quality import outdoor_fit as OF
from samcloud.assistant.quality.common import Skip
from samcloud.bim.plan_model import PlanFurniture
from test_assistant_quality_indoor import (  # the synthetic 8 x 5 m flat of the indoor tests
    CEILING_Z,
    FLOOR_Z,
    LEVEL,
    OX,
    OY,
    ctx_of,
    make_furniture,
    make_plan,
    make_wall,
    rect,
)

RNG = np.random.default_rng(20261130)


@pytest.fixture()
def plan():
    return make_plan()


# ------------------------------------------------------------------------------------------------- indoor helpers


def wall_face_points(x0, y0, x1, y1, count=1500, cls=2):
    """Points on a vertical face from (x0, y0) to (x1, y1) (plan metres, before the OX/OY shift), 0.5-2.4 m high."""
    t = RNG.uniform(0.0, 1.0, count)
    x = x0 + OX + (x1 - x0) * t + RNG.normal(0.0, 0.006, count)
    y = y0 + OY + (y1 - y0) * t + RNG.normal(0.0, 0.006, count)
    z = FLOOR_Z + RNG.uniform(0.5, 2.4, count)
    return np.column_stack((x, y, z)), np.full(count, cls)


def box_points(x0, y0, x1, y1, z0, z1, count=900, cls=17):
    xyz = np.column_stack(
        (
            RNG.uniform(x0, x1, count) + OX,
            RNG.uniform(y0, y1, count) + OY,
            FLOOR_Z + RNG.uniform(z0, z1, count),
        )
    )
    return xyz, np.full(count, cls)


def cloud_of(parts, instances=None, labels=None):
    xyz = np.vstack([p[0] for p in parts])
    cls = np.concatenate([p[1] for p in parts])
    instance = (
        None
        if instances is None
        else np.concatenate([np.full(len(p[1]), i) for p, i in zip(parts, instances)])
    )
    return ProjectCloud(
        xyz,
        cls,
        units_per_metre=1.0,
        floor_z=FLOOR_Z,
        ceiling_z=CEILING_Z,
        instance=instance,
        instance_labels=labels or {},
    )


def inner_faces():
    """Wall points on the room-side faces of the flat's walls (exterior 0.30 m, partition 0.20 m)."""
    return [
        wall_face_points(0.15, 0.15, 7.89, 0.15),
        wall_face_points(7.89, 0.15, 7.89, 4.88),
        wall_face_points(7.89, 4.88, 0.15, 4.88),
        wall_face_points(0.15, 4.88, 0.15, 0.15),
        wall_face_points(3.92, 0.3, 3.92, 4.7),
        wall_face_points(4.12, 0.3, 4.12, 4.7),
    ]


def with_cloud(plan, cloud, project=None):
    ctx = ctx_of(plan, project)
    ctx.cloud = cloud
    return ctx


def split_south_wall(plan, offset):
    """The south facade as two pieces; the eastern one shifted by 'offset' into the rooms."""
    plan.walls = [w for w in plan.walls if w.id != "W001"] + [
        make_wall("W001", (0.0, 0.0), (4.02, 0.0), 0.30, "exterior"),
        make_wall("W006", (4.02, offset), (8.04, offset), 0.30, "exterior"),
    ]
    return plan


# ------------------------------------------------------------------------------------------------ facade alignment


def test_facade_alignment_good():
    plan = split_south_wall(make_plan(), 0.0)
    check = F.check_facade_alignment(with_cloud(plan, cloud_of(inner_faces())))
    assert check.passed and check.score == pytest.approx(1.0)


def test_facade_alignment_flags_unmeasured_offset():
    plan = split_south_wall(make_plan(), 0.21)
    check = F.check_facade_alignment(
        with_cloud(plan, cloud_of(inner_faces()))
    )  # the points show one straight facade
    assert not check.passed and "W006" in check.element_ids and check.score < 0.8
    finding = next(f for f in check.metrics["findings"] if f["kind"] == "offset")
    assert finding["support_line"] > 0.5


def test_facade_alignment_accepts_a_measured_jog():
    plan = split_south_wall(make_plan(), 0.21)
    parts = inner_faces()[1:] + [
        wall_face_points(0.15, 0.15, 3.9, 0.15),
        wall_face_points(4.15, 0.36, 7.89, 0.36),
    ]
    check = F.check_facade_alignment(with_cloud(plan, cloud_of(parts)))
    assert not any(f["kind"] == "offset" for f in check.metrics["findings"])


def test_facade_alignment_without_cloud_still_names_the_offset():
    plan = split_south_wall(make_plan(), 0.21)
    check = F.check_facade_alignment(with_cloud(plan, None))
    assert (
        not check.passed
        and "W006" in check.element_ids
        and "no point cloud" in check.details
    )


def test_facade_alignment_flags_skewed_connector():
    plan = make_plan()
    plan.walls = [w for w in plan.walls if w.id != "W001"] + [
        make_wall("W001", (0.0, 0.0), (3.0, 0.0), 0.30, "exterior"),
        make_wall("W006", (3.0, 0.0), (4.6, 0.17), 0.30, "exterior"),
        make_wall("W007", (4.6, 0.17), (8.04, 0.17), 0.30, "exterior"),
    ]
    check = F.check_facade_alignment(with_cloud(plan, None))
    assert any(
        f["kind"] == "connector" and f["ids"] == ["W006"]
        for f in check.metrics["findings"]
    )


# ---------------------------------------------------------------------------------------------------- wall face fit


def test_wall_face_fit_good(plan):
    check = F.check_wall_face_fit(with_cloud(plan, cloud_of(inner_faces())))
    assert check.passed, check.details


def test_wall_face_fit_flags_a_misplaced_wall(plan):
    plan.walls = [w for w in plan.walls if w.id != "W002"] + [
        make_wall("W002", (7.89, 0.0), (7.89, 5.03), 0.30, "exterior")
    ]
    check = F.check_wall_face_fit(with_cloud(plan, cloud_of(inner_faces())))
    assert not check.passed and check.element_ids == ["W002"]
    assert check.metrics["findings"][0]["shift_m"] == pytest.approx(0.15, abs=0.03)


def test_wall_face_fit_names_a_wall_with_the_wrong_direction(plan):
    """The points of the east wall run slanted (6 deg): no parallel line fits, the finding says how far to turn the wall."""
    faces = inner_faces()
    faces[1] = wall_face_points(7.89 - 0.25, 0.15, 7.89 + 0.25, 4.88)
    check = F.check_wall_face_fit(with_cloud(plan, cloud_of(faces)))
    assert check.element_ids == ["W002"] and abs(check.metrics["findings"][0]["turn_deg"]) == pytest.approx(6.0, abs=1.0)


def test_wall_face_fit_skips_without_cloud(plan):
    with pytest.raises(Skip):
        F.check_wall_face_fit(with_cloud(plan, None))


# ---------------------------------------------------------------------------------- missing furniture / coverage


def test_missing_furniture_flags_an_instance_without_element(plan):
    cloud = cloud_of(
        inner_faces() + [box_points(5.31, 3.43, 6.47, 4.21, 0.0, 0.76)],
        [0] * 6 + [7],
        {7: "desk"},
    )
    check = F.check_missing_furniture(with_cloud(plan, cloud))
    assert (
        not check.passed
        and check.element_ids == ["instance-7"]
        and "desk" in check.details
    )


def test_missing_furniture_good_when_modelled(plan):
    plan.furniture.append(
        make_furniture("F009", "Schreibtisch", "desk", (5.29, 3.41, 6.49, 4.23), 0.76)
    )
    cloud = cloud_of(
        inner_faces() + [box_points(5.31, 3.43, 6.47, 4.21, 0.0, 0.76)],
        [0] * 6 + [7],
        {7: "desk"},
    )
    assert F.check_missing_furniture(with_cloud(plan, cloud)).passed


def test_missing_furniture_ignores_decoration(plan):
    cloud = cloud_of(
        inner_faces() + [box_points(5.31, 3.43, 6.47, 4.21, 0.0, 0.3)],
        [0] * 6 + [7],
        {7: "rug"},
    )
    with pytest.raises(Skip):
        F.check_missing_furniture(with_cloud(plan, cloud))


def test_cloud_coverage_flags_loose_points_and_accepts_modelled_ones(plan):
    loose = box_points(5.31, 3.43, 6.47, 4.21, 0.1, 0.9, count=3000)
    bad = F.check_cloud_coverage(with_cloud(plan, cloud_of(inner_faces() + [loose])))
    assert (
        not bad.passed
        and bad.element_ids[0] == "cluster-1"
        and bad.metrics["findings"][0]["class"] == "furniture"
    )
    plan.furniture.append(
        make_furniture("F009", "Regal", "shelf", (5.29, 3.41, 6.49, 4.23), 0.9)
    )
    assert F.check_cloud_coverage(
        with_cloud(plan, cloud_of(inner_faces() + [loose]))
    ).passed


# --------------------------------------------------------------------------------------------------- shape fidelity


def test_staircase_steps_counts_raster_steps_only():
    stairs = [[0.0, 0.0], [2.0, 0.0], [2.0, 0.1]]
    for i in range(8):
        stairs += [[1.9 - 0.1 * i, 0.1 + 0.1 * i], [1.9 - 0.1 * i, 0.2 + 0.1 * i]]
    stairs += [[0.0, 0.9]]
    assert F.staircase_steps(np.asarray(stairs) + 0.013, 0.25) >= 3
    jog = (
        np.asarray([[0, 0], [2, 0], [2, 1], [1.2, 1], [1.2, 1.4], [0, 1.4]], float)
        + 0.013
    )
    assert F.staircase_steps(jog, 0.25) == 0


def test_shape_fidelity_flags_round_points_in_a_square_outline(plan):
    angle = RNG.uniform(0, 2 * math.pi, 2500)
    radius = 0.45 * np.sqrt(RNG.uniform(0, 1, 2500))
    table = np.column_stack(
        (
            2.07 + OX + radius * np.cos(angle),
            2.93 + OY + radius * np.sin(angle),
            FLOOR_Z + RNG.uniform(0.70, 0.76, 2500),
        )
    )
    cloud = cloud_of(
        inner_faces() + [(table, np.full(len(table), 17))], [0] * 6 + [5], {5: "table"}
    )
    plan.furniture = [
        make_furniture("F003", "Tisch", "table", (1.62, 2.48, 2.52, 3.38), 0.76)
    ]
    bad = F.check_shape_fidelity(with_cloud(plan, cloud))
    assert "F003" in bad.element_ids and any(
        f["kind"] == "round" for f in bad.metrics["findings"]
    )
    circle = [
        [2.07 + 0.46 * math.cos(a) + OX, 2.93 + 0.46 * math.sin(a) + OY]
        for a in np.linspace(0, 2 * math.pi, 25)[:-1]
    ]
    plan.furniture = [
        PlanFurniture(
            "F003",
            None,
            "Tisch",
            "table",
            None,
            "A-FURN",
            circle,
            z_min=FLOOR_Z,
            z_max=FLOOR_Z + 0.76,
            z_source="instance_bbox",
        )
    ]
    assert "F003" not in F.check_shape_fidelity(with_cloud(plan, cloud)).element_ids


# ------------------------------------------------------------------------------------------ overlap / kitchen


def kitchen(plan, *, base_h=0.89, depth=0.61, double_top=False):
    base = make_furniture(
        "F010",
        "Unterschrank",
        "kitchen cabinet",
        (0.16, 4.88 - depth, 2.47, 4.87),
        base_h,
    )
    base.catalogue_kind = "kitchen_base"
    top = make_furniture(
        "F011",
        "Arbeitsplatte",
        "worktop",
        (0.16, 4.88 - depth, 2.47, 4.87),
        0.04,
        bottom=base_h,
    )
    top.catalogue_kind = "worktop"
    plan.furniture = [f for f in plan.furniture if f.id not in ("F001", "F002")] + [
        base,
        top,
    ]
    if double_top:
        bar = make_furniture(
            "F012",
            "Theke",
            "bar top",
            (1.03, 4.88 - depth - 0.2, 2.47, 4.6),
            0.04,
            bottom=base_h,
        )
        bar.catalogue_kind = "bar_top"
        plan.furniture.append(bar)
    return plan


def test_furniture_overlap_good_top_on_base(plan):
    assert L.check_furniture_overlap(ctx_of(kitchen(plan))).passed


def test_furniture_overlap_flags_two_tops_on_one_surface(plan):
    check = L.check_furniture_overlap(ctx_of(kitchen(plan, double_top=True)))
    assert not check.passed and {"F011", "F012"} <= set(check.element_ids)


def test_kitchen_plausible_good(plan):
    check = L.check_kitchen_plausible(ctx_of(kitchen(plan)))
    assert check.passed, check.details


def test_kitchen_plausible_flags_block_and_doubled_top(plan):
    check = L.check_kitchen_plausible(
        ctx_of(kitchen(plan, base_h=1.06, depth=0.86, double_top=True))
    )
    assert not check.passed and {"F010", "F011", "F012"} <= set(check.element_ids)
    assert (
        "deep" in check.details
        and "top at 1.06" in check.details
        and "one top per surface" in check.details
    )


def test_kitchen_plausible_skips_without_kitchen(plan):
    plan.furniture = [f for f in plan.furniture if f.id in ("F003", "F004")]
    with pytest.raises(Skip):
        L.check_kitchen_plausible(ctx_of(plan))


# ------------------------------------------------------------------------------------------------- DXF <-> IFC


def _export(tmp_path, ctx, *, wrong_height=False, leftover=False, window=True):
    import ezdxf

    (tmp_path / "products" / "bim" / LEVEL).mkdir(parents=True)
    (tmp_path / "products" / "bim" / LEVEL / "export.json").write_text(
        "{}", encoding="utf-8"
    )
    export_dir = tmp_path / "products" / "dxf" / "export"
    export_dir.mkdir(parents=True)
    document = ezdxf.new()
    space = document.modelspace()
    for row in L._ifc_furniture(ctx):
        space.add_lwpolyline(
            list(row["polygon"].exterior.coords)[:-1],
            close=True,
            dxfattribs={"layer": "A-FURN"},
        )
        height = row["top_m"] + (0.43 if wrong_height and row["id"] == "F003" else 0.0)
        centre = row["polygon"].centroid
        space.add_text(
            f"Object h={height:.2f}",
            dxfattribs={"layer": "A-ANNO", "insert": (centre.x, centre.y)},
        )
    for opening in ctx.plan.openings:
        if opening.kind == "window" and not window:
            continue
        x, y = opening.center
        layer = "A-WIND" if opening.kind == "window" else "A-DOOR"
        space.add_line((x - 0.3, y), (x + 0.3, y), dxfattribs={"layer": layer})
    if leftover:
        space.add_line((6.6, 3.9), (7.3, 4.5), dxfattribs={"layer": "A-OBEN"})
    path = export_dir / "flat_1_clean.dxf"
    document.saveas(path)
    (export_dir / "last_export.json").write_text(
        json.dumps({"level": LEVEL, "coordinates": "local", "files": [str(path)]}),
        encoding="utf-8",
    )


def test_dxf_ifc_match_good(tmp_path, plan):
    ctx = ctx_of(plan, tmp_path)
    _export(tmp_path, ctx)
    check = L.check_dxf_ifc_match(ctx)
    assert check.passed, check.details


def test_dxf_ifc_match_flags_height_leftover_and_missing_symbol(tmp_path, plan):
    ctx = ctx_of(plan, tmp_path)
    _export(tmp_path, ctx, wrong_height=True, leftover=True, window=False)
    check = L.check_dxf_ifc_match(ctx)
    kinds = {f["kind"] for f in check.metrics["findings"]}
    assert not check.passed and {"dxf_only", "opening", "furniture"} <= kinds
    assert "F003" in check.element_ids and "O002" in check.element_ids


def test_dxf_ifc_match_skips_without_exports(tmp_path, plan):
    with pytest.raises(Skip):
        L.check_dxf_ifc_match(ctx_of(plan, tmp_path))


# --------------------------------------------------------------------------------------------------- ceiling


def test_ceiling_closed_names_open_wall_heads(plan):
    from test_assistant_quality_indoor import fake_scene

    storey = rect(-0.15, -0.15, 8.19, 5.18)
    ctx = ctx_of(plan)
    ctx.scene = fake_scene(
        slabs=[storey],
        ceilings=[
            ("R001", rect(0.15, 0.15, 3.92, 4.88)),
            ("R002", rect(4.12, 0.15, 7.89, 4.88)),
        ],
    )
    bad = Q.check_ceiling_closed(ctx)
    assert (
        not bad.passed
        and "storey open" in bad.details
        and bad.metrics["storey_open_m2"] > 3.0
    )
    ctx = ctx_of(plan)
    ctx.scene = fake_scene(
        slabs=[storey],
        ceilings=[
            ("R001", rect(-0.15, -0.15, 4.02, 5.18)),
            ("R002", rect(4.02, -0.15, 8.19, 5.18)),
        ],
    )
    assert Q.check_ceiling_closed(ctx).passed


# ================================================================================================== outdoor


def element(element_id, etype, **params):
    return SimpleNamespace(
        id=element_id,
        kind=SimpleNamespace(value=etype),
        params=SimpleNamespace(**params),
        evidence={},
        name="",
        ifc_class="",
        provenance="script",
        param_origin={},
    )


def box_mesh(x0, y0, x1, y1, z0, z1, *, bottom=True):
    v = [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ]
    tris, roles = [], []
    if bottom:
        tris += [(0, 2, 1), (0, 3, 2)]
        roles += [0, 0]
    tris += [(4, 5, 6), (4, 6, 7)]
    roles += [2, 2]
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        tris += [(a, b, b + 4), (a, b + 4, a + 4)]
        roles += [1, 1]
    return v, tris, roles


def overhang_mesh(x0=10.0, y0=10.0, x1=20.0, y1=20.0, inset=0.8, z=8.0, thickness=0.2):
    """Building with walls on an inset facade and a roof slab over the full outline.

    Roles as produced by samcloud.buildings.overhang.extrude_overhang: 0 bottom on the facade polygon, 1 walls on the
    facade polygon, 2 roof top + overhang soffit + fascia over the full roof outline.
    """
    fx0, fy0, fx1, fy1 = x0 + inset, y0 + inset, x1 - inset, y1 - inset
    v = []

    def add(x, y, zz):
        v.append([x, y, zz])
        return len(v) - 1

    tris, roles = [], []
    bottom = [add(fx0, fy0, 0), add(fx1, fy0, 0), add(fx1, fy1, 0), add(fx0, fy1, 0)]
    tris += [(bottom[0], bottom[2], bottom[1]), (bottom[0], bottom[3], bottom[2])]
    roles += [0, 0]
    top = [add(x0, y0, z), add(x1, y0, z), add(x1, y1, z), add(x0, y1, z)]
    tris += [(top[0], top[1], top[2]), (top[0], top[2], top[3])]
    roles += [2, 2]
    soffit = [
        add(x0, y0, z - thickness),
        add(x1, y0, z - thickness),
        add(x1, y1, z - thickness),
        add(x0, y1, z - thickness),
    ]
    tris += [(soffit[0], soffit[2], soffit[1]), (soffit[0], soffit[3], soffit[2])]
    roles += [2, 2]
    for i in range(4):
        j = (i + 1) % 4
        tris += [(top[i], top[j], soffit[j]), (top[i], soffit[j], soffit[i])]
        roles += [2, 2]
    wall_top = [add(fx0, fy0, z), add(fx1, fy0, z), add(fx1, fy1, z), add(fx0, fy1, z)]
    for i in range(4):
        j = (i + 1) % 4
        tris += [
            (bottom[i], bottom[j], wall_top[j]),
            (bottom[i], wall_top[j], wall_top[i]),
        ]
        roles += [1, 1]
    return v, tris, roles


def rect_mesh(x0, y0, x1, y1, z=0.0):
    return [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], [(0, 1, 2), (0, 2, 3)]


def site(*extra, bottom=True):
    v, t, r = box_mesh(10.13, 10.21, 20.37, 18.29, 0.0, 8.03, bottom=bottom)
    building = element("building-1", "building", vertices=v, triangles=t, face_roles=r)
    elements = {e.id: e for e in (building,) + extra}
    return SimpleNamespace(
        elements=elements, settings=SimpleNamespace(origin_offset=[0.0, 0.0, 0.0])
    )


def grid(x0, y0, x1, y1, z, code, step=0.17, noise=0.02):
    xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    count = xs.size
    z = np.asarray(
        z(xs.ravel(), ys.ravel()) if callable(z) else np.full(count, z), dtype=float
    )
    return np.column_stack(
        (xs.ravel(), ys.ravel(), z + RNG.normal(0, noise, count))
    ), np.full(count, code)


def outdoor_ctx(scene, parts):
    ctx = O.OutdoorContext(scene=scene)
    ctx.cloud = OutdoorCloud(
        np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    )
    return ctx


def noisy_grid(x0, y0, x1, y1, z, code, *, step=0.2, noise=0.02, seed=20261201):
    """Like grid() with a private seeded RNG, so adding a test does not shift the module RNG stream."""
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    count = xs.size
    z = np.asarray(
        z(xs.ravel(), ys.ravel()) if callable(z) else np.full(count, z), dtype=float
    )
    return np.column_stack(
        (xs.ravel(), ys.ravel(), z + rng.normal(0, noise, count))
    ), np.full(count, code)


def test_roof_fit_good():
    check = OF.check_roof_fit(
        outdoor_ctx(
            site(), [grid(10.2, 10.3, 20.3, 18.2, 8.03, 145), grid(0, 0, 30, 9, 0.0, 2)]
        )
    )
    assert check.passed, check.details


def test_roof_fit_flags_unmodelled_roof_part_and_canopy():
    higher = grid(
        10.2, 10.3, 20.3, 18.2, lambda x, y: np.where(x > 15.2, 10.4, 8.03), 145
    )
    canopy = grid(20.9, 12.1, 24.1, 16.3, 3.6, 145)
    check = OF.check_roof_fit(
        outdoor_ctx(site(), [higher, canopy, grid(0, 0, 30, 9, 0.0, 2)])
    )
    kinds = {f["kind"] for f in check.metrics["findings"]}
    assert not check.passed and kinds == {"roof", "canopy"} and check.score < 0.6


def test_roof_fit_counts_modelled_overhang():
    """A 0.8 m overhang is part of the role-2 roof outline: roof points over it are modelled, not a canopy."""
    v, t, r = overhang_mesh()
    building = element("building-1", "building", vertices=v, triangles=t, face_roles=r)
    scene = SimpleNamespace(
        elements={building.id: building},
        settings=SimpleNamespace(origin_offset=[0.0, 0.0, 0.0]),
    )
    roof = noisy_grid(
        10.1, 10.1, 19.9, 19.9, 8.0, 145
    )  # full roof outline, not just the facade polygon
    ground = noisy_grid(0, 0, 30, 9, 0.0, 2, seed=20261202)
    check = OF.check_roof_fit(outdoor_ctx(scene, [roof, ground]))
    assert check.passed, check.details
    assert check.score == pytest.approx(1.0)
    assert check.metrics["canopy_m2"] == 0.0
    assert not any(f["kind"] == "canopy" for f in check.metrics["findings"])


def test_roof_outline_equals_footprint_without_overhang():
    """Without an overhang the role-2 outline and the ground footprint are the same polygon (today's behaviour)."""
    ctx = O.OutdoorContext(scene=site())
    footprint = ctx.building_footprints["building-1"]
    mesh = OF._mesh(ctx.scene.elements["building-1"])
    assert mesh is not None
    vertices, triangles = mesh
    roles = np.asarray(ctx.scene.elements["building-1"].params.face_roles)
    outline = OF._roof_outline(vertices, triangles, roles)
    assert outline is not None
    assert outline.area == pytest.approx(footprint.area, rel=1e-6)
    assert outline.symmetric_difference(footprint).area == pytest.approx(0.0, abs=1e-6)


def test_roof_outline_none_without_usable_role2_faces():
    """The footprint-fallback trigger: without role-2 faces (or a malformed role array) there is no roof outline, so
    check_roof_fit falls back to ctx.building_footprints; fascia projects to zero-area lines and is dropped."""
    v, t, r = overhang_mesh()
    vertices, triangles, roles = np.asarray(v, float), np.asarray(t, int), np.asarray(r)
    outline = OF._roof_outline(vertices, triangles, roles)
    assert outline is not None and outline.area == pytest.approx(
        100.0
    )  # the full 10..20 roof outline
    assert OF._roof_outline(vertices, triangles, np.where(roles == 2, 1, roles)) is None
    assert OF._roof_outline(vertices, triangles, roles[:-1]) is None


def test_building_closed_bottom_good_and_open():
    assert OF.check_building_closed_bottom(O.OutdoorContext(scene=site())).passed
    check = OF.check_building_closed_bottom(O.OutdoorContext(scene=site(bottom=False)))
    assert (
        not check.passed and check.element_ids == ["building-1"] and check.score < 0.5
    )


def _window_points():
    count = 400
    return np.column_stack(
        (
            10.13 + RNG.normal(0, 0.02, count),
            RNG.uniform(12.3, 13.4, count),
            RNG.uniform(2.1, 3.3, count),
        )
    ), np.full(count, 104)


def test_facade_windows_flags_missing_and_accepts_modelled_window():
    bad = OF.check_facade_windows(outdoor_ctx(site(), [_window_points()]))
    assert (
        not bad.passed
        and bad.score == pytest.approx(0.0)
        and bad.element_ids == ["building-1"]
    )
    v, t, _r = box_mesh(10.03, 12.31, 10.23, 13.42, 2.05, 3.31)
    good = OF.check_facade_windows(
        outdoor_ctx(
            site(element("window-1", "window", vertices=v, triangles=t)),
            [_window_points()],
        )
    )
    assert good.passed


def _fence(element_id, x0, x1, bottom):
    return element(
        element_id,
        "fence",
        axis=[[x0, 3.07, 1.21], [x1, 3.07, 1.23]],
        bottom_z=[bottom, bottom],
        height=1.2,
        thickness=0.04,
    )


def test_fence_continuity_good_and_hanging_bottom():
    ground = grid(0, 0, 30, 9, 0.0, 2)
    good = OF.check_fence_continuity(
        outdoor_ctx(site(_fence("fence-1", 1.1, 9.3, 0.02)), [ground])
    )
    assert good.passed, good.details
    bad = OF.check_fence_continuity(
        outdoor_ctx(site(_fence("fence-1", 1.1, 9.3, 0.55)), [ground])
    )
    assert not bad.passed and bad.element_ids == ["fence-1"] and bad.score < 0.2


def test_fence_continuity_flags_gap_in_a_fence_line():
    ground = grid(0, 0, 30, 9, 0.0, 2)
    posts = grid(4.9, 3.0, 6.3, 3.14, 0.8, 77, step=0.05)
    check = OF.check_fence_continuity(
        outdoor_ctx(
            site(_fence("fence-1", 1.1, 5.0, 0.02), _fence("fence-2", 6.2, 9.3, 0.02)),
            [ground, posts],
        )
    )
    assert (
        any(f["kind"] == "line_gap" for f in check.metrics["findings"])
        and not check.passed
    )


def test_pavement_boundary_fit_good_and_wrong_class():
    rv, rt = rect_mesh(0.03, 0.04, 20.06, 6.07)
    tv, tt = rect_mesh(0.03, 6.07, 20.06, 20.09)
    road = element(
        "pavement-road-1", "pavement", vertices=rv, triangles=rt, kind="road"
    )
    terrain = element("terrain-0", "terrain", vertices=tv, triangles=tt)
    scene = SimpleNamespace(
        elements={road.id: road, terrain.id: terrain},
        settings=SimpleNamespace(origin_offset=[0.0, 0.0, 0.0]),
    )
    good = OF.check_pavement_boundary_fit(
        outdoor_ctx(
            scene, [grid(0.1, 0.1, 20, 6, 0.0, 11), grid(0.1, 6.1, 20, 20, 0.0, 2)]
        )
    )
    assert good.passed, good.details
    bad = OF.check_pavement_boundary_fit(
        outdoor_ctx(
            scene,
            [
                grid(0.1, 0.1, 9.9, 6, 0.0, 11),
                grid(10.1, 0.1, 20, 6, 0.0, 2),
                grid(0.1, 6.1, 20, 20, 0.0, 2),
            ],
        )
    )
    assert (
        not bad.passed
        and bad.element_ids == ["pavement-road-1"]
        and bad.metrics["findings"][0]["points"] == "terrain"
    )


def test_hole_structures_hint_for_high_points():
    from shapely.geometry import box

    ctx = outdoor_ctx(
        site(), [grid(0, 0, 11, 11, 0.0, 2), grid(3.3, 3.4, 7.1, 7.2, 3.2, 1)]
    )
    found = OF.hole_structures(ctx, [box(3.1, 3.2, 7.3, 7.4), box(8.1, 8.2, 9.3, 9.4)])
    assert (
        found[0] is not None
        and found[0]["height_m"] == pytest.approx(3.2, abs=0.3)
        and found[1] is None
    )
