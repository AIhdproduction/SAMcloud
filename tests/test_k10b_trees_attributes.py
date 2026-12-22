# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Trees, shrubs and attribute coverage (deterministic, synthetic, no network).

Covers the measured tree helpers (trunk estimate, crown width, shrub detection), the vegetation
builder fallback chain, the tree Pset / IFC body consistency, the quality checks (complete tree
records, TIN slivers, export attribute coverage), DXF XDATA / TREE symbols, the outdoor attribute
supplement written by ``write_ifc`` and the dome-shaped shrub body.
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path

import ezdxf
import numpy as np
import pytest

from samcloud.assistant.quality.outdoor import OutdoorContext
from samcloud.assistant.quality.outdoor_attributes import (
    TREE_REQUIRED,
    check_tin_slivers,
    check_tree_attributes_complete,
    export_attribute_coverage,
    tin_slivers,
    tree_record,
)
from samcloud.bim.core.ifc import write_ifc
from samcloud.bim.core.ifc.outdoor_props import (
    shrub_props,
    tree_plausibility,
    tree_props,
)
from samcloud.bim.core.ifc.shapes import shrub_mesh
from samcloud.bim.core.model import (
    DoorElement,
    DoorOperation,
    DoorParams,
    OpeningElement,
    OpeningParams,
    ParamOrigin,
    Scene,
    ShrubElement,
    ShrubParams,
    Side,
    TerrainElement,
    TerrainParams,
    TreeParams,
    Tristate,
    WallElement,
    WallFunction,
    WallParams,
    WindowElement,
    WindowOperation,
    WindowParams,
)
from samcloud.drone.contracts import (
    Evidence,
    LOW_VEGETATION,
    LocalFrame,
    PointSet,
    TreeInstance,
    load_drone_config,
)
from samcloud.dxf.las_source import Frame
from samcloud.dxf.result import BackgroundImage, DxfPlanResult
from samcloud.dxf.writer import (
    ATTRIBUTE_APP_ID,
    build_dxf_document,
    read_element_attributes,
)
from samcloud.environment.vegetation import (
    crown_width_xy,
    detect_shrubs,
    trunk_diameter_estimate,
)
from samcloud.outdoor_model import vegetation as veg

FRAME = LocalFrame(origin_lv95=(2_683_000.0, 1_248_000.0, 430.0))
OFFSET = (2_600_000.0, 1_200_000.0, 430.0)


def _dtm_flat(xy: np.ndarray) -> np.ndarray:
    return np.zeros(len(np.asarray(xy).reshape(-1, 2)))


def _tree(
    tid: int = 1,
    xy=(3.0, 4.0),
    *,
    height: float = 8.4,
    crown: float = 5.0,
    trunk: float | None = 0.35,
    **extra,
) -> TreeInstance:
    """A detached tree instance with 400 points (passes the builder gates), measured crown by default."""
    return TreeInstance(
        tid,
        xy,
        1.03,
        height,
        crown,
        trunk,
        np.arange(400),
        Evidence(5, 400, 0.021),
        "ok",
        "",
        **extra,
    )


def _tree_instance(
    tid: int, xy, shape: str, *, trunk: float | None = 0.35, crown_offset=(0.0, 0.0)
) -> TreeInstance:
    """A measured tree with a fitted crown shape and a measured trunk."""
    return TreeInstance(
        tid,
        xy,
        1.03,
        8.4,
        5.0,
        trunk,
        np.arange(400),
        Evidence(5, 400, 0.02),
        "ok",
        "",
        crown_shape=shape,
        crown_shape_status="measured",
        crown_base_z=3.2,
        crown_top_z=1.03 + 8.4,
        trunk_measured=trunk is not None,
        crown_offset_xy=crown_offset,
    )


def _element(instance: TreeInstance):
    elements, _ = veg.build_vegetation_elements([instance], [])
    return elements[0]


def _doc(layers: dict[str, list[dict]], path: Path):
    result = DxfPlanResult(
        "p",
        "site",
        "outdoor",
        None,
        1.0,
        Frame(np.zeros(3)),
        "t",
        layers,
        {},
        dict.fromkeys(layers, 3),
        BackgroundImage(None, None, (0.0, 0.0, 10.0, 10.0)),
    )
    build_dxf_document(result).saveas(path)
    return ezdxf.readfile(path)


# ----------------------------------------------------------------------------------------------- 1 trunk estimate


def test_01_trunk_diameter_estimate_half_circle() -> None:
    rng = np.random.default_rng(101)
    theta = rng.uniform(0.0, np.pi, 200)  # 180 deg arc
    z = rng.uniform(0.4, 2.2, 200)
    xyz = np.column_stack([5.0 + 0.20 * np.cos(theta), 5.0 + 0.20 * np.sin(theta), z])
    xyz = xyz + rng.normal(0.0, 0.01, xyz.shape)  # 1 cm noise

    estimate = trunk_diameter_estimate(xyz, (5.0, 5.0), 0.0)
    assert estimate == pytest.approx(0.40, abs=0.08)

    assert (
        trunk_diameter_estimate(xyz[:7], (5.0, 5.0), 0.0) is None
    )  # fewer than 8 points

    big = np.column_stack([5.0 + 1.50 * np.cos(theta), 5.0 + 1.50 * np.sin(theta), z])
    big = big + rng.normal(0.0, 0.01, big.shape)  # a 3 m "trunk" is not plausible
    assert (
        trunk_diameter_estimate(big, (5.0, 5.0), 0.0, {"search_radius_m": 2.0}) is None
    )


# ----------------------------------------------------------------------------------------------- 2 crown width


def test_02_crown_width_xy_ellipsoid() -> None:
    rng = np.random.default_rng(102)
    directions = rng.normal(size=(4000, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    points = np.column_stack(
        [3.0 * directions[:, 0], 2.0 * directions[:, 1], 2.0 * directions[:, 2]]
    )
    points = points + (10.0, 20.0, 5.0)

    widths = crown_width_xy(points)
    assert widths is not None
    assert widths == pytest.approx((6.0, 4.0), abs=0.6)
    assert crown_width_xy(points[:19]) is None  # fewer than 20 points


# ----------------------------------------------------------------------------------------------- 3 fallback chain


def test_03_trunk_fallback_chain() -> None:
    source = lambda element: tree_props(element, (0.0, 0.0, 0.0))[0][
        "Quelle_Stammdurchmesser"
    ]  # noqa: E731

    measured = _element(_tree(1, trunk=0.35))
    assert measured.param_origin["trunk_diameter"] is ParamOrigin.MEASURED
    assert measured.params.trunk_diameter == pytest.approx(0.35)
    assert source(measured) == "MEASURED"

    estimated = _element(_tree(2, trunk=None, trunk_estimate_m=0.3))
    assert estimated.param_origin["trunk_diameter"] is ParamOrigin.FITTED
    assert estimated.params.trunk_diameter == pytest.approx(0.3)
    assert source(estimated) == "ESTIMATED"

    assumed = _element(_tree(3, trunk=None))
    assert assumed.param_origin["trunk_diameter"] is ParamOrigin.ASSUMED
    assert assumed.params.trunk_diameter == pytest.approx(5.0 / 22.0, abs=1e-6)
    assert source(assumed) == "ASSUMED"

    # A trunk estimate that is more than a third of the crown is not used.
    ignored = _element(_tree(4, trunk=None, trunk_estimate_m=2.0))
    assert ignored.param_origin["trunk_diameter"] is ParamOrigin.ASSUMED
    assert ignored.params.trunk_diameter == pytest.approx(5.0 / 22.0, abs=1e-6)
    assert ignored.params.trunk_diameter != pytest.approx(2.0)
    assert source(ignored) == "ASSUMED"


# ----------------------------------------------------------------------------------------------- 4 tree props


def test_04_tree_props_complete_and_plausible() -> None:
    element = _element(_tree(1, crown_width_xy=(6.1, 4.2)))
    pset, _ = tree_props(element, (0.0, 0.0, 0.0))

    for key in TREE_REQUIRED:
        assert key in pset, key
    for key, value in pset.items():
        if key.endswith("_m"):
            assert isinstance(value, float), (key, value)

    assert pset["Stammhoehe_m"] + pset["Kronenhoehe_m"] == pytest.approx(
        pset["Gesamthoehe_m"], abs=0.002
    )
    assert pset["Plausibel"] is True
    assert pset["Kronenbreite_X_m"] == pytest.approx(6.1)
    assert pset["Kronenbreite_Y_m"] == pytest.approx(4.2)

    assert tree_plausibility(
        TreeParams(
            trunk_xy=(0.0, 0.0),
            base_z=0.0,
            height=6.0,
            crown_diameter=4.0,
            trunk_diameter=2.5,
        )
    )
    narrow = tree_plausibility(
        TreeParams(
            trunk_xy=(0.0, 0.0),
            base_z=0.0,
            height=6.0,
            crown_diameter=0.2,
            trunk_diameter=0.3,
        )
    )
    assert narrow, "crown 0.2 m is narrower than trunk 0.3 m"


# ----------------------------------------------------------------------------------------------- 5 pset == geometry


@pytest.mark.parametrize(
    "shape", ["sphere", "ellipsoid", "cone", "umbrella", "cylinder"]
)
def test_05_pset_matches_ifc_geometry(shape: str) -> None:
    element = _element(_tree_instance(1, (8.0, 9.0), shape, crown_offset=(0.8, -0.5)))
    record = tree_record(element)

    assert record["deviations"], record
    assert record["geometry_ok"] is True, (
        shape,
        record["deviations"],
        record["issues"],
    )
    assert all(value <= 0.02 for value in record["deviations"].values()), (
        shape,
        record["deviations"],
    )


# ----------------------------------------------------------------------------------------------- 6 complete check


def test_06_tree_attributes_complete_check() -> None:
    elements, _ = veg.build_vegetation_elements(
        [
            _tree_instance(1, (3.0, 4.0), "ellipsoid"),
            _tree_instance(2, (12.0, 4.0), "cone"),
        ],
        [],
    )
    scene = Scene()
    for element in elements:
        scene.add(element)

    check = check_tree_attributes_complete(OutdoorContext(scene=scene))
    assert check.passed is True, check.details
    assert check.score == 1.0
    assert check.metrics["incomplete"] == 0


# ----------------------------------------------------------------------------------------------- 7 TIN slivers


def test_07_tin_slivers() -> None:
    # Two clean triangles plus one flat needle (< 0.5 deg, longest edge 2 m).
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 3.0, 0.0],
            [1.0, 3.0, 0.0],
            [0.0, 4.0, 0.0],
            [3.0, 0.0, 0.0],
            [5.0, 0.0, 0.0],
            [4.0, 0.005, 0.0],
        ]
    )
    triangles = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    info = tin_slivers(vertices, triangles)
    assert info["triangles"] == 3
    assert info["slivers"] == 1
    assert info["indices"] == [2]

    # A vertical step strip: 1 cm in plan, 0.15 m high -> steep, not a sliver.
    step_vertices = np.array(
        [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.0, 0.15], [0.01, 0.0, 0.15]]
    )
    step_triangles = np.array([[0, 1, 2], [1, 3, 2]])
    step = tin_slivers(step_vertices, step_triangles)
    assert step["slivers"] == 0

    scene = Scene()
    scene.add(
        TerrainElement(
            params=TerrainParams(
                vertices=[
                    (0.0, 0.0, 0.0),
                    (10.0, 0.0, 0.013),
                    (10.0, 10.0, 0.004),
                    (0.0, 10.0, -0.007),
                ],
                triangles=[(0, 1, 2), (0, 2, 3)],
            ),
            param_origin={"vertices": ParamOrigin.MEASURED},
        )
    )
    check = check_tin_slivers(OutdoorContext(scene=scene))
    assert check.passed is True, check.details
    assert check.score == 1.0
    assert check.metrics["slivers"] == 0


# ----------------------------------------------------------------------------------------------- 8 DXF XDATA


def test_08_dxf_attribute_xdata(tmp_path: Path) -> None:
    entity = {
        "type": "lwpolyline",
        "closed": True,
        "elevation": 0.0,
        "points": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)],
        "_element_id": "e1",
        "_ifc_class": "IfcWall",
        "_ifc_guid": "x",
        "_attributes": {"Hoehe_m": 2.5, "Typ": "A"},
    }
    doc = _doc({"S-TEST": [entity]}, tmp_path / "attributes.dxf")
    (polyline,) = [item for item in doc.modelspace() if item.dxftype() == "LWPOLYLINE"]
    assert read_element_attributes(polyline) == {"Hoehe_m": "2.50", "Typ": "A"}
    assert ATTRIBUTE_APP_ID == "SAMCLOUD_ATTR"


# ----------------------------------------------------------------------------------------------- 9 TREE DXF


def test_09_tree_dxf_without_measured_trunk() -> None:
    element = _element(_tree(3, trunk=None))
    entities = veg.to_dxf_entities([element], FRAME)
    inserts = {item["name"]: item for item in entities["S-TREE"]}

    assert set(inserts) == {"TREE", "TREE_STEM", "TREE_CROWN"}
    attributes = inserts["TREE"]["attributes"]
    assert attributes["STAMM"] == "STAMM=~0.23 m"
    assert attributes["TRUNK_SRC"] == "ASSUMED"
    assert float(attributes["TRUNK_H"]) > 0.0
    assert float(attributes["CROWN_H"]) > 0.0


# ----------------------------------------------------------------------------------------------- 10 export coverage


def test_10_export_attribute_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from assistant_outdoor_synthetic import copy_project
    from samcloud.drone.run_environment import write_cad_exports

    monkeypatch.setenv("SAMCLOUD_TEST_WORKDIR", str(tmp_path / "workdir"))
    project = copy_project(tmp_path)
    with (project / "products" / "environment" / "cache" / "scene.pkl").open(
        "rb"
    ) as handle:
        data = pickle.load(handle)
    scene, dxf_result = data["scene"], data["dxf"]
    frame = LocalFrame(tuple(scene.settings.origin_offset))

    ifc_path, dxf_path = tmp_path / "outdoor.ifc", tmp_path / "outdoor.dxf"
    write_cad_exports(scene, dxf_result, frame, load_drone_config(), ifc_path, dxf_path)
    coverage = export_attribute_coverage(scene, ifc_path, dxf_path)

    problems = {
        category: {
            "ifc_share": row["ifc_share"],
            "dxf_share": row["dxf_share"],
            "unmapped": row["unmapped"],
            "ifc_missing": row["ifc_missing"],
            "dxf_missing": row["dxf_missing"],
        }
        for category, row in coverage.items()
        if row["ifc_share"] != 1.0 or row["dxf_share"] != 1.0 or row["unmapped"]
    }
    assert not problems, problems


# ----------------------------------------------------------------------------------------------- 11 supplement


def _wall_scene(*, terrain: bool) -> Scene:
    scene = Scene()
    scene.settings.origin_offset = OFFSET
    wall = WallElement(
        params=WallParams(
            start=(0.0, 0.0),
            end=(4.0, 0.0),
            thickness=0.25,
            height=2.7,
            function=WallFunction.EXTERIOR,
            load_bearing=Tristate.TRUE,
        )
    )
    scene.add(wall)
    window_opening = OpeningElement(
        params=OpeningParams(
            host_wall_id=wall.id,
            position_along_axis=0.8,
            width=1.2,
            height=1.4,
            sill_height=0.9,
            reveal_depth=0.2,
        )
    )
    door_opening = OpeningElement(
        params=OpeningParams(
            host_wall_id=wall.id,
            position_along_axis=2.6,
            width=0.9,
            height=2.1,
            sill_height=0.0,
            reveal_depth=0.2,
        )
    )
    scene.add(window_opening)
    scene.add(door_opening)
    scene.add(
        WindowElement(
            params=WindowParams(
                opening_id=window_opening.id, operation=WindowOperation.FIXED
            )
        )
    )
    scene.add(
        DoorElement(
            params=DoorParams(
                opening_id=door_opening.id,
                operation=DoorOperation.SINGLE_SWING_RIGHT,
                swing_side=Side.RIGHT,
                glazed=True,
            )
        )
    )
    if terrain:
        scene.add(
            TerrainElement(
                params=TerrainParams(
                    vertices=[
                        (-5.0, -5.0, 0.0),
                        (15.0, -5.0, 0.0),
                        (15.0, 10.0, 0.05),
                        (-5.0, 10.0, 0.05),
                    ],
                    triangles=[(0, 1, 2), (0, 2, 3)],
                ),
                param_origin={"vertices": ParamOrigin.MEASURED},
            )
        )
    return scene


def test_11_outdoor_attribute_supplement(tmp_path: Path) -> None:
    import ifcopenshell
    import ifcopenshell.util.element as element_util

    outdoor = ifcopenshell.open(
        str(write_ifc(_wall_scene(terrain=True), tmp_path / "outdoor.ifc").path)
    )

    window_psets = element_util.get_psets(outdoor.by_type("IfcWindow")[0])
    assert "SAMcloud_Window" in window_psets, list(window_psets)
    assert {
        "Breite_m",
        "Hoehe_m",
        "Bruestungshoehe_m",
        "Leibungstiefe_m",
        "Oeffnungsart",
    } <= set(window_psets["SAMcloud_Window"])

    door_psets = element_util.get_psets(outdoor.by_type("IfcDoor")[0])
    assert "SAMcloud_Door" in door_psets, list(door_psets)
    assert {"Breite_m", "Anschlagseite", "Verglast"} <= set(door_psets["SAMcloud_Door"])

    wall_psets = element_util.get_psets(outdoor.by_type("IfcWall")[0])
    assert "SAMcloud_Wall" in wall_psets, list(wall_psets)
    assert {"Laenge_m", "Dicke_m", "Hoehe_m", "Tragend"} <= set(
        wall_psets["SAMcloud_Wall"]
    )

    indoor = ifcopenshell.open(
        str(write_ifc(_wall_scene(terrain=False), tmp_path / "indoor.ifc").path)
    )
    for product in list(indoor.by_type("IfcWindow")) + list(indoor.by_type("IfcWall")):
        psets = element_util.get_psets(product)
        assert "SAMcloud_Window" not in psets, (product.is_a(), psets)
        assert "SAMcloud_Wall" not in psets, (product.is_a(), psets)


# ----------------------------------------------------------------------------------------------- 12 shrubs


def test_12_detect_shrubs_bush_and_green_roof() -> None:
    rng = np.random.default_rng(112)
    lawn = np.column_stack(
        [
            rng.uniform(0.0, 6.0, 400),
            rng.uniform(0.0, 4.0, 400),
            rng.uniform(0.0, 0.05, 400),
        ]
    )
    gx, gy = np.meshgrid(np.linspace(-1.0, 1.0, 20), np.linspace(-0.75, 0.75, 15))
    bush = np.column_stack(
        [10.0 + gx.ravel(), 10.0 + gy.ravel(), rng.uniform(0.5, 1.4, gx.size)]
    )

    xyz = np.vstack([lawn, bush])
    classes = np.full(len(xyz), LOW_VEGETATION, dtype=np.uint16)
    shrubs = detect_shrubs(PointSet(xyz=xyz, classes=classes), _dtm_flat)
    assert len(shrubs) == 1, [s.height_m for s in shrubs]
    assert shrubs[0].height_m == pytest.approx(1.3, abs=0.2)

    roof = np.column_stack(
        [rng.uniform(0.0, 3.0, 200), rng.uniform(0.0, 3.0, 200), np.full(200, 10.0)]
    )
    roof_classes = np.full(len(roof), LOW_VEGETATION, dtype=np.uint16)
    assert detect_shrubs(PointSet(xyz=roof, classes=roof_classes), _dtm_flat) == []

    bush_classes = np.full(len(bush), LOW_VEGETATION, dtype=np.uint16)
    assert (
        detect_shrubs(
            PointSet(xyz=bush, classes=bush_classes), _dtm_flat, raised_min_m=None
        )
        == []
    )


# ----------------------------------------------------------------------------------------------- 13 shrub body


def test_13_shrub_mesh_dome() -> None:
    angle = math.radians(30.0)
    long_axis = np.array([math.cos(angle), math.sin(angle)])
    short_axis = np.array([-math.sin(angle), math.cos(angle)])
    centre = np.array([5.0, 6.0])
    corners = [
        tuple(centre + s_long * 2.0 * long_axis + s_short * 0.5 * short_axis)
        for s_long, s_short in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]

    vertices, _triangles = shrub_mesh(corners, 1.0, 1.5)
    points = np.asarray(vertices, dtype=float)
    assert points[:, 2].min() == pytest.approx(1.0, abs=1e-9)
    assert points[:, 2].max() == pytest.approx(2.5, abs=1e-9)
    assert len(np.unique(np.round(points[:, 2], 6))) > 2  # not a prism
    assert np.ptp(points[:, :2] @ long_axis) == pytest.approx(4.0, abs=0.01)
    assert np.ptp(points[:, :2] @ short_axis) == pytest.approx(1.0, abs=0.01)

    element = ShrubElement(
        params=ShrubParams(outline=corners, base_z=1.0, height=1.5),
        param_origin={
            "outline": ParamOrigin.MEASURED,
            "base_z": ParamOrigin.MEASURED,
            "height": ParamOrigin.MEASURED,
        },
    )
    pset, _ = shrub_props(element, (0.0, 0.0, 0.0))
    assert pset["Breite_m"] == pytest.approx(1.0)
    assert pset["Laenge_m"] == pytest.approx(4.0)
    assert pset["Volumen_m3"] < pset["Grundflaeche_m2"] * 1.5
