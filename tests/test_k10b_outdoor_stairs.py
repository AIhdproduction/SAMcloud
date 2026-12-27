# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Outdoor stairs (samcloud/outdoor_model/stairs.py): detection with evidence, IFC (IfcStair + flights + Pset), DXF S-STAIR."""

from __future__ import annotations

import math

import ezdxf
import ifcopenshell
import ifcopenshell.util.element as element_util
import numpy as np
import pytest

from samcloud.drone.contracts import LocalFrame
from samcloud.outdoor_model import stairs

ORIGIN = (2_600_000.0, 1_200_000.0, 450.0)
FRAME = LocalFrame(ORIGIN)


def stair_cloud(angle_deg=30.0, n=5, riser=0.16, tread=0.30, width=1.5, step=0.03, noise=0.005, seed=1, lead=1.2, top=1.2):
    """Synthetic flight: ``n`` risers, ``n - 1`` treads; class 105 on the stair body, class 2 ground before / after."""
    rng = np.random.default_rng(seed)
    s = np.arange(-lead, (n - 1) * tread + top, step)
    t = np.arange(-width / 2.0, width / 2.0 + 1e-9, step)
    gs, gt = np.meshgrid(s, t, indexing="ij")
    gs, gt = gs.ravel(), gt.ravel()
    z = riser * np.clip(np.floor(gs / tread + 1e-9) + 1, 0, n) + rng.normal(0.0, noise, len(gs))
    a = math.radians(angle_deg)
    d = np.array([math.cos(a), math.sin(a)])
    normal = np.array([-d[1], d[0]])
    xy = np.array([10.0, 20.0]) + gs[:, None] * d + gt[:, None] * normal
    classes = np.where((gs >= 0.0) & (gs < (n - 1) * tread), 105, 2)
    return np.column_stack([xy, z]), classes.astype(np.uint16)


def _angle_diff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _one_stair(angle=30.0, **kw):
    xyz, classes = stair_cloud(angle, **kw)
    result = stairs.detect_stairs(xyz, classes, config={})
    assert len(result.elements) == 1, result.report
    return result.elements[0]


# ------------------------------------------------------------------------------------------------ 1. detection


@pytest.mark.parametrize("angle", [0.0, 30.0, 117.0, 250.0])
def test_synthetic_flight_is_measured(angle):
    element = _one_stair(angle)
    p = element.params
    assert p.step_count == 5
    assert p.riser_height == pytest.approx(0.16, abs=0.01)
    assert p.tread_length == pytest.approx(0.30, abs=0.02)
    assert p.width == pytest.approx(1.5, abs=0.10)
    assert _angle_diff(float(p.direction), angle) <= 5.0
    assert p.base_offset == pytest.approx(0.0, abs=0.02)  # foot level = the ground before the first riser
    assert element.evidence["outdoor"] is True and element.evidence["source"] in ("points", "terrain")
    assert element.evidence["points"] > 100 and element.evidence["riser_std_m"] < 0.01
    assert all(origin.value == "measured" for origin in element.param_origin.values())
    foot = np.array(p.start)  # the foot of the first riser lies on the generated axis start (10, 20)
    assert np.hypot(*(foot - np.array([10.0, 20.0]))) < 0.15


def test_flight_without_class_is_found_on_the_terrain():
    xyz, _classes = stair_cloud(75.0)
    result = stairs.detect_stairs(xyz, None, config={})
    assert len(result.elements) == 1
    assert result.elements[0].evidence["source"] == "terrain"
    assert result.elements[0].params.step_count == 5


def test_descending_orientation_climbs_uphill():
    xyz, classes = stair_cloud(40.0)
    xyz[:, 2] = -xyz[:, 2]  # the same flight seen from the top: the direction of climb turns round
    element = stairs.detect_stairs(xyz, classes, config={}).elements[0]
    assert element.params.step_count == 5
    assert _angle_diff(float(element.params.direction), 40.0 + 180.0) <= 5.0


def test_stable_ids_and_config_gates():
    xyz, classes = stair_cloud(10.0)
    first = stairs.detect_stairs(xyz, classes, config={}).elements[0].id
    assert stairs.detect_stairs(xyz, classes, config={}).elements[0].id == first
    assert stairs.detect_stairs(xyz, classes, config={"stairs": {"min_risers": 6}}).elements == []
    assert stairs.detect_stairs(xyz, classes, config={"stairs": {"enabled": False}}).elements == []
    assert stairs.detect_stairs(xyz, classes, config={"stairs": {"min_width_m": 2.0}}).elements == []


def test_no_candidates_is_not_an_error():
    assert stairs.detect_stairs(np.zeros((0, 3)), None, config={}).elements == []
    assert stairs.detect_stairs(np.array([[0.0, 0.0, 0.0]] * 10), np.zeros(10), config={}).report["count"] == 0


# ------------------------------------------------------------------------------------------------ 2. no stair without evidence


def _plane(z_of, n=60_000, seed=3, size=10.0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0.0, size, (n, 2))
    return np.column_stack([xy, z_of(xy, rng)])


@pytest.mark.parametrize("with_class", [False, True])
def test_ramp_curb_and_noise_are_no_stairs(with_class):
    ramp = _plane(lambda xy, rng: 0.08 * xy[:, 0] + rng.normal(0.0, 0.005, len(xy)))
    curb = _plane(lambda xy, rng: np.where(xy[:, 0] > 5.0, 0.15, 0.0) + rng.normal(0.0, 0.005, len(xy)))
    noise = _plane(lambda xy, rng: rng.normal(0.0, 0.05, len(xy)))
    for cloud in (ramp, curb, noise):
        classes = np.full(len(cloud), 105, dtype=np.uint16) if with_class else None
        result = stairs.detect_stairs(cloud, classes, config={})
        assert result.elements == [], result.report


def test_two_risers_are_below_the_default_evidence():
    xyz, classes = stair_cloud(20.0, n=2)
    assert stairs.detect_stairs(xyz, classes, config={}).elements == []
    assert len(stairs.detect_stairs(xyz, classes, config={"stairs": {"min_risers": 2}}).elements) == 1


def test_inconsistent_risers_are_no_stair():
    xyz, classes = stair_cloud(20.0, n=5)
    s = (xyz[:, :2] - np.array([10.0, 20.0])) @ np.array([math.cos(math.radians(20)), math.sin(math.radians(20))])
    xyz[s >= 0.6, 2] += 0.07 * (s[s >= 0.6] < 0.9)  # one riser 7 cm too high, the next 7 cm too low: std > 2.5 cm
    assert stairs.detect_stairs(xyz, classes, config={}).elements == []


# ------------------------------------------------------------------------------------------------ 3. IFC


def _scene(elements):
    from samcloud.outdoor_model.scene import assemble_scene

    return assemble_scene(elements, frame=FRAME)


def _export_ifc(scene, path):
    from samcloud.bim.core.ifc.writer import write_ifc

    write_ifc(scene, path)
    return ifcopenshell.open(str(path))


def test_ifc_export_has_stair_flight_and_pset(tmp_path):
    element = _one_stair(30.0)
    model = _export_ifc(_scene([element]), tmp_path / "stairs.ifc")
    ifc_stairs = model.by_type("IfcStair")
    assert len(ifc_stairs) == 1
    stair = ifc_stairs[0]
    assert len(model.by_type("IfcStairFlight")) >= 1
    assert element_util.get_container(stair).is_a("IfcSite")
    psets = element_util.get_psets(stair)
    values = psets["SAMcloud_Stair"]
    for name in ("Stufenanzahl", "Auftritte_Anzahl", "Steigung_m", "Auftritt_m", "Breite_m", "Laufrichtung_Grad", "Lauflaenge_m",
                 "Hoehe_m", "Fusshoehe_LN02", "LV95_E", "LV95_N"):
        assert name in values, name
    assert values["Stufenanzahl"] == 5 and values["Auftritte_Anzahl"] == 4
    assert values["Steigung_m"] == pytest.approx(0.16, abs=0.01)
    assert values["Auftritt_m"] == pytest.approx(0.30, abs=0.02)
    assert values["Breite_m"] == pytest.approx(1.5, abs=0.10)
    assert values["Lauflaenge_m"] == pytest.approx(1.2, abs=0.08)
    assert values["Hoehe_m"] == pytest.approx(0.8, abs=0.05)
    assert values["Fusshoehe_LN02"] == pytest.approx(ORIGIN[2], abs=0.05)
    assert values["LV95_E"] == pytest.approx(ORIGIN[0] + 10.0, abs=0.15)
    assert values["LV95_N"] == pytest.approx(ORIGIN[1] + 20.0, abs=0.15)
    assert _angle_diff(values["Laufrichtung_Grad"], 30.0) <= 5.0
    assert "Qto_SAMcloud_Stair" in psets and "SAMcloud_Herkunft" in psets
    assert psets["SAMcloud_Herkunft"]["Source"] == "MEASURED" and psets["SAMcloud_Herkunft"]["Points"] > 100
    flight = model.by_type("IfcStairFlight")[0]
    assert flight.NumberOfRisers == 5 and flight.NumberOfTreads == 4
    assert str(stair.Name).lower().startswith("treppe")


def test_indoor_stair_export_is_unchanged(tmp_path):
    from samcloud.bim.core.model import Scene, StairElement, StairParams, Storey

    scene = Scene(storeys={"s0": Storey(id="s0", name="EG", elevation=0.0, height=2.8)})
    scene.add(StairElement(
        id="indoor-stair", storey_id="s0", name="Indoor",
        params=StairParams(start=(0.0, 0.0), direction=0.0, width=1.0, step_count=16, riser_height=0.175, tread_length=0.28)))
    model = _export_ifc(scene, tmp_path / "indoor.ifc")
    stair = model.by_type("IfcStair")[0]
    assert element_util.get_container(stair).is_a("IfcBuildingStorey")
    psets = element_util.get_psets(stair)
    assert "SAMcloud_Stair" not in psets and "SAMcloud_Herkunft" not in psets
    assert model.by_type("IfcStairFlight")[0].NumberOfRisers == 16
    assert model.by_type("IfcStair")[0].Tag == "indoor-stair"


# ------------------------------------------------------------------------------------------------ 4. DXF + consistency


def _exports(tmp_path, elements):
    from samcloud.drone.run_environment import write_cad_exports
    from samcloud.outdoor_model.scene import assemble_dxf

    scene = _scene(elements)
    entities = {"stairs": stairs.to_dxf_entities(elements, FRAME, language="de")}
    dxf = assemble_dxf(entities, FRAME, {})
    write_cad_exports(scene, dxf, FRAME, {"dxf": {}}, tmp_path / "o.ifc", tmp_path / "o.dxf")
    return scene, tmp_path / "o.dxf", tmp_path / "o.ifc"


def test_dxf_layer_has_tread_lines_arrow_label_and_ids(tmp_path):
    element = _one_stair(30.0)
    _scene_obj, dxf_path, _ifc = _exports(tmp_path, [element])
    msp = ezdxf.readfile(str(dxf_path)).modelspace()
    layer = msp.query('*[layer=="S-STAIR"]')
    lines = [e for e in layer if e.dxftype() == "LINE"]
    outlines = [e for e in layer if e.dxftype() == "LWPOLYLINE" and e.closed]
    texts = [e for e in layer if e.dxftype() == "TEXT"]
    treads = element.params.step_count - 1
    # tread lines + 1 walking line + 2 arrow head lines
    assert len(lines) == treads + 1 + 2
    assert len(outlines) == 1 and len(texts) == 1
    assert texts[0].dxf.text in ("Treppe 5 Stg. 16/30 cm", "Stairs 5 risers 16/30 cm")  # follows the language of the app
    tread_lines = [e for e in lines if abs(e.dxf.start.z - e.dxf.end.z) < 1e-6 and
                   abs(math.hypot(e.dxf.end.x - e.dxf.start.x, e.dxf.end.y - e.dxf.start.y) - element.params.width) < 0.01]
    assert len(tread_lines) == treads
    arrow_head = [e for e in lines if e not in tread_lines and e.dxf.start.z == e.dxf.end.z]
    assert len(arrow_head) == 2  # head lines at the top level; the walking line climbs
    walking = [e for e in lines if e.dxf.end.z - e.dxf.start.z > 0.5]
    assert len(walking) == 1
    for entity in layer:  # every entity is linked to the IFC stair
        xdata = entity.get_xdata("SAMCLOUD")
        assert xdata[0].value == element.id and xdata[1].value == "IfcStair"
    assert abs(walking[0].dxf.start.x - (ORIGIN[0] + 10.0)) < 0.2  # LV95 coordinates


def test_english_label():
    element = _one_stair(0.0)
    assert stairs.label_text(element, "en") == "Stairs 5 risers 16/30 cm"
    assert stairs.label_text(element, "de") == "Treppe 5 Stg. 16/30 cm"


def test_dxf_ifc_count_consistency_has_no_deviation(tmp_path):
    from samcloud.drone.qa_cad import count_consistency

    first = _one_stair(30.0)
    second = _one_stair(200.0)
    second.params = second.params.model_copy(update={"start": (first.params.start[0] + 8.0, first.params.start[1] + 5.0)})
    second.id = "stair-second"
    elements = [first, second]
    scene, dxf_path, ifc_path = _exports(tmp_path, elements)
    counts = stairs.category_counts(list(scene.elements.values()))
    assert counts == {"stair": 2}
    results = count_consistency(counts, dxf_path, ifc_path)
    row = next(r for r in results if r["rule"] == "15_count_stair")
    assert row["ok"] is True and row["value"] == {"scene": 2, "dxf": 2, "ifc": 2}, row
    assert not [r for r in results if r["rule"].startswith("15_") and not r["ok"]]


def test_count_consistency_detects_a_missing_dxf_stair(tmp_path):
    from samcloud.drone.qa_cad import count_consistency

    element = _one_stair(30.0)
    _scene_obj, dxf_path, ifc_path = _exports(tmp_path, [element])
    results = count_consistency({"stair": 2}, dxf_path, ifc_path)
    assert next(r for r in results if r["rule"] == "15_count_stair")["ok"] is False


def test_export_consistency_knows_the_stair_kind():
    from samcloud.assistant.export_consistency import outdoor_model_consistency

    element = _one_stair(30.0)
    result = outdoor_model_consistency(_scene([element]))
    assert result["counts"] == {"stair": 1}
    assert not [m for m in result["mismatches"] if m["kind"] == "stair"]


def test_config_block_defaults():
    from samcloud.drone.contracts import load_drone_config

    cfg = load_drone_config()["stairs"]
    assert cfg["enabled"] is True and cfg["min_risers"] == 3
    assert cfg["riser_m"] == [0.12, 0.20] and cfg["tread_m"] == [0.25, 0.40]
    assert stairs._cfg(None)["min_risers"] == 3


# ------------------------------------------------------------------------------------------------ 5. multi-flight stairs


def station_cloud(stations, angle_deg=30.0, riser=0.16, width=1.5, step=0.03, noise=0.005, seed=1, lead=1.2, top=1.2):
    """Synthetic stair body along explicit riser stations ``s`` (m from the foot): class 105 on the body, class 2 around."""
    rng = np.random.default_rng(seed)
    stations = np.asarray(stations, dtype=float)
    last = float(stations[-1])
    s = np.arange(-lead, last + top, step)
    t = np.arange(-width / 2.0, width / 2.0 + 1e-9, step)
    gs, gt = np.meshgrid(s, t, indexing="ij")
    gs, gt = gs.ravel(), gt.ravel()
    level = np.searchsorted(stations, gs, side="right").astype(float)  # risers at or before s
    z = riser * level + rng.normal(0.0, noise, len(gs))
    a = math.radians(angle_deg)
    d = np.array([math.cos(a), math.sin(a)])
    normal = np.array([-d[1], d[0]])
    xy = np.array([10.0, 20.0]) + gs[:, None] * d + gt[:, None] * normal
    classes = np.where((gs >= 0.0) & (gs < last), 105, 2)
    return np.column_stack([xy, z]), classes.astype(np.uint16)


def two_flight_stations(flights=(5, 6), tread=0.30, landing=1.50):
    """Riser stations of ``flights`` flights in one direction, joined by a flat ``landing`` at the arrival level."""
    stations: list[float] = []
    foot = 0.0
    for index, risers in enumerate(flights):
        stations.extend(foot + k * tread for k in range(risers))
        if index < len(flights) - 1:
            foot = stations[-1] + landing
    return stations


def _one_multi_flight_stair(**kw):
    xyz, classes = station_cloud(two_flight_stations(), **kw)
    result = stairs.detect_stairs(xyz, classes, config={})
    assert len(result.elements) == 1, result.report
    return result.elements[0]


def test_two_flights_across_a_landing_are_one_stair():
    element = _one_multi_flight_stair()
    p = element.params
    assert p.step_count == 11
    assert [flight.riser_count for flight in p.flights] == [5, 6]
    assert p.flights[0].landing_length == pytest.approx(1.50, abs=0.06)
    assert p.riser_height == pytest.approx(0.16, abs=0.01)
    assert p.tread_length == pytest.approx(0.30, abs=0.02)


def test_riser_stations_leave_the_landing_free():
    p = _one_multi_flight_stair().params
    stations = stairs.riser_stations(p)
    assert len(stations) == 11
    gaps = np.diff(stations)
    assert gaps[4] == pytest.approx(1.50, abs=0.06)  # between riser 4 and 5 of the first / second flight
    for index, gap in enumerate(gaps):
        if index != 4:
            assert gap == pytest.approx(p.tread_length, abs=0.02)


def test_dxf_tread_lines_skip_the_landing():
    element = _one_multi_flight_stair()
    p = element.params
    layer = stairs.to_dxf_entities([element], FRAME, language="de")[stairs.LAYER_STAIR]
    lines = [entity for entity in layer if entity["type"] == "line"]
    tread_lines = [
        entity for entity in lines
        if abs(entity["start"][2] - entity["end"][2]) < 1e-6
        and abs(math.hypot(entity["end"][0] - entity["start"][0], entity["end"][1] - entity["start"][1])
                - p.width) < 0.01
    ]
    assert p.step_count - 1 == 10
    assert len(tread_lines) == 10
    local = FRAME.from_lv95(np.array([[entity["start"][0], entity["start"][1], 0.0] for entity in tread_lines]))[:, :2]
    a = math.radians(float(p.direction))
    d = np.array([math.cos(a), math.sin(a)])
    positions = np.sort((local - np.array(p.start)) @ d)
    stations = stairs.riser_stations(p)
    landing_start, landing_end = stations[4], stations[5]
    for position in positions:  # no tread front line inside the landing
        assert not landing_start + 0.01 < position < landing_end - 0.01
    assert positions == pytest.approx(stations[:p.step_count - 1], abs=0.02)


def test_ifc_multi_flight_export_has_two_flights_and_landing_props(tmp_path):
    from samcloud.bim.core.model import TerrainElement, TerrainParams

    element = _one_multi_flight_stair()
    terrain = TerrainElement(params=TerrainParams(
        vertices=[(0.0, 0.0, -0.5), (30.0, 0.0, -0.5), (0.0, 40.0, -0.5)], triangles=[(0, 1, 2)]))
    model = _export_ifc(_scene([element, terrain]), tmp_path / "multi_stairs.ifc")
    assert len(model.by_type("IfcStair")) == 1
    assert len(model.by_type("IfcStairFlight")) == 2
    values = element_util.get_psets(model.by_type("IfcStair")[0])["SAMcloud_Stair"]
    assert values["Stufenanzahl"] == 11
    assert "Nasenueberstand_m" in values and "Podestdicke_m" in values


def test_one_stretched_tread_stays_a_single_flight():
    stations = [0.0]
    for k in range(7):  # 8 risers, one middle tread stretched to 0.42 m
        stations.append(stations[-1] + (0.42 if k == 3 else 0.30))
    xyz, classes = station_cloud(stations)
    result = stairs.detect_stairs(xyz, classes, config={})
    assert len(result.elements) == 1, result.report
    p = result.elements[0].params
    assert p.step_count == 8
    assert [flight.riser_count for flight in p.flights] == [8]


# ------------------------------------------------------------------------------------------------ 6. riser evidence (R8)


def test_terrain_stair_needs_riser_evidence():
    """A terrain flight whose stepped profile explains the points no better than a ramp (noisy slope) is no stair."""
    sharp, _ = stair_cloud(30.0, noise=0.01)
    blurred, _ = stair_cloud(30.0, riser=0.14, noise=0.05, width=2.0)
    found = stairs.detect_stairs(sharp, None, config={})
    assert len(found.elements) == 1 and found.elements[0].evidence["source"] == "terrain"
    loose = {"stairs": {"terrain": {"max_step_fit_ratio": 9.0}}}
    assert len(stairs.detect_stairs(blurred, None, config=loose).elements) == 1  # the old gates alone accepted it
    gated = stairs.detect_stairs(blurred, None, config={})
    assert gated.elements == [] and gated.report["rejected"] >= 1


def test_class_stairs_skip_the_terrain_riser_gate():
    """Stairs-class clusters keep their semantic evidence; the ramp-ratio gate is for the terrain source only."""
    xyz, classes = stair_cloud(30.0, riser=0.14, noise=0.05, width=2.0)
    found = stairs.detect_stairs(xyz, classes, config={})
    assert [e.evidence["source"] for e in found.elements] == ["points"]
