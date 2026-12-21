# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Rule 12 (openings) speed-up: the wall bottom is taken once per wall and, when no opening reaches the wall bottom,
from the geometry without the (slow) boolean opening subtraction.  The findings must be identical to the original rule
(kept here verbatim as the reference), on synthetic IFCs with noise: walls off the terrain (ground from the wall),
openings above the bottom, a door opening from the wall bottom, openings without geometry, a window without opening."""

from __future__ import annotations

import json

import ifcopenshell.api
import numpy as np
import pytest

from samcloud.drone import qa_cad
from samcloud.drone.qa_cad import _TerrainSampler, _elements, _host_wall, _label_ifc, _result, _terrain_elements, _world_mesh
from test_drone_qa_cad import _add_terrain, _assign, _extrusion, _new_ifc, _save


def _reference_rule_openings(ifc, cfg):
    """The original rule 12 (before the speed-up), verbatim."""
    tol = float(cfg.get("openings", {}).get("door_bottom_tolerance_m", 0.20))
    min_sill = float(cfg.get("openings", {}).get("window_min_sill_m", 0.40))
    sampler = _TerrainSampler([m for m in (_world_mesh(t) for t in _terrain_elements(ifc)) if m is not None])
    offenders = []
    n_doors = n_windows = 0
    for element in _elements(ifc, "IfcDoor") + _elements(ifc, "IfcWindow"):
        is_door = element.is_a("IfcDoor")
        n_doors += is_door
        n_windows += not is_door
        fills = [r.RelatingOpeningElement for r in getattr(element, "FillsVoids", None) or []]
        host = None
        for opening in fills:
            host = host or _host_wall(opening)
        if not fills:
            offenders.append(f"{_label_ifc(element)}: fills no IfcOpeningElement")
        elif host is None:
            offenders.append(f"{_label_ifc(element)}: opening voids no wall")
        mesh = _world_mesh(element)
        if mesh is None:
            offenders.append(f"{_label_ifc(element)}: no geometry")
            continue
        verts = mesh[0]
        bottom = float(verts[:, 2].min())
        cx, cy = float(verts[:, 0].mean()), float(verts[:, 1].mean())
        ground = sampler.height(cx, cy)
        if ground is None and host is not None:
            wall_mesh = _world_mesh(host)
            ground = float(wall_mesh[0][:, 2].min()) if wall_mesh else None
        if ground is None:
            offenders.append(f"{_label_ifc(element)}: no ground reference")
            continue
        if is_door and abs(bottom - ground) > tol:
            offenders.append(f"{_label_ifc(element)}: bottom {bottom - ground:+.2f} m vs ground (tol {tol})")
        if not is_door and bottom - ground < min_sill:
            offenders.append(f"{_label_ifc(element)}: sill {bottom - ground:.2f} m < {min_sill}")
    return _result("12_openings", not offenders, {"doors": n_doors, "windows": n_windows},
                   f"door bottom within {tol} m of ground, sill >= {min_sill} m, filled voids in walls", offenders)


def _wall(f, body, x0, y0, z0, length, height, name="Wand"):
    wall = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcWall", name=name)
    _assign(f, body, wall, [_extrusion(f, body, x0, y0, z0, length, 0.3, height)], "SweptSolid")
    return wall


def _fill(f, body, wall, ifc_class, x0, y0, z0, dx, dz, *, opening_geometry=True, fills=True):
    element = ifcopenshell.api.run("root.create_entity", f, ifc_class=ifc_class, name=ifc_class[3:])
    _assign(f, body, element, [_extrusion(f, body, x0, y0 + 0.1, z0, dx, 0.1, dz)], "SweptSolid")
    if not fills:
        return element
    opening = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcOpeningElement", name="Oeffnung")
    if opening_geometry:
        _assign(f, body, opening, [_extrusion(f, body, x0, y0 - 0.05, z0, dx, 0.4, dz)], "SweptSolid")
    ifcopenshell.api.run("feature.add_feature", f, feature=opening, element=wall)
    ifcopenshell.api.run("feature.add_filling", f, opening=opening, element=element)
    return element


def _site(tmp_path, seed: int):
    """Terrain 0..20 m plus walls at x >= 40 m (off the terrain: the wall bottom is the ground)."""
    rng = np.random.default_rng(seed)
    f, body = _new_ifc()
    _add_terrain(f, body)
    # wall A: many windows above the bottom, sills around the limit (some fail, some pass), noisy positions
    za = 0.013 + 0.01 * rng.random()
    wall_a = _wall(f, body, 40.0, 3.0, za, 30.0, 6.0, "Fassade A")
    for i in range(14):
        sill = 0.25 + 0.05 * i + rng.uniform(-0.007, 0.007)
        _fill(f, body, wall_a, "IfcWindow", 40.5 + 2.0 * i + rng.uniform(0, 0.3), 3.0, za + sill, 1.1, 1.3)
    # wall B: a door whose opening starts at the wall bottom (the subtracted geometry decides), windows above
    zb = -0.21 + 0.01 * rng.random()
    wall_b = _wall(f, body, 40.0, 12.0, zb, 12.0, 4.0, "Fassade B")
    _fill(f, body, wall_b, "IfcDoor", 41.0 + rng.uniform(0, 0.2), 12.0, zb, 1.0, 2.1)
    _fill(f, body, wall_b, "IfcDoor", 44.0 + rng.uniform(0, 0.2), 12.0, zb + 0.6 + rng.uniform(0, 0.05), 1.0, 2.1)
    for i in range(4):
        _fill(f, body, wall_b, "IfcWindow", 46.0 + 1.5 * i, 12.0, zb + 0.9 + rng.uniform(-0.01, 0.01), 1.0, 1.2)
    # wall C: openings without geometry (conservative path), one window on the terrain (terrain ground)
    zc = 0.4 + 0.01 * rng.random()
    wall_c = _wall(f, body, 40.0, 20.0, zc, 8.0, 3.0, "Fassade C")
    for i in range(3):
        _fill(f, body, wall_c, "IfcWindow", 40.5 + 2.2 * i, 20.0, zc + 0.3 + 0.2 * i, 1.0, 1.0, opening_geometry=False)
    wall_t = _wall(f, body, 5.3, 5.7, 0.0, 6.0, 3.0, "Fassade T")
    _fill(f, body, wall_t, "IfcWindow", 6.1 + rng.uniform(0, 0.1), 5.7, 0.55, 1.0, 1.0)
    _fill(f, body, wall_t, "IfcDoor", 8.3, 5.7, 0.02, 0.9, 2.0)
    # a window that fills no opening
    _fill(f, body, wall_c, "IfcWindow", 70.0, 20.0, 1.0, 1.0, 1.0, fills=False)
    return _save(f, tmp_path, f"site_{seed}.ifc")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_fast_rule_12_is_identical_to_the_original(tmp_path, seed: int) -> None:
    ifc = ifcopenshell.open(str(_site(tmp_path, seed)))
    cfg = qa_cad._cfg(None)
    new, old = qa_cad._rule_openings(ifc, cfg), _reference_rule_openings(ifc, cfg)
    assert json.dumps(new, sort_keys=True, default=str) == json.dumps(old, sort_keys=True, default=str)
    assert not old["ok"] and len(old["offenders"]) >= 3  # the fixture exercises failing sills / doors / missing fills
    assert old["value"] == {"doors": 3, "windows": 23}


def test_wall_bottom_matches_the_subtracted_geometry(tmp_path) -> None:
    ifc = ifcopenshell.open(str(_site(tmp_path, 7)))
    for wall in ifc.by_type("IfcWall"):
        full = _world_mesh(wall)
        assert qa_cad._wall_bottom(wall, {}) == (float(full[0][:, 2].min()) if full else None)


def test_each_wall_is_subtracted_at_most_once(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    ifc = ifcopenshell.open(str(_site(tmp_path, 4)))
    calls: list[tuple[str, bool]] = []
    original = qa_cad._world_mesh

    def counting(element, *, subtract_openings: bool = True):
        calls.append((element.is_a(), subtract_openings))
        return original(element, subtract_openings=subtract_openings)

    monkeypatch.setattr(qa_cad, "_world_mesh", counting)
    qa_cad._rule_openings(ifc, qa_cad._cfg(None))
    subtracted_walls = [kind for kind, subtract in calls if kind == "IfcWall" and subtract]
    # wall A: no opening reaches its bottom -> no subtraction; wall B (door from the bottom) and C (openings without
    # geometry) -> one subtraction each, although they host many fillings
    assert len(subtracted_walls) == 2
    assert sum(1 for kind, subtract in calls if kind == "IfcWall" and not subtract) == 3
