# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Unit tests for parametric fixture reconstruction (samcloud.bim.object_models.fixtures)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.geometry import box as shapely_box

from samcloud.bim.object_models.fixtures import FIXTURES, fit_fixture
from samcloud.bim.room_objects.ceiling import DISPLAY_NAMES

FOOTPRINT = shapely_box(-1.5, -1.5, 1.5, 1.5)


# ----------------------------------------------------------------------------------------------------------------------
# deterministic synthetic scan helpers (3-8 mm noise, partial coverage, outliers)
# ----------------------------------------------------------------------------------------------------------------------

def _add_noise_and_outliers(
    rng: np.random.Generator,
    pts: np.ndarray,
    *,
    noise: float = 0.005,
    outliers: int = 0,
    drop_side_frac: float = 0.0,
) -> np.ndarray:
    if drop_side_frac > 0.0 and len(pts) > 20:
        x0, x1 = float(pts[:, 0].min()), float(pts[:, 0].max())
        cut_x = x1 - drop_side_frac * (x1 - x0)
        pts = pts[pts[:, 0] <= cut_x]
    noisy = pts + rng.normal(0.0, noise, pts.shape)
    if outliers > 0 and len(noisy) >= 4:
        lo = noisy.min(axis=0) - 0.45
        hi = noisy.max(axis=0) + 0.45
        lo[2] = max(0.0, lo[2])
        stray = rng.uniform(lo, hi, size=(outliers, 3))
        noisy = np.vstack((noisy, stray))
    return noisy


def _rect_patch(rng: np.random.Generator, origin: np.ndarray, u: np.ndarray, v: np.ndarray, density: float = 3500.0) -> np.ndarray:
    area = float(np.linalg.norm(np.cross(u, v)))
    n = max(int(area * density), 12)
    s, t = rng.random(n), rng.random(n)
    return origin + s[:, None] * u + t[:, None] * v


def _sample_box(
    rng: np.random.Generator,
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    z0: float,
    z1: float,
    *,
    yaw: float = 0.0,
    faces: tuple[str, ...] = ("top", "bottom", "front", "back", "left", "right"),
    density: float = 3500.0,
) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    ux = np.array([c * sx, s * sx, 0.0])
    vy = np.array([-s * sy, c * sy, 0.0])
    wz = np.array([0.0, 0.0, z1 - z0])
    base = np.array([cx, cy, z0]) - 0.5 * ux - 0.5 * vy
    parts: list[np.ndarray] = []
    if "bottom" in faces:
        parts.append(_rect_patch(rng, base, ux, vy, density))
    if "top" in faces:
        parts.append(_rect_patch(rng, base + wz, ux, vy, density))
    if "front" in faces:
        parts.append(_rect_patch(rng, base, ux, wz, density))
    if "back" in faces:
        parts.append(_rect_patch(rng, base + vy, ux, wz, density))
    if "left" in faces:
        parts.append(_rect_patch(rng, base, vy, wz, density))
    if "right" in faces:
        parts.append(_rect_patch(rng, base + ux, vy, wz, density))
    return np.vstack(parts)


def _sample_cone(
    rng: np.random.Generator,
    cx: float,
    cy: float,
    r0: float,
    r1: float,
    z0: float,
    z1: float,
    *,
    n_side: int = 320,
    bottom_cap: bool = False,
    top_cap: bool = False,
) -> np.ndarray:
    t = rng.random(n_side)
    ang = rng.random(n_side) * 2.0 * math.pi
    r = r0 + (r1 - r0) * t
    parts = [np.column_stack((cx + r * np.cos(ang), cy + r * np.sin(ang), z0 + t * (z1 - z0)))]
    for cap, rad, z_val in ((bottom_cap, r0, z0), (top_cap, r1, z1)):
        if cap and rad > 0.0:
            n_cap = max(int(math.pi * rad * rad * 4000.0), 40)
            rr = rad * np.sqrt(rng.random(n_cap))
            aa = rng.random(n_cap) * 2.0 * math.pi
            parts.append(np.column_stack((cx + rr * np.cos(aa), cy + rr * np.sin(aa), np.full(n_cap, z_val))))
    return np.vstack(parts)


def _sample_sphere_or_dome(
    rng: np.random.Generator,
    cx: float,
    cy: float,
    r: float,
    z0: float,
    z1: float,
    *,
    mode: str = "sphere",
    n_pts: int = 400,
) -> np.ndarray:
    if mode == "sphere":
        u = rng.uniform(-1.0, 1.0, n_pts)
        phi = rng.random(n_pts) * 2.0 * math.pi
        xy_r = r * np.sqrt(np.maximum(0.0, 1.0 - u * u))
        cz = 0.5 * (z0 + z1)
        rz = 0.5 * (z1 - z0)
        return np.column_stack((cx + xy_r * np.cos(phi), cy + xy_r * np.sin(phi), cz + rz * u))
    if mode == "dome_up":
        u = rng.uniform(0.0, 1.0, n_pts)
        phi = rng.random(n_pts) * 2.0 * math.pi
        xy_r = r * np.sqrt(np.maximum(0.0, 1.0 - u * u))
        return np.column_stack((cx + xy_r * np.cos(phi), cy + xy_r * np.sin(phi), z0 + u * (z1 - z0)))
    # dome_down: curved bottom, flat top at z1
    u = rng.uniform(0.0, 1.0, n_pts)
    phi = rng.random(n_pts) * 2.0 * math.pi
    xy_r = r * np.sqrt(np.maximum(0.0, 1.0 - u * u))
    return np.column_stack((cx + xy_r * np.cos(phi), cy + xy_r * np.sin(phi), z1 - u * (z1 - z0)))


def _solids_bounds(solids: list) -> tuple[float, float, float, float, float, float]:
    outlines = [s.outline().bounds for s in solids]
    return (
        min(b[0] for b in outlines),
        min(b[1] for b in outlines),
        max(b[2] for b in outlines),
        max(b[3] for b in outlines),
        min(s.z0 for s in solids),
        max(s.z1 for s in solids),
    )


# ----------------------------------------------------------------------------------------------------------------------
# registry and invalid inputs
# ----------------------------------------------------------------------------------------------------------------------

def test_registry_covers_all_ceiling_display_names() -> None:
    for eng, deu in DISPLAY_NAMES.items():
        assert eng.lower() in FIXTURES
        assert deu.lower() in FIXTURES


def test_empty_invalid_and_implausible_inputs_return_none() -> None:
    assert fit_fixture(np.empty((0, 3)), FOOTPRINT, "pendant light") is None
    assert fit_fixture(np.zeros((20, 2)), FOOTPRINT, "ceiling lamp") is None
    assert fit_fixture(np.zeros((4, 3)), FOOTPRINT, "spotlight") is None
    assert fit_fixture(np.full((30, 3), np.nan), FOOTPRINT, "plant") is None
    assert fit_fixture(np.ones((30, 3)), FOOTPRINT, "unknown_thing") is None

    rng = np.random.default_rng(99)
    huge_detector = _sample_cone(rng, 0.0, 0.0, 1.8, 1.8, 2.65, 2.70, bottom_cap=True)
    assert fit_fixture(huge_detector, FOOTPRINT, "smoke detector", ceiling_z=2.70) is None

    tiny_floor_lamp = _sample_cone(rng, 0.0, 0.0, 0.12, 0.12, 0.0, 0.07)
    assert fit_fixture(tiny_floor_lamp, FOOTPRINT, "floor lamp") is None


# ----------------------------------------------------------------------------------------------------------------------
# pendant lights
# ----------------------------------------------------------------------------------------------------------------------

def test_pendant_sphere_with_noise_and_prior_cord_canopy() -> None:
    rng = np.random.default_rng(101)
    shade = _sample_sphere_or_dome(rng, 0.02, -0.01, 0.165, 1.82, 2.15, mode="sphere", n_pts=450)
    pts = _add_noise_and_outliers(rng, shade, noise=0.005, outliers=12)
    solids = fit_fixture(pts, FOOTPRINT, "Pendelleuchte", ceiling_z=2.73)
    assert solids is not None and len(solids) <= 12
    shades = [s for s in solids if s.role == "shade"]
    assert len(shades) == 1 and shades[0].kind == "ellipsoid"
    assert shades[0].source == "measured"
    assert shades[0].z0 == pytest.approx(1.82, abs=0.025)
    assert shades[0].z1 == pytest.approx(2.15, abs=0.025)
    b = shades[0].outline().bounds
    assert b[2] - b[0] == pytest.approx(0.33, abs=0.03)
    canopy = next(s for s in solids if s.role == "canopy")
    cord = next(s for s in solids if s.role == "cord")
    assert canopy.kind == "cylinder" and canopy.source == "prior" and canopy.z1 == pytest.approx(2.73, abs=0.01)
    assert cord.kind == "cylinder" and cord.source == "prior"


def test_pendant_cone_with_40pct_side_missing() -> None:
    rng = np.random.default_rng(102)
    shade = _sample_cone(rng, 0.0, 0.0, 0.23, 0.07, 1.94, 2.21, n_side=420)
    canopy = _sample_cone(rng, 0.0, 0.0, 0.065, 0.065, 2.75, 2.78, n_side=60, bottom_cap=True)
    pts = _add_noise_and_outliers(rng, np.vstack((shade, canopy)), noise=0.006, drop_side_frac=0.40)
    solids = fit_fixture(pts, FOOTPRINT, "pendant light", ceiling_z=2.78)
    assert solids is not None and len(solids) <= 12
    shades = [s for s in solids if s.role == "shade"]
    assert len(shades) == 1 and shades[0].kind == "cone"
    b = shades[0].outline().bounds
    assert b[2] - b[0] == pytest.approx(0.46, abs=0.03)
    assert shades[0].z0 == pytest.approx(1.94, abs=0.025)


def test_pendant_cylinder_dome_and_box_shapes() -> None:
    rng = np.random.default_rng(103)
    cyl = _add_noise_and_outliers(rng, _sample_cone(rng, 0.0, 0.0, 0.14, 0.14, 1.88, 2.18, n_side=360), noise=0.004)
    s_cyl = fit_fixture(cyl, FOOTPRINT, "pendant light", ceiling_z=2.70)
    assert s_cyl is not None and any(s.role == "shade" and s.kind == "cylinder" for s in s_cyl)

    dome_pts = _add_noise_and_outliers(rng, _sample_sphere_or_dome(rng, 0.0, 0.0, 0.21, 1.90, 2.11, mode="dome_up", n_pts=400), noise=0.004)
    s_dome = fit_fixture(dome_pts, FOOTPRINT, "pendant light", ceiling_z=2.70)
    assert s_dome is not None and any(s.role == "shade" and s.kind == "dome" for s in s_dome)

    yaw = math.radians(23.0)
    box_pts = _add_noise_and_outliers(rng, _sample_box(rng, 0.0, 0.0, 0.34, 0.22, 1.95, 2.17, yaw=yaw), noise=0.004)
    s_box = fit_fixture(box_pts, FOOTPRINT, "pendant light", ceiling_z=2.70)
    assert s_box is not None
    shade_box = next(s for s in s_box if s.role == "shade")
    assert shade_box.kind == "box" and shade_box.yaw == pytest.approx(yaw, abs=0.09)


def test_pendant_multi_lamp_bar() -> None:
    rng = np.random.default_rng(104)
    bar = _sample_box(rng, 0.0, 0.0, 1.12, 0.09, 2.71, 2.75, yaw=math.radians(14.0), faces=("bottom", "front", "back", "left", "right"))
    c, s = math.cos(math.radians(14.0)), math.sin(math.radians(14.0))
    shades = [
        _sample_cone(rng, offset * c, offset * s, 0.11, 0.06, 1.92, 2.14, n_side=180)
        for offset in (-0.42, 0.0, 0.42)
    ]
    pts = _add_noise_and_outliers(rng, np.vstack((bar, *shades)), noise=0.005, outliers=10)
    solids = fit_fixture(pts, FOOTPRINT, "pendant light", ceiling_z=2.75)
    assert solids is not None and len(solids) <= 12
    assert any(sol.role == "bar" and sol.kind == "box" for sol in solids)
    assert sum(1 for sol in solids if sol.role == "shade") == 3


def test_pendant_half_sphere_completed_to_ceiling() -> None:
    rng = np.random.default_rng(116)
    half = _sample_sphere_or_dome(rng, 0.0, 0.0, 0.18, 1.82, 2.00, mode="dome_down", n_pts=320)
    pts = _add_noise_and_outliers(rng, half, noise=0.004, outliers=6)

    solids = fit_fixture(pts, FOOTPRINT, "Pendelleuchte", ceiling_z=2.70)
    assert solids is not None and len(solids) <= 12
    shades = [s for s in solids if s.role == "shade"]
    assert len(shades) == 2 and all(s.kind == "dome" for s in shades)
    lower = next(s for s in shades if not s.up)
    upper = next(s for s in shades if s.up)
    assert lower.source == "measured" and upper.source == "prior"
    assert lower.z0 == pytest.approx(1.82, abs=0.025)
    assert lower.z1 == pytest.approx(2.00, abs=0.025)
    assert upper.z0 == pytest.approx(lower.z1, abs=1e-6)
    assert upper.z1 == pytest.approx(2.18, abs=0.03)
    b = upper.outline().bounds
    assert b[2] - b[0] == pytest.approx(0.36, abs=0.03)

    solids_low_ceil = fit_fixture(pts, FOOTPRINT, "Pendelleuchte", ceiling_z=2.10)
    assert solids_low_ceil is not None
    upper_clamped = next(s for s in solids_low_ceil if s.role == "shade" and s.up)
    assert upper_clamped.kind == "dome" and upper_clamped.source == "prior"
    assert upper_clamped.z1 == pytest.approx(2.10, abs=1e-6)
    assert max(s.z1 for s in solids_low_ceil) <= 2.10 + 1e-6


# ----------------------------------------------------------------------------------------------------------------------
# ceiling lamps, spotlights, detectors, grilles, projector
# ----------------------------------------------------------------------------------------------------------------------

def test_round_ceiling_lamp_underside_only_with_40pct_missing() -> None:
    rng = np.random.default_rng(105)
    # Only underside curved diffuser + rim visible at ceiling 2.68 m
    dome_pts = _sample_sphere_or_dome(rng, 0.03, -0.02, 0.24, 2.61, 2.68, mode="dome_down", n_pts=450)
    pts = _add_noise_and_outliers(rng, dome_pts, noise=0.004, outliers=8, drop_side_frac=0.40)
    solids = fit_fixture(pts, FOOTPRINT, "Deckenleuchte", ceiling_z=2.68)
    assert solids is not None and len(solids) <= 12
    assert any(s.kind == "dome" for s in solids)
    x0, y0, x1, y1, z0, z1 = _solids_bounds(solids)
    assert x1 - x0 == pytest.approx(0.48, abs=0.03)
    assert y1 - y0 == pytest.approx(0.48, abs=0.03)
    assert z1 == pytest.approx(2.68, abs=0.02)
    assert z0 == pytest.approx(2.61, abs=0.025)


def test_rectangular_ceiling_panel_underside_only() -> None:
    rng = np.random.default_rng(106)
    yaw = math.radians(17.0)
    panel = _sample_box(rng, 0.0, 0.0, 1.18, 0.34, 2.65, 2.69, yaw=yaw, faces=("bottom",))
    pts = _add_noise_and_outliers(rng, panel, noise=0.004, outliers=6)
    solids = fit_fixture(pts, FOOTPRINT, "ceiling lamp", ceiling_z=2.69)
    assert solids is not None and len(solids) == 1
    p = solids[0]
    assert p.kind == "box" and p.sx == pytest.approx(1.18, abs=0.03) and p.sy == pytest.approx(0.34, abs=0.03)
    assert p.yaw == pytest.approx(yaw, abs=0.07)
    assert p.z1 == pytest.approx(2.69, abs=0.02)


def test_track_lighting_system() -> None:
    rng = np.random.default_rng(107)
    rail = _sample_box(rng, 0.0, 0.0, 1.24, 0.06, 2.66, 2.70, faces=("bottom", "front", "back"))
    heads = [_sample_cone(rng, x, 0.0, 0.045, 0.045, 2.52, 2.65, n_side=100, bottom_cap=True) for x in (-0.45, 0.0, 0.45)]
    pts = _add_noise_and_outliers(rng, np.vstack((rail, *heads)), noise=0.004)
    solids = fit_fixture(pts, FOOTPRINT, "ceiling lamp", ceiling_z=2.70)
    assert solids is not None and len(solids) <= 12
    assert any(s.role == "track" and s.kind == "box" for s in solids)
    assert sum(1 for s in solids if s.role == "head") == 3


def test_spotlight_recessed_and_surface_mounted() -> None:
    rng = np.random.default_rng(108)
    recessed = _sample_cone(rng, 0.0, 0.0, 0.062, 0.062, 2.62, 2.64, n_side=80, bottom_cap=True)
    s_rec = fit_fixture(_add_noise_and_outliers(rng, recessed, noise=0.003), FOOTPRINT, "Spot", ceiling_z=2.64)
    assert s_rec is not None and len(s_rec) == 2
    assert s_rec[0].kind == "extrusion" and s_rec[0].role == "trim"
    assert s_rec[1].role == "body" and s_rec[1].z1 == pytest.approx(2.64, abs=0.02)

    surface = _sample_cone(rng, 0.0, 0.0, 0.068, 0.042, 2.51, 2.64, n_side=160, bottom_cap=True)
    s_surf = fit_fixture(_add_noise_and_outliers(rng, surface, noise=0.004), FOOTPRINT, "Aufbauspot", ceiling_z=2.64)
    assert s_surf is not None and len(s_surf) <= 2
    assert s_surf[0].kind == "cone" and s_surf[0].z0 == pytest.approx(2.51, abs=0.025)


def test_smoke_detector_and_sprinkler() -> None:
    rng = np.random.default_rng(109)
    det = _sample_cone(rng, 0.0, 0.0, 0.062, 0.062, 2.69, 2.72, n_side=100)
    det_cap = _sample_sphere_or_dome(rng, 0.0, 0.0, 0.052, 2.67, 2.69, mode="dome_down", n_pts=100)
    pts = _add_noise_and_outliers(rng, np.vstack((det, det_cap)), noise=0.003, outliers=5, drop_side_frac=0.40)
    solids = fit_fixture(pts, FOOTPRINT, "Rauchmelder", ceiling_z=2.72)
    assert solids is not None and len(solids) == 2
    assert solids[0].kind == "cylinder" and solids[1].kind == "dome"
    b = _solids_bounds(solids)
    assert b[2] - b[0] == pytest.approx(0.124, abs=0.025)
    assert b[5] == pytest.approx(2.72, abs=0.02)

    spr = _sample_cone(rng, 0.0, 0.0, 0.032, 0.032, 2.68, 2.72, n_side=80, bottom_cap=True)
    s_spr = fit_fixture(_add_noise_and_outliers(rng, spr, noise=0.003), FOOTPRINT, "Sprinklerkopf", ceiling_z=2.72)
    assert s_spr is not None and len(s_spr) == 2
    assert s_spr[0].kind == "cylinder" and s_spr[1].kind == "dome"

    c_fix = _sample_cone(rng, 0.0, 0.0, 0.15, 0.15, 2.65, 2.70, n_side=180, bottom_cap=True)
    s_fix = fit_fixture(_add_noise_and_outliers(rng, c_fix, noise=0.004), FOOTPRINT, "Deckenobjekt", ceiling_z=2.70)
    assert s_fix is not None and 1 <= len(s_fix) <= 12


def test_ventilation_grille_ceiling_and_wall() -> None:
    rng = np.random.default_rng(110)
    yaw = math.radians(12.0)
    ceil_grille = _sample_box(rng, 0.0, 0.0, 0.48, 0.34, 2.67, 2.70, yaw=yaw, faces=("bottom", "front", "back", "left", "right"))
    solids_c = fit_fixture(_add_noise_and_outliers(rng, ceil_grille, noise=0.004), FOOTPRINT, "Lüftungsgitter", ceiling_z=2.70)
    assert solids_c is not None and len(solids_c) <= 12
    assert solids_c[0].kind == "extrusion" and solids_c[0].role == "frame"
    assert any(s.role == "louver" and s.kind == "box" for s in solids_c)
    bc = _solids_bounds(solids_c)
    assert bc[5] == pytest.approx(2.70, abs=0.02)

    wall_grille = _sample_box(rng, 0.0, 0.0, 0.44, 0.03, 2.12, 2.38, yaw=0.0, faces=("front", "top", "bottom", "left", "right"))
    solids_w = fit_fixture(_add_noise_and_outliers(rng, wall_grille, noise=0.004), FOOTPRINT, "ventilation grille", facing_deg=270.0)
    assert solids_w is not None and len(solids_w) <= 12
    assert sum(1 for s in solids_w if s.role == "frame") == 4
    assert any(s.role == "louver" for s in solids_w)
    bw = _solids_bounds(solids_w)
    assert bw[2] - bw[0] == pytest.approx(0.44, abs=0.03)
    assert bw[5] - bw[4] == pytest.approx(0.26, abs=0.03)


def test_projector() -> None:
    rng = np.random.default_rng(111)
    body = _sample_box(rng, 0.0, 0.0, 0.36, 0.27, 2.36, 2.48, yaw=math.radians(8.0))
    pts = _add_noise_and_outliers(rng, body, noise=0.004, outliers=6)
    solids = fit_fixture(pts, FOOTPRINT, "Beamer", ceiling_z=2.72, facing_deg=270.0)
    assert solids is not None and len(solids) <= 12
    assert solids[0].kind == "extrusion" and solids[0].role == "body"
    assert any(s.role == "lens" and s.kind == "ellipsoid" for s in solids)
    assert any(s.role == "mount" and s.kind == "cylinder" for s in solids)


# ----------------------------------------------------------------------------------------------------------------------
# floor, table, wall lamps
# ----------------------------------------------------------------------------------------------------------------------

def test_floor_lamp_with_occluded_base_table_lamp_and_wall_lamp() -> None:
    rng = np.random.default_rng(112)
    pole = _sample_cone(rng, 0.0, 0.0, 0.018, 0.018, 0.42, 1.38, n_side=90)
    shade = _sample_cone(rng, 0.0, 0.0, 0.21, 0.13, 1.38, 1.69, n_side=260)
    pts = _add_noise_and_outliers(rng, np.vstack((pole, shade)), noise=0.005, outliers=8)
    solids = fit_fixture(pts, FOOTPRINT, "Stehleuchte")
    assert solids is not None and len(solids) <= 12
    base = next(s for s in solids if s.role == "base")
    assert base.source == "prior" and base.z0 == 0.0
    assert any(s.role == "pole" and s.kind == "cylinder" for s in solids)
    assert any(s.role == "shade" and s.kind == "cone" for s in solids)
    assert _solids_bounds(solids)[5] == pytest.approx(1.69, abs=0.03)

    t_base = _sample_cone(rng, 0.0, 0.0, 0.075, 0.075, 0.74, 0.78, n_side=80, top_cap=True)
    t_stem = _sample_cone(rng, 0.0, 0.0, 0.018, 0.018, 0.78, 0.94, n_side=50)
    t_shade = _sample_cone(rng, 0.0, 0.0, 0.14, 0.09, 0.94, 1.14, n_side=180)
    s_tab = fit_fixture(_add_noise_and_outliers(rng, np.vstack((t_base, t_stem, t_shade)), noise=0.004), FOOTPRINT, "Tischleuchte")
    assert s_tab is not None and any(s.role == "shade" for s in s_tab)
    bt = _solids_bounds(s_tab)
    assert bt[4] == pytest.approx(0.74, abs=0.025) and bt[5] == pytest.approx(1.14, abs=0.025)

    w_bracket = _sample_box(rng, 0.0, 0.11, 0.12, 0.02, 1.62, 1.76, faces=("front", "left", "right"))
    w_shade = _sample_cone(rng, 0.0, -0.02, 0.09, 0.06, 1.64, 1.84, n_side=160)
    s_wall = fit_fixture(_add_noise_and_outliers(rng, np.vstack((w_bracket, w_shade)), noise=0.004), FOOTPRINT, "Wandleuchte", facing_deg=270.0)
    assert s_wall is not None and any(s.role == "shade" for s in s_wall)


# ----------------------------------------------------------------------------------------------------------------------
# displays: TV, monitor, laptop
# ----------------------------------------------------------------------------------------------------------------------

def test_displays_tv_monitor_and_laptop() -> None:
    rng = np.random.default_rng(113)
    # Wall TV (front face only, rotated 18 deg, outliers)
    yaw_tv = math.radians(18.0)
    tv = _sample_box(rng, 0.0, 0.0, 1.24, 0.04, 1.05, 1.75, yaw=yaw_tv, faces=("front", "top", "left", "right"))
    s_tv = fit_fixture(_add_noise_and_outliers(rng, tv, noise=0.005, outliers=10), FOOTPRINT, "Fernseher", facing_deg=288.0)
    assert s_tv is not None and len(s_tv) == 5
    scr = next(s for s in s_tv if s.role == "screen")
    assert scr.kind == "box" and scr.sx == pytest.approx(1.24, abs=0.03)
    assert scr.z0 == pytest.approx(1.05, abs=0.025) and scr.z1 == pytest.approx(1.75, abs=0.025)

    # Monitor with stand and foot
    m_scr = _sample_box(rng, 0.0, 0.0, 0.58, 0.035, 0.88, 1.23, faces=("front", "top", "bottom", "left", "right"))
    m_pole = _sample_cone(rng, 0.0, 0.04, 0.024, 0.024, 0.77, 0.88, n_side=50)
    m_foot = _sample_box(rng, 0.0, 0.02, 0.24, 0.17, 0.74, 0.765, faces=("top", "front", "left", "right"))
    s_mon = fit_fixture(_add_noise_and_outliers(rng, np.vstack((m_scr, m_pole, m_foot)), noise=0.004), FOOTPRINT, "Monitor", facing_deg=270.0)
    assert s_mon is not None and len(s_mon) == 3
    assert {s.role for s in s_mon} == {"screen", "stand", "base"}
    bm = _solids_bounds(s_mon)
    assert bm[2] - bm[0] == pytest.approx(0.58, abs=0.03)
    assert bm[4] == pytest.approx(0.74, abs=0.025) and bm[5] == pytest.approx(1.23, abs=0.025)

    # Laptop
    l_base = _sample_box(rng, 0.0, 0.0, 0.34, 0.23, 0.74, 0.76, faces=("top", "front", "left", "right"))
    l_lid = _sample_box(rng, 0.0, 0.11, 0.34, 0.015, 0.76, 0.98, faces=("front", "top", "left", "right"))
    s_lap = fit_fixture(_add_noise_and_outliers(rng, np.vstack((l_base, l_lid)), noise=0.003), FOOTPRINT, "Notebook", facing_deg=270.0)
    assert s_lap is not None and len(s_lap) == 2
    assert {s.role for s in s_lap} == {"base", "screen"}
    bl = _solids_bounds(s_lap)
    assert bl[2] - bl[0] == pytest.approx(0.34, abs=0.03)
    assert bl[5] - bl[4] == pytest.approx(0.24, abs=0.03)


# ----------------------------------------------------------------------------------------------------------------------
# plant and carton / suitcase
# ----------------------------------------------------------------------------------------------------------------------

def test_plant_pot_stem_and_multiple_ellipsoids() -> None:
    rng = np.random.default_rng(114)
    pot = _sample_cone(rng, 0.0, 0.0, 0.12, 0.17, 0.0, 0.34, n_side=200)
    stem = _sample_cone(rng, 0.0, 0.0, 0.022, 0.022, 0.34, 0.62, n_side=70)
    lobes = [
        _sample_sphere_or_dome(rng, -0.22, -0.08, 0.17, 0.62, 0.96, mode="sphere", n_pts=180),
        _sample_sphere_or_dome(rng, 0.22, 0.10, 0.16, 0.66, 0.98, mode="sphere", n_pts=180),
        _sample_sphere_or_dome(rng, 0.02, -0.03, 0.19, 0.98, 1.36, mode="sphere", n_pts=200),
    ]
    pts = _add_noise_and_outliers(rng, np.vstack((pot, stem, *lobes)), noise=0.006, outliers=10)
    solids = fit_fixture(pts, FOOTPRINT, "Pflanze")
    assert solids is not None and len(solids) <= 12
    assert solids[0].role == "pot" and solids[0].kind == "cone"
    crowns = [s for s in solids if s.role == "crown"]
    assert 1 <= len(crowns) <= 5 and all(s.kind == "ellipsoid" for s in crowns)
    bp = _solids_bounds(solids)
    assert bp[4] == pytest.approx(0.0, abs=0.01)
    assert bp[5] == pytest.approx(1.36, abs=0.03)

    # Single compact spherical crown plant
    p_pot = _sample_cone(rng, 0.0, 0.0, 0.11, 0.15, 0.0, 0.28, n_side=160)
    p_crown = _sample_sphere_or_dome(rng, 0.0, 0.0, 0.22, 0.28, 0.72, mode="sphere", n_pts=260)
    s_single = fit_fixture(_add_noise_and_outliers(rng, np.vstack((p_pot, p_crown)), noise=0.005), FOOTPRINT, "plant")
    assert s_single is not None
    assert sum(1 for s in s_single if s.role == "crown") == 1


def test_carton_rotated_and_with_open_lid() -> None:
    rng = np.random.default_rng(115)
    yaw = math.radians(28.0)
    closed = _sample_box(rng, 0.0, 0.0, 0.54, 0.38, 0.0, 0.31, yaw=yaw, faces=("top", "front", "left", "right"))
    s_closed = fit_fixture(_add_noise_and_outliers(rng, closed, noise=0.005, outliers=8), FOOTPRINT, "Karton")
    assert s_closed is not None and len(s_closed) == 1
    b = s_closed[0]
    assert b.kind == "box" and b.sx == pytest.approx(0.54, abs=0.03) and b.sy == pytest.approx(0.38, abs=0.03)
    assert b.yaw == pytest.approx(yaw, abs=0.07)
    assert b.z0 == 0.0 and b.z1 == pytest.approx(0.31, abs=0.025)

    # Open carton with raised flap along +y edge
    open_body = _sample_box(rng, 0.0, 0.0, 0.52, 0.36, 0.0, 0.30, yaw=0.0, faces=("front", "back", "left", "right"))
    lid_flap = _sample_box(rng, 0.0, 0.17, 0.52, 0.02, 0.30, 0.52, yaw=0.0, faces=("front", "back", "top"))
    s_open = fit_fixture(_add_noise_and_outliers(rng, np.vstack((open_body, lid_flap)), noise=0.005), FOOTPRINT, "Karton")
    assert s_open is not None and len(s_open) == 2
    assert {s.role for s in s_open} == {"body", "lid"}
    body_solid = next(s for s in s_open if s.role == "body")
    lid_solid = next(s for s in s_open if s.role == "lid")
    assert body_solid.z1 == pytest.approx(0.30, abs=0.03)
    assert lid_solid.z1 == pytest.approx(0.52, abs=0.03)

    # Suitcase alias
    suitcase = _sample_box(rng, 0.0, 0.0, 0.68, 0.44, 0.0, 0.26, yaw=math.radians(-19.0))
    s_case = fit_fixture(_add_noise_and_outliers(rng, suitcase, noise=0.004), FOOTPRINT, "Koffer")
    assert s_case is not None and len(s_case) == 1
    assert s_case[0].kind == "box" and s_case[0].sx == pytest.approx(0.68, abs=0.03)
