# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""F1: rectified facade orthophotos (samcloud/buildings/facade_ortho.py)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from samcloud.buildings.facade_ortho import FacadeOrthoBuilder, blend_views, ortho_settings, write_overview


@dataclass(frozen=True)
class _Surface:
    building_id: int
    facade_index: int
    origin_xy: np.ndarray
    direction_xy: np.ndarray
    normal_xy: np.ndarray
    length: float
    z_min: float
    z_max: float
    polygon: Polygon


WINDOW = (2.2, 4.3, 1.1, 2.5)  # u0, u1, z0, z1 of a dark window on a 10 x 6 m facade at y = 0


def _surface(direction=(1.0, 0.0), origin=(0.0, 0.0)):
    return _Surface(building_id=3, facade_index=0, origin_xy=np.array(origin, float), direction_xy=np.array(direction, float),
                    normal_xy=np.array([0.0, -1.0]), length=10.0, z_min=0.0, z_max=6.0, polygon=box(0.0, 0.0, 10.0, 6.0))


def _render(camera, path, *, person=None):
    """Photo of the facade plane y = 0 (x 0..10, z 0..6): wall grey 170, window dark 25, sky 250; ``person`` = (x0, x1, z0, z1) red."""
    import cv2

    vv, uu = np.mgrid[0:camera.height, 0:camera.width]
    rays = np.stack(((uu + 0.5 - camera.cx) / camera.fx, (vv + 0.5 - camera.cy) / camera.fy, np.ones_like(uu, dtype=float)), axis=-1) @ camera.rotation
    t = -camera.center[1] / rays[..., 1]
    hit = camera.center[None, None, :] + rays * t[..., None]
    image = np.full((camera.height, camera.width, 3), 250, dtype=np.uint8)
    on = (hit[..., 0] >= 0) & (hit[..., 0] <= 10.0) & (hit[..., 2] >= 0) & (hit[..., 2] <= 6.0)
    image[on] = 170
    u0, u1, z0, z1 = WINDOW
    image[on & (hit[..., 0] > u0) & (hit[..., 0] < u1) & (hit[..., 2] > z0) & (hit[..., 2] < z1)] = 25
    if person is not None:
        x0, x1, pz0, pz1 = person
        image[on & (hit[..., 0] > x0) & (hit[..., 0] < x1) & (hit[..., 2] > pz0) & (hit[..., 2] < pz1)] = (40, 40, 220)  # BGR red
    cv2.imwrite(str(path), image)


def _views(tmp_path, eyes):
    from samcloud.tools.class_audit.cameras import look_at

    views = []
    for number, eye in enumerate(eyes, start=1):
        camera = look_at(eye, (5.0, 0.0, 3.0), (0, 0, 1), 60.0, 800, 600, f"flight/photo_{number}.jpg")
        path = tmp_path / f"photo_{number}.png"
        _render(camera, path)
        views.append(SimpleNamespace(camera=camera, name=camera.name, image_path=path, depth_path=None))
    return views


def _builder(tmp_path, views, **kwargs):
    cfg = {"pixel_m": 0.02, "privacy": False, "min_pixels_per_m": 5.0, "min_visible_share": 0.2, **kwargs.pop("cfg", {})}
    return FacadeOrthoBuilder(tmp_path, None, cfg, out_dir=tmp_path / "facades", views=views, transform=lambda p: np.asarray(p, dtype=float),
                              **kwargs)


def _model():
    return SimpleNamespace(vertices=np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 0.0, 6.0], [0.0, 0.0, 6.0]]))


def test_blend_prefers_the_best_view_and_fades_at_footprint_edges():
    shape = (20, 30)
    red, blue = np.zeros((*shape, 3), np.uint8), np.zeros((*shape, 3), np.uint8)
    red[..., 0], blue[..., 2] = 200, 200
    m1, m2 = np.ones(shape, bool), np.zeros(shape, bool)
    m2[:, 10:] = True
    rgb, seen, count, best = blend_views([red, blue], [np.full(shape, 1.0), np.full(shape, 0.5)], [m1, m2], sharpness=4.0, feather_px=0)
    assert seen.all() and count[0, 0] == 1 and count[0, 25] == 2
    assert rgb[5, 25, 0] > 180 and rgb[5, 25, 2] < 20  # weight 1 : 0.0625 -> the frontal / close view dominates
    assert (best[:, :10] == 0).all()
    # a pixel only seen by a view at the very edge of its footprint still gets that view (no hole)
    m3 = np.zeros(shape, bool)
    m3[5, 5] = True
    rgb, seen, _count, _best = blend_views([blue], [np.ones(shape)], [m3], feather_px=12)
    assert seen[5, 5] and rgb[5, 5, 2] == 200


def test_facade_ortho_is_metric_and_written_with_its_transform(tmp_path):
    views = _views(tmp_path, [(5.0, -14.0, 3.0), (2.0, -13.0, 4.0), (8.0, -15.0, 2.5)])
    builder = _builder(tmp_path, views)
    orthos = builder.build(_model(), [_surface()])
    builder.close()
    ortho = orthos[0]
    assert ortho.cell == pytest.approx(0.02) and ortho.shape == (300, 500)
    assert len(ortho.view_names) == 3 and ortho.valid.mean() > 0.95
    # the dark window lands where it is on the facade (u, z) -> pixel (col = u / cell, row = (z_max - z) / cell)
    u0, u1, z0, z1 = WINDOW
    c0, r1 = (int(v) for v in ortho.facade_to_pixel(u0 + 0.1, z0 + 0.1))
    c1, r0 = (int(v) for v in ortho.facade_to_pixel(u1 - 0.1, z1 - 0.1))
    assert ortho.rgb[r0:r1, c0:c1].mean() < 45
    assert ortho.rgb[:, : int(u0 / 0.02) - 10].mean() == pytest.approx(170, abs=12)
    dark = ortho.rgb[..., 0] < 100
    cols, rows = np.nonzero(dark.T)
    assert cols.min() * 0.02 == pytest.approx(u0, abs=0.06) and (cols.max() + 1) * 0.02 == pytest.approx(u1, abs=0.06)
    assert 6.0 - (rows.max() + 1) * 0.02 == pytest.approx(z0, abs=0.06)
    # PNG (RGBA) + JSON next to it, the JSON maps image pixels to local coordinates
    import cv2

    png = tmp_path / "facades" / "building-3_facade-0.png"
    meta = json.loads((tmp_path / "facades" / "building-3_facade-0.json").read_text(encoding="utf-8"))
    image = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
    assert image.shape == (300, 500, 4) and meta["width_px"] == 500 and meta["pixel_m"] == pytest.approx(0.02)
    assert meta["mirrored"] is False
    matrix = np.asarray(meta["image_to_local"])
    corner = matrix @ np.array([250.0, 150.0, 1.0])  # image centre -> local (x, y, z)
    assert corner == pytest.approx([5.0, 0.0, 3.0], abs=1e-6)
    assert [v["name"] for v in meta["views"]] == ortho.view_names and builder.report["written"] == 1
    page = write_overview(tmp_path / "facades", builder.written, {"building-3_facade-0": [{"kind": "window", "u0": u0, "u1": u1, "z0": z0, "z1": z1}]})
    assert "building-3_facade-0.png" in page.read_text(encoding="utf-8") and "<rect" in page.read_text(encoding="utf-8")


def test_mirrored_facade_is_stored_as_seen_from_outside(tmp_path):
    views = _views(tmp_path, [(5.0, -14.0, 3.0)])
    surface = _surface(direction=(-1.0, 0.0), origin=(10.0, 0.0))  # u runs right-to-left for a viewer at y < 0
    builder = _builder(tmp_path, views)
    ortho = builder.build(_model(), [surface])[0]
    assert ortho.mirrored
    meta = json.loads((tmp_path / "facades" / "building-3_facade-0.json").read_text(encoding="utf-8"))
    assert meta["mirrored"] is True
    import cv2

    image = cv2.imread(str(tmp_path / "facades" / "building-3_facade-0.png"), cv2.IMREAD_UNCHANGED)
    dark = np.nonzero((image[..., 0] < 100).any(axis=0))[0]
    # in the stored image the window is at x 2.2 .. 4.3 m from the left, as a viewer outside sees it
    assert dark.min() * 0.02 == pytest.approx(WINDOW[0], abs=0.06) and (dark.max() + 1) * 0.02 == pytest.approx(WINDOW[1], abs=0.06)
    point = np.asarray(meta["image_to_local"]) @ np.array([dark.min() + 0.5, 150.0, 1.0])
    assert point[0] == pytest.approx(WINDOW[0], abs=0.06)  # the transform follows the flip


def test_privacy_is_applied_and_fail_closed(tmp_path):
    views = _views(tmp_path, [(5.0, -14.0, 3.0), (3.0, -14.0, 3.0)])
    calls = []

    def blur(view, image):
        calls.append(view.name)
        out = image.copy()
        out[...] = 90  # stands for the pixelated image
        return out

    builder = _builder(tmp_path, views, cfg={"privacy": True}, privacy=blur)
    ortho = builder.build(_model(), [_surface()])[0]
    assert sorted(calls) == sorted(v.name for v in views)
    assert int(np.median(ortho.rgb[ortho.valid])) == 90  # only blurred photos reach the ortho
    # no valid mask for any photo -> no image at all
    closed = _builder(tmp_path / "x", views, cfg={"privacy": True}, privacy=lambda view, image: None)
    (tmp_path / "x").mkdir()
    assert closed.build(_model(), [_surface()]) == {}
    assert closed.report["views_without_privacy_mask"] == 2 and closed.report["written"] == 0
    assert not (tmp_path / "x" / "facades").exists()


def test_settings_defaults():
    cfg = ortho_settings({"pixel_m": "0.03", "windows": {"enabled": False}})
    assert cfg["pixel_m"] == 0.03 and cfg["privacy"] is True and cfg["windows"] == {"enabled": False}
