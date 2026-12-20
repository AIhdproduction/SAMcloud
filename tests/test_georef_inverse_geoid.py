# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Geoid-aware inverse georeference (class audit) and depth-map lookup regression tests.

The class audit's ``frame_transform`` must invert the export's forward path
(``enu_to_target`` with the compound CRS ``EPSG:2056+5728`` = LV95 + LN02 geoid).
The old inverse used a plain ``EPSG:2056 -> EPSG:4978`` step, which treats the LN02
orthometric height as an ellipsoidal height and misses the ~47 m geoid undulation
in Switzerland. ``read_depth`` / ``find_depth_map`` must additionally handle the
gzipped COLMAP depth maps (``.geometric.bin.gz``) written per drone flight folder.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest
from pyproj import Transformer

from samcloud.colmap.plane_fill import write_colmap_array
from samcloud.pointcloud.georeference import (
    enu_to_target,
    export_target_crs,
    strict_transformer,
)
from samcloud.tools.class_audit.cameras import (
    View,
    frame_transform,
    georef_inverse,
    read_depth,
)
from samcloud.tools.class_audit.common import find_depth_map, project_layout

# LV95 easting / northing plus LN02 (orthometric) height of the synthetic georeference origin.
ANCHOR = np.array([2709160.0, 1240000.0, 450.0])


def _synthetic_lv95_project(tmp_path: Path) -> tuple[Path, dict, View]:
    """Project with products/georeference.json: ENU frame anchored at ANCHOR, one view at the origin."""
    lon0, lat0, h0 = strict_transformer(
        export_target_crs("EPSG:2056"), "EPSG:4979"
    ).transform(*ANCHOR.tolist(), errcheck=True)
    lat, lon = np.deg2rad(lat0), np.deg2rad(lon0)
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.array(
        [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)]
    )
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    origin_ecef = np.array(
        Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True).transform(
            lon0, lat0, h0, errcheck=True
        )
    )
    georef = {
        "scale": 1.0,
        "rotation": np.array([east, north, up]).T.tolist(),
        "translation": origin_ecef.tolist(),
        "pairs": 3,
        "residual_m": {"mean": 0.0, "p95": 0.0, "max": 0.0},
    }
    project = tmp_path / "proj"
    (project / "products").mkdir(parents=True)
    (project / "products" / "georeference.json").write_text(
        json.dumps(georef), encoding="utf-8"
    )
    view = View(0, "v0.JPG", np.eye(3), np.zeros(3), 100.0, 100.0, 50.0, 50.0, 100, 100)
    return project, georef, view


def test_class_audit_lv95_ln02_to_ecef_round_trip_includes_geoid(
    tmp_path: Path,
) -> None:
    project, georef, view = _synthetic_lv95_project(tmp_path)
    # Fixture sanity: the geoid-aware forward path maps the ENU origin back onto ANCHOR.
    assert enu_to_target(np.zeros((1, 3)), georef, "EPSG:2056")[0] == pytest.approx(
        ANCHOR, abs=2e-3
    )

    enu = np.array([[0, 0, 0], [12, -5, 2], [-8, 7, 1]], float)
    lv95 = enu_to_target(enu, georef, "EPSG:2056")
    transform, desc = frame_transform(lv95, [view], project, log=lambda *_: None)
    assert transform is not None
    assert "EPSG:2056+5728" in desc

    recovered = transform(lv95)
    # PROJ's LV95/somerc inverse consistency measured on this machine is ~1.0-1.3 mm in
    # E/N across Switzerland, so the 3D/horizontal tolerance is 2 mm; height is exact
    # (<1 um). Do not tighten this to 1 mm and do not weaken the height assertion.
    assert abs(recovered[:, 2] - enu[:, 2]).max() < 1e-3  # height: this is the bug
    assert abs(recovered - enu).max() < 2e-3


def test_class_audit_old_2056_to_4978_inverse_would_be_about_47_m_off(
    tmp_path: Path,
) -> None:
    project, georef, view = _synthetic_lv95_project(tmp_path)
    point = ANCHOR[None, :]
    transform, _ = frame_transform(point, [view], project, log=lambda *_: None)
    assert transform is not None
    fixed = transform(point)  # ENU/camera frame of the synthetic georeference

    # The old inverse path: plain EPSG:2056 -> EPSG:4978, i.e. the LN02 height is fed
    # to the geocentric conversion as if it were an ellipsoidal height.
    old_ecef = Transformer.from_crs("EPSG:2056", "EPSG:4978", always_xy=True).transform(
        point[:, 0], point[:, 1], point[:, 2]
    )
    old = georef_inverse(georef)(np.column_stack(old_ecef))

    # The missing geoid undulation is ~47.2 m at ANCHOR (measured on this machine).
    assert abs(fixed[0, 2] - old[0, 2]) > 40.0
    # The geoid is the vertical issue: the horizontal difference stays tiny.
    assert np.linalg.norm(fixed[0, :2] - old[0, :2]) < 0.01


def test_class_audit_local_frame_stays_identity(tmp_path: Path) -> None:
    project = tmp_path / "proj"
    (project / "products").mkdir(parents=True)  # no georeference.json
    view = View(0, "v0.JPG", np.eye(3), np.zeros(3), 100.0, 100.0, 50.0, 50.0, 100, 100)

    sample = np.array([[0.0, 0.0, 0.0], [1.0, 0.5, 0.2]])
    before = sample.copy()
    transform, desc = frame_transform(sample, [view], project, log=lambda *_: None)
    assert transform is None
    assert desc == "identity (cloud overlaps the camera centres)"
    np.testing.assert_array_equal(sample, before)  # identity: the inputs are unchanged

    far = sample + np.array([1000.0, 0.0, 0.0])
    before_far = far.copy()
    transform, desc = frame_transform(far, [view], project, log=lambda *_: None)
    assert transform is None
    assert desc == "identity (no georeference available)"
    np.testing.assert_array_equal(far, before_far)

    # frame_transform must never create a georeference as a side effect.
    assert not (project / "products" / "georeference.json").exists()


def test_class_audit_depth_loader_reads_bin_and_bin_gz_from_subfolders(
    tmp_path: Path,
) -> None:
    project = tmp_path / "depthproj"
    (project / "processing_cache" / "dense" / "sparse").mkdir(parents=True)
    depth_maps = project / "processing_cache" / "dense" / "stereo" / "depth_maps"
    (depth_maps / "flight_a").mkdir(parents=True)
    (depth_maps / "flight_b").mkdir(parents=True)

    arr_bin = np.arange(12, dtype=np.float32).reshape(3, 4)
    write_colmap_array(depth_maps / "flight_a" / "plain.JPG.geometric.bin", arr_bin)

    arr_gz = (np.arange(12, dtype=np.float32) + 100).reshape(3, 4).astype(np.float32)
    plain = tmp_path / "gz_source.geometric.bin"
    write_colmap_array(plain, arr_gz)
    with gzip.open(depth_maps / "flight_b" / "gz.JPG.geometric.bin.gz", "wb") as handle:
        handle.write(plain.read_bytes())

    layout = project_layout(project)
    assert layout.depth_dir == depth_maps.resolve()

    p_bin = layout.depth_path("flight_a/plain.JPG")
    assert (
        p_bin is not None and p_bin.is_file() and p_bin.name.endswith(".geometric.bin")
    )
    np.testing.assert_array_equal(read_depth(p_bin), arr_bin)

    p_gz = layout.depth_path("flight_b/gz.JPG")
    assert p_gz is not None and p_gz.name.endswith(".geometric.bin.gz")
    np.testing.assert_array_equal(read_depth(p_gz), arr_gz)

    # Bare names fall back to the one-level sub-folder scan (drone flights).
    assert layout.depth_path("plain.JPG") == p_bin
    assert layout.depth_path("gz.JPG") == p_gz

    assert layout.depth_path("missing.JPG") is None
    assert find_depth_map(None, "x") is None

    # A direct .bin wins over a same-named .gz in the same folder.
    with gzip.open(
        depth_maps / "flight_a" / "plain.JPG.geometric.bin.gz", "wb"
    ) as handle:
        handle.write(plain.read_bytes())
    assert layout.depth_path("flight_a/plain.JPG") == p_bin

    # A name with a folder part must not trigger the sub-folder scan.
    assert layout.depth_path("nope/plain.JPG") is None
