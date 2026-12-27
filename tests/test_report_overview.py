# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Overview picture of the processing protocol: the captured place, never islands of points, for every kind of project."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from samcloud.report import charts
from samcloud.report.collect import collect_protocol_data
from samcloud.report.i18n_text import Translator

FLAT, GRASS = (200, 60, 40), (40, 160, 60)


def _config(project: Path, class_set: str) -> None:
    project.mkdir(parents=True, exist_ok=True)
    (project / "project.samcloud.yml").write_text(
        f"project:\n  name: demo\nsettings:\n  classification:\n    class_set: {class_set}\n    engine: sam3\n", encoding="utf-8")
    (project / "reports").mkdir(exist_ok=True)
    (project / "reports" / "run_metrics.json").write_text(json.dumps({"settings": {"class_set": class_set}}), encoding="utf-8")


def _ortho(path: Path, boxes: list[tuple[int, int, int, int]], colour=FLAT, size=(1000, 800), pixel: float = 0.01) -> None:
    """RGBA ortho (height, width) with content in ``boxes`` (y0, y1, x0, x1)."""
    image = np.zeros((*size, 4), np.uint8)
    for y0, y1, x0, x1 in boxes:
        image[y0:y1, x0:x1] = (*colour, 255)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)
    (path.parent / "ortho.json").write_text(json.dumps({"pixel_size": pixel}), encoding="utf-8")


ISLANDS = [(100, 160, 20, 90), (500, 520, 600, 620), (900, 915, 100, 120), (20, 30, 500, 700)]


def _site(project: Path) -> None:
    import rasterio
    from rasterio.transform import from_origin

    path = project / "products" / "environment" / "ortho_rgb.tif"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.zeros((4, 300, 400), np.uint8)
    data[:, 20:280, 20:380] = np.array([*GRASS, 255])[:, None, None]
    with rasterio.open(path, "w", driver="GTiff", width=400, height=300, count=4, dtype="uint8", crs="EPSG:2056",
                       transform=from_origin(0, 0, 0.1, 0.1)) as target:
        target.write(data)
        target.colorinterp = [rasterio.enums.ColorInterp[name] for name in ("red", "green", "blue", "alpha")]


def _state(project: Path, *levels: tuple[str, str]) -> None:
    path = project / "products" / "dxf" / "state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"levels": [{"id": i, "name": n, "floor_z": 0.0, "ceiling_z": 2.5} for i, n in levels]}), encoding="utf-8")


def _overview(project: Path, out: Path) -> tuple[dict, np.ndarray]:
    title = collect_protocol_data(project, language="en").sections["title"].data
    path = charts.overview_chart(title, {}, project, out, Translator("en"))
    assert path is not None
    return title, np.asarray(Image.open(path).convert("RGB")).astype(int)


def _share(image: np.ndarray, colour: tuple[int, int, int]) -> float:
    return float((np.abs(image - np.array(colour)).max(axis=2) < 40).mean())


def test_a_storey_of_islands_is_not_the_overview_and_the_picture_is_cut_to_the_flat(tmp_path: Path) -> None:
    project = tmp_path / "flat"
    _config(project, "indoor")
    _state(project, ("level_1", "1"), ("level_2", "2"))
    _ortho(project / "products/ortho/level_1/ortho.png", ISLANDS)
    _ortho(project / "products/ortho/level_2/ortho.png", [(300, 700, 200, 600), (5, 12, 780, 790)])  # with one outlier
    title, image = _overview(project, tmp_path / "out")
    assert title["overview_image"] == "products/ortho/level_2/ortho.png"
    assert _share(image, FLAT) > 0.8  # the flat fills the picture
    assert image.shape[0] == pytest.approx(image.shape[1], rel=0.05)


def test_an_indoor_project_never_shows_the_surroundings(tmp_path: Path) -> None:
    project = tmp_path / "flat"
    _config(project, "indoor")
    _site(project)
    _ortho(project / "products/ortho/level_1/ortho.png", [(100, 900, 100, 700)])
    title, image = _overview(project, tmp_path / "out")
    assert title["overview_image"] == "products/ortho/level_1/ortho.png" and _share(image, GRASS) == 0


def test_outdoor_shows_the_orthophoto_and_several_storeys_are_all_shown(tmp_path: Path) -> None:
    drone = tmp_path / "drone"
    _config(drone, "outdoor")
    _site(drone)
    title, image = _overview(drone, tmp_path / "out1")
    assert title["overview_image"].endswith("ortho_rgb.tif") and _share(image, GRASS) > 0.8

    house = tmp_path / "house"
    _config(house, "indoor")
    _state(house, ("level_1", "EG"), ("level_2", "OG"))
    _ortho(house / "products/ortho/level_1/ortho.png", [(100, 900, 100, 700)], FLAT)
    _ortho(house / "products/ortho/level_2/ortho.png", [(100, 900, 100, 700)], GRASS)
    _ortho(house / "products/ortho/level_3/ortho.png", [(100, 900, 100, 700)], (30, 30, 220))  # left over, no storey any more
    title, image = _overview(house, tmp_path / "out2")
    assert title["overview_images"] == [f"products/ortho/level_{n}/ortho.png" for n in (1, 2)]
    assert _share(image, FLAT) > 0.15 and _share(image, GRASS) > 0.15 and _share(image, (30, 30, 220)) == 0


def test_inside_and_outside_shows_both(tmp_path: Path) -> None:
    project = tmp_path / "scan"
    _config(project, "indoor")
    _site(project)
    _ortho(project / "products/ortho/level_1/ortho.png", [(100, 900, 100, 700)])
    (project / "products" / "scan_views.json").write_text(json.dumps(
        {"stations": [{"scene": "indoor"}] * 4 + [{"scene": "outdoor"}] * 3}), encoding="utf-8")
    title, image = _overview(project, tmp_path / "out")
    assert len(title["overview_images"]) == 2 and _share(image, FLAT) > 0.1 and _share(image, GRASS) > 0.1


def _write_cloud(project: Path, xyz: np.ndarray, rgb: np.ndarray, codes: np.ndarray) -> None:
    from samcloud.classification.custom import cloud_classes
    from samcloud.classification.profiles import profile_for_engine
    from samcloud.engine.export_las import PLY_DTYPE

    known = list(profile_for_engine("sam3", "indoor", cloud_classes(project)).codes_for_scalar_classes())
    points = np.zeros(len(xyz), dtype=PLY_DTYPE)
    for axis, name in enumerate("xyz"):
        points[name] = xyz[:, axis]
    for channel, name in enumerate(("red", "green", "blue")):
        points[name] = rgb[:, channel]
    points["scalar_class"] = [known.index(code) for code in codes]
    kinds = {"<f4": "float", "|u1": "uchar", "<f8": "double", "<u2": "ushort", "<i4": "int", "<u4": "uint"}
    header = "".join(f"property {kinds[PLY_DTYPE[name].str]} {name}\n" for name in PLY_DTYPE.names)
    path = project / "products" / "classified" / "classified.ply"
    path.parent.mkdir(parents=True)
    path.write_bytes(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n{header}end_header\n".encode() + points.tobytes())


def test_without_an_ortho_the_flat_is_drawn_from_the_cloud_without_its_ceiling(tmp_path: Path) -> None:
    project = tmp_path / "flat"
    _config(project, "indoor")
    _ortho(project / "products/ortho/level_1/ortho.png", ISLANDS, (30, 30, 220))  # an ortho of islands counts as none
    rng = np.random.default_rng(1)
    n = 60_000
    floor = np.column_stack([rng.uniform(0, 8, n), rng.uniform(0, 5, n), rng.normal(0, 0.005, n)])
    ceiling = floor + (0, 0, 2.5)
    table = np.column_stack([rng.uniform(2, 3, 8000), rng.uniform(2, 3, 8000), rng.normal(0.75, 0.005, 8000)])
    outside = np.column_stack([rng.uniform(30, 32, 100), rng.uniform(30, 32, 100), rng.uniform(-3, 3, 100)])
    xyz = np.vstack([floor, ceiling, table, outside])
    counts = [len(floor), len(ceiling), len(table), len(outside)]
    rgb = np.repeat(np.array([FLAT, (240, 240, 0), GRASS, (30, 30, 220)]), counts, axis=0)
    _write_cloud(project, xyz, rgb, np.repeat([102, 101, 100, 100], counts))
    title, image = _overview(project, tmp_path / "out")
    assert title["overview_image"] is None
    assert _share(image, FLAT) > 0.75 and _share(image, GRASS) > 0.01 and _share(image, (240, 240, 0)) == 0
    assert image.shape[1] / image.shape[0] == pytest.approx(8 / 5, rel=0.1)


def test_a_turned_plan_is_put_upright_and_an_upright_one_is_left() -> None:
    import cv2

    from samcloud.report.overview import wall_angle

    room = np.zeros((900, 900), np.uint8)
    room[250:650, 150:750] = 1
    assert wall_angle(room.astype(bool)) == 0
    turned = cv2.warpAffine(room, cv2.getRotationMatrix2D((450, 450), 20, 1), (900, 900)).astype(bool)
    assert wall_angle(turned) == pytest.approx(-20, abs=1.5)
    disc = np.hypot(*(np.indices((900, 900)) - 450)) < 400
    assert wall_angle(disc) == 0


def test_unreadable_files_cost_only_the_picture(tmp_path: Path) -> None:
    project = tmp_path / "broken"
    _config(project, "indoor")
    for relative in ("products/ortho/level_1/ortho.png", "products/classified/classified.ply"):
        (project / relative).parent.mkdir(parents=True, exist_ok=True)
        (project / relative).write_bytes(b"half written")
    title = collect_protocol_data(project).sections["title"]
    assert title.status == "ok" and title.data["overview_image"] is None
    assert charts.overview_chart(title.data, {}, project, tmp_path / "out", Translator("de")) is None


def test_scale_from_apriltags_is_on_the_title_page_and_ignored_tags_are_not_rated(tmp_path: Path) -> None:
    from reportlab.platypus import Paragraph, Table

    from samcloud.report.pdf import _Ctx, _render_section, _title_page

    project = tmp_path / "tags"
    _config(project, "indoor")
    (project / "reports" / "apriltag_report.json").write_text(json.dumps({
        "mode": "scale", "scale_factor": 1.25, "scale_applied": 1.25, "warnings": ["AprilTag-Ausreißer ignoriert: 9"],
        "tags": [{"id": 7, "images": 4, "deviation_pct": -0.8, "status": "ok"},
                 {"id": 9, "images": 4, "deviation_pct": 25.8, "status": "outlier"}]}), encoding="utf-8")
    data = collect_protocol_data(project, language="en")
    assert data.sections["summary"].data["apriltag_max_deviation_pct"] == pytest.approx(0.8)
    ctx = _Ctx(data, "en", {}, None)

    def text(flowables: list) -> str:
        out = [f.getPlainText() for f in flowables if isinstance(f, Paragraph)]
        for table in (f for f in flowables if isinstance(f, Table)):
            out += [c.getPlainText() for row in table._cellvalues for c in row if isinstance(c, Paragraph)]
        return "\n".join(out)

    assert "from AprilTags (factor 1.2500, 1 of 2 tags used)" in text(_title_page(ctx))
    section = text(_render_section(ctx, "control_points", 5))
    assert "AprilTag outliers ignored: 9" in section and "9 (ignored)" in section and "✗" not in section and "not run" not in section
