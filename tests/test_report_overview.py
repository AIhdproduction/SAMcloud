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


# ---------------------------------------------------------------------------- findings of the review, 2026-12-27


def _plain(flowables: list) -> str:
    from reportlab.platypus import Paragraph, Table

    out = [f.getPlainText() for f in flowables if isinstance(f, Paragraph)]
    for table in (f for f in flowables if isinstance(f, Table)):
        out += [c.getPlainText() for row in table._cellvalues for c in row if isinstance(c, Paragraph)]
    return "\n".join(out)


def _tag_project(project: Path, mode: str, applied: float | None, points: list[dict] | None = None, passed: bool = True) -> None:
    _config(project, "indoor")
    (project / "reports" / "apriltag_report.json").write_text(json.dumps({
        "mode": mode, "scale_factor": 1.25, "scale_applied": applied, "warnings": [],
        "tags": [{"id": 7, "images": 4, "deviation_pct": -0.8, "status": "ok"}, {"id": 9, "images": 4, "deviation_pct": 25.8, "status": "outlier"}]}),
        encoding="utf-8")
    if points:
        (project / "reports" / "control_points_report.json").write_text(json.dumps(
            {"gate": {"passed": passed, "reasons": [] if passed else ["pass-point 3D RMS exceeds the warning threshold"]}, "points": points}), encoding="utf-8")


@pytest.mark.parametrize(("mode", "applied", "names", "passed", "shown", "source"), [
    ("scale", 1.25, [], True, "aus AprilTags (Faktor 1.2500, 1 von 2 Tags verwendet)", "tag_size"),
    ("georef", 1.19, ["TAG1", "TAG2", "TAG3"], True, "aus der Georeferenzierung mit 3 eingemessenen AprilTags", "tag_survey"),
    ("scale", 1.25, ["P1", "P2", "P3"], True, "aus den Passpunkten (ersetzt den Massstab der AprilTags)", "control_points"),
    ("scale", 1.25, ["P1", "P2", "P3"], False, "aus AprilTags (Faktor 1.2500, 1 von 2 Tags verwendet)", "tag_size"),
    ("none", None, ["TAG1", "TAG2", "TAG3"], False, None, None),
])
def test_the_title_page_names_what_really_set_the_scale(tmp_path: Path, mode, applied, names, passed, shown, source) -> None:
    from samcloud.report.pdf import _Ctx, _render_section, _title_page

    project = tmp_path / "tags"
    _tag_project(project, mode, applied, [{"name": n, "role": "pass", "enabled": True, "status": "accepted"} for n in names], passed)
    data = collect_protocol_data(project, language="de")
    ctx = _Ctx(data, "de", {}, None)
    title = _plain(_title_page(ctx))
    assert ("Massstab" in title) is (shown is not None) and (shown or "") in title
    assert ("Tags verwendet" in title) is (source == "tag_size")
    assert ("mit AprilTags als Passpunkten" in title) is (bool(names) and names[0].startswith("TAG"))
    summary = _plain(_render_section(ctx, "summary", 1))
    assert ("bestimmt den Massstab nicht" in summary) is (source != "tag_size")
    section = _plain(_render_section(ctx, "control_points", 5))
    assert f"\n{mode}\n" not in section and "exceeds" not in section


def _flat_cloud() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    n = 200_000
    floor = np.column_stack([rng.uniform(0, 8, n), rng.uniform(0, 5, n), rng.normal(0, 0.005, n)])
    xyz = np.vstack([floor, floor + (0, 0, 2.5)])
    return xyz, np.repeat(np.array([FLAT, (240, 240, 0)]), n, axis=0), np.repeat([102, 101], n)


def test_points_twenty_kilometres_away_cost_no_memory_and_leave_the_picture_as_it_is(tmp_path: Path) -> None:
    import tracemalloc

    from samcloud.report.overview import render_cloud

    xyz, rgb, codes = _flat_cloud()
    pictures = []
    for name, far in (("near", 0), ("far", len(xyz) // 50)):
        project = tmp_path / name
        _config(project, "indoor")
        stray = np.random.default_rng(4).uniform(-20_000, 20_000, (far, 3))
        _write_cloud(project, np.vstack([xyz, stray]), np.vstack([rgb, np.full((far, 3), 128)]), np.concatenate([codes, np.full(far, 102)]))
        tracemalloc.start()
        pictures.append(render_cloud(project, "indoor"))
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < 1e9
    near, far = pictures
    assert len(near) == len(far) == 1 and near[0].kind == far[0].kind == "level"
    assert far[0].rgb.shape == pytest.approx(near[0].rgb.shape, rel=0.02)
    assert far[0].area == pytest.approx(near[0].area, rel=0.03)


def test_a_large_place_keeps_all_its_points() -> None:
    from samcloud.report.overview import _near

    rng = np.random.default_rng(5)
    assert _near(np.column_stack([rng.uniform(0, 3000, 50_000), rng.uniform(0, 60, 50_000), rng.uniform(0, 5, 50_000)])).all()


def test_storeys_of_one_building_have_the_same_scale_and_other_scales_are_marked(monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.report import overview

    def picture(size: int, pixel: float | None, kind: str = "level") -> overview.Picture:
        found = overview.Picture(np.full((size, size, 3), 90, np.uint8), np.ones((size, size), bool), kind=kind, pixel_m=pixel)
        found.rgb[:] = FLAT if size == 1000 else GRASS
        assert overview.measure(found)
        return found

    # 10 m x 10 m and 3 m x 3 m: the small storey has the finer pixels
    image = np.asarray(overview.compose([picture(1000, 0.01), picture(600, 0.005)], ["EG", "UG"], 1.4)).astype(int)
    large, small = _share(image, FLAT), _share(image, GRASS)
    assert large / small == pytest.approx((10 / 3) ** 2, rel=0.05)

    seen: list[str] = []
    monkeypatch.setattr("PIL.ImageDraw.ImageDraw.text", lambda self, xy, text, **kw: seen.append(text))
    overview.compose([picture(1000, 0.01), picture(600, 0.5, "site")], ["EG", "Umgebung"], 1.4, other_scale="(eigener Massstab)")
    overview.compose([picture(1000, 0.01), picture(600, None)], ["EG", "OG"], 1.4, other_scale="(eigener Massstab)")
    assert seen == ["EG", "Umgebung (eigener Massstab)", "EG (eigener Massstab)", "OG (eigener Massstab)"]


def test_a_failing_choice_of_orthophotos_falls_back_to_the_cloud(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.report import overview

    project = tmp_path / "flat"
    _config(project, "indoor")
    _write_cloud(project, *_flat_cloud())

    def broken(*_args):
        raise RuntimeError("no state")

    monkeypatch.setattr(overview, "select_pictures", broken)
    image = overview.overview_image(project, "indoor", str, "site", 1.4)
    assert image is not None and _share(np.asarray(image).astype(int), FLAT) > 0.8


def test_the_steps_add_up_to_the_final_cloud_when_the_table_was_written_without_the_level_fill(tmp_path: Path) -> None:
    recorded = [{"stage": "surface_fusion", "before": 900, "after": 400, "removed": 500, "added": None, "skipped": False}]
    fusion = {"original_points": 900, "final_points": 400}
    fill = {"mode": "apply", "points": 400, "added_points": 70, "final_points": 470}
    window = {"mode": "apply", "removed_points": 20}

    def stages(name: str, settings: dict, final: int, report: dict | None) -> tuple[list[tuple], int]:
        project = tmp_path / name
        _config(project, "indoor")
        reports = project / "reports"
        (reports / "processing_metrics.json").write_text(json.dumps({"refinement_stages": recorded}), encoding="utf-8")
        (reports / "run_metrics.json").write_text(json.dumps({"classified_points": final, "settings": {
            "class_set": "indoor", "surface_fusion": fusion, **settings}}), encoding="utf-8")
        if report:
            (reports / "level_fill.json").write_text(json.dumps(report), encoding="utf-8")
        data = collect_protocol_data(project, language="de").sections["refinement"].data
        return [(s["stage"], s["added"], s["removed"]) for s in data["stages"]], data["final_points"]

    in_run, final = stages("run", {"level_fill": fill, "window_filter": window}, 450, None)
    assert in_run == [("surface_fusion", None, 500), ("level_fill", 70, None), ("window_filter", None, 20)] and final == 450
    later, final = stages("later", {}, 470, fill)
    assert later[-1] == ("level_fill", 70, None) and final == 470
    stale, final = stages("stale", {}, 400, fill)  # the report of another cloud
    assert [s[0] for s in stale] == ["surface_fusion"] and final == 400


def test_run_messages_are_in_the_report_language_and_unknown_ones_are_marked() -> None:
    from samcloud.control_points.apriltags import WARNING_GEOREF_FAILED
    from samcloud.report import log_messages

    de, en = Translator("de"), Translator("en")
    assert "quality check" in en.tag_warning(WARNING_GEOREF_FAILED) and "Qualitätsprüfung" in de.tag_warning(WARNING_GEOREF_FAILED)
    assert "um 7.77 Grad" in de.message("WARNING: Sparse horizontal plane differs from gravity-aligned Z by 7.77 degrees.")
    assert "470 bis 475" in de.message("WARNING: 5 panoramas jumped to another place (470-475). Placing them again.")
    assert de.message("WARNING: Window filter was skipped: no space") == "Punkte hinter Fenstern filtern: Schritt übersprungen (no space)"
    assert de.message("WARNING: Something new") == "Originalmeldung: WARNING: Something new"
    assert en.message("WARNING: Umgebungsmodell konnte nicht erstellt werden: x") == "The environment model could not be created: x"
    kept = "Dense size 1920px kept from the run that was started (13220 depth and normal maps are there, 0 are missing)."
    assert de.reason(kept).startswith("Bildgrösse 1920 px vom begonnenen Lauf")
    for raw in ("Indoor cleanup", "Window filter", "Class refinement", "Level fill"):
        assert de.step(raw) != raw
    assert de.name("qa_rule", "ezdxf_audit").startswith("Prüfung der DXF-Datei")
    for key in log_messages.keys():
        assert de.has(f"msg.{key}")
        assert de(f"msg.{key}") != en(f"msg.{key}") or key == "environment_step", key


def test_disabled_control_points_leave_the_scale_of_the_tags(tmp_path: Path) -> None:
    project = tmp_path / "tags"
    _tag_project(project, "scale", 1.25, [{"name": n, "role": "pass", "enabled": False, "status": "disabled"} for n in ("P1", "P2", "P3")])
    data = collect_protocol_data(project, language="de")
    assert data.sections["control_points"].data["apriltag"]["scale_source"] == "tag_size"


@pytest.mark.parametrize("name", ["preview.jpg", "ortho_4096.jpg"])
def test_a_replacement_picture_has_the_pixel_size_of_the_true_width_or_none(tmp_path: Path, name: str) -> None:
    from samcloud.report.overview import read_picture

    path = tmp_path / name
    Image.new("RGB", (800, 600), FLAT).save(path)
    record = tmp_path / "ortho.json"
    record.write_text(json.dumps({"pixel_size": 0.01, "width": 4000, "height": 3000}), encoding="utf-8")
    assert read_picture(path).pixel_m == pytest.approx(0.05)
    record.write_text(json.dumps({"pixel_size": 0.01}), encoding="utf-8")
    assert read_picture(path).pixel_m is None
    Image.new("RGB", (1600, 1200), FLAT).save(tmp_path / "ortho.png")
    assert read_picture(path).pixel_m == pytest.approx(0.02)

