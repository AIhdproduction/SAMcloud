# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Static project-share IFC overlay contracts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import ezdxf
import numpy as np
import pytest
import yaml

from samcloud.drone.contracts import PointSet
from samcloud.share import export, project


def _write_project(root: Path, *, with_ifc: bool) -> Path:
    directory = root / ("with_ifc" if with_ifc else "without_ifc")
    (directory / "products" / "dxf" / "export").mkdir(parents=True)
    (directory / "products" / "classified").mkdir(parents=True)
    document = {"project": {"name": "Share IFC test"}, "settings": {"classification": {"class_set": "outdoor"}}}
    (directory / "project.samcloud.yml").write_text(yaml.safe_dump(document), encoding="utf-8")
    drawing = ezdxf.new()
    drawing.modelspace().add_line((0, 0), (1, 1))
    drawing.saveas(directory / "products" / "dxf" / "export" / f"{directory.name}_Site_clean.dxf")
    if with_ifc:
        bim = directory / "products" / "bim" / "site"
        bim.mkdir(parents=True)
        (bim / "model.glb").write_bytes(b"glTF")
        (bim / "site.ifc").write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")
        (bim / "props.json").write_text(json.dumps({"origin_offset_yup": [0, 0, 0],
                                                       "elements": {"wall": {"ifc_class": "IfcWall"}}}), encoding="utf-8")
    return directory


def _build(package_project: Path, package: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    points = PointSet(xyz=np.array([[0.0, 0.0, 0.0]]), classes=np.array([1], dtype=np.uint8))

    monkeypatch.setattr(project, "share_language", lambda: "de")
    monkeypatch.setattr(export, "prepare_points", lambda *_args: (points, len(points)))
    monkeypatch.setattr(export, "build_octree", lambda *_args, **_kwargs: {"boundingBox": {"min": [0, 0, 0], "max": [1, 1, 1]}})
    monkeypatch.setattr(export, "scan_package", lambda _package: [])

    def assemble(_source: Path, pc_dir: Path, **_kwargs: Any) -> dict[str, Any]:
        (pc_dir / "data").mkdir(parents=True)
        (pc_dir / "index.html").write_text((export.TEMPLATE_DIRECTORY / "index.html").read_text(encoding="utf-8"), encoding="utf-8")
        return {}

    monkeypatch.setattr(export, "assemble_package", assemble)
    project.build_project_package(package_project, package, config={}, progress_for_phase=lambda _index: (lambda *_args: None),
                                  check=lambda: None, max_points=1)


def test_package_build_writes_ifc_overlay_json_with_matrix_and_class_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package = tmp_path / "package"
    _build(_write_project(tmp_path, with_ifc=True), package, monkeypatch)

    overlay = json.loads((package / "pc" / "data" / "ifc_overlay.json").read_text(encoding="utf-8"))
    model = overlay["models"][0]
    category = model["categories"][0]
    assert overlay["version"] == 1 and model["key"] == "site"
    assert len(model["matrix"]) == 16 and model["matrix"] == pytest.approx(
        [1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1],
    )
    assert category["count"] == 1 and category["label"] == category["label_i18n"]["de"] != category["label_i18n"]["en"]
    assert model["label_i18n"] == {"de": "Gelände (Aussenbereich)", "en": "Site (outdoor)"}
    assert set(overlay["texts_i18n"]["de"]) == set(overlay["texts_i18n"]["en"]) == set(overlay["texts"])
    assert model["glb_url"] == "../data/ifc/site/model.glb"


def test_package_without_ifc_writes_no_overlay_or_ifc_controls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package = tmp_path / "package"
    _build(_write_project(tmp_path, with_ifc=False), package, monkeypatch)

    page = (package / "pc" / "index.html").read_text(encoding="utf-8")
    assert not (package / "pc" / "data" / "ifc_overlay.json").exists()
    assert 'data-action="ifc"' not in page and 'id="ifc-panel"' not in page


def test_generated_point_cloud_page_has_ifc_controls_only_with_overlay_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with_ifc = tmp_path / "with"
    without_ifc = tmp_path / "without"
    _build(_write_project(tmp_path / "projects_a", with_ifc=True), with_ifc, monkeypatch)
    _build(_write_project(tmp_path / "projects_b", with_ifc=False), without_ifc, monkeypatch)

    enabled = (with_ifc / "pc" / "index.html").read_text(encoding="utf-8")
    disabled = (without_ifc / "pc" / "index.html").read_text(encoding="utf-8")
    source = (Path(__file__).resolve().parents[1] / "samcloud" / "share" / "viewer_template" / "js" / "share_viewer.js").read_text(encoding="utf-8")
    assert (with_ifc / "pc" / "data" / "ifc_overlay.json").is_file()
    toolbar, stage = enabled.split('id="toolbar"', 1)[1].split("    </div>", 1)
    assert 'data-action="ifc"' in toolbar and 'id="ifc-panel"' not in toolbar and 'id="ifc-panel"' in stage
    assert 'data-action="ifc"' not in disabled and 'id="ifc-panel"' not in disabled
    assert 'import("../lib/three/loaders/GLTFLoader.js")' in source and 'if (!ifcButton || !ifcPanel) return;' in source


def _lookup(data: dict[str, Any], key: str) -> str:
    value: Any = data
    for part in key.split("."):
        value = value[part]
    assert isinstance(value, str) and value
    return value


def test_share_overlay_i18n_keys_exist_in_german_and_english() -> None:
    root = Path(__file__).resolve().parents[1] / "samcloud" / "app" / "locales"
    keys = [*project._SHARE_IFC_TEXT_KEYS.values(), "ifc.category.walls", "dxf.ifc_outdoor.roofs"]
    for language in ("de", "en"):
        catalogues = {name: json.loads((root / language / f"{name}.json").read_text(encoding="utf-8"))
                     for name in {key.split(".", 1)[0] for key in keys}}
        for key in keys:
            namespace, remainder = key.split(".", 1)
            assert _lookup(catalogues[namespace], remainder)
