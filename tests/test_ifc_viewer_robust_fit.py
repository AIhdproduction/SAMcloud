# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The IFC viewers frame robust bounds: one broken element (a kilometre-long slab spike) never decides the camera."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VIEWERS = [ROOT / "samcloud" / "app" / "ifc_viewer.js", ROOT / "samcloud" / "share" / "project_template" / "js" / "ifc_viewer.js"]


def _function(path: Path) -> str:
    source = path.read_text(encoding="utf-8")
    return source[source.index("// robustBounds:start"):source.index("// robustBounds:end")]


def _robust(path: Path, boxes: list[dict], tmp_path: Path) -> dict | None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = tmp_path / "robust.cjs"
    script.write_text(_function(path) + "\nconst fs = require('fs');\n"
                      "console.log(JSON.stringify(robustBounds(JSON.parse(fs.readFileSync(process.argv[2], 'utf8')))));\n", encoding="utf-8")
    data = tmp_path / "boxes.json"
    data.write_text(json.dumps(boxes), encoding="utf-8")
    return json.loads(subprocess.run([node, str(script), str(data)], check=True, capture_output=True, text=True).stdout)


def _house() -> list[dict]:
    boxes = []
    for i in range(12):  # walls / furniture of a 14 x 8 m storey (y up, 2.5 m high)
        x, z = (i % 4) * 4.0, (i // 4) * 3.0
        boxes.append({"min": [x, 0.0, z], "max": [x + 2.0, 2.5, z + 1.0]})
    boxes.append({"min": [0.0, -0.2, 0.0], "max": [14.0, 0.0, 8.0]})  # the (sane) floor slab spans the whole storey
    return boxes


@pytest.mark.parametrize("viewer", VIEWERS, ids=["app", "share"])
def test_outlier_element_is_ignored(viewer: Path, tmp_path: Path) -> None:
    boxes = _house() + [{"min": [-974077.0, -0.2, -11047.0], "max": [14.0, 0.0, 8.0]}]  # slab with a 974 km spike
    result = _robust(viewer, boxes, tmp_path)
    assert result["min"] == pytest.approx([0.0, -0.2, 0.0])
    assert result["max"] == pytest.approx([14.0, 2.5, 8.0])


@pytest.mark.parametrize("viewer", VIEWERS, ids=["app", "share"])
def test_sane_model_gets_its_plain_box(viewer: Path, tmp_path: Path) -> None:
    result = _robust(viewer, _house(), tmp_path)
    assert result == {"min": pytest.approx([0.0, -0.2, 0.0]), "max": pytest.approx([14.0, 2.5, 8.0])}


@pytest.mark.parametrize("viewer", VIEWERS, ids=["app", "share"])
def test_few_or_invalid_boxes(viewer: Path, tmp_path: Path) -> None:
    assert _robust(viewer, [], tmp_path) is None
    two = [{"min": [0, 0, 0], "max": [1, 1, 1]}, {"min": [500, 0, 0], "max": [501, 1, 1]}]
    assert _robust(viewer, two, tmp_path) == {"min": [0, 0, 0], "max": [501, 1, 1]}  # < 4 boxes: plain union
    broken = _house() + [{"min": [None, 0, 0], "max": [1, 1, 1]}]
    assert _robust(viewer, broken, tmp_path)["max"] == pytest.approx([14.0, 2.5, 8.0])


def test_app_viewer_frames_and_orients_with_the_robust_box() -> None:
    source = VIEWERS[0].read_text(encoding="utf-8")
    assert "robustBounds(boxes)" in source and "this.robustBox(meshes)" in source
    visible_box = source[source.index("    visibleBox() {"):source.index("    fit(keepAngle) {")]
    assert "this.robustBox(" in visible_box
