# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""``splat_view``: right camera in the splat's frame, privacy masks, picture budget; every problem is only a message."""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from assistant_synthetic import make_plan
from samcloud.assistant import photos, splat_view
from samcloud.assistant.domains.indoor import outline_ring
from samcloud.assistant.tool_budget import ToolBudget
from samcloud.assistant.visual import privacy_masks
from samcloud.tools.class_audit.cameras import look_at, project_np
from test_share_photos import _build, drone_project, segmentation  # noqa: F401 - segmentation is a fixture


class Renderer:
    def __init__(self, error: Exception | None = None) -> None:
        self.cameras: list[dict[str, Any]] = []
        self.error = error

    def finished_splat(self, project: Path) -> Path:
        return Path(project) / "splat.sog"

    def render_views(self, project: Path, cameras: list[dict[str, Any]], out: Path) -> list[Path]:
        if self.error:
            raise self.error
        self.cameras += cameras
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{cameras[0]['name']}.png"
        cv2.imwrite(str(path), np.random.default_rng(0).integers(0, 255, (768, 1024, 3), np.uint8))
        return [path]


def _plan() -> Any:
    """The plan of a project whose cloud is in another frame: turned by 30 degrees, moved, 2.5 units per metre."""
    plan = copy.deepcopy(make_plan())
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    plan.frame = {"origin": [40.0, -7.0, 3.0], "scale_factor": 1.0, "rotation": [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]}
    return plan


@pytest.fixture
def ready(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Any, Renderer]:
    renderer, plan = Renderer(), _plan()
    cameras = photos._Model(SimpleNamespace(root=str(tmp_path)), [look_at((0, 0, 1), (1, 0, 1))],
                            photos._frame(plan).to_original(np.asarray([[2.0, 2.0, 1.5 + float(plan.floor_z)]])), {"frame": None})
    monkeypatch.setattr(photos, "_model", lambda _project: cameras)
    monkeypatch.setattr(photos, "_ensure_privacy_masks", lambda *_a: {})
    monkeypatch.setattr(privacy_masks, "privacy_image", lambda _project, _path, image: image)
    monkeypatch.setattr(splat_view, "_renderer", lambda: renderer)
    monkeypatch.setattr(splat_view, "unavailable", lambda _project: "")
    monkeypatch.setattr(splat_view, "_gpu_busy", lambda: "")
    ctx = SimpleNamespace(project=tmp_path, level_id="level_0", images_allowed=True, stats={}, domain=SimpleNamespace(kind="indoor"),
                          proposal=SimpleNamespace(plan=plan))
    return ctx, renderer


def _call(ctx: Any, **arguments: Any) -> tuple[dict[str, Any], list[bytes]]:
    result = splat_view.handler(ctx, SimpleNamespace(arguments=arguments))
    return json.loads(result.content), result.images


def test_the_camera_looks_at_the_element_in_the_splats_frame(ready: tuple[Any, Renderer]) -> None:
    ctx, renderer = ready
    plan = ctx.proposal.plan
    answer, images = _call(ctx, element_id="W005")
    assert answer["images"] == 1 and len(images) == 1 and ctx.stats["images"] == 1
    [camera] = renderer.cameras
    pose = np.asarray(camera["pose"])
    width, height, fx, fy, cx, cy = camera["camera"]
    view = SimpleNamespace(rotation=pose[:, :3], translation=pose[:, 3], fx=fx, fy=fy, cx=cx, cy=cy)
    assert np.allclose(pose[:, :3] @ pose[:, :3].T, np.eye(3), atol=1e-9) and np.linalg.det(pose[:, :3]) == pytest.approx(1.0)
    ring = np.asarray(outline_ring(plan, "wall", "W005"), float)
    middle = np.asarray([*(ring.min(axis=0) + ring.max(axis=0)) / 2, 1.2])
    world = photos._frame(plan).to_original(np.vstack((middle, middle + (0, 0, 0.5))))  # the way the cloud was made
    u, v, z = project_np(view, np.asarray(world))
    assert z[0] > 0.5 and abs(u[0] - width / 2) < 2 and abs(v[0] - height / 2) < 120
    assert v[1] < v[0] and u[1] == pytest.approx(u[0], abs=2)  # up is up


def test_a_free_position_and_a_picture_from_a_side(ready: tuple[Any, Renderer]) -> None:
    ctx, renderer = ready
    answer, _images = _call(ctx, target=[4.0, 2.0, 1.0], position=[2.0, 2.0, 1.5])
    pose = np.asarray(renderer.cameras[-1]["pose"])
    centre = -pose[:, :3].T @ pose[:, 3]
    assert np.allclose(centre, photos._frame(ctx.proposal.plan).to_original(np.asarray([[2.0, 2.0, 1.5 + float(ctx.proposal.plan.floor_z)]]))[0])
    answer, _images = _call(ctx, target=[4.0, 2.0, 1.0], from_deg=180.0, distance_m=3.0)
    assert answer["position"][:2] == [1.0, 2.0]


def test_places_without_captured_data_are_refused_or_warned(ready: tuple[Any, Renderer], monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, renderer = ready
    ceiling = splat_view._ceiling_m(ctx.proposal.plan)
    for place, word in (([2.0, 2.0, ceiling + 1.0], "ceiling"), ([2.0, 2.0, -0.5], "floor"), ([60.0, 2.0, 1.5], "outside the building")):
        answer, images = _call(ctx, target=[4.0, 2.0, 1.0], position=place)
        assert word in answer["note"] and not images and not renderer.cameras
    here = photos._frame(ctx.proposal.plan).to_original(np.asarray([[2.0, 2.0, 1.5 + float(ctx.proposal.plan.floor_z)]]))[0]
    for away, warned, drawn in ((0.5, False, True), (5.0, True, True), (30.0, False, False)):
        model = photos._Model(SimpleNamespace(root=str(ctx.project)), [], np.asarray([here + (0.0, 0.0, away)]), {"frame": None})
        monkeypatch.setattr(photos, "_model", lambda _project, model=model: model)
        answer, images = _call(ctx, target=[4.0, 2.0, 1.0], position=[2.0, 2.0, 1.5])
        assert ("Warning" in answer["note"]) == warned and bool(images) == drawn, answer
    assert "no photo was taken" in answer["note"]
    _call(ctx, target=[4.0, 2.0, ceiling - 0.05], from_deg=180.0, distance_m=1.0)  # the default place stays under the ceiling


@pytest.mark.parametrize("arguments, word", [({}, "element_id or target"), ({"element_id": "W999"}, "no element"),
                                             ({"target": [1, 2, 3], "position": [1, 2, 3]}, "same place"), ({"target": [1, 2]}, "three numbers|index|shape|dimension")])
def test_a_wrong_call_is_explained(ready: tuple[Any, Renderer], arguments: dict[str, Any], word: str) -> None:
    import re

    answer, images = _call(ready[0], **arguments)
    assert not images and re.search(word, answer["note"]) and not ready[1].cameras


def test_busy_card_failed_drawing_and_missing_mask_are_messages(ready: tuple[Any, Renderer], monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, renderer = ready
    monkeypatch.setattr(splat_view, "_gpu_busy", lambda: "the graphics card is computing something else")
    answer, images = _call(ctx, element_id="W005")
    assert "computing" in answer["note"] and not images and not renderer.cameras
    monkeypatch.setattr(splat_view, "_gpu_busy", lambda: "")
    renderer.error = RuntimeError("out of memory")
    assert "could not be drawn" in _call(ctx, element_id="W005")[0]["note"]
    renderer.error = None
    monkeypatch.setattr(privacy_masks, "privacy_image", lambda *_a: None)
    answer, images = _call(ctx, element_id="W005")
    assert "privacy mask missing" in answer["note"] and not images and "images" not in ctx.stats
    ctx.images_allowed = False
    drawn = len(renderer.cameras)
    assert "cannot see images" in _call(ctx, element_id="W005")[0]["note"] and len(renderer.cameras) == drawn


def test_persons_in_a_splat_picture_are_hidden(ready: tuple[Any, Renderer], monkeypatch: pytest.MonkeyPatch) -> None:
    """The real mask index: a picture gets its mask by its own path and only then leaves the project."""
    monkeypatch.undo()
    ctx, renderer = ready
    project = Path(ctx.project)
    [path] = renderer.render_views(project, [{"name": "a"}], project / "processing_cache" / "splat_views")

    class Labeler:
        class_names = ["person", "screen"]

        def label(self, image: np.ndarray, *_a: Any, **_k: Any) -> Any:
            raise RuntimeError("no model")

    monkeypatch.setattr(photos, "_ensure_privacy_masks", lambda *_a: {})
    assert splat_view._private(project, path) is None  # no mask: withheld
    mask = np.zeros((768, 1024), np.uint8)
    mask[100:300, 200:400] = privacy_masks.MASK_PERSON
    monkeypatch.setattr(privacy_masks, "mask_for_image", lambda _project, asked: mask if Path(asked) == path else None)
    hidden = splat_view._private(project, path)
    clear = cv2.imread(str(path))[..., ::-1]
    assert (hidden[120:280, 220:380] != clear[120:280, 220:380]).mean() > 0.9 and np.array_equal(hidden[500:], clear[500:])


def test_only_the_masked_picture_stays_on_the_disk(ready: tuple[Any, Renderer], monkeypatch: pytest.MonkeyPatch) -> None:
    ctx, renderer = ready
    folder = Path(ctx.project) / "processing_cache" / "splat_views"
    drawn: list[np.ndarray] = []
    original = renderer.render_views

    def render(*arguments: Any) -> list[Path]:
        paths = original(*arguments)
        assert Path(ctx.project) not in paths[0].parents  # the drawing itself never reaches the project
        drawn.append(cv2.imread(str(paths[0])))
        return paths

    def person(_project: Any, _path: Any, image: np.ndarray) -> np.ndarray:
        image[100:300, 200:400] = 0
        return image

    monkeypatch.setattr(renderer, "render_views", render)
    monkeypatch.setattr(privacy_masks, "privacy_image", person)
    assert _call(ctx, element_id="W005")[1]
    [stored] = [cv2.imread(str(path)) for path in folder.iterdir()]
    assert not stored[100:300, 200:400].any() and np.array_equal(stored[300:], drawn[0][300:])

    def fails(*_a: Any) -> None:
        raise RuntimeError("mask model crashed")

    for mask in (lambda *_a: None, fails):  # withheld, or stopped before the mask: nothing of the drawing is kept
        known = set(folder.iterdir())
        monkeypatch.setattr(privacy_masks, "privacy_image", mask)
        assert not _call(ctx, element_id="W005")[1]
        assert set(folder.iterdir()) == known


def test_a_hard_abort_leaves_no_drawing_in_the_project_and_the_next_call_cleans_up(ready: tuple[Any, Renderer],
                                                                                   monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ctx, renderer = ready
    temp = tmp_path / "temp"
    temp.mkdir()
    ctx.project = tmp_path / "project"
    ctx.project.mkdir()
    code = (f"import sys, os, tempfile; sys.path.insert(0, {str(Path(splat_view.__file__).parents[2])!r}); tempfile.tempdir = {str(temp)!r}\n"
            "from samcloud.assistant import splat_view\n"
            "(splat_view._drawing_folder() / 'view_1.png').write_bytes(b'drawing')\nos._exit(9)")
    assert subprocess.run([sys.executable, "-c", code], timeout=120).returncode == 9  # killed after the drawing, before the mask
    [left] = temp.iterdir()
    assert (left / "view_1.png").exists()
    own, other = temp / f"{splat_view.TEMP_PREFIX}{os.getpid()}_running", temp / "somebody_else"
    for folder in (own, other):
        folder.mkdir()
    monkeypatch.setattr(splat_view.tempfile, "tempdir", str(temp))
    assert _call(ctx, element_id="W005")[1]
    assert sorted(temp.iterdir()) == sorted((own, other))  # only what the killed run left is gone
    assert len(list(ctx.project.rglob("*.png"))) == 1


_OPENED: list[str] | None = None


def _record(event: str, arguments: tuple) -> None:
    if _OPENED is not None and event in ("open", "os.listdir", "os.scandir", "shutil.copyfile", "shutil.copytree"):
        _OPENED.append(str(arguments[0]))


def test_shares_and_exports_never_read_the_stored_pictures(tmp_path: Path, segmentation: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """A complete share with photos and the export folder of the project: the folder of the views is not even opened."""
    global _OPENED
    project = drone_project(tmp_path)
    folder = project / "processing_cache" / "splat_views"
    folder.mkdir(parents=True)
    canary = b"SPLAT-VIEW-CANARY"
    (folder / "view_1.png").write_bytes(cv2.imencode(".png", np.full((64, 64, 3), 200, np.uint8))[1].tobytes() + canary)
    sys.addaudithook(_record)
    monkeypatch.setattr(sys.modules[__name__], "_OPENED", [])
    package, result = _build(project, tmp_path, with_photos=True)
    opened, _OPENED = _OPENED, None
    assert result["photos"]["included"] == 3 and any("inputs" in name for name in opened)
    assert not [name for name in opened if "splat_views" in name]
    assert not [path for path in package.rglob("*") if path.is_file() and canary in path.read_bytes()]
    root = Path(splat_view.__file__).resolve().parents[1]
    sources = [path for folder in ("share", "dxf", "report", "viewer") for path in (root / folder).rglob("*.py")]
    sources += [root / "bim" / "building_export.py", root / "bim" / "ifc_export.py"]
    readers = [path for path in sources if path.is_file() and "splat_views" in path.read_text(encoding="utf-8")]
    assert len(sources) > 30 and not readers


def test_the_tool_needs_a_current_splat_and_counts_as_photo_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert splat_view.unavailable(tmp_path) and splat_view.unavailable(None)  # with or without the renderer installed
    monkeypatch.setattr(splat_view, "_renderer", lambda: (_ for _ in ()).throw(ImportError("render_views")))
    assert "not available" in splat_view.unavailable(tmp_path)
    budget = ToolBudget(5, photo_reserve=2)
    assert budget.category(splat_view.TOOL) == "photo"


def test_the_card_is_left_to_other_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.core import gpu_memory

    monkeypatch.setattr(splat_view.time, "sleep", lambda _s: None)
    for row, word in (([20000.0, 95.0], "something else"), ([3000.0, 0.0], "3|2.9"), ([20000.0, 3.0], "")):
        monkeypatch.setattr(gpu_memory, "nvidia_smi", lambda _fields, row=row: [row])
        busy = splat_view._gpu_busy()
        assert bool(busy) == bool(word)
    monkeypatch.setattr(gpu_memory, "nvidia_smi", lambda _fields: None)
    assert splat_view._gpu_busy()
