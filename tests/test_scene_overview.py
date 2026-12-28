# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Scene overview pictures of the AI review (P1d): indoor storey / cuts / room cuts / axonometric, outdoor site / roof /
facades, the index cache, the ``scene_overview`` tool (switch + lean) and the privacy pre-step of ``_prepare_dossiers``.

All projects are tiny synthetic ones (:mod:`assistant_synthetic`, :mod:`assistant_outdoor_synthetic`); no GPU and no real
project is used.  The test workspace lives outside the repository (``SAMCLOUD_TEST_WORKDIR``).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from assistant_synthetic import LEVEL_ID, make_project
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.dossier import adapter_for
from samcloud.assistant.visual.overview import (
    MAX_SIDE_PX,
    ROOM_SECTION_HALF_M,
    SLAB_HALF_M,
    build_overview,
    horizontal_cut_points,
    load_overview,
    overview_dir,
    overview_index_text,
)


def _png_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def _indoor_project(tmp_path: Path) -> Path:
    return make_project(tmp_path, with_cloud=True)


def _indoor_adapter(project: Path) -> Any:
    domain = IndoorDomain(project, LEVEL_ID)
    plan = domain.load_base()
    return domain, plan, adapter_for(project, LEVEL_ID, "indoor", plan)


# ------------------------------------------------------------------------------------------------------ indoor set


def test_indoor_overview_set_files_and_index(tmp_path: Path) -> None:
    project = _indoor_project(tmp_path)
    index = build_overview(project, LEVEL_ID, "indoor")
    assert index["cached"] is False
    folder = overview_dir(project, LEVEL_ID)
    names = {image["name"] for image in index["images"]}
    assert {"storey_top.png", "cut_090.png", "cut_150.png", "axo.png"} <= names
    assert {"room_R001.png", "room_R002.png"} <= names
    for image in index["images"]:
        path = folder / image["name"]
        assert path.read_bytes()[:4] == b"\x89PNG", image["name"]
        width, height = _png_size(path)
        assert max(width, height) <= MAX_SIDE_PX, (image["name"], width, height)
        assert image["size_bytes"] == path.stat().st_size
        assert image["shows"]
    stored = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    assert stored["schema_version"] == 1
    assert stored["key"] == index["key"]
    assert stored["image_count"] == len(index["images"])
    assert load_overview(project, LEVEL_ID)["key"] == index["key"]


def test_cuts_contain_only_slab_points(tmp_path: Path) -> None:
    project = _indoor_project(tmp_path)
    _domain, _plan, adapter = _indoor_adapter(project)
    for z_m in (0.9, 1.5):
        xyz, _codes = horizontal_cut_points(adapter, z_m)
        assert len(xyz) > 0
        assert float(np.max(np.abs(xyz[:, 2] - z_m))) <= SLAB_HALF_M + 1e-6
    # the full storey holds points far outside the 0.9 m slab, so the cut really filtered
    from samcloud.assistant.visual.overview import _cloud_bounds

    full_xyz, _ = adapter.points(*_cloud_bounds(adapter), 0.0, 2.6)
    assert int(np.sum(np.abs(full_xyz[:, 2] - 0.9) > SLAB_HALF_M)) > 100
    assert len(horizontal_cut_points(adapter, 0.9)[0]) < len(full_xyz)


def test_room_cut_per_room(tmp_path: Path) -> None:
    project = _indoor_project(tmp_path)
    index = build_overview(project, LEVEL_ID, "indoor")
    rooms = [image for image in index["images"] if image["kind"] == "room"]
    assert {image["element_id"] for image in rooms} == {"R001", "R002"}
    for image in rooms:
        assert (overview_dir(project, LEVEL_ID) / image["name"]).is_file()
        assert f"+-{ROOM_SECTION_HALF_M:.2f} m" in image["shows"]


# ----------------------------------------------------------------------------------------------------- outdoor set


def test_outdoor_site_roof_and_four_facades() -> None:
    from assistant_outdoor_synthetic import shared_project

    project = shared_project()
    index = build_overview(project, "site", "outdoor")
    kinds = {image["kind"] for image in index["images"]}
    assert {"site", "roof", "facade"} <= kinds
    facades = [image for image in index["images"] if image["kind"] == "facade"]
    assert len(facades) == 4
    assert all(image["element_id"] == "building-1" for image in facades)
    folder = overview_dir(project, "site")
    for image in index["images"]:
        path = folder / image["name"]
        assert path.read_bytes()[:4] == b"\x89PNG", image["name"]
        width, height = _png_size(path)
        assert max(width, height) <= MAX_SIDE_PX
    assert any(
        image["kind"] == "roof" and image["element_id"] == "building-1"
        for image in index["images"]
    )


# ---------------------------------------------------------------------------------------------------------- cache


def test_second_call_reuses_the_index_without_rendering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _indoor_project(tmp_path)
    first = build_overview(project, LEVEL_ID, "indoor")
    folder = overview_dir(project, LEVEL_ID)
    stamps = {
        image["name"]: (folder / image["name"]).stat().st_mtime_ns
        for image in first["images"]
    }

    import samcloud.assistant.visual.overview as overview_module

    def _no_render(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError(
            "the overviews were rendered again although the inputs did not change"
        )

    monkeypatch.setattr(overview_module, "_render_indoor", _no_render)
    second = build_overview(project, LEVEL_ID, "indoor")
    assert second["cached"] is True
    assert second["key"] == first["key"]
    assert {name: (folder / name).stat().st_mtime_ns for name in stamps} == stamps


# ----------------------------------------------------------------------------------------------------- read tool


def test_tool_returns_at_most_four_images_and_the_index(tmp_path: Path) -> None:
    project = _indoor_project(tmp_path)
    domain = IndoorDomain(project, LEVEL_ID)
    ctx = domain.tool_context(domain.load_base(), tier="full", images_allowed=True)

    from samcloud.assistant.review_tools_visual import (
        scene_overview,
        scene_overview_read_tools,
    )

    payload, images = scene_overview(ctx, "all")
    assert len(images) == 4 and all(image[:4] == b"\x89PNG" for image in images)
    assert payload["returned"] == [
        "storey_top.png",
        "cut_090.png",
        "cut_150.png",
        "axo.png",
    ]
    assert payload["index"] and all(entry.get("shows") for entry in payload["index"])
    assert "max 4" in payload["note"]

    cuts, cut_images = scene_overview(ctx, "cuts")
    assert len(cut_images) == 2 and cuts["kind"] == "cuts"

    rooms, room_images = scene_overview(ctx, "rooms")
    assert len(room_images) == 2 and {
        entry["element_id"] for entry in rooms["index"] if entry["kind"] == "room"
    } == {"R001", "R002"}

    tools = {tool.name: tool for tool in scene_overview_read_tools("indoor")}
    result = tools["scene_overview"].handler(ctx, None, {"kind": "storey"})
    assert len(result.images) == 1 and "storey_top" in result.content

    blind = domain.tool_context(domain.load_base(), tier="full", images_allowed=False)
    _payload, no_images = scene_overview(blind, "all")
    assert no_images == [] and "text-only" in _payload["note"]


def test_switch_off_leaves_the_tool_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import samcloud.assistant.review_tools_visual as visual

    monkeypatch.setattr(visual, "scene_overview_enabled", lambda: False)
    from samcloud.assistant.review_tools import review_read_tools
    from samcloud.assistant.review_tools_outdoor import outdoor_review_read_tools

    assert "scene_overview" not in {tool.name for tool in review_read_tools()}
    assert "scene_overview" not in {tool.name for tool in outdoor_review_read_tools()}


def test_lean_review_gets_no_tool_but_a_text_index(tmp_path: Path) -> None:
    project = _indoor_project(tmp_path)
    domain = IndoorDomain(project, LEVEL_ID)
    from samcloud.assistant.tools import tool_specs

    lean = {spec.name for spec in tool_specs(domain, "full", review=True, lean=True)}
    full = {spec.name for spec in tool_specs(domain, "full", review=True, lean=False)}
    assert "scene_overview" not in lean
    assert "scene_overview" in full
    text = overview_index_text(project, LEVEL_ID, "indoor")
    assert isinstance(text, str)
    data = json.loads(text)
    assert data["images"] and "text-only" in data["note"]
    assert "returned" not in data  # no images are attached in the text-only index


def test_outdoor_tool_returns_site_and_building_facades() -> None:
    from assistant_outdoor_synthetic import shared_project
    from samcloud.assistant.domains.outdoor import OutdoorDomain
    from samcloud.assistant.review_tools_visual import scene_overview

    project = shared_project()
    domain = OutdoorDomain(project, "site", mode="outdoor")
    ctx = domain.tool_context(domain.load_base(), tier="full", images_allowed=True)
    payload, images = scene_overview(ctx, "building:building-1")
    assert len(images) == 4
    assert payload["index"] and all(
        entry["element_id"] == "building-1"
        for entry in payload["index"]
        if entry["kind"] in ("roof", "facade")
    )
    site, site_images = scene_overview(ctx, "site")
    assert len(site_images) == 1 and "site_top" in site["returned"][0]


# ---------------------------------------------------------------------------------------------- privacy pre-step


def test_prepare_dossiers_builds_privacy_masks_before_photos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from samcloud.assistant import review
    from samcloud.assistant.dossier.adapters import IndoorAdapter
    from samcloud.assistant.dossier.build import DossierBuilder
    from samcloud.assistant.visual import privacy_masks

    project = _indoor_project(tmp_path)
    domain = IndoorDomain(project, LEVEL_ID)
    base = domain.load_base()
    calls: list[str] = []

    def fake_ensure(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        calls.append("privacy")
        return {"status": "ok", "built": 0, "reused": 7, "missing": []}

    monkeypatch.setattr(privacy_masks, "ensure_privacy_masks", fake_ensure)

    def fake_photos(self: Any, item: Any, max_images: int) -> dict[str, Any]:  # noqa: ANN001 - test double
        calls.append("photos")
        return {"images": []}

    monkeypatch.setattr(IndoorAdapter, "photos", fake_photos)

    def fake_build_all(self: Any, deadline: Any = None, review: bool = False) -> dict[str, Any]:  # noqa: ANN001 - test double
        calls.append("build")
        items = self.adapter.items()
        if items:
            self.adapter.photos(items[0], 1)
        return {
            "dossiers": {},
            "clusters": [],
            "stats": {"built": 0, "cached": 0, "bytes": 0, "seconds": 0.0},
        }

    monkeypatch.setattr(DossierBuilder, "build_all", fake_build_all)

    report = SimpleNamespace(notes=[])
    settings = SimpleNamespace(review_dossiers=True, review_dossier_seconds=1)
    session = privacy_masks.PrivacySession()
    import time as _time

    before = _time.monotonic()
    texts, clusters = review._prepare_dossiers(
        project,
        LEVEL_ID,
        "indoor",
        domain,
        base,
        settings,
        timeout=10.0,
        photos=True,
        log=lambda _message: None,
        report=report,
        session=session,
    )
    assert texts == {} and clusters == []
    # no pre-step over every project image any more (the v3 hang): the masks of exactly the picked dossier photos
    # are made on demand inside the photo selection, within the privacy session bounded by the dossier deadline
    assert "privacy" not in calls and "photos" in calls
    assert session.deadline is not None and before < session.deadline <= _time.monotonic() + 5.0
    assert any(note.startswith("privacy masks for dossier photos:") for note in report.notes)


def test_prepare_dossiers_skips_privacy_masks_without_photos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from samcloud.assistant import review
    from samcloud.assistant.dossier.build import DossierBuilder
    from samcloud.assistant.visual import privacy_masks

    project = _indoor_project(tmp_path)
    domain = IndoorDomain(project, LEVEL_ID)
    calls: list[str] = []

    monkeypatch.setattr(
        privacy_masks,
        "ensure_privacy_masks",
        lambda *_a, **_k: calls.append("privacy") or {},
    )
    monkeypatch.setattr(
        DossierBuilder,
        "build_all",
        lambda self, deadline=None, review=False: {
            "dossiers": {},
            "clusters": [],
            "stats": {"built": 0, "cached": 0, "bytes": 0, "seconds": 0.0},
        },
    )
    report = SimpleNamespace(notes=[])
    settings = SimpleNamespace(review_dossiers=True, review_dossier_seconds=1)
    review._prepare_dossiers(
        project,
        LEVEL_ID,
        "indoor",
        domain,
        domain.load_base(),
        settings,
        timeout=10.0,
        photos=False,
        log=lambda _message: None,
        report=report,
    )
    assert calls == [] and not any(
        note.startswith("privacy masks:") for note in report.notes
    )
