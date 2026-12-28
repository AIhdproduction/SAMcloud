# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Deterministic tests for dossier splats, batch rendering, review delivery, agent image budget, and dossier tool images."""

from __future__ import annotations

import importlib
import json
import logging
import os
import tempfile
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from assistant_synthetic import LEVEL_ID, make_plan, make_project
from samcloud.assistant import agent as agent_module
from samcloud.assistant import prompts_review, review, splat_view
from samcloud.assistant.domains.base import ToolDef
from samcloud.assistant.domains.indoor import IndoorDomain
from samcloud.assistant.dossier import DossierBuilder, IndoorAdapter, dossier_dir, load_dossier, render, splats
from samcloud.assistant.dossier.build import SPLAT_MAX_TRIES
from samcloud.assistant.review_tools_dossier import object_dossier
from samcloud.bim.plan_model import PlanOpening
from samcloud.splat import render_views
from samcloud.tools.class_audit.cameras import look_at
from test_assistant_agent import FakeProvider, call, say
from test_assistant_review import CREDS, _settings, _use


@pytest.fixture(autouse=True)
def _private_config(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


@pytest.fixture
def scene(tmp_path, monkeypatch):
    project = make_project(tmp_path, with_cloud=False)
    folder = project / "products" / "splat"
    folder.mkdir(parents=True, exist_ok=True)
    product = folder / "view.sog"
    product.write_bytes(b"test")
    meta = folder / "splat_meta.json"
    meta.write_text(json.dumps({"default_file": "normal", "files": {"normal": {"path": product.name}}}), encoding="utf-8")
    calls = []
    pixels = np.random.default_rng(42).integers(0, 255, (768, 1024, 3), np.uint8)

    def draw(project, cameras, out, *, timeout_s):
        calls.append((cameras, timeout_s))
        return [out / (camera["name"] + ".png") for camera in cameras]

    monkeypatch.setattr(render_views, "render_views", draw)
    monkeypatch.setattr(splat_view, "unavailable", lambda project: "")
    monkeypatch.setattr(splat_view, "_gpu_busy", lambda: "")
    monkeypatch.setattr(splat_view, "_private", lambda project, path: pixels)
    monkeypatch.setattr(splat_view, "camera_for", lambda project, model, eye, target, *a, **kw: (look_at(eye, target), 1))
    monkeypatch.setattr(IndoorAdapter, "photos", lambda *a: {})
    monkeypatch.setattr(IndoorAdapter, "fit", lambda *a: {})
    monkeypatch.setattr(render, "top_view", lambda *a: b"top")
    monkeypatch.setattr(render, "section_view", lambda *a: b"section")
    return SimpleNamespace(
        project=project,
        adapter=IndoorAdapter(project, LEVEL_ID, make_plan()),
        calls=calls,
        pixels=pixels,
        product=product,
        meta=meta,
    )


def test_splats_draw_uses_drawing_folder_and_cleans_up_on_error(scene, tmp_path, monkeypatch):
    import psutil

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(psutil, "pid_exists", lambda pid: pid != 999999)
    stale = tmp_path / f"{splat_view.TEMP_PREFIX}999999_old"
    stale.mkdir()
    (stale / "unmasked.png").write_bytes(b"leak")
    seen_folders = []

    def failing_render(project, cameras, out, *, timeout_s):
        seen_folders.append(out)
        (out / "temp.png").write_bytes(b"raw")
        raise RuntimeError("render crash")

    monkeypatch.setattr(render_views, "render_views", failing_render)
    with pytest.raises(RuntimeError, match="render crash"):
        splats.draw(scene.adapter, [scene.adapter.item("O002")], time.monotonic() + 10.0, lambda rgb: b"jpg")
    assert not stale.exists()
    assert len(seen_folders) == 1
    assert seen_folders[0].name.startswith(f"{splat_view.TEMP_PREFIX}{os.getpid()}_")
    assert not seen_folders[0].exists()


def test_dossier_splat_retry_limit_single_timeout_and_batch_packets(scene, monkeypatch, caplog):
    # Single call timeout is capped at <= 120 s.
    DossierBuilder(scene.adapter).build(scene.adapter.item("O002"))
    assert 0 < scene.calls[0][1] <= 120.0

    # After render error or timeout: splat_pending stays; single build() renders at most SPLAT_MAX_TRIES times per object, without warning.
    draw_calls = 0

    def always_timeout(*_args, **_kwargs):
        nonlocal draw_calls
        draw_calls += 1
        return {}

    monkeypatch.setattr(splats, "draw", always_timeout)
    builder = DossierBuilder(scene.adapter)
    with caplog.at_level(logging.WARNING):
        for tries in range(1, SPLAT_MAX_TRIES + 1):
            dossier = builder.build(scene.adapter.item("O001"))
            assert dossier.get("splat_pending") is True and dossier.get("splat_tries") == tries and draw_calls == tries
        stopped = builder.build(scene.adapter.item("O001"))
        assert stopped.get("splat_pending") is True and stopped.get("splat_tries") == SPLAT_MAX_TRIES
        assert draw_calls == SPLAT_MAX_TRIES
        other = builder.build(scene.adapter.item("F001"))
        assert other.get("splat_pending") is True and other.get("splat_tries") == 1
        assert draw_calls == SPLAT_MAX_TRIES + 1
    assert not [r for r in caplog.records if r.levelno == logging.WARNING and "skipping remaining batches" in r.message]

    # Across object_dossier calls: pending from an earlier build retries up to SPLAT_MAX_TRIES, keeps splat_pending, then stops;
    # a subsequent batch run still tries once more.
    draw_calls = 0
    monkeypatch.setattr(splats, "draw", always_timeout)
    DossierBuilder(scene.adapter).build(scene.adapter.item("O001"), force=True)
    assert draw_calls == 1 and load_dossier(scene.project, LEVEL_ID, "O001").get("splat_pending") is True
    ctx = IndoorDomain(scene.project, LEVEL_ID).tool_context(scene.adapter.model, tier="full", images_allowed=True)
    for tries in range(2, SPLAT_MAX_TRIES + 1):
        object_dossier(ctx, "O001")
        assert draw_calls == tries and load_dossier(scene.project, LEVEL_ID, "O001").get("splat_pending") is True
    object_dossier(ctx, "O001")
    assert draw_calls == SPLAT_MAX_TRIES and load_dossier(scene.project, LEVEL_ID, "O001").get("splat_pending") is True
    DossierBuilder(scene.adapter).build_all(ids=["O001"], clusters=False)
    assert draw_calls == SPLAT_MAX_TRIES + 1
    assert load_dossier(scene.project, LEVEL_ID, "O001").get("splat_pending") is True

    # Batch rendering splits into packets of at most 40 objects; timeout on packet 2 keeps packet 1.
    plan = make_plan()
    plan.furniture = []
    plan.openings = [
        PlanOpening(
            f"O{i:03d}",
            "window",
            [1.0 + (i % 10) * 0.5, 0.0],
            0.6,
            0.0,
            0.30,
            host_wall_id="W001",
            sill_m=0.9,
            head_m=2.1,
        )
        for i in range(1, 51)
    ]
    adapter = IndoorAdapter(scene.project, LEVEL_ID, plan)
    packets = []

    def packet_draw(adp, items, deadline, encode):
        packets.append(len(items))
        if len(packets) == 1:
            return {item.id: {"front": b"\xff\xd8\xffok"} for item in items}
        return {}

    monkeypatch.setattr(splats, "draw", packet_draw)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        res = DossierBuilder(adapter).build_all(clusters=False)["dossiers"]
    assert packets == [40, 10]
    assert res["O001"].get("splats") and "splats" not in res["O045"]
    assert not [r for r in caplog.records if r.levelno == logging.WARNING and "skipping remaining batches" in r.message]

    # Batch run warns once after two consecutive empty packets and skips remaining batches.
    plan.openings = [
        PlanOpening(
            f"O{i:03d}",
            "window",
            [1.0 + (i % 10) * 0.5, 0.0],
            0.6,
            0.0,
            0.30,
            host_wall_id="W001",
            sill_m=0.9,
            head_m=2.1,
        )
        for i in range(101, 186)
    ]
    empty_packets = []

    def empty_draw(adp, items, deadline, encode):
        empty_packets.append(len(items))
        return {}

    monkeypatch.setattr(splats, "draw", empty_draw)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        DossierBuilder(IndoorAdapter(scene.project, LEVEL_ID, plan)).build_all(clusters=False)
    assert empty_packets == [40, 40]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and "skipping remaining batches" in r.message]
    assert len(warnings) == 1


def test_combine_views_stitches_side_by_side_at_equal_height():
    rng = np.random.default_rng(17)
    left = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    right = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    left_jpg = cv2.imencode(".jpg", left)[1].tobytes()
    right_jpg = cv2.imencode(".jpg", right)[1].tobytes()
    combined = splats.combine_views([("front", left_jpg), ("oblique", right_jpg)])
    decoded = cv2.imdecode(np.frombuffer(combined, np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape[0] == 240 + 24
    assert decoded.shape[1] == 320 + 4 + 320


def test_review_splats_only_for_openings_and_doubtful_without_shrinking_batches(scene, monkeypatch):
    seen_batches = []
    reply = 'REVIEW {"elements":[],"suggestions":[]}'

    class Recording(FakeProvider):
        def context_window_for(self, info):
            return 131072

        def chat(self, messages, tools, **kwargs):
            seen_batches.append((messages[-1].content, list(messages[-1].images)))
            self.script = [say(reply)]
            return super().chat(messages, tools, **kwargs)

    provider = _use(monkeypatch, Recording([], images=True))
    settings = _settings(
        review_photos=True,
        review_shape_probes=0,
        review_batch_size=5,
        review_provider_profiles={"default": {"images_per_call": 1, "images_per_turn": 2}},
    )
    report = review.run_review(scene.project, LEVEL_ID, kind="indoor", settings=settings, creds=CREDS, logger=lambda _: None)
    assert report.status in ("ok", "no_changes"), report.reason
    # Opening batch (O001, O002) is NOT split despite images_per_call=1; capped at 1 combined image.
    opening_turn = next((content, imgs) for content, imgs in seen_batches if '"O001"' in content and '"O002"' in content)
    assert len(opening_turn[1]) == 1
    assert sum(label in opening_turn[0] for label in ("O001 (front+oblique)", "O002 (front+oblique)")) == 1
    assert prompts_review.splat_hint(review._lang()) in opening_turn[0]
    # Clean furniture F001 gets NO automatic splat, while splat_view remains offered as a tool.
    furn_turn = next((content, imgs) for content, imgs in seen_batches if '"F001"' in content and "Review batch" in content)
    assert furn_turn[1] == [] and "Splat views in order" not in furn_turn[0]
    assert "splat_view" in provider.tools_seen[0]

    # Non-opening with a doubt/finding in its dossier (fit.doubtful=True) DOES get an automatic splat.
    seen_batches.clear()
    monkeypatch.setattr(
        IndoorAdapter,
        "fit",
        lambda self, item: {"doubtful": True, "reasons": ["uncertain"]} if item.id == "F001" else {},
    )
    # In production, a new finding changes the key; bump DOSSIER_VERSION here to invalidate the cached dossier.
    dossier_build = importlib.import_module("samcloud.assistant.dossier.build")
    monkeypatch.setattr(dossier_build, "DOSSIER_VERSION", dossier_build.DOSSIER_VERSION + 1)
    report2 = review.run_review(scene.project, LEVEL_ID, kind="indoor", settings=settings, creds=CREDS, logger=lambda _: None)
    assert report2.status in ("ok", "no_changes"), report2.reason
    doubtful_furn = next((content, imgs) for content, imgs in seen_batches if '"F001"' in content and "Review batch" in content)
    assert len(doubtful_furn[1]) == 1 and "F001 (front+oblique)" in doubtful_furn[0]


def test_agent_image_trimming_only_with_splats_and_reports_omitted(scene, monkeypatch):
    from samcloud.assistant.tools import ToolResult

    pics = [b"\x89PNGa", b"\x89PNGb", b"\x89PNGc"]
    extra = [
        ToolDef(
            "multi_pic",
            "Return 3 images.",
            {"type": "object", "properties": {}},
            lambda ctx, c, args: ToolResult(json.dumps({"ok": True, "images": 3}), list(pics)),
            "read",
        )
    ]
    orig_read = IndoorDomain.read_tools
    monkeypatch.setattr(IndoorDomain, "read_tools", lambda self, tier="elements": [*orig_read(self, tier), *extra])

    settings = _settings()
    settings.review_images_per_call = 1
    settings.review_images_per_turn = 2
    # Without splats: exact cc7d9da behavior (no trimming or recounting).
    no_splat = FakeProvider([call("multi_pic"), say("done")], images=True)
    agent_module.run_turn(
        project=scene.project,
        level_id=LEVEL_ID,
        prompt="check",
        selection=[],
        settings=settings,
        creds={},
        provider=no_splat,
        review=True,
    )
    assert len(no_splat.requests[1][-1].images) == 3
    assert "images_omitted" not in next(m.content for m in no_splat.requests[1] if m.role == "tool")

    # With splat images in the turn: trimmed to allowed=1 and omitted count reported in tool output.
    with_splat = FakeProvider([call("multi_pic"), say("done")], images=True)
    res_yes = agent_module.run_turn(
        project=scene.project,
        level_id=LEVEL_ID,
        prompt="check",
        selection=[],
        settings=settings,
        creds={},
        provider=with_splat,
        review=True,
        images=[b"\xff\xd8\xffsplat"],
    )
    assert len(with_splat.requests[1][-1].images) == 1
    assert res_yes.tool_stats["images"] == 2
    payload = json.loads(next(m.content for m in with_splat.requests[1] if m.role == "tool"))
    assert payload["images_omitted"] == 2 and "omitted" in payload["image_budget_note"]


def test_object_dossier_image_priority_for_openings_and_other_items(scene, monkeypatch):
    fake_jpg = cv2.imencode(".jpg", np.zeros((32, 32, 3), dtype=np.uint8))[1].tobytes()
    monkeypatch.setattr(
        IndoorAdapter,
        "photos",
        lambda self, item, n: {"images": [fake_jpg, fake_jpg], "views": [{"view": "v1"}, {"view": "v2"}]},
    )
    ctx = IndoorDomain(scene.project, LEVEL_ID).tool_context(scene.adapter.model, tier="full", images_allowed=True)

    payload_open, imgs_open = object_dossier(ctx, "O002", max_images=3)
    assert len(imgs_open) == 3
    assert payload_open["images_sent"][:2] == ["top.png", "side.png"]
    assert payload_open["images_sent"][2].startswith("splat_")

    payload_f3, imgs_f3 = object_dossier(ctx, "F001", max_images=3)
    assert len(imgs_f3) == 3 and payload_f3["images_sent"] == ["top.png", "side.png", "photo_1.jpg"]

    payload_f4, imgs_f4 = object_dossier(ctx, "F001", max_images=4)
    assert len(imgs_f4) == 4
    assert payload_f4["images_sent"][:3] == ["top.png", "side.png", "photo_1.jpg"]
    assert payload_f4["images_sent"][3].startswith("splat_")
