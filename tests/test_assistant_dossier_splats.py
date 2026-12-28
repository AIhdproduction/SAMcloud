# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""CPU-only dossier and review checks with a simulated renderer and recording providers."""

import json
import logging
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from assistant_synthetic import LEVEL_ID, make_plan, make_project
from samcloud.assistant import prompts_review, review, splat_view
from samcloud.assistant.dossier import DossierBuilder, IndoorAdapter, dossier_dir, load_dossier
from samcloud.assistant.dossier import render, splats
from samcloud.assistant.providers.base import Usage
from samcloud.splat import render_views
from samcloud.tools.class_audit.cameras import look_at
from test_assistant_agent import FakeProvider, say
from test_assistant_review import CREDS, _settings, _use


@pytest.fixture
def scene(tmp_path, monkeypatch):
    project = make_project(tmp_path, with_cloud=False)
    folder = project / "products" / "splat"
    folder.mkdir(parents=True, exist_ok=True)
    product = folder / "view.sog"
    product.write_bytes(b"test")
    meta = folder / "splat_meta.json"
    meta.write_text(json.dumps({"default_file": "normal", "files": {"normal": {"path": product.name}}}))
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
    return SimpleNamespace(project=project, adapter=IndoorAdapter(project, LEVEL_ID, make_plan()), calls=calls,
                           pixels=pixels, product=product, meta=meta)


def test_one_render_batch_with_two_angles_and_a_current_cache_key(scene):
    builder = DossierBuilder(scene.adapter, quality={"W001": ["uncertain"]})
    ids = ["O002", "F001", "W001", "W002"]
    data = builder.build_all(ids=ids, clusters=False, deadline=time.monotonic() + 30)["dossiers"]
    assert len(scene.calls) == 1 and 0 < scene.calls[0][1] <= 30
    for key in ids[:2]:
        assert [v["view"] for v in data[key]["splats"]] == ["front", "oblique"]
        folder = dossier_dir(scene.project, LEVEL_ID, key)
        assert max(cv2.imread(str(folder / "splat_front.jpg")).shape) == 640
    # The partition runs straight into the centre of this wall, blocking its frontal view.
    assert [v["view"] for v in data["W001"]["splats"]] == ["oblique"]
    assert "splats" not in data["W002"]
    cameras = scene.calls[0][0]
    assert len(cameras) == 5 and cameras[1]["pose"] != cameras[2]["pose"]
    assert builder.build_all(ids=ids, clusters=False)["stats"]["cached"] == 4
    assert len(scene.calls) == 1
    scene.product.write_bytes(b"updated")
    assert builder.build(scene.adapter.item("O002"))["key"] != data["O002"]["key"]
    assert len(scene.calls) == 2


@pytest.mark.parametrize("case", ["missing", "stale", "photos_off", "no_gpu", "busy", "unmasked", "fog"])
def test_unusable_splats_never_leave_the_dossier_cache(scene, monkeypatch, case):
    item = scene.adapter.item("O002")
    assert DossierBuilder(scene.adapter).build(item)["splats"]
    if case == "missing":
        scene.meta.write_text("{}")
    elif case == "stale":
        scene.meta.write_text(json.dumps({**json.loads(scene.meta.read_text()), "photos_changed": True}))
    elif case == "no_gpu":
        monkeypatch.setattr(splat_view, "unavailable", lambda project: "no GPU")
    elif case == "busy":
        monkeypatch.setattr(splat_view, "_gpu_busy", lambda: "busy")
    elif case == "unmasked":
        monkeypatch.setattr(splat_view, "_private", lambda *a: None)
    elif case == "fog":
        scene.pixels[:] = 120
    builder = DossierBuilder(scene.adapter, photos=case != "photos_off")
    dossier = builder.build(item, force=case in ("busy", "unmasked", "fog"))
    assert dossier["images"] == ["top.png", "side.png"] and not dossier.get("splats")
    assert len(scene.calls) == (2 if case in ("fog", "unmasked") else 1)
    if case == "busy":
        monkeypatch.setattr(splat_view, "_gpu_busy", lambda: "")
        assert builder.build(item)["splats"]


def test_splat_quality_depends_on_the_target():
    sharp = np.random.default_rng(3).integers(0, 255, (240, 320, 3), np.uint8)
    assert splats.useful(sharp)
    assert not splats.useful(cv2.GaussianBlur(sharp, (31, 31), 10))
    assert not splats.useful(np.zeros_like(sharp))
    sharp[50:190, 70:250] = 190
    assert not splats.useful(sharp)


@pytest.mark.parametrize("agentic,photos", [(False, True), (True, True), (False, False)])
def test_review_delivers_splats_without_a_tool_call(scene, monkeypatch, agentic, photos):
    received = []
    reply = 'REVIEW {"elements":[],"suggestions":[]}'

    class Recording(FakeProvider):
        def context_window_for(self, info):
            return 131072

        def chat(self, messages, tools, **kwargs):
            received.extend((msg.content, msg.images) for msg in messages if msg.images)
            self.script = [say(reply)]
            return super().chat(messages, tools, **kwargs)

        def run_agent(self, system, prompt, tools, handler, **kwargs):
            if kwargs.get("images"):
                received.append((prompt, kwargs["images"]))
            return SimpleNamespace(text=reply, usage=Usage(100, 10), num_turns=1)

    provider = _use(monkeypatch, Recording([], images=True))
    provider.agentic = agentic
    settings = _settings(review_photos=photos, review_shape_probes=0,
                         review_provider_profiles={"default": {"images_per_call": 2, "images_per_turn": 3}})
    report = review.run_review(scene.project, LEVEL_ID, kind="indoor", settings=settings, creds=CREDS, logger=lambda _: None)
    assert report.status in ("ok", "no_changes"), report.reason
    assert bool(received) == photos and bool(scene.calls) == photos
    if photos:
        assert any("O002 (front+oblique)" in text for text, _ in received)
        for text, images in received:
            line = next(part for part in text.splitlines() if part.startswith("Splat views in order"))
            names = line.split(": ", 1)[1].split(", ")
            assert 1 <= len(images) == len(names) <= 2
            for data in images:
                assert data.startswith(b"\xff\xd8")
                decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                assert decoded is not None and decoded.shape[1] > decoded.shape[0]
        assert report.photos_used == sum(len(images) for _, images in received)
        assert any(prompts_review.splat_hint(review._lang()) in text for text, _ in received)
    else:
        assert not any("Splat views in order" in m.content or prompts_review.splat_hint("en") in m.content
                       or prompts_review.splat_hint("de") in m.content
                       for req in provider.requests for m in req)


@pytest.mark.parametrize("case", ["ok", "photos_off", "stale", "fog", "busy"])
def test_prepare_dossiers_routes_splats_to_review_and_tracks_pending(scene, monkeypatch, case):
    if case == "stale":
        scene.meta.write_text(json.dumps({**json.loads(scene.meta.read_text()), "photos_changed": True}))
    elif case == "fog":
        scene.pixels[:] = 120
    elif case == "busy":
        monkeypatch.setattr(splat_view, "_gpu_busy", lambda: "busy")
    domain = review._domain(scene.project, LEVEL_ID, "indoor")
    base = domain.load_base()
    splat_images = {}
    report = review.ReviewReport(scope=LEVEL_ID, kind="indoor")
    review._prepare_dossiers(
        scene.project, LEVEL_ID, "indoor", domain, base, _settings(),
        60.0, case != "photos_off", lambda _: None, report, splat_images=splat_images,
    )
    folder = dossier_dir(scene.project, LEVEL_ID, "O002")
    dossier = load_dossier(scene.project, LEVEL_ID, "O002")
    assert dossier is not None
    if case == "ok":
        assert (folder / "splat_front.jpg").is_file() and (folder / "splat_oblique.jpg").is_file()
        assert [view for view, _ in splat_images["O002"]] == ["front", "oblique"]
        assert all(data.startswith(b"\xff\xd8") for _, data in splat_images["O002"])
        assert "splat_pending" not in dossier
    else:
        assert not splat_images
        assert not (folder / "splat_front.jpg").exists() and not (folder / "splat_oblique.jpg").exists()
        if case == "fog":
            assert "splat_pending" not in dossier and not dossier.get("splats")
            calls_before = len(scene.calls)
            assert DossierBuilder(scene.adapter).build_all(ids=["O002"], clusters=False)["stats"]["cached"] == 1
            assert len(scene.calls) == calls_before
        elif case == "busy":
            assert dossier.get("splat_pending") is True and not dossier.get("splats")
            monkeypatch.setattr(splat_view, "_gpu_busy", lambda: "")
            retried = {}
            review._prepare_dossiers(
                scene.project, LEVEL_ID, "indoor", domain, base, _settings(),
                60.0, True, lambda _: None, report, splat_images=retried,
            )
            assert [view for view, _ in retried["O002"]] == ["front", "oblique"]
            assert "splat_pending" not in load_dossier(scene.project, LEVEL_ID, "O002")


def test_cached_photo_dossier_serves_no_photos_without_leaking_splats(scene):
    item = scene.adapter.item("O002")
    with_splats = DossierBuilder(scene.adapter).build(item)
    assert with_splats.get("splats")
    without_photos = DossierBuilder(scene.adapter, photos=False).build(item)
    assert without_photos["images"] == ["top.png", "side.png"]
    assert not without_photos.get("splats") and not without_photos.get("photos")
    assert len(scene.calls) == 1
    assert DossierBuilder(scene.adapter).build(item)["splats"]
    assert len(scene.calls) == 1


def test_add_splats_logs_warning_on_renderer_error(scene, monkeypatch, caplog):
    monkeypatch.setattr(splats, "draw", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    with caplog.at_level(logging.WARNING):
        dossier = DossierBuilder(scene.adapter).build(scene.adapter.item("O002"))
    assert dossier.get("splat_pending") is True
    assert any(record.levelno == logging.WARNING and "boom" in record.message for record in caplog.records)


def test_review_batch_renders_splats_only_for_openings_and_doubtful_objects(scene):
    from samcloud.assistant import review_tools_dossier

    builder = DossierBuilder(scene.adapter)
    data = builder.build_all(ids=["O002", "F001"], clusters=False, review=True)["dossiers"]
    assert len(scene.calls) == 1
    assert len(scene.calls[0][0]) == 2  # only O002 (front + oblique), not F001
    assert [v["view"] for v in data["O002"]["splats"]] == ["front", "oblique"]
    assert "splats" not in data["F001"]

    # A single object_dossier call still renders splats for F001.
    ctx = SimpleNamespace(
        project=scene.project,
        level_id=LEVEL_ID,
        proposal=SimpleNamespace(plan=scene.adapter.model),
        images_allowed=True,
        settings=_settings(),
        get_cloud=lambda: None,
    )
    payload, images = review_tools_dossier.object_dossier(ctx, "F001", max_images=3)
    assert len(scene.calls) == 2
    assert len(images) == 3 and images[2].startswith(b"\xff\xd8")
    assert payload["images_sent"] == ["top.png", "side.png", "splat_front+oblique.jpg"]
    assert [v["view"] for v in payload["splats"]] == ["front", "oblique"]
