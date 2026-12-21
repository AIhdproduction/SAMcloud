# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""AI assistant on weak point clouds: text_only auto, cloud quality map, photo evidence (multi-view masks), the photo
ops (add_opening, fit_furniture_from_photos, refit_wall_from_photos), the read-only script data and privacy.

Everything is synthetic: look-at cameras in plan metres, SAM label rasters drawn from boxes, small hand-made clouds.
No GPU, no SAM, no LLM, no real project."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from assistant_synthetic import CEILING_Z, FLOOR_Z, LEVEL_ID, make_plan, make_project
from samcloud.assistant import photo_evidence
from samcloud.assistant.edits import EditError, EditOp, Proposal
from samcloud.assistant.pointcloud import ProjectCloud
from samcloud.tools.class_audit.cameras import look_at

TABLE = (5.2, 6.4, 1.2, 2.0, 0.0, 0.75)  # x0, x1, y0, y1, z0, z1 (plan metres, heights above the floor)
TABLE_SEARCH = {"x": [4.8, 6.8], "y": [0.8, 2.4]}
WINDOW = (5.0, 6.2, 4.86, 5.14, 0.9, 2.1)  # a window in the north wall W003 that the plan does not have
CLASS_FURNITURE, CLASS_WINDOW = 17, 6


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Never read the real user's AI settings / credentials; a clean photo-evidence registry per test."""
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    photo_evidence.clear()
    yield
    photo_evidence.clear()


# ------------------------------------------------------------------------------------------------------- helpers
def _render(camera, boxes, width: int = 320, height: int = 240) -> np.ndarray:
    """SAM-like label raster of solid boxes (x0, x1, y0, y1, z0, z1, class) seen by a full-size look-at camera."""
    import cv2

    labels = np.zeros((height, width), np.int16)
    sx, sy = width / camera.width, height / camera.height
    for x0, x1, y0, y1, z0, z1, code in boxes:
        corners = np.asarray([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=float)
        cam = corners @ camera.rotation.T + camera.translation
        u = (camera.fx * cam[:, 0] / cam[:, 2] + camera.cx) * sx
        v = (camera.fy * cam[:, 1] / cam[:, 2] + camera.cy) * sy
        hull = cv2.convexHull(np.column_stack((u, v)).astype(np.float32))
        drawn = np.zeros((height, width), np.uint8)
        cv2.fillConvexPoly(drawn, np.round(hull).astype(np.int32), 1)
        labels[drawn > 0] = code
    return labels


def _source(cameras, boxes) -> photo_evidence.PhotoSource:
    views = [photo_evidence.PhotoView.from_camera(camera, _render(camera, boxes)) for camera in cameras]
    return photo_evidence.PhotoSource(views, lambda points: np.asarray(points, dtype=float))


def _table_cameras():
    centre = ((TABLE[0] + TABLE[1]) / 2.0, (TABLE[2] + TABLE[3]) / 2.0, 0.4)
    return [look_at((5.8, 4.6, 1.5), centre, width=640, height=480, name="north.jpg"),
            look_at((7.7, 1.6, 1.5), centre, width=640, height=480, name="east.jpg")]


def _table_source() -> photo_evidence.PhotoSource:
    return _source(_table_cameras(), [(*TABLE, CLASS_FURNITURE)])


def _window_source() -> photo_evidence.PhotoSource:
    target = (5.6, 5.0, 1.5)
    cameras = [look_at((4.6, 1.4, 1.4), target, width=640, height=480, name="left.jpg"),
               look_at((7.2, 1.8, 1.4), target, width=640, height=480, name="right.jpg")]
    return _source(cameras, [(*WINDOW, CLASS_WINDOW)])


def _cloud(points_m: np.ndarray, classes: np.ndarray) -> ProjectCloud:
    """A classified cloud of the synthetic plan frame (units_per_metre 1) from plan metres + heights above the floor."""
    xyz = np.asarray(points_m, dtype=float).reshape(-1, 3).copy()
    xyz[:, 2] += FLOOR_Z
    return ProjectCloud(xyz, np.asarray(classes, dtype=np.uint8), units_per_metre=1.0, floor_z=FLOOR_Z,
                        ceiling_z=CEILING_Z)


def _floor_grid(x0: float, x1: float, y0: float, y1: float, step: float) -> np.ndarray:
    xs, ys = np.arange(x0 + step / 3, x1, step), np.arange(y0 + step / 3, y1, step)
    grid = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    return np.column_stack((grid, np.zeros(len(grid))))


def _thin_cloud() -> ProjectCloud:
    """A weak scan: a sparse floor and only a handful of table points (no point evidence for the table)."""
    floor = _floor_grid(4.1, 7.85, 0.15, 4.85, 0.35)
    table = np.asarray([[5.5, 1.5, 0.75], [6.1, 1.7, 0.74], [5.9, 1.3, 0.75]])
    return _cloud(np.vstack((floor, table)), np.concatenate((np.full(len(floor), 4), np.full(len(table), CLASS_FURNITURE))))


def _dense_empty_cloud() -> ProjectCloud:
    """A dense scan of an empty floor: it shows that there is NO table."""
    floor = _floor_grid(4.1, 7.85, 0.15, 4.85, 0.03)
    return _cloud(floor, np.full(len(floor), 4))


# ------------------------------------------------------------------------------------------- 1. text_only auto
def test_text_only_auto_is_the_default_and_explicit_true_is_respected(tmp_path: Path) -> None:
    import yaml

    from samcloud.assistant import settings as ai_settings

    assert yaml.safe_load(ai_settings.DEFAULTS_PATH.read_text(encoding="utf-8"))["text_only"] == "auto"
    loaded = ai_settings.load_settings()
    assert (loaded.text_only, loaded.text_only_mode) == (False, "auto")
    assert ai_settings.images_allowed(loaded, True) is True  # a vision model gets the photos
    assert ai_settings.images_allowed(loaded, False) is False  # a text model gets none
    assert ai_settings.images_allowed(loaded, None) is False  # unknown capability: no images
    assert ai_settings.normalize_text_only(True) == (True, "on")
    assert ai_settings.normalize_text_only("false") == (False, "off")
    assert ai_settings.normalize_text_only(None) == (False, "auto")
    legacy = ai_settings.AssistantSettings()
    ai_settings._apply(legacy, {"text_only": True})  # no marker: the old card's default, not a user choice
    assert ai_settings.images_allowed(legacy, True) is True and legacy.text_only_mode == "auto"
    explicit = ai_settings.AssistantSettings()
    ai_settings._apply(explicit, {"text_only": True, "text_only_set_by_user": True})
    assert ai_settings.images_allowed(explicit, True) is False  # a deliberate "text only" is respected
    # saving keeps the automatic choice (no marker), a deliberate true is stored with the marker
    path = ai_settings.save_settings(loaded)
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert saved["text_only"] == "auto" and "text_only_set_by_user" not in saved
    ai_settings.save_settings(explicit)
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert saved["text_only"] is True and saved["text_only_set_by_user"] is True
    assert ai_settings.load_settings().text_only is True
    assert ai_settings.load_settings().privacy_blur is True  # never touched by text_only
    explicit.text_only = False  # switched off again: auto, the marker goes away
    ai_settings.save_settings(explicit)
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert saved["text_only"] == "auto" and "text_only_set_by_user" not in saved


def _user_file(*lines: str) -> None:
    """Write the (test-isolated) user settings file, one yaml line per argument."""
    from samcloud.assistant import settings as ai_settings

    path = ai_settings.user_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line + chr(10) for line in lines), encoding="utf-8")


def test_old_user_file_with_text_only_true_without_marker_keeps_images_on() -> None:
    from samcloud.assistant import settings as ai_settings

    _user_file("provider: ollama", "text_only: true", "chat_photos: true", "review_photos: true")
    settings = ai_settings.load_settings()
    assert settings.text_only is False and settings.text_only_set_by_user is False
    assert ai_settings.images_allowed(settings, True)
    assert ai_settings.photos_wanted(settings, "chat_photos") and ai_settings.photos_wanted(settings, "review_photos")
    path = ai_settings.save_settings(settings)  # the next save migrates the file to auto
    import yaml

    assert yaml.safe_load(path.read_text(encoding="utf-8"))["text_only"] == "auto"


def test_new_user_file_with_marker_and_text_only_true_switches_images_off_everywhere() -> None:
    from samcloud.assistant import settings as ai_settings

    _user_file("text_only: true", "text_only_set_by_user: true", "chat_photos: true", "review_photos: true")
    settings = ai_settings.load_settings()
    assert settings.text_only is True and settings.text_only_mode == "on"
    assert not ai_settings.images_allowed(settings, True)
    assert not ai_settings.photos_wanted(settings, "chat_photos")
    assert not ai_settings.photos_wanted(settings, "review_photos")
    # each path's own switch also turns photos off, with text only off
    _user_file("text_only: auto", "review_photos: false")
    settings = ai_settings.load_settings()
    assert ai_settings.photos_wanted(settings, "chat_photos") and not ai_settings.photos_wanted(settings, "review_photos")


@pytest.mark.parametrize("marker", [False, True])
def test_review_gets_photos_and_photo_tools_unless_the_user_switched_text_only_on(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marker: bool) -> None:
    from dataclasses import replace

    from samcloud.assistant import review
    from samcloud.assistant import settings as ai_settings
    from test_assistant_agent import FakeProvider, say

    monkeypatch.delenv("SAMCLOUD_AI_REVIEW", raising=False)
    _user_file("text_only: true", *(["text_only_set_by_user: true"] if marker else []))
    project = make_project(tmp_path, with_cloud=True)
    empty = say('REVIEW {"elements": [], "suggestions": []}')

    class Always(FakeProvider):
        def chat(self, messages, tools, **kwargs):
            if not self.script:
                self.script = [empty]
            return super().chat(messages, tools, **kwargs)

    provider = Always([], images=True)  # a vision model
    monkeypatch.setattr("samcloud.assistant.providers.base.get_provider", lambda name, settings, creds: provider)
    settings = replace(ai_settings.load_settings(), enabled=True, auto_review=True, provider="openai",
                       model="fake-model", cost_limit_request_usd=0.0, cost_limit_project_day_usd=0.0,
                       review_batch_size=20)
    report = review.run_review(project, LEVEL_ID, kind="indoor", settings=settings,
                               creds={"openai_api_key": "sk-test-DUMMY-0000"}, logger=lambda _line: None)
    assert report.status in ("ok", "no_changes"), report.reason
    assert report.photos_enabled is (not marker)
    tools = {name for seen in provider.tools_seen for name in seen}
    assert {"photo_evidence", "cloud_quality"} <= tools  # the photo-evidence tools are part of every full review


def test_vision_model_gets_images_with_text_only_auto_and_a_text_model_none(tmp_path: Path) -> None:
    from test_assistant_agent import FakeProvider, call, say, settings_for, turn

    project = make_project(tmp_path)

    def script():
        return [call("section", z_m=1.0, box={"x": [3.0, 5.0], "y": [1.0, 4.0]}), say("ok")]

    auto = settings_for()
    assert (auto.text_only, auto.text_only_mode) == (False, "auto")  # the dataclass default is auto as well
    seeing = FakeProvider(script(), images=True)
    result = turn(project, seeing, "schau", settings=auto)
    images = [image for request in seeing.requests for message in request for image in message.images]
    assert result.error is None and len(images) == 1 and images[0].startswith(b"\x89PNG")
    blind = FakeProvider(script(), images=False)
    turn(project, blind, "schau", settings=settings_for())
    assert not [image for request in blind.requests for message in request for image in message.images]
    forced = FakeProvider(script(), images=True)
    turn(project, forced, "schau", settings=settings_for(text_only=True, text_only_mode="on"))
    assert not [image for request in forced.requests for message in request for image in message.images]


# ------------------------------------------------------------------------------------- 2. photo evidence (hull)
def test_photo_evidence_from_two_synthetic_cameras_gives_position_size_and_height() -> None:
    evidence = photo_evidence.measure_object(_table_source(), TABLE_SEARCH, (CLASS_FURNITURE,), kind="dining_table")
    assert evidence["ok"], evidence["reason"]
    assert sorted(evidence["views"]) == ["east.jpg", "north.jpg"]
    x0, x1, y0, y1, _z0, z1 = TABLE
    assert evidence["center_m"] == pytest.approx([(x0 + x1) / 2.0, (y0 + y1) / 2.0], abs=0.08)
    assert evidence["size_m"] == pytest.approx([x1 - x0, y1 - y0], abs=0.12)
    assert evidence["z_m"][0] == 0.0 and evidence["z_m"][1] == pytest.approx(z1, abs=0.08)
    angle = evidence["angle_deg"] % 90.0
    assert min(angle, 90.0 - angle) < 6.0  # axis-aligned like the table


def test_photo_evidence_needs_two_consistent_views() -> None:
    cameras = _table_cameras()
    single = photo_evidence.PhotoSource([photo_evidence.PhotoView.from_camera(cameras[0], _render(cameras[0], [(*TABLE, 17)]))],
                                        lambda points: np.asarray(points, dtype=float))
    assert not photo_evidence.measure_object(single, TABLE_SEARCH, (17,), kind="dining_table")["ok"]
    # the second photo shows nothing there (a mirror / picture in the first one): no consistent second view
    views = [photo_evidence.PhotoView.from_camera(cameras[0], _render(cameras[0], [(*TABLE, 17)])),
             photo_evidence.PhotoView.from_camera(cameras[1], _render(cameras[1], []))]
    contradicted = photo_evidence.measure_object(photo_evidence.PhotoSource(views, lambda p: np.asarray(p, float)),
                                                 TABLE_SEARCH, (17,), kind="dining_table")
    assert not contradicted["ok"] and contradicted["reason"]
    assert not photo_evidence.measure_object(None, TABLE_SEARCH, (17,))["ok"]


# ------------------------------------------------------------------------- 3. photos replace points only if thin
def test_photo_evidence_replaces_the_point_evidence_only_where_the_cloud_is_thin() -> None:
    from samcloud.assistant.cloud_quality import box_quality
    from samcloud.assistant.evidence import check_evidence, decide_evidence

    evidence = photo_evidence.measure_object(_table_source(), TABLE_SEARCH, (CLASS_FURNITURE,), kind="dining_table")
    thin, dense = _thin_cloud(), _dense_empty_cloud()
    assert box_quality(thin, TABLE_SEARCH)["thin"] and not box_quality(dense, TABLE_SEARCH)["thin"]
    assert not check_evidence(thin, TABLE_SEARCH, "dining_table").ok  # the points alone are not enough
    accepted = decide_evidence(thin, TABLE_SEARCH, "dining_table", photo=evidence)
    assert accepted.ok and accepted.source == "photo"
    refused = decide_evidence(dense, TABLE_SEARCH, "dining_table", photo=evidence)
    assert not refused.ok and refused.key == "assistant.edit.photo_not_thin"
    assert not decide_evidence(thin, TABLE_SEARCH, "dining_table").ok  # no photos: no evidence

    identifier = photo_evidence.register(evidence)
    op = {"op": "fit_furniture_from_photos", "target": None, "params": {"evidence_id": identifier}}
    proposal = Proposal(make_plan())
    changes = proposal.apply(op, cloud=thin)
    item = proposal.plan.furniture[-1]
    assert changes[0].change == "added" and item.fit["evidence"] == "photo" and changes[0].after["evidence"] == "photo"
    with pytest.raises(EditError) as refusal:
        Proposal(make_plan()).apply(op, cloud=dense)
    assert refusal.value.key == "assistant.edit.photo_not_thin"
    # the elements-tier add_furniture keeps its point-only rule (no photo shortcut)
    with pytest.raises(EditError):
        Proposal(make_plan()).apply({"op": "add_furniture", "target": None,
                                     "params": {"box": TABLE_SEARCH, "kind": "dining_table"}}, cloud=thin)


# ------------------------------------------------------------------------------------------- 4. add_opening
def test_add_opening_indoor_is_applied_and_undone(tmp_path: Path) -> None:
    from samcloud.assistant.history import History
    from samcloud.assistant.paths import plan_model_path
    from samcloud.bim.plan_model import load_plan_model

    project = make_project(tmp_path, with_cloud=False)
    plan_file = plan_model_path(project, LEVEL_ID)
    original = plan_file.read_bytes()
    wall = next(w for w in make_plan().walls if w.id == "W003")
    box = photo_evidence.opening_box(make_plan(), wall, center=[5.6, 5.0], width_m=1.2)
    evidence = photo_evidence.measure_object(_window_source(), box, (CLASS_WINDOW,), kind="window", standing=False,
                                             use_depth=False, refine=False)
    assert evidence["ok"], evidence["reason"]
    evidence["wall"] = "W003"
    identifier = photo_evidence.register(evidence)

    proposal = Proposal(load_plan_model(plan_file))
    changes = proposal.apply(EditOp("add_opening", None, {"wall": "W003", "kind": "window", "evidence_id": identifier}))
    opening = next(o for o in proposal.plan.openings if o.id == changes[0].element_id)
    assert changes[0].change == "added" and changes[0].after["evidence"] == "photo" and opening.evidence == "photo"
    assert opening.host_wall_id == "W003" and opening.kind == "window"
    assert opening.width_m == pytest.approx(WINDOW[1] - WINDOW[0], abs=0.25)
    assert opening.center[0] == pytest.approx((WINDOW[0] + WINDOW[1]) / 2.0, abs=0.15)
    assert opening.sill_m == pytest.approx(WINDOW[4], abs=0.15) and opening.head_m == pytest.approx(WINDOW[5], abs=0.15)

    edit_id = History.load(project, LEVEL_ID).accept(proposal, prompt="Fenster aus den Fotos", provider="ollama",
                                                     model="dummy-model")
    applied = load_plan_model(plan_file)
    assert any(o.id == opening.id and o.evidence == "photo" for o in applied.openings)
    History.load(project, LEVEL_ID).undo(edit_id)
    assert plan_file.read_bytes() == original

    # a plain add_opening (no photos) is applied and undone the same way
    plain = Proposal(load_plan_model(plan_file))
    plain.apply(EditOp("add_opening", None, {"wall": "W005", "kind": "door", "position_m": 1.0, "width_m": 0.8}))
    second = History.load(project, LEVEL_ID).accept(plain, prompt="Tür", provider="ollama", model="dummy-model")
    assert len(load_plan_model(plan_file).openings) == 3
    History.load(project, LEVEL_ID).undo(second)
    assert plan_file.read_bytes() == original


def test_add_opening_photos_do_not_open_a_densely_scanned_closed_wall() -> None:
    plan = make_plan()
    face = np.asarray([[x, y, z] for x in np.arange(0.2, 7.8, 0.03) for z in np.arange(0.02, 2.6, 0.03)
                       for y in (4.85, 5.15)])
    dense = _cloud(face, np.full(len(face), 2))  # the north wall scanned densely and closed where the photos see a window
    wall = next(w for w in plan.walls if w.id == "W003")
    evidence = photo_evidence.measure_object(_window_source(), photo_evidence.opening_box(plan, wall, center=[5.6, 5.0]),
                                             (CLASS_WINDOW,), kind="window", standing=False, use_depth=False, refine=False)
    evidence["wall"] = "W003"
    identifier = photo_evidence.register(evidence)
    with pytest.raises(EditError) as refusal:
        Proposal(plan).apply(EditOp("add_opening", None, {"wall": "W003", "kind": "window", "evidence_id": identifier}),
                             cloud=dense)
    assert refusal.value.key == "assistant.edit.no_evidence"


# ------------------------------------------------------------------------------- 5. fit_furniture_from_photos
def test_fit_furniture_from_photos_gives_a_box_on_the_floor(tmp_path: Path) -> None:
    from samcloud.assistant.history import History
    from samcloud.assistant.paths import plan_model_path
    from samcloud.bim.plan_model import load_plan_model

    project = make_project(tmp_path, with_cloud=False)
    plan_file = plan_model_path(project, LEVEL_ID)
    original = plan_file.read_bytes()
    evidence = photo_evidence.measure_object(_table_source(), TABLE_SEARCH, (CLASS_FURNITURE,), kind="dining_table")
    identifier = photo_evidence.register(evidence)
    proposal = Proposal(load_plan_model(plan_file))
    changes = proposal.apply(EditOp("fit_furniture_from_photos", None, {"evidence_id": identifier}), cloud=_thin_cloud())
    item = next(f for f in proposal.plan.furniture if f.id == changes[0].element_id)
    assert changes[0].change == "added" and "evidence: photo" in changes[0].note
    assert item.fit["evidence"] == "photo" and item.label == "Esstisch"
    assert item.z_min == pytest.approx(FLOOR_Z)  # stands on the floor
    assert (item.z_max - item.z_min) == pytest.approx(TABLE[5], abs=0.08)
    ring = np.asarray(item.footprint, dtype=float)
    size = sorted(ring.max(axis=0) - ring.min(axis=0))
    assert size == pytest.approx(sorted([TABLE[1] - TABLE[0], TABLE[3] - TABLE[2]]), abs=0.15)

    edit_id = History.load(project, LEVEL_ID).accept(proposal, prompt="Esstisch aus den Fotos", provider="ollama",
                                                     model="dummy-model")
    applied = load_plan_model(plan_file)
    assert any((f.fit or {}).get("evidence") == "photo" for f in applied.furniture)
    History.load(project, LEVEL_ID).undo(edit_id)
    assert plan_file.read_bytes() == original

    # refit of an existing item that looks wrong: same id, photo geometry
    refit = Proposal(make_plan())
    change = refit.apply(EditOp("fit_furniture_from_photos", "F001", {"evidence_id": identifier, "kind": "table"}),
                         cloud=_thin_cloud())[0]
    assert change.change == "modified" and change.element_id == "F001" and change.after["evidence"] == "photo"
    with pytest.raises(EditError):  # an unknown measurement is never guessed
        Proposal(make_plan()).apply(EditOp("fit_furniture_from_photos", None, {"evidence_id": "PE999"}))


# ---------------------------------------------------------------------------------- 6. refit_wall_from_photos
def _window_points_cloud() -> ProjectCloud:
    """Window-class points on the glass of window O002 (wall W001 at y = 0) and a sparse (thin) wall."""
    xs = np.linspace(1.45, 2.55, 40)
    zs = np.linspace(1.0, 2.0, 10)
    glass = np.asarray([[x, 0.0, z] for x in xs for z in zs])
    wall = np.asarray([[x, side, z] for x in np.arange(0.3, 7.7, 0.5) for side in (-0.15, 0.15) for z in (0.5, 2.3)])
    return _cloud(np.vstack((glass, wall)), np.concatenate((np.full(len(glass), CLASS_WINDOW), np.full(len(wall), 2))))


def test_refit_wall_from_photos_never_lowers_the_window_coverage() -> None:
    plan = make_plan()
    cloud = _window_points_cloud()
    assert photo_evidence.window_coverage(plan, cloud) == pytest.approx(1.0)
    # W001 runs along +x; face_a lies on the -y side: move_m [0, -0.2] is +0.2 m towards face_a
    far = photo_evidence.register(photo_evidence.wall_evidence(plan, "W001", [0.0, -0.2], 4))
    with pytest.raises(EditError) as refusal:
        Proposal(plan).apply(EditOp("refit_wall_from_photos", "W001", {"evidence_id": far}), cloud=cloud)
    assert refusal.value.key == "assistant.edit.photo_window_guard"
    near = photo_evidence.register(photo_evidence.wall_evidence(plan, "W001", [0.0, -0.05], 4))
    proposal = Proposal(plan)
    changes = proposal.apply(EditOp("refit_wall_from_photos", "W001", {"evidence_id": near}), cloud=cloud)
    wall = next(w for w in proposal.plan.walls if w.id == "W001")
    assert wall.centreline[0][1] == pytest.approx(-0.05)
    assert photo_evidence.window_coverage(proposal.plan, cloud) >= 1.0 - 1e-9
    assert any(c.element_id == "W001" and c.after.get("evidence") == "photo" for c in changes)
    # a dense wall only takes the bounded photo-fit refinement (0.10 m), a thin one up to 0.30 m
    w005 = photo_evidence.register(photo_evidence.wall_evidence(plan, "W005", [0.2, 0.0], 3))
    moved = Proposal(plan)
    moved.apply(EditOp("refit_wall_from_photos", "W005", {"evidence_id": w005}), cloud=cloud)
    assert next(w for w in moved.plan.walls if w.id == "W005").centreline[0][0] == pytest.approx(4.2)
    from assistant_synthetic import make_cloud_points

    points = make_cloud_points(plan)
    dense = ProjectCloud(points["xyz"], points["cls"], units_per_metre=1.0, floor_z=FLOOR_Z, ceiling_z=CEILING_Z)
    with pytest.raises(EditError):
        Proposal(plan).apply(EditOp("refit_wall_from_photos", "W005", {"evidence_id": w005}), cloud=dense)
    assert not photo_evidence.wall_evidence(plan, "W005", [0.2, 0.0], 1)["ok"]  # one photo is no consensus


def test_wall_offset_evidence_reads_the_photo_edge_consensus_of_the_realism_state() -> None:
    from samcloud.assistant.visual.realism import OffsetEstimate

    plan = make_plan()
    offset = OffsetEstimate(vector_m=[-0.08, 0.0, 0.0], magnitude_m=0.08, consensus=True, agree_views=3,
                            informative_views=4, confidence=0.9)
    element = SimpleNamespace(edge_offset=offset, depth_offset=None)
    holder = SimpleNamespace(state=SimpleNamespace(result=SimpleNamespace(elements={"W005": element}), views=[]),
                             model=SimpleNamespace(transform=lambda points: np.asarray(points, dtype=float)))
    source = photo_evidence.PhotoSource([], lambda p: np.asarray(p, float), holder=holder)
    evidence = photo_evidence.wall_offset_evidence(source, plan, "W005")
    assert evidence["ok"] and evidence["source"] == "edges" and evidence["views"] == 3
    assert evidence["offset_m"] == pytest.approx(0.08)  # W005's face_a lies on +x: the photos ask for +0.08 m
    assert not photo_evidence.wall_offset_evidence(source, plan, "W001")["ok"]


# ---------------------------------------------------------------------------- registration, tools, QA path
def test_photo_ops_are_registered_and_run_through_the_edit_tools(tmp_path: Path) -> None:
    from samcloud.assistant.domains.indoor import IndoorDomain
    from samcloud.assistant.providers.base import ToolCall
    from samcloud.assistant.scripts.api import allowed_ops
    from samcloud.assistant.tools import CLOUD_EDIT_OPS, dispatch, tool_specs

    project = make_project(tmp_path, with_cloud=False)
    domain = IndoorDomain(project, LEVEL_ID)
    names = {spec.name for spec in tool_specs(domain, "full", review=True)}
    assert {"add_opening", "fit_furniture_from_photos", "refit_wall_from_photos", "photo_evidence", "cloud_quality"} <= names
    assert {"fit_furniture_from_photos", "refit_wall_from_photos", "add_opening"} <= set(allowed_ops("indoor"))
    assert {"fit_furniture_from_photos", "refit_wall_from_photos"} <= set(CLOUD_EDIT_OPS)
    photo_evidence.register_source(project, LEVEL_ID, _table_source())
    ctx = domain.tool_context(domain.load_base(), tier="full")
    ctx.cloud = _thin_cloud()
    measured = dispatch(ctx, ToolCall("c1", "photo_evidence", {"kind": "dining_table", "box": TABLE_SEARCH}))
    payload = json.loads(measured.content)
    assert not measured.error and payload["ok"] and payload["replaces_point_evidence"] and payload["id"].startswith("PE")
    assert "points_m" not in payload  # the hull sample stays internal
    quality = json.loads(dispatch(ctx, ToolCall("c2", "cloud_quality", {"only_thin": True})).content)
    assert "summary" in quality and quality["rooms"]
    edited = dispatch(ctx, ToolCall("c3", "fit_furniture_from_photos", {"evidence_id": payload["id"],
                                                                          "reason": "table seen in 2 photos"}))
    assert not edited.error, edited.content
    assert ctx.proposal.summary() and ctx.proposal.summary()[0]["after"]["evidence"] == "photo"
    # the stored op replays without photos (measurement stored with it)
    stored = ctx.proposal.ops[-1].to_dict()
    assert isinstance(stored["params"].get("_item"), dict) and isinstance(stored["params"].get("_evidence"), dict)
    photo_evidence.clear()
    replay = Proposal(domain.load_base())
    assert replay.apply(stored, replay=True)[0].change == "added"


def test_cloud_quality_map_separates_thin_and_dense_elements() -> None:
    from assistant_synthetic import make_cloud_points

    from samcloud.assistant.cloud_quality import quality_map

    plan = make_plan()
    points = make_cloud_points(plan)
    full = ProjectCloud(points["xyz"], points["cls"], units_per_metre=1.0, floor_z=FLOOR_Z, ceiling_z=CEILING_Z)
    keep = np.ones(len(points["cls"]), dtype=bool)
    xyz = points["xyz"]
    keep &= ~((xyz[:, 0] > 7.6) & (points["cls"] == 2) & (np.random.default_rng(3).random(len(keep)) < 0.97))
    weak = ProjectCloud(xyz[keep], points["cls"][keep], units_per_metre=1.0, floor_z=FLOOR_Z, ceiling_z=CEILING_Z)
    dense_map = quality_map(full, plan)
    weak_map = quality_map(weak, plan, element_ids=["W002", "W005", "R001"])
    rows = {row["id"]: row for row in dense_map["elements"]}
    assert not rows["W005"]["thin"] and rows["W005"]["noise_m"] < 0.02
    weak_rows = {row["id"]: row for row in weak_map["elements"]}
    assert weak_rows["W002"]["thin"] and not weak_rows["W005"]["thin"]
    assert "W002" in weak_map["summary"]["thin_elements"]
    assert weak_map["rooms"][0]["id"] == "R001" and "density_pts_m2" in weak_map["rooms"][0]


# ---------------------------------------------------------------------------------- 7. sandbox data read only
def test_script_sandbox_gets_read_only_cameras_masks_cloud_and_plan(tmp_path: Path) -> None:
    from samcloud.assistant.scripts.checker import check_code
    from samcloud.assistant.scripts.photo_data import script_extras
    from samcloud.assistant.scripts.sandbox import run_sandboxed

    project = make_project(tmp_path, with_cloud=False)
    plan = make_plan()
    photo_evidence.register_source(project, LEVEL_ID, _table_source())
    extras = script_extras(project, LEVEL_ID, plan, _thin_cloud())
    assert set(extras) == {"plan", "photos", "cloud_quality", "depth"}  # + the depth grids (status when absent)
    assert extras["depth"]["read_only"] and extras["depth"]["views"] == []
    photos = extras["photos"]
    assert photos["read_only"] is True and len(photos["cameras"]) == 2
    assert photos["masks"]["north.jpg"]["furniture"]  # contours, never pixels
    assert "image" not in json.dumps(photos).lower().replace("images", "")
    # P projects the table centre into the mask of that view
    camera = photos["cameras"][0]
    centre = np.asarray([(TABLE[0] + TABLE[1]) / 2.0, (TABLE[2] + TABLE[3]) / 2.0, 0.4, 1.0])
    pixel = np.asarray(camera["P"]) @ centre
    u, v = pixel[0] / pixel[2], pixel[1] / pixel[2]
    view = next(view for view in _table_source().views if view.name == camera["name"])
    assert view.labels[int(v), int(u)] == CLASS_FURNITURE
    assert camera["center_m"] == pytest.approx([5.8, 4.6, 1.5], abs=1e-3) or camera["center_m"] == pytest.approx(
        [7.7, 1.6, 1.5], abs=1e-3)

    data = {"elements": [], **extras}
    snapshot = json.dumps(data, sort_keys=True)
    reader = ("def run(data, params):\n"
              "    cams = data['photos']['cameras']\n"
              "    data['plan']['walls'] = []\n"
              "    return {'result': {'cameras': len(cams), 'walls': len(data['plan']['walls']),\n"
              "            'furniture_views': len([k for k in data['photos']['masks'] if data['photos']['masks'][k]]),\n"
              "            'thin': len(data['cloud_quality']['thin'] or [])}, 'edits': []}\n")
    checked = check_code(reader)
    assert checked.ok, checked.message()
    outcome = run_sandboxed(checked.normalized, data, {})
    assert outcome.ok, outcome.error
    assert outcome.result["cameras"] == 2 and outcome.result["furniture_views"] == 2
    assert json.dumps(data, sort_keys=True) == snapshot  # the script worked on a copy: nothing written back
    # writing files and network access are refused statically and at run time
    target = str(tmp_path / "written.txt").replace("\\", "/")
    writer = f"def run(data, params):\n    open('{target}', 'w').write('x')\n    return {{'result': 1}}\n"
    network = "import socket\ndef run(data, params):\n    return {'result': 1}\n"
    assert not check_code(writer).ok and not check_code(network).ok
    assert not run_sandboxed(writer, data, {}).ok
    assert not run_sandboxed(network, data, {}).ok
    assert not Path(target).exists()


# ---------------------------------------------------------------------------------------- 8. privacy fail-closed
def test_privacy_stays_fail_closed_with_text_only_auto(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import cv2

    from samcloud.assistant import photos
    from samcloud.assistant import settings as ai_settings
    from samcloud.assistant.visual import privacy_masks as pm
    from samcloud.tools.class_audit.cameras import View

    user = ai_settings.user_settings_path()
    user.parent.mkdir(parents=True, exist_ok=True)
    user.write_text("text_only: auto\nprivacy_blur: false\n", encoding="utf-8")
    settings = ai_settings.load_settings()
    assert settings.privacy_blur is True and ai_settings.images_allowed(settings, True) is True

    project = tmp_path / "photo_project"
    images = project / "processing_cache" / "dense" / "images"
    (project / "processing_cache" / "dense" / "sparse").mkdir(parents=True)
    images.mkdir(parents=True)
    rgb = np.random.default_rng(1).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    assert cv2.imwrite(str(images / "v.jpg"), rgb[..., ::-1])
    view = View(0, "v.jpg", np.eye(3), np.zeros(3), 120.0, 120.0, 80.0, 60.0, 160, 120)
    layout = SimpleNamespace(root=project, image_path=lambda name: (images / name) if (images / name).is_file() else None,
                             depth_path=lambda name: None)
    model = photos._Model(layout, [view], np.asarray([view.center]))
    monkeypatch.setattr(photos, "_rank_views", lambda *args, **kwargs: [(1.0, view, (10, 10, 120, 100))])
    monkeypatch.setattr(photos, "_visible_share", lambda *args, **kwargs: 1.0)
    monkeypatch.setattr(photos, "_ensure_privacy_masks",
                        lambda project_, names: {"status": pm.STATUS_MISSING, "missing": list(names)})
    result = photos._photos(model, np.zeros((7, 3)) + [0.0, 0.0, 5.0], max_images=3, max_distance=12.0)
    assert result["images"] == [] and result["withheld"] == 1  # no mask: the photo is withheld, never sent unblurred
    # the photo evidence reads masks / cameras only: its result carries no pixels
    evidence = photo_evidence.measure_object(_table_source(), TABLE_SEARCH, (CLASS_FURNITURE,), kind="dining_table")
    assert not any(isinstance(value, (bytes, bytearray)) for value in evidence.values())
    assert math.isfinite(evidence["height_m"])
