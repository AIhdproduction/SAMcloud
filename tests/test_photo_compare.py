# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Model vs photo comparison (samcloud.assistant.photo_compare): known offsets on a synthetic scene and cameras, the
compare -> edit -> compare loop, the review tool, the protocol summary and the advisor's alternative outlines."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from samcloud.assistant import photo_compare, review_visual
from test_visual_realism import BOX_TRUE, _ring, _room, _state

SHIFT_M = 0.2


def _holder(model, truth, views, tmp_path):
    state = _state(model, truth, views)
    state.full()
    return SimpleNamespace(state=state, model=SimpleNamespace(transform=lambda points: np.asarray(points, float)),
                           project=tmp_path, kind="indoor", scope="level_1")


def _expected_px(holder, element_id, vector):
    """The true shift projected into the same photos (the reference the measured pixel offset must match)."""
    centre = photo_compare._centre(holder.state.geometry, element_id)
    lengths = []
    for view in review_visual.element_views(holder, element_id, limit=photo_compare.PX_VIEWS):
        cam = view.cam
        a, b = cam.R @ centre + cam.t, cam.R @ (centre + np.asarray(vector)) + cam.t
        lengths.append(np.hypot(cam.fx * (b[0] / b[2] - a[0] / a[2]), cam.fy * (b[1] / b[2] - a[1] / a[2])))
    return float(np.median(lengths))


def test_known_offset_is_measured_in_cm_and_photo_pixels(tmp_path):
    truth = _room()
    holder = _holder(_room((BOX_TRUE[0] + SHIFT_M, BOX_TRUE[1], BOX_TRUE[2])), truth, _ring(8), tmp_path)
    row = photo_compare.element_row(holder, "box")
    assert row["consensus"] and row["offset_cm"] == pytest.approx(100 * SHIFT_M, abs=5.0)
    assert row["offset_px"] == pytest.approx(_expected_px(holder, "box", [SHIFT_M, 0, 0]), rel=0.3)
    assert row["move_m"][0] == pytest.approx(-SHIFT_M, abs=0.05) and not row["on_photo"]  # move back onto the photo
    floor = photo_compare.element_row(holder, "floor")
    assert floor["agreement"] > row["agreement"]
    summary = photo_compare.agreement_summary(holder)
    assert summary["elements"] >= 3 and summary["worst"][0]["id"] == "box" and 0 < summary["on_photo_share"] < 1


def test_correct_model_is_on_the_photo(tmp_path):
    truth = _room()
    row = photo_compare.element_row(_holder(truth, truth, _ring(8), tmp_path), "box")
    assert row["on_photo"] and row["agreement"] > 80 and (not row.get("consensus") or row["offset_cm"] < 4)


def test_compare_edit_compare_loop_reports_the_improvement_and_restores_the_state(tmp_path, monkeypatch):
    truth = _room()
    shifted = _room((BOX_TRUE[0] + SHIFT_M, BOX_TRUE[1], BOX_TRUE[2]))
    holder = _holder(shifted, truth, _ring(8), tmp_path)
    stored = holder.state.geometry
    monkeypatch.setattr(review_visual, "proposal_geometry", lambda _holder, native: native)  # native = camera geometry
    memory: dict[str, float] = {}
    first, _geometry = photo_compare.compare(holder, shifted, ["box"], memory)
    assert "verdict" not in first["elements"][0] and memory["box"] == first["elements"][0]["agreement"]
    second, geometry = photo_compare.compare(holder, truth, ["box"], memory)  # the edit moved the box onto the photo
    row = second["elements"][0]
    assert row["verdict"] == "better" and row["change"] > 5 and row["before"] == first["elements"][0]["agreement"]
    assert second["edited_in_this_turn"] == ["box"] and geometry is truth
    assert holder.state.geometry is stored  # the shared measurement keeps the stored model


def test_review_tool_numbers_and_fail_closed_overlays(tmp_path, monkeypatch):
    from samcloud.assistant import review_tools_visual

    truth = _room()
    shifted = _room((BOX_TRUE[0] + SHIFT_M, BOX_TRUE[1], BOX_TRUE[2]))
    holder = _holder(shifted, truth, _ring(6), tmp_path)
    monkeypatch.setattr(review_visual, "holder_for_ctx", lambda ctx: holder)
    monkeypatch.setattr(review_visual, "proposal_geometry", lambda _holder, native: native)
    ctx = SimpleNamespace(project=tmp_path, proposal=SimpleNamespace(plan=shifted), images_allowed=True, stats={},
                          settings=SimpleNamespace())
    payload, images = review_tools_visual.compare_to_photos(ctx, ["box", "ghost"], max_images=2)
    box, ghost = payload["elements"]
    assert box["offset_cm"] == pytest.approx(20, abs=5) and ghost["agreement"] is None
    assert images == [] and payload["withheld"] >= 1  # synthetic views have no photo file: never an unblurred image
    names = [tool.name for tool in review_tools_visual.visual_flow_read_tools("indoor")]
    assert "compare_to_photos" in names


def test_summary_file_reaches_the_processing_protocol(tmp_path):
    from samcloud.report.collect import collect_protocol_data

    truth = _room()
    holder = _holder(_room((BOX_TRUE[0] + SHIFT_M, BOX_TRUE[1], BOX_TRUE[2])), truth, _ring(8), tmp_path)
    path = photo_compare.write_summary(holder, "../level 1", tmp_path)
    assert path == tmp_path / "reports" / "photo_agreement_.._level_1.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["elements"] >= 3 and any(row["id"] == "box" for row in data["elements_rows"])
    appendix = collect_protocol_data(tmp_path).sections["appendix"]
    assert appendix.data["photo_agreement"][0]["worst"][0]["id"] == "box"


def test_advisor_draws_the_alternatives_and_sends_them_to_the_model(tmp_path, monkeypatch):
    from samcloud.assistant.advisor import Advisor
    from samcloud.assistant.settings import AssistantSettings
    from test_ai_advisor import FakeProvider, _answer

    seen = {}

    def fake_photos(project, rings, z_range, *, max_images, min_angle_deg, alternatives=None):
        seen.update(rings=rings, alternatives=alternatives, z=z_range)
        return {"images": [b"\xff\xd8overlay"]}

    monkeypatch.setattr("samcloud.assistant.photos.site_element_photos", fake_photos)
    frame = SimpleNamespace(to_lv95=lambda xyz: np.asarray(xyz, float) + [2600000.0, 1200000.0, 400.0])
    provider = FakeProvider([_answer("facades")], images=True)
    advisor = Advisor(tmp_path, "site", AssistantSettings(), provider, model="fake-model", frame=frame)
    first, second = [[0, 0], [4, 0], [4, 3], [0, 3]], [[0, 0], [5, 0], [5, 3], [0, 3]]
    photos = advisor.site_photos(first, (0.0, 6.0), alternatives=[second])
    assert photos == [b"\xff\xd8overlay"] and seen["alternatives"][0][1] == [2600005.0, 1200000.0]
    assert advisor.ask("building_model", "which?", ["facade_arrangement", "facades"], photos=photos) == "facades"
    assert provider.requests[0][1].images == [b"\xff\xd8overlay"]


def test_alternative_outline_is_drawn_in_its_own_colour():
    from samcloud.assistant import photos
    from samcloud.tools.class_audit.cameras import View

    view = View(0, "v", np.eye(3), np.array([0.0, 0.0, 5.0]), 100.0, 100.0, 100.0, 100.0, 200, 200)
    image = np.zeros((200, 200, 3), np.uint8)
    ring = photos.sample_points([[-1, -1], [1, -1], [1, 1], [-1, 1]], 0.0, 0.1)
    photos._draw_outline(image, view, ring, (0, 0, 200, 200), 3, photos.ALTERNATIVE_COLOURS[0])
    drawn = image.reshape(-1, 3)[image.reshape(-1, 3).any(axis=1)]
    assert len(drawn) > 50 and drawn[:, 0].max() == 0 and drawn[:, 1].max() > 0  # cyan (anti-aliased), never magenta


def test_without_depth_maps_the_edges_still_measure_the_offset(tmp_path, monkeypatch):
    from samcloud.assistant.visual import realism, views as views_module
    from test_visual_realism import _truth_raster

    truth, views = _room(), _ring(8)
    shifted = _room((BOX_TRUE[0] + SHIFT_M, BOX_TRUE[1], BOX_TRUE[2]))
    photos = [SimpleNamespace(camera=view, name=view.name, image_path=tmp_path / f"{view.name}.jpg", depth_path=None)
              for view in views]
    seen = {}
    monkeypatch.setattr(realism, "load_project_model",
                        lambda *a, **k: realism.ProjectModel(shifted, lambda p: np.asarray(p, float), None, 1.0))
    monkeypatch.setattr(views_module, "load_views", lambda project, kind: photos)
    monkeypatch.setattr(views_module, "select_views", lambda selectable, kind, target=None, geometry=None:
                        seen.update(target=target, count=len(selectable)) or list(selectable))

    def no_depth(view):
        raster = _truth_raster(truth, view.camera)
        raster.depth[:] = 0.0  # a capture without depth maps
        return raster

    monkeypatch.setattr(realism, "ProjectRasters", lambda project, cache_root=None: no_depth)
    assert not realism.build_state(tmp_path, "indoor", "level_1").state.views  # default: no depth maps, no views
    holder = realism.build_state(tmp_path, "indoor", "level_1", allow_depthless=True)
    assert holder.depth is False and seen == {"target": realism.NO_DEPTH_TARGET_VIEWS, "count": 8} and any("no depth maps" in n for n in holder.state.notes)
    row = photo_compare.element_row(holder, "box")
    assert row["depth"] is None and row["offset_from"] == "edges" and row["offset_cm"] == pytest.approx(20, abs=6)


def _depthless_project(tmp_path, monkeypatch):
    """A project whose photos have no depth maps: model = the shifted room, rasters = the true room without depth."""
    from samcloud.assistant.visual import realism, views as views_module
    from test_visual_realism import _truth_raster

    truth, views = _room(), _ring(8)
    shifted = _room((BOX_TRUE[0] + SHIFT_M, BOX_TRUE[1], BOX_TRUE[2]))
    photos = [SimpleNamespace(camera=view, name=view.name, image_path=tmp_path / f"{view.name}.jpg", depth_path=None)
              for view in views]
    monkeypatch.setattr(realism, "load_project_model",
                        lambda *a, **k: realism.ProjectModel(shifted, lambda p: np.asarray(p, float), shifted, 1.0))
    monkeypatch.setattr(views_module, "load_views", lambda project, kind: photos)
    monkeypatch.setattr(views_module, "select_views", lambda selectable, kind, target=None, geometry=None: list(selectable))

    def no_depth(view):
        raster = _truth_raster(truth, view.camera)
        raster.depth[:] = 0.0
        return raster

    monkeypatch.setattr(realism, "ProjectRasters", lambda project, cache_root=None: no_depth)
    realism.clear_states()
    photo_compare._OWN.clear()
    return shifted


def test_depthless_project_has_no_review_realism_by_default_but_compare_measures(tmp_path, monkeypatch):
    from samcloud.assistant import review_tools_visual
    from samcloud.assistant.settings import AssistantSettings
    from samcloud.assistant.visual import realism

    shifted = _depthless_project(tmp_path, monkeypatch)
    assert AssistantSettings().photo_realism_without_depth is False
    assert review_visual.start_realism(tmp_path, "level_1", "indoor", None) is None  # guards / scorecard: as before
    assert not realism.state_for(tmp_path, "indoor", "level_1").state.views  # registered empty, as before
    monkeypatch.setattr(review_visual, "proposal_geometry", lambda _holder, native: native)
    ctx = SimpleNamespace(project=tmp_path, proposal=SimpleNamespace(plan=shifted), images_allowed=False, stats={},
                          settings=SimpleNamespace(), domain=SimpleNamespace(kind="indoor"), level_id="level_1")
    payload, _images = review_tools_visual.compare_to_photos(ctx, ["box"], max_images=0)
    assert payload["depth"] is False and payload["elements"][0]["offset_cm"] == pytest.approx(20, abs=6)
    assert not realism.state_for(tmp_path, "indoor", "level_1").state.views  # the comparison's state is never registered
    path = photo_compare.write_summary(photo_compare._OWN[next(iter(photo_compare._OWN))], "level_1", tmp_path)
    assert json.loads(path.read_text(encoding="utf-8"))["depth"] is False
    realism.clear_states()
    enabled = review_visual.start_realism(tmp_path, "level_1", "indoor", None, allow_depthless=True)
    assert enabled is not None and enabled.depth is False
    realism.write_mismatch(enabled, tmp_path / "vm.json")
    assert json.loads((tmp_path / "vm.json").read_text(encoding="utf-8"))["depth"] is False
    realism.clear_states()


def test_compare_restores_the_model_when_the_measurement_fails(tmp_path, monkeypatch):
    truth = _room()
    holder = _holder(_room((BOX_TRUE[0] + SHIFT_M, BOX_TRUE[1], BOX_TRUE[2])), truth, _ring(6), tmp_path)
    stored = holder.state.geometry
    monkeypatch.setattr(review_visual, "proposal_geometry", lambda _holder, native: native)
    monkeypatch.setattr(photo_compare, "element_row", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        photo_compare.compare(holder, truth, ["box"], {})
    assert holder.state.geometry is stored
