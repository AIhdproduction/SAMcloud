# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Tests for the Potree viewer integration and fallback behaviour."""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest


def test_potree_color_buttons_hide_and_restore_only_the_cloud() -> None:
    from samcloud.app import potree_viewer

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise the viewer controls")
    source = potree_viewer._script(potree_viewer._viewer_config("dense", "Dense", []))
    controls = source[source.index("  let cloud ="):source.index("   root.querySelector('[data-action=\"size\"]')")]
    script = """
const assert = require("node:assert/strict");
const selected = new Set(["rgb", "ifc"]);
const toolbar = { addEventListener: (_, callback) => toolbar.click = callback };
const root = { querySelector(selector) {
  if (selector === ".sam-potree-toolbar") return toolbar;
  const action = selector.match(/data-action="([^"]+)"/)[1];
  return { classList: { toggle: (_, active) => active ? selected.add(action) : selected.delete(action) } };
} };
const clearPointInfo = () => {};
""" + controls + """
const click = action => toolbar.click({target: {dataset: {action}}});
click("rgb");
cloud = { material: {} };
applyCloudMode();
function check(visible, active) {
  assert.equal(cloud.visible, visible);
  assert.deepEqual([...selected].sort(), active ? [active, "ifc"].sort() : ["ifc"]);
  if (visible) assert.equal(cloud.material.activeAttributeName, active === "rgb" ? "rgba" : active);
}
check(false);
click("classification"); check(true, "classification");
click("classification"); check(false);
click("rgb"); check(true, "rgb");
click("classification"); check(true, "classification");
click("rgb"); check(true, "rgb");
click("rgb"); check(false);
"""
    subprocess.run([node, "-"], input=script, text=True, check=True, timeout=15)


def test_dense_navigation_uses_ifc_or_previous_pivot_when_cloud_is_hidden() -> None:
    from samcloud.app import potree_viewer

    config = potree_viewer._viewer_config("dense", "Dense", [], ifc_overlay={"opacity": 0.6})
    script = potree_viewer._script(config)
    assert "installHiddenCloudNavigation(viewer, THREE, () => cloudMode === null" in script
    assert "getIfcGroup = () => ifcModel?.group" in script
    assert "group.traverseVisible" in script and "raycaster.intersectObjects(meshes, false)" in script
    assert "earth.pivot = pivot" in script and "if (!lastPivot)" in script
    assert "earth.wheelDelta && cloudHidden()" in script


def test_script_embeds_config_and_markers() -> None:
    from samcloud.app import potree_viewer

    config = {
        "element_id": "sam-potree-dense",
        "kind": "dense",
        "title": "Dense Cloud",
        "metadata_url": "/api/potree/dense/metadata.json",
        "class_colors": [[1, 2, 3]],
        "class_labels": ["Boden"],
        "marker_endpoint": "/api/control-points/markers",
    }

    script_content = potree_viewer._script(config)

    prefix = "const config = "
    start_pos = script_content.index(prefix) + len(prefix)
    end_pos = script_content.index(";\n", start_pos)
    json_chunk = script_content[start_pos:end_pos]
    parsed_config = json.loads(json_chunk)

    assert parsed_config == config
    assert parsed_config["metadata_url"] == "/api/potree/dense/metadata.json"
    assert script_content.count("/api/potree/dense/metadata.json") == 1


def test_render_falls_back_to_canvas_viewer_without_potree(monkeypatch) -> None:
    import samcloud.app.pointcloud_viewer as pointcloud_viewer
    import samcloud.app.potree_viewer as potree_viewer
    import samcloud.viewer.potree as potree_module

    monkeypatch.setattr(potree_module, "potree_available", lambda: False, raising=False)

    def _unexpected_potree_render(*args, **kwargs):
        raise AssertionError("render_potree_viewer was called while potree is unavailable")

    monkeypatch.setattr(potree_viewer, "render_potree_viewer", _unexpected_potree_render)

    head_calls: list[str] = []
    html_calls: list[tuple[str, bool]] = []
    body_calls: list[str] = []

    monkeypatch.setattr(pointcloud_viewer.ui, "add_head_html", head_calls.append)
    monkeypatch.setattr(
        pointcloud_viewer.ui,
        "html",
        lambda content, sanitize=False: html_calls.append((content, sanitize)),
    )
    monkeypatch.setattr(pointcloud_viewer.ui, "add_body_html", body_calls.append)

    pointcloud_viewer.render_pointcloud_viewer("sparse", title="x")

    assert len(body_calls) == 1
    assert "/api/pointcloud/sparse" in body_calls[0]


def test_render_uses_potree_when_available(monkeypatch) -> None:
    import samcloud.app.pointcloud_viewer as pointcloud_viewer
    import samcloud.app.potree_viewer as potree_viewer
    import samcloud.viewer.potree as potree_module

    monkeypatch.setattr(potree_module, "potree_available", lambda: True, raising=False)

    recorded_calls: list[tuple[str, dict]] = []

    def _record_potree(kind: str, **kwargs):
        recorded_calls.append((kind, kwargs))

    monkeypatch.setattr(potree_viewer, "render_potree_viewer", _record_potree)

    pointcloud_viewer.render_pointcloud_viewer(
        "sparse",
        title="Sparse Cloud",
        marker_endpoint="/api/control-points/markers",
    )

    assert len(recorded_calls) == 1
    kind, kwargs = recorded_calls[0]
    assert kind == "sparse"
    assert kwargs.get("marker_endpoint") == "/api/control-points/markers"


def test_wide_page_layout_class(monkeypatch) -> None:
    from samcloud.app import layout

    recorded: list[str] = []

    class _FakeElement:
        def __init__(self, tag: str = "") -> None:
            self.tag = tag

        def classes(self, classes_str: str) -> _FakeElement:
            recorded.append(classes_str)
            return self

        def props(self, *args, **kwargs) -> _FakeElement:
            return self

        def mark(self, *markers: str) -> _FakeElement:
            return self

        def __enter__(self) -> _FakeElement:
            return self

        def __exit__(self, exc_type, exc_val, exc_tb) -> None:
            return None

    class _FakeUI:
        def add_head_html(self, *args, **kwargs) -> None:
            pass

        def colors(self, *args, **kwargs) -> None:
            pass

        def dark_mode(self, *args, **kwargs) -> None:
            pass

        def element(self, tag: str) -> _FakeElement:
            return _FakeElement(tag)

        def html(self, *args, **kwargs) -> _FakeElement:
            return _FakeElement("html")

        def button(self, *args, **kwargs) -> _FakeElement:
            return _FakeElement("button")

        def label(self, *args, **kwargs) -> _FakeElement:
            return _FakeElement("label")

        def refreshable(self, function):
            return function

        def timer(self, *args, **kwargs) -> None:
            pass

    monkeypatch.setattr(layout, "ui", _FakeUI())
    monkeypatch.setattr("samcloud.app.state.state.active_project_directory", None)

    recorded.clear()
    layout.render_page("x", lambda: None, current_path="/dense", wide=True)
    assert any("sam-page-wide" in item for item in recorded)
    assert "sam-page sam-page-wide" in recorded

    recorded.clear()
    layout.render_page("x", lambda: None, current_path="/dense", wide=False)
    assert not any("sam-page-wide" in item for item in recorded)
    assert "sam-page" in recorded


def test_sparse_toolbar_has_no_class_buttons_but_marker_toggle() -> None:
    from samcloud.app.potree_viewer import _html

    content = _html("x", show_classes=False, show_markers=True)
    assert 'data-action="markers"' in content
    assert 'data-action="classification"' not in content
    assert 'data-action="classes"' not in content


def test_dense_toolbar_keeps_class_buttons() -> None:
    from samcloud.app.potree_viewer import _html

    content = _html("x", show_classes=True, show_markers=False)
    assert 'data-action="classification"' in content
    assert 'data-action="classes"' in content
    assert 'data-action="markers"' not in content


def test_render_sets_show_flags(monkeypatch) -> None:
    from samcloud.app import potree_viewer

    head_calls: list[str] = []
    html_calls: list[str] = []
    body_calls: list[str] = []

    class _FakeElement:
        def classes(self, *args, **kwargs) -> _FakeElement:
            return self

    class _FakeUI:
        def add_head_html(self, content: str) -> None:
            head_calls.append(content)

        def html(self, content: str, sanitize: bool = False) -> _FakeElement:
            html_calls.append(content)
            return _FakeElement()

        def add_body_html(self, content: str) -> None:
            body_calls.append(content)

    fake_ui = _FakeUI()
    monkeypatch.setattr(potree_viewer, "ui", fake_ui)

    potree_viewer.render_potree_viewer(
        "sparse",
        title="t",
        class_colors=[[1, 2, 3]],
        marker_endpoint="/m",
    )
    assert len(body_calls) == 1
    prefix = "const config = "
    start_pos = body_calls[0].index(prefix) + len(prefix)
    end_pos = body_calls[0].index(";\n", start_pos)
    sparse_config = json.loads(body_calls[0][start_pos:end_pos])
    assert sparse_config["show_classes"] is False
    assert sparse_config["show_markers"] is True

    body_calls.clear()
    potree_viewer.render_potree_viewer(
        "dense",
        title="t",
        class_colors=[[1, 2, 3]],
    )
    assert len(body_calls) == 1
    start_pos = body_calls[0].index(prefix) + len(prefix)
    end_pos = body_calls[0].index(";\n", start_pos)
    dense_config = json.loads(body_calls[0][start_pos:end_pos])
    assert dense_config["show_classes"] is True
    assert dense_config["show_markers"] is False


def test_marker_double_click_navigates_to_control_points() -> None:
    from samcloud.app import potree_viewer

    config = {
        "element_id": "sam-potree-sparse",
        "kind": "sparse",
        "title": "Sparse Cloud",
        "metadata_url": "/api/potree/sparse/metadata.json",
        "class_colors": [],
        "class_labels": [],
        "marker_endpoint": "/api/control-points/markers",
    }
    script = potree_viewer._script(config)
    assert "/control-points?marker=${encodeURIComponent(marker.name)}" in script
    assert "dblclick" in script


def test_review_script_selects_requested_marker() -> None:
    from samcloud.app.pages import gcp_review

    script = gcp_review._workspace_script()
    assert "get('marker')" in script


def test_dense_point_info_script_has_round_points_drag_threshold_and_overlay() -> None:
    from samcloud.app.potree_viewer import _script, _viewer_config

    dense = _viewer_config("dense", "Dense", [[1, 2, 3]], class_names_de=["Unklassifiziert", "Wand"])
    sparse = _viewer_config("sparse", "Sparse", [[1, 2, 3]])
    script = _script(dense)

    assert "PointShape.CIRCLE" in script
    assert "Math.hypot(event.clientX - pointerDown.x, event.clientY - pointerDown.y) <= 4" in script
    assert dense["class_names_de"] == ["Unklassifiziert", "Wand"]
    assert dense["enable_point_info"] is True
    assert sparse["enable_point_info"] is False
    assert "pickCamera" in script and "cameraAt" in script
    assert "Box3Helper" in script
    assert 'event.key === "Escape"' in script




def test_point_pick_respects_clip_boxes_and_uses_canvas_rect() -> None:
    from samcloud.app import potree_viewer

    script = potree_viewer._script({"element_id": "x", "kind": "dense", "title": "t", "metadata_url": "/m"})

    assert "pickClipped: true" in script
    assert "viewer.renderer.domElement.getBoundingClientRect()" in script
    pick = script[script.index("const handlePointClick"):]
    pick = pick[:pick.index("const point = hit")]
    assert "root.getBoundingClientRect()" not in pick


def test_instance_title_only_numbered_when_label_is_shared() -> None:
    from samcloud.app import potree_viewer

    script = potree_viewer._script({"element_id": "x", "kind": "dense", "title": "t", "metadata_url": "/m"})

    assert "sameLabel > 1" in script


def test_viewer_config_carries_fine_term_names() -> None:
    from samcloud.app import potree_viewer

    config = potree_viewer._viewer_config("dense", "t", [[0, 0, 0]], fine_term_names_de=["", "Sofa"])
    assert config["fine_term_names_de"] == ["", "Sofa"]
    assert potree_viewer._viewer_config("dense", "t", [[0, 0, 0]])["fine_term_names_de"] == []


def test_fine_term_names_de_uses_aliases_german_and_fallback(tmp_path) -> None:
    from samcloud.app.pages.dense_cloud import _fine_term_names_de

    path = tmp_path / "fine_labels.json"
    path.write_text(json.dumps({"labels": ["sofa", "couch2", "gizmo"]}), encoding="utf-8")
    config = {"instance_labels_de": {"sofa": "Sofa", "table": "Tisch"}, "instance_label_aliases": {"couch2": "sofa"}}
    assert _fine_term_names_de(path, config) == ["", "Sofa", "Sofa", "gizmo"]
    assert _fine_term_names_de(tmp_path / "missing.json", config) == []
    assert _fine_term_names_de(None, config) == []


def test_point_card_script_has_fine_term_branch() -> None:
    from samcloud.app import potree_viewer

    script = potree_viewer._script({"element_id": "x", "kind": "dense", "title": "t", "metadata_url": "/m"})
    assert '"user data"' in script
    assert "fine_term_names_de" in script
    assert "showPointCard(event, fineName, [className])" in script


def test_missing_button_sends_the_clicked_point_once() -> None:
    from samcloud.app import potree_viewer

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise the viewer script")
    source = potree_viewer._script(potree_viewer._viewer_config("dense", "Dense", []))
    code = source[source.index("  const offerMarking ="):source.index("  const handlePointClick =")]
    script = """
const assert = require("node:assert/strict");
const config = { markings_endpoint: "/api/assistant/markings" };
const tr = (key, values) => values ? `${key} ${values.label}` : key;
const element = () => ({ dataset: {}, addEventListener(_, callback) { this.click = callback; }, replaceWith(next) { this.next = next; } });
const document = { createElement: element };
const shown = [], cards = [], calls = [];
const showMarking = marking => shown.push(marking.id);
const pointCard = { append: item => cards.push(item) };
let ok = true;
const fetch = async (url, options) => { calls.push([url, JSON.parse(options.body)]); return { ok, json: async () => ok ? { id: "l:M1", label: "here" } : { error: "no storey" } }; };
""" + code + """
(async () => {
  offerMarking([1, 2, 3]);
  await cards[0].click({ stopPropagation() {} });
  assert.deepEqual(calls, [["/api/assistant/markings", { position: [1, 2, 3] }]]);
  assert.ok(cards[0].disabled); assert.deepEqual(shown, ["l:M1"]); assert.equal(cards[0].next.textContent, "mark_saved here");
  ok = false; offerMarking([1, 2, 3]); await cards[1].click({ stopPropagation() {} });
  assert.deepEqual(shown, ["l:M1"]); assert.equal(cards[1].next.textContent, "no storey");
  config.markings_endpoint = null; offerMarking([1, 2, 3]); assert.equal(cards.length, 2);
})().catch(error => { console.error(error); process.exit(1); });
"""
    subprocess.run([node, "-"], input=script, text=True, check=True, timeout=15)
