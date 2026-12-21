# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Pixel and interaction tests for both canvas paths in a real browser."""

import os
from pathlib import Path

import ezdxf
import pytest

from samcloud.drone import dxf_preview


SCENARIO = """
async url => {
  document.body.style.margin = '0';
  document.body.innerHTML = '<div class="sam-dxfp" id="plan" style="width:520px;height:520px" data-sam-pick="1" data-sam-origin="[0,100]"><div class="sam-dxfp-svgbox"></div></div>';
  const vp = document.getElementById('plan');
  await samDxfpLoad('plan', url);
  const frame = () => new Promise(resolve => requestAnimationFrame(resolve));
  async function settled() {
    const deadline = performance.now() + 5000;
    do {
      await frame();
      if (performance.now() > deadline) throw Error('Preview did not settle');
    } while (vp._busy || vp._frame || vp._zooming);
  }
  await settled();
  const canvas = vp.querySelector('canvas');
  const ctx = canvas.getContext('2d');
  const colors = () => {
    const pixels = ctx.getImageData(0,0,canvas.width,canvas.height).data;
    const found = new Set();
    for (let i=0; i<pixels.length; i+=4) {
      if (pixels[i+3] > 50) found.add((pixels[i]<<16) + (pixels[i+1]<<8) + pixels[i+2]);
    }
    return Array.from(found);
  };
  const result = {initial: colors(), worker: !!vp._worker};
  const wheel = () => vp.dispatchEvent(new WheelEvent('wheel', {bubbles:true, cancelable:true,
    clientX:260, clientY:260, deltaY:-1200}));
  wheel();
  await settled();
  result.zoom = colors();
  samDxfpLayers('plan', ['Axis','Labels','Rim'], false);
  await settled();
  result.hidden = colors();
  samDxfpLayer('plan', 'Axis', true);
  await settled();
  result.single = colors();
  const pointer = (type,x,y) => vp.dispatchEvent(new PointerEvent(type,
    {bubbles:true,clientX:x,clientY:y,ctrlKey:true}));
  vp.addEventListener('sampick', event => result.pick = event.detail);
  pointer('pointerdown',260,260);
  pointer('pointermove',280,270);
  pointer('pointerup',280,270);
  result.dragPicked = !!result.pick;
  pointer('pointerdown',280,270);
  pointer('pointerup',280,270);
  samDxfpOverlay('plan', {selection:[{point:[50,50],color:'#ff00ff'}]});
  await settled();
  result.overlay = colors();
  samDxfpOverlay('plan', {});
  samDxfpLayers('plan', ['Labels','Rim'], true);
  samDxfpFit('plan');
  await settled();
  result.restored = colors();
  return result;
}
"""


@pytest.mark.parametrize("dense", [False, True])
def test_preview_pixels_and_picking(tmp_path: Path, dense: bool) -> None:
    chrome = os.environ.get("SAMCLOUD_TEST_CHROME")
    if not chrome:
        pytest.skip("Set SAMCLOUD_TEST_CHROME to run the headless canvas tests")
    from bench_dxf_preview import VIEWER, measure

    doc = ezdxf.new()
    for name, rgb in [("Axis", (255, 0, 0)), ("Rim", (0, 255, 0)), ("Labels", (0, 0, 255))]:
        doc.layers.add(name).rgb = rgb
    msp = doc.modelspace()
    msp.add_line((0, 50), (100, 50), dxfattribs={"layer": "Axis"})
    msp.add_circle((50, 50), 50, dxfattribs={"layer": "Rim"})
    msp.add_mtext("A\\PB", dxfattribs={"layer": "Labels", "insert": (15, 80), "char_height": 3, "rotation": 20})
    if dense:
        for i in range(1000):
            msp.add_line((i / 10, 1), (i / 10, 2), dxfattribs={"layer": "Axis"})
    drawing = tmp_path / "plan.dxf"
    doc.saveas(drawing)
    svg, meta = dxf_preview.build_dxf_svg(drawing)
    assert meta["origin"] == [0, 100]
    result = measure(Path(chrome), tmp_path / "browser", Path(VIEWER).read_text(encoding="utf-8"), svg, 0, SCENARIO)
    assert result["worker"] is dense
    # Antialiasing blends colours where the circle and the line intersect.
    assert set(result["initial"]) == set(result["restored"])
    assert {0xff0000, 0x00ff00, 0x0000ff} <= set(result["initial"])
    assert result["zoom"] == result["single"] == [0xff0000]
    assert result["hidden"] == []
    assert not result["dragPicked"]
    assert result["pick"] == pytest.approx({"e": 50, "n": 50, "sx": 50, "sy": 50, "ctrl": True})
    assert 0xff00ff in result["overlay"]


LABELS = """
async url => {
  document.body.style.margin = '0';
  document.body.innerHTML = '<div class="sam-dxfp" id="plan" aria-label="Plan" style="width:520px;height:520px"><div class="sam-dxfp-svgbox"></div></div>';
  const vp = document.getElementById('plan');
  await samDxfpLoad('plan', url);
  const frame = () => new Promise(resolve => requestAnimationFrame(resolve));
  async function settled() {
    const deadline = performance.now() + 5000;
    do {
      await frame();
      if (performance.now() > deadline) throw Error('Preview did not settle');
    } while (vp._busy || vp._frame || vp._zooming);
  }
  await settled();
  const canvas = vp.querySelector('canvas');
  const ctx = canvas.getContext('2d');
  const blue = () => {
    const pixels = ctx.getImageData(0,0,canvas.width,canvas.height).data;
    for (let i=0; i<pixels.length; i+=4) if (pixels[i+3] > 50 && !pixels[i] && !pixels[i+1] && pixels[i+2] === 255) return true;
    return false;
  };
  const result = {role: canvas.getAttribute('role'), label: canvas.getAttribute('aria-label'), fitW: vp._box.w, fitBlue: blue()};
  const label = vp._layers.find(layer => layer.name === 'Labels').cells[0].labels[0];
  const wheel = () => vp.dispatchEvent(new WheelEvent('wheel', {bubbles:true, cancelable:true,
    clientX: (label.x - vp._box.x) / vp._box.w * 520, clientY: (label.y - vp._box.y) / vp._box.h * 520, deltaY:-1500}));
  for (let i = 0; i < (vp._dense ? 2 : 1); i++) { wheel(); await settled(); }
  result.zoomW = vp._box.w;
  result.zoomBlue = blue();
  vp.dispatchEvent(new MouseEvent('dblclick', {bubbles:true}));
  await settled();
  result.afterW = vp._box.w;
  result.afterBlue = blue();
  samDxfpLayer('plan', 'Axis', false);
  result.labelAfterHide = canvas.getAttribute('aria-label');
  return result;
}
"""


@pytest.mark.parametrize("wide", [False, True])
def test_labels_zoom_levels_fit_and_description(tmp_path: Path, wide: bool) -> None:
    chrome = os.environ.get("SAMCLOUD_TEST_CHROME")
    if not chrome:
        pytest.skip("Set SAMCLOUD_TEST_CHROME to run the headless canvas tests")
    from bench_dxf_preview import VIEWER, measure

    doc = ezdxf.new()
    doc.layers.add("Axis").rgb = (255, 0, 0)
    doc.layers.add("Labels").rgb = (0, 0, 255)
    msp = doc.modelspace()
    msp.add_mtext("Tree", dxfattribs={"layer": "Labels", "insert": (50, 50), "char_height": 3})
    msp.add_line((0, 0), (100, 100), dxfattribs={"layer": "Axis"})
    if wide:  # dense and 5 km wide: a 2 m label is far below one pixel at the fitted view
        for i in range(1100):
            msp.add_line((i * 4.5, 1), (i * 4.5, 2), dxfattribs={"layer": "Axis"})
    drawing = tmp_path / "plan.dxf"
    doc.saveas(drawing)
    svg, _ = dxf_preview.build_dxf_svg(drawing)
    result = measure(Path(chrome), tmp_path / "browser", Path(VIEWER).read_text(encoding="utf-8"), svg, 0, LABELS)
    assert result["role"] == "img"
    assert result["label"] == "Plan: Axis, Labels"
    assert result["labelAfterHide"] == "Plan: Labels"
    assert result["fitBlue"] is not wide
    assert result["zoomBlue"] is True
    assert result["zoomW"] < result["fitW"] / 5
    assert result["afterW"] == pytest.approx(result["fitW"]) and result["afterBlue"] is not wide


REMOVED = """
async url => {
  document.body.innerHTML = '<div class="sam-dxfp" id="plan" style="width:300px;height:300px"><div class="sam-dxfp-svgbox"></div></div>';
  const vp = document.getElementById('plan');
  const events = [];
  vp.addEventListener('samdxferror', event => events.push(event.detail.message));
  await samDxfpLoad('plan', url);
  const before = {worker: !!vp._worker, canvas: !!vp.querySelector('canvas')};
  const failed = await samDxfpLoad('plan', 'blob:http://127.0.0.1/missing');
  vp.remove();
  const deadline = performance.now() + 3000;
  while (vp._worker && performance.now() < deadline) await new Promise(resolve => setTimeout(resolve, 20));
  return {before, failed, events, worker: !!vp._worker, observer: !!vp._ro, frame: !!vp._frame};
}
"""


def test_removed_viewport_releases_worker_and_load_errors_are_reported(tmp_path: Path) -> None:
    chrome = os.environ.get("SAMCLOUD_TEST_CHROME")
    if not chrome:
        pytest.skip("Set SAMCLOUD_TEST_CHROME to run the headless canvas tests")
    from bench_dxf_preview import VIEWER, measure

    doc = ezdxf.new()
    msp = doc.modelspace()
    for i in range(1100):
        msp.add_line((i, 0), (i, 5))
    drawing = tmp_path / "plan.dxf"
    doc.saveas(drawing)
    svg, _ = dxf_preview.build_dxf_svg(drawing)
    result = measure(Path(chrome), tmp_path / "browser", Path(VIEWER).read_text(encoding="utf-8"), svg, 0, REMOVED)
    assert result["before"] == {"worker": True, "canvas": True}
    assert result["failed"] is False and len(result["events"]) == 1 and result["events"][0]
    assert result["worker"] is False and result["observer"] is False and result["frame"] is False
