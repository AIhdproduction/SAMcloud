# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Replay on a copy of a real drone project, without an LLM (skipped unless ``SAMCLOUD_K8_REPLAY`` names the copy).

The copy needs ``products/assistant/site/scene.json`` (+ ``scene.base.json``, ``edits.json``), the working cloud
``products/environment/cache/load.pkl``, the cameras ``processing_cache/dense/sparse`` with a few images and their
privacy masks, and the review logs / report in ``reports/``.  The test shows, for the record (printed and written to
``<copy>/k8_replay_results.json``):

* the comparison sheet of one element (``SAMCLOUD_K8_ELEMENT``, default ``fence-11``) between ``scene.base.json`` and
  ``scene.json`` in the best copied photo (privacy blur first),
* ``probe_mismatch`` for ``building-1``,
* the photo view selection of ``building-1`` with and without the spread,
* ``scale_check`` with factor and basis,
* the rejection table from the real logs,
* an auto-stage dry run with one synthetic auto script (nothing is stored).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

REPLAY = os.environ.get("SAMCLOUD_K8_REPLAY", "")
pytestmark = pytest.mark.skipif(not REPLAY or not Path(REPLAY).is_dir(), reason="no replay copy (SAMCLOUD_K8_REPLAY)")

STUB_CODE = '''
def run(data, params):
    edits = []
    for row in data.get("elements") or []:
        if row.get("type") == "fence" and float(row.get("height") or 9) < 0.35:
            edits.append({"op": "delete_fence", "target": row["id"], "reason": "fence stub lower than 0.35 m"})
    return {"result": {"stubs": len(edits)}, "edits": edits}
'''


@pytest.fixture(scope="module")
def results() -> dict[str, Any]:
    out: dict[str, Any] = {}
    yield out
    path = Path(REPLAY) / "k8_replay_results.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str)[:20000])


def _project() -> Path:
    return Path(REPLAY)


def _scene(name: str) -> Any:
    from samcloud.assistant.domains.outdoor_scene import load_model_cached

    return load_model_cached(_project() / "products" / "assistant" / "site" / name)


def test_replay_comparison_sheet(results: dict[str, Any]) -> None:
    from samcloud.assistant import review_sheets
    from samcloud.assistant.visual.realism import load_project_model
    from samcloud.assistant.visual.views import load_views, project_geometry

    element = os.environ.get("SAMCLOUD_K8_ELEMENT", "fence-11")
    after, before = _scene("scene.json"), _scene("scene.base.json")
    new = load_project_model(_project(), "outdoor", "site", native=after)
    old = load_project_model(_project(), "outdoor", "site", native=before, transform=new.transform)
    views = [view for view in load_views(_project(), "outdoor") if view.image_path is not None]
    assert views, "copy at least one photo of the element into processing_cache/dense/images"
    scored = []
    for view in views:
        projected = project_geometry(new.geometry, view, depth=None)
        visible = sum(1 for edge in projected.edges if str(edge.element_id) == element
                      for sample in edge.samples if sample.state == "visible")
        scored.append((visible, view))
    scored.sort(key=lambda item: -item[0])
    best = scored[0][1]
    data, info = review_sheets.comparison_sheet(_project(), None, element, old.geometry, new.geometry, view=best,
                                                long_side=1600)
    budget = review_sheets.start_run(_project(), "site", None)
    path = budget.store(element, data, "replay") if data else None
    results["sheet"] = {"element": element, "view": info.get("view"), "caption": info.get("caption"),
                        "reason": info.get("reason"), "file": None if path is None else str(path),
                        "visible_samples": scored[0][0]}
    assert data is not None, info


def test_replay_probe_building_1(results: dict[str, Any]) -> None:
    from samcloud.assistant.domains.outdoor import OutdoorDomain
    from samcloud.assistant.domains.outdoor_cloud import OutdoorCloud
    from samcloud.assistant.probe_mismatch import ProbeTool
    from samcloud.assistant.providers.base import ToolCall

    domain = OutdoorDomain(_project(), "site", mode="outdoor")
    base = domain.load_base()
    cloud = OutdoorCloud.load(_project())
    ctx = SimpleNamespace(domain=domain, proposal=SimpleNamespace(plan=base), project=_project(), level_id="site",
                          cloud_or_none=lambda: cloud)
    payload = json.loads(ProbeTool().handler(ctx, ToolCall("p", "probe_mismatch", {"element_id": "building-1"})).content)
    probe = payload["probes"][0]
    results["probe_building_1"] = {"findings": probe.get("findings"), "next": probe.get("next"),
                                   "faces": probe.get("faces", [])[:6]}
    assert probe.get("findings")


def test_replay_view_selection_with_spread(results: dict[str, Any]) -> None:
    from samcloud.assistant import photos
    from samcloud.assistant.domains.outdoor import OutdoorDomain
    from samcloud.assistant.domains.outdoor_scene import origin_offset
    from samcloud.assistant.view_spread import coverage
    from samcloud.tools.class_audit.cameras import load_dense_views
    from samcloud.tools.class_audit.common import project_layout

    domain = OutdoorDomain(_project(), "site", mode="outdoor")
    base = domain.load_base()
    ring = domain.outline({"type": "element", "id": "building-1", "kind": "building"}, base)[0]
    z_range = domain.z_range({"type": "element", "id": "building-1"}, base)
    offset = np.asarray(origin_offset(base), dtype=float)
    rings = [[float(x) + offset[0], float(y) + offset[1]] for x, y in ring]
    layout = project_layout(_project())
    views = load_dense_views(layout.sparse_dir)
    model = photos._Model(layout, views, np.asarray([view.center for view in views], dtype=float))
    world = photos.sample_points(rings, float(z_range[0]), float(z_range[1]))
    points = photos._world_to_camera(model, _project(), world, "lv95")
    centre = points.mean(axis=0)
    ranked = photos._rank_views(model, points, None, prefer_oblique=True)
    spread = photos.spread_views(ranked, centre)

    def numbers(rows: list[Any], count: int = 6) -> dict[str, Any]:
        chosen = rows[:count]
        azimuths = [photos._azimuth(view, centre) for _s, view, _r in chosen]
        distances = [float(np.linalg.norm(np.asarray(view.center) - centre)) for _s, view, _r in chosen]
        return {"views": [view.name.split("/")[-1] for _s, view, _r in chosen],
                **coverage(azimuths, distances, candidates=len(ranked),
                           candidate_azimuths=[photos._azimuth(view, centre) for _s, view, _r in ranked])}

    results["view_selection_building_1"] = {"ranked_top6": numbers(ranked), "spread_top6": numbers(spread),
                                            "candidates": len(ranked)}
    assert numbers(spread)["sectors"] >= numbers(ranked)["sectors"]


def test_replay_scale_check(results: dict[str, Any]) -> None:
    from samcloud.assistant.scale_check import scale_check

    check = scale_check(_scene("scene.json"), kind="outdoor")
    results["scale_check"] = {key: check.get(key) for key in ("factor", "deviation_pct", "uncertainty_pct", "basis",
                                                              "excluded", "warn", "text")}
    assert check["factor"] is not None


def test_replay_rejection_table(results: dict[str, Any]) -> None:
    from samcloud.assistant.rejections import analyze_files, markdown_table, prompt_rules

    reports = _project() / "reports"
    logs = [path for path in (reports / "k7_rerun.log",) if path.is_file()]
    analysis = analyze_files(logs, reports / "ai_review_site.json")
    results["rejections"] = {"table": markdown_table(analysis), "rows": analysis["rows"],
                             "rules": [rule["id"] for rule in prompt_rules(analysis)]}
    assert analysis["rows"]


def test_replay_auto_stage_dry_run(results: dict[str, Any], tmp_path: Path) -> None:
    from samcloud.assistant import settings as ai_settings
    from samcloud.assistant.auto_stage import run_auto_stage
    from samcloud.assistant.learned_tools import SCHEMA_VERSION, Library

    library = Library(tmp_path / "library").configure_auto(None)
    definition = {"schema": SCHEMA_VERSION, "kind": "script", "name": "fence_stubs", "domain": "outdoor",
                  "purpose": "delete fence stubs", "code": STUB_CODE, "params_schema": {}, "store_id": "replay"}
    for number in range(3):
        library.record_script(definition, {"project": f"p{number}", "calls": 1, "accepted": 3, "rejected": 0,
                                           "proven": True, "score_delta": 0.2, "types": ["fence"]},
                              origin={"model": "replay"}, store_new=True)
    settings = ai_settings.AssistantSettings(review_learned_dir=str(tmp_path / "library"), review_visual_flow=False,
                                             review_depth=False)
    report = run_auto_stage(_project(), "site", "outdoor", settings, dry_run=True, qa=False)
    results["auto_stage_dry_run"] = report
    assert report["tools"] == 1 and report["runs"][0]["status"] in ("would_apply", "would_take_back", "skipped")
