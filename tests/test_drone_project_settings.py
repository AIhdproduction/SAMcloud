# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Per-project plan options of drone projects (label switch on the DXF/IFC page): storage, chain, page handler."""

from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import pytest

from samcloud.app import export_queue
from samcloud.drone import project_settings as settings


def test_override_round_trip_and_only_allowed_keys(tmp_path: Path) -> None:
    project = tmp_path / "p"
    assert settings.read_overrides(project) == {}
    assert settings.outdoor_labels_enabled(project, {"dxf": {"labels": {"enabled": True}}}) is True
    assert settings.set_override(project, "dxf.labels.enabled", False) is True
    assert settings.set_override(project, "dxf.labels.enabled", False) is False          # unchanged
    assert settings.read_overrides(project) == {"dxf": {"labels": {"enabled": False}}}
    assert settings.outdoor_labels_enabled(project, {"dxf": {"labels": {"enabled": True}}}) is False
    merged = settings.apply_overrides({"dxf": {"labels": {"enabled": True, "min_area_m2": 5.0}, "hatch": False}}, project)
    assert merged == {"dxf": {"labels": {"enabled": False, "min_area_m2": 5.0}, "hatch": False}}
    with pytest.raises(ValueError):
        settings.set_override(project, "dxf.hatch", True)                                # not an app setting
    with pytest.raises(ValueError):
        settings.set_override(project, "dxf.labels.enabled", "no")
    path = settings.settings_path(project)
    path.write_text(json.dumps({"dxf": {"labels": {"enabled": "off"}}, "curb": {"min_length_m": 9}}), encoding="utf-8")
    assert settings.read_overrides(project) == {}                                       # wrong type / unknown keys ignored
    path.write_text("{broken", encoding="utf-8")
    assert settings.read_overrides(project) == {}
    assert settings.set_override(project, "dxf.labels.enabled", True) is True            # a broken file is replaced


def test_the_project_switch_off_gives_the_plan_without_labels(tmp_path: Path) -> None:
    """The chain's default config (labels on in the yaml) + the project switch off = the original output (golden)."""
    from assistant_outdoor_synthetic import copy_project, golden_digest

    from samcloud.drone.contracts import load_drone_config
    from samcloud.drone.run_environment import _step_scene

    golden = json.loads((Path(__file__).parent / "fixtures" / "outdoor_scene_golden.json").read_text(encoding="utf-8"))
    project = copy_project(tmp_path)
    settings.set_override(project, "dxf.labels.enabled", False)
    config = copy.deepcopy(load_drone_config())
    config.setdefault("dxf", {}).setdefault("labels", {})["enabled"] = True
    out = project / "products" / "environment"
    _step_scene(project, out, config, out / "cache")
    with (out / "cache" / "scene.pkl").open("rb") as handle:
        data = pickle.load(handle)
    assert not [name for name in data["dxf"].layers if name.endswith("-TEXT") and name != "S-TOPO-TEXT"]
    digest = golden_digest(data["scene"], data["dxf"], tmp_path / "digest")
    assert digest["counts"] == golden["counts"]
    for key in ("scene_sha256", "dxf_document_sha256", "ifc_sha256"):
        assert digest[key] == golden[key], key


def _page(project: Path, *, running: bool = False):
    from samcloud.app.pages.dxf import DxfPage

    page = object.__new__(DxfPage)
    page.controller = SimpleNamespace(project_dir=project, uses_environment_chain=True, blocked_message=None,
                                      environment_running=lambda: running)
    page.shared = export_queue.PageState(controller=page.controller)
    page.busy = []
    page.apply_busy = page.busy.append
    page.update_environment_status = lambda: None
    return page


def test_page_switch_stores_the_setting_and_rewrites_a_computed_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.app.pages import dxf as dxf_page

    notes, jobs = [], []
    monkeypatch.setattr(dxf_page.ui, "notify", lambda message, **_kw: notes.append(message))
    monkeypatch.setattr(dxf_page.env_job, "start_environment_job", lambda *args, **kw: jobs.append((args, kw)))
    project = tmp_path / "drone"
    page = _page(project)
    page.set_environment_labels(False)                       # no scene yet: stored, applies on the next run
    assert settings.read_overrides(project) == {"dxf": {"labels": {"enabled": False}}} and jobs == []
    assert notes[-1] == dxf_page.t("dxf.compute.env_labels_later")
    (project / "products" / "environment" / "cache").mkdir(parents=True)
    (project / "products" / "environment" / "cache" / "scene.pkl").write_bytes(b"x")
    page.set_environment_labels(True)                        # computed scene: fast CAD-only rerun from the scene step
    assert jobs == [((project, False), {"steps": "scene", "cad_only": True})]
    assert page.shared.running is True and page.busy == [True]
    assert notes[-1] == dxf_page.t("dxf.compute.env_labels_applying")
    page.set_environment_labels(True)                        # unchanged: nothing happens
    assert len(jobs) == 1
    busy = _page(project, running=True)
    busy.set_environment_labels(False)                       # a run is going on: stored for the next run
    assert len(jobs) == 1 and notes[-1] == dxf_page.t("dxf.compute.env_labels_later")
