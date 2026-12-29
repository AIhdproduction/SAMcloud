# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Scan projects (E57): settings, check of the files, storage estimate, create form, home and settings page."""

import asyncio
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from nicegui import ui
import pytest

from samcloud.acquisition import preflight
from samcloud.acquisition.scan import PYE57_MISSING, ScanError, check_scan, export_crs
from samcloud.app.components import scan_form
from samcloud.app.pages import home, settings as settings_page
from samcloud.app.state import state as app_state
from samcloud.core.paths import PROJECT_ROOT
from samcloud.core.project_manager import ProjectManager
from samcloud.scan import precheck
from samcloud.scan.import_scan import _collect, import_scan
from samcloud.scan.inspector import inspect_files, write_inspection
from scan_fixtures import write_slam, write_tls
from test_apriltag_gui import _element, _page_user, _projects_route

GB = 1024 ** 3
GRIDS = {"indoor": .005, "outdoor": .01}


def _home_route() -> None:
    home.render()


def _settings_route() -> None:
    settings_page.render()


_home_route.__module__ = _settings_route.__module__ = "tests.scan_project_route"


@pytest.fixture
def tls(tmp_path: Path) -> Path:
    return write_tls(tmp_path / "site.e57")


def _create(tmp_path: Path, files: list[Path], **scan) -> tuple[ProjectManager, Path]:
    manager = ProjectManager(tmp_path / "projects")
    project = manager.create_project(
        "scan", "", capture_type="scan", class_set="indoor", scan={"files": [str(f) for f in files], **scan},
        scan_inspection=precheck.inspect([str(f) for f in files], scan.get("mode", "auto")))
    return manager, project


# ------------------------------------------------------------------------------------------------ settings


def test_settings_are_normalised_and_checked(tls: Path) -> None:
    scan = check_scan({"files": [f'"{tls}"', ""]})
    assert scan == {"files": [str(tls)], "mode": "auto", "scene": "auto", "stations": {}, "grid_indoor_m": .005,
                    "grid_outdoor_m": .01, "crs": "auto"}
    for change, key in (
            ({"files": []}, "no_files"), ({"files": [str(tls), str(tls).upper()]}, "duplicate"),
            ({"files": [str(tls.with_suffix(".las"))]}, "suffix"), ({"files": [str(tls.with_name("x.e57"))]}, "not_found"),
            ({"mode": "drone"}, "invalid"), ({"stations": {"A": "roof"}}, "invalid"), ({"crs": "EPSG:4326"}, "invalid"),
            ({"grid_indoor_m": 0}, "grid"), ({"grid_outdoor_m": float("nan")}, "grid"), ({"grid_indoor_m": None}, "grid")):
        with pytest.raises(ScanError) as error:
            check_scan({"files": [str(tls)], **change})
        assert error.value.key == key
    nested = tls.parent / "sub" / ".." / tls.name
    (tls.parent / "sub").mkdir()
    assert check_scan({"files": [str(nested)]})["files"] == [str(tls)]
    os.link(tls, tls.with_name("link.e57"))  # one file under two names, as with a mapped drive and its network path
    for other in (nested, tls.with_name("link.e57")):
        with pytest.raises(ScanError) as error:
            check_scan({"files": [str(tls), str(other)]})
        assert error.value.key == "duplicate"
    assert check_scan({"files": [str(tls.with_name("gone.e57"))]}, check_files=False)["files"]
    assert [export_crs("auto", "EPSG:2056"), export_crs("auto", None), export_crs("local", "EPSG:2056")] == [
        "EPSG:2056", "LOCAL", "LOCAL"]


def test_every_message_of_the_check_has_a_text() -> None:
    source = "".join(Path(module).read_text(encoding="utf-8") for module in (
        "samcloud/scan/inspector.py", "samcloud/scan/import_scan.py", "samcloud/scan/precheck.py"))
    codes = set(re.findall(r'"code": "(\w+)"', source)) | set(re.findall(r'_(?:error|warning)\([^"\n]*"(\w+)"', source))
    assert codes
    for language in ("de", "en"):
        texts = json.loads(Path(f"samcloud/app/locales/{language}/projects.json").read_text(encoding="utf-8"))["scan"]
        assert codes <= texts["error"].keys() | texts["warning"].keys()


# --------------------------------------------------------------------------------------------- the check


def test_scan_without_images_is_refused(tmp_path: Path) -> None:
    file = write_tls(tmp_path / "bare.e57", image_count=0)
    found = precheck.inspect([str(file)])
    assert not found["importable"] and [e["code"] for e in found["errors"]] == ["no_usable_images"]
    with pytest.raises(ScanError) as error:
        _create(tmp_path, [file])
    assert error.value.key == "not_importable" and not (tmp_path / "projects" / "scan").exists()


def test_some_stations_without_image_only_warn(tmp_path: Path) -> None:
    found = precheck.inspect([str(write_tls(tmp_path / "part.e57", image_count=1))])
    warning = next(w for w in found["warnings"] if w["code"] == "stations_without_image")
    assert found["importable"] and len(warning["stations"]) == 1
    assert sorted(s["images"] for s in found["precheck"]["stations"]) == [0, 1]


def test_several_files_and_mixed_modes(tmp_path: Path, tls: Path) -> None:
    second, slam = write_tls(tmp_path / "second.e57"), write_slam(tmp_path / "walk.e57")
    found = precheck.inspect([str(tls), str(second)])
    assert found["importable"] and len({s["file"] for s in found["precheck"]["stations"]}) == 2
    mixed = precheck.inspect([str(tls), str(slam)])
    assert not mixed["importable"] and "mixed_modes" in [e["code"] for e in mixed["errors"]]


def _names(files: list[Path]) -> list[str]:
    return [station["name"] for station in precheck.inspect([str(file) for file in files])["precheck"]["stations"]]


def test_station_names_are_unique_over_all_files(tmp_path: Path, tls: Path) -> None:
    (tmp_path / "other").mkdir()
    second, twin = write_tls(tmp_path / "second.e57"), write_tls(tmp_path / "other" / "second.e57")
    one, two = _names([tls])  # a single file keeps its names
    assert two == "Station 2"
    assert _names([tls, second]) == [f"{one} (site)", f"{two} (site)", f"{one} (second)", f"{two} (second)"]
    names = _names([tls, second, twin])
    assert len(set(names)) == 6 and names[3] == "Station 2 (second) (no. 4)" and names == _names([tls, second, twin])
    # Import and scene detection take their stations from the same function, with or without a selection.
    found = inspect_files([str(tls), str(second), str(twin)])
    assert [s["name"] for s in _collect(found, None, [])[0]] == [s["name"] for s in _collect(found, {2}, [])[0]] == names
    walk, again = write_slam(tmp_path / "walk.e57"), write_slam(tmp_path / "other" / "walk.e57")
    names = _names([walk, again])
    assert len(set(names)) == len(names) and _names([walk])[0] == "walk 1"


def test_type_detection_and_choices_are_stored(tmp_path: Path, tls: Path) -> None:
    slam = write_slam(tmp_path / "walk.e57")
    assert precheck.inspect([str(slam)])["mode"] == "slam" and precheck.inspect([str(tls)])["mode"] == "static"
    manager, project = _create(tmp_path, [tls], mode="static", stations={"Station 1": "outdoor"}, crs="local")
    data = manager.load(project)
    assert data["acquisition"]["type"] == data["acquisition"]["capture"] == "scan"
    assert data["acquisition"]["scan"]["mode"] == "static"
    assert data["acquisition"]["scan"]["stations"] == {"Station 1": "outdoor"}
    assert data["settings"]["coordinate_systems"]["export_crs"] == "LOCAL"
    assert data["settings"]["apriltags"]["enabled"] is False
    assert data["settings"]["splat"]["enabled"] is False
    assert {data["workflow"][key] for key in ("alignment", "control_points", "dense_cloud")} == {"skipped"}
    stored = json.loads((project / "scan_inspection.json").read_text(encoding="utf-8"))
    assert stored["mode"] == "static" and stored["requested"] == "static"


def test_other_capture_types_get_no_scan_block(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    manager = ProjectManager(tmp_path / "projects")
    data = manager.load(manager.create_project("photos", str(images), capture_type="drone_gps"))
    assert "scan" not in data["acquisition"] and "capture" not in data["acquisition"]
    assert data["workflow"]["alignment"] != "skipped"


# ------------------------------------------------------------------------------------------- the estimate


def _estimate(points: int, picture_bytes: float, *, slam: bool = False, free: float = 1000, images: int = 1, **grids):
    return preflight.estimate_scan(points, images, int(picture_bytes), slam=slam, grids={**GRIDS, **grids}, defaults=GRIDS,
                                   free_bytes=int(free * GB))


def test_estimate_covers_the_measured_imports() -> None:
    """Measured on disk: 17 + 25 GB and 32 + 45 GB for the import alone. ``peak_typical`` is the value that blocks."""
    house, block = _estimate(970_404_394, 6.24e9, images=131), _estimate(1_288_887_614, 11.4e9, images=156)
    assert 42 * GB <= house.peak_typical < 70e9 and 77 * GB <= block.peak_typical < 90e9
    assert _estimate(1_288_887_614, 11.4e9, images=156, free=76).status == "short"
    # Mobile scan, 45.5 M points kept: 7.2 GB after the import; evidence, clouds and exports then need more than it did.
    walk = _estimate(72_467_646, 2.79e9, images=71, slam=True)
    assert walk.peak_typical == walk.after >= 7.2e9 + 71 * 24e6 + 45.5e6 * 88
    assert walk.after >= 7.2e9 + 71 * 24e6 + 45.5e6 * 88 + 72_467_646 * 7.6  # with the cloud in full resolution


def test_estimate_follows_grid_and_free_space() -> None:
    normal, fine = _estimate(10 ** 9, 5e9), _estimate(10 ** 9, 5e9, indoor=.002)
    assert fine.peak_typical > normal.peak_typical
    assert _estimate(10 ** 9, 5e9, indoor=.05).peak_typical == normal.peak_typical
    assert normal.status == "ok" and _estimate(10 ** 9, 5e9, free=10).status == "short"
    assert not normal.notes  # nothing announces a thinning: only the cloud for the photos depends on the memory


def test_precheck_reports_no_memory_limit(tls: Path, capsys) -> None:
    assert precheck.main([str(tls)]) == 0
    assert [json.loads(line)["event"] for line in capsys.readouterr().out.splitlines()] == ["inspection"]


# ---------------------------------------------------------------------------------------------- the pages


async def _wait(condition, seconds: float = 60) -> None:
    for _ in range(int(seconds / .1)):
        if condition():
            return
        await asyncio.sleep(.1)
    raise AssertionError("timed out")


async def _choose_scan(user) -> None:
    await asyncio.sleep(.2)
    with user:
        next(e for e in user.find(kind=ui.select).elements if e.props.get("label") == "Capture type").value = "scan"
    await asyncio.sleep(.1)


@pytest.fixture
def forms(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[scan_form.ScanForm]:
    """The scan forms the pages build, projects in a temporary folder and an own indoor/outdoor preview."""
    made: list[scan_form.ScanForm] = []
    build = scan_form.ScanForm._build
    monkeypatch.setattr(scan_form.ScanForm, "_build", lambda self: (made.append(self), build(self))[1])
    monkeypatch.setattr(scan_form, "DEBOUNCE_SECONDS", .01)
    monkeypatch.setattr(app_state.projects, "projects_directory", tmp_path / "projects")
    monkeypatch.setattr(app_state, "open_project", lambda path: setattr(app_state, "active_project_directory", path))
    return made


@pytest.mark.anyio
async def test_form_checks_the_files_and_creates_the_project(tls: Path, forms, monkeypatch) -> None:
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        await user.should_not_see(marker="scan-form")
        await _choose_scan(user)
        await user.should_see(marker="scan-form")
        for hidden in ("AprilTag", "Depth model", "Classification model"):
            await user.should_not_see(hidden)
        with user:
            _element(user, "scan-file-1").value = str(tls)
        form = forms[0]
        await _wait(lambda: form.inspection is not None and not form._busy.visible)
        assert _element(user, "scan-headline").text.startswith("Detected: Static scanner (TLS) – 2 stations, 2 images")
        with user:
            _element(user, "scan-station-search").value = form._stations()[0]["label"]
        assert [s["index"] for s in form._shown] == [0]
        user.find(marker="scan-set-outdoor").click()
        await asyncio.sleep(.1)
        name = form._stations()[0]["name"]
        assert form.value["stations"] == {name: "outdoor"}
        with user:
            next(e for e in user.find(kind=ui.input).elements if e.props.get("label") == "Project name").value = "house"
        user.find(marker="create-project").click()
        target = app_state.projects.projects_directory / "house" / "project.samcloud.yml"
        await _wait(target.exists)
        scan = app_state.projects.load(target.parent)["acquisition"]["scan"]
        assert scan["files"] == [str(tls)] and scan["stations"] == {name: "outdoor"}
        stored = json.loads((target.parent / "scan_inspection.json").read_text(encoding="utf-8"))
        assert stored["estimate"]["peak_bytes"] == form._estimate().peak_typical > 0
        write_inspection(target.parent, inspect_files([str(tls)]))  # what the import does
        again = json.loads((target.parent / "scan_inspection.json").read_text(encoding="utf-8"))
        assert again["estimate"] == stored["estimate"] and again["precheck"] == stored["precheck"]


@pytest.mark.anyio
async def test_choices_survive_preview_and_a_further_file(tls: Path, tmp_path: Path, forms, monkeypatch) -> None:
    second, focused = write_tls(tmp_path / "second.e57"), []
    monkeypatch.setattr(scan_form, "_focus", lambda element: focused.append(next(iter(element._markers))))
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        await _choose_scan(user)
        form = forms[0]

        async def checked() -> None:
            await _wait(lambda: form.inspection is not None and not form._busy.visible)

        with user:
            _element(user, "scan-file-1").value = str(tls)
        await checked()
        with user:
            form._table.selected = [form._table.rows[1]]
            form._apply({"event": "scenes", "stations": [
                {"index": i, "scene": "indoor", "confidence": 1., "reason": "measured"} for i in range(2)]})
        assert [row["id"] for row in form._table.selected] == [1]
        user.find(marker="scan-set-outdoor").click()
        await asyncio.sleep(.1)
        assert form.value["stations"] == {"Station 2": "outdoor"}
        assert [row["id"] for row in form._table.selected] == [1]

        user.find(marker="scan-add-file").click()
        await asyncio.sleep(.1)
        with user:
            _element(user, "scan-file-2").value = str(second)
        await checked()
        assert form.value["stations"] == {"Station 2 (site)": "outdoor"} and not form._table.selected
        user.find(marker="scan-remove-1").click()
        await checked()
        assert form.value["files"] == [str(second)] and form.value["stations"] == {}
        user.find(marker="scan-add-file").click()
        user.find(marker="scan-add-file").click()
        await asyncio.sleep(.1)
        user.find(marker="scan-remove-2").click()
        await asyncio.sleep(.1)
        assert focused == ["scan-file-2", "scan-file-1", "scan-file-2", "scan-file-3", "scan-remove-2"]
        # Only the name may break its text; the other columns keep whole words on a phone.
        wrapping = [c["name"] for c in form._table.columns if "normal" in c.get("style", "")]
        assert wrapping == ["label"] and "wrap-cells" not in form._table.props


@pytest.mark.anyio
async def test_settings_after_an_aborted_import(tls: Path, tmp_path: Path, forms, monkeypatch) -> None:
    manager, project = _create(tmp_path, [tls])
    data = manager.load(project)
    assert data["settings"]["coordinate_systems"]["export_crs"] == "EPSG:2056"
    data["acquisition"]["locked"] = True
    manager.save(project, data)
    report = project / "scan_inspection.json"
    bare = inspect_files([str(tls)])
    report.write_text(json.dumps(bare), encoding="utf-8")  # an import without the check of the form, aborted
    assert scan_form.load_scan_inspection(project) is None
    async with _page_user("/settings", _settings_route, project, monkeypatch) as user:
        await _wait(lambda: forms[0].inspection is not None and not forms[0]._busy.visible)
        assert len(forms[0]._stations()) == 2
        user.find("Save settings").click()
        await asyncio.sleep(.5)
    assert manager.load(project)["settings"]["coordinate_systems"]["export_crs"] == "EPSG:2056"
    assert len(json.loads(report.read_text(encoding="utf-8"))["precheck"]["stations"]) == 2
    # Without the files nothing can be checked: the settings stay editable and the coordinate system stays.
    report.write_text(json.dumps(bare), encoding="utf-8")
    monkeypatch.setattr(Path, "is_file", lambda self, _real=Path.is_file: self.suffix != ".e57" and _real(self))
    async with _page_user("/settings", _settings_route, project, monkeypatch) as user:
        with user:
            _element(user, "scan-grid-indoor").value = 8
        user.find("Save settings").click()
        await asyncio.sleep(.5)
    data = manager.load(project)
    assert forms[1].inspection is None and data["settings"]["coordinate_systems"]["export_crs"] == "EPSG:2056"
    assert data["acquisition"]["scan"]["grid_indoor_m"] == pytest.approx(.008)


def test_stations_of_a_finished_import_without_the_form(tmp_path: Path) -> None:
    from scan_fixtures import write_rooms

    file, project = write_rooms(tmp_path / "rooms.e57"), tmp_path / "project"
    import_scan([str(file)], project)
    found = scan_form.load_scan_inspection(project)["precheck"]
    assert found["crs"] == "EPSG:2056" and all(s["points"] and s["scene"] == "indoor" for s in found["stations"])


@pytest.mark.anyio
async def test_form_blocks_without_images_and_without_space(tls: Path, tmp_path: Path, forms, monkeypatch) -> None:
    bare = write_tls(tmp_path / "bare.e57", image_count=0)
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        await _choose_scan(user)
        form = forms[0]
        with user:
            _element(user, "scan-file-1").value = str(bare)
        await _wait(lambda: form.inspection is not None and not form._busy.visible)
        await user.should_see("classification is not possible")
        with pytest.raises(ScanError) as error:
            form.require_usable()
        assert error.value.key == "not_importable"
        monkeypatch.setattr(preflight, "free_space", lambda _path: (1000, "X:"))
        with user:
            _element(user, "scan-file-1").value = str(tls)
        assert form.inspection is None  # the old answer never counts for new files
        await _wait(lambda: form.inspection is not None and not form._busy.visible)
        with pytest.raises(ScanError) as error:
            form.require_usable()
        assert error.value.key == "no_space"


def test_the_app_starts_without_pye57_and_a_scan_run_says_why(tmp_path: Path) -> None:
    """An installation updated without setup.bat: every module of the app imports, only the scan run stops."""
    code = """
import importlib, pkgutil, runpy, sys
sys.modules["pye57"] = None  # as if not installed
import main, samcloud.app
for module in pkgutil.walk_packages(samcloud.app.__path__, "samcloud.app."):
    importlib.import_module(module.name)
print("app imported", flush=True)
sys.argv = ["run", "--project", sys.argv[1]]
runpy.run_module("samcloud.scan.run", run_name="__main__")
"""
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path)], cwd=PROJECT_ROOT, capture_output=True, text=True,
                          timeout=300)
    assert "app imported" in done.stdout, done.stderr
    assert done.returncode == 1 and done.stderr.strip().endswith(f"[scan] ERROR: {PYE57_MISSING}"), done.stderr
    assert "Traceback" not in done.stderr


@pytest.mark.anyio
async def test_form_and_start_say_that_pye57_is_missing(tls: Path, tmp_path: Path, forms, monkeypatch) -> None:
    project = _create(tmp_path, [tls])[1]
    monkeypatch.setitem(sys.modules, "pye57", None)
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        await _choose_scan(user)
        with user:
            _element(user, "scan-file-1").value = str(tls)
        await user.should_see(PYE57_MISSING)
        with pytest.raises(ValueError, match=re.escape(PYE57_MISSING)):
            app_state.processing.start_pipeline(project)


@pytest.mark.anyio
async def test_cancel_ends_the_process(tls: Path, forms, monkeypatch) -> None:
    monkeypatch.setattr(scan_form, "_command", lambda *_: [sys.executable, "-c", "import time; time.sleep(60)"])
    async with _page_user("/projects", _projects_route, None, monkeypatch) as user:
        await _choose_scan(user)
        form = forms[0]
        with user:
            _element(user, "scan-file-1").value = str(tls)
        await _wait(lambda: form._check is not None)
        process = form._check.process
        user.find(marker="scan-cancel").click()
        await _wait(lambda: process.poll() is not None, 15)
        await user.should_see("The check was cancelled")


@pytest.mark.anyio
async def test_home_shows_failed_stages_and_offers_the_full_resolution(tls: Path, tmp_path: Path, forms, monkeypatch) -> None:
    manager, project = _create(tmp_path, [tls])
    data = manager.load(project)
    data["workflow"].update(classification="completed", refinement="completed", export="completed")
    manager.save(project, data)
    products = project / "products"
    for old in ("dxf/export/scan_1_clean.dxf", "bim/building/scan.ifc", "scan_classes/coarse/report.json",
                "classified/classified.ply"):
        (products / old).parent.mkdir(parents=True, exist_ok=True)
        (products / old).write_text("{}", encoding="utf-8")
    (products / "scan_run.json").write_text(json.dumps({"tiling": "coarse", "stages": {
        "Scan classification": {"done": True}, "Privacy masks": {"done": False, "error": "2 images without a mask"},
        "DXF/IFC": {"done": False, "error": "x", "finished": ["Ground floor"], "failed": ["Attic", "outdoor"]},
        "AI review": {"done": False, "error": "no provider"}}}), encoding="utf-8")
    launched = []
    monkeypatch.setattr(app_state.processing, "_start_export", lambda folder, _project, command, **_k: launched.append(command))
    async with _page_user("/", _home_route, project, monkeypatch) as user:
        assert _element(user, "scan-problem-dxf").text.splitlines() == [
            "DXF/IFC: Failed: Attic, Surroundings. Finished: Ground floor.", "AI review: no provider"]
        assert _element(user, "scan-problem-refinement").text == "Pixelating persons: 2 images without a mask"
        assert _element(user, "scan-problem-export").text == ""
        assert _element(user, "home-dxf-step-status").text.lower() == "partly finished"
        user.find(marker="scan-export-full").click()
        await asyncio.sleep(.2)
        assert launched[0][1:] == ["-m", "samcloud.scan.classify", "--project", str(project.resolve()), "--tiling", "coarse",
                                   "--full-only"]
    full = products / "scan_classes" / "coarse" / "scan_full"
    full.mkdir()
    for content, marker in (("complete", "scan-full-ready"), ("outdated", "scan-export-full"), ("unfinished", "scan-export-full")):
        (full / "scan_full.json").write_text(json.dumps({"state": content}), encoding="utf-8")
        async with _page_user("/", _home_route, project, monkeypatch) as user:
            await user.should_see(marker=marker)


@pytest.mark.anyio
async def test_home_and_settings_of_a_scan(tls: Path, tmp_path: Path, forms, monkeypatch) -> None:
    manager, project = _create(tmp_path, [tls])
    async with _page_user("/", _home_route, project, monkeypatch) as user:
        await user.should_not_see("Align cameras")
        await user.should_see("Import the scan (E57)")
        await user.should_see("site.e57")
    data = manager.load(project)
    data["acquisition"]["locked"] = True
    manager.save(project, data)
    tls.unlink()  # a finished project stays editable without its files
    async with _page_user("/settings", _settings_route, project, monkeypatch) as user:
        await user.should_see(marker="scan-skipped-steps")
        await user.should_not_see("Export CRS")
        assert not _element(user, "scan-file-1").enabled
        with user:
            _element(user, "scan-grid-indoor").value = 8
        user.find("Save settings").click()
        await asyncio.sleep(.5)
    assert manager.load(project)["acquisition"]["scan"]["grid_indoor_m"] == pytest.approx(.008)
