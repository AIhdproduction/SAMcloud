# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Process a laser scan project from the E57 files to the finished products::

    python -m samcloud.scan.run --project <project>

Stages: indoor/outdoor per station, import, classification with rules, final cloud, viewer cloud, privacy masks of the
scan images, checkpoints, 3D lines, the cloud in full resolution, DXF/IFC, AI review, report. The settings come from
``acquisition.scan`` in project.samcloud.yml. ``products/scan_run.json`` remembers what every finished stage was made from,
so an interrupted run continues at the first unfinished stage, and a changed setting repeats only the stages that depend on
it. It also holds the error of a stage whose failure does not undo the others (``status``).
"""

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback


from samcloud.acquisition.scan import PYE57_MISSING, check_scan, is_scan, pye57_missing
from samcloud.assistant import limit_wait
from samcloud.drone.env_job import follow_ai
from samcloud.engine.eta import ProgressEstimator, RateStore, scan_plan
from samcloud.engine.run_summary import RunSummary

if __name__ == "__main__" and pye57_missing():  # before the imports below fail with a traceback
    raise SystemExit(f"[scan] ERROR: {PYE57_MISSING}")

from samcloud.core.processes import record_run

from .classify import TILING
from .import_scan import _scene_list, _write_json, import_scan, is_occupied
from .precheck import inspect
from .products import publish, result_folder
from .status import STATE, read_json as _read

# Raise it when the classifier, the rules or the transfer give other results: finished projects are then classified again
# from the stored SAM evidence, which has its own version in ``classify``.
RESULTS_VERSION = 1
# Raise it when the drawings of a scan with storeys get other content: a finished project is then drawn again from its classified cloud.
DRAWINGS_VERSION = 2  # 2: openings the panoramas show
BEAT = 30  # seconds between two updates of progress.json while a step has nothing to count
# Share of the classification at the end of its phases: SAM3 takes hours on the GPU, the rest is CPU time.
PHASES = {"sam3": .9, "movers": .91, "cells": .92, "visibility and zones": .93, "votes": .975, "rules": .977,
          "instances": .985, "neighbours": .99, "clouds": 1.}
COUNTED = {"SAM3 tiles": (0., .9), "persons and vehicles": (.9, .91), "visible cells": (.92, .93),
           "votes, station": (.93, .975), "full cloud": (0., 1.)}  # begin and end of the phases that count
ADOPTED = "adopted"  # instead of the input of a stage: made by hand from the same files
NOT_NEEDED = ("camera alignment", "dense reconstruction", "control point adjustment", "depth fill", "plane fill",
              "surface fusion", "point removal")  # photo steps; a scan is measured, registered and complete


def _stamp(path: Path | str) -> list:
    stat = Path(path).stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


class StageError(RuntimeError):
    """An optional stage without its result. ``details`` go into scan_run.json: ``finished`` and ``failed`` parts."""

    def __init__(self, message: str, **details):
        super().__init__(message)
        self.details = details


class ScanRun:
    def __init__(self, project: Path | str, progress_file: Path | str | None = None):
        from samcloud.core.paths import PROJECT_ROOT
        from samcloud.core.project_manager import ProjectManager
        from samcloud.engine.pipeline import ProgressTracker

        self.project = Path(project).absolute()
        self.products, self.reports = self.project / "products", self.project / "reports"
        self.manager = ProjectManager()
        self.config = self.manager.load(self.project)
        if not is_scan(self.config):
            raise ValueError(f"Not a scan project: {self.project}")
        self.scan = check_scan(self.config["acquisition"].get("scan") or {})
        self.files = self.scan["files"]
        self.state = {"stages": {}, **_read(self.products / STATE)}
        self.chain = ""
        self.progress_file = Path(progress_file or self.reports / "progress.json")
        rates = RateStore(PROJECT_ROOT / "projects" / ".samcloud_stage_rates.json", profile="scan_tiles")
        self.estimator = ProgressEstimator([], rates, own_speed=frozenset({"classification"}))
        self.tiles, self.measured = 0, True  # False: a part of the running stage was done before, its time says nothing
        self.tracker = ProgressTracker(self.progress_file, self.estimator)
        self.progress_lock, self.drawing = threading.Lock(), False
        self.classified = self.products / "classified" / "classified.ply"
        self.summary = RunSummary(self.products, {
            "capture_type": "scan", "gpu": self._workflow().get("use_gpu", True), "geometry_refinement": False,
            "classified_output": str(self.classified), "skipped_steps": {name: "not needed (scan)" for name in NOT_NEEDED},
            "classification_summary": str(self.reports / "classification_summary.json")})

    def _workflow(self) -> dict:
        return self.config.get("settings", {}).get("workflow", {})

    # ------------------------------------------------------------------------------------------------ stage bookkeeping

    def _stage(self, name: str, inputs, outputs: list[Path], work, *, optional: bool = False) -> bool:
        """Run ``work`` unless the stage was finished from the same inputs. Later stages depend on this one, except
        when it is ``optional``: its failure or repetition does not change them, and the error is only recorded. An
        optional stage that returns False has nothing to report but is tried again."""
        digest = hashlib.sha1(json.dumps([self.chain, inputs], sort_keys=True, default=str).encode()).hexdigest()
        if not optional:
            self.chain = digest
        entry = self.state["stages"].get(name, {})
        if entry.get("done") and entry.get("input") in (digest, ADOPTED) and all(path.exists() for path in outputs):
            print(f"[scan] {name}: already done", flush=True)
            seconds = entry.get("seconds", 0)
            self.summary.record_stage(name, seconds)
            self.summary.started_clock -= seconds
            self.state["stages"][name] = {"input": digest, "done": True, "seconds": seconds}
            self._save()
            self.measured = False
            return False
        if not optional and entry.get("input") not in (None, digest, ADOPTED):  # what was made from it is outdated now
            names = list(self.state["stages"])
            for later in names[names.index(name) + 1:]:
                self.state["stages"][later]["done"] = False
        print(f"\n[scan] {name}", flush=True)
        self.state["stages"][name] = {"input": digest, "done": False}
        self._save()
        started, waited = time.perf_counter(), limit_wait.run_waited(self.project)
        problem = {}
        try:
            finished = work() is not False
        except Exception as error:  # noqa: BLE001 - the results of the other stages stay
            if not optional:
                raise
            if not isinstance(error, StageError):
                traceback.print_exc()
            self.measured = False
            finished, problem = False, {"error": str(error) or type(error).__name__, **getattr(error, "details", {})}
            print(f"WARNING: {name}: {problem['error']}", flush=True)
        waited = limit_wait.run_waited(self.project) - waited  # for the usage limit of the AI: no computing time
        seconds = round(time.perf_counter() - started - waited, 1)
        self.summary.started_clock += waited
        self.summary.record_stage(name, seconds)
        self.state["stages"][name] = {"input": digest, "done": finished, "seconds": seconds, **problem}
        self._save()
        self._free_memory()
        return True

    def _save(self) -> None:
        _write_json(self.products / STATE, self.state)

    @staticmethod
    def _free_memory() -> None:
        gc.collect()
        if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
            sys.modules["torch"].cuda.empty_cache()

    def _share(self, share: float, detail: str = "") -> None:
        with self.progress_lock:
            self.tracker.report_prepare(share, 1, detail)

    def _end(self) -> None:
        self._share(1)  # also drops the detail of the stage
        if self.estimator.current and not self.measured:  # neither learn from it nor derive the speed of the PC
            self.estimator.set_units(self.estimator.current.name, 0)
        self.measured = True

    def _begin(self, key: str) -> None:
        self._end()
        with self.progress_lock:
            self.tracker.begin(key)

    def _draw_progress(self, detail: str = "") -> None:
        """Progress of the steps after the estimated ones: only the texts change."""
        from samcloud.engine.auto_dxf import STAGE_TEXT, _write_progress

        with self.progress_lock:
            self.drawing = True
            _write_progress(self.progress_file, STAGE_TEXT, detail)

    def _outdoor_progress(self, text: str) -> None:
        from samcloud.engine.auto_dxf import outdoor_detail

        self._draw_progress(outdoor_detail(text))

    def _beat(self, stop: threading.Event) -> None:
        """Keep the times in progress.json current during long steps without a counter (sorting, converters, DXF jobs).
        It only shows that this process lives; the share and the detail show whether the work goes on."""
        from samcloud.engine.auto_dxf import _write_progress

        while not stop.wait(BEAT):
            with self.progress_lock:
                if self.drawing:
                    now = _read(self.progress_file)
                    _write_progress(self.progress_file, now.get("stage", ""), now.get("detail", ""))
                elif self.estimator.current:
                    self.tracker.write(force=True)

    # ------------------------------------------------------------------------------------------------ stages

    def run(self) -> None:
        stop = threading.Event()
        beat = threading.Thread(target=self._beat, args=(stop,), daemon=True)
        beat.start()
        try:
            self._run()
        finally:
            stop.set()
            beat.join()

    def _run(self) -> None:
        self.products.mkdir(parents=True, exist_ok=True)
        inspection = inspect(self.files, self.scan["mode"], tiles=True)
        if not inspection["importable"]:
            raise ValueError("The scan cannot be imported: " + ", ".join(e["code"] for e in inspection["errors"]))
        self.state.update(scanner=self._scanner(), tiling=TILING)
        for entry in self.state["stages"].values():  # errors of the last run; they come back if the stage fails again
            entry.pop("error", None)
        points = sum(station["point_count"] for file in inspection["files"] for station in file["stations"]) / 1e6
        images, self.tiles = inspection["precheck"]["images"], inspection["precheck"]["tiles"]
        self.estimator.replan(scan_plan(points, images, self.tiles))
        self.estimator.export = self._export_plan(images)

        from samcloud.dxf.ai_review import announce

        announce(self.project, lambda text: print(f"[scan] {text}", flush=True))
        self._begin("scan_import")
        self._stage("Scan scenes", [[_stamp(f) for f in self.files], self.scan["mode"], self.scan["scene"],
                                    self.scan["stations"]],
                    [self.products / "scan_scene_map.json"], lambda: self._scenes(inspection["precheck"]["stations"]))
        scenes = _read(self.products / "scan_scene_map.json")
        self._adopt_import(inspection, scenes)
        self._stage("Scan import", [scenes, self.scan["grid_indoor_m"], self.scan["grid_outdoor_m"]],
                    [self.products / "dense" / "scan" / "points", self.products / "scan_views.json"], lambda: self._import(scenes))
        crs, class_set = self._coordinates(), self._class_set()

        self._begin("classification")
        from samcloud.classification.custom import project_classes_path

        folder = result_folder(self.project, TILING)
        self._stage("Scan classification", [RESULTS_VERSION, crs, TILING, hashlib.sha1(
                        project_classes_path(self.project).read_bytes()).hexdigest()],
                    [folder / name for name in ("scan_1cm.laz", "scan_delivery.laz", "report.json")], self._classify)

        self._begin("scan_cloud")
        self._stage("Classified cloud", class_set, [self.classified, self.classified.with_suffix(".las")],
                    lambda: publish(self.project, TILING, class_set, self._share))
        self._stage("Viewer cloud", None, [self.products / "viewer" / "potree" / "dense"], self._viewer, optional=True)

        from samcloud.assistant.visual.privacy_masks import PRIVACY_VERSION

        self._begin("scan_images")
        self._stage("Privacy masks", PRIVACY_VERSION, [], self._privacy, optional=True)
        survey = self.project / "control_points" / "control_points.csv"
        if survey.is_file():
            self._stage("Checkpoints", _stamp(survey), [], lambda: self._checkpoints(survey), optional=True)
        else:
            self.state["stages"].pop("Checkpoints", None)
        self._stage("3D lines", None, [], self._lines, optional=True)
        self._begin("scan_full")
        self._stage("Full resolution cloud", None, [folder / "scan_full" / "scan_full.json"],
                    lambda: self._classifier().export_full(), optional=True)
        self._end()
        with self.progress_lock:
            self.tracker.finish()

        self._write_summary(crs, class_set)
        from samcloud.engine.auto_dxf import auto_dxf_enabled

        if auto_dxf_enabled(self.config.get("settings")):
            self._drawings(class_set)
        self._write_summary(crs, class_set)
        self._note_problems()
        with self.progress_lock:
            self.tracker.update(100, "Complete")

    def _export_plan(self, panoramas: int) -> list[tuple[str, float]]:
        """DXF/IFC and AI review, as far as they are switched on."""
        from samcloud.dxf.ai_review import check_active, resolve_settings, run_override
        from samcloud.engine.auto_dxf import auto_dxf_enabled

        if not auto_dxf_enabled(self.config.get("settings")):
            return []
        try:
            override = run_override(None, self.project)
            active, _ = check_active(override, resolve_settings(ai_review=override, project_dir=self.project))
        except Exception as error:  # noqa: BLE001 - only an estimate
            print(f"WARNING: The time of the AI review is not planned: {error}")
            active = False
        return [("dxf_ifc", panoramas), *([("ai_review", panoramas)] if active else [])]

    def _scanner(self) -> str:
        """Maker and model of the scanners, as far as the files name them (for the report)."""
        from .e57_reader import E57Reader

        found = {}
        for path in self.files:
            with E57Reader(path) as reader:
                item = reader.scan_metadata(0) if reader.vector("data3D") else {}
            found[" ".join(str(item[k]) for k in ("sensorVendor", "sensorModel") if item.get(k))] = None
        return ", ".join(name for name in found if name)

    def _adopt_import(self, inspection: dict, scenes: dict) -> None:
        """Keep an import that was started by hand if it is what this run would make; refuse any other workspace this run
        did not make."""
        if not is_occupied(self.products / "dense") or "Scan import" in self.state["stages"]:
            return
        report = _read(self.reports / "scan_import_report.json")
        made, stations = report.get("request") or {}, _read(self.products / "scan_views.json").get("stations", [])
        count = len(inspection["precheck"]["stations"])
        used = report.get("grid", {}).get("wanted_m", {})  # the grid of a scene without a station does not matter

        def files(stamps) -> list:
            return [[os.path.normcase(path), size, changed] for path, size, changed in stamps]

        same = {
            "files": files(made.get("files", [])) == files(_stamp(path) for path in self.files),
            "scan type": report.get("mode") == inspection["mode"],
            f"{len(stations)} instead of {count} stations": len(stations) == count,
            "indoor/outdoor": len(stations) != count or [s["scene"] for s in stations] == _scene_list(scenes, count),
            "grid": bool(used) and all(self.scan[f"grid_{scene}_m"] == size for scene, size in used.items()),
            "partial import": all(made.get(name, "") is None for name in ("stations", "max_points")),
            "view plan": made.get("view_plan") == "cubemap"}
        if different := [name for name, equal in same.items() if not equal]:
            raise FileExistsError(f"The project already has a dense workspace of other data or settings "
                                  f"({', '.join(different)}): {self.products / 'dense'}")
        print("[scan] using the existing import", flush=True)
        self.state["stages"]["Scan import"] = {"input": ADOPTED, "done": True,
                                               "seconds": report.get("seconds", {}).get("total", 0)}

    def _scenes(self, stations: list[dict]) -> None:
        override = {str(station["index"]): self.scan["stations"][station["name"]] for station in stations
                    if station["name"] in self.scan["stations"]}
        if self.scan["scene"] != "auto":
            result = {"default": self.scan["scene"], **override}
        else:
            from .scene import detect, scene_map

            done = 0

            def progress(text) -> None:
                nonlocal done
                done += 1
                print(text, flush=True)
                self._share(.2 * done / max(len(stations), 1), f"Station {done}/{len(stations)}")

            found = detect(self.files, mode=self.scan["mode"], override=override, progress=progress)
            _write_json(self.products / "scan_scenes.json", {"stations": found})
            result = scene_map(found)
        _write_json(self.products / "scan_scene_map.json", result)

    def _import(self, scenes: dict) -> None:
        dense, old = self.products / "dense", self.products / "dense.replaced"
        if is_occupied(dense):  # made by an earlier run of this command with other settings
            if not (dense / "scan" / "points").is_dir():
                raise FileExistsError(f"Not a scan workspace: {dense}")
            if old.exists():
                shutil.rmtree(old)
            os.replace(dense, old)
        if old.exists():
            shutil.rmtree(old)
        # The import publishes its folder in one last step: from here on an existing folder is the finished import.
        self.state["stages"]["Scan import"]["done"] = True
        self._save()
        import_scan(self.files, self.project, scene=scenes, mode=self.scan["mode"],
                    grids={"indoor": self.scan["grid_indoor_m"], "outdoor": self.scan["grid_outdoor_m"]},
                    progress=lambda share, detail: self._share(.2 + .8 * share, detail))

    def _coordinates(self) -> str:
        """Apply the chosen coordinate system. Only its name changes, the coordinates stay as measured."""
        from samcloud.pointcloud.georeference import scan_georeference

        path = self.products / "scan_origin.json"
        stored = json.loads(path.read_text(encoding="utf-8"))
        detected = stored.get("detected_crs", stored["crs"])
        crs = detected if self.scan["crs"] == "auto" else self.scan["crs"].upper()
        if crs != stored["crs"]:
            georeference = self.products / "georeference.json"
            pairs = json.loads(georeference.read_text(encoding="utf-8"))["pairs"]
            _write_json(georeference, scan_georeference(stored["origin"], crs, pairs))
            _write_json(path, {**stored, "crs": crs, "detected_crs": detected})
        return crs

    def _class_set(self) -> str:
        """Class set of the ids in the cloud: indoor as soon as one station is indoor; stored with the CRS."""
        views = _read(self.products / "scan_views.json")
        scenes = {views["stations"][panorama["station"]]["scene"] for panorama in views["panoramas"]}
        class_set = "indoor" if "indoor" in scenes else "outdoor"
        config = self.manager.load(self.project)
        settings = config.setdefault("settings", {})
        classification = settings.setdefault("classification", {})
        coordinates = settings.setdefault("coordinate_systems", {})
        wanted = {"working_crs": "LOCAL", "export_crs": _read(self.products / "scan_origin.json")["crs"]}
        if classification.get("class_set") != class_set or any(coordinates.get(k) != v for k, v in wanted.items()):
            classification["class_set"] = class_set
            coordinates.update(wanted)
            self.manager.save(self.project, config)
        self.config = config
        return class_set

    def _classifier(self):
        from .classify import Classifier

        def say(text, **_options) -> None:
            print(text, flush=True)
            label, _, rest = str(text).removeprefix("[scan classes] ").partition(": ")
            if label in COUNTED and (match := re.match(r"(\d+)/(\d+)", rest)):
                begin, end = COUNTED[label]
                if label == "SAM3 tiles":  # after an interruption only the missing ones
                    with self.progress_lock:
                        self.estimator.set_units("classification", int(match[2]))
                    self.measured = int(match[2]) == self.tiles
                self._share(begin + (end - begin) * int(match[1]) / max(int(match[2]), 1), f"{label} {match[0]}")
            elif label in PHASES:
                self._share(PHASES[label])

        return Classifier(self.project, TILING, progress=say)

    def _classify(self) -> None:
        from .rules import apply_rules

        self.measured = False  # until SAM3 reports that it labels every tile
        self._classifier().run(rules=apply_rules)

    def _viewer(self) -> None:
        from samcloud.viewer.potree import ensure_potree

        ensure_potree(self.project, "dense")  # if it fails, the page converts it when it is opened

    def _privacy(self) -> None:
        from samcloud.assistant.visual.privacy_masks import ensure_privacy_masks

        names = list(_read(self.products / "scan_views.json")["images"])
        result = ensure_privacy_masks(self.project, names, heartbeat=lambda done, total, _built: self._share(
            .8 * done / max(total, 1)))
        print(f"[scan] privacy masks: {result['built']} built, {result['reused']} reused", flush=True)
        if result["missing"]:
            raise StageError(f"{len(result['missing'])} scan images have no privacy mask and are not shown: "
                             f"{result['reason']}")

    def _checkpoints(self, survey: Path) -> None:
        from samcloud.drone.checkpoints import evaluate_checkpoints

        evaluate_checkpoints(self.project, survey, name="scan")

    def _lines(self) -> None:
        from samcloud.engine.pipeline import _lines3d_stage

        summary = RunSummary(self.products, {})  # its stage time is recorded here
        _lines3d_stage(argparse.Namespace(gpu="1" if self._workflow().get("use_gpu", True) else "0"), self.products,
                       summary, self.reports, self.classified)
        self.summary.settings.update(summary.settings)
        if error := summary.settings.get("lines3d", {}).get("error"):
            raise StageError(str(error))

    @limit_wait.one_run()
    def _drawings(self, class_set: str) -> None:
        """DXF/IFC and AI review. As for photo projects, a problem here does not undo the classified cloud."""
        report = self.reports / "scan_cad.json"

        def written() -> int | None:
            return report.stat().st_mtime_ns if report.is_file() else None

        def cad() -> None:
            from samcloud.dxf.state import load_state, save_state, state_path

            self._draw_progress()
            if not state_path(self.project).is_file():  # a scan is drawn in its own coordinates; the DXF page can change it
                state = load_state(self.project)
                state.view["coordinates"] = "original"
                save_state(self.project, state)
            if class_set == "outdoor":  # no storeys: the outdoor chain, with its own AI review
                from samcloud.core.configuration import CONFIG_OVERLAY_ENV
                from samcloud.core.paths import CONFIG_DIRECTORY

                command = [sys.executable, "-m", "samcloud.drone.run_environment", "--project", str(self.project),
                           "--no-resume"]
                environment = {CONFIG_OVERLAY_ENV: str(CONFIG_DIRECTORY / "scan_profile.yaml"), **os.environ}
            else:
                command = [sys.executable, "-m", "samcloud.scan_cad.run", "--project", str(self.project)]
                environment = None
            before = written()
            with follow_ai(self.project, self._outdoor_progress):  # indoors the chain never says anything there
                code = subprocess.run(command, env=environment).returncode
            parts = {}
            if class_set == "indoor":
                parts = self._parts(_read(report) if written() != before else {})  # an old report says nothing
                try:
                    self._site_drawing()
                except Exception:  # noqa: BLE001 - the storeys and the IFC are finished
                    traceback.print_exc()
                    parts["site plan"] = False
            if code or not all(parts.values()):
                raise StageError(f"DXF/IFC incomplete (exit code {code})",
                                 finished=[name for name, done in parts.items() if done],
                                 failed=[name for name, done in parts.items() if not done])

        # What an earlier try finished is not done again, and a review of only some storeys is short: neither teaches anything.
        first = {name for name in ("DXF/IFC", "AI review") if name not in self.state["stages"]}
        ran = self._stage("DXF/IFC", DRAWINGS_VERSION if class_set != "outdoor" else None, [], cad, optional=True)
        drawn = self.state["stages"]["DXF/IFC"]
        if ran and drawn["done"] and "DXF/IFC" in first and class_set == "indoor":  # outdoors the AI review is part of it
            self.estimator.learn_export({"dxf_ifc": drawn["seconds"]})
        if class_set == "indoor" and (drawn["done"] or drawn.get("finished")):  # never review only old drawings
            if self._stage("AI review", [self._workflow().get("ai_review"), written()], [], self._ai_review, optional=True):
                reviewed = self.state["stages"]["AI review"]
                self.estimator.learn_export({"ai_review": reviewed["seconds"] if reviewed["done"] and drawn["done"] and "AI review" in first else 0.0})

    def _parts(self, report: dict) -> dict[str, bool]:
        """Storeys by name, the outdoor zone and, if it failed, the building IFC of ``scan_cad.json``: finished or not."""
        from samcloud.dxf.state import load_state

        names = {level.get("id"): level.get("name") for level in load_state(self.project).levels}
        parts = {names.get(level) or level: state == "done" for level, state in report.get("levels", {}).items()}
        outdoor, building = report.get("outdoor"), report.get("building")
        if outdoor not in (None, "no outdoor zone"):
            parts["outdoor"] = not str(outdoor).startswith(("failed", "running"))
        if isinstance(building, dict) and building.get("written") is False:
            parts["building"] = False
        return parts

    def _note_problems(self) -> None:
        """The last lines of run_summary.txt: the AI review and every stage without its result."""
        from samcloud.dxf.ai_review import record_in_run_summary
        from samcloud.engine.auto_dxf import _add_warning

        review = self.state["stages"].get("AI review", {})
        if review.get("done") or review.get("error"):
            record_in_run_summary(self.project, _read(self.reports / "auto_dxf.json").get("ai_review_lines", []))
        problems = [f"{name}: {entry['error']}" + (f" ({', '.join(entry['failed'])})" if entry.get("failed") else "")
                    for name, entry in self.state["stages"].items() if entry.get("error")]
        aside = _read(self.reports / "scan_cad.json").get("outdated_storeys") or {}
        if aside.get("edits_not_applied"):
            problems.append(f"the edits of {', '.join(aside['edits_not_applied'])} belong to other storeys now and were not applied; "
                            "they are kept in products/assistant/deleted")
        _add_warning(self.project, "; ".join(problems))

    def _site_drawing(self) -> None:
        """The site plan with the building beside the storey plans, the surroundings on the ground floor plan."""
        from samcloud.scan_cad.drawing import write_site_drawings

        write_site_drawings(self.project)

    def _ai_review(self) -> bool:
        """The review step of the normal storey job; its finished steps are not repeated. False: switched off."""
        from samcloud.app.dxf_controller import DxfPageController
        from samcloud.dxf.ai_review import check_active, pin_run_model, resolve_settings, run_override
        from samcloud.dxf.jobs import dxf_run_metrics_path
        from samcloud.engine.auto_dxf import _collect_reviews, _combine_metrics, _review_ticker, _run_job, select_levels

        override = run_override(None, self.project)
        active, reason = check_active(override, resolve_settings(ai_review=override, project_dir=self.project))
        if not active:
            print(f"[scan] AI review: {reason}", flush=True)
            return False
        controller = DxfPageController(self.project)
        provider, model = pin_run_model(self.project, None, None, None)
        levels, runs, failed = select_levels(controller), [], []

        def locked(tick):
            def run(stage) -> None:
                with self.progress_lock:
                    tick(stage)
            return run

        for number, level in enumerate(levels, 1):
            detail = f"{level} ({number}/{len(levels)})"
            self._draw_progress(detail)
            code = _run_job(controller.runner, "run_all", controller.las_path, "indoor", "pointcloud", level, force=False,
                            on_tick=locked(_review_ticker(self.progress_file, detail)),
                            review={"ai_review": True, "ai_provider": provider, "ai_model": model})
            runs.append(_read(dxf_run_metrics_path(self.project)))
            if code:
                failed.append(level)
        try:
            site = self._site_review(provider, model)
        except Exception:  # noqa: BLE001 - the reviews of the storeys stay
            traceback.print_exc()
            site = {"level": "site", "status": "failed", "ai_review": {}}
        if site:
            levels, runs = [*levels, "site"], [*runs, site]
            if not site["ai_review"]:
                failed.append("site")
        _combine_metrics(self.project, runs, levels)
        result = {"status": "failed" if failed else "completed", "levels": levels, "failed_levels": failed,
                  "reason": f"AI review failed for: {', '.join(failed)}" if failed else ""}
        _collect_reviews(result, runs, self.project)
        _write_json(self.reports / "auto_dxf.json", result)
        for line in result.get("ai_review_lines", []):
            print(line, flush=True)
        # a review that could not run or finish (GPU full, provider away) does not fail its job: try it again next time
        open_reviews = [item for item in result.get("ai_review", []) if item.get("status") in ("failed", "incomplete")]
        if failed or open_reviews or not levels:
            raise StageError(result["reason"] or "; ".join(
                f"{item.get('level')}: {item.get('reason') or item.get('stop_reason') or item['status']}"
                for item in open_reviews) or "no storey to review")
        return True

    def _site_review(self, provider, model) -> dict | None:
        """The review of the outdoor zone, then the building IFC and the site plan with what it changed. None without
        an outdoor zone; an empty ``ai_review`` when it failed."""
        from samcloud.bim.building_export import export_building_ifc
        from samcloud.engine.auto_dxf import REVIEW_DETAIL
        from samcloud.scan_cad.project import activate_scan_profile

        site = self.products / "scan_cad" / "outdoor"
        environment, scene = site / "products" / "environment", site / "products" / "environment" / "cache" / "scene.pkl"
        if not scene.is_file():
            return None
        activate_scan_profile(self.project)  # also for the process below
        before, started = scene.stat().st_mtime_ns, datetime.now(timezone.utc)
        waited = limit_wait.run_waited(self.project)
        command = [sys.executable, "-m", "samcloud.drone.run_environment", "--project", str(site), "--ai-review-fresh", "1"]
        for option, value in (("--ai-provider", provider), ("--ai-model", model)):
            command += [option, str(value)] if value else []
        self._draw_progress(REVIEW_DETAIL)
        with follow_ai(site, self._outdoor_progress):
            code = subprocess.run(command).returncode
        steps = _read(environment / "state.json").get("steps", {})
        if scene.stat().st_mtime_ns != before:
            export_building_ifc(self.project)
            self._site_drawing()
        broken = code or any(steps.get(name, {}).get("status") == "failed" for name in ("ai_review", "scene", "export"))
        finished, waited = datetime.now(timezone.utc), limit_wait.run_waited(self.project) - waited
        return {"level": "site", "status": "failed" if broken else "completed", "started_at": started.isoformat(),
                "finished_at": finished.isoformat(), "total_seconds": round((finished - started).total_seconds() - waited, 1),
                **({"limit_wait_seconds": round(waited, 1)} if waited else {}),
                "ai_review": {} if broken else steps.get("ai_review", {}).get("outputs") or {}}

    def _write_summary(self, crs: str, class_set: str) -> None:
        views = _read(self.products / "scan_views.json")
        self.summary.settings.update({
            "image_count": len(views["images"]), "class_set": class_set, "source_crs": crs, "export_crs": crs,
            "classification_mode": "segearth_ov3", "scan": self.scan})
        self.summary.write()


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--progress-file", type=Path, help="default: <project>/reports/progress.json")
    args = parser.parse_args(arguments)
    run = None
    try:
        run = ScanRun(args.project, args.progress_file)
        record_run(run.products, "acquisition")
        run.run()
    except (OSError, RuntimeError, ValueError, MemoryError) as error:
        print(f"[scan] ERROR: {type(error).__name__}: {error}", flush=True)
        if run is not None:
            run.summary.write("Failed", str(error))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
