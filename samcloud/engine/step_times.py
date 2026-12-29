# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The computing time every result of a project really needed, across stopped and continued runs.

``run_metrics.json`` holds what one run did. A run that continued with finished depth maps did them in seconds, and a run that
crashed wrote no metrics at all. ``reports/step_times.json`` therefore goes along with every step:

* a finished step replaces its earlier time, a step that was taken over keeps it,
* a stopped attempt counts only where the next one goes on with its parts (:data:`RESUMABLE`),
* a new alignment replaces everything, but only once it is valid.

The overview, the protocol and the learned rates of the estimate read the times here. Without the file they are put together
from the ``run_metrics_*.json``. For projects from before it::

    python -m samcloud.engine.step_times --project <folder> [--dry-run] [--splat-meta FILE] [--log FILE]

adds what the logs prove, keeps a copy of every file it changes, and invents nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

FILE = "step_times.json"
SCHEMA = 1
DXF, SPLAT, OTHER = "DXF/IFC-Export", "Gaussian Splat", "Übrige Schritte"
OTHER_ALIGNMENT, OTHER_PROCESSING = "Other steps (alignment)", "Other steps (processing)"

# Group of the overview, phase of the pipeline (what a restart from there replaces), stages.
GROUPS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("Bilder vorbereiten", "alignment", ("Preparing images",)),
    ("Scan importieren", "alignment", ("Scan scenes", "Scan import")),
    ("Ausrichtung", "alignment", ("Preparing GPS references", "Configuring panorama rig", "Feature extraction", "Image matching",
                                  "Sparse reconstruction", "Tie point analysis", "GPS alignment", "Gravity alignment",
                                  "Tie point filtering", "Bundle adjustment")),
    ("Passpunkte", "alignment", ("AprilTags", "Preparing automatic control points", "Applying control points", "Preparing control points")),
    ("Dichte Punktwolke", "dense", ("Preparing dense reconstruction", "Dense stereo", "Dense fusion")),
    ("Klassifizierung", "classification", ("Preparing classification", "Preparing images for reclassification", "Inside or outside",
                                           "SAM3 classification", "SAM3 classification (legacy log)", "SAM3 classification (outside)",
                                           "Photo pixelation", "Georeference", "Scan classification")),
    ("Verbessern & filtern", "refinement", ("Depth prior", "Mirror detection", "Point cleaning", "Depth fill", "Surface fusion", "Plane filling",
                                            "Ghost-layer cleanup", "Superpoint voting", "Class profiles", "Depth evidence", "Geometric refinement",
                                            "Indoor cleanup", "Level fill", "Window filter", "Class refinement", "3D lines", "Inside and outside")),
    (SPLAT, "splat", ("Splat floor",)),
    ("Export", "export", ("LAS export",)),
    (DXF, "export", ("DXF/IFC", "AI review")),
)
PHASES = ("alignment", "dense", "classification", "refinement", "splat", "export")
WITH_NUMBER = ("Tie point filtering", "Bundle adjustment", "Class profiles")  # "Bundle adjustment pass 1"
DATABASE = ("Feature extraction", "Image matching")
RESUMABLE = (*DATABASE, "Dense stereo")
ELSEWHERE = {"Splat"}  # splat_meta.json knows the steps an earlier attempt finished
NOT_IN_TOTAL = {"Umgebungsmodell"}  # added to finished metrics; its time is the one of the DXF/IFC
HEARTBEAT_S = 30.0


def group_of(stage: str) -> tuple[str, str]:
    """Group and phase of a stage."""
    for name, phase, members in GROUPS:
        if stage in members or any(stage.startswith(member) for member in WITH_NUMBER if member in members):
            return name, phase
    return OTHER, "alignment" if stage == OTHER_ALIGNMENT else "classification"


def _read(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _number(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else 0.0


class StepTimes:
    """The record of one project while a run writes it. It never stops the run."""

    def __init__(self, project: Path, run: str = "", data: dict[str, Any] | None = None, *, save: bool = True) -> None:
        self.path, self.run, self.save = Path(project) / "reports" / FILE, run, save
        data = data or {}
        self.stages: dict[str, dict[str, Any]] = data.get("stages") or {}
        self.new: dict[str, dict[str, Any]] = data.get("new") or {}  # of an alignment that is not valid yet
        self.open: dict[str, float] = data.get("open") or {}  # finished parts of steps that did not end
        self.dxf_steps: dict[str, dict[str, float]] = data.get("dxf_steps") or {}
        self.aligning = False
        self._running: dict[str, Any] | None = None
        self._timed, self._aligned = 0.0, False
        self._earlier_rest = 0.0  # of the run whose finished cloud this one takes over
        if stopped := data.get("running"):  # its process died without a word
            self._keep_part(stopped.get("stage"), _number(stopped.get("seen")) - _number(stopped.get("started")))

    # ---- what the pipeline reports ----

    def begin(self, stage: str) -> None:
        now = time.time()
        self._running = {"stage": stage, "started": now, "seen": now, "run": self.run}
        self._store()

    def beat(self) -> None:
        if self._running and time.time() - self._running["seen"] > HEARTBEAT_S:
            self._running["seen"] = time.time()
            self._store()

    def record(self, stage: str, seconds: float, *, failed: bool = False, evidence: str = "") -> None:
        self._running = None
        self._timed += seconds
        if failed:
            self._keep_part(stage, seconds)
        elif stage not in ELSEWHERE | NOT_IN_TOTAL:
            seconds += self.open.pop(stage, 0.0)
            stages = self.new if self.aligning else self.stages
            entry = stages.get(stage)
            if entry and entry.get("run") == self.run:
                seconds += entry["seconds"]
            elif entry and seconds <= 0 and _number(entry.get("seconds")) > 0:
                self._running = None
                self._store()
                return
            stages[stage] = {"seconds": round(seconds, 1), "run": self.run, "evidence": evidence or "measured by the run"}
        self._store()

    def _keep_part(self, stage: str | None, seconds: float) -> None:
        if stage in RESUMABLE and seconds > 0:
            self.open[stage] = round(self.open.get(stage, 0.0) + seconds, 1)

    def accept(self, stage: str) -> None:
        """The last attempt ended with an error, but its result is used."""
        if self.open.get(stage):
            self.record(stage, 0.0)

    def go_on(self, *stages: str) -> None:
        """These steps are done again with their finished parts, so the time of those still counts."""
        for stage in stages:
            if entry := self.stages.pop(stage, None):
                self.open[stage] = self.open.get(stage, 0.0) + entry["seconds"]
        self._store()

    def start_over(self, *stages: str) -> None:
        """The finished parts of these steps are deleted."""
        for stage in stages:
            self.open.pop(stage, None)
        self._store()

    def replaced_from(self, phase: str) -> None:
        """The run computes everything from this phase on again; steps that are switched off now must not stay."""
        first = PHASES.index(phase)
        self.stages = {name: entry for name, entry in self.stages.items()
                       if entry.get("run") == self.run or PHASES.index(group_of(name)[1]) < first}
        self._store()

    def take_over_cloud(self) -> None:
        """The run goes on behind the finished cloud: what an earlier one needed up to there stays."""
        self.replaced_from("splat")
        self._earlier_rest = self.seconds(OTHER_PROCESSING)

    def start_alignment(self) -> None:
        """The times of the present one stay until :meth:`publish`."""
        known = {**self.stages, **self.new}  # the last attempt, else the present alignment, filled the database
        self.aligning, self._aligned, self.new = True, True, {}
        for name in DATABASE:  # until continues_database says otherwise
            if name in known:
                self.open.setdefault(name, known[name]["seconds"])
        self._store()

    def continues_database(self, found: bool) -> None:
        if not found:
            self.start_over(*DATABASE)

    def publish(self) -> None:
        """The new alignment is valid: nothing of the old one is left."""
        self.stages, self.new, self.aligning = self.new, {}, False
        self._store()

    def finish_run(self, total: float) -> None:
        """What lies between the measured steps."""
        rest, self._running = total - self._timed, None
        if rest >= 1:
            rest, self._earlier_rest = rest + self._earlier_rest, 0.0
            self.record(OTHER_ALIGNMENT if self._aligned else OTHER_PROCESSING, rest, evidence="total of the run without its measured steps")
        self._store()

    def seconds(self, stage: str) -> float:
        return _number((self.new.get(stage) or self.stages.get(stage) or {}).get("seconds"))

    @classmethod
    def load(cls, project: Path, run: str = "") -> StepTimes:
        """Load the project's step-time record for a new run."""
        return load(project, run)

    # ---- file ----

    def data(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"schema": SCHEMA, "stages": self.stages, "new": self.new, "open": self.open, "running": self._running}
        if self.dxf_steps:
            payload["dxf_steps"] = self.dxf_steps
        return payload

    def _store(self) -> None:
        if not self.save:
            return
        try:
            _write(self.path, self.data())
        except OSError as error:
            print(f"WARNING: The times of the steps could not be written: {error}", flush=True)


# ---- reading ----


def _is_scan(project: Path) -> bool:
    from samcloud.acquisition.scan import is_scan
    from samcloud.core.configuration import load_yaml

    try:
        return is_scan(load_yaml(project / "project.samcloud.yml"))
    except Exception:  # noqa: BLE001 - no project file: a run of the command line
        return False


def _runs(project: Path) -> list[dict[str, Any]]:
    """Reports of the runs that reached a result, oldest first."""
    runs = [_read(path) for path in (project / "reports").glob("run_metrics_*.json")]
    runs = [run for run in runs if _number(run.get("total_seconds")) and run.get("status") in ("Completed", "Waiting for control points")]
    return sorted(runs, key=lambda run: str(run.get("started_at", "")))


def from_metrics(project: Path) -> StepTimes:
    """The record put together from the reports of the runs, up to the last complete one."""
    runs = _runs(project)
    last = max((index for index, run in enumerate(runs) if run.get("status") == "Completed"), default=-1)
    runs = runs[last:last + 1] if _is_scan(project) else runs[:last + 1]
    times = StepTimes(project, save=False)
    for number, run in enumerate(runs):
        stages, settings = run.get("stage_seconds") or {}, run.get("settings") or {}
        times.run, times._timed, times._aligned = str(run.get("run_id") or run.get("started_at") or number), 0.0, False
        times._earlier_rest = 0.0
        if "Sparse reconstruction" in stages or "Scan import" in stages:
            times.start_alignment()
            times.continues_database(False)  # nothing in the reports says so
            times.publish()
        elif settings.get("cloud_taken_over"):
            times.take_over_cloud()
        elif settings.get("refined_from_cache"):
            times.replaced_from("refinement")
        elif settings.get("reclassified") or settings.get("classification_resumed"):
            times.replaced_from("classification")
        elif settings.get("dense_stereo_resumed"):
            times.go_on("Dense stereo")
            times.replaced_from("classification")
        else:
            times.replaced_from("dense")
        for name, seconds in stages.items():
            if name not in NOT_IN_TOTAL:
                times.record(name, _number(seconds), evidence=f"run_metrics_{times.run}.json")
        times.finish_run(_number(run.get("total_seconds")))
    return times


def load(project: Path, run: str = "") -> StepTimes:
    """The record of the project for a new run."""
    data = _read(Path(project) / "reports" / FILE)
    if data.get("schema") != SCHEMA or _is_scan(Path(project)):
        data = from_metrics(Path(project)).data()
    return StepTimes(project, run, data)


def _recent(value: Any, seconds: float) -> bool:
    return time.time() - _number(value) < seconds


def _running(project: Path, data: dict[str, Any]) -> set[str]:
    """Groups that are being computed now: they have no final time."""
    from samcloud.assistant import limit_wait
    from samcloud.engine.auto_dxf import STAGE_TEXT
    from samcloud.splat.meta import load_splat_status

    groups = set()
    if (stage := data.get("running")) and _recent(stage.get("seen"), 10 * HEARTBEAT_S):
        groups.add(SPLAT if stage["stage"] in ELSEWHERE else group_of(stage["stage"])[0])
    if (load_splat_status(project) or {}).get("state") == "running":
        groups.add(SPLAT)
    job_file = project / "products" / "dxf" / "job_status.json"
    job, progress = _read(job_file), _read(project / "reports" / "progress.json")
    # a crash leaves "running" behind for ever, so an old one counts only while its process works
    if job.get("action") == "run_all" and job.get("state") == "running" and (
            _recent(job_file.stat().st_mtime, 1800) or limit_wait.current(project)):
        groups.add(DXF)
    if progress.get("stage") == STAGE_TEXT:
        from samcloud.app.workflow_results import run_alive

        if _recent(progress.get("updated_at"), 1800) or run_alive(project) is not None or limit_wait.current(project):
            groups.add(DXF)
    return groups


def _splat_seconds(project: Path) -> float:
    from samcloud.splat.meta import load_splat_meta
    from samcloud.splat.settings import read_splat_settings

    try:
        shown = load_splat_meta(project) if read_splat_settings(project)["enabled"] else None
    except Exception:  # noqa: BLE001 - no or an unreadable project file
        return 0.0
    return _number((shown or {}).get("total_s"))


def summary(project: Path | str | None) -> dict[str, Any] | None:
    """What the overview and the protocol show, None before the first complete run.

    ``groups`` in the order of the work, ``running`` the groups without a final time, ``stages`` per group, ``total_seconds`` the
    sum of the groups."""
    if project is None:
        return None
    from samcloud.app.dxf_time import dxf_ifc_seconds

    project = Path(project)
    runs = _runs(project)
    if not any(run.get("status") == "Completed" for run in runs):
        return None
    data = _read(project / "reports" / FILE)
    if data.get("schema") != SCHEMA or _is_scan(project):
        data = from_metrics(project).data()
    running = _running(project, data)
    stages: dict[str, dict[str, float]] = {name: {} for name, _, _ in GROUPS} | {OTHER: {}}
    for name, entry in data["stages"].items():
        stages[group_of(name)[0]][name] = _number(entry.get("seconds"))
    if splat := _splat_seconds(project):
        stages[SPLAT] = {"Splat": splat, **stages[SPLAT]}
    else:
        stages[SPLAT] = {}
    drawings = max(sum(stages[DXF].values()), dxf_ifc_seconds(project) or 0.0)  # scans have it in both places
    order = [name for name, _, _ in GROUPS if name not in ("Export", DXF)] + ["Export", OTHER, DXF]
    values = {name: drawings if name == DXF else sum(stages[name].values()) for name in order if name not in running}
    groups = {name: seconds for name, seconds in values.items() if seconds >= 1.0}
    return {"total_seconds": sum(groups.values()), "groups": groups, "running": [name for name in order if name in running],
            "stages": {name: stages[name] for name in groups}, "runs": len({entry.get("run") for entry in data["stages"].values()})}


def _dxf_level_key(metrics: dict[str, Any]) -> str:
    if metrics.get("levels"):
        return "__combined__"
    level = metrics.get("level")
    return "__site__" if level is None else str(level)


def merge_dxf_metrics(project: Path | str, metrics: dict[str, Any], prev_metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    """Keep the last real duration of reused DXF/IFC steps and store per-level real times in step_times.json."""
    merged = dict(metrics)
    step_seconds = dict(merged.get("step_seconds") or {})
    if not step_seconds and not (prev_metrics or {}).get("level_step_seconds"):
        return merged
    project_path = Path(project)
    times_path = project_path / "reports" / FILE
    times_data = _read(times_path)
    stored_dxf = times_data.get("dxf_steps") if isinstance(times_data.get("dxf_steps"), dict) else {}
    dxf_steps: dict[str, dict[str, float]] = {
        str(lvl): {str(k): _number(v) for k, v in vals.items() if _number(v) > 0}
        for lvl, vals in stored_dxf.items()
        if isinstance(vals, dict)
    }
    prev_levels = (prev_metrics or {}).get("level_step_seconds")
    if isinstance(prev_levels, dict):
        for lvl, vals in prev_levels.items():
            if isinstance(vals, dict):
                bucket = dxf_steps.setdefault(str(lvl), {})
                for k, v in vals.items():
                    if (secs := _number(v)) > 0 and str(k) not in bucket:
                        bucket[str(k)] = secs
    if merged.get("levels"):
        if dxf_steps:
            merged["level_step_seconds"] = {lvl: vals for lvl, vals in dxf_steps.items() if vals}
        return merged
    level_key = _dxf_level_key(merged)
    prev_for_level = dict(dxf_steps.get(level_key, {}))
    if prev_metrics and prev_metrics.get("level") == merged.get("level") and not prev_metrics.get("levels"):
        for k, v in (prev_metrics.get("step_seconds") or {}).items():
            if (secs := _number(v)) > 0:
                prev_for_level[str(k)] = secs
    reused = {str(name) for name in (merged.get("reused_steps") or ())}
    fresh_sum = 0.0
    level_bucket = dxf_steps.setdefault(level_key, {})
    for name, value in list(step_seconds.items()):
        secs = _number(value)
        if secs > 0:
            fresh_sum += secs
            level_bucket[str(name)] = round(secs, 3)
        elif (str(name) in reused or str(name) in prev_for_level) and (kept := _number(prev_for_level.get(str(name)))) > 0:
            step_seconds[name] = round(kept, 3)
    merged["step_seconds"] = step_seconds
    kept_sum = sum(_number(v) for v in step_seconds.values())
    wall = _number(merged.get("total_seconds"))
    if reused or kept_sum > wall:
        effective = round(kept_sum + max(0.0, wall - fresh_sum), 3)
        if (kept_sum <= 0 and prev_metrics and prev_metrics.get("status") == "completed"
                and prev_metrics.get("level") == merged.get("level") and not prev_metrics.get("levels")):
            effective = max(effective, _number(prev_metrics.get("total_seconds")))
        if effective > wall:
            merged["total_seconds"] = effective
    non_empty = {lvl: vals for lvl, vals in dxf_steps.items() if vals}
    if non_empty:
        merged["level_step_seconds"] = non_empty
    if non_empty and times_data.get("schema") == SCHEMA:
        try:
            _write(times_path, {**times_data, "dxf_steps": non_empty})
        except OSError:
            pass
    return merged


# ---- projects from before the record ----

_COMMAND = re.compile(r"\b(feature_extractor|rig_configurator|\w+_matcher|samcloud\.colmap\.loops|\w*mapper|model_aligner|point_filtering|"
                      r"bundle_adjuster|image_undistorter|patch_match_stereo|stereo_fusion|model_converter)\b")
_STAGE = {"feature_extractor": "Feature extraction", "rig_configurator": "Configuring panorama rig", "samcloud.colmap.loops": "Image matching",
          "model_aligner": "GPS alignment", "point_filtering": "Tie point filtering", "bundle_adjuster": "Bundle adjustment",
          "image_undistorter": "Preparing dense reconstruction", "patch_match_stereo": "Dense stereo", "stereo_fusion": "Dense fusion"}
_TIME = re.compile(r"^[IWEF](\d{4})(\d\d)(\d\d) (\d\d:\d\d:\d\d\.\d+)")


def log_sections(path: Path) -> Iterator[dict[str, Any]]:
    """The COLMAP commands of a pipeline log with the time of their first and last line."""
    current: dict[str, Any] | None = None
    with path.open(encoding="utf-8", errors="replace") as file:
        for number, line in enumerate(file, 1):
            if line.startswith(">>> "):
                if current:
                    yield current
                found = _COMMAND.search(line)
                action = found[1] if found else ""
                stage = _STAGE.get(action) or ("Image matching" if action.endswith("_matcher") else "Sparse reconstruction" if action.endswith("mapper") else "")
                current = {"stage": stage, "log": path.name, "line": number, "first": None, "last": None, "failed": False, "written": False,
                           "new_cameras": action == "image_undistorter" or (action == "model_converter" and "--output_type BIN" in line)}
            elif current is None:
                continue
            elif line.startswith("Command failed with exit code"):
                current["failed"] = True
            elif match := _TIME.match(line):
                year, month, day, clock = match.groups()
                moment = datetime.fromisoformat(f"{year}-{month}-{day}T{clock}").timestamp()  # COLMAP writes local time
                current["first"], current["last"] = current["first"] or moment, moment
                current["written"] = current["written"] or "Writing output" in line
    if current:
        yield current


def _lasted(sections: list[dict[str, Any]]) -> float:
    return sum(section["last"] - section["first"] for section in sections)


def _proof(sections: list[dict[str, Any]], text: str) -> str:
    return f"{sections[0]['log']} line {', '.join(str(section['line']) for section in sections)}: {text}"


def _epoch(value: Any) -> float:
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return 0.0


def _from_logs(project: Path, times: StepTimes, logs: list[Path]) -> None:
    """Add steps the reports know nothing of, because their run crashed."""
    sections, seen = [], set()
    for path in logs:
        for section in log_sections(path):
            key = (section["stage"], section["first"], section["last"])
            if section["first"] is not None and key not in seen:
                seen.add(key)
                sections.append(section)
    sections.sort(key=lambda section: section["first"])
    runs = _runs(project)
    aligned = [run for run in runs if "Sparse reconstruction" in (run.get("stage_seconds") or {})]
    finished = max((_epoch(run.get("finished_at")) for run in runs if run.get("status") == "Completed"), default=0.0)
    began = _epoch(aligned[-1].get("started_at")) if aligned else 0.0
    sections = [section for section in sections if began <= section["first"] and (not finished or section["last"] <= finished)]

    def add(stage: str, seconds: float, evidence: str) -> None:
        times.stages[stage] = {"seconds": round(seconds, 1), "run": "logs", "evidence": evidence}

    if not aligned and not times.seconds("Sparse reconstruction"):
        start = max((index for index, section in enumerate(sections) if section["stage"] == "Feature extraction"), default=0)
        for stage in dict.fromkeys(section["stage"] for section in sections[start:]):
            done = [section for section in sections[start:] if section["stage"] == stage and not section["failed"]]
            if done and stage and group_of(stage)[0] == "Ausrichtung" and not times.seconds(stage):
                add(stage, _lasted(done), _proof(done, "first to last line"))
    cameras = [index for index, section in enumerate(sections) if section["new_cameras"]]
    if not cameras:
        return
    if not times.seconds("Preparing dense reconstruction") and sections[cameras[-1]]["stage"]:
        add("Preparing dense reconstruction", _lasted([sections[cameras[-1]]]), _proof([sections[cameras[-1]]], "first to last line"))
    dense = sections[cameras[-1] + 1:]
    stereo = [section for section in dense if section["stage"] == "Dense stereo"]
    if stereo and _lasted(stereo) > times.seconds("Dense stereo") + 60:
        add("Dense stereo", _lasted(stereo), _proof(stereo, "every start went on with the maps of the one before"))
    fusion = [section for section in dense if section["stage"] == "Dense fusion" and section["written"] and not section["failed"]]
    if fusion and not times.seconds("Dense fusion"):
        add("Dense fusion", _lasted(fusion[-1:]), _proof(fusion[-1:], "the start that wrote the cloud"))
    _tags(project, times, sections[:cameras[-1] + 1])


def _tags(project: Path, times: StepTimes, sections: list[dict[str, Any]]) -> None:
    """The search for AprilTags had no time of its own: it fills the gap between the last adjustment and the undistortion."""
    report = project / "reports" / "apriltag_report.json"
    before = [section for section in sections if section["stage"] in ("Sparse reconstruction", "Tie point filtering", "Bundle adjustment")]
    rest = times.stages.get(OTHER_ALIGNMENT)
    if times.seconds("AprilTags") or not (before and rest and report.is_file()):
        return
    start, end = before[-1]["last"], sections[-1]["first"]
    if start <= report.stat().st_mtime <= end and 1 <= end - start <= rest["seconds"]:
        times.stages["AprilTags"] = {"seconds": round(end - start, 1), "run": rest["run"], "evidence":
                                     _proof([before[-1], sections[-1]], "between the end of the first and the start of the second; apriltag_report.json was written in it")}
        times.stages[OTHER_ALIGNMENT] = {**rest, "seconds": round(rest["seconds"] - (end - start), 1)}


def _splat_masks(project: Path, others: list[Path]) -> tuple[dict[Path, dict[str, Any]], str]:
    """Files of the splat with the time of person masks it took over from an earlier one of the same photos."""
    folder = project / "products" / "splat"
    meta_file, steps_file = folder / "splat_meta.json", folder / "work" / "steps.json"
    shown, steps = _read(meta_file), _read(steps_file)
    timings = shown.get("timings_s") or {}
    if not shown.get("photos") or not timings or _number(timings.get("masks")) > 60:
        return {}, ""
    known = [(path.name, _read(path)) for path in others]
    known += [(f"steps.json {key}", value.get("meta") or {}) for key, value in steps.items() if key.startswith("done_") and isinstance(value, dict)]
    found = [(_number((data.get("timings_s") or {}).get("masks")), name) for name, data in known if data.get("photos") == shown["photos"]]
    seconds, name = max(found, default=(0.0, ""))
    if seconds <= max(60.0, _number(timings.get("masks"))):
        return {}, ""

    def corrected(data: dict[str, Any]) -> dict[str, Any]:
        fixed = {**data["timings_s"], "masks": seconds}
        return {**data, "timings_s": fixed, "total_s": round(sum(fixed.values()), 1)}

    changed = {meta_file: corrected(shown)}
    if steps:
        steps = {key: {**value, "seconds": seconds} if key == "masks" else
                 {**value, "meta": corrected(value["meta"])} if key.startswith("done_") and (value.get("meta") or {}).get("created_at") == shown.get("created_at") else value
                 for key, value in steps.items()}
        changed[steps_file] = steps
    return changed, f"splat_meta.json: its own steps; masks {seconds} s from {name} (same photos)"


def backfill(project: Path, *, splat_metas: list[Path] = (), logs: list[Path] = (), dry_run: bool = False) -> dict[str, Any]:
    """Write the record of a project from before it. Running it again changes nothing."""
    project = Path(project)
    reports = project / "reports"
    if _is_scan(project):
        return {"changed": [], "stages": from_metrics(project).stages, "splat": ""}  # a scan carries its times over itself
    old = _read(reports / FILE)
    times = StepTimes(project, data=json.loads(json.dumps(old)) if old.get("schema") == SCHEMA else from_metrics(project).data(), save=False)
    if not times.stages:
        raise SystemExit(f"No finished run in {reports}: nothing proves a time.")
    _from_logs(project, times, sorted({*reports.glob("pipeline*.log"), *map(Path, logs)}))
    level = _read(reports / "level_fill.json")
    if not times.seconds("Level fill") and _number(level.get("seconds")) and level.get("mode") == "apply":
        times.stages["Level fill"] = {"seconds": level["seconds"], "run": "logs", "evidence": "level_fill.json"}
    changed, splat = _splat_masks(project, list(splat_metas))
    if times.data() != old:
        changed[reports / FILE] = times.data()
    if changed and not dry_run:
        kept = reports / f"before_step_times_{datetime.now():%Y%m%d_%H%M%S}"
        for path in changed:
            if path.is_file():
                (kept / path.relative_to(project)).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, kept / path.relative_to(project))
        for path, data in changed.items():
            _write(path, data)
    return {"changed": [str(path) for path in changed], "stages": times.stages, "splat": splat}


def _clock(seconds: float) -> str:
    hours, rest = divmod(round(seconds), 3600)
    return f"{hours}h{rest // 60:02d}m{rest % 60:02d}s"


def main() -> None:
    parser = argparse.ArgumentParser(description="Add the real time of every step to a finished project, from its reports and logs.")
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true", help="only show what would be written")
    parser.add_argument("--splat-meta", type=Path, action="append", default=[], help="earlier splat_meta.json of the same photos, for the time of its person masks")
    parser.add_argument("--log", type=Path, action="append", default=[], help="another copy of the pipeline log")
    args = parser.parse_args()
    before = summary(args.project) or {"groups": {}, "total_seconds": 0.0}
    result = backfill(args.project, splat_metas=args.splat_meta, logs=args.log, dry_run=args.dry_run)
    after = summary(args.project) or before
    if not args.dry_run:
        for name in dict.fromkeys([*before["groups"], *after["groups"]]):
            print(f"{name:22} {_clock(before['groups'].get(name, 0)):>12} -> {_clock(after['groups'].get(name, 0)):>12}")
        print(f"{'Total':22} {_clock(before['total_seconds']):>12} -> {_clock(after['total_seconds']):>12}")
        for name in after.get("running", []):
            print(f"{name}: running now, no time yet")
    print()
    for name, entry in sorted(result["stages"].items(), key=lambda item: [group[0] for group in GROUPS].index(group_of(item[0])[0]) if group_of(item[0])[0] != OTHER else 99):
        print(f"{name:38} {entry['seconds']:>9.1f} s  {entry['evidence']}")
    if result["splat"]:
        print(result["splat"])
    print("Would change: " if args.dry_run else "Changed: ", ", ".join(result["changed"]) or "nothing")


if __name__ == "__main__":
    main()
