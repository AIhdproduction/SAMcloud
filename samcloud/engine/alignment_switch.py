# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""A new alignment is computed beside the old one and replaces it in one go.

Until the new model is valid, ``products/sparse``, ``georeference.json`` and the reports of the finished project stay as
they are; the run works in ``products/alignment_new``. :func:`publish` first writes down what is to be moved
(``ready.json``) and then moves it. When the computer stops in between, :func:`finish` completes the moves at the next start.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

from samcloud.core.outdated import mark_outdated
from samcloud.engine.processing_cache import mark_reclassified

STAGING = "alignment_new"
READY = "ready.json"
STARTED = "started"
OLD_SPARSE = "sparse_old"
# reports that describe one alignment; without a new one the old must not be read any more
REPORTS = ("control_points_report.json", "apriltag_report.json", "gravity_alignment.json", "capture_sources.json",
           "checkpoints_pre_gcp.json", "checkpoints_pre_gcp.md")


def products_of(sparse_dir: Path) -> Path:
    """The products folder a folder of sparse models belongs to, also while it is computed beside the old one."""
    parent = Path(sparse_dir).parent
    return parent.parent if parent.name == STAGING else parent


def start(products: Path) -> Path:
    """An empty working folder; what an interrupted run left there was never used."""
    staging = Path(products) / STAGING
    if staging.is_symlink():
        staging.unlink()
    elif staging.is_junction():
        staging.rmdir()  # the link, not its target
    elif staging.exists():
        shutil.rmtree(staging)
    for name in ("sparse", "reports"):
        (staging / name).mkdir(parents=True)
    (staging / STARTED).touch()
    return staging


def publish(products: Path) -> None:
    """The new model is valid: put it in the place of the old one, which is kept beside it."""
    products = Path(products)
    staging = products / STAGING
    old, new = (json.dumps(str(path))[1:-1] for path in (staging / "sparse", products / "sparse"))
    for report in (staging / "reports").glob("*.json"):  # paths of the models named in the reports
        text = report.read_text(encoding="utf-8")
        if old in text:
            report.write_text(text.replace(old, new), encoding="utf-8")
    plan = {"stamp": _stamp(), "files": [name for name, (source, _target) in _files(products).items() if source.is_file()]}
    ready = staging / READY
    temporary = ready.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(plan, file)
        file.flush()
        os.fsync(file.fileno())  # on the disk before anything is moved, also when the power fails
    os.replace(temporary, ready)
    try:
        _swap_sparse(products)
    except BaseException:
        _swap_back(products)
        raise
    finish(products)


def finish(products: Path) -> bool:
    """Complete an exchange that :func:`publish` began; every step can be repeated. False when there is none."""
    products = Path(products)
    staging = products / STAGING
    ready = staging / READY
    if not ready.is_file():
        return False
    plan = _read_plan(ready)
    if plan is None:
        if (staging / "sparse").is_dir():  # not exchanged yet: the old alignment stays
            _swap_back(products)
            return False
        plan = _plan_from_files(products)
    _swap_sparse(products)
    mark_outdated(products)
    mark_reclassified(products.parent, "realigned_at")  # the processing cache holds the old cloud and cameras
    previous = products / "sparse" / f"previous_{plan['stamp']}"
    _move(staging / OLD_SPARSE, previous)
    for name in ("sparse_pre_gcp", "sparse_txt_pre_gcp"):
        _move(products / "dense" / name, previous / "dense" / name)
    archive = products.parent / "reports" / f"previous_alignment_{plan['stamp']}"  # stays when the models are cleaned up
    for name, (source, target) in _files(products).items():
        if name in plan["files"] and not source.is_file():
            continue  # already in place
        _move(target, archive / name)
        _move(source, target)
    shutil.rmtree(staging)
    return True


def _stamp() -> str:
    return f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"


def _read_plan(ready: Path) -> dict | None:
    """None when the file is empty or damaged."""
    try:
        plan = json.loads(ready.read_text(encoding="utf-8"))
        return {"stamp": str(plan["stamp"]), "files": [str(name) for name in plan["files"]]}
    except (ValueError, KeyError, TypeError):
        return None


def _plan_from_files(products: Path) -> dict:
    """The plan when ``ready.json`` is damaged: a file in place that is younger than the start of the run is a new one."""
    started = products / STAGING / STARTED
    since = started.stat().st_mtime if started.is_file() else float("inf")
    return {"stamp": _stamp(), "files": [name for name, (source, target) in _files(products).items()
                                         if source.is_file() or (target.is_file() and target.stat().st_mtime >= since)]}


def _files(products: Path) -> dict[str, tuple[Path, Path]]:
    """Name -> (new file, its place)."""
    staging = products / STAGING
    names = {*REPORTS, *(path.name for path in (staging / "reports").glob("*") if path.is_file())}
    return {"georeference.json": (staging / "georeference.json", products / "georeference.json"),
            **{name: (staging / "reports" / name, products.parent / "reports" / name) for name in sorted(names)}}


def _swap_sparse(products: Path) -> None:
    staging = products / STAGING
    if (staging / "sparse").is_dir():
        _move(products / "sparse", staging / OLD_SPARSE)
        _move(staging / "sparse", products / "sparse")


def _swap_back(products: Path) -> None:
    """The exchange could not begin (a file is open elsewhere, the run was stopped): the old alignment stays."""
    staging = products / STAGING
    if (staging / OLD_SPARSE).is_dir() and not (products / "sparse").exists():
        _move(staging / OLD_SPARSE, products / "sparse")
    if (staging / "sparse").is_dir():
        (staging / READY).unlink(missing_ok=True)


def _move(source: Path, target: Path) -> None:
    if not source.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):  # Windows does not move what another program reads
        try:
            os.replace(source, target)
            return
        except PermissionError as error:
            if attempt == 4:
                sys.exit(f"{source} ist in einem anderen Programm geöffnet. Bitte dort schliessen und die Verarbeitung neu starten.\n"
                         f"{source} is open in another program. Please close it there and start the processing again. ({error})")
            time.sleep(1.0)
