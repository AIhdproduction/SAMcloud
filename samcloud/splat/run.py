# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Make the splat of a project: ``python -m samcloud.splat.run --project DIR [--quality fine|compact|rooms]``.

``--start-views`` only finds the floor and the start views of the finished splat again and writes them into
``splat_meta.json``. ``--keep-current`` (the pipeline) does only that when the splat still belongs to the cameras, the photos
and the dense cloud: classes and filters that changed since do not cost another training.

Finished steps are kept in ``products/splat/work`` and not repeated, so a stopped run goes on where it was. After a
successful run the large intermediate files are removed (cleanup.py). With ``--keep-current``, an unavailable trainer
or GPU skips the step successfully. Everything outside ``products/splat`` is only read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from scipy.spatial import cKDTree

from samcloud.assistant.history import _try_lock, _unlock
from samcloud.splat import areas, cleanup, depth_points, export, finished_cloud, meta, plan, scene, source, trainer, views
from samcloud.splat.licence import licence_status
from samcloud.splat.settings import QUALITIES, read_splat_settings, start_cloud
from samcloud.splat.source import SplatError

RECIPE = 1  # raise when a change of the recipe should make finished steps run again
GSPLAT_RECIPE = 1  # the same for the trainer gsplat alone


class Run:
    """Finished steps with their duration, and the progress of the running one."""

    def __init__(self, project_dir: Path) -> None:
        self.project_dir = project_dir
        self.work = meta.splat_directory(project_dir) / "work"
        self.record = meta.read_json(self.work / "steps.json") or {}
        self.started_at, self.signature = meta.now(), ""
        self.weights: dict[str, float] = {}
        self.current, self.key, self.done, self._written = "prepare", "", 0.0, 0.0
        self.timings: dict[str, float] = {}

    def report(self, fraction: float = 0.0, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._written < 1.0:
            return
        self._written = now
        total = sum(self.weights.values()) or 1.0
        overall = (self.done + self.weights.get(self.key, 0.0) * min(1.0, fraction)) / total
        meta.write_status(self.project_dir, "running", self.current, overall, started_at=self.started_at)
        print(f"[splat] {self.current} {round(1000 * overall)}/1000", flush=True)  # read by the pipeline

    def step(self, name: str, outputs: list[Path], work: Callable[[Callable[[float], None]], Any], *, part: str = "",
             goes_on: bool = False, **settings: Any) -> Any:
        """Run ``work(progress)`` unless it finished before with the same settings and the same steps before it.

        ``part`` keeps the results of a step apart per quality, so that changing the quality back repeats nothing.
        ``goes_on``: the work uses files an earlier attempt made, so the time of that attempt counts too."""
        self.signature = hashlib.sha256(json.dumps([self.signature, name, settings], sort_keys=True).encode()).hexdigest()[:16]
        key = f"{name}_{part}" if part else name
        old = self.record.get(key)
        self.current, self.key = name, key
        self.report(force=True)
        if not (old and old["signature"] == self.signature and all(path.exists() for path in outputs)):
            started, before = time.perf_counter(), old["seconds"] if old and goes_on else 0.0
            noted = started

            def note(signature: str, result: Any = None) -> None:
                self.record[key] = {"signature": signature, "seconds": round(before + time.perf_counter() - started, 1), "result": result}
                meta.write_json(self.work / "steps.json", self.record)

            def progress(fraction: float = 0.0) -> None:
                nonlocal noted
                if name == "masks" and time.perf_counter() - noted > 30:  # its files outlive a stopped run
                    noted = time.perf_counter()
                    note("unfinished")
                self.report(fraction)

            result = work(progress)
            note(self.signature, result)
        self.done += self.weights.get(key, 0.0)
        self.timings[name] = round(self.timings.get(name, 0.0) + self.record[key]["seconds"], 1)
        return self.record[key]["result"]


def _versions(kind: str) -> list[Any]:
    """Part of every signature. PERF-GS came first and has none, so results from before the choice stay valid."""
    return ["gsplat", GSPLAT_RECIPE] if kind == "gsplat" else []


def _sizes(run: Run, facts: dict[str, Any], quality: str, kind: str) -> dict[str, Any]:
    """The sizes of a stopped run if they still fit the card (finished steps stay valid), otherwise new ones."""
    free, ram = plan.free_memory_gb(), psutil.virtual_memory().available / 2**30
    path = run.work / f"plan_{quality}.json"
    key = [RECIPE, facts["signature"], facts["units_per_metre"], *_versions(kind)]
    stored = meta.read_json(path)
    if stored and stored["key"] == key and plan.capacity(free, kind) >= stored["largest"]:
        return {name: plan.Size(**value) if isinstance(value, dict) else value for name, value in stored["sizes"].items()}
    sizes = plan.size_for(facts, quality, free, ram, kind)
    main = sizes[quality]
    largest = min(plan.capacity(free, kind), main.splats if quality != "rooms" else round(1.33 * main.splats / sizes["pieces"]))
    meta.write_json(path, {"key": key, "largest": largest,
                           "sizes": {name: asdict(value) if isinstance(value, plan.Size) else value for name, value in sizes.items()}})
    return sizes


def _photo_folder(project_dir: Path, project: dict[str, Any], cameras: source.Cameras, work: Path, dense: list[Any],
                  identity: list[str]) -> Path:
    """The undistorted photos of exactly this ``identity``. The copies of the dense step only count when there is nothing
    else: a photo replaced since (a person made unrecognisable) would come back with them, whatever the file times say."""
    if identity[0] == "dense":
        return source.dense_copies(project_dir, cameras)
    originals = source.source_folder(project_dir, project)
    if source.needs_no_undistortion(project_dir, originals, cameras):
        return originals
    own, note, made_from = work / "undistorted" / "images", work / "undistorted" / "source.json", [dense, identity]
    if (meta.read_json(note) or {}).get("source") != made_from or not source.fits(own, cameras):
        cleanup.clear_undistorted(project_dir)  # with the note: a stopped COLMAP must not leave a mix of old and new photos
        _undistort(project_dir, project, cameras, work)
        if not source.fits(own, cameras):
            raise SplatError("splat.error.no_photos", "The undistorted photos do not fit the dense model")
        meta.write_json(note, {"source": made_from})
    return own


def _undistort(project_dir: Path, project: dict[str, Any], cameras: source.Cameras, work: Path) -> None:
    """The project no longer has its undistorted photos: make them again from the photos and the aligned cameras."""
    from samcloud.core.sparse_model import resolve_sparse_model
    from samcloud.engine.pipeline import find_colmap_exe

    products = project_dir / "products"
    sparse, images = resolve_sparse_model(products / "sparse"), source.source_folder(project_dir, project)
    if sparse is None or images is None or not images.is_dir():
        raise SplatError("splat.error.no_photos", "The project no longer has its photos")
    command = [find_colmap_exe(None), "image_undistorter", "--image_path", str(images), "--input_path", str(sparse),
               "--output_path", str(work / "undistorted"), "--output_type", "COLMAP",
               "--max_image_size", str(max(max(camera[:2]) for camera in cameras.table.values()))]
    if (products / "image_list.txt").is_file():
        command += ["--image_list_path", str(products / "image_list.txt")]
    (work / "undistorted").mkdir(parents=True, exist_ok=True)
    result = subprocess.run(command, capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        raise SplatError("splat.error.no_photos", f"Undistorting the photos failed: {result.stderr[-400:]}")
    made = source.read_cameras(work / "undistorted" / "sparse").table
    if made.keys() != cameras.table.keys() or not all(np.allclose(made[k], cameras.table[k], rtol=1e-4, atol=1e-2) for k in made):
        raise SplatError("splat.error.no_photos", "The photos or cameras changed since the dense cloud was made")


def _worker_job(run: Run, kind: str, job: dict[str, Any], progress: Callable[[float], None], program: str) -> dict[str, Any]:
    path = run.work / f"{kind}.json"
    job["out"] = str(run.work / f"{kind}_result.json")
    meta.write_json(path, job)

    def line(text: str) -> None:
        if text.startswith("photo "):
            done, total = text.split()[1].split("/")
            progress(int(done) / int(total))

    trainer.run_worker([kind, str(path)], run.work / "logs" / f"{kind}.log", cwd=run.work, on_line=line, trainer=program)
    return json.loads(Path(job["out"]).read_text(encoding="utf-8"))


def _render_size(photos: scene.Photos, longest: int) -> list[int]:
    width, height = photos.camera(0)[:2]
    scale = min(1.0, longest / max(width, height))
    return [max(16, round(width * scale)), max(16, round(height * scale))]


def _look(position: list[float], look_at: list[float]) -> list[list[float]]:
    """Camera-from-world pose of a level camera."""
    eye = np.array(position)
    forward = np.array(look_at) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    return np.c_[rotation, -rotation @ eye].tolist()


def _score(run: Run, photos: scene.Photos, ply: Path, about: dict[str, Any], quality: str, progress: Callable[[float], None],
           kind: str) -> dict[str, Any]:
    """Held-out photos against the splat, and pictures from the start views."""
    size = _render_size(photos, 616)
    jobs = [{**photos.job(i, photos.original(i)), "label": str(photos.label(i))} for i in photos.held_out]
    focal = 0.55 * size[0]
    for n, view in enumerate(about["start_views"], 1):
        jobs.append({"index": f"view_{n}", "pose": _look(view["position"], view["look_at"]),
                     "camera": [*size, focal, focal, size[0] / 2, size[1] / 2]})
    found = _worker_job(run, "score", {"ply": str(ply), "size": size, "photos": jobs,
                                       "pictures": str(run.work / f"pictures_{quality}")}, progress, kind)
    rows = [row for row in found.values() if row]

    def mean(name: str, value: str, even: bool = False) -> float | None:
        values = [part[name][value] for part in (row["even"] if even else row for row in rows) if name in part]
        return round(float(np.mean(values)), 4) if values else None

    if not rows:
        return {}
    return {"photos_total": len(photos.items), "photos_held_out": len(rows),
            "psnr": mean("no_persons", "psnr"), "ssim": mean("no_persons", "ssim"),
            "psnr_all_pixels": mean("all", "psnr"), "ssim_all_pixels": mean("all", "ssim"),
            "psnr_no_sky": mean("no_persons_no_sky", "psnr"), "ssim_no_sky": mean("no_persons_no_sky", "ssim"),
            "psnr_exposure_matched": mean("no_persons", "psnr", True)}


def _train_pieces(run: Run, photos: scene.Photos, even: Path, start: Path, coarse: Path, whole: plan.Size, pieces: int, unit: float,
                  kind: str) -> Path:
    """One training per room or area, joined at their borders, then a short common one if the card holds it all."""
    with np.load(start) as stored:
        xyz, rgb, shell_from = stored["xyz"], stored["rgb"], int(stored["shell_from"])
    with np.load(coarse) as stored:
        backdrop, backdrop_rgb = stored["xyz"], stored["rgb"]
    limit = plan.capacity(plan.free_memory_gb(), kind)
    rooms = areas.rooms_from_plan(run.project_dir, photos.cameras.centres)
    sample = xyz[:shell_from][:: max(1, shell_from // 200_000)]
    if rooms:
        rooms = areas.merge_small(rooms, sample, limit=0.75 * limit, scale=shell_from / len(sample))
    counts = np.bincount(areas.owner_of(sample, rooms), minlength=len(rooms)) * shell_from / len(sample) if rooms else np.array([np.inf])
    if counts.max() > limit:  # no plan, or a room that is too large itself
        rooms = areas.balanced_areas(sample, pieces)
    probe = backdrop[np.random.default_rng(0).permutation(len(backdrop))[:40_000]]
    visible = scene.visibility(photos, photos.train, probe, unit)
    owner = areas.owner_of(probe, rooms)
    weight = run.weights.pop("train") / len(rooms)
    outputs = []
    run.weights.update({f"train_{n + 1}": weight for n in range(len(rooms))})
    for n in range(len(rooms)):

        def train(progress: Callable[[float], None], n: int = n) -> dict[str, Any]:
            inside = areas.training_points(xyz, rooms, n, areas.MARGIN_M * unit)
            far = ~areas.training_points(backdrop, rooms, n, areas.MARGIN_M * unit)
            path = run.work / f"start_{n + 1}.npz"
            points, colours = np.concatenate([xyz[inside], backdrop[far]]), np.concatenate([rgb[inside], backdrop_rgb[far]])
            if len(points) > limit:
                kept = np.random.default_rng(0).permutation(len(points))[:limit]
                points, colours = points[kept], colours[kept]
            scene.save_points(path, points, colours, int(inside.sum()))
            chosen = [photos.train[k] for k in np.flatnonzero(areas.choose_photos(visible, owner == n))]
            if not chosen:
                raise SplatError("splat.error.no_points", f"No photo shows area {n + 1}")
            folder = photos.write_scene(run.work / f"area_{n + 1}", chosen, even=True)
            steps = plan.steps_for("piece", len(chosen))
            _, figures = trainer.train(folder, path, f"area_{n + 1}", cwd=run.work, steps=steps, splats=len(points),
                                       downsample=whole.downsample, free_gb=plan.free_memory_gb(), on_progress=progress, trainer=kind)
            return {**figures, "splats": len(points), "steps": steps, "photos": len(chosen)}

        output = run.work / "outputs" / "train" / f"area_{n + 1}" / "output.ply"
        run.step(f"train_{n + 1}", [output], train, ring=np.round(rooms[n].ring, 4).tolist(), low=str(rooms[n].low))
        outputs.append(output)
    merged = run.work / "merged.ply"
    kept = run.step("merge", [merged], lambda progress: areas.merge_pieces(outputs, rooms, merged))
    if sum(kept) > plan.capacity(plan.free_memory_gb(), kind):
        return merged

    def joint(progress: Callable[[float], None]) -> dict[str, Any]:
        steps = plan.steps_for("joint", len(photos.train))
        return trainer.train(even, merged, "joint", cwd=run.work, steps=steps, splats=sum(kept), downsample=whole.downsample,
                             free_gb=plan.free_memory_gb(), on_progress=progress, fine_tune=True, trainer=kind)[1]

    output = run.work / "outputs" / "train" / "joint" / "output.ply"
    run.step("joint", [output], joint)
    return output


def _inputs(project_dir: Path, facts: dict[str, Any], cameras: source.Cameras, quality: str, kind: str, finished: list[Any]) -> str:
    """What a finished result depends on; ``rooms`` also on the rooms of the plan, which can appear later. ``finished``
    is empty for a start from the dense cloud, so those results stay valid."""
    rooms = areas.rooms_from_plan(project_dir, cameras.centres) if quality == "rooms" else []
    return json.dumps([RECIPE, facts["signature"], facts["units_per_metre"], facts["indoor"],
                       [[np.round(room.ring, 4).tolist(), str(room.low)] for room in rooms], *_versions(kind), *finished])


def _photo_identity(run: Run, project: dict[str, Any], cameras: source.Cameras) -> list[str] | None:
    """Kind (``source`` or ``dense``) and content of the photos a run trains on now; None when there are none to trust."""
    folder, seen = source.source_folder(run.project_dir, project), run.work / "photos.json"
    kind, names = "source", [photo.name for photo in cameras.photos]
    if folder is None or not source.holds(folder, cameras):
        shown = meta.load_splat_meta(run.project_dir) or {}
        results = [shown, *(value["meta"] for key, value in run.record.items() if key.startswith("done_"))]
        if (folder is not None and (folder.is_dir() or str(folder) in (meta.read_json(seen) or {}))) or any(
                (result.get("photos") or [""])[0] == "source" for result in results):
            return None  # the real photos are known but not all there: the copies could show an older version
        kind, folder = "dense", source.dense_copies(run.project_dir, cameras)
        if folder is None:
            return None
    identity = [kind, scene.identity_of(names, scene.photo_digests(folder, names))]
    if kind == "source":
        meta.write_json(seen, {str(folder): identity[1]})
    return identity


def _joins(old: dict[str, Any] | None, signature: Any, identity: list[str] | None, kind: str) -> bool:
    """True when the files of an earlier result may stay next to new ones: same photos, cameras and trainer (licence)."""
    return bool(old) and old.get("source") == signature and old.get("photos") == identity and meta.trainer_of(old) == kind


def _finished(run: Run, inputs: str, identity: list[str] | None, signature: Any, quality: str,
              kind: str) -> dict[str, Any] | None:
    """The meta data of this quality if it was made from the same inputs and its browser file is still there."""
    done, folder = run.record.get(f"done_{quality}"), meta.splat_directory(run.project_dir)
    if not done or done["inputs"] != inputs or identity is None or done["meta"].get("photos") != identity:
        return None
    old = meta.load_splat_meta(run.project_dir)
    files = {**done["meta"]["files"], **(old["files"] if _joins(old, signature, identity, kind) else {})}
    files = {name: entry for name, entry in files.items()
             if (folder / entry["path"]).is_file() and (folder / entry["path"]).stat().st_size == entry["bytes"]}
    # new start views and floors of the same result, see renew_start_views
    renewed = old if old and old.get("created_at") == done["meta"].get("created_at") else {}
    return {**done["meta"], "files": files, **{key: renewed[key] for key in PLACES if key in renewed}} if quality in files else None


def _keep_current(run: Run, project: dict[str, Any], quality: str, kind: str) -> dict[str, Any] | None:
    """The splat of the project, with floor and start views of the new classes, unless its cameras, photos, dense cloud,
    quality or trainer are other ones now."""
    shown = meta.load_splat_meta(run.project_dir)
    if shown is None or shown["outdated_reason"] or quality not in shown["files"] or meta.trainer_of(shown) != kind:
        return None
    try:
        cameras = source.read_cameras(source.dense_model(run.project_dir))
        cloud = plan.dense_checksum(run.project_dir)
        identity = _photo_identity(run, project, cameras)
    except SplatError:
        return shown  # removed to save space: nothing speaks against it
    made_from = shown.get("dense_cloud") or _recorded_cloud(run, shown)
    if (cloud and made_from and cloud != made_from) or (identity and shown.get("photos") and shown["photos"] != identity):
        return None
    try:
        _renew_places(run.project_dir, shown, cameras)
    except (SplatError, OSError, ValueError) as error:
        print(f"WARNING: The splat keeps its old eye level and start views: {error}", flush=True)
    meta.write_status(run.project_dir, "done", "publish", 1.0, started_at=run.started_at, message_key="splat.status.done")
    return shown


def _recorded_cloud(run: Run, shown: dict[str, Any]) -> list[int] | None:
    """Checksum of the dense cloud of a splat made before ``splat_meta.json`` held it."""
    for value in (value for key, value in run.record.items() if key.startswith("done_")):
        if value["meta"].get("created_at") == shown.get("created_at"):
            try:
                return json.loads(value["inputs"])[1][2][0]
            except (ValueError, IndexError, KeyError, TypeError):
                return None
    return None


def _finish(run: Run, project: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    meta.write_json(meta.splat_directory(run.project_dir) / "splat_meta.json", data)
    if meta.load_splat_meta(run.project_dir) is None:
        raise SplatError("splat.error.failed", "The written splat_meta.json is not valid")
    try:
        freed = cleanup.clean_work(run.project_dir, project)
        print(f"Splat: {freed / 1e6:.0f} MB of intermediate files removed", flush=True)
    except (OSError, ValueError) as error:  # the result is complete; the next run tries again
        print(f"WARNING: Splat intermediate files were not removed: {error}", flush=True)
    meta.write_status(run.project_dir, "done", "publish", 1.0, started_at=run.started_at, message_key="splat.status.done")
    return data


def make_splat(project_dir: Path, quality: str, *, keep_current: bool = False, mirror_masks: Path | None = None) -> dict[str, Any]:
    """All steps; returns the written meta data. Raises :class:`SplatError` with a message key.

    ``mirror_masks``: folder of the classification, by default the one in the project or its processing cache."""
    run = Run(project_dir)
    run.report(force=True)
    project = source.load_project(project_dir)
    kind = read_splat_settings(project_dir)["trainer"]
    if keep_current and (kept := _keep_current(run, project, quality, kind)) is not None:
        print("Splat: the finished one still fits; computed again only on request in the app.", flush=True)
        return kept
    available = trainer.availability(kind)
    if not available["ok"]:
        key = str(available["reason_key"])
        reason = "No compatible NVIDIA graphics card was found." if key == "splat.trainer.no_gpu" else (
            f"No compatible {kind} installation was found in {available['path']}.")
        raise SplatError(key, reason)
    cameras = source.read_cameras(source.dense_model(project_dir))
    identity = _photo_identity(run, project, cameras)
    own = source.own_depth(project_dir, kind)
    refined = start_cloud(project) == "finished"
    fallback = finished_cloud.unavailable(project_dir, own) if refined else None
    if fallback:
        print(f"WARNING: The splat starts from the dense cloud, not from the filtered one: {fallback}.", flush=True)
        refined = False
    finished_from = ["finished", plan.checksum(source.classified_file(project_dir))] if refined else []
    if refined and source.depth_points_file(project_dir) is None:
        print("The project has no depth points; only the dense cloud adds what the filtered cloud lacks.", flush=True)
    indoor, count, made_photos = source.is_indoor(project), len(cameras.photos), []

    def the_photos() -> scene.Photos:
        if identity is None:
            raise SplatError("splat.error.no_photos", "The photos of the project are not there; is their disk connected?")
        if not made_photos:
            folder = _photo_folder(project_dir, project, cameras, run.work, meta.current_source(project_dir), identity)
            made_photos.append(scene.Photos(cameras, folder, run.work, indoor))
        return made_photos[0]

    drawn: list[bool] = []

    def find_persons(photos: scene.Photos) -> None:
        if kind == "gsplat" and not drawn:  # before the hours of the first step, not after them
            trainer.check_drawing(run.work / "logs" / "check.log", cwd=run.work)
            drawn.append(True)
        labels = [photos.label(i) for i in range(count)]
        run.step("masks", labels, lambda progress: scene.label_photos(photos, indoor, progress), goes_on=any(path.is_file() for path in labels), indoor=indoor)

    def stereo_points() -> np.ndarray:
        xyz = source.read_stereo_points(project_dir, cameras)
        return xyz[plan.within_scene(xyz)]

    def own_points(stereo: Callable[[], np.ndarray], unit: float) -> Path | None:
        """File with depth points of a model that allows commercial use, instead of those of the project."""
        photos, path = the_photos(), run.work / "depth.npz"
        # The first steps of such a run: their signature must not depend on the survey, which needs these points.
        before, run.signature = run.signature, json.dumps([RECIPE, *_versions(kind), meta.current_source(project_dir), unit, photos.identity])
        find_persons(photos)

        def make(progress: Callable[[float], None]) -> dict[str, int]:
            xyz = depth_points.depth_points(photos, stereo(), unit, plan.SPACING_M, progress)
            with path.open("wb") as file:
                np.savez(file, xyz=xyz)
            return {"points": len(xyz)}

        if reason := depth_points.available():
            print(f"WARNING: The splat starts from the stereo points alone: {reason}", flush=True)
        else:
            run.step("depth", [path], make, version=plan.OWN_DEPTH)
        run.signature = before
        return None if reason else path

    def with_own_points(stereo: np.ndarray, path: Path | None) -> np.ndarray:
        if path is None:
            return stereo
        with np.load(path) as stored:
            return np.concatenate([stereo, stored["xyz"]])

    masks = sum(plan.mask_seconds(*cameras.table[photo.camera_id][:2]) for photo in cameras.photos)
    run.weights = {"masks": masks, "depth": 60 + 0.25 * count, "later": 1.5 * count}  # until the sizes are known
    facts = plan.survey(project_dir, (lambda xyz, unit: with_own_points(xyz, own_points(lambda: xyz, unit))) if own else None)
    inputs = _inputs(project_dir, facts, cameras, quality, kind, finished_from)
    shown = meta.load_splat_meta(project_dir)
    known = (shown or {}).get("photos")
    if known and identity and known[0] == identity[0] and known != identity:  # it still shows what was replaced
        meta.write_json(meta.splat_directory(project_dir) / "splat_meta.json", {**shown, "photos_changed": True})
    finished = _finished(run, inputs, identity, facts["source"], quality, kind)
    if finished is not None:
        return _finish(run, project, finished)
    photos = the_photos()
    if refined:
        folders = (project_dir / name / "dense" / "sam_mirror" for name in ("products", "processing_cache"))
        if masks_there := next((folder for folder in (mirror_masks, *folders) if folder and folder.is_dir()), None):
            scene.keep_mirrors(photos, masks_there)
    sizes = _sizes(run, facts, quality, kind)
    unit, compact = facts["units_per_metre"], sizes["compact"]
    pixels = facts["width"] * facts["height"]
    small = plan.training_seconds(compact.splats, pixels / compact.downsample**2, compact.steps, kind)
    run.done, run.timings = 0.0, {}
    run.weights = {"depth": 60 + 0.25 * count} if own else {}
    run.weights |= {"masks": masks, "points": 60 + 0.05 * count, "reference": small, "exposure": 20 + 0.06 * count,
                   "start_points": 15 + 0.03 * count, "compact": small, f"evaluate_{quality}": 30 + 0.03 * count, f"publish_{quality}": 40}
    if quality != "compact":
        whole = sizes[quality]
        run.weights[f"start_points_{quality}"] = 30 + 0.05 * count
        run.weights["train"] = plan.training_seconds(whole.splats, pixels / whole.downsample**2, whole.steps, kind)

    if np.abs(cameras.centres).max() > 1000:
        raise SplatError("splat.error.too_large", "The coordinates are too large; the project needs a local origin")
    run.signature = json.dumps([RECIPE, facts["signature"], unit, photos.identity, *_versions(kind), *finished_from])

    clouds: list[tuple] = []  # read once, and only if a step needs it

    def cloud() -> tuple[np.ndarray, np.ndarray]:
        if not clouds:
            if refined:
                with np.load(finished_path) as stored:
                    xyz = stored["xyz"]
            elif own:
                xyz = with_own_points(stereo_points(), own_path)
            else:
                xyz = source.read_dense_points(project_dir)
                xyz = xyz[plan.within_scene(xyz)]
            clouds.append((xyz, cKDTree(cameras.centres).query(xyz, workers=-1)[0]))
        return clouds[0]

    own_path = own_points(stereo_points, unit) if own else None
    if not own:
        find_persons(photos)
    finished_path = run.work / "finished.npz"

    def finish_cloud(progress: Callable[[float], None]) -> dict[str, Any]:
        xyz, report = finished_cloud.finished_cloud(project_dir, photos, unit, progress)
        with finished_path.open("wb") as file:
            np.savez(file, xyz=xyz)
        return report

    if refined:
        run.weights["finished"] = 15 + 0.03 * count
        run.step("finished", [finished_path], finish_cloud)
    base_path, coarse = run.work / "base.npz", run.work / "start_reference.npz"
    away = np.linalg.norm(cameras.points - np.median(cameras.centres, axis=0), axis=1)
    # background shell: far enough that it does not shift while walking; the browser format ends at 2048
    radius = min(1500.0, max(100.0 * unit, 4 * float(np.percentile(away, 95)) if len(away) else 0.0))
    ties = cameras.points[away < 0.8 * radius].astype(np.float32)  # far things the dense cloud lacks

    def points(progress: Callable[[float], None]) -> dict[str, int]:
        xyz = np.concatenate([scene.base_points(*cloud(), facts["focal"], compact.spacing), ties])
        judged = xyz
        if refined:  # whole surfaces: a picture of a person on a wall is told by the points around it
            dense = source.read_xyz(source.cloud_file(project_dir))
            dense = dense[plan.within_scene(dense)]
            near = cKDTree(cameras.centres).query(dense, workers=-1)[0]
            judged = np.concatenate([scene.base_points(dense, near, facts["focal"], compact.spacing), ties])
        with_persons = scene.write_masks(photos, judged, unit, lambda p: progress(0.4 * p))
        filled = np.empty((0, 3), np.float32)
        if not indoor:
            xyz = xyz[scene.drop_sky_fringe(photos, xyz, unit, lambda p: progress(0.4 + 0.1 * p))]
            filled = scene.fill_holes(photos, xyz, unit, 0.2 * radius, 1.5 * compact.spacing, lambda p: progress(0.5 + 0.2 * p))
        with base_path.open("wb") as file:
            np.savez(file, base=xyz, filled=filled)
        made = scene.start_points(photos, xyz, filled, coarse, unit=unit, indoor=indoor, radius=radius, even=False,
                                  limit=max(compact.splats, 500_000), progress=lambda p: progress(0.7 + 0.3 * p))
        return {**made, "photos_with_persons": with_persons}

    made = run.step("points", [base_path, coarse, photos.mask(count - 1)], points, spacing=compact.spacing, limit=compact.splats)
    plain, even = run.work / "scene_plain", run.work / "scene"

    def reference(progress: Callable[[float], None]) -> dict[str, Any]:
        photos.write_scene(plain, photos.train, even=False)
        return trainer.train(plain, coarse, "reference", cwd=run.work, steps=compact.steps, splats=max(compact.splats, 500_000),
                             downsample=compact.downsample, free_gb=plan.free_memory_gb(), on_progress=progress, exposure=True, trainer=kind)[1]

    trained = run.work / "outputs" / "train"
    run.step("reference", [trained / "reference" / "output.ply"], reference, steps=compact.steps, downsample=compact.downsample)

    def exposure(progress: Callable[[float], None]) -> dict[str, float]:
        gains = _worker_job(run, "gains", {"ply": str(trained / "reference" / "output.ply"), "size": _render_size(photos, 308),
                                           "photos": [photos.job(i, photos.original(i)) for i in photos.train]},
                            lambda p: progress(0.4 * p), kind)
        scene.write_even_photos(photos, gains, lambda p: progress(0.4 + 0.6 * p))
        spread = np.percentile(list(gains.values()), [5, 95])
        return {"gain_p5": round(float(spread[0]), 3), "gain_p95": round(float(spread[1]), 3)}

    run.step("exposure", [photos.even_photo(photos.train[-1])], exposure)

    compact_start, start = run.work / "start_compact.npz", run.work / f"start_{quality}.npz"
    main = sizes[quality]

    def coloured_compact(progress: Callable[[float], None]) -> dict[str, int]:
        with np.load(base_path) as stored:
            return scene.start_points(photos, stored["base"], stored["filled"], compact_start, unit=unit, indoor=indoor, radius=radius,
                                      even=True, limit=max(compact.splats, 500_000), progress=progress)

    def coloured(progress: Callable[[float], None]) -> dict[str, int]:
        with np.load(base_path) as stored:
            filled = stored["filled"]
        fine = np.concatenate([scene.base_points(*cloud(), facts["focal"], main.spacing), ties])
        if not indoor:
            fine = fine[scene.drop_sky_fringe(photos, fine, unit, lambda p: progress(0.4 * p))]
        return scene.start_points(photos, fine, filled, start, unit=unit, indoor=indoor, radius=radius, even=True,
                                  limit=main.splats, progress=lambda p: progress(0.4 + 0.6 * p))

    def train_whole(name: str, step: str, points_file: Path, size: plan.Size) -> Path:
        def train(progress: Callable[[float], None]) -> dict[str, Any]:
            photos.write_scene(even, photos.train, even=True)
            with np.load(points_file) as stored:
                splats = len(stored["xyz"])
            return trainer.train(even, points_file, name, cwd=run.work, steps=size.steps, splats=splats, downsample=size.downsample,
                                 free_gb=plan.free_memory_gb(), on_progress=progress, trainer=kind)[1]

        output = trained / name / "output.ply"
        run.step(step, [output], train, size=asdict(size))
        return output

    counts = {"compact": run.step("start_points", [compact_start], coloured_compact, size=asdict(compact))}
    results = {"compact": train_whole("compact", "compact", compact_start, compact)}
    if quality != "compact":
        counts[quality] = run.step("start_points", [start], coloured, part=quality, size=asdict(main))
        clouds.clear()
    if quality == "fine":
        results["fine"] = train_whole("fine", "train", start, main)
    elif quality == "rooms":
        results["rooms"] = _train_pieces(run, photos, even, start, compact_start, main, sizes["pieces"], unit, kind)

    folder, about = meta.splat_directory(project_dir), {}

    def describe() -> dict[str, Any]:
        if not about:
            about.update(views.describe(cameras.centres, np.array([photo.forward for photo in cameras.photos]),
                                        cloud()[0] if own else source.read_xyz(source.viewer_cloud_file(project_dir)), unit=unit, indoor=indoor,
                                        splat=export.load(results[quality]), **_floor(project_dir, own)))
        return about

    metrics = run.step("evaluate", [], lambda progress: _score(run, photos, results[quality], describe(), quality, progress, kind), part=quality)

    def publish(progress: Callable[[float], None]) -> dict[str, Any]:
        files = {}
        old = meta.load_splat_meta(project_dir)
        if _joins(old, facts["source"], identity, kind):  # another quality made from the same photos stays
            files = {name: entry for name, entry in old["files"].items() if name not in results}
        for n, (name, ply) in enumerate(results.items(), 1):
            files[name] = {"path": f"web/{name}.spz", **export.write_spz(ply, folder / "web" / f"{name}.spz")}
            progress(n / len(results))
        return files

    files = run.step("publish", [folder / "web" / f"{name}.spz" for name in results], publish, part=quality)
    notes = ["Picture-like view, not survey data.",
             f"Trained on {len(photos.train)} of {count} photos; the others were kept back to measure the quality."]
    if kind == "perf_gs":
        notes.append("Trained with PERF-GS; parts of it are for non-commercial use only.")
    if own:
        notes.append(f"Start points from COLMAP{' and MoGe-2' if own_path else ' alone, MoGe-2 is not installed'}; "
                     "the depth points of the project were not used (their model forbids commercial use).")
    if refined:
        notes.append("Started from the classified and filtered cloud.")
    elif fallback:
        notes.append(f"Started from the dense cloud: {fallback}.")
    if made["photos_with_persons"]:
        notes.append(f"Persons and pets were left out in {made['photos_with_persons']} photos.")
    data = {"schema": meta.SCHEMA, "quality": quality, "created_at": meta.now(), "environment": "indoor" if indoor else "outdoor",
            "files": files, "default_file": quality, "up": [0, 0, 1], "coordinates": "same local frame as the point cloud viewer",
            **describe(), "timings_s": run.timings, "total_s": round(sum(run.timings.values()), 1), "metrics": metrics,
            "trainer": dict(zip(("name", "version"), trainer.VERSIONS[kind])), "licence": licence_status(project_dir, kind, own_path is not None), "notes": notes, "source": facts["source"], "photos": identity,
            "size": {name: asdict(sizes[name]) for name in results}, "start_points": counts,
            "start_cloud": "finished" if refined else "dense", "dense_cloud": plan.dense_checksum(project_dir)}
    if not indoor:
        data["background_radius"] = round(radius, 3)
    # results of other photos are gone from web/ or will be replaced
    run.record = {key: value for key, value in run.record.items()
                  if not key.startswith("done_") or (value["meta"]["source"] == facts["source"] and value["meta"].get("photos") == identity)}
    run.record[f"done_{quality}"] = {"inputs": inputs, "meta": data}
    meta.write_json(run.work / "steps.json", run.record)
    return _finish(run, project, data)


PLACES = ("start_views", "floors", "ground")  # what a visitor stands on and starts from


def _floor(project_dir: Path, own: bool) -> dict[str, np.ndarray]:
    """What the classification knows of the floor, for views.describe."""
    found = source.read_floor(project_dir, own)
    return {} if found is None else {"floor": found[0], "stairs": found[1]}


def _renew_places(project_dir: Path, shown: dict[str, Any], cameras: source.Cameras) -> list[dict[str, Any]]:
    folder, own = meta.splat_directory(project_dir), source.own_depth(project_dir, meta.trainer_of(shown))
    cloud = source.read_stereo_points(project_dir, cameras) if own else source.read_xyz(source.viewer_cloud_file(project_dir))
    about = views.describe(cameras.centres, np.array([photo.forward for photo in cameras.photos]), cloud,
                           unit=float(shown.get("units_per_metre") or 1.0), indoor=shown["environment"] == "indoor",
                           splat=export.load(folder / shown["files"][shown["default_file"]]["path"]), **_floor(project_dir, own))
    path = folder / "splat_meta.json"
    meta.write_json(path, {**(meta.read_json(path) or {}), **{key: about[key] for key in PLACES}})
    return about["start_views"]


def renew_start_views(project_dir: Path | str) -> int:
    """Find the floor and the start views of the finished splat again, without a training; changes only PLACES in
    splat_meta.json."""
    project_dir = Path(project_dir).resolve()
    shown = meta.load_splat_meta(project_dir)
    if shown is None or shown["outdated_reason"] == "source":
        print(f"No splat that fits the current cameras in {project_dir}", file=sys.stderr)
        return 1
    folder = meta.splat_directory(project_dir)
    lock = folder / "work" / "run.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as handle:
        if not _try_lock(handle):
            print("A splat run of this project is already working.", file=sys.stderr)
            return 1
        try:
            chosen = _renew_places(project_dir, shown, source.read_cameras(source.dense_model(project_dir)))
        except (SplatError, OSError, ValueError) as error:
            print(f"The start views were not changed: {error}", file=sys.stderr)
            return 1
        finally:
            _unlock(handle)
    print(f"{len(chosen)} start views chosen (before: {len(shown['start_views'])}): {folder / 'splat_meta.json'}", flush=True)
    return 0


def run_splat(project_dir: Path | str, quality: str | None = None, **options: Any) -> int:
    """Like the command line: writes the status, prints the error, returns the exit code."""
    project_dir = Path(project_dir).resolve()
    started = meta.now()
    if not (project_dir / source.PROJECT_FILENAME).is_file():  # no status file in a folder that is no project
        print(f"Not a SAMcloud project: {project_dir}", file=sys.stderr)
        return 1
    lock = meta.splat_directory(project_dir) / "work" / "run.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    # A lock of the operating system: it ends with its process, so a crashed run never leaves a stale one behind.
    with lock.open("a+b") as handle:
        if not _try_lock(handle):
            print("A splat run of this project is already working.", file=sys.stderr)
            return 1
        try:
            return _run_locked(project_dir, quality, started, options)
        finally:
            _unlock(handle)


def _run_locked(project_dir: Path, quality: str | None, started: str, options: dict[str, Any]) -> int:
    def ended(state: str, key: str, error: str = "") -> None:
        path = meta.splat_directory(project_dir) / "splat_status.json"
        if meta.run_process(meta.read_json(path)) is None:  # ended before the first step
            meta.write_status(project_dir, "running", started_at=started)
        meta.write_json(path, {**meta.ended(project_dir, meta.read_json(path) or {}, state, key, error), "updated_at": meta.now()})

    try:
        data = make_splat(project_dir, quality or read_splat_settings(project_dir)["quality"], **options)
    except KeyboardInterrupt:
        ended("cancelled", "splat.status.cancelled")
        return 130
    except SplatError as error:
        if options.get("keep_current") and error.key.startswith("splat.trainer."):
            ended("skipped", error.key)
            print(f"Gaussian splat skipped. {error} Processing continues.", flush=True)
            return 0
        ended("failed", error.key, str(error))
        print(f"Splat failed: {error}", file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001 - the status must tell the app that nothing runs any more
        import traceback

        traceback.print_exc()
        ended("failed", "splat.error.failed", f"{type(error).__name__}: {error}")
        return 1
    print(f"[splat] done 1000/1000\nSplat finished in {data['total_s'] / 60:.0f} minutes: {meta.splat_directory(project_dir)}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--quality", choices=QUALITIES, help="default: the project setting")
    parser.add_argument("--start-views", action="store_true", help="only find the floor and the start views of the finished splat again (one to two minutes, no training)")
    parser.add_argument("--keep-current", action="store_true", help="do not train again when the finished splat still fits the cameras, photos and dense cloud")
    parser.add_argument("--mirror-masks", type=Path, help="folder with the mirror masks of the classification")
    args = parser.parse_args()
    if args.start_views:
        return renew_start_views(args.project)
    return run_splat(args.project, args.quality, keep_current=args.keep_current, mirror_masks=args.mirror_masks)


if __name__ == "__main__":
    raise SystemExit(main())
