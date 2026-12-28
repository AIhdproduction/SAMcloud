# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Classify an imported scan with SAM3::

    python -m samcloud.scan.classify --project projects/house [--tiling native|coarse|native+coarse]

1. SAM3 per view, once for the classes and once for persons and vehicles, kept under ``products/scan_classes/sam``. An
   interrupted run continues with the missing views and a changed vote needs no GPU.
2. Which 2 cm cells every panorama sees (nothing behind a person or a vehicle that has driven away), and the zone
   (indoor or outdoor) of every cell.
3. One vote per station and cell, only with the class set of the cell's zone (``votes``).
4. The hook ``rules`` for geometric corrections (see ``Classifier.run``), then object instances, then cells without a
   vote from their neighbours or along a smooth surface.
5. The classes go to all points (``transfer``): ``products/scan_classes/<tiling>/scan_1cm.laz`` for DXF/IFC and
   ``scan_delivery.laz`` with every point of the import. ``--full`` or, later and without a new vote, ``--full-only``
   writes every point of the source files to the folder ``scan_full``; ``scan_full.json`` there tells whether they are
   complete and belong to the current result.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace
import zipfile
import zlib

import cv2
import numpy as np

from .panoramas import Panorama, ScanWorkspace
from .transfer import (EXPORTED, NONE, SUPPRESSED, VOTED, continue_surfaces, fill_cells, intensity_scale,
                       mark_full_outdated, write_clouds, write_full_cloud)
from .views import View, plan_views
from .visibility import TOLERANCE, DepthCube, depth_size
from .votes import INDOOR, OUTDOOR, CellVotes, Cells, StationVote, assign_zones, build_cells, geometry_weight

TILINGS = ("native", "coarse", "native+coarse")
TILING = "native+coarse"  # the default: 210 instead of 197 benchmark patches right on two scans, twice the time
ZONES = {"indoor": INDOOR, "outdoor": OUTDOOR}
THRESHOLD = .4  # background threshold of the pipeline
TILE = 1008
COARSE_SIZE = 1361  # px of a 95 degree view; with 17 views and 4 tiles each this is the raster of Nomivox
COARSE_OVERLAP = .3
FLOOR = 13  # of 255: weaker answers are stored as 0, they can never win a vote
_VERSION = 1
_INSTANCES = {"enabled": True, "query_threshold": .5, "mask_threshold": .5, "min_mask_pixels": 12, "merge_overlap": .5,
              "min_shared_points": 10, "min_points": 100, "split_radius_m": .05,
              "min_views": 1}  # many rooms have a single station
_EDGE = 16  # px of the evidence raster next to a depth step where masks may spill over
_MARGIN = 9  # px (0.8 degrees) around a person
_VEHICLE_LENGTH = 6.  # metres; a surface farther behind the front of a vehicle is background


# --------------------------------------------------------------------------- vocabulary

@dataclass
class Vocabulary:
    """Everything SAM3 is asked for one scene, and what the answers mean."""

    scene: str
    names: list[str]  # classes, then internal queries
    prompts: list
    codes: np.ndarray  # LAS code per class id, 0 = unknown
    class_count: int
    suppress: list[int]  # class ids of the internal queries, counted from 1
    mirror: list[int]
    protected: list[int]
    terms: object  # FineVocabulary or None
    instance_classes: list[int]
    secondary: list[int]  # flat prompt numbers of the added instance layer
    config: dict = field(repr=False)

    @property
    def term_count(self) -> int:
        return self.terms.size if self.terms else 0

    @property
    def flat_prompts(self) -> list[str]:
        return [text for entry in self.prompts for text in ([entry] if isinstance(entry, str) else entry)]

    @classmethod
    def load(cls, config: dict, scene: str) -> "Vocabulary":
        from samcloud.engine.classify import clothing_protection_queries, mirror_queries, suppression_queries
        from samcloud.engine.export_las import classification_codes
        from samcloud.engine.fine_terms import build_fine_vocabulary
        from samcloud.engine.instances import secondary_prompt_indices

        names = list(config[scene])
        prompts, count, internal = list(config["prompts"][scene]), len(names), []
        for extra, texts in (suppression_queries(config, scene), mirror_queries(config, scene),
                             clothing_protection_queries(scene)):
            internal.append(list(range(len(names) + 1, len(names) + len(extra) + 1)))
            names += extra
            prompts += texts or extra
        wanted = set(config.get("instance_classes", {}).get(scene) or ())
        return cls(scene, names, prompts, classification_codes(config, scene), count, *internal,
                   build_fine_vocabulary(config, scene, prompts),
                   [i + 1 for i, name in enumerate(names[:count]) if name.split(",")[0].strip() in wanted],
                   sorted(secondary_prompt_indices(config, scene, names[:count], prompts)), config)


# What can stand in front of the camera without being in the cloud: the operator, people, passing vehicles.
MOVERS = Vocabulary("movers", ["person", "vehicle"], [["person", "pedestrian", "construction worker", "hand-held phone",
                                                      "tablet computer held by a person"],
                                                     ["car", "van", "truck", "bus", "motorcycle"]],
                    np.zeros(3, np.uint8), 2, [], [], [], None, [2], [], {})


# --------------------------------------------------------------------------- views and tiles

def _tile_plan(view: View, plan: str) -> list[tuple[int, int, int, int]]:
    from samcloud.engine.tiles import effective_tile_size, iter_tiles

    if plan == "native":
        return list(iter_tiles(view.size, view.size, effective_tile_size(view.size, view.size, TILE), .2))
    if plan == "movers":
        return [(0, 0, view.size, view.size)]
    size = TILE if view.id == "pinhole" else round(view.size * TILE / COARSE_SIZE)
    return list(iter_tiles(view.size, view.size, min(size, view.size), COARSE_OVERLAP))


def panorama_views(panorama: Panorama, plan: str) -> list[View]:
    """The views of one image in a tiling plan; a single photo is one view, at the resolution of the plan."""
    if plan == "native":
        return panorama.views
    if plan == "movers":
        return [View(view.id, view.rotation, view.fov, min(TILE, view.size)) for view in panorama.views]
    if panorama.camera.kind == "pinholeRepresentation":
        view, = panorama.views
        scale = math.tan(math.radians(view.fov) / 2) / math.tan(math.radians(95) / 2)
        return [View(view.id, view.rotation, view.fov, min(round(COARSE_SIZE * scale), view.size))]
    rings = plan_views(panorama.camera, "rings")[:17]  # the wide rings; Nomivox used the same directions
    return [View(view.id, view.rotation, view.fov, min(COARSE_SIZE, view.size)) for view in rings]


def tile_count(cameras) -> int:
    """SAM3 tiles of one image per camera with the default tiling."""
    images = [SimpleNamespace(camera=camera, views=plan_views(camera)) for camera in cameras]
    return sum(len(_tile_plan(view, plan)) for image in images for plan in TILING.split("+")
               for view in panorama_views(image, plan))


def _from_faces(faces: list[np.ndarray], views: list[View], view: View) -> np.ndarray:
    """A new view from the stored cube faces (or the one photo), reduced first so that no detail aliases."""
    factor = min(1., 1.1 * view.focal / views[0].focal)
    rays = view.rays(view.size).reshape(-1, 3)
    result = np.zeros((len(rays), 3), np.uint8)
    best = np.argmax(rays @ np.stack([face.rotation[:, 2] for face in views], axis=1), axis=1)
    for number, (image, face) in enumerate(zip(faces, views)):
        rows = np.flatnonzero(best == number)
        if not len(rows):
            continue
        small = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA) if factor < 1 else image
        local = rays[rows] @ face.rotation
        uv = (local[:, :2] / local[:, 2:] * face.focal + face.size / 2) * (small.shape[0] / face.size) - .5
        uv = uv.astype(np.float32)
        for start in range(0, len(rows), 30_000):  # remap is limited to 32767 rows
            part = slice(start, start + 30_000)
            result[rows[part]] = cv2.remap(small, uv[part, None, 0], uv[part, None, 1], cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_REPLICATE)[:, 0]
    return result.reshape(view.size, view.size, 3)


# --------------------------------------------------------------------------- SAM3 evidence

def _digest(*parts) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part if isinstance(part, bytes) else json.dumps(part, sort_keys=True, default=str).encode())
    return digest.hexdigest()


def _model_path() -> Path:
    return Path(__file__).resolve().parents[2] / "models" / "sam3.pt"


class SamEvidence:
    """Class, fine term and instance answers of SAM3 per view, one compressed file each."""

    def __init__(self, project: Path, workspace: ScanWorkspace, vocabularies: dict[str, Vocabulary]):
        self.folder = project / "products" / "scan_classes" / "sam"
        self.workspace, self.vocabularies = workspace, vocabularies
        self.model = None
        self.images = {}

    def scene(self, panorama: Panorama) -> str:
        return self.workspace.stations[panorama.station]["scene"]

    def path(self, panorama: Panorama, plan: str, view: View) -> Path:
        return self.folder / plan / f"panorama_{panorama.number:06d}_{view.id}.npz"

    def identity(self, panorama: Panorama, plan: str, view: View) -> str:
        """Changes with the image, its depths and mask, the model, the prompts or the tiles."""
        if panorama.number not in self.images:
            files = [*map(self.workspace.image_path, panorama.images), panorama.depth_path, panorama.mask_path]
            self.images[panorama.number] = [file and hashlib.sha256(file.read_bytes()).hexdigest() for file in files]
        *pixels, depth, mask = self.images[panorama.number]
        if plan == "native":
            pixels = [pixels[[v.id for v in panorama.views].index(view.id)]]
        model, vocabulary = _model_path().stat(), self.vocabularies[self.scene(panorama)]
        return _digest(_VERSION, pixels, depth, mask, [model.st_size, model.st_mtime_ns], vocabulary.names,
                       vocabulary.prompts, vocabulary.terms.queries if vocabulary.terms else [],
                       vocabulary.instance_classes, _INSTANCES["query_threshold"],
                       [view.size, view.fov, view.rotation.round(9).tolist()], _tile_plan(view, plan), FLOOR)

    def is_done(self, panorama: Panorama, plan: str, view: View) -> bool:
        path = self.path(panorama, plan, view)
        if not path.is_file():
            return False
        try:
            with np.load(path) as stored:
                if str(stored["identity"]) != self.identity(panorama, plan, view):
                    return False
            with zipfile.ZipFile(path) as stored:
                return stored.testzip() is None  # a damaged file is computed again
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error):
            return False

    def load(self, panorama: Panorama, plan: str, view: View) -> tuple[np.ndarray, np.ndarray]:
        """(classes, terms) as uint8 rasters (queries, rows, columns)."""
        with np.load(self.path(panorama, plan, view)) as stored:
            scores, count = stored["scores"], len(self.vocabularies[self.scene(panorama)].names)
        return scores[:count], scores[count:]

    def load_masks(self, panorama: Panorama, plan: str, view: View) -> dict[str, np.ndarray]:
        with np.load(self.path(panorama, plan, view)) as stored:
            return {name: stored[name] for name in ("mask_bits", "mask_shape", "mask_conf", "mask_prompt", "mask_tile",
                                                    "tiles")}

    def run(self, plans: list[str], progress) -> dict:
        """Label all missing views; ``progress(done, total, seconds per tile)``."""
        missing = {scene: [] for scene in self.vocabularies}
        wanted = [(p, plan, view) for p in self.workspace.panoramas for plan in plans
                  for view in panorama_views(p, plan)]
        for panorama, plan, view in wanted:  # hashes the images once
            self.identity(panorama, plan, view)
        with ThreadPoolExecutor(8) as pool:
            finished = iter(list(pool.map(lambda job: self.is_done(*job), wanted)))
        for panorama in self.workspace.panoramas:
            for plan in plans:
                views = [view for view in panorama_views(panorama, plan) if not next(finished)]
                if views:
                    missing[self.scene(panorama)].append((panorama, plan, views))
        jobs = [(scene, job) for scene, items in missing.items() for job in items]
        total = sum(len(_tile_plan(view, plan)) for _, (_, plan, views) in jobs for view in views)
        statistics = {"tiles_planned": total, "tiles": 0, "tiles_without_points": 0, "views": 0, "gpu_seconds": 0.,
                      "seconds": 0.}
        if not jobs:
            return statistics
        started, done, labeler, vocabulary = time.perf_counter(), 0, None, None
        with ThreadPoolExecutor(1) as reader, ThreadPoolExecutor(2) as writer:
            ahead, writes = [reader.submit(self._inputs, *job) for _, job in jobs[:2]], []
            for number, (scene, (panorama, plan, views)) in enumerate(jobs):
                pictures = ahead.pop(0).result()
                if number + 2 < len(jobs):
                    ahead.append(reader.submit(self._inputs, *jobs[number + 2][1]))
                if self.vocabularies[scene] is not vocabulary:
                    labeler, vocabulary = None, self.vocabularies[scene]  # frees the GPU before the next prompt list
                    labeler = _labeler(vocabulary)
                for view, (image, valid) in zip(views, pictures):
                    tick = time.perf_counter()
                    scores, masks, counted = _label_view(labeler, image, valid, _tile_plan(view, plan))
                    statistics["gpu_seconds"] += time.perf_counter() - tick
                    writes = [write for write in writes if not write.done() or write.result()]
                    if len(writes) >= 4:
                        writes.pop(0).result()
                    writes.append(writer.submit(self._write, self.path(panorama, plan, view),
                                                self.identity(panorama, plan, view), scores, masks))
                    done += len(_tile_plan(view, plan))
                    statistics["views"] += 1
                    statistics["tiles"] += counted
                    statistics["tiles_without_points"] = done - statistics["tiles"]
                    progress(done, total, statistics["gpu_seconds"] / max(statistics["tiles"], 1))
            for write in writes:
                write.result()
        statistics["seconds"] = round(time.perf_counter() - started, 1)
        statistics["gpu_seconds"] = round(statistics["gpu_seconds"], 1)
        statistics["seconds_per_tile"] = round(statistics["gpu_seconds"] / max(statistics["tiles"], 1), 2)
        import torch

        if torch.cuda.is_available():
            statistics["gpu_peak_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 1)
            del labeler
            torch.cuda.empty_cache()
        return statistics

    def _inputs(self, panorama: Panorama, plan: str, views: list[View]):
        """Pictures and, per view, the pixels of the evidence raster that show scanned points."""
        faces = {name: _read_image(self.workspace.image_path(name)) for name in panorama.images
                 if plan != "native" or panorama.views[panorama.images.index(name)].id in {v.id for v in views}}
        cube, covers, result = panorama.depth_cube(), panorama.covers(), []
        for view in views:
            if plan == "native":
                image = faces[panorama.images[[v.id for v in panorama.views].index(view.id)]]
            else:
                image = _from_faces(list(faces.values()), panorama.views, view)
            size = depth_size(view.size)
            valid = cube.depth_map(view, cube.front) > 0
            valid[valid] = covers(view.rays(size)[valid])
            result.append((image, valid))
        return result

    @staticmethod
    def _write(path: Path, identity: str, scores: np.ndarray, masks: dict) -> bool:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        with open(partial, "wb") as handle:
            np.savez_compressed(handle, identity=np.array(identity), scores=scores, **masks)
        os.replace(partial, path)
        return True


def _person(classes: np.ndarray) -> np.ndarray:
    found = classes[0] >= THRESHOLD * 255
    return found & (found.mean() < .9)  # SAM3 sometimes takes a blank wall that fills the view for a person


def _operator(evidence: SamEvidence) -> dict[str, np.ndarray]:
    """Pixels per view that show a person in most panoramas: who carries the scanner, always at the same place."""
    panoramas = [p for p in evidence.workspace.panoramas if len(p.views) == 6]
    shares = {}
    for panorama in panoramas:
        for view in panorama_views(panorama, "movers"):
            found = _person(evidence.load(panorama, "movers", view)[0])
            shares[view.id] = shares.get(view.id, 0) + found.astype(np.float32) / len(panoramas)
    return {name: share >= .5 for name, share in shares.items()}


def _movers_in_front(evidence: SamEvidence, panorama: Panorama, cube: DepthCube, xyz: np.ndarray,
                     operator: dict[str, np.ndarray]) -> np.ndarray:
    """Mask of the points (image frame) whose pixel shows a person or a vehicle that stands clearly in front of them.

    A vehicle that was scanned too has its own points within a vehicle length of its nearest pixels and keeps them.
    """
    hidden = np.zeros(len(xyz), bool)
    for view in panorama_views(panorama, "movers"):
        classes, _ = evidence.load(panorama, "movers", view)
        covered = _person(classes) | operator.get(view.id, False)
        covered = cv2.dilate(covered.astype(np.uint8), np.ones((2 * _MARGIN + 1,) * 2)) > 0
        stored = evidence.load_masks(panorama, "movers", view)
        if len(stored["mask_conf"]):
            size = len(covered)
            depth = cube.depth_map(view, cube.front)
            distance = depth * np.linalg.norm(view.rays(size), axis=2) / (view.rays(size) @ view.rotation[:, 2])
            height, width = stored["mask_shape"]
            for bits in stored["mask_bits"]:
                mask = np.unpackbits(bits, count=height * width).reshape(height, width)
                mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST) > 0
                mask &= (depth > 0) & (classes[1] >= THRESHOLD * 255)
                if mask.any():
                    covered |= mask & (distance > np.percentile(distance[mask], 10) + _VEHICLE_LENGTH)
        if covered.any():
            rows, uv, _ = _in_view(view, xyz, len(covered))
            hidden[rows] |= covered[uv[:, 1], uv[:, 0]]
    return hidden


def _read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return image


def _labeler(vocabulary: Vocabulary):
    import torch

    from samcloud.engine.sam_labeler import HeadFusionLabeler

    labeler = HeadFusionLabeler(vocabulary.names, model_path=_model_path(), prompts=vocabulary.prompts, conf=THRESHOLD,
                                query_threshold=THRESHOLD, instance_params=_INSTANCES,
                                fine_queries=vocabulary.terms.queries if vocabulary.terms else None,
                                instance_classes=vocabulary.instance_classes)
    predictor = labeler.predictor
    predictor.setup_model(None)
    for module in predictor.model.modules():
        if isinstance(module, torch.nn.MultiheadAttention):
            # Nobody reads the attention weights; without them torch uses its fast attention kernel. Measured on an
            # RTX 4090: 13 % faster, probabilities equal to 0.0001.
            module.forward = functools.partial(module.forward, need_weights=False)
    return labeler


def _label_view(labeler, image: np.ndarray, valid: np.ndarray, tiles: list) -> tuple[np.ndarray, dict, int]:
    """Maximum over the tiles on the evidence raster (uint8), the instance masks and the number of tiles computed."""
    import torch

    raster, scores, counted = len(valid), None, 0
    masks = {name: [] for name in ("bits", "conf", "prompt", "tile")}
    shape = (1, 1)
    for number, box in enumerate(tiles):
        x0, y0, x1, y1 = _raster_box(box, image.shape[0], raster)
        if not valid[y0:y1, x0:x1].any():
            continue
        counted += 1
        answer = labeler._score_tile(np.ascontiguousarray(image[box[1]:box[3], box[0]:box[2]]))
        answer = answer if labeler.last_fine_probs is None else torch.cat((answer, labeler.last_fine_probs))
        answer = torch.nn.functional.interpolate(answer[None].float(), (y1 - y0, x1 - x0), mode="area")[0]
        answer = (answer * 255).round().clamp(0, 255).to(torch.uint8)
        if scores is None:
            scores = torch.zeros((len(answer), raster, raster), dtype=torch.uint8, device=answer.device)
        region = scores[:, y0:y1, x0:x1]
        torch.maximum(region, answer, out=region)
        found = labeler.last_instances
        if found is not None and len(found["conf"]):
            bits = found["masks"].numpy() >= _INSTANCES["mask_threshold"]
            keep = bits.sum(axis=(1, 2)) >= _INSTANCES["min_mask_pixels"]
            shape = bits.shape[1:]
            masks["bits"].append(np.packbits(bits.reshape(len(bits), -1)[keep], axis=1))
            masks["conf"].append(found["conf"].numpy()[keep].astype(np.float32))
            masks["prompt"].append(found["prompt_idx"].numpy()[keep].astype(np.int32))
            masks["tile"].append(np.full(int(keep.sum()), number, np.int16))
    if scores is None:
        queries = len(labeler.class_names) + len(labeler.fine_queries or ())
        scores = np.zeros((queries, raster, raster), np.uint8)
    else:
        scores[scores < FLOOR] = 0
        scores[:, torch.from_numpy(~valid).to(scores.device)] = 0
        scores = scores.cpu().numpy()
    empty = {"bits": np.empty((0, 1), np.uint8), "conf": np.empty(0, np.float32), "prompt": np.empty(0, np.int32),
             "tile": np.empty(0, np.int16)}
    joined = {f"mask_{name}": np.concatenate(parts) if parts else empty[name] for name, parts in masks.items()}
    return scores, {**joined, "mask_shape": np.array(shape),
                    "tiles": np.array([_raster_box(box, image.shape[0], raster) for box in tiles])}, counted


def _raster_box(box, size: int, raster: int) -> tuple[int, int, int, int]:
    return tuple(round(value * raster / size) for value in box)


# --------------------------------------------------------------------------- voting

def _spill_zone(depth: np.ndarray) -> np.ndarray:
    """Pixels near a depth step, where a mask may reach over to the surface behind."""
    known = depth > 0
    low = cv2.erode(np.where(known, depth, np.inf).astype(np.float32), np.ones((3, 3), np.uint8))
    high = cv2.dilate(np.where(known, depth, 0).astype(np.float32), np.ones((3, 3), np.uint8))
    step = known & (high - low > .05 + .03 * depth)
    return cv2.dilate(step.astype(np.uint8), np.ones((2 * _EDGE + 1, 2 * _EDGE + 1), np.uint8)) > 0


def _view_votes(classes: np.ndarray, terms: np.ndarray, vocabulary: Vocabulary, depth_map: np.ndarray,
                uv: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Class and term probabilities and mirror flag of the points at raster pixels ``uv``, checked with the depths."""
    from samcloud.engine.classify import depth_consistent_probs, replace_mirror_point_winners
    from samcloud.engine.fine_terms import mask_removed_class_votes

    column, row = uv.T
    index = row * classes.shape[2] + column
    found = classes.reshape(len(classes), -1)[:, index].T.astype(np.float32) / 255
    fine = terms.reshape(len(terms), classes[0].size)[:, index].T.astype(np.float32) / 255
    # As in the photo pipeline a mirror keeps the best other class; the marker is for the rules after the vote.
    mirror = np.isin(found.argmax(axis=1) + 1, vocabulary.mirror) & (found.max(axis=1) >= THRESHOLD)
    replace_mirror_point_winners(found, vocabulary.mirror, vocabulary.protected)
    near = np.flatnonzero(_spill_zone(depth_map)[row, column])
    if len(near):
        best = classes.argmax(axis=0).astype(np.int16) + 1
        best[classes.max(axis=0) < THRESHOLD * 255] = 0
        part = found[near]
        depth_consistent_probs(part, column[near], row[near], depth[near], best, depth_map, THRESHOLD)
        found[near] = part
    if vocabulary.terms:
        mask_removed_class_votes(fine, found, vocabulary.terms.owner_class)
    return found, fine, mirror


def _view_cosine(depth_map: np.ndarray, view: View, uv: np.ndarray) -> np.ndarray:
    """Cosine between the ray and the surface normal; 0.5 where the depth map gives no normal."""
    import torch

    from samcloud.engine.classify import depth_normals

    size = len(depth_map)
    focal = view.focal * size / view.size
    normals, valid = depth_normals(torch.from_numpy(depth_map), (focal, focal, size / 2 - .5, size / 2 - .5))
    column, row = uv.T
    ray = np.stack(((column + .5 - size / 2) / focal, (row + .5 - size / 2) / focal, np.ones(len(uv))))
    cosine = np.abs((normals.numpy()[:, row, column] * ray).sum(axis=0)) / np.linalg.norm(ray, axis=0)
    return np.where(valid.numpy()[row, column], cosine, .5)


class Classifier:
    """Votes of one tiling plan over the cells of a workspace."""

    def __init__(self, project: Path | str, tiling: str = TILING, *, weights: bool | None = None,
                 tolerance: tuple[float, float] = TOLERANCE, progress=print):
        from samcloud.classification.custom import load_project_classes

        if tiling not in TILINGS:
            raise ValueError(f"Unknown tiling: {tiling}")
        self.project, self.tiling, self.plans = Path(project).absolute(), tiling, tiling.split("+")
        self.workspace, self.tolerance, self.say = ScanWorkspace(self.project), tolerance, progress
        if any(len(panorama.views) not in (1, 6) for panorama in self.workspace.panoramas):  # 1 = a single photo
            raise ValueError("The scan classification needs an import with the view plan 'cubemap'")
        self.weights = self.workspace.mode == "slam" if weights is None else weights
        config = load_project_classes(self.project)
        scenes = sorted({self.workspace.stations[p.station]["scene"] for p in self.workspace.panoramas})
        self.vocabularies = {scene: Vocabulary.load(config, scene) for scene in scenes}
        self.sam = SamEvidence(self.project, self.workspace, self.vocabularies)
        self.movers = SamEvidence(self.project, self.workspace, dict.fromkeys(scenes, MOVERS))
        self.movers.images = self.sam.images  # the file hashes
        self.folder = self.project / "products" / "scan_classes"
        self.timings, self._last = {}, 0.

    def _report(self, label: str, done: int, total: int, started: float, extra: str = "", *, now: bool = False) -> None:
        if not now and done < total and time.perf_counter() - self._last < 10:
            return
        self._last = time.perf_counter()
        rest = (self._last - started) / max(done, 1) * (total - done)
        self.say(f"[scan classes] {label}: {done}/{total}, about {rest / 60:.1f} min left{extra}", flush=True)

    def _by_station(self) -> list[tuple[int, list[Panorama]]]:
        stations = {}
        for panorama in self.workspace.panoramas:
            stations.setdefault(panorama.station, []).append(panorama)
        return sorted(stations.items())

    def visibility(self, cells: Cells) -> list[Path]:
        """Per panorama the numbers of the cells it sees, kept on disk for the later passes and runs."""
        points = self.workspace.points.folder
        state = [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(points.iterdir())]
        paths, started = [], time.perf_counter()
        operator = _operator(self.movers) if self.workspace.mode == "slam" else {}
        state.append([hashlib.sha256(mask.tobytes()).hexdigest() for mask in operator.values()])
        total = len(self.workspace.panoramas)
        for done, panorama in enumerate(self.workspace.panoramas, 1):
            depth = panorama.depth_path.stat()
            movers = [self.movers.identity(panorama, "movers", view) for view in panorama_views(panorama, "movers")]
            key = _digest(_VERSION, state, len(cells), [depth.st_size, depth.st_mtime_ns], list(self.tolerance),
                          panorama.max_range, movers, _MARGIN, _VEHICLE_LENGTH)
            path = self.folder / "seen" / f"panorama_{panorama.number:06d}_{key[:16]}.npy"
            paths.append(path)
            if not _readable(path):
                path.parent.mkdir(parents=True, exist_ok=True)
                cube = panorama.depth_cube()
                rows = cells.seen_by(panorama, cube, panorama.covers(), self.tolerance)
                rows = rows[~_movers_in_front(self.movers, panorama, cube, panorama.to_image(cells.xyz[rows]),
                                              operator)]
                partial = path.with_suffix(".partial")
                with open(partial, "wb") as handle:
                    np.save(handle, rows.astype(np.uint32))
                os.replace(partial, path)
            self._report("visible cells", done, total, started)
        return paths

    def zones(self, cells: Cells, seen: list[Path]) -> np.ndarray:
        near = {zone: np.zeros(len(cells), np.float32) for zone in ZONES.values()}
        zone_of = np.array([ZONES[station["scene"]] for station in self.workspace.stations], np.uint8)
        numbers = {panorama.number: path for panorama, path in zip(self.workspace.panoramas, seen)}
        for station, panoramas in self._by_station():
            rows = _union([np.load(numbers[p.number]) for p in panoramas])
            distance = np.linalg.norm(cells.xyz[rows] - panoramas[0].centre.astype(np.float32), axis=1)
            near[zone_of[station]][rows] += 1 / (1 + distance)
        return assign_zones(cells, near, zone_of)

    def vote(self, cells: Cells, zone: np.ndarray, seen: list[Path]) -> CellVotes:
        names = max(len(v.names) for v in self.vocabularies.values())
        terms = max(v.term_count for v in self.vocabularies.values())
        votes, started = CellVotes(len(cells), names, terms), time.perf_counter()
        numbers = {panorama.number: path for panorama, path in zip(self.workspace.panoramas, seen)}
        stations = self._by_station()
        for done, (station, panoramas) in enumerate(stations, 1):
            vocabulary = self.vocabularies[self.workspace.stations[station]["scene"]]
            own = [rows[zone[rows] == ZONES[vocabulary.scene]] for rows in
                   (np.load(numbers[p.number]).astype(np.int64) for p in panoramas)]
            vote = StationVote(_union(own), len(vocabulary.names), vocabulary.term_count)
            for panorama, rows in zip(panoramas, own):
                self._vote_panorama(cells, panorama, rows, vocabulary, vote)
            votes.add_station(vote)
            votes.seen[vote.rows] = np.minimum(votes.seen[vote.rows], 254) + 1
            self._report("votes, station", done, len(stations), started)
        return votes

    def _vote_panorama(self, cells, panorama, rows, vocabulary, vote) -> None:
        xyz = panorama.to_image(cells.xyz[rows])
        distance, position = np.linalg.norm(xyz, axis=1), np.searchsorted(vote.rows, rows)
        cube = panorama.depth_cube()
        jobs = [(plan, view) for plan in self.plans for view in panorama_views(panorama, plan)]
        # Only unpacking runs in threads: numpy's matrix product crashed when several threads called it at once.
        with ThreadPoolExecutor(3) as pool:
            for start in range(0, len(jobs), 6):  # a few views at a time bounds the memory
                part = jobs[start:start + 6]
                for (_, view), (classes, terms) in zip(part, pool.map(lambda job: self.sam.load(panorama, *job), part)):
                    chosen, uv, depth = _in_view(view, xyz, classes.shape[1])
                    if not len(chosen):
                        continue
                    depth_map = cube.depth_map(view, cube.front)
                    found, fine, mirror = _view_votes(classes, terms, vocabulary, depth_map, uv, depth)
                    weight = None
                    if self.weights:
                        weight = geometry_weight(distance[chosen], _view_cosine(depth_map, view, uv))
                    vote.mirror[position[chosen[mirror]]] = True
                    vote.add_view(position[chosen], found, fine, THRESHOLD, weight)

    def resolve(self, cells: Cells, zone: np.ndarray, votes: CellVotes) -> dict[str, np.ndarray]:
        """Winners per cell; ``class`` is the class number inside the class set of the zone, 0 = unknown."""
        count = len(cells)
        result = {"zone": zone, "class": np.zeros(count, np.uint8), "code": np.ones(count, np.uint8),
                  "confidence": np.zeros(count, np.uint8), "evidence": np.full(count, NONE, np.uint8),
                  "fine_term": np.zeros(count, np.uint8), "instance_id": np.zeros(count, np.uint32),
                  "stations": votes.stations, "seen": votes.seen, "mirror": votes.mirror,
                  "flags": np.zeros(count, np.uint8), "class_votes": votes.class_means()}
        for scene, vocabulary in self.vocabularies.items():
            rows = np.flatnonzero(zone == ZONES[scene])
            best, mean = votes.winners(rows)
            number = (best + 1).astype(np.uint8)
            result["confidence"][rows] = np.rint(mean * 100)
            result["evidence"][rows] = np.select(
                [number == 0, np.isin(number, vocabulary.suppress)], [NONE, SUPPRESSED], VOTED)
            number[number > vocabulary.class_count] = 0
            result["class"][rows] = number
            result["code"][rows] = vocabulary.codes[number]
            if vocabulary.term_count:
                term, strength = votes.winners(rows, terms=True)
                keep = (term >= 0) & (strength >= THRESHOLD)
                keep &= vocabulary.terms.owner_class[np.maximum(term, 0)] == number
                result["fine_term"][rows] = np.where(keep, term + 1, 0)
        return result

    def instances(self, cells: Cells, result: dict[str, np.ndarray], seen: list[Path]) -> list[dict]:
        """Join the masks of all views to objects, separately for the class set of each zone."""
        from samcloud.engine.instances import associate_instances

        records, numbers = [], {p.number: path for p, path in zip(self.workspace.panoramas, seen)}
        for scene, vocabulary in self.vocabularies.items():
            wanted = np.zeros(256, bool)
            wanted[vocabulary.instance_classes] = True
            subset = np.flatnonzero((result["zone"] == ZONES[scene]) & wanted[result["class"]] & (result["flags"] == 0))
            if not len(subset):
                continue
            owner = np.concatenate([[number + 1] * (1 if isinstance(entry, str) else len(entry))
                                    for number, entry in enumerate(vocabulary.prompts)])
            members, masks, meta, first = [], [], [], 0
            for view_number, (panorama, plan, view) in enumerate(
                    (p, plan, view) for p in self.workspace.panoramas if self.sam.scene(p) == scene
                    for plan in self.plans for view in panorama_views(p, plan)):
                stored = self.sam.load_masks(panorama, plan, view)
                if not len(stored["mask_conf"]):
                    continue
                rows = _intersect(np.load(numbers[panorama.number]), subset)
                xyz = panorama.to_image(cells.xyz[rows])
                chosen, uv, _ = _in_view(view, xyz, depth_size(view.size))
                rows, prompt = rows[chosen], stored["mask_prompt"]
                for layer in (False, True):
                    winner = _winning_masks(stored, np.isin(prompt, vocabulary.secondary) == layer, uv)
                    hit = winner >= 0
                    # a mask only collects cells that ended up in its class
                    hit[hit] = owner[prompt[winner[hit]]] == result["class"][rows[hit]]
                    members.append(np.searchsorted(subset, rows[hit]).astype(np.int32))
                    masks.append((winner[hit] + first).astype(np.int32))
                meta.append((owner[prompt], stored["mask_conf"], prompt, np.full(len(prompt), view_number)))
                first += len(prompt)
            if not first:
                continue
            classes, conf, prompt, view = (np.concatenate(parts) for parts in zip(*meta))
            params = {**_INSTANCES, "class_names": vocabulary.names[:vocabulary.class_count],
                      "secondary_prompt_ids": vocabulary.secondary,
                      "label_aliases": vocabulary.config.get("instance_label_aliases")}
            generic = np.append(0, np.cumsum([1 if isinstance(e, str) else len(e) for e in vocabulary.prompts])[:-1])
            ids, found = associate_instances(
                np.concatenate(members), np.concatenate(masks), classes, conf, prompt, len(subset),
                result["class"][subset], cells.xyz[subset], params, vocabulary.flat_prompts, set(generic.tolist()),
                view)
            offset = len(records) and max(record["id"] for record in records)
            result["instance_id"][subset] = np.where(ids > 0, ids + offset, 0)
            records += [{**record, "id": record["id"] + offset, "zone": scene,
                         "las_code": int(vocabulary.codes[record["class_id"]])} for record in found]
        return records

    def run(self, *, rules=None, full: bool = False) -> dict:
        """The whole classification. ``rules(cells, result, workspace)`` runs between the vote and the instances.

        ``cells`` (``votes.Cells``, read only): ``key``, ``xyz`` (n, 3) float32 relative to ``workspace.origin``,
        ``spacing`` in metres, ``station`` that measured the point. ``workspace`` is the ``ScanWorkspace``.
        ``result`` holds one entry per cell. The rules may change in place:
            class        uint8, class number in the class set of the zone (from 1, order of classes.json), 0 = unknown
            code         uint8, LAS code; has to be changed together with ``class``
            zone         uint8, 1 indoor, 2 outdoor; ``class`` then has to follow the other class set
            confidence   uint8, percent
            evidence     uint8, see ``transfer``; a class only spreads to neighbours from cells with VOTED
            fine_term    uint8, 0 = none; set to 0 where the class changes
            flags        uint8, bit field, all 0 before the rules, exported: 1 reflection, 2 moving person. The class
                         below a flag is kept, but such a cell joins no instance and fills no neighbour.
        and should only read:
            class_votes  uint8 (n, columns), mean probability * 255 of the voting stations; column = class - 1 of
                         the zone, the columns after its last class are internal queries (curtain, mirror)
            stations     uint8, voting stations; ``seen``: stations of the own scene whose image shows the cell
            mirror       uint8, stations whose image shows a mirror there
            instance_id  uint32, still 0: the objects are formed after the rules, from the corrected classes
        What the hook returns is written to ``scan_classes.json`` as ``rules``. ``full`` adds ``export_full``.
        """
        from .import_scan import project_lock

        with project_lock(self.project):
            return self._run(rules, full)

    def export_full(self) -> dict:
        """Every point of the source files with the classes of the finished run, without SAM3 or votes.

        Continues after an interruption. Returns the content of ``scan_full/scan_full.json``.
        """
        from .import_scan import project_lock

        with project_lock(self.project):
            return self._export_full()

    def _export_full(self) -> dict:
        output, started = self.folder / self.tiling, time.perf_counter()
        try:
            report = json.loads((output / "report.json").read_text(encoding="utf-8"))
            stored = {name: np.load(output / "cells" / f"{name}.npy") for name in ("key", "code", *EXPORTED)}
            result_id, scale = report["result_id"], report["intensity_scale"]
        except (FileNotFoundError, KeyError) as error:
            raise FileNotFoundError(f"The full export needs a finished classification: {output}") from error
        return write_full_cloud(self.workspace, self._crs(), stored.pop("key"), stored, output, result_id,
                                scale and tuple(scale), functools.partial(self._report, "full cloud", started=started))

    def _crs(self) -> str:
        return json.loads((self.project / "products" / "scan_origin.json").read_text(encoding="utf-8"))["crs"]

    def _run(self, rules, full: bool) -> dict:
        started, output = time.perf_counter(), self.folder / self.tiling

        def finished(stage):
            self.timings[stage] = round(time.perf_counter() - started - sum(self.timings.values()), 1)
            self.say(f"[scan classes] {stage}: {self.timings[stage]:.0f} s", flush=True)

        sam = self.sam.run(self.plans, lambda done, total, tile: self._report(
            "SAM3 tiles", done, total, started, f", {tile:.2f} s per tile"))
        finished("sam3")
        movers = self.movers.run(["movers"], lambda done, total, tile: self._report(
            "persons and vehicles", done, total, started, f", {tile:.2f} s per tile"))
        finished("movers")
        cells = build_cells(self.workspace.points)
        finished("cells")
        seen = self.visibility(cells)
        zone = self.zones(cells, seen)
        finished("visibility and zones")
        votes = self.vote(cells, zone, seen)
        result = self.resolve(cells, zone, votes)
        memory = votes.classes.nbytes + votes.terms.nbytes
        del votes
        finished("votes")
        applied = None
        if rules is not None:
            applied = rules(cells, result, self.workspace)
            finished("rules")
        records = self.instances(cells, result, seen)
        finished("instances")
        mobile = self.workspace.mode == "slam"
        scanners = np.array([p.centre for p in self.workspace.panoramas] if mobile else [
            np.subtract(s["scanner_position"] or self.workspace.origin, self.workspace.origin)
            for s in self.workspace.stations])
        pictured = np.zeros(len(self.workspace.stations), bool)
        pictured[[panorama.station for panorama in self.workspace.panoramas]] = True
        filled = {"nearest": fill_cells(cells, result, scanners, mobile=mobile),
                  "surface": continue_surfaces(cells, result, pictured)}
        finished("neighbours")
        output.mkdir(parents=True, exist_ok=True)
        (output / "report.json").unlink(missing_ok=True)  # written last: without it the result is unfinished
        scale, digest = intensity_scale(self.workspace.points), hashlib.sha256(cells.key)
        for name in ("code", *EXPORTED):
            digest.update(result[name])
        mark_full_outdated(output, digest.hexdigest())
        for name in ("key", "xyz", "station"):
            _save(output / "cells" / f"{name}.npy", getattr(cells, name))
        for name, values in result.items():
            _save(output / "cells" / f"{name}.npy", values)
        counts = write_clouds(self.workspace, self._crs(), cells, result, {
            output / "scan_1cm.laz": .01, output / "scan_delivery.laz": None}, scale)
        finished("clouds")
        identity = {"result_id": digest.hexdigest(), "intensity_scale": scale and list(scale)}
        report = self._write_report(output, {**identity, "sam3": sam, "movers": movers}, cells, result, records,
                                    counts, filled, memory, applied)
        return {**report, "full_cloud": self._export_full()} if full else report

    def _write_report(self, output, sam, cells, result, records, counts, filled, memory, applied) -> dict:
        from samcloud.engine.instances import write_instances_json

        from .import_scan import _write_json

        write_instances_json(output / "instances.json", records)
        _write_json(output / "scan_classes.json", {
            "schema_version": 1, "tiling": self.tiling, "zones": {str(zone): scene for scene, zone in ZONES.items()},
            "flags": {"1": "reflection", "2": "moving person"}, "rules": applied,
            "evidence": {"0": "none", "1": "voted", "2": "nearest voted cell", "3": "suppressed",
                         "4": "continued surface"},
            "classes": {scene: {str(v.codes[number]): name.split(",")[0].strip()
                                for number, name in enumerate(["unknown", *v.names[:v.class_count]])}
                        for scene, v in self.vocabularies.items()},
            "fine_terms": {scene: {str(i + 1): name for i, name in enumerate(v.terms.labels if v.terms else ())}
                           for scene, v in self.vocabularies.items()}})
        shares = {}
        for scene, vocabulary in self.vocabularies.items():
            own = result["zone"] == ZONES[scene]
            number = np.bincount(result["class"][own], minlength=vocabulary.class_count + 1)
            shares[scene] = {name.split(",")[0].strip(): round(float(n / max(own.sum(), 1)), 4)
                             for name, n in zip(["unknown", *vocabulary.names[:vocabulary.class_count]], number) if n}
        report = {
            "tiling": self.tiling, "geometry_weights": self.weights, "visibility_tolerance": list(self.tolerance),
            "stations": len(self._by_station()), "panoramas": len(self.workspace.panoramas), **sam,
            "cells": len(cells), "vote_memory_gb": round(memory / 1e9, 2), "class_share_of_cells": shares,
            "cells_from_neighbours": filled, "instances": len(records), "points": counts,
            "evidence_share": {name: round(float((result["evidence"] == value).mean()), 4) for value, name in
                               enumerate(("none", "voted", "neighbour", "suppressed", "surface"))},
            "seconds": {**self.timings, "total": round(sum(self.timings.values()), 1)}}
        _write_json(output / "report.json", report)
        return report


def _readable(path: Path) -> bool:
    try:
        np.load(path, mmap_mode="r")  # compares the size with the header
        return True
    except (OSError, ValueError, EOFError):
        return False


def _union(parts: list[np.ndarray]) -> np.ndarray:
    return parts[0].astype(np.int64) if len(parts) == 1 else np.unique(np.concatenate(parts)).astype(np.int64)


def _intersect(rows: np.ndarray, subset: np.ndarray) -> np.ndarray:
    """Members of the sorted ``subset`` among the sorted ``rows``."""
    position = np.minimum(np.searchsorted(subset, rows), len(subset) - 1)
    return rows[subset[position] == rows].astype(np.int64)


def _in_view(view: View, xyz: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(row numbers, pixels of a ``size`` raster, depth) of the points inside a view."""
    uv, depth, inside = view.project(xyz)
    rows = np.flatnonzero(inside)
    return rows, np.minimum((uv[rows] * (size / view.size)).astype(np.int64), size - 1), depth[rows]


def _winning_masks(stored: dict, selected: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Most confident selected mask at every raster pixel ``uv``, -1 = none."""
    height, width = stored["mask_shape"]
    winner, best = np.full(len(uv), -1, np.int64), np.zeros(len(uv), np.float32)
    column, row = uv.T
    for number, (x0, y0, x1, y1) in enumerate(stored["tiles"]):
        masks = np.flatnonzero(selected & (stored["mask_tile"] == number))
        rows = np.flatnonzero((column >= x0) & (column < x1) & (row >= y0) & (row < y1))
        if not len(masks) or not len(rows):
            continue
        painted = np.full(height * width, -1, np.int64)
        for mask in masks[np.argsort(stored["mask_conf"][masks], kind="stable")]:  # the most confident one last
            painted[np.unpackbits(stored["mask_bits"][mask], count=height * width).astype(bool)] = mask
        pixel = ((row[rows] - y0 + .5) * height / (y1 - y0)).astype(np.int64) * width
        pixel += ((column[rows] - x0 + .5) * width / (x1 - x0)).astype(np.int64)
        found = painted[pixel]
        better = (found >= 0) & (stored["mask_conf"][found] > best[rows])
        winner[rows[better]], best[rows[better]] = found[better], stored["mask_conf"][found[better]]
    return winner


def _save(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with open(partial, "wb") as handle:
        np.save(handle, values)
    os.replace(partial, path)


def main(arguments=None) -> int:
    parser = argparse.ArgumentParser(description="Classify an imported laser scan with SAM3.")
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--tiling", choices=TILINGS, default=TILING)
    parser.add_argument("--weights", choices=("auto", "on", "off"), default="auto",
                        help="weigh votes by distance and angle (auto: only for mobile scans)")
    parser.add_argument("--tolerance", type=float, nargs=2, default=TOLERANCE, metavar=("METRES", "SHARE"),
                        help="visibility tolerance: metres plus a share of the depth")
    parser.add_argument("--no-rules", action="store_true", help=argparse.SUPPRESS)  # to measure their effect
    parser.add_argument("--full", action="store_true", help="also write every point of the source files")
    parser.add_argument("--full-only", action="store_true",
                        help="write every point of the source files with the classes of the finished run")
    args = parser.parse_args(arguments)
    from samcloud.core.processes import record_run

    record_run(args.project / "products", "splat" if args.full_only else "classification")
    from .rules import apply_rules

    try:
        classifier = Classifier(args.project, args.tiling, tolerance=tuple(args.tolerance),
                                weights={"auto": None, "on": True, "off": False}[args.weights])
        report = classifier.export_full() if args.full_only else classifier.run(
            rules=None if args.no_rules else apply_rules, full=args.full)
    except (ValueError, OSError) as error:
        print(f"[scan classes] ERROR: {error}")
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
