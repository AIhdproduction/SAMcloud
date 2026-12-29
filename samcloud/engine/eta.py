# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Progress parsing and ETA estimation for the SAMcloud processing pipeline."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from samcloud.engine.tiles import effective_tile_size, iter_tiles, whole_image_limit

# Seconds per unit, for runs without a capture type. Learned rates override all starting rates in this file.
DEFAULT_RATES: dict[str, float] = {
    "prepare_images": 0.002,       # per image (listing/loading; 360: see PANORAMA_RATES)
    "feature_extraction": 2.5,     # per image (CPU SIFT, 12 MP; SiftGPU took 0.2)
    "matching": 0.0077,            # per image pair
    "mapping": 1.9,                # per image
    "tiepoint_filtering": 0.64,    # per image
    "control_points": 0.4,         # per image and adjustment round
    "undistortion": 0.03,          # per image
    "dense_stereo": 15.4,          # per image and pass at 3200 px / 3 iterations
    "dense_fusion": 1.45,          # per image
    "splat": 2.0,                  # per image (optional; masks and trainings)
    "classification": 4.6,         # per image
    "photo_masks": 0.35,           # per SAM tile of 1008 px (RTX 4090: 0.31 to 0.37)
    "depth_prior": 0.6,            # per image (depth model, indoor only)
    "point_cleaning": 0.4,         # per image (free-space check over all views)
    "plane_fill": 0.2,             # per image (indoor only)
    "depth_fill": 0.6,             # per image (indoor only, Depth-Anything multi-view fill)
    "surface_fusion": 0.2,         # per image (indoor only, TSDF of all depth maps on the GPU)
    "superpoint_vote": 0.05,       # per image (indoor only; test_home 2026-11: 37-70 s for 1350-2136 faces)
    "geometry_refinement": 0.47,   # per image
}

# The starting rates per capture type are medians over finished projects (RTX 4090, 2026-11/12), every project counted
# once, a fifth of them held back to check the result; where the check was worse, the earlier rate stayed. The last step of a run includes what follows without a step of its
# own (depth evidence, clean-up, class rules, 3D lines).
PHOTO_RATES: dict[str, float] = {
    **DEFAULT_RATES,
    "dense_stereo": 18.5,
    "splat": 2.8,
    "classification": 37.0,        # per photo of 12 SAM tiles (3.1 s per tile)
    "photo_masks": 0.35,           # per SAM tile of 1008 px (RTX 4090: 0.31 to 0.37)
    "point_cleaning": 1.6,
    "depth_fill": 0.7,
    "superpoint_vote": 0.75,
    "geometry_refinement": 3.2,
    "dxf_ifc": 5.0,                # per image: outdoor model, DXF and IFC
    "ai_review": 65.0,             # per image up to 200, see review_units: at most 13000 s
}

# Separate starting rates and separately learned rates per capture type: a
# 360 run (1024 px cubemap faces, exhaustive rig matching, ~160 indoor SAM
# prompts) must never overwrite the drone rates or vice versa.
PANORAMA_RATES: dict[str, float] = {
    **DEFAULT_RATES,
    "prepare_images": 1.0,         # per second expected by samcloud.acquisition.panorama.panorama_prepare_seconds
    "feature_extraction": 0.2,     # CPU SIFT, one run with 1920 px faces
    "matching": 0.006,             # per verified pair (exhaustive minus same-panorama pairs), own matcher
    "mapping": 0.2,                # 0.07 to 1, more in large buildings
    "tiepoint_filtering": 0.135,
    "undistortion": 0.004,
    "dense_stereo": 14.7,
    "dense_fusion": 0.31,          # per face of 1232 px
    "splat": 2.8,                  # one run
    "classification": 2.4,         # per SAM tile; a face up to 2016 px is one tile
    "photo_masks": 0.35,           # per SAM tile of 1008 px (RTX 4090: 0.31 to 0.37)
    "depth_prior": 0.65,           # MoGe-2, four predictions per view (Depth-Anything: 0.15)
    "point_cleaning": 0.7,         # outdoors, with the ghost-layer clean-up
    "plane_fill": 0.05,
    "depth_fill": 0.4,
    "surface_fusion": 0.1,
    "superpoint_vote": 0.75,
    "geometry_refinement": 0.8,
    "dxf_ifc": 0.5,                # per face
    "ai_review": 5.8,              # per face up to 1200, see review_units: at most 7000 s
}
# Laser scans: measured on parts of two buildings (RTX 4090, 2026-12); panorama = six cube faces of 3-4k pixels.
SCAN_RATES: dict[str, float] = {
    "scan_import": 1.1,            # see scan_plan
    "classification": 2.6,         # per SAM tile (samcloud.scan.classify.tile_count), votes and rules included
    "scan_cloud": 0.15,            # per million points in the files
    "scan_images": 20.0,           # per panorama (privacy masks and 3D lines)
    "scan_full": 0.6,              # per million points in the files
    "dxf_ifc": 5.0,                # per panorama
    "ai_review": 290.0,            # per panorama (all storeys and the surroundings)
}
FLURSEG_RATE = 2.0  # classification of a photo with FlurSeg (measured in one project, see README)
VIDEO_PREPARE_RATE = 0.9  # per frame taken from a normal video; photos need no preparation
# Stages whose speed depends on the feature engine. Their plain keys in the file hold SiftGPU times, which are
# up to 45 times shorter; every other engine learns under "<stage>@<engine>".
ENGINE_STAGES = ("feature_extraction", "matching")

CAPTURE_DEFAULT_RATES: dict[str, dict[str, float]] = {
    "scan_tiles": SCAN_RATES,  # not "scan": rates stored under that name are per panorama
    "drone_gps": {**PHOTO_RATES, "mapping": 4.0, "tiepoint_filtering": 1.3},
    "camera": {**PHOTO_RATES, "mapping": 0.75, "tiepoint_filtering": 0.1, "undistortion": 0.01, "dense_fusion": 0.54,
               "dxf_ifc": 0.5, "ai_review": 35.0},  # two phone videos
    "panorama_360": PANORAMA_RATES,
}

# The time of these depends on the picture content or on another program, so it says nothing about the speed of the PC.
UNSTEADY = frozenset({"mapping", "tiepoint_filtering", "control_points", "splat"})
# How far the projects lie from the estimate (four of five within this factor), 1.5 where nothing is listed.
SPREAD: dict[str, float] = {
    "dense_stereo": 1.35, "classification": 1.35, "photo_masks": 1.5, "matching": 1.8, "mapping": 4.0, "tiepoint_filtering": 2.5, "dense_fusion": 2.2,
    "splat": 1.8, "point_cleaning": 2.0, "surface_fusion": 2.5, "superpoint_vote": 2.0, "scan_import": 2.0, "scan_images": 2.5,
    "dxf_ifc": 5.0, "ai_review": 2.5,
}

STAGE_LABELS: dict[str, str] = {
    "prepare_images": "Bilder vorbereiten",
    "feature_extraction": "Merkmale extrahieren",
    "matching": "Bilder verknüpfen",
    "mapping": "Kameras ausrichten",
    "tiepoint_filtering": "Verknüpfungspunkte filtern",
    "control_points": "Passpunkte",
    "undistortion": "Bilder entzerren",
    "dense_stereo": "Tiefenkarten",
    "dense_fusion": "Dichte Punktwolke fusionieren",
    "splat": "Splat erstellen",
    "classification": "SAM-Klassifizierung",
    "photo_masks": "Fotos verpixeln",
    "depth_prior": "Tiefenschätzung",
    "point_cleaning": "Streupunkte entfernen",
    "plane_fill": "Flächen auffüllen",
    "depth_fill": "Auffüllen mit geschätzter Tiefe",
    "surface_fusion": "Oberflächen zusammenführen",
    "superpoint_vote": "Superpoint-Abstimmung",
    "geometry_refinement": "Geometrische Verfeinerung",
    "scan_import": "Scan importieren",
    "scan_cloud": "Punktwolke schreiben",
    "scan_images": "Scan-Bilder vorbereiten",
    "scan_full": "Punktwolke in voller Auflösung",
    "dxf_ifc": "DXF/IFC-Export",
    "ai_review": "KI-Prüfung",
}

_PATTERNS: dict[str, re.Pattern[str]] = {
    "feature_extraction": re.compile(r"Processed file \[(\d+)/(\d+)\]"),
    "matching_block2": re.compile(r"Processing block \[(\d+)/(\d+), (\d+)/(\d+)\]"),
    "matching_block1": re.compile(r"Processing block \[(\d+)/(\d+)\]"),
    "matching_image": re.compile(r"Processing image \[(\d+)/(\d+)\]"),
    "loop_compare": re.compile(r"Comparing panorama \[(\d+)/(\d+)\]"),
    "loop_verify": re.compile(r"Processing batch \[(\d+)/(\d+)\]"),
    "mapping": re.compile(r"Registering image #\d+ \(num_reg_frames=(\d+)\)"),
    "dense_stereo": re.compile(r"Processing view (\d+) / (\d+)"),
    "dense_fusion": re.compile(r"Fusing image \[(\d+)/(\d+)\]"),
    "splat": re.compile(r"\[splat\] \w+ (\d+)/(\d+)"),
    "classification": re.compile(r"images:\s+\d+%\|.*?\|\s*(\d+)/(\d+)"),
    "photo_masks": re.compile(r"\[masks\] (\d+)/(\d+)"),
}


def stage_units(
    stage: str, *, images: int, max_image_size: int = 3200, num_iterations: int = 3,
    geometric_consistency: bool = True, matching: str = "exhaustive", spatial_neighbors: int = 50,
    faces_per_frame: int = 1, sequential_overlap: int = 60, points: int = 0,
) -> float:
    """Work units of a stage, matching the unit of DEFAULT_RATES.

    ``faces_per_frame`` > 1 describes a rig (360 cubemaps): exhaustive matching
    skips the pairs inside one panorama, exactly like the real matcher.
    """
    images = max(int(images), 1)
    if stage == "control_points":
        # Two solves, then one per omitted point if at least three others remain.
        return float(images * (2 + (points if points >= 4 else 0)))
    if stage == "matching":
        if matching == "exhaustive":
            pairs = images * (images - 1) / 2.0
            if faces_per_frame > 1:
                pairs -= (images / faces_per_frame) * faces_per_frame * (faces_per_frame - 1) / 2.0
            return max(pairs, 1.0)
        if matching == "loops":  # 10 neighbours and about 7 similar panoramas each, plus the quick comparison
            panoramas = images / faces_per_frame
            return panoramas * (10 + 7) * faces_per_frame**2 + panoramas**2 / 2 * 0.25
        if matching == "sequential":
            return float(images * min(sequential_overlap, images - 1))
        return images * min(spatial_neighbors, images - 1) / 2.0
    if stage == "dense_stereo":
        passes = 2 if geometric_consistency else 1
        return images * passes * (max_image_size / 3200.0) ** 2 * (num_iterations / 3.0)
    return float(images)


def review_units(images: int, capture_type: str | None) -> float:
    """Photos the AI review counts: a small project takes less, from about 200 photos (1200 cube faces) on the time no
    longer grows with their number (finished projects of 122 to 812 photos: 1.5 to 6 hours)."""
    return float(min(images, 1200 if capture_type == "panorama_360" else 200))


def scan_plan(points: float, panoramas: int, tiles: float) -> list[tuple[str, float]]:
    """Stages of a laser scan with ``points`` in millions. The import also reads every panorama, as long as 6.5 million points."""
    return [("scan_import", points + 6.5 * panoramas), ("classification", tiles), ("scan_cloud", points),
            ("scan_images", panoramas), ("scan_full", points)]


def scan_time_range(points: int, panoramas: int, rates_path, *, auto_dxf: bool = True) -> tuple[float, float]:
    """Expected seconds of a scan project from its file headers. The SAM tiles per panorama are only known during the
    run: 18 to 95 in the finished projects, so the range is wide."""
    plan = scan_plan(points / 1e6, panoramas, 36.0 * panoramas)
    if auto_dxf:
        plan += [("dxf_ifc", panoramas), ("ai_review", panoramas)]
    return time_range(plan, RateStore(rates_path, profile="scan_tiles"), {"classification": 2.5})


def time_range(work: list[tuple[str, float]], rates: "RateStore", spread: dict[str, float] | None = None) -> tuple[float, float]:
    """Shortest and longest expected seconds. A slow run is slow in most stages (the scene, other work on the PC), so the
    errors add up; with 15 % more at the top, four of five finished runs lie within."""
    expected = [(rates.rate(name) * units, {**SPREAD, **(spread or {})}.get(name, 1.5)) for name, units in work]
    return sum(seconds / factor for seconds, factor in expected), 1.15 * sum(seconds * factor for seconds, factor in expected)


def classification_units(images: int, size: int, capture_type: str | None, class_set: str | None = None,
                         tile_size: int = 1008, overlap: float = 0.2) -> float:
    """360 faces of ``size`` px: SAM tiles. Other photos (4:3): images of 12 tiles, about what their learned rates count.
    With ``both`` the photos are classified twice, for inside and for outside."""
    if class_set == "both":
        return sum(classification_units(images, size, capture_type, side, tile_size, overlap) for side in ("indoor", "outdoor"))
    tile = effective_tile_size(size, size, tile_size, whole_image_limit(capture_type, class_set))
    square = capture_type == "panorama_360"
    tiles = len(list(iter_tiles(size, size if square else round(size * .75), tile, overlap)))
    return images * tiles / (1 if square else 12)


def mask_units(images: int, size: int, capture_type: str | None) -> float:
    """SAM tiles per photo of ``size`` px as ``SemanticLabeler._label_image_bgr`` splits it."""
    square = capture_type == "panorama_360"
    width, height = size, size if square else round(size * .75)
    tile = effective_tile_size(width, height, 1008)
    tiles = len(list(iter_tiles(width, height, tile, 0.2)))
    return float(images * tiles)


def _photo_share(path: Path, capture_type: str) -> float | None:
    """How many images of 12 tiles a photo of the runs counts that taught the classification rate of ``path``, the
    latest run most. The sizes stand in the reports of the projects beside the file; None when there is none."""
    runs = {}
    for file in path.parent.glob("*/reports/run_metrics_*.json"):
        try:
            report = json.loads(file.read_text(encoding="utf-8"))
            settings, seconds = report["settings"], report["stage_seconds"]
            if (report["status"] != "Completed" or settings["capture_type"] != capture_type or not seconds.get("SAM3 classification")
                    or settings.get("classification_engine", "sam3") != "sam3"):
                continue
            size = int(settings["dense_max_image_size"])
            source = re.search(r"from (\d+)px input", settings.get("dense_size_reason") or "")
            if source and "Feature extraction" not in seconds:  # continued: smaller depth maps of the same photos
                size = int(source[1])
            share = classification_units(1, size, capture_type, settings.get("class_set"), int(settings.get("sam_tile_size", 1008)))
            if share > 1 / 12:  # photos of a single tile had another unit
                runs[report["started_at"]] = share
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
            continue
    weights = [(0.6 ** age, runs[start]) for age, start in enumerate(sorted(runs, reverse=True))]
    return sum(weight * share for weight, share in weights) / sum(weight for weight, _ in weights) if weights else None


def _stored_rates(path: Path) -> dict:
    """Content of the rate file; whatever is unreadable or has another structure counts as empty, an estimate never
    stops a run."""
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    if not isinstance(stored, dict):
        return {}
    profiles = stored.get("profiles")
    return {**stored, "rates": stored["rates"] if isinstance(stored.get("rates"), dict) else {},
            "profiles": {name: rates for name, rates in profiles.items() if isinstance(rates, dict)} if isinstance(profiles, dict) else {}}


def _positive(value) -> float:
    """``value`` as a usable rate, 0 for anything else."""
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        return 0.0
    return number if 0 < number < float("inf") else 0.0


class RateStore:
    """Self-learning seconds-per-unit rates, persisted as JSON (exponential moving average).

    With ``profile`` (the capture type) rates start from that capture type's
    defaults and are stored under ``profiles.<capture type>``; the old shared
    ``rates`` block mixed drone and 360 runs and is not used for profiles.
    """

    def __init__(self, path: Path | None, alpha: float = 0.4, profile: str | None = None,
                 feature_engine: str = "commercial", depth_provider: str | None = None, video: bool = False,
                 classifier: str = "sam3") -> None:
        self._stored_key = {stage: stage if feature_engine == "siftgpu" else f"{stage}@{feature_engine}"
                            for stage in ENGINE_STAGES}
        self._stored_key["control_points"] = "control_points@round"  # old rates were per image
        if depth_provider and depth_provider != "depth_anything_v2":  # its plain key holds Depth-Anything times
            self._stored_key["depth_prior"] = f"depth_prior@{depth_provider}"
        if profile == "panorama_360":  # its plain key holds times per panorama, whatever the length of the video
            self._stored_key["prepare_images"] = "prepare_images@size"
            self._stored_key["classification"] = "classification@tile"  # plain key: per face, also of faces cut into 9 tiles
        elif profile in ("drone_gps", "camera"):  # the plain key mixes photos (nothing to do) and frames of videos
            self._stored_key["prepare_images"] = f"prepare_images@{'video' if video else 'photos'}"
            self._stored_key["classification"] = "classification@12tiles"  # plain key: per photo, whatever its size
        if classifier == "flurseg":
            self._stored_key["classification"] = "classification@flurseg"
        self.path = path
        self.alpha = alpha
        self.profile = profile
        defaults = CAPTURE_DEFAULT_RATES.get(profile, DEFAULT_RATES) if profile else DEFAULT_RATES
        self.rates: dict[str, float] = dict(defaults)
        if video and profile in ("drone_gps", "camera"):
            self.rates["prepare_images"] = VIDEO_PREPARE_RATE
        if classifier == "flurseg":
            self.rates["classification"] = FLURSEG_RATE
        if path is not None and path.is_file():
            stored = _stored_rates(path)
            learned = stored.get("profiles", {}).get(profile, {}) if profile else stored.get("rates", {})
            for key in self.rates:
                self.rates[key] = _positive(learned.get(self._stored_key.get(key, key))) or self.rates[key]
            earlier = _positive(learned.get("classification"))  # per photo: needs the photo sizes of its runs
            if self._stored_key.get("classification") == "classification@12tiles" not in learned and earlier:
                share = _photo_share(path, profile)
                if share:
                    self.rates["classification"] = earlier / share

    def rate(self, stage: str) -> float:
        return self.rates.get(stage, 1.0)

    def update(self, stage: str, seconds: float, units: float) -> None:
        if units <= 0 or seconds <= 0 or stage not in self.rates:
            return
        measured = seconds / units
        self.rates[stage] = (1 - self.alpha) * self.rates[stage] + self.alpha * measured

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rates = {self._stored_key.get(key, key): value for key, value in self.rates.items()}
        if self.profile is None:
            self.path.write_text(json.dumps({"rates": rates}, indent=2), encoding="utf-8")
            return
        stored = _stored_rates(self.path)
        profiles = stored.setdefault("profiles", {})
        profiles[self.profile] = {**profiles.get(self.profile, {}), **rates}  # keeps the times of the other engine
        self.path.write_text(json.dumps(stored, indent=2), encoding="utf-8")


@dataclass
class _Stage:
    name: str
    units: float
    status: str = "pending"          # pending | running | done | skipped | failed
    done_fraction: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    rounds_started_at: float | None = None


@dataclass
class ProgressEstimator:
    """Track the planned stages of one run and estimate the remaining time."""

    plan: list[tuple[str, float]]
    rates: RateStore
    clock: Callable[[], float] = time.monotonic
    own_speed: frozenset[str] = frozenset()  # stages whose speed says nothing about the others (GPU, not CPU)
    photos: int | None = None  # images of the run; the units of a stage can be tiles or time
    export: list[tuple[str, float]] = field(default_factory=list)  # DXF/IFC and AI review, after the stages of the run
    passes: int = 1  # of the classification: 2 with inside and outside
    stages: list[_Stage] = field(init=False)
    _stereo_pass: int = field(init=False, default=0)
    _stereo_last_view: int = field(init=False, default=0)
    _loops: bool = field(init=False, default=False)
    earlier: dict[str, float | None] = field(init=False, default_factory=dict)  # seconds of parts an earlier run finished; None = unknown
    _classified: tuple[int, int] = field(init=False, default=(1, 0))  # pass and photo
    _floor: float = field(init=False, default=0.0)  # percentage already shown when a stage came that was not planned

    def __post_init__(self) -> None:
        self.stages = [_Stage(name, float(units)) for name, units in self.plan]
        self._run_started = self.clock()

    def _find(self, name: str) -> _Stage | None:
        return next((stage for stage in self.stages if stage.name == name), None)

    @property
    def current(self) -> _Stage | None:
        return next((stage for stage in self.stages if stage.status == "running"), None)

    def planned(self, name: str) -> bool:
        return self._find(name) is not None

    def start_stage(self, name: str, units: float | None = None) -> None:
        stage = self._find(name)
        if stage is None:
            self._floor = self.snapshot()["percent"]
        running = self.current
        if running is not None and running.name != name:
            self.finish_stage()
        if stage is None:
            stage = _Stage(name, float(units or 1.0))
            self.stages.append(stage)
        else:  # the stages run in the order of the plan: what a continued run left out is not to come
            for earlier in self.stages[:self.stages.index(stage)]:
                if earlier.status == "pending":
                    earlier.status = "skipped"
        if units is not None:
            stage.units = float(units)
        stage.status, stage.started_at, stage.done_fraction = "running", self.clock(), 0.0
        stage.rounds_started_at = None
        if name == "dense_stereo":
            self._stereo_pass, self._stereo_last_view = 0, 0

    def repeat_stereo(self, *, second_pass: bool) -> None:
        """COLMAP starts again for the missing maps only: count its views in the pass they belong to, not in a third one."""
        self._stereo_pass, self._stereo_last_view = (2 if second_pass else 1), 0

    def update(self, done: float, total: float) -> None:
        stage = self.current
        if stage is not None and total > 0:
            stage.done_fraction = max(stage.done_fraction, min(1.0, done / total))

    def update_rounds(self, done: int, total: int) -> None:
        """Time repeated solves separately from the initial search for control points."""
        stage = self.current
        if stage is not None and stage.rounds_started_at is None:
            stage.rounds_started_at = self.clock()
        self.update(done, total)

    def finish_stage(self, *, learn: bool = True, seconds: float | None = None) -> None:
        """``seconds``: what the result needed in all, when that is known better than from this run. A step that goes on
        with parts of unknown time teaches nothing."""
        stage = self.current
        if stage is None:
            return
        stage.status, stage.done_fraction, stage.finished_at = "done", 1.0, self.clock()
        earlier = self.earlier.get(stage.name, 0.0)
        if learn and stage.started_at is not None and earlier is not None:
            self.rates.update(stage.name, seconds or stage.finished_at - stage.started_at + earlier, stage.units)

    def fail_stage(self) -> None:
        """End the running optional stage as failed; its time teaches nothing and the run goes on."""
        stage = self.current
        if stage is not None:
            stage.status, stage.finished_at = "failed", self.clock()

    def set_units(self, name: str, units: float) -> None:
        """Change the planned work of a stage that has not finished yet."""
        stage = self._find(name)
        if stage is not None and stage.status in {"pending", "running"}:
            stage.units = float(units)

    def replan(self, plan: list[tuple[str, float]], photos: int | None = None) -> None:
        """Replace the pending stages by ``plan`` (e.g. with real image counts, then ``photos`` too).

        Stages that are running, done or skipped (such as a finished image
        preparation) are kept, so elapsed time and their share stay intact.
        """
        kept = [stage for stage in self.stages if stage.status != "pending"]
        names = {stage.name for stage in kept}
        self.plan, self.photos = list(plan), photos or self.photos
        self.stages = kept + [_Stage(name, float(units)) for name, units in plan if name not in names]

    def skip_stage(self, name: str) -> None:
        stage = self._find(name)
        if stage is not None and stage.status in {"pending", "running"}:
            stage.status = "skipped"

    def parse_line(self, line: str) -> bool:
        """Update the running stage from a COLMAP log line; returns True when the line was used."""
        stage = self.current
        if stage is None:
            return False
        if stage.name == "feature_extraction" and (match := _PATTERNS["feature_extraction"].search(line)):
            self.update(int(match.group(1)), int(match.group(2)))
            return True
        if stage.name == "matching":
            self._loops = self._loops or bool(_PATTERNS["loop_compare"].search(line))
            if self._loops:  # comparison, matching and verification take about 1 : 5 : 4 of the time
                for key, begin, share in (("loop_compare", 0.0, 0.1), ("matching_block1", 0.1, 0.5), ("loop_verify", 0.6, 0.4)):
                    if match := _PATTERNS[key].search(line):
                        self.update(begin + share * int(match.group(1)) / int(match.group(2)), 1.0)
                        return True
                return False
            if match := _PATTERNS["matching_block2"].search(line):
                row, rows, col, cols = (int(value) for value in match.groups())
                self.update((row - 1) * cols + col, rows * cols)
                return True
            for key in ("matching_block1", "matching_image"):
                if match := _PATTERNS[key].search(line):
                    self.update(int(match.group(1)), int(match.group(2)))
                    return True
        if stage.name == "mapping" and (match := _PATTERNS["mapping"].search(line)):
            images = max(stage.units, 1.0)
            self.update(int(match.group(1)), images)
            return True
        if stage.name == "dense_stereo" and (match := _PATTERNS["dense_stereo"].search(line)):
            view, views = int(match.group(1)), int(match.group(2))
            if self._stereo_pass == 0 or view < self._stereo_last_view:
                self._stereo_pass += 1
            self._stereo_last_view = view
            passes = 2 if stage.units > 0 and self._stereo_pass <= 2 else self._stereo_pass
            self.update((self._stereo_pass - 1) * views + view - 1, max(passes, self._stereo_pass) * views)
            return True
        if stage.name == "dense_fusion" and (match := _PATTERNS["dense_fusion"].search(line)):
            self.update(int(match.group(1)), int(match.group(2)))
            return True
        if stage.name == "splat" and (match := _PATTERNS["splat"].search(line)):
            self.update(int(match.group(1)), int(match.group(2)))
            return True
        if stage.name == "classification" and (match := _PATTERNS["classification"].search(line)):
            number, photo = self._classified
            done, total = int(match.group(1)), int(match.group(2))
            if done < photo and number < self.passes:
                number += 1
            self._classified = number, done
            self.update((number - 1) * total + done, self.passes * total)
            return True
        if stage.name == "photo_masks" and (match := _PATTERNS["photo_masks"].search(line)):
            self.update(int(match.group(1)), int(match.group(2)))
            return True
        return False

    def _expected(self, stage: _Stage) -> float:
        return self.rates.rate(stage.name) * stage.units

    def _speed_factor(self) -> float:
        predicted = actual = 0.0
        for stage in self.stages:
            if stage.name not in self.own_speed | UNSTEADY | self.earlier.keys() and stage.status == "done" and stage.started_at is not None and stage.finished_at is not None:
                expected = self._expected(stage)
                if expected >= 30.0:
                    predicted += expected
                    actual += stage.finished_at - stage.started_at
        if predicted <= 0:
            return 1.0
        return min(3.0, max(0.33, actual / predicted))

    def _scaled(self, stage: _Stage, factor: float) -> float:
        return self._expected(stage) * (1.0 if stage.name in self.own_speed else factor)

    def export_seconds(self) -> dict[str, float]:
        return {name: round(self.rates.rate(name) * units, 1) for name, units in self.export}

    def learn_export(self, seconds: dict[str, float]) -> None:
        """Learn from the finished DXF/IFC and AI review; what did not run (0 s) teaches nothing."""
        for name, units in self.export:
            self.rates.update(name, seconds.get(name, 0.0), units)
        try:
            self.rates.save()
        except OSError:  # only the learned rates of this run are lost
            pass

    def snapshot(self) -> dict:
        """Return a JSON-serialisable progress snapshot for the dashboard."""
        now = self.clock()
        factor = self._speed_factor()
        stage = self.current
        stage_eta = None
        if stage is not None:
            prior_total = self._scaled(stage, factor)
            prior_remaining = prior_total * (1.0 - stage.done_fraction)
            elapsed = now - stage.started_at if stage.started_at is not None else 0.0
            if stage.rounds_started_at is not None:
                elapsed = now - stage.rounds_started_at
                stage_eta = elapsed * (1.0 - stage.done_fraction) / stage.done_fraction if stage.done_fraction else prior_total
            elif stage.done_fraction > 0.02 and elapsed > 10.0:
                live_remaining = elapsed / stage.done_fraction * (1.0 - stage.done_fraction)
                weight = min(1.0, stage.done_fraction * 4.0)
                stage_eta = weight * live_remaining + (1.0 - weight) * prior_remaining
            else:
                stage_eta = max(prior_remaining - elapsed, prior_total * 0.05)
        pending = sum(self._scaled(item, factor) for item in self.stages if item.status == "pending")
        export = self.export_seconds()
        eta = (stage_eta or 0.0) + pending + sum(export.values())
        done_seconds = now - self._run_started
        total = done_seconds + eta
        return {
            "stage_key": stage.name if stage else None,
            "stage": STAGE_LABELS.get(stage.name, stage.name) if stage else "Fertig",
            "stage_percent": round(100.0 * stage.done_fraction, 1) if stage else 100.0,
            "stage_eta_seconds": round(stage_eta, 1) if stage_eta is not None else None,
            "eta_seconds": round(eta, 1),
            "percent": max(self._floor, round(100.0 * done_seconds / total, 1)) if total > 0 else 100.0,
            "speed_factor": round(factor, 3),
            "export_seconds": export,
            "stages": [
                {
                    "key": item.name,
                    "label": STAGE_LABELS.get(item.name, item.name),
                    "status": item.status,
                    "percent": round(100.0 * item.done_fraction, 1),
                    "expected_seconds": round(self._scaled(item, factor), 1),
                }
                for item in self.stages
            ],
        }
