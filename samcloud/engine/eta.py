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

# Seconds per unit measured on the Gruettistrasse test project
# (291 images à 20 MP, RTX 4090, 2026-11-03). Learned rates override these.
DEFAULT_RATES: dict[str, float] = {
    "prepare_images": 0.002,       # per image (listing/loading; 360: see PANORAMA_RATES)
    "feature_extraction": 2.5,     # per image (CPU SIFT, 12 MP; SiftGPU took 0.2)
    "matching": 0.0077,            # per image pair
    "mapping": 1.9,                # per image
    "tiepoint_filtering": 0.64,    # per image
    "control_points": 0.4,         # per image (detection + control-point adjustment)
    "undistortion": 0.03,          # per image
    "dense_stereo": 15.4,          # per image and pass at 3200 px / 3 iterations
    "dense_fusion": 1.45,          # per image
    "splat": 2.0,                  # per image (optional; masks and trainings)
    "classification": 4.6,         # per image
    "depth_prior": 0.6,            # per image (depth model, indoor only)
    "point_cleaning": 0.4,         # per image (free-space check over all views)
    "plane_fill": 0.2,             # per image (indoor only)
    "depth_fill": 0.6,             # per image (indoor only, Depth-Anything multi-view fill)
    "surface_fusion": 0.2,         # per image (indoor only, TSDF of all depth maps on the GPU)
    "superpoint_vote": 0.05,       # per image (indoor only; test_home 2026-11: 37-70 s for 1350-2136 faces)
    "geometry_refinement": 0.47,   # per image
}

# Separate starting rates and separately learned rates per capture type: a
# 360 run (1024 px cubemap faces, exhaustive rig matching, ~160 indoor SAM
# prompts) must never overwrite the drone rates or vice versa.
# panorama_360 measured on test_home (1350 faces, RTX 4090, 2026-11-06/07).
PANORAMA_RATES: dict[str, float] = {
    **DEFAULT_RATES,
    "prepare_images": 1.0,         # per second expected by samcloud.acquisition.panorama.panorama_prepare_seconds
    "feature_extraction": 0.4,       # CPU SIFT, 1232 px faces
    "matching": 0.006,             # per verified pair (exhaustive minus same-panorama pairs), own matcher
    "mapping": 0.2,
    "tiepoint_filtering": 0.135,
    "undistortion": 0.004,
    "dense_stereo": 38.0,          # per unit; small faces have a high per-view overhead
    "dense_fusion": 0.17,
    "classification": 3.5,         # per SAM tile, indoor classes; a face up to 2016 px is one tile
    "depth_prior": 0.65,           # MoGe-2, four predictions per view (Depth-Anything: 0.15)
    "point_cleaning": 0.1,
    "plane_fill": 0.05,
    "depth_fill": 0.4,
    "surface_fusion": 0.15,
}
# Laser scans: measured on parts of two buildings (RTX 4090, 2026-12); panorama = six cube faces of 3-4k pixels.
SCAN_RATES: dict[str, float] = {
    "scan_import": 2.0,            # per million points in the files
    "classification": 2.6,         # per SAM tile (samcloud.scan.classify.tile_count), votes and rules included
    "scan_cloud": 0.5,             # per million points in the files
    "scan_images": 20.0,           # per panorama (privacy masks and 3D lines)
    "scan_full": 0.7,              # per million points in the files
}
# Stages whose speed depends on the feature engine. Their plain keys in the file hold SiftGPU times, which are
# up to 45 times shorter; every other engine learns under "<stage>@<engine>".
ENGINE_STAGES = ("feature_extraction", "matching")

CAPTURE_DEFAULT_RATES: dict[str, dict[str, float]] = {
    "scan_tiles": SCAN_RATES,  # not "scan": rates stored under that name are per panorama
    "drone_gps": {**DEFAULT_RATES, "classification": 30.0},  # Nomivox outdoor prompts on ~20 tiles per photo
    "camera": {**DEFAULT_RATES, "classification": 30.0},
    "panorama_360": PANORAMA_RATES,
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
}


def stage_units(
    stage: str, *, images: int, max_image_size: int = 3200, num_iterations: int = 3,
    geometric_consistency: bool = True, matching: str = "exhaustive", spatial_neighbors: int = 50,
    faces_per_frame: int = 1, sequential_overlap: int = 60,
) -> float:
    """Work units of a stage, matching the unit of DEFAULT_RATES.

    ``faces_per_frame`` > 1 describes a rig (360 cubemaps): exhaustive matching
    skips the pairs inside one panorama, exactly like the real matcher.
    """
    images = max(int(images), 1)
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


def classification_units(images: int, size: int, capture_type: str | None, class_set: str | None = None,
                         tile_size: int = 1008, overlap: float = 0.2) -> float:
    """360 faces of ``size`` px: SAM tiles. Other photos: images, as their learned rates count them; one that is small
    enough for a single tile takes the time of a tile instead of that of a large photo (~20 tiles)."""
    tile = effective_tile_size(size, size, tile_size, whole_image_limit(capture_type, class_set))
    if capture_type == "panorama_360":
        return float(images * len(list(iter_tiles(size, size, tile, overlap))))
    rates = CAPTURE_DEFAULT_RATES.get(capture_type or "", {})
    return images * (PANORAMA_RATES["classification"] / rates["classification"] if tile >= size and rates else 1.0)


class RateStore:
    """Self-learning seconds-per-unit rates, persisted as JSON (exponential moving average).

    With ``profile`` (the capture type) rates start from that capture type's
    defaults and are stored under ``profiles.<capture type>``; the old shared
    ``rates`` block mixed drone and 360 runs and is not used for profiles.
    """

    def __init__(self, path: Path | None, alpha: float = 0.4, profile: str | None = None,
                 feature_engine: str = "commercial", depth_provider: str | None = None) -> None:
        self._stored_key = {stage: stage if feature_engine == "siftgpu" else f"{stage}@{feature_engine}"
                            for stage in ENGINE_STAGES}
        if depth_provider and depth_provider != "depth_anything_v2":  # its plain key holds Depth-Anything times
            self._stored_key["depth_prior"] = f"depth_prior@{depth_provider}"
        if profile == "panorama_360":  # its plain key holds times per panorama, whatever the length of the video
            self._stored_key["prepare_images"] = "prepare_images@size"
            self._stored_key["classification"] = "classification@tile"  # plain key: per face, also of faces cut into 9 tiles
        self.path = path
        self.alpha = alpha
        self.profile = profile
        defaults = CAPTURE_DEFAULT_RATES.get(profile, DEFAULT_RATES) if profile else DEFAULT_RATES
        self.rates: dict[str, float] = dict(defaults)
        if path is not None and path.is_file():
            try:
                stored = json.loads(path.read_text(encoding="utf-8"))
                learned = stored.get("profiles", {}).get(profile, {}) if profile else stored.get("rates", {})
                for key in self.rates:
                    value = float(learned.get(self._stored_key.get(key, key), 0))
                    if value > 0:
                        self.rates[key] = value
            except (OSError, ValueError, TypeError, AttributeError):
                pass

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
        try:
            stored = json.loads(self.path.read_text(encoding="utf-8")) if self.path.is_file() else {}
        except (OSError, ValueError):
            stored = {}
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


@dataclass
class ProgressEstimator:
    """Track the planned stages of one run and estimate the remaining time."""

    plan: list[tuple[str, float]]
    rates: RateStore
    clock: Callable[[], float] = time.monotonic
    own_speed: frozenset[str] = frozenset()  # stages whose speed says nothing about the others (GPU, not CPU)
    photos: int | None = None  # images of the run; the units of a stage can be tiles or time
    stages: list[_Stage] = field(init=False)
    _stereo_pass: int = field(init=False, default=0)
    _stereo_last_view: int = field(init=False, default=0)
    _loops: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self.stages = [_Stage(name, float(units)) for name, units in self.plan]
        self._run_started = self.clock()

    def _find(self, name: str) -> _Stage | None:
        return next((stage for stage in self.stages if stage.name == name), None)

    @property
    def current(self) -> _Stage | None:
        return next((stage for stage in self.stages if stage.status == "running"), None)

    def start_stage(self, name: str, units: float | None = None) -> None:
        running = self.current
        if running is not None and running.name != name:
            self.finish_stage()
        stage = self._find(name)
        if stage is None:
            stage = _Stage(name, float(units or 1.0))
            self.stages.append(stage)
        if units is not None:
            stage.units = float(units)
        stage.status, stage.started_at, stage.done_fraction = "running", self.clock(), 0.0
        if name == "dense_stereo":
            self._stereo_pass, self._stereo_last_view = 0, 0

    def repeat_stereo(self, *, second_pass: bool) -> None:
        """COLMAP starts again for the missing maps only: count its views in the pass they belong to, not in a third one."""
        self._stereo_pass, self._stereo_last_view = (2 if second_pass else 1), 0

    def update(self, done: float, total: float) -> None:
        stage = self.current
        if stage is not None and total > 0:
            stage.done_fraction = max(stage.done_fraction, min(1.0, done / total))

    def finish_stage(self, *, learn: bool = True) -> None:
        stage = self.current
        if stage is None:
            return
        stage.status, stage.done_fraction, stage.finished_at = "done", 1.0, self.clock()
        if learn and stage.started_at is not None:
            self.rates.update(stage.name, stage.finished_at - stage.started_at, stage.units)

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
        if stage is not None and stage.status == "pending":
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
            self.update(int(match.group(1)), int(match.group(2)))
            return True
        return False

    def _expected(self, stage: _Stage) -> float:
        return self.rates.rate(stage.name) * stage.units

    def _speed_factor(self) -> float:
        predicted = actual = 0.0
        for stage in self.stages:
            if stage.name not in self.own_speed and stage.status == "done" and stage.started_at is not None and stage.finished_at is not None:
                expected = self._expected(stage)
                if expected >= 30.0:
                    predicted += expected
                    actual += stage.finished_at - stage.started_at
        if predicted <= 0:
            return 1.0
        return min(3.0, max(0.33, actual / predicted))

    def _scaled(self, stage: _Stage, factor: float) -> float:
        return self._expected(stage) * (1.0 if stage.name in self.own_speed else factor)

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
            if stage.done_fraction > 0.02 and elapsed > 10.0:
                live_remaining = elapsed / stage.done_fraction * (1.0 - stage.done_fraction)
                weight = min(1.0, stage.done_fraction * 4.0)
                stage_eta = weight * live_remaining + (1.0 - weight) * prior_remaining
            else:
                stage_eta = max(prior_remaining - elapsed, prior_total * 0.05)
        pending = sum(self._scaled(item, factor) for item in self.stages if item.status == "pending")
        eta = (stage_eta or 0.0) + pending
        done_seconds = now - self._run_started
        total = done_seconds + eta
        return {
            "stage_key": stage.name if stage else None,
            "stage": STAGE_LABELS.get(stage.name, stage.name) if stage else "Fertig",
            "stage_percent": round(100.0 * stage.done_fraction, 1) if stage else 100.0,
            "stage_eta_seconds": round(stage_eta, 1) if stage_eta is not None else None,
            "eta_seconds": round(eta, 1),
            "percent": round(100.0 * done_seconds / total, 1) if total > 0 else 100.0,
            "speed_factor": round(factor, 3),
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
