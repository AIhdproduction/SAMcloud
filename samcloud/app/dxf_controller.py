# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Page controller for DXF preview, inspection, configuration and export without GUI dependencies."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np
import yaml

from samcloud.app import splat_jobs
from samcloud.app.export_queue import GPU_ACTIONS
from samcloud.app.i18n import t
from samcloud.classification.profiles import ProfileInfo
from samcloud.core.configuration import load_yaml
from samcloud.dxf.config import load_dxf_config
from samcloud.dxf.job_runner import DxfJobRunner, dxf_text_language
from samcloud.bim.jobs import ifc_export_status as _ifc_export_status
from samcloud.dxf.jobs import export_manifest_path, exported_file_language
from samcloud.dxf.las_source import Frame, is_ply_source, read_las_header_origin, read_las_header_profile
from samcloud.dxf.layers import load_layer_config
from samcloud.dxf.levels import Level
from samcloud.dxf.overlay import composite, render_dxf_rgba
from samcloud.dxf.pipeline import is_stale as pipeline_is_stale, load_cached_result
from samcloud.dxf.result import DxfPlanResult, vector_payload
from samcloud.dxf.scale import numeric_scale, two_point_scale
from samcloud.dxf.state import DxfProjectState, load_state, mark_levels_edited, ortho_config_for, plan_settings_for, save_state
from samcloud.dxf.writer import sanitize_dxf_name

if TYPE_CHECKING:
    from samcloud.ortho.build import OrthoResult

LOGGER = logging.getLogger(__name__)

MODEL_PROFILES: tuple[str, ...] = ("sam3_outdoor", "sam3_indoor", "flurseg_v1", "legacy_v1")
"""Profiles offered when a LAS file carries no provenance."""

LAYER_MODES: tuple[str, ...] = ("cut_band", "footprint", "top_surface", "ground_surface")
"""Layer extraction modes that can be chosen per layer in the review settings."""

REVIEW_BACKGROUND: tuple[int, int, int] = (30, 34, 38)
"""Neutral backdrop shared by the review canvas and saved snapshots (same compositing math)."""

DEFAULT_CUT_BAND: tuple[float, float] = (0.9, 1.3)
"""Height band assigned when a layer is switched to cut_band without a band of its own."""


def _level_from_dict(item: dict[str, Any]) -> Level:
    """Construct a Level dataclass instance from a dictionary stored in project state."""
    return Level(
        id=str(item["id"]),
        name=str(item["name"]),
        floor_z=float(item["floor_z"]),
        ceiling_z=float(item["ceiling_z"]) if item.get("ceiling_z") is not None else None,
        point_count=int(item.get("point_count", 0)),
        confidence=float(item.get("confidence", 1.0)),
        low_confidence=bool(item.get("low_confidence", False)),
    )


DXF_NO_PROJECT_HINT = "Open a project first"
"""English text of the hint on disabled DXF entry points while no project is open (shown via dxf_ui.unavailable.*)."""

DXF_NOT_CLASSIFIED_HINT = "Classify the point cloud first"
"""English text of the hint while the project has no classified point cloud (PLY or LAS) (shown via dxf_ui.unavailable.*)."""


def classified_las_path(project_dir: Path | str) -> Path | None:
    """Return the project's classified LAS (products/classified/classified.las first) using existence checks only."""
    classified_dir = Path(project_dir) / "products" / "classified"
    classified_default = classified_dir / "classified.las"
    if classified_default.is_file():
        return classified_default
    if classified_dir.is_dir():
        candidates = sorted(candidate for candidate in classified_dir.glob("*.las") if candidate.is_file())
        if candidates:
            return candidates[0]
    return None


def classified_ply_path(project_dir: Path | str) -> Path | None:
    """Return products/classified/classified.ply written by the classification step, if it exists."""
    classified_ply = Path(project_dir) / "products" / "classified" / "classified.ply"
    return classified_ply if classified_ply.is_file() else None


def chosen_las_path(project_dir: Path | str) -> Path | None:
    """Return the LAS file previously chosen on the DXF page (stored in the DXF state), if any."""
    stored = load_state(project_dir).view.get("las_path")
    return Path(str(stored)).resolve() if stored else None


def project_point_source(project_dir: Path | str) -> Path | None:
    """Return the project's classified point cloud for DXF: the classified LAS when it exists and is not older than
    classified.ply, otherwise classified.ply (read directly, no LAS export needed). Existence and mtime checks only.
    The storeys of a capture with inside and outside are measured from its inside; the jobs split a changed cloud again
    first, and one that lost its sides is no source.
    """
    from samcloud.engine.scene_zones import can_refresh_zones
    from samcloud.scan_cad.project import clouds_dir, is_combined, read_manifest, zones_current

    if is_combined(project_dir):
        usable = zones_current(project_dir) or can_refresh_zones(Path(project_dir))
        return clouds_dir(project_dir) / read_manifest(project_dir)["interior"] if usable else None
    las = classified_las_path(project_dir)
    ply = classified_ply_path(project_dir)
    if las is not None and ply is not None:
        return las if las.stat().st_mtime_ns >= ply.stat().st_mtime_ns else ply
    return las or ply


def dxf_unavailable_reason(project_dir: Path | str | None) -> str | None:
    """Explain why DXF export cannot be opened yet, or return None once the project has a classified point cloud.

    The DXF entry points become usable as soon as classification produced classified.ply; the LAS export is not
    needed because the DXF jobs read the PLY directly. Cheap by design: only file existence and the small DXF
    state.json are checked, no point data is read.
    """
    if project_dir is None:
        return t("dxf_ui.unavailable.no_project")
    from samcloud.app.processing import project_uses_flurseg

    if project_uses_flurseg(project_dir):
        return t("dxf_ui.unavailable.flurseg")
    chosen = chosen_las_path(project_dir)
    if chosen is not None and chosen.is_file():
        return None
    if project_point_source(project_dir) is not None:
        return None
    from samcloud.scan_cad.project import is_combined

    return t("dxf_ui.unavailable.zones_outdated" if is_combined(project_dir) else "dxf_ui.unavailable.not_classified")


def _environment_detail(item: dict[str, Any]) -> str:
    """Suffix of an environment step line: duration for finished steps, the shortened error for failed ones."""
    parts: list[str] = []
    if item.get("seconds") is not None and item["status"] in ("done", "failed"):
        parts.append(t("dxf.compute.env_seconds", seconds=f"{float(item['seconds']):.1f}"))
    if item.get("error"):
        parts.append(f" - {item['error']}")
    return "".join(parts)


class DxfPageController:
    """Manages project state, caching, freshness inspection, and subprocess jobs for DXF export."""

    def __init__(
        self,
        project_dir: Path | str,
        runner: DxfJobRunner | None = None,
        las_path: Path | str | None = None,
    ) -> None:
        self.project_dir = Path(project_dir).resolve()
        self.runner = runner if runner is not None else DxfJobRunner(self.project_dir)
        self._las_path = Path(las_path).resolve() if las_path is not None else None
        self._state: DxfProjectState | None = None
        self._header_cache: dict[tuple[str, int, int], tuple[ProfileInfo | None, np.ndarray]] = {}
        self._result_memo: dict[str, tuple[tuple[int, int], DxfPlanResult]] = {}
        self._ortho_result_memo: dict[str, tuple[tuple[int, int], OrthoResult]] = {}
        self.refresh_state()
        if self.state.levels_aside:  # the app or a job stopped while it put a storey aside
            from samcloud.assistant.storeys import finish_storeys

            finish_storeys(self.project_dir, self.state)
        if self._las_path is None and self.state.view.get("las_path"):
            self._las_path = Path(str(self.state.view["las_path"])).resolve()
        # The interactive DXF page calls sync_export_language() itself once (DxfPage.build); constructing a controller
        # (HTTP routes, tests) never starts a job.

    def _load_las_info_cache(self) -> dict[str, Any] | None:
        """Read cached products/dxf/las_info.json without computing anything.

        The cache is ignored when it was written for a different LAS file than the active one.
        """
        path = self.project_dir / "products" / "dxf" / "las_info.json"
        if not path.is_file():
            return None
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        recorded = info.get("las_path")
        current = self.las_path
        if recorded and (current is None or Path(str(recorded)).resolve() != current.resolve()):
            return None
        return info

    def _las_header(self) -> tuple[ProfileInfo | None, np.ndarray] | None:
        """Return (provenance profile, local origin) of the active LAS from its header, memoised by file stat."""
        current = self.las_path
        if current is None or not current.is_file():
            return None
        stat = current.stat()
        key = (str(current.resolve()), stat.st_mtime_ns, stat.st_size)
        if key not in self._header_cache:
            try:
                self._header_cache[key] = (read_las_header_profile(current), read_las_header_origin(current))
            except Exception:
                return None
        return self._header_cache[key]

    def _las_profile(self) -> ProfileInfo | None:
        """Provenance of the active LAS (sidecar or VLR) without reading its points."""
        header = self._las_header()
        return None if header is None else header[0]

    # -------------------------------------------------------------------------
    # Properties for header and system status
    # -------------------------------------------------------------------------

    @property
    def project_name(self) -> str:
        """Return the current project folder name."""
        return self.project_dir.name

    @property
    def state(self) -> DxfProjectState:
        """Return the current in-memory DXF project state."""
        if self._state is None:
            self._state = load_state(self.project_dir)
        return self._state

    def refresh_state(self) -> DxfProjectState:
        """Reload project state from products/dxf/state.json."""
        self._state = load_state(self.project_dir)
        return self._state

    @property
    def las_path(self) -> Path | None:
        """Return the active point source (chosen LAS, classified LAS or classified PLY), defaulting to project outputs."""
        if self._las_path is not None:
            return self._las_path
        classified = project_point_source(self.project_dir)
        if classified is not None:
            return classified
        inputs_dir = self.project_dir / "inputs"
        if inputs_dir.is_dir():
            candidates = sorted(inputs_dir.glob("*.las"))
            if candidates:
                return candidates[0]
        return None

    @las_path.setter
    def las_path(self, path: Path | str | None) -> None:
        self._las_path = Path(path).resolve() if path is not None else None

    def set_las_path(self, path: Path | str | None) -> None:
        """Select an external or alternative LAS file (None = project default) and persist the choice."""
        if path is not None:
            candidate = Path(path)
            if candidate.suffix.lower() != ".las":
                raise ValueError(t("dxf_ui.errors.las_not_supported"))
            if not candidate.is_file():
                raise ValueError(t("dxf_ui.errors.las_not_found", path=candidate))
        self.las_path = path
        if path is None:
            self.state.view.pop("las_path", None)
        else:
            self.state.view["las_path"] = str(Path(path).resolve())
        save_state(self.project_dir, self.state)

    @property
    def las_is_custom(self) -> bool:
        """True when an explicitly chosen LAS file replaces the project default."""
        return self._las_path is not None

    @property
    def source_is_ply(self) -> bool:
        """True when the DXF jobs read the project's classified PLY directly (no LAS export available or newer)."""
        current = self.las_path
        return current is not None and is_ply_source(current)

    @property
    def source_label(self) -> str:
        """Human-readable description of the point source the DXF jobs read."""
        current = self.las_path
        if current is None or not current.is_file():
            return t("dxf_ui.source.none")
        if is_ply_source(current):
            return t("dxf_ui.source.ply", name=current.name)
        if self.las_is_custom:
            return t("dxf_ui.source.chosen_las", name=current.name)
        return t("dxf_ui.source.classified_las", name=current.name)

    @property
    def profile(self) -> str | None:
        """Return the effective model profile name, or None if unspecified."""
        if self.state.profile_name:
            return self.state.profile_name
        cached_info = self._load_las_info_cache()
        if cached_info and cached_info.get("profile"):
            return str(cached_info["profile"])
        las_profile = self._las_profile()
        if las_profile is not None:
            return las_profile.profile_name
        project_file = self.project_dir / "project.samcloud.yml"
        if project_file.is_file():
            try:
                data = load_yaml(project_file)
                profile_name = data.get("settings", {}).get("classification", {}).get("model_profile")
                if profile_name:
                    return str(profile_name)
            except Exception:
                pass
        return None

    @property
    def profile_required(self) -> bool:
        """True if the LAS source lacks profile provenance and user selection is mandatory."""
        return self.profile is None

    @property
    def mode(self) -> str:
        """Return project mode: 'indoor' or 'outdoor'."""
        if self.state.mode_override:
            return self.state.mode_override
        current_profile = self.profile
        if current_profile == "sam3_indoor":
            return "indoor"
        if current_profile in ("sam3_outdoor", "flurseg_v1"):
            return "outdoor"
        cached_info = self._load_las_info_cache()
        if cached_info and cached_info.get("mode"):
            return str(cached_info["mode"])
        las_profile = self._las_profile()
        if las_profile is not None:
            return str(las_profile.mode)
        project_file = self.project_dir / "project.samcloud.yml"
        if project_file.is_file():
            try:
                data = load_yaml(project_file)
                class_set = data.get("settings", {}).get("classification", {}).get("class_set")
                if class_set in ("indoor", "outdoor"):
                    return str(class_set)
            except Exception:
                pass
        return "outdoor"

    @property
    def uses_environment_chain(self) -> bool:
        """True for outdoor drone projects, which run the environment chain instead of the ortho DXF job.

        A drone project declares ``acquisition.type: drone_gps`` (or already has a chain ``state.json``); plain outdoor
        projects keep the ortho/clean-plan workflow.
        """
        if self.mode != "outdoor":
            return False
        if (self.project_dir / "products" / "environment" / "state.json").is_file():
            return True
        project_file = self.project_dir / "project.samcloud.yml"
        if not project_file.is_file():
            return False
        try:
            data = load_yaml(project_file)
        except Exception:  # noqa: BLE001 - an unreadable project file means "not a drone project"
            return False
        return str((data.get("acquisition") or {}).get("type", "")) == "drone_gps"

    @property
    def blocked_message(self) -> str | None:
        """Return an explanation if current configuration is blocked, otherwise None."""
        if self.profile == "flurseg_v1" and self.mode == "indoor":
            return t("dxf_ui.blocked.flurseg_indoor")
        return None

    @property
    def scale_status(self) -> str:
        """Human-readable description of current scale factor and source."""
        # A stored status_text comes from samcloud.dxf.scale and is shown as-is; only the default is translated.
        stored = self.state.scale.get("status_text")
        return t("dxf_ui.scale.none") if stored is None else str(stored)

    @property
    def scale_factor(self) -> float:
        """Numerical scale factor applied to local coordinates."""
        return float(self.state.scale.get("factor", 1.0))

    @property
    def scale_source(self) -> str:
        """Source of scale factor: 'none', 'numeric', or 'two_point'."""
        return str(self.state.scale.get("source", "none"))

    @property
    def alignment(self) -> dict[str, Any] | None:
        """Return stored gravity alignment result, or None if unaligned."""
        return self.state.alignment

    @property
    def plausibility_warnings(self) -> list[str]:
        """Plausibility warnings generated during voxel preview generation."""
        info = self._load_las_info_cache()
        if info and "warnings" in info:
            return list(info["warnings"])
        return []

    @property
    def has_preview(self) -> bool:
        """Whether products/dxf/preview.npz is available on disk."""
        return (self.project_dir / "products" / "dxf" / "preview.npz").is_file()

    # -------------------------------------------------------------------------
    # State mutators (all cheap, strictly persist to state.json, never compute)
    # -------------------------------------------------------------------------

    def set_profile(self, profile_name: str) -> None:
        """Set active model profile and persist to project state."""
        self.state.profile_name = str(profile_name)
        save_state(self.project_dir, self.state)
        project_file = self.project_dir / "project.samcloud.yml"
        if project_file.is_file():
            try:
                project_data = load_yaml(project_file)
                project_data.setdefault("settings", {}).setdefault("classification", {})["model_profile"] = str(profile_name)
                project_file.write_text(yaml.dump(project_data, sort_keys=False), encoding="utf-8")
            except Exception:
                pass

    def set_mode_override(self, mode: str | None) -> None:
        """Set project mode override ('indoor', 'outdoor', or None for auto)."""
        if mode is not None and mode not in ("indoor", "outdoor"):
            raise ValueError(t("dxf_ui.errors.invalid_mode", mode=mode))
        self.state.mode_override = mode
        save_state(self.project_dir, self.state)

    def set_scale_factor(self, factor: float) -> None:
        """Apply a manual numeric scale factor."""
        state_obj = numeric_scale(factor)
        self._rescale_levels(state_obj.factor)
        self.state.scale = {
            "factor": state_obj.factor,
            "source": state_obj.source,
            "status_text": state_obj.status_text,
        }
        save_state(self.project_dir, self.state)

    def _rescale_levels(self, new_factor: float) -> None:
        """Keep stored level heights consistent: they live in the scaled local frame."""
        old_factor = self.scale_factor
        if old_factor <= 0 or np.isclose(old_factor, new_factor, rtol=0.0, atol=1e-12):
            return
        ratio = float(new_factor) / old_factor
        for lvl in self.state.levels:
            lvl["floor_z"] = float(lvl["floor_z"]) * ratio
            if lvl.get("ceiling_z") is not None:
                lvl["ceiling_z"] = float(lvl["ceiling_z"]) * ratio

    def measure_scale(self, p1: Any, p2: Any, real_distance: float, points_scale: float | None = None) -> float:
        """Derive metric scale factor from two picked coordinates and measured distance.

        Picked points live in a frame already scaled by ``points_scale`` (default: the currently
        applied factor, which the side view uses). They are converted back to unscaled source units
        first, so a second measurement does not compound the previous factor.
        """
        pt1 = np.asarray(p1, dtype=np.float64)
        pt2 = np.asarray(p2, dtype=np.float64)
        if pt1.shape == (2,):
            pt1 = np.array([pt1[0], pt1[1], 0.0], dtype=np.float64)
        if pt2.shape == (2,):
            pt2 = np.array([pt2[0], pt2[1], 0.0], dtype=np.float64)
        applied = float(points_scale) if points_scale is not None else self.scale_factor
        if not np.isfinite(applied) or applied <= 0:
            raise ValueError(t("dxf_ui.errors.picked_scale_invalid"))
        state_obj = two_point_scale(pt1 / applied, pt2 / applied, float(real_distance))
        self._rescale_levels(state_obj.factor)
        self.state.scale = {
            "factor": state_obj.factor,
            "source": state_obj.source,
            "status_text": state_obj.status_text,
        }
        save_state(self.project_dir, self.state)
        return state_obj.factor

    def toggle_level_checked(self, level_id: str, checked: bool | None = None) -> bool:
        """Toggle or set level export selection flag."""
        for lvl in self.state.levels:
            if lvl["id"] == level_id:
                new_val = not lvl.get("checked", True) if checked is None else bool(checked)
                lvl["checked"] = new_val
                mark_levels_edited(self.state)
                save_state(self.project_dir, self.state)
                return new_val
        raise ValueError(t("dxf_ui.errors.level_not_found", level=level_id))

    def set_level_checked(self, level_id: str, checked: bool) -> None:
        """Explicitly set level export selection flag."""
        self.toggle_level_checked(level_id, checked=checked)

    def rename_level(self, level_id: str, new_name: str) -> None:
        """Rename an indoor level in state."""
        for lvl in self.state.levels:
            if lvl["id"] == level_id:
                lvl["name"] = str(new_name).strip()
                mark_levels_edited(self.state)
                save_state(self.project_dir, self.state)
                return
        raise ValueError(t("dxf_ui.errors.level_not_found", level=level_id))

    def move_level(self, level_id: str, floor_z: float | None = None, ceiling_z: float | None = None) -> None:
        """Adjust floor and/or ceiling elevations for an indoor level."""
        for lvl in self.state.levels:
            if lvl["id"] == level_id:
                if floor_z is not None:
                    lvl["floor_z"] = float(floor_z)
                if ceiling_z is not None:
                    lvl["ceiling_z"] = float(ceiling_z)
                mark_levels_edited(self.state)
                save_state(self.project_dir, self.state)
                return
        raise ValueError(t("dxf_ui.errors.level_not_found", level=level_id))

    def add_level(self, floor_z: float, ceiling_z: float | None = None, name: str | None = None) -> dict[str, Any]:
        """Add a new indoor level to state with unique ID; an id that still has plan or assistant files is not used again."""
        from samcloud.assistant.paths import assistant_dir, result_cache_dir

        self.refresh_state()  # another page may have changed the storeys
        existing_ids = {lvl["id"] for lvl in self.state.levels}
        idx = len(self.state.levels) + 1
        while f"level_{idx}" in existing_ids:
            idx += 1
        level_name = str(name) if name is not None else str(idx)
        while f"level_{idx}" in existing_ids or any(
            folder(self.project_dir, f"level_{idx}").exists() for folder in (assistant_dir, result_cache_dir)
        ):
            idx += 1
        new_id = f"level_{idx}"
        new_level = {
            "id": new_id,
            "name": level_name,
            "floor_z": float(floor_z),
            "ceiling_z": float(ceiling_z) if ceiling_z is not None else None,
            "checked": True,
        }
        self.state.levels.append(new_level)
        mark_levels_edited(self.state)
        save_state(self.project_dir, self.state)
        return dict(new_level)

    def add_level_at(self, floor_z: float) -> dict[str, Any]:
        """Add a level at a clicked height; its ceiling defaults to the next floor above (or +2.6 m)."""
        floor = float(floor_z)
        above = sorted(float(lvl["floor_z"]) for lvl in self.state.levels if float(lvl["floor_z"]) > floor + 0.5)
        ceiling = above[0] if above and above[0] - floor <= 6.0 else floor + 2.6
        return self.add_level(floor, ceiling)

    @property
    def align_walls(self) -> bool:
        """Whether the stored alignment also rotates walls onto the X/Y axes (yaw)."""
        alignment = self.state.alignment
        return True if alignment is None else bool(alignment.get("align_walls", True))

    def set_align_walls(self, enabled: bool) -> None:
        """Apply or remove the wall yaw of the stored alignment without recomputing it."""
        alignment = self.state.alignment
        if alignment is None or "rotation" not in alignment:
            raise ValueError(t("dxf_ui.errors.align_first"))
        full = np.asarray(alignment.get("full_rotation", alignment["rotation"]), dtype=np.float64)
        yaw = np.radians(float(alignment.get("yaw_degrees", 0.0)))
        undo_yaw = np.array(((np.cos(-yaw), -np.sin(-yaw), 0.0), (np.sin(-yaw), np.cos(-yaw), 0.0), (0.0, 0.0, 1.0)))
        rotation = full if enabled else undo_yaw @ full
        alignment["full_rotation"] = full.tolist()
        alignment["rotation"] = rotation.tolist()
        alignment["align_walls"] = bool(enabled)
        save_state(self.project_dir, self.state)

    def delete_level(self, level_id: str) -> None:
        """Remove a level from state; its AI edits, requests and chat are put aside (see :mod:`samcloud.assistant.storeys`)."""
        from samcloud.assistant.history import HistoryError
        from samcloud.assistant.storeys import save_storeys

        before = self.refresh_state().levels  # another page may have changed the storeys
        self.state.levels = [lvl for lvl in before if lvl["id"] != level_id]
        if len(self.state.levels) == len(before):
            raise ValueError(t("dxf_ui.errors.level_not_found", level=level_id))
        mark_levels_edited(self.state)
        try:
            save_storeys(self.project_dir, self.state, before)
        except HistoryError as error:
            self.refresh_state()
            raise ValueError(str(error)) from error

    def set_view_option(self, key: str, value: Any) -> None:
        """Set a view configuration option in state."""
        self.state.view[key] = value
        save_state(self.project_dir, self.state)

    def set_ortho_option(self, name: str, value: Any) -> None:
        """Set a validated orthophoto configuration option in state.

        Options:
        - pixel_size_outdoor: float > 0 or None
        - pixel_size_indoor: float > 0 or None
        - max_side: int between 1000 and 30000 or None
        - cut_below_ceiling: float between 0.0 and 1.0 m or None
        """
        allowed = {"pixel_size_outdoor", "pixel_size_indoor", "max_side", "cut_below_ceiling"}
        if name not in allowed:
            raise ValueError(t("dxf_ui.errors.unknown_ortho_option", name=name, allowed=", ".join(sorted(allowed))))

        if value is None or value == "":
            self.state.ortho[name] = None
        elif name in ("pixel_size_outdoor", "pixel_size_indoor"):
            val = float(value)
            if not np.isfinite(val) or val <= 0:
                raise ValueError(t("dxf_ui.errors.pixel_size_positive", name=name))
            self.state.ortho[name] = val
        elif name == "max_side":
            val = int(value)
            if not (1000 <= val <= 30000):
                raise ValueError(t("dxf_ui.errors.max_side_range"))
            self.state.ortho[name] = val
        elif name == "cut_below_ceiling":
            val = float(value)
            if not np.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(t("dxf_ui.errors.cut_below_range"))
            self.state.ortho[name] = val

        save_state(self.project_dir, self.state)

    def set_background_source(self, source: str) -> None:
        """Set the review canvas background source: 'topview' or 'ortho'."""
        if source not in ("topview", "ortho"):
            raise ValueError(t("dxf_ui.errors.invalid_background_source", source=source))
        self.state.view["background_source"] = source
        save_state(self.project_dir, self.state)

    def set_segment_source(self, source: str) -> None:
        """Select the cached orthophoto segmentation source without starting a job."""
        if source not in {"pointcloud", "sam3", "flurseg", "combined"}:
            raise ValueError(t("dxf_ui.errors.unsupported_segment_source"))
        if source == "flurseg" and self.mode == "indoor":
            raise ValueError(t("dxf_ui.errors.flurseg_outdoor_only"))
        self.state.segment_source = source
        save_state(self.project_dir, self.state)

    def set_plan_variant(self, variant: str) -> None:
        """Select the cached plan variant used for review and export without starting a job."""
        if variant not in {"pointcloud", "ortho"}:
            raise ValueError(t("dxf_ui.errors.plan_variant_invalid"))
        self.state.plan_variant = variant
        save_state(self.project_dir, self.state)

    @property
    def background_source(self) -> str:
        """Return the active background source: 'topview' or 'ortho'."""
        return str(self.state.view.get("background_source", "topview"))

    def set_cell_size(self, cell_size: float | None) -> None:
        """Override vector plan rasterization cell size."""
        self.state.overrides["cell_size"] = float(cell_size) if cell_size is not None else None
        save_state(self.project_dir, self.state)

    def set_layer_override(
        self,
        layer_name: str,
        z_band: Any = None,
        mode: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Override layer z_band, mode, or other parameters."""
        layers = self.state.overrides.setdefault("layers", {})
        entry = layers.setdefault(layer_name, {})
        if z_band is not None:
            entry["z_band"] = list(z_band)
        if mode is not None:
            entry["mode"] = str(mode)
        for k, v in kwargs.items():
            entry[k] = v
        save_state(self.project_dir, self.state)

    # -------------------------------------------------------------------------
    # Cached results & freshness queries
    # -------------------------------------------------------------------------

    def available_levels(self) -> list[dict[str, Any]]:
        """Return copies of all levels stored in state."""
        return [dict(lvl) for lvl in self.state.levels]

    def checked_levels(self) -> list[dict[str, Any]]:
        """Return levels selected for export."""
        return [dict(lvl) for lvl in self.state.levels if lvl.get("checked", True)]

    def default_result_level(self) -> str | None:
        """Prefer checked storeys, skipping missing or unreadable clean plans."""
        for level in sorted(self.available_levels(), key=lambda item: not item.get("checked", True)):
            level_id = str(level["id"])
            if self.plan_result(level_id, "ortho") is not None:
                return level_id
        return None

    def cache_target_id(self, level_id: str | None = None) -> str:
        """Return the cache folder name for a level (indoor) or the whole site (outdoor)."""
        if self.mode == "indoor":
            if level_id is not None:
                target_id = str(level_id)
            elif self.state.levels:
                checked = next((lvl for lvl in self.state.levels if lvl.get("checked", True)), self.state.levels[0])
                target_id = str(checked["id"])
            else:
                target_id = "site"
        else:
            target_id = "site" if level_id is None else str(level_id)
        if not target_id or any(not (char.isalnum() or char in "_-") for char in target_id):
            raise ValueError(f"Invalid level identifier '{target_id}'")
        return target_id

    def cache_dir(self, level_id: str | None = None) -> Path:
        """Return products/dxf/<level id or site>/ (not created)."""
        return self.project_dir / "products" / "dxf" / self.cache_target_id(level_id)

    def cache_version(self, level_id: str | None = None) -> str:
        """Short token that changes whenever the cached result on disk changes (for browser cache busting)."""
        result_file = self.cache_dir(level_id) / "result.json"
        if not result_file.is_file():
            return "none"
        stat = result_file.stat()
        return f"{stat.st_mtime_ns:x}-{stat.st_size:x}"

    def plan_cache_dir(self, level_id: str | None, variant: str = "pointcloud") -> Path:
        """Return the existing cache directory for a point-cloud or clean orthophoto plan."""
        if variant == "pointcloud":
            return self.cache_dir(level_id)
        if variant == "ortho":
            from samcloud.ortho.plan import clean_plan_cache_dir

            return clean_plan_cache_dir(self.project_dir, self._resolve_level(level_id))
        raise ValueError("Plan variant must be 'pointcloud' or 'ortho'")

    def plan_version(self, level_id: str | None, variant: str = "pointcloud") -> str:
        """Return a cache-busting token for one cached plan variant.

        The ortho plan of a level with AI assistant edits also changes its token on every accept / undo / re-apply
        (``assistant_edits_version``): its payload shows the edits (``plan_payload``). Without edits it is unchanged."""
        result_file = self.plan_cache_dir(level_id, variant) / "result.json"
        if not result_file.is_file():
            return "none"
        stat = result_file.stat()
        token = f"{stat.st_mtime_ns:x}-{stat.st_size:x}"
        edits = self.assistant_edits_version(level_id) if variant == "ortho" else ""
        return f"{token}-e{edits}" if edits else token

    def assistant_level_key(self, level_id: str | None) -> str:
        """Assistant level key of a review target ('site' for the outdoor plan)."""
        return "site" if level_id is None else str(level_id)

    def assistant_edits_version(self, level_id: str | None) -> str:
        """'' without an assistant ``edits.json``; else a token of edits.json, the assistant state.json and the ortho
        plan_model.json (changes on accept, undo and when the pipeline re-applies the edits)."""
        from samcloud.dxf.assistant_hooks import edits_path, has_edits

        key = self.assistant_level_key(level_id)
        edits = edits_path(self.project_dir, key)
        if not has_edits(self.project_dir, key):
            return ""
        paths = [edits, edits.with_name("state.json")]
        try:
            paths.append(self.plan_cache_dir(level_id, "ortho") / "plan_model.json")
        except Exception:  # noqa: BLE001 - an unresolvable level only drops that part of the token
            pass
        parts = []
        for path in paths:
            try:
                parts.append(f"{path.stat().st_mtime_ns:x}")
            except OSError:
                parts.append("0")
        return "-".join(parts)

    def with_assistant_edits(self, result: DxfPlanResult, level_id: str | None) -> DxfPlanResult:
        """The cached ortho result with the level's active assistant edits patched in, like the DXF export draws them.

        Read only: nothing is re-applied or written (the export hook does that); the same object without edits.json,
        without active edits or when the edits cannot be drawn (logged as a warning, never raised)."""
        from samcloud.dxf.assistant_hooks import has_edits

        key = self.assistant_level_key(level_id)
        if not has_edits(self.project_dir, key):
            return result
        try:
            from samcloud.assistant.dxf_patch import apply_dxf_patch
            from samcloud.assistant.history import edit_changes

            base, edited, changes = edit_changes(self.project_dir, key)
            if base is None or edited is None or not changes:
                return result
            return apply_dxf_patch(result, base, edited, changes)
        except Exception as error:  # noqa: BLE001 - the plan view falls back to the unedited plan
            LOGGER.warning("assistant edits of level '%s' could not be drawn into the plan view (%s)", key, type(error).__name__)
            return result

    def with_requests_hidden(self, result: DxfPlanResult, level_id: str | None, without: list[str]) -> DxfPlanResult:
        """The cached ortho result drawn like :meth:`plan_payload` does, but without the stored changes of these collected
        requests.  Only in memory: no edit, plan or export file changes.  Raises when that state cannot be drawn."""
        from samcloud.assistant.dxf_patch import apply_dxf_patch
        from samcloud.assistant.history import History
        from samcloud.assistant.service import AssistantService
        from samcloud.dxf.plan_sync import sync_enabled, sync_result_with_plan

        key = self.assistant_level_key(level_id)
        plan = AssistantService(self.project_dir, key, mode=self.mode).queue.view(without).stored
        history = History.load(self.project_dir, key)
        base = history.base_plan()
        if base is not None:
            result = apply_dxf_patch(result, base, plan, history.backend.diff(base, plan))
        if getattr(result, "mode", None) == "indoor" and sync_enabled():
            result, _report = sync_result_with_plan(result, plan)
        return result

    def assistant_export_ready(self, level_id: str | None) -> bool:
        """True when the AI assistant's export can run on the existing result: the clean (ortho) plan of the level is
        cached and the point source exists. Otherwise the assistant runs the full computation ("Compute everything")."""
        las = self.las_path
        if las is None or not Path(las).is_file():
            return False
        try:
            return (self.plan_cache_dir(level_id, "ortho") / "result.json").is_file()
        except Exception:  # noqa: BLE001
            return False

    def cached_result(self, level_id: str | None = None) -> DxfPlanResult | None:
        """Load cached vector plan from disk without recomputing (memoised by file stat)."""
        cache_dir = self.cache_dir(level_id)
        result_file = cache_dir / "result.json"
        if not result_file.is_file():
            return None
        stat = result_file.stat()
        key = (stat.st_mtime_ns, stat.st_size)
        memo = self._result_memo.get(str(cache_dir))
        if memo is not None and memo[0] == key:
            return memo[1]
        try:
            result = load_cached_result(cache_dir)
        except Exception:
            return None
        self._result_memo[str(cache_dir)] = (key, result)
        return result

    def plan_result(self, level_id: str | None, variant: str = "pointcloud") -> DxfPlanResult | None:
        """Load one cached plan variant without generating it."""
        if variant == "pointcloud":
            return self.cached_result(level_id)
        cache_dir = self.plan_cache_dir(level_id, variant)
        result_file = cache_dir / "result.json"
        if not result_file.is_file():
            return None
        stat = result_file.stat()
        key = (stat.st_mtime_ns, stat.st_size)
        memo = self._result_memo.get(str(cache_dir))
        if memo is not None and memo[0] == key:
            return memo[1]
        try:
            result = load_cached_result(cache_dir)
        except Exception:
            return None
        self._result_memo[str(cache_dir)] = (key, result)
        return result

    def cached_payload(self, level_id: str | None = None, grid_size: int | None = None, *, language: str | None = None) -> dict[str, Any] | None:
        """Return browser vector payload for cached result, or None if cache missing.

        The culling grid defaults to geometry.vector_grid_size from config/dxf_export.yaml; ``language`` translates
        the texts like the DXF export (None = cached texts).
        """
        result = self.cached_result(level_id)
        if result is None:
            return None
        size = int(grid_size) if grid_size is not None else int(load_dxf_config().geometry.vector_grid_size)
        return vector_payload(result, grid_size=size, language=language)

    def plan_payload(self, level_id: str | None, variant: str = "pointcloud", grid_size: int | None = None, *,
                     language: str | None = None, without: list[str] | None = None) -> dict[str, Any] | None:
        """Return a browser payload for one cached plan variant without generating it (``language``: see cached_payload).

        The ortho plan shows the level's active AI assistant edits (``with_assistant_edits``; unchanged without them).
        ``without``: collected requests whose changes the user switched off in the view (:meth:`with_requests_hidden`)."""
        result = self.plan_result(level_id, variant)
        if result is None:
            return None
        if variant == "ortho" and without:
            result = self.with_requests_hidden(result, level_id, without)
        elif variant == "ortho":
            result = self.with_assistant_edits(result, level_id)
            try:  # the plan view shows what the DXF export writes: elements drawn from plan_model.json (DXF = IFC)
                from samcloud.dxf.plan_sync import plan_synced_result

                result, _report = plan_synced_result(result, self.plan_cache_dir(level_id, "ortho"), LOGGER)
            except Exception:  # noqa: BLE001 - the cached drawing stays a valid view
                pass
        size = int(grid_size) if grid_size is not None else int(load_dxf_config().geometry.vector_grid_size)
        return vector_payload(result, grid_size=size, language=language)

    def is_stale(self, level_id: str | None = None) -> bool:
        """Check whether cached vector plan differs from current settings."""
        cached = self.cached_result(level_id)
        if cached is None:
            return False

        if self.mode != cached.mode:
            return True

        current_profile = self.profile
        if current_profile is not None and cached.profile_name is not None and current_profile != cached.profile_name:
            return True

        cached_las = cached.fingerprint_inputs.get("las") if cached.fingerprint_inputs else None
        current_las = self.las_path
        if cached_las and current_las is not None and Path(str(cached_las[0])).resolve() != current_las.resolve():
            return True

        factor = float(self.state.scale.get("factor", 1.0))
        if not np.isclose(factor, cached.scale_factor, atol=1e-6):
            return True

        level_obj: Level | None = None
        if self.mode == "indoor":
            if level_id is not None:
                matched = next((lvl for lvl in self.state.levels if lvl["id"] == level_id), None)
                if matched is not None:
                    level_obj = _level_from_dict(matched)
            elif self.state.levels:
                matched = next((lvl for lvl in self.state.levels if lvl.get("checked", True)), self.state.levels[0])
                level_obj = _level_from_dict(matched)

            if level_obj is not None and cached.level_name != level_obj.name:
                return True

        header = self._las_header()
        origin = header[1] if header is not None else np.asarray(cached.frame.origin, dtype=np.float64)
        # Generation uses the LAS frame origin; without it every georeferenced cache would look stale.
        settings = plan_settings_for(self.state, level_obj, base_frame=Frame(origin), project_directory=self.project_dir)
        # Generation records the LAS provenance profile, so the fingerprint is compared against that.
        return pipeline_is_stale(cached, settings, level=level_obj, profile_name=None)

    def export_enabled(self, level_id: str | None = None, variant: str = "pointcloud") -> bool:
        """True only if cached plan exists, is fresh, and configuration is unblocked."""
        if self.blocked_message is not None:
            return False
        if self.profile_required:
            return False
        return self.plan_status(level_id, variant) == "ok"

    def segment_status(self, level_id: str | None, source: str | None = None) -> Literal["missing", "ok", "stale"]:
        """Return the cached segmentation freshness for the selected source without loading a model."""
        selected = source or self.state.segment_source
        try:
            from samcloud.ortho.segment import load_segment_result, segment_fingerprint

            result = load_segment_result(self.project_dir, self._resolve_level(level_id), selected)
            if result is None:
                return "missing"
            if result.is_stale:
                return "stale"
            return "ok" if result.fingerprint == segment_fingerprint(
                self.project_dir, level=self._resolve_level(level_id), source=selected
            ) else "stale"
        except Exception:
            return "stale"

    def plan_status(self, level_id: str | None, variant: str = "pointcloud") -> Literal["missing", "ok", "stale"]:
        """Return the cache freshness of a plan variant using only cache metadata and fingerprints."""
        result = self.plan_result(level_id, variant)
        if result is None:
            return "missing"
        if variant == "pointcloud":
            return "stale" if self.is_stale(level_id) else "ok"
        try:
            from dataclasses import replace as dataclass_replace
            from samcloud.ortho.plan import clean_plan_fingerprint, load_clean_plan_settings
            from samcloud.ortho.segment import load_segment_result

            settings = dataclass_replace(load_clean_plan_settings(), segment_source=self.state.segment_source)
            if load_segment_result(self.project_dir, self._resolve_level(level_id), self.state.segment_source) is None:
                settings = None
            current = clean_plan_fingerprint(self.project_dir, self._resolve_level(level_id), settings)
            if result.settings_fingerprint != current:
                return "stale"
            if result.mode == "indoor":
                from samcloud.bim.plan_model import plan_model_is_current

                # The BIM sidecar belongs to the clean plan: projects generated before it existed regenerate it.
                return "ok" if plan_model_is_current(self.plan_cache_dir(level_id, variant)) else "stale"
            return "ok"
        except Exception as error:
            if "segmentation" in str(error).lower():
                return "missing"
            return "stale"

    # -------------------------------------------------------------------------
    # Subprocess jobs (heavy work only through DxfJobRunner.start)
    # -------------------------------------------------------------------------

    def start_job(self, action: str, level_id: str | None = None, *, force: bool = False, assistant: bool = False,
                  review_open: bool = False) -> Any:
        """Launch background subprocess job via the runner.

        ``review_open`` (run_all only): continue the last AI review with the elements it left open.

        ``assistant`` (export only): the AI assistant's export after accept / undo - always the ortho plan, and a stale
        cached plan is exported as it is (``run_export(allow_stale_plan=True)``) instead of failing."""
        if action in {"levels", "prepare_levels", "run_all"}:  # may give the id of a storey to another one
            from samcloud.assistant.storeys import assistant_works

            if assistant_works(self.project_dir, self.state.levels):
                raise ValueError(t("assistant.agent.busy"))
        if self.blocked_message is not None:
            raise ValueError(self.blocked_message)
        splat_jobs.require_no_run(self.project_dir)
        if self.profile_required:
            raise ValueError(t("dxf_ui.errors.profile_required"))
        las = self.las_path
        if las is None or not Path(las).is_file():
            raise ValueError(t("dxf_ui.errors.no_las", action=action))
        if action not in {"preview", "align", "levels", "generate", "export", "export_ifc", "ortho", "segment", "clean_plan", "prepare_levels", "run_all"}:
            raise ValueError(t("dxf_ui.errors.unsupported_action", action=action))
        if action in GPU_ACTIONS:
            splat_jobs.require_idle()
        options: dict[str, Any] = {}
        if action in {"segment", "clean_plan", "run_all"}:
            options["source"] = self.state.segment_source
        if action == "run_all":
            options["variant"] = "ortho"
            if review_open:
                options["ai_review_fresh"] = "open"
            if self.mode == "indoor":
                options["refresh_levels"] = True  # same storey decision as the automatic export
        elif action == "export" and assistant:
            options["variant"] = "ortho"
            options["assistant"] = True
        elif action == "export":
            options["variant"] = self.state.plan_variant
        return self.runner.start(action, las=las, level=level_id, mode=self.mode, force=force, **options)

    def exported_clean_dxf(self, level_id: str | None) -> Path:
        suffix = "site" if level_id is None else sanitize_dxf_name(self.level_label(level_id))
        return self.project_dir / "products" / "dxf" / "export" / f"{sanitize_dxf_name(self.project_dir.name)}_{suffix}_clean.dxf"

    def export_misses_assistant_edits(self, level_id: str | None = None) -> bool:
        """True when the level's exported clean DXF is older than its assistant edits (edits.json / state.json)."""
        from samcloud.dxf.assistant_hooks import edits_newer_than

        exported = self.exported_clean_dxf(level_id)
        return exported.is_file() and edits_newer_than(self.project_dir, "site" if level_id is None else str(level_id), exported)

    def export_outdated(self, level_id: str | None, view: str) -> bool:
        """True when the level's written file of a view ("plan" = DXF, "ifc") misses the current plan (drone projects: the
        computed scene) or its edits (file times and the IFC manifest only). Without a written file there is nothing
        outdated."""
        from samcloud.bim import ui_data as bim_ui_data
        from samcloud.dxf.assistant_hooks import edits_newer_than

        key = self.assistant_level_key(level_id)
        if view == "ifc":
            exported = bim_ui_data.find_ifc(self.project_dir, key)
            if exported is not None and not self.uses_environment_chain and self.ifc_export_status(key) == "stale":
                return True
        else:
            exported = self.outdoor_export_files().get("dxf") or self.exported_clean_dxf(level_id)
            if exported.is_file() and not self.uses_environment_chain:
                cache = self.plan_cache_dir(level_id, "ortho")
                plans = [path for name in ("result.json", "plan_model.json") if (path := cache / name).is_file()]
                if any(path.stat().st_mtime_ns > exported.stat().st_mtime_ns for path in plans):
                    return True
        if exported is not None and exported.is_file() and self.uses_environment_chain:
            scene = self.project_dir / "products" / "environment" / "cache" / "scene.pkl"
            # a running chain writes the scene minutes before it publishes the files
            if scene.is_file() and scene.stat().st_mtime_ns > exported.stat().st_mtime_ns and not self.environment_running():
                return True
        return exported is not None and exported.is_file() and edits_newer_than(self.project_dir, key, exported)

    def export_language_outdated(self, level_id: str | None = None) -> bool:
        """True when the level's exported clean DXF was written in another (known) language than the current UI language."""
        current = dxf_text_language()
        if current is None:
            return False
        exported = self.exported_clean_dxf(level_id)
        recorded = exported_file_language(self.project_dir, exported) if exported.is_file() else None
        return recorded is not None and recorded != current

    def relabel_uncached_exports(self, language: str | None = None) -> list[str]:
        """Translate exported DXFs without a clean plan cache into ``language`` (default: UI language); returns level keys.

        Only files with a recorded language (``<file>.lang.json`` or ``last_export.json``) are rewritten, like
        ``sync_export_language`` leaves exports without a recorded language alone.
        """
        language = language or dxf_text_language()
        if language is None or (self.uses_environment_chain and self.environment_running()):
            return []  # the environment chain may be publishing its DXF right now
        from samcloud.share.project import relabel_uncached_dxfs

        return relabel_uncached_dxfs(self.project_dir, language, only_known=True)

    def sync_export_language(self) -> bool:
        """Re-run only the export step when the last export was written in another language than the current UI language.

        Uses the variant and level recorded in ``last_export.json``; exports without a recorded language (made before
        the DXF language feature) are left alone. Exported DXFs without a clean plan cache (e.g. the drone
        ``*_Site_clean.dxf``) cannot be exported again: when their language is recorded they are relabelled in place
        first (cheap, no job).
        Returns True when an export job was started (shown like any export run).
        """
        current = dxf_text_language()
        if current is not None:
            self.relabel_uncached_exports(current)
        manifest = self.last_export() or {}
        recorded = manifest.get("language")
        if current is None or recorded is None or recorded == current:
            return False
        if self.uses_environment_chain or self.blocked_message is not None or self.profile_required or self.runner.is_running():
            return False
        if splat_jobs.command_line_run(self.project_dir):
            return False
        las = self.las_path
        if las is None or not Path(las).is_file():
            return False
        variant = str(manifest.get("variant") or "pointcloud")
        level = manifest.get("level")
        targets = [str(level)] if level is not None else (self.review_targets() if self.mode == "indoor" else [None])
        if not targets or not all(self.plan_status(target, variant) == "ok" for target in targets):
            return False
        self.runner.start("export", las=las, level=None if level is None else str(level), mode=self.mode, variant=variant, language=current)
        return True

    def ifc_export_status(self, level_key: str | None) -> Literal["missing", "fresh", "stale"]:
        """Freshness of the level's IFC export (products/bim/<level>/export.json vs plan_model.json)."""
        if level_key is None:
            level_key = "site" if self.mode == "outdoor" else None
        if level_key is None:
            return "missing"
        return _ifc_export_status(self.project_dir, level_key)

    def start_environment_job(self, rerun_all: bool = False, *, review_open: bool = False) -> dict[str, Any]:
        """Start the outdoor environment chain in a background subprocess (one per project)."""
        from samcloud.drone.env_job import start_environment_job

        if self.blocked_message is not None:
            raise ValueError(self.blocked_message)
        splat_jobs.require_no_run(self.project_dir)
        splat_jobs.require_idle()
        try:
            return start_environment_job(self.project_dir, rerun_all, **({"ai_review_fresh": "open"} if review_open else {}))
        except RuntimeError as error:
            raise ValueError(t("dxf_ui.errors.environment_running")) from error

    def environment_status(self) -> dict[str, Any]:
        """Merged job + state.json status of the environment chain (files only, cheap)."""
        from samcloud.drone.env_job import environment_job_status

        return environment_job_status(self.project_dir)

    def environment_running(self) -> bool:
        """Whether the environment chain job of this project is running."""
        from samcloud.drone.env_job import is_environment_job_running

        return is_environment_job_running(self.project_dir)

    def compute_card_rows(self, level_id: str | None) -> dict[str, Any]:
        """Status lines of the compute card.

        Outdoor drone projects: ``{"kind": "environment", "rows": [(step, status, detail)], "qa": {...} | None}``;
        everything else: ``{"kind": "classic", "rows": [(step_key, cache_status)]}`` with the ortho/segmentation/clean
        plan/(refine)/export/IFC lines the indoor workflow always showed.
        """
        if self.uses_environment_chain:
            status = self.environment_status()
            rows = [(item["name"], item["status"], _environment_detail(item)) for item in status["steps"]]
            return {"kind": "environment", "rows": rows, "qa": status["qa"], "status": status}
        from samcloud.bim import ui_data as bim_ui_data

        ifc = bim_ui_data.ifc_status(self.project_dir, "site" if level_id is None else level_id)
        rows = [
            ("ortho", self.ortho_status(level_id)),
            ("segmentation", self.segment_status(level_id)),
            ("clean_plan", self.plan_status(level_id, "ortho")),
        ]
        if self.mode == "indoor":
            from samcloud.dxf.jobs import refine_openings_status

            try:
                refine = refine_openings_status(self.project_dir, level_id)
            except Exception:  # noqa: BLE001 - an unreadable cache counts as stale in the checklist
                refine = "stale"
            rows.append(("refine", "ok" if refine == "fresh" else refine))
        export_status = self.plan_status(level_id, "ortho")
        outdated = export_status == "ok" and (self.export_language_outdated(level_id) or self.export_misses_assistant_edits(level_id))
        rows.append(("export", "stale" if outdated else export_status))
        rows.append(("ifc", "ok" if ifc == "fresh" else ifc))
        return {"kind": "classic", "rows": rows}

    def outdoor_export_files(self) -> dict[str, Path]:
        """Published outdoor exports (keys ``dxf``, ``ifc``) of a drone project; empty for indoor projects."""
        if self.mode != "outdoor":
            return {}
        found: dict[str, Path] = {}
        export_dir = self.project_dir / "products" / "dxf" / "export"
        dxf = sorted(export_dir.glob(f"*{self.level_label(None)}*clean.dxf")) if export_dir.is_dir() else []
        if dxf:
            found["dxf"] = dxf[-1]
        from samcloud.bim import ui_data as _bim_ui_data

        ifc = _bim_ui_data.find_ifc(self.project_dir, "site")
        if ifc is not None:
            found["ifc"] = ifc
        return found

    def dxf_preview_path(self) -> Path | None:
        """Target ``preview.png`` next to the published outdoor DXF; None for indoor projects or without a DXF."""
        dxf = self.outdoor_export_files().get("dxf")
        return None if dxf is None else dxf.parent / "preview.png"

    def dxf_preview_svg_path(self) -> Path | None:
        """Target ``preview.svg`` (vector preview) next to the published outdoor DXF; None without a DXF."""
        png = self.dxf_preview_path()
        return None if png is None else png.with_name("preview.svg")

    def cancel_job(self) -> None:
        """Signal background job to cancel and terminate process if needed."""
        self.runner.cancel()

    def job_status(self) -> dict[str, Any]:
        """Poll and return current subprocess job status."""
        return self.runner.status()

    def is_running(self) -> bool:
        """Check whether a DXF background job is currently running."""
        return self.runner.is_running()

    def log_tail(self, n: int = 50) -> list[str]:
        """Return the latest lines from products/dxf/job.log."""
        return self.runner.log_tail(n)

    # -------------------------------------------------------------------------
    # Review helpers (cheap reads of cached data and settings, no generation)
    # -------------------------------------------------------------------------

    def level_label(self, level_id: str | None) -> str:
        """Display name of a level id, or 'Site' for outdoor/None."""
        if level_id is None:
            return "Site"
        matched = next((lvl for lvl in self.state.levels if lvl["id"] == level_id), None)
        return str(matched["name"]) if matched is not None else str(level_id)

    def level_display_label(self, level_id: str | None) -> str:
        """Level name for UI text: like level_label, but 'Site' is translated (level_label also feeds file names)."""
        if level_id is None:
            return t("dxf_ui.level.site")
        return self.level_label(level_id)

    def review_targets(self) -> list[str | None]:
        """Level ids offered in the DXF review: checked levels (indoor) or [None] for the outdoor site."""
        if self.mode == "indoor":
            return [str(lvl["id"]) for lvl in self.checked_levels()]
        return [None]

    def stale_levels(self) -> list[str]:
        """Display names of review targets whose cached DXF preview no longer matches the settings."""
        return [self.level_display_label(level_id) for level_id in self.review_targets() if self.is_stale(level_id)]

    def stale_ortho_levels(self) -> list[str]:
        """Display names of review targets whose cached orthophoto exists but is stale."""
        return [self.level_display_label(level_id) for level_id in self.review_targets() if self.ortho_status(level_id) == "stale"]

    def stale_banner_messages(self) -> list[str]:
        """Human-readable messages for the stale banner covering DXF and orthophoto staleness."""
        messages: list[str] = []
        dxf_stale = self.stale_levels()
        if dxf_stale:
            messages.append(t("dxf_ui.stale.dxf", levels=", ".join(dxf_stale)))
        ortho_stale = self.stale_ortho_levels()
        if ortho_stale:
            messages.append(t("dxf_ui.stale.ortho", levels=", ".join(ortho_stale)))
        segment_stale = [self.level_display_label(level_id) for level_id in self.review_targets() if self.segment_status(level_id) == "stale"]
        if segment_stale:
            messages.append(t("dxf_ui.stale.segment", levels=", ".join(segment_stale)))
        clean_stale = [self.level_display_label(level_id) for level_id in self.review_targets() if self.plan_status(level_id, "ortho") == "stale"]
        if clean_stale:
            messages.append(t("dxf_ui.stale.clean", levels=", ".join(clean_stale)))
        return messages

    def stale_banner_text(self) -> str | None:
        """Combined message explaining which cached results (DXF and/or orthophoto) are stale."""
        messages = self.stale_banner_messages()
        if not messages:
            return None
        return t("dxf_ui.stale.banner", messages=t("dxf_ui.stale.joiner").join(messages))

    def all_exports_enabled(self) -> bool:
        """True when every review target has a fresh cached preview, so a batch export can run."""
        targets = self.review_targets()
        return bool(targets) and all(self.export_enabled(level_id) for level_id in targets)

    def background_path(self, level_id: str | None, source: str) -> Path | None:
        """Return the cached orthographic background PNG for 'rgb' or 'classes', if present."""
        if source not in ("rgb", "classes"):
            raise ValueError("Background source must be 'rgb' or 'classes'")
        path = self.cache_dir(level_id) / ("background_rgb.png" if source == "rgb" else "background_classes.png")
        return path if path.is_file() else None

    # -------------------------------------------------------------------------
    # Orthophoto inspection and cached artifacts (cheap, never computes or builds)
    # -------------------------------------------------------------------------

    def _resolve_level(self, level_id: str | None) -> Level | None:
        """Resolve a level ID to a Level dataclass instance, or None for outdoor / site."""
        if self.mode != "indoor":
            return None
        if level_id is None:
            if self.state.levels:
                checked = next((lvl for lvl in self.state.levels if lvl.get("checked", True)), self.state.levels[0])
                return _level_from_dict(checked)
            return None
        if level_id == "site":
            return None
        matched = next((lvl for lvl in self.state.levels if lvl["id"] == level_id), None)
        return _level_from_dict(matched) if matched is not None else None

    def ortho_dir(self, level_id: str | None = None) -> Path:
        """Return products/ortho/<level id or site>/ (not created)."""
        from samcloud.ortho.build import ortho_output_dir

        level_obj = self._resolve_level(level_id)
        if level_obj is not None:
            return ortho_output_dir(self.project_dir, level_obj)
        if level_id is not None and level_id != "site" and self.mode == "indoor":
            return self.project_dir / "products" / "ortho" / str(level_id)
        return ortho_output_dir(self.project_dir, None)

    def ortho_version(self, level_id: str | None = None) -> str:
        """Short token that changes whenever the cached orthophoto on disk changes (for browser cache busting)."""
        fingerprint_file = self.ortho_dir(level_id) / "fingerprint.txt"
        if not fingerprint_file.is_file():
            return "none"
        stat = fingerprint_file.stat()
        return f"{stat.st_mtime_ns:x}-{stat.st_size:x}"

    def ortho_result(self, level_id: str | None = None) -> OrthoResult | None:
        """Load cached orthophoto result from disk without recomputing (memoised by file stat)."""
        target_dir = self.ortho_dir(level_id)
        fingerprint_file = target_dir / "fingerprint.txt"
        if not fingerprint_file.is_file():
            return None
        stat = fingerprint_file.stat()
        key = (stat.st_mtime_ns, stat.st_size)
        memo = self._ortho_result_memo.get(str(target_dir))
        if memo is not None and memo[0] == key:
            return memo[1]
        try:
            from samcloud.ortho.build import load_ortho_result

            result = load_ortho_result(target_dir)
        except Exception:
            return None
        if result is not None:
            self._ortho_result_memo[str(target_dir)] = (key, result)
        return result

    def ortho_status(self, level_id: str | None = None) -> Literal["missing", "ok", "stale"]:
        """Check whether cached orthophoto is missing, up to date, or stale compared to current settings.

        Cheap by design: checks file stats only and never builds anything or scans the full point cloud.
        """
        target_dir = self.ortho_dir(level_id)
        fingerprint_file = target_dir / "fingerprint.txt"
        ortho_image = target_dir / "ortho.png"
        if not fingerprint_file.is_file() or not ortho_image.is_file():
            return "missing"
        try:
            stored_fingerprint = fingerprint_file.read_text(encoding="utf-8").strip()
        except OSError:
            return "missing"
        if not stored_fingerprint:
            return "missing"

        point_source = self.las_path if self.las_is_custom else project_point_source(self.project_dir)
        if point_source is None or not point_source.is_file():
            return "stale"

        level_obj = self._resolve_level(level_id)

        existing_result = self.ortho_result(level_id)

        def _get_result_data(key: str) -> Any:
            if existing_result is not None:
                stats = getattr(existing_result, "stats", None)
                if isinstance(stats, dict) and key in stats:
                    return stats[key]
            json_file = target_dir / "ortho.json"
            if json_file.is_file():
                try:
                    payload = json.loads(json_file.read_text(encoding="utf-8"))
                    if isinstance(payload, dict) and key in payload:
                        return payload[key]
                except Exception:
                    pass
            return None

        header = self._las_header()
        origin: np.ndarray | None = header[1] if header is not None else None
        if origin is None:
            cached_info = self._load_las_info_cache()
            if cached_info and "bounds_min" in cached_info:
                origin = np.round(np.asarray(cached_info["bounds_min"], dtype=np.float64)).astype(np.float64)
            else:
                frame_data = _get_result_data("frame")
                if isinstance(frame_data, dict) and "origin" in frame_data:
                    origin = np.asarray(frame_data.get("origin", [0.0, 0.0, 0.0]), dtype=np.float64)
                else:
                    origin = np.zeros(3, dtype=np.float64)

        frame = plan_settings_for(self.state, level_obj, base_frame=Frame(origin), project_directory=self.project_dir).frame
        config = ortho_config_for(self.state)

        sparse_model: Path | None = None
        sparse_model_val = _get_result_data("sparse_model_used")
        if sparse_model_val:
            model_candidate = Path(str(sparse_model_val))
            if model_candidate.is_dir():
                sparse_model = model_candidate

        try:
            from samcloud.ortho.build import ortho_fingerprint

            current_fingerprint = ortho_fingerprint(
                self.project_dir,
                level=level_obj,
                config=config,
                frame=frame,
                point_source=point_source,
                sparse_model=sparse_model,
            )
        except Exception:
            return "stale"

        return "ok" if current_fingerprint == stored_fingerprint else "stale"

    def ortho_file(self, level_id: str | None, kind: str) -> Path | None:
        """Return the path to a cached orthophoto artifact, or None if not cached.

        Kind must be one of: 'preview', 'jpg8000', 'jpg4096', 'png', 'pgw', 'json'.
        """
        valid_kinds = {"preview", "jpg8000", "jpg4096", "png", "pgw", "json"}
        if kind not in valid_kinds:
            raise ValueError(f"Unsupported ortho file kind '{kind}'. Valid kinds: {', '.join(sorted(valid_kinds))}")
        target_dir = self.ortho_dir(level_id)
        if kind == "preview":
            candidate = target_dir / "preview.jpg"
        elif kind == "jpg8000":
            candidate = target_dir / "ortho_8000.jpg"
        elif kind == "jpg4096":
            candidate = target_dir / "ortho_4096.jpg"
        elif kind == "png":
            candidate = target_dir / "ortho.png"
        elif kind == "json":
            candidate = target_dir / "ortho.json"
        elif kind == "pgw":
            world = target_dir / "ortho.pgw"
            local_world = target_dir / "ortho_local.pgw"
            candidate = world if world.is_file() else local_world
        else:
            return None
        return candidate if candidate.is_file() else None

    def layer_settings(self) -> list[dict[str, Any]]:
        """Effective per-layer mode and z band for the current project mode (defaults plus project overrides)."""
        overrides = self.state.overrides.get("layers", {}) or {}
        rows: list[dict[str, Any]] = []
        for layer in load_layer_config().for_project_mode(self.mode):  # type: ignore[arg-type]
            entry = overrides.get(layer.name, {})
            z_band = entry.get("z_band", list(layer.z_band) if layer.z_band is not None else None)
            rows.append(
                {
                    "name": layer.name,
                    "mode": str(entry.get("mode", layer.mode)),
                    "z_band": None if z_band is None else [float(z_band[0]), float(z_band[1])],
                    "default_mode": layer.mode,
                    "default_z_band": None if layer.z_band is None else [float(layer.z_band[0]), float(layer.z_band[1])],
                    "overridden": bool(entry),
                }
            )
        return rows

    def set_layer_mode(self, layer_name: str, mode: str) -> None:
        """Override a layer's extraction mode; cut_band without a band gets DEFAULT_CUT_BAND."""
        if mode not in LAYER_MODES:
            raise ValueError(t("dxf_ui.errors.unsupported_layer_mode", mode=mode))
        current = next((row for row in self.layer_settings() if row["name"] == layer_name), None)
        if current is None:
            raise ValueError(t("dxf_ui.errors.unknown_layer", layer=layer_name))
        z_band = DEFAULT_CUT_BAND if mode == "cut_band" and current["z_band"] is None else None
        self.set_layer_override(layer_name, z_band=z_band, mode=mode)

    def set_layer_z_band(self, layer_name: str, lower: float, upper: float) -> None:
        """Override a layer's height band in metres above the level floor."""
        low, high = float(lower), float(upper)
        if not (np.isfinite(low) and np.isfinite(high)) or low >= high:
            raise ValueError(t("dxf_ui.errors.z_band_order"))
        self.set_layer_override(layer_name, z_band=(low, high))

    def reset_layer_override(self, layer_name: str) -> None:
        """Drop a project-level layer override so the global dxf_layers.yaml values apply again."""
        layers = self.state.overrides.setdefault("layers", {})
        if layers.pop(layer_name, None) is not None:
            save_state(self.project_dir, self.state)

    def last_export(self) -> dict[str, Any] | None:
        """Summary of the last successful export job (files and audit result), if any."""
        path = export_manifest_path(self.project_dir)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def snapshot_directory(self) -> Path:
        """Folder for review snapshots: products/dxf/snapshots/."""
        return self.project_dir / "products" / "dxf" / "snapshots"

    def save_snapshot(
        self,
        level_id: str | None,
        image_source: str = "rgb",
        image_opacity: float = 1.0,
        dxf_opacity: float = 1.0,
        hidden_layers: list[str] | tuple[str, ...] = (),
        variant: str = "pointcloud",
        use_ortho_background: bool = False,
    ) -> Path:
        """Write a PNG of the cached review (background + DXF) with the same compositing as the canvas."""
        result = self.plan_result(level_id, variant)
        if result is None:
            raise ValueError(t("dxf_ui.errors.no_cached_plan"))
        png = result.background.rgb_png if image_source == "rgb" else result.background.class_png
        png = png or result.background.rgb_png or result.background.class_png
        image: np.ndarray | None = None
        if use_ortho_background:
            ortho = self.ortho_file(level_id, "png")
            if ortho is not None:
                decoded = cv2.imread(str(ortho), cv2.IMREAD_COLOR)
                if decoded is not None:
                    image = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        if png is not None:
            if image is None:
                decoded = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
                if decoded is not None:
                    image = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        if image is None:
            min_x, min_y, max_x, max_y = result.background.bounds
            width = 1600
            height = max(1, int(round(width * max(1e-3, max_y - min_y) / max(1e-3, max_x - min_x))))
            image = np.zeros((height, width, 3), dtype=np.uint8)
            image[:] = REVIEW_BACKGROUND
            image_opacity = 0.0
        hidden = set(hidden_layers)
        visible = replace(result, layers={name: entities for name, entities in result.layers.items() if name not in hidden})
        height, width = image.shape[:2]
        overlay_rgba = render_dxf_rgba(visible, size=(width, height))
        merged = composite(image, overlay_rgba, image_opacity, dxf_opacity, background=REVIEW_BACKGROUND)
        directory = self.snapshot_directory()
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        target = directory / f"{sanitize_dxf_name(self.level_label(level_id))}_{stamp}.png"
        success, encoded = cv2.imencode(".png", cv2.cvtColor(merged, cv2.COLOR_RGB2BGR))
        if not success:
            raise RuntimeError(t("dxf_ui.errors.png_encoding_failed"))
        temporary = target.with_name(f".{target.name}.tmp")
        temporary.write_bytes(encoded.tobytes())
        temporary.replace(target)
        return target
