# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Persistent DXF project state and mapping to plan settings."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

from samcloud.dxf.alignment import AlignmentResult
from samcloud.dxf.config import DxfExportConfig, load_dxf_config
from samcloud.dxf.las_source import Frame
from samcloud.dxf.layers import LayerConfig, LayerDefinition, load_layer_config
from samcloud.dxf.levels import LEVELS_DETECTOR_VERSION, Level
from samcloud.dxf.pipeline import PlanSettings
from samcloud.dxf.scale import ScaleState

if TYPE_CHECKING:
    from samcloud.ortho.config import OrthoConfig

DEFAULT_VIEW: dict[str, Any] = {
    "side_axis": "x",
    "slab_center": None,
    "slab_thickness": None,
    "image_source": "rgb",
    "image_opacity": 1.0,
    "dxf_opacity": 1.0,
    "coordinates": "local",
    "wall_centerlines": True,
    "door_swing_arc": False,
    "background_source": "topview",
}

DEFAULT_SCALE: dict[str, Any] = {
    "factor": 1.0,
    "source": "none",
    "status_text": "No scale adjustment applied.",
}

DEFAULT_ORTHO: dict[str, Any] = {
    "pixel_size_outdoor": None,
    "pixel_size_indoor": None,
    "max_side": None,
    "cut_below_ceiling": None,
}


@dataclass
class DxfProjectState:
    """Serializable DXF settings and analysis results persisted per project."""

    mode_override: str | None = None
    profile_name: str | None = None
    scale: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_SCALE))
    alignment: dict[str, Any] | None = None
    levels: list[dict[str, Any]] = field(default_factory=list)
    view: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_VIEW))
    overrides: dict[str, Any] = field(default_factory=lambda: {"cell_size": None, "layers": {}})
    ortho: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_ORTHO))
    segment_source: str = "combined"
    plan_variant: str = "pointcloud"
    # Source-to-local frame origin the alignment and the storey heights were measured in (see resolve_frame_origin).
    frame_origin: list[float] | None = None
    # Where the stored storeys come from: {"source": "detected" | "user", "cloud": [size, mtime_ns] of the point cloud they
    # were detected from, "detector": LEVELS_DETECTOR_VERSION that found them}. None for states written before this was recorded (see samcloud.dxf.jobs.levels_redetect_reason).
    levels_meta: dict[str, Any] | None = None
    # The storeys an automatic re-detection replaced ({"levels", "levels_meta", "reason", "replaced_at"}), kept for recovery.
    previous_levels: dict[str, Any] | None = None
    # Storeys whose assistant folder still has to be moved to products/assistant/deleted (see samcloud.assistant.storeys).
    levels_aside: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a clean JSON-serializable dictionary."""
        data = {
            "mode_override": self.mode_override,
            "profile_name": self.profile_name,
            "scale": dict(self.scale),
            "alignment": None if self.alignment is None else dict(self.alignment),
            "levels": [dict(level) for level in self.levels],
            "view": dict(self.view),
            "overrides": dict(self.overrides),
            "ortho": dict(self.ortho),
            "segment_source": self.segment_source,
            "plan_variant": self.plan_variant,
        }
        if self.frame_origin is not None:
            data["frame_origin"] = [float(value) for value in self.frame_origin]
        if self.levels_meta is not None:
            data["levels_meta"] = dict(self.levels_meta)
        if self.previous_levels is not None:
            data["previous_levels"] = dict(self.previous_levels)
        if self.levels_aside:
            data["levels_aside"] = list(self.levels_aside)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DxfProjectState:
        """Construct state from dictionary with backward-compatible defaults."""
        view = {**DEFAULT_VIEW, **data.get("view", {})}
        scale = {**DEFAULT_SCALE, **data.get("scale", {})}
        overrides = {"cell_size": None, "layers": {}, **data.get("overrides", {})}
        ortho = {**DEFAULT_ORTHO, **data.get("ortho", {})}
        return cls(
            mode_override=data.get("mode_override"),
            profile_name=data.get("profile_name"),
            scale=scale,
            alignment=data.get("alignment"),
            levels=list(data.get("levels", [])),
            view=view,
            overrides=overrides,
            ortho=ortho,
            segment_source=str(data.get("segment_source", "combined")),
            plan_variant=str(data.get("plan_variant", "pointcloud")),
            frame_origin=_origin_list(data.get("frame_origin")),
            levels_meta=dict(data["levels_meta"]) if isinstance(data.get("levels_meta"), dict) else None,
            previous_levels=dict(data["previous_levels"]) if isinstance(data.get("previous_levels"), dict) else None,
            levels_aside=[str(level) for level in data.get("levels_aside") or []],
        )


LEVELS_DETECTED = "detected"
LEVELS_USER = "user"


def cloud_stamp(path: Path | str | None) -> list[int] | None:
    """[size, mtime_ns] of a point cloud file (a re-classified cloud is a new file), or None when it cannot be read."""
    if path is None:
        return None
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return [int(stat.st_size), int(stat.st_mtime_ns)]


def mark_levels_detected(state: DxfProjectState, las_path: Path | str | None) -> None:
    """Record that the stored storeys were just detected from ``las_path``."""
    state.levels_meta = {"source": LEVELS_DETECTED, "cloud": cloud_stamp(las_path), "detector": LEVELS_DETECTOR_VERSION}


def mark_levels_edited(state: DxfProjectState) -> None:
    """Record a user edit of the storeys (move, add, delete, rename, export selection): never replaced automatically."""
    meta = dict(state.levels_meta or {})
    meta["source"] = LEVELS_USER
    state.levels_meta = meta


def keep_previous_levels(project_dir: Path | str, reason: str) -> None:
    """Store the storeys about to be replaced in state.previous_levels (nothing a re-detection overwrites is lost)."""
    state = load_state(project_dir)
    state.previous_levels = {
        "levels": [dict(level) for level in state.levels],
        "levels_meta": None if state.levels_meta is None else dict(state.levels_meta),
        "reason": reason,
        "replaced_at": datetime.now(timezone.utc).isoformat(),
    }
    save_state(project_dir, state)


def _origin_list(value: Any) -> list[float] | None:
    """A stored frame origin as three finite floats, or None when absent or malformed."""
    try:
        origin = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    return origin if len(origin) == 3 and all(np.isfinite(origin)) else None


# A pinned origin farther than this from the cloud's own rounded minimum means the cloud itself was moved (georeferenced,
# re-scaled); the stored heights are stale then anyway and local float32 rasters need the fresh origin.
FRAME_ORIGIN_MAX_SHIFT_M = 50.0


def preview_frame_origin(project_dir: Path | str | None) -> np.ndarray | None:
    """Origin recorded in products/dxf/preview.npz: the frame run_align / run_levels measured their values in."""
    if project_dir is None:
        return None
    path = Path(project_dir) / "products" / "dxf" / "preview.npz"
    if not path.is_file():
        return None
    try:
        with np.load(path) as data:
            if "origin" not in data:
                return None
            origin = np.asarray(data["origin"], dtype=np.float64).reshape(-1)
    except Exception:
        return None
    return origin if origin.shape == (3,) and np.isfinite(origin).all() else None


def resolve_frame_origin(state: DxfProjectState, project_dir: Path | str | None, fresh_origin: np.ndarray | None) -> np.ndarray | None:
    """Return the local-frame origin a project's DXF jobs must use.

    The origin of a fresh cloud is its rounded bounding-box minimum. The alignment and the storey heights in the state are
    measured in that frame, so the frame must not move when the cloud is processed again: one stray point a metre below
    the floor rounds the minimum to the next metre and every stored floor / ceiling height would then be off by 1 m
    (the plan reads its wall, section and ceiling bands at the wrong heights). Order: the origin pinned in the state, the
    origin of the preview the levels were detected from, the fresh origin. A pinned or preview origin is only used while
    it lies within FRAME_ORIGIN_MAX_SHIFT_M of the fresh one; the storey clouds of a scan are pieces of one cloud and
    start anywhere in it, so a scan project always keeps its frame.
    """
    from samcloud.scan_cad.project import is_scan_project

    reach = np.inf if project_dir is not None and is_scan_project(project_dir) else FRAME_ORIGIN_MAX_SHIFT_M
    fresh = None if fresh_origin is None else np.asarray(fresh_origin, dtype=np.float64)
    candidates: list[np.ndarray] = []
    if state.frame_origin is not None:
        candidates.append(np.asarray(state.frame_origin, dtype=np.float64))
    if state.levels or state.alignment is not None:
        preview = preview_frame_origin(project_dir)
        if preview is not None:
            candidates.append(preview)
    for candidate in candidates:
        if fresh is None or float(np.max(np.abs(candidate - fresh))) <= reach:
            return candidate
    return fresh


def state_path(project_dir: Path | str) -> Path:
    """Return the state.json location under products/dxf/."""
    return Path(project_dir) / "products" / "dxf" / "state.json"


def load_state(project_dir: Path | str) -> DxfProjectState:
    """Load DXF project state from disk. Never computes anything."""
    path = state_path(project_dir)
    if not path.is_file():
        return DxfProjectState()
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
        return DxfProjectState.from_dict(content)
    except Exception:
        return DxfProjectState()


def save_state(project_dir: Path | str, state: DxfProjectState) -> Path:
    """Atomically persist DXF state to state.json using a temporary file and replace."""
    target = state_path(project_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(state.to_dict(), indent=2).encode("utf-8")
    descriptor, temp_path = tempfile.mkstemp(prefix=".state.", suffix=".tmp", dir=target.parent)
    try:
        with open(descriptor, "wb") as file:
            file.write(payload)
        for attempt in range(50):
            try:
                os.replace(temp_path, target)
                break
            except PermissionError:
                # A concurrent reader (GUI poll vs. job subprocess) briefly holds the file on Windows.
                if attempt == 49:
                    raise
                time.sleep(0.02)
    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise
    return target


def plan_settings_for(
    state: DxfProjectState,
    level: Level | dict[str, Any] | None = None,
    *,
    base_frame: Frame | None = None,
    origin: np.ndarray | None = None,
    project_directory: Path | None = None,
    config: DxfExportConfig | None = None,
    layer_config: LayerConfig | None = None,
) -> PlanSettings:
    """Construct PlanSettings from state scale, alignment, view and layer overrides."""
    factor = float(state.scale.get("factor", 1.0))
    if state.alignment is not None and "rotation" in state.alignment:
        rotation = np.asarray(state.alignment["rotation"], dtype=np.float64)
    else:
        rotation = np.eye(3, dtype=np.float64)

    if base_frame is not None:
        frame_origin = np.asarray(base_frame.origin, dtype=np.float64)
    elif origin is not None:
        frame_origin = np.asarray(origin, dtype=np.float64)
    else:
        frame_origin = np.zeros(3, dtype=np.float64)
    if base_frame is not None or origin is not None:
        # The frame the stored alignment and levels belong to wins over the origin re-derived from the current cloud.
        frame_origin = resolve_frame_origin(state, project_directory, frame_origin)

    frame = Frame(origin=frame_origin, scale_factor=factor, rotation=rotation)

    cell_size = state.overrides.get("cell_size")
    base_layers = layer_config or load_layer_config()
    layers_overrides = state.overrides.get("layers", {})
    if layers_overrides:
        from dataclasses import replace

        modified_layers: list[LayerDefinition] = []
        for layer in base_layers.layers:
            if layer.name in layers_overrides:
                override = layers_overrides[layer.name]
                z_band = override.get("z_band", layer.z_band)
                if isinstance(z_band, list):
                    z_band = tuple(z_band)
                mode = override.get("mode", layer.mode)
                modified_layers.append(replace(layer, z_band=z_band, mode=mode))
            else:
                modified_layers.append(layer)
        effective_layers = LayerConfig(tuple(modified_layers))
    else:
        effective_layers = base_layers

    wall_centerlines = bool(state.view.get("wall_centerlines", True))
    door_swing_arc = bool(state.view.get("door_swing_arc", False))

    return PlanSettings(
        frame=frame,
        config=config,
        layer_config=effective_layers,
        cell_size=cell_size,
        project_directory=Path(project_directory) if project_directory else None,
        wall_centerlines=wall_centerlines,
        door_swing_arc=door_swing_arc,
    )


def ortho_config_for(state: DxfProjectState, base_config: OrthoConfig | None = None) -> OrthoConfig:
    """Apply state ortho overrides with dataclasses.replace on load_ortho_config()."""
    if base_config is not None:
        config = base_config
    else:
        from samcloud.ortho.config import load_ortho_config

        config = load_ortho_config()
    ortho_dict = getattr(state, "ortho", {}) or {}

    updates: dict[str, Any] = {}
    if ortho_dict.get("pixel_size_outdoor") is not None:
        updates["pixel_size_outdoor"] = float(ortho_dict["pixel_size_outdoor"])
    if ortho_dict.get("pixel_size_indoor") is not None:
        updates["pixel_size_indoor"] = float(ortho_dict["pixel_size_indoor"])
    if ortho_dict.get("max_side") is not None:
        updates["max_side"] = int(ortho_dict["max_side"])
    if ortho_dict.get("cut_below_ceiling") is not None:
        updates["indoor"] = replace(config.indoor, cut_below_ceiling=float(ortho_dict["cut_below_ceiling"]))

    if updates:
        config = replace(config, **updates)
    return config
