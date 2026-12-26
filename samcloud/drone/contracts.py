# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Shared data contracts and config loader for the drone outdoor pipeline.

All geometry is in the project's local metric frame (metres, Z up).
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from shapely.geometry import LineString, Polygon

from samcloud.core.paths import CONFIG_DIRECTORY

logger = logging.getLogger(__name__)

# LAS class codes used by the outdoor chain (match config/classes.json + cyclone_codes.yaml)
GROUND = 2
LOW_VEGETATION = 3
MEDIUM_VEGETATION = 4
TREE = 5
BUILDING = 6
ROAD = 11
SEALED_TERRAIN = 71
SITE_WALL = 72
SIDEWALK = 73
CURB = 74
MANHOLE = 75
FENCE = 77
ROAD_MARKING = 82
PATH = 83
SHRUB = 94
TREE_TRUNK = 95
DOOR = 103
WINDOW = 104
ROOF_INCLINED = 144
ROOF_FLAT = 145

TIN_LABELS: dict[str, int] = {
    "terrain": 0,
    "road": 1,
    "sidewalk": 2,
    "path": 3,
    "lawn": 4,
    "step": 5,
}  # step: 1 cm vertical faces of terrain/curb steps (samcloud/terrain/steps.py)
PAVEMENT_KINDS = ("road", "sidewalk", "path")
Status = Literal["ok", "warning", "failed", "rejected"]


@dataclass(frozen=True)
class LocalFrame:
    """Local model in metres, with a translation to LV95 when referenced."""

    origin_lv95: tuple[float, float, float]  # E, N, H(LN02) of local (0,0,0)
    epsg: int | None = 2056
    vertical_datum: str = "LN02"
    units_per_metre: float = 1.0
    scale_source: str = ""
    scale_estimated: bool = False             # units_per_metre is an estimate (no evidence), see scale_source
    scale_uncertainty: float | None = None    # relative, for an estimate

    def to_lv95(self, xyz: np.ndarray) -> np.ndarray:
        """Local (...,3) -> LV95 E, N, H."""
        return np.asarray(xyz, dtype=np.float64) + np.asarray(
            self.origin_lv95, dtype=np.float64
        )

    def from_lv95(self, enh: np.ndarray) -> np.ndarray:
        """LV95 E, N, H (...,3) -> local."""
        return np.asarray(enh, dtype=np.float64) - np.asarray(
            self.origin_lv95, dtype=np.float64
        )


def frame_metadata(frame: LocalFrame) -> dict:
    """Coordinate metadata for exports and the environment report."""
    if frame.epsg is None:
        return {"coordinates": "LOCAL", "units_per_metre": frame.units_per_metre, "scale_source": frame.scale_source,
                **({"origin": list(frame.origin_lv95)} if any(frame.origin_lv95) else {}),
                **({"scale_estimated": True, "scale_uncertainty": frame.scale_uncertainty} if frame.scale_estimated else {})}
    return {"origin_lv95": list(frame.origin_lv95), "epsg": int(frame.epsg), "vertical_datum": frame.vertical_datum}


@dataclass
class Evidence:
    views: int = 0
    points: int = 0
    rmse: float | None = None
    notes: dict = field(default_factory=dict)


_POINTSET_FIELDS = (
    "xyz",
    "classes",
    "confidence",
    "margin",
    "view_count",
    "normals",
    "rgb",
    "adjusted",
)


@dataclass
class PointSet:
    """One classified cloud in local coords."""

    xyz: np.ndarray  # (N,3) float64
    classes: np.ndarray  # (N,) uint16 LAS codes
    confidence: np.ndarray | None = None  # (N,) float32 top1_conf
    margin: np.ndarray | None = None  # (N,) float32 top1-top2
    view_count: np.ndarray | None = None  # (N,) uint16
    normals: np.ndarray | None = None  # (N,3)
    rgb: np.ndarray | None = None  # (N,3) uint8
    adjusted: np.ndarray | None = None  # (N,) bool, point moved by a filter

    def subset(self, mask_or_idx) -> "PointSet":
        """Return a new PointSet with the rows selected by a bool mask or index array."""
        sel = np.asarray(mask_or_idx)
        kwargs = {}
        for name in _POINTSET_FIELDS:
            arr = getattr(self, name)
            kwargs[name] = None if arr is None else arr[sel]
        return PointSet(**kwargs)

    def __len__(self) -> int:
        return int(len(self.xyz))


@dataclass
class Plane:
    normal: np.ndarray  # (3,) unit
    d: float  # n.x + d = 0
    inliers: np.ndarray  # point indices into the PointSet it was fitted on
    rmse: float

    def distance(self, xyz: np.ndarray) -> np.ndarray:
        """Signed distance of points (...,3) to the plane."""
        return (
            np.asarray(xyz, dtype=np.float64)
            @ np.asarray(self.normal, dtype=np.float64)
            + self.d
        )


@dataclass
class FacadePlane(Plane):
    building_id: int = -1
    segment: LineString | None = None  # 2D footprint trace (local XY)
    z_min: float = 0.0
    z_max: float = 0.0


@dataclass
class RoofPlane(Plane):
    building_id: int = -1
    outline: Polygon | None = None  # 2D projection of the plane's support
    slope_deg: float = 0.0


@dataclass
class BuildingInstance:
    building_id: int
    point_indices: np.ndarray
    footprint: Polygon | None = None
    facades: list[FacadePlane] = field(default_factory=list)
    roof_planes: list[RoofPlane] = field(default_factory=list)
    status: Status = "ok"
    reason: str = ""


@dataclass
class BuildingModel:
    building_id: int
    lod: Literal["2.2", "1.3", "1.2"]
    vertices: np.ndarray  # (V,3) local
    faces: np.ndarray  # (F,3) int, outward normals
    face_roles: np.ndarray  # (F,) uint8: 0 ground, 1 wall, 2 roof
    status: Literal["ok", "lod1_fallback", "failed"]
    reason: str = ""
    rmse: float | None = None
    coverage: float | None = None
    heights: dict = field(default_factory=dict)  # eave, ridge, ground, etc.


@dataclass
class Opening:
    building_id: int
    facade_index: int
    kind: Literal["window", "door"]
    u0: float  # along facade segment (m from segment start)
    u1: float
    z0: float  # absolute heights (local Z)
    z1: float
    evidence: Evidence = field(default_factory=Evidence)
    status: Status = "ok"
    reason: str = ""


@dataclass
class PavementPolygon:
    pavement_id: int | str
    kind: Literal["road", "sidewalk", "path"]
    polygon: Polygon  # 2D local, valid
    evidence: Evidence = field(default_factory=Evidence)
    status: Status = "ok"
    reason: str = ""


@dataclass
class CurbAxis:
    curb_id: int
    points: np.ndarray  # (M,3) local, DP-thinned; z = curb top
    evidence: Evidence = field(default_factory=Evidence)
    status: Status = "ok"
    reason: str = ""
    foot_z: np.ndarray | None = (
        None  # (M,) road-side surface height per vertex (None = not analysed)
    )
    road_side: int = 0  # +1 road on the left of the axis direction, -1 right, 0 unknown
    gutter_width: float = 0.0  # gutter stone width (m); 0 = none
    gutter_measured: bool = (
        False  # True when the width was measured, False when assumed
    )
    flush: bool = False  # mostly flush with the surrounding surface
    flush_stations: int = 0  # stations lowered to the surface


@dataclass
class TreeInstance:
    tree_id: int
    trunk_xy: tuple[float, float]
    base_z: float
    height_m: float | None  # None = not measured, never guessed
    crown_diameter_m: float | None
    trunk_diameter_m: float | None
    point_indices: np.ndarray
    evidence: Evidence = field(default_factory=Evidence)
    status: Status = "ok"
    reason: str = ""
    # Crown shape fit (defaults keep old pickles / positional constructions valid).
    crown_shape: str = "ellipsoid"  # sphere|ellipsoid|cone|umbrella|cylinder
    crown_shape_status: str = (
        "assumed"  # "measured" (fitted) | "assumed" (too few crown points)
    )
    crown_base_z: float | None = None  # local Z of the crown base = trunk top
    crown_top_z: float | None = None
    crown_offset_xy: tuple[float, float] = (
        0.0,
        0.0,
    )  # crown centre minus trunk position
    trunk_measured: bool = (
        False  # True only for a circle fit that passed all trunk gates
    )
    crown_fit_residual: float | None = (
        None  # normalised profile residual of the chosen shape
    )
    # Robust trunk estimate from the trunk points when the strict circle fit fails (source "estimated"),
    # and the crown extent along local x / y (p2..p98 of the crown points).
    trunk_estimate_m: float | None = None
    crown_width_xy: tuple[float, float] | None = None
    # Measured crown profile rows (height fraction above the crown base, rx, ry, dx, dy) in m, see tree_fit.crown_profile;
    # trunk_base_n = trunk points of the lowest slice that placed trunk_xy (0 = not measured at the base).
    crown_profile: list | None = None
    trunk_base_n: int = 0


@dataclass
class ShrubInstance:
    shrub_id: int
    outline: Polygon
    height_m: float | None
    evidence: Evidence = field(default_factory=Evidence)
    status: Status = "ok"
    reason: str = ""
    base_rel_m: float = 0.0  # Body bottom above the terrain (a plant on a wall / planter); 0 = on the ground


@dataclass
class LabeledTin:
    vertices: np.ndarray  # (V,3) local
    triangles: np.ndarray  # (T,3) int
    labels: np.ndarray  # (T,) uint8, values from TIN_LABELS

    def _filter(self, keep: np.ndarray) -> "LabeledTin":
        tris = np.asarray(self.triangles)[keep]
        used, inverse = np.unique(tris.ravel(), return_inverse=True)
        return LabeledTin(
            vertices=np.asarray(self.vertices)[used],
            triangles=inverse.reshape(tris.shape).astype(
                np.asarray(self.triangles).dtype, copy=False
            ),
            labels=np.asarray(self.labels)[keep],
        )

    @staticmethod
    def _codes(names: tuple[str, ...]) -> list[int]:
        unknown = [n for n in names if n not in TIN_LABELS]
        if unknown:
            raise KeyError(f"unknown TIN label(s): {unknown}")
        return [TIN_LABELS[n] for n in names]

    def select(self, *label_names: str) -> "LabeledTin":
        """Keep triangles with these labels (vertices reindexed)."""
        return self._filter(np.isin(self.labels, self._codes(label_names)))

    def without(self, *label_names: str) -> "LabeledTin":
        """Keep triangles whose label is not in label_names (vertices reindexed)."""
        return self._filter(~np.isin(self.labels, self._codes(label_names)))


@dataclass
class QAEntry:
    category: str  # e.g. "opening", "tree", "building"
    element_id: str
    reason: str
    values: dict = field(default_factory=dict)


_DEFAULT_CONFIG: dict = {
    "class_codes": {"road_marking": 82, "path": 83, "custom_slots_start": 200},
    "boundary": {
        "mode": "camera_hull",
        "buffer_m": 10.0,
        "perimeter_path": None,
        "perimeter_buffer_m": 2.0,
    },
    "terrain": {
        # site-wall keys only; every other key keeps DEFAULT_GROUND_UNDER (samcloud/terrain/footprints.py)
        "ground_under_objects": {"cut_site_walls": True, "site_wall_band_m": 1.5},
        # Raised strips up the walls settled in the TIN before the walls take their bottoms (samcloud/outdoor_model/terrain.py)
        "wall_foot_settle": {
            "enabled": True,
            "band_m": 0.5,
            "spike_m": 0.3,
            "radius_m": 2.5,
        },
        # holes of the final ground surface (samcloud/terrain/holes.py HOLE_DEFAULTS)
        "holes": {
            "enabled": True,
            "small_area_m2": 4.0,
            "max_close_area_m2": 400.0,
            "tall_m": 2.0,
            "building_share": 0.4,
            "structure_min_area_m2": 10.0,
            "structure_min_tall_share": 0.5,
            "structure_min_density": 20.0,
            "steiner_spacing_m": 1.0,
        },
        "dsm_resolution_m": 0.10,
        "dtm_resolution_m": 0.25,
        "ground_filter": "auto",
        "csf": {
            "cloth_resolution_m": 0.5,
            "rigidness": 2,
            "class_threshold_m": 0.15,
            "iterations": 500,
            "time_step": 0.65,
        },
        "clean": {
            "enabled": True,
            "window_m": 5.0,
            "max_bump_m": 0.15,
            "max_bump_area_m2": 25.0,
            "tall_bump_m": 1.0,
            "tall_area_factor": 4.0,
            "grow_fraction": 0.25,
            "grow_margin_m": 1.0,
            "steep_slope": 1.0,
            "wall_min_length_m": 2.0,
            "protect_dilate_m": 0.5,
            "median_cells": 3,
        },
        "raised_ground": {
            "enabled": True,
            "min_raise_m": 0.25,
            "max_raise_m": 2.5,
            "min_area_m2": 2.0,
            "min_width_cells": 3,
            "density_share": 0.3,
            "max_cell_spread_m": 0.15,
            "max_slope": 0.35,
        },
        "smooth": {
            "enabled": True,
            "window_m": 2.0,
            "iterations": 3,
            "robust_scale_m": 0.08,
            "max_change_m": 0.06,
            # roads (samcloud/terrain/clean.py ROAD_SMOOTH)
            "road": {"window_m": 4.0, "iterations": 5, "robust_scale_m": 0.08, "max_change_m": 0.30},
        },
        "deviation": {
            "max_rms_pavement_m": 0.04,
            "max_rms_terrain_m": 0.06,
            "max_points": 400000,
        },
        "tin": {
            "constraint_buffer_m": 0.05,
            "min_angle_deg": 20,
            "max_steiner_per_edge": 50,
            "tolerance_m": 0.03,
            "tolerance_pavement_m": 0.02,
            "tolerance_terrain_m": 0.04,
            "initial_spacing_m": 2.0,
            "support_spacing_m": 0.50,
            "max_vertices": 60000,
            "max_refinement_rounds": 2,
        },
        "lawn_ground_percentile": 5.0,
        "lawn_ground_min_points": 4,
        "lawn_ground_max_lowering_m": 0.25,
        "lawn_min_excess_green": None,
        "manhole_ring_segments": 16,
        "manhole_below_m": 0.001,
        "step": {
            "enabled": True,
            "min_slope_deg": 60.0,
            "min_length_m": 1.0,
            "probe_m": 0.15,
            "min_jump_m": 0.04,
            "offset_m": 0.01,
            "min_run_m": 0.5,
            "sample_m": 0.25,
            "dtm_features": True,
            "wall_min_jump_m": 0.25,
            "curb_free_clear_m": 0.0,
        },
        "flush": {
            "enabled": True,
            "blend_m": 1.0,
            "probe_m": 0.15,
            "sample_m": 0.25,
            "step_clear_m": 0.05,
            "qa_tol_m": 0.01,
        },
    },
    "buildings": {
        "ransac_distance_m": 0.05,
        "region_growing": {
            "k": 16,
            "epsilon_m": 0.08,
            "min_points": 200,
            "normal_angle_deg": 10,
        },
        "footprint": {
            "method": "facade_arrangement",
            "grid_m": 0.25,
            "closing_m": 0.5,
            "facade_max_nz": 0.3,
            "facade_min_height_m": 0.5,
            "min_wall_height_m": 1.0,
            "line_bin_m": 0.05,
            "line_tolerance_m": 0.12,
            "direction_tolerance_deg": 15,
            "direction_snap_deg": 6,
            "min_direction_share": 0.08,
            "min_segment_m": 1.0,
            "max_gap_m": 1.5,
            "min_points_per_m": 8,
            "min_facade_lines": 1,
            "roof_edge_support": 0.3,
            "edge_direction_tolerance_deg": 8,
            "edge_direction_min_m": 4.0,
            "edge_direction_min_delta_deg": 10,
            "min_width_m": 0.5,
            "roof_edge_merge_m": 1.5,
            "smoothness_m": 0.6,
            "max_lines": 120,
            "reduce_min_area_m2": 1.0,
            "min_area_ratio": 0.5,
            "max_area_ratio": 1.3,
        },
        "facade_inset": {
            "enabled": True,
            "min_inset_m": 0.05,
            "max_inset_m": 0.8,
            "max_outset_m": 0.5,
            "eave_clearance_m": 0.3,
            "min_height_above_ground_m": 0.5,
            "max_normal_z": 0.3,
            "normal_tolerance_deg": 25,
            "corner_margin_m": 0.3,
            "min_edge_m": 1.0,
            "bin_m": 0.02,
            "layer_tolerance_m": 0.08,
            "min_points_per_m": 15,
            "min_coverage": 0.3,
            "min_wall_height_m": 1.0,
            "rotation_gain": 1.25,
            "max_rotation_deg": 10,
            "soffit_thickness_m": 0.2,
            "min_area_ratio": 0.6,
            "fold_short_edges": True,
        },
        "roof_slabs": {"enabled": True},
        "roof_form": {
            "enabled": True,
            "voxel_m": 0.1,
            "fill_max_m": 0.6,
            "min_confidence": 0.6,
            "axis_snap_deg": 5.0,
            "symmetry_deg": 5.0,
            "fit_tolerance_m": 0.02,
        },
        "green_roof": {
            "enabled": True,
            "reconstruct": False,
            "buffer_m": 0.5,
            "min_above_ground_m": 2.0,
            "cell_m": 0.5,
            "min_points_per_cell": 3,
            "max_cell_spread_m": 0.6,
            "roof_band_m": 1.0,
            "reference_radius_m": 3.0,
            "grow_step_m": 0.5,
            "min_patch_m2": 12.0,
            "min_patch_inside": 0.7,
            "min_area_m2": 1.0,
            "slab_share": 0.5,
        },
        "eaves": {
            "enabled": True,
            "parapet_mode": "element",
            "parapet_majority": 0.5,
            "parapet_hysteresis": 0.5,
            "default_parapet_width_m": 0.25,
            "corner_snap_m": 1.0,
            "line_tolerance_m": 0.12,
            "normal_tolerance_deg": 25,
            "max_normal_z": 0.3,
            "corner_margin_m": 0.3,
            "min_edge_m": 2.0,
            "bin_m": 0.5,
            "min_bin_points": 8,
            "top_rank": 5,
            "min_bin_share": 0.4,
            "flat_tolerance_m": 0.15,
            "min_flat_share": 0.5,
            "max_roof_range_m": 0.3,
            "min_raise_m": 0.15,
            "max_raise_m": 1.5,
            "max_fascia_m": 0.8,
            "parapet_width_m": 0.6,
            "min_parapet_width_m": 0.1,
            "dsm_support_m": 0.25,
        },
        "label_pruning_buffer_m": 2.5,
        "complexity_factor": 0.7,
        "max_seconds_per_building": 60,
        "roof": {
            "max_planes": 40,
            "min_plane_area_m2": 4.0,
            "inlier_tolerance_m": 0.08,
            "min_roof_height_m": 1.5,
            "region_simplify_m": 0.35,
            "step_simplify_m": 0.12,
            "outline_simplify_m": 0.3,
            "min_region_area_m2": 1.0,
            "min_feature_area_m2": 6.0,
            "min_step_m": 0.35,
            "merge_normal_deg": 4.0,
            "merge_offset_m": 0.15,
            "ridge_weld_m": 0.15,
            "max_slope_deg": 65.0,
            "cell_refit_tolerance_m": 0.2,
        },
        "dxf": {"coplanar_deg": 2.0},
        "roof_choice": {"enabled": True},
        "base": {
            "mode": "terrain",
            "embed_m": 0.02,
            "max_edge_m": 2.0,
            "follow_tol_m": 0.03,
        },
        "plausibility": {
            "min_width_m": 2.5,
            "min_area_m2": 10.0,
            "min_height_m": 2.5,
            "min_plane_area_m2": 4.0,
        },
        "regularize": {
            "angle_tol_deg": 12,
            "merge_offset_m": 0.3,
            "min_edge_m": 0.5,
            "ridge_tol_deg": 5,
            "flat_slope_deg": 5,
            "eave_tol_m": 0.15,
            "min_footprint_iou": 0.92,
            "max_rmse_increase_m": 0.03,
        },
        # straight roof steps, ridges and outline instead of the DSM raster staircase (samcloud/buildings/straighten.py)
        "straighten": {
            "enabled": True,
            "step_tolerance_m": 0.35,
            "outline_tolerance_m": 0.5,
            "min_segment_m": 0.8,
            "snap_deg": 15.0,
            "merge_offset_m": 0.2,
            "outline_merge_offset_m": 0.45,
            "max_shift_m": 0.6,
            "outline_max_shift_m": 0.7,
            "max_mean_shift_m": 0.25,
            "ridge_max_offset_m": 0.5,
            "direction_min_edge_m": 4.0,
            "direction_min_delta_deg": 10.0,
            "max_rmse_increase_m": 0.05,
            "straighten_outline": True,
            "ridge_share": 0.8,
            "ridge_max_outlier_m": 1.5,
            "ridge_part_min_m": 6.0,
        },
        # chimneys / flue pipes (samcloud/buildings/chimneys.py, DEFAULT_CHIMNEYS)
        "chimneys": {
            "enabled": True,
            "min_height_m": 0.5,
            "min_body_height_m": 0.6,
            "pipe_min_height_m": 1.0,
            "max_height_m": 5.0,
            "min_area_m2": 0.04,
            "min_fill": 0.55,
            "max_area_m2": 2.5,
            "max_side_m": 1.8,
            "max_aspect": 2.2,
            "height_ratio": 0.55,
            "pipe_max_m": 0.45,
            "opening_m": 2.5,
            "edge_m": 0.3,
            "max_count": 4,
            "foot_m": 0.2,
            "max_foot_ratio": 2.0,
            "min_roof_height_m": 1.5,
            "facade_pipes": True,
            "pipe_band_m": 0.8,
            "pipe_cell_m": 0.1,
            "pipe_bin_m": 0.25,
            "pipe_cover": 0.8,
            "pipe_start_m": 2.0,
            "pipe_above_roof_m": 1.0,
            "support_bin_m": 0.25,
            "min_support": 0.5,
        },
        # beams on a roof (samcloud/buildings/roof_beams.py) and canopies beside the facades (samcloud/buildings/canopies.py)
        "beams": {
            "enabled": True,
            "min_height_m": 0.25,
            "max_height_m": 1.5,
            "max_width_m": 0.8,
            "min_width_m": 0.1,
            "min_length_m": 2.0,
            "min_beam_length_m": 3.0,
            "merge_gap_m": 4.0,
            "min_aspect": 3.0,
            "opening_m": 1.5,
            "edge_clearance_m": 0.5,
            "parapet_share": 0.7,
            "max_top_spread_m": 0.25,
            "min_roof_height_m": 1.5,
        },
        "canopies": {
            "enabled": True,
            "max_projection_m": 6.0,
            "min_clearance_m": 2.0,
            "max_height_m": 6.5,
            "min_area_m2": 2.0,
            "min_touch_m": 1.0,
            "min_depth_m": 0.6,
            "min_roof_share": 0.5,
            "max_plane_rmse_m": 0.15,
            "max_slope_deg": 25.0,
            "max_wall_share": 0.3,
            "min_ground_share": 0.25,
            "thickness_m": 0.2,
            "column_max_size_m": 0.8,
            "column_min_height_share": 0.5,
            "min_column_points": 15,
            "open_parts": True,
        },
    },
    "openings": {
        "min_views": 3,
        "min_area_m2": 0.3,
        "max_area_m2": 12.0,
        "door_bottom_tolerance_m": 0.20,
        "window_min_sill_m": 0.40,
        "reference_strip_m": 0.5,
        "method": "grid",
        "context_radius_m": 1.0,
        "grid_m": 0.1,
        "hole_evidence": True,
        "min_window_points": 12,
        "pier_min_m": 0.2,
        "align_tolerance_m": 0.15,
        "mullion_min_m": 0.1,
        "mullion_share": 0.8,
        "min_piece_m": 0.4,
        "line_snap": True,
        "line_snap_m": 0.15,
        "line_max_depth_m": 0.35,
        "line_min_overlap": 0.5,
        "mullion_line_overlap": 0.6,
        "measure_reveal": False,
        "photo": {
            "enabled": True,
            "conf": 0.4,
            "pixel_m": 0.04,
            "max_image_px": 1400,
            "min_facade_m": 2.0,
            "min_facade_height_m": 1.5,
            "max_views": 4,
            "max_view_angle_deg": 65,
            "min_visible_share": 0.5,
            "min_pixels_per_m": 25,
            "occlusion_m": 0.4,
            "min_vote_share": 0.5,
            "min_photo_views": 2,
            "min_width_m": 0.4,
            "min_height_m": 0.4,
            "min_fill": 0.5,
            "evidence_window_points": 3,
            "evidence_hole_ratio": 0.6,
            "blank_min_density": 100.0,
            "veto": True,
            "veto_seen_share": 0.8,
            "veto_max_vote_share": 0.05,
            "align_columns": True,
            "min_gpu_gb": 6.0,
        },
        # One window grid per facade plane (samcloud/buildings/openings.py _regularize_planes)
        "regularize": True,
        "row_tolerance_m": 0.15,
        "column_tolerance_m": 0.15,
        "size_tolerance_m": 0.12,
    },
    # Rectified facade orthophotos and their windows / doors (samcloud/buildings/facade_ortho.py, facade_windows.py)
    "facade_ortho": {
        "enabled": True,
        "pixel_m": 0.02,
        "max_image_px": 4096,
        "max_views": 6,
        "max_view_angle_deg": 70,
        "min_visible_share": 0.3,
        "min_pixels_per_m": 20,
        "occlusion_m": 0.4,
        "sharpness": 4.0,
        "feather_px": 12,
        "privacy": True,
        "windows": {
            "enabled": True,
            "sam": True,
            "min_gpu_gb": 6.0,
            "cpu_fallback": True,
            "replace": "more_regular",
            # Window rules (samcloud.buildings.facade_windows.window_rules)
            "rule_min_m": 0.2,
            "rule_max_width_m": 6.0,
            "storey_margin_m": 0.3,
            "stack_gap_m": 0.15,
            "min_spacing_m": 0.05,
            "single_size_share": 0.4,
            "single_min_views": 3,
            "trust_regularity": 0.9,
        },
    },
    "vegetation": {
        "tree_min_height_m": 2.0,
        "tree_min_points": 200,
        "crown_triangles": {"min": 60, "max": 120, "max_measured": 140},
        "default_trunk_diameter_m": 0.30,
        "trunk_fallback": "allometric",
        "crown_per_trunk": 22.0,
        "shrub_raised_m": [0.5, 3.0],
        "shrub_lower_terrain": False,
        "shrub_pavement_margin_m": 1.0,
        "shrub_building_margin_m": 1.0,
        "crown": {
            "min_crown_points": 150,
            "slices": 12,
            "min_slice_points": 15,
            "base_radius_fraction": 0.2,
            "sphere_aspect_tol": 0.15,
            "margin": 0.15,
            "cone_rho": -0.6,
            "cylinder_aspect": 1.8,
            "cylinder_cv": 0.15,
            "envelope_percentile": 90.0,
            "umbrella_aspect": 0.6,
        },
        "trunk": {
            "max_rms_m": 0.03,
            "min_points": 20,
            "min_diameter_m": 0.05,
            "max_diameter_m": 2.0,
            "band_m": [0.5, 1.6],
            "search_radius_m": 1.0,
            "multi_band": {  # circle fit per height slice (360 camera sees the trunk from below)
                "enabled": True,
                "band_m": [0.3, 2.5],
                "slice_m": 0.3,
                "min_slice_points": 12,
                "min_slices": 3,
                "max_spread": 0.25,
            },
        },
    },
    "pavement": {
        "min_thickness_m": 0.10,
        "snap_tolerance_m": 0.01,
        "max_gap_overlap_cm2": 1.0,
        "snap_search_m": 0.15,
        "gap_tolerance_m": 0.15,
        "min_area_m2": 2.0,
        "outline": {
            "close_m": 0.25,
            "open_m": 0.10,
            "min_area_m2": 2.0,
            "min_hole_m2": 1.0,
            "simplify_m": 0.05,
        },
        # road polygons split along a height break (samcloud/environment/pavement.py ROAD_BREAK_DEFAULTS)
        "road_break": {"enabled": True, "cell_m": 0.5, "max_grade": 0.35, "min_drop_m": 0.25, "min_length_m": 3.0,
                       "curb_clear_m": 1.0},
        # path / sidewalk edges: geometric edge + smoothing (samcloud/environment/path_edges.py PATH_EDGE_DEFAULTS)
        "path_edges": {
            "enabled": True, "kinds": ["path", "sidewalk"], "station_m": 0.25, "band_m": 0.6, "along_m": 0.2, "bin_m": 0.1,
            "min_bin_points": 4, "min_side_bins": 3, "rough_ratio": 2.0, "min_rough_m": 0.01, "step_m": [0.02, 0.15],
            "step_noise": 3.0, "agree_window": 2, "agree_stations": 3, "agree_m": 0.15, "smooth_m": 0.6, "corner_deg": 35.0,
            "corner_m": 1.0, "clear_m": 0.5, "simplify_m": 0.05, "max_area_change": 0.2, "max_fixed_share": 0.5,
        },
        "edge_clean": {
            "enabled": True,
            "sliver_area_m2": 0.25,
            "sliver_width_m": 0.15,
            "island_max_area_m2": 1.0,
            "curb_snap_m": 0.12,
            "curb_bound_m": 0.10,
            "line_tolerance_m": 0.05,
            "max_boundary_shift_m": 0.25,
            "min_width_m": {"sidewalk": 1.0, "path": 0.8},
            "narrow_action": "widen",
            "gap_tolerance_m": 0.10,
        },
        # the ground under parked cars / machines / material takes the kind of its surroundings (samcloud/environment/pavement.py)
        "fill_under_objects": {
            "enabled": True,
            "classes": [91, 151, 180],
            "terrain_classes": [2, 3, 4, 94, 9],
            "close_m": 0.3,
            "grow_m": 0.2,
            "max_area_m2": 150.0,
            "max_fill_distance_m": 4.0,
            "occlusion_m": 0.8,
            "uniform_share": 0.7,
            "ring_m": 1.0,
            "curb_barrier_m": 0.05,
            "island_max_m2": 12.0,
            "island_visible_m2": 1.0,
            "island_touch_m": 0.15,
            "gap_share": 0.5,
            "gap_ring_m": 0.3,
        },  # Vehicle footprints bordered by pavement are closed
    },
    "surfaces": {
        "clean": {
            "close_m": 0.4,
            "open_m": 0.2,
            "min_area_m2": {"lawn": 4.0, "sidewalk": 2.0, "path": 2.0},
            "min_hole_m2": 2.0,
            "simplify_m": 0.10,
            "min_width_m": 0.6,
        }
    },
    "edges": {
        "enabled": True,
        "fit": {
            "min_radius_m": 1.0,
            "max_radius_m": 200.0,
            "tolerance_m": 0.05,
            "sample_m": 0.10,
            "tangent_deg": 10.0,
            "merge_deg": 3.0,
            "sagitta_m": 0.01,
            "curb_match_m": 0.12,
        },
        "dxf_curb_flat_z_m": 0.05,
        "image": {
            "enabled": True,
            "cell_m": 0.03,
            "z_percentile": 0.7,
            "hole_fill_cells": 3,
            "search_m": 0.30,
            "step_m": 0.02,
            "window_m": 0.06,
            "along_m": 0.6,
            "sigma_m": 0.03,
            "weight_color": 1.0,
            "weight_height": 1.0,
            "min_contrast": 5.0,
            "prior_per_m": 1.0,
            "smooth_cost": 1.5,
            "max_step": 3,
            "passes": 2,
            "pass2_search_m": 0.10,
            "fit_tolerance_m": 0.03,
            "straight": True,
            "min_segment_m": 1.5,
            "inlier_m": 0.04,
            "merge_deg": 4.0,
            "snap_deg": 6.0,
            "min_arc_radius_m": 2.0,
            "ransac_trials": 150,
            "hough": True,
            "hough_parallel_deg": 8.0,
            "hough_min_len_m": 1.0,
            "min_support": 0.60,
            "agree_m": 0.04,
            "max_area_change": 0.05,
            "min_edge_m": 0.5,
            "zigzag_dev_m": 0.05,
            "node_shift_m": 0.45,
            "min_chain_m": 1.0,
            "side_offset_m": 0.15,
            "merge_gap_samples": 8,
        },
        # path / sidewalk edges re-assigned by ortho colour, off (samcloud/environment/image_edges.py COLOUR_DEFAULTS)
        "colour": {
            "enabled": False, "kinds": ["path", "sidewalk"], "band_m": 0.6, "core_inset_m": 0.2, "ring_m": 0.6, "work_m": 0.06,
            "min_separation": 3.0, "local_m": 1.0, "lightness_weight": 0.1, "min_brightness": 25.0, "smooth_m": 0.12,
            "keep_near_m": 0.3, "min_shift_m": 0.08, "max_area_change": 0.3,
        },
        "clean": {
            "enabled": True,
            "spike_m": 0.25,
            "spike_protrude_m": 0.10,
            "line_tol_m": 0.08,
            "min_segment_m": 1.5,
            "merge_gap_samples": 40,
            "max_shift_m": 0.25,
            "max_area_change": 0.05,
        },
    },
    "curb": {
        "min_length_m": 0.3,
        "dp_tolerance_m": 0.015,
        "section_width_m": 0.12,
        "section_height_m": 0.25,
        "arc_fit_max_residual_m": 0.01,
        "arc_max_radius_m": 50.0,
        "arc_min_points": 4,
        "dedupe_offset_m": 0.5,
        "dedupe_angle_deg": 10.0,
        "dedupe_overlap": 0.5,
        "gutter_width_m": 0.30,
        "gutter_thickness_m": 0.12,
        "gutter_min_band_m": 0.15,
        "gutter_z_tol_m": 0.03,
        "embed_m": 0.15,
        "flush_max_m": 0.03,
        "flush_min_run": 3,
        "default_reveal_m": 0.12,
        "max_reveal_m": 0.35,
        "section_near_m": 0.45,
        "top_snap_m": 0.12,
        "require_evidence": True,
        "section_halfwidth_m": 0.6,
        "section_step_m": 0.25,
        "dxf_flat_tol_m": 0.003,
        "surface_probe_m": 0.06,
        "gutter_station_m": 0.25,
        "gutter_flat_tol_m": 0.01,
        "gutter_max_cross_m": 0.05,
        "gutter_min_run_m": 0.5,
        "gutter_pavement_reach_m": 0.3,
        # collinear curb pieces joined across a stretch hidden by a parked car / machine / material (samcloud/environment/curbs.py)
        "bridge_under_objects": {
            "enabled": True,
            "max_gap_m": 10.0,
            "max_angle_deg": 12.0,
            "max_offset_m": 0.25,
            "max_dz_m": 0.15,
            "min_cover": 0.6,
            "cover_buffer_m": 0.5,
        },
    },
    "site": {
        "fence": {
            "eps_m": 0.3,
            "step_m": 0.25,
            "min_points": 4,
            "min_station_points": 2,
            "branch_offset_m": 0.3,
            "top_percentile": 95.0,
            "smooth_window": 5,
            "dp_m": 0.02,
            "thickness_m": 0.04,
            "min_height_m": 0.2,
            "min_length_m": 0.5,
            "bottom_percentile": 3.0,
            "bottom_smooth_window": 9,
            "bottom_dp_m": 0.03,
            "ground_snap_m": 0.15,
            "terrain_radius_m": 0.7,
            "terrain_quantile": 10.0,
            "terrain_step_m": 0.15,
            "merge_gap_m": 2.0,
            "merge_angle_deg": 15.0,
            "merge_height_diff_m": 0.5,
            # continuity (samcloud/outdoor_model/site_walls.py FENCE_DEFAULTS)
            "short_fragment_m": 3.0,
            "raised_min_length_m": 2.0,
            "raised_min_points": 60,
            "duplicate_offset_m": 0.5,
            "duplicate_share": 0.7,
            "bottom_to_terrain": True,
            "support_classes": [72, 6, 103, 104, 144, 145],
            "support_radius_m": 0.3,
            "support_min_points": 5,
            "max_drop_m": 1.2,
            "uniform_height": True,
            "height_percentile": 75.0,
            "height_tolerance_m": 0.25,
            "min_step_length_m": 2.0,
            "bridge_occluded_m": 6.0,
            "bridge_min_cover": 0.5,
            "occluder_radius_m": 1.2,
            "bridge_collinear_m": 10.0,
            "obstacle_classes": [6, 72, 103, 104, 144, 145],
            "occluder_classes": [91, 151, 180, 3, 4, 5, 94],
            "passage_classes": [11, 71, 73, 82, 83],
            "passage_share": 0.5,
        },
        "wall": {
            "eps_m": 0.75,
            "step_m": 0.4,
            "min_points": 4,
            "min_station_points": 3,
            "branch_offset_m": 0.8,
            "top_percentile": 95.0,
            "smooth_window": 5,
            "dp_m": 0.02,
            "min_thickness_m": 0.1,
            "top_variation_m": 0.10,
            "terrain_radius_m": 0.5,
            "view_thickness_m": 0.05,
            "crown_band_m": 0.10,
            "crown_share": 0.2,
            "face_min_share": 0.2,
            "face_separation": 0.6,
            "back_probe_m": [0.3, 0.6, 1.0],
            "buried_slack_m": 0.15,
            "min_classify_height_m": 0.3,
            "foot_cell_m": 0.3,
            "foot_rise_m": 0.5,
            "foot_share": 0.25,
            "ground_classes": [2, 3, 11, 71, 73, 83],
        },
    },
    # Road markings from the colour ortho besides the class-82 points (samcloud/environment/ortho_markings.py)
    "markings": {
        "ortho": {
            "enabled": True,
            "kinds": ["road", "sidewalk", "path", "parking"],
            "edge_margin_m": 0.15,
            "white_contrast": 15.0,
            "yellow_contrast": 14.0,
            "max_height_m": 0.08,
            "line_max_width_m": 0.35,
            "parallel_snap_deg": 8.0,
        }
    },
    # Outdoor stairs (samcloud/outdoor_model/stairs.py)
    "stairs": {
        "enabled": True,
        "min_risers": 3,
        "riser_m": [0.12, 0.20],
        "tread_m": [0.25, 0.40],
        "riser_std_m": 0.025,
        "tread_std_m": 0.04,
        "plateau_flat_m": 0.06,
        "min_width_m": 0.6,
        "min_points": 60,
        "stair_class": 105,
        "context_classes": [2, 11, 71, 73, 83, 82, 105],
        "terrain": {
            "enabled": True,
            "cell_m": 0.05,
            "edge_dz_m": [0.08, 0.30],
            "grow_m": 0.3,
            "min_edge_cells": 6,
        },
    },
    "manhole": {
        "thickness_m": 0.05,
        "standard_diameters_m": [0.27, 0.42, 0.62, 0.745, 0.785, 0.85, 0.92, 1.05],
        "standard_labels": [
            "Schieberkappe",
            "Hydrantenkappe",
            "Deckel LW600-625",
            "Rahmen LW625 / Trottoirdeckel",
            "Rahmen LW600 (Typ Viatop)",
            "Rahmen LW600 (Typ Pamrex)",
            "Rahmen LW800",
            "Betonuntersatz",
        ],
        "snap_tol_m": 0.08,
        "snap_tol_small_m": 0.04,
    },
    "dxf": {
        "local_origin": False,
        "hatch": False,
        "contour_major_m": 1.0,
        "contour_minor_m": "auto",
        "spline_contours": True,
        "tin_layer_frozen": True,
        "spot_spacing_m": 10.0,
        "spot_heights": False,
        "contour_label_spacing_m": 10.0,
        "contour_label_height_m": 0.25,
        "contour_building_gap_m": 0.10,
        "block_text_height_m": 0.2,
        "fence_bottom_line": False,
        # survey-plan labels (samcloud/outdoor_model/labels.py); enabled False = the plan exactly as without labels
        "labels": {
            "enabled": True,
            "building_text_height_m": 0.8,
            "area_text_height_m": 0.6,
            "line_text_height_m": 0.3,
            "min_text_height_m": 0.2,
            "min_area_m2": 5.0,
            "area_label_spacing_m": 40.0,
            "min_line_length_m": 1.0,
            "reuse_label_m": 1.5,
            "min_curb_length_m": 3.0,
            "flat_roof_tolerance_m": 0.25,
            "ifc_property": True,
        },
    },
    "ifc": {"curb_sweep": "auto", "epsg": 2056, "vertical_datum": "LN02"},
    "cloud_filter": {
        "tile_size_m": 10.0,
        "halo_m": 1.0,
        "outliers": {
            "nb_neighbors": 20,
            "std_ratio": 2.0,
            "radius": None,
            "min_points": None,
        },
        "planar": {
            "class_codes": [6, 144, 145],
            "sigma_factor": 1.0,
            "curvature_keep": 0.05,
            "radius": 0.3,
            "min_inlier_fraction": 0.95,
            "max_rms_m": 0.015,
        },
        "ground": {
            "class_codes": [2, 11, 71, 73, 83, 82],
            "radius": 0.5,
            "normal_jump_deg": 12.0,
            "curb_clearance_m": 0.15,
            "curb_code": 74,
            "sigma_factor": 1.0,
            "min_inlier_fraction": 0.95,
            "max_rms_m": 0.015,
        },
    },
    "environment": {
        "working_voxel_m": "auto",
        "max_working_points": 8000000,
        "min_working_voxel_m": 0.03,
        "clip_point_cloud": True,
    },
    "semantics": {"plane_k": 24, "plane_chunk_size": 500000},
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_drone_config(path=None) -> dict:
    """Load drone config; the file is deep-merged over the built-in defaults."""
    cfg_path = (
        Path(path)
        if path is not None
        else Path(CONFIG_DIRECTORY) / "drone_outdoor.yaml"
    )
    if not cfg_path.exists():
        logger.warning("drone config %s not found, using built-in defaults", cfg_path)
        return copy.deepcopy(_DEFAULT_CONFIG)
    with open(cfg_path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return _deep_merge(_DEFAULT_CONFIG, data)
