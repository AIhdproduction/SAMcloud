# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Configuration of the outdoor cleanup chain (section ``outdoor_cleanup`` of ``config/geometry.yml``).

Every key is optional; missing keys take the defaults below (the adopted round-3 values), unknown keys are
rejected so a typo cannot silently fall back to a default. The order of the steps is fixed in code
(``chain.STEP_ORDER``), not by the mapping. Class names are the first tokens of ``config/classes.json``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from samcloud.engine.geometry.outdoor_cleanup.common import CleanupError

SECTION = "outdoor_cleanup"

# Central recipient whitelists: every fallback of a step (SAM second class, neighbour vote) may only assign these.
RECIPIENTS: dict[str, Any] = {
    # rule reassignment (refine.neighbour_reassign) per SOURCE class; also the targets of the unknown pass
    "reassign": {
        "curb": ["outdoor wall", "stairs", "sidewalk", "road", "ground", "building"],
        "fence": ["ground", "sidewalk", "road", "low vegetation", "construction material", "building"],
    },
    # rule-made unknowns of any source; building is deliberately missing (rejected building points must not return)
    "unknown_all": ["ground", "sidewalk", "road", "outdoor wall", "stairs"],
    "ground_window": ["ground", "sidewalk", "road", "building", "stairs"],
    "terrain_manhole": ["ground", "road", "sidewalk"],   # first entry = fallback when no neighbour votes
    "pole_gate": ["building", "sidewalk", "ground", "road", "low vegetation", "fence", "beam", "steel structure",
                  "construction material", "stairs"],
    # paving unification: the only two classes it reads and assigns (first = road-like, second = sidewalk-like)
    "paving": ["road", "sidewalk"],
}

STEP_DEFAULTS: dict[str, dict[str, Any]] = {
    # 1  lawn decision per terrain-level green segment + mowed-lawn colour gate (replaces the cell surface rule)
    "lawn_segments": {"enabled": True, "cell_m": 0.5, "t_hag": 0.35, "exg_min": 0.05, "r_lo": 0.035, "r_hi": 0.07,
                      "a_min_m2": 4.0, "t_max": 11.0, "min_seg_cells": 8, "majority_patch_m2": 2.0,
                      "chroma_min": 38.0, "chroma_win": 3, "seg_min_green": 5, "seg_min_green_frac": 0.5,
                      "seg_dz_m": 0.10},
    # 2  flat-roof rule: industrial roofs labelled steel structure, slightly tilted roof planes
    "flat_roof": {"enabled": True, "extra_source_classes": ["steel structure"], "min_normal_z": 0.8},
    # 3a raised manhole components -> window or building by their SAM second class
    "raised_manhole": {"enabled": True, "voxel_m": 0.3, "min_median_hag": 0.5, "min_window_share": None},
    # 3b curb rule relative to the local pavement height (refine rule key curb.max_pave_rel)
    "curb_pave_rel": {"enabled": True, "max_rel_m": 0.25, "window_m": 1.0, "cell_m": 0.5},
    # 4  fence rule without the flat ground carpet (refine rule key fence.carpet_hag)
    "fence_carpet": {"enabled": True, "carpet_hag": 0.2},
    # 4w recipient whitelist in the rule reassignment, unknown pass for its sources, majority guard
    "reassign_whitelist": {"enabled": True, "unknown_pass": True, "unknown_voxel_m": 0.3, "unknown_radius_vox": 5,
                           "majority_guard": True},
    # 4w2 second unknown pass for every rule-made unknown
    "unknown_all": {"enabled": True, "radii_m": [0.6, 1.2]},
    # 6a window components at ground level
    "ground_window": {"enabled": True, "voxel_m": 0.3, "max_median_hag": 0.5, "horizontal_nz": 0.85,
                      "horizontal_share": 0.5, "neighbours_k": 8, "neighbour_reach_m": 1.5, "neighbour_max_hag": 2.0},
    # 6b terrain manhole covers: compact disc or (shape-aware) whole rectangular/round cover
    "terrain_manhole": {"enabled": True, "voxel_m": 0.3, "hag_max": 0.5, "nz_min": 0.85, "min_points": 30,
                        "max_extent": 1.6, "area_min": 0.08, "area_max": 2.0, "min_horizontal": 0.7,
                        "disc_radius": 0.6, "shape_aware": True, "rect_fill_min": 0.85, "circle_fill_min": 0.8,
                        "cover_max_long": 3.5, "cover_max_short": 2.0, "cover_max_area": 6.0,
                        "shape_min_horizontal": 0.9, "homog_dL": 4.0, "fill_shape": True},
    # 6c utility pole / column gate (vertical, linear, not flat) + attach of fragments to kept masts
    "pole_gate": {"enabled": True, "classes": ["utility pole", "column"], "voxel_m": 0.3, "angle_deg": 20.0,
                  "linearity": 0.5, "min_height": {"utility pole": 1.5, "column": 1.0}, "max_flat_share": 0.4,
                  "own_normals": True, "min_share": 0.2, "attach_m": 1.0},
    # 6d fence corridor: construction-material components along fence lines become fence
    "fence_corridor": {"enabled": True, "fence_hag": [0.2, 2.5], "cm_hag": [0.05, 2.5], "cell_m": 0.25,
                       "resid_m": 0.3, "min_len_m": 2.0, "rounds": 2, "max_thick_m": 0.8, "support_frac": 0.6,
                       "gap_m": 4.0, "bridge_angle_deg": 15.0, "bridge_lateral_m": 0.4, "width_m": 0.5,
                       "raster_m": 0.1, "carpet_hag": 0.3, "voxel_m": 0.3, "s_in": 0.6, "dz_top": 0.3,
                       "t_max": 1.1, "g_min": 0.2},
    # 6d2 carpet-strip protection: the centre line of thin carpet bands removed by the fence rule stays fence
    "carpet_strip": {"enabled": True, "carpet_hag": 0.2, "cell_m": 0.25, "max_width_m": 1.6, "min_len_m": 4.0,
                     "centre_half_width_m": 0.2},
    # 6e power-line span gate
    "power_line_gate": {"enabled": True, "voxel_m": 0.3, "min_len_m": 4.0, "linearity": 0.9, "host_dist_m": 0.5,
                        "max_host_share": 0.5, "min_share": 0.2,
                        "host_classes": ["building", "steel structure", "outdoor wall", "roof", "beam"]},
    # 7a wall strips with real wall evidence are locked for the neighbourhood majority
    "wall_protect": {"enabled": True, "classes": ["outdoor wall"], "voxel_m": 0.3, "min_points": 30,
                     "min_vertical_extent_m": 0.25, "min_vertical_share": 0.4, "vertical_nz": 0.6,
                     "lock_points": "all", "min_erosion_share": 0.5},
    # 9  raised sidewalk terraces: fill the slab footprint as sidewalk (after the majority)
    "terrace_fill": {"enabled": True, "mode": "sidewalk_fill", "step_min": 0.3, "bld_share_min": 0.3,
                     "exclude_ramp": True, "min_points": 30, "raised_hag": 0.4, "dtm_hole_hag": 0.3, "fill_dz": 0.12,
                     "fill_from": ["ground", "construction material", "building", "low vegetation", "steel structure"]},
    # 10 paving unification road <-> sidewalk: edge-aware minimum cut on a cell grid (after the terrace fill)
    "paving_unify": {"enabled": True, "cell_m": 0.25, "label_weight": 2.0, "lam": 2.0, "dz_tol_m": 0.02,
                     "dz_sigma_m": 0.04, "colour_floor": 0.4, "colour_sigma": 35.0, "texture_floor": 0.1,
                     "texture_sigma": 0.5, "texture_offset": 3.0, "curb_class": "curb", "curb_points": 2,
                     "curb_factor": 0.1, "support_points": 1.0, "p_clip": 0.03, "capacity_scale": 1000.0,
                     "strip_protect": True, "strip_max_width_m": 2.0, "strip_min_len_m": 4.0,
                     "strip_edge_share": 0.5, "strip_sigma_cells": 2.0, "step_m": 0.05,
                     "merge_area_m2": 150.0, "merge_phys_share": 0.3, "merge_edge_factor": 0.5, "merge_passes": 2,
                     "merge_strip_len_m": 10.0, "merge_strip_width_m": 4.0,
                     "surface_merge": True, "surface_edge_factor": 0.5, "surface_max_phys_share": 0.65,
                     "surface_min_open_pairs": 36, "surface_texture_delta": 0.3, "raised_m": 0.08,
                     "raised_phys_share": 0.5, "raised_reach_m": 1.5, "sidewalk_max_width_m": 3.0,
                     "road_min_width_m": 5.0, "vehicle_class": "vehicle", "vehicle_points": 3,
                     "vehicle_reach_m": 1.0, "vehicle_min_area_m2": 2.0},
}

TOP_KEYS = {"enabled", "recipients", *STEP_DEFAULTS}


@dataclass
class CleanupConfig:
    enabled: bool
    recipients: dict[str, Any]
    steps: dict[str, dict[str, Any]]

    def on(self, step: str) -> bool:
        return bool(self.enabled and self.steps[step]["enabled"])

    def params(self, step: str) -> dict[str, Any]:
        return self.steps[step]


def _merge_step(name: str, value: Any) -> dict[str, Any]:
    params = copy.deepcopy(STEP_DEFAULTS[name])
    if value is None:
        return params
    if isinstance(value, bool):
        params["enabled"] = value
        return params
    if not isinstance(value, dict):
        raise CleanupError(f"{SECTION}.{name} must be a mapping or true/false")
    unknown = sorted(set(value) - set(params))
    if unknown:
        raise CleanupError(f"{SECTION}.{name}: unknown key(s) {', '.join(unknown)}")
    for key, item in value.items():
        params[key] = copy.deepcopy(item)
    return params


def parse_cleanup(section: dict | None, *, force_enabled: bool | None = None) -> CleanupConfig:
    """The section with defaults filled in. ``force_enabled`` overrides the master switch (standalone CLI)."""
    section = section or {}
    if not isinstance(section, dict):
        raise CleanupError(f"{SECTION} must be a mapping")
    unknown = sorted(set(section) - TOP_KEYS)
    if unknown:
        raise CleanupError(f"{SECTION}: unknown key(s) {', '.join(unknown)}")
    recipients = copy.deepcopy(RECIPIENTS)
    for key, value in (section.get("recipients") or {}).items():
        if key not in recipients:
            raise CleanupError(f"{SECTION}.recipients: unknown list '{key}'")
        recipients[key] = copy.deepcopy(value)
    steps = {name: _merge_step(name, section.get(name)) for name in STEP_DEFAULTS}
    enabled = bool(section.get("enabled", False)) if force_enabled is None else bool(force_enabled)
    return CleanupConfig(enabled=enabled, recipients=recipients, steps=steps)


def cleanup_from_geometry(config: dict, *, force_enabled: bool | None = None) -> CleanupConfig:
    return parse_cleanup(config.get(SECTION), force_enabled=force_enabled)


def effective_geometry_config(config: dict, cleanup: CleanupConfig) -> dict:
    """The geometry configuration the refinement uses while the chain is on (a copy; ``config`` is unchanged).

    Adds the rule keys of the chain (``rules.fence.carpet_hag``, ``rules.curb.max_pave_rel``) and the flat-roof
    changes. Without an enabled chain the input is returned as is.
    """
    if not cleanup.enabled:
        return config
    result = copy.deepcopy(config)
    if cleanup.on("flat_roof"):
        p = cleanup.params("flat_roof")
        roof = result.setdefault("flat_roof", {})
        sources = list(roof.get("source_classes", []))
        sources += [name for name in p.get("extra_source_classes") or [] if name not in sources]
        roof["source_classes"] = sources
        if p.get("min_normal_z") is not None:
            roof["min_normal_z"] = float(p["min_normal_z"])
    rules = result.setdefault("rules", {})
    if cleanup.on("fence_carpet"):
        rules["fence"] = {**(rules.get("fence") or {}), "carpet_hag": float(cleanup.params("fence_carpet")["carpet_hag"])}
    if cleanup.on("curb_pave_rel"):
        rules["curb"] = {**(rules.get("curb") or {}), "max_pave_rel": float(cleanup.params("curb_pave_rel")["max_rel_m"])}
    return result


def validate_classes(cleanup: CleanupConfig, name_to_id: dict[str, int]) -> list[str]:
    """Names in the recipient lists that the class set does not know (reported, skipped by the steps)."""
    names: list[str] = []
    for key, value in cleanup.recipients.items():
        if isinstance(value, dict):
            for source, targets in value.items():
                names += [source, *targets]
        else:
            names += list(value)
    return sorted({name for name in names if name not in name_to_id})
