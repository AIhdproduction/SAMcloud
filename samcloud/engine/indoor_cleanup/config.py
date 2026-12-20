# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Configuration of the indoor cleanup chain (section ``indoor_cleanup`` of ``config/class_profiles.yml``).

Layout (every key optional; missing keys take the defaults below, unknown keys are rejected)::

    indoor_cleanup:
      enabled: false              # master switch of the pipeline stage (the CLI ignores it)
      mode: apply                 # apply | audit (audit = report only, files untouched)
      geometry: {voxel_m: 0.05, horizontal_nz: 0.85, horizontal_planarity: 0.2, vertical_nz: 0.3,
                 wall_extent_margin_m: 0.10}
      guards:
        curtain: {enabled: true, wall_plane_m: 0.03}   # vertical unknown on a wall plane is never changed (except L1)
        mirror: {enabled: false, band_m: 0.05, margin_m: 0.05}  # true: points on a mirror plane never change
        recipients: {enabled: true, classes: [...], steps: [...]}  # classes a fallback (top2 / neighbour) may assign
      steps:                      # the order is fixed in code (chain.STEP_ORDER), not by this mapping
        instance_sanity: {enabled: true, params: {...}}
        structure_gates: {enabled: true, params: {component_voxel_m: 0.05, ...}, profiles: {column: {...}}}
        ...

``profiles`` of the two profile-engine steps use the class-profile schema of ``indoor.classes``
(``samcloud/engine/profiles/schema.py``). Class names in parameters are resolved against
``config/classes.json`` (first token or unambiguous alias).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from samcloud.engine.indoor_cleanup.common import CleanupError

SECTION = "indoor_cleanup"

PROFILE_ON_FAIL = ["top2", {"neighbour": {"min_share": 0.2}}, {"delete_if_isolated": {"radius_m": 0.2, "max_points": 20}},
                   "unknown"]
PROFILE_SETTINGS = {"segment_source": "component", "fallback_source": "component", "component_voxel_m": 0.05,
                    "component_connectivity": 26, "neighbour_voxel_m": 0.05, "floor_cell_m": 1.0}

KITCHEN_ANCHORS = ["kitchen counter", "kitchen cabinet", "stove", "oven", "kitchen sink", "dishwasher",
                   "microwave oven", "range hood"]
FREE_STANDING = ["chair", "table", "dining table", "stool", "sofa", "armchair", "bed", "coffee table", "desk",
                 "floor lamp", "plant", "cushion", "blanket", "pillow"]
# instance labels (every spelling of samcloud.bim.room_objects.evidence) of ceiling fixtures the IFC exports as elements
# of their own (air terminals, luminaires, detectors): ceiling_attached never turns their points into ceiling
CEILING_TERMINAL_LABELS = ["ventilation grille", "air vent", "vent", "ceiling lamp", "ceiling light", "led ceiling light",
                           "pendant light", "chandelier", "spotlight", "ceiling spotlight", "track light", "downlight",
                           "smoke detector", "smoke alarm", "sprinkler", "projector", "ceiling projector",
                           "ceiling fixture", "ceiling mounted fixture"]

DEFAULT_STEPS: dict[str, dict[str, Any]] = {
    # 1. I1: fake furniture/appliance instances on plain walls (sanitary instances are never touched)
    "instance_sanity": {"enabled": True, "params": {
        "classes": ["furniture", "appliances"], "min_points": 30, "box_shrink": 0.1, "min_height_m": 0.05,
        "min_box_points": 50, "own_share_max": 0.15, "wall_share_min": 0.3, "wall_share_thin": 0.5,
        "thickness_max_m": 0.15, "near_wall_m": 0.6, "min_near_points": 20, "relabel_to_wall": True,
        "relabel_wall_distance_m": 0.05, "protect_labels": []}},
    # 2. SRV-C: implausible hvac / ceiling equipment / electrical instances shrink or dissolve (labels unchanged;
    # relabel_unlinked_on_host: the points such an instance of relabel_classes loses go to the wall plane / ceiling level
    # they lie on, e.g. the speckles of a dissolved 2.4 m 'ventilation grille' on a plain wall)
    "instance_compactness": {"enabled": True, "params": {
        "classes": ["hvac", "ceiling equipment", "electrical"], "volume_ratio": 4.0, "height_limit_m": 1.2,
        "own_share_limit": 0.2, "min_points": 5, "voxel_m": 0.05, "pad_m": 0.05, "dissolve": True,
        "relabel_unlinked_on_host": False, "relabel_classes": ["hvac", "ceiling equipment"], "host_wall_m": 0.04,
        "host_ceiling_m": 0.05}},
    # 2b. instance repair: person instances (camera operator) dropped, merged objects split, pieces of one surface
    # object merged, floor-standing pieces completed to the floor, labels fixed on clear fine-term / screen evidence
    "instance_repair": {"enabled": True, "params": {
        "classes": ["furniture", "appliances"], "person_check": True, "person_share_min": 0.5, "person_min_views": 2,
        "split_cell_m": 0.04, "split_neck_m": 0.12, "split_core_points": 20,
        "split_max_size_m": {"chair": 0.9, "stool": 0.7, "armchair": 1.1, "nightstand": 0.8}, "split_floor_band_m": 0.04, "split_min_points": 800, "split_min_part_ratio": 0.25, "complete_min_instance_points": 300,
        "split_min_share": 0.12, "split_min_height_m": 0.25,
        "merge_labels": ["table", "desk", "dining table", "kitchen counter"], "merge_gap_m": 0.10,
        "merge_top_m": 0.05,
        "complete_labels": ["shelf", "bookcase", "wardrobe", "cabinet", "chest of drawers", "sideboard", "tv stand"],
        "complete_min_gap_m": 0.25, "complete_margin_m": 0.02, "complete_min_points": 50, "complete_fill_min": 0.6,
        "complete_reach_m": 0.15,
        "vote_min_points": 200, "vote_share_min": 0.7, "vote_own_max": 0.15,
        "vote_classes": ["furniture"], "vote_keep_labels": ["cushion", "pillow", "blanket", "floor lamp", "lamp", "plant"],
        "vote_other_class_labels": ["refrigerator", "washing machine", "stove", "oven", "dishwasher", "microwave oven",
                                    "television", "computer monitor", "monitor", "screen", "range hood", "kitchen sink"], "coffee_table_top_max_m": 0.55,
        "vote_groups": {"storage": ["shelf", "bookcase", "wardrobe", "cabinet", "chest of drawers", "sideboard", "tv stand",
                                    "kitchen cabinet", "nightstand"],
                        "table": ["table"], "bed": ["bed", "mattress"], "seating": ["chair", "armchair", "sofa", "stool"]},
        "vote_cross_max_size_m": {"nightstand": 0.8},
        "monitor_min_bottom_m": 0.6, "monitor_table_gap_m": 0.15, "monitor_max_width_m": 0.9}},
    # 3. STR-A: rare structure classes must look like structure (profile engine)
    "structure_gates": {"enabled": True, "params": dict(PROFILE_SETTINGS), "profiles": {
        "column": {"enabled": True, "checks": [
            {"name": "extent", "params": {"min_height": 1.8}},
            {"name": "orientation", "params": {"axis": "vertical", "max_angle_deg": 10}},
            {"id": "hb_floor", "name": "height_band", "params": {"reference": "local_floor", "stat": "min", "max": 0.15}},
            {"id": "hb_ceil", "name": "height_band", "params": {"reference": "local_ceiling", "stat": "min", "max": 0.2}}],
            "on_fail": PROFILE_ON_FAIL},
        "beam": {"enabled": True, "checks": [
            {"name": "height_band", "params": {"reference": "local_ceiling", "stat": "min", "max": 0.15}},
            {"name": "orientation", "params": {"axis": "horizontal", "max_angle_deg": 10}},
            {"name": "extent", "params": {"min_length": 0.8}}], "on_fail": PROFILE_ON_FAIL},
        "stairs": {"enabled": True, "checks": [
            {"name": "extent", "params": {"min_footprint": 0.5, "min_height": 0.3}},
            {"name": "min_points", "params": {"min": 500}}], "on_fail": PROFILE_ON_FAIL},
        "railing": {"enabled": True, "checks": [
            {"name": "extent", "params": {"min_length": 0.6, "min_height": 0.6, "max_height": 1.4}},
            {"name": "horizontal_length", "params": {"min": 0.6}}], "on_fail": PROFILE_ON_FAIL},
        "steel structure": {"enabled": True, "checks": [
            {"name": "min_points", "params": {"min": 2000}},
            {"name": "extent", "params": {"min_length": 1.5}}], "on_fail": PROFILE_ON_FAIL},
    }},
    # 4. SRV-A (reduced): ceiling equipment must hang from the ceiling, pipes must be linear (profile engine).
    # Hanging = top within 0.8 m of the ceiling (the IFC ceiling-object band: pendants hang 0.5 m and more without a
    # scanned cable) and bottom at least 1.5 m above the floor (head height; a floor lamp stands on the floor).
    "service_gates": {"enabled": True, "params": dict(PROFILE_SETTINGS), "profiles": {
        "ceiling equipment": {"enabled": True, "checks": [
            {"id": "mounted", "name": "height_band", "params": {"reference": "local_ceiling", "stat": "min", "max": 0.8}},
            {"id": "above_head", "name": "height_band", "params": {"reference": "local_floor", "stat": "min", "min": 1.5}},
            {"id": "size", "name": "min_points", "params": {"min": 30}}], "on_fail": PROFILE_ON_FAIL},
        "pipe": {"enabled": True, "checks": [
            {"id": "lin", "name": "linearity", "params": {"min": 0.6}},
            {"id": "size", "name": "min_points", "params": {"min": 30}}], "on_fail": PROFILE_ON_FAIL},
    }},
    # 5. L1: the one floor/ceiling level rule (C2 ceiling + structural floor, F1 object footprints, guards)
    "levels": {"enabled": True, "params": {
        "ceiling_classes": ["wall", "unknown", "door", "window", "column", "beam", "steel structure", "pipe",
                            "railing", "stairs"],
        "ceiling_tolerance_m": 0.10, "level_normal_z": 0.8, "ceiling_protect_below_m": 0.10,
        "ceiling_body_classes": ["ceiling equipment", "hvac", "electrical"], "ceiling_body_distance_m": 0.03,
        # linear runs (pipes, conduits, beams) on or flush with the ceiling keep their class
        "ceiling_linear_classes": ["pipe", "beam", "cable"], "linear_depth_m": 0.30, "linear_cell_m": 0.05,
        "linear_max_width_m": 0.50, "linear_min_length_m": 0.50, "linear_min_elongation": 3.0,
        "floor_classes": ["wall", "unknown", "door", "window"], "floor_tolerance_m": 0.10,
        "floor_secondary_min_share": 0.25,
        # the top / foot of a vertical face (wall, lintel, door) keeps its class: same class continues within
        # face_reach_m beyond the level band in the same face_cell_m column (>= face_min_points); 0 = off. The
        # margins widen it to the strip in front of the face (floor: the face foot; objects: clutter in front of a
        # wall / door), which the DXF/IFC plan reads as not walkable (CAD regression round 4)
        "face_reach_m": 0.40, "face_cell_m": 0.05, "face_min_points": 3,
        "ceiling_face_margin_m": 0.20, "floor_face_margin_m": 0.30, "object_face_margin_m": 0.60,
        "object_classes": ["sanitary fixtures", "furniture", "appliances", "construction material"],
        "object_tolerance_m": 0.03, "object_cell_m": 0.05, "body_min_points": 20, "body_low_m": 0.05,
        "body_high_m": 0.40,
        "tray_guard": True, "tray_triggers": ["instance", "brightness"], "tray_area_m2": 0.30, "tray_pad_m": 0.10,
        "tray_brightness": 1.2, "tray_instance_share": 0.0, "tray_height_m": 0.10, "tray_cell_m": 0.05,
        "tray_floor_radius_m": 1.0, "tray_floor_min_points": 50, "tray_floor_subsample": 3,
        "seethrough": True, "seethrough_margin_m": 0.05, "seethrough_share": 0.9, "seethrough_radius_m": 2.0,
        "seethrough_extent_margin_m": 0.5, "floor_band_m": 0.05}},
    # 5b. C4: installation attached to the ceiling (ducts, HVAC grilles, duct pieces labelled beam/cable) -> ceiling;
    # free-standing units, components hanging deeper than max_depth_m, thin pipe/cable runs and (default) lamps stay
    "ceiling_attached": {"enabled": True, "params": {
        "classes": ["hvac", "pipe", "cable", "beam"], "always_classes": ["hvac"],
        "lamp_classes": ["ceiling equipment"], "lamps_to_ceiling": False, "minority_classes": ["beam"],
        "minority_share": 0.5, "always_share": 0.5, "voxel_m": 0.05, "attach_m": 0.06, "max_depth_m": 0.80,
        "duct_min_width_m": 0.18, "shape_cell_m": 0.05, "surface_cell_m": 0.5, "surface_min_points": 30,
        "surface_band_m": 0.5, "terminal_guard": True, "terminal_classes": ["hvac"], "terminal_min_points": 30,
        "terminal_max_m": 1.6, "terminal_flat_m": 0.035, "terminal_labels": list(CEILING_TERMINAL_LABELS)}},
    # 6. K: kitchen = appliances (K1 anchor zone + guards, K2 mass completion); fridges stay as they are
    "kitchen": {"enabled": True, "params": {
        "anchor_labels": list(KITCHEN_ANCHORS), "free_standing_labels": list(FREE_STANDING),
        "fridge_labels": ["refrigerator"], "grow_classes": ["furniture"],
        "object_classes": ["furniture", "appliances", "sanitary fixtures"],
        "pad_m": 0.15, "overlap": 0.5, "overlap_samples": 8, "door_offplane_m": 0.04, "near_wall_m": 0.6,
        "plane_guard_m": 0.03, "zone_top_m": 0.10, "zone_bottom_m": 0.05, "level_guard_m": 0.03,
        "ceiling_band_m": 0.15, "anchor_box_shrink": 0.1, "anchor_wall_max": 0.5, "anchor_min_points": 200,
        "anchor_link_m": 1.0, "grow_min_points": 30, "touch_points": 20, "touch_gap_m": 0.05, "own_guard": True,
        "k2": True, "k2_voxel_m": 0.05, "seed_min_points": 1000, "seed_share": 0.5, "near_share": 0.2,
        "top_low_m": 0.80, "top_high_m": 1.00, "top_bin_m": 0.02, "tall_m": 1.8, "reach_m": 0.3,
        "instance_share": 0.5, "k2_sanitary": True, "k2_own_guard": True, "k2_iterations": 10,
        "sanitary_in_zone_share": 0.5, "wall_band_m": 0.03, "wall_band_low_m": 0.05, "wall_band_high_m": 1.0,
        "k2_wall_outside_zone": False,
        # furniture instances with these labels whose points became appliances are renamed rename_to ("" = off)
        "rename_labels": ["wardrobe", "shelf", "sideboard", "chest of drawers", "cabinet", "cupboard"],
        "rename_to": "kitchen cabinet", "rename_min_share": 0.5}},
    # 7. W: washbasin = W3 (score evidence) then W1 (rim split, pedestal branch); CM is never relabelled
    "washbasin": {"enabled": True, "params": {
        "basin_labels": ["washbasin", "sink"], "anchor_labels": list(KITCHEN_ANCHORS), "kitchen_pad_m": 0.15,
        "kitchen_min_points": 30, "column_pad_m": 0.05, "rim_low_m": 0.55, "rim_high_m": 1.05,
        "rim_min_points": 30, "rim_fallback_below_top_m": 0.25, "offplane_m": 0.03, "rim_above_m": 0.35,
        "w3": True, "w3_ratio": 0.3, "w3_delta_m": 0.20, "w3_pad_m": 0.03, "w3_band_low_m": 0.03,
        "w3_grow_share": 0.15, "w3_voxel_m": 0.05, "w3_grow_min_points": 30,
        "w1": True, "w1_delta_m": 0.20, "cover": 0.5, "width_ratio": 0.3, "w1_pad_m": 0.08,
        "pedestal_max_width_m": 0.30, "body_low_m": 0.15, "body_gap_m": 0.20, "body_offwall_m": 0.10,
        "body_min_height_m": 0.15, "slice_m": 0.05, "slice_min_points": 15, "footprint_cell_m": 0.05,
        "footprint_min_points": 10, "band_low_m": 0.03}},
    # 8. N1: foreign off-plane points inside a sanitary fixture's own hull -> sanitary (+ small-object guard)
    "sanitary_fill": {"enabled": True, "params": {
        "classes": ["sanitary fixtures"], "foreign_classes": ["wall", "floor", "construction material", "unknown",
                                                              "door", "window"],
        "hull_shrink_m": 0.02, "plane_guard_m": 0.03, "floor_guard_m": 0.03, "ceiling_guard_m": 0.03,
        "z_low_add_m": 0.03, "z_low_percentile": 5.0, "z_high_percentile": 98.0, "min_own_points": 50,
        "protect_other_instances": True, "cm_guard": True, "cm_min_points": 30, "cm_min_height_m": 0.05,
        "cm_offplane_share": 0.5, "cm_voxel_m": 0.05}},
    # 9. S1: sanitary points far from every sanitary instance -> neighbours / top2 / delete specks
    "sanitary_stray": {"enabled": True, "params": {
        "pad_m": 0.4, "keep_min_points": 300, "keep_min_height_m": 0.2, "keep_min_thickness_m": 0.1,
        "neighbour_radius_m": 0.10, "neighbour_share": 0.3,
        "receivers": ["unknown", "construction material", "wall", "ceiling", "floor", "door", "window", "furniture",
                      "appliances"],
        "delete_max_points": 20, "delete_radius_m": 0.2, "voxel_m": 0.05, "kitchen_zone_is_stray": True,
        "max_rounds": 5}},
    # 10. R1: raised / vertical floor points -> neighbours / top2 / unknown
    "floor_veto": {"enabled": True, "params": {
        "raised_m": 0.08, "reference": "local", "cell_m": 1.0, "percentile": 10.0, "min_floor_points": 30,
        "floor_band_m": 0.5, "vertical_height_m": 0.03, "neighbour_radius_m": 0.10, "neighbour_share": 0.3,
        "neighbour_min": 3, "defer_to_levels": True, "level_band_m": 0.10, "level_normal_z": 0.8,
        # further real floor levels (stairwell storeys, split levels) as in the levels step: heights from the own storey
        "floor_secondary_min_share": 0.25}},
    # 11. U1c (optional, off): vertical ceiling points on a wall plane -> wall
    "ceiling_wall_plane": {"enabled": False, "params": {"wall_plane_m": 0.03, "level_guard_m": 0.05}},
    # 12. G1R (optional, off): window points off the glazing slab -> unknown / sanitary / SAM winner / neighbours
    "window_offplane": {"enabled": False, "params": {
        "slab_distance_m": 0.20, "reveal_m": 0.35, "floor_tolerance_m": 0.10, "neighbour_share": 0.3,
        # far-side points level with the floor (ceiling) within floor_tolerance_m -> floor (ceiling), not unknown
        "far_level_to_host": True, "far_level_normal_z": 0.8,
        # footprint_guard: window points in the band just outside the floor/ceiling footprint edge (up to footprint_dilate_m:
        # reveal, outer pane, blind) are never far side ("envelope"); "all": anywhere inside the footprint (glass partitions);
        # false (default): old rule.  Both modes keep more glazing but cost the buero plan a room (glazed doors read as windows)
        "footprint_guard": False, "footprint_dilate_m": 0.35, "footprint_cell_m": 0.05, "footprint_close_m": 0.8,
        "neighbour_min": 5, "recess": True, "recess_share": 0.6, "recess_parallel_deg": 5.0, "recess_min_m": 0.05,
        "recess_max_m": 0.35, "ransac_tolerance_m": 0.02, "ransac_iterations": 200, "ransac_max_points": 20000,
        "guard": True, "guard_vertical_share": 0.7, "guard_planarity": 0.3, "guard_min_area_m2": 0.3,
        "guard_max_m": 0.5, "min_instance_points": 200, "top2_min_conf": 0.15, "sanitary_pad_m": 0.05,
        "side_extent_margin_m": 0.5, "replacements": ["door", "furniture", "appliances", "sanitary fixtures",
                                                      "construction material"],
        # SAM view evidence (score columns seen_valid / win1..3; ignored when absent): far side always unknown;
        # room side keeps window on window consensus, else takes the SAM winner among the replacements; in-plane
        # window points whose views say an object take that class
        "evidence": True, "evidence_reach_m": 0.05, "evidence_min_views": 3, "evidence_keep_share": 0.6,
        "evidence_winner_share": 0.6, "evidence_contra_window_max": 0.2,
        "evidence_contra_classes": ["furniture", "appliances", "construction material", "sanitary fixtures"]}},
    # 13. D1R (optional, off): mixed door/window openings that are door-shaped -> door (panes with window evidence stay)
    "mixed_openings": {"enabled": False, "params": {
        "mix_min": 0.10, "door_bottom_m": 0.20, "door_min_height_m": 1.6, "min_points": 200, "near_m": 0.15,
        "attach_m": 0.15, "kitchen_labels": list(KITCHEN_ANCHORS) + ["refrigerator"], "kitchen_pad_m": 0.10,
        "sanitary_pad_m": 0.05,
        # SAM view evidence (ignored when absent): a door-shaped unit never becomes window, its points with strong
        # window evidence keep window (patio door: frame/handle door, panes window); a unit that is not door-shaped
        # becomes window with glass proof or door when the door evidence leads
        "evidence": True, "evidence_reach_m": 0.05, "evidence_min_views": 2, "evidence_keep_share": 0.6,
        "evidence_target_min_share": 0.3, "evidence_glass_share": 0.5, "evidence_glass_min": 0.6,
        "evidence_margin": 0.15, "evidence_glass_to_window": True,
        # without evidence columns (score caches older than seen_valid / win1..3) the step is skipped: the
        # geometry-only rule would turn whole glazed patio doors into doors (false: the geometry-only rule applies)
        "require_evidence": True}},
}
DEFAULT_SECTION: dict[str, Any] = {
    "enabled": False, "mode": "apply",
    "geometry": {"voxel_m": 0.05, "horizontal_nz": 0.85, "horizontal_planarity": 0.2, "vertical_nz": 0.3,
                 "wall_extent_margin_m": 0.10},
    "guards": {"curtain": {"enabled": True, "wall_plane_m": 0.03},
               # mirror planes: changes inside the band are reported; with enabled they are reverted (off: the
               # band also covers wall-plane fakes that the structure / service gates should fix)
               "mirror": {"enabled": False, "band_m": 0.05, "margin_m": 0.05},
               # real pillars: column points whose 2D cluster (cells merged within merge_m) is compact (<= max_width_m),
               # spans >= min_span_m in height and reaches up to the ceiling (top within top_reach_m) keep their class in
               # these steps, also when furniture hides their lower part (the 3D components then fail height / floor gates)
               "pillar": {"enabled": True, "classes": ["column"], "cell_m": 0.05, "merge_m": 0.10, "max_width_m": 1.0,
                          "min_span_m": 1.2, "top_reach_m": 0.30, "min_points": 200, "steps": ["structure_gates"]},
               # fallbacks (top2 / win2 / neighbour) of these steps may only assign these classes; the profile
               # engine's ``host`` action (return to the host plane class) is not restricted
               "recipients": {"enabled": True,
                              "classes": ["unknown", "wall", "ceiling", "floor", "furniture", "appliances",
                                          "sanitary fixtures", "construction material"],
                              "steps": ["structure_gates", "service_gates", "indoor_profiles", "ceiling_attached",
                                        "sanitary_stray", "floor_veto"]}},
    "steps": DEFAULT_STEPS,
}
PROFILE_STEPS = ("structure_gates", "service_gates")
CLASS_LIST_KEYS = {"classes", "receivers", "replacements"}


@dataclass
class StepConfig:
    name: str
    enabled: bool
    params: dict[str, Any]
    section: Any = None  # SectionProfiles of a profile-engine step


@dataclass
class CleanupConfig:
    enabled: bool
    mode: str
    geometry: dict[str, Any]
    guards: dict[str, dict[str, Any]]
    steps: dict[str, StepConfig] = field(default_factory=dict)
    source: str | None = None

    def enabled_steps(self) -> list[str]:
        return [name for name, step in self.steps.items() if step.enabled]


def _merge_checked(base: dict, overlay: Any, where: str) -> dict:
    """``overlay`` merged over ``base`` (mappings key by key, everything else replaced); unknown keys are rejected."""
    if overlay is None:
        return copy.deepcopy(base)
    if not isinstance(overlay, dict):
        raise CleanupError(f"{where} must be a mapping")
    merged = copy.deepcopy(base)
    for key, value in overlay.items():
        if key not in base:
            raise CleanupError(f"{where}: unknown key {key!r}")
        merged[key] = _merge_checked(base[key], value, f"{where}.{key}") if isinstance(base[key], dict)             else copy.deepcopy(value)
    return merged


def _normalise_classes(params: dict, resolver, where: str) -> dict:
    out = dict(params)
    for key, value in params.items():
        if key in CLASS_LIST_KEYS or key.endswith("_classes"):
            if value is None:
                continue
            if not isinstance(value, (list, tuple)):
                raise CleanupError(f"{where}.{key} must be a list of class names")
            try:
                out[key] = [resolver.name(resolver.resolve(name)) for name in value]
            except ValueError as error:
                raise CleanupError(f"{where}.{key}: {error}") from error
    return out


def parse_cleanup(raw: Any, classes_json: Path | str | None = None, source: str | None = None) -> CleanupConfig:
    """Validate the ``indoor_cleanup`` mapping (None = all defaults) into a :class:`CleanupConfig`."""
    from samcloud.engine.profiles.schema import ClassNameResolver, class_entries, parse_section

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise CleanupError(f"{SECTION} must be a mapping")
    steps_raw = raw.get("steps") or {}
    if not isinstance(steps_raw, dict):
        raise CleanupError(f"{SECTION}.steps must be a mapping")
    for name in steps_raw:
        if name not in DEFAULT_STEPS:
            raise CleanupError(f"{SECTION}.steps: unknown step {name!r} (known: {', '.join(DEFAULT_STEPS)})")
    top = _merge_checked({key: value for key, value in DEFAULT_SECTION.items() if key != "steps"},
                         {key: value for key, value in raw.items() if key != "steps"}, SECTION)
    if top["mode"] not in ("apply", "audit"):
        raise CleanupError(f"{SECTION}.mode must be 'apply' or 'audit'")
    entries = class_entries("indoor", classes_json)
    resolver = ClassNameResolver(entries)
    steps: dict[str, StepConfig] = {}
    for name, default in DEFAULT_STEPS.items():
        where = f"{SECTION}.steps.{name}"
        given = steps_raw.get(name) or {}
        if not isinstance(given, dict):
            raise CleanupError(f"{where} must be a mapping")
        allowed = set(default)
        unknown = sorted(set(given) - allowed)
        if unknown:
            raise CleanupError(f"{where}: unknown key(s) {', '.join(unknown)}")
        params = _merge_checked(default["params"], given.get("params"), f"{where}.params")
        params = _normalise_classes(params, resolver, f"{where}.params")
        section = None
        if name in PROFILE_STEPS:
            profiles = copy.deepcopy(given["profiles"]) if "profiles" in given else copy.deepcopy(default["profiles"])
            try:
                section = parse_section("indoor", {"enabled": True, "mode": "apply", **params,
                                                   "classes": profiles or {}}, entries)
            except ValueError as error:
                raise CleanupError(f"{where}: {error}") from error
        steps[name] = StepConfig(name, bool(given.get("enabled", default["enabled"])), params, section)
    guards = top["guards"]
    guards["recipients"]["classes"] = _normalise_classes({"classes": guards["recipients"]["classes"]}, resolver,
                                                         f"{SECTION}.guards.recipients")["classes"]
    guards["pillar"]["classes"] = _normalise_classes({"classes": guards["pillar"]["classes"]}, resolver,
                                                     f"{SECTION}.guards.pillar")["classes"]
    known = set(DEFAULT_STEPS) | {"indoor_profiles"}
    bad = sorted((set(guards["recipients"]["steps"] or []) | set(guards["pillar"]["steps"] or [])) - known)
    if bad:
        raise CleanupError(f"{SECTION}.guards.recipients/pillar.steps: unknown step(s) {', '.join(bad)}")
    return CleanupConfig(bool(top["enabled"]), str(top["mode"]), top["geometry"], guards, steps, source)


def load_cleanup_config(path: Path | str | None = None, classes_json: Path | str | None = None) -> CleanupConfig:
    """The ``indoor_cleanup`` section of ``path`` (default: ``config/class_profiles.yml`` plus the optional
    ``SAMCLOUD_CONFIG_OVERLAY`` overlay). A missing file or section yields the (disabled) defaults."""
    import yaml

    if path is None:
        from samcloud.core.configuration import apply_config_overlay
        from samcloud.engine.profiles.schema import DEFAULT_PROFILES_PATH

        data = yaml.safe_load(DEFAULT_PROFILES_PATH.read_text(encoding="utf-8")) if DEFAULT_PROFILES_PATH.is_file() else {}
        data = apply_config_overlay("class_profiles.yml", data or {})
        source = str(DEFAULT_PROFILES_PATH)
    else:
        path = Path(path)
        data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}
        source = str(path)
    if data is not None and not isinstance(data, dict):
        raise CleanupError(f"{source} must contain a mapping")
    return parse_cleanup((data or {}).get(SECTION), classes_json, source)
