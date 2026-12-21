# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""WP5 line-edge refinement: class-aware jamb/head 3D lines refine opening edges (switch default off)."""

from __future__ import annotations

import numpy as np

from openings3d_synth import Scene, build_evidence, make_plan
from samcloud.bim.openings3d.config import (
    config_hash,
    fingerprint_payload,
    load_openings_config,
)
from samcloud.bim.openings3d.detect import (
    LineEdge,
    apply_line_edges,
    detect_openings,
    line_edges_for_wall,
)
from samcloud.bim.openings3d.walls import wall_lines
from samcloud.lines3d.boundaries import KIND_HEAD, KIND_JAMB, KIND_WALL_FLOOR


def _enabled(**overrides):
    values = {"enabled": True}
    values.update(overrides)
    return load_openings_config(overrides={"line_edges": values})


def test_jamb_and_head_edges_recover_width_sill_and_head() -> None:
    """The grid window is offset ~8 cm; two-view jamb/head lines pull it back within 3 cm."""
    config = _enabled()
    item = {"type": "window", "u0": 1.08, "u1": 2.48, "v0": 0.86, "v1": 2.16}
    edges = [
        LineEdge(KIND_JAMB, 1.0, 1.005, 0.90, 2.10, 3, 0.9, 1.2),
        LineEdge(KIND_JAMB, 2.4, 2.405, 0.90, 2.10, 3, 0.9, 1.2),
        LineEdge(KIND_HEAD, 1.0, 2.4, 2.10, 2.105, 3, 0.9, 1.4),
    ]

    applied = apply_line_edges([item], edges, config)

    assert applied and applied[0]["left"] and applied[0]["right"] and applied[0]["head"]
    assert abs(item["u0"] - 1.0) < 0.03
    assert abs(item["u1"] - 2.4) < 0.03
    assert abs(item["v0"] - 0.90) < 0.03
    assert abs(item["v1"] - 2.10) < 0.03
    assert item["line_edges"]["left"] is True


def test_single_view_outlier_far_from_the_grid_is_rejected() -> None:
    """A lone one-view jamb far from the grid edge must not move the opening."""
    config = _enabled()
    item = {"type": "window", "u0": 1.0, "u1": 2.4, "v0": 0.9, "v1": 2.1}
    before = dict(item)
    edges = [LineEdge(KIND_JAMB, 1.40, 1.405, 0.90, 2.10, 1, 0.9, 1.2)]

    applied = apply_line_edges([item], edges, config)

    assert applied == []
    assert item == before


def test_switch_off_detection_matches_the_baseline() -> None:
    rect = (1.0, 2.4, 0.9, 2.1)
    evidence, plan, config = build_evidence(Scene(holes=[rect], windows=[rect]))
    baseline = detect_openings({evidence.line.id: evidence}, [], plan, config)
    off = detect_openings(
        {evidence.line.id: evidence},
        [],
        plan,
        config,
        line_edges=None,
        photo_evidence=None,
    )
    assert [o.to_dict() for o in baseline.openings] == [
        o.to_dict() for o in off.openings
    ]


def test_line_edges_for_wall_filters_kinds_and_projects_uv() -> None:
    config = _enabled()
    plan = make_plan(4.0)
    line = wall_lines(plan, config)[0]
    arrays = {
        "endpoints": np.array(
            [
                [[1.0, 0.0, 0.5], [1.02, 0.0, 1.5]],  # jamb: kept
                [[1.0, 0.0, 2.10], [2.0, 0.0, 2.12]],  # head: kept
                [[0.5, 0.0, 0.5], [0.5, 0.0, 1.5]],  # wall/floor: kind filtered
                [[1.5, 0.5, 0.5], [1.5, 0.5, 1.5]],  # jamb too far off the wall plane
                [[2.5, 0.0, 0.5], [2.52, 0.0, 0.6]],  # jamb too short
            ],
            dtype=np.float64,
        ),
        "kind": np.array([KIND_JAMB, KIND_HEAD, KIND_WALL_FLOOR, KIND_JAMB, KIND_JAMB]),
        "kind_share": np.array([0.9, 0.9, 0.9, 0.9, 0.9]),
        "n_views": np.array([3, 3, 3, 3, 3]),
    }

    edges = line_edges_for_wall(arrays, line, plan, config)

    assert len(edges) == 2
    jamb, head = edges
    assert jamb.kind == KIND_JAMB and abs(jamb.u0 - 1.0) < 1e-6
    assert abs(jamb.u1 - 1.02) < 1e-6
    assert abs(jamb.v0 - 0.5) < 1e-6 and abs(jamb.v1 - 1.5) < 1e-6
    assert head.kind == KIND_HEAD and abs(head.u0 - 1.0) < 1e-6
    assert abs(head.u1 - 2.0) < 1e-6
    assert abs(head.v0 - 2.10) < 1e-6 and abs(head.v1 - 2.12) < 1e-6


def test_config_hash_excludes_disabled_switches_and_includes_enabled_ones() -> None:
    base = load_openings_config()
    disabled_but_changed = load_openings_config(
        overrides={"line_edges": {"max_distance_m": 0.8}}
    )
    assert config_hash(base) == config_hash(disabled_but_changed)

    enabled = load_openings_config(overrides={"line_edges": {"enabled": True}})
    enabled_changed = load_openings_config(
        overrides={"line_edges": {"enabled": True, "max_distance_m": 0.8}}
    )
    assert config_hash(base) != config_hash(enabled)
    assert config_hash(enabled) != config_hash(enabled_changed)
    assert "line_edges" not in fingerprint_payload(base)
    assert "line_edges" in fingerprint_payload(enabled)

    evidence_disabled = load_openings_config(
        overrides={"window_mirror_evidence": {"min_overlap": 0.9}}
    )
    assert config_hash(base) == config_hash(evidence_disabled)
    evidence_enabled = load_openings_config(
        overrides={"window_mirror_evidence": {"enabled": True}}
    )
    assert config_hash(base) != config_hash(evidence_enabled)

    # the pre-existing threshold behaviour is unchanged
    assert config_hash(base) != config_hash(
        load_openings_config(overrides={"windows": {"threshold": 0.5}})
    )
