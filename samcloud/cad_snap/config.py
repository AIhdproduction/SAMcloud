# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Settings of the CAD-edge snap (``config/cad_snap.yml``, overlay section ``cad_snap``)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from dataclasses import field as dc_field
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from samcloud.lines3d.boundaries import (
    KIND_HEAD,
    KIND_JAMB,
    KIND_WALL_CEILING,
    KIND_WALL_FLOOR,
)

CONFIG_NAME = "cad_snap.yml"


@dataclass(frozen=True, slots=True)
class QualityGates:
    min_views: int = 3
    max_reproj_px: float = 1.5
    max_cloud_dist_m: float = 0.20
    allow_unknown_cloud_dist: bool = True
    min_length_m: float = 0.10


@dataclass(frozen=True, slots=True)
class FieldSettings:
    band_margin_m: float = 0.03
    direction_cluster_deg: float = 10.0
    min_pair_angle_deg: float = 25.0
    max_corner_factor: float = 2.5


@dataclass(frozen=True, slots=True)
class TypeSettings:
    """Matching rules of one element type (lengths in metres)."""

    enabled: bool = True
    tolerance_m: float = 0.15
    max_shift_m: float = 0.15
    max_angle_deg: float = 5.0
    min_overlap_fraction: float = 0.5
    min_overlap_m: float = 1.0
    min_line_overlap_m: float = 0.15
    z_margin_m: float = 0.10
    use_vertical_lines: bool = False
    vertical_evidence_m: float = 0.5
    min_vertical_m: float = 0.30
    conflict_gap_m: float = 0.05
    conflict_share: float = 0.30
    inlier_m: float = 0.04
    min_shift_m: float = 0.005
    allow_rotation: bool = False
    max_rotation_deg: float = 1.0
    run_max_angle_deg: float = 5.0
    run_min_length_m: float = 1.0
    min_width_m: float = 0.40
    # Horizontal lines must lie in the lower part of the element's height window (1.0 = anywhere): buildings use 0.75 so
    # that eave / gutter / roof-edge lines never move a facade footprint.
    horizontal_max_rel_z: float = 1.0
    # Evidence strength: at least ``min_lines`` agreeing lines, or one line seen in >= ``single_line_min_views`` photos.
    min_lines: int = 1
    single_line_min_views: int = 0
    # Lines confirming the CAD position (|offset| <= inlier) with at least this weight share keep the element (aligned).
    keep_share: float = 1.01
    # Two-face elements whose CAD line is the axis between both physical edges (curbs): lines are needed on BOTH faces and
    # the shift is the mean of the per-face medians (a single edge never pulls the axis by half a width).
    two_face_axis: bool = False
    use_horizontal_lines: bool = True
    # Extra class rule for horizontal lines only (e.g. walls: wall | floor or wall | ceiling junctions); empty = none.
    horizontal_classes: tuple[tuple[tuple[Any, ...], tuple[Any, ...]], ...] = ()
    # Walls: horizontal lines must not lie behind the measured room face (inside the wall body) by more than inlier_m.
    horizontal_room_side_only: bool = False
    # Two-face solids (walls): False = only the face with line evidence moves and the thickness changes within
    # [min_thickness_m, max_thickness_m] (outside: both faces move together); True = the whole wall moves rigidly.
    move_far_face: bool = True
    min_thickness_m: float = 0.06
    max_thickness_m: float = 0.60
    classes: tuple[tuple[tuple[Any, ...], tuple[Any, ...]], ...] = ()
    # WP2 boundary kinds (``samcloud.lines3d.boundaries.KIND_*``): allowed line kinds of this element (empty = no rule)
    # and line kinds this element ignores.  A classified line (kind >= 0) must also carry min_kind_share evidence when
    # that is > 0; min_views > 0 additionally requires the line to be seen in that many independent views.
    kinds: tuple[int, ...] = ()
    exclude_kinds: tuple[int, ...] = ()
    min_kind_share: float = 0.0
    min_views: int = 0

    def class_ok(self, class_a: int, class_b: int) -> bool:
        """True when the class pair of a line is plausible for this element type (no rules = always)."""
        return pair_ok(self.classes, class_a, class_b)

    def horizontal_class_ok(self, class_a: int, class_b: int) -> bool:
        return pair_ok(self.horizontal_classes, class_a, class_b)


def pair_ok(rules: Any, class_a: int, class_b: int) -> bool:
    if not rules:
        return True
    for set_a, set_b in rules:
        if (_in(class_a, set_a) and _in(class_b, set_b)) or (_in(class_b, set_a) and _in(class_a, set_b)):
            return True
    return False


def _in(value: int, allowed: tuple[Any, ...]) -> bool:
    return "*" in allowed or int(value) in {int(item) for item in allowed if item != "*"}


# Defaults after the held-out photo evaluations of 2026-11-27 (rounds 2 and 3): only types that got measurably better are enabled.
_STRONG = {"max_shift_m": 0.08, "min_overlap_fraction": 0.6, "min_overlap_m": 2.0, "min_lines": 2, "single_line_min_views": 5, "keep_share": 0.25}
DEFAULT_TYPES: dict[str, TypeSettings] = {
    "wall": TypeSettings(**{**_STRONG, "keep_share": 1.01}, move_far_face=False, tolerance_m=0.12, use_vertical_lines=True, vertical_evidence_m=1.0, horizontal_room_side_only=True,
                         classes=(((100,), ("*",)), ((103, 104), ("*",))), horizontal_classes=(((100,), (101, 102)),)),
    "opening_jamb": TypeSettings(tolerance_m=0.10, max_shift_m=0.08, min_vertical_m=0.5, inlier_m=0.03, conflict_gap_m=0.04, min_lines=2, single_line_min_views=5,
                                 classes=(((103, 104), ("*",)), ((100,), (103, 104, 102, 101)))),
    "curb": TypeSettings(**{**_STRONG, "min_lines": 1}, enabled=False, tolerance_m=0.20, min_line_overlap_m=0.3, z_margin_m=0.3,
                         conflict_gap_m=0.08, inlier_m=0.04, min_shift_m=0.01, two_face_axis=True, run_min_length_m=0.8,
                         classes=(((74,), ("*",)), ((11, 73), (11, 73, 2, 3)))),
    "paving": TypeSettings(**_STRONG, enabled=False, tolerance_m=0.20, min_line_overlap_m=0.3, z_margin_m=0.3, conflict_gap_m=0.08,
                           inlier_m=0.04, min_shift_m=0.01, run_min_length_m=0.8, classes=(((11, 73, 74), ("*",)),)),
    "building_outline": TypeSettings(**_STRONG, enabled=False, tolerance_m=0.20, min_line_overlap_m=0.3, z_margin_m=0.5,
                                     use_vertical_lines=True, min_vertical_m=0.8, conflict_gap_m=0.08, inlier_m=0.05, min_shift_m=0.01,
                                     horizontal_max_rel_z=0.75, classes=(((6,), ("*",)),)),
    "site_wall": TypeSettings(**_STRONG, enabled=False, tolerance_m=0.15, min_line_overlap_m=0.3, z_margin_m=0.3, conflict_gap_m=0.06,
                              inlier_m=0.04, min_shift_m=0.01, classes=(((72,), ("*",)),)),
    "fence": TypeSettings(**_STRONG, enabled=False, tolerance_m=0.15, min_line_overlap_m=0.3, z_margin_m=0.4, conflict_gap_m=0.06,
                          inlier_m=0.04, min_shift_m=0.01, classes=(((77,), ("*",)),)),
    # Kind-matched indoor evidence (default off): walls hidden behind furniture / curtains still snap to the wall|floor
    # or wall|ceiling junction, and door / window edges snap to jamb / head lines.  Only one type owns each kind.
    "wall_floor": TypeSettings(
        enabled=False, kinds=(KIND_WALL_FLOOR,), tolerance_m=0.12, max_shift_m=0.08, max_angle_deg=5.0,
        min_overlap_fraction=0.5, min_overlap_m=1.0, min_line_overlap_m=0.20, z_margin_m=0.10, inlier_m=0.04,
        min_shift_m=0.005, min_lines=1, single_line_min_views=2, keep_share=1.01, min_kind_share=0.6, min_views=2,
        move_far_face=False, min_thickness_m=0.06, max_thickness_m=0.60, use_vertical_lines=False,
        use_horizontal_lines=True, horizontal_room_side_only=True,
    ),
    "wall_ceiling": TypeSettings(
        enabled=False, kinds=(KIND_WALL_CEILING,), tolerance_m=0.12, max_shift_m=0.08, max_angle_deg=5.0,
        min_overlap_fraction=0.5, min_overlap_m=1.0, min_line_overlap_m=0.20, z_margin_m=0.10, inlier_m=0.04,
        min_shift_m=0.005, min_lines=1, single_line_min_views=2, keep_share=1.01, min_kind_share=0.6, min_views=2,
        move_far_face=False, min_thickness_m=0.06, max_thickness_m=0.60, use_vertical_lines=False,
        use_horizontal_lines=True, horizontal_room_side_only=True,
    ),
    "opening_edge": TypeSettings(
        enabled=False, kinds=(KIND_JAMB, KIND_HEAD), min_kind_share=0.6, min_views=2, tolerance_m=0.10,
        max_shift_m=0.08, max_angle_deg=5.0, min_vertical_m=0.5, z_margin_m=0.10, conflict_gap_m=0.04,
        conflict_share=0.30, inlier_m=0.03, min_shift_m=0.005, min_lines=1, single_line_min_views=2,
        min_width_m=0.40, use_vertical_lines=True, use_horizontal_lines=True,
    ),
}


@dataclass(frozen=True, slots=True)
class CadSnapSettings:
    enabled: bool = False
    lines_path: str = ""
    quality: QualityGates = dc_field(default_factory=QualityGates)
    field: FieldSettings = dc_field(default_factory=FieldSettings)
    types: dict[str, TypeSettings] = dc_field(default_factory=lambda: dict(DEFAULT_TYPES))

    def type(self, name: str) -> TypeSettings:
        return self.types.get(name) or DEFAULT_TYPES.get(name) or TypeSettings()

    def lines_file(self, project_dir: Path | str) -> Path:
        """The lines file of a project: ``lines_path`` (absolute or project-relative) or ``<project>/lines3d/lines3d.npz``."""
        if self.lines_path:
            path = Path(self.lines_path)
            return path if path.is_absolute() else Path(project_dir) / path
        return Path(project_dir) / "lines3d" / "lines3d.npz"

    def as_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self), default=list))


def _dataclass_from(cls: Any, data: Mapping[str, Any] | None, base: Any = None) -> Any:
    base = base if base is not None else cls()
    if not data:
        return base
    names = {item.name for item in fields(cls)}
    current = {item.name: getattr(base, item.name) for item in fields(cls)}
    current.update({key: value for key, value in data.items() if key in names})
    return cls(**current)


def _type_settings(name: str, data: Mapping[str, Any] | None) -> TypeSettings:
    base = DEFAULT_TYPES.get(name, TypeSettings())
    if not data:
        return base
    values = dict(data)
    for key in ("classes", "horizontal_classes"):
        if key in values:
            values[key] = tuple(
                (tuple(pair[0]), tuple(pair[1])) for pair in (values[key] or ()) if isinstance(pair, (list, tuple)) and len(pair) == 2
            )
    for key in ("kinds", "exclude_kinds"):
        if key in values:
            values[key] = tuple(int(item) for item in (values[key] or ()))
    return _dataclass_from(TypeSettings, values, base)


def settings_from_mapping(data: Mapping[str, Any] | None) -> CadSnapSettings:
    """Settings from a mapping shaped like ``config/cad_snap.yml``; missing keys keep the defaults."""
    data = dict(data or {})
    types = dict(DEFAULT_TYPES)
    for name, value in (data.get("types") or {}).items():
        types[str(name)] = _type_settings(str(name), value if isinstance(value, Mapping) else None)
    return CadSnapSettings(
        enabled=bool(data.get("enabled", False)),
        lines_path=str(data.get("lines_path") or ""),
        quality=_dataclass_from(QualityGates, data.get("quality")),
        field=_dataclass_from(FieldSettings, data.get("field")),
        types=types,
    )


def load_cad_snap_settings() -> CadSnapSettings:
    """``config/cad_snap.yml`` plus the ``cad_snap`` section of ``SAMCLOUD_CONFIG_OVERLAY``; defaults if the file is missing."""
    from samcloud.core.configuration import apply_config_overlay, load_yaml
    from samcloud.core.paths import CONFIG_DIRECTORY

    path = CONFIG_DIRECTORY / CONFIG_NAME
    data = load_yaml(path) if path.is_file() else {}
    return settings_from_mapping(apply_config_overlay(CONFIG_NAME, data))


def cad_snap_fingerprint(project_dir: Path | str, settings: CadSnapSettings | None = None) -> str | None:
    """Cache key of the snap: None when disabled (callers keep their fingerprint), else config + lines file stamp + code."""
    chosen = settings if settings is not None else load_cad_snap_settings()
    if not chosen.enabled:
        return None
    lines = chosen.lines_file(project_dir)
    stamp: Any = None
    if lines.is_file():
        stat = lines.stat()
        stamp = [str(lines.resolve()), stat.st_mtime_ns, stat.st_size]
    payload = {"settings": chosen.as_dict(), "lines": stamp, "code": _code_fingerprint()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _code_fingerprint() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()
