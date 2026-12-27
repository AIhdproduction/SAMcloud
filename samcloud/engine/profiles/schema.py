# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Load and validate ``config/class_profiles.yml``.

File layout (everything is off unless switched on)::

    version: 1
    indoor:                       # one section per class set (indoor, outdoor)
      enabled: false              # master switch of this section (hooks do nothing while false)
      mode: apply                 # apply | audit (audit = report only, labels untouched)
      before_superpoint: true     # indoor hook 1: after plane_fill, before superpoint_vote
      after_superpoint: false     # indoor hook 2: after superpoint_vote
      after_instances: false      # indoor stage at the end of step 6 (inside the indoor cleanup chain)
      segment_source: component   # default source: instance | superpoint | component | point
      fallback_source: component  # for points without instance / superpoint id
      component_voxel_m: 0.05     # same-class sparse-voxel components (26-neighbourhood by default)
      component_connectivity: 26  # 6 | 18 | 26
      neighbour_voxel_m: 0.05     # voxel of the contact / support / colour-ring histograms
      floor_cell_m: 1.0           # local floor / ceiling grid
      instance_attach_m: 0.05     # nearest-neighbour radius when mapping instance ids onto the cloud
      conflicts:                  # specific-over-generic pairs, evaluated before the class checks
        - {specific: railing, generic: wall, ratio: 0.4, evidence: [top2, win], min_points: 20}
      classes:
        wall:
          enabled: false
          segment_source: component
          priority: 0             # higher first: conflict ties, reporting order
          require: all            # all | any  (how the checks combine)
          checks:
            - {name: orientation, params: {surface: vertical, max_angle_deg: 15}}
            - {name: height_band, id: reaches_floor, params: {reference: local_floor, stat: min, max: 0.3}}
          on_fail: [host, top2, win2, neighbour, unknown]
          # or with parameters: [{neighbour: {min_share: 0.2}}, {delete_if_isolated: {radius_m: 0.2, max_points: 50}}]
          fine_terms:             # sub-profiles for segments whose dominant fine term matches
            bed: {mode: extend, checks: [...], on_fail: [...]}
    outdoor:
      enabled: false
      before_majority: true       # outdoor hook 1: after rules/neighbour_reassign, before neighbourhood_majority
      after_majority: false       # outdoor hook 2: after neighbourhood_majority
      ...
    indoor_cleanup:               # the indoor cleanup chain; validated by samcloud.engine.indoor_cleanup.config
      enabled: false
      ...

Class names are resolved against ``config/classes.json`` (first token of each class entry, then the
other comma-separated tokens as aliases when they are unambiguous). Unknown keys, check names, check
parameters, actions and class names raise :class:`ProfileError`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from samcloud.engine.profiles.checks import CHECKS

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROFILES_PATH = PROJECT_ROOT / "config" / "class_profiles.yml"
DEFAULT_CLASSES_JSON = PROJECT_ROOT / "config" / "classes.json"

CLASS_SETS = ("indoor", "outdoor")
SEGMENT_SOURCES = ("instance", "superpoint", "component", "point")
ACTIONS: dict[str, dict[str, Any]] = {
    # action -> accepted parameters with defaults
    "host": {"classes": None, "min_share": 0.0},
    "top2": {"min_share": 0.3},
    "win2": {"min_share": 0.3},
    "neighbour": {"classes": None, "min_share": 0.05},
    "unknown": {},
    "delete_if_isolated": {"radius_m": 0.2, "max_points": 50},
    "keep": {},
}
STAGE_FLAGS = {"indoor": ("before_superpoint", "after_superpoint"), "outdoor": ("before_majority", "after_majority")}
EXTRA_STAGE_FLAGS = {"indoor": ("after_instances",), "outdoor": ()}  # off unless switched on
OTHER_SECTIONS = ("indoor_cleanup", "level_fill", "window_filter")  # top-level sections owned by other modules (not parsed here)
SECTION_DEFAULTS: dict[str, dict[str, Any]] = {
    "indoor": {"component_voxel_m": 0.05, "neighbour_voxel_m": 0.05},
    "outdoor": {"component_voxel_m": 0.5, "neighbour_voxel_m": 0.5},
}
_COMMON_SECTION_DEFAULTS: dict[str, Any] = {
    "enabled": False, "mode": "apply", "segment_source": "component", "fallback_source": "component",
    "component_connectivity": 26, "floor_cell_m": 1.0, "instance_attach_m": 0.05,
}
EVIDENCE_KINDS = ("top1", "top2", "win")


class ProfileError(ValueError):
    """Invalid class profile configuration."""


@dataclass
class CheckSpec:
    name: str
    params: dict[str, Any]
    id: str
    enabled: bool = True


@dataclass
class ActionSpec:
    action: str
    params: dict[str, Any]


@dataclass
class FineTermProfile:
    label: str
    checks: list[CheckSpec]
    on_fail: list[ActionSpec] | None
    mode: str = "extend"  # extend: base checks + these; replace: only these


@dataclass
class ClassProfile:
    name: str
    class_id: int
    enabled: bool = False
    segment_source: str | None = None
    priority: int = 0
    require: str = "all"
    checks: list[CheckSpec] = field(default_factory=list)
    on_fail: list[ActionSpec] = field(default_factory=list)
    fine_terms: dict[str, FineTermProfile] = field(default_factory=dict)

    @property
    def active(self) -> bool:
        return self.enabled and any(check.enabled for check in self.checks)


@dataclass
class ConflictSpec:
    specific: str
    generic: str
    specific_id: int
    generic_id: int
    ratio: float
    evidence: tuple[str, ...] = ("top2", "win")
    min_points: int = 1
    require_profile: bool = True
    enabled: bool = True


@dataclass
class SectionProfiles:
    class_set: str
    class_names: list[str]  # first tokens, index 0 = class id 1
    settings: dict[str, Any]
    classes: dict[int, ClassProfile]
    conflicts: list[ConflictSpec]

    @property
    def enabled(self) -> bool:
        return bool(self.settings.get("enabled", False))

    @property
    def mode(self) -> str:
        return str(self.settings.get("mode", "apply"))

    def stage_enabled(self, stage: str) -> bool:
        """Whether a hook stage runs (section enabled, stage flag on, anything active)."""
        return self.enabled and bool(self.settings.get(stage, False)) and self.has_work

    @property
    def has_work(self) -> bool:
        return any(profile.active for profile in self.classes.values()) or any(c.enabled for c in self.conflicts)

    def profile(self, class_id: int) -> ClassProfile | None:
        profile = self.classes.get(int(class_id))
        return profile if profile is not None and profile.active else None

    def source_for(self, class_id: int) -> str:
        profile = self.classes.get(int(class_id))
        return (profile.segment_source if profile and profile.segment_source else None) or self.settings["segment_source"]


# --------------------------------------------------------------------------- class names


def class_entries(class_set: str, classes_json: Path | str | None = None) -> list[str]:
    path = Path(classes_json) if classes_json else DEFAULT_CLASSES_JSON
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if class_set not in data:
        raise ProfileError(f"Class set {class_set!r} not found in {path}")
    return [str(entry) for entry in data[class_set]]


class ClassNameResolver:
    """First token of each class entry, then unambiguous aliases; ``unknown`` is 0."""

    def __init__(self, entries: list[str]):
        self.names = [entry.split(",", 1)[0].strip().lower() for entry in entries]
        self.ids: dict[str, int] = {"unknown": 0}
        for index, name in enumerate(self.names, start=1):
            self.ids.setdefault(name, index)
        alias_owner: dict[str, set[int]] = {}
        for index, entry in enumerate(entries, start=1):
            for token in entry.split(",")[1:]:
                token = token.strip().lower()
                if token and token not in self.ids:
                    alias_owner.setdefault(token, set()).add(index)
        self.aliases = {token: next(iter(owners)) for token, owners in alias_owner.items() if len(owners) == 1}
        self.ambiguous = {token for token, owners in alias_owner.items() if len(owners) > 1}

    def resolve(self, name: str) -> int:
        key = str(name).strip().lower()
        if key in self.ids:
            return self.ids[key]
        if key in self.aliases:
            return self.aliases[key]
        if key in self.ambiguous:
            raise ProfileError(f"Class name {name!r} is an alias of several classes; use the first token")
        raise ProfileError(f"Unknown class name {name!r}")

    def name(self, class_id: int) -> str:
        if class_id == 0:
            return "unknown"
        if 1 <= class_id <= len(self.names):
            return self.names[class_id - 1]
        return str(class_id)


# --------------------------------------------------------------------------- validation helpers


def _mapping(value: Any, where: str) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ProfileError(f"{where} must be a mapping")
    return value


def _reject_unknown(data: dict, allowed: set[str] | tuple[str, ...], where: str) -> None:
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise ProfileError(f"{where}: unknown key(s) {', '.join(map(str, unknown))}")


def _class_list(values: Any, resolver: ClassNameResolver, where: str) -> list[str] | None:
    if values is None:
        return None
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, (list, tuple)):
        raise ProfileError(f"{where} must be a list of class names")
    return [resolver.name(resolver.resolve(value)) for value in values]  # normalised to first tokens


_CLASS_LIST_PARAMS = {"classes", "allowed", "forbidden", "host_classes"}


def parse_check(raw: Any, resolver: ClassNameResolver, where: str) -> CheckSpec:
    if isinstance(raw, str):
        raw = {"name": raw}
    raw = _mapping(raw, where)
    _reject_unknown(raw, {"name", "params", "id", "enabled"}, where)
    name = raw.get("name")
    if name not in CHECKS:
        raise ProfileError(f"{where}: unknown check {name!r} (known: {', '.join(sorted(CHECKS))})")
    definition = CHECKS[name]
    params = dict(_mapping(raw.get("params"), f"{where}.params"))
    _reject_unknown(params, definition.params, f"{where}.params ({name})")
    for key, allowed in definition.choices.items():
        if key in params and params[key] not in allowed:
            raise ProfileError(f"{where}.params.{key}: {params[key]!r} not in {list(allowed)}")
    for key in _CLASS_LIST_PARAMS & set(params):
        params[key] = _class_list(params[key], resolver, f"{where}.params.{key}")
    if definition.validate is not None:
        try:
            definition.validate({**definition.params, **params})
        except ValueError as error:
            raise ProfileError(f"{where}: {error}") from error
    return CheckSpec(name=name, params=params, id=str(raw.get("id") or name), enabled=bool(raw.get("enabled", True)))


def parse_actions(raw: Any, resolver: ClassNameResolver, where: str) -> list[ActionSpec]:
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ProfileError(f"{where} must be a list")
    actions = []
    for position, item in enumerate(raw):
        here = f"{where}[{position}]"
        if isinstance(item, str):
            name, params = item, {}
        else:
            item = _mapping(item, here)
            if len(item) != 1:
                raise ProfileError(f"{here}: one action per entry, e.g. {{neighbour: {{min_share: 0.1}}}}")
            name, params = next(iter(item.items()))
            params = dict(_mapping(params, here))
        if name not in ACTIONS:
            raise ProfileError(f"{here}: unknown on_fail action {name!r} (known: {', '.join(ACTIONS)})")
        _reject_unknown(params, ACTIONS[name], f"{here} ({name})")
        if "classes" in params:
            params["classes"] = _class_list(params["classes"], resolver, f"{here}.classes")
        actions.append(ActionSpec(name, {**ACTIONS[name], **params}))
    return actions


def _segment_source(value: Any, where: str) -> str | None:
    if value is None:
        return None
    if value not in SEGMENT_SOURCES:
        raise ProfileError(f"{where}: segment_source {value!r} not in {list(SEGMENT_SOURCES)}")
    return str(value)


def parse_class_profile(name: str, raw: Any, resolver: ClassNameResolver, where: str) -> ClassProfile:
    raw = _mapping(raw, where)
    _reject_unknown(raw, {"enabled", "segment_source", "priority", "require", "checks", "on_fail", "fine_terms"}, where)
    class_id = resolver.resolve(name)
    if class_id == 0:
        raise ProfileError(f"{where}: 'unknown' cannot have a profile")
    require = str(raw.get("require", "all"))
    if require not in ("all", "any"):
        raise ProfileError(f"{where}.require must be 'all' or 'any'")
    checks_raw = raw.get("checks") or []
    if not isinstance(checks_raw, list):
        raise ProfileError(f"{where}.checks must be a list")
    checks = [parse_check(item, resolver, f"{where}.checks[{i}]") for i, item in enumerate(checks_raw)]
    ids = [check.id for check in checks]
    if len(ids) != len(set(ids)):
        raise ProfileError(f"{where}.checks: duplicate check id; give repeated checks an 'id'")
    fine_terms = {}
    for label, sub in _mapping(raw.get("fine_terms"), f"{where}.fine_terms").items():
        here = f"{where}.fine_terms.{label}"
        sub = _mapping(sub, here)
        _reject_unknown(sub, {"mode", "checks", "on_fail"}, here)
        mode = str(sub.get("mode", "extend"))
        if mode not in ("extend", "replace"):
            raise ProfileError(f"{here}.mode must be 'extend' or 'replace'")
        sub_checks = [parse_check(item, resolver, f"{here}.checks[{i}]") for i, item in enumerate(sub.get("checks") or [])]
        on_fail = parse_actions(sub.get("on_fail"), resolver, f"{here}.on_fail") if "on_fail" in sub else None
        fine_terms[str(label).strip().lower()] = FineTermProfile(str(label).strip().lower(), sub_checks, on_fail, mode)
    return ClassProfile(
        name=resolver.name(class_id), class_id=class_id, enabled=bool(raw.get("enabled", False)),
        segment_source=_segment_source(raw.get("segment_source"), where), priority=int(raw.get("priority", 0)),
        require=require, checks=checks, on_fail=parse_actions(raw.get("on_fail"), resolver, f"{where}.on_fail"),
        fine_terms=fine_terms,
    )


def parse_conflict(raw: Any, resolver: ClassNameResolver, where: str) -> ConflictSpec:
    raw = _mapping(raw, where)
    _reject_unknown(raw, {"specific", "generic", "ratio", "evidence", "min_points", "require_profile", "enabled"},
                    where)
    for key in ("specific", "generic", "ratio"):
        if key not in raw:
            raise ProfileError(f"{where}: missing {key!r}")
    evidence = raw.get("evidence", ["top2", "win"])
    evidence = [evidence] if isinstance(evidence, str) else list(evidence)
    bad = [kind for kind in evidence if kind not in EVIDENCE_KINDS]
    if bad or not evidence:
        raise ProfileError(f"{where}.evidence must be a non-empty subset of {list(EVIDENCE_KINDS)}")
    specific_id, generic_id = resolver.resolve(raw["specific"]), resolver.resolve(raw["generic"])
    if specific_id == generic_id or 0 in (specific_id, generic_id):
        raise ProfileError(f"{where}: specific and generic must be two different known classes")
    ratio = float(raw["ratio"])
    if not 0.0 < ratio <= 1.0:
        raise ProfileError(f"{where}.ratio must be in (0, 1]")
    return ConflictSpec(
        specific=resolver.name(specific_id), generic=resolver.name(generic_id), specific_id=specific_id,
        generic_id=generic_id, ratio=ratio, evidence=tuple(evidence), min_points=int(raw.get("min_points", 1)),
        require_profile=bool(raw.get("require_profile", True)), enabled=bool(raw.get("enabled", True)),
    )


def parse_section(class_set: str, raw: Any, entries: list[str]) -> SectionProfiles:
    if class_set not in CLASS_SETS:
        raise ProfileError(f"Unknown class set {class_set!r}")
    raw = _mapping(raw, class_set)
    allowed = set(_COMMON_SECTION_DEFAULTS) | set(SECTION_DEFAULTS[class_set]) | set(STAGE_FLAGS[class_set]) \
        | set(EXTRA_STAGE_FLAGS[class_set]) | {"classes", "conflicts"}
    _reject_unknown(raw, allowed, class_set)
    resolver = ClassNameResolver(entries)
    settings = {**_COMMON_SECTION_DEFAULTS, **SECTION_DEFAULTS[class_set],
                STAGE_FLAGS[class_set][0]: True, STAGE_FLAGS[class_set][1]: False,
                **{flag: False for flag in EXTRA_STAGE_FLAGS[class_set]}}
    settings.update({key: value for key, value in raw.items() if key not in ("classes", "conflicts")})
    if settings["mode"] not in ("apply", "audit"):
        raise ProfileError(f"{class_set}.mode must be 'apply' or 'audit'")
    for key in ("segment_source", "fallback_source"):
        _segment_source(settings[key], f"{class_set}.{key}")
    if settings["fallback_source"] in ("instance", "superpoint"):
        raise ProfileError(f"{class_set}.fallback_source must be 'component' or 'point'")
    if int(settings["component_connectivity"]) not in (6, 18, 26):
        raise ProfileError(f"{class_set}.component_connectivity must be 6, 18 or 26")
    for key in ("component_voxel_m", "neighbour_voxel_m", "floor_cell_m", "instance_attach_m"):
        if not float(settings[key]) > 0:
            raise ProfileError(f"{class_set}.{key} must be > 0")
    classes: dict[int, ClassProfile] = {}
    for name, profile_raw in _mapping(raw.get("classes"), f"{class_set}.classes").items():
        profile = parse_class_profile(str(name), profile_raw, resolver, f"{class_set}.classes.{name}")
        if profile.class_id in classes:
            raise ProfileError(f"{class_set}.classes: class {profile.name!r} configured twice")
        classes[profile.class_id] = profile
    conflicts_raw = raw.get("conflicts") or []
    if not isinstance(conflicts_raw, list):
        raise ProfileError(f"{class_set}.conflicts must be a list")
    conflicts = [parse_conflict(item, resolver, f"{class_set}.conflicts[{i}]") for i, item in enumerate(conflicts_raw)]
    return SectionProfiles(class_set, resolver.names, settings, classes, conflicts)


def parse_profiles(data: Any, classes_json: Path | str | None = None) -> dict[str, SectionProfiles]:
    data = _mapping(data, "class_profiles")
    _reject_unknown(data, {"version", *CLASS_SETS, *OTHER_SECTIONS}, "class_profiles")
    version = int(data.get("version", 1))
    if version != 1:
        raise ProfileError(f"Unsupported class_profiles version {version}")
    return {class_set: parse_section(class_set, data.get(class_set), class_entries(class_set, classes_json))
            for class_set in CLASS_SETS}


def load_profiles(path: Path | str | None = None, classes_json: Path | str | None = None) -> dict[str, SectionProfiles]:
    """Load both sections; a missing file yields disabled sections."""
    path = Path(path) if path else DEFAULT_PROFILES_PATH
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return parse_profiles(data or {}, classes_json)


def load_section(class_set: str, path: Path | str | None = None,
                 classes_json: Path | str | None = None) -> SectionProfiles:
    return load_profiles(path, classes_json)[class_set]
