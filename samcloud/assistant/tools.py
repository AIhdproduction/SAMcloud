# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The fixed tools of the AI assistant: read / measure tools and one edit tool per edit operation.

The tools come from the project's domain (:mod:`samcloud.assistant.domains`) and its tool tier: :func:`tool_specs` lists
them for the model, :func:`dispatch` runs one call with the domain of the :class:`ToolContext` (indoor when it has none).
This module also holds the indoor tools (:func:`indoor_read_tools`, :func:`indoor_edit_tools`).

The model never gets code, shell or file access: it can only call the tools of :func:`tool_specs`.  :func:`dispatch`
runs one tool call against a :class:`ToolContext` and always returns a :class:`ToolResult` (compact JSON in metres),
never an exception: edit errors, a missing point cloud and bad arguments become error results the model can react to.

SAMcloud rules enforced here (not only in the prompt):

* edits only go through :class:`samcloud.assistant.edits.Proposal` (all or nothing, base plan never mutated);
* ``add_furniture`` with ``manual=true`` is refused (``assistant.edit.manual_not_allowed``) unless the session was
  started with ``allow_manual=True`` (the user explicitly answered "set it anyway");
* internal parameters (names starting with ``_``) are never accepted from the model;
* section images are only produced when images are allowed (``text_only`` off and an image-capable model).
"""

from __future__ import annotations

import copy
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from samcloud.assistant.domains.base import TIER_ELEMENTS, ToolDef, normalize_tier
from samcloud.assistant.edits import MAX_WALL_EXTEND_M, EditError, EditOp, Proposal, _number, op_schemas
from samcloud.assistant.pointcloud import CloudUnavailable
from samcloud.assistant.providers.base import ToolCall, ToolSpec
from samcloud.bim.plan_model import BuildingPlan

LOGGER = logging.getLogger(__name__)

MAX_LIST_ROWS = 60  # list_elements: rows returned before truncation
MAX_JSON_LIST = 40  # any other list in a tool result
MAX_RESULT_CHARS = 12000  # hard cap of one tool result (characters)
FLOAT_DIGITS = 3

READ_TOOL_NAMES: tuple[str, ...] = (
    "list_elements",
    "element_details",
    "points_in_box",
    "section",
    "fit_surface",
)
NO_EVIDENCE_KEY = "assistant.edit.no_evidence"
REASON_REQUIRED_KEY = "assistant.review.reason_required"
REASON_MIN_CHARS = 5
CLOUD_EDIT_OPS = (
    "add_furniture",
    "add_room",
    "set_room_heights",
    "convert_wall_to_furniture",
    "add_opening",
    "add_stair",
    "set_stair",
    "fit_furniture_from_photos",
    "refit_wall_from_photos",
)  # ops that measure
REASON_PARAMETER = {
    "type": "string",
    "minLength": REASON_MIN_CHARS,
    "description": "Why this change is right: the measurement or photo evidence, in one short sentence. "
    "Required; an edit without a reason is refused.",
}
EVIDENCE_PARAMETER = {
    "type": "string",
    "enum": ["photo", "points", "mixed"],
    "description": "What the change rests on: photo (photo views agree, the cloud is thin there), points (the point "
    "cloud) or mixed (both). Optional; stored with the edit.",
}
# tools left out of a review turn when the model's context window is small (rare, bulk or replaceable operations)
REVIEW_LEAN_DROP = frozenset(
    {
        "add_stair",  # Long schemas of free shapes: large windows only
        "set_stair",
        "delete_stair",
        "rename_element",  # set_furniture_class takes a name too
        "resize_ceiling_object",
        "add_custom_element",  # A small window uses place_object_type (library types) instead of the long schema
        "furniture_shape_probe",  # Slow optional TRELLIS probe and its structure op: large windows only
        "set_furniture_structure",
        "apply_to_kind",
        "rename_rooms_bulk",
        "cloud_quality",
        "photo_evidence",
        "fit_furniture_from_photos",
        "refit_wall_from_photos",
        "split_room",
        "merge_rooms",
        "move_opening_to_wall",
        "rotate_furniture",
        "move_ceiling_object",
        "set_ceiling_object_height",
        "split_wall",
        "list_elements",
        "wall_behind",
        "photos_at",
        "apply_to_category",
        "adjust_terrain",
        "move_fence_vertex",
        "move_site_wall_vertex",
        "add_manhole",
        "move_manhole",
        "set_manhole",
        "add_tree",
        "move_tree",
        "terrain_height",
        "merge_fences",
        "offset_site_wall",
        "set_site_wall",
        "scene_overview",
        "photo_overlay",
        "compare_to_photos",  # photo comparison loop with overlays: large windows only, like photo_overlay
        "facade_elevation",
    }
)
_CONFIRMATION_NOTES = (
    " Needs the user's confirmation before it is accepted.",
    " Needs the user's confirmation.",
    " Deletes the wall and the openings it hosts.",
    " Deletes a door, window or passage.",
)
MANUAL_NOT_ALLOWED_KEY = "assistant.edit.manual_not_allowed"

_BOX_SCHEMA = {
    "type": "object",
    "description": "Box in plan metres: {x: [x0, x1], y: [y0, y1], z: [z0, z1]}; z is the height above the floor (optional).",
    "properties": {
        "x": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 2,
            "maxItems": 2,
        },
        "y": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 2,
            "maxItems": 2,
        },
        "z": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 2,
            "maxItems": 2,
        },
    },
    "required": ["x", "y"],
}

_READ_SPECS: dict[str, tuple[str, dict[str, Any]]] = {
    "list_elements": (
        "List the plan elements compactly: id, type, label, main dimensions in metres, position in plan metres. "
        "Optional filters: kind (wall, opening, door, window, passage, furniture, room, ceiling_object), room (room id: only "
        "elements in that room), label (text contained in the label or id).",
        {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": [
                        "wall",
                        "opening",
                        "door",
                        "window",
                        "passage",
                        "furniture",
                        "room",
                        "ceiling_object",
                    ],
                },
                "room": {"type": "string", "description": "Room id, e.g. R001."},
                "label": {
                    "type": "string",
                    "description": "Text contained in the label or id.",
                },
            },
            "additionalProperties": False,
        },
    ),
    "element_details": (
        "Everything about one element (metres, plan metres): geometry, host wall, neighbours, rooms, sources.",
        {
            "type": "object",
            "properties": {
                "id": {
                    "type": "string",
                    "description": "Plan id, e.g. W003, O002, F007, R001.",
                }
            },
            "required": ["id"],
            "additionalProperties": False,
        },
    ),
    "points_in_box": (
        "Measure the classified point cloud inside a box: point count, height histogram (0.1 m bins, floor-relative), "
        "SAM3 classes and instances with their bounding boxes. Use it before adding anything: no points = no evidence.",
        {
            "type": "object",
            "properties": {"box": _BOX_SCHEMA},
            "required": ["box"],
            "additionalProperties": False,
        },
    ),
    "section": (
        "Horizontal floor-plan slice of the point cloud at height z_m above the floor (+-0.05 m): occupied outlines in plan "
        "metres, point and class counts. Optional box limits the area.",
        {
            "type": "object",
            "properties": {
                "z_m": {
                    "type": "number",
                    "description": "Height above the floor in metres (e.g. 1.0 for walls, 0.75 for tables).",
                },
                "box": _BOX_SCHEMA,
                "cell_m": {
                    "type": "number",
                    "minimum": 0.02,
                    "maximum": 0.5,
                    "description": "Grid cell size in metres (default 0.05).",
                },
            },
            "required": ["z_m"],
            "additionalProperties": False,
        },
    ),
    "fit_surface": (
        "Fit a surface in the point cloud inside a box: kind wall (face offset, normal; thickness and centreline when both "
        "faces are visible), table (top height and size), floor or ceiling (height). Measured values, metres.",
        {
            "type": "object",
            "properties": {
                "box": _BOX_SCHEMA,
                "kind": {
                    "type": "string",
                    "enum": ["wall", "table", "floor", "ceiling"],
                },
            },
            "required": ["box", "kind"],
            "additionalProperties": False,
        },
    ),
}

# extra usage notes appended to the edit tool descriptions of package B (units, sign conventions, defaults)
_EDIT_NOTES: dict[str, str] = {
    "extend_wall": "Use element_details to identify the start (p0) and end (p1). Positive metres extend that end. "
    "For a requested cut to a door or junction, use the distance along the wall to the crossing axis. "
    "Keep hosted openings inside. Extensions beyond 8 m require continuous wall points above furniture.",
    "move_wall": "Units: metres. offset_m > 0 moves the wall towards its face_a side (element_details tells which side "
    "that is), offset_m < 0 towards face_b; or give dx_m / dy_m in plan axes instead. chain (default true) also "
    "moves the collinear pieces of the same straight wall. Hosted openings, joining walls and room edges are "
    "recomputed by SAMcloud. Understand what the finished plan should look like: when another wall already runs there, "
    "prefer delete_wall, merge_walls or extend_wall (shorter) over shifting, and check the result before reporting.",
    "set_wall_thickness": "Units: metres (0.03-1.0). anchor: centre (default), face_a or face_b stays in place. chain "
    "(default true) changes the collinear pieces too. Rooms and joins follow automatically.",
    "delete_wall": "Deletes the wall and the openings it hosts. Needs the user's confirmation before it is accepted.",
    "set_opening": "Units: metres. width_m 0.3-6.0; sill_m windows only; head_m above the floor; shift_m moves the opening "
    "along its host wall (sign = wall direction). The opening must stay inside its wall.",
    "delete_opening": "Deletes a door, window or passage. Needs the user's confirmation before it is accepted.",
    "add_furniture": "box in plan metres around the object. SAMcloud measures the object from the point cloud (size, "
    "height, IFC class, DXF layer). Include the full height, not just the top. Check class counts with points_in_box. "
    "For thin coverage use photo_evidence with the specific kind and box, then fit_furniture_from_photos. "
    "manual=true is only allowed after the user explicitly said to place it anyway.",
    "move_furniture": "dx_m / dy_m in plan metres.",
    "rotate_furniture": "angle_deg counter-clockwise (positive) about the footprint centroid.",
    "delete_furniture": "Needs the user's confirmation before it is accepted.",
    "set_furniture_class": "kind from the enum; label, IFC class and layer follow automatically. name_de + name_en: a more "
    "precise name for the kind (cabinet: Schuhschrank / Shoe cabinet).",
    "rename_room": "name_de = German name, name_en = English name (1-60 characters each); both are stored and the DXF "
    "label / IFC space follow the export language. Standard names: Küche/Kitchen, Bad/Bathroom, "
    "Gäste-WC/Guest WC, Schlafen/Bedroom, Wohnen/Living, Wohnen / Küche = Living / Kitchen, Küche / Essen "
    "= Kitchen / Dining, Büro/Office, Flur/Hall, Essen/Dining, Abstellraum/Storage, Zimmer/Room.",
}


@dataclass
class ToolResult:
    """Outcome of one tool call: JSON text for the model, optional PNG images, error flag and i18n key."""

    content: str
    images: list[bytes] = field(default_factory=list)
    error: bool = False
    error_key: str | None = None
    error_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolContext:
    """What the tools of one turn act on.

    ``plan`` is the base plan of the turn; the read tools look at ``proposal.plan`` (the base with the edits of this turn).
    The point cloud is loaded lazily on first use by ``cloud_loader`` (or taken from ``cloud``); when it is unavailable
    the tools that need it return an error result.  ``domain`` (None = indoor) provides the tools, ``tier`` selects them.
    """

    plan: BuildingPlan
    proposal: Proposal
    settings: Any = None
    allow_manual: bool = False
    images_allowed: bool = False
    cloud: Any | None = None
    cloud_loader: Callable[[], Any] | None = None
    project: Path | None = None
    level_id: str | None = None
    domain: Any | None = (
        None  # AssistantDomain of the turn (None = the indoor plan tools)
    )
    tier: str = TIER_ELEMENTS  # tool tier of the turn ("elements" / "full")
    last_error_key: str | None = None  # key of the last failing tool call
    last_edit_key: str | None = (
        None  # key of the last failing edit call (None after a successful edit)
    )
    require_reason: bool = (
        False  # automatic review: every edit call needs a non-empty ``reason``
    )
    edit_reasons: dict[str, str] = field(
        default_factory=dict
    )  # {element id / tool name: reason} of the applied edits
    stats: dict[str, int] = field(
        default_factory=dict
    )  # counters of the turn (tool calls, errors, photos)
    # {element id: consistent views} of the photo_evidence measurements of this turn (server side, the only proof of
    # an edit's photo evidence besides a photo op's stored measurement; see samcloud.assistant.edit_evidence)
    photo_tool_views: dict[str, int] = field(default_factory=dict)
    # places where the user says something is missing (samcloud.assistant.markings): the add_* tools take their id
    markings: list[dict[str, Any]] = field(default_factory=list)
    marking_offset: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    _cloud_error: str | None = None

    @classmethod
    def for_project(
        cls,
        project: Path | str,
        level_id: str,
        plan: BuildingPlan,
        *,
        settings: Any = None,
        allow_manual: bool = False,
        images_allowed: bool = False,
        domain: Any = None,
        tier: str = TIER_ELEMENTS,
    ) -> "ToolContext":
        """Context with a lazy :class:`~samcloud.assistant.pointcloud.ProjectCloud` loader for one project level."""
        project_path = Path(project)

        def loader() -> Any:
            from samcloud.assistant.pointcloud import ProjectCloud

            return ProjectCloud.load(project_path, str(level_id), plan=plan)

        return cls(
            plan=plan,
            proposal=Proposal(plan),
            settings=settings,
            allow_manual=allow_manual,
            images_allowed=images_allowed,
            cloud_loader=loader,
            project=project_path,
            level_id=str(level_id),
            domain=domain,
            tier=normalize_tier(tier),
        )

    def get_cloud(self) -> Any:
        """The point cloud (loaded once); raises :class:`CloudUnavailable` when there is none."""
        if self.cloud is not None:
            return self.cloud
        if self._cloud_error is not None:
            raise CloudUnavailable(self._cloud_error)
        if self.cloud_loader is None:
            self._cloud_error = "no project point cloud"
            raise CloudUnavailable(self._cloud_error)
        try:
            self.cloud = self.cloud_loader()
        except CloudUnavailable as error:
            self._cloud_error = str(error) or "no project point cloud"
            raise
        except Exception as error:  # noqa: BLE001 - an unreadable cloud is "unavailable" for the tools
            LOGGER.warning(
                "assistant: point cloud could not be loaded (%s)", type(error).__name__
            )
            self._cloud_error = (
                f"point cloud could not be read ({type(error).__name__})"
            )
            raise CloudUnavailable(self._cloud_error) from None
        return self.cloud

    def cloud_or_none(self) -> Any | None:
        try:
            return self.get_cloud()
        except CloudUnavailable:
            return None


# ------------------------------------------------------------------------------------------------------------- specs


def tool_specs(
    domain: Any = None,
    tier: str = TIER_ELEMENTS,
    images_allowed: bool = False,
    *,
    review: bool = False,
    lean: bool = False,
) -> list[ToolSpec]:
    """All tools the model may call for ``domain`` (None = indoor) and ``tier``: read / measure tools first, then the
    edit tools (indoor: one per entry of ``edits.OPS``).

    ``review`` (the automatic review, nobody is asked): every edit tool gets a required ``reason`` parameter
    (:func:`dispatch` refuses an edit without one) and the chat notes about the user's confirmation are left out.
    ``lean`` (review with a small context window) leaves out the tools of :data:`REVIEW_LEAN_DROP`."""
    specs: list[ToolSpec] = []
    for tool in tool_defs(domain, tier):
        if lean and tool.name in REVIEW_LEAN_DROP:
            continue
        description = tool.description
        if images_allowed and tool.image_note:
            description += tool.image_note
        parameters = copy.deepcopy(tool.parameters)
        if lean and tool.name in LEAN_COMPACT_SCHEMAS:  # Long or often repeated descriptions, compact
            parameters = lean_schema(parameters)
            description = description.split(" Example:")[0]
        if review and tool.is_edit:
            for note in _CONFIRMATION_NOTES:
                description = description.replace(note, "")
            description = description.replace(
                " (only after the user confirmed)", ""
            ).strip()
            parameters.setdefault("properties", {})["reason"] = dict(REASON_PARAMETER)
            if not lean:  # a small context window leaves it out (the reason text is classified instead)
                parameters["properties"].setdefault("evidence", dict(EVIDENCE_PARAMETER))
            parameters["required"] = [*list(parameters.get("required") or []), "reason"]
        specs.append(ToolSpec(tool.name, description, parameters))
    return specs


LEAN_COMPACT_SCHEMAS = frozenset(
    {"add_custom_element", "delete_wall", "delete_opening", "delete_furniture", "delete_ceiling_object", "set_furniture_class"}
)


def lean_schema(schema: Any) -> Any:
    """A JSON schema without descriptions and with the items of arrays of objects reduced to ``{"type": "object"}``
    (the same parameters, fewer tokens for a small context window)."""
    if isinstance(schema, dict):
        out = {key: lean_schema(value) for key, value in schema.items() if key != "description"}
        items = out.get("items")
        if out.get("type") == "array" and isinstance(items, dict) and items.get("type") == "object":
            out["items"] = {"type": "object"}
        return out
    if isinstance(schema, list):
        return [lean_schema(item) for item in schema]
    return schema


def tool_defs(domain: Any = None, tier: str = TIER_ELEMENTS) -> list[ToolDef]:
    """The :class:`~samcloud.assistant.domains.base.ToolDef` list of a domain and tier (None = the indoor tools)."""
    if domain is None:
        return [*indoor_read_tools(), *indoor_edit_tools()]
    return list(domain.tools(normalize_tier(tier)))


def tool_names(domain: Any = None, tier: str = TIER_ELEMENTS) -> list[str]:
    return [tool.name for tool in tool_defs(domain, tier)]


# ------------------------------------------------------------------------------------------------------------ helpers


def compact(
    value: Any, *, digits: int = FLOAT_DIGITS, max_list: int = MAX_JSON_LIST
) -> Any:
    """JSON-safe copy with floats rounded and long lists truncated (a marker string tells how many were left out)."""
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round(value, digits)
    if isinstance(value, dict):
        return {
            str(k): compact(v, digits=digits, max_list=max_list)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        items = [
            compact(v, digits=digits, max_list=max_list) for v in list(value)[:max_list]
        ]
        if len(value) > max_list:
            items.append(f"... {len(value) - max_list} more")
        return items
    try:  # numpy scalars
        import numpy as np

        if isinstance(value, np.generic):
            return compact(value.item(), digits=digits, max_list=max_list)
        if isinstance(value, np.ndarray):
            return compact(value.tolist(), digits=digits, max_list=max_list)
    except Exception:  # noqa: BLE001 - numpy missing or exotic type
        pass
    if isinstance(value, Path):
        return value.name
    return str(value)


def to_json(value: Any) -> str:
    text = json.dumps(compact(value), ensure_ascii=False, separators=(",", ":"))
    if len(text) > MAX_RESULT_CHARS:
        text = json.dumps(
            {"truncated": True, "preview": text[: MAX_RESULT_CHARS - 200]},
            ensure_ascii=False,
        )
    return text


def _error(
    message: str,
    key: str,
    params: dict[str, Any] | None = None,
    hint: str | None = None,
) -> ToolResult:
    payload: dict[str, Any] = {"error": message, "key": key}
    if params:
        payload["params"] = params
    if hint:
        payload["hint"] = hint
    return ToolResult(to_json(payload), [], True, key, dict(params or {}))


def short_args(arguments: Any, limit: int = 160) -> str:
    """Short text of tool arguments for logs and the chat history (never more than ``limit`` characters)."""
    try:
        text = json.dumps(
            compact(arguments, max_list=6), ensure_ascii=False, separators=(",", ":")
        )
    except (TypeError, ValueError):
        text = str(arguments)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def object_argument(value: Any, field: str) -> dict[str, Any]:
    """Some providers encode a nested JSON object as a string. Never evaluate expressions."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError(f"Send {field} as a JSON object with literal values, without arithmetic.") from None
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a JSON object.")
    return value


def detail_id(arguments: dict[str, Any]) -> str:
    values = {str(arguments[key]).strip() for key in ("id", "element_id", "target") if arguments.get(key)}
    if len(values) != 1 or "" in values:
        raise ValueError("Give one id from list_elements, for example {\"id\":\"W001\"}.")
    return values.pop()


def recovery_hint(result: ToolResult, tool: Any) -> None:
    """Keep specific corrections and supply a schema-based fallback for every failed tool."""
    try:
        payload = json.loads(result.content)
    except (TypeError, ValueError):
        payload = {"error": result.content}
    if not isinstance(payload, dict) or payload.get("hint"):
        return
    name = tool.name
    hints = {
        "rebuild_building": "Inspect element_details for ground_ln02. Start a draft first. Use eave_height_m >= 2 "
                            "above ground or absolute eave_z. Finish with status or commit in separate calls.",
        "close_fence_gap": "Check the bottom against terrain_height along the axis. For a railing use set_fence_base.",
        "set_site_wall": "Read height from element_details. Give an absolute height in metres or height_delta, never both.",
        "fill_pavement_under": "Check occluded_edge at the vehicle centre. Only fill uncovered ground. "
                               "If another pavement already covers it, keep the surface and report the conflict.",
        "profile": "Give nearby [east, north] pairs in metres. Split long lines into shorter profiles.",
        "photo_evidence": "Use a specific furniture kind such as chair with box, or a door or window with wall.",
    }
    if name == "points_in_box":
        axes = tool.parameters.get("properties", {}).get("box", {}).get("properties", {})
        ranges = "e:[east_min,east_max], n:[north_min,north_max], at most 100 m per axis" if "e" in axes else "x:[min,max], y:[min,max]"
        hint = f"Send box as an object in metres with {ranges}. Use two numbers per axis, no expressions."
    elif name in hints:
        hint = hints[name]
    elif result.error_key in {"assistant.edit.opening_outside_wall", "assistant.edit.blocks_opening"}:
        hint = "Read the host wall and opening with element_details. Keep the whole opening clear and inside its host."
    elif result.error_key == "assistant.edit.wall_overlap":
        hint = ("Walls must not overlap beyond a corner or T junction: use delete_wall, merge_walls, "
                "extend_wall with negative start_m/end_m to shorten, or move_wall with another distance.")
    elif result.error_key == "assistant.edit.not_found":
        hint = "Refresh list_elements after edits and use a current id of the requested kind."
    else:
        schema = tool.parameters or {}
        fields = ", ".join(f"{key} ({spec.get('type', 'value')})" for key, spec in schema.get("properties", {}).items()
                           if isinstance(spec, dict))
        required = ", ".join(schema.get("required", []))
        hint = f"Check {name} against these fields: {fields[:420]}." if fields else f"Check the {name} arguments."
        if required:
            hint += f" Required: {required}."
        hint += " Correct the input before retrying. If the evidence is insufficient, leave it unchanged."
    payload["hint"] = hint
    result.content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _box_arg(
    arguments: dict[str, Any], name: str = "box", *, required: bool = True
) -> dict[str, Any] | None:
    from samcloud.assistant.pointcloud import parse_box

    box = arguments.get(name)
    if box is None and not required:
        return None
    box = object_argument(box, name)
    parse_box(box)  # raises ValueError with a readable reason
    return box


# --------------------------------------------------------------------------------------------------------- read tools


def _list_elements(ctx: ToolContext, arguments: dict[str, Any]) -> ToolResult:
    from samcloud.assistant.selection import element_list

    spec = {
        key: arguments[key]
        for key in ("kind", "room", "label")
        if arguments.get(key) not in (None, "")
    }
    rows = element_list(ctx.proposal.plan, spec or None)
    payload: dict[str, Any] = {"total": len(rows), "elements": rows[:MAX_LIST_ROWS]}
    if len(rows) > MAX_LIST_ROWS:
        payload["truncated"] = (
            f"{len(rows) - MAX_LIST_ROWS} more; use the kind / room / label filters"
        )
    return ToolResult(
        json.dumps(
            compact(payload, max_list=MAX_LIST_ROWS + 1),
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )


def _element_details(ctx: ToolContext, arguments: dict[str, Any]) -> ToolResult:
    from samcloud.assistant.selection import element_details

    element_id = detail_id(arguments)
    details = element_details(ctx.proposal.plan, element_id)
    if not details.get("found") and element_id.upper() != element_id:
        details = element_details(ctx.proposal.plan, element_id.upper())
    if not details.get("found"):
        return _error(
            f"No element {element_id!r} in the plan.",
            "assistant.edit.not_found",
            {"id": element_id},
            "Refresh list_elements for the current proposal. A merged or removed id is no longer available.",
        )
    return ToolResult(to_json(details))


def _points_in_box(ctx: ToolContext, arguments: dict[str, Any]) -> ToolResult:
    box = _box_arg(arguments)
    return ToolResult(to_json(ctx.get_cloud().points_in_box(box)))


def _section(ctx: ToolContext, arguments: dict[str, Any]) -> ToolResult:
    if arguments.get("z_m") is None:
        raise ValueError("z_m is missing")
    z_m = float(arguments["z_m"])
    if not math.isfinite(z_m):
        raise ValueError("z_m must be finite")
    box = _box_arg(arguments, required=False)
    cell = float(arguments.get("cell_m") or 0.05)
    cell = min(max(cell, 0.02), 0.5)
    cloud = ctx.get_cloud()
    result = cloud.section(z_m, box, cell)
    images: list[bytes] = []
    if ctx.images_allowed:
        try:
            images.append(cloud.section_png(z_m, box, cell))
            result["image"] = "attached (dark = occupied, north up)"
        except Exception as error:  # noqa: BLE001 - the numbers are enough without the picture
            LOGGER.info("assistant: section image failed (%s)", type(error).__name__)
    return ToolResult(to_json(result), images)


def _fit_surface(ctx: ToolContext, arguments: dict[str, Any]) -> ToolResult:
    box = _box_arg(arguments)
    kind = str(arguments.get("kind") or "").strip().lower()
    return ToolResult(to_json(ctx.get_cloud().fit_surface(box, kind)))


_READ_HANDLERS: dict[str, Callable[[ToolContext, dict[str, Any]], ToolResult]] = {
    "list_elements": _list_elements,
    "element_details": _element_details,
    "points_in_box": _points_in_box,
    "section": _section,
    "fit_surface": _fit_surface,
}
_IMAGE_NOTES = {"section": " The slice is also attached as an image."}


def _read_handler(
    name: str,
) -> Callable[[ToolContext, ToolCall, dict[str, Any]], ToolResult]:
    def handler(
        ctx: ToolContext, call: ToolCall, arguments: dict[str, Any]
    ) -> ToolResult:
        return _READ_HANDLERS[name](ctx, arguments)

    handler.__name__ = f"read_{name}"
    return handler


def indoor_read_tools() -> list[ToolDef]:
    """The indoor read / measure tools (plan elements and the classified point cloud)."""
    tools = []
    for name in READ_TOOL_NAMES:
        description, schema = _READ_SPECS[name]
        tools.append(
            ToolDef(
                name,
                description,
                json.loads(json.dumps(schema)),
                _read_handler(name),
                "read",
                _IMAGE_NOTES.get(name, ""),
            )
        )
    return tools


def indoor_edit_tools() -> list[ToolDef]:
    """One indoor edit tool per entry of ``edits.OPS`` (description with the usage notes of :data:`_EDIT_NOTES`)."""
    tools = []
    for name, entry in op_schemas().items():
        note = _EDIT_NOTES.get(name, "")
        description = f"{entry['description']} {note}".strip()
        tools.append(
            ToolDef(
                name, description, copy.deepcopy(entry["parameters"]), _edit, "edit"
            )
        )
    return tools


# --------------------------------------------------------------------------------------------------------- edit tools


def _summary_entry(entry: dict[str, Any]) -> dict[str, Any]:
    result = {
        "element_id": entry["element_id"],
        "kind": entry["kind"],
        "change": entry["change"],
        "before": entry.get("before"),
        "after": entry.get("after"),
    }
    if entry.get("notes"):
        result["notes"] = entry["notes"]
    return result


def _edit(ctx: ToolContext, call: ToolCall, arguments: dict[str, Any]) -> ToolResult:
    internal = [key for key in arguments if str(key).startswith("_")]
    if internal:
        return _error(
            f"Parameter {internal[0]!r} is not allowed.",
            "assistant.edit.bad_params",
            {"param": internal[0]},
        )
    cloud = None
    if (
        call.name == "add_furniture"
        and bool(arguments.get("manual"))
        and not ctx.allow_manual
    ):
        return _error(
            "Adding an object without point-cloud evidence (manual=true) needs the user's explicit consent.",
            MANUAL_NOT_ALLOWED_KEY,
            {"kind": arguments.get("kind")},
            "Do not retry. Ask the user whether to place it anyway without evidence.",
        )
    if call.name in CLOUD_EDIT_OPS or (call.name == "extend_wall" and any(
        (_number(arguments, key) or 0) > MAX_WALL_EXTEND_M for key in ("start_m", "end_m")
    )):
        cloud = ctx.cloud_or_none()
    op = EditOp.from_tool_call(call.name, arguments)
    notes_before = len(ctx.proposal.notes)
    changes = ctx.proposal.apply(op, cloud=cloud)
    applied = {change.element_id for change in changes}
    entries = [
        _summary_entry(entry)
        for entry in ctx.proposal.summary()
        if entry["element_id"] in applied
    ]
    payload: dict[str, Any] = {
        "ok": True,
        "op": call.name,
        "changes": entries,
        "proposal_elements": len(ctx.proposal.summary()),
        "needs_confirmation": ctx.proposal.needs_confirmation(),
    }
    notes = ctx.proposal.notes[-5:]
    if notes:
        payload["notes"] = notes
    warnings = [note for note in ctx.proposal.notes[notes_before:] if str(note).startswith("warning: ")]
    if warnings:
        payload["warnings"] = warnings
    return ToolResult(to_json(payload))


# ----------------------------------------------------------------------------------------------------------- dispatch


AUTOVERIFY_MAX_PER_TURN = 12  # System photo measurements of declared photo edits per turn (outside the budget)
AUTOVERIFY_BOX_MARGIN_M = 0.15


def _plan_upm(plan: Any) -> float:
    return float(getattr(plan, "units_per_metre", 1.0) or 1.0)


def _furniture_box_m(plan: Any, item: Any, margin_m: float = AUTOVERIFY_BOX_MARGIN_M) -> dict[str, Any] | None:
    """The plan-metre search box of a furniture item (its footprint + ``margin_m``, z from the floor to its top)."""
    ring = list(getattr(item, "footprint", None) or [])
    if len(ring) < 3:
        return None
    upm = _plan_upm(plan)
    xs = [float(point[0]) / upm for point in ring]
    ys = [float(point[1]) / upm for point in ring]
    floor = float(getattr(plan, "floor_z", 0.0) or 0.0)
    top = getattr(item, "z_max", None)
    height = (float(top) - floor) / upm if top is not None else 2.0
    return {"x": [min(xs) - margin_m, max(xs) + margin_m], "y": [min(ys) - margin_m, max(ys) + margin_m],
            "z": [0.0, max(0.3, height + margin_m)]}


def _verify_arguments(plan: Any, target: str) -> dict[str, Any] | None:
    """The ``photo_evidence`` arguments that measure the plan element ``target`` (wall or furniture), else None."""
    from samcloud.assistant.edits import find_element
    from samcloud.assistant.evidence import kind_of_item

    if not hasattr(plan, "walls"):  # An outdoor scene has no plan collections (the depth maps measure it instead)
        return None
    found = find_element(plan, str(target))
    if found is None:
        return None
    kind, element = found
    if kind == "wall":
        return {"kind": "wall", "target": str(target)}
    if kind == "furniture":
        spec = kind_of_item(getattr(element, "label", None), getattr(element, "semantic_label", None))
        box = _furniture_box_m(plan, element)
        if spec is None or box is None:
            return None
        return {"kind": spec.key, "box": box, "target": str(target)}
    return None


def _autoverify(ctx: ToolContext, ops_before: int, declared: Any) -> None:
    """A review edit the model labelled ``photo`` / ``mixed`` without a ``photo_evidence`` measurement of its target
    in this turn: SAMcloud measures the target in the photos itself (server side, not a tool call, so it never counts
    against the turn's tool budget).  A consistent measurement (>= 2 views, the same rule as the tool) becomes the
    photo proof of the edit (``photo_tool_views``); the score guard then judges the edit by its image check.  Setting
    ``review_photo_autoverify`` (default on); only in the automatic review (``require_reason`` and its settings)."""
    label = str(declared or "").strip().lower()
    if label not in ("photo", "mixed") or not ctx.require_reason:
        return
    if ctx.settings is None or not bool(getattr(ctx.settings, "review_photo_autoverify", True)):
        return  # no review settings (chat / bare tool context): nothing measured on its own
    try:
        from samcloud.assistant.edit_evidence import MIN_PHOTO_VIEWS, views_of
        from samcloud.assistant.review_tools_photo import photo_evidence_for

        ops = list(getattr(ctx.proposal, "ops", None) or [])[ops_before:]
        targets = sorted({str(op.target) for op in ops if op.target not in (None, "")
                          and str(op.target) not in ctx.photo_tool_views
                          and not isinstance((op.params or {}).get("_evidence"), dict)})
        # A custom element has no target: its created element is measured (depth maps, image check)
        targets += sorted({str(created) for op in ops if op.op == "add_custom_element"
                           for created in (op.params or {}).get("_created_ids") or []})
        for target in targets:
            if int(ctx.stats.get("photo_autoverify", 0)) >= AUTOVERIFY_MAX_PER_TURN:
                return
            arguments = _verify_arguments(ctx.proposal.plan, target)
            consistent, views = False, 0
            if arguments is not None:
                ctx.stats["photo_autoverify"] = int(ctx.stats.get("photo_autoverify", 0)) + 1
                evidence = photo_evidence_for(ctx, arguments)
                views = views_of(evidence) or 0
                consistent = bool(evidence.get("ok")) or (arguments["kind"] == "wall" and views >= MIN_PHOTO_VIEWS
                                                           and "error" not in evidence)
            if consistent and views >= MIN_PHOTO_VIEWS:
                ctx.photo_tool_views[target] = max(int(ctx.photo_tool_views.get(target, 0)), int(views))
                ctx.stats["photo_autoverified"] = int(ctx.stats.get("photo_autoverified", 0)) + 1
                continue
            depth = _depth_verify(ctx, target)  # The depth maps are an image check too (>= 2 consistent views)
            if depth is not None and depth.get("verdict") == "better" and int(depth.get("views") or 0) >= MIN_PHOTO_VIEWS:
                ctx.photo_tool_views[target] = max(int(ctx.photo_tool_views.get(target, 0)), int(depth["views"]))
                ctx.stats["depth_autoverified"] = int(ctx.stats.get("depth_autoverified", 0)) + 1
            elif (depth is not None and depth.get("verdict") == "worse" and _is_outdoor(ctx)
                  and int(depth.get("views") or 0) >= MIN_PHOTO_VIEWS):
                # Outdoor: measured in >= 2 views and contradicted -> the score guard judges (and vetoes) it instead
                # of leaving the declared label 'not checked'
                ctx.photo_tool_views[target] = max(int(ctx.photo_tool_views.get(target, 0)), int(depth["views"]))
                ctx.stats["depth_contradicted"] = int(ctx.stats.get("depth_contradicted", 0)) + 1
    except Exception as error:  # noqa: BLE001 - the edit stands, judged by its declared label
        LOGGER.info("assistant: system photo measurement failed (%s)", type(error).__name__)


def _is_outdoor(ctx: ToolContext) -> bool:
    return str(getattr(getattr(ctx, "domain", None), "kind", "") or "") == "outdoor"


def _depth_verify(ctx: ToolContext, target: str) -> dict[str, Any] | None:
    """The depth evidence of ``target`` between the turn's base and its proposal (None without depth maps).  A
    system measurement, never a tool call of the model; the same for every provider."""
    if not bool(getattr(ctx.settings, "review_depth", True)):
        return None
    try:
        from samcloud.assistant.review_depth import judge_for

        domain = getattr(ctx, "domain", None)
        kind = "outdoor" if str(getattr(domain, "kind", "") or "") == "outdoor" else "indoor"
        project = getattr(ctx, "project", None) or getattr(domain, "project", None)
        level = getattr(ctx, "level_id", None) or getattr(domain, "level_id", None) or getattr(domain, "scope", None)
        judge = judge_for(project, level, kind, ctx.settings)
        if not judge.available:
            return None
        ctx.stats["depth_autoverify"] = int(ctx.stats.get("depth_autoverify", 0)) + 1
        row = judge.compare(ctx.plan, ctx.proposal.plan, str(target))
        checks = ctx.stats.setdefault("depth_checks", [])
        if isinstance(checks, list) and len(checks) < 50:
            checks.append({"element": str(target), **{key: row.get(key) for key in ("verdict", "before", "after", "views")}})
        return row
    except Exception as error:  # noqa: BLE001 - no depth check: the label decides as before
        LOGGER.info("assistant: depth check of %s failed (%s)", target, type(error).__name__)
        return None


def _stamp_evidence(ctx: ToolContext, ops_before: int, declared: Any) -> None:
    """Store ``evidence`` / ``photo_views`` / ``evidence_source`` on the ops one edit call added
    (``samcloud.assistant.edit_evidence``; never from the reason text)."""
    _autoverify(ctx, ops_before, declared)
    try:
        from samcloud.assistant.edit_evidence import stamp

        ops = list(getattr(ctx.proposal, "ops", None) or [])[ops_before:]
        stamp(ops, declared, getattr(ctx, "photo_tool_views", None))
    except Exception as error:  # noqa: BLE001 - the edit stands without the evidence label
        LOGGER.info("assistant: evidence of the edit not stored (%s)", type(error).__name__)


def _furniture_in_box(plan: Any, box: Any) -> list[str]:
    """The furniture items whose footprint centre lies in a plan-metre search box ``{x: [a, b], y: [c, d]}``."""
    try:
        x0, x1 = sorted(float(value) for value in box["x"][:2])
        y0, y1 = sorted(float(value) for value in box["y"][:2])
    except (KeyError, TypeError, ValueError, IndexError):
        return []
    upm = _plan_upm(plan)
    found = []
    for item in getattr(plan, "furniture", None) or []:
        ring = list(getattr(item, "footprint", None) or [])
        if not ring:
            continue
        cx = sum(float(point[0]) for point in ring) / len(ring) / upm
        cy = sum(float(point[1]) for point in ring) / len(ring) / upm
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            found.append(str(item.id))
    return found


def _note_photo_measurement(ctx: ToolContext, arguments: dict[str, Any], result: ToolResult) -> None:
    """A consistent ``photo_evidence`` measurement of an existing element: its views are the photo proof of an edit of
    that element in this turn.  The element is ``target`` (any kind; before, only the wall measurement named one),
    else for a furniture search box the items whose centre lies in the box."""
    try:
        from samcloud.assistant.edit_evidence import views_of

        data = json.loads(result.content)
        views = views_of(data) or 0
        if not (isinstance(data, dict) and data.get("ok") and views > 0):
            return
        element = str(arguments.get("target") or "").strip()
        elements = [element] if element else []
        if not elements and isinstance(arguments.get("box"), dict):
            elements = _furniture_in_box(ctx.proposal.plan, arguments["box"])
        for item in elements:
            ctx.photo_tool_views[item] = max(int(ctx.photo_tool_views.get(item, 0)), int(views))
    except Exception as error:  # noqa: BLE001 - no proof noted
        LOGGER.info("assistant: photo measurement not noted (%s)", type(error).__name__)


def _marking_of(ctx: ToolContext, name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any] | None, bool]:
    """The marking of an ``add_*`` call and whether the call names it (taken out of ``arguments``).  Without a name the
    marking next to the element is linked, the element then stays where the model measured it; a call that does not show
    its place gets ``{"any": markings}`` and the created element decides (``markings.check_place``)."""
    from samcloud.assistant.markings import MARKING_PARAM, NO_MARKING, call_shape, nearby, not_nearby

    if not ctx.markings or not name.startswith("add_"):
        return None, False
    marking_id = arguments.pop(MARKING_PARAM, None)
    if marking_id == NO_MARKING:
        return None, False
    if marking_id is None:
        plan = ctx.proposal.plan
        if call_shape(arguments, ctx.marking_offset, plan) is None:
            return {"any": ctx.markings}, False
        marking = nearby(arguments, ctx.markings, ctx.marking_offset, plan)
        if marking is None:
            raise not_nearby(ctx.markings)
        return marking, False
    for marking in ctx.markings:
        if str(marking.get("id")) == str(marking_id):
            return marking, True
    raise EditError(f"There is no marking {marking_id!r}.", key="assistant.edit.bad_params", params={"param": MARKING_PARAM})


def dispatch(ctx: ToolContext, call: ToolCall) -> ToolResult:
    """Run one tool call; every failure becomes an error result (``error=True``), never an exception."""
    name = str(call.name or "")
    arguments = call.arguments if isinstance(call.arguments, dict) else {}
    try:
        tools = {tool.name: tool for tool in tool_defs(ctx.domain, ctx.tier)}
    except Exception as error:  # noqa: BLE001 - a broken domain must not crash the turn
        LOGGER.warning(
            "assistant: tools of the domain unavailable (%s)", type(error).__name__
        )
        tools = {}
    tool = tools.get(name)
    if (
        tool is None and "__" in name
    ):  # a prefixed name (e.g. mcp__samcloud__element_fit) of a known tool
        tool = tools.get(name.rsplit("__", 1)[-1])
        if tool is not None:
            name = tool.name
            call = ToolCall(id=call.id, name=name, arguments=arguments)
    is_edit = tool is not None and tool.is_edit
    reason = ""
    declared = None
    if is_edit and (
        "reason" in arguments or "evidence" in arguments
    ):  # the review's reason / evidence never reach the edit operation
        arguments = dict(arguments)
        reason = " ".join(str(arguments.pop("reason", "") or "").split())
        declared = arguments.pop("evidence", None)
        call = ToolCall(id=call.id, name=name, arguments=arguments)
    ops_before = len(getattr(ctx.proposal, "ops", None) or [])
    try:
        if "_raw" in arguments or "_value" in arguments:
            result = _error(
                "The tool arguments are not a JSON object.",
                "assistant.agent.bad_arguments",
                {"tool": name},
            )
        elif is_edit and ctx.require_reason and len(reason) < REASON_MIN_CHARS:
            result = _error(
                f"{name} needs a reason: say in one short sentence which measurement or photo shows that "
                "this change is right.",
                REASON_REQUIRED_KEY,
                {"tool": name},
                "Repeat the call with the parameter reason. Without evidence do not change the element.",
            )
        elif tool is not None:
            arguments = dict(arguments)
            marking, named = _marking_of(ctx, name, arguments)
            if marking is not None:
                from samcloud.assistant.markings import anchor_arguments, provenance

                if named:
                    arguments = anchor_arguments(name, arguments, marking, plan=ctx.proposal.plan,
                                                 offset=ctx.marking_offset, outdoor=_is_outdoor(ctx))
                ctx.proposal.user_place = {**provenance(marking), "allowed": bool(ctx.allow_manual)}
            try:
                result = tool.handler(ctx, call, dict(arguments))
            finally:
                ctx.proposal.user_place = None
            if is_edit and reason and not result.error:
                ctx.edit_reasons[str(arguments.get("target") or name)] = reason[:300]
            if is_edit and not result.error:  # evidence photo | points | mixed of every op this call added
                _stamp_evidence(ctx, ops_before, declared)
                if reason:  # The reason is stored with the op in the edit record
                    for op in list(getattr(ctx.proposal, "ops", None) or [])[ops_before:]:
                        if hasattr(op, "reason") and not getattr(op, "reason", None):
                            op.reason = reason[:300]
            elif name == "photo_evidence" and not result.error:
                _note_photo_measurement(ctx, arguments, result)
        else:
            result = _error(
                f"Unknown tool {name!r}.",
                "assistant.agent.unknown_tool",
                {"tool": name},
                "Only the listed tools exist.",
            )
    except EditError as error:
        hint = None
        if error.key == NO_EVIDENCE_KEY and ctx.require_reason:
            if name == "add_furniture":
                from samcloud.assistant.evidence import EVIDENCE_MIN_HEIGHT_SPREAD_M, EVIDENCE_MIN_PLAUSIBLE_SHARE, EVIDENCE_MIN_POINTS

                hint = (f"Check points_in_box for at least {EVIDENCE_MIN_POINTS} matching points "
                        f"({EVIDENCE_MIN_PLAUSIBLE_SHARE:.0%} of the selection) spanning {EVIDENCE_MIN_HEIGHT_SPREAD_M:g} m "
                        "in height. Include the full object. In a thin cloud use photo_evidence with the specific kind "
                        "and box, then fit_furniture_from_photos with its evidence_id. Never retry with manual=true.")
            elif name == "add_opening":
                hint = "Measure photo_evidence with the opening kind and host wall. Use its evidence_id only if confirmed."
        elif error.key == NO_EVIDENCE_KEY:
            hint = (
                "There is no evidence in the point cloud. Tell the user and ask whether to place it anyway "
                "(manual); do not invent it."
            )
        result = _error(error.message, error.key, dict(error.params), hint)
    except CloudUnavailable as error:
        result = _error(
            f"The project point cloud is not available ({error}).",
            "assistant.agent.cloud_unavailable",
            {},
            "Work with the plan data only and say that nothing could be measured.",
        )
    except (ValueError, TypeError, KeyError) as error:
        result = _error(
            f"Bad arguments for {name}: {str(error)[:200]}",
            "assistant.agent.bad_arguments",
            {"tool": name},
        )
    except Exception as error:  # noqa: BLE001 - a tool must never crash the turn
        LOGGER.warning("assistant: tool %s failed (%s)", name, type(error).__name__)
        result = _error(
            f"The tool {name} failed ({type(error).__name__}).",
            "assistant.agent.tool_failed",
            {"tool": name},
        )
    ctx.stats["calls"] = ctx.stats.get("calls", 0) + 1
    if result.error:
        if tool is not None:
            recovery_hint(result, tool)
        ctx.stats["errors"] = ctx.stats.get("errors", 0) + 1
        ctx.last_error_key = result.error_key
        if is_edit:
            ctx.last_edit_key = result.error_key
    elif is_edit:
        ctx.last_edit_key = None
    if result.images and not ctx.images_allowed:
        result.images = []
    return result


__all__ = [
    "MANUAL_NOT_ALLOWED_KEY",
    "NO_EVIDENCE_KEY",
    "READ_TOOL_NAMES",
    "ToolContext",
    "ToolResult",
    "compact",
    "dispatch",
    "indoor_edit_tools",
    "indoor_read_tools",
    "short_args",
    "to_json",
    "tool_defs",
    "tool_names",
    "tool_specs",
]
