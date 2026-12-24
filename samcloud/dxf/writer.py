# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""In-memory DXF construction and audited atomic file export."""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache
import logging
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Iterable

import ezdxf
from ezdxf.enums import TextEntityAlignment
import numpy as np
import yaml

from samcloud.core.paths import CONFIG_DIRECTORY
from samcloud.dxf.las_source import Frame
from samcloud.dxf.result import DxfPlanResult
from samcloud.outdoor_model.style import layer_styles as outdoor_layer_styles

LOGGER = logging.getLogger(__name__)

TIN_LAYER = "S-TOPO-TIN"
MISSING_VALUE = "n/a"
OUTDOOR_BLOCK_ATTRIBUTES: dict[str, tuple[str, ...]] = {
    # Every tree dimension of the model (metres) plus the value sources travel as (invisible) attributes.
    "TREE": ("HEIGHT", "CROWN_DIA", "TRUNK_DIA", "KRONE", "STAMM", "HOEHE", "TRUNK_H", "CROWN_H", "CROWN_BASE",
             "CROWN_W_X", "CROWN_W_Y", "SHAPE", "TRUNK_SRC", "CROWN_SRC", "CATEGORY"),
    "TREE_STEM": (),
    "TREE_CROWN": (),
    "SHRUB": ("HEIGHT", "WIDTH", "LENGTH", "AREA", "CATEGORY", "LABEL"),
    "MANHOLE": ("Z_DECKEL", "TYP"),
}
# Attributes written as visible text next to the symbol (all others stay invisible data).
VISIBLE_BLOCK_ATTRIBUTES: dict[str, tuple[str, ...]] = {
    "TREE": ("KRONE", "STAMM", "HOEHE"),
    "SHRUB": ("LABEL",),
    "MANHOLE": ("Z_DECKEL",),
}
DEFAULT_BLOCK_TEXT_HEIGHT_M = 0.2
OPENING_LABEL_TEXT_HEIGHT_M = 0.12
OPENING_LABEL_GAP_M = 0.06
NOT_MEASURED = "nicht gemessen"
_MANHOLE_BLOCK_RADIUS = 0.3
# Block contents on layer 0 with BYBLOCK colour take the colour of the layer of their INSERT.
_BYBLOCK = {"layer": "0", "color": 0}
_SYMBOL_LAYERS = {"TREE": "S-TREE", "TREE_STEM": "S-TREE", "TREE_CROWN": "S-TREE", "SHRUB": "S-SHRUB", "MANHOLE": "S-MANH"}


def frame_scale_and_yaw(frame: Frame, coordinates: str) -> tuple[float, float]:
    """Compute length scale divisor and angle yaw for DXF entity transforms.

    When coordinates == "original":
    - Frame.to_original(p) = (p @ R) / scale + origin.
    - Every length is divided by frame.scale_factor.
    - Every angle increases by the yaw of the local->original rotation,
      computed from the transformed local x-axis direction (R.T @ [1, 0, 0])
      projected to XY, as degrees: atan2(dy, dx).
    When coordinates == "local":
    - scale divisor is 1.0;
    - yaw is 0.0 degrees.
    """
    if coordinates == "original":
        r = np.asarray(frame.rotation, dtype=np.float64)
        x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        transformed_x = r.T @ x_axis
        yaw = float(np.degrees(np.arctan2(transformed_x[1], transformed_x[0])))
        return float(frame.scale_factor), yaw
    return 1.0, 0.0


def build_dxf_document(
    result: DxfPlanResult,
    *,
    coordinates: str = "local",
    local_origin: bool = False,
    origin_offset: tuple[float, float, float] | None = None,
) -> ezdxf.document.Drawing:
    """Build an R2018 metres DXF entirely from neutral cached entities.

    ``local_origin=False`` (default) writes the coordinates exactly as computed (real LV95 when
    ``coordinates="original"``). With ``local_origin=True`` every entity is translated by
    ``-offset`` (``origin_offset`` or, by default, the whole-metre lower-left corner of the
    background extent) and the offset is recorded in the header variable ``$INSBASE`` and in the
    X-NOTE text; true coordinate = written coordinate + offset.
    """
    if coordinates not in {"local", "original"}:
        raise ValueError("coordinates must be 'local' or 'original'")
    document = ezdxf.new("R2018")
    document.header["$INSUNITS"] = 6
    _ensure_used_outdoor_items(document, result)
    all_layers = dict.fromkeys(list(result.layer_colors) + list(result.layer_styles))
    for name in all_layers:
        color = result.layer_colors.get(name, 7)
        linetype = result.layer_linetypes.get(name, "CONTINUOUS")
        if linetype not in document.linetypes:
            document.linetypes.add(linetype, pattern=[0.2, -0.1], description=f"{linetype} export pattern")
        if name not in document.layers:
            layer_entity = document.layers.add(name, color=color, linetype=linetype)
        else:
            layer_entity = document.layers.get(name)
        style = result.layer_styles.get(name)
        if style:
            true_color = style.get("true_color")
            if true_color is not None:
                layer_entity.rgb = (int(true_color[0]), int(true_color[1]), int(true_color[2]))
            lineweight = style.get("lineweight")
            if lineweight is not None:
                layer_entity.dxf.lineweight = int(lineweight)
        if result.mode == "outdoor":
            _apply_outdoor_style(layer_entity)
    if "X-NOTE" not in document.layers:
        document.layers.add("X-NOTE", color=8, linetype="CONTINUOUS")
    _ensure_furniture_block(document)
    # outdoor symbols (TREE, TREE_STEM, SHRUB, MANHOLE) are already defined by _ensure_used_outdoor_items; the ortho
    # symbol table does not know TREE_STEM, so they are not passed on (existing blocks are skipped there anyway)
    # DOOR inserts get the DOOR variant of their leaf thickness (``ensure_door_block`` in _add_entity), not the plain block
    symbol_blocks = [name for name in result.blocks if name != "DOOR" and not (name in OUTDOOR_BLOCK_ATTRIBUTES and name in document.blocks)]
    if symbol_blocks:
        from samcloud.ortho.vector.symbols import add_symbol_blocks
        add_symbol_blocks(document, symbol_blocks)
    scale_div, yaw = frame_scale_and_yaw(result.frame, coordinates)
    modelspace = document.modelspace()
    # Draw order = entity order: area fills (wall poché) first, texts last, so no fill ever covers a label.
    for stage in (0, 1, 2):
        for layer, entities in result.layers.items():
            for entity in entities:
                if _draw_stage(entity) == stage:
                    first = len(modelspace)
                    _add_entity(modelspace, entity, layer, result, coordinates, scale_div, yaw)
                    if entity.get("_element_id"):
                        _tag_element(document, modelspace, first, entity)
    lower_left = _note_point(result, coordinates)
    note_text = f"{result.project_name} | {result.level_name} | {result.profile_name or 'unknown profile'} | scale {result.scale_factor:.6g} | {datetime.now().date().isoformat()}"
    if result.variant != "pointcloud":
        note_text += f" | variant {result.variant}"
    offset: tuple[float, float, float] | None = None
    if local_origin:
        offset = _resolve_offset(origin_offset, lower_left)
        note_text += f" | local origin offset E {offset[0]:.3f} N {offset[1]:.3f} Z {offset[2]:.3f} (true = written + offset)"
    modelspace.add_text(note_text, dxfattribs={"height": 0.12, "layer": "X-NOTE"}).set_placement(lower_left)
    if offset is not None:
        document.header["$INSBASE"] = offset
        for drawn in modelspace:
            drawn.translate(-offset[0], -offset[1], -offset[2])
    _audit(document)
    return document


def _resolve_offset(
    origin_offset: tuple[float, float, float] | None, lower_left: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Return the explicit offset or the lower-left corner rounded down to whole metres."""
    if origin_offset is not None:
        return (float(origin_offset[0]), float(origin_offset[1]), float(origin_offset[2]) if len(origin_offset) > 2 else 0.0)
    return (float(math.floor(lower_left[0])), float(math.floor(lower_left[1])), 0.0)


@lru_cache(maxsize=4)
def _load_extra_layers(path: str) -> tuple[dict[str, Any], ...]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return tuple(dict(record) for record in raw.get("outdoor_extra_layers", []))


def ensure_outdoor_layers(
    document: ezdxf.document.Drawing,
    names: Iterable[str] | None = None,
    *,
    tin_frozen: bool | None = None,
    config_path: Path | None = None,
) -> list[str]:
    """Create the drone-pipeline outdoor layers (``outdoor_extra_layers`` in dxf_layers.yaml).

    ``names=None`` creates all of them. Existing layers are kept but every category layer of
    ``config/outdoor_style.yaml`` gets its style colour (true colour + ACI). ``frozen: true``
    layers (S-TOPO-TIN) are created frozen and off; ``tin_frozen`` overrides that for S-TOPO-TIN.
    Returns the names of the layers that were newly created.
    """
    source = Path(config_path) if config_path else CONFIG_DIRECTORY / "dxf_layers.yaml"
    wanted = None if names is None else set(names)
    created: list[str] = []
    records = list(_load_extra_layers(str(source)))
    for record in records:
        name = str(record["name"])
        if wanted is not None and name not in wanted:
            continue
        if name in document.layers:
            continue
        layer = document.layers.add(name, color=int(record.get("color", 7)), linetype=str(record.get("linetype", "CONTINUOUS")))
        _apply_outdoor_style(layer)
        if record.get("lineweight") is not None:
            layer.dxf.lineweight = int(record["lineweight"])
        frozen = bool(record.get("frozen", False))
        if name == TIN_LAYER and tin_frozen is not None:
            frozen = tin_frozen
        if frozen:
            layer.freeze()
            layer.off()
        created.append(name)
    for layer in document.layers:
        _apply_outdoor_style(layer)
    return created


def _apply_outdoor_style(layer: Any) -> None:
    """Give a category layer its true colour and ACI fallback from ``config/outdoor_style.yaml``."""
    style = outdoor_layer_styles().get(layer.dxf.name)
    if style is not None:
        layer.color = int(style["aci"])  # keeps the on/off state
        layer.rgb = tuple(int(value) for value in style["rgb"])


def _ensure_used_outdoor_items(document: ezdxf.document.Drawing, result: DxfPlanResult) -> None:
    """Create outdoor layers and symbol blocks only when the result references them (indoor output unchanged)."""
    extra_names = {str(record["name"]) for record in _load_extra_layers(str(CONFIG_DIRECTORY / "dxf_layers.yaml"))} | set(outdoor_layer_styles())
    used_layers = {name for name in result.layers if name in extra_names}
    used_blocks: set[str] = set()
    for entities in result.layers.values():
        for entity in entities:
            if entity.get("type") == "insert" and entity.get("name") in OUTDOOR_BLOCK_ATTRIBUTES:
                used_blocks.add(str(entity["name"]))
    if used_layers:
        ensure_outdoor_layers(document, used_layers)
    if used_blocks:
        ensure_outdoor_blocks(document, used_blocks)


def ensure_outdoor_blocks(document: ezdxf.document.Drawing, names: Iterable[str] | None = None) -> None:
    """Define the TREE, SHRUB and MANHOLE blocks once per document (unit-size symbols with ATTDEFs).

    The TREE and SHRUB circles have radius 1 and are scaled by the INSERT scale (crown radius);
    attribute definitions are invisible so they do not scale into large labels.
    """
    wanted = set(OUTDOOR_BLOCK_ATTRIBUTES) if names is None else set(names)
    if "TREE" in wanted and "TREE" not in document.blocks:
        block = document.blocks.new("TREE")
        block.add_circle((0.0, 0.0), 1.0, dxfattribs=_BYBLOCK)
        block.add_line((-0.1, 0.0), (0.1, 0.0), dxfattribs=_BYBLOCK)
        block.add_line((0.0, -0.1), (0.0, 0.1), dxfattribs=_BYBLOCK)
        _add_attdefs(block, "TREE")
    if "TREE_STEM" in wanted and "TREE_STEM" not in document.blocks:
        # Unit circle scaled to the MEASURED trunk radius; only inserted when the trunk was measured.
        block = document.blocks.new("TREE_STEM")
        block.add_circle((0.0, 0.0), 1.0, dxfattribs=_BYBLOCK)
    if "TREE_CROWN" in wanted and "TREE_CROWN" not in document.blocks:
        # Unit circle scaled to the crown radius, inserted at the crown centre (the TREE symbol itself sits at the trunk base).
        block = document.blocks.new("TREE_CROWN")
        block.add_circle((0.0, 0.0), 1.0, dxfattribs=_BYBLOCK)
    if "SHRUB" in wanted and "SHRUB" not in document.blocks:
        block = document.blocks.new("SHRUB")
        block.add_circle((0.0, 0.0), 1.0, dxfattribs=_BYBLOCK)
        _add_attdefs(block, "SHRUB")
    if "MANHOLE" in wanted and "MANHOLE" not in document.blocks:
        block = document.blocks.new("MANHOLE")
        block.add_circle((0.0, 0.0), _MANHOLE_BLOCK_RADIUS, dxfattribs=_BYBLOCK)
        block.add_line((-_MANHOLE_BLOCK_RADIUS, 0.0), (_MANHOLE_BLOCK_RADIUS, 0.0), dxfattribs=_BYBLOCK)
        block.add_line((0.0, -_MANHOLE_BLOCK_RADIUS), (0.0, _MANHOLE_BLOCK_RADIUS), dxfattribs=_BYBLOCK)
        _add_attdefs(block, "MANHOLE")


def _add_attdefs(block: Any, kind: str) -> None:
    """Attribute definitions of a block: tags in VISIBLE_BLOCK_ATTRIBUTES are visible text, the rest invisible data.

    The visible text height and position are set per INSERT (see ``_layout_symbol_attribs``), because the
    insert scale (crown radius) would otherwise scale the labels.
    """
    visible = VISIBLE_BLOCK_ATTRIBUTES.get(kind, ())
    for index, tag in enumerate(OUTDOOR_BLOCK_ATTRIBUTES[kind]):
        shown = tag in visible
        block.add_attdef(tag, (1.2, -0.3 * (index + 1)) if shown else (0.0, -0.1 * (index + 1)), MISSING_VALUE,
                         height=DEFAULT_BLOCK_TEXT_HEIGHT_M if shown else 0.05, dxfattribs={"flags": 0 if shown else 1})


def _layout_symbol_attribs(reference: Any, entity: dict[str, Any], rotation: float, scale_div: float) -> None:
    """Give the visible attributes of an INSERT a fixed text height and stack them right of the symbol.

    A tag that the block shows by default but the entity leaves out of ``visible_tags`` (e.g. ``STAMM`` of a tree
    whose trunk was not measured) stays in the INSERT as invisible data.
    """
    height = entity.get("text_height")
    visible = set(entity.get("visible_tags", ()))
    if "visible_tags" in entity:
        for attrib in reference.attribs:
            if attrib.dxf.tag not in visible and not attrib.is_invisible:
                attrib.is_invisible = True
    if not height or not visible:
        return
    h = float(height) / scale_div
    shown = [attrib for attrib in reference.attribs if attrib.dxf.tag in visible]
    line = 1.5 * h
    offset_x = float(entity.get("label_offset", 0.0)) / scale_div + 0.5 * h
    top = (len(shown) - 1) / 2.0 * line - 0.35 * h
    cos, sin = math.cos(math.radians(rotation)), math.sin(math.radians(rotation))
    base = reference.dxf.insert
    for index, attrib in enumerate(shown):
        dx, dy = offset_x, top - index * line
        attrib.dxf.height = h
        attrib.dxf.rotation = rotation
        attrib.dxf.insert = (base.x + dx * cos - dy * sin, base.y + dx * sin + dy * cos, base.z)


def _layout_opening_label(reference: Any, rotation: float, xscale: float, yscale: float, scale_div: float, units_per_metre: float) -> None:
    """Place an opening label beside its symbol at a fixed, readable height."""
    label = next((attrib for attrib in reference.attribs if attrib.dxf.tag == "LABEL"), None)
    if label is None:
        return
    height = OPENING_LABEL_TEXT_HEIGHT_M * units_per_metre / scale_div
    gap = OPENING_LABEL_GAP_M * units_per_metre / scale_div
    cos, sin = math.cos(math.radians(rotation)), math.sin(math.radians(rotation))
    base = reference.dxf.insert
    normal_side = -1.0 if yscale >= 0.0 else 1.0
    along = 0.5 * xscale
    label.is_invisible = False
    label.dxf.layer = reference.dxf.layer
    label.dxf.height = height
    label.dxf.rotation = rotation
    label.dxf.insert = (base.x + along * cos - normal_side * (height + gap) * sin,
                        base.y + along * sin + normal_side * (height + gap) * cos, base.z)


def _attribute_text(value: object) -> str:
    if value is None:
        return MISSING_VALUE
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.2f}" if math.isfinite(float(value)) else MISSING_VALUE
    text = str(value).strip()
    return text or MISSING_VALUE


def _default_text_height() -> float:
    try:
        from samcloud.drone.contracts import load_drone_config
        return float(load_drone_config().get("dxf", {}).get("block_text_height_m", DEFAULT_BLOCK_TEXT_HEIGHT_M))
    except Exception:  # noqa: BLE001 - config unavailable: use the built-in default
        return DEFAULT_BLOCK_TEXT_HEIGHT_M


def _measure_text(label: str, value: object) -> str:
    """``LABEL=<d> m`` for a finite number, ``LABEL=n/a`` otherwise."""
    if value is None or isinstance(value, str) or not math.isfinite(float(value)):
        return f"{label}={MISSING_VALUE}"
    return f"{label}={float(value):.2f} m"


def outdoor_symbol_insert(
    kind: str,
    xyz: Iterable[float],
    attributes: dict[str, object] | None = None,
    crown_radius: float | None = None,
    text_height: float | None = None,
) -> dict[str, Any]:
    """Return the ``insert`` entity dict for a TREE, TREE_STEM, SHRUB or MANHOLE symbol.

    Every attribute of the block is written; missing values become "n/a" (never estimated).
    The block scale is the measured radius (``crown_radius``: crown radius of TREE/SHRUB, trunk radius of
    TREE_STEM, cover radius of MANHOLE); without a radius the scale is 1.
    A TREE without an explicit CROWN_DIA gets ``2 * crown_radius`` (a measured value).
    TREE also gets the labels ``KRONE=<d> m``, ``STAMM=<d> m`` / ``STAMM=nicht gemessen`` and ``HOEHE=<h> m``
    (the crown shape is only in the IFC); ``STAMM`` is shown only for a measured trunk. MANHOLE shows ``Z_DECKEL``.
    Visible labels are ``text_height`` (default ``dxf.block_text_height_m``) metres high.
    """
    name = str(kind).upper()
    if name not in OUTDOOR_BLOCK_ATTRIBUTES:
        raise ValueError(f"unknown outdoor symbol kind '{kind}'")
    given = {str(key).upper(): value for key, value in (attributes or {}).items()}
    radius = float(crown_radius) if crown_radius is not None and math.isfinite(float(crown_radius)) and float(crown_radius) > 0 else None
    if name == "TREE" and radius is not None and given.get("CROWN_DIA") is None:
        given["CROWN_DIA"] = 2.0 * radius
    trunk_ok = False
    if name == "TREE":
        trunk = given.get("TRUNK_DIA")
        trunk_ok = trunk is not None and not isinstance(trunk, str) and math.isfinite(float(trunk))
        given.setdefault("KRONE", _measure_text("KRONE", given.get("CROWN_DIA")))
        given.setdefault("STAMM", _measure_text("STAMM", trunk) if trunk_ok else f"STAMM={NOT_MEASURED}")
        given.setdefault("HOEHE", _measure_text("HOEHE", given.get("HEIGHT")))
    texts = {tag: _attribute_text(given.get(tag)) for tag in OUTDOOR_BLOCK_ATTRIBUTES[name]}
    if name == "MANHOLE":
        scale = radius / _MANHOLE_BLOCK_RADIUS if radius is not None else 1.0
        symbol_radius = _MANHOLE_BLOCK_RADIUS * scale
    else:
        scale = radius if (radius is not None and name in {"TREE", "TREE_STEM", "TREE_CROWN", "SHRUB"}) else 1.0
        symbol_radius = scale if name in {"TREE", "SHRUB"} else 0.0
    point = list(xyz)
    insert: dict[str, Any] = {
        "type": "insert",
        "name": name,
        "layer": _SYMBOL_LAYERS[name],
        "point": [float(point[0]), float(point[1]), float(point[2]) if len(point) > 2 else 0.0],
        "xscale": scale,
        "yscale": scale,
        "rotation": 0.0,
        "attributes": texts,
    }
    if name in VISIBLE_BLOCK_ATTRIBUTES:
        shown = list(VISIBLE_BLOCK_ATTRIBUTES[name])
        if name == "TREE" and not trunk_ok:
            shown.remove("STAMM")   # the trunk is labelled only when it was measured (the attribute stays as data)
        insert["visible_tags"] = shown
        insert["text_height"] = float(text_height) if text_height else _default_text_height()
        insert["label_offset"] = float(symbol_radius)
    return insert


def contours_as_splines(entities: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert ``polyline3d`` contour entities to SPLINE fit-point entities.

    Layer and other keys are kept, Z values are kept, closed contours stay closed (a duplicated
    closing vertex is dropped). Entities of other types are passed through unchanged.
    """
    converted: list[dict[str, Any]] = []
    for entity in entities:
        if entity.get("type") != "polyline3d":
            converted.append(entity)
            continue
        points = [[float(v) for v in point] for point in entity["points"]]
        closed = bool(entity.get("closed", False))
        if closed and len(points) > 1 and math.dist(points[0], points[-1]) < 1e-9:
            points = points[:-1]
        spline = {key: value for key, value in entity.items() if key != "points"}
        spline.update({"type": "spline", "fit_points": points, "closed": closed})
        converted.append(spline)
    return converted


def assert_no_tin_outside(doc: ezdxf.document.Drawing, allowed_layer: str = TIN_LAYER) -> list[Any]:
    """Return every 3DFACE (TIN mesh) entity that is not on ``allowed_layer`` (empty list = clean)."""
    return [entity for entity in doc.modelspace() if entity.dxftype() == "3DFACE" and entity.dxf.layer != allowed_layer]


def sanitize_dxf_name(name: str) -> str:
    """Sanitize a name for Windows filenames by replacing invalid and control chars."""
    invalid = set('<>:"/\\|?*')
    cleaned = [("_" if char in invalid or ord(char) < 32 else char) for char in name]
    result = "".join(cleaned).rstrip(". ")
    return result or "_"


def export_plan(
    result: DxfPlanResult,
    out_dir: Path,
    coordinates: str = "local",
    post_build: Callable[[ezdxf.document.Drawing], None] | None = None,
) -> Path:
    """Atomically export exactly the reviewed result and verify the saved DXF.

    ``post_build`` (optional) may adjust the built document before it is saved (e.g. translate the X-NOTE line);
    without it the output is unchanged.
    """
    destination_directory = Path(out_dir)
    destination_directory.mkdir(parents=True, exist_ok=True)
    suffix = "site" if result.level_name == "site" else sanitize_dxf_name(result.level_name)
    safe_project = sanitize_dxf_name(result.project_name)
    destination = destination_directory / f"{safe_project}_{suffix}.dxf"
    document = build_dxf_document(result, coordinates=coordinates)
    if post_build is not None:
        post_build(document)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{destination.stem}.", suffix=".tmp", dir=destination_directory)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        document.saveas(temporary)
        _audit(ezdxf.readfile(temporary))
        os.replace(temporary, destination)
    except Exception as error:
        if temporary.exists():
            temporary.unlink()
        raise RuntimeError(f"DXF export audit failed: {error}") from error
    return destination


def _draw_stage(entity: dict) -> int:
    """0 for hatch fills, 2 for texts, 1 for all other geometry."""
    kind = entity.get("type")
    if kind == "hatch":
        return 0
    if kind == "text":
        return 2
    return 1


def _ensure_furniture_block(document: ezdxf.document.Drawing) -> None:
    if "FURNITURE" in document.blocks:
        return
    block = document.blocks.new("FURNITURE")
    block.add_lwpolyline([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], close=True)
    block.add_attdef("class", (0.0, -0.15), "", height=0.08)
    block.add_attdef("height", (0.0, -0.3), "", height=0.08)
    block.add_attdef("instance", (0.0, -0.45), "", height=0.08)
    block.add_attdef("label", (0.0, -0.6), "", height=0.08)


def _add_entity(
    modelspace: ezdxf.layouts.Modelspace,
    entity: dict,
    layer: str,
    result: DxfPlanResult,
    coordinates: str,
    scale_div: float | None = None,
    yaw: float | None = None,
) -> None:
    if scale_div is None or yaw is None:
        scale_div, yaw = frame_scale_and_yaw(result.frame, coordinates)
    entity_type = entity.get("type")
    attributes = {"layer": layer}
    if entity_type == "line":
        modelspace.add_line(_point(entity["start"], result, coordinates), _point(entity["end"], result, coordinates), dxfattribs=attributes)
    elif entity_type == "polyline":
        points = [_point(point, result, coordinates) for point in entity["points"]]
        heights = entity.get("z")
        if heights is not None and len(heights) == len(points):
            # One continuous 3D polyline per ring (terrain breakline); heights come from the DTM.
            modelspace.add_polyline3d(
                [_point([*point_xy[:2], height], result, coordinates) for point_xy, height in zip(entity["points"], heights, strict=True)],
                close=bool(entity.get("closed", False)), dxfattribs=attributes,
            )
            for hole, hole_heights in zip(entity.get("holes", []), entity.get("hole_z", []), strict=False):
                modelspace.add_polyline3d([_point([*point_xy[:2], height], result, coordinates) for point_xy, height in zip(hole, hole_heights, strict=True)], close=True, dxfattribs=attributes)
        else:
            # x and y only: ezdxf reads a third value as line width, and the original height is not 0
            modelspace.add_lwpolyline([point[:2] for point in points], close=bool(entity.get("closed", False)), dxfattribs=attributes)
            for hole in entity.get("holes", []):
                modelspace.add_lwpolyline([_point(point, result, coordinates)[:2] for point in hole], close=True, dxfattribs=attributes)
        if result.layer_hatches.get(layer, False) and entity.get("closed", False):
            hatch_color = 256 if (result.mode == "outdoor" and layer in outdoor_layer_styles()) else result.layer_colors.get(layer, 7)
            hatch = modelspace.add_hatch(color=hatch_color, dxfattribs=attributes)
            style = result.layer_styles.get(layer, {})
            hatch_pattern = style.get("hatch_pattern")
            if hatch_pattern:
                scale = float(style.get("hatch_scale") or 1.0)
                hatch.set_pattern_fill(hatch_pattern, color=hatch_color, scale=scale)
            hatch.paths.add_polyline_path(points, is_closed=True)
            for hole in entity.get("holes", []):
                hatch.paths.add_polyline_path([_point(point, result, coordinates) for point in hole], is_closed=True)
    elif entity_type == "hatch":
        # Area fill only (for example wall poché); the outline is a separate polyline entity.
        points = [_point(point, result, coordinates) for point in entity.get("points", [])]
        if len(points) >= 3:
            style = result.layer_styles.get(layer, {})
            hatch = modelspace.add_hatch(color=256, dxfattribs=attributes)
            hatch_pattern = style.get("hatch_pattern")
            if hatch_pattern and str(hatch_pattern).upper() != "SOLID":
                hatch.set_pattern_fill(str(hatch_pattern), color=256, scale=float(style.get("hatch_scale") or 1.0))
            hatch.paths.add_polyline_path([point[:2] for point in points], is_closed=True)
            for hole in entity.get("holes", []):
                if len(hole) >= 3:
                    hatch.paths.add_polyline_path([_point(point, result, coordinates)[:2] for point in hole], is_closed=True)
    elif entity_type == "polyline3d":
        points = [_point(point, result, coordinates) for point in entity["points"]]
        modelspace.add_polyline3d(points, close=bool(entity.get("closed", False)), dxfattribs=attributes)
    elif entity_type == "lwpolyline":
        # Elevated 2D polyline: x/y from the points, constant elevation from `elevation` (or the first point z).
        if entity.get("thickness"):  # An extruded outline (custom element: elevation = bottom, thickness = height)
            attributes = {**attributes, "thickness": float(entity["thickness"])}
        raw = [list(point) for point in entity["points"]]
        elevation = entity.get("elevation")
        points3 = [
            _point([p[0], p[1], float(elevation) if elevation is not None else (p[2] if len(p) > 2 else 0.0)], result, coordinates)
            for p in raw
        ]
        z_value = points3[0][2] if points3 else 0.0
        bulges = entity.get("bulges")
        if bulges is not None and len(points3) >= 2:
            # Arc segments: the bulge of segment i belongs to vertex i (DXF LWPOLYLINE convention, tan(sweep / 4)).
            values = [float(b) for b in bulges][: len(points3)]
            values += [0.0] * (len(points3) - len(values))
            modelspace.add_lwpolyline([(point[0], point[1], value) for point, value in zip(points3, values, strict=True)],
                                      format="xyb", close=bool(entity.get("closed", False)),
                                      dxfattribs={**attributes, "elevation": z_value})
        else:
            modelspace.add_lwpolyline([point[:2] for point in points3], close=bool(entity.get("closed", False)), dxfattribs={**attributes, "elevation": z_value})
        if entity.get("hatch", False) and entity.get("closed", False) and len(points3) >= 3:
            # Optional boundary hatch, off unless the entity asks for it.
            hatch = modelspace.add_hatch(color=256, dxfattribs={**attributes, "elevation": (0.0, 0.0, z_value)})
            hatch_path = [(p[0], p[1], b) for p, b in zip(points3, [*(float(v) for v in bulges), *([0.0] * len(points3))], strict=False)] if bulges is not None else [point[:2] for point in points3]
            hatch.paths.add_polyline_path(hatch_path, is_closed=True)
    elif entity_type == "3dface":
        corners = [_point(point, result, coordinates) for point in entity["points"]]
        if len(corners) == 3:
            corners.append(corners[2])
        modelspace.add_3dface(corners, dxfattribs=attributes)
    elif entity_type == "spline":
        fit_points = [_point(point, result, coordinates) for point in entity["fit_points"]]
        spline = modelspace.add_spline(fit_points=fit_points, dxfattribs=attributes)
        if entity.get("closed", False):
            spline.closed = True
    elif entity_type == "circle":
        radius = float(entity["radius"]) / scale_div
        modelspace.add_circle(_point(entity["center"], result, coordinates), radius, dxfattribs=attributes)
    elif entity_type == "point":
        modelspace.add_point(_point(entity["point"], result, coordinates), dxfattribs=attributes)
    elif entity_type == "insert":
        rotation = float(entity.get("rotation", 0.0)) + yaw
        xscale = float(entity.get("xscale", 1.0)) / scale_div
        yscale = float(entity.get("yscale", 1.0)) / scale_div
        source_name = str(entity["name"]).upper()
        name = source_name
        if source_name == "DOOR":
            from samcloud.ortho.vector.symbols import ensure_door_block

            name = ensure_door_block(modelspace.doc, float(entity.get("xscale", 1.0)), float(result.fingerprint_inputs.get("units_per_metre", 1.0) or 1.0))
        reference = modelspace.add_blockref(
            name,
            _point(entity["point"], result, coordinates),
            dxfattribs={**attributes, "rotation": rotation, "xscale": xscale, "yscale": yscale},
        )
        reference.add_auto_attribs(entity.get("attributes", {}))
        for attrib in reference.attribs:
            attrib.dxf.width = 1.0  # else the letters are stretched like the block: a window in a thin wall 30 times
            if attrib.dxf.extrusion.z < 0:  # a mirrored block turns the plane of its attributes over: x was written with the wrong sign
                for name in ("insert", "align_point"):
                    if attrib.dxf.hasattr(name):
                        attrib.dxf.set(name, attrib.ocs().to_wcs(attrib.dxf.get(name)))
                attrib.dxf.rotation = 180.0 - attrib.dxf.rotation
                attrib.dxf.extrusion = (0.0, 0.0, 1.0)
        if source_name in {"DOOR", "WINDOW"}:
            _layout_opening_label(reference, rotation, xscale, yscale, scale_div,
                                  float(result.fingerprint_inputs.get("units_per_metre", 1.0) or 1.0))
        else:
            _layout_symbol_attribs(reference, entity, rotation, scale_div)
    elif entity_type == "arc":
        radius = float(entity["radius"]) / scale_div
        start_angle = float(entity["start_angle"]) + yaw
        end_angle = float(entity["end_angle"]) + yaw
        modelspace.add_arc(_point(entity["center"], result, coordinates), radius, start_angle, end_angle, dxfattribs=attributes)
    elif entity_type == "text":
        align_name = str(entity.get("align", "MIDDLE_CENTER"))
        align_enum = getattr(TextEntityAlignment, align_name, TextEntityAlignment.MIDDLE_CENTER)
        point = _point(entity["point"], result, coordinates)
        height = float(entity.get("height", 0.12)) / scale_div
        rotation = float(entity.get("rotation", 0.0)) + yaw
        text_entity = modelspace.add_text(
            str(entity.get("text", "")),
            height=height,
            rotation=rotation,
            dxfattribs=attributes,
        )
        text_entity.set_placement(point, align=align_enum)
        from samcloud.dxf.text_language import entity_names

        names = entity_names(entity)
        if names is not None:
            if NAMES_APP_ID not in modelspace.doc.appids:
                modelspace.doc.appids.new(NAMES_APP_ID)
            text_entity.set_xdata(NAMES_APP_ID, [(1000, f"{language}={name}"[:255]) for language, name in names.items()])


ELEMENT_APP_ID = "SAMCLOUD"
NAMES_APP_ID = "SAMCLOUD_NAMES"  # German and English name of the element on its label (``de=...`` / ``en=...``)


def read_entity_names(entity: Any) -> dict[str, str] | None:
    """The ``SAMCLOUD_NAMES`` XDATA of a DXF text as ``{"de", "en"}``; None without both names."""
    from samcloud.dxf.text_language import entity_names

    if not entity.has_xdata(NAMES_APP_ID):
        return None
    pairs = [str(tag.value).partition("=") for tag in entity.get_xdata(NAMES_APP_ID)]
    return entity_names({"_names": {language: name for language, _sep, name in pairs}})


def _tag_element(document: ezdxf.document.Drawing, modelspace: ezdxf.layouts.Modelspace, first: int, entity: dict) -> None:
    """XDATA ``SAMCLOUD`` on the DXF entities drawn for one model element (``samcloud.dxf.plan_sync``): element id (plan / IFC tag),
    IFC class, IFC GlobalId and the plan walls merged into a wall body (space separated)."""
    if ELEMENT_APP_ID not in document.appids:
        document.appids.new(ELEMENT_APP_ID)
    members = entity.get("_element_members") or []
    values = [(1000, str(entity.get("_element_id") or "")), (1000, str(entity.get("_ifc_class") or "")),
              (1000, str(entity.get("_ifc_guid") or "")), (1000, " ".join(str(m) for m in members))]
    attributes = entity.get("_attributes") or {}
    if attributes and ATTRIBUTE_APP_ID not in document.appids:
        document.appids.new(ATTRIBUTE_APP_ID)
    pairs = [(1000, f"{key}={_attribute_text(value)}"[:255]) for key, value in attributes.items()]
    for index in range(first, len(modelspace)):
        modelspace[index].set_xdata(ELEMENT_APP_ID, values)
        if pairs:
            modelspace[index].set_xdata(ATTRIBUTE_APP_ID, pairs)


ATTRIBUTE_APP_ID = "SAMCLOUD_ATTR"   # The element attributes (``KEY=value``, metres) on every DXF entity of an element


def read_element_attributes(entity: Any) -> dict[str, str]:
    """The ``SAMCLOUD_ATTR`` XDATA of a DXF entity as ``{key: value}`` (empty without)."""
    try:
        pairs = [str(tag.value) for tag in entity.get_xdata(ATTRIBUTE_APP_ID)]
    except Exception:  # noqa: BLE001 - no XDATA of this application
        return {}
    return dict(pair.split("=", 1) for pair in pairs if "=" in pair)


def _point(value: object, result: DxfPlanResult, coordinates: str) -> tuple[float, float, float]:
    raw = list(value)
    local = (float(raw[0]), float(raw[1]), float(raw[2]) if len(raw) > 2 else 0.0)
    if coordinates == "original":
        original = result.frame.to_original(np.asarray([local], dtype=np.float64))[0]
        return (float(original[0]), float(original[1]), float(original[2]))
    return local


def _note_point(result: DxfPlanResult, coordinates: str) -> tuple[float, float, float]:
    left, bottom, _right, _top = result.background.bounds
    return _point((left, bottom, 0.0), result, coordinates)


def _audit(document: ezdxf.document.Drawing) -> None:
    auditor = document.audit()
    if auditor.has_errors:
        details = "; ".join(error.message for error in auditor.errors)
        raise RuntimeError(details or "DXF auditor reported errors")
