# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Domain adapters of the object dossiers: one interface over the indoor plan and the outdoor (drone site) scene.

An :class:`Item` is one element (or one unmodelled point cluster) in the domain's metric frame:

* indoor: x / y plan metres (``plan_model.json`` local units / ``units_per_metre``), z = metres above the storey floor;
* outdoor: x / y / z local scene metres (LV95 / LN02 minus ``settings.origin_offset``); positions the model reads are
  given back in LV95 e / n and LN02 (:meth:`Adapter.out_xy`, :meth:`Adapter.out_z`).

The adapter gives the dossier builder everything it needs without knowing the domain: the items, the points in a box
(metres + class code), class names / colours, the element fit of the review tools, the photo crops, the IFC attributes
of the last export (``products/bim/<scope>/props.json``), the DXF file of the last export and the transform of its
coordinates, the 3D lines (``<project>/lines3d``) in the domain frame.  Everything is read only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

LOGGER = logging.getLogger(__name__)

INDOOR_KINDS = ("wall", "opening", "furniture", "ceiling_object", "stair", "room")
OUTDOOR_KINDS = (
    "building",
    "fence",
    "site_wall",
    "curb",
    "tree",
    "manhole",
    "pavement",
)

# class colours of the dossier pictures (indoor SAM3 scalar classes / outdoor LAS codes); unknown classes are grey
INDOOR_COLOURS: dict[int, tuple[float, float, float]] = {
    0: (0.55, 0.55, 0.55),
    1: (0.85, 0.55, 0.15),
    2: (0.35, 0.35, 0.40),
    3: (0.70, 0.85, 0.95),
    4: (0.80, 0.75, 0.60),
    5: (0.60, 0.30, 0.10),
    6: (0.20, 0.70, 0.90),
    7: (0.50, 0.20, 0.60),
    8: (0.40, 0.40, 0.70),
    9: (0.30, 0.30, 0.30),
    10: (0.30, 0.30, 0.30),
    11: (0.30, 0.30, 0.30),
    12: (0.50, 0.50, 0.20),
    13: (0.50, 0.50, 0.20),
    14: (0.95, 0.80, 0.10),
    15: (0.50, 0.50, 0.20),
    16: (0.60, 0.80, 0.30),
    17: (0.15, 0.60, 0.25),
    18: (0.85, 0.20, 0.20),
    19: (0.30, 0.45, 0.95),
}
OUTDOOR_COLOURS: dict[int, tuple[float, float, float]] = {
    2: (0.65, 0.55, 0.40),
    3: (0.55, 0.80, 0.35),
    4: (0.35, 0.70, 0.25),
    5: (0.10, 0.50, 0.15),
    6: (0.80, 0.30, 0.25),
    11: (0.35, 0.35, 0.38),
    71: (0.55, 0.55, 0.55),
    72: (0.60, 0.45, 0.30),
    73: (0.75, 0.72, 0.68),
    74: (0.95, 0.85, 0.20),
    75: (0.10, 0.10, 0.80),
    77: (0.85, 0.10, 0.75),
    82: (1.00, 0.93, 0.00),
    83: (0.85, 0.70, 0.50),
    94: (0.30, 0.60, 0.20),
    95: (0.40, 0.25, 0.10),
    103: (0.55, 0.25, 0.10),
    104: (0.20, 0.70, 0.90),
    144: (0.75, 0.25, 0.20),
    145: (0.90, 0.45, 0.35),
}
INDOOR_OBJECT_CLASSES = (1, 17, 18, 19)
OUTDOOR_BUILDING_CODES = (6, 103, 104, 144, 145)


def _r(value: float, digits: int = 3) -> float:
    return float(round(float(value), digits))


def file_stamp(path: Path | None) -> str:
    """``name:mtime_ns:size`` of a file ('' when missing): part of the dossier cache key."""
    if path is None:
        return ""
    try:
        stat = Path(path).stat()
    except OSError:
        return ""
    return f"{Path(path).name}:{stat.st_mtime_ns}:{stat.st_size}"


def short_hash(value: Any) -> str:
    text = (
        value
        if isinstance(value, str)
        else json.dumps(value, sort_keys=True, default=str)
    )
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


@dataclass
class Item:
    """One element / cluster in the domain frame (see the module doc)."""

    id: str
    kind: str
    type: str
    label: str
    ring: np.ndarray  # (N, 2) closed outline without the repeated first point
    z: tuple[float, float] | None
    axis: np.ndarray | None = (
        None  # (M, 2) centreline / axis polyline (walls, fences, curbs, openings)
    )
    thickness: float | None = None
    signature: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    element: Any = None

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        ring = np.asarray(self.ring, dtype=float).reshape(-1, 2)
        return (
            float(ring[:, 0].min()),
            float(ring[:, 1].min()),
            float(ring[:, 0].max()),
            float(ring[:, 1].max()),
        )

    def polygon(self) -> Any:
        from shapely.geometry import Polygon

        ring = np.asarray(self.ring, dtype=float).reshape(-1, 2)
        if len(ring) < 3:
            from shapely.geometry import Point

            return Point(*ring.mean(axis=0)).buffer(0.05)
        polygon = Polygon(ring)
        return polygon if polygon.is_valid else polygon.buffer(0)

    @property
    def main_axis(self) -> tuple[np.ndarray, np.ndarray, float] | None:
        """(origin, unit direction, length) of the item's main axis: its axis polyline end to end, else the longer side
        of the outline's oriented box."""
        if self.axis is not None and len(self.axis) >= 2:
            p0, p1 = np.asarray(self.axis[0], float), np.asarray(self.axis[-1], float)
            length = float(np.linalg.norm(p1 - p0))
            if length > 1e-6:
                return p0, (p1 - p0) / length, length
        try:
            rectangle = self.polygon().minimum_rotated_rectangle
            coords = np.asarray(rectangle.exterior.coords, dtype=float)[:4]
        except Exception:  # noqa: BLE001 - degenerate outline
            return None
        if len(coords) < 4:
            return None
        a, b = coords[1] - coords[0], coords[2] - coords[1]
        if np.linalg.norm(a) < np.linalg.norm(b):
            a = b
        length = float(np.linalg.norm(a))
        if length <= 1e-6:
            return None
        centre = coords.mean(axis=0)
        u = a / length
        return centre - u * length / 2.0, u, length


class Adapter:
    """Base class; see :class:`IndoorAdapter` / :class:`OutdoorAdapter`."""

    kind = ""
    colours: dict[int, tuple[float, float, float]] = {}
    margin_m = 0.6  # picture margin around an item
    section_half_m = 0.12  # half width of the section band
    near_m = 0.35  # "near" radius for 3D lines / neighbours
    line_tolerance_m = 0.05  # DXF outline match tolerance
    cell_m = 0.05  # occupancy raster of the shape analysis

    def __init__(
        self,
        project: Path | str,
        scope: str,
        model: Any,
        *,
        cloud: Any = None,
        cloud_loader: Callable[[], Any] | None = None,
    ) -> None:
        self.project = Path(project)
        self.scope = str(scope)
        self.model = model
        self._cloud = cloud
        self._cloud_loader = cloud_loader
        self._cloud_failed = False
        self._items: list[Item] | None = None
        self._props: dict[str, Any] | None = None
        self._lines: dict[str, Any] | None = None
        self._dxf: Any = None

    # ------------------------------------------------------------------------------------------------- cloud
    @property
    def cloud(self) -> Any:
        if self._cloud is None and not self._cloud_failed:
            try:
                self._cloud = self._load_cloud()
            except Exception as error:  # noqa: BLE001 - dossiers without points still carry the rest
                LOGGER.info("dossier: no point cloud (%s)", error)
                self._cloud_failed = True
        return self._cloud

    def _load_cloud(self) -> Any:
        if self._cloud_loader is not None:
            return self._cloud_loader()
        raise FileNotFoundError("no cloud loader")

    def points(
        self,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        z0: float | None = None,
        z1: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """(xyz (N, 3) domain metres, class codes (N,)) of the points in the box; empty without a cloud."""
        raise NotImplementedError

    def class_name(self, code: int) -> str:
        raise NotImplementedError

    def colour(self, code: int) -> tuple[float, float, float]:
        return self.colours.get(int(code), (0.6, 0.6, 0.6))

    # ------------------------------------------------------------------------------------------------- items
    def items(self) -> list[Item]:
        if self._items is None:
            self._items = self._build_items()
        return self._items

    def item(self, element_id: str) -> Item | None:
        wanted = str(element_id)
        for item in self.items():
            if item.id == wanted or (item.label and item.label == wanted):
                return item
        return None

    def _build_items(self) -> list[Item]:
        raise NotImplementedError

    def out_xy(self, xy: Any) -> list[float]:
        """A domain position as the model reads it (indoor: plan metres; outdoor: LV95 e / n)."""
        return [_r(float(xy[0])), _r(float(xy[1]))]

    def out_z(self, z: float) -> float:
        return _r(z)

    # ------------------------------------------------------------------------------------------------- evidence
    def fit(self, item: Item) -> dict[str, Any]:
        raise NotImplementedError

    def photos(self, item: Item, max_images: int) -> dict[str, Any]:
        raise NotImplementedError

    def photo_priority(self, item: Item) -> bool:
        """True for the elements whose photos matter most (buildings / rooms and walls): they are built first and
        may use the reserve of the dossier time budget for their photos."""
        return False

    def ifc(self, item: Item) -> dict[str, Any]:
        raise NotImplementedError

    def dxf_path(self) -> Path | None:
        raise NotImplementedError

    def dxf_to_domain(self, xy: np.ndarray) -> np.ndarray:
        return np.asarray(xy, dtype=float)

    def lines(self) -> dict[str, Any] | None:
        """{"endpoints": (N, 2, 3) domain metres, "n_views", "class_a", "class_b", "names"} or None."""
        if self._lines is None:
            try:
                self._lines = self._load_lines() or {}
            except Exception as error:  # noqa: BLE001 - 3D lines are optional evidence
                LOGGER.info("dossier: no 3D lines (%s)", error)
                self._lines = {}
        return self._lines or None

    def _load_lines(self) -> dict[str, Any] | None:
        raise NotImplementedError

    def props(self) -> dict[str, Any]:
        """The IFC attributes of the last export ({GlobalId: entry}); empty when there is none."""
        if self._props is None:
            self._props = {}
            path = self.props_path()
            if path is not None and path.is_file():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    elements = data.get("elements") if isinstance(data, dict) else None
                    if isinstance(elements, dict):
                        self._props = elements
                except (OSError, ValueError) as error:
                    LOGGER.info("dossier: props.json unreadable (%s)", error)
        return self._props

    def props_path(self) -> Path | None:
        raise NotImplementedError

    def stamp(self) -> str:
        """Key of the inputs every dossier depends on (cloud, lines, DXF, IFC attributes)."""
        return short_hash(
            [
                self.kind,
                self.cloud_stamp(),
                file_stamp(self.project / "lines3d" / "lines3d.npz"),
                file_stamp(self.dxf_path()),
                file_stamp(self.props_path()),
            ]
        )

    def cloud_stamp(self) -> str:
        return ""

    def storey(self) -> tuple[float, float] | None:
        """(floor, ceiling) of the frame (indoor) or None."""
        return None

    def object_codes(self, item: Item) -> tuple[int, ...] | None:
        """Class codes whose points form the item (shape analysis); None = every point in its height band."""
        return None


# ------------------------------------------------------------------------------------------------------- indoor


def _element_id_of(entry: dict[str, Any]) -> str | None:
    """The scene element id an IFC props entry carries (``Raumlot_Quality.ElementId``), None without one."""
    psets = entry.get("psets") if isinstance(entry, dict) else None
    if not isinstance(psets, dict):
        return None
    for name in ("Raumlot_Quality",):
        value = (psets.get(name) or {}).get("ElementId") if isinstance(psets.get(name), dict) else None
        if value:
            return str(value)
    return None


def _compact_ifc(entry: dict[str, Any] | None, global_id: str | None) -> dict[str, Any]:
    if not isinstance(entry, dict):
        return {"global_id": global_id, "in_ifc": False}
    result: dict[str, Any] = {
        "global_id": global_id,
        "in_ifc": True,
        "ifc_class": entry.get("ifc_class"),
        "name": entry.get("name"),
        "predefined_type": entry.get("predefined_type"),
        "object_type": entry.get("object_type"),
    }
    quantities: dict[str, Any] = {}
    other: dict[str, Any] = {}
    for pset, values in (entry.get("psets") or {}).items():
        if not isinstance(values, dict):
            continue
        if str(pset).startswith("Qto_"):
            for key, value in values.items():
                if isinstance(value, (int, float)) and len(quantities) < 8:
                    quantities[key] = _r(value, 3)
        elif str(pset) in ("Raumlot_Quality",):
            continue
        else:
            for key, value in values.items():
                if len(other) >= 10:
                    break
                if isinstance(value, (int, float, str, bool)) and len(str(value)) <= 60:
                    other[f"{pset}.{key}"] = (
                        _r(value, 3) if isinstance(value, float) else value
                    )
    if quantities:
        result["quantities"] = quantities
    if other:
        result["properties"] = other
    return result


class IndoorAdapter(Adapter):
    kind = "indoor"
    colours = INDOOR_COLOURS
    margin_m = 0.6
    section_half_m = 0.10
    near_m = 0.35
    line_tolerance_m = 0.05
    cell_m = 0.05

    def __init__(
        self, project: Path | str, scope: str, plan: Any, **kwargs: Any
    ) -> None:
        super().__init__(project, scope, plan, **kwargs)
        self.upm = float(plan.units_per_metre or 1.0)
        self.floor = float(plan.floor_z) / self.upm

    def _load_cloud(self) -> Any:
        if self._cloud_loader is not None:
            return self._cloud_loader()
        from samcloud.assistant.pointcloud import ProjectCloud

        return ProjectCloud.load(self.project, self.scope, plan=self.model)

    def cloud_stamp(self) -> str:
        from samcloud.assistant.paths import classified_ply_path

        return file_stamp(classified_ply_path(self.project))

    def storey(self) -> tuple[float, float] | None:
        plan = self.model
        if plan.ceiling_z is not None and plan.ceiling_z > plan.floor_z:
            return 0.0, (float(plan.ceiling_z) - float(plan.floor_z)) / self.upm
        return 0.0, 2.6

    def points(
        self,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        z0: float | None = None,
        z1: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        cloud = self.cloud
        if cloud is None:
            return np.zeros((0, 3)), np.zeros(0, np.int64)
        box: dict[str, Any] = {"x": [x0, x1], "y": [y0, y1]}
        if z0 is not None and z1 is not None:
            box["z"] = [z0, z1]
        indices = cloud.select(box)
        return cloud.xyz_m(indices), np.asarray(cloud.cls[indices], dtype=np.int64)

    def instances(
        self, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float
    ) -> list[dict[str, Any]]:
        cloud = self.cloud
        if cloud is None:
            return []
        try:
            return list(
                cloud.points_in_box({"x": [x0, x1], "y": [y0, y1], "z": [z0, z1]}).get(
                    "instances"
                )
                or []
            )
        except Exception:  # noqa: BLE001 - informative only
            return []

    def class_name(self, code: int) -> str:
        cloud = self.cloud
        if cloud is not None:
            return cloud.class_name(int(code))
        from samcloud.assistant.pointcloud import DEFAULT_CLASS_NAMES

        return DEFAULT_CLASS_NAMES.get(int(code), f"class {int(code)}")

    def _build_items(self) -> list[Item]:
        from samcloud.assistant.domains.indoor import height_range, outline_ring
        from samcloud.assistant.edits import _room_polygon, wall_band

        plan, upm, floor = self.model, self.upm, self.floor
        storey = (self.storey() or (0.0, 2.6))[1]
        items: list[Item] = []
        for wall in plan.walls:
            try:
                band = wall_band(wall, upm)
            except Exception:  # noqa: BLE001 - a wall without length has no dossier
                continue
            ring = np.asarray(band.exterior.coords, dtype=float)[:-1] / upm
            top = float(wall.height_m) if wall.height_m else storey
            items.append(
                Item(
                    wall.id,
                    "wall",
                    f"wall ({wall.kind})" if wall.kind else "wall",
                    wall.id,
                    ring,
                    (0.0, top),
                    axis=np.asarray(wall.centreline, dtype=float) / upm,
                    thickness=float(wall.thickness_m),
                    signature=short_hash(wall.to_dict()),
                    element=wall,
                    extra={"wall_kind": wall.kind, "face_a": wall.face_a},
                )
            )
        for opening in plan.openings:
            ring = outline_ring(plan, "opening", opening.id)
            if not ring:
                continue
            axis = np.asarray(
                (math.cos(opening.axis_angle), math.sin(opening.axis_angle))
            )
            centre = np.asarray(opening.center, dtype=float) / upm
            half = float(opening.width_m) / 2.0
            items.append(
                Item(
                    opening.id,
                    "opening",
                    str(opening.kind),
                    opening.id,
                    np.asarray(ring, dtype=float),
                    (float(opening.sill_m), float(opening.head_m)),
                    axis=np.asarray([centre - axis * half, centre + axis * half]),
                    thickness=float(opening.wall_thickness_m),
                    signature=short_hash(opening.to_dict()),
                    element=opening,
                    extra={"host_wall": opening.host_wall_id},
                )
            )
        for item in plan.furniture:
            ring = outline_ring(plan, "furniture", item.id)
            if not ring:
                continue
            heights = height_range(plan, "furniture", item.id)
            z = (
                None
                if heights is None
                else (float(heights[0]) - floor, float(heights[1]) - floor)
            )
            kind = str(
                item.catalogue_kind or item.semantic_label or item.label or "furniture"
            )
            items.append(
                Item(
                    item.id,
                    "furniture",
                    kind,
                    str(item.label or kind),
                    np.asarray(ring, dtype=float),
                    z,
                    signature=short_hash(item.to_dict()),
                    element=item,
                    extra={
                        "shape_source": getattr(item, "shape_source", None),
                        "layer": item.layer,
                        "instance_id": item.instance_id,
                    },
                )
            )
        for obj in plan.ceiling_objects or []:
            if (
                not isinstance(obj, dict)
                or not obj.get("id")
                or not obj.get("footprint")
            ):
                continue
            ring = np.asarray(obj["footprint"], dtype=float).reshape(-1, 2) / upm
            if len(ring) < 3:
                continue
            items.append(
                Item(
                    str(obj["id"]),
                    "ceiling_object",
                    str(obj.get("label") or obj.get("kind") or "ceiling object"),
                    str(obj.get("label") or obj["id"]),
                    ring,
                    (storey - 0.25, storey),
                    signature=short_hash(obj),
                    element=obj,
                )
            )
        for stair in plan.stairs or []:
            if not isinstance(stair, dict) or not stair.get("id") or len(stair.get("footprint") or []) < 3:
                continue
            floor = float(plan.floor_z)
            items.append(Item(str(stair["id"]), "stair", "stair", str(stair["id"]), np.asarray(stair["footprint"], dtype=float)[:, :2] / upm,
                              ((float(stair["from_z"]) - floor) / upm, (float(stair["to_z"]) - floor) / upm), signature=short_hash(stair), element=stair))
        for room in plan.rooms:
            polygon = _room_polygon(room)
            if polygon is None or polygon.is_empty:
                continue
            if polygon.geom_type != "Polygon":
                polygon = max(getattr(polygon, "geoms", []), key=lambda g: g.area)
            ring = np.asarray(polygon.exterior.coords, dtype=float)[:-1] / upm
            items.append(
                Item(
                    room.id,
                    "room",
                    "room",
                    str(room.name or room.id),
                    ring,
                    (0.0, storey),
                    signature=short_hash(room.to_dict()),
                    element=room,
                    extra={"name_en": getattr(room, "name_en", None)},
                )
            )
        return items

    def fit(self, item: Item) -> dict[str, Any]:
        if (
            item.kind not in INDOOR_KINDS
            or self.cloud is None
        ):
            return {}
        from samcloud.assistant.review_tools import element_fit

        ctx = SimpleNamespace(
            proposal=SimpleNamespace(plan=self.model),
            get_cloud=lambda: self.cloud,
            project=self.project,
            level_id=self.scope,
        )
        return element_fit(ctx, item.id)

    def photos(self, item: Item, max_images: int) -> dict[str, Any]:
        from samcloud.assistant.photos import area_photos, element_photos

        local = [
            [float(x) * self.upm, float(y) * self.upm]
            for x, y in np.asarray(item.ring, dtype=float)
        ]
        if item.kind == "room":
            return area_photos(
                self.project, self.model, local, (0.0, 2.4), max_images=max_images
            )
        return element_photos(
            self.project,
            self.model,
            local,
            item.z,
            max_images=max_images,
            min_angle_deg=20.0,
        )

    def photo_priority(self, item: Item) -> bool:
        return item.kind in ("room", "wall")

    def props_path(self) -> Path | None:
        return self.project / "products" / "bim" / self.scope / "props.json"

    def ifc(self, item: Item) -> dict[str, Any]:
        if item.kind == "cluster":
            return {"in_ifc": False}
        try:
            from samcloud.assistant.selection import global_id_for

            gid = global_id_for(self.model, item.kind, item.id)
        except Exception:  # noqa: BLE001 - no id for this kind
            gid = None
        props = self.props()
        entry = props.get(gid) if gid else None
        if entry is None:  # walls / openings carry their plan id as Reference / name
            for key, value in props.items():
                if isinstance(value, dict) and value.get("name") == item.id:
                    gid, entry = key, value
                    break
        return _compact_ifc(entry, gid)

    def dxf_path(self) -> Path | None:
        """The clean 2D DXF of THIS level (``<name>_<level name or number>_clean.dxf``), the newest one."""
        import re

        from samcloud.dxf.state import load_state
        from samcloud.dxf.writer import sanitize_dxf_name

        folder = self.project / "products" / "dxf" / "export"
        if not folder.is_dir():
            return None
        found = sorted(
            folder.glob("*_clean.dxf"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        name = next((level.get("name") for level in load_state(self.project).levels if level.get("id") == self.scope), None)
        named = [path for path in found if name and path.name.endswith(f"_{sanitize_dxf_name(name)}_clean.dxf")]
        if named:
            return named[0]
        number = re.search(r"(\d+)$", self.scope)
        if number:
            own = [
                path
                for path in found
                if path.name.endswith(f"_{number.group(1)}_clean.dxf")
            ]
            if own:
                return own[0]
        return found[0] if len(found) == 1 or not number else None

    def dxf_to_domain(self, xy: np.ndarray) -> np.ndarray:
        from samcloud.assistant.quality.common import export_to_plan

        xy, path = np.asarray(xy, dtype=float), self.dxf_path()
        matrix = None if path is None else export_to_plan(path, self.model)
        if matrix is not None and len(xy):  # drawn in real coordinates
            xy = np.array([tuple(point)[:2] for point in matrix.transform_vertices([(x, y, 0.0) for x, y in xy])])
        return xy / self.upm

    def _load_lines(self) -> dict[str, Any] | None:
        from samcloud.cad_snap.indoor import indoor_frame_ok
        from samcloud.cad_snap.lines import load_lines3d
        from samcloud.dxf.las_source import Frame

        raw = load_lines3d(self.project / "lines3d" / "lines3d.npz")
        if raw is None or not len(raw):
            return None
        ok, reason = indoor_frame_ok(raw, self.project)
        if not ok:
            LOGGER.info("dossier: 3D lines not used (%s)", reason)
            return None
        data = self.model.frame or {}
        frame = Frame(
            origin=np.asarray(data.get("origin", [0.0, 0.0, 0.0]), dtype=float),
            scale_factor=float(data.get("scale_factor", 1.0)),
            rotation=np.asarray(data.get("rotation", np.eye(3).tolist()), dtype=float),
        )
        local = raw.transformed(frame.to_local).endpoints.copy()
        local[:, :, :2] /= self.upm
        local[:, :, 2] = (local[:, :, 2] - float(self.model.floor_z)) / self.upm
        return {
            "endpoints": local,
            "n_views": np.asarray(raw.n_views),
            "class_a": np.asarray(raw.class_a),
            "class_b": np.asarray(raw.class_b),
            "names": self.class_name,
        }

    def object_codes(self, item: Item) -> tuple[int, ...] | None:
        if item.kind in ("furniture", "cluster"):
            return INDOOR_OBJECT_CLASSES
        if item.kind == "wall":
            return (2,)
        return None


# ------------------------------------------------------------------------------------------------------ outdoor


class OutdoorAdapter(Adapter):
    kind = "outdoor"
    colours = OUTDOOR_COLOURS
    margin_m = 3.0
    section_half_m = 0.6
    near_m = 1.0
    line_tolerance_m = 0.3
    cell_m = 0.25

    def __init__(
        self,
        project: Path | str,
        scope: str,
        scene: Any,
        *,
        canopy_candidates: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(project, scope, scene, **kwargs)
        from samcloud.assistant.domains.outdoor_scene import origin_offset

        self.offset = np.asarray(origin_offset(scene), dtype=float)
        self.canopy_candidates = bool(canopy_candidates)
        self._refs: dict[str, str] | None = None

    def _load_cloud(self) -> Any:
        if self._cloud_loader is not None:
            return self._cloud_loader()
        from samcloud.assistant.domains.outdoor_cloud import OutdoorCloud

        return OutdoorCloud.load(self.project)

    def cloud_stamp(self) -> str:
        from samcloud.assistant.domains.outdoor_scene import cache_dir

        cache = cache_dir(self.project)
        return file_stamp(cache / "semantics.pkl") or file_stamp(cache / "load.pkl")

    def out_xy(self, xy: Any) -> list[float]:
        return [_r(float(xy[0]) + self.offset[0]), _r(float(xy[1]) + self.offset[1])]

    def out_z(self, z: float) -> float:
        return _r(float(z) + self.offset[2])

    def points(
        self,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        z0: float | None = None,
        z1: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        cloud = self.cloud
        if cloud is None:
            return np.zeros((0, 3)), np.zeros(0, np.int64)
        from samcloud.assistant.domains.outdoor_cloud import Region

        z = None if z0 is None or z1 is None else (float(z0), float(z1))
        xyz, classes = cloud.select(Region(box=(x0, x1, y0, y1), z=z))
        return np.asarray(xyz, dtype=float), np.asarray(classes, dtype=np.int64)

    def class_name(self, code: int) -> str:
        from samcloud.assistant.domains.outdoor_cloud import class_name

        return class_name(int(code))

    def refs(self) -> dict[str, str]:
        if self._refs is None:
            try:
                from samcloud.assistant.domains.outdoor_labels import display_labels

                self._refs = dict(display_labels(self.model))
            except Exception:  # noqa: BLE001 - labels are cosmetic
                self._refs = {}
        return self._refs

    def _build_items(self) -> list[Item]:
        from samcloud.assistant.domains.outdoor_edits import kind_of
        from samcloud.assistant.domains.outdoor_selection import (
            element_rings,
            element_z_range,
        )

        refs = self.refs()
        items: list[Item] = []
        for element in self.model.elements.values():
            kind = kind_of(element)
            if kind not in OUTDOOR_KINDS:
                continue
            try:
                rings = [
                    np.asarray(r, dtype=float)
                    for r in element_rings(element)
                    if len(r) >= 3
                ]
                z_range = element_z_range(self.model, element)
            except Exception:  # noqa: BLE001 - a broken element has no dossier
                continue
            if not rings:
                continue
            from shapely.geometry import Polygon

            ring = max(rings, key=lambda r: Polygon(r).area if len(r) >= 3 else 0.0)
            z = (
                None
                if z_range is None
                else (
                    float(z_range[0]) - self.offset[2],
                    float(z_range[1]) - self.offset[2],
                )
            )
            axis = None
            p = element.params
            if kind in ("fence", "site_wall", "curb") and getattr(p, "axis", None):
                axis = np.asarray(
                    [[float(q[0]), float(q[1])] for q in p.axis], dtype=float
                )
            thickness = None
            if kind == "fence":
                thickness = float(getattr(p, "thickness", 0.04) or 0.04)
            elif kind == "site_wall":
                thickness = float(getattr(p, "thickness", 0.0) or 0.0) or None
            elif kind == "curb":
                thickness = float(getattr(p, "width", 0.12) or 0.12)
            label = refs.get(element.id, "") or str(element.name or "")
            type_name = (
                kind
                if kind != "pavement"
                else f"pavement ({getattr(p, 'kind', 'road')})"
            )
            signature = short_hash(
                element.model_dump(
                    mode="json", exclude={"metrics", "notes", "ai_comments"}
                )
            )
            items.append(
                Item(
                    element.id,
                    kind,
                    type_name,
                    label,
                    ring,
                    z,
                    axis=axis,
                    thickness=thickness,
                    signature=signature,
                    element=element,
                    extra={"name": element.name},
                )
            )
        return items

    def fit(self, item: Item) -> dict[str, Any]:
        if item.kind not in OUTDOOR_KINDS or self.cloud is None:
            return {}
        from samcloud.assistant.review_tools_outdoor import element_fit_outdoor

        ctx = SimpleNamespace(
            proposal=SimpleNamespace(plan=self.model),
            get_cloud=lambda: self.cloud,
            project=self.project,
        )
        return element_fit_outdoor(ctx, item.id)

    def photos(self, item: Item, max_images: int) -> dict[str, Any]:
        from samcloud.assistant.photos import site_element_photos

        ring = [
            [float(x) + self.offset[0], float(y) + self.offset[1]]
            for x, y in np.asarray(item.ring, dtype=float)
        ]
        z0, z1 = item.z if item.z is not None else (0.0, 3.0)
        return site_element_photos(
            self.project,
            ring,
            (float(z0) + self.offset[2], float(z1) + self.offset[2]),
            max_images=max_images,
            min_angle_deg=25.0,
            prefer_oblique=item.kind == "building",
        )

    def photo_priority(self, item: Item) -> bool:
        return item.kind == "building"

    def props_path(self) -> Path | None:
        return self.project / "products" / "bim" / "site" / "props.json"

    def props(self) -> dict[str, Any]:
        """Site and building IFC attributes (the buildings are written to their own IFC)."""
        if self._props is None:
            merged = dict(super().props())
            path = self.project / "products" / "bim" / "building" / "props.json"
            if path.is_file():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(data.get("elements"), dict):
                        merged.update(data["elements"])
                except (OSError, ValueError, AttributeError):
                    pass
            self._props = merged
        return self._props

    def ifc(self, item: Item) -> dict[str, Any]:
        if item.kind == "cluster":
            return {"in_ifc": False}
        try:
            from samcloud.assistant.domains.outdoor_selection import global_id_of

            gid = global_id_of(item.id)
        except Exception:  # noqa: BLE001 - no id
            gid = None
        props = self.props()
        entry = props.get(gid) if gid else None
        if entry is not None and _element_id_of(entry) not in (None, item.id):
            entry = None  # A stale props.json (an older export) whose GlobalId belongs to another element
        if entry is None:  # the element id stored in the IFC (Tag / Raumlot ElementId) identifies the product
            for key, value in props.items():
                if isinstance(value, dict) and item.id in (value.get("tag"), _element_id_of(value)):
                    gid, entry = key, value
                    break
        if entry is None and item.kind == "building":
            # the building IFC names its elements: a name / label match, but only an unambiguous one (every fence is
            # called "Zaun" and every wall "Mauer": four fences got the GlobalId and the LV95 values of one of them)
            wanted = {item.id, item.label, str(item.extra.get("name") or "")} - {""}
            hits = [(key, value) for key, value in props.items()
                    if isinstance(value, dict) and (value.get("name") in wanted or value.get("tag") in wanted)]
            names = [value.get("name") for value in props.values() if isinstance(value, dict)]
            if len(hits) == 1 and names.count(hits[0][1].get("name")) == 1:
                gid, entry = hits[0]
        result = _compact_ifc(entry, gid)
        if entry is None and item.kind == "building":
            result["in_ifc"] = (
                None  # the building IFC keeps its own ids: unknown, not "missing"
            )
        return result

    def dxf_path(self) -> Path | None:
        folder = self.project / "products" / "dxf" / "export"
        found = (
            sorted(
                folder.glob("*_Site_clean.dxf"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if folder.is_dir()
            else []
        )
        if not found:
            fallback = self.project / "products" / "environment" / "outdoor.dxf"
            return fallback if fallback.is_file() else None
        return found[0]

    def dxf_to_domain(self, xy: np.ndarray) -> np.ndarray:
        array = np.asarray(xy, dtype=float)
        from samcloud.pointcloud.georeference import local_scan_origin

        if (len(array) and float(np.nanmedian(np.abs(array[:, 0]))) > 100000.0) or (
            local_scan_origin(self.project) is not None
        ):  # LV95 or the coordinates of a local scan -> scene; photo projects with a local system are drawn in it
            return array - self.offset[:2]
        return array

    def _load_lines(self) -> dict[str, Any] | None:
        from samcloud.cad_snap.lines import load_lines3d, with_class_codes

        raw = load_lines3d(self.project / "lines3d" / "lines3d.npz")
        if raw is None or not len(raw):
            return None
        from samcloud.assistant.domains.outdoor_qa import frame_of
        from samcloud.cad_snap.outdoor import lines_to_local

        coded, _reason = with_class_codes(raw, self.project)
        source, reason = lines_to_local(coded if coded is not None else raw, frame_of(self.model))
        if source is None:
            LOGGER.info("dossier: %s", reason)
            return None
        local = source.endpoints
        return {
            "endpoints": local,
            "n_views": np.asarray(source.n_views),
            "class_a": np.asarray(source.class_a),
            "class_b": np.asarray(source.class_b),
            "names": self.class_name if coded is not None else (lambda c: f"class {c}"),
        }

    def object_codes(self, item: Item) -> tuple[int, ...] | None:
        from samcloud.assistant.review_tools_outdoor import (
            BUILDING_CODES,
            LINE_CODES,
            MANHOLE_CODE,
            TREE_CODES,
        )

        if item.kind in ("building",):
            return tuple(BUILDING_CODES)
        if item.kind in LINE_CODES:
            return (LINE_CODES[item.kind],)
        if item.kind == "tree":
            return tuple(TREE_CODES)
        if item.kind == "manhole":
            return (MANHOLE_CODE,)
        if item.kind == "pavement":
            return (11, 73, 83, 71)
        return None


def adapter_for(
    project: Path | str, scope: str, kind: str, model: Any, **kwargs: Any
) -> Adapter:
    """The adapter of a review kind (``"indoor"`` / ``"outdoor"``)."""
    if str(kind) == "outdoor":
        return OutdoorAdapter(project, scope, model, **kwargs)
    kwargs.pop("canopy_candidates", None)
    return IndoorAdapter(project, scope, model, **kwargs)


__all__ = [
    "Adapter",
    "IndoorAdapter",
    "Item",
    "OutdoorAdapter",
    "adapter_for",
    "file_stamp",
    "short_hash",
]
