# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Build, cache and read the object dossiers (G14 / G15).

One dossier per element of the model (indoor plan: walls, openings, furniture, ceiling objects, rooms; outdoor site:
buildings, fences, site walls, curbs, trees, manholes, pavements) and per unmodelled point cluster, in
``<project>/reports/ai_dossiers/<scope>/<id>/``:

* ``dossier.json``: IFC attributes of the last export, the model geometry, the DXF depiction (outline match, texts),
  the element fit (deviation RMS / p90, coverage, measured size / height), the shape (straight / round / oblique /
  staircase), the overlaps with neighbours, the 3D lines near it, the photos and a compact one-line text form
  (``text``) for models with a small context window;
* ``top.png`` (top view: points, model outline, DXF linework, 3D lines), ``side.png`` (section across the object);
* ``photo_1.jpg`` .. : the best photos from different directions (visibility, angle, distance; magenta = model box).

A dossier is rebuilt only when its key changes (its own geometry, the geometry of its neighbours, the cloud, the 3D lines,
the DXF / IFC files, the photo setting).  :func:`build_dossiers` respects a time budget: photos are skipped first,
then the remaining dossiers (the read tool ``object_dossier`` builds a missing one on demand).  Size: about
0.2-0.4 MB per object.  Read only towards the model; it only writes inside the dossier folder.
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from samcloud.assistant.dossier import analysis, render, splats
from samcloud.assistant.dossier.adapters import Adapter, Item, short_hash
from samcloud.assistant.dossier.clusters import (
    cluster_item,
    public_row,
    unmodelled_clusters,
)
from samcloud.assistant.dossier.dxfsrc import load_linework

LOGGER = logging.getLogger(__name__)

DOSSIER_VERSION = 1
PHOTO_VERSION = (
    3  # bump when the photo selection changes, so cached photo dossiers are rebuilt (3: view spread)
)
DOSSIER_DIRECTORY = ("reports", "ai_dossiers")
DEFAULT_PHOTOS = 3
PHOTO_MAX_SIDE_PX = 640
PHOTO_QUALITY = 72
PHOTO_SHARE_OF_BUDGET = 0.7  # normal items stop collecting photos when this share of the time budget is used
HEARTBEAT_S = 30.0  # build_all logs its progress at most this often
MAX_NEIGHBOURS = 60
TEXT_CHARS = 320
SPLAT_SINGLE_TIMEOUT_S = 120.0
SPLAT_BATCH_SIZE = 40


def _r(value: float, digits: int = 3) -> float:
    return float(round(float(value), digits))


def dossier_root(project: Path | str, scope: str) -> Path:
    return Path(project).joinpath(*DOSSIER_DIRECTORY, str(scope))


def _safe_name(element_id: str) -> str:
    return (
        "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(element_id))[
            :80
        ]
        or "item"
    )


def dossier_dir(project: Path | str, scope: str, element_id: str) -> Path:
    return dossier_root(project, scope) / _safe_name(element_id)


def _neighbours(adapter: Adapter, item: Item, pad: float) -> list[Item]:
    x0, y0, x1, y1 = item.bounds
    found = []
    for other in adapter.items():
        if other.id == item.id or (other.kind == "room" and item.kind != "room"):
            continue
        ox0, oy0, ox1, oy1 = other.bounds
        if ox1 < x0 - pad or ox0 > x1 + pad or oy1 < y0 - pad or oy0 > y1 + pad:
            continue
        found.append(other)
        if len(found) >= MAX_NEIGHBOURS:
            break
    return found


def _small_jpeg(data: bytes) -> bytes:
    """A dossier photo at most :data:`PHOTO_MAX_SIDE_PX` wide (smaller files; the review tools send 768 px)."""
    try:
        import cv2

        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return data
        height, width = image.shape[:2]
        scale = min(1.0, PHOTO_MAX_SIDE_PX / float(max(height, width)))
        if scale < 1.0:
            image = cv2.resize(
                image,
                (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        ok, encoded = cv2.imencode(
            ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), PHOTO_QUALITY]
        )
        return bytes(encoded) if ok and len(encoded) < len(data) else data
    except Exception:  # noqa: BLE001 - keep the original
        return data


def _encode_splat(rgb: np.ndarray) -> bytes:
    """Resize an RGB splat image to :data:`PHOTO_MAX_SIDE_PX` and encode it as JPEG."""
    import cv2

    height, width = rgb.shape[:2]
    scale = min(1.0, PHOTO_MAX_SIDE_PX / float(max(height, width)))
    bgr = rgb[..., ::-1]
    if scale < 1.0:
        bgr = cv2.resize(
            bgr,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, encoded = cv2.imencode(
        ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), PHOTO_QUALITY]
    )
    return encoded.tobytes() if ok else b""


def _without_photos(data: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a cached photo dossier without photos or splats for requests with photos off."""
    stripped = {
        key: value
        for key, value in data.items()
        if key not in ("splats", "splat_pending", "splat_deferred", "nearest_views", "facade_note", "photo_coverage")
    }
    stripped["photos"] = []
    stripped["photo_note"] = (
        "photos not collected for this dossier (time budget or photos off): ask best_photos"
    )
    stripped["images"] = [
        name for name in (data.get("images") or []) if not str(name).startswith(("photo_", "splat_"))
    ]
    stripped["text"] = text_form(stripped)
    return stripped


def _model_block(adapter: Adapter, item: Item) -> dict[str, Any]:
    polygon = item.polygon()
    block: dict[str, Any] = {
        "centre": adapter.out_xy(np.asarray(polygon.centroid.coords[0]))
    }
    main = item.main_axis
    if main is not None:
        p0, u, length = main
        rect = polygon.minimum_rotated_rectangle
        coords = (
            np.asarray(rect.exterior.coords, float)[:4]
            if rect.geom_type == "Polygon"
            else None
        )
        if coords is not None and len(coords) == 4:
            sides = sorted(
                (
                    float(np.linalg.norm(coords[1] - coords[0])),
                    float(np.linalg.norm(coords[2] - coords[1])),
                ),
                reverse=True,
            )
            block["size_m"] = [_r(sides[0], 2), _r(sides[1], 2)]
        block["direction_deg"] = _r(math.degrees(math.atan2(u[1], u[0])) % 180.0, 1)
    if item.z is not None:
        block["z"] = [adapter.out_z(item.z[0]), adapter.out_z(item.z[1])]
        block["height_m"] = _r(item.z[1] - item.z[0], 2)
    if item.thickness:
        block["thickness_m"] = _r(item.thickness)
    if item.axis is not None and len(item.axis) >= 2:
        axis = np.asarray(item.axis, float)
        if len(axis) > 6:
            axis = axis[np.linspace(0, len(axis) - 1, 6).astype(int)]
        block["axis"] = [adapter.out_xy(p) for p in axis]
    block["area_m2"] = _r(polygon.area, 2)
    for key in ("wall_kind", "host_wall", "shape_source", "name_en", "name"):
        if item.extra.get(key):
            block[key] = item.extra[key]
    return block


def problems_of(dossier: dict[str, Any]) -> list[str]:
    """Short findings of a dossier, most important first (what the model should look at)."""
    found: list[str] = [
        f"quality check {text}" for text in (dossier.get("quality") or [])[:2]
    ]
    fit = dossier.get("fit") or {}
    for reason in (fit.get("reasons") or [])[:3]:
        found.append(str(reason))
    for row in dossier.get("overlaps") or []:
        if row.get("share", 0) >= 0.2:
            found.append(f"overlaps {row['id']} ({row['type']}) by {row['share']:.0%}")
    shape = dossier.get("shape") or {}
    if shape.get("shape") in ("round", "oblique"):
        radius = shape.get("radius_m") or shape.get("points_radius_m")
        extra = (
            f" r={radius} m"
            if shape["shape"] == "round" and radius
            else f" {shape.get('off_grid_deg')} deg off the grid"
        )
        found.append(f"shape {shape['shape']}{extra}")
    if shape.get("note"):
        found.append(str(shape["note"]))
    dxf = dossier.get("dxf") or {}
    ifc = dossier.get("ifc") or {}
    if dossier.get("kind") != "cluster":
        if (
            dxf.get("available")
            and dxf.get("outline_match") is not None
            and dxf["outline_match"] < 0.6
        ):
            found.append(
                f"DXF follows only {dxf['outline_match']:.0%} of the model outline (DXF != model)"
            )
        if (
            ifc
            and ifc.get("in_ifc") is False
            and dossier.get("kind") not in ("ceiling_object",)
        ):
            found.append("not in the last IFC export")
    lines = dossier.get("lines") or {}
    offsets = [
        row.get("offset_from_nearer_face_m")
        for row in lines.get("lines") or []
        if row.get("offset_from_nearer_face_m") is not None
        and row.get("orientation") == "horizontal"
    ]
    off = [value for value in offsets if 0.05 <= abs(value) <= 0.6]
    if off and dossier.get("kind") == "wall":
        found.append(
            f"parallel 3D lines {', '.join(f'{v:+.2f}' for v in off[:3])} m from the nearer face"
        )
    if dossier.get("kind") == "cluster":
        cluster = dossier.get("cluster") or {}
        if cluster.get("warning"):
            found.append(str(cluster["warning"]))
        found.append(
            str(cluster.get("note") or "unmodelled points: model them or say why not")
        )
    if dossier.get("kind") == "canopy_candidate":
        candidate = dossier.get("candidate") or {}
        found.append(
            str(
                candidate.get("note")
                or "unproven canopy candidate: confirm with set_roof_part or reject it"
            )
        )
    return found[:7]


def auto_splat_dossier(dossier: dict[str, Any], has_ifc_props: bool = True) -> bool:
    """Automatic splats only for openings and objects with a finding or doubt in their dossier."""
    if dossier.get("kind") == "opening":
        return True
    if dossier.get("kind") in ("cluster", "canopy_candidate"):
        return False
    if dossier.get("quality") or (dossier.get("fit") or {}).get("doubtful"):
        return True
    problems = list(dossier.get("problems") or [])
    if not has_ifc_props:
        problems = [text for text in problems if text != "not in the last IFC export"]
    return bool(problems)


def text_form(dossier: dict[str, Any]) -> str:
    """The compact one-line form of a dossier for a model with a small context window (about 60-110 tokens)."""
    model = dossier.get("model") or {}
    parts = [f"{dossier.get('id')} {dossier.get('type')}"]
    if dossier.get("label") and dossier.get("label") != dossier.get("id"):
        parts[0] += f" '{dossier['label']}'"
    size = model.get("size_m")
    if size:
        parts.append(
            f"{size[0]}x{size[1]} m"
            + (f" h{model['height_m']}" if model.get("height_m") is not None else "")
        )
    fit = dossier.get("fit") or {}
    fit_bits = []
    for key, name in (
        ("rms_m", "rms"),
        ("p90_m", "p90"),
        ("coverage", "cov"),
        ("inside_share", "in"),
        ("wall_p90_m", "wall p90"),
        ("roof_p90_m", "roof p90"),
    ):
        if fit.get(key) is not None:
            fit_bits.append(f"{name} {fit[key]}")
    if fit.get("face_offset_a_b_m"):
        fit_bits.append(f"face off a/b {fit['face_offset_a_b_m']}")
    if fit.get("measured_size_m"):
        fit_bits.append(f"measured {fit['measured_size_m']}")
    if fit_bits:
        parts.append("fit " + ", ".join(fit_bits))
    shape = dossier.get("shape") or {}
    if shape.get("shape"):
        parts.append(
            f"shape {shape['shape']}"
            + (f" r{shape['radius_m']}" if shape.get("radius_m") else "")
            + (f" iou {shape['iou']}" if shape.get("iou") is not None else "")
        )
    dxf = dossier.get("dxf") or {}
    if dxf.get("outline_match") is not None:
        parts.append(f"dxf {dxf['outline_match']}")
    lines = dossier.get("lines") or {}
    if lines.get("count"):
        parts.append(
            f"3D lines {lines['count']}"
            + (f" ({lines.get('parallel', 0)} parallel)" if "parallel" in lines else "")
        )
    photos = dossier.get("photos") or []
    parts.append(f"photos {len(photos)}")
    facade_note = dossier.get("facade_note")
    if facade_note:
        parts.append(str(facade_note)[:80])
    problems = dossier.get("problems") or []
    text = " | ".join(parts)
    if problems:
        text += " | ! " + "; ".join(problems[:3])
    return text if len(text) <= TEXT_CHARS else text[: TEXT_CHARS - 1] + "…"


class DossierBuilder:
    """Builds the dossiers of one model (an adapter) into the project's dossier folder."""

    def __init__(
        self,
        adapter: Adapter,
        *,
        photos: bool = True,
        max_photos: int = DEFAULT_PHOTOS,
        log: Callable[[str], None] | None = None,
        quality: dict[str, list[str]] | None = None,
    ) -> None:
        self.adapter = adapter
        self.quality = dict(
            quality or {}
        )  # {element id: findings of the failing quality checks that name it}
        self.root = dossier_root(adapter.project, adapter.scope)
        self.photos = bool(photos)
        self.max_photos = max(0, int(max_photos))
        self.log = log or (lambda _text: None)
        self._reference: float | None | bool = False
        self._linework: Any = False
        self._batch_splat: Any = False
        self._splat_failed = False
        self._splat_retries = 0
        self._splat_warned = False
        self.stats = {
            "built": 0,
            "cached": 0,
            "photos": 0,
            "skipped_photos": 0,
            "seconds": 0.0,
            "bytes": 0,
        }

    @property
    def reference_deg(self) -> float | None:
        if self._reference is False:
            self._reference = analysis.dominant_angle(self.adapter.items())
        return self._reference  # type: ignore[return-value]

    @property
    def linework(self) -> Any:
        if self._linework is False:
            linework = load_linework(self.adapter.dxf_path())
            self._linework = (
                linework.mapped(self.adapter.dxf_to_domain)
                if linework is not None
                else None
            )
        return self._linework

    def _splat_stamp(self) -> Any:
        if self.adapter.kind != "indoor" or not self.max_photos:
            return None
        if self._batch_splat is not False:
            return self._batch_splat
        return self._safe(lambda: splats.stamp(self.adapter.project), None)

    def key(self, item: Item, photos: bool) -> str:
        pad = self.adapter.margin_m
        neighbours = sorted(
            other.signature for other in _neighbours(self.adapter, item, pad)
        )
        parts: list[Any] = [
            DOSSIER_VERSION,
            self.adapter.stamp(),
            item.signature,
            neighbours,
            photos,
            self.max_photos,
            self.quality.get(item.id) or [],
        ]
        if photos:  # a dossier without photos keeps its old key; photo dossiers are rebuilt after an algorithm change
            from samcloud.assistant.visual import privacy_masks

            parts.insert(0, PHOTO_VERSION)
            parts.insert(0, privacy_masks.PRIVACY_VERSION)
            if stamp := self._splat_stamp():
                parts.append(("splat", 1, stamp))
        return short_hash(parts)

    def cached(
        self, item: Item, *, photos: bool | None = None
    ) -> dict[str, Any] | None:
        folder = self.root / _safe_name(item.id)
        path = folder / "dossier.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        wanted = self.photos if photos is None else photos
        matched_wanted = data.get("key") == self.key(item, wanted)
        if not matched_wanted and (wanted or data.get("key") != self.key(item, True)):
            return None
        if wanted and not data.get("photos"):
            # the photos were withheld because their privacy masks were missing: retry once the masks exist
            from samcloud.assistant.visual.privacy_masks import WITHHELD_NOTE

            if str(data.get("photo_note") or "") == WITHHELD_NOTE:
                return None
        result = data if matched_wanted else _without_photos(data)
        if any(not (folder / name).is_file() for name in result.get("images") or []):
            return None
        return result

    def _wants_splat(self, item: Item, dossier: dict[str, Any], *, auto_only: bool = False) -> bool:
        if auto_only:
            return auto_splat_dossier(dossier, bool(self.adapter.props())) or bool(item.extra.get("doubtful"))
        return bool(
            item.kind in ("opening", "furniture", "ceiling_object")
            or dossier.get("quality")
            or (dossier.get("fit") or {}).get("doubtful")
            or item.extra.get("doubtful")
        )

    def build(
        self, item: Item, *, photos: bool | None = None, force: bool = False,
        pending: list[tuple[Item, dict[str, Any]]] | None = None,
        auto_splat: bool = False,
    ) -> dict[str, Any]:
        """The dossier of one item (from the cache when its key is unchanged)."""
        use_photos = self.photos and photos is not False
        if not force:
            hit = self.cached(item, photos=use_photos)
            if hit is not None:
                self.stats["cached"] += 1
                if use_photos and hit.get("splat_pending"):
                    self._queue_splat(item, hit, pending, was_pending=True)
                elif (
                    use_photos
                    and not auto_splat
                    and hit.get("splat_deferred")
                    and self._splat_retries < 1
                    and self._splat_stamp()
                ):
                    hit.pop("splat_deferred", None)
                    hit["splat_pending"] = True
                    self._queue_splat(item, hit, pending, was_pending=False)
                return hit
        started = time.monotonic()
        adapter = self.adapter
        folder = self.root / _safe_name(item.id)
        folder.mkdir(parents=True, exist_ok=True)
        dossier: dict[str, Any] = {
            "version": DOSSIER_VERSION,
            "key": self.key(item, use_photos),
            "id": item.id,
            "kind": item.kind,
            "type": item.type,
            "label": item.label,
            "scope": adapter.scope,
            "domain": adapter.kind,
            "frame": (
                "plan metres, z above the storey floor"
                if adapter.kind == "indoor"
                else "LV95 e / n metres, LN02 heights"
            ),
            "model": _model_block(adapter, item),
        }
        if item.kind == "cluster":
            dossier["cluster"] = public_row(item.extra)
        elif item.kind == "canopy_candidate":
            dossier["candidate"] = public_row(item.extra)
            dossier["ifc"] = {"in_ifc": False}
            dossier["fit"] = {}
        else:
            dossier["ifc"] = self._safe(lambda: adapter.ifc(item), {})
            dossier["fit"] = self._safe(lambda: _compact(adapter.fit(item)), {})
        dossier["dxf"] = self._safe(
            lambda: analysis.dxf_summary(adapter, item, self.linework), {}
        )
        dossier["shape"] = self._safe(
            lambda: analysis.shape_of(adapter, item, self.reference_deg), {}
        )
        neighbours = _neighbours(adapter, item, adapter.margin_m)
        dossier["overlaps"] = self._safe(
            lambda: analysis.overlaps(item, neighbours), []
        )
        dossier["lines"] = self._safe(lambda: analysis.lines_near(adapter, item), {})
        if self.quality.get(item.id):
            dossier["quality"] = list(self.quality[item.id])[:6]
        images: list[str] = []
        title = f"{item.id} {item.type}" + (
            f" '{item.label}'" if item.label and item.label != item.id else ""
        )
        top = self._safe(
            lambda: render.top_view(adapter, item, neighbours, self.linework, title),
            None,
        )
        if top:
            (folder / "top.png").write_bytes(top)
            images.append("top.png")
        side = self._safe(
            lambda: render.section_view(adapter, item, f"{item.id}: section across"),
            None,
        )
        if side:
            (folder / "side.png").write_bytes(side)
            images.append("side.png")
        dossier["photos"] = []
        if use_photos and self.max_photos > 0:
            found = self._safe(lambda: adapter.photos(item, self.max_photos), {}) or {}
            for number, (data, view) in enumerate(
                zip(found.get("images") or [], found.get("views") or []), start=1
            ):
                name = f"photo_{number}.jpg"
                (folder / name).write_bytes(_small_jpeg(data))
                images.append(name)
                dossier["photos"].append({"file": name, **view})
            self.stats["photos"] += len(dossier["photos"])
            note = found.get("reason")
            if note:
                dossier["photo_note"] = note
            if found.get("nearest_views"):
                dossier["nearest_views"] = found["nearest_views"]
            if found.get("facade_note"):
                dossier["facade_note"] = found["facade_note"]
            if found.get("coverage"):  # Azimuth sectors / distance classes the photos cover
                dossier["photo_coverage"] = found["coverage"]
        else:
            dossier["photo_note"] = (
                "photos not collected for this dossier (time budget or photos off): ask best_photos"
            )
            self.stats["skipped_photos"] += 1
        for stale in folder.glob(
            "photo_*.jpg"
        ):  # photos of an earlier build with more pictures
            if stale.name not in images:
                try:
                    stale.unlink()
                except OSError:
                    pass
        dossier["images"] = images
        dossier["problems"] = problems_of(dossier)
        dossier["text"] = text_form(dossier)
        if use_photos and self._splat_retries < 1 and self._splat_stamp():
            if self._wants_splat(item, dossier, auto_only=auto_splat):
                dossier["splat_pending"] = True
                self._queue_splat(item, dossier, pending, was_pending=False)
            elif auto_splat and self._wants_splat(item, dossier, auto_only=False):
                dossier["splat_deferred"] = True
        dossier["built_s"] = _r(time.monotonic() - started, 2)
        payload = json.dumps(
            dossier, ensure_ascii=False, indent=1, default=_json_default
        )
        (folder / "dossier.json").write_text(payload, encoding="utf-8")
        size = len(payload.encode("utf-8")) + sum(
            (folder / name).stat().st_size
            for name in images
            if (folder / name).is_file()
        )
        self.stats["built"] += 1
        self.stats["bytes"] += size
        return dossier

    def _queue_splat(self, item: Item, dossier: dict[str, Any], pending: list[Any] | None, *,
                     was_pending: bool = False) -> None:
        if self._splat_retries >= 1:
            if was_pending or "splat_pending" in dossier:
                self._clear_splat_pending(item, dossier)
            return
        if pending is None:
            self._add_splats([(item, dossier, was_pending)], time.monotonic() + SPLAT_SINGLE_TIMEOUT_S)
        else:
            pending.append((item, dossier, was_pending))

    def _clear_splat_pending(self, item: Item, dossier: dict[str, Any]) -> None:
        if dossier.pop("splat_pending", None) is None:
            return
        folder = self.root / _safe_name(item.id)
        try:
            (folder / "dossier.json").write_text(
                json.dumps(dossier, ensure_ascii=False, indent=1, default=_json_default),
                encoding="utf-8",
            )
        except OSError as error:
            LOGGER.info("dossier splat_pending cleanup failed for %s (%s)", item.id, type(error).__name__)

    def _warn_splat_once(self) -> None:
        if not self._splat_warned:
            self._splat_warned = True
            LOGGER.warning("splat rendering failed or timed out after retry; skipping further splat retries")

    def _add_splats(self, pending: list[Any], deadline: float | None) -> None:
        if not pending:
            return
        entries = [(row[0], row[1], bool(row[2])) if len(row) == 3 else (row[0], row[1], False) for row in pending]
        if self._splat_retries >= 1:
            for item, dossier, was_pending in entries:
                if was_pending or "splat_pending" in dossier:
                    self._clear_splat_pending(item, dossier)
            return
        if self._splat_failed or any(was_pending for _, _, was_pending in entries):
            self._splat_retries += 1

        drawn = self._safe(
            lambda: splats.draw(self.adapter, [item for item, _, _ in entries], deadline, _encode_splat),
            {},
            level=logging.WARNING,
        )
        failed_any = False
        for item, dossier, was_pending in entries:
            if item.id not in drawn:
                failed_any = True
                if was_pending or self._splat_retries >= 1:
                    self._clear_splat_pending(item, dossier)
                    self._warn_splat_once()
                continue
            folder = self.root / _safe_name(item.id)
            for label, data in drawn[item.id].items():
                if not data:
                    continue
                name = f"splat_{label}.jpg"
                (folder / name).write_bytes(data)
                if name not in dossier["images"]:
                    dossier["images"].append(name)
                splat_entries = dossier.setdefault("splats", [])
                if not any(entry.get("file") == name for entry in splat_entries):
                    splat_entries.append({"file": name, "view": label})
                self.stats["bytes"] += len(data)
            dossier.pop("splat_pending", None)
            (folder / "dossier.json").write_text(json.dumps(dossier, ensure_ascii=False, indent=1, default=_json_default),
                                                 encoding="utf-8")
        if failed_any:
            self._splat_failed = True

    @staticmethod
    def _safe(function: Callable[[], Any], default: Any, *, level: int = logging.INFO) -> Any:
        try:
            return function()
        except Exception as error:  # noqa: BLE001 - one failed part never stops the dossier
            LOGGER.log(level, "dossier part failed (%s: %s)", type(error).__name__, error)
            return default

    def _photos_allowed(self, item: Item, elapsed: float, budget: float | None) -> bool:
        """Whether this item still gets photos within the time budget.  Normal items stop at
        :data:`PHOTO_SHARE_OF_BUDGET`; the photo-carrying elements (:meth:`Adapter.photo_priority`: buildings,
        rooms and walls) are built first and may use the remaining reserve up to the whole budget."""
        if not self.photos:
            return False
        if budget is None:
            return True
        limit = (
            budget
            if self.adapter.photo_priority(item)
            else PHOTO_SHARE_OF_BUDGET * budget
        )
        return elapsed < limit

    def build_all(
        self,
        *,
        ids: list[str] | None = None,
        deadline: float | None = None,
        clusters: bool = True,
        max_items: int | None = None,
        review: bool = False,
    ) -> dict[str, Any]:
        """Dossiers of every item (or of ``ids``) and of the unmodelled clusters, within ``deadline``
        (time.monotonic()); writes ``index.json``.  Returns {"dossiers": {id: dossier}, "clusters": rows, "stats"}."""
        started = time.monotonic()
        budget = None if deadline is None else max(1.0, deadline - started)
        items = [item for item in self.adapter.items() if ids is None or item.id in ids]
        # photo-carrying elements (buildings / rooms and walls) first: the later photo cut must not starve them
        items = sorted(items, key=lambda item: not self.adapter.photo_priority(item))
        if max_items is not None:
            items = items[: int(max_items)]
        rows = unmodelled_clusters(self.adapter) if clusters else []
        cluster_items = [cluster_item(self.adapter, row) for row in rows]
        dossiers: dict[str, Any] = {}
        missing: list[str] = []
        queue = [*items, *cluster_items]
        pending: list[tuple[Item, dict[str, Any]]] = []
        if (
            self.photos
            and self.adapter.kind == "indoor"
            and self.max_photos
            and (deadline is None or time.monotonic() < deadline)
        ):
            self._batch_splat = self._splat_stamp()
        beat = started
        for number, item in enumerate(queue, start=1):
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                missing.append(item.id)
                continue
            if now - beat >= HEARTBEAT_S:  # a progress line: liveness signal for the review's hang guard
                beat = now
                self.log(f"dossiers: {number - 1}/{len(queue)} done, {now - started:.0f} s")
            photos = self._photos_allowed(item, now - started, budget)
            dossiers[item.id] = self.build(item, photos=photos, pending=pending, auto_splat=review)
        self._batch_splat = False
        for start in range(0, len(pending), SPLAT_BATCH_SIZE):
            if deadline is not None and time.monotonic() >= deadline:
                break
            self._add_splats(pending[start : start + SPLAT_BATCH_SIZE], deadline)
        self.stats["seconds"] = _r(time.monotonic() - started, 1)
        self.stats["missing"] = len(missing)
        index = {
            "version": DOSSIER_VERSION,
            "scope": self.adapter.scope,
            "domain": self.adapter.kind,
            "items": {
                key: {
                    "kind": value.get("kind"),
                    "type": value.get("type"),
                    "text": value.get("text"),
                    "problems": len(value.get("problems") or []),
                }
                for key, value in dossiers.items()
            },
            "clusters": [public_row(row) for row in rows],
            "missing": missing,
            "stats": dict(self.stats),
        }
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            (self.root / "index.json").write_text(
                json.dumps(index, ensure_ascii=False, indent=1, default=_json_default),
                encoding="utf-8",
            )
        except OSError as error:
            LOGGER.info("dossier index not written (%s)", error)
        self.log(
            f"dossiers: {self.stats['built']} built, {self.stats['cached']} cached, {len(rows)} unmodelled clusters, "
            f"{self.stats['photos']} photos, {self.stats['bytes'] / 1e6:.1f} MB, {self.stats['seconds']:.0f} s"
            + (f", {len(missing)} left for later (time budget)" if missing else "")
        )
        return {"dossiers": dossiers, "clusters": rows, "stats": dict(self.stats)}


def _compact(value: Any) -> Any:
    from samcloud.assistant.tools import compact

    return compact(value, digits=3, max_list=8)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def quality_findings(card: Any) -> dict[str, list[str]]:
    """{element id: short findings} from the failing checks of a quality scorecard: the per-finding texts of
    ``metrics.findings`` ({ids, kind, text}) where a check has them, else the check line itself."""
    result: dict[str, list[str]] = {}
    try:
        checks = list(card.failing()) if card is not None else []
    except Exception:  # noqa: BLE001 - no scorecard
        return result
    for check in checks:
        check_id = str(getattr(check, "id", ""))
        findings = (
            (getattr(check, "metrics", None) or {}).get("findings")
            if isinstance(getattr(check, "metrics", None), dict)
            else None
        )
        named: set[str] = set()
        for finding in findings or []:
            if not isinstance(finding, dict):
                continue
            ids = finding.get("ids") or []
            ids = [ids] if isinstance(ids, str) else list(ids)
            text = str(finding.get("text") or finding.get("kind") or "")[:160]
            for element_id in ids:
                result.setdefault(str(element_id), []).append(f"{check_id}: {text}")
                named.add(str(element_id))
        for element_id in getattr(check, "element_ids", None) or []:
            if str(element_id) not in named:
                result.setdefault(str(element_id), []).append(
                    f"{check_id}: {str(getattr(check, 'details', ''))[:120]}"
                )
    return result


def load_dossier(
    project: Path | str, scope: str, element_id: str
) -> dict[str, Any] | None:
    """The stored dossier.json of an element / cluster (no key check), None when there is none."""
    path = dossier_dir(project, scope, element_id) / "dossier.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


__all__ = [
    "DOSSIER_DIRECTORY",
    "DossierBuilder",
    "auto_splat_dossier",
    "dossier_dir",
    "dossier_root",
    "load_dossier",
    "problems_of",
    "text_form",
]
