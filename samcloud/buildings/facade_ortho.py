# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Rectified facade orthophotos (``facade_ortho``): an orthographic view onto every LoD2 facade plane.

For each facade surface of a building (:func:`samcloud.buildings.facades.facade_surfaces`) a (u, z) raster of
``pixel_m`` (default 2 cm) on the wall is coloured from the registered photos that see it:

* the candidate photos are ranked like the SAM facade detector (:class:`samcloud.buildings.facade_photos.FacadePhotoDetector`:
  front-facing, close enough, mostly unoccluded);
* every facade pixel is projected into each photo; the COLMAP stereo depth map removes pixels hidden behind a nearer
  surface (trees, canopies, other buildings);
* each photo gets a per-pixel score ``cos(view angle)^2 * resolution`` (frontal and close wins); the blend weight is
  ``(score / best score)^sharpness`` faded out towards the edge of the photo's footprint (``feather_px``), so the best
  view dominates every pixel without seams;
* privacy: before sampling, persons / faces / screens of every photo are pixelated with the existing privacy masks
  (:mod:`samcloud.assistant.visual.privacy_masks`).  Fail-closed: a photo without a valid mask is left out of the
  stored image; a facade without any masked photo gets no image.

The images are written to ``products/environment/facades/<building>_facade-<index>.png`` (RGBA, alpha = seen) with a
JSON next to them that holds the image -> facade -> local -> LV95 transform, the views and their pixel shares.
:func:`write_overview` writes an ``index.html`` with all facades (and the detected openings when given).

The rasters are returned (:class:`FacadeOrtho`) for the window / door detection on the facade ortho
(:mod:`samcloud.buildings.facade_windows`).
"""

from __future__ import annotations

import html
import json
import logging
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.buildings.facade_photos import FacadePhotoDetector, facade_grid, facade_world

LOGGER = logging.getLogger(__name__)

ORTHO_VERSION = 1

DEFAULT_ORTHO: dict[str, Any] = {
    "enabled": True,
    "pixel_m": 0.02,             # facade ortho cell (coarser for very long / high facades, see max_image_px)
    "max_image_px": 4096,        # longest side of a facade ortho
    "min_facade_m": 2.0,         # shorter facade surfaces get no ortho ...
    "min_facade_height_m": 1.5,  # ... nor lower ones (fascia, parapet faces)
    "max_views": 6,              # photos blended per facade (best ranked)
    "max_view_angle_deg": 70.0,  # facade normal vs. direction to the camera
    "min_visible_share": 0.3,    # share of the facade (0.5 m probe grid) a photo must see unoccluded
    "min_pixels_per_m": 20.0,    # photo resolution on the facade
    "occlusion_m": 0.4,          # a depth-map surface this much in front of the facade occludes it
    "sharpness": 4.0,            # blend exponent: higher = closer to "best view only"
    "feather_px": 12,            # a photo's weight fades to zero over this many pixels at the edge of its footprint
    "resolution_cap_px_per_m": 400.0,  # resolution above this no longer counts (all photos are sharp enough)
    "privacy": True,             # pixelate persons / screens with the privacy masks (fail-closed)
    "write": True,               # write PNG + JSON (False: rasters only, e.g. for the window detection)
}


def ortho_settings(value: Mapping[str, Any] | None) -> dict[str, Any]:
    """``facade_ortho`` completed with defaults (unknown keys are kept for the sub-sections, e.g. ``windows``)."""
    result = dict(DEFAULT_ORTHO)
    for key, item in (value or {}).items():
        default = DEFAULT_ORTHO.get(key)
        if isinstance(default, bool):
            result[key] = bool(item)
        elif isinstance(default, int):
            result[key] = int(item)
        elif isinstance(default, float):
            result[key] = float(item)
        else:
            result[key] = item
    return result


@dataclass
class FacadeOrtho:
    """One rectified facade: RGB raster (rows top-down), seen mask, per-pixel view count and the facade frame."""

    building_id: int
    facade_index: int
    cell: float
    z_max: float
    z_min: float
    length: float
    origin_xy: np.ndarray
    direction_xy: np.ndarray
    normal_xy: np.ndarray
    rgb: np.ndarray
    valid: np.ndarray
    views: np.ndarray
    inside: np.ndarray
    view_names: list[str] = field(default_factory=list)
    view_shares: list[float] = field(default_factory=list)
    privacy: str = ""
    png: Path | None = None
    json_path: Path | None = None
    surface: Any = None

    @property
    def name(self) -> str:
        return f"building-{self.building_id}_facade-{self.facade_index}"

    @property
    def mirrored(self) -> bool:
        """True when u runs right-to-left for a viewer outside the facade: the stored image is flipped so that it reads
        like the facade seen from outside (the raster here and all facade coordinates keep the surface frame)."""
        d, n = np.asarray(self.direction_xy, float), np.asarray(self.normal_xy, float)
        return bool(d[0] * -n[1] + d[1] * n[0] < 0.0)

    def image_x(self, col: np.ndarray | float) -> np.ndarray:
        """Column in the stored (outside view) image of a raster column (pixel-corner coordinates)."""
        col = np.asarray(col, dtype=float)
        return self.rgb.shape[1] - col if self.mirrored else col

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.rgb.shape[0]), int(self.rgb.shape[1])

    def pixel_to_facade(self, col: np.ndarray | float, row: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """Facade (u, z) of pixel-corner coordinates (col, row)."""
        return np.asarray(col, dtype=float) * self.cell, self.z_max - np.asarray(row, dtype=float) * self.cell

    def facade_to_pixel(self, u: np.ndarray | float, z: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """Pixel-corner coordinates (col, row) of facade (u, z)."""
        return np.asarray(u, dtype=float) / self.cell, (self.z_max - np.asarray(z, dtype=float)) / self.cell

    def transform_record(self, frame=None) -> dict[str, Any]:
        """The JSON description of the image -> facade -> local -> LV95 transform."""
        o, d = np.asarray(self.origin_xy, float), np.asarray(self.direction_xy, float)
        d = d / max(float(np.linalg.norm(d)), 1e-12)
        c = float(self.cell)
        width = int(self.rgb.shape[1])
        # u of a stored-image column x: u = c * x (or c * (width - x) when the image is flipped to the outside view)
        su, u0 = (-c, c * width) if self.mirrored else (c, 0.0)
        record: dict[str, Any] = {
            "version": ORTHO_VERSION,
            "building": f"building-{self.building_id}", "building_id": int(self.building_id), "facade_index": int(self.facade_index),
            "image": self.png.name if self.png is not None else None,
            "pixel_m": round(c, 6), "width_px": int(self.rgb.shape[1]), "height_px": int(self.rgb.shape[0]),
            "facade": {"origin_xy": [float(v) for v in o], "direction_xy": [float(v) for v in d],
                       "normal_xy": [float(v) for v in np.asarray(self.normal_xy, float)], "length_m": round(float(self.length), 4),
                       "z_min": round(float(self.z_min), 4), "z_max": round(float(self.z_max), 4)},
            # pixel-corner coordinates (x = column, y = row of the stored image); the centre of pixel (i, j) is (i + 0.5, j + 0.5).
            # The image shows the facade as seen from outside (``mirrored``: u runs right-to-left in it).
            "mirrored": self.mirrored,
            "image_to_facade": {"u": "u = pixel_m * (width_px - x)" if self.mirrored else "u = pixel_m * x", "z": "z = z_max - pixel_m * y",
                                "affine": [[su, 0.0, u0], [0.0, -c, round(float(self.z_max), 6)]]},
            "facade_to_local": "x, y = origin_xy + u * direction_xy; z = z",
            "image_to_local": [[float(d[0] * su), 0.0, float(o[0] + d[0] * u0)], [float(d[1] * su), 0.0, float(o[1] + d[1] * u0)],
                               [0.0, -c, float(self.z_max)]],
            "views": [{"name": name, "pixel_share": round(float(share), 4)} for name, share in zip(self.view_names, self.view_shares)],
            "coverage": round(float(self.valid[self.inside].mean()) if self.inside.any() else 0.0, 4),
            "privacy": self.privacy,
        }
        if getattr(frame, "origin_lv95", None) is not None and getattr(frame, "epsg", 2056) is not None:
            record["local_to_lv95_offset"] = [float(v) for v in frame.origin_lv95]
            record["epsg"] = int(getattr(frame, "epsg", 2056) or 2056)
        return record


# ------------------------------------------------------------------------------------------------------- blending
def blend_views(colours: list[np.ndarray], scores: list[np.ndarray], masks: list[np.ndarray], *, sharpness: float = 4.0,
                feather_px: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Blend per-view colour rasters (H, W, 3) with per-pixel scores and visibility masks.

    Returns ``(rgb uint8, valid, view count, best view index (-1 none))``.  The weight of a view is
    ``(score / best score)^sharpness`` times a feather ramp towards the edge of its footprint; a pixel seen by any view
    is valid (its best view alone when all ramps are zero there).
    """
    import cv2

    if not colours:
        raise ValueError("no views to blend")
    height, width = masks[0].shape
    stack = np.stack([np.where(m, np.maximum(s, 0.0), 0.0) for s, m in zip(scores, masks)]).astype(np.float32)
    best = stack.max(axis=0)
    seen = best > 0
    best_index = np.where(seen, np.argmax(stack, axis=0), -1).astype(np.int16)
    numerator = np.zeros((height, width, 3), dtype=np.float64)
    denominator = np.zeros((height, width), dtype=np.float64)
    for index, (colour, mask) in enumerate(zip(colours, masks)):
        if not mask.any():
            continue
        relative = np.where(seen, stack[index] / np.maximum(best, 1e-12), 0.0)
        weight = np.power(relative, float(sharpness))
        if feather_px > 0:
            distance = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
            weight = weight * np.clip(distance / float(feather_px), 0.0, 1.0)
        weight = np.where(mask, weight, 0.0)
        numerator += np.asarray(colour, dtype=np.float64) * weight[..., None]
        denominator += weight
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    blended = denominator > 1e-9
    rgb[blended] = np.clip(np.rint(numerator[blended] / denominator[blended][:, None]), 0, 255).astype(np.uint8)
    # pixels whose views all fade out (footprint edges) take their best view unblended
    rest = seen & ~blended
    if rest.any():
        rows, cols = np.nonzero(rest)
        picked = np.stack(colours)[best_index[rows, cols], rows, cols]
        rgb[rows, cols] = picked
    count = np.sum(np.stack(masks), axis=0).astype(np.uint8)
    return rgb, seen, count, best_index


# ------------------------------------------------------------------------------------------------------- the builder
class FacadeOrthoBuilder:
    """Facade orthophotos of all buildings of a run; view ranking, projection and depth check of
    :class:`~samcloud.buildings.facade_photos.FacadePhotoDetector` (no SAM model is loaded here)."""

    def __init__(self, project: Path | str, frame, config: Mapping[str, Any] | None, *, out_dir: Path | str | None = None,
                 views: list | None = None, transform: Callable[[np.ndarray], np.ndarray] | None = None,
                 privacy: Callable[[Any, np.ndarray], np.ndarray | None] | None = None):
        self.project = Path(project)
        self.frame = frame
        self.settings = ortho_settings(config)
        cfg = self.settings
        photo_cfg = {key: cfg[key] for key in ("max_views", "max_view_angle_deg", "min_visible_share", "min_pixels_per_m", "occlusion_m",
                                               "min_facade_m", "min_facade_height_m")}
        self.detector = FacadePhotoDetector(self.project, frame, photo_cfg, labeler_factory=lambda: None, views=views, transform=transform)
        self.out_dir = Path(out_dir) if out_dir is not None else self.project / "products" / "environment" / "facades"
        self._privacy = privacy
        self.report: dict[str, Any] = {"facades": 0, "built": 0, "written": 0, "skipped": {}, "views_without_privacy_mask": 0,
                                       "pixel_m": float(cfg["pixel_m"])}
        self._privacy_cache: dict[str, np.ndarray | None] = {}
        self.written: list[FacadeOrtho] = []

    def _skip(self, reason: str) -> None:
        self.report["skipped"][reason] = int(self.report["skipped"].get(reason, 0)) + 1

    def _clean_image(self, view) -> np.ndarray | None:
        """The photo with persons / screens pixelated (``None`` = no valid privacy mask: not used, fail-closed)."""
        key = str(view.name)
        if key in self._privacy_cache:
            return self._privacy_cache[key]
        image = self.detector._image(view)  # noqa: SLF001 - shared photo cache of the detector
        clean = None
        if image is not None:
            if not self.settings["privacy"]:
                clean = image
            elif self._privacy is not None:
                clean = self._privacy(view, image)
            else:
                try:
                    from samcloud.assistant.visual.privacy_masks import apply_privacy, mask_for_image

                    path = getattr(view, "image_path", None)
                    mask = mask_for_image(self.project, path) if path is not None else None
                    clean = apply_privacy(image, mask) if mask is not None else None
                except Exception as exc:  # noqa: BLE001 - fail-closed
                    LOGGER.info("facade ortho: privacy mask of %s unusable: %s", key, exc)
                    clean = None
            if clean is None:
                self.report["views_without_privacy_mask"] += 1
        self._privacy_cache[key] = clean
        while len(self._privacy_cache) > 8:
            self._privacy_cache.pop(next(iter(self._privacy_cache)))
        return clean

    def _view_raster(self, view, surface, grid: Mapping[str, Any], points_cam: np.ndarray, normal_cam: np.ndarray):
        """(colour raster, score raster, visible mask) of one photo on the facade grid, None when unusable."""
        import cv2

        image = self._clean_image(view)
        if image is None:
            return None
        camera = view.camera if hasattr(view, "camera") else view
        u, v, ok = self.detector._visible_camera_frame(view, points_cam)  # noqa: SLF001 - shared projection + depth check
        ok &= grid["inside"].ravel()
        if not ok.any():
            return None
        towards = np.asarray(camera.center, dtype=float)[None, :] - points_cam
        distance = np.linalg.norm(towards, axis=1)
        cosine = np.clip((towards @ normal_cam) / np.maximum(distance, 1e-9), 0.0, 1.0)
        mpu = float(self.detector._mpu or 1.0)  # noqa: SLF001 - metres per camera unit
        pixels_per_m = float(camera.fx) / np.maximum(distance * mpu, 1e-6)
        cap = float(self.settings["resolution_cap_px_per_m"])
        score = (cosine ** 2) * np.minimum(pixels_per_m, cap) / cap
        ok &= (cosine > math.cos(math.radians(float(self.settings["max_view_angle_deg"])))) & (pixels_per_m >= float(self.settings["min_pixels_per_m"]))
        sx, sy = image.shape[1] / float(camera.width), image.shape[0] / float(camera.height)
        shape = (grid["height"], grid["width"])
        map_x = np.where(ok, u * sx, -1).astype(np.float32).reshape(shape)
        map_y = np.where(ok, v * sy, -1).astype(np.float32).reshape(shape)
        colour = cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        return colour, np.where(ok, score, 0.0).reshape(shape), ok.reshape(shape)

    def build_surface(self, surface) -> FacadeOrtho | None:
        """The facade ortho of one facade surface (None when no photo sees it)."""
        cfg = self.settings
        grid = facade_grid(surface, float(cfg["pixel_m"]), int(cfg["max_image_px"]))
        if grid is None:
            self._skip("degenerate facade")
            return None
        try:
            ranked = self.detector._rank_views(surface)  # noqa: SLF001 - shared view ranking
        except Exception as exc:  # noqa: BLE001
            self._skip(f"view ranking failed: {type(exc).__name__}")
            LOGGER.info("facade ortho: view ranking failed: %s", exc)
            return None
        if not ranked:
            self._skip("no usable photo")
            return None
        local = facade_world(surface, grid["u"].ravel(), grid["z"].ravel())
        points_cam = self.detector._transform(local)  # noqa: SLF001
        centre = local.mean(axis=0)
        ends = self.detector._transform(np.vstack((centre, centre + np.r_[np.asarray(surface.normal_xy, dtype=float), 0.0])))  # noqa: SLF001
        normal_cam = ends[1] - ends[0]
        normal_cam = normal_cam / max(float(np.linalg.norm(normal_cam)), 1e-12)
        colours, scores, masks, names = [], [], [], []
        for _score, view in ranked:
            raster = self._view_raster(view, surface, grid, points_cam, normal_cam)
            if raster is None:
                continue
            colour, score, mask = raster
            colours.append(colour)
            scores.append(score)
            masks.append(mask)
            names.append(str(view.name))
        if not colours:
            self._skip("no photo with privacy mask" if cfg["privacy"] else "no visible pixels")
            return None
        rgb, valid, count, best = blend_views(colours, scores, masks, sharpness=float(cfg["sharpness"]), feather_px=int(cfg["feather_px"]))
        seen_total = max(int(valid.sum()), 1)
        shares = [float((best == index).sum()) / seen_total for index in range(len(names))]
        privacy = "off" if not cfg["privacy"] else f"privacy masks applied ({len(names)} photos)"
        return FacadeOrtho(
            building_id=int(surface.building_id), facade_index=int(surface.facade_index), cell=float(grid["cell"]), z_max=float(grid["z_max"]),
            z_min=float(surface.z_min), length=float(surface.length), origin_xy=np.asarray(surface.origin_xy, dtype=float),
            direction_xy=np.asarray(surface.direction_xy, dtype=float), normal_xy=np.asarray(surface.normal_xy, dtype=float),
            rgb=rgb, valid=valid & grid["inside"], views=count, inside=grid["inside"], view_names=names, view_shares=shares,
            privacy=privacy, surface=surface,
        )

    def build(self, model, surfaces: list) -> dict[int, FacadeOrtho]:
        """Facade orthos of one building per facade index (written to ``out_dir`` when ``write``)."""
        cfg = self.settings
        result: dict[int, FacadeOrtho] = {}
        usable = [s for s in surfaces if float(s.length) >= float(cfg["min_facade_m"]) and float(s.z_max - s.z_min) >= float(cfg["min_facade_height_m"])]
        if not usable:
            return result
        vertices = np.asarray(model.vertices, dtype=float)
        if not self.detector._setup(vertices[:: max(1, len(vertices) // 200)]):  # noqa: SLF001 - photos + camera frame
            self.report["reason"] = self.detector.report.get("reason", "photo setup failed")
            return result
        for surface in usable:
            self.report["facades"] += 1
            try:
                ortho = self.build_surface(surface)
            except Exception as exc:  # noqa: BLE001 - one facade must not stop the building
                self._skip(f"failed: {type(exc).__name__}")
                LOGGER.warning("facade ortho of building %s facade %s failed: %s", surface.building_id, surface.facade_index, exc)
                continue
            if ortho is None:
                continue
            self.report["built"] += 1
            if cfg["write"]:
                self.write(ortho)
            result[ortho.facade_index] = ortho
        return result

    def write(self, ortho: FacadeOrtho) -> None:
        """PNG (RGBA, alpha = seen) + transform JSON of one facade ortho."""
        import cv2

        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            png = self.out_dir / f"{ortho.name}.png"
            rgba = np.dstack((ortho.rgb[..., ::-1], np.where(ortho.valid, 255, 0).astype(np.uint8)))
            if ortho.mirrored:
                rgba = np.ascontiguousarray(rgba[:, ::-1])
            if not cv2.imwrite(str(png), rgba):
                raise OSError(f"could not write {png}")
            ortho.png = png
            ortho.json_path = self.out_dir / f"{ortho.name}.json"
            ortho.json_path.write_text(json.dumps(ortho.transform_record(self.frame), indent=1) + "\n", encoding="utf-8")
            self.report["written"] += 1
            # the overview page needs only the frame and the image size: keep a raster-free record (memory of a whole run)
            height, width = ortho.shape
            self.written.append(replace(ortho, rgb=np.zeros((height, width, 0), dtype=np.uint8), valid=np.zeros((0, 0), dtype=bool),
                                        views=np.zeros((0, 0), dtype=np.uint8), inside=np.zeros((0, 0), dtype=bool)))
        except OSError as exc:  # a read-only project still gets the rasters of this run
            LOGGER.info("facade ortho not written: %s", exc)
            self._skip("not written")

    def close(self) -> None:
        self.detector.close()
        self._privacy_cache.clear()


# ------------------------------------------------------------------------------------------------------- overview
def write_overview(out_dir: Path | str, orthos: list[FacadeOrtho], openings: Mapping[str, list[dict]] | None = None, *,
                   title: str = "Facade orthophotos", thumb_px: int = 900) -> Path:
    """``index.html`` in ``out_dir`` with every written facade ortho; ``openings`` (per ortho name: facade rectangles
    ``{"kind", "u0", "u1", "z0", "z1", "source"}``) are drawn on top (windows blue, doors orange)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cards = []
    for ortho in sorted((o for o in orthos if o.png is not None), key=lambda item: (item.building_id, item.facade_index)):
        height, width = ortho.shape
        rects = []
        for item in (openings or {}).get(ortho.name, []):
            c0, y1 = ortho.facade_to_pixel(item["u0"], item["z0"])
            c1, y0 = ortho.facade_to_pixel(item["u1"], item["z1"])
            x0, x1 = sorted((float(ortho.image_x(c0)), float(ortho.image_x(c1))))
            colour = "#f08c00" if item.get("kind") == "door" else "#1c7ed6"
            dash = ' stroke-dasharray="12 6"' if str(item.get("source", "")).startswith("old") else ""
            rects.append(f'<rect x="{float(x0):.1f}" y="{float(y0):.1f}" width="{float(x1 - x0):.1f}" height="{float(y1 - y0):.1f}" '
                         f'fill="none" stroke="{colour}" stroke-width="{max(2.0, width / 400):.1f}"{dash}/>')
        info = f"{ortho.length:.1f} m x {ortho.z_max - ortho.z_min:.1f} m, {ortho.cell * 100:.1f} cm/px, {len(ortho.view_names)} photos"
        cards.append(
            f'<figure><div class="frame"><svg viewBox="0 0 {width} {height}" style="max-width:{thumb_px}px">'
            f'<image href="{html.escape(ortho.png.name)}" width="{width}" height="{height}"/>{"".join(rects)}</svg></div>'
            f'<figcaption><b>{html.escape(ortho.name)}</b> &middot; {html.escape(info)} &middot; '
            f'<a href="{html.escape(ortho.json_path.name if ortho.json_path else "")}">JSON</a></figcaption></figure>')
    page = (
        "<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{html.escape(title)}</title><style>"
        ":root{--bg:#f5f5f4;--fg:#1c1917;--card:#fff;--muted:#57534e}"
        "@media (prefers-color-scheme:dark){:root{--bg:#1c1917;--fg:#f5f5f4;--card:#292524;--muted:#a8a29e}}"
        "body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,sans-serif}"
        "figure{margin:0 0 20px;padding:10px;background:var(--card);border-radius:8px}"
        ".frame svg{width:100%;height:auto;background:repeating-conic-gradient(#8884 0 25%,transparent 0 50%) 0 0/16px 16px}"
        "figcaption{color:var(--muted);margin-top:6px}a{color:inherit}</style></head><body>"
        f"<h1>{html.escape(title)}</h1><p>{len(cards)} facades &middot; windows blue, doors orange"
        " (dashed: previous model)</p>" + "".join(cards) + "</body></html>")
    path = out / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


STALE_NAME = "stale.json"
_ORTHO_FILE = re.compile(r"^building-.+_facade-\d+\.(png|json)$")


def mark_stale(out_dir: Path | str, orthos: list[FacadeOrtho]) -> list[str]:
    """Facade images / JSONs of earlier runs in ``out_dir`` that no current facade of this run wrote (building ids
    change between runs). Nothing is deleted: they are listed in ``stale.json`` (rewritten every run, empty when none)
    and returned for the run report; ``index.html`` shows only the current ones and no export reads this folder."""
    out = Path(out_dir)
    if not out.is_dir():
        return []
    current = {path.name for ortho in orthos for path in (ortho.png, ortho.json_path) if path is not None}
    stale = sorted(path.name for path in out.iterdir() if path.is_file() and _ORTHO_FILE.match(path.name) and path.name not in current)
    record = {"stale": stale, "current": sorted(current),
              "note": "files of earlier runs that match no current facade; not used by index.html, DXF, IFC, share or viewer"}
    (out / STALE_NAME).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return stale


__all__ = ["DEFAULT_ORTHO", "FacadeOrtho", "FacadeOrthoBuilder", "STALE_NAME", "blend_views", "mark_stale", "ortho_settings",
           "write_overview"]
