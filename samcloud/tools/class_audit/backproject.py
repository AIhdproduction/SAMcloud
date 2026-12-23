# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Back-project classified clouds into the original (undistorted) photos: photo | SAM | A | B | changed sheets."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from samcloud.core.images import read_stored

from .cameras import Projector, frame_transform, load_dense_views, project_np, read_depth, visible_points, zbuffer
from .common import project_layout
from .render import grid, label, legend, save_rgb

MAGENTA, ORANGE, CYAN = (255, 0, 255), (255, 150, 0), (0, 200, 255)


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _load_rgb(path: Path):
    image = read_stored(path)
    return None if image is None else image[..., ::-1].copy()


class BackProjector:
    def __init__(self, project: Path, clouds: list, table, labels: list[str] | None = None, log=print,
                 abs_tol: float = 0.03, rel_tol: float = 0.01):
        self.project = Path(project).resolve()
        self.layout = project_layout(self.project)
        if self.layout.sparse_dir is None:
            raise ValueError(f"{project}: no dense sparse model (processing_cache/dense/sparse or products/dense/sparse)")
        self.views = load_dense_views(self.layout.sparse_dir)
        self.by_name = {view.name: view for view in self.views}
        self.table = table
        self.labels = labels or [f"cloud {chr(65 + k)}" for k in range(len(clouds))]
        self.log = log
        self.abs_tol, self.rel_tol = abs_tol, rel_tol
        self.match_tol = 0.05 if table.class_set == "indoor" else 0.25  # step 6 snaps points by a few cm
        self.clouds, self.projectors, self.frames = [], [], []
        rng = np.random.default_rng(0)
        for cloud in clouds:
            sample = cloud.xyz[rng.choice(len(cloud), min(20000, len(cloud)), replace=False)]
            transform, description = frame_transform(sample, self.views, self.project, log)
            if transform is not None:
                log(f"frame: {cloud.path.name}: {description}")
                xyz = np.empty_like(cloud.xyz)
                for start in range(0, len(xyz), 5_000_000):
                    xyz[start:start + 5_000_000] = transform(cloud.xyz[start:start + 5_000_000].astype(float))
            else:
                xyz = cloud.xyz
            self.frames.append(description)
            self.clouds.append((cloud, xyz))
            self.projectors.append(Projector(xyz))

    def crop_rect(self, view, spot: dict | None, min_size: int = 260):
        if spot is None:
            return 0, 0, view.width, view.height
        lo, hi = np.asarray(spot["box_min"], float), np.asarray(spot["box_max"], float)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        u, v, z = project_np(view, corners)
        front = z > 1e-3
        if not front.any():
            return 0, 0, view.width, view.height
        u0, u1 = np.clip([u[front].min(), u[front].max()], 0, view.width)
        v0, v1 = np.clip([v[front].min(), v[front].max()], 0, view.height)
        min_size = max(min_size, int(0.15 * max(view.width, view.height)))  # large drone photos: keep context
        cw, ch = max(u1 - u0, 1), max(v1 - v0, 1)
        side_w, side_h = max(cw * 1.6, min_size), max(ch * 1.6, min_size)
        cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
        x0 = int(np.clip(cu - side_w / 2, 0, max(view.width - side_w, 0)))
        y0 = int(np.clip(cv - side_h / 2, 0, max(view.height - side_h, 0)))
        return x0, y0, int(min(view.width, x0 + side_w)), int(min(view.height, y0 + side_h))

    def _project(self, k: int, view, rect, depth):
        cloud, xyz = self.clouds[k]
        x0, y0, x1, y1 = rect
        idx, u, v, z = self.projectors[k].visible_in(view, rect=(x0 - 4, y0 - 4, x1 + 4, y1 + 4))
        stats = {"in_rect": int(len(idx))}
        if depth is not None and len(idx):
            dh, dw = depth.shape
            measured = depth[np.clip((v * dh / view.height).astype(int), 0, dh - 1),
                             np.clip((u * dw / view.width).astype(int), 0, dw - 1)]
            has = measured > 0
            if has.any():
                stats["depth_match"] = float(np.mean(np.abs(z[has] - measured[has])
                                                     <= 0.05 + 0.02 * measured[has]))
        keep = visible_points(u, v, z, view.width, view.height, depth, self.abs_tol, self.rel_tol)
        stats["visible"] = int(keep.sum())
        return idx[keep], u[keep], v[keep], z[keep], stats

    @staticmethod
    def _draw_box(image, view, rect, spot, colour=(255, 0, 255)):
        import cv2

        lo, hi = np.asarray(spot["box_min"], float), np.asarray(spot["box_max"], float)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        u, v, z = project_np(view, corners)
        if np.any(z <= 1e-3):
            return
        u, v = u - rect[0], v - rect[1]
        thickness = max(1, int(round((rect[2] - rect[0]) / 400)))
        for a, b in ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)):
            cv2.line(image, (int(u[a]), int(v[a])), (int(u[b]), int(v[b])), colour, thickness, cv2.LINE_AA)

    def _overlay(self, photo, rect, u, v, z, colours, splat: int, alpha: float = 0.5):
        x0, y0, x1, y1 = rect
        _depth, owner = zbuffer(u - x0, v - y0, z, x1 - x0, y1 - y0, splat=splat)
        out = photo.astype(np.float32).copy()
        filled = owner >= 0
        out[filled] = (1 - alpha) * out[filled] + alpha * colours[owner[filled]]
        return out.clip(0, 255).astype(np.uint8), filled

    def sheet(self, view_name: str, out_path: Path, spot: dict | None = None, panel_width: int = 460,
              title: str = "") -> dict:
        import cv2

        view = self.by_name.get(view_name)
        if view is None:
            raise KeyError(f"View {view_name} not in the dense model of {self.project}")
        image_path = self.layout.image_path(view_name)
        if image_path is None:
            raise FileNotFoundError(f"No image for {view_name} in {self.layout.image_roots}")
        photo = _load_rgb(image_path)
        resized = photo.shape[1] != view.width or photo.shape[0] != view.height
        if resized:
            self.log(f"WARNING: {image_path} is {photo.shape[1]}x{photo.shape[0]}, camera {view.width}x{view.height};"
                     " resized (check that the image is the undistorted one)")
            photo = cv2.resize(photo, (view.width, view.height), interpolation=cv2.INTER_AREA)
        rect = self.crop_rect(view, spot)
        x0, y0, x1, y1 = rect
        crop = photo[y0:y1, x0:x1]
        depth = read_depth(self.layout.depth_path(view_name))
        panels, info, present = [], {"view": view_name, "image": str(image_path), "rect": rect, "clouds": []}, set()
        photo_panel = crop.copy()
        panels.append((photo_panel, f"photo {view_name}"))
        label_path = self.layout.label_path(view_name)
        if label_path is not None:
            raster = cv2.imread(str(label_path), cv2.IMREAD_UNCHANGED)
            if raster is not None:
                if raster.ndim == 3:
                    raster = raster[..., 0]
                raster = cv2.resize(raster, (view.width, view.height), interpolation=cv2.INTER_NEAREST)[y0:y1, x0:x1]
                colours = self.table.colours[raster].astype(np.float32)
                blend = crop.astype(np.float32)
                has = raster > 0
                blend[has] = 0.5 * blend[has] + 0.5 * colours[has]
                present.update(np.unique(raster[has]).tolist())
                panels.append((blend.astype(np.uint8), "SAM raster (after depth check)"))
        visible = []
        projected = [self._project(k, view, rect, depth) for k in range(len(self.clouds))]
        # splat from the mean pixel spacing of the visible points (zoomed crops of sparse clouds need larger dots)
        spacing = float(np.sqrt((x1 - x0) * (y1 - y0) / max(projected[0][4]["visible"], 1)))
        splat = int(np.clip(np.ceil(spacing * 1.1), 2, 9))
        for k in range(len(self.clouds)):
            cloud, xyz = self.clouds[k]
            idx, u, v, z, stats = projected[k]
            cls = cloud.cls[idx]
            present.update(np.unique(cls).tolist())
            overlay, _filled = self._overlay(crop, rect, u, v, z, self.table.colours[cls].astype(np.float32), splat)
            match = stats.get("depth_match")
            panels.append((overlay, f"{self.labels[k]}: {stats['visible']:,} pts"
                           + (f", depth match {100 * match:.0f}%" if match is not None else "")))
            visible.append((idx, u, v, z, cls, xyz[idx]))
            info["clouds"].append({"label": self.labels[k], "frame": self.frames[k], **stats})
        extra = []
        if len(visible) == 2:
            from scipy.spatial import cKDTree

            (ia, ua, va, za, ca, pa), (ib, ub, vb, zb, cb, pb) = visible
            changed = added = removed = 0
            colours_b = np.zeros((len(ib), 3), np.float32)
            draw_b = np.zeros(len(ib), bool)
            if len(ia) and len(ib):
                dist_b, near_b = cKDTree(pa).query(pb, k=1, distance_upper_bound=self.match_tol, workers=-1)
                matched_b = np.isfinite(dist_b)
                diff = matched_b & (ca[np.minimum(near_b, len(ia) - 1)] != cb)
                colours_b[diff] = MAGENTA
                colours_b[~matched_b] = ORANGE
                draw_b = diff | ~matched_b
                changed, added = int(diff.sum()), int((~matched_b).sum())
                dist_a, _ = cKDTree(pb).query(pa, k=1, distance_upper_bound=self.match_tol, workers=-1)
                gone = ~np.isfinite(dist_a)
                removed = int(gone.sum())
            grey = (crop.astype(np.float32).mean(axis=2, keepdims=True) * 0.6 + 60).repeat(3, axis=2)
            panel = grey.clip(0, 255).astype(np.uint8)
            if len(ia) and removed:
                panel, _ = self._overlay(panel, rect, ua[gone], va[gone], za[gone],
                                         np.tile(np.float32(CYAN), (int(gone.sum()), 1)), splat, alpha=0.9)
            only_b = draw_b & np.all(colours_b == np.float32(ORANGE), axis=1)
            if only_b.any():
                panel, _ = self._overlay(panel, rect, ub[only_b], vb[only_b], zb[only_b], colours_b[only_b], splat,
                                         alpha=0.6)
            changed_b = draw_b & ~only_b
            if changed_b.any():  # drawn last so class changes stay visible on top of added points
                panel, _ = self._overlay(panel, rect, ub[changed_b], vb[changed_b], zb[changed_b],
                                         colours_b[changed_b], splat, alpha=0.95)
            share = changed / max(len(ib), 1)
            panels.append((panel, f"changed {changed:,} ({100 * share:.1f}%) +{added:,} -{removed:,}"))
            info["changed"] = {"class_changed": changed, "added": added, "removed": removed}
            extra = [("class changed (B vs A)", MAGENTA), ("only in B", ORANGE), ("only in A", CYAN)]
        if spot is not None:  # outline the spot box so the reviewer finds the component
            for index, (image, text) in enumerate(panels):
                if not text.startswith("SAM") and not text.startswith("changed"):
                    image = image.copy()
                    self._draw_box(image, view, rect, spot)
                    panels[index] = (image, text)
        scale = panel_width / crop.shape[1]
        height = max(1, int(round(crop.shape[0] * scale)))
        row = []
        for image, text in panels:
            resized_panel = cv2.resize(image, (panel_width, height), interpolation=cv2.INTER_AREA)
            label(resized_panel, text, scale=0.42)
            row.append(resized_panel)
        sheet = grid([row])
        header = np.full((26, sheet.shape[1], 3), 255, np.uint8)
        frame_text = "; ".join(sorted(set(self.frames)))
        label(header, (title or f"{self.project.name} | {view_name}") + f" | frame: {frame_text}",
              origin=(6, 19), scale=0.5)
        present.discard(255)
        sheet = np.concatenate([header, sheet, legend(sorted(present), self.table, sheet.shape[1], extra)], axis=0)
        save_rgb(out_path, sheet)
        info["png"] = str(out_path)
        return info


def sheet_name(spot: dict | None, view_name: str) -> str:
    return f"bp_{spot['id'] + '_' if spot else ''}{_safe(view_name)}.png"
