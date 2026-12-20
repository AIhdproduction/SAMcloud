# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Per-class review cards: the top-k worst components of a class with render, back-projection and numbers."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import geometry as geo
from .common import Timer, project_layout, write_json
from .metrics import DEFAULTS
from .render import render_spot, save_rgb
from .spots import make_spot

CARD_DEFAULTS = {
    "indoor": {"normal_voxel": 0.10, "min_card_points": 30, "margin": 0.3, "height_tol": 0.05},
    "outdoor": {"normal_voxel": 0.50, "min_card_points": 30, "margin": 1.5, "height_tol": 0.30},
}


class CardContext:
    """Everything the cards of one cloud share: components, normals, heights, entropy, cameras."""

    def __init__(self, cloud, table, project: Path, log=print, settings: dict | None = None):
        self.cloud, self.table, self.project, self.log = cloud, table, Path(project), log
        self.cfg = {**DEFAULTS[table.class_set], **CARD_DEFAULTS[table.class_set], **(settings or {})}
        self.timings = {}
        with Timer() as t:
            self.point_comp, self.comp_class, self.comp_size = geo.same_class_components(
                cloud.xyz, cloud.cls, self.cfg["cc_voxel"])
        self.timings["components"] = round(t.seconds, 1)
        with Timer() as t:
            self.height = geo.heights(cloud.xyz, cloud.cls, table)
        self.timings["heights"] = round(t.seconds, 1)
        with Timer() as t:
            normals, _planarity, _linearity = geo.pca_normals(cloud.xyz, self.cfg["normal_voxel"])
            self.abs_nz = np.abs(normals[:, 2])
            del normals
        self.timings["normals"] = round(t.seconds, 1)
        with Timer() as t:
            *_rest, self.entropy, _table = geo.voxel_entropy(cloud.xyz, cloud.cls, self.cfg["entropy_voxel"])
        self.timings["entropy"] = round(t.seconds, 1)
        layout = project_layout(project)
        self.layout = layout
        self.views = []
        self.backprojector = None
        if layout.sparse_dir is not None:
            from .backproject import BackProjector

            with Timer() as t:
                self.backprojector = BackProjector(project, [cloud], table, ["cloud"], log=log)
                self.views = self.backprojector.views
            self.timings["cameras"] = round(t.seconds, 1)
        cloud.extra["table"] = table
        log(f"cards: context ready {self.timings}")


def component_features(ctx: CardContext, class_id: int) -> dict | None:
    members = np.flatnonzero(ctx.cloud.cls == class_id)
    if not len(members):
        return None
    comps, inverse, size = np.unique(ctx.point_comp[members], return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    nz = np.bincount(inverse, weights=ctx.abs_nz[members]) / size
    h = np.bincount(inverse, weights=ctx.height[members]) / size
    ent = np.bincount(inverse, weights=ctx.entropy[members]) / size
    med_nz = float(np.median(ctx.abs_nz[members]))
    med_h = float(np.median(ctx.height[members]))
    mad_h = float(np.median(np.abs(ctx.height[members] - med_h)))
    small = 1.0 - np.log(size) / math.log(max(int(size.max()), 2) + 1)
    orient = np.abs(nz - med_nz)
    height = np.clip(np.abs(h - med_h) / (1.4826 * mad_h + ctx.cfg["height_tol"]) / 3.0, 0, 1)
    mixed = np.clip(ent, 0, 1)
    score = 0.3 * small + 0.25 * orient + 0.25 * height + 0.2 * mixed
    eligible = size >= ctx.cfg["min_card_points"]
    return {"members": members, "inverse": inverse, "comps": comps, "size": size, "nz": nz, "h": h, "ent": ent,
            "small": small, "orient": orient, "height": height, "mixed": mixed, "score": score,
            "eligible": eligible, "class_nz": med_nz, "class_h": med_h, "class_h_mad": mad_h}


def _reason(feat, j) -> str:
    parts = {"small/isolated": 0.3 * feat["small"][j], "odd orientation": 0.25 * feat["orient"][j],
             "odd height": 0.25 * feat["height"][j], "mixed neighbourhood": 0.2 * feat["mixed"][j]}
    return max(parts, key=parts.get)


def class_card(ctx: CardContext, class_name: str, out_dir: Path, top_k: int = 5, backproject: bool = True) -> dict:
    table = ctx.table
    class_id = table.id_of(class_name)
    name = table.name(class_id)
    slug = name.replace(" ", "_")
    out_dir = Path(out_dir) / f"{class_id:02d}_{slug}"
    out_dir.mkdir(parents=True, exist_ok=True)
    feat = component_features(ctx, class_id)
    summary = {"class": name, "id": class_id, "points": 0, "components": 0, "cards": [], "dir": str(out_dir)}
    lines = [f"# Class card: {class_id} {name}", ""]
    if feat is None:
        lines.append("No points of this class in the cloud.")
        (out_dir / "card.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        write_json(out_dir / "card.json", summary)
        return summary
    total = int(len(feat["members"]))
    small_share = float(feat["size"][feat["size"] < ctx.cfg["min_points"]].sum() / total)
    summary.update({"points": total, "components": int(len(feat["comps"])), "small_share": small_share,
                    "class_abs_nz_median": feat["class_nz"], "class_height_median": feat["class_h"]})
    lines += [f"- cloud: `{ctx.cloud.path}`", f"- points {total:,}, components {len(feat['comps']):,} "
              f"(voxel {ctx.cfg['cc_voxel']} m), points in components < {ctx.cfg['min_points']}: "
              f"{100 * small_share:.1f}%",
              f"- class median |normal z| {feat['class_nz']:.2f}, median height above floor/ground "
              f"{feat['class_h']:.2f} m (MAD {feat['class_h_mad']:.2f})",
              "- score = 0.3 small + 0.25 orientation + 0.25 height + 0.2 mixed (each 0..1)", ""]
    candidates = np.flatnonzero(feat["eligible"])
    if not len(candidates):
        candidates = np.arange(len(feat["comps"]))
    order = candidates[np.argsort(-feat["score"][candidates])][:top_k]
    lines += ["| # | points | score | reason | abs nz | height m | entropy | box | images |",
              "|---|---|---|---|---|---|---|---|---|"]
    detail = []
    for rank, j in enumerate(order, start=1):
        pts = ctx.cloud.xyz[feat["members"][feat["inverse"] == j]]
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        spot = make_spot(f"{slug}_{rank}", "class_card", lo, hi, cloud=ctx.cloud, views=ctx.views, layout=ctx.layout,
                         margin=ctx.cfg["margin"], class_name=name, k=1)
        render_path = render_spot([ctx.cloud], spot, table, out_dir / f"rank{rank}_render.png",
                                  title=f"{name} rank {rank}: {len(pts):,} pts, {_reason(feat, j)}")
        bp_path = None
        if backproject and ctx.backprojector is not None and spot["images"]:
            try:
                info = ctx.backprojector.sheet(spot["images"][0], out_dir / f"rank{rank}_photo.png", spot=spot,
                                               title=f"{name} rank {rank}")
                bp_path = Path(info["png"])
            except (FileNotFoundError, KeyError) as error:
                ctx.log(f"WARNING: back-projection skipped: {error}")
        card = {"rank": rank, "points": int(len(pts)), "score": float(feat["score"][j]), "reason": _reason(feat, j),
                "abs_nz": float(feat["nz"][j]), "height": float(feat["h"][j]), "entropy": float(feat["ent"][j]),
                "box_min": [round(float(x), 3) for x in lo], "box_max": [round(float(x), 3) for x in hi], "images": spot["images"],
                "render": str(render_path), "photo": str(bp_path) if bp_path else None}
        summary["cards"].append(card)
        lines.append(f"| {rank} | {card['points']:,} | {card['score']:.2f} | {card['reason']} | {card['abs_nz']:.2f} | "
                     f"{card['height']:.2f} | {card['entropy']:.2f} | {[round(float(x), 2) for x in lo]} - "
                     f"{[round(float(x), 2) for x in hi]} | {', '.join(spot['images'])} |")
        detail += [f"## Rank {rank}", "", f"![render]({render_path.name})", ""]
        if bp_path:
            detail += [f"![photo]({bp_path.name})", ""]
    lines += ["", *detail]
    (out_dir / "card.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(out_dir / "card.json", summary)
    return summary


def _thumbnail(source: Path, target: Path, width: int = 360) -> Path | None:
    import cv2

    image = cv2.imread(str(source))
    if image is None:
        return None
    scale = width / image.shape[1]
    small = cv2.resize(image, (width, max(1, int(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    return save_rgb(target, small[..., ::-1])


def class_cards_all(ctx: CardContext, out_dir: Path, top_k: int = 5, classes: list[str] | None = None,
                    backproject: bool = True) -> Path:
    out_dir = Path(out_dir)
    names = classes or ctx.table.names
    rows, results = [], []
    with Timer() as t:
        for name in names:
            with Timer() as tc:
                summary = class_card(ctx, name, out_dir, top_k, backproject)
            summary["seconds"] = round(tc.seconds, 1)
            ctx.log(f"card {summary['id']:2d} {name}: {summary['points']:,} pts, {len(summary['cards'])} cards, "
                    f"{tc.seconds:.1f}s")
            results.append(summary)
            thumb = None
            if summary["cards"]:
                thumb = _thumbnail(Path(summary["cards"][0]["render"]), Path(summary["dir"]) / "thumb.png")
            rel = Path(summary["dir"]).name
            rows.append(f"| {summary['id']} | [{name}]({rel}/card.md) | {summary['points']:,} | "
                        f"{summary['components']:,} | {100 * summary.get('small_share', 0):.1f}% | "
                        f"{summary['cards'][0]['score'] if summary['cards'] else 0:.2f} | "
                        + (f"<img src=\"{rel}/thumb.png\" width=\"240\">" if thumb else "-") + " |")
    lines = [f"# Class cards: {ctx.cloud.path}", "", f"- class set {ctx.table.class_set}, {len(ctx.cloud):,} points,"
             f" top {top_k} worst components per class", f"- context {ctx.timings}, cards {t.seconds:.0f}s", "",
             "| id | class | points | components | small share | worst score | worst component |",
             "|---|---|---|---|---|---|---|", *rows]
    index = out_dir / "index.md"
    index.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(out_dir / "index.json", {"cloud": str(ctx.cloud.path), "context_s": ctx.timings,
                                        "cards_s": round(t.seconds, 1), "classes": results})
    return index
