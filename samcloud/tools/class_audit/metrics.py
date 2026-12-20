# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Per-class cloud metrics (counts, components, entropy, salt-and-pepper, SAM evidence) and A/B comparison."""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path

import numpy as np

from . import geometry as geo
from .common import NEVER_CLASSIFIED_ID, Timer, guess_class_set, load_class_table, project_of, read_cloud, write_json

DEFAULTS = {
    "indoor": {"cc_voxel": 0.05, "entropy_voxel": 0.10, "sp_voxel": 0.05, "min_points": 100, "evidence_tol": 0.03},
    "outdoor": {"cc_voxel": 0.30, "entropy_voxel": 0.50, "sp_voxel": 0.30, "min_points": 100, "evidence_tol": 0.15},
}
RATIO_BINS = np.linspace(0.0, 1.0, 11)


def _load_npz(path: Path) -> dict:
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as handle:
            data = np.load(io.BytesIO(handle.read()), allow_pickle=False)
    else:
        data = np.load(path, allow_pickle=False)
    return {key: data[key] for key in data.files}


def _percentiles(values: np.ndarray) -> dict:
    if not len(values):
        return {}
    p = np.percentile(values, [10, 25, 50, 75, 90])
    return {"p10": float(p[0]), "p25": float(p[1]), "p50": float(p[2]), "p75": float(p[3]), "p90": float(p[4]),
            "mean": float(values.mean())}


def compute_metrics(cloud_path: Path, class_set: str | None = None, *, scores: Path | None = None,
                    evidence: Path | None = None, spots: Path | None = None, settings: dict | None = None,
                    log=print) -> dict:
    timings = {}
    with Timer() as t:
        cloud = read_cloud(cloud_path, need_rgb=False)
    timings["read"] = round(t.seconds, 2)
    project = project_of(cloud_path)
    class_set = class_set or guess_class_set(project, cloud)
    table = load_class_table(class_set, project)
    cfg = {**DEFAULTS[class_set], **(settings or {})}
    xyz, cls = cloud.xyz, cloud.cls
    n = len(cls)
    log(f"metrics: {n:,} points, class set {class_set}, settings {cfg}")
    counts = np.bincount(cls, minlength=256)
    class_ids = list(range(1, table.num + 1))
    classified = (cls != 0) & (cls != NEVER_CLASSIFIED_ID)

    with Timer() as t:
        point_comp, comp_class, comp_size = geo.same_class_components(xyz, cls, cfg["cc_voxel"])
        comp = geo.component_stats(point_comp, comp_class, comp_size, [0, *class_ids], int(cfg["min_points"]))
    timings["components"] = round(t.seconds, 2)
    del point_comp
    with Timer() as t:
        _voxels, entropy, point_entropy, _table = geo.voxel_entropy(xyz, cls, cfg["entropy_voxel"])
        entropy_sum = np.bincount(cls, weights=point_entropy, minlength=256)
        mixed_sum = np.bincount(cls, weights=(point_entropy > 0.5).astype(np.float64), minlength=256)
    timings["entropy"] = round(t.seconds, 2)
    with Timer() as t:
        sp_flag, _sv, sp_voxel_flag, _maj = geo.salt_and_pepper(xyz, cls, cfg["sp_voxel"])
        sp_count = np.bincount(cls[sp_flag], minlength=256)
    timings["salt_pepper"] = round(t.seconds, 2)

    score_stats = {}
    if scores:
        with Timer() as t:
            data = _load_npz(scores)
            if len(data.get("top1_conf", [])) == n:
                conf1 = data["top1_conf"].astype(np.float32)
                conf2 = data["top2_conf"].astype(np.float32)
                for class_id in class_ids:
                    mask = cls == class_id
                    if mask.any():
                        score_stats[class_id] = {
                            "top1_conf_mean": float(conf1[mask].mean()),
                            "low_conf_share": float(np.mean(conf1[mask] < 0.5)),
                            "margin_mean": float((conf1[mask] - conf2[mask]).mean()),
                        }
            else:
                log(f"WARNING: scores {scores} have {len(data.get('top1_conf', []))} rows, cloud has {n}: skipped")
        timings["scores"] = round(t.seconds, 2)

    evidence_stats, evidence_info = {}, None
    if evidence:
        from .evidence import align_evidence, load_evidence, own_class_views

        with Timer() as t:
            ev, matched = align_evidence(load_evidence(evidence), xyz, cfg["evidence_tol"])
            own = own_class_views(ev, cls).astype(np.float32)
            seen = ev["seen_valid"].astype(np.float32)
            ratio = np.where(seen > 0, own / np.maximum(seen, 1), np.nan)
            evidence_info = {"file": str(evidence), "matched_share": float(matched.mean()),
                             "mode": str(ev.get("mode", "visibility")), "source_cloud": str(ev.get("source_cloud", ""))}
            for class_id in class_ids:
                mask = (cls == class_id) & matched
                if not mask.any():
                    continue
                r = ratio[mask]
                valid = r[np.isfinite(r)]
                hist, _ = np.histogram(valid, bins=RATIO_BINS)
                evidence_stats[class_id] = {
                    "view_ratio": _percentiles(valid),
                    "view_ratio_hist": hist.tolist(),
                    "unseen_share": float(np.mean(seen[mask] == 0)),
                    "low_ratio_share": float(np.mean(valid < 0.3)) if len(valid) else 0.0,
                    "not_top1_share": float(np.mean(ev["win1_class"][mask] != class_id)),
                    "no_sam_vote_share": float(np.mean(own[mask] == 0)),
                    "seen_valid": _percentiles(seen[mask]),
                }
        timings["evidence"] = round(t.seconds, 2)

    spot_stats = {}
    if spots:
        from .spots import load_spots

        for spot in load_spots(spots).get("spots", []):
            mask = geo.box_mask(xyz, spot["box_min"], spot["box_max"])
            hist = np.bincount(cls[mask], minlength=256)
            spot_stats[spot["id"]] = {"points": int(mask.sum()), "kind": spot.get("kind", ""),
                                      "classes": {table.name(i): int(hist[i]) for i in np.flatnonzero(hist)}}

    classes = {}
    for class_id in [0, *class_ids, NEVER_CLASSIFIED_ID]:
        points = int(counts[class_id])
        if class_id == NEVER_CLASSIFIED_ID and points == 0:
            continue
        entry = {"id": class_id, "points": points, "share": points / n if n else 0.0}
        if class_id in comp:
            entry.update(comp[class_id])
        if points:
            entry["entropy_mean"] = float(entropy_sum[class_id] / points)
            entry["mixed_voxel_share"] = float(mixed_sum[class_id] / points)
            entry["salt_pepper_share"] = float(sp_count[class_id] / points)
        entry.update(score_stats.get(class_id, {}))
        if class_id in evidence_stats:
            entry["evidence"] = evidence_stats[class_id]
        classes[table.name(class_id)] = entry
    result = {
        "cloud": str(Path(cloud_path).resolve()), "project": str(project) if project else None,
        "class_set": class_set, "points": n, "settings": cfg,
        "global": {
            "unknown_share": float(counts[0] / n) if n else 0.0,
            "never_classified_share": float(counts[NEVER_CLASSIFIED_ID] / n) if n else 0.0,
            "classified_share": float(classified.mean()) if n else 0.0,
            "entropy_mean": float(point_entropy.mean()) if n else 0.0,
            "mixed_voxel_share": float(np.mean(point_entropy > 0.5)) if n else 0.0,
            "voxels_entropy_positive_share": float(np.mean(entropy > 0)),
            "salt_pepper_share": float(sp_flag.mean()) if n else 0.0,
            "salt_pepper_voxels": int(sp_voxel_flag.sum()),
            "components_total": int(len(comp_size)),
            "small_component_share": float(comp_size[comp_size < cfg["min_points"]].sum() / n) if n else 0.0,
        },
        "evidence": evidence_info,
        "classes": classes,
        "spots": spot_stats,
        "runtime_s": timings,
    }
    return result


def _fmt(value, pct=False, digits=3):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "-"
    if pct:
        return f"{100 * value:.1f}%"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def metrics_markdown(result: dict) -> str:
    g = result["global"]
    lines = [f"# Class metrics: {Path(result['cloud']).name}", "",
             f"- cloud: `{result['cloud']}`", f"- class set: {result['class_set']}, points {result['points']:,}",
             f"- settings: {result['settings']}",
             f"- unknown {_fmt(g['unknown_share'], True)}, never classified {_fmt(g['never_classified_share'], True)}, "
             f"salt-and-pepper {_fmt(g['salt_pepper_share'], True)}, mean entropy {_fmt(g['entropy_mean'])} bit, "
             f"small-component points {_fmt(g['small_component_share'], True)}",
             f"- runtime: {result['runtime_s']}", ""]
    has_ev = any("evidence" in entry for entry in result["classes"].values())
    has_sc = any("top1_conf_mean" in entry for entry in result["classes"].values())
    header = ["id", "class", "points", "share", "comps", "small comps", "small share", "largest", "entropy",
              "mixed", "salt&pepper"]
    if has_sc:
        header += ["conf", "low conf"]
    if has_ev:
        header += ["ratio p50", "ratio<0.3", "not top1", "unseen"]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, e in result["classes"].items():
        row = [str(e["id"]), name, _fmt(e["points"]), _fmt(e["share"], True), _fmt(e.get("components")),
               _fmt(e.get("small_components")), _fmt(e.get("small_share"), True), _fmt(e.get("largest_share"), True),
               _fmt(e.get("entropy_mean")), _fmt(e.get("mixed_voxel_share"), True),
               _fmt(e.get("salt_pepper_share"), True)]
        if has_sc:
            row += [_fmt(e.get("top1_conf_mean")), _fmt(e.get("low_conf_share"), True)]
        if has_ev:
            ev = e.get("evidence", {})
            row += [_fmt(ev.get("view_ratio", {}).get("p50")), _fmt(ev.get("low_ratio_share"), True),
                    _fmt(ev.get("not_top1_share"), True), _fmt(ev.get("unseen_share"), True)]
        lines.append("| " + " | ".join(row) + " |")
    if result.get("spots"):
        lines += ["", "## Spots", "", "| spot | kind | points | classes |", "|---|---|---|---|"]
        for spot_id, s in result["spots"].items():
            top = sorted(s["classes"].items(), key=lambda item: -item[1])[:6]
            lines.append(f"| {spot_id} | {s['kind']} | {s['points']:,} | "
                         + ", ".join(f"{k} {v:,}" for k, v in top) + " |")
    return "\n".join(lines) + "\n"


def write_metrics(result: dict, out_dir: Path, stem: str = "metrics") -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out_dir / f"{stem}.json", out_dir / f"{stem}.md"
    write_json(json_path, result)
    md_path.write_text(metrics_markdown(result), encoding="utf-8")
    return json_path, md_path


def compare_markdown(a: dict, b: dict, label_a: str = "A", label_b: str = "B") -> str:
    lines = [f"# Compare {label_a} -> {label_b}", "", f"- {label_a}: `{a['cloud']}` ({a['points']:,} points)",
             f"- {label_b}: `{b['cloud']}` ({b['points']:,} points)", ""]
    ga, gb = a["global"], b["global"]
    lines += ["| global | " + label_a + " | " + label_b + " | delta |", "|---|---|---|---|"]
    for key in ("unknown_share", "never_classified_share", "salt_pepper_share", "mixed_voxel_share",
                "small_component_share"):
        lines.append(f"| {key} | {_fmt(ga.get(key), True)} | {_fmt(gb.get(key), True)} | "
                     f"{_delta(ga.get(key), gb.get(key), True)} |")
    lines.append(f"| entropy_mean | {_fmt(ga.get('entropy_mean'))} | {_fmt(gb.get('entropy_mean'))} | "
                 f"{_delta(ga.get('entropy_mean'), gb.get('entropy_mean'))} |")
    lines += ["", "| class | points A | points B | delta | comps A->B | small share A->B | salt&pepper A->B | "
              "entropy A->B | ratio p50 A->B | not top1 A->B |", "|---|---|---|---|---|---|---|---|---|---|"]
    names = list(dict.fromkeys([*a["classes"], *b["classes"]]))
    for name in names:
        ea, eb = a["classes"].get(name, {}), b["classes"].get(name, {})
        pa, pb = ea.get("points", 0), eb.get("points", 0)
        rel = f"{(pb - pa) / pa * 100:+.1f}%" if pa else ("new" if pb else "-")
        ra = ea.get("evidence", {}).get("view_ratio", {}).get("p50")
        rb = eb.get("evidence", {}).get("view_ratio", {}).get("p50")
        lines.append(
            f"| {name} | {pa:,} | {pb:,} | {rel} | {_fmt(ea.get('components'))} -> {_fmt(eb.get('components'))} | "
            f"{_fmt(ea.get('small_share'), True)} -> {_fmt(eb.get('small_share'), True)} | "
            f"{_fmt(ea.get('salt_pepper_share'), True)} -> {_fmt(eb.get('salt_pepper_share'), True)} | "
            f"{_fmt(ea.get('entropy_mean'))} -> {_fmt(eb.get('entropy_mean'))} | {_fmt(ra)} -> {_fmt(rb)} | "
            f"{_fmt(ea.get('evidence', {}).get('not_top1_share'), True)} -> "
            f"{_fmt(eb.get('evidence', {}).get('not_top1_share'), True)} |")
    spots = sorted(set(a.get("spots", {})) | set(b.get("spots", {})))
    if spots:
        lines += ["", "## Spots", "", f"| spot | {label_a} | {label_b} |", "|---|---|---|"]
        for spot in spots:
            sa = a.get("spots", {}).get(spot, {}).get("classes", {})
            sb = b.get("spots", {}).get(spot, {}).get("classes", {})
            fa = ", ".join(f"{k} {v:,}" for k, v in sorted(sa.items(), key=lambda i: -i[1])[:4])
            fb = ", ".join(f"{k} {v:,}" for k, v in sorted(sb.items(), key=lambda i: -i[1])[:4])
            lines.append(f"| {spot} | {fa} | {fb} |")
    return "\n".join(lines) + "\n"


def _delta(a, b, pct=False):
    if a is None or b is None:
        return "-"
    return f"{(b - a) * 100:+.2f} pp" if pct else f"{b - a:+.3f}"


def load_metrics(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
