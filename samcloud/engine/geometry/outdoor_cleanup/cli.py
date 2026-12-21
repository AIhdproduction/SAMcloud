# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Command line: run the geometric refinement with the outdoor cleanup chain on a finished project.

    python -m samcloud.engine.geometry.outdoor_cleanup --project <project> --out-dir <dir> \
        [--config geometry.yml] [--steps lawn_segments terrain_manhole ...] [--classes-json classes.json]

The refinement input of the project (``products/classified/classified_raw.ply(.gz)`` and
``classified_scores.npz(.gz)``) is refined again with the chain switched on (the section's master switch is
ignored here; the steps run as their ``enabled`` flags or ``--steps`` say). The project is never modified.
``--out-dir`` receives:

- ``classified_refined.ply``: the refinement output on the refinement input points (x, y, z, rgb, scalar_class),
- ``classified.ply``: the project's ``products/classified/classified.ply`` with every PLY property kept and only
  the class replaced (labels mapped by exact position; the pipeline may drop a few points after the refinement),
- ``geometry_summary.json`` (refinement summary incl. the ``outdoor_cleanup`` step report) and
  ``outdoor_cleanup.json`` (inputs, mapping check, step report).

Without ``--config`` the global ``config/geometry.yml`` plus the optional ``SAMCLOUD_CONFIG_OVERLAY`` is used.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import io
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2", "ushort": "u2",
    "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4", "float": "f4", "float32": "f4",
    "double": "f8", "float64": "f8",
}


def _existing(path: Path) -> Path | None:
    for candidate in (path, Path(f"{path}.gz")):
        if candidate.is_file():
            return candidate
    return None


def _parse_header(raw: bytes) -> tuple[np.dtype, int, int, bool]:
    """(vertex dtype, vertex count, header length in bytes, vertex is the only non-empty element)."""
    end = raw.find(b"end_header")
    if not raw.startswith(b"ply") or end < 0:
        raise ValueError("not a binary PLY")
    header_len = raw.index(b"\n", end) + 1
    fmt, elements, current = None, [], None
    for line in raw[:header_len].decode("ascii", errors="replace").splitlines():
        words = line.split()
        if not words or words[0] in ("comment", "obj_info"):
            continue
        if words[0] == "format":
            fmt = words[1]
        elif words[0] == "element":
            current = [words[1], int(words[2]), []]
            elements.append(current)
        elif words[0] == "property" and current is not None:
            if words[1] == "list":
                raise ValueError("list properties are not supported")
            current[2].append((words[2], words[1]))
    if fmt not in ("binary_little_endian", "binary_big_endian") or not elements or elements[0][0] != "vertex":
        raise ValueError("expected a binary PLY whose first element is vertex")
    order = "<" if fmt == "binary_little_endian" else ">"
    dtype = np.dtype([(name, order + _PLY_TYPES[kind]) for name, kind in elements[0][2]])
    only_vertex = all(count == 0 for _name, count, _props in elements[1:])
    return dtype, int(elements[0][1]), header_len, only_vertex


def read_ply(path: Path) -> tuple[np.ndarray, bytes, bool]:
    """(vertex structured array, header bytes, vertex is the only element) of a .ply or .ply.gz file."""
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as handle:
            raw = handle.read()
        dtype, count, header_len, only = _parse_header(raw[:65536])
        data = np.frombuffer(raw, dtype=dtype, count=count, offset=header_len).copy()
        return data, raw[:header_len], only
    with open(path, "rb") as handle:
        head = handle.read(65536)
        dtype, count, header_len, only = _parse_header(head)
        handle.seek(header_len)
        data = np.fromfile(handle, dtype=dtype, count=count)
    if len(data) != count:
        raise ValueError(f"truncated PLY: {path}")
    return data, head[:header_len], only


def read_npz(path: Path) -> dict[str, np.ndarray]:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as handle:
            buffer = io.BytesIO(handle.read())
        with np.load(buffer) as archive:
            return {name: archive[name] for name in archive.files}
    with np.load(path) as archive:
        return {name: archive[name] for name in archive.files}


def _temporary(target: Path) -> Path:
    handle, name = tempfile.mkstemp(prefix=f".{target.stem}.cleanup_", suffix=target.suffix, dir=target.parent)
    os.close(handle)
    return Path(name)


@contextlib.contextmanager
def _atomic_target(target: Path):
    """Yield a temp path; replace ``target`` on success, unlink only that temp file on any error."""
    temporary = _temporary(target)
    try:
        yield temporary
        os.replace(temporary, target)
    except BaseException:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


def write_ply_atomic(target: Path, header: bytes, data: np.ndarray) -> None:
    with _atomic_target(target) as temporary:
        with open(temporary, "wb") as handle:
            handle.write(header)
            data.tofile(handle)


def write_text_atomic(target: Path, text: str) -> None:
    with _atomic_target(target) as temporary:
        temporary.write_text(text, encoding="utf-8")


def _class_field(data: np.ndarray) -> str:
    return next(name for name in ("scalar_class", "class", "classification") if name in data.dtype.names)


def map_to_product(refined_xyz: np.ndarray, refined_labels: np.ndarray, product: np.ndarray) -> tuple[np.ndarray, dict]:
    """Labels for the product's points: identical point sets copy directly, otherwise exact-position matching."""
    pxyz = np.stack([product["x"], product["y"], product["z"]], axis=1).astype(np.float32)
    if len(pxyz) == len(refined_xyz) and np.array_equal(pxyz, refined_xyz):
        return refined_labels.copy(), {"method": "identical point set", "points": int(len(pxyz))}
    from scipy.spatial import cKDTree

    dist, index = cKDTree(refined_xyz.astype(np.float64)).query(pxyz.astype(np.float64), k=1, workers=-1)
    return refined_labels[index], {"method": "nearest refined point", "points": int(len(pxyz)),
                                   "refined_points": int(len(refined_xyz)), "max_distance_m": float(dist.max()),
                                   "points_farther_than_1mm": int((dist > 1e-3).sum())}


def build_parser() -> argparse.ArgumentParser:
    from samcloud.engine.geometry.outdoor_cleanup.chain import STEP_ORDER

    parser = argparse.ArgumentParser(prog="python -m samcloud.engine.geometry.outdoor_cleanup",
                                     description=__doc__.split("\n")[0])
    parser.add_argument("--project", type=Path, help="project folder (inputs from products/classified)")
    parser.add_argument("--input", type=Path, help="refinement input PLY (default: <project>/.../classified_raw.ply[.gz])")
    parser.add_argument("--scores", type=Path, help="score NPZ (default: <project>/.../classified_scores.npz[.gz])")
    parser.add_argument("--product", type=Path, help="product cloud to map onto (default: <project>/.../classified.ply)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="geometry.yml (default: config/geometry.yml + overlay)")
    parser.add_argument("--classes-json", type=Path)
    parser.add_argument("--class-set", default="outdoor")
    parser.add_argument("--steps", nargs="+", choices=STEP_ORDER, help="run exactly these steps")
    return parser


def main(argv: list[str] | None = None) -> int:
    from samcloud.core.configuration import load_global_config
    from samcloud.core.paths import CONFIG_DIRECTORY
    from samcloud.engine.geometry import refine
    from samcloud.engine.geometry.outdoor_cleanup.chain import STEP_ORDER
    from samcloud.engine.geometry.outdoor_cleanup.config import SECTION

    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    classified = args.project / "products" / "classified" if args.project else None
    raw_path = args.input or (classified and _existing(classified / "classified_raw.ply"))
    if raw_path is None or not Path(raw_path).is_file():
        raise SystemExit("no refinement input: give --input or a --project with products/classified/classified_raw.ply[.gz]")
    raw_path = Path(raw_path)
    scores_path = args.scores or (classified and _existing(classified / "classified_scores.npz"))
    product_path = args.product or (classified / "classified.ply" if classified else None)
    out_dir = args.out_dir
    if out_dir.resolve() in {raw_path.resolve().parent, *([Path(product_path).resolve().parent] if product_path else [])}:
        raise SystemExit("--out-dir must differ from the input folder (inputs are never overwritten)")
    out_dir.mkdir(parents=True, exist_ok=True)

    config = refine.load_config(args.config) if args.config else load_global_config("geometry.yml")
    section = dict(config.get(SECTION) or {})
    if args.steps is not None:
        for name in STEP_ORDER:
            value = section.get(name)
            value = dict(value) if isinstance(value, dict) else {}
            value["enabled"] = name in args.steps
            section[name] = value
    config = {**config, SECTION: section}
    classes_json = args.classes_json or CONFIG_DIRECTORY / "classes.json"
    id_to_name, name_to_id = refine.class_name_mapping(classes_json, args.class_set)

    print(f"Reading {raw_path} ...", flush=True)
    raw, raw_header, _ = read_ply(raw_path)
    xyz = np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(np.float32)
    rgb = np.stack([raw["red"], raw["green"], raw["blue"]], axis=1).astype(np.uint8)
    class_ids = np.array(raw[_class_field(raw)], dtype=np.uint8, copy=True)
    del raw
    scores = None
    if scores_path is not None and Path(scores_path).is_file():
        arrays = read_npz(Path(scores_path))
        required = ("top1_class", "top1_conf", "top2_class", "top2_conf", "view_count")
        if all(name in arrays and len(arrays[name]) == len(xyz) for name in required):
            scores = {name: arrays[name] for name in required}
        del arrays
    refined, summary = refine.refine_classification(xyz, class_ids, config, id_to_name, name_to_id, scores, rgb=rgb,
                                                    outdoor_cleanup=True)
    summary["effective_config"] = config
    from samcloud.engine.ply_io import write_classified_ply

    target = out_dir / "classified_refined.ply"
    with _atomic_target(target) as temporary:
        write_classified_ply(temporary, xyz, rgb, refined)
    report: dict = {"inputs": {"refinement_input": str(raw_path), "scores": None if scores is None else str(scores_path),
                               "config": str(args.config) if args.config else "config/geometry.yml (+ overlay)",
                               "product": None},
                    "points": int(len(xyz)), "outdoor_cleanup": summary.get("outdoor_cleanup")}
    if product_path is not None and Path(product_path).is_file():
        product, header, only_vertex = read_ply(Path(product_path))
        labels, mapping = map_to_product(xyz, refined, product)
        field = _class_field(product)
        mapping["changed_vs_product"] = int(np.count_nonzero(product[field] != labels))
        product = product.copy()
        product[field] = labels
        if only_vertex:
            write_ply_atomic(out_dir / "classified.ply", header, product)
        else:
            mapping["skipped"] = "product PLY has further elements; classified.ply not written"
        report["inputs"]["product"] = str(product_path)
        report["product_mapping"] = mapping
    write_text_atomic(out_dir / "geometry_summary.json", json.dumps(summary, indent=2, default=str))
    report["seconds_total_with_io"] = round(time.perf_counter() - started, 1)
    write_text_atomic(out_dir / "outdoor_cleanup.json", json.dumps(report, indent=2, default=str))
    changed = int(np.count_nonzero(class_ids != refined))
    print(f"Outdoor cleanup: {len(xyz):,} points, {changed:,} labels differ from the refinement input, "
          f"{report['seconds_total_with_io']:.1f} s -> {out_dir}")
    return 0
