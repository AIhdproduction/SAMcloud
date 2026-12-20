# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Degrade a benchmark shadow on purpose (targeted wall loss + stratified subsampling).

The benchmark shadows (``*_bench``) are copies of the reference projects.  A degraded shadow is a
second copy below an A/B root whose classified cloud has fewer points but keeps every PLY property
(``instance_id``, ``fine_term``, colours).  It is used as the "worse input" half of an A/B run and is
labelled with a ``*_degraded`` suffix.

Only shadows are written.  The source project is read only and never modified; the binding path
guard refuses anything that does not end with ``_bench``/``_degraded`` and refuses write targets
inside the live install (``D:/SAMcloud``).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from samcloud.engine.profiles.cloud_io import read_cloud, write_cloud
from samcloud.tools.class_audit.common import write_json

REPO_ROOT = Path(__file__).resolve().parents[2]

SHADOW_SUFFIXES = ("_bench", "_degraded")
WALL_CLASS = 2
LIVE_PROJECTS = Path("D:/SAMcloud/projects")
_LIVE_ROOT = Path("D:/SAMcloud")
_Z_BAND = (0.3, 2.0)
_SIDECARS = ("instances.json", "fine_labels.json")

#: ``create_degraded_shadow`` accepts ``*_degraded`` and ``*_bench`` names (unlike validate_bench_name).
_SHADOW_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*_(?:bench|degraded)$")


# --------------------------------------------------------------------------- path guard
def _has_shadow_suffix(name: str) -> bool:
    return any(str(name).endswith(suffix) for suffix in SHADOW_SUFFIXES)


def _project_root_for(path: Path | str) -> Path:
    """The closest ancestor (or the path itself) whose name ends with a shadow suffix."""
    path = Path(path)
    if _has_shadow_suffix(path.name):
        return path
    for parent in path.parents:
        if _has_shadow_suffix(parent.name):
            return parent
    raise ValueError(
        f"path is not inside a *{'/*'.join(s.lstrip('_') for s in SHADOW_SUFFIXES)} project: {path}"
    )


def _cloud_path(project_or_file: Path | str) -> Path:
    """``<project>/products/classified/classified.ply`` for a project dir, the file itself for ``*.ply``."""
    path = Path(project_or_file)
    if path.is_dir():
        return path / "products" / "classified" / "classified.ply"
    if path.suffix.lower() == ".ply":
        return path
    return path / "products" / "classified" / "classified.ply"


def validate_shadow_path(
    path: Path | str, *, role: str = "target", allow_degraded: bool = True
) -> Path:
    """Return the resolved project root when ``path`` is a valid shadow write target (or read source).

    ``role="source"`` requires a ``*_bench`` project and may be under the live install (read allowed).
    ``role="target"`` requires ``*_bench`` or, when ``allow_degraded``, ``*_degraded`` and refuses
    anything below ``D:/SAMcloud`` (or ``D:/SAMcloud/projects``).
    """
    if role not in ("source", "target"):
        raise ValueError(f"role must be 'source' or 'target': {role!r}")

    resolved = Path(path).resolve()
    root = _project_root_for(resolved).resolve()
    name = root.name

    if role == "source":
        if not name.endswith("_bench"):
            raise ValueError(f"source project must end with '_bench': {root}")
        return root

    suffixes = ("_bench", "_degraded") if allow_degraded else ("_bench",)
    if not any(name.endswith(suffix) for suffix in suffixes):
        allowed = " or ".join(repr(suffix) for suffix in suffixes)
        raise ValueError(f"write target project must end with {allowed}: {root}")

    live_root = _LIVE_ROOT.resolve()
    live_projects = LIVE_PROJECTS.resolve()
    if resolved.is_relative_to(live_root) or resolved.is_relative_to(live_projects):
        raise ValueError(f"refusing to write under the live install: {resolved}")
    return root


def _validate_shadow_name(name: str) -> str:
    text = str(name or "").strip()
    if not _SHADOW_NAME.fullmatch(text) or text in {".", ".."}:
        raise ValueError(
            "degraded shadow names must end with '_degraded' (or '_bench') and contain no path "
            f"separators: {name!r}"
        )
    return text


# --------------------------------------------------------------------------- degradation
def _validate_share(value: float, name: str) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1: {value}")
    return value


def _wall_band_mask(
    vertex: np.ndarray, *, wall_class: int = WALL_CLASS, z_band=_Z_BAND
) -> np.ndarray:
    z = np.asarray(vertex["z"])
    return (
        (np.asarray(vertex["scalar_class"]) == wall_class)
        & (z > z_band[0])
        & (z < z_band[1])
    )


def _counts(vertex: np.ndarray) -> dict[str, int]:
    classes, counts = np.unique(np.asarray(vertex["scalar_class"]), return_counts=True)
    return {str(int(value)): int(count) for value, count in zip(classes, counts)}


def _wall_band_count(
    vertex: np.ndarray, *, wall_class: int = WALL_CLASS, z_band=_Z_BAND
) -> int:
    return int(
        np.count_nonzero(_wall_band_mask(vertex, wall_class=wall_class, z_band=z_band))
    )


def degrade_array(
    vertex: np.ndarray,
    *,
    keep: float = 0.25,
    wall_drop: float = 0.6,
    seed: int = 17,
    wall_class: int = WALL_CLASS,
    z_band=_Z_BAND,
) -> np.ndarray:
    """Return a degraded copy of ``vertex`` (never mutates it).

    Step 1 drops a random ``wall_drop`` share of the wall points strictly inside ``z_band``.  Step 2
    keeps ``keep`` per class (at least one point, capped at the class size), preserving row order.
    """
    names = vertex.dtype.names or ()
    missing = [name for name in ("x", "y", "z", "scalar_class") if name not in names]
    if missing:
        raise ValueError(f"degrade_array needs properties {missing}: {names}")

    keep = _validate_share(keep, "keep")
    wall_drop = _validate_share(wall_drop, "wall_drop")

    labels = np.asarray(vertex["scalar_class"])
    rng = np.random.default_rng(seed)
    survives = np.ones(len(vertex), dtype=bool)

    if wall_drop > 0.0:
        band = np.flatnonzero(
            _wall_band_mask(vertex, wall_class=wall_class, z_band=z_band)
        )
        drop_count = int(round(len(band) * wall_drop))
        if drop_count:
            survives[rng.choice(band, size=drop_count, replace=False)] = False

    survivors = np.flatnonzero(survives)
    survivor_labels = labels[survivors]
    kept: list[np.ndarray] = []
    for cls in np.unique(survivor_labels):
        members = survivors[survivor_labels == cls]
        take = min(len(members), max(1, int(round(len(members) * keep))))
        kept.append(rng.choice(members, size=take, replace=False))

    indices = np.sort(np.concatenate(kept)) if kept else np.empty(0, dtype=np.int64)
    return vertex[indices]


def _manifest(
    vertex_before: np.ndarray,
    vertex_after: np.ndarray,
    *,
    source: Path,
    target: Path,
    keep: float,
    wall_drop: float,
    seed: int,
) -> dict:
    return {
        "source": str(source),
        "target": str(target),
        "source_points": int(len(vertex_before)),
        "target_points": int(len(vertex_after)),
        "keep": float(keep),
        "wall_drop": float(wall_drop),
        "seed": int(seed),
        "class_counts_before": _counts(vertex_before),
        "class_counts_after": _counts(vertex_after),
        "wall_band_before": _wall_band_count(vertex_before),
        "wall_band_after": _wall_band_count(vertex_after),
    }


def _write_manifest(project: Path, manifest: dict) -> Path:
    path = Path(project) / "reports" / "bench" / "degraded.json"
    write_json(path, manifest)
    return path


def degrade_classified_cloud(
    source: Path | str,
    target: Path | str,
    *,
    keep: float = 0.25,
    wall_drop: float = 0.6,
    seed: int = 17,
) -> dict:
    """Degrade ``source``'s classified cloud into ``target``; returns the manifest and copies sidecars."""
    source_root = validate_shadow_path(source, role="source")
    target_root = validate_shadow_path(target, role="target")
    if target_root == source_root or target_root.is_relative_to(source_root):
        raise ValueError(
            f"target must not be the source or inside it: {target_root} / {source_root}"
        )

    source_file = _cloud_path(Path(source).resolve())
    target_file = _cloud_path(Path(target).resolve())
    if not source_file.is_file():
        raise FileNotFoundError(f"classified cloud does not exist: {source_file}")

    before = read_cloud(source_file)
    after = degrade_array(before, keep=keep, wall_drop=wall_drop, seed=seed)
    write_cloud(target_file, after)

    for name in _SIDECARS:
        sidecar = source_file.parent / name
        if sidecar.is_file():
            target_sidecar = target_file.parent / name
            target_sidecar.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sidecar, target_sidecar)

    manifest = _manifest(
        before,
        after,
        source=source_root,
        target=target_root,
        keep=keep,
        wall_drop=wall_drop,
        seed=seed,
    )
    _write_manifest(target_root, manifest)
    return manifest


def _degrade_in_place(
    project: Path | str, *, keep: float = 0.25, wall_drop: float = 0.6, seed: int = 17
) -> dict:
    """Read ``<project>/products/classified/classified.ply``, degrade it and write it back (atomic)."""
    project = Path(project).resolve()
    cloud = project / "products" / "classified" / "classified.ply"
    if not cloud.is_file():
        raise FileNotFoundError(f"classified cloud does not exist: {cloud}")

    before = read_cloud(cloud)
    after = degrade_array(before, keep=keep, wall_drop=wall_drop, seed=seed)
    write_cloud(cloud, after)

    manifest = _manifest(
        before,
        after,
        source=project,
        target=project,
        keep=keep,
        wall_drop=wall_drop,
        seed=seed,
    )
    _write_manifest(project, manifest)
    return manifest


def create_degraded_shadow(
    source_shadow: Path | str,
    name: str,
    *,
    ab_root: Path | str,
    keep: float = 0.25,
    wall_drop: float = 0.6,
    seed: int = 17,
    log=print,
) -> dict:
    """Copy ``source_shadow`` below ``ab_root`` as ``name`` and degrade the copy in place."""
    source = Path(source_shadow).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"source shadow project does not exist: {source}")
    source_root = validate_shadow_path(source, role="source")
    if source_root != source:
        raise ValueError(
            f"source must be the *_bench project directory itself: {source}"
        )
    name = _validate_shadow_name(name)

    ab_root = Path(ab_root).resolve()
    target = (ab_root / name).resolve()
    if target.parent != ab_root:
        raise ValueError(f"refusing to write outside the A/B root: {target}")
    validate_shadow_path(target, role="target")
    if target.exists():
        raise FileExistsError(f"shadow {target} exists already; choose another name")
    if target == source or target.is_relative_to(source):
        raise ValueError("a shadow must not live inside its source project")

    from samcloud.tools.class_audit.shadow import create_shadow

    info = create_shadow(source, name, ab_root=ab_root, log=log)
    manifest = _degrade_in_place(target, keep=keep, wall_drop=wall_drop, seed=seed)
    manifest["shadow"] = str(target)
    manifest["status"] = "created"
    manifest["setup"] = info
    _write_manifest(target, manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create a degraded copy of a *_bench shadow (targeted wall loss + subsampling)"
    )
    parser.add_argument(
        "--source", required=True, help="existing *_bench project shadow"
    )
    parser.add_argument(
        "--name", required=True, help="new shadow name ending in _degraded (or _bench)"
    )
    parser.add_argument(
        "--ab-root",
        default=str(REPO_ROOT / "projects"),
        help="directory that receives the new shadow (default: <repo>/projects)",
    )
    parser.add_argument(
        "--keep", type=float, default=0.25, help="overall keep share per class"
    )
    parser.add_argument(
        "--wall-drop",
        type=float,
        default=0.6,
        help="share of in-band wall points to drop",
    )
    parser.add_argument("--seed", type=int, default=17, help="random seed")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = create_degraded_shadow(
            args.source,
            args.name,
            ab_root=args.ab_root,
            keep=args.keep,
            wall_drop=args.wall_drop,
            seed=args.seed,
        )
    except Exception as error:  # noqa: BLE001 - CLI reports the failure instead of a traceback
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(json.dumps(manifest, indent=2, default=str))
    return 0


__all__ = [
    "LIVE_PROJECTS",
    "SHADOW_SUFFIXES",
    "WALL_CLASS",
    "create_degraded_shadow",
    "degrade_array",
    "degrade_classified_cloud",
    "main",
    "validate_shadow_path",
]


if __name__ == "__main__":
    raise SystemExit(main())
