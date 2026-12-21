# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Measured 3D line segments (``<project>/lines3d/lines3d.npz``) as snap targets.

Contract (written by ``samcloud.lines3d``): ``endpoints`` (N, 2, 3) float64 in the file coordinates of the project's
classified cloud, ``direction`` (N, 3), ``length_m`` (N,), ``n_views`` (N,), ``reproj_px`` (N,), ``cloud_dist_m`` (N,)
(nan = unknown), ``class_a`` / ``class_b`` (N,) SAMcloud class ids of the two dominant classes within 15 cm (-1 = none)
and ``class_share_b`` (N,).  ``kind`` (N,) int64 boundary code of the class-aware filter (``samcloud.lines3d.boundaries``
``KIND_*``; -1 = unknown) and ``kind_share`` (N,) the share of supporting observations behind it.  Only ``endpoints`` is
required here; missing columns get permissive defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import logging
from pathlib import Path
from typing import Callable

import numpy as np

from samcloud.cad_snap.config import QualityGates

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Lines3D:
    """Line segments plus their quality columns; ``endpoints`` may be in any frame (see ``transformed``)."""

    endpoints: np.ndarray  # (N, 2, 3)
    n_views: np.ndarray
    reproj_px: np.ndarray
    cloud_dist_m: np.ndarray
    class_a: np.ndarray
    class_b: np.ndarray
    class_share_b: np.ndarray
    ids: np.ndarray
    # WP2 boundary classification (``samcloud.lines3d.boundaries.KIND_*``): -1 / 0.0 when the file predates it or the
    # kind was not measured.  Optional: None (the default) is filled with -1 / 0.0 per line in ``__post_init__``, so a
    # direct ``Lines3D(...)`` without them keeps working; nothing here filters on them.
    kind: np.ndarray | None = None  # int64
    kind_share: np.ndarray | None = None  # float64
    source: str = ""
    # Coordinate frame of ``endpoints`` from ``lines3d.json`` "frame_kind": "lv95" | "cloud_file" | an explicit CRS key;
    # empty = unknown (the adapters then skip snapping instead of guessing).
    frame_kind: str = ""
    # Meaning of class_a / class_b: "samcloud_id" (scalar class ids of the project's class list, what samcloud.lines3d
    # writes) or "las_code" (Cyclone / LAS codes, what the snap rules use).  See ``with_class_codes``.
    class_space: str = "las_code"
    class_set: str = ""

    def __post_init__(self) -> None:
        count = len(self.endpoints)
        if self.kind is None:
            object.__setattr__(self, "kind", np.full(count, -1, dtype=np.int64))
        if self.kind_share is None:
            object.__setattr__(self, "kind_share", np.zeros(count, dtype=np.float64))

    def __len__(self) -> int:
        return int(len(self.endpoints))

    @property
    def length(self) -> np.ndarray:
        return np.linalg.norm(self.endpoints[:, 1] - self.endpoints[:, 0], axis=1) if len(self) else np.zeros(0)

    def subset(self, mask: np.ndarray) -> "Lines3D":
        keep = np.asarray(mask)
        return replace(
            self, endpoints=self.endpoints[keep], n_views=self.n_views[keep], reproj_px=self.reproj_px[keep],
            cloud_dist_m=self.cloud_dist_m[keep], class_a=self.class_a[keep], class_b=self.class_b[keep],
            class_share_b=self.class_share_b[keep], ids=self.ids[keep], kind=self.kind[keep], kind_share=self.kind_share[keep],
        )

    def transformed(self, transform: Callable[[np.ndarray], np.ndarray]) -> "Lines3D":
        """Endpoints mapped by ``transform`` ((M, 3) -> (M, 3)), e.g. ``Frame.to_local`` or ``LocalFrame.from_lv95``."""
        if not len(self):
            return self
        flat = np.asarray(transform(self.endpoints.reshape(-1, 3)), dtype=np.float64).reshape(-1, 2, 3)
        return replace(self, endpoints=flat)


def lines_from_arrays(endpoints: np.ndarray, **columns: np.ndarray) -> Lines3D:
    """Build ``Lines3D`` from arrays (tests, converters); missing columns get permissive defaults."""
    ends = np.asarray(endpoints, dtype=np.float64).reshape(-1, 2, 3)
    count = len(ends)

    def column(name: str, default: float, dtype: type) -> np.ndarray:
        value = columns.get(name)
        if value is None:
            return np.full(count, default, dtype=dtype)
        array = np.asarray(value, dtype=dtype).reshape(-1)
        if len(array) != count:
            raise ValueError(f"lines3d column {name!r} has {len(array)} rows, expected {count}")
        return array

    return Lines3D(
        endpoints=ends, n_views=column("n_views", 99, np.int64), reproj_px=column("reproj_px", 0.0, np.float64),
        cloud_dist_m=column("cloud_dist_m", np.nan, np.float64), class_a=column("class_a", -1, np.int64),
        class_b=column("class_b", -1, np.int64), class_share_b=column("class_share_b", 0.0, np.float64),
        ids=column("ids", 0, np.int64) if "ids" in columns else np.arange(count, dtype=np.int64),
        kind=column("kind", -1, np.int64), kind_share=column("kind_share", 0.0, np.float64),
        source=str(columns.get("source", "")) if isinstance(columns.get("source"), str) else "",
        frame_kind=str(columns.get("frame_kind", "")) if isinstance(columns.get("frame_kind"), str) else "",
        class_space=str(columns.get("class_space", "las_code")) if isinstance(columns.get("class_space"), str) else "las_code",
        class_set=str(columns.get("class_set", "")) if isinstance(columns.get("class_set"), str) else "",
    )


def load_lines3d(path: Path | str) -> Lines3D | None:
    """Read a contract npz; None (logged) when the file is missing or unreadable, so snapping is skipped silently."""
    source = Path(path)
    if not source.is_file():
        _LOGGER.info("cad_snap: no 3D lines at %s, snapping skipped", source)
        return None
    try:
        with np.load(source, allow_pickle=False) as data:
            if "endpoints" not in data.files:
                _LOGGER.warning("cad_snap: %s has no 'endpoints' array, snapping skipped", source)
                return None
            columns = {name: data[name] for name in ("n_views", "reproj_px", "cloud_dist_m", "class_a", "class_b", "class_share_b", "kind", "kind_share") if name in data.files}
            lines = lines_from_arrays(data["endpoints"], **columns)
    except (OSError, ValueError) as error:
        _LOGGER.warning("cad_snap: %s could not be read (%s), snapping skipped", source, error)
        return None
    meta = _read_meta(source)
    space = meta.get("class_id_space")
    return replace(lines, source=str(source), frame_kind=read_frame_kind(source),
                   class_space=space.strip() if isinstance(space, str) and space.strip() else "samcloud_id",
                   class_set=str(meta.get("class_set") or ""))


def _read_meta(npz_path: Path | str) -> dict:
    meta = Path(npz_path).with_name("lines3d.json")
    if not meta.is_file():
        return {}
    try:
        data = json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def read_frame_kind(npz_path: Path | str) -> str:
    """Top-level string "frame_kind" of the ``lines3d.json`` beside the npz ("" when missing, unreadable or not a string)."""
    value = _read_meta(npz_path).get("frame_kind")
    return value.strip() if isinstance(value, str) else ""


LAS_CODE_SPACES = {"las_code", "las", "cyclone", "cyclone_code", "code"}
SAMCLOUD_ID_SPACES = {"samcloud_id", "scalar_id", "class_id", "id"}


def project_class_codes(project_dir: Path | str, class_set: str = "") -> np.ndarray | None:
    """LAS code per scalar class id of the project's classified cloud (profile of classified.ply; fallback: the class set's
    ``las_codes`` in config/classes.json).  None when neither is available."""
    ply = Path(project_dir) / "products" / "classified" / "classified.ply"
    if ply.is_file():
        try:
            from samcloud.dxf.las_source import classified_ply_source

            source = classified_ply_source(ply)
            codes = np.asarray(source.profile.codes_for_scalar_classes(), dtype=np.int64)
            if len(codes):
                return codes
            class_set = class_set or str(getattr(source, "class_set", "") or "")
        except Exception:  # noqa: BLE001 - fall back to the class list
            pass
    if class_set:
        try:
            from samcloud.core.paths import CONFIG_DIRECTORY

            table = json.loads((CONFIG_DIRECTORY / "classes.json").read_text(encoding="utf-8"))
            codes = table.get("las_codes", {}).get(class_set)
            if codes:
                return np.asarray(codes, dtype=np.int64)
        except (OSError, ValueError):
            return None
    return None


def with_class_codes(lines: Lines3D, project_dir: Path | str) -> tuple[Lines3D | None, str]:
    """Lines whose class_a / class_b are LAS codes (the space of the snap rules).  Scalar ids are mapped with the project's
    class list (id 0 = unknown and unmapped ids -> -1).  (None, reason) when the ids cannot be mapped."""
    space = (lines.class_space or "").strip().lower()
    if space in LAS_CODE_SPACES:
        return lines, "las_code"
    if space not in SAMCLOUD_ID_SPACES:
        return None, f"unknown class_id_space {lines.class_space!r}"
    codes = project_class_codes(project_dir, lines.class_set)
    if codes is None:
        return None, "class ids cannot be mapped (no classified.ply profile / class list)"

    def convert(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.int64)
        out = np.full(values.shape, -1, dtype=np.int64)
        valid = (values >= 1) & (values < len(codes))
        out[valid] = codes[values[valid]]
        out[(out == 255) | (out <= 0)] = -1
        return out

    return replace(lines, class_a=convert(lines.class_a), class_b=convert(lines.class_b), class_space="las_code"), f"samcloud_id -> las_code ({len(codes)} classes)"


def quality_mask(lines: Lines3D, gates: QualityGates, metres_per_unit: float = 1.0) -> tuple[np.ndarray, dict[str, int]]:
    """Lines passing the quality gates and the rejection counts per gate (a line counts once, first failed gate)."""
    count = len(lines)
    keep = np.ones(count, dtype=bool)
    counts: dict[str, int] = {}

    def gate(name: str, failed: np.ndarray) -> None:
        new = failed & keep
        counts[name] = int(new.sum())
        keep[new] = False

    gate("non_finite", ~np.isfinite(lines.endpoints.reshape(count, -1)).all(axis=1) if count else np.zeros(0, bool))
    gate("short", lines.length * metres_per_unit < gates.min_length_m)
    gate("views", lines.n_views < gates.min_views)
    gate("reprojection", ~(lines.reproj_px <= gates.max_reproj_px))
    unknown = ~np.isfinite(lines.cloud_dist_m)
    far = np.where(unknown, not gates.allow_unknown_cloud_dist, lines.cloud_dist_m > gates.max_cloud_dist_m)
    gate("cloud_distance", far.astype(bool))
    return keep, counts
