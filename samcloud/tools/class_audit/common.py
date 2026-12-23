# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Shared I/O for the class audit: clouds, class tables, project layout, visibility files."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
UNKNOWN_COLOUR = (120, 120, 120)
NEVER_COLOUR = (20, 20, 20)
NEVER_CLASSIFIED_ID = 255
# Audit-render colour overrides by class name (see audit_palette_proposal.json); min deltaE76 14.8 outdoor.
AUDIT_COLOUR_OVERRIDES: dict[str, dict[str, str]] = {
    "outdoor": {
        "manhole": "#1E90FF",
        "stairs": "#7FFF00",
        "fence": "#00FA9A",
        "tree trunk": "#000000",
        "steel structure": "#DC143C",
    },
}

_PLY_TYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


class Timer:
    """Tiny wall-clock helper: ``with Timer() as t: ...; t.seconds``."""

    def __enter__(self):
        self.start = time.perf_counter()
        self.seconds = 0.0
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.start
        return False


# --------------------------------------------------------------------------- clouds
@dataclass
class Cloud:
    path: Path
    xyz: np.ndarray  # (N, 3) float32
    cls: np.ndarray  # (N,) uint8, 0 unknown, 255 never classified
    rgb: np.ndarray | None = None  # (N, 3) uint8
    instance_id: np.ndarray | None = None
    fine_term: np.ndarray | None = None
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.cls)


def _ply_header(path: Path) -> tuple[int, str, list[tuple[str, str, int]], int]:
    """(header length, format, [(element, ...)], vertex count) of a binary PLY."""
    with open(path, "rb") as handle:
        if handle.readline().strip() != b"ply":
            raise ValueError(f"Not a PLY file: {path}")
        fmt, props, count, element = None, [], 0, None
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f"PLY header without end_header: {path}")
            words = line.decode("ascii", errors="replace").split()
            if not words or words[0] in ("comment", "obj_info"):
                continue
            if words[0] == "end_header":
                break
            if words[0] == "format":
                fmt = words[1]
            elif words[0] == "element":
                element = words[1]
                if element == "vertex":
                    count = int(words[2])
            elif words[0] == "property" and element == "vertex":
                if words[1] == "list":
                    raise ValueError(f"List properties are not supported: {path}")
                props.append((words[2], words[1]))
        return handle.tell(), fmt, props, count


def ply_dtype(path: Path) -> tuple[np.dtype, int, int]:
    header, fmt, props, count = _ply_header(Path(path))
    if fmt not in ("binary_little_endian", "binary_big_endian"):
        raise ValueError(f"Only binary PLY is supported: {path}")
    order = "<" if fmt == "binary_little_endian" else ">"
    return (
        np.dtype([(name, order + _PLY_TYPES[kind]) for name, kind in props]),
        header,
        count,
    )


def read_cloud(path: Path | str, *, need_rgb: bool = True) -> Cloud:
    """Read a classified PLY (``scalar_class`` or ``class``; optional instance_id / fine_term)."""
    path = Path(path)
    dtype, header, count = ply_dtype(path)
    with open(path, "rb") as handle:
        handle.seek(header)
        data = np.fromfile(handle, dtype=dtype, count=count)
    if len(data) != count:
        raise ValueError(f"Truncated PLY: {path}")
    names = dtype.names or ()
    xyz = np.empty((count, 3), dtype=np.float32)
    for axis, name in enumerate("xyz"):
        xyz[:, axis] = data[name]
    cls_name = next(
        (name for name in ("scalar_class", "class", "classification") if name in names),
        None,
    )
    cls = (
        np.array(data[cls_name], dtype=np.uint8)
        if cls_name
        else np.zeros(count, dtype=np.uint8)
    )
    rgb = None
    if need_rgb and all(name in names for name in ("red", "green", "blue")):
        rgb = np.stack([data["red"], data["green"], data["blue"]], axis=1).astype(
            np.uint8
        )
    cloud = Cloud(
        path,
        xyz,
        cls,
        rgb,
        np.array(data["instance_id"], dtype=np.uint32)
        if "instance_id" in names
        else None,
        np.array(data["fine_term"], dtype=np.uint8) if "fine_term" in names else None,
    )
    cloud.extra["has_class"] = cls_name is not None
    return cloud


def write_cloud(
    path: Path, xyz: np.ndarray, cls: np.ndarray, rgb: np.ndarray | None = None
) -> None:
    """Minimal classified PLY writer (used by tests and synthetic data)."""
    dtype = [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
        ("scalar_class", "u1"),
    ]
    data = np.empty(len(xyz), dtype=dtype)
    data["x"], data["y"], data["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if rgb is None:
        rgb = np.full((len(xyz), 3), 200, dtype=np.uint8)
    data["red"], data["green"], data["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    data["scalar_class"] = cls
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(xyz)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property uchar scalar_class\nend_header\n"
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(header.encode("ascii"))
        data.tofile(handle)


# --------------------------------------------------------------------------- classes
@dataclass
class ClassTable:
    class_set: str
    names: list[str]  # index i-1 = class id i
    colours: np.ndarray  # (256, 3) uint8 lookup by class id

    def name(self, class_id: int) -> str:
        if class_id == 0:
            return "unknown"
        if class_id == NEVER_CLASSIFIED_ID:
            return "never_classified"
        if 1 <= class_id <= len(self.names):
            return self.names[class_id - 1]
        return f"class_{class_id}"

    def id_of(self, name: str) -> int:
        key = name.strip().lower()
        for index, value in enumerate(self.names, start=1):
            if value.lower() == key:
                return index
        if key.isdigit():
            return int(key)
        raise KeyError(f"Unknown class {name!r} in set {self.class_set}: {self.names}")

    def ids_of(self, *names: str) -> list[int]:
        out = []
        for name in names:
            try:
                out.append(self.id_of(name))
            except KeyError:
                pass
        return out

    @property
    def num(self) -> int:
        return len(self.names)


def _hex(colour: str) -> tuple[int, int, int]:
    colour = colour.lstrip("#")
    return int(colour[0:2], 16), int(colour[2:4], 16), int(colour[4:6], 16)


def classes_json_for(project: Path | None) -> Path:
    if project is not None:
        candidate = Path(project) / "config" / "classes.json"
        if candidate.is_file():
            return candidate
    return REPO_ROOT / "config" / "classes.json"


def load_class_table(class_set: str, project: Path | None = None) -> ClassTable:
    config = json.loads(classes_json_for(project).read_text(encoding="utf-8"))
    names = [str(entry).split(",", 1)[0].strip() for entry in config[class_set]]
    lut = np.zeros((256, 3), dtype=np.uint8)
    lut[:] = (255, 0, 255)
    lut[0] = UNKNOWN_COLOUR
    lut[NEVER_CLASSIFIED_ID] = NEVER_COLOUR
    colours = config.get("colors", {}).get(class_set, [])
    for index, colour in enumerate(colours[: len(names) + 1]):
        lut[index] = _hex(colour)
    rng = np.random.default_rng(7)
    for index in range(len(colours), len(names) + 1):
        lut[index] = rng.integers(40, 230, 3)
    # Audit renders only: better separable colours; config/classes.json (viewer, LAZ, DXF) stays unchanged.
    overrides = {
        key.lower(): value
        for key, value in AUDIT_COLOUR_OVERRIDES.get(class_set, {}).items()
    }
    for index, name in enumerate(names, start=1):
        if name.lower() in overrides:
            lut[index] = _hex(overrides[name.lower()])
    return ClassTable(class_set, names, lut)


def guess_class_set(project: Path | None, cloud: Cloud | None = None) -> str:
    """Class set from the processing cache, the project settings or the class ids in the cloud."""
    if project is not None:
        cache = Path(project) / "processing_cache" / "cache.json"
        if cache.is_file():
            try:
                value = json.loads(cache.read_text(encoding="utf-8")).get("class_set")
                if value in ("indoor", "outdoor"):
                    return value
            except ValueError:
                pass
        yml = Path(project) / "project.samcloud.yml"
        if yml.is_file():
            match = re.search(
                r"class_set:\s*(indoor|outdoor)",
                yml.read_text(encoding="utf-8", errors="replace"),
            )
            if match:
                return match.group(1)
    if cloud is not None:
        valid = cloud.cls[cloud.cls != NEVER_CLASSIFIED_ID]
        if len(valid) and int(valid.max()) > 19:
            return "outdoor"
    return "indoor"


def project_of(path: Path | str) -> Path | None:
    """The project folder containing ``path`` (a folder with project.samcloud.yml or processing_cache/products)."""
    path = Path(path).resolve()
    for candidate in [path, *path.parents]:
        if (candidate / "project.samcloud.yml").is_file() or (
            (candidate / "products").is_dir()
            and (candidate / "processing_cache").is_dir()
        ):
            return candidate
    return None


# --------------------------------------------------------------------------- project layout
def find_depth_map(depth_dir: Path | None, name: str) -> Path | None:
    """Locate a COLMAP geometric depth map for ``name`` (relative to depth_dir):
    `.geometric.bin` or `.geometric.bin.gz`; when ``name`` has no folder part, also
    look one level down into sub-folders (drone flights). Return None when absent."""
    if depth_dir is None:
        return None
    suffixes = (".geometric.bin", ".geometric.bin.gz")

    def _candidate(base: Path) -> Path | None:
        for suffix in suffixes:
            candidate = base.parent / f"{base.name}{suffix}"
            if candidate.is_file():
                return candidate
        return None

    direct = _candidate(depth_dir / name)
    if direct is not None or Path(name).parent != Path("."):
        return direct
    try:
        sub_folders = sorted(depth_dir.iterdir())
    except OSError:
        return None
    for sub_folder in sub_folders:
        if sub_folder.is_dir():
            found = _candidate(sub_folder / name)
            if found is not None:
                return found
    return None


@dataclass
class ProjectLayout:
    root: Path
    dense_dir: (
        Path | None
    )  # folder with sparse/ (and maybe stereo/, images/, sam_labels/)
    sparse_dir: Path | None
    image_roots: list[Path]
    sam_labels: Path | None
    depth_dir: Path | None

    def image_path(self, name: str) -> Path | None:
        for root in self.image_roots:
            candidate = root / name
            if candidate.is_file():
                return candidate
        return None

    def depth_path(self, name: str) -> Path | None:
        return find_depth_map(self.depth_dir, name)

    def label_path(self, name: str) -> Path | None:
        if self.sam_labels is None:
            return None
        candidate = self.sam_labels / f"{name}.png"
        return candidate if candidate.is_file() else None


def photo_project(project: Path | str) -> Path:
    """The project that holds the photos (and their settings) of ``project``: itself, or for the outdoor zone of a
    laser scan (``<scan>/products/scan_cad/outdoor``) the scan."""
    root = Path(project).resolve()
    if root.parts[-3:] == ("products", "scan_cad", "outdoor") and (root.parents[1] / "scan_views.json").is_file():
        return root.parents[2]
    return Path(project)


def project_layout(project: Path | str) -> ProjectLayout:
    root = photo_project(project).resolve()
    cache_dense = root / "processing_cache" / "dense"
    product_dense = root / "products" / "dense"
    dense = None
    for candidate in (cache_dense, product_dense):
        if (candidate / "sparse").is_dir():
            dense = candidate
            break
    roots = []
    for candidate in (
        cache_dense / "images",
        product_dense / "images",
        root / "inputs" / "cubemap",
    ):
        if candidate.is_dir():
            roots.append(candidate)
    sam = None
    for candidate in (cache_dense / "sam_labels", product_dense / "sam_labels"):
        if candidate.is_dir():
            sam = candidate
            break
    depth = None
    for candidate in (
        cache_dense / "stereo" / "depth_maps",
        product_dense / "stereo" / "depth_maps",
    ):
        if candidate.is_dir():
            depth = candidate
            break
    return ProjectLayout(
        root, dense, dense / "sparse" if dense else None, roots, sam, depth
    )


# --------------------------------------------------------------------------- visibility
def read_vis_csr(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """COLMAP fused.ply.vis as CSR: (offsets[N+1], view_indices[M]) with MVS view indices.

    The per-point headers must be walked sequentially; a memoryview loop over the raw uint32 words is
    ~10x faster than struct reads and keeps the payload in one numpy array.
    """
    raw = np.fromfile(path, dtype=np.uint8)
    count = int(raw[:8].view("<u8")[0])
    words = raw[8:].view("<u4")
    import array

    view = memoryview(words)
    collected = array.array("q")
    append = collected.append
    position = 0
    for _ in range(count):
        append(position)
        position += view[position] + 1
    heads = np.frombuffer(collected, dtype=np.int64)
    sizes = words[heads].astype(np.int64)
    offsets = np.zeros(count + 1, dtype=np.int64)
    np.cumsum(sizes, out=offsets[1:])
    mask = np.ones(len(words), dtype=bool)
    mask[heads] = False
    indices = words[mask].astype(np.int32)
    if len(indices) != offsets[-1]:
        raise ValueError(f"Inconsistent visibility file {path}")
    return offsets, indices


def invert_vis(
    offsets: np.ndarray, indices: np.ndarray, num_views: int
) -> tuple[np.ndarray, np.ndarray]:
    """view -> points CSR (view_offsets[V+1], point_ids sorted by view then point)."""
    point_ids = np.repeat(np.arange(len(offsets) - 1, dtype=np.int64), np.diff(offsets))
    order = np.argsort(indices, kind="stable")
    sorted_views = indices[order]
    view_offsets = np.searchsorted(sorted_views, np.arange(num_views + 1))
    return view_offsets, point_ids[order]


def write_json(path: Path, payload) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not JSON serialisable: {type(value)}")
