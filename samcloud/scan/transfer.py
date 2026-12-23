# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Carry the classes of the 2 cm cells to every point and write LAZ files.

Every measured point lies in exactly one cell, so thin parts keep their own class. Cells without a vote take the class
of the nearest classified cell of the same zone, if one is close enough. Smooth surfaces that no image shows, such as
the floor below the scanner, continue the class next to them. All other points stay unknown (LAS code 1).
"""

import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .votes import Cells, cell_keys, find_keys

NONE, VOTED, NEIGHBOUR, SUPPRESSED, CONTINUED = range(5)  # values of the LAZ field "evidence"
REFLECTION = 1  # bit of the LAZ field "flags", set by the geometric rules; 2 = moving person (``persons``)
TOLERANCE = (.01, .003, .05)  # metres, metres per metre of scanner distance, maximum
EXPORTED = ("zone", "confidence", "evidence", "fine_term", "flags", "instance_id")  # extra fields of the LAZ files
_CHUNK = 4_000_000
_VOXEL = .1  # metres, patches of the surfaces that are continued
_THICKNESS, _OFFSET, _COSINE = .01, .025, .95  # a patch is flat; the next one continues its plane
_FOREIGN_REACH = .3  # metres into the points of a station without any image: its room can look different
_REACH = 2.5  # metres; an image that ends 40 degrees below the horizon leaves a disc with a radius of 2.1 m


def fill_cells(cells: Cells, result: dict[str, np.ndarray], scanners: np.ndarray, progress=None, *,
               mobile: bool = False) -> int:
    """Give cells without evidence the class of the nearest voted cell of their zone, in place; returns their number.

    ``scanners`` are the positions of all stations: scan points get sparser and less precise with the distance.
    For a ``mobile`` scan they are all camera positions and the nearest one counts.
    Suppressed cells (curtains) keep their unknown class. Runs block by block with a margin.
    """
    filled, margin = 0, TOLERANCE[2]
    order, cameras = _block_grid(cells), cKDTree(scanners) if mobile else None
    for number in range(len(cells.starts) - 1):
        own = np.arange(cells.starts[number], cells.starts[number + 1])
        open_rows = own[result["evidence"][own] == NONE]
        if not len(open_rows):
            continue
        around = []
        for block in order(number):
            rows = np.arange(cells.starts[block], cells.starts[block + 1])
            close = (cells.xyz[rows] >= cells.low[number] - margin).all(axis=1)
            close &= (cells.xyz[rows] <= cells.high[number] + margin).all(axis=1)
            around.append(rows[close & (result["evidence"][rows] == VOTED) & (result["flags"][rows] == 0)])
        source = np.concatenate(around)
        if mobile:
            distance = cameras.query(cells.xyz[open_rows], workers=4)[0]
        else:
            distance = np.linalg.norm(cells.xyz[open_rows] - scanners[cells.station[open_rows]], axis=1)
        tolerance = np.minimum(TOLERANCE[0] + TOLERANCE[1] * distance, TOLERANCE[2])
        for zone in np.unique(result["zone"][open_rows]):
            target = result["zone"][open_rows] == zone
            candidates = source[result["zone"][source] == zone]
            if not len(candidates):
                continue
            away, nearest = cKDTree(cells.xyz[candidates]).query(cells.xyz[open_rows[target]], workers=4,
                                                                 distance_upper_bound=margin)
            hit = away <= tolerance[target]
            rows, chosen = open_rows[target][hit], candidates[nearest[hit]]
            for name in ("class", "code", "confidence", "fine_term", "instance_id"):
                result[name][rows] = result[name][chosen]
            result["evidence"][rows] = NEIGHBOUR
            filled += len(rows)
        if progress:
            progress(number + 1, len(cells.starts) - 1)
    return filled


def continue_surfaces(cells: Cells, result: dict[str, np.ndarray], pictured: np.ndarray) -> int:
    """Give flat surfaces that no image shows the class of the surface they continue, in place; returns the cells.

    Panoramas can lack a strip at the top and bottom and people hide a part. Flat 10 cm patches take the class of the
    adjacent patches in the same plane, ring by ring up to 2.5 m. ``pictured`` tells per station whether it has an
    image: into the room of a station without one, the class of the next room only reaches 30 cm. Cells that an
    image shows without a clear answer stay unknown. The confidence is 0, because no probability exists.
    """
    open_cell = (result["evidence"] == NONE) & (result["seen"] == 0)
    known = np.isin(result["evidence"], (VOTED, NEIGHBOUR)) & (result["class"] > 0) & (result["flags"] == 0)
    if not open_cell.any() or not known.any():
        return 0
    rows = np.flatnonzero(open_cell | known)
    index = np.floor(cells.xyz[rows].astype(np.float64) / _VOXEL).astype(np.int64) + (1 << 19)
    key = ((index[:, 0] << 42) + (index[:, 1] << 22) + (index[:, 2] << 2)) + result["zone"][rows]
    steps = np.array([(x << 42) + (y << 22) + (z << 2) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)
                      if x or y or z])
    near = np.unique(key[open_cell[rows]])
    near = np.unique(np.concatenate([near, *(near + step for step in steps)]))
    keep = find_keys(near, key) >= 0
    rows, key = rows[keep], key[keep]
    voxels, patch = np.unique(key, return_inverse=True)
    centre, normal, flat = _planes(cells.xyz[rows], patch, len(voxels))

    label = np.zeros(len(voxels), np.uint8)
    source = known[rows]
    pair, count = np.unique(patch[source] * 256 + result["class"][rows[source]], return_counts=True)
    order = np.lexsort((count, pair >> 8))  # the most frequent class of a patch last
    label[pair[order] >> 8] = pair[order] & 255
    label[~flat] = 0
    todo = np.flatnonzero(flat & (label == 0))
    adjacent = np.stack([find_keys(voxels, voxels[todo] + step) for step in steps], axis=1)
    for column in range(len(steps)):
        other = adjacent[:, column]
        same = (other >= 0) & flat[other]
        same &= np.abs((normal[todo] * (centre[other] - centre[todo])).sum(axis=1)) <= _OFFSET
        same &= np.abs((normal[todo] * normal[other]).sum(axis=1)) >= _COSINE
        other[~same] = -1
    foreign = np.bincount(patch, ~pictured[cells.station[rows]], len(voxels)) > .5 * np.bincount(patch)
    for ring in range(round(_REACH / _VOXEL)):
        if ring == round(_FOREIGN_REACH / _VOXEL):
            own = ~foreign[todo]
            todo, adjacent = todo[own], adjacent[own]
        votes = np.zeros((len(todo), 256), np.uint8)
        for other in adjacent.T:
            votes[np.arange(len(todo)), np.where(other >= 0, label[other], 0)] += 1
        votes[:, 0] = 0
        found = votes.max(axis=1, initial=0) > 0
        if not found.any():
            break
        label[todo[found]] = votes[found].argmax(axis=1)
        todo, adjacent = todo[~found], adjacent[~found]

    codes = np.ones((3, 256), np.uint8)
    codes[result["zone"][rows[source]], result["class"][rows[source]]] = result["code"][rows[source]]
    height = np.abs((normal[patch] * (cells.xyz[rows] - centre[patch])).sum(axis=1))
    hit = ~source & (label[patch] > 0) & (height <= _OFFSET)
    rows, found = rows[hit], label[patch[hit]]
    result["class"][rows], result["code"][rows] = found, codes[result["zone"][rows], found]
    result["evidence"][rows], result["confidence"][rows] = CONTINUED, 0
    return len(rows)


def _planes(xyz: np.ndarray, patch: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre, normal and flatness of the points of every patch."""
    number = np.maximum(np.bincount(patch, minlength=count), 1)
    centre = np.stack([np.bincount(patch, xyz[:, axis], count) for axis in range(3)], axis=1) / number[:, None]
    local = xyz - centre[patch]
    spread = np.empty((count, 3, 3))
    for a in range(3):
        for b in range(a + 1):
            spread[:, a, b] = spread[:, b, a] = np.bincount(patch, local[:, a] * local[:, b], count) / number
    values, vectors = np.linalg.eigh(spread)
    # wide in two directions, thin in the third
    flat = (number >= 6) & (values[:, 0] <= _THICKNESS ** 2) & (values[:, 1] >= 4 * np.maximum(values[:, 0], 1e-5))
    return centre, vectors[:, :, 0], flat


def _block_grid(cells: Cells):
    """Function: block number -> numbers of the block itself and its up to 26 neighbours."""
    code = cells.key[cells.starts[:-1]] >> 24
    steps = [(x << 26) + (y << 13) + z for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]

    def around(number: int) -> np.ndarray:
        found = find_keys(code, code[number] + np.array(steps))
        return found[found >= 0]
    return around


class LazWriter:
    """LAZ 1.4, point format 7: classification = LAS code of config/classes.json, point source = station."""

    def __init__(self, path: Path, origin: np.ndarray, crs: str):
        import laspy
        from pyproj import CRS

        header = laspy.LasHeader(point_format=7, version="1.4")
        header.scales, header.offsets = np.full(3, .001), np.asarray(origin, np.float64)
        if crs != "LOCAL":
            header.add_crs(CRS.from_user_input(crs))
        for name, kind, text in (("zone", np.uint8, "1 indoor, 2 outdoor"), ("confidence", np.uint8, "percent"),
                                 ("evidence", np.uint8, "0 no 1 vote 2 near 3 hid 4 flat"),
                                 ("fine_term", np.uint8, "see scan_classes.json"),
                                 ("flags", np.uint8, "1 reflection 2 moving person"),
                                 ("instance_id", np.uint32, "see instances.json")):
            header.add_extra_dim(laspy.ExtraBytesParams(name=name, type=kind, description=text))
        self.path, self.origin, self.header, self.count = Path(path), np.asarray(origin, np.float64), header, 0
        self.partial = self.path.with_name(f"{self.path.stem}.partial{self.path.suffix}")

    def __enter__(self):
        import laspy

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = laspy.open(str(self.partial), mode="w", header=self.header, do_compress=True,
                               laz_backend=laspy.LazBackend.LazrsParallel)
        return self

    def __exit__(self, kind, *_):
        self.file.close()
        if kind is None:
            os.replace(self.partial, self.path)

    def write(self, xyz: np.ndarray, rgb, intensity, station: np.ndarray, rows: np.ndarray, result: dict) -> None:
        """``xyz`` relative to the origin, ``rows`` = cell of every point."""
        import laspy

        points = laspy.ScaleAwarePointRecord.zeros(len(xyz), header=self.header)
        points.x, points.y, points.z = (np.asarray(xyz, np.float64) + self.origin).T
        if rgb is not None:
            points.red, points.green, points.blue = np.asarray(rgb).astype(np.uint16).T * 257
        if intensity is not None:
            points.intensity = intensity
        points.point_source_id = station
        points.classification = result["code"][rows]
        for name in EXPORTED:
            points[name] = result[name][rows]
        self.file.write_points(points)
        self.count += len(xyz)


def intensity_scale(points) -> tuple[float, float] | None:
    """Range of all intensity values of the import; None if the scan has none."""
    low, high = 0., -np.inf
    for part in points.chunks(size=_CHUNK):
        values = np.asarray(points.intensity[part])
        values = values[np.isfinite(values)]
        if len(values):
            low, high = min(low, float(values.min())), max(high, float(values.max()))
    return (low, high) if high > low else None


def _as_uint16(intensity, scale) -> np.ndarray | None:
    if scale is None or intensity is None:
        return None
    share = (np.nan_to_num(np.asarray(intensity, np.float64), nan=scale[0]) - scale[0]) / (scale[1] - scale[0])
    return np.rint(np.clip(share, 0, 1) * 65535).astype(np.uint16)


def write_clouds(workspace, crs: str, cells: Cells, result: dict[str, np.ndarray], targets: dict[Path, float | None],
                 scale: tuple[float, float] | None, progress=None) -> dict[str, int]:
    """Write the point store once per target: ``None`` keeps all its points, a number is a coarser grid in metres."""
    points, counts = workspace.points, {}
    for path, grid in targets.items():
        with LazWriter(path, workspace.origin, crs) as writer:
            for part in _whole_blocks(points):
                xyz = np.asarray(points.xyz[part])
                rows = find_keys(cells.key, cell_keys(xyz))
                chosen = np.arange(len(xyz)) if grid is None else _closest_per_cell(xyz, grid)
                if (rows < 0).any():
                    raise RuntimeError("The cells do not belong to these points")
                writer.write(xyz[chosen], points.rgb[part][chosen], _as_uint16(points.intensity[part][chosen], scale),
                             points.station[part][chosen], rows[chosen], result)
                if progress:
                    progress(part.stop, len(points))
        counts[path.name] = writer.count
    return counts


def _whole_blocks(points):
    """Slices of complete 4 m blocks, so no grid cell is split between two of them."""
    start = 0
    for stop in points.starts[1:]:
        if stop - start >= _CHUNK:
            yield slice(int(start), int(stop))
            start = stop
    if start < len(points):
        yield slice(int(start), len(points))


def _closest_per_cell(xyz: np.ndarray, grid: float) -> np.ndarray:
    """The measured point closest to the centre of every occupied grid cell; no point is moved or averaged."""
    scaled = np.asarray(xyz, np.float64) / grid
    index = np.floor(scaled).astype(np.int64)
    index_key = index - index.min(axis=0)
    size = index_key.max(axis=0) + 1
    key = (index_key[:, 0] * size[1] + index_key[:, 1]) * size[2] + index_key[:, 2]
    order = np.lexsort((((scaled - index - .5) ** 2).sum(axis=1), key))
    return np.sort(order[np.append(True, np.diff(key[order]) != 0)])


FULL = "scan_full"  # folder with every point of the source files, one LAZ per scan of the source


def read_full_state(output: Path) -> dict | None:
    try:
        return json.loads((output / FULL / "scan_full.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_full_state(output: Path, state: dict) -> None:
    from .import_scan import _write_json

    _write_json(output / FULL / "scan_full.json", state)


def mark_full_outdated(output: Path, result_id: str) -> None:
    """Files of another result must not pass for this one. They stay until the next full export replaces them."""
    state = read_full_state(output)
    if state and state["result"] != result_id:
        _write_full_state(output, {**state, "state": "outdated"})


def write_full_cloud(workspace, crs: str, key: np.ndarray, result: dict[str, np.ndarray], output: Path,
                     result_id: str, scale: tuple[float, float] | None, progress=None) -> dict:
    """All records of the source files with the class of their cell; continues after an interruption.

    The points share the 5 mm cells of the store, hence also its 2 cm cells (``key``), so no search is needed. Points
    of a mobile scan belong to the station of the nearest camera, as in the import. Returns ``scan_full.json``.
    """
    from .e57_reader import E57Reader
    from .inspector import _read_headers

    jobs = {}
    if workspace.mode == "static":
        imported = np.zeros(len(workspace.stations), bool)
        for part in workspace.points.chunks(size=_CHUNK):
            imported[np.asarray(workspace.points.station[part])] = True
        for number in np.flatnonzero(imported).tolist():
            station = workspace.stations[number]
            jobs[f"station_{number:05d}.laz"] = (station["file"], station["scan"], number)
    else:
        for file in dict.fromkeys(station["file"] for station in workspace.stations):
            with E57Reader(file) as reader:
                scans = _read_headers(reader)[0]
            for scan in scans:
                if scan["record_count"] and scan["pose_status"] != "invalid":
                    jobs[f"scan_{len(jobs):05d}.laz"] = (file, scan["index"], None)
    sources = {file: [os.stat(file).st_size, os.stat(file).st_mtime_ns] for file, _, _ in jobs.values()}
    head = {"result": result_id, "crs": crs, "intensity_scale": scale and list(scale), "sources": sources}
    before = read_full_state(output) or {}
    done = before["files"] if all(before.get(name) == value for name, value in head.items()) else {}
    done = {name: entry for name, entry in done.items() if name in jobs and (output / FULL / name).is_file()
            and (output / FULL / name).stat().st_size == entry["bytes"]}
    state = {**head, "state": "unfinished", "files": done}
    _write_full_state(output, state)
    for path in (output / FULL).glob("*.laz"):
        if path.name not in done:
            path.unlink()  # another result or an interrupted file
    for number, (name, job) in enumerate(jobs.items(), 1):
        if name not in done:
            done[name] = _write_source_scan(workspace, crs, key, result, output / FULL / name, job, scale)
            _write_full_state(output, state)
        if progress:
            progress(number, len(jobs))
    state["state"], state["points"] = "complete", sum(entry["points"] for entry in done.values())
    _write_full_state(output, state)
    return state


def _write_source_scan(workspace, crs, key, result, path, job, scale) -> dict:
    from .cameras import scan_pose
    from .e57_reader import E57Reader

    file, scan, station = job
    outside = clipped = 0
    if station is None:
        cameras = cKDTree(np.array([panorama.centre for panorama in workspace.panoramas]))
        owner = np.array([panorama.station for panorama in workspace.panoramas], np.uint16)
    with LazWriter(path, workspace.origin, crs) as writer, E57Reader(file) as reader:
        pose = scan_pose(reader.scan_metadata(scan))
        for chunk in reader.chunks(scan, _CHUNK, fields=("xyz", "rgb", "intensity")):
            keep = chunk.valid
            xyz = chunk.xyz[keep] @ pose.rotation.T + (pose.translation - workspace.origin)
            if not len(xyz):
                continue
            rows = find_keys(key, cell_keys(xyz.astype(np.float32)))
            known = rows >= 0  # rounding or a point at the scanner itself can leave single points without a cell
            values = {name: result[name][np.maximum(rows, 0)] for name in (*EXPORTED, "code")}
            for name, column in values.items():
                column[~known] = name == "code"
            intensity = None if chunk.intensity is None else chunk.intensity[keep]
            if scale and intensity is not None:  # the import keeps one point per 5 mm, a dropped one can be brighter
                clipped += int((intensity > scale[1]).sum())
            outside += int((~known).sum())
            number = (np.full(len(xyz), station, np.uint16) if station is not None else
                      owner[cameras.query(xyz, workers=4)[1]])
            writer.write(xyz, None if chunk.rgb is None else chunk.rgb[keep], _as_uint16(intensity, scale), number,
                         np.arange(len(xyz)), values)
    return {"source": Path(file).name, "scan": scan, "station": station, "points": writer.count,
            "points_without_cell": outside, "intensity_above_scale": clipped, "bytes": path.stat().st_size}
