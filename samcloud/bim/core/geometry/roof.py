# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Bodies that end at the ceiling above them: walls and spaces under a sloped roof or a ceiling in steps.

The plan outline is split along the ceiling pieces, every part gets the plane of its piece as top face and the body is one
closed mesh from the flat base to these top faces; where the ceiling comes down to the base the body ends.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace

import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import polygonize

from samcloud.bim.core.geometry._math import Vec2
from samcloud.bim.core.geometry.slabs import CeilingGeometry
from samcloud.bim.core.geometry.walls import WallGeometry

GRID = 1e-5  # plan coordinates of the split (m)
PIN_M = 2e-3
STRIP_GRID = 1e-3  # of ceilings with strips that reach higher: no edge of a hair
SAME_Z = 2e-3  # heights this close at one plan point are one height (m)
MIN_HEIGHT = 0.02  # a body lower than this ends (m)
MIN_PART_M2 = 1e-5
PINCH_M = 1e-3
MIN_HOLE_M2 = 1e-4
HAIR_M = 1e-4  # less than the gap without_regions leaves at a corner (2 * 0.1 * PINCH_M)

Plane = tuple[float, float, float]
"""z = a x + b y + c in the local frame."""
Vec3 = tuple[float, float, float]
Triangle = tuple[int, int, int]


@dataclass(frozen=True)
class TopFace:
    """One part of a plan outline (local frame) with the plane that ends the body above it."""

    outline: Polygon
    plane: Plane

    def z(self, x: float, y: float) -> float:
        return self.plane[0] * x + self.plane[1] * y + self.plane[2]


def ceiling_plane(ceiling: CeilingGeometry, origin: Vec2) -> Plane:
    """Underside of a ceiling as ``z = a x + b y + c`` relative to ``origin``."""
    if ceiling.plane_normal is None:
        return (0.0, 0.0, ceiling.elevation)
    nx, ny, nz = ceiling.plane_normal
    return (-nx / nz, -ny / nz, ceiling.bottom_z_at(*origin))


def _parts(geometry: object) -> list[Polygon]:
    return [part for part in getattr(geometry, "geoms", [geometry]) if isinstance(part, Polygon) and part.area > MIN_PART_M2]


def _above(outline: Polygon, plane: Plane, z: float) -> list[Polygon]:
    """The parts of ``outline`` where the plane is higher than ``z``."""
    a, b, c = plane
    heights = [a * x + b * y + c - z for x, y in outline.exterior.coords]
    if min(heights) >= 0.0:
        return [outline]
    if max(heights) <= 0.0:
        return []
    slope = (a * a + b * b) ** 0.5
    ux, uy = a / slope, b / slope  # uphill
    x, y = outline.exterior.coords[0]
    at = -heights[0] / slope
    px, py, reach = x + ux * at, y + uy * at, 4.0 * outline.length
    high = Polygon([(px - uy * reach, py + ux * reach), (px + uy * reach, py - ux * reach),
                    (px + uy * reach + ux * reach, py - ux * reach + uy * reach), (px - uy * reach + ux * reach, py + ux * reach + uy * reach)])
    return _parts(outline.intersection(high))


def top_faces(region: Polygon, ceilings: Sequence[tuple[Polygon, Plane]], base_z: float) -> list[TopFace]:
    """``region`` split along the ceiling pieces above it; parts no piece covers belong to the nearest one."""
    pieces = [(outline, plane) for outline, plane in ceilings if outline.distance(region) <= 0.5]
    if not pieces or region.is_empty:
        return []
    faces, rest = [], region
    for outline, plane in pieces:
        faces += [(part, plane) for part in _parts(rest.intersection(outline))]
        rest = rest.difference(outline)
    for part in _parts(rest):
        faces.append((part, min(pieces, key=lambda piece: (round(piece[0].distance(part), 3), -piece[0].buffer(0.02).intersection(part).area))[1]))
    return [TopFace(part, plane) for outline, plane in faces for part in _above(outline, plane, base_z + MIN_HEIGHT)]


def volume(faces: Sequence[TopFace], base_z: float) -> float:
    return float(sum(face.outline.area * (face.z(face.outline.centroid.x, face.outline.centroid.y) - base_z) for face in faces))


def top_z(faces: Sequence[TopFace]) -> float:
    return max(face.z(x, y) for face in faces for x, y in face.outline.exterior.coords)


def _node(x: float, y: float) -> tuple[int, int]:
    return (round(x / GRID), round(y / GRID))


def _triangles(rings: list[list[tuple[float, float]]]) -> list[list[tuple[int, int]]]:
    """Grid nodes of the triangles of one cell, counter-clockwise."""
    try:
        parts = shapely.constrained_delaunay_triangles(Polygon(rings[0], rings[1:])).geoms
        return [[_node(x, y) for x, y in list(orient(part).exterior.coords)[:3]] for part in parts]
    except shapely.errors.GEOSException:  # a sliver thinner than the grid has no convex corner; a fan keeps the body closed
        nodes = [_node(x, y) for x, y in rings[0]]
        return [[nodes[0], p, q] for p, q in zip(nodes[1:], nodes[2:])]


def prism_mesh(faces: Sequence[TopFace], base: float | Plane, grid: float = GRID) -> tuple[list[Vec3], list[Triangle]]:
    """One closed mesh per connected body between ``base`` (a height or a plane) and the top faces (consistently oriented, no gaps
    where top faces of different height meet)."""
    slope_x, slope_y, base_at_origin = base if isinstance(base, tuple) else (0.0, 0.0, float(base))
    lines = shapely.union_all([shapely.set_precision(LineString(ring.coords), grid) for face in faces for ring in (face.outline.exterior, *face.outline.interiors)], grid_size=grid)
    cells: list[tuple[Polygon, TopFace]] = []
    for cell in polygonize(lines):
        inside = cell.representative_point()
        owner = next((face for face in faces if face.outline.covers(inside)), None)
        if owner is None:
            owner = min(faces, key=lambda face: face.outline.distance(inside))
            if owner.outline.distance(inside) > 10 * GRID:
                continue  # a hole of the outline
        cells.append((orient(cell), owner))
    if not cells:
        return [], []

    def rings_of(cell: Polygon) -> list[list[tuple[float, float]]]:
        return [list(ring.coords)[:-1] for ring in (cell.exterior, *cell.interiors)]

    rings = [rings_of(cell) for cell, _face in cells]
    sides: dict[tuple[tuple[int, int], tuple[int, int]], int] = {}
    for index, own in enumerate(rings):
        for ring in own:
            for p, q in zip(ring, ring[1:] + ring[:1]):
                sides[(_node(*p), _node(*q))] = index
    # two planes crossing on a common edge: both parts get a corner there
    crossing: dict[tuple[tuple[int, int], tuple[int, int]], tuple[float, float]] = {}
    for (p, q), index in sides.items():
        other = sides.get((q, p))
        if other is None or other <= index:
            continue
        (px, py), (qx, qy) = (p[0] * GRID, p[1] * GRID), (q[0] * GRID, q[1] * GRID)
        first, second = cells[index][1], cells[other][1]
        dp, dq = first.z(px, py) - second.z(px, py), first.z(qx, qy) - second.z(qx, qy)
        if abs(dp) > SAME_Z and abs(dq) > SAME_Z and dp * dq < 0.0:
            t = dp / (dp - dq)
            crossing[(p, q)] = crossing[(q, p)] = (round((px + (qx - px) * t) / GRID) * GRID, round((py + (qy - py) * t) / GRID) * GRID)
    if crossing:
        for own in rings:
            for ring in own:
                split = []
                for p, q in zip(ring, ring[1:] + ring[:1]):
                    split.append(p)
                    if (_node(*p), _node(*q)) in crossing:
                        split.append(crossing[(_node(*p), _node(*q))])
                ring[:] = split
        sides = {(_node(*p), _node(*q)): index for index, own in enumerate(rings) for ring in own for p, q in zip(ring, ring[1:] + ring[:1])}

    # heights at every plan point, the ones a hair apart joined
    raw: dict[tuple[int, int], list[float]] = defaultdict(list)
    for (_cell, face), own in zip(cells, rings):
        for ring in own:
            for x, y in ring:
                raw[_node(x, y)].append(face.z(x, y))
    levels: dict[tuple[int, int], list[float]] = {}
    for node, values in raw.items():
        base_z = slope_x * node[0] * GRID + slope_y * node[1] * GRID + base_at_origin
        joined = [base_z]
        group: list[float] = []
        for z in sorted(values):
            if z - base_z <= SAME_Z:
                continue
            if group and z - group[-1] > SAME_Z:
                joined.append(sum(group) / len(group))
                group = []
            group.append(z)
        levels[node] = joined + ([sum(group) / len(group)] if group else [])

    vertices: list[Vec3] = []
    known: dict[tuple[tuple[int, int], int], int] = {}

    def level_at(node: tuple[int, int], z: float) -> int:
        return min(range(len(levels[node])), key=lambda k: abs(levels[node][k] - z))

    def vertex(node: tuple[int, int], level: int) -> int:
        if (node, level) not in known:
            known[(node, level)] = len(vertices)
            vertices.append((node[0] * GRID, node[1] * GRID, levels[node][level]))
        return known[(node, level)]

    def top_level(index: int, node: tuple[int, int]) -> int:
        return level_at(node, cells[index][1].z(node[0] * GRID, node[1] * GRID))

    triangles: list[Triangle] = []

    def add(*corners: int) -> None:
        if len(set(corners)) == 3:
            triangles.append(corners)  # type: ignore[arg-type]

    for index, own in enumerate(rings):
        for corners in _triangles(own):
            add(*(vertex(node, top_level(index, node)) for node in corners))
            add(*(vertex(node, 0) for node in reversed(corners)))
    for (p, q), index in sides.items():
        other = sides.get((q, p))
        chains = []
        for node in (p, q):
            low = 0 if other is None else top_level(other, node)
            chains.append([vertex(node, k) for k in range(low, max(low, top_level(index, node)) + 1)])
        left, right = chains
        i = j = 0
        while i + 1 < len(left) or j + 1 < len(right):
            if j + 1 < len(right) and (i + 1 >= len(left) or vertices[right[j + 1]][2] <= vertices[left[i + 1]][2]):
                add(left[i], right[j], right[j + 1])
                j += 1
            else:
                add(left[i], right[j], left[i + 1])
                i += 1
    return vertices, triangles


def under_ceilings(wall: WallGeometry, ceilings: Sequence[CeilingGeometry], origin: Vec2) -> WallGeometry:
    """``wall`` with its top at the ceilings of its storey; no positive extent (not exported) where they all lie on the base."""
    footprint = Polygon(wall.footprint_relative_to(origin))
    if not footprint.is_valid or footprint.area <= 0.0:
        return wall
    pieces = [(ceiling.polygon(origin), ceiling_plane(ceiling, origin)) for ceiling in ceilings if ceiling.storey_id == wall.storey_id and ceiling.rises_to is None]
    if not any(outline.distance(footprint) <= 0.5 for outline, _plane in pieces):
        return wall
    faces = top_faces(footprint, pieces, wall.base_z)
    if not faces:
        return replace(wall, length=0.0, issues=(*wall.issues, "the roof lies on the floor over the whole wall"))
    return _with_top(wall, over_whole_width(faces, wall, origin))


def over_whole_width(faces: list[TopFace], wall: WallGeometry, origin: Vec2) -> list[TopFace]:
    """``faces`` without a step along inside the wall (the ceilings on its two sides differ in height): the higher side takes the whole
    thickness there, so the wall stays one body that openings can be cut from."""
    (dx, dy), (ax, ay) = wall.direction, (wall.axis_start[0] - origin[0], wall.axis_start[1] - origin[1])

    def along(face: TopFace) -> tuple[float, float]:
        places = [(x - ax) * dx + (y - ay) * dy for x, y in face.outline.exterior.coords]
        return min(places), max(places)

    spans = [along(face) for face in faces]
    if not any(high - low > wall.thickness and face.outline.area < 0.9 * (high - low) * wall.thickness for face, (low, high) in zip(faces, spans)):
        return faces
    footprint, taken, whole = shapely.union_all([face.outline for face in faces]), Polygon(), []
    reach = 2 * wall.thickness + 1.0
    for face, (low, high) in sorted(zip(faces, spans), key=lambda item: -item[0].z(*item[0].outline.centroid.coords[0])):
        band = Polygon([(ax + dx * s - dy * t, ay + dy * s + dx * t) for s, t in ((low, -reach), (high, -reach), (high, reach), (low, reach))])
        whole += [TopFace(part, face.plane) for part in _parts(footprint.intersection(band).difference(taken))]
        taken = taken.union(band)
    return whole


def under_stairs(wall: WallGeometry, over: Sequence[tuple[Polygon, Plane]], origin: Vec2) -> WallGeometry:
    """``wall`` without what would stand in or above the flights leading ``over`` it (outline and underside in the local frame)."""
    footprint = Polygon(wall.footprint_relative_to(origin))
    if not footprint.is_valid or footprint.area <= 0.0:
        return wall
    faces = list(wall.top_faces) or [TopFace(footprint, (0.0, 0.0, wall.top_z))]
    changed = False
    for outline, plane in over:
        parts: list[TopFace] = []
        for face in faces:
            inside = _parts(face.outline.intersection(outline))
            lower = (face.plane[0] - plane[0], face.plane[1] - plane[1], face.plane[2] - plane[2])
            cut = [part for piece in inside for part in _above(piece, lower, 0.0)]  # where the flight is lower than the wall
            if not cut:
                parts.append(face)
                continue
            changed = True
            parts += [replace(face, outline=part) for part in _parts(shapely.difference(face.outline, shapely.union_all(cut), grid_size=1e-6))]  # no needle left along the edge of the wall
            parts += [TopFace(part, plane) for piece in cut for part in _above(piece, plane, wall.base_z + MIN_HEIGHT)]
        faces = parts
    if not changed:
        return wall
    if not faces:
        return replace(wall, length=0.0, issues=(*wall.issues, "the stair stands where the whole wall is"))
    return _with_top(wall, faces)


def without_regions(wall: WallGeometry, regions: Sequence[Polygon], origin: Vec2) -> WallGeometry:
    """``wall`` without its body in ``regions`` (local frame), which another wall fills."""
    faces = list(wall.top_faces) or [TopFace(Polygon(wall.footprint_relative_to(origin)), (0.0, 0.0, wall.top_z))]
    body = shapely.union_all([face.outline for face in faces]).difference(shapely.union_all(list(regions)))
    body = body.buffer(-PINCH_M, join_style=2).buffer(0.9 * PINCH_M, join_style=2)  # parts joined only at a corner or by a hair are no closed body
    rest = [replace(face, outline=part) for face in faces for part in _parts(face.outline.intersection(body))]
    return _with_top(wall, rest) if rest else replace(wall, length=0.0, issues=(*wall.issues, "another wall stands where the whole wall is"))


def volume_in(wall: WallGeometry, openings: Polygon) -> float:
    """Volume of the body of a wall with ``top_faces`` inside ``openings`` (side view: distance along the wall, height above its base)."""
    (dx, dy), ax, ay = wall.direction, wall.axis_start[0] - wall.origin[0], wall.axis_start[1] - wall.origin[1]
    breaks = sorted({s for part in _parts(openings) for ring in (part.exterior, *part.interiors) for s, _z in ring.coords})
    low, high = min(openings.bounds[1], 0.0) - 1.0, openings.bounds[3] + 1.0
    reach, removed = 2 * wall.thickness + 1.0, 0.0
    for start, end in zip(breaks, breaks[1:]):
        band = Polygon([(ax + dx * (s - wall.s_start) - dy * t, ay + dy * (s - wall.s_start) + dx * t) for s, t in ((start, -reach), (end, -reach), (end, reach), (start, reach))])
        crossed = LineString([((start + end) / 2, low), ((start + end) / 2, high)]).intersection(openings)
        levels = [(part.bounds[1], part.bounds[3]) for part in getattr(crossed, "geoms", [crossed]) if part.length > 0]
        for face in wall.top_faces:
            for part in _parts(face.outline.intersection(band)):
                for bottom, top in levels:
                    over = [volume([TopFace(piece, face.plane) for piece in _above(part, face.plane, wall.base_z + z)], wall.base_z + z) for z in (bottom, top)]
                    removed += over[0] - over[1]
    return removed


def _joined(faces: Sequence[TopFace]) -> list[TopFace]:
    """``faces`` of a wall with neighbours of one height as one face and without splinters: ceiling pieces that meet over the wall cut it into
    parts and strips a hair wide, out of which no opening can be cut (viewers then lose the whole wall)."""
    def level(one: TopFace, other: TopFace) -> bool:
        return all(abs(one.z(x, y) - other.z(x, y)) <= SAME_Z for x, y in [*one.outline.exterior.coords, *other.outline.exterior.coords])

    joined: list[TopFace] = []
    for face in sorted(faces, key=lambda item: -item.outline.area):
        near = [index for index, other in enumerate(joined) if other.outline.distance(face.outline) <= HAIR_M]
        splinter = face.outline.buffer(-HAIR_M).is_empty
        for index in sorted(near, key=lambda k: -joined[k].outline.buffer(PINCH_M).intersection(face.outline).area):
            if splinter or level(joined[index], face):
                whole = shapely.union_all([joined[index].outline, face.outline]).buffer(HAIR_M / 2, join_style=2).buffer(-HAIR_M / 2, join_style=2)
                if isinstance(whole, Polygon):  # not where they meet at a corner only
                    joined[index] = replace(joined[index], outline=whole)
                    break
        else:
            joined.append(face)
    corners: list[Vec2] = []

    def at(point: Vec2) -> Vec2:
        """One corner for all that are a hair apart, the same in every face, so that no crack opens between them."""
        same = next((corner for corner in corners if abs(corner[0] - point[0]) <= HAIR_M and abs(corner[1] - point[1]) <= HAIR_M), None)
        if same is None:
            corners.append(point)
        return same or point

    cleaned = []
    for face in joined:
        outline = Polygon([at(point) for point in face.outline.exterior.coords], [[at(point) for point in ring.coords] for ring in face.outline.interiors])
        parts = _parts(shapely.make_valid(outline, method="structure", keep_collapsed=False))  # a slit a hair wide has closed to a line
        cleaned += [replace(face, outline=Polygon(part.exterior, [ring for ring in part.interiors if Polygon(ring).area > MIN_HOLE_M2])) for part in parts]
    if len(cleaned) == 1:  # nobody shares the points along its sides
        cleaned = [replace(cleaned[0], outline=cleaned[0].outline.simplify(HAIR_M))]
    return cleaned or joined


def _with_top(wall: WallGeometry, faces: Sequence[TopFace]) -> WallGeometry:
    faces = _joined(faces)
    body, top = volume(faces, wall.base_z), top_z(faces)
    side = body / wall.thickness
    return replace(wall, top_faces=tuple(faces), top_z=top, height=top - wall.base_z, gross_side_area=side, net_side_area=side, gross_volume=body, net_volume=body)


def upstand_faces(ceiling: CeilingGeometry, origin: Vec2) -> list[TopFace]:
    """Top faces of a ceiling with strips that reach higher (:func:`prism_mesh` with its underside as base makes one body of them)."""
    a, b, c = ceiling_plane(ceiling, origin)
    regions = [(Polygon([(x - origin[0], y - origin[1]) for x, y in outline]).buffer(0), (plane[0], plane[1], plane[0] * origin[0] + plane[1] * origin[1] + plane[2]))
               for outline, plane in ceiling.upstands]
    regions.append((ceiling.polygon(origin).buffer(0), (a, b, c + ceiling.thickness)))
    # parts that meet in a point only, at any height: a pin of the higher one joins them
    whole, top = regions[-1]
    regions = [(shapely.union_all(_above(part, tuple(own - other for own, other in zip(plane, top)), 0.0)), plane)  # nowhere below the ceiling itself
               for region, plane in regions[:-1] for part in _parts(region)] + [(whole, top)]
    regions = [(shapely.set_precision(region, STRIP_GRID), plane) for region, plane in regions]
    middles = [region.representative_point() for region, _ in regions]
    height = [plane[0] * at.x + plane[1] * at.y + plane[2] if not at.is_empty else 0.0 for (_, plane), at in zip(regions, middles)]
    corners = set()
    for low in sorted(set(height)):
        higher = shapely.union_all([region for (region, _), z in zip(regions, height) if z >= low], grid_size=GRID)
        rings = [ring for part in getattr(higher, "geoms", [higher]) if isinstance(part, Polygon) for ring in (part.exterior, *part.interiors)]
        corners |= {node for node, count in Counter(_node(*point[:2]) for ring in rings for point in list(ring.coords)[:-1]).items() if count > 1}
    for corner in [shapely.Point(x * GRID, y * GRID) for x, y in sorted(corners)]:
        near = [plane for region, plane in regions if region.distance(corner) < 20 * GRID]
        if near:
            regions.insert(0, (corner.buffer(PIN_M, cap_style=3), max(near, key=lambda plane: plane[0] * corner.x + plane[1] * corner.y + plane[2])))
    faces, taken = [], Polygon()
    for region, plane in regions:
        region = shapely.snap(region, taken, STRIP_GRID)  # no wedge of a hair between two parts
        faces += [TopFace(part, plane) for part in _parts(shapely.set_precision(region.difference(taken), STRIP_GRID))]
        taken = taken.union(region)
    whole = connected([face.outline for face in faces])  # a strip that only touches it with a corner is no part of the body
    if len(whole) > 1:
        body = max(whole, key=lambda group: sum(faces[index].outline.area for index in group))
        faces = [faces[index] for index in body]
    return faces


def connected(outlines: Sequence[Polygon]) -> list[list[int]]:
    """Indices of the outlines that share an edge, group by group."""
    joined = shapely.union_all([outline.buffer(1e-4, join_style=2) for outline in outlines]).buffer(-3e-4, join_style=2).buffer(3e-4, join_style=2)
    parts = [part for part in getattr(joined, "geoms", [joined]) if part.area > 0]
    groups: dict[int, list[int]] = defaultdict(list)
    for index, outline in enumerate(outlines):
        groups[max(range(len(parts)), key=lambda k: parts[k].intersection(outline).area, default=0)].append(index)
    return list(groups.values())


def closures(ceilings: Sequence[tuple[Polygon, Plane]], width: float) -> list[tuple[Polygon, int, Plane]]:
    """Vertical strips where a ceiling piece borders on a higher one: ``(outline, index of the lower piece, upper plane)``; the strip lies
    under the edge of the higher piece, so neither ceiling is covered."""
    found = []
    for index, (low, low_plane) in enumerate(ceilings):
        around = low.buffer(width, join_style=2)
        for high, high_plane in ceilings:
            if high is low or not around.intersects(high):
                continue
            strip = around.intersection(high).difference(low)
            rise = (high_plane[0] - low_plane[0], high_plane[1] - low_plane[1], high_plane[2] - low_plane[2])
            found += [(piece, index, high_plane) for part in _parts(strip) for piece in _above(part, rise, MIN_HEIGHT) if piece.area >= width * 0.05]
    return found


def touches_slope(ceilings: Sequence[tuple[Polygon, Plane]], region: Polygon) -> bool:
    """True when the ceiling over ``region`` is not one flat face."""
    over = [plane for outline, plane in ceilings if outline.intersection(region).area > 1e-4]
    return any(abs(a) + abs(b) > 1e-6 for a, b, _ in over) or (bool(over) and max(c for *_, c in over) - min(c for *_, c in over) > SAME_Z)


__all__ = ["Plane", "TopFace", "ceiling_plane", "closures", "connected", "over_whole_width", "prism_mesh", "top_faces", "top_z", "touches_slope", "under_ceilings", "under_stairs", "upstand_faces", "volume", "volume_in", "without_regions"]
