# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Tables, table rows and chairs from classified points, with look-alikes that must not become tables (synthetic)."""

import json

import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box

from samcloud.bim.furniture_recon.cloud import SceneCloud
from samcloud.bim.furniture_recon.discover import discover_missing_items
from samcloud.bim.furniture_recon.pipeline import reconstruct_items
from samcloud.bim.plan_model import BuildingPlan, PlanFurniture, _apply_depth_rules
from samcloud.dxf.las_source import Frame
from samcloud.ortho.vector.office_furniture import (add_office_furniture, check_table_items, disproven_chair, find_office_furniture, proven_new_chair,
                                                    free_top, measured_item, merge_into_layers)

STEP = 0.015
FURNITURE, WALL, CONSTRUCTION, APPLIANCES = 17, 2, 1, 18


class Scene:
    def __init__(self):
        self.parts = []

    def add(self, x, y, z, cls, name=""):
        points = np.column_stack([np.ravel(a) for a in np.broadcast_arrays(x, y, z)])
        self.parts.append((points, np.full(len(points), cls), np.full(len(points), name, dtype="<U20")))

    def top(self, x0, y0, x1, y1, z, cls=FURNITURE, name="", keep=None):
        x, y = np.meshgrid(np.arange(x0, x1, STEP), np.arange(y0, y1, STEP))
        if keep is not None:
            mask = keep(x, y)
            x, y = x[mask], y[mask]
        self.add(x, y, z, cls, name)

    def face(self, start, end, z0, z1, cls=FURNITURE, name=""):
        start, end = np.asarray(start, float), np.asarray(end, float)
        t, z = np.meshgrid(np.arange(0, 1, STEP / np.hypot(*(end - start))), np.arange(z0, z1, STEP))
        self.add(start[0] + t * (end[0] - start[0]), start[1] + t * (end[1] - start[1]), z, cls, name)

    def solid(self, x0, y0, x1, y1, height, cls=FURNITURE, name="", low=0.02):
        self.top(x0, y0, x1, y1, height, cls, name)
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        for start, end in zip(corners, corners[1:] + corners[:1]):
            self.face(start, end, low, height, cls, name)

    def table(self, x0, y0, x1, y1, z=0.75, cls=FURNITURE, name="table"):
        self.top(x0, y0, x1, y1, z, cls, name)
        for x in (x0 + 0.05, x1 - 0.05):
            for y in (y0 + 0.05, y1 - 0.05):
                self.solid(x - 0.02, y - 0.02, x + 0.02, y + 0.02, z - 0.02, cls, name)

    def chair(self, x, y, back_dx=-0.22, seen="all"):
        """Seat 0.45 x 0.45 at 0.46 m with a back on the ``back_dx`` side; ``seen="back"``: only the rim of the back."""
        if seen == "all":
            self.top(x - 0.22, y - 0.22, x + 0.22, y + 0.22, 0.46, name="chair")
            self.solid(x - 0.03, y - 0.03, x + 0.03, y + 0.03, 0.44, name="chair")
        self.face((x + back_dx, y - 0.18), (x + back_dx, y + 0.18), 0.55 if seen == "all" else 0.82, 0.90, name="chair")

    def find(self):
        points, cls, names = (np.concatenate([part[i] for part in self.parts]) for i in range(3))
        noise = np.random.default_rng(1).normal(0, 0.002, points.shape)
        points = points + noise
        refused = []
        tables, chairs = find_office_furniture(points[:, :2], points[:, 2], cls, names, refused)
        return tables, chairs, refused


def _box(found):
    x0, y0, x1, y1 = found.polygon.bounds
    return pytest.approx(sorted((x1 - x0, y1 - y0)), abs=0.07)  # the outline is traced on 3 cm cells


def _size(x, y):
    return sorted((x, y))


def test_table_row_with_chairs_pushed_under_gives_one_row_and_single_chairs():
    scene = Scene()
    for i in range(4):
        scene.table(0.0, i * 1.6, 0.7, i * 1.6 + 1.6)
        for y in (i * 1.6 + 0.4, i * 1.6 + 1.2):
            scene.chair(0.2, y, seen="back" if i % 2 else "all")
    tables, chairs, refused = scene.find()
    assert [t.kind for t in tables] == ["table"], refused
    assert _box(tables[0]) == _size(0.7, 6.4)
    assert abs(tables[0].top_m - 0.75) < 0.02
    assert len(chairs) == 8
    centres = sorted(round(c.polygon.centroid.y, 1) for c in chairs)
    assert np.allclose(centres, [0.4, 1.2, 2.0, 2.8, 3.6, 4.4, 5.2, 6.0], atol=0.11)
    assert all(a.polygon.intersection(b.polygon).area < 0.3 * a.polygon.area for i, a in enumerate(chairs) for b in chairs[i + 1:])


def test_a_raised_desk_within_a_block_is_no_second_table():
    scene = Scene()
    scene.table(0.0, 0.0, 1.6, 2.4)
    scene.top(0.1, 0.1, 0.9, 0.9, 0.90, name="desk")
    tables, _, refused = scene.find()
    assert len(tables) == 1, refused
    assert _box(tables[0]) == _size(1.6, 2.4)


def test_two_tables_apart_stay_two():
    scene = Scene()
    scene.table(0.0, 0.0, 1.6, 0.8)
    scene.table(2.1, 0.0, 3.7, 0.8)
    tables, _, refused = scene.find()
    assert len(tables) == 2, refused
    assert all(_box(t) == _size(1.6, 0.8) for t in tables)


def _smooth_plate(scene, x0, y0, x1, y1, seen):
    """A plate that returns the laser at its edges and in the pieces ``seen`` only."""
    scene.top(x0, y0, x1, y1, 0.75, name="table", keep=lambda x, y: (np.minimum(np.minimum(x - x0, x1 - x), np.minimum(y - y0, y1 - y)) < 0.03)
              | np.any([(x > a) & (x < c) & (y > b) & (y < d) for a, b, c, d in seen], axis=0))


def test_pieces_of_a_smooth_plate_are_one_table_up_to_its_edges():
    scene = Scene()
    _smooth_plate(scene, 0.0, 0.0, 1.7, 2.6, [(0.3, 0.4, 0.9, 1.1), (0.6, 1.6, 1.4, 2.2)])
    _smooth_plate(scene, 2.4, 0.0, 4.1, 2.6, [(2.8, 0.8, 3.6, 1.8)])  # the next table is not part of it
    scene.face((1.0, 1.2), (1.4, 1.2), 0.80, 1.15, cls=WALL)  # a screen on it taken for a wall
    tables, _chairs, refused = scene.find()
    assert len(tables) == 2, refused
    assert all(_box(table) == _size(1.7, 2.6) for table in tables)


def test_a_plate_does_not_go_on_behind_a_wall():
    scene = Scene()
    _smooth_plate(scene, 0.0, 0.0, 1.7, 2.6, [(0.2, 0.4, 0.8, 2.2)])
    scene.face((1.0, -0.5), (1.0, 3.0), 0.02, 2.4, cls=WALL)
    tables, _chairs, refused = scene.find()
    assert len(tables) == 1 and tables[0].polygon.bounds[2] < 1.0, refused


def test_round_and_l_shaped_tables_keep_their_outline():
    scene = Scene()
    scene.top(0.0, 0.0, 1.2, 1.2, 0.74, name="table", keep=lambda x, y: (x - 0.6) ** 2 + (y - 0.6) ** 2 <= 0.36)
    scene.top(3.0, 0.0, 5.0, 1.8, 0.74, name="desk", keep=lambda x, y: (x < 3.7) | (y < 0.7))
    tables, _, refused = scene.find()
    assert sorted((t.shape, t.kind) for t in tables) == [("L", "desk"), ("round", "table")], refused
    l_desk = next(t for t in tables if t.shape == "L")
    assert l_desk.polygon.area == pytest.approx(2.0 * 0.7 + 0.7 * 1.1, rel=0.1)
    assert not l_desk.polygon.contains(Point(4.6, 1.4))


def test_table_with_a_wrong_class_and_no_label_is_found():
    scene = Scene()
    scene.table(0.0, 0.0, 1.6, 0.8, cls=CONSTRUCTION, name="")
    tables, _, refused = scene.find()
    assert len(tables) == 1, refused
    assert _box(tables[0]) == _size(1.6, 0.8)


def _wall(scene):
    scene.face((-1.0, 0.0), (5.0, 0.0), 0.02, 2.4, cls=WALL)


def _window_sill(scene):
    _wall(scene)
    scene.top(0.5, 0.0, 2.5, 0.3, 0.9, cls=CONSTRUCTION)


def _deep_window_sill(scene):
    scene.face((-1.0, 0.0), (5.0, 0.0), 0.02, 0.9, cls=WALL)
    scene.top(0.5, 0.0, 2.5, 0.5, 0.9, cls=WALL)


def _kitchen_counter(scene):
    _wall(scene)
    scene.solid(0.0, 0.0, 2.4, 0.62, 0.9, cls=APPLIANCES, name="kitchen counter")


def _unlabelled_counter(scene):
    _wall(scene)
    scene.solid(0.0, 0.0, 2.4, 0.62, 0.78, cls=CONSTRUCTION)


def _low_shelf(scene):
    _wall(scene)
    scene.solid(0.0, 0.0, 1.6, 0.35, 0.8, name="shelf")


def _deep_low_cabinet(scene):
    scene.solid(1.0, 1.0, 2.6, 1.6, 0.75, name="sideboard")


def _bed(scene):
    scene.solid(0.0, 1.0, 2.0, 2.4, 0.5, name="bed")


def _high_bed(scene):
    scene.solid(0.0, 1.0, 2.0, 2.4, 0.66, name="bed")


def _parapet(scene):
    scene.solid(0.0, 1.0, 3.0, 1.2, 1.0, cls=CONSTRUCTION)


def _stair_step(scene):
    for i in range(3):
        scene.solid(0.0, 1.0 + 0.29 * i, 1.2, 1.29 + 0.29 * i, 0.68 + 0.17 * i, cls=CONSTRUCTION)


def _radiator(scene):
    _wall(scene)
    scene.solid(0.5, 0.0, 2.0, 0.14, 0.72, cls=15, name="radiator", low=0.15)


def _box_stack(scene):
    scene.solid(1.0, 1.0, 1.8, 1.7, 0.4, cls=CONSTRUCTION)
    scene.solid(1.0, 1.0, 1.8, 1.7, 0.78, cls=CONSTRUCTION, low=0.4)


@pytest.mark.parametrize("build", [_window_sill, _deep_window_sill, _kitchen_counter, _unlabelled_counter, _low_shelf,
                                   _deep_low_cabinet, _bed, _high_bed, _parapet, _stair_step, _radiator, _box_stack])
def test_look_alikes_are_no_tables(build):
    scene = Scene()
    build(scene)
    tables, chairs, refused = scene.find()
    assert not tables and not chairs, ([(t.polygon.bounds, t.top_m) for t in tables], refused)


def test_surface_along_two_walls_keeps_its_l_outline():
    scene = Scene()
    scene.top(0.0, 0.0, 4.5, 2.2, 0.8, cls=CONSTRUCTION, keep=lambda x, y: (x < 0.55) | (y < 0.55) | (x + y < 1.8))
    tables, _, refused = scene.find()
    assert all(t.polygon.area < 0.7 * 4.5 * 2.2 for t in tables), refused


def test_flat_strip_labelled_chair_without_anything_under_it_is_no_chair():
    scene = Scene()
    scene.face((0.0, 0.0), (0.4, 0.0), 0.82, 0.90, name="chair")
    scene.table(3.0, 3.0, 4.6, 3.8)
    assert not scene.find()[1]


def test_stray_chair_labels_on_another_object_are_no_chair():
    scene = Scene()
    scene.solid(0.0, 0.0, 0.5, 0.5, 1.2, cls=CONSTRUCTION)  # a full block with a few points labelled chair on it
    scene.face((0.05, 0.25), (0.45, 0.25), 0.90, 0.96, name="chair")
    assert not scene.find()[1]


def _entity(x0, y0, x1, y1, label, number, scale=1.0):
    ring = [[x0 * scale, y0 * scale], [x1 * scale, y0 * scale], [x1 * scale, y1 * scale], [x0 * scale, y1 * scale]]
    return {"type": "polyline", "points": ring, "closed": True, "holes": [], "_furn_id": number, "_label": label, "_semantic_label": label}


def test_merge_replaces_fragments_and_doubles_nothing():
    scene = Scene()
    scene.table(0.0, 0.0, 1.6, 0.8)
    scene.table(3.0, 0.0, 4.6, 0.8)
    scene.chair(0.5, 1.2)
    tables, chairs, _ = scene.find()
    scale = 2.0  # local units per metre
    layers = {
        "A-FURN": [_entity(0.0, 0.0, 0.7, 0.8, "table", 1, scale), _entity(0.9, 0.1, 1.5, 0.7, "Möbel", 2, scale),
                   _entity(0.3, 1.0, 0.7, 1.4, "chair", 3, scale), _entity(3.0, 0.0, 4.6, 0.8, "cabinet", 4, scale),
                   _entity(6.0, 0.0, 6.5, 0.5, "shelf", 5, scale), _entity(0.4, 1.1, 0.6, 1.3, "Möbel", 6, scale)],
        "A-ANNO": [{"type": "text", "text": "Tisch h=0.75", "point": [0.5, 0.5], "height": 0.2, "_furn_id": 1},
                   {"type": "text", "text": "Zimmer", "point": [1.0, 1.0], "height": 0.2}],
    }
    report = merge_into_layers(layers, tables, chairs, scale)
    assert report == {"tables": 1, "chairs": 1, "replaced": 4, "unproven_chairs_removed": 0, "cabinets_cut_back": 0}  # the second top is what the plan calls a cabinet: kept
    labels = sorted(entity["_semantic_label"] for entity in layers["A-FURN"])
    assert labels == ["cabinet", "chair", "shelf", "table"]
    table = next(entity for entity in layers["A-FURN"] if entity["_semantic_label"] == "table")
    assert Polygon(table["points"]).area == pytest.approx(1.6 * 0.8 * scale**2, rel=0.1)
    texts = sorted(entity["text"] for entity in layers["A-ANNO"])
    assert texts == ["Stuhl", "Tisch h=0.75", "Zimmer"]
    numbers = [entity["_furn_id"] for entity in layers["A-FURN"]]
    assert len(set(numbers)) == len(numbers)


def test_plan_hook_reads_the_classified_cloud_and_writes_local_units(tmp_path):
    scene = Scene()
    scene.table(1.0, 1.0, 2.6, 1.8)
    scene.chair(1.5, 2.1)
    scene.top(5.0, 5.0, 6.6, 5.8, 0.80, cls=CONSTRUCTION)  # a shelving unit: full of material up to 2 m
    for z in (1.60, 1.90):
        scene.top(5.0, 5.0, 6.6, 5.8, z, cls=CONSTRUCTION)
    points, cls, names = (np.concatenate([part[i] for part in scene.parts]) for i in range(3))
    scale, floor = 2.0, 3.0  # local units per metre, floor height in local units
    rows = np.zeros(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("scalar_class", "u1"), ("fine_term", "u1")])
    rows["x"], rows["y"], rows["z"] = points[:, 0] * scale, points[:, 1] * scale, points[:, 2] * scale + floor
    rows["scalar_class"] = cls
    words = ["table", "chair"]
    rows["fine_term"] = [words.index(name) + 1 if name else 0 for name in names]
    folder = tmp_path / "products" / "classified"
    folder.mkdir(parents=True)
    header = "\n".join(["ply", "format binary_little_endian 1.0", f"element vertex {len(rows)}", "property float x", "property float y",
                        "property float z", "property uchar scalar_class", "property uchar fine_term", "end_header", ""])
    (folder / "classified.ply").write_bytes(header.encode("ascii") + rows.tobytes())
    (folder / "fine_labels.json").write_text(json.dumps({"labels": words}), encoding="utf-8")
    frame = Frame(np.zeros(3), 1.0, np.eye(3))
    rooms = [box(0.0, 0.0, 10.0, 10.0)]
    layers = {"A-FURN": [], "A-ANNO": []}
    report = add_office_furniture(layers, tmp_path, frame, floor, scale, rooms)
    assert (report["tables"], report["chairs"]) == (1, 1)
    table = next(entity for entity in layers["A-FURN"] if entity["_semantic_label"] == "table")
    assert Polygon(table["points"]).bounds == pytest.approx((2.0, 2.0, 5.2, 3.6), abs=0.15)
    assert "classified" in add_office_furniture(layers, tmp_path / "missing", frame, floor, scale, rooms)["skipped"]
    assert "rooms" in add_office_furniture(layers, tmp_path, frame, floor, scale, [])["skipped"]
    assert "no classified points" in add_office_furniture(layers, tmp_path, frame, floor, scale, [box(100.0, 100.0, 110.0, 110.0)])["skipped"]


def _sheet_on_a_wall(scene):
    scene.face((0.0, 0.0), (0.5, 0.0), 0.3, 1.4, name="chair")


def _shelf_band(scene):
    scene.top(0.0, 0.0, 3.0, 0.12, 0.75, name="chair")
    scene.face((0.0, 0.0), (3.0, 0.0), 0.02, 1.4, name="chair")


def _labelled_sill(scene):
    scene.face((0.0, 0.0), (3.0, 0.0), 0.02, 0.5, cls=WALL)
    scene.top(0.0, 0.0, 3.0, 0.35, 0.5, name="chair")


@pytest.mark.parametrize("build", [_sheet_on_a_wall, _shelf_band, _labelled_sill])
def test_chair_labels_without_a_seat_away_from_any_table_are_no_chair(build):
    scene = Scene()
    build(scene)
    chairs = scene.find()[1]
    assert not chairs, [c.polygon.bounds for c in chairs]


def test_a_chair_on_its_own_is_found_with_a_clean_rectangle_and_its_back():
    scene = Scene()
    scene.chair(1.0, 1.0)  # back towards -x
    chairs = scene.find()[1]
    assert len(chairs) == 1
    chair = chairs[0]
    assert chair.shape == "rect" and chair.back[0] < -0.9 and abs(chair.seat_m - 0.46) < 0.03
    assert len(chair.polygon.exterior.coords) == 5 and 0.18 < chair.polygon.area < 0.31


def test_stools_under_a_high_table_with_end_panels_are_single_round_seats():
    scene = Scene()
    scene.top(0.0, 0.0, 1.8, 1.1, 1.12, name="desk")
    for x in (0.0, 1.8):
        scene.face((x, 0.0), (x, 1.1), 0.02, 1.10, name="desk")
    for x in (0.0, 1.45):  # end pieces of the long sides, the middle stays open
        for y in (0.0, 1.1):
            scene.face((x, y), (x + 0.35, y), 0.02, 1.10, name="desk")
    stools = [(x, y) for x in (0.55, 0.95, 1.35) for y in (-0.05, 1.15)]
    for x, y in stools:
        scene.top(x - 0.19, y - 0.19, x + 0.19, y + 0.19, 0.74, name="chair", keep=lambda a, b, x=x, y=y: (a - x) ** 2 + (b - y) ** 2 <= 0.036)
        for dx in (-0.12, 0.12):
            scene.solid(x + dx - 0.015, y - 0.015, x + dx + 0.015, y + 0.015, 0.72, name="chair")
    tables, chairs, refused = scene.find()
    assert len(tables) == 1 and abs(tables[0].top_m - 1.12) < 0.02, refused
    assert len(chairs) == 6 and all(c.shape == "round" and c.polygon.area < 0.2 for c in chairs), [c.polygon.bounds for c in chairs]
    assert all(min(c.polygon.centroid.distance(Point(p)) for c in chairs) < 0.08 for p in stools)


def test_a_back_scanned_in_two_halves_is_one_chair():
    scene = Scene()
    scene.table(0.0, 0.0, 1.6, 0.8)
    for y0, y1 in ((0.05, 0.36), (0.42, 0.75)):  # one back panel with a hole
        scene.face((1.66, y0), (1.66, y1), 0.55, 0.95, name="chair")
    scene.solid(1.70, 0.38, 1.72, 0.40, 0.45, name="chair")
    assert len(scene.find()[1]) == 1


def test_a_platform_beside_a_railing_or_larger_than_a_table_is_no_table():
    scene = Scene()
    scene.top(0.0, 0.0, 1.8, 1.4, 0.75, cls=CONSTRUCTION)
    scene.face((0.0, 1.45), (1.8, 1.45), 0.75, 1.7, cls=8)  # railing along the landing
    scene.top(5.0, 0.0, 9.0, 3.0, 0.75, cls=CONSTRUCTION)  # 3 x 4 m podium
    tables, _, refused = scene.find()
    assert not tables, refused
    assert any("stairs" in r for r in refused) and any("larger" in r for r in refused)


def _item(identifier, semantic, outline):
    ring = [[float(x), float(y)] for x, y in list(outline.exterior.coords)[:-1]]
    return PlanFurniture(id=identifier, instance_id=None, label=semantic, semantic_label=semantic, catalogue_kind=None, layer="A-FURN",
                         footprint=ring, z_min=None, z_max=None, z_source="default", confidence=None, default_height_m=0.75)


def test_measured_table_and_chairs_keep_height_and_clean_shape_through_the_reconstruction():
    upm, floor = 2.0, 3.0
    table = _item("F001", "table", box(2.0, 2.0, 5.2, 3.6))
    chair = _item("F002", "chair", box(6.0, 2.0, 6.96, 3.0))
    stool = _item("F003", "chair", Point(9.0, 3.0).buffer(0.4, quad_segs=4))
    measured_item(table, {"kind": "table", "shape": "rect", "top": 0.82, "points": 900, "seat": None, "back": None}, floor, upm)
    measured_item(chair, {"kind": "chair", "shape": "rect", "top": 0.9, "points": 300, "seat": 0.46, "back": (1.0, 0.0)}, floor, upm)
    measured_item(stool, {"kind": "chair", "shape": "round", "top": 0.74, "points": 300, "seat": 0.74, "back": None}, floor, upm)
    assert (table.z_min, table.z_max) == (floor, pytest.approx(floor + 0.82 * upm))
    assert sorted(s["role"] for s in table.solids) == ["leg"] * 4 + ["top"]
    assert max(s["z_max"] for s in table.solids) == pytest.approx(table.z_max)
    back = next(s for s in chair.solids if s["role"] == "back")
    assert back["center"][0] > 6.8 and back["z_max"] == pytest.approx(floor + 0.9 * upm)  # at the +x side
    assert stool.z_max == pytest.approx(floor + 0.74 * upm) and {s["type"] for s in stool.solids} == {"cylinder"}
    before = (table.z_max, [dict(s) for s in table.solids])
    legs = np.random.default_rng(1).uniform((2.0, 2.0, floor), (5.2, 3.6, floor + 0.6), (2000, 3))  # only what stands under the top
    cloud = SceneCloud(legs, np.ones(len(legs), dtype=np.int64), np.zeros(len(legs), dtype=np.int64), ["table"])
    reconstruct_items([table, chair, stool], cloud, units_per_metre=upm, floor_z=floor, ceiling_z=floor + 2.5 * upm)
    assert (table.z_max, table.solids) == before and table.fit["measured_by"] == "office_furniture"


def _points(scene):
    points, names = (np.concatenate([part[i] for part in scene.parts]) for i in (0, 2))
    return points, names


def test_a_scan_instance_without_a_seat_away_from_tables_is_no_chair():
    stand, chair, unlabelled = Scene(), Scene(), Scene()
    stand.face((0.0, 0.0), (0.6, 0.0), 0.02, 1.1, name="chair")  # a flat sheet with chair labels
    chair.chair(0.3, 0.2)
    unlabelled.solid(0.05, 0.02, 0.55, 0.4, 0.6)  # a box with a level top, not labelled chair
    outline = box(0.0, -0.05, 0.6, 0.45)
    points, names = _points(stand)
    box_names = np.full(len(points), "box", dtype="<U20")
    assert disproven_chair(points, box_names, outline, [], 0.0, 1.0)  # the points say what it really is
    assert not disproven_chair(points, box_names, outline, [box(0.7, 0.0, 2.0, 0.8)], 0.0, 1.0)  # a chair at a table stays
    for label in ("", "chair", "armchair", "office chair", "bar stool"):  # no label proves nothing; seats of any kind stay
        assert not disproven_chair(points, np.full(len(points), label, dtype="<U20"), outline, [], 0.0, 1.0), label


@pytest.mark.parametrize("fine,added", [("", 1), ("box", 0)])
def test_discover_drops_a_chair_instance_only_on_counter_evidence(fine, added):
    scene = Scene()
    for x in (0.0, 0.45):
        for y in (0.0, 0.4):
            scene.solid(x, y, x + 0.05, y + 0.05, 0.9, name="chair")
    points = _points(scene)[0]
    words = ["chair", "box"]
    cloud = SceneCloud(points, np.zeros(len(points), dtype=np.int64), np.full(len(points), 7, dtype=np.int64), words)
    cloud.fine[:] = words.index(fine) + 1 if fine else 0
    found = discover_missing_items([], cloud, {7: "chair"}, units_per_metre=1.0, floor_z=0.0, item_factory=PlanFurniture, skipped=[])
    assert len(found) == added


def test_without_fine_labels_the_plan_keeps_its_chairs_and_says_so(tmp_path):
    scene = Scene()
    scene.table(1.0, 1.0, 2.6, 1.8, name="")
    points, cls, _ = (np.concatenate([part[i] for part in scene.parts]) for i in range(3))
    rows = np.zeros(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("scalar_class", "u1")])
    rows["x"], rows["y"], rows["z"], rows["scalar_class"] = points[:, 0], points[:, 1], points[:, 2], cls
    folder = tmp_path / "products" / "classified"
    folder.mkdir(parents=True)
    header = "\n".join(["ply", "format binary_little_endian 1.0", f"element vertex {len(rows)}", "property float x", "property float y",
                        "property float z", "property uchar scalar_class", "end_header", ""])
    (folder / "classified.ply").write_bytes(header.encode("ascii") + rows.tobytes())
    layers = {"A-FURN": [_entity(5.0, 5.0, 5.5, 5.5, "chair", 1), _entity(7.0, 5.0, 7.5, 5.5, "chair", 2)], "A-ANNO": []}
    report = add_office_furniture(layers, tmp_path, Frame(np.zeros(3), 1.0, np.eye(3)), 0.0, 1.0, [box(0.0, 0.0, 10.0, 10.0)])
    assert "no fine labels" in report["note"]
    assert sum(e.get("_semantic_label") == "chair" for e in layers["A-FURN"]) == 2


def test_a_photo_cloud_chair_without_a_seat_surface_is_kept_when_its_legs_show():
    scene = Scene()
    for x in (0.1, 0.45):
        for y in (0.05, 0.4):
            scene.solid(x - 0.02, y - 0.02, x + 0.02, y + 0.02, 0.45, name="chair")
    scene.face((0.08, 0.05), (0.08, 0.4), 0.55, 0.9, name="chair")
    assert not disproven_chair(*_points(scene), box(0.0, -0.05, 0.6, 0.5), [], 0.0, 1.0)


def test_a_measured_chair_is_not_rejected_for_the_air_inside_it():
    class EmptySpace:
        settings = {"plan_floor_contact_z_m": 0.1, "plan_empty_share": 0.8}

        def furniture_points(self, colmap_only):
            return np.zeros((0, 3)), None

        def free_share(self, *_):
            return 1.0

    measured, other = _item("F001", "chair", box(0.0, 0.0, 0.5, 0.5)), _item("F002", "chair", box(2.0, 0.0, 2.5, 0.5))
    measured_item(measured, {"kind": "chair", "shape": "rect", "top": 0.9, "points": 300, "seat": 0.46, "back": (1.0, 0.0)}, 0.0, 1.0)
    assert _apply_depth_rules([measured, other], EmptySpace(), 1.0, 0.0, None) == [measured]


def test_a_plan_chair_the_points_refute_is_removed():
    layers = {"A-FURN": [_entity(0.0, 0.0, 0.5, 0.5, "chair", 1), _entity(3.0, 0.0, 3.5, 0.5, "chair", 2)],
              "A-ANNO": [{"type": "text", "text": "Stuhl", "point": [0.2, 0.2], "height": 0.1, "_furn_id": 1}]}
    report = merge_into_layers(layers, [], [], 1.0, disproven=lambda shape: shape.centroid.x < 1.0)
    assert report["unproven_chairs_removed"] == 1
    assert [e["_furn_id"] for e in layers["A-FURN"]] == [2] and not layers["A-ANNO"]


def _merged_with_outline(scene, outline):
    """The plan has ``outline`` as a shelf; returns the layers after the furniture step on ``scene``."""
    points, cls, names = (np.concatenate([part[i] for part in scene.parts]) for i in range(3))
    tables, chairs = find_office_furniture(points[:, :2], points[:, 2], cls, names, [])
    layers = {"A-FURN": [dict(_entity(*outline, "shelf", 1))], "A-ANNO": [{"type": "text", "text": "Regal", "point": [0.5, 1.0], "_furn_id": 1}]}
    merge_into_layers(layers, tables, chairs, 1.0, free=lambda table: free_top(table, points[:, :2], points[:, 2], cls, chairs))
    return {label: [Polygon(e["points"]) for e in layers["A-FURN"] if e["_semantic_label"] == label] for label in ("shelf", "table", "desk", "chair")}


def test_a_free_table_replaces_a_wrong_cabinet_outline_and_the_real_cabinet_stays():
    scene = Scene()
    scene.solid(0.0, -0.9, 1.5, 0.0, 0.90, name="table")  # a corpus at the end of the desk, under the same outline
    scene.table(0.0, 0.05, 1.5, 3.25, name="desk")
    for y in (0.6, 1.6, 2.6):
        scene.chair(-0.15, y)
        scene.chair(1.65, y, back_dx=0.22)
    after = _merged_with_outline(scene, (0.0, -0.9, 1.5, 2.4))
    assert len(after["desk"]) == 1 and after["desk"][0].area == pytest.approx(1.5 * 3.2, rel=0.1)
    assert len(after["shelf"]) == 1
    assert after["shelf"][0].area == pytest.approx(1.5 * 0.9, rel=0.15)
    assert after["shelf"][0].intersection(after["desk"][0]).area < 0.05


def _cupboard(scene):  # a closed sideboard with a chair on either side of it in front
    scene.solid(0.0, 0.0, 0.6, 2.0, 0.75, name="table")
    scene.chair(0.95, 0.5, back_dx=0.22)
    scene.chair(0.95, 1.4, back_dx=0.22)


def _counter_with_stools(scene):  # closed front, stools at the other long side under the overhang
    scene.top(0.0, 0.0, 0.9, 2.4, 0.92, name="table")
    scene.face((0.0, 0.0), (0.0, 2.4), 0.02, 0.92)
    scene.solid(0.0, 0.0, 0.55, 2.4, 0.90)
    for y in (0.4, 1.2, 2.0):
        scene.chair(1.0, y, back_dx=0.22)


@pytest.mark.parametrize("build", [_cupboard, _counter_with_stools])
def test_a_real_cabinet_or_counter_with_seats_keeps_its_outline(build):
    scene = Scene()
    build(scene)
    after = _merged_with_outline(scene, (0.0, 0.0, 0.9 if build is _counter_with_stools else 0.6, 2.4 if build is _counter_with_stools else 2.0))
    assert len(after["shelf"]) == 1 and not after["table"] and not after["desk"]
    assert after["shelf"][0].area == pytest.approx(2.16 if build is _counter_with_stools else 1.2)


def _high_bed_on_legs(scene):  # thick mattress, nothing to the floor, no label
    scene.solid(0.0, 0.0, 0.9, 2.0, 0.70, name="", low=0.45)
    for x in (0.0, 0.85):
        for y in (0.0, 1.95):
            scene.solid(x, y, x + 0.05, y + 0.05, 0.45, name="")


def _mattress_stack(scene):
    scene.solid(0.0, 0.0, 0.9, 2.0, 0.70, name="")


def _crate(scene):
    scene.solid(0.0, 0.0, 0.8, 1.2, 0.70, name="")


def _labelled_cabinet(scene):
    scene.solid(0.0, 0.0, 0.6, 2.0, 0.75, name="table")


@pytest.mark.parametrize("build", [_high_bed_on_legs, _mattress_stack, _crate, _labelled_cabinet])
def test_a_body_without_room_under_its_plate_is_no_table(build):
    scene = Scene()
    build(scene)
    tables, _, refused = scene.find()
    assert not tables, ([(t.polygon.bounds, t.top_m) for t in tables], refused)


def _table_item(identifier, x1, y1, top, floor=3.0):
    item = _item(identifier, "table", box(0.0, 0.0, x1, y1))
    item.z_min, item.z_max, item.z_source = floor, floor + top, "points"
    return item


@pytest.mark.parametrize("residual", ["none", "split", "two heights", "narrow", "plate"])
def test_only_a_connected_table_top_survives_a_later_desk(residual):
    from samcloud.bim.furniture_recon.settings import ReconSettings

    floor, upm = 3.0, 2.0
    table = _table_item("F1", 2.8, 1.4, 1.8)
    table.instance_id = 7
    x, y = np.meshgrid(np.arange(0.1, 1.32, 0.02), np.arange(0.1, 0.62, 0.02))
    z = np.full_like(x, 0.75)
    if residual == "none":
        z[x >= 0.7] = 0.45
    elif residual == "split":
        z[(x > 0.94) & (x < 1.12)] = 0.45
    elif residual == "two heights":
        z[x > 1.0] = 0.63
    elif residual == "narrow":
        z[x > 1.11] = 0.45  # only 38 cm left
    else:
        z[x > 1.13] = 0.45  # exactly 40 cm left
    xyz = np.column_stack((x.ravel(), y.ravel(), z.ravel())) * upm + [0, 0, floor]
    cloud = SceneCloud(xyz, np.ones(len(xyz), int), np.full(len(xyz), 7), ["table"])
    reconstruct_items([table], cloud, units_per_metre=upm, floor_z=floor, ceiling_z=8.0,
                      settings=ReconSettings(min_points=len(xyz) + 1))
    plan = BuildingPlan("test", "1", "1", upm, {}, floor, 8.0, furniture=[table])
    plan = BuildingPlan.from_dict(plan.to_dict())
    desk = _item("F2", "desk", box(0, 0, 1.4, 1.4))
    measured_item(desk, {"kind": "desk", "shape": "rect", "top": 0.75, "points": 500}, floor, upm)
    plan.furniture.append(desk)
    data = plan.to_dict()
    assert data == plan.to_dict() == BuildingPlan.from_dict(data).to_dict()
    assert data["furniture"][-1] == desk.to_dict()
    if residual == "plate":
        reduced, _ = data["furniture"]
        assert Polygon(reduced["footprint"]).bounds == pytest.approx((1.44, 0.20, 2.24, 1.2))
        assert reduced["z_max"] == pytest.approx(4.5)
        assert reduced["solids"][0]["role"] == "top"
    else:
        assert len(data["furniture"]) == 1
    for label, top in (("chair", 0.75), ("monitor", 0.75), ("sideboard", 0.5)):
        desk.semantic_label, desk.z_max = label, floor + upm * top
        assert plan.to_dict()["furniture"][0] == table.to_dict()


def test_a_plan_table_that_cannot_be_one_is_not_called_a_table():
    sliver, low, small_low, coffee, desk = (_table_item("F1", 0.01, 0.23, 0.37), _table_item("F2", 0.35, 0.29, 0.2),
                                            _table_item("F3", 0.54, 0.54, 0.48), _table_item("F4", 1.1, 0.6, 0.4), _table_item("F5", 1.6, 0.8, 0.75))
    x, y = np.meshgrid(np.arange(0.0, 1.1, 0.02), np.arange(0.0, 0.6, 0.02))  # a level top at 0.40 only for F4
    plate = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 0.40)))  # heights above the floor
    kept, report = check_table_items([sliver, low, small_low, coffee, desk], plate, 3.0, 1.0)
    assert [item.id for item in kept] == ["F2", "F3", "F4", "F5"]
    assert [item.semantic_label for item in kept] == ["furniture", "furniture", "coffee table", "table"]
    assert [entry["id"] for entry in report] == ["F1", "F2", "F3"]


def test_a_chair_is_only_added_with_a_seat_label_legs_or_a_seat_with_room_under_it():
    chair, crate, rack = Scene(), Scene(), Scene()
    chair.chair(0.3, 0.2)
    crate.solid(0.05, 0.02, 0.55, 0.4, 0.45)  # a level top at seat height, closed to the floor
    for y in (0.0, 0.4):  # two long beams on the floor and an upright board
        rack.face((0.0, y), (0.8, y), 0.05, 0.12)
    rack.face((0.4, 0.0), (0.4, 0.4), 0.12, 1.0)
    for scene, proven in ((chair, True), (crate, False), (rack, False)):
        points, names = _points(scene)
        outline = box(*points[:, :2].min(0), *points[:, :2].max(0))
        unlabelled = np.full(len(points), "", dtype="<U20")
        assert proven_new_chair(points, unlabelled, outline, 0.0, 1.0) == proven
        assert proven_new_chair(points, np.full(len(points), "table", dtype="<U20"), outline, 0.0, 1.0) == proven
        assert proven_new_chair(points, np.full(len(points), "armchair", dtype="<U20"), outline, 0.0, 1.0)
