# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Tables, table rows and chairs from classified points, with look-alikes that must not become tables (synthetic)."""

import json

import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box

from samcloud.dxf.las_source import Frame
from samcloud.ortho.vector.office_furniture import add_office_furniture, find_office_furniture, merge_into_layers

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
    assert report == {"tables": 1, "chairs": 1, "replaced": 4}  # the second top is what the plan calls a cabinet: kept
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
    assert add_office_furniture(layers, tmp_path / "missing", frame, floor, scale, rooms) == {}
