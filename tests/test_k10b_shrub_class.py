# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""(maintainer decision 2026-12-07 16:40): there is NO separate point class "shrub" -- shrubs stay *low vegetation*.

Checks that the class file, the LAS codes and the locales have no shrub class (no new class ID, indoor untouched) and
that class_refine R2 keeps turning the woody labels of a shrub component into low vegetation (green roofs stay low
vegetation too).  Shrub *volumes* are vegetation elements of the outdoor model (tests/test_k10b_trees_attributes.py).
"""

from __future__ import annotations

import json

import numpy as np

from samcloud.app import i18n
from samcloud.classification.service import class_las_codes
from samcloud.core.paths import CONFIG_DIRECTORY
from samcloud.engine.class_refine.config import load_settings, section_for
from samcloud.engine.class_refine.context import RefineContext
from samcloud.engine.class_refine.rules import run_rules
from samcloud.engine.class_refine.stage import class_names

GLOBAL_CLASSES = CONFIG_DIRECTORY / "classes.json"
OUTDOOR_NAMES = [
    "ground", "road", "sidewalk", "curb", "low vegetation", "tree", "building", "vehicle", "construction machinery",
    "utility pole", "traffic sign", "fence", "outdoor wall", "power line", "construction material", "water", "window",
    "stairs", "column", "beam", "steel structure", "manhole", "tree trunk", "road marking",
]
OUTDOOR_CODES = [1, 2, 11, 73, 74, 3, 5, 6, 91, 151, 84, 81, 77, 72, 14, 180, 9, 104, 105, 108, 109, 110, 75, 95, 82]
INDOOR_CODES = [1, 180, 100, 101, 102, 103, 104, 105, 107, 108, 109, 110, 111, 112, 113, 114, 116, 117, 120, 121]


def test_no_shrub_point_class_and_no_new_class_id():
    config = json.loads(GLOBAL_CLASSES.read_text(encoding="utf-8"))
    names = [row.split(",")[0].strip() for row in config["outdoor"]]
    assert names == OUTDOOR_NAMES and "shrub" not in names
    assert config["las_codes"]["outdoor"] == OUTDOOR_CODES and 94 not in config["las_codes"]["outdoor"]
    assert config["las_codes"]["indoor"] == INDOOR_CODES
    assert class_las_codes("outdoor", config) == OUTDOOR_CODES
    assert any("shrubs" in row and "bushes" in row for row in config["outdoor"] if row.startswith("low vegetation"))


def test_locales_have_no_shrub_class():
    for language in ("de", "en"):
        table = json.loads((CONFIG_DIRECTORY.parent / "samcloud" / "app" / "locales" / language / "classes.json").read_text(encoding="utf-8"))
        assert "shrub" not in table
    assert i18n is not None


# --------------------------------------------------------------------------- 4. class_refine R2
GREEN = (60, 140, 50)
BROWN = (110, 80, 50)
GREY = (128, 128, 128)


class _Scene:
    def __init__(self, seed: int = 7):
        self.rng = np.random.default_rng(seed)
        self.xyz: list[np.ndarray] = []
        self.rgb: list[np.ndarray] = []
        self.cls: list[np.ndarray] = []

    def add(self, points, label, colour, noise=0.0) -> slice:
        start = sum(len(part) for part in self.xyz)
        points = np.asarray(points, dtype=np.float64)
        if noise:
            points = points + self.rng.normal(0, noise, points.shape)
        self.xyz.append(points)
        self.rgb.append(np.tile(np.asarray(colour, np.uint8), (len(points), 1)))
        self.cls.append(np.full(len(points), label, dtype=np.uint8))
        return slice(start, start + len(points))

    def plane(self, x0, x1, y0, y1, z, step, label, colour, noise=0.004) -> slice:
        xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
        return self.add(np.column_stack((xs.ravel(), ys.ravel(), np.full(xs.size, z))), label, colour, noise)

    def blob(self, centre, radii, count, label, colour) -> slice:
        direction = self.rng.normal(size=(count, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        scale = self.rng.random(count) ** (1 / 3)
        return self.add(np.asarray(centre) + direction * scale[:, None] * np.asarray(radii), label, colour)

    def arrays(self):
        return np.vstack(self.xyz), np.vstack(self.rgb), np.concatenate(self.cls)


def _build_scene(names: list[str]):
    oid = names.index
    scene = _Scene()
    xs, ys = np.meshgrid(np.arange(0, 40, 0.1), np.arange(0, 40, 0.1))
    under_roof = (xs >= 19.5) & (xs <= 30.5) & (ys >= 19.5) & (ys <= 30.5)  # no ground points below the building
    ground = scene.add(np.column_stack((xs[~under_roof], ys[~under_roof], np.zeros(int((~under_roof).sum())))),
                       oid("ground"), (140, 120, 90), 0.004)
    shrub_points = scene.rng.normal(size=(1800, 3))
    shrub_points /= np.linalg.norm(shrub_points, axis=1, keepdims=True)
    shrub_points = np.array([4.0, 4.0, 0.6]) + shrub_points * (scene.rng.random((1800, 1)) ** (1 / 3)) * 0.6
    shrub = scene.add(shrub_points[shrub_points[:, 2] > 0.05], oid("tree"), GREEN)  # 1.2 m, the model called it tree
    lawn = scene.plane(28, 36, 2, 10, 0.02, 0.1, oid("low vegetation"), GREEN)
    zs = np.repeat(np.arange(0.05, 3.0, 0.05), 40)
    angle = scene.rng.random(len(zs)) * 2 * np.pi
    trunk = scene.add(np.column_stack((10 + 0.15 * np.cos(angle), 10 + 0.15 * np.sin(angle), zs)), oid("tree trunk"), BROWN, 0.005)
    crown = scene.blob((10, 10, 6.0), (2.5, 2.5, 2.0), 20000, oid("tree"), GREEN)  # tree, up to 8 m
    roof = scene.plane(20, 25, 20, 30, 10.0, 0.1, oid("building"), (150, 70, 60))
    green_roof = scene.plane(25, 30, 20, 30, 10.03, 0.1, oid("low vegetation"), GREEN)  # flat green roof at 10 m
    xyz, rgb, labels = scene.arrays()
    return xyz, rgb, labels, {"ground": ground, "shrub": shrub, "lawn": lawn, "trunk": trunk, "crown": crown,
                              "roof": roof, "green_roof": green_roof}


def _run_r2(names: list[str], labels, xyz, rgb):
    section = section_for(load_settings(), "outdoor")
    for name in list(section["rules"]):
        section["rules"][name] = {**section["rules"][name], "enabled": name == "vegetation_split"}
    context = RefineContext(xyz, rgb, labels, names, None, section, "outdoor")
    final, reports = run_rules(context)
    return final, {entry["rule"]: entry for entry in reports}


def test_r2_shrub_component_stays_low_vegetation():
    names = class_names("outdoor")
    assert "shrub" not in names
    xyz, rgb, labels, part = _build_scene(names)
    final, reports = _run_r2(names, labels, xyz, rgb)
    low_id, tree_id = names.index("low vegetation"), names.index("tree")
    assert np.mean(final[part["shrub"]] == low_id) > 0.98               # 1.2 m woody shrub labelled tree -> low vegetation
    assert np.all(final[part["lawn"]] == low_id)
    assert np.mean(final[part["crown"]] == tree_id) > 0.98              # the 8 m tree stays tree
    assert np.all(final[part["green_roof"]] == low_id)                  # flat green roof stays low vegetation
    assert np.all(final[part["roof"]] == names.index("building"))
    assert "low_to_shrub" not in reports["vegetation_split"]
    assert reports["vegetation_split"]["tree_to_shrub"] > 0
