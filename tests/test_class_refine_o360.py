# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Class refinement additions for 360 / unreferenced outdoor models: whole trees, surface islands, speckled surfaces."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from test_class_refine import GREEN, GREY, BROWN, OUT, Scene, blob, ground_scene, oid, refine, section


def _tree_scene(seed: int = 5):
    """Ground + lawn (low vegetation, linked to the trunk) + a tree: trunk, low branches (labelled low vegetation) and a crown."""
    scene = Scene(seed)
    ground = ground_scene(scene)
    lawn_pts = np.column_stack((scene.rng.uniform(4, 16, 30000), scene.rng.uniform(4, 16, 30000),
                                scene.rng.uniform(0.0, 0.25, 30000)))
    lawn = scene.add(lawn_pts, oid("low vegetation"), GREEN)
    zs = np.repeat(np.arange(0.05, 2.6, 0.03), 40)
    angle = scene.rng.random(len(zs)) * 2 * np.pi
    trunk = scene.add(np.column_stack((10 + 0.15 * np.cos(angle), 10 + 0.15 * np.sin(angle), zs)), oid("tree trunk"), BROWN)
    crown_pts = blob(scene.rng, (10, 10, 4.2), (2.2, 2.2, 1.6), 12000)             # base ~2.6 m, top ~5.8 m
    crown = scene.add(crown_pts, oid("tree"), GREEN)
    # low branches 1.0 .. 2.3 m: SAM called them low vegetation; they hang under the crown, connected to it
    br = np.column_stack((10 + scene.rng.uniform(-1.4, 1.4, 4000), 10 + scene.rng.uniform(-1.4, 1.4, 4000),
                          scene.rng.uniform(1.0, 2.3, 4000)))
    branches = scene.add(br, oid("low vegetation"), GREEN)
    # undergrowth 0.6 .. 1.0 m 2 m away from the trunk, directly under a high crown part, no contact with the branches
    under_pts = np.column_stack((12.0 + scene.rng.uniform(0, 0.8, 1500), 12.0 + scene.rng.uniform(0, 0.8, 1500),
                                 scene.rng.uniform(0.6, 1.0, 1500)))
    under = scene.add(under_pts, oid("low vegetation"), GREEN)
    xyz, rgb, labels = scene.arrays()
    return xyz, rgb, labels, dict(ground=ground, lawn=lawn, trunk=trunk, crown=crown, branches=branches, under=under)


def test_tree_linked_to_a_lawn_stays_a_tree_and_the_lawn_stays_low_vegetation():
    xyz, rgb, labels, part = _tree_scene()
    final, reports, _ = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", vegetation_split=True))
    assert np.mean(final[part["crown"]] == oid("tree")) > 0.98                    # the lawn did not pull the tree under 2 m
    assert reports["vegetation_split"]["tree_components"] >= 1
    assert np.mean(final[part["lawn"]] == oid("low vegetation")) > 0.99
    assert np.mean(final[part["ground"]] == oid("ground")) > 0.999


def test_whole_tree_low_branches_are_tree_undergrowth_and_grass_skirt_stay_low():
    xyz, rgb, labels, part = _tree_scene()
    final, reports, _ = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", vegetation_split=True, tree_whole=True))
    branches = final[part["branches"]]
    assert np.mean(branches == oid("tree")) > 0.9                                   # low branches belong to the crown
    assert reports["tree_whole"]["low_to_tree"] > 3000
    assert np.mean(final[part["trunk"]][xyz[part["trunk"], 2] > 0.5] == oid("tree trunk")) > 0.9   # trunk class kept
    assert np.mean(final[part["lawn"]] == oid("low vegetation")) > 0.99            # grass skirt < 0.5 m stays
    assert np.mean(final[part["under"]] == oid("low vegetation")) > 0.95           # gap to the crown base > 1 m: separate


def test_tree_whole_is_skipped_without_a_crown():
    scene = Scene(6)
    ground_scene(scene)
    pts = blob(scene.rng, (10, 10, 0.6), (0.8, 0.8, 0.6), 3000)
    scene.add(pts[pts[:, 2] > 0.1], oid("low vegetation"), GREEN)
    xyz, rgb, labels = scene.arrays()
    final, reports, _ = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", tree_whole=True))
    assert reports["tree_whole"]["skipped"] == "no tree crown" and np.array_equal(final, labels)


def _pavement_scene(seed: int = 7):
    """20 x 20 m pavement (sidewalk, grey) with islands of 1 x 1 m: a speckle (grey, same height), a green patch, a raised
    grey patch (6 cm step) and a grey patch the images support; plus a 8 x 4 m lawn that is too large to be an island."""
    scene = Scene(seed)
    base = scene.plane(0, 20, 0, 20, 0.0, 0.05, oid("sidewalk"), GREY)
    patches = {}
    for name, (x0, y0, label, colour, z) in {
        "speckle": (2, 2, "low vegetation", GREY, 0.0), "green": (6, 2, "low vegetation", GREEN, 0.0),
        "step": (10, 2, "ground", GREY, 0.06), "seen": (14, 2, "low vegetation", GREY, 0.0),
    }.items():
        patches[name] = (x0, y0, label, colour, z)
    xyz, rgb, labels = scene.arrays()
    out_slices = {}
    for name, (x0, y0, label, colour, z) in patches.items():
        inside = (xyz[:, 0] >= x0) & (xyz[:, 0] < x0 + 1) & (xyz[:, 1] >= y0) & (xyz[:, 1] < y0 + 1)
        xyz[inside, 2] += z
        labels[inside] = oid(label)
        rgb[inside] = np.clip(np.asarray(colour) + scene.rng.integers(-6, 7, (int(inside.sum()), 3)), 0, 255)
        out_slices[name] = inside
    lawn = (xyz[:, 0] >= 6) & (xyz[:, 0] < 14) & (xyz[:, 1] >= 10) & (xyz[:, 1] < 14)
    labels[lawn] = oid("low vegetation")
    rgb[lawn] = np.clip(np.asarray(GREEN) + scene.rng.integers(-6, 7, (int(lawn.sum()), 3)), 0, 255)
    out_slices["lawn"] = lawn
    scores = {"win1_class": labels.copy(), "win1_views": np.full(len(labels), 3, np.uint16),
              "win2_class": np.zeros(len(labels), np.uint8), "win2_views": np.zeros(len(labels), np.uint16)}
    return xyz, rgb, labels, scores, out_slices, base


def test_surface_islands_join_only_the_unsupported_speckle():
    xyz, rgb, labels, scores, parts, base = _pavement_scene()
    scores["win1_class"][parts["speckle"]] = oid("sidewalk")                         # the images call the speckle pavement
    scores["win1_class"][parts["seen"]] = oid("low vegetation")                      # the images agree with this patch
    scores["win1_views"][parts["seen"]] = 5
    final, reports, _ = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", surface_islands=True), scores)
    assert np.mean(final[parts["speckle"]] == oid("sidewalk")) > 0.95                # no support: joins the pavement
    assert np.mean(final[parts["green"]] == oid("low vegetation")) > 0.95            # colour differs: kept
    assert np.mean(final[parts["step"]] == oid("ground")) > 0.95                     # a height step is a real boundary
    assert np.mean(final[parts["seen"]] == oid("low vegetation")) > 0.95             # multi-view SAM evidence: kept
    assert np.mean(final[parts["lawn"]] == oid("low vegetation")) > 0.99             # large region: no island
    assert reports["surface_islands"]["islands_joined"] > 0


def _speckled_scene(seed: int = 8):
    """Pavement (x < 10) and a 10 cm higher lawn (x >= 10), each with 15 % points of the other class sprinkled in."""
    scene = Scene(seed)
    left = scene.plane(0, 10, 0, 20, 0.0, 0.04, oid("sidewalk"), GREY)
    right = scene.plane(10, 20, 0, 20, 0.10, 0.04, oid("low vegetation"), GREEN)
    xyz, rgb, labels = scene.arrays()
    rng = np.random.default_rng(3)
    flip = rng.random(len(labels)) < 0.15
    labels = labels.copy()
    labels[flip & (xyz[:, 0] < 10)] = oid("low vegetation")
    labels[flip & (xyz[:, 0] >= 10)] = oid("sidewalk")
    return xyz, rgb, labels, flip


def test_surface_mixed_makes_speckled_areas_clean_and_keeps_the_height_edge():
    xyz, rgb, labels, flip = _speckled_scene()
    final, reports, _ = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", surface_mixed=True))
    left, right = xyz[:, 0] < 9.5, xyz[:, 0] >= 10.5
    assert np.mean(final[left] == oid("sidewalk")) > 0.99 and np.mean(final[right] == oid("low vegetation")) > 0.99
    assert np.mean(labels[left] == oid("sidewalk")) < 0.9                            # it was speckled before
    edge = (np.abs(xyz[:, 0] - 10.0) < 0.3) & ~flip                                    # the correctly labelled points at the step
    assert np.mean(final[edge] == labels[edge]) > 0.99                               # the 10 cm step is a real boundary
    assert reports["surface_mixed"]["mixed_cells"] > 0


def test_surface_rules_leave_other_classes_alone():
    xyz, rgb, labels, parts, = _tree_scene()[:4]
    final, _, _ = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", surface_islands=True, surface_mixed=True))
    other = ~np.isin(labels, [oid("ground"), oid("road"), oid("sidewalk"), oid("low vegetation")])
    assert np.array_equal(final[other], labels[other])


def test_pipeline_runs_outdoor_refinement_for_a_levelled_local_model_only_with_a_known_scale(tmp_path):
    from samcloud.engine import pipeline
    from samcloud.engine.profiles.cloud_io import write_cloud

    scene = Scene(9)
    ground_scene(scene)
    pts = blob(scene.rng, (10, 10, 0.6), (0.9, 0.9, 0.6), 3000)
    scene.add(pts[pts[:, 2] > 0.05], oid("ground"), GREEN)                            # a shrub the model called ground
    xyz, rgb, labels = scene.arrays()
    vertex = np.zeros(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"),
                                       ("blue", "u1"), ("scalar_class", "u1")])
    for k, axis in enumerate("xyz"):
        vertex[axis] = xyz[:, k]
    for k, channel in enumerate(("red", "green", "blue")):
        vertex[channel] = rgb[:, k]
    vertex["scalar_class"] = labels
    reports = tmp_path / "reports"
    reports.mkdir()
    ply = tmp_path / "classified.ply"
    args = SimpleNamespace(class_set="outdoor", classes_json=None, classification_engine="sam3")
    summary = SimpleNamespace(settings={}, record_stage=lambda *a: None)

    write_cloud(ply, vertex)
    pipeline._class_refine_stage(args, tmp_path / "scores.npz", ply, summary, reports, georeferenced=False)
    assert summary.settings["class_refine"]["skipped"] == "not georeferenced"         # no gravity report: only the paint rule ran, nothing changed
    assert [r["rule"] for r in summary.settings["class_refine"]["rules"] if r["enabled"]] == ["road_markings"]
    (reports / "gravity_alignment.json").write_text("{}", encoding="utf-8")
    summary.settings = {}
    pipeline._class_refine_stage(args, tmp_path / "scores.npz", ply, summary, reports, georeferenced=False)
    assert summary.settings["class_refine"]["skipped"] == "scale unknown"             # levelled, but its thresholds are metres: only paint
    assert [r["rule"] for r in summary.settings["class_refine"]["rules"] if r["enabled"]] == ["road_markings"]
    (tmp_path / "project.samcloud.yml").write_text("settings:\n  scale:\n    cloud_units: metric\n", encoding="utf-8")
    summary.settings = {}
    pipeline._class_refine_stage(args, tmp_path / "scores.npz", ply, summary, reports, georeferenced=False)
    assert "skipped" not in summary.settings["class_refine"] and summary.settings["class_refine"]["mode"] == "apply"
    assert summary.settings["class_refine"]["changed_points"] > 0


def _levelled_project(tmp_path, scale: str | None):
    project = tmp_path / "p"
    reports = project / "reports"
    reports.mkdir(parents=True)
    (reports / "gravity_alignment.json").write_text("{}", encoding="utf-8")
    if scale:
        (project / "project.samcloud.yml").write_text(f"settings:\n  scale:\n    {scale}\n", encoding="utf-8")
    return reports


def test_geometry_refinement_of_a_local_model_needs_a_known_scale_and_gets_its_units(tmp_path):
    from samcloud.engine import pipeline

    assert pipeline._geometry_refinement_possible(None, True) == 1.0                           # georeferenced: as before
    assert pipeline._geometry_refinement_possible(None, False) is None
    assert pipeline._geometry_refinement_possible(_levelled_project(tmp_path / "a", None), False) is None   # scale unknown
    assert pipeline._geometry_refinement_possible(_levelled_project(tmp_path / "b", "units_per_metre: 0.3"), False) == 0.3
    assert pipeline._geometry_refinement_possible(_levelled_project(tmp_path / "c", "cloud_units: metric"), False) == 1.0
    assert pipeline._geometry_refinement_possible(_levelled_project(tmp_path / "e", "cloud_units: metric"), False, None, "indoor") is None
    assert pipeline._geometry_refinement_possible(None, True, None, "indoor") == 1.0           # georeferenced: unchanged
    unlevelled = tmp_path / "d" / "reports"
    unlevelled.mkdir(parents=True)
    assert pipeline._geometry_refinement_possible(unlevelled, False) is None                   # no gravity report: z not known up


def test_outdoor_class_refinement_converts_a_known_local_scale_to_metres(tmp_path, monkeypatch):
    from samcloud.engine import class_refine, pipeline

    seen = []
    sections = []
    monkeypatch.setattr(class_refine, "run_stage", lambda *a, **k: (seen.append(k["units_per_metre"]), sections.append(a[3]), None)[-1])
    args = SimpleNamespace(class_set="outdoor", classes_json=None, classification_engine="sam3")
    summary = SimpleNamespace(settings={}, record_stage=lambda *a: None)
    for case, scale, expected in (("a", "units_per_metre: 0.3", 0.3), ("c", "cloud_units: metric", 1.0)):
        reports = _levelled_project(tmp_path / case, scale)
        ply = reports.parent / "classified.ply"
        ply.write_bytes(b"x")
        pipeline._class_refine_stage(args, reports / "scores.npz", ply, summary, reports, georeferenced=False)
        assert seen[-1] == expected, case
    reports = _levelled_project(tmp_path / "b", None)                                           # unknown scale: not run at all
    ply = reports.parent / "classified.ply"
    ply.write_bytes(b"x")
    count = len(seen)
    pipeline._class_refine_stage(args, reports / "scores.npz", ply, summary, reports, georeferenced=False)
    assert len(seen) == count + 1 and list(sections[-1]["outdoor"]["rules"]) == ["road_markings"]   # unknown scale: only the paint rule
    seen.clear()
    pipeline._class_refine_stage(args, reports / "scores.npz", ply, summary, reports, georeferenced=True)
    assert seen == [1.0]                                                                        # georeferenced: metres already


def _diagonal_scene(seed: int = 11, flip: float = 0.2):
    """Flat 12 x 12 m: grey pavement left of a 30-degree line, green lawn right of it; ``flip`` of the labels are wrong."""
    scene = Scene(seed)
    xs, ys = np.meshgrid(np.arange(0, 12, 0.06), np.arange(0, 12, 0.06))
    pts = np.column_stack((xs.ravel(), ys.ravel(), np.zeros(xs.size))) + scene.rng.normal(0, 0.004, (xs.size, 3))
    side = (pts[:, 0] - 6.0) * np.cos(np.radians(30)) - (pts[:, 1] - 6.0) * np.sin(np.radians(30)) > 0     # signed side of the line
    truth = np.where(side, oid("low vegetation"), oid("sidewalk")).astype(np.uint8)
    rgb = np.where(side[:, None], np.array(GREEN), np.array(GREY)) + scene.rng.integers(-8, 9, (len(pts), 3))
    labels = truth.copy()
    wrong = scene.rng.random(len(pts)) < flip
    labels[wrong] = np.where(truth[wrong] == oid("sidewalk"), oid("low vegetation"), oid("sidewalk"))
    scene.xyz, scene.rgb, scene.cls = [pts], [np.clip(rgb, 0, 255).astype(np.uint8)], [labels]
    return scene, pts, truth, side


def test_surface_fine_follows_the_colour_edge_per_point_not_raster_cells():
    from samcloud.engine.class_refine.metrics import edge_blockiness

    scene, pts, truth, side = _diagonal_scene()
    xyz, rgb, labels = scene.arrays()
    final, reports, _ = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", surface_fine=True))
    assert np.mean(labels == truth) < 0.85                                              # 20 % speckle before
    assert np.mean(final == truth) > 0.985                                              # colour and neighbours decide
    assert set(reports["surface_fine"]["colour_models"]) >= {"sidewalk", "low vegetation"}
    dist = np.abs((pts[:, 0] - 6.0) * np.cos(np.radians(30)) - (pts[:, 1] - 6.0) * np.sin(np.radians(30)))
    assert np.mean(final[dist < 0.15] == truth[dist < 0.15]) > 0.9                      # the edge stays where the colour changes
    cls = np.searchsorted([oid("sidewalk"), oid("low vegetation")], final)
    assert edge_blockiness(pts[:, :2], cls, cell=0.25) < 0.35                           # a diagonal edge is no tile edge


def test_surface_fine_keeps_a_real_height_edge_and_small_colour_backed_areas():
    xyz, rgb, labels, flip = _speckled_scene()
    final, reports, _ = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", surface_fine=True))
    left, right = xyz[:, 0] < 9.5, xyz[:, 0] >= 10.5
    assert np.mean(final[left] == oid("sidewalk")) > 0.98 and np.mean(final[right] == oid("low vegetation")) > 0.98
    # a real small area: a 0.8 x 0.8 m grey stone patch in the lawn keeps its class when its colour backs it
    keep = (np.abs(xyz[:, 0] - 15.0) < 0.4) & (np.abs(xyz[:, 1] - 10.0) < 0.4)
    rgb2, labels2 = rgb.copy(), labels.copy()
    rgb2[keep], labels2[keep] = GREY, oid("sidewalk")
    final2, _, _ = refine(xyz, rgb2, labels2, OUT, "outdoor", section("outdoor", surface_fine=True))
    assert np.mean(final2[keep] == oid("sidewalk")) > 0.8


def test_surface_fine_is_off_in_the_stage_when_nothing_to_decide():
    scene = Scene(12)
    ground_scene(scene)
    xyz, rgb, labels = scene.arrays()
    final, reports, _ = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", surface_fine=True))
    assert np.array_equal(final, labels) or reports["surface_fine"].get("skipped")


# ------------------------------------------------------------------ vegetation_split: tree = share of tall points, not one outlier tail
def _column(rng, z, label, scene):
    """A thin vertical column of vegetation points at the given heights (connected through 0.3 m voxels)."""
    xy = 10 + rng.uniform(-0.2, 0.2, (len(z), 2))
    return scene.add(np.column_stack((xy, z)), label, GREEN)


def test_few_tall_edge_points_of_a_flat_green_area_stay_low_vegetation():
    """Green-roof rim: 348 raised points, 12 of them (3.4 %) above 2 m because the support surface blends into the terrain."""
    scene = Scene(11)
    ground_scene(scene)
    z = np.r_[np.linspace(0.5, 1.9, 336), np.linspace(2.0, 2.6, 12)]
    veg = _column(scene.rng, z, oid("low vegetation"), scene)
    xyz, rgb, labels = scene.arrays()
    final, reports, _ = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", vegetation_split=True))
    assert np.all(final[veg] == oid("low vegetation"))
    assert reports["vegetation_split"]["tree_components"] == 0


def test_thin_sparse_tree_with_25_tall_points_of_120_is_still_a_tree():
    scene = Scene(12)
    ground_scene(scene)
    z = np.r_[np.linspace(0.6, 1.95, 95), np.linspace(2.05, 3.2, 25)]
    tree = _column(scene.rng, z, oid("tree"), scene)
    xyz, rgb, labels = scene.arrays()
    final, reports, _ = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", vegetation_split=True))
    assert np.all(final[tree] == oid("tree"))
    assert reports["vegetation_split"]["tree_components"] == 1


def test_dense_big_tree_stays_a_tree():
    scene = Scene(13)
    ground_scene(scene)
    crown = scene.add(blob(scene.rng, (10, 10, 5.0), (2.5, 2.5, 2.5), 20000), oid("tree"), GREEN)
    xyz, rgb, labels = scene.arrays()
    final, reports, _ = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", vegetation_split=True))
    assert np.mean(final[crown] == oid("tree")) > 0.98
    assert reports["vegetation_split"]["tree_components"] == 1


def test_crown_over_a_dense_hedge_is_a_tree_although_its_share_is_small():
    """80 of 1000 raised points (8 %) above 2 m, the crown 3-6 m over a 0.5-1.9 m hedge: a tree, not low vegetation."""
    scene = Scene(14)
    ground_scene(scene)
    z = np.r_[np.linspace(0.5, 1.9, 920), np.linspace(3.0, 6.0, 80)]
    tree = _column(scene.rng, z, oid("tree"), scene)
    xyz, rgb, labels = scene.arrays()
    final, reports, _ = refine(xyz, rgb, labels, OUT, "outdoor", section("outdoor", vegetation_split=True))
    assert np.all(final[tree][z >= 3.0] == oid("tree"))
    assert reports["vegetation_split"]["tree_components"] == 1
