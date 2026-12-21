# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Depth-Anything multi-view fill: only confirmed prior pixels become points."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from test_plane_fill import HOLE, SIZE, WALL_Y, _depth_for, _views, _wall_points

from samcloud.colmap.depth_fill import fill_from_depth_prior, neighbor_views
from samcloud.colmap.mirror_filter import Mirror, behind_mirror_cone
from samcloud.colmap.plane_fill import View, write_colmap_array

WINDOW = 5


def _inside_hole(xyz: np.ndarray, inset: float = 0.05) -> np.ndarray:
    return (
        (xyz[:, 0] > HOLE[0] + inset) & (xyz[:, 0] < HOLE[1] - inset)
        & (xyz[:, 2] > HOLE[2] + inset) & (xyz[:, 2] < HOLE[3] - inset)
    )


def _scene(tmp_path: Path, *, behind_in_neighbours: bool = False):
    """COLMAP measured nothing on the textureless patch; the prior sees the wall everywhere.

    With ``behind_in_neighbours`` the patch is really an opening: every view
    except the first reliably measures the room behind it.
    """
    stereo = tmp_path / "stereo"
    (stereo / "depth_maps").mkdir(parents=True)
    views = _views()
    priors = {}
    for view in views:
        photometric, geometric = _depth_for(view, None)
        priors[view.name] = photometric  # wall depth everywhere, 0.3 % noise
        if behind_in_neighbours and view.index > 0:
            _photometric, geometric = _depth_for(view, 0.6)
        write_colmap_array(stereo / "depth_maps" / f"{view.name}.geometric.bin", geometric)
    existing = _wall_points(np.random.default_rng(7))
    return stereo, views, priors, existing


SETTINGS = {"max_neighbor_distance_m": 5.0, "max_view_angle_deg": 60.0, "spacing_m": 0.01}


def test_prior_pixels_confirmed_by_other_views_fill_the_textureless_patch(tmp_path: Path) -> None:
    stereo, views, priors, existing = _scene(tmp_path)

    xyz, rgb, cls, votes, report = fill_from_depth_prior(views, stereo, priors.get, existing, SETTINGS)

    inside = _inside_hole(xyz)
    assert np.count_nonzero(inside) > 500
    assert np.all(np.abs(xyz[:, 1] - WALL_Y) < 0.05)  # on the wall, nowhere else
    assert np.all(votes >= 2) and report["added_points"] == len(xyz)
    # measured voxels are never duplicated
    assert not np.any(np.all(np.abs(xyz[:, None, :] - existing[None, :200, :]) < 1e-9, axis=2))


def test_points_are_not_laid_on_a_regular_grid(tmp_path: Path) -> None:
    stereo, views, priors, existing = _scene(tmp_path)

    xyz, *_ = fill_from_depth_prior(views, stereo, priors.get, existing, SETTINGS)

    fractional = np.mod(xyz[_inside_hole(xyz)][:, 0], 0.01)
    assert np.std(fractional) > 0.002  # positions follow pixels, not a 1 cm lattice


def test_an_opening_seen_through_by_other_views_stays_open(tmp_path: Path) -> None:
    stereo, views, priors, existing = _scene(tmp_path, behind_in_neighbours=True)

    xyz, _rgb, _cls, _votes, report = fill_from_depth_prior(views, stereo, priors.get, existing, SETTINGS)

    assert not np.any(_inside_hole(xyz))
    assert report["rejected_free_space"] > 0


def test_window_pixels_are_never_used(tmp_path: Path) -> None:
    from test_plane_fill import _labels_for

    stereo, views, priors, existing = _scene(tmp_path)
    labels = {view.name: _labels_for(view, WINDOW) for view in views}

    xyz, _rgb, cls, _votes, _report = fill_from_depth_prior(
        views, stereo, priors.get, existing, SETTINGS, label_reader=labels.get, exclude_label_ids=(WINDOW,),
    )

    assert not np.any(_inside_hole(xyz))
    assert not np.any(cls == WINDOW)


def test_classes_come_from_the_reference_sam_labels(tmp_path: Path) -> None:
    from test_plane_fill import WALL, _labels_for

    stereo, views, priors, existing = _scene(tmp_path)
    labels = {view.name: _labels_for(view, WALL) for view in views}

    _xyz, _rgb, cls, _votes, _report = fill_from_depth_prior(
        views, stereo, priors.get, existing, SETTINGS, label_reader=labels.get,
    )

    assert len(cls) and np.all(cls == WALL)


def test_depth_fill_skips_mirror_pixels(tmp_path: Path) -> None:
    stereo = tmp_path / "stereo"
    (stereo / "depth_maps").mkdir(parents=True)
    views = [View(index, f"mirror_{index}.png", np.eye(3), np.array([-x, 0.0, 0.0]),
                  50.0, 50.0, 50.0, 50.0, 100, 100) for index, x in enumerate((-0.5, 0.0, 0.5))]
    priors = {view.name: np.full((100, 100), 4.5, np.float32) for view in views}
    for view in views:
        write_colmap_array(stereo / "depth_maps" / f"{view.name}.geometric.bin", np.zeros((100, 100), np.float32))
    mask = np.zeros((100, 100), bool)
    mask[35:65, 35:65] = True
    mirror = Mirror(np.array([0.0, 0.0, -1.0]), 3.0, np.array([0.0, 0.0, 3.0]),
                    [np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])], views,
                    {view.name: mask for view in views}, 6)

    xyz, _rgb, _cls, _votes, report = fill_from_depth_prior(
        views, stereo, priors.get, np.empty((0, 3)), {"stride": 2, "device": "numpy", "spacing_m": 0.01},
        mirrors=[mirror],
    )

    assert len(xyz) and report["added_points"] == len(xyz)
    assert not behind_mirror_cone(xyz, views[1], [mirror], {}).any()
    assert np.count_nonzero(np.abs(xyz[:, 0]) > 1.1) > 0


def test_neighbours_look_in_a_similar_direction() -> None:
    views = _views()
    turned = views[3]
    turned_rotation = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]) @ turned.rotation  # 90 deg yaw
    views[3] = type(turned)(turned.index, turned.name, turned_rotation, -turned_rotation @ turned.center,
                            turned.fx, turned.fy, turned.cx, turned.cy, SIZE, SIZE)

    neighbours = neighbor_views(views, {"neighbors": 8, "max_view_angle_deg": 60.0, "max_neighbor_distance_m": 5.0})

    assert 3 not in neighbours[0] and neighbours[3] == []
    assert neighbours[0] == [1, 2]


def test_grazing_surfaces_are_skipped() -> None:
    from samcloud.colmap.depth_fill import _incidence_mask

    view = _views()[0]
    v, u = np.mgrid[0:SIZE, 0:SIZE].astype(float) + 0.5
    xn = (u - view.cx) / view.fx
    facing = np.full((SIZE, SIZE), 2.0, dtype=np.float32)  # plane facing the camera
    # plane z = 1 + 6 x in camera coordinates: seen at ~80 deg near the image centre
    denominator = 1.0 - 6.0 * xn
    grazing = np.where(denominator > 0.05, 1.0 / np.maximum(denominator, 0.05), 0.0).astype(np.float32)
    centre = (np.abs(xn) < 0.04) & (np.abs(v - view.cy) < 40)

    assert _incidence_mask(facing, view, 75.0)[10:-10, 10:-10].mean() > 0.95
    assert _incidence_mask(grazing, view, 75.0)[centre].mean() < 0.1


@pytest.mark.parametrize("behind", [False, True])
def test_gpu_and_numpy_paths_give_the_same_points(tmp_path: Path, behind: bool) -> None:
    pytest.importorskip("torch")
    stereo, views, priors, existing = _scene(tmp_path, behind_in_neighbours=behind)
    results = {}
    for device in ("numpy", "cpu"):  # "cpu" runs the torch implementation (as on a GPU)
        xyz, _rgb, cls, votes, report = fill_from_depth_prior(views, stereo, priors.get, existing,
                                                              {**SETTINGS, "device": device})
        results[device] = (xyz, cls, votes, report)
    a, b = results["numpy"], results["cpu"]
    assert abs(len(a[0]) - len(b[0])) <= max(2, len(a[0]) // 1000)
    assert abs(a[3]["accepted"] - b[3]["accepted"]) <= max(2, a[3]["accepted"] // 1000)
    if len(a[0]) and len(b[0]):
        assert np.allclose(a[0].mean(axis=0), b[0].mean(axis=0), atol=1e-3)


# --- label source switches (off by default) ---------------------------------------------------------------

LABEL_A, LABEL_B, CEILING_ID, FLOOR_ID, WALL_ID = 7, 9, 2, 1, 3


def _renamed_scene(tmp_path: Path, prefixes: list[str]):
    """``_scene`` with view names ``<prefix>/camN.jpg`` (cubemap-face style folders; '' keeps the plain name)."""
    stereo = tmp_path / "stereo"
    views = []
    for view, prefix in zip(_views(), prefixes):
        name = f"{prefix}/{view.name}" if prefix else view.name
        views.append(View(view.index, name, view.rotation, view.translation, view.fx, view.fy, view.cx, view.cy,
                          view.width, view.height))
    priors = {}
    for view in views:
        photometric, geometric = _depth_for(view, None)
        priors[view.name] = photometric
        path = stereo / "depth_maps" / f"{view.name}.geometric.bin"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_colmap_array(path, geometric)
    return stereo, views, priors, _wall_points(np.random.default_rng(7))


def _uniform_labels(views, values) -> dict[str, np.ndarray]:
    from test_plane_fill import SIZE as size

    return {view.name: np.full((size, size), value, np.uint8) for view, value in zip(views, values)}


@pytest.mark.parametrize("device", ["numpy", "cpu"])
def test_multiview_majority_label_overrides_a_lone_reference_label(tmp_path: Path, device: str) -> None:
    if device == "cpu":
        pytest.importorskip("torch")
    stereo, views, priors, existing = _scene(tmp_path)
    labels = _uniform_labels(views, (LABEL_A, LABEL_B, LABEL_B, LABEL_B))
    settings = {**SETTINGS, "device": device, "reference_names": [views[0].name]}

    _xyz, _rgb, cls, _votes, report = fill_from_depth_prior(views, stereo, priors.get, existing, settings,
                                                            label_reader=labels.get)
    assert len(cls) and np.all(cls == LABEL_A) and "labels_multiview_changed" not in report

    xyz, _rgb, cls, _votes, report = fill_from_depth_prior(
        views, stereo, priors.get, existing, {**settings, "label_mode": "multiview_majority"}, label_reader=labels.get)
    assert len(cls) and np.all(cls == LABEL_B)
    assert report["labels_multiview_changed"] == len(cls) and np.any(_inside_hole(xyz))

    # excluded classes (window) never win a vote; the reference label stays
    _xyz, _rgb, cls, _votes, _report = fill_from_depth_prior(
        views, stereo, priors.get, existing, {**settings, "label_mode": "multiview_majority"}, label_reader=labels.get,
        exclude_label_ids=(LABEL_B,))
    assert len(cls) and np.all(cls == LABEL_A)


def test_unknown_label_mode_is_rejected(tmp_path: Path) -> None:
    stereo, views, priors, existing = _scene(tmp_path)
    with pytest.raises(ValueError, match="label_mode"):
        fill_from_depth_prior(views, stereo, priors.get, existing, {**SETTINGS, "label_mode": "vote"})


@pytest.mark.parametrize("device", ["numpy", "cpu"])
def test_updown_faces_do_not_decide_wall(tmp_path: Path, device: str) -> None:
    if device == "cpu":
        pytest.importorskip("torch")
    ids = {"wall": WALL_ID, "ceiling": CEILING_ID, "floor": FLOOR_ID}
    for face, expected in (("up", CEILING_ID), ("down", FLOOR_ID)):
        stereo, views, priors, existing = _renamed_scene(tmp_path / face, [face, "", "", ""])
        settings = {**SETTINGS, "device": device, "reference_names": [views[0].name], "label_class_ids": ids}
        wall_labels = _uniform_labels(views, (WALL_ID, WALL_ID, WALL_ID, WALL_ID))

        _xyz, _rgb, cls, _votes, _report = fill_from_depth_prior(views, stereo, priors.get, existing, settings,
                                                                label_reader=wall_labels.get)
        assert len(cls) and np.all(cls == WALL_ID)  # default: the face's own label

        # the camera looks head-on at the surface: for an up/down face that surface is horizontal
        _xyz, _rgb, cls, _votes, report = fill_from_depth_prior(
            views, stereo, priors.get, existing, {**settings, "updown_faces_no_wall": True}, label_reader=wall_labels.get)
        assert len(cls) and np.all(cls == expected) and report["labels_updown_geometry"] == len(cls)

        # with the multiview majority the side views decide instead of the geometry
        _xyz, _rgb, cls, _votes, report = fill_from_depth_prior(
            views, stereo, priors.get, existing,
            {**settings, "updown_faces_no_wall": True, "label_mode": "multiview_majority"}, label_reader=wall_labels.get)
        assert len(cls) and np.all(cls == WALL_ID) and report["labels_updown_geometry"] == 0

        # non-structural labels of an up/down face are untouched
        other = _uniform_labels(views, (LABEL_A, LABEL_A, LABEL_A, LABEL_A))
        _xyz, _rgb, cls, _votes, _report = fill_from_depth_prior(
            views, stereo, priors.get, existing, {**settings, "updown_faces_no_wall": True}, label_reader=other.get)
        assert len(cls) and np.all(cls == LABEL_A)


def test_updown_votes_are_ignored_for_structure_classes(tmp_path: Path) -> None:
    ids = {"wall": WALL_ID, "ceiling": CEILING_ID, "floor": FLOOR_ID}
    stereo, views, priors, existing = _renamed_scene(tmp_path, ["", "up", "up", ""])
    labels = _uniform_labels(views, (WALL_ID, CEILING_ID, CEILING_ID, LABEL_A))
    settings = {**SETTINGS, "device": "numpy", "reference_names": [views[0].name], "label_class_ids": ids,
                "label_mode": "multiview_majority"}

    _xyz, _rgb, cls, _votes, _report = fill_from_depth_prior(views, stereo, priors.get, existing, settings,
                                                            label_reader=labels.get)
    assert len(cls) and np.all(cls == CEILING_ID)  # two up-face votes outvote wall
    _xyz, _rgb, cls, _votes, _report = fill_from_depth_prior(
        views, stereo, priors.get, existing, {**settings, "updown_faces_no_wall": True}, label_reader=labels.get)
    assert len(cls) and np.all(cls == WALL_ID)


def test_updown_face_names() -> None:
    from samcloud.colmap.depth_fill import _updown_face

    assert _updown_face("up/panorama_000302.jpg") == "up"
    assert _updown_face("down\\panorama_000302.jpg") == "down"
    assert _updown_face("left/panorama_000302.jpg") is None
    assert _updown_face("up.jpg") is None


def test_final_labels_geometry_rule_keeps_vertical_surfaces_wall() -> None:
    from samcloud.colmap.depth_fill import _final_labels

    settings = {"label_class_ids": {"wall": WALL_ID, "ceiling": CEILING_ID, "floor": FLOOR_ID}}
    stats: dict = {}
    labels = _final_labels(np.array([WALL_ID, WALL_ID, CEILING_ID, LABEL_A], np.uint8), None, None,
                           np.array([0.95, 0.2, 0.2, 0.95], np.float32), "up", settings, stats)
    assert labels.tolist() == [CEILING_ID, WALL_ID, WALL_ID, LABEL_A] and stats["labels_updown_geometry"] == 2
    labels = _final_labels(np.array([WALL_ID], np.uint8), None, None, np.array([0.95], np.float32), "down", settings, {})
    assert labels.tolist() == [FLOOR_ID]


@pytest.mark.parametrize("device", ["numpy", "cpu"])
def test_updown_geometry_votes_keep_the_floor(tmp_path: Path, device: str) -> None:
    """A down face sees floor; "drop" lets one clutter vote win, "geometry" keeps the down faces' floor votes."""
    if device == "cpu":
        pytest.importorskip("torch")
    ids = {"wall": WALL_ID, "ceiling": CEILING_ID, "floor": FLOOR_ID}
    stereo, views, priors, existing = _renamed_scene(tmp_path, ["down", "down", "down", ""])
    labels = _uniform_labels(views, (FLOOR_ID, FLOOR_ID, FLOOR_ID, LABEL_A))
    settings = {**SETTINGS, "device": device, "reference_names": [views[0].name], "label_class_ids": ids,
                "label_mode": "multiview_majority", "updown_faces_no_wall": True}

    _xyz, _rgb, cls, _votes, _report = fill_from_depth_prior(views, stereo, priors.get, existing, settings,
                                                            label_reader=labels.get)
    assert len(cls) and np.all(cls == LABEL_A)  # the defect of "drop": the lone side vote decides

    _xyz, _rgb, cls, _votes, report = fill_from_depth_prior(
        views, stereo, priors.get, existing, {**settings, "updown_vote_mode": "geometry"}, label_reader=labels.get)
    assert len(cls) and np.all(cls == FLOOR_ID) and report["labels_updown_geometry"] == 0


@pytest.mark.parametrize("device", ["numpy", "cpu"])
def test_updown_geometry_votes_turn_up_face_wall_into_ceiling(tmp_path: Path, device: str) -> None:
    """Up faces calling a head-on (horizontal) surface "wall" vote ceiling in "geometry" mode."""
    if device == "cpu":
        pytest.importorskip("torch")
    ids = {"wall": WALL_ID, "ceiling": CEILING_ID, "floor": FLOOR_ID}
    stereo, views, priors, existing = _renamed_scene(tmp_path, ["up", "up", "up", ""])
    labels = _uniform_labels(views, (WALL_ID, WALL_ID, WALL_ID, WALL_ID))
    settings = {**SETTINGS, "device": device, "reference_names": [views[0].name], "label_class_ids": ids,
                "label_mode": "multiview_majority", "updown_faces_no_wall": True, "updown_vote_mode": "geometry"}
    _xyz, _rgb, cls, _votes, _report = fill_from_depth_prior(views, stereo, priors.get, existing, settings,
                                                            label_reader=labels.get)
    assert len(cls) and np.all(cls == CEILING_ID)
    # without the up/down rule the geometry mode changes nothing
    _xyz, _rgb, cls, _votes, _report = fill_from_depth_prior(
        views, stereo, priors.get, existing, {**settings, "updown_faces_no_wall": False}, label_reader=labels.get)
    assert len(cls) and np.all(cls == WALL_ID)


def test_geometry_vote_labels_hysteresis() -> None:
    from samcloud.colmap.depth_fill import _geometry_vote_labels

    settings = {"label_class_ids": {"wall": WALL_ID, "ceiling": CEILING_ID, "floor": FLOOR_ID},
                "updown_horizontal_deg": 30.0, "updown_vertical_deg": 70.0}
    labels = np.array([FLOOR_ID, FLOOR_ID, FLOOR_ID, WALL_ID, LABEL_A], np.int64)
    facing = np.array([0.97, 0.55, 0.12, 0.93, 0.05], np.float32)  # horizontal, in between, vertical, horizontal
    out = _geometry_vote_labels(labels, facing, "down", settings)
    assert out.tolist() == [FLOOR_ID, FLOOR_ID, WALL_ID, FLOOR_ID, LABEL_A]
    out = _geometry_vote_labels(labels, facing, "up", settings)
    assert out.tolist() == [CEILING_ID, FLOOR_ID, WALL_ID, CEILING_ID, LABEL_A]
    torch = pytest.importorskip("torch")
    out_t = _geometry_vote_labels(torch.as_tensor(labels), torch.as_tensor(facing), "up", settings)
    assert out_t.tolist() == out.tolist()


def test_unknown_updown_vote_mode_is_rejected(tmp_path: Path) -> None:
    stereo, views, priors, existing = _renamed_scene(tmp_path, ["down", "down", "", ""])
    labels = _uniform_labels(views, (FLOOR_ID, FLOOR_ID, FLOOR_ID, FLOOR_ID))
    settings = {**SETTINGS, "reference_names": [views[0].name], "updown_faces_no_wall": True,
                "label_class_ids": {"wall": WALL_ID, "ceiling": CEILING_ID, "floor": FLOOR_ID},
                "label_mode": "multiview_majority", "updown_vote_mode": "vote"}
    with pytest.raises(ValueError, match="updown_vote_mode"):
        fill_from_depth_prior(views, stereo, priors.get, existing, settings, label_reader=labels.get)
