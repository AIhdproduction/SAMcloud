# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""WP2 class-aware junction and frame lines: boundary classification of 2D segments from the per-view SAM label
raster (``samcloud/lines3d/boundaries.py``), kind propagation through the reconstruction contract
(ImageSegments / Lines / concat_lines / line_kinds), the optional ``kind`` / ``kind_share`` output keys (old npz
compatibility) and the end-to-end switch ``boundaries.enabled`` (default off: byte-identical arrays, no kind keys)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lines3d_synthetic import (
    _clip_near,
    look_at,
    render_room,
    room_cameras,
    room_faces,
    wall_points,
    write_text_model,
)
from samcloud.lines3d import load_lines3d
from samcloud.lines3d.boundaries import (
    GROUP_CEILING,
    GROUP_DOOR,
    GROUP_FLOOR,
    GROUP_OTHER,
    GROUP_WALL,
    GROUP_WINDOW,
    KIND_FRAME,
    KIND_HEAD,
    KIND_IDS,
    KIND_JAMB,
    KIND_MULLION,
    KIND_NAMES,
    KIND_OTHER,
    KIND_UNKNOWN,
    KIND_WALL_CEILING,
    KIND_WALL_FLOOR,
    apply_boundaries,
    class_group_lut,
    cubemap_face,
    load_labels,
    pair_kind,
    segment_kinds,
)
from samcloud.lines3d.config import DEFAULTS
from samcloud.lines3d.detect import OpenCvLsd
from samcloud.lines3d.io import (
    FORMAT_VERSION,
    REQUIRED_KEYS,
    save_lines3d,
    validate_arrays,
)
from samcloud.lines3d.merge import concat_lines
from samcloud.lines3d.tracks import Lines, Observations, line_kinds
from samcloud.lines3d.triangulate import ImageSegments

# A project class list in miniature: id 0 is always unknown, ids 1..5 follow the list order.
NAMES = ["unknown", "wall", "ceiling", "floor", "door", "window"]
WALL, CEILING, FLOOR, DOOR, WINDOW = 1, 2, 3, 4, 5


def _room_labels() -> np.ndarray:
    """240 x 320 class raster: ceiling strip on top, wall in the middle, floor at the bottom, a door standing on
    the floor line, a window and two adjacent window panes (same class id: their seam at x = 160 is a mullion)."""
    labels = np.zeros((240, 320), np.uint8)
    labels[0:40, :] = CEILING
    labels[40:180, :] = WALL
    labels[180:240, :] = FLOOR
    labels[80:180, 60:100] = DOOR
    labels[90:150, 200:260] = WINDOW
    labels[90:150, 130:190] = WINDOW
    return labels


def _room_segments() -> np.ndarray:
    """Segments exactly on the known boundaries of :func:`_room_labels` plus one inside a single region."""
    return np.array(
        [
            [120.0, 180.0, 300.0, 180.0],  # wall / floor, horizontal
            [20.0, 40.0, 300.0, 40.0],  # wall / ceiling, horizontal
            [60.0, 90.0, 60.0, 170.0],  # wall / door, vertical     -> jamb
            [65.0, 80.0, 95.0, 80.0],  # wall / door, horizontal   -> head
            [160.0, 95.0, 160.0, 145.0],  # window / window, vertical -> mullion
            [210.0, 60.0, 280.0, 60.0],  # inside the wall: no boundary
        ]
    )


def _room_gray() -> np.ndarray:
    """Greyscale image with the same region layout (strong contrast on every boundary; the mullion seam is
    deliberately invisible so LSD cannot find it)."""
    gray = np.full((240, 320), 180, np.uint8)  # wall
    gray[0:40, :] = 235  # ceiling
    gray[180:240, :] = 70  # floor
    gray[80:180, 60:100] = 30  # door
    gray[90:150, 200:260] = 250  # window
    gray[90:150, 130:190] = 250  # window panes
    return gray


def test_kind_ids_and_names_are_the_output_contract():
    """The kind / group ids are the contract of the ``kind`` array (io.py docstring): they must never shift."""
    assert (
        KIND_UNKNOWN,
        KIND_OTHER,
        KIND_WALL_FLOOR,
        KIND_WALL_CEILING,
        KIND_JAMB,
        KIND_HEAD,
        KIND_MULLION,
        KIND_FRAME,
    ) == (-1, 0, 1, 2, 3, 4, 5, 6)
    assert set(KIND_IDS) == {
        "other",
        "wall_floor",
        "wall_ceiling",
        "jamb",
        "head",
        "mullion",
        "frame",
    }
    assert all(KIND_NAMES[value] == name for name, value in KIND_IDS.items())
    assert KIND_NAMES[KIND_UNKNOWN] == "unknown"
    assert (
        GROUP_OTHER,
        GROUP_WALL,
        GROUP_FLOOR,
        GROUP_CEILING,
        GROUP_DOOR,
        GROUP_WINDOW,
    ) == (0, 1, 2, 3, 4, 5)


def test_pair_kind_table():
    # wall/floor and wall/ceiling are unordered and angle-independent
    for angle in (0.0, 45.0, 90.0):
        assert pair_kind(GROUP_WALL, GROUP_FLOOR, angle) == KIND_WALL_FLOOR
        assert pair_kind(GROUP_FLOOR, GROUP_WALL, angle) == KIND_WALL_FLOOR
        assert pair_kind(GROUP_WALL, GROUP_CEILING, angle) == KIND_WALL_CEILING
        assert pair_kind(GROUP_CEILING, GROUP_WALL, angle) == KIND_WALL_CEILING
    # wall + door/window: vertical -> jamb, horizontal -> head, diagonal -> frame (unordered)
    for opening in (GROUP_DOOR, GROUP_WINDOW):
        assert pair_kind(GROUP_WALL, opening, 90.0) == KIND_JAMB
        assert pair_kind(opening, GROUP_WALL, 90.0) == KIND_JAMB
        assert pair_kind(GROUP_WALL, opening, 0.0) == KIND_HEAD
        assert pair_kind(opening, GROUP_WALL, 0.0) == KIND_HEAD
        assert pair_kind(GROUP_WALL, opening, 45.0) == KIND_FRAME
    # angle thresholds: <= 30 is horizontal, >= 60 is vertical
    assert pair_kind(GROUP_WALL, GROUP_DOOR, 30.0) == KIND_HEAD
    assert pair_kind(GROUP_WALL, GROUP_DOOR, 60.0) == KIND_JAMB
    assert pair_kind(GROUP_WALL, GROUP_DOOR, 30.5) == KIND_FRAME
    assert pair_kind(GROUP_WALL, GROUP_DOOR, 59.5) == KIND_FRAME
    # window/window: vertical -> mullion, horizontal (and diagonal) -> other
    assert pair_kind(GROUP_WINDOW, GROUP_WINDOW, 90.0) == KIND_MULLION
    assert pair_kind(GROUP_WINDOW, GROUP_WINDOW, 0.0) == KIND_OTHER
    assert pair_kind(GROUP_WINDOW, GROUP_WINDOW, 45.0) == KIND_OTHER
    # unrelated groups -> other
    assert pair_kind(GROUP_OTHER, GROUP_OTHER, 0.0) == KIND_OTHER
    assert pair_kind(GROUP_FLOOR, GROUP_CEILING, 45.0) == KIND_OTHER
    assert pair_kind(GROUP_DOOR, GROUP_WINDOW, 90.0) == KIND_OTHER


def test_segment_kinds_from_synthetic_image_and_labels():
    lut = class_group_lut(NAMES)
    assert lut is not None and lut.shape == (256,) and lut.dtype == np.int64
    assert lut[0] == GROUP_OTHER  # id 0 / unknown is never a surface
    assert [lut[WALL], lut[CEILING], lut[FLOOR], lut[DOOR], lut[WINDOW]] == [
        GROUP_WALL,
        GROUP_CEILING,
        GROUP_FLOOR,
        GROUP_DOOR,
        GROUP_WINDOW,
    ]
    # long class-table entries are matched by their short lower-case first comma token
    long_lut = class_group_lut(
        ["unknown", "Wall, interior wall, drywall", "window, glazing, window frame"]
    )
    assert long_lut[1] == GROUP_WALL and long_lut[2] == GROUP_WINDOW
    assert class_group_lut(None) is None and class_group_lut([]) is None

    labels = _room_labels()
    segments = _room_segments()
    kind, share = segment_kinds(
        segments,
        labels,
        lut,
        view_width=320,
        view_height=240,
        min_mask_share=0.6,
        min_length_px=0,
        border_margin_px=0,
    )
    assert kind.dtype == np.int64 and share.dtype == np.float64
    assert kind.shape == (6,) and share.shape == (6,)
    assert kind.tolist() == [
        KIND_WALL_FLOOR,
        KIND_WALL_CEILING,
        KIND_JAMB,
        KIND_HEAD,
        KIND_MULLION,
        KIND_UNKNOWN,
    ]
    assert share[:5].min() == pytest.approx(1.0) and share[5] == 0.0

    # min_length_px boundary: the 30 px head segment drops out, longer ones stay
    kind_len, _ = segment_kinds(
        segments,
        labels,
        lut,
        view_width=320,
        view_height=240,
        min_mask_share=0.6,
        min_length_px=35,
        border_margin_px=0,
    )
    assert kind_len[3] == KIND_UNKNOWN and kind_len[0] == KIND_WALL_FLOOR

    # a lower-resolution label raster is mapped back to view pixels (sx = labels.width / view_width)
    import cv2

    half = cv2.resize(labels, (160, 120), interpolation=cv2.INTER_NEAREST)
    kind_half, _ = segment_kinds(
        segments,
        half,
        lut,
        view_width=320,
        view_height=240,
        min_mask_share=0.6,
        min_length_px=0,
        border_margin_px=0,
    )
    assert kind_half.tolist() == kind.tolist()

    # no segments -> empty results
    empty_kind, empty_share = segment_kinds(
        np.zeros((0, 4)),
        labels,
        lut,
        view_width=320,
        view_height=240,
        min_mask_share=0.6,
        min_length_px=0,
        border_margin_px=0,
    )
    assert empty_kind.shape == (0,) and empty_share.shape == (0,)

    # LSD on a greyscale image of the same regions: at least one detected segment lands on a real boundary
    detected = OpenCvLsd({}).detect(_room_gray())
    assert len(detected) > 0
    kind_det, _ = segment_kinds(
        detected,
        labels,
        lut,
        view_width=320,
        view_height=240,
        min_mask_share=0.6,
        min_length_px=0,
        border_margin_px=0,
    )
    assert np.isin(kind_det, [KIND_WALL_FLOOR, KIND_JAMB, KIND_HEAD]).any()


def test_seam_margin_excludes_face_border_samples(tmp_path: Path):
    import cv2

    lut = class_group_lut(NAMES)
    labels = np.zeros((100, 100), np.uint8)
    labels[:, :4] = WALL  # thin wall strip at the left image border (a 360 face seam)
    labels[:, 4:] = FLOOR
    seam = np.array(
        [[4.0, 20.0, 4.0, 80.0]]
    )  # vertical segment right on the wall/floor boundary

    kind, share = segment_kinds(
        seam,
        labels,
        lut,
        view_width=100,
        view_height=100,
        min_mask_share=0.6,
        min_length_px=0,
        border_margin_px=0,
    )
    assert kind[0] == KIND_WALL_FLOOR and share[0] == pytest.approx(1.0)

    # with an 8 px border margin the samples left of the seam are outside the border -> nothing usable is left
    kind, share = segment_kinds(
        seam,
        labels,
        lut,
        view_width=100,
        view_height=100,
        min_mask_share=0.6,
        min_length_px=0,
        border_margin_px=8,
    )
    assert kind[0] == KIND_UNKNOWN and share[0] == 0.0

    assert cubemap_face("front/0001.png") == "front"
    assert cubemap_face("up/x.png") == "up"
    assert (
        cubemap_face("Front\\0001.png") == "front"
    )  # backslash separator, case-insensitive
    assert cubemap_face("img_001.png") is None
    assert (
        cubemap_face("front") is None
    )  # a face name needs a separator (a second path component)

    # through apply_boundaries: the margin only applies to views named like a cubemap face
    dense = tmp_path / "dense"
    for name in ("img_001.png", "front/0001.png"):
        path = dense / "sam_labels" / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), labels)
    plain = SimpleNamespace(name="img_001.png", width=100, height=100)
    face = SimpleNamespace(name="front/0001.png", width=100, height=100)
    settings = {
        "kinds": ["wall_floor", "wall_ceiling", "jamb", "head", "mullion"],
        "min_mask_share": 0.6,
        "min_length_px": 0,
        "border_margin_px": 8,
    }
    filtered, kinds, stats = apply_boundaries(
        [plain, face], [seam, seam.copy()], dense, NAMES, settings
    )
    assert len(filtered[0]) == 1 and kinds[0].tolist() == [
        KIND_WALL_FLOOR
    ]  # kept: not a face -> margin 0
    assert len(filtered[1]) == 0 and len(kinds[1]) == 0  # dropped: face -> margin 8
    assert stats["views_with_labels"] == 2 and stats["segments_out"] == 1
    # load_labels reads <dense>/sam_labels/<view.name>.png and returns None when it is missing
    raster = load_labels(dense, plain)
    assert raster is not None and raster.shape == (100, 100)
    assert (
        load_labels(dense, SimpleNamespace(name="nope.png", width=100, height=100))
        is None
    )


def test_apply_boundaries_contract(tmp_path: Path):
    import cv2

    labels = _room_labels()
    dense = tmp_path / "dense"
    (dense / "sam_labels").mkdir(parents=True)
    assert cv2.imwrite(str(dense / "sam_labels" / "img_000.png.png"), labels)
    view = SimpleNamespace(name="img_000.png", width=320, height=240)
    unlabeled = SimpleNamespace(name="img_999.png", width=320, height=240)
    segments = [_room_segments()]
    settings = {
        "kinds": ["wall_floor", "wall_ceiling", "jamb", "head", "mullion"],
        "min_mask_share": 0.6,
        "min_length_px": 0,
        "border_margin_px": 0,
    }

    # no class names: segments unchanged, kinds None, a note (no crash)
    kept, kinds, stats = apply_boundaries([view], segments, dense, None, settings)
    assert kinds is None
    assert np.array_equal(kept[0], segments[0])
    assert stats["segments_out"] == stats["segments_in"] == 6
    assert any("class names" in note for note in stats["notes"])

    # a view without a label raster keeps all its segments with kind -1
    kept, kinds, stats = apply_boundaries([unlabeled], segments, dense, NAMES, settings)
    assert len(kept[0]) == 6 and (kinds[0] == KIND_UNKNOWN).all()
    assert stats["views_with_labels"] == 0
    assert any("no SAM labels" in note for note in stats["notes"])

    # an unknown kind name in the settings is a configuration error
    with pytest.raises(ValueError):
        apply_boundaries([view], segments, dense, NAMES, {"kinds": ["bogus_kind"]})

    # empty kinds -> keep every boundary kind (the inside segment is still dropped: kind -1)
    kept, kinds, _ = apply_boundaries(
        [view], segments, dense, NAMES, {**settings, "kinds": []}
    )
    assert len(kept[0]) == 5
    assert sorted(kinds[0].tolist()) == sorted(
        [KIND_WALL_FLOOR, KIND_WALL_CEILING, KIND_JAMB, KIND_HEAD, KIND_MULLION]
    )

    # with the configured kinds the same five survive; the stats count kinds by name
    kept, kinds, stats = apply_boundaries([view], segments, dense, NAMES, settings)
    assert len(kept[0]) == 5 and len(kinds[0]) == 5
    assert (
        stats["kind_counts"]["wall_floor"] == 1 and stats["kind_counts"]["mullion"] == 1
    )
    assert stats["kind_counts"]["unknown"] == 0 and stats["segments_out"] == 5


def _arrays(n: int) -> dict:
    rng = np.random.default_rng(0)
    ends = rng.normal(size=(n, 2, 3))
    vec = ends[:, 1] - ends[:, 0]
    return {
        "endpoints": ends,
        "direction": vec / np.linalg.norm(vec, axis=1)[:, None],
        "length_m": np.linalg.norm(vec, axis=1),
        "n_views": np.full(n, 3),
        "reproj_px": np.full(n, 0.4),
        "cloud_dist_m": np.full(n, np.nan),
        "class_a": np.full(n, -1),
        "class_b": np.full(n, -1),
        "class_share_b": np.zeros(n),
        "endpoints_colmap": ends,
        "n_expected": np.full(n, 4),
    }


def test_old_npz_without_kind_loads_unknown(tmp_path: Path):
    # kind / kind_share are optional extras, not part of the required contract, and the format version stays 1
    assert "kind" not in REQUIRED_KEYS and "kind_share" not in REQUIRED_KEYS
    assert FORMAT_VERSION == 1

    old = tmp_path / "old"
    save_lines3d(old, _arrays(4), {}, write_ply=False)
    with np.load(old / "lines3d.npz") as data:
        assert "kind" not in data.files and "kind_share" not in data.files
    loaded = load_lines3d(None, out_dir=old)
    assert loaded["kind"].shape == (4,) and loaded["kind"].dtype == np.int64
    assert (loaded["kind"] == KIND_UNKNOWN).all()
    assert (
        loaded["kind_share"].shape == (4,) and loaded["kind_share"].dtype == np.float64
    )
    assert (loaded["kind_share"] == 0.0).all()

    # validate_arrays accepts present kind / kind_share and casts them to the contract dtypes
    arrays = _arrays(3)
    arrays["kind"] = np.array([1, 3, -1], dtype=np.int32)
    arrays["kind_share"] = np.array([0.5, 0.75, 0.0], dtype=np.float32)
    cast = validate_arrays(arrays)
    assert cast["kind"].dtype == np.int64 and cast["kind"].tolist() == [1, 3, -1]
    assert cast["kind_share"].dtype == np.float64
    # a wrong-length kind (or kind_share) is rejected
    bad = _arrays(3)
    bad["kind"] = np.array([1, 2])
    with pytest.raises(ValueError):
        validate_arrays(bad)
    bad_share = _arrays(3)
    bad_share["kind_share"] = np.array([0.5, 0.5])
    with pytest.raises(ValueError):
        validate_arrays(bad_share)

    # round trip with the kind keys present
    new = tmp_path / "new"
    arrays2 = _arrays(2)
    arrays2["kind"] = np.array([KIND_WALL_FLOOR, KIND_HEAD])
    arrays2["kind_share"] = np.array([0.8, 1.0])
    save_lines3d(new, arrays2, {}, write_ply=False)
    with np.load(new / "lines3d.npz") as data:
        assert "kind" in data.files and "kind_share" in data.files
    loaded2 = load_lines3d(None, out_dir=new)
    assert loaded2["kind"].tolist() == [KIND_WALL_FLOOR, KIND_HEAD]
    assert loaded2["kind_share"].tolist() == [0.8, 1.0]


def test_kind_share_on_synthetic_multi_view_track():
    # track 0: four observations [jamb, jamb, head, jamb] -> jamb backed by 3/4 of them
    # track 1: a 1:1 tie (head vs wall_floor) -> deterministically the smallest kind id
    # track 2: no observations -> unknown
    obs = Observations(
        track=np.array([0, 0, 0, 0, 1, 1]),
        view=np.array([0, 1, 2, 3, 0, 1]),
        seg=np.array([0, 1, 2, 3, 4, 5]),
        pts=np.zeros((6, 2, 2)),
    )
    seg_kind = np.array(
        [KIND_JAMB, KIND_JAMB, KIND_HEAD, KIND_JAMB, KIND_HEAD, KIND_WALL_FLOOR]
    )
    kind, share = line_kinds(obs, seg_kind, 3)
    assert kind.dtype == np.int64 and share.dtype == np.float64
    assert kind[0] == KIND_JAMB and share[0] == pytest.approx(0.75)
    assert kind[1] == KIND_WALL_FLOOR and share[1] == pytest.approx(
        0.5
    )  # tie -> smallest kind id
    assert kind[2] == KIND_UNKNOWN and share[2] == 0.0

    # a tie between unknown and a real kind goes to unknown (-1 is the smallest code)
    tie = Observations(
        np.array([0, 0]), np.array([0, 1]), np.array([0, 1]), np.zeros((2, 2, 2))
    )
    kind2, share2 = line_kinds(tie, np.array([KIND_JAMB, KIND_UNKNOWN]), 1)
    assert kind2[0] == KIND_UNKNOWN and share2[0] == pytest.approx(0.5)

    # empty observations -> empty results
    empty = Observations(
        np.zeros(0, np.int64),
        np.zeros(0, np.int64),
        np.zeros(0, np.int64),
        np.zeros((0, 2, 2)),
    )
    kind3, share3 = line_kinds(empty, np.zeros(0, np.int64), 0)
    assert kind3.shape == (0,) and share3.shape == (0,)


def _lines(n: int, kind=None, kind_share=None, obs=None) -> Lines:
    if obs is None:
        obs = Observations(
            np.zeros(0, np.int64),
            np.zeros(0, np.int64),
            np.zeros(0, np.int64),
            np.zeros((0, 2, 2)),
        )
    return Lines(
        np.zeros((n, 3)),
        np.tile([1.0, 0.0, 0.0], (n, 1)),
        np.zeros((n, 2, 3)),
        np.full(n, 3, np.int64),
        np.zeros(n),
        np.full(n, 2.0),
        obs,
        kind=kind,
        kind_share=kind_share,
    )


def test_contract_propagation():
    # ImageSegments.build stores the kind (default: all unknown) and validates its length
    view = look_at(
        [0.0, 0.0, 1.5], [2.0, 0.0, 1.5], width=320, height=240, name="v.png"
    )
    segs = np.array([[10.0, 20.0, 90.0, 20.0], [30.0, 40.0, 30.0, 120.0]])
    built = ImageSegments.build(0, view, segs)
    assert built.kind.dtype == np.int64 and built.kind.tolist() == [
        KIND_UNKNOWN,
        KIND_UNKNOWN,
    ]
    with_kind = ImageSegments.build(
        0, view, segs, kind=np.array([KIND_HEAD, KIND_JAMB])
    )
    assert with_kind.kind.tolist() == [KIND_HEAD, KIND_JAMB]
    with pytest.raises(ValueError):
        ImageSegments.build(0, view, segs, kind=np.array([KIND_HEAD]))

    # Lines.subset slices kind / kind_share and remaps the observations
    obs = Observations(
        np.array([0, 0, 2]),
        np.array([0, 1, 2]),
        np.array([0, 1, 2]),
        np.zeros((3, 2, 2)),
    )
    lines = _lines(
        3, kind=np.array([1, 3, 5]), kind_share=np.array([0.9, 0.8, 0.7]), obs=obs
    )
    sub = lines.subset(np.array([True, False, True]))
    assert len(sub) == 2
    assert sub.kind.tolist() == [1, 5] and sub.kind_share.tolist() == [0.9, 0.7]
    assert sub.obs.track.tolist() == [0, 0, 1]
    plain = _lines(2)
    assert plain.subset(np.array([True, False])).kind is None

    # concat_lines concatenates kind / kind_share when every part has them, else the result stays None
    a = _lines(1, kind=np.array([KIND_WALL_FLOOR]), kind_share=np.array([1.0]))
    b = _lines(
        2, kind=np.array([KIND_JAMB, KIND_HEAD]), kind_share=np.array([0.5, 0.75])
    )
    joined = concat_lines([a, b])
    assert joined.kind.tolist() == [KIND_WALL_FLOOR, KIND_JAMB, KIND_HEAD]
    assert joined.kind_share.tolist() == [1.0, 0.5, 0.75]
    mixed = concat_lines([a, _lines(1)])
    assert mixed.kind is None and mixed.kind_share is None


def _tiny_project(root: Path, views) -> Path:
    """Tiny synthetic project (rendered room images, COLMAP text model, classified PLY, indoor class set)."""
    import cv2

    from samcloud.engine.ply_io import write_classified_ply

    project = root / "proj"
    dense = project / "processing_cache" / "dense"
    write_text_model(dense / "sparse_txt", views)
    (dense / "images").mkdir(parents=True)
    for view in views:
        cv2.imwrite(str(dense / "images" / view.name), render_room(view))
    xyz, cls = wall_points(300_000)
    (project / "products" / "classified").mkdir(parents=True)
    write_classified_ply(
        project / "products" / "classified" / "classified.ply", xyz, None, cls
    )
    (project / "project.samcloud.yml").write_text(
        "settings:\n  classification:\n    class_set: indoor\n", encoding="utf-8"
    )
    return project


def _write_sam_labels(project: Path, views) -> None:
    """Rasterise ``dense/sam_labels/<view.name>.png`` aligned with ``render_room``: the room_faces() polygons in
    the same order and projection convention, filled with the real indoor class ids (floor, ceiling, wall x4,
    window, door, panel strips as wall)."""
    import cv2

    from samcloud.lines3d.cloud import class_names

    names = class_names(project, "indoor")
    assert names is not None
    ids = {name.lower(): index for index, name in enumerate(names)}
    face_ids = [
        ids["floor"],
        ids["ceiling"],
        ids["wall"],
        ids["wall"],
        ids["wall"],
        ids["wall"],
        ids["window"],
        ids["door"],
        ids["wall"],
        ids["wall"],
        ids["wall"],
        ids["wall"],
    ]
    labels_dir = project / "processing_cache" / "dense" / "sam_labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    for view in views:
        raster = np.zeros((view.height, view.width), np.uint8)
        for (polygon, _grey), class_id in zip(room_faces(), face_ids):
            cam = _clip_near(polygon @ view.rotation.T + view.translation)
            if len(cam) < 3:
                continue
            uv = np.stack(
                [
                    view.fx * cam[:, 0] / cam[:, 2] + view.cx,
                    view.fy * cam[:, 1] / cam[:, 2] + view.cy,
                ],
                axis=1,
            )
            cv2.fillPoly(
                raster,
                [np.round((uv + 0.5) * 16 - 8).astype(np.int32)],
                int(class_id),
                shift=4,
            )
        assert cv2.imwrite(str(labels_dir / f"{view.name}.png"), raster)


def test_switch_off_has_no_kind_and_identical_arrays(tmp_path: Path):
    """boundaries.enabled=False (explicit) and a config without the boundaries key (defaults) both leave the
    output contract untouched: no kind / kind_share keys and byte-identical arrays."""
    from samcloud.lines3d.run import run_lines3d

    views = room_cameras(8)
    project = _tiny_project(tmp_path, views)
    base = {"detector": {"name": "opencv_lsd"}, "units_per_metre": 1.0}
    out_a, out_b = tmp_path / "outA", tmp_path / "outB"
    meta_a = run_lines3d(
        project,
        out_dir=out_a,
        config={**base, "boundaries": {"enabled": False}},
        logger=lambda message: None,
    )
    meta_b = run_lines3d(
        project, out_dir=out_b, config=base, logger=lambda message: None
    )
    assert (
        "boundaries" not in meta_a and "boundaries" not in meta_b
    )  # metadata only when enabled
    with np.load(out_a / "lines3d.npz") as a, np.load(out_b / "lines3d.npz") as b:
        assert "kind" not in a.files and "kind_share" not in a.files
        assert "kind" not in b.files and "kind_share" not in b.files
        assert set(a.files) == set(b.files)
        for key in a.files:
            np.testing.assert_array_equal(
                a[key], b[key], err_msg=f"array {key} differs between the two runs"
            )
    assert not (project / "lines3d").exists()  # --out keeps the project untouched


def test_enabled_end_to_end_writes_kinds(tmp_path: Path):
    """boundaries.enabled=True classifies the 2D segments from the SAM label rasters and writes kind /
    kind_share next to the lines plus the boundaries block in the metadata."""
    from samcloud.lines3d.run import run_lines3d

    assert DEFAULTS["boundaries"]["enabled"] is False  # the code default stays off

    views = room_cameras(8)
    project = _tiny_project(tmp_path, views)
    _write_sam_labels(project, views)
    out = tmp_path / "out_enabled"
    meta = run_lines3d(
        project,
        out_dir=out,
        config={
            "detector": {"name": "opencv_lsd"},
            "units_per_metre": 1.0,
            "boundaries": {"enabled": True, "min_length_px": 20},
        },
        logger=lambda message: None,
    )
    stats = meta["boundaries"]
    assert stats["enabled"] is True
    assert stats["views_with_labels"] == len(views)
    assert stats["segments_out"] > 0

    data = load_lines3d(project, out_dir=out)
    assert data is not None
    n = len(data["endpoints"])
    assert n > 0
    kind, share = data["kind"], data["kind_share"]
    assert kind.shape == (n,) and share.shape == (n,)
    assert kind.dtype == np.int64 and share.dtype == np.float64
    assert int((kind >= 0).sum()) > 0
    assert set(np.unique(kind).tolist()) & {
        KIND_WALL_FLOOR,
        KIND_WALL_CEILING,
        KIND_JAMB,
        KIND_HEAD,
        KIND_MULLION,
    }
    assert ((share >= 0.0) & (share <= 1.0)).all()
    assert data["meta"]["boundaries"]["enabled"] is True
