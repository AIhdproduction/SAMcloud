# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""F2: windows / doors on the facade orthos, regularised (samcloud/buildings/facade_windows.py) and the quality check
outdoor.facade_window_regularity."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import box

from samcloud.buildings.facade_windows import (
    FacadeOrthoWindows, classic_openings, combine_with_photo, facade_ground, regularity, regularize_openings, split_band,
)

CELL = 0.02
Z_MAX = 7.0
# a 12 x 7 m plaster facade: two storeys of four 1.2 x 1.4 m windows, one 1.0 x 2.1 m door at the ground
WINDOWS = [(1.0 + 2.6 * i, 2.2 + 2.6 * i, z0, z0 + 1.4) for i in range(4) for z0 in (1.0, 4.0)]
DOOR = (10.6, 11.6, 0.0, 2.1)


def _facade(seed: int = 3):
    rng = np.random.default_rng(seed)
    height, width = int(Z_MAX / CELL), int(12.0 / CELL)
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[...] = (205, 196, 180)  # plaster
    rgb = np.clip(rgb.astype(int) + rng.integers(-6, 7, size=rgb.shape), 0, 255).astype(np.uint8)
    for u0, u1, z0, z1 in [*WINDOWS, DOOR]:
        r0, r1 = int((Z_MAX - z1) / CELL), int((Z_MAX - z0) / CELL)
        c0, c1 = int(u0 / CELL), int(u1 / CELL)
        rgb[r0:r1, c0:c1] = (55, 62, 70)  # glass / door leaf
        rgb[r0:r1, (c0 + c1) // 2 - 1:(c0 + c1) // 2 + 1] = (230, 230, 230)  # a thin (4 cm) white glazing bar, closed by close_m
    valid = np.ones((height, width), dtype=bool)
    return rgb, valid


def _ortho():
    rgb, valid = _facade()
    surface = SimpleNamespace(polygon=box(0.0, 0.0, 12.0, Z_MAX), z_min=0.0, z_max=Z_MAX)
    return SimpleNamespace(name="building-1_facade-0", rgb=rgb, valid=valid, views=np.full(valid.shape, 3, dtype=np.uint8), cell=CELL,
                           z_max=Z_MAX, z_min=0.0, surface=surface,
                           facade_to_pixel=lambda u, z: (np.asarray(u, float) / CELL, (Z_MAX - np.asarray(z, float)) / CELL))


def _match(found, truth, tol=0.08):
    return [f for f in found if any(abs(f["u0"] - t[0]) <= tol and abs(f["u1"] - t[1]) <= tol and abs(f["z0"] - t[2]) <= tol and abs(f["z1"] - t[3]) <= tol
                                    for t in truth)]


def test_classic_detector_finds_the_known_windows_and_the_door():
    rgb, valid = _facade()
    ground = lambda _u: 0.0  # noqa: E731
    found = classic_openings(rgb, valid, CELL, Z_MAX, {}, ground=ground)
    windows = [f for f in found if f["kind"] == "window"]
    doors = [f for f in found if f["kind"] == "door"]
    assert len(windows) == 8 and len(doors) == 1
    assert len(_match(windows, WINDOWS)) == 8
    assert _match(doors, [DOOR])


def test_regularised_result_is_regular_and_the_door_stands_on_the_ground():
    detector = FacadeOrthoWindows({}, labeler_factory=None)
    detector.settings["sam"] = False
    rects, source = detector.detect_one(_ortho())
    assert source == "classic"
    windows = [r for r in rects if r["kind"] == "window"]
    assert len(windows) == 8 and regularity(rects)["score"] == 1.0
    assert len({round(w["z0"], 6) for w in windows}) == 2 and len({round(w["u0"], 6) for w in windows}) == 4
    assert len({(round(w["u1"] - w["u0"], 6), round(w["z1"] - w["z0"], 6)) for w in windows}) == 1  # one size
    door = next(r for r in rects if r["kind"] == "door")
    assert door["z0"] == pytest.approx(0.0, abs=1e-9) and door["photo_views"] == 3


def test_regularize_snaps_jittered_rectangles():
    rng = np.random.default_rng(1)
    jittered = [{"kind": "window", "u0": u0 + rng.uniform(-0.05, 0.05), "u1": u1 + rng.uniform(-0.05, 0.05),
                 "z0": z0 + rng.uniform(-0.05, 0.05), "z1": z1 + rng.uniform(-0.05, 0.05)} for u0, u1, z0, z1 in WINDOWS]
    assert regularity(jittered)["score"] < 0.5
    before = [dict(item) for item in jittered]
    snapped = regularize_openings(jittered)
    assert jittered == before  # the input is not changed in place
    report = regularity(snapped)
    assert report["score"] == 1.0 and report["rows"] == 2 and report["columns"] == 4
    for item, truth in zip(sorted(snapped, key=lambda r: (r["u0"], r["z0"])), sorted(WINDOWS)):
        assert item["u0"] == pytest.approx(truth[0], abs=0.06) and item["z1"] == pytest.approx(truth[3], abs=0.06)


def test_window_band_is_split_at_its_repeated_mullions():
    # vertical edges every 0.9 m (mullion pairs) over a 9 m band
    cols = int(9.0 / CELL)
    gx = np.zeros((40, cols))
    for k in range(1, 10):
        c = int(k * 0.9 / CELL)
        gx[:, max(c - 2, 0)] = gx[:, min(c + 2, cols - 1)] = 50.0
    pieces = split_band(gx, CELL, {})
    widths = [(b - a) * CELL for a, b in pieces]
    assert len(pieces) == 10 and np.median(widths) == pytest.approx(0.9, abs=0.05)


def test_sam_path_with_an_injected_labeler_and_cpu_fallback_without_gpu(monkeypatch):
    class _Labeler:
        def label_image_scores(self, rgb):
            red = np.asarray(rgb)[..., 0].astype(int)
            labels = ((red < 100) | (red > 222)).astype(np.uint8)  # glass and its glazing bar = window
            return labels, labels.astype(np.float16)

    detector = FacadeOrthoWindows({}, labeler_factory=_Labeler)
    found = detector.detect({0: _ortho()})
    assert found[0]["source"] == "sam" and detector.report["sam"] == 1
    assert len(found[0]["rects"]) == 9 and found[0]["regularity"]["score"] == 1.0
    monkeypatch.setenv("SAMCLOUD_NO_GPU", "1")
    from samcloud.core.gpu_memory import gpu_usable

    assert gpu_usable(0.0) == (False, "GPU disabled (SAMCLOUD_NO_GPU)")
    cpu = FacadeOrthoWindows({})
    found = cpu.detect({0: _ortho()})
    assert found[0]["source"] == "classic" and "SAM3 off" in cpu.report["gpu"]


def test_combine_keeps_photo_labels_and_adds_or_replaces_by_evidence():
    window = {"kind": "window", "u0": 1.0, "u1": 2.2, "z0": 1.0, "z1": 2.4, "photo_views": 3}
    other = {"kind": "window", "u0": 3.6, "u1": 4.8, "z0": 1.0, "z1": 2.4, "photo_views": 3}
    photo = {0: {"rects": [window], "seen": {"cell": 0.04}}, 1: {"rects": [window]}}
    ortho = {0: {"rects": [dict(window, u1=2.0), other], "source": "classic"},  # overlapping one stays photo, the new one is added
             1: {"rects": [window, other], "source": "sam"},                     # SAM ortho, as regular: replaces
             2: {"rects": [other], "source": "classic"}}                          # no photo labels: ortho only
    combined, counts = combine_with_photo(photo, ortho, {})
    assert combined[0]["rects"] == [window, other] and combined[0]["seen"] == {"cell": 0.04}
    assert combined[1]["source"] == "ortho_sam" and len(combined[1]["rects"]) == 2
    assert combined[2]["rects"] == [other] and counts == {"ortho_only": 1, "replaced": 1, "added": 1, "kept_photo": 1}
    never, _ = combine_with_photo(photo, ortho, {"replace": "never"})
    assert never[1]["rects"] == [window, other] and "source" not in never[1]


def test_facade_ground_follows_the_polygon_bottom():
    from shapely.geometry import Polygon

    surface = SimpleNamespace(polygon=Polygon([(0, 0.0), (10, 1.0), (10, 6), (0, 6)]), z_min=0.0, z_max=6.0)
    ground = facade_ground(surface)
    assert ground(0.0) == pytest.approx(0.0) and ground(5.0) == pytest.approx(0.5) and ground(10.0) == pytest.approx(1.0)


def _scene_with_windows(rects):
    from samcloud.outdoor_model.buildings import facade_window_elements

    elements = {}
    for number, (u0, u1, z0, z1) in enumerate(rects):
        for element in facade_window_elements("building-1", f"w{number}", (0.0, 0.0), (12.0, 0.0), (u0, 0.0), (u1, 0.0), z0, z1, base_z=0.0,
                                              outward=(0.0, -1.0)):
            elements[element.id] = element
    return SimpleNamespace(elements=elements)


def test_quality_check_facade_window_regularity():
    from samcloud.assistant.quality.outdoor import FUNCTIONS, OutdoorContext
    from samcloud.assistant.quality.specs import OUTDOOR_SPECS

    assert "outdoor.facade_window_regularity" in FUNCTIONS
    assert any(s.id == "outdoor.facade_window_regularity" and s.title_de and s.title_en for s in OUTDOOR_SPECS)
    check = FUNCTIONS["outdoor.facade_window_regularity"]
    regular = check(OutdoorContext(scene=_scene_with_windows(WINDOWS)))
    assert regular.passed and regular.score == 1.0 and regular.metrics["rows"] == 2 and regular.metrics["columns"] == 4
    shifted = [(u0, u1, z0 + (0.08 if i == 2 else 0.0), z1) for i, (u0, u1, z0, z1) in enumerate(WINDOWS)]
    bad = check(OutdoorContext(scene=_scene_with_windows(shifted)))
    assert not bad.passed and bad.score < 1.0 and bad.element_ids


def test_openings_of_coplanar_surfaces_are_regularised_together():
    from samcloud.buildings.openings import _regularize_planes

    def cand(u0, u1, z0, z1, kind="window", ref=None):
        return {"kind": kind, "u0": u0, "u1": u1, "z0": z0, "z1": z1, "reference_z": ref}

    # two surfaces of one facade plane (y = 0); the second runs backwards from x = 20 (u = 20 - x)
    a = SimpleNamespace(normal_xy=np.array([0.0, -1.0]), origin_xy=np.array([0.0, 0.0]), direction_xy=np.array([1.0, 0.0]))
    b = SimpleNamespace(normal_xy=np.array([0.0, -1.0]), origin_xy=np.array([20.0, 0.02]), direction_xy=np.array([-1.0, 0.0]))
    other = SimpleNamespace(normal_xy=np.array([1.0, 0.0]), origin_xy=np.array([25.0, 0.0]), direction_xy=np.array([0.0, 1.0]))
    on_a = [cand(1.0, 2.2, 1.00, 2.40), cand(4.0, 5.25, 1.06, 2.45)]
    on_b = [cand(20 - 13.2, 20 - 12.0, 0.95, 2.38), cand(20 - 16.0, 20 - 15.0, 0.02, 2.1, "door", ref=0.0)]
    on_other = [cand(1.0, 2.0, 3.0, 4.0), cand(3.0, 4.1, 3.1, 4.0)]  # another plane: not mixed in
    _regularize_planes([(a, on_a, None), (b, on_b, None), (other, on_other, None)], {"row_tolerance_m": 0.15, "size_tolerance_m": 0.12})
    windows = on_a + [on_b[0]]
    assert len({round(w["z0"], 9) for w in windows}) == 1 and len({round(w["z1"], 9) for w in windows}) == 1  # one row over both surfaces
    assert len({round(w["u1"] - w["u0"], 9) for w in windows}) == 1  # one size
    assert on_b[0]["u0"] < on_b[0]["u1"] and abs(0.5 * (on_b[0]["u0"] + on_b[0]["u1"]) - (20 - 12.6)) < 0.05  # back in b's own frame
    assert on_b[1]["z0"] == 0.0  # the door stands on its DTM reference
    assert on_other[0]["z0"] != on_a[0]["z0"]
