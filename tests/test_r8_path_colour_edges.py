# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""R8 P1: path edges against the terrain re-assigned by colour (samcloud.environment.image_edges.reassign_by_colour)."""
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box

from samcloud.environment.image_edges import reassign_by_colour, refine_partition
from samcloud.environment.ortho_rgb import OrthoRGB

ON = {"edges": {"colour": {"enabled": True}}}  # opt-in: off by default (no gain on the r7 playground, see the module)

CELL = 0.03
GRAVEL, LAWN, ASPHALT = (150, 130, 105), (80, 135, 60), (95, 95, 100)


def _ortho(paint: dict, seed=4, size=(-2.0, 22.0), noise=4.0) -> OrthoRGB:
    lo, hi = size
    n = int(round((hi - lo) / CELL))
    xs = lo + (np.arange(n) + 0.5) * CELL
    ys = hi - (np.arange(n) + 0.5) * CELL
    gx, gy = np.meshgrid(xs, ys)
    img = np.empty((n, n, 3), float)
    img[:] = LAWN
    for poly, colour in paint.items():
        img[shapely.contains_xy(poly, gx, gy)] = colour
    img += np.random.default_rng(seed).normal(0.0, noise, img.shape)
    return OrthoRGB(np.clip(img, 0, 255).astype(np.uint8), np.ones((n, n), bool), lo, hi, CELL)


def _wobbly_path(truth_y=(9.0, 11.0), amp=0.45):
    """Class-raster polygon of a straight 2 m path whose edges wobble by up to ``amp`` (the r7 playground symptom)."""
    x = np.linspace(1.0, 19.0, 61)
    lo = truth_y[0] + amp * np.sin(x * 1.3)
    hi = truth_y[1] + amp * np.sin(x * 0.9 + 1.0)
    return Polygon(np.vstack((np.column_stack((x, lo)), np.column_stack((x[::-1], hi[::-1])))))


def _edge_error(poly: Polygon, x0=3.0, x1=17.0, mean=False) -> float:
    """Largest (or mean) distance of the long edges from the true edges y = 9 / 11 between x0 and x1 (1 cm samples)."""
    edge = poly.boundary.intersection(box(x0, 0.0, x1, 20.0))
    pts = shapely.get_coordinates(shapely.segmentize(edge, 0.01))
    err = np.minimum(np.abs(pts[:, 1] - 9.0), np.abs(pts[:, 1] - 11.0))
    return float(np.mean(err) if mean else np.max(err))


def test_path_edge_moves_onto_the_colour_boundary():
    truth = box(0.0, 9.0, 20.0, 11.0)
    ortho = _ortho({truth: GRAVEL})
    wobbly = _wobbly_path()
    assert _edge_error(wobbly) > 0.4
    regions, report = reassign_by_colour({"path": [wobbly]}, ortho, config=ON)
    new = regions["path"][0]
    assert report["changed"] == 1
    # the wobble (0.45 m) is gone; only where the wrong edge crosses the true one a < 0.2 m taper stays
    assert _edge_error(new) < 0.2 and _edge_error(new, mean=True) < 0.04, (_edge_error(new), _edge_error(new, mean=True))
    assert abs(new.area - wobbly.intersection(box(0, 0, 20, 20)).area) / wobbly.area < 0.3


def test_low_contrast_and_shared_edges_stay():
    wobbly = _wobbly_path()
    same = _ortho({})                                                # path painted like the lawn: no contrast
    regions, report = reassign_by_colour({"path": [wobbly]}, same, config=ON)
    assert report["low_contrast"] == 1 and regions["path"][0].equals(wobbly)
    # an edge along a road polygon keeps its place (no gap / overlap between two pavements)
    road = box(0.0, 11.0, 20.0, 16.0)
    path = Polygon([(1, 9.4), (19, 8.6), (19, 11.0), (1, 11.0)])
    ortho = _ortho({box(0.0, 9.0, 20.0, 11.0): GRAVEL, road: ASPHALT})
    regions, _ = reassign_by_colour({"path": [path], "road": [road]}, ortho, config=ON)
    shared = regions["path"][0].intersection(LineString([(2, 11.0), (18, 11.0)]).buffer(0.01))
    assert shared.area > 0.15 and regions["path"][0].intersection(road).area < 1e-3


def test_refine_partition_keeps_colour_result_when_chains_fall_back():
    truth = box(0.0, 9.0, 20.0, 11.0)
    ortho = _ortho({truth: GRAVEL})
    result = refine_partition({"path": [_wobbly_path()]}, ortho, config={"edges": {"clean": {"enabled": False}, "colour": {"enabled": True}}})
    assert result.report["colour_edges"]["changed"] == 1
    assert "fallback" not in result.report
    assert _edge_error(shapely.union_all(result.regions["path"][0]), mean=True) < 0.05


def test_deep_shadow_keeps_its_side():
    """A lawn in deep shadow has no reliable hue: the path edge there is not moved (no path grown into shaded lawn)."""
    wobbly = _wobbly_path()
    shade = (22, 40, 18)
    dark_lawn = _ortho({box(-2.0, -2.0, 22.0, 9.0): shade, box(-2.0, 11.0, 22.0, 22.0): shade, box(-2.0, 9.0, 0.0, 11.0): shade,
                        box(20.0, 9.0, 22.0, 11.0): shade, box(0.0, 9.0, 20.0, 11.0): GRAVEL})
    regions, report = reassign_by_colour({"path": [wobbly]}, dark_lawn, config=ON)
    assert report["changed"] == 0 and regions["path"][0].equals(wobbly)


def test_colour_stage_is_off_by_default():
    regions, report = reassign_by_colour({"path": [_wobbly_path()]}, _ortho({box(0.0, 9.0, 20.0, 11.0): GRAVEL}))
    assert report["changed"] == 0 and report["polygons"] == 0
