# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Surface faces of outdoor pavement / terrain in :mod:`samcloud.assistant.visual.model_geometry`.

The visual realism package measures pixels per element; before this change pavement and terrain only had CAD
boundary edges (``road_edge`` / ``pavement_edge`` / ``terrain_boundary``) and no faces, so they scored on edges
only and dominated the drone worst-element list.  These tests pin the contract of the new ``face_kind ==
"surface"`` triangles:

* mesh-backed elements keep their own vertex heights (sloped, not flattened to a mean z);
* an element without a mesh is triangulated from its 2D polygon and draped on the scene terrain mesh;
* holes (interior rings, e.g. under vehicles) are respected in both the mesh path (missing triangles) and the
  draped path (hole-spanning triangles dropped);
* the existing boundary edges stay in place;
* no terrain mesh yields no draped faces, not an exception.

Coordinates are deliberately off grid boundaries.  No GPU, no real project.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from samcloud.assistant.visual import model_geometry as mg

# ----------------------------------------------------------------------------------------------------------- helpers


def _element(kind: str, element_id: str, params: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(kind=kind, id=element_id, params=params)


def _scene(*elements: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(elements={element.id: element for element in elements})


def _faces_of(geometry, element_id: str) -> np.ndarray:
    region = geometry.element_index.get(element_id)
    if region is None:
        return geometry.faces[:0]
    return geometry.faces[region.face_start : region.face_stop]


def _labels_of(geometry, element_id: str, name: str) -> list[str]:
    region = geometry.element_index.get(element_id)
    if region is None:
        return []
    return list(getattr(geometry, name)[region.face_start : region.face_stop])


def _terrain_mesh() -> tuple[np.ndarray, np.ndarray]:
    """A single sloped quad 0..10 m, z = 0.05*x + 0.02*y (the plane the drape is checked against)."""
    vertices = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.5],
            [10.0, 10.0, 0.7],
            [0.0, 10.0, 0.2],
        ],
        dtype=np.float64,
    )
    triangles = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    return vertices, triangles


def _terrain_element() -> SimpleNamespace:
    vertices, triangles = _terrain_mesh()
    return _element(
        "terrain", "terrain-0", SimpleNamespace(vertices=vertices, triangles=triangles)
    )


OUTER_RING = [(1.13, 1.17), (8.87, 1.17), (8.87, 8.83), (1.13, 8.83)]
INNER_HOLE = [(3.91, 3.07), (6.09, 3.07), (6.09, 5.93), (3.91, 5.93)]
HOLE = Polygon(INNER_HOLE)


def _assert_draped_on_plane(faces: np.ndarray) -> None:
    xy = faces[:, :, :2]
    expected = 0.05 * xy[:, :, 0] + 0.02 * xy[:, :, 1]
    assert np.allclose(faces[:, :, 2], expected, atol=1e-7)


def _assert_no_face_centroid_in_hole(faces: np.ndarray) -> None:
    for face in faces:
        centroid = Point(float(face[:, 0].mean()), float(face[:, 1].mean()))
        assert not HOLE.covers(centroid), f"surface face fills the hole at {centroid}"


# ------------------------------------------------------------------------------------------------ mesh-backed path


def test_scene_surface_faces_use_the_mesh_heights_and_keep_the_edges():
    from assistant_outdoor_synthetic import shared_project

    project = shared_project()
    scene = mg.load_scene(project, "site")
    assert scene is not None
    geometry = mg.geometry_from_scene(scene)

    expected = {
        "terrain-0": ("terrain", "terrain_boundary"),
        "pavement-road-0": ("pavement", "road_edge"),
    }
    for element_id, (element_type, edge_kind) in expected.items():
        element = scene.elements[element_id]
        n_triangles = len(element.params.triangles)
        region = geometry.element_index[element_id]
        faces = geometry.faces[region.face_start : region.face_stop]
        assert len(faces) == n_triangles  # every mesh triangle becomes one surface face
        assert set(geometry.face_kind[region.face_start : region.face_stop]) == {
            "surface"
        }
        assert set(
            geometry.face_element_type[region.face_start : region.face_stop]
        ) == {element_type}
        # the mesh heights are kept (the synthetic terrain / road is sloped), not a mean z
        z = faces[:, :, 2]
        assert float(z.max() - z.min()) > 0.1
        # boundary edges are unchanged and still belong to the same element
        edges = geometry.edges[region.edge_start : region.edge_stop]
        assert len(edges) > 0
        assert edge_kind in set(
            geometry.edge_kind[region.edge_start : region.edge_stop]
        )
        assert set(
            geometry.edge_element_type[region.edge_start : region.edge_stop]
        ) == {element_type}


def test_mesh_hole_stays_open():
    """A mesh with a missing centre cell must not be filled by the surface builder."""
    xs = [0.0, 1.0, 2.0]
    ys = [0.0, 1.0, 2.0]
    vertices = [(x, y, 0.05 * x + 0.02 * y) for y in ys for x in xs]
    triangles: list[tuple[int, int, int]] = []
    for j in range(2):
        for i in range(2):
            if (j, i) == (1, 1):  # leave the centre cell (1..2, 1..2) as the hole
                continue
            a = j * 3 + i
            triangles += [(a, a + 1, a + 4), (a, a + 4, a + 3)]
    pavement = _element(
        "pavement",
        "pavement-hole",
        SimpleNamespace(vertices=vertices, triangles=triangles, kind="road"),
    )
    geometry = mg.geometry_from_scene(_scene(pavement))
    region = geometry.element_index["pavement-hole"]
    faces = geometry.faces[region.face_start : region.face_stop]
    assert len(faces) == len(triangles)
    for face in faces:
        centroid = face[:, :2].mean(axis=0)
        assert not (1.0 < centroid[0] < 2.0 and 1.0 < centroid[1] < 2.0)


# ---------------------------------------------------------------------------------- draped polygon path + holes


def test_polygon_with_holes_is_draped_on_the_terrain_mesh():
    pavement = _element(
        "pavement",
        "pavement-drape",
        SimpleNamespace(
            vertices=[],
            triangles=[],
            footprint=OUTER_RING,
            holes=[INNER_HOLE],
            kind="road",
        ),
    )
    geometry = mg.geometry_from_scene(_scene(_terrain_element(), pavement))

    faces = _faces_of(geometry, "pavement-drape")
    assert len(faces) > 0
    assert set(_labels_of(geometry, "pavement-drape", "face_kind")) == {"surface"}
    assert set(_labels_of(geometry, "pavement-drape", "face_element_type")) == {
        "pavement"
    }
    _assert_draped_on_plane(faces)
    _assert_no_face_centroid_in_hole(faces)


def test_shapely_footprint_with_interior_ring_is_draped_and_keeps_the_hole():
    footprint = Polygon(OUTER_RING, [INNER_HOLE])
    pavement = _element(
        "pavement",
        "pavement-shapely",
        SimpleNamespace(vertices=[], triangles=[], footprint=footprint, kind="path"),
    )
    geometry = mg.geometry_from_scene(_scene(_terrain_element(), pavement))

    faces = _faces_of(geometry, "pavement-shapely")
    assert len(faces) > 0
    assert set(_labels_of(geometry, "pavement-shapely", "face_kind")) == {"surface"}
    _assert_draped_on_plane(faces)
    _assert_no_face_centroid_in_hole(faces)


def test_dxf_footprint_fallback_is_draped_and_keeps_the_hole():
    footprint = Polygon(OUTER_RING, [INNER_HOLE])
    pavement = _element(
        "pavement",
        "pavement-dxf",
        SimpleNamespace(vertices=[], triangles=[], kind="road"),
    )
    pavement._dxf_footprint = footprint
    geometry = mg.geometry_from_scene(_scene(_terrain_element(), pavement))

    faces = _faces_of(geometry, "pavement-dxf")
    assert len(faces) > 0
    assert set(_labels_of(geometry, "pavement-dxf", "face_kind")) == {"surface"}
    assert set(_labels_of(geometry, "pavement-dxf", "face_element_type")) == {
        "pavement"
    }
    _assert_draped_on_plane(faces)
    _assert_no_face_centroid_in_hole(faces)


def test_polygon_without_a_terrain_mesh_adds_no_faces_and_does_not_raise():
    pavement = _element(
        "pavement",
        "pavement-lonely",
        SimpleNamespace(vertices=[], triangles=[], footprint=OUTER_RING, kind="road"),
    )
    geometry = mg.geometry_from_scene(_scene(pavement))
    assert geometry.face_count == 0
    assert geometry.edge_count == 0
    assert "pavement-lonely" not in geometry.element_index
