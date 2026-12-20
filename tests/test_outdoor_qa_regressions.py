# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md

import numpy as np
from shapely.geometry import Polygon

from samcloud.assistant.domains.outdoor_edits import OutdoorProposal
from samcloud.assistant.scripts.plugins import building_evidence
from samcloud.assistant.scripts.slots import SLOTS
from samcloud.bim.core.ifc.writer import write_ifc
from samcloud.bim.core.model import BuildingElement, BuildingParams, WallElement, WallParams
from samcloud.buildings.extrude import extrude_lod1
from samcloud.drone.contracts import BuildingInstance, FacadePlane, LocalFrame, PointSet
from samcloud.outdoor_model.scene import assemble_scene


def test_facade_plane_slot_counts_numpy_inliers():
    indices = np.array([0, 1])
    points = PointSet(xyz=np.array([[0., 0., 0.], [0., 1., 2.]]), classes=np.zeros(2, dtype=np.uint16))
    plane = FacadePlane(normal=np.array([1., 0., 0.]), d=0., inliers=indices, rmse=0.)
    instance = BuildingInstance(1, indices, facades=[plane])

    evidence = building_evidence([instance], points, SLOTS["facade_plane"])
    assert evidence["items"][0]["inliers"] == 2


def test_outdoor_qa_exports_remapped_faces_after_sharpening_a_corner(tmp_path):
    ring = Polygon([(0, 0), (19.4, 0), (19.7, 0.1), (19.9, 0.3), (20, 0.6), (20, 10), (0, 10)])
    vertices, triangles, roles = extrude_lod1(ring, 6., 0.)
    slabs = [{"id": "roof-1", "faces": np.flatnonzero(roles == 2).tolist()}]
    params = BuildingParams(vertices=vertices.tolist(), triangles=triangles.tolist(), face_roles=roles.tolist(), roof_slabs=slabs)
    building = BuildingElement(id="building-1", params=params)
    wall = WallElement(id="building-1-wall", building_id=building.id,
                       params=WallParams(start=(0, 0), end=(19.4, 0), thickness=0.2, height=6.),
                       evidence={"face_indices": np.flatnonzero(roles == 1).tolist()})
    scene = assemble_scene([building, wall], frame=LocalFrame((0., 0., 0.), epsg=None))
    proposal = OutdoorProposal(scene)
    proposal.apply({"op": "set_corner", "target": building.id, "params": {"point": {"e": 20, "n": 0}, "mode": "sharp"}})

    edited = proposal.scene.elements[building.id].params
    assert len(edited.triangles) < len(triangles)
    write_ifc(proposal.scene, tmp_path / "corner.ifc")
    assert proposal.scene.elements[wall.id].evidence["face_indices"] == [i for i, role in enumerate(edited.face_roles) if role == 1]
    assert edited.roof_slabs[0]["faces"] == [i for i, role in enumerate(edited.face_roles) if role == 2]
    assert wall.evidence["face_indices"] == np.flatnonzero(roles == 1).tolist()
    assert params.roof_slabs[0]["faces"] == np.flatnonzero(roles == 2).tolist()
