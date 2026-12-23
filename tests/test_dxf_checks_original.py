# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The DXF checks give the same answer for a drawing in local plan coordinates and in original (real) coordinates."""

import json
from types import SimpleNamespace

import ezdxf
import numpy as np
import pytest

from samcloud.assistant.quality.common import plan_modelspace
from samcloud.assistant.quality.indoor import _dxf_texts
from samcloud.assistant.quality.indoor_layout import read_dxf_objects
from samcloud.dxf.las_source import Frame
from samcloud.dxf.writer import frame_scale_and_yaw
from samcloud.pointcloud.georeference import save_georeference, scan_georeference


@pytest.mark.parametrize("scale", [1.0, 1.7])
@pytest.mark.parametrize("scan_origin", [None, (500.0, -20.0, 7.0)], ids=["georeferenced", "local scan"])
def test_original_coordinates_are_read_in_plan_coordinates(tmp_path, scale, scan_origin):
    angle = np.radians(21.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1.0]])
    frame = Frame(np.array([2693964.0, 1272943.0, 380.0]), scale, rotation)
    plan = SimpleNamespace(frame={"origin": frame.origin.tolist(), "scale_factor": scale, "rotation": rotation.tolist()}, floor_z=6.3)
    shift = np.zeros(3)
    if scan_origin:
        shift = np.array(scan_origin)
        (tmp_path / "products").mkdir()
        save_georeference(tmp_path / "products" / "georeference.json", scan_georeference(shift, "LOCAL", 5))
    folder = tmp_path / "products" / "dxf" / "export"
    folder.mkdir(parents=True)
    ring = np.array([(1.0, 2.0), (3.0, 2.0), (3.0, 2.8), (1.0, 2.8)])
    _length, yaw = frame_scale_and_yaw(frame, "original")

    def real(points):
        return (frame.to_original(np.column_stack((points, np.full(len(points), 6.3)))) + shift)[:, :2]

    document = ezdxf.new()
    space = document.modelspace()
    space.add_lwpolyline(real(ring), close=True, dxfattribs={"layer": "A-FURN"})
    space.add_text("Bad 4.0 m²", dxfattribs={"layer": "A-AREA", "insert": real(np.array([[2.0, 2.4]]))[0], "rotation": yaw})
    document.saveas(folder / "a_clean.dxf")
    (folder / "last_export.json").write_text(json.dumps({"coordinates": "original"}), encoding="utf-8")

    shape, = read_dxf_objects(folder / "a_clean.dxf", plan)["shapes"]
    np.testing.assert_allclose(shape["geometry"].bounds, (1.0, 2.0, 3.0, 2.8), atol=1e-6)
    (_layer, _text, point), = _dxf_texts(folder / "a_clean.dxf", plan)
    np.testing.assert_allclose(point, (2.0, 2.4), atol=1e-6)
    text = plan_modelspace(folder / "a_clean.dxf", plan).query("TEXT").first
    assert abs((text.dxf.rotation + 180) % 360 - 180) < 1e-6
