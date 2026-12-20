# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""A curved curb body hangs below its axis in every travel direction (QA rule 17), swept or extruded."""

from __future__ import annotations

import math
from pathlib import Path

import ifcopenshell
import ifcopenshell.geom
import numpy as np
import pytest

from samcloud.bim.core.ifc import write_ifc
from samcloud.bim.core.model import CurbElement, CurbParams, Scene


def _arc(start_deg: float, z0: float = 0.4, radius: float = 12.0, clockwise: bool = False) -> list[tuple[float, float, float]]:
    """A gentle arc whose first segment points (about) towards ``start_deg``."""
    sign = -1.0 if clockwise else 1.0
    centre_angle = math.radians(start_deg) - sign * math.pi / 2.0   # the centre lies to the left (ccw) / right (cw)
    cx, cy = -radius * math.cos(centre_angle), -radius * math.sin(centre_angle)
    return [(cx + radius * math.cos(centre_angle + sign * 0.04 * i), cy + radius * math.sin(centre_angle + sign * 0.04 * i), z0)
            for i in range(8)]


@pytest.mark.parametrize("clockwise", [False, True])
@pytest.mark.parametrize("start_deg", [0.0, 20.0, 45.0, 80.0, 100.0, 150.0, 190.0, 260.0, 300.0, 340.0])
def test_arc_curb_body_never_rises_above_its_axis(tmp_path: Path, start_deg: float, clockwise: bool) -> None:
    axis = _arc(start_deg, clockwise=clockwise)
    scene = Scene()
    scene.add(CurbElement(params=CurbParams(axis=axis, height=0.2, foot_z=[0.28] * len(axis), embed=0.1)))
    path = tmp_path / "curb.ifc"
    write_ifc(scene, path)
    file = ifcopenshell.open(str(path))
    (curb,) = [c for c in file.by_type("IfcCivilElement") if c.ObjectType == "Randstein"]
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    z = np.asarray(ifcopenshell.geom.create_shape(settings, curb).geometry.verts).reshape(-1, 3)[:, 2]
    assert z.max() <= 0.4 + 0.005                    # the axis is the curb top
    assert z.min() == pytest.approx(0.4 - 0.22, abs=0.01)   # the body reaches embed below the foot
