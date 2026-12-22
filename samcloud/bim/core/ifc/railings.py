# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Indoor railings: ``FenceElement`` with a storey (stair flight sides, void / atrium edges) -> ``IfcRailing``.

The railing is an upright ribbon (``thickness`` wide) under its top edge ``params.axis`` down by ``params.height``,
contained in its storey, ``PredefinedType`` GUARDRAIL, ``Pset_RailingCommon`` (Height) and ``Qto_RailingBaseQuantities``
(Length).  Outdoor fences (no storey) stay with :mod:`samcloud.bim.core.ifc.outdoor`.
"""

from __future__ import annotations

import ifcopenshell.api.pset
import numpy as np

from samcloud.bim.core.ifc import shapes
from samcloud.bim.core.ifc.context import ExportContext
from samcloud.bim.core.ifc.elements import element_name, new_product, valid_predefined
from samcloud.bim.core.model.elements import FenceElement


def is_indoor_railing(element: object) -> bool:
    return isinstance(element, FenceElement) and element.storey_id is not None


def write_railings(ctx: ExportContext) -> int:
    from samcloud.bim.core.ifc.outdoor import _ribbon_mesh

    written = 0
    for element in ctx.scene.elements.values():
        if not is_indoor_railing(element):
            continue
        axis = np.asarray(element.params.axis, dtype=float)
        height = float(element.params.height)
        length = float(np.hypot(*np.diff(axis[:, :2], axis=0).T).sum())
        product = new_product(ctx, element, "IfcRailing", element_name(element, "Railing"), description=f"Railing, h {height:.2f} m")
        product.PredefinedType = valid_predefined(ctx, element, "IfcRailingTypeEnum", "GUARDRAIL")
        shapes.place(ctx, product, (0.0, 0.0, 0.0))
        half = float(element.params.thickness) / 2.0
        vertices, triangles = _ribbon_mesh(axis[:, :2], half, -half, axis[:, 2], axis[:, 2] - height)
        item = shapes.triangulated_face_set(ctx.file, vertices, triangles)
        shapes.assign_representations(ctx, product, [shapes.tessellation_representation(ctx, item)])
        common = ifcopenshell.api.pset.add_pset(ctx.file, product=product, name="Pset_RailingCommon")
        ifcopenshell.api.pset.edit_pset(ctx.file, pset=common, properties={"Height": height, "IsExternal": False})
        quantities = ifcopenshell.api.pset.add_qto(ctx.file, product=product, name="Qto_RailingBaseQuantities")
        ifcopenshell.api.pset.edit_qto(ctx.file, qto=quantities, properties={"Length": length})
        written += 1
    return written
