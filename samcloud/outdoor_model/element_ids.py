# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Element ids on the outdoor DXF entities: the same id, IFC class and GlobalId as the IFC product of the element.

The outdoor DXF builders tag their entity dicts with ``_element_id`` (= the scene element id = IFC ``Tag``),
``_ifc_class`` and ``_ifc_guid`` (the deterministic GlobalId the IFC writer gives that id, see
:mod:`samcloud.bim.core.ifc.ids`); ``samcloud.dxf.writer`` stores them as XDATA ``SAMCLOUD`` on every DXF entity drawn
for the element (the mechanism of ``samcloud.dxf.plan_sync`` indoors).  So a DXF entity and its IFC product are found
from each other without any geometric guessing (basis of the outdoor dxf_ifc_match check).

Derived parts that the IFC writes as products of their own use derived keys, written the same way by the IFC writer:
``<building id>-roof`` (IfcRoof), ``<building id>-base-slab`` (IfcSlab BASESLAB), ``<curb id>-gutter`` (Wasserstein).
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from typing import Any


@lru_cache(maxsize=65536)
def ifc_guid(key: str) -> str:
    """The IFC GlobalId the IFC writer gives the scene id / derived key ``key`` (``set_guid``)."""
    from samcloud.bim.core.ifc.ids import guid_from_uuid, uuid_of

    return guid_from_uuid(uuid_of(str(key)))


def roof_id(building_id: str) -> str:
    """Key of the IfcRoof of a building (tag and GlobalId source)."""
    return f"{building_id}-roof"


def tag(entity: dict, element_id: str, ifc_class: str, *, members: Iterable[str] | None = None) -> dict:
    """``entity`` with the element id, IFC class and IFC GlobalId (in place; returned for chaining)."""
    entity["_element_id"] = str(element_id)
    entity["_ifc_class"] = str(ifc_class)
    entity["_ifc_guid"] = ifc_guid(str(element_id))
    if members:
        entity["_element_members"] = [str(m) for m in members]
    return entity


# IFC class the outdoor writer (samcloud.bim.core.ifc.outdoor / structure / elements) gives each scene element type
OUTDOOR_IFC_CLASS = {
    "BuildingElement": "IfcBuilding", "PavementElement": "IfcCivilElement", "CurbElement": "IfcCivilElement",
    "FenceElement": "IfcRailing", "SiteWallElement": "IfcWall", "TreeElement": "IfcGeographicElement",
    "ShrubElement": "IfcGeographicElement", "VegetationAreaElement": "IfcGeographicElement", "TerrainElement": "IfcGeographicElement",
    "ManholeElement": "IfcDistributionChamberElement", "MarkingElement": "IfcAnnotation", "WindowElement": "IfcWindow",
    "DoorElement": "IfcDoor", "BeamElement": "IfcBeam", "ColumnElement": "IfcColumn", "WallElement": "IfcWall",
}


def ifc_class_of(element: Any) -> str:
    """The IFC class the outdoor export writes for a scene element."""
    if getattr(element, "ifc_class", "") in ("IfcChimney", "IfcWindow"):  # Chimneys / roof windows are ColumnElements
        return str(element.ifc_class)
    return OUTDOOR_IFC_CLASS.get(type(element).__name__) or str(getattr(element, "ifc_class", "") or "")


def tag_element(entity: dict, element: Any, ifc_class: str | None = None, *, members: Iterable[str] | None = None) -> dict:
    """:func:`tag` with the id and (default) IFC class of a scene element."""
    return tag(entity, str(element.id), ifc_class or ifc_class_of(element), members=members)


__all__ = ["OUTDOOR_IFC_CLASS", "ifc_class_of", "ifc_guid", "roof_id", "tag", "tag_element"]
