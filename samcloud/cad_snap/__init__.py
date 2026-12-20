# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Snap CAD edges (DXF + IFC) to measured 3D line segments.

Flag-guarded (``config/cad_snap.yml``, ``enabled: true`` by default, indoor wall + opening_jamb only).  Pure geometry: ``match`` estimates one robust
perpendicular shift per CAD element from the 3D lines, ``field`` turns the accepted shifts into a displacement field
that moves every vertex lying on a shifted edge (shared vertices by line intersection), ``indoor`` / ``outdoor`` apply
it to the shared geometric model before the DXF and IFC writers run.  Offline check: ``python -m samcloud.cad_snap``.
"""

from samcloud.cad_snap.config import CadSnapSettings, cad_snap_fingerprint, load_cad_snap_settings, settings_from_mapping
from samcloud.cad_snap.field import Band, DisplacementField, band_for
from samcloud.cad_snap.lines import Lines3D, lines_from_arrays, load_lines3d, quality_mask
from samcloud.cad_snap.match import SnapDecision, SnapElement, match_element

__all__ = [
    "Band", "CadSnapSettings", "DisplacementField", "Lines3D", "SnapDecision", "SnapElement", "band_for", "cad_snap_fingerprint",
    "lines_from_arrays", "load_cad_snap_settings", "load_lines3d", "match_element", "quality_mask", "settings_from_mapping",
]
