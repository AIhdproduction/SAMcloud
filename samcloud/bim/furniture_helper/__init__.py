# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Furniture helper of the AI review (optional, NOT a pipeline step): TRELLIS shape probe of one furniture object.

``probe_object`` (``tool.py``): object-centred oblique perspective renders from the 360 cubemap faces (``views.py``,
occlusion test against the cloud, operator views excluded) -> SAMcloud's own SAM3 masks (``masks.py``) -> RGBA crops ->
TRELLIS.2 shape in the WSL distro on the licence-clean path (``trellis.py``, ``tools/trellis/trellis_shape.py``) -> fit to
the instance points (``fit.py``) -> derived parameters (legs, top thickness, seat / back heights, part boxes,
``params.py``) + overlay images + deviations for the agent.  The TRELLIS mesh is evidence only: it never goes into the
IFC / DXF; the agent changes the clean parametric geometry with ``set_furniture_structure`` / ``resize_furniture``.
Missing WSL / TRELLIS / GPU -> ``{"available": false, "reason": ...}``, everything else works as before.
"""

from samcloud.bim.furniture_helper.tool import probe_object

__all__ = ["probe_object"]
