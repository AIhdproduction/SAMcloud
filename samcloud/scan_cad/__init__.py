# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""DXF floor plans and one IFC model from classified laser scans of whole buildings.

Input of a scan project (written by the scan import and the scan classifier, nothing else is read):

* ``products/classified/classified.las`` (or ``.ply``) with SAMcloud LAS codes in ``classification`` and real metres.
  Optional point dimensions: ``zone`` (0 unknown, 1 indoor, 2 outdoor; unknown counts as indoor),
  ``point_source_id`` (station index), ``instance_id``.
* ``products/scan_views.json``: ``stations`` = ``[{index, name, scene, scanner_position}]``, ``scanner_position`` in the
  coordinates of the cloud; a mobile scan has ``camera_position`` along its way instead, the side a wall was seen from is then
  taken from the nearest camera with a free line to it. The file marks the project as a scan project. Storey names come from station names such as
  ``05_1OG 096``; every field may be missing.

A project without ``scan_views.json`` is never touched by this package.
"""
