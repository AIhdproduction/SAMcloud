# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""One answer to: does the model of a project have a position and a scale?

A model placed by control points counts first: ``products/georeference.json``, or for a LOCAL survey system (no
georeference.json, the model already stands in that system) the frame noted in the control point report. Photos with
unusable GPS have no ``products/gps_ref.txt``, so that file alone never decides.
"""

from __future__ import annotations

import json
from pathlib import Path

LOCAL_SURVEY_FRAME = "local_tags"  # name in the reports, also of a LOCAL model placed by ordinary control points


def in_local_survey_frame(project: Path | str) -> bool:
    """Whether AprilTags or control points placed the model into local survey coordinates."""
    try:
        report = json.loads((Path(project) / "reports" / "control_points_report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(report, dict) and report.get("source_frame") == LOCAL_SURVEY_FRAME


def is_georeferenced(project: Path | str) -> bool:
    """Whether the model has its position and scale now."""
    return (Path(project) / "products" / "georeference.json").is_file() or in_local_survey_frame(project)


def can_be_georeferenced(project: Path | str) -> bool:
    """The same, or the GPS of the photos is there to compute it from."""
    return is_georeferenced(project) or (Path(project) / "products" / "gps_ref.txt").is_file()
