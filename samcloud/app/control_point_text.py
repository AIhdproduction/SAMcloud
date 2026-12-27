# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Display text of an unusable control point file."""

from __future__ import annotations

from samcloud.app.i18n import t
from samcloud.control_points.repository import ControlPointFileError


def control_point_error_text(error: Exception) -> str:
    return t(f"control_points.file_error.{error.key}", **error.params) if isinstance(error, ControlPointFileError) else str(error)
