# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Outdoor classification cleanup chain inside the geometric refinement (``refine.refine_classification``).

One module per group of steps (``lawn``: 1, ``manhole``: 3a + 6b, ``terrain``: 3b + 9, ``reassign``: 4w + 4w2,
``objects``: 6a + 6c + 6e, ``fences``: 6d + 6d2, ``walls``: 7a, ``paving``: 10), ``chain`` runs them at fixed positions of the refinement
(see its docstring). Configuration: section ``outdoor_cleanup`` of ``config/geometry.yml`` (on by default;
switch off there or with a config overlay ``geometry: {outdoor_cleanup: {enabled: false}}``). The chain changes
two class rules through optional rule keys (``rules.fence.carpet_hag``, ``rules.curb.max_pave_rel``), the
flat-roof sources and the recipients of the rule reassignment; everything else is label steps on 1-D per-point
arrays. Standalone on finished products::

    python -m samcloud.engine.geometry.outdoor_cleanup --project <project> --out-dir <dir>
"""

from samcloud.engine.geometry.outdoor_cleanup.chain import STEP_ORDER, OutdoorCleanup, outdoor_cleanup_for
from samcloud.engine.geometry.outdoor_cleanup.common import CleanupError, StepContext
from samcloud.engine.geometry.outdoor_cleanup.config import (
    RECIPIENTS, SECTION, STEP_DEFAULTS, CleanupConfig, effective_geometry_config, parse_cleanup,
)

__all__ = ["RECIPIENTS", "SECTION", "STEP_DEFAULTS", "STEP_ORDER", "CleanupConfig", "CleanupError", "OutdoorCleanup",
           "StepContext", "effective_geometry_config", "outdoor_cleanup_for", "parse_cleanup"]
