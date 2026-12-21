# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Per-class plausibility profiles: segments, generic checks, reassignment and audit reports.

See ``schema.py`` for the ``config/class_profiles.yml`` layout, ``checks.py`` for the check
registry and ``engine.apply_profiles`` for the processing order. Everything is off by default.
"""

from samcloud.engine.profiles.checks import CHECKS, CheckResult, register_check
from samcloud.engine.profiles.schema import ProfileError, SectionProfiles, load_profiles, load_section

__all__ = ["CHECKS", "CheckResult", "ProfileError", "SectionProfiles", "load_profiles", "load_section",
           "register_check"]
