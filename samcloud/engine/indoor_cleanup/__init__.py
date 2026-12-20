# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Indoor classification cleanup chain (stage ``after_instances`` at the end of workflow step 6).

One module per step (``instance_sanity``: I1 + SRV-C, ``profile_gates``: STR-A + SRV-A via the class-profile
engine, ``levels``: L1 + U1c, ``ceiling_attached``: C4 (installation attached to the ceiling -> ceiling),
``kitchen``: K, ``washbasin``: W, ``sanitary``: N1 + S1, ``floor_veto``: R1,
``openings``: G1R + D1R, optionally with the per-point SAM view evidence of ``evidence``), ``chain`` runs them in the fixed order and handles the files. Configuration: section
``indoor_cleanup`` of ``config/class_profiles.yml`` (on by default). Standalone on finished products::

    python -m samcloud.engine.indoor_cleanup --cloud classified.ply --scores classified_scores.npz.gz \
        --instances instances.json --out-dir <dir> [--config class_profiles.yml] [--steps levels kitchen ...]
"""

from samcloud.engine.indoor_cleanup.chain import REPORT_NAME, STEP_ORDER, run_chain, run_stage
from samcloud.engine.indoor_cleanup.common import CleanupError, Context, levels_from_planes, planes_with_mirrors
from samcloud.engine.indoor_cleanup.config import CleanupConfig, load_cleanup_config, parse_cleanup

__all__ = ["REPORT_NAME", "STEP_ORDER", "CleanupConfig", "CleanupError", "Context", "levels_from_planes",
           "load_cleanup_config", "parse_cleanup", "planes_with_mirrors", "run_chain", "run_stage"]
