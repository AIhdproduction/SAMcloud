# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Class refinement rules: a relabel-only post-processing stage at the end of step 6.

Rules for vegetation (shrub / tree crown / trunk), ground versus low objects, roofs, facades, spikes and small
islands (outdoor) and floor objects, surface orientation and islands (indoor). They are adapted from the
Metashape AI Classifier (same author) and extended with SAMcloud evidence: multi-view SAM votes from
``classified_scores.npz`` (``win1..3_class`` / ``win1..3_views``, ``top2_class``), point colour, voxel geometry and a
terrain / floor model. Configuration: ``config/class_refine.yml``; documentation: ``docs/class_refine.md``.

The stage never adds, moves or deletes points, so it cannot create extra point layers at walls.
"""

from samcloud.engine.class_refine.config import load_settings, section_for
from samcloud.engine.class_refine.context import RefineContext
from samcloud.engine.class_refine.rules import INDOOR_RULES, OUTDOOR_RULES, run_rules
from samcloud.engine.class_refine.stage import run_stage

__all__ = ["INDOOR_RULES", "OUTDOOR_RULES", "RefineContext", "load_settings", "run_rules", "run_stage", "section_for"]
