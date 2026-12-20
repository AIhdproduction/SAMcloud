# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Sandboxed agent scripts with automatic adoption.

The review agent may write a small Python analysis script (tool ``run_script``).  It is statically checked, runs in a
separate restricted process on a JSON snapshot of the plan / scene and returns measurements and edit proposals; the
proposals go through the normal QA gate of the caller.  Every script is stored as a candidate in the local knowledge
directory and is adopted automatically as a permanent tool (``script_<name>``) when it improved the quality score on
several projects without a regression.  Adopted scripts can be exported into the repository library
(``samcloud/assistant/scripts_library``) so every installation gets them.

Public interface (described in ``docs/ai_review.md``)::

    script_tool_specs(kind) -> list[dict]
    handle_script_call(name, args, ctx: ScriptContext) -> dict
    record_run_outcome(project_hash, kind, used_scripts, score_before, score_after) -> list[str]
    export_adopted_to_repo() -> list[Path]
"""

from samcloud.assistant.scripts.api import (
    ADOPTED_PREFIX,
    RUN_SCRIPT,
    ScriptContext,
    allowed_ops,
    export_adopted_to_repo,
    handle_script_call,
    note_qa_outcome,
    record_run_outcome,
    script_tool_specs,
)
from samcloud.assistant.scripts.checker import check_code
from samcloud.assistant.scripts.config import ScriptSettings, load_script_settings
from samcloud.assistant.scripts.sandbox import SandboxLimits, SandboxResult, run_sandboxed
from samcloud.assistant.scripts.store import adoption_check, list_scripts, script_counts, script_stats

__all__ = [
    "ADOPTED_PREFIX", "RUN_SCRIPT", "SandboxLimits", "SandboxResult", "ScriptContext", "ScriptSettings",
    "adoption_check", "allowed_ops", "check_code", "export_adopted_to_repo", "handle_script_call", "list_scripts",
    "load_script_settings", "note_qa_outcome", "record_run_outcome", "run_sandboxed", "script_counts", "script_stats",
    "script_tool_specs",
]
