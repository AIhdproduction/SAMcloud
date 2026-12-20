# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""What the AI review learns: lessons (generic rules), their outcomes and the export into the repository.

Every review reads the relevant lessons into its prompt, writes new ones at its end and records whether the quality
score went up or down while a lesson was in use.  Wishes the user accepted in the DXF / IFC chat become lessons too.
The store is local (:func:`knowledge_dir`); :func:`export_to_repo` writes the general, scrubbed part into
``samcloud/assistant/knowledge_base`` for everybody who downloads SAMcloud.

Modules: :mod:`.paths` (where things live), :mod:`.store` (lessons), :mod:`.scrub` (no names, paths or coordinates),
:mod:`.export`, :mod:`.capture` (chat wishes), :mod:`.insights` (numbers for the UI).
"""

from __future__ import annotations

from samcloud.assistant.knowledge.capture import (
    capture_async,
    capture_chat_lesson,
    feedback_async,
    feedback_lesson,
    learning_enabled,
)
from samcloud.assistant.knowledge.export import export_report, export_to_repo
from samcloud.assistant.knowledge.paths import knowledge_dir, project_hash
from samcloud.assistant.knowledge.store import (
    Lesson,
    add_lesson,
    all_lessons,
    relevant_lessons,
    set_lesson_status,
    update_lesson_outcomes,
)

__all__ = ["Lesson", "add_lesson", "all_lessons", "capture_async", "capture_chat_lesson", "export_report",
           "export_to_repo", "feedback_async", "feedback_lesson", "knowledge_dir", "learning_enabled", "project_hash", "relevant_lessons",
           "set_lesson_status", "update_lesson_outcomes"]
