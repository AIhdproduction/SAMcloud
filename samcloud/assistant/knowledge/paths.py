# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Where the self-improving AI review keeps what it learned.

* :func:`knowledge_dir` is the local store of this installation: ``<user config dir>/ai_knowledge`` (Windows:
  ``%APPDATA%\\SAMcloud\\ai_knowledge``), outside the repository.  The environment variable
  ``SAMCLOUD_AI_KNOWLEDGE_DIR`` overrides it (tests always set it).  It holds the lessons (``lessons_<kind>.jsonl``),
  the quality ledger (``quality_ledger.jsonl``) and the script candidates (``scripts/``).
* :func:`baseline_dir` is the knowledge shipped with SAMcloud: ``samcloud/assistant/knowledge_base/<kind>.jsonl``.
  Everybody who installs SAMcloud gets it.  :func:`export_dir` is where "Export to repo" writes (the same folder).

Nothing here creates a directory; the writers do.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

ENV_KNOWLEDGE_DIR = "SAMCLOUD_AI_KNOWLEDGE_DIR"
ENV_BASELINE_DIR = "SAMCLOUD_AI_KNOWLEDGE_BASE_DIR"
KINDS: tuple[str, ...] = ("indoor", "outdoor")
LEDGER_NAME = "quality_ledger.jsonl"


def _under_pytest() -> bool:
    return bool(os.environ.get("PYTEST_CURRENT_TEST"))


def knowledge_dir() -> Path:
    """The local knowledge store of this installation (not created).

    Inside a test run without the override it is a folder below the temp directory, so a test can never write into
    the real user profile."""
    override = str(os.environ.get(ENV_KNOWLEDGE_DIR) or "").strip()
    if override:
        return Path(override)
    if _under_pytest():
        return Path(tempfile.gettempdir()) / f"samcloud_ai_knowledge_pytest_{os.getpid()}"
    from samcloud.core import secretfile

    return secretfile.config_dir() / "ai_knowledge"


def baseline_dir() -> Path:
    """The knowledge shipped in the repository (``samcloud/assistant/knowledge_base``), read by every installation."""
    override = str(os.environ.get(ENV_BASELINE_DIR) or "").strip()
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[1] / "knowledge_base"


def export_dir() -> Path:
    """Where "Export to repo" writes: :func:`baseline_dir`; inside a test run without the override a temp folder (a
    test never changes the shipped files)."""
    if not str(os.environ.get(ENV_BASELINE_DIR) or "").strip() and _under_pytest():
        return Path(tempfile.gettempdir()) / f"samcloud_ai_knowledge_base_pytest_{os.getpid()}"
    return baseline_dir()


def normalize_kind(kind: str | None) -> str:
    """``"indoor"`` or ``"outdoor"`` (anything else is indoor)."""
    return "outdoor" if str(kind or "").strip().lower() == "outdoor" else "indoor"


def lessons_path(kind: str) -> Path:
    """The local lesson file of ``kind``."""
    return knowledge_dir() / f"lessons_{normalize_kind(kind)}.jsonl"


def baseline_path(kind: str, *, export: bool = False) -> Path:
    """The shipped lesson file of ``kind`` (``export`` True: where the export writes it)."""
    return (export_dir() if export else baseline_dir()) / f"{normalize_kind(kind)}.jsonl"


def ledger_path() -> Path:
    """The quality ledger (one line per review: project hash, kind, score before / after, provider, model)."""
    return knowledge_dir() / LEDGER_NAME


def project_hash(project_dir: Path | str) -> str:
    """A stable, anonymous id of a project for the ledger and the script statistics: 16 hex characters from the
    resolved path.  The path and the project name cannot be read back from it."""
    try:
        text = str(Path(project_dir).resolve())
    except OSError:
        text = str(project_dir)
    return hashlib.sha256(text.replace("\\", "/").lower().encode("utf-8")).hexdigest()[:16]


__all__ = ["ENV_BASELINE_DIR", "ENV_KNOWLEDGE_DIR", "KINDS", "baseline_dir", "baseline_path", "export_dir",
           "knowledge_dir", "ledger_path", "lessons_path", "normalize_kind", "project_hash"]
