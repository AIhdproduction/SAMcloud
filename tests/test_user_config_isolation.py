# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The suite must never read or write the real user config dir (%APPDATA%\SAMcloud)."""

from __future__ import annotations

import os
from pathlib import Path

from conftest import REAL_USER_CONFIG_DIR


def _under_real(path: Path) -> bool:
    if REAL_USER_CONFIG_DIR is None:
        return False
    real = Path(os.path.realpath(path))
    return real == REAL_USER_CONFIG_DIR or REAL_USER_CONFIG_DIR in real.parents


def test_user_config_paths_are_not_the_real_appdata() -> None:
    from samcloud.assistant import credentials, settings
    from samcloud.assistant.knowledge import paths
    from samcloud.core import secretfile
    from samcloud.share import credentials as share_credentials

    resolved = [
        secretfile.config_dir(),
        settings.user_settings_path(),
        credentials.credentials_path(),
        paths.knowledge_dir(),
    ]
    resolved.append(share_credentials.credentials_path())
    for path in resolved:
        assert not _under_real(path), path


def test_saving_credentials_lands_below_the_test_appdata() -> None:
    from samcloud.assistant import credentials

    written = credentials.save_ai_credentials({"openai_api_key": "sk-test-isolation"})
    assert not _under_real(written)
    assert Path(os.environ["APPDATA"]) in Path(os.path.realpath(written)).parents or Path(os.environ["APPDATA"]) in written.parents
