# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Test workspace fixture compatible with the project's no-tmpdir test command."""

from __future__ import annotations

import os
import re
import tempfile
import time
import uuid
from pathlib import Path

import pytest

# The real user config dir, captured before any test can change APPDATA. Nothing in the suite may resolve to it.
_REAL_APPDATA = os.environ.get("APPDATA")
REAL_USER_CONFIG_DIR = Path(os.path.realpath(Path(_REAL_APPDATA) / "SAMcloud")) if _REAL_APPDATA else None


def _is_real_user_dir(path: Path) -> bool:
    if REAL_USER_CONFIG_DIR is None:
        return False
    real = Path(os.path.realpath(path))
    return real == REAL_USER_CONFIG_DIR or REAL_USER_CONFIG_DIR in real.parents


@pytest.fixture(autouse=True)
def _isolated_user_config(monkeypatch: pytest.MonkeyPatch):
    """Every test gets its own APPDATA / XDG_CONFIG_HOME below the test workdir, and a guard that raises when the
    SAMcloud user config dir (ai_settings.yaml, ai_credentials.yaml, share_credentials.yaml, ai_knowledge) still
    resolves to the real ``%APPDATA%\SAMcloud`` (2026-12-03: a test run overwrote the owner's real AI settings and key).
    Tests that need a specific location still call ``monkeypatch.setenv("APPDATA", ...)`` themselves."""
    from samcloud.core import secretfile

    base = Path(os.environ.get("SAMCLOUD_TEST_WORKDIR") or tempfile.gettempdir())
    base = Path(os.path.realpath(base)) / f"userconfig_{uuid.uuid4().hex}"
    monkeypatch.setenv("APPDATA", str(base / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(base / "xdg"))
    original = secretfile.config_dir

    def guarded() -> Path:
        result = original()
        if _is_real_user_dir(result):
            raise RuntimeError(f"test touched the real SAMcloud user config dir: {result}")
        return result

    monkeypatch.setattr(secretfile, "config_dir", guarded)
    yield


@pytest.fixture
def tmp_path(request: pytest.FixtureRequest) -> Path:
    """Give each test a durable directory below SAMCLOUD_TEST_WORKDIR."""
    root = Path(os.environ["SAMCLOUD_TEST_WORKDIR"])
    root.mkdir(parents=True, exist_ok=True)
    root = Path(os.path.realpath(root))  # expand Windows 8.3 short names (e.g. LONGUS~1)
    prefix = re.sub(r"[^A-Za-z0-9_.-]+", "_", request.node.name)[:64] + "_"
    path = root / f"{prefix}{uuid.uuid4().hex}"
    path.mkdir()
    return path


def use_language(monkeypatch: pytest.MonkeyPatch, language: str) -> None:
    """Switch the UI language of the running test (e.g. ``"de"``) the same way ``_english_ui`` forces English."""
    from samcloud.app import i18n

    monkeypatch.setattr(i18n, "_read_config_language", lambda: language)
    i18n.reload_translations()


@pytest.fixture
def german_ui(_english_ui: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run a test with the German UI (for tests that assert the German wording)."""
    use_language(monkeypatch, "de")


@pytest.fixture(autouse=True)
def _english_ui(monkeypatch: pytest.MonkeyPatch):
    """Run every test with the English UI and never touch the real user preferences file.

    The preferences path points to a per-test location that is only created when a test
    stores a language; config/defaults.yml is bypassed so the config level resolves to "en".
    """
    from samcloud.app import i18n

    base = Path(os.environ.get("SAMCLOUD_TEST_WORKDIR") or tempfile.gettempdir())
    preferences = base / f"i18n_{uuid.uuid4().hex}" / ".samcloud" / "user_preferences.json"
    monkeypatch.setattr(i18n, "PREFERENCES_PATH", preferences)
    monkeypatch.setattr(i18n, "_read_config_language", lambda: "en")
    i18n.reload_translations()
    yield
    i18n.reload_translations()


@pytest.fixture(autouse=True)
def _no_automatic_ai_review(monkeypatch: pytest.MonkeyPatch) -> None:
    """The automatic AI review step of the DXF/IFC jobs (samcloud.dxf.ai_review) never contacts a real AI model in tests;
    tests of the step opt in with ``monkeypatch.delenv("SAMCLOUD_AI_REVIEW_STEP")`` or an explicit ``ai_review=True``."""
    monkeypatch.setenv("SAMCLOUD_AI_REVIEW_STEP", "0")


@pytest.fixture(autouse=True)
def _no_real_splat_trainer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pages never start the test drawing on the graphics card, and nothing reads or writes the result of this computer."""
    from samcloud.splat import trainer

    base = Path(os.environ.get("SAMCLOUD_TEST_WORKDIR") or tempfile.gettempdir())
    monkeypatch.setenv("SAMCLOUD_SPLAT_CHECK", "0")
    monkeypatch.setattr(trainer, "CHECK_FILE", base / f"splat_check_{uuid.uuid4().hex}.json", raising=False)


@pytest.fixture(autouse=True)
def _no_real_claude_account(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pages show the account of the claude program: tests never ask the one of this computer."""
    from samcloud.assistant.providers import claude_code

    monkeypatch.setattr(claude_code, "cli_account", lambda settings=None: {})


@pytest.fixture(autouse=True)
def _no_real_explorer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block unmocked Explorer launches so no test can open a real file-manager window."""
    from samcloud.app import explorer

    def fail_popen(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("Tests must mock samcloud.app.explorer.subprocess.Popen before opening Explorer")

    class _GuardedSubprocess:
        def __init__(self, module: object) -> None:
            self._module = module
            self.Popen = fail_popen

        def __getattr__(self, name: str) -> object:
            return getattr(self._module, name)

    monkeypatch.setattr(explorer, "subprocess", _GuardedSubprocess(explorer.subprocess))


@pytest.fixture(autouse=True)
def _awake_clock_starts_fresh():
    """A test with a fake clock lets the computer "sleep": the next one must not start with that sleep.  Reset before and
    after every test; afterwards the clock may still be the fake one, so the next reset counts."""
    from samcloud.core import awake

    def reset() -> None:
        with awake._LOCK:
            awake._skipped = 0.0
            if awake._last is not None:  # None starts the thread that reads the clock, once per process
                awake._last = time.monotonic()

    reset()
    yield
    reset()


@pytest.fixture(autouse=True)
def _no_page_state_left_behind():
    """A queued or running job on the DXF page of one test keeps the graphics card from the splat runs of the next."""
    yield
    import sys

    export_queue = sys.modules.get("samcloud.app.export_queue")
    if export_queue is not None:
        export_queue._PAGE_STATES.clear()


@pytest.fixture(autouse=True, scope="module")
def _release_gpu_cache_after_module():
    """Hand torch's cached GPU memory back after every test module (the orthophoto tests otherwise keep ~16 GB reserved
    until the whole suite ends, and the GPU is shared with Ollama / real runs). Never imports torch itself."""
    yield
    import sys

    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - best effort
        pass
