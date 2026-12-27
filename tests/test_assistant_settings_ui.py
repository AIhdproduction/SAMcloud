# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""AI assistant settings card on the settings page (NiceGUI user simulation, no network)."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml

from samcloud.app.components import assistant_settings as card
from samcloud.app.pages import settings as settings_page
from samcloud.assistant import credentials as ai_creds
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.providers import ConnectionResult, ModelInfo
from test_apriltag_gui import _element, _page_user, _set

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.fixture(autouse=True)
def _no_setup_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """The setup hint asks the local Ollama server / the claude program: never in these tests unless a test fakes it."""
    monkeypatch.setattr(card, "provider_setup_hint", lambda settings, creds: None)


KEY = "sk-test-DUMMY-0000"


def _settings_route() -> None:
    settings_page.render()


_settings_route.__module__ = "tests.assistant_settings_route"


def _config_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    return tmp_path / "appdata" / "SAMcloud"


def _shown(element: Any) -> bool:
    while element is not None:
        if not element.visible:
            return False
        slot = element.parent_slot
        element = slot.parent if slot is not None else None
    return True


def _hidden(user: Any, marker: str) -> bool:
    """True when no visible element carries ``marker`` (the simulated user only finds visible elements)."""
    return _markers_present(user, marker) == 0


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def _wait_for(predicate: Any, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.05)


class FakeProvider:
    name = "fake"

    def __init__(
        self, models: list[ModelInfo], result: ConnectionResult | None = None
    ) -> None:
        self.models = models
        self.result = result or ConnectionResult(True, "ok", "fine")

    def list_models(self) -> list[ModelInfo]:
        return self.models

    def test_connection(self, model: str | None) -> ConnectionResult:
        return self.result


@pytest.mark.anyio
async def test_card_defaults_to_the_subscription_and_opening_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _config_home(tmp_path, monkeypatch)
    async with _page_user("/settings", _settings_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        assert _element(user, "assistant-settings-card") is not None
        assert (
            _element(user, "assistant-enabled").value is True
        )  # on by default (config/ai_assistant.yaml)
        provider = _element(user, "assistant-provider")
        assert provider.value == "claude_code" and list(provider.options)[0] == "claude_code"
        assert list(provider.options) == [
            "claude_code",
            "ollama",
            "anthropic",
            "openai",
            "openrouter",
            "other",
        ]
        assert (
            provider.options["claude_code"] == "Claude (subscription)"
            and provider.options["anthropic"] == "Claude (API key)"
        )
        assert _hidden(user, "assistant-ollama-url") and _shown(_element(user, "assistant-oauth-token"))
        _set(user, "assistant-provider", "ollama")
        await asyncio.sleep(0.2)
        assert _element(user, "assistant-ollama-url").value == "http://localhost:11434"
        assert _shown(_element(user, "assistant-ollama-url")) and _shown(
            _element(user, "assistant-ollama-hint")
        )
        assert _hidden(user, "assistant-cost-request") and _hidden(
            user, "assistant-cost-day"
        )
        assert _hidden(user, "assistant-api-key")
        # text_only: auto (default) = images for models that see them -> the "text only" switch starts off
        assert _element(user, "assistant-text-only").value is False
    assert not home.exists()


@pytest.mark.anyio
async def test_cloud_provider_shows_key_and_cost_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _config_home(tmp_path, monkeypatch)
    ai_creds.save_ai_credentials({"anthropic_api_key": KEY})
    async with _page_user("/settings", _settings_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        _set(user, "assistant-provider", "anthropic")
        await asyncio.sleep(0.1)
        assert _shown(_element(user, "assistant-cost-request")) and _shown(
            _element(user, "assistant-cost-day")
        )
        assert _element(user, "assistant-cost-request").value == pytest.approx(0.0)
        key_field = _element(user, "assistant-api-key")
        assert (
            _shown(key_field)
            and key_field.props.get("type") == "password"
            and not key_field.value
        )
        status = _element(user, "assistant-key-status").text
        assert "********0000" in status and KEY not in status
        assert _hidden(user, "assistant-ollama-url")
        _set(user, "assistant-provider", "openai")
        await asyncio.sleep(0.1)
        assert "No key stored" in _element(user, "assistant-key-status").text
        assert not _element(user, "assistant-delete-key").enabled
        _set(user, "assistant-provider", "anthropic")
        await asyncio.sleep(0.1)
        assert _element(user, "assistant-delete-key").enabled
        user.find(marker="assistant-delete-key").click()
        await asyncio.sleep(0.1)
        assert "No key stored" in _element(user, "assistant-key-status").text
    assert ai_creds.key_for("anthropic") == ""


@pytest.mark.anyio
async def test_saving_ollama_writes_only_user_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _config_home(tmp_path, monkeypatch)
    defaults_before = _sha(ai_settings.DEFAULTS_PATH)
    async with _page_user("/settings", _settings_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        _set(user, "assistant-provider", "ollama")
        await asyncio.sleep(0.2)
        _set(user, "assistant-enabled", True)
        _set(user, "assistant-ollama-url", "http://192.168.1.20:11434/")
        _set(user, "assistant-model", "local-model:7b")
        user.find(marker="assistant-save").click()
        await asyncio.sleep(0.1)
        assert (
            _markers_present(user, "assistant-privacy-dialog") == 0
        )  # local provider: no privacy dialog
    assert sorted(p.name for p in home.iterdir()) == [
        "ai_credentials.yaml",
        "ai_settings.yaml",
    ]
    saved = yaml.safe_load((home / "ai_settings.yaml").read_text(encoding="utf-8"))
    assert (
        saved["enabled"] is True
        and saved["provider"] == "ollama"
        and saved["model"] == "local-model:7b"
    )
    assert ai_creds.load_ai_credentials()["ollama_url"] == "http://192.168.1.20:11434"
    assert _sha(ai_settings.DEFAULTS_PATH) == defaults_before
    assert ai_settings.is_active(
        ai_settings.load_settings(), ai_creds.load_ai_credentials()
    )


def _markers_present(user: Any, marker: str) -> int:
    try:
        return len(user.find(marker=marker).elements)
    except AssertionError:
        return 0


@pytest.mark.anyio
async def test_cloud_save_needs_privacy_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _config_home(tmp_path, monkeypatch)
    async with _page_user("/settings", _settings_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        _set(user, "assistant-enabled", True)
        _set(user, "assistant-provider", "openrouter")
        _set(user, "assistant-api-key", KEY)
        _set(user, "assistant-model", "vendor/model-a")
        user.find(marker="assistant-save").click()
        await asyncio.sleep(0.1)
        assert _markers_present(user, "assistant-privacy-dialog") == 1
        user.find(marker="assistant-privacy-cancel").click()
        await asyncio.sleep(0.1)
        assert not home.exists()  # cancelled: nothing saved
        assert "Not saved" in _element(user, "assistant-save-status").text

        user.find(marker="assistant-save").click()
        await asyncio.sleep(0.1)
        user.find(marker="assistant-privacy-confirm").click()
        await asyncio.sleep(0.1)
        status = _element(user, "assistant-key-status").text
        assert "********0000" in status and KEY not in status
        assert not _element(user, "assistant-api-key").value
    settings_text = (home / "ai_settings.yaml").read_text(encoding="utf-8")
    assert KEY not in settings_text
    saved = yaml.safe_load(settings_text)
    assert (
        saved["privacy_ack_cloud"] is True
        and saved["provider"] == "openrouter"
        and saved["enabled"] is True
    )
    assert ai_creds.key_for("openrouter") == KEY


@pytest.mark.anyio
async def test_load_models_fills_select_and_forces_text_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _config_home(tmp_path, monkeypatch)
    fake = FakeProvider(
        [
            ModelInfo("vision-model", supports_images=True),
            ModelInfo("text-model", supports_images=False),
        ]
    )
    monkeypatch.setattr(card, "get_provider", lambda name, settings, creds: fake)
    async with _page_user("/settings", _settings_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        _set(user, "assistant-provider", "ollama")
        await asyncio.sleep(0.2)
        user.find(marker="assistant-load-models").click()
        select = _element(user, "assistant-model-select")
        await _wait_for(lambda: "text-model" in select.options)
        assert "models loaded" in _element(user, "assistant-models-status").text
        # best first (model_choices): the model that sees photos is recommended; a chosen model that is not installed stays listed
        assert list(select.options)[:2] == ["vision-model", "text-model"]
        assert select.options["vision-model"].endswith("(recommended)")
        _set(user, "assistant-model-select", "vision-model")
        await asyncio.sleep(0.1)
        _set(user, "assistant-text-only", False)
        _set(user, "assistant-model-select", "text-model")
        await asyncio.sleep(0.1)
        text_only = _element(user, "assistant-text-only")
        assert text_only.value is True and not text_only.enabled
        assert _shown(_element(user, "assistant-text-only-hint"))
        _set(user, "assistant-model-select", "vision-model")
        await asyncio.sleep(0.1)
        assert _element(user, "assistant-text-only").enabled
        assert _hidden(user, "assistant-text-only-hint")


@pytest.mark.anyio
async def test_connection_test_shows_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _config_home(tmp_path, monkeypatch)
    fake = FakeProvider([], ConnectionResult(False, "auth", f"rejected {KEY}"))
    monkeypatch.setattr(card, "get_provider", lambda name, settings, creds: fake)
    async with _page_user("/settings", _settings_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        user.find(marker="assistant-test").click()
        label = _element(user, "assistant-test-result")
        await _wait_for(lambda: label.text.startswith("Wrong key"))
        assert KEY not in label.text
        fake.result = ConnectionResult(False, "unreachable", "down")
        user.find(marker="assistant-test").click()
        await _wait_for(lambda: label.text.startswith("Server not reachable"))


# ------------------------------------------------------------------------------------- automatic AI review / Claude (Abo)


@pytest.mark.anyio
async def test_auto_review_switch_and_limits_are_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _config_home(tmp_path, monkeypatch)
    async with _page_user("/settings", _settings_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        _set(user, "assistant-provider", "ollama")
        await asyncio.sleep(0.2)
        switch = _element(user, "assistant-auto-review")
        assert switch.value is True and _shown(switch)  # on by default
        assert _shown(_element(user, "assistant-auto-review-hint"))
        _set(user, "assistant-auto-review", False)
        _set(user, "assistant-review-turns", 6)
        _set(user, "assistant-review-timeout", 1200)
        _set(user, "assistant-model", "local-model:7b")
        user.find(marker="assistant-save").click()
        await asyncio.sleep(0.1)
    saved = yaml.safe_load((home / "ai_settings.yaml").read_text(encoding="utf-8"))
    assert (
        saved["auto_review"] is False
        and saved["review_max_turns"] == 6
        and saved["review_timeout_s"] == 1200.0
    )
    assert ai_settings.load_settings().auto_review is False


@pytest.mark.anyio
async def test_claude_subscription_has_token_field_instead_of_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _config_home(tmp_path, monkeypatch)
    token = "sk-ant-oat01-DUMMYTOKEN-123456"
    async with _page_user("/settings", _settings_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        _set(user, "assistant-provider", "ollama")
        await asyncio.sleep(0.2)
        assert _hidden(user, "assistant-oauth-token")
        _set(user, "assistant-provider", "claude_code")
        await asyncio.sleep(0.2)
        assert _hidden(user, "assistant-api-key") and _hidden(
            user, "assistant-ollama-url"
        )
        field = _element(user, "assistant-oauth-token")
        assert _shown(field) and field.props.get("type") == "password"
        assert "claude setup-token" in _element(user, "assistant-oauth-hint").text
        assert "No token stored" in _element(user, "assistant-oauth-status").text
        assert not _element(user, "assistant-oauth-clear").enabled
        select = _element(user, "assistant-model-select")
        assert list(select.options)[:6] == [
            "auto-opus",
            "claude-opus-5-6",
            "claude-opus-5-5",
            "claude-sonnet-5-6",
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
        ]
        assert (
            select.options["auto-opus"] == "Automatic – newest Opus (claude-opus-5-6)"
            and select.value == "auto-opus"
        )
        _set(user, "assistant-oauth-token", token)
        user.find(marker="assistant-oauth-save").click()
        await asyncio.sleep(0.1)
        assert _element(user, "assistant-oauth-status").text == "Token saved"
        assert not _element(user, "assistant-oauth-token").value
        for element in user.find(
            marker="assistant-settings-card"
        ).elements:  # the token is never displayed
            assert token not in str(getattr(element, "text", "")) and token not in str(
                getattr(element, "value", "")
            )
        assert ai_creds.has_claude_oauth_token()
        assert _element(user, "assistant-oauth-clear").enabled
        user.find(marker="assistant-oauth-clear").click()
        await asyncio.sleep(0.1)
        assert "No token stored" in _element(user, "assistant-oauth-status").text
    assert not ai_creds.has_claude_oauth_token()


@pytest.mark.anyio
async def test_token_field_hidden_without_credential_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _config_home(tmp_path, monkeypatch)
    monkeypatch.setattr(card, "oauth_helpers", lambda: None)
    async with _page_user("/settings", _settings_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        _set(user, "assistant-provider", "claude_code")
        await asyncio.sleep(0.1)
        assert _hidden(user, "assistant-oauth-token") and _shown(
            _element(user, "assistant-claude-code-hint")
        )


@pytest.mark.anyio
async def test_vision_hint_and_use_recommended_button(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _config_home(tmp_path, monkeypatch)
    home.mkdir(
        parents=True, exist_ok=True
    )  # the user chose qwen3.5:27b (the repository default is another model)
    (home / "ai_settings.yaml").write_text(
        yaml.safe_dump({"enabled": True, "provider": "ollama", "model": "qwen3.5:27b"}),
        encoding="utf-8",
    )
    fake = FakeProvider(
        [
            ModelInfo("qwen3.5:27b", supports_images=True),
            ModelInfo("small:7b", supports_images=False),
        ]
    )
    monkeypatch.setattr(card, "get_provider", lambda name, settings, creds: fake)
    monkeypatch.setattr(
        card,
        "choice_options",
        lambda *_a, **_k: (
            {"qwen3.5:27b": "qwen3.5:27b (recommended)", "small:7b": "small:7b"},
            "qwen3.5:27b",
            {"qwen3.5:27b": True, "small:7b": False},
        ),
    )
    async with _page_user("/settings", _settings_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        user.find(marker="assistant-load-models").click()
        select = _element(user, "assistant-model-select")
        await _wait_for(lambda: len(select.options) == 2)
        assert (
            list(select.options) == ["qwen3.5:27b", "small:7b"]
            and select.value == "qwen3.5:27b"
        )
        assert _hidden(user, "assistant-vision-hint")
        _set(user, "assistant-model-select", "small:7b")
        await asyncio.sleep(0.1)
        hint = _element(user, "assistant-vision-hint")
        assert (
            _shown(hint)
            and "cannot look at photos" in hint.text
            and "qwen3.5:27b" in hint.text
        )
        user.find(marker="assistant-use-recommended").click()
        await asyncio.sleep(0.1)
        assert select.value == "qwen3.5:27b" and _hidden(user, "assistant-vision-hint")


@pytest.mark.anyio
async def test_setup_hint_box_shows_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _config_home(tmp_path, monkeypatch)
    monkeypatch.setattr(
        card,
        "provider_setup_hint",
        lambda settings, creds: "Model missing: `ollama pull qwen3.5:27b`"
        if settings.provider == "ollama"
        else None,
    )
    async with _page_user("/settings", _settings_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        _set(user, "assistant-provider", "ollama")
        await asyncio.sleep(0.2)
        await _wait_for(
            lambda: _markers_present(user, "assistant-setup-hint") == 1
        )  # hidden until the check says so
        label = _element(user, "assistant-setup-hint")
        assert "ollama pull qwen3.5:27b" in label.text and _shown(label)
        _set(user, "assistant-provider", "claude_code")
        await _wait_for(lambda: _hidden(user, "assistant-setup-hint"))


@pytest.mark.anyio
async def test_time_per_object_is_shown_and_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _config_home(tmp_path, monkeypatch)
    async with _page_user("/settings", _settings_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        _set(user, "assistant-provider", "ollama")
        await asyncio.sleep(0.2)
        field = _element(user, "assistant-review-per-object")
        assert _shown(field) and field.value == 0  # 0 = the provider default
        assert (
            "number of objects"
            in _element(user, "assistant-review-per-object-hint").text
        )
        assert "optional" in _element(user, "assistant-review-timeout").props.get(
            "label", ""
        )
        _set(user, "assistant-review-per-object", 90)
        _set(user, "assistant-model", "local-model:7b")
        user.find(marker="assistant-save").click()
        await asyncio.sleep(0.1)
    saved = yaml.safe_load((home / "ai_settings.yaml").read_text(encoding="utf-8"))
    assert (
        saved["review_seconds_per_object"] == 90.0 and saved["review_timeout_s"] == 0.0
    )


@pytest.mark.anyio
async def test_vision_note_and_blind_models_for_every_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _config_home(tmp_path, monkeypatch)
    ai_creds.save_ai_credentials({"openai_api_key": KEY})
    fake = FakeProvider(
        [
            ModelInfo("gpt-5.5", supports_images=True),
            ModelInfo("o-text", supports_images=False),
        ]
    )
    monkeypatch.setattr(card, "get_provider", lambda name, settings, creds: fake)
    async with _page_user("/settings", _settings_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        note = _element(user, "assistant-vision-note")
        assert "look at images" in note.text and "point cloud only" in note.text
        for provider in ("openai", "openrouter"):
            _set(user, "assistant-provider", provider)
            await asyncio.sleep(0.1)
            assert _shown(_element(user, "assistant-vision-note"))
            user.find(marker="assistant-load-models").click()
            select = _element(user, "assistant-model-select")
            await _wait_for(lambda: "o-text" in select.options)
            assert select.options["o-text"].endswith(
                "images: no (no image understanding)"
            )
            assert (
                "images: no" not in select.options["gpt-5.5"]
                and "(no images)" not in select.options["o-text"]
            )  # once
            _set(user, "assistant-model-select", "o-text")
            await asyncio.sleep(0.1)
            hint = _element(user, "assistant-vision-hint")
            assert _shown(hint) and "cannot look at photos" in hint.text
            user.find(marker="assistant-use-recommended").click()
            await asyncio.sleep(0.1)
            assert select.value == "gpt-5.5" and _hidden(user, "assistant-vision-hint")


@pytest.mark.anyio
async def test_text_only_switch_saves_and_removes_the_user_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Images are the default; only a deliberate "text only" is stored (with the marker), switching it off saves auto."""
    home = _config_home(tmp_path, monkeypatch)
    home.mkdir(parents=True, exist_ok=True)
    # an old file: the previous card wrote text_only: true as its default (no marker) -> loads as auto, switch off
    (home / "ai_settings.yaml").write_text("provider: ollama\nmodel: local-model:7b\ntext_only: true\n", encoding="utf-8")
    async with _page_user("/settings", _settings_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        assert _element(user, "assistant-text-only").value is False
        _set(user, "assistant-text-only", True)
        user.find(marker="assistant-save").click()
        await asyncio.sleep(0.1)
    saved = yaml.safe_load((home / "ai_settings.yaml").read_text(encoding="utf-8"))
    assert saved["text_only"] is True and saved["text_only_set_by_user"] is True
    assert ai_settings.load_settings().text_only is True
    async with _page_user("/settings", _settings_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        assert _element(user, "assistant-text-only").value is True
        _set(user, "assistant-text-only", False)
        user.find(marker="assistant-save").click()
        await asyncio.sleep(0.1)
    saved = yaml.safe_load((home / "ai_settings.yaml").read_text(encoding="utf-8"))
    assert saved["text_only"] == "auto" and "text_only_set_by_user" not in saved
    assert ai_settings.load_settings().text_only is False


@pytest.mark.anyio
async def test_blind_then_vision_model_does_not_save_text_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A blind model forces "text only" on; switching to a vision model restores the user's choice (off), so saving
    writes text_only: auto without the marker."""
    home = _config_home(tmp_path, monkeypatch)
    fake = FakeProvider(
        [
            ModelInfo("vision-model", supports_images=True),
            ModelInfo("text-model", supports_images=False),
        ]
    )
    monkeypatch.setattr(card, "get_provider", lambda name, settings, creds: fake)
    async with _page_user("/settings", _settings_route, None, monkeypatch) as user:
        await asyncio.sleep(0.3)
        _set(user, "assistant-provider", "ollama")
        await asyncio.sleep(0.2)
        user.find(marker="assistant-load-models").click()
        select = _element(user, "assistant-model-select")
        await _wait_for(lambda: "text-model" in select.options)
        _set(user, "assistant-model-select", "text-model")
        await asyncio.sleep(0.1)
        text_only = _element(user, "assistant-text-only")
        assert text_only.value is True and not text_only.enabled  # forced by the blind model
        _set(user, "assistant-model-select", "vision-model")
        await asyncio.sleep(0.1)
        text_only = _element(user, "assistant-text-only")
        assert text_only.enabled and text_only.value is False  # back to the user's choice
        user.find(marker="assistant-save").click()
        await asyncio.sleep(0.1)
    saved = yaml.safe_load((home / "ai_settings.yaml").read_text(encoding="utf-8"))
    assert saved["model"] == "vision-model"
    assert saved["text_only"] == "auto" and "text_only_set_by_user" not in saved


@pytest.mark.anyio
async def test_other_settings_save_local_endpoint_without_key(tmp_path, monkeypatch):
    home = _config_home(tmp_path, monkeypatch)
    async with _page_user("/settings", _settings_route, None, monkeypatch) as user:
        _set(user, "assistant-provider", "other")
        _set(user, "other-base-url", "http://127.0.0.1")
        _set(user, "other-api-kind", "anthropic")
        _set(user, "other-context-window", 64000)
        _set(user, "assistant-model", "local-vision")
        user.find(marker="assistant-save").click()
        await _wait_for(lambda: (home / "ai_settings.yaml").is_file())
    saved = ai_settings.load_settings()
    assert (saved.provider, saved.model, saved.other_model) == ("other", "local-vision", "local-vision")
    assert (saved.other_base_url, saved.other_api_kind, saved.other_context_window) == (
        "http://127.0.0.1", "anthropic", 64000)
    assert not (home / "ai_credentials.yaml").exists()


def test_fixed_model_switch_and_unknown_cost_warning(tmp_path, monkeypatch) -> None:
    from nicegui import Client, ui

    _config_home(tmp_path, monkeypatch)
    settings = ai_settings.AssistantSettings(provider="anthropic", model="claude-sonnet-5-5")
    ai_settings.save_settings(settings)
    ai_settings.newest_opus("anthropic", [ModelInfo("claude-opus-6", created=123)])
    with Client(ui.page("/_assistant_settings")).content as form:
        card.render_assistant_settings_card()

    def element(marker):
        return next(item for item in form.descendants() if marker in item._markers)

    select = element("assistant-model-select")
    button = element("switch-auto-opus")
    warning = element("claude-model-warning")
    assert select.value == settings.model and _shown(button) and not _shown(warning)
    listener = next(item for item in button._event_listeners.values() if item.type == "click")
    listener.handler(None)
    assert select.value == ai_settings.AUTO_OPUS and not _shown(button)
    assert "claude-opus-6" in select.options[select.value]
    assert _shown(warning) and "cost limit does not apply" in warning.text
    assert element("assistant-price").text == "Price unknown"
    assert ai_settings.load_settings().model == settings.model


def test_no_cli_warning_while_the_newest_opus_is_used(tmp_path, monkeypatch) -> None:
    """The CLI bundled with the SDK names an older Opus; the runs use the shipped newest one all the same."""
    from types import SimpleNamespace

    from nicegui import Client, ui

    _config_home(tmp_path, monkeypatch)
    models = [ModelInfo(model_id) for model_id, _label in ai_settings.CLAUDE_MODELS]  # no alias found
    monkeypatch.setattr(card, "get_provider", lambda *_: SimpleNamespace(list_models=lambda: models))

    async def direct(call):
        return call()

    monkeypatch.setattr(card.run, "io_bound", direct)
    settings = ai_settings.AssistantSettings(provider="claude_code", model=ai_settings.AUTO_OPUS)
    refreshed = []
    with Client(ui.page("/_claude_controls")).content as form:
        provider = ui.select(["claude_code"], value="claude_code")
        select = ui.select([ai_settings.AUTO_OPUS], value=ai_settings.AUTO_OPUS)
        card.claude_controls(provider, select, ui.input(), settings, dict, lambda: refreshed.append(True))
    warning = next(item for item in form.descendants() if "claude-model-warning" in item._markers)
    discover = next(item.handler for item in select._event_listeners.values()
                    if getattr(item.handler, "__name__", "") == "discover")
    asyncio.run(discover())
    assert refreshed and ai_settings.CLAUDE_MODELS[0][0] in select.options[ai_settings.AUTO_OPUS]
    assert not _shown(warning) and warning.text == ""
