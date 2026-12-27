# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Claude subscription provider (claude-agent-sdk) with a fake SDK: options (no built-in tools, no settings, no
prompts), token via the subprocess env, API keys blanked, tool calls through our handler, usage / cost, error mapping,
the token helpers of the credentials and the agentic path of run_turn.  No network, no CLI."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import pytest

from samcloud.assistant import credentials as ai_creds
from samcloud.assistant import settings as ai_settings
from samcloud.assistant.providers import claude_code
from samcloud.assistant.providers.base import AuthError, ProviderError, ProviderTimeout, ToolCall, ToolSpec, Usage, get_provider

TOKEN = "sk-ant-oat01-FAKE-TOKEN-0123456789"


@pytest.fixture(autouse=True)
def _private_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


# ------------------------------------------------------------------------------------------------------- fake SDK

class TextBlock:
    def __init__(self, text: str) -> None:
        self.text = text


class AssistantMessage:
    def __init__(self, text: str) -> None:
        self.content = [TextBlock(text)]


class ResultMessage:
    def __init__(self, *, result: str = "", usage: dict | None = None, cost: float | None = None, is_error: bool = False,
                 subtype: str = "success", status: int | None = None, turns: int = 2) -> None:
        self.result, self.usage, self.total_cost_usd = result, usage, cost
        self.is_error, self.subtype, self.api_error_status = is_error, subtype, status
        self.num_turns, self.session_id, self.errors = turns, "sess-1", None


def fake_sdk(script: list[dict[str, Any]], record: dict[str, Any]) -> types.SimpleNamespace:
    """A minimal claude_agent_sdk: each query plays one script entry (tool calls, then text + result)."""

    class ClaudeAgentOptions:
        def __init__(self, **kwargs: Any) -> None:
            record["options"] = kwargs
            self.kwargs = kwargs

    class SdkMcpTool:
        def __init__(self, name: str, description: str, input_schema: dict, handler: Any) -> None:
            self.name, self.description, self.input_schema, self.handler = name, description, input_schema, handler

    def create_sdk_mcp_server(name: str, tools: list[SdkMcpTool]) -> dict:
        record["server"] = name
        record["tools"] = {tool.name: tool for tool in tools}
        return {"name": name}

    class ClaudeSDKClient:
        def __init__(self, options: ClaudeAgentOptions) -> None:
            self.options = options
            self.pending: list[Any] = []

        async def __aenter__(self) -> "ClaudeSDKClient":
            return self

        async def __aexit__(self, *exc: Any) -> None:
            record["closed"] = True

        async def query(self, prompt: str) -> None:
            record.setdefault("prompts", []).append(prompt)
            step = script.pop(0)
            for name, arguments in step.get("tools", []):
                outcome = await record["tools"][name].handler(arguments)
                record.setdefault("tool_results", []).append(outcome)
            if step.get("raise"):
                raise step["raise"]
            self.pending = [AssistantMessage(step.get("text", "")), step["result"]]

        async def receive_response(self):
            for item in self.pending:
                yield item

    return types.SimpleNamespace(ClaudeAgentOptions=ClaudeAgentOptions, SdkMcpTool=SdkMcpTool,
                                 create_sdk_mcp_server=create_sdk_mcp_server, ClaudeSDKClient=ClaudeSDKClient)


def _provider(monkeypatch: pytest.MonkeyPatch, script: list[dict[str, Any]], token: str = TOKEN) -> tuple[Any, dict]:
    record: dict[str, Any] = {}
    sdk = fake_sdk(script, record)
    monkeypatch.setattr(claude_code.ClaudeCodeProvider, "_sdk", staticmethod(lambda: sdk))
    return claude_code.ClaudeCodeProvider(oauth_token=token), record


SPEC = ToolSpec("element_fit", "Accuracy", {"type": "object", "properties": {"element_id": {"type": "string"}}})


# ----------------------------------------------------------------------------------------------------------- tests

def test_options_isolate_the_cli_and_pass_the_token_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-DUMMY-KEY-should-not-leak")
    provider, record = _provider(monkeypatch, [{"text": "OK", "result": ResultMessage(result="OK", usage={"input_tokens": 3,
                                                                                                         "output_tokens": 1})}])
    run = provider.run_agent("system rules", "question", [SPEC], lambda call: ("{}", False), model="claude-sonnet-5-5",
                             timeout=30)
    options = record["options"]
    assert options["tools"] == [] and options["permission_mode"] == "dontAsk" and options["setting_sources"] == []
    assert options["system_prompt"] == "system rules" and options["model"] == "claude-sonnet-5-5"
    assert options["allowed_tools"] == ["mcp__samcloud__element_fit"] and options["strict_mcp_config"] is True
    env = options["env"]
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == TOKEN
    assert env["ANTHROPIC_API_KEY"] == "" and env["ANTHROPIC_AUTH_TOKEN"] == ""  # billing never switches to the API
    assert "sk-ant-api03" not in json.dumps({k: v for k, v in options.items() if k != "stderr"}, default=str)
    import os

    assert os.environ["ANTHROPIC_API_KEY"].startswith("sk-ant-api03")  # the process env itself is untouched
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in os.environ
    assert run.text == "OK" and record["closed"]


@pytest.mark.parametrize(("model", "own", "expected"), [
    ("claude-opus-5-6", None, "128000"),  # unknown to the bundled CLI, which would send 32000
    ("claude-sonnet-5-6", None, "128000"),
    ("claude-opus-5-5-20260101", None, "128000"),
    ("claude-opus-6-1", None, "128000"),  # a newer Opus inherits the limit of the newest shipped one
    ("some-other-model", None, None),  # no documented limit: the CLI decides
    ("claude-opus-5-6", "", "128000"),
    ("claude-opus-5-6", "64000", None),  # set by the user: inherited from the process, never overridden
])
def test_the_cli_gets_the_output_limit_of_the_model(monkeypatch, model, own, expected) -> None:
    if own is None:
        monkeypatch.delenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS", raising=False)
    else:
        monkeypatch.setenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS", own)
    provider, record = _provider(monkeypatch, [{"text": "OK", "result": ResultMessage(result="OK")}])
    provider.run_agent("s", "q", [], None, model=model, timeout=30)
    assert record["options"]["env"].get("CLAUDE_CODE_MAX_OUTPUT_TOKENS") == expected


def test_without_token_the_cli_login_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    provider, record = _provider(monkeypatch, [{"text": "OK", "result": ResultMessage(result="OK")}], token="")
    provider.run_agent("s", "q", [], None, model="claude-opus-5-5", timeout=30)
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in record["options"]["env"]
    assert record["options"]["env"]["ANTHROPIC_API_KEY"] == ""
    assert provider.auth_kind == "cli_login" and provider.auth_label == "claude-Login"


def test_tool_calls_go_through_the_handler_and_usage_is_summed(monkeypatch: pytest.MonkeyPatch) -> None:
    script = [
        {"tools": [("element_fit", {"element_id": "W001"})], "text": "first",
         "result": ResultMessage(result="first", usage={"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 100,
                                                        "cache_creation_input_tokens": 20}, cost=0.010)},
        {"text": "fixed", "result": ResultMessage(result="fixed", usage={"input_tokens": 4, "output_tokens": 2,
                                                                         "cache_read_input_tokens": 50}, cost=0.015)},
    ]
    provider, record = _provider(monkeypatch, script)
    seen: list[ToolCall] = []

    def handler(call: ToolCall) -> tuple[Any, bool]:
        seen.append(call)
        return (json.dumps({"rms_m": 0.02}), [b"\xff\xd8jpeg"]), False

    followups: list[str] = []

    def followup(text: str) -> str | None:
        followups.append(text)
        return "QA: please fix" if len(followups) == 1 else None

    run = provider.run_agent("s", "q", [SPEC], handler, model="claude-sonnet-5-5", timeout=30, followup=followup)
    assert [call.name for call in seen] == ["element_fit"] and seen[0].arguments == {"element_id": "W001"}
    blocks = record["tool_results"][0]["content"]
    assert blocks[0]["type"] == "text" and blocks[1]["type"] == "image" and blocks[1]["mimeType"] == "image/jpeg"
    assert record["prompts"] == ["q", "QA: please fix"] and followups == ["first", "fixed"]
    assert run.usage.input_tokens == 14 and run.usage.output_tokens == 7
    assert run.usage.cache_read_tokens == 150 and run.usage.cache_write_tokens == 20
    assert run.usage.cost_usd == pytest.approx(0.015)  # total_cost_usd is cumulative in a session
    assert run.num_turns == 4 and run.tool_calls == 1 and run.text == "fixed"


def test_errors_map_to_provider_errors_and_never_show_the_token(monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _record = _provider(monkeypatch, [{"result": ResultMessage(result=f"Invalid token {TOKEN}", is_error=True,
                                                                         status=401)}])
    with pytest.raises(AuthError) as caught:
        provider.run_agent("s", "q", [], None, model="claude-opus-5-5", timeout=30)
    assert TOKEN not in str(caught.value)
    assert TOKEN not in repr(provider)


def test_session_timeout_becomes_provider_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    provider, _record = _provider(monkeypatch, [{"result": ResultMessage(result="x")}])

    async def slow(*_args: Any, **_kwargs: Any) -> Any:
        await asyncio.sleep(5)

    monkeypatch.setattr(provider, "_session", lambda *a, **k: asyncio.wait_for(slow(), timeout=0.2))
    with pytest.raises(ProviderTimeout):
        provider.run_agent("s", "q", [], None, model="claude-opus-5-5", timeout=0.2)


def test_text_chat_without_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.assistant.providers.base import ChatMessage

    provider, record = _provider(monkeypatch, [{"text": "Hallo", "result": ResultMessage(result="Hallo", usage={
        "input_tokens": 2, "output_tokens": 1})}])
    response = provider.chat([ChatMessage("system", "rules"), ChatMessage("user", "Hi")], [], model="claude-opus-5-5",
                             max_tokens=100, timeout=30)
    assert response.message.content == "Hallo" and response.usage.output_tokens == 1
    assert record["options"]["system_prompt"] == "rules" and record["options"]["max_turns"] == 1


def test_token_helpers_store_mask_and_redact(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    assert ai_creds.has_claude_oauth_token() is False
    assert ai_creds.set_claude_oauth_token("  " + TOKEN + "\n") is True
    assert ai_creds.has_claude_oauth_token() is True and ai_creds.claude_oauth_token() == TOKEN
    masked = ai_creds.masked_ai_credentials()["claude_oauth_token"]
    assert masked and TOKEN not in masked
    assert TOKEN not in caplog.text
    assert ai_creds.redact(f"token {TOKEN} CLAUDE_CODE_OAUTH_TOKEN=abcdef123456") == "token *** CLAUDE_CODE_OAUTH_TOKEN=***"
    assert ai_creds.set_claude_oauth_token("   ") is False
    assert ai_creds.clear_claude_oauth_token() is True and ai_creds.has_claude_oauth_token() is False
    assert ai_creds.KEY_FIELDS["claude_code"] == "claude_oauth_token"


def test_ready_check_and_get_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = ai_settings.AssistantSettings(provider="claude_code", model="claude-opus-5-5")
    monkeypatch.setattr(claude_code, "sdk_available", lambda: True)
    monkeypatch.setattr(claude_code, "find_cli", lambda path=None: "C:/x/claude.exe")
    assert claude_code.claude_code_ready(settings, {}) == (True, "cli_login")
    assert claude_code.claude_code_ready(settings, {"claude_oauth_token": TOKEN}) == (True, "token")
    assert ai_settings.is_configured(settings, {}) is True
    monkeypatch.setattr(claude_code, "find_cli", lambda path=None: None)
    assert claude_code.claude_code_ready(settings, {}) == (False, "")
    monkeypatch.setattr(claude_code, "sdk_available", lambda: False)
    assert ai_settings.is_configured(settings, {"claude_oauth_token": TOKEN}) is False
    provider = get_provider("claude_code", settings, {"claude_oauth_token": TOKEN})
    assert isinstance(provider, claude_code.ClaudeCodeProvider) and provider.agentic and provider.auth_kind == "token"
    assert [info.id for info in provider.list_models()] == [
        "claude-opus-5-6", "claude-opus-5-5", "claude-sonnet-5-6", "claude-sonnet-5-5", "claude-haiku-5-5"]
    assert provider.model_info("claude-opus-5-5").supports_tools and provider.model_info("claude-opus-5-5").supports_images


def test_connection_test_reports_the_auth_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _record = _provider(monkeypatch, [{"text": "OK", "result": ResultMessage(result="OK")}])
    monkeypatch.setattr(claude_code, "sdk_available", lambda: True)
    monkeypatch.setattr(claude_code, "find_cli", lambda path=None: "C:/x/claude.exe")
    result = provider.test_connection("claude-haiku-5-5")
    assert result.ok and "Abo-Token" in result.message and TOKEN not in result.message


def test_run_turn_with_the_agentic_provider_applies_qa_and_counts_usage(tmp_path: Path) -> None:
    from assistant_synthetic import LEVEL_ID, make_project
    from samcloud.assistant.agent import run_turn
    from samcloud.assistant.domains.indoor import IndoorDomain

    project = make_project(tmp_path, with_cloud=False)

    class Agentic:
        name = "claude_code"
        agentic = True

        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def model_info(self, model: str) -> Any:
            from samcloud.assistant.providers.base import ModelInfo

            return ModelInfo(model, True, True, context_length=200000)

        def run_agent(self, system, prompt, tools, handler, *, model, max_tokens, timeout, max_turns, followup):
            self.calls.append({"system": system, "tools": [spec.name for spec in tools], "timeout": timeout})
            content, error = handler(ToolCall("t1", "rename_room", {"target": "R001", "name": "Küche"}))
            assert not error
            assert followup("done") is None  # QA passes
            return claude_code.AgentRun(text="Raum R001 heisst Küche.", usage=Usage(5, 3, 40, 10, cost_usd=0.02), num_turns=2)

    settings = ai_settings.AssistantSettings(provider="claude_code", model="claude-sonnet-5-5", full_control=True)
    provider = Agentic()
    result = run_turn(project=project, level_id=LEVEL_ID, prompt="Raum umbenennen", selection=[], settings=settings,
                      creds={}, provider=provider, domain=IndoorDomain(project, LEVEL_ID), tier="full",
                      system_extra="EXTRA RULES")
    assert result.error is None and result.summary and result.qa is not None and result.qa.ok
    assert "EXTRA RULES" in provider.calls[0]["system"] and "element_fit" in provider.calls[0]["tools"]
    assert result.usage.cache_read_tokens == 40 and result.cost_usd == pytest.approx(0.02) and result.model_turns == 2
    assert not (project / "products" / "assistant" / "cost_ledger.json").exists()  # subscription: no ledger


# --------------------------------------------------------------------------------------------- long system prompts

WINDOWS_COMMAND_LINE_LIMIT = 32767


def test_long_system_prompt_goes_to_the_cli_as_a_file(monkeypatch: pytest.MonkeyPatch) -> None:
    provider, record = _provider(monkeypatch, [{"text": "OK", "result": ResultMessage(result="OK")}])
    long_prompt = "Prüfe die Wand W001. " * 2000  # ~42000 characters, as non-ASCII as the German review prompt
    seen: dict[str, Any] = {}

    original = claude_code.ClaudeCodeProvider._options

    def spy(self: Any, sdk: Any, **kwargs: Any) -> Any:
        system = kwargs["system"]
        seen["system"] = system
        seen["text"] = Path(system["path"]).read_text(encoding="utf-8") if isinstance(system, dict) else None
        return original(self, sdk, **kwargs)

    monkeypatch.setattr(claude_code.ClaudeCodeProvider, "_options", spy)
    provider.run_agent(long_prompt, "q", [], None, model="claude-opus-5-5", timeout=30)
    assert seen["system"]["type"] == "file" and seen["text"] == long_prompt
    assert record["options"]["system_prompt"] == seen["system"]
    assert not Path(seen["system"]["path"]).exists()  # removed after the session


def test_cli_command_line_of_a_large_review_stays_under_the_windows_limit(tmp_path: Path) -> None:
    if not claude_code.sdk_available():
        pytest.skip("claude-agent-sdk not installed")
    import claude_agent_sdk
    from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport

    long_prompt = "ä" * 40000  # an indoor review prompt with its full goal block is ~30000 characters
    tools = [ToolSpec(f"review_tool_{index:02d}_with_a_long_name", "d", {"type": "object"}) for index in range(90)]
    server = claude_agent_sdk.create_sdk_mcp_server("samcloud", tools=[])
    path = claude_code._write_prompt_file(long_prompt)
    try:
        provider = claude_code.ClaudeCodeProvider(oauth_token=TOKEN, cli_path=str(tmp_path / "claude.exe"))
        options = provider._options(claude_agent_sdk, system={"type": "file", "path": path}, model="claude-opus-5-5",
                                    max_turns=150, servers={"samcloud": server},
                                    allowed=[f"mcp__samcloud__{spec.name}" for spec in tools], effort="xhigh")
        command = SubprocessCLITransport(prompt="", options=options)._build_command()
    finally:
        Path(path).unlink(missing_ok=True)
    assert "--system-prompt-file" in command and "--system-prompt" not in command
    assert len(" ".join(command)) < WINDOWS_COMMAND_LINE_LIMIT // 2


def test_cli_start_failure_with_an_existing_cli_is_not_reported_as_missing(tmp_path: Path) -> None:
    class CLINotFoundError(Exception):  # the SDK's name for any FileNotFoundError at the process start
        pass

    exe = tmp_path / "claude.exe"
    exe.write_bytes(b"")
    started = claude_code._map_exception(CLINotFoundError("x"), 30.0, (), str(exe))
    missing = claude_code._map_exception(CLINotFoundError("x"), 30.0, (), str(tmp_path / "gone.exe"))
    assert any(text in str(started) for text in claude_code._TEXTS["start_failed"].values())
    assert any(text in str(missing) for text in claude_code._TEXTS["no_cli"].values())


def test_prompt_file_is_removed_when_the_session_or_the_options_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    long_prompt = "x" * (claude_code.SYSTEM_PROMPT_FILE_CHARS + 1)
    paths: list[str] = []
    original = claude_code._write_prompt_file

    def spy(text: str) -> str:
        paths.append(original(text))
        return paths[-1]

    monkeypatch.setattr(claude_code, "_write_prompt_file", spy)
    # the session raises while it runs
    provider, _record = _provider(monkeypatch, [{"raise": RuntimeError("transport down")}])
    with pytest.raises(ProviderError):
        provider.run_agent(long_prompt, "q", [], None, model="claude-opus-5-5", timeout=30)
    # the options cannot be built
    provider, _record = _provider(monkeypatch, [])
    monkeypatch.setattr(claude_code.ClaudeCodeProvider, "_options",
                        lambda self, sdk, **kwargs: (_ for _ in ()).throw(ValueError("bad options")))
    with pytest.raises(ProviderError):
        provider.run_agent(long_prompt, "q", [], None, model="claude-opus-5-5", timeout=30)
    assert len(paths) == 2 and not any(Path(path).exists() for path in paths)


def test_question_images_go_as_one_user_message(monkeypatch: pytest.MonkeyPatch) -> None:
    provider, record = _provider(monkeypatch, [{"text": "OK", "result": ResultMessage(result="OK")}] * 2)
    provider.run_agent("s", "q", [], None, model="claude-opus-5-5", timeout=30)
    assert record["prompts"] == ["q"]  # without images the prompt stays a plain string
    provider.run_agent("s", "q", [], None, model="claude-opus-5-5", timeout=30, images=[b"\xff\xd8\xff-jpeg"])

    async def read(stream: Any) -> list[Any]:
        return [message async for message in stream]

    import asyncio

    (message,) = asyncio.run(read(record["prompts"][1]))
    text, image = message["message"]["content"]
    assert message["type"] == "user" and text == {"type": "text", "text": "q"}
    assert image["source"] == {"type": "base64", "media_type": "image/jpeg", "data": "/9j/LWpwZWc="}


def test_cli_alias_is_resolved_without_a_prompt_and_a_stale_cli_changes_nothing(monkeypatch, caplog) -> None:
    provider, record = _provider(monkeypatch, [])
    monkeypatch.setattr(claude_code, "sdk_available", lambda: True)
    monkeypatch.setattr(claude_code, "find_cli", lambda path: "fake-cli")
    alias = {"value": "opus", "resolvedModel": "claude-opus-6-1"}

    async def server_info(self):
        return {"models": [{"value": "default"}, alias]}

    monkeypatch.setattr(provider._sdk().ClaudeSDKClient, "get_server_info", server_info, raising=False)
    models = provider.list_models()
    assert record["options"]["model"] == "opus" and "prompts" not in record
    assert record["closed"] and ai_settings.newest_opus("claude_code", models) == "claude-opus-6-1"
    alias["resolvedModel"] = "claude-opus-5-5"
    assert ai_settings.newest_opus("claude_code", provider.list_models()) == "claude-opus-6-1"
    alias.pop("resolvedModel")
    assert ai_settings.newest_opus("claude_code", provider.list_models()) == "claude-opus-6-1"
    assert not [entry for entry in caplog.records if entry.levelname == "WARNING"]


@pytest.mark.parametrize(("rows", "expected"), [
    ([("opus", "claude-opus-6[1m]")], "claude-opus-6"),
    ([("opus[1m]", "claude-opus-6[1m]")], "claude-opus-6"),
    ([("default", "claude-opus-6")], "claude-opus-6"),
    ([("default", "claude-opus-7"), ("opus[1m]", "claude-opus-7"), ("opus", "claude-opus-6")], "claude-opus-6"),
    ([("opus", "claude-sonnet-6"), ("default", "claude-opus-6")], "claude-opus-6"),
    ([("opus", "claude-sonnet-6"), ("opus[1m]", "claude-haiku-6[1m]"), ("default", "claude-sonnet-6")], None),
])
def test_cli_opus_alias_variants(monkeypatch, rows, expected) -> None:
    provider, _ = _provider(monkeypatch, [])
    monkeypatch.setattr(claude_code, "sdk_available", lambda: True)
    monkeypatch.setattr(claude_code, "find_cli", lambda path: "fake-cli")

    async def server_info(self):
        return {"models": [{"value": alias, "resolvedModel": model} for alias, model in rows]}

    monkeypatch.setattr(provider._sdk().ClaudeSDKClient, "get_server_info", server_info, raising=False)
    models = provider.list_models()
    assert [model.id for model in models if model.alias == "opus"] == ([expected] if expected else [])


@pytest.mark.parametrize(("own", "installed", "expected"), [
    ("claude-opus-5-5", "claude-opus-6-1", "claude-opus-6-1"),  # the CLI bundled with the SDK is behind
    ("claude-opus-6-1", "claude-opus-5-5", "claude-opus-6-1"),
    ("claude-opus-6-1", None, "claude-opus-6-1"),  # the installed CLI does not start
    ("claude-opus-5-5", "claude-opus-5-5", "claude-opus-5-6"),  # both behind: the shipped newest model
])
def test_newest_opus_of_the_bundled_and_the_installed_cli(monkeypatch, own, installed, expected) -> None:
    provider, record = _provider(monkeypatch, [])
    monkeypatch.setattr(claude_code, "sdk_available", lambda: True)
    monkeypatch.setattr(claude_code, "find_cli", lambda path=None: "bundled")
    monkeypatch.setattr(claude_code, "_installed_cli", lambda: "installed")

    async def alias(cli=None):
        if cli and installed is None:
            raise OSError("broken CLI")
        return installed if cli else own

    monkeypatch.setattr(provider, "_opus_alias", alias)
    models = provider.list_models()
    assert ai_settings.newest_opus("claude_code", models) == expected
    assert "prompts" not in record


def test_an_explicit_cli_path_is_the_only_one_asked(monkeypatch) -> None:
    provider, _record = _provider(monkeypatch, [])
    provider.cli_path = "mine"
    monkeypatch.setattr(claude_code, "sdk_available", lambda: True)
    monkeypatch.setattr(claude_code, "find_cli", lambda path=None: path)
    monkeypatch.setattr(claude_code, "_installed_cli", lambda: pytest.fail("another CLI was looked up"))
    asked = []

    async def alias(cli=None):
        asked.append(cli)
        return "claude-opus-6-1"

    monkeypatch.setattr(provider, "_opus_alias", alias)
    provider.list_models()
    assert asked == [None]


def test_installed_cli_behind_the_npm_shim(monkeypatch, tmp_path) -> None:
    exe = tmp_path / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
    monkeypatch.setattr(claude_code.os, "name", "nt")
    monkeypatch.setattr(claude_code.shutil, "which",
                        lambda name: str(tmp_path / "claude.CMD") if name == "claude" else None)
    assert claude_code._installed_cli() is None
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    assert claude_code._installed_cli() == str(exe)
