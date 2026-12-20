# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The Claude subscription provider raises the SDK reader buffer (photos in tool results exceed 1 MB)."""

from __future__ import annotations

import dataclasses
import types

from samcloud.assistant.providers import claude_code


@dataclasses.dataclass
class _NewOptions:
    model: str | None = None
    max_turns: int | None = None
    system_prompt: str | None = None
    tools: list | None = None
    allowed_tools: list | None = None
    permission_mode: str | None = None
    setting_sources: list | None = None
    mcp_servers: dict | None = None
    strict_mcp_config: bool = False
    env: dict | None = None
    stderr: object = None
    cli_path: str | None = None
    cwd: str | None = None
    max_buffer_size: int | None = None


@dataclasses.dataclass
class _OldOptions:
    model: str | None = None
    max_turns: int | None = None
    system_prompt: str | None = None
    tools: list | None = None
    allowed_tools: list | None = None
    permission_mode: str | None = None
    setting_sources: list | None = None
    mcp_servers: dict | None = None
    strict_mcp_config: bool = False
    env: dict | None = None
    stderr: object = None
    cli_path: str | None = None
    cwd: str | None = None


def _build(options_cls: type):
    sdk = types.SimpleNamespace(ClaudeAgentOptions=options_cls)
    provider = claude_code.ClaudeCodeProvider()
    return sdk, provider._options(sdk, system="s", model="m", max_turns=1)


def test_default_buffer_is_64_mb() -> None:
    assert claude_code.DEFAULT_MAX_BUFFER_BYTES == 64 * 1024 * 1024


def test_max_buffer_set_when_sdk_has_field() -> None:
    sdk, options = _build(_NewOptions)
    assert claude_code.sdk_supports_max_buffer(sdk) is True
    assert options.max_buffer_size == 64 * 1024 * 1024


def test_max_buffer_not_passed_for_old_sdk() -> None:
    sdk, options = _build(_OldOptions)  # would raise TypeError if passed
    assert claude_code.sdk_supports_max_buffer(sdk) is False
    assert not hasattr(options, "max_buffer_size")


def test_supports_max_buffer_never_raises_without_options() -> None:
    assert claude_code.sdk_supports_max_buffer(types.SimpleNamespace()) is False
