# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Claude through the Claude subscription: the claude-agent-sdk drives the installed / bundled ``claude`` CLI.

Authentication: a long-lived token from ``claude setup-token`` (credentials field ``claude_oauth_token``), passed to the
CLI subprocess as ``CLAUDE_CODE_OAUTH_TOKEN`` through the SDK options (``os.environ`` is never changed); without a token
the CLI uses its own login.  ``ANTHROPIC_API_KEY`` / ``ANTHROPIC_AUTH_TOKEN`` are blanked for the subprocess so the run
is always billed through the subscription, never through an API key that happens to be in the environment.

The CLI runs the tool loop itself, so this adapter is *agentic*: :meth:`ClaudeCodeProvider.run_agent` exposes the
assistant tools as in-process SDK MCP tools (every call goes through the caller's handler, i.e.
:func:`samcloud.assistant.tools.dispatch` on the turn's proposal), disables every built-in Claude Code tool (no Bash,
files or web), loads no settings / CLAUDE.md / hooks (``setting_sources=[]``) and never asks for permissions
(``permission_mode="dontAsk"`` with only our tools pre-approved).  QA and the edit history stay in SAMcloud's code: the
caller's ``followup`` runs the QA after each answer and may send one correction message in the same session.

Usage (incl. cache tokens) and the API-equivalent cost come from the SDK ``ResultMessage``.  Errors become
:class:`~samcloud.assistant.providers.base.ProviderError` subclasses; the token never appears in a message or log line.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from samcloud.app.i18n import t
from samcloud.assistant.credentials import redact
from samcloud.assistant.providers.base import (
    CLAUDE_CONTEXT_TOKENS,
    CLAUDE_EFFORT_LEVELS,
    DEFAULT_CLAUDE_CONTEXT_TOKENS,
    AuthError,
    BadResponse,
    BaseProvider,
    ChatMessage,
    ChatResponse,
    ConnectionResult,
    ModelInfo,
    ModelMissing,
    OutputLimitError,
    ProviderError,
    ProviderTimeout,
    RateLimited,
    ToolCall,
    ToolSpec,
    Unreachable,
    Usage,
    claude_context_length,
    claude_max_output,
)
from samcloud.core import awake

LOGGER = logging.getLogger(__name__)

SDK_MODULE = "claude_agent_sdk"
MCP_SERVER = "samcloud"
CONTEXT_TOKENS = CLAUDE_CONTEXT_TOKENS
DEFAULT_CONTEXT_TOKENS = DEFAULT_CLAUDE_CONTEXT_TOKENS
TEST_TIMEOUT_S = 120.0
DEFAULT_MAX_BUFFER_BYTES = 64 * 1024 * 1024  # SDK reader buffer for one CLI JSON message (default 1 MB)
THREAD_GRACE_S = 30.0  # extra time for the worker thread after the run's own timeout (process shutdown)
# longer system prompts go to the CLI as a file: the whole command line must stay under the Windows limit of 32767
# characters (CreateProcess; the review prompt of an indoor project is ~30000 characters)
SYSTEM_PROMPT_FILE_CHARS = 8000
STDERR_TAIL_LINES = 40  # last CLI stderr lines kept per run (logged when the run fails)
_STDERR_ALERTS = ("error", "exceeded", "too large", "413", "429", "overloaded", "invalid", "failed", "timeout")
# environment variables blanked for the CLI subprocess: they would switch the billing from the subscription to the API
BLANKED_ENV: tuple[str, ...] = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
TOKEN_ENV = "CLAUDE_CODE_OAUTH_TOKEN"
MAX_OUTPUT_ENV = "CLAUDE_CODE_MAX_OUTPUT_TOKENS"
AUTH_TOKEN = "token"
AUTH_CLI = "cli_login"
AUTH_LABELS = {AUTH_TOKEN: "Abo-Token", AUTH_CLI: "claude-Login"}
_AUTH_MARKERS = (
    "login",
    "log in",
    "logged in",
    "authenticat",
    "unauthorized",
    "401",
    "oauth",
    "invalid api key",
    "credential",
    "403",
)
_TEXTS = {
    "not_installed": {
        "de": "claude-agent-sdk ist nicht installiert (pip install claude-agent-sdk).",
        "en": "claude-agent-sdk is not installed (pip install claude-agent-sdk).",
    },
    "no_cli": {
        "de": "Die claude-CLI wurde nicht gefunden (Claude Code installieren oder den Pfad zu claude.exe angeben).",
        "en": "The claude CLI was not found (install Claude Code or set the path of claude.exe).",
    },
    "start_failed": {
        "de": "Start der claude-CLI fehlgeschlagen (Befehlszeile zu lang?). Die CLI selbst wurde gefunden.",
        "en": "Starting the claude CLI failed (command line too long?). The CLI itself was found.",
    },
    "not_logged_in": {
        "de": "Claude (Abo): nicht angemeldet. 'claude' einmal starten und anmelden oder ein Token aus "
        "'claude setup-token' eintragen.",
        "en": "Claude (subscription): not logged in. Start 'claude' once and log in, or enter a token "
        "from 'claude setup-token'.",
    },
    "login_expired": {
        "de": "Claude (Abo): Anmeldung abgelaufen. 'claude' einmal starten und neu anmelden oder ein neues Token aus "
        "'claude setup-token' eintragen.",
        "en": "Claude (subscription): the login has expired. Start 'claude' once and log in again, or enter a new token "
        "from 'claude setup-token'.",
    },
    "limit_reached": {
        "de": "Claude (Abo): das Nutzungslimit ist erreicht ({detail}).",
        "en": "Claude (subscription): the usage limit is reached ({detail}).",
    },
    "no_extra_usage": {
        "de": "Das Limit des Abos ist erreicht; bezahlte Zusatznutzung wird nicht verwendet",
        "en": "The limit of the subscription is reached; paid extra usage is not used",
    },
    "tools_unsupported": {
        "de": "Claude (Abo) führt Werkzeuge nur über run_agent aus.",
        "en": "Claude (subscription) runs tools only through run_agent.",
    },
}


def _text(key: str) -> str:
    try:
        from samcloud.app.i18n import current_language

        lang = str(current_language() or "en")[:2]
    except Exception:  # noqa: BLE001 - texts work without the UI
        lang = "en"
    return _TEXTS[key].get(lang, _TEXTS[key]["en"])


# ------------------------------------------------------------------------------------------------- availability


def sdk_available() -> bool:
    """True when the claude-agent-sdk can be imported (checked without importing it)."""
    try:
        return importlib.util.find_spec(SDK_MODULE) is not None
    except (ImportError, ValueError):
        return False


@lru_cache(maxsize=1)
def sdk_effort_levels() -> tuple[str, ...]:
    """Effort levels the installed claude-agent-sdk accepts, or ``()`` when it has no ``effort`` option.

    Inspects :class:`ClaudeAgentOptions` lazily so this module (and the settings page) works without the SDK.  Never raises."""
    try:
        import claude_agent_sdk  # noqa: PLC0415 - optional dependency

        options = getattr(claude_agent_sdk, "ClaudeAgentOptions", None)
        if options is None:
            return ()
        names = {item.name for item in fields(options)}
    except Exception:  # noqa: BLE001 - missing SDK / odd version: no effort choice
        return ()
    return CLAUDE_EFFORT_LEVELS if "effort" in names else ()


def sdk_supports_resume(sdk: Any = None) -> bool:
    """True when the claude-agent-sdk's ``ClaudeAgentOptions`` has a ``resume`` option (continue a stored session by
    its id).  An options class that is no dataclass (a stand-in) is assumed to take it.  Never raises."""
    try:
        if sdk is None:
            import claude_agent_sdk as sdk  # noqa: PLC0415 - optional dependency
        options = getattr(sdk, "ClaudeAgentOptions", None)
        if options is None:
            return False
        try:
            names = {item.name for item in fields(options)}
        except TypeError:  # not a dataclass: a stand-in that takes any option
            return True
    except Exception:  # noqa: BLE001 - missing SDK: no resume
        return False
    return "resume" in names


def sdk_supports_max_buffer(sdk: Any = None) -> bool:
    """True when the claude-agent-sdk's ``ClaudeAgentOptions`` has a ``max_buffer_size`` option (reader buffer for one
    JSON message of the CLI, 1 MB by default).  A non-dataclass stand-in is assumed to take it.  Never raises."""
    try:
        if sdk is None:
            import claude_agent_sdk as sdk  # noqa: PLC0415 - optional dependency
        options = getattr(sdk, "ClaudeAgentOptions", None)
        if options is None:
            return False
        try:
            names = {item.name for item in fields(options)}
        except TypeError:  # not a dataclass: a stand-in that takes any option
            return True
    except Exception:  # noqa: BLE001 - missing SDK: no option
        return False
    return "max_buffer_size" in names


def _bundled_cli() -> str | None:
    try:
        spec = importlib.util.find_spec(SDK_MODULE)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    name = "claude.exe" if os.name == "nt" else "claude"
    path = Path(spec.origin).parent / "_bundled" / name
    return str(path) if path.is_file() else None


def find_cli(cli_path: str | None = None) -> str | None:
    """The claude CLI the SDK will run: an explicit path, the CLI bundled with the SDK, else ``claude`` on PATH.

    On Windows the npm ``claude.cmd`` shim is refused by the SDK, so only a real ``claude.exe`` counts there."""
    if cli_path:
        return str(cli_path) if Path(cli_path).is_file() else None
    bundled = _bundled_cli()
    if bundled:
        return bundled
    if os.name == "nt":
        found = shutil.which("claude.exe")
        return found if found and found.lower().endswith(".exe") else None
    return shutil.which("claude")


def _installed_cli() -> str | None:
    """The ``claude`` installed on this machine; on Windows the ``claude.exe`` behind the npm ``claude.cmd`` shim."""
    if os.name != "nt":
        return shutil.which("claude")
    found = shutil.which("claude.exe")
    if found:
        return found
    shim = shutil.which("claude")
    if not shim:
        return None
    path = Path(shim).parent / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
    return str(path) if path.is_file() else None


def claude_code_ready(
    settings: Any = None, creds: dict[str, Any] | None = None
) -> tuple[bool, str]:
    """``(ready, auth)``: the SDK is importable and a token is stored (``auth == "token"``) or a CLI exists whose login is
    used (``"cli_login"``; the connection test checks that it is logged in).  ``(False, "")`` otherwise."""
    if not sdk_available():
        return False, ""
    token = str((creds or {}).get("claude_oauth_token") or "").strip()
    cli = find_cli(str(getattr(settings, "claude_cli_path", "") or "").strip() or None)
    if token and cli:
        return True, AUTH_TOKEN
    if cli:
        return True, AUTH_CLI
    return False, ""


RETRY_AFTER_S = 10.0
_LOGIN_CHECKS: dict[tuple[str, bool], tuple[float, str]] = {}
LOGIN_CHECK_KEEP_S = 300.0


def _auth_status(cli: str, token: str = "") -> dict[str, Any]:
    """The JSON of ``claude auth status``.  It names the account: never log or store it."""
    done = subprocess.run([cli, "auth", "status"], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=20, stdin=subprocess.DEVNULL, env={**os.environ, **subprocess_env(token)},
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    state = json.loads(done.stdout)
    if not isinstance(state, dict):
        raise ValueError("no login state")
    return state


def cli_account(settings: Any = None) -> dict[str, Any]:
    """Who the claude program is logged in as: ``{"logged_in", "email", "organisation", "plan", "until"}`` ({} = unknown).
    Only for the screen of the user on this computer: it goes into no log, report, protocol or shared page.  Never raises."""
    cli = find_cli(str(getattr(settings, "claude_cli_path", "") or "").strip() or None)
    if cli is None:
        return {}
    try:
        state = _auth_status(cli)
        until = state.get("loginExpiresAt")
        return {"logged_in": bool(state.get("loggedIn")), "email": str(state.get("email") or ""),
                "organisation": str(state.get("orgName") or ""), "plan": str(state.get("subscriptionType") or ""),
                "until": datetime.fromisoformat(str(until).replace("Z", "+00:00")).astimezone() if until else None}
    except (OSError, ValueError, TypeError, subprocess.SubprocessError) as error:
        LOGGER.info("claude account unknown (%s)", type(error).__name__)
        return {}


def login_problem(settings: Any = None, creds: dict[str, Any] | None = None, *, probe: bool = False,
                  warn: Callable[[str], None] = LOGGER.warning) -> str:
    """Why the subscription cannot be used now ("" = usable or unknown): asks the CLI for its login state, which needs no
    request to the model.  An expired date is confirmed by one very short request, because the CLI renews a login on its
    own.  ``probe`` (once before a long run) always sends that request: only it shows a used-up limit, which is then
    named with its reset time.  Too many requests just now are no used-up limit: asked again after a moment, and the run starts
with a warning (``warn``) when that did not help.  Never raises; kept for five minutes."""
    token = str((creds or {}).get("claude_oauth_token") or "").strip()
    cli = find_cli(str(getattr(settings, "claude_cli_path", "") or "").strip() or None)
    if cli is None:
        return ""  # another hint covers it
    key = (f"{cli}|{hash(token)}", probe)
    known = _LOGIN_CHECKS.get(key)
    if known and time.monotonic() - known[0] < LOGIN_CHECK_KEEP_S:
        return known[1]
    problem, ask = "", probe
    if not token:
        try:
            state = _auth_status(cli)
            if state.get("loggedIn") is False:
                problem, ask = _text("not_logged_in"), False
            elif state.get("loginExpiresAt"):
                ends = datetime.fromisoformat(str(state["loginExpiresAt"]).replace("Z", "+00:00"))
                ask = ask or ends <= datetime.now(timezone.utc)
        except (OSError, ValueError, TypeError, AttributeError, subprocess.SubprocessError) as error:  # an older CLI: the run itself tells
            LOGGER.info("claude login state unknown (%s)", type(error).__name__)
    if ask:
        try:
            from samcloud.assistant import limit_wait
            from samcloud.assistant.providers.base import get_provider

            adapter = get_provider("claude_code", settings, dict(creds or {}))
            adapter.timeout = 60.0
            adapter.allow_extra_usage = False
            model = str(getattr(settings, "model", "") or "") or None
            answer = adapter.test_connection(model)
            if probe and answer.kind == RateLimited.kind and not answer.quota:
                time.sleep(RETRY_AFTER_S)
                answer = adapter.test_connection(model)
            if answer.kind == AuthError.kind:
                problem = _text("login_expired")
            elif probe and answer.kind == RateLimited.kind and not answer.quota:
                warn(f"WARNING: Claude answers with too many requests just now ({answer.message}); the AI review is tried anyway.")
            elif probe and answer.kind == RateLimited.kind and limit_wait.near(limit_wait.reset_of(answer)):
                warn(f"WARNING: {_text('limit_reached').format(detail=answer.message)} The AI review waits for the reset if it needs to.")
            elif probe and answer.kind == RateLimited.kind:
                problem = _text("limit_reached").format(detail=answer.message)
        except Exception as error:  # noqa: BLE001 - no network or a limit is no missing login
            LOGGER.info("claude login not confirmed (%s)", type(error).__name__)
    _LOGIN_CHECKS[key] = (time.monotonic(), problem)
    return problem


def subprocess_env(token: str, model: str = "") -> dict[str, str]:
    """Environment overrides of the CLI subprocess: API keys blanked, the subscription token when one is stored, and
    the output limit of ``model``.  A CLI older than the model does not know it and would allow only 32000 tokens; a
    limit the user set in the environment is inherited unchanged."""
    env = {name: "" for name in BLANKED_ENV}
    if token:
        env[TOKEN_ENV] = token
    limit = claude_max_output(model)
    if limit and not os.environ.get(MAX_OUTPUT_ENV, "").strip():
        env[MAX_OUTPUT_ENV] = str(limit)
    return env


# ------------------------------------------------------------------------------------------------------- results


@dataclass
class AgentRun:
    """Outcome of :meth:`ClaudeCodeProvider.run_agent`: final text, summed usage (cost = API-equivalent cost of the CLI),
    number of model turns, stop reason (``end_turn`` / ``max_turns`` / ...) and the session id."""

    text: str = ""
    usage: Usage = field(default_factory=Usage)
    num_turns: int = 0
    stop_reason: str = "end_turn"
    session_id: str = ""
    tool_calls: int = 0
    resumed: bool = False  # the run continued the session ``resume`` named


def _usage_from(data: Any, cost: Any) -> Usage:
    data = data if isinstance(data, dict) else {}
    usage = Usage(
        int(data.get("input_tokens") or 0),
        int(data.get("output_tokens") or 0),
        cache_read_tokens=int(data.get("cache_read_input_tokens") or 0),
        cache_write_tokens=int(data.get("cache_creation_input_tokens") or 0),
    )
    try:
        usage.cost_usd = None if cost is None else float(cost)
    except (TypeError, ValueError):
        usage.cost_usd = None
    return usage


def _add_usage(total: Usage, part: Usage) -> None:
    """Add the usage of one ResultMessage: tokens are per query, ``total_cost_usd`` is cumulative for the session."""
    total.input_tokens += part.input_tokens
    total.output_tokens += part.output_tokens
    total.cache_read_tokens += part.cache_read_tokens
    total.cache_write_tokens += part.cache_write_tokens
    if part.cost_usd is not None:
        total.cost_usd = max(float(total.cost_usd or 0.0), float(part.cost_usd))


def _uses_extra_usage(limit: Any) -> bool:
    """The limit of the subscription is used up and the CLI goes on with paid extra usage (a setting of the account)."""
    raw = getattr(limit, "raw", None) or {}
    return bool(raw.get("isUsingOverage")) or (
        limit.status == "rejected" and getattr(limit, "overage_status", None) in ("allowed", "allowed_warning"))


def _extra_usage_error(limit: Any) -> RateLimited:
    resets_at, detail = limit.resets_at, _text("no_extra_usage")
    if resets_at:
        detail += datetime.fromtimestamp(resets_at).strftime(" - reset: %Y-%m-%d %H:%M")
    return RateLimited(t("assistant.settings.error.rate_limited", detail=detail),
                       max(0.0, resets_at - time.time()) if resets_at else None, quota=True,
                       window=str(getattr(limit, "rate_limit_type", "") or ""))


def _result_error(message: Any, secrets: tuple[str, ...], resets_at: float | None = None, window: str = "") -> ProviderError:
    """The ProviderError of a ResultMessage with ``is_error``."""
    parts = [str(getattr(message, "result", "") or "")]
    parts.extend(str(item) for item in (getattr(message, "errors", None) or []))
    detail = redact(
        " ".join(part for part in parts if part).strip()
        or str(getattr(message, "subtype", "error")),
        secrets,
    )[:300]
    status = getattr(message, "api_error_status", None)
    lowered = detail.lower()
    # the CLI's own text ("Claude's response exceeded the 32000 output token maximum"); no other field tells it from a full window
    cut = re.search(r"exceeded the (\d+) output token maximum", lowered)
    if cut:
        error = OutputLimitError(t("assistant.settings.error.http", code=status or "-", detail=detail))
        error.tokens = int(cut[1])
        return error
    if status in (401, 403) or any(marker in lowered for marker in _AUTH_MARKERS):
        return AuthError(
            t(
                "assistant.settings.error.auth",
                detail=f"{_text('not_logged_in')} ({detail})",
            )
        )
    quota = bool(resets_at) or re.search(r"usage limit|hit your .*limit|(weekly|5-hour|session) limit", lowered) is not None
    if status == 429 or quota or "rate limit" in lowered:
        if resets_at:  # the CLI's own text often names only the time of day
            detail += datetime.fromtimestamp(resets_at).strftime(" - reset: %Y-%m-%d %H:%M")
        return RateLimited(t("assistant.settings.error.rate_limited", detail=detail),
                           max(0.0, resets_at - time.time()) if resets_at else None, quota=quota, window=window)
    if (
        status == 404
        or "model" in lowered
        and ("not found" in lowered or "not_found" in lowered)
    ):
        return ModelMissing(t("assistant.settings.error.model_missing", detail=detail))
    return BadResponse(
        t("assistant.settings.error.http", code=status or "-", detail=detail)
    )


def _map_exception(
    error: BaseException,
    timeout: float,
    secrets: tuple[str, ...],
    cli_path: str | None = None,
) -> ProviderError:
    if isinstance(error, ProviderError):
        return error
    if isinstance(error, (asyncio.TimeoutError, TimeoutError)):
        return ProviderTimeout(
            t("assistant.settings.error.timeout", seconds=int(round(timeout)))
        )
    name = type(error).__name__
    detail = redact(str(error), secrets)[:300]
    if name == "CLINotFoundError":
        # the SDK raises it for every FileNotFoundError at the process start, e.g. WinError 206 (command line too long)
        key = "no_cli" if find_cli(cli_path) is None else "start_failed"
        return Unreachable(
            t(
                "assistant.settings.error.unreachable",
                url="claude CLI",
                detail=_text(key),
            )
        )
    lowered = detail.lower()
    if any(marker in lowered for marker in _AUTH_MARKERS):
        return AuthError(
            t(
                "assistant.settings.error.auth",
                detail=f"{_text('not_logged_in')} ({detail})",
            )
        )
    if name in ("CLIConnectionError", "ProcessError"):
        return Unreachable(
            t(
                "assistant.settings.error.unreachable",
                url="claude CLI",
                detail=f"{name}: {detail}",
            )
        )
    return BadResponse(
        t("assistant.settings.error.unexpected", detail=f"{name}: {detail}")
    )


def _write_prompt_file(text: str) -> str:
    """The system prompt in a temp file (``--system-prompt-file``): a long prompt as a command-line argument makes the
    process start fail on Windows (WinError 206, which the SDK reports as "CLI not found")."""
    handle, path = tempfile.mkstemp(prefix="samcloud_system_", suffix=".txt")
    with os.fdopen(handle, "w", encoding="utf-8") as out:
        out.write(text)
    return path


def _unlink_quietly(path: str | None) -> None:
    if path:
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:  # a left-over temp file is harmless
            pass


def _image_mime(data: bytes) -> str:
    return "image/png" if data[:4] == b"\x89PNG" else "image/jpeg"


def _content_blocks(content: Any) -> list[dict[str, Any]]:
    """MCP content of a tool result: ``text`` or ``(text, [image bytes])`` -> text block (+ image blocks)."""
    import base64

    images: list[bytes] = []
    if isinstance(content, tuple) and len(content) == 2:
        content, images = content[0], list(content[1] or [])
    blocks: list[dict[str, Any]] = [{"type": "text", "text": str(content)}]
    for data in images:
        if isinstance(data, (bytes, bytearray)) and data:
            blocks.append(
                {
                    "type": "image",
                    "data": base64.b64encode(bytes(data)).decode("ascii"),
                    "mimeType": _image_mime(bytes(data)),
                }
            )
    return blocks


async def _with_images(prompt: str, images: list[bytes]) -> Any:
    """The prompt and its images as the one user message the SDK streams to the CLI."""
    import base64

    blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for data in images:
        source = {"type": "base64", "media_type": _image_mime(data), "data": base64.b64encode(data).decode("ascii")}
        blocks.append({"type": "image", "source": source})
    yield {"type": "user", "message": {"role": "user", "content": blocks}, "parent_tool_use_id": None}


def _new_clock() -> dict[str, Any]:
    """Session clock: ``paused`` = seconds spent in the caller's ``followup`` (SAMcloud's QA), ``since`` = start of the
    followup that runs now (None otherwise).  The session timeout counts model / tool time only, never the QA."""
    return {"paused": 0.0, "since": None}


def _paused_s(clock: dict[str, Any] | None, now: float | None = None) -> float:
    if not clock:
        return 0.0
    now = awake.clock() if now is None else now
    since = clock.get("since")
    return float(clock.get("paused") or 0.0) + (now - since if since is not None else 0.0)


async def _wait_excluding_pauses(coro: Any, timeout: float, clock: dict[str, Any]) -> Any:
    """``asyncio.wait_for(coro, timeout)`` whose clock stops while the caller's followup runs (see :func:`_new_clock`).
    Raises :class:`asyncio.TimeoutError` (the task is cancelled) when the model / tool time exceeds ``timeout``."""
    task = asyncio.ensure_future(coro)
    start = awake.clock()
    try:
        while True:
            now = awake.clock()
            remaining = start + timeout + _paused_s(clock, now) - now
            if remaining <= 0:
                raise asyncio.TimeoutError
            wait = min(remaining, 1.0) if clock.get("since") is not None else remaining
            done, _pending = await asyncio.wait({task}, timeout=wait)
            if task in done:
                return task.result()
    finally:
        if not task.done():
            task.cancel()
            try:
                await task
            except BaseException:  # noqa: BLE001 - the cancelled session's own error does not matter here
                pass


def _run_coroutine(
    factory: Callable[[], Any], timeout: float, clock: dict[str, Any] | None = None
) -> Any:
    """Run ``factory()`` (a coroutine) in a fresh event loop on a worker thread and wait at most ``timeout`` + grace
    (+ the time the optional ``clock`` was paused for the caller's followup, see :func:`_new_clock`).

    A dedicated thread keeps this usable from code that already runs an event loop (NiceGUI) and from plain threads."""
    box: dict[str, Any] = {}

    def worker() -> None:
        try:
            box["value"] = asyncio.run(factory())
        except BaseException as error:  # noqa: BLE001 - re-raised in the caller's thread
            box["error"] = error

    thread = threading.Thread(target=worker, name="claude-code-run", daemon=True)
    thread.start()
    start = awake.clock()
    limit = max(1.0, float(timeout)) + THREAD_GRACE_S
    while thread.is_alive():
        now = awake.clock()
        left = start + limit + _paused_s(clock, now) - now
        if left <= 0:
            break
        thread.join(min(left, 1.0))
    if thread.is_alive():
        raise ProviderTimeout(
            t("assistant.settings.error.timeout", seconds=int(round(timeout)))
        )
    if "error" in box:
        raise box["error"]
    return box.get("value")


def terminate_process_tree(pid: int | None) -> None:
    """Terminate ``pid`` and its whole process tree. Never raises (best effort)."""
    if pid is None:
        return
    try:
        number = int(pid)
    except (TypeError, ValueError):
        return
    try:
        import psutil  # noqa: PLC0415 - optional dependency
    except Exception:  # noqa: BLE001 - fall back to the OS tools
        psutil = None
    if psutil is not None:
        try:
            proc = psutil.Process(number)
            procs = proc.children(recursive=True) + [proc]
        except Exception:  # noqa: BLE001 - the process may already be gone
            return
        for item in procs:
            try:
                item.terminate()
            except psutil.NoSuchProcess:
                pass
            except Exception:  # noqa: BLE001 - termination is best effort
                pass
        try:
            _gone, alive = psutil.wait_procs(procs, timeout=5.0)
        except Exception:  # noqa: BLE001
            alive = []
        for item in alive:
            try:
                item.kill()
            except Exception:  # noqa: BLE001
                pass
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(number)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
        else:
            try:
                os.killpg(os.getpgid(number), signal.SIGKILL)
            except Exception:  # noqa: BLE001 - not a process-group leader: kill the pid itself
                os.kill(number, signal.SIGKILL)
    except Exception:  # noqa: BLE001 - termination is best effort
        pass


# ------------------------------------------------------------------------------------------------------ provider


class ClaudeCodeProvider(BaseProvider):
    """Claude models through the Claude subscription (claude-agent-sdk + claude CLI); runs the tool loop itself."""

    name = "claude_code"
    agentic = True

    def __init__(
        self,
        oauth_token: str = "",
        *,
        cli_path: str | None = None,
        timeout: float = TEST_TIMEOUT_S,
        cwd: str | None = None,
    ) -> None:
        self._token = str(oauth_token or "").strip()
        self.cli_path = cli_path or None
        self.timeout = float(timeout)
        self.cwd = cwd
        self.allow_extra_usage = True  # False (automatic runs): stop when the CLI would go on with paid extra usage
        self._run_lock = threading.Lock()
        self._loop: Any = None
        self._task: Any = None
        self._client: Any = None
        self._children_before: set[int] = set()
        self._stderr_tail: deque[str] = deque(maxlen=STDERR_TAIL_LINES)

    def _on_stderr(self, line: str) -> None:
        """CLI stderr: kept (last :data:`STDERR_TAIL_LINES`, redacted) for the failure log; error-like lines at INFO."""
        try:
            text = redact(str(line), self._secrets()).rstrip()[:300]
        except Exception:  # noqa: BLE001 - a stderr line must never break the run
            return
        if not text:
            return
        self._stderr_tail.append(text)
        lowered = text.lower()
        if any(marker in lowered for marker in _STDERR_ALERTS):
            LOGGER.info("claude CLI: %s", text)
        else:
            LOGGER.debug("claude CLI: %s", text)

    def stderr_tail(self) -> list[str]:
        """The last CLI stderr lines of the current / last run (redacted)."""
        return list(self._stderr_tail)

    def __repr__(self) -> str:  # never show the token
        return (
            f"ClaudeCodeProvider(auth={self.auth_kind!r}, cli_path={self.cli_path!r})"
        )

    def _secrets(self) -> tuple[str, ...]:
        return (self._token,) if self._token else ()

    def _child_pids(self) -> set[int]:
        """PIDs of the processes currently parented to this one (the CLI tree); empty without psutil."""
        try:
            import psutil  # noqa: PLC0415 - optional dependency
        except Exception:  # noqa: BLE001 - psutil is optional
            return set()
        try:
            return {child.pid for child in psutil.Process().children(recursive=True)}
        except Exception:  # noqa: BLE001 - introspection must never break a run
            return set()

    def cancel(self) -> None:
        """Stop the running CLI session: cancel the asyncio run and terminate the CLI process tree. Never raises."""
        try:
            with self._run_lock:
                loop = self._loop
                task = self._task
                client = self._client
                children_before = set(self._children_before)
            if loop is not None and task is not None and not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(task.cancel)
                except Exception:  # noqa: BLE001 - the loop may have stopped already
                    pass
            pid: int | None = None
            if client is not None:
                try:
                    pid = int(
                        getattr(
                            getattr(
                                getattr(client, "_transport", None),
                                "_process",
                                None,
                            ),
                            "pid",
                            None,
                        )
                    )
                except (TypeError, ValueError):
                    pid = None
            if pid is not None:
                terminate_process_tree(pid)
            else:
                for child in self._child_pids() - children_before:
                    terminate_process_tree(child)
            LOGGER.info("assistant: Claude subscription run cancelled")
        except Exception:  # noqa: BLE001 - cancel must never raise
            LOGGER.debug("assistant: Claude cancel failed", exc_info=True)

    @property
    def auth_kind(self) -> str:
        """``"token"`` when a subscription token is used, else ``"cli_login"``."""
        return AUTH_TOKEN if self._token else AUTH_CLI

    @property
    def auth_label(self) -> str:
        return AUTH_LABELS[self.auth_kind]

    # -------------------------------------------------------------------------------- models
    async def _opus_alias(self, cli: str | None = None) -> str:
        """Read the canonical wire ID of ``cli`` (default: the CLI of the runs) at initialization, without a prompt."""
        from samcloud.assistant.settings import is_opus

        sdk = self._sdk()
        options = self._options(sdk, system="", model="opus", max_turns=1)
        if cli:
            options.cli_path = cli
        async with sdk.ClaudeSDKClient(options=options) as client:
            info = await client.get_server_info()
            for alias in ("opus", "opus[1m]", "default"):
                for row in (info or {}).get("models", []):
                    if row.get("value") == alias and not row.get("disabled"):
                        model = str(row.get("resolvedModel") or "").removesuffix("[1m]")
                        if is_opus(model):
                            return model
        return ""

    async def _newest_alias(self, timeout: float) -> str:
        """The newest Opus the CLIs name.  Each CLI knows only the models of its release and the one bundled with the
        SDK is pinned, so an installed ``claude`` (updated by the user) is asked too; an explicit path stands alone."""
        from samcloud.assistant.settings import opus_version

        clis: list[str | None] = [None]
        if not self.cli_path:
            installed = _installed_cli()
            if installed and installed != find_cli(None):
                clis.append(installed)
        answers = await asyncio.gather(
            *(asyncio.wait_for(self._opus_alias(cli), timeout) for cli in clis), return_exceptions=True)
        for answer in answers:
            if isinstance(answer, BaseException):
                LOGGER.info("Claude CLI model discovery failed (%s)", type(answer).__name__)
        return max((answer for answer in answers if isinstance(answer, str)), key=opus_version, default="")

    def list_models(self) -> list[ModelInfo]:
        from samcloud.assistant.settings import CLAUDE_MODELS, newest_opus, opus_version

        fixed = {model_id: self.model_info(model_id) for model_id, _label in CLAUDE_MODELS}
        timeout = min(self.timeout, 5.0)
        try:
            if sdk_available() and find_cli(self.cli_path):
                model = _run_coroutine(lambda: self._newest_alias(timeout), timeout)
                if model and opus_version(model) >= opus_version(newest_opus(self.name)):
                    info = fixed.setdefault(model, self.model_info(model))
                    info.alias = "opus"
                    return list(fixed.values())
        except Exception as error:  # The cached model remains usable if initialization fails.
            LOGGER.info("Claude CLI model discovery failed (%s)", type(error).__name__)
        LOGGER.info("The Claude CLI names no newer Opus; using %s", newest_opus(self.name))
        return list(fixed.values())

    def model_info(self, model: str) -> ModelInfo:
        return ModelInfo(
            id=str(model),
            supports_tools=True,
            supports_images=True,
            context_length=claude_context_length(model),
            effort_levels=sdk_effort_levels(),
        )

    def context_window_for(self, info: ModelInfo | None) -> int:
        return int(
            (info.context_length if info is not None else None)
            or DEFAULT_CONTEXT_TOKENS
        )

    # -------------------------------------------------------------------------------- SDK
    @staticmethod
    def _sdk() -> Any:
        try:
            import claude_agent_sdk  # noqa: PLC0415 - optional dependency
        except ImportError:
            raise ProviderError(
                t("assistant.settings.error.unexpected", detail=_text("not_installed"))
            ) from None
        return claude_agent_sdk

    def _options(
        self,
        sdk: Any,
        *,
        system: str | dict[str, str],
        model: str,
        max_turns: int,
        servers: dict[str, Any] | None = None,
        allowed: list[str] | None = None,
        effort: str | None = None,
        resume: str | None = None,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "system_prompt": system,
            "model": model or None,
            "tools": [],  # no built-in Claude Code tool (Bash, files, web, ...)
            "allowed_tools": list(allowed or []),
            "permission_mode": "dontAsk",  # never prompt; only the pre-approved SAMcloud tools may run
            "setting_sources": [],  # no settings files, CLAUDE.md, hooks or plugins of the machine
            "mcp_servers": dict(servers or {}),
            "strict_mcp_config": True,
            "max_turns": max(1, int(max_turns)),
            "env": subprocess_env(self._token, model),
            "stderr": self._on_stderr,
        }
        cli = self.cli_path or None
        if cli:
            kwargs["cli_path"] = cli
        if self.cwd:
            kwargs["cwd"] = self.cwd
        if effort and effort in sdk_effort_levels():
            kwargs["effort"] = effort
        if resume and sdk_supports_resume(sdk):
            kwargs["resume"] = str(resume)  # continue the stored session (its conversation, a new turn on top)
        if sdk_supports_max_buffer(sdk):
            # tool results with photos exceed the SDK's 1 MB default reader buffer (CLIJSONDecodeError)
            kwargs["max_buffer_size"] = DEFAULT_MAX_BUFFER_BYTES
        return sdk.ClaudeAgentOptions(**kwargs)

    def _mcp_tools(
        self,
        sdk: Any,
        tools: list[ToolSpec],
        handler: Callable[[ToolCall], tuple[Any, bool]],
        counter: dict[str, int],
    ) -> list[Any]:
        lock = asyncio.Lock()

        def make(spec: ToolSpec) -> Any:
            async def run(arguments: Any) -> dict[str, Any]:
                call = ToolCall(
                    id=f"cc_{counter['calls'] + 1}",
                    name=spec.name,
                    arguments=dict(arguments) if isinstance(arguments, dict) else {},
                )
                async with (
                    lock
                ):  # one tool call at a time: they all work on the same proposal
                    counter["calls"] += 1
                    try:
                        content, is_error = await asyncio.to_thread(handler, call)
                    except Exception as error:  # noqa: BLE001 - a tool must never end the run
                        LOGGER.warning(
                            "assistant: tool %s failed in the Claude run (%s)",
                            spec.name,
                            type(error).__name__,
                        )
                        content, is_error = (
                            json.dumps(
                                {"error": f"tool failed ({type(error).__name__})"}
                            ),
                            True,
                        )
                return {"content": _content_blocks(content), "is_error": bool(is_error)}

            return sdk.SdkMcpTool(
                name=spec.name,
                description=spec.description,
                input_schema=spec.parameters,
                handler=run,
            )

        return [make(spec) for spec in tools]

    async def _session(
        self,
        sdk: Any,
        *,
        system: str,
        prompt: str,
        tools: list[ToolSpec],
        handler: Callable[[ToolCall], tuple[str, bool]] | None,
        model: str,
        max_turns: int,
        followup: Callable[[str], str | None] | None,
        timeout: float,
        effort: str | None = None,
        resume: str | None = None,
        clock: dict[str, Any] | None = None,
        images: list[bytes] | None = None,
    ) -> AgentRun:
        clock = clock if clock is not None else _new_clock()
        try:
            self._loop = asyncio.get_running_loop()
            self._task = asyncio.current_task()
        except RuntimeError:  # pragma: no cover - always inside a loop here
            pass
        counter = {"calls": 0}
        servers: dict[str, Any] = {}
        allowed: list[str] = []
        if tools and handler is not None:
            servers[MCP_SERVER] = sdk.create_sdk_mcp_server(
                MCP_SERVER, tools=self._mcp_tools(sdk, tools, handler, counter)
            )
            allowed = [f"mcp__{MCP_SERVER}__{spec.name}" for spec in tools]
        prompt_file = _write_prompt_file(system) if len(system) > SYSTEM_PROMPT_FILE_CHARS else None
        try:
            options = self._options(
                sdk,
                system={"type": "file", "path": prompt_file} if prompt_file else system,
                model=model,
                max_turns=max_turns,
                servers=servers,
                allowed=allowed,
                effort=effort,
                resume=resume,
            )
        except BaseException:  # the session never starts: the prompt file would stay behind
            _unlink_quietly(prompt_file)
            raise
        run = AgentRun()
        run.resumed = bool(resume) and sdk_supports_resume(sdk)
        secrets = self._secrets()

        async def converse() -> None:
            async with sdk.ClaudeSDKClient(options=options) as client:
                with self._run_lock:
                    self._client = client
                message: str | None = prompt
                while message is not None:
                    await client.query(_with_images(message, images) if images and message is prompt else message)
                    texts: list[str] = []
                    result = resets_at = None
                    window = ""
                    async for item in client.receive_response():
                        kind = type(item).__name__
                        if kind == "AssistantMessage":
                            parts = [
                                block.text
                                for block in getattr(item, "content", []) or []
                                if type(block).__name__ == "TextBlock"
                                and getattr(block, "text", "")
                            ]
                            if parts:
                                texts = parts  # the last assistant text is the answer
                        elif kind == "RateLimitEvent":
                            limit = item.rate_limit_info
                            if not self.allow_extra_usage and _uses_extra_usage(limit):
                                raise _extra_usage_error(limit)
                            resets_at = limit.resets_at if limit.status == "rejected" else None
                            window = str(getattr(limit, "rate_limit_type", "") or "")
                        elif kind == "ResultMessage":
                            result = item
                    if result is None:
                        raise BadResponse(t("assistant.settings.error.bad_json"))
                    run.session_id = str(
                        getattr(result, "session_id", "") or run.session_id
                    )
                    run.num_turns += int(getattr(result, "num_turns", 0) or 0)
                    _add_usage(
                        run.usage,
                        _usage_from(
                            getattr(result, "usage", None),
                            getattr(result, "total_cost_usd", None),
                        ),
                    )
                    subtype = str(getattr(result, "subtype", "") or "")
                    if subtype == "error_max_turns":
                        run.stop_reason = "max_turns"
                    elif getattr(result, "is_error", False):
                        raise _result_error(result, secrets, resets_at, window)
                    else:
                        run.stop_reason = "end_turn"
                    final = (
                        str(getattr(result, "result", "") or "").strip()
                        or "\n".join(texts).strip()
                    )
                    run.text = redact(final, secrets)
                    message = None
                    if followup is not None and run.stop_reason == "end_turn":
                        # the followup is SAMcloud's QA (minutes on a large drone site): not counted as session time
                        clock["since"] = awake.clock()
                        try:
                            message = await asyncio.to_thread(followup, run.text)
                        finally:
                            clock["paused"] = _paused_s(clock)
                            clock["since"] = None

        try:
            await _wait_excluding_pauses(converse(), max(1.0, float(timeout)), clock)
        finally:
            _unlink_quietly(prompt_file)
        run.tool_calls = counter["calls"]
        return run

    def run_agent(
        self,
        system: str,
        prompt: str,
        tools: list[ToolSpec],
        handler: Callable[[ToolCall], tuple[str, bool]] | None,
        *,
        model: str,
        max_tokens: int = 4096,
        timeout: float = 600.0,
        max_turns: int = 30,
        followup: Callable[[str], str | None] | None = None,
        effort: str | None = None,
        resume: str | None = None,
        images: list[bytes] | None = None,
    ) -> AgentRun:
        """One agent session: the CLI calls ``handler(ToolCall) -> (content, is_error)`` for every tool call (one at a
        time; ``content`` is a text or ``(text, [PNG / JPEG bytes])`` for image results), answers, then ``followup(answer)`` may return one more user message (e.g. QA findings) or None to end.
        ``images`` (PNG / JPEG bytes) go with the prompt.  ``timeout`` bounds the whole session; ``max_tokens`` is left to the CLI.  ``resume`` continues a stored session by
        its id (``AgentRun.resumed``; ignored when the installed SDK has no ``resume`` option).  Raises ProviderError
        subclasses (also when the session to resume no longer exists; the caller then starts a new, seeded one)."""
        del max_tokens
        sdk = self._sdk()
        secrets = self._secrets()
        with self._run_lock:
            self._children_before = self._child_pids()
            self._loop = None
            self._task = None
            self._client = None
        self._stderr_tail.clear()
        clock = _new_clock()
        try:
            return _run_coroutine(
                lambda: self._session(
                    sdk,
                    system=system,
                    prompt=prompt,
                    tools=list(tools or []),
                    handler=handler,
                    model=model,
                    max_turns=max_turns,
                    followup=followup,
                    timeout=timeout,
                    effort=effort,
                    resume=resume,
                    clock=clock,
                    images=images,
                ),
                timeout,
                clock,
            )
        except BaseException as error:  # noqa: BLE001 - mapped to a ProviderError (KeyboardInterrupt passes)
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                raise
            mapped = _map_exception(error, timeout, secrets, self.cli_path)
            LOGGER.info(
                "assistant: Claude subscription run failed (%s)", type(error).__name__
            )
            tail = self.stderr_tail()
            if tail:
                LOGGER.info("assistant: claude CLI stderr (last %d lines):\n%s", len(tail), "\n".join(tail))
            raise mapped from None
        finally:
            with self._run_lock:
                self._loop = None
                self._task = None
                self._client = None

    # -------------------------------------------------------------------------------- chat contract
    def chat(
        self,
        messages: list[ChatMessage],
        tools: list[ToolSpec],
        *,
        model: str,
        max_tokens: int,
        timeout: float,
        effort: str | None = None,
    ) -> ChatResponse:
        """Text-only request (tools need :meth:`run_agent`): the conversation is sent as one prompt."""
        if tools:
            raise BadResponse(_text("tools_unsupported"))
        system = "\n\n".join(
            m.content for m in messages if m.role == "system" and m.content
        )
        prompt = "\n\n".join(
            f"[{m.role}]\n{m.content}" if m.role != "user" else m.content
            for m in messages
            if m.role != "system" and m.content
        )
        run = self.run_agent(
            system,
            prompt or "-",
            [],
            None,
            model=model,
            max_tokens=max_tokens,
            timeout=timeout,
            max_turns=1,
            effort=effort,
        )
        return ChatResponse(
            ChatMessage("assistant", run.text),
            run.usage,
            "max_tokens" if run.stop_reason == "max_turns" else "end_turn",
            model,
        )

    # -------------------------------------------------------------------------------- test
    def _probe(self, model: str | None) -> ConnectionResult:
        if not sdk_available():
            return ConnectionResult(
                False,
                "error",
                t("assistant.settings.error.unexpected", detail=_text("not_installed")),
            )
        if find_cli(self.cli_path) is None:
            return ConnectionResult(
                False,
                "unreachable",
                t(
                    "assistant.settings.error.unreachable",
                    url="claude CLI",
                    detail=_text("no_cli"),
                ),
            )
        from samcloud.assistant.settings import AUTO_OPUS, newest_opus

        model_id = newest_opus(self.name, self.list_models()) if not model or model == AUTO_OPUS else model
        run = self.run_agent(
            "Answer with the single word OK.",
            "OK?",
            [],
            None,
            model=model_id,
            timeout=self.timeout,
            max_turns=1,
        )
        info = self.model_info(model_id)
        message = f"{t('assistant.settings.test.ok_model', model=model_id)} ({self.auth_label})"
        LOGGER.info(
            "assistant: Claude subscription test ok (%s, %d output tokens)",
            self.auth_kind,
            run.usage.output_tokens,
        )
        return ConnectionResult(True, "ok", message, info)


__all__ = [
    "AUTH_CLI",
    "AUTH_LABELS",
    "AUTH_TOKEN",
    "AgentRun",
    "ClaudeCodeProvider",
    "claude_code_ready",
    "find_cli",
    "login_problem",
    "sdk_available",
    "sdk_effort_levels",
    "sdk_supports_resume",
    "subprocess_env",
    "terminate_process_tree",
]
