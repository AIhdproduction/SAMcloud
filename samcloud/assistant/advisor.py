# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""AI co-decision inside the geometry scripts ("KI-Mitsprache").

Where a modelling script picks between alternatives on a heuristic (roof form, round or sharp corner, outline choice,
curb edge, door or no opening, room type), it may ask the run's :class:`Advisor` one short question:
``advisor.ask(topic, question, options, photos=..., context=..., default=...)`` returns one of ``options`` or None.
None always means "the script decides as without AI": the advisor is off, the provider failed or timed out, the answer
was no valid option, or a budget (questions, total time, cost limit) is used up.  Nothing here ever raises into a script.

The advisor is built once per run (:func:`codecide_run`) from the same settings as the automatic AI review
(:mod:`samcloud.dxf.ai_review`): it is on when the review is on for the run and ``co_decide`` is not switched off
(setting ``co_decide``, project ``settings.workflow.ai_review.co_decide``, env ``SAMCLOUD_AI_CODECIDE=0``; ``=1`` turns
it on also when the review step itself is off).  Every provider works the same way: one request without tools and a
strict JSON answer ``{"choice", "confidence", "reason"}``; the Claude subscription, whose plain chat is text only,
gets its photos through one tool call.  Questions are compact and carry at most ``co_decide_photos`` photos (always
through the privacy blur of :mod:`samcloud.assistant.photos`), so small local models cope.

Every question, answer and fallback goes to ``reports/ai_advisor_<scope>.json``; the run log gets one summary line.
"""

from __future__ import annotations

from concurrent.futures import Future, TimeoutError as FutureTimeout
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import threading
from typing import Any, Callable, Iterator, Sequence

from samcloud.core import awake

LOGGER = logging.getLogger(__name__)

ENV_CODECIDE = "SAMCLOUD_AI_CODECIDE"
MAX_ANSWER_TOKENS = 400  # the answer is one small JSON object
CONTEXT_CHARS = 1500  # compact context for small context windows
WATCHDOG_GRACE_S = 15.0  # a provider that ignores its own timeout is abandoned this much later
SUMMARY_MARKER = "KI-Mitsprache"
SYSTEM_PROMPT = (
    "You help a geometry script that models a building / site from a point cloud and photos. At one decision the "
    "script is unsure between a few options. Look at the measured numbers (and the photos, if any) and pick the option "
    "that matches reality. Answer ONLY with one JSON object, no other text: "
    '{"choice": "<one of the options, exactly as written>", "confidence": <0..1>, "reason": "<at most 20 words>"}'
)
PHOTO_TOOL = "show_photos"

_ACTIVE: list["Advisor"] = []  # the advisor of the running pipeline run (one run per process)
_LOCK = threading.Lock()


def current() -> "Advisor | None":
    """The advisor of the running pipeline run, else None (= every script decides as without AI)."""
    with _LOCK:
        return _ACTIVE[-1] if _ACTIVE else None


def resolve(advisor: "Advisor | None") -> "Advisor | None":
    """An explicitly passed advisor, else the one of the running run."""
    return advisor if advisor is not None else current()


def _flag(value: Any) -> bool | None:
    from samcloud.dxf.ai_review import parse_flag

    return parse_flag(value)


def _parse_answer(text: str, options: Sequence[str]) -> dict[str, Any] | None:
    """``{"choice", "confidence", "reason"}`` with ``choice`` one of ``options`` (case-insensitive), else None."""
    match = re.search(r"\{.*\}", str(text or ""), re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    wanted = str(data.get("choice", "")).strip().lower()
    choice = next((option for option in options if option.lower() == wanted), None)
    if choice is None:
        return None
    try:
        confidence = max(0.0, min(1.0, float(data.get("confidence", 0.0))))
    except (TypeError, ValueError):
        confidence = 0.0
    return {"choice": choice, "confidence": round(confidence, 3), "reason": str(data.get("reason") or "")[:200]}


class Advisor:
    """Answers the geometry scripts' questions for one run (see module doc).  ``provider`` None = off."""

    def __init__(self, project_dir: Path | str, scope: str, settings: Any, provider: Any, *, model: str = "",
                 log: Callable[[str], None] | None = None, frame: Any = None,
                 cancel_check: Callable[[], bool] | None = None, tick: Callable[[str], None] | None = None) -> None:
        self.project_dir = Path(project_dir)
        self.scope = str(scope or "site")
        self.settings = settings
        self.provider = provider
        self.model = str(model or "")
        self.log = log
        self.cancel_check = cancel_check  # of the job: ends a wait for the usage limit
        self.tick = tick  # progress of the job: the text while it waits for the usage limit, "" afterwards
        self.frame = frame  # outdoor LocalFrame (or a callable returning it): site photos of local coordinates
        self.z_hint: tuple[float, float] | None = None  # height range of the building being modelled (set by the script)
        self.max_questions = max(0, int(getattr(settings, "co_decide_max_questions", 60) or 0))
        self.question_s = max(1.0, float(getattr(settings, "co_decide_question_s", 90.0) or 90.0))
        self.total_s = max(1.0, float(getattr(settings, "co_decide_total_s", 2700.0) or 2700.0))
        self.max_photos = max(0, int(getattr(settings, "co_decide_photos", 2) or 0))
        self.entries: list[dict[str, Any]] = []
        self.cost_usd: float | None = None
        self.spent_s = 0.0
        self.stopped = ""  # why no further question is sent (budget / cost limit)
        from samcloud.assistant import focus

        # the project focus and the user's notes go with every question ('' without them)
        self.user_block, self.notes_left_out = focus.advisor_block(focus.load(self.project_dir), CONTEXT_CHARS)
        if self.notes_left_out:
            LOGGER.info("advisor: project notes %s do not fit a question", self.notes_left_out)
        self._cache: dict[tuple, str | None] = {}
        self._images: bool | None = None
        self._price: Any = None
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.provider is not None and not self.stopped

    # ------------------------------------------------------------------------------------------------- photos
    def wants_photos(self) -> bool:
        """True when photos may go to the model (``text_only`` / vision, :func:`settings.images_allowed`)."""
        if self._images is None:
            self._images = False
            if self.enabled and self.max_photos > 0:
                try:
                    from samcloud.assistant.settings import images_allowed

                    info = self.provider.model_info(self.model)
                    self._images = images_allowed(self.settings, getattr(info, "supports_images", None))
                except Exception as error:  # noqa: BLE001 - unknown capability: text only
                    LOGGER.info("advisor: model capability unknown (%s): text only", type(error).__name__)
        return bool(self._images)

    def site_photos(self, xy: Any, z_range: tuple[float, float] | None = None, alternatives: Sequence[Any] = ()) -> list[bytes]:
        """Up to ``co_decide_photos`` privacy-blurred photos of an outdoor outline / point (local coordinates, metres);
        ``z_range`` None = :attr:`z_hint`, the height range of the building being modelled.  ``alternatives``: further
        outlines drawn next to the magenta one (cyan, then amber) so the AI sees the options on the photo."""
        z_range = z_range or self.z_hint
        frame = self.frame() if callable(self.frame) else self.frame
        if z_range is None or frame is None or not self.wants_photos():
            return []
        try:
            import numpy as np

            from samcloud.assistant.photos import site_element_photos

            ring = np.atleast_2d(np.asarray(xy, dtype=float))[:, :2]
            if len(ring) == 1:  # a point: a small square around it
                ring = ring + np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
            lv95 = frame.to_lv95(np.column_stack((ring, np.zeros(len(ring)))))
            low = float(frame.to_lv95(np.array([0.0, 0.0, z_range[0]]))[2])
            high = float(frame.to_lv95(np.array([0.0, 0.0, z_range[1]]))[2])
            others = [frame.to_lv95(np.column_stack((np.asarray(item, float)[:, :2], np.zeros(len(item)))))[:, :2].tolist()
                      for item in alternatives if len(item) >= 3]
            found = site_element_photos(self.project_dir, [lv95[:, :2].tolist()], (low, high), max_images=self.max_photos,
                                        min_angle_deg=30.0, **({"alternatives": others} if others else {}))
            return list(found.get("images") or [])[: self.max_photos]
        except Exception as error:  # noqa: BLE001 - photos are optional
            LOGGER.info("advisor: no site photos (%s: %s)", type(error).__name__, error)
            return []

    # ------------------------------------------------------------------------------------------------- asking
    def ask(self, topic: str, question: str, options: Sequence[str], *, photos: Sequence[bytes] = (),
            context: dict[str, Any] | None = None, default: str | None = None) -> str | None:
        """One of ``options`` or None (= fallback to the script's own choice ``default``).  Never raises."""
        try:
            return self._ask(topic, question, [str(option) for option in options], list(photos or ()), context, default)
        except Exception as error:  # noqa: BLE001 - the advisor must never break a script
            self._record(topic, question, options, default, fallback=f"error: {type(error).__name__}: {error}")
            return None

    def _ask(self, topic: str, question: str, options: list[str], photos: list[bytes], context: dict[str, Any] | None,
             default: str | None) -> str | None:
        if self.provider is None or len(options) < 2:
            return None
        context_text = json.dumps(context or {}, default=str, ensure_ascii=False)[:CONTEXT_CHARS]
        key = (topic, question, tuple(options), context_text)
        with self._lock:
            if key in self._cache:  # the same decision again (a script rebuilds the same building): same answer
                return self._cache[key]
            if not self.stopped:
                if len(self.entries) >= self.max_questions:
                    self.stopped = f"question limit {self.max_questions} reached"
                elif self.spent_s >= self.total_s:
                    self.stopped = f"time budget {self.total_s:.0f} s used up"
            if self.stopped:
                self._record(topic, question, options, default, fallback=f"budget: {self.stopped}")
                return None
            images = photos[: self.max_photos] if photos and self.wants_photos() else []
            prompt = (f"Decision: {topic}\nQuestion: {question}\nOptions: {', '.join(options)}\n"
                      f"Script's own choice without AI: {default or '-'}\nMeasured: {context_text}")
            if images:
                prompt += f"\n{len(images)} photo(s) of the place are attached (persons / screens are blurred)."
            if self.user_block:
                prompt += f"\n{self.user_block}"
            reason = self._cost_block(prompt, images)
            if reason:
                self.stopped = f"cost limit: {reason}"
                self._record(topic, question, options, default, fallback=self.stopped)
                return None
            while True:
                remaining = max(1.0, min(self.question_s, self.total_s - self.spent_s))
                started = awake.clock()
                try:
                    text, usage = self._call(prompt, images, remaining)
                    break
                except Exception as caught:  # noqa: BLE001 - provider error / timeout: fallback
                    error = caught
                self.spent_s += awake.clock() - started
                if self._wait_for_limit(error):
                    continue  # the same question again
                kind = "timeout" if isinstance(error, (FutureTimeout, TimeoutError)) or "timeout" in type(error).__name__.lower() else "error"
                self._record(topic, question, options, default, fallback=f"{kind}: {type(error).__name__}: {error}"[:300],
                             seconds=awake.clock() - started, photos=len(images))
                return None
            seconds = awake.clock() - started
            self.spent_s += seconds
            cost = self._add_cost(usage)
            answer = _parse_answer(text, options)
            if answer is None:
                self._record(topic, question, options, default, fallback=f"bad answer: {str(text)[:160]!r}",
                             seconds=seconds, photos=len(images), cost=cost)
                self._cache[key] = None
                return None
            self._record(topic, question, options, default, answer=answer, seconds=seconds, photos=len(images), cost=cost)
            self._cache[key] = answer["choice"]
            return answer["choice"]

    def _wait_for_limit(self, error: Exception) -> bool:
        """True when the used-up limit of the subscription was waited for (its time is no time of the questions)."""
        from samcloud.assistant import limit_wait

        result = limit_wait.wait(self.project_dir, limit_wait.reset_of(error), scope=self.scope, log=self.log or LOGGER.info,
                                 tick=self.tick, cancelled=self.cancel_check)
        if result is not None and self.tick is not None:
            self.tick("")
        return result is not None and result.resumed

    def _cost_block(self, prompt: str, images: list[bytes]) -> str | None:
        from samcloud.assistant.costs import CostLedger, check_limits, estimate_request_cost, price_for

        if self._price is None:
            self._price = (price_for(self.model, self.settings),)
        chars = len(SYSTEM_PROMPT) + len(prompt) + 6400 * len(images)  # ~1600 tokens per photo
        estimate = estimate_request_cost(chars, MAX_ANSWER_TOKENS, self._price[0])
        return check_limits(self.settings, estimate, CostLedger(self.project_dir), provider=getattr(self.provider, "name", None),
                            model=self.model)

    def _add_cost(self, usage: Any) -> float | None:
        from samcloud.assistant.costs import UNLIMITED_PROVIDERS, CostLedger, cost_of

        cost = cost_of(usage, self._price[0] if self._price else None) if usage is not None else None
        if cost is None:
            return None
        self.cost_usd = (self.cost_usd or 0.0) + cost
        if getattr(self.provider, "name", "") not in UNLIMITED_PROVIDERS and cost > 0:
            try:
                CostLedger(self.project_dir).add(cost)
            except OSError as error:
                LOGGER.warning("advisor: cost ledger not written (%s)", type(error).__name__)
        return round(cost, 6)

    def _call(self, prompt: str, images: list[bytes], timeout: float) -> tuple[str, Any]:
        """(answer text, usage) of one request, abandoned ``WATCHDOG_GRACE_S`` after ``timeout``."""
        provider, model = self.provider, self.model

        def request() -> tuple[str, Any]:
            if images and getattr(provider, "name", "") == "claude_code" and hasattr(provider, "run_agent"):
                # the subscription's plain chat is text only: the photos come back as the result of one tool call
                from samcloud.assistant.providers.base import ToolSpec

                spec = ToolSpec(PHOTO_TOOL, "Returns the photos of the place in question.", {"type": "object", "properties": {}})
                run = provider.run_agent(SYSTEM_PROMPT, prompt + f"\nCall the tool {PHOTO_TOOL} once to see the photos, then answer.",
                                         [spec], lambda _call: ((f"{len(images)} photo(s)", list(images)), False), model=model,
                                         timeout=timeout, max_turns=3)
                return run.text, run.usage
            from samcloud.assistant.providers.base import ChatMessage

            messages = [ChatMessage("system", SYSTEM_PROMPT), ChatMessage("user", prompt, images=list(images))]
            response = provider.chat(messages, [], model=model, max_tokens=MAX_ANSWER_TOKENS, timeout=timeout)
            return str(response.message.content or ""), response.usage

        future: Future = Future()

        def run() -> None:
            try:
                future.set_result(request())
            except BaseException as error:  # noqa: BLE001 - handed to the waiting script
                future.set_exception(error)

        threading.Thread(target=run, name="advisor", daemon=True).start()  # daemon: a hung provider never blocks process exit
        try:
            return future.result(timeout=timeout + WATCHDOG_GRACE_S)
        except FutureTimeout:
            cancel = getattr(provider, "cancel", None)
            if callable(cancel):
                try:
                    cancel()
                except Exception:  # noqa: BLE001
                    pass
            raise

    def _record(self, topic: str, question: str, options: Sequence[str], default: str | None, *,
                answer: dict[str, Any] | None = None, fallback: str = "", seconds: float = 0.0, photos: int = 0,
                cost: float | None = None) -> None:
        entry: dict[str, Any] = {"topic": topic, "question": str(question)[:300], "options": list(options), "default": default,
                                 "seconds": round(float(seconds), 2), "photos": photos, "cost_usd": cost}
        if answer is not None:
            entry.update(answer, used=True, changed=answer["choice"] != default)
        else:
            entry.update(choice=None, used=False, changed=False, fallback=fallback)
        self.entries.append(entry)
        LOGGER.info("advisor %s: %s -> %s", topic, options, entry.get("choice") or f"fallback ({fallback})")

    # ------------------------------------------------------------------------------------------------- report
    def counts(self) -> dict[str, int]:
        asked = [entry for entry in self.entries if not str(entry.get("fallback", "")).startswith("budget")]
        return {"questions": len(asked), "used": sum(bool(entry.get("used")) for entry in self.entries),
                "changed": sum(bool(entry.get("changed")) for entry in self.entries),
                "fallback": sum(not entry.get("used") for entry in self.entries)}

    def summary_line(self) -> str:
        counts = self.counts()
        cost = "Kosten unbekannt" if self.cost_usd is None else f"Kosten ${self.cost_usd:.2f}"
        if getattr(self.provider, "name", "") == "claude_code" and self.cost_usd is not None:
            cost += " (API-Äquivalent, Abo)"
        line = (f"{SUMMARY_MARKER} ({getattr(self.provider, 'name', '-')}, {self.model or '-'}): {counts['questions']} Fragen, "
                f"{counts['used']} übernommen ({counts['changed']} anders als die Heuristik), {counts['fallback']} Fallback, "
                f"{cost}, {self.spent_s:.0f} s")
        return line + (f" · gestoppt: {self.stopped}" if self.stopped else "")

    def write_report(self) -> Path | None:
        name = re.sub(r"[^\w.-]", "_", self.scope)  # a level id never escapes the reports folder
        path = self.project_dir / "reports" / f"ai_advisor_{name}.json"
        data = {"scope": self.scope, "provider": getattr(self.provider, "name", None), "model": self.model,
                "finished_at": datetime.now(timezone.utc).isoformat(), **self.counts(), "cost_usd": self.cost_usd,
                "seconds": round(self.spent_s, 2), "stopped": self.stopped, "summary": self.summary_line(), "entries": self.entries,
                **({"notes_left_out": self.notes_left_out} if self.notes_left_out else {})}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
            return path
        except OSError as error:
            LOGGER.warning("advisor: report not written (%s)", error)
            return None


def build_advisor(project_dir: Path | str, scope: str, *, ai_review: bool | None = None, provider: str | None = None,
                  model: str | None = None, log: Callable[[str], None] | None = None, frame: Any = None,
                  cancel_check: Callable[[], bool] | None = None,
                  tick: Callable[[str], None] | None = None) -> tuple[Advisor | None, str]:
    """(advisor, "") when the co-decision is on for this run, else (None, reason).  Never raises."""
    try:
        forced = _flag(os.environ.get(ENV_CODECIDE))
        if forced is False:
            return None, f"{ENV_CODECIDE}=0"
        if forced is None and os.environ.get("PYTEST_CURRENT_TEST"):
            return None, "inside a test run"
        from samcloud.dxf.ai_review import check_active, project_override, resolve_settings, run_override

        override = True if forced else run_override(ai_review, project_dir)
        if override is False:
            return None, "AI review off for this run"
        settings = resolve_settings(ai_review=override, provider=provider, model=model, project_dir=project_dir)
        if settings is None:
            return None, "assistant unavailable"
        co_decide = project_override(project_dir).get("co_decide")
        if not forced and not (co_decide if co_decide is not None else bool(getattr(settings, "co_decide", True))):
            return None, "co_decide off"
        active, reason = check_active(True if forced else override, settings)
        if not active:
            return None, reason or "AI review not active"
        from samcloud.assistant.credentials import load_ai_credentials
        from samcloud.assistant.providers.base import get_provider
        from samcloud.assistant.settings import automatic_opus, effective_model

        name = str(settings.provider)
        creds = load_ai_credentials()
        chosen = effective_model(settings, creds, network=automatic_opus(name, settings.model))
        adapter = get_provider(name, settings, creds)
        if name == "claude_code":
            adapter.allow_extra_usage = False
        return Advisor(project_dir, scope, settings, adapter, model=chosen, log=log, frame=frame, cancel_check=cancel_check,
                       tick=tick), ""
    except Exception as error:  # noqa: BLE001 - no advisor: every script decides as before
        return None, f"{type(error).__name__}: {error}"


@contextmanager
def codecide_run(project_dir: Path | str, scope: str, *, ai_review: bool | None = None, provider: str | None = None,
                 model: str | None = None, log: Callable[[str], None] | None = None, frame: Any = None,
                 cancel_check: Callable[[], bool] | None = None, tick: Callable[[str], None] | None = None) -> Iterator[Advisor | None]:
    """Make the run's advisor :func:`current` for the block; afterwards write its report and log its summary line."""
    advisor, reason = build_advisor(project_dir, scope, ai_review=ai_review, provider=provider, model=model, log=log, frame=frame,
                                    cancel_check=cancel_check, tick=tick)
    if advisor is None:
        LOGGER.info("advisor: AI co-decision off (%s)", reason)
        yield None
        return
    try:
        with using(advisor):
            yield advisor
    finally:
        if advisor.entries:
            advisor.write_report()
            line = advisor.summary_line()
            try:
                (log or LOGGER.info)(line)
            except Exception:  # noqa: BLE001
                LOGGER.info(line)


@contextmanager
def using(advisor: Advisor | None) -> Iterator[Advisor | None]:
    """Make ``advisor`` current for the block (tests, callers that build their own advisor)."""
    if advisor is None:
        yield None
        return
    with _LOCK:
        _ACTIVE.append(advisor)
    try:
        yield advisor
    finally:
        with _LOCK:
            if advisor in _ACTIVE:
                _ACTIVE.remove(advisor)


__all__ = ["Advisor", "ENV_CODECIDE", "build_advisor", "codecide_run", "current", "resolve", "using"]
