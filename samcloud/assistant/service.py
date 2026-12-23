# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Service API of the AI assistant for the UI (package D only calls this module).

One :class:`AssistantService` per (project, level).  The pending proposal is kept per (project, level) at module
level, so a new service instance (e.g. another page or a reload) sees the same proposal.  ``ask`` may run while a
DXF/IFC job runs; ``accept`` / ``undo`` raise :class:`~samcloud.assistant.history.HistoryError` with the key
``assistant.history.locked`` right away when the history lock is held (e.g. by the job runner re-applying edits).
Re-exporting DXF/IFC after ``accept`` / ``undo`` is done by the UI through the existing job runner.

The project type is a domain (:func:`samcloud.assistant.domains.registry.domain_for`): availability, selection, outlines,
preview, tools, QA and the export jobs come from it, so indoor and outdoor levels plug in their own model.  Without a
matching domain the indoor plan helpers are used (phase 1 behaviour) and :attr:`AssistantService.unsupported_reason` says
why the level cannot be edited.

Writes: ``ask`` appends to ``chat.json`` and, when ``edits.json`` exists, may run
:func:`~samcloud.assistant.history.ensure_applied` (the pipeline re-apply hook, which can rewrite ``plan_model.json``
after a recompute) before the turn.  :func:`~samcloud.assistant.agent.run_turn` itself never writes the plan;
only ``accept`` and ``undo`` change ``plan_model.json`` / ``edits.json`` -- and, with full control (resolved tool tier
``"full"`` of any domain), ``ask`` itself: a proposal that passed the domain's QA is stored in the history right away
(``TurnResult.applied`` / ``edit_id``; undo as usual); the UI then starts the same exports as after an accept.

``ask`` resolves the same per-project choice as the automatic review (provider / model / effort / chat_photos /
apply_mode of ``settings.workflow.ai_review``) through :func:`samcloud.dxf.ai_review.resolve_settings`.  The project's
``apply_mode`` decides whether a passed proposal is applied directly (``"yes"``), kept pending (``"no"``) or applied
only when it is measurably better (``"auto"``, :mod:`samcloud.assistant.auto_apply`: no regression of realism and
hygiene and either better realism or an explicit rename / type / delete wish; otherwise it stays pending with the
reason and the numbers in ``TurnResult.auto``); without one the legacy tool-tier behaviour stays.

After a change was applied the user can say "better" / "not better" (:meth:`AssistantService.feedback`): "not better"
undoes it and stores a negative lesson, "better" counts the wish's lesson as helped; both are kept on the edit record
(``feedback``) and, when the edit maps to a helper-script slot, recorded as a signal for that slot.

The chat continues the automatic review's persistent session of the level when the provider can resume it (same
Claude subscription model, compatible tools), else it starts with the review's compact summary
(:mod:`samcloud.assistant.review_session`).
"""

from __future__ import annotations

import copy
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from samcloud.app.i18n import current_language, t, translate_or
from samcloud.assistant import user_photos
from samcloud.assistant.agent import TurnResult, run_turn
from samcloud.assistant.chat_store import ChatStore
from samcloud.assistant.domains.base import (
    TIER_ELEMENTS,
    TIER_FULL,
    AssistantDomain,
    UnavailableDomain,
)
from samcloud.assistant.history import (
    _THREAD_LOCK,
    History,
    HistoryError,
    ensure_applied,
    history_locked,
)
from samcloud.assistant.paths import assistant_dir

LOGGER = logging.getLogger(__name__)

HISTORY_FOR_MODEL = 6  # previous chat messages sent with a new question


@dataclass
class _Pending:
    result: TurnResult
    prompt: str
    provider: str
    model: str
    photos: list[str] = field(default_factory=list)


_PENDING: dict[tuple[str, str], _Pending] = {}
_ASK_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_STATE_LOCK = threading.Lock()


def _key(project: Path, level_id: str) -> tuple[str, str]:
    try:
        resolved = str(project.resolve())
    except OSError:
        resolved = str(project)
    return resolved, str(level_id)


def _level_lock(key: tuple[str, str]) -> threading.Lock:
    """Held while the assistant works on a level (a question or collected requests)."""
    with _STATE_LOCK:
        return _ASK_LOCKS.setdefault(key, threading.Lock())


def retire_level(project: Path | str, level_id: str) -> None:
    """Put the assistant files of a deleted storey (edits, requests, chat) aside: a later storey with the same id must not
    get them.  They are kept in ``products/assistant/deleted/``.  Raises :class:`HistoryError` while they are in use."""
    key = _key(Path(project), level_id)
    lock = _level_lock(key)
    if not lock.acquire(blocking=False):
        raise HistoryError(t("assistant.agent.busy"), key="assistant.agent.busy")
    try:
        from samcloud.dxf.jobs import replace_with_retry

        folder = assistant_dir(project, level_id)
        with _THREAD_LOCK:  # no writer of this process is in there
            if folder.is_dir():
                target = folder.parent / "deleted" / f"{level_id}_{time.time_ns()}"
                target.parent.mkdir(exist_ok=True)
                try:
                    replace_with_retry(folder, target)
                except OSError as error:  # another process reads or writes a file in it
                    raise HistoryError(t("assistant.history.locked"), key="assistant.history.locked") from error
        _PENDING.pop(key, None)
    finally:
        lock.release()


def _with_model(settings: Any) -> Any:
    """Keep the Claude selection unresolved until a chat turn actually starts."""
    from samcloud.assistant.settings import CLAUDE_PROVIDERS, provider_default_model

    if (
        not str(getattr(settings, "model", "") or "").strip()
        and getattr(settings, "provider", "") in (*CLAUDE_PROVIDERS, "other")
    ):
        settings.model = provider_default_model(settings.provider, settings)
    return settings


def _resolved_settings(project: Path) -> Any:
    """The settings of a chat turn with the same per-project choice as the automatic review.

    Tries :func:`samcloud.dxf.ai_review.resolve_settings` (provider / model / effort / chat_photos / apply_mode of the
    project's ``settings.workflow.ai_review``), falls back to the user's global settings when that module is missing or
    returns nothing.  Never raises; may return None when even the global settings cannot be read.
    """
    try:
        from samcloud.dxf.ai_review import resolve_settings

        settings = resolve_settings(project_dir=project)
    except Exception as error:  # noqa: BLE001 - the review module may be absent or broken
        LOGGER.info(
            "assistant: project review settings unavailable (%s)", type(error).__name__
        )
        settings = None
    if settings is None:
        try:
            from samcloud.assistant.settings import load_settings

            settings = load_settings()
        except Exception as error:  # noqa: BLE001 - never raise from here
            LOGGER.info(
                "assistant: global settings unavailable (%s)", type(error).__name__
            )
            settings = None
    return _with_model(settings)


def _r(value: float) -> float:
    return float(round(float(value), 3))


# indoor plan helpers (kept under their phase 1 names; the implementation lives in the indoor domain)
def _outline(plan: Any, kind: str, element_id: str) -> Any:
    from samcloud.assistant.domains.indoor import outline_ring

    return outline_ring(plan, kind, element_id)


def _z_range(plan: Any, kind: str, element_id: str) -> Any:
    from samcloud.assistant.domains.indoor import height_range

    return height_range(plan, kind, element_id)


def _selection_for(plan: Any, kind: str, plan_id: str) -> dict[str, Any]:
    from samcloud.assistant.domains.indoor import selection_for

    return selection_for(plan, kind, plan_id)


def _current_model(domain: AssistantDomain) -> Any:
    """The domain's model on disk; None for a domain that has none (an unavailable project type)."""
    if isinstance(domain, UnavailableDomain):
        return None
    return domain.current_model()


class _NoDomain(UnavailableDomain):
    """Stand-in for a level no domain can edit and that is no indoor plan (e.g. outdoor without environment chain):
    every query is empty, nothing falls back to the indoor plan."""

    def __init__(
        self,
        project: Path | str,
        level_id: str,
        *,
        mode: str | None = None,
        reason: str | None = None,
    ) -> None:
        super().__init__(project, level_id, mode=mode)
        if reason:
            self.reason_key = reason


class AssistantService:
    """Everything the UI needs from the assistant for one project level."""

    def __init__(
        self, project: Path | str, level_id: str, *, mode: str | None = None
    ) -> None:
        self.project = Path(project)
        self.level_id = str(level_id)
        self.mode = mode  # project mode of the page ("indoor" / "outdoor"), None = derived from the level
        self._key = _key(self.project, self.level_id)
        self.last_accept: Any = (
            None  # history.AcceptReport of the last accept of this instance
        )
        self._domain: AssistantDomain | None = None
        self._domain_resolved = False
        self._queue: Any = None

    # ---------------------------------------------------------------------------------------------------- domain
    def _resolve_domain(self) -> AssistantDomain | None:
        from samcloud.assistant.domains.registry import domain_for

        try:
            self._domain = domain_for(self.project, self.level_id, mode=self.mode)
        except Exception as error:  # noqa: BLE001 - a broken registry means "no domain"
            LOGGER.warning(
                "assistant: project type not recognised (%s)", type(error).__name__
            )
            self._domain = None
        self._domain_resolved = True
        return self._domain

    @property
    def domain(self) -> AssistantDomain | None:
        """The domain of this level (looked up again by :meth:`is_available`), None when the project is not supported."""
        if not self._domain_resolved:
            self._resolve_domain()
        return self._domain

    def _work_domain(self) -> AssistantDomain:
        """The domain for selection / preview / history: the level's domain when it is available; otherwise the indoor
        plan (phase 1 behaviour) only when the registry says indoor / no plan -- an outdoor level (environment chain, or
        an outdoor project without it) never falls back to the indoor plan model."""
        from samcloud.assistant.domains.registry import (
            REASON_NO_PLAN,
            reason_without_domain,
        )

        domain = self.domain
        if domain is not None and domain.availability()[0]:
            return domain
        if domain is not None and str(domain.kind) != "indoor":
            return domain  # e.g. the outdoor domain while it cannot edit this level: empty answers, no indoor fallback
        if (
            domain is None
            and reason_without_domain(self.project, self.level_id, mode=self.mode)
            != REASON_NO_PLAN
        ):
            return _NoDomain(
                self.project,
                self.level_id,
                mode=self.mode,
                reason=reason_without_domain(
                    self.project, self.level_id, mode=self.mode
                ),
            )
        from samcloud.assistant.domains.indoor import IndoorDomain

        return IndoorDomain(self.project, self.level_id, mode=self.mode)

    @property
    def domain_kind(self) -> str | None:
        """``"indoor"`` / ``"outdoor"`` / ... of the level's domain, None when no domain matches."""
        domain = self.domain
        return None if domain is None else str(domain.kind)

    @property
    def unsupported_reason(self) -> str | None:
        """i18n key why the project level cannot be edited (no domain or domain unavailable), else None."""
        from samcloud.assistant.domains.registry import reason_without_domain

        domain = self._resolve_domain()
        if domain is None:
            return reason_without_domain(self.project, self.level_id, mode=self.mode)
        available, reason = domain.availability()
        return None if available else (reason or "assistant.agent.no_plan")

    @property
    def tool_tier(self) -> str:
        """The tool tier the next turn uses (``"elements"`` / ``"full"``): full control from the settings, if the domain
        supports it."""
        from samcloud.assistant.domains.registry import resolve_tier
        from samcloud.assistant.settings import load_settings

        try:
            settings = load_settings()
        except Exception:  # noqa: BLE001 - unreadable settings = default tier
            return TIER_ELEMENTS
        return resolve_tier(self.domain, settings)

    def export_actions(self, after: str = "accept") -> list[str]:
        """Page job actions that update DXF / IFC after ``"accept"`` / ``"undo"`` (started with ``assistant=True``)."""
        return list(self._work_domain().export_actions(after))

    def view_frame(self) -> dict[str, Any]:
        """``{"units_per_metre", "floor_z", ...}`` of the level's model for the 2D canvas and the IFC viewer; extra keys
        of the domain (e.g. ``origin_offset`` / ``crs`` outdoors) are passed through unchanged."""
        frame = dict(self._work_domain().view_frame() or {})
        frame.setdefault("units_per_metre", 1.0)
        frame.setdefault("floor_z", None)
        return frame

    @property
    def last_accept_report(self) -> Any:
        """``AcceptReport(edit_id, rebased {old id: new id}, notes)`` of the last ``accept`` of this instance (None before);
        a non-empty ``rebased`` means the proposal was re-applied on a recomputed plan with new ids (e.g. O002 -> O001)."""
        return self.last_accept

    # ---------------------------------------------------------------------------------------------------- status
    def is_available(self) -> tuple[bool, str | None]:
        """(True, None) when enabled, configured, a model is chosen and the level's domain can edit it (indoor: the
        level has a plan_model); else the reason key (settings reasons first, then the domain's)."""
        from samcloud.assistant.credentials import load_ai_credentials
        from samcloud.assistant.settings import is_configured

        try:
            settings = _resolved_settings(self.project)
            creds = load_ai_credentials()
        except Exception as error:  # noqa: BLE001 - broken settings = not available
            LOGGER.info("assistant: settings unreadable (%s)", type(error).__name__)
            return False, "assistant.agent.not_configured"
        if settings is None:
            return False, "assistant.agent.not_configured"
        if not settings.enabled:
            return False, "assistant.agent.disabled"
        if not is_configured(settings, creds):
            return False, "assistant.agent.not_configured"
        if not settings.model.strip():
            return False, "assistant.agent.no_model"
        reason = self.unsupported_reason
        if reason is not None:
            return False, reason
        return True, None

    def model_path(self) -> Path | None:
        """The level's model file (indoor ``plan_model.json``, outdoor the domain's model), None when the level has no
        editable domain."""
        try:
            backend = self._work_domain().history_backend()
        except NotImplementedError:
            return None
        return Path(backend.model_path(self.project, self.level_id))

    def model(self) -> Any:
        """The level's model on disk (with the accepted edits), through its domain."""
        return self._work_domain().current_model()

    @property
    def plan_path(self) -> Path:
        """Indoor-compatible alias: ``plan_model.json`` of the level (see :meth:`model_path` for any domain)."""
        from samcloud.assistant.paths import plan_model_path

        return plan_model_path(self.project, self.level_id)

    def plan(self) -> Any:
        """Indoor-compatible alias: the plan on disk (with the accepted edits); see :meth:`model` for any domain."""
        from samcloud.bim.plan_model import load_plan_model

        return load_plan_model(self.plan_path)

    # -------------------------------------------------------------------------------------------------- selection
    def hit_test(self, x: float, y: float) -> dict[str, Any]:
        """Element under a click at plan metres (x, y), else ``{"type": "point", "x", "y"}``."""
        return self._work_domain().hit_test(float(x), float(y))

    def selection_from_global_id(
        self, global_id: str, point: list[float] | None = None
    ) -> dict[str, Any]:
        """Selection of an IFC pick: the plan element of ``global_id``, else a point (plan metres) when given, else
        ``{"type": "unknown", "global_id": ...}``."""
        return self._work_domain().selection_from_global_id(str(global_id or ""), point)

    def chip_label(self, sel: dict[str, Any]) -> str:
        if sel.get("type") == "missing":
            from samcloud.assistant.markings import chip_label

            return chip_label(sel, current_language(), self.view_frame().get("origin_offset"))
        return self._work_domain().chip_label(sel, current_language())

    def global_ids_for(self, selections: list[dict[str, Any]]) -> list[str]:
        """IFC GlobalIds of the selected elements (points and unknown ids are skipped), for the IFC highlight."""
        return self._work_domain().global_ids_for(list(selections or []))

    def outlines_for(self, selections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """2D highlight shapes of selections in plan metres for the DXF overlay: ``{"id", "ring"}`` for elements with an
        outline (elements that no longer exist are skipped) and ``{"point": [x, y]}`` for point selections."""
        items: list[dict[str, Any]] = []
        domain = None
        model = None
        for sel in selections or []:
            if not isinstance(sel, dict):
                continue
            if sel.get("type") in ("point", "missing"):
                missing = {"missing": True} if sel["type"] == "missing" else {}
                try:
                    if sel.get("ring"):
                        items.append({"ring": sel["ring"], **missing})
                    else:
                        items.append({"point": [_r(sel["x"]), _r(sel["y"])], **missing})
                except (KeyError, TypeError, ValueError):
                    continue
            elif sel.get("type") == "element" and sel.get("id"):
                if domain is None:
                    domain = self._work_domain()
                    model = _current_model(domain)
                for ring in domain.outline(sel, model):
                    if ring:
                        items.append({"id": str(sel["id"]), "ring": ring})
        return items

    def refresh_selections(
        self, selections: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Selections re-read from the current plan (new labels / widths after an accept or undo); elements that no
        longer exist are dropped, point selections are kept."""
        domain = None
        model = None
        fresh: list[dict[str, Any]] = []
        for sel in selections or []:
            if not isinstance(sel, dict):
                continue
            if sel.get("type") == "element" and sel.get("id"):
                if domain is None:
                    domain = self._work_domain()
                    model = _current_model(domain)
                updated = domain.refresh_selection(sel, model)
                if updated is not None and updated.get("type") == "element":
                    fresh.append(updated)
            elif sel.get("type") == "point":
                fresh.append(dict(sel))
        return [*fresh, *self.markings()]

    # ----------------------------------------------------------------------------------- markings of missing things
    def markings(self) -> list[dict[str, Any]]:
        """The user's open markings of this level (stored in ``edits.json``, so they are there after a new run)."""
        try:
            return self._history().open_markings()
        except (HistoryError, OSError, ValueError, NotImplementedError) as error:
            LOGGER.info("assistant: markings unreadable (%s)", type(error).__name__)
            return []

    def _history(self) -> History:
        return History.load(self.project, self.level_id, self._backend())

    def add_marking(self, x: float, y: float, z: float | None = None, *, ring: Any = None, kind: str | None = None,
                    what: str = "", view: str = "plan") -> dict[str, Any]:
        """Store "something is missing here" at domain metres (x, y); ``z`` = the clicked absolute height in the same
        frame, None = the click has no height (then the storey floor, outdoors the terrain).  Raises ``ValueError``."""
        from samcloud.assistant.markings import new_marking

        frame = self.view_frame()
        offset = frame.get("origin_offset")
        source = "clicked"
        if offset is not None:  # outdoors: absolute heights (LN02)
            if z is None:
                source, z = "terrain", self._terrain(float(x), float(y))
            height = float(z) + float(offset[2])
        elif z is None:
            source, height = "floor", 0.0
        else:
            height = float(z) - float(frame.get("floor_z") or 0.0)
        return self._history().add_marking(
            new_marking(x, y, height, z_source=source, ring=ring, kind=kind, what=what, view=view)
        )

    def _terrain(self, x: float, y: float) -> float:
        import numpy as np

        try:
            from samcloud.assistant.domains.outdoor_edits import surface_heights

            domain = self._work_domain()
            height = float(surface_heights(domain.current_model(), domain.support(), np.asarray([[x, y]]))[0])
        except Exception as error:  # noqa: BLE001 - a place without terrain keeps the height of the origin
            LOGGER.info("assistant: terrain height unknown (%s)", type(error).__name__)
            return 0.0
        return height if np.isfinite(height) else 0.0

    def remove_marking(self, marking_id: str) -> None:
        self._history().remove_marking(marking_id)

    def candidates(self, element_ids: list[str]) -> list[dict[str, Any]]:
        """Selections of the elements the assistant asks back about (unknown ids are left out)."""
        domain = self._work_domain()
        kinds = {str(row.get("id")): str(row.get("kind") or row.get("type") or "") for row in domain.element_list()}
        found = [domain.refresh_selection({"type": "element", "kind": kinds[item], "id": item}, None)
                 for item in element_ids if item in kinds]
        return [item for item in found if item is not None]

    def place_photos(self, selection: dict[str, Any], limit: int = 6) -> list[dict[str, Any]]:
        """Project photos that see a marked place, a point or an element, best first: ``[{"view", "distance_m",
        "jpeg"}]`` (persons pixelated)."""
        marking = self._place_of(selection)
        if marking is None:
            return []
        from samcloud.assistant.markings import rectangle
        from samcloud.assistant.photos import area_photos, site_element_photos

        x, y, z = float(marking["x"]), float(marking["y"]), float(marking["z"])
        half = 0.5
        ring = marking.get("ring") or rectangle(x - half, y - half, x + half, y + half)
        z_range = (z - half, z + half) if marking.get("z_source") == "clicked" else (z, z + 2.2)
        offset = self.view_frame().get("origin_offset")
        if offset is None:
            plan = self.model()
            upm = float(plan.units_per_metre or 1.0)
            found = area_photos(self.project, plan, [[px * upm, py * upm] for px, py in ring], z_range, max_images=limit)
        else:
            shifted = [[px + float(offset[0]), py + float(offset[1])] for px, py in ring]
            found = site_element_photos(self.project, shifted, z_range, max_images=limit)
        return [
            {"view": str(view.get("view")), "distance_m": view.get("distance_m"), "jpeg": image}
            for view, image in zip(found.get("views") or [], found.get("images") or [])
        ]

    def _place_of(self, selection: dict[str, Any]) -> dict[str, Any] | None:
        """A selection as the place :meth:`place_photos` looks at."""
        if selection.get("type") == "missing":
            return selection
        outdoor = self.view_frame().get("origin_offset") is not None
        if selection.get("type") == "point":
            x, y = float(selection["x"]), float(selection["y"])
            ground = self._terrain(x, y) + float(self.view_frame()["origin_offset"][2]) if outdoor else 0.0
            return {"x": x, "y": y, "z": ground, "z_source": "floor"}
        shapes = self.outlines_for([selection])
        if not shapes:
            return None
        ring = shapes[0]["ring"]
        xs, ys = [float(p[0]) for p in ring], [float(p[1]) for p in ring]
        x, y = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
        ground = self._terrain(x, y) + float(self.view_frame()["origin_offset"][2]) if outdoor else 0.0
        return {"x": x, "y": y, "z": ground, "z_source": "floor", "ring": [[float(p[0]), float(p[1])] for p in ring]}

    # ------------------------------------------------------------------------------------------------- own photos
    def add_photo(self, data: bytes) -> str:
        """Store one of the user's photos (small, without metadata); raises ``user_photos.PhotoError``."""
        from samcloud.assistant import user_photos

        return user_photos.add(self.project, data)

    def remove_photo(self, photo_id: str) -> bool:
        """Delete a photo that was attached but never sent; one that the history refers to stays."""
        return user_photos.remove(self.project, photo_id)

    def remove_unsent_photos(self, keep: set[str]) -> int:
        """Delete attached photos that were never sent (older than a day, not in ``keep``)."""
        from samcloud.assistant import user_photos

        return user_photos.remove_unsent(self.project, keep)

    def photos_seen(self) -> bool:
        """Whether the chosen model gets attached photos (its settings and what the provider says about the model)."""
        from samcloud.assistant.credentials import load_ai_credentials
        from samcloud.assistant.providers import get_provider
        from samcloud.assistant.settings import effective_model, images_allowed, photos_wanted

        settings = _resolved_settings(self.project)
        settings.text_only = not photos_wanted(settings, "chat_photos")
        if settings.text_only:
            return False
        info = get_provider(settings.provider, settings, load_ai_credentials()).model_info(effective_model(settings))
        return bool(images_allowed(settings, getattr(info, "supports_images", None)))

    def photos_leave_computer(self) -> bool:
        """True unless the chosen AI runs on this computer (decided by the address it is asked at)."""
        from samcloud.assistant.credentials import load_ai_credentials
        from samcloud.assistant.providers.ollama import is_local_url, known_remote
        from samcloud.assistant.settings import DEFAULT_OLLAMA_URL, effective_model

        settings = _resolved_settings(self.project)
        if settings is None:
            return True
        if settings.provider != "ollama":
            return bool(settings.is_cloud)
        url = load_ai_credentials().get("ollama_url") or settings.ollama_url_default or DEFAULT_OLLAMA_URL
        # a local Ollama passes its "...:cloud" / "...-cloud" models and their aliases on to a remote service
        model = effective_model(settings)
        return not is_local_url(url) or model.lower().endswith((":cloud", "-cloud")) or known_remote(url, model) is True

    # -------------------------------------------------------------------------------------------------------- ask
    def _ask_lock(self) -> threading.Lock:
        return _level_lock(self._key)

    def ask(
        self,
        prompt: str,
        selection: list[dict[str, Any]],
        *,
        allow_manual: bool = False,
        photos: list[str] | None = None,
        photo_views: dict[str, dict[str, Any]] | None = None,
        locate: bool = False,
    ) -> TurnResult:
        """Run one assistant turn; the question and the answer are appended to chat.json.  A new proposal replaces the
        pending one; a turn without proposal keeps nothing pending.

        Before the turn, when ``edits.json`` exists, the accepted edits are re-applied if the pipeline recomputed the plan
        (``ensure_applied``, may write ``plan_model.json``); the turn itself (``run_turn``) never writes the plan.
        ``photos``: ids of own photos (:meth:`add_photo`) that go with the question; ``photo_views``: for
        those that are project photos the row of :meth:`place_photos` (``view``, ``distance_m``).  ``locate``: guided question without a
        selection; the assistant looks for the element itself and may ask back (``TurnResult.asked``).
        Returns ``error_kind="busy"`` (pending unchanged) while another question of this level is running."""
        from samcloud.assistant.credentials import redact

        prompt = redact(str(prompt or ""))
        available, reason = self.is_available()
        if not available:
            result = TurnResult(
                error=t(reason or "assistant.agent.not_configured"),
                error_kind="unavailable",
            )
            result.reply = result.error or ""
            return result
        lock = self._ask_lock()
        if not lock.acquire(blocking=False):
            result = TurnResult(error=t("assistant.agent.busy"), error_kind="busy")
            result.reply = result.error or ""
            return result
        try:
            settings, mode, creds = self._turn_settings()
            store = ChatStore(self.project, self.level_id)
            previous = store.load()[-HISTORY_FOR_MODEL:]
            domain = self._work_domain()
            self._reapply_edits(domain)
            selection = [
                dict(sel) for sel in (selection or []) if isinstance(sel, dict)
            ]
            markings = [sel for sel in selection if sel.get("type") == "missing"]
            elements = [sel for sel in selection if sel.get("type") != "missing"]
            labels = [self.chip_label(sel) for sel in selection]
            photo_ids = [item for item in photos or [] if user_photos.path_of(self.project, item)][: user_photos.MAX_PHOTOS]
            question_meta: dict[str, Any] = {
                "selection": labels,
                "provider": settings.provider,
                "model": settings.model,
            }
            if photo_ids:
                question_meta["photos"] = photo_ids
            store.append("user", prompt, question_meta)
            asked: dict[str, Any] = {}
            extra = self._question_extras(markings, photo_ids, photo_views or {}, labels, locate, asked, allow_manual)
            from samcloud.assistant.domains.registry import resolve_tier

            tier = resolve_tier(domain, settings)
            session = self._chat_session(settings)
            result = run_turn(
                project=self.project,
                level_id=self.level_id,
                prompt=prompt,
                selection=elements,
                settings=settings,
                creds=creds,
                allow_manual=allow_manual,
                history_messages=previous,
                domain=domain,
                tier=tier,
                session=session,
                **extra,
            )
            result.tier = tier
            result.asked = asked
            if photo_ids and not result.images_seen and result.error is None:
                result.notes = [t("assistant.photo.not_seen", model=settings.model), *result.notes]
            self._remember_session(settings, session, result)
            applied_directly = False
            if mode == "yes" or (not mode and tier == TIER_FULL):
                self._apply_directly(result, prompt, domain, photo_ids)
                applied_directly = bool(result.applied)
            elif mode == "auto" and result.proposal is not None and not result.applied:
                self._apply_auto(result, prompt, domain, photo_ids)
                applied_directly = bool(result.applied)
            meta = {
                "tools": result.tool_log,
                "cost_usd": result.cost_usd,
                "provider": result.provider,
                "model": result.model,
                "input_tokens": result.usage.input_tokens,
                "output_tokens": result.usage.output_tokens,
                "error_kind": result.error_kind,
                "changes": len(result.summary),
                "qa_ok": None if result.qa is None else result.qa.ok,
                "needs_confirmation": result.needs_confirmation,
                "asks_manual": result.asks_manual,
            }
            if result.auto is not None:
                meta["auto"] = copy.deepcopy(result.auto)
            if session is not None:
                meta["session"] = {
                    "resumed": bool(result.session_resumed),
                    "seeded": bool(result.session_seeded),
                }
            if tier == TIER_FULL or applied_directly:
                meta.update(
                    {"tier": tier, "applied": result.applied, "edit_id": result.edit_id}
                )
            store.append("assistant", result.reply or result.error or "", meta)
            with _STATE_LOCK:
                if result.proposal is not None and not result.applied:
                    _PENDING[self._key] = _Pending(
                        result, prompt, result.provider, result.model, photo_ids
                    )
                else:
                    _PENDING.pop(self._key, None)
            return result
        finally:
            lock.release()

    def _turn_settings(self) -> tuple[Any, str, dict[str, Any]]:
        """(settings, apply mode, credentials) of a chat turn, with the model that really answers."""
        from samcloud.assistant.credentials import load_ai_credentials
        from samcloud.assistant.settings import automatic_opus, effective_model, normalize_apply_mode, photos_wanted

        settings = _resolved_settings(self.project)
        if hasattr(settings, "chat_photos"):  # photos unless the user switched them off (chat photos / text only)
            settings.text_only = not photos_wanted(settings, "chat_photos")
        mode = normalize_apply_mode(getattr(settings, "apply_mode", ""))
        creds = load_ai_credentials()
        if automatic_opus(settings.provider, settings.model):
            settings = copy.copy(settings)
            settings.model = effective_model(settings, creds, network=True)
        return settings, mode, creds

    def _reapply_edits(self, domain: AssistantDomain) -> None:
        """The pipeline may have recomputed the plan: re-apply the accepted edits before a turn (pipeline hook)."""
        try:
            if not history_locked(self.project, self.level_id):  # a running job re-applies them itself
                ensure_applied(self.project, self.level_id, backend=domain.history_backend())
        except HistoryError as error:
            LOGGER.info("assistant: edits not re-applied before the question (%s)", error.key)

    def _question_extras(
        self, markings: list[dict[str, Any]], photo_ids: list[str], photo_views: dict[str, dict[str, Any]], labels: list[str],
        locate: bool, asked: dict[str, Any], confirmed: bool,
    ) -> dict[str, Any]:
        """Arguments of ``run_turn`` for markings, own photos and the guided question; ``{}`` without any of them (the
        prompt is then exactly the normal one)."""
        blocks: list[str] = []
        extra: dict[str, Any] = {}
        if markings:
            from samcloud.assistant.markings import prompt_block

            offset = self.view_frame().get("origin_offset")
            extra["markings"] = markings
            blocks.append(prompt_block(markings, offset or [0.0, 0.0, 0.0], offset is not None, confirmed))
        if photo_ids:
            extra["images"] = user_photos.load(self.project, photo_ids)
            blocks.append(user_photos.prompt_note(len(photo_ids), labels, [photo_views.get(item) for item in photo_ids]))
        if locate:
            from samcloud.assistant import locate as locate_tool

            extra["extra_tools"] = [locate_tool.ask_tool(asked)]
            blocks.append(locate_tool.PROMPT)
        if blocks:
            extra["context_extra"] = "\n\n".join(blocks)
        return extra

    @property
    def queue(self) -> Any:
        """The collected change requests of this level (:class:`samcloud.assistant.request_queue.RequestQueue`)."""
        if self._queue is None:
            from samcloud.assistant.request_queue import RequestQueue

            self._queue = RequestQueue(self)
        return self._queue

    # ------------------------------------------------------------------------------------------- review session
    def _chat_session(self, settings: Any) -> Any:
        """The automatic review's session this chat continues (None: no review session stored).  Never raises."""
        try:
            from samcloud.assistant.review_session import chat_session

            return chat_session(
                self.project,
                self.level_id,
                str(getattr(settings, "provider", "") or ""),
                str(getattr(settings, "model", "") or ""),
            )
        except Exception as error:  # noqa: BLE001 - the chat works without the review session
            LOGGER.info(
                "assistant: review session unavailable (%s)", type(error).__name__
            )
            return None

    def _remember_session(self, settings: Any, session: Any, result: TurnResult) -> None:
        if session is None or result.error is not None:
            return
        try:
            from samcloud.assistant.review_session import remember_chat_turn

            remember_chat_turn(
                self.project,
                self.level_id,
                str(getattr(settings, "provider", "") or ""),
                str(getattr(settings, "model", "") or ""),
                session,
                result.tool_names,
            )
        except Exception as error:  # noqa: BLE001 - the next turn is seeded again instead
            LOGGER.info(
                "assistant: chat session not remembered (%s)", type(error).__name__
            )

    # ------------------------------------------------------------------------------------------------- auto apply
    def _apply_auto(
        self, result: TurnResult, prompt: str, domain: AssistantDomain, photos: list[str] | None = None
    ) -> None:
        """Apply mode "Auto": measure the passed proposal (copy, nothing on disk changes) and apply it only when it is
        measurably better or an explicit cosmetic wish without regression; otherwise it stays pending with the reason
        and the numbers (``result.auto``)."""
        if result.error is not None or result.proposal is None or not result.summary:
            return
        if result.qa is not None and not result.qa.ok:
            return
        from samcloud.assistant import auto_apply

        kind = str(getattr(domain, "kind", "") or self.domain_kind or "indoor")
        verdict = auto_apply.decide(self.project, self.level_id, kind, result.proposal)
        if verdict.apply:
            self._apply_directly(result, prompt, domain, photos)
            verdict.applied = bool(result.applied)
            verdict.edit_id = result.edit_id
            if not result.applied:
                verdict.note = (
                    t("assistant.agent.no_change")
                    if result.proposal is None
                    else (result.notes[-1] if result.notes else "")
                )
        result.auto = verdict.to_dict()
        if result.applied and result.edit_id:
            try:
                History.load(self.project, self.level_id, domain.history_backend()).annotate(
                    result.edit_id, auto=result.auto
                )
            except (HistoryError, OSError, ValueError) as error:
                LOGGER.info("assistant: auto verdict not stored (%s)", type(error).__name__)

    def _apply_directly(
        self, result: TurnResult, prompt: str, domain: AssistantDomain, photos: list[str] | None = None
    ) -> None:
        """Full control: a proposal that passed the domain's QA is stored in the history right away (exactly like an
        accept, without the confirmation for deletions / many elements).  A failing QA never reaches this point (the
        turn discards the proposal); when the history refuses (locked, outdated ...) the proposal stays pending and a
        note says why, so nothing is claimed as applied that was not."""
        if result.error is not None or result.proposal is None or not result.summary:
            return
        if result.qa is not None and not result.qa.ok:
            return
        backend = domain.history_backend()
        try:
            unchanged = backend.semantic_hash(
                result.proposal.plan
            ) == backend.semantic_hash(result.proposal.base)
        except Exception:  # noqa: BLE001 - a model that cannot be hashed is treated as changed
            unchanged = False
        # every element reads the same before and after (e.g. a wall set to the thickness it already has; derived data
        # such as body rings may be rebuilt with float noise)
        unchanged = unchanged or all(
            entry.get("change") in ("modified", "moved")
            and entry.get("before") == entry.get("after")
            for entry in result.summary
        )
        if (
            unchanged
        ):  # e.g. the same change asked twice: nothing to apply, no history entry
            result.proposal = None
            result.summary = []
            result.needs_confirmation = False
            result.notes = [*result.notes, t("assistant.agent.no_change")]
            return
        try:
            report = History.load(
                self.project, self.level_id, backend
            ).accept_with_report(
                result.proposal,
                prompt=prompt,
                provider=result.provider,
                model=result.model,
                photos=photos,
            )
        except HistoryError as error:
            LOGGER.info("assistant: full-control change not applied (%s)", error.key)
            result.notes = [
                *result.notes,
                t(
                    "assistant.agent.apply_failed",
                    reason=translate_or(
                        error.key, error.message, **dict(error.params or {})
                    ),
                ),
            ]
            return
        self.last_accept = report
        result.applied = True
        result.edit_id = report.edit_id
        result.needs_confirmation = False
        self._learn(prompt, result.proposal)
        rebased = dict(report.rebased or {})
        if rebased:
            result.notes = [*result.notes, *[str(note) for note in report.notes]]

    # ---------------------------------------------------------------------------------------------------- pending
    def pending(self) -> TurnResult | None:
        """The last proposal awaiting accept / discard."""
        with _STATE_LOCK:
            entry = _PENDING.get(self._key)
        return None if entry is None else entry.result

    def preview(self) -> dict[str, Any]:
        """Viewer colours of the pending proposal: ``added`` (green), ``removed`` (red), ``moved`` (yellow: moved and
        modified elements).  Each entry: ``id``, ``kind``, ``change``, ``global_id``, ``before`` / ``after`` (closed 2D
        rings in plan metres, None when the element does not exist on that side) and ``z_min`` / ``z_max`` (absolute
        height range in metres of the element after the change, before it for removals; None for rooms)."""
        result = self.pending()
        if result is None or result.proposal is None:
            return {"added": [], "removed": [], "moved": []}
        return self._work_domain().preview(result.proposal)

    # ------------------------------------------------------------------------------------------------ accept / undo
    def _check_lock(self) -> None:
        """Raise ``assistant.history.locked`` at once when another writer holds the history lock (fast pre-check; the
        ``assistant.history.locked`` error that ``History.accept`` / ``undo`` raise themselves stays authoritative)."""
        if history_locked(self.project, self.level_id):
            raise HistoryError(
                "Another assistant edit is being saved; try again.",
                key="assistant.history.locked",
            )

    def accept(self, *, confirmed: bool = False) -> str:
        """Store the pending proposal in edits.json and write the edited plan_model.json; returns the edit id.

        A proposal made on an older plan (another accept, an undo or a pipeline recompute since) is re-applied by
        signature onto the current plan by ``History.accept``; the ids that changed on the way are in
        :attr:`last_accept` (``AcceptReport.rebased`` / ``notes``).  When that is not possible ``assistant.history.outdated``
        (or ``ambiguous``) is raised and the proposal stays pending (the UI should discard it and ask again).

        Raises :class:`HistoryError` (``assistant.agent.no_pending``, ``assistant.agent.confirm_required`` when the
        proposal needs a confirmation and ``confirmed`` is False, ``assistant.history.locked`` / ``outdated`` ...)."""
        with _STATE_LOCK:
            entry = _PENDING.get(self._key)
        if entry is None or entry.result.proposal is None:
            raise HistoryError(
                "There is no proposal to accept.", key="assistant.agent.no_pending"
            )
        proposal = entry.result.proposal
        if proposal.needs_confirmation() and not confirmed:
            raise HistoryError(
                "This proposal deletes elements or changes more than 5; confirm it first.",
                key="assistant.agent.confirm_required",
                params={"count": len(proposal.summary())},
            )
        self._check_lock()
        # a HistoryError from History.accept (locked, outdated, ...) propagates and the proposal stays pending
        report = History.load(
            self.project, self.level_id, self._backend()
        ).accept_with_report(
            proposal, prompt=entry.prompt, provider=entry.provider, model=entry.model, photos=entry.photos
        )
        self.last_accept = report
        with _STATE_LOCK:
            if _PENDING.get(self._key) is entry:
                _PENDING.pop(self._key, None)
        self._learn(entry.prompt, proposal)
        return report.edit_id

    def _learn(self, wish: str, proposal: Any) -> None:
        """The user asked for a change and it was accepted: remember it as a lesson for the next automatic reviews
        (:func:`samcloud.assistant.knowledge.capture_async`: a generic rule, the accepted operation as example and the
        user's sentence).  Runs in the background and never fails the accept; nothing is stored while learning is
        switched off (setting ``knowledge_enabled``)."""
        try:
            from samcloud.assistant.knowledge import capture_async

            ops = [
                op.to_dict() if hasattr(op, "to_dict") else op
                for op in (getattr(proposal, "ops", None) or [])
            ]
            if ops and str(wish or "").strip():
                capture_async(
                    self.domain_kind or "indoor", str(wish), ops, project=self.project
                )
        except Exception as error:  # noqa: BLE001 - learning never disturbs the chat
            LOGGER.info(
                "assistant: chat lesson not captured (%s)", type(error).__name__
            )

    def _backend(self) -> Any:
        return self._work_domain().history_backend()

    def discard(self) -> None:
        """Forget the pending proposal (nothing on disk changes)."""
        with _STATE_LOCK:
            _PENDING.pop(self._key, None)

    def edits(self) -> list[dict[str, Any]]:
        """All edits (active, undone, stale) for the change list, oldest first; each with a short ``summary``."""
        try:
            history = History.load(self.project, self.level_id, self._backend())
        except (HistoryError, OSError, ValueError, NotImplementedError) as error:
            LOGGER.info("assistant: edits.json unreadable (%s)", type(error).__name__)
            return []
        rows = []
        for record in history.edits():
            row = {
                key: copy.deepcopy(value)
                for key, value in record.items()
                if key != "signatures"
            }
            row["summary"] = [
                {
                    "element_id": c.get("element_id"),
                    "kind": c.get("kind"),
                    "change": c.get("change"),
                }
                for c in record.get("changes") or []
            ]
            row["tools"] = [op.get("op") for op in record.get("ops") or []]
            rows.append(row)
        return rows

    def undo(self, edit_id: str) -> dict[str, Any]:
        """Undo one edit (the remaining active edits are re-applied); returns the UndoReport as a dict.  A pending
        proposal is discarded because its base plan changed."""
        self._check_lock()
        report = History.load(self.project, self.level_id, self._backend()).undo(
            str(edit_id)
        )
        self.discard()
        return asdict(report)

    # --------------------------------------------------------------------------------------------------- feedback
    def feedback(self, edit_id: str, better: bool) -> dict[str, Any]:
        """The user's verdict on an applied change.

        ``better=False`` ("not better"): the edit is undone (like :meth:`undo`), a negative lesson is stored and the
        wish's positive lesson is switched off; ``better=True``: the wish's lesson counts as helped.  Both are stored
        on the edit record (``feedback``: ``{"value": "better" | "not_better", "at", "slots"}``) and, when the edit's
        ops map to a helper-script slot, recorded as a positive / negative signal of that slot.  Returns ``{"edit_id",
        "feedback", "undone", "slots"}``; raises :class:`HistoryError` (unknown edit, locked, not active ...)."""
        from datetime import datetime, timezone

        edit_id = str(edit_id or "")
        backend = self._backend()
        record = History.load(self.project, self.level_id, backend).edit(edit_id)
        if record.get("status") != "active":
            raise HistoryError(
                f"Edit {edit_id} is not active.",
                key="assistant.history.not_active",
                params={"id": edit_id},
            )
        self._check_lock()
        undone = False
        if not better:
            self.undo(edit_id)
            undone = True
        value = "better" if better else "not_better"
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        slots = self._slot_signal(record, better)
        History.load(self.project, self.level_id, backend).annotate(
            edit_id, feedback={"value": value, "at": stamp, "slots": slots}
        )
        self._feedback_lesson(record, better)
        return {"edit_id": edit_id, "feedback": value, "undone": undone, "slots": slots}

    def _feedback_lesson(self, record: dict[str, Any], better: bool) -> None:
        try:
            from samcloud.assistant.knowledge import feedback_async

            ops = list(record.get("ops") or [])
            wish = str(record.get("prompt") or "")
            if ops and wish.strip():
                feedback_async(
                    self.domain_kind or "indoor", wish, ops, positive=bool(better), project=self.project
                )
        except Exception as error:  # noqa: BLE001 - learning never disturbs the chat
            LOGGER.info(
                "assistant: feedback lesson not captured (%s)", type(error).__name__
            )

    def _slot_signal(self, record: dict[str, Any], better: bool) -> list[str]:
        """Record "better" / "not better" for the helper-script slots the edit belongs to (harvest signal)."""
        try:
            from samcloud.assistant.knowledge import project_hash
            from samcloud.assistant.scripts import library

            ops = list(record.get("ops") or [])
            rows = []
            for change in record.get("changes") or []:
                if not isinstance(change, dict):
                    continue
                snapshot = change.get("after") or change.get("before") or {}
                row = dict(snapshot) if isinstance(snapshot, dict) else {}
                row.setdefault("type", str(change.get("kind") or ""))
                rows.append(row)
            kind = self.domain_kind or "indoor"
            slots = library.slots_for_edit(kind, ops, rows)
            names = [str(op.get("op") or "") for op in ops if isinstance(op, dict)]
            try:
                project = project_hash(self.project)
            except Exception:  # noqa: BLE001 - the signal works without the project hash
                project = ""
            stored = []
            for slot_name in slots:
                if library.record_feedback(
                    slot_name,
                    positive=bool(better),
                    kind=kind,
                    project=str(project or ""),
                    edit_id=str(record.get("id") or ""),
                    ops=names,
                ):
                    stored.append(slot_name)
            return stored
        except Exception as error:  # noqa: BLE001 - the signal is optional
            LOGGER.info("assistant: slot signal not stored (%s)", type(error).__name__)
            return []

    def stale(self) -> list[dict[str, Any]]:
        """Edits that no longer apply after a recompute (with ``stale_reason``)."""
        try:
            return [
                copy.deepcopy(e)
                for e in History.load(
                    self.project, self.level_id, self._backend()
                ).stale_edits()
            ]
        except (HistoryError, OSError, ValueError, NotImplementedError):
            return []

    # ------------------------------------------------------------------------------------------------------- chat
    def chat(self) -> list[dict[str, Any]]:
        return ChatStore(self.project, self.level_id).load()

    def clear_chat(self) -> None:
        ChatStore(self.project, self.level_id).clear()


__all__ = ["AssistantService", "retire_level"]
