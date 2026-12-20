# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The lesson store of the self-improving AI review.

A :class:`Lesson` is one generic rule in English ("a wall stub mostly made of furniture points is a cabinet front")
for one review kind (``"indoor"`` / ``"outdoor"``).  Lessons come from four sources:

* ``"review"``    – the model wrote it at the end of an automatic review;
* ``"user_chat"`` – the user asked for a change in the DXF / IFC chat and accepted it;
* ``"script"``    – an adopted helper script;
* ``"repo"``      – shipped with SAMcloud (``samcloud/assistant/knowledge_base/<kind>.jsonl``).

The local store (:func:`samcloud.assistant.knowledge.paths.knowledge_dir`) is one JSON-lines file per kind.  A shipped
lesson that was used locally gets a local record with the same id: it carries the local counters and a local status,
the shipped file is never written here (only :func:`samcloud.assistant.knowledge.export.export_to_repo` writes it).

Counters: ``seen`` (runs it was part of, or times it was found again), ``helped`` / ``hurt`` (runs whose quality score
went up / down while the lesson was in the prompt) and ``score_delta_sum``.  A lesson that hurt clearly more often
than it helped is no longer put into the prompt.  Nothing is ever removed from a file: "delete" marks a record
``deleted``, "disable" marks it ``disabled``.
"""

from __future__ import annotations

import dataclasses
import difflib
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from samcloud.assistant.knowledge import paths
from samcloud.assistant.knowledge.scrub import is_generic, scrub_example, scrub_text

LOGGER = logging.getLogger(__name__)

SOURCES: tuple[str, ...] = ("review", "user_chat", "script", "repo")
STATUS_ACTIVE, STATUS_DISABLED, STATUS_DELETED = "active", "disabled", "deleted"
STATUSES: tuple[str, ...] = (STATUS_ACTIVE, STATUS_DISABLED, STATUS_DELETED)
MAX_EXAMPLES = 3
SIMILAR_JACCARD = 0.6
SIMILAR_RATIO = 0.84
HURT_MARGIN = 3  # a lesson with hurt - helped >= this is left out of the prompt
DELTA_EPS = 0.05  # score change (points of 100) below this counts as neither helped nor hurt
SOURCE_WEIGHT = {"user_chat": 3.0, "repo": 1.0, "script": 0.5, "review": 0.0}
RECENT_DAYS = 90.0
# the frame of a rule that was stored without a model ("template"): it is the same for every such rule, so it is
# left out when two rules are compared (see :func:`rule_core`)
TEMPLATE_HEAD = "A user asked for this correction and accepted it:"
TEMPLATE_TAIL = "Check for the same situation and correct it the same way when the evidence supports it."
# the frame of a negative lesson: the user applied a chat edit and then said "not better" (it was undone); a negative
# and a positive lesson about the same wish are never merged into one record
NEGATIVE_HEAD = "A user rejected this applied correction as not better:"
NEGATIVE_TAIL = "Do not make this kind of change again unless the photos and the point cloud clearly support it."
_TEMPLATE_TOOLS = re.compile(r"\(done with [^)]*\)")
_LOCK = threading.RLock()
_WORD = re.compile(r"[^\W\d_]{3,}")
_STOP = frozenset("""the and for that this with from are was were not but its has have had into than then when where
which while what who why how can may must should would could will shall does did done being been also only any all
each every more most less very much many one two there here they them their you your our out off over under onto
der die das und ein eine einer eines einem einen ist sind war nicht aber mit von für auf aus bei wenn dann wie auch
nur noch oder als dem den des sich wird werden kann muss soll""".split())


@dataclass
class Lesson:
    """One generic rule the review learned (see the module doc)."""

    id: str
    kind: str
    text: str  # generic rule, English, no project names
    source: str  # "review" | "user_chat" | "script" | "repo"
    created: str = ""
    seen: int = 0
    helped: int = 0
    hurt: int = 0
    score_delta_sum: float = 0.0
    examples: list[str] = field(default_factory=list)  # short, scrubbed
    # compatible additions
    status: str = STATUS_ACTIVE  # "active" | "disabled" | "deleted"
    wish: str = ""  # user_chat: what the user asked for (local only, never exported)
    updated: str = ""
    origin: str = "local"  # "local" | "repo" (where the record was read from; not stored)

    def to_dict(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)
        data.pop("origin", None)
        data["score_delta_sum"] = round(float(self.score_delta_sum), 3)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, origin: str = "local") -> "Lesson":
        status = str(data.get("status") or STATUS_ACTIVE)
        source = str(data.get("source") or "review")
        return cls(id=str(data["id"]), kind=paths.normalize_kind(data.get("kind")), text=str(data.get("text") or ""),
                   source=source if source in SOURCES else "review", created=str(data.get("created") or ""),
                   seen=_int(data.get("seen")), helped=_int(data.get("helped")), hurt=_int(data.get("hurt")),
                   score_delta_sum=_float(data.get("score_delta_sum")),
                   examples=[str(item) for item in (data.get("examples") or []) if str(item).strip()][:MAX_EXAMPLES],
                   status=status if status in STATUSES else STATUS_ACTIVE, wish=str(data.get("wish") or ""),
                   updated=str(data.get("updated") or ""), origin=origin)

    @property
    def active(self) -> bool:
        return self.status == STATUS_ACTIVE

    @property
    def suppressed(self) -> bool:
        """True when the lesson hurt clearly more often than it helped: it stays stored but leaves the prompt."""
        return self.hurt - self.helped >= HURT_MARGIN


def _int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------------------------------------------- similarity

def tokens(text: str) -> set[str]:
    """Content words of a text (lower case, 3+ letters, no stop words, plural "s" cut)."""
    words = set()
    for word in _WORD.findall(str(text or "").lower()):
        if word in _STOP:
            continue
        if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.add(word)
    return words


def is_negative(text: str) -> bool:
    """True for a negative lesson (a chat edit the user rejected as "not better")."""
    return NEGATIVE_HEAD in str(text or "")


def rule_core(text: str) -> str:
    """A rule without the fixed frame of a template rule (what the user asked for is what distinguishes two of them)."""
    value = str(text or "")
    if TEMPLATE_HEAD in value:
        value = _TEMPLATE_TOOLS.sub("", value.replace(TEMPLATE_HEAD, "").replace(TEMPLATE_TAIL, ""))
    if NEGATIVE_HEAD in value:
        value = _TEMPLATE_TOOLS.sub("", value.replace(NEGATIVE_HEAD, "").replace(NEGATIVE_TAIL, ""))
    return value


def similarity(first: str, second: str) -> float:
    """0..1: how much two rule texts say the same (the larger of word overlap and character similarity)."""
    first, second = rule_core(first), rule_core(second)
    a, b = tokens(first), tokens(second)
    jaccard = len(a & b) / len(a | b) if a and b else 0.0
    ratio = difflib.SequenceMatcher(None, " ".join(str(first).lower().split()), " ".join(str(second).lower().split())).ratio()
    return max(jaccard, ratio if ratio >= SIMILAR_RATIO else 0.0)


def is_similar(first: str, second: str) -> bool:
    """True when two rule texts say the same: most content words shared, or nearly the same characters."""
    first, second = rule_core(first), rule_core(second)
    a, b = tokens(first), tokens(second)
    if a and b and len(a & b) / len(a | b) >= SIMILAR_JACCARD:
        return True
    return difflib.SequenceMatcher(None, " ".join(str(first).lower().split()),
                                   " ".join(str(second).lower().split())).ratio() >= SIMILAR_RATIO


def lesson_id(kind: str, text: str) -> str:
    """A stable id from the kind and the words of the rule (the same rule gets the same id on every installation)."""
    words = tokens(rule_core(text))
    key = paths.normalize_kind(kind) + "|" + ("not|" if is_negative(text) else "") + (" ".join(sorted(words)) if words else str(text))
    return "L" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]


# -------------------------------------------------------------------------------------------------------------- files

def _read_file(path: Path, origin: str) -> list[Lesson]:
    lessons: list[Lesson] = []
    try:
        if not path.is_file():
            return lessons
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                data = json.loads(line)
                if isinstance(data, dict) and data.get("id") and data.get("text"):
                    lessons.append(Lesson.from_dict(data, origin=origin))
            except (ValueError, KeyError, TypeError):
                continue  # one broken line never loses the others
    except OSError as error:
        LOGGER.info("assistant knowledge: %s unreadable (%s)", path.name, type(error).__name__)
    return lessons


def write_lessons(path: Path, lessons: Iterable[Lesson]) -> Path:
    """Write a lesson file atomically (temp file in the same folder, then replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(lesson.to_dict(), ensure_ascii=False, sort_keys=True) + "\n" for lesson in lessons)
    handle, temporary = tempfile.mkstemp(prefix=".lessons_", suffix=".tmp", dir=path.parent)
    with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    os.replace(temporary, path)
    return path


def load_local(kind: str) -> list[Lesson]:
    """The records of the local file of ``kind`` (all statuses)."""
    return _read_file(paths.lessons_path(kind), "local")


def load_repo(kind: str) -> list[Lesson]:
    """The lessons shipped with SAMcloud for ``kind``."""
    lessons = _read_file(paths.baseline_path(kind), "repo")
    for lesson in lessons:
        lesson.source = "repo"
    return lessons


def _merged(kind: str) -> list[Lesson]:
    """Shipped + local lessons of ``kind``; a local record with the id of a shipped lesson carries its local counters
    and status (the text stays the shipped one)."""
    local: dict[str, Lesson] = {}
    for record in load_local(kind):
        known = local.get(record.id)
        if known is None:
            local[record.id] = record
            continue
        known.seen += record.seen  # two local records of one lesson (merged by an export): one lesson
        known.helped += record.helped
        known.hurt += record.hurt
        known.score_delta_sum += record.score_delta_sum
        if record.status != STATUS_ACTIVE:
            known.status = record.status
    result: list[Lesson] = []
    for lesson in load_repo(kind):
        mine = local.pop(lesson.id, None)
        if mine is not None:
            lesson.seen += mine.seen
            lesson.helped += mine.helped
            lesson.hurt += mine.hurt
            lesson.score_delta_sum += mine.score_delta_sum
            lesson.status = mine.status
            lesson.updated = mine.updated
        result.append(lesson)
    result.extend(local.values())
    return result


def _save_local(kind: str, lessons: list[Lesson]) -> None:
    write_lessons(paths.lessons_path(kind), lessons)


def _local_record(kind: str, records: list[Lesson], lesson_id_: str) -> Lesson | None:
    """The local record of ``lesson_id_``; for a shipped lesson without one a fresh local shadow (zero counters) is
    appended to ``records``.  None when the id is unknown."""
    for record in records:
        if record.id == lesson_id_:
            return record
    shipped = next((lesson for lesson in load_repo(kind) if lesson.id == lesson_id_), None)
    if shipped is None:
        return None
    shadow = Lesson(id=shipped.id, kind=shipped.kind, text=shipped.text, source="repo", created=shipped.created,
                    examples=list(shipped.examples))
    records.append(shadow)
    return shadow


# ---------------------------------------------------------------------------------------------------------------- API

def all_lessons(kind: str | None = None, *, source: str | None = None, include_inactive: bool = True,
                include_deleted: bool = False) -> list[Lesson]:
    """Shipped + local lessons (newest first) of one kind or of both, optionally of one source."""
    kinds = [paths.normalize_kind(kind)] if kind else list(paths.KINDS)
    result: list[Lesson] = []
    for name in kinds:
        for lesson in _merged(name):
            if lesson.status == STATUS_DELETED and not include_deleted:
                continue
            if not include_inactive and not lesson.active:
                continue
            if source and lesson.source != source:
                continue
            result.append(lesson)
    result.sort(key=lambda lesson: lesson.created, reverse=True)
    return result


def _age_days(created: str) -> float:
    try:
        moment = datetime.fromisoformat(created)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - moment).total_seconds() / 86400.0)
    except (TypeError, ValueError):
        return RECENT_DAYS


def relevance(lesson: Lesson, context_tokens: set[str]) -> float:
    """Rank of a lesson for a context: word overlap with the context (element types, failing checks), how often it
    helped, the source (a wish of the user counts most) and how recent it is."""
    overlap = len(tokens(lesson.text + " " + " ".join(lesson.examples)) & context_tokens) if context_tokens else 0
    score = min(overlap, 6) * 2.0
    score += min(lesson.helped, 10) * 0.5 - lesson.hurt * 0.7
    score += max(-5.0, min(5.0, lesson.score_delta_sum)) * 0.2
    score += SOURCE_WEIGHT.get(lesson.source, 0.0)
    score += max(0.0, 1.0 - _age_days(lesson.created) / RECENT_DAYS)
    return score


def relevant_lessons(kind: str, *, context: str = "", limit: int = 20, local: bool = True) -> list[Lesson]:
    """The lessons to put into a review prompt of ``kind``: active, not suppressed, most relevant first (shipped +
    local; ``local`` False = only the shipped ones, used while learning is switched off).  Never raises."""
    try:
        with _LOCK:
            lessons = _merged(kind) if local else load_repo(kind)
        usable = [lesson for lesson in lessons if lesson.active and not lesson.suppressed and lesson.text.strip()]
        words = tokens(context)
        ranked = sorted(usable, key=lambda lesson: (relevance(lesson, words), lesson.created), reverse=True)
        return ranked[: max(0, int(limit))]
    except Exception as error:  # noqa: BLE001 - the review runs without lessons
        LOGGER.info("assistant knowledge: lessons unavailable (%s)", type(error).__name__)
        return []


def add_lesson(kind: str, text: str, *, source: str, evidence: dict[str, Any] | None = None) -> Lesson:
    """Store a generic rule (scrubbed; see :mod:`samcloud.assistant.knowledge.scrub`).  A rule that says the same as a
    stored one is not added twice: the stored lesson is seen once more and gets the new example.

    ``evidence``: ``example`` / ``examples`` (text or an edit operation dict), ``wish`` (the user's sentence, kept
    locally for the "what you wanted improved" list), ``forbidden`` (project names to strip).  Raises ``ValueError``
    for a text that is no usable rule after scrubbing."""
    kind = paths.normalize_kind(kind)
    source = source if source in SOURCES else "review"
    evidence = dict(evidence or {})
    forbidden = [str(item) for item in (evidence.get("forbidden") or []) if str(item or "").strip()]
    clean = scrub_text(text, forbidden=forbidden)
    if not is_generic(clean):
        raise ValueError("not a usable rule")
    examples = [scrub_example(item, forbidden=forbidden)
                for item in [evidence.get("example"), *(evidence.get("examples") or [])] if item]
    examples = [item for item in examples if item]
    wish = scrub_text(evidence.get("wish") or "", forbidden=forbidden, keep_ids=True, limit=300)
    stamp = now_iso()
    with _LOCK:
        records = load_local(kind)
        negative = is_negative(clean)
        known = next((lesson for lesson in _merged(kind) if lesson.status != STATUS_DELETED or source == "user_chat"
                      if is_negative(lesson.text) == negative and is_similar(lesson.text, clean)), None)
        if known is not None:
            record = _local_record(kind, records, known.id)
            if record is not None:
                record.seen += 1
                record.updated = stamp
                for item in examples:
                    if item not in record.examples:
                        record.examples = [item, *record.examples][:MAX_EXAMPLES]
                if source == "user_chat":  # the user asked for it (again): it counts as a wish and is active again
                    record.status = STATUS_ACTIVE
                    if record.source != "repo":
                        record.source = "user_chat"
                    record.wish = wish or record.wish
                _save_local(kind, records)
                merged = next((lesson for lesson in _merged(kind) if lesson.id == known.id), record)
                return merged
        lesson = Lesson(id=lesson_id(kind, clean), kind=kind, text=clean, source=source, created=stamp, seen=1,
                        examples=examples[:MAX_EXAMPLES], wish=wish, updated=stamp)
        if any(record.id == lesson.id for record in records):  # same words, deleted earlier: a new id keeps both
            lesson.id = "L" + hashlib.sha1(f"{lesson.id}|{stamp}".encode("utf-8")).hexdigest()[:10]
        records.append(lesson)
        _save_local(kind, records)
        return lesson


def update_lesson_outcomes(kind: str, lesson_ids: list[str], score_delta: float) -> None:
    """Record the outcome of a review for the lessons that were in its prompt: each is seen once more and counts as
    helped / hurt when the quality score went up / down.  Unknown ids are ignored; never raises."""
    kind = paths.normalize_kind(kind)
    ids = [str(item) for item in dict.fromkeys(lesson_ids or []) if str(item or "").strip()]
    if not ids:
        return
    try:
        delta = float(score_delta)
    except (TypeError, ValueError):
        delta = 0.0
    try:
        with _LOCK:
            records = load_local(kind)
            changed = False
            for identifier in ids:
                record = _local_record(kind, records, identifier)
                if record is None:
                    continue
                record.seen += 1
                if delta > DELTA_EPS:
                    record.helped += 1
                elif delta < -DELTA_EPS:
                    record.hurt += 1
                record.score_delta_sum += delta
                record.updated = now_iso()
                changed = True
            if changed:
                _save_local(kind, records)
    except Exception as error:  # noqa: BLE001 - statistics never break a review
        LOGGER.info("assistant knowledge: outcomes not stored (%s)", type(error).__name__)


def set_lesson_status(lesson_id_: str, status: str, kind: str | None = None) -> Lesson | None:
    """Mark a lesson ``"active"`` / ``"disabled"`` / ``"deleted"`` (nothing is removed from a file; a shipped lesson
    gets a local record carrying the status).  Returns the changed record, None for an unknown id."""
    if status not in STATUSES:
        raise ValueError(f"unknown status {status!r}")
    kinds = [paths.normalize_kind(kind)] if kind else list(paths.KINDS)
    with _LOCK:
        for name in kinds:
            records = load_local(name)
            record = _local_record(name, records, str(lesson_id_))
            if record is None:
                continue
            record.status = status
            record.updated = now_iso()
            _save_local(name, records)
            return record
    return None


def stats() -> dict[str, Any]:
    """Counts for the settings card: local / shipped lessons, the user's wishes, disabled ones, per kind."""
    result: dict[str, Any] = {"local": 0, "repo": 0, "user_chat": 0, "review": 0, "disabled": 0, "kinds": {}}
    for kind in paths.KINDS:
        try:
            shipped = load_repo(kind)
            shipped_ids = {lesson.id for lesson in shipped}
            local = [lesson for lesson in load_local(kind) if lesson.id not in shipped_ids
                     and lesson.status != STATUS_DELETED]
            overrides = {lesson.id: lesson for lesson in load_local(kind) if lesson.id in shipped_ids}
        except Exception as error:  # noqa: BLE001
            LOGGER.info("assistant knowledge: stats unavailable (%s)", type(error).__name__)
            continue
        result["kinds"][kind] = {"local": len(local), "repo": len(shipped)}
        result["local"] += len(local)
        result["repo"] += len(shipped)
        result["user_chat"] += sum(1 for lesson in local if lesson.source == "user_chat")
        result["review"] += sum(1 for lesson in local if lesson.source == "review")
        result["disabled"] += sum(1 for lesson in local if lesson.status == STATUS_DISABLED)
        result["disabled"] += sum(1 for lesson in overrides.values() if lesson.status != STATUS_ACTIVE)
    return result


__all__ = ["Lesson", "SOURCES", "STATUSES", "STATUS_ACTIVE", "STATUS_DELETED", "STATUS_DISABLED", "TEMPLATE_HEAD",
           "TEMPLATE_TAIL", "add_lesson",
           "all_lessons", "is_similar", "lesson_id", "load_local", "load_repo", "relevance", "relevant_lessons",
           "set_lesson_status", "similarity", "stats", "tokens", "update_lesson_outcomes", "write_lessons"]
