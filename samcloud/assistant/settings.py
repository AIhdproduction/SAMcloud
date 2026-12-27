# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Settings of the optional AI assistant.

Defaults come from ``config/ai_assistant.yaml`` (committed, never written by the app). The user's choices are stored in
``<user config dir>/ai_settings.yaml`` (see :func:`samcloud.core.secretfile.config_dir`), outside the repository.
API keys are not part of the settings; they live in :mod:`samcloud.assistant.credentials`.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from samcloud.core import secretfile
from samcloud.core.paths import CONFIG_DIRECTORY

LOGGER = logging.getLogger(__name__)

# UI order; the Claude subscription first and default.  ``claude_code`` = Claude subscription through the claude-agent-sdk
# (the installed ``claude`` CLI login or a ``claude setup-token`` token), ``anthropic`` = Claude with an API key.
PROVIDERS: tuple[str, ...] = (
    "claude_code",
    "ollama",
    "anthropic",
    "openai",
    "openrouter",
    "other",
)
DEFAULT_PROVIDER = PROVIDERS[0]
CLOUD_PROVIDERS: tuple[str, ...] = tuple(name for name in PROVIDERS if name != "ollama")
PROVIDER_LABELS: dict[str, str] = {
    "ollama": "Ollama",
    "claude_code": "Claude (Abo)",
    "anthropic": "Claude (API-Key)",
    "openai": "OpenAI",
    "openrouter": "OpenRouter",
    "other": "Other",
}
# Stored selection only. Providers must receive a concrete model ID.
AUTO_OPUS = "auto-opus"
# The first fixed model is also the offline fallback and the oldest Opus the automatic choice falls back to.
CLAUDE_MODELS: tuple[tuple[str, str], ...] = (
    ("claude-opus-5-6", "Claude Opus 5.6"),
    ("claude-opus-5-5", "Claude Opus 5.5"),
    ("claude-sonnet-5-6", "Claude Sonnet 5.6"),
    ("claude-sonnet-5-5", "Claude Sonnet 5.5"),
    ("claude-haiku-5-5", "Claude Haiku 5.5"),
)
CLAUDE_PROVIDERS: tuple[str, ...] = ("claude_code", "anthropic")
RECOMMENDED_SUFFIX: dict[str, str] = {"de": " (empfohlen)", "en": " (recommended)"}
# recommended models of the OpenAI-compatible services (best first; the first listed one is recommended)
PREFERRED_MODELS: dict[str, tuple[str, ...]] = {
    "openai": (
        "gpt-5.5",
        "gpt-5.4",
        "gpt-5.2",
        "gpt-5.1",
        "gpt-5",
        "gpt-4.1",
        "gpt-4o",
    ),
    "openrouter": (  # OpenRouter writes the version with a dot
        "anthropic/claude-opus-5.6",
        "anthropic/claude-sonnet-5.6",
        "anthropic/claude-opus-5.5",
        "anthropic/claude-sonnet-5.5",
        "openai/gpt-5.5",
        "openai/gpt-5",
        "anthropic/claude-haiku-5.5",
    ),
}
# Ollama: the recommended local models, best first (all call tools and fit a 24 GB GPU). smtek/Qwen3.8-27B:Q3_K_XL is
# the default of the review (sees images, 13.4 GB: room for up to 96k tokens of context next to the desktop);
# qwen3.5:27b sees images too. A model without image understanding is never recommended while one that sees images is
# installed (the vision flag comes from /api/show "capabilities", never from this list). The review never switches to
# another model on its own (with little GPU memory it uses a smaller context and smaller batches).
OLLAMA_PREFERRED: tuple[str, ...] = (
    "smtek/Qwen3.8-27B:Q3_K_XL",
    "qwen3.5:27b",
    "gemma4:26b",
    "ministral-3:14b",
    "gemma4:e4b",
)
OLLAMA_DEFAULT_MODEL = OLLAMA_PREFERRED[0]
NO_IMAGES_SUFFIX: dict[str, str] = {
    "de": " · Bilder: nein (ohne Bildverständnis)",
    "en": " · images: no (no image understanding)",
}
IMAGES_SUFFIX: dict[str, str] = {"de": " · Bilder: ja", "en": " · images: yes"}
REVIEW_ENV = "SAMCLOUD_AI_REVIEW"  # "0" / "off" switches the automatic review off for this process (CI, scripts)
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_BASE_URLS: dict[str, str] = {
    "anthropic": "https://api.anthropic.com",
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}
DEFAULTS_PATH = CONFIG_DIRECTORY / "ai_assistant.yaml"
USER_FILE_NAME = "ai_settings.yaml"
# Fields the settings card changes; save_settings writes these (other keys already in the user file are kept).
USER_FIELDS: tuple[str, ...] = (
    "enabled",
    "provider",
    "model",
    "effort",
    "text_only",
    "chat_photos",
    "cost_limit_request_usd",
    "cost_limit_project_day_usd",
    "privacy_ack_cloud",
    "other_base_url",
    "other_api_kind",
    "other_model",
    "other_context_window",
    "ollama_num_ctx",
    "full_control",
    "auto_review",
    "co_decide",
    "apply_mode",
    "review_max_turns",
    "review_timeout_s",
    "review_batch_size",
    "review_token_budget",
    "review_photos",
    "review_scene_overview",
    "review_ollama_think",
    "review_stall_s",
    "review_seconds_per_object",
    "review_final_turn_s",
    "knowledge_enabled",
)
OLLAMA_NUM_CTX_AUTO = "auto"
TEXT_ONLY_AUTO = "auto"
TEXT_ONLY_MARKER = "text_only_set_by_user"  # written with text_only: true when the user switched "text only" on
PROVIDER_MARKER = "provider_set_by_user"  # written with every save since the default provider is the Claude subscription


@dataclass
class AssistantSettings:
    """Effective assistant settings (defaults merged with the user file)."""

    enabled: bool = True
    provider: str = DEFAULT_PROVIDER
    model: str = ""
    effort: str = ""  # provider effort / thinking level ("" = provider default)
    # never send images to the model.  Default ``text_only: auto`` (False here): images go to every model that can see
    # them (``images_allowed``), in the chat AND in the automatic review.  ``true`` only counts together with the marker
    # ``text_only_set_by_user: true`` that the settings card writes when the user switches "text only" on on purpose; an
    # old user file whose ``text_only: true`` the previous card wrote as its default (no marker) loads as ``auto``.
    text_only: bool = False
    text_only_mode: str = "auto"  # "auto" | "on" (switched on by the user) | "off" (explicit false = auto)
    text_only_set_by_user: bool = (
        False  # the marker of a deliberate "text only" (see TEXT_ONLY_MARKER)
    )
    chat_photos: bool = (
        True  # allow photos in the chat (off = text only even for vision models)
    )
    max_tool_calls: int = 20
    # Privacy blur for every image sent to a model / stored in an AI dossier.  Always on: ``privacy_blur`` cannot be
    # switched off (a false value in yaml is ignored with a warning, see ``_apply``).  ``privacy_min_gpu_gb`` is the
    # free GPU memory needed to build missing masks; with less, photos are withheld (fail-closed).
    privacy_blur: bool = True
    privacy_min_gpu_gb: float = 6.0
    # Time budget (s) of the review's privacy-mask pre-step (masks of the measured photos, worst first); views left
    # over are built later on demand or their photos are withheld (fail-closed).  0 = automatic: scales with the
    # number of photos (see ``privacy_prestep_budget``); a value > 0 is a fixed budget.
    privacy_prestep_s: float = 0.0
    # Screen precision: only confident, small-enough, rectangular screen masks are kept; a reused polygon that
    # covers a window is dropped.  Persons / faces are not affected by these thresholds.
    privacy_screen_min_conf: float = 0.5
    privacy_screen_max_share: float = 0.12
    privacy_screen_close_max_share: float = 0.45
    privacy_screen_min_fill: float = 0.8
    privacy_screen_sam_min_fill: float = 0.55
    privacy_window_iou_max: float = 0.3
    request_timeout_s: float = 120.0
    max_output_tokens: int = 4096
    cost_limit_request_usd: float = 0.0
    cost_limit_project_day_usd: float = 0.0
    other_base_url: str = ""
    other_api_kind: str = "openai"
    other_model: str = ""
    other_context_window: int = 0
    ollama_url_default: str = DEFAULT_OLLAMA_URL
    base_urls: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_BASE_URLS))
    # Fallback model id per cloud provider when no key is set up (or the live list is unavailable).  The app never
    # invents ids: "" keeps the model field empty (see ``configured_default_model``).
    default_models: dict[str, str] = field(default_factory=dict)
    prices_usd_per_mtok: dict[str, dict[str, float]] = field(default_factory=dict)
    privacy_ack_cloud: bool = False
    # context window: Ollama "auto" (model maximum capped by ollama_num_ctx_max) or a fixed number of tokens
    ollama_num_ctx: str = OLLAMA_NUM_CTX_AUTO
    # "auto" upper bound; the automatic review picks the largest context up to it that fits the free GPU memory
    ollama_num_ctx_max: int = 98304
    ollama_num_ctx_min: int = 16384  # floor of the GPU-adaptive review context (less -> smaller model / no photos)
    ollama_vram_reserve_gb: float = 1.0  # GPU memory kept free beyond the estimate (desktop growth, other CUDA programs)
    context_history_turns: int = 3  # previous question/answer pairs sent with a request (fewer when the window is small)
    # full control (tool tier "full"): None = default per provider (on for cloud providers, off for Ollama), else the
    # user's explicit choice, which a provider change never overwrites (see effective_full_control)
    full_control: bool | None = None
    # re-cut room outlines after wall moves / turns / extensions; off preserves the established edit behaviour
    recut_rooms_after_wall_edit: bool = True
    # automatic AI review while DXF / IFC are generated (samcloud.assistant.review); it always applies directly after QA
    auto_review: bool = True
    # AI co-decision inside the geometry scripts while the review is on (samcloud.assistant.advisor); heuristic = fallback
    co_decide: bool = True
    co_decide_max_questions: int = 60  # questions per run at most (local models are slow)
    co_decide_question_s: float = 90.0  # time limit of one question (seconds)
    co_decide_total_s: float = 2700.0  # time budget of all questions of one run (seconds)
    co_decide_photos: int = 2  # photos per question at most (small context windows)
    # whether the review applies its edits directly: "yes" / "no" / "auto" ("" = legacy tier behaviour)
    apply_mode: str = ""
    review_max_turns: int = 4  # kept for old settings files; the review covers every element in batches (no turn cap)
    review_timeout_s: float = 0.0  # optional hard total time limit (seconds); 0 = automatic with an eight-hour cap
    review_seconds_per_object: float = (
        0.0  # time budget per object; 0 = shared default of 180 seconds
    )
    review_final_turn_s: float = 1800.0  # time budget of the open final turn
    review_stall_s: float = 600.0  # hang protection: no answer / tool call this long -> that batch is skipped
    review_shape_probes: int = 6  # Unclean furniture with a structure probed (TRELLIS) before the review; 0 = off
    review_shape_probe_min_coverage: float = 0.30  # photo coverage of the TRELLIS mesh needed for a structure proposal
    review_batch_size: int = 6  # related elements checked per review turn
    review_batch_size_max: int = (
        10  # batch size with a large context window (the review scales between the two)
    )
    local_max_tool_calls_per_batch: int = (
        0  # explicit batch cap for every provider (legacy setting name)
    )
    review_token_budget: int = (
        0  # total tokens (input + output) of one review; 0 = no limit
    )
    review_photos: bool = True  # photo evidence (element_photos) for vision models
    review_scene_overview: bool = True  # whole-scene overview pictures (storey / site / cuts / facades) in the review
    dossier_canopy_candidates: bool = (
        False  # expose unproven outdoor canopy candidates in dossier tools
    )
    review_ollama_think: bool = True  # legacy setting; review effort now controls thinking
    claude_cli_path: str = ""  # optional path of claude.exe for the Claude subscription (default: bundled / PATH)
    # self-improving review (samcloud.assistant.knowledge): learn from every review and from accepted chat wishes
    knowledge_enabled: bool = True  # off: only the lessons shipped with SAMcloud are used, nothing new is stored
    knowledge_max_lessons: int = 20  # lessons put into a review prompt at most (fewer with a small context window)
    score_guard: bool = True  # review may not lower the quality score (a turn lowering a check: taken back / fix first)
    # P1e visual review flow (samcloud.assistant.review_visual): photo realism state per review, visual pass with a todo
    # list, overlay photos in tools / dossiers, check loop (an edit that lowers an element's photo realism is taken back)
    review_visual_flow: bool = True
    # photo realism of projects WITHOUT depth maps (edges + silhouettes only) in the review guards / scorecard; the photo
    # comparison (compare_to_photos, photo agreement) always measures them. Off: such projects stay without realism.
    photo_realism_without_depth: bool = False
    review_overlay_share: float = 0.1  # share of the measured photos the visual pass draws the model into (~ every 10th)
    review_realism_drop: float = 0.03  # check loop: element realism (0..1) may fall at most this much in one turn
    # Tool budget of a review turn (samcloud.assistant.tool_budget): reserved edit / photo calls exploration cannot use
    # up, a bonus after a turn whose edits raised the score, and the hard cap of one turn (0 = sum of the pools + bonus)
    review_edit_reserve_calls: int = 16
    review_photo_reserve_calls: int = 12
    review_budget_bonus_calls: int = 8
    review_tool_hard_cap: int = 0
    # Acceptance by the photos (samcloud.assistant.score_guard): a photo-backed edit (>= min views) whose image check
    # got better stays although point checks disagree where the cloud is thin; hard geometry limits stay a veto
    review_photo_accept: bool = True
    review_photo_min_views: int = 2
    review_photo_min_gain: float = 0.005
    review_photo_added_min: float = 0.5
    review_photo_require_thin: bool = True
    # indoor element without a cloud quality map: "thin" (default, photos may decide) or "dense"; outdoor has no map:
    # there the element needs >= review_photo_min_views consistent views of a photo TOOL measurement
    review_photo_unknown_cloud: str = "thin"
    review_added_soft_drop: float = (
        0.05  # a new element may lower a point-based mean check this much
    )
    # (samcloud.assistant.photo_phase / score_guard / tools): the system-led photo phase of the indoor review (the
    # review measures the photo candidates itself: missing furniture, walls in a thin cloud or with a poor image check),
    # unanswered candidates go to the score guard, a declared photo edit is measured by the system, end-gate trial undos
    review_photo_phase: bool = True
    review_photo_phase_auto: bool = (
        True  # a candidate the model did not answer is applied and judged by the guard
    )
    review_photo_phase_max_furniture: int = 8
    review_photo_phase_max_walls: int = 4
    review_photo_phase_max_outdoor: int = 6
    review_photo_phase_wall_realism: float = (
        0.6  # a wall whose photo realism is below this is a candidate too
    )
    review_photo_autoverify: bool = (
        True  # measure the target of a "photo" / "mixed" edit the model did not measure
    )
    review_gate_trials: int = (
        8  # scorecards the end gate may spend on trial undos (turn interactions)
    )
    # (samcloud.assistant.gate_repair): before the end gate takes turns back for good, the model gets its findings
    # in a repair turn (same provider and tools; answers G1 fix / G1 undo / G1 keep: <reason>), then the gate runs again
    review_gate_repair: bool = True
    review_gate_repair_rounds: int = (
        2  # repair turns at most; afterwards the gate decides as before
    )
    review_gate_repair_calls: int = (
        24  # tool calls of all repair turns together (own pool)
    )
    review_reexport: bool = True  # export DXF + IFC again after a review that applied edits (no stale export checks)
    # (samcloud.assistant.review_depth): depth evidence = the model surface against the metric depth maps (aligned
    # depth priors, else COLMAP geometric depth); used by the photo phase, the photo acceptance and the system check
    review_depth: bool = True
    review_depth_max_fit_error: float = (
        0.06  # depth_prior.json median_fit_error above this: priors not trusted
    )
    review_depth_stereo: bool = (
        True  # fall back to COLMAP's geometric depth maps (drone / no priors)
    )
    review_depth_min_views: int = 2
    review_depth_min_gain: float = (
        0.05  # depth score (share of pixels within tolerance) an edit must gain
    )
    review_depth_max_drop: float = (
        0.05  # depth score an edit may lose before it is taken back
    )
    review_depth_refine: bool = True  # photo furniture boxes refined on the depth maps (bounded search, +-0.30 m)
    # Self-learned tools (samcloud.assistant.learned_tools): object types (+ the existing script store)
    review_learned_tools: bool = True
    review_learned_dir: str = (
        ""  # "" = <knowledge dir>/learned_tools (outside the repository)
    )
    review_learned_trusted_after: int = (
        2  # successful runs on distinct projects: candidate -> trusted
    )
    review_learned_retire_after: int = 2  # runs whose edits were taken back: -> retired
    review_learned_offer_max: int = 8  # library entries offered to the model in one run
    # Attempts (samcloud.assistant.attempts): variants per target measured on a copy, the best one is applied
    review_attempts: bool = True
    review_attempts_element: int = 3
    review_attempts_room: int = 5
    review_attempts_total: int = 40  # hard cap of variant measurements in one review (own pool, not the tool budget)
    # Smarter review (samcloud.assistant.review_sheets / probe_mismatch / scale_check / review_priority /
    # check_edit / auto_stage)
    review_sheets: bool = (
        True  # comparison sheets photo | before | after | overlay per checked view
    )
    review_sheets_max: int = (
        40  # sheets stored per review run (products/assistant/<scope>/sheets/)
    )
    review_view_spread: bool = True  # photos per element spread by azimuth and distance (farthest-point sampling)
    review_scale_warn: float = (
        0.03  # scale check: relative deviation from known dimensions that warns the AI
    )
    review_priority: bool = True  # buildings and hard defects first, small items last, lean batches when time runs short
    review_lean_photos: int = 2  # photos per lean batch (0 = text only)
    review_lean_batch_factor: int = (
        3  # a lean batch holds this many times the normal batch size
    )
    review_auto_tools: bool = True  # trusted scripts promoted to "auto" run before the AI (also without an LLM)
    review_auto_min_projects: int = (
        3  # auto promotion: proven on at least this many distinct projects
    )
    review_auto_min_acceptance: float = 0.8  # auto promotion: share of accepted edits
    review_auto_demote_acceptance: float = (
        0.6  # auto demotion: acceptance of the recent runs below this
    )
    review_learned_repo_dir: str = (
        ""  # "" = samcloud/learned (measured-better entries, part of the repository)
    )
    # DXF = IFC consistency after the re-export (samcloud.assistant.export_consistency)
    review_dxf_ifc_check: bool = True
    review_dxf_ifc_tol_m: float = 0.02
    review_dxf_ifc_tol_deg: float = 0.5
    # P5 provider profiles of the review: {provider: {images_per_turn, images_per_call, image_long_side, image_detail,
    # parallel_tool_calls, review_effort, max_output_tokens, request_timeout_s, caching, compact, models: {prefix: {..}}}}
    review_provider_profiles: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def consent_missing(self) -> bool:
        """A cloud provider nobody has agreed to yet (it is the default, so it can be selected without a choice)."""
        return self.is_cloud and not self.privacy_ack_cloud

    @property
    def is_cloud(self) -> bool:
        """True for a provider that sends data to an external service."""
        if self.provider == "other":
            from samcloud.assistant.providers.ollama import is_local_url

            return not is_local_url(self.other_base_url)
        return self.provider in CLOUD_PROVIDERS


def user_settings_path() -> Path:
    """Location of the user's settings file (not created)."""
    return secretfile.config_dir() / USER_FILE_NAME


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "on", "1"}:
            return True
        if lowered in {"false", "no", "off", "0"}:
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def _as_number(value: Any, default: float, kind: type) -> Any:
    try:
        number = kind(value)
    except (TypeError, ValueError):
        return default
    return number if number >= 0 else default


def _prices(value: Any) -> dict[str, dict[str, float]]:
    """Valid entries of a ``prefix -> {input, output}`` table; broken entries are skipped."""
    table: dict[str, dict[str, float]] = {}
    if not isinstance(value, dict):
        return table
    for prefix, entry in value.items():
        if not isinstance(entry, dict):
            continue
        try:
            row = {"input": float(entry["input"]), "output": float(entry["output"])}
            for optional in ("cache_read", "cache_write"):
                if entry.get(optional) is not None:
                    row[optional] = float(entry[optional])
            table[str(prefix)] = row
        except (KeyError, TypeError, ValueError):
            LOGGER.warning(
                "ignoring invalid price entry %s in the AI assistant settings", prefix
            )
    return table


def normalize_num_ctx(value: Any) -> str:
    """``"auto"`` or a positive whole number of tokens as text (anything else becomes ``"auto"``)."""
    if isinstance(value, bool) or value is None:
        return OLLAMA_NUM_CTX_AUTO
    text = (
        str(int(value))
        if isinstance(value, (int, float))
        else str(value).strip().replace("_", "").replace(" ", "")
    )
    if text.isdigit() and int(text) > 0:
        return str(int(text))
    return OLLAMA_NUM_CTX_AUTO


def normalize_text_only(value: Any) -> tuple[bool, str]:
    """(effective text_only flag, mode) of a configured ``text_only`` value: ``auto`` / empty / None -> (False, "auto")
    (images whenever the model sees them), a true value -> (True, "on"), a false value -> (False, "off")."""
    if value is None or (
        isinstance(value, str) and value.strip().lower() in ("", TEXT_ONLY_AUTO)
    ):
        return False, TEXT_ONLY_AUTO
    flag = _as_bool(value, False)
    return flag, "on" if flag else "off"


def photos_wanted(settings: Any, switch: str) -> bool:
    """Whether photos are wanted on one path (``switch`` = ``"chat_photos"`` or ``"review_photos"``, default on): off only
    when the user switched that path off or switched "text only" on (``text_only``).  The model capability is checked
    separately (:func:`images_allowed`)."""
    if _as_bool(getattr(settings, "text_only", False), False):
        return False
    return _as_bool(getattr(settings, switch, True), True)


def images_allowed(settings: Any, supports_images: bool | None) -> bool:
    """True when images may go to the model: ``text_only`` auto / false and the model sees images.

    ``text_only: auto`` (the default) therefore means: a vision model gets the photos (always through the privacy blur),
    a text model gets none.  A deliberate ``text_only: true`` (with :data:`TEXT_ONLY_MARKER`) keeps every image away."""
    if _as_bool(getattr(settings, "text_only", False), False):
        return False
    return supports_images is True


def normalize_full_control(value: Any) -> bool | None:
    """``True`` / ``False`` for an explicit choice; None (default per provider) for null, "default", "auto" or junk."""
    if (
        value is None
        or isinstance(value, str)
        and value.strip().lower() in {"", "null", "none", "default", "auto"}
    ):
        return None
    if isinstance(value, bool):
        return value
    parsed = _as_bool(value, None)  # type: ignore[arg-type]
    return parsed if isinstance(parsed, bool) else None


def effective_full_control(settings: Any) -> bool:
    """Whether full control is on: the user's explicit ``full_control`` choice, else on for cloud providers (Claude,
    OpenAI, OpenRouter) and off for Ollama."""
    explicit = normalize_full_control(getattr(settings, "full_control", None))
    if explicit is not None:
        return explicit
    return getattr(settings, "is_cloud", getattr(settings, "provider", "") in CLOUD_PROVIDERS)


def normalize_apply_mode(value: Any) -> str:
    """``"yes"`` / ``"no"`` / ``"auto"`` for the apply mode (also accepts German "ja" / "nein"); "" for None or junk."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    text = "" if value is None else str(value).strip().lower()
    if text in {"yes", "ja", "true", "on", "1"}:
        return "yes"
    if text in {"no", "nein", "false", "off", "0"}:
        return "no"
    if text == "auto":
        return "auto"
    return ""


def normalize_effort(value: Any) -> str:
    """The effort / thinking level as lower-cased stripped text ("" for None or empty)."""
    if value is None:
        return ""
    return str(value).strip().lower()


def _apply(settings: AssistantSettings, data: dict[str, Any]) -> None:
    """Overlay the known keys of ``data`` onto ``settings`` with type coercion."""
    defaults = AssistantSettings()
    for item in fields(AssistantSettings):
        if item.name not in data:
            continue
        value = data[item.name]
        current = getattr(defaults, item.name)
        if item.name == "provider":
            text = str(value or "").strip().lower()
            if text in PROVIDERS:
                settings.provider = text
        elif item.name == "base_urls":
            if isinstance(value, dict):
                settings.base_urls = {
                    **settings.base_urls,
                    **{str(k): str(v).rstrip("/") for k, v in value.items() if v},
                }
        elif item.name == "default_models":
            if isinstance(value, dict):
                merged = dict(settings.default_models)
                for key, entry in value.items():
                    merged[str(key)] = "" if entry is None else str(entry).strip()
                settings.default_models = merged
        elif item.name == "prices_usd_per_mtok":
            settings.prices_usd_per_mtok = _prices(value)
        elif item.name == "review_provider_profiles":
            if isinstance(
                value, dict
            ):  # merged per provider: the user file overrides single keys of the defaults
                merged = {
                    key: dict(entry)
                    for key, entry in settings.review_provider_profiles.items()
                }
                for provider_name, entry in value.items():
                    if isinstance(entry, dict):
                        merged.setdefault(str(provider_name), {}).update(entry)
                settings.review_provider_profiles = merged
        elif item.name == "text_only":
            flag, mode = normalize_text_only(value)
            if flag and not _as_bool(data.get(TEXT_ONLY_MARKER), False):
                # migration: the previous settings card wrote text_only: true as its default; without the marker of a
                # deliberate choice it no longer blocks images (auto)
                LOGGER.info(
                    "ai_assistant.text_only true without %s: treated as auto (images on)",
                    TEXT_ONLY_MARKER,
                )
                flag, mode = False, TEXT_ONLY_AUTO
            (
                settings.text_only,
                settings.text_only_mode,
                settings.text_only_set_by_user,
            ) = flag, mode, flag
        elif item.name in ("text_only_mode", TEXT_ONLY_MARKER):
            continue  # derived from text_only + the marker (never read on their own)
        elif item.name == "ollama_num_ctx":
            settings.ollama_num_ctx = normalize_num_ctx(value)
        elif item.name == "full_control":
            settings.full_control = normalize_full_control(value)
        elif item.name == "apply_mode":
            settings.apply_mode = normalize_apply_mode(value)
        elif item.name == "effort":
            settings.effort = normalize_effort(value)
        elif item.name == "privacy_blur":
            # privacy blur is a binding safety rule, not a preference: a false value is ignored (with a warning)
            if not _as_bool(value, True):
                LOGGER.warning(
                    "ai_assistant.privacy_blur is always on; ignoring the false value in %s",
                    "the assistant settings",
                )
            settings.privacy_blur = True
        elif item.name == "privacy_min_gpu_gb":
            # a zero / negative / boolean margin would switch the fail-closed GPU gate off: keep the safe default
            try:
                number = 0.0 if isinstance(value, bool) else float(value)
            except (TypeError, ValueError):
                number = 0.0
            if not number > 0:
                LOGGER.warning(
                    "ai_assistant.privacy_min_gpu_gb must be a positive number; using %s GB",
                    defaults.privacy_min_gpu_gb,
                )
                number = float(defaults.privacy_min_gpu_gb)
            settings.privacy_min_gpu_gb = number
        elif (
            item.name.startswith("privacy_screen_")
            or item.name == "privacy_window_iou_max"
        ):
            try:
                number = 0.0 if isinstance(value, bool) else float(value)
            except (TypeError, ValueError):
                number = 0.0
            if not number > 0:
                number = float(getattr(defaults, item.name))
                LOGGER.warning(
                    "ai_assistant.%s must be a positive number; using %s",
                    item.name,
                    number,
                )
            setattr(settings, item.name, number)
        elif isinstance(current, bool):
            setattr(settings, item.name, _as_bool(value, getattr(settings, item.name)))
        elif isinstance(current, int):
            setattr(
                settings,
                item.name,
                int(_as_number(value, getattr(settings, item.name), float)),
            )
        elif isinstance(current, float):
            setattr(
                settings,
                item.name,
                float(_as_number(value, getattr(settings, item.name), float)),
            )
        elif isinstance(current, str):
            text = "" if value is None else str(value).strip()
            if item.name == "ollama_url_default":
                text = text.rstrip("/") or DEFAULT_OLLAMA_URL
            setattr(settings, item.name, text)


def provider_question(user: dict[str, Any] | None = None) -> bool:
    """True while the user has to be asked once: Ollama is stored from the time when it was the default, and nobody said
    whether that was a choice (:data:`PROVIDER_MARKER`).  Until the answer the stored setting applies: a new default never
    moves anybody from this computer to a cloud service."""
    user = (secretfile.read_yaml(user_settings_path()) or {}) if user is None else user
    return str(user.get("provider") or "").strip().lower() == "ollama" and not _as_bool(user.get(PROVIDER_MARKER), False)


def answer_provider_question(switch: bool, *, consent: bool = False) -> AssistantSettings:
    """Store the answer as a choice: ``switch`` = the Claude subscription with its automatic model, else Ollama stays as it is.
    ``consent``: the user has just agreed to a cloud service (an earlier consent stays); without one the switch is refused."""
    data = dict(secretfile.read_yaml(user_settings_path()) or {})
    if switch:
        if not (consent or _as_bool(data.get("privacy_ack_cloud"), False)):
            raise ValueError("a cloud provider needs the consent of the user")
        data.update(provider=DEFAULT_PROVIDER, model=default_model(DEFAULT_PROVIDER), privacy_ack_cloud=True)
    data[PROVIDER_MARKER] = True
    secretfile.write_private_yaml(user_settings_path(), data)
    return load_settings()


def load_settings() -> AssistantSettings:
    """Defaults from ``config/ai_assistant.yaml`` merged with the user file; never raises for broken files."""
    settings = AssistantSettings()
    defaults = secretfile.read_yaml(DEFAULTS_PATH)
    if defaults:
        _apply(settings, defaults)
    user = secretfile.read_yaml(user_settings_path())
    if user:
        _apply(settings, user)
        if "model" not in user:  # the model of the default file belongs to its provider
            settings.model = default_model(settings.provider)
        if settings.provider == "other":
            settings.model = str(user.get("model") or settings.other_model).strip()
    if automatic_opus(settings.provider, settings.model):
        settings.model = AUTO_OPUS
    return settings


def save_settings(settings: AssistantSettings) -> Path:
    """Write the user-changeable fields to the user file (never a repository file); returns its path."""
    if settings.other_base_url:
        from samcloud.assistant.providers.base import endpoint_url

        endpoint_url(settings.other_base_url)
    path = user_settings_path()
    data = dict(secretfile.read_yaml(path) or {})
    asked = provider_question(data)
    values = asdict(settings)
    for name in USER_FIELDS:
        data[name] = values[name]
    if values.get(
        "text_only"
    ):  # "text only" switched on by the user: stored with the marker, respected everywhere
        data["text_only"] = True
        data[TEXT_ONLY_MARKER] = True
    else:  # off = the automatic choice (images whenever the model sees them); the marker goes away
        data["text_only"] = TEXT_ONLY_AUTO
        data.pop(TEXT_ONLY_MARKER, None)
    if not (asked and settings.provider == "ollama"):  # saving something else does not answer the open question
        data[PROVIDER_MARKER] = True
    return secretfile.write_private_yaml(path, data)


def is_configured(settings: AssistantSettings, creds: dict[str, Any]) -> bool:
    """True when the selected provider can be reached: an API key, for Ollama a server URL, for the Claude subscription
    the claude-agent-sdk plus a ``claude setup-token`` token or a ``claude`` CLI (whose login the connection test
    checks)."""
    if settings.provider == "other":
        from samcloud.assistant.providers.base import ProviderError, get_provider

        try:
            get_provider("other", settings, creds)
        except (ProviderError, ValueError):
            return False
        return True
    if settings.provider == "ollama":
        return bool(str(creds.get("ollama_url") or "").strip())
    if settings.provider == "claude_code":
        from samcloud.assistant.providers.claude_code import claude_code_ready

        return claude_code_ready(settings, creds)[0]
    if settings.provider in CLOUD_PROVIDERS:
        from samcloud.assistant.credentials import KEY_FIELDS

        return bool(
            str(
                creds.get(
                    KEY_FIELDS.get(settings.provider, f"{settings.provider}_api_key")
                )
                or ""
            ).strip()
        )
    return False


def is_active(settings: AssistantSettings, creds: dict[str, Any]) -> bool:
    """True when the assistant is enabled, its provider is configured and a model is chosen."""
    model = settings.model.strip() or (settings.other_model.strip() if settings.provider == "other" else "")
    return bool(settings.enabled and (model or settings.provider in CLAUDE_PROVIDERS) and is_configured(settings, creds))


# -------------------------------------------------------------------------------------------------------- model lists


def provider_label(provider: str) -> str:
    """Display name of a provider ("Claude (Abo)", "Claude (API-Key)", ...)."""
    return PROVIDER_LABELS.get(str(provider or ""), str(provider or ""))


def _language(lang: str | None) -> str:
    code = str(lang or "").lower()[:2]
    if code not in RECOMMENDED_SUFFIX:
        try:
            from samcloud.app.i18n import current_language

            code = str(current_language() or "en")[:2]
        except Exception:  # noqa: BLE001 - labels work without the UI
            code = "en"
    return code if code in RECOMMENDED_SUFFIX else "en"


def is_opus(model: str) -> bool:
    return bool(re.fullmatch(r"claude-(?:opus-[a-z0-9.-]+|[0-9.-]+-opus(?:-[0-9]+)?)", model))


def opus_version(model: str) -> tuple[int, int]:
    """``(major, minor)`` of ``claude-opus-<major>[-<minor>][-<date>]``; ``(0, 0)`` for any other id."""
    match = re.match(r"claude-opus-(\d+)(?:-(\d{1,3})(?:-|$))?", model)
    return (int(match[1]), int(match[2] or 0)) if match else (0, 0)


def automatic_opus(provider: str, model: str) -> bool:
    return provider in CLAUDE_PROVIDERS and model in ("", AUTO_OPUS)


def newest_opus(provider: str, models: list[Any] | None = None) -> str:
    """Use the CLI alias or API release date, keeping the last successful ID across restarts.

    Without a live answer the remembered ID counts only while it is not older than the newest shipped model."""
    if provider not in CLAUDE_PROVIDERS:
        raise ValueError("Expected a Claude provider")
    candidates = [m for m in models or [] if is_opus(str(getattr(m, "id", "")))]
    if provider == "claude_code":
        latest = next((m for m in candidates if getattr(m, "alias", None) == "opus"), None)
    else:
        latest = max((m for m in candidates if isinstance(getattr(m, "created", None), int) and m.created > 0),
                     key=lambda m: m.created, default=None)
    try:
        path = secretfile.config_dir() / f"latest_opus_{provider}.txt"
        if latest:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(latest.id, encoding="ascii")
        else:
            cached = path.read_text(encoding="ascii").strip()
            if is_opus(cached) and opus_version(cached) >= opus_version(CLAUDE_MODELS[0][0]):
                return cached
    except (OSError, UnicodeError):
        pass  # Missing or read-only cache must never block a run.
    return latest.id if latest else CLAUDE_MODELS[0][0]


def model_label(provider: str, model: str, lang: str | None = None) -> str:
    """How a chosen model is shown: "Automatic – newest Opus (<model>)" for the automatic choice, else its id."""
    if not automatic_opus(provider, model):
        return model
    from samcloud.app.i18n import catalogue

    return str(catalogue(_language(lang))["assistant.model_picker.auto_opus"]).format(model=newest_opus(provider))


def default_model(provider: str) -> str:
    """The recommended model of a provider that is known without asking a server ("" when it needs a model list)."""
    if provider in CLAUDE_PROVIDERS:
        return AUTO_OPUS
    if provider == "ollama":
        return OLLAMA_DEFAULT_MODEL
    return ""


def configured_default_model(provider: str, settings: Any = None) -> str:
    """Configured fallback model id of ``provider`` from the ``default_models`` map ("" when unset).

    The app never invents model ids: with no key and no configured default the field stays empty."""
    name = str(provider or "").strip()
    if not name:
        return ""
    if name == "other":
        return str(getattr(settings, "other_model", "") or "").strip()
    table = getattr(settings, "default_models", None) if settings is not None else None
    if not isinstance(table, dict):
        try:
            table = load_settings().default_models
        except Exception:  # noqa: BLE001 - a broken settings file has no fallback model
            table = {}
    value = table.get(name) if isinstance(table, dict) else None
    return str(value or "").strip()


def provider_default_model(provider: str, settings: Any = None) -> str:
    """Model known without a server request: Claude / Ollama static defaults, else the configured fallback ("")."""
    static = default_model(provider)
    if static:
        return static
    return configured_default_model(provider, settings)


def newest_tool_vision_model(
    models: list[Any] | None, provider: str = ""
) -> str | None:
    """Id of the newest model that supports tools and images; None when the list names none.

    "Newest" is the highest ``created`` timestamp (unix time) the provider reports; without timestamps the
    provider's :data:`PREFERRED_MODELS` order decides.  Models that cannot see images or that say they support no
    tools are never chosen, so no id is invented."""
    usable: list[Any] = []
    for info in models or []:
        model_id = str(getattr(info, "id", "") or "").strip()
        if not model_id:
            continue
        if getattr(info, "supports_images", None) is not True:
            continue
        if getattr(info, "supports_tools", None) is False:
            continue
        usable.append(info)
    if not usable:
        return None
    preferred = {
        name: index
        for index, name in enumerate(PREFERRED_MODELS.get(str(provider or ""), ()))
    }

    def created(info: Any) -> int:
        try:
            return int(getattr(info, "created", None) or 0)
        except (TypeError, ValueError):
            return 0

    newest = max(created(info) for info in usable)
    if newest:
        candidates = [info for info in usable if created(info) == newest]
        candidates.sort(
            key=lambda info: (preferred.get(str(info.id), len(preferred)), str(info.id))
        )
        return str(candidates[0].id)
    usable.sort(
        key=lambda info: (preferred.get(str(info.id), len(preferred)), str(info.id))
    )
    return str(usable[0].id)


def _with_provider(settings: Any, provider: str) -> Any:
    """``settings`` with ``provider`` replaced (falls back to the loaded defaults for None / odd objects)."""
    try:
        return replace(settings, provider=provider)
    except Exception:  # noqa: BLE001 - a plain namespace still works for is_configured
        try:
            return replace(load_settings(), provider=provider)
        except Exception:  # noqa: BLE001
            return settings


def live_provider_default(
    provider: str,
    settings: Any,
    creds: dict[str, Any] | None,
    provider_factory: Any = None,
    *,
    timeout: float = 5.0,
) -> str:
    """Best model of a live provider list (newest model that supports tools and images).

    Uses the list only when the provider is configured (``is_configured``); any failure falls back to
    :func:`configured_default_model` ("" when unset).  Meant for ``run.io_bound`` (network); ``timeout`` caps the
    adapter's own request so the call cannot outlive the caller's limit."""
    name = str(provider or "").strip()
    static = default_model(name)
    if static:
        return static
    candidate = _with_provider(settings, name)
    try:
        configured = is_configured(candidate, dict(creds or {}))
    except Exception:  # noqa: BLE001 - an unreadable credential set counts as not configured
        configured = False
    if configured:
        try:
            factory = provider_factory
            if factory is None:
                from samcloud.assistant.providers.base import get_provider as factory
            adapter = factory(name, candidate, dict(creds or {}))
            if hasattr(
                adapter, "timeout"
            ):  # keep the adapter request within the same bound
                try:
                    adapter.timeout = float(timeout)
                except (TypeError, ValueError):
                    pass
            models = list(adapter.list_models() or [])
            newest = newest_tool_vision_model(models, name)
            if newest:
                return newest
        except Exception:  # noqa: BLE001 - a failing list is no reason to invent a model
            pass
    return configured_default_model(name, candidate)


def _ollama_label(info: Any) -> str:
    extra = []
    if getattr(info, "parameter_size", None):
        extra.append(str(info.parameter_size))
    if getattr(info, "context_length", None):
        extra.append(f"{int(info.context_length) // 1024}k ctx")
    if getattr(info, "remote", False):
        extra.append("cloud")
    return f"{info.id} ({', '.join(extra)})" if extra else str(info.id)


def _choices(
    entries: list[tuple[str, str]],
    recommended: str | None,
    lang: str,
    current: str = "",
) -> list[dict[str, Any]]:
    """``[{id, label, recommended}]`` with the recommended entry first (label + suffix); a current model that is not
    listed is kept at the end."""
    suffix = RECOMMENDED_SUFFIX[lang]
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    ordered = list(entries)
    if recommended:
        ordered.sort(key=lambda item: 0 if item[0] == recommended else 1)
    for model_id, label in ordered:
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        is_recommended = bool(recommended) and model_id == recommended
        rows.append(
            {
                "id": model_id,
                "label": f"{label}{suffix}" if is_recommended else label,
                "recommended": is_recommended,
            }
        )
    current = str(current or "").strip()
    if current and current not in seen:
        rows.append({"id": current, "label": current, "recommended": False})
    return rows


def rank_ollama_models(models: list[Any]) -> tuple[list[Any], str | None]:
    """Installed Ollama models best first and the recommended id.

    Order: the preferred local vision models (:data:`OLLAMA_PREFERRED`), then the other local models that see images,
    then local models without images, then remote (``*:cloud``) models; inside each group by tool support, context and
    size (:func:`samcloud.assistant.providers.ollama.rank_models`).  The recommended model is the first preferred one that
    is installed, else the first local vision model, else the first local suitable model; remote models are never
    recommended."""
    from samcloud.assistant.providers.ollama import rank_models, recommended_model

    ranked = rank_models(models)
    preferred = {name: index for index, name in enumerate(OLLAMA_PREFERRED)}

    def group(info: Any) -> tuple[int, int]:
        if getattr(info, "remote", False):
            return (3, 0)
        if info.id in preferred:
            return (0, preferred[info.id])
        if getattr(info, "supports_images", None) is True:
            return (1, 0)
        return (2, 0)

    ranked = sorted(
        ranked, key=group
    )  # stable: the capability order of rank_models stays inside each group
    local = [info for info in ranked if not getattr(info, "remote", False)]
    # a preferred model without image understanding is recommended only when no model that sees
    # images is installed
    recommended = next(
        (
            info.id
            for info in local
            if info.id in preferred
            and getattr(info, "supports_images", None) is not False
        ),
        None,
    )
    if recommended is None:
        recommended = next(
            (
                info.id
                for info in local
                if getattr(info, "supports_images", None) is True
                and getattr(info, "supports_tools", None) is not False
            ),
            None,
        )
    if recommended is None:
        recommended = next((info.id for info in local if info.id in preferred), None)
    if recommended is None:
        recommended = recommended_model(local) or (local[0].id if local else None)
    if recommended:
        ranked.sort(key=lambda info: 0 if info.id == recommended else 1)
    return ranked, recommended


def model_choices(
    provider: str,
    settings: Any = None,
    creds: dict[str, Any] | None = None,
    *,
    models: list[Any] | None = None,
    lang: str | None = None,
) -> list[dict[str, Any]]:
    """Models of ``provider`` for the settings dropdown, best first: ``[{"id", "label", "recommended"}]``.

    The recommended model comes first and its label ends with " (empfohlen)" / " (recommended)".  Claude (both ways):
    automatic Opus with its current ID, then fixed models.  Ollama: the installed models ranked by tool support, context window
    and size (local models first).  OpenAI / OpenRouter: the fetched list with a sensible recommended model on top.
    ``models`` (:class:`~samcloud.assistant.providers.base.ModelInfo` list) skips the server request; without it the
    provider is asked (an error gives an empty list).  A chosen model of ``settings`` that is not listed is kept at the
    end.  Never raises.
    """
    language = _language(lang)
    provider = str(provider or "")
    current = ""
    if (
        settings is not None
        and str(getattr(settings, "provider", "") or "") == provider
    ):
        current = str(getattr(settings, "model", "") or "")
    if provider in CLAUDE_PROVIDERS:
        from samcloud.app.i18n import catalogue

        resolved = newest_opus(provider, models)
        label = str(catalogue(language)["assistant.model_picker.auto_opus"]).format(model=resolved)
        entries = [(AUTO_OPUS, label), *CLAUDE_MODELS, (resolved, resolved)]
        entries.extend((info.id, info.id) for info in models or [] if getattr(info, "id", ""))
        rows = _choices(entries, AUTO_OPUS, language, current)
        rows[0]["label"] = label
        for row in rows:  # every Claude model sees images
            row["vision"], row["remote"] = True, True
        return rows
    if models is None:
        models = _fetch_models(provider, settings, creds)
    try:
        if provider == "ollama":
            ranked, recommended = rank_ollama_models(list(models or []))
            no_images, images = NO_IMAGES_SUFFIX[language], IMAGES_SUFFIX[language]
            entries = [
                (
                    info.id,
                    _ollama_label(info)
                    + (
                        images
                        if getattr(info, "supports_images", None) is True
                        else no_images
                    ),
                )
                for info in ranked
            ]
            rows = _choices(entries, recommended, language, current)
            by_id = {info.id: info for info in ranked}
            for row in rows:
                info = by_id.get(row["id"])
                row["vision"] = (
                    info is not None and getattr(info, "supports_images", None) is True
                )
                row["remote"] = (
                    bool(getattr(info, "remote", False)) if info is not None else False
                )
            return rows
        by_id = {str(getattr(info, "id", "") or ""): info for info in models or []}
        ids = [model_id for model_id in by_id if model_id]
        preferred = PREFERRED_MODELS.get(provider, ())
        rank = {name: index for index, name in enumerate(preferred)}

        def sees(name: str) -> bool:
            return getattr(by_id.get(name), "supports_images", None) is True

        ids.sort(
            key=lambda name: (rank.get(name, len(rank)), 0 if sees(name) else 1, name)
        )
        recommended = next(
            (name for name in preferred if name in ids), ids[0] if ids else None
        )
        no_images = NO_IMAGES_SUFFIX[language]
        rows = _choices(
            [(name, name if sees(name) else name + no_images) for name in ids],
            recommended,
            language,
            current,
        )
        for row in rows:
            row["vision"], row["remote"] = sees(row["id"]), True
        return rows
    except Exception as error:  # noqa: BLE001 - odd model entries must not break the settings page
        LOGGER.info(
            "assistant: model list of %s not ranked (%s)",
            provider,
            type(error).__name__,
        )
        return _choices([], None, language, current)


def _fetch_models(
    provider: str, settings: Any, creds: dict[str, Any] | None
) -> list[Any]:
    try:
        from samcloud.assistant.providers.base import get_provider

        if settings is None:
            settings = load_settings()
        if creds is None:
            from samcloud.assistant.credentials import load_ai_credentials

            creds = load_ai_credentials()
        adapter = get_provider(provider, settings, creds)
        if provider in CLAUDE_PROVIDERS and hasattr(adapter, "timeout"):
            adapter.timeout = 5.0
        return list(adapter.list_models())
    except Exception as error:  # noqa: BLE001 - a dropdown without a server shows the current model only
        LOGGER.info(
            "assistant: model list of %s unavailable (%s)",
            provider,
            type(error).__name__,
        )
        return []


def effective_model(
    settings: Any, creds: dict[str, Any] | None = None, *, network: bool = False
) -> str:
    """The model a run uses: the chosen one, else the recommended one of the provider (Claude: newest Opus; Ollama /
    OpenAI / OpenRouter only with ``network=True``, from the provider's model list).  "" when none is known."""
    chosen = str(getattr(settings, "model", "") or "").strip()
    provider = str(getattr(settings, "provider", "") or "")
    if automatic_opus(provider, chosen):
        models = _fetch_models(provider, settings, creds) if network else None
        return newest_opus(provider, models)
    if chosen:
        return chosen
    static = provider_default_model(provider, settings) if provider == "other" else default_model(provider)
    if static and provider == "other":
        return static
    if not network:
        return static
    rows = model_choices(provider, settings, creds)
    if static and any(row["id"] == static for row in rows):
        return static
    for row in rows:
        if row.get("recommended"):
            return str(row["id"])
    return ""


def review_enabled_by_env() -> bool:
    """False when the environment variable ``SAMCLOUD_AI_REVIEW`` switches the automatic review off."""
    import os

    value = str(os.environ.get(REVIEW_ENV, "") or "").strip().lower()
    return value not in {"0", "off", "false", "no"}
