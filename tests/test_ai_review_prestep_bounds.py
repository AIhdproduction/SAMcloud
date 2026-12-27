# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Bounded pre-steps of the AI review (privacy masks before the first model call).

The first real v3 run hung for 30 min before the first model call: the privacy-mask pre-step built masks for EVERY
project image (two image roots, 5328 names, ~0.5 s each) without a progress signal, so the hang guard fired.  These
tests pin the fix: the hang guard sees heartbeats during a long mask build, only the needed (measured) views are masked,
an exhausted budget still lets the review start with the left-over photos withheld (fail-closed), work already done is
kept in the index, and the pre-step timings land in the report.  Fake labelers only: no SAM, no GPU, no network."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from samcloud.assistant import review
from samcloud.assistant.visual import privacy_masks as pm
from samcloud.core.images import read_stored
from fake_clock import FakeClock
from test_privacy_blur import FakeLabeler, _make_project, _write_image


_NAMES: dict[bytes, str] = {}  # pixels -> file name of the test images


class SlowLabeler(FakeLabeler):
    """Fake labeler that takes ``delay`` seconds per image and records the images it saw."""

    def __init__(self, delay: float = 0.0, clock: FakeClock | None = None, hold_at: int = 0) -> None:
        super().__init__(np.zeros((120, 160), dtype=np.uint8))
        self.delay = delay
        self.clock = clock  # each image costs ``delay`` on this clock too
        self.hold_at, self.release = hold_at, threading.Event()  # image number ``hold_at`` waits for ``release``
        self.seen: list[str] = []

    def label_image_scores(self, image: Any, *, progress: Any = None, cancel: Any = None):
        if self.delay:
            time.sleep(self.delay)
        if self.clock is not None:
            self.clock.now += self.delay
        if len(self.seen) + 1 == self.hold_at:
            self.release.wait(60)
        self.seen.append(_NAMES.get(image.tobytes(), ""))
        return super().label_image_scores(image)


def _project_with_images(tmp_path: Path, count: int) -> tuple[Path, list[str]]:
    project, images = _make_project(tmp_path)
    names = []
    for index in range(count):
        name = f"v{index:03d}.jpg"
        _write_image(images / name, seed=index)
        _NAMES[read_stored(images / name)[..., ::-1].tobytes()] = name
        names.append(name)
    return project, names


def _realism(names: list[str], hot: list[str] | None = None) -> SimpleNamespace:
    """A realism holder with the measured views ``names``; ``hot`` = hotspot views (worst first)."""
    result = SimpleNamespace(hotspots=[{"view": name, "severity": 1.0} for name in (hot or [])])
    return SimpleNamespace(
        state=SimpleNamespace(views=[SimpleNamespace(name=name) for name in names], result=result)
    )


def _inject(monkeypatch: pytest.MonkeyPatch, labeler: Any) -> list[list[str]]:
    """Route the review's ensure_privacy_masks to the fake labeler (GPU gate passed); returns the requested view lists."""
    requested: list[list[str]] = []
    original = pm.build_privacy_masks

    def ensure(project: Any, views: Any = None, **kwargs: Any) -> dict[str, Any]:
        requested.append(list(views or []))
        kwargs.pop("min_gpu_gb", None)
        return original(project, views, labeler=labeler, gpu_free_gb_value=24.0, **kwargs)

    monkeypatch.setattr(pm, "ensure_privacy_masks", ensure)
    return requested


def _settings(**values: Any) -> SimpleNamespace:
    return SimpleNamespace(**{"privacy_min_gpu_gb": 6.0, "privacy_prestep_s": 60.0, **values})


# ------------------------------------------------------------------------------------------- needed views only
def test_mask_build_is_limited_to_the_measured_views_hotspots_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, names = _project_with_images(tmp_path, 8)
    labeler = SlowLabeler()
    requested = _inject(monkeypatch, labeler)
    report = review.ReviewReport()

    summary = review._prepare_privacy(
        project, _settings(), _realism(["v001.jpg", "v004.jpg", "v006.jpg"], hot=["v006.jpg"]), lambda _t: None, report
    )

    assert requested == [["v006.jpg", "v001.jpg", "v004.jpg"]]  # hotspot view first, no duplicate, never all images
    assert labeler.seen == ["v006.jpg", "v001.jpg", "v004.jpg"]
    assert summary["status"] == pm.STATUS_OK and summary["built"] == 3 and summary["requested"] == 3
    index = json.loads((pm.cache_dir(project) / "index.json").read_text(encoding="utf-8"))
    assert sorted(entry["name"] for entry in index["masks"].values()) == ["v001.jpg", "v004.jpg", "v006.jpg"]
    assert any("privacy masks: ok (3 built" in note for note in report.notes)


def test_no_realism_state_builds_no_masks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project, _names = _project_with_images(tmp_path, 3)
    requested = _inject(monkeypatch, SlowLabeler())
    report = review.ReviewReport()
    summary = review._prepare_privacy(project, _settings(), None, lambda _t: None, report)
    assert requested == [] and summary["status"] == "none"
    assert not (pm.cache_dir(project) / "index.json").exists()


def test_duplicate_view_names_are_built_once(tmp_path: Path) -> None:
    project, _names = _project_with_images(tmp_path, 2)
    labeler = SlowLabeler()
    info = pm.build_privacy_masks(
        project, ["v000.jpg", "v001.jpg", "v000.jpg"], labeler=labeler, gpu_free_gb_value=24.0
    )
    assert info["built"] == 2 and labeler.seen == ["v000.jpg", "v001.jpg"]


# ------------------------------------------------------------------------------------------- budget / fail-closed
def test_budget_exceeded_review_starts_and_left_over_photos_are_withheld(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, names = _project_with_images(tmp_path, 12)
    labeler = SlowLabeler(delay=0.1)
    _inject(monkeypatch, labeler)
    report = review.ReviewReport()
    started = time.monotonic()

    summary = review._prepare_privacy(
        project, _settings(privacy_prestep_s=0.35), _realism(names), lambda _t: None, report
    )

    elapsed = time.monotonic() - started
    assert elapsed < 0.35 + 0.1 + 1.0  # the budget, at most one image beyond it, slack for slow machines
    assert summary["status"] == pm.STATUS_MISSING
    assert 1 <= summary["built"] < 12 and summary["skipped"] == 12 - summary["built"]
    assert "time budget" in summary["reason"]
    built = set(labeler.seen)
    import cv2

    for name in names:
        path = project / "processing_cache" / "dense" / "images" / name
        rgb = cv2.imread(str(path))[..., ::-1].copy()
        safe = pm.privacy_image(project, path, rgb)
        assert (safe is not None) == (name in built)  # fail-closed: no mask -> no photo
    assert any("time budget" in note for note in report.notes)


def test_session_deadline_in_the_past_never_loads_sam(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project, _names = _project_with_images(tmp_path, 2)
    monkeypatch.setattr(pm, "_make_labeler", lambda *_a, **_k: pytest.fail("SAM must not be loaded"))
    with pm.privacy_session(deadline=time.monotonic() - 1.0) as session:
        info = pm.build_privacy_masks(project, ["v000.jpg", "v001.jpg"], gpu_free_gb_value=24.0)
    assert info["status"] == pm.STATUS_MISSING and info["built"] == 0
    assert sorted(info["skipped"]) == ["v000.jpg", "v001.jpg"] and session.skipped == 2


def test_session_keeps_one_labeler_load_across_builds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project, _names = _project_with_images(tmp_path, 3)
    made: list[str] = []

    def make(class_names: list[str], prompts: list[list[str]]) -> Any:
        made.append(class_names[0])
        return SlowLabeler()

    monkeypatch.setattr(pm, "_make_labeler", make)
    released: list[int] = []
    monkeypatch.setattr(pm, "release_cuda_memory", lambda: released.append(1))
    with pm.privacy_session() as session:
        pm.build_privacy_masks(project, ["v000.jpg"], gpu_free_gb_value=24.0)
        # the second call must not be refused by the GPU gate although SAM now occupies memory
        pm.build_privacy_masks(project, ["v001.jpg", "v002.jpg"], gpu_free_gb_value=0.5)
        assert released == []
    assert made == ["person", "screen", "plate"] and session.built == 3 and session.builds == 2
    assert released == [1] and pm.active_session() is None


def test_index_is_saved_while_building_so_an_abandoned_build_keeps_its_masks(tmp_path: Path) -> None:
    project, names = _project_with_images(tmp_path, 6)

    def heartbeat(done: int, total: int, built: int) -> None:
        if done == 3:
            raise RuntimeError("AI review abandoned")

    with pytest.raises(RuntimeError):
        pm.build_privacy_masks(project, names, labeler=SlowLabeler(), gpu_free_gb_value=24.0, heartbeat=heartbeat)
    index = json.loads((pm.cache_dir(project) / "index.json").read_text(encoding="utf-8"))
    assert len(index["masks"]) == 3
    again = pm.build_privacy_masks(project, names, labeler=SlowLabeler(), gpu_free_gb_value=24.0)
    assert again["reused"] == 3 and again["built"] == 3


# ------------------------------------------------------------------------------------------- hang guard
@pytest.fixture
def guard_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    from samcloud.dxf import ai_review

    for name in ("SAMCLOUD_AI_REVIEW_STEP", "SAMCLOUD_AI_REVIEW", "SAMCLOUD_AI_PROVIDER", "SAMCLOUD_AI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setattr(
        ai_review, "resolve_settings", lambda **_k: SimpleNamespace(provider="openai", model="m", review_timeout_s=0)
    )
    monkeypatch.setattr(ai_review, "check_active", lambda *_a, **_k: (True, ""))
    monkeypatch.setattr(ai_review, "prepare_gpu", lambda *_a, **_k: None)
    monkeypatch.setattr(ai_review, "STALL_SECONDS", 0.4)
    return ai_review


def _mask_review(project: Path, names: list[str]):
    def run(project_dir: Path, scope: str, *, kind: str, settings: Any = None, logger: Any = print,
            progress: Any = None, **_k: Any) -> Any:
        report = review.ReviewReport(scope=scope, status="ok")
        report.privacy = review._prepare_privacy(
            project, _settings(), _realism(names), lambda text: logger(f"[AI review] {text}"), report
        )
        return report

    return run


def _controlled_time(monkeypatch: pytest.MonkeyPatch, guard: Any) -> FakeClock:
    """The guard and the pre-step see only the time the labeler spends on images: the start of the thread, imports, the
    index and nvidia-smi after the last image (0.3 s of the 0.4 s guard on an idle machine) do not count."""
    clock = FakeClock()
    monkeypatch.setattr(guard, "time", clock)
    monkeypatch.setattr(review, "time", clock)
    return clock


def test_hang_guard_sees_progress_during_a_long_mask_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, guard_env: Any
) -> None:
    project, names = _project_with_images(tmp_path, 12)
    clock = _controlled_time(monkeypatch, guard_env)
    _inject(monkeypatch, SlowLabeler(delay=0.1, clock=clock))  # 1.2 s of masks, 3x the (patched) 0.4 s hang guard
    monkeypatch.setattr(review, "PRIVACY_HEARTBEAT_S", 0.05)
    monkeypatch.setattr(review, "run_review", _mask_review(project, names))
    lines: list[str] = []

    report = guard_env.run_review_step(project, "level_1", "indoor", logger=lines.append, poll_seconds=0.05)

    assert report["status"] == "ok", report.get("reason")
    assert report["privacy"]["built"] == 12
    assert any("privacy masks: " in line and "processed" in line for line in lines)  # the heartbeat lines


def test_without_heartbeats_the_same_build_trips_the_guard_and_names_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, guard_env: Any
) -> None:
    project, names = _project_with_images(tmp_path, 12)
    clock = _controlled_time(monkeypatch, guard_env)
    labeler = SlowLabeler(delay=0.1, clock=clock, hold_at=12)  # the build cannot end before the guard has decided
    _inject(monkeypatch, labeler)
    monkeypatch.setattr(review, "PRIVACY_HEARTBEAT_S", 1000.0)  # heartbeat switched off: the old silent pre-step
    monkeypatch.setattr(review, "run_review", _mask_review(project, names))
    lines: list[str] = []

    report = guard_env.run_review_step(project, "level_1", "indoor", logger=lines.append, poll_seconds=0.05)

    assert report["status"] == "failed" and "hang guard" in report["reason"]
    assert report["last_activity"].startswith("privacy masks: preparing 12 measured photos")
    assert any("last activity" in line for line in lines)
    labeler.release.set()  # let the abandoned build finish before tmp_path is removed
    for thread in threading.enumerate():
        if thread.name == "ai-review-level_1":
            thread.join(60)


# ------------------------------------------------------------------------------------------- timings in the report
def test_pre_step_timings_and_privacy_summary_are_in_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import test_ai_review_visual_flow as flow
    from assistant_synthetic import LEVEL_ID, make_project
    from samcloud.assistant.knowledge import paths
    from samcloud.assistant.visual import realism
    from test_assistant_agent import FakeProvider

    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv(paths.ENV_KNOWLEDGE_DIR, str(tmp_path / "knowledge"))
    monkeypatch.setenv(paths.ENV_BASELINE_DIR, str(tmp_path / "base"))
    monkeypatch.delenv("SAMCLOUD_AI_REVIEW", raising=False)
    monkeypatch.setenv("SAMCLOUD_AI_SCRIPTS", "0")
    realism.clear_states()
    project = make_project(tmp_path, with_cloud=True)
    provider = FakeProvider([flow.verdict() for _ in range(12)], images=True)
    flow._use(monkeypatch, provider, flow.FakeRealism())
    seen: list[list[str]] = []

    def ensure(project_: Any, views: Any = None, **kwargs: Any) -> dict[str, Any]:
        if kwargs.get("heartbeat") is not None:  # the review pre-step (on-demand dossier photo masks have none)
            seen.append(list(views or []))
            kwargs["heartbeat"](1, 1, 1)
        return {"status": pm.STATUS_OK, "built": len(views or []), "reused": 0, "missing": [], "skipped": []}

    monkeypatch.setattr(pm, "ensure_privacy_masks", ensure)
    lines: list[str] = []
    try:
        report = review.run_review(
            project, LEVEL_ID, kind="indoor",
            settings=flow._settings(text_only=False, review_photos=True),
            creds=flow.CREDS, logger=lines.append,
        )
    finally:
        realism.clear_states()

    assert report.photos_enabled and provider.requests  # the review reached the model
    assert len(seen) == 1 and len(seen[0]) == 30 and seen[0][0] == "v003"  # measured views only, hotspot first
    for key in ("setup", "tournament", "realism", "planning", "privacy_masks", "dossiers", "total"):
        assert key in report.prestep_seconds
    assert report.privacy["requested"] == 30 and report.privacy["built"] == 30
    assert any("pre-steps before the first model call: setup" in line for line in lines)
    stored = json.loads(review.report_path(project, LEVEL_ID).read_text(encoding="utf-8"))[-1]
    assert "prestep_seconds" in stored and stored["privacy"]["status"] == pm.STATUS_OK
