# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The privacy-mask pre-step budget scales with the number of photos (a drone test project: 122 photos, 240 s fixed budget
held back 29).  Measured: ~22-27 s model start, then 3.5-3.8 s per mask.  The fail-closed rule is unchanged."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from samcloud.assistant import review
from samcloud.assistant.visual import privacy_masks as pm
from test_ai_review_prestep_bounds import SlowLabeler, _inject, _project_with_images, _realism

MEASURED_PER_MASK_S = 3.8  # slowest measured seconds per mask (drone test project: 211 s / 55 masks)
MEASURED_STARTUP_S = 27.0  # slowest measured first-mask time (model load)


def _auto(**values: Any) -> SimpleNamespace:
    return SimpleNamespace(privacy_prestep_s=0, **values)


def test_122_photos_get_a_budget_for_all_masks() -> None:
    budget, how = review.privacy_prestep_budget(_auto(), 122)
    assert budget >= MEASURED_STARTUP_S + MEASURED_PER_MASK_S * 122  # 490.6 s needed, was 240 s
    assert budget <= review.PRIVACY_PRESTEP_MAX_S
    assert how.startswith("auto") and "122" in how


def test_few_photos_keep_the_old_minimum_and_huge_counts_are_capped() -> None:
    assert review.privacy_prestep_budget(_auto(), 10)[0] == 240.0
    assert review.privacy_prestep_budget(None, 0)[0] == 240.0
    assert review.privacy_prestep_budget(_auto(), 100000)[0] == review.PRIVACY_PRESTEP_MAX_S


def test_explicit_setting_wins() -> None:
    budget, how = review.privacy_prestep_budget(SimpleNamespace(privacy_prestep_s=60.0), 122)
    assert budget == 60.0 and "setting" in how
    assert review.privacy_prestep_budget(SimpleNamespace(privacy_prestep_s=5000.0), 3)[0] == 5000.0


def test_default_setting_is_automatic() -> None:
    from samcloud.assistant.settings import AssistantSettings

    assert float(AssistantSettings().privacy_prestep_s) == 0.0


def test_log_line_shows_budget_and_derivation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project, names = _project_with_images(tmp_path, 3)
    _inject(monkeypatch, SlowLabeler())
    lines: list[str] = []
    summary = review._prepare_privacy(project, _auto(), _realism(names), lines.append, review.ReviewReport())
    assert summary["budget_s"] == 240.0
    assert any("budget 240 s, auto:" in line for line in lines)


def test_budget_exhausted_remaining_photos_are_withheld_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project, names = _project_with_images(tmp_path, 10)
    offset = {"s": 0.0}
    real = time.monotonic
    monkeypatch.setattr(time, "monotonic", lambda: real() + offset["s"])

    class ClockLabeler(SlowLabeler):
        def label_image_scores(self, image: Any, *, progress: Any = None, cancel: Any = None):
            offset["s"] += 100.0  # fake clock: every mask costs 100 s
            return super().label_image_scores(image)

    labeler = ClockLabeler()
    _inject(monkeypatch, labeler)
    summary = review._prepare_privacy(
        project, SimpleNamespace(privacy_min_gpu_gb=6.0, privacy_prestep_s=350.0), _realism(names),
        lambda _t: None, review.ReviewReport(),
    )
    built = set(labeler.seen)
    assert summary["status"] == pm.STATUS_MISSING and 1 <= len(built) < 10
    assert summary["skipped"] == 10 - len(built)
    import cv2

    for name in names:
        path = project / "processing_cache" / "dense" / "images" / name
        rgb = cv2.imread(str(path))[..., ::-1].copy()
        assert (pm.privacy_image(project, path, rgb) is not None) == (name in built)  # never unmasked
