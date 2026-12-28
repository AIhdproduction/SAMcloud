# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""P0.6: building dossiers get photos.

Two changes are covered here:

* :func:`samcloud.assistant.photos._rank_views` must accept a view of a large object that covers more than the
  frame (its ``inside_share`` can never reach 0.6) while a normal small element that is only partly in the picture
  is still rejected below 0.6.
* :meth:`samcloud.assistant.dossier.build.DossierBuilder.build_all` must build the photo-carrying elements
  (outdoor buildings / indoor rooms and walls) first and let them use the photo-budget reserve, so the 0.7 cut
  cannot starve them.

Synthetic cameras / items only, no project data, no network.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from samcloud.assistant import photos
from samcloud.assistant.dossier import DossierBuilder, Item
from samcloud.assistant.dossier.adapters import Adapter
from samcloud.tools.class_audit.cameras import look_at


def _model(*views: Any) -> Any:
    return photos._Model(
        SimpleNamespace(),
        list(views),
        np.asarray([view.center for view in views], dtype=float),
    )


def _down_view() -> Any:
    return look_at(
        (0.0, 0.0, 100.0), (0.0, 0.0, 0.0), fov_deg=50.0, width=100, height=100
    )


# ------------------------------------------------------------------------------------------- view ranking


def test_a_large_building_that_covers_the_frame_gets_an_accepted_view() -> None:
    # 200 m x 200 m building seen from 100 m up: the frame shows ~93 m x 93 m, so its projected box is ~2.1 frames
    # wide and inside_share is far below 0.6.  The large-object rule must still accept the view.
    ring = [[-100.0, -100.0], [100.0, -100.0], [100.0, 100.0], [-100.0, 100.0]]
    points = photos.sample_points(ring, 0.0, 20.0)
    ranked = photos._rank_views(_model(_down_view()), points, max_distance=None)
    assert ranked, "a large building filling the picture must be an accepted view"
    _score, view, rect = ranked[0]
    assert (
        view.width == 100 and rect[2] - rect[0] > 60
    )  # a real part of the building is in the crop


def test_a_small_element_partly_outside_the_picture_is_still_rejected() -> None:
    # a small element whose box is cut off so only ~0.5 of it lies in the frame stays below the unchanged 0.6
    ring = [[36.0, -5.0], [56.0, -5.0], [56.0, 5.0], [36.0, 5.0]]
    points = photos.sample_points(ring, 0.0, 5.0)
    ranked = photos._rank_views(_model(_down_view()), points, max_distance=None)
    assert ranked == [], "normal small elements keep the strict 0.6 inside-share"


def test_buildings_prefer_facade_oblique_views_over_straight_down() -> None:
    ring = [[-10.0, -10.0], [10.0, -10.0], [10.0, 10.0], [-10.0, 10.0]]
    points = photos.sample_points(ring, 0.0, 10.0)
    centre = points.mean(axis=0)
    nadir = look_at(
        (0.0, 0.0, 100.0),
        (0.0, 0.0, 0.0),
        fov_deg=50.0,
        width=200,
        height=200,
        name="nadir",
    )
    facade = look_at(
        (80.0, 0.0, 60.0),
        (0.0, 0.0, 0.0),
        fov_deg=50.0,
        width=200,
        height=200,
        name="facade",
    )
    model = _model(nadir, facade)
    plain = [
        view.name
        for _score, view, _rect in photos._rank_views(model, points, max_distance=None)
    ]
    oblique = [
        view.name
        for _score, view, _rect in photos._rank_views(
            model, points, max_distance=None, prefer_oblique=True
        )
    ]
    assert (
        plain[0] == "nadir"
    )  # without the building preference the two views are close enough
    assert oblique[0] == "facade"
    assert photos._elevation_deg(facade, centre) < photos._elevation_deg(nadir, centre)


# ---------------------------------------------------------------------------------------- build order / budget


class _OrderAdapter(Adapter):
    kind = "outdoor"

    def __init__(self, project: Path, items: list[Item]) -> None:
        super().__init__(project, "site", SimpleNamespace(), cloud=object())
        self._fake_items = items

    def items(self) -> list[Item]:
        return self._fake_items

    def photo_priority(self, item: Item) -> bool:
        return item.kind == "building"

    def photos(
        self, item: Item, max_images: int
    ) -> dict[str, Any]:  # pragma: no cover - build is faked below
        return {"views": [], "images": [], "reason": "test"}

    def stamp(self) -> str:
        return "test-stamp"


def _item(item_id: str, kind: str) -> Item:
    return Item(
        item_id,
        kind,
        kind,
        item_id,
        np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=float),
        (0.0, 2.0),
        signature=item_id,
    )


def test_build_order_gives_buildings_photos_before_the_cut(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from samcloud.assistant.dossier import build as build_module

    # deterministic clock: every call advances 20 s; deadline 100 s -> 0.7 * 100 = 70 s is the normal photo cut
    clock = {"now": 0.0}

    def monotonic() -> float:
        value = clock["now"]
        clock["now"] += 20.0
        return value

    monkeypatch.setattr(build_module, "time", SimpleNamespace(monotonic=monotonic))
    items = [_item("building-1", "building"), _item("building-2", "building")]
    items += [_item(f"fence-{number}", "fence") for number in range(1, 5)]
    adapter = _OrderAdapter(tmp_path, items)
    builder = DossierBuilder(adapter, photos=True)
    seen: dict[str, bool | None] = {}

    def fake_build(
        item: Item,
        *,
        photos: bool | None = None,
        force: bool = False,
        pending: Any = None,
        auto_splat: bool = False,
    ) -> dict[str, Any]:
        seen[item.id] = photos
        return {
            "id": item.id,
            "kind": item.kind,
            "type": item.type,
            "text": item.id,
            "problems": [],
        }

    monkeypatch.setattr(builder, "build", fake_build)
    result = builder.build_all(clusters=False, deadline=100.0)

    # buildings are built first, so the photo cut (70 s) comes after both of them
    assert list(seen)[:2] == ["building-1", "building-2"]
    assert seen["building-1"] is True and seen["building-2"] is True
    # a normal item after 70 s gets no photos any more; items beyond the deadline are left for later
    assert seen["fence-1"] is True and seen["fence-2"] is False
    assert result["stats"]["missing"] == 2


def test_a_photo_selection_change_rebuilds_only_photo_dossiers(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from samcloud.assistant.dossier import build as build_module

    adapter = _OrderAdapter(tmp_path, [_item("building-1", "building")])
    builder = DossierBuilder(adapter, photos=True)
    item = adapter.items()[0]
    photo_key = builder.key(item, True)
    plain_key = builder.key(item, False)
    monkeypatch.setattr(build_module, "PHOTO_VERSION", 1)
    assert builder.key(item, False) == plain_key, (
        "dossiers without photos keep their cache key"
    )
    assert builder.key(item, True) != photo_key, (
        "cached photo dossiers are rebuilt after an algorithm change"
    )
