# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""``check_ifc`` builds each element's world mesh once per QA run (terrain used to be rebuilt by every rule); the
results are identical with and without the shared geometry."""

from __future__ import annotations

import ifcopenshell.geom
import numpy as np

from samcloud.drone import qa_cad
from test_drone_qa_cad import _add_curb, _add_pavement, _add_terrain, _add_tree, _new_ifc, _save


def _model(tmp_path):
    f, body = _new_ifc()
    _add_terrain(f, body)
    _add_pavement(f, body)
    _add_curb(f, body)
    _add_tree(f, body, 100)
    return _save(f, tmp_path)


def _count_shapes(monkeypatch) -> list[int]:
    real = ifcopenshell.geom.create_shape
    counter = [0]

    def spy(*args, **kwargs):
        counter[0] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(ifcopenshell.geom, "create_shape", spy)
    return counter


def test_each_element_triangulated_once_per_run(tmp_path, monkeypatch) -> None:
    path = _model(tmp_path)
    counter = _count_shapes(monkeypatch)
    qa_cad.check_ifc(path)
    shared = counter[0]
    counter[0] = 0
    monkeypatch.setattr(qa_cad, "shared_geometry", lambda: __import__("contextlib").nullcontext())
    qa_cad.check_ifc(path)
    unshared = counter[0]
    assert shared > 0
    assert shared < unshared  # terrain (and pavements) were rebuilt per rule without the memo


def test_results_equal_with_and_without_shared_geometry(tmp_path, monkeypatch) -> None:
    path = _model(tmp_path)
    with_cache = qa_cad.check_ifc(path)
    monkeypatch.setattr(qa_cad, "shared_geometry", lambda: __import__("contextlib").nullcontext())
    without = qa_cad.check_ifc(path)
    assert with_cache == without


def test_memo_is_scoped_and_returns_independent_copies(tmp_path) -> None:
    import ifcopenshell

    ifc = ifcopenshell.open(str(_model(tmp_path)))
    terrain = qa_cad._terrain_elements(ifc)[0]
    assert qa_cad._MESH_MEMO.get() is None
    with qa_cad.shared_geometry():
        first = qa_cad._world_mesh(terrain)
        first[0][:] = 999.0
        second = qa_cad._world_mesh(terrain)
        assert not np.allclose(second[0], 999.0)
        with qa_cad.shared_geometry():  # re-entrant: same memo
            assert len(qa_cad._MESH_MEMO.get()) == 1
    assert qa_cad._MESH_MEMO.get() is None
