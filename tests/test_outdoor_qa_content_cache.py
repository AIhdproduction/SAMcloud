# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Outdoor QA result cache keyed on the CAD *content*: the same IFC + DXF (only write time / per-save GUIDs differ) reuses
the stored rule results, a changed IFC, DXF, count or config runs the checks again.  The base QA of the next batch reuses
the results of the accepted proposal of the batch before (same content, other scene hash)."""

from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from samcloud.assistant.domains import outdoor_qa

DXF_TEMPLATE = """  0
SECTION
  2
HEADER
  9
$ACADVER
  1
AC1032
  9
$TDCREATE
 40
{stamp}
  9
$TDUPDATE
 40
{stamp2}
  9
$FINGERPRINTGUID
  2
{{{guid}}}
  9
$INSUNITS
 70
6
  0
ENDSEC
  0
SECTION
  2
ENTITIES
  0
LINE
  8
S-CURB
 10
{x:.4f}
 20
1228000.5
  0
ENDSEC
  0
EOF
"""

IFC_TEMPLATE = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('SAMcloud export'),'2;1');
FILE_NAME('outdoor.ifc','{stamp}',('SAMcloud'),(''),'IfcOpenShell','SAMcloud','');
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCPROJECT('1zZxLST3fI6uc_uK9VmAG2',$,'SAMcloud',$,$,$,$,$,$);
#2=IFCCARTESIANPOINT(({x:.4f},0.,{z:.4f}));
ENDSEC;
END-ISO-10303-21;
"""


def _write(out: Path, x: float, z: float) -> tuple[Path, Path]:
    """IFC + DXF of one 'scene' (x, z); write time and save GUID are random on every write."""
    out.mkdir(parents=True, exist_ok=True)
    rnd = random.Random()
    ifc, dxf = out / "outdoor.ifc", out / "outdoor.dxf"
    ifc.write_text(IFC_TEMPLATE.format(stamp=f"2026-12-03T0{rnd.randint(0, 9)}:{rnd.randint(10, 59)}:00+01:00", x=x, z=z),
                   encoding="utf-8")
    dxf.write_text(DXF_TEMPLATE.format(stamp=2461378 + rnd.random(), stamp2=2461378 + rnd.random(),
                                       guid=f"{rnd.getrandbits(64):016X}", x=x), encoding="utf-8")
    return ifc, dxf


@pytest.fixture()
def fake_chain(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """cad_qa with a fake builder / writer / checks: the 'scene' is a dict {x, z, counts}."""
    from samcloud.assistant.domains import outdoor_pipeline, outdoor_scene
    from samcloud.drone import qa_cad, run_environment

    state: dict[str, Any] = {"checks": 0}
    monkeypatch.setattr(outdoor_qa, "frame_of", lambda scene: SimpleNamespace(epsg=2056))
    monkeypatch.setattr(outdoor_qa, "scene_counts", lambda built: dict(built["counts"]))
    monkeypatch.setattr(outdoor_scene, "cache_dir", lambda project: Path(project))
    monkeypatch.setattr(run_environment, "build_scene_outputs",
                        lambda project, cfg, cache, edited_scene, frame: (edited_scene, None, None))
    monkeypatch.setattr(run_environment, "write_cad_exports",
                        lambda built, dxf_result, frame, cfg, ifc_path, dxf_path: _write(Path(ifc_path).parent,
                                                                                          built["x"], built["z"]))

    def check_dxf(path, cfg):
        state["checks"] += 1
        x = float(Path(path).read_text(encoding="utf-8").split("S-CURB\n 10\n")[1].split("\n")[0])
        return [{"rule": "5_curb", "ok": x < 10.0, "value": x, "offenders": [] if x < 10.0 else [f"curb at {x:.4f}"]}]

    monkeypatch.setattr(qa_cad, "check_dxf", check_dxf)
    monkeypatch.setattr(qa_cad, "check_ifc", lambda path, cfg: [{"rule": "12_openings", "ok": True, "value": {}, "offenders": []}])
    monkeypatch.setattr(qa_cad, "count_consistency",
                        lambda counts, dxf, ifc: [{"rule": "15_count_tree", "ok": True, "value": dict(counts), "offenders": []}])
    monkeypatch.setattr(outdoor_pipeline, "adjust_manual_qa", lambda results, dxf, ifc: results)
    return state


def _scene(x: float = 3.1234, z: float = 417.5, trees: int = 7) -> dict[str, Any]:
    return {"x": x, "z": z, "counts": {"tree": trees}}


def test_same_content_reuses_the_results_changed_content_recomputes(tmp_path, fake_chain) -> None:
    cfg = {"openings": {"window_min_sill_m": 0.4}}
    first, _ifc, _dxf = outdoor_qa.cad_qa(tmp_path, _scene(), tmp_path / "a", config=cfg, content_cache=tmp_path)
    assert fake_chain["checks"] == 1
    again, _ifc, _dxf = outdoor_qa.cad_qa(tmp_path, _scene(), tmp_path / "b", config=cfg, content_cache=tmp_path)
    assert fake_chain["checks"] == 1 and again == first  # other folder, other write time / GUID: reused
    for changed in (_scene(x=12.5001), _scene(z=417.5007), _scene(trees=8)):
        outdoor_qa.cad_qa(tmp_path, changed, tmp_path / "c", config=cfg, content_cache=tmp_path)
    assert fake_chain["checks"] == 4
    outdoor_qa.cad_qa(tmp_path, _scene(), tmp_path / "d", config={"openings": {"window_min_sill_m": 0.5}},
                      content_cache=tmp_path)
    assert fake_chain["checks"] == 5  # another QA config is another key
    outdoor_qa.cad_qa(tmp_path, _scene(), tmp_path / "e", config=cfg)  # no cache folder: always checked
    assert fake_chain["checks"] == 6
    stale, _ifc, _dxf = outdoor_qa.cad_qa(tmp_path, _scene(x=12.5001), tmp_path / "f", config=cfg, content_cache=tmp_path)
    assert fake_chain["checks"] == 6 and stale[0]["offenders"] == ["curb at 12.5001"]


def test_next_batch_base_reuses_the_accepted_proposal(tmp_path, fake_chain, monkeypatch: pytest.MonkeyPatch) -> None:
    from samcloud.drone import contracts

    monkeypatch.setattr(contracts, "load_drone_config", lambda: {"q": 1})
    outdoor_qa._BASELINE_CACHE.clear()
    hashes = iter(f"scene-{i}" for i in range(100))
    monkeypatch.setattr(outdoor_qa, "_baseline_key", lambda project, base: next(hashes))
    base, proposal = _scene(), _scene(x=4.0)
    result = outdoor_qa.run_outdoor_qa(tmp_path, proposal, base, work_dir=tmp_path / "qa")
    assert result.ok and fake_chain["checks"] == 2  # base + proposal
    # next batch: the accepted proposal is the base (new scene hash), a new proposal
    outdoor_qa.run_outdoor_qa(tmp_path, _scene(x=5.0), proposal, work_dir=tmp_path / "qa")
    assert fake_chain["checks"] == 3  # only the new proposal was checked
    # a changed base (other content) is checked again
    outdoor_qa.run_outdoor_qa(tmp_path, _scene(x=5.0), _scene(x=6.0), work_dir=tmp_path / "qa")
    assert fake_chain["checks"] == 4
    outdoor_qa._BASELINE_CACHE.clear()


def test_content_bytes_drop_only_the_volatile_parts(tmp_path) -> None:
    ifc_a, dxf_a = _write(tmp_path / "a", 1.0, 2.0)
    ifc_b, dxf_b = _write(tmp_path / "b", 1.0, 2.0)
    assert ifc_a.read_bytes() != ifc_b.read_bytes() or dxf_a.read_bytes() != dxf_b.read_bytes()
    assert outdoor_qa._ifc_content_bytes(ifc_a.read_bytes()) == outdoor_qa._ifc_content_bytes(ifc_b.read_bytes())
    assert outdoor_qa._dxf_content_bytes(dxf_a.read_bytes()) == outdoor_qa._dxf_content_bytes(dxf_b.read_bytes())
    kept = outdoor_qa._dxf_content_bytes(dxf_a.read_bytes())
    assert b"$INSUNITS" in kept and b"$TDCREATE" not in kept and b"S-CURB" in kept
    ifc_c, dxf_c = _write(tmp_path / "c", 1.0001, 2.0)
    assert outdoor_qa._ifc_content_bytes(ifc_a.read_bytes()) != outdoor_qa._ifc_content_bytes(ifc_c.read_bytes())
    assert outdoor_qa._dxf_content_bytes(dxf_a.read_bytes()) != outdoor_qa._dxf_content_bytes(dxf_c.read_bytes())
    key = outdoor_qa.content_key(ifc_a, dxf_a, {"tree": 1}, {})
    assert key == outdoor_qa.content_key(ifc_b, dxf_b, {"tree": 1}, {})
    assert key != outdoor_qa.content_key(ifc_a, dxf_a, {"tree": 2}, {})
