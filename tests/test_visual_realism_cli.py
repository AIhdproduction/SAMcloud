# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""End-to-end test of the realism CLI (``python -m samcloud.assistant.visual.realism``).

A tiny synthetic drone project (``project.samcloud.yml`` + ``products/environment/cache/scene.pkl`` holding a
:class:`samcloud.bim.core.model.Scene` with one sloped terrain mesh and one road pavement, no cameras / views)
is measured by the real entry point in a subprocess.  Even without photos the CLI must exit 0, write
``visual_mismatch.json`` (versioned payload with ``kind``, ``summary``, ``elements``, ``views``) and
``realism_timings.json`` into ``--out``, and print a JSON summary on stdout.  There is no ``summary.json``
writer: the summary lives inside ``visual_mismatch.json``.
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _tiny_scene():
    """A Scene with a gently sloping 3x3 terrain mesh and a small road pavement on it (off-grid coordinates)."""
    from samcloud.bim.core.model import (
        PavementElement,
        PavementParams,
        Scene,
        TerrainElement,
        TerrainParams,
    )

    xs = (0.13, 10.07, 20.01)
    ys = (0.17, 8.08, 15.99)
    vertices = [
        (x, y, 0.04 * i + 0.03 * j) for j, y in enumerate(ys) for i, x in enumerate(xs)
    ]
    triangles = []
    for j in range(2):
        for i in range(2):
            a = j * 3 + i
            triangles += [(a, a + 1, a + 4), (a, a + 4, a + 3)]
    terrain = TerrainElement(
        id="terrain-1", params=TerrainParams(vertices=vertices, triangles=triangles)
    )
    pavement = PavementElement(
        id="pavement-1",
        params=PavementParams(
            vertices=[
                (2.13, 3.17, 0.09),
                (17.87, 3.17, 0.15),
                (17.87, 6.83, 0.17),
                (2.13, 6.83, 0.11),
            ],
            triangles=[(0, 1, 2), (0, 2, 3)],
            kind="road",
        ),
    )
    return Scene(elements={terrain.id: terrain, pavement.id: pavement})


@pytest.fixture(scope="module")
def cli_run():
    """Build the tiny project below SAMCLOUD_TEST_WORKDIR (outside the repo) and run the CLI once."""
    root = Path(os.environ["SAMCLOUD_TEST_WORKDIR"])
    root.mkdir(parents=True, exist_ok=True)
    root = Path(
        os.path.realpath(root)
    )  # expand Windows 8.3 short names, like the conftest tmp_path does
    base = root / f"p1c_cli_{uuid.uuid4().hex}"
    project = base / "project"
    out = base / "out"
    (project / "products" / "environment" / "cache").mkdir(parents=True)
    (project / "project.samcloud.yml").write_text(
        "name: p1c_cli\nmode: outdoor\nacquisition:\n  type: drone_gps\n",
        encoding="utf-8",
    )
    with (project / "products" / "environment" / "cache" / "scene.pkl").open(
        "wb"
    ) as handle:
        pickle.dump({"scene": _tiny_scene()}, handle)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "samcloud.assistant.visual.realism",
            "--project",
            str(project),
            "--out",
            str(out),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    return SimpleNamespace(proc=proc, project=project, out=out, base=base)


def test_cli_exits_zero_and_prints_a_json_summary(cli_run):
    proc = cli_run.proc
    assert proc.returncode == 0, (
        f"CLI failed\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    payload = json.loads(proc.stdout)
    assert "mismatch" in payload and "realism_photo" in payload
    assert str(payload["mismatch"]).endswith("visual_mismatch.json")


def test_cli_writes_visual_mismatch_json(cli_run):
    assert cli_run.proc.returncode == 0, cli_run.proc.stderr
    path = cli_run.out / "visual_mismatch.json"
    assert path.is_file(), f"missing {path}\nstderr:\n{cli_run.proc.stderr}"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["version"] == "1"
    assert data["kind"] == "outdoor"
    summary = data["summary"]
    for key in (
        "realism_photo",
        "depth",
        "edges",
        "silhouette",
        "silhouette_iou",
        "seen_empty",
    ):
        assert key in summary, f"summary lacks {key!r}: {sorted(summary)}"
    assert isinstance(data["elements"], dict)
    assert (
        isinstance(data["views"], int) and data["views"] == 0
    )  # the tiny project has no photos
    assert isinstance(data["seconds"], float)
    assert isinstance(data["notes"], list)


def test_cli_writes_realism_timings_json(cli_run):
    assert cli_run.proc.returncode == 0, cli_run.proc.stderr
    path = cli_run.out / "realism_timings.json"
    assert path.is_file(), f"missing {path}\nstderr:\n{cli_run.proc.stderr}"
    timings = json.loads(path.read_text(encoding="utf-8"))
    for key in ("load_s", "measure_s", "full_s", "views", "incremental"):
        assert key in timings, f"timings lack {key!r}: {sorted(timings)}"
    assert timings["views"] == 0
    assert timings["incremental"] == []  # no measured elements to rescore without views
