# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The self-contained splat viewer page: offline files, start view, modes, drag direction and error texts."""

import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from share_browser import CHROME, browse

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / "samcloud" / "viewer" / "splat_viewer"
VIEW = "(() => { const v = splatPage.navigation.view; return [...v.position.toArray(), v.yaw, v.pitch]; })()"


def _write_room(path: Path) -> int:
    """A closed 8 x 6 x 3 m box of round grey splats as a 3DGS PLY."""
    rng = np.random.default_rng(1)
    size, points = np.array([8.0, 6.0, 3.0]), rng.random((6000, 3))
    wall = rng.integers(0, 3, len(points))
    points[np.arange(len(points)), wall] = rng.integers(0, 2, len(points))
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    rows = np.zeros((len(points), len(names)), "<f4")
    rows[:, :3] = points * size
    rows[:, 3:6] = rng.random((len(points), 1)) * 2 - 0.5
    rows[:, 6], rows[:, 7:10], rows[:, 10] = 4, math.log(0.08), 1
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(points)}", *(f"property float {n}" for n in names), "end_header", ""]
    path.write_bytes("\n".join(header).encode() + rows.tobytes())
    return len(points)


@pytest.fixture
def site(tmp_path: Path) -> Path:
    root = tmp_path / "site"
    shutil.copytree(VIEWER, root / "viewer")
    (root / "data/web").mkdir(parents=True)
    files = {}
    for name in ("fine", "compact"):
        path = root / f"data/web/{name}.ply"
        count = _write_room(path)
        files[name] = {"path": f"web/{name}.ply", "bytes": path.stat().st_size, "splats": count, "sh_degree": 0}
    meta = {
        "schema": 1, "quality": "fine", "environment": "indoor", "files": files, "default_file": "fine", "eye_height_m": 1.6,
        "bounds": {"min": [0, 0, 0], "max": [8, 6, 3]}, "floors": [{"z": 0.0}],
        "start_views": [{"position": [2, 3, 1.6], "look_at": [7, 3, 1.6], "label_de": "Stube", "label_en": "Living room"},
                        {"position": [6, 3, 1.6], "look_at": [1, 3, 1.6]}],
    }
    (root / "data/splat_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


def test_page_is_offline_and_carries_the_licences():
    for name in ("index.html", "app.js", "navigation.js", "style.css", "language.js"):
        text = (VIEWER / name).read_text(encoding="utf-8")
        assert "SPDX-License-Identifier: AGPL-3.0-only" in text
        assert not re.findall(r"https?://(?!github\.com/AIhdproduction/SAMcloud)", text), name
    for library in ("three", "spark"):
        assert "Permission is hereby granted" in (VIEWER / "vendor" / library / "LICENSE").read_text(encoding="utf-8")
    vendored = (VIEWER / "vendor/three/three.module.js").read_bytes()
    assert vendored == (ROOT / "assets/vendor/three/three.module.js").read_bytes()


def test_language_file_differs_from_the_share_pages_only_at_the_start():
    ours = (VIEWER / "language.js").read_text(encoding="utf-8")
    theirs = (ROOT / "samcloud/share/viewer_template/js/language.js").read_text(encoding="utf-8")
    code = ours.replace('known(new URLSearchParams(location.search).get("lang")) || ', "")
    assert code.split("*/", 1)[1] == theirs.split("*/", 1)[1]


@pytest.mark.skipif(not CHROME.is_file(), reason="Chrome is not installed")
def test_start_view_modes_and_drag_direction(site: Path, tmp_path: Path):
    with browse(site, tmp_path / "profile") as page:
        page.open("viewer/index.html?base=../data&lang=en", 1000, 700)
        page.wait("document.body.dataset.ready === 'fine'")
        assert page.js(VIEW) == pytest.approx([2, 3, 1.6, -math.pi / 2, 0], abs=1e-3)
        assert page.js("document.querySelector('.label').textContent") == "Visualisation, not survey data"
        assert page.js("[...document.getElementById('place').options].map(o => o.text)") == ["Living room", "Place 2"]
        picture = page.screenshot()
        assert picture[200:600].mean() > 25  # a room, not a black page

        page.mouse((600, 400), (500, 400), (400, 400))
        page.wait(f"{VIEW}[3] < -{math.pi / 2} - 0.4")  # hand to the left: the view turns to the right
        x, y, z = page.js(VIEW)[:3]
        assert (x, y, z) == pytest.approx((2, 3, 1.6))

        page.js("document.querySelector('[data-mode=free]').click(); splatPage.navigation.goTo({ position: splatPage.meta.starts[1].position.clone().set(7.9, 5.9, 2.9), yaw: 0, pitch: 0.3 })")
        page.js("document.querySelector('[data-mode=eye]').click()")  # from inside a corner to the closest free place
        page.wait(f"Math.hypot({VIEW}[0] - 6, {VIEW}[1] - 3) < 0.01 && {VIEW}[4] === 0")
        assert page.js("document.getElementById('place').value") == "1"

        page.js("document.querySelector('[data-mode=cloud]').click()")
        page.mouse((500, 400), (560, 430), (620, 460))
        page.wait(f"Math.abs({VIEW}[3] - {math.pi / 2}) > 0.2")
        assert page.js("Math.abs(splatPage.stage.camera.matrixWorld.elements[2])") < 1e-6  # the horizon stays level
        page.js("document.getElementById('start').click()")
        page.wait(f"Math.abs({VIEW}[0] - 2) < 0.01")
        assert page.js("splatPage.navigation.mode") == "eye"
        assert all(url.startswith((page.origin, "data:", "blob:")) for url in page.requests), page.requests
        assert not page.errors


@pytest.mark.skipif(not CHROME.is_file(), reason="Chrome is not installed")
def test_photos_from_the_air_start_there_and_eye_level_follows_the_ground(site: Path, tmp_path: Path):
    path = site / "data/splat_meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta |= {"environment": "outdoor", "aerial": True, "floors": [], "units_per_metre": 1.0,
             "ground": [[x, 3, 20, 0.5 * x] for x in range(9)],
             "start_views": [{"position": [2, 3, 20], "look_at": [7, 3, 10], "label_de": "", "label_en": ""}]}
    path.write_text(json.dumps(meta), encoding="utf-8")
    with browse(site, tmp_path / "profile") as page:
        page.open("viewer/index.html?base=../data&lang=en", 1000, 700)
        page.wait("document.body.dataset.ready === 'fine'")
        assert page.js("splatPage.navigation.mode") == "free" and page.js(VIEW)[2] == pytest.approx(20)
        page.js("document.querySelector('[data-mode=eye]').click()")
        page.wait(f"Math.abs({VIEW}[2] - 2.6) < 0.5 && {VIEW}[4] === 0")  # ground 1 m + eye height
        page.js("splatPage.navigation.press('KeyW')")  # uphill
        page.wait(f"{VIEW}[0] > 5")
        page.js("splatPage.navigation.release('KeyW')")
        assert page.js(VIEW)[2] > 3.2


@pytest.mark.skipif(not CHROME.is_file(), reason="Chrome is not installed")
def test_phone_takes_the_compact_file_and_errors_are_readable(site: Path, tmp_path: Path):
    with browse(site, tmp_path / "profile") as page:
        page.open("viewer/index.html?base=../data&lang=de", 375, 812, phone=True)
        page.wait("document.body.dataset.ready === 'compact'")
        assert page.js("document.documentElement.scrollWidth") == 375
        assert not page.js("document.getElementById('pad').hidden")

        before = page.js(VIEW)
        page.touch([(150, 400), (200, 400)], [(100, 400), (250, 400)])  # two fingers apart: forward
        page.wait(f"{VIEW}[0] > {before[0]} + 0.3")

        (site / "data/web/compact.ply").write_bytes(b"broken")
        page.open("viewer/index.html?base=../data&lang=de&again", 375, 812, phone=True)
        page.wait("document.querySelector('.notice.is-error')")
        assert "konnte nicht geladen werden" in page.js("document.getElementById('notice').innerText")
        page.open("viewer/index.html?base=../nothing&lang=en", 375, 812, phone=True)
        page.wait("document.querySelector('.notice.is-error')")
        assert "No Gaussian splat was found" in page.js("document.getElementById('notice').innerText")
