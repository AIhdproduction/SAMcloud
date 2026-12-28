# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The self-contained splat viewer page: offline files, start view, modes, drag direction and error texts."""

import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from samcloud.splat.export import write_spz
from share_browser import CHROME, browse
from stairwell import WALK

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / "samcloud" / "viewer" / "splat_viewer"
VIEW = "(() => { const v = splatPage.navigation.view; return [...v.position.toArray(), v.yaw, v.pitch]; })()"


def _write_room(path: Path, hedge: bool = False, height: float = 3.0) -> int:
    """A closed 8 x 6 x 3 m (``height``) box of round grey splats as a 3DGS PLY; ``hedge``: a dense wall across it at x = 4.5."""
    rng = np.random.default_rng(1)
    size, points = np.array([8.0, 6.0, height]), rng.random((6000, 3))
    wall = rng.integers(0, 3, len(points))
    points[np.arange(len(points)), wall] = rng.integers(0, 2, len(points))
    if hedge:
        y, z = (axis.ravel() for axis in np.meshgrid(np.arange(0, 6, 0.05), np.arange(0, 3, 0.05)))
        points = np.vstack([points, np.stack([np.full(len(y), 4.5), y, z], 1) / size])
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
        page.wait("document.body?.dataset.ready === 'fine'")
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

        page.js("window.rested = -1")  # at rest nothing is drawn; choosing a place wakes the view
        page.wait("(() => { const same = rested === splatPage.stage.frames; rested = splatPage.stage.frames; return same; })()")
        picture = page.screenshot()
        page.js("(() => { const list = document.getElementById('place'); list.value = '1'; list.dispatchEvent(new Event('change')); })()")
        page.wait("splatPage.stage.frames > rested && splatPage.stage.settled()")
        page.js("new Promise(done => setTimeout(done, 500))")
        assert np.abs(page.screenshot().astype(int) - picture).mean() > 5
        page.js("document.getElementById('start').click()")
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
        page.wait("document.body?.dataset.ready === 'fine'")
        assert page.js("splatPage.navigation.mode") == "free" and page.js(VIEW)[2] == pytest.approx(20)
        page.js("document.querySelector('[data-mode=eye]').click()")
        page.wait(f"Math.abs({VIEW}[2] - 2.6) < 0.5 && {VIEW}[4] === 0")  # ground 1 m + eye height
        page.js("splatPage.navigation.press('KeyW')")  # uphill
        page.wait(f"{VIEW}[0] > 5")
        page.js("splatPage.navigation.release('KeyW')")
        assert page.js(VIEW)[2] > 3.2

        meta["ground"] = [[x, 3, 20, 0.2 * x] for x in (-22, -7, 8, 23)]  # captures 15 m apart: a slope, no steps between them
        path.write_text(json.dumps(meta), encoding="utf-8")
        page.open("viewer/index.html?base=../data&lang=en&again=1", 1000, 700)
        page.wait("document.body?.dataset.ready === 'fine'")
        page.js("document.querySelector('[data-mode=eye]').click()")
        page.wait(f"{VIEW}[4] === 0 && {VIEW}[2] < 10")
        heights = np.array(page.js("""(() => { const nav = splatPage.navigation, out = []; nav.goTo({ position: nav.view.position.clone().set(-7, 3, 0.2), yaw: -Math.PI / 2, pitch: 0 });
          for (let n = 0; n < 650; n++) { nav.press('KeyW'); nav.update(1 / 60); nav.release('KeyW'); out.push(nav.view.position.z); } return out; })()"""))
        assert heights[-1] - heights[0] > 2.8 and np.diff(heights).max() < 0.025  # 2.3 cm forward per frame


@pytest.mark.skipif(not CHROME.is_file(), reason="Chrome is not installed")
def test_eye_level_stays_where_the_photos_show_something(site: Path, tmp_path: Path):
    _write_room(site / "data/web/fine.ply", hedge=True)
    path = site / "data/splat_meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["files"]["fine"].pop("bytes")
    meta |= {"units_per_metre": 1.0, "ground": [[x / 2, y, 1.6, 0.0] for x in range(2, 8) for y in range(1, 6)]}  # only this side of the hedge
    path.write_text(json.dumps(meta), encoding="utf-8")
    place = "splatPage.navigation.goTo({{ position: splatPage.meta.starts[0].position.clone().set({}, {}, 1.6), yaw: {}, pitch: 0 }})"
    east, west = -math.pi / 2, math.pi / 2

    def walk(x: float, y: float, yaw: float, seconds: float = 4) -> list[float]:
        page.js(place.format(x, y, yaw))
        page.js(f"(() => {{ for (let t = 0; t < {seconds}; t += 0.05) {{ splatPage.navigation.press('KeyW'); splatPage.navigation.update(0.05); }} splatPage.navigation.release('KeyW'); }})()")
        return page.js(VIEW)[:3]

    with browse(site, tmp_path / "profile") as page:
        page.open("viewer/index.html?base=../data&lang=en", 1000, 700)
        page.wait("document.body?.dataset.ready === 'fine'")
        assert 4.0 < walk(2, 3, east)[0] < 4.75  # up to the hedge, not through it
        x, y, _ = walk(2, 1.5, east + 0.9)
        assert 4.0 < x < 4.75 and y > 4  # along the hedge instead of stopping
        assert walk(6, 3, west)[0] < 3  # from outside back to the captures, through the hedge
        page.js("document.querySelector('[data-mode=free]').click()")
        assert walk(2, 3, east)[0] > 7

        meta["ground"].append([4.8, 5.6, 1.6, 0.0])  # the closest capture is behind the hedge: no way through either
        path.write_text(json.dumps(meta), encoding="utf-8")
        page.open("viewer/index.html?base=../data&lang=en&again=1", 1000, 700)
        page.wait("document.body?.dataset.ready === 'fine'")
        assert walk(4.3, 5.6, east, 0.5)[0] < 4.6
        assert not page.errors


@pytest.mark.skipif(not CHROME.is_file(), reason="Chrome is not installed")
def test_eye_level_is_steady_on_a_floor_and_smooth_on_stairs(site: Path, tmp_path: Path):
    _write_room(site / "data/web/fine.ply", height=6.0)
    rng, path = np.random.default_rng(3), site / "data/splat_meta.json"
    ground = [[x, y, -0.1 if x > 6 else 0.0] for x in np.arange(0.5, 8, 1.4) for y in np.arange(0.5, 4.5, 1.4)]  # 0.1 m less on the balcony
    lower = len(ground)
    ground += [[1 + s / 4, 5.4, 2.8 * s / 16] for s in range(17)]  # stairs along the wall
    ground += [[x / 4, y / 4, 2.8] for x in range(10, 31) for y in range(2, 23) if x > 20 or y < 15]  # the upper floor above room and balcony
    # held high below and low above: how high the camera was says nothing about the storey
    held = [rng.uniform(1.0, 2.2) if n < lower else rng.uniform(0.2, 0.5) for n in range(len(ground))]
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["files"]["fine"].pop("bytes")
    meta |= {"units_per_metre": 1.0, "bounds": {"min": [0, 0, -0.2], "max": [8, 6, 6]}, "ground": [[float(x), float(y), z + h, z] for (x, y, z), h in zip(ground, held)]}
    path.write_text(json.dumps(meta), encoding="utf-8")

    def walk(points: list[tuple[float, float]], z: float | None = None) -> np.ndarray:
        """Heights of every frame on the way along ``points``."""
        if z is not None:
            page.js(f"splatPage.navigation.goTo({{ position: splatPage.meta.starts[0].position.clone().set({points[0][0]}, {points[0][1]}, {z}), yaw: 0, pitch: 0 }})")
        return np.array(page.js(f"""(() => {{ const nav = splatPage.navigation, out = [];
          for (const [x, y] of {json.dumps(points)}) for (let n = 0; n < 1500; n++) {{
            const p = nav.view.position, d = Math.hypot(x - p.x, y - p.y);
            if (d < 0.02) break;
            nav.view.yaw = Math.atan2(p.x - x, y - p.y); nav.press('KeyW'); nav.update(Math.min(1 / 60, d / 1.4)); nav.release('KeyW');
            out.push(nav.view.position.z); }}
          return out; }})()"""))

    with browse(site, tmp_path / "profile") as page:
        page.open("viewer/index.html?base=../data&lang=en", 1000, 700)
        page.wait("document.body?.dataset.ready === 'fine'")
        room = walk([(0.7, 0.7), (3.6, 0.9), (0.9, 2.6), (3.6, 2.5), (0.8, 1.1), (2.6, 2.6), (3.3, 0.6)], 1.6)
        assert len(room) > 500 and np.ptp(room) == 0 and room[0] == 1.6  # exactly the same height, however the camera was held
        balcony = walk([(3.3, 0.6), (4.5, 2), (7.4, 2)])
        assert balcony[-1] == pytest.approx(1.5, abs=0.04) and np.abs(np.diff(balcony)).max() < 0.005 and np.maximum(np.diff(balcony), 0).sum() < 0.001
        up = walk([(1.0, 5.2), (5.2, 5.4), (7, 5), (7, 1)], 1.6)
        assert up[-1] == pytest.approx(4.4, abs=0.01) and np.abs(np.diff(up)).max() < 0.05  # 2.3 cm per frame forward
        down = walk([(7, 5), (5.2, 5.4), (1.0, 5.2), (1.5, 1)])
        assert down[-1] == pytest.approx(1.6, abs=0.01) and np.abs(np.diff(down)).max() < 0.05

        meta["ground"] = WALK.tolist()  # a real stairwell, up and down again
        path.write_text(json.dumps(meta), encoding="utf-8")
        page.open("viewer/index.html?base=../data&lang=en&again=1", 1000, 700)
        page.wait("document.body?.dataset.ready === 'fine'")
        page.js("splatPage.navigation.setMode('eye')")
        heights = [WALK[0, 3] + 1.6]
        for (x0, y0, *_), (x1, y1, *_) in zip(WALK, WALK[1:]):
            frames = walk([(x0, y0), (x1, y1)], heights[-1])
            assert not len(frames) or np.abs(np.diff(np.r_[heights[-1], frames])).max() < 0.06
            heights.append(frames[-1] if len(frames) else heights[-1])
        late, rising = np.abs(np.array(heights) - 1.6 - WALK[:, 3]), np.gradient(WALK[:, 3])
        assert max(np.median(late[rising > 0.02]), np.median(late[rising < -0.02])) < 0.12 and late.max() < 0.8
        assert not page.errors


@pytest.mark.skipif(not CHROME.is_file(), reason="Chrome is not installed")
def test_phone_takes_the_compact_file_and_errors_are_readable(site: Path, tmp_path: Path):
    with browse(site, tmp_path / "profile") as page:
        page.open("viewer/index.html?base=../data&lang=de", 375, 812, phone=True)
        page.wait("document.body?.dataset.ready === 'compact'")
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


NOTICE = "(document.getElementById('notice').hidden ? '' : document.getElementById('notice').innerText)"
SHOWN = "(button => !document.getElementById(button).hidden)"
# Bytes of the textures on the graphics card, counted from the first call on.
COUNT_TEXTURES = """(() => {
  const gl = WebGL2RenderingContext.prototype, sizes = new Map(), bound = {}, texel = { [0x8D70]: 16, [0x8D8E]: 4, [0x823C]: 8, [0x881A]: 8 };
  const wrap = (name, after) => { const real = gl[name]; gl[name] = function (...args) { const result = real.apply(this, args); after(...args); return result; }; };
  let unit = 0;
  wrap("activeTexture", value => { unit = value; });
  wrap("bindTexture", (target, texture) => { bound[unit + ":" + target] = texture; });
  wrap("texStorage3D", (target, levels, format, w, h, d) => sizes.set(bound[unit + ":" + target], w * h * d * (texel[format] ?? 4)));
  wrap("texImage3D", (target, level, format, w, h, d) => sizes.set(bound[unit + ":" + target], w * h * d * (texel[format] ?? 4)));
  wrap("deleteTexture", texture => sizes.delete(texture));
  window.textureBytes = () => [...sizes.values()].reduce((sum, size) => sum + size, 0);
})()"""


def _large_and_small(site: Path) -> dict:
    """The fine file gets 60 times the splats of the compact one."""
    path, fine = site / "data/splat_meta.json", site / "data/web/fine.ply"
    header, rows = fine.read_bytes().split(b"end_header\n", 1)
    fine.write_bytes(header.replace(b"vertex 6000", b"vertex 360000") + b"end_header\n" + rows * 60)
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["files"]["fine"] |= {"bytes": fine.stat().st_size, "splats": 360000}
    path.write_text(json.dumps(meta), encoding="utf-8")
    return meta


def _choose(page, name: str) -> None:
    page.js(f"(() => {{ const list = document.getElementById('file'); list.value = '{name}'; list.dispatchEvent(new Event('change')); }})()")


@pytest.mark.skipif(not CHROME.is_file(), reason="Chrome is not installed")
def test_switching_keeps_the_place_and_gives_the_memory_back(site: Path, tmp_path: Path):
    _large_and_small(site)
    with browse(site, tmp_path / "profile") as page:
        page.send("Page.enable")
        page.send("Page.addScriptToEvaluateOnNewDocument", source=COUNT_TEXTURES)
        page.open("viewer/index.html?base=../data&lang=en&file=compact", 700, 500)
        page.wait("document.body?.dataset.ready === 'compact' && splatPage.stage.settled()")
        page.js("document.querySelector('[data-mode=free]').click(); splatPage.navigation.goTo({ position: splatPage.meta.starts[0].position.clone().set(3, 2, 1.4), yaw: 0.5, pitch: 0.1 })")
        page.wait("splatPage.stage.settled() && splatPage.stage.camera.position.x === 3")
        small = page.js("textureBytes()")
        for round_trip in range(2):
            _choose(page, "fine")
            page.wait("document.body.dataset.ready === 'fine' && splatPage.stage.settled()")
            page.js("splatPage.navigation.goTo({ position: splatPage.meta.starts[0].position.clone().set(3.9, 2, 1.4), yaw: 0.5, pitch: 0.1 })")
            page.wait("splatPage.stage.settled() && splatPage.stage.camera.position.x === 3.9")
            large = page.js("textureBytes()")
            page.js("splatPage.navigation.goTo({ position: splatPage.meta.starts[0].position.clone().set(3, 2, 1.4), yaw: 0.5, pitch: 0.1 }); window.old = splatPage.stage.mesh; 0")
            _choose(page, "compact")
            page.wait("document.body.dataset.ready === 'compact' && splatPage.stage.settled()")
            page.js("new Promise(done => setTimeout(done, 300))")
            assert large > 10 * small and page.js("textureBytes()") < 2 * small, (small, large, page.js("textureBytes()"))
            assert page.js("old.packedSplats.packedArray === null && splatPage.navigation.mode") == "free"
            assert page.js(VIEW) == pytest.approx([3, 2, 1.4, 0.5, 0.1])
        assert not page.errors


@pytest.mark.skipif(not CHROME.is_file(), reason="Chrome is not installed")
def test_phone_asks_before_the_large_file_and_survives_a_broken_one(site: Path, tmp_path: Path):
    meta = _large_and_small(site)
    with browse(site, tmp_path / "profile") as page:
        fetched = lambda name: [url for url in page.requests if url.endswith(f"{name}.ply")]  # noqa: E731
        page.open("viewer/index.html?base=../data&lang=en", 390, 844, phone=True)
        page.wait("document.body?.dataset.ready === 'compact'")
        assert page.js("(() => { const f = document.getElementById('file'), c = document.createElement('canvas').getContext('2d'); c.font = getComputedStyle(f).font; return f.clientWidth - 30 - c.measureText('By room · 129 MB').width; })()") > 0
        _choose(page, "fine")
        megabytes = round(meta["files"]["fine"]["bytes"] / 1e6)
        assert f"{megabytes} MB" in page.js(NOTICE) and "Load “Fine”?" in page.js(NOTICE) and not fetched("fine")
        page.tap("#cancel")
        page.wait(f"{NOTICE} === '' && document.getElementById('file').value === 'compact'")
        _choose(page, "fine")
        (site / "data/web/fine.ply").write_bytes(b"cut off")  # arrives incomplete: the small one never leaves the screen
        page.tap("#accept")
        page.wait(f"{NOTICE}.includes('“Compact” is shown instead') && {SHOWN}('close')")
        assert fetched("fine") and page.js("splatPage.stage.mesh.numSplats") == 6000 and page.js("document.getElementById('file').value") == "compact"
        page.tap("#close")
        page.wait(f"{NOTICE} === ''")

        meta["files"]["fine"]["bytes"] = len(b"cut off")  # arrives, but cannot be unpacked: the small one is loaded again
        (site / "data/splat_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        for phone in (True, False):
            page.open(f"viewer/index.html?base=../data&lang=en&{phone}", 390, 844, phone=phone)
            if phone:
                page.wait("document.body?.dataset.ready === 'compact'")
                _choose(page, "fine")
                page.tap("#accept")
            page.wait(f"window.splatPage && {NOTICE}.includes('“Fine” could not be loaded') && {NOTICE}.includes('“Compact” is shown instead')")
            assert page.js("splatPage.state.shown") == "compact" and page.js("splatPage.stage.mesh.numSplats") == 6000

        del meta["files"]["compact"]  # only the large one was shared: nothing is loaded without a yes
        (site / "data/splat_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        page.requests.clear()
        page.open("viewer/index.html?base=../data&lang=de&only", 390, 844, phone=True)
        page.wait(f"window.splatPage && {SHOWN}('accept')")
        assert "«Fein» laden?" in page.js(NOTICE) and not fetched("fine") and page.js("document.getElementById('file').hidden && document.getElementById('cancel').hidden")


@pytest.mark.skipif(not CHROME.is_file(), reason="Chrome is not installed")
def test_a_graphics_card_that_gives_up_comes_back_with_the_small_file_at_the_same_place(site: Path, tmp_path: Path):
    with browse(site, tmp_path / "profile") as page:
        page.open("viewer/index.html?base=../data&lang=en", 700, 500)
        page.wait("document.body?.dataset.ready === 'fine'")
        page.js("document.querySelector('[data-mode=free]').click(); splatPage.navigation.goTo({ position: splatPage.meta.starts[0].position.clone().set(3, 2, 1.4), yaw: 0.5, pitch: 0.1 })")
        page.js("splatPage.stage.renderer.getContext().getExtension('WEBGL_lose_context').loseContext()")
        page.wait("document.body?.dataset.ready === 'compact'")
        assert page.js(VIEW) == pytest.approx([3, 2, 1.4, 0.5, 0.1]) and page.js("splatPage.navigation.mode") == "free"
        assert "“Fine” could not be loaded" in page.js(NOTICE) and "not have enough memory" in page.js(NOTICE)
        page.js("splatPage.stage.renderer.getContext().getExtension('WEBGL_lose_context').loseContext()")
        page.wait(f"{SHOWN}('retry')")  # the small one too: no endless circle


LOSE = "splatPage.stage.renderer.getContext().getExtension('WEBGL_lose_context').loseContext()"


@pytest.mark.skipif(not CHROME.is_file(), reason="Chrome is not installed")
def test_phone_never_loads_the_large_file_without_a_yes(site: Path, tmp_path: Path):
    with browse(site, tmp_path / "profile") as page:
        fetched = lambda: len([url for url in page.requests if url.endswith("fine.ply")])  # noqa: E731
        asked = f"window.splatPage && {SHOWN}('accept') && {NOTICE}.includes('Load “Fine”?')"
        page.open("viewer/index.html?base=../data&lang=en", 390, 844, phone=True)
        page.wait("document.body?.dataset.ready === 'compact'", 40)
        page.js(LOSE)
        page.wait(f"{SHOWN}('retry')", 20)
        _choose(page, "fine")
        page.wait(asked, 20)
        assert fetched() == 0
        page.tap("#accept")
        page.wait("document.body?.dataset.ready === 'fine'", 40)  # one yes is enough, also across the new page
        assert fetched() == 1 and page.js(NOTICE) == ""
        page.js("window.before = true; location.reload()")
        page.wait(f"!window.before && {asked}", 20)  # and it counts once
        page.open("viewer/index.html?base=../data&lang=en&file=fine", 390, 844, phone=True)
        page.wait(f"location.search.endsWith('file=fine') && {asked}", 20)
        assert fetched() == 1
        page.tap("#cancel")
        page.wait("document.body?.dataset.ready === 'compact'", 40)
        assert fetched() == 1


@pytest.mark.skipif(not CHROME.is_file(), reason="Chrome is not installed")
def test_a_question_that_was_never_answered_is_not_a_failed_file(site: Path, tmp_path: Path):
    with browse(site, tmp_path / "profile") as page:
        page.open("viewer/index.html?base=../data&lang=en", 390, 844, phone=True)
        page.wait("document.body?.dataset.ready === 'compact'", 40)
        _choose(page, "fine")
        page.wait(f"{SHOWN}('accept')", 20)
        page.js("window.before = true")
        page.js(LOSE)
        page.wait(f"window.splatPage && ({SHOWN}('retry') || !window.before && {NOTICE}.includes('could not be loaded'))", 40)
        assert "graphics card ended the view" in page.js(NOTICE) and "could not be loaded" not in page.js(NOTICE)
        assert page.js("document.getElementById('file').value") == "compact" and not page.js(f"{SHOWN}('accept')")


def _without_compact(site: Path) -> dict:
    """Only "fine" and the somewhat smaller "rooms" were shared."""
    path = site / "data/splat_meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    count = _write_room(site / "data/web/fine.ply", hedge=True)
    meta["files"]["rooms"] = meta["files"].pop("compact")
    meta["files"]["fine"] |= {"bytes": (site / "data/web/fine.ply").stat().st_size, "splats": count}
    path.write_text(json.dumps(meta), encoding="utf-8")
    return meta


@pytest.mark.skipif(not CHROME.is_file(), reason="Chrome is not installed")
def test_phone_without_a_compact_file_is_asked_after_every_failure(site: Path, tmp_path: Path):
    meta = _without_compact(site)
    with browse(site, tmp_path / "profile") as page:
        small = lambda: len([url for url in page.requests if url.endswith("compact.ply")])  # noqa: E731 - the file of "rooms"

        def load_fine(address: str) -> None:
            page.open(f"viewer/index.html?base=../data&lang=en&{address}", 390, 844, phone=True)
            page.wait(f"location.search.endsWith('{address}') && window.splatPage && {SHOWN}('accept')", 20)
            _choose(page, "fine")
            page.wait(f"{NOTICE}.includes('Load “Fine”?')", 20)
            page.tap("#accept")

        load_fine("one")
        page.wait("document.body?.dataset.ready === 'fine'", 40)
        page.js("window.before = true")
        page.js(LOSE)
        page.wait(f"!window.before || {SHOWN}('retry')", 20)
        assert page.js("window.before === true") and small() == 0, "no other large file without a yes"
        assert "graphics card ended the view" in page.js(NOTICE) and page.js("document.getElementById('file').value") == "fine"
        for name in ("rooms", "fine"):  # cancel leads back to the message, not to a question about the other file
            _choose(page, name)
            page.wait(f"{SHOWN}('accept') && {SHOWN}('cancel')", 20)
            page.tap("#cancel")
            page.wait(f"!{SHOWN}('accept')", 5)
            assert "graphics card ended the view" in page.js(NOTICE) and page.js("window.before === true")
            assert page.js("document.getElementById('file').value") == "fine"

        (site / "data/web/fine.ply").write_bytes(b"broken")  # arrives, but cannot be unpacked
        meta["files"]["fine"]["bytes"] = len(b"broken")
        meta["files"]["rooms"]["bytes"] = 1  # still the smallest
        (site / "data/splat_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        load_fine("two")
        page.wait(f"{SHOWN}('retry') || {SHOWN}('close')", 40)
        assert small() == 0 and "could not be loaded" in page.js(NOTICE)


@pytest.mark.skipif(not CHROME.is_file(), reason="Chrome is not installed")
def test_a_remembered_yes_is_used_up_even_when_the_page_fails_early(site: Path, tmp_path: Path):
    with browse(site, tmp_path / "profile") as page:
        page.open("viewer/index.html?base=../data&lang=en", 390, 844, phone=True)
        page.wait("document.body?.dataset.ready === 'compact'", 40)
        page.js("sessionStorage.setItem('samcloud_splat_agreed', 'fine')")
        page.open("viewer/index.html?base=../nothing&lang=en&file=fine", 390, 844, phone=True)
        page.wait(f"location.search.includes('nothing') && document.querySelector('.notice.is-error') && {SHOWN}('retry')", 20)
        assert page.js("sessionStorage.getItem('samcloud_splat_agreed')") is None


# Frames of a ride across whole metres whose textures do not belong to the collection whose origin places them.
STALE = """new Promise(done => {
  const { stage, navigation } = splatPage, update = navigation.update, draw = stage.draw;
  let n = 0, stale = 0;
  navigation.setMode("free");
  navigation.update = () => { navigation.view.position.set(2 + 4 * Math.abs(Math.sin(n * 0.03)), 3, 1.6); update(0); return true; };
  stage.draw = () => {
    draw();
    const shown = stage.spark.viewpoint.display?.accumulator;
    if (shown && stage.spark.uniforms.packedSplats.value !== shown.splats.getTexture()) stale++;
    if (++n === 240) { navigation.update = update; stage.draw = draw; done(stale); }
  };
})"""


@pytest.mark.skipif(not CHROME.is_file(), reason="Chrome is not installed")
def test_no_frame_of_a_ride_mixes_old_splats_with_a_new_origin(site: Path, tmp_path: Path):
    with browse(site, tmp_path / "profile") as page:
        page.open("viewer/index.html?base=../data&lang=en", 500, 400)
        page.wait("document.body?.dataset.ready === 'fine'")
        assert page.js(STALE) == 0
        assert not page.errors


SITES = (5, 30, 100, 300)  # m from the origin
# What the graphics card draws: Spark's collected splats (16-bit floats around a movable point) as [x, y, z, red, green, blue].
DRAWN = """(() => {
  const { spark, renderer } = splatPage.stage, { splats, toWorld } = spark.viewpoint.display.accumulator, gl = renderer.getContext();
  const half = v => { const e = v >> 10 & 31, f = v & 1023; return (v >> 15 ? -1 : 1) * (e ? 2 ** (e - 15) * (1 + f / 1024) : f * 2 ** -24); };
  const buffer = gl.createFramebuffer(), rows = Math.ceil(splats.numSplats / 2048), data = new Uint32Array(rows * 2048 * 4), out = [];
  gl.bindFramebuffer(gl.FRAMEBUFFER, buffer);
  gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, renderer.properties.get(splats.target.texture).__webglTexture, 0, 0);
  gl.readPixels(0, 0, 2048, rows, gl.RGBA_INTEGER, gl.UNSIGNED_INT, data);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.deleteFramebuffer(buffer);
  renderer.resetState();
  for (let i = 0; i < splats.numSplats; i++) {
    const [colour, xy, z] = data.subarray(4 * i, 4 * i + 3), o = toWorld.elements;
    out.push([o[12] + half(xy & 65535), o[13] + half(xy >>> 16), o[14] + half(z & 65535), colour & 255, colour >> 8 & 255, colour >> 16 & 255]);
  }
  return out;
})()"""


def _write_sites(path: Path) -> np.ndarray:
    """A wall of 2 x 2 m with a brick pattern at every distance; the red changes with the viewing direction."""
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", *(f"f_rest_{k}" for k in range(9)),
             "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    side, up = (axis.ravel() for axis in np.meshgrid(np.arange(-1, 1, 0.02), np.arange(0, 2, 0.02)))
    joint = (np.round(up / 0.02) % 10 == 0) | (np.round(side / 0.02 + 5 * (up // 0.2 % 2)) % 15 == 0)
    rows = np.zeros((len(SITES) * len(side), len(names)), "<f4")
    for site, distance in enumerate(SITES):
        part = rows[site * len(side):(site + 1) * len(side)]
        part[:, 0], part[:, 1], part[:, 2] = distance * 0.8 + side, distance * 0.6 + 0.0037, up + 0.0041
        part[:, 3:6] = np.where(joint, 1.2, -1.2)[:, None]
    rows[:, 6] = 0.5  # red, first coefficient: -0.4886 * y
    rows[:, 15], rows[:, 16:19], rows[:, 19] = 6, math.log(0.007), 1
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(rows)}", *(f"property float {n}" for n in names), "end_header", ""]
    path.write_bytes("\n".join(header).encode() + rows.tobytes())
    return rows[:, :3].astype(float)


def _look_at_site(page, site: int, back: float = 3) -> None:
    """Stand in front of a wall and wait until Spark has collected and sorted the splats for this place."""
    x, y = SITES[site] * 0.8, SITES[site] * 0.6 - back
    page.js("document.querySelector('[data-mode=free]').click();"
            f"splatPage.navigation.goTo({{ position: splatPage.meta.starts[0].position.clone().set({x}, {y}, 1.0), yaw: 0, pitch: 0 }})")
    page.wait(f"Math.hypot(splatPage.stage.camera.matrixWorld.elements[12] - {x}, splatPage.stage.camera.matrixWorld.elements[13] - {y}) < 0.01 && splatPage.stage.settled()")


@pytest.mark.skipif(not CHROME.is_file(), reason="Chrome is not installed")
def test_positions_stay_exact_far_from_the_origin(site: Path, tmp_path: Path):
    truth = _write_sites(site / "data/web/fine.ply")
    write_spz(site / "data/web/fine.ply", site / "data/web/compact.spz")
    path = site / "data/splat_meta.json"
    meta = json.loads(path.read_text(encoding="utf-8")) | {"environment": "outdoor", "floors": [], "bounds": {"min": [-10, -10, -2], "max": [300, 300, 10]}}
    meta["files"] = {"fine": {"path": "web/fine.ply"}, "compact": {"path": "web/compact.spz"}}
    path.write_text(json.dumps(meta), encoding="utf-8")
    with browse(site, tmp_path / "profile") as page:
        for file in meta["files"]:
            page.open(f"viewer/index.html?base=../data&lang=en&file={file}", 900, 700)
            page.wait(f"document.body?.dataset.ready === '{file}'")
            for number, distance in enumerate(SITES):
                _look_at_site(page, number)
                drawn = np.array(page.js(DRAWN))
                wall = drawn[np.linalg.norm(drawn[:, :3] - truth[number * 10000 + 5050], axis=1) < 1.6]
                expected = truth[number * 10000:(number + 1) * 10000]
                gap = np.linalg.norm(wall[:, None, :3] - expected[None, ::7], axis=2).min(0) if len(wall) else np.array([np.inf])
                assert gap.max() < 0.005, (file, distance, gap.max())
                # the direction to the wall also counts from the exact place: red is darker than green by 0.4886 * 0.5 * y
                view = wall[:, :3] - [distance * 0.8, distance * 0.6 - 3, 1.0]
                bright = wall[:, 4] > 128
                darker = (0.4886 * 0.5 * view[:, 1] / np.linalg.norm(view, axis=1) * 255)[bright]
                assert wall[bright, 4] - wall[bright, 3] == pytest.approx(darker, abs=4)
            pictures = []
            for number in (0, 3):  # and the picture at 300 m looks like the one at 5 m
                _look_at_site(page, number, 1.5)
                page.js("new Promise(done => setTimeout(done, 1000))")
                pictures.append(page.screenshot()[150:600, 200:700].astype(int))
            assert np.abs(pictures[0] - pictures[1]).mean() < 12
            page.js("splatPage.navigation.goTo({ position: splatPage.meta.starts[0].position.clone().set(240, 177, 1), yaw: 0, pitch: 0 })")
            hit = page.js("(() => { const c = splatPage.stage.camera, p = c.position.clone().set(240, 177, 1); return splatPage.picker.pick({ origin: p, direction: p.clone().set(0, 1, 0) }, 0.01).toArray(); })()")
            assert hit == pytest.approx([240, 180, 1], abs=0.02)
        assert not page.errors
