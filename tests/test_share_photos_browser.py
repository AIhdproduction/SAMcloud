# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Photo viewer of a project share in headless Chrome: switch, markers, overlay, slider, jumps, desktop and phone with touch."""

from __future__ import annotations

import importlib.util
import json
import shutil
import uuid
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import pytest

from samcloud.share import export, photos, project
from share_browser import CHROME, Page, browse

pytestmark = pytest.mark.skipif(not CHROME.is_file() or importlib.util.find_spec("websockets") is None or not (export.POTREE_ASSETS / "build").exists(),
                                reason="Chrome, websockets or Potree missing")
KINDS = ("panorama", "camera", "phone", "drone", "tls", "slam")
CUBE = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (0, 2)], float)
FACES = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
# GLB (y up, any offset) -> cloud (z up)
LEVEL = np.array([[1, 0, 0, 0.5], [0, 0, -1, 0.25], [0, 1, 0, -3], [0, 0, 0, 1]], float)
DESKTOP, PHONE = (1200, 800, False), (375, 740, True)


def _rotation(position: np.ndarray, target: np.ndarray, roll: float = 0) -> np.ndarray:
    forward = (target - position) / np.linalg.norm(target - position)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    base = np.stack([right, np.cross(forward, right), forward], axis=1)
    c, s = np.cos(roll), np.sin(roll)
    return base @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _photo(position: np.ndarray, rotation: np.ndarray, spherical: bool) -> np.ndarray:
    """White cube on dark blue, seen from the camera; the silhouette is the convex hull of dense edge points."""
    width, height = (2048, 1024) if spherical else (1200, 900)
    image = np.full((height, width, 3), (90, 40, 20), np.uint8)
    for face in FACES:
        corners = CUBE[list(face)]
        line = np.concatenate([a + (b - a) * np.linspace(0, 1, 60)[:, None] for a, b in zip(corners, np.roll(corners, -1, axis=0), strict=True)])
        x, y, z = ((line - position) @ rotation).T
        if spherical:
            u = (np.arctan2(x, z) / (2 * np.pi) + 0.5) * width
            v = (0.5 + np.arcsin(y / np.sqrt(x * x + y * y + z * z)) / np.pi) * height
        else:
            half = np.tan(np.radians(35)), np.tan(np.radians(35)) * height / width
            u, v = (x / z / half[0] + 1) / 2 * width, (y / z / half[1] + 1) / 2 * height
        points = np.round((np.stack([u, v], axis=1) - 0.5) * 16).astype(np.int32)
        cv2.fillPoly(image, [points], (255, 255, 255), cv2.LINE_AA, shift=4)
    return image


@pytest.fixture(scope="module")
def package(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The real pages with a cube as IFC model and six camera kinds around it (no point cloud needed)."""
    import os

    import trimesh

    root = Path(os.path.realpath(os.environ["SAMCLOUD_TEST_WORKDIR"])) / f"photos_{uuid.uuid4().hex}" / "package"
    export._copy_tree(export.TEMPLATE_DIRECTORY, root / "pc")
    for source, destination in export._LIBRARY_FILES:
        (root / "pc" / destination).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(export.POTREE_ASSETS / source, root / "pc" / destination)
    for source, destination in export._LIBRARY_DIRECTORIES:
        export._copy_tree(export.POTREE_ASSETS / source, root / "pc" / destination)
    export._copy_tree(project.PROJECT_TEMPLATE_DIRECTORY, root)
    for name in project._THREE_FILES:
        (root / "lib" / "three").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project.THREE_ASSETS / name, root / "lib" / "three" / name)
    index = root / "pc" / "index.html"
    index.write_text(index.read_text(encoding="utf-8").replace("</head>", '<link rel="stylesheet" href="../css/register.css"></head>').replace("</body>", '<script src="../js/register.js" data-root="../" data-view="pc"></script>\n</body>'), encoding="utf-8")
    (root / "pc" / "data").mkdir()
    (root / "pc" / "data" / "markers.json").write_text('{"markers":[]}', encoding="utf-8")
    (root / "pc" / "data" / "legend.json").write_text('{"classes":[]}', encoding="utf-8")

    cube = trimesh.creation.box(extents=(2, 2, 2), transform=trimesh.transformations.translation_matrix([0, 0, 1]))
    cube.apply_transform(np.linalg.inv(LEVEL))
    folder = root / "data" / "ifc" / "site"
    folder.mkdir(parents=True)
    (folder / "model.glb").write_bytes(trimesh.Scene({"cube": cube}).export(file_type="glb"))
    (folder / "view.json").write_text(json.dumps({"by_node": {"cube": "walls"}, "colors": {"walls": "#ffffff"}, "order": ["walls"], "counts": {"walls": 1}}), encoding="utf-8")
    level = {"key": "site", "label": "Site", "dxf": None, "ifc": "data/ifc/site/"}
    (root / "data" / "project.json").write_text(json.dumps({"name": "Demo", "lang": "de", "views": ["pc", "ifc"], "default_level": "site", "levels": [level]}), encoding="utf-8")

    cameras = []
    (root / "data" / "photos").mkdir()
    for number, kind in enumerate(KINDS):
        angle = np.radians(60 * number + 10)
        spherical = kind in ("panorama", "tls", "slam")
        position = np.array([6 * np.cos(angle), 6 * np.sin(angle), 1.5 + 0.8 * number])
        rotation = _rotation(position, np.array([0.3, 0.2, 1.0]), 0 if spherical else 0.35)
        fov = [360, 180] if spherical else [70, float(np.degrees(2 * np.arctan(np.tan(np.radians(35)) * 0.75)))]
        if kind == "phone":  # held upright: the file is stored sideways, the package turns picture and axes
            rotation = rotation @ np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        pixels = _photo(position, rotation, spherical)
        turns = photos.upright_turns(photos.Shot(position, rotation, kind, "1", "", (), (), (np.eye(3),) if spherical else ()))
        assert turns == (1 if kind == "phone" else 0)
        pixels, rotation, fov = photos._turned(pixels, rotation, fov, turns)
        full, preview = photos._encode(pixels, spherical)
        name = f"{number + 1:04d}"
        (root / "data" / "photos" / f"{name}.jpg").write_bytes(full)
        (root / "data" / "photos" / f"{name}_s.jpg").write_bytes(preview)
        cameras.append({"name": name, "group": "1", "kind": kind, "order": number + 1, "position": position.tolist(),
                        "rotation": pycolmap.Rotation3d(rotation).quat.tolist(), "projection": "spherical" if spherical else "perspective",
                        "fov": fov, "image": f"photos/{name}.jpg", "preview": f"photos/{name}_s.jpg"})
    photos.write_camera_list(root, cameras, {"site": LEVEL.reshape(-1).tolist()})
    photos.install_viewer(root)
    assert export.scan_package(root) == []
    return root


@pytest.fixture
def page(package: Path, tmp_path: Path):
    with browse(package, tmp_path / "chrome") as result:
        yield result
        foreign = [url for url in result.requests if not url.startswith((result.origin, "data:", "blob:"))]
        assert not foreign, foreign
        # Potree itself: this package has no point cloud, so its metadata request gets the 404 page
        errors = [error for error in result.errors if "Unexpected token '<'" not in error]
        assert not errors, errors


VIEWS = {"ifc": "ifc.html", "pc": "pc/index.html"}


def _overview(page: Page, view: str) -> None:
    """A defined view onto all photo positions (the start view only fits the small cube)."""
    if view == "ifc":
        page.js("(() => { const s = samcloudIfcShare.state; s.controls.target.set(0, 0, 0); s.camera.position.set(3, 14, 24); samcloudIfcShare.requestDraw(); })()")
    else:
        page.js("(() => { const v = samcloudShareViewer.scene.view; v.position.set(2, -20, 16); v.yaw = 0.1; v.pitch = -0.65; v.radius = 15; })()")


def _open(page: Page, view: str, size: tuple[int, int, bool], **options) -> None:
    page.open(VIEWS[view], size[0], size[1], phone=size[2], **options)
    page.wait("window.samcloudPhotos")
    if view == "ifc":
        page.wait("window.samcloudIfcShare.state.initialView")
    _overview(page, view)


def _switch_on(page: Page) -> None:
    page.js("document.getElementById('photos-button').click()")
    page.wait("samcloudPhotos.state.drawn")
    page.js("new Promise(done => setTimeout(done, 300))")


def _ready(page: Page, index: int) -> None:
    page.wait(f"samcloudPhotos.state.index === {index} && !samcloudPhotos.state.flight && samcloudPhotos.state.meshes.at(-1).userData.sharp")
    page.js("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(done, 100))))")


def _show(page: Page, index: int) -> None:
    page.js(f"void samcloudPhotos.open({index})")
    _ready(page, index)


def _blend(page: Page, value: int) -> None:
    page.js(f"(() => {{ const s = document.querySelector('.photo-blend input'); s.value = {value}; s.dispatchEvent(new Event('input', {{ bubbles: true }})); }})()")
    page.js("new Promise(done => setTimeout(done, 250))")


def _marker(page: Page, index: int) -> list[float]:
    """Screen position of a marker from the MODEL viewer's own camera."""
    return page.js(f"""(() => {{
      const c = samcloudPhotos.cameras[{index}].position, ifc = window.samcloudIfcShare;
      const box = document.querySelector('.photo-layer').getBoundingClientRect();
      let p;
      if (ifc) {{
        const model = ifc.state.modelRoot.children[0], m = model.matrixWorld.clone();
        m.multiply(m.clone().set(...{json.dumps(LEVEL.reshape(-1).tolist())}).invert());
        p = ifc.state.camera.position.clone().set(...c).applyMatrix4(m).project(ifc.state.camera);
      }} else p = new THREE.Vector3(...c).project(samcloudShareViewer.scene.cameraP);
      return [box.x + (p.x + 1) / 2 * box.width, box.y + (1 - p.y) / 2 * box.height, p.z];
    }})()""")


@pytest.mark.parametrize("view", VIEWS)
def test_switch_is_off_at_start_and_shows_every_camera_kind(page: Page, view: str) -> None:
    _open(page, view, DESKTOP)
    assert page.js("document.getElementById('photos-button').getAttribute('aria-pressed')") == "false"
    assert page.js("document.querySelector('.photo-layer').hidden") is True and page.js("!document.querySelector('.photo-layer > canvas:not(.photo-map)')")
    assert not [url for url in page.requests if "/photos/" in url]  # nothing is loaded before it is wanted
    before = page.screenshot()
    _switch_on(page)
    assert page.js("samcloudPhotos.scene.children[0].children.length") == len(KINDS)
    after = page.screenshot()
    changed = np.abs(after.astype(int) - before.astype(int)).sum(axis=2) > 60
    for index in range(len(KINDS)):
        x, y, depth = _marker(page, index)
        assert depth < 1
        assert changed[int(y) - 8:int(y) + 9, int(x) - 8:int(x) + 9].any(), KINDS[index]


@pytest.mark.parametrize("size", [DESKTOP, PHONE], ids=["desktop", "phone"])
@pytest.mark.parametrize("view", VIEWS)
def test_every_marker_opens_its_photo(page: Page, view: str, size: tuple[int, int, bool]) -> None:
    _open(page, view, size)
    _switch_on(page)
    opened = 0
    for index in range(len(KINDS)):
        x, y, _depth = _marker(page, index)
        if not (10 < x < size[0] - 10 and 200 < y < size[1] - 10):
            continue  # outside of a narrow phone view or below the toolbar
        if size[2]:
            page.touch([(x, y)])
        else:
            page.mouse((x, y))
        _ready(page, index)
        opened += 1
        page.js("document.querySelector('.photo-back').click()")
        page.wait("!samcloudPhotos.state.open")
        _overview(page, view)
        page.js("new Promise(done => setTimeout(done, 300))")
    assert opened >= (3 if size[2] else 5)


@pytest.mark.parametrize("size", [DESKTOP, PHONE], ids=["desktop", "phone"])
def test_slider_blends_and_photo_edges_lie_on_model_edges(page: Page, size: tuple[int, int, bool]) -> None:
    _open(page, "ifc", size)
    page.js("samcloudIfcShare.state.scene.traverse(o => { if (o.isLight) o.visible = false; })")  # flat silhouette
    page.js("(() => { const m = [...samcloudIfcShare.state.materials.values()][0]; m.emissive.set('#ffffff'); m.needsUpdate = true; })()")
    _switch_on(page)
    middle = slice(150, size[1] - 160)
    for index in range(5):
        _show(page, index)
        if photos_spherical := KINDS[index] in ("panorama", "tls"):  # face the cube, then turned and zoomed below
            page.js(f"Object.assign(samcloudPhotos.state.look, {{ yaw: Math.atan2(-samcloudPhotos.cameras[{index}].position[1], -samcloudPhotos.cameras[{index}].position[0]) - Math.PI / 2, pitch: -0.1 }})")
        for gesture in ("whole", "turned"):
            if gesture == "turned":
                page.js("Object.assign(samcloudPhotos.state.look, { yaw: samcloudPhotos.state.look.yaw + 0.05, zoom: 1.3 })")
            shots = {}
            for value in (0, 50, 100):
                _blend(page, value)
                shots[value] = page.screenshot()[middle].astype(int)
            model, photo = shots[0].min(axis=2) > 125, shots[100].min(axis=2) > 170
            assert model.sum() > (800 if size[2] else 2000)
            distance = cv2.distanceTransform((~cv2.morphologyEx(model.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)).astype(np.uint8), cv2.DIST_L2, 5)
            edge = cv2.morphologyEx(photo.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) == 1
            assert edge.sum() > 100 and np.percentile(distance[edge], 95) <= (4 if size[2] else 2), (KINDS[index], gesture, photos_spherical)
            # half way: the mean of both pictures; the photo background only at 100 %
            assert np.abs(shots[50] - (shots[0] + shots[100]) / 2).mean() < 3
            assert np.abs(shots[0] - shots[100]).mean() > 3


def test_only_photo_at_full_and_only_model_at_zero(page: Page) -> None:
    _open(page, "ifc", DESKTOP)
    _switch_on(page)
    _show(page, 1)
    canvas = "document.querySelector('.photo-layer > canvas:not(.photo-map)').style.opacity"
    assert page.js("document.querySelector('.photo-blend input').value") == "100" and page.js(canvas) == "1"
    shown = page.screenshot()
    page.js("samcloudIfcShare.state.modelRoot.visible = false; samcloudIfcShare.requestDraw()")
    page.js("new Promise(done => setTimeout(done, 200))")
    assert np.array_equal(page.screenshot(), shown)
    _blend(page, 0)
    assert page.js(canvas) == "0"
    _blend(page, 35)
    page.js("document.querySelector('[aria-label=\"Nächstes Foto\"]').click()")
    _ready(page, 2)
    assert page.js("document.querySelector('.photo-blend input').value") == "35" and page.js(canvas) == "0.35"  # kept when jumping


@pytest.mark.parametrize("view", VIEWS)
def test_marker_position_and_test_point_direction(page: Page, view: str) -> None:
    """The model camera stands exactly in the listed position, and the cube centre appears where the photo shows it."""
    _open(page, view, DESKTOP)
    _switch_on(page)
    for index in (1, 2, 4):
        _show(page, index)
        camera = page.js(f"samcloudPhotos.cameras[{index}]")
        pose = page.js("({ position: samcloudPhotos.eye.position.toArray(), quaternion: samcloudPhotos.eye.quaternion.toArray(), fov: samcloudPhotos.eye.fov })")
        assert np.allclose(pose["position"], camera["position"])
        if view == "pc":
            native = page.js("(() => { const c = samcloudShareViewer.scene.cameraP; return [c.position.toArray(), new THREE.Quaternion().setFromRotationMatrix(c.matrixWorld).toArray(), c.fov]; })()")
            assert np.allclose(native[0], camera["position"], atol=1e-6) and abs(abs(np.dot(native[1], pose["quaternion"])) - 1) < 1e-9
            assert native[2] == pytest.approx(pose["fov"])
        if camera["projection"] == "perspective":
            point = np.array([0.3, 0.2, 1.0])  # every camera of the fixture looks at it: the middle of the photo
            screen = page.js(f"(() => {{ const p = samcloudPhotos.eye.position.clone().set(...{point.tolist()}).project(samcloudPhotos.eye); return [p.x, p.y]; }})()")
            assert np.allclose(screen, 0, atol=1e-6)


@pytest.mark.parametrize("view", VIEWS)
def test_jump_to_neighbour_steps_and_back(page: Page, view: str) -> None:
    _open(page, view, DESKTOP)
    _switch_on(page)
    _show(page, 0)
    page.wait("document.querySelectorAll('.photo-hotspot').length === 1")  # the other two lie in about the same direction: only the nearer one
    page.js("(() => { const s = samcloudPhotos.state; s.look.yaw = s.neighbours[0].angle - Math.PI / 2; s.look.pitch = -0.3; })()")
    page.wait("!samcloudPhotos.state.neighbours[0].node.hidden")
    target, yaw = page.js("[samcloudPhotos.state.neighbours[0].index, samcloudPhotos.state.look.yaw]")
    assert "Aufnahme" in page.js("samcloudPhotos.state.neighbours[0].node.getAttribute('aria-label')")
    page.mouse(page.js("(() => { const b = samcloudPhotos.state.neighbours[0].node.getBoundingClientRect(); return [b.x + b.width / 2, b.y + b.height / 2]; })()"))
    _ready(page, target)
    assert page.js("samcloudPhotos.state.look.yaw") == pytest.approx(yaw)  # still looking the same way
    assert page.js("samcloudPhotos.state.meshes.length") == 1
    _show(page, 1)
    assert page.js("document.querySelectorAll('.photo-hotspot').length") == 0
    page.js("document.querySelector('[aria-label=\"Vorheriges Foto\"]').click()")
    _ready(page, 0)
    assert page.js("document.querySelector('[aria-label=\"Vorheriges Foto\"]').disabled") is True
    before = page.js("samcloudPhotos.eye.position.toArray()")
    page.js("document.querySelector('.photo-back').click()")
    page.js("new Promise(done => setTimeout(done, 400))")
    assert page.js("samcloudPhotos.state.open") is False and page.js("document.activeElement.id") == "photos-button"
    after = page.js("samcloudPhotos.state.pose.position.toArray()")  # the model camera, read back from its viewer
    assert np.allclose(before, after, atol=1e-3)


def test_touch_look_around_zoom_and_buttons_at_375_px(page: Page) -> None:
    _open(page, "ifc", PHONE)
    page.tap("#photos-button")
    page.wait("samcloudPhotos.state.drawn")
    page.tap("#photos-nearest")
    page.wait("samcloudPhotos.state.index >= 0 && !samcloudPhotos.state.flight")
    _show(page, 0)
    for selector in (".photo-back", ".photo-steps button", ".photo-blend input", ".photo-map"):
        box = page.js(f"(() => {{ const b = document.querySelector({json.dumps(selector)}).getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom]; }})()")
        assert box[0] >= 0 and box[1] >= 0 and box[2] <= 375 and box[3] <= 740, selector
    yaw, zoom = page.js("[samcloudPhotos.state.look.yaw, samcloudPhotos.state.look.zoom]")
    page.touch([(100, 350)], [(140, 350)], [(200, 350)])
    turned = page.js("samcloudPhotos.state.look.yaw")
    assert turned > yaw + 0.1
    page.touch([(150, 350), (220, 350)], [(120, 350), (250, 350)], [(80, 350), (290, 350)])
    assert page.js("samcloudPhotos.state.look.zoom") > 2 * zoom
    x, y = page.centre(".photo-blend input")
    page.touch([(x + 60, y)], [(x, y)], [(x - 20, y)])
    assert float(page.js("document.querySelector('.photo-blend input').value")) < 60
    page.tap(".photo-back")
    page.wait("!samcloudPhotos.state.open")


def test_mouse_keyboard_and_reduced_motion(page: Page) -> None:
    _open(page, "ifc", DESKTOP, media={"prefers-reduced-motion": "reduce"})
    _switch_on(page)
    page.js("(() => { let f = null; window.flights = []; Object.defineProperty(samcloudPhotos.state, 'flight', { get: () => f, set: v => { f = v; if (v) flights.push(v.duration); } }); void samcloudPhotos.open(0); })()")
    _ready(page, 0)
    assert page.js("window.flights") == [0]
    assert page.js("document.activeElement.className") == "photo-back"
    yaw = page.js("samcloudPhotos.state.look.yaw")
    page.mouse((600, 300), (660, 300), (700, 300))
    assert page.js("samcloudPhotos.state.look.yaw") > yaw + 0.05
    page.js("document.querySelector('.photo-view').focus()")
    yaw = page.js("samcloudPhotos.state.look.yaw")
    page.key("ArrowRight")
    page.key("+")
    assert page.js("samcloudPhotos.state.look.yaw") < yaw and page.js("samcloudPhotos.state.look.zoom") == pytest.approx(1.2)
    page.send("Input.dispatchMouseEvent", type="mouseWheel", x=600, y=300, deltaX=0, deltaY=-200)
    page.wait("samcloudPhotos.state.look.zoom > 1.3")
    page.key("PageDown")
    _ready(page, 1)
    page.key("Escape")
    page.wait("!samcloudPhotos.state.open")
    assert page.js("samcloudIfcShare.state.camera.fov") == 45 and page.js("samcloudIfcShare.state.controls.enabled") is True


def test_missing_photo_file_is_reported_and_leaves_the_view_usable(page: Page) -> None:
    _open(page, "ifc", DESKTOP)
    _switch_on(page)
    page.js("samcloudPhotos.cameras[2].preview = 'photos/none.jpg'")
    page.js("void samcloudPhotos.open(2)")
    page.wait("document.querySelector('.photo-label').textContent.includes('nicht geladen')")
    page.js("document.querySelector('.photo-back').click()")
    assert page.js("samcloudPhotos.state.open") is False
