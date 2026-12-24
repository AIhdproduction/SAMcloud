# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""E57 to dense workspace, checked with the functions that read the workspace later."""

import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from samcloud.engine import classify
from samcloud.engine.colmap_model import load_model, qvec2rotmat
from samcloud.engine.ply_io import read_fused_points, read_vis_file
from samcloud.pointcloud.georeference import enu_to_target, load_georeference, scan_georeference
from samcloud.scan import import_scan as importer, thinning
from samcloud.scan.cameras import Camera, Pose
from samcloud.scan.e57_reader import E57Reader
from samcloud.scan.stations import cluster_stations
from samcloud.scan.thinning import RECORD, _save, describe_part, thin
from samcloud.scan.views import pad_image, plan_views, render_view
from samcloud.scan.panoramas import ScanWorkspace
from samcloud.scan.points import write_points
from samcloud.scan.visibility import observe, visible_in_view
from scan_fixtures import CAMERAS, LV95, MARK_COLORS, MARKS, ROOM_ROTATIONS, SCANNERS, cast, room_points, unit, write_rooms

GRID = {"indoor": .02, "outdoor": .02}
VIEW_COUNT = {"cubemap": 6, "rings": 25}


def _sphere(width=2048):
    return Camera("sphericalRepresentation", dict(imageWidth=width, imageHeight=width // 2,
                                                  pixelWidth=2 * np.pi / width, pixelHeight=2 * np.pi / width))


@pytest.fixture(scope="module", params=[(slam, plan) for slam in (False, True) for plan in VIEW_COUNT],
                ids=lambda p: f"{'slam' if p[0] else 'tls'}-{p[1]}")
def workspace(request, tmp_path_factory):
    slam, plan = request.param
    folder = tmp_path_factory.mktemp("import")
    source = write_rooms(folder / "scan.e57", slam=slam)
    report = importer.import_scan([source], folder / "project", view_plan=plan, grids=GRID, workers=2)
    dense = folder / "project" / "products" / "dense"
    cameras, images = load_model(dense / "sparse_txt")
    order = classify.mvs_image_order(dense / "sparse", images)
    xyz, _ = read_fused_points(dense / "fused.ply")
    visible = read_vis_file(dense / "fused.ply.vis")
    return dict(slam=slam, plan=plan, source=source, report=report, dense=dense, cameras=cameras, images=images,
                xyz=xyz, index=classify.build_image_to_points_index(visible, order), visible=visible, order=order,
                origin=np.array(report["origin"]))


def _store(folder, xyz):
    records = np.zeros(len(xyz), RECORD)
    records["xyz"] = xyz
    records, key = thin(records, .005)
    folder.mkdir()
    return write_points(folder / "points", [describe_part(_save(folder / "part.npy", records, key))])


def _camera_centre(image):
    return -qvec2rotmat(image.qvec).T @ image.tvec


@pytest.mark.parametrize("plan", VIEW_COUNT)
def test_views_follow_the_direction_without_pixel_drift(plan):
    camera = _sphere()

    def colour(rays):
        return 127.5 + 100 * rays[..., [0, 1, 2]] / np.linalg.norm(rays, axis=-1, keepdims=True)

    y, x = np.mgrid[:1024, :2048] + .5
    smooth = colour(camera.rays(np.column_stack((x.ravel(), y.ravel()))).reshape(1024, 2048, 3)).astype(np.float32)
    views = plan_views(camera, plan)
    assert len(views) == VIEW_COUNT[plan]
    for view in views:
        assert np.linalg.det(view.rotation) == pytest.approx(1)
        # finer than 8 bit, so a drift of half a pixel (0.15 grey levels) cannot hide
        rays = view.rays(view.size)
        uv = camera.project(rays.reshape(-1, 3))[0].astype(np.float32).reshape(view.size, view.size, 2) + .5
        sampled = cv2.remap(pad_image(smooth, camera), uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)
        off_pole = np.hypot(rays[..., 0], rays[..., 1]) > .005 * np.abs(rays[..., 2])  # two pixels around zenith, nadir
        assert np.abs(sampled - colour(rays))[off_pole].max() < .02
        rendered = render_view(pad_image(np.rint(smooth).astype(np.uint8), camera), camera, view)
        assert np.abs(rendered - colour(rays)).max() < 1.1
        # projecting a pixel's own ray returns its centre
        uv, depth, inside = view.project(rays[::97, ::89].reshape(-1, 3))
        y, x = np.mgrid[:view.size:97, :view.size:89] + .5
        assert inside.all() and np.allclose(depth, 1)
        np.testing.assert_allclose(uv, np.column_stack((x.ravel(), y.ravel())), atol=1e-6)


def test_native_resolution_and_partial_panorama():
    assert [plan_views(_sphere(width))[0].size for width in (3386, 13620, 13630)] == [848, 3408, 3408]
    ring = plan_views(_sphere(13620), "rings")
    assert {view.fov: view.size for view in ring} == {95.: 4731, 50.: 2022}
    params = {**_sphere().params, "imageHeight": 256}
    camera = Camera("sphericalRepresentation", params)
    image = render_view(pad_image(np.full((256, 2048, 3), 90, np.uint8), camera), camera, plan_views(camera)[0])
    assert (image[image.shape[0] // 2] == 90).all() and (image[0] == 0).all()
    pinhole = dict(imageWidth=64, imageHeight=48, pixelWidth=.001, pixelHeight=.001, focalLength=.05,
                   principalPointX=32., principalPointY=24.)
    view, = plan_views(Camera("pinholeRepresentation", pinhole))
    assert (view.id, view.size, round(view.focal, 6)) == ("pinhole", 64, 50.)
    cylinder = dict(imageWidth=64, imageHeight=48, pixelWidth=.001, pixelHeight=.001, radius=.05, principalPointY=24.)
    for kind, params in (("cylindricalRepresentation", cylinder), ("pinholeRepresentation", {**pinhole, "principalPointX": 90.})):
        with pytest.raises(ValueError):
            plan_views(Camera(kind, params))


def test_marks_project_onto_their_colour(workspace):
    assert _found_marks(workspace) == set(range(len(MARKS)))


def test_pinhole_photo_is_used_and_not_mirrored(tmp_path):
    """The photo is drawn from the drawing in the E57 guide (y up, z backwards, first row on top)."""
    source = write_rooms(tmp_path / "scan.e57", pinhole=True)
    report = importer.import_scan([source], tmp_path / "project", grids=GRID, workers=2)
    assert report["panoramas"] == 3 and report["images"] == 13
    scan = ScanWorkspace(tmp_path / "project")
    photo, = [p for p in scan.panoramas if p.camera.kind == "pinholeRepresentation"]
    assert photo.images == ["pinhole/panorama_000001.jpg"] and photo.station == 0
    _, images = load_model(scan.dense / "sparse_txt")
    (key, image), = [(k, i) for k, i in images.items() if i.name == photo.images[0]]
    # higher in the room = nearer to the first row
    middle = _camera_centre(image) + qvec2rotmat(image.qvec).T @ [0., 0., 1.]
    assert image.world_to_cam((middle + [0., 0., .1])[None])[0, 1] < 0
    cameras, _ = load_model(scan.dense / "sparse_txt")
    assert len(_found_marks(dict(images={0: image}, cameras=cameras, dense=scan.dense, origin=scan.origin))) >= 2
    picture = cv2.imread(str(scan.image_path(image.name)))
    assert picture.shape[0] == 1280 and (picture[:150] == 0).all()  # above the 470 rows over the principal point
    visible = read_vis_file(scan.dense / "fused.ply.vis")
    number = classify.mvs_image_order(scan.dense / "sparse", images).index(key)
    seen = np.array([number in ids for ids in visible])
    xyz = read_fused_points(scan.dense / "fused.ply")[0].astype(np.float64)
    assert seen.sum() > 1000
    local = xyz[seen] - photo.centre
    assert (cast(photo.centre + scan.origin - LV95, local) > 1 - .02).mean() > .99


def _found_marks(workspace):
    """World point -> written sparse model -> coloured dot in the written image, for every view."""
    found = set()
    for image in workspace["images"].values():
        centre = _camera_centre(image) + workspace["origin"] - LV95
        visible = cast(centre, MARKS - centre) > 1 - 1e-6
        picture = cv2.imread(str(workspace["dense"] / "images" / image.name)).astype(int)
        size = picture.shape[0]
        fx, fy, cx, cy = workspace["cameras"][image.camera_id].intrinsics()
        assert fx == fy and cx == cy == size / 2
        local = image.world_to_cam(MARKS + LV95 - workspace["origin"])
        for number in np.flatnonzero(visible & (local[:, 2] > 0)):
            u, v = fx * local[number, :2] / local[number, 2] + cx
            if not (30 < u < size - 30 and 30 < v < size - 30):
                continue
            window = picture[int(v) - 28:int(v) + 29, int(u) - 28:int(u) + 29]
            ys, xs = np.nonzero(np.abs(window - MARK_COLORS[number]).max(axis=2) < 60)
            assert len(ys), (image.name, number)
            # A round cone becomes an ellipse that is slightly off centre at the edge of wide views.
            assert abs(xs.mean() + int(u) - 28 + .5 - u) < 1 and abs(ys.mean() + int(v) - 28 + .5 - v) < 1
            found.add(number)
    return found


def test_visibility_matches_the_real_geometry(workspace):
    """True line of sight from every camera, checked with the consumer's own index."""
    xyz = workspace["xyz"].astype(np.float64)
    assert workspace["order"] == sorted(workspace["images"])
    world = xyz + workspace["origin"] - LV95
    leaked = missed = expected = through = 0
    for number, image in workspace["images"].items():
        listed = np.zeros(len(xyz), bool)
        listed[workspace["index"].get(number, [])] = True
        camera = workspace["cameras"][image.camera_id]
        points, _, _ = classify.project_points(xyz, np.flatnonzero(listed), image, camera, (camera.width, camera.height))
        assert len(points) > .99 * listed.sum()  # every listed point lies inside its image
        centre = _camera_centre(image) + workspace["origin"] - LV95
        free = cast(centre, world - centre)
        inside, _, _ = classify.project_points(xyz, np.arange(len(xyz)), image, camera, (camera.width, camera.height))
        seen = np.zeros(len(xyz), bool)
        seen[inside] = free[inside] > 1 - 1e-6
        clearly_hidden = (1 - free) * np.linalg.norm(world - centre, axis=1) > .08
        leaked += int((listed & clearly_hidden).sum())
        if workspace["slam"] or number > VIEW_COUNT[workspace["plan"]]:  # the first static panorama has a mask
            expected += int(seen.sum())
            missed += int((seen & ~listed).sum())
        room = 0 if centre[0] < 3.05 else 1
        other = world[:, 0] > 3.09 if room == 0 else world[:, 0] < 3.01
        through += int((listed & other).sum())
    # At 2 cm random spacing single oblique points exceed the 10 cm wall; the next test uses a real scan spacing.
    assert through <= .0003 * sum(map(len, workspace["index"].values()))
    assert leaked <= .0005 * sum(map(len, workspace["index"].values()))
    assert missed < .01 * expected


@pytest.mark.parametrize("plan", VIEW_COUNT)
def test_nothing_leaks_through_a_thin_wall_at_scan_spacing(tmp_path, plan):
    points = room_points(SCANNERS, .008)
    cloud, views = _store(tmp_path / "rooms", points), plan_views(_sphere(3600), plan)
    for centre, quaternion in zip(CAMERAS, ROOM_ROTATIONS):
        pose = Pose.from_dict({"rotation": dict(zip("wxyz", unit(quaternion))), "translation": dict(zip("xyz", centre))})
        seen, _, _, _ = observe(cloud, pose.rotation, centre, lambda xyz: np.ones(len(xyz), bool), views, max_range=None)
        x = cloud.xyz[np.unique(seen)][:, 0]
        assert not ((x > 3.09) if centre[0] < 3.05 else (x < 3.01)).any()
        free = cast(centre, cloud.xyz - centre) > 1 - 1e-4
        assert free[np.unique(seen)].mean() > .995 and len(np.unique(seen)) > .995 * free.sum()


def test_masked_tripod_is_never_assigned(workspace):
    if workspace["slam"]:
        pytest.skip("only the static fixture has a mask")
    with E57Reader(workspace["source"]) as reader:
        camera, mask = reader.image_camera(0), reader.read_mask(0)
        pose = Pose.from_dict(reader.image_metadata(0)["pose"])
    count = VIEW_COUNT[workspace["plan"]]
    seen = np.array([(ids < count).any() for ids in workspace["visible"]])
    uv, _, _ = camera.project(pose.from_world(workspace["xyz"].astype(np.float64) + workspace["origin"]))
    masked = mask[uv[:, 1].astype(int), uv[:, 0].astype(int)] == 0
    assert masked.sum() > 500 and not (seen & masked).any()
    assert seen[~masked].sum() > 10_000


def test_depth_maps_through_the_consumer(workspace):
    close = filled = pixels = between = 0
    for image in workspace["images"].values():
        depth = classify.read_depth_map(workspace["dense"], image.name)
        camera = workspace["cameras"][image.camera_id]
        size, focal = depth.shape[0], camera.params[0] * depth.shape[0] / camera.width
        assert depth.dtype == np.float32 and depth.shape == (size, size) and camera.width % size == 0
        y, x = np.mgrid[:size:3, :size:3]
        rays = np.stack(((x + .5 - size / 2) / focal, (y + .5 - size / 2) / focal, np.ones(x.shape)), -1)
        rotation = qvec2rotmat(image.qvec)
        centre = _camera_centre(image) + workspace["origin"] - LV95
        near = far = truth = cast(centre, rays.reshape(-1, 3) @ rotation).reshape(x.shape)
        for dy in (-.02, 0, .02):  # neighbouring true depths, to recognise edges
            for dx in (-.02, 0, .02):
                other = cast(centre, (rays + [dx, dy, 0]).reshape(-1, 3) @ rotation).reshape(x.shape)
                near, far = np.minimum(near, other), np.maximum(far, other)
        values = depth[::3, ::3]
        known = values > 0
        pixels, filled = pixels + known.size, filled + int(known.sum())
        close += int((np.abs(values - truth)[known] < .03 + .01 * truth[known]).sum())
        # at an edge the depth is that of one side, not a value in the gap
        gap = known & (far - near > .5)
        between += int((gap & (values > near + .15) & (values < far - .15) & (np.abs(values - truth) > .15)).sum())
    assert filled > .97 * pixels
    assert close > .98 * filled
    assert between < .001 * filled


def test_coordinates_side_files_and_reports(workspace):
    project = workspace["dense"].parents[1]
    products, dense, xyz = project / "products", workspace["dense"], workspace["xyz"]
    origin = json.loads((products / "scan_origin.json").read_text(encoding="utf-8"))
    assert origin["crs"] == "EPSG:2056" and "LV95" in origin["coordinate_metadata"]
    georeference = load_georeference(products / "georeference.json")
    world = enu_to_target(xyz, georeference, "EPSG:2056")
    np.testing.assert_array_equal(world, xyz.astype(np.float64) + origin["origin"])
    # every kept point is a measured one, to a tenth of a millimetre at LV95 size
    from scipy.spatial import cKDTree
    original = np.concatenate([room_points(SCANNERS)] if workspace["slam"] else [room_points([s]) for s in SCANNERS])
    assert cKDTree(original).query(world - LV95)[0].max() < 1e-4
    station, intensity = np.load(dense / "scan_station.npy"), np.load(dense / "scan_intensity.npy")
    assert len(station) == len(intensity) == len(xyz) == len(workspace["visible"])
    views = json.loads((products / "scan_views.json").read_text(encoding="utf-8"))
    assert set(views["images"]) == {image.name for image in workspace["images"].values()}
    assert len({name.split("/")[1] for name in views["images"]}) == workspace["report"]["panoramas"]
    if workspace["slam"]:
        assert workspace["report"]["mode"] == "slam" and len(views["stations"]) == 2
        assert all(entry["scanner_position"] is None for entry in views["stations"])
    else:
        assert views["images"][workspace["images"][1].name]["station"] == 0
        for number, entry in enumerate(views["stations"]):
            np.testing.assert_allclose(entry["local_position"], SCANNERS[number] + LV95 - workspace["origin"], atol=1e-6)
        room = (world - LV95)[:, 0] > 3.05
        np.testing.assert_array_equal(station, room)
    report = json.loads((project / "reports" / "scan_import_report.json").read_text(encoding="utf-8"))
    assert report["vertical"]["z_is_up"] and report["points"]["kept"] == len(xyz)
    assert report["points"]["unseen"] == sum(len(ids) == 0 for ids in workspace["visible"])
    assert not (dense / importer.MARKER).exists() and not (dense / "temporary").exists()
    names = (products / "image_list.txt").read_text(encoding="utf-8").split()
    assert names == [workspace["images"][number].name for number in workspace["order"]]


def test_thinning_keeps_the_closest_measured_point():
    records = np.zeros(5, RECORD)
    records["xyz"] = [[.001, .001, .001], [.004, .004, .004], [.006, 0, 0], [-.001, 0, 0], [9.001, 0, 0]]
    records["range"], records["station"] = [5, 2, 3, 1, 1], range(5)
    kept, _ = thin(records, .005)
    assert set(kept["station"]) == {1, 2, 3, 4}
    np.testing.assert_array_equal(kept[kept["station"] == 1]["xyz"][0], records["xyz"][1])
    with pytest.raises(ValueError, match="origin"):
        records["xyz"][0] = 1e6
        thin(records, .005)


def test_reader_api_repeats_the_import(workspace):
    """Chunk-wise visibility from the stored depths gives the .vis content again, with matching pixels and depths."""
    scan = ScanWorkspace(workspace["dense"].parents[1])
    assert len(scan.panoramas) == workspace["report"]["panoramas"] and scan.mode == workspace["report"]["mode"]
    np.testing.assert_array_equal(scan.points.xyz, workspace["xyz"])
    names = {image.name: number for number, image in workspace["images"].items()}
    for panorama in scan.panoramas[:2]:
        cube, covers = panorama.depth_cube(), panorama.covers()
        for view, name in zip(panorama.views, panorama.images):
            image, found = workspace["images"][names[name]], []
            for part in scan.points.chunks(panorama.centre, panorama.max_range, size=50_000):
                xyz = scan.points.xyz[part]
                rows, uv, depth = visible_in_view(cube, view, panorama.to_image(xyz), scan.points.spacing[part], covers,
                                                  max_range=panorama.max_range)
                local = image.world_to_cam(xyz[rows].astype(np.float64))
                np.testing.assert_allclose(depth, local[:, 2], atol=1e-5)
                np.testing.assert_allclose(uv, local[:, :2] / local[:, 2:] * view.focal + view.size / 2, atol=.02)
                found.append(rows + part.start)
            np.testing.assert_array_equal(np.concatenate(found), np.sort(workspace["index"][names[name]]))
            assert scan.image_path(name).is_file()
            assert scan.stations[panorama.station]["index"] == panorama.station


def test_only_the_photo_cloud_is_coarsened_and_scenes_are_separate(tmp_path, capsys):
    source = write_rooms(tmp_path / "scan.e57")
    grids = {"indoor": .02, "outdoor": .03}
    report = importer.import_scan([source], tmp_path / "project", scene={"0": "indoor", "default": "outdoor"},
                                  grids=grids, max_points=60_000, workers=2)
    points, grid = report["points"], report["grid"]
    assert .8 * 60_000 < points["photo_cloud"] <= 60_000 < points["kept"]
    assert grid["photo_cloud_coarsened"] and grid["wanted_m"] == grids and "60,000" in grid["reason"]
    assert min(grid["photo_cloud_m"].values()) > .03 and "GRID COARSENED" in capsys.readouterr().out
    assert "grid_coarsened" in {warning["code"] for warning in report["warnings"]}
    scan = ScanWorkspace(tmp_path / "project")
    xyz, _ = read_fused_points(scan.dense / "fused.ply")
    assert len(xyz) == points["photo_cloud"] == len(read_vis_file(scan.dense / "fused.ply.vis"))
    assert max(ids.max(initial=0) for ids in read_vis_file(scan.dense / "fused.ply.vis")) < report["images"]
    for cloud, station, used in ((xyz, np.load(scan.dense / "scan_station.npy"), grid["photo_cloud_m"]),
                                 (scan.points.xyz, scan.points.station, grid["used_m"])):
        for number, scene in enumerate(("indoor", "outdoor")):
            cells = np.floor(cloud[station == number].astype(np.float64) / used[scene])
            assert len(np.unique(cells, axis=0)) == (station == number).sum()
            assert used is grid["photo_cloud_m"] or used[scene] == pytest.approx(grids[scene], rel=.01)
    with pytest.raises(ValueError, match="scene"):
        importer.import_scan([source], tmp_path / "other", scene={"0": "indoor"}, workers=2)


def test_an_interrupted_import_is_never_accepted(tmp_path, monkeypatch):
    source, project = write_rooms(tmp_path / "scan.e57"), tmp_path / "project"
    products = project / "products"
    with monkeypatch.context() as patch:
        def stop(*args):
            raise KeyboardInterrupt
        patch.setattr(importer, "write_visibility", stop)
        with pytest.raises(KeyboardInterrupt):
            importer.import_scan([source], project, grids=GRID, workers=2)
    assert not (products / "dense").exists() and (products / "dense.importing" / importer.MARKER).is_file()
    (products / "dense").mkdir()  # a new project of the app has empty product folders
    assert importer.main([str(source), "--project", str(project), "--scene", "indoor",
                          "--grid-indoor", "0.02"]) == 0
    assert (products / "dense" / "fused.ply.vis").is_file() and not (products / "dense.importing").exists()
    assert importer.main([str(source), "--project", str(project), "--scene", "indoor"]) == 1  # keeps a finished one
    counter, blocks = multiprocessing.Value("q", 0), E57Reader.chunks
    seen = []

    def chunks(reader, scan, _size, **options):
        for chunk in blocks(reader, scan, 5000, **options):
            seen.append(counter.value)
            yield chunk

    with monkeypatch.context() as patch:  # every block counts, not only the finished scan
        patch.setattr(E57Reader, "chunks", chunks)
        patch.setattr(thinning, "_read_points", counter)
        folder = tmp_path / "parts"
        folder.mkdir()
        result = thinning.read_scan({
            "file": str(source), "scan": 0, "number": 0, "station": 0, "positioned": True, "origin": LV95,
            "folder": str(folder), "grids": GRID, "scenes": np.array(["indoor"]),
            "cameras": {"positions": np.zeros((1, 3)), "stations": np.zeros(1, int)}})
    assert seen[:3] == [0, 5000, 10000] and counter.value == result["counts"]["read"]
    foreign = tmp_path / "foreign" / "products" / "dense.importing"
    foreign.mkdir(parents=True)
    (foreign / "notes.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        importer.import_scan([source], tmp_path / "foreign", workers=2)
    assert (foreign / "notes.txt").is_file()


def test_an_import_that_only_lacks_the_renaming_is_finished(tmp_path, monkeypatch, capsys):
    source, project = write_rooms(tmp_path / "scan.e57"), tmp_path / "project"
    dense, work = project / "products" / "dense", project / "products" / "dense.importing"
    options = {"grids": GRID, "workers": 2}
    if os.name == "nt":  # a file another program reads
        publish = importer._publish
        def blocked(*args):
            with open(work / "fused.ply", "rb"):
                publish(*args)
        with monkeypatch.context() as patch:
            patch.setattr(importer, "_publish", blocked)
            patch.setattr(importer, "PUBLISH_WAIT", 0)
            with pytest.raises(PermissionError, match="complete"):
                importer.import_scan([source], project, **options)
    else:
        importer.import_scan([source], project, **options)
        dense.rename(work)
    assert work.is_dir() and not dense.exists()
    before = (work / "fused.ply").stat().st_mtime_ns
    with monkeypatch.context() as patch:  # nothing is computed again
        patch.setattr(importer, "inspect_files", None)
        report = importer.import_scan([source], project, **options)
    assert (dense / "fused.ply").stat().st_mtime_ns == before and not work.exists() and report["points"]["kept"]
    dense.rename(work)  # other settings: the folder must not pass for this import
    capsys.readouterr()
    importer.import_scan([source], project, scene="outdoor", **options)
    assert "earlier run" not in capsys.readouterr().out and (dense / "fused.ply").stat().st_mtime_ns != before


def test_files_of_another_workflow_are_never_replaced(tmp_path):
    source = write_rooms(tmp_path / "scan.e57", origin=(1200., 340., 20.))
    for name, text in (("georeference.json", '{"scale": 1.0}'), ("image_list.txt", "photo.jpg"),
                       ("scan_origin.json", "{}")):
        products = tmp_path / name / "products"
        products.mkdir(parents=True)
        (products / name).write_text(text, encoding="utf-8")
        with pytest.raises(FileExistsError, match=name):
            importer.import_scan([source], tmp_path / name, grids=GRID, workers=2)
        assert (products / name).read_text(encoding="utf-8") == text and not (products / "dense.importing").exists()
    # its own files from an earlier import are renewed, also for local coordinates; those of control points are not
    products = tmp_path / "own" / "products"
    products.mkdir(parents=True)
    own = {"origin": [0, 0, 0], "crs": "EPSG:2056", "coordinate_metadata": ""}
    (products / "scan_origin.json").write_text(json.dumps(own), encoding="utf-8")
    (products / "georeference.json").write_text('{"method": "control points"}', encoding="utf-8")
    with pytest.raises(FileExistsError, match="georeference.json"):
        importer.import_scan([source], tmp_path / "own", grids=GRID, workers=2)
    (products / "georeference.json").write_text(json.dumps(scan_georeference(LV95, "EPSG:2056", 3)), encoding="utf-8")
    assert importer._check_side_files(products) is None


def test_only_one_import_per_project_runs(tmp_path):
    source, project = write_rooms(tmp_path / "scan.e57"), tmp_path / "project"
    work, lock = project / "products" / "dense.importing", project / "products" / "scan_import.lock"
    work.mkdir(parents=True)
    (work / importer.MARKER).write_text("", encoding="utf-8")
    holder = ("import sys, time; sys.path.insert(0, sys.argv[1])\n"
              "from samcloud.scan import import_scan as i\n"
              "i._locked(lambda files, project: (print('ready', flush=True), time.sleep(60)))([], sys.argv[2])")
    process = subprocess.Popen([sys.executable, "-c", holder, str(Path(importer.__file__).parents[2]), str(project)],
                               stdout=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == "ready"
        pid = lock.read_bytes()[1:] if os.name != "nt" else None
        with pytest.raises(FileExistsError, match=r"process \d+\)"):
            importer.import_scan([source], project, grids=GRID, workers=2)
        assert (work / importer.MARKER).is_file() and (pid is None or int(pid) == process.pid)
    finally:
        process.kill()
        process.communicate()
    assert lock.is_file()  # left by the killed process, no longer locked
    importer.import_scan([source], project, grids=GRID, workers=2)
    assert (project / "products" / "dense" / "fused.ply").is_file() and not work.exists()


def test_range_limit_and_virtual_stations(tmp_path):
    y, z = np.meshgrid(np.arange(-2, 2, .02), np.arange(-2, 2, .02))
    wall = np.column_stack((np.full(y.size, 5.), y.ravel(), z.ravel())).astype(np.float32)
    cloud, views = _store(tmp_path / "wall", wall), plan_views(_sphere(1024))
    for limit, seen in ((20., len(wall)), (4., 0)):
        points, numbers, cube, front = observe(cloud, np.eye(3), np.zeros(3), lambda xyz: np.ones(len(xyz), bool), views,
                                               max_range=limit)
        assert len(points) == seen and set(numbers) == ({0} if seen else set())
        assert (cube.depth_map(views[0], front) > 0).any() == bool(seen)
    track = [[x, 0, 0] for x in (0, .4, .9, 1.1, 1.8, 2.2)]
    assert cluster_stations(track, [None] * 6).tolist() == [0, 0, 0, 1, 1, 2]
    assert cluster_stations(track, [5, 4, 3, 2, 1, 0]).tolist() == [2, 1, 1, 1, 0, 0]


def test_tilted_data_is_reported(tmp_path):
    points = room_points(SCANNERS)
    tilted = np.array([[1, 0, 0], [0, np.cos(.2), -np.sin(.2)], [0, np.sin(.2), np.cos(.2)]])
    for turn, expected in ((np.eye(3), True), (tilted, False)):
        cloud = _store(tmp_path / str(expected), points @ turn.T)
        assert importer.vertical_check(cloud, CAMERAS @ turn.T)["z_is_up"] == expected


def test_scan_georeference_only_adds_the_origin():
    points = np.array([[1.25, -2.5, 3.125], [0, 0, 0]])
    georeference = scan_georeference(LV95, "EPSG:2056", 3)
    np.testing.assert_allclose(enu_to_target(points, georeference, "EPSG:2056"), points + LV95, rtol=0, atol=1e-9)
    shifted = {**georeference, "height_offset_m": .5}
    np.testing.assert_allclose(enu_to_target(points, shifted, "EPSG:2056")[:, 2], points[:, 2] + LV95[2] + .5)
