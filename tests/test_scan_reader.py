# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Check point ownership, precision, image orientation and E57 geometry."""

import warnings

import numpy as np
from PIL import Image
import pytest

from samcloud.scan import e57_reader
from samcloud.scan.cameras import Camera, Pose, scan_origin, scan_pose, scan_to_camera
from samcloud.scan.e57_reader import E57Reader
from scan_fixtures import LOCAL, LV95, RGB16, ROTATION, SLAM_XYZ, TIMES, write_slam, write_tls


def test_tls_chunks_owned_scaled_and_georeferenced(tmp_path):
    with E57Reader(write_tls(tmp_path / "tls.e57")) as reader:
        info = reader.scan_metadata(0)
        assert "rlms:amplitude" in info["points"]["fields"]
        pose = scan_pose(info)
        chunks = list(reader.chunks(0, capacity=3))
        assert [c.start for c in chunks] == [0, 3, 6]
        assert all(c.scan_index == 0 and c.valid.all() and c.time_stamp is None for c in chunks)
        assert [len(c.xyz) for c in chunks] == [3, 3, 1]
        xyz = np.concatenate([c.xyz for c in chunks])
        assert xyz.dtype == np.float64
        world = np.column_stack((-LOCAL[:, 1], LOCAL[:, 0], LOCAL[:, 2])) + LV95
        np.testing.assert_allclose(pose.to_world(xyz), world, rtol=0, atol=1e-6)
        np.testing.assert_allclose(pose.from_world(world), LOCAL, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(np.concatenate([c.rgb for c in chunks]), RGB16 // 257)
        np.testing.assert_allclose(np.concatenate([c.intensity for c in chunks]), np.arange(7) * 12.25)
        camera_pose = Pose.from_dict(reader.image_metadata(1)["pose"])
        np.testing.assert_allclose(scan_to_camera(xyz, pose, camera_pose), LOCAL + [0, 4, 0], atol=1e-9)


@pytest.mark.parametrize("color_limits", [True, False])
def test_slam_world_coordinates_timestamps_and_16_bit_rgb(tmp_path, color_limits):
    path = write_slam(tmp_path / "slam.e57", color_limits=color_limits)
    with E57Reader(path) as reader:
        info = reader.scan_metadata(0)
        assert scan_origin(info) is None
        pose = scan_pose(info)
        np.testing.assert_array_equal(pose.rotation, np.eye(3))
        np.testing.assert_array_equal(pose.translation, np.zeros(3))
        chunks = list(reader.chunks(0, capacity=2))
        xyz = np.concatenate([c.xyz for c in chunks])
        assert xyz.dtype == np.float64
        np.testing.assert_allclose(xyz, SLAM_XYZ + LV95, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(np.concatenate([c.time_stamp for c in chunks]), TIMES)
        rgb = np.concatenate([c.rgb for c in chunks])
        assert rgb.dtype == np.uint8
        np.testing.assert_array_equal(rgb, np.rint(RGB16 / 257))
        np.testing.assert_array_equal(rgb[:3], [[0, 128, 255], [255, 1, 0], [0, 1, 127]])
        assert reader.read_mask(0) is None


def test_selected_buffers_and_limits(tmp_path, monkeypatch):
    path = write_tls(tmp_path / "tls.e57")
    requested = []
    source_buffer = e57_reader.lib.SourceDestBuffer

    def track(file, name, *args):
        requested.append(name)
        return source_buffer(file, name, *args)

    monkeypatch.setattr(e57_reader.lib, "SourceDestBuffer", track)
    with E57Reader(path) as reader:
        chunks = list(reader.chunks(1, capacity=2, limit=3, fields=("xyz",)))
        assert requested == ["cartesianX", "cartesianY", "cartesianZ"]
        assert [len(c.xyz) for c in chunks] == [2, 1]
        assert all(c.scan_index == 1 and c.rgb is c.intensity is c.time_stamp is None for c in chunks)
        assert list(reader.chunks(0, limit=0)) == []
        for options in ({"capacity": 0}, {"limit": -1}, {"fields": ("rlms:amplitude",)}):
            with pytest.raises(ValueError):
                list(reader.chunks(0, **options))


def test_missing_attributes_and_invalid_pose(tmp_path):
    with E57Reader(write_tls(tmp_path / "plain.e57", attributes=False)) as reader:
        chunk, = reader.chunks(0)
        assert chunk.rgb is chunk.intensity is chunk.time_stamp is None
        info = reader.scan_metadata(0)
        info["pose"]["rotation"]["w"] = 0.
        with pytest.raises(ValueError):
            scan_pose(info)


@pytest.mark.parametrize("factor, accepted", [(1 + 1e-5, True), (1 - 9e-4, True), (1.002, False), (.998, False)])
def test_rounded_quaternions_are_normalised(factor, accepted):
    pose = {"rotation": dict(zip("wxyz", np.array(ROTATION) * factor)), "translation": dict(x=1., y=2., z=3.)}
    if accepted:
        rotation = Pose.from_dict(pose).rotation
        np.testing.assert_allclose(rotation, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)
    else:
        with pytest.raises(ValueError):
            Pose.from_dict(pose)


@pytest.mark.parametrize("writer", [write_tls, write_slam])
def test_prefetch_covers_every_blob_and_keeps_the_bytes(tmp_path, writer, monkeypatch):
    path = writer(tmp_path / "scan.e57")
    raw = path.read_bytes()
    payload = b"".join(raw[start:start + 1020] for start in range(0, len(raw), 1024))
    with E57Reader(path) as reader:
        ranges = reader._blob_ranges()
        assert len(ranges) == reader.vector("images2D").childCount()
        for index, blobs in enumerate(ranges):
            representation = reader.vector("images2D")[index]["sphericalRepresentation"]
            for name, (offset, length) in blobs.items():
                blob = representation[name]
                expected = np.empty(blob.byteCount(), np.uint8)
                blob.read(expected, 0, len(expected))
                assert length >= len(expected)
                start = offset // 1024 * 1020 + offset % 1024
                assert expected.tobytes() in payload[start:start + 16 + length]
        image = reader.read_image(0)
    monkeypatch.setattr(E57Reader, "_blob_ranges", lambda self: [])
    with E57Reader(path) as reader:
        np.testing.assert_array_equal(reader.read_image(0), image)


def test_spherical_points_and_invalid_states():
    fields = {"sphericalRange": np.array([2., 0., -1., 3., 4.]),
              "sphericalAzimuth": np.array([np.pi / 2, 0., 0., 0., np.nan]),
              "sphericalElevation": np.zeros(5),
              "sphericalInvalidState": np.array([0, 0, 0, 1, 0])}
    xyz, valid = e57_reader._coordinates(fields)
    np.testing.assert_allclose(xyz[:2], [[0., 2., 0.], [0., 0., 0.]], atol=1e-12)
    np.testing.assert_array_equal(valid, [True, True, False, False, False])
    fields = {"cartesian" + axis: values for axis, values in zip("XYZ", xyz.T)}
    fields["cartesianInvalidState"] = np.array([1, 0, 0, 0, 0])
    _, valid = e57_reader._coordinates(fields)
    np.testing.assert_array_equal(valid, [False, True, True, True, False])


@pytest.mark.parametrize("png", [False, True])
def test_image_mask_and_spherical_projection(tmp_path, png):
    with E57Reader(write_tls(tmp_path / "tls.e57", png=png)) as reader:
        camera = reader.image_camera(0)
        assert camera.wraps
        image, mask = reader.read_image(0), reader.read_mask(0)
    assert image.shape == (128, 256, 3) and image.dtype == np.uint8
    assert mask.shape == (128, 256) and mask.dtype == np.uint8
    assert (mask[:-16] == 255).all() and (mask[-16:] == 0).all()
    uv, depth, valid = camera.project(LOCAL)
    assert valid.all()
    np.testing.assert_allclose(camera.rays(uv) * depth[:, None], LOCAL, atol=1e-12)
    np.testing.assert_allclose(uv[:4], [[128, 64], [64, 64], [192, 64], [128, 32]], atol=1e-12)
    x, y = uv[:4].astype(int).T
    np.testing.assert_allclose(image[y, x], [[0, 0, 255], [0, 255, 0], [255, 0, 0], [0, 255, 255]], atol=4)


def test_panorama_warning_and_explicit_limit(tmp_path, monkeypatch):
    with E57Reader(write_tls(tmp_path / "tls.e57")) as reader:
        # Trigger the same Pillow warning as a large panorama without allocating 93 MP.
        monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 30_000)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            reader.read_image(0)
            reader.read_mask(0)
        assert Image.MAX_IMAGE_PIXELS == 30_000
        monkeypatch.setattr(e57_reader, "_MAX_PIXELS", 32_767)
        with pytest.raises(ValueError, match="pixel limit"):
            reader.read_image(0)


def test_pinhole_rays_and_invalid_parameters():
    params = dict(imageWidth=640, imageHeight=480, pixelWidth=.001, pixelHeight=.001,
                  focalLength=.05, principalPointX=320., principalPointY=240.)
    camera = Camera("pinholeRepresentation", params)
    uv = np.array([[320., 240.], [50., 100.], [411., 390.]])
    projected, _, valid = camera.project(camera.rays(uv))
    assert valid.all()
    np.testing.assert_allclose(projected, uv, atol=1e-12)
    assert not camera.project([[0., 0., 1.]])[2][0]
    # x right, y up, z backwards: what lies higher appears nearer to the first row
    np.testing.assert_allclose(camera.project([[1., 0., -5.], [0., 1., -5.]])[0], [[330., 240.], [320., 230.]])
    with pytest.raises(ValueError):
        Camera("pinholeRepresentation", {**params, "focalLength": 0.})
