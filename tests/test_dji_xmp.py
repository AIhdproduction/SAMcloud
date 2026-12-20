# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Regression tests for DJI RTK metadata parsing and selection."""

from __future__ import annotations

from pathlib import Path

from samcloud.engine.extract_gps import dji_position_stddevs, dji_rtk_fix_counts, is_dji_rtk_project, parse_dji_rtk_xmp, rtk_request_check


def test_dji_xmp_fixed_rtk_metadata_is_parsed() -> None:
    jpeg = (
        b"\xff\xd8prefix<x:xmpmeta xmlns:drone-dji='http://www.dji.com/drone-dji/1.0/'>"
        b"<rdf:Description drone-dji:RtkFlag=\"50\" drone-dji:RtkStdLon=\"0.004\" "
        b"drone-dji:RtkStdLat=\"0.008\" drone-dji:RtkStdHgt=\"0.025\"/>"
        b"</x:xmpmeta>suffix\xff\xd9"
    )

    metadata = parse_dji_rtk_xmp(jpeg)

    assert metadata is not None
    assert (metadata.flag, metadata.std_lon_m, metadata.std_lat_m, metadata.std_hgt_m) == (50, 0.004, 0.008, 0.025)
    assert dji_position_stddevs(metadata, 3.0, 5.0) == (0.01, 0.01, 0.025)


def test_dji_xmp_missing_metadata_returns_none() -> None:
    assert parse_dji_rtk_xmp(b"\xff\xd8ordinary jpeg bytes without an XMP packet\xff\xd9") is None


def test_dji_float_rtk_uses_standard_gps_precision() -> None:
    metadata = parse_dji_rtk_xmp(b'<rdf:Description drone-dji:RtkFlag="34" drone-dji:RtkStdLon="0.01"/>')
    assert dji_position_stddevs(metadata, 3.0, 5.0) == (3.0, 3.0, 5.0)


def test_dji_rtk_project_requires_at_least_ninety_percent_fixed_images(tmp_path: Path) -> None:
    fixed = b'<rdf:Description drone-dji:RtkFlag="50" drone-dji:RtkStdLon="0.01" drone-dji:RtkStdLat="0.01" drone-dji:RtkStdHgt="0.02"/>'
    floating = b'<rdf:Description drone-dji:RtkFlag="34"/>'
    images = []
    for index in range(10):
        image = tmp_path / f"image_{index}.jpg"
        image.write_bytes(fixed if index < 9 else floating)
        images.append(image)

    assert is_dji_rtk_project(images)
    images[-2].write_bytes(floating)
    assert not is_dji_rtk_project(images)


def _jpegs(directory: Path, contents: list[bytes]) -> list[Path]:
    paths = []
    for index, content in enumerate(contents):
        path = directory / f"image_{index}.jpg"
        path.write_bytes(b"\xff\xd8" + content + b"\xff\xd9")
        paths.append(path)
    return paths


# Non-RTK DJI drone: DJI XMP without RtkFlag (as a Mini series drone writes it).
NO_RTK = b'<rdf:Description drone-dji:AbsoluteAltitude="+609.075" drone-dji:RelativeAltitude="+60.000"/>'
FIXED = b'<rdf:Description drone-dji:RtkFlag="50" drone-dji:RtkStdLon="0.01" drone-dji:RtkStdLat="0.01" drone-dji:RtkStdHgt="0.02"/>'


def test_requested_rtk_without_any_fix_falls_back_to_standard_gps(tmp_path: Path) -> None:
    images = _jpegs(tmp_path, [NO_RTK] * 5)
    dji, fixed = dji_rtk_fix_counts(images)
    assert (dji, fixed) == (5, 0)
    effective, message = rtk_request_check(True, len(images), dji, fixed)
    assert effective is False and message == "RTK angefordert, aber Bilder ohne RTK-Fix – mit Standard-GPS gerechnet."


def test_requested_rtk_with_fixed_images_stays_rtk(tmp_path: Path) -> None:
    images = _jpegs(tmp_path, [FIXED] * 5)
    assert rtk_request_check(True, 5, *dji_rtk_fix_counts(images)) == (True, None)


def test_mixed_fix_uses_standard_gps_and_says_so(tmp_path: Path) -> None:
    images = _jpegs(tmp_path, [FIXED] * 3 + [NO_RTK] * 2)
    effective, message = rtk_request_check(True, 5, *dji_rtk_fix_counts(images))
    assert effective is False and "nur 3 von 5 Bildern mit RTK-Fix" in message


def test_other_makers_keep_the_requested_mode(tmp_path: Path) -> None:
    images = _jpegs(tmp_path, [b"Exif other maker"] * 3)
    assert dji_rtk_fix_counts(images) == (0, 0)
    assert rtk_request_check(True, 3, 0, 0) == (True, None)
    assert rtk_request_check(False, 3, 0, 0) == (False, None)


def test_standard_gps_request_is_not_switched_without_fixed_metadata(tmp_path: Path) -> None:
    images = _jpegs(tmp_path, [NO_RTK] * 4)
    assert rtk_request_check(False, 4, *dji_rtk_fix_counts(images)) == (False, None)
