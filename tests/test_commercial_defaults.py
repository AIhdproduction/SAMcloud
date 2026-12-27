# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The default chain starts no part for non-commercial use only: no SiftGPU, no Depth Anything V2 Large."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from samcloud.app.processing import ProcessingManager
from samcloud.colmap import alignment, matching
from samcloud.colmap.depth_prior import resolve_depth_model
from samcloud.core.configuration import load_global_config
from samcloud.core.licence_status import depth_model_failure, licence_status, write_result_record
from samcloud.engine import pipeline

DB, PAIRS = Path("database.db"), Path("pairs.txt")
MATCHERS = {
    "exhaustive": lambda **kw: alignment.matching_command(
        "colmap", DB, strategy="exhaustive", max_num_neighbors=0, max_distance=0, **kw),
    "spatial": lambda **kw: alignment.matching_command(
        "colmap", DB, strategy="spatial", max_num_neighbors=50, max_distance=200, **kw),
    "panorama": lambda **kw: alignment.panorama_matching_command("colmap", DB, image_count=1350, **kw),
    "recordings": lambda **kw: alignment.pairs_matching_command("colmap", DB, PAIRS, rig=True, **kw),
}


def _value(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def _extract(**options) -> list[str]:
    return alignment.feature_extractor_command(
        "colmap", DB, Path("images"), Path("list.txt"), camera_model="OPENCV", max_image_size=4000,
        max_num_features=16384, estimate_affine_shape=False, domain_size_pooling=False, **options)


@pytest.mark.parametrize("name", MATCHERS)
def test_matching_never_starts_siftgpu_by_default(name: str) -> None:
    own = MATCHERS[name](gpu=True)
    assert own[:3] == [sys.executable, "-m", "samcloud.colmap.matching"]
    cpu = MATCHERS[name](gpu=False)
    assert cpu == own[3:]  # the same pairs and options without a GPU
    assert _value(cpu, "--FeatureMatching.use_gpu") == "0"
    chosen = MATCHERS[name](gpu=True, siftgpu=True)
    assert chosen[0] == "colmap" and _value(chosen, "--FeatureMatching.use_gpu") == "1"
    assert _value(MATCHERS[name](gpu=False, siftgpu=True), "--FeatureMatching.use_gpu") == "0"


def test_extraction_never_starts_siftgpu_by_default() -> None:
    assert _value(_extract(), "--FeatureExtraction.use_gpu") == "0"
    assert _value(_extract(siftgpu=True), "--FeatureExtraction.use_gpu") == "1"


def test_no_other_source_line_asks_colmap_for_the_gpu_extractor_or_matcher() -> None:
    root = Path(alignment.__file__).resolve().parents[1]
    hits = [path.relative_to(root).as_posix() for path in root.rglob("*.py") if "splat" not in path.parts
            and any(term in path.read_text(encoding="utf-8")
                    for term in ("FeatureExtraction.use_gpu", "FeatureMatching.use_gpu", "automatic_reconstructor"))]
    assert sorted(hits) == ["colmap/alignment.py", "colmap/matching.py"]


def test_own_matcher_refuses_a_siftgpu_command() -> None:
    with pytest.raises(ValueError, match="SiftGPU"):
        matching.run("colmap", "exhaustive_matcher", ["--database_path", "x.db", "--FeatureMatching.use_gpu", "1"])


def test_own_matcher_uses_colmap_on_the_cpu_without_cuda(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(matching, "cuda_usable", lambda: False)
    monkeypatch.setattr(matching.subprocess, "run",
                        lambda command: calls.append(command) or type("Result", (), {"returncode": 0}))
    arguments = ["--database_path", "x.db", "--FeatureMatching.use_gpu", "0"]
    assert matching.run("colmap", "exhaustive_matcher", arguments) == 0
    assert calls == [["colmap", "exhaustive_matcher", *arguments]]


def test_threads_follow_free_memory() -> None:
    assert alignment.extraction_threads(12_000_000, 86 * 2**30, 32) == 14
    assert alignment.extraction_threads(1232 * 1232, 86 * 2**30, 32) == 32
    assert alignment.extraction_threads(60_000_000, 2 * 2**30, 32) == 1


# ------------------------------------------------------------------ matcher against brute force


def _descriptors(count: int, seed: int) -> np.ndarray:
    values = np.random.default_rng(seed).gamma(0.6, size=(count, 128))
    return np.clip(np.rint(512 * values / np.linalg.norm(values, axis=1, keepdims=True)), 0, 255).astype(np.uint8)


def _brute_force(first: np.ndarray, second: np.ndarray) -> set[tuple[int, int]]:
    """COLMAP's rule written out in 64-bit numbers."""
    similarity = first.astype(np.int64) @ second.astype(np.int64).T

    def one_way(values: np.ndarray) -> np.ndarray:
        order = np.argsort(-values, axis=1, kind="stable")[:, :2]
        angle = np.arccos(np.minimum(np.take_along_axis(values, order, 1) / 512.0**2, 1.0))
        return np.where((angle[:, 0] <= 0.7) & (angle[:, 0] < 0.8 * angle[:, 1]), order[:, 0], -1)

    forward, backward = one_way(similarity), one_way(similarity.T)
    return {(i, int(j)) for i, j in enumerate(forward) if j >= 0 and backward[j] == i}


@pytest.fixture
def scene() -> tuple[np.ndarray, np.ndarray]:
    first = _descriptors(400, 1)
    noise = np.random.default_rng(3).integers(-6, 7, size=(250, 128))
    second = np.vstack((np.clip(first[:250][::-1] + noise, 0, 255).astype(np.uint8), _descriptors(200, 2)))
    second[260] = second[10]  # two equal candidates: ambiguous, no match
    return first, second


@pytest.mark.parametrize("size", [None, 200_000, 5000])
def test_matches_equal_brute_force(scene, size: int | None) -> None:
    import torch

    first, second = scene
    found = matching.match_descriptors(
        torch.from_numpy(first), torch.from_numpy(second), buffer=None if size is None else torch.empty(size))
    expected = _brute_force(first, second)
    assert len(expected) > 200
    assert {tuple(pair) for pair in found.tolist()} == expected


def test_matches_with_empty_or_single_descriptor_sets(scene) -> None:
    import torch

    first = torch.from_numpy(scene[0])
    assert matching.match_descriptors(first, first[:0]).shape == (0, 2)
    assert matching.match_descriptors(first, first[5:6]).tolist() == [[5, 0]]


def _database(path: Path, sets: list[np.ndarray]) -> None:
    import pycolmap

    with pycolmap.Database.open(path) as database:
        camera = pycolmap.Camera.create_from_model_name(1, "PINHOLE", 500, 640, 480)
        camera_id = database.write_camera(camera)
        for number, data in enumerate(sets):
            image_id = database.write_image(pycolmap.Image(name=f"{number}.jpg", camera_id=camera_id))
            keypoints = np.random.default_rng(number).uniform(0, 480, size=(len(data), 2)).astype(np.float32)
            database.write_keypoints(image_id, keypoints)
            database.write_descriptors(image_id, pycolmap.FeatureDescriptors(pycolmap.FeatureExtractorType.SIFT, data))


def test_database_gets_all_pairs_and_an_interrupted_run_continues(tmp_path, scene, monkeypatch) -> None:
    import pycolmap

    path = tmp_path / "database.db"
    first, second = scene
    _database(path, [first, second, _descriptors(5, 9)])
    options = {"database_path": str(path), "FeatureMatching.use_gpu": "0"}
    assert matching.match_database("exhaustive_matcher", options, device="cpu") == 3
    with pycolmap.Database.open(path) as database:
        ids = [image.image_id for image in database.read_all_images()]
        stored = {tuple(int(value) for value in pair) for pair in database.read_matches(ids[0], ids[1])}
        assert stored == _brute_force(first, second)
        assert database.exists_matches(ids[0], ids[2]) and len(database.read_matches(ids[0], ids[2])) == 0
        database.delete_matches(ids[0], ids[1])
    monkeypatch.setattr(matching, "MIN_MATCHES", 1)
    assert matching.match_database("exhaustive_matcher", options, device="cpu") == 1  # only the missing pair


def test_pair_list_and_sequential_modes_select_colmaps_pairs(tmp_path) -> None:
    import pycolmap

    path = tmp_path / "database.db"
    _database(path, [_descriptors(20, seed) for seed in range(6)])
    listed = tmp_path / "pairs.txt"
    listed.write_text("0.jpg 3.jpg\n1.jpg 2.jpg\n", encoding="utf-8")
    assert matching.match_database(
        "matches_importer", {"database_path": str(path), "match_list_path": str(listed), "match_type": "pairs"},
        device="cpu") == 2
    with pycolmap.Database.open(path) as database:
        database.clear_matches()
    options = {"database_path": str(path), "SequentialMatching.overlap": "1"}
    assert matching.match_database("sequential_matcher", options, device="cpu") == 5
    with pytest.raises(ValueError, match="Unsupported matcher options"):
        matching.match_database("sequential_matcher", {**options, "SiftMatching.max_ratio": "0.9"}, device="cpu")


# ------------------------------------------------------------------ what a run records


def test_feature_report_and_database_guard(tmp_path) -> None:
    default = alignment.feature_report(gpu=True, siftgpu=False)
    assert default["commercial"] is True and "PyTorch" in default["matcher"]
    assert alignment.feature_report(gpu=True, siftgpu=False, cuda=False)["matcher"] == "COLMAP (CPU)"
    siftgpu = alignment.feature_report(gpu=True, siftgpu=True)
    assert siftgpu["commercial"] is False
    database = tmp_path / "database.db"
    database.write_bytes(b"features of an older run")
    pipeline._prepare_feature_database(database, default)
    assert not database.exists()  # unknown origin (SiftGPU before 2026-12-26)
    database.write_bytes(b"own features")
    pipeline._prepare_feature_database(database, default)
    assert database.exists()  # an interrupted run continues
    pipeline._prepare_feature_database(database, siftgpu)
    assert not database.exists()


def test_normal_photos_next_to_a_360_recording_get_the_photo_threshold(tmp_path) -> None:
    commands: list[list[str]] = []
    options = dict(siftgpu=False, camera_model="OPENCV", camera_peak_threshold=0.0055)
    for capture_type in ("panorama_360", "drone_gps"):
        alignment.extract_features_by_group(commands.append, "colmap", DB, tmp_path, ["a.jpg"], {"a.jpg": 0}, tmp_path,
                                            capture_type=capture_type, **options)
    mixed, drone = commands
    assert _value(mixed, "--SiftExtraction.peak_threshold") == "0.0055"
    assert "--SiftExtraction.edge_threshold" not in mixed
    assert "--SiftExtraction.peak_threshold" not in drone


def test_moge_is_pinned_to_the_checked_commit() -> None:
    lines = (Path(alignment.__file__).resolve().parents[2] / "requirements-moge.txt").read_text(encoding="utf-8").splitlines()
    packages = [line for line in lines if line and not line.startswith("#")]
    assert [line.split(" @ ")[0] for line in packages] == ["moge", "utils3d"]
    assert all(len(line.rsplit("@", 1)[1]) == 40 for line in packages)


def test_every_profile_uses_the_commercial_parts() -> None:
    config = load_global_config("colmap.yml")
    assert config["features"]["engine"] == "commercial"
    assert resolve_depth_model(config["depth_prior"]) == ("moge2", "large")
    assert "depth_prior" not in config["dense_reconstruction"]["outdoor_depth"]
    folder = Path(alignment.__file__).resolve().parents[2] / "config"
    for path in [*folder.rglob("*.yml"), *folder.rglob("*.yaml")]:
        for line in path.read_text(encoding="utf-8").splitlines():
            setting = line.split("#")[0].replace(" ", "")
            assert setting not in ("usage:non_commercial", "engine:siftgpu", "depth_model:large"), path


@pytest.mark.parametrize("capture_type", ["drone_gps", "camera", "panorama_360"])
def test_app_passes_the_engine_only_when_chosen(tmp_path, capture_type: str) -> None:
    project = {"acquisition": {"type": capture_type}, "settings": {"classification": {"class_set": "indoor"}}}
    command = ProcessingManager._pipeline_command(object(), tmp_path, project, "none")
    assert "--feature-engine" not in command
    choice = pipeline._depth_prior_settings(pipeline._argument_parser().parse_args(command[3:]))
    assert (choice["provider"], choice["model"]) == ("moge2", "large")
    project["settings"]["workflow"] = {"feature_engine": "siftgpu"}
    command = ProcessingManager._pipeline_command(object(), tmp_path, project, "none")
    assert _value(command, "--feature-engine") == "siftgpu"


# ------------------------------------------------------------------ licence status of a project


def _write(path: Path, content: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content), encoding="utf-8")


def test_licence_status_of_a_new_project_follows_its_settings(tmp_path) -> None:
    project = {"settings": {"classification": {"class_set": "indoor"}}}
    assert licence_status(tmp_path, project) == {"commercial": True, "reasons": []}
    project["settings"].update(workflow={"feature_engine": "siftgpu"}, refinement={"depth_model": "large"})
    assert licence_status(tmp_path, project) == {"commercial": False, "reasons": ["siftgpu", "depth_large"]}


def test_licence_status_of_a_computed_project_follows_its_records(tmp_path) -> None:
    project = {"settings": {"classification": {"class_set": "indoor"}, "refinement": {"depth_model": "large"}}}
    sparse, dense = tmp_path / "products" / "sparse", tmp_path / "products" / "dense"
    _write(sparse / "final_model.txt", "0")
    _write(dense / "depth_prior.json", {"model": "large"})  # older report without provider
    assert licence_status(tmp_path, project)["reasons"] == ["features_unrecorded", "depth_large"]
    _write(sparse / "features.json", {"commercial": True})
    _write(dense / "depth_prior.json", {"provider": "moge2", "model": "large"})
    assert licence_status(tmp_path, project)["commercial"] is True
    _write(tmp_path / "products" / "splat" / "splat_meta.json", {"quality": "fine"})
    assert licence_status(tmp_path, project)["reasons"] == ["splat"]
    # as samcloud/splat/run.py writes it: the status is nested under "licence" and may be open (None)
    parts = [{"part": "trainer", "name": "gsplat", "licence": "Apache-2.0", "commercial": True}]
    for noted, reasons in (({"commercial": False, "parts": parts}, ["splat"]), ({"commercial": None, "parts": parts}, ["splat"]),
                           ({"parts": parts}, ["splat"]), (True, ["splat"]), ({"commercial": True, "parts": parts}, [])):
        _write(tmp_path / "products" / "splat" / "splat_meta.json",
               {"quality": "fine", "trainer": {"name": "gsplat", "version": "1.5.3"}, "licence": noted, "notes": []})
        assert licence_status(tmp_path, project)["reasons"] == reasons
    assert licence_status(tmp_path, project)["commercial"] is True


def test_a_cloud_without_any_record_is_not_called_commercial(tmp_path) -> None:
    _write(tmp_path / "products" / "viewer" / "metadata.json", {})
    project = {"settings": {"classification": {"class_set": "outdoor"}}}
    assert licence_status(tmp_path, project)["reasons"] == ["features_unrecorded"]


def test_the_depth_model_of_the_result_counts_and_a_missing_one_is_named(tmp_path) -> None:
    project = {"settings": {"classification": {"class_set": "indoor"}}}
    products = tmp_path / "products"
    _write(products / "dense" / "features.json", {"commercial": True})
    _write(products / "dense" / "depth_prior.json", {"provider": "moge2", "model": "large"})  # a newer, unfinished run
    _write(products / "classified" / "classified.ply", "")
    result = products / "classified" / "classified.ply"
    write_result_record(result, products / "dense", {"provider": "depth_anything_v2", "model": "large", "views": 3})
    assert licence_status(tmp_path, project)["reasons"] == ["depth_large"]
    assert depth_model_failure(tmp_path) is None
    write_result_record(result, products / "dense", {"skipped": "weights missing", "provider": "moge2", "model": "large"})
    assert licence_status(tmp_path, project)["commercial"] is True
    assert depth_model_failure(tmp_path) == "weights missing"


@pytest.mark.anyio
@pytest.mark.parametrize("language, text, reason, cause", [
    ("de", "Ohne Tiefenmodell gerechnet", "MoGe-2 weights missing: x", "Die Modelldatei fehlt"),
    ("de", "Ohne Tiefenmodell gerechnet", "MoGe-2 python package 'moge' is not installed", "Das Programmpaket des Modells fehlt"),
    ("en", "Computed without the depth model", "CUDA out of memory", "stopped with an error"),
])
async def test_project_page_says_that_the_depth_model_was_missing(
    tmp_path, monkeypatch, language: str, text: str, reason: str, cause: str,
) -> None:
    from nicegui.testing.user_simulation import user_simulation

    from samcloud.app.pages import home

    monkeypatch.setattr("samcloud.app.i18n.current_language", lambda: language)
    _write(tmp_path / "products" / "classified" / "provenance.json", {"depth_prior": {"skipped": reason}})
    async with user_simulation(root=lambda: home._render_depth_model_failure(tmp_path)) as user:
        await user.open("/")
        await user.should_see(text)
        await user.should_see(cause)


def test_licence_status_of_a_scan_ignores_the_photo_steps(tmp_path) -> None:
    project = {"acquisition": {"type": "scan"}, "settings": {"workflow": {"feature_engine": "siftgpu"}}}
    assert licence_status(tmp_path, project) == {"commercial": True, "reasons": []}


def _sidebar_route() -> None:
    from samcloud.app import layout

    layout.render_page("Page", lambda: None, current_path="/targets")


def _home_route() -> None:
    from samcloud.app.pages import home

    home.render()


_sidebar_route.__module__ = _home_route.__module__ = "tests.licence_sidebar_route"


def _licence_lines(user) -> list:
    return [element for element in user.client.elements.values() if "licence-status" in element._markers]


@pytest.mark.anyio
@pytest.mark.parametrize("language, allowed, short, full", [
    ("de", False, "Nicht kommerziell nutzbar", "Lizenz der Kette: nicht kommerziell nutzbar – SiftGPU"),
    ("en", False, "No commercial use", "Licence of the chain: no commercial use – SiftGPU"),
    ("de", True, "Kommerziell nutzbar", "Lizenz der Kette: kommerziell nutzbar"),
    ("en", True, "Commercial use allowed", "Licence of the chain: commercial use allowed")])
async def test_the_sidebar_states_the_licence_and_its_reason(tmp_path, monkeypatch, language, allowed, short, full) -> None:
    from nicegui import ui
    from nicegui.testing.user_simulation import user_simulation

    from samcloud.app import layout
    from samcloud.app.state import state

    def project(engine: str) -> dict:
        return {"project": {"name": "P"}, "settings": {"workflow": {"feature_engine": engine}, "classification": {"class_set": "outdoor"}}}

    current = [project("commercial" if allowed else "siftgpu")]
    monkeypatch.setattr("samcloud.app.i18n.current_language", lambda: language)
    monkeypatch.setattr(layout, "_LICENCE_SECONDS", .2, raising=False)
    monkeypatch.setattr(state, "active_project_directory", tmp_path)
    monkeypatch.setattr(state, "active_project", lambda: current[0])
    async with user_simulation(root=lambda: None) as user:
        ui.page("/targets")(_sidebar_route)
        await user.open("/targets")
        line, = _licence_lines(user)
        await user.should_see(short)
        assert line.props["aria-label"].startswith(full) and line.props["tabindex"] == "0"
        assert ("sam-licence-warning" in line.classes) is not allowed
        assert any(type(child).__name__ == "Tooltip" and child.text.startswith(full) for child in line.default_slot.children)
        current[0] = project("siftgpu" if allowed else "commercial")  # another project, or a run with other settings
        await asyncio.sleep(.7)
        line, = _licence_lines(user)
        assert ("sam-licence-warning" in line.classes) is allowed
        current[0] = None  # closed
        await asyncio.sleep(.7)
        assert _licence_lines(user) == []


@pytest.mark.anyio
async def test_the_overview_shows_the_licence_once_and_none_without_a_project(tmp_path, monkeypatch) -> None:
    from nicegui import ui
    from nicegui.testing.user_simulation import user_simulation

    from samcloud.app.pages import home
    from samcloud.app.state import state

    monkeypatch.setattr(home, "_render_recent_projects", lambda: None)
    project = {"project": {"name": "P"}, "workflow": {}, "acquisition": {"type": "camera"}, "settings": {}}
    async with user_simulation(root=lambda: None) as user:
        ui.page("/")(_home_route)
        for directory, lines in ((tmp_path, 1), (None, 0)):
            monkeypatch.setattr(state, "active_project_directory", directory)
            monkeypatch.setattr(state, "active_project", lambda: project if state.active_project_directory else None)
            await user.open("/")
            found = _licence_lines(user)
            assert len(found) == lines
            assert all("sam-sidebar-end" in line.parent_slot.parent.parent_slot.parent.classes for line in found)
            await user.should_see(marker="sidebar-tech")


@pytest.mark.parametrize("language", ["de", "en"])
def test_licence_texts_exist_for_every_reason(language: str) -> None:
    folder = Path(alignment.__file__).resolve().parents[1] / "app" / "locales" / language
    home = json.loads((folder / "home.json").read_text(encoding="utf-8"))["licence"]["reason"]
    report = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))["summary"]["licence_reason"]
    assert set(home) == set(report) == {"siftgpu", "features_unrecorded", "depth_large", "splat"}
    assert home == report
