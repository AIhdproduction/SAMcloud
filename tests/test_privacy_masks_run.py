"""Offline coverage of the alignment mask run and shared SAM features."""

import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from samcloud.assistant.visual import privacy_masks as pm


class Predictor:
    def __init__(self):
        self.args = SimpleNamespace(conf=0.4)
        self.model = None
        self.encoded = []
        self.prompts = []
        self.calls = []
        self.fail = False

    def get_im_features(self, tile):
        value = int(tile[0, 0, 0])
        self.encoded.append(value)
        return {"value": value}

    def __call__(self, source, text):
        if self.model is None:
            self.model = SimpleNamespace(names=[], text_embeddings={})
        features = self.get_im_features(source)
        assert "language" not in features
        assert features["value"] == source[0, 0, 0]
        if self.model.names != text:
            self.prompts.append(tuple(text))
            self.model.names = text
            self.model.text_embeddings = {"language": text[0]}
        features.update(self.model.text_embeddings)
        assert features["language"] == text[0]
        self.calls.append((features["value"], text[0], self.args.conf))
        if self.fail and text == list(pm.PLATE_PROMPTS):
            self.fail = False
            raise RuntimeError("failed tile")
        return features["value"]


class Labeler:
    def __init__(self, predictor, names, prompts):
        self.predictor = predictor
        self._flat_prompts = prompts[0]
        self.kind = names[0]

    def label_image_scores(self, image):
        labels = np.zeros(image.shape[:2], np.uint8)
        for i, tile in enumerate(np.split(image, 2, axis=1)):
            value = self.predictor(tile, self._flat_prompts)
            row = {"person": 1, "screen": 5, "plate": 9, "window": 13}[self.kind]
            col = i * tile.shape[1] + value
            labels[row:row + 2, col:col + 2] = 1
        return labels, labels.astype(np.float16)


@pytest.fixture
def predictor(monkeypatch):
    predictor = Predictor()
    monkeypatch.setattr(pm, "_make_labeler", lambda names, prompts: Labeler(predictor, names, prompts))
    monkeypatch.setattr(pm, "gpu_free_gb", lambda: 24)
    monkeypatch.setattr(pm, "release_cuda_memory", lambda: None)
    return predictor


@pytest.fixture
def photos(tmp_path, predictor):
    root = tmp_path / "processing_cache" / "dense" / "images"
    root.mkdir(parents=True)
    for i, name in enumerate(("a.png", "b.png", "c.png")):
        pixels = np.full((16, 32, 3), 2 * i + 1, np.uint8)
        pixels[:, 16:] += 1
        assert cv2.imwrite(str(root / name), pixels)
    return root, predictor


def test_cached_passes_match_uncached_pixels(tmp_path, photos, monkeypatch):
    root, predictor = photos
    assert pm.pending_masks(tmp_path) == 3
    assert pm.build_privacy_masks(tmp_path)["built"] == 3
    assert predictor.encoded == [1, 2, 3, 4, 5, 6]
    assert predictor.prompts == [pm.PERSON_PROMPTS, pm.SCREEN_PROMPTS, pm.PLATE_PROMPTS, pm.WINDOW_PROMPTS]
    assert len(predictor.calls) == 24
    calls = predictor.calls.copy()
    cached = [pm.mask_for_image(tmp_path, path) for path in sorted(root.iterdir())]
    assert pm.pending_masks(tmp_path) == 0
    monkeypatch.setattr(pm, "_cached_pass", lambda *args: nullcontext())
    predictor.calls.clear()
    assert pm.build_privacy_masks(tmp_path, force=True)["built"] == 3
    assert predictor.calls == calls
    for path, expected in zip(sorted(root.iterdir()), cached):
        assert set(np.unique(expected)) == {0, 1, 2, 3}
        np.testing.assert_array_equal(pm.mask_for_image(tmp_path, path), expected)


def test_failed_image_releases_features(tmp_path, photos):
    _, predictor = photos
    predictor.fail = True
    result = pm.build_privacy_masks(tmp_path)
    assert result["missing"] == ["a.png"]
    assert predictor.encoded == [1, 2, 3, 4, 5, 6]
    assert "get_im_features" not in vars(predictor)
    assert predictor.args.conf == 0.4
    assert pm.pending_masks(tmp_path) == 1


@pytest.mark.parametrize("check_first", ["pending", "build"])
def test_new_timestamp_is_verified_and_saved_once(tmp_path, photos, monkeypatch, check_first):
    root, _ = photos
    assert pm.build_privacy_masks(tmp_path)["built"] == 3
    path = root / "a.png"
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    reads = []
    digest = pm._content_hash
    monkeypatch.setattr(pm, "_content_hash", lambda path, stat: reads.append(path) or digest(path, stat))
    monkeypatch.setattr(pm, "_make_labeler", lambda *_: pytest.fail("unexpected model load"))
    if check_first == "pending":
        assert pm.pending_masks(tmp_path) == 0
    else:
        assert pm.build_privacy_masks(tmp_path)["reused"] == 3
    entry = pm._load_index(tmp_path)["masks"][pm._view_key(path.name)]
    assert entry["mtime_ns"] == path.stat().st_mtime_ns
    assert pm.pending_masks(tmp_path) == 0
    assert pm.build_privacy_masks(tmp_path)["reused"] == 3
    assert reads == [path]


def test_pending_with_unwritable_index_and_changed_content(tmp_path, photos, monkeypatch):
    root, _ = photos
    assert pm.build_privacy_masks(tmp_path)["built"] == 3
    index = pm._load_index(tmp_path)
    for entry in index["masks"].values():
        entry["mtime_ns"] -= 1
    index["masks"][pm._view_key("c.png")]["prompt_version"] = "old"
    pm._save_index(tmp_path, index)
    changed = root / "b.png"
    data = changed.read_bytes()
    changed.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))

    def read_only(*args):
        raise PermissionError("read-only index")

    monkeypatch.setattr(pm, "_save_index", read_only)
    assert pm.pending_masks(tmp_path) == 2
    assert pm.pending_masks(tmp_path, ["b.png"]) == 1


@pytest.mark.parametrize("absolute_first", [True, False])
def test_one_entry_for_both_names(tmp_path, photos, absolute_first):
    root, predictor = photos
    names = [root / "a.png", "a.png"]
    if not absolute_first:
        names.reverse()
    assert pm.pending_masks(tmp_path, names) == 1
    assert pm.build_privacy_masks(tmp_path, names)["built"] == 1
    assert pm.pending_masks(tmp_path, names[1:]) == 0
    assert pm.build_privacy_masks(tmp_path, names[1:])["reused"] == 1
    assert predictor.encoded == [1, 2]
    assert pm.build_privacy_masks(tmp_path, names[1:], force=True)["built"] == 1
    assert len(pm._load_index(tmp_path)["masks"]) == 1


def test_cli_alignment_and_reuse(tmp_path, photos, capsys):
    _, predictor = photos
    listing = tmp_path / "products" / "image_list.txt"
    listing.parent.mkdir()
    listing.write_text("b.png\n\nmissing.png\na.png\nb.png\n", encoding="utf-8")
    args = ["--project", str(tmp_path)]
    assert pm.pending_masks(tmp_path) == 2
    assert pm.main(args) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[:-2] == ["[masks] 0/2", "[masks] 1/2", "[masks] 2/2"]
    assert lines[-2] == "[masks] Source photos not found: 1"
    assert lines[-1].startswith("[masks] done: built=2 reused=0 missing=1 seconds=")
    assert predictor.encoded == [3, 4, 1, 2]
    assert pm.pending_masks(tmp_path) == 0
    assert pm.main(args) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[:-1] == ["[masks] 0/0", "[masks] Source photos not found: 1"]
    assert lines[-1].startswith("[masks] done: built=0 reused=2 missing=1 seconds=")
    listing.write_text("", encoding="utf-8")
    assert pm.pending_masks(tmp_path) == 0


def test_cli_gpu_unavailable(tmp_path, photos, capsys, monkeypatch):
    monkeypatch.setattr(pm, "gpu_free_gb", lambda: 0)
    assert pm.main(["--project", str(tmp_path)]) == 1
    output = capsys.readouterr().out
    assert output.startswith("[masks] 0/3\n")
    assert "not enough free GPU memory" in output
    assert "[masks] done: built=0 reused=0 missing=3 seconds=" in output


@pytest.mark.parametrize("listed", [True, False])
@pytest.mark.parametrize("folder, names", [
    ("cubemap", ["front/a.png", "right/a.png"]),
    ("images", ["a.png", "b.png"]),
])
def test_alignment_prefers_originals(tmp_path, predictor, monkeypatch, folder, names, listed):
    originals = tmp_path / "inputs" / folder
    dense = tmp_path / "products" / "dense" / "images"
    for root, value in ((originals, 7), (dense, 1)):
        for name in names:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(path), np.full((16, 32, 3), value, np.uint8))
    if listed:
        (tmp_path / "products" / "image_list.txt").write_text("\n".join(names), encoding="utf-8")

    layout = pm._layout(tmp_path)
    assert list(pm._photo_sources(tmp_path, layout, None)) == [(name, originals / name) for name in names]
    assert list(pm._photo_sources(tmp_path, layout, names)) == [(name, dense / name) for name in names]
    assert pm.pending_masks(tmp_path) == len(names)
    assert pm.build_privacy_masks(tmp_path)["built"] == len(names)
    assert predictor.encoded == [7, 7] * len(names)
    assert pm.pending_masks(tmp_path) == 0

    is_dir = Path.is_dir
    monkeypatch.setattr(Path, "is_dir", lambda path: path != dense and is_dir(path))
    assert dense not in pm._layout(tmp_path).image_roots
    assert pm.pending_masks(tmp_path) == 0
    assert pm.build_privacy_masks(tmp_path)["reused"] == len(names)


def test_alignment_falls_back_to_dense_copy(tmp_path, photos):
    dense, _ = photos
    assert list(pm._photo_sources(tmp_path, pm._layout(tmp_path), None)) == [
        (path.name, path) for path in sorted(dense.iterdir())
    ]


def test_resume_after_interruption(tmp_path, photos, capsys):
    _, predictor = photos

    def stop(done, total, built):
        if done == 1:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        pm.ensure_privacy_masks(tmp_path, heartbeat=stop)
    assert pm.pending_masks(tmp_path) == 2
    assert pm.main(["--project", str(tmp_path)]) == 0
    assert predictor.encoded == [1, 2, 3, 4, 5, 6]
    assert "built=2 reused=1 missing=0" in capsys.readouterr().out
