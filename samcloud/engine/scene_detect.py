# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Does a photo capture show the inside of a building, the outside, or both?

The capture setting "Automatic" asks this module once, before the camera model is built.  Every sampled picture is
judged by where its CAMERA stands, not by what it sees: sky counts only outside of windows and glazed doors, a ceiling
only without open sky at eye level (a shelter has a roof and open sides).  Unclear pictures follow their neighbours in
the recording.  "Both" needs a longer stay on each side.

``reports/scene_detection.json`` keeps the decision with its reasons; ``products/camera_scenes.json`` the side of every
picture (cameras between two samples follow the nearer one)."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np

CHOICES = ("auto", "indoor", "outdoor", "both")  # project setting classification.scene, "auto" is the default
REPORT = "scene_detection.json"
CAMERAS = "camera_scenes.json"
RULES_VERSION = 3  # raise when the same pictures can be decided differently: automatic decisions are then made again
SAMPLES = 60  # pictures (or panoramas) looked at
FACES = ("up", "front", "right", "back", "left")
MIN_STAY = 5  # pictures in a row (samples); a shorter stay is a doorway, a shelter or a wrong single picture
MIN_SHARE = 0.04  # of the samples on the smaller side
CLEAR = 0.25  # |score| from here on a picture speaks for itself
ROOM_AROUND = 0.05  # mean share of ceiling in the pictures around; measured: rooms 0.07 to 0.26 (median), outside 0.01
OPEN_SIDES = 3  # of the four pictures around show sky outside; an open balcony door and a window make two
ROOM_SHARE = 0.2  # of a drone picture taken inside; measured: rooms 0.13 to 0.8, flights at most 0.01
ROOM_TO_OPEN = 1.5  # a room outweighs what is seen of the open (through a window)
_VIEW = 644  # px, the canvas of SAM3


def group_frames(names: Iterable[str]) -> dict[str, dict[str, str]]:
    """Frame key -> {view: image name}: the cube faces ``up/x.jpg``, ``front/x.jpg`` ... of a panorama are one frame."""
    frames: dict[str, dict[str, str]] = {}
    for name in sorted(names):
        parts = name.replace("\\", "/").split("/")
        face = next((part for part in parts[:-1] if part in (*FACES, "down")), None)
        if face is None:
            frames[name] = {"image": name}
        else:
            key = "/".join(part for part in parts if part != face)
            if face != "down":
                frames.setdefault(key, {})[face] = name
    return {key: frames[key] for key in sorted(frames)}


ROOM_PROMPTS = {"ceiling": "ceiling", "wall": "interior wall", "floor": ["indoor floor", "parquet floor"], "door": "interior door"}
OPEN_PROMPTS = {"sky": "sky", "roof": ["roof", "rooftop"], "ground": ["grass", "road", "ground"], "facade": ["building facade", "exterior wall"]}


class DroneEvidence:
    """Shares of rooms and of the open in a drone picture.  Seen from above a roof looks like a ceiling and the sky is out of
    the picture: only the parts of a room against the ground, roofs and facades tell a picture taken inside."""

    def __init__(self) -> None:
        from samcloud.engine.sam_labeler import HeadFusionLabeler

        prompts = {**ROOM_PROMPTS, **OPEN_PROMPTS}
        self.labeler = HeadFusionLabeler(list(prompts), prompts=list(prompts.values()))

    def __call__(self, image: np.ndarray) -> dict[str, float]:
        masks = self.labeler._score_tile(_small(image)).float().cpu().numpy() >= 0.5
        room, open_ = masks[:len(ROOM_PROMPTS)].any(axis=0), masks[len(ROOM_PROMPTS):].any(axis=0)
        return {"room": round(float((room & ~open_).mean()), 3), "open": round(float(open_.mean()), 3)}


def _small(image: np.ndarray) -> np.ndarray:
    import cv2

    height, width = image.shape[:2]
    scale = _VIEW / max(height, width)
    return cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)


class SceneEvidence:
    """Shares of open sky and ceiling in a picture, found by SAM3 (no extra model)."""

    def __init__(self) -> None:
        from samcloud.engine.sam_labeler import HeadFusionLabeler

        self.labeler = HeadFusionLabeler(["sky", "ceiling", "window"], prompts=[
            "sky", ["ceiling", "roof underside"], ["window", "glass door", "window frame"]])

    def __call__(self, image: np.ndarray) -> dict[str, float]:
        sky, ceiling, window = self.labeler._score_tile(_small(image)).float().cpu().numpy() >= 0.5
        return {"sky": round(float((sky & ~window).mean()), 3), "sky_in_window": round(float((sky & window).mean()), 3),
                "ceiling": round(float((ceiling & ~sky).mean()), 3), "window": round(float(window.mean()), 3)}


def _ramp(value: float, low: float, high: float) -> float:
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def frame_score(views: dict[str, dict[str, float]]) -> float:
    """-1 (the camera stands inside) .. 1 (outside); 0 when the picture says nothing."""
    level = [views[name] for name in FACES[1:] if name in views]
    if "up" in views and level:
        up = views["up"]
        around, room = (float(np.mean([view[name] for view in level])) for name in ("sky", "ceiling"))
        sides = sum(view["sky"] > 0.01 for view in level)
        if sides < min(2, len(level)) or room > max(ROOM_AROUND, around):
            # open sky reaches down into the pictures around it; a plain white ceiling (or one white wall) only looks like sky.
            # A room shows more of its ceiling around the camera than sky through open doors and windows
            return -_ramp(up["ceiling"] + (up["sky"] if room > ROOM_AROUND else 0.0), 0.1, 0.5)
        if sides < min(OPEN_SIDES, len(level)):  # a balcony, or a white ceiling between an open door and a window: the neighbours decide
            return -_ramp(up["ceiling"], 0.1, 0.5)
        open_sides = sum(view["sky"] > 0.05 for view in level) / len(level)
        outside = max(_ramp(up["sky"], 0.05, 0.4), _ramp(around, 0.03, 0.15) * _ramp(open_sides, 0.25, 0.75))
        inside = _ramp(up["ceiling"], 0.1, 0.5)
        return outside if outside >= 0.5 else outside - inside
    picture = next(iter(views.values()))
    return _ramp(picture["sky"], 0.02, 0.12) - _ramp(picture["ceiling"], 0.03, 0.15)


def drone_score(view: dict[str, float]) -> float:
    """As :func:`frame_score` for a picture of a GPS drone: outside unless the picture clearly shows a room."""
    return -1.0 if view.get("room", 0.0) >= max(ROOM_SHARE, ROOM_TO_OPEN * view.get("open", 1.0)) else 1.0


def _recordings(keys: Iterable[str]) -> np.ndarray:
    return np.asarray([re.sub(r"\d+", "#", key) for key in keys])


def _sides(scores: dict[str, float], stay: int = MIN_STAY) -> np.ndarray:
    """-1 / 1 per sample: unclear pictures follow the nearest clear one, first of their own recording (same name but for the
    numbers), stays shorter than ``stay`` their surroundings."""
    values = np.asarray(list(scores.values()), dtype=float)
    recording = _recordings(scores)
    clear = np.flatnonzero(np.abs(values) >= CLEAR)
    if not len(clear):
        return np.zeros(len(values), dtype=int)
    away = np.abs(np.arange(len(values))[:, None] - clear[None, :]) + len(values) * (recording[:, None] != recording[clear][None, :])
    nearest = clear[away.argmin(axis=1)]
    sides = np.sign(values[nearest]).astype(int)
    while True:
        starts = np.append(0, np.flatnonzero(np.diff(sides)) + 1)
        lengths = np.diff(np.append(starts, len(sides)))
        short = int(lengths.argmin())
        if len(starts) == 1 or lengths[short] >= stay:
            return sides
        sides[starts[short]:starts[short] + lengths[short]] *= -1


def decide(samples: dict[str, dict[str, dict[str, float]]], fallback: str = "indoor", wanted: str = "auto") -> dict[str, Any]:
    """The scene of a capture from its samples (frame key -> view -> evidence, in the order of the recording).

    ``wanted`` "both": the user knows that both sides were captured, so when the usual rule finds only one, even a single
    clear picture is a stay."""
    scores = {key: drone_score(next(iter(views.values()))) if fallback == "outdoor" and "up" not in views else frame_score(views)
              for key, views in samples.items()}
    sides = _sides(scores)
    enough = max(MIN_STAY, MIN_SHARE * len(sides))
    if wanted == "both" and min((sides < 0).sum(), (sides > 0).sum()) < enough:
        sides, enough = _sides(scores, 1), 1
    inside, outside = int((sides < 0).sum()), int((sides > 0).sum())
    clear = sum(abs(score) >= CLEAR for score in scores.values())
    if not clear:
        scene, reason = fallback, "unclear"
    elif inside >= enough and outside >= enough:
        scene, reason = "both", "both"
    else:
        scene = "indoor" if inside > outside else "outdoor"
        windows = [view.get("sky_in_window", 0.0) for views in samples.values() for view in views.values()]
        reason = "window_view" if scene == "indoor" and max(windows, default=0.0) > 0.02 else scene
    return {"scene": scene, "reason": reason, "samples": len(sides), "inside": inside, "outside": outside, "clear": clear,
            "sides": dict(zip(scores, ("outdoor" if side > 0 else "indoor" for side in sides))) if scene == "both" else {}}


def camera_sides(frames: dict[str, dict[str, str]], sides: dict[str, str]) -> dict[str, str]:
    """Side of every image name; frames between two samples follow the nearer one, first of their own recording."""
    keys = list(frames)
    known = [index for index, key in enumerate(keys) if key in sides]
    if not known:
        return {}
    recording, known = _recordings(keys), np.asarray(known)
    nearest = (np.abs(np.arange(len(keys))[:, None] - known[None, :])
               + len(keys) * (recording[:, None] != recording[known][None, :])).argmin(axis=1)
    return {name: sides[keys[known[nearest[index]]]] for index, key in enumerate(keys) for name in _all_faces(frames[key])}


def _all_faces(views: dict[str, str]) -> list[str]:
    names = [name.replace("\\", "/") for name in views.values()]
    first, name = next(iter(views)), names[0]
    return names if first == "image" else [*names, "/".join("down" if part == first else part for part in name.split("/"))]


def detect(images: Path, names: Iterable[str], evidence: Any = None, fallback: str = "indoor",
           wanted: str = "auto") -> tuple[dict[str, Any], dict[str, str]]:
    """Look at the pictures of a capture: (report, side of every picture when it shows both)."""
    frames = group_frames(names)
    keys = list(frames)
    chosen = [keys[index] for index in sorted(set(np.linspace(0, len(keys) - 1, min(SAMPLES, len(keys))).round().astype(int).tolist()))] if keys else []
    panoramas = any("up" in frames[key] for key in chosen)
    evidence = evidence or (DroneEvidence() if fallback == "outdoor" and not panoramas else SceneEvidence())
    samples: dict[str, dict[str, dict[str, float]]] = {}
    for key in chosen:
        views = {view: evidence(image) for view, name in frames[key].items() if (image := _read_image(Path(images) / name)) is not None}
        if views:
            samples[key] = views
    result = decide(samples, fallback, wanted)
    return result, camera_sides(frames, result.pop("sides"))


def _read_image(path: Path) -> np.ndarray | None:
    import cv2

    try:  # imread cannot open paths with umlauts on Windows
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except OSError:
        return None
    return None if image is None else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def read_report(project: Path | str) -> dict[str, Any]:
    try:
        data = json.loads((Path(project) / "reports" / REPORT).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def read_camera_sides(project: Path | str) -> dict[str, str]:
    try:
        return json.loads((Path(project) / "products" / CAMERAS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def resolve_scene(project: Path, choice: str, images: Path | None, names: Iterable[str], fallback: str = "indoor", evidence: Any = None) -> str:
    """indoor | outdoor | both for the setting ``choice``; writes the report.  The user's choice of inside or outside wins.

    Without pictures to look at (``images`` None: a later step of the same project) the stored decision stays; the
    classification asks for the pictures again when :func:`is_current` says so."""
    project = Path(project)
    if choice in ("indoor", "outdoor"):
        _write_json(project / "reports" / REPORT, {"choice": choice, "scene": choice, "reason": "chosen"})
        return choice
    stored = read_report(project)
    if images is None and "samples" in stored:
        return str(stored["scene"])
    if images is None:
        return fallback
    report, sides = detect(images, names, evidence, fallback, choice)
    if choice == "both" and report["scene"] != "both":  # the pictures show only one side: there is nothing to combine
        report["reason"] = f"only_{report['scene']}" if report["reason"] != "unclear" else "unclear"
    _write_json(project / "products" / CAMERAS, sides)
    _write_json(project / "reports" / REPORT, {"choice": choice, "rules": RULES_VERSION, **report})
    return str(report["scene"])


def is_current(project: Path | str) -> bool:
    """Is there a decision from the pictures, made with the present rules?"""
    report = read_report(project)
    return "samples" in report and report.get("rules") == RULES_VERSION


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Decide whether a capture shows inside, outside or both")
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--choice", choices=("auto", "both"), default="auto")
    parser.add_argument("--fallback", choices=("indoor", "outdoor"), default="indoor", help="when no picture tells")
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--image-list", required=True, type=Path, help="one image name per line, relative to --images")
    args = parser.parse_args(argv)
    names = args.image_list.read_text(encoding="utf-8").splitlines()
    print(resolve_scene(args.project, args.choice, args.images, [name for name in names if name], args.fallback))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
