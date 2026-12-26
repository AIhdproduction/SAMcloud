# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Does a photo capture show the inside of a building, the outside, or both?

The capture setting "Automatic" asks this module once, before the camera model is built.  Every sampled picture is
judged by where its CAMERA stands, not by what it sees: sky, trees, land and facades count only outside of windows and
glazed doors, and against the walls, floors and furniture of a room.  A roof with the sky beside it is no room: a covered
terrace, an arcade and a carport have one.  Without any sky a ceiling or the parts of a room are enough.  Unclear pictures
follow their neighbours in the recording; when nothing is clear the capture counts as inside, because rooms classified as
terrain and facades are the worse mistake.

"Both" needs a longer stay on each side.  A visit to the balcony or terrace belongs to the flat: a stay outside counts
when its pictures show the garden, the street or fronts without a railing or terrace floor around the camera, or when it
is a large part of the recording.  A GPS drone flies outside; only the user's own
choice "both" looks for rooms in its pictures.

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
RULES_VERSION = 5  # raise when the same pictures can be decided differently: automatic decisions are then made again
SAMPLES = 60  # pictures (or panoramas) looked at
FACES = ("up", "front", "right", "back", "left")
MIN_STAY = 5  # pictures in a row (samples); a shorter stay is a doorway, a shelter or a wrong single picture
MIN_SHARE = 0.04  # of the samples on the smaller side
CLEAR = 0.25  # |score| from here on a picture speaks for itself
OUTSIDE_SHARE = 1 / 3  # of the samples: so much outside is no visit to the balcony any more
CEILING_SEEN = 0.03  # share of a picture; a room has a ceiling, a wall of boards or a garden sofa has none
CEILING_CLOSED = 0.2  # of the pictures around, without sky: a room, whatever its walls and floor were taken for
SKY_SEEN = 0.03  # mean share around; measured: rooms 0.00, a covered terrace and an arcade 0.06, open places 0.06 to 0.40
OPEN_SIDE = 0.05  # share of trees, land or fronts, beside the sky, that makes one side of the camera open
SEEN = 0.1  # mean share of the pictures around that shows a room, or the open
TERRACE = 0.03  # mean share of railing and terrace floor around; measured: balcony 0.08, terraces 0.05 and 0.31, gardens and streets up to 0.01, a forecourt of stone slabs 0.14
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
    """What tells a room from the open in a picture, found by SAM3 (no extra model), as shares of the picture."""

    PROMPTS = {"sky": "sky", "ceiling": ["ceiling", "roof underside"], "window": ["window", "glass door", "window frame"],
               "wall": "interior wall", "floor": ["indoor floor", "parquet floor"], "furniture": ["cabinet", "bed", "sofa", "desk"],
               "trees": ["tree", "bush"], "land": ["grass", "road"], "facade": "building facade",
               "railing": "balcony railing", "terrace": ["balcony floor", "patio floor"]}

    def __init__(self) -> None:
        from samcloud.engine.sam_labeler import HeadFusionLabeler

        self.labeler = HeadFusionLabeler(list(self.PROMPTS), prompts=list(self.PROMPTS.values()))

    def __call__(self, image: np.ndarray) -> dict[str, float]:
        return view_shares(dict(zip(self.PROMPTS, self.labeler._score_tile(_small(image)).float().cpu().numpy() >= 0.5)))


def view_shares(found: dict[str, np.ndarray]) -> dict[str, float]:
    """The evidence of one picture from the masks of :class:`SceneEvidence`; what is both room and open tells nothing."""
    sky, window = found["sky"], found["window"]
    room = found["wall"] | found["floor"] | found["furniture"]
    open_ = found["trees"] | found["land"] | found["facade"]
    shares = {"sky": sky & ~window, "sky_in_window": sky & window, "ceiling": found["ceiling"] & ~sky, "window": window,
              "room": room & ~open_ & ~sky, "open": open_ & ~room & ~window & ~sky,
              "land": found["land"] & ~(found["trees"] | found["facade"] | room | window | sky), "terrace": (found["railing"] | found["terrace"]) & ~window}
    return {name: round(float(mask.mean()), 3) for name, mask in shares.items()}


def _around(views: dict[str, dict[str, float]], *names: str) -> float:
    """Mean share in the pictures around the camera: above it a roof looks like a ceiling and a white ceiling like the sky."""
    around = [views[face] for face in FACES[1:] if face in views] or list(views.values())
    return float(np.mean([sum(view.get(name, 0.0) for name in names) for view in around]))


def frame_score(views: dict[str, dict[str, float]]) -> float:
    """-1 (the camera stands inside) .. 1 (outside); 0 when the picture says nothing, or both."""
    room, open_, sky, ceiling = (_around(views, name) for name in ("room", "open", "sky", "ceiling"))
    if sky < SKY_SEEN:
        if ceiling >= CEILING_SEEN:
            open_ -= _around(views, "land")  # the floor of a garage is taken for a road
        if ceiling >= CEILING_CLOSED or room >= SEEN and (ceiling >= CEILING_SEEN or room > open_):
            return -1.0
    else:
        terrace = _around(views, "terrace")  # its floor and its furniture are taken for those of a room
        room, open_ = max(0.0, room - terrace), open_ + sky + terrace
        sides = [views[face] for face in FACES[1:] if face in views]
        if sum(view.get("sky", 0.0) >= SKY_SEEN and view.get("open", 0.0) >= OPEN_SIDE for view in sides) >= 3:  # no room is open all around
            glass_roof = views.get("up", {}).get("sky", 0.0) >= SEEN and ceiling >= CEILING_SEEN and room >= SEEN
            return 0.0 if glass_roof else 1.0
    seen = SEEN if sky < SKY_SEEN or room >= SKY_SEEN else SKY_SEEN  # the sky under a roof, and nothing of a room
    return (open_ - room) / (open_ + room) if max(room, open_) >= seen else 0.0


def _in_a_room(views: dict[str, dict[str, float]]) -> bool:
    """Has this inside picture a ceiling, or at least no sky?  A courtyard paved like a floor has neither."""
    return _around(views, "sky") < SKY_SEEN or max(view.get("ceiling", 0.0) for view in views.values()) >= CEILING_SEEN


def _walked(samples: list[dict[str, dict[str, float]]], sides: np.ndarray) -> int:
    """Outside samples without the visits to a balcony or terrace: the stays that mostly show land, trees or fronts instead."""
    count = 0
    for stay in np.split(np.arange(len(sides)), np.flatnonzero(np.diff(sides)) + 1):
        if len(stay) and sides[stay[0]] > 0:
            terrace = np.array([_around(samples[index], "terrace") >= TERRACE for index in stay])
            ground = ~terrace & np.array([_around(samples[index], "open") >= SEEN / 2 for index in stay])
            count += len(stay) if ground.sum() > terrace.sum() else 0
    return count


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
    clear picture is a stay.  ``fallback`` "outdoor": a GPS drone, whose pictures are only asked for the user's "both"."""
    if fallback == "outdoor" and wanted == "auto":
        return {"scene": "outdoor", "reason": "drone", "samples": 0, "inside": 0, "outside": 0, "clear": 0, "sides": {}}
    scores = {key: drone_score(next(iter(views.values()))) if fallback == "outdoor" and "up" not in views else frame_score(views)
              for key, views in samples.items()}
    sides = _sides(scores)
    enough = max(MIN_STAY, MIN_SHARE * len(sides))
    if wanted == "both" and min((sides < 0).sum(), (sides > 0).sum()) < enough:
        sides, enough = _sides(scores, 1), 1
    inside, outside = int((sides < 0).sum()), int((sides > 0).sum())
    clear = sum(abs(score) >= CLEAR for score in scores.values())
    rooms = sum(side < 0 and _in_a_room(views) for side, views in zip(sides, samples.values()))
    seen_rooms = fallback == "outdoor" or wanted == "both" or rooms >= min(enough, inside / 2)  # one ceiling among many pictures is a mistake
    if not clear:
        scene, reason = fallback, "unclear"
    elif not seen_rooms and inside >= outside:
        scene, reason = "outdoor", "no_ceiling"
    elif inside < enough or outside < enough or not seen_rooms:
        scene = "indoor" if inside > outside else "outdoor"
        windows = [view.get("sky_in_window", 0.0) for views in samples.values() for view in views.values()]
        reason = "window_view" if scene == "indoor" and max(windows, default=0.0) > 0.02 else scene
    elif wanted == "auto" and _walked(list(samples.values()), sides) < enough and outside < OUTSIDE_SHARE * len(sides):
        scene, reason = "indoor", "balcony"
    else:
        scene, reason = "both", "both"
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
    if fallback == "outdoor" and wanted == "auto":
        result = decide({}, fallback, wanted)
        return result, result.pop("sides")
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
    if images is None and not (fallback == "outdoor" and choice == "auto"):  # a drone flies outside: nothing to look at
        return str(stored["scene"]) if "samples" in stored else fallback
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
