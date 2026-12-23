# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""``probe_object``: the TRELLIS shape probe of one furniture item for the AI review (see the package doc).

Result (JSON-able dict, cached per item under ``products/bim/furniture_helper/<level>/<item>/result.json``)::

    {"available": true, "id": "F012", "label": "table", "points": 5531,
     "views": [{"frame", "elevation_deg", "azimuth_deg", "distance_m", "mask_source", "person_on_object"}],
     "trellis": {"meshes": 3, "licence": {...proof...}}, "fit": {"rmse_m", "p90_m", "observed_share", "orientation"},
     "params_trellis": {...}, "params_points": {...}, "model_deviation": {"rmse_m", "p90_m", "size_model_m", ...},
     "suggestion": {"op": "set_furniture_structure", "params": {...}} | None, "images": [paths]}

or ``{"available": false, "reason": ...}``.  Images for the AI are rendered from photos pixelated
with the project's privacy masks; a view with a photo without a valid mask is not used.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

LOGGER = logging.getLogger(__name__)

MIN_POINTS = 80
MAX_VIEWS = 3
MIN_GPU_FREE_GB = 20.0
OPERATOR_SHARE = 0.15  # person pixels on the object: the camera operator stands in front -> view not used
CACHE_VERSION = 1
FURNITURE_CLASSES = (17, 18, 19)
TABLE_WORDS = ("table", "desk", "counter", "worktop")
CHAIR_WORDS = ("chair", "stool", "armchair")
SHELF_WORDS = ("shelf", "bookcase", "rack")
CABINET_WORDS = ("cabinet", "sideboard", "tv stand", "chest", "wardrobe", "nightstand", "lowboard", "dresser")


def _r(value: float, digits: int = 3) -> float:
    return round(float(value), digits)


def _role(label: str) -> str:
    text = str(label or "").lower()
    for role, words in (("chair", CHAIR_WORDS), ("table", TABLE_WORDS), ("shelf", SHELF_WORDS), ("cabinet", CABINET_WORDS)):
        if any(word in text for word in words):
            return role
    return ""


def cache_dir(project: Path | str, level_id: str, element_id: str) -> Path:
    return Path(project) / "products" / "bim" / "furniture_helper" / str(level_id) / str(element_id)


def _gpu_ready(min_free_gb: float) -> tuple[bool, str]:
    from samcloud.core.gpu_memory import gpu_usable

    return gpu_usable(min_free_gb)


def _item(plan: Any, element_id: str) -> Any:
    for item in getattr(plan, "furniture", None) or []:
        if str(item.id) == str(element_id):
            return item
    return None


def _object_points(cloud: Any, plan: Any, item: Any) -> np.ndarray:
    import shapely
    from shapely.geometry import Polygon

    if item.instance_id:
        idx = np.flatnonzero(cloud.instance == int(item.instance_id))
        if len(idx) >= MIN_POINTS:
            return idx
    upm = float(plan.units_per_metre or 1.0)
    polygon = Polygon(np.asarray(item.footprint, float) / upm).buffer(0.02)
    minx, miny, maxx, maxy = polygon.bounds
    candidates = cloud.select({"x": [minx, maxx], "y": [miny, maxy], "z": [0.02, 2.6]}, classes=FURNITURE_CLASSES)
    if not len(candidates):
        return candidates
    xy = cloud.xy_m(candidates)
    return candidates[shapely.contains_xy(polygon, xy[:, 0], xy[:, 1])]


def _key(item: Any, count: int) -> str:
    from samcloud.assistant.visual.privacy_masks import PRIVACY_VERSION

    payload = json.dumps({"v": CACHE_VERSION, "privacy": PRIVACY_VERSION, "id": item.id, "instance": item.instance_id, "points": count,
                          "footprint": item.footprint, "z": [item.z_min, item.z_max]}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _to_local(plan: Any, metres: np.ndarray) -> np.ndarray:
    upm = float(plan.units_per_metre or 1.0)
    return np.column_stack((metres[:, 0] * upm, metres[:, 1] * upm, metres[:, 2] * upm + float(plan.floor_z)))


def _model_occluders(plan: Any, item: Any, observed: np.ndarray, reach_m: float = 7.0) -> np.ndarray:
    """Surface samples (plan metres) of the other furniture bodies and the walls near the object."""
    from samcloud.bim.deviation_qa import model_samples, wall_bodies

    centre = observed[:, :2].mean(axis=0)
    out = []
    for other in getattr(plan, "furniture", None) or []:
        if other is item:
            continue
        samples, _ = model_samples(other, plan)
        if len(samples) and np.min(np.linalg.norm(samples[:, :2] - centre, axis=1)) < reach_m:
            out.append(samples[:: max(1, len(samples) // 3000)])
    storey = (float(plan.ceiling_z) - float(plan.floor_z)) / float(plan.units_per_metre or 1.0) if plan.ceiling_z else 2.5
    for _wall_id, body in wall_bodies(plan):
        from shapely.geometry import Point

        clipped = body.intersection(Point(float(centre[0]), float(centre[1])).buffer(reach_m))
        for part in getattr(clipped, "geoms", [clipped]):
            if part.is_empty or part.geom_type != "Polygon":
                continue
            ring = np.asarray(part.exterior.coords)
            edge = []
            for a, b in zip(ring[:-1], ring[1:]):
                steps = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.05)))
                edge.append(a + (b - a) * np.linspace(0.0, 1.0, steps, endpoint=False)[:, None])
            if edge:
                edge_xy = np.concatenate(edge)
                heights = np.arange(0.05, storey, 0.05)
                out.append(np.column_stack((np.repeat(edge_xy, len(heights), axis=0), np.tile(heights, len(edge_xy)))))
    return np.concatenate(out) if out else np.empty((0, 3))


def _suggestion(role: str, params: dict[str, Any], current_top_m: float | None) -> dict[str, Any] | None:
    """A ``set_furniture_structure`` proposal from the derived parameters (the agent decides)."""
    if not params or params.get("error"):
        return None
    if role == "table" and params.get("leg_count"):
        count = int(params["leg_count"])
        return {"op": "set_furniture_structure", "params": {
            "structure": "table", "top_thickness_m": max(0.015, min(0.12, params.get("top_thickness_m") or 0.03)),
            "leg_count": 4 if count >= 4 else (1 if count == 1 else 2),
            "leg_size_m": max(0.02, min(0.25, params.get("leg_thickness_m") or 0.05))}}
    if role == "chair" and params.get("seat_height_m"):
        out = {"structure": "chair", "seat_height_m": params["seat_height_m"],
               "leg_count": 1 if params.get("leg_count") == 1 else 4,
               "leg_size_m": max(0.015, min(0.12, params.get("leg_thickness_m") or 0.03))}
        if params.get("back_side"):
            out["back_side"] = params["back_side"]
            out["back_thickness_m"] = max(0.02, min(0.2, params.get("back_thickness_m") or 0.04))
        return {"op": "set_furniture_structure", "params": out}
    if role == "shelf" and params.get("board_heights_m"):
        return {"op": "set_furniture_structure", "params": {"structure": "shelf", "board_heights_m": params["board_heights_m"][:12]}}
    return None


def _overlay(private_image: np.ndarray, mask: np.ndarray, fitted_uv: np.ndarray | None,
             model_uv: np.ndarray | None) -> bytes:
    import cv2

    canvas = private_image.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contours, -1, (0, 220, 0), 2)
    for uv, colour in ((model_uv, (255, 200, 0)), (fitted_uv, (255, 0, 255))):
        if uv is None:
            continue
        for u, v in np.asarray(uv, float)[::3].astype(int):
            if 0 <= u < canvas.shape[1] and 0 <= v < canvas.shape[0]:
                cv2.circle(canvas, (int(u), int(v)), 1, colour, -1)
    ok, data = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return data.tobytes() if ok else b""


def _top_view(observed: np.ndarray, model: np.ndarray, fitted: np.ndarray | None, size: int = 480) -> bytes:
    import cv2

    stacks = [observed, model] + ([fitted] if fitted is not None else [])
    allxy = np.concatenate([s[:, :2] for s in stacks if len(s)])
    lo, hi = allxy.min(axis=0) - 0.1, allxy.max(axis=0) + 0.1
    scale = (size - 20) / max(float((hi - lo).max()), 1e-6)
    canvas = np.full((size, size, 3), 255, np.uint8)

    def draw(points: np.ndarray, colour: tuple[int, int, int]) -> None:
        for x, y in points[:, :2][:: max(1, len(points) // 6000)]:
            u, v = int(10 + (x - lo[0]) * scale), int(size - 10 - (y - lo[1]) * scale)
            cv2.circle(canvas, (u, v), 1, colour, -1)

    draw(observed, (120, 120, 120))
    draw(model, (255, 200, 0))
    if fitted is not None:
        draw(fitted, (255, 0, 255))
    cv2.putText(canvas, "grey: scan  cyan: model  magenta: TRELLIS fit", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    ok, data = cv2.imencode(".png", canvas)
    return data.tobytes() if ok else b""


def probe_object(project: Path | str, plan: Any, element_id: str, *, level_id: str, force: bool = False,
                 run_trellis: bool = True, masker: Any = None, min_gpu_free_gb: float = MIN_GPU_FREE_GB,
                 trellis_runner: Callable[..., dict] | None = None, trellis_check: Callable[[], tuple[bool, str]] | None = None,
                 ) -> dict[str, Any]:
    """Probe one furniture item (see module doc); never raises."""
    try:
        return _probe(Path(project), plan, str(element_id), str(level_id), force, run_trellis, masker, min_gpu_free_gb,
                      trellis_runner, trellis_check)
    except Exception as error:  # noqa: BLE001 - the helper is optional evidence
        LOGGER.warning("furniture probe failed", exc_info=True)
        return {"available": False, "id": element_id, "reason": f"probe failed ({type(error).__name__}: {error})"}


def _probe(project: Path, plan: Any, element_id: str, level_id: str, force: bool, run_trellis: bool, masker: Any,
           min_gpu_free_gb: float, trellis_runner, trellis_check) -> dict[str, Any]:
    import cv2

    from samcloud.assistant import photos
    from samcloud.assistant.pointcloud import ProjectCloud
    from samcloud.assistant.visual.privacy_masks import privacy_session
    from samcloud.bim.deviation_qa import model_samples
    from samcloud.bim.furniture_helper import masks as mask_lib
    from samcloud.core.gpu_memory import release_cuda_memory
    from samcloud.bim.furniture_helper import trellis as trellis_lib
    from samcloud.bim.furniture_helper.fit import fit_mesh, load_mesh
    from samcloud.bim.furniture_helper.params import structure_parameters, to_item_frame
    from samcloud.bim.furniture_helper.views import PrivateSource, candidate_views, group_frames, image_reader, render, visible_samples

    started = time.perf_counter()
    item = _item(plan, element_id)
    if item is None:
        return {"available": False, "id": element_id, "reason": "no furniture item with this id"}
    label = str(item.semantic_label or item.label or "furniture")
    role = _role(label)
    cloud = ProjectCloud.load(project, level_id, plan)
    idx = _object_points(cloud, plan, item)
    if len(idx) < MIN_POINTS:
        return {"available": False, "id": element_id, "reason": f"too few scan points ({len(idx)})"}
    folder = cache_dir(project, level_id, element_id)
    key = _key(item, len(idx))
    cached = folder / "result.json"
    if cached.is_file() and not force:
        try:
            data = json.loads(cached.read_text(encoding="utf-8"))
            # a result without a TRELLIS mesh is not reused when TRELLIS is asked for now (it may be free now)
            if data.get("cache_key") == key and ((data.get("trellis") or {}).get("ok") or not run_trellis):
                data["cached"] = True
                return data
        except (OSError, ValueError):
            pass
    observed = cloud.xyz_m(idx)
    model, _prisms = model_samples(item, plan)
    upm = float(plan.units_per_metre or 1.0)
    footprint = np.asarray(item.footprint, float) / upm
    from shapely.geometry import Polygon

    from samcloud.assistant.edits_review import _item_axes

    centre_xy, axis_w, _axis_d, _lw, _ld = _item_axes(Polygon(footprint))
    from scipy.spatial import cKDTree

    result: dict[str, Any] = {"available": True, "id": element_id, "label": label, "role": role, "points": int(len(idx)),
                              "cache_key": key, "trellis_mesh_in_ifc": False}
    distance, _ = cKDTree(model).query(observed) if len(model) else (np.zeros(0), None)
    if len(distance):
        result["model_deviation"] = {"rmse_m": _r(np.sqrt(np.mean(distance ** 2))), "p90_m": _r(np.percentile(distance, 90))}
    result["params_points"] = structure_parameters(to_item_frame(observed, centre_xy, axis_w), kind=role)
    result["params_model"] = structure_parameters(to_item_frame(model, centre_xy, axis_w), kind=role) if len(model) else {}
    # views
    camera_model = photos._model(project)
    if camera_model is None:
        result.update(available=False, reason="no camera model / source photos")
        return result
    rng = np.random.default_rng(0)
    pick = idx if len(idx) <= 3000 else rng.choice(idx, 3000, replace=False)
    samples = photos._to_camera_frame(camera_model, project, plan, cloud.xyz[pick])
    own = np.zeros(len(cloud), dtype=bool)
    own[idx] = True
    others = np.flatnonzero(~own)
    near = others[np.linalg.norm(cloud.xyz_m(others)[:, :2] - observed[:, :2].mean(axis=0), axis=1) < 7.0]
    near = near if len(near) <= 400_000 else rng.choice(near, 400_000, replace=False)
    occluders = photos._to_camera_frame(camera_model, project, plan, cloud.xyz[near])
    modelled = _model_occluders(plan, item, observed)  # white walls / glass tops have few points: the model hides too
    if len(modelled):
        occluders = np.concatenate([occluders, photos._to_camera_frame(camera_model, project, plan, _to_local(plan, modelled))])
    frames = group_frames(camera_model.views)
    candidates = candidate_views(frames, samples, occluders)
    if not candidates:
        result.update(available=False, reason="no photo shows the object from an oblique free view")
        return result
    if masker is None:
        ready, why = _gpu_ready(min_gpu_free_gb)
        if not ready:
            result.update(available=False, reason=f"GPU busy or missing ({why})")
            return result
        masker = mask_lib.SamMasker()
    read = image_reader(project)
    private_source = PrivateSource(project)
    folder.mkdir(parents=True, exist_ok=True)
    chosen, crops, withheld = [], [], 0
    is_screen = any(word in label.lower() for word in ("monitor", "television", "screen", "tv"))
    with privacy_session() as session:
        try:
            for view in candidates:
                image, valid = render(view.frame, view.camera, read)
                if valid.mean() < 0.5:
                    continue
                private = private_source.render(view.frame, view.camera)
                if private is None:
                    withheld += 1
                    continue
                private_image, raster = private
                uv = view.uv[view.visible]
                radius = max(2, int(0.012 * view.camera.width))
                points = mask_lib.point_mask(image.shape[:2], uv, radius)
                labels = masker(image, label)
                mask, info = mask_lib.object_mask(labels, points, raster, is_screen=is_screen)
                if info["person_on_object"] > OPERATOR_SHARE or not mask.any():
                    continue  # the camera operator stands in front of the object
                k = len(chosen)
                crop = mask_lib.rgba_crop(image, mask)
                crop_path = folder / f"crop{k}.png"
                cv2.imwrite(str(crop_path), cv2.cvtColor(crop, cv2.COLOR_RGBA2BGRA))
                crops.append(crop_path)
                view.image = private_image
                chosen.append((view, mask, info))
                if len(chosen) >= MAX_VIEWS:
                    break
        finally:
            if hasattr(masker, "release"):
                masker.release()
            session.labelers.clear()  # TRELLIS needs the GPU next, also inside the session of a review
            release_cuda_memory()
    result["views"] = [{"frame": v.frame.key, "elevation_deg": _r(v.elevation_deg, 1), "azimuth_deg": _r(v.azimuth_deg, 1),
                        "distance_m": _r(v.distance_m, 2), "mask_source": info["source"],
                        "person_on_object": info["person_on_object"], "sam_vs_points_iou": info.get("sam_vs_points_iou")}
                       for v, _m, info in chosen]
    if not chosen:
        result.update(available=False, reason="photo withheld: privacy mask missing" if withheld else "every free view shows a person in front of the object")
        return result
    # TRELLIS
    fitted = None
    if run_trellis:
        check = trellis_check or trellis_lib.available
        ok, why = check()
        if not ok:
            result["trellis"] = {"available": False, "reason": why}
        else:
            runner = trellis_runner or trellis_lib.run_shapes
            run = runner(crops, folder / "meshes")
            result["trellis"] = {"available": True, "ok": bool(run.get("ok")), "reason": run.get("reason"),
                                 "meshes": len(run.get("meshes") or []), "licence": run.get("licence")}
            best = None
            for mesh_path in run.get("meshes") or []:
                try:
                    fit = fit_mesh(load_mesh(mesh_path), observed, standing=float(observed[:, 2].min()) < 0.15 or role != "")
                except Exception as error:  # noqa: BLE001 - one bad mesh never stops the probe
                    LOGGER.info("fit of %s failed: %s", mesh_path, error)
                    continue
                if best is None or fit.trimmed_rmse_m < best[0].trimmed_rmse_m:
                    best = (fit, mesh_path)
            if best is not None:
                fit, mesh_path = best
                fitted_mesh = __import__("trimesh").Trimesh(fit.vertices, fit.faces, process=False)
                fitted = np.asarray(fitted_mesh.sample(20000))
                result["fit"] = {"mesh": Path(mesh_path).name, "orientation": fit.orientation, "rmse_m": _r(fit.rmse_m),
                                 "trimmed_rmse_m": _r(fit.trimmed_rmse_m), "p90_m": _r(fit.p90_m),
                                 "observed_share": _r(fit.observed_share, 2)}
                result["params_trellis"] = structure_parameters(to_item_frame(fitted, centre_xy, axis_w), kind=role)
                np.save(folder / "fitted_samples.npy", fitted.astype(np.float32))
    source = dict(result.get("params_trellis") or result.get("params_points") or {})
    measured = (result.get("params_points") or {}).get("leg_thickness_m")
    if source and measured and source.get("leg_thickness_m"):
        # the generated mesh is coarse (voxels): measured thin legs stay thin
        source["leg_thickness_m"] = min(float(source["leg_thickness_m"]), float(measured))
    result["suggestion"] = _suggestion(role, source, None)
    if result.get("params_trellis"):
        result["suggestion_source"] = "trellis"
    elif result["suggestion"]:
        result["suggestion_source"] = "points"
    # images for the agent (privacy-pixelated) + top view
    from samcloud.tools.class_audit.cameras import project_np

    images = []
    fitted_cam = photos._to_camera_frame(camera_model, project, plan, _to_local(plan, fitted)) if fitted is not None else None
    model_cam = photos._to_camera_frame(camera_model, project, plan, _to_local(plan, model[:: max(1, len(model) // 4000)])) if len(model) else None
    for k, (view, mask, _info) in enumerate(chosen):
        fuv = None
        if fitted_cam is not None:
            visible, uv = visible_samples(view.camera, fitted_cam[::4], np.empty((0, 3)))
            fuv = uv[visible]
        muv = None
        if model_cam is not None:
            u, v, z = project_np(view.camera, model_cam)
            muv = np.column_stack((u, v))[z > 0.05]
        data = _overlay(view.image, mask, fuv, muv)
        path = folder / f"overlay{k}.jpg"
        path.write_bytes(data)
        images.append(str(path))
    top = _top_view(observed, model, fitted)
    (folder / "top.png").write_bytes(top)
    images.append(str(folder / "top.png"))
    result["images"] = images
    result["seconds"] = _r(time.perf_counter() - started, 1)
    cached.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return result
