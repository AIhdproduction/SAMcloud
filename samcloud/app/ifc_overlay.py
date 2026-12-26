# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""IFC overlay of the dense point cloud viewer: which IFC model fits the cloud, where it lies and its class list.

The IFC viewer GLB (``products/bim/<key>/model.glb``, written by :mod:`samcloud.bim.viewer_export`) holds the IFC
coordinates converted to glTF Y-up, minus ``origin_offset_yup``. The Potree cloud lives in the frame of
``classified.ply``. :func:`glb_to_cloud_matrix` composes the transform between the two, from what the IFC itself says
about its frame:

* indoor (``LOCAL``): property set ``SAMcloud_Frame`` on the IfcProject (``Origin``, ``Rotation``, ``ScaleFactor``,
  ``UnitsPerMetre``; local = ((cloud - origin) * scale) @ R.T, IFC metres = local / units per metre);
* outdoor (``LV95``): ``IfcMapConversion`` (IFC -> LV95/LN02) followed by the project georeference LV95 -> COLMAP ENU
  (:func:`samcloud.app.potree_viewer.local_to_viewer_matrix`);
* neither: the IFC is assumed to share the cloud frame (``frame`` = ``"identity"``).

Everything here reads files only (no browser); the page asks :data:`OVERLAY_ENDPOINT` the first time the IFC button
is switched on (lazy), the GLB itself comes from the existing ``/api/bim/<key>/model.glb`` route.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np

from samcloud.bim import ui_data

LOGGER = logging.getLogger(__name__)

OVERLAY_ENDPOINT = "/api/viewer/ifc-overlay"
# GLTFLoader that imports the same three.module.js as the Potree viewer script (one THREE instance for all meshes).
GLTF_LOADER_URL = "/assets-static/potree/libs/three.js/loaders/GLTFLoader.js"
_ROUTES_REGISTERED = False

# Overlay colours of the indoor categories (outdoor uses ui_data.OUTDOOR_COLORS, the shared outdoor style). Distinct,
# saturated enough to read over an RGB point cloud; the panel swatches show the same colours.
INDOOR_OVERLAY_COLORS: dict[str, str] = {
    "walls": "#f2c14e", "ceilings": "#9bb7d4", "ceiling_objects": "#c49be8", "floors": "#b08968", "doors": "#e07a5f",
    "windows": "#4cc9f0", "structure": "#8d99ae", "furniture": "#81b29a", "sanitary": "#5fa8d3",
    "appliances": "#f4a261", "builtins": "#a7c957", "spaces": "#cdb4db", "openings": "#ff8fab", "other": "#adb5bd",
}
_FRAME_CACHE: dict[Path, tuple[tuple[int, int], dict[str, Any]]] = {}


# --------------------------------------------------------------------------------------
# which models exist
# --------------------------------------------------------------------------------------

def overlay_models(project_dir: Path | str | None) -> list[str]:
    """Level keys whose IFC viewer assets (model.glb + props.json) exist, best first.

    The combined building model comes first (it holds every storey), then ``site``, then the storeys by name. When the
    building model is just the copy of a single storey, only the building is listed, so the choice stays short.
    Models left over from storeys that were detected again are not listed.
    """
    from samcloud.bim.building_export import stale_level_reasons

    if project_dir is None:
        return []
    root = Path(project_dir) / "products" / "bim"
    if not root.is_dir():
        return []
    keys: list[str] = []
    for folder in sorted(root.iterdir(), key=lambda path: path.name):
        if not folder.is_dir():
            continue
        try:
            if ui_data.glb_path(project_dir, folder.name) and ui_data.props_path(project_dir, folder.name):
                keys.append(folder.name)
        except ValueError:
            continue
    stale = stale_level_reasons(project_dir, keys)
    keys = [key for key in keys if key not in stale]
    order = {ui_data.BUILDING_KEY: 0, "site": 1}
    keys.sort(key=lambda key: (order.get(key, 2), key))
    if ui_data.BUILDING_KEY in keys and len(keys) == 2:
        try:
            same = (ui_data.glb_path(project_dir, keys[1]).stat().st_size
                    == ui_data.glb_path(project_dir, ui_data.BUILDING_KEY).stat().st_size)
        except (OSError, AttributeError):
            same = False
        if same:  # building IFC of a single storey: the same model twice
            keys = [ui_data.BUILDING_KEY]
    return keys


def overlay_available(project_dir: Path | str | None) -> bool:
    """True when the project has an IFC model for the point cloud overlay (reads the DXF state and, with stored storeys,
    their plan models to leave out replaced ones; no geometry is loaded)."""
    return bool(overlay_models(project_dir))


# --------------------------------------------------------------------------------------
# frame of the IFC file
# --------------------------------------------------------------------------------------

_STEP_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_STEP_OPTIONAL = r"(" + _STEP_NUMBER + r"|\$)"
_MAP_CONVERSION = re.compile(
    r"IFCMAPCONVERSION\(\s*#\d+\s*,\s*#\d+\s*,\s*" + r"\s*,\s*".join([_STEP_OPTIONAL] * 6) + r"\s*\)", re.IGNORECASE,
)
_FRAME_PSET = re.compile(r"IFCPROPERTYSET\('[^']*',[^,]*,'SAMcloud_Frame',[^,]*,\(([^)]*)\)\)", re.IGNORECASE)


def _step_float(text: str, default: float) -> float:
    try:
        return default if text in ("$", "") else float(text)
    except ValueError:
        return default


def _frame_property(text: str, ref: str) -> tuple[str, str] | None:
    """(name, raw value) of one ``IFCPROPERTYSINGLEVALUE`` entity ``#ref``."""
    match = re.search(
        r"^\s*" + re.escape(ref) + r"\s*=\s*IFCPROPERTYSINGLEVALUE\('([^']*)',[^,]*,\s*IFC\w+\((.*?)\)\s*,[^,)]*\)\s*;",
        text, re.IGNORECASE | re.MULTILINE,
    )
    if match is None:
        return None
    raw = match.group(2).strip()
    if len(raw) >= 2 and raw[0] == raw[-1] == "'":
        raw = raw[1:-1]
    return match.group(1), raw


def read_ifc_frame(ifc_path: Path | str) -> dict[str, Any]:
    """Frame information of an IFC file, read from its STEP text (cached by mtime and size).

    Returns ``{"map_conversion": {eastings, northings, height, abscissa, ordinate, scale} | None,
    "samcloud_frame": {origin, rotation, scale, units_per_metre} | None}``; unreadable parts are None.
    """
    path = Path(ifc_path)
    result: dict[str, Any] = {"map_conversion": None, "samcloud_frame": None}
    try:
        stat = path.stat()
        signature = (stat.st_mtime_ns, stat.st_size)
        cached = _FRAME_CACHE.get(path)
        if cached is not None and cached[0] == signature:
            return cached[1]
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        LOGGER.info("IFC overlay: cannot read %s: %s", path, error)
        return result
    match = _MAP_CONVERSION.search(text)
    if match is not None:
        result["map_conversion"] = {
            "eastings": _step_float(match.group(1), 0.0), "northings": _step_float(match.group(2), 0.0),
            "height": _step_float(match.group(3), 0.0), "abscissa": _step_float(match.group(4), 1.0),
            "ordinate": _step_float(match.group(5), 0.0), "scale": _step_float(match.group(6), 1.0),
        }
    pset = _FRAME_PSET.search(text)
    if pset is not None:
        values: dict[str, str] = {}
        for ref in (item.strip() for item in pset.group(1).split(",")):
            prop = _frame_property(text, ref) if ref.startswith("#") else None
            if prop is not None:
                values[prop[0]] = prop[1]
        try:
            origin = np.asarray(json.loads(values["Origin"]), dtype=np.float64).reshape(3)
            rotation = np.asarray(json.loads(values["Rotation"]), dtype=np.float64).reshape(3, 3)
            scale = float(values.get("ScaleFactor") or 1.0)
            upm = float(values.get("UnitsPerMetre") or 1.0)
            if np.isfinite(origin).all() and np.isfinite(rotation).all() and scale > 0 and upm > 0:
                result["samcloud_frame"] = {"origin": origin.tolist(), "rotation": rotation.tolist(),
                                            "scale": scale, "units_per_metre": upm}
        except (KeyError, ValueError, TypeError) as error:
            LOGGER.info("IFC overlay: SAMcloud_Frame of %s unreadable: %s", path, error)
    _FRAME_CACHE[path] = (signature, result)
    return result


# --------------------------------------------------------------------------------------
# transforms (row-major 4x4, column vectors: p' = M @ [x, y, z, 1])
# --------------------------------------------------------------------------------------

def glb_to_ifc_matrix(origin_offset_yup: list[float] | tuple[float, ...] | None) -> np.ndarray:
    """glTF Y-up node coordinates (offset removed) -> IFC Z-up coordinates: (x, y, z) -> (x + ox, -(z + oz), y + oy)."""
    ox, oy, oz = (list(origin_offset_yup or [0.0, 0.0, 0.0]) + [0.0, 0.0, 0.0])[:3]
    return np.array([[1.0, 0.0, 0.0, float(ox)],
                     [0.0, 0.0, -1.0, -float(oz)],
                     [0.0, 1.0, 0.0, float(oy)],
                     [0.0, 0.0, 0.0, 1.0]])


def local_frame_matrix(frame: dict[str, Any]) -> np.ndarray:
    """IFC metres (SAMcloud local plan frame) -> cloud file coordinates: cloud = (ifc * upm) @ R / scale + origin."""
    rotation = np.asarray(frame["rotation"], dtype=np.float64).reshape(3, 3)
    factor = float(frame.get("units_per_metre", 1.0)) / float(frame.get("scale", 1.0))
    matrix = np.eye(4)
    matrix[:3, :3] = rotation.T * factor
    matrix[:3, 3] = np.asarray(frame["origin"], dtype=np.float64).reshape(3)
    return matrix


def map_conversion_matrix(conversion: dict[str, Any]) -> np.ndarray:
    """IFC engineering coordinates -> LV95 minus the conversion origin (rotation by the X axis direction, scale)."""
    a, b = float(conversion.get("abscissa", 1.0)), float(conversion.get("ordinate", 0.0))
    norm = float(np.hypot(a, b)) or 1.0
    a, b = a / norm, b / norm
    scale = float(conversion.get("scale", 1.0)) or 1.0
    matrix = np.eye(4)
    matrix[:2, :2] = np.array([[a, -b], [b, a]]) * scale
    matrix[2, 2] = scale
    return matrix


def ifc_to_cloud_matrix(project_dir: Path | str, ifc_path: Path | str | None) -> tuple[np.ndarray, str]:
    """IFC coordinates -> Potree cloud frame, and which frame rule was used ("local" | "lv95" | "identity")."""
    frame = read_ifc_frame(ifc_path) if ifc_path is not None else {"map_conversion": None, "samcloud_frame": None}
    if frame.get("samcloud_frame"):
        from samcloud.pointcloud.georeference import local_scan_origin

        matrix, origin = local_frame_matrix(frame["samcloud_frame"]), local_scan_origin(project_dir)
        if origin is not None:  # the IFC leads to the coordinates of the scan file, the viewer shows the reduced cloud
            matrix[:3, 3] -= origin
        return matrix, "local"
    conversion = frame.get("map_conversion")
    if conversion:
        from samcloud.app.potree_viewer import local_to_viewer_matrix

        origin = [conversion["eastings"], conversion["northings"], conversion["height"]]
        viewer = local_to_viewer_matrix(project_dir, origin)
        if viewer is not None:
            return np.asarray(viewer, dtype=np.float64).reshape(4, 4) @ map_conversion_matrix(conversion), "lv95"
        LOGGER.info("IFC overlay: IFC is georeferenced but the project has no georeference; shown in its own frame")
    return np.eye(4), "identity"


def glb_to_cloud_matrix(project_dir: Path | str, key: str) -> tuple[np.ndarray, str]:
    """Model GLB node coordinates of level ``key`` -> Potree cloud frame (row-major 4x4) and the frame rule."""
    data = ui_data.props(project_dir, key)
    offset = data.get("origin_offset_yup") if isinstance(data, dict) else None
    ifc_path = ui_data.find_ifc(project_dir, key)
    to_cloud, kind = ifc_to_cloud_matrix(project_dir, ifc_path)
    return to_cloud @ glb_to_ifc_matrix(offset), kind


# --------------------------------------------------------------------------------------
# class list + payload
# --------------------------------------------------------------------------------------

def category_label(name: str, outdoor: bool, translate: Callable[..., str] | None = None) -> str:
    """Translated category name: the same keys as the IFC viewer panel (``ifc.category`` / ``dxf.ifc_outdoor``)."""
    if translate is None:
        from samcloud.app.i18n import translate_or

        translate = translate_or

    if outdoor and name in ui_data.SITE_CATEGORIES:
        text = translate(f"dxf.ifc_outdoor.{name}", "")
        if text:
            return text
    return translate(f"ifc.category.{name}", name)


def class_list(key: str, data: dict[str, Any], translate: Callable[..., str] | None = None) -> dict[str, Any]:
    """Categories of a props.json for the overlay panel.

    ``{"outdoor", "categories": [{key, label, count, color, visible}], "by_node": {GlobalId: category}}``; order as in
    the IFC viewer (``ui_data`` category order), spaces/openings/ceilings start hidden indoors (as in the IFC viewer).
    """
    config = ui_data.viewer_config(key, data)
    outdoor = bool(config["outdoor"])
    counts: dict[str, int] = dict(config["counts"])
    order = ui_data.VIEWER_CATEGORY_ORDER if outdoor else ui_data.CATEGORY_ORDER
    colors = {**INDOOR_OVERLAY_COLORS, **ui_data.OUTDOOR_COLORS} if outdoor else INDOOR_OVERLAY_COLORS
    hidden = set(config["hidden"])
    categories = [
        {"key": name, "label": category_label(name, outdoor, translate), "count": int(counts[name]),
         "color": str(colors.get(name, "#adb5bd")), "visible": name not in hidden}
        for name in order if name in counts
    ]
    return {"outdoor": outdoor, "categories": categories, "by_node": dict(config["by_node"])}


def model_label(project_dir: Path | str, key: str, translate: Callable[..., str] | None = None) -> str:
    """Display name of an overlay model (building / site / storey name)."""
    if translate is None:
        from samcloud.app.i18n import t

        translate = lambda translation_key, _fallback, **params: t(translation_key, **params)

    if key == ui_data.BUILDING_KEY:
        return translate("ifc.card.building", "Building")
    if key == "site":
        return translate("viewer.ifc.site", "Site (outdoor)")
    data = ui_data.props(project_dir, key)
    elements = data.get("elements") if isinstance(data, dict) else None
    if isinstance(elements, dict):
        for info in elements.values():
            storey = info.get("storey") if isinstance(info, dict) else None
            if storey:
                return translate("viewer.ifc.storey", "Storey {name}", name=str(storey))
    return str(key)


def overlay_payload(project_dir: Path | str | None, key: str | None = None,
                    translate: Callable[..., str] | None = None) -> dict[str, Any]:
    """Everything the viewer needs to lay the IFC over the cloud (read when the IFC button is first switched on).

    ``{"available", "key", "models": [{key, label}], "glb_url", "matrix" (16 floats, row-major), "frame",
    "outdoor", "categories", "by_node"}``; ``available`` False with a ``reason`` when there is no model.
    """
    models = overlay_models(project_dir)
    if not models or project_dir is None:
        return {"available": False, "reason": "no_model", "models": []}
    chosen = key if key in models else models[0]
    data = ui_data.props(project_dir, chosen)
    matrix, frame = glb_to_cloud_matrix(project_dir, chosen)
    glb = ui_data.glb_path(project_dir, chosen)
    version = glb.stat().st_mtime_ns if glb is not None else 0
    from samcloud.app.ifc_viewer import model_url

    return {
        "available": True, "key": chosen,
        "models": [{"key": item, "label": model_label(project_dir, item, translate)} for item in models],
        "glb_url": model_url(chosen, version), "matrix": [float(value) for value in matrix.reshape(-1)],
        "frame": frame, **class_list(chosen, data, translate),
    }


def register_overlay_routes() -> None:
    """Serve :func:`overlay_payload` of the active project at :data:`OVERLAY_ENDPOINT` (idempotent)."""
    global _ROUTES_REGISTERED
    if _ROUTES_REGISTERED:
        return
    from nicegui import app
    from starlette.responses import JSONResponse

    from samcloud.app.state import state

    @app.get(OVERLAY_ENDPOINT)
    def ifc_overlay_endpoint(key: str | None = None):
        try:
            payload = overlay_payload(state.active_project_directory, key)
        except Exception as error:  # noqa: BLE001 - a broken model must never break the point cloud viewer
            LOGGER.warning("IFC overlay unavailable: %s", error)
            payload = {"available": False, "reason": str(error), "models": []}
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    _ROUTES_REGISTERED = True


def overlay_config(project_dir: Path | str | None) -> dict[str, Any] | None:
    """Browser config of the overlay (endpoint + loader), or None when the project has no IFC model (no button)."""
    if not overlay_available(project_dir):
        return None
    return {"endpoint": OVERLAY_ENDPOINT, "loader_url": GLTF_LOADER_URL, "opacity": 0.6}


# Script part injected into the Potree viewer (inside its start() scope: root, viewer, status, tr, clipMin/clipMax,
# heightBounds, sliderHeight, numberLocale). Lazy: nothing is fetched before the IFC button is first switched on.
OVERLAY_JS = r"""
  /* IFC-Overlay: Knopf "IFC" legt das IFC-Modell deckungsgleich über die Punktwolke; GLB erst beim ersten Einschalten laden. */
  (() => {
    const ifcConfig = config.ifc_overlay;
    const ifcButton = root.querySelector('[data-action="ifc"]');
    const ifcPanel = root.querySelector(".sam-potree-ifc");
    if (!ifcConfig || !ifcButton || !ifcPanel) return;
    const ifcScene = new THREE.Scene();
    const hemi = new THREE.HemisphereLight(0xffffff, 0x50606e, 0.85);
    hemi.position.set(0, 0, 1);
    ifcScene.add(hemi);
    const sun = new THREE.DirectionalLight(0xffffff, 0.55);
    sun.position.set(0.45, -0.7, 1.0);
    ifcScene.add(sun);
    let ifcModel = null;   /* {group, payload, byCategory: Map(category -> [objects]), materials: Map(category -> {face, edge})} */
    let ifcVisible = false;
    getIfcGroup = () => ifcModel?.group;
    let ifcLoading = false;
    let ifcOpacity = Number(ifcConfig.opacity || 0.6);
    const ifcHidden = new Set();
    const ifcClipPlanes = [new THREE.Plane(new THREE.Vector3(0, 0, 1), 0), new THREE.Plane(new THREE.Vector3(0, 0, -1), 0)];
    let loaderModule = null;
    const esc = value => String(value ?? "").replace(/[&<>"']/g, ch => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]);
    const syncClip = () => {
      const active = heightBounds && (Number(clipMin.value) > 0 || Number(clipMax.value) < 1000);
      ifcClipPlanes[0].constant = active ? -sliderHeight(clipMin.value) : 1e9;
      ifcClipPlanes[1].constant = active ? sliderHeight(clipMax.value) : 1e9;
    };
    [clipMin, clipMax].forEach(control => control.addEventListener("input", syncClip));
    const applyMaterials = () => {
      if (!ifcModel) return;
      const transparent = ifcOpacity < 0.99;
      for (const { face, edge } of ifcModel.materials.values()) {
        face.opacity = ifcOpacity; face.transparent = transparent; face.depthWrite = !transparent; face.needsUpdate = true;
        if (edge) { edge.opacity = Math.min(1, ifcOpacity + 0.25); edge.transparent = true; edge.needsUpdate = true; }
      }
    };
    const applyVisibility = () => {
      if (!ifcModel) return;
      for (const [category, objects] of ifcModel.byCategory) for (const object of objects) object.visible = !ifcHidden.has(category);
      ifcModel.group.visible = ifcVisible;
    };
    const renderPanel = () => {
      if (!ifcModel) { ifcPanel.innerHTML = ""; return; }
      const payload = ifcModel.payload;
      const models = payload.models || [];
      const select = models.length > 1
        ? '<label class="sam-potree-ifc-model">' + esc(tr("ifc_model")) + ' <select data-ifc-model>' + models.map(item => '<option value="' + esc(item.key) + '"' + (item.key === payload.key ? " selected" : "") + ">" + esc(item.label) + "</option>").join("") + "</select></label>"
        : "";
      const rows = (payload.categories || []).map(item =>
        '<label><input type="checkbox" data-ifc-class="' + esc(item.key) + '"' + (ifcHidden.has(item.key) ? "" : " checked") + '><i style="background:' + esc(item.color) + '"></i><span>' + esc(item.label) + '</span><em>' + Number(item.count || 0).toLocaleString(numberLocale) + "</em></label>").join("");
      const note = payload.frame === "identity" ? '<p class="sam-potree-ifc-note">' + esc(tr("ifc_unaligned")) + "</p>" : "";
      ifcPanel.innerHTML = '<strong>' + esc(tr("ifc_classes")) + "</strong>" + select +
        '<label class="sam-potree-ifc-opacity">' + esc(tr("ifc_opacity")) + ' <input data-ifc-opacity type="range" min="0.1" max="1" step="0.05" value="' + ifcOpacity + '"></label>' +
        '<div class="sam-potree-ifc-actions"><button type="button" data-ifc-all="1">' + esc(tr("ifc_all")) + '</button><button type="button" data-ifc-all="0">' + esc(tr("ifc_none")) + "</button></div>" + rows + note;
    };
    const disposeModel = () => {
      if (!ifcModel) return;
      ifcScene.remove(ifcModel.group);
      ifcModel.group.traverse(object => { if (object.geometry) object.geometry.dispose(); });
      for (const { face, edge } of ifcModel.materials.values()) { face.dispose(); if (edge) edge.dispose(); }
      ifcModel = null;
    };
    const buildModel = (payload, gltf) => {
      const group = new THREE.Group();
      group.matrixAutoUpdate = false;
      const m = payload.matrix;
      group.matrix.set(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12], m[13], m[14], m[15]);
      group.add(gltf.scene);
      const byNode = payload.by_node || {};
      const colours = {};
      for (const item of payload.categories || []) colours[item.key] = item.color;
      const materials = new Map();
      const byCategory = new Map();
      const materialFor = category => {
        if (!materials.has(category)) {
          const face = new THREE.MeshLambertMaterial({ color: colours[category] || "#adb5bd", side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -2, clippingPlanes: ifcClipPlanes });
          const edge = new THREE.LineBasicMaterial({ color: new THREE.Color(colours[category] || "#adb5bd").multiplyScalar(0.45), clippingPlanes: ifcClipPlanes });
          materials.set(category, { face, edge });
        }
        return materials.get(category);
      };
      const meshes = [];
      gltf.scene.traverse(object => { if (object.isMesh) meshes.push(object); });
      for (const mesh of meshes) {
        let node = mesh;
        let category = null;
        while (node && !category) { category = byNode[node.name] || (node.userData && node.userData.category) || null; node = node.parent; }
        category = category || "other";
        const { face, edge } = materialFor(category);
        if (mesh.material && mesh.material.dispose) mesh.material.dispose();
        mesh.material = face;
        const list = byCategory.get(category) || [];
        list.push(mesh);
        /* Kanten nur für kleine Elemente: Gelände/Beläge mit vielen Dreiecken bleiben flächig (flüssig auch bei Drohnenmodellen). */
        const vertices = mesh.geometry && mesh.geometry.attributes.position ? mesh.geometry.attributes.position.count : 0;
        if (vertices > 0 && vertices <= 6000) {
          const lines = new THREE.LineSegments(new THREE.EdgesGeometry(mesh.geometry, 25), edge);
          mesh.add(lines);
        }
        byCategory.set(category, list);
      }
      group.updateMatrixWorld(true);
      ifcScene.add(group);
      ifcModel = { group, payload, byCategory, materials };
      ifcHidden.clear();
      for (const item of payload.categories || []) if (item.visible === false) ifcHidden.add(item.key);
      applyMaterials();
      applyVisibility();
      syncClip();
      renderPanel();
    };
    const loadModel = async key => {
      if (ifcLoading) return;
      ifcLoading = true;
      const previous = status.textContent;
      status.textContent = tr("ifc_loading");
      try {
        const url = ifcConfig.endpoint + (key ? "?key=" + encodeURIComponent(key) : "");
        const response = await fetch(url, { cache: "no-store" });
        const payload = await response.json();
        if (!payload.available) throw new Error(payload.reason || "no model");
        if (!loaderModule) loaderModule = await import(ifcConfig.loader_url);
        const gltf = await new Promise((resolve, reject) => new loaderModule.GLTFLoader().load(payload.glb_url, resolve, undefined, reject));
        disposeModel();
        buildModel(payload, gltf);
        status.textContent = previous;
      } catch (error) {
        console.warn("IFC overlay", error);
        status.textContent = tr("ifc_failed", { error: error && error.message ? error.message : String(error) });
        ifcVisible = false;
        ifcButton.classList.remove("is-selected");
        ifcPanel.classList.remove("is-open");
      } finally { ifcLoading = false; }
    };
    ifcButton.addEventListener("click", async () => {
      ifcVisible = !ifcVisible;
      ifcButton.classList.toggle("is-selected", ifcVisible);
      ifcPanel.classList.toggle("is-open", ifcVisible);
      /* Panel unter die (je nach Breite umbrechende) Werkzeugleiste setzen, damit es den Höhenfilter nicht verdeckt. */
      const toolbar = root.querySelector(".sam-potree-toolbar");
      if (toolbar) ifcPanel.style.top = (toolbar.offsetTop + toolbar.offsetHeight + 8) + "px";
      if (ifcVisible && !ifcModel) await loadModel(null);
      applyVisibility();
    });
    ifcPanel.addEventListener("change", event => {
      const target = event.target;
      if (target.dataset.ifcClass !== undefined) {
        if (target.checked) ifcHidden.delete(target.dataset.ifcClass); else ifcHidden.add(target.dataset.ifcClass);
        applyVisibility();
      } else if (target.dataset.ifcModel !== undefined) {
        loadModel(target.value);
      }
    });
    ifcPanel.addEventListener("input", event => {
      if (event.target.dataset.ifcOpacity === undefined) return;
      ifcOpacity = Number(event.target.value);
      applyMaterials();
    });
    ifcPanel.addEventListener("click", event => {
      const all = event.target.dataset && event.target.dataset.ifcAll;
      if (all === undefined || !ifcModel) return;
      ifcHidden.clear();
      if (all === "0") for (const item of ifcModel.payload.categories || []) ifcHidden.add(item.key);
      applyVisibility();
      renderPanel();
    });
    /* Nach den Punkten zeichnen (Tiefe der Punkte bleibt erhalten): das Modell verdeckt nur, was hinter ihm liegt. */
    viewer.addEventListener("render.pass.scene", () => {
      if (!ifcVisible || !ifcModel) return;
      const renderer = viewer.renderer;
      const autoClear = renderer.autoClear;
      const localClipping = renderer.localClippingEnabled;
      renderer.autoClear = false;
      renderer.localClippingEnabled = true;
      renderer.render(ifcScene, viewer.scene.getActiveCamera());
      renderer.autoClear = autoClear;
      renderer.localClippingEnabled = localClipping;
    });
    window.samcloudIfcOverlay = { state: () => ({ visible: ifcVisible, loaded: !!ifcModel, hidden: [...ifcHidden], categories: ifcModel ? ifcModel.payload.categories.map(item => item.key) : [] }) };
  })();
"""
