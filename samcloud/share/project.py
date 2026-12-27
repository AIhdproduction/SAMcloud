# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Build the static package for a complete project share."""

from __future__ import annotations

import json
import logging
import re
import shutil
import tempfile
from html import escape
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import ezdxf
from ezdxf import colors
from ezdxf.path import make_path

from samcloud.core.paths import PROJECT_ROOT
from samcloud.share import export
from samcloud.share.export import LANGUAGES, share_language

LOGGER = logging.getLogger(__name__)

PROJECT_TEMPLATE_DIRECTORY = Path(__file__).resolve().parent / "project_template"
THREE_ASSETS = PROJECT_ROOT / "assets" / "vendor" / "three"
_THREE_FILES = ("three.module.js", "OrbitControls.js", "GLTFLoader.js", "BufferGeometryUtils.js", "LICENSE")


@dataclass(frozen=True)
class Level:
    """The optional DXF and IFC views of one project level."""

    key: str
    label: str
    dxf: Path | None = None
    ifc_dir: Path | None = None


def _project_level_names(project_dir: Path) -> dict[str, str]:
    """Return level id to human name from durable DXF state and project metadata."""
    names: dict[str, str] = {}
    try:
        from samcloud.dxf.state import load_state

        for level in load_state(project_dir).levels:
            if isinstance(level, dict) and level.get("id") is not None and level.get("name"):
                names[str(level["id"])] = str(level["name"])
    except Exception as error:  # state is optional for a share
        LOGGER.debug("project share: DXF state unavailable: %s", error)
    document = export._load_project(project_dir)
    for source in (document.get("levels"), document.get("dxf", {}).get("levels") if isinstance(document.get("dxf"), dict) else None):
        if isinstance(source, list):
            for level in source:
                if isinstance(level, dict) and level.get("id") is not None and level.get("name"):
                    names.setdefault(str(level["id"]), str(level["name"]))
    return names


def _stored_storeys(project_dir: Path) -> list[str]:
    from samcloud.dxf.state import load_state

    try:
        return [str(level["id"]) for level in load_state(project_dir).levels if isinstance(level, dict) and level.get("id") is not None]
    except Exception as error:  # noqa: BLE001 - state is optional for a share
        LOGGER.debug("project share: DXF state unavailable: %s", error)
        return []


def _file_suffix(path: Path, project_name: str) -> str:
    stem = path.stem
    if stem.lower().endswith("_clean"):
        stem = stem[:-6]
    prefix = f"{project_name}_"
    return stem[len(prefix):] if stem.lower().startswith(prefix.lower()) else stem


def _safe_key(value: str, fallback: str) -> str:
    key = re.sub(r"[^a-z0-9_]+", "_", value.lower()).strip("_")
    return key or fallback


def _drawn_from(project_dir: Path, key: str, dxf: Path) -> bool:
    """Was this file exported after the present plan of the storey was made?"""
    try:
        plan = project_dir / "products" / "dxf" / key / "ortho" / "plan_model.json"
        return dxf.stat().st_mtime >= plan.stat().st_mtime
    except OSError:
        return False


def find_project_outputs(project_dir: Path | str) -> list[Level]:
    """Find and pair export DXFs with viewable IFC/GLB folders, without what an earlier calculation left over: storeys
    replaced by a new detection, a second plan of a storey under an old name, surroundings the present run does not have.

    Only a file that is known to be left over is hidden.  A storey renamed after its export and a renamed or copied project
    folder leave valid files under old names: they go to their storey.  A file that fits no storey for certain is not shared."""
    from samcloud.bim.building_export import load_level_plan, plan_level_keys, stale_level_reasons
    from samcloud.dxf.writer import sanitize_dxf_name

    directory = Path(project_dir)
    names = _project_level_names(directory)
    by_suffix = {"site": "site"}
    for key, label in names.items():
        by_suffix[_safe_key(label, key)] = key
        by_suffix[_safe_key(key, key)] = key
        by_suffix[_safe_key(sanitize_dxf_name(label), key)] = key  # as the export writes it

    ifc_dirs: dict[str, Path] = {}
    bim = directory / "products" / "bim"
    if bim.is_dir():
        for candidate in sorted(bim.iterdir()):
            if candidate.is_dir() and (candidate / "model.glb").is_file():
                ifc_dirs[candidate.name] = candidate
    plan_keys = plan_level_keys(directory)
    stale = stale_level_reasons(directory, dict.fromkeys(["site", *ifc_dirs, *plan_keys]))
    stored = _stored_storeys(directory)
    for key in dict.fromkeys([*stored, *names, *plan_keys, *stale]):  # names from before the storey was renamed or replaced
        if key in stale:
            ifc_dirs.pop(key, None)
        plan = load_level_plan(directory, key)
        for label in (key, key.removeprefix("level_"), *([plan.level_name] if plan is not None else [])):
            by_suffix.setdefault(_safe_key(label, key), key)

    dxfs: dict[str, Path] = {}
    ranks: dict[str, tuple[bool, bool]] = {}
    unmatched_dxfs: list[tuple[str, Path]] = []
    export_dir = directory / "products" / "dxf" / "export"
    for path in sorted(export_dir.glob("*_clean.dxf")) if export_dir.is_dir() else []:
        suffix = _file_suffix(path, directory.name)
        normalized = _safe_key(suffix, "dxf")
        own_folder = path.stem.lower().startswith(f"{directory.name}_".lower())
        if normalized not in by_suffix and not own_folder:  # the folder had another name: <old name>_<storey>
            normalized = max((label for label in by_suffix if normalized.endswith(f"_{label}")), key=len, default=normalized)
        key = by_suffix.get(normalized)
        if key is None:
            # A corresponding IFC key is a useful fallback when no DXF state was saved.
            key = next((item for item in ifc_dirs if _safe_key(item, item) == normalized), None)
        if key in stale:
            continue
        rank = own_folder, normalized == _safe_key(sanitize_dxf_name(names.get(key, "")), str(key))  # the present names win
        if key is None:
            unmatched_dxfs.append((normalized, path))
        elif key not in dxfs or rank > ranks[key]:
            dxfs[key], ranks[key] = path, rank
    free = [key for key in (stored or ifc_dirs) if key not in dxfs and key not in stale]
    if len(unmatched_dxfs) == len(free) == 1 and _drawn_from(directory, free[0], unmatched_dxfs[0][1]):
        dxfs[free[0]] = unmatched_dxfs[0][1]  # the only storey without a file and the only file without a storey
    elif stored:  # which storey they show is not known: a plan on the wrong storey is worse than a missing one
        for _, path in unmatched_dxfs:
            LOGGER.warning("project share: %s belongs to no storey of the project and is not shared; export the storey again.", path.name)
    else:
        dxfs.update({f"dxf_{normalized}": path for normalized, path in unmatched_dxfs})

    keys: list[str] = []
    for key in ifc_dirs:
        if key not in keys:
            keys.append(key)
    for key in dxfs:
        if key not in keys:
            keys.append(key)
    keys.sort(key=lambda key: (key != "site", key))
    return [Level(key, names.get(key, "Site" if key == "site" else key), dxfs.get(key), ifc_dirs.get(key)) for key in keys]


def project_share_available(project_dir: Path | str, project: dict[str, Any] | None = None) -> bool:
    """True when all three project views have their required source artefacts."""
    directory = Path(project_dir)
    if not (directory / "products" / "classified" / "classified.ply").is_file():
        return False
    outputs = find_project_outputs(directory)
    return any(level.dxf is not None for level in outputs) and any(level.ifc_dir is not None for level in outputs)


def _layer_colour(layer: Any) -> str:
    value = getattr(layer.dxf, "true_color", None)
    if value is not None:
        red, green, blue = colors.int2rgb(int(value))
    else:
        red, green, blue = colors.aci2rgb(abs(int(layer.dxf.color)))
    return f"#{red:02x}{green:02x}{blue:02x}"


def _text_item(entity: Any) -> tuple[float, float, float, float, str] | None:
    try:
        kind = entity.dxftype()
        if kind == "MTEXT":
            point = entity.dxf.insert
            text = entity.plain_text()
            height = float(entity.dxf.char_height)
            rotation = float(getattr(entity.dxf, "rotation", 0.0))
        else:
            point = entity.dxf.insert
            text = str(entity.dxf.text)
            height = float(entity.dxf.height)
            rotation = float(getattr(entity.dxf, "rotation", 0.0))
        return float(point.x), float(point.y), height, rotation, text
    except Exception as error:
        LOGGER.debug("project share: text skipped: %s", error)
        return None


def _flatten_entities(entities: Any, parent_layer: str | None = None, depth: int = 0) -> Any:
    """(entity, layer) of every drawable entity with block references resolved, like a CAD viewer shows them: block content on
    layer "0" inherits the layer of its INSERT (a door block on A-DOOR switches with A-DOOR), invisible ATTRIBs are not drawn."""
    for entity in entities:
        try:
            own = str(entity.dxf.layer)
        except Exception:  # noqa: BLE001
            own = "0"
        layer = parent_layer if parent_layer is not None and own == "0" else own
        if entity.dxftype() != "INSERT":
            yield entity, layer
            continue
        if depth > 8:
            continue
        for attrib in getattr(entity, "attribs", []) or []:
            try:
                if attrib.is_invisible:
                    continue
                attrib_layer = str(attrib.dxf.layer)
            except Exception:  # noqa: BLE001
                continue
            yield attrib, layer if attrib_layer == "0" else attrib_layer
        try:
            children = list(entity.virtual_entities())
        except Exception as error:  # noqa: BLE001 - a broken block is skipped, the rest of the plan stays
            LOGGER.debug("project share: block %s skipped: %s", getattr(entity.dxf, "name", "?"), error)
            continue
        yield from _flatten_entities([child for child in children if child.dxftype() != "ATTDEF"], layer, depth + 1)


def dxf_to_json(dxf_path: Path | str, *, flatten_distance: float = 0.01) -> dict[str, Any]:
    """Convert a DXF modelspace to compact, origin-relative 2D JSON."""
    document = ezdxf.readfile(str(dxf_path))
    records: dict[str, dict[str, list[Any]]] = {}

    def record(name: str) -> dict[str, list[Any]]:
        return records.setdefault(name, {"polylines": [], "texts": []})

    for entity, layer_name in _flatten_entities(document.modelspace()):
        try:
            kind = entity.dxftype()
            if kind in {"TEXT", "MTEXT", "ATTRIB"}:
                item = _text_item(entity)
                if item is not None:
                    record(layer_name)["texts"].append(item)
                continue
            if kind in {"3DSOLID", "MESH", "POLYFACE", "ACISOLID", "BODY", "REGION"}:
                continue
            path = make_path(entity)
            points = [(float(point.x), float(point.y)) for point in path.flattening(flatten_distance)]
            if len(points) >= 2:
                record(layer_name)["polylines"].append(points)
        except Exception as error:
            LOGGER.debug("project share: DXF entity skipped: %s", error)

    all_points = [point for data in records.values() for line in data["polylines"] for point in line]
    all_points.extend((item[0], item[1]) for data in records.values() for item in data["texts"])
    min_x = min((point[0] for point in all_points), default=0.0)
    min_y = min((point[1] for point in all_points), default=0.0)
    max_x = max((point[0] for point in all_points), default=min_x)
    max_y = max((point[1] for point in all_points), default=min_y)

    layers: list[dict[str, Any]] = []
    for name in sorted(records):
        data = records[name]
        if not data["polylines"] and not data["texts"]:
            continue
        try:
            layer = document.layers.get(name)
            visible = int(layer.dxf.color) >= 0 and not bool(getattr(layer.dxf, "flags", 0) & 1)
            colour = _layer_colour(layer)
        except Exception:
            visible, colour = True, "#ffffff"
        polylines = [[coordinate for x, y in line for coordinate in
                      (int(round((x - min_x) * 1000)), int(round((y - min_y) * 1000)))]
                     for line in data["polylines"]]
        texts = [{"x": int(round((x - min_x) * 1000)), "y": int(round((y - min_y) * 1000)),
                  "h": int(round(height * 1000)), "rot": rotation, "s": text}
                 for x, y, height, rotation, text in data["texts"]]
        layers.append({"name": name, "color": colour, "visible": visible, "polylines": polylines, "texts": texts})
    result = {"version": 1, "name": Path(dxf_path).name, "units": "m", "scale": 0.001,
              "origin": [min_x, min_y], "bounds": [0, 0, int(round((max_x - min_x) * 1000)), int(round((max_y - min_y) * 1000))],
              "background": "#0d1b2a", "layers": layers}
    if len(json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > 30 * 1024 * 1024:
        LOGGER.warning("project share: DXF JSON exceeds 30 MB: %s", dxf_path)
    return result


def _add_dxf_language(data: dict[str, Any], language: str, dxf_path: Path) -> bool:
    """Add the texts of ``dxf_path``, the same drawing in ``language``, to :func:`dxf_to_json` data as ``s_i18n``.

    False, with nothing added, when the drawing does not hold the same texts at the same places.
    """
    from samcloud.dxf.text_language import NOTE_LAYER, translate_note

    texts: dict[str, list[tuple[float, float, float, float, str]]] = {}
    for entity, layer in _flatten_entities(ezdxf.readfile(str(dxf_path)).modelspace()):
        if entity.dxftype() in {"TEXT", "MTEXT", "ATTRIB"} and (item := _text_item(entity)) is not None:
            texts.setdefault(layer, []).append(item)
    pairs: list[tuple[dict[str, Any], str]] = []
    for layer in data["layers"]:
        others = texts.get(layer["name"], [])
        if len(others) != len(layer["texts"]):
            return False
        for own, other in zip(layer["texts"], others):
            if any(abs(own[axis] * 0.001 + data["origin"][index] - other[index]) > 0.01 for index, axis in enumerate("xy")):
                return False
            # the header line names the export date, which stays that of the drawing itself
            pairs.append((own, translate_note(own["s"], language) if layer["name"] == NOTE_LAYER else other[4]))
    for own, text in pairs:
        if text != own["s"] or "s_i18n" in own:
            own.setdefault("s_i18n", {})[language] = text
    return True


def add_dxf_languages(project_dir: Path, level: Level, data: dict[str, Any]) -> None:
    """Add the level's DXF texts in both languages; the project's own files stay as they are.

    The drawing is exported again from the clean plan (it knows names given in both languages), else a copy is relabelled.
    """
    from samcloud.dxf.jobs import exported_file_language
    from samcloud.dxf.text_language import relabel_dxf_file

    recorded = exported_file_language(project_dir, level.dxf)
    for language in LANGUAGES:
        if language == recorded:
            continue
        with tempfile.TemporaryDirectory(prefix="samcloud_share_dxf_") as folder:
            added = False
            if _has_clean_plan_cache(project_dir, level.key):
                try:
                    added = (reexport_dxf_level(project_dir, level.key, language, out_dir=Path(folder))
                             and _add_dxf_language(data, language, Path(folder) / level.dxf.name))
                except Exception as error:  # noqa: BLE001 - e.g. a stale plan: the exported drawing itself is translated below
                    LOGGER.info("project share: no DXF of level %s in '%s' from the plan: %s", level.key, language, error)
            if not added:
                copy = Path(folder) / f"copy_{level.dxf.name}"
                try:
                    shutil.copyfile(level.dxf, copy)
                    relabel_dxf_file(copy, language)
                    added = _add_dxf_language(data, language, copy)
                except Exception as error:  # noqa: BLE001 - the plan then keeps its texts in this language
                    LOGGER.warning("project share: DXF texts of level %s in '%s' failed: %s", level.key, language, error)


def _category_labels(language: str) -> dict[str, str]:
    path = PROJECT_ROOT / "samcloud" / "app" / "locales" / language / "ifc.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        category = data.get("category") if isinstance(data, dict) else None
        return {str(key): str(value) for key, value in category.items()} if isinstance(category, dict) else {}
    except (OSError, ValueError):
        return {}


def ifc_view_json(level_key: str, ifc_dir: Path | str, lang: str) -> dict[str, Any]:
    """Return the small viewer configuration derived from an IFC props.json file."""
    from samcloud.bim import ui_data

    directory = Path(ifc_dir)
    try:
        data = json.loads((directory / "props.json").read_text(encoding="utf-8"))
        data = data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        data = {}
    cfg = ui_data.viewer_config(level_key, data)
    counts = dict(cfg.get("counts", {}))
    outdoor = bool(cfg.get("outdoor"))
    order = [name for name in ui_data.VIEWER_CATEGORY_ORDER if name in counts] if outdoor else sorted(counts, key=lambda name: (-int(counts[name]), name))
    translations = {language: _category_labels(language) for language in (lang, *LANGUAGES)}
    labels = {language: {name: table.get(name, name) for name in order} for language, table in translations.items()}
    names = _project_level_names(directory.parents[2]) if len(directory.parents) >= 3 else {}
    label = names.get(level_key, "Site" if level_key == "site" else level_key)
    return {"key": level_key, "label": label, "outdoor": outdoor, "order": order,
            "labels": labels[lang], "labels_i18n": {language: labels[language] for language in LANGUAGES}, "counts": counts,
            "hidden": sorted(cfg.get("hidden", set())), "colors": dict(cfg.get("colors", {})),
            "by_node": dict(cfg.get("by_node", {}))}


def _locale_text(language: str, key: str, fallback: str, **params: Any) -> str:
    """Read one app locale value for a static share without changing the active app language."""
    namespace, _, remainder = key.partition(".")
    path = PROJECT_ROOT / "samcloud" / "app" / "locales" / language / f"{namespace}.json"
    try:
        value: Any = json.loads(path.read_text(encoding="utf-8"))
        for part in remainder.split("."):
            value = value[part]
        if isinstance(value, str) and value:
            return value.format(**params) if params else value
    except (KeyError, OSError, TypeError, ValueError):
        pass
    return fallback.format(**params) if params else fallback


_SHARE_IFC_TEXT_KEYS = {
    "button": "viewer.ifc.button", "tooltip": "viewer.ifc.tooltip", "classes": "viewer.ifc.classes",
    "model": "viewer.ifc.model", "opacity": "viewer.ifc.opacity", "all": "viewer.ifc.all",
    "none": "viewer.ifc.none", "loading": "viewer.ifc.loading",
    "unaligned": "viewer.ifc.unaligned",
}


def ifc_overlay_json(project_dir: Path | str, language: str) -> dict[str, Any] | None:
    """Precompute the static point-cloud IFC overlay from the shared app implementation."""
    from samcloud.app import ifc_overlay

    directory = Path(project_dir)
    def translator(code: str) -> Callable[..., str]:
        return lambda key, fallback, **params: _locale_text(code, key, fallback, **params)

    translate = translator(language)
    models: list[dict[str, Any]] = []
    for key in ifc_overlay.overlay_models(directory):
        payload = ifc_overlay.overlay_payload(directory, key, translate=translate)
        if not payload.get("available"):
            continue
        label = next((item["label"] for item in payload["models"] if item["key"] == key), key)
        for item in payload["categories"]:
            item["label_i18n"] = {code: ifc_overlay.category_label(item["key"], payload["outdoor"], translator(code)) for code in LANGUAGES}
        models.append({
            "key": key, "label": label, "label_i18n": {code: ifc_overlay.model_label(directory, key, translator(code)) for code in LANGUAGES},
            "glb_url": f"../data/ifc/{key}/model.glb",
            "matrix": payload["matrix"], "frame": payload["frame"], "outdoor": payload["outdoor"],
            "categories": payload["categories"], "by_node": payload["by_node"],
        })
    if not models:
        return None
    return {"version": 1, "opacity": 0.6, "models": models,
            "texts": {name: translate(key, key) for name, key in _SHARE_IFC_TEXT_KEYS.items()},
            "texts_i18n": {code: {name: translator(code)(key, key) for name, key in _SHARE_IFC_TEXT_KEYS.items()} for code in LANGUAGES}}


def _add_ifc_overlay_markup(pc_index: Path, overlay: dict[str, Any]) -> None:
    """Add the optional IFC controls to the generated point-cloud page only."""
    html = pc_index.read_text(encoding="utf-8")
    texts = " ".join(f'data-{code}="{escape(table["button"])}" data-title-{code}="{escape(table["tooltip"])}"'
                     for code, table in overlay["texts_i18n"].items())
    # the panel belongs beside the toolbar: inside, its max-height would be measured against the toolbar
    for anchor, markup in (('      <label class="share-size">', f'      <button type="button" data-action="ifc" id="ifc-button" {texts}></button>\n'),
                           ('    <aside id="legend"', '    <aside id="ifc-panel" class="share-ifc-panel" aria-live="polite"></aside>\n')):
        if anchor not in html:
            raise RuntimeError("project share point-cloud toolbar markup is missing")
        html = html.replace(anchor, markup + anchor, 1)
    pc_index.write_text(html, encoding="utf-8")


def _copy_pc_ifc_loader(package_dir: Path) -> None:
    """Copy the loader and its matching Three.js module for the optional PC overlay."""
    for source, relative in (("libs/three.js/build/three.module.js", "lib/three/build/three.module.js"),
                             ("libs/three.js/loaders/GLTFLoader.js", "lib/three/loaders/GLTFLoader.js")):
        target = package_dir / "pc" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(export.POTREE_ASSETS / source, target)


def _text(key: str, fallback: str, **params: Any) -> str:
    """UI text of ``key`` in the current language (``fallback`` without the i18n module)."""
    try:
        from samcloud.app.i18n import translate_or

        return translate_or(key, fallback, **params)
    except Exception:  # noqa: BLE001 - the package build never fails on a text
        return fallback.format(**params) if params else fallback


def _dxf_point_source(project_dir: Path) -> Path | None:
    """The point source the DXF jobs of the project use (chosen LAS, else the classified LAS / PLY)."""
    from samcloud.app.dxf_controller import chosen_las_path, project_point_source

    chosen = chosen_las_path(project_dir)
    if chosen is not None and chosen.is_file():
        return chosen
    return project_point_source(project_dir)


def reexport_dxf_level(project_dir: Path | str, level_key: str, language: str, *, out_dir: Path | None = None) -> bool:
    """Re-run only the DXF export step of one level (``"site"`` = outdoor) with the texts in ``language``.

    In-process call of the same ``samcloud.dxf.jobs.run_export`` the DXF job uses (clean plan variant). Returns False
    when the project has no point source; export errors propagate. ``out_dir``: write there, not into the project.
    """
    from samcloud.dxf import jobs
    from samcloud.dxf.cancel import CancelToken

    directory = Path(project_dir)
    point_source = _dxf_point_source(directory)
    if point_source is None:
        return False
    jobs.run_export(directory, point_source, None if level_key == "site" else level_key, lambda *_args: None, CancelToken(), LOGGER,
                    variant="ortho", language=language, out_dir=out_dir)
    return True


def _has_clean_plan_cache(project_dir: Path, level_key: str) -> bool:
    return not level_key.startswith("dxf_") and (project_dir / "products" / "dxf" / level_key / "ortho" / "result.json").is_file()


def relabel_level_dxf(level: Level, language: str) -> bool:
    """Translate the level's existing DXF file in place (no plan cache to export from); False when that failed."""
    from samcloud.dxf.text_language import relabel_dxf_file

    if level.dxf is None:
        return False
    try:
        missing = relabel_dxf_file(level.dxf, language)
    except Exception as error:  # noqa: BLE001 - keep the file as it is
        LOGGER.warning("project share: relabelling the DXF of level %s in '%s' failed: %s", level.key, language, error)
        return False
    if missing:
        LOGGER.info("project share: %d DXF text(s) of level %s without a '%s' translation kept: %s", len(missing), level.key, language, missing[:10])
    return True


def refresh_dxf_language(project_dir: Path | str, levels: list[Level], language: str) -> list[str]:
    """Bring every level DXF that is not (known to be) in ``language`` into it; returns the refreshed level keys.

    Levels with a clean plan cache re-run the export step; the others (e.g. the drone ``*_Site_clean.dxf``) are relabelled
    in place (``relabel_dxf_file``). A failure only logs a warning: the package then shows the DXF as it was.
    """
    from samcloud.dxf.jobs import exported_file_language

    directory = Path(project_dir)
    refreshed: list[str] = []
    for level in levels:
        if level.dxf is None or exported_file_language(directory, level.dxf) == language:
            continue
        if not _has_clean_plan_cache(directory, level.key):
            if relabel_level_dxf(level, language):
                refreshed.append(level.key)
            continue
        try:
            if reexport_dxf_level(directory, level.key, language):
                refreshed.append(level.key)
        except Exception as error:  # noqa: BLE001 - keep the existing export
            LOGGER.warning("project share: DXF re-export of level %s in '%s' failed: %s", level.key, language, error)
    return refreshed


def relabel_uncached_dxfs(project_dir: Path | str, language: str, *, only_known: bool = False) -> list[str]:
    """Relabel the exported level DXFs without a clean plan cache that are not (known to be) in ``language``.

    Cheap and in-process (no export job); used by the DXF page after a language switch. ``only_known`` leaves files
    whose language was never recorded alone (the page does not rewrite files it knows nothing about; the share does).
    Returns the relabelled keys.
    """
    from samcloud.dxf.jobs import exported_file_language

    directory = Path(project_dir)
    relabelled: list[str] = []
    for level in find_project_outputs(directory):
        if level.dxf is None or _has_clean_plan_cache(directory, level.key):
            continue
        recorded = exported_file_language(directory, level.dxf)
        if recorded == language or (only_known and recorded is None):
            continue
        if relabel_level_dxf(level, language):
            relabelled.append(level.key)
    return relabelled


def write_shared_edits(project_dir: Path | str, package_dir: Path | str, levels: list[Level]) -> dict[str, str]:
    """Write ``data/edits/<level_key>.json`` for every level with an assistant ``edits.json``; returns key -> package path.

    Only the ACTIVE edits with id, timestamp, ops, changes, provider and model: the user's prompt sentence and the chat
    (chat.json) are never shared.
    """
    from samcloud.dxf.assistant_hooks import shared_active_edits

    written: dict[str, str] = {}
    for level in levels:
        edits = shared_active_edits(project_dir, level.key)
        if edits is None:
            continue
        relative = f"data/edits/{level.key}.json"
        target = Path(package_dir) / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"version": 1, "level": level.key, "edits": edits}, ensure_ascii=False, separators=(",", ":")),
                          encoding="utf-8")
        written[level.key] = relative
    return written


def _generic_label(level: Level) -> dict[str, dict[str, str]]:
    """``label_i18n`` of the site and the whole building; storey names come from the user and stay as they are."""
    key = {("site", "Site"): "viewer.ifc.site", ("building", "building"): "ifc.card.building"}.get((level.key, level.label))
    return {"label_i18n": {code: _locale_text(code, key, level.label) for code in LANGUAGES}} if key else {}


def _copy_tree(source: Path, destination: Path) -> None:
    for path in source.rglob("*"):
        if path.is_file():
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)


def build_project_package(project_dir: Path | str, package_dir: Path | str, *, config: dict[str, Any],
                          progress_for_phase: Callable[[int], Callable[[float, str], None]], check: Callable[[], None],
                          max_points: int, converter: Path | None = None, photos: bool = False,
                          splat: str | Iterable[str] | None = None) -> dict[str, Any]:
    """Build the point cloud, DXF and IFC views for a project-share package; ``photos`` adds the pixelated photos, ``splat`` that splat file or those files."""
    directory, package = Path(project_dir), Path(package_dir)
    prepare = progress_for_phase(0)
    points, original = export.prepare_points(directory, max_points, prepare, check)
    check()
    octree = progress_for_phase(1)
    metadata = export.build_octree(points, package.parent / "work", package / "pc" / export.OCTREE_DIRECTORY, octree, check,
                                   encoding=str(config.get("octree_encoding", "BROTLI")), converter=converter)
    levels = find_project_outputs(directory)
    language = share_language()

    dxf_progress = progress_for_phase(2)
    # The DXF texts follow the app language: an export in another language is redone first (export step only).
    if any(level.dxf is not None for level in levels):
        dxf_progress(0.0, _text("share.project.dxf_language_export", "DXF in der App-Sprache neu exportieren"))
        if refresh_dxf_language(directory, levels, language):
            levels = find_project_outputs(directory)
        check()
    dxf_phase = _text("share.project.phase_dxf", "DXF aufbereiten")
    dxf_levels = [level for level in levels if level.dxf is not None]
    for index, level in enumerate(dxf_levels, start=1):
        check()
        target = package / "data" / "dxf" / f"{level.key}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        data = dxf_to_json(level.dxf)
        add_dxf_languages(directory, level, data)
        target.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        dxf_progress(index / len(dxf_levels), dxf_phase)
    if not dxf_levels:
        dxf_progress(1.0, dxf_phase)

    ifc_phase = _text("share.project.phase_ifc", "IFC aufbereiten")
    ifc_progress = progress_for_phase(3)
    ifc_levels = [level for level in levels if level.ifc_dir is not None]
    for index, level in enumerate(ifc_levels, start=1):
        check()
        target = package / "data" / "ifc" / level.key
        target.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(level.ifc_dir / "model.glb", target / "model.glb")
        (target / "view.json").write_text(json.dumps(ifc_view_json(level.key, level.ifc_dir, language), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        ifc_progress(index / len(ifc_levels), ifc_phase)
    if not ifc_levels:
        ifc_progress(1.0, ifc_phase)

    assemble = progress_for_phase(4)
    export.assemble_package(directory, package / "pc", points=points, original_points=original, metadata=metadata, progress=assemble, register=True)
    overlay = ifc_overlay_json(directory, language)
    pc_index = package / "pc" / "index.html"
    if overlay is not None and pc_index.is_file():
        overlay_path = package / "pc" / "data" / "ifc_overlay.json"
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        overlay_path.write_text(json.dumps(overlay, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        _copy_pc_ifc_loader(package)
        _add_ifc_overlay_markup(pc_index, overlay)
    _copy_tree(PROJECT_TEMPLATE_DIRECTORY, package)
    for page in PROJECT_TEMPLATE_DIRECTORY.glob("*.html"):
        export.set_start_language(package / page.name, language)
    for name in _THREE_FILES:
        target = package / "lib" / "three" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(THREE_ASSETS / name, target)
    splat_info = None
    if splat:
        from samcloud.share.splat import add_splat

        splat_info = add_splat(directory, package / "splat", splat, limit=config.get("max_file_bytes"), register=True, check=check)
    edit_files = write_shared_edits(directory, package, levels)
    document = export._load_project(directory)
    name = str(document.get("project", {}).get("name") or directory.name)
    view_names = [name for name, present in (("dxf", dxf_levels), ("pc", True), ("ifc", ifc_levels), ("splat", splat_info)) if present]
    level_rows = [{"key": level.key, "label": level.label, **_generic_label(level),
                   "dxf": f"data/dxf/{level.key}.json" if level.dxf else None,
                   "ifc": f"data/ifc/{level.key}/" if level.ifc_dir else None,
                   **({"edits": edit_files[level.key]} if level.key in edit_files else {})} for level in levels]
    project_data = {"version": 1, "name": name, "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                    "lang": language, "generator": "SAMcloud", "points": len(points), "views": view_names,
                    "default_level": next((level.key for level in levels if level.key == "site"), levels[0].key if levels else "site"),
                    "levels": level_rows}
    (package / "data" / "project.json").write_text(json.dumps(project_data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    result: dict[str, Any] = {"points": len(points), "views": view_names, "levels": [level.key for level in levels]}
    if splat_info:
        result["splat"] = splat_info
    if photos:
        from samcloud.share.photos import add_photos

        result["photos"] = add_photos(directory, package, [level.key for level in ifc_levels], progress_for_phase(5), check)
    problems = export.scan_package(package)
    if problems:
        raise RuntimeError(_text("share.project.privacy_failed", "Datenschutzprüfung fehlgeschlagen: {problems}", problems="; ".join(problems[:5])))
    return result
