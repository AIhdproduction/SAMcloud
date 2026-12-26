# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Dense cloud inspection and semantic class controls."""

import json
import logging
import re
from pathlib import Path

from nicegui import ui

from samcloud.app.components.splat_section import render_splat_switch
from samcloud.app.i18n import t, translate_or
from samcloud.app.layout import render_page
from samcloud.app.pointcloud_viewer import default_class_colors, render_pointcloud_viewer
from samcloud.app.state import state
from samcloud.classification.custom import cloud_classes, project_classes_path
from samcloud.share.ui import render_share_button
from samcloud.classification.service import class_default_colors, class_las_codes



_COLOR_INPUT_STYLE = """
<style>
.sam-class-color input.q-field__native { color:transparent!important; caret-color:transparent!important; pointer-events:none; }
</style>
"""


def render() -> None:
    """Render RGB/classification mode and per-class visibility controls."""
    def content() -> None:
        ui.add_head_html(_COLOR_INPUT_STYLE)
        project = state.active_project()
        if project is None:
            ui.label(t("dense.no_project"))
            return
        class_set = project["settings"].get("classification", {}).get("class_set", "outdoor")
        config = _class_config()
        classes = config[class_set]
        color_hexes = _class_color_hexes(project, len(classes) + 1, class_set, config)
        las_codes = class_las_codes(class_set, config)
        labels = [t("classes.Unknown / noise"), *[_class_label(name) for name in classes]]
        class_names_de = config.get("labels_de", {}).get(class_set) or labels
        instance_labels_de = config.get("instance_labels_de", {})
        fine_term_names_de = _fine_term_names_de(_fine_labels_path(project), config)
        with ui.column().classes("w-full gap-4"):
            with ui.card().classes("w-full"):
                with ui.row().classes("items-center gap-3"):
                    ui.label(t("dense.viewer_title")).classes("text-lg font-medium")
                    try:
                        render_share_button(state.active_project_directory, project)
                    except Exception:  # sharing is optional and must never break the viewer page
                        logging.getLogger(__name__).exception("share button unavailable")
                render_pointcloud_viewer(
                    "dense",
                    title=t("dense.viewer_title"),
                    class_colors=[_hex_to_rgb(color) for color in color_hexes],
                    class_labels=[
                        f"{las_codes[class_id]}: {label}"
                        for class_id, label in enumerate(labels)
                    ],
                    class_names_de=class_names_de,
                    instance_labels_de=instance_labels_de if isinstance(instance_labels_de, dict) else {},
                    fine_term_names_de=fine_term_names_de,
                    marker_endpoint="/api/apriltags/markers",
                )
            render_splat_switch(state.active_project_directory, project)
            with ui.card().classes("w-full"):
                ui.label(t("dense.classes.title")).classes("text-lg font-medium")
                ui.label(t("dense.classes.description")).classes("sam-muted")
                visibility = [True] * len(labels)
                visibility_controls = []

                def apply_visibility() -> None:
                    ui.run_javascript(
                        "window.samcloudPointCloudViewers?.['sam-cloud-dense']?.setClassVisibility("
                        + json.dumps(visibility)
                        + ");"
                    )

                def set_visibility(values: list[bool]) -> None:
                    visibility[:] = values
                    for control, is_visible in zip(visibility_controls, visibility):
                        control.value = is_visible
                    apply_visibility()

                with ui.column().classes("w-full gap-2"):
                    for class_id, label in enumerate(labels):
                        with ui.row().classes("items-center w-full gap-3"):
                            visibility_control = ui.checkbox(
                                f"{las_codes[class_id]}: {label}",
                                value=True,
                                on_change=lambda event, index=class_id: _set_class_visibility(
                                    visibility, index, event.value, apply_visibility
                                ),
                            ).classes("w-72")
                            visibility_controls.append(visibility_control)
                            ui.button(
                                t("dense.classes.isolate"),
                                on_click=lambda index=class_id: set_visibility(
                                    [item == index for item in range(len(labels))]
                                ),
                            ).props("outline dense")
                            ui.color_input(
                                t("dense.classes.color"),
                                value=color_hexes[class_id],
                                preview=True,
                                on_change=lambda event, index=class_id: _save_class_color(
                                    index, event.value, class_set, len(labels)
                                ),
                            ).classes("w-40 sam-class-color")
                with ui.row().classes("gap-2"):
                    ui.button(t("dense.classes.show_all"), on_click=lambda: set_visibility([True] * len(labels)))
                    ui.button(t("dense.classes.hide_all"), on_click=lambda: set_visibility([False] * len(labels))).props(
                        "outline"
                    )
                ui.button(
                    t("dense.classes.restore_colors"),
                    on_click=lambda: _restore_default_colors(class_set, len(labels)),
                ).props("outline")

    render_page(t("dense.page_title"), content, current_path="/dense", wide=True)


def _class_label(name: str) -> str:
    """Display name of one configured class (translated when known, else its title-cased prompt head)."""
    base = name.split(",")[0]
    return translate_or(f"classes.{base}", base.title())


def _fine_labels_path(project: dict):
    """Path of the fine-term vocabulary next to the classified cloud (may not exist)."""
    directory = state.active_project_directory
    return None if directory is None else Path(directory) / "products" / "classified" / "fine_labels.json"


def _fine_term_names_de(path, config: dict) -> list[str]:
    """German names aligned with the fine_term property (index 0 = none); [] without a vocabulary."""
    try:
        labels = json.loads(Path(path).read_text(encoding="utf-8")).get("labels") if path else None
    except (OSError, ValueError, TypeError):
        return []
    if not isinstance(labels, list):
        return []
    german = config.get("instance_labels_de")
    german = german if isinstance(german, dict) else {}
    aliases = config.get("instance_label_aliases")
    aliases = aliases if isinstance(aliases, dict) else {}
    names = [""]
    for label in labels:
        english = str(label)
        key = aliases.get(english, english)
        names.append(str(german.get(key) or german.get(english) or english))
    return names


def _class_config() -> dict:
    """classes.json of the open project (its own when customised, else the global one)."""
    return cloud_classes(state.active_project_directory)


def _set_class_visibility(
    visibility: list[bool], class_id: int, value: bool | None, apply_visibility
) -> None:
    """Update one temporary viewer visibility toggle."""
    visibility[class_id] = bool(value)
    apply_visibility()


def _default_color_hexes(count: int, class_set: str | None = None, config: dict | None = None) -> list[str]:
    """classes.json colours (Nomivox) when defined, else the Cyclone-style palette."""
    configured = class_default_colors(class_set, config if config is not None else _class_config()) if class_set else None
    if configured is not None and len(configured) == count:
        return configured
    return [_rgb_to_hex(color) for color in default_class_colors(count)]


def _class_color_hexes(project: dict, count: int, class_set: str | None = None, config: dict | None = None) -> list[str]:
    """Return saved class colors or the default palette."""
    defaults = _default_color_hexes(count, class_set, config)
    saved = project.get("settings", {}).get("classification", {}).get("class_colors", {})
    if not isinstance(saved, dict):
        return defaults
    return [
        saved.get(str(index), defaults[index])
        if _is_hex_color(saved.get(str(index), defaults[index]))
        else defaults[index]
        for index in range(count)
    ]


def _save_class_color(class_id: int, color: str | None, class_set: str, count: int) -> None:
    """Persist one class color and update the open dense viewer immediately."""
    if not _is_hex_color(color):
        ui.notify(t("dense.classes.invalid_color"), type="negative")
        return
    project_directory = state.active_project_directory
    if project_directory is None:
        return
    project = state.projects.load(project_directory)
    classification = project.setdefault("settings", {}).setdefault("classification", {})
    colors = classification.setdefault("class_colors", {})
    colors[str(class_id)] = color.upper()
    state.projects.save(project_directory, project)
    palette = [_hex_to_rgb(value) for value in _class_color_hexes(project, count, class_set)]
    ui.run_javascript(
        "window.samcloudPointCloudViewers?.['sam-cloud-dense']?.setClassColors("
        + json.dumps(palette)
        + ");"
    )


def _restore_default_colors(class_set: str, count: int) -> None:
    """Remove project-specific overrides and reload the standard palette."""
    project_directory = state.active_project_directory
    if project_directory is None:
        return
    project = state.projects.load(project_directory)
    project.setdefault("settings", {}).setdefault("classification", {}).pop("class_colors", None)
    state.projects.save(project_directory, project)
    palette = [_hex_to_rgb(value) for value in _default_color_hexes(count, class_set)]
    ui.run_javascript(
        "window.samcloudPointCloudViewers?.['sam-cloud-dense']?.setClassColors("
        + json.dumps(palette)
        + ");"
    )
    ui.navigate.to("/dense")


def _is_hex_color(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", value) is not None


def _hex_to_rgb(value: str) -> list[int]:
    return [int(value[index : index + 2], 16) for index in (1, 3, 5)]


def _rgb_to_hex(value: list[int]) -> str:
    return "#" + "".join(f"{channel:02X}" for channel in value)
