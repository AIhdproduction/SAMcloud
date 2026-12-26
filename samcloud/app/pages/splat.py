# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Gaussian splat page of a project that has the splat switched on."""

from __future__ import annotations

from nicegui import ui

from samcloud.app import splat_jobs
from samcloud.app.components.splat_section import render_splat_section
from samcloud.app.i18n import t
from samcloud.app.layout import render_page
from samcloud.app.state import state


def render() -> None:
    def content() -> None:
        project_dir = state.active_project_directory
        if project_dir is None or state.active_project() is None:
            ui.label(t("splat.no_project"))
        elif not splat_jobs.splat_visible(project_dir):
            ui.label(t("splat.off"))
            ui.link(t("nav.dense"), "/dense")
        else:
            render_splat_section(project_dir)

    render_page(t("nav.splat"), content, current_path="/splat", wide=True)
