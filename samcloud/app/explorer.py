# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Server-local file reveal in the system file manager and loopback client checks."""

from __future__ import annotations

import ipaddress
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

from nicegui import ui

from samcloud.acquisition.scan import is_scan
from samcloud.scan import status as scan_status


def is_loopback_host(host: str | None) -> bool:
    """Return whether ``host`` refers to the local loopback interface."""
    if not host:
        return False
    cleaned = host.strip()
    if cleaned.lower() == "localhost":
        return True
    cleaned = cleaned.split("%", 1)[0]
    try:
        address = ipaddress.ip_address(cleaned)
    except ValueError:
        return False
    if getattr(address, "ipv4_mapped", None) is not None:
        address = address.ipv4_mapped
    return address.is_loopback


def is_local_client(client: Any = None) -> bool:
    """Return whether the NiceGUI client runs on the same machine as the server."""
    if client is None:
        try:
            client = ui.context.client
        except Exception:
            return False
    if client is None:
        return False
    request = getattr(client, "request", None)
    checks: list[bool] = []
    if request is not None:
        headers = getattr(request, "headers", None)
        if headers:
            forwarded = headers.get("x-forwarded-for")
            if forwarded:
                checks.append(is_loopback_host(forwarded.split(",", 1)[0]))
        peer = getattr(request, "client", None)
        host = getattr(peer, "host", None)
        if host is not None:
            checks.append(is_loopback_host(str(host)))
    ip = getattr(client, "ip", None)
    if ip is not None:
        checks.append(is_loopback_host(str(ip)))
    return bool(checks) and all(checks)


def exported_las_path(project_directory: Path | None, project: Mapping[str, Any] | None) -> Path | None:
    """Return the completed manual LAS/LAZ export file inside ``project_directory``, if it exists."""
    if project_directory is None or project is None:
        return None
    root = Path(project_directory).resolve()
    if is_scan(project):
        folder, full = scan_status.full_cloud(root)
        if folder is None or full.get("state") != "complete":
            return None
        resolved_folder = folder.resolve()
        if not resolved_folder.is_relative_to(root):
            return None
        files = full.get("files")
        if isinstance(files, Mapping):
            for name in sorted(files):
                candidate = (resolved_folder / str(name)).resolve()
                if candidate.is_relative_to(resolved_folder) and candidate.is_file():
                    return candidate
        for candidate in sorted(resolved_folder.glob("*.laz")):
            resolved = candidate.resolve()
            if resolved.is_relative_to(resolved_folder) and resolved.is_file():
                return resolved
        return None
    if (project.get("workflow") or {}).get("export") != "completed":
        return None
    output = (root / "products" / "classified" / "classified.las").resolve()
    return output if output.is_relative_to(root) and output.is_file() else None


def explorer_command(target: Path, *, platform: str | None = None) -> str | list[str] | None:
    """Build the command string (win32) or argument list (POSIX), without a shell, to reveal ``target``."""
    current_platform = sys.platform if platform is None else platform
    resolved = Path(target).resolve()
    if current_platform == "win32":
        return f'explorer.exe /select,"{resolved}"'
    folder = resolved if resolved.is_dir() else resolved.parent
    if current_platform == "darwin":
        return ["open", str(folder)]
    if current_platform.startswith("linux"):
        return ["xdg-open", str(folder)]
    return None


def show_in_explorer(target: Path) -> bool:
    """Reveal an existing file in the local file manager without blocking or raising on exit code 1."""
    resolved = Path(target).resolve()
    if not resolved.is_file():
        return False
    command = explorer_command(resolved)
    if command is None:
        return False
    subprocess.Popen(command)
    return True
