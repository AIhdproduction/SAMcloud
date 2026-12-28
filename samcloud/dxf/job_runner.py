# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Subprocess runner for DXF jobs with cooperative cancellation and process termination."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

from samcloud.core.paths import PROJECT_ROOT
from samcloud.core.processes import pid_reused, process_started
from samcloud.dxf.jobs import replace_with_retry

_WINDOWS_NO_CONSOLE = 0x08000000
# Job actions that write DXF files; they always get the DXF text language (``--lang``).
LANGUAGE_ACTIONS = frozenset({"export", "run_all"})


def dxf_text_language() -> str | None:
    """The UI language the DXF texts are written in ("de" / "en"), None when it cannot be determined."""
    from samcloud.dxf.text_language import current_dxf_language

    return current_dxf_language()


def is_process_alive(pid: int) -> bool:
    """Check whether a process with the given PID is still active without psutil."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            # tasklist answers in the console code page (e.g. cp850 "ausgefhrt"): decode leniently, the PID is ASCII
            result = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            return str(pid) in (result.stdout or "")
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


class DxfJobRunner:
    """Manages execution and lifecycle of DXF subprocess jobs for a single project."""

    def __init__(self, project_dir: Path | str) -> None:
        self.project_dir = Path(project_dir).resolve()
        self._process: subprocess.Popen[str] | None = None

    @property
    def dxf_directory(self) -> Path:
        return self.project_dir / "products" / "dxf"

    @property
    def status_file(self) -> Path:
        return self.dxf_directory / "job_status.json"

    @property
    def cancel_flag(self) -> Path:
        return self.dxf_directory / "cancel.flag"

    @property
    def log_file(self) -> Path:
        return self.dxf_directory / "job.log"

    def is_running(self) -> bool:
        """Return True if a DXF job subprocess is actively executing."""
        if self._process is not None:
            if self._process.poll() is None:
                return True
            self._process = None
        current_status = self.status()
        return current_status.get("state") == "running" and self._recorded_pid(current_status) is not None

    @staticmethod
    def _recorded_pid(status: dict[str, Any]) -> int | None:
        """The pid of the status file while the job itself still has it."""
        pid = status.get("pid")
        if isinstance(pid, int) and (process_started(pid) is not None or is_process_alive(pid)):
            if not pid_reused(pid, status.get("started"), status.get("pid_started_at")):
                return pid
        return None

    def status(self) -> dict[str, Any]:
        """Return the current parsed job_status.json payload or idle defaults."""
        if not self.status_file.is_file():
            return {
                "action": "",
                "state": "idle",
                "fraction": 0.0,
                "stage": "",
                "message": "",
                "started": "",
                "finished": None,
                "pid": None,
            }
        try:
            data = json.loads(self.status_file.read_text(encoding="utf-8"))
            if data.get("state") == "running" and self._process is not None:
                code = self._process.poll()
                if code is not None:
                    data["state"] = "cancelled" if code == 2 else ("done" if code == 0 else "failed")
                    data["finished"] = datetime.now(timezone.utc).isoformat()
            return data
        except Exception:
            return {
                "action": "",
                "state": "unknown",
                "fraction": 0.0,
                "stage": "Reading status failed",
                "message": "",
                "started": "",
                "finished": None,
                "pid": None,
            }

    def start(
        self,
        action: str,
        las: Path | str,
        level: str | None = None,
        mode: str | None = None,
        source: str | None = None,
        variant: str | None = None,
        force: bool = False,
        language: str | None = None,
        assistant: bool = False,
        ai_review: bool | None = None,
        ai_provider: str | None = None,
        ai_model: str | None = None,
        ai_review_fresh: bool | str = False,
        refresh_levels: bool = False,
        ai_second_pass: str | None = None,
    ) -> subprocess.Popen[str]:
        """Launch a background DXF job subprocess with sys.executable (only one at a time).

        Export actions (``LANGUAGE_ACTIONS``) always pass ``--lang``: ``language`` or the current UI language.
        ``assistant`` (export only) passes ``--assistant``: the AI assistant's export after accept / undo, which exports
        a stale cached plan as it is instead of failing.
        ``ai_review`` (run_all only) passes ``--ai-review 1|0``: the automatic AI review on / off for this run; None keeps
        the user's AI settings (the default for the page and the automatic stage). ``ai_provider`` / ``ai_model``
        (run_all only) fix the review's provider / model for this run (``--ai-provider`` / ``--ai-model``); without them
        the project's ``settings.workflow.ai_review`` or the global AI settings decide. ``ai_review_fresh`` (run_all only)
        passes ``--ai-review-fresh 1``: undo the earlier automatic-review edits first and ignore the review stamp
        ("open": continue the last review with the elements it left open).
        ``refresh_levels`` (run_all only) passes ``--refresh-levels``: detect stale storeys again before the computation.
        ``ai_second_pass`` (run_all only, "reviewed" / "open") passes ``--ai-second-pass``: the automatic export's extra
        pass of a level reuses the AI co-decision answers of the first one and does not repeat a finished review.
        """
        if self.is_running():
            raise RuntimeError(f"A DXF job is already running for project '{self.project_dir.name}'")

        if self.cancel_flag.exists():
            try:
                self.cancel_flag.unlink()
            except OSError:
                pass

        command = [
            sys.executable,
            "-m",
            "samcloud.dxf.jobs",
            str(action),
            "--project",
            str(self.project_dir),
            "--las",
            str(Path(las).resolve()),
        ]
        if level is not None:
            command.extend(["--level", str(level)])
        if mode is not None:
            command.extend(["--mode", str(mode)])
        if source is not None:
            command.extend(["--source", str(source)])
        if variant is not None:
            command.extend(["--variant", str(variant)])
        if force:
            command.append("--force")
        if assistant and str(action) == "export":
            command.append("--assistant")
        if ai_review is not None and str(action) == "run_all":
            command.extend(["--ai-review", "1" if ai_review else "0"])
        if ai_provider and str(action) == "run_all":
            command.extend(["--ai-provider", str(ai_provider)])
        if ai_model is not None and str(action) == "run_all":
            command.extend(["--ai-model", str(ai_model)])
        if ai_review_fresh and str(action) == "run_all":
            command.extend(["--ai-review-fresh", "open" if ai_review_fresh == "open" else "1"])
        if refresh_levels and str(action) == "run_all":
            command.append("--refresh-levels")
        if ai_second_pass and str(action) == "run_all":
            command.extend(["--ai-second-pass", str(ai_second_pass)])
        if str(action) in LANGUAGE_ACTIONS:
            text_language = language or dxf_text_language()
            if text_language is not None:
                command.extend(["--lang", str(text_language)])
        launched = time.time()
        command.extend(["--launched", repr(launched)])

        # Replace the previous job's final status before launching so pollers never mistake the
        # last run's "done" for the new job; the subprocess overwrites this as soon as it starts.
        self._write_status(
            {
                "action": str(action),
                "state": "running",
                "fraction": 0.0,
                "stage": "Starting",
                "message": "",
                "started": datetime.now(timezone.utc).isoformat(),
                "finished": None,
                "pid": None,
            }
        )

        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        log_handle = self.log_file.open("a", encoding="utf-8")
        try:
            self._process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=_WINDOWS_NO_CONSOLE if sys.platform == "win32" else 0,
            )
        finally:
            log_handle.close()

        return self._process

    def cancel(self) -> None:
        """Request cooperative cancellation, then terminate after 5 s and kill after another 5 s."""
        self.cancel_flag.parent.mkdir(parents=True, exist_ok=True)
        self.cancel_flag.write_text("cancel", encoding="utf-8")

        proc = self._process
        if proc is not None and proc.poll() is None:
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            self._process = None
        else:
            status = self.status()
            if status.get("state") == "running":
                pid = self._recorded_pid(status)
                if pid is not None:
                    start_time = time.monotonic()
                    while time.monotonic() - start_time < 5.0:
                        if not is_process_alive(pid):
                            break
                        time.sleep(0.2)
                    if is_process_alive(pid):
                        if sys.platform == "win32":
                            subprocess.run(["taskkill", "/PID", str(pid), "/T"], capture_output=True)
                            wait_start = time.monotonic()
                            while time.monotonic() - wait_start < 5.0:
                                if not is_process_alive(pid):
                                    break
                                time.sleep(0.2)
                            if is_process_alive(pid):
                                subprocess.run(["taskkill", "/F", "/PID", str(pid), "/T"], capture_output=True)
                        else:
                            try:
                                os.kill(pid, signal.SIGTERM)
                            except OSError:
                                pass
                            wait_start = time.monotonic()
                            while time.monotonic() - wait_start < 5.0:
                                if not is_process_alive(pid):
                                    break
                                time.sleep(0.2)
                            if is_process_alive(pid):
                                try:
                                    os.kill(pid, signal.SIGKILL)
                                except OSError:
                                    pass

        self.mark_cancelled()

    def mark_cancelled(self, pid: int | None = None) -> None:
        """Record a cancellation only for the job that was stopped."""
        current = self.status()
        if current.get("state") == "running" and (pid is None or current.get("pid") == pid):
            current["state"] = "cancelled"
            current["stage"] = "Cancelled"
            current["message"] = "Job was cancelled."
            current["finished"] = datetime.now(timezone.utc).isoformat()
            try:
                self._write_status(current)
            except Exception:
                pass

    def _write_status(self, payload: dict[str, Any]) -> None:
        """Atomically replace job_status.json."""
        self.status_file.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix="job_status_", suffix=".tmp", dir=self.status_file.parent)
        try:
            with open(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
            replace_with_retry(tmp_path, self.status_file)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    def log_tail(self, n: int = 50) -> list[str]:
        """Return the last n lines of products/dxf/job.log."""
        if not self.log_file.is_file():
            return []
        try:
            lines = self.log_file.read_text(encoding="utf-8", errors="replace").splitlines()
            return lines[-max(1, int(n)) :]
        except Exception:
            return []
