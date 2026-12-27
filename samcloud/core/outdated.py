# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Results of an earlier camera alignment that still lie in a project: marked, so that nobody mixes them with the new one.

A marker lies beside the result and is removed by the step that writes the result again.
"""

from __future__ import annotations

from pathlib import Path

MARKERS = {"dense": "cloud_outdated.txt", "classified": "outdated.txt", "depth": "outdated.txt"}
UNFINISHED = "unfinished"  # first word of the dense marker while dense/images and dense/sparse are being replaced


def _marker(products: Path, part: str) -> Path:
    return Path(products) / part / MARKERS[part]


def mark_outdated(products: Path) -> None:
    """The cameras change now: the dense cloud, the classified cloud and the depth points belong to the old ones."""
    (Path(products) / "dense").mkdir(parents=True, exist_ok=True)
    for part in MARKERS:
        if (Path(products) / part).is_dir():
            text = f"{UNFINISHED}: the cameras are being replaced.\n" if part == "dense" else "Made with the cameras of an older alignment.\n"
            _marker(products, part).write_text(text, encoding="utf-8")


def cameras_replaced(products: Path) -> None:
    """dense/images and dense/sparse are complete again; only the cloud is still the old one."""
    (Path(products) / "dense").mkdir(parents=True, exist_ok=True)
    _marker(products, "dense").write_text("The cameras changed after the dense cloud was made.\n", encoding="utf-8")


def is_outdated(products: Path, part: str) -> bool:
    return _marker(products, part).is_file()


def cameras_unfinished(products: Path) -> bool:
    try:
        return _marker(products, "dense").read_text(encoding="utf-8").startswith(UNFINISHED)
    except OSError:
        return False


def clear_outdated(products: Path, part: str) -> None:
    _marker(products, part).unlink(missing_ok=True)
