# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Reading project photos the way COLMAP does: the stored pixels, without applying the EXIF orientation.

Camera models, poses and privacy masks all refer to the stored pixels. ``cv2.imread`` turns a photo by its EXIF
orientation, so a mask or a projected point would land in the wrong place on a portrait phone photo.
"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# EXIF orientation -> (mirrored left-right first, then quarter turns counter-clockwise) until the picture is upright
UPRIGHT = {1: (False, 0), 2: (True, 0), 3: (False, 2), 4: (True, 2), 5: (True, 1), 6: (False, 3), 7: (True, 3), 8: (False, 1)}


def decode_stored(data: bytes) -> np.ndarray | None:
    """BGR pixels of an encoded image as stored in the file (``None`` when it is not an image)."""
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)


def read_stored(path: Path | str) -> np.ndarray | None:
    """Like ``cv2.imread(path)``, but never turned by the EXIF orientation."""
    try:
        return decode_stored(Path(path).read_bytes())
    except OSError:
        return None


def exif_orientation(data: bytes) -> int:
    """EXIF orientation 1-8 of an encoded image (1 = upright, also without or with unreadable EXIF)."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            value = image.getexif().get(0x0112, 1)
    except (OSError, ValueError, SyntaxError):
        return 1
    return value if value in UPRIGHT else 1


def turn_upright(pixels: np.ndarray, orientation: int) -> np.ndarray:
    """Stored pixels as a viewer shows them (a detector finds persons and text best that way)."""
    mirrored, turns = UPRIGHT[orientation]
    return np.ascontiguousarray(np.rot90(pixels[:, ::-1] if mirrored else pixels, turns))


def turn_back(pixels: np.ndarray, orientation: int) -> np.ndarray:
    """Exact inverse of :func:`turn_upright`, e.g. for the mask found on the upright picture."""
    mirrored, turns = UPRIGHT[orientation]
    stored = np.rot90(pixels, -turns)
    return np.ascontiguousarray(stored[:, ::-1] if mirrored else stored)
