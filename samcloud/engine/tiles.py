# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""How an image is split for SAM3 (used by sam_labeler.py and the time estimate; loads no model)."""

import math

WHOLE_IMAGE = 1.5     # images up to so many tile lengths stay in one piece
WHOLE_MEASURED = 2.0  # the same for the classification of 360 faces and indoor photos


def whole_image_limit(capture_type, class_set):
    """Outdoor photos of a drone or camera, finished masks and laser scans were not measured in larger pieces."""
    return WHOLE_MEASURED if capture_type == "panorama_360" or class_set == "indoor" else WHOLE_IMAGE


def compute_tile_starts(dim, tile, min_overlap_frac=0.2):
    """
    Returns (starts, tile_size) for one dimension (width or height).

    If the image is smaller than or equal to one tile, returns a single
    tile spanning the whole dimension.

    Otherwise, computes the minimum number of tiles needed so that overlap
    between neighbours is at least min_overlap_frac of the tile size, then
    spaces that many tiles EVENLY from 0 to (dim - tile). Because the tile
    count is rounded up, the actual overlap ends up slightly larger than
    the minimum instead of leaving a smaller, unevenly-sized last tile.
    """
    if dim <= 0 or tile <= 0:
        raise ValueError("dim and tile must be positive")
    if not 0 <= min_overlap_frac < 1:
        raise ValueError("min_overlap_frac must be in [0, 1)")

    if dim <= tile:
        return [0], dim

    stride_max = tile * (1.0 - min_overlap_frac)
    n_tiles = max(2, math.ceil((dim - tile) / stride_max) + 1)

    if n_tiles == 2:
        starts = [0, dim - tile]
    else:
        step = (dim - tile) / (n_tiles - 1)
        starts = [round(i * step) for i in range(n_tiles)]

    # de-duplicate in case rounding collapsed two starts onto each other
    starts = sorted(set(starts))
    starts[0] = 0
    starts[-1] = dim - tile
    return starts, tile


def iter_tiles(width, height, tile_size, min_overlap_frac=0.2):
    """Yields (x0, y0, x1, y1) boxes covering the full image, no leftovers."""
    xs, tile_w = compute_tile_starts(width, tile_size, min_overlap_frac)
    ys, tile_h = compute_tile_starts(height, tile_size, min_overlap_frac)
    for y0 in ys:
        for x0 in xs:
            yield x0, y0, x0 + tile_w, y0 + tile_h


def effective_tile_size(width, height, tile_size, whole=WHOLE_IMAGE):
    """Use one tile for images up to ``whole`` times a tile (1.5: 1512 px at 1008; 2.0: 2016 px, see whole_image_limit).

    SAM3 runs at a 644 px canvas anyway. Measured on 8 indoor cube faces of 1920 px (RTX 4090, 2026-12-27): one piece
    takes 3.6 s, nine tiles take 32 s and cut doors and cupboards at the tile edges. Larger photos (drones) keep their
    tiles, thin structures would be lost.
    """
    longest = max(int(width), int(height))
    return longest if longest <= whole * int(tile_size) else int(tile_size)
