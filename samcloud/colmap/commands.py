# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Build explicit COLMAP commands for each workflow stage."""

from __future__ import annotations

from pathlib import Path


def dense_commands(colmap: str, images: Path, sparse_model: Path, dense_output: Path, gpu: bool) -> list[list[str]]:
    """Return the commands for image undistortion, dense stereo, and fusion."""
    gpu_value = "1" if gpu else "0"
    return [
        [colmap, "image_undistorter", "--image_path", str(images), "--input_path", str(sparse_model),
         "--output_path", str(dense_output), "--output_type", "COLMAP"],
        [colmap, "patch_match_stereo", "--workspace_path", str(dense_output),
         "--PatchMatchStereo.geom_consistency", "1", "--PatchMatchStereo.gpu_index", gpu_value],
        [colmap, "stereo_fusion", "--workspace_path", str(dense_output),
         "--output_path", str(dense_output / "fused.ply")],
    ]
