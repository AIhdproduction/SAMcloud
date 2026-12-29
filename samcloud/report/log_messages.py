# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Known messages of a run (log warnings, notes of the collector, check reasons) as text keys of the protocol.

The log is written in one language, the protocol in the language of the reader. ``match`` finds the text key
(``msg.<key>`` in protocol.json) and its parameters; a message that is not listed stays as it is.
"""

from __future__ import annotations

import re

# step names of the log that differ from the step names of the run times
STEP_NAMES = {"3D line mapping": "3D lines", "Depth-Anything fill": "Depth fill", "Compact depth evidence": "Depth evidence",
              "Class profiles": "Class refinement"}
_STEPS = ("Indoor cleanup|Window filter|Class refinement|Point cleaning|Surface fusion|Plane filling|Superpoint voting|Ghost-layer "
          "cleanup|Mirror detection|Level fill|Depth prior|Photo pixelation|" + "|".join(STEP_NAMES))

_PATTERNS = [(key, re.compile(pattern, re.DOTALL)) for key, pattern in (
    # steps of the run
    ("step_skipped", rf"WARNING: (?P<step>{_STEPS})(?: \(\w+\))? (?:was|were) skipped: (?P<error>.*)"),
    ("step_failed", rf"WARNING: (?P<step>{_STEPS}) failed: (?P<error>.*)"),
    ("environment_step", r"WARNING \[Umgebungsmodell\] (?P<env>\w+): (?P<error>.*)"),
    ("environment_failed", r"WARNING: Umgebungsmodell konnte nicht erstellt werden: (?P<error>.*)"),
    ("profiles_ignored", r"WARNING: Class profiles ignored \((?P<error>.*)\)"),
    # alignment
    ("panoramas_jumped", r"WARNING: (?P<count>\d+) panoramas jumped to another place \((?P<first>\d+)-(?P<last>\d+)\)\. Placing them again\."),
    ("panoramas_apart", r"WARNING: (?P<count>\d+) panoramas seem to lie apart from the rest of their video\..*"),
    ("panoramas_not_placed", r"WARNING: The panoramas could not be placed again: (?P<error>.*)"),
    ("panoramas_stay", r"WARNING: The (?P<count>\d+) panoramas stand at the same place without their loops, (?P<jumps>\d+) of them after a large jump\. The old model stays\."),
    ("repair_rejected", r"WARNING: Repair rejected, the old model stays: .*"),
    ("no_cuda_loops", r"WARNING: No CUDA device: places the recording comes back to are not recognised\."),
    ("plane_differs", r"WARNING: Sparse horizontal plane differs from gravity-aligned Z by (?P<angle>[\d.]+) degrees\."),
    ("plane_small", r"WARNING: Largest horizontal plane is too small \((?P<count>\d+) of (?P<total>\d+) points\); .*"),
    ("plane_none", r"WARNING: No horizontal plane found in the sparse points; .*"),
    ("plane_disagrees", r"WARNING: The horizontal plane disagreed with the camera axes by (?P<angle>[\d.]+) degrees; .*"),
    ("gravity_failed", r"WARNING: Camera gravity alignment failed, the model keeps its orientation: (?P<error>.*)"),
    ("straighten_failed", r"WARNING: Straightening failed, the model keeps its orientation: (?P<error>.*)"),
    ("tie_pass_skipped", r"WARNING: Tie point filtering pass (?P<count>\d+) was skipped because it is too destructive\."),
    ("tie_pass_not_used", r"WARNING: Bundle adjustment pass (?P<count>\d+) was not used: camera extent changed from (?P<before>[\d.]+) to (?P<after>[\d.]+)\."),
    ("siftgpu", r"WARNING: SiftGPU was chosen\. .*"),
    ("pooling", r"WARNING: COLMAP rejected domain-size pooling; .*"),
    ("priors_incomplete", r"WARNING: GPS pose priors are incomplete; using the incremental mapper\."),
    # coordinates and scale
    ("gps_missing", r"WARNING: The photos contain no GPS; .*"),
    ("gps_unusable", r"WARNING: The GPS of the photos is unusable: (?P<count>\d+) photos share (?P<positions>\d+) positions within (?P<metres>[\d.]+) m; .*"),
    ("tags_failed", r"WARNING: AprilTag scaling failed, model stays unscaled: (?P<error>.*)"),
    ("gps_georeference", r"WARNING: Could not create GPS georeference: (?P<error>.*)"),
    ("height_skipped", r"WARNING: Quick height correction was skipped: (?P<error>.*)"),
    ("height_failed", r"WARNING: Quick height correction could not be applied: (?P<error>.*)"),
    ("checkpoints_failed", r"WARNING: Pre-GCP checkpoint evaluation failed: (?P<error>.*)"),
    ("control_unreadable", r"WARNING: Automatic control points skipped: cannot read (?P<file>[^:]+): (?P<error>.*)"),
    ("rtk_ignored", r"WARNING: RTK was requested, but .*; control points use standard-GPS accuracy\."),
    ("local_crs_gps", r"(?:WARNING: )?Lokale Koordinaten sind nur für AprilTag-Projekte ohne GPS möglich\.?"),
    # dense cloud, splat, storage
    ("maps_other_size", r"WARNING: (?P<count>\d+) of (?P<total>\d+) depth and normal maps were computed at another size than (?P<size>\d+)px\. .*"),
    ("map_again", r"WARNING: Incomplete map is computed again: (?P<file>.*)"),
    ("gpu_full", r"WARNING: The GPU memory was full for a moment: (?P<count>\d+) depth and normal maps of (?P<views>\d+) views are missing\. .*"),
    ("views_left_out", r"WARNING: (?P<count>\d+) of (?P<total>\d+) views have no depth map and are left out of the dense cloud: (?P<names>.*)"),
    ("views_without_map", r"WARNING: (?P<count>\d+) of (?P<total>\d+) views have no depth map\."),
    ("splat_missing", r"WARNING: The splat was not created; the point cloud is not affected(?:\s.*|$)"),
    ("splat_failed", r"WARNING: The splat step could not run: (?P<error>.*)"),
    ("splat_eye_level", r"WARNING: The splat keeps its old eye level and start views; the point cloud is not affected\."),
    ("storage_skipped", r"WARNING: Storage compaction was skipped: (?P<error>.*)"),
    ("recordings_unchecked", r"WARNING: reports/capture_sources\.json is missing; .*"),
    # notes of the protocol itself
    ("metric_failed", r"WARNING: metric '(?P<name>[^']*)' failed: (?P<error>.*)"),
    ("no_sparse_model", r"WARNING: no sparse model found, alignment metrics not recorded"),
    ("sparse_unreadable", r"alignment: sparse model unreadable \((?P<error>.*)\)"),
    ("overlap_failed", r"overlap: not computed \((?P<error>.*)\)"),
    ("names_unknown", r"alignment: unregistered image names unknown \(input list missing\)"),
    ("scale_estimated", r"density rests on an ESTIMATED scale \(\+-(?P<percent>\d+)%\)"),
    ("density_failed", r"densify: density not computed \((?P<error>.*)\)"),
    ("histogram_failed", r"classification: confidence histogram not computed \((?P<error>.*)\)"),
    ("file_unreadable", r"(?P<file>[\w./-]+): unreadable \((?P<error>.*)\)"),
    ("file_unexpected", r"(?P<file>[\w./-]+): unexpected content type \w+"),
    # reasons of the control point check and of the image size
    ("few_pass_points", r"fewer than (?P<count>\d+) good pass points"),
    ("pass_rms", r"pass-point 3D RMS exceeds the warning threshold"),
    ("control_error", r"control-point 3D error exceeds the blunder threshold: (?P<names>.*)"),
    ("adjustment_not_used", r"(?:WARNING: The control point )?adjustment (?:was )?not used: camera extent changed from (?P<before>[\d.]+) to (?P<after>[\d.]+)\.?"),
    ("manual_seeds", r"manual seeds needed"),
    ("target_search", r"Searching the photos for targets: (?P<count>\d+) of (?P<total>\d+)\.?"),
    ("target_search_failed", r"(?:WARNING: )?The search for targets in the photos failed: .*"),
    ("targets_gps", r"Targets in the whole photos: (?P<count>\d+) of (?P<total>\d+) control points found\.?"),
    ("targets_gps_none", r"Targets in the whole photos: no arrangement fits the control points clearly.*"),
    ("gps_contradicts", r"The GPS of the photos contradicts itself by (?P<metres>[\d.]+) m; only the control points place the model\.?"),
    ("three_points", r"(?:WARNING: )?Only 3 control points place the model; without a fourth one there is no check\.?"),
    ("targets_wait", r"The photos have no usable GPS; the control points found in the photos wait for confirmation\.?"),
    ("few_projections", r"too few projections"),
    ("marker_rms", r"marker reprojection RMS is too high"),
    ("point_outlier", r"Ausreisser: weicht (?P<metres>[\d.]+) m vom gemeinsamen Versatz der übrigen Passpunkte ab .*"),
    ("target_not_found", r"Target nicht erkannt – Punkt wird nicht verwendet"),
    ("target_manual", r"kein Target erkannt – bitte manuell setzen"),
    ("dense_size_kept", r"Dense size (?P<size>\d+)px kept from the run that was started \((?P<count>\d+) depth and normal maps are there, (?P<missing>\d+) are missing\)\.?"),
    ("dense_size_unread", r"Dense size (?P<size>\d+)px because the first image header could not be read\.?"),
)]


def match(text: str) -> tuple[str, dict[str, str]] | None:
    """(key, parameters) of a known message, else None."""
    for key, pattern in _PATTERNS:
        if found := pattern.fullmatch(text.strip()):
            return key, found.groupdict()
    return None


def keys() -> list[str]:
    return [key for key, _ in _PATTERNS]
