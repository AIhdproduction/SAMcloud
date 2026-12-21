# Example: 360 degree outdoor

[Back to the README](../../README.md#examples)

> **Example results follow — no processed dataset yet.**
> This page describes how a 360 degree outdoor capture is set up and processed.
> Images and measured results will be added once a real project has been
> processed.

## What this capture type is for

A 360 degree camera (Insta360) carried through an outdoor area records the
surroundings in every direction at once, for example along a street, through a
courtyard or around a building. SAMcloud treats it as the capture type
**360 degree camera / Insta360** with the **Outdoor** class set.

## Capturing and preparing the footage

- **Export from Insta360 Studio first.** SAMcloud accepts stitched 2:1
  equirectangular `.mp4` videos and `.jpg`/`.jpeg` panoramas, or both together.
  Raw `.insv` files are not supported, and a panorama whose aspect ratio is not
  2:1 is rejected.
- **Export horizon-levelled panoramas.** For such inputs SAMcloud derives
  gravity from the cubemap rig and rotates the sparse model so that up is `+Z`
  (`alignment.gravity_align_panorama: true` in `config/colmap.yml`).
- **Frame interval.** Video frames are extracted once per second by default
  (`acquisition.panorama.frame_interval_seconds: 1.0` in
  `config/defaults.yml`); the project dialog accepts other intervals from
  0.1 s.
- **Cubemap views.** Each panorama is split into six perspective cubemap views
  for COLMAP (face size `cubemap_face_size: 1232` px by default, capped at the
  native resolution). Extracted frames, cubemap views and a source manifest
  are stored below `inputs/`, and the capture settings are locked once these
  derived inputs exist.
- **Image GPS is not used.** Only the drone capture type reads GPS EXIF, so a
  360 reconstruction starts in a local frame with an arbitrary scale. Plan
  control points or AprilTags (below) if the result needs a measured scale or
  a coordinate system. Without them SAMcloud estimates the scale (see below).
- **Frame selection.** Besides one frame per interval, extraction keeps an
  extra frame whenever the view moved 2 % of the panorama width since the last
  kept frame (at most four per interval; the extra frames stop at 333 panoramas,
  2,000 cube faces).

## Project settings

- **Class set:** choosing the 360 capture type preselects **Indoor**; switch
  it to **Outdoor** in the project dialog. This also switches the AprilTag
  option off by default (it can be switched on again).
- **Classification engine:** SAM3 or **FlurSeg**, the project's own outdoor
  model (about 15x faster on the drone test, fixed 11 classes). The published
  SAM3/FlurSeg comparison was made on drone photos, see
  [FlurSeg](../../README.md#flurseg-outdoor-alternative-to-sam3). With SAM3,
  the outdoor classes can be adjusted when the project is created.
- **Scale and georeference:**
  - *Manual control points* (`after_alignment` mode): three or more points,
    each marked in at least two undistorted images, georeference the model.
    The printable 180 mm cross targets from the **Targets** page give clearly
    defined points to mark.
  - *AprilTags* (when switched on, non-GPS projects): 150 mm `tag36h11` tags
    give the metric scale; three or more non-collinear tags with surveyed
    centres give a full georeference. See
    [AprilTag scale and georeferencing](../apriltag_scale.md).
  - *Automatic control points* need image GPS and are therefore only available
    for drone projects.
  - *Estimated scale* (no control points, no AprilTags, no project scale): the
    run estimates metres from the camera height above the ground (about
    1.75 m) and from the size of the largest car, and uses the estimate only
    when at least two of these agree within 15 %. The estimate is marked
    "ESTIMATED" in the reports, IFC and DXF. See
    [Scale estimate](../scale_estimate.md).
  See [Targets, scale, and control points](../../README.md#targets-scale-and-control-points).

## Which pipeline steps apply

| Step | 360 outdoor |
|---|---|
| Alignment | Rig-aware matching of the cubemap faces (exhaustive for small sets, sequential otherwise), fixed cubemap intrinsics, gravity alignment |
| Dense stereo | 360 profile with `window_step: 2` (about 2x faster PatchMatch) |
| Classification | SAM3 or FlurSeg, then multi-view voting |
| Improve & filter (step 6) | Floating-point removal only; Depth-Anything prior, mirror filter, surface fusion and superpoint vote are indoor-only (an optional outdoor depth model, `dense_reconstruction.outdoor_depth` in `config/colmap.yml`, is off by default) |
| Geometric refinement | When the project is georeferenced (control points or surveyed AprilTags) or its scale is known or estimated and the model is levelled to gravity; otherwise skipped |
| LAS export | `LOCAL` always; after a control point georeference also WGS84 and LV95 (with surveyed AprilTags the tag CRS becomes the export CRS). The LAS, the shared cloud and the viewer cloud are clipped to the 10 m capture boundary (below) |
| DXF export | One site plan; the clean orthophoto variant adds contours and spot heights |
| Outdoor model (DXF + IFC) | The environment chain (`samcloud/drone/run_environment.py`) runs on georeferenced projects in LV95 coordinates and on projects without georeference in a local frame (metres, origin 0, no EPSG code; `environment_report.json` `coordinate_system`). With an unknown scale one cloud unit is taken as one metre and the report says so; see [outdoor buildings](../outdoor_buildings.md) and [outdoor attributes](../outdoor_attributes.md) for what it models |

## Capture boundary

The outdoor chain keeps only what lies within 10 m of the camera path: the
convex hull of the registered camera positions, buffered by 10 m
(`boundary.mode: camera_hull`, `boundary.buffer_m: 10.0` in
`config/drone_outdoor.yaml`). Without georeference this needs a known or
estimated scale; with an unknown scale the cut is skipped and the report says
why. `environment.clip_point_cloud` (default on) applies the same boundary to
the point cloud products.

Details: [Processing pipeline](../../README.md#processing-pipeline),
[Capture types, processing modes, and coordinates](../../README.md#capture-types-processing-modes-and-coordinates),
[DXF export](../../README.md#dxf-export).

## Example results

Example results follow — no processed dataset yet. The worked
[360 degree indoor example](indoor_360.md) shows what a complete example looks
like.
