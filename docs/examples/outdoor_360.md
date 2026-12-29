# Example: 360 degree outdoor

[Back to the README](../../README.md#examples)

> This page describes how a 360 degree outdoor capture is set up and processed.
> The [example results](#example-results) at the end come from a playground
> walked with an Insta360 video (`spielplatz_360_r7`).

## What this capture type is for

A 360 degree camera (Insta360) carried through an outdoor area records the
surroundings in every direction at once, for example along a street, through a
courtyard or around a building. SAMcloud treats it as the capture type
**360 degree camera / Insta360** (`panorama_360`) with **Surroundings** set to
**Automatic** (or explicitly **Outdoor**).

## Capturing and preparing the footage

Camera settings, speed and spacing: [capture guide for the 360 degree
camera](../capture/360_camera.md) (its heights are for rooms).

- **Export from Insta360 Studio first.** SAMcloud accepts stitched 2:1
  equirectangular `.mp4` videos and `.jpg`/`.jpeg` panoramas in **Recordings**.
  Multiple videos, panorama photo folders, and normal camera recordings (**Image
  type**: **Automatic**, **360 degree (2:1)**, or **Normal camera**) can be
  combined in one project as long as overlapping areas share lighting and
  geometry, and existing projects can be extended via **Add recordings** on
  **Projects**. Raw `.insv` files are not supported, and a 360 degree recording
  whose aspect ratio is not 2:1 is rejected.
- **Export horizon-levelled panoramas.** For such inputs SAMcloud derives
  gravity from the cubemap rig and rotates the sparse model so that up is `+Z`
  (`alignment.gravity_align_panorama: true` in `config/colmap.yml`).
- **Frame interval.** Video frames are extracted once per second by default
  (`acquisition.panorama.frame_interval_seconds: 1.0` in
  `config/defaults.yml`); the project dialog accepts other intervals from
  0.1 s. Each frame is the sharpest within ±0.5 s of its target time (at most
  half the distance to the neighbouring targets).
- **Cubemap views.** Each panorama is split into six perspective cubemap views
  for COLMAP (face size `cubemap_face_size: 0` by default = native resolution,
  panorama width / 4; a positive value caps it). Extracted frames, cubemap views and a source manifest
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

- **Surroundings:** defaults to **Automatic** in the project dialog (SAMcloud
  detects indoor, outdoor, or combined spaces automatically); choose
  **Outdoor** if you want to customise SAM3 outdoor classes or select **FlurSeg**.
- **Classification model (outdoor):** **SAM3 – customisable and extensible
  classes (default)** or **FlurSeg – approx. 15× faster, 11 fixed classes**
  (available when **Surroundings** is **Outdoor**, fixed 11 classes). The
  published SAM3/FlurSeg comparison was made on drone photos, see
  [FlurSeg](../../README.md#flurseg-outdoor-alternative-to-sam3). With SAM3,
  the outdoor classes can be adjusted when the project is created.
- **Detect AprilTags (scale):** **on by default** for **360 degree camera /
  Insta360** (both indoor and outdoor; can be switched off). 150 mm `tag36h11`
  tags give the metric scale; three or more non-collinear tags with surveyed
  centres (**Tag coordinates (optional)**, **Tag coordinate system** including
  **Local (own system, metres)**) give a full georeference. See
  [AprilTag scale and georeferencing](../apriltag_scale.md).
- **Scale and georeference (Ground control points):**
  - **Automatic when control points with coordinates exist** (default in the
    project dialog): upload a surveyed CSV/TXT/DAT in **Upload ground control
    points (optional)** (**Control-point CRS** including **Local (own system,
    metres)**). When at least three points with coordinates are present and the
    photos have no GPS, SAMcloud searches aligned photos for 180 mm cross
    targets (`target_proposals.json`) and pauses in **Add control points** for
    confirmation (**Accept** / **Refuse** / **Previous proposal** or manual
    marking) before bundle adjustment. Files with fewer than three points count
    as skipped.
  - **Use control points after alignment** (`after_alignment`): pauses after
    undistortion so three or more ground control points (e.g. 180 mm cross
    targets from the **Targets** page) can be marked by hand in at least two
    images each.
  - **No control points - continue automatically** (`none`): runs without
    control points.
  - *Estimated scale* (no control points, no AprilTags, no project scale): the
    run estimates metres from the camera height above the ground (about
    1.75 m) and from the size of the largest car, and uses the estimate only
    when at least two of these agree within 15 %. The estimate is marked
    "ESTIMATED" in the reports, IFC and DXF. See
    [Scale estimate](../scale_estimate.md).
  See [Targets, scale, and control points](../../README.md#targets-scale-and-control-points).
- **Depth model, Gaussian splat, and DXF/IFC / AI model:** **Depth model**
  defaults to **MoGe-2 (recommended, commercial use allowed)** (used if
  optional `outdoor_depth` is enabled). **Compute a Gaussian splat** is on by
  default for SAM3 photo projects (**Quality**: **Fine (default, adapts to the
  size)**, **Compact**, **By rooms or areas**; **Splat trainer**: **gsplat
  (default, commercial use allowed)**, **PERF-GS (non-commercial)**). **Create
  DXF/IFC automatically after processing** is on by default for SAM3 and shows
  the **AI model** card (provider, model, effort, focus and project tips).

## Which pipeline steps apply

| Workflow step | 360 outdoor |
|---|---|
| 1. **Acquire imagery** | Extracts video frames and cubemap views (and prepares any combined normal camera recordings) |
| 2. **Align cameras** | Rig-aware matching of the cubemap faces (exhaustive for small sets, loop-aware sequential otherwise), fixed cubemap intrinsics, gravity alignment (`reports/gravity_alignment.json`) |
| 3. **Add control points** | Automatic target proposals or manual marks when control points apply, or AprilTag scale/georeferencing; otherwise skipped |
| 4. **Build dense cloud** | Dense stereo and fusion (360 profile with `window_step: 2`, about 2x faster PatchMatch) |
| 5. **Classify** | SAM3 or FlurSeg, then multi-view voting |
| 6. **Improve & filter** | Floating-point removal and outdoor `layer_cleanup` (optional outdoor depth model `dense_reconstruction.outdoor_depth` in `config/colmap.yml` is off by default); geometric refinement and `class_refine.yml` when georeferenced or scaled and levelled to gravity |
| 7. **Gaussian splat** | Optional step after filtering (on by default for SAM3); skipped if trainer or GPU is unavailable |
| 8. **Export LAS / PLY** | `LOCAL` always; after a control point georeference also WGS84 and LV95 (with surveyed AprilTags the tag CRS becomes the export CRS). The LAS, the shared cloud and the viewer cloud are clipped to the 10 m capture boundary (below) |
| 9. **DXF/IFC export** | Runs the environment chain (`samcloud/drone/run_environment.py`) on georeferenced projects in LV95 and on local projects in metres (origin 0; `environment_report.json` `coordinate_system`), plus optional AI review and clean DXF/IFC outputs; with an unknown scale one cloud unit is taken as one metre and the report says so (hidden for FlurSeg) |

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

Project `spielplatz_360_r7`: one stitched Insta360 video walked around a
playground with the neighbouring buildings, class set **Outdoor**, SAM3
(SegEarth-OV3), no control points and no AprilTags.

- **Input:** 1,230 cubemap views from the video (one frame per second plus
  motion frames); 1,165 views went through SAM3.
- **Pipeline:** rig-aware alignment (374,095 sparse points), dense stereo with
  the 360 profile, SAM3 and multi-view voting, step 6 floating-point removal,
  geometric and class refinement, 3D lines, then the outdoor chain (terrain,
  vegetation, pavement, buildings, site objects, AI review, DXF and IFC export,
  CAD QA). The whole run took 6 h 52 min on one GPU; the AI review alone took
  2 h 8 min.
- **Scale:** estimated, not measured: camera height and car sizes agree within
  ±9 %. Reports, DXF and IFC are marked "ESTIMATED"; coordinates are local
  (no georeference).
- **Point cloud:** 15.6 million classified points, 99.1 % coverage. Largest
  classes: ground 40 %, low vegetation 30 %, building 11 %, sidewalk 10 %,
  tree 2 %; smaller ones include window, column, manhole, fence, vehicle, tree
  trunk, outdoor wall and curb.
- **DXF site plan** (`spielplatz_360_r7_Site_clean.dxf`, 4,227 entities on 27
  layers): terrain TIN with contours and spot heights, 3 building footprints
  with roof edges, parapets, chimneys, skylight, windows and doors, trees and
  shrubs, fences, site walls, curbs (top and bottom edge), footpaths, manholes
  and the capture boundary.
- **IFC4 model:** 3 buildings with walls, roofs, slabs, 5 windows, 1 door and 2
  chimneys; 14 vegetation elements, 7 civil elements, 4 railings (fences) and 2
  manholes.
- **AI review** (Claude, 17 rounds): 69 objects checked against the cloud and
  372 photos; 54 changes kept and 42 rejected by the score guard (13 geometries
  corrected, 28 objects deleted, 9 added). The quality score rose from
  73.5 to 78.1 of 100; 14 checks still fail, mainly roof fit on two buildings
  with roof structures, fence bottoms on sloped ground, and windows seen in the
  points but not modelled.

**Open the result in the browser:** [point cloud, DXF plan and IFC model of this example](https://pub-c77fc3c3582246af9ffef1b9e877a798.r2.dev/share/outdoor-360-example/index.html)
(viewer texts and DXF labels in German).
