# Example: drone photos

[Back to the README](../../README.md#examples)

> This page describes how a drone capture is set up and processed. The
> [example results](#example-results) at the end come from a residential
> quarter (`drohne_v7_quartier`); that example is not yet optimised.

## What this capture type is for

Drone photos cover sites, buildings and terrain from above. The capture type
**Drone with GPS / RTK** (`drone_gps`) is the only one that SAMcloud
georeferences directly from image GPS: the GPS position stored in every photo
aligns the reconstruction, so the classified cloud and the LAS export are in
real-world coordinates without control points.

## Capturing and preparing the photos

Camera settings, flight heights, overlap and speed:
[capture guide for the drone](../capture/drone.md).

- **Image GPS or photos without usable GPS.** When image GPS EXIF tags are
  present, SAMcloud aligns with GPS pose priors. When photos have no usable GPS,
  COLMAP aligns in a local frame without GPS and the overview warns that the
  model has no position or reliable scale (`The photos have no usable GPS...`);
  if at least three surveyed control points are supplied, automatic target
  search finds 180 mm cross targets in the photos and pauses for confirmation
  before georeferencing and scaling the model.
- **Image formats:** `.jpg`, `.jpeg`, `.tif`, `.tiff` and `.png` in the image
  folder (subfolders included). Source images stay at their original location.
- **RTK or standard GPS.** The project dialog has an RTK switch (on by default
  for drone projects). When at least 90 % of the photos carry DJI RTK
  fixed metadata, RTK settings are used automatically. If RTK is requested
  but fewer than 90 % of the DJI photos have a fix (or the drone has no RTK),
  the run uses standard-GPS settings and says so in the run summary. The GPS
  alignment accepts a maximum error of 0.1 m with RTK and 3.0 m with standard
  GPS (`georeferencing` in `config/colmap.yml`).
- **Several flights.** Cameras are grouped per flight by the image sequence
  number (`camera.grouping: sequence_number`).
- **Control points (optional).** For automatic control points, lay out the
  numbered 180 mm cross targets from the **Targets** page (two black triangles
  whose tips meet at the survey point) and survey them. The black printed
  variant is only reliably detected on light ground.

## Drone video with DJI SRT

Select **Drone with GPS / RTK** and **Video (DJI with .SRT)**, then choose an MP4 or
a folder of flights in **Video or folder of videos (instead of photos)**. Keep each SRT beside its MP4 with the same base name.
Only `.mp4` files are read, so LRF proxy files are ignored. The RTK switch does not apply to video. The default **Video frame interval in seconds** is `1.0`.

For each interval point SAMcloud selects the sharpest frame within ±0.5 s (at
most half the interval) and embeds the GPS fix nearest its video timestamp. Frames without a fix or absolute altitude are
skipped. The remaining JPEGs feed the regular drone workflow with standard GPS
pose priors. The reported absolute altitude is copied as recorded. A range
below 0.01 m triggers a warning because the vertical position is only approximate.
See `inputs/video_frames_manifest.json` for frame names, source times, the
number skipped and each video's altitude range.

## Project settings

- **Surroundings:** defaults to **Automatic** (detects outdoor sites, indoor
  rooms, or both if captured together). Choose **Outdoor** if you want to
  customise SAM3 outdoor classes or select **FlurSeg**.
- **Classification model (outdoor):** **SAM3 – customisable and extensible
  classes (default)** or **FlurSeg – approx. 15× faster, 11 fixed classes**.
  FlurSeg appears only when **Surroundings** is set to **Outdoor**; see
  [FlurSeg](../../README.md#flurseg-outdoor-alternative-to-sam3) for the
  comparison on a drone dataset and how to install the model. Large drone
  photos are split into SAM3 tiles (`tile_size` 1008 px, overlap at least
  0.2), which takes longer per photo than a cubemap face.
- **Detect AprilTags (scale):** off by default for **Drone with GPS / RTK**.
- **Ground control points** (`workflow.control_points_mode`):
  - **Automatic when control points with coordinates exist** (`auto`, default in
    the project dialog): upload a CSV, TXT or DAT file right in **Upload ground
    control points (optional)** and select its **Control-point CRS** (including
    **Local (own system, metres)**). Runs automatically without pausing if no
    valid file is provided; files with fewer than three points are explained on
    the overview and count as skipped.
  - **No control points - continue automatically** (`none`, default in
    `config/defaults.yml`): GPS/RTK alone georeferences the model.
  - **Use control points after alignment** (`after_alignment`): starts with
    **Start alignment and wait for control points**, pausing after undistortion
    so three or more ground control points can be marked by hand; GCPs then
    take precedence over GPS.
  - With a control point list of at least three points in automatic mode: cross
    targets are detected (around predicted positions when GPS exists, or across
    all aligned photos into `target_proposals.json` when photos have no usable
    GPS — pausing in **Control points** for **Accept** / **Refuse** /
    **Previous proposal** confirmation before adjustment). Before the adjustment
    the detected targets are compared with the surveyed coordinates: a constant
    height offset (other height system, drone without RTK) is reported as
    `height_datum` in `reports/control_points_report.json` and the summary; the
    adjustment starts at it only when at least four matching control points agree
    on it and the offset is clearly larger than their spread, while single
    outliers are excluded for review. If RTK was requested but the GPS camera
    fit deviates more than 0.5 m on average, the control points use standard-GPS
    accuracy. Check `georeferencing.input_height` in `config/colmap.yml` if
    image EXIF altitudes are `ln02` (swipos) or `egm96` instead of `ellipsoidal`.
  See [Control points and targets](../control_points.md) and [Targets, scale, and control points](../../README.md#targets-scale-and-control-points).
- **Depth model** and **Compute a Gaussian splat**: **Depth model** defaults to
  **MoGe-2 (recommended, commercial use allowed)**. **Compute a Gaussian splat**
  is on by default for SAM3 photo projects (off for FlurSeg), with **Quality**
  (**Fine (default, adapts to the size)**, **Compact**, **By rooms or areas**)
  and **Splat trainer** (**gsplat (default, commercial use allowed)**,
  **PERF-GS (non-commercial)**); if the trainer or a compatible NVIDIA GPU is
  missing, SAMcloud skips the splat step. See [splat.md](../splat.md).
- **Create DXF/IFC automatically after processing** and **AI model**: default
  on for SAM3 (hidden for FlurSeg). When on, the **AI model** card lets you
  pick provider, model and effort and enter project focus and tips for the AI.

## Which pipeline steps apply

| Workflow step | Drone with GPS / RTK |
|---|---|
| 1. **Acquire imagery** | Reads image GPS/RTK EXIF or extracts frames from DJI `.MP4` + `.SRT` videos |
| 2. **Align cameras** | GPS pose priors and the pose-prior mapper (or local alignment if GPS is missing); matching `auto` (exhaustive up to 300 photos, spatial GPS neighbours above), tiepoint filtering, and COLMAP `model_aligner` into local ENU (metres, z up) |
| 3. **Add control points** | Automatic cross-target detection and GCP bundle adjustment (or target proposals / manual marking without GPS) when control points apply; skipped otherwise |
| 4. **Build dense cloud** | Shared dense settings (`capture_profiles.drone_gps` in `config/colmap.yml` for overrides) |
| 5. **Classify** | SAM3 or FlurSeg, then multi-view voting |
| 6. **Improve & filter** | Floating-point removal, outdoor layer cleanup (`layer_cleanup`), optional outdoor depth model (`dense_reconstruction.outdoor_depth` in `config/colmap.yml`, off by default), geometric refinement (when georeferenced) and class refinement (`class_refine.yml`) |
| 7. **Gaussian splat** | Optional step after filtering (on by default for SAM3); skipped if trainer or GPU is unavailable |
| 8. **Export LAS / PLY** | `LOCAL`, `EPSG:4326` (WGS84) or `EPSG:2056` (LV95 + LN02, needs the swisstopo CHGeo2004 grid) |
| 9. **DXF/IFC export** | After a processing run the environment chain (`samcloud/drone/run_environment.py`) builds terrain, pavement, curbs, buildings, trees, stairs and markings from the classified cloud, runs optional AI review, and writes `outdoor.dxf`, `outdoor.ifc`, `classified.laz` and `environment.glb` to `products/environment/`. FlurSeg projects get no DXF or IFC |

Outdoor model details: [buildings](../outdoor_buildings.md), [roof forms](../roof_forms.md),
[green roofs](../green_roof.md), [facade orthophotos, windows and road markings](../facade_ortho.md),
[stairs](../outdoor_stairs.md), [attributes, terrain and labels](../outdoor_attributes.md).

Details: [Processing pipeline](../../README.md#processing-pipeline),
[Control points and targets](../control_points.md),
[AI assistant](../assistant.md),
[Sharing by QR code](../sharing.md),
[Geometric refinement](../../README.md#step-3-geometric-refinement),
[LAS export and coordinate systems](../../README.md#las-export-and-coordinate-systems),
[DXF export](../../README.md#dxf-export).

## Example results

Project `drohne_v7_quartier`: 385 drone photos of a residential quarter,
capture type **Drone GPS**, standard GPS (no RTK fix, no control points), SAM3
(SegEarth-OV3), export in LV95 (`EPSG:2056`).

> **Not yet optimised.** The example shows the current state of the outdoor
> chain. Roofs and dormers in particular are still simplified and will
> improve; positions rely on the standard image GPS only (metre-level).

- **Pipeline:** GPS-based alignment (399,655 sparse points), dense stereo,
  SAM3 and multi-view voting, geometric and class refinement, 3D lines, then
  the outdoor chain (terrain, vegetation, pavement, buildings, site objects,
  AI review, DXF and IFC export, CAD QA). The run took 7 h 12 min on one GPU.
- **Point cloud:** 46.7 million classified points, 99.8 % coverage. Largest
  classes: building 32 %, low vegetation 23 %, sidewalk 20 %, road 15 %;
  smaller ones include ground, vehicle, tree, curb, fence, window, road
  marking, stairs, outdoor wall and manhole.
- **DXF site plan** (`drohne_v7_quartier_Site_clean.dxf`, 72,527 entities on
  32 layers): terrain TIN with contours and spot heights, 25 building
  footprints with roof edges, parapets, chimneys, skylights, gutters and
  facade windows, trees and shrubs, road markings, curbs (top
  and bottom edge), footpaths and paved areas, site walls, fences, manholes
  and the capture boundary.
- **IFC4 model:** 25 buildings with 139 walls, 25 roofs, 137 slabs, 288
  windows and 21 chimneys; 250 vegetation elements, 178 civil elements, 47
  railings (fences), 77 manholes and 272 annotations.
- **AI review** (Claude, 10 rounds, stopped at the 6 h 30 min limit): 1,142
  objects checked; 142 changes kept and 20 rejected (17 geometries corrected,
  1 type changed, 122 objects deleted). The quality score on the
  comparable checks did not improve (62.1 of 100 on 6 comparable checks; overall scorecard 59.2); the open checks concern
  roofs and facades.

**Open the result in the browser:** [point cloud, DXF plan and IFC model of this example](https://pub-c77fc3c3582246af9ffef1b9e877a798.r2.dev/share/drone-example/index.html)
(viewer texts and DXF labels in German).
