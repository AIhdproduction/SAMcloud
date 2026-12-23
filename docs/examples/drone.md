# Example: drone photos

[Back to the README](../../README.md#examples)

> This page describes how a drone capture is set up and processed. The
> [example results](#example-results) at the end come from a residential
> quarter (`drohne_v7_quartier`); that example is not yet optimised.

## What this capture type is for

Drone photos cover sites, buildings and terrain from above. The capture type
**Drone GPS/RTK** is the only one that SAMcloud georeferences automatically:
the GPS position stored in every photo aligns the reconstruction, so the
classified cloud and the LAS export are in real-world coordinates without
control points.

## Capturing and preparing the photos

Camera settings, flight heights, overlap and speed:
[capture guide for the drone](../capture/drone.md).

- **Every photo needs GPS EXIF.** The run reads the GPS tags of all photos and
  stops before the metric alignment when any supported image has no readable
  GPS position.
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

Select **Drone GPS/RTK** and **Video (DJI with .SRT)**, then choose an MP4 or
a folder of flights. Keep each SRT beside its MP4 with the same base name.
Only `.mp4` files are read, so LRF proxy files are ignored. The RTK switch does not apply to video. The default frame interval is one second.

For each interval point SAMcloud selects the sharpest frame within ±0.5 s (at
most half the interval) and embeds the GPS fix nearest its video timestamp. Frames without a fix or absolute altitude are
skipped. The remaining JPEGs feed the regular drone workflow with standard GPS
pose priors. The reported absolute altitude is copied as recorded. A range
below 0.01 m triggers a warning because the vertical position is only approximate.
See `inputs/video_frames_manifest.json` for frame names, source times, the
number skipped and each video's altitude range.

## Project settings

- **Class set:** **Outdoor**.
- **Classification engine:** SAM3 or **FlurSeg**. FlurSeg is about 15x faster
  but has 11 fixed classes; see
  [FlurSeg](../../README.md#flurseg-outdoor-alternative-to-sam3) for the
  comparison on a drone dataset and how to install the model. Large drone
  photos are split into SAM3 tiles (`tile_size` 1008 px, overlap at least
  0.2), which takes longer per photo than a cubemap face.
- **Control points mode** (`workflow.control_points_mode`):
  - `auto` (default in the project dialog, "Automatic when control points
    with coordinates exist"): becomes `automatic` when the control point list
    has at least three points with coordinates, otherwise `none`.
  - `none` (default in `config/defaults.yml`): GPS/RTK alone georeferences the
    model.
  - `after_alignment`: the run pauses after undistortion so three or more
    ground control points can be marked by hand; GCPs then take precedence
    over GPS.
  - `automatic` (needs a control point list): cross targets are detected, a
    GCP bundle adjustment runs, and the run pauses for review only when the
    quality gate fails. Before the adjustment the detected targets are
    compared with the surveyed coordinates. A constant height offset (other
    height system, drone without RTK) is reported as `height_datum` in
    `reports/control_points_report.json`. The adjustment starts at it only
    when at least four matching control points agree on it and the offset is
    clearly larger than their spread. A single point that deviates from the
    shared offset is excluded as an outlier and marked for review. If RTK was requested but the GPS camera fit
    deviates more than 0.5 m on average, the control points use standard-GPS
    accuracy.
  See [Targets, scale, and control points](../../README.md#targets-scale-and-control-points).

## Which pipeline steps apply

| Step | Drone GPS/RTK |
|---|---|
| Alignment | GPS pose priors and the pose-prior mapper; matching `auto` (exhaustive up to 300 photos, spatial GPS neighbours above) |
| GPS alignment | COLMAP `model_aligner` into a local ENU frame (metres, z up) |
| Dense stereo | Shared dense settings (`capture_profiles.drone_gps` in `config/colmap.yml` for overrides) |
| Classification | SAM3 or FlurSeg, then multi-view voting |
| Improve & filter (step 6) | Floating-point removal; the indoor-only stages are skipped. An optional outdoor depth model (depth fill and surface fusion, `dense_reconstruction.outdoor_depth` in `config/colmap.yml`) is off by default |
| Geometric refinement | Runs automatically, because the model is georeferenced |
| LAS export | `LOCAL`, `EPSG:4326` (WGS84) or `EPSG:2056` (LV95 + LN02, needs the swisstopo CHGeo2004 grid) |
| DXF export | One site plan; the clean orthophoto variant adds contours and spot heights |
| Outdoor model (DXF + IFC) | After a processing run the environment chain (`samcloud/drone/run_environment.py`) builds terrain, pavement, curbs, buildings, trees, stairs and markings from the classified cloud and writes `outdoor.dxf`, `outdoor.ifc`, `classified.laz` and `environment.glb` to `products/environment/`. FlurSeg projects get no DXF or IFC |

Outdoor model details: [buildings](../outdoor_buildings.md), [roof forms](../roof_forms.md),
[green roofs](../green_roof.md), [facade orthophotos, windows and road markings](../facade_ortho.md),
[stairs](../outdoor_stairs.md), [attributes, terrain and labels](../outdoor_attributes.md).

Details: [Processing pipeline](../../README.md#processing-pipeline),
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
