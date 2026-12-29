# SAMcloud

<img src="assets/SAMcloud.png" alt="SAMcloud logo" width="96">

SAMcloud is a local photogrammetry and 3D mapping application for Windows, developed for the Digital Twin Programming module at HSLU. It turns site photos, videos, or laser scans into classified 3D point clouds, CAD drawings, and building models directly on your computer.

You can feed in drone photos or DJI drone video, standard-camera or phone photos and video, 360 degree Insta360 imagery, combined video and photo sets, or registered laser scans in the E57 format (standard 3D point-cloud exchange format).

SAMcloud aligns photos with COLMAP, labels every 3D point semantically with SAM3 (Meta's image-segmentation model) or FlurSeg outdoors, tracks object instances, and builds an optional Gaussian splat for photo-like browser walkthroughs. From that cloud it exports classified LAS point clouds, 2D/3D CAD drawings in DXF (Drawing Exchange Format), and IFC4 (Industry Foundation Classes, open BIM standard) building models checked by an optional AI review.

## What you can do with it

| I want to ... | Guide |
|---|---|
| Capture with a 360 degree camera | [360 degree camera](docs/capture/360_camera.md) ([indoor example](docs/examples/indoor_360.md), [outdoor example](docs/examples/outdoor_360.md)) |
| Capture with a phone or standard camera | [Phone](docs/capture/phone.md) ([example](docs/examples/phone.md)) |
| Capture with a drone | [Drone](docs/capture/drone.md) ([example](docs/examples/drone.md)) |
| Import a laser scan (E57) | [Laser scan (E57)](docs/capture/scan.md) ([example](docs/examples/scan.md)) |
| Get metric scale or georeferencing with AprilTags | [AprilTag scale and georeferencing](docs/apriltag_scale.md) |
| Use surveyed control points (with or without GPS) | [Control points and targets](docs/control_points.md) |
| Correct a plan or 3D model by telling the assistant | [Correcting plans with the AI assistant](docs/assistant.md) |
| Look at the place as a Gaussian splat | [Gaussian splat](docs/splat.md) |
| Share a result by link and QR code | [Sharing by link and QR code](docs/sharing.md) |
| Check licences for commercial use | [Licences](docs/licences.md) |

## Examples

Worked examples per capture type, each on its own page:

| Capture type | Example | Capture guide | Status |
|---|---|---|---|
| 360 degree camera, indoor | [360 degree indoor](docs/examples/indoor_360.md) | [360 degree camera](docs/capture/360_camera.md) | complete: apartment `test_home_v13_tag` (AprilTag scale), from input to DXF and IFC, AI review score 86.31 to 87.49 - [open the result online](https://pub-c77fc3c3582246af9ffef1b9e877a798.r2.dev/share/indoor-360-example/index.html) |
| 360 degree camera, outdoor | [360 degree outdoor](docs/examples/outdoor_360.md) | [360 degree camera](docs/capture/360_camera.md) | capture guide and results: playground `spielplatz_360_r7` (Insta360 video, estimated scale), point cloud, DXF and IFC - [open the result online](https://pub-c77fc3c3582246af9ffef1b9e877a798.r2.dev/share/outdoor-360-example/index.html) |
| Drone GPS/RTK | [Drone photos](docs/examples/drone.md) | [Drone](docs/capture/drone.md) | capture guide and results: residential quarter `drohne_v7_quartier` (385 photos, standard GPS), point cloud, DXF and IFC; not yet optimised (roofs and dormers will improve) - [open the result online](https://pub-c77fc3c3582246af9ffef1b9e877a798.r2.dev/share/drone-example/index.html) |
| Standard camera | [Phone video and handheld photos](docs/examples/phone.md) | [Phone](docs/capture/phone.md) | complete: bedroom `test_handy_video_1tag_v2` (phone video, one AprilTag), from input to DXF and IFC - [open the result online](https://pub-c77fc3c3582246af9ffef1b9e877a798.r2.dev/share/phone-video-example/index.html) |
| Laser scan (E57) | [Laser scan](docs/examples/scan.md) | [Laser scan](docs/capture/scan.md) | capture, import and export guide from E57 input to full-resolution LAZ, DXF and IFC |

## Contents

1. [What you can do with it](#what-you-can-do-with-it)
2. [Examples](#examples)
3. [Overview](#overview)
4. [Processing pipeline](#processing-pipeline) (incl. [Improve & filter (step 6)](#improve--filter-step-6) and [Gaussian splat](#gaussian-splat))
5. [Semantic classification](#semantic-classification) (incl. [FlurSeg](#flurseg-outdoor-alternative-to-sam3), [Geometric refinement](#step-3-geometric-refinement), [Object instances](#object-instances))
6. [Targets, scale, and control points](#targets-scale-and-control-points)
7. [LAS export and coordinate systems](#las-export-and-coordinate-systems)
8. [DXF export](#dxf-export) (incl. [Storeys](#storeys) and [IFC export](#ifc-export))
9. [AI assistant and AI review](#ai-assistant-and-ai-review)
10. [User interface](#user-interface) (incl. [Sharing by QR code](#sharing-by-qr-code))
11. [Capture types, processing modes, and coordinates](#capture-types-processing-modes-and-coordinates)
12. [Architecture](#architecture)
13. [Configuration](#configuration)
14. [Project files](#project-files)
15. [Installation and start on Windows](#installation-and-start-on-windows)
16. [Tests](#tests) (incl. [Synthetic indoor bench](#synthetic-indoor-bench))
17. [Scope and independent work](#scope-and-independent-work)
18. [Author and license](#author-and-license)

Further documentation in [`docs/`](docs/):

- Capture guides: [360 degree camera](docs/capture/360_camera.md), [drone](docs/capture/drone.md), [phone](docs/capture/phone.md), [laser scan (E57)](docs/capture/scan.md)
- Worked examples: [360 degree indoor](docs/examples/indoor_360.md), [360 degree outdoor](docs/examples/outdoor_360.md), [drone](docs/examples/drone.md), [phone](docs/examples/phone.md), [laser scan (E57)](docs/examples/scan.md)
- [Architecture](docs/architecture.md): packages, engine modules, data flow, REST endpoints
- [Configuration reference](docs/configuration.md): every `config/` file and setting
- [Licences](docs/licences.md): licences of the default chain and commercial use
- [Control points and targets](docs/control_points.md): file format, cross targets, manual marking, missing-GPS proposals, and accuracy reports
- [AprilTag scale and georeferencing](docs/apriltag_scale.md)
- [Scale estimate](docs/scale_estimate.md): estimated metric scale of unreferenced outdoor projects
- [Object instances](docs/instances.md): per-point `instance_id`
- [Gaussian splat](docs/splat.md): optional photo-like 3D view, trainers, licences and setup
- [Orthophoto clean plan](docs/ortho_plan.md): true orthophoto to clean DXF
- [IFC export](docs/ifc_export.md): IFC4 model, 3D opening refinement, IFC viewer
- [Cyclone 3DR classes](docs/cyclone_classes.md): LAS codes and DXF layers
- [UI language](docs/i18n.md): German/English interface and translation files
- [Processing report](docs/protocol.md): per-project PDF with key figures, control-point accuracy and runtimes
- [Correcting plans with the AI assistant](docs/assistant.md): editing 2D DXF plans and 3D IFC models via chat and request queue
- [AI assistant and automatic AI review](docs/ai_review.md): providers, checks, visual flow, privacy blur, learning and undo
- [Sharing by link and QR code](docs/sharing.md): publishing read-only point cloud, project, and Gaussian splat views via Cloudflare R2
- [Class refinement](docs/class_refine.md): relabel-only rules at the end of step 6
- [Outdoor buildings](docs/outdoor_buildings.md): outlines, facades, eaves, parapets, roof details
- [Roof forms](docs/roof_forms.md): roof mesh, dormers and roof forms of drone buildings
- [Green roofs](docs/green_roof.md): planted roofs count as roof
- [Facade orthophotos](docs/facade_ortho.md): facade images, windows from the facade, road markings
- [Outdoor attributes](docs/outdoor_attributes.md): trees, pavement, fences and attributes in IFC and DXF
- [Outdoor stairs](docs/outdoor_stairs.md): flights of steps measured from the point cloud

## Overview

SAMcloud provides a guided local workflow from raw imagery or registered laser scans to classified point clouds, CAD plans, and BIM models:

1. **Choose sources:** select drone photos or DJI `.SRT` flight-log video, normal-camera or 360 degree **Recordings** (videos, photos, or both combined), or registered **Scan (E57)** files. Source files stay at their original location.
2. **Align cameras** *(photo projects only)*: reconstruct camera poses with COLMAP (including automatic **Indoor** / **Outdoor** / **Indoor and outdoor** scene detection, AprilTag scaling indoors, and gravity levelling).
3. **Add control points** *(optional, photo projects only)*: georeference manually or automatically from surveyed targets.
4. **Build dense cloud** *(photo projects only)*: compute dense stereo and fused 3D points.
5. **Classify & pixelate photos:** assign semantic LAS classes and per-point object instance IDs with SAM3 or FlurSeg (outdoor); for SAM3 projects, **Pixelate photos** then caches privacy masks for people, screens, and licence plates (`processing_cache/privacy_masks/`).
6. **Improve & filter** *(for scans: **Prepare point cloud & images**)*: fill textureless indoor gaps, remove mirror phantoms and stray points, refine geometry and classes, map 3D lines, and build viewer previews.
7. **Gaussian splat** *(optional, on by default for SAM3 photo projects)*: train a photo-like 3D walkthrough view after filtering and before CAD/BIM export.
8. **Export:** export classified LAS 1.4 (and full-resolution LAZ per station/scan for E57), plus 2D/3D DXF plans and IFC4 models (created automatically after processing by default, or manually on **DXF/IFC**).

Main features:

- **Photogrammetry & laser scan import (E57):** reconstructs 3D clouds from photos, videos, or combined recordings with COLMAP, or imports registered static (TLS) and mobile (SLAM) E57 laser scans directly into classification and export. This lets you process camera and scan captures in one unified workflow ([capture guides](docs/capture/360_camera.md), [laser scan guide](docs/capture/scan.md)).
- **Commercial use by default:** runs commercially usable components by default (CPU SIFT features, SAMcloud's matcher, MoGe-2 depth prior, SAM3, and the `gsplat` trainer), avoiding non-commercial options unless you select them explicitly. This keeps project outputs usable for commercial work ([licences](docs/licences.md)).
- **Semantic & instance classification:** labels points with SAM3 (customisable prompts and project-specific classes) or **FlurSeg** (about 15x faster outdoors with 11 fixed classes), and groups objects such as furniture, openings, vehicles, and trees into separate instances. This makes clouds searchable by object and ready for CAD/BIM extraction ([object instances](docs/instances.md), [Cyclone 3DR classes](docs/cyclone_classes.md)).
- **Scene detection & combined captures:** defaults **Surroundings** to **Automatic**, detecting **Indoor**, **Outdoor**, or **Indoor and outdoor** per camera. This combines interior rooms and outdoor surroundings in one shared model without manual splitting ([360 degree camera](docs/capture/360_camera.md), [drone](docs/capture/drone.md)).
- **Improve & filter:** fills textureless indoor areas with a depth prior, removes mirror phantoms and stray points, fuses surfaces with a GPU TSDF (truncated signed distance field, a 3D voxel surface grid), refines classes geometrically, and extracts 3D edges for CAD snapping. This produces clean surfaces and straight walls instead of noisy raw clouds ([configuration](docs/configuration.md), [class refinement](docs/class_refine.md)).
- **Targets, scale & control points:** offers printable 150 mm AprilTags for indoor scaling/georeferencing, printable 180 mm cross targets for outdoor surveys, automatic target detection, and automatic photo search when GPS is missing. This anchors models to exact metric scale or survey coordinate systems such as Swiss LV95 ([control points and targets](docs/control_points.md), [AprilTag scale](docs/apriltag_scale.md)).
- **2D/3D DXF & IFC4 models:** builds indoor double-line wall plans with rooms, openings, kitchens, stairs, and 3D furniture, and outdoor terrain, buildings, roofs, facade windows, trees, stairs, curbs, and road markings from one shared model per storey or site. This eliminates manual redrawing and keeps 2D plans and 3D BIM models consistent ([orthophoto clean plan](docs/ortho_plan.md), [IFC export](docs/ifc_export.md)).
- **Gaussian splat:** trains a photo-realistic 3D browser walkthrough view using `gsplat` after filtering. This lets clients and the AI review inspect visual context, materials, and details smoothly in a browser ([Gaussian splat](docs/splat.md)).
- **AI assistant & automatic AI review:** checks generated DXF/IFC plans against point clouds, privacy-blurred photos, and the Gaussian splat, and lets you queue plain-language change requests with accept, reject, and undo controls. This catches errors automatically and speeds up plan cleanup ([AI assistant](docs/assistant.md), [AI review](docs/ai_review.md)).
- **Browser viewers & QR sharing:** includes interactive 3D point cloud, IFC, and Gaussian splat viewers, plus one-click Cloudflare R2 upload with a QR code and a **DE | EN** language switch. This lets clients inspect plans and 3D models on any device without installing software ([sharing by QR code](docs/sharing.md)).
- **German & English UI:** defaults to German and switches immediately to English in **Settings** while keeping project files and LAS exports language-neutral. This lets multilingual teams work on the same projects ([UI language](docs/i18n.md)).

## Processing pipeline

The pipeline (`samcloud/engine/pipeline.py` for photo projects; `samcloud/scan/run.py` for E57 scans) runs as a background process with per-stage progress, a **Stop** button on **Overview**, and learned remaining-time estimates per capture type (`projects/.samcloud_stage_rates.json`).

<img src="assets/processing_pipeline.svg" alt="SAMcloud processing pipeline" width="900">

| # | Stage | Photo projects | Laser scan (E57) |
|---|---|---|---|
| 1 | Input preparation | Frame extraction, cubemap splitting, **Recordings** manifest | Header & station check, indoor/outdoor detection, E57 import (`samcloud/scan/run.py`) |
| 2 | Camera alignment | COLMAP features (`commercial` CPU SIFT + GPU/CPU matcher), sparse mapper, 360° gravity alignment & loop repair, scene detection | *Skipped* (registered scan) |
| 3 | Scale & control points | GPS/RTK alignment, AprilTags (`tag36h11`), or manual/automatic control points | *Skipped* (true-to-scale; optional check points on **Settings**) |
| 4 | Dense reconstruction | Undistortion, COLMAP PatchMatch stereo & fusion (`products/dense/fused.ply`) | *Skipped* |
| 5 | Classification | SAM3 (SegEarth-OV3) or FlurSeg (outdoor), multi-view voting, `instance_id` & fine terms | SAM3 projected to scan stations/panoramas, multi-view voting, `instance_id` |
| | Pixelate photos | Finds people, screens, and licence plates in all aligned photos into `processing_cache/privacy_masks/` (originals untouched, resumable, non-blocking; ~0.35 s/tile on RTX 4090, part of ETA; FlurSeg builds masks on share) | Own privacy step (see stage 6) |
| 6 | Improve & filter | Depth prior, mirror filter, surface fusion / depth fill, floating-point removal, superpoint vote, geometric refinement, indoor cleanup, level fill, window filter, class refinement, 3D lines | Viewer cloud preparation, privacy masks, check points, 3D lines |
| 7 | Gaussian splat *(optional)* | Trains `compact` and selected quality (`gsplat` / `perf_gs`) after filtering | *Not supported* (no photo set) |
| 8 | LAS / PLY export | Manual **Export LAS manually** (LAS 1.4, CRS WKT, Cyclone codes, `fine_term`, `instance_id`) | Thinned LAS/PLY + automatic full-resolution LAZ per station/scan (`scan_full/`) |
| 9 | DXF/IFC export *(SAM3 only)* | Automatic (`workflow.auto_dxf`, default on) or manual on **DXF/IFC**: indoor plans/IFC or outdoor `run_environment.py`, incl. AI review | Same as photo projects (indoor plans/IFC or outdoor `run_environment.py`, incl. AI review) |

The step numbers shown on **Overview** adapt automatically: if Gaussian splat is switched off, the export steps shift up by one; laser scans display only the five steps they execute.

### Improve & filter (step 6)

Step 6 (`_refine_after_classification` and `_finish_classification` in `samcloud/engine/pipeline.py`) keeps COLMAP depth maps until completion and runs:

1. **Depth prior (indoor only):** predicts metric depth with MoGe-2 ViT-L Normal (MIT, default) or Depth Anything V2 Small/Large and aligns it per view to COLMAP (`samcloud/colmap/depth_prior.py`).
2. **Mirror detection (indoor only):** detects planar mirrors from `mirror` prompts and removes reflected phantom points behind them (`samcloud/colmap/mirror_filter.py`).
3. **Surface fusion or depth fill (indoor only):** default `surface_fusion.mode: snap` fuses COLMAP and prior depths in a GPU TSDF, snaps floor, ceiling, and wall planes, and removes points cameras look through (`samcloud/colmap/surface_fusion.py`). When switched off, `depth_fill.py` fills gaps instead.
4. **Floating points & ghost layers:** removes stray points cameras see through (`samcloud/colmap/point_cleaning.py`) and weak parallel ghost layers above/below outdoor roofs and ground (`samcloud/colmap/layer_cleanup.py`).
5. **Superpoint vote (indoor only):** unifies broad classes inside colour/geometry superpoints while protecting fine classes (`samcloud/colmap/superpoint_vote.py`).
6. **Geometric refinement:** height, flatness, and neighbourhood checks for outdoor clouds (see [Step 3: Geometric refinement](#step-3-geometric-refinement)).
7. **Post-refinement stages:** indoor cleanup chain (`samcloud/engine/indoor_cleanup`), floor/ceiling `level_fill.py`, `window_filter.py` (removes outside scenery seen through glass), relabel-only `class_refine` ([docs/class_refine.md](docs/class_refine.md)), and 3D line mapping (`samcloud/lines3d`).

An optional outdoor depth step (`dense_reconstruction.outdoor_depth` in `config/colmap.yml`) is off by default. See [docs/configuration.md](docs/configuration.md) for all parameters.

### Gaussian splat

A Gaussian splat provides a photo-realistic 3D browser view (`samcloud/splat/`). SAM3 photo projects enable **Compute a Gaussian splat** by default; FlurSeg projects keep it opt-in, and laser scans have no splat. It trains right after step 6 so the AI review can inspect splat views, and skips gracefully without failing the run if the trainer or GPU is unavailable.

- **Quality presets:** **Fine** (default, adapts to project size), **Compact** (smaller for phones), and **By rooms or areas** (trains per IFC room/area and merges).
- **Trainers:** `gsplat` 1.5.3 (default, Apache-2.0, set up in `tools/gsplat/.venv` via `setup_gsplat.bat`) or optional `perf_gs` (non-commercial research/evaluation only).
- **Navigation & survey rule:** browser viewer (`samcloud/viewer/splat_viewer`) supports eye-level walk (1.6 m above floor/stairs), free flight, and point-cloud orbit. It is a visualisation, not survey data. See [docs/splat.md](docs/splat.md).

## Semantic classification

### Classes

Classes follow the Nomivox preset [Nomivox Github](https://github.com/AIhdproduction/Nomivox) (`presets/default.json`) and are stored in `config/classes.json`. ID 0 is *Unknown/noise* (LAS code 1).

| Class set | Classes |
|---|---|
| `outdoor` (24) | ground, road, sidewalk, curb, low vegetation, tree, building, vehicle, construction machinery, utility pole, traffic sign, fence, outdoor wall, power line, construction material, water, window, stairs, column, beam, steel structure, manhole, tree trunk, road marking (LAS code 82) |
| `indoor` (19) | construction material, wall, ceiling, floor, door, window, stairs, railing, column, beam, steel structure, pipe, cable, electrical, HVAC, ceiling equipment, furniture, appliances, sanitary fixtures |

Every prompt is evaluated on its own (never joined into comma-separated strings, which drives SAM3 presence scores to zero). Indoor curtains use `suppress` prompts in `config/classes.json` so points where they win stay *Unknown/noise*. To update classes from a Nomivox preset:

```bat
venv\Scripts\python -m samcloud.tools.import_nomivox_classes <nomivox-folder>\presets\default.json
```

When creating a SAM3 project with a chosen scene, **Customise classes (SAM3)** lets you edit standard prompts and add custom classes (appended with LAS codes from 64 in the project's own `config/classes.json`).

### FlurSeg (outdoor alternative to SAM3)

Published at [Hugging Face](https://huggingface.co/AIhdproduction/Flurseg), **FlurSeg** is an EoMT-DINOv3-L model trained on SAM3 pseudo-labels with 11 fixed outdoor classes (other, ground, paved surface, low vegetation, tree, building, vehicle, construction, curb, road marking, utility cover). It classifies ~15x faster than SAM3 (~2 s vs ~30 s per photo; 93 % agreement, kappa 0.88 on a 291-photo drone test), delivers classified point clouds only (no DXF/IFC), and cannot be customised.

1. Download the recommended `v1/` weights from SAMcloud root:
   ```bat
   venv\Scripts\hf download AIhdproduction/Flurseg --include "v1/*" --local-dir models/flurseg
   ```
2. Set `model.directory: models/flurseg/v1` in `config/flurseg.yml` and select **FlurSeg** in **Create project** or **Settings**.

Use **Recompute classification** on **Overview** (`--reclassify`) to compare SAM3 and FlurSeg on the same dense cloud.

### Step 1: SAM3 per image (SegEarth-OV3)

Implemented in `samcloud/engine/sam_labeler.py` following *SegEarth-OV3* (arXiv:2512.08730):

1. **Tiling:** images larger than 2 tiles (1.5 outdoors) are split into overlapping tiles (768, 1008, or 1280 px, overlap >= 0.2).
2. **Raw heads:** reads presence score `S_pres`, semantic map `P_sem`, and instance masks `P_inst` with confidence `s_conf`.
3. **Instance aggregation:** `P_inst_agg = max_k(P_inst_k * s_conf_k)` for queries with `s_conf >= query_threshold` (0.4).
4. **Dual-head fusion & presence gate:** `P_fused = max(P_sem, P_inst_agg)` and `P_final = P_fused * S_pres`.

### Step 2: Multi-view voting in 3D

`samcloud/engine/classify.py` projects each point into visible cameras (`fused.ply.vis` or scan station views) and sums `P_final`. Views below `background_threshold` (0.4) do not vote; points below `min_votes` stay unknown. Per-point confidence and runner-up class go into `classified_scores.npz`.

### Step 3: Geometric refinement

`samcloud/engine/geometry/` checks georeferenced outdoor clouds—or gravity-levelled outdoor clouds with known or estimated metric scale (`--units-per-metre`, [docs/scale_estimate.md](docs/scale_estimate.md))—against height above ground (`terrain.py`, 1 m cells), height above local horizontal support (`support.py`), local 0.5 m voxel shape (`features.py`), and neighbour counts (`neighbors.py`):

1. **Flat roofs** (`rules/building.py`): planar (`>= 0.3`), horizontal (`normal >= 0.9`) terrain/water points `>= 5 m` above ground (or `2.5–5 m` with SAM3 confidence `< 0.6`) become `building`.
2. **Per-class rules** (points with SAM3 confidence `>= 0.85` are protected):

| Class | Passes if |
|---|---|
| ground | HAG <= 1.0 m |
| road | HAG <= 0.5 m, horizontal (`normal >= 0.85`), smooth (`roughness <= 0.15 m`) |
| sidewalk | HAG <= 0.6 m, horizontal, smooth |
| curb | HAG <= 0.6 m and next to road or sidewalk |
| water | HAG <= 0.5 m, very horizontal (`normal >= 0.9`) |
| low vegetation | HAG <= 2.0 m or HLS <= 2.0 m |
| tree | HAG >= 2.0 m |
| building | HAG >= 2.0 m, or vertical wall >= 0.3 m |
| fence | HAG <= 3.0 m or HLS <= 3.0 m |
| power line | HAG >= 3.0 m and not planar (`planarity <= 0.4`) |
| vehicle | HAG <= 4.5 m |
| traffic sign, construction container | HAG <= 6 m |
| construction machinery | HAG <= 10 m |
| utility pole, scaffolding | no rule |

Failing points are reassigned to SAM3's second-best class (`>= 0.2` confidence and passing its rule), then valid neighbour majority, else unknown (`classified_raw.ply` is kept alongside `classified.ply`, plus `reports/geometry_summary.json`). Rules live in `config/geometry.yml` and can be re-run alone via `samcloud/engine/geometry/refine.py`.

### Object instances

With `classification.instances.enabled` (default on), SAM3 instance masks are associated across views, filtered, and grown up to 0.6 m over connected class points into `instance_id` (plus a secondary layer for screens and ceiling equipment). Walls, floors, ceilings, and AprilTag squares stay `instance_id` 0. Outputs: `products/classified/instances.json`, `instance_id` in `classified.ply` and LAS, labels in DXF, and click-to-highlight cards in the viewer. See [docs/instances.md](docs/instances.md).

## Targets, scale, and control points

| Source | Capture types | Result |
|---|---|---|
| Image GPS/RTK | drone | automatic ENU/ECEF alignment; DJI `RtkFlag` 50 checked (`>= 90 %` fixed for RTK) |
| Manual control points | all photo types | georeference from 3+ points marked in 2+ undistorted images each |
| Automatic control points | drone with GPS/RTK and control point list | detects 180 mm cross targets (`targets.py`), runs GCP bundle adjustment, pauses only if quality gate fails |
| Missing GPS with control points | drone without usable GPS + control point list | aligns without GPS, warns on **Overview**, searches photos for targets automatically (`target_proposal.py`), and waits for **Correct, continue** / **Not correct** (or manual marks) |
| AprilTags | indoor, non-GPS | 150 mm `tag36h11` tags scale from 1+ tag; 3+ non-collinear surveyed tags (`apriltags.csv`) georeference (incl. `LOCAL`) |
| Scale estimate | unreferenced outdoor (e.g. 360° outdoor) | estimates scale from camera height + car size when 2+ hints agree; marked "ESTIMATED" ([docs/scale_estimate.md](docs/scale_estimate.md)) |

Ground control points (`.csv`, `.txt`, `.dat`) can be uploaded in **Create project** or imported on **Control points**. Printable PDFs (150 mm `tag36h11` AprilTags and 180 mm cross targets) are on **Targets**. Automatic GCP adjustment checks constant height datum offsets (`height_datum` in `reports/control_points_report.json`) and excludes single outliers. See [docs/control_points.md](docs/control_points.md), [docs/apriltag_scale.md](docs/apriltag_scale.md), and [docs/configuration.md](docs/configuration.md).

## LAS export and coordinate systems

LAS export writes point format 7, LAS 1.4, CRS WKT, Cyclone 3DR class mapping VLR ([docs/cyclone_classes.md](docs/cyclone_classes.md)), plus extra dimensions `fine_term` (`uint8`) and `instance_id` (`uint32`). On local clients, **Overview** shows the saved path and **Show in Explorer**. For laser scans, full-resolution LAZ files per station/scan are written to `products/scan_classes/<variant>/scan_full/`.

| Key | Output | Requirements |
|---|---|---|
| `LOCAL` | Reconstructed local x/y/z | Available for every project |
| `EPSG:4326` | WGS84 lon/lat + ellipsoidal height | Georeferenced project (GPS/RTK, GCPs, or surveyed AprilTags) |
| `EPSG:2056` | Swiss LV95 x/y + LN02 height | Georeferenced project + swisstopo CHGeo2004 grid (validated against REFRAME: 1 mm H, 3–5 mm V) |

Additional CRSs can be added in `config/export_crs.yml` with their required PyProj grids (ballpark transforms are never used).

## DXF export

The sidebar entry **DXF/IFC** opens **DXF** (`/dxf/plan`) and **IFC** (`/dxf/ifc`), both backed by one shared model. After processing (steps 1–6), **Create DXF/IFC automatically after processing** (`workflow.auto_dxf`, default on) builds all storeys (indoor) or the site plan via `samcloud/drone/run_environment.py` (outdoor). FlurSeg projects deliver point clouds only (no DXF/IFC).

The DXF view supports two **Plan variant** modes and **Compare plans**:

- **Point cloud (fast):** slices layers directly from the classified cloud.
- **Orthophoto (clean):** builds a true orthophoto (**Build orthophoto**), segments it (**Segment**), extracts a vector plan (**Generate clean plan**), refines openings (**Refine openings**), and exports `<project>_<level>_clean.dxf` (**Export DXF**), or runs all steps via **Compute everything** ([docs/ortho_plan.md](docs/ortho_plan.md)).

Indoor clean plans draw double-line walls (`A-WALL`, `A-WALL-PATT`), rooms from door to door (`A-AREA`), kitchens (straight/L/U, diagonal corner, peninsula, bar, tall/upper units), furniture shapes, and catalogue symbols. Outdoor site plans draw DTM contours, spot heights, building footprints and roof details, facade openings, trees/shrubs, fences, curbs (`S-CURB-OK` / `S-CURB-UK`), road markings (`S-MARK`), and outdoor stairs (`S-STAIR`) ([docs/outdoor_buildings.md](docs/outdoor_buildings.md), [docs/outdoor_attributes.md](docs/outdoor_attributes.md)). Only uncompressed `.las` files are supported as custom LAS input (no LAZ).

### Storeys

Indoor levels are detected per floor, including stairwells where horizontal stair or unclassified landings lie under a ceiling (`levels.slab_floor_classes`). Across re-detections, storeys keep their IDs by floor height so existing plans and AI edits stay intact. **Detect storeys again** on **DXF/IFC** moves replaced storeys and their files to `products/outdated_storeys/<timestamp>/` without deleting anything (`python -m samcloud.dxf.storey_files` can drop obsolete storeys or `--undo` a cleanup). With multiple storeys, matching scale and frame produce a combined building IFC (`products/bim/building/`), excluding storeys whose plan is missing or shifted by more than 1 m.

### IFC export

On indoor projects, **Compute everything** generates the 2D clean DXF, a 3D DXF (`<project>_<level>_3d.dxf`), and an IFC4 model (`products/bim/<level id>/`) from `plan_model.json` so walls, rooms, doors, and windows match identically across all outputs. **Refine openings** measures windows and doors on wall planes from photos and points (sill `BRH`, head `STH`, `MULLIONS`, open leaves, `GLAZED` doors, passages). Furniture is reconstructed as parametric parts, compact meshes, or footprint bodies, alongside screens, ceiling objects, columns, beams, and stairs, validated against `config/bim/samcloud.ids` and re-import checks (`qa.json`). The **IFC** view includes a 3D viewer with class toggles, property inspection, horizontal section slider, and **Download IFC**. See [docs/ifc_export.md](docs/ifc_export.md).

## AI assistant and AI review

An optional language model checks and improves DXF/IFC plans while keeping all edits undoable and QA-checked (`config/ai_assistant.yaml`, [docs/assistant.md](docs/assistant.md) for interactive plan edits, [docs/ai_review.md](docs/ai_review.md) for automatic review and setup):

- **Providers:** Claude subscription (`claude_code`, default in `config/ai_assistant.yaml`, `auto-opus`), local Ollama (`smtek/Qwen3.8-27B:Q3_K_XL`), Claude API key, OpenAI, OpenRouter, or **Other** (any OpenAI- or Anthropic-compatible server). Cloud providers receive data only after you save AI settings once with consent.
- **Automatic AI review & co-decision:** during DXF/IFC generation, the AI checks every indoor or outdoor element against the point cloud, privacy-blurred photo crops, and (when available) splat views, and co-decides uncertain geometry choices (`co_decide`). If a Claude subscription hits its 5-hour limit, the run waits up to 3 times for reset (with **Do not wait, export what is there** on **Overview** and **DXF/IFC**).
- **Chat & Request queue:** on **DXF/IFC**, select elements, click a point, **Mark something missing**, or **Attach photo**. Send a direct question or click **Add to queue** to collect multiple requests (`queue.json`), edit or reorder them, and send them together in context-sized packets while watching live progress (elapsed time, current step, step count).
- **Own checks with photos / splat:** before proposing edits, the assistant inspects `element_details`, point cloud measurements, source photos (`element_photos`, `photo_evidence`), and Gaussian splat renders (`splat_view`), then re-checks changed and neighbouring elements (`rerender_check`, `compare_to_photos`, `request_result`).
- **Accept, undo & eye toggle:** queued proposals can be toggled on/off in the 2D/3D view (eye icon) to compare, accepted individually or with **Accept all**, or rejected. Accepted or full-control edits enter the edit history, can be undone with **Undo**, re-trigger DXF/IFC export, and accept **Better** / **Not better** feedback.
- **Project focus & tips:** tell the AI what matters most (**What matters most in this project?**) and add project-specific tips (**What is special about this project? (tips for the AI)**).
- **Privacy blur (always on):** persons, faces, screens, and licence plates are pixelated fail-closed in every project image sent to any AI provider or saved in dossiers.
- **Self-improving rules:** accepted wishes and review lessons feed future prompts locally and can be exported to the repository via **Settings** (never committed automatically).

## User interface

Built with NiceGUI at `http://127.0.0.1:8080`. The sidebar lists the active project's commercial-use status above the engine stack (`COLMAP | SAM3 | FlurSeg | MoGe-2`).

| Page | Purpose |
|---|---|
| **Overview** | Project dashboard: start processing, **Stop** button (stops the open project's run while keeping finished steps to resume later), live progress/ETAs, manual LAS export + **Show in Explorer**, full-resolution LAZ status (scans), **Share project** (QR), and processing protocol (scans) |
| **Projects** | Create, reopen, or delete projects; **Add recordings** to extend an existing project; preflight **Images and storage** check |
| **Sparse cloud** | *(Hidden for scans)* Potree/canvas viewer of sparse cloud & cameras, plus GCP review workspace (also handles missing-GPS target proposals) |
| **Control points** | *(Hidden for scans)* Import/mark GCPs, AprilTag print & coordinate table, processing protocol button ([guide](docs/control_points.md)) |
| **Targets** | Printable PDFs: 150 mm AprilTags (`tag36h11`) and 180 mm cross targets |
| **Dense cloud** | Potree 1.8 / canvas 3D viewer (RGB/class mode, class filters/colours, height filter, object instance cards, AprilTag markers, **IFC** overlay, **Share (QR)** for point cloud, **Gaussian splat** switch) |
| **Gaussian splat** | *(Shown when enabled)* Choose quality (**Fine**, **Compact**, **By rooms or areas**) and trainer (`gsplat` / `perf_gs`), check size/time estimate, start/cancel/recompute, view in Spark 3D viewer, **Share (QR)** |
| **DXF/IFC** | *(Hidden for FlurSeg)* **DXF** (`/dxf/plan`) and **IFC** (`/dxf/ifc`) views, storey detection, clean plan stages, 3D IFC viewer, AI review report, and [AI assistant](docs/assistant.md) |
| **Settings** | UI language (**DE / EN**), CRS, GPU & feature engine, capture sources, control point mode, classification, Improve & filter, AI assistant, Sharing/Cloudflare R2, and check-control-points import (scans) |

The UI defaults to German (`application.language: de` in `config/defaults.yml`) and switches immediately to English in **Settings** (saved in `.samcloud/user_preferences.json`; see [docs/i18n.md](docs/i18n.md)). Potree 1.8 + PotreeConverter 2.x are used when installed (`assets/potree/` and `tools/PotreeConverter/`); otherwise a 300k-point canvas preview is shown.

### Sharing by QR code

SAMcloud publishes read-only web views to your own Cloudflare R2 bucket (or local folder, `config/share.yaml`) and shows a link and QR code (see [docs/sharing.md](docs/sharing.md)):

| Button | Where | Content |
|---|---|---|
| **Share (QR)** | **Dense cloud** | Classified point cloud (thinned to max 20M points) |
| **Share project** | **Overview** | Combined view: DXF plan (top view), 3D point cloud, 3D IFC model (all levels), plus optional pixelated photos and Gaussian splat |
| **Share (QR)** | **Gaussian splat** | The splat alone (select *Compact*, *Fine*, *Per room*; files exceeding storage limit are locked) |

- **Languages:** every shared page includes a **DE | EN** switch (starts in the app language when built, remembers visitor choice).
- **Photos:** optional **Share photos (pixelated)** adds up to 80 distance-spread photos (360° first) with persons, screens, and plates pixelated and EXIF/GPS stripped; photos that cannot be pixelated are omitted.
- **Splat:** visitors can switch shared splat qualities while keeping camera position; phones start with the smallest file and ask before loading larger ones. Splat renders are **not** pixelated.
- **Online example:** [point cloud, DXF plan and IFC model](https://pub-c77fc3c3582246af9ffef1b9e877a798.r2.dev/share/indoor-360-example/index.html). Links expire after 15 days (requires R2 lifecycle rule) and can be extended or deleted in the dialog. Anyone with the link can access the files.

## Capture types, processing modes, and coordinates

**Capture types**

- **Drone with GPS / RTK:** photos or DJI `.MP4`+`.SRT` video (single source; frames without GPS/altitude are skipped). Automatically georeferenced when GPS is usable (RTK accuracy used when `>= 90 %` of DJI images report an RTK fix). Without usable GPS, aligns in `LOCAL` and warns on **Overview** so control points can place it.
- **Standard camera without GPS:** **Recordings** list lets you add one or more photo folders and/or video files/folders together (`inputs/combined/`, `products/capture_sources.json`; sharpest frame within +/-0.5 s per interval). Indoors without GCPs is auto-levelled and wall-aligned; outdoors needs GCPs or uses scene detection.
- **360 degree camera / Insta360:** stitched 2:1 equirectangular `.mp4` videos and `.jpg` panoramas, and can also be combined with normal camera videos/photos in **Recordings** (`inputs/cubemap/`, `products/capture_sources.json`; raw `.insv` is not supported). Video adds motion-based extra frames (~2 % view shift); panoramas split into 6 cubemap faces and are gravity-aligned with loop repair (`samcloud/colmap/loops.py`). Unreferenced outdoor 360° projects get an estimated scale ([docs/scale_estimate.md](docs/scale_estimate.md)) and a 10 m camera-hull boundary.
- **Scan (E57):** one or more registered static (TLS) or mobile (SLAM) E57 files with photos/panoramas and scanner positions (no mixing static + mobile). Validates files before creation, detects indoor/outdoor per station, and skips alignment, dense stereo, GCPs, AprilTags, and splat ([docs/capture/scan.md](docs/capture/scan.md), [docs/examples/scan.md](docs/examples/scan.md)).

**Control point modes** (`workflow.control_points_mode`)

- `auto` *(default in Create project)*: `automatic` if a valid control-point file with 3+ points is present, else `none`.
- `none` *(default in `config/defaults.yml`)*: runs through without stopping.
- `after_alignment`: pauses after undistortion so 3+ points can be marked and inspected on **Control points** / **Sparse cloud** before **Continue processing**.
- `automatic`: detects cross targets automatically on GPS/RTK drone runs (or searches whole photos if GPS is missing) and pauses only if the quality gate fails.

## Architecture

```text
main.py                          entry point (NiceGUI, port 8080)
samcloud/
├── app/                         UI pages, layout, jobs, viewers, i18n (de/ and en/), REST endpoints
├── acquisition/                 video/360 frame extraction, combined recordings, preflight, scan validation
├── scan/                        laser scan (E57) inspection, import, classification, full-res LAZ export
├── core/                        paths, config, project persistence, workflow state, storage, scale, licences
├── colmap/                      COLMAP commands, alignment, matching, loops, step 6 filters & fusion
├── control_points/              GCP CSV, observations, auto targets, missing-GPS proposals, AprilTags
├── classification/              class definitions, custom project classes, model profiles
├── pointcloud/                  coordinate transforms and georeferencing
├── viewer/                      Potree conversion, previews, camera payloads, Spark splat viewer
├── dxf/                         DXF backend, levels, storey cleanup, plan sync, 2D/3D writer, jobs
├── ortho/                       true orthophoto, segmentation, DSM, clean vector plan
├── bim/                         IFC4 export, 3D opening refinement, furniture/object recon, QA, synthbench
├── drone/                       outdoor environment chain (site DXF/IFC/LAZ/GLB)
├── terrain/                     ground filter, DTM/DSM, TIN, holes, green roofs
├── buildings/                   outdoor building footprints, roof forms, details, facade orthos & windows
├── environment/                 trees, shrubs, pavement edges, curbs, road markings
├── outdoor_model/               outdoor BIM/CAD elements, stairs, labels, unified styles
├── assistant/                   AI assistant, review, request queue, QA guard, privacy blur, knowledge/scripts
├── splat/                       Gaussian splat training (gsplat / PERF-GS), start views, rendering
├── lines3d/ & cad_snap/         own 3D line mapping and CAD/BIM edge snapping
├── report/                      PDF processing protocol
├── bench/                       benchmark harness
├── share/                       QR sharing (point cloud, project, splat)
├── tools/                       CLI helpers (Nomivox import, class audit, capture figures)
└── engine/                      subprocess pipeline, SAM3/FlurSeg, classify, instances, class_refine,
                                 indoor_cleanup, geometry, export_las, eta, step_times
```

See [docs/architecture.md](docs/architecture.md) for package responsibilities, engine modules, and REST endpoints.

## Configuration

Global defaults live in `config/`; each new project copies settings to `projects/<project-name>/project.samcloud.yml`. Key files: `defaults.yml`, `colmap.yml`, `export_crs.yml`, `sam.yml`, `flurseg.yml`, `geometry.yml`, `classes.json`, `viewer.yml`, `dxf_export.yaml`, `dxf_layers.yaml`, `ortho.yaml`, `ortho_segment.yaml`, `ortho_plan.yaml`, `class_refine.yml`, `class_profiles.yml`, `lines3d.yml`, `cad_snap.yml`, `drone_outdoor.yaml`, `outdoor_style.yaml`, `bim_*.yaml`, `splat.yaml`, `ai_assistant.yaml`, `share.yaml`, `protocol.yaml`.

Complete reference: [docs/configuration.md](docs/configuration.md).

## Project files

```text
projects/<project-name>/
├── project.samcloud.yml         project state and settings
├── inputs/                      metadata, video frames, combined/ and cubemap/ images
├── control_points/              CSV points, observations, detections, target_proposals.json, apriltags.csv
├── colmap/                      COLMAP working files
├── lines3d/                     3D line segments (lines3d.npz)
├── products/
│   ├── capture_sources.json     image-to-recording manifest (combined projects)
│   ├── sparse/                  sparse models (0, 0_geo, 0_tagscale, 0_gravity, 0_straight)
│   ├── dense/                   fused.ply, .vis, undistorted images
│   ├── depth/                   compact labelled depth evidence
│   ├── classified/              classified.ply, classified_raw.ply, classified_scores.npz,
│   │                            instances.json, screen_masks.json.gz, fine_labels.json
│   ├── viewer/                  previews, manifest, potree/ octrees
│   ├── splat/                   web/*.spz, splat_meta.json, splat_status.json
│   ├── ortho/<level>|site/      orthophoto, height rasters, segmentation
│   ├── dxf/                     state.json, export/, snapshots/
│   ├── bim/<level>|building/    IFC4, qa.json, model.glb, props.json
│   ├── environment/             outdoor.dxf, outdoor.ifc, classified.laz, environment.glb
│   ├── scan_classes/            full-resolution per-station/scan LAZ exports
│   ├── outdated_storeys/        archived storeys after re-detection
│   ├── assistant/               edits.json, queue.json, chat.json
│   └── share/                   QR codes of shared links
└── reports/                     pipeline.log, run_summary.txt, protocol_*.pdf, step_times.json,
                                 scene_detection.json, ai_review_<scope>.json, summaries
```

## Installation and start on Windows

### Verified versions

Python **3.13.x** (Windows x64; 3.14 is not supported by pinned NumPy), COLMAP **4.2.0** CUDA, PyTorch **2.14.0+cu126**, TorchVision **0.29.0+cu126**, NumPy **2.2.6**, NiceGUI **3.17.1**, Ultralytics **8.4.138** (pinned for SAM3 raw-head access), pycolmap **4.2.1**, OpenCV **4.12.0.88**, Transformers **5.22.1**, SciPy **1.18.1**, ezdxf **1.4.5**, Shapely **2.2.0**, scikit-image **0.26.0**, scikit-learn **1.9.1**, pye57 **0.4.19**, IfcOpenShell **0.9.0.post1**, claude-agent-sdk **0.2.189** (optional). Full pin list: [`requirements.txt`](requirements.txt). Optional `gsplat` environment uses **Python 3.10 (64-bit)** (`requirements-gsplat.txt`).

### Setup

1. Install **Python 3.13.x (Windows x64)**. (Also install **Python 3.10 (64-bit)** if you want the `gsplat` Gaussian splat trainer.)
2. Download the Windows **CUDA** release of COLMAP 4.2.0 from <https://github.com/colmap/colmap/releases/tag/4.2.0> (do not use `nocuda`) and extract it so `colmap\COLMAP.bat` exists.
3. Request SAM3 access at <https://huggingface.co/facebook/sam3> and place the weights at `models\sam3.pt`.
4. Run `setup.bat` from the repository root:
   - creates `venv` with Python 3.13 and installs `requirements.txt`;
   - installs the default indoor depth model **MoGe-2 ViT-L Normal** (MIT) via `requirements-moge.txt` (requires `git`) and downloads `models\moge2\vitl-normal\model.pt` (1.3 GB);
   - fetches the swisstopo LN02 geoid grid (`pyproj sync`) for LV95 exports;
   - offers optional setup for **TRELLIS** (WSL2 + GPU, ~40 GB, gated HF DINOv3), **gsplat** (`setup_gsplat.bat`, Python 3.10 + NVIDIA GPU, ~3 GB), and shows instructions for a local AI server (**Strata** via provider **Other**).
5. *(Optional)* Depth Anything V2: clone `Depth-Anything-V2` to `third_party\Depth-Anything-V2` and place Hypersim Small (Apache-2.0) or Large (CC-BY-NC-4.0, non-commercial) weights in `models\depth_anything_v2\`.
6. *(Optional, recommended)* Potree 1.8 (`assets\potree\build\potree\potree.js`) and PotreeConverter 2.x (`tools\PotreeConverter\PotreeConverter.exe`) with their `LICENSE` files.
7. *(Optional)* AI assistant: log in via `claude` (or `claude setup-token`) for the default Claude subscription, pull an Ollama vision model (`ollama pull smtek/Qwen3.8-27B:Q3_K_XL`), or configure an API key / **Other** URL in **Settings**.
8. Run `start.bat` and open `http://127.0.0.1:8080`.

Verify before starting:

```bat
venv\Scripts\python --version
colmap\COLMAP.bat --help
venv\Scripts\python -c "import nicegui, torch, ultralytics; print(torch.__version__, torch.cuda.is_available())"
```

## Tests

The `tests/` suite uses synthetic data (no model weights or GPU required) and runs in English via `tests/conftest.py`:

```bat
set SAMCLOUD_TEST_WORKDIR=%TEMP%\samcloud_test_work
venv\Scripts\python -m pytest
```

### Synthetic indoor bench

Generates synthetic flats, simulates 360 degree scans, runs the real DXF/IFC jobs, and scores against ground truth (`dev`, `val`, `objects`, `objects_val`):

```bat
venv\Scripts\python -m samcloud.bim.synthbench run --set dev --out <folder> --jobs 1
venv\Scripts\python -m samcloud.bim.synthbench report --out <folder>
venv\Scripts\python -m samcloud.bim.synthbench compare-plan <old plan_model.json> <new plan_model.json>
```

## Scope and independent work

SAMcloud combines photogrammetry, registered E57 laser scan import, semantic and instance classification, geometric verification, Gaussian splats, 2D/3D DXF and IFC4 generation, AI-assisted plan review, and QR web sharing in one local workflow while keeping every camera, observation, and per-view prediction linked to the 3D cloud. It covers indoor and outdoor projects and does not aim to replace a commercial photogrammetry suite or a general-purpose BIM editor.

## Author and license

Single-developer project. Copyright (C) 2026 AIhdproduction.

SAMcloud is open source under the [GNU Affero General Public License v3.0 (AGPL-3.0)](LICENSE), with additional attribution terms under sections 7(b) and 7(c) ([ATTRIBUTION.md](ATTRIBUTION.md)). See [NOTICE.md](NOTICE.md) and [docs/licences.md](docs/licences.md) for third-party components and licences.

- **Use & sharing:** anyone (including companies and institutions) may use, study, modify, and share SAMcloud under AGPL-3.0 with source code (including network use under section 13). Point clouds, plans, and models produced with SAMcloud are not affected by copyleft.
- **Commercial use (default chain):** with default settings (`features.engine: commercial`, `depth_prior.usage: commercial` / `commercial_model: moge2`, `classification.engine: sam3`, `splat` trainer `gsplat`), no component in the processing chain is restricted to non-commercial use ([docs/licences.md](docs/licences.md)):
  - **Alignment & stereo:** COLMAP 4.2.0 (BSD-3-Clause; binary downloaded separately by user due to bundled GPL/AGPL libs) using CPU VLFeat SIFT (BSD-2-Clause) + SAMcloud's PyTorch matcher (`matching.py`);
  - **Classification:** SAM 3 weights (Meta SAM License: commercial use allowed with use restrictions such as military/weapons) via Ultralytics (AGPL-3.0); optional FlurSeg uses DINOv3 License (commercial use allowed with use restrictions; see [docs/licences.md](docs/licences.md) for training-data notes);
  - **Indoor depth prior:** MoGe-2 ViT-L Normal (MIT; `moge` package MIT/Apache-2.0); optional Depth Anything V2 Small (Apache-2.0);
  - **Laser scan import:** `pye57` (MIT), `libE57Format` (BSL-1.0), `Xerces-C++` (Apache-2.0);
  - **Gaussian splat:** `gsplat` 1.5.3 (Apache-2.0, installed separately via `setup_gsplat.bat`), commercially usable when alignment and depth are also commercial;
  - **CAD/BIM & viewers:** OpenCV LSD (Apache-2.0/MIT), `ezdxf` (MIT), `Shapely` (BSD-3-Clause / GEOS LGPL-2.1), `IfcOpenShell`/`ifctester` (LGPL-3.0+), `plyfile` (GPL-3.0+), Potree (BSD-2-Clause), three.js & Spark (MIT);
  - **AI assistant:** default `claude_code` (`claude-agent-sdk` MIT + bundled Claude CLI, subject to your Anthropic subscription terms); local **Ollama** (MIT) with `smtek/Qwen3.8-27B:Q3_K_XL` (Apache-2.0), or API providers under your account terms; optional TRELLIS.2 uses MIT code/weights + DINOv3 License (non-commercial `nvdiffrast`/`nvdiffrec`/`RMBG-2.0` are blocked).
- **Non-commercial options (opt-in only):** **SiftGPU** (education/research/non-profit only), **Depth Anything V2 Large** (CC-BY-NC-4.0), and **PERF-GS** (Inria research/evaluation only) never run unless selected explicitly; the sidebar and processing report flag any non-commercial choice on the active project.
- **No warranty:** SAMcloud and its results are provided without warranty.
