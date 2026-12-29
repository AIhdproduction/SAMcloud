# Example: 360 degree indoor

[Back to the README](../../README.md#examples)

**Open the result in the browser:**
[point cloud, DXF plan and IFC model of this example](https://pub-c77fc3c3582246af9ffef1b9e877a798.r2.dev/share/indoor-360-example/index.html)
(a project share, see [Sharing by QR code](../../README.md#sharing-by-qr-code)).

The online result is the newest run of the apartment `test_home_v13_tag`
(DXF and IFC after the AI review of 2026-12-11):

- **Point cloud:** 3,638,080 classified points (85.4 % coverage) from 2,778
  cubemap views; 1,822 went through SAM3.
- **DXF plan** (`test_home_v13_tag_1_clean.dxf`, 231 entities on 13 layers):
  walls with hatching, doors, windows, built-in units, furniture, sanitary
  objects, ceiling objects, room areas and labels.
- **IFC4 model:** one storey with 6 spaces, 19 walls, 5 doors, 4 windows, 31
  furniture items, 15 light fixtures, 6 sanitary terminals and further
  fixtures.
- **AI review** (Claude, 20 rounds): all 120 elements checked against the
  cloud and 438 photos; 47 changes applied and none rejected (26 geometries
  corrected, 3 types changed, 12 objects deleted, 2 added). The quality score
  rose from 86.31 to 87.49 of 100; the scale check from door and parapet
  heights confirms the AprilTag scale within 0.2 %.

This example follows the same project, `test_home_v13_tag`, from input
to result. The input is a 360 degree video of an apartment, recorded with an
Insta360 camera and exported from Insta360 Studio as a stitched
equirectangular `.mp4`. The project uses the capture type **360 degree
camera / Insta360** with the **Indoor** class set and AprilTags for the
metric scale. The example shows every workflow step: alignment and tag scale,
dense cloud, "Improve & filter", semantic classification, the DXF plan, the
IFC model, and the project overview with the computing times.

The step-by-step sections below show the DXF and IFC recomputed on
2026-11-23 from this run's own cloud; the online result above is the newer
export after the AI review, so its counts differ slightly. The recording is the first one that was not used to develop
the indoor rules, so the result shows what the code does on new data,
including the points that are still wrong (see the limits in section 7).

The screenshots show the English interface (**Settings** switches between
German and English). The pipeline stores the room and object names of the plan
in German; the DXF export writes every text in the language of the app
(German or English, see [Languages](../i18n.md)). The plan screenshot and the
tables below use the English names.

The dense cloud images (sections 3 to 5) look at the flat from the same side,
with the ceiling hidden by the viewer's height filter (upper limit 2.2 m).
Sections 4 and 5 have the same camera and crop; section 3 is framed slightly
wider.

## 1. Input

Camera settings, heights, speed and spacing for your own recording:
[capture guide for the 360 degree camera](../capture/360_camera.md). In
**Create project**, 360 degree videos and photo folders are added under
**Recordings** (and can be combined with normal camera sources or extended later
via **Add recordings** on **Projects**); **Surroundings** defaults to
**Automatic**, **Detect AprilTags (scale)** is on by default, **Ground control
points** accepts an optional file via **Upload ground control points (optional)**,
**Depth model** defaults to **MoGe-2 (recommended, commercial use allowed)**,
and **Compute a Gaussian splat** plus **Create DXF/IFC automatically after
processing** (revealing the **AI model** card with focus and tips) are on by
default.

<img src="../../assets/workflow_input_frame.jpg" alt="Crop of one equirectangular frame" width="800">

Crop of one equirectangular frame from the Insta360 video (the person who
holds the camera is cropped out). 463 panorama frames were extracted and split
into 2,778 rig images. The AprilTag TAG5 is visible on the bedroom window.

<img src="../../assets/project_preflight.png" alt="Image and storage check in the create-project form" width="800">

The create-project form checks the input before processing starts. For this
video (7:43) at one frame per second it counts 463 panoramas and 2,778 cube
faces and estimates about 98 GB during processing (at most 138 GB) and about
5.4 GB afterwards. "Free" is measured on the drive that holds the projects; the
check shows "Storage is tight" because the worst case needs more than is
free there. The finished project takes 3.0 GB (storage line in section 8). The
estimate was calibrated on an earlier recording, so other videos can deviate
more. The count is a lower bound: besides one frame per interval, extraction
keeps an extra frame whenever the view moved 2 % of the panorama width since the
last kept frame (at most four per interval), so a fast walk or a stairwell gives
more panoramas and better overlap. The extra frames stop at 333 panoramas
(2,000 cube faces, the limit for matching every image pair); above that only the
fastest stretches keep them.

## 2. Sparse cloud and camera alignment

<img src="../../assets/workflow_sparse_cloud.png" alt="Sparse cloud with aligned cameras and AprilTags" width="800">

COLMAP aligns the cameras as a panorama rig (31 min 19 s). 425 of the 463
panoramas are registered. The 38 missing ones belong to a low camera pass
(bath, office, entrance, WC and the dining window); other passes cover the same
rooms. The sparse cloud has 41,972 tie points (40,214 shown in the viewer). The
eight AprilTags TAG3 and TAG5 to TAG11 are detected and triangulated. Their
known size of 150 mm gave a scale factor of 1.157 (128.2 to 130.5 mm measured
before scaling, all tags within 1.2 %, the largest deviation is 1.10 %). See
[AprilTag scale and georeferencing](../apriltag_scale.md).

## 3. Dense cloud before refinement

<img src="../../assets/dense_cloud_before_refinement.png" alt="Dense cloud before step 6" width="800">

COLMAP dense stereo and fusion yield 5,206,811 points (2 h 51 min). The image
shows this cloud directly after classification, before step 6. Gaps on white
walls and floor, noise, and see-through areas are visible.

## 4. Dense cloud after "Improve & filter" (step 6)

<img src="../../assets/dense_cloud_after_refinement.png" alt="Dense cloud after step 6" width="800">

The depth prior (Depth-Anything V2 Large in this run; the default is now
MoGe-2, `depth_prior` in `config/colmap.yml`) and
depth fill add 15,622,631 points. Surface fusion
snaps the points onto one fused surface, merges duplicates and removes mirror
phantoms, see-through and hidden points, leaving 3,638,080 points. Step 6 took
2 h 23 min. See [Improve & filter (step 6)](../../README.md#improve--filter-step-6).

## 5. Semantic classification

<img src="../../assets/dense_cloud_clas.png" alt="Classified dense cloud" width="800">

SAM3 (SegEarth-OV3) labels 1,822 images. Multi-view voting and, in step 6, the
superpoint vote (29,561 superpoints, 5.7 % of the points changed) assign a LAS
class per point; colours are LAS classes. The class coverage is 85.4 %, and 132
object instances are found. Classification took 1 h 51 min. See
[Semantic classification](../../README.md#semantic-classification) and
[Object instances](../instances.md).

## 6. Clean DXF plan

The DXF and IFC export is created automatically after processing (the project
setting **Create DXF/IFC automatically after processing**, default on). The
**DXF/IFC** page shows the result and lets you recompute it with **Compute
everything**.

<img src="../../assets/indoor_v13_dxf.jpg" alt="DXF/IFC page with the clean plan of the apartment" width="800">

Screenshot re-exported in English with the current version; areas and dimensions
can differ slightly from the values of the documented run below.

The clean plan (orthophoto variant) is in true metres from the AprilTag scale
and has the entrance door at the top. Its six rooms go from door to door and
carry name and area:

| Room | Area |
|---|---|
| Guest WC (Gäste-WC) | 3.21 m² |
| Bathroom (Bad) | 5.11 m² |
| Hall (Flur) | 2.74 m² |
| Living / Kitchen (Wohnen / Küche) | 48.71 m² |
| Bedroom (Schlafen) | 18.19 m² |
| Office (Büro) | 13.12 m² |
| Total | 91.08 m² |

Kitchen, living room and the entrance area are one room because no door
separates them. The bedroom is joined to the hall by a passage. The plan has
these openings:

| Opening | Count | Width |
|---|---|---|
| Interior doors | 4 | 0.75 m, 0.85 m, 0.95 m, 0.95 m |
| Entrance door | 1 | 0.92 m (gap in the plan) |
| Passage (no door) | 1 | 1.59 m (see the limits in section 7) |
| Windows | 4 | 1.64 m, 1.74 m, 1.76 m, 2.09 m |

The four interior doors are drawn with their open leaf on the measured hinge
and swing side. Walls are double lines: a wall with two scanned sides stands
on both of them where they can be paired, and the lintel above an opening has
the same faces as its wall. Rooms end at the measured wall face; a wall ledge
that was measured ends the room, and a room never overlaps its neighbour.
The kitchen is a U shape with a diagonal corner unit at its measured angle, a
peninsula with a bar top, a tall row, one upper cabinet, a sink, a cooktop, an
oven and a fridge. The plan also holds the sanitary symbols, the built-in
units and the furniture outlines with their heights. Chairs are drawn only
where they were detected, and tables have their measured size.

The exported DXF additionally holds the dashed layer `A-CLNG-OBJ` for objects
on the ceiling and the furniture outlines of the 3D reconstruction; the
preview on the page does not show these two. A 3D DXF
(`test_home_v13_tag_1_3d.dxf`) is written next to the 2D file. See
[DXF export](../../README.md#dxf-export) and
[Orthophoto clean plan](../ortho_plan.md).

## 7. IFC model

**Compute everything** runs orthophoto, segmentation, clean plan, **Refine
openings**, clean plan again, DXF export and IFC export (with the 3D DXF).
**Refine openings** measures windows and doors on their wall planes from the
SAM3 masks of the cube-face photos and from the point cloud: width, sill
height (BRH), head height (STH), mullions and open leaves. A window head is
taken from the points when they clearly disagree with the photo. DXF and IFC
are written from the same building model (`plan_model.json`), so walls,
rooms, doors and windows match.

<img src="../../assets/indoor_v13_ifc.jpg" alt="IFC viewer with the whole flat from above" width="800">

| IFC content | Result |
|---|---|
| Walls | 20 (from 38 wall pieces) |
| Spaces | 6 |
| Doors / windows / passages | 5 / 4 / 1 |
| Furniture items, screens included | 42 |
| Furniture shapes: parts / mesh / footprint body | 22 / 12 / 8 |
| Screens | 4 (TV and 3 monitors) |
| Ceiling objects | 21 (9 spots, 4 lamps, 4 ventilation grilles, 2 pendant lights, 2 of unknown type) |
| Columns / beams / stairs | 0 / 0 / 0 |
| IDS failures | 0 |
| EXPRESS findings | 0 |
| Steps at openings (over 5 mm) | 0 |
| QA result | IFC4 OK, re-import OK |
| DXF/IFC computing time | 9 min 03 s |

The viewer splits the 42 furniture items into *Furniture* (28), *Sanitary* (6),
*Appliances* (6, screens included) and *Other* (2). Element types can be shown
or hidden; ceilings, spaces and openings are hidden by default so the view
looks into the apartment.

<img src="../../assets/workflow_ifc_window.png" alt="Picked window with its properties" width="800">

A click on an element highlights it and opens its properties. The picked
window is 1.74 m wide and 1.15 m high, with sill height (BRH) 1.00 m, head
height (STH) 2.14 m and 1 mullion.

<img src="../../assets/indoor_v13_ifc_kitchen.jpg" alt="IFC kitchen with diagonal corner unit, peninsula and bar" width="800">

The kitchen follows the scan: the diagonal corner unit has its measured front
and carries the sink, the peninsula ends in a bar top, and the tall row, the
oven tower and the upper cabinet stand where the points are. Ceiling objects
are hidden in this image.

<img src="../../assets/indoor_v13_ifc_objects.jpg" alt="IFC furniture, screens and ceiling objects" width="800">

Walls, doors and windows are hidden in this image. Furniture is built from its
own points as parts (table top and legs, seat and back, boxes), as a compact
mesh, or as the footprint body where the points are too few. Screens are thin
panels taken from the SAM3 masks and the points. A shelf on the wall keeps its
measured bottom, and built-in units have readable names (for example
*Hochschrank*, *Oberschrank*, *Einbauschrank*). Ceiling objects have their own
element type in the viewer and stay visible while the ceilings are hidden.

Measured against the cloud, the model is close where the scan has evidence:
wall faces with face evidence 0.0 to 1.5 cm, door heads within 5 cm, window
heads within 4 to 9 cm, kitchen faces 1 to 3.5 cm and the upper cabinet front
6 cm.

Limits of this result:

- The passage between the hall and the bedroom is modelled about 0.7 m too
  wide: that wall has almost no points in this recording.
- A few continuation walls stand 3 to 5.5 cm off the scanned face.
- The head of the large living-room window is about 5 to 9 cm too high; the
  evidence grid is 5 cm.
- The rules were developed on earlier recordings of the same flat. This
  recording is the first independent test, but it is still one flat; the other
  tests are synthetic ([bench](../../README.md#synthetic-indoor-bench)).
- Furniture and objects need evidence in the points or masks. Small dark
  monitors and small ceiling fixtures can be missing or inaccurate, and
  irregular shapes stay rough.
- The entrance door has no wall-plane measurement: its width is the gap in the
  plan, and its head is a default value (about 2 m).
- Outer wall faces were not scanned. Where the second face is unknown, the
  wall thickness is assumed (0.21 m for the outer walls here).
- The combined IFC for several storeys is tested on synthetic data only; this
  flat has one storey.
- Stairwells: level detection also finds an upper storey whose floor points
  carry another class (stairs or unclassified landings). A horizontal peak of
  these classes on a slab under a ceiling counts as a floor
  (`slab_floor_classes` in `config/dxf_export.yaml`), and each flight of stairs
  is assigned to the storey it leaves. This flat has no stairs.

See [IFC export](../ifc_export.md).

## 8. Project overview in the UI

<img src="../../assets/Overview.png" alt="Project overview in the English user interface" width="800">

The workflow panel tracks the steps (**Acquire imagery**, **Align cameras**,
**Add control points**, **Build dense cloud**, **Classify**, **Improve & filter**,
optional **Gaussian splat**, **Export LAS / PLY**, and **DXF/IFC export**) and
their computing times on one GPU. Step 3 (**Add control points**) shows the
number of AprilTags found, and step 1 (**Acquire imagery**) shows the extracted
frames while the video is processed:

| Step | Time |
|---|---|
| Prepare images | 10 min 12 s |
| Alignment | 31 min 19 s |
| Dense cloud | 2 h 51 min |
| Classification | 1 h 51 min |
| Improve & filter | 2 h 23 min |
| Other steps | 8 min 26 s |
| DXF/IFC | 9 min 03 s |
| Total | 8 h 05 min |

In the screenshot the source path is a placeholder. See
[User interface](../../README.md#user-interface).

## Other capture types

- [360 degree outdoor](outdoor_360.md)
- [Drone photos](drone.md)
- [Phone and handheld photos](phone.md)
