# IFC export

On indoor projects **Compute everything** (in both views under **DXF/IFC**:
**DXF** at `/dxf/plan`, **IFC** at `/dxf/ifc`) produces the clean DXF plan, a 3D DXF and an IFC4 building model
with one button. All come from the same building model, `plan_model.json`, so
walls, rooms, doors and windows are identical in the DXF and the IFC. The code
is in `samcloud/bim/` (export, viewer assets, 3D opening refinement); the jobs
are in `samcloud/dxf/jobs.py`.

For outdoor drone projects without indoor rooms, these jobs skip the
refinement and the indoor IFC step and log "IFC export: indoor only"; their
site IFC comes from the environment chain (`samcloud/drone/run_environment.py`,
published to `products/bim/site/`). For combined indoor and outdoor captures
(`class_set: both` or `auto`), `samcloud/scan_cad/outdoor.py` processes the
outdoor zone (`products/scan_cad/outdoor/`) and `samcloud/bim/building_export.py`
merges the surrounding site with all indoor storeys into the building IFC.
Laser scans also export indoor and multi-storey building IFC models through
`samcloud/scan_cad/`.

## Stages

**Compute everything** (`run_all`) runs, for an indoor level:

| # | Step | Result |
|---|---|---|
| 1 | Build orthophoto (`ortho`) | true orthophoto, height rasters |
| 2 | Segment orthophoto (`segment`) | per-pixel class raster |
| 3 | Generate clean plan (`clean_plan`) | `plan_model.json`, first plan pass |
| 4 | **Refine openings** (`refine_openings`) | `openings_3d.json`; the clean plan is generated again with the refined openings |
| 5 | Export DXF (`export`) | `<project>_<level>_clean.dxf` |
| 6 | **Export IFC** (`export_ifc`) | `products/bim/<level id>/`, `<project>_<level>_3d.dxf` in `products/dxf/export/`, and with several levels `products/bim/building/` |

Steps with a fresh cache are skipped unless **Force** is ticked. The page lists
the status of every step (orthophoto, segmentation, clean plan, refine
openings, DXF export, IFC export). The steps 1 to 3 and 5 are described in
[Orthophoto clean plan](ortho_plan.md).

## Refine openings

The 2D plan finds windows and doors in the orthophoto. **Refine openings**
measures them again on the wall planes, in the manner of a RoomPlan scan
(`samcloud/bim/openings3d/`, settings in `config/bim_openings.yaml`):

- Every wall plane gets a 5 cm grid. The cube-face photos (`front`, `back`,
  `left`, `right`) that look at the wall are chosen, SAM3 window and door masks
  are computed for them, and each grid cell collects votes. The masks are
  projected with the COLMAP poses; a depth buffer of the cloud removes cells
  that are hidden behind furniture or other walls.
- The point cloud adds evidence: gaps in the wall points, window and door
  points, and the height of the lintel.
- **Mullions** are detected inside windows, and a window band that mullions
  split into several parts is merged into one window. **Doors** are snapped to
  the gaps of the plan and get their head height from the points.
- A cell that no photo or point saw is *unknown*, not "wall" or "opening".
  Doors with a glass leaf are flagged (`glazed`).
- **Doors, passages and openings that are none** (`classify.py`, `frames.py`,
  `leaves.py`). The door-class points (Cyclone 103) of the classified cloud are
  the usable signal (the photo masks merge the frame into "door"). For every
  door candidate the refinement measures the casing: two jamb strips (door-class
  points from 0.10 m inside to 0.18 m outside the opening edge over the height
  of the opening; a wider door-class run outward of the jamb is a flat leaf, not
  a casing) and the head strip, and the head height: the lowest height above
  1.6 m where half of the columns inside the opening hold points. The headroom
  is the ceiling minus that head (`headroom_m`). The rules:
  - **door**: a jamb strip and the head strip, or a closed leaf filling the
    opening, or a lintel on an observed wall (headroom at least 0.15 m and a
    measured head of at least 1.85 m or 0.66 of the storey height). A lintel
    door that the 2D plan did not see also needs 60 % of its cells measured
    free and floor points under half of its width;
  - **passage**: no door evidence, headroom below 0.15 m and the opening cells
    measured free of points; one that the 2D plan did not see also needs the
    floor under it. It stays an `IfcOpeningElement` without `IfcDoor`, rooms
    on both sides are one room;
  - **no opening**: neither door evidence nor a measured free gap (unobserved,
    blocked by furniture in the wall band, or not on the observed wall): the
    candidate is dropped and the wall closes. Weak evidence (one jamb strip or
    only the head strip, door-class points in the gap) keeps a door the plan
    had.
  Every number is stored in the opening's `evidence` text and in the fields
  `headroom_m`, `frame_jambs` and `head_frame`; the measured head replaces the
  2.0 m default (`head_m`).
- **Open leaves**: a hinge-ray search around both jambs of a door finds the open
  leaf (0.5 to 1.3 m long, door high, at least 25 degrees open) and gives
  `hinge_side`, `swing_side`, `leaf_angle_deg` and `leaf_detected`. A leaf alone
  never makes a door, it is assigned only to a door that carries its hinge at its
  own jamb (a leaf two doors both find belongs to the closer jamb). Passages
  never carry a leaf. In the DXF such a door is the `DOOR` block on the
  measured hinge, swinging to the measured side, plus its jamb lines; in the IFC
  it sets the operation (below).
- **Exterior and entrance doors**: wall lines are scanned for door frames (two
  jamb strips or one, plus the head strip; a closed leaf in the wall plane counts
  as a casing) where no opening exists yet. A found frame becomes a door of the
  measured width hosted on its wall; a flat leaf lying against a wall, a single
  jamb or an empty gap never does (`scan:` in `config/bim_openings.yaml`).
- **Strong point evidence** (`strong_points` in `config/bim_openings.yaml`, `samcloud/bim/openings3d/strongpoints.py`):
  a hole that has no photo vote is not counter-evidence. When window-class points fill it densely (at least 1000
  points, 5 per grid cell, door-class points times 3 not above the window points, wall-class points at most 3 times
  the window points, at least 0.4 m wide) the window stays. A photo vote against it (door evidence, a visible wall) or
  weak window points still drop it. Glass of an interior wall still needs the photo vote.
- **Glass through several storeys** (`samcloud/bim/openings3d/storeywindows.py`): strong window points on a wall the plan does
  not call exterior stay a candidate (`unconfirmed`, source `storey`); they become a window when a window of the adjacent
  storey ends at the slab between them at the same place. The automatic export checks this again after all storeys are
  computed and updates the storeys concerned (`levels_updated` in `reports/auto_dxf.json`).
- A floor gap is split at the body of a crossing wall line, and a gap that ends at such a wall
  is bounded by its face (a door beside a corner), `doors.junction_gaps: true`. A door kept by its
  lintel alone needs floor points under half of its width also where the plan saw a door
  (`classify.seeded_lintel_needs_floor: true`), so a gap behind a washbasin under a head is no door.
- Two optional refinements are off by default and leave `openings_3d.json` byte-identical while
  off: `line_edges` (edges of an opening from the class-aware jamb and head 3D lines in
  `lines3d.npz`) and `window_mirror_evidence` (detected window planes as positive evidence, mirror
  planes as a guard so a mirror never becomes an opening).
- Without CUDA or usable photos the refinement falls back to points only. On
  any other error the plan keeps its 2D openings and the log shows a warning.
  When code or plan settings change during a run the refined openings cannot
  be applied; the log then says `REFINED OPENINGS NOT APPLIED` and the run
  has to be repeated.
  The refinement is idempotent: it always starts from the first plan pass and
  its freshness depends on the walls, so plan and refinement cannot loop.

The result is `openings_3d.json` next to `plan_model.json`. In the DXF, window
blocks carry the attributes `BRH` (sill height, Brüstungshöhe), `STH` (head
height, Sturzhöhe) and `MULLIONS` (count); door blocks carry `H` (head height)
and `GLAZED`. The mullions are drawn as lines on `A-WIND`.

## One source for DXF and IFC

`plan_model.json` holds what was measured plus the accepted edits. An export never writes into it, so stored edits
always find their elements and undo, redo and a recalculation give the same result with and without an export.
Where the scene builder has to adapt the plan (closing the wall shell, merging two measurements of one wall, moving an
opening out of a wall join), it does so once in `build_scene`; the IFC and the 2D DXF are both written from that scene
and show the same elements with the same sizes.

- Collinear wall segments separated by openings or cross-walls snap onto one
  straight line (`per_line`), take the length-weighted measured mean thickness,
  and share an aligned face (room side, else door jamb face, else aligned face)
  so reveals stay flush. A merge never gives a piece the thickness of another
  one that differs by more than 5 cm (preserving thicker pillar or chimney
  strips), and a wall does not grow over a stretch where a thinner piece was
  measured.
- Crossings split into T-junctions, overlapping parallel walls trim without
  cutting opening hosts, and walls with stored user edits stay untouched by
  automatic wall cleanup. Slanted walls (off the main axes) and curved walls
  keep their measured angle and geometry.
- A width or place set by an edit is built as set. A wall that ends inside such an opening is reported.
- Mitres that would leave less than two thirds of a short piece are none: the other wall ends at its face.
- A part of less than `rooms.min_part_m2` (0.5 m2) that a wall cuts off a room is no room.

Every export compares the scene with the plan (`samcloud/bim/as_built.py`). A departure of more than 2 cm or an element
that is not built is a warning in `qa.json`, `export.json` and `last_export.json`. Measured wall thicknesses, openings
and rooms may be adapted by up to 5 cm (never a size set by an edit); these adaptations are listed in `qa.json` under `plan_deviations.adapted`.
A wall with less than two thirds of its measured body (length x thickness, without what other walls cover) is a deviation
too (`body`), in the scene, the DXF and the IFC. After the AI review the
finished DXF and IFC files are also compared with each other: outlines of walls, openings and rooms within 2 cm.

## IFC content

`samcloud/bim/export.py` builds a scene from `plan_model.json` (defaults in
`config/bim_scene.yaml` and `config/bim_export.yaml`) and writes IFC4:

- project, site, building and one storey (`IfcBuildingStorey`);
- `IfcWall` with `IfcOpeningElement` voids, joined at corners and T-junctions,
  with the measured height where there is one. An opening takes both faces of
  its host wall, so lintel, sill and jambs are flush with it. The scene builder
  (`config/bim_scene.yaml`) closes the wall shell: a free wall end that stops short of another wall
  body (gap under `walls.closure.end_reach_m`, no opening in it) is extended to it and joined, a slit
  up to 6 cm between parallel pieces is closed, and larger gaps stay passages; a wall at least 75 %
  as high as the ceiling beside it runs up to that ceiling (`walls.full_height`); measured wall
  thicknesses are built as measured, one straight wall line with their common mean
  (`walls.standard_thickness.keep_measured`; `false` snaps them to the nearest standard, interior
  0.10 to 0.25 m, exterior 0.175 to 0.40 m, within 3 cm);
- `IfcDoor` and `IfcWindow` hosted in the walls with their lining and panel
  properties. A measured door width and head are built as measured
  (`openings.standard_doors.keep_measured`), the standard is the nominal size in the properties. With
  `keep_measured: false` door sizes snap to Swiss standard sizes (`openings.standard_doors`: nominal
  leaf widths 0.60 to 1.10 m, double doors 1.20 to 1.80 m, heights 2.00 to 2.20 m, default 2.00 m,
  entrance door 2.10 m); the modelled opening is the nominal size plus a frame of 0.025 m on each
  side (`frame_allowance_m`), and the same 0.025 m is the `IfcDoorLiningProperties`
  `LiningThickness` (the door's `lining_thickness`), so the leaf has the nominal size. A measured size
  outside the tolerance is kept and flagged. Snapping of window sizes (`standard_windows`) is off
  by default. Windows have a lining, mullions, panes and a `PartitioningType`.
  A door with a measured open leaf gets `OperationType` `SINGLE_SWING_LEFT` or
  `SINGLE_SWING_RIGHT` from its hinge and swing, named as IFC4 defines it: seen
  from the side the door opens towards, the hinge is on the left (a door hinged
  at the `-axis` end of its opening that swings to the `-normal` side, or one
  hinged at the `+axis` end that swings to the `+normal` side, is
  `SINGLE_SWING_LEFT`); the properties `HingeSide`, `SwingNormalSide` and
  `LeafOpeningAngleDeg` repeat the measurement and the property panel of the
  viewer shows them. Without a measured leaf the operation stays the default.
  A passage is only the `IfcOpeningElement` in its wall (no `IfcDoor`);
- `IfcSpace` per room with name and area (door reveals belong to the spaces)
  and the source of its floor and ceiling height, `IfcSlab` for the floor and
  `IfcCovering` for the ceilings, per room and flat, sloped, stepped, or with two planes.
  With `ceiling.cover_walls: true` (default) the room ceilings close over the wall tops of the
  storey (to the middle of an interior wall, over an exterior wall) and the walls end at the
  ceiling underside, so ceiling and wall do not overlap; a wall reaching only into the ceiling
  layer (a measured room ceiling a few cm below the storey height) is cut to the lowest ceiling
  underside over it instead of leaving a pit in the ceiling. Floors and ceilings have no holes
  except where a stair passes through: the ceiling over a stair of the level, the floor over a
  stair coming up from below. The floor under a stair that stands on it, gaps between room
  outlines, unscanned pockets and small parts of a two-plane ceiling are closed. Where a stair
  goes through, both the per-level IFC and the building IFC cut the stair footprint + 5 cm from the
  floor where the stair arrives and from the ceiling of the storey it starts in. The building IFC
  also opens the whole stair shaft where the point cloud shows neither floor nor ceiling in it: the
  same outline in every slab the shaft crosses except the lowest, and in the ceilings between them.
  Its opening can therefore be larger than the one in the per-level IFC;
- `IfcColumn` (rectangle or circle), `IfcBeam`, `IfcStair` with
  `IfcStairFlight` (straight, curved, winding/quartered, and spiral flights
  built tread by tread, plus round landings), and measured `IfcRailing`
  handrails, each only with evidence in the points (`structure` in
  `config/ortho_plan.yaml`, `samcloud/scan_cad/winding.py`,
  `samcloud/bim/core/ifc/stairs.py`);
- furniture and equipment from the plan, as `IfcFurniture`,
  `IfcSanitaryTerminal`, `IfcElectricAppliance`, `IfcAudioVisualAppliance`
  (screens), `IfcLightFixture`, `IfcSpaceHeater` or `IfcBuildingElementProxy`
  (mapping in `config/bim_furniture.yaml`, heights in `config/bim_export.yaml`),
  each with a type object and the property set `SAMcloud_Scan` (instance ID,
  label, semantic label, confidence, height source, layer, catalogue kind, size,
  shape source);
- objects on the ceiling on layer `A-CLNG-OBJ`, as `IfcLightFixture`,
  `IfcSensor` (smoke detector), `IfcFireSuppressionTerminal` (sprinkler),
  `IfcAirTerminal` (grille), `IfcAudioVisualAppliance` (projector) or a typed
  proxy when the kind is unknown.

### Optional room plane shell

`config/plane_shell.yml` (`samcloud/bim/plane_shell.py`, off by default, `SAMCLOUD_PLANE_SHELL=0|1`
overrides it) solves per room one floor height, one ceiling height (one sloped plane only when
strongly supported) and the faces and standard thickness of the walls beside it, from the classified
floor, ceiling and wall points and the wall-floor and wall-ceiling 3D lines. Wall faces move the
shared plan before the DXF and `plan_model.json` are written, so DXF and IFC stay identical; the
result is the `plane_shell` block of `plan_model.json`. Details in
[configuration.md](configuration.md).

### Shapes and objects from the scan

- **Furniture** (`samcloud/bim/furniture_recon/`, `samcloud/bim/object_models/`,
  `config/furniture_recon.yaml`): each item gets a shape from the points in
  its footprint. `shape_source` is `parametric` (parts such as table top and
  legs, seat, back and armrests, boxes, and clean parametric primitives — boxes,
  cylinders, cones, ellipsoids, domes, tapered extrusions, and extrusions with
  holes — in `object_models/` for sanitary fixtures, kitchen appliances,
  screens, ceiling/track/ring/star/multi-shade lamps, smoke detectors,
  sprinklers, grilles, projectors, and potted plants), `mesh` (compact closed
  mesh where no parametric family fits) or `footprint` (too little evidence, the
  footprint body stays). A part that is not measured is marked `symmetry` or
  `prior`. Chairs, tables, storage units, and kitchen inserts that the plan
  lost can be added from their scan instance; user-edited furniture and kitchen
  units are kept untouched. Shape rules: a table top is a rectangle or, when
  the measured corners agree with it, a circle / ellipse (a missing corner
  behind a laptop or chair never turns a table round); a rectangular top turns
  parallel to a wall within 4 degrees; top heights 0.30 to 1.20 m and
  thicknesses are clamped; a chair has a seat of 0.25 to 0.90 m, a back that
  follows the measured back points and rests on the seat edge, and four legs
  (prior legs when they are not measured); a sofa separates backrests and
  armrests following the measured points; a bed trims hanging blankets back to
  the rectangular sleeping surface so blankets do not inflate the bed size.
  With registered photos, `fit.photo_check` records whether the top rim
  projects onto image edges (information only, never changes the shape). The
  environment variable `SAMCLOUD_FURNITURE_RECON=0` switches the reconstruction
  off.
- **Room objects** (`samcloud/bim/room_objects/`, `config/room_objects.yaml`):
  wall-hung and resting objects keep their measured bottom, screens need both
  a screen label and a flat upright surface, and ceiling objects must reach
  the ceiling measured around them. Mirror images, curtain rails and glare are
  rejected. Sizes come only from measurements: the classified cloud, depth
  voxels that COLMAP supports and, for screens, photo outlines. A screen that
  has too few points can be measured from its mask outlines
  (`screen_masks.json.gz`, written by the classification): the same four
  corners must agree in at least three photos from different places and form
  an upright rectangle. Clouds classified before this file existed do not have
  it until they are reclassified.

### DXF = IFC

The indoor 2D DXF is drawn from the same scene as the IFC (`plan_sync.enabled` in
`config/dxf_export.yaml`, `samcloud/dxf/plan_sync.py`): wall bodies, doors, windows and passages,
rooms and furniture of the DXF are the IFC elements. Each entity carries its element id, IFC class and
IFC GlobalId as XDATA application `SAMCLOUD`. With `plan_sync.enabled: false` the cached
orthophoto drawing is exported instead. See [Orthophoto clean plan](ortho_plan.md#4-export).

### Outdoor element types

Outdoor projects get their IFC from the environment chain (see above); besides walls, roofs and
site elements it writes these building parts when they are measured: `IfcSlab` `ROOF` per roof face
and per canopy, `IfcWall` `PARAPET` on roof edges (layer `S-BLDG-PARP`), `IfcBeam` for roof beams
(`S-BLDG-BEAM`), `IfcColumn` for canopy supports (`S-BLDG-COLS`), `IfcChimney` for chimneys and flue
pipes (`S-BLDG-CHIM`), `IfcWindow` `SKYLIGHT` for roof windows lying in the roof plane
(`S-BLDG-SKYL`), and `IfcStair` with `IfcStairFlight` for outdoor flights of steps, contained in the
site with absolute heights and the property sets `SAMcloud_Stair` and `Qto_SAMcloud_Stair`
(`S-STAIR`, see [outdoor_stairs.md](outdoor_stairs.md)). Outdoor values are described in
[outdoor_attributes.md](outdoor_attributes.md).

Road markings (class `road marking`, code 82, DXF `S-MARK`) are written as `IfcAnnotation` "Markierung" and drawn as
yellow surfaces. Kerbs keep their axis on `S-CURB`; where a 3D edge pair or a cross section measures them, the top
edge (Oberkante) goes to `S-CURB-OK` and the bottom edge (Unterkante) to `S-CURB-UK`, the axis stays only in the
unmeasured gaps (`samcloud/environment/curb_edges.py`). See [facade_ortho.md](facade_ortho.md).

### 3D DXF and building IFC

The 3D DXF is the written IFC as meshes (`samcloud/dxf/writer3d.py`): metres,
IFC coordinates, one layer `3D-<IFC class>` per class, GlobalId, class and
name as XDATA. Spaces and opening voids are not written. A failure is logged
and does not fail the IFC step.

With more than one level `products/bim/building/<project>.ifc` combines the
levels into one building with one storey each and cuts the slab where a stair
arrives. In a stairwell the storeys are found even where the upper floors carry no floor-class points: a horizontal
slab of unclassified or stairs points above a ceiling, with a storey ceiling over it, is a floor (`levels.slab_floor_classes`
in `config/dxf_export.yaml`, `samcloud/dxf/levels.py`); the stair flights are assigned per storey band. Storeys stored by an older detector are detected again at the next automatic or page run
(the replaced ones stay in `previous_levels` of `products/dxf/state.json`); storeys edited on the page are kept, and so are storeys with
assistant edits unless the new detection only adds storeys. Projects from before the origin of the storeys was recorded keep
their storeys unless these are exactly the old detector's result; when the detection finds more storeys than stored, the job log says so:
use **Detect storeys again** on the DXF/IFC page. After a new detection compute every storey again: a plan whose storey no longer
exists, or whose floor lies more than 1 m from the stored one, is left out of the building IFC (with a line in the job log; no file is deleted). The point cloud overlay and the project share leave out the
products of such a storey too. A building IFC that shows replaced storeys and cannot be renewed yet stays, is marked `outdated` in `building.json`
and gets the "older than the current plan" warning in the IFC card until the next successful export. The levels must share plan frame and scale (within 1 %); otherwise
`building.json` gives the reason and no file is written. This is tested on
synthetic data only.

GlobalIds are stable: property and quantity sets of a product derive their GlobalId from the
product and the set name, so adding or removing an element does not renumber the others, and a
GlobalId that would occur twice in a file is replaced by a derived one.

Validation runs on every export: an **IDS** check against
`config/bim/samcloud.ids` (mandatory attributes per element class),
EXPRESS/schema checks and a re-import of the file. `qa.json` and `qa.html` also
check wall and ceiling overlaps and the consistency with the plan: counts of
walls, rooms, doors, windows, furniture, ceiling objects, columns, beams and
stairs, the room area, and `openings_consistency`, which compares every door
and window of the DXF plan with the IFC. `opening_flush` checks that lintel
and jambs are flush with their wall (5 mm): a step prevents "IFC4 OK", a
measured reveal is listed as `proven`, and an opening that is wider than the
space between two crossing walls is a warning under `blocked_spans`. The build report in `qa.json` lists the gaps that remain in the closed wall shell (`wall_gaps`); the
ceiling-to-wall overlap check does not count a ceiling that rests on a wall top. Every element must lie inside the storey's plan bounds plus a margin (5 m): needle
spikes and far vertices of rooms, floors and ceilings are repaired, any other element that leaves the
box is dropped with its dependants and reported (`build.extent_guard` in `qa.json`).

**Deviation to the point cloud** (`samcloud/bim/deviation_qa.py`, `deviation` in `qa.json`, a section
of `qa.html`): per furniture item the RMSE and P90 of the scan points to the model surface, the oriented
size of model and points, the footprint reaching into walls, the gap between its bottom and the floor,
and overlaps with other furniture; per wall the RMS and P90 of its points to the nearest wall face and the
covered share of its length. It is read only and never fails the export; the AI review uses it.

### Outputs

`products/bim/<level id>/`:

| File | Content |
|---|---|
| `<project>_<level id>.ifc` | the IFC4 model |
| `qa.json`, `qa.html` | validation and consistency report |
| `<stem>.validation.*`, `<stem>.ids.html` | raw validation and IDS reports |
| `model.glb`, `props.json` | viewer model and element properties |
| `export.json` | manifest with the hash of `plan_model.json`, counts, IDS failures |

The IFC is *fresh* while the hash of `plan_model.json` in `export.json` matches
the plan; after a new plan the page shows a "stale" notice. **Compute
everything** also repeats the IFC step when the 3D DXF is missing or older
than the IFC.

Command line (same code as the job, without the page):

```bash
python -m samcloud.bim.jobs export --project projects/<project> --level level_1
```

Exit codes: 0 ok, 1 failed, 2 cancelled.

## IFC viewer

Below the DXF preview the page shows the IFC model in 3D (`/api/bim/<level>/model.glb`,
`props.json` and `ifc`):

- element classes can be shown or hidden (walls, ceilings, ceiling objects,
  floors, doors, windows, columns/beams/stairs, furniture, sanitary, appliances
  with lamps, screens and radiators, built-ins, rooms, openings, other). The furniture of the plan is split over *furniture* (`IfcFurniture`), *sanitary*, *appliances* and *other* (proxies), so each count is a part of the total; ceilings,
  rooms and openings are hidden by default so the view looks into the flat,
  while ceiling objects stay visible;
- with several levels the model selector offers the combined building (all storeys) and
  the storeys can be switched on and off;
- a click selects an element and opens its property panel: name, class, type,
  GlobalId, for windows and doors the width, height, sill (BRH), head (STH),
  mullions and glazing, then the quantities and property sets;
- a horizontal section slider cuts the model at a chosen height;
- **Fit** and a full-screen mode; the IFC can be downloaded from the result
  card (**Download IFC**).

## Example results

The two projects below are processing runs of the same recording of one flat,
so they are no independent validation. The table and the totals after it are
from their earlier exports (2026-11-19), before the metric scale decision,
the wall corrections and the new objects; the dimensions still contain the
storey-height scale estimate. The export of the current code is shown in the
[indoor example](examples/indoor_360.md#7-ifc-model).

| | `test_home_v10_tag` | `test_home_v11_tag` |
|---|---|---|
| Rooms | 5 (Schlafen 19.4 m² including the hall behind the passage, Schlafen 13.0, Wohnen / Küche 46.8 including the entrance area, Bad 5.3, Bad 3.5) | 5 (Gäste-WC 3.1, Bad 5.4, Zimmer 13.7, Schlafen 20.5 including the small corridor behind the passage, Wohnen / Küche 48.6 including the entrance hall); 6 IfcSpace, a wall splits the bedroom into two pieces |
| Doors | 5 (entrance door 1.00 m, four interior doors 0.75 to 0.90 m, head 2.05 to 2.13 m), 4 of them with a measured open leaf, plus 1 passage (0.70 m, head 2.45 m, headroom 0.05 m) | 5 (0.80 to 1.60 m, head 2.00 to 2.08 m), 3 of them with a measured open leaf, plus 1 passage (0.90 m, head 2.45 m) |
| Windows | 2 in the living room: 1.74 m (BRH 1.09 m) and 1.80 m (BRH 0.80 m), each with 1 mullion | 2: 1.85 m (2 mullions, BRH 0.65 m) and 1.77 m (1 mullion, BRH 1.02 m) |
| Furniture | 46 items | 42 items |
| IDS failures | 0 | 0 |
| DXF vs IFC openings | identical | identical |

The QA report checks every room: its IfcSpace area must match the plan room within 3 % (plus 0.25 m² per room for door reveals); a room that the wall clipping split, shrank or dropped is listed and the summary then reads "with findings" (`room_area_check` in `qa.json`).
Rooms go from door to door and include half of each door reveal, so the room
areas add up to the measured interior floor, in those earlier exports 88.0 m² (v10) and 91.2 m² (v11) in
the plan; in the IFC the spaces, trimmed at the wall faces, add up to 87.4 m²
(v10) and 90.7 m² (v11). The kitchen run is part of the model (base cabinets
0.86 m and worktop to 0.90 m, sink and hob on it, upper and tall cabinets at
their measured heights).
