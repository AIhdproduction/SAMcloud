# Laser scan (E57)

[Back to the README](../../README.md#examples)

Registered laser scans from static tripod scanners (TLS) or mobile SLAM scanners are imported directly as E57 files. Because the scan is already measured and registered to scale, SAMcloud skips camera alignment and dense stereo matching, classifies the scan with SAM3 from its attached station images, exports semantic point clouds (including optional full-resolution LAZ per station or scan), splits multi-storey and outdoor areas, and builds 2D CAD plans (DXF), an IFC4 building model, and an optional AI review.

For capture preparation, coordinate systems, and E57 export settings, see the capture guide first.

---

## 1. Capture

Prepare your scan on site and export registered `.e57` files with 3D points, station positions (poses), and panoramas or camera images. Full instructions, scanner comparison (TLS vs SLAM), E57 content requirements, and error messages are in:

[Capture guide: laser scan (E57)](../capture/scan.md)

---

## 2. Create the project

1. Open **Projects** and use the **Create project** form.
2. Set **Capture type** to **Scan (E57)**.
3. Add one or more `.e57` files using **Select an E57 file** and **Another file**.
   - As soon as files are added, SAMcloud reads their headers (**Checking the files …**), checks registration, scanner type, vertical axis, coordinate metadata, and estimates storage on the project drive.
   - At the same time, it starts **Detecting indoor/outdoor: station X of Y. The project can already be created.** You do not have to wait for every station preview before clicking **Create project** if the rest of the check is green.
4. Review the detected settings:
   - **Scanner type**: **Detect automatically**, **Static scanner (TLS)**, or **Mobile scanner (SLAM)**. Click **What is this based on?** to inspect the detected image/block evidence.
   - **Indoor / outdoor**: **Automatic per station**, **Indoor**, or **Outdoor**. For mixed scans or uncertain stations, expand **Stations** to filter by name or **Group** and override individual stations to **Indoor**, **Outdoor**, or **Automatic**.
   - **Coordinate system of the scan**: **Automatic from the file**, **Local (no national system)**, or a configured system such as `EPSG:2056` (`LV95`).
   - **Point spacing indoors** (default `5 mm`) and **Point spacing outdoors** (default `10 mm`). Smaller values keep more points during import thinning, requiring more RAM and disk space.
5. Enter a project name and click **Create project**.

---

## 3. What a scan project skips (and why)

A registered laser scan already contains metric 3D geometry and calibrated image poses. Because of that, SAMcloud skips all photogrammetry reconstruction stages and hides photo-only pages:

| Skipped or hidden item | Why it is skipped |
|---|---|
| **Build sparse cloud** & **Sparse cloud** page | Scan stations already have registered positions and orientations |
| **AprilTag search** & **Control points** page | The scan is already metric (`1:1`), so AprilTag scaling and ground-control point bundle adjustment do not run |
| **Build dense cloud** | The E57 laser points replace dense multi-view stereo matching |
| Photo-based geometric refinement filters in step 6 (depth prior, depth fill, plane fill, surface fusion, point removal, geometric refinement) | Laser points are direct range measurements; SAMcloud only runs **Improve & filter** rules adapted for scans (neighbour fill, flat-surface continuation, reflection removal, moving-person filtering, and stair/door/open-air cleanup) |
| **Gaussian splat** | Laser scan projects have no photogrammetry image set trained as a splat |

In **Settings**, photo-only sections (**Coordinate systems**, **Ground control points**, **Classification** parameters, and **Storage** options for kept stereo intermediates) are hidden as well.

---

## 4. Workflow and settings

On **Overview**, a laser scan shows only the five stages needed:

1. **Import the scan (E57)** (`import_scan`): Reads all E57 blocks and images into a temporary `.importing` folder, creates virtual `1 m` stations for SLAM scans, verifies image masks, splits spherical panoramas into six cubemap faces, thins points to the configured indoor/outdoor grid (`scan_1cm.laz` and `scan_delivery.laz`), and publishes to `products/dense/` only after the entire import succeeds.
2. **Classify** (`classify`): Masks moving persons and vehicles in images, runs SAM3 indoor and/or outdoor segmentation per station (`native+coarse` tiling by default), transfers class votes and instance IDs onto the thinned point cloud, applies geometric scan rules (glass/mirror reflection filtering, moving-person flagging, stair/door/ground/fence rules, open-air correction for terraces/yards, `5 cm` neighbour fill, and flat-surface continuation up to `2.5 m`).
3. **Prepare point cloud & images**: Runs the post-classification stages needed for viewing, CAD, reporting, and full-resolution output:
   - **Viewer cloud**: Writes `classified.ply` / `classified.las`, instance metadata, and builds the Potree 3D octree (`products/viewer/potree/dense/`).
   - **Privacy masks**: Pre-computes person, screen, and licence-plate blur masks on station images (required before any image can go to AI review or sharing).
   - **Checkpoints**: Evaluates deviations if optional surveyed checkpoints were uploaded.
   - **3D lines**: Detects straight 3D edges from the station images (`lines3d/lines3d.npz`) for CAD wall/opening/facade alignment.
   - **Full resolution cloud**: Transfers the 2 cm semantic cell classes onto every original point from the E57 files and writes classified `.laz` archives per station or scan.
4. **Export LAS / PLY**: Marks the LAS/PLY deliverables ready (`classified.las`, `classified.ply`, `scan_1cm.laz`, `scan_delivery.laz`, and `scan_full/`).
5. **DXF/IFC export** (`cad`): Splits storeys and outdoor terrain/buildings if needed, builds orthophotos and clean 2D DXF plans, builds the IFC4 building model, and optionally runs the **AI review** before writing final DXF and IFC exports.

### Adjusting scan settings and optional checkpoints

On **Settings**, you can review or adjust **Scanner type**, **Indoor / outdoor**, **Coordinate system of the scan**, and **Point spacing** before re-running (E57 file paths are locked once processing begins). Changing these settings requires re-running from the start for the changes to take effect.

You can also upload **Control points for checking (optional)** (`name, x, y, z` in **LV95 + LN02**) on **Settings** (see [Control points and targets](../control_points.md)). Upload is locked while a run is active. These checkpoints only measure accuracy against the point cloud for the processing report and never shift or warp the scan.

---

## 5. Multiple storeys, multiple buildings, and AI review

### Multiple storeys

Indoor and mixed scans are automatically divided into storeys during **DXF/IFC export** using the scan CAD profile (`config/scan_profile.yaml`):

- Minimum floor cluster area: `25.0 m²`
- Maximum floor-to-ceiling height: `9.0 m`
- Maximum slab thickness between storeys: `1.5 m`
- Maximum wall thickness: `0.9 m` (minimum ceiling height `2.0 m`, 2 cm wall/ortho grid)

Storey names are inferred from station naming (such as `EG`, `1OG`, `UG`) or elevation order, written as split clouds under `products/scan_cad/`, and processed up to 3 storeys in parallel. When openings are not yet detected by point gaps alone, SAMcloud also checks station panoramas with point depth (`photo_openings`).

If you re-run storey splitting and the detected storey count or layout changes, SAMcloud moves assistant edits and drawings of replaced storeys safely into `products/assistant/deleted/` and `products/outdated_storeys/` instead of deleting them silently.

### Multiple buildings and outdoor site

- **Mixed indoor/outdoor scan:** Points belonging to outdoor stations (and corrected open-air terraces/courtyards) are separated into a nested site project under `products/scan_cad/outdoor/`. SAMcloud detects the roof belonging to the scanned interior building (`own_roof.json`), plus any other complete neighbouring buildings that extend down to the ground, as well as terrain, roads, fences, and vegetation. Everything is merged into one combined IFC (`products/bim/building/<project>.ifc`) and a site plan (`<project>_Site_clean.dxf`), with surroundings quietly overlaid on the ground-floor plan.
- **Purely outdoor scan:** Runs the outdoor pipeline directly with the scan profile (no indoor storey split), creating the site cloud, clean site DXF, and outdoor IFC model.

### What the AI review does for scans

When enabled (and once **Privacy masks** succeed), the AI review checks each storey (indoor review: walls, wall faces, doors, windows, furniture, ceiling objects, rooms) and the outdoor site separately (`site` review: building footprints, roof forms, roads, fences, vegetation):

- Every station image sent to the AI model passes privacy blurring first (people, faces, screens, and licence plates blurred fail-closed; images without a mask are withheld).
- Because scans have no Gaussian splat, the AI review relies on the classified point cloud, `3D lines`, plan/section/dossier renders, and privacy-blurred station images.
- Fixes made on individual storeys or the outdoor site are written back into the combined `building.ifc` and site DXF files.

---

## 6. Full-resolution export and where results live

The **Full resolution cloud** sub-step runs automatically at the end of **Prepare point cloud & images** and writes one classified `.laz` file per station (for static scans) or per scan block (for mobile scans) at the original E57 point resolution, assigning each point the semantic class of its 2 cm voxel cell.

- On **Overview**, once finished, the **Full resolution cloud** card shows the output folder path and a **Show in Explorer** button (on local installations).
- If full-resolution export was skipped, interrupted, or failed earlier while the classified cloud succeeded, **Overview** shows an **Export LAS in full resolution** button so you can run or resume it later without repeating classification (`scan_full.json` skips already finished `.laz` files).

### Output files by folder

| Folder / path | Contents |
|---|---|
| `products/dense/` | Imported scan working store, thinned cloud, camera metadata, visibility/intensity/station indices, and `scan_origin.json` |
| `products/scan_classes/native+coarse/` | `scan_1cm.laz`, `scan_delivery.laz` (every thinned point + reflection/moving-person flags), tile cache (`sam/`), `report.json`, and `scan_full/` (full-resolution per-station/scan `.laz` files + `scan_full.json`) |
| `products/classified/` | `classified.ply` (local coordinates), `classified.las` (scan CRS, e.g. `LV95`), `instances.json`, `fine_labels.json` |
| `products/viewer/potree/dense/` | Potree 3D viewer octree for **Dense cloud** |
| `products/scan_cad/` | Per-storey split LAS clouds (`level_1.las`, ...), `clouds.json`, `own_roof.json`, and nested `outdoor/` site project |
| `products/dxf/<level>/` & `products/dxf/export/` | Clean orthophoto data, per-storey `<project>_<level>_clean.dxf`, `<project>_<level>_3d.dxf`, and `<project>_Site_clean.dxf` |
| `products/bim/<level>/` & `products/bim/building/` | Per-storey IFC intermediates and combined `<project>.ifc` |
| `lines3d/lines3d.npz` | 3D edges extracted from station images |
| `reports/` | `scan_import_report.json`, `scan_cad.json`, `run_summary.txt`, `auto_dxf.json`, and generated `protocol_*.pdf` reports |

---

## 7. View, report, share, and troubleshooting

- **Inspect the 3D result:** Open **Dense cloud** to inspect the RGB or class-coloured point cloud, filter classes or height slices, click instances, and toggle the **IFC** overlay. Open **DXF/IFC** to review storeys, edit plans manually or with the [AI assistant](../assistant.md) (see also [AI review](../ai_review.md)), inspect 3D IFC elements, and re-export DXF/IFC.
- **Processing report (PDF):** On **Overview**, open the **Processing report** card and click **Create report (PDF)** (available once **Prepare point cloud & images** is finished). If optional checkpoints were uploaded, the report includes checkpoint accuracy.
- **Share by QR code** ([guide](../sharing.md)):
  - Click **Share (QR)** on **Dense cloud** to publish the classified point cloud.
  - Click **Share project** on **Overview** once the classified cloud, clean DXF, and IFC model exist to publish a single link containing the 2D plans, 3D point cloud, IFC model across all exported storeys/site, and optionally privacy-blurred station photos (without EXIF or splats).

### What to do when a step fails

SAMcloud records stage progress in `products/scan_run.json` and CAD progress in `reports/scan_cad.json`, so an interrupted run resumes from completed checkpoints:

- **Import failed partway:** Because E57 import writes into `products/dense/.importing` and moves to `products/dense/` only when done, an aborted import leaves no half-written cloud. Check free disk space and E57 error messages in the log, then start processing again.
- **Classification interrupted:** Completed view tiles are cached under `products/scan_classes/sam/`; restarting processing picks up from cached tiles without redoing finished views.
- **An optional post-processing sub-step failed (`Viewer cloud`, `Privacy masks`, `Checkpoints`, `3D lines`, `Full resolution cloud`):** The core classified cloud remains valid and **Overview** marks the affected sub-step as partial or failed with the reason.
  - If `Privacy masks` failed (for example no free GPU VRAM), image-based AI review and photo sharing stay disabled/withheld safely; fix GPU availability and re-run **Prepare point cloud & images**.
  - If `Full resolution cloud` failed or stopped early, click **Export LAS in full resolution** on **Overview** to resume missing `.laz` files.
- **DXF/IFC or AI review failed:** Re-open **DXF/IFC** or start **DXF/IFC export** again from **Overview** once the classified cloud and 3D lines are ready; if one storey failed during parallel processing, check the log or run that level individually on **DXF/IFC**.
