# Capture guide: laser scan (E57)

[Back to the README](../../README.md#examples) · Example: [Laser scan (E57)](../examples/scan.md)

**In short**

- Always export **3D points, station positions (poses), and images** (panoramas or camera photos with positions) into the E57 files.
- Register and level all stations in the scanner software before exporting.
- Keep static (TLS) and mobile (SLAM) scans in separate projects.
- Walk or place stations with clear lines of sight through doorways, into corners, and outdoors where facades meet the ground.
- For Swiss coordinates (`LV95`), export the coordinate metadata or use metric coordinates directly; surveyed checkpoints can be added later to check accuracy.

---

## Settings at a glance

| Item | Requirement or default | Notes |
|---|---|---|
| File format | Registered `.e57` | One file or several adjoining files in the same coordinate system |
| Images in E57 | Required (`JPEG` or `PNG`) | Spherical panoramas (`sphericalRepresentation`) or pinhole photos (`pinholeRepresentation`) with a valid pose; cylindrical panoramas are not supported |
| Max image size | 150,000,000 pixels per image | Optional `imageMask` is respected |
| Scanner types | Static (TLS) or Mobile (SLAM) | Detected automatically or chosen on project creation; never mix both in one project |
| Point spacing | `5 mm` indoors, `10 mm` outdoors | Allowed range in SAMcloud: `1 mm` to `1 m`; smaller spacing needs much more RAM, disk space, and time |
| Full-resolution archive | All original points kept | Exported per station (static) or per scan (mobile) as `.laz` with semantic classes from the 2 cm classification grid |

---

## What a usable scan needs

SAMcloud uses the 3D points for geometry and the attached photos for semantic classification (SAM3) and CAD checks. An E57 file only works if all three parts are present:

1. **Registered 3D points** (`data3D` blocks with XYZ coordinates and optional RGB or intensity).
2. **Station positions (poses)** so SAMcloud knows where the scanner stood or walked.
3. **Images with camera poses** (`images2D`) matching the scanned geometry. Scans without usable images are blocked on import because SAM3 classifies objects from images before transferring labels onto the points.

Static scans do not have to carry an image on every single scan block: if some auxiliary stations have no image, SAMcloud keeps their points and classifies them wherever images from other stations see those surfaces. At least a subset of stations must have valid images.

---

## Static scanner (TLS) vs mobile scanner (SLAM)

SAMcloud supports both static tripod scanners and mobile handheld or backpack scanners, and treats them differently during import and classification:

| Aspect | Static scanner (TLS) | Mobile scanner (SLAM) |
|---|---|---|
| Stations in SAMcloud | One station per scanner setup | Virtual stations placed roughly every `1 m` along the walking path (sorted by timestamp when available, otherwise by nearest neighbour) |
| Classification range | Full visible station range | Limited around each virtual station (`20 m` indoors, `40 m` outdoors) so distant points use closer trajectory views |
| Scanner type detection | Checked automatically during precheck | Detected automatically from image-to-block links, spatial spread inside blocks, and point depth from local origin |

Never mix static and mobile scans inside the same project. If SAMcloud finds clear evidence of both in one selection, it blocks project creation with `"Static and mobile scans cannot be in the same project."` If the automatic check is uncertain, set **Scanner type** manually under project settings before creating the project.

---

## Station placement and coverage

Good coverage improves both the geometric point cloud and the automatic CAD/IFC extraction:

- **Clear line of sight between setups (static):** Place stations so neighbouring rooms and corridors overlap visually through open doorways. Putting a station right in or just past a doorway gives views into both rooms and ties wall faces together cleanly.
- **Move smoothly and slowly through doorways (mobile):** Pause briefly or slow down when passing through narrow door frames and stairwells so SLAM drift stays low and panoramas stay sharp. Avoid sharp spins on the spot.
- **Cover corners and behind large furniture:** Classification transfers labels from images onto points (`5 cm` neighbour fill and up to `2.5 m` along smooth surfaces). Surfaces that no camera ever sees directly stay unclassified or thin.
- **Keep floors visible below the scanner:** SAMcloud checks up to 40 camera positions for a level floor at least `0.3 m` below and within `0.3 m` to `3.0 m` vertical distance. Scanning exclusively over steep ramps or narrow shafts without visible floor triggers a vertical-axis warning.
- **Capture outer building corners and roofs from the street or yard:** For outdoor or mixed projects, scan around all accessible sides down to the ground so neighbouring buildings and the roof perimeter of the scanned building can be separated cleanly from walls and vegetation.

---

## Light, doors, mirrors, and people

Because semantic classification reads the scanner's photos, lighting and scene cleanliness matter as much as laser range:

- **Lighting:** Avoid extreme backlight in front of bright windows or dark unlit rooms without HDR/exposure bracketing enabled on the scanner. Consistent, diffused light helps SAM3 tell doors, walls, glazing, and furniture apart.
- **Doors:** Prop interior doors either clearly open or clearly closed before scanning a storey. Half-open doors recorded from different angles in opposite positions create double door leaves in the point cloud and images.
- **Mirrors and glass:** Do not stand in front of mirrors or large glass fronts where the laser reflects. SAMcloud automatically suppresses reflection artefacts behind glass and mirrors during classification, but keeping operators out of reflections avoids false foreground geometry.
- **Moving people and operators:**
  - Static scanners: step behind a wall or stay outside the active field of view while photos and points are captured.
  - Mobile scanners: hold the rig steadily above shoulder/head level so your own body takes up as little of the bottom panorama view as possible. SAMcloud masks detected people in images and flags points on moving persons so they do not enter `classified.ply` / `classified.las` or DXF plans.

---

## Outdoors and mixed indoor/outdoor scans

SAMcloud handles purely indoor scans, purely outdoor scans, and mixed projects that combine a building interior with facades, balconies, gardens, or surrounding streets:

- **Indoor / outdoor choice:** Leave **Indoor / outdoor** on **Automatic per station** for mixed buildings. SAMcloud previews each station during file checking and refines outdoor stations (`open_air`) again during storey splitting so open terraces, courtyards, and roofs are not treated as closed rooms.
- **Station table adjustment:** When stations remain uncertain (`Uncertain stations: X. Please check them in the station list.`), open the **Stations** table in the create-project form, filter by **Search stations** or **Group** (derived from station names), select the stations, and switch them to **Indoor** or **Outdoor**.
- **Purely indoor vs purely outdoor:** Set **Indoor** when only an apartment or interior storey was scanned without exterior terrain; set **Outdoor** for streets, yards, and terrain without interior rooms.
- **Point spacing:** The defaults (`5 mm` indoors, `10 mm` outdoors) work well for architectural plans and site models. Larger projects on tight RAM may automatically coarsen the photo-transfer copy (`fused.ply`) while still keeping full thinned density for `scan_1cm.laz`, `scan_delivery.laz`, and full-resolution `.laz` exports.

---

## Coordinate systems (LV95) and surveyed control points

- **One coordinate system per project:** If you split a building across multiple E57 files, register them into the same coordinate system before exporting. SAMcloud allows chained adjoining files (for example storey 1, storey 2, and exterior overlapping sequentially), as long as no file sits more than `50 m` away from the nearest rest or uses a different scale (> `100×` coordinate magnitude difference).
- **Recognised metadata:** SAMcloud checks `coordinateMetadata` in the E57 header for `LV95` or `EPSG:2056`.
  - If metadata is missing, coordinates inside the Swiss `LV95` box (`E` between `2,480,000` and `2,840,000`, `N` between `1,070,000` and `1,300,000`) are assumed to be `LV95` with a warning.
  - Other coordinate strings show a warning and are treated as local unless you select a system explicitly under **Coordinate system of the scan**.
  - Unmodified E57 coordinates are preserved in outputs (shifted locally via `scan_origin.json` only during internal processing).
- **Surveyed checkpoints (optional):** Registered laser scans are already scaled and oriented, so SAMcloud does not warp or re-align the cloud to ground control points. You can still upload a surveyed checkpoint file (`name, x, y, z` in **LV95 + LN02**) on the **Settings** page after creating the project to measure independent deviations in the processing report.

---

## Registration and E57 export in the scanner software

Finish registration, cloud-to-cloud or target bundle adjustment, levelling (vertical Z axis up), and coordinate assignment in your scanner software before exporting. Then check these E57 export settings:

| E57 element | Required | Export setting | Why it matters |
|---|---|---|---|
| `data3D` points | Yes | Export registered XYZ (with RGB/intensity if available) | Forms the geometry; files without points are rejected |
| `data3D` pose | Yes (for static); optional per block on mobile | Include scanner pose / transformation matrix | Static scans without poses fail import; valid unit quaternion required |
| `images2D` | Yes | Include JPEG or PNG panoramas (`sphericalRepresentation`) or pinhole images (`pinholeRepresentation`) with valid `pose` | Needed for SAM3 semantic classification and privacy masks; cylindrical images (`cylindricalRepresentation`) are ignored |
| `imageMask` | Optional | Keep scanner self-mask / tripod mask if generated | Masked pixels are excluded from image projection |
| `coordinateMetadata` | Recommended for georeferenced scans | Write `EPSG:2056` / `LV95` metadata when georeferenced | Ensures automatic coordinate system detection without fallback assumptions |
| Block names (`name`) | Helpful | Keep clear storey/area prefixes (e.g. `EG_001`, `1OG_012`, `01_Aussen 012`) | Used to group stations in the UI and suggest storey names |
| File split | Recommended on huge sites | Export per building zone, storey, or facade section | Keeps file sizes manageable while remaining in the same coordinate system |

For very dense TLS setups, keeping native E57 density works fine because SAMcloud thins the working copy to **Point spacing indoors** / **Point spacing outdoors** during import and can still write every original point to classified per-station `.laz` files in **Full resolution cloud**.

---

## Check before you leave

- [ ] Every room, corridor, stairwell, and accessible exterior facade is covered without major blind spots behind corners or columns.
- [ ] Neighbouring static setups have clear line of sight through open doorways; mobile loops close cleanly.
- [ ] Doors are in one consistent state (open or closed) across the storey.
- [ ] Colour/panorama images were captured with acceptable lighting, and operators stepped out of view as much as possible.
- [ ] Multi-part exports (e.g. storeys + exterior) were checked together in the scanner software to confirm they share one registered coordinate system and are levelled upright.
- [ ] Enough disk space is available on the project drive (import temporarily needs roughly twice the final working size while unpacking and thinning points).

---

## Common errors and warnings

### Blocking errors (prevent project creation or import)

| Program message | Cause | What to do |
|---|---|---|
| `"The package pye57 is missing. Run setup.bat again."` | E57 reader library is not installed in the Python environment | Run `setup.bat` to install `pye57`, then restart SAMcloud |
| `"This is not an E57 file: {path}"` / `"The file cannot be read. It is damaged, incomplete or not an E57 file."` | Wrong file suffix or truncated/corrupted E57 file | Re-export as `.e57` from the scanner software and check file size |
| `"Scan without station positions – please export it with poses."` | Static scan exported without `pose` transforms on `data3D` blocks | Enable station poses / transformation matrices in the E57 export dialog and re-export |
| `"The scan contains no usable images – classification is not possible. Please export it with panoramas."` | E57 contains only points, missing image poses, unsupported image encoding, cylindrical images, or images above 150 MP | Re-export E57 with JPEG or PNG spherical panoramas (or pinhole images) including poses |
| `"Static and mobile scans cannot be in the same project."` | Selected E57 files mix tripod TLS scans and SLAM trajectory scans | Create separate projects for static and mobile scans |
| `"The point spacing must be between 1 mm and 1 m."` | Entered spacing is below `1 mm` or above `1 m` | Set **Point spacing indoors** / **outdoors** within `1 mm` to `1 m` (defaults: `5 mm` / `10 mm`) |
| `"Not enough storage: about {needed} are needed, {free} are free on {drive}."` | Project drive lacks estimated temporary + output disk space | Free space on the target drive, move the project folder to a larger drive, or increase point spacing |

### Warnings (project can still run; check before continuing)

| Program message | Cause | What to do |
|---|---|---|
| `"The files do not seem to be registered to each other: they are far apart or use different coordinate systems."` | Files are separated by more than `50 m` (without bridging files) or differ in coordinate magnitude by > `100×` | Verify all E57 files were registered into one coordinate system before exporting; remove stray unregistered files |
| `"No level floor was found below the cameras. Please check that the scan is levelled."` | Sampled cameras show floor tilt ≥ `5°`, camera height outside `0.3–3 m` above floor, high floor scatter, or too few floor points | Verify the Z axis points upright in your scanner software before trusting vertical storey heights and CAD plans |
| `"Uncertain stations: {count}. Please check them in the station list."` | Indoor/outdoor classifier had low confidence on some stations (e.g. open porches, carports, high halls) | Open **Stations** in the project form and set those stations manually to **Indoor** or **Outdoor** |
| `"The evidence for the scanner type is mixed. Please check the scanner type."` | Metadata looks partly static and partly mobile (e.g. multi-pose blocks or unlinked panoramas) | Choose **Static scanner (TLS)** or **Mobile scanner (SLAM)** explicitly under **Scanner type** |
| `"Stations without an image: {count}. Their points stay and are classified where images of other stations show them."` | Some `data3D` blocks have no attached `images2D` | Acceptable for helper setups; make sure critical walls/rooms are still visible in images from adjacent stations |
| `"The coordinate system of the file is not recognised. The scan is treated as local unless you choose a system."` | E57 contains a coordinate string other than `LV95` / `EPSG:2056` | Pick the matching system under **Coordinate system of the scan** or keep **Local (no national system)** |
| `"No coordinate system in the file. LV95 is assumed from the size of the coordinates."` | E57 has empty metadata, but coordinates fall inside the Swiss `LV95` range | Confirm **LV95** under **Coordinate system of the scan**, or switch to **Local** if the coordinates happen to be local |
| `"The point cloud for the photos was coarsened to fit into the memory. Classification and exports of the scan still use all thinned points."` | Kept point count exceeded the RAM limit (75% of system RAM) for `fused.ply` | No action needed for classification/LAZ exports; increase spacing only if you want faster processing |
