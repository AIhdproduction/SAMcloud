# Control points and targets

Ground control points (GCPs) place a 3D reconstruction into a real-world coordinate system (such as Swiss LV95 + LN02 or WGS84) or a private metric survey frame (`LOCAL`), fix scale, tilt, and position errors, and verify accuracy.

- For **indoor scale and georeferencing with 150 mm AprilTags**, see [AprilTag scale and georeferencing](apriltag_scale.md).
- For **how accuracy is shown in the PDF report**, see [Processing report](protocol.md).

## 1. Why use control points

- **Photos without GPS** (standard cameras, 360° cameras, or drone flights where GPS is missing or unusable) have an arbitrary scale, position, and orientation. Three or more control points fix all three and enable geometric refinement outdoors.
- **Drone GPS/RTK flights** already have camera coordinates, but standard GPS can drift by several metres and heights can sit in a different height system. Control points tie the model down to centimetre accuracy.
- **Laser scans (E57)** are already true to scale and registered; importing surveyed points in **Settings** checks the scan without modifying it.

## 2. File format and roles

SAMcloud reads **CSV**, **TXT**, or **DAT** files (UTF-8).

- **Columns:** `name`, `x`, `y`, `z`, and optionally `role`. A header row is optional.
- **Formatting:** tab, semicolon, comma, or whitespace delimiters are detected automatically. Both decimal dots and decimal commas (as well as Swiss `'` thousands separators) are accepted.
- **Roles:**
  - `pass` (`pass`, `pp`, `passpunkt`, shown as **Control point**): constrains the bundle adjustment and pulls the model onto its coordinates.
  - `control` (`control`, `cp`, `kontrollpunkt`, shown as **Check point**): stays out of the adjustment and measures independent accuracy. Point names starting with `CP` default to **Check point** if no role is given; all others default to **Control point**.
- **Minimum count:** at least **3** points with finite coordinates are required to place a model (at least 4 are needed for cross-checking and leave-one-out errors). A file with fewer than 3 points is skipped with a clear notice, and processing continues without control points.
- **Coordinate system:** choose the matching **Control-point CRS** on **Control points** (or in **Create project**): **LV95 + LN02** (`EPSG:2056+5728`, default), **LV95 ellipsoidal** (`EPSG:2056`), **WGS84 ellipsoidal** (`EPSG:4979`), or **Local (own system, metres)** (`LOCAL`, metres with Z up; only for projects without GPS—rejected for GPS drone runs).

For surveyed **AprilTag centres** (`control_points/apriltags.csv`), use `id, x, y, z[, role]` as described in [apriltag_scale.md](apriltag_scale.md).

## 3. Printed targets and manual marking

### Printing targets

Open **Targets** in the sidebar (works without an open project):

- **Cross targets (180 mm, numbered):** two black bow-tie triangles on white A4 paper whose tips meet at the survey point, with a 100 mm check bar and corner cut marks. Print at **100 % ("actual size")**, verify the 100 mm bar, and lay the full sheet or cut-out square flat on the ground. Note that the black printed target is reliably detected automatically on light ground; on dark surfaces, verify or mark it manually.
- **AprilTags (150 mm, tag36h11):** for indoor scale and optional georeferencing; see [apriltag_scale.md](apriltag_scale.md).

### Choosing the control-point mode

In **Create project** or **Settings -> Processing settings -> Ground control points**:

- **Automatic when control points with coordinates exist** (`auto`, default in **Create project**): uses automatic detection if you upload a valid point file with at least 3 points, otherwise continues without control points.
- **Automatic (detect targets)** (**Settings**): searches photos for cross targets, runs the bundle adjustment, and pauses for review only if the quality check fails or if manual confirmation is needed.
- **Use control points after alignment** (`after_alignment`): pauses after image undistortion so you can mark every point manually in the undistorted images on **Control points**.
- **No control points - continue automatically** (`none`): skips control points.

### Manual clicking step by step

Whether you use **Use control points after alignment** on **Control points**, or mark points in **Control and check point review** (on **Sparse cloud** or **Control points**):

1. Import your point file (in **Create project**, or on **Control points** -> **Import point file**, set roles, and click **Import**).
2. Wait until alignment pauses. Open **Control points** (or **Sparse cloud**).
3. In **Control and check point review** (or **Mark control points**):
   - Select a point in the marker table (or **Active control point**).
   - Click a photo in the photo strip (**Photos: ...**).
   - If the photo is unmarked (**Show whole photo**), click roughly on the target in the overview; the view zooms in around that spot.
   - Click **exactly** on the target centre in the zoomed view.
   - Mark each point in **at least 2 photos** (better 4 or more points in 3 to 5 well-spread photos).
   - Keyboard shortcuts in the review viewer: `ArrowLeft` / `ArrowRight` switch photos, `Delete` removes the projection, `Space` enables/disables that photo's observation, mouse wheel zooms, drag pans.

### Checking and accepting

- In manual mode (`after_alignment`), click **Check control points** to inspect per-point residuals and leave-one-out errors (`Control-point check`), then click **Continue processing** once at least 3 points are ready (marked in ≥ 2 images each).
- In **Control and check point review**, click **Optimize** after correcting observations or toggling points to re-run the adjustment and update the errors, then click **Continue processing** once the quality check passes.

## 4. Photos WITH coordinates (GPS/RTK) but wrong height

Drone photos often carry GPS coordinates whose height differs by a constant offset from your survey system (for example, ellipsoidal GPS height vs. LN02, or standard-GPS barometric altitude error). SAMcloud detects and handles this automatically:

1. **RTK check:** for DJI photos, SAMcloud checks `RtkFlag` 50. Only if at least 90 % of photos have an RTK fix does it use RTK accuracy (`0.03 m` XY / `0.05 m` Z); otherwise it switches to standard-GPS accuracy (`3.0 m` XY / `5.0 m` Z) and notes this in the run summary. If the GPS camera fit deviates more than `0.5 m` on average, control points also use standard-GPS accuracy. (If you know the EXIF height datum in advance, you can also set `georeferencing.input_height` in `config/colmap.yml` to `ellipsoidal`, `ln02`, or `egm96`.)
2. **Height-offset detection:** before running the adjustment, SAMcloud estimates any constant vertical offset against the sparse cloud and pre-GCP checkpoints (`height_datum`).
3. **Target search:**
   - First, SAMcloud shifts the search windows by the estimated height offset and looks for targets near the predicted places.
   - If too few targets are found in the predicted windows (because height or horizontal position is far off), SAMcloud searches the whole photos (or uses points you already marked by hand) to compute a 7-parameter Helmert start transformation.
4. **Starting the adjustment:** if at least 4 matching control points share a constant offset clearly larger than their spread, the bundle adjustment starts from that shifted position (single points deviating from the shared offset by more than `0.3 m` with RTK or `2.0 m` with standard GPS are flagged as outliers and set to review).
5. **Result notice:** when targets found in the whole photos corrected a wrong GPS height, the **Overview** banner, **Control and check point review**, and the PDF **Processing report** tell you by how many metres the height was shifted and from how many points, so you can quickly verify that the right targets were matched.

## 5. Photos WITHOUT coordinates

If your photos have no usable GPS (standard camera, 360° camera, or drone photos whose GPS positions collapsed or were missing):

1. **Automatic fitting proposal (from at least 3 points):** after alignment, SAMcloud searches all photos for cross targets, matches candidate arrangements against your control-point file, and stores the ranked proposals (`control_points/target_proposals.json`). The run pauses and asks you to confirm before adjusting anything.
2. **Inspecting the proposal:** open **Sparse cloud** or **Control points** to see **Control and check point review**:
   - The banner states how many points SAMcloud matched, the mean difference in metres, whether the arrangement fits clearly or is uncertain, and any points that were not found.
   - In the photo viewer, symbols mark each point:
     - **Green flag**: detected target (blue flag = manual click, grey flag = disabled).
     - **Yellow cross (`×`)**: projected position from the control-point file.
     - **Grey dashed circle**: suggested location where nothing was detected yet.
3. **Confirming, switching, or correcting:**
   - If a target is in the wrong place, click the photo and click **exactly on the right centre** to correct it manually.
   - If the proposal matches, click **Correct, continue**. SAMcloud runs the adjustment and continues processing.
   - If the proposal does not match, click **Not correct** to view the next candidate arrangement (or **Back to the previous proposal** to return to an earlier one). Refusing a proposal always keeps all clicks you made by hand (including disabled ones).
   - If no automatic proposal fits, refuse all proposals and mark at least 3 control points manually in at least 2 photos each.

## 6. Traffic light and leaving out points that do not fit

SAMcloud displays a coloured traffic light next to each marker in the table:

- **Before adjustment (on a proposal with more than 3 points):** each point is checked against the model placed by the remaining points. **Green** means within the pixel-based consistency limit; **yellow** means the point lies off (`check_m > check_limit_m`). With only 3 points, no cross-check is possible (no light shown).
- **After adjustment (final result):**
  - **Green:** 3D error `< 0.10 m`.
  - **Yellow:** 3D error `0.10 m` up to the red threshold (`max(0.25 m, 4 × median 3D error)`).
  - **Red:** 3D error at or above the red threshold. Noticeable (yellow/red) points are also listed in the review banner with their horizontal and height errors in cm.

### Leaving out or downgrading points that do not fit

- **Exclude a point completely:** clear the **Active** checkbox in that point's row in the marker table.
- **Exclude only one bad photo:** select the photo in the strip and press `Space` to disable that observation, or `Delete` to remove it.
- **Keep a point as a check only:** click the **Role** button in the table to switch a point from **Control point** (`pass`) to **Check point** (`control`). It will be measured in the report without pulling the adjustment.
- After making changes, click **Optimize** to re-run the adjustment and check the updated errors before clicking **Continue processing**.

## 7. Accuracy report

Every control-point evaluation writes `reports/control_points_report.json` (and `reports/checkpoints_pre_gcp.json` / `.md` when pre-GCP checkpoints run). You can inspect accuracy in two places:

1. **In the review table:** shows `X`, `Y`, `Z` coordinates, `Error X`, `Error Y`, `Error Z`, total 3D `Error` (in metres), number of `Projections`, reprojection `Error px`, and (for manual checks with ≥ 4 points) the **Leave-one-out** residual in metres.
   - The quality gate passes by default (`config/defaults.yml`) when at least **3** active control points pass, marker reprojection RMS is `≤ 1.5 px`, control-point 3D RMS is `≤ 0.10 m`, and no check point exceeds `3 ×` that limit (`0.30 m`).
2. **In the PDF Processing report:** at the bottom of **Control points** (or **Overview** for laser scans), click **Create report (PDF)** to generate `reports/protocol_<YYYYMMDD_HHMM>.pdf`. Section **5. Control points and georeferencing** reports per-point errors in cm, pass and control point RMS, any detected height shift, pre-GCP vs. post-GCP comparisons, AprilTag scale, and an error-vector plot (see [protocol.md](protocol.md)).

## 8. Problems and solutions

| Problem | Cause | Solution |
|---|---|---|
| **Only 3 control points place the model — no check** | Minimum 3 points used | Add or mark at least 1 more control point (4+) so SAMcloud can cross-check and compute leave-one-out residuals |
| **Marked points lie almost on one line (`collinear`)** | Control points are arranged in a straight line | Mark or add a point off that line so orientation and tilt are constrained in all directions |
| **Clicks do not agree between photos (`inconsistent`)** | Different targets or corners clicked across images | Check the photos of the named points and click the exact same target centre in each photo |
| **Points do not match coordinates (`mismatch`)** | Wrong point name selected, swapped X/Y columns, or wrong CRS | Check the **Control-point CRS**, verify X/Y/Z order in your CSV, or uncheck **Active** on the bad point |
| **CSV file is refused on import** | Encoding, non-numeric coordinate, or unknown role | Save as UTF-8 CSV with `name,x,y,z[,role]` (`pass` or `control`). The error message names the exact point and line |
| **Automatic detector misses targets** | Dark background, small/blurry targets, or clipped shadows | Click the missed photos manually in **Control and check point review** |
| **Laser scan control points** | Scans do not use photo marking | Import your LV95 + LN02 CSV under **Settings -> Control points for checking (optional)**; the next run checks them without changing the scan |
