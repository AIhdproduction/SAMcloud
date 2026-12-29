<!-- SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md -->
# Splat (optional)

A Gaussian splat gives you a photo-like 3D view of a captured place that runs live in the browser. It is created automatically as an optional visual layer on photo projects (360° cameras, drones, and standard cameras) — laser scan projects have no photogrammetry image set and do not generate a splat.

---

## What a Gaussian splat is (for non-specialists)

Instead of storing millions of flat points or sharp triangles, a **Gaussian splat** fills the captured 3D space with millions of tiny translucent, softly feathered colour blobs (3D ellipsoids) learned directly from the project's photos. Seen together from your screen, those blobs blend into a smooth, realistic scene with reflections, foliage, and distant background light.

### Point cloud vs Gaussian splat

| Aspect | Classified point cloud (**Dense cloud**) | Gaussian splat (**Gaussian splat**) |
|---|---|---|
| What it stores | Discrete 3D points with XYZ coordinates, semantic class (wall, door, tree, ...), and object ID | Soft 3D colour blobs tuned to match how the photos look from different angles |
| Visual impression | Dotted/granular surface; gaps remain in sky, windows, or thin objects | Smooth, continuous, photo-like scene including distant context |
| Accuracy & measurements | Measured geometry aligned to AprilTags, GPS/RTK, or control points | Learned visual appearance only — **not survey data** |
| Best used for | Checking classes, snapping CAD plans, measuring distances, exporting LAS/DXF/IFC | Walking clients through a room or site, judging appearance, checking hidden visual context |

### What it is good for — and what it is not good for

**Good for:**

- Smooth visual walkthroughs in a browser (including mobile phones using the **Compact** version).
- Showing materials, lighting, clutter, foliage, and overall atmosphere alongside 2D plans and IFC models.
- Giving the automatic AI review an extra view of a room or facade from angles where no camera stood (`splat_view` and object dossiers).

**Not good for (and do not use it for):**

- **Measuring or CAD drafting:** A splat has no surveyed point coordinates or semantic class boundaries. Very close to a wall, surfaces turn soft; outside where the cameras looked, the scene fades into fog. Always measure and draw plans from the **Dense cloud**, **DXF**, and **IFC**.
- **Proving something is missing:** Because unphotographed corners look blank or blurry in a splat, an empty or soft area in a splat never proves that a wall or object is absent.

### How the AI review and geometry checks use the splat

During the automatic **AI review** ([ai_review.md](ai_review.md)) and interactive **[AI assistant](assistant.md)** requests, SAMcloud separates visual inspection from geometric measurement:

- **Visual helper (`splat_view` and object dossiers):** When a current splat exists, a supported GPU has at least `8 GB` of free VRAM and ≤ `40 %` load, and the viewpoint stays inside the photographed region (within `3 m` of photo cameras indoors or `30 m` outdoors), the AI review can inspect front, oblique, or requested viewpoints rendered from the splat. Every rendered image goes through the same privacy blur (people, screens, licence plates blurred fail-closed) and image-consent checks as regular photos.
- **Geometry checks ignore the splat:** Accuracy checks (`element_fit`, `points_in_box`, `section`, `fit_surface`) and photo depth measurements evaluate only the classified point cloud and the original calibrated photos. SAMcloud instructs the AI review explicitly that a blurred or empty splat picture is never evidence to delete or move an element — the point cloud and photos decide. If the graphics card is busy, the AI review skips splat rendering and continues normally.

---

## User guide

### Requirements

- **Project type:** Photo projects only (360° camera, Drone, Standard camera). Laser scan projects show `"A laser scan project has no photos for a splat"`.
- **Completed dense cloud:** **Build dense cloud** and camera alignment must be finished.
- **NVIDIA GPU with CUDA:** Computing a splat needs graphics memory (`3.0 GB` reserve + about `2.5 GB` fixed trainer overhead + roughly `1 GB` per million splats with `gsplat`; a card with `8 GB` VRAM handles smaller projects based on this formula).
- **System memory & disk space:** At least `8.0 GB` of free RAM during computation, plus temporary disk space under `products/splat/work/` (cleaned up afterwards unless `keep_processing_cache` is enabled).
- **Browser:** Any current desktop or mobile browser with **WebGL 2** enabled to view `.spz` files.

### Switching it on or off

- **When creating a project:** On **Projects**, **Compute a Gaussian splat** is switched **on by default** for new `SAM3` photo projects (for `FlurSeg` projects it starts off).
- **Later on an existing project:** Open **Dense cloud** and toggle the **Gaussian splat** switch in the header card. Switching it off only hides the **Gaussian splat** page and section; existing finished splat files remain on disk. You cannot switch it off while a splat computation is running.

### Quality settings and pieces

On **Gaussian splat** (or **Projects**), you choose **Quality**:

| Setting | How it builds the splat | Target / size behaviour | Best for |
|---|---|---|---|
| **Fine (default, adapts to the size)** (`fine`) | Trains one unified scene starting at `12 mm` spacing, automatically coarsening far from cameras (`3.3 px` screen rule) and capping count to fit available GPU memory | Also writes **Compact** alongside it so phones load fast | Standard desktop walkthroughs and AI review views |
| **Compact** (`compact`) | Starts `2.5×` coarser (`~30 mm`), uses half-resolution images, caps at `2.5 million` splats | Smallest `.spz` file and fastest run | Phones, slow connections, tight VRAM, quick previews |
| **By rooms or areas** (`rooms`) | Splits large indoor plans by IFC rooms (`IfcSpace`, merging very small adjacent rooms) or divides outdoor sites into balanced rectangular areas; trains pieces and merges them (with joint refinement for up to 16M total / 10M per piece) | Up to `16 million` splats total (`10 million` per piece), plus **Compact** | Large multi-room buildings or big outdoor surveys where one splat gets too coarse |

You can also switch **Splat trainer** between **gsplat (default, commercial use allowed)** and **PERF-GS (non-commercial)**.

### Where it runs and how long it takes

- **In the full pipeline:** SAMcloud runs the splat automatically right after **Improve & filter** and before **DXF/IFC export**, so the AI review can use it. If no supported GPU or trainer is installed, SAMcloud skips the splat with a note and continues the rest of the pipeline.
- **Manually:** Open **Gaussian splat**, pick **Quality**, read the estimate line (**About X splats, Y MB, takes around Z** — calibrated against an RTX 4090), and click **Compute splat**.
- **Start views only:** Rebuilding only the floor and start viewpoints (`--start-views`) takes about **1 to 2 minutes**.
- **Steps per training:** Fine training runs 45 steps per training photo (bounded between `30,000` and `200,000` steps), followed by spherical-harmonics pruning and `.spz` packing.

Measured runs on an RTX 4090 (24 GB):

| Project | Photos | Trainer, quality | Splats fine / compact | Find people, pets, sky | Train fine | Train compact | Everything else | Total |
|---|---|---|---|---|---|---|---|---|
| Playground (360, 1232 px faces) | 1,230 | PERF-GS, fine | 6.1 M / 2.2 M | 6 min | 11 min | 2 min | 9 min | 28 min |
| Apartment (360, 1920 px faces) | 4,560 | gsplat, fine | 1.7 M / 0.7 M | 2 h 3 min | 37 min | 8 min | 16 min | 3 h 4 min |
| Home (360, 1232 px faces) | 2,550 | PERF-GS, fine | 8.6 M / - | 16 min | 26 min | not timed | 4 min, start points not timed | 46 min |

What decides the time:

- **Find people, pets, sky:** Runs once per photo and grows with the picture size (1232 px faces are read in one piece: about 0.3 s per photo; 1920 px faces in nine tiles: about 1.6 s), so on projects with many large photos it takes longer than the training.
- **Training:** Grows with the number of photos (steps) and splats. **By rooms or areas** trains every piece and then all together, so plan more; it has not been timed.
- **Rule of thumb:** On the same card, expect roughly 1 to 3 s per photo in total. Slower cards take longer; the estimate line in the app is the number for your own project.
- **Second run of the same project:** After a run finishes, `cleanup.py` removes temporary training files unless `keep_processing_cache` is active, but keeps `products/splat/work/labels/` (as well as `mirrors/`, `steps.json`, `plan_*.json`, `survey*.json`, and `logs/`). A second run (for example for another quality) therefore reuses the finished search for people, pets, and sky as long as `products/splat/work/` was kept and the photos and indoor/outdoor setting did not change.

### Looking at it (viewer and navigation)

Open **Gaussian splat** (or click **Open in full window** in the viewer toolbar) to explore the 3D scene:

- **Eye level** (default when floor/trajectory heights exist): Places you at `1.6 m` eye height above the captured floor, ramps, or stairs (from the floor/walkability metadata in `splat_meta.json`) and keeps a sight guard active so you do not step through closed walls into unphotographed empty space. Drag to look around, use `W`/`A`/`S`/`D`, arrow keys, or the scroll wheel to walk (`Shift` = `3×` speed), or use the on-screen touch pad on mobile devices.
- **Free**: Flies freely anywhere in 3D using the same movement controls plus `E`/`Q`, `R`/`F`, or `PageUp`/`PageDown` to climb or descend. Useful outdoors over roofs and large sites.
- **Like point cloud**: Left-drag orbits around the clicked surface, right-drag pans, scroll wheel zooms, and double-click (or double-tap) flies to a point.
- **Place** and **Back to start**: Choose from up to 8 automatically placed clear viewpoints (grouped by storey on multi-storey indoor models) or reset to your starting viewpoint.
- **Quality switcher & mobile protection:** If multiple `.spz` qualities exist, switch between them in the viewer toolbar. Phones (small screens or ≤ `4 GB` reported device memory) start automatically with **Compact** and ask before downloading larger files over mobile data. If WebGL runs out of memory, the viewer drops back to a lighter load.

### Recalculating and resuming

- Existing **Compact**, **Fine**, and **By rooms or areas** files live side by side as long as they come from the same camera set, photos, and trainer.
- Click **Compute again** to rebuild a selected quality (SAMcloud warns before replacing the existing `.spz`).
- Finished intermediate steps are saved in `products/splat/work/steps.json`: if a run is cancelled or interrupted, starting it again skips already completed stages.
- If you later re-run the dense cloud, replace photos, or switch the trainer, the UI flags the existing splat as **Outdated** until recomputed.

### Sharing alone or with the project

- **Share splat alone:** On the **Gaussian splat** page, click **Share (QR)** to publish a standalone read-only web link and QR code.
- **Include in project share:** In **Share project** on **Overview**, tick the splat files you want to publish (**Compact** and **Fine** are pre-selected when present; file sizes in MB are shown next to each). Any file larger than the hosting upload limit is locked with an explanation while smaller files still publish.
- Shared viewers display a clear notice that the splat is a visualisation rather than survey data, and include a non-commercial notice if trained with **PERF-GS**. Unlike exported photos, splat `.spz` blobs are not pixel-blurred. See [Sharing by link and QR code](sharing.md) for setup, limits, and visitor controls.

### Large projects

- **Fine** automatically coarsens start spacing in large scenes (`auto_spacing_m`) and when estimated memory exceeds available VRAM, so a single project rarely crashes on GPU memory alone.
- **By rooms or areas** breaks oversized buildings or outdoor blocks into pieces bounded at `10 million` splats per piece (`16 million` total), keeping indoor rooms sharp without exceeding GPU limits.
- Keep **Compact** enabled whenever mobile viewing or fast QR sharing matters.

### Problems and solutions

| Symptom | Cause | What to do |
|---|---|---|
| Splat skipped during pipeline / **Compute splat** disabled | No NVIDIA GPU, < `3.0 GB` free VRAM reserve, < `8.0 GB` free RAM, or selected trainer not installed | Check free GPU memory and RAM, close other GPU tasks, or run `setup_gsplat.bat` and click **Check again** on **Gaussian splat** (see [Trainer](#trainer)) |
| Areas look foggy, doubled, or blank | You walked behind photographed views or outside the camera coverage (`3 m` indoor / `30 m` outdoor margin) | Switch back to **Eye level** or pick a viewpoint from **Place** |
| **Outdated** banner on **Gaussian splat** | Dense cloud, camera alignment, photos, or selected trainer changed after the splat was built | Click **Compute again** to refresh the `.spz` |
| Viewer stops on phone or WebGL error | Large **Fine** or **Rooms** `.spz` exceeds browser/mobile WebGL memory | Switch quality in the viewer to **Compact** |
| **Share** dialog locks a splat checkbox | Individual `.spz` file exceeds the remote storage per-file size limit | Untick **Fine** / **Rooms** and share **Compact** instead |

---

## Technical reference

```bash
python -m samcloud.splat.run --project <project folder> [--quality fine|compact|rooms]
```

To rebuild only the floor height and start viewpoints in `splat_meta.json` without training the splat again (takes 1 to 2 minutes):

```bash
python -m samcloud.splat.run --project <project folder> --start-views
```

The eye level, walkability paths, and start views are stored in `splat_meta.json`.

## Trainer

SAMcloud supports two trainers:

| Option | Trainer | Commercial use |
|---|---|---|
| **gsplat (default)** | [gsplat](https://github.com/nerfstudio-project/gsplat) (v1.5.3) | Allowed (Apache-2.0); `plyfile` (GPL-3.0-or-later) sits next to AGPL-3.0 in SAMcloud |
| **PERF-GS (optional)** | [PERF-GS](https://github.com/perf-gs/perf-gs) (commit `57daed2`) | Not allowed (Inria research and evaluation only) |

Switch under **Settings, Splat trainer** (`splat_trainer` in `config/defaults.yml`). Both read the same cameras and metric scale (`units_per_metre`), produce the same `.spz` files, and share the rest of the pipeline.

### gsplat setup (Windows, default)

Run `setup_gsplat.bat` in the repository root. It installs PyTorch 2.7.1 with CUDA 12.6, Ninja, Visual Studio Build Tools if missing, `gsplat==1.5.3`, and `spz`, clones `gsplat` into `tools/gsplat` (configured order: `SAMCLOUD_GSPLAT`, `gsplat_directory` in [`config/splat.yaml`](../config/splat.yaml), `tools/gsplat`), builds the CUDA kernels once, and writes `.samcloud_splat_check.json`. Without a local installation, the splat step is skipped cleanly.

On Linux, install `gsplat==1.5.3` and `spz` into your environment (or point `SAMCLOUD_GSPLAT` / `gsplat_directory` to your checkout). Ensure `nvcc` and a C++ compiler are on `PATH` on the first run so JIT kernel compilation succeeds.

### PERF-GS setup (optional, non-commercial)

To enable **PERF-GS** in **Settings**, clone the upstream repository (`git clone --recursive https://github.com/perf-gs/perf-gs tools/perf-gs`, commit `57daed2`) and build `diff-gaussian-rasterization`, `simple-knn`, and `fused-ssim`. Path resolution order: `SAMCLOUD_PERF_GS`, `trainer_directory` in [`config/splat.yaml`](../config/splat.yaml), `tools/perf-gs`. SAMcloud launches an isolated copy in its own temporary workspace (`diff_gaussian_rasterization` hooks for `gsplat`-style loss and depth regularization, plus `gsplat` SH pruning at export) and leaves `tools/perf-gs` untouched. Because PERF-GS uses Inria's non-commercial evaluation terms, enable it only for research or non-commercial evaluation.

### Quality comparison on one 360° test project (`fine`)

Evaluated on 20 held-out browser-rendered views (319 images at half resolution on the same camera split):

| Check | gsplat (default) | PERF-GS |
|---|---|---|
| Browser rendering (20 views) | 24.06 dB / SSIM 0.886 (4.8M splats) | 24.42 dB / SSIM 0.891 (8.6M splats) |
| Browser rendering, brightness matched | 27.26 dB | 27.21 dB |
| Trainer evaluation (319 photos) | 24.11 dB | 25.15 dB |

## Commercial use

SAMcloud ships under AGPL-3.0, and **gsplat** uses Apache-2.0 (`plyfile` is GPL-3.0-or-later). The default photo-to-splat chain allows commercial use. **PERF-GS** carries the Inria research-and-evaluation licence and must not be used commercially. See [Licences](licences.md) for the complete dependency matrix.

## What the step does

1. **Plan & estimate (`plan.py`):** Computes target point count, adaptive spacing, split rooms/areas (when `rooms` is selected), VRAM/RAM headroom, and estimated runtime.
2. **Prepare inputs & exposure (`source.py`, `run.py`):** Resolves camera scale (`dense_model`), masks moving persons/mirrors, builds a coarse reference splat to balance uneven camera exposure across photos (`write_even_photos`), removes sky fringe points and fills outdoor background holes when needed, and samples start points from the finished cloud (falling back to the dense cloud and optional `MoGe-2` depths if configured).
3. **Train (`gsplat_trainer.py` or `trainer.py`):** Always builds **Compact** (`web/compact.spz`) alongside **Fine** (`web/fine.spz`) or **By rooms or areas** (`web/rooms.spz`), using depth/opacity regularization and spherical-harmonics pruning before packing `.spz` files.
4. **Viewpoints, eye level & cleanup (`views.py`, `meta.py`, `cleanup.py`):** Picks up to 8 unobstructed start views and floor/stair paths into `splat_meta.json`, evaluates held-out view metrics, and removes intermediate training files under `products/splat/work/` (keeping `labels`, `mirrors`, `steps.json`, plans, and logs, or everything if `keep_processing_cache` is active).

## Pictures from given cameras

`samcloud.splat.render_views.render_views` renders PNG images from any list of pinhole cameras and 3×4 poses using `gsplat` on the finished splat. The automatic **AI review** uses this internally (`splat_view` and indoor object dossiers) to inspect unclear openings or occluded objects from angles no photo camera captured, passing every rendered image through the same privacy-mask pipeline before it reaches a model.

## Files

| File | Purpose |
|---|---|
| `products/splat/web/fine.spz` | Compressed `.spz` for **Fine** quality |
| `products/splat/web/compact.spz` | Compact `.spz` (mobile & fast fallback; always built alongside **Fine** / **Rooms**) |
| `products/splat/web/rooms.spz` | Merged multi-room / multi-area `.spz` |
| `products/splat/splat_meta.json` | Trained quality status, `.spz` file map, start views, floor/eye-level data, bounds, trainer used, commercial-use flag, and source fingerprint |
| `products/splat/splat_status.json` | Live progress, state (`running`, `done`, `failed`, `cancelled`, `skipped`), and step messages for the app |
| `products/splat/work/` | Working folder (`steps.json`, logs, plans, `labels`, `mirrors`, and temporary training intermediates cleaned on completion unless `keep_processing_cache` is set) |
