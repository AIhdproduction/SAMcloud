# Architecture

SAMcloud separates the interface, project persistence, photogrammetry,
semantic classification, and point cloud delivery so that each part can be
developed and tested independently.

```text
NiceGUI pages  (samcloud/app)
    -> core project manager  (project file, settings, storage)
        -> acquisition        360 degree frames and cubemap views
        -> scan               laser scan import (E57), tiled classification, full-res LAZ
        -> engine.pipeline    COLMAP, AprilTags/GCPs, dense, SAM3/FlurSeg, step 6, geometry
        -> splat              optional Gaussian splat
        -> engine.export_las  LAS 1.4 export
        -> viewer             Potree octrees, previews
        -> dxf / ortho / scan_cad  CAD plans and indoor/outdoor split
        -> bim                IFC export of the clean plan, building IFC, and drone site scene
        -> assistant          optional AI review and chat for DXF / IFC
        -> share              static viewer and export packages with QR code
```

## Packages

| Package | Responsibility |
|---|---|
| `samcloud/app/` | NiceGUI pages (`pages/`), layout and navigation, the process launcher (`processing.py`), the Potree and canvas viewers, the automatic control-point proposal review (`gcp_review.py`), the DXF preview and review canvases (`dxf_preview_svg.js`, `dxf_review_canvas.*`, culling and level of detail for large drawings), DXF page controllers, the IFC viewer (`ifc_viewer.py`, `ifc_viewer.js`; three.js is vendored in `assets/vendor/three/`), the IFC overlay of the dense cloud viewer (`ifc_overlay.py`; with the cloud hidden, the camera orbits around the IFC model), Explorer reveal and progress on LAS export, the REST endpoints in `application.py`, and the UI translations (`i18n.py`, `locales/`) |
| `samcloud/core/` | paths, configuration loading, project creation and persistence (`project_manager.py`), workflow state, project deletion, storage compaction (`storage.py`), the metric scale decision (`metric_scale.py`) and the scale estimate for unreferenced outdoor projects (`scale_estimate.py`, see [scale_estimate.md](scale_estimate.md)) |
| `samcloud/acquisition/` | validation of exported Insta360 media, frame extraction (always the sharpest frame within +/-0.5 s of each target time; camera video: one target per interval; 360 video: extra targets where the view moves fast; DJI drone video: with GPS from the `.SRT` sidecar, `video.py`), six perspective cubemap views per panorama, `inputs/panorama_manifest.json`, `inputs/video_frames_manifest.json`, the input check of the create form (`preflight.py`) |
| `samcloud/scan/` | laser scan import (E57) (`import_scan.py`, `precheck.py`), per-station indoor/outdoor detection (`open_air.py`), tiled classification (`classify.py`, `run.py`), class rules, status helpers, and full-resolution LAZ export (`products.py`, `products/scan_classes/`) |
| `samcloud/colmap/` | COLMAP command construction, alignment and camera groups, panorama gravity alignment, and the step 6 modules: `depth_prior`, `depth_fill`, `surface_fusion`, `mirror_filter`, `depth_edges`, `point_cleaning`, `plane_fill`, `superpoint_vote`, `window_filter` (removes points seen through windows), `behind_wall` (phantoms behind solid walls), `layer_cleanup` (outdoor: weak parallel ghost layers above and below roofs and ground) |
| `samcloud/control_points/` | control point CSV and observations, automatic bow-tie target detection (`targets.py`, `auto_detect.py`), automatic target proposal and coordinate matching when photos have no GPS (`target_search.py`, `target_proposal.py`, `target_match.py`, `point_check.py`, `manual_marks.py`), GCP adjustment, georeferencing, AprilTag detection/scale/print (`apriltags.py`, `apriltag_print.py`), cross target print (`cross_target_print.py`) |
| `samcloud/classification/` | class definitions, per-project custom classes, model profiles (Cyclone code mapping per model), service helpers |
| `samcloud/pointcloud/` | coordinate transformation and georeference services |
| `samcloud/viewer/` | point cloud previews, Potree conversion (`potree.py`), camera payloads, sparse display cleaning |
| `samcloud/dxf/` | DXF page backend: LAS/PLY source, scale, alignment, levels, point-cloud plan generation, writer, cancellable background jobs (`jobs.py`, `job_runner.py`), stair symbols (`stair_symbols.py`), DXF/IFC plan sync (`plan_sync.py`) |
| `samcloud/ortho/` | true orthophoto, DSM, segmentation, clean plan generation and vector extraction (`vector/`) |
| `samcloud/scan_cad/` | floor plans and building IFC from classified laser scans (`scan_views.json`) and combined indoor+outdoor captures (`clouds.json`, `interior.ply`, `outdoor.ply`, nested site project in `products/scan_cad/outdoor/`), curved/winding/spiral stairs and landings (`winding.py`, `stair_parts.py`, `stairs.py`), wall pairing (`walls.py`), glazing (`glazing.py`), ceilings (`ceilings.py`) |
| `samcloud/bim/` | IFC4 export of the clean plan and combined building model: `plan_model.py` (reads `plan_model.json`), `scene_builder.py` (walls, openings, rooms, slabs, ceilings), `structure_scene.py` (stairs, railings, multi-storey shaft openings), `building_export.py` (multi-storey and combined building IFC), `furniture.py` (class mapping), `object_models/` (parametric fixtures, sanitary items, screens, and ceiling lamps), `export.py` (IFC, IDS validation, `qa.json`), `viewer_export.py` (`model.glb`, `props.json`), `jobs.py` (freshness, CLI `python -m samcloud.bim.jobs`), `ui_data.py` (viewer and download data for the page), `core/` (IFC writer, geometry, QA) and `openings3d/` (3D window/door refinement from photos and cloud, `openings_3d.json`); further modules: `photo_fit.py` (bounded photo fit of the plan), `plane_shell.py` and `shell_check.py` (one floor / ceiling height per room, wall faces and standard thicknesses), `as_built.py`, `wall_closure.py`, `extent_guard.py` and `outline_guard.py` (export safety nets), `deviation_qa.py` (distance of the exported model from the scan per furniture item and wall), `furniture_helper/` (optional shape probe for the AI review), `furniture_recon/`, `depth_evidence/`, `ifc_names.py` (German and English element names); see [ifc_export.md](ifc_export.md) |
| `samcloud/lines3d/` | 3D line mapping: photos and fixed COLMAP poses give 3D line segments in the frame of the classified cloud (`lines3d/lines3d.npz`); own implementation (line detection, two-view triangulation, track verification, merging); CLI `python -m samcloud.lines3d` |
| `samcloud/cad_snap/` | snaps wall and opening edges (indoor) and optional outdoor edges to the 3D lines on the shared model, so DXF and IFC stay identical |
| `samcloud/buildings/` | drone building reconstruction: footprints (also from measured facades, `facade_footprint`), roof planes, partition, `roof_form`, `roof_closure`, `straighten`, `outline_clean`, facade inset and `overhang`, `eaves`, `roof_beams`, `canopies`, `chimneys`, `skylights`, `green_roof`, openings from the point grid and from rectified facade photos (`facade_photos`, `facade_ortho`, `facade_windows`) |
| `samcloud/terrain/`, `samcloud/environment/`, `samcloud/outdoor_model/`, `samcloud/drone/` | drone outdoor chain: ground filter, DTM / DSM, TIN, holes and edges (`terrain`); vegetation, curbs, pavements and road markings (`environment`); survey-style IFC and DXF elements, stairs, labels and the category styles (`outdoor_model`, styles from `config/outdoor_style.yaml`); the chain steps, QA and publishing (`drone`; `drone/perimeter.py` holds the processing boundary, by default the camera positions plus 10 m, and `drone/frames.py` the LV95 frame or, without georeference, the local frame) |
| `samcloud/assistant/` | optional AI review and chat for DXF / IFC, see [below](#ai-assistant-and-review) and [ai_review.md](ai_review.md) |
| `samcloud/learned/` | repository store of proven learned object types, checks, and sandboxed scripts (`indoor/`, `outdoor/`) promoted only on measured score gain (`samcloud/assistant/learned_repo.py`) |
| `samcloud/bench/` | benchmark harness (`python -m samcloud.bench`, `samcloud.bench.optimize_loop`): measures a `*_bench` copy of a project on fixed metric sets and compares candidate states |
| `samcloud/report/` | processing report PDF and its data layer (`collect.py`, `overview.py`, `metrics.py`, `run_metrics_writer.py`, `pdf.py`); see [protocol.md](protocol.md) |
| `samcloud/splat/` | optional Gaussian splat of a photo project; `trainer.py` and `trainer_worker.py` start the trainers, `gsplat_trainer.py` runs SAMcloud's own gsplat training (default), `settings.py` and `meta.py` handle options and licence metadata, `render_views.py` draws a finished splat; see [splat.md](splat.md) |
| `samcloud/share/` | sharing a classified point cloud and the exports as a static viewer package with a QR code; `photos.py` adds pixelated photos and laser-scan panoramas (`data/photos.json`), `splat.py` packs selected splats with `samcloud/viewer/splat_viewer`; look, header and footer of all pages: `viewer_template/css/samcloud.css` and `js/header.js` |
| `samcloud/tools/` | command-line helpers (class import from a Nomivox preset, gravity alignment, `class_audit` for comparing classification variants, `capture_figures` for the figures of the [capture guides](capture/360_camera.md)) |
| `samcloud/engine/` | the processing implementation; see below |

## Engine

`samcloud/engine/` holds the processing implementation. The UI starts it as a
separate Python process (`python -m samcloud.engine.pipeline`, and
`python -m samcloud.engine.export_las` for the manual export) so long runs do
not block the web server and can be cancelled or resumed. DXF page jobs use the
same model (`python -m samcloud.dxf.jobs <action>`). New code should reach the
engine through the named service packages instead of putting application logic
in `main.py`.

| Module | Role |
|---|---|
| `pipeline.py` | orchestrates all stages, writes progress and reports; supports `--reclassify` and `--refine-from-cache` re-runs |
| `sam_labeler.py` | SAM3 tiling, raw heads, SegEarth-OV3 fusion, instance masks |
| `flurseg_labeler.py` | FlurSeg sliding-window inference (outdoor) |
| `classify.py` | projection into cameras, weighted multi-view voting, depth-aware class check, suppress prompts, confidence and fine-term export |
| `instances.py` | instance association, refinement, and the `instance_id` product (see [instances.md](instances.md)) |
| `fine_terms.py` | per-point fine SAM terms (sofa, bed, ...) |
| `geometry/` | geometric refinement (terrain, support, features, neighbours, per-class rules); `geometry/outdoor_cleanup/` is the outdoor classification cleanup chain inside it |
| `indoor_cleanup/` | indoor classification cleanup chain at the end of step 6 (instance sanity and repair, structure and service gates, levels, kitchen and sanitary rules, window and mirror handling); configured in `config/class_profiles.yml` |
| `level_fill.py` | fills flat gaps in indoor floor and ceiling surfaces from local plane fits |
| `scene_detect.py` | classifies a project automatically as `indoor`, `outdoor`, or combined (`both`) from sample images (`--class-set auto`) |
| `scene_zones.py` | splits combined (`both`) photo clouds into `interior.ply` and `outdoor.ply` by camera line of sight while sharing outer wall faces |
| `profiles/` | per-class plausibility profiles (segments, generic checks, audit reports); shipped as neutral placeholders |
| `class_refine/` | the last step 6 stage: rule-based relabelling only, never adds, moves or deletes points ([class_refine.md](class_refine.md)) |
| `export_las.py` | LAS 1.4 export with class mapping, CRS transform, and `fine_term` / `instance_id` extra dimensions |
| `auto_dxf.py` | runs automatic DXF / IFC export (and AI review when active) after processing |
| `processing_cache.py` | optional cache of step 6 inputs |
| `eta.py` | remaining-time estimates learned per capture type |
| `run_summary.py` | run reports and stage durations |
| `step_times.py` | the time every result really needed, across crashed and continued runs (`reports/step_times.json`): read by the overview, the protocol and the learned estimate; as a command it completes finished projects |

Scripts such as `classify.py` run as scripts as well as modules, so modules they
import must not use relative imports.

## Data flow of a run

A photo or 360 run follows these steps (laser scans follow the E57 branch in `samcloud.scan.run`: precheck, station indoor/outdoor detection, tiled classification, privacy masks, full-resolution LAZ, and `samcloud/scan_cad/` plans/IFC):

1. **Alignment.** COLMAP features, matching, and sparse mapping (pose-prior
   mapper for drone GPS/RTK), tie point filtering, GPS alignment. When
   class set is `auto`, `scene_detect.py` samples frames to choose indoor,
   outdoor, or combined (`both`).
2. **Scale or georeference.** For non-GPS projects with AprilTags enabled the
   tag step scales or georeferences the sparse model
   ([apriltag_scale.md](apriltag_scale.md)). When photos lack usable GPS and a
   control point CSV (`>= 3` points) is given, `target_proposal.py` and
   `target_match.py` detect targets across full photos, match triangulated
   triples against surveyed coordinates, and pause in the GCP review workspace
   so the user confirms or cycles proposals before applying the adjustment.
   360 projects are gravity-aligned. An unreferenced outdoor project without
   any scale evidence gets an estimated scale ([scale_estimate.md](scale_estimate.md)).
3. **Dense reconstruction.** Undistortion, PatchMatch stereo, fusion to
   `products/dense/fused.ply` with a visibility file.
4. **Classification.** SAM3 (or FlurSeg for outdoor) per image, weighted 3D
   voting, and, when enabled, instance association and fine terms.
5. **Pixelate photos (`photo_masks`).** Right after SAM3 classification,
   `samcloud.assistant.visual.privacy_masks` finds people, screens, and licence
   plates in all aligned photos and stores the masks in
   `processing_cache/privacy_masks/` without changing the original photos, so
   sharing and the AI review find them ready. Photos that already have a valid
   mask are skipped, interrupted runs continue, and if the step fails the run
   goes on and missing masks are made when needed. It does not run with the
   FlurSeg engine (masks are made when sharing); laser scans run their own
   privacy step. The step is included in the pre-run estimate and remaining
   time at about 0.35 s per 1008 px SAM tile on an RTX 4090 (1232 px cube face,
   1 tile: ~0.3 s, ~15 min for 2,550 faces; 1920 px face, 9 tiles: ~3.3 s, ~4 h
   for 4,560 faces; 5280 × 3956 px drone photo, 35 tiles: ~11 s, ~2.5 h for
   800 photos).
6. **Step 6 (improve and filter) and optional splat.** Depth prior, mirror
   detection, surface fusion or depth fill, horizontal floor/ceiling fill
   (`level_fill.py`), floating point removal, superpoint vote; then the
   geometric refinement writes `classified.ply` (it runs for georeferenced
   projects and for gravity-levelled outdoor projects with a known or estimated
   scale). Fine terms and instance IDs are set aside before step 6 changes the
   point set and attached to the final cloud afterwards by nearest neighbour.
   Indoors, the cleanup chain and the window filter follow; class refinement
   is the final stage. For combined (`both`) projects, `scene_zones.py` splits
   indoor and outdoor zones (`interior.ply`, `outdoor.ply`). `samcloud.lines3d`
   maps 3D lines from the photos for the later CAD snap, and `samcloud.splat`
   optionally trains a Gaussian splat from the classified cloud.
7. **Exports.** LAS export runs from the DXF page or dashboard (with progress
   and **Show in Explorer**). `auto_dxf.py` can generate DXF and IFC
   automatically at the end of a run, or the DXF page runs them as background
   jobs. The indoor DXF is drawn from the same plan model as the IFC
   (`plan_sync`), the outdoor DXF and IFC come from one site scene, and
   combined (`both`) projects merge storeys with the surrounding outdoor site
   (`scan_cad/outdoor.py`, `bim/building_export.py`). When AI review is on,
   it runs between model build and file export (see below).

## AI assistant and review

`samcloud/assistant/` holds the optional assistant. It works on the shared plan or
site model, never on the point cloud files, and every change passes the SAMcloud QA
and is stored in an undoable edit history.

| Part | Role |
|---|---|
| `providers/` | adapters over plain HTTP or the Claude CLI: Ollama, Anthropic API, OpenAI, OpenRouter, any OpenAI- or Anthropic-compatible endpoint ("Other") and the Claude subscription (`claude_code`) |
| `domains/` | one adapter per project type: indoor plan, outdoor site (edits, QA, rebuild of a building) |
| `review*.py`, `review_tools*.py`, `prompts_*.py` | the automatic review: batches over every element, tools, indoor and outdoor prompt contexts, time and token budgets, review profiles per context window |
| `dossier/` | object dossiers: IFC attributes, DXF depiction, cloud views, 3D lines and photos per element |
| `visual/` | scene overviews, photo realism measurement, overlays and the privacy masks that blur persons, faces, screens and licence plates in every image sent to a model |
| `quality/` | quality score (checks, goal, ledger) of an indoor storey or an outdoor site |
| `score_guard.py`, `gate_repair.py`, `check_edit.py`, `attempts.py`, `export_consistency.py` | guards: score regression, end-gate repair, dry run of edits, variant attempts, DXF = IFC comparison |
| `knowledge/`, `knowledge_base/`, `learned_tools.py`, `learned_repo.py` | lessons learned from reviews and accepted chat wishes, shipped lessons and rules, learned object types |
| `scripts/`, `scripts_library/` | sandboxed agent scripts, adoption rules and the optional expert-script tournament |

`samcloud/dxf/ai_review.py` starts the review inside the DXF / IFC generation and the drone chain. See
[ai_review.md](ai_review.md) for behaviour and settings.

## Projects

Each user project is independent and can be reopened from its
`project.samcloud.yml` file. Source images remain in their original folder by
default; the project metadata stores the path and all generated results,
control point observations, reports, and viewer data are kept under the local
project directory. Which large intermediates survive a run is controlled by the
project's `storage` settings (`samcloud/core/storage.py`).

For 360 degree projects, `samcloud/acquisition/` validates exported Insta360
media, extracts video frames (one per interval, plus extra frames where the view moves fast, each the sharpest within +/-0.5 s), generates six perspective views
per equirectangular panorama, and writes `inputs/panorama_manifest.json`. The
manifest preserves the relationship between a virtual COLMAP image and its
source panorama for later classification and inspection.

## Viewer and REST endpoints

The dense and sparse viewers use Potree when `assets/potree/` and
`tools/PotreeConverter/` are installed; otherwise a canvas viewer shows a
downsampled preview (`/api/pointcloud/{kind}`). Endpoints in
`samcloud/app/application.py`:

| Endpoint | Purpose |
|---|---|
| `/api/potree/{kind}/status`, `/api/potree/{kind}/{path}` | Potree build state and octree files |
| `/api/instances`, `/api/instances/{id}/points` | object instances and the points of one instance |
| `/api/cameras/sparse`, `/api/camera-thumbnail/{id}` | camera frusta and thumbnails for the sparse viewer |
| `/api/control-points/*` | markers, image crops, observation edits, optimize, continue (GCP review workspace) |
| `/api/apriltags/markers` | AprilTag squares for the viewers |
| `/api/dxf/payload/...`, `/api/dxf/background/...`, `/api/dxf/ortho/...` | DXF review data, backgrounds, and orthophoto previews |
| `/api/viewer/ifc-overlay` | placement and class list of the IFC model in the dense cloud viewer |
| `/api/bim/{level}/model.glb`, `/api/bim/{level}/props.json`, `/api/bim/{level}/ifc` | IFC viewer model, element properties, and the IFC download |

## UI translations

All visible UI texts go through `samcloud/app/i18n.py`. Page code calls
`t("namespace.key", **params)`, or `translate_or(key, fallback)` for keys built
from data (for example class names via `classes.<name>`). The texts live in
`samcloud/app/locales/<language>/<namespace>.json` (`de` and `en`, identical
key sets, enforced by `tests/test_i18n.py`; for example `ai_review.json` for the AI review texts). The active language comes from
the user choice in `.samcloud/user_preferences.json`, then
`application.language` in `config/defaults.yml`, then `de`.

Translation is a display concern of the UI only: the engine, project files,
reports, `progress.json`, REST field names, and the LAS output are
language-neutral (only the label texts of a DXF plan follow the export language), and stored engine texts (English progress stages, German AprilTag
warnings, viewer server messages) are translated when they are shown. Adding a
language means a new `locales/<code>/` folder and an entry in
`SUPPORTED_LANGUAGES`. Details: [i18n.md](i18n.md).
