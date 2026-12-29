# Configuration reference

SAMcloud separates global defaults from the settings saved in each project.
Global configuration files are stored in `config/`; project-specific choices
are written to `projects/<project-name>/project.samcloud.yml`. A new project
receives a copy of `defaults.yml`; only the settings pages and the project
dialog change values afterwards.

| File | Section |
|---|---|
| `defaults.yml` | [project defaults](#defaultsyml) |
| `colmap.yml` | [COLMAP, dense, step 6](#colmapyml) |
| `splat.yaml` | [Gaussian splat trainer](#splatyaml) |
| `scan_profile.yaml` | [scan profile](#scan_profileyaml) |
| `export_crs.yml` | [LAS export CRS presets](#export_crsyml) |
| `sam.yml`, `flurseg.yml`, `classes.json` | [classification](#samyml) |
| `geometry.yml` | [geometric refinement](#geometryyml) |
| `class_refine.yml` | [class refinement rules](#class_refineyml) (details: [class_refine.md](class_refine.md)) |
| `class_profiles.yml` | [indoor cleanup chain and window filter](#class_profilesyml) |
| `lines3d.yml` | [3D line mapping](#lines3dyml) |
| `cad_snap.yml` | [snapping CAD edges to 3D lines](#cad_snapyml) |
| `bench.yml` | [benchmark switches](#benchyml) |
| `viewer.yml` | [viewer](#vieweryml) |
| `dxf_export.yaml`, `dxf_layers.yaml`, `cyclone_codes.yaml`, `model_profiles/` | [DXF export and Cyclone codes](#dxf_exportyaml) |
| `ortho.yaml`, `ortho_segment.yaml`, `ortho_plan.yaml` | [orthophoto and clean plan](#orthoyaml) |
| `photo_refine.yml`, `plane_shell.yml` | [photo fit](#photo_refineyml-photo-fit-of-the-indoor-plan) and [plane shell](#plane_shellyml-room-level-plane-shell) of the indoor plan |
| `drone_outdoor.yaml`, `outdoor_style.yaml` | [drone outdoor](#drone-outdoor-configdrone_outdooryaml), [outdoor layers and colours](#outdoor_styleyaml) |
| `bim_export.yaml`, `bim_scene.yaml`, `bim_openings.yaml`, `bim_furniture.yaml`, `bim/` | [IFC export](#bim_exportyaml-and-the-other-bim-files) |
| `furniture_recon.yaml` | [3D furniture](#furniture_reconyaml) |
| `room_objects.yaml` | [wall-hung objects, screens, ceiling objects](#room_objectsyaml) |
| `share.yaml` | [sharing by QR code](#shareyaml) |
| `protocol.yaml` | [processing report](#protocolyaml) |
| `ai_assistant.yaml` | [AI assistant and automatic AI review](ai_review.md#settings-reference-configai_assistantyaml) |

`ai_assistant.yaml.recut_rooms_after_wall_edit` is on by default; wall moves, turns and extensions re-cut adjacent room outlines, and therefore their generated floor and ceiling polygons, to the edited wall faces (`false` leaves the room outlines as they are).

`ai_assistant.yaml.scripts_tournament` is on by default (the expert-script slot tournament, also the outdoor plugin slots). `review_timeout_s: 0` now means a budget that adapts to the size of the plan and the number of defects, at most 8 hours. `score_guard` accepts small soft losses of single checks when the review gains net quality; hard checks and the two headline gates stay in force.

`ai_assistant.yaml.co_decide` is on by default: while the AI review is on for a run, the geometry scripts ask the AI short questions at uncertain decisions (roof form, round / sharp corner, outline choice, curb edge, door / no opening, room type); no answer, an error or an exhausted budget leaves the script's own rule. Limits: `co_decide_max_questions` (60 per run), `co_decide_question_s` (90 s per question), `co_decide_total_s` (2700 s per run), `co_decide_photos` (2 photos per question, always privacy-blurred). The project file can switch it off (`settings.workflow.ai_review.co_decide: false`); the environment variable `SAMCLOUD_AI_CODECIDE=0` switches it off, `=1` on (also when the review step itself is off). Every question and answer is logged in `reports/ai_advisor_<scope>.json`.

`ai_assistant.yaml.dossier_canopy_candidates` is off by default; when enabled, it exposes unproven outdoor canopy candidates through the AI dossier tools without changing pipeline output.

`ai_assistant.yaml.local_max_tool_calls_per_batch` defaults to `0` (off); a positive value caps each review batch for all providers and then asks the model to finalise its edits.

`ai_assistant.yaml.privacy_blur` is always on and is not a UI switch: persons, faces, screens and licence plates are pixelated in every image sent to any AI provider (local Ollama, Claude, OpenAI, OpenRouter) and in every image saved into `reports/ai_dossiers`. A `false` value in the yaml is ignored with a warning. The masks are built in a separate SAM3 pre-step and cached under `processing_cache/privacy_masks/`; a photo whose mask is missing or stale is withheld (`photo withheld: privacy mask missing`) instead of being sent or saved unblurred. `ai_assistant.yaml.privacy_min_gpu_gb` (default `6`) is the free GPU memory required to build missing masks; with less free memory SAM is not loaded and the photos are withheld, so the mask step never competes with Ollama for the GPU. Screen masks are precision-filtered so windows, wardrobes and wall fronts are not pixelated: a SAM screen instance or a reused `screen_masks.json.gz` polygon is kept only when it is confident (`privacy_screen_min_conf`, default `0.5`), small enough (`privacy_screen_max_share`, default `0.12` of the image; a border-touching close-up TV may reach `privacy_screen_close_max_share`, default `0.45`), and roughly rectangular (`privacy_screen_min_fill`, default `0.8` for reused polygons; `privacy_screen_sam_min_fill`, default `0.55` for angled SAM monitors); a reused polygon covering more than `privacy_window_iou_max` (default `0.3`) of a SAM `window` detection is dropped. Persons and faces are never filtered by these rules.

## `defaults.yml`

| Setting | Meaning |
|---|---|
| `application.projects_directory` | Local folder holding reopenable SAMcloud projects. |
| `application.language` | Default UI language, `de` (shipped) or `en`. Read from the global `config/defaults.yml` only. A choice saved on the settings page (`.samcloud/user_preferences.json`) overrides it; an invalid value is ignored with a warning and German applies. See [docs/i18n.md](i18n.md). |
| `project.image_storage` | `external_reference` keeps source photos in their original location. |
| `coordinate_systems.input_crs` | CRS of image GPS data, normally `EPSG:4326` for drone EXIF. |
| `coordinate_systems.working_crs` | Internal coordinate frame. `LOCAL` is valid before georeferencing. |
| `coordinate_systems.export_crs` | Default LAS export preset key from `export_crs.yml`. |
| `workflow.use_gpu` | Enables GPU use for supported COLMAP and SAM3 stages. |
| `workflow.auto_dxf` | Create DXF and IFC automatically after a successful processing run (default `true`; the project dialog can change it per project). |
| `workflow.control_points_enabled` | Enables control-point processing (`false` by default in `defaults.yml`; `workflow.control_points_mode` governs the workflow). |
| `workflow.control_points_mode` | `none` in `defaults.yml` (the project dialog defaults to `auto`, i.e. automatic when control points with coordinates exist); `after_alignment` pauses for manual control points; `automatic` detects targets and pauses only when the quality gate fails. |
| `splat.enabled`, `splat.quality` | Default Gaussian splat option for new SAM3 photo projects: `enabled: true`, `quality: fine` (`fine`, `compact` or `rooms`). See [splat.md](splat.md). |
| `control_points.crs` | CRS for imported GCP coordinates; default `EPSG:2056+5728` is LV95 horizontal coordinates with LN02 height. |
| `control_points.min_points` | Minimum usable GCP count required to resume processing; default three. |
| `control_points.min_observations_per_point` | Images in which a point must be marked; default two. |
| `control_points.max_reprojection_px` | Maximum RMS reprojection error accepted while triangulating a marked GCP. |
| `control_points.min_triangulation_angle_deg` | Minimum view angle accepted for a triangulated GCP. |
| `control_points.max_residual_warning_m` | Residual threshold shown as a warning in the GCP report. |
| `control_points.detection.*` | Automatic target detection (`samcloud/control_points/targets.py`): `enabled` (`true`), `target_type` (`cross` or `circle`), `secondary_target_type` (`none`, `cross` or `circle`: searched only in the small second-pass windows of points the primary type did not find), `polarity` (`bright`, `dark`, or `auto` for both), `min_contrast`, `min_score`, `max_saturation` (HSV limit for white targets), `ambiguity_ratio` (runner-up must score below this share of the best). |
| `control_points.min_projections` | Images a `pass` point needs in the automatic quality gate (`control` points need two). |
| `control_points.max_marker_reprojection_px` | Marker error limit of the automatic gate (error to the estimated marker position, as in Agisoft). |
| `control_points.merge_tolerance_m` | A target counts as `accepted` when its triangulated position lies within this distance (m) of the corrected prediction (at least 1 m for `control` points); otherwise it needs review. |
| `control_points.height_datum` (run result, not a setting) | Before the adjustment the detected targets are compared with the surveyed coordinates. A constant height offset between the survey and the drone GPS (other height system, drone without RTK) is written under `height_datum` in `reports/control_points_report.json` and the run summary; a single point that deviates from the shared offset by more than 0.3 m with RTK or 2 m with standard GPS is excluded as an outlier (needs review). The adjustment starts at that offset only when at least four matching control points agree on it and the height offset is clearly larger than their spread (more than three times the spread and more than 5 cm); otherwise the offset is only reported. The pre-GCP checkpoint table uses its own rules: a common height offset is removed before the plausibility check when at least three points agree on it within 0.5 m (RTK) or 5 m (standard GPS) and it is larger than the plausibility limit (1 m with RTK, 5 m with standard GPS); the quick height correction needs at least three agreeing points whose heights spread by at most 5 cm, or by at most twice the offset tolerance when a common offset was detected. These limits are fixed in code. Without an RTK fix (DJI `RtkFlag` 50 in fewer than 90 % of the images) or with a GPS camera fit worse than 0.5 m on average, an RTK request runs with standard-GPS accuracy; the run summary says so. |
| `control_points.search_radius_min_px`, `search_radius_max_px` | Bounds of the pixel search window around the predicted target position in the first pass. |
| `control_points.stage2_radius_px` | Search radius of the second pass, after the prediction has been refined. |
| `control_points.observation_outlier_factor` | An image click whose pixel residual exceeds this factor times the median residual of the marker is disabled. |
| `control_points.max_gate_iterations` | Maximum detect-adjust-gate rounds of the automatic mode. |
| `apriltags.enabled` | Search AprilTags for scale (`false` in `defaults.yml`). The project dialog turns it on by default for standard camera and 360 degree captures (indoor and outdoor), and leaves it off for GPS drones and scans. |
| `apriltags.outlier_pct` | A tag whose scale factor deviates more than this percentage from the median is ignored (default 3). |
| `apriltags.last_printed_id` | Highest tag ID printed from this project; the print dialog starts at the next ID (-1 = none). |
| `classification.geometry_refinement` | Switches the geometric refinement on or off. |
| `classification.class_set` | `outdoor` or `indoor` class set. |
| `classification.engine` | `sam3` or `flurseg`. FlurSeg only applies to the outdoor class set. |
| `classification.min_votes`, `tile_size`, `tile_min_overlap`, `mode`, `background_threshold`, `query_threshold`, `threshold_sweep` | Per-project copies of the SAM3 inference settings of `sam.yml`. |
| `classification.instances.*` | Instance association settings, see [`sam.yml`](#samyml). |
| `acquisition.video.frame_interval_seconds` | Camera video import: one frame every N seconds (default 1.0), each the sharpest within ±0.5 s of its interval point (at most half the interval). |
| `acquisition.panorama.frame_interval_seconds` | Default interval used to extract frames from a 360 degree MP4 video; extra frames follow fast motion. Each frame is the sharpest within ±0.5 s of its target time (at most half the distance to the neighbouring targets). |
| `acquisition.panorama.cubemap_face_size` | Resolution of the perspective cubemap views generated for COLMAP; `0` uses the native size (panorama width / 4), larger values are capped at native. |
| `acquisition.panorama.supported_image_extensions`, `supported_video_extensions` | Accepted panorama file types (`.jpg`, `.jpeg`; `.mp4`). |
| `viewer.sparse_cleaning.*` | Display-only clean-up of the sparse cloud (the COLMAP model is not changed): `min_track_length`, `max_reprojection_error`, `min_triangulation_angle_deg`, `max_camera_distance_factor`, `min_neighbors`, `min_points` (smaller clouds are shown unfiltered), `min_keep_ratio` (never hide more than 80 %). |

The copy of `application.language` in a project file is not used; the UI
language is not a project setting. The keys `project.keep_intermediate_files`,
`workflow.alignment_mode`, `workflow.georeferencing_mode`,
`workflow.export_format`, and
`control_points.continue_automatically` are stored with each project, but no
code reads them at the moment. A `storage` block (what to keep after a run) and
the `refinement` block (depth usage, model, gap fill and surface fusion) are added
to the project file by the dialog and the settings page; they are not part of
`defaults.yml`.

## `colmap.yml`

This file defines camera assumptions, matching, RTK/GPS accuracy, control-point
requirements, dense reconstruction, and the step 6 stages. It is split into
sections.

| Section | Content |
|---|---|
| `camera` | `camera_model` (`AUTO` resolves per capture type), `grouping` (cameras are grouped per flight by sequence number), `max_image_size` (4000 px longest side). |
| `features` | COLMAP SIFT extraction, see below. |
| `alignment` | `matching_strategy` (`auto`), `spatial_max_num_neighbors`, `spatial_max_distance_m`, `use_gpu`, `mapper` (`pose_prior` uses the per-image RTK/GPS covariances), `gravity_align_panorama` (`true`), `gravity_align_camera_indoor` (`true`), `yaw_align_walls` (`true`), `straighten_outdoor` (`true`) and `straighten.*` (`min_yaw_confidence` 0.3, `min_wall_normals` 100, `wall_max_tilt_deg` 15.0, `outdoor_min_facade_fraction` 0.1, `outdoor_max_relevel_deg` 15.0). |
| `tiepoint_filter` | Tie point filter passes (`max_reproj_error`, `min_tri_angle`, `min_track_len`) applied before the GPS alignment or control points. |
| `georeferencing` | RTK and standard GPS accuracy limits and prior standard deviations; `control_point_minimum_observations` is two because a point must be marked in at least two images; `input_height` (`ellipsoidal` default, `ln02` converted via CHGeo2004 for swipos `MSM_GISGEO_LV95LN02`, or `egm96` converted via the PROJ geoid grid). |
| `dense_reconstruction` | PatchMatch and fusion settings plus the step 6 blocks below. |

`features.engine` selects the programs for features and matching. `commercial` (default) extracts SIFT features on the CPU
with COLMAP (VLFeat, BSD) and compares the image pairs with SAMcloud's own exact matcher on the GPU
(`samcloud/colmap/matching.py`; without a CUDA GPU COLMAP's CPU matcher runs). `siftgpu` uses SiftGPU on the GPU, which is
licensed for education, research and non-profit use only; it never starts unless it is chosen. The project setting
`workflow.feature_engine` (Settings) and the CLI option `--feature-engine` override it. The number of parallel extraction
threads follows the free memory. The programs used are recorded in `products/sparse/features.json`. See
[licences.md](licences.md).

360 degree recordings with up to 2000 cube faces (333 panoramas) compare every image with every other one. Longer ones
(`samcloud/colmap/loops.py`) match each panorama with the next 10 and with the panoramas that look most similar in the
whole recording, so a room is recognised when the recording comes back to it. Without a CUDA GPU and with `siftgpu` long
recordings only match neighbouring panoramas.

Equal doors or stairs on another storey can move a part of a recording. After the camera alignment of every 360 degree video,
long or short, such a part is found because the path jumps there (more than 4 times the usual step while walking). It is
placed again without its distant pairs. The new model `sparse/0_repaired` is only used when the jumps are gone, at least 80 percent
of the images of the moved part have a place again (all of them if some panoramas came back to their old place) and the
reprojection error has grown by 10 percent at most. Panoramas that come back to the same place are taken to be right: if this
is true for all of them, the old model stays. They are only reported if a large jump still leads there. `sparse/0` and `database.db` stay as they are
until the run has finished; the cleanup at its end then only keeps the final model. If more than 30 percent of a
video stands out, nothing is changed. The project page warns when something could not be corrected, and
`alignment_quality.wrong_places` in the run summary has the numbers. Photos and the step from one video to the next are not
checked: those jumps are real. In a short video (up to about 40 panoramas) with several separate moved parts the usual step
cannot be told reliably, so such parts can stay undetected.

The `features` section controls COLMAP SIFT extraction. `max_num_features` remains
the limit for every capture type. For `panorama_360` only,
`panorama_peak_threshold` (default `0.003`) and `panorama_edge_threshold` (default
`20`) are passed to COLMAP to retain sufficient cubemap-face features; they do not
affect `drone_gps` or `camera` projects. For `camera` projects (photos, phone video)
`camera_peak_threshold` (default `0.004`) keeps weak features, so that blurred frames still align.

`alignment.gravity_align_panorama` defaults to `true`. For horizon-levelled
`panorama_360` inputs, SAMcloud derives gravity from the calibrated cubemap rig,
rotates the final sparse model so the up face points to `+Z`, and uses that model
for dense reconstruction. `alignment.gravity_align_camera_indoor` (`true`) levels
unreferenced indoor standard-camera captures from the camera ups and a sparse floor
plane. After levelling, `alignment.yaw_align_walls` (`true`) rotates unreferenced
indoor clouds about the vertical so dominant walls align with X/Y, and
`alignment.straighten_outdoor` (`true`) re-levels and yaw-aligns unreferenced outdoor
camera/360 clouds to vertical facades + ground (falling back to ground-only levelling
without clear facades). The resulting report (`reports/gravity_alignment.json`) records
the arbitrary scale, rig-pose spread, and sparse horizontal-plane cross-check. When
AprilTags or control points georeference the model, this step is skipped.

### Dense reconstruction and step 6

`dense_reconstruction.max_image_size: auto` derives the dense image size from
the image size with `auto.ratio`, `minimum`, and `maximum`. `patch_match`
overrides COLMAP's PatchMatch settings (empty means COLMAP defaults);
`fusion` holds the fusion thresholds. The following blocks belong to
[workflow step 6](../README.md#improve--filter-step-6):

| Block | Applies to | Purpose |
|---|---|---|
| `point_cleaning` | all capture types | removes points that at least `min_free_views` cameras see through (`free_space_margin`, `support_tolerance`, `free_ratio`); inactive when indoor surface fusion's own visibility check runs |
| `layer_cleanup` | outdoor class sets (drone, 360 outdoor) | `enabled: true`. Removes weak parallel ghost layers (repetitive roof texture gives PatchMatch a second depth above or below a roof or the ground). Per `patch_m` (2.0) plane patch the layer with the most view support stays; a stacked parallel layer is removed when it lies `min_gap_m` (0.12) to `max_gap_m` (1.0) from it and holds at most `max_support_ratio` (0.5) of its view support and `max_view_ratio` (0.75) of its mean views. Layers beside a surface (curbs, steps, roof edges), walls standing on it and equally supported layers stay. Needs no depth maps. Indoor projects keep their single layer through surface fusion. |
| `depth_fill` | indoor | Depth-Anything gap fill confirmed by neighbouring views (`neighbors`, `tolerance`, `min_baseline_m`, `max_depth`, `max_incidence_deg`, `min_agreeing_views`); `local_alignment` and `use_sparse` realign the prior per image tile; `units_per_metre: auto` uses 1.0 (or the project's explicit value) when the cloud scale is known (georeference, AprilTag scale, `settings.scale`) and only otherwise derives the scale from the storey height versus `nominal_storey_height_m`. The options `use_edges`, `halo_filter`, `anchor_rule`, and `plane_completion` are off (no measured gain). |
| `surface_fusion` | indoor, switchable per project | TSDF fusion of all depth maps (`voxel_m` 0.015, `truncation_m` 0.20, `geometric_weight` 10.0, `prior_weight` 1.0, `min_weight` 2.0), `mode: snap` (default) or `extract`, plane snapping (`plane_classes`, `plane_snap_m` 0.04, `plane_merge_m`, `plane_min_points` 5000, `plane_max_planes` 100, `plane_gap_m` 0.30, `plane_duplicate_m` 0.20, Manhattan directions `plane_manhattan` / `plane_manhattan_deg` 4.0 and extra measured directions `plane_extra_directions` / `plane_extra_max` 4 / `plane_extra_min_share` 0.002 / `plane_extra_min_length_m` 1.5), `clip_to_levels` / `clip_to_levels_mode: outer`, visibility and hidden-point checks (`visibility_check`, `visibility_margin_m` 0.03, `visibility_margin_rel` 0.01, `visibility_min_through` 2, `wall_min_seen_views` 3, `point_min_seen_views` 2, `point_hidden_views` 10), haze filter (`min_neighbors` 30, `neighbor_cell_m` 0.03, `neighbor_passes` 2), `depth_edge_filter`, `mirror_filter`, optional `hidden_filter` and `behind_wall_filter` (both off), and class coherence for wall, ceiling, floor, furniture, door, window, unknown. |
| `outdoor_depth` | outdoor class set (drone, 360 outdoor) | `enabled` (default `false`; switch on per project) runs the depth prior, `depth_fill` and `surface_fusion` (snap) for outdoor projects too; its `depth_fill` (`max_depth` 250, `min_baseline_m` 3.0, `max_neighbor_distance_m` 80, `tolerance` 0.005, `free_space_margin` 0.005, `spacing_m` 0.04, `max_points` 6000000) and `surface_fusion` (`voxel_m` 0.05, `max_voxels` 800000000, `truncation_m` 0.40, `max_prior_depth` 250, `max_geometric_depth` 400, `prior_agree_tolerance` 0.01, `max_residual_m` 0.05, `dedupe_m` 0.01, `visibility_margin_m` 0.05; no indoor planes, mirrors, class coherence or haze filter) keys override the indoor values. Outdoor-only rules: `below_ground_margin_m` drops fill points under the lowest measured point of their column, `unsnapped_classes` keeps foliage and thin objects as measured, `keep_not_converged` keeps points the coarse field cannot place. Switchable per project like indoors. |
| `superpoint_vote` | indoor | majority vote of broad classes inside geometry/colour superpoints (`majority_share`, `protect_min_points`, `relabel_classes`) |
| `plane_fill` | indoor | grid fill of fitted planes, disabled |
| `capture_profiles` | per capture type | `drone_gps`, `camera`, and `panorama_360` each hold overrides for the blocks above; the 360 profile sets `patch_match: {window_step: 2}` |

Indoor step 6 details (all in `dense_reconstruction`, code defaults in the modules named in the comments of `config/colmap.yml`):

- `depth_fill.label_mode: multiview_majority` takes the class of a filled point from a vote over the neighbour views
  (`source_view` uses the reference view only). `updown_faces_no_wall: true` (360 cubemaps) stops the up / down faces
  from deciding wall versus ceiling / floor (`updown_vote_mode: geometry` relabels by surface orientation, within
  `updown_horizontal_deg` 30 and `updown_vertical_deg` 70). `clip_to_levels_mode: outer` always clips below the lowest
  floor and above the highest ceiling level (`single` only with one level).
- `surface_fusion.mirror_filter` keeps the mirror surface and deletes reflection points only from
  `phantom_min_behind_m` (0.15 m) behind the plane. The plane gate (`plane_gate_max_tilt_deg` 5, `plane_gate_max_offset_m`
  0.20, `plane_gate_action: snap_to_wall_parallel`, `plane_gate_require_wall: true`) snaps a mirror to the parallel wall plane;
  `require_wall_host_sides` (3) and `sanity_action: report` check host wall framing; `mask_spill_guard`, `merge_duplicates`,
  `polygon_mask_all_views`, `min_camera_distance_m` and the protect band (`protect_band_m` 0.15, `protect_front_m` 0.05,
  `protect_phantom: true`, `protect_band_track_input: true`, `protect_snap: plane`) keep real surfaces next to the mirror.
  `debug_stage_masks` (off) writes `dense/surface_fusion_stages.npz`.
- The `outdoor_depth` block is off by default: switched on, it gives drone and outdoor 360 projects the same
  depth-aware step 6 (distances in metres, tolerances relative to the depth).

Inline comments in `config/colmap.yml` record why individual values were chosen.

### Depth/normal prior

Step 6 uses `depth_prior.usage` to select the indoor depth model. MoGe-2 only: `moge2_known_fov` (default `true`) passes the camera field of view instead of letting MoGe-2 guess the focal length, and `moge2_global_check_min_pixels` (500) is the number of COLMAP pixels a view needs for the median-fit fallback. MoGe-2 predicts every view four times (1200 and 400 image tokens, as taken and mirrored); step 6 keeps the prediction that fits the COLMAP depth best and keeps a pixel only when another good prediction lies within `candidate_agreement` (default 0.1 = 10 %).
The default, `usage: commercial` with `commercial_model: moge2`, selects MoGe-2 ViT-L Normal (MIT). Set
`commercial_model: v2_small` for V2 Small (Apache-2.0). `usage: non_commercial` selects Depth Anything V2 Large, which is
licensed CC-BY-NC-4.0 (non-commercial use only); SAMcloud never falls back to it.

In Settings, choose the usage, select the model for commercial use, or turn
the prior off. The project stores these choices under `settings.refinement`.
`depth_usage` overrides the global usage. A missing or `auto` `depth_model`
follows the configured model for that usage. An explicit `off` disables the
prior for either usage. With no project usage, an explicit `large` selects
non-commercial use, while `small` and `moge2` select commercial use. This
preserves model choices in older projects. An explicit project usage takes
precedence over an incompatible model. The CLI accepts the same overrides
through `--depth-usage` and `--depth-model`. Omit the latter for automatic selection.

| Model | Local weights | Code |
|---|---|---|
| Depth Anything V2 Large | `models/depth_anything_v2/depth_anything_v2_metric_hypersim_vitl.pth` | `third_party/Depth-Anything-V2` |
| Depth Anything V2 Small | `models/depth_anything_v2/depth_anything_v2_metric_hypersim_vits.pth` | `third_party/Depth-Anything-V2` |
| MoGe-2 ViT-L Normal | `models/moge2/vitl-normal/model.pt` (also accepts the legacy folder `moge-2-vitl-normal`) | Python package `moge` (`requirements-moge.txt`, installed by `setup.bat`) |

SAMcloud uses local weights. If the selected weights or package are missing,
step 6 reports the reason and continues without a prior. With MoGe-2,
`normals: true` also writes `dense/depth_normals/<view>.npy`. The cache uses
the provider, model and normals setting recorded in `dense/depth_prior.json`.

## `splat.yaml`

Folder settings for the Gaussian splat trainer ([splat.md](splat.md)). Both keys default to `""` and are resolved in order: environment variable first, then `config/splat.yaml`, then the local `tools/` subfolder.

| Key | Default | Meaning |
|---|---|---|
| `gsplat_directory` | `""` | Folder containing gsplat's `.venv` created by `setup_gsplat.bat` (Apache-2.0; env `SAMCLOUD_GSPLAT`, fallback `tools/gsplat`). |
| `trainer_directory` | `""` | Optional folder of an external PERF-GS installation (non-commercial; env `SAMCLOUD_PERF_GS`, fallback `tools/perf-gs`). |

## `scan_profile.yaml`

Configuration overlay applied automatically by laser scan (`E57`) jobs only (`samcloud/scan_cad/project.py`); photo projects never read it. Top-level keys match the config stems below, and all lengths are real metres.

| Stem | Keys and values | Meaning |
|---|---|---|
| `dxf_export` | `preview: {max_points: 20000000, voxel_size: 0.10, fit_grid: false}`, `levels: {min_floor_area_m2: 25.0, max_floor_to_ceiling: 9.0, max_slab_thickness_m: 1.5}`, `geometry: {wall_max_thickness: 0.9}` | Keeps large multi-storey scan previews and thick structural walls / slabs within bounds. |
| `ortho` | `point_colours: true`, `pixel_size_indoor: 0.02` | Colours indoor scan orthos from scan points and keeps large storeys under the pixel cap. |
| `ortho_plan` | `clean_plan: {nominal_storey_height: 0}`, `indoor_vertical: {lowest_ceiling_m: 2.0, wall_point_grid_m: 0.02}`, `indoor_scan_walls: {enabled: true, max_thickness_m: 0.90}`, `walls: {max_thickness_m: 0.90, room_edge_walls: false}`, `plan_polish: {room_slit_m: 0.24}`, `structure: {column_max_section_m: 1.2, stair_max_width_m: 6.0, stair_tread_m: [0.18, 0.65], stair_comfort_m: [0.50, 1.00]}` | Uses real metres instead of storey scaling, enables measured scan wall thicknesses up to 0.90 m, disables data-edge walls, and widens column/stair bounds for large buildings. |
| `cad_snap` | `enabled: false` | Leaves measured scan wall faces at their scanned positions instead of snapping to photo 3D lines. |
| `bim_openings` | `dedupe: {plan_doors_yield_on_their_wall: true}` | Keeps measured doors next to openings on intersecting walls. |
| `bim_scene` | `openings: {max_join_shift_m: 0.30}`, `walls: {standard_thickness: {enabled: false}}` | Keeps measured scan wall thicknesses and prevents joined openings from overhanging short pieces. |
| `plane_shell` | `walls: {standard_thickness: false}` | Keeps measured scan wall thicknesses when `plane_shell` runs. |

## `export_crs.yml`

This file defines the LAS export CRS choices shown in the settings page. Each
preset has a stored key, display label, PROJ-readable target, height-system
description, and optional `required_grids`. `LOCAL`, `EPSG:4326`, and
`EPSG:2056` are the standard presets. Add other CRSs here and install every
listed geoid or transformation grid yourself in the PyProj data directory;
SAMcloud rejects missing grids and never uses ballpark transformations. Restart
SAMcloud after changing this file.

## `sam.yml`

This file controls the SAM3 weight location (`model.weights`, default
`models/sam3.pt`, excluded from Git), prompt confidence threshold, tile size,
overlap, and multi-view voting threshold. `inference.mode` selects the default
`segearth_ov3` head-fusion path; `legacy` remains available for comparison.
For SegEarth-OV3, `background_threshold` is the per-point background threshold,
`query_threshold` filters decoder queries, and `threshold_sweep` can list A/B
thresholds. The paper does not publish a fixed tau, so choose it per dataset.
`output` selects which products are written (`write_ply`, `write_las`).

The `instances` block controls the per-point object instances
([instances.md](instances.md)); the project copy lives under
`classification.instances` in `defaults.yml`:

| Key | Meaning |
|---|---|
| `enabled` | Compute `instance_id`; `--no-instances` on the pipeline overrides it. |
| `query_threshold` | Minimum SAM3 query confidence of an instance mask. |
| `mask_threshold` | Mask probability that counts as inside the object. |
| `min_mask_pixels` | Smallest mask kept per view. |
| `merge_overlap` | Two same-class per-view masks are linked when they share at least this fraction of the smaller mask's points. |
| `min_shared_points` | Minimum number of shared points for two masks to be linked. |
| `min_views` | Distinct views in which a point must belong to the winning object. |
| `min_points` | Smallest instance kept after refinement. |
| `split_radius_m` | Linking radius (m) used to split a linked mask group into spatially connected objects. |
| `debug_ply` | Also write `classified_instances.ply` with one colour per instance. |

## `flurseg.yml`

FlurSeg is the project's own EoMT-DINOv3-L semantic segmentation model (trained on
SAM3 pseudo-labels; published at <https://huggingface.co/AIhdproduction/Flurseg>). In
the project settings it can replace SAM3 for the **outdoor** class set
(`classification.engine: flurseg`); indoor projects always use SAM3. The file holds
the model folder (`model.directory`), the sliding window (`window_size` 768,
`stride` 384), `batch_size`, `precision` (`fp16` or `fp32`), and `class_mapping`
from the 11 FlurSeg classes to the SAMcloud outdoor classes (`other` maps to
unknown). FlurSeg uses the same weighted multi-view voting, confidence scores
and step 6 as SAM3. It needs `transformers` and `scipy` (in `requirements.txt`).

"Reclassify" on the dashboard (pipeline `--reclassify`) re-runs only the
classification and step 6 on the kept dense cloud, recreating the undistorted
images if compaction released them. This allows a SAM3/FlurSeg comparison on
exactly the same points. When the inputs are only in the processing cache they
are linked (or, if they fit, copied) into `reclassify_staging_<id>` in the
project, which stays there. Afterwards step 6 cannot be recomputed from that
cache, because it holds the previous classes.

The FlurSeg model folder is not part of the repository (`models/` is ignored).
See the README for the download. In a drone test project comparison it is about 15x
faster per image than SAM3, with 93 % agreement in FlurSeg's 11-class taxonomy.

### Project class customisation (SAM3 only)

When a project is created with SAM3 (outdoor or indoor), the "Klassen anpassen" panel lets you
edit the prompts of the standard classes and add own classes (English name, German label,
prompts, colour). The result is written to the project's own `config/classes.json`, which the
pipeline (`--classes-json`), the LAS export and the dense viewer then use instead of the global
file. Standard classes keep their ids and names because step 6 and the geometry rules address
them by name; own classes are appended and get free LAS codes from 64. FlurSeg's classes are
fixed by its training and cannot be customised.

## `classes.json`

This file provides separate ordered prompt lists for `outdoor` and `indoor`
classification. The project setting `classification.class_set` chooses one of
them before a SAM3 run. The LAS exporter maps the selected IDs to
Cyclone-compatible LAS codes, including standard ASPRS codes where available
and custom codes for project-specific classes.

| Key | Meaning |
|---|---|
| `unknown_class_id`, `unknown_class_name` | ID 0, *Unknown/noise*. |
| `prompts`, `indoor`, `outdoor` | Ordered prompt list per class set (comma-separated synonyms per class; every prompt is sent to SAM3 on its own). |
| `las_codes`, `colors`, `labels_de` | LAS code, viewer colour, and German label per class and set. |
| `suppress` | Prompts per class set whose winning points become Unknown/noise. Indoor: curtains. |
| `mirror` | Mirror prompts per class set, used by the mirror detection of step 6. |
| `instance_classes` | Classes that receive instance IDs (walls, floors and ceilings are never listed). |
| `classes_revision`, `class_upgrades` | Revision of the class file (now 3) and what each revision added; revision 3 appends the outdoor class `road marking` (LAS code 82, colour `#FFEC00`, German label *Strassenmarkierung*). When a project's own `classes.json` is read, only upgrades it has not seen are merged in memory: edited prompts, own classes and IDs stay. |
| `instance_secondary` | Prompts and classes of the secondary instance layer per class set (screens, ceiling equipment), see [instances.md](instances.md). |
| `instance_label_votes` | Label families whose synonyms count as one name, and `weak` names that label an object only when nothing more precise was found. |
| `instance_label_aliases` | Maps a SAM prompt text to its canonical object label before instances are merged. |
| `instance_labels_de` | German object names for the viewer card and the DXF labels. |
| `fine_terms`, `fine_aliases`, `fine_term_classes` | Fine vocabulary (sofa, bed, ...) stored per point as `fine_term`, aliases, and the class each term belongs to. |

## `geometry.yml`

Optional geometric post-processing for georeferenced outdoor classifications.
It builds a robust terrain model, measures height above ground and local
flatness, and applies per-class plausibility rules. When SegEarth-OV3 is used,
the pipeline also stores `classified_scores.npz` and supplies its top-one and
top-two confidence scores to refinement. `confidence.protect_above` protects
high-confidence SAM labels, `dtm_min_confidence` excludes uncertain ground from
terrain estimation, and `second_best_min` enables a confident SAM second choice
before neighbour reassignment. The `support` block controls the local horizontal
surface used to keep low vegetation and roof railings on roofs. `flat_roof.strong_min_hag` always
converts tall, planar roofs, while its ambiguous band respects SAM confidence.
The curb rule requires nearby valid road or sidewalk points; the overhead power
line rule rejects planar elevated patches. It is enabled by default through
`classification.geometry_refinement` and can be switched off in the settings;
`classified_raw.ply` remains next to the refined output for A/B comparison.
Thresholds are in metres and should be tuned against a representative project.

The `outdoor_cleanup` block (`samcloud/engine/geometry/outdoor_cleanup`) is an outdoor classification cleanup chain
that runs inside the refinement. It is on by default (`enabled: true`; `false` gives the previous refine output
unchanged); the step order is fixed in code and every step has its own `enabled` switch (all on):
`lawn_segments` (mowed-lawn green segments at terrain level become one lawn), `flat_roof` (also for steel structure),
`raised_manhole`, `curb_pave_rel`, `fence_carpet`, `reassign_whitelist` / `unknown_all` (fallbacks assign only the
classes of the central `recipients` whitelists), `ground_window`, `terrain_manhole` (shape-aware cover plates),
`pole_gate`, `fence_corridor`, `carpet_strip`, `power_line_gate`, `wall_protect`, `terrace_fill` and `paving_unify`
(road / sidewalk unification by a minimum cut on a 0.25 m grid). `protected_classes` and the per-class rules use the
class names `power line` and `construction machinery` of `classes.json`.

## `class_refine.yml`

Class refinement rules at the very end of step 6, after the geometric refinement, the indoor cleanup and the
window filter (`samcloud/engine/class_refine`). The stage only relabels points; it never adds, moves or deletes
any, so it cannot create extra point layers at walls. It has one section per class set (`outdoor`, `indoor`), each
with `enabled`, `mode` (`apply` or `audit`; audit only writes `reports/class_refine_report.json`), the shared
models (`terrain`, `support`, `floor`, `features`, `evidence`, `green_index_min`) and `rules.<name>` with
`enabled` plus the rule's thresholds. The rule order is fixed in code.

| Class set | Rules (default) |
|---|---|
| outdoor (georeferenced only) | `ground_lift`, `raised_vegetation`, `vegetation_split`, `tree_whole`, `vegetation_on_terrain` (lawn → ground), `roof`, `facade`, `stairs`, `surface_regions`, `surface_islands`, `surface_fine`, `spikes`, `road_markings`, `islands`: all on; `surface_mixed` **off** |
| indoor | `floor_objects` on, `orientation` **off**, `islands` on |

Tree test of `vegetation_split` (R2): a vegetation component is a tree when at least `min_tree_points` (8) of its raised
points (above `low_max_hag`) are at least `shrub_max_height_m` (2.0 m) high **and** they are at least `min_tree_share`
(0.10) of its raised points. The share keeps the rim of a green roof low vegetation. A component also counts as a tree when
the median of its tall points reaches `min_crown_rise_m` (1.0 m) above `shrub_max_height_m` (a crown over a dense hedge).
`min_raised_points` (30) is the count a component needs at all. `tree_whole` gives the low-vegetation points under or inside
a tree crown (at least `min_hag` 0.5 m above the support, at most `gap_m` 1.0 m under the crown base) to the tree.
`surface_islands`, `surface_mixed` and `surface_fine` clean the surface classes (ground, road, sidewalk, low vegetation);
`road_markings` (`source_classes`, `cell_m`, `min_area_m2`, `max_height_m` 0.08 m and the colour keys) labels paint on
pavement as the class `road marking` (LAS 82, yellow).

Every rule, its origin in the Metashape AI Classifier, the SAMcloud extensions (multi-view SAM votes, support
surface, component votes) and the measured effect are described in [class_refine.md](class_refine.md). The
config overlay (`SAMCLOUD_CONFIG_OVERLAY`, top-level key `class_refine`) changes it per experiment; the CLI
`python -m samcloud.engine.class_refine --input … --class-set … --metrics before_after.json` measures it on a
copy without touching the project.

## `class_profiles.yml`

Per-class plausibility profiles and the indoor cleanup chain (`samcloud/engine/profiles`,
`samcloud/engine/indoor_cleanup`). It has five parts:

| Part | Default | Content |
|---|---|---|
| `indoor`, `outdoor` | `enabled: false` | Generic class profiles (`checks`, `on_fail`, `conflicts` per class). Every class is listed as a neutral placeholder without checks, so the output is identical to a run without this section. `mode: audit` only reports. Validate with `python -m samcloud.engine.profiles validate --profiles <file>`. |
| `indoor_cleanup` | `enabled: true`, `mode: apply` | Chain at the end of step 6, after the instance ids are attached; indoor runs only. A failing stage is reported and never stops the run; the report is `indoor_cleanup.json`. The step order is fixed in code; every step has `enabled` and `params`. |
| `indoor_cleanup.guards` | `curtain` on, `pillar` on, `recipients` on, `mirror` off | Protection of curtain surfaces, real pillars (compact column clusters at least 1.2 m tall that reach the ceiling) and the class lists a step may reassign to; the mirror guard (frozen mirror planes) is off. |
| `level_fill` | `enabled: true`, `mode: apply` | Closes holes of the floor and ceiling levels with the depth evidence in `products/depth` (`samcloud/engine/level_fill.py`), after the cleanup chain and before the window filter. Points are added only on a level the cloud already has, where at least `min_views` (2) views measured it, no camera looks through the place (`max_through`) and a camera sees it without a `blockers` class in between; a floor is only filled below a measured ceiling (`ceiling_reach_m`). Existing points stay as they are. Without a readable `free_space.npz` nothing is filled and the run says so. Cloud, scores and report change together: a failure restores the old files, after a crash the next start does. Finished project: `python -m samcloud.engine.level_fill --project <project>` (keeps the previous cloud in `products/classified/before_level_fill`, `--mode audit` only reports). The report is `level_fill.json`. |
| `window_filter` | `enabled: true`, `mode: apply` | Removes points seen through windows to the outside (`samcloud/colmap/window_filter.py`): a point more than `margin_m` (0.25) behind a window plane is removed when at least `through_share` (0.8) of the cameras that confirm it by depth see it through an opening; points inside the floor / ceiling footprint never go. It runs after the cleanup chain and the level fill. Step 6 keeps the geometric depth maps for it (everything else of the stereo cache is freed before) and frees them right after it; without depth maps it is skipped. |

Points in total and per class after every step are always in `reports/run_metrics.json` (`settings.point_counts`), those of the stages inside the surface fusion in `products/dense/surface_fusion.json` (`stage_counts`).

The outdoor class `road marking` is a neutral placeholder in the outdoor profile like every other class. In the `levels` step `floor_secondary_min_share` (0.25) lets heights count from the own storey floor, the main floor plus further real floor levels.

Cleanup steps, all on except `ceiling_wall_plane`: `instance_sanity` and `instance_compactness` (furniture, appliance
or equipment instances that are really wall or ceiling surfaces), `instance_repair` (one instance = one object: person
instances of the camera operator become unknown, oversized chairs and stools are split, adjacent pieces of one table or
shelf are merged, floor-standing storage is completed to the floor), `structure_gates`, `service_gates`, `levels`,
`ceiling_attached`, `kitchen`, `washbasin`, `sanitary_fill`, `sanitary_stray`, `floor_veto`, `window_offplane` (far-side
window points) and `mixed_openings` (door / window panes of one opening get one class). `ceiling_wall_plane` is off.
Run the chain by hand with `python -m samcloud.engine.indoor_cleanup --help`. The config overlay
(`SAMCLOUD_CONFIG_OVERLAY`, top-level key `class_profiles`) changes it per experiment.

## `lines3d.yml`

3D line mapping (`samcloud/lines3d`): photos with the fixed COLMAP poses give 3D line segments in the coordinates of
the classified cloud (`<project>/lines3d/lines3d.npz`). It is a pipeline step after the classification, on by default
(`enabled: true`, CPU, a few minutes per project; skipped with a warning when no dense workspace is found). By hand:
`python -m samcloud.lines3d --project <project folder>`. Lengths ending in `_m` are metres.

| Key | Default | Meaning |
|---|---|---|
| `units_per_metre` | `auto` | Cloud units per metre: from the project (georeferenced, AprilTag or project setting = 1.0; unscaled indoor = storey height) or a number. |
| `detector.name` | `opencv_lsd` | `opencv_lsd` (OpenCV line segment detector, no extra dependency), `deeplsd` (needs the code, `pytlsd` and the weights file `deeplsd.weights`, never downloaded) or `auto` (DeepLSD when available). |
| `detector.min_length_px`, `max_segments_per_image` | `20`, `4000` | Shortest 2D segment; the longest segments are kept. |
| `detector.merge_2d.*` | on | Collinear 2D fragments of one edge are joined before matching. |
| `images.max_images`, `exclude_name_patterns` | `0` (all), `[]` | Image subsample and fnmatch patterns, for example the up / down faces of 360 cubemaps. |
| `neighbours.count` | `10` | Partner views per image. |
| `depth_prior.source` | `auto` | `auto` (depth maps, else a z-buffer of the classified cloud), `depth_maps`, `cloud` or `none`. |
| `verify.min_views` | `3` | Distinct images with a supporting 2D segment (`tol_px` 2, `tol_angle_deg` 3). |
| `merge.*` | on | Collinear 3D fragments are joined (`max_angle_deg` 2, `max_perp_m` 0.03, `max_gap_m` 0.20). |
| `filter.min_length_m`, `max_reproj_px`, `max_cloud_dist_m` | `0.05`, `2.0`, `0.20` | Lines that are shorter, reproject worse or lie farther from the classified cloud are dropped. |
| `cloud.*` | on | Per-line score against the classified cloud. |
| `boundaries.enabled` | `false` | Class-aware filter of the 2D segments from the SAM label images; keeps only boundary kinds (`wall_floor`, `wall_ceiling`, `jamb`, `head`, `mullion`) and writes `kind` into `lines3d.npz`. |
| `output.*` | on | `write_ply`, `write_cache` (2D detections for reruns), `write_observations`. |

## `cad_snap.yml`

Snaps CAD edges to measured 3D line segments (`samcloud/cad_snap`). The snap runs once on the shared geometric model
(indoor: before the clean plan result and `plan_model.json` are written; outdoor: before the scene's DXF and IFC are
built), so DXF and IFC stay consistent. Edges without a trustworthy line stay exactly as they are, and projects without
`lines3d/lines3d.npz` are not snapped. With `enabled: false` nothing changes, not even the plan fingerprints.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `true` | Global switch. |
| `lines_path` | `""` | Other lines file (absolute or relative to the project); empty = `<project>/lines3d/lines3d.npz`. |
| `quality.*` | `min_views` 3, `max_reproj_px` 1.5, `max_cloud_dist_m` 0.20, `min_length_m` 0.10 | Gates a line must pass before any matching; lines with an unknown cloud distance pass the cloud gate (`allow_unknown_cloud_dist`). |
| `field.*` | | Displacement field that moves the vertices on a shifted edge. |
| `types.<type>` | see below | Per element type: `enabled`, `tolerance_m` (largest line-to-edge offset accepted as a candidate), `max_shift_m` (a larger shift is rejected, not clamped), `min_lines` / `single_line_min_views` (evidence), `keep_share`, `classes` (pairs of LAS code sets the line must separate). |

Types switched on: `wall` and `opening_jamb` (indoor). Types switched off: `curb`, `paving`, `building_outline`,
`site_wall`, `fence` (outdoor) and the kind-matched `wall_floor`, `wall_ceiling` and `opening_edge`, which need
`boundaries.enabled` in `lines3d.yml` and then take over their kinds from the generic `wall` and `opening_jamb`.

## `bench.yml`

Switches of the benchmark harness (`samcloud/bench`, `python -m samcloud.bench`, details in the module docstrings). It
measures a `*_bench` copy of a project on fixed metric sets and compares labels; every switch ships off, so a normal run
is unchanged. `completeness` (plan versus point cloud, `tolerance_m` 0.10), `cleanliness` (tiny walls, duplicates,
jitter, optional zone), `ground_truth` (reads `reports/gt_measures.csv` and `reports/gt_outline.json` of the project)
and `degraded` (keeps a share of the points and drops walls, fixed `seed`) are `enabled: false`; `wall_sharpness`
(code default) is on. `SAMCLOUD_CONFIG_OVERLAY` with a `bench` section works as for every file.

## `viewer.yml`

| Key | Meaning |
|---|---|
| `viewer.engine` | `potree`; the canvas preview is used when Potree or PotreeConverter is missing. |
| `viewer.point_budget` | Potree point budget (default 5 000 000). |
| `viewer.default_display_mode` | `rgb` or class colours on opening. |
| `viewer.allow_measurements`, `allow_clipping_volumes` | Viewer features. |
| `classification.default_visibility`, `allow_isolation`, `allow_rgb_switch` | Class visibility defaults and controls. |

Per-project class colours are saved with the project.

## `dxf_export.yaml`

Global defaults for the DXF export (`samcloud/dxf/config.py` validates every
key). Project-specific choices made on the DXF page (mode, profile, scale,
alignment, levels, cell size, layer overrides, view options, plan variant) are
stored in `<project>/products/dxf/state.json` and never change this file.

| Key | Meaning |
|---|---|
| `mode_detection.indoor_share` | Share of wall/ceiling/floor points (codes 100–102) above which a LAS without provenance counts as indoor. |
| `loading.chunk_size` | Points read per LAS chunk; bounds memory use for large files. |
| `preview.max_points` | Maximum points kept in the voxel preview (`preview.npz`). |
| `preview.voxel_size` | Fixed preview voxel size in metres; `null` derives it from extent and `max_points`. |
| `plausibility.indoor_min_extent`, `indoor_max_extent` | Indoor extent range in metres; outside it the preview shows a scale warning. |
| `plausibility.outdoor_min_extent`, `outdoor_max_extent` | The same range for outdoor projects. |
| `alignment.ransac_iterations`, `ransac_distance` | RANSAC iterations and inlier distance (m) for the floor plane used to estimate gravity. |
| `alignment.min_floor_points` | Floor points needed for the RANSAC path; otherwise surface normals are used. |
| `alignment.normal_sample_size`, `normal_neighbors` | Sample size and neighbourhood for the normal-based fallback and wall yaw. |
| `alignment.align_wall_yaw` | Also estimate the yaw that puts walls on the X/Y axes (can be switched off per project on the DXF page). |
| `levels.bin_size`, `gaussian_sigma` | Height histogram bin (m) and smoothing used to find floor and ceiling peaks. |
| `levels.min_point_count`, `min_prominence` | Minimum support and peak prominence for a detected surface. |
| `levels.floor_point_tolerance` | Height tolerance (m) when counting points that support a floor. |
| `levels.min_floor_to_ceiling`, `max_floor_to_ceiling` | Accepted storey height range in metres. |
| `levels.fake_floor_below_ceiling_m`, `fake_floor_above_ceiling_m` | Floor labels this close below (0.50 m) or above (0.10 m) the lower ceiling are rejected; a thin slab can still carry a floor with its own upper ceiling. |
| `levels.slab_floor_classes` | `[1, 105]` (unclassified, stairs). Storeys without floor-class points (stairwells): a horizontal peak of these LAS classes on a slab with a ceiling 2-6 m above is a floor. `[]` switches it off. |
| `levels.max_slab_thickness_m`, `slab_ceiling_overlap`, `storey_sequence_tolerance_m` | Slab thickness limit (1.0 m, measured above a ceiling peak); share of the storey ceiling above that must lie over the slab (0.5; a gallery or loft bed is no storey); stairs up to the slab keep the top storey of a stairwell when it sits on the slab over the ceiling of the storey below or continues a regular storey sequence (height of the two floors below within 0.4 m). A large horizontal surface of any class (a floor labelled wall or unclassified) on the slab over a lower ceiling is a floor candidate too when it covers at least 40 % of the storey below and lies over its ceiling (`samcloud/dxf/levels.py`). |
| `levels.stair_cluster_eps`, `stair_cluster_min_samples` | DBSCAN settings that group stair points before assigning them to a level. |
| `geometry.indoor_cell_size`, `outdoor_cell_size` | Raster cell size (m) for plan extraction; a project can override it on the DXF page. |
| `geometry.closing_kernel` | Morphological closing kernel (cells) before polygons are traced. |
| `geometry.simplify_tolerance` | Default polygon/line simplification tolerance (m). |
| `geometry.wall_direction_tolerance_degrees` | Angle tolerance for treating wall pieces as parallel/collinear. |
| `geometry.wall_min_thickness`, `wall_max_thickness` | Wall thickness range (m); two faces closer than the maximum become one wall. |
| `geometry.wall_merge_gap`, `wall_corner_distance` | Gaps (m) closed between wall pieces and at corners. |
| `geometry.wall_min_length` | Shortest wall segment kept (m). |
| `geometry.wall_opening_bridge` | Largest gap (m) bridged between collinear wall pieces when looking for openings. |
| `geometry.opening_max_distance`, `opening_cluster_eps` | Maximum door/window distance to a wall and clustering radius (m). |
| `geometry.skeleton_min_length` | Shortest centre-line kept for skeleton layers such as road markings and fences (m). |
| `geometry.indoor_default_height` | Storey height (m) used when a level has no ceiling. |
| `geometry.vector_grid_size` | Cells per side of the spatial grid that the review canvas uses to cull DXF entities. |
| `geometry.fill_under_canopy` | Fill ground below tree canopies in outdoor plans. |
| `symbols.door_leaf_thickness_m` | Door plan symbol (0.04 m): the leaf is a closed rectangle this thick beside the thin swing arc (a true DXF `ARC`, radius = leaf length, centre = hinge). The `DOOR` block is unit-scale, so the DXF holds one block per leaf share of the width (`DOOR_T044` = leaf 0.044 of the width, for example 40 mm at 0.90 m); `0` draws the leaf as one line (block `DOOR`). |
| `plan_sync.enabled` | Indoor 2D DXF from the plan model (default `true`): walls (one outline per IFC wall body), doors / windows / passages, room outlines and labels and furniture are drawn from the same scene as the IFC (`build_scene` of `plan_model.json`), so DXF and IFC show the same elements, positions, sizes and types; each entity carries XDATA `SAMCLOUD` (element id = IFC Tag, IFC class, IFC GlobalId, merged plan walls). Mesh items (monitors, TV) are drawn as a rectangle with a symbol and a label. `false` exports the cached orthophoto drawing as before. |

## `dxf_layers.yaml`

`layers` is a list; each entry maps Cyclone classification codes to one DXF
layer. Layer names must be unique (except `IGNORE`). Per-layer `mode` and
`z_band` can be overridden per project on the DXF page.

| Key | Meaning |
|---|---|
| `project_mode` | `indoor` or `outdoor`: the projects this layer applies to. Older entries write the project mode into `mode` instead; they are mapped automatically. |
| `mode` | Extraction mode: `cut_band` (points within `z_band` above the level floor), `footprint` (all points projected), `top_surface`, `ground_surface`, or `ignore`. |
| `codes` | Cyclone classification codes collected into this layer (must exist in `config/cyclone_codes.yaml`). |
| `name` | DXF layer name, for example `A-WALL` or `S-GRND`. |
| `color` | AutoCAD colour index (ACI, 1–255). |
| `true_color` | Optional `[r, g, b]` colour instead of the ACI colour. |
| `lineweight` | Optional DXF lineweight (hundredths of a millimetre). |
| `linetype` | DXF linetype, normally `CONTINUOUS`. |
| `geometry` | Vectorisation: `wall`, `opening`, `polygon`, `line`, `furniture`, `skeleton`, `circle`, `tree`, `point` or `ignore`. |
| `z_band` | `[low, high]` in metres above the level floor; required for `cut_band`. |
| `min_area` | Smallest polygon kept (m²). |
| `simplify_tolerance` | Simplification tolerance for this layer (m). |
| `hatch` | Add a solid hatch to closed polygons. |

Road markings (code 82, layer `S-MARK`) are drawn as filled polygons in ACI 2 (yellow; `min_area` 0.05 m²). The curb layers `S-CURB-OK` and `S-CURB-UK` (top and bottom edge of the kerb, from 3D edges and cross sections) are in `outdoor_extra_layers`.

`outdoor_extra_layers` and `assistant_layers` are not class-driven and are ignored by the layer loader. The first is the
style table the drone writer uses for the layers without class codes (roof, roof edge, windows, doors, beams
`S-BLDG-BEAM`, canopies `S-BLDG-CANP`, canopy supports `S-BLDG-COLS`, chimneys `S-BLDG-CHIM`, roof windows
`S-BLDG-SKYL`, stairs `S-STAIR`, contours, spot heights, boundary, and the `*-TEXT` label layers of survey plans); the
colours of the outdoor categories come from [`outdoor_style.yaml`](#outdoor_styleyaml). `assistant_layers` holds the
layers that are drawn only into plans the AI assistant edited (`A-FURN-MANUAL`, `S-TREE-MANUAL`, `S-MANH-MANUAL`).

## `cyclone_codes.yaml` and `model_profiles/`

`cyclone_codes.yaml` lists the Cyclone 3DR / ASPRS classification codes and
their names. A model profile (`model_profiles/flurseg_v1.yaml`,
`legacy_v1.yaml`; the SAM3 profiles are built from `classes.json`) maps model
class IDs to Cyclone codes and states which project modes it supports and which
LAS point states are used for never-classified and unclassified points. The
LAS sidecar `*.las.profile.json` records the profile so the DXF page knows how
to read the codes. See [cyclone_classes.md](cyclone_classes.md).

## `ortho.yaml`

Defaults of the true orthophoto (DXF page job **Build orthophoto**,
[ortho_plan.md](ortho_plan.md)). Lengths are in DXF-local metres.

| Key | Meaning |
|---|---|
| `pixel_size_outdoor`, `pixel_size_indoor` | Orthophoto pixel size (m): 0.02 outdoor, 0.01 indoor. |
| `max_side` | Longest allowed orthophoto side in pixels. |
| `grid_align_m` | The raster's west / north edge lies on a multiple of this many local metres (default 0.06; `0` = the cloud minimum), so the same point always falls on the same pixel whatever the cloud extent. |
| `indoor.*` | Indoor cut: `cut_below_ceiling`, `cut_fallback_above_floor`, `floor_margin`, `ceiling_codes`. |
| `dsm.*` | Height raster: `cell_outdoor`, `cell_indoor`, hole-fill limits, and indoor `surface_fill*` (closing floor gaps from the scanned-room footprint, `laplace` or `floor_plane` method). |
| `zbuffer.*` | Visibility test per camera: voxel sizes, `max_long_side`, relative and absolute tolerances, filter radius, `cache_mb`. |
| `blend.*` | Blending of the best views per cell: `top_k`, `candidates`, `consistency_threshold`, incidence limits (outdoor 60°, indoor 82°), `feather_px`, weights, nadir penalty, and the optional 2.5D `ray_check_*` (off). |
| `tile_size`, `jpeg_long_sides`, `jpeg_quality` | Output tiling and JPEG export sizes (default 8000 and 4096 px). |
| `affine_max_residual`, `max_model_cloud_distance` | Consistency checks between camera model and cloud. |

## `ortho_segment.yaml`

Semantic segmentation of a cached orthophoto (job **Segment**): `chunk_px` and
`chunk_overlap_px` tiling, `min_image_confidence`, `pointcloud_confidence`,
`high_threshold`, `low_threshold`, the Cyclone `code_groups` that are treated as
high and low priority per mode, and `fine_allowed_codes` / `fine_prompts` for
the indoor fine labels (toilet, sofa, stove, screens, ...). Ceiling fixtures
are not listed, because the indoor top view is cut below the ceiling.

## `ortho_plan.yaml`

Settings of the clean plan (job **Generate clean plan**,
[ortho_plan.md](ortho_plan.md)). Top-level blocks:

| Block | Purpose |
|---|---|
| `contours` | Outdoor DTM contours: `resolution`, `major_interval` (1 m), `minor_interval` (0.25 m), smoothing, `ground_codes`. |
| `labels` | Smart text labels: height factors, minimum area, shrink step. |
| `layers` | Style (colour, lineweight, linetype) of plan layers such as `S-TOPO-MAJR`, `S-TOPO-MINR`, `S-ANNO`, `S-ELEV`, `A-ANNO`, `A-FURN-DETL`, `A-EINB`, `A-AREA`, `A-OBEN`, `A-STAI-OBEN` (stair opening edge in the ceiling above for scans, dashed), `A-WALL-PATT` (`hatch_pattern`, `hatch_scale` set the fill). |
| `indoor_vertical`, `indoor_ceiling` | Vertical-surface evidence for wall faces and built-ins, and room boundaries from the ceiling. |
| `clean_plan` | General limits: `metric_scale` (default on: metric evidence gives true metres, else the storey height decides), `segment_source`, label minimum areas, building angle tolerance, line gaps, tree height, `nominal_storey_height`, the indoor height bands (`wall`, `section`, `sill`, `lintel`) as fractions of floor-to-ceiling height, and footprint settings. |
| `indoor_wall_directions` | Slanted walls: `min_axis_offset_deg` (5), `min_length_m`, `min_slant_m` (0.40 m deviation over the length), `corner_min_angle_deg` (15), `axis_thin_wall_faces` (off). |
| `indoor_unobserved_edges` | Completed wall pieces without point evidence at the edge of an unscanned area are dropped. |
| `indoor_furniture_faces` | Furniture is never a wall (`samcloud/ortho/vector/furniture_faces.py`): a desk, shelf or cabinet the classification called wall ends clearly below the ceiling. Per 10 cm stretch a fitted face is storey-high when at least `high_points` (3) structural points within `search_m` (0.10 m) lie above `max_top_fraction` (0.83 of the storey height, 2.0 m of 2.4 m). A face with at most `max_tall_share` (0.40) storey-high stretches (judged only when `min_judged_share` 0.5 of them carry points) is dropped, unless it is a parapet or half-height partition attached to the building: on the line of a storey-high face (`collinear_m` 0.10 m across, `collinear_gap_m` 3.0 m along, `parallel_deg` 5) or touching one with an end (`connect_m` 0.30 m). Optional: `front_of_wall_m` > 0 also makes an attached face furniture when a storey-high face runs parallel behind it within that distance over `front_of_wall_share` (0.5) of its length (a cabinet in front of a wall); default `0` (off), because on a test flat it dropped a bathroom face and a room boundary was lost after the opening refinement (6 -> 4 rooms). Its wall-evidence cells within `erase_depth_m` (0.30 m, along its own extent) whose structural points end below the furniture top no longer bound the rooms (never within `protect_m` 0.20 m of a kept face). Storey-high faces are never touched. `enabled: false` restores the previous plan. |
| `indoor_flucht_point_side` | **Off by default** (`enabled: false`): on a test flat's window front it lifts the face fit (within 20 cm 0.80 -> 0.83, fewer multi-layer faces), but the windows move with the wall to its room face while the glass stays in the deeper reveal, so the plan's window coverage drops (0.61 -> 0.35) and a room boundary was lost after the opening refinement. Exterior Flucht on the point side (`samcloud/ortho/vector/ceiling.py`): when the longest face of a joined exterior group has wall-class points (wall only, no door / window / column) over wall height along less than `min_wall_share` (0.5) of its length - a window front whose longest fit runs through frames, glass or the lintel soffit - the group line is fitted through its wall-backed faces (the piers at the reveals, the wall beside the windows) when they are at least `min_backed_length_m` (0.80 m) long, span `min_extent_share` (0.4) of the group, lie in one plane (`layer_tolerance_m` 0.06 m where they overlap) and run alongside the longest face over at most `max_parallel_overlap` (0.5) of it (more: they are its other face). The move is applied in the plan pass that uses the measured 3D openings (pass 1 and the opening refinement see the wall as before): the openings are placed on the faces as snapped before and then move with their wall; without refined openings nothing moves. They set its direction when they spread `fit_min_extent_m` (2.0 m) and stay within `max_angle_deg` (2) of the longest face, else only the offset. All other faces of the group join that line (never a second parallel wall). Groups whose longest face is wall-backed are unchanged. |
| `indoor_kitchen_fronts` | Kitchen fronts from the scan: `band_min_m`/`band_max_m`, the diagonal corner (`corner_*`: cut, angle, coverage, residual), the base recess (`recess*`) and the upper-cabinet trim (`upper_trim*`). |
| `indoor_kitchen_front_legs` | A kitchen leg the labels lost: `min_length_m`, `min_coverage`, `worktop_tolerance_m`, `min_label_share`, and the depth to the back (`min_depth_m`/`max_depth_m`). |
| `structure` | Per-room floor and ceiling (flat or one/two planes), wall heights, free-standing columns, beams and straight stairs (`column_*`, `beam_*`, `stair_*`, `ceiling_*`). `enabled: false` keeps storey heights and draws none of them. |
| `walls` (openings) | `lintel_band*` (two scanned planes above a door replace an assumed wall thickness), `lintel_corner_snap_m` (0.04 m) and `opening_flush_m` (0.005 m: pieces beside an opening are aligned unless both are measured). Off by default: `exterior_from_reveals`, `room_edge_vertical_evidence`, `room_edge_unscanned_pocket`. |
| `indoor_island`, `indoor_niche`, `indoor_upper_cabinets`, `indoor_room_names`, `indoor_kitchen_run`, `indoor_kitchen_bar_top` | Kitchen island, recessed niche, upper cabinets (layer `A-OBEN`), semantic room names (`hall_max_area_m2`, `hall_min_doors`: an unnamed room with the entrance door is a *Flur*; `small_hall_min_doors` 2 keeps a small enclosed cell between two doors), the kitchen run along the walls, and raised peninsula bar tops (`above_m` 0.08, `max_level_m` 1.30, `edge_share` 0.40, `inside_share` 0.25, `min_depth_m` 0.15, `max_depth_m` 0.90, `thickness_m` 0.04; lengths scaled by the project's units per metre). |
| `walls` | Double-line indoor walls: `double_line` (on by default; `false` gives the single measured face lines), thickness range `min_thickness_m`/`max_thickness_m`, `exterior_thickness_m` (used when no exterior wall pair is measured), `interior_thickness_m` (fallback without interior pairs), `unmeasured_thickness_m` (0.20 m when a storey has no thickness evidence at all), probe and run lengths, joint/jamb reach, `hatch` (solid poché on `A-WALL-PATT`), `bound_rooms` (rooms follow the inner wall faces), `room_edge_walls` (close the outline where a room edge borders unmeasured outside), `room_edge_flucht_m` (0.35 m: a hidden wall behind a curtain or unit aligns collinearly with measured walls of the same facade; `0` = off), `room_edge_opening_reach_m` (0.8 m: a room edge this close to a parallel door/window span invents no wall; 0 = off), `isolated_opening_ends` (on: a short pier between two openings on one wall line whose ends meet the jambs stays a wall), `glazed_partitions` (on, `glazed_partition_thickness_m` 0.10, `min_length_m` 2.0, `min_posts` 2, `max_pane_m` 3.2, `max_mid_share` 0.60, `end_reach_m` 0.40: a thin straight head rail / bulkhead with frame posts and floor on both sides becomes an interior wall closing glazed partition rooms), `keep_isolated_faces`. Short faces are dropped as object sides: `stub_min_length_m` (0.6 m: a shorter face needs a wall at both ends; 0 = off) with `stub_end_reach_m` (0.10 m: how close counts as touching; 0 = `joint_reach_m`), and `isolated_free_max_length_m` (2.5 m: a free-standing face with no wall at either end that is shorter is dropped; 0 = off) unless a ceiling room lies within `isolated_free_room_distance_m` (0.6 m). See [ortho_plan.md](ortho_plan.md#double-line-walls). |
| `indoor_door_rooms` | Rooms go from door to door (`door_rooms.py`): the interior floor is split only by wall bodies, window spans and door lines (through the wall centre, full door width, `door_overshoot_m` into the walls beside it); each side gets half of the door reveal, passages do not split, furniture never carves a room. Floor that no wall cell encloses (hall, strips, pockets behind furniture) joins the room it is open to (`floor_close_m`, `floor_grow_m`, `wall_reach_m`, `furniture_reach_m`, `pocket_close_m`, `pocket_open_share` 0.20: corner pockets outside measured rooms close only when at most 20 % of their outline borders unseen space); floor reached only through doors becomes a room of its own from `min_room_m2`. `support_*` keep rooms on measured ground, `gap_close_m` / `exterior_gap_max_m` close wall gaps, `merge_contact_m` merges rooms open to each other along that much boundary (never across a door that connects exactly those two rooms; the door of a third room touching their boundary does not keep them apart), `wall_face_reach_m` / `wall_pocket_max_m2` let a room reach the wall faces where furniture hid the floor (strips and corner pockets bounded by walls and one room), an opening of kind passage (or none) leaves the rooms on both sides one room, `support_step_m` straightens room edges that follow the measured ground. `passage_front_only` (on): a passage joins at most one room on each side, the room in front of its middle (a span running past a crossing partition no longer joins the room behind it), and the joined room keeps the passage floor (two rooms meeting only through the passage are no longer cut to the larger part). `clean_spikes` (on): vertices whose edges enclose less than 2 degrees (the wedge a door half-slab leaves) are removed from the room outlines when the area changes by at most 2 %. The `cabinet_*` keys under `walls` drop wall runs that are cabinet fronts or cabinet columns. |
| `walls` (wall closure) | `leaf_walls` (a wall run lying along the measured open leaf of a door is dropped: `leaf_run_distance_m` 0.20, `leaf_run_extra_m` 0.25), `close_walls` (room-edge steps up to `jog_merge_m` 0.25 are straightened onto the parallel neighbour; free wall ends facing each other across a step up to `close_step_max_m` 0.80, aligned within `close_step_align_m` 0.35, get a connecting wall; `free_end_reach_m` 0.12 decides what counts as touching). `extend_free_ends` (on since 2026-12-02): a free wall end continues along its line to the wall body it points at, at most `extend_free_end_max_m` 1.2 m away, when the gap is no doorway (no opening in it, measured free floor on at most `extend_free_end_max_floor` 0.20 of it, no camera of the walk within `extend_free_end_camera_m` 0.40): a partition seen only above a desk and behind a built-in unit reaches the wall it runs into. `stub_peel` (on since 2026-12-02): a wall piece at most `stub_peel_max_m` 1.0 m long, without an opening, whose faces show wall-class points over wall height on at most `stub_peel_max_wall_share` 0.10 of their length, is removed when one of its ends is free or a camera of the walk stood within `stub_peel_camera_m` 0.15 m of it; removing it can free its neighbour, so a chain of such pieces (the outline of clutter on a floor or a ceiling patch) goes piece by piece. Both sides of the piece must be scanned (`stub_peel_min_observed` 0.50 of 0.05-0.35 m strips): a piece facing unscanned space may be a real wall nobody looked at. `exterior_reveal_priority` (off, needs `exterior_from_reveals`): the window-reveal thickness replaces a pair-measured exterior thickness when at least `exterior_reveal_min_jambs` 4 jambs measured it; the room-side faces keep their position. |
| `walls` (flush lines) | Door- or passage-separated fragments share one body with `flush_line_offset_m` (0.20 m; a larger offset between chained fragments is kept as a step) and `flush_chain_gap_m` (1.50 m). A step is retained only when two independently measured face runs overlap for `step_proof_face_length_m` (0.30 m) and differ by `step_proof_offset_m` (0.06 m) or more. |
| `bim_scene.yaml` walls | Before IFC joins, collinear exterior fragments separated only by an interior T-junction are merged into one envelope wall. The existing `join.reach_m` bounds the repair; an opening span always prevents it. |
| `indoor_door_zone` | Built-ins never stand on a door: `margin_m` 0.10 (span and casing), `leaf_buffer_m` 0.12 (band around the measured open leaf), `max_overlap_share` 0.25; niches and upper cabinets outside the kitchen room are dropped. |

Furniture: `indoor_furniture_solids` controls point-measured stepped IFC furniture: `min_points` (24), height separation `min_level_delta_m` (0.15 m), minimum piece area `min_part_area_m2` (0.08 m²), `max_parts` (4) and `min_level_z_m` (0.20 m, lower levels count as floor noise). `kitchen_tall_min_top_m` (1.80) and `kitchen_tall_max_width_m` (1.00) in `config/bim_export.yaml` decide which instance becomes a tall kitchen unit. Kitchen U/L runs are exported from their measured legs, leaving their centre open. Tall kitchen rows (`kitchen_rows` in `config/bim_export.yaml`): a plan cell is tall when it holds points above `tall_min_m` (1.80) and points in the mid band (`mid_low_m` .. `mid_high_m`, a hanging upper cabinet leaves it free); connected tall cells within `kitchen_reach_m` of the kitchen run are split into straight front-face rows along the wall axes and modelled from the measured front face back to the wall behind it (`wall_reach_m` 0.90, never deeper than `max_depth_m`) and along the row to the next wall / kitchen leg (`along_reach_m`). An existing fridge keeps its own item and height and takes the row's depth; the rest of the row becomes a tall cabinet ("Hochschrank"), the unit next to the hob run an oven tower ("Backofen", `oven_tower` in `bim_furniture.yaml`). Kitchen inserts (sink, hob) lie inside their run and are square to it unless a rotation is measured: a diagonal unit measured in the scan carries its insert (`indoor_kitchen_fronts`). `appliance_on_chamfer` in `KitchenLayoutSettings` (default `false`) only concerns chamfers suggested by the label raster. Stepped furniture parts (sofa, bed ...) are re-tiled onto the exported footprint (`samcloud/bim/furniture_parts.py`): cells the scan did not see or an object covered take the level of the nearest measured cell, a small higher island that does not touch the footprint edge is an object lying on the item and takes the level around it, so the solids have no holes and no gaps.

`plan_furniture_tidy` (furniture tidy after the 3D reconstruction, `samcloud/ortho/vector/plan_furniture_tidy.py`; `enabled` on): besides one board per bar, kitchen units cut at the wall faces and desks under monitors it has evidence and placement rules, each with its own switch: `desk_merge_existing` (a desk built under monitors replaces a desk already standing there, same scan instance or `desk_merge_overlap` 0.5 of the smaller footprint shared, and keeps that desk's id, instead of a second desk over it), `drop_unsupported` (a free-standing item on `A-FURN` whose reconstruction found fewer than `unsupported_min_points` 30 scan points is dropped; kitchen units, sanitary blocks and items a rule added are not judged), `lone_appliances` (a fridge, oven, dishwasher or microwave farther than `appliance_kitchen_reach_m` 1.0 m from every kitchen unit becomes a generic cabinet "Möbel"; without points it is dropped), `furniture_wall_shift` (on: a piece reaching into a wall body moves out along the shortest free direction by at most `furniture_wall_max_shift_m` 0.20 m while keeping its size; deeper overlaps stay and are reported) and `table_prior_legs` (on: a standing table or desk with only a top measured gets prior legs down to the floor). All evidence rules are on (default).

`indoor_kitchen_front_depth.enabled` and `indoor_kitchen_open_bar.enabled` default to `false`: together they opt into front-point counter-depth clipping at the wall face and slab-plus-leg modelling for a bar segment with no low front-panel points. Both only change a counter whose measured front lies outside its drawn outline: front depth only for depths of `min_depth_m`..`max_depth_m` (0.60-0.66 m) and a reduction of at least `min_reduction_m`; open bar only where no front panel point lies below the slab and a full-height leg is measured. `indoor_kitchen_run_ends.enabled` (on since 2026-12-02): a kitchen base and the worktop / bar top on it continue past their drawn end to the last station (`station_m` 0.05 m) where front points of any class (an end panel is often labelled furniture) lie within `face_m` 0.04 m of a free long side over the front height (`min_points` 4 per station, a gap of `gap_m` 0.10 m ends the run), at most `max_m` 0.60 m, never into a wall body or another item; the side standing at a wall is not read (its points are the wall).

Sanitary facing (`plan_polish` keys `sanitary_facing`, `sanitary_back_gap_m` 0.35, `sanitary_tie_m` 0.03, `sanitary_snap_deg` 12): a WC or washbasin block always has its back on the nearest final wall face and its front towards the room (`samcloud/ortho/vector/sanitary_facing.py`, run on the final wall bodies). The footprint side nearest to a wall is the back (ties: current back, then the block's width edges), the block is turned square onto that face when within `sanitary_snap_deg` and the back is snapped flush (no gap, no overlap). `plan_model.json` carries `facing_deg` (direction the front looks) and `back_wall_id` per item; DXF block rotation and the IFC property set (`FacingDeg`, `BackWallId`) use the same values. An item farther than `sanitary_back_gap_m` from every wall is free standing and untouched.

| Block | Purpose |
|---|---|
| `plan_polish` | Final indoor plan polish: rooms from wall cells (`cell_rooms`, `room_split_max_m` widest passage that separates two spaces of one cell; 0 in the shipped config, so only doors split, `room_min_area_m2`), regular furniture outlines (`furniture_rect_iou`, `furniture_step_m`, `furniture_max_vertices`, `furniture_min_area_m2`, `furniture_shapes` true for L/U/round/rectilinear shape recognition and sofa backrest/armrest lines, `furniture_sliver_m` 0.15), object labels (`label_min_object_area_m2`, `label_min_height_m`), the wall-hugging kitchen run (`kitchen_depth_m`, `kitchen_wall_reach_m`, `kitchen_layout` true), and sanitary facing (`sanitary_facing`, `sanitary_back_gap_m` 0.35). Wall gaps beside openings and double walls: `wall_crack_m` (0.02 m: hairline gaps up to twice this beside a door/window span are closed before small cells are searched; 0 = off), `wall_crack_cell_max_m2` (12 m²: a cell that exists only after that closing counts as a room up to this area, so a bath or WC but not a whole flat), `barrier_bridge_m` (0.30 m: two door/window spans closer than this get the wall stub between them; 0 = off), and `wall_slot_m` / `wall_slot_min_m` (0.06 m / 0.30 m: slots up to twice `wall_slot_m` = 12 cm wide and at least 0.30 m long between two wall bodies close before wall cells are searched — one wall seen twice). See [ortho_plan.md](ortho_plan.md#plan-polish). |
| `outdoor_trunk`, `outdoor_hedges`, `outdoor_spots`, `outdoor_contour_labels`, `outdoor_roof` | Surveyor-style outdoor details: trunk diameters, hedges, spot heights, contour labels, and roof ridge/eave heights. |

### `photo_refine.yml` (photo-fit of the indoor plan)

Bounded analysis-by-synthesis (`samcloud/bim/photo_fit.py`), run once in the clean plan after the 3D-line snap and before the plan structure, on the shared model (DXF and `plan_model.json` / IFC stay consistent). The plan is rendered into the oriented photos with the realism measure of the AI review (depth agreement, direction-matched edges, silhouette against the SAM labels); every wall face gets a small offset along its normal (one seen face moves the wall rigidly, two seen faces may change the thickness), every door / window jamb an offset along its wall (along-wall shift and width of the opening). Room outlines, wall bodies, pieces and symbols follow through the same displacement field as the snap. Off by default; with `enabled: false` nothing is computed and nothing changes, not even the plan fingerprint (when on, a digest of the settings is part of it). `SAMCLOUD_PHOTO_FIT=0|1` overrides `enabled` for A/B runs; `SAMCLOUD_CONFIG_OVERLAY` section `photo_refine` works as for every file. Report: `reports/photo_fit.json` (per level: per element loss before / after on the fit views, hold-out loss, move, accepted / rejected reason; plus the applied per-element deltas). Never fatal; the overrides are discarded wholesale when an invariant of `samcloud/bim/invariants.py` newly fails, an opening loses its host, a room or wall body becomes invalid or a changed wall leaves the thickness bounds.

| Key | Default | Unit | Effect |
|---|---:|---|---|
| `enabled` | `false` | on/off | Run the photo-fit. |
| `max_shift_m` | `0.10` | m | Largest total move of an element per pass; evidence asking for more is rejected, not clamped. |
| `soft_shift_m` | `0.03` | m | Scale of the prior toward the cloud / plan position (`loss.prior * (move / soft_shift_m)^2`). |
| `min_views` | `3` | stations | Independent camera stations (cube faces of one panorama count once) that must see an element; fewer = unchanged. |
| `max_views` | `300` | views | Views selected for the fit (farthest-point selection of centre + direction; never down faces, up faces excluded). |
| `working_px` | `480` | px | Long side of the working rasters (shared visual cache size). |
| `max_iterations` | `5` | | Outer iterations (solve, apply, re-measure, accept / revert). |
| `max_seconds_per_level` | `120` | s | Hard time cap per level including photo loading; on timeout the best accepted state is kept. |
| `holdout_every` | `5` | | Every n-th camera station is never used for fitting; its loss before / after is reported as `holdout` (0 = no hold-out). |
| `loss.depth` / `loss.edges` / `loss.silhouette` / `loss.prior` | `1.0` / `1.0` / `0.5` / `0.2` | | Weights of the Huber depth term, the Huber edge term, the silhouette mismatch (1 - share of the element's pixels labelled with its class) and the prior. |
| `depth_scale_m` / `edge_scale_px` | `0.02` / `2.0` | m / px | Residual scales of the Huber terms. |
| `min_gain` | `0.05` | share | A step is kept only when the measured loss of the element (fit views) drops by at least this share. |
| `min_shift_m` | `0.005` | m | Smaller moves are not applied. |
| `min_thickness_m` / `max_thickness_m` | `0.06` / `0.60` | m | Thickness bounds of a wall whose two faces were fitted. |
| `thickness_tolerance_m` | `0.01` | m | Both faces moving within this of each other move the wall rigidly. |
| `standard_thickness` | `true` | on/off | With `bim_scene.yaml` `walls.standard_thickness` on, a thickness change must land on a standard (`interior_m` / `exterior_m` within `tolerance_m`), else the wall only moves rigidly. |
| `fit_openings` / `min_opening_width_m` | `true` / `0.40` | on/off / m | Fit door / window jambs; an opening never becomes narrower than this. |
| `opening_guard` / `opening_guard_tolerance` | `true` / `0.0` | on/off / share | Window coverage protects the windows: the clean plan measures the share of window-class cells of the top-view class raster within 2 cm of a window opening before and after the fit. A fit that lowers it by more than the tolerance is retried without the jamb moves and without moving the walls that host a window, and dropped completely (status `opening_guard`) when that still lowers it. Report: `opening_guard` (before / after / action). |
| `exclude_labels` | `[window]` | SAM classes | Pixels of these classes never give depth (glass). |
| `mirror_masks` | `true` | on/off | `processing_cache/dense/sam_mirror` masks: no depth and no edges (reflections). |
| `mask_dilate_px` | `2` | px | Dilation of the glass / mirror masks. |
| `cube_border_frac` | `0.03` | share | Border band of 360 cube faces without depth, edges or labels (seams). |
| `station_merge_m` | `0.10` | m | Cameras closer than this are one station. |
| `min_depth_rows` / `min_edge_rows` | `8` / `4` | | Depth pixels / matched edge samples an element needs in one view for that view to count. |

### `plane_shell.yml` (room-level plane shell)

Room-level plane shell (`samcloud/bim/plane_shell.py`), run in two steps of the indoor clean plan: the wall part right after the structure analysis, on the SHARED plan before the DXF result and `plan_model.json` are written; the height part on the finished `plan_model.json`. Per room it solves one floor height, one ceiling height (a single sloped ceiling plane only when strongly supported, otherwise flat; two-plane ceilings and measured slopes are kept) and the faces of every wall next to the room; per wall a thickness from its two measured faces, snapped to the standard lists of `bim_scene.yaml` `walls.standard_thickness` (the thickness only ever becomes a standard value). Evidence: the classified floor / ceiling / wall points of the structure analysis (furniture, window, door and mirror classes are never used; robust mode + median of the inliers), `wall_floor` / `wall_ceiling` lines of `lines3d/lines3d.npz` (column `kind`; files without it fall back to the line's class pair wall + floor / wall + ceiling) - strong for heights and for a wall face hidden behind furniture - and optional point normals. A floor / ceiling / wall plane that lies in observed free space (depth evidence, `plan_use.py`) is rejected. Points and lines that disagree leave the whole room unchanged; a height moves at most `heights.max_change_m` unless points and lines agree with high evidence.

Result: the optional `plane_shell` block of `plan_model.json` (metres above the level floor, metric plan coordinates; per room `floor_m`, `ceiling_m`, `ceiling_plane`, the values before, per wall face offsets, thickness, evidence counts, confidence, status and reasons). The solved room floor / ceiling (source `plane_shell`) and the heights of the walls that reach the ceiling are written into the plan rooms / walls, so the indoor checks, the IFC ceilings and walls (`structure_scene.py` / `scene_builder.py`) and the IFC space heights (`spaces.py` reads the space property `FloorElevation`: height = ceiling - shell floor) agree. Wall faces / thickness move the shared plan with the same machinery as `cad_snap` and the photo-fit (wall runs, displacement field, topology checks): room outlines, wall bodies, pieces, openings and symbols follow the moved face, so the DXF and the IFC (built from the same `plan_model.json`) stay identical and no gap opens between a room and its wall; a run whose move breaks the topology stays in place, a move that newly breaks an invariant discards all wall moves. The IFC scene builder has no plane-shell wall code (its standard-thickness snap is unchanged). Off by default; with `enabled: false` nothing is computed, `plan_model.json` has no block and DXF / plan model / IFC are byte-identical; the plan fingerprint only changes when it is on (digest of settings, code and the lines3d file). `SAMCLOUD_PLANE_SHELL=0|1` overrides `enabled`; `SAMCLOUD_CONFIG_OVERLAY` section `plane_shell` works as for every file. Never fatal: on any error the plan keeps its values.

| Key | Default | Unit | Effect |
|---|---:|---|---|
| `enabled` | `false` | on/off | Run the plane shell. |
| `heights.room_erode_m` | `0.15` | m | Floor / ceiling points only this far inside the room outline. |
| `heights.search_m` / `heights.inlier_m` | `0.30` / `0.02` | m | Evidence within this of the current height / inlier band around the mode. |
| `heights.min_points` | `150` | point-eq. | Evidence (points + line weight) a height needs. |
| `heights.max_change_m` | `0.10` | m | Largest height change; more is rejected, not clamped ... |
| `heights.high_evidence_points` / `heights.high_evidence_max_change_m` | `20000` / `0.25` | point-eq. / m | ... unless points and lines agree with at least this much evidence. |
| `heights.consistency_m` / `heights.max_noise_m` | `0.04` / `0.04` | m | Points vs lines disagreement / inlier spread above this rejects the room. |
| `heights.min_clear_m` | `1.80` | m | Smallest clear height. |
| `slope.allowed` / `slope.min_deg` / `slope.min_rise_m` / `slope.min_gain` / `slope.min_points` | `true` / `2.0` / `0.10` / `0.25` / `800` | | A single sloped plane only with this slope, rise across the room, extra explained share of the ceiling points and point count. |
| `lines.enabled` / `lines.weight_per_m` | `true` / `300` | on/off / point-eq. per m | Use junction lines and their weight. |
| `lines.max_tilt` / `lines.boundary_m` / `lines.angle_deg` / `lines.min_length_m` / `lines.min_views` | `0.05` / `0.40` / `5.0` / `0.30` / `3` | | Horizontal lines only, near the room outline, parallel to a wall, long enough, seen by enough views. |
| `walls.enabled` / `walls.band_m` / `walls.inlier_m` | `true` / `0.12` / `0.02` | on/off / m / m | Measure wall faces within this band of the plan face. |
| `walls.min_points` / `walls.min_coverage` | `120` / `0.30` | points / share | Points and share of 0.25 m stations along the wall (with >= 3 points) a face needs. |
| `walls.max_shift_m` | `0.10` | m | Largest face move; more rejects the wall. |
| `walls.end_margin_m` / `walls.z_margin_m` | `0.10` / `0.10` | m | Ignore points near the wall ends / floor and ceiling. |
| `walls.standard_thickness` / `walls.thickness_tolerance_m` | `true` / `null` | on/off / m | Snap the measured thickness to a standard (`null` = `bim_scene.yaml` tolerance); otherwise the plan thickness stays. |
| `free_space.max_share` / `free_space.band_m` | `0.80` / `0.04` | share / m | A plane band seen empty above this share is rejected. |
| `normals.max_deg` | `25.0` | deg | With point normals: walls horizontal, floors / ceilings vertical within this. |
| `min_confidence` | `0.5` | 0..1 | Smallest confidence (evidence / (evidence + min points)). |

## Drone outdoor (`config/drone_outdoor.yaml`)

Outdoor processing settings. Lengths are metres unless stated otherwise.

| Key | Default | Unit | Effect |
|---|---:|---|---|
| `terrain.holes.enabled` | `true` | on/off | Enables closing and classification of final terrain-surface holes. |
| `terrain.holes.small_area_m2` | `4.0` | m2 | Always closes holes up to this area. |
| `terrain.holes.max_close_area_m2` | `400.0` | m2 | Leaves larger unexplained holes open. |
| `terrain.holes.tall_m` | `2.0` | m | Height above the rim at which a point counts as tall. |
| `terrain.holes.building_share` | `0.4` | share | Tall building-point share that keeps a hole open. |
| `terrain.holes.structure_min_area_m2` | `10.0` | m2 | Minimum area of a possible unmodelled structure. |
| `terrain.holes.structure_min_tall_share` | `0.5` | share | Required tall non-building, non-vehicle and non-vegetation point share for a structure candidate. |
| `terrain.holes.structure_min_density` | `20.0` | points/m2 | Required density of qualifying tall points for a structure candidate. |
| `terrain.holes.steiner_spacing_m` | `1.0` | m | Spacing of interior patch vertices used when closing a hole. |
| `buildings.roof.ridge_weld_m` | `0.15` | m | Joins ridge, hip and valley ends with this maximum plane-height mismatch; `0` disables welding. |
| `buildings.footprint.method` | `facade_arrangement` | facade_arrangement / facades | Wall outline on the measured facade traces (line arrangement + graph cut). Each building is also built with the previous method (`facades`: facade-plane intersections / roof outline) and the arrangement model is kept only when its walls fit the facade points clearly better (facade_fit rule, +0.05), its roof p90 is at most 0.10 m worse, it is plausible (area / width of `buildings.plausibility`) and it does not turn a closed building into one "open below" (canopy). A/B on three test projects: weighted facade fit 0.707 -> 0.866, 0.588 -> 0.708, 0.477 -> 0.668. Costs one more reconstruction per building. `facades`: previous method only. |
| `buildings.facade_inset.enabled` | `true` | on/off | Moves every wall with a measured facade onto that facade; the roof keeps its DSM outline and the band in between becomes a roof overhang slab (fascia + soffit, roof role). Off: walls stand on the roof outline. |
| `buildings.facade_inset.min_inset_m` | `0.05` | m | Smaller facade offsets keep the wall on the roof outline. |
| `buildings.facade_inset.max_inset_m` | `0.8` | m | Facade searched at most this far behind the roof outline (larger projections are canopies, see `buildings.canopies`). |
| `buildings.facade_inset.max_outset_m` | `0.5` | m | Facade searched at most this far in front of the roof outline; there the roof plane is extended to the wall. |
| `buildings.facade_inset.eave_clearance_m` | `0.3` | m | Facade points end this far below the roof edge (fascia, gutter, eaves are not facade). |
| `buildings.facade_inset.min_height_above_ground_m` | `0.5` | m | Facade points start this far above the terrain (plinth, vegetation, vehicles). |
| `buildings.facade_inset.max_normal_z` | `0.3` | ratio | Facade points need a nearly horizontal normal (abs z component below this). |
| `buildings.facade_inset.normal_tolerance_deg` | `25` | deg | Facade point normals within this angle of the outline edge normal vote for that edge. |
| `buildings.facade_inset.corner_margin_m` | `0.3` | m | Points this close to an edge end belong to the neighbouring facade and are ignored. |
| `buildings.facade_inset.min_edge_m` | `1.0` | m | Shorter outline edges keep their position. |
| `buildings.facade_inset.bin_m` | `0.02` | m | Offset histogram bin of the facade layer search. |
| `buildings.facade_inset.layer_tolerance_m` | `0.08` | m | Points within this of the dominant offset line form the facade layer (window reveals and attachments are other layers). |
| `buildings.facade_inset.min_points_per_m` | `15` | points/m | Facade-layer points per metre of covered edge length. |
| `buildings.facade_inset.min_coverage` | `0.3` | share | Share of the edge length (0.5 m bins) the facade layer must cover. |
| `buildings.facade_inset.min_wall_height_m` | `1.0` | m | Vertical extent (p5..p95) the facade layer must have. |
| `buildings.facade_inset.rotation_gain` | `1.25` | ratio | A turned facade line is used only when it holds this many times the facade-layer points of the line parallel to the outline edge (otherwise two layers are mixed). |
| `buildings.facade_inset.max_rotation_deg` | `10` | deg | The fitted facade line may turn this much against the outline edge (edges stay straight); a steeper fit (two facades mixed) keeps the edge direction. |
| `buildings.facade_inset.soffit_thickness_m` | `0.2` | m | Thickness of the roof overhang slab (assumed). |
| `buildings.facade_inset.min_area_ratio` | `0.6` | share | Facade polygon / roof outline area below this is rejected. Edges whose shift would make the outline invalid are dropped one by one (strongest evidence kept). |
| `buildings.facade_inset.fold_short_edges` | `true` | on/off | A short unmeasured roof-outline jog (shorter than `min_edge_m`, typically the raster staircase at a corner) may fold over when its long neighbour moves onto the measured facade, as long as the facade polygon stays simple and the overhang band stays covered; off: such a fold drops the facade edge (or the whole inset). |
| `buildings.roof_slabs.enabled` | `true` | on/off | IFC: one `IfcSlab` (ROOF, "Dachflaeche", GUID/Tag `<building>-roof-face-<n>`) per planar roof face, aggregated under the `IfcRoof` container (GUID `<building>-roof` unchanged); off: one `IfcRoof` with a single body. DXF roof edges come from the same faces. |
| `buildings.green_roof.enabled` | `true` | on/off | Green roofs count as roof (`samcloud/buildings/green_roof.py`, `docs/green_roof.md`): flat low / medium vegetation points on the roof (at least `min_above_ground_m` above the terrain, within `roof_band_m` of the measured roof points, inside the outline plus `buffer_m`) are roof points for the reconstruction, `outdoor.roof_holes` and the terrain step (no lawn / TIN); the building gets `evidence["green_roof"]` and green roof faces `green` in `params.roof_slabs`. Off: as before. `reconstruct` (default `false`): also feed the green-roof points into the reconstruction (outline extension, roof planes) -- measured on a test project it bent facades (facade_straight 1.0 -> 0.57, windows 368 -> 215), so the reconstruction keeps the measured roof points and the green roof is found, marked and counted on top. Further keys: `buffer_m`, `min_above_ground_m`, `cell_m`, `max_cell_spread_m`, `roof_band_m`, `slab_share`. |
| `buildings.eaves.enabled` | `true` | on/off | (on since 2026-12-06) Roof edge / fascia at the measured wall top (`samcloud/buildings/eaves.py`, needs `facade_inset`): where vertical facade points on the facade line reach clearly above a horizontal roof edge (parapet, upstand) and the DSM confirms it, the roof is raised in a band (overhang strip + measured parapet width) to the wall top; where the wall ends clearly deeper under an overhang than `soffit_thickness_m`, the overhang soffit moves down to the wall top (deep fascia). Off: the roof edge follows the fitted plane. |
| `buildings.eaves.parapet_mode` | `element` | element / raise | `element`: a parapet is its own `IfcWall` (PARAPET) on the roof edge; `raise`: the roof mesh is raised in the band (previous behaviour, described above). |
| `buildings.eaves.parapet_majority` / `parapet_hysteresis` / `default_parapet_width_m` | `0.5` / `0.5` / `0.25` | share / share / m | Parapets along at least this share of the flat edge length: edges without evidence get one too; edges measured at least `parapet_hysteresis` of `min_raise_m` above the roof count; thickness where the DSM gives none. |
| `buildings.eaves.line_tolerance_m` | `0.12` | m | Facade points this close to the facade line (either side) carry the wall top; vertical roof-class points count too (parapet faces are often labelled roof). |
| `buildings.eaves.normal_tolerance_deg` / `max_normal_z` | `25` / `0.3` | deg / ratio | Wall-top points face out of the facade within this angle and are vertical (abs normal z below the ratio). |
| `buildings.eaves.corner_margin_m` / `min_edge_m` | `0.3` / `2.0` | m | Points this close to the edge ends are ignored; shorter facade edges keep the plane height. |
| `buildings.eaves.bin_m` / `min_bin_points` / `top_rank` | `0.5` / `8` / `5` | m / points / points | Wall-top bins along the edge; a bin needs this many points; its top is the highest point with `top_rank - 1` further points within 15 cm below (single outliers ignored). |
| `buildings.eaves.min_bin_share` | `0.4` | share | Share of the edge bins that must carry facade points. |
| `buildings.eaves.flat_tolerance_m` / `min_flat_share` | `0.15` / `0.5` | m / share | Bin tops this close to the eave level form a straight horizontal top, which must hold this share of the bins. |
| `buildings.eaves.max_roof_range_m` | `0.3` | m | The model roof along the edge varies at most this much (an eave, not a verge / gable end). |
| `buildings.eaves.min_raise_m` / `max_raise_m` | `0.15` / `1.5` | m | Smaller wall-top differences keep the plane height; larger ones are another storey or an attached wall. |
| `buildings.eaves.max_fascia_m` | `0.8` | m | A wall top at most this far below the roof edge lowers the overhang soffit (deep fascia). |
| `buildings.eaves.parapet_width_m` / `min_parapet_width_m` | `0.6` / `0.1` | m | The raised band reaches behind the facade line as far as the DSM stays within `flat_tolerance_m` of the wall top, at most / at least this far. |
| `buildings.eaves.dsm_support_m` | `0.25` | m | The DSM over the overhang strip and the first 10 cm behind the facade must reach the raised top within this (else no raise). |
| `buildings.beams.enabled` | `true` | on/off | Detects roof beams and emits separate IFC beams and DXF rectangles. |
| `buildings.beams.min_height_m` | `0.25` | m | Minimum height of a beam above the roof below it. |
| `buildings.beams.max_height_m` | `1.5` | m | Maximum beam height; taller features remain roof steps or superstructures. |
| `buildings.beams.max_width_m` | `0.8` | m | Maximum beam width; wider strips count as roof. |
| `buildings.beams.min_width_m` | `0.1` | m | Smallest measured strip eligible as a beam. |
| `buildings.beams.min_length_m` | `2.0` | m | Minimum straight DSM run before beam joining. |
| `buildings.beams.min_beam_length_m` | `3.0` | m | Minimum final beam length after joining collinear runs. |
| `buildings.beams.merge_gap_m` | `4.0` | m | Largest unmeasured-roof gap across which equal collinear runs are joined. |
| `buildings.beams.min_aspect` | `3.0` | ratio | Minimum beam length-to-width ratio. |
| `buildings.beams.opening_m` | `1.5` | m | Opening width that is wider than any beam and exposes roof below. |
| `buildings.beams.edge_clearance_m` | `0.5` | m | Roof-outline strip protected from being classified as a beam. |
| `buildings.beams.parapet_share` | `0.7` | share | Outline-strip coverage that keeps a feature as parapet/roof. |
| `buildings.beams.max_top_spread_m` | `0.25` | m | Maximum p90-p10 residual spread along a beam top. |
| `buildings.beams.min_roof_height_m` | `1.5` | m | Minimum terrain-relative height of the roof beneath a beam. |
| `buildings.canopies.enabled` | `true` | on/off | Detects facade-adjacent canopy slabs. |
| `buildings.canopies.max_projection_m` | `6.0` | m | Search distance outside the roof footprint. |
| `buildings.canopies.min_clearance_m` | `2.0` | m | Minimum canopy-top height above terrain. |
| `buildings.canopies.max_height_m` | `6.5` | m | Maximum canopy-top height above terrain. |
| `buildings.canopies.min_area_m2` | `2.0` | m2 | Smallest canopy region considered. |
| `buildings.canopies.min_touch_m` | `1.0` | m | Minimum length over which a canopy must touch its building. |
| `buildings.canopies.min_depth_m` | `0.6` | m | Minimum projection depth beyond the facade. |
| `buildings.canopies.min_roof_share` | `0.5` | share | Required building, roof or steel class share at the canopy top. |
| `buildings.canopies.max_plane_rmse_m` | `0.15` | m | Largest planar-fit residual for a canopy top. |
| `buildings.canopies.max_slope_deg` | `25.0` | deg | Largest canopy-top slope. |
| `buildings.canopies.max_wall_share` | `0.3` | share | Free-edge wall-point share above which the feature remains an annex candidate. |
| `buildings.canopies.min_ground_share` | `0.25` | share | Required visible-ground share below the canopy unless supports prove free space. |
| `buildings.canopies.thickness_m` | `0.2` | m | Assumed canopy slab thickness written as assumed IFC data. |
| `buildings.canopies.column_max_size_m` | `0.8` | m | Largest footprint of a compact canopy-support cluster. |
| `buildings.canopies.column_min_height_share` | `0.5` | share | Required support-cluster height share of the clear height. |
| `buildings.canopies.min_column_points` | `15` | points | Minimum points in a support cluster. |
| `openings.method` | `grid` | enum | Uses the facade-grid detector; `plane` keeps the earlier component detector. |
| `openings.context_radius_m` | `1.0` | m | Includes nearby whole-cloud door/window points as building evidence. |
| `openings.grid_m` | `0.1` | m | Facade-grid cell size. |
| `openings.hole_evidence` | `true` | on/off | Lets seeded openings grow into adjacent well-measured facade holes. |
| `openings.min_window_points` | `12` | points | Minimum door/window-class evidence for an opening candidate. |
| `openings.pier_min_m` | `0.2` | m | Wall-column width that splits a window band. |
| `openings.align_tolerance_m` | `0.15` | m | Sill and head difference within which facade window rows align. |
| `openings.mullion_min_m` | `0.1` | m | Minimum narrow wall-column width that may split a window band. |
| `openings.mullion_share` | `0.8` | share | Required wall-point fill of a narrow mullion column. |
| `openings.min_piece_m` | `0.4` | m | Minimum retained window width on both sides of a mullion or line split. |
| `openings.line_snap` | `true` | on/off | Snaps opening edges to measured 3D facade lines. |
| `openings.line_snap_m` | `0.15` | m | Largest opening-edge movement onto a measured line. |
| `openings.line_max_depth_m` | `0.35` | m | Maximum endpoint distance from the facade plane for a line to count. |
| `openings.line_min_overlap` | `0.5` | share | Required line coverage of the opening height or width when snapping. |
| `openings.mullion_line_overlap` | `0.6` | share | Required vertical-line coverage for splitting a window band as a mullion. |
| `openings.regularize` | `true` | on/off | repeated window sizes snap to one size, rows share sill and lintel, stacked windows share their edges, doors stand on the DTM (`row_tolerance_m`, `column_tolerance_m` 0.15 m, `size_tolerance_m` 0.12 m). Measured by the check `outdoor.facade_window_regularity`. See [facade_ortho.md](facade_ortho.md). |
| `facade_ortho.enabled` | `true` | on/off | rectified facade orthophotos (2 cm/px, depth-checked, blended, privacy-blurred) in `products/environment/facades/<building>_facade-<n>.png` + `.json` + `index.html`. See [facade_ortho.md](facade_ortho.md). |
| `vegetation.trunk_fallback` | `allometric` | allometric/default | trunk diameter without a circle fit and without an estimate from the trunk points: crown / `crown_per_trunk` (22), 0.08–1 m, source ASSUMED (`default` = `default_trunk_diameter_m`). See [outdoor_attributes.md](outdoor_attributes.md). |
| `vegetation.trunk.multi_band` | `enabled` true | `band_m` [0.3, 2.5], `slice_m` 0.3, `min_slice_points` 12, `min_slices` 3, `max_spread` 0.25 | Trunk diameter from RANSAC circle fits on several height slices (median of the slices within `max_spread` of the median; at least `min_slices`); tried before the single-band fit, so a branch stub or one noisy slice cannot decide (`samcloud/environment/vegetation.py: trunk_diameter_bands`). The tree evidence notes `trunk_fit: bands`, `trunk_bands`, `trunk_band_spread`. |
| `vegetation.shrub_raised_m` | `[0.5, 3.0]` | m above the ground model | low vegetation in this band is a shrub / hedge volume (dome-shaped vegetation element). `vegetation.shrub_lower_terrain` (default `false`) also lowers the ground model under these points: measured on a test project it helps `outdoor.vegetation_in_tin` only little (0.914 -> 0.93) but costs facades / windows of a building with a planted courtyard and QA rule 18, so it is opt-in. With the photo vote cache independent of the facade bottom, one measured building keeps its windows with it on (window F1 0.76 against the reference, 0 windows over several storeys), but QA rule 18 still fails (29 of 764 pavement-edge samples > 1 cm), so it stays opt-in. See [outdoor_attributes.md](outdoor_attributes.md). |
| `facade_ortho.pixel_m` / `max_image_px` | `0.02` / `4096` | m / px | Facade ortho cell and the longest image side (long facades get a coarser cell). |
| `facade_ortho.max_views` / `max_view_angle_deg` / `min_visible_share` / `min_pixels_per_m` / `occlusion_m` | `6` / `70` / `0.3` / `20` / `0.4` | - | Photo choice per facade (like `openings.photo`). |
| `facade_ortho.sharpness` / `feather_px` | `4.0` / `12` | - / px | Blend: weight `(score / best)^sharpness` (score = cos(view angle)^2 x resolution), faded at photo footprint edges. |
| `facade_ortho.privacy` | `true` | on/off | Persons / screens / licence plates pixelated with the privacy masks; photos without a valid mask are left out (fail-closed). |
| `facade_ortho.windows.*` | `enabled: true`, `sam: true`, `cpu_fallback: true`, `replace: more_regular` | - | Windows / doors on the facade orthos: SAM3 when a GPU is usable (`min_gpu_gb` 6), else the classic CPU detector; the result joins the photo evidence of `openings.photo`. |
| `facade_ortho.windows.rule_*`, `storey_margin_m`, `stack_gap_m`, `min_spacing_m`, `single_*`, `trust_regularity` | `0.2` / `6.0` / `0.3` / `0.15` / `0.05` / `0.4`, `3` / `0.9` | m / share / count | architectural window rules for every facade (`window_rules`): smaller than 0.2 x 0.2 m dropped, wider than 6 m only as a curtain wall, a window higher than the storey height minus 0.3 m split at the storey levels (one window per storey), stacked sashes of a bay (gap <= 0.15 m) inside one storey merged, bands of n typical widths split, rows / columns / sizes snapped, >= 0.05 m between neighbours (band mullions of 7-9 cm), a lone window off the pattern dropped unless seen in >= 3 photos. SAM3 ortho windows of a facade at least `trust_regularity` regular need no point evidence, no second photo and no sill minimum (glass gives no points). Checks `outdoor.window_size_plausible`, `window_row_alignment`, `window_overlap`. |
| `buildings.canopies.open_parts` | `true` | on/off | a building, or a part of it, open underneath (wall points do not reach down to the terrain, ground seen below the roof) becomes a canopy (IfcSlab ROOF "Vordach", DXF `S-BLDG-CANP`, IfcColumn only where columns are measured) instead of a box to the ground; a free-standing one stays a slab from its measured underside. |
| `buildings.roof_form.*` (`enabled`, `voxel_m`, `fill_max_m`, `min_confidence`, `axis_snap_deg`, `symmetry_deg`, `fit_tolerance_m`) | `true` / `0.1` / `0.6` / `0.6` / `5` / `5` / `0.02` | on/off, m, share, degrees, m | a Poisson mesh of each building's points (CPU, open3d; holes up to about 1.2 m closed, nothing farther than 0.6 m from a point, Taubin-smoothed, quadric-decimated) is segmented into planar faces (region growing on the face normals) and classified: flat (levels, parapet height / thickness, attic storey / setback), barrel (cylinder: radius, axis), mono-pitch, gable, hip, mansard (pitch, ridge direction, eaves / ridge height, one record per roof part), dormers (shed / gable: width, height), with a confidence. A pitched or barrel form from `min_confidence` drives the roof: idealised planes (each part's faces exactly opposite / square, snapped to the building axis within `axis_snap_deg`, one pitch per part where both sides measure it - each rule only where it costs at most 1 cm RMSE) are built with the same roof builder as before (DSM partition + LoD2 extrusion, so DXF = IFC), and kept only when roof RMSE / p90 against the points are at most `fit_tolerance_m` worse (or the DSM planes gave no valid LoD2 roof). Flat roofs keep their measured levels. Dormer roof faces are own IfcSlab ROOF "Gaube". Check `outdoor.roof_form_fit` (BIM roof vs. mesh roof, p90 <= 0.2 m). See [roof_forms.md](roof_forms.md). |
| `buildings.outline_clean.square_roof_outline` | `true` | on/off | The rectangle guard compares three variants - squared roof outline, the facade rectangle inside the measured roof outline (this switch off) and the measured outline; the inner variant wins when its facade lies clearly better on its points (+1 %) at the same roof fit. |
| `markings.ortho.enabled` | `true` | on/off | road markings from the colour ortho (white, yellow, blue and red paint on the `kinds` pavement (`road`, `sidewalk`, `path`, `parking`), flat within `max_height_m` 0.08 m), vectorised to lines / rectangles, snapped parallel / perpendicular to the road (`parallel_snap_deg` 8), built 7 mm above the TIN like the class-82 markings (DXF `S-MARK`, IFC annotation). |
| `stairs.enabled` / `min_risers` | `true` / `3` | on/off / count | outdoor stairs (IFC `IfcStair` + flights, DXF `S-STAIR`), only with evidence: at least `min_risers` consecutive risers of `riser_m` (0.12-0.20 m) and treads of `tread_m` (0.25-0.40 m), risers agreeing within `riser_std_m` (0.025 m), flat treads, width >= `min_width_m` (0.6 m), >= `min_points` (60) points; ramps, single curb edges and noise give none. Candidates: class `stair_class` (108) clusters and stepped terrain (`stairs.terrain.*`). See [outdoor_stairs.md](outdoor_stairs.md). |
| `terrain.wall_foot_settle.enabled` | `true` | on/off | TIN vertices in the 0.5 m band at a building footprint standing more than `spike_m` (0.3 m) above even the 90th percentile of the ground 0.5-3 m away are lowered to its median before the walls take their bottoms from the TIN. |
| `openings.measure_reveal` | `false` | on/off | Reveal (Leibung) depth of each opening from its window/door-class points behind the facade plane instead of the assumed wall thickness (`reveal_depth` origin MEASURED). |
| `openings.reveal_min_points` | `20` | points | Minimum window/door points in the inner 60 % of the opening for a measured reveal. |
| `openings.reveal_min_m` / `openings.reveal_max_m` | `0.03` / `0.5` | m | Plausible measured reveal range; outside it the assumed thickness stays. |
| `openings.photo.enabled` | `true` | on/off | Windows / doors labelled by SAM3 ("window", "door", "garage door") on rectified original facade photos (`samcloud/buildings/facade_photos.py`): the best photos per facade are rectified onto the facade plane (occlusion from the COLMAP depth maps), the labels of all photos are fused per facade cell and merged with the point grid: a photo opening over grid openings takes the photo extent and splits only at measured wall piers / mullions (continuous bands stay one ribbon); a photo-only opening needs window/door points, a hole or an unmeasured wall part (never on a measured blank wall); grid openings on facade parts the photos clearly saw as blank wall are dropped (`veto`). SAM3 is loaded once per run and released afterwards; labels are cached in `processing_cache/facade_photos`. The rectified images stay local (never written, never sent to a model). Off: point-grid openings only. |
| `openings.photo.conf` | `0.4` | score | SAM3 mask confidence. |
| `openings.photo.pixel_m` / `max_image_px` | `0.04` / `1400` | m / px | Rectified facade cell; long facades use a coarser cell so the longest image side stays below `max_image_px`. |
| `openings.photo.min_facade_m` / `min_facade_height_m` | `2.0` / `1.5` | m | Shorter or lower facade surfaces (fascia, parapet faces) are not photographed. |
| `openings.photo.max_views` | `4` | photos | Best photos per facade (score: unoccluded share x cosine of the view angle x resolution). |
| `openings.photo.max_view_angle_deg` / `min_visible_share` / `min_pixels_per_m` | `65` / `0.5` / `25` | deg / share / px per m | A photo must face the facade within this angle, see this share of it unoccluded and resolve it this finely. |
| `openings.photo.occlusion_m` | `0.4` | m | A depth-map surface this much in front of the facade occludes it (trees, cars, other buildings). |
| `openings.photo.min_vote_share` / `min_photo_views` | `0.5` / `2` | share / photos | A facade cell is window / door when this share of the photos seeing it say so; an opening needs this many agreeing photos (then it also passes `min_views`). |
| `openings.photo.min_width_m` / `min_height_m` / `min_fill` | `0.4` / `0.4` / `0.5` | m / m / share | Smaller labelled regions, or regions filling less of their rectangle, are noise. |
| `openings.photo.max_area_m2` / `max_aspect` | `25` / `12` | m2 / ratio | Photo-confirmed openings may be this large (shop fronts, hall doors) and this elongated (continuous window bands). |
| `openings.photo.evidence_window_points` / `evidence_hole_ratio` / `blank_min_density` | `3` / `0.6` / `100` | points / share / points per m2 | A photo-only opening needs this many window/door points inside, or a hole (wall-point density inside below this share of the density around), or an unmeasured wall part (fewer wall points per m2); only a measured blank wall rejects it. |
| `openings.photo.veto` / `veto_seen_share` / `veto_max_vote_share` | `true` / `0.8` / `0.05` | on/off / share / share | Grid openings whose rectangle was seen by `min_photo_views` photos on this share with at most this labelled share are dropped (blank wall in the photos). |
| `openings.photo.align_columns` | `true` | on/off | Left / right edges of stacked openings on one facade closer than `align_tolerance_m` are aligned (window columns). |
| `openings.photo.min_gpu_gb` | `6.0` | GB | Free GPU memory needed to load SAM3; with less the run keeps the point-grid openings (reported as `facade_photos.labeler_failed`). |
| `pavement.edge_clean.enabled` | `true` | on/off | Enables conservative classified-boundary cleanup before later fitting. |
| `pavement.edge_clean.sliver_area_m2` | `0.25` | m2 | Removes detached or protruding boundary artefacts up to this area. |
| `pavement.edge_clean.sliver_width_m` | `0.15` | m | Opening width used to remove pavement-edge spikes. |
| `pavement.edge_clean.island_max_area_m2` | `1.0` | m2 | Small uncurbed islands and holes take the surrounding surface. |
| `pavement.edge_clean.curb_snap_m` | `0.12` | m | Boundary vertices within this distance snap to a curb axis. |
| `pavement.edge_clean.curb_bound_m` | `0.10` | m | A curb this close around an island preserves it as intentional. |
| `pavement.edge_clean.line_tolerance_m` | `0.05` | m | Regularises raster stair-steps close to a straight line. |
| `pavement.edge_clean.max_boundary_shift_m` | `0.25` | m | Maximum permitted shift from the classified boundary. |
| `pavement.edge_clean.min_width_m.sidewalk` | `1.0` | m | Minimum sidewalk width before widening or merging. |
| `pavement.edge_clean.min_width_m.path` | `0.8` | m | Minimum path width before widening or merging. |
| `pavement.edge_clean.narrow_action` | `widen` | enum | Chooses whether narrow pavement is widened or merged. |
| `pavement.edge_clean.gap_tolerance_m` | `0.10` | m | Nearby surfaces within this gap receive one shared boundary. |
| `pavement.fill_under_objects.enabled` | `true` | on/off | Fills movable-object footprints with their surrounding surface kind. |
| `pavement.fill_under_objects.classes` | `[91, 151, 180]` | LAS codes | Classes treated as movable objects. |
| `pavement.fill_under_objects.terrain_classes` | `[2, 3, 4, 94, 9]` | LAS codes | Visible classes treated as terrain. |
| `pavement.fill_under_objects.close_m` | `0.3` | m | Closes small gaps in an object's footprint. |
| `pavement.fill_under_objects.grow_m` | `0.2` | m | Grows footprints for wheels and shadow edges. |
| `pavement.fill_under_objects.max_area_m2` | `150.0` | m2 | Leaves larger object footprints unchanged. |
| `pavement.fill_under_objects.max_fill_distance_m` | `4.0` | m | Leaves cells farther from visible surfaces unfilled. |
| `pavement.fill_under_objects.occlusion_m` | `0.8` | m | Treats cells without a nearby object point as occluded and fills them. |
| `pavement.fill_under_objects.uniform_share` | `0.7` | share | Surrounding-kind share that fills an entire footprint uniformly. |
| `pavement.fill_under_objects.ring_m` | `1.0` | m | Width of the surrounding evidence ring. |
| `pavement.fill_under_objects.curb_barrier_m` | `0.05` | m | Half-width of curb barriers that split a footprint across surfaces. |
| `pavement.fill_under_objects.island_max_m2` | `12.0` | m2 | Maximum mostly hidden pavement island or hole to fill. |
| `pavement.fill_under_objects.island_visible_m2` | `1.0` | m2 | Maximum visible area for a hidden island or hole to be filled. |
| `pavement.fill_under_objects.island_touch_m` | `0.15` | m | Neighbour distance that shares an island edge. |
| `pavement.fill_under_objects.gap_share` / `gap_ring_m` | `0.5` / `0.3` | share / m | Object footprint bordered by pavement on at least this share of its outline ring (`gap_ring_m` wide) is closed with that pavement. |
| `site.fence.eps_m` | `0.3` | m | XY neighbour distance that keeps nearby fence runs separate. |
| `site.fence.step_m` | `0.25` | m | Station spacing along a fence. |
| `site.fence.min_points` | `4` | points | Minimum points for a fence. |
| `site.fence.min_station_points` | `2` | points | Minimum points at one fence station. |
| `site.fence.branch_offset_m` | `0.3` | m | Offset at which points start a separate fence branch. |
| `site.fence.top_percentile` | `95.0` | percentile | Percentile used for the fence top edge. |
| `site.fence.smooth_window` | `5` | stations | Median-filter window for top and bottom edges. |
| `site.fence.dp_m` | `0.02` | m | Douglas-Peucker tolerance of fence edges. |
| `site.fence.thickness_m` | `0.04` | m | IFC fence thickness. |
| `site.fence.min_height_m` | `0.2` | m | Rejects lower fence candidates. |
| `site.fence.min_length_m` | `0.5` | m | Rejects shorter fence fragments. |
| `site.fence.bottom_percentile` | `3.0` | percentile | Percentile used for the lower fence envelope. |
| `site.fence.bottom_smooth_window` | `9` | stations | Median-filter window for the bottom edge. |
| `site.fence.bottom_dp_m` | `0.03` | m | Douglas-Peucker tolerance of the bottom edge. |
| `site.fence.ground_snap_m` | `0.15` | m | Envelope proximity that snaps the bottom to smooth terrain. |
| `site.fence.terrain_radius_m` | `0.7` | m | Radius of the terrain quantile (`0` = sample the final TIN directly). |
| `site.fence.merge_gap_m` | `2.0` | m | Maximum collinear end gap for joining fence fragments. |
| `site.fence.merge_angle_deg` | `15.0` | deg | Largest direction difference of mergeable fragment ends. |
| `site.fence.merge_height_diff_m` | `0.5` | m | Largest height difference of mergeable fragment ends. |
| `site.fence.short_fragment_m` | `3.0` | m | Length below which fragment height is not checked when merging. |
| `site.fence.raised_min_length_m` | `2.0` | m | Minimum length of a fence raised above terrain. |
| `site.fence.raised_min_points` | `60` | points | Minimum points for a raised fence. |
| `site.fence.duplicate_offset_m` | `0.5` | m | Maximum lateral offset for a possible duplicate fence run. |
| `site.fence.duplicate_share` | `0.7` | share | Required alongside-run share for dropping a duplicate. |
| `site.fence.bottom_to_terrain` | `true` | on/off | Seats fences on terrain unless supported by wall, building or roof evidence. |
| `site.fence.support_classes` | `[72, 6, 103, 104, 144, 145]` | LAS codes | Classes that prove a non-terrain fence support. |
| `site.fence.support_radius_m` | `0.3` | m | Radius used to find support evidence. |
| `site.fence.support_min_points` | `5` | points | Minimum points that prove a support. |
| `site.fence.max_drop_m` | `1.2` | m | Bottom offset above terrain that preserves an elevated fence bottom. |
| `site.fence.uniform_height` | `true` | on/off | Regularises each run to one height except for genuine steps. |
| `site.fence.height_percentile` | `75.0` | percentile | Target top percentile for uniform-height regularisation. |
| `site.fence.height_tolerance_m` | `0.25` | m | Height deviation tolerated in uniform-height regularisation. |
| `site.fence.min_step_length_m` | `2.0` | m | Minimum length of a genuine height step. |
| `site.fence.bridge_occluded_m` | `6.0` | m | Maximum object-occluded gap that is bridged. |
| `site.fence.bridge_min_cover` | `0.5` | share | Required occluder coverage of a bridged gap. |
| `site.fence.occluder_radius_m` | `1.2` | m | Radius used to find occluding classes. |
| `site.fence.occluder_classes` | `[91, 151, 180, 3, 4, 5, 94]` | LAS codes | Classes that may hide a fence. |
| `site.fence.bridge_collinear_m` | `10.0` | m | Gaps up to this are bridged when both fence ends point straight at each other at a similar height and no building or wall stands in the gap. |
| `site.fence.obstacle_classes` | `[6, 72, 103, 104, 144, 145]` | LAS codes | At least 3 points of these classes 0.5 m above the terrain within 0.3 m of the gap line block the collinear bridge (a paved gap is never bridged by it). |
| `site.fence.passage_classes` | `[11, 71, 73, 82, 83]` | LAS codes | Classes that mark an unbridged passage. |
| `site.fence.passage_share` | `0.5` | share | Passage-class share that keeps a gap open. |

Further blocks of `drone_outdoor.yaml` (every key has a comment in the file):

| Block | Content |
|---|---|
| `terrain.ground_under_objects` | Only the site-wall keys are in the file; every other key keeps the code default (`samcloud/terrain/footprints.py`). `cut_site_walls: true`: terrain triangles inside the site-wall footprints are cut away and the terrain beside a wall is re-levelled (it ends at the wall foot and continues on top). `site_wall_band_m` (1.5): terrain within this distance follows the measured ground beside the wall or the wall foot. |
| `terrain.raised_ground` | `enabled: true`: terraces and ramps that the ground filter smoothed away come back in the DTM. Dense, flat ground-class points from `min_raise_m` (0.25) to `max_raise_m` (2.5) above the DTM; `min_area_m2` (2.0), `min_width_cells` (3, so wall crowns and curbs are no terrace), `density_share` (0.3), `max_cell_spread_m` (0.15), `max_slope` (0.35). |
| `site.wall` | Site walls: `view_thickness_m` (0.05): a wall seen from one side only (the ground behind reaches its top) becomes a thin body behind the measured face with no invented thickness (IFC `Dicke_gemessen = false`, DXF label "Mauer (Ansicht)"); measured walls take the thickness from both faces or the crown. Evidence keys: `crown_band_m`, `crown_share`, `face_min_share`, `face_separation`, `back_probe_m`, `buried_slack_m`, `min_classify_height_m`. `foot_cell_m`, `foot_rise_m`, `foot_share`: flat wall-class cells at the wall foot are ground, not wall; `ground_classes` lists the measured ground beside a wall. |
| `buildings.roof` | DSM roof planes: `min_plane_area_m2`, `max_planes` (40: roof planes searched per building; 12 left gables of large roofs as clutter), `inlier_tolerance_m`, `min_roof_height_m`, simplification tolerances, merge limits, `ridge_weld_m`, `max_slope_deg` (65: steeper DSM planes are wall or step faces, not roof) and `cell_refit_tolerance_m` (0.2: a roof cell whose plane misses its DSM points is refitted; `0` = off). |
| `buildings.straighten` | `enabled: true`: straight roof steps, ridges and outline instead of the DSM raster staircase (`step_tolerance_m`, `outline_tolerance_m`, `snap_deg`, shift limits, `refine_direction: false`, `max_rmse_increase_m` guard). |
| `buildings.separation` / `buildings.roof_choice` | Both `enabled: true`. `separation` assigns overhang strips back to their house and shares one border between touching houses; `roof_choice` builds difficult roofs a second time with straight lines and arcs (using `refine_direction: true`) and keeps the measurably better build. |
| `buildings.regularize` | Snaps nearly axial footprint and roof edges (`angle_tol_deg`, `merge_offset_m`, `flat_slope_deg`, `min_footprint_iou` and `max_rmse_increase_m` as guards). |
| `buildings.plausibility` | Minimum width, area, height and roof-plane area of a plausible building. |
| `buildings.base` | Wall bottoms follow the terrain (`mode: terrain`, `embed_m`, `max_edge_m`). |
| `cloud_filter` | Tiled cloud clean-up: outlier removal and denoising of planar and ground-like surfaces. |
| `boundary` | Processing boundary: `mode` `camera_hull` (default, buffered by `buffer_m`, 10 m), `perimeter` (KML), `intersection` or `none`. Unreferenced (LOCAL) models, e.g. 360 outdoor, use the registered camera centres of the final sparse model (scaled by `units_per_metre`) for `camera_hull` and `intersection` (hull only), **only when the cloud scale is known or estimated** (`settings.scale`, AprilTag, DXF scale, or the camera-height / object-size estimate of [scale_estimate.md](scale_estimate.md); else the report says `scale: unknown` and nothing is cut: a metre buffer in an unknown unit would be arbitrary); the map perimeter needs a georeference. Its `boundary.geojson` is marked `LOCAL` (metres, `units_per_metre` property). The viewer copy `classified_clipped.ply`, the LAS export and the share export clip a LOCAL project to the same hull in cloud units; georeferenced projects keep the LV95 clip. |
| `surfaces.clean` | Cleaning of lawn, sidewalk and path polygons before the TIN. |
| `edges` | `enabled: true`: lines and circular arcs for outlines and curbs (`fit`), boundaries refined with the top-down colour image (`image`) and a geometric clean-up without image support (`clean`). |
| `terrain`, `curb`, `vegetation`, `manhole`, `dxf`, `ifc` | Terrain models (DSM / DTM, CSF ground filter, `smooth.road`, TIN, `step` and `flush` rules), curb and gutter sections (`dxf_flat_tol_m`, `gutter_*`), trees and shrubs, standard manhole diameters, DXF contours, spot heights and labels, IFC CRS and datum (`EPSG:2056`, `LN02`). `pavement.road_break` (splits road polygons along height breaks >= 0.25 m and grade > 0.35) and `pavement.path_edges` (refines uncurbed path/sidewalk edges from roughness and step profiles) are both on by default. |

## `bim_export.yaml` and the other bim files

Settings of the IFC export (job **Export IFC**, [ifc_export.md](ifc_export.md);
code in `samcloud/bim/`). Lengths and heights are metres.

| File | Purpose |
|---|---|
| `bim_export.yaml` | `defaults`: door head, window sill and head, passage head, upper-cabinet height band and the fallback furniture height; `furniture_height_by_kind_m` (by catalogue kind such as `SOFA`, `WARDROBE`) and `furniture_height_by_label_m` (by lower-case label) give default heights where the plan has no measured height. |
| `bim_scene.yaml` | Scene building from `plan_model.json`: fallback storey height, slab and ceiling thickness, gap closing and minimum areas, wall de-duplication and joining. |
| `bim_openings.yaml` | Thresholds of the 3D opening refinement (**Refine openings**): wall-plane grid (5 cm), wall merging, photo selection per wall face, SAM3 classes and prompts, voting and occlusion, point evidence and LAS codes, window, mullion and door detection. The values were developed on two processing runs of one recording of one flat and on synthetic scenes; they are not validated on another flat. The door part has its own sections: `points.leaf_*` (door-class points kept for the leaf search), `frames` (jamb strips 0.10 m inside to 0.18 m outside the opening edge, head strip, head = lowest height above `head_search_from_m` where half of the columns hold points, free / blocked / door cell fractions, the wall beside each edge), `classify` (`min_side_wall_cov`, `lintel_min_headroom_m` 0.15 with `lintel_min_head_m` 1.85 or `lintel_min_head_fraction` 0.66 of the storey height, `lintel_unseeded_min_free_fraction` 0.6 and `unseeded_min_floor_fraction` 0.5 for openings the plan did not see, `passage_max_headroom_m` 0.15 and `passage_min_free_fraction` 0.6, `weak_door_fraction`, `min_head_m`, `passage_unmeasured_head_open` (no point at all up to the ceiling is an opening to the ceiling), `closed_leaf_min_head_cov` (door-class cells without a head strip are a leaf beside the gap, no closed leaf), `min_overlap_m` (two openings of one wall line overlapping more share a casing: the weaker is trimmed at the stronger one); weak evidence keeps a door only where the 2D plan had a door), `windows.interior_probe_m` (a weak window with a room on both sides is on an interior wall) and `doors.window_absorbs_door_overlap` (a door gap inside a window rectangle with a sill on an exterior wall is part of the window), `leaf` (hinge-ray search: hinge searched 0.12 m around each jamb, rays every 4 degrees, 4 cm band, 5 cm bins of at least 6 points, leaf length 0.5 to 1.3 m reaching from below 0.75 m to above 1.65 m, at least 300 points, at least 25 degrees open; `same_hinge_m` / `same_direction_deg` decide which door owns a leaf two doors both find) and `scan` (door frames on wall lines without an opening), `classify.leaf_shadow_distance_m` (0.45 m: a candidate without any casing strip this close to the measured open leaf of a door on another wall line is that leaf, not an opening), `doors.seed_axis_tolerance_deg` (20: a plan door is measured only on wall lines running in its own direction) `walls.seed_extend_max_m` (1.0 m: a wall line continues over a plan door gap at the end of a wall) and `walls.seed_extend_window_max_m` (3.2 m: the same over a plan window). `doors.junction_gaps`: a floor gap on a wall line is split at the body of a wall line that crosses near its end (less than a door width of the line left beyond that wall); the gap end meeting the wall is bounded by its face, so a door beside a corner is measured instead of being dropped as "touches wall end", and no door runs through the crossing wall (crossings in the middle of a line are ignored). `classify.seeded_lintel_needs_floor`: a door kept by its lintel alone needs `unseeded_min_floor_fraction` of its columns with floor points also where the plan saw a door (wall points missing behind a washbasin or cabinet under a head are an occluded wall, not a doorway). `points_only` holds the fallback without photos, including `door_min_width_m`, the `glazing_*` window rules and the `shadow_*` rule against scan shadows above furniture. Floor-to-ceiling glazing (a stairwell window band): a hole from below `door_floor_v_m` up to within 0.3 m of the storey top, at most `glazed_max_width_m` (2.6 m) wide, with at least `glazed_min_points` (1000) window-class points at `window_evidence_density` per cell, `glazed_door_dominance` (2.0) times the door-class points, and a window-class frame post over `glazed_jamb_cover` (0.6) of its height on a jamb (searched `glazed_jamb_pad_m` 0.2 m around the edge) is a window, not a passage. `glazing_probe_m` (1.5 m; 0 = off): a wall line is continued over a glass band beyond its end (window-class points in at least 2 cells per column, starting within 0.3 m of the end, at least 0.3 m wide, the window density and door dominance above, at most 35 % of the cells with wall- or other-class points), up to the next crossing or collinear wall line; in photo mode only windows on that continuation are added from the points. `strong_points` (full mode, `enabled: true`): a window that the window-class points show strongly (at least `min_points` 1000 points and `min_density` 5.0 per cell of the glazing, door-class points times `door_dominance` 3.0 not above the window points, wall-class points at most `max_wall_ratio` 3.0 times the window points, at least `min_width_m` 0.4 wide) stays although no photograph voted on it ("unknown" is no counter-evidence); a plan window on such glazing keeps its own span. Door dominance and a visible wall still drop it, glass of an interior wall (a line that is not exterior, or a span with a room on both sides within `windows.interior_probe_m`) needs the photographs' vote, and a photograph window at the same place wins. `enabled: false` restores the old behaviour. `bim_openings.yaml` also has two opt-in refinement sections (both `enabled: false` by default, left out of the refinement fingerprint when off): `line_edges` refines opening edges from class-aware `jamb` and `head` 3D lines in `lines3d.npz`, and `window_mirror_evidence` uses detected window planes as positive evidence while letting mirror planes guard against reflection openings (`reject_photo_only_mirror: true`). `walls.refined_openings` in `ortho_plan.yaml`'s wall settings is set by the hook, not by hand. |
| `bim_furniture.yaml` | Mapping of plan furniture to IFC classes (`IfcFurniture`, `IfcSanitaryTerminal`, `IfcElectricAppliance`, `IfcBuildingElementProxy`, ...) with predefined type and colour. Resolution order: catalogue kind, semantic label, label, layer, default. |
| `bim/samcloud.ids` | IDS file with the mandatory attributes per IFC class; every export is validated against it (`ids_failures` in `qa.json`). |
| `bim/tolerances.yaml` | Tolerance profiles per data source of the QA chain (point-to-surface deviation per element type, default wall thickness). |

### `bim_scene.yaml`

| Key | Default | Unit | Effect |
|---|---:|---|---|
| `ceiling.cover_walls` | `true` | on/off | Extends room ceilings over adjacent wall tops so each storey ceiling closes at the wall centreline or outer face; `false` ends ceilings at inner wall faces. A wall whose top lies inside the ceiling layer (at most `ceiling.thickness_m` above the ceiling underside over it) is cut to the lowest ceiling underside over it and covered (between two ceilings it ends under the lower one); a wall reaching higher, or with an opening up to its top, keeps its height and the ceiling ends at its faces. |
| `ceiling.cover_fill_holes_m2` | `2.0` | m2 | Unused since Round 8: every pocket enclosed by rooms and walls is ceiling; only an opening over a stair stays open. |
| `slab.min_hole_area_m2` | `0.5` | m2 | A floor-slab opening over a stair coming up from below smaller than this is closed; the floor under a stair standing on it is always closed; no other hole is ever kept in a floor or ceiling. |
| `walls.closure.enabled` | `true` | on/off | Closed wall shell: a free wall end (no L/T join) whose axis meets another wall body within `end_reach_m` (0.60 m, the narrowest doorway) is extended to that body and joined, unless a plan opening lies in the gap, the extension crosses a wall, or it runs in line with the hit body farther than `inline_gap_m` (0.15 m, a doorway the plan left open). A crack up to `slit_m` (0.06 m) between two parallel pieces overlapping by half the shorter is closed (the shorter grows to the other's face). `clip_openings_at_junctions`: an opening whose span contains the end of a wall abutting its host keeps its larger side. |
| `walls.full_height.enabled` | `true` | on/off | A wall at least `min_share` (0.75) as high as the highest ceiling of the rooms beside it is raised to that ceiling (a measured head below it is an occlusion); lower walls are deliberately low walls and stay. |
| `walls.standard_thickness.enabled` | `true` | on/off | Measured thickness snapped to the nearest of `interior_m` / `exterior_m` within `tolerance_m` (0.03 m), else kept and flagged (`wall_thickness` in the build report). Type: rooms on both sides = interior, else the plan kind. `per_line` (`true`, C4): ONE standard per straight wall line - pieces parallel within `line_angle_deg` (3), on one axis, with a face in line within `line_face_m` (0.02 m) and at most `line_gap_m` (2.5 m) apart (split by openings or junctions) take the standard nearest to their length-weighted mean thickness and keep the same face: the line's room side (exterior lines grow outwards), else the face already in line, else each piece its centreline - so door reveals stay flush. A piece farther than `tolerance_m` from the line's standard snaps on its own. Entries carry `line`, `line_measured_m`, `centre_shift_m`; the opening flush QA compares a host with its snapped band. `per_line: false` = every piece separately (leaves 6-9 mm steps between pieces of one line). |
| `openings.standard_doors.enabled` | `true` | on/off | `widths_m` (0.60-1.10) / `double_widths_m` (1.20-1.80 = double swing) are NOMINAL door sizes (leaf / Normtuer). The measured width is the clear opening in the wall (reveal to reveal) = nominal + 2 x `frame_allowance_m` (0.025 m, C4): the measured opening takes the nominal whose opening is nearest within `width_tolerance_m` (0.07 m); the modelled opening (IFC opening, IFC door overall width, DXF symbol) is nominal + 2 x frame allowance, the IFC door lining is `frame_allowance_m` wide so its leaf is the nominal size (IFC property `NominalWidth`). `frame_allowance_m: 0` = the list is the opening. Measured head to `heights_m` (2.00 / 2.10 / 2.20) within `height_tolerance_m` (0.10 m); an unmeasured head becomes `entrance_height_m` (2.10, a room on one side only) or `default_height_m` (2.00). Out of tolerance: measurement kept, flagged (`door_sizes` in the build report: `measured_width_m`, `standard_width_m` = nominal, `opening_width_m`, `leaf_width_m`). |
| `walls.standard_thickness.keep_measured` / `openings.standard_doors.keep_measured` | `true` | on/off | Measured sizes count: a wall line is built with the length-weighted mean of its measured thicknesses, a door with its measured width and head. The standard is only noted (build report, nominal size of the IFC door); an unmeasured door head still takes the default heights. `false` = the measured size is replaced by the standard as described above. |
| `rooms.min_part_m2` | `0.5` | m2 | A wall inside a room outline divides the room in the IFC and the DXF; a smaller part is a sliver and becomes no room. |

The build report (`scene.derived["samcloud_build"]`, `qa.json`) carries `walls_capped_to_ceiling` (walls cut to the ceiling underside, see `ceiling.cover_walls`), `wall_gaps_closed` (wall bases / heads extended to the floor / flat ceiling by `walls.closure`; a wall cut to the lower of two ceilings is not raised again) and `wall_gaps` (`samcloud.bim.wall_closure.wall_gaps`): every place where walls fail to meet - `plan` (a slit joining two spaces, found by a mitred closing of the wall footprints with radius 0.30 m), `slit` (a crack < 6 cm between two bodies), `top` / `base` (wall head below the ceiling beside it / base above the floor, walls >= 75 % of the storey height), `opening_beyond_host`, `opening_at_junction` (a wall abutting inside an opening). The hygiene check `indoor.walls_closed_3d` scores the same list.

Depth evidence: `bim_export.yaml.depth_evidence` controls the compact, labelled depth product written to `products/depth/` before dense caches are cleaned (it stays available when `keep_processing_cache` is off). All usable views are processed in streaming batches (`batch_views`) and reduced to voxels of `voxel_m` (mean position, SAM label vote, confidence, `n_views`, source, `gap_fill` flag); `stride` is the pixel step of the back-projection (2 = about 1 cm sample spacing at 3 m). COLMAP geometric depth wins; aligned Depth-Anything only fills pixels without COLMAP depth, and such voxels need `min_prior_views` views. Pixels at depth edges (`depth_edge_rel`), unlabelled pixels and mirror pixels are dropped. `gap_fill` marks voxels with no classified-cloud point within `gap_radius_m`, i.e. real added information. `free_space.npz` holds a seen-empty grid (`free_space_voxel_m`, rays cast every `free_ray_stride` pixels). Query with `DepthEvidence.open(project, frame).points(polygon, z_range, gap_only=True, min_views=2)` and `.free_space(...)`. `max_views: 0` means every view; set a number only for quick previews.

Depth evidence in the plan: `depth_evidence.use_in_plan` (default `true`) lets the indoor plan use the product; with `false`, walls and furniture footprints use the point cloud only. The room objects ([`room_objects.yaml`](#room_objectsyaml)) do not follow this switch: while enabled they read COLMAP-supported voxels of `products/depth` whenever the product exists. Rule: dimensions, edges and faces only from COLMAP-flagged voxels (`source & 1`) with at least 2 views; Depth-Anything-only voxels count only as occupancy. Walls (`walls:` keys `depth_*` in `ortho_plan.yaml`): COLMAP class-2 gap-fill voxels continue a measured face along its own line (`depth_face_tolerance_m` 0.03 m, at most `depth_extend_max_m` per end, never into an opening span) and measure the thickness of a wall whose second face the cloud did not see (`depth_cover_min_m`, `depth_cover_min_share`); the two faces of one wall are never a step. Furniture: unmeasured cells of the top-height map take the COLMAP furniture top (`plan_furniture_min_views`, `plan_furniture_min_confidence`), a box in space that rays crossed (`plan_empty_share` 0.80 of its volume, `plan_min_through` views) is rejected, furniture-class voxels below `plan_floor_contact_z_m` confirm floor contact. Upper cabinets are also found from kitchen-class points without a base run below them (`indoor_upper_points`) and hang at their measured p5..p95 band; tall kitchen units and thin slabs (a fridge seen from the front) get a tight, wall-aligned footprint from their instance points (`indoor_tight_footprint`). An upper cabinet with no wall within `defaults.upper_cabinet_wall_max_m` (0.30 m) of the final plan is dropped (it has no mounting). `depth_evidence.plan_height_fill` (default off) additionally fills unmeasured top-height cells beside measured objects from the product; `depth_extend` / `depth_thickness` switch the two wall uses separately (face continuation is off by default: on a test flat it created extra door candidates). For A/B runs the environment variable `SAMCLOUD_DEPTH_IN_PLAN=0|1` overrides `use_in_plan`.

## `furniture_recon.yaml`

3D shapes of the plan furniture ([ifc_export.md](ifc_export.md#shapes-and-objects-from-the-scan)).

| Key | Meaning |
|---|---|
| `enabled` | Reconstruct furniture; the environment variable `SAMCLOUD_FURNITURE_RECON=0` also switches it off. |
| `classes` | Class indices of the cloud that count as furniture points. |
| `footprint_margin_m`, `voxel_m`, `max_points`, `outlier_k`, `outlier_std_ratio` | Selection and cleaning of an item's points. |
| `run_gap_m`, `tall_run_gap_m` | Vertical gap that separates two objects in one footprint. |
| `min_points`, `min_xy_coverage` | Evidence needed; with less the footprint body stays. |
| `max_coverage_drop`, `max_mean_factor`, `coverage_distance_m` | Acceptance against the footprint body. |
| `mesh_ring_vertices`, `mesh_slice_m`, `mesh_max_triangles` | Size of the meshes. |
| `worktop_thickness_m`, `table_top_max_thickness_m`, `leg_prior_*`, `chair_seat_prior_m` | Defaults of parts that are seen but not fully measured (marked `prior`). |
| `grow_*`, `max_grow_ratio` | Growth beyond a cut-short plan outline, never into another item. Defaults: `grow_m` 1.0, `max_grow_ratio` 2.5; the growth stays inside the instance's own robust extent (`grow_extent_margin_m`) and is kept only when it adds at most `grow_max_volume_factor` of volume or gains `grow_min_coverage_gain` of coverage. |
| `bed_trim_gap_m`, `bed_surface_share` | A bed outline is cut back to its measured sleeping surface when a side reaches more than `bed_trim_gap_m` beyond it. |
| `discover_instances` | Add items for scan instances the plan lost. |
| `windows` | Height window per shape family. |

## `room_objects.yaml`

Objects read from the scan for the indoor plan. Lengths are metres, shares 0..1.

| Key | Meaning |
|---|---|
| `enabled` | Switch for all detections of this file. |
| `depth_min_views` | Views a COLMAP-supported depth voxel needs to count as a measurement (2). |
| `extent` | Wall-hung and resting objects: evidence needed before a bottom edge is kept (`min_points`, `min_bottom_m`, wall and carrier distances, the space seen below). |
| `screens` | Televisions, monitors, laptops: plane fit, label share, size and aspect limits, completion to the measured bezel. |
| `ceiling` | Objects on the ceiling: search band, distance to the ceiling, minimum points (50) and area, rules against glare, curtain rails and wall tops. |
| `screen_frames` | Screens from the saved mask outlines (`screen_masks.json.gz`): mask confidence, agreeing photos and camera places (`min_views`, `min_places`, 3 each), parallax, corner error, rectangle and size limits. |
| `reflection` | Rules that reject mirror images. |

## `share.yaml`

Sharing by QR code ([README](../README.md#sharing-by-qr-code)). The file holds no secrets.

| Key | Meaning |
|---|---|
| `provider` | `cloudflare_r2` (default) or `local`; `SAMCLOUD_SHARE_PROVIDER` overrides it. |
| `expiry_days` | Lifetime of a link (15). |
| `max_points` | Upper limit of the shared point cloud (20 000 000). |
| `octree_encoding` | PotreeConverter encoding of the shared octree. |
| `providers.local.*` | Folder and optional preview server of the `local` provider. |

## `outdoor_style.yaml`

Single source of truth for the category styling of the outdoor model. One layer and one colour per category (`terrain`,
`road`, `path`, `sidewalk`, `curb`, `gutter`, `building_wall`, `roof`, `window`, `door`, `site_wall`, `fence`, `tree`,
`shrub`, `manhole`, `marking` (yellow), `stair`, contours, `spot_elevation`, `boundary`, `parapet`, `building_part`,
`site_furniture`) shared by the outdoor IFC (presentation layer and surface style), the outdoor DXF (true colour,
entities BYLAYER) and the IFC viewer (loader: `samcloud/outdoor_model/style.py`). Fields per category: `label` (German
display name), `layer` (identical in IFC and DXF), `rgb`, `aci` (DXF fallback colour), `transparency` (0 opaque to 1
invisible) and `ifc: false` for DXF-only categories (roof edge, contours, spot heights, boundary).

## `protocol.yaml`

Settings of the processing report ([protocol.md](protocol.md)): traffic-light `thresholds` (green up to the first value,
yellow up to the second; `registered_pct` is reversed), the image-overlap grid size (`overlap.max_cells`), the cell size
of the dense-cloud area estimate (`density.cell_m`) and the optional sections (`sections.camera_list` off,
`sections.class_details` on).

## Capture settings stored per project

Every new project stores an `acquisition` section. It contains the selected
capture type, source locations, georeferencing state, and whether capture
settings are locked. `drone_gps` uses GPS alignment, while `camera` and
`panorama_360` start in `LOCAL` coordinates until control points or AprilTags
are applied.

For `camera` and `panorama_360` projects, `acquisition.recordings` holds the ordered
list of video and photo-folder entries added in the **Recordings** editor (`id`, `type`,
`path`, and per-row `lens` — `auto`, `360` or `normal` — for 360 projects), so multiple
videos and photo folders can be combined and aligned together. For `panorama_360`,
`sources.panorama_video_path` and `sources.panorama_image_directory` are still populated
from the recordings when present, and the `panorama` section records the fixed video frame
interval, the generated frame/cubemap locations, and the source manifest used to map
each virtual camera image back to its original panorama.

Besides the sections copied from `defaults.yml`, the project stores
`settings.apriltags`, `settings.splat` (`enabled`, `quality`, and trainer via
`splat_meta.json`), `settings.refinement` (optional `depth_usage`, `depth_model`
set to `auto`, `large`, `small`, `moge2` or `off`, plus `depth_fill` and
`surface_fusion`), and `settings.storage` (which
intermediates to keep: control point inputs, classification inputs,
refinement inputs, and the optional processing cache). When control point or tag coordinates are
set, the CRS is stored in `settings.control_points.crs` and, for non-GPS
captures, becomes the export CRS (except `LOCAL`, which stays local).

An optional `settings.scale` block overrides the automatic scale decision of
the indoor plan: `units_per_metre` (a positive number) or `cloud_units`
(`metric`, `unscaled` or `auto`). It applies even when
`clean_plan.metric_scale` is off.

### Compatible AI endpoints

Select **Other** in the assistant settings or the project model picker. Enter the running server's base URL,
API kind (`openai` or `anthropic`) and model ID. **Test connection** requests the model list. A key is optional
on loopback and required for a remote host. Keys are saved in the private credentials file.

The global settings are `other_base_url`, `other_api_kind`, `other_model` and `other_context_window`.
A context window of zero checks `/props`, then the selected model in `/v1/models`, with a logged fallback
of 32,768 tokens. Both API kinds accept the server root or a base ending in `/v1`. All providers share
`review_provider_profiles.default`. The review reports context-based reductions in `profile_reductions`.
