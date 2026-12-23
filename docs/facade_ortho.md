# Facade orthophotos, windows from the facade, road markings from the ground ortho

Outdoor model (drone, 360° outdoor; indoor is not affected). All parts are on by default in `config/drone_outdoor.yaml`
(see [configuration.md](configuration.md#drone-outdoor-configdrone_outdooryaml)); each one switches off with its `enabled` key.

## Facade orthophotos (`facade_ortho`, `samcloud/buildings/facade_ortho.py`)

For every facade surface of a reconstructed building (the coplanar wall faces of the LoD2 model,
`samcloud/buildings/facades.py`) the buildings step writes an orthographic image onto the facade plane:

* raster: `pixel_m` (2 cm) along the wall (u) and in height (z), rows top-down; longer facades get a coarser cell so
  that the longest side stays below `max_image_px`;
* photos: ranked like the SAM facade detector (`openings.photo`): front-facing (`max_view_angle_deg`), close
  (`min_pixels_per_m`), mostly unoccluded (`min_visible_share`), best `max_views`;
* occlusion: every facade pixel is projected into each photo and compared with the COLMAP stereo depth map: a surface
  more than `occlusion_m` in front of the facade (tree, canopy, other building) hides it;
* blending: per pixel and photo the score `cos(view angle)^2 * resolution` picks the best view; the blend weight is
  `(score / best score)^sharpness`, faded out over `feather_px` at the edge of each photo's footprint (no seams);
* privacy: persons, faces, screens and licence plates are pixelated with the existing privacy masks before sampling
  (`samcloud/assistant/visual/privacy_masks.py`); a photo without a valid mask is left out (fail-closed), a facade
  without any masked photo gets no image.

Output (`products/environment/facades/`):

| File | Content |
|---|---|
| `building-<id>_facade-<n>.png` | RGBA, alpha = seen by a photo. Shown as seen from outside (`mirrored` in the JSON when the facade's u axis runs right-to-left). |
| `building-<id>_facade-<n>.json` | `pixel_m`, size, facade frame (`origin_xy`, `direction_xy`, `normal_xy`, `z_min`, `z_max`), `image_to_facade` (affine pixel corner -> u, z), `image_to_local` (3x3: (x, y, 1) -> local x, y, z), `local_to_lv95_offset`, the photos with their pixel shares, coverage and privacy status. |
| `index.html` | All facades of the current run with the final windows (blue) and doors (orange). |
| `stale.json` | Images / JSONs of earlier runs that match no current facade (building ids change between runs). They are not deleted, only listed here and in the run report (`facade_ortho.stale`); `index.html`, DXF, IFC, share and viewer do not use them. |

With `openings.photo` on, the ortho window detector shares the one SAM3 model of the photo detector (same prompts and confidence): one GPU memory check, one copy on the GPU.

## Windows and doors from the facade ortho (`facade_ortho.windows`, `samcloud/buildings/facade_windows.py`)

* **SAM3** (GPU, prompts "window", "door", "garage door") on the facade ortho when `gpu_usable` (CUDA, `min_gpu_gb`
  free, `SAMCLOUD_NO_GPU` not set); otherwise SAM3 is not loaded at all.
* **classic CPU detector** (fallback): glass is darker and greyer than the wall around it
  (`(wall L* - L*) + chroma_weight * (wall chroma - chroma) > min_contrast`, wall = local median over `background_m`);
  transoms are bridged (`close_vertical_m`), mullions kept (`close_m`); window bands wider than `band_min_m` are cut
  at their repeated mullions (period of the vertical-edge autocorrelation); edges snap to the strongest image edge;
  weak candidates need a repeated partner (same size in a row or column).
* **regularisation** (`regularize_openings`): sizes within `size_tolerance_m` snap to one size, sills / lintels of a
  row and the edges of a column are aligned, a door stands on the ground of the facade.

The rectangles join the existing opening build through its photo evidence (`combine_with_photo` ->
`detect_building_openings(photo=...)`):

* a facade the SAM photo detector labelled keeps that result; the ortho adds openings it did not see; a SAM result on
  the ortho replaces it when it is at least as regular (`replace: more_regular`);
* classic (CPU) rectangles never reshape a point-grid opening; they only add openings the grid missed, and every
  opening without a grid candidate still needs point evidence (window points, a hole or an unmeasured wall part);
* `openings.regularize` regularises the final openings of all coplanar facade surfaces of a building together.

Architectural window rules (`facade_ortho.windows`, `window_rules`) apply to every facade and every source:

* a window smaller than `rule_min_m` (0.2 m) in either direction is dropped; one wider than `rule_max_width_m` (6 m) is
  dropped unless it is a curtain wall;
* a window taller than the storey height minus `storey_margin_m` is split at the storey levels (one window per storey);
* sashes of one bay stacked with at most `stack_gap_m` between them inside one storey become one window;
* neighbours of a row keep at least `min_spacing_m`; windows never overlap (the larger one wins);
* a window alone in its row and column that is `single_size_share` off the typical size and seen in fewer than
  `single_min_views` photos is dropped;
* SAM3 ortho windows of a facade whose regularity reaches `trust_regularity` (0.9) need no extra point evidence or second
  photo.

Quality check `outdoor.facade_window_regularity` (`samcloud/assistant/quality/outdoor_facades.py`): per facade line
the rows (one sill and one lintel per storey) and columns (stacked windows with the same edges) must agree to 3 cm;
score = consistent groups / groups, a facade below 0.9 fails.

## Road markings (`markings.ortho`, `samcloud/environment/ortho_markings.py`)

The colour ortho of the outdoor run (`cache/ortho_rgb.pkl`, 3 cm, with a height raster) is searched on the
pavement of `kinds` (default road, sidewalk, path, parking), `edge_margin_m` inside its edge:

* white paint: L* `white_contrast` above the local pavement median, nearly grey; yellow paint: b* `yellow_contrast`
  above the median with a yellow hue; blue and red paint are found by their saturated colour against the local
  chroma (`road_paint.paint_tones`, tone codes 1 white, 2 yellow, 3 blue, 4 red);
* flat: only cells within `max_height_m` of the local pavement height (white objects standing on the road are no
  marking); paint on movable objects (vehicles, machines, material), manholes and control point targets is cut away;
* every part is typed and vectorised with the TerraMark rules; the type is stored as the attribute `Typ`
  (IFC property set and DXF):

| Type (`Typ`) | TerraMark class | Rule |
|---|---|---|
| line (`Linie`) | Straight | band up to `band_max_width_m`: centre line (up to `line_max_width_m` with width, wider a rectangle) |
| dash (`Leitlinie`) | Straight | short thin band with a collinear neighbour `dash_gap_m` away |
| zebra (`Fussgängerstreifen`) | Straight | at least `zebra_min_stripes` parallel stripes |
| parking (`Parkfeld`) | Straight | at least `parking_min_lines` parallel thin lines (stall separators) |
| transverse (`Querlinie`) | Straight | single band perpendicular to the road (stop / give-way bar) |
| triangle (`Dreieck`) | Triangle | best triangle within `triangle_min_iou`, exactly 3 points |
| arrow (`Pfeil`) | Arrow | head wider than the shaft by `arrow_head_ratio` |
| rest (`Sonstige`) | Rest | other symbols / text, simplified outline |

* straight lines and rectangles within `parallel_snap_deg` of the road direction (nearest long road edge) or its
  perpendicular are snapped onto it;
* an ortho marking within `dedupe_m` of a class-82 point marking is dropped (the points win).

The class-82 point markings (`road marking`) come from the class refinement rule `road_markings`
([class_refine.md](class_refine.md), `samcloud/environment/road_paint.py`). They are traced in the full-resolution
cloud when the working cloud holds paint points, and written as surfaces: the DXF layer `S-MARK` is a polygon layer
in yellow (ACI 2, `min_area` 0.05 m²); a marking with holes keeps them.

The markings go through the existing builder (`build_civil_elements`): 7 mm above the final TIN, DXF `S-MARK`, IFC
annotation. The site step reports `markings.checks`: vertices below the road (must be 0) and markings outside the
pavement (must be 0). All keys and defaults: `DEFAULT_MARKINGS` in `samcloud/environment/ortho_markings.py`.

## Terrain at the walls (`terrain.wall_foot_settle`, `samcloud/outdoor_model/terrain.py`)

Before the buildings take their wall bottoms from the TIN, TIN vertices in the `band_m` (0.5 m) strip at a building
footprint that stand more than `spike_m` (0.3 m) above even the 90th percentile of the ground 0.5-3 m away are lowered
to the median of that ground. A raised strip narrower than the band is no terrain (wall foot, plinth or green-roof
edge cells in the DTM); a terrace or a slope reaches into the ring and stays. Pavement and step vertices are not
moved. Walls, terrain, curbs and markings of the run all follow the settled TIN, so no gap opens under a wall.

Site walls (retaining walls, garden walls) get their own rule (`terrain.ground_under_objects`, `cut_site_walls`
true, `site_wall_band_m` 1.5): the terrain triangles inside the wall footprints are cut away, and the terrain within
the band ends at the wall foot on the low side and continues at the measured ground level on the high side
(`settle_terrain_at_site_walls`). Dense measured ground that a thin wall only crosses (a terrace) is lowered by at most
5 cm. A site wall takes its thickness from both faces or from the crown; a wall seen from one side only gets a thin
body behind the measured face (`site.wall.view_thickness_m` 0.05, label "Mauer (Ansicht)", `Dicke_gemessen` false).
Fences bridge clear gaps of up to `site.fence.bridge_collinear_m` (10 m) when both ends point at each other at a similar
height and no building or wall stands in the gap.

## GPU

Only SAM3 (facade ortho windows, the existing photo detector) needs the GPU. Without one (no CUDA, too little free
memory, `SAMCLOUD_NO_GPU=1`) both switch off cleanly: the photo detector uses its cached labels only, the facade ortho
windows use the classic CPU detector. The facade orthos themselves, the markings and the terrain settle run on the CPU.
