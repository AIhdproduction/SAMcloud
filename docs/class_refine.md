# Class refinement rules (`config/class_refine.yml`)

`samcloud/engine/class_refine` is a relabel-only post-processing stage at the very end of workflow step 6. It runs
after the geometric refinement (`geometry.yml`), the indoor cleanup and the window filter, and before the 3D lines and
the LAS export (`pipeline._class_refine_stage`).

- Neighbouring stages (fixed order at the end of step 6): geometric refinement with the outdoor cleanup chain
  (`config/geometry.yml`, section `outdoor_cleanup`, on by default), the indoor cleanup chain (`config/class_profiles.yml`,
  section `indoor_cleanup`, on by default, includes the `instance_repair` step, see [instances.md](instances.md)), the window
  filter, then this stage, then the 3D line mapping.
- Earlier in step 6 outdoor clouds (drone, 360 outdoor) lose their weak parallel ghost layers above and below roofs and ground
  (`layer_cleanup` in `config/colmap.yml`, `samcloud/colmap/layer_cleanup.py`; skipped when the scale is unknown). That stage
  removes points; this one only relabels.
- It never adds, moves or deletes points, so it cannot create extra point layers at walls ("no double-thick walls").
- Surface classes only take points that lie in their local plane.
- Points that were never classified (id 255) are never touched.
- A failing rule is recorded in the report and skipped; the rest of the stage still runs.
- A failing stage leaves the product as it was.
- Outdoor runs for georeferenced clouds and for unreferenced models (360 degree or standard camera) levelled to gravity
  (`reports/gravity_alignment.json`, z is up). An unreferenced cloud with a known scale (`settings.scale`, AprilTag,
  DXF scale) or an **estimated** one ([scale_estimate.md](scale_estimate.md)) is converted to metres first; with an
  unknown scale the stage is skipped (`class_refine: {skipped: scale unknown}`), because every threshold is in metres.
  The geometric refinement (`geometry.yml`) of such a model gets the same units (`--units-per-metre`) and is skipped
  for an unknown scale (`pipeline._geometry_refinement_possible`). Indoor coordinates are divided by `units_per_metre` first.

The rules are adapted from the **Metashape AI Classifier** (same author, own code; no third-party code and no model
weights were taken over). They are extended with data that only SAMcloud has:

- multi-view SAM votes from `classified_scores.npz`: `win1..3_class` / `win1..3_views` and `top2_class`;
- a terrain model, plus a local *support surface* that also contains roofs;
- voxel PCA features;
- component and superpoint-like votes over connected objects.

Report: `reports/class_refine_report.json`. It holds the changed points and the class transitions per rule.
Summary key: `class_refine`.

## Shared models

| Key | Meaning |
|---|---|
| `outdoor.terrain` | Height above ground (HAG): progressive morphological filter (PMF) on the terrain classes of the input labels. In 2 m cells without any terrain-class point, `fallback_classes` (low vegetation) stand in (Metashape: fallback terrain nodes). The PMF is steeper than in `geometry.yml` (`slope 0.7`, `max_threshold_m 30`) so hilly sites keep their slopes. On a hilly drone project, ground points more than 2 m above the model dropped from 0.97 % to 0.05 %. |
| `outdoor.support` | Height above the local support surface: lowest surface of terrain, low vegetation and flat roofs (normal_z ≥ 0.8), opened with a 3 m window. Vegetation on a roof (green roof) is low above its support, not a 20 m tree. |
| `indoor.floor` | Height above the floor: morphologically opened low-percentile floor raster. Skipped when the opened floor spans more than `max_level_span_m` (several storeys). |
| `features` | Voxel PCA per point (`normal_z`, `planarity`, `linearity`, `roughness`); outdoor 0.3 m, indoor 0.1 m. |
| `evidence.min_views` | SAM views a class must win (`win1..3`) to count as multi-view evidence. |
| `green_index_min` | Excess green (2G−R−B)/(R+G+B) above which a point looks green. |

## Rules (fixed order)

Run order outdoors (`OUTDOOR_RULES` in `rules.py`): `ground_lift`, `raised_vegetation`, `vegetation_split`, `tree_whole`,
`vegetation_on_terrain`, `roof`, `facade`, `stairs`, `surface_regions`, `surface_fine`, `surface_islands`, `surface_mixed`,
`spikes`, `islands`, `road_markings`. Indoors: `floor_objects`, `orientation`, `islands`. The R numbers below name the rules; they
are not the run order.

### Outdoor

**R1 `ground_lift`** (default on)
- Ground, road and sidewalk points 0.3–2.5 m above the terrain are grouped into connected components.
- Green or multi-view vegetation evidence → low vegetation (tree from 2 m): a shrub counted as ground.
- Otherwise the point follows the SAM alternative or the neighbour majority among the recipients.
- `building` only with SAM evidence.
- Flat non-green plateaus of 25 m² or more (terraces, ramps) are left alone.
- `shrub`: a raised component is a woody / leafy volume when at least 2 of 4 signs hold: rough top (≥ 30 % of
  the points with roughness ≥ 3 cm), green (mean ExG ≥ 0.02), SAM vegetation views (≥ 20 % of the points), see-through
  (in the interior cells ≥ 30 % of the points lie ≥ 0.3 m above the lowest point of the cell: gaps between leaves);
  one of them must be green or SAM vegetation (rough, see-through material piles stay material).
  Such a component becomes low vegetation even when it is wide and flat on top (trimmed hedge, shrub strip at a
  facade); it is never kept as a plateau. Its vertical, planar, non-green side (a raised planter) → outdoor wall.
  Without the volume labelled ground the terrain runs underneath it (no plateau in the TIN).
- Origin: Metashape "ground height outliers" (local plane, 0.15 m offset, then unclassified).

**R1b `raised_vegetation`** (default on)
- A wide trimmed hedge survives the windows of the terrain filter, so its flat top lies at "terrain level" and R3 / R9
  painted it ground.
- Terrain-level surface points (|HAG| ≤ 0.5 m) → 0.25 m cells (median height) → smooth patches (neighbour step
  < 0.15 m). A patch of 1–500 m² is raised when ≥ 60 % of the 2-cell ring around it lies ≥ 0.4 m lower. The test is
  local: slopes and terraces of a hilly site are no raised patches.
- Raised patch + shrub votes of R1 (rough, green, SAM vegetation, see-through) → low vegetation. R3 and R9 leave
  these points alone. A raised paved terrace (no vegetation signs) stays.

**R2 `vegetation_split`** (default on). Works per connected vegetation object, using the height above the support surface.
- Object below 2.0 m → shrub/hedge. Its tree labels become low vegetation.
- Taller object:
  - low-vegetation points from 2.0 m up become tree (crown);
  - tree points below 0.5 m that are not trunk become low vegetation (undergrowth);
  - trunk = thin (≤ 4 cells of 0.5 m), vertical (normal_z ≤ 0.4), non-green column 0.3–3 m high with at least 1 m vertical extent → `tree trunk`.
- Origin: Metashape "vegetation split by height above DTM" (low below 0.45 m, tree from 0.55 m, per point).

- The height of an object is that of its raised part (points ≥ `low_max_hag`, at least `min_raised_points`): a lawn linked to a tree
  no longer pulls the 98th percentile of the whole component under 2 m (on an unreferenced 360 test project all 211k tree points
  became low vegetation before; now 89k stay tree, the 36k trunk points stay trunk, and only the grass skirt below 0.5 m goes to low vegetation).
  A component only counts as a tree when at least `min_tree_points` (8) of its raised points are ≥ `shrub_max_height_m` and they make up at least
  `min_tree_share` (10 %) of them: the rim of a green roof (12 of 348 points above 2 m) stays low vegetation, a thin sparse tree (25 of 120) stays a tree.
  Alternatively the tall points count when their median reaches `shrub_max_height_m + min_crown_rise_m` (1.0 m): a crown 3–6 m over a dense hedge (e.g. 80 of 1000 raised points) is a tree although its share is below 10 %.

**R2b `tree_whole`** (default on, `rules_trees.py`): a whole tree is tree.
- Low-vegetation points that stand ≥ 0.5 m above the support, lie in a 0.5 m column under a crown (tree point ≥ 2 m, crown columns grown by one cell)
  at most `gap_m` (1.0 m) under the crown base of that column, and are connected to the crown through vegetation points (0.3 m voxels) become tree. The trunk class stays.
- The grass skirt (< 0.5 m) and undergrowth separated from the crown by a larger gap stay low vegetation.
- Measured on a drone test project (already refined product, low vegetation under crowns: share of the vegetation points 0.5 m up in the crown columns): 12.97 % → 3.81 %.

**R3 `vegetation_on_terrain`** (default **on**): a mowed lawn / meadow is ground
- Low vegetation at terrain level (|height above terrain| ≤ 0.3 m; green roofs stay low vegetation) that lies at most 0.3 m above the lowest surface point (2 % quantile of ground, road, sidewalk and low vegetation) of its 0.5 m cell → ground.
- Green roofs stay low vegetation: the candidate must lie at most 1.5 m above the terrain of the pavement alone (`max_strict_hag`, `strict_terrain_classes`: road, sidewalk, curb, manhole; pavement never lies on a roof, while the fallback terrain model lies on a large green roof and the input often calls roof parts ground; moss and sedum roofs lie 3–8 m up), and nothing inside a building outline (building points ≥ 0.5 m up, walls included, closed and filled) or within 1 m of it is relabelled (`building_min_hag`, `building_margin_cells`; also keeps the wall-foot strips). Shortcut: a lawn courtyard enclosed by buildings stays low vegetation.
- Not when a raised vegetation volume stands in the cell or in the 8 cells around it: ≥ 10 vegetation points 0.3–2.5 m above that lowest surface. So hedges, shrubs and raised planting (R1) keep low vegetation, including their low skirt. Tree crowns above 2.5 m do not block the lawn under the tree.
- The terrain step takes the low envelope of the lawn cells (`terrain.lawn_ground_percentile`: 5 instead of 20), so the terrain lies at the soil, not on the grass tops. Marking lawn cells also by green ground points (lawn made ground by R3) is opt-in (`terrain.lawn_min_excess_green`, e.g. 0.05): on a drone test project it made one building worse (facade_straight 0.938 → 0.855).
- Measured on three drone projects: 35 %, 12 % and 0.5 % of the low vegetation became ground; the salt-and-pepper share went 1.70 → 1.63 %, 2.31 → 2.06 % and 1.91 → 1.92 % (the last project has lawns that were mostly ground already and many green roofs).
- `bare`: flat (voxel normal_z ≥ 0.9), non-green (ExG < 0.02) low vegetation at terrain level is paving or soil:
  ground also next to a hedge (blocked cells) and at the wall foot (building margin, not inside the outline). R9 then
  decides ground / sidewalk by area, colour and SAM. R1b hedge tops are never candidates.

**R4 `roof`** (default on)
- Building outline: closed 0.5 m raster of roof-like building points (normal_z ≥ 0.42 = 65°) at least 2 m above the terrain, with holes filled.
- Roof height per cell is the median.
- A terrain-class candidate inside the outline within 0.5 m of the roof surface → building. So is one connected to roof points through a chain of roof-like points (open roof edges).
- Vegetation sources are opt-in. They are then only taken when non-green and without vegetation evidence.
- `all_classes`: every other class on the roof surface (inside the outline, roof normal, ≤ 0.5 m from the
  roof height) → building: steel / manhole / material scatter on tiled roofs. Green or SAM-vegetation points (green
  roofs, overhanging crowns) and `keep_classes` (power line, pole, sign, vehicle, machinery, fence) stay.
  A window stays only as a coherent window area (window share ≥ 20 % per 0.25 m cell, ≥ 0.5 m²) that looks like glass
  (median roughness ≤ 0.7 × roof) or like a hole (point density ≤ 0.25 × roof); the whole area becomes window,
  scattered window points become building.
- Origin: Metashape "Refine roof filtering" (outline, plane check, elevated check, open edges connected to a building seed).

**R5 `facade`** (default on)
- Vertical (normal_z ≤ 0.35), planar (planarity ≥ 0.3), non-green unknown/terrain points at least 0.5 m above ground, inside the dilated facade cells and their height range → building, outdoor wall or window (neighbour majority).
- Object sources (construction material) are opt-in and then need SAM evidence for a facade class in at least one view.
- Origin: Metashape "per-class geometry review" (facade planes).

**R8 `stairs`** (default on)
- The outdoor stair detector (`outdoor_model.stairs.detect_stairs`, the same evidence gates as the IfcStair export:
  ≥ 3 equal risers of 0.12–0.20 m, treads 0.25–0.40 m, flat treads, 0.6–6 m wide) runs on the lowest surface of the
  ground-like points (2 cm voxels) plus the SAM `stairs` points.
- Points of an accepted flight within 0.12 m of the step model (foot + risers passed × riser height, flights joined
  across landings) → `stairs`.
- `solid`: ground-like points inside the stair solid (above the foot, below the step surface: riser faces,
  nosings, noisy treads) → `stairs` too; green vegetation there stays.
- `passes: 2`: one candidate cluster can hold two flights of a long stair; the detector keeps the dominant one.
  A second pass on the points outside the found footprints finds the other flight (on a test project: the lower
  10 risers of a 26-riser stair).
- Landings: two flights that continue each other (direction within 10°, gap ≤ 4 m, upper foot within 0.5 m of
  the lower top) are one stair; the ground-like points of the landing between them (at the landing level) → `stairs`. Switch: `landings`.
- Handrails: components of vegetation / unknown / material points 0.6–1.3 m above the step model within 0.6 m of
  the flight, at least 1 m long, parallel to the climbing direction (≤ 25°) and thin (half-width ≤ 0.12 m) or linear
  → `fence` (the outdoor class set has no railing class).
- The stairs class feeds the outdoor IfcStair / S-STAIR export (`docs/outdoor_stairs.md`).

**R9 `surface_regions`** (default on): ground, low vegetation, road and sidewalk per area, not per point.
- Terrain-level points (|height above terrain| ≤ 0.3 m) vote per 0.25 m cell: their labels plus 0.5 × the SAM
  multi-view class.
- A Potts MRF (iterated conditional modes, 8-neighbourhood, 15 iterations) smooths the votes. The pairwise weight
  falls off with the colour difference of the cells (the ortho colours, σ 50 RGB units) and with their height
  difference (σ 5 cm: curbs, steps); curb cells are barriers. Edges therefore follow curbs and colour edges.
- `point_refine`: the cell vote gives every point of a 25 cm cell the cell's class, so edges were
  tile-shaped. Points in the edge cells (one cell around a class change) are decided again per point: Potts MRF on
  the kNN graph (9 neighbours within 0.2 m, iterated conditional modes). Unary: distance to the mean colour and height
  of each class's pure cells within 3 cells (ortho colour, curb step), small pulls to the own label, the SAM evidence
  and the cell vote. Pairwise weight (smoothness 2.0) drops across colour and height edges. Only classes present
  around the cell compete. Unary terms and kNN weights are computed in blocks of `block_points` (500k) points; the class
  references are kept only for the cells holding edge points (bounded memory, identical labels). Smoothness on a drone test project (salt-and-pepper / edge_blockiness before this step 1.72 % / 0.69):
  0.5 → 2.00 % / 0.18, 1.0 → 1.85 % / 0.21, 2.0 → 1.71 % / 0.23.
- Regions smaller than 3 m² join the class around them. Opt-in `keep_evidence_share` keeps a small region whose
  points mostly have SAM multi-view evidence for it; measured worse on a drone test project (0.6: 2.38 %, 0.9: 2.06 %,
  off: 1.96 % pavement salt-and-pepper), so off: flat patches are no objects, raised objects never enter this rule.
- Foreign classes lying flat at terrain level (tree, material, unknown with |HAG| ≤ 0.15 m, normal_z ≥ 0.8 and no
  own multi-view evidence: leaves or noise on a path) take the area's class. Raised objects (bench, bin, car) are
  above `foreign_max_hag` and keep their class.
- Measured on a drone test project (pavement salt-and-pepper, before → after this rule): σ 30 / smoothness 0.8 / 1 m² 2.44 %;
  σ 50 / 1.5 / 2 m² 2.02 %; σ 50 / 1.5 / 3 m² (default) 1.95 %.

**R9c `surface_islands`** (default on, `rules_surface.py`): speckles inside a larger surface take the surrounding class.
- Terrain-level surface points vote per 0.1 m cell (labels + 0.5 × SAM multi-view class); an 8-connected region of one class smaller than 1.5 m² is an island candidate.
- It joins the surrounding class when ≥ 60 % of its border lies in that one class, **no geometry change supports it** (mean height within 4 cm of the surroundings, no curb) and **the images do not** (< 50 % of its points with multi-view SAM evidence for its own class, mean colour within 45 RGB units of the surroundings). A gravel patch in a lawn, a raised bed or a patch the images agree with keeps its class.
- Two passes. Relabel only: no point layer is created.

**R9e `surface_fine`** (default on, `rules_surface.py`): the surface classes are decided per point on a neighbour graph, with point colour as evidence.
- R9 decides on 0.25 m cells, and its Potts MRF on a grid pulls edges onto cell / axis directions (measured `edge_blockiness` 0.28 → 0.57 on an unreferenced 360 project). R9e re-decides the terrain-level surface points afterwards.
- One representative per 3 cm cell carries the votes (labels + 0.5 × SAM multi-view class plus the neighbours' votes), mean height and mean colour. Colour and height are averaged over the neighbours (2 passes).
- Per class a **colour model** (mean and spread of the averaged colour of its pure representatives) gives a colour cost: grass green, gravel grey, soil brown (`colour_weight` 0.6). It is the per-point colour evidence next to the votes.
- Potts MRF over the 32 nearest neighbours within 0.5 m (iterated conditional modes, random halves): the pairwise weight falls across colour (σ 40 RGB) and height (σ 4 cm) edges and is zero at curbs. Plus a pull towards the class that holds the surroundings (0.6 m, `region_weight` 1.0). The graph is isotropic, so edges follow colour and height edges, not raster cells.
- Measured on an unreferenced 360 test project after R9: `edge_blockiness` 0.57 → 0.33, SAM agreement 0.932 → 0.945, salt-and-pepper 9.7 → 10.2 % (pavement 20.9 → 19.3 %). The salt-and-pepper share does not reach 5 %: even a perfect 0.5 m majority of the R9 result has 8.1 % (the mixed grass / gravel strip has no edge of its own), and a wider smoothing only removes real small areas.

- `surface_fine` and `surface_islands` are on for every project, **drone projects included** (deliberate): on drohne_v3_land `surface_fine` changes 8,724 and `surface_islands` 963 of 4.6 M points, the surface metrics stay as they were.

**R9d `surface_mixed`** (default **off**, `rules_surface.py`): a speckled area is one area, on a grid.
- Inside an area whose class has the plurality (≥ 50 % of the votes in the 3 × 3 neighbourhood of 0.25 m cells) the points of the other surface classes take that class unless the heights of the neighbourhood span more than 8 cm or a curb is near. Boundary cells without a plurality keep their votes.
- Measured on an unreferenced 360 test project (after R9): salt-and-pepper 12.4 % → 11.2 %, SAM agreement −0.6 pp (window 1, plurality 0.5); plurality 0.7 only 0.16 pp. Wider windows (2 cells) helped less (−0.3 pp).

**R6 `spikes`** (default on)
- Points more than 1.5 m below the terrain → unknown. Structures are excluded: building, wall, stairs, window and similar.
- So are isolated single points: a 0.25 m voxel with one point and no occupied neighbour.
- Origin: Metashape cluster filter (only the true outliers; the rest is R7).

**R7 `islands`** (default on)
- Same-class components (0.2 m link) with fewer than 30 points take the neighbour majority.
- Thin classes are protected: pole, sign, power line, fence, curb, manhole, trunk and window.
- Origin: Metashape per-class isolated / unclustered filter.

**R10 `road_markings`** (default on, last outdoor rule, `samcloud/environment/road_paint.py`): paint on hard surfaces becomes `road marking` (class 82).
- Source classes: ground, road, sidewalk, path, parking, sealed terrain. Needs the class `road marking` and point colours, else the rule is skipped.
- A colour and surface filter finds white, yellow, blue and red paint on neutral pavement in 4 cm cells (`cell_m`): flat (≤ `max_height_m` 0.08 m), clearly lighter or more vivid than the local pavement (`white_k`, `white_floor`), smooth surroundings (`max_texture`, `max_halo_texture`: paving joints and gravel are no paint), stripe- or blob-shaped (`min_blob_solidity`), at least `min_area_m2` (0.05 m²).
- It recovers paint after the island cleanup (R7), which would otherwise merge thin paint into the pavement. The DXF layer `S-MARK` draws the class as yellow surfaces.

### Indoor

**I1 `floor_objects`** (default on)
- Floor-labelled points at least 0.1 m above the floor level are grouped into connected objects.
- Each object takes the majority of its SAM evidence and neighbour classes: furniture, appliances, construction material, sanitary, stairs or wall.
- Example: a table top labelled floor joins the table legs.

**I2 `orientation`** (default **off**)
- Horizontal planar wall points at floor level → floor.
- Vertical planar floor points above 0.3 m → wall, when there is wall support.
- Why off: on an office recording `wall_multilayer_share` rose by 0.13 pp, while a flat recording improved.

**I3 `islands`** (default on)
- Same-class components (5 cm link) with fewer than 40 points take the neighbour majority.
- Wall, floor and ceiling only take an island that lies in their local plane (≤ 3 cm, PCA of 24 neighbours within 0.3 m). No off-plane fragment is glued onto a wall.

## Measuring

```
python -m samcloud.engine.class_refine --input <copy>/classified.ply --scores <copy>/classified_scores.npz.gz \
    --class-set outdoor --metrics before_after.json [--superpoints] [--rules roof] [--overrides '{...}']
```

The CLI never touches its inputs. Metrics (`metrics.py`, same reference geometry for before and after):

- **Height plausibility** per class above terrain, support or floor.
- **`terrain_above_0_3m_share`**: shrubs and objects counted as ground.
- **`terrain_on_roof_share`**, **`building_flat_at_ground_share`**, **`unknown_share`**.
- **`vegetation_in_terrain_share`**.
- **Tree and low-vegetation height shares** (`tree_below_0_5m_share`, `low_vegetation_above_2_5m_share`).
- **Voxel purity** and **superpoint purity**: Felzenszwalb superpoints as in the superpoint vote.
- **Small-component share**.
- **SAM agreement**: the label won at least one view.
- **Outdoor area coherence**, on the terrain-level ground / low vegetation / road / sidewalk points:
  - `salt_pepper_share` (and `salt_pepper_pavement_share` where the local majority is road or sidewalk): share of
    points whose class differs from the majority within 0.5 m; target below 2 % in pavement areas;
  - `edge_m_per_m2` (and per class): class boundary length per surface area of the 0.25 m majority raster;
  - `region_purity` / `region_purity_pavement`: majority share inside the connected regions of that raster (drops a
    little with the point-level edges, because edge cells are now mixed on purpose);
  - `edge_blockiness`: share of the class-edge length that runs in straight x / y pieces of at least 0.25 m
    on a 5 cm majority raster; tile-shaped areas give a high share, edges along colour / height edges a low one.
- **`stairs_foreign_share`**: share of the points inside the detected stair solids that are not stairs.
- **`roof_foreign_share`**: share of the roof-surface points that are not building (green roofs count).
- **`vegetation_as_ground_points` / `_share` **: terrain-class points 0.3–3 m above the terrain inside raised
  vegetation volumes (green, seen as vegetation by SAM, or next to raised vegetation points in the input).
- **Indoor only**:
  - `floor_above_0_1m_share`;
  - wall/floor orientation shares;
  - wall layers: per 0.5 m wall voxel, p90−p10 distance to the voxel plane; `wall_multilayer_share` is the share with more than 5 cm, the "double-thick walls" check.
