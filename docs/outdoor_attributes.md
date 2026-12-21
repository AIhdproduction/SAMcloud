# Outdoor attributes in IFC and DXF

## Trees
Measured per tree (`samcloud/environment/vegetation.py::detect_trees`, built in `samcloud/outdoor_model/vegetation.py`):

| Value | How | Source |
|---|---|---|
| trunk position | mean of the trunk points (class tree trunk), else the crown centre | MEASURED / ESTIMATED |
| trunk diameter | circle fit at 0.5–1.6 m (`vegetation.trunk.band_m`, strict gates), or when several height slices agree (`vegetation.trunk.multi_band`: a circle fit per 0.3 m slice from 0.3 to 2.5 m, median of the slices within 25 % of the median, at least 3 slices) → robust estimate from the trunk points 0.3–2.5 m (Kasa fit or 2 × p80 radius, at most crown / 3) → allometric crown / 22 (0.08–1 m) | MEASURED / ESTIMATED / ASSUMED |
| crown base, crown height, total height | crown shape fit (upper envelope), p99 top above the TIN | MEASURED (ASSUMED without a fit) |
| trunk height | terrain → crown base | as crown base |
| crown diameter, crown width x / y | 12-sector p98 extent; p2–p98 extent along x / y | MEASURED |
| crown shape | sphere / ellipsoid / cone / umbrella / cylinder | MEASURED / ASSUMED |

IFC `SAMcloud_Tree` (all lengths in metres): `Kategorie`, `Gesamthoehe_m`, `Stammhoehe_m`, `Kronenansatzhoehe_m`,
`Kronenansatz_LN02`, `Kronenhoehe_m`, `Kronendurchmesser_m`, `Kronenbreite_X_m`/`_Y_m`, `Stammdurchmesser_m` (always a
number now; `StammGemessen` and `Quelle_Stammdurchmesser` say how it was obtained), `Kronenform`, `Quelle_*` per value
(MEASURED / ESTIMATED / ASSUMED / MANUAL), `Plausibel` and `Plausibilitaet` (trunk 0.05–2 m, crown ≥ trunk,
trunk + crown height = total height). The IFC body (trunk cylinder, crown) is built from the same numbers; the check
`outdoor.tree_attributes_complete` compares them within 2 cm.

DXF `S-TREE`: TREE insert (crown circle, labels KRONE / STAMM / HOEHE; an estimated trunk reads `STAMM=~0.23 m`) with
the attributes `HEIGHT, CROWN_DIA, TRUNK_DIA, TRUNK_H, CROWN_H, CROWN_BASE, CROWN_W_X, CROWN_W_Y, SHAPE, TRUNK_SRC,
CROWN_SRC, CATEGORY`, and a TREE_STEM circle to scale for every tree. QA rule 21 compares crown, height, trunk diameter,
trunk height and crown height IFC = DXF (1 cm).

## Shrubs and hedges
There is no separate point class: shrubs are *low vegetation*. Low vegetation standing `vegetation.shrub_raised_m`
(0.5–3 m) above the ground model becomes a shrub / hedge volume (`ShrubElement`, IFC `IfcGeographicElement` "Busch"):
a dome-shaped body (no prism) scaled to the outline's length and width, pset `SAMcloud_Shrub` with `Hoehe_m`,
`Breite_m`, `Laenge_m`, `Grundflaeche_m2`, `Volumen_m3` (of the dome), position. With `vegetation.shrub_lower_terrain: true`
the terrain step also lowers the ground model under these points; it is off by default (on a test project it improved `outdoor.vegetation_in_tin` only slightly, cost facades and windows of one building and failed QA rule 18). DXF `S-SHRUB`: outline, SHRUB insert with
label `Gebüsch h=…` and the attributes `HEIGHT, WIDTH, LENGTH, AREA`.

## Every model attribute in IFC and DXF
`samcloud/outdoor_model/attributes.py` maps every attribute of every outdoor element type (params, evidence, status) to
its IFC properties and the important ones to the DXF. Outdoor walls, windows, doors and site furniture get
`SAMcloud_<Category>` psets with units (`write_outdoor_attribute_supplement`; indoor scenes are untouched). Every tagged
DXF entity carries the element's important attributes as XDATA `SAMCLOUD_ATTR` (`KEY=value`, metres).
`outdoor.export_attributes_complete` reads the written `outdoor.ifc` / `outdoor.dxf` and reports per element type the
covered and missing attributes; walls that only host openings (`evidence.host_only`) are helpers, not exported objects.

## Site walls, fences, kerbs and markings
- **Site wall thickness** (`site.wall` in `config/drone_outdoor.yaml`, `samcloud/outdoor_model/site_walls.py`): a wall with face
  points on both sides, or a measured crown, gets its measured thickness (`evidence.thickness_source` = `measured`, IFC
  `SAMcloud_SiteWall.Dicke_gemessen` true). A wall seen from one side only (the ground behind it reaches its top) gets a thin
  body of `view_thickness_m` (0.05 m) behind the measured face: `Dicke_gemessen` false, `Modell` "Ansichtsflaeche
  (Rueckseite nicht sichtbar)", the DXF label reads "Mauer (Ansicht)" and the XDATA carries `Dicke_gemessen`.
- **Fences** continue across clear gaps of up to `site.fence.bridge_collinear_m` (10 m) when both ends point at each other at a
  similar height and no building, site wall, door, window or roof stands in the gap (`obstacle_classes`).
- **Kerbs**: `S-CURB` keeps the axis. Where 3D edge pairs or a cross section of the road and pavement points measure the kerb,
  the top edge (Oberkante) is drawn on `S-CURB-OK` and the bottom edge (Unterkante) on `S-CURB-UK` over that stretch; short
  runs (under 0.5 m) and unmeasured gaps keep the axis (`curb.edge_bridge_m` and `curb.edge_min_run_m`, code defaults 2 m and 0.5 m).
- **Road markings** are closed surfaces (`MarkingElement` with `holes`, IFC `IfcAnnotation` "Markierung", `Flaeche_m2` is the
  area minus the holes), DXF layer `S-MARK` in yellow.

## Terrain
`outdoor.tin_slivers`: share of needle / sliver triangles (smallest angle < 1°) outside the vertical step faces, passes
at ≤ 0.2 %.

Holes of the final ground surface (`terrain.holes`, `samcloud/terrain/holes.py`): holes smaller than `small_area_m2` (4 m²)
are always closed. Holes whose tall points (more than `tall_m` = 2 m above the rim) are mostly building classes
(`building_share` 0.4) stay open, the building covers them. Holes with many tall points that are neither vehicles, vegetation
nor building (at least `structure_min_area_m2`, `structure_min_tall_share`, `structure_min_density`) stay open and are
marked as *structure candidates* (terrain parameter `structure_candidates`, DXF annotation on layer `S-ANNO-PRUEFEN`) instead of covering a possible
building with terrain. Every other hole up to `max_close_area_m2` (400 m²: vehicles, vegetation, low objects, no data) is closed
with terrain triangles that reuse the TIN vertices of the rim.

Terrain at buildings: ground cells inside building footprints (plus a band around the walls) and under shrubs are
re-interpolated from the surrounding ground, so wall-foot, green-roof and shrub points never pull the terrain up a wall
(`terrain.ground_under_objects`, `samcloud/terrain/footprints.py`); the scene step cuts the terrain triangles at the final
footprints. TIN vertices of a raised strip along a wall are settled by `terrain.wall_foot_settle`
(see [facade_ortho.md](facade_ortho.md), section "Terrain at the walls"). Beside site walls the terrain ends at the wall foot
on the low side and continues at the ground level on the high side (`terrain.ground_under_objects.cut_site_walls`,
`site_wall_band_m` 1.5 m); measured dense ground that a wall only crosses is lowered by at most 5 cm.

Raised terraces and ramps that the ground filter smoothed away come back into the DTM (`terrain.raised_ground`,
`restore_raised_ground` in `samcloud/terrain/clean.py`): dense, flat ground-class points 0.25-2.5 m above the DTM in areas of
at least 2 m² and 3 cells width (wall crowns and kerbs are no terrace).

## Survey-plan labels and layers
`samcloud/outdoor_model/labels.py` (`dxf.labels.enabled`, on by default) writes the plan labels of the outdoor DXF in the
app language: buildings (number, ridge / eave height or one roof height for a flat roof), pavement type (road, sidewalk,
path), site walls and fences (`h=<m>`) and curbs (measured reveal). Labels are on their own layers (`S-BLDG-TEXT`,
`S-PAVE-TEXT`, `S-WALL-TEXT`, `S-FENC-TEXT`, `S-CURB-TEXT`), never overlap each other or the tree / manhole symbols,
and the text is also stored on the element as the IFC property `Beschriftung` (`dxf.labels.ifc_property`).

Layer names and colours of every category are defined once in `config/outdoor_style.yaml` and shared by the IFC, the DXF
and the IFC viewer of the app (loader `samcloud/outdoor_model/style.py`): for example `S-TOPO-TIN` terrain, `S-PAVE` road,
`S-WALK` sidewalk, `S-CURB` curb, `S-BLDG` walls, `S-BLDG-ROOF` roof, `S-BLDG-PARP` parapets, `S-BLDG-WIND` / `S-BLDG-DOOR`,
`S-WALL` / `S-FENC`, `S-TREE` / `S-SHRUB`, `S-MANH` manholes, `S-MARK` markings (yellow surfaces), `S-STAIR` stairs; the kerb edge layers `S-CURB-OK` / `S-CURB-UK` are listed in `config/dxf_layers.yaml`. Categories with
`ifc: false` (roof edge, contours, spot heights, boundary) exist in the DXF only. Elements added by the AI assistant that no
other builder draws (building parts, site furniture) go to `S-BLDG-PART` / `S-SITE-FURN` with their outline, name and height
text (`samcloud/outdoor_model/custom.py`). Every DXF entity carries the element id, IFC class and IFC GlobalId as XDATA
`SAMCLOUD` (`samcloud/outdoor_model/element_ids.py`), so the DXF = IFC check can match entities without geometric guessing.
