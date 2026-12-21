# Outdoor buildings: outline, facades, roof details

How the drone / outdoor chain models a building (step `buildings` of `samcloud/drone/run_environment.py`, modules in
`samcloud/buildings/`). All values live in the `buildings:` block of `config/drone_outdoor.yaml`
(see [configuration.md](configuration.md)); every part below has an `enabled` key. Related pages:
[roof forms](roof_forms.md), [green roofs](green_roof.md), [facade orthophotos and windows](facade_ortho.md),
[outdoor attributes](outdoor_attributes.md).

## Outline and walls

| Part | Module / key | What it does |
|---|---|---|
| Facade outline | `facade_footprint.py`, `buildings.footprint.method: facade_arrangement` (default) | The footprint is the union of cells of a line arrangement. The lines are the vertical facade traces found in the dense cloud (regularised to the dominant directions) plus, where no facade was measured, regularised roof-outline edges. Each cell is labelled inside / outside with a graph cut (occupancy against unsupported outline length), so walls stand on the facade points, the roof overhang stays outside, and corners are real line intersections. `method: facades` keeps the previous facade-intersection / roof-outline method. |
| Per-building choice | `reconstruct.py` | With `facade_arrangement` the building is also built with the previous method; the model whose walls fit the facade points clearly better (roof not worse, plausible, not open below) is kept. A tie keeps the previous method. |
| Facade inset and roof overhang | `overhang.py`, `buildings.facade_inset` (on) | The roof outline from the DSM includes the overhang (eaves, verges). For every outline edge the offset of the facade behind it is measured from vertical points below the eaves; walls move onto the measured facade and the band between facade and roof outline becomes a roof slab (`soffit_thickness_m`, 0.2 m assumed). Edges without a measurable facade keep their wall on the roof outline. |
| Outline clean-up | `outline_clean.py`, `buildings.outline_clean` | Drops collinear vertices, merges nearly collinear edges (kinks), decides every corner chain between a sharp corner and a real arc (circle fit against the two lines, measured facade points as evidence), makes corners near 90 degrees exactly rectangular, and snaps an outline that is a rectangle to that rectangle. Arcs are rebuilt as uniform facets and drawn as true arcs in the DXF; close calls become AI review candidates. Steps are kept only while the outline stays valid and the shift stays small (`max_mean_shift_m`, `max_shift_m`, `max_fit_increase_m`). |
| Corner photos | `corner_photos.py` | For an undecided corner the SAM label rasters of the oriented photos vote sharp vs. arc: the point between the two models is projected into every view that sees the corner. At least 2 consistent views decide. Only label rasters and cameras are read, no GPU. |
| Straight roof edges | `straighten.py`, `buildings.straighten` (on) | Replaces the raster staircase of roof steps, ridges, hips, valleys and (optionally, `straighten_outline`) the outline by a few straight lines. Ridges / hips / valleys become the exact plane intersection, step and outline pieces snap to the building directions when they still fit, and regions keep sharing the same vertices (watertight). Chains that move too far or cost accuracy (`max_rmse_increase_m`) fall back to finer fits. |
| Split instances | `roof_closure.py`, `buildings.roof_closure` | Two instances whose footprints touch and whose DSM runs across their common boundary without a height step (one continuous roof) are merged, so no hole opens between two outlines. Roofless regions that are not lower than the roof around them stay roof (`absorb_roofless`), and measured roof parts without facade points at least `extend_min_width_m` wide join the outline (`extend_to_roof`). |
| Walls on the terrain | `buildings.base` | Wall bottoms follow the terrain at each outline vertex (`mode: terrain`) and end `embed_m` below it. |
| Roof slabs | `buildings.roof_slabs` (on) | In the IFC every roof face is its own `IfcSlab` ROOF under the `IfcRoof`. |
| Roof planes | `buildings.roof` (`max_planes` 40, `min_plane_area_m2` 4) | The DSM roof is fitted with up to `max_planes` planes per building (the search stops earlier when the rest is below `min_plane_area_m2`). A small region next to a plane takes the plane that fits it best, not the longest neighbour. A measured roof face with an own plane that lies clearly off every neighbour plane (median more than 0.35 m, `min_step_m` of the partition step) is a roof part of its own (lower roof, gable side, flat bit of a mansard) and is not generalised away; only protrusions without an own plane (chimneys, vents, boxes) are. |

## Eaves and parapets

`eaves.py` (`buildings.eaves`, on; needs the facade inset) measures the wall top of every facade edge: vertical facade points
on the facade line, the upper quantile of their height per 0.5 m bin. Where a flat or gently sloped roof ends in a parapet
(Attika), a raised fascia or an upstand that lies above the fitted roof plane, the edge gets a parapet. With
`parapet_mode: element` (default) a parapet is its own `IfcWall` with predefined type PARAPET on the roof edge (DXF layer
`S-BLDG-PARP`, outline at the parapet top); the decision is made per edge and kept consistent per building
(`parapet_majority`, `parapet_hysteresis`), unmeasured parapets use `default_parapet_width_m`. With `parapet_mode: raise` the
roof mesh is raised in the band instead. Where the wall ends clearly deeper under an overhang than the assumed slab thickness,
the overhang soffit moves down to the wall top (deep fascia). Quality checks: `outdoor.parapet_consistent`,
`outdoor.parapet_present`.

## Roof details

All of these are found on the DSM raster of one building (generic rules, no project constants) and are generalised out of the
roof planes, so the roof stays clean.

| Detail | Module / key | Rule | IFC / DXF |
|---|---|---|---|
| Beams (girders, purlins) | `roof_beams.py`, `buildings.beams` | Long narrow raised strips: `min_height_m` .. `max_height_m` above a level roof, at most `max_width_m` wide, at least `min_aspect` times longer than wide, flat on top, not following the roof outline (a parapet stays roof). Collinear runs of one height join across a gap without measured roof (`merge_gap_m`). The DSM cells are lowered to the roof below. | `IfcBeam`; DXF `S-BLDG-BEAM` |
| Chimneys and flue pipes | `chimneys.py`, `buildings.chimneys` (defaults in code) | Compact top-hat blobs between `min_height_m` and `max_height_m` above the roof, at least `edge_m` inside the outline, with vertical sides (a dormer widens out), at most `max_count` per building. A blob up to `pipe_max_m` wide is a round pipe, otherwise a rotated rectangle. With `facade_pipes` thin vertical pipes running up outside a facade are found too (strict gate). The base is the lowest roof under the body. | `IfcChimney` (column body); DXF `S-BLDG-CHIM` |
| Roof windows | `skylights.py`, `buildings.skylights` (defaults in code) | Compact rectangles of upward-facing window-class points inside the outline (`min_points`, sides 0.4-3 m, `min_fill`). Glass often returns no points, so the same rectangles are also found as enclosed gaps of the DSM ringed by one roof plane. Each gets centre, size, rotation and the plane normal. | `IfcWindow` SKYLIGHT (thin glazing body on the roof surface); DXF `S-BLDG-SKYL` |
| Canopies (Vordach) | `canopies.py`, `buildings.canopies` | Thin roof slabs projecting from a facade over free space: DSM cells 2-6.5 m above the terrain within `max_projection_m` of the roof outline, touching the building over `min_touch_m`, with a building / roof / steel top (no trees, vehicles, material, stairs), one thin plane, and free space below (no wall along the free edges, ground seen below or supports standing there). `open_parts` turns building parts that are open underneath (walkway roofs) into canopies. A region without proof of the free space is only a candidate for the AI review and is not modelled. A converted free-standing open building keeps its measured roof (levels, gables, superstructures); only its walls end at the underside, at least 0.2 m below the roof above them. Without roof faces the flat slab of the measured top is used. | `IfcSlab` ROOF "Vordach"; supports as `IfcColumn` only where measured; DXF `S-BLDG-CANP` (dashed), `S-BLDG-COLS` |

## Openings

Windows and doors come from a facade grid (`openings.method: grid`: window points, holes in the facade point cloud and wall
piers; edges snap to measured 3D lines in the facade plane, `openings.line_snap`), from SAM3 labels on rectified original
photos (`openings.photo`, on) and from the facade orthophotos ([facade_ortho.md](facade_ortho.md)). With `openings.regularize`
repeated sizes snap to one size, rows share sill and lintel, stacked windows share their edges and doors stand on the terrain.
