# Green roofs count as roof

Maintainer decision: planted roofs are roofs. On flat-roofed buildings many points labelled "low vegetation" (LAS 3) are
planted roof surface. Without this step they would count as vegetation for the checks and feed the terrain.

## What counts as green roof

Points of the classes 3 (low vegetation), 4 (medium vegetation) and 94 (shrub), never trees (5), that

1. lie inside the building outline plus `buildings.green_roof.buffer_m` (0.5 m),
2. are at least `min_above_ground_m` (2 m) above the terrain (lawn beside the building is not),
3. form flat cells (`cell_m` 0.5 m, p5..p95 height within `max_cell_spread_m` 0.6 m; a shrub or tree crown is not flat),
4. are at the height of the measured roof points of the building next to the cell (`roof_band_m` 1 m within
   `reference_radius_m` 3 m; so inclined roofs work too), or continue such a cell (neighbour height step <= `grow_step_m`),
   or form a large flat patch (`min_patch_m2`, `min_patch_inside`) inside the outline when no roof point is near.

Implementation: `samcloud/buildings/green_roof.py` (`find_green_roof`). Switch: `buildings.green_roof.enabled`.

Before this step the class refinement already keeps planted roofs as low vegetation: vegetation heights are measured above the
local support surface (which contains flat roofs), and a roof rim with only a few points over 2 m is no tree
(`vegetation_split.min_tree_points`, `min_tree_share`, [class_refine.md](class_refine.md), R2).

## Where it acts

| Place | Effect |
|---|---|
| `samcloud/buildings/reconstruct.py` | Record in `BuildingModel.heights["green_roof"]`. Only with `green_roof.reconstruct: true` (default `false`) the green points are also roof points of the reconstruction (outline extension without DSM, roof planes of the point-cloud path): measured on a test project this bent facades and lowered the facade straightness, window count and roof-hole scores, so by default the measured roof points shape the building and the green roof is found, marked and counted on top. |
| `samcloud/assistant/quality/outdoor_geometry.py` | `outdoor.roof_holes`: the roof points that decide whether a gap is a real opening include the green roof. A roof gap with a planted surface is a missing roof; a gap without it stays an opening. |
| `samcloud/terrain/green_roof.py`, `_step_terrain` | green roof points do not feed the lawn ground. Only with `green_roof.terrain_lower: true` (default `false`) the terrain cells of a green roof reaching beyond the instance footprint are also re-interpolated like footprint cells (`samcloud/terrain/footprints.py` handles the cells inside the footprints). |
| `_step_buildings` (`apply_green_roof`) | contract for IFC / DXF, below. |

## Contract for IFC / DXF writers

`BuildingElement.evidence["green_roof"]` (only when the building has a green roof, area > `min_area_m2`):

```
{"area_m2": float, "share": float 0..1 (of the roof area of the mesh), "points": int,
 "polygons": [[[x, y], ...], ...],   # outer rings, local XY, clipped to the roof of the mesh
 "holes": [[[x, y], ...], ...]}      # inner rings
```

For every group in `params.roof_slabs` (`id`, `faces`, `area_m2`, `slope_deg`): when at least `slab_share` (0.5) of its plan
area is green roof, `slab["green"] = True` and `slab["green_share"] = float`. Slabs that are not mostly green get no key.
`roof_slabs` exists when `buildings.roof_slabs.enabled`; without it `evidence["green_roof"]["polygons"]` carries the outlines.

## Not changed

The vegetation detection (`samcloud/environment/vegetation.py`) is not touched; low vegetation (3) is never a tree.
