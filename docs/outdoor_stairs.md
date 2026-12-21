# Outdoor stairs

Flights of steps in the outdoor chain are measured from the point cloud and written to the outdoor IFC (`IfcStair` with
`IfcStairFlight`) and to the outdoor DXF (layer `S-STAIR`). A stair is **only reported with evidence**; an uncertain
candidate is dropped (class-105 clusters that fail are listed in the QA entries with the reason).

Module: `samcloud/outdoor_model/stairs.py`, hooked into `_step_site` of `samcloud/drone/run_environment.py`
(`outputs["stairs"] = {"count": n, "from_points": ..., "from_terrain": ..., "candidates": ..., "rejected": ...}`).
Configuration: block `stairs:` of `config/drone_outdoor.yaml` (see [configuration.md](configuration.md)).

## Detection

Two candidate sources feed the same analysis (the class `stairs` itself is improved before by the class refinement rule `stairs`,
R8 in [class_refine.md](class_refine.md), which runs the same detector on the ground-like points and also labels landings and
solid riser faces; handrails along a flight become `fence`):

* **points** - clusters of the point class `stairs` (LAS 105, `stairs.stair_class`). The ground-like classes
  (`stairs.context_classes`) around the cluster supply the level at the foot and on top of the flight.
* **terrain** - ground points whose 5 cm height raster has neighbouring cells differing by 0.08-0.30 m (riser-sized
  edges): stepped slopes without a stairs class. A terrain candidate that overlaps a points stair is dropped.

Analysis of one candidate:

1. The climbing direction is the gradient of the candidate surface, refined (+-20 deg) to the angle with the least
   height scatter per 2.5 cm bin along it.
2. The median height profile (2.5 cm bins) is cut into plateaus (treads) and jumps (risers); every riser position is
   fitted to the raw points.
3. Evidence gates (all configurable, defaults in brackets): at least `min_risers` consecutive risers of the same
   sign (3), each riser within `riser_m` (0.12-0.20 m), each tread between two risers within `tread_m`
   (0.25-0.40 m), risers consistent within `riser_std_m` (0.025 m), treads within `tread_std_m` (0.04 m), flat treads
   (`plateau_flat_m` 0.06 m; stairs measured from drone photos scatter 3-6 cm), width >= `min_width_m` (0.6 m; the contiguous 10 cm columns that climb the whole
   flight), >= `min_points` (60) supporting points.
4. A ramp (uniform slope), a single curb edge or random noise has no such riser sequence and gives **no** stair.

A descending profile is turned round: the stair always climbs in its direction and starts at the foot of the first
riser.

## Result

`StairElement` (`StairParams`: foot position `start`, `direction` in degrees, `base_offset` = foot height, `width`,
`step_count` = number of risers, `riser_height`, `tread_length`), all parameters `MEASURED`,
`evidence = {"outdoor": True, "points": n, "riser_std_m": ..., "tread_std_m": ..., "source": "points" | "terrain"}`.
Ids are stable (uuid5 of the foot position on a 25 cm grid), so a GlobalId survives a recompute.

A flight of `n` risers has `n - 1` treads between them; the foot level is the ground before the first riser and the
last riser arrives at the top level.

## IFC

`write_stairs` (`samcloud/bim/core/ifc/stairs.py`) writes an outdoor stair (`evidence.outdoor`) without a storey: the
`IfcStair` is contained in the `IfcSite`, its base height is absolute (`base_offset`), flights are aggregated as for
indoor stairs. Indoor stairs are unchanged. Property set `SAMcloud_Stair`:

| Property | Meaning |
|---|---|
| `Stufenanzahl` | risers (Steigungen) |
| `Auftritte_Anzahl` | treads between the risers |
| `Steigung_m`, `Auftritt_m` | riser height, tread length |
| `Breite_m`, `Lauflaenge_m`, `Hoehe_m` | width, run length, total rise |
| `Laufrichtung_Grad` | climbing direction, counter-clockwise from east |
| `Fusshoehe_LN02` | height of the foot |
| `Nasenueberstand_m`, `Podestdicke_m` | nosing overhang, landing thickness (model values) |
| `LV95_E`, `LV95_N` | foot of the first riser |
| `Layer` | `S-STAIR` |

`Source` and `Points` stand in `SAMcloud_Herkunft` like for every outdoor product; quantities in `Qto_SAMcloud_Stair`.

## DXF

Layer `S-STAIR` (LV95), every entity tagged with the element id / IFC class / GlobalId (`element_ids.tag_element`):
closed outline (LWPOLYLINE), one LINE per tread front edge, the walking line (LINE) uphill with an arrow head (two
LINEs) and a TEXT label ("Treppe 5 Stg. 17/30 cm" / "Stairs 5 risers 17/30 cm", template `stair_label` in
`samcloud/app/locales/{de,en}/dxf_labels.json`).

The DXF = IFC count (`qa_cad.count_consistency`, rule `15_count_stair`) counts the closed outlines on `S-STAIR`
against the `IfcStair` products.
