# Scale estimate for unreferenced projects (`samcloud/core/scale_estimate.py`)

A project without georeference, AprilTag, DXF scale or `settings.scale` has an arbitrary cloud unit. Everything in metres
(10 m cut, class and geometry rules, DXF / IFC lengths) needs it, so the pipeline **estimates** it when nothing better exists.

Hints (each gives *cloud units per metre*; z must be up, i.e. `reports/gravity_alignment.json` exists):

| Hint | Measured | Prior |
|---|---|---|
| `camera height` | registered camera centres minus the median ground height (ground / road / sidewalk, indoor: floor) around them; median over cameras, dropped when the cameras differ by more than 25 % | 1.75 m (1.6 .. 1.9) |
| `automobile length` / `height` | largest automobile instance (oriented extent of its points; without instances the largest connected vehicle-class cluster), outdoor | 4.5 m / 1.5 m |
| `door height` | median of the door instances (indoor) | 2.05 m |
| `storey height` | floor to ceiling (indoor) | 2.5 m |

Rule: the estimate is taken only when **at least two independent sources** (camera, automobile, door, storey; length and height
of one automobile count once) agree within +-15 % of their median and out-number the sources that disagree. Otherwise the scale
stays **unknown** (no cut, no class / geometry rules in metres). Result: `reports/scale_estimate.json` with all hints, the used
ones, the outliers and `relative_uncertainty` (spread of the agreeing hints, at least 9 %). It is re-estimated when the sparse
model, the instances or the gravity report change.

`metric_scale_decision` returns it last (`source` "estimated", `estimated` true) after every real evidence (setting, DXF scale,
control points, georeference, AprilTag, GPS): evidence always wins, an existing estimate is then ignored.

Where it arrives: `unreferenced_frame` (`units_per_metre`, `scale_source` "ESTIMATED scale, not measured: ...", `scale_estimated`,
`scale_uncertainty`) -> environment load step (points in metres, 10 m camera hull, `environment_report.json`
`coordinate_system`, note "ESTIMATED SCALE"), IFC property set `SAMcloud_Frame` (`UnitsPerMetre`, `ScaleSource`, `ScaleEstimated`,
`ScaleUncertainty`), DXF (`$INSUNITS` metres, extra X-NOTE text "SCALE ESTIMATED"), step 6: class refinement (outdoor, unreferenced:
only with a known or estimated scale, coordinates divided by it) and the geometric refinement (`--units-per-metre`).

Scope: the estimate is produced and used for **outdoor** unreferenced projects only (`ensure_estimate` does nothing for indoor).
`metric_scale_decision` ignores it unless called with `with_estimate=True` (environment frame, 10 m cut, step 6, lines3d units,
report density), so indoor plans (`plan_scale`, storey-height heuristic) and every other caller are unchanged. The geometric
refinement of an unreferenced model runs for the outdoor class set only. Report outputs that rest on an estimate carry
`scale_estimated` / `scale_uncertainty` (processing metrics `dense`, lines3d `frame.units`, environment report) or a warning (protocol).
