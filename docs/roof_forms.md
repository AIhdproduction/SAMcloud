# Roof forms from the building mesh

`samcloud/buildings/roof_form.py`, switched by `buildings.roof_form` in `config/drone_outdoor.yaml` (on by default, CPU only). Other building parts (outline, eaves and parapets, chimneys, roof windows, beams, canopies) are in [outdoor_buildings.md](outdoor_buildings.md).

## Mesh
- Input: the classified points of one building (building, roof and green-roof classes after [class refinement](class_refine.md)).
- Poisson surface (open3d) on a 0.1 m voxel grid. Normals point up on the roof and away from the building centre on the walls.
- Cleanup:
  - Vertices with the lowest 2 % Poisson density are dropped.
  - Every vertex farther than `fill_max_m` (0.6 m) from a measured point is dropped. Holes up to about 1.2 m close; nothing is invented over unmeasured space.
- Then Taubin smoothing (10 iterations) and quadric decimation to about one triangle per 0.08 m² (at most 60 000).
- TSDF from the COLMAP depth maps (`samcloud/colmap/surface_fusion.py`) is the indoor fusion. Outdoors the mesh is built from the classified cloud. An optional outdoor depth model (surface fusion and depth fill for drone / outdoor 360 projects) exists as `dense_reconstruction.outdoor_depth` in `config/colmap.yml`; it is off by default.

## Recognition
1. Planar segments: region growing over shared edges. A face joins while its normal stays within 12° of the segment and its centre within 0.15 m of the segment plane.
2. Roof faces: upward faces (pitch at most 65°) at least 1.5 m above the ground, inside the outline.
3. Dormers come first. A dormer is a face of 1–40 m², at most a third of its host, that stands at least 0.3 m out of a larger sloped face:
   - shed dormer: same downhill direction, at least 5° flatter;
   - gable dormer: two faces falling across the host.
   - Width is taken along the host eave, height above the host plane.
4. Barrel: the horizontal parts of the face normals share one direction (the cylinder axis is the smallest eigenvector). The cross-section is a circle arc: RMSE at most 0.1 m, span at least 30°, no planar face covering more than 35 %.
5. Flat: all main faces flatter than 5°.
   - Levels: steps larger than 0.5 m.
   - Attic storey / setback: an upper level with a step of at least 2 m (otherwise a superstructure), whose edge lies on median at least 1 m inside the outline.
   - Parapet: along the outline, the highest mesh roof 0.1–0.6 m inside is compared with the median 1.2–2.5 m inside. A raise of 0.15–1.5 m on at least 30 % of the edge counts as a parapet. Thickness is the width over half the raise.
6. Pitched roof parts, largest face first:
   - a face plus the touching face that falls the opposite way: gable;
   - touching faces across both: hip ends, which make a hip roof;
   - a touching face falling the same way but 15° steeper or flatter: mansard;
   - a face alone: mono-pitch.
   The form is the type of the largest part. `params.parts` lists all parts.
7. Rules:
   - Pitches must be 0–60°.
   - Each part gets one axis: gable faces exactly opposite, hip ends square to them, so the ridge is horizontal. The axis is snapped to the building axis within `axis_snap_deg`. The building axis comes from the roof faces; the outline axis is used when they agree within 5°.
   - One pitch per part where both sides measure it (`symmetry_deg`).
8. Confidence = share of the coherent roof faces (segments of at least 2 m²) the form explains × exp(−residual / 0.15 m).

## BIM roof
- A pitched or barrel form with confidence ≥ `min_confidence` (0.6) becomes idealised `RoofPlane`s:
  - Each is fitted on the DSM points of its mesh face.
  - The measured RANSAC planes it explains are replaced; all others (dormers, annexes) stay as measured.
  - A barrel becomes `barrel_facets` chords of the fitted circle.
- Each rule (snapped direction, shared pitch) is applied only when it costs at most 1 cm RMSE.
- The planes go into the unchanged roof builder (`partition_from_raster` + `extrude_lod22`), so the LoD2 mesh, the roof slabs, the DXF and the IFC come from the same building blocks as before.
- The form roof replaces the DSM-plane roof only when:
  - its roof RMSE and p90 against the DSM are at most `fit_tolerance_m` (2 cm) worse, or
  - the DSM planes gave no valid LoD2 roof (it then replaces the LoD1 fallback).
- Otherwise, and for flat roofs (also those with several levels, `flat_multi`), the existing route stays. `heights["roof_form"]` records the form, the parameters, `applied` and the reason.
- Dormer roof faces become their own IfcSlab ROOF with ObjectType `Gaube` and the Pset value `Gaubentyp` (Schleppgaube / Giebelgaube).
- The building gets `Dachform` and `Dachform_Konfidenz`.

## Check `outdoor.roof_form_fit`
Per building, the vertical deviation of the BIM roof from the mesh roof on 0.5 m cells (RMSE, p90), measured at reconstruction. It passes at p90 ≤ 0.2 m and scores 0 at 0.6 m.
