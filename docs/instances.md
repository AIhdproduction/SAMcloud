# Object instances

Semantic classes say *what* a point is (furniture); instances say *which
object* it belongs to (chair 3). SAMcloud derives them from SAM3's instance
masks and stores them as a per-point `instance_id`. The code is in
`samcloud/engine/instances.py`; the masks come from `samcloud/engine/sam_labeler.py`
and `samcloud/engine/classify.py`.

## What gets an instance

- Only classes listed in `instance_classes` of `config/classes.json`:
  - indoor: furniture, appliances, sanitary fixtures, door, window, hvac,
    electrical, column, ceiling equipment;
  - outdoor: vehicle, construction machinery, tree, tree trunk, utility pole,
    traffic sign, manhole, column.
- Walls, floors and ceilings never get an instance. Points without one have
  `instance_id` 0.
- Points on AprilTag squares are excluded (`instance_id` 0), see
  [apriltag_scale.md](apriltag_scale.md).
- The feature is on by default (`classification.instances.enabled`) and is
  switched off with `--no-instances` on the pipeline or `enabled: false`. When it
  is off, no instance data is written.

## How instances are built

1. **Per view.** SAM3's instance head yields masks with a confidence. Masks
   below `query_threshold` or smaller than `min_mask_pixels` are dropped.
2. **Association in 3D.** Each mask is projected onto the dense points visible
   in that view. Two masks of the same class are linked when they share at
   least `min_shared_points` points and at least `merge_overlap` of the smaller
   mask. A point joins the object that wins by confidence-weighted votes, with at
   least `min_views` distinct views, at least half of the weight, and the same
   class as the point's final class. Each object is split into spatially
   connected pieces (`split_radius_m`) and pieces below `min_points` are dropped.
3. **Refinement** (`refine_instance_ids`):
   - labels are made canonical through `instance_label_aliases` ("casement
     window" becomes window);
   - cushion, pillow, blanket and mattress touching a bed or sofa join that bed
     or sofa;
   - objects of the same class and label with enough voxel contact are merged;
   - every object grows over connected unassigned points of its class by at
     most 0.6 m;
   - IDs are renumbered 1 to K by centroid and all metadata is recomputed.

   **Secondary layer.** The prompts in `instance_secondary` of
   `config/classes.json` (screens and the class ceiling equipment) compete and
   associate only among themselves, after the other objects. They take only
   free points, grow by at most 0.15 m, and get the IDs after the others, so
   these prompts do not change the other objects. An added object joins an
   existing one only when both are names of one family
   (`instance_label_votes`, for example screen and television), overlap and
   touch. Synonyms of a family count as one name when the label is chosen.
4. **Step 6 survival.** Step 6 changes the point set, so the IDs are set aside
   before it (`instances_source.npz`) and moved onto the final cloud by nearest
   neighbour within 5 cm, guarded by the class (`attach_instances`). Objects that
   end up below `min_points` are removed. The same snapshot pattern is used for
   fine terms (`samcloud/engine/fine_terms.py`). The snapshot also checks the
   metadata against the cloud: an ID that `instances.json` does not know, or whose
   recorded class covers less than 20 % of its points (a file of another run),
   takes class and label from the majority class of its points, and a bare number
   is never used as a label.
5. **Indoor cleanup** (`samcloud/engine/indoor_cleanup/`, section `indoor_cleanup`
   of `config/class_profiles.yml`, on by default, indoor only). At the end of step
   6, after the IDs are attached, three steps work on the instances; a failing
   step is reported and the run goes on:
   - `instance_sanity`: a furniture or appliance instance that only sits on a
     plain wall (a fake box) is dropped or relabelled as wall;
   - `instance_repair`: one instance becomes one object. The rules run in this
     order on furniture and appliances: *transient* (an instance that the photos
     show as a person, for example the operator of a 360 camera, share of its
     visible points on SAM person masks at least `person_share_min` 0.5 in at
     least `person_min_views` 2 views, loses its ID and its points become
     unknown; without photos or masks the rule is skipped), *split* (an instance
     too large for its label, for example a chair above 0.9 m, that falls apart
     into separate cores is split and each part is labelled by the fine terms of
     its points), *merge* (touching pieces of one table, desk or counter at the
     same top height become one instance), *complete* (floor-standing storage
     whose points stop high above the floor takes the unassigned points of its
     class below it) and *relabel* (the label follows a clear majority of fine
     terms within the same role, or a television standing on a desk becomes a
     monitor);
   - `instance_compactness`: an implausibly large hvac, ceiling equipment or
     electrical instance is shrunk or dissolved.
   Only the transient rule changes point classes; the other rules edit instance
   IDs and `instances.json`.

Settings: `instances` in `config/sam.yml` and `classification.instances` in a
project (see [configuration.md](configuration.md)); the cleanup steps in
`config/class_profiles.yml` (all parameters of `instance_repair`:
`samcloud/engine/indoor_cleanup/config.py`). To run the cleanup on finished
products: `python -m samcloud.engine.indoor_cleanup --help`.

## Products

| Product | Content |
|---|---|
| `products/classified/classified.ply` | vertex property `instance_id` (uint32) next to `fine_term` |
| `products/classified/instances.json` | `schema_version` and a list of instances: `id`, `class_id`, `class_name`, `label` (English, canonical), `label_index` (1, 2, ... per label, ordered by position), `point_count`, `centroid`, `bbox_min`, `bbox_max`, `view_count`, `confidence`, and `secondary: true` for objects of the secondary layer |
| `products/classified/screen_masks.json.gz` | per view the camera and the outlines of the screen and ceiling masks, used to measure screens that have almost no points |
| LAS export | extra dimension `instance_id` (uint32); `fine_term` (uint8) is written the same way |
| Potree viewer data | the viewer LAS stores the instance ID in `point_source_id` (16 bit; IDs above 65 535 are set to 0) and the fine term in `user_data` |
| `products/classified/instances_source.npz` (and a copy in `processing_cache/`) | snapshot set aside before step 6 and used by step 6 re-runs |

`classified_instances.ply` (one colour per instance) is written only when
`debug_ply` is on.

## Viewer

- Base colours stay as they are (RGB or class colours).
- Clicking a point of an instance opens a card with the German object name
  (`instance_labels_de`, for example *Sofa*, *Tisch*, *Stuhl*; with a number when
  several objects share the name), its class, and its point count. The whole
  object is shown in its original colours with a bounding box.
- If a point has no instance, the card falls back to the point's fine term or
  class.
- Endpoints: `GET /api/instances` (metadata with `label_de`) and
  `GET /api/instances/{id}/points` (the points of one instance, binary, at most
  200 000 points). Picking reads the instance ID from the Potree
  `point_source_id` attribute. The height filter hides points in the viewer
  through an invisible Potree clip box.

## DXF and orthophoto plans

- The point-cloud DXF reads `instance_id` from the classified LAS or PLY and
  `instances.json` next to it. Instance labels become text and block attributes
  (for example the `instance` attribute of the `FURNITURE` block); a change of
  `instances.json` or of the IDs marks cached previews as stale.
- The orthophoto clean plan rasterises the instance IDs
  (`instance_pc.npy`), names furniture and fixtures after their instance label
  (Regal, Tisch, Stuhl, Schrank), and builds sanitary blocks from instances.
  See [ortho_plan.md](ortho_plan.md).

## Limits

- Instance quality depends on SAM3: overlapping objects of the same label can
  merge, and a large object can fragment before refinement merges it.
- Small dark monitors and small ceiling fixtures often get too few points for
  an instance. A cloud classified before these prompts existed has none of
  them until it is reclassified.
- Fine terms come from a fixed vocabulary (`fine_terms` in `config/classes.json`);
  unknown objects fall back to their class.
- Viewer data only carries 16-bit IDs; in a project with more than 65 535
  instances, those above 65 535 are set to 0 (shown as no instance) in the
  viewer, and a warning is logged (the PLY and LAS keep 32 bit).
