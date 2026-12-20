# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The rule table of the quality score: id, titles (de/en), weight and the Definition-of-Done line of every check.

The same table feeds :func:`samcloud.assistant.quality.goal_spec` (prompt text) and the scorecard, so the goal the
agent reads and the score it is measured with can never drift apart.  Weights are relative importance; the score is the
weighted mean of the evaluated checks.

Every check belongs to one of two headline groups (P1c, 2026-12-02): ``realism`` (the model measured against the point
cloud and the photos: does it look like what was scanned?) and ``hygiene`` (formal CAD / BIM rules: closed outlines,
names, labels, exports).  Both are reported separately; clean formalities can never hide geometric errors.
"""

from __future__ import annotations

from dataclasses import dataclass


REALISM = "realism"
HYGIENE = "hygiene"
GROUPS = (REALISM, HYGIENE)


@dataclass(frozen=True)
class CheckSpec:
    id: str
    title_de: str
    title_en: str
    weight: float
    goal: str  # one line of the Definition of Done (English)
    group: str = HYGIENE  # REALISM (cloud + photos) | HYGIENE (formal checks)


INDOOR_SPECS: tuple[CheckSpec, ...] = (
    CheckSpec("indoor.extent", "Alles innerhalb des Geschosses", "All geometry inside the storey", 3.0,
              "No vertex of a room, wall, opening or furniture lies more than 2 m outside the storey's walls (a far vertex "
              "is a broken edit: repair that outline)."),
    CheckSpec("indoor.outline_clean", "Saubere Umrisse", "Clean outlines", 2.0,
              "Room outlines are valid polygons without needle spikes, self-intersections or sliver rooms."),
    CheckSpec("indoor.floor_closed", "Boden überall geschlossen", "Floor closed everywhere", 2.0,
              "Every room is fully covered by the floor slab (coverage >= 98 %)."),
    CheckSpec("indoor.ceiling_closed", "Decke überall geschlossen", "Ceiling closed everywhere", 2.0,
              "Every room is fully covered by its ceiling (>= 95 %) at a plausible height (1.9-6 m above its floor), and the "
              "ceilings close the whole storey including the wall heads (<= 0.5 % of the floor slab open), as built."),
    CheckSpec("indoor.walls_to_ceiling", "Wände bis zur Decke", "Walls reach the ceiling", 1.5,
              "Walls run floor to ceiling unless measured as low walls; no wall sticks out above the ceiling."),
    CheckSpec("indoor.wall_geometry", "Wände gerade, Dicke plausibel", "Walls straight, plausible thickness", 1.0,
              "Every wall is straight (its centreline deviates < 5 cm from the line between its ends) and has a plausible "
              "thickness (0.05-0.80 m; exterior walls >= 0.10 m)."),
    CheckSpec("indoor.rooms_enclosed", "Räume geschlossen", "Rooms enclosed", 2.0,
              "Each room outline is closed by walls or openings: no unbounded gap longer than 1 m (behind furniture the "
              "wall usually continues)."),
    CheckSpec("indoor.room_names", "Raumnamen DE + EN", "Room names German + English", 1.5,
              "Every room has a specific German name and an English name (not empty, not 'Raum'/'Room'/an id)."),
    CheckSpec("indoor.room_name_fits", "Raumname passt zum Inhalt", "Room name fits its content", 1.0,
              "The name matches the content: kitchen = stove/sink/kitchen units, bath = WC/shower/tub/basin, WC = toilet, "
              "bedroom = bed; a room with a tub, WC or stove carries that name."),
    CheckSpec("indoor.openings_in_walls", "Öffnungen in Wänden", "Openings sit in walls", 1.5,
              "Every door, window and passage has an existing host wall and lies inside it over its full width."),
    CheckSpec("indoor.doors_connect", "Türen verbinden Räume", "Doors connect spaces", 1.0,
              "Every door/passage connects two different rooms or a room and the outside."),
    CheckSpec("indoor.windows_exterior", "Fenster in Aussenwänden", "Windows in exterior walls", 1.0,
              "Every window sits in an exterior wall (one side is outside all rooms)."),
    CheckSpec("indoor.furniture_clear_of_walls", "Möbel nicht in Wänden", "Furniture clear of walls", 1.0,
              "No furniture footprint cuts into a wall (overlap <= 10 % of its footprint)."),
    CheckSpec("indoor.furniture_heights", "Möbelhöhen plausibel", "Plausible furniture heights", 1.0,
              "Furniture heights fit the type (table ~0.75 m, bed 0.3-1.4 m, upper cabinet below the ceiling ...); "
              "nothing reaches above the ceiling."),
    CheckSpec("indoor.walls_no_duplicates", "Keine doppelten Wände", "No duplicate walls", 1.0,
              "No two walls overlap on the same line (duplicates are merged or deleted)."),
    CheckSpec("indoor.walls_no_stubs", "Keine Wandstummel", "No wall stubs", 0.5,
              "No tiny orphan wall pieces (< 0.6 m and touching nothing, or < 0.25 m)."),
    CheckSpec("indoor.dxf_labels", "DXF-Beschriftung", "DXF labels", 1.0,
              "The DXF labels every room (name + area), door and window, in the current UI language."),
    CheckSpec("indoor.ifc_valid", "IFC gültig", "IFC valid", 1.5,
              "The IFC export validates: 0 EXPRESS findings, 0 IDS failures, plan and IFC counts agree."),
    # v2 (2026-11-29): checks that measure the model against the point cloud and against itself
    CheckSpec("indoor.facade_alignment", "Fassade in einer Flucht", "Facade pieces aligned", 2.5,
              "Exterior wall pieces of one facade (with windows) share one inner face line: no offset of 5-45 cm that the wall "
              "points do not show and no skewed connector between parallel pieces; behind curtains take the line of the "
              "window/glass plane and the measured neighbours.", group=REALISM),
    CheckSpec("indoor.wall_face_fit", "Wandflächen auf den Punkten", "Wall faces on the points", 2.0,
              "Every visible wall face lies on the measured wall points (within 7 cm); a misplaced wall is moved to its face, "
              "furniture is not pushed out of a wrong wall.", group=REALISM),
    CheckSpec("indoor.furniture_overlap", "Keine Überlagerungen", "No overlapping objects", 1.5,
              "No two furniture objects overlap in plan and height (allowed: top on base, sink/hob in the top, chair under "
              "the table, device on the desk); no object exists twice."),
    CheckSpec("indoor.kitchen_plausible", "Küche plausibel", "Kitchen plausible", 2.0,
              "Kitchen base units 0.75-0.97 m high and 0.40-0.72 m deep, worktops on top at 0.80-1.00 m, a bar is one raised "
              "top (0.95-1.20 m), one top per surface, nothing reaches into a wall.", group=REALISM),
    CheckSpec("indoor.cloud_coverage", "Punktwolke abgedeckt", "Point cloud covered", 1.0,
              "Every measured cluster of wall, door/window or loose furniture points inside the rooms is modelled, or "
              "dismissed as clutter/reflection.", group=REALISM),
    CheckSpec("indoor.missing_furniture", "Keine fehlenden Möbel", "No missing furniture", 2.0,
              "Every furniture instance of the point cloud inside the rooms (desk, chair, washing machine, shelf ...) has a "
              "furniture element, or is dismissed as clutter/reflection.", group=REALISM),
    CheckSpec("indoor.dxf_ifc_match", "DXF = IFC", "DXF matches IFC", 2.5,
              "The DXF and the IFC show the same elements: same place and size, the DXF height label equals the IFC height, "
              "same type, no DXF leftovers of deleted objects, every door/window has its DXF symbol."),
    CheckSpec("indoor.shape_fidelity", "Formen wie gebaut", "Shapes as built", 1.0,
              "Round objects are drawn round, slanted ones slanted (as the points show), and no outline is a raster "
              "staircase.", group=REALISM),
    # P1c (2026-12-02): realism against the photos and the missing point-cloud measures
    CheckSpec("indoor.photo_depth", "Tiefe wie im Foto", "Depth matches the photos", 3.0,
              "Seen from every camera, walls, furniture and ceilings lie on the measured depth (within 5 cm + 2 %); "
              "an offset that several photos agree on is moved.", group=REALISM),
    CheckSpec("indoor.photo_edges", "Kanten wie im Foto", "Edges match the photos", 2.0,
              "Model edges lie on parallel photo edges (direction-matched); a systematic offset seen in several photos "
              "is corrected.", group=REALISM),
    CheckSpec("indoor.photo_silhouette", "Umriss wie im Foto", "Silhouettes match the photos", 2.0,
              "Walls, floor, ceiling, openings and furniture cover the same image areas as the photo labels.",
              group=REALISM),
    CheckSpec("indoor.seen_empty", "Nichts im leeren Raum", "Nothing in seen-empty space", 2.5,
              "No element stands where the cameras see through it (free space): such an element is wrong or too big.",
              group=REALISM),
    CheckSpec("indoor.furniture_fit", "Möbel auf den Punkten", "Furniture fits its points", 2.0,
              "Every furniture / kitchen element matches its classified points: footprint, top height and front depth "
              "(the measured values, not type defaults).", group=REALISM),
    CheckSpec("indoor.opening_fit", "Öffnungen auf den Punkten", "Openings fit their points", 1.5,
              "Doors and windows sit where their points or the wall holes are: position, width, sill and head.",
              group=REALISM),
    # C3 (2026-12-02): the built 3D wall shell is closed
    CheckSpec("indoor.walls_closed_3d", "Wände in 3D geschlossen", "Walls closed in 3D", 1.5,
              "In the IFC model the walls meet flush at every corner and junction (no slit, no piece stopping short, no "
              "crack between parallel layers), run from the floor up to the ceiling next to them and no wall stands in an "
              "opening: the doors, windows and passages are the only voids."),
)

OUTDOOR_SPECS: tuple[CheckSpec, ...] = (
    CheckSpec("outdoor.surface_under_vehicles", "Belag unter Fahrzeugen durchgehend", "Surface continues under vehicles", 3.0,
              "Road, pavement or terrain continues under every parked vehicle or movable object: no hole in the ground "
              "surface under a car footprint (>= 95 % covered)."),
    CheckSpec("outdoor.surface_no_holes", "Gelände ohne Löcher", "Ground surface without holes", 1.5,
              "Terrain + pavements form one closed surface; the only openings are building footprints."),
    CheckSpec("outdoor.labels", "Beschriftung vollständig", "Labels complete", 2.0,
              "The DXF labels every building (number + height), tree, manhole, fence, site wall, measured curb and pavement "
              "area (road / sidewalk / path)."),
    CheckSpec("outdoor.roof_edges_straight", "Gerade Dachkanten", "Straight roof edges", 2.0,
              "Roof edges, ridges, eaves and steps are long straight lines like swissBUILDINGS3D, no raster staircase "
              "(many short ~90 degree zig-zag edges)."),
    CheckSpec("outdoor.no_phantoms", "Keine Phantomobjekte", "No phantom objects", 1.5,
              "No fences or curbs on roofs (unless marked as railing) and no objects without supporting points.", group=REALISM),
    CheckSpec("outdoor.no_duplicates", "Keine Duplikate", "No duplicates", 1.0,
              "No two curbs, fences or site walls lie on top of each other."),
    CheckSpec("outdoor.no_degenerate", "Keine entarteten Objekte", "No degenerate objects", 1.5,
              "No zero-area pavement, no NaN or huge extents, no building without roof or with an implausible height."),
    CheckSpec("outdoor.qa_cad", "CAD-QA bestanden", "CAD QA passed", 1.5,
              "Every rule of the CAD QA report (qa_cad_report.json) passes."),
    # v2 (2026-11-29): checks that measure the model against the point cloud
    CheckSpec("outdoor.roof_fit", "Dächer auf den Punkten", "Roofs fit the points", 2.5,
              "Every roof lies on its roof points (within 0.5 m on >= 90 % of the footprint): complex roofs get several faces "
              "(flat parts plus gable), roof structures and girders are modelled, canopies (roof points outside the footprint) "
              "belong to the building.", group=REALISM),
    CheckSpec("outdoor.building_closed_bottom", "Gebäude unten geschlossen", "Buildings closed at the bottom", 1.5,
              "Every building is a closed solid: a bottom face covers its footprint, no open edges at the base."),
    CheckSpec("outdoor.facade_windows", "Fenster in den Fassaden", "Windows in the facades", 1.5,
              "Where the points show windows on a facade (window class), the building has modelled windows there "
              "(IfcWindow in the facade, window rectangles on the facade line in the DXF).", group=REALISM),
    CheckSpec("outdoor.fence_continuity", "Zäune durchgehend", "Fences continuous", 1.0,
              "A fence runs like a real fence: its bottom follows the ground (no gap under it while the top continues) and "
              "no gap between two pieces of one fence line where the fence points continue.", group=REALISM),
    CheckSpec("outdoor.pavement_boundary_fit", "Belagsgrenzen passen", "Surface boundaries fit", 1.5,
              "Road, sidewalk, path and terrain areas follow their classified points (boundaries where the classes change, "
              "smooth lines, no zig-zag); photos decide where the classes are unsure.", group=REALISM),
    # P1c (2026-12-02): realism against the photos and the missing point-cloud measures
    CheckSpec("outdoor.photo_depth", "Tiefe wie im Foto", "Depth matches the photos", 3.0,
              "Seen from every drone photo, roofs, facades, fences and walls lie on the measured depth; an offset that "
              "several photos agree on is moved.", group=REALISM),
    CheckSpec("outdoor.photo_edges", "Kanten wie im Foto", "Edges match the photos", 2.0,
              "Roof edges, windows, fences and road edges lie on parallel photo edges; a systematic offset seen in "
              "several photos is corrected.", group=REALISM),
    CheckSpec("outdoor.photo_silhouette", "Umriss wie im Foto", "Silhouettes match the photos", 2.0,
              "Buildings, windows, fences and walls cover the same image areas as the photo labels (a window on a blank "
              "facade does not).", group=REALISM),
    CheckSpec("outdoor.seen_empty", "Nichts im leeren Raum", "Nothing in seen-empty space", 2.0,
              "No element stands where the cameras see through it (free space).", group=REALISM),
    CheckSpec("outdoor.facade_fit", "Fassaden auf den Punkten", "Facades fit the wall points", 2.0,
              "Every facade face lies on its vertical wall points (median offset <= 10 cm).", group=REALISM),
    CheckSpec("outdoor.roof_fit_strict", "Dächer genau", "Roofs exact", 2.5,
              "Roof faces including the eaves lie within 12 cm (p90) and 15 cm RMSE of the roof points.", group=REALISM),
    CheckSpec("outdoor.object_point_fit", "Objekte auf den Punkten", "Objects fit their points", 1.5,
              "Curbs, manholes and trees sit on their classified points (position, tree height).", group=REALISM),
    # 2026-12-06: clean building and terrain geometry for every roof type and capture (drone, 360 degree outside)
    CheckSpec("outdoor.roof_holes", "Dächer geschlossen", "Roofs closed", 2.5,
              "Every roof is closed inside its building outline (flat, gable, hip, shed or mixed): no hole, notch or slot "
              "where roof points exist; a gap is closed with close_roof (it joins the neighbouring roof face), never with a "
              "proxy body.", group=REALISM),
    # 2026-12-08: multi-level roofs and parapets
    CheckSpec("outdoor.roof_slab_overlap", "Dachflächen ohne Überlappung", "Roof slabs without overlap", 2.0,
              "The roof slabs of a building tile its roof: their summed area is at most 1.05 x the roof outline area "
              "(no slab over another level; rebuild_building with roof flat_multi keeps the levels apart)."),
    # 2026-12-08: roof forms from the building mesh
    CheckSpec("outdoor.roof_form_fit", "Dach wie das Mesh", "Roof fits the building mesh", 1.5,
              "Every BIM roof lies within 20 cm (p90) of the roof of its building mesh (Poisson surface of the building "
              "points); the roof form (flat, gable, hip, mono-pitch, mansard, barrel) drives clean roof faces.", group=REALISM),
    CheckSpec("outdoor.roof_above_points", "Dach nicht über den Punkten", "Roof not above its points", 2.0,
              "At most 5 % of a roof lies more than 0.3 m above its roof points (a lower roof level or step is not merged "
              "into a higher one); parapet tops do not count as roof.", group=REALISM),
    CheckSpec("outdoor.parapet_present", "Brüstungen vorhanden", "Parapets present", 1.5,
              "Every flat-roof edge whose points show a parapet (roof edge band raised >= 0.15 m above the roof) has a "
              "modelled parapet on the corrected roof level (set_parapet).", group=REALISM),
    CheckSpec("outdoor.vegetation_shape_fit", "Vegetation wie die Punkte", "Vegetation shaped like its points", 1.0,
              "Every tree crown and shrub body takes the shape of its points (>= 25 % of its 0.5 m cells and 0.25 m layers hold "
              "vegetation points); no shrub body stands under a tree crown up to its crown base (that is the tree).", group=REALISM),
    CheckSpec("outdoor.parapet_consistent", "Brüstung konsistent", "Parapets consistent", 1.5,
              "A flat roof has a parapet on every edge where one is measured and on the edges without counter-evidence "
              "when most edges have one; never on one edge only; no parapet invented on a pitched roof (set_parapet)."),
    CheckSpec("outdoor.facade_straight", "Fassaden gerade", "Facades straight", 1.5,
              "Every facade is one straight wall: no kink (neighbouring segments turning < 12 deg with < 30 cm offset); "
              "evidenced arcs of curved facades are allowed."),
    CheckSpec("outdoor.corners_sharp", "Ecken scharf", "Sharp corners", 1.5,
              "Building corners are sharp (the facades meet in one point, 90 deg where the building is rectangular) or a "
              "clean arc proven by points / photos (set_corner); never a bevel or a chain of short segments."),
    CheckSpec("outdoor.windows_in_wall", "Fenster in der Wandebene", "Windows in the wall plane", 1.5,
              "Every window sits in the visible facade surface with at most a small reveal (frame 0-15 cm behind it, never in "
              "front): the opening cuts the facade body.", group=REALISM),
    CheckSpec("outdoor.terrain_in_building", "Gelände endet am Gebäude", "Terrain ends at the buildings", 2.0,
              "No terrain inside a building footprint; at the wall foot the terrain lies at the ground height of its "
              "surroundings (no spikes running up the walls) and continues outside.", group=REALISM),
    CheckSpec("outdoor.vegetation_in_tin", "Gelände unter Vegetation", "Terrain under vegetation", 1.5,
              "Shrubs and tree crowns are separate objects: the terrain runs under them at ground height (interpolated from "
              "the ground around), never pulled up to the shrub top.", group=REALISM),
    CheckSpec("outdoor.proxy_on_roof", "Keine Proxys auf Dächern", "No proxies on roofs", 2.0,
              "No grey proxy body (add_custom_element building_part) sits on a roof or fills a roof hole: roofs are closed "
              "with close_roof, parapets with set_parapet."),
    CheckSpec("outdoor.coplanar_duplicates", "Keine Doppelflächen", "No duplicate faces", 1.5,
              "No two faces lie on top of each other (roof plate + proxy on the roof, duplicate facade or roof faces): one "
              "face per surface."),
    # 2026-12-07: windows from the facade orthophotos, regularised
    CheckSpec("outdoor.facade_window_regularity", "Fensterraster regelmässig", "Window grid regular", 1.0,
              "The windows of one facade form consistent rows (one sill and one lintel height per storey) and columns "
              "(stacked windows share their left and right edges); repeated windows have one size.", group=REALISM),
    # 2026-12-07: complete tree records, clean terrain triangles, every model attribute in IFC / DXF
    CheckSpec("outdoor.window_size_plausible", "Fenstergrössen plausibel", "Window sizes plausible", 1.0,
              "Every window is at least 0.2 x 0.2 m, at most 6 m wide and at most the storey height minus 0.3 m high (one window "
              "per storey, never one over several storeys)."),
    CheckSpec("outdoor.window_row_alignment", "Fensterreihen fluchten", "Window rows aligned", 1.0,
              "The windows of one row (storey) of a facade share one sill and one lintel line (3 cm)."),
    CheckSpec("outdoor.window_overlap", "Fenster ohne Überlappung", "Windows without overlap", 1.0,
              "Windows of one facade never overlap and keep at least 5 cm (a mullion) to their neighbours in the row."),
    CheckSpec("outdoor.tree_attributes_complete", "Baumattribute vollständig", "Tree attributes complete", 1.0,
              "Every tree has trunk position, trunk diameter, trunk height, crown base, crown diameter, crown height, total "
              "height and the source of each value; the values are plausible and the IFC body has exactly these dimensions."),
    CheckSpec("outdoor.tin_slivers", "Keine Splitterdreiecke im Gelände", "No sliver triangles in the terrain", 1.0,
              "The terrain TIN has no needle or sliver triangles (smallest angle below 1 degree) outside the vertical step faces."),
    CheckSpec("outdoor.export_attributes_complete", "Attribute in IFC und DXF", "Attributes in IFC and DXF", 1.0,
              "Every attribute the model holds for an element is in the IFC (property with unit) and the important ones are "
              "in the DXF (block attribute, XDATA or label)."),
)


def specs_for(kind: str) -> tuple[CheckSpec, ...]:
    return OUTDOOR_SPECS if str(kind).strip().lower() == "outdoor" else INDOOR_SPECS


_GROUP_OF = {item.id: item.group for item in INDOOR_SPECS + OUTDOOR_SPECS}


def group_of(check_id: str) -> str:
    """``realism`` or ``hygiene`` of a check id (unknown ids are hygiene)."""
    return _GROUP_OF.get(str(check_id), HYGIENE)


def spec(check_id: str) -> CheckSpec:
    for item in INDOOR_SPECS + OUTDOOR_SPECS:
        if item.id == check_id:
            return item
    raise KeyError(check_id)


__all__ = ["CheckSpec", "GROUPS", "HYGIENE", "INDOOR_SPECS", "OUTDOOR_SPECS", "REALISM", "group_of", "spec", "specs_for"]
