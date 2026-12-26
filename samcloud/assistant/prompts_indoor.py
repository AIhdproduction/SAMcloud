# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The INDOOR context of the automatic AI review (one storey of an indoor scan): self-contained, indoor only.

Used by :func:`samcloud.assistant.prompts_review.review_system` for the review kind ``"indoor"``.  It holds what the
indoor agent needs and nothing of the outdoor site: the principles (German and English), the object / tool / operation
reference with one-line examples (English, tool names are English), the per-batch prompt and the open final turn
(rooms, floor / ceiling closure, wall continuity, room names).
"""

from __future__ import annotations

import json
from typing import Any

PRINCIPLES = {
    "en": """INDOOR MODEL (one storey). What "good" looks like, as examples of the judgement you need:
- Straight, flush, closed, floor to ceiling. Walls lie on the real wall surface (not on a furniture front), are straight,
  join without gaps and go from the floor to the ceiling unless the scan clearly shows a low wall. Room outlines are
  closed.
- A floor everywhere and a ceiling everywhere. Every room becomes a floor slab, a ceiling and an IfcSpace, flush with its
  walls. An enclosed area without a room has neither: add the room. A room whose ceiling height is wrong gets the
  measured one.
- Think like a builder. Examples: a wardrobe stands at a wall and you see the wall on one side of it -> the wall
  continues behind the wardrobe (wall_continuation / wall_behind show the points above it); a kitchen front or an
  appliance hides the wall behind it -> the wall is still there, complete it; a "wall" that is only 0.6 m deep fronts with
  a top below the ceiling is a wardrobe -> convert it and keep or add the real wall behind it; two wall pieces on one line
  with a gap behind furniture are one wall -> merge them.
- Windows sit in exterior walls; doors and passages connect two rooms (or a room and the outside). An opening with wall
  points filling it, or outside its wall, is probably wrong. A gap in an exterior wall that the photos show as a glass
  front or balcony door is an opening (add_opening), not a missing wall. Every room needs a way in.
- Furniture is modelled as furniture with its measured box: bottom and top (a wall shelf at 1.9-2.05 m does not reach
  the floor), footprint and the right kind (table, shelf, wardrobe, cabinet, appliance ...). When no kind of the list
  fits (sports equipment, a pile of boxes), keep the generic object: a wrong kind is worse than a generic one. Loose
  things on the floor (clothes, bags) are no furniture: delete them (because: person_or_movable). What the scan shows is
  never deleted otherwise: correct its kind, name, size or shape (a refused delete says so). A table / chair / shelf drawn as a closed block
  (no legs, no boards): furniture_shape_probe, then set_furniture_structure (slow: only the worst few).
- Look at photos, and at several: before every type decision, before every delete, for every doubtful wall, door,
  window or wardrobe. Photos decide what the points cannot (wardrobe front vs wall, closed door vs wall, mirror, glass).
- Deleting a door or a window needs photo evidence or very strong point evidence (a closed, continuous wall surface).
  Wall points inside a door opening are often just the closed door leaf.
- Rooms get a correct name in German AND English from what is in them: kitchen (stove, sink, kitchen fronts), bathroom
  (bathtub / shower, WC, washbasin), guest WC (WC + basin, small), bedroom (bed, wardrobe), living room (sofa, TV), office
  (desk, monitor), hall / corridor (long and narrow, many doors), storage room, dining room; combined rooms as
  "Wohnen / Küche" = "Living / Kitchen". Rename a room whose name does not fit or is generic. A large open room with
  separate uses side by side may be split (split_room: a border without a wall, never an invented wall); then name both.
- Typical sizes: interior wall 0.07-0.30 m thick, exterior wall 0.25-0.60 m; door 0.6-1.2 m wide, head 2.0-2.3 m; window
  sill 0.0-1.2 m; wardrobe 0.5-0.7 m deep and 1.8-2.6 m high, built-in wardrobe up to the ceiling; shelf 0.25-0.45 m
  deep; table / desk 0.70-0.78 m high; kitchen base 0.6 m deep and 0.9 m high; wall cabinet 0.3-0.4 m deep at 1.4-2.2 m.""",
    "de": """INNENMODELL (ein Geschoss). So sieht "gut" aus, als Beispiele für das Urteil, das du brauchst:
- Gerade, bündig, geschlossen, vom Boden bis zur Decke. Wände liegen auf der echten Wandfläche (nicht auf einer
  Möbelfront), sind gerade, schliessen ohne Lücken an und reichen vom Boden bis zur Decke, ausser der Scan zeigt klar
  eine niedrige Wand. Raumumrisse sind geschlossen.
- Überall ein Boden und überall eine Decke. Jeder Raum wird zu Bodenplatte, Decke und IfcSpace, bündig mit seinen
  Wänden. Eine umschlossene Fläche ohne Raum hat beides nicht: füge den Raum hinzu. Stimmt die Deckenhöhe eines Raums
  nicht, bekommt er die gemessene.
- Denke wie ein Baufachmann. Beispiele: Ein Schrank steht an einer Wand und auf einer Seite siehst du die Wand -> die
  Wand geht hinter dem Schrank weiter (wall_continuation / wall_behind zeigen die Punkte darüber); eine Küchenfront oder
  ein Gerät verdeckt die Wand dahinter -> die Wand ist trotzdem da, ergänze sie; eine "Wand", die nur 0.6 m tiefe Fronten
  mit Oberkante unter der Decke ist, ist ein Schrank -> umwandeln und die echte Wand dahinter behalten oder ergänzen;
  zwei Wandstücke auf einer Linie mit Lücke hinter Möbeln sind eine Wand -> zusammenführen.
- Fenster sitzen in Aussenwänden; Türen und Durchgänge verbinden zwei Räume (oder Raum und aussen). Eine Öffnung, die
  voller Wandpunkte ist oder ausserhalb ihrer Wand liegt, ist wahrscheinlich falsch. Eine Lücke in einer Aussenwand, die
  die Fotos als Glasfront oder Balkontür zeigen, ist eine Öffnung (add_opening), keine fehlende Wand. Jeder Raum
  braucht einen Zugang.
- Möbel werden als Möbel mit ihrer gemessenen Box modelliert: Unter- und Oberkante (ein Wandbrett auf 1.9-2.05 m reicht
  nicht bis zum Boden), Grundriss und die richtige Art (Tisch, Regal, Schrank, Gerät ...). Passt keine Art der Liste
  (Sportgerät, Kartonstapel), bleibt es das allgemeine Objekt: eine falsche Art ist schlechter als eine allgemeine.
  Loses am Boden (Kleider, Taschen) ist kein Möbel: löschen.
- Schau Fotos an, und zwar mehrere: vor jeder Typ-Entscheidung, vor jedem Löschen, bei jeder fraglichen Wand, Tür,
  jedem Fenster oder Schrank. Fotos entscheiden, was die Punkte nicht können (Schrankfront oder Wand, geschlossene Tür
  oder Wand, Spiegel, Glas).
- Eine Tür oder ein Fenster löschen braucht Foto-Evidenz oder sehr starke Punkt-Evidenz (geschlossene, durchgehende
  Wandfläche). Wandpunkte in einer Türöffnung sind oft nur das geschlossene Türblatt.
- Räume bekommen einen richtigen Namen auf Deutsch UND Englisch aus ihrem Inhalt: Küche (Herd, Spüle, Küchenfronten),
  Bad (Badewanne / Dusche, WC, Lavabo), Gäste-WC (WC + Lavabo, klein), Schlafen (Bett, Schrank), Wohnen (Sofa, TV), Büro
  (Schreibtisch, Monitor), Flur (lang und schmal, viele Türen), Abstellraum, Essen; kombinierte Räume als
  "Wohnen / Küche" = "Living / Kitchen". Benenne einen Raum um, dessen Name nicht passt oder nichtssagend ist.
- Typische Masse: Innenwand 0.07-0.30 m dick, Aussenwand 0.25-0.60 m; Tür 0.6-1.2 m breit, Sturz 2.0-2.3 m;
  Fensterbrüstung 0.0-1.2 m; Schrank 0.5-0.7 m tief und 1.8-2.6 m hoch, Einbauschrank bis zur Decke; Regal 0.25-0.45 m
  tief; Tisch 0.70-0.78 m hoch; Küchenunterbau 0.6 m tief und 0.9 m hoch; Oberschrank 0.3-0.4 m tief auf 1.4-2.2 m.""",
}

REFERENCE = """Objects of the plan (ids): walls W###: centreline, thickness, height (none = up to the ceiling), face_a / face_b;
openings O###: door / window / passage hosted in a wall (width, sill, head); furniture F###: footprint box with bottom
and top and a kind; ceiling objects C###: lamps, detectors; rooms R###: outline, German + English name, floor and
ceiling height. Units: metres; x / y plan metres; heights above the storey floor; angles counter-clockwise.

Measure and look (read tools):
- element_fit {element_id}: accuracy of one object; the batch already contains it as "fit". Walls: rms / p90,
  face_offset_a_b_m (+ = the points lie further out than the plan face, a = face_a side), coverage, top_m, classes,
  "suggested_fix" = ready edit calls.
- element_details {id}: all data of one object (host wall, joins, rooms, face_a side).
- points_in_box {box: {x: [x0, x1], y: [y0, y1], z: [z0, z1]}}: points, height histogram, classes, instances.
- section {z_m, box?}: horizontal slice (with a picture); fit_surface {box, kind: wall|table|floor|ceiling}: fitted plane.
- element_photos {element_id, max_images: 1-6}: photo crops of one object from several camera positions (a room id gives
  overview photos of the room); photos_at {box, max_images}: photos of any box (the wall behind a wardrobe, a corner).
- wall_continuation {wall_id, reach_m?}: do the wall points go on beyond the wall's ends, also above furniture; what
  stands in front; the next wall on the line; a hint with the edit call.
- wall_behind {element_id}: for a furniture item: the wall surface behind / beside it and the plan wall there (or none).
- room_check {room_id?}: floor / ceiling coverage of a room, measured ceiling height, walls below the ceiling, open
  outline stretches, contents (for the name); without room_id: all rooms plus floor areas that belong to no room.
- list_elements {kind?, room?, label?}: the plan objects.
- object_dossier {element_id, max_images}: the OBJECT DOSSIER (also for unmodelled clusters U###): IFC attributes, DXF
  depiction (outline_match < 0.6 = DXF and model differ), fit, shape (straight / round / oblique / staircase), overlaps,
  3D lines near it, problems; images: top view (points, model magenta, DXF blue, 3D lines orange), section, photos.
- unmodelled_clusters {room_id?}: points no element explains (missing desk, chair, washing machine, wall pieces);
  "outside every room" = check for a mirror reflection first.
- lines_near {element_id | box}: 3D lines (photo edges) near it: a straight facade line, a floor / ceiling edge, a round edge.
- occluded_edge {wall_id}: where a face hidden behind a curtain / wardrobe really is (faces of the neighbours on the line,
  visible floor edges, glass, 3D lines) with a ready align_walls_to_line call.
- best_photos {element_id, max_images}: photos from different directions (also for U###).

Fix (edit tools; every call also needs reason):
- move_wall {target: "W020", offset_m: 0.13, chain: false}  -> onto the measured surface (+ = towards face_a).
- set_wall_thickness {target: "W002", thickness_m: 0.29, anchor: "face_b"}  -> measured thickness, one face stays.
- extend_wall {target: "W010", end_m: 1.4}  -> longer / shorter along its axis (close a gap, go on behind furniture).
- align_walls_to_line {target: "W029", others: ["W027"], line: [[2.2, 3.60], [4.4, 3.62]], face: "room"}  -> pieces of one
  facade flush on one line (the face lands on the line, thickness kept); never an oblique filler wall to bridge a jog.
- merge_walls {target: "W017", other: "W018", max_gap_m: 1.2}  -> two pieces of one straight wall become one.
- split_wall {target: "W005", station_m: 2.1}; add_wall {start: [x, y], end: [x, y], thickness_m: 0.15}  -> a missing
  wall with points (fit_surface kind wall first).
- set_wall_height {target: "W027", to_ceiling: true}  (or height_m for a real low wall); delete_wall {target}  -> a clear
  phantom or duplicate.
- convert_wall_to_furniture {target: "W021", kind: "wardrobe"}  -> a "wall" that is a wardrobe / shelf / cabinet.
- set_opening {target: "O006", width_m: 0.9, shift_m: 0.1, sill_m: 0.9, head_m: 2.1}  -> resize / move a door or window;
  set_opening_kind {target: "O002", kind: "door", glazed: true}  -> a terrace door modelled as a window;
  add_opening {wall: "W005", kind: "window", center: [4.7, 3.3], width_m: 0.8, sill_m: 0.0}  -> a missing door / window
  the photos show; move_opening_to_wall {target, wall}; delete_opening {target}  -> only with photo or very strong point
  evidence.
- move_furniture {target, dx_m, dy_m}; rotate_furniture {target, angle_deg}; resize_furniture {target, width_m, depth_m,
  height_m}; set_furniture_z {target: "F007", bottom_m: 1.9, top_m: 2.05}  -> bottom / top of a shelf or hanging unit;
  set_furniture_class {target: "F026", kind: "floor_lamp"}; rename_element {target, name_de, name_en}  -> a generic or
  wrong name of an object the photos / points identify (Laufband / Treadmill), the same name for the same kind of thing; delete_furniture {target}; add_furniture {box, kind}  -> only
  with points.
- move_ceiling_object / resize_ceiling_object / set_ceiling_object_height / delete_ceiling_object.
- rename_room {target: "R003", name_de: "Wohnen / Küche", name_en: "Living / Kitchen"}; add_room {outline: [[x, y], ...],
  name_de: "Flur", name_en: "Hall"}  -> an enclosed area with floor points but no room; set_room_heights {target: "R002",
  ceiling_from_points: true}  (or floor_m / ceiling_m); set_room_polygon {target, outline}; split_room; merge_rooms.

Reading a wall fit: face_offset_a_b_m [0.13, 0.0] = the points of face a lie 0.13 m outside the plan face, face b fits ->
the wall is 0.13 m too thin: set_wall_thickness thickness + 0.13 with anchor face_b. [0.10, -0.10] = the wall is shifted
0.10 m towards a: move_wall offset_m 0.10. Only one face visible (the other is null): move it, keep the thickness."""

_FINAL = """FINAL OPEN TURN: look at the whole storey now, not at single objects. The data below holds the room check of
every room and of the storey (room_check) and what the object pass did. Work through it and FIX with the tools:
1. Floor and ceiling everywhere: "floor_without_room" areas get a room (add_room) unless they are outdoors or noise; a
   room whose measured ceiling differs gets set_room_heights; rooms that overlap or leave gaps get a new outline.
2. Closed rooms, continuous walls: for every "open_edges" stretch find out why (wall_continuation on the neighbouring
   walls, photos_at the gap) and close it (extend_wall, merge_walls, add_wall). Walls below the ceiling go to the
   ceiling unless the scan shows a low wall.
3. Facade lines and the point-cloud inventory: exterior wall pieces with a jog of 5-40 cm or an oblique connector
   between them are usually one straight facade (curtain folds or furniture classified as wall) -> occluded_edge and
   align_walls_to_line; clusters of unmodelled points (unmodelled_clusters) are missing objects or noise: decide each.
4. Logic of the whole: windows in exterior walls, every room reachable through a door or passage, no wall that is a
   furniture front, no furniture inside a wall, wardrobes with their wall behind them, no duplicates.
   Stairs: a straight flight that is round, spiral or winding in the scan is wrong (tread sections, photos): set_stair /
   add_stair with the measured circle or tread outlines, its landing (also round) and railings; treads, landing and floors meet.
5. Room names: every room has a fitting German and English name from its contents (rename_room with name_de and
   name_en); no two rooms share a name without a number.
6. Anything else you see. This list is an example, not a limit.
Objects the pass marked doubtful are listed: settle them now with measurements and photos (fix or leave, with a reason)."""


def context(language: str) -> str:
    """The indoor context: principles in ``language`` (``"de"`` / ``"en"``) and the tool / operation reference."""
    return f"{PRINCIPLES['de' if language == 'de' else 'en']}\n\n{REFERENCE}"


def frame_facts(storey: dict[str, Any] | None) -> str:
    if not storey:
        return ""
    values = ", ".join(f"{key} {value} m" for key, value in storey.items() if value is not None)
    return f"Frame: metres, x / y plan metres, z up = height above the storey floor; {values}." if values else ""


def attention(batch: list[dict[str, Any]]) -> list[str]:
    """Ids of the batch objects whose pre-computed fit is doubtful or carries a ready fix: each needs a real look."""
    ids = []
    for row in batch:
        fit = row.get("fit") if isinstance(row, dict) else None
        if isinstance(fit, dict) and (fit.get("doubtful") or fit.get("suggested_fix") or fit.get("problems")):
            ids.append(str(row.get("label") if str(row.get("label") or "").strip() and len(str(row.get("label"))) <= 6
                           and str(row.get("id", "")).count("-") else row.get("id")))
    return ids


def _diligence(batch: list[dict[str, Any]], context: dict[str, Any]) -> str:
    need = attention(batch)
    parts = []
    if need:
        parts.append(f"Need a real look in this batch: {', '.join(need)} (doubtful fit or a suggested fix). For each of them "
                     "measure and look at photos, then either apply the fix or say which evidence speaks against it. "
                     "\"Not checked\" is not an answer: you have the tools.")
    budget = []
    if context.get("tool_calls"):
        budget.append(f"up to {int(context['tool_calls'])} tool calls")
    if context.get("photos"):
        budget.append(f"about {int(context['photos'])} photos")
    if budget:
        parts.append(f"Work budget of this batch: {' and '.join(budget)}. Use it: a batch answered from the numbers alone, "
                     "without a single photo of the objects whose type or existence is in question, is not a review.")
    return " ".join(parts)


def batch_prompt(batch: list[dict[str, Any]], *, index: int, total: int, context: dict[str, Any] | None = None) -> str:
    """One review turn: the batch objects (with "fit" and, where known, "room" / "near") and the rooms they lie in."""
    payload = json.dumps(batch, ensure_ascii=False, separators=(",", ":"))
    lines = [f"Review batch {index}/{total}: {len(batch)} objects of one kind, close to each other. For EACH object: "
             "check the geometry against the points (its element_fit result is included as 'fit'; a 'suggested_fix' is a "
             "ready edit call) and check the type; measure more and look at photos where it is not obviously right; then "
             "fix it with the edit tools (with reason)."]
    context = context or {}
    if any(row.get("shell") for row in batch):
        lines.append("'shell' = a hole, an open facade, a wall in a stair or in the air measured at this object: solve it first.")
    if context.get("rooms"):
        lines.append("Rooms these objects lie in: " + json.dumps(context["rooms"], ensure_ascii=False, separators=(",", ":")))
    if context.get("hint"):
        lines.append(str(context["hint"]))
    diligence = _diligence(batch, context)
    if diligence:
        lines.append(diligence)
    lines.append(f"Objects: {payload}")
    lines.append("End with the REVIEW line.")
    return "\n".join(lines)


CHECKLIST = (
    ("windows", "walls", "Measure window centres, sills and heads from the cloud. Check exterior hosts.", ("opening_fit", "windows_exterior", "openings_in_walls")),
    ("furniture", "furniture", "Match furniture shape and footprint to points and photos.", ("furniture_fit", "shape_fidelity", "furniture_overlap")),
    ("storeys", "rooms", "Verify storey boundaries, floors, ceilings and wall heights.", ("extent", "floor_closed", "ceiling_closed", "walls_to_ceiling", "rooms_enclosed")),
)


def final_prompt(summary: dict[str, Any], *, context: dict[str, Any] | None = None) -> str:
    """The open final turn over the whole storey: room check data, what the pass did, the doubtful objects."""
    lines = [_FINAL]
    context = context or {}
    if context.get("room_check") is not None:
        lines.append("room_check: " + json.dumps(context["room_check"], ensure_ascii=False, separators=(",", ":")))
    if context.get("shell"):
        lines.append("Shell check (walls in a stair, holes, open facade, parts in the air), fix these first: "
                     + json.dumps(context["shell"], ensure_ascii=False, separators=(",", ":")))
    if context.get("doubtful"):
        lines.append("Doubtful after the object pass: " + json.dumps(context["doubtful"], ensure_ascii=False, separators=(",", ":")))
    lines.append("Object pass so far: " + json.dumps(summary, ensure_ascii=False, separators=(",", ":")))
    lines.append("End with the REVIEW line (elements = only the ones you changed or flag now; may be empty).")
    return "\n".join(lines)


__all__ = ["PRINCIPLES", "REFERENCE", "attention", "batch_prompt", "context", "final_prompt", "frame_facts"]
