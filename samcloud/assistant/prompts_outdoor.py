# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The OUTDOOR context of the automatic AI review (the site model of a drone survey): self-contained, outdoor only.

Used by :func:`samcloud.assistant.prompts_review.review_system` for the review kind ``"outdoor"``.  It holds what the
outdoor agent needs and nothing of the indoor plan: the principles (German and English), the object / tool / operation
reference with one-line examples (English, tool names are English), the per-batch prompt and the open final turn
(buildings and roofs, fences / railings, curbs, site walls, trees, pavement, terrain).
"""

from __future__ import annotations

import json
from typing import Any

PRINCIPLES = {
    "en": """OUTDOOR SITE MODEL (drone survey). What "good" looks like, as examples of the judgement you need:
- Buildings look like a clean city model (swissBUILDINGS3D): straight eaves, straight ridges, straight steps between
  roof parts, plane roof faces, vertical facades on the measured walls. The roof geometry itself is rebuilt by SAMcloud;
  you make its heights right: when the measured top differs clearly from the model (more than about 1 m, building points
  on the roof, photos show roof and not a tree or antenna), set the eave / ridge height with set_building. A ridge
  measured at 10.0 m in a model of 8.1 m is a fix, not a suggestion.
- A fence is thin and partly see-through; a garden / site wall is solid and thicker than 0.1 m. Change the type when the
  photos or the points show the other one.
- Phantoms go. A fence, curb or site wall on a roof, on a facade, across a road or with almost none of its own points
  and nothing in the photos is deleted. What the cloud shows is never deleted (the edit is refused): convert it, move
  it or correct its shape. A "fence" on a flat roof, balcony or retaining wall that the photos show is a
  railing: keep it, set its height reference (set_fence_base, railing) instead of leaving it on the terrain.
- Curbs follow the real edge between road and sidewalk / green. Two curbs on the same edge are one: merge them or
  delete the duplicate. A "curb" along a building facade is the plinth, not a curb: delete it.
- Trees have a trunk position, a crown and a height from the points; a low, wide "tree" without a trunk is a shrub.
  Manholes are round or square covers on the ground with cover points.
- Pavement kinds (road / sidewalk / path) fit the photos; a degenerate surface (0 m2, a sliver) is deleted.
- Look at the drone photos before every type decision and every delete, and whenever the points are ambiguous. Use
  several views.
- Work dossier by dossier and act on what the dossier shows: a measured deviation, an overlap, a DXF outline that does
  not follow the model, an unmodelled structure or a vehicle in a hole is a fix NOW, not a remark. A batch that ends with
  zero changes while its dossiers list problems is a failed batch.
- Be decisive. Zero edits on a site whose measurements show wrong heights and phantom elements is a failed review.""",
    "de": """AUSSENMODELL (Drohnenaufnahme). So sieht "gut" aus, als Beispiele für das Urteil, das du brauchst:
- Gebäude sehen aus wie ein sauberes Stadtmodell (swissBUILDINGS3D): gerade Dachränder (Traufen), gerade Firste, gerade
  Absätze zwischen Dachteilen, ebene Dachflächen, senkrechte Fassaden auf den gemessenen Wänden. Die Dachgeometrie baut
  SAMcloud neu; du stellst ihre Höhen richtig: Weicht die gemessene Oberkante klar vom Modell ab (mehr als etwa 1 m,
  Gebäudepunkte auf dem Dach, Fotos zeigen Dach und nicht Baum oder Antenne), setze Trauf- / Firsthöhe mit set_building.
  Ein First, gemessen auf 10.0 m bei 8.1 m im Modell, ist eine Korrektur, kein Vorschlag.
- Ein Zaun ist dünn und teilweise durchsichtig; eine Garten- / Stützmauer ist massiv und dicker als 0.1 m. Ändere den
  Typ, wenn Fotos oder Punkte das andere zeigen.
- Phantome kommen weg. Ein Zaun, Randstein oder eine Mauer auf einem Dach, an einer Fassade, quer über die Strasse oder
  fast ohne eigene Punkte und ohne Beleg auf den Fotos wird gelöscht. Was die Wolke zeigt, wird nie gelöscht (die Änderung
  wird abgelehnt): umwandeln, verschieben oder die Form korrigieren. Ein "Zaun" auf Flachdach, Balkon oder Stützmauer,
  den die Fotos zeigen, ist ein Geländer: behalten und den Höhenbezug setzen (set_fence_base, railing), nicht auf dem
  Gelände lassen.
- Randsteine folgen der echten Kante zwischen Strasse und Trottoir / Grün. Zwei Randsteine auf derselben Kante sind
  einer: zusammenführen oder das Duplikat löschen. Ein "Randstein" entlang einer Fassade ist der Sockel: löschen.
- Bäume haben Stammposition, Krone und Höhe aus den Punkten; ein niedriger, breiter "Baum" ohne Stamm ist ein Strauch.
  Schächte sind runde oder eckige Deckel am Boden mit Deckelpunkten.
- Belagsarten (Strasse / Trottoir / Weg) passen zu den Fotos; eine entartete Fläche (0 m2, ein Splitter) wird gelöscht.
- Schau die Drohnenfotos an: vor jeder Typ-Entscheidung, vor jedem Löschen und immer, wenn die Punkte nicht eindeutig
  sind. Nimm mehrere Ansichten.
- Arbeite Dossier für Dossier und handle nach dem, was das Dossier zeigt: eine gemessene Abweichung, eine Überlagerung,
  ein DXF-Umriss, der nicht dem Modell folgt, ein nicht modelliertes Bauwerk oder ein Fahrzeug in einem Loch ist eine
  Korrektur JETZT, keine Bemerkung. Ein Batch, der mit null Änderungen endet, obwohl seine Dossiers Probleme nennen, ist
  misslungen.
- Entscheide. Null Änderungen auf einem Areal, dessen Messungen falsche Höhen und Phantom-Elemente zeigen, ist eine
  misslungene Prüfung.""",
}

REFERENCE = """Objects of the site (id or short label): buildings G# (envelope mesh: facades + roof; ground, eave and ridge
height) with their facade walls, fences Z# (axis, height above the terrain, thickness), garden / site walls M#, curbs R#
(axis, reveal, width, gutter), trees B# (trunk, crown, height), manholes S#, pavements P# (road / sidewalk / path),
shrubs, terrain. Use the coordinate frame specified for this project. Heights of trees, fences and walls are
metres above the terrain. Tools accept the id or the label as target / element_id.

Measure and look (read tools):
- element_fit {element_id}: accuracy of one object; the batch already contains it as "fit". Buildings: wall / roof rms
  and p90, coverage, top_m (model) vs measured_top_m, classes; lines: rms / p90 to the axis, coverage, measured vs model
  top; trees: measured vs model height. "suggested_fix" = ready edit calls.
- element_details {id}; list_elements {category?}; points_in_box {box: {e: [e0, e1], n: [n0, n1]}}: points and classes;
  terrain_height {e, n}; profile {polyline: [[e, n], ...]}: terrain and surface heights along a line (roof heights,
  steps, a fence that floats above the ground); measure_tree {e, n, radius_m}.
- object_dossier {element_id, max_images}: the OBJECT DOSSIER (also for clusters U###): IFC attributes, DXF depiction
  (outline_match), fit, shape, overlaps, 3D lines near it, problems; images: top view, section, drone photos.
- unmodelled_clusters {}: building / roof points outside every building (unmodelled structure), fence / wall / curb
  pieces no element explains, vehicles standing in a hole of the road (ready fill_pavement_under call).
- lines_near {element_id | box}: 3D lines near it (roof edges, eaves, facade edges, window frames).
- occluded_edge {point}: the road / sidewalk under a vehicle; best_photos {element_id}: drone photos from several sides.
- element_photos {element_id, max_images: 1-6}: crops of the drone photos from several positions.

Fix (edit tools; every call also needs reason):
- set_building {target: "G11", ridge_height: 10.0}  (metres above the building's ground; eave_height for the eaves; a
  flat roof has one height); delete_building {target}  -> a clear phantom.
- delete_fence / delete_curb / delete_site_wall / delete_tree / delete_manhole / delete_pavement {target: "Z6"}.
- set_fence {target, height: 1.2}; offset_fence {target, distance_m: 0.2}; move_fence_vertex {target, index, dx_m, dy_m};
  set_fence_base {target: "Z31", base_z: 428.1, railing: true}  -> a railing on a roof / balcony; merge_fences {target,
  other}.
- convert_fence_to_site_wall {target: "Z2"}; convert_site_wall_to_fence {target: "M4"}; set_site_wall {target, height,
  thickness}; offset_site_wall; move_site_wall_vertex.
- set_curb {target, height, width, gutter_width}; offset_curb {target, distance_m}; merge_curbs {target: "R45", other:
  "R46", max_gap_m: 1.0}  -> two pieces of one edge.
- set_tree {target: "B7", height: 2.2, crown_diameter: 1.8}; move_tree; add_tree {point} (only with points);
  convert_tree_to_shrub {target: "B2"}.
- set_manhole {target, diameter}; move_manhole; add_manhole {point} (only with cover points).
- set_pavement_kind {target: "P26", kind: "road"}; adjust_terrain {polygon, dz_m}; apply_to_category {category, op,
  params, filter} for the same fix on many objects.
- fill_pavement_under {polygon: [[e, n], ...]} (or point)  -> the road continues under a vehicle (no hole).
- close_fence_gap {target: "Z6", other: "Z7"}  -> one continuous fence; its bottom follows the terrain (no hole below).
- add_window {target: "G3", start: {e, n}, end: {e, n}, sill_z, head_z}  -> a window on the facade line (evidence: window
  points / holes in the facade, 3D lines, photos).
- set_roof_part {target: "G3", polygon: [[e, n], ...], top_z: 431.2}  -> one roof part (a flat part beside a gable, a
  canopy, a step) to its measured height; dz_m shifts it."""

_FINAL = """FINAL OPEN TURN: look at the whole site now, not at single objects. The data below holds what the object pass
did and the objects it left doubtful. Work through it and FIX with the tools:
1. Buildings: every building whose measured top differs clearly from the model gets the measured eave / ridge height
   (set_building); check neighbours that overlap or are one building.
2. Phantoms and duplicates: fences, curbs and walls on roofs, along facades or across roads; overlapping curbs on one
   edge (merge_curbs or delete the duplicate); fences that are roof or balcony railings (set_fence_base, railing).
3. Types: fence vs site wall, tree vs shrub, pavement kinds.
4. Inventory: every unmodelled cluster (unmodelled_clusters): model it (add the missing piece, fill_pavement_under,
   close_fence_gap) or say why it is noise.
5. Consistency of the whole: fence and curb lines that should continue, heights that jump, elements that float above
   the terrain (profile), degenerate surfaces.
6. Anything else you see. This list is an example, not a limit.
Settle every doubtful object now with measurements and photos: fix it or leave it, with a reason."""


def context(language: str) -> str:
    """The outdoor context: principles in ``language`` (``"de"`` / ``"en"``) and the tool / operation reference."""
    return f"{PRINCIPLES['de' if language == 'de' else 'en']}\n\n{REFERENCE}"


def frame_facts(storey: dict[str, Any] | None) -> str:
    if storey and storey.get("coordinates") == "LOCAL":
        return f"Frame: local metres, e = X, n = Y, Z up, no georeference. {storey.get('scale', '')}".strip()
    return "Frame: LV95 e / n metres, heights LN02 metres."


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
    """One review turn: the batch objects (with "fit" and, where known, what lies "near" them)."""
    payload = json.dumps(batch, ensure_ascii=False, separators=(",", ":"))
    lines = [f"Review batch {index}/{total}: {len(batch)} site objects of one kind, close to each other. For EACH object: "
             "check the geometry against the drone cloud (its element_fit result is included as 'fit'; a 'suggested_fix' "
             "is a ready edit call) and check the type; measure more and look at photos where it is not obviously right; "
             "then fix it with the edit tools (with reason). Delete clear phantoms."]
    context = context or {}
    if context.get("hint"):
        lines.append(str(context["hint"]))
    diligence = _diligence(batch, context)
    if diligence:
        lines.append(diligence)
    lines.append(f"Objects: {payload}")
    lines.append("End with the REVIEW line.")
    return "\n".join(lines)


# Topic, split final turn, instruction, required scorecard checks or classified line evidence.
CHECKLIST = (
    ("roofs", "buildings", "Fit roofs, gables and eaves to the cloud. Close holes.", ("roof_fit_strict", "roof_holes", "facade_fit")),
    ("terrain", "site", "Check the terrain for holes and duplicate faces.", ("surface_no_holes", "coplanar_duplicates")),
    ("walls", "site", "Measure site wall axes and tops.", ("line:site_wall",)),
    ("fences", "site", "Trace fence continuity and ground contact.", ("fence_continuity",)),
    ("markings", "site", "Match road markings to classified points and photos.", ("line:marking",)),
    ("curbs", "site", "Check curb alignment and pavement edges.", ("line:curb", "pavement_boundary_fit")),
)


def final_prompt(summary: dict[str, Any], *, context: dict[str, Any] | None = None) -> str:
    """The open final turn over the whole site: what the pass did and the doubtful objects."""
    lines = [_FINAL]
    context = context or {}
    if context.get("doubtful"):
        lines.append("Doubtful after the object pass: " + json.dumps(context["doubtful"], ensure_ascii=False, separators=(",", ":")))
    if context.get("counts"):
        lines.append("Objects on the site: " + json.dumps(context["counts"], ensure_ascii=False, separators=(",", ":")))
    lines.append("Object pass so far: " + json.dumps(summary, ensure_ascii=False, separators=(",", ":")))
    lines.append("End with the REVIEW line (elements = only the ones you changed or flag now; may be empty).")
    return "\n".join(lines)


__all__ = ["PRINCIPLES", "REFERENCE", "attention", "batch_prompt", "context", "final_prompt", "frame_facts"]
