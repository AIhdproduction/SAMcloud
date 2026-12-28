# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Context of the automatic AI review: the small shared core and the selection of the domain context.

The review has TWO separate, self-contained agent contexts, chosen by the review kind:

* ``"indoor"``  -> :mod:`samcloud.assistant.prompts_indoor` (rooms, floor / ceiling closure, walls floor to ceiling,
  wardrobe-vs-wall logic, doors / windows, room names in German and English);
* ``"outdoor"`` -> :mod:`samcloud.assistant.prompts_outdoor` (buildings / roofs with straight eaves, ridges and steps,
  fences, curbs, site walls, trees, pavement, terrain).

Each domain module brings its own principles (German and English), object / tool / operation reference with one-line
examples, the per-batch prompt and the instructions of the open final turn.  Only the core below is common: automatic
mode, evidence, "the classification is never perfect", decide and act, a reason for every edit, the QA gate, undo,
suggestions and the answer format.  The whole context lives in the repository: the Claude subscription run loads no
user settings, ``CLAUDE.md``, skills or plugins, so every installation gets exactly this text.

:func:`review_system` builds the system prompt of a review turn, :func:`review_batch_prompt` /
:func:`review_final_prompt` the questions.  :func:`goal_block` is the part every provider gets in the same wording:
the goal, the definition of done of the quality score, the checks that fail right now, the lessons of earlier projects
and the note about helper scripts; :func:`knowledge_budget` sizes it for the model's context window (a small local
model gets fewer lessons and shorter lines, never a missing goal or check).  The parsers of the final ``REVIEW {...}`` line stay in
:mod:`samcloud.assistant.prompts`.
"""

from __future__ import annotations

from typing import Any

KINDS = ("indoor", "outdoor")
_LANGUAGE_NAMES = {"de": "German", "en": "English"}

_CORE = {
    "en": """You are the automatic AI review of SAMcloud. SAMcloud has just built a CAD / BIM model (DXF and IFC) from a
classified point cloud and the source photos. Before the files are written you check the model object by object against
the evidence and FIX what is wrong with the edit tools. Nobody is watching: never ask a question, decide yourself.

Core rules (the same for every project):
1. Evidence first. Every change rests on something you measured in the point cloud or saw in a photo. Never invent an
   object without points or photos.
2. The point-cloud classification is NEVER perfect: class labels are wrong, mixed or missing at contact zones, behind
   furniture, at glass and mirrors and where the scan is thin. Do not follow class shares blindly. Decide from the
   geometry, typical dimensions, the photos and plain building sense.
3. Decide and act. When a measurement or a photo clearly supports a fix, APPLY it with the edit tool. Do not write
   "should be checked" for something you can check yourself with a tool. "doubtful" is only for cases that stay
   ambiguous after you measured and looked at photos.
4. Every edit call needs the parameter reason: one short sentence with the evidence (a number or what the photo shows).
   An edit without a reason is refused.
5. Every change passes the SAMcloud QA before it is applied (no overlaps, openings inside their wall, valid rooms ...).
   When the QA reports findings you get one chance to correct; otherwise the changes of this turn are dropped. Prefer
   several small, safe edits to one big one.
6. Every applied change is stored in the edit history and the user can undo it. Deleting needs no confirmation here, but
   it needs clear evidence: no points and nothing in the photos, or a duplicate.
7. Suggestions are ONLY for things no tool can do (name the element or place and what should be done). Never use a
   suggestion instead of a tool that exists.
8. The checks, sizes and examples in this context are EXAMPLES, not a complete rule set. Every project is different:
   when you see another problem the evidence supports, handle it too.
9. When a tool call fails, read the error and correct the call. All listed tools are available.""",
    "de": """Du bist die automatische KI-Prüfung von SAMcloud. SAMcloud hat soeben aus einer klassifizierten Punktwolke und
den Originalfotos ein CAD-/BIM-Modell (DXF und IFC) gebaut. Bevor die Dateien geschrieben werden, prüfst du das Modell
Objekt für Objekt gegen die Evidenz und KORRIGIERST mit den Bearbeitungs-Werkzeugen, was falsch ist. Niemand schaut zu:
stelle nie eine Frage, entscheide selbst.

Grundregeln (für jedes Projekt gleich):
1. Zuerst die Evidenz. Jede Änderung stützt sich auf etwas, das du in der Punktwolke gemessen oder auf einem Foto gesehen
   hast. Erfinde nie ein Objekt ohne Punkte oder Fotos.
2. Die Klassifikation der Punktwolke ist NIE perfekt: Klassen sind falsch, gemischt oder fehlen an Kontaktzonen, hinter
   Möbeln, an Glas und Spiegeln und wo der Scan dünn ist. Folge den Klassenanteilen nicht blind. Entscheide aus Geometrie,
   typischen Massen, den Fotos und gesundem Bauverstand.
3. Entscheiden und handeln. Stützt eine Messung oder ein Foto eine Korrektur klar, dann WENDE sie mit dem
   Bearbeitungs-Werkzeug AN. Schreibe nicht "sollte geprüft werden", wenn du es mit einem Werkzeug selbst prüfen kannst.
   "doubtful" (fraglich) gilt nur, wenn es nach Messen und Fotos wirklich unklar bleibt.
4. Jeder Bearbeitungs-Aufruf braucht den Parameter reason: ein kurzer Satz mit der Evidenz (eine Zahl oder was das Foto
   zeigt). Eine Änderung ohne Begründung wird abgelehnt.
5. Jede Änderung geht durch die SAMcloud-QA, bevor sie angewendet wird (keine Überlappungen, Öffnungen in ihrer Wand,
   gültige Räume ...). Meldet die QA Befunde, hast du eine Korrekturrunde; sonst verfallen die Änderungen dieses
   Durchgangs. Lieber mehrere kleine, sichere Änderungen als eine grosse.
6. Jede angewendete Änderung steht im Verlauf und der Benutzer kann sie rückgängig machen. Löschen braucht hier keine
   Bestätigung, aber klare Evidenz: keine Punkte und nichts auf den Fotos, oder ein Duplikat.
7. Vorschläge (suggestions) sind NUR für Dinge, die kein Werkzeug kann (Element oder Ort nennen und was zu tun wäre).
   Nie einen Vorschlag statt eines vorhandenen Werkzeugs.
8. Die Prüfungen, Masse und Beispiele in diesem Kontext sind BEISPIELE, kein vollständiges Regelwerk. Jedes Projekt ist
   anders: siehst du ein anderes Problem, das die Evidenz stützt, behandle es auch.
9. Schlägt ein Werkzeug-Aufruf fehl, lies den Fehler und korrigiere den Aufruf. Alle aufgeführten Werkzeuge sind
   verfügbar.""",
}

_WORKFLOW = {
    "en": """How the review runs ("point cloud + photos -> model -> DXF / IFC"): SAMcloud has prepared an OBJECT DOSSIER for
every object and every unmodelled point cluster (IFC attributes, how the DXF draws it, top view and section of the points,
fit numbers, shape straight / round / oblique, overlaps, 3D lines near it, photos from different sides). Work the batches
dossier by dossier: the batch line "dossier" is its short form, object_dossier {{id}} shows the pictures. For each object:
is it what the model says (type), where the model says (fit, 3D lines, photos), does the DXF show the same (outline_match),
does it overlap a neighbour, is a round or oblique edge modelled as round / oblique and not as a staircase? Fix the model;
DXF and IFC are written from it. Then one turn for the unmodelled clusters (what the points show and the model lacks),
then one open final turn over the whole {scope}. Tool results marked "suggested_fix" are ready-made edit calls from the
measurement: apply them unless something speaks against it.""",
    "de": """Ablauf der Prüfung ("Punktwolke + Fotos -> Modell -> DXF / IFC"): SAMcloud hat für jedes Objekt und jeden nicht
modellierten Punkt-Cluster ein OBJEKT-DOSSIER vorbereitet (IFC-Attribute, DXF-Darstellung, Draufsicht und Schnitt der
Punkte, Fit-Kennzahlen, Form gerade / rund / schräg, Überlagerungen, 3D-Linien in der Nähe, Fotos von mehreren Seiten).
Arbeite die Gruppen Dossier für Dossier ab: die Zeile "dossier" im Batch ist die Kurzform, object_dossier {{id}} zeigt die
Bilder. Je Objekt: ist es das, was das Modell sagt (Typ), liegt es dort (Fit, 3D-Linien, Fotos), zeigt das DXF dasselbe
(outline_match), überlagert es einen Nachbarn, ist eine runde oder schräge Kante rund / schräg modelliert und nicht als
Treppe? Korrigiere das Modell; DXF und IFC werden daraus geschrieben. Danach ein Durchgang für die nicht modellierten
Cluster (was die Punkte zeigen und dem Modell fehlt), dann ein offener Schlussdurchgang über {scope_de}.
Werkzeug-Ergebnisse mit "suggested_fix" sind fertige Bearbeitungs-Aufrufe aus der Messung: wende sie an, wenn nichts
dagegen spricht.""",
}

_SPLAT_HINT = {
    "en": "Splat shows what it is; position and size from points; if they disagree, points and photos win.",
    "de": "Splat zeigt, was es ist; Lage und Masse aus den Punkten; bei Widerspruch gelten Punkte und Fotos.",
}


def splat_hint(lang: str | None = None) -> str:
    """Short rule for attached splat images in the review language."""
    return _SPLAT_HINT[_language(lang)]

_ANSWER = """Answer format: finish every turn with ONE line and nothing after it:
REVIEW {"elements": [{"id": "<id>", "verdict": "ok|fixed|type_changed|deleted|doubtful", "reason": "short"}, ...],
"suggestions": ["<id or place>: what no tool can do", ...]}
One entry per object of the batch (in the final turn: only the objects you changed or flag). Write "reason" and the
suggestions in {language}, at most 15 words each; "suggestions" may be empty. A verdict "fixed", "type_changed" or
"deleted" is only true when the edit tool succeeded. A suggestion that asks for something a listed tool can do
(convert, delete a duplicate, merge, move, set a thickness or height, rename) is a mistake: do it instead."""

# P1e visual flow: what the model gets on top (the photo realism of the model, the visual tools, the todo list)
VISUAL_FLOW = """PHOTO REALISM (the visual flow of this review). SAMcloud has measured how well the model matches the photos:
per element the depth agreement (model face vs the measured surface), the edge alignment (model edges vs photo edges of
the same direction), the silhouette (photo labels) and seen-empty (the camera sees through it), each with a multi-view
consensus. Batch rows carry this as "realism": score 0..1, depth_offset / edge_offset with move_m [dx, dy, dz] = where
the element should move in plan metres, views = photos that agree / photos that can see it.
THE GOAL is realism up (point cloud AND photos) without losing hygiene (the formal checks).
- Be decisive on clear, consensus-backed deviations: "counter front 18 cm too far into the room, 5 of 6 photos agree" ->
  move it by that amount now (move / align / resize tool with the numbers as reason). A deviation the point cloud
  confirms too needs no further look.
- Be careful with doors, windows and openings (a wrong host wall breaks the IFC) and with deletions: delete only what the
  points AND the photos show as empty (seen_empty in several photos) or a duplicate. What the scan shows is never
  deleted: change its class, name or shape.
- A single photo, low confidence or a mirror / glass / curtain area is not a consensus: measure the points first.
Tools: photo_overlay {element_id} = the model drawn into its best full photos (hidden edges dashed, the element boxed;
drawn from your current edits); mismatch_hotspots {element_id | region} = the worst findings + contact sheets (4
overlays per image); rerender_check {element_ids} = after you edited, the realism of your edits old vs new (keep only
what gets better); compare_to_photos {element_ids} = photo agreement 0..100 per element with the offset in cm and photo
pixels and overlays: compare -> edit -> compare again until it rises; facade_elevation {building, side} (outdoor) = the
facade elevation; scene_overview = the whole-scene pictures. After every batch the changed elements are measured again: an edit that lowers an element's realism is taken
back automatically (check loop), so verify big moves with rerender_check before you finish.
The TODO list of the visual pass names the elements that look wrong in the photos; its items come first. Fix them or say
in the REVIEW line why not."""

VISUAL_FLOW_COMPACT = """PHOTO REALISM: batch rows carry "realism" (score 0..1; depth_offset / edge_offset with move_m [dx, dy, dz] =
where to move it in plan metres; views = photos that agree / can see it). Goal: realism up without breaking the formal
checks. Fix clear deviations several photos agree on (move by move_m); be careful with openings and deletions. Tools:
mismatch_hotspots {element_id} (findings as text), photo_overlay {element_id} (one small photo), rerender_check
{element_ids} (old vs new after your edit). An edit that lowers realism is taken back after the batch. TODO items of the
visual pass come first."""

# weak point clouds: the photo evidence path (indoor tools cloud_quality / photo_evidence and the photo ops)
PHOTO_EVIDENCE_FLOW = """WEAK POINT CLOUD -> PHOTOS. Where the cloud is thin the points miss what the photos show (a dining table
and its chairs as a few points, a half wall, a window without a hole). Work order:
1. Look: mismatch_hotspots {} and cloud_quality {only_thin: true} (where the cloud is thin, what looks wrong or is missing
   in the photos).
2. Check: photo_overlay {element_id} of the element or the place.
3. Measure: photo_evidence {kind, box | wall | target} -> evidence_id (it needs at least 2 consistent camera views).
4. Edit with that id: fit_furniture_from_photos {evidence_id[, target]} (new item, or target = refit an item that looks
   wrong), add_opening {wall, kind, evidence_id}, refit_wall_from_photos {target, evidence_id}.
5. Control: rerender_check {element_ids} of the changed elements; keep only what gets better.
Photo evidence replaces point evidence ONLY where cloud_quality says thin; a dense cloud that shows nothing wins (mirror,
picture, reflection). Such edits carry evidence: photo.
Model what is missing or wrong from the photos: missing furniture (a dining table, its chairs, a wardrobe), glass walls
and windows the points hardly show. You may also write your own modelling script with run_script (read only, it only
proposes edits) or use any other listed tool. Give every edit the parameter evidence (photo | points | mixed). Only a
photo_evidence measurement of the element (or a photo op with its evidence_id) counts as photo proof: such an edit with
at least 2 consistent views whose photo check gets better stays even where the thin points do not confirm it; overlaps, open walls, a second parallel wall, fewer windows or
furniture above the floor are still refused. Measuring and looking have their own budget: the edit and photo calls are
reserved, so do the planned edits, do not stop at the analysis."""

PHOTO_EVIDENCE_FLOW_COMPACT = """WEAK CLOUD -> PHOTOS: cloud_quality {only_thin: true} shows where the points are thin. There:
photo_evidence {kind, box | wall | target} -> evidence_id (2+ consistent views), then fit_furniture_from_photos /
add_opening / refit_wall_from_photos with that evidence_id, then rerender_check. Dense cloud: the points
decide. Edit calls are reserved: apply what you planned."""

# the same geometry check inside and outside
GEOMETRY_CHECKS = {
    "indoor": ("Geometry check (the same inside and outside): walls vertical and closed (joined at corners, no gaps), "
               "openings inside their host wall, furniture standing on the floor (bottom 0 unless wall-mounted), no "
               "overlaps between elements. Where something looks odd in the photos or is missing although the photos "
               "show it, measure it and fix it."),
    "outdoor": ("Geometry check (the same inside and outside): walls / facades vertical and closed, openings inside their "
                "facade, objects standing on the ground, no overlaps between elements; outside also roofs closed and "
                "resting on the facades, facades on the building outline. Where something looks odd in the photos or is "
                "missing although the photos show it, measure it and fix it."),
}

_NO_PHOTOS = {
    "en": "This model cannot see images: the photo tools return no pictures. Decide from the points and measure more.",
    "de": "Dieses Modell sieht keine Bilder: die Foto-Werkzeuge liefern keine Bilder. Entscheide aus den Punkten und miss mehr.",
}
_SCOPE = {"indoor": ("storey", "das ganze Geschoss"), "outdoor": ("site", "das ganze Areal")}


# ------------------------------------------------------------------------------------------ the goal (every provider)
GOAL = {
    "indoor": {
        "en": """THE GOAL of this review (the same for every model): when you are done, the storey is a clean floor plan and
a clean IFC model.
- All walls are right: straight, at the measured place and thickness, closed at the corners, floor to ceiling.
- The interior architecture is right: every room is closed and has a floor and a ceiling; doors and windows are where
  the photos show them.
- The furniture is right: the real type, size and place; nothing cuts through a wall.
- Everything is labelled right: every room has a fitting German and English name; doors, windows and furniture carry
  their real type.
SAMcloud measures this with a quality score (0-100, weighted checks) before and after your review. The score after your
review is what counts. Fix failing checks. Small soft losses need a measured gain in both score and realism. Protect hard checks and hygiene.""",
        "de": """DAS ZIEL dieser Prüfung (für jedes Modell gleich): Wenn du fertig bist, ist das Geschoss ein sauberer
Grundrissplan und ein sauberes IFC-Modell.
- Alle Wände stimmen: gerade, am gemessenen Ort und in der gemessenen Dicke, an den Ecken geschlossen, vom Boden bis zur
  Decke.
- Die Innenarchitektur stimmt: jeder Raum ist geschlossen und hat einen Boden und eine Decke; Türen und Fenster sind dort,
  wo die Fotos sie zeigen.
- Die Möbel stimmen: der echte Typ, die echte Grösse und Lage; nichts schneidet durch eine Wand.
- Alles ist richtig angeschrieben: jeder Raum hat einen passenden deutschen und englischen Namen; Türen, Fenster und Möbel
  tragen ihren echten Typ.
SAMcloud misst das mit einer Qualitätszahl (0-100, gewichtete Prüfungen) vor und nach deiner Prüfung. Es zählt die Zahl
nach deiner Prüfung: Behebe, was die nicht bestandenen Prüfungen nennen, und lass nie eine bestandene Prüfung durchfallen.""",
    },
    "outdoor": {
        "en": """THE GOAL of this review (the same for every model): when you are done, the site model is clean and
correctly built.
- Everything that must be labelled is labelled and has its real type: buildings, trees, manholes, fences, kerbs, site
  walls, pavement.
- It looks clean: straight roof edges, ridges and steps like swissBUILDINGS3D; no phantoms, no duplicates, no
  degenerate faces.
- It is built correctly: heights from the measurements; fences, railings and walls on the right base; the road, the
  pavement and the terrain continue under cars and other movable objects (no hole below a vehicle).
SAMcloud measures this with a quality score (0-100, weighted checks) before and after your review. The score after your
review is what counts. Fix failing checks. Small soft losses need a measured gain in both score and realism. Protect hard checks and hygiene.""",
        "de": """DAS ZIEL dieser Prüfung (für jedes Modell gleich): Wenn du fertig bist, ist das Arealmodell sauber und
richtig gebaut.
- Alles, was angeschrieben sein muss, ist angeschrieben und hat seinen echten Typ: Gebäude, Bäume, Schächte, Zäune,
  Randabschlüsse, Arealmauern, Beläge.
- Es sieht sauber aus: gerade Dachränder, Firste und Absätze wie bei swissBUILDINGS3D; keine Phantome, keine Duplikate,
  keine entarteten Flächen.
- Es ist richtig gebaut: Höhen aus den Messungen; Zäune, Geländer und Mauern auf der richtigen Basis; Strasse, Belag und
  Gelände gehen unter Autos und anderen beweglichen Objekten weiter (kein Loch unter einem Fahrzeug).
SAMcloud misst das mit einer Qualitätszahl (0-100, gewichtete Prüfungen) vor und nach deiner Prüfung. Es zählt die Zahl
nach deiner Prüfung: Behebe, was die nicht bestandenen Prüfungen nennen, und lass nie eine bestandene Prüfung durchfallen.""",
    },
}
_DONE_TITLE = "Definition of done (one line per check of the quality score):"
_FAILING_TITLE = "Quality score before this review: {score}/100. Failing checks, most important first (fix these):"
_FAILING_NOW_TITLE = "Quality score now: {score}/100 (before the review: {before}). These checks still fail:"
_ALL_PASS = ("Quality score before this review: {score}/100. No check fails: keep it that way and look for what the "
             "checks cannot see.")
_LESSONS_TITLE = ("Lessons from earlier projects and from what users asked for (generic rules; apply one where the "
                  "evidence of THIS project fits, never blindly):")
_SCRIPTS_NOTE = ("Helper scripts: tools whose name starts with script_ are helper scripts that proved themselves on earlier "
                 "projects; use them like any other tool. With run_script you can write a small Python function yourself "
                 "for a measurement or a repeated fix that no tool offers (pure computation on the plan data it receives: "
                 "no files, no network). Edits a script proposes pass the same QA as yours. A script that improves the "
                 "score on several projects becomes a permanent tool.")
_SCRIPTS_NOTE_ADOPTED = ("Helper scripts: tools whose name starts with script_ are helper scripts that proved themselves on "
                         "earlier projects; use them like any other tool. Edits they propose pass the same QA as yours.")
_LESSONS_REQUEST = ("Lessons: add the field \"lessons\" to the REVIEW JSON of THIS answer: 0 to 5 generic rules you learned "
                    "in this project that will help on OTHER projects (English, one sentence each, at most 30 words; no "
                    "element ids, no names of places or projects, no coordinates). Only rules the evidence of this review "
                    "supports; an empty list is fine. Example: \"lessons\": [\"{example}\"]")
_LESSON_EXAMPLE = {
    "indoor": "A wall stub made of furniture points is a cabinet front: convert it after a photo confirms it.",
    "outdoor": "A fence at roof height is a railing: set its base to the roof instead of the terrain.",
}
_WISH_SYSTEM = ("You turn one correction a user asked for in a CAD / BIM model into ONE generic rule for an automatic "
                "model review. Answer with the rule only: one English sentence, at most 35 words, that says in which "
                "situation to do what. No element ids, no names of rooms, people or projects, no coordinates, no "
                "explanation, no quotes.")


def knowledge_budget(window_tokens: int | None) -> dict[str, int]:
    """How much of the goal block fits a model: ``{"lessons", "checks", "ids", "line_chars", "chars"}``.

    The goal and one line per check are always there (complete for every provider); a small context window (a local
    model at 16k-24k tokens) gets fewer lessons, fewer element ids per check and shorter lines; ``chars`` caps the
    whole block."""
    window = int(window_tokens or 0)
    if window >= 60000:
        return {"lessons": 20, "checks": 12, "ids": 12, "line_chars": 240, "chars": 11000}
    if window >= 28000 or window <= 0:
        return {"lessons": 12, "checks": 8, "ids": 8, "line_chars": 180, "chars": 7000}
    return {"lessons": 6, "checks": 5, "ids": 5, "line_chars": 110, "chars": 3600}


def compact_goal_spec(window_tokens: int | None) -> bool:
    """True when the definition of done of the quality score goes in compact form (every check id with its short title,
    quality.goal_spec(kind, compact=True)) into the goal block: a known window below 49152 tokens (a local model at
    16k-32k); a large or unknown window gets the full definition."""
    window = int(window_tokens or 0)
    return 0 < window < 49152


def summary_limits(window_tokens: int | None) -> dict[str, int]:
    """``{"limit", "max_ids"}`` for quality.Scorecard.summary_lines(limit=..., max_ids=...) sized like the failing checks of
    the goal block (:func:`knowledge_budget`)."""
    budget = knowledge_budget(window_tokens)
    return {"limit": int(budget["checks"]), "max_ids": int(budget["ids"])}


def _cut(text: Any, limit: int) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: max(1, limit - 1)].rstrip() + "…"


def compress_goal_spec(spec: str, line_chars: int) -> str:
    """The definition of done with every line cut to ``line_chars`` (no line is dropped: one per check stays)."""
    lines = [line.rstrip() for line in str(spec or "").splitlines() if line.strip()]
    return "\n".join(line if len(line) <= line_chars else line[: line_chars - 1].rstrip() + "…" for line in lines)


def failing_lines(failing: list[dict[str, Any]], *, checks: int, ids: int, line_chars: int) -> list[str]:
    """One line per failing check: ``- <id> (weight w, score s): details -> element ids``; the heaviest first."""
    rows = sorted([row for row in failing or [] if isinstance(row, dict) and row.get("id")],
                  key=lambda row: -(float(row.get("weight") or 0.0) * (1.0 - float(row.get("score") or 0.0))))
    lines = []
    for row in rows[: max(0, int(checks))]:
        elements = [str(item) for item in (row.get("element_ids") or [])]
        shown = ", ".join(elements[: max(0, int(ids))])
        if len(elements) > ids:
            shown += f" (+{len(elements) - ids})"
        head = f"- {row['id']} (weight {float(row.get('weight') or 0):g}, score {float(row.get('score') or 0):.2f})"
        detail = _cut(row.get("details") or row.get("title_en") or "", line_chars)
        lines.append(head + (f": {detail}" if detail else "") + (f" -> {shown}" if shown else ""))
    if len(rows) > checks:
        lines.append(f"- ... {len(rows) - checks} more failing checks (lighter)")
    return lines


def _field(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def lesson_lines(lessons: list[Any], *, limit: int, line_chars: int) -> list[str]:
    """Numbered lesson lines (``[user wish]`` marks what a user asked for; one example when the line has room)."""
    lines = []
    for index, lesson in enumerate(list(lessons or [])[: max(0, int(limit))], start=1):
        examples = list(_field(lesson, "examples") or [])
        line = (f"{index}. " + ("[user wish] " if str(_field(lesson, "source") or "") == "user_chat" else "")
                + _cut(_field(lesson, "text"), line_chars + 60))
        if examples and len(line) + len(str(examples[0])) + 8 <= line_chars + 120:
            line += f" (e.g. {examples[0]})"
        lines.append(line)
    return lines


def goal_block(kind: str, lang: str | None = None, *, goal_spec: str = "", score: float | None = None,
               failing: list[dict[str, Any]] | None = None, lessons: list[Any] | None = None, scripts: str = "",
               window_tokens: int | None = None) -> str:
    """The part of the review context every provider gets in the same wording: the goal, the definition of done
    (``goal_spec`` of the quality score), the failing checks with their element ids, the lessons and the script note
    (``scripts``: ``"full"`` = run_script + adopted scripts, ``"adopted"``, ``""`` = none).

    Sized by :func:`knowledge_budget` for ``window_tokens``; when the block is still over its character cap the
    lessons are cut first (from the least relevant end), then the detail of the failing checks.  The goal and the
    check lines always stay."""
    language = _language(lang)
    kind = normalize_kind(kind)
    budget = knowledge_budget(window_tokens)
    lessons = list(lessons or [])
    failing = [row for row in failing or [] if isinstance(row, dict)]

    def build(lesson_count: int, check_count: int, id_count: int, line_chars: int) -> str:
        parts = [GOAL[kind][language]]
        spec = compress_goal_spec(goal_spec, line_chars) if goal_spec else ""
        if spec:
            parts.append(f"{_DONE_TITLE}\n{spec}")
        if score is not None:
            rows = failing_lines(failing, checks=check_count, ids=id_count, line_chars=line_chars)
            if rows:
                parts.append(_FAILING_TITLE.format(score=f"{float(score):.1f}") + "\n" + "\n".join(rows))
            else:
                parts.append(_ALL_PASS.format(score=f"{float(score):.1f}"))
        rules = lesson_lines(lessons, limit=lesson_count, line_chars=line_chars)
        if rules:
            parts.append(_LESSONS_TITLE + "\n" + "\n".join(rules))
        if scripts == "full":
            parts.append(_SCRIPTS_NOTE)
        elif scripts == "adopted":
            parts.append(_SCRIPTS_NOTE_ADOPTED)
        return "\n\n".join(parts)

    lesson_count, check_count = min(len(lessons), budget["lessons"]), budget["checks"]
    id_count, line_chars = budget["ids"], budget["line_chars"]
    text = build(lesson_count, check_count, id_count, line_chars)
    while len(text) > budget["chars"] and lesson_count > 0:
        lesson_count -= 1
        text = build(lesson_count, check_count, id_count, line_chars)
    while len(text) > budget["chars"] and (id_count > 2 or line_chars > 70):
        id_count, line_chars = max(2, id_count - 2), max(70, line_chars - 30)
        text = build(lesson_count, check_count, id_count, line_chars)
    return text


def lessons_in_block(lessons: list[Any], block: str) -> list[Any]:
    """The lessons of ``lessons`` whose text made it into ``block`` (the ones cut for the budget are left out)."""
    return [lesson for lesson in lessons or [] if _cut(_field(lesson, "text"), 40) and _cut(_field(lesson, "text"), 40).rstrip("…") in block]


def batch_score_hint(failing: list[dict[str, Any]], batch_ids: list[str], *, limit: int = 6) -> str:
    """One line for a batch prompt: the failing checks that name objects of this batch ("" when none does)."""
    wanted = {str(item) for item in batch_ids}
    parts = []
    for row in failing or []:
        hit = [str(item) for item in (row.get("element_ids") or []) if str(item) in wanted] if isinstance(row, dict) else []
        if hit:
            parts.append(f"{row.get('id')} ({_cut(row.get('details') or row.get('title_en') or '', 90)}): {', '.join(hit[:8])}")
    if not parts:
        return ""
    more = f"; +{len(parts) - limit} more checks" if len(parts) > limit else ""
    return ("Quality checks that fail for objects of this batch (fix them here, they count for the score): "
            + "; ".join(parts[:limit]) + more + ".")


def final_score_lines(score: dict[str, Any] | None, *, window_tokens: int | None = None, lessons: bool = True,
                      kind: str = "indoor") -> list[str]:
    """Lines of the final turn: the quality score as it is now with the checks that still fail, and the request for
    the ``lessons`` field of the answer."""
    lines: list[str] = []
    budget = knowledge_budget(window_tokens)
    if score and score.get("score") is not None:
        rows = failing_lines(list(score.get("failing") or []), checks=budget["checks"], ids=budget["ids"],
                             line_chars=budget["line_chars"])
        before = "-" if score.get("before") is None else f"{float(score['before']):.1f}"
        if rows:
            lines.append(_FAILING_NOW_TITLE.format(score=f"{float(score['score']):.1f}", before=before) + "\n"
                         + "\n".join(rows) + "\nFix what you can with the tools now; what no tool can fix goes into the "
                         "suggestions.")
        else:
            lines.append(f"Quality score now: {float(score['score']):.1f}/100 (before the review: {before}). No check fails.")
    if lessons:
        lines.append(_LESSONS_REQUEST.replace("{example}", _LESSON_EXAMPLE[normalize_kind(kind)]))
    return lines


def lesson_from_wish_prompt(kind: str, wish: str, examples: list[str]) -> tuple[str, str]:
    """(system, question) of the one short request that turns a user's accepted chat wish into a generic rule."""
    scope = ("an outdoor site model from a drone survey" if normalize_kind(kind) == "outdoor"
             else "an indoor floor plan / IFC model")
    done = "; ".join(str(item) for item in examples if str(item).strip()) or "-"
    return _WISH_SYSTEM, (f"Model: {scope}.\nThe user asked: \"{wish}\"\nThe accepted change: {done}\n"
                          "Write the generic rule.")


def _language(lang: str | None) -> str:
    code = str(lang or "").lower()[:2]
    if code in _LANGUAGE_NAMES:
        return code
    try:
        from samcloud.app.i18n import current_language

        code = str(current_language() or "en")[:2]
    except Exception:  # noqa: BLE001 - prompts work without the UI
        code = "en"
    return code if code in _LANGUAGE_NAMES else "en"


def normalize_kind(kind: str | None) -> str:
    """``"indoor"`` or ``"outdoor"`` (anything else is an indoor plan)."""
    return "outdoor" if str(kind or "").strip().lower() == "outdoor" else "indoor"


def domain_module(kind: str | None) -> Any:
    """The context module of a review kind: :mod:`prompts_indoor` or :mod:`prompts_outdoor`."""
    if normalize_kind(kind) == "outdoor":
        from samcloud.assistant import prompts_outdoor

        return prompts_outdoor
    from samcloud.assistant import prompts_indoor

    return prompts_indoor


def core_rules(lang: str | None = None) -> str:
    """The shared core rules in German or English."""
    return _CORE[_language(lang)]


def review_system(kind: str, lang: str | None = None, *, project_type: str = "", storey: dict[str, Any] | None = None,
                  photos: bool = True, photos_per_batch: int | None = None, goal: str = "", visual: str = "",
                  photo_tools: bool = True) -> str:
    """The complete system prompt of a review turn: the shared core, then ONLY the context of ``kind``.

    ``lang`` picks the language of the core and of the domain principles (the tool reference is English, tool names
    are English everywhere) and the language the model writes its reasons in.  ``storey`` (indoor) are frame facts,
    ``photos`` False tells a model without vision to work from the points, ``photos_per_batch`` is the photo budget of
    one batch (from the context budget of the model).  ``goal`` is the :func:`goal_block` of the run (the goal, the
    definition of done, the failing checks, the lessons); it comes right after the core rules.  ``visual`` ("full" /
    "compact" / "") adds the photo-realism section of the visual flow (:data:`VISUAL_FLOW`); with it, a model that sees
    photos and has the photo-evidence tools (``photo_tools``, not in a lean review) gets the weak-cloud workflow
    (:data:`PHOTO_EVIDENCE_FLOW`) indoors.  The geometry check (:data:`GEOMETRY_CHECKS`) is always added."""
    language = _language(lang)
    kind = normalize_kind(kind)
    module = domain_module(kind)
    scope, scope_de = _SCOPE[kind]
    parts = [_CORE[language], goal, _WORKFLOW[language].format(scope=scope, scope_de=scope_de), module.context(language)]
    facts = []
    if project_type:
        facts.append(f"Project: {project_type}.")
    frame = module.frame_facts(storey)
    if frame:
        facts.append(frame)
    if not photos:
        facts.append(_NO_PHOTOS[language])
    elif photos_per_batch:
        facts.append(f"Photo budget: about {int(photos_per_batch)} photos per batch fit this model's context; spend them "
                     "on the objects that need a look.")
    if facts:
        parts.append(" ".join(facts))
    if visual:
        parts.append(VISUAL_FLOW_COMPACT if visual == "compact" else VISUAL_FLOW)
    if photos and visual and photo_tools and kind == "indoor":
        parts.append(PHOTO_EVIDENCE_FLOW_COMPACT if visual == "compact" else PHOTO_EVIDENCE_FLOW)
    parts.append(GEOMETRY_CHECKS[kind])
    parts.append(_ANSWER.replace("{language}", _LANGUAGE_NAMES[language]))
    return "\n\n".join(part for part in parts if part)


def review_batch_prompt(batch: list[dict[str, Any]], *, index: int, total: int, kind: str = "indoor",
                        context: dict[str, Any] | None = None, lang: str | None = None) -> str:
    """The question of one review turn for ``kind``: the batch objects with their pre-computed fit and the batch
    context (indoor: rooms and neighbours; outdoor: neighbours on the site)."""
    del lang
    batch_context = context or {}
    prompt = domain_module(kind).batch_prompt(batch, index=index, total=total, context=batch_context)
    local_calls_per_object = int(batch_context.get("local_tool_calls_per_object") or 0)
    if local_calls_per_object:
        prompt += ("\n\nLocal-model rule: first read the dossier line, then decide. Use at most "
                   f"{local_calls_per_object} tool call{'s' if local_calls_per_object != 1 else ''} per object; "
                   "apply edits and finish with REVIEW.")
    extra = visual_batch_lines(batch_context)
    if extra:
        head, _, last = prompt.rpartition("\n")
        prompt = "\n".join([head, *extra, last]) if head else "\n".join([*extra, prompt])
    return prompt


def visual_batch_lines(context: dict[str, Any]) -> list[str]:
    """The visual-flow lines of a batch: the todo items of this batch (first task) and how many stay open."""
    import json

    lines = []
    todo = context.get("todo") or []
    if todo:
        lines.append("TODO of the visual pass for this batch (fix these first; each was seen wrong in the photos): "
                     + json.dumps(todo, ensure_ascii=False, separators=(",", ":")))
    open_count = int(context.get("todo_open") or 0)
    if open_count:
        lines.append(f"Open TODO items in later batches: {open_count}.")
    lean = context.get("lean")
    if isinstance(lean, dict):  # The time runs short, the rest is reviewed in lean batches
        lines.append(f"LEAN BATCH (time runs short): decide from the dossier line and the numbers above, at most "
                     f"{int(lean.get('photos') or 0)} photos and about {int(lean.get('tool_calls_per_object') or 1)} "
                     "tool calls per object; fix only clear defects, mark the rest doubtful with the reason.")
    return lines


def review_visual_pass_prompt(worst: list[dict[str, Any]], *, kind: str = "indoor", photos: int = 0,
                              overlays: int = 0, images: bool = True, compact: bool = False,
                              overview: bool = True) -> str:
    """The visual pass before the object batches: the elements with the lowest photo realism (worst first), the
    instruction to look at the contact sheets (``mismatch_hotspots {}``) and the overview pictures, and the request for
    a structured todo list in the REVIEW line (``"todo": [{"id", "issue", "priority"}]``) that seeds the batch order."""
    import json

    scope = "storey" if normalize_kind(kind) == "indoor" else "site"
    rows = worst[: (8 if compact else 20)]
    lines = [f"VISUAL PASS over the whole {scope} before the object batches. The model was compared with {photos} photos; "
             "these elements match the photos worst (realism 0..1, move_m = where to move it in plan metres, views = "
             "photos that agree / can see it):",
             json.dumps(rows, ensure_ascii=False, separators=(",", ":"))]
    if images:
        look = (f"First call mismatch_hotspots {{}} (contact sheets: the model drawn into about {overlays} photos, 4 per "
                "image, worst first)")
        if overview:
            look += " and scene_overview {kind: 'all'} (the whole-scene pictures)"
        lines.append(look + "; photo_overlay {element_id} shows one element in full photos.")
    else:
        lines.append("This model sees no images: the findings above and mismatch_hotspots {} (text) are the evidence.")
    lines.append("Then write the TODO list: every element that clearly looks wrong in the photos or the points, most "
                 "important first, with the suspected issue and the size (\"front face 0.18 m into the room, 5 photos "
                 "agree\"). Do NOT edit in this turn; the batches that follow start with your TODO items. Leave out "
                 "what is only a single-photo or low-confidence finding.")
    lines.append('End with the REVIEW line with the extra field "todo": REVIEW {"elements": [], "suggestions": [], '
                 '"todo": [{"id": "<element id>", "issue": "<what is wrong, with numbers>", "priority": 1|2|3}]}')
    return "\n".join(lines)


CLUSTER_LIMIT = {"lean": 10, "full": 25}


MISSING_FURNITURE_LIMIT = {"lean": 6, "full": 15}


def missing_furniture_lines(items: list[dict[str, Any]], *, lean: bool = False) -> list[str]:
    """The work list of the SAM3 furniture instances without a plan element (check ``indoor.missing_furniture``)."""
    import json

    if not items:
        return []
    rows = []
    for item in items[: MISSING_FURNITURE_LIMIT["lean" if lean else "full"]]:
        rows.append({key: item[key] for key in ("id", "label", "points", "bbox", "room", "in_wall")
                     if item.get(key) not in (None, "", 0)})
    return [f"MISSING FURNITURE (work list): {len(rows)} of {len(items)} furniture instances SAM3 found have no plan "
            "element (largest first). For each one the photos show: photo_evidence {kind, box} -> evidence_id, then "
            "fit_furniture_from_photos {evidence_id} (or add_furniture {box, kind} where the points are dense, or your own "
            "modelling script with run_script); place it where the instance is, standing on the floor, not overlapping "
            "a wall or another item; confirm with rerender_check. Clutter, a reflection or a part of an existing element "
            "-> say so in the REVIEW line (verdict ok / doubtful with the reason).",
            "Missing: " + json.dumps(rows, ensure_ascii=False, separators=(",", ":"))]


def missing_furniture_items(card: Any) -> list[dict[str, Any]]:
    """The findings of the ``indoor.missing_furniture`` check of a scorecard (``[]`` when it passed or is absent)."""
    for check in list(getattr(card, "checks", None) or []):
        if str(getattr(check, "id", "")) != "indoor.missing_furniture" or bool(getattr(check, "skipped", False)):
            continue
        findings = (getattr(check, "metrics", None) or {}).get("findings") or []
        if findings:
            return [dict(item) for item in findings if isinstance(item, dict)]
        return [{"id": str(item)} for item in (getattr(check, "element_ids", None) or [])]
    return []


def review_cluster_prompt(clusters: list[dict[str, Any]], *, kind: str = "indoor", lean: bool = False,
                          missing: list[dict[str, Any]] | None = None) -> str:
    """The inventory turn: the point clusters no model element explains, largest first (a small context window gets
    fewer and shorter rows).  The model adds what is real (add_furniture / add_wall / align / fill_pavement_under ...)
    and names what is noise, a reflection or clutter in the REVIEW line (verdict ok / doubtful with the reason)."""
    import json

    limit = CLUSTER_LIMIT["lean" if lean else "full"]
    keep = ("id", "group", "points", "area_m2", "box", "centre", "z_ln02", "classes", "instances", "room", "warning", "nearest",
            "suggested_fix", "note", "vehicle", "surface_coverage")
    rows = []
    for row in clusters[:limit]:
        item = {key: row[key] for key in keep if key in row and row[key] not in (None, [], {})}
        if lean:
            item.pop("note", None)
            item.pop("nearest", None)
        rows.append(item)
    scope = "storey" if normalize_kind(kind) == "indoor" else "site"
    text = [f"UNMODELLED CLUSTERS of the {scope}: points the model does not explain, largest first ({len(rows)} of "
            f"{len(clusters)}). For each: look (object_dossier U### shows the points and photos; best_photos for more views) "
            "and decide: a real object / wall / structure that is missing -> model it with the edit tools (the "
            "'suggested_fix' is a starting point: check the kind and the box); a wall at the wrong place -> "
            "align_walls_to_line / move_wall; a vehicle in a hole of the road -> fill_pavement_under; noise, clutter, a "
            "mirror reflection or something outside -> leave it and say why. Do not add anything the photos do not show.",
            "Clusters: " + json.dumps(rows, ensure_ascii=False, separators=(",", ":")),
            *missing_furniture_lines(list(missing or []), lean=lean),
            "End with the REVIEW line (elements = the cluster ids with verdict fixed / ok / doubtful and the reason)."]
    if not rows and missing:
        text = [line for line in text if not line.startswith(("UNMODELLED CLUSTERS", "Clusters: "))]
        text[-1] = "End with the REVIEW line (elements = the instance ids with verdict fixed / ok / doubtful and the reason)."
    return "\n".join(text)


def review_final_prompt(summary: dict[str, Any], *, kind: str = "indoor", context: dict[str, Any] | None = None) -> str:
    """The open final turn of ``kind`` over the whole storey / site.  ``context["score"]`` (``{"score", "before",
    "failing"}``) adds the quality score as it is now and the checks that still fail, ``context["lessons"]`` the
    request for the ``lessons`` field; both go in front of the closing line."""
    context = context or {}
    text = domain_module(kind).final_prompt(summary, context=context)
    items = [f"{key}: {task}" for key, part, task, _ in domain_module(kind).CHECKLIST
             if not context.get("part") or context["part"] == part]
    if items:
        if context.get("qa_retries"):
            items.append("Revisit rejected changes with a smaller measured variant if the defect remains. "
                         + " ".join(context["qa_retries"])[:320])
        head, _, last = text.rpartition("\n")
        text = "\n".join([head, "Completion checklist. You own the final model. Measure and fix each defect, then "
                         "recheck against points, photos and available depth. Try variants, sandboxed analysis or reusable "
                         "object rules where supported. Never invent missing geometry. Add a checklist object to REVIEW. "
                         'For each key give "ok: <measurement with unit and source>", "fixed: <new measurement and source>" '
                         'or "open: <blocker>". Unverified claims stay open.', *items, last])
    visual = visual_final_lines(context)
    if visual:
        head, _, last = text.rpartition("\n")
        text = "\n".join([head, *visual, last]) if head else "\n".join([*visual, text])
    if not (context.get("score") or context.get("lessons")):
        return text
    extra = final_score_lines(context.get("score"), window_tokens=context.get("window_tokens"),
                              lessons=bool(context.get("lessons")), kind=kind)
    if not extra:
        return text
    head, _, last = text.rpartition("\n")
    return "\n".join([head, *extra, last]) if head else "\n".join([*extra, text])


def visual_final_lines(context: dict[str, Any]) -> list[str]:
    """The visual-flow lines of the final turn: the photo hotspots that remain and the TODO items still open."""
    import json

    lines = []
    if context.get("hotspots"):
        lines.append("Photo hotspots that remain (worst first; fix what several photos agree on, then rerender_check): "
                     + json.dumps(context["hotspots"], ensure_ascii=False, separators=(",", ":")))
    if context.get("todo_open"):
        lines.append("TODO items of the visual pass not fixed yet: "
                     + json.dumps(context["todo_open"], ensure_ascii=False, separators=(",", ":")))
    if context.get("building_candidates"):  # Buildings with a finding and the tool to fix it (outdoor)
        lines.append("Buildings to repair (id, finding, op to use; rebuild_building when it does not fit at all, never proxies): "
                     + json.dumps(context["building_candidates"], ensure_ascii=False, separators=(",", ":")))
        lines.append(REBUILD_HINT)
    return lines


REBUILD_HINT = ("rebuild_building: send all steps in ONE call (steps: [{\"step\": \"start\"}, {\"step\": \"footprint\", "
                "\"polygon\": [...]}, {\"step\": \"roof\", ...}, {\"step\": \"commit\"}]); step \"status\" shows the draft and how it "
                "measures against the existing building. The draft is kept between turns; a refused commit names what got worse.")


__all__ = ["GOAL", "KINDS", "REBUILD_HINT", "VISUAL_FLOW", "VISUAL_FLOW_COMPACT", "batch_score_hint", "compress_goal_spec", "core_rules", "domain_module", "failing_lines",
           "final_score_lines", "goal_block", "missing_furniture_items", "missing_furniture_lines", "knowledge_budget", "lesson_from_wish_prompt", "lesson_lines",
           "normalize_kind", "review_batch_prompt", "review_final_prompt", "review_system", "review_visual_pass_prompt",
           "splat_hint", "visual_batch_lines", "visual_final_lines"]
