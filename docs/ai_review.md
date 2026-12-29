# AI assistant and automatic AI review

SAMcloud can use a language model to check and improve the DXF / IFC model of a project. There are two ways:

- the **chat** beside the DXF page, where you ask for a change (for example "make this door 80 cm wide"; see [Correcting plans with the AI assistant](assistant.md));
- the **automatic AI review**, which runs by itself while DXF and IFC are generated.

Both are on by default and use your Claude subscription unless you choose another provider. A cloud provider only gets
pictures and plan data after you have saved the AI settings once and agreed. A missing or expired login is reported at the
start of a run; the run then goes on without the AI review and never uses another provider instead. With the Claude
subscription one very small request before a long run also shows a used-up usage limit and names its reset time (too many requests
just now do not stop the review: it is asked again and then starts with a warning). The AI
settings and the project form show which account the `claude` program is logged in with and until when (`claude auth login`
changes it); the account is only shown on the screen and never written to a log, report or shared page.

When the 5-hour limit of the Claude subscription is used up during a run and its reset is known and at most 5 h 15 min away,
the AI review (every storey and the surroundings) and the AI co-decision **wait** until two minutes after the reset and go on
with what is open; the changes so far stay. A run waits at most three times; everything the DXF page queues for one request
(all its storeys) is one run. The waiting time counts towards no time limit and
no learned duration; the summary line and the report name it separately (`limit_wait_seconds`, `limit_waits`). The start page
and the DXF page show until when it waits and offer "Do not wait, export what is there": the run then goes on without the AI.
A Gaussian splat does not start in the meantime, because the waiting computation needs the graphics card again; its page says so.
If the computer sleeps, while waiting or while the AI works, that time is neither silence nor used-up review time.
A weekly limit, an unknown or a more distant reset is not waited for. Automatic runs never use paid extra usage: when the
`claude` program reports it, the session is stopped at once and treated like a used-up limit.

When a limit that is not waited for or an expired login stops a review in the middle, its changes stay and the report lists the open objects. Go on
with only these: the button on the DXF page ("Continue with the open objects") or `--ai-review-fresh open`
(`samcloud.dxf.jobs run_all`, `samcloud.engine.auto_dxf`, `samcloud.drone.run_environment`). If the plan was computed again in
the meantime, everything is checked. Settings:
**Settings → AI assistant**. Defaults: `config/ai_assistant.yaml`. Your own choices are stored in
`<user config dir>/SAMcloud/ai_settings.yaml`. Keys and tokens are stored in `ai_credentials.yaml` in the same folder,
owner-only and outside the repository. The user config dir is `%APPDATA%` on Windows and `~/.config` on Linux / macOS.

## What the automatic review does

After the clean plan (indoor) or the site scene (drone) is built, and before DXF / IFC are written, the AI goes through
**every element once**: walls, doors, windows, furniture, ceiling objects and rooms indoors; buildings, fences, site walls,
curbs, trees, manholes and pavement outdoors. It works in small batches of related elements (`review_batch_size`, default
6, up to `review_batch_size_max` with a large context window). Then there is **one open final turn** over the whole
storey or site.

Already while the geometry scripts run, the AI **co-decides** at uncertain choices (roof form, round or sharp corner, outline, curb edge, door or no opening, room type; setting `co_decide`); geometry fit guards are never overridden and without an answer the script's own rule decides.

For each element it checks the **geometry** against the point cloud and the **type**, looks at the source photos, and
then **fixes** what is wrong. The model is told to decide and act: when a measurement or a photo clearly supports a fix,
it applies it. "Doubtful" is only for cases that stay ambiguous after measuring and looking; suggestions are only for
things no tool can do.

### Two separate contexts: indoor and outdoor

The review has two self-contained agent contexts. The review kind selects one, and the model never sees the other:

- **Default provider and model:** `provider: claude_code` (Claude subscription) and `model: auto-opus` (the newest Opus, currently `claude-opus-5-6`, or `opus` alias). A stored provider choice never switches on its own: installations that still store the former Ollama default are asked once in the project dialog and in Settings whether to switch to the Claude subscription or stay with Ollama (`smtek/Qwen3.8-27B:Q3_K_XL` local default).

| | Indoor (`samcloud/assistant/prompts_indoor.py`) | Outdoor / drone (`samcloud/assistant/prompts_outdoor.py`) |
|---|---|---|
| Focus | rooms, a floor and a ceiling everywhere, walls floor to ceiling, wardrobe-vs-wall logic, doors / windows, room names in German and English | buildings and roofs with straight eaves, ridges and steps, fences and railings, curbs, site walls, trees, pavement, terrain |
| Final turn | room check of every room, open outlines, floor without a room, room names | building heights, phantoms and duplicates, types, consistency of the site |

Only a small core is shared (`samcloud/assistant/prompts_review.py`): evidence first, the point-cloud classes are never
perfect, decide and act, a reason for every edit, the QA gate, undo, suggestions, "the checklists are examples". The
core and the principles of each domain exist in German and English; the tool reference is English. The whole context
is in the repository, so every installation gets the same one.

### What the AI can look at

- `element_fit`: RMS / p90 deviations, point coverage, the measured size and, for walls, the offset of each face. Where
  the measurement is clear the result contains a ready edit call (`suggested_fix`).
- `element_photos`: up to 6 crops of the original photos from different camera positions, the element's box drawn in
  magenta; for a room, overview photos. When no photo shows the whole element, the nearest partly hidden views are
  returned and marked; when no camera sees it at all, the answer says so and names the nearest views.
  `photos_at` shows any box of the plan, for example the wall behind a wardrobe.
- `scene_overview` (`review_scene_overview`, default on): whole-scene context pictures rendered into
  `<project>/reports/ai_visual/<level>/overview/` and cached by input hash. Indoors: the storey top view (classified
  points + walls, openings, furniture, room names and element ids), horizontal cuts at 0.90 m and 1.50 m, one cut per
  room through its long axis and an axonometric view. Outdoors: the site overview (buildings with ids, pavement /
  terrain, fences, trees, curbs, manholes) and, per building, a roof top view (DSM-coloured points + roof edges and
  beams) and one orthographic elevation per main facade (wall points + modelled windows / doors + ground / eaves line).
  The answer is an index of what each picture shows; at most 4 pictures are attached per call. No photos are projected
  yet. A lean review (small context window, below 28k tokens) does not get the tool (its tool budget stays small);
  `overview_index_text` gives the same index without pictures.
- Indoors: `room_check` (floor / ceiling coverage of each room, measured ceiling height, walls that end below the
  ceiling, stretches of the outline without a wall, the contents for the name, floor areas that belong to no room),
  `wall_continuation` (does a wall go on beyond its end, also above furniture?) and `wall_behind` (the wall behind a
  furniture item).
- `points_in_box`, `section`, `fit_surface`; outdoors `profile`, `terrain_height`, `measure_tree`.

Photos are used generously: before every type decision, before every delete and for every doubtful wall, door, window
or wardrobe. How many fit into one batch follows from the model's context window.

### What the AI can change

Indoors:

- walls: move onto the measured surface, thickness, length (also through a span hidden behind furniture), height / up to
  the ceiling, merge, split, add, delete, convert a "wall" that is a wardrobe into furniture;
- doors / windows: resize, move, move to another wall, change the kind (door / window / passage), add a missing one the
  photos show (`add_opening`; refused where the wall points are closed), delete (only with photo evidence or very strong
  point evidence);
- furniture: move, rotate, resize, bottom and top height (`set_furniture_z`, e.g. a wall shelf that does not reach the
  floor), type, add (with points, or with photo evidence where the cloud is thin), refit from the photos, delete;
- rooms: German and English name (`rename_room` with `name_de` and `name_en`), new room on an area without one
  (`add_room`), floor / ceiling height (`set_room_heights`), outline, split, merge.

Every room becomes a floor slab, a ceiling and an IFC space. "A floor and a ceiling everywhere" therefore means: every
enclosed area is a room, its outline is closed and its heights are right. Both room names are stored: the DXF room label
follows the language of the export and the IFC space carries the German name plus the property `NameEN`.

Outdoors: building eave / ridge height, delete for every element type, fence height / position, the height reference of
a fence that is a roof or balcony railing (`set_fence_base`), fence ↔ site wall, merge two pieces of one curb or fence
(`merge_curbs`, `merge_fences`), tree dimensions, tree → shrub, pavement kind, terrain. The straight roof geometry
itself is built by SAMcloud's roof reconstruction, not by the AI.

### Weak point clouds: photo evidence

Where the point cloud is thin, the points miss what the photos show clearly (a dining table and its chairs as a few
points, office furniture, a half wall, a window without a hole). The review then works from the photos:

- `cloud_quality` is the **cloud quality map**: per room and per element the point density, the share of empty cells
  (gaps), the noise of the wall points and `thin`. It is measured from the existing cloud and the plan only.
- `photo_evidence {kind, box | wall | target}` measures in the photos. Furniture, doors, windows and passages: the SAM3
  masks of the classification in at least **two** camera views are triangulated over the COLMAP cameras (visual hull,
  then the box that best redraws every mask); the result is position, size and height. Walls: the multi-view consensus
  of the photo edges (else the depth), the same measurement the bounded photo fit uses. Each measurement gets an id
  (`PE<n>`).
- The edit ops take that id, never numbers from the model: `fit_furniture_from_photos` (a new item, or an existing one
  that looks wrong; a box on the floor, shaped by the furniture reconstruction when it can), `add_opening` with
  `evidence_id`, and `refit_wall_from_photos` (the wall moved along its normal; at most 0.30 m where
  the cloud is thin, at most the photo-fit limit of 0.10 m where it is dense, never when the window coverage drops).
- **Point evidence first:** a photo measurement replaces it only where the cloud quality map says `thin`. A dense cloud
  that shows nothing wins (mirror, picture, reflection).
- Changes made this way carry `evidence: photo` (furniture `fit.evidence`, opening `evidence`, the change note in the
  edit history). They go through the same QA, score guard (incl. photo realism) and edit history as every other edit and
  can be undone. A replay after a recompute uses the stored measurement, no photos.

The workflow in the prompt: hotspots and cloud quality, overlay, photo evidence, edit, `rerender_check`. The same
geometry check holds inside and outside: walls vertical and closed, openings inside their wall, furniture on the floor,
no overlaps; outside also roofs closed and on the facades. Only label rasters and cameras are read for the evidence; no
photo pixels are involved, so the privacy blur of every image sent to a model stays as it is (fail-closed).

**Photos by default.** `text_only: auto` (default) sends photos to every model that can see images and none to a text
model, in the chat and in the automatic DXF / IFC review (indoor and drone); with a vision model the review also gets
`photo_evidence` and `cloud_quality`. Photos are off only when the user switches them off on purpose: "Text only" in the
settings card (saved as `text_only: true` together with the marker `text_only_set_by_user: true`; switching it off again
saves `auto` and drops the marker), "Allow photos in the chat" (`chat_photos`) or `review_photos: false`. An older
settings file with `text_only: true` but without the marker (the previous card wrote that as its default) loads as
`auto`; the next save writes `auto`. Every photo still passes the privacy blur.

### Photo edits get through (tool budget, evidence, acceptance by the photos)

- **Tool budget per turn.** The batch limit stays for measuring and looking. On top of it the edit tools and the
  review's modelling scripts have a reserve (`review_edit_reserve_calls`, 16) and the photo operations with their checks
  (`photo_evidence`, `fit_furniture_from_photos`, `refit_wall_from_photos`, `rerender_check`, `cloud_quality`) have
  their own (`review_photo_reserve_calls`, 12). Exploration can never use these up, so a planned edit is not lost to
  "tool limit hit". These pools (and the photo-phase candidate limits, the attempts total, the gate trials and the repair
  calls) grow with the project when you left them at their default: up to four quarters more, one per 100 elements and
  one per 5 failing checks, at most twice the default (`adaptive_limits` in `review_budget.py`; the report lists them as
  `adaptive_limits`). A value you set yourself, including 0, is never changed. Every applied edit earns one `rerender_check`; a turn after a turn whose edits raised the score gets
  `review_budget_bonus_calls` (8) more edit and photo calls. Hard upper bound of one turn: `review_tool_hard_cap`
  (0 = the sum of the pools, never more than 240); the time limit and the turn cap of the review stay.
- **Evidence per edit.** Every applied edit op stores `evidence` (`photo`, `points` or `mixed`), `evidence_source` and
  `photo_views` in `edits.json`. Only a photo tool is proof (`evidence_source: tool`): a photo op with its stored
  measurement (`fit_furniture_from_photos`, `refit_wall_from_photos`, `add_opening` with `evidence_id`) or a consistent
  `photo_evidence` measurement of the edited element in the same turn; `photo_views` comes only from there. An
  `evidence` the model only passes is a label for the report (`declared`), and the reason text is never read for it. The report counts them
  (`edits_by_evidence`) next to `applied_ops` / `applied_batches` (`applied_edits` counts element changes),
  `edits_photo_verified` (tool-measured photo ops), `tool_counts` (calls per tool) and `tool_budget` (pools, used,
  refused calls per tool).
- **Accepted by the photos.** An edit with tool-measured photo evidence (at least `review_photo_min_views` = 2
  consistent views; a declared label does not count) whose image check got better at its element (photo realism: depth,
  silhouette, edges, seen-empty, as `rerender_check` measures) stays, also when a point check disagrees because the
  cloud is thin there (`cloud_quality`). Without a quality map: indoor counts as thin (`review_photo_unknown_cloud`,
  default `thin`, or `dense`); outdoor (the site has no quality map) counts as thin only when the element has at least
  2 consistent views of a photo tool measurement. The score guard and its
  end rules do not take it back. Hard limits stay a veto: no new overlap furniture-wall / furniture-furniture, walls and
  rooms closed, no second parallel wall, openings in walls, window coverage not lower, standing furniture on the floor.
  A photo edit whose image check gets worse is still taken back.
- **New elements.** An added element that only lowers a point-based mean check a little (`review_added_soft_drop`,
  0.05) is not taken back; the score guard takes back only the ops of the elements a check blames, so an overlapping add
  no longer takes the other adds of its turn with it.
- **Missing furniture work list.** The SAM3 furniture instances without a plan element (check
  `indoor.missing_furniture`) go to the inventory turn as a work list (photo evidence + `fit_furniture_from_photos`,
  `add_furniture` or an own script, confirmed with `rerender_check`).
- **Export after the edits.** After a review that left edits applied, DXF and IFC are exported again and the score is
  measured on the fresh files (`review_reexport`, default on), so no check reports an export older than the edited
  model. Indoor: the level's DXF + IFC. Outdoor / drone: the chain's cad-only path (scene rebuilt with the edits, IFC +
  DXF + publish). Inside the drone chain's own review step nothing is exported from the review: the chain rebuilds the
  scene and its export step follows right after.

### The system drives the photo edits

A local model rarely picks the photo edit tools by itself. The review therefore proposes them:

- **Photo candidates.** Before the inventory turn (indoor, photos on, `review_photo_phase`) SAMcloud measures, by
  itself: every missing furniture instance (photo measurement of its kind in its box -> `fit_furniture_from_photos`,
  at most `review_photo_phase_max_furniture` = 8) and walls where the cloud is thin or whose photo realism is below
  `review_photo_phase_wall_realism` (0.6) and whose photo edges agree on another position (-> `refit_wall_from_photos`,
  at most `review_photo_phase_max_walls` = 4). Each candidate gets its image check before / after (measured on a copy
  of the model). These are system calls: they never count against a turn's tool budget.
  Outdoors the same phase proposes shifts of site elements whose photo / depth offset is consistent (at most
  `review_photo_phase_max_outdoor` = 6).
- **The model answers.** The candidates stand at the top of the turn, one line each: `P1 yes`, `P1 no: <reason>` or
  `P1 adjust` (then the model makes the edit itself with the evidence id). A candidate without an answer is applied and
  judged by the score guard (`review_photo_phase_auto`, default on); a rejected one, one the model made itself, or a
  piece of furniture that is no longer missing after the turn is not applied.
- **Same gates.** Every applied candidate is its own system turn through the same proposal, QA gate, edit history and
  score guard (acceptance by the photos, hard vetoes, check loop). The report has `photo_phase` (candidates, answers,
  status, the guard's result, system calls).
- **Declared photo edits are measured.** When the model labels an edit `photo` / `mixed` without a `photo_evidence`
  measurement of its target, the review measures the target in the photos itself (`review_photo_autoverify`); a
  consistent measurement (>= 2 views) makes the edit tool-backed, so the guard judges it by its image check.
- **Every photo edit is reported.** `photo_accepted`, `photo_vetoed` (with the name of the check that vetoed it) and
  `photo_not_checked` (with the reason, e.g. "only declared by the model" or "only 1 consistent photo view");
  `photo_review` lists all of them.
- **Net quality gain.** The score guard is no longer rigid about small soft losses. A turn whose soft losses are each
  at most `review_added_soft_drop` (0.05) stays when the measurement shows a real net gain on unchanged evidence: the
  total and `realism` both rise by at least 0.05, a point or photo fit check improves, no tracked element (wall,
  opening, building) disappeared, no photo check rises without a new sharp-view digest, and the total, `realism` and
  `hygiene` gates hold. Hard checks (overlaps, closed walls, DXF = IFC, depth / photo vetoes, phantoms, coplanar
  duplicates) are never traded. The tournament uses the same rule.
- **Score guard corrections.** A regression that blames an element of the turn takes back only those ops at once; a
  regression that blames another element is the next turn's task (before, one such regression made every regression
  of the turn an open task and the end rules undid the whole turn). At the end an open regression keeps the
  photo-accepted part of its turn (unless it is a hard limit). The end gate undoes the turns that lowered the score;
  when none did (the turns interact), it tries undoing the others one by one (at most `review_gate_trials` = 8
  scorecards) and keeps an undo only when it raises the score. Only when no trial helps it falls back to the old
  order, so the score still never ends below the start.
- **Rescue of taken-back edits.** After a take-back, the taken-back ops are tried again one element group at a time on
  top of the kept state (at most `review_rescue_trials` = 24 scorecards per turn). A group stays when it adds no
  regression. A group blamed by a DXF = IFC or hard photo / depth veto is never retried.
- **Known export notes.** The notes "export older than / made from another plan_model.json" of the score before the
  review are marked "known before the review": DXF + IFC are exported again after the review and the export checks are
  judged after that export.

### Visible things stay, free shapes, splat pictures

- **Nothing visible is deleted.** Before every removal (also inside a merge or a conversion) the review counts the scan
  points on the element. When the scan shows it and nothing else in the model explains those points, the deletion is refused
  with the hint to change its class, name, size or shape instead. Allowed: a duplicate (the remaining element explains the
  points), and a measured reflection or a person / movable thing (`because`). The chat is not affected: there you decide.
  Curbs, pavements, manholes and markings lie flush with the ground, so the points cannot judge them: only duplicates are
  removed automatically. Without a readable point cloud nothing but a duplicate is removed; the result line, the log and the
  processing protocol then say so.
- **Automatic changes are checked again later.** After a new computation or an undo every change that the AI applied on its own
  is measured again. One that would now take something visible away, or whose replacement you took back, is not applied and
  is listed as no longer valid with the reason; of a larger change only that part is left out, unless the change also creates an element (then all of it is). Changes you asked for in the chat or marked as better are not affected.
- **Names.** `rename_element` and `set_furniture_class` (`name_de`, `name_en`) name furniture and ceiling objects in both
  languages; the name appears in the IFC, as DXF text and in the viewer. `split_room` divides a large room; areas, stamps, IFC
  spaces and the DXF follow.
  Outdoors `rename_element` names any object of the site except the terrain; the DXF text, the IFC name (with `NameDE` / `NameEN`)
  and the viewer show it, and it finds its object again after a recompute.
- **Stairs.** `add_stair`, `set_stair` and `delete_stair` model straight, round / spiral, winding and free stairs with (round)
  landings and curved railings. A stair is refused when the scan does not show its treads or when it ends in the air. It is
  drawn in the DXF, written to the IFC as `IfcStair` and applied again after a new run. When the new run finds the stair itself, the
  AI's one replaces it only if the points back it at least as well.
- **Bent and leaning bodies.** `add_custom_element` also takes `arc` (curved wall, counter, railing), `loft` (leaning wall,
  slope) and rising `sweep` parts; they are written as closed bodies.
- **Visible things stay, free shapes, splat pictures**:
  - **Splat pictures (`splat_view`).** With a current Gaussian splat and `gsplat` ready to draw on the GPU (at least 8 GB free memory and at most 40 % GPU load), the AI may look at an element or target point from a chosen position (both in the automatic review — except lean windows below 28k tokens — and in the chat / collected requests). Up to 6 views per turn (1024×768, 65° FOV by default): indoors the camera must stand inside the building below the ceiling (at a default eye height in the nearest room when no position is given), and positions more than 9 m (indoor) or 90 m (outdoor) from every photo are refused (above 3 m / 30 m a blur warning is returned). The unmasked image is rendered into a temporary folder outside the project, run through fail-closed privacy blur and photo consent, and only the blurred PNG is stored under `processing_cache/splat_views/`. A blurred or empty splat picture is never evidence to delete or move an element, and when the graphics card is busy or `gsplat` cannot draw, the review goes on without it. For review batches, SAMcloud can also pre-render combined splat views of opening and doubtful objects and attach them directly to the batch.
- **Measured shell findings first.** Findings such as a wall through a stair, a hole in a facade or a floating part come
  first in the work order when the check exists.

### Safety

Every edit needs a **reason** (the measurement or what the photo shows); an edit without one is refused. Every change
passes the same SAMcloud QA as a chat change and is stored in the edit history. If the QA rejects the changes of a batch,
the edits are tried again one by one and only the ones that fail are dropped. The QA also rejects an edit after which a room
or slab outline leaves the plan (more than 5 m beyond its bounding box) or a room's perimeter grows more than 3×; the
finding names the room. You can **undo** it in the change list of
the DXF page, and it is re-applied when the plan is recomputed. Nothing is added without points or photos. When the AI
is off, cannot be reached or fails, the DXF / IFC come out exactly as without it. The run log then shows the reason and
what to do.

### Privacy blur (always on)

Persons, faces, screens and licence plates are pixelated in **every** image that goes to any AI provider (local Ollama, Claude, OpenAI,
OpenRouter, "Other") and in every image saved into `<project>/reports/ai_dossiers`. This is a fixed safety rule, not a
UI switch: `privacy_blur: false` in a yaml file is ignored with a warning.

- **Masks.** The **Pixelate photos** pipeline step right after SAM3 classification (and the privacy step on laser scans) finds people, screens and licence plates in all aligned photos and caches small masks under `<project>/processing_cache/privacy_masks/` without changing the original photos, so the AI review normally finds them ready. Nothing new is computed for valid masks and interrupted runs continue. If that step failed or a mask is still missing or stale, a separate pre-step runs SAM3 on the photos the review needs (worst elements first); screen outlines that an earlier classification already recorded (`products/classified/screen_masks.json.gz`) are reused. A changed photo or prompt set rebuilds the mask.
- **Fail-closed.** A photo whose mask is missing or stale is withheld (`photo withheld: privacy mask missing`); it is
  neither sent nor saved unblurred, and only its text stays.
- **GPU.** With less than `privacy_min_gpu_gb` (default 6) free GPU memory SAM is not loaded and the photos are withheld,
  so the mask step never competes with Ollama.
- **Photo choice without GPU.** When masks cannot be built right now (too little free GPU memory), the review
  searches a longer candidate list and prefers photos that already have a valid mask.
- **Time budget.** `privacy_prestep_s` (default 0 = automatic) is the time of the mask pre-step: 30 s plus 4 s per photo,
  at least 240 s and at most 900 s; a value above 0 is a fixed budget. Photos whose mask is not built in time are masked
  on demand or stay withheld.
- **Screen precision.** A screen mask is kept only when it is confident (`privacy_screen_min_conf`, 0.5), small enough
  (`privacy_screen_max_share`, 0.12 of the image; up to `privacy_screen_close_max_share`, 0.45, for a border-touching
  TV close-up) and roughly rectangular (`privacy_screen_min_fill` 0.8 for reused polygons,
  `privacy_screen_sam_min_fill` 0.55 for SAM instances); a reused polygon covering more than `privacy_window_iou_max`
  (0.3) of a SAM `window` is dropped. Persons and faces are never filtered by these rules. The settings are described in
  [configuration.md](configuration.md).

### Shape probes and furniture out of walls (indoor)

Before the first turn the deviation QA ranks the furniture against the scan. The worst unclean items (P90 above 0.15 m,
size off by more than 0.25 m, inside a wall body or floating) get an evidence line in their batch row. Kinds with a
structure (table, desk, chair, stool, shelf, sofa) get a TRELLIS shape probe first (cached, at most
`review_shape_probes`; without WSL / TRELLIS / a free GPU the line says "unavailable"). Cabinets, kitchens and
built-ins only get their deviation line. A `set_furniture_structure` proposal is passed on only when the photos cover at
least `review_shape_probe_min_coverage` of the TRELLIS mesh, otherwise it is marked "not reliable". The AI decides.
TRELLIS meshes never go into DXF or IFC.

After the review edits, furniture reaching into a wall body is moved out by at most 20 cm (size kept, one undoable edit);
deeper overlaps stay and are reported in the review report (`wall_guard`).

## Self-improving review

Every review, with every provider (Ollama, Claude subscription, Claude / OpenAI / OpenRouter with a key), works towards
the same goal and learns from each project. The more projects go through SAMcloud, the better the next review gets.

### One goal and a quality score

Before the review starts, SAMcloud computes a **quality score** (0–100) from weighted checks of the plan or
site: indoors for example closed rooms with a floor and a ceiling, walls floor to ceiling, room names in German and
English; outdoors for example labels, straight roof edges and a road that continues under cars. The model gets, in the
same wording for every provider:

- **the goal**: a clean floor plan and IFC (indoor) or a clean, correctly built site model (outdoor);
- **the definition of done**: one line per check of the score;
- **the checks that fail now**, the most important first, with the ids of the elements they name; each batch prompt
  also names the failing checks of its own elements;
- **lessons** from earlier projects (see below).

The size follows the model's context window: a small local model gets fewer lessons, fewer element ids per check and
shorter lines, but always the whole goal and one line per check (at most about 7 % of its window). The final turn shows
the score as it is then ("these checks still fail"). With `score_guard: true`, SAMcloud measures the score after every
editing turn and takes back a regression unless the review fixes it or the turn shows a net quality gain (see "Net
quality gain"); the final guarded score stays at least the starting score. After the review the
score is computed again. The run log, the
report file and the AI card of the DXF page show **score before → after** and the checks that still fail. Each run is
recorded in `<project>/reports/ai_quality_<level>.json`.

### Visual review flow

With `review_visual_flow: true` (default), photo realism is measured once per review. A visual pass shows the model
drawn into about every 10th measured photo (`review_overlay_share: 0.1`, worst elements first) and lets the AI write a
todo list that seeds the batch order. Every photo still passes the privacy blur fail-closed: a photo without a mask is
withheld and only its text stays.

After every stored batch the changed elements are re-measured. An edit that lowers an element's photo realism (0..1)
by more than `review_realism_drop: 0.03` is taken back; this extends the score guard.

| Tool | What it returns |
|---|---|
| `scene_overview` | whole-scene pictures (indoor storey / cuts / rooms / axonometric; outdoor site / building roof + facades); switch `review_scene_overview: true`, a lean review below 28k tokens does not get it; `overview_index_text` gives the index without pictures |
| `photo_overlay` | the model drawn into 1–4 full photos |
| `mismatch_hotspots` | the worst findings with contact sheets |
| `rerender_check` | old vs new realism of this turn's edits |
| `compare_to_photos` | per element the photo agreement 0–100, the offset model minus photo in cm and in photo pixels, `move_m` and overlays of the current model; a repeat shows before / change / verdict (compare → edit → compare) |
| `facade_elevation` | outdoor orthographic facade elevation (`{building, side}`) |

**Photo agreement.** The review report adds `photo_agreement_before` / `photo_agreement_after` (mean agreement of the
measured elements) and writes `reports/photo_agreement_<scope>.json` (per element agreement, cm / pixel offset,
consensus); the processing protocol lists it in the appendix. Projects without depth maps (e.g. a 360 site capture)
are compared on photo edges and silhouettes only (`depth: false`); the review guards and the scorecard use that
measurement only with `photo_realism_without_depth: true` (default `false`: no photo realism for such projects). CLI: `python -m samcloud.assistant.photo_compare --project <p> --kind
indoor|outdoor --elements W001,F003 --out <folder>` (read only on the project; overlays pass the privacy blur).

**Realism vs hygiene in the scorecard.** The quality score keeps the weighted total (0–100) and adds two headline
values: `realism` (point cloud + photos) and `hygiene` (formal checks). Auto apply and the tournament / check loop
compare both.

**Shared review profile.** Every provider uses `review_provider_profiles.default`: 24 images per turn,
four per call, a 1568 px long side, parallel tools, high effort (extra high for Opus), 32,000 output
tokens and a 600-second request timeout. Small context windows reduce these budgets. The review log and
the report's `profile_reductions` list show the effective window and the reduced values.

### Lessons

A lesson is a short, generic rule in English, for example "A wall stub made of furniture points is a cabinet front".
There are three sources:

- **shipped**: `samcloud/assistant/knowledge_base/indoor.jsonl` and `outdoor.jsonl`, part of SAMcloud;
- **review**: at the end of each review the model may write 0–5 rules it learned on this project;
- **your chat wishes**: when you ask the assistant on the DXF page for a change and the change is accepted (accept
  button, or applied directly with full control), SAMcloud turns your wish into a generic rule. The active model writes
  it in one short request; if that is not possible, a template rule with your sentence is used. The accepted operation
  is kept as an example. The list **"What you wanted improved"** in the assistant
  panel and on the settings page shows the date, the rule, the example and how often it helped since. You can disable
  or delete a lesson there. Both only mark it; nothing is removed from disk.

Each review puts the lessons that fit the project best into its prompt: matching element types and failing checks
first, then helpful and recent ones. Similar rules are stored once and counted. After the review every lesson in the
prompt is credited with the change of the score: it counts as "helped" when the score went up and "hurt" when it went
down. A lesson that hurt at least 3 times more often than it helped stays stored but is left out of later prompts.

Lessons are scrubbed before they are stored: no file paths, URLs, e-mail addresses, user or computer names, project
names, coordinates or real element ids in the rule text. Examples keep only the operation, the element id, numbers,
fixed values and generic room names such as "Flur / Hall".

### Own scripts

**Own scripts.** The review AI may write a small Python script (tool `run_script`) when no tool measures what it
needs. The script only gets a JSON snapshot of the plan / scene and only returns measurements and edit proposals;
the proposals pass the same QA gate as every other edit. Before it runs, the code is checked: only `math`,
`statistics`, `itertools`, `functools`, `collections`, `numpy` and `shapely` may be imported; no files, no network,
no `os` / `sys`, no `open` / `exec` / `eval`, no private attributes. It runs in a separate Python process with an
empty working folder, without your API keys or tokens in its environment, with a time limit (`scripts_timeout_s`,
20 s), a memory limit (`scripts_memory_mb`, 1 GB) and, on Windows, a Job Object that does not let it start another
process. Every script is kept as a candidate in `<user config dir>/SAMcloud/ai_knowledge/scripts`. It becomes a
permanent tool (`script_<name>`) for every later review when it ran on at least 3 projects, every time with an
accepted edit or a used measurement, never lowered the score, raised it on average, had less than half of its edits
rejected by the QA and did not crash in its last 3 runs. A script that fails in 3 runs in a row is retired (kept,
no longer offered). "Export to repo" also writes the adopted scripts to `samcloud/assistant/scripts_library`,
without comments and with counts only. A script with a path, a project name or absolute coordinates in it is not
exported. Switch scripts off with `scripts_enabled: false` or the environment variable `SAMCLOUD_AI_SCRIPTS=0`.

Indoors the snapshot also has read-only modelling data: `plan` (walls, openings, furniture and rooms in plan metres),
`photos` (per camera a 3 x 4 matrix `P` from plan metres to mask pixels and the SAM mask contours per class; never photo
pixels) and `cloud_quality` (the thin rooms and elements). A script still only returns proposals; the QA gate and the
score guard (incl. photo realism) decide.

**Limits of the sandbox.** It is several layers inside your user account, not an operating-system security boundary
like a virtual machine. A memory-corruption bug in Python, numpy or shapely could in theory get past the in-process
checks; the time, memory and process limits still apply. Network access is not blocked by a firewall rule. It is
unreachable because the script cannot import or reach any network module and a runtime hook refuses socket use.

A model with a small context window (below 28 000 tokens) is not offered `run_script`, only the adopted scripts.

#### Script tournament

The switch `scripts_tournament` (default **on**) runs an expert-script tournament; `scripts_enabled` still gates it. When on, the slot tournament runs **before** the review batches: all active
versions of every task slot run on a copy, and the best is applied through the edit history (undoable) after the QA
gate and the score guard on **both** realism and hygiene.

- **Slots.** Each slot is one recurring modelling task. Versions are stored under
  `<user config dir>/SAMcloud/ai_knowledge/scripts/<slot>/vN.py` with a `ledger.jsonl`; `v0` is the built-in pipeline
  (no file, never retired). Active versions per slot are capped by `scripts_slot_max_active: 6`; a retired version
  moves to `<slot>/retired/` and is kept, never deleted. Indoor slots return edit operations; the outdoor plugin
  slots `facade_plane`, `roof_faces` and `pavement_boundary` run inside the drone reconstruction steps and are on by default like the
  tournament; `SAMCLOUD_SLOT_PLUGINS=0` or `scripts_tournament: false` switches them off (built-in `v0` only).
- **Winner rule.** A version wins when the QA passes, there is no regression, its quality score beats `v0` by at
  least `scripts_tournament_min_gain: 0.05` points and neither realism nor hygiene drops. Ties go to fewer
  operations, then more past wins. Each version run has `scripts_tournament_timeout_s: 20`.
- **Improve tool.** `improve_slot_script` lets the AI add improved versions
  (`scripts_tournament_max_new_per_run: 3`); `scripts_tournament_max_merge: 4` extra versions are merged per slot
  for elements the winner did not touch.
- **Retire rule.** After `scripts_retire_min_runs: 10` runs, a version with 0 wins or a negative mean delta on at
  least `scripts_retire_negative_share: 0.6` of its runs retires; the best version is never retired. While more
  than `scripts_slot_max_active` versions are active, the worst proven one retires.

A version also has to keep the DXF = IFC model consistency of the base plan, and its result must pass the net-gain rule.

The optimisation loop in `samcloud/bench/optimize_loop.py` repeats reviews with the tournament on:

```
python -m samcloud.bench.optimize_loop --projects <project>_bench --runs 3 --provider claude_code
```

`--provider fake` is deterministic and needs no network or budget. `--workspace light` (default) works on a light
copy under `<drive>:/SAMcloud_optimize/<project>_opt` and never writes the bench project; `--workspace inplace`
works on the project directly. Further options: `--photos`, `--keep-edits`, `--no-holdout-refresh`, `--work-root`
and `--overlay`. Each run writes `<report-dir>/<loop>_run<N>.json`; the loop writes `<loop>_summary.json`.

### Where the data lives and "Export to repo"

Each installation learns locally in `<user config dir>/SAMcloud/ai_knowledge/` (`%APPDATA%\SAMcloud\ai_knowledge` on
Windows):

| File / folder | Content |
|---|---|
| `lessons_indoor.jsonl`, `lessons_outdoor.jsonl` | the local lessons with their counters and status |
| `quality_ledger.jsonl` | one line per review: anonymous project hash, kind, score before / after, provider, model |
| `scripts/` | script candidates, adopted and retired scripts with statistics; tournament slots with `<slot>/vN.py` and `ledger.jsonl` (retired under `<slot>/retired/`) |

The settings card **"Self-improving"** shows the counts (lessons local / shipped, scripts candidate / adopted /
retired) and the score trend of the last reviews. The button **"Export to repo"** first shows a
preview: how many lessons are new, already in the repository or stay local, which scripts are new, changed, already
there or stay local because of private content, and the target folders. Nothing is written before you click **"Save now"**. Then it saves the general lessons in `samcloud/assistant/knowledge_base/<kind>.jsonl` and the
adopted scripts in `samcloud/assistant/scripts_library/` and lists the written files. SAMcloud never runs git: review
the files and commit and push them yourself in a terminal (for example `git add samcloud/assistant/knowledge_base
samcloud/assistant/scripts_library`, `git commit`, `git push`). After that everybody who downloads SAMcloud gets them. The export scrubs everything a
second time and strictly. Your own wish sentences never leave the machine, and only lessons that are active and did not
hurt more than they helped are exported. A rule that says the same as a shipped one is merged into it. Files are only
written or extended.

### Depth maps, own elements, own tools, attempts and DXF = IFC

The point cloud is photogrammetry only. The review therefore measures every photo edit against the photos **and** the
depth maps of the photos, with the local model the same way as with the cloud models (the system measures; no image
goes to a model for this).

- **Depth evidence.** Indoor projects use the depth priors aligned to COLMAP (`processing_cache/dense/depth_prior/`,
  only when `depth_prior.json` is complete and its median fit error is at most 0.06; a view whose fit failed has no
  file and is never used). Without them COLMAP's own depth maps are used. Outdoor projects have the priors too when
  the outdoor depth model ran (`outdoor_depth` in `config/colmap.yml`). With priors, COLMAP's depth maps are measured
  next to them: every measurement lists both sources with their score and whether they agree (`agree`, `disagree`,
  `single`), and a before/after comparison falls back to COLMAP when only COLMAP measures the surface. Per element and
  photo the model surface is compared with the measured depth: median distance and share of pixels within
  5 cm + 2 % of the distance. At least 2 photos must agree. The photo candidates show it as a number
  (`depth 0.56 -> 0.82 (4 views)`), a photo furniture box is moved / raised to fit the depth maps (at most 30 cm), an
  edit whose depth evidence gets worse is taken back, a better one counts as image check. Without depth maps the
  report says `depth: unavailable (<reason>)` and everything works as before.
- **Own elements.** `add_custom_element` builds what no family fits (fireplace, counter, dormer, canopy)
  from up to 24 primitives (box, cylinder, extrusion, sweep). It is drawn in the DXF (outline) and written as real
  bodies in the IFC (`IfcBuildingElementProxy` or `IfcFurniture`). It is checked like every edit and can be undone.
  It needs a short German and English name (`name_de`, `name_en`); one is enough when the label tables know it. DXF and
  viewer show the name of the chosen language.
- **Own tools that are kept.** The model can define an object type (`define_object_type`: parameters with bounds and a
  recipe of primitives) and place it (`place_object_type`). A type whose elements stay in the model (not taken back,
  score not lower) is stored in the library (`<knowledge folder>/learned_tools`, setting `review_learned_dir`) as
  *candidate*, becomes *trusted* after 2 projects and *retired* when it is taken back twice. The next review offers
  the library types. Trusted types are never added to SAMcloud by themselves: `learned_tools.export_trusted(folder)`
  writes them with an index for a review. Own scripts keep their store and sandbox (see "Own scripts").
- **Several attempts.** `attempt_variant` measures up to 3 variants per element (5 per room) on a copy without
  applying them and answers with the numbers and the reason of a dropped variant. The best variant is applied at the
  end (or with `finish`), else the model stays as it was. The model may add its own verdict (`self_check`); a strong
  disagreement is noted in the report. Attempts have their own pool and never use the exploration budget.
- **DXF = IFC.** After every turn the guard compares the plan with the IFC scene of the exporter (walls, openings,
  rooms, furniture, own elements: 2 cm, 0.5 deg, counts, one storey per level). An edit that makes the export deviate
  is taken back. After the re-export the DXF and IFC files are compared too (`dxf_ifc_consistency` in the report). The check matches
  walls geometrically (merged collinear walls count once), compares openings by global position, ignores angle / bottom
  noise of grounded and near-square furniture, reads the DXF furniture block positions and the newest IFC, and counts
  a deviation once. A deviation that exists before the review is reported, not blamed on an edit. The review export uses
  the same DXF language as the final export, so the label check does not drop the score there.

Report fields: `depth_evidence`, `photo_review[].depth`, `photo_phase.rows[].depth`, `learned_tools`, `attempts`,
`dxf_ifc_consistency`.

### Completion checklists

The open final turn (each part of a split final turn too) carries a short completion checklist of the domain.
Indoor: windows, furniture, storeys. Outdoor: roofs, terrain, site walls, fences, markings, curbs. The model answers
each key in the `REVIEW` object with `ok: <measurement with unit and source>`, `fixed: <new measurement and source>` or
`open: <blocker>`, and rejected changes are named so it can retry a smaller variant. After all take-backs SAMcloud
checks the answers against the final model (`review_checklist.py`). A topic is `verified` only when the answer has a
measured value, photos were delivered, and the matching scorecard checks pass (outdoors also the line fits of site
walls, curbs and markings; indoors complete window measurements). Everything else stays `open`.

### Repair before the end gate

At the end of a review the score guard takes back what is still worse than at the start (an open regression, or the
total / `realism` / `hygiene` below its start). Before it does, the model now gets the findings in its own repair turn
(same provider, same tools: photos, depth, `add_custom_element`, `attempt_variant`):

```
END GATE 1/2 - the review is about to end. These findings would be taken back:
G1 indoor.rooms_enclosed 1.00 -> 0.60 (turn 4) | blames O001 | turn changed W002 | planned: undo turn 4
```

It answers one line per finding: `G1 fix` (repair it now with the edit tools), `G1 undo` (accept the take-back) or
`G1 keep: <reason with a measured value>`. A repair edit goes through the same QA gate, score guard and photo / depth
checks as every edit and can be undone. `keep` only counts when SAMcloud's own measurement supports it (the image check
of the turn's elements better since the start - photo realism and / or depth maps - in a thin cloud, nothing worse, no
hard limit). Hard limits are never negotiable (overlaps, duplicate / parallel walls, closed walls, window coverage,
furniture on the floor, DXF = IFC). No answer or a broken answer: the take-back as before. Then the gate measures again;
at most 2 rounds and 24 tool calls (`review_gate_repair_rounds`, `review_gate_repair_calls`), the time and token limits
of the review stay. Indoor and outdoor, every provider.

Report fields: `gate_repair` (`rounds`, `findings[]` with `id`, `check`, `before`, `after`, `elements`, `turns`,
`answer`, `outcome` = `fixed` | `kept` | `undone` | `stays`, and the counters `fixed` / `kept` / `undone`) and
`end_gate_undone` (`edit_id`, `turn`, `elements`, `reason` = `end gate: <check> <before> -> <after>` of every edit the
end rules took back; the reason is also stored on the edit in `edits.json` as `end_gate_reason`). With
`end_gate_undone` the state "all edits before the end gate" can be rebuilt.

### Smarter review: sheets, root cause, views, scale, order, rejections, rules, auto stage

Long reviews of large drone sites lost time and edits to rejected turns, elements that were never looked at when the
time limit hit, and weak photo checks. The following parts address this, the same for every provider and for indoor
and outdoor:

- **Comparison sheets** (`samcloud/assistant/review_sheets.py`): one image per view = photo | model before | model after
  | overlay, with the element's photo realism before -> after in the caption. `rerender_check` and `attempt_variant`
  return it as an image, so the model sees at once whether a fix fits. Every sheet is stored under
  `products/assistant/<scope>/sheets/` (at most `review_sheets_max` = 40 per run). The photo goes through the privacy
  blur first; without a valid mask there is no sheet (fail-closed).
- **Root-cause probe** `probe_mismatch` (read-only tool): for an element, a failing check or a photo hotspot it names
  the face / edge, the offset in m and the angle in deg against the points, the covered share, plus the depth-map and
  photo-label numbers, e.g. `building-1 east facade 0.28 m outside the wall points, 86 % of the face` and the advice
  `move the east facade by -0.28 m ...; run check_edit before applying it`.
- **Spread photo views**: the photos of an element are no longer the 24 most similar views of one flight line. The
  ranked candidates are reordered by farthest-point sampling over (azimuth, distance class); the best view stays the
  first pick. The dossier stores `photo_coverage` (azimuth sectors of 45 deg, distance classes, largest gap,
  candidates).
- **Scale check** (`samcloud/assistant/scale_check.py`, report field `scale_check`): from known dimensions (door height
  2.0-2.1 m, step 0.15-0.19 m, parapet / railing 0.9-1.1 m, storey height 2.6-3.2 m from the window rows) it reports
  the scale factor, the basis (which elements) and the uncertainty. Above 3 % deviation (`review_scale_warn`) the goal
  block carries a warning. It only measures; nothing is scaled.
- **Order and time budget** (`samcloud/assistant/review_priority.py`, report field `coverage`): outdoor batches start
  with the buildings, the rebuild / building candidates and the elements of a failing hard check, then large defects
  and the todo items, small items (short fences / posts, small walls, short curbs, manholes) last. Indoor keeps its type
  order (walls, openings, furniture, rooms). When the measured pace says the rest does not fit the time left, the rest
  is reviewed in lean batches (`review_lean_batch_factor` x the batch size, `review_lean_photos` photos, the dossier text
  as the overview) instead of not at all. `coverage` = reviewed / lean / skipped with the reasons and the
  `must_review_skipped` ids (should stay empty).
- **Fewer rejected edits**: `check_edit` (read-only tool) is a dry run of planned edit ops on a copy: the QA gate, the
  hard vetoes, photo / depth evidence and the score estimate, answered with `pass` / `risky` / `fail` and the reasons
  (check, before / after, what would pass). A rejected QA turn now gets the same concrete feedback. A large rejected
  turn (more than 30 edit calls) is no longer dropped as a whole: the edits are grouped by target and salvaged by
  bisection (at most 24 QA runs). The report has `rejection_log` (per turn: rejected changes, findings) and
  `rejections` (the table below for the run).
- **General rules** (`samcloud/assistant/knowledge_base/rules.jsonl`, `samcloud/assistant/knowledge/rules.py`): rules
  with id, text, related check and scope (outdoor / indoor / both) in the goal block: no proxies on roofs (close roofs
  with real slabs), parapet consistent per building, straight facades with sharp corners or one clean arc, windows in
  the facade plane, shrubs and trees separate (never pulled into the terrain), terrain under buildings without spikes,
  a badly wrong building -> `rebuild_building` instead of many patches, windows visible on the facade (openings in the
  facade plane), no edges where there are none (a facade is one straight plane without sub-segments or kinks), a
  nearly rectangular building stays a rectangle with sharp corners (arcs only when photo and points prove them), road
  markings as clean lines / polygons above the road surface; buildings with failing window / facade / corner checks
  are reviewed first; plus the rules made from frequent rejection
  reasons (avoid X because Y) and, per project, the rules from the rejections of its last review. A 16k context window
  gets no rules block (no room); 24k gets the two most important ones.
- **Auto stage without an LLM** (`samcloud/assistant/auto_stage.py`): library scripts go candidate -> trusted ->
  **auto** (trusted, proven on >= 3 projects, >= 80 % accepted edits, no hard-veto violation; demoted after a hard
  veto, two runs that were taken back or an acceptance below 60 % in the recent runs). Each script has a trigger
  (the checks that failed / the element types it edited in its proven runs) and a success statistic per project. In
  the `ai_review` step (drone chain and indoor workflow, through `run_review_step`) the auto tools run first, also with
  `--ai-review 0` or without a provider: the same edit dispatch, QA gate, score rule (no hard check, no score drop),
  depth / photo checks; a worse result is taken back, a good one is stored as an undoable edit with
  `source: auto_tool` (a fresh review undoes it with the review edits and the stage runs again). Report field
  `auto_stage`. Setting `review_auto_tools` (default true).
- **Learned entries in the repository** (`samcloud/assistant/learned_repo.py`): a trusted / auto entry whose
  measurement says it is better (proven runs through the same QA gate, hard vetoes, photo / depth evidence and score
  guard, at least one score gain, no run worse, failed or with a hard veto; the model's claim never counts) is written
  by the promotion code to `samcloud/learned/<indoor|outdoor>/<objects|checks|ops>/<id>/` (`script.py` or
  `entry.json` + `meta.json` with trigger, scope, stats per project, provider / model, created / updated, state,
  hash) and so becomes part of the next commit without a human review. Everything else stays in the local candidate
  store outside the repository. The pipeline loads `samcloud/learned/<kind>/**` of its scope plus the local store; an
  entry that throws or makes a value worse in a project is retired (state in `meta.json`) and never applied
  automatically again. Scripts never write there: they run in the sandbox (no file, network or process rights) and
  only return edit proposals. Setting `review_learned_repo_dir` ("" = `samcloud/learned`, created on first promotion).

Typical reasons why edits are rejected, and what the review now does about them:

| Reason | What it is |
|---|---|
| QA gate (CAD / BIM rules) | the SAMcloud QA refuses the edits of a turn; the findings are logged and fed back, a large turn is salvaged by bisection |
| depth veto | the depth maps contradict the edit (for example a deleted wall or fence that the depth maps confirm): taken back |
| score guard | a quality check fell: the turn is taken back |

Tool errors (refused calls: unknown op / target, wrong parameters) and edits declared `photo` / `mixed` without a photo
measurement are **diagnostics**, not rejections: they appear in a separate table (`diagnostics`), and the report has
`tool_error_details` (per tool and error key: count and up to 3 example arguments). An edit without a photo
measurement still does not count as photo evidence.

The frequent reasons are rules now (`R-qa-whole-turn`, `R-depth-delete`, `R-photo-evidence`, `G-check-edit` in
`samcloud/assistant/knowledge_base/rules.jsonl`).

Report fields: `scale_check`, `coverage`, `sheets`, `rejection_log`, `rejections` (with `diagnostics`), `tool_error_details`, `rules_used`, `k8_tools`,
`auto_stage` (in the step report of `run_review_step`).

### Switching learning off

Switch off **"Learn from every run"** on the settings page (`knowledge_enabled: false`). Then nothing new is stored, and the
reviews use only the lessons shipped with SAMcloud. The quality score is still computed and shown. Helper scripts have
their own switch (`scripts_enabled`). To start from scratch, switch learning off. The local files stay where they are.

## Chat changes and the shared review session

The DXF / IFC chat uses the same provider choice as the automatic review and can apply a proposal itself (see [Correcting plans with the AI assistant](assistant.md)).

### Apply mode Auto

`apply_mode` in the project's `ai_review` settings decides what happens to a proposal that passed the QA:

| Value | Behaviour |
|---|---|
| `""` | legacy tool-tier behaviour (full control decides) |
| `yes` | apply the QA-passed proposal directly |
| `no` | keep the proposal pending |
| `auto` | apply only when measurably better |

With `auto`, SAMcloud measures on a copy: nothing may regress beyond tolerance, and either photo realism or
point-cloud realism must be better, or the wish is an explicit cosmetic rename / type / delete / text change.
Otherwise the proposal stays pending with the reason (`not better`, `regression`, `unmeasured`) and the numbers.

### "Better" / "not better" and undo

After a change was applied the user can say "better" or "not better". "Not better" undoes the change and stores a
negative lesson (or switches off the wish's positive lesson); "better" counts the wish's lesson as helped. Both
verdicts are stored on the edit record.

Every accepted chat change, queue request, automatic AI review edit, auto-stage edit (`source: auto_tool`), and the
post-review `wall_guard` shift is saved in `edits.json` and listed under **Changes** on the DXF / IFC page. Clicking
**Undo** takes that edit back, restores deleted elements, and replays the remaining active edits cleanly on the base
plan (keeping user-moved furniture in its target position and user-drawn room outlines intact), then re-exports DXF
and IFC. After a pipeline recompute or an undo, automatic review edits are re-measured against the scan: if an edit
would now hide visible points or its replacement was taken back, it (or only the invalid parts of a multi-part edit
that does not create elements) is left out, marked **No longer applies** with the reason, and can be cleared with
**Remove**. Edits from the chat, the queue, or marked **Better** keep applying unless an element no longer exists or
changed incompatibly.

### Persistent review session

The review's open final turn runs in one persistent provider session, seeded with a compact overall summary (todo
list, open doubts, dossier index, hotspots / overlays and score). The DXF / IFC chat of that level continues the same
session when the provider can resume it (`claude_code`), the provider and model are the same and the chat's tool list
is compatible; otherwise the chat starts a new session seeded with the same summary. The record is stored without
keys, tokens or images in `products/assistant/<level>/review_session.json` (fields include `version`, `kind`,
`level`, `provider`, `model`, session ids, `tools`, `summary`, `updated` and `source`).

### What the assistant looks at and checks itself (chat and requests)

In the chat and in collected requests, the assistant follows a fixed inspection and check order:

- **Inspect first:** before editing from point-cloud numbers alone (which can carry filled or snapped points), it inspects
  `element_details`, source photos (`element_photos` and `photos_at`), and — when a current Gaussian splat and GPU are
  available — `splat_view` pictures, plus `wall_continuation` and `wall_behind` indoors. While it works, the panel
  shows elapsed time, step count, and the current activity (`waiting for reply`, `reads the plan`, `looks at photos`,
  `looks at the point cloud or splat`, `prepares a change`, `checks the change`).
- **Keep surrounding geometry consistent:** when a wall is moved or added into an existing wall (>= 70 % area cover
  within 20°), it is absorbed into that wall (hosted openings move if they fit, connected ends snap to its face, rooms
  remain closed) instead of leaving overlapping parallel walls.
- **Self-check on collected requests:** for each request marked `done` with `request_result`, SAMcloud runs an isolated
  blocking domain QA check (up to 3 repair rounds naming the affected element ids and measurements) and a geometric
  control check (`check_request_changes`, including on a room-closed copy indoors): new wall overlaps, gaps larger than
  0.05 m between previously joined walls, room boundaries detached from walls or newly opened room gaps, and openings
  extending outside their host wall. If issues remain, the assistant is asked to fix them or explain why they belong
  that way, and any unresolved soft findings are listed on the proposal (`Please check: ...`).

### Collected requests (request queue)

Instead of sending one chat wish after another and waiting after each one, you can collect requests on the DXF / IFC
assistant card (`queue.json` beside `edits.json`; drafting in the queue never marks DXF or IFC exports outdated):

1. **Draft requests:** click an element, a point, or a missing-object marking (one location per request), type the
   instruction, and click **Add to queue**. Attached photos stay in the direct-question box and belong only to direct
   questions. You can tick which requests to send, reorder them with up/down, edit text or location, jump to the
   location, or delete entries.
2. **Send in packets:** click **Send N requests**. SAMcloud packs the selected requests into as few packets as fit the
   model's context window, tool-call limit (`max_tool_calls`, scaled with the packet size), and request cost limit, shows
   the packet count, and runs them one packet after another with live progress (**Cancel** stops after the current packet
   and leaves unsent requests as drafts).
3. **Request states and confirmations:** each request ends as `Proposed`, `Question`, `Not done`, `Answered`, `Failed`,
   or `Location no longer found`. If a creation request had no point-cloud evidence or needs a custom object type, the
   request moves to `Question` with a **Place "…" anyway** confirmation button that queues it again with your approval.
4. **Partial proposals:** each request in a packet is separated and checked with QA on top of the preceding kept
   requests, so one failing request never blocks the rest of the packet. If QA rejects a multi-operation request,
   SAMcloud tries dropping trailing operations (up to 4 trailing steps, keeping at least 1 op); if a prefix passes QA, it
   becomes a `Proposed` partial change with the note `"Part of the change was left out: ..."` naming what failed QA.
5. **Inspect, accept, reject, remove:** use the eye button (**Show the change of request N**) to temporarily hide or
   show a proposal or an already-applied change together with any later changes that depend on it (without touching disk;
   outdoor DXF/3D views show the hidden difference as light outlines or volumes). Click **Accept** or **Reject** per
   request (rejecting also marks dependent later proposals to be sent again), **Accept all** to turn all open proposals
   into separate entries in **Changes** (asking for confirmation on deletions or changes touching more than 5 elements),
   **Remove finished** to clear finished rows (`Applied`, `Answered`, `Rejected`, `Undone`) from the list while keeping
   applied edits in **Changes**, or **Undo** on an individual applied request.

## Providers

| Provider | What you need | Notes |
|---|---|---|
| **Claude (subscription)** (default) | [Claude Code](https://docs.claude.com/en/docs/claude-code) (`npm install -g @anthropic-ai/claude-code`), then either `claude setup-token` and paste the token into the settings, or start `claude` once and log in | Uses your subscription, not the API. The Python package `claude-agent-sdk` (in `requirements.txt`) includes the CLI. The run never reads your own Claude Code settings, `CLAUDE.md`, skills or plugins: every installation gets the same SAMcloud context. |
| **Ollama** | [Ollama](https://ollama.com/download) installed and running, then `ollama pull smtek/Qwen3.8-27B:Q3_K_XL` (about 13.4 GB) | Local, free, no data leaves the machine. `smtek/Qwen3.8-27B:Q3_K_XL` sees images and calls tools; on a 24 GB GPU it gets up to 98304 tokens of context next to the desktop. Also listed: `qwen3.5:27b` (vision). The list shows "images: yes / no"; a model without image understanding reviews with geometry and points only (the job log says so). With little GPU memory the same model gets a smaller context and smaller batches; the review never switches to another model, and stops with a clear message when not even the smallest context fits. |
| **Other** (German UI: **Andere**) | Enter the base URL, the API kind (`openai` or `anthropic`) and the model ID of a running compatible endpoint (for example a local server). **Test connection** requests the model list. | SAMcloud only connects to the running server. A key is optional for a loopback / local address and required for a remote host. A local endpoint shares the GPU preparation used for Ollama. The context window is detected from the endpoint (or set with `other_context_window`); the review adapts only to this window, with the same shared profile as every provider (`review_provider_profiles.default`). |
| **Claude (API key)** | An Anthropic API key in the settings | Billed per token: list prices are in `config/ai_assistant.yaml`. |
| OpenAI / OpenRouter | An API key in the settings | |

Photos are only sent to models that can see images. SAMcloud checks this per provider: the Ollama capability "vision", the OpenRouter input modalities, known OpenAI vision families, and Claude always. Other models review with the point cloud only; the model list marks them "(no images)" and the report says so.

Recommended models are listed first and marked "(recommended)". For Claude this is the newest Opus
(currently Opus 5.6); Opus 5.5, Sonnet 5.6, Sonnet 5.5 and Haiku 5.5 can be chosen.

Before a local Ollama review starts, SAMcloud checks the free GPU memory. It never switches to another model on its own:
if less free VRAM is available, it lowers the context window (down to `ollama_num_ctx_min`, default 16,384 tokens) and
shrinks the batch size; if not even the smallest context fits, the review stops with a clear error message.

### Small context windows (local models)

Everything is broken down so that it fits the context window the model really has (Ollama: the GPU-adaptive
`num_ctx`; OpenRouter / other providers: the model's reported context length):

- The system rules with the goal block always stay complete. The tool list is shortened first (shorter descriptions,
  no parameter notes; names, types and required fields stay), and a window below 28k tokens gets the lean tool set.
- Batch size and photos per batch follow the room that is left for the tool loop (16k: 2 objects, 32k: 4). A batch whose
  question would not fit is split per object. Inside a turn, older photos and tool results are dropped first; the edits
  stay. When the tool-call limit of a batch is reached, the model is asked for its answer, and its edits are kept.
- With a window below 120k tokens the final turn runs in three parts (indoor: rooms / floors / ceilings, then walls and
  openings, then furniture and labels; outdoor: buildings, then site walls / fences / curbs / pavement, then the rest).
- The report counts `context_overflows` (target 0). If not even one object with one photo fits, the review stops with a
  clear message that names the missing context.
- The quality score after the review is measured again after the DXF / IFC export, so the checks that read the
  exported files see the new files.

## Time and tokens

The review may take a while. Its time limit grows with the project:

`time limit = number of objects × review_seconds_per_object + review_final_turn_s`

The per-object budget defaults to 180 s for every provider; the final turn gets 1800 s. Both are
generous on purpose. While `review_seconds_per_object` is 0 (automatic), up to 20 failing checks add one per-object
budget each, and the automatic limit never exceeds 8 hours (from 500 objects on proportionally more, at most 24 hours). When the time gets short, the rest is checked in batches of at most 40 objects; what still does not fit is reported as not checked. The limit is logged before the start, for example `AI review: 126 objects × 180 s + 1800 s = max. 6 h 48 min`.

If the limit is reached, the changes made so far stay and the remaining objects are reported as unchecked.
`review_timeout_s` sets a fixed limit instead (no cap). A batch with no answer and no tool call for `review_stall_s` (600 s) is
skipped. `review_token_budget` (0 = off) stops at a token total. The token count is calibrated on the total input tokens of every
provider, and the prompt shrinks after a "prompt is too long" error.

At the end, the run log and `<project>/reports/ai_review_<level>.json` show:

- provider, model, number of turns and seconds;
- elements checked / unchecked;
- geometry fixes, type changes, deletions, additions and elements left doubtful;
- photos the model looked at, tool calls and tool errors;
- tokens (input, output, cache read / write);
- the cost (none for Ollama; the API-equivalent cost for the Claude subscription);
- one line per element (type before → after, action, reason);
- the suggestions;
- the quality score before and after, the checks that still fail, the lessons used and learned and the helper
  scripts used or adopted.

Each run is appended to the file.

## Switching it off

- Settings page: switch off "AI assistant", or only the automatic review (`auto_review: false`).
- For a single process, for example scripts or CI: set the environment variable `SAMCLOUD_AI_REVIEW=0`.

## Chat: mark something missing, own photos, project focus

The assistant card is on the DXF and the IFC view (`/dxf/plan`, `/dxf/ifc`) and always edits the shared plan.

- **Adjust** leads through goal, element or place, text, photo, send. If nothing is clicked, the model looks for the element
  itself; when several fit, it asks back and the candidates are highlighted in the views.
- **Mark something missing**: a click in the 2D plan (or a rectangle), the outdoor DXF preview, the IFC viewer or, on a
  picked point, the point cloud viewer. The place is stored with its height in `edits.json` and survives new runs. An
  added element is placed there. If the point cloud shows nothing at that place, SAMcloud first asks for a confirmation
  and marks the element as "specified by the user" in the history and the export report. A marking gives the model no
  additional tools: doors and windows need the full tool set (default of the cloud providers).
- **Photos**: attach, drag and drop or paste JPEG, PNG or WebP files, or choose a project photo that shows the marked
  place. Photos are scaled down, all metadata (position, camera) is removed, and they are stored in
  `products/assistant/user_photos/`. They go to the chosen provider with the question and never into a shared package.
  Persons in your own photos are **not** pixelated. Models without image input do not get them; the card says so.
- **Project focus**: presets and up to 500 characters of text in the create form or later under "Choose model". It is
  stored in `project.samcloud.yml` (`settings.workflow.project_focus`), goes to every provider with the same text in the
  review and the chat, moves the matching elements to the front of the review, and appears in the review summary and the
  protocol PDF. Without a focus the prompts do not change.
- **Tips for the AI** (what is special about this project): a second field next to the focus, one tip per line, up to
  2000 characters (`settings.workflow.project_focus.hints`), e.g. "The wardrobe in the bedroom is curved, not a wall".
  Every turn of the review and the chat gets them as their own block: the model checks each tip against the points and
  photos, may not delete visible objects or invent measurements because of a tip, and reports a tip that contradicts
  the data. The questions of the AI co-decision in the geometry scripts carry the focus and the tips too, at most 1500
  characters with the same limits. A small context window shortens the tips; the AI review card on the DXF page lists
  each tip with what the model says it did and marks the ones that were not (always) sent. The protocol PDF lists the
  tips. They go to the chosen AI provider and stay in the local project files, never in a shared package.

Marked places, photos and focus are data for the model: they never extend what its tools may do.

## Settings reference (`config/ai_assistant.yaml`)

| Setting | Default | Meaning |
|---|---|---|
| `enabled` | `true` | AI assistant and review on / off |
| `provider` | `claude_code` | `claude_code` (subscription), `ollama` (local), `anthropic` (API key), `openai`, `openrouter`, `other` |
| `model` | `auto-opus` | model of the provider; empty = the recommended one; `auto-opus` = the newest Opus: the API model list, or for the subscription the newest `opus` alias of the bundled and the installed Claude CLI, never older than the newest model SAMcloud ships with. A stored provider never changes on its own: whoever still has the former default (Ollama) is asked once, in the project form and in the settings, whether to switch |
| `text_only` | `auto` | `auto` = photos for every model that sees images (chat and review), none for a text model; `true` with `text_only_set_by_user: true` = never send images (photos are always blurred) |
| `chat_photos` | `true` | allow photos in the chat for models that see images (`false` = text only in chat) |
| `max_tool_calls` | `20` | tool calls per user request (single chat message; collected-request packets scale with open requests up to `240`) |
| `auto_review` | `true` | automatic review during DXF / IFC generation |
| `apply_mode` | `""` | project-level apply mode of a QA-passed chat proposal: `""` = legacy tier, `yes` = apply directly, `no` = keep pending, `auto` = only when measurably better |
| `review_batch_size` | `6` | elements per review turn |
| `review_batch_size_max` | `10` | batch size with a large context window (more context = bigger batches, more photos) |
| `review_seconds_per_object` | `0` | time budget per object (0 = 180 s for every provider) |
| `review_final_turn_s` | `1800` | time budget of the open final turn |
| `review_timeout_s` | `0` | fixed total limit instead of the computed one (0 = computed, at most 8 h, for very large projects 24 h) |
| `review_stall_s` | `600` | hang protection per batch |
| `review_token_budget` | `0` | token limit of one review (0 = none) |
| `review_shape_probes` | `6` | indoor: TRELLIS shape probes of the worst unclean furniture with a structure before the review (0 = off) |
| `review_shape_probe_min_coverage` | `0.30` | photo coverage of the TRELLIS mesh needed before its `set_furniture_structure` proposal is passed on |
| `review_photos` | `true` | photo evidence for models that see images |
| `review_scene_overview` | `true` | whole-scene overview pictures (indoor storey / cuts / rooms / axonometric; outdoor site / roof / facades) via `scene_overview` |
| `review_visual_flow` | `true` | visual review flow: measure photo realism, visual pass with a todo list, overlay photos, and take back an edit that lowers an element's photo realism |
| `review_overlay_share` | `0.1` | share of the measured photos the visual pass draws the model into (~ every 10th) |
| `review_realism_drop` | `0.03` | an element's photo realism (0..1) may fall at most this much in one turn before the edit is taken back |
| `review_edit_reserve_calls` | `16` | edit / script calls of a review turn that exploration cannot use up |
| `review_photo_reserve_calls` | `12` | photo operations and their checks per turn, not counted against exploration |
| `review_budget_bonus_calls` | `8` | extra edit and photo calls of a turn after a turn whose edits raised the score |
| `review_tool_hard_cap` | `0` | hard limit of tool calls per turn (0 = sum of the pools + bonus, at most 240) |
| `review_photo_accept` | `true` | keep a photo-backed edit whose image check got better although thin-cloud point checks disagree (hard limits stay a veto) |
| `review_photo_min_views` | `2` | consistent photo views such an edit needs |
| `review_photo_min_gain` | `0.005` | the element's photo realism must rise by more than this |
| `review_photo_added_min` | `0.5` | photo realism a new element needs to count as confirmed by the photos |
| `review_photo_require_thin` | `true` | only where `cloud_quality` says thin |
| `review_photo_unknown_cloud` | `thin` | indoor element without a quality map: `thin` or `dense`; outdoor has no map: thin only with >= 2 tool-measured photo views |
| `review_added_soft_drop` | `0.05` | a new element may lower a point-based mean check this much without being taken back |
| `review_photo_phase` | `true` | indoor: SAMcloud measures photo candidates itself (missing furniture, walls in a thin cloud / with a poor image check) and puts them on top of the inventory turn |
| `review_photo_phase_auto` | `true` | a candidate the model did not answer is applied and judged by the score guard |
| `review_photo_phase_max_furniture` | `8` | furniture candidates per review |
| `review_photo_phase_max_walls` | `4` | wall candidates per review |
| `review_photo_phase_max_outdoor` | `6` | outdoor photo-offset candidates per review |
| `review_photo_phase_wall_realism` | `0.6` | a wall whose photo realism is below this is a candidate too (besides a thin cloud) |
| `review_photo_autoverify` | `true` | measure the target of a `photo` / `mixed` edit the model did not measure itself (system call, outside the budget) |
| `review_rescue_trials` | `24` | scorecards per turn for re-applying taken-back ops one element group at a time (code default, not in the yaml) |
| `review_gate_trials` | `8` | scorecards the end gate may spend on trial undos when no turn lowered the score on its own |
| `review_gate_repair` | `true` | before the end gate takes turns back, the model gets the findings in a repair turn (fix / undo / keep) |
| `review_gate_repair_rounds` | `2` | repair turns at most, then the end gate decides as before |
| `review_gate_repair_calls` | `24` | tool calls of all repair turns together (own pool) |
| `review_reexport` | `true` | export DXF + IFC again after a review (indoor or outdoor) that applied edits |
| `review_sheets` | `true` | comparison sheets photo / before / after / overlay in `rerender_check` and `attempt_variant` |
| `review_sheets_max` | `40` | sheets stored per review run in `products/assistant/<scope>/sheets/` |
| `review_view_spread` | `true` | photos of an element spread by azimuth and distance instead of the most similar views |
| `review_scale_warn` | `0.03` | scale check: deviation from the known dimensions that warns the AI |
| `review_priority` | `true` | outdoor: buildings and hard defects first, small items last; lean batches when the time runs short |
| `review_lean_photos` | `2` | photos per lean batch (0 = text only) |
| `review_lean_batch_factor` | `3` | a lean batch holds this many times the normal batch size |
| `review_auto_tools` | `true` | auto stage: scripts promoted to `auto` run before the AI, also without an LLM |
| `review_auto_min_projects` | `3` | auto promotion: proven on at least this many projects |
| `review_auto_min_acceptance` | `0.8` | auto promotion: share of accepted edits |
| `review_auto_demote_acceptance` | `0.6` | auto demotion: acceptance of the recent runs below this |
| `review_learned_repo_dir` | `""` | folder of the measured-better learned entries (`""` = `samcloud/learned`, part of the repository) |
| `review_ollama_think` | `true` | legacy key, ignored; the shared effort setting controls thinking |
| `other_base_url` | `""` | provider `other`: base URL of the running OpenAI- or Anthropic-compatible server (root or ending in `/v1`) |
| `other_api_kind` | `openai` | provider `other`: `openai` or `anthropic` |
| `other_model` | `""` | provider `other`: model id of the endpoint |
| `other_context_window` | `0` | provider `other`: context window in tokens; `0` = detect from the endpoint (`/props`, then `/v1/models`, fallback 32,768) |
| `review_provider_profiles.default` | (shared) | shared review profile of all providers: `images_per_turn` 24, `images_per_call` 4, `image_long_side` 1568, `parallel_tool_calls` true, `review_effort` high, `max_output_tokens` 32000, `request_timeout_s` 600, `caching` true, `compact` false; per-model overrides under `models` (`claude-opus-5-6`, `claude-opus-5-5`: `xhigh`) |
| `local_max_tool_calls_per_batch` | `0` | explicit cap of tool calls per review batch for all providers (legacy name); `0` = off, otherwise the model is asked to finalise its edits |
| `recut_rooms_after_wall_edit` | `true` | re-cut adjacent room outlines (and so their floor and ceiling) to the edited wall faces after a wall move, turn or extension |
| `dossier_canopy_candidates` | `false` | expose unproven outdoor canopy candidates as optional AI dossiers |
| `privacy_blur` | `true` | always on, cannot be switched off (see "Privacy blur") |
| `privacy_min_gpu_gb` | `6` | free GPU memory needed to build missing privacy masks |
| `privacy_prestep_s` | `0` | time budget of the privacy-mask pre-step; `0` = automatic |
| `privacy_screen_min_conf`, `privacy_screen_max_share`, `privacy_screen_close_max_share`, `privacy_screen_min_fill`, `privacy_screen_sam_min_fill`, `privacy_window_iou_max` | `0.5`, `0.12`, `0.45`, `0.8`, `0.55`, `0.3` | screen-mask precision, see "Privacy blur" |
| `ollama_num_ctx` | `auto` | Ollama context window: `auto` or a fixed number of tokens |
| `ollama_num_ctx_min` | `16384` | floor of the adaptive context; if not even this fits, the review stops with a clear error |
| `ollama_vram_reserve_gb` | `1.0` | GPU memory kept free beyond the estimate |
| `review_depth`, `review_attempts`, `review_learned_tools`, `review_dxf_ifc_check` | `true` | depth evidence, variant attempts, learned object types, DXF = IFC consistency check (code defaults in `samcloud/assistant/settings.py`) |
| `ollama_num_ctx_max` | `98304` | upper bound of the GPU-adaptive context of Ollama models (the review picks the largest context that fits the free GPU memory, at least `ollama_num_ctx_min` = 16384) |
| `claude_cli_path` | `""` | path of `claude.exe` / `claude` when it is not found automatically |
| `knowledge_enabled` | `true` | learning on / off (off: only the shipped lessons, nothing stored) |
| `knowledge_max_lessons` | `20` | lessons put into one review prompt at most (fewer with a small context window) |
| `score_guard` | `true` | re-measure the quality score after each editing turn and undo unresolved regressions unless the turn shows a net gain; hard checks and the total / realism / hygiene gates stay in force, so the final score does not fall below the start |
| `scripts_enabled` | `true` | let the AI write and run sandboxed scripts (`SAMCLOUD_AI_SCRIPTS=0` switches them off) |
| `scripts_auto_adopt` | `true` | adopt a script automatically once it helped on enough projects |
| `scripts_min_projects` | `3` | distinct projects a script needs before it is adopted |
| `scripts_max_reject_ratio` | `0.5` | QA rejections must stay below this share of its edits |
| `scripts_min_mean_delta` | `0.0` | mean score change it must exceed (no run may lower the score) |
| `scripts_crash_window` | `3` | no crash / timeout in the last N runs |
| `scripts_retire_after_failures` | `3` | failed runs in a row before a script is retired (kept, no longer offered) |
| `scripts_timeout_s` | `20` | time limit of one script call |
| `scripts_memory_mb` | `1024` | memory limit of the script process |
| `scripts_max_new_per_run` | `8` | new script candidates one review may store |
| `scripts_tournament` | `true` | expert-script slot tournament before the review batches and outdoor plugin slots (`scripts_enabled` still gates) |
| `scripts_tournament_min_gain` | `0.05` | quality score points a version must beat `v0` by (and no realism / hygiene drop) |
| `scripts_retire_min_runs` | `10` | runs before a version can be retired |
| `scripts_slot_max_active` | `6` | active versions per slot |

## Rebuilding a building (outdoor)

The outdoor tool `rebuild_building` replaces a badly wrong building with a new one. A rebuild survives the score guard
like this:

- **Openings carried, and reported**: a commit with `openings: keep` projects every window and door of the old
  building(s) onto the nearest parallel new facade plane (up to 1.5 m away, or up to 3 m when the opening overlaps that
  facade edge by at least half its width), clipped to the wall ends and below the new roof. The commit lists the
  carried openings as changes and says "N windows/doors carried onto the new facades, M dropped".
- **Walls on the measured facade**: the draft outline is the roof outline; the walls move onto the facade points like
  the pipeline's facade inset (`buildings.facade_inset`, roof overhang as a slab). The measured facade is stored in the
  op (`_facade`), so a history replay builds the same walls without the cloud.
- **Terrain**: the terrain is cut at the wall foot of the new building (as the scene step does), the raised strip along
  the new wall foot is settled (`terrain.wall_foot_settle`), and where a smaller outline frees the old cut-out the
  terrain is closed over it (watertight with the surrounding TIN).
- **roof_form_fit**: a rebuilt building that had a roof-form record ([roof_forms.md](roof_forms.md)) gets one for its
  new roof (stored as `_roof_form` for the replay); a building without a record stays out of the check's mean.
- **Score guard**: a building replaced by a committed rebuild counts as a new element for `review_added_soft_drop`
  (a point-based mean check may lose up to 0.05 while the rebuild settles); `outdoor.export_attributes_complete` is a
  file check (it reads outdoor.ifc / outdoor.dxf on disk, which during the turns are the start exports) and is judged
  after the export like `outdoor.labels` / `outdoor.qa_cad`.
