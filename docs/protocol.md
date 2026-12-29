# Processing report (Verarbeitungsprotokoll)

SAMcloud writes a per-project PDF in the style of a photogrammetry
"Processing Report": what went in, how well the images aligned, how accurate
the georeference is, what the classification and the step 6 clean-up did, which
products exist and how long every step took. The code is in `samcloud/report/`.

<img src="../assets/protocol_example.png" alt="Example page of the processing report: summary, import and image alignment" width="500">

## Contents (12 sections)

1. **Title page**: project, run date, SAMcloud version, capture type, class set (with automatic indoor/outdoor/combined decision), scale source, coordinate system, overview image. For storeys, sites, and combined indoor/outdoor captures, the overview image uses the orthophotos (marking storeys with their own scale) and falls back to a top view of the sampled classified cloud without distant outliers.
2. **Summary**: key figures with a traffic light (symbol plus tint) per value.
3. **Import**: source, frames, camera, GPS, discarded video frames, recordings breakdown; for a laser scan, E57 files, scanner, mode, and per-station indoor/outdoor shares and points.
4. **Image alignment**: registered images, tie points, reprojection error, camera calibration, camera positions, image overlap.
5. **Control points and georeferencing**: errors per point in cm (noticeable points highlighted from 10 cm or four times the median), RMS of pass and control points, height shift, whole-photo target height search, GCP run comparison, AprilTag scale (with ignored outlier tags and translated warnings), error vectors (see [Control points and targets](control_points.md) and [AprilTag scale](apriltag_scale.md)).
6. **Dense point cloud**: points, area, density, dense settings.
7. **Geometry refinement**: executed or not, with metrics or the reason.
8. **Classification**: model, class table (noted as finished cloud or before refinement), instances, SAM confidence.
9. **Improve and filter**: points removed or added per stage (sub-rows under surface fusion, mirror detections, depth-evidence note, fill-limit note when `max_points_reached`, and late stages such as indoor cleanup, `level_fill`, and window filter; not needed for a laser scan).
10. **Products**: files with size and CRS, DXF quality check.
11. **Runtimes**: seconds per step (including resumable alignment/dense steps and per-level or site DXF/IFC generation), hardware. A step shows the time its result needed: when a run was continued, the time of
    the run that computed the step stays, stopped attempts count only where the next one went on with their files. Reused steps without a recorded time are marked as such; the total
    is the sum of the steps; a step that is still running has no time. The overview shows the same numbers. For a project from before
    this record, `python -m samcloud.engine.step_times --project <folder> [--dry-run]` adds what its reports and logs prove
    and keeps a copy of the files it changes in `reports/before_step_times_*`.
12. **Appendix**: warnings from the run log (translated into the report language, suppressing resolved outdated warnings), AI review summary (models, photo agreement per scope, project focus and hints, user-specified elements, unreadable-cloud or incomplete review notices with scope and reason from `reports/ai_review_*.json`; see [ai_review.md](ai_review.md) and [assistant.md](assistant.md)), optional camera list per image.

## Creating the report

On the **[Control points](control_points.md)** page, at the bottom, the button creates the report; a
laser scan has it on the **Overview** page. It
is active when the control-point evaluation is done (or the project has no
control points) and *Improve & filter* has finished. The options *Class details* and
*Camera list per image* are next to it.

Each report is written to `reports/protocol_<YYYYMMDD_HHMM>.pdf`. An existing
file is never overwritten: a second report in the same minute gets `_2`, `_3`, ...

Command line:

```
python -m samcloud.report <project> [--lang de|en] [--camera-list] [--no-class-details] [--json-only]
```

`--json-only` only writes `reports/protocol_data.json`. `--no-camera-list`
remains accepted; the camera list is off by default.

## Configuration

`config/protocol.yaml` holds the traffic-light thresholds (green up to the first
value, yellow up to the second, red above; for the registered share it is the
other way round), the overlap grid size and the default of the optional
sections (`camera_list: false`, `class_details: true`).

## Old and new runs

New runs write `reports/processing_metrics.json` at their end. For older
projects the report derives what it can from existing reports, logs, the COLMAP
model and the score files; such sections carry the note "derived from run data"
(German report: "aus Lauf-Daten abgeleitet"). A value that only a new run would
record (software version, hardware, submodels, ...) shows "not recorded (older
run)" ("nicht erfasst (älterer Lauf)" in the German report). A value that does
not apply shows its own wording, for example "no AprilTags" or "without control
points". Nothing is guessed.

`reports/protocol_data.json` holds all raw values behind the PDF, in source
units (metres, pixels, seconds). It is the basis for a later HTML export. Texts
are in `samcloud/app/locales/<lang>/protocol.json` (German and English).
