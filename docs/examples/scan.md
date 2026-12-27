# Laser scan (E57)

[Back to the README](../../README.md#examples)

This page describes how to capture and export a laser scan for SAMcloud, what
the program checks, and what it produces.

A registered laser scan already has its true scale and its positions. SAMcloud
therefore skips camera alignment, dense reconstruction, control point
adjustment and AprilTags. It imports the points and the photos of the scan and
continues with the classification.

## 1. Capture

- **Take photos.** The classification looks at images. A scan without photos
  cannot be used. On a static scanner, switch on the panorama for every
  station.
- **Keep the light even.** Dark rooms and strong backlight make objects hard to
  recognise.
- **Overlap the stations.** Points of a station without a photo are classified
  only where photos of other stations show them.
- **Open the doors** between rooms, and set at least one station in every room
  that should appear in the plan.
- **Avoid moving people and vehicles** during the scan and the photos.
- **Outdoors,** place stations on all sides of the building.

## 2. Export from the scanner software

Register the scan first, then export it as E57 with:

| Content | Needed | Why |
|---|---|---|
| Points with coordinates | yes | the point cloud |
| Panoramas or camera images with position | yes | the classification |
| Scanner position of every station (pose) | yes, for static scanners | tells which points a photo can see |
| Colour and intensity | recommended | display of the point cloud |
| Coordinate system | recommended | otherwise LV95 is assumed from the size of the coordinates, or the scan stays local |

Static scanners (TLS) and mobile scanners (SLAM) are supported, but not
together in one project. Several files are possible if they were registered in
the same coordinate system.

## 3. Create the project

1. Open **Projects** and choose the capture type **Scan (E57)**.
2. Select the E57 file. **Another file** adds more.
3. Wait for the check. It reads the headers of the files first, then
   it decides per station whether it stands indoors or outdoors. The project can
   be created as soon as the first part has finished.
4. Correct the result where needed, then select **Create project**.

| Setting | Default | Meaning |
|---|---|---|
| Scanner type | automatic | static (TLS) or mobile (SLAM); **What is this based on?** lists the reasons |
| Indoor / outdoor | automatic per station | one value for the whole scan, or a choice per station in the station list |
| Coordinate system of the scan | from the file | the coordinates are never changed, only their name |
| Point spacing | 5 mm indoors, 10 mm outdoors | the scan is thinned to this spacing |

The station list can be searched and filtered by group (stations whose names
differ only in the number). Tick stations, or leave all unticked to change every
station shown, then choose **Automatic**, **Indoor** or **Outdoor**.

**These problems stop the creation:** no usable photos, an unreadable file, no
points, no scanner positions, static and mobile files together, and not enough
free disk space. **These only give a warning:** stations without a photo, files
that do not seem to be registered to each other, an uncertain scanner type, and
a missing coordinate system.

The storage figure is an estimate from the number of points and the size of the
photos. It covers the import, which needs the most space, and the classification
with its exports, and is rather too high than too low. It is stored in `scan_inspection.json` of the project.

Stations without a name are called "Scan 1", "Scan 2" and so on. If several
files contain the same name, the file name is added to it.

## 4. Process and use the result

Start the processing on the home page. Its workflow has five steps: import the
scan, classify, prepare point cloud & images, export LAS / PLY, and DXF/IFC
export. Alignment, control points and dense cloud do not appear, because a scan
does not need them; the sidebar has no pages for them either. The button for the
processing protocol is on the home page. An interrupted run continues at the first
unfinished step.

The project then contains:

- the classified point cloud (LAS in the coordinates of the scan, PLY in local
  ones), thinned to 1 cm
- the classified point cloud in full resolution: every point of the E57 files
  with the class of its 2 cm cell, as LAZ, one file per station (static scanner)
  or per scan (mobile scanner), in
  `products/scan_classes/<variant>/scan_full/`
- the point cloud in the browser viewer
- DXF plans and an IFC model, when **Create DXF/IFC automatically** is on
- the AI review of the plans, when it is switched on in the settings

The run writes the full resolution by itself, and the home page then shows its
folder. If only this step fails, the other results stay valid, and the home page
offers **Export LAS in full resolution**, which writes the same LAZ files and
continues after an interruption.

Scanner type, indoor/outdoor, coordinate system and point spacing can be changed
later on the settings page. Surveyed points (CSV with name, x, y, z in LV95 + LN02)
can be imported there too: the next run compares them with the scan. A change needs a new run; only the steps that depend
on it are repeated. The E57 files stay where they are and are only read, so keep
them until the project is finished.
