# Capture guide: drone

[Back to the README](../../README.md#examples) ·
Example: [drone photos](../examples/drone.md)

For a DJI Mavic 3 Enterprise with the wide camera. All settings and flights are
**recommended starting values**, not yet validated with SAMcloud.

**In short**

1. Check airspace, permits and privacy before flying.
2. Set the camera: photos, 1/1000 s, fixed white balance and focus, RTK on
   ([settings](#settings-at-a-glance)).
3. Plan **two flight heights**: the second one 10 to 20 % above the first, usually
   5 to 10 m, for example 50 m and 60 m ([heights](#side-view-with-heights)).
4. At each height fly a grid with the camera straight down, then flights with the
   camera at 45 degrees ([route](#route-speed-and-spacing)).
5. Optional: circle important buildings low and close.
6. Check the photos before you leave ([checklist](#check-before-you-leave)).
7. Copy the original files and create the project
   ([import](#export-and-import-into-samcloud)).

## Settings at a glance

Photos are the recommended mode:

| Setting | Value |
|---|---|
| Format | JPEG, full resolution 20 MP, 4:3 |
| Shutter | mechanical, 1/1000 s; 1/500 s is the slowest value in low light |
| ISO | Auto with a maximum of 400, or fixed 100 in sun |
| White balance | fixed (sunny or cloudy) |
| Focus | set once at flight height, then locked |
| RTK (GPS with centimetre correction) | on, fixed solution before the first photo |
| Speed | 5 m/s for mapping, 2 to 3 m/s near facades |

## Side view with heights

<img src="../../assets/capture_drone_side.png" alt="Section through a real residential quarter with nadir and 45 degree oblique lines at height 1 (50 m) and height 2 (60 m), a low orbit, and the ground area shared by consecutive photos and by both heights" width="800">

Section through a house of `drohne_v7_quartier` (18 m thick), true to scale. Heights
count from the ground beside the house. Solid lines are height 1, dashed lines
height 2. The lines are the recommended flights, not the recorded ones.

| Flight | Height 1 | Height 2 | Camera | What it adds |
|---|---|---|---|---|
| Nadir (camera straight down) | 50 m | 55 to 60 m, grid turned by 90 degrees | 90 degrees down | ground, roofs |
| Oblique (camera tilted) | 50 m | 55 to 60 m | 45 degrees, four directions | facades, eaves |
| Low orbit (optional) | half the building height up to 5 m above the roof | - | 15 to 30 degrees down | windows, balconies |

- **Recommended:** nadir and oblique at both heights.
- **Minimum, less flight time:** nadir at height 1 and oblique at height 2.
- The low orbit does not replace the second height.

**Why two heights:** different heights and view angles give more varied geometry.
This helps the calibration to separate the focal length from the flying height, and
it reduces doming (a bowl-shaped error of the whole model), especially without RTK.

For another first height:

| Height 1 | 10 to 20 % more | Height 2 to fly |
|---|---|---|
| 30 m | 3 to 6 m | 35 to 36 m (at least 5 m more) |
| 50 m | 5 to 10 m | 55 to 60 m |
| 80 m | 8 to 16 m | 88 to 96 m |

**Overlap** is the part of a photo that the next photo shows again. Every point must
appear in several photos. In the lower picture, consecutive photos share the shaded
area (left), and the photo from height 2 covers the area of height 1 again (right).

## Route, speed and spacing

1. **Outline:** plan the area in the flight app and add at least one flight line on
   every side.
2. **Missions:** make a separate mission for each height, with 80 % front overlap
   (along the line) and 70 % side overlap (between lines). The app then sets the
   spacing for that height.
3. **Height 1, 50 m, nadir:** fly the grid at 5 m/s with the camera straight down.
4. **Height 1, 50 m, oblique:** fly the same area in four directions at 5 m/s with
   the camera at 45 degrees.
5. **Height 2, 55 to 60 m, nadir:** fly the grid again, with the lines turned by 90
   degrees.
6. **Height 2, 55 to 60 m, oblique:** repeat the four directions.
7. **Low orbit, optional:** circle the building at 10 to 15 m from the facade and 2
   to 3 m/s, with 80 % overlap (at 12 m a photo every 3.4 m). Fly it only where
   trees, cables and neighbouring buildings leave room.

With high buildings, count both heights from the roof, not from the ground.

Spacing to check the plan of the app. GSD (ground sampling distance) is the size of
one pixel on the ground:

| Height | GSD | One photo covers (across x along the line) | Next photo at 80 % | Next line at 70 % |
|---|---|---|---|---|
| 30 m | 0.8 cm | 42.5 x 31.9 m | 6.4 m | 12.8 m |
| 50 m (height 1) | 1.3 cm | 70.9 x 53.1 m | 10.6 m, every 2.1 s | 21.3 m |
| 60 m (height 2) | 1.6 cm | 85.1 x 63.7 m | 12.7 m, every 2.5 s | 25.5 m |
| 80 m | 2.1 cm | 113.4 x 85.0 m | 17.0 m | 34.0 m |

The times are for 5 m/s.

## Video workflow

Use photos for survey work: they have more resolution, a mechanical shutter and
RTK. Video uses standard GPS only. If you can only record video:

1. Set 4K, 30 fps, shutter 1/1000 s, fixed white balance and the normal colour
   profile.
2. Switch **video subtitles** on. The drone then writes the `.SRT` file with the GPS
   positions. SAMcloud rejects a drone video without it.
3. Set the camera angle before a line starts and do not move it during the line.
4. Fly the route above at **both heights**, but at 2 to 3 m/s and with smooth curves.
5. Record each height and each camera angle as its own clip.

## Photo-only workflow

1. Wait on the ground until RTK shows a fixed solution.
2. Climb to height 1, set exposure and focus, then lock the focus.
3. Fly the missions of the route in order.
4. After each mission, check that the number of photos matches the plan.
5. Finish in similar light. Do not split one site over sun and heavy cloud.

## Export and import into SAMcloud

1. Copy the original files from the card into one folder. Do not edit, resize or
   send them through a messenger: they would lose the GPS and RTK data.
2. Video: keep each `.SRT` beside its MP4 with the same name (`DJI_0001.MP4` and
   `DJI_0001.SRT`).
3. In SAMcloud open **Projects** and go to **Create project**. Enter a
   **Project name**.
4. Set **Capture type** to **Drone with GPS / RTK**. Keep **Surroundings** at
   **Automatic** (or choose **Outdoor** to customise SAM3 classes or pick
   **FlurSeg**). **Detect AprilTags (scale)** is off by default.
5. Under **Ground control points** (**Automatic when control points with
   coordinates exist** is the default), you can upload a CSV, TXT or DAT file in
   **Upload ground control points (optional)** and choose its **Control-point
   CRS**. For SAM3 projects, **Create DXF/IFC automatically after processing**
   and **Compute a Gaussian splat** (with **Quality** and **Splat trainer**) are
   on by default; under **AI model** you can add focus and project tips.
6. Photos: choose **Photos**, select the folder in **Image directory** and leave
   **Images use RTK GPS** on if you flew with RTK.
   Video: choose **Video (DJI with .SRT)**, select the MP4 or its folder in
   **Video or folder of videos (instead of photos)** and set **Video frame
   interval in seconds** (default 1.0).
7. Read **Images and storage**, click **Create project**, then **Start automatic
   processing** (or **Start alignment and wait for control points** when pausing
   for manual marks) on the overview page.

All options, also for control points:
[photos](../examples/drone.md#capturing-and-preparing-the-photos),
[video](../examples/drone.md#drone-video-with-dji-srt),
[project settings](../examples/drone.md#project-settings).

## Check before you leave

- [ ] The area is covered at both heights, and height 2 is at least 5 m above height 1.
- [ ] Every planned flight is complete.
- [ ] RTK was fixed during the whole flight.
- [ ] Photos of roof, facade and ground are sharp at 100 % zoom.
- [ ] No photo is overexposed on bright roofs.
- [ ] Video: every MP4 has its `.SRT` file.
- [ ] Control or check points (surveyed marks on the ground) are visible in several
      photos.
- [ ] The files are copied to a second medium.

## Accuracy and limits

- **The example was flown differently.** `drohne_v7_quartier` used neither these
  settings nor this flight plan. No recorded camera there is below 30 m above the
  ground at the house, so it gives no evidence for the low orbit.
- **The gain of two heights is not yet measured with SAMcloud.** They do not replace
  RTK, control points or check points.
- **GSD is not accuracy.** Standard GPS places the model only to within metres, RTK
  improves this, and check points show the real accuracy. See
  [Targets, scale, and control points](../../README.md#targets-scale-and-control-points).
- **Roofs have less overlap than the ground** because they are closer to the camera:
  74 % instead of 80 % at the 11.3 m ridge in the figure, from 50 m.
- **Nadir photos show almost no facades.** Windows and eaves need the oblique
  flights, balconies and recesses the low orbit.
- **Water, glass, moving cars and trees in wind** stay incomplete.
- **Calculation:** the table uses 5280 x 3956 px, 3.3 um pixels and 12.29 mm focal
  length, with the long image side across the flight line. At 5 m/s and 1/1000 s the
  drone moves 5 mm during the exposure, which is 0.4 px at 50 m.
