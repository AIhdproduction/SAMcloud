# Capture guide: phone

[Back to the README](../../README.md#examples) ·
Example: [phone video and handheld photos](../examples/phone.md)

For single rooms and small objects. All settings and heights are **recommended
starting values**, not yet validated with SAMcloud.

**In short**

1. Prepare the room: lamps on, AprilTags up, one distance measured
   ([prepare](#prepare-the-room)).
2. Set the phone: main camera, landscape, exposure and focus locked
   ([settings](#settings-at-a-glance)).
3. Walk sideways along the walls at 1.4 m height, 1 to 2 m from the wall
   ([route](#route-speed-and-spacing)).
4. Repeat the round low (0.4 m) and high (just below the ceiling)
   ([heights](#side-view-with-heights)).
5. Check the images before you leave ([checklist](#check-before-you-leave)).
6. Copy the original files and create the project
   ([import](#export-and-import-into-samcloud)).

## Settings at a glance

**Video**

| Setting | Value |
|---|---|
| Lens | main camera (1x), no zoom, no lens switching |
| Resolution | 4K, 30 or 60 fps, landscape |
| Shutter | 1/250 s or faster, needs a camera app with manual control |
| Exposure, focus, white balance | locked |
| HDR video, action or cinematic mode | off |

**Photo**

| Setting | Value |
|---|---|
| Lens | main camera (1x), full resolution, landscape |
| HDR and portrait mode | off |
| Format | `.jpg` |

### Prepare the room

1. Switch all lamps on.
2. Stick up at least three 150 mm AprilTags (printed markers that give the model its
   scale), flat on walls or doors and spread over the room:
   [printing and rules](../apriltag_scale.md#printing).
3. Measure at least one distance, for example a wall length, and write it down.

## Side view with heights

<img src="../../assets/capture_phone_heights.png" alt="Side view of a real bedroom with three phone heights and their view cones, and a view from above with the wall area shared by consecutive photos" width="800">

Top: side view of the bedroom of `test_handy_video_1tag_v2` (section 1.4 m thick)
with the recommended heights. Bottom: the same room from above. The lines and cones
are recommendations, not the recorded path.

| Pass | Height | Direction |
|---|---|---|
| Low | 0.4 m | slightly up |
| Middle | 1.4 m | level |
| High | 20 to 30 cm below the ceiling, or arm height | slightly down |

**Overlap** is the part of an image that the next image shows again. A phone looks
in one direction only, so neighbouring images must show mostly the same surface.
The orange areas are seen from two positions or two heights; only such areas give 3D
points.

The low pass is higher than with the
[360 degree camera](360_camera.md#side-view-with-heights): at 5 cm a phone would show
mostly floor.

## Route, speed and spacing

**On the whole route:** keep at least 1 m distance and always keep a textured object
in the image. This matters most at white doors, appliances and empty walls.

1. **Start in a corner** at the middle height, 1.4 m. Look at the wall, not in the
   walking direction.
2. **Along the walls:** move sideways, 1 to 2 m from the wall. Video: 0.3 m/s.
   Photos: one photo every 20 to 30 cm at 1.5 m distance.
3. **In corners:** walk an arc and keep both walls in the image. Do not turn on the
   spot, because rotation alone gives no depth.
4. **Close the round** where you started.
5. **Low round:** same route at 0.4 m, phone tilted slightly up.
6. **High round:** same route 20 to 30 cm below the ceiling or at arm height, phone
   tilted slightly down.

## Video workflow

1. Lock exposure, focus and white balance on a surface of average brightness.
2. Record all three rounds in one clip. Move slowly from one height to the next
   without stopping the recording.
3. If you go through a door, go slowly and film both sides.

## Photo-only workflow

1. Stand still for each photo, then take the next step.
2. Take a few photos while you change the height, so that the rounds connect.
3. Keep the phone in landscape for the whole set.

## Export and import into SAMcloud

1. Copy the original files by cable or cloud drive. Messengers shrink them.
2. In SAMcloud open **Projects** and go to **Create project**. Enter a
   **Project name**.
3. Set **Capture type** to **Standard camera without GPS**. Keep
   **Surroundings** at **Automatic** (or choose **Indoor** to customise SAM3
   classes). Leave **Detect AprilTags (scale)** on (the default for standard
   camera captures, both indoor and outdoor); optionally upload **Tag
   coordinates (optional)**.
4. Under **Recordings**, click **Photos** to add a photo folder and/or **Video**
   to add a video file or folder of videos (videos and photos can be combined in
   one project as long as they overlap in the same light and nothing moved).
   When at least one video is added, set **Video frame interval in seconds**
   (default 1.0; use 0.5 for phone walk-around video).
5. Optionally upload control points under **Upload ground control points
   (optional)**. Leave **Depth model** (**MoGe-2 (recommended, commercial use
   allowed)**), **Compute a Gaussian splat** (on by default for SAM3 projects),
   and **Create DXF/IFC automatically after processing** at their choices, and
   optionally add project focus or tips under **AI model**.
6. Read **Images and storage**, click **Create project**, then **Start automatic
   processing** on the overview page.

All options, also for outdoor use:
[standard camera](../examples/phone.md#10-capture-guide-for-the-standard-camera).

## Check before you leave

- [ ] All three rounds go around the whole room.
- [ ] Images are sharp at 100 % zoom, also in corners.
- [ ] No long stretch shows only a white wall, a door or a mirror.
- [ ] The ceiling edge and the floor edge are visible all around.
- [ ] Every AprilTag is flat, sharp and visible in several images.
- [ ] The measured distance is written down.
- [ ] The files are copied to a second medium.

## Accuracy and limits

- **The example was recorded differently.** `test_handy_video_1tag_v2` did not use
  these settings. In it, 8 of 283 images could not be placed in the model: close-ups
  of washing machines and white doors with little texture
  ([section 2](../examples/phone.md#2-sparse-cloud-levelling-and-tag-scale)).
- **Scale** comes only from AprilTags or control points. One tag gives a scale but no
  check.
- **Phone software** corrects lens distortion and shake. Zoom and lens switching change
  the camera geometry during a recording.
- **White doors, mirrors and shiny appliances** stay incomplete.
- **Several rooms:** the 360 degree camera is faster and safer. More limits of the
  example: [section 8](../examples/phone.md#8-limits-of-this-result).
- **Overlap in numbers,** calculated for a typical 1x camera (24 mm equivalent, 72
  degrees wide in landscape) at 1.5 m distance, where one photo covers 2.2 m of wall.
  The minimum is 70 to 80 %, so 20 to 30 cm leaves a reserve. At 1 m distance the
  steps must be one third shorter. Video at 0.3 m/s and a 0.5 s interval gives one
  image every 15 cm.

| Step | Overlap |
|---|---|
| 20 cm | 91 % |
| 30 cm | 86 % |
| 43 cm | 80 % |
| 65 cm | 70 % |
