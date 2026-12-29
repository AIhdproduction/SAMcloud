# Capture guide: 360 degree camera

[Back to the README](../../README.md#examples) ·
Examples: [indoor](../examples/indoor_360.md), [outdoor](../examples/outdoor_360.md)

For an Insta360 X5 in a flat or house. All settings and heights are
**recommended starting values**, not yet validated with SAMcloud.

**In short**

1. Prepare the rooms: lamps on, doors open, AprilTags up
   ([prepare](#prepare-the-rooms)).
2. Set the camera: 8K video, 1/500 s, fixed white balance
   ([settings](#settings-at-a-glance)).
3. Walk the whole flat at half the room height, 0.5 m/s
   ([route](#route-speed-and-spacing)).
4. Walk it again 5 cm above the floor and 20 cm below the ceiling
   ([heights](#side-view-with-heights)).
5. Join the three heights with slow recorded moves in every room
   ([video](#video-workflow), or [photos](#photo-only-workflow)).
6. Check the recording before you leave ([checklist](#check-before-you-leave)).
7. Export a 2:1 MP4 and create the project
   ([import](#export-and-import-into-samcloud)).

## Settings at a glance

**Video**

| Setting | Value | Reason |
|---|---|---|
| Mode | 360 Video, shutter priority (you set the shutter, the camera sets the ISO) | PureVideo has no manual shutter and smooths fine texture |
| Resolution | 8K (7680 x 3840), 30 fps | most detail |
| Shutter | 1/500 s; 1/1000 s or faster in sun | noise does less harm than motion blur |
| Shutter, dark room | 1/200 s at the slowest, walk at 0.3 m/s | add light first |
| Shutter, LED flicker or banding | 1/100 s in 50 Hz countries, walk at 0.3 m/s or slower | check in a test clip |
| ISO | Auto; if it goes above about 3200, add light or use photos | the shutter stays fixed |
| White balance | fixed, for example 5000 K, matched to the light | no colour jumps |
| Bitrate / codec | High / H.265 | keeps fine texture |
| Colour / sharpness | Standard, no I-Log / Low | no artificial edges |
| Active HDR, AdaptiveTone | off | stable brightness; AdaptiveTone also disables the shutter setting |

**Photo**

| Setting | Value |
|---|---|
| Mode | 360 photo, 72 MP, HDR off |
| ISO | 100 to 200, fixed |
| Shutter | set to the brightness, then unchanged for the whole flat |
| White balance | fixed |
| Release | app or 3 s timer, so the stick stops swinging |
| Movement | stand still for each photo |
| Support | stick with tripod foot, not fully extended |

### Prepare the rooms

1. Switch all lamps on and leave the blinds as they are. Put no lamp on the
   camera: moving shadows disturb the reconstruction.
2. Open all doors and leave them open.
3. Put 6 to 10 irregular tape marks or printed patterns on empty white walls in
   each room.
4. Cover mirrors and large glass where possible.
5. Stick up at least three 150 mm AprilTags (printed markers that give the model
   its scale), spread over the rooms:
   [printing and rules](../apriltag_scale.md#printing).
6. Measure three distances with a laser distance meter and write them down. One of
   them runs through several rooms.
7. Clean both lenses.

## Side view with heights

<img src="../../assets/capture_360_heights.png" alt="Side view of a real living room with a low, middle and high camera pass, a height ruler, and the surfaces shared by neighbouring positions and passes" width="800">

Side view through the living room of `test_home_v13_tag` (section 1.5 m thick).
The coloured lines are the recommended passes, not the recorded path.

| Pass | Height | What it adds |
|---|---|---|
| Low | 5 cm above the floor (lowest point of the camera) | under tables, plinths, floor edges |
| Middle | half the room height, about 1.2 to 1.3 m | main pass, connects everything |
| High | 20 cm below the ceiling (highest point of the camera) | tops of cupboards, ceiling edges, lamps |

**Overlap** means that the same surface is visible in several images. A 360
degree camera looks in every direction, so there is no percentage to set. Instead,
each surface (orange) should be seen from at least two neighbouring positions and
from more than one height.

## Route, speed and spacing

1. **Mark a start point** on the floor in a central room. Every pass starts and
   ends there.
2. **Middle pass, whole flat:** walk through every room at 0.5 m/s with the camera
   at half the room height. This pass alone must already cover the whole flat.
3. **Along walls and furniture:** keep 1 m distance where the room allows it, never
   less than 0.3 m.
4. **At doors, corners and in narrow halls:** slow down to 0.3 m/s. Go through
   every door and record both sides.
5. **At turns:** walk a curve. Never spin on the spot.
6. **Low pass, same route:** 5 cm above the floor, 0.3 m/s or slower, because the
   close floor blurs quickly.
7. **High pass, same route:** 20 cm below the ceiling, 0.5 m/s.

Hold the camera so that the lenses point sideways, not forwards. Stay on the seam
between the lenses or behind the same lens.

| Distance between two images | Video | Photo |
|---|---|---|
| Middle of a room | 0.5 m (one image per second at 0.5 m/s) | 1.0 m |
| Doors, corners, narrow halls | 0.3 m | 0.5 m |
| Empty white rooms | 0.3 m | 0.5 to 0.7 m |

In low light walk at 0.3 m/s everywhere.

## Video workflow

1. Record a short test clip. Check it on a large screen for banding, noise and
   sharpness.
2. Start recording at the start point and walk the middle pass.
3. At the start point, move the camera slowly (about 0.2 m/s) to the low height
   **while recording**, then walk the low pass.
4. Move up to the high position in the same way and walk the high pass.
5. In every room, make one such slow move between low, middle and high. These
   moves connect the three passes.

## Photo-only workflow

1. Take a photo at the middle height at **every** position.
2. At every **second** position also take one low and one high photo.
3. At **each door** take all three heights.
4. Finish one position before you walk to the nearest next one.
5. Step out of the direct view, or always stand on the same side of the camera.

## Export and import into SAMcloud

1. Open the recording in Insta360 Studio. Switch horizon levelling on. Switch off
   direction lock and reframing, so that the heading does not turn.
2. Export the video as a 360 degree MP4 (2:1, 7680 x 3840, highest bitrate, H.265),
   or the photos as 2:1 JPG. SAMcloud does not read `.insv` files.
3. In SAMcloud open **Projects** and go to **Create project**. Enter a
   **Project name**.
4. Set **Capture type** to **360 degree camera / Insta360**. Leave **Surroundings**
   at **Automatic** (or choose **Indoor** to customise SAM3 classes). Leave
   **Detect AprilTags (scale)** on (the default for 360 degree captures, indoor
   and outdoor); optionally upload **Tag coordinates (optional)**.
5. Under **Recordings**, click **Video** to add a 360 degree MP4 (or folder of
   videos) and/or **Photos** to add a folder of 2:1 JPG panoramas. You can
   combine multiple videos, panorama photo folders, and normal camera
   recordings in one project (overlap in the same lighting, nothing moved).
   Keep **Image type** on **Automatic** unless you need to force **360 degree
   (2:1)** or **Normal camera** on a row.
6. When at least one video is added, leave **Video frame interval in seconds**
   at 1. Optionally upload **Upload ground control points (optional)** (CSV,
   TXT or DAT) under **Ground control points** (**Automatic when control points
   with coordinates exist** is the default).
7. Leave **Create DXF/IFC automatically after processing**, **Depth model**
   (**MoGe-2 (recommended, commercial use allowed)**), and **Compute a Gaussian
   splat** (with **Quality** and **Splat trainer**) at their defaults, and
   optionally add project focus or tips under **AI model**.
8. Read **Images and storage**: 8K video and 72 MP photos need a lot of space.
9. Click **Create project**, then **Start automatic processing** on the overview
   page.

All options: [indoor example](../examples/indoor_360.md#1-input),
[outdoor example](../examples/outdoor_360.md#capturing-and-preparing-the-footage).

## Check before you leave

- [ ] The middle pass covers every room and both sides of every door.
- [ ] Every room has a recorded move (or a set of photos) at all three heights.
- [ ] A few images per room are sharp at 100 % zoom, also from the low pass.
- [ ] No banding, no colour jumps, no fingerprint on a lens.
- [ ] Every AprilTag is flat, sharp and seen from several positions.
- [ ] The three measured distances are written down.
- [ ] The files are complete and copied to a second medium.

## Accuracy and limits

**Target values.** These are targets, not a guarantee. An image is *registered*
when SAMcloud could calculate its position:

| Check | Target |
|---|---|
| Registered images | above 95 % (`test_home_v13_tag`: 425 of 463 panoramas = 91.8 %) |
| Number of models | 1 |
| Reprojection error (how far points miss their place in the image) | below 1 px |
| Deviation of the measured distances | below 2 cm |
| Height deviation while walking | low +/- 3 cm, middle and high +/- 10 cm |
| Speed deviation | up to 20 % faster, slower is always fine |

**Low pass.** This is the riskiest pass: at 5 cm the floor fills much of the image.
If low images are not registered, repeat the low pass at 30 to 50 cm.
`test_home_v13_tag` is an older recording made before these settings, so its
heights and losses are no reference for them. It lost 38 of 463 panoramas, all in
its low pass (about 0.46 m, median of the registered positions), see
[section 2 of the indoor example](../examples/indoor_360.md#2-sparse-cloud-and-camera-alignment).

**Motion blur** for sideways motion at 2 m distance, calculated for 7680 px over
360 degrees (1.64 mm per pixel). The target is about 1 px or less; at 1 m distance
the blur doubles:

| Shutter | 1 m/s | 0.5 m/s | 0.3 m/s |
|---|---|---|---|
| 1/500 s | 1.2 px | 0.6 px | 0.4 px |
| 1/200 s | 3.1 px | 1.5 px | 0.9 px |
| 1/100 s | 6.1 px | 3.1 px | 1.8 px |

**Large recordings.** Above 333 panoramas (about 5 min 30 s of video at one image
per second) SAMcloud compares only panoramas that follow each other in the
recording. The recorded moves between the heights are then the only link between
the passes, and photos must be taken in walking order.

**Photos and video in one project.** You can combine 360 degree videos,
panorama photos, and normal camera recordings in **Recordings** (and add more
later via **Add recordings** on **Projects**). SAMcloud splits each 2:1
panorama into six square views of a quarter of its width: 1920 px for 8K
video, 2976 px for 72 MP photos, while different cameras keep separate camera
models in COLMAP. To compare different panorama resolutions, convert the
reprojection error to degrees (pixels x 360 / panorama width).

**Codec.** Generated 8K test clips in H.265 (8 and 10 bit) were read correctly; a
real X5 export is not tested yet.

**Surfaces.** White walls, mirrors and glass stay difficult at any setting.
