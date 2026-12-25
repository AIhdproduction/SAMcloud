<!-- SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md -->
# Splat (optional)

A Gaussian splat is a picture-like 3D view of a photo project: you can walk through it in the browser. It is a
visualisation, not survey data; measure in the point cloud, the DXF or the IFC.

The step is off by default (`settings.splat: {enabled: false, quality: fine}` in `project.samcloud.yml`). Switched on,
it runs right after the dense cloud (step key `splat`). It can also be started alone at any time:

```
python -m samcloud.splat.run --project <project folder> [--quality fine|compact|rooms]
```

A failed or missing splat never stops the processing of the project. A stopped run goes on after its last finished
step. Laser scan projects have no photos and are refused.

## Trainer

Training needs the external program [PERF-GS](https://github.com/electronicarts/perf-gs) (commit `57daed2`) with its
own Python environment (`.venv`) and an NVIDIA graphics card. It is not part of SAMcloud. SAMcloud looks for it in the
environment variable `SAMCLOUD_PERF_GS`, then in `trainer_directory` of `config/splat.yaml`, then in `tools/perf-gs`.

SAMcloud never changes that folder. It makes a copy next to it (`perf-gs-samcloud-…`) with a few added lines: masks,
photos read from disk instead of kept in RAM, start from given points.

**Licence:** the NOTICE of PERF-GS names parts under the Inria licence, which allows research and evaluation only.
Use splats made with it for non-commercial purposes only, or ask the rights holders.

## What the step does

1. Persons and pets (outdoors also the sky) are found in the photos. Persons and pets are not trained on.
2. Start points come from the dense cloud, coloured from the photos. Outdoors, sky-coloured fringe points are dropped,
   blank walls without points are filled where photos from three places agree, and the far background gets a shell of
   its own, so that sky does not become fog inside the scene.
3. A short reference training finds the exposure of every photo; the photos are brought to one common exposure.
4. `compact` is trained (for phones), then the chosen quality.
5. Every 8th photo is kept back. The splat is compared with these photos (PSNR, SSIM); it is not trained again with them.

The size follows the project: one start point per 12 mm of captured surface, coarser where even the nearest photo is
far away, and 45 training steps per photo. If that does not fit the graphics card, the points get coarser and `rooms`
is recommended: one training per room of the project's IFC, or per area of equal size, joined afterwards.

At least 3 GB of graphics memory and 8 GB of RAM stay free; otherwise the training stops with a message.

## Files

`products/splat/web/*.spz` (what the viewer loads), `splat_meta.json` (views, size, timings, quality), `splat_status.json`
(progress) and `work/` (photos, masks and trainings; several GB while it works).

After a successful run the large files in `work/` are removed. The SAM result, the size estimate, the logs and the record
of finished results stay (a few MB): the same quality again, or going back to one already made, needs no training. A
quality that was not made yet repeats the preparation (points, reference training, exposure, `compact`). A failed or
cancelled run removes nothing, so that it can go on. The storage option `keep_processing_cache` of the project keeps
everything. Files that the splat step did not write itself, and links, are never touched.

A splat belongs to one dense reconstruction. After a new one `load_splat_meta` and `load_splat_status` return
`outdated: true`: its coordinates no longer fit the point cloud, so it can still be looked at but is not the current
result. A replaced photo (for example a person made unrecognisable) is found by the next run, which then trains again
with the new photo: it compares the content of all photos, never their times, and does not use the undistorted copies of
the dense step, which may still show the old picture. Pages do not look for it, because that would check every photo
each time. If the photos are not there (disk not connected), a new run stops with a message and the existing splat
stays; only a project whose photos no run has seen is trained from the copies of the dense step, and again from the
photos as soon as they are there. For a 360 project the photos are the cube faces: after changing a panorama, the cube
faces must be made again first, otherwise the splat still shows the old picture. Only one run per project works at a
time (`work/run.lock`, released by the operating system when a run ends or dies).
