<!-- SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md -->
# Splat (optional)

A Gaussian splat is a picture-like 3D view of a photo project: you can walk through it in the browser. It is a
visualisation, not survey data; measure in the point cloud, the DXF or the IFC.

New SAM3 projects with drone, camera, phone or 360° photos start with **Compute a Gaussian splat** on.
You can switch it off in **Create project**. FlurSeg remains opt-in. The app and command-line pipeline
use the saved `settings.splat.enabled` in `project.samcloud.yml`. A missing key still means off.
The splat runs after filtering and before DXF/IFC so the AI review can use it. If the trainer or a compatible
NVIDIA GPU is unavailable, the pipeline explains why it skipped the step and continues with the exports.

Once the dense cloud is ready, you can also request a splat directly. This command reports an error
if the trainer or GPU is unavailable.

```
python -m samcloud.splat.run --project <project folder> [--quality fine|compact|rooms]
python -m samcloud.splat.run --project <project folder> --start-views   # only find the floor and the start views again, one to two minutes
```

Eye level is 1.6 m above the floor under the capture positions. Indoors that floor is even: beds, tables and carpets do not
lift it. In a building with stairs the way the camera was carried tells which floor belongs to a capture: always the one
right below it; storeys and landings are even, stairs are followed. The classes floor and stairs show where it is, without a
classification the whole cloud. When a finished project is classified or filtered again, the pipeline keeps a splat that
still belongs to the cameras, the photos and the dense cloud (`--keep-current`) and only finds the floor and the start views
again; `--start-views` does the same alone. The button in the app computes the splat again from the new cloud.

A failed or missing splat never stops the processing of the project. A stopped run goes on after its last finished
step. Laser scan projects have no photos and are refused.

## Trainer

`settings.splat.trainer` chooses the training program; the splat section and the project form have the same choice.
Both need an NVIDIA graphics card and an own Python environment, so the main environment of SAMcloud stays unchanged.

| | `gsplat` (default) | `perf_gs` |
|---|---|---|
| what it is | SAMcloud's own training (`samcloud/splat/gsplat_trainer.py`) on the `rasterization` function of [gsplat](https://github.com/nerfstudio-project/gsplat) 1.5.3 | the program [PERF-GS](https://github.com/electronicarts/perf-gs), commit `57daed2` |
| licence | Apache-2.0 | its NOTICE names parts under the Inria licence: research and evaluation only |
| commercial use | allowed | not allowed (ask the rights holders) |
| found in | `SAMCLOUD_GSPLAT`, `gsplat_directory` in `config/splat.yaml`, `tools/gsplat` | `SAMCLOUD_PERF_GS`, `trainer_directory`, `tools/perf-gs` |

**Setting up gsplat (Windows):** install Python 3.10 (64-bit) next to your other Python, then run `setup_gsplat.bat` in the
SAMcloud folder once. It makes `tools/gsplat/.venv` from `requirements-gsplat.txt` (about 3 GB to download)
and draws a small test picture at the end. Python 3.10 is
needed because the ready-made gsplat for Windows exists for it only. `setup.bat` offers the same step. On Linux make
`tools/gsplat/.venv` yourself with the packages of `requirements-gsplat.txt`, gsplat 1.5.3 from PyPI instead of the
Windows file; it then compiles its CUDA part on first use (not tested by us). Without a trainer everything else works,
and finished splats can still be viewed and shared.

Every run starts with the same test picture, before the hours of the masks. The app does it once per state of the environment
and remembers the result (`projects/.samcloud_splat_check.json`), but of the failures only a broken installation. Then run
`setup_gsplat.bat` again and press "Check again" on the splat page.

**PERF-GS** is set up as its own documentation says, with its environment in `.venv`. SAMcloud never changes that folder.
It makes a copy next to it (`perf-gs-samcloud-…`) with a few added lines: masks, photos read from disk instead of kept in
RAM, start from given points.

**Quality of the two** (one 360 project of a flat, quality `fine`; photos that were not trained on, without persons; higher is better):

| Drawn with | Photos | gsplat, 4.8 million splats | PERF-GS, 8.6 million splats |
|---|---|---|---|
| the browser viewer of SAMcloud | 20 | 24.06 dB, SSIM 0.886 | 24.42 dB, SSIM 0.891 |
| the same, brightness of each photo matched | 20 | 27.26 dB | 27.21 dB |
| the trainer's own evaluation, before the export for the browser | 319 | 24.11 dB | 25.15 dB |

PERF-GS is about 1 dB ahead in its own evaluation, and about 0.4 dB in the browser. Close edges show somewhat more artefacts with gsplat.
gsplat is the default because of its licence, not because of better pictures.

Choosing another trainer marks the finished splat as outdated; it is still shown and can be shared, and nothing is computed
until you ask for it. A project from before this choice keeps its PERF-GS splat, also when it is processed again.

## Commercial use

A splat may be used commercially only when all three parts allow it. SAMcloud checks this for every splat, writes it to
`licence` in `splat_meta.json`, and shows it where a splat is created, viewed and shared.

| Part | allows it | does not |
|---|---|---|
| Trainer | gsplat | PERF-GS |
| Camera alignment | `products/dense/features.json` (before the dense cloud: `products/sparse/features.json`) says `"commercial": true` | SiftGPU; also every project without that file, because older versions always used SiftGPU |
| Depths | COLMAP stereo, MoGe-2 (MIT), Depth Anything V2 Small (Apache-2.0) | Depth Anything V2 Large (CC-BY-NC-4.0) |

If the depth step of the project used Depth Anything V2 Large, or nobody knows which model, gsplat does not touch those points:
the run computes its own with MoGe-2 (step `depth`). Without MoGe-2 it starts from the COLMAP stereo points (`fused.ply`) alone; `licence` and `notes` in
`splat_meta.json` name what was used. Whoever opens a shared splat that is not for commercial use sees a line that says so.

What we read about the other software of this chain (technical check of 2026-12-26, no legal advice):

- Packages in the gsplat environment: gsplat Apache-2.0; NumPy, PyTorch, Jinja2, networkx, sympy, psutil and others BSD; rich,
  jaxtyping and others MIT; OpenCV, ninja, packaging Apache-2.0 or BSD; typing_extensions PSF-2.0 (Python licence, commercial use allowed). Source: the
  `METADATA` files of the installed packages. The binary of gsplat contains GLM (MIT or "Happy Bunny", a modified MIT licence; the user
  may choose): `gsplat/cuda/csrc/third_party/glm/copying.txt` in the installed package. gsplat's wrappers for the Inria rasterizer need a
  package that is not installed, and SAMcloud does not call them. gsplat's densification strategies are not used either.
- PyTorch for Windows contains NVIDIA's CUDA and cuDNN libraries. The PyTorch package brings no text of their licences.
  NVIDIA's [CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html) and
  [cuDNN licence](https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html) allow installing and using them,
  for applications on NVIDIA graphics cards; we found no restriction on the results. Passing the libraries on is allowed only
  inside an application with functions of its own and under matching terms. SAMcloud does not contain or pass on these
  files: `pip` loads them from PyTorch to your computer. Whoever ships a ready-made package with them has to meet those terms.
- PyTorch also contains Intel's OpenMP library (`libiomp5md.dll`); we did not check its terms. The same holds: not passed on by SAMcloud.
- MoGe-2 ViT-L Normal: the weights are MIT by their model card (`license: mit` in `models/moge2/vitl-normal/README.md`, the card of
  [Ruicheng/moge-2-vitl-normal](https://huggingface.co/Ruicheng/moge-2-vitl-normal)); the `moge` package 3.0.0 is MIT
  (`licenses/LICENSE` in the installed package). What the weights were trained on was not checked.
- Persons and pets are masked with SAM 3 (SAM License: commercial use allowed, some purposes excluded, such as military).
- Patents were not checked.

## What the step does

1. Persons and pets (outdoors also the sky) are found in the photos. Persons and pets are not trained on.
2. Start points come from the classified and filtered cloud, coloured from the photos. What the filters took away comes back
   from the dense cloud, and from the depth points if the project has them, only where the photos prove it: the view
   through a window, thin parts, but no mirror images and no persons. The splat starts from the dense cloud alone, and says so in the log and in `notes`, when there is no
   classified cloud, when it belongs to an older alignment or cannot be read, or when it holds depth points of a model that
   forbids commercial use. `settings.splat.start_cloud: dense` in the project file asks for that. Outdoors, sky-coloured fringe points are dropped,
   blank walls without points are filled where photos from three places agree, and the far background gets a shell of
   its own, so that sky does not become fog inside the scene.
3. A short reference training finds the exposure of every photo; the photos are brought to one common exposure.
4. `compact` is trained (for phones), then the chosen quality.
5. Every 8th photo is kept back. The splat is compared with these photos (PSNR, SSIM); it is not trained again with them.

The size follows the project: one start point per 12 mm of captured surface, coarser where even the nearest photo is
far away, and 45 training steps per photo. If that does not fit the graphics card, the points get coarser and `rooms`
is recommended: one training per room of the project's IFC, or per area of equal size, joined afterwards.

With gsplat a card with 8 GB should do for smaller projects (calculated, not tested). At least 3 GB of graphics memory and 8 GB of RAM stay free; otherwise the training stops with a message.

## Pictures from given cameras

`samcloud.splat.render_views.render_views(project_dir, cameras, out_dir)` draws the finished splat with gsplat and returns the
PNG files. A camera is `{"name": "a", "camera": [width, height, fx, fy, cx, cy], "pose": <3 x 4 camera-from-world>}` in the
coordinates of the dense model. Without a current splat, or without gsplat, the list is empty and the log
says why; an unusable camera raises `ValueError`. The same as a command, in the
Python of the trainer:

```
tools/gsplat/.venv/Scripts/python.exe samcloud/splat/render_views.py --project <project folder> --cameras cameras.json --out <folder>
```

## Files

`products/splat/web/*.spz` (what the viewer loads), `splat_meta.json` (views, size, timings, quality), `splat_status.json`
(progress) and `work/` (photos, masks and trainings; several GB while it works).

After a successful run the large files in `work/` are removed. The SAM result, the size estimate, the logs and the record
of finished results stay (a few MB): the same quality again, or going back to one already made, needs no training. A
quality that was not made yet repeats the preparation (points, reference training, exposure, `compact`). A failed or
cancelled run removes nothing, so that it can go on. The storage option `keep_processing_cache` of the project keeps
everything. Files that the splat step did not write itself, and links, are never touched.

The mirror masks of the classification stay in `products/dense/sam_mirror` until the splat step has copied the ones it needs
to `work/mirrors`; the pipeline removes them after the step, also when it failed.

If the run stops during the splat or later (crash, restart of the computer), the finished cloud is not computed again: the
overview shows **Continue processing**, which goes on with the splat, the exports and the DXF/IFC, and **Continue without splat**,
which switches the splat off first. On the command line `--resume-classification` does the same (`products/finished_cloud.json`
notes the state); `--reclassify` classifies again.

The note holds paths relative to the project and is only used while the cloud is whole and fits the cameras. If settings or classes of the
cloud changed since, the overview says that they only apply after a new classification and offers to continue with the present cloud.
While a DXF/IFC, surroundings or splat job of the stopped run is still at work, the project stays locked and continuing has to wait.

A splat belongs to one dense reconstruction; new classes or filters do not make it outdated. After a new one `load_splat_meta` and `load_splat_status` return
`outdated: true`: its coordinates no longer fit the point cloud, so it can still be looked at but is not the current
result. A replaced photo (for example a person made unrecognisable) is found by the next run, which then trains again
with the new photo: it compares the content of all photos, never their times, and does not use the undistorted copies of
the dense step, which may still show the old picture. Pages do not look for it, because that would check every photo
each time. If the photos are not there (disk not connected), a new run stops with a message and the existing splat
stays; only a project whose photos no run has seen is trained from the copies of the dense step, and again from the
photos as soon as they are there. For a 360 project the photos are the cube faces: after changing a panorama, the cube
faces must be made again first, otherwise the splat still shows the old picture. Only one run per project works at a
time (`work/run.lock`, released by the operating system when a run ends or dies).
