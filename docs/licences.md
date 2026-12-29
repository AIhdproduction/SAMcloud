<!-- SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md -->
# Licences of the default processing chain

This page answers one question: **may the results of a standard SAMcloud run be used commercially?** Checked on
2026-12-26 against the installed files and the upstream licence texts. It is a technical overview, not legal advice.
[NOTICE.md](../NOTICE.md) has the complete list with versions and copyright holders.

**Result:** with the default settings, no program, model or library in the chain is limited to non-commercial use.
Three parts that are limited can still be chosen by hand; the project then shows "no commercial use".
Points where a licence question stays open are listed under [Open points](#open-points).

## Two different things

- **Non-commercial (NC)**: the licence forbids commercial use. Such a part must not run in a commercial project at all.
- **Copyleft (GPL, AGPL, LGPL)**: commercial use is allowed. The duty concerns passing on the *program*, or, for the
  AGPL, letting others use a modified version over a network: the source code must then be offered under the same
  licence. Point clouds, plans and models made with the program are not affected.

## What was replaced

| Part | Before | Default now |
|---|---|---|
| Image features (SIFT) | SiftGPU inside COLMAP (University of North Carolina: education, research and non-profit only) | COLMAP's CPU extractor, based on VLFeat (BSD-2-Clause) |
| Feature matching | SiftGPU inside COLMAP | own exact matcher in PyTorch (`samcloud/colmap/matching.py`), without a CUDA GPU COLMAP's CPU matcher |
| Indoor depth model | Depth Anything V2 Large (CC-BY-NC-4.0) | MoGe-2 ViT-L Normal (MIT) |

## The chain, step by step

| Step | Parts | Licence | Commercial use |
|---|---|---|---|
| Camera alignment | COLMAP 4.2.0 source code | BSD-3-Clause | yes |
| | VLFeat (CPU SIFT, inside COLMAP) | BSD-2-Clause | yes |
| | **SiftGPU** (inside COLMAP; runs only with `features.engine: siftgpu`) | education, research, non-profit | **no** |
| | Ceres, Eigen, PoseLib, faiss, Boost, glog, OpenBLAS, METIS (inside COLMAP) | BSD-3-Clause, MPL-2.0, MIT, BSL-1.0, Apache-2.0 | yes |
| | SuiteSparse (`cholmod.dll`, `spqr.dll` and helpers) | mixed: BSD-3-Clause, LGPL-2.1+, and GPL-2.0+ for SPQR and CHOLMOD's Supernodal, Modify and MatrixOps modules | yes, copyleft |
| | LSD line detector (inside COLMAP, used only for its orientation alignment and rectification; SAMcloud does not call them) | AGPL-3.0+ | yes, copyleft |
| | CGAL (Delaunay meshing of COLMAP; SAMcloud does not call it), GMP, MPFR | GPL-3.0+ / LGPL-3.0+ | yes, copyleft |
| | Qt 6 (COLMAP's window, not opened by SAMcloud) | LGPL-3.0 | yes, copyleft |
| | pycolmap 4.2.1 (Windows wheel from PyPI, built without GPU support, no SiftGPU) | BSD-3-Clause, bundles COLMAP's CPU libraries | yes |
| Scale and control points | AprilTag `tag36h11` through OpenCV ArUco | BSD-2-Clause, Apache-2.0 | yes |
| Dense reconstruction | COLMAP PatchMatch stereo and fusion | BSD-3-Clause | yes |
| | NVIDIA CUDA runtime (in COLMAP and PyTorch) | NVIDIA CUDA EULA, proprietary | yes |
| Classification | SAM 3 weights | SAM License (Meta) | yes, with use restrictions (military, weapons and others) |
| | Ultralytics, ultralytics-thop, CLIP fork | AGPL-3.0 | yes, copyleft |
| | SegEarth-OV3 | published method, own implementation | yes |
| | FlurSeg weights (optional outdoor engine) | DINOv3 License (Meta) | yes, with use restrictions; see open points |
| Depth prior (indoor) | MoGe-2 weights and package | MIT, Apache-2.0 | yes |
| | Depth Anything V2 Small (choice) | Apache-2.0 | yes |
| | **Depth Anything V2 Large** (runs only when chosen) | CC-BY-NC-4.0 | **no** |
| Lines, plans, IFC, DXF | OpenCV LSD | Apache-2.0 / MIT | yes |
| | IfcOpenShell, ifctester | LGPL-3.0+ | yes, copyleft |
| | ezdxf, Shapely (GEOS), Open3D, trimesh | MIT, BSD-3-Clause (GEOS LGPL-2.1), MIT, MIT | yes |
| | plyfile | GPL-3.0+ | yes, copyleft |
| AI review (default: Claude subscription) | `claude-agent-sdk` (`claude_code`, starts external `claude.exe`) | MIT (`claude-agent-sdk`); Anthropic terms (`claude.exe`) | see the terms of the Anthropic account |
| | Ollama (local choice) | MIT | yes |
| | Qwen3.8-27B (`smtek/Qwen3.8-27B:Q3_K_XL`, local Ollama model) | Apache-2.0 | yes |
| | Claude API, OpenAI, OpenRouter, compatible endpoints (choice) | terms of the provider | see the terms of the account |
| Furniture shapes (optional TRELLIS.2 install) | TRELLIS.2 code and weights, CuMesh, FlexGEMM | MIT | yes |
| | DINOv3 image encoder | DINOv3 License (Meta) | yes, with use restrictions |
| | nvdiffrast, nvdiffrec, RMBG-2.0 | non-commercial | **not installed and not loaded**, blocked in `tools/trellis/trellis_shape.py` |
| Viewers and shares | Potree, PotreeConverter | BSD-2-Clause (LASzip LGPL-2.1) | yes |
| | three.js, Spark, jQuery, i18next, tween.js, spectrum, proj4js, d3 | MIT, d3 BSD-3-Clause | yes |
| | `BinaryHeap.js` (part of Potree) | CC attribution-noncommercial **or** MIT, stated by the author in the file header | yes, under MIT |
| Splat (optional) | gsplat 1.5.3 (default, via `setup_gsplat.bat`) | Apache-2.0 (bundled GLM: MIT) | yes |
| | PERF-GS (optional external trainer) | Inria non-commercial licence | **no** (see [splat.md](splat.md)) |
| Laser scan import | pye57, libE57Format, Xerces-C++ | MIT, BSL-1.0, Apache-2.0 | yes |
| Video frames | FFmpeg inside `opencv-python` | LGPL-2.1+ | yes, copyleft |

The COLMAP binary as a whole contains GPL and AGPL parts. Running it is unrestricted. Whoever **passes on** the binary
has to follow the GPL/AGPL, and cannot at the same time meet SiftGPU's non-profit restriction. SAMcloud therefore does
not ship COLMAP; every user downloads it from the COLMAP project.

Where SiftGPU's code is, even though the default chain never calls it (checked on 2026-12-26):

- **COLMAP 4.2.0 for Windows (CUDA release):** compiled into `colmap.exe`. SAMcloud passes on no copy: `/colmap/` is in
  `.gitignore`, the repository contains no COLMAP file, and `setup.bat` only names the
  [download page](https://github.com/colmap/colmap/releases). The user downloads and unpacks it.
- **pycolmap 4.2.1:** `pip` fetches it from [PyPI](https://pypi.org/project/pycolmap/) during `setup.bat`; it is not in
  the repository either. The Windows wheel reports "without GPU support" (`pycolmap.COLMAP_build`), and none of
  SiftGPU's shader code is in it; the name appears only in one message text.

A COLMAP build without SiftGPU (`GPU_ENABLED=OFF`)
would also lose the CUDA dense reconstruction.

## Status of a project

The sidebar (above the names of the models; the reason is its tooltip) and the processing report show whether the
chain of the open project allows commercial use, and what stands against it (`samcloud/core/licence_status.py`). The status comes from what the run recorded:

| Record | Written by | Reason shown |
|---|---|---|
| `products/sparse/features.json` (`extractor`, `matcher`, `commercial`) | camera alignment, after its success; removed when a new alignment starts | SiftGPU was chosen |
| `products/dense/features.json` | dense fusion: copy of the record of the alignment it used | as above |
| `products/classified/provenance.json` (`features`, `depth_prior`) | end of the run: what the finished cloud was computed with | as above. Without a record: made before 2026-12-26 with SiftGPU, or the run was interrupted |
| `products/dense/depth_prior.json` | depth prior (read for results without `provenance.json`) | Depth Anything V2 Large was used |
| `products/splat/splat_meta.json` (`licence.commercial`) | splat step | the splat trainer is not marked as commercial |

The status follows the most finished result: the classified cloud, else the fused cloud, else the alignment. Laser scan projects (`acquisition.type: scan`) have no image alignment or depth model, so only `splat_meta.json` applies if a splat is present. When a new
alignment waits for control points while the older cloud is still shown, the older cloud's record counts.

Before the first run the status follows the project settings. To make an older project commercially usable, run it again
from the camera alignment with the default settings.

## Settings

| Setting | Default | Other values |
|---|---|---|
| `config/colmap.yml` → `features.engine` | `commercial` | `siftgpu` |
| `config/colmap.yml` → `depth_prior.usage` | `commercial` (`commercial_model: moge2`) | `non_commercial` |

Both can be changed per project in Settings. SAMcloud never falls back to a non-commercial part: when MoGe-2 is missing,
step 6 continues without a depth prior, and the project page and the report say so; when no CUDA GPU is available, matching runs on the CPU.

## Open points

- **Training data of models.** The licences above cover the *weights*. Several of the models (MoGe-2, FlurSeg's base
  checkpoint, SAM 3, DINOv3) were trained on data sets with their own terms. FlurSeg starts from an EoMT checkpoint
  trained on ADE20K, whose images are offered for non-commercial research. The authors publish that checkpoint under
  MIT. Whether data terms carry over to weights is not settled; FlurSeg is optional, the default engine is SAM 3.
- **Licence texts missing next to binaries.** The COLMAP release has no licence files for its bundled DLLs. The entries
  above come from the upstream projects and from the names found in the binaries.
- **Cloud AI providers** are bound by the terms of the user's own account, not by a software licence.
