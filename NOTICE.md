# SAMcloud notice

SAMcloud
Copyright (C) 2026 AIhdproduction

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU Affero General Public License as published by the Free
Software Foundation, version 3 of the License. The full license text is in
[LICENSE](LICENSE).

Additional attribution terms under AGPL-3.0 sections 7(b) and 7(c) apply; see [ATTRIBUTION.md](ATTRIBUTION.md).

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the GNU Affero General Public License for more details.

## Network use (AGPL section 13)

SAMcloud has a web interface. If you modify SAMcloud and let other people use
the modified version over a network, you must offer them the corresponding
source code of your version under the AGPL-3.0.

## Third-party software, models, and data

SAMcloud uses, and in some cases downloads, third-party software, model
weights, and data. These are not part of SAMcloud and are not licensed by the
copyright holder. Each component remains subject exclusively to its own
license, terms of use, and access conditions. Every user is solely responsible
for obtaining the required access and licenses and for complying with their
terms. This applies in particular to commercial use, which may require separate
licenses from the third parties. Two parts are for non-commercial use only and run
only when the user selects them: SiftGPU (inside COLMAP) and the Depth-Anything-V2
Large weights (CC-BY-NC-4.0). [docs/licences.md](docs/licences.md) shows the
default chain step by step. The SAM 3 weights (SAM
License) and the DINOv3-based FlurSeg weights (DINOv3 License) allow commercial
use but carry use restrictions and the duty to accompany redistributions with a
copy of the license.

The licenses below were read from the installed package metadata
(`venv/Lib/site-packages/*.dist-info`), from the license files shipped in
`third_party/`, `assets/potree/` and `tools/PotreeConverter/`, or taken from the
upstream project. The pinned versions are those of `requirements.txt`. Entries
that were checked against upstream sources name the source URL; check the upstream
terms again before you redistribute or use a component commercially.

### External programs, models, and data

| Component | Used for | License |
|---|---|---|
| COLMAP 4.2.0 (CUDA build in `colmap/`) | camera alignment and dense reconstruction (called as an external program) | BSD-3-Clause ("new BSD", Copyright ETH Zurich and UNC Chapel Hill, and The COLMAP Contributors), per <https://github.com/colmap/colmap/blob/main/LICENSE>; the version is taken from the README, the folder has no license file of its own. The binary contains the parts in the next rows |
| VLFeat (inside COLMAP) | SIFT feature extraction on the CPU, the default | BSD-2-Clause (Copyright 2007-11 Andrea Vedaldi and Brian Fulkerson, Copyright 2012-13 The VLFeat Team) |
| SiftGPU (inside COLMAP) | SIFT extraction and matching on the GPU; runs only with `features.engine: siftgpu` | **non-commercial**: use for educational, research and non-profit purposes (Copyright University of North Carolina at Chapel Hill, <https://github.com/colmap/colmap/blob/main/src/thirdparty/SiftGPU/LICENSE>) |
| SuiteSparse (inside COLMAP: CHOLMOD, SPQR, AMD, CAMD, COLAMD, CCOLAMD) with METIS | sparse solver of the bundle adjustment | AMD, CAMD, COLAMD, CCOLAMD BSD-3-Clause; CHOLMOD LGPL-2.1-or-later with GPL-2.0-or-later modules (Supernodal, Modify, MatrixOps); SPQR GPL-2.0-or-later (<https://github.com/DrTimothyAldenDavis/SuiteSparse/blob/dev/LICENSE.txt>); METIS Apache-2.0 |
| LSD (inside COLMAP) | line detection for COLMAP's orientation alignment and rectification, not called by SAMcloud | AGPL-3.0-or-later (Copyright 2007-2011 Rafael Grompone von Gioi) |
| CGAL with GMP and MPFR (inside COLMAP) | COLMAP's Delaunay mesher, not called by SAMcloud | CGAL GPL-3.0-or-later and LGPL-3.0-or-later per package (<https://www.cgal.org/license.html>); GMP and MPFR LGPL-3.0-or-later |
| Qt 6 (inside COLMAP) | COLMAP's own window, not opened by SAMcloud | LGPL-3.0 |
| SAM 3 model weights by Meta (`models/sam3.pt`, access via Hugging Face) | semantic segmentation and instance masks | Meta "SAM License" (<https://github.com/facebookresearch/sam3/blob/main/LICENSE>); Hugging Face lists it as "other" and gates the weights behind a login and acceptance of the conditions (<https://huggingface.co/facebook/sam3>). The license (last updated 2025-11-19; text verified 2026-11-15) grants a non-exclusive, worldwide, royalty-free right to use, reproduce, distribute and create derivative works (§1(a)). It contains no commercial-use restriction and no revenue or user threshold (it does not mention commercial use explicitly). Redistribution must include a copy of the license (§1(b)(i)). Excluded uses are trade-control and sanction targets, ITAR, military and warfare, nuclear, espionage and weapons uses (§1(b)(v)). Outputs (segmentations) are not restricted by the license. Meta may terminate on breach (§6) and modify the terms (§8). SAMcloud does not redistribute the weights |
| FlurSeg weights by AIhdproduction (EoMT with DINOv3-L backbone, trained on SAM 3 pseudo-labels, `models/flurseg_*`) | fast outdoor classification | own training result, fine-tuned from `tue-mps/eomt-dinov3-ade-semantic-large-512` (MIT, <https://huggingface.co/tue-mps/eomt-dinov3-ade-semantic-large-512>) with a DINOv3 backbone. The published weights are under the DINOv3 License (a custom Meta agreement, <https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md>; see <https://huggingface.co/AIhdproduction/Flurseg>). The weights fall under the DINOv3 License (last updated 2025-08-19) because EoMT's DINOv3 checkpoints are deltas to Meta's DINOv3 weights; the MIT label of the EoMT checkpoint covers the EoMT parts, not the DINOv3 weights. The terms match the SAM License: royalty-free use, distribution and derivative works; no commercial-use restriction or threshold; a copy of the license must accompany redistribution; the same excluded uses (§1(b)(v)); outputs unrestricted. SAM 3 was used only as a label teacher; its weights are not part of FlurSeg. The SAM License contains no clause restricting the training of other models on SAM 3 outputs |
| Depth-Anything-V2 code (`third_party/Depth-Anything-V2`, only `metric_depth/depth_anything_v2` is used) | indoor metric depth prior | Apache-2.0 (license file in the folder) |
| Depth-Anything-V2 Metric-Hypersim Large weights (`models/depth_anything_v2/depth_anything_v2_metric_hypersim_vitl.pth`, downloaded by the user, not redistributed) | optional indoor depth prior of step 6; runs only when chosen (`depth_prior.usage: non_commercial` or the project's depth model) | CC-BY-NC-4.0, non-commercial use only; outdoor projects never use the prior unless `outdoor_depth` is switched on |
| Depth-Anything-V2 Metric-Hypersim Small weights | lightweight commercial option | Apache-2.0 |
| MoGe-2 ViT-L Normal weights (`models/moge2/vitl-normal/model.pt`) | default indoor metric depth and optional surface normals | MIT (model card `license: mit`, based on `facebook/dinov2-large`). The optional `moge` package (imported in `samcloud/colmap/depth_prior.py`, not in `requirements.txt`; version 3.0.0 checked in `venv`) is MIT (Copyright Microsoft Corporation) and ships the Apache-2.0 text for the DINOv2 code it contains |
| TRELLIS.2 shape pipeline and helper libraries (optional, installed by `tools/trellis/setup_trellis.py` into its own WSL2 distro `SAMcloud-TRELLIS`, not into `venv`): `microsoft/TRELLIS.2` code, CuMesh, FlexGEMM; weights `microsoft/TRELLIS.2-4B` and `microsoft/TRELLIS-image-large` (decoder files only) | optional furniture shape probe of the AI review (`review_shape_probes`) | `LICENSE` files read in the installed distro: TRELLIS.2 MIT (Copyright Microsoft Corporation), CuMesh MIT, FlexGEMM MIT (both Copyright 2025 Jianfeng Xiang). The weights are downloaded by the user's installation and are not redistributed; both model cards state MIT (read 2026-12-26). `nvdiffrast` and `nvdiffrec` (NVIDIA non-commercial) are deliberately not installed, and the shape path loads neither (`tools/trellis/trellis_shape.py` blocks them) |
| DINOv3 image encoder `facebook/dinov3-vitl16-pretrain-lvd1689m` (optional, used by TRELLIS) | image features of the furniture shape probe | DINOv3 License (custom Meta agreement, <https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md>). The weights are access-gated on Hugging Face; the user accepts the licence with their own account during `setup_trellis.py`, and the token stays inside the WSL distro |
| AprilTag `tag36h11` family (generated and detected through OpenCV's `cv2.aruco`, `DICT_APRILTAG_36h11`) | printable scale and survey targets, tag detection | tag family and detector design by the AprilRobotics / University of Michigan project, BSD-2-Clause upstream (Copyright The Regents of the University of Michigan, <https://github.com/AprilRobotics/apriltag/blob/master/LICENSE.md>). SAMcloud uses only the implementation in OpenCV (Apache-2.0) and ships no AprilTag source code |
| SegEarth-OV3 method (arXiv:2512.08730) | published method for SAM 3 head fusion, own implementation in `samcloud/engine/classify.py` | method and paper reference only; no code from the authors is included (only names and docstrings refer to it). Add their license if code is ever copied |
| swisstopo CHGeo2004 geoid grid (`ch_swisstopo_chgeo2004_ETRS89_LN02.tif`, fetched with `pyproj sync`) | LN02 heights for LV95 exports | swisstopo terms of use for free geodata: use, including commercial use, is free; a source reference ("©swisstopo" or "Federal Office of Topography swisstopo") is mandatory, <https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices>. Not verified separately for this single grid file |
| Windows system font Arial (read from `C:/Windows/Fonts` if present) | text on the printable target PDFs | not redistributed; Pillow's default font is used when Arial is missing |
| OpenCV line segment detector (`cv2.createLineSegmentDetector`, part of `opencv-python`) | default 2D line detector of the optional 3D line mapping (`samcloud/lines3d`) | Apache-2.0 like the rest of OpenCV; the detector was removed in OpenCV 3.4.6 / 4.1.0 because of the original LSD code licence and restored in 4.5.4 with MIT-licensed replacement code (verified 2026-11-27) |
| DeepLSD code (<https://github.com/cvg/DeepLSD>, commit f7d9d62; optional, not installed by `requirements.txt`) | optional 2D line detector of `samcloud/lines3d` (distance and angle field, then LSD), used only when the package, pytlsd and the weights file are present | MIT (Copyright 2022 by the DeepLSD author, LICENSE in the repository); checked against the cloned source on 2026-11-27. Its other dependencies at inference (kornia, Apache-2.0; omegaconf, BSD-3-Clause) are installed only with it |
| DeepLSD weights `deeplsd_md.tar` (downloaded by the user from `cvg-data.inf.ethz.ch`, not redistributed, never downloaded by SAMcloud) | optional 2D line detection | MIT according to the DeepLSD README ("Both models are released under an MIT license", verified 2026-11-27). Trained on a MegaDepth subset (depth maps and SfM models CC BY 4.0; the original photos "come with their own licenses", <https://www.cs.cornell.edu/projects/megadepth/>). The `deeplsd_wireframe.tar` weights are refused by SAMcloud: they are trained on the Wireframe dataset, which states no licence (<https://github.com/huangkuns/wireframe>) |
| pytlsd (<https://github.com/iago-suarez/pytlsd>, compiled from source; optional) | LSD step inside DeepLSD | the wrapper repository states MIT, but `src/lsd.cpp` and `src/lsd.h` are the original LSD code under AGPL-3.0-or-later (Copyright 2007-2011 Rafael Grompone von Gioi, IPOL 2012); the compiled module is AGPL-3.0-or-later, the same licence as SAMcloud. Commercial use is allowed with the AGPL source-offer duties |

### Viewer components

`assets/vendor/three/` is part of the repository: three.js r170 (`three@0.170.0`, MIT, `LICENSE` and `README.md` in the
folder) with `OrbitControls.js`, `GLTFLoader.js` and `BufferGeometryUtils.js`. Only the import paths were changed. It
draws the IFC viewer on the DXF page and the IFC model of a project share. A project share copies these files with their
`LICENSE` into the uploaded package; a point cloud share (`samcloud/share/export.py`) copies the Potree build with its `LICENSE`
and these files from `assets/potree/libs`: jQuery, jQuery UI, spectrum, `other/BinaryHeap.js`, tween.js, d3, proj4js,
i18next and three.js (`three.min.js`; the project share adds `three.module.js` and `GLTFLoader.js`). Their own license
files are not copied with them; whoever publishes a share should check that the file headers carry the required
notices (d3 and the BSD/MIT terms ask for the copyright notice to be kept).

`samcloud/viewer/splat_viewer/vendor/` is part of the repository: the same unchanged `three.module.js` (three.js r170, MIT) and
Spark 0.1.8 (`@sparkjsdev/spark@0.1.8`, MIT, Copyright 2025 World Labs Technologies, Inc.), which draws the Gaussian splats.
Both `LICENSE` files lie next to them and are copied into a share together with the viewer.

`samcloud/share/viewer_template/fonts/roboto-latin.woff2` is part of the repository: the Latin subset of Roboto (Copyright 2011 The
Roboto Project Authors, SIL Open Font License 1.1) as bundled with NiceGUI, the font of the app. Every share contains it with its
`LICENSE.txt`. The GitHub mark in the header of the shared pages only links to the repository; it is a trademark of GitHub, Inc.

The following components are installed by hand into `assets/potree/` and `tools/`. These folders are excluded from Git.
Their own license files stay with them.

| Component | Used for | License |
|---|---|---|
| Potree 1.8.0 (`assets/potree/build`, version read from `potree.js`) | browser point cloud viewer | BSD-2-Clause (`assets/potree/LICENSE`) |
| PotreeConverter 2.x (`tools/PotreeConverter`, exact version not recorded in the files) | converts LAS to the Potree octree | BSD-2-Clause (`licenses/license_potree_converter.txt`); its `licenses/` folder also lists Brotli (MIT), nlohmann json (MIT), and LASzip (LGPL-2.1) |
| three.js, d3, jQuery UI, proj4js, OpenLayers 3, Cesium, MeshLine, plasio, sql.js, GeoPackage, json5, jsTree, spectrum, stats.js, tween.js, Brotli (in `assets/potree/libs`) | libraries shipped with the Potree distribution | the license file in each `libs/` subfolder: MIT for three.js, MeshLine, plasio, sql.js, GeoPackage, json5, jsTree, spectrum, stats.js, tween.js and Brotli; BSD-3-Clause for d3; BSD-2-Clause for OpenLayers 3; Apache-2.0 for Cesium; jQuery UI and proj4js carry their own MIT-style terms in their files |
| jQuery 3.1.1, i18next 1.8.0, shapefile 0.6.2, copc, laz-perf, zstd-codec, dat.gui, BinaryHeap (in `assets/potree/libs`, no separate license file) | libraries shipped with the Potree distribution | jQuery MIT and i18next MIT (file headers and upstream, <https://github.com/jquery/jquery/blob/main/LICENSE.txt>, <https://github.com/i18next/i18next/blob/master/LICENSE>); shapefile BSD-3-Clause (<https://github.com/mbostock/shapefile/blob/master/LICENSE.txt>); copc.js MIT (<https://github.com/connormanning/copc.js>); laz-perf Apache-2.0 (<https://github.com/hobuinc/laz-perf>); zstd-codec MIT (<https://github.com/yoshihitoh/zstd-codec/blob/master/LICENSE>); dat.gui Apache-2.0 (file header). `other/BinaryHeap.js` carries a header "Creative Commons attribution-noncommercial license; may also be considered MIT" (Marijn Haverbeke), so treat it as MIT only on that author's statement. Bundled third-party code inside the minified copc and zstd-codec files was not checked |

### Python packages (`requirements.txt`)

| Package | Version | Used for | License |
|---|---|---|---|
| Ultralytics | 8.4.138 | SAM3 inference | AGPL-3.0 |
| ultralytics-thop (dependency of Ultralytics) | 2.1.6 | model profiling | AGPL-3.0 |
| PyTorch | 2.14.0+cu126 | GPU inference | BSD-3-Clause; some bundled parts under Apache-2.0, MIT, BSL-1.0 and others (see its package metadata) |
| TorchVision | 0.29.0+cu126 | image models and transforms | BSD-3-Clause (metadata: "BSD") |
| Transformers | 5.22.1 | FlurSeg (EoMT-DINOv3) model code | Apache-2.0 |
| NiceGUI | 3.17.1 | user interface (bundles web front-end libraries, see its package) | MIT |
| pycolmap | 4.2.1 | control point and tag adjustment, model transforms | BSD-3-Clause |
| NumPy | 2.2.6 | arrays | BSD-3-Clause |
| SciPy | 1.18.1 | spatial and sparse algorithms | BSD-3-Clause |
| OpenCV (`opencv-python`) | 4.12.0.88 | image processing, ArUco/AprilTag detection | Apache-2.0 (bundled third-party libraries listed in its `LICENSE-3RD-PARTY.txt`) |
| laspy | 2.7.0 | LAS reading and writing | BSD-2-Clause |
| pye57 | 0.4.19 | reading E57 laser scans | MIT (Copyright 2018 David Caron) |
| libE57Format (compiled into pye57) | not recorded in the package | E57 file format | BSL-1.0 (<https://github.com/asmaloney/libE57Format>) |
| Xerces-C++ (`xerces-c_3_2.dll`, shipped in the pye57 wheel) | 3.2 | XML section of E57 files | Apache-2.0; the wheel contains neither the licence nor the NOTICE text, both are in `licenses/xerces-c` |
| pyquaternion (dependency of pye57) | 0.9.9 | rotations in E57 files | MIT |
| plyfile | 1.1.2 | PLY reading and writing | GPL-3.0-or-later (package metadata), see "License compatibility" |
| pyproj (PROJ) | 3.7.1 | coordinate transformations | MIT |
| ezdxf | 1.4.5 | DXF writing and checking | MIT |
| Shapely (GEOS) | 2.2.0 | plan geometry | BSD-3-Clause (GEOS: LGPL-2.1) |
| scikit-image | 0.26.0 | orthophoto and plan processing | BSD-3-Clause |
| scikit-learn | 1.9.1 | clustering | BSD-3-Clause |
| ExifRead | 3.5.0 | EXIF metadata of drone images | BSD-3-Clause |
| Pandas | 2.3.3 | control point tables | BSD-3-Clause |
| Matplotlib | 3.10.7 | previews and plots | Matplotlib license (PSF-based) |
| PyYAML | 6.0.3 | configuration files | MIT |
| tqdm | 4.67.1 | progress output | MPL-2.0 AND MIT |
| IfcOpenShell | 0.9.0.post1 | IFC4 writing and reading | LGPL-3.0-or-later (package metadata) |
| ifctester | 0.9.0 | IDS check of the IFC export | LGPL-3.0-or-later (trove classifier in package metadata) |
| rasterio | 1.5.2 | raster handling and GeoTIFF export of the outdoor chain | BSD-3-Clause |
| trimesh | 5.2.1 | mesh handling for building and furniture geometry | MIT |
| Open3D | 0.20.0 | Poisson surface for roof forms, point cloud reading | MIT |
| NetworkX | 3.7 | graph algorithms for building footprints and labelling | BSD-3-Clause |
| lazrs | 0.9.0 | LAZ backend of laspy; listed in `requirements.txt` but not imported by SAMcloud code (SAMcloud reads only uncompressed LAS) | MIT |
| segno | 1.6.6 | QR codes for sharing | BSD (BSD License classifier; license file in its dist-info) |
| ReportLab | 5.1.1 | processing report PDF | BSD license (package metadata, Copyright ReportLab Inc.) |
| boto3 | 1.44.8 | upload to the user's Cloudflare R2 bucket (S3 API) when sharing | Apache-2.0 |
| claude-agent-sdk (optional) | 0.2.189 | AI assistant / automatic AI review with the Claude subscription (provider `claude_code`) | MIT (Copyright Anthropic, PBC; LICENSE in its dist-info). The wheel bundles the Claude Code CLI (`_bundled/claude.exe`), which is proprietary Anthropic software used under Anthropic's own terms, not under the MIT License; SAMcloud only starts it as an external program and does not redistribute it. Its dependency mcp (Model Context Protocol SDK, 2.3.0 in the verified `venv`) is MIT |
| pytest | 8.4.2 | tests only | MIT |

Packages that pip installs as dependencies and that SAMcloud also uses
directly: Pillow 13.0.0 (printable PDFs and images; MIT-CMU),
psutil 7.2.2 (memory and process checks; BSD-3-Clause),
huggingface_hub 1.32.0 (model download with the `hf` CLI; Apache-2.0), and
safetensors 0.8.0 (Apache-2.0). The versions are those installed in the
verified `venv`; pip may resolve other versions because they are not pinned. Ultralytics also pulls in timm 1.0.29 (Apache-2.0, package metadata) and the
Ultralytics fork of CLIP 1.0 (AGPL-3.0, the LICENSE file in its dist-info;
source <https://github.com/ultralytics/CLIP>).

### License compatibility

SAMcloud is licensed under AGPL-3.0. Ultralytics and ultralytics-thop are also
AGPL-3.0. plyfile is GPL-3.0-or-later; section 13 of both the GPL-3.0 and the
AGPL-3.0 allows such a combination. IfcOpenShell and ifctester are LGPL-3.0-or-later
and are installed unmodified from PyPI. The MIT, BSD, and Apache-2.0 components are
compatible with the AGPL-3.0. The default depth model is MoGe-2 (MIT);
Depth-Anything-V2 Small (Apache-2.0) is the other commercial choice. The
CC-BY-NC-4.0 weights of Depth-Anything-V2 Large and SiftGPU must stay out of
commercial use. The MoGe-2 package and weights are not part of
SAMcloud; `setup.bat` fetches them from their authors. SAM 3 and FlurSeg/DINOv3 allow commercial use under their own
licenses. The AGPL does not relicense these external components.

The 3D line mapping (`samcloud/lines3d`: matching, triangulation, refinement, merging and verification) is
SAMcloud's own code. It does not use LIMAP (which links the GPL-2.0 JLinkage library), GlueStick, SuperPoint,
SuperGlue, LineTR, L2D2, SOLD2, HAWP or the DeepLSD wireframe weights; with Depth-Anything-V2 Small it adds no
non-commercial component. LIMAP's BSD-3-Clause sources were only read for ideas; no code was copied.

The optional splat step (`samcloud/splat`) trains with SAMcloud's own code on gsplat 1.5.3 (`rasterization` only; Apache-2.0,
<https://github.com/nerfstudio-project/gsplat>; its binary contains GLM, MIT by
`third_party/glm/copying.txt` in the package). The user installs gsplat, PyTorch 2.4.1
(BSD-3-Clause) and their dependencies (MIT, BSD, Apache-2.0, PSF-2.0) into a separate environment with `setup_gsplat.bat`; none of it
is part of SAMcloud. The PyTorch package for Windows brings NVIDIA's CUDA and cuDNN libraries (NVIDIA CUDA Toolkit EULA, cuDNN
licence) and Intel's OpenMP runtime; SAMcloud does not redistribute them. As an alternative the user can install PERF-GS as
an external program. No code of it is included in SAMcloud. Its own NOTICE names parts under the Inria licence for research
and evaluation; splats made with it are for non-commercial use only. Whether a splat may be used commercially also depends
on the camera alignment and the depths (see `docs/splat.md`).

Cyclone 3DR is a trademark of Leica Geosystems. SAMcloud only writes
classification codes and layer names that Cyclone 3DR can read and is not
affiliated with Leica Geosystems.

As an additional disclaimer permitted by AGPL-3.0 section 7, the copyright
holder is not responsible and not liable for third-party components, their
licenses, their availability, or any breach of their terms by a user.

## Results

Point clouds, classifications, coordinates, and heights produced with SAMcloud
are not certified. They must be checked by the user before any use, in
particular for surveying, engineering, legal, or safety-relevant purposes.
