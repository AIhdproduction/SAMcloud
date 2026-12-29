# Sharing by link and QR code

SAMcloud can publish a read-only web view of your results so clients, planners, or colleagues can inspect a project on a phone or computer without installing SAMcloud or downloading raw files. You get a public link and a QR code that you can copy, save, extend, or delete.

## 1. What you can share

SAMcloud offers three share packages depending on what you want to show:

| Share type | Where to start | Available when | What is included |
|---|---|---|---|
| **Point cloud only** | **Dense cloud** -> **Share (QR)** | **Improve & filter** (or **Prepare point cloud & images** for laser scans) has finished | Classified 3D point cloud (RGB and classes), class legend, control point and AprilTag markers |
| **Whole project** | **Overview** -> **Share project** | Classified cloud, a clean DXF export, and an IFC model exist | Start page with level switcher, 2D **Plan (DXF)**, 3D **Point cloud** (with IFC overlay), 3D **IFC model**, all exported storeys/site, plus optional pixelated **Photos** and **Splat** |
| **Splat only** | **Gaussian splat** (or the splat switch on **Dense cloud** if a link already exists) -> **Share (QR)** | A current Gaussian splat exists and the splat option is on | Photo-realistic 3D **Gaussian splat** viewer without photos or training data |

Plans (DXF and IFC) are shared as part of **Share project** rather than on their own. Results from a laser scan (E57) can be shared as a **Point cloud only** share or as a **Whole project** share (including pixelated scan station photos if enabled; laser scans have no Gaussian splat).

On **Whole project** shares, you can also tick **Share photos (pixelated)** (on by default). SAMcloud selects up to 80 registered images spread across the site (360° panoramas first) and shows them in the point cloud and IFC views.

## 2. Setting up storage and credentials

Shared packages are uploaded to your own Cloudflare R2 bucket (`config/share.yaml`, `provider: cloudflare_r2`). SAMcloud stores the five Cloudflare values outside the repository in `%APPDATA%\SAMcloud\share_credentials.yaml` (Windows) or `~/.config/samcloud/share_credentials.yaml` (Linux/macOS) with owner-only permissions. They are never saved inside a project or written to logs.

If no account is stored yet, clicking any share button opens **Set up Cloudflare R2** automatically. You can also open it at any time under **Settings** -> **Sharing / Cloudflare** -> **Change account** (or **Delete account** to remove the stored credentials).

1. Click **Guide: Set up Cloudflare R2 for SAMcloud** in the setup dialog and follow the six steps:
   - Create a Cloudflare account and open **R2 Object Storage**.
   - Create a bucket (for example `samcloud-shares`, storage class **Standard**).
   - Under **Settings -> Public Access** in the bucket, enable the **Public Development URL (r2.dev)** and copy the URL.
   - Under **Manage R2 API Tokens**, create an Account API token with **Object Read & Write** permission restricted to that bucket (TTL **Forever**).
   - Under **Settings -> Object Lifecycle Rules** in the bucket, create and enable a rule (for example `samcloud-auto-delete`) to delete objects after **15 days**.
2. Enter the five values into SAMcloud: **Account ID** (32 characters from the R2 overview), **Access Key ID**, **Secret Access Key**, **Bucket name**, and **Public URL (r2.dev)** starting with `https://`.
3. Click **Test connection**. SAMcloud uploads and reads a small test object via the public URL and checks the 15-day deletion rule (if the token cannot read lifecycle rules, SAMcloud notes that it could not verify step 5).
4. Click **Save**.

For local testing without Cloudflare, `config/share.yaml` also supports `provider: local` (or environment variable `SAMCLOUD_SHARE_PROVIDER=local`), which writes the static site to `<project>/products/share/site` (or a configured folder) and can serve it over a local HTTP preview (`serve: true`).

## 3. Creating a share step by step

1. Open the project and click **Share (QR)** on **Dense cloud**, **Share project** on **Overview**, or **Share (QR)** in the Gaussian splat section.
2. In **Share project**, choose the optional parts:
   - **Share photos (pixelated)**: shows the estimated number of images (`{selected} of {total} images`) and additional size in MB.
   - **Share these splat files**: if the project has a current splat, tick which files to include (**Compact**, **Fine**, **Per room**). On a first share, **Compact** and **Fine** are preselected. Files larger than the storage limit (5 GiB per file on Cloudflare R2) are locked with a warning, and the remaining files can still be shared. A licence notice appears if any part of the splat forbids commercial use (see [splat.md](splat.md)).
   - In a **Share splat via QR code** dialog, at least one splat file must stay ticked.
3. Click **Create**.
4. The first time you share each type (or the first time you include photos or a splat), read the privacy confirmation and click **Continue**.
5. Wait while SAMcloud prepares the package, builds the octree/views, runs the privacy scan, uploads the files, and generates the QR code. You can stop the process at any time with **Cancel**.

## 4. What you get: link, QR code, updating, and deleting

Once the upload finishes, the share dialog shows the QR code, the link, the expiry date (**valid until**), the point/splat count, and the package size in MB. For project shares, it also lists the included views, levels, splat files, and how many photos were included or withheld.

- **Copy link**: copies the public URL to the clipboard.
- **Save PNG**: downloads the QR code as `samcloud-share-qr.png` (SAMcloud also saves `qr.png` and `qr.svg` under `products/share/`).
- **Open**: opens the shared page in a new browser tab.
- **Extend**: resets the 15-day lifetime on Cloudflare R2 without re-uploading (`expiry_days: 15` in `config/share.yaml`) and updates **valid until**.
- **Recreate**: builds a fresh share package after you have recomputed the point cloud, edited plans, or changed included photos/splat files, deletes the previous online package, and issues a new link and QR code. When recreating, the splat checkboxes start with what the existing link already held.
- **Delete link**: deletes the uploaded files from Cloudflare R2 and removes the link and QR code from the project.

If the source data for a share is later removed or the splat is switched off, the existing link stays visible and deletable in SAMcloud until it expires or you delete it. If you delete the entire project on **Projects**, SAMcloud removes its active share links first; if a link cannot be reached, SAMcloud asks whether to delete the project anyway while the link stays online until expiry.

## 5. Language switch and custom texts

Every shared page has a **DE | EN** switch in the top bar.

- The share opens in the language SAMcloud used when building the package and remembers the visitor's choice in the browser.
- Switching between German and English translates interface labels, point-cloud class names, IFC categories, and DXF plan texts (when building a project share, SAMcloud exports or relabels DXF drawings in both languages without changing the project's own files).
- **Your own texts**: your project name, storey names (except generic labels like `Site (outdoor)` and `Building (all storeys)`), and custom SAM3 class names you defined when creating the project stay as you wrote them in both languages. Room names and custom assistant elements that have both German and English names switch with the selected language when the clean plan cache is present.

## 6. What the visitor sees and can do

Visitors open the link directly in any modern browser over `http(s)://`—no account or SAMcloud installation is needed.

### Project overview and navigation bar

A **Whole project** share opens an overview page showing the project name, date, point count, level selector chips (if multiple storeys exist), and cards for **Plan (DXF)** (`2D`), **Point cloud** (`3D`), **IFC model** (`3D`), and **Photo 3D (splat)** (`3D`). A shared navigation bar at the top lets visitors switch between views while keeping the selected storey.

### Views and controls on computer and phone

| View | What the visitor sees and can do | Computer controls | Phone / touch controls |
|---|---|---|---|
| **Plan (DXF)** | 2D vector plan with **Fit**, **Layers** panel (**All** / **None** / individual layers), **Storey** selector, and a dynamic scale bar | Drag to pan, scroll wheel or double-click to zoom | 1-finger drag to pan, 2-finger pinch to zoom, double-tap to zoom |
| **Point cloud** | 3D Potree cloud with **RGB** / **Classes**, **Classes** legend (**All** / **None** / toggle classes), **Control points** markers (including AprilTag squares), **Point size** slider, **Reset view**, and **IFC** overlay (categories, opacity, model selector; hiding all cloud classes orbits around the IFC model) | Left-drag to rotate, right-drag to pan, scroll wheel to zoom, double-click to zoom to point | 1-finger orbit, 2-finger pinch-zoom and pan, double-tap to zoom. Uses a reduced mobile point budget (700k on iOS, 1M on other touch devices vs. 3M on desktop) and disables Eye-Dome Lighting (EDL) for stability |
| **IFC model** | 3D BIM model with **Fit**, **Categories** panel (**All** / **None** / toggle categories with counts), **Level** selector, and **Reset view** | Drag to orbit, right-drag to pan, scroll wheel to zoom | 1-finger rotate, 2-finger dolly and pan |
| **Photos** (in Point cloud and IFC) | **Photos** button in toolbar, camera cones/spheres in 3D, **Open nearest photo**, **Image ↔ model** blend slider, previous/next photo buttons, mini direction map, and ground arrows to step between 360° panoramas | Click a camera marker to fly in, drag to look around, arrow keys to turn, `+` / `-` to zoom, `PageUp` / `PageDown` to step, `Esc` to exit | Tap a marker, drag to look around, 2-finger pinch to zoom, tap ground arrows, or use **Motion sensor** on 360° photos |
| **Gaussian splat** | Photo-realistic 3D view with **Eye level**, **Free**, and **Like point cloud** modes, **Back to start**, **Fullscreen**, **Place** selector, and **Quality** switcher (when multiple splat files are shared) | Drag to look/orbit, `W A S D` or arrow keys to move, `E` / `Q` for up/down, `Shift` for faster, scroll wheel to walk/zoom | 1-finger look/orbit, 2-finger move/pinch-zoom, plus an on-screen movement pad. Phones always start with the smallest file (**Compact**) and ask before loading a larger file |

### Measuring

The shared web viewers are for inspection only and do not include an interactive measurement tool (only the 2D **Plan (DXF)** view shows a scale bar). Always perform measurements in SAMcloud's point cloud, DXF, or IFC views. The Gaussian splat viewer explicitly reminds visitors: *Visualisation, not survey data*.

## 7. Size hints and privacy

### Package size limits

- **Point cloud**: voxel-thinned per class to at most `max_points` (default `20,000,000` in `config/share.yaml`) while preserving class proportions.
- **Photos**: up to 80 images (perspective photos up to 2048 px on the long edge, 360° panoramas up to 4096 px wide, plus smaller preview thumbnails). The share dialog estimates the extra MB before you start.
- **DXF**: SAMcloud logs a warning if a level's DXF JSON exceeds 30 MB.
- **Splat / Cloudflare R2**: Cloudflare R2 accepts up to 5 GiB per individual file (`max_file_bytes`). Larger splat files (such as a very large **Fine** file) are locked in the dialog, and you can share **Compact** or **Per room** instead. On mobile devices, the splat viewer warns and asks for confirmation before downloading larger files.

### Privacy

- **Access**: links use an unguessable token and carry `noindex, nofollow` meta tags, and the pages offer no download buttons. However, anyone who has the link can open the page and access the hosted files. Do not share interiors or sites you are not permitted to publish.
- **Point cloud and plans**: only the thinned point cloud, class legend, control point/AprilTag names and coordinates, DXF JSON, IFC `.glb` with categories, and active assistant edit summaries (without your prompts or chat history) are included.
- **Photos**: when **Share photos (pixelated)** is on, SAMcloud pixelates people, screens, and licence plates before copying (AprilTag squares remain readable), strips all EXIF and GPS metadata, and renames images neutrally (`0001.jpg`). On SAM3 photo projects (and laser scans via their own privacy step), the **Pixelate photos** step after classification already caches the masks in `processing_cache/privacy_masks/` without changing the original photos, so sharing finds the masks ready. For projects processed before that step existed, projects run with **FlurSeg** (which skips it), or any photo whose mask is missing, the first share creates the missing masks for the selected photos. If a photo still cannot be pixelated (for example, due to insufficient free GPU memory), it is withheld (`{count} images left out`) and never uploaded unblurred. Because automatic detection can miss individual spots, review shared photos after publishing.
- **Splat**: a Gaussian splat is **not** pixelated (though people and pets are masked during training if present in the photos; see [splat.md](splat.md)). Training photos and timing logs are never uploaded.
- **Pre-upload check**: before any upload starts, `scan_package` blocks the share if it finds unpixelated or unlisted images, images containing metadata, `gps_ref` / `georeference.json` files, or absolute local file paths inside text files.

## 8. Problems and solutions

| Problem | Cause | Solution |
|---|---|---|
| **Share project** button is not shown | The classified cloud, clean DXF, or IFC model is missing | Finish **Improve & filter** (or scan import) and run **Compute everything** on **DXF/IFC** first |
| Connection test fails on `r2.dev` | Public Development URL is not enabled or URL is wrong | Open bucket **Settings -> Public Access**, enable `r2.dev`, and check the URL (starts with `https://`, no trailing path) |
| Connection test warns about lifecycle rule | Token cannot read lifecycle rules, or step 5 was skipped | Verify under bucket **Settings -> Object Lifecycle Rules** that a 15-day deletion rule is saved and enabled |
| **Previous link could not be deleted** when recreating | Network error or wrong/changed credentials | Fix the connection in **Settings -> Sharing / Cloudflare**, then retry |
| Photos are withheld from project share | Not enough free GPU memory for SAM3 privacy masks | Close other GPU-heavy tasks and click **Recreate** |
| **The splat is outdated** | Point cloud or photos changed after the splat was built | Open **Gaussian splat**, click **Compute again**, then **Recreate** the share |
| Shared point cloud shows "must be opened over http(s)" | Opened a local `file://` export directly in the browser | Browsers block `fetch` on `file://`. Use Cloudflare R2 or set `providers.local.serve: true` in `config/share.yaml` |
| Splat falls back to **Compact** on a phone | The **Fine** file exceeded browser/device graphics memory | Expected behaviour on phones; view **Fine** on a computer or share **Per room** for large interiors |
