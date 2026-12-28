// SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
/* Gaussian splat viewer: a static page without a server part. Address parameters:
   base   folder with splat_meta.json, relative to this page (default "."), same origin only
   lang   de | en     embed=1  without the header     file=fine|compact|rooms   the file to start with
   failed, view   set by the page itself when it starts again with the small file: the file that was too much, and where the visitor stood */
import * as THREE from "three";
import { SparkRenderer } from "@sparkjsdev/spark";
import { loadSplat } from "./centres.js";
import { createNavigation } from "./navigation.js";
import { createSight } from "./sight.js";

const $ = id => document.getElementById(id);
const parameters = new URLSearchParams(location.search);
const t = SAMLanguage.texts({
  de: {
    fine: "Fein", compact: "Kompakt", rooms: "Nach Räumen", areas: "Nach Bereichen", place: "Standort {number}", storey: "Etage {number}",
    prepare: "Ansicht wird vorbereitet …", loading: "Gaussian Splat wird geladen", megabytes: "{done} von {total} MB", unpack: "Wird aufbereitet …",
    failed: "Der Gaussian Splat konnte nicht geladen werden", noMeta: "Zu diesem Projekt wurde kein Gaussian Splat gefunden.",
    http: "Die Datei ist nicht erreichbar (HTTP {status}).", partial: "Die Übertragung wurde unterbrochen.", network: "Keine Verbindung zum Server.",
    damaged: "Die Datei ist beschädigt oder zu gross für dieses Gerät.", memory: "Der Speicher dieses Geräts reicht dafür nicht.",
    fileFailed: "«{name}» konnte nicht geladen werden", nowShown: "{reason} Gezeigt wird «{shown}».",
    ask: "«{name}» laden?", askSize: "Es werden {size} MB übertragen, am besten im WLAN. Reicht der Speicher dieses Geräts nicht, erscheint wieder die kleine Datei.",
    askOnly: "Es werden {size} MB übertragen, am besten im WLAN. Eine kleinere Datei wurde nicht geteilt.", graphics: "3D-Ansicht nicht möglich",
    webgl: "Dieser Browser oder diese Grafikkarte unterstützt WebGL 2 nicht. Nutze einen aktuellen Browser und schalte die Hardwarebeschleunigung ein.",
    lost: "Die Grafikkarte hat die Ansicht beendet, vermutlich weil der Speicher voll ist. Wähle die Datei «Kompakt», falls vorhanden, oder lade die Seite neu.",
    helpEye: "Ziehen: umsehen · W A S D, Pfeile, Mausrad: gehen · Umschalt: schneller",
    helpFree: "Ziehen: umsehen · W A S D, Pfeile, Mausrad: bewegen · E/Q: hoch/runter · Umschalt: schneller",
    helpCloud: "Links ziehen: drehen · Rechts ziehen: verschieben · Mausrad: zoomen · Doppelklick: hinfliegen",
  },
  en: {
    fine: "Fine", compact: "Compact", rooms: "By room", areas: "By area", place: "Place {number}", storey: "Storey {number}",
    prepare: "Preparing the view …", loading: "Loading the Gaussian splat", megabytes: "{done} of {total} MB", unpack: "Unpacking …",
    failed: "The Gaussian splat could not be loaded", noMeta: "No Gaussian splat was found for this project.",
    http: "The file is not available (HTTP {status}).", partial: "The transfer was interrupted.", network: "No connection to the server.",
    damaged: "The file is damaged or too large for this device.", memory: "This device does not have enough memory for it.",
    fileFailed: "“{name}” could not be loaded", nowShown: "{reason} “{shown}” is shown instead.",
    ask: "Load “{name}”?", askSize: "{size} MB will be transferred, preferably over Wi-Fi. If this device runs out of memory, the small file comes back.",
    askOnly: "{size} MB will be transferred, preferably over Wi-Fi. No smaller file was shared.", graphics: "3D view not possible",
    webgl: "This browser or graphics card does not support WebGL 2. Use a current browser and turn on hardware acceleration.",
    lost: "The graphics card ended the view, probably because its memory is full. Choose the “Compact” file if there is one, or reload the page.",
    helpEye: "Drag: look around · W A S D, arrows, wheel: walk · Shift: faster",
    helpFree: "Drag: look around · W A S D, arrows, wheel: move · E/Q: up/down · Shift: faster",
    helpCloud: "Left drag: rotate · Right drag: pan · Wheel: zoom · Double-click: fly there",
  },
});
const AGREED = "samcloud_splat_agreed";  // session storage: the file a page that starts itself again may load without asking
let agreed = null;  // read and forgotten first of all: a page that fails early must not leave a yes behind
try { agreed = sessionStorage.getItem(AGREED); sessionStorage.removeItem(AGREED); } catch (_error) { /* blocked */ }
const ORDER = ["fine", "rooms", "compact"];
const BLUR = 0.1;  // px²: the screen filter the splats were trained with (PERF-GS, mip_kernel_size_v1)
const DETAILS = { eye: "helpEye", free: "helpFree", cloud: "helpCloud" };

/* An error whose text follows the language switch. */
class ViewerError extends Error {
  constructor(key, values) { super(key); this.key = key; this.values = values; }
}

/* ---------- message in the middle of the page: always a text, never only black ---------- */
/* { title, text, values (or a function that gives them in the present language), fraction, error, retry, close, cancel, accept } */
let notice = { title: "prepare" };
function drawNotice() {
  $("notice").hidden = !notice;
  if (!notice) return;
  $("notice").classList.toggle("is-error", Boolean(notice.error));
  $("notice").setAttribute("role", notice.error ? "alert" : "status");
  const values = typeof notice.values === "function" ? notice.values() : notice.values;
  $("notice-title").textContent = t(notice.title, values);
  $("notice-text").textContent = notice.text ? t(notice.text, values) : "";
  $("notice-bar").hidden = notice.fraction === undefined;
  $("notice-bar").value = notice.fraction ?? 0;
  for (const answer of ["retry", "close", "cancel", "accept"]) $(answer).hidden = !notice[answer];
}
const show = next => { notice = next; drawNotice(); };

/* ---------- drawing ---------- */
function createStage(canvas) {
  const gl = canvas.getContext("webgl2", { alpha: true, antialias: false, premultipliedAlpha: true, powerPreference: "high-performance" });
  if (!gl) throw new ViewerError("webgl");
  const renderer = new THREE.WebGLRenderer({ canvas, context: gl, antialias: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(60, 1, 0.02, 2000);
  const spark = new SparkRenderer({ renderer, originDistance: 0.5 });
  scene.add(spark);
  // Gaps in Spark 0.1.8 when the eye moves during a sort: the finished sort puts the older collection of the same splats
  // back on screen, and a collection of a new file waiting for its sort is forgotten.
  const view = spark.defaultView, { updateDisplay, autoPoll } = view;
  view.updateDisplay = sorted => updateDisplay.call(view, { ...sorted,
    displayed: sorted.displayed || sorted.accumulator.mappingVersion === view.display?.accumulator.mappingVersion });
  view.autoPoll = ({ accumulator }) => {
    const shown = view.display?.accumulator;
    autoPoll.call(view, { accumulator: accumulator ?? (view.pending?.displayed ? undefined : view.pending?.accumulator) });
    // A third gap: a new collection around a new origin is taken over here without rebinding its textures, so the
    // old splats would be drawn with the new origin (a metre off, for one or more frames).
    if (view.display && view.display.accumulator !== shown) spark.prepareViewpoint(view);
  };
  // Most splats are nearly transparent: blending them in 8 bit rounds their colour away, so blend in half float.
  // Opacity is stored in 8 bit too: dividing by the remaining alpha restores the lost brightness.
  const target = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, depthBuffer: false });
  const screen = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.RawShaderMaterial({
    glslVersion: THREE.GLSL3, uniforms: { map: { value: target.texture } }, depthTest: false, depthWrite: false,
    vertexShader: "in vec3 position; out vec2 uvs; void main() { uvs = position.xy * 0.5 + 0.5; gl_Position = vec4(position.xy, 0.0, 1.0); }",
    fragmentShader: "precision highp float; uniform sampler2D map; in vec2 uvs; out vec4 color; void main() { color = texture(map, uvs); color /= max(color.a, 0.5); }",
  }));
  screen.frustumCulled = false;
  const size = new THREE.Vector2();
  let width = 0, height = 0;
  const resize = () => {
    if (canvas.clientWidth === width && canvas.clientHeight === height) return false;
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    if (!width || !height) return false;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.fov = camera.aspect < 1 ? 75 : 60;  // a phone held upright would see only a narrow strip
    camera.updateProjectionMatrix();
    renderer.getDrawingBufferSize(size);
    target.setSize(size.x, size.y);
    return true;
  };
  const draw = () => {
    // Spark collects all splats as 16-bit floats around this point: keep it at the eye, where the steps are finest.
    // Whole numbers, so that far splats do not tremble with every small move.
    spark.position.copy(camera.position).round();
    renderer.setRenderTarget(target);
    renderer.render(scene, camera);
    renderer.setRenderTarget(null);
    renderer.render(screen, camera);
  };
  /* Whether the picture shows the splats collected and sorted for this place: a slow device needs longer than the rest time. */
  const settled = () => {
    const { display, sorting, pending } = spark.viewpoint;
    if (!stage.mesh) return true;
    if (!display || sorting || pending || display.accumulator !== spark.active) return false;
    const now = camera.matrixWorld.elements, then = display.viewToWorld.elements;
    return Math.hypot(now[12] - then[12], now[13] - then[13], now[14] - then[14]) < 0.011 && now[8] * then[8] + now[9] * then[9] + now[10] * then[10] > 0.95;
  };
  /* Take the file off the stage and give its memory back. Spark keeps up to five collections, each as large as the largest file
     ever drawn: collect the empty scene until none of them holds the old size any more. */
  let clearing = null;
  const clear = () => (clearing = Promise.resolve(clearing).catch(() => {}).then(empty));  // one after the other
  const empty = async () => {
    if (!stage.mesh) return;
    scene.remove(stage.mesh);
    stage.mesh.dispose();
    stage.mesh = null;
    const least = 2048, large = collection => collection?.splats.maxSplats > least;  // splats: one row of a texture
    for (let n = 0; n < 100 && !stage.failed; n++) {
      spark.needsUpdate = true;
      draw();
      await new Promise(done => setTimeout(done, 20));
      for (const collection of spark.freeAccumulators.filter(large)) {
        collection.splats.dispose();
        collection.ensureGenerate(least);
      }
      if (!view.sorting && !view.pending && !large(spark.active) && !large(view.display?.accumulator)) break;
    }
    if (view.sorting) return;  // still in use
    view.orderingFreelist.items.length = 0;
    view.readback16 = new Uint16Array(0);
    view.constructor.dynos?.reader.dispose();  // the target the sorting reads from; made again on demand
  };
  const outOfMemory = () => {
    for (let n = 0, error; n < 20 && (error = gl.getError()) !== gl.NO_ERROR; n++) if (error === gl.OUT_OF_MEMORY) return true;
    return false;
  };
  const stage = { renderer, scene, camera, spark, resize, draw, settled, clear, outOfMemory, mesh: null, frames: 0 };
  return stage;
}

/* The surface under the cursor from a sample of the opaque splats, like Potree's point picking. */
function createPicker() {
  let points = new Float32Array(0);
  return {
    fill(mesh, bounds) {
      const count = mesh.packedSplats.numSplats, step = Math.max(1, Math.floor(count / 300000)), found = [];
      for (let i = 0; i < count; i += step) {
        const { center, opacity } = mesh.splat(i);
        if (opacity > 0.4 && (!bounds || bounds.containsPoint(center))) found.push(center.x, center.y, center.z);
      }
      points = new Float32Array(found);
    },
    pick({ origin, direction }, tolerance) {
      for (const angle of [tolerance, 3 * tolerance, 8 * tolerance]) {
        const hits = [], limit = Math.tan(angle) ** 2;
        for (let i = 0; i < points.length; i += 3) {
          const x = points[i] - origin.x, y = points[i + 1] - origin.y, z = points[i + 2] - origin.z;
          const depth = x * direction.x + y * direction.y + z * direction.z;
          if (depth > 0.1 && x * x + y * y + z * z - depth * depth < limit * depth * depth) hits.push(depth);
        }
        // the third closest: one or two loose splats in front of the surface do not count
        if (hits.length > 2) return origin.clone().addScaledVector(direction, hits.sort((a, b) => a - b)[2]);
      }
      return null;
    },
  };
}

/* ---------- data ---------- */
function readMeta(meta) {
  const vector = value => (Array.isArray(value) && value.length === 3 && value.every(Number.isFinite) ? new THREE.Vector3(...value) : null);
  const files = Object.fromEntries(ORDER.filter(key => meta?.files?.[key]?.path).map(key => [key, meta.files[key]]));
  const starts = (meta?.start_views ?? []).map(item => {
    const position = vector(item.position), target = vector(item.look_at);
    if (!position || !target) return null;
    const ahead = target.sub(position);
    return { position, yaw: Math.atan2(-ahead.x, ahead.y), pitch: Math.atan2(ahead.z, Math.hypot(ahead.x, ahead.y)), item };
  }).filter(Boolean);
  if (!Object.keys(files).length || !starts.length) throw new ViewerError("noMeta");
  const low = vector(meta.bounds?.min), high = vector(meta.bounds?.max);
  return {
    files, starts, outdoor: meta.environment === "outdoor", defaultFile: files[meta.default_file] ? meta.default_file : Object.keys(files)[0],
    bounds: low && high ? new THREE.Box3(low, high) : null, eye: Number(meta.eye_height_m) || 1.6,
    unit: Number(meta.units_per_metre) || 1, aerial: Boolean(meta.aerial),
    ground: (meta.ground ?? []).filter(row => Array.isArray(row) && row.length === 4 && row.every(Number.isFinite)),
    floors: (meta.floors ?? []).filter(floor => Number.isFinite(floor.z)),
  };
}

async function request(url, options) {
  let response;
  try { response = await fetch(url, options); } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ViewerError("network");
  }
  if (!response.ok) throw new ViewerError(response.status === 404 && url.pathname.endsWith("splat_meta.json") ? "noMeta" : "http", { status: response.status });
  return response;
}

async function download(url, expected, signal, progress) {
  const response = await request(url, { signal });
  // The size of the metadata: a host that compresses the transfer reports another length.
  const total = expected || Number(response.headers.get("Content-Length"));
  if (!total) return new Uint8Array(await response.arrayBuffer());
  const bytes = new Uint8Array(total), reader = response.body.getReader();
  let filled = 0;
  for (;;) {
    let part;
    try { part = await reader.read(); } catch (error) {
      if (error.name === "AbortError") throw error;
      throw new ViewerError("partial");
    }
    if (part.done) break;
    if (filled + part.value.length > total) throw new ViewerError("damaged");
    bytes.set(part.value, filled);
    filled += part.value.length;
    progress(filled, total);
  }
  if (filled !== total) throw new ViewerError("partial");
  return bytes;
}

/* ---------- page ---------- */
async function main() {
  if (parameters.get("embed") === "1") document.body.classList.add("is-embedded");
  SAMLanguage.bind(drawNotice);
  $("retry").addEventListener("click", () => location.reload());
  const base = new URL(`${(parameters.get("base") || ".").replace(/\/*$/, "")}/`, location.href);
  if (base.origin !== location.origin) throw new ViewerError("noMeta");  // never data of a foreign site
  const canvas = $("view");
  const stage = createStage(canvas);
  let raw;
  try { raw = await (await request(new URL("splat_meta.json", base), { cache: "no-cache" })).json(); } catch (error) {
    throw error instanceof ViewerError ? error : new ViewerError("noMeta");
  }
  const meta = readMeta(raw);
  const picker = createPicker();
  const extent = meta.bounds ? Math.hypot(meta.bounds.max.x - meta.bounds.min.x, meta.bounds.max.y - meta.bounds.min.y) : 0;
  const walkSpeed = 1.4 * meta.unit;  // 1.4 m/s; free flight over a large site is faster, or it takes minutes to cross
  const scene = { ...meta, floors: meta.floors.map(floor => floor.z), speed: walkSpeed };
  const navigation = createNavigation(canvas, stage.camera, scene, picker.pick);

  const touch = matchMedia("(pointer: coarse)").matches;
  // A phone has neither the memory nor the connection for the large file.
  const phone = touch && Math.min(window.screen.width, window.screen.height) < 900, small = phone || (navigator.deviceMemory || 8) <= 4;
  // file: chosen in the list; loading: on its way; shown: on the screen (null while there is none)
  const state = { file: null, loading: null, shown: null, place: 0 };
  // The file for phones and the one to come back to.
  const smallest = meta.files.compact ? "compact" : Object.keys(meta.files).reduce((best, name) => ((meta.files[name].bytes || 0) < (meta.files[best].bytes || 0) ? name : best));

  const setMode = mode => {
    scene.speed = mode === "free" && meta.outdoor ? walkSpeed * Math.max(1, Math.min(10, extent / meta.unit / 30)) : walkSpeed;
    const landed = navigation.setMode(mode);
    if (landed) $("place").value = String(state.place = meta.starts.indexOf(landed));
    drawControls();
  };
  function drawControls() {
    for (const button of document.querySelectorAll("[data-mode]")) button.setAttribute("aria-pressed", String(button.dataset.mode === navigation.mode));
    for (const button of document.querySelectorAll('[data-key="KeyE"], [data-key="KeyQ"]')) button.hidden = navigation.mode === "eye";
    $("help").textContent = t(DETAILS[navigation.mode]);
  }
  function goTo(index) {
    setMode(meta.aerial ? "free" : "eye");  // photographed from the air: the view stays up there
    navigation.goTo(meta.starts[index]);
    state.place = index;
    $("place").value = String(index);
  }

  const languageCode = () => SAMLanguage.current;
  const fileName = name => t(name === "rooms" && meta.outdoor ? "areas" : name);
  const fileSize = name => SAMLanguage.number(Math.round((meta.files[name].bytes || 0) / 1e6));
  function drawSelectors() {
    const place = $("place"), chosen = String(state.place);
    place.replaceChildren();
    const storeys = [...meta.floors].sort((a, b) => a.z - b.z);
    const groups = new Map();
    meta.starts.forEach((start, index) => {
      const option = new Option(start.item[`label_${languageCode()}`] || t("place", { number: index + 1 }), String(index));
      if (storeys.length < 2) { place.append(option); return; }
      const height = start.position.z - meta.eye;
      const storey = storeys.reduce((best, floor) => (Math.abs(floor.z - height) < Math.abs(best.z - height) ? floor : best));
      if (!groups.has(storey)) {
        const group = document.createElement("optgroup");
        group.label = storey[`label_${languageCode()}`] || t("storey", { number: storeys.indexOf(storey) + 1 });
        groups.set(storey, group);
      }
      groups.get(storey).append(option);
    });
    for (const storey of storeys) if (groups.has(storey)) place.append(groups.get(storey));
    place.value = chosen;
    place.hidden = meta.starts.length < 2;

    const file = $("file"), names = Object.keys(meta.files);
    file.replaceChildren(...names.map(name => new Option(fileName(name) + (meta.files[name].bytes >= 5e5 ? ` · ${fileSize(name)} MB` : ""), name)));
    file.value = state.file;
    file.hidden = names.length < 2;
  }

  let loading = null;
  const mark = name => { state.file = name; $("file").value = name; };
  const failedNotice = (name, error) => ({ title: "fileFailed", text: "nowShown", error: true, close: true,
    values: () => ({ name: fileName(name), shown: fileName(state.shown), reason: t(reasonOf(error), error.values) }) });

  /* The list and the start: on a phone everything but the small file waits for a yes that knows the size. */
  const free = name => !phone || name === "compact";
  function choose(name) {
    loading?.abort();
    state.loading = null;
    if (name === state.shown && !stage.failed) { mark(name); show(null); return; }
    if (free(name)) { open(name); return; }
    mark(name);
    const alone = Object.keys(meta.files).every(key => (meta.files[key].bytes || 0) >= (meta.files[name].bytes || 0));
    show({ title: "ask", text: alone ? "askOnly" : "askSize", values: () => ({ name: fileName(name), size: fileSize(name) }),
      accept: true, cancel: stage.failed || Boolean(state.shown) || name !== smallest });
  }
  const open = name => (stage.failed ? restart(name) : loadFile(name));
  /* A new page at the same place, after the graphics card gave up. The yes to the file goes with it, for this one start:
     an address or a page loaded again asks anew. */
  function restart(name, failed = "") {
    try { sessionStorage.setItem(AGREED, name); } catch (_error) { /* blocked: the new page asks once more */ }
    const { position, yaw, pitch } = navigation.view, address = new URL(location.href);
    const next = { lang: SAMLanguage.current, file: name, failed, view: [...position.toArray(), yaw, pitch, navigation.mode].join(",") };
    for (const [key, value] of Object.entries(next)) address.searchParams.set(key, value);
    location.replace(address);
  }
  $("accept").addEventListener("click", () => open(state.file));
  let lostFile = null;
  const lost = () => { mark(lostFile); show({ title: "graphics", text: "lost", error: true, retry: true }); };
  $("cancel").addEventListener("click", () => (stage.failed ? lost() : choose(state.shown ?? smallest)));
  $("close").addEventListener("click", () => show(null));

  /* The file on the screen stays until the new one has arrived: a broken connection costs nothing. Then it makes room first,
     because two files do not fit into the memory of a phone. `before`: the notice about a file that failed before this one. */
  async function loadFile(name, before = null) {
    loading?.abort();
    const { signal } = loading = new AbortController();
    const entry = meta.files[name];
    mark(name);
    state.loading = name;
    const progress = (done, total) => show({ title: "loading", text: "megabytes", fraction: done / total, cancel: Boolean(state.shown),
      values: () => ({ done: SAMLanguage.number(Math.round(done / 1e6)), total: SAMLanguage.number(Math.round(total / 1e6)) }) });
    try {
      progress(0, entry.bytes || 1);
      const fileBytes = await download(new URL(entry.path, base), entry.bytes, signal, progress);
      show({ title: "loading", text: "unpack" });
      state.shown = null;
      await stage.clear();
      if (signal.aborted) return;
      stage.outOfMemory();  // forget older errors
      // The trainer writes its screen filter (Mip-Splatting) into the header of a PLY.
      const blur = new TextDecoder("latin1").decode(fileBytes.subarray(0, 4096)).match(/mip_kernel_size_v1 ([\d.]+)/);
      let mesh;
      try {
        mesh = await loadSplat(fileBytes, entry.path, meta.unit, signal);
      } catch (error) {
        console.error(error);
        throw new ViewerError(noMemory(error) ? "memory" : "damaged");
      }
      if (signal.aborted) { mesh?.dispose(); return; }
      stage.spark.blurAmount = blur ? Number(blur[1]) : BLUR;
      picker.fill(mesh, meta.bounds);
      // Photographed from the air: all ground in the open is seen, and the captures are far above the eye.
      scene.sight = meta.ground.length && !meta.aerial ? createSight(mesh, meta.ground, meta.bounds, meta.unit) : null;
      stage.mesh = mesh;
      stage.scene.add(mesh);
      stage.spark.geometry.instanceCount = 0;
      while (!signal.aborted && !stage.failed && !stage.spark.geometry.instanceCount) {  // the first sorting
        wake();
        await new Promise(done => setTimeout(done, 50));
      }
      if (signal.aborted || stage.failed) return;
      if (stage.outOfMemory()) throw new ViewerError("memory");
      wake();
      state.loading = null;
      state.shown = name;
      show(before);
      document.body.dataset.ready = name;
    } catch (error) {
      if (signal.aborted) return;
      state.loading = null;
      if (state.shown) {
        console.error(error);
        mark(state.shown);
        show(failedNotice(name, error));
      } else if (name !== smallest && free(smallest)) {
        console.error(error);
        await loadFile(smallest, failedNotice(name, error));
      } else fail(error);
    }
  }

  /* Draw while something moves and a little longer, until the sorting has caught up; then rest and save battery. */
  let awakeUntil = 0, last = performance.now();
  function wake() { awakeUntil = performance.now() + 2500; }
  const frame = now => {
    requestAnimationFrame(frame);
    const moved = navigation.update(Math.max(0, now - last) / 1000);
    last = now;
    if (stage.resize() || moved) wake();
    if (!stage.settled()) awakeUntil = Math.max(awakeUntil, now + 200);  // and then the settled picture itself
    if (now > awakeUntil || stage.failed) return;
    stage.draw();
    stage.frames += 1;
  };

  canvas.addEventListener("webglcontextlost", event => {
    event.preventDefault();
    stage.failed = true;
    loading?.abort();
    const heavy = [state.shown, state.loading].find(name => name && name !== smallest);  // not a file somebody was only asked about
    if (heavy && free(smallest)) { restart(smallest, heavy); return; }
    lostFile = state.shown ?? heavy ?? smallest;
    state.loading = null;
    lost();
  });
  document.addEventListener("visibilitychange", wake);

  $("toolbar").addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button) return;
    if (button.id === "full") {
      if (document.fullscreenElement) document.exitFullscreen();
      else document.documentElement.requestFullscreen();
    } else if (button.id === "start") goTo(0);
    else setMode(button.dataset.mode);
  });
  // A list opened with the mouse gives the keys back to the view; somebody using the keyboard keeps the place.
  for (const list of [$("place"), $("file")]) {
    let byPointer = false;
    list.addEventListener("pointerdown", () => { byPointer = true; });
    list.addEventListener("keydown", () => { byPointer = false; });
    list.addEventListener("change", () => { if (byPointer) list.blur(); });
  }
  $("place").addEventListener("change", event => goTo(Number(event.target.value)));
  $("file").addEventListener("change", event => choose(event.target.value));

  /* On-screen movement: hold a button like a key. */
  $("pad").hidden = !touch && navigator.maxTouchPoints < 1;
  for (const button of $("pad").querySelectorAll("button")) {
    const hold = event => {
      if (event.type === "keydown" && !["Enter", " "].includes(event.key)) return;
      event.preventDefault();
      button.classList.add("is-held");
      navigation.press(button.dataset.key);
    };
    const release = () => { button.classList.remove("is-held"); navigation.release(button.dataset.key); };
    button.addEventListener("pointerdown", event => { button.setPointerCapture(event.pointerId); hold(event); });
    button.addEventListener("keydown", hold);
    for (const name of ["pointerup", "pointercancel", "lostpointercapture", "keyup", "blur"]) button.addEventListener(name, release);
    button.addEventListener("contextmenu", event => event.preventDefault());
  }

  $("full").hidden = !document.fullscreenEnabled;  // not on an iPhone
  goTo(0);
  const returned = (parameters.get("view") || "").split(","), numbers = returned.slice(0, 5).map(Number);
  if (returned.length === 6 && returned.slice(0, 5).every(Boolean) && numbers.every(Number.isFinite) && DETAILS[returned[5]]) {
    setMode(returned[5]);
    navigation.goTo({ position: new THREE.Vector3(...numbers), yaw: numbers[3], pitch: numbers[4] });
  }
  const wanted = parameters.get("file"), failed = parameters.get("failed");
  state.file = meta.files[wanted] ? wanted : small ? smallest : meta.defaultFile;
  SAMLanguage.bind(() => { drawControls(); drawSelectors(); });
  $("toolbar").hidden = false;
  requestAnimationFrame(frame);
  window.splatPage = { stage, navigation, meta, state, picker };  // for the browser tests
  if (meta.files[wanted] && (free(wanted) || agreed === wanted)) await loadFile(state.file, meta.files[failed] && failed !== wanted ? failedNotice(failed, new ViewerError("memory")) : null);
  else choose(state.file);
}

const noMemory = error => error instanceof RangeError || /memory|allocat/i.test(error?.message);
const reasonOf = error => (error instanceof ViewerError ? error.key : noMemory(error) ? "memory" : "damaged");
function fail(error) {
  console.error(error);
  const reason = reasonOf(error);
  show({ title: reason === "webgl" ? "graphics" : "failed", text: reason, values: error?.values, error: true, retry: true });
}

window.splatFailed = null;  // the module runs: from here on it reports its own errors
main().catch(fail);
