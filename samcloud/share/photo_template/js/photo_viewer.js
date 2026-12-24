// SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
/* SAMcloud project share: photo positions in the 3D views and the photo laid over the model.
   Everything is drawn on an own canvas above the model canvas, in the frame of the shared point cloud (data/photos.json).
   In an open photo the model camera takes exactly the pose of the photo camera, so both pictures coincide; the slider only
   changes the opacity of the upper canvas. */
import * as THREE from "../lib/three/three.module.js";

const t = SAMLanguage.texts({
  de: {
    photos: "Fotos", nearest: "Nächstes Foto öffnen", view: "Foto {name} von {count}. Pfeiltasten: umsehen, Plus und Minus: zoomen",
    blend: "Bild ↔ Modell", model: "Modell", image: "Bild", back: "Zurück zum Modell", previous: "Vorheriges Foto", next: "Nächstes Foto",
    label: "{kind} {name} / {count}", go: "Zu Aufnahme {name}, {distance} m", map: "Standort und Blickrichtung", sensor: "Lagesensor",
    failed: "Das Foto konnte nicht geladen werden.", sensorDenied: "Kein Zugriff auf den Lagesensor.",
    panorama: "360°-Foto", camera: "Foto", phone: "Handyfoto", drone: "Drohnenfoto", tls: "Scan-Station", slam: "SLAM-Station",
  },
  en: {
    photos: "Photos", nearest: "Open nearest photo", view: "Photo {name} of {count}. Arrow keys: look around, plus and minus: zoom",
    blend: "Image ↔ model", model: "Model", image: "Image", back: "Back to model", previous: "Previous photo", next: "Next photo",
    label: "{kind} {name} / {count}", go: "Go to photo {name}, {distance} m", map: "Position and viewing direction", sensor: "Motion sensor",
    failed: "The photo could not be loaded.", sensorDenied: "No access to the motion sensor.",
    panorama: "360° photo", camera: "Photo", phone: "Phone photo", drone: "Drone photo", tls: "Scan station", slam: "SLAM station",
  },
});
const DATA = new URL("../data/", import.meta.url);
const ACCENT = 0x26b7ef;
const MARKER_PX = 9;
const PICK_PX = 24;
const FLIP = new THREE.Quaternion(1, 0, 0, 0); // camera axes of the list (y down, z forward) <-> three.js (y up, z backward)
const X = new THREE.Vector3(1, 0, 0);
const Y = new THREE.Vector3(0, 1, 0);
const Z = new THREE.Vector3(0, 0, 1);
const radians = THREE.MathUtils.degToRad;
const clamp = THREE.MathUtils.clamp;

/* ---- the two model viewers behind one small interface; every pose is in the frame of the point cloud ---- */

function pointCloudHost() {
  const viewer = window.samcloudShareViewer;
  if (!viewer) return null;
  const camera = viewer.scene.cameraP;
  return {
    stage: document.querySelector(".share-stage"), toolbar: document.getElementById("toolbar"), levels: null,
    aligned: () => true,
    read() {
      return { position: new THREE.Vector3().copy(camera.position), quaternion: new THREE.Quaternion().fromArray(camera.quaternion.toArray()), fov: camera.fov };
    },
    begin() {
      this.fov = viewer.getFOV();
      // Potree writes yaw and pitch into the camera every frame; a photo can also be tilted, so the full pose is set last
      camera.updateMatrix = function () {
        if (this.photoPose) {
          this.position.copy(this.photoPose.position);
          this.quaternion.fromArray(this.photoPose.quaternion.toArray());
        }
        Object.getPrototypeOf(this).updateMatrix.call(this);
      };
    },
    pose(pose) {
      camera.photoPose = pose;
      viewer.setFOV(pose.fov);
    },
    end(pose, forward) {
      delete camera.photoPose;
      delete camera.updateMatrix;
      camera.rotation.y = 0;
      viewer.setFOV(this.fov);
      const view = viewer.scene.view;
      view.position.set(pose.position.x, pose.position.y, pose.position.z);
      view.yaw = Math.atan2(forward.y, forward.x) - Math.PI / 2;
      view.pitch = Math.asin(clamp(forward.z, -1, 1));
      view.radius = Math.min(view.radius, 20);
    },
  };
}

function ifcHost(levels) {
  const share = window.samcloudIfcShare;
  if (!share || !share.state.controls) return null;
  const state = share.state;
  const cloudToWorld = () => {
    const model = state.modelRoot.children[0];
    const matrix = state.currentLevel && levels[state.currentLevel.key];
    if (!model || !matrix) return null;
    model.updateWorldMatrix(true, false);
    return model.matrixWorld.clone().multiply(new THREE.Matrix4().set(...matrix).invert());
  };
  const worldPose = pose => {
    const matrix = cloudToWorld();
    if (!matrix) return false;
    matrix.multiply(new THREE.Matrix4().compose(pose.position, pose.quaternion, new THREE.Vector3(1, 1, 1)));
    matrix.decompose(state.camera.position, state.camera.quaternion, new THREE.Vector3());
    return true;
  };
  return {
    stage: document.getElementById("ifc-stage"), toolbar: document.getElementById("ifc-toolbar"), levels: document.getElementById("level-select"),
    aligned: () => Boolean(cloudToWorld()),
    read() {
      const matrix = cloudToWorld().invert().multiply(state.camera.matrixWorld);
      const pose = { position: new THREE.Vector3(), quaternion: new THREE.Quaternion(), fov: state.camera.fov };
      matrix.decompose(pose.position, pose.quaternion, new THREE.Vector3());
      return pose;
    },
    begin() {
      this.saved = { fov: state.camera.fov, near: state.camera.near };
      state.controls.enabled = false;
      state.controls.update = () => false; // otherwise the orbit target turns the camera back
    },
    pose(pose) {
      if (!worldPose(pose)) return;
      state.camera.fov = pose.fov;
      state.camera.near = 0.05;
      state.camera.updateProjectionMatrix();
      share.requestDraw();
    },
    end(pose, forward) {
      worldPose(pose);
      delete state.controls.update;
      state.controls.enabled = true;
      Object.assign(state.camera, this.saved);
      state.camera.updateProjectionMatrix();
      const direction = forward.clone().transformDirection(cloudToWorld() || new THREE.Matrix4());
      const depth = Math.max(1, -state.camera.position.dot(direction)); // the model centre is the origin
      state.controls.target.copy(state.camera.position).addScaledVector(direction, depth);
      state.controls.update();
      share.requestDraw();
    },
  };
}

/* ---- geometry in the camera axes of the list ---- */

function photoGeometry(camera) {
  const spherical = camera.projection === "spherical";
  const [columns, rows] = spherical ? [256, 128] : [1, 1];
  const [halfX, halfY] = camera.fov.map(value => Math.tan(radians(value / 2)));
  const positions = [];
  const uvs = [];
  const indices = [];
  for (let row = 0; row <= rows; row += 1) {
    for (let column = 0; column <= columns; column += 1) {
      const u = column / columns;
      const v = row / rows;
      const longitude = (u - 0.5) * 2 * Math.PI;
      const latitude = (0.5 - v) * Math.PI;
      if (spherical) positions.push(Math.cos(latitude) * Math.sin(longitude), -Math.sin(latitude), Math.cos(latitude) * Math.cos(longitude));
      else positions.push((2 * u - 1) * halfX, (2 * v - 1) * halfY, 1);
      uvs.push(u, 1 - v);
      if (row < rows && column < columns) {
        const first = row * (columns + 1) + column;
        indices.push(first, first + columns + 1, first + 1, first + 1, first + columns + 1, first + columns + 2);
      }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setIndex(indices);
  return geometry;
}

const markerMaterials = {
  face: new THREE.MeshBasicMaterial({ color: ACCENT, transparent: true, opacity: 0.55, depthTest: false, side: THREE.DoubleSide }),
  ball: new THREE.MeshBasicMaterial({ color: ACCENT, transparent: true, opacity: 0.85, depthTest: false }),
  line: new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, depthTest: false }),
};
const ballGeometry = new THREE.SphereGeometry(1, 20, 14);
const ringGeometry = new THREE.BufferGeometry().setFromPoints(Array.from({ length: 33 }, (_v, i) => new THREE.Vector3(Math.cos(i * Math.PI / 16), Math.sin(i * Math.PI / 16), 0)));

function markerObject(camera) {
  const group = new THREE.Group();
  if (camera.projection === "spherical") {
    group.add(new THREE.Mesh(ballGeometry, markerMaterials.ball), new THREE.Line(ringGeometry, markerMaterials.line));
  } else {
    // viewing cone: tip at the camera centre, base towards the scene in the proportions of the photo
    const [x, y] = camera.fov.map(value => Math.min(Math.tan(radians(value / 2)) * 1.6, 2));
    const corner = [[-x, -y, 1.6], [x, -y, 1.6], [x, y, 1.6], [-x, y, 1.6]].map(values => new THREE.Vector3(...values));
    const tip = new THREE.Vector3();
    const sides = corner.flatMap((point, index) => [tip, point, corner[(index + 1) % 4]]);
    group.add(new THREE.Mesh(new THREE.BufferGeometry().setFromPoints(sides), markerMaterials.face),
      new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(corner.flatMap((point, index) => [tip, point, point, corner[(index + 1) % 4]])), markerMaterials.line));
    group.quaternion.fromArray(camera.rotation);
  }
  group.position.fromArray(camera.position);
  return group;
}

/* ---- viewer ---- */

function install(host, cameras) {
  const element = (tag, className, properties = {}) => Object.assign(document.createElement(tag), { className, ...properties });
  const button = (className, key, symbol) => {
    const node = element("button", className, { type: "button", textContent: symbol || "" });
    SAMLanguage.bind(() => {
      if (symbol) { node.setAttribute("aria-label", t(key)); node.title = t(key); } else node.textContent = t(key);
    });
    return node;
  };

  const layer = element("div", "photo-layer", { hidden: true });
  const view = element("div", "photo-view");
  view.setAttribute("role", "application");
  const hotspots = element("div", "photo-hotspots");
  const panel = element("div", "photo-panel");
  const map = element("canvas", "photo-map");
  map.setAttribute("role", "img");
  const back = button("photo-back", "back");
  const previous = button("photo-step", "previous", "‹");
  const next = button("photo-step", "next", "›");
  const label = element("span", "photo-label");
  label.setAttribute("role", "status");
  const slider = element("input", "", { type: "range", min: "0", max: "100", step: "1", value: "100" });
  const blend = element("label", "photo-blend");
  const [model, image] = [element("span", ""), element("span", "")];
  blend.append(model, slider, image);
  SAMLanguage.bind(() => {
    map.setAttribute("aria-label", t("map"));
    slider.setAttribute("aria-label", t("blend"));
    model.textContent = t("model");
    image.textContent = t("image");
  });
  const sensor = button("photo-sensor", "sensor");
  sensor.hidden = true;
  const steps = element("div", "photo-steps");
  steps.append(previous, label, next, sensor);
  panel.append(steps, blend);
  layer.append(view, hotspots, map, back, panel);
  host.stage.append(layer);

  const toggle = button("", "photos");
  toggle.id = "photos-button";
  toggle.setAttribute("aria-pressed", "false");
  const nearest = button("", "nearest");
  nearest.id = "photos-nearest";
  nearest.hidden = true;
  host.toolbar.append(toggle, nearest);

  const scene = new THREE.Scene();
  const eye = new THREE.PerspectiveCamera(60, 1, 0.01, 1e5);
  const markers = new THREE.Group();
  for (const camera of cameras) markers.add(markerObject(camera));
  scene.add(markers);
  const positions = cameras.map(camera => new THREE.Vector3().fromArray(camera.position));
  const loader = new THREE.TextureLoader();
  let renderer = null;

  const state = { on: false, open: false, index: -1, token: 0, blend: 1, fade: 1, pose: null, look: null, flight: null, meshes: [], neighbours: [], drawn: "", orientation: null, notice: null };
  const reduced = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const spherical = index => cameras[index].projection === "spherical";
  const aspect = () => Math.max(1, layer.clientWidth) / Math.max(1, layer.clientHeight);

  /* pose of the open photo: turning and zooming around the camera centre keeps photo and model congruent */
  function lookQuaternion(index, look) {
    const turn = angle => new THREE.Quaternion().setFromAxisAngle(angle[0], angle[1]);
    if (spherical(index)) return turn([Z, look.yaw]).multiply(turn([X, Math.PI / 2 + look.pitch]));
    return new THREE.Quaternion().fromArray(cameras[index].rotation).multiply(FLIP).multiply(turn([Y, look.yaw])).multiply(turn([X, look.pitch]));
  }
  function lookFov(index, look) {
    const [halfX, halfY] = cameras[index].fov.map(value => Math.tan(radians(value / 2)));
    const whole = spherical(index) ? Math.tan(radians(37.5)) : Math.max(halfY, halfX / aspect());
    return THREE.MathUtils.radToDeg(2 * Math.atan(whole / look.zoom));
  }
  const targetPose = (index, look) => ({ position: positions[index].clone(), quaternion: lookQuaternion(index, look), fov: lookFov(index, look) });
  const forwardOf = quaternion => new THREE.Vector3(0, 0, -1).applyQuaternion(quaternion);
  /* like forwardOf, but with a defined heading when the camera looks straight up or down */
  function heading(quaternion) {
    const forward = forwardOf(quaternion);
    if (Math.hypot(forward.x, forward.y) > 0.02) return forward;
    return forward.addScaledVector(new THREE.Vector3(0, 1, 0).applyQuaternion(quaternion), 0.02 * (forward.z < 0 ? 1 : -1)).normalize();
  }
  function startLook(index) {
    if (!spherical(index)) return { yaw: 0, pitch: 0, zoom: 1 };
    const kept = state.look && state.index >= 0 && spherical(state.index) ? state.look : null;
    if (kept) return { ...kept };
    const forward = heading((state.pose || host.read()).quaternion);
    return { yaw: Math.atan2(forward.y, forward.x) - Math.PI / 2, pitch: 0, zoom: 1 };
  }
  function limit(index, look) {
    const whole = lookFov(index, { zoom: 1 });
    look.zoom = clamp(look.zoom, spherical(index) ? 0.6 : 1, spherical(index) ? 5 : 10);
    if (spherical(index)) { look.pitch = clamp(look.pitch, -1.55, 1.55); return; }
    // the middle of the window stays inside the photo
    const hidden = 1 - Math.tan(radians(lookFov(index, look) / 2)) / Math.tan(radians(whole / 2));
    const [halfX, halfY] = cameras[index].fov.map(value => radians(value / 2) * hidden);
    look.yaw = clamp(look.yaw, -halfX, halfX);
    look.pitch = clamp(look.pitch, -halfY, halfY);
  }

  /* photos */
  async function texture(path) {
    const result = await loader.loadAsync(new URL(path, DATA).href);
    result.colorSpace = THREE.SRGBColorSpace;
    result.anisotropy = 4;
    return result;
  }
  function dropMesh(mesh) {
    scene.remove(mesh);
    mesh.geometry.dispose();
    mesh.material.map.dispose();
    mesh.material.dispose();
  }
  async function open(index) {
    if (!cameras[index] || !host.aligned()) return;
    const token = ++state.token;
    const entering = !state.open;
    if (entering) {
      state.pose = host.read();
      state.open = true;
      state.fade = 0;
      host.begin();
      host.stage.classList.add("photo-open");
      layer.classList.add("is-open");
      markers.visible = false;
      back.focus();
    }
    layer.setAttribute("aria-busy", "true");
    let map_ = null;
    try {
      map_ = await texture(cameras[index].preview);
    } catch (_error) {
      if (token !== state.token) return;
      layer.removeAttribute("aria-busy");
      state.notice = "failed";
      describe();
      return;
    }
    if (token !== state.token || !state.open) { map_.dispose(); return; }
    const mesh = new THREE.Mesh(photoGeometry(cameras[index]), new THREE.MeshBasicMaterial({ map: map_, side: THREE.DoubleSide, transparent: true, opacity: 0, depthTest: false, depthWrite: false }));
    mesh.quaternion.fromArray(cameras[index].rotation);
    mesh.renderOrder = state.token;
    mesh.frustumCulled = false;
    scene.add(mesh);
    state.meshes.push(mesh);
    const look = startLook(index);
    if (state.orientation) state.orientation.offset = null;
    state.index = index;
    state.notice = null;
    state.look = look;
    state.neighbours = [];
    hotspots.replaceChildren();
    state.flight = { from: { ...state.pose }, start: performance.now(), duration: reduced() ? 0 : 500, entering, mesh };
    describe();
    try {
      const sharp = await texture(cameras[index].image);
      if (!mesh.parent) { sharp.dispose(); return; }
      mesh.material.map.dispose();
      mesh.material.map = sharp;
      state.drawn = "";
      mesh.userData.sharp = true;
    } catch (_error) { /* the preview stays */ }
    if (token === state.token) layer.removeAttribute("aria-busy");
  }
  function describe() {
    label.textContent = state.notice ? t(state.notice) : "";
    if (state.index < 0) return;
    const camera = cameras[state.index];
    const values = { kind: t(camera.kind), name: state.index + 1, count: cameras.length };
    if (!state.notice) label.textContent = t("label", values);
    view.setAttribute("aria-label", t("view", values));
    previous.disabled = state.index === 0;
    next.disabled = state.index === cameras.length - 1;
    sensor.hidden = !spherical(state.index) || !window.isSecureContext || !("DeviceOrientationEvent" in window) || !window.matchMedia("(pointer: coarse)").matches;
  }
  function close() {
    if (!state.open) return;
    state.token += 1;
    state.open = false;
    state.flight = null;
    stopSensor();
    host.end(state.pose, heading(state.pose.quaternion));
    state.meshes.splice(0).forEach(dropMesh);
    state.look = null;
    state.index = -1;
    state.neighbours = [];
    hotspots.replaceChildren();
    markers.visible = true;
    layer.classList.remove("is-open");
    layer.removeAttribute("aria-busy");
    host.stage.classList.remove("photo-open");
    toggle.focus();
  }

  /* arrows to the nearest spherical images, one per direction */
  function showNeighbours() {
    hotspots.replaceChildren();
    state.neighbours = [];
    if (!spherical(state.index)) return;
    const here = positions[state.index];
    const order = positions.map((position, index) => ({ index, offset: position.clone().sub(here) }))
      .map(item => ({ ...item, distance: item.offset.length() }))
      .filter(item => item.index !== state.index && spherical(item.index) && item.distance > 0.05).sort((a, b) => a.distance - b.distance);
    for (const item of order) {
      const angle = Math.atan2(item.offset.y, item.offset.x);
      if (state.neighbours.some(other => Math.abs(Math.atan2(Math.sin(angle - other.angle), Math.cos(angle - other.angle))) < radians(40))) continue;
      const node = element("button", "photo-hotspot", { type: "button", textContent: "⌃" });
      node.addEventListener("click", () => open(item.index));
      hotspots.append(node);
      // on the ground towards the neighbour, like the arrows of street-level maps
      const point = item.offset.clone();
      point.z -= 0.35 * item.distance;
      state.neighbours.push({ angle, node, index: item.index, distance: item.distance, point });
      if (state.neighbours.length === 4) break;
    }
    labelNeighbours();
  }
  function labelNeighbours() {
    for (const { node, index, distance } of state.neighbours) {
      node.title = t("go", { name: index + 1, distance: SAMLanguage.number(distance, { minimumFractionDigits: 1, maximumFractionDigits: 1 }) });
      node.setAttribute("aria-label", node.title);
    }
  }
  function placeNeighbours() {
    const width = layer.clientWidth;
    const height = layer.clientHeight;
    for (const item of state.neighbours) {
      const point = item.point.clone().add(positions[state.index]);
      const depth = point.clone().sub(eye.position).dot(forwardOf(eye.quaternion));
      point.project(eye);
      const visible = depth > 0 && Math.abs(point.x) < 1 && Math.abs(point.y) < 1;
      item.node.hidden = !visible;
      if (visible) item.node.style.transform = `translate(${(point.x + 1) / 2 * width}px, ${(1 - point.y) / 2 * height}px) translate(-50%, -50%)`;
    }
  }

  function drawMap(pose) {
    const size = 112;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    if (map.width !== size * ratio) map.width = map.height = size * ratio;
    const context = map.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, size, size);
    const xs = positions.map(point => point.x);
    const ys = positions.map(point => point.y);
    const middle = [(Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2];
    const scale = (size - 28) / Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 0.5);
    const at = point => [size / 2 + (point.x - middle[0]) * scale, size / 2 - (point.y - middle[1]) * scale];
    context.fillStyle = "#8fb3c9";
    for (const point of positions) { context.beginPath(); context.arc(...at(point), 1.6, 0, 7); context.fill(); }
    const forward = heading(pose.quaternion);
    const angle = -Math.atan2(forward.y, forward.x);
    const half = Math.atan(Math.tan(radians(pose.fov / 2)) * aspect());
    const here = at(pose.position);
    context.fillStyle = "rgba(38, 183, 239, .45)";
    context.beginPath(); context.moveTo(...here); context.arc(...here, 26, angle - half, angle + half); context.fill();
    context.fillStyle = "#fff";
    context.beginPath(); context.arc(...here, 4, 0, 7); context.fill();
  }

  /* one frame: follows the model camera (markers) or leads it (open photo); draws only after a change */
  function frame() {
    if (!state.on) return;
    requestAnimationFrame(frame);
    if (!host.aligned()) { if (state.open) close(); layer.hidden = true; return; }
    layer.hidden = false;
    const width = layer.clientWidth;
    const height = layer.clientHeight;
    if (!width || !height) return;
    if (state.open) {
      if (state.flight) {
        const flight = state.flight;
        const part = flight.duration ? clamp((performance.now() - flight.start) / flight.duration, 0, 1) : 1;
        const eased = part * part * (3 - 2 * part);
        const target = targetPose(state.index, state.look);
        state.pose = { position: flight.from.position.clone().lerp(target.position, eased), quaternion: flight.from.quaternion.clone().slerp(target.quaternion, eased),
          fov: THREE.MathUtils.lerp(flight.from.fov, target.fov, eased) };
        flight.mesh.material.opacity = eased;
        if (flight.entering || state.fade < 1) state.fade = eased;
        if (part === 1) {
          state.flight = null;
          state.meshes.splice(0, state.meshes.length - 1).forEach(dropMesh);
          showNeighbours();
        }
      } else if (state.index >= 0) state.pose = targetPose(state.index, state.look);
      host.pose(state.pose);
    } else state.pose = host.read();
    const pose = state.pose;
    const key = [width, height, pose.fov, state.open, state.fade, state.blend, state.token, !state.flight, ...pose.position.toArray(), ...pose.quaternion.toArray()].join();
    if (key === state.drawn) return;
    state.drawn = key;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    renderer.setPixelRatio(ratio);
    if (renderer.domElement.width !== Math.floor(width * ratio) || renderer.domElement.height !== Math.floor(height * ratio)) renderer.setSize(width, height, false);
    eye.position.copy(pose.position);
    eye.quaternion.copy(pose.quaternion);
    eye.fov = pose.fov;
    eye.aspect = width / height;
    eye.updateProjectionMatrix();
    eye.updateMatrixWorld(true);
    for (const mesh of state.meshes) mesh.position.copy(pose.position);
    if (markers.visible) {
      const perPixel = 2 * Math.tan(radians(pose.fov / 2)) / height;
      markers.children.forEach(marker => {
        marker.scale.setScalar(Math.max(0.05, marker.position.distanceTo(pose.position) * perPixel * MARKER_PX));
        if (marker.children[1].geometry === ringGeometry) marker.children[1].quaternion.copy(pose.quaternion);
      });
    }
    renderer.setClearColor(0x000000, state.open ? 1 : 0);
    renderer.domElement.style.opacity = state.open ? String(state.blend * state.fade) : "1";
    renderer.render(scene, eye);
    if (state.open) { placeNeighbours(); drawMap(pose); }
  }

  /* markers: pointer events are only watched, the model viewer keeps its own navigation */
  function markerAt(clientX, clientY) {
    const bounds = layer.getBoundingClientRect();
    let best = -1;
    let bestDistance = PICK_PX;
    let bestDepth = Infinity;
    positions.forEach((position, index) => {
      const point = position.clone();
      const depth = point.clone().sub(eye.position).dot(forwardOf(eye.quaternion));
      if (depth <= 0) return;
      point.project(eye);
      const distance = Math.hypot(bounds.left + (point.x + 1) / 2 * bounds.width - clientX, bounds.top + (1 - point.y) / 2 * bounds.height - clientY);
      // several markers under the pointer: the front one
      if (distance < PICK_PX && (distance < bestDistance - 6 || (distance < bestDistance + 6 && depth < bestDepth))) { best = index; bestDistance = distance; bestDepth = depth; }
    });
    return best;
  }
  const onModel = event => state.on && !state.open && !layer.hidden && event.target instanceof Element && !event.target.closest("button, input, select, label, aside, a");
  let press = null;
  host.stage.addEventListener("pointerdown", event => { press = onModel(event) && event.isPrimary && event.button === 0 ? { x: event.clientX, y: event.clientY, time: Date.now() } : null; }, true);
  window.addEventListener("pointerup", event => {
    const start = press;
    press = null;
    if (!start || !onModel(event) || Date.now() - start.time > 600 || Math.hypot(event.clientX - start.x, event.clientY - start.y) > 8) return;
    const index = markerAt(event.clientX, event.clientY);
    if (index >= 0) open(index);
  }, true);

  /* open photo: look around, zoom */
  const pointers = new Map();
  const turnBy = (dx, dy) => {
    if (state.index < 0 || state.flight) return;
    const step = radians(state.pose.fov) / layer.clientHeight;
    state.look.yaw += dx * step;
    state.look.pitch += dy * step;
    limit(state.index, state.look);
  };
  const zoomBy = factor => {
    if (state.index < 0 || state.flight) return;
    state.look.zoom *= factor;
    limit(state.index, state.look);
  };
  const spread = () => {
    const [a, b] = [...pointers.values()];
    return b ? Math.hypot(a.x - b.x, a.y - b.y) : 0;
  };
  view.addEventListener("pointerdown", event => {
    view.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
  });
  view.addEventListener("pointermove", event => {
    const last = pointers.get(event.pointerId);
    if (!last) return;
    const before = spread();
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (pointers.size === 2 && before > 0) zoomBy(spread() / before);
    if (!state.orientation) turnBy((event.clientX - last.x) / pointers.size, (event.clientY - last.y) / pointers.size);
  });
  for (const type of ["pointerup", "pointercancel"]) view.addEventListener(type, event => pointers.delete(event.pointerId));
  layer.addEventListener("wheel", event => {
    if (!state.open) return;
    event.preventDefault();
    zoomBy(Math.exp(-event.deltaY * 0.0015));
  }, { passive: false });
  view.tabIndex = 0;
  view.addEventListener("keydown", event => {
    const step = layer.clientHeight / 10;
    const action = { ArrowLeft: () => turnBy(step, 0), ArrowRight: () => turnBy(-step, 0), ArrowUp: () => turnBy(0, step), ArrowDown: () => turnBy(0, -step),
      "+": () => zoomBy(1.2), "-": () => zoomBy(1 / 1.2), PageDown: () => next.click(), PageUp: () => previous.click() }[event.key];
    if (!action) return;
    event.preventDefault();
    action();
  });
  layer.addEventListener("keydown", event => { if (event.key === "Escape") close(); });

  /* optional: turn with the motion sensor (phone); its compass offset is removed so the view does not jump */
  function onOrientation(event) {
    if (!state.orientation || event.alpha === null || state.index < 0 || !spherical(state.index) || state.flight) return;
    const turn = (axis, degrees) => new THREE.Quaternion().setFromAxisAngle(axis, radians(degrees));
    const screenAngle = (window.screen.orientation && window.screen.orientation.angle) || 0;
    const quaternion = turn(Z, event.alpha).multiply(turn(X, event.beta)).multiply(turn(Y, event.gamma)).multiply(turn(Z, -screenAngle));
    const forward = heading(quaternion);
    const yaw = Math.atan2(forward.y, forward.x) - Math.PI / 2;
    if (state.orientation.offset === null) state.orientation.offset = state.look.yaw - yaw;
    state.look.yaw = yaw + state.orientation.offset;
    state.look.pitch = Math.asin(clamp(forward.z, -1, 1));
    limit(state.index, state.look);
  }
  function stopSensor() {
    window.removeEventListener("deviceorientation", onOrientation);
    state.orientation = null;
    sensor.classList.remove("is-selected");
    sensor.setAttribute("aria-pressed", "false");
  }
  sensor.addEventListener("click", async () => {
    if (state.orientation) { stopSensor(); return; }
    try {
      if (DeviceOrientationEvent.requestPermission && await DeviceOrientationEvent.requestPermission() !== "granted") throw new Error("denied");
    } catch (_error) { state.notice = "sensorDenied"; describe(); return; }
    if (!state.open) return;
    state.orientation = { offset: null };
    sensor.classList.add("is-selected");
    sensor.setAttribute("aria-pressed", "true");
    window.addEventListener("deviceorientation", onOrientation);
  });
  stopSensor();

  slider.addEventListener("input", () => { state.blend = Number(slider.value) / 100; });
  back.addEventListener("click", close);
  previous.addEventListener("click", () => open(state.index - 1));
  next.addEventListener("click", () => open(state.index + 1));
  nearest.addEventListener("click", () => {
    const pose = host.read();
    open(positions.reduce((best, point, index) => (point.distanceTo(pose.position) < positions[best].distanceTo(pose.position) ? index : best), 0));
  });
  toggle.addEventListener("click", () => {
    if (!renderer) {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "low-power" });
      renderer.domElement.setAttribute("aria-hidden", "true");
      renderer.domElement.addEventListener("webglcontextrestored", () => { state.drawn = ""; });
      layer.prepend(renderer.domElement);
    }
    state.on = !state.on;
    toggle.setAttribute("aria-pressed", String(state.on));
    toggle.classList.toggle("is-selected", state.on);
    nearest.hidden = layer.hidden = !state.on;
    state.drawn = "";
    if (state.on) frame();
  });
  const refresh = () => {
    if (state.open) close();
    if (state.on) toggle.click();
    toggle.hidden = !host.available();
  };
  if (host.levels) host.levels.addEventListener("change", () => setTimeout(refresh));
  refresh();
  SAMLanguage.bind(() => { describe(); labelNeighbours(); });
  window.samcloudPhotos = { state, cameras, open, close, eye, scene }; // for diagnostics
}

async function start() {
  const response = await fetch(new URL("photos.json", DATA), { cache: "no-store" });
  if (!response.ok) return;
  const list = await response.json();
  const cameras = (list.cameras || []).slice().sort((a, b) => a.order - b.order);
  if (!cameras.length) return;
  let host = null;
  while (!host) {
    host = pointCloudHost() || ifcHost(list.levels || {});
    if (!host) await new Promise(resolve => setTimeout(resolve, 100));
  }
  host.available = () => !host.levels || Boolean((list.levels || {})[window.samcloudIfcShare.state.currentLevel?.key]);
  while (host.levels && !window.samcloudIfcShare.state.currentLevel) await new Promise(resolve => setTimeout(resolve, 100));
  install(host, cameras);
}

start().catch(error => console.warn("photos unavailable:", error));
