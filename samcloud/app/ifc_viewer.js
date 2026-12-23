// SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
// IFC 3D viewer for SAMcloud: glTF (one node per IFC element, node.name = GlobalId) rendered with three.js.
// three.js is vendored under /assets-static/vendor/three/ (r170) and loaded lazily with dynamic import().
// Visibility is per "category" (a key such as walls/slabs...) that Python supplies through classByNode
// (GlobalId -> category). Nodes missing from the map fall back to node.extras.ifc_class.

// robustBounds:start
// Framing box that ignores outliers, so one broken element (e.g. a slab with a kilometre-long spike) can never hide the
// whole model. boxes: [{min: [x, y, z], max: [x, y, z]}] (one per element). Elements whose centre lies far from the
// median centre (beyond 10 scaled MADs of the widest axis, at least 2 m) are ignored; the boxes of the others are clipped to their
// centres' box padded by its largest size (at least 2 m). Fewer than 4 boxes or no clear core: plain union.
// Returns {min, max} or null.
function robustBounds(boxes) {
  const valid = (boxes || []).filter(
    (b) => b && b.min && b.max && [0, 1, 2].every((k) => Number.isFinite(b.min[k]) && Number.isFinite(b.max[k]) && b.max[k] >= b.min[k]),
  );
  if (!valid.length) return null;
  const union = (list) => {
    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];
    for (const b of list) {
      for (let k = 0; k < 3; k += 1) {
        min[k] = Math.min(min[k], b.min[k]);
        max[k] = Math.max(max[k], b.max[k]);
      }
    }
    return { min, max };
  };
  if (valid.length < 4) return union(valid);
  const median = (values) => {
    const sorted = values.slice().sort((a, b) => a - b);
    const middle = sorted.length >> 1;
    return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
  };
  const centres = valid.map((b) => [0, 1, 2].map((k) => (b.min[k] + b.max[k]) / 2));
  const middles = [];
  let scale = 0;
  for (let k = 0; k < 3; k += 1) {
    const values = centres.map((c) => c[k]);
    const middle = median(values);
    middles.push(middle);
    scale = Math.max(scale, 1.4826 * median(values.map((v) => Math.abs(v - middle))));
  }
  // one fence for all axes (the largest spread): a flat axis, e.g. all furniture at one height, must not exclude the slab
  const fence = Math.max(10 * scale, 2.0);
  const low = middles.map((m) => m - fence);
  const high = middles.map((m) => m + fence);
  const inliers = [];
  for (let i = 0; i < valid.length; i += 1) {
    if ([0, 1, 2].every((k) => centres[i][k] >= low[k] && centres[i][k] <= high[k])) inliers.push(i);
  }
  if (inliers.length < Math.max(3, valid.length * 0.5)) return union(valid);
  const core = union(inliers.map((i) => ({ min: centres[i], max: centres[i] })));
  const pad = Math.max(2.0, ...[0, 1, 2].map((k) => core.max[k] - core.min[k]));
  const limitMin = core.min.map((v) => v - pad);
  const limitMax = core.max.map((v) => v + pad);
  const clipped = inliers.map((i) => ({
    min: [0, 1, 2].map((k) => Math.max(valid[i].min[k], limitMin[k])),
    max: [0, 1, 2].map((k) => Math.min(valid[i].max[k], limitMax[k])),
  }));
  return union(clipped);
}
// robustBounds:end

export default {
  template: `
    <div style="position:relative;width:100%;height:100%;min-height:420px;overflow:hidden;border:1px solid #28475b;border-radius:9px">
      <div ref="host" style="position:absolute;inset:0;touch-action:none;outline:none"></div>
      <div ref="hint" style="position:absolute;right:10px;bottom:8px;padding:4px 8px;border-radius:5px;background:rgba(9,19,29,.86);color:#7f97ab;font-size:11px;pointer-events:none">{{ (strings && strings.hint) || 'Drag: orbit · right drag: pan · wheel: zoom · click: properties' }}</div>
      <div v-if="message" role="status" style="position:absolute;inset:0;display:grid;place-content:center;gap:8px;color:#dcecf6;font-size:14px;pointer-events:none;text-align:center;padding:12px">
        {{ message }}
        <progress v-if="loading" :value="fraction" max="1" :aria-label="message" style="width:100%"></progress>
      </div>
    </div>
  `,
  props: {
    src: String,
    hiddenClasses: Array,
    classByNode: Object,
    hiddenStoreys: Array,
    storeyByNode: Object,
    categoryColors: Object,
    clipHeight: Number,
    background: Array,
    selected: String,
    strings: Object,
    // AI assistant (all off unless the page enables them): pick with ctrl + point, multi highlight, preview colours/boxes.
    pickEnabled: Boolean,
    pickFloor: Number,
    selectedMany: Array,
    highlight: Object,
    boxes: Array,
    hiddenNodes: Array,
  },
  data() {
    return { message: this.strings?.loading || "Loading 3D model...", loading: true, fraction: null };
  },
  async mounted() {
    this.disposed = false;
    this.ready = false;
    this.elements = [];
    this.pickedElement = null;
    this.marked = new Set(); // GlobalIds currently tinted by the assistant marks
    this.selectedManySet = new Set();
    this.boxGroup = null;
    this.frameRequested = false;
    this.loadToken = 0;
    try {
      await this.loadThree();
      if (this.disposed) return;
      this.setupScene();
      this.loadModel();
    } catch (error) {
      this.loading = false;
      this.message = ((this.strings && this.strings.load_failed) || "Could not load the 3D model ({error}).").replace("{error}", error.message);
      this.$emit("error", { message: String(error.message || error) });
    }
  },
  unmounted() {
    this.disposed = true;
    this.teardown();
  },
  watch: {
    src() {
      this.loadModel();
    },
    hiddenClasses() {
      this.applyVisibility();
    },
    hiddenStoreys() {
      this.applyVisibility();
    },
    storeyByNode() {
      this.indexElements();
      this.applyVisibility();
    },
    classByNode() {
      this.indexElements();
      this.applyVisibility();
      if (this.hasMarks()) this.applyMarks();
    },
    categoryColors() {
      this.applyColors();
    },
    clipHeight() {
      this.applyClip();
    },
    background() {
      this.applyBackground();
    },
    selected() {
      this.pickHighlight(this.selected || null);
    },
    selectedMany() {
      this.applyMarks();
    },
    highlight() {
      this.applyMarks();
    },
    boxes() {
      this.applyBoxes();
    },
    hiddenNodes() {
      this.applyVisibility();
    },
  },
  methods: {
    absoluteUrl(url) {
      return (url.startsWith("/") ? window.path_prefix || "" : "") + url;
    },
    async loadThree() {
      const base = this.absoluteUrl("/assets-static/vendor/three/");
      const [THREE, controls, loader] = await Promise.all([
        import(base + "three.module.js"),
        import(base + "OrbitControls.js"),
        import(base + "GLTFLoader.js"),
      ]);
      this.THREE = THREE;
      this.OrbitControls = controls.OrbitControls;
      this.GLTFLoader = loader.GLTFLoader;
    },
    setupScene() {
      const THREE = this.THREE;
      const host = this.$refs.host;
      this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
      this.renderer.setPixelRatio(window.devicePixelRatio || 1);
      this.renderer.localClippingEnabled = true;
      host.appendChild(this.renderer.domElement);
      this.renderer.domElement.style.display = "block";
      this.scene = new THREE.Scene();
      this.camera = new THREE.PerspectiveCamera(45, 1, 0.1, 1000);
      this.camera.position.set(8, 6, 8);
      this.scene.add(new THREE.HemisphereLight(0xffffff, 0x556070, 1.1));
      const sun = new THREE.DirectionalLight(0xffffff, 1.6);
      sun.position.set(5, 10, 7);
      this.scene.add(sun);
      this.sun = sun;
      this.modelRoot = new THREE.Group();
      this.scene.add(this.modelRoot);
      this.clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 0);
      this.controls = new this.OrbitControls(this.camera, this.renderer.domElement);
      this.controls.enableDamping = false;
      this.controls.addEventListener("change", () => this.requestDraw());
      this.userMoved = false;
      this.controls.addEventListener("start", () => {
        this.userMoved = true;
      });
      this.raycaster = new THREE.Raycaster();
      this.pointerDown = null;
      const dom = this.renderer.domElement;
      this.onPointerDown = (event) => {
        this.pointerDown = { x: event.clientX, y: event.clientY, button: event.button };
      };
      this.onPointerUp = (event) => {
        const down = this.pointerDown;
        this.pointerDown = null;
        if (!down || down.button !== 0) return;
        if (Math.hypot(event.clientX - down.x, event.clientY - down.y) > 4) return;
        this.pick(event);
      };
      dom.addEventListener("pointerdown", this.onPointerDown);
      dom.addEventListener("pointerup", this.onPointerUp);
      this.observer = new ResizeObserver(() => this.resize());
      this.observer.observe(this.$el);
      this.applyBackground();
      this.resize();
      if (this.boxes && this.boxes.length) this.applyBoxes();
    },
    teardown() {
      if (this.observer) this.observer.disconnect();
      this.observer = null;
      if (this.renderer) {
        const dom = this.renderer.domElement;
        dom.removeEventListener("pointerdown", this.onPointerDown);
        dom.removeEventListener("pointerup", this.onPointerUp);
      }
      if (this.controls) this.controls.dispose();
      this.controls = null;
      this.clearBoxes();
      this.disposeModel();
      if (this.renderer) {
        this.renderer.dispose();
        if (this.renderer.forceContextLoss) this.renderer.forceContextLoss();
        if (this.renderer.domElement.parentNode) this.renderer.domElement.parentNode.removeChild(this.renderer.domElement);
      }
      this.renderer = null;
      this.scene = null;
    },
    disposeModel() {
      this.clearFocus();
      this.elements = [];
      this.pickedElement = null;
      this.marked = new Set();
      if (!this.modelRoot) return;
      this.modelRoot.traverse((object) => {
        if (object.geometry) object.geometry.dispose();
        if (object.material) {
          const materials = Array.isArray(object.material) ? object.material : [object.material];
          for (const material of materials) {
            for (const value of Object.values(material)) {
              if (value && value.isTexture) value.dispose();
            }
            material.dispose();
          }
        }
      });
      this.modelRoot.clear();
    },
    applyBackground() {
      if (!this.scene) return;
      const [r, g, b] = this.background && this.background.length === 3 ? this.background : [9, 19, 29];
      this.scene.background = new this.THREE.Color(r / 255, g / 255, b / 255);
      this.requestDraw();
    },
    resize() {
      if (!this.renderer) return;
      const rect = this.$el.getBoundingClientRect();
      const width = Math.max(1, Math.round(rect.width));
      const height = Math.max(1, Math.round(rect.height));
      this.renderer.setSize(width, height, false);
      this.renderer.domElement.style.width = width + "px";
      this.renderer.domElement.style.height = height + "px";
      this.camera.aspect = width / height;
      this.camera.updateProjectionMatrix();
      // Until the user has moved the camera, keep the model framed when the canvas size settles or changes.
      if (this.ready && !this.userMoved) this.fit(true);
      this.requestDraw();
    },
    requestDraw() {
      if (this.frameRequested || !this.renderer) return;
      this.frameRequested = true;
      requestAnimationFrame(() => {
        this.frameRequested = false;
        if (!this.renderer || this.disposed) return;
        this.renderer.render(this.scene, this.camera);
      });
    },
    loadModel() {
      if (!this.scene) return;
      this.disposeModel();
      this.ready = false;
      this.requestDraw();
      const token = ++this.loadToken;
      this.loading = Boolean(this.src);
      this.fraction = null;
      if (!this.src) {
        this.message = (this.strings && this.strings.no_model) || "No 3D model.";
        return;
      }
      this.message = (this.strings && this.strings.loading) || "Loading 3D model...";
      const loader = new this.GLTFLoader();
      const failed = (error) => {
        if (this.disposed || token !== this.loadToken) return;
        this.loading = false;
        const text = String((error && error.message) || error);
        this.message = ((this.strings && this.strings.load_failed) || "Could not load the 3D model ({error}).").replace("{error}", text);
        this.$emit("error", { message: text });
      };
      loader.load(
        this.absoluteUrl(this.src),
        (gltf) => {
          if (this.disposed || token !== this.loadToken) return;
          this.onLoaded(gltf, token).catch(failed);
        },
        (event) => {
          if (this.disposed || token !== this.loadToken) return;
          this.fraction = event.lengthComputable && event.total > event.loaded ? event.loaded / event.total : null;
        },
        failed,
      );
    },
    async onLoaded(gltf, token) {
      const THREE = this.THREE;
      const scene = gltf.scene;
      // glTF is Y-up. If the exporter left the model Z-up (it is flat in Z, tall in Y) convert it here.
      // (robust box of the meshes: one broken element must not flip the up-axis decision)
      const meshes = [];
      scene.updateMatrixWorld(true);
      scene.traverse((object) => {
        if (object.isMesh) meshes.push(object);
      });
      const box0 = this.robustBox(meshes) || new THREE.Box3().setFromObject(scene);
      const size0 = box0.getSize(new THREE.Vector3());
      this.upConverted = false;
      if (size0.y > size0.z * 1.5 && size0.z < size0.x) {
        scene.rotation.x = -Math.PI / 2;
        this.upConverted = true;
      }
      this.modelRoot.add(scene);
      scene.updateMatrixWorld(true);
      await this.prepareMaterials(meshes, token);
      if (this.disposed || token !== this.loadToken) return;
      this.indexElements();
      this.applyVisibility();
      this.applyClip();
      this.message = "";
      this.userMoved = false;
      this.resize();
      this.fit();
      this.ready = true;
      this.loading = false;
      const box = this.visibleBox();
      this.$emit("ready", {
        elements: this.elements.length,
        min_height: box ? box.min.y : 0,
        max_height: box ? box.max.y : 0,
        up_converted: this.upConverted,
      });
      if (this.selected) this.pickHighlight(this.selected);
      if (this.hasMarks()) this.applyMarks();
    },
    async prepareMaterials(meshes, token) {
      let lastYield = performance.now();
      for (const object of meshes) {
        if (performance.now() - lastYield > 16) {
          await new Promise(resolve => setTimeout(resolve, 0));
          if (this.disposed || token !== this.loadToken) return;
          lastYield = performance.now();
        }
        const source = Array.isArray(object.material) ? object.material : [object.material];
        const cloned = source.map((material) => {
          const copy = material.clone();
          copy.userData = Object.assign({}, material.userData, {
            baseColor: copy.color ? copy.color.getHex() : null,
            baseEmissive: copy.emissive ? copy.emissive.getHex() : null,
            baseSide: copy.side,
            baseOpacity: copy.opacity,
            baseTransparent: copy.transparent,
          });
          copy.clippingPlanes = [];
          copy.clipShadows = false;
          return copy;
        });
        object.material = Array.isArray(object.material) ? cloned : cloned[0];
        if (!object.geometry.attributes.normal) object.geometry.computeVertexNormals();
        if (!object.material.vertexColors && object.geometry.attributes.color && !Array.isArray(object.material)) {
          object.material.vertexColors = true;
        }
      }
    },
    elementClass(root) {
      const extras = root.userData || {};
      return extras.ifc_class || "";
    },
    indexElements() {
      const map = this.classByNode || {};
      const storeys = this.storeyByNode || {};
      const found = [];
      const walk = (object, owner) => {
        let current = owner;
        const guid = object.name;
        const extras = object.userData || {};
        if (!current && (extras.ifc_class || (guid && Object.prototype.hasOwnProperty.call(map, guid)))) {
          current = { root: object, guid, ifcClass: extras.ifc_class || "", name: extras.name || "", category: "", meshes: [] };
          current.category = Object.prototype.hasOwnProperty.call(map, guid) ? map[guid] : current.ifcClass || "other";
          current.storey = Object.prototype.hasOwnProperty.call(storeys, guid) ? storeys[guid] : null;
          found.push(current);
        }
        if (current && object.isMesh) {
          current.meshes.push(object);
          object.userData.__element = current;
        }
        for (const child of object.children) walk(child, current);
      };
      if (this.modelRoot) for (const child of this.modelRoot.children) walk(child, null);
      for (const element of found) this.applyGlass(element);
      this.elements = found;
      // keep this.marked (GlobalIds): re-indexing keeps the materials, so the tints must stay known to be cleared later
      this.applyColors();
    },
    applyColors() {
      // Outdoor view: one flat colour per category instead of the GLB material colours.
      const colors = this.categoryColors || {};
      if (!this.elements || Object.keys(colors).length === 0) return;
      for (const element of this.elements) {
        const hex = colors[element.category];
        if (!hex) continue;
        for (const mesh of element.meshes) {
          if (mesh.geometry && mesh.geometry.attributes.color) mesh.geometry.deleteAttribute("color");
          const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          for (const material of materials) {
            material.vertexColors = false;
            material.color.set(hex);
            if (material.metalness !== undefined) material.metalness = 0;
            if (material.roughness !== undefined) material.roughness = 0.9;
            material.side = this.THREE.DoubleSide;
            material.userData.baseColor = material.color.getHex();
            material.userData.baseSide = this.THREE.DoubleSide;
            material.needsUpdate = true;
          }
        }
      }
      this.requestDraw();
    },
    applyGlass(element, most = 1) {
      const cls = element.ifcClass || element.category;
      const own = cls === "IfcSpace" || cls === "spaces" ? 0.22 : cls === "IfcWindow" || cls === "windows" ? 0.35 : 1;
      const opacity = Math.min(own, most);
      for (const mesh of element.meshes) {
        const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        for (const material of materials) {
          const base = material.userData.baseOpacity === undefined ? 1 : material.userData.baseOpacity;
          const target = Math.min(base, opacity);
          material.opacity = target;
          material.transparent = target < 1 || !!material.userData.baseTransparent;
          material.depthWrite = target >= 1;
          material.needsUpdate = true;
        }
      }
    },
    applyVisibility() {
      // category and storey filters combine: hidden by either -> invisible (and therefore not pickable)
      const hidden = new Set(this.hiddenClasses || []);
      const hiddenStoreys = new Set(this.hiddenStoreys || []);
      const hiddenNodes = new Set(this.hiddenNodes || []); // assistant request switched off in the view
      for (const element of this.elements) {
        element.root.visible = !hidden.has(element.category) && !(element.storey !== null && hiddenStoreys.has(element.storey))
          && !hiddenNodes.has(element.guid);
      }
      if (this.pickedElement && !this.pickedElement.root.visible) this.pickHighlight(null, true);
      if (this.focused && !this.elements.some((element) => element.guid === this.focused && element.root.visible)) this.clearFocus();
      this.requestDraw();
    },
    applyClip() {
      const active = typeof this.clipHeight === "number" && Number.isFinite(this.clipHeight);
      if (active) this.clipPlane.constant = this.clipHeight;
      if (!this.modelRoot) return;
      this.modelRoot.traverse((object) => {
        if (!object.isMesh) return;
        const materials = Array.isArray(object.material) ? object.material : [object.material];
        for (const material of materials) {
          material.clippingPlanes = active ? [this.clipPlane] : [];
          material.side = active ? this.THREE.DoubleSide : material.userData.baseSide;
          material.needsUpdate = true;
        }
      });
      this.requestDraw();
    },
    robustBox(objects) {
      // THREE.Box3 of the objects without outliers (robustBounds above); null when none has a box.
      const THREE = this.THREE;
      const boxes = [];
      for (const object of objects) {
        const part = new THREE.Box3().setFromObject(object);
        if (part.isEmpty()) continue;
        boxes.push({ min: [part.min.x, part.min.y, part.min.z], max: [part.max.x, part.max.y, part.max.z] });
      }
      const bounds = robustBounds(boxes);
      if (!bounds) return null;
      return new THREE.Box3(new THREE.Vector3(...bounds.min), new THREE.Vector3(...bounds.max));
    },
    visibleBox() {
      // Box of the visible elements for framing; outliers (one broken element far away) are ignored.
      const THREE = this.THREE;
      const box = new THREE.Box3();
      if (this.elements.length === 0) {
        box.setFromObject(this.modelRoot);
        return box.isEmpty() ? null : box;
      }
      const robust = this.robustBox(this.elements.filter((element) => element.root.visible).map((element) => element.root));
      if (!robust) {
        box.setFromObject(this.modelRoot);
        return box.isEmpty() ? null : box;
      }
      return robust;
    },
    focusOn(min, max, guid) {
      if (!this.THREE || !this.modelRoot) return;
      const element = guid && this.elements.find((item) => item.guid === guid);
      const box = new this.THREE.Box3(new this.THREE.Vector3(...min), new this.THREE.Vector3(...max));
      if (element) box.setFromObject(element.root);
      this.clearFocus();
      this.userMoved = true; // a resize must not lead away again
      this.frame(box.clone().expandByScalar(1.5), true);
      this.showFocus(box, element);
    },
    showFocus(box, element) {
      // The place stands out until the next click or "fit": tinted, outlined through everything, what hides it is see-through.
      const THREE = this.THREE;
      this.focused = element ? element.guid : null;
      this.applyMarks();
      this.focusLines = new THREE.Box3Helper(box.clone().expandByScalar(0.03), 0xffe14d);
      this.focusLines.material.depthTest = false;
      this.focusLines.material.transparent = true;
      this.focusLines.renderOrder = 10;
      this.scene.add(this.focusLines);
      const points = [box.getCenter(new THREE.Vector3())];
      for (const x of [box.min.x, box.max.x]) {
        for (const y of [box.min.y, box.max.y]) {
          for (const z of [box.min.z, box.max.z]) points.push(new THREE.Vector3(x, y, z).lerp(points[0], 0.1));
        }
      }
      const meshes = this.pickables();
      const from = this.camera.position;
      const hiding = new Map(); // element -> how many of the 9 points it hides
      for (const point of points) {
        this.raycaster.set(from, point.clone().sub(from).normalize());
        const reach = from.distanceTo(point) - 0.05;
        const before = this.raycaster.intersectObjects(meshes, false).filter((hit) => hit.distance < reach);
        for (const item of new Set(before.map((hit) => hit.object.userData.__element))) hiding.set(item, (hiding.get(item) || 0) + 1);
      }
      this.seeThrough = [...hiding.keys()].filter((item) => item && item !== element && hiding.get(item) > 2);
      for (const item of this.seeThrough) this.applyGlass(item, 0.15);
      this.requestDraw();
    },
    clearFocus() {
      if (!this.focusLines) return;
      this.scene.remove(this.focusLines);
      this.focusLines.dispose();
      this.focusLines = null;
      this.focused = null;
      for (const item of this.seeThrough) this.applyGlass(item);
      this.applyMarks();
    },
    fit(keepAngle) {
      if (!keepAngle) this.clearFocus();
      if (this.camera && this.modelRoot) this.frame(this.visibleBox(), keepAngle);
    },
    frame(box, keepAngle) {
      // Frame a bounding box: project its 8 corners and iteratively re-centre the
      // projected extent and scale the distance, so wide, narrow or tall canvases all end up centred.
      if (!this.camera || !this.modelRoot) return;
      const THREE = this.THREE;
      if (!box) return;
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3());
      const radius = Math.max(size.length() / 2, 0.5);
      const camera = this.camera;
      let direction = new THREE.Vector3(1, 0.75, 1.15).normalize();
      if (keepAngle && this.controls) {
        const current = camera.position.clone().sub(this.controls.target);
        if (current.lengthSq() > 1e-9) direction = current.normalize();
      }
      const corners = [];
      for (const x of [box.min.x, box.max.x]) {
        for (const y of [box.min.y, box.max.y]) {
          for (const z of [box.min.z, box.max.z]) corners.push(new THREE.Vector3(x, y, z));
        }
      }
      const margin = 0.88;
      const target = center.clone();
      let distance = radius / Math.sin((camera.fov * Math.PI) / 360);
      camera.far = Math.max(distance * 40, 100);
      for (let step = 0; step < 6; step += 1) {
        camera.position.copy(target).addScaledVector(direction, distance);
        camera.near = Math.max(distance / 500, 0.01);
        camera.lookAt(target);
        camera.updateProjectionMatrix();
        camera.updateMatrixWorld(true);
        let minX = Infinity;
        let maxX = -Infinity;
        let minY = Infinity;
        let maxY = -Infinity;
        for (const corner of corners) {
          const ndc = corner.clone().project(camera);
          minX = Math.min(minX, ndc.x);
          maxX = Math.max(maxX, ndc.x);
          minY = Math.min(minY, ndc.y);
          maxY = Math.max(maxY, ndc.y);
        }
        const midX = (minX + maxX) / 2;
        const midY = (minY + maxY) / 2;
        const extent = Math.max((maxX - minX) / 2, (maxY - minY) / 2, 1e-6);
        const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
        const up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1);
        const halfHeight = Math.tan((camera.fov * Math.PI) / 360) * distance;
        target.addScaledVector(right, midX * halfHeight * camera.aspect);
        target.addScaledVector(up, midY * halfHeight);
        distance = Math.max(distance * (extent / margin), 0.05);
      }
      camera.position.copy(target).addScaledVector(direction, distance);
      camera.near = Math.max(distance / 500, 0.01);
      camera.far = Math.max(distance * 40, 100);
      camera.lookAt(target);
      camera.updateProjectionMatrix();
      this.controls.target.copy(target);
      this.controls.update();
      this.requestDraw();
    },
    pickables() {
      const meshes = [];
      for (const element of this.elements) {
        if (!element.root.visible) continue;
        for (const mesh of element.meshes) {
          let visible = true;
          for (let node = mesh; node; node = node.parent) {
            if (!node.visible) {
              visible = false;
              break;
            }
          }
          if (visible) meshes.push(mesh);
        }
      }
      return meshes;
    },
    pick(event) {
      if (!this.ready) return;
      this.clearFocus();
      const THREE = this.THREE;
      const rect = this.renderer.domElement.getBoundingClientRect();
      const pointer = new THREE.Vector2(
        ((event.clientX - rect.left) / rect.width) * 2 - 1,
        -((event.clientY - rect.top) / rect.height) * 2 + 1,
      );
      this.raycaster.setFromCamera(pointer, this.camera);
      const active = typeof this.clipHeight === "number" && Number.isFinite(this.clipHeight);
      const hits = this.raycaster.intersectObjects(this.pickables(), false).filter((hit) => !active || hit.point.y <= this.clipHeight + 1e-6);
      let chosen = null;
      for (const hit of hits) {
        const element = hit.object.userData.__element;
        if (!element) continue;
        const space = element.ifcClass === "IfcSpace" || element.category === "spaces";
        if (!space) {
          chosen = element;
          break;
        }
        if (!chosen) chosen = element;
      }
      if (this.pickEnabled) {
        // AI assistant: Python owns the (multi) selection; send the hit point or the floor-plane point (model frame).
        const hit = chosen ? hits.find((item) => item.object.userData.__element === chosen) : null;
        let point = hit ? hit.point.clone() : null;
        if (!point) {
          const box = this.visibleBox();
          const floor = typeof this.pickFloor === "number" && Number.isFinite(this.pickFloor) ? this.pickFloor : box ? box.min.y : 0;
          const target = new THREE.Vector3();
          if (this.raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), -floor), target)) point = target;
        }
        if (point) this.modelRoot.worldToLocal(point);
        this.$emit("pick", {
          global_id: chosen ? chosen.guid : null,
          ifc_class: chosen ? chosen.ifcClass : "",
          ctrl: !!(event.ctrlKey || event.metaKey),
          point: point ? [point.x, point.y, point.z].map((value) => Math.round(value * 10000) / 10000) : null,
        });
        return;
      }
      this.pickHighlight(chosen, true);
      this.$emit("pick", { global_id: chosen ? chosen.guid : null, ifc_class: chosen ? chosen.ifcClass : "" });
    },
    pickHighlight(target, byElement) {
      let element = target;
      if (!byElement) element = target ? this.elements.find((item) => item.guid === target) || null : null;
      if (this.pickedElement) this.paint(this.pickedElement, false);
      this.pickedElement = element || null;
      if (this.pickedElement) this.paint(this.pickedElement, true);
      this.requestDraw();
    },
    paint(element, on) {
      this.paintColor(element, on ? 0x2a6bff : this.markColor(element));
    },
    paintColor(element, color) {
      // color: hex number to tint the element, null restores the model colour
      const on = color !== null && color !== undefined;
      for (const mesh of element.meshes) {
        const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
        for (const material of materials) {
          if (material.emissive) {
            material.emissive.setHex(on ? color : material.userData.baseEmissive || 0x000000);
            material.emissiveIntensity = on ? 0.9 : 1;
          } else if (material.color && material.userData.baseColor !== null) {
            material.color.setHex(on ? color : material.userData.baseColor);
          }
        }
      }
    },
    hasMarks() {
      return (this.selectedMany && this.selectedMany.length > 0) || (this.highlight && Object.keys(this.highlight).length > 0)
        || (this.marked && this.marked.size > 0);
    },
    markColor(element) {
      // AI assistant marks; null = no mark
      // the preview colour wins over the selection, so a selected element in the proposal shows its change colour
      const value = this.highlight ? this.highlight[element.guid] : null;
      if (value) {
        const parsed = parseInt(String(value).replace("#", ""), 16);
        if (Number.isFinite(parsed)) return parsed;
      }
      if (element.guid === this.focused || (this.selectedManySet && this.selectedManySet.has(element.guid))) return 0x2a6bff;
      return null;
    },
    applyMarks() {
      this.selectedManySet = new Set(this.selectedMany || []);
      const previous = this.marked || new Set();
      const next = new Set();
      for (const element of this.elements || []) {
        const color = this.markColor(element);
        if (color !== null) next.add(element.guid);
        if (element === this.pickedElement) continue;
        if (color !== null || previous.has(element.guid)) this.paintColor(element, color);
      }
      this.marked = next;
      this.requestDraw();
    },
    clearBoxes() {
      if (!this.boxGroup) return;
      this.boxGroup.traverse((object) => {
        if (object.geometry) object.geometry.dispose();
        if (object.material) object.material.dispose();
      });
      if (this.scene) this.scene.remove(this.boxGroup);
      this.boxGroup = null;
    },
    applyBoxes() {
      // Preview boxes (model frame, Y up): added elements without geometry in the model, new positions of moved ones.
      if (!this.scene) return;
      const THREE = this.THREE;
      this.clearBoxes();
      const list = Array.isArray(this.boxes) ? this.boxes : [];
      const group = new THREE.Group();
      for (const item of list) {
        const low = item && Array.isArray(item.min) ? item.min.map(Number) : null;
        const high = item && Array.isArray(item.max) ? item.max.map(Number) : null;
        if (!low || !high || low.length < 3 || high.length < 3 || ![...low, ...high].every(Number.isFinite)) continue;
        const size = [0, 1, 2].map((axis) => Math.max(0.02, high[axis] - low[axis]));
        let geometry;
        if (Array.isArray(item.ring) && item.ring.length > 2) {
          // the outline itself (model x / -z) pulled up, relative to the middle of the box like a BoxGeometry
          const middle = [(low[0] + high[0]) / 2, (low[2] + high[2]) / 2];
          const shape = new THREE.Shape(item.ring.map(([x, z]) => new THREE.Vector2(x - middle[0], middle[1] - z)));
          geometry = new THREE.ExtrudeGeometry(shape, { depth: size[1], bevelEnabled: false });
          geometry.rotateX(-Math.PI / 2);
          geometry.translate(0, -size[1] / 2, 0);
        } else geometry = new THREE.BoxGeometry(size[0], size[1], size[2]);
        const color = new THREE.Color(item.color || "#4bc692");
        const holder = new THREE.Group();
        holder.add(new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: item.solid ? 0.75 : 0.28, depthWrite: false })));
        holder.add(new THREE.LineSegments(new THREE.EdgesGeometry(geometry), new THREE.LineBasicMaterial({ color })));
        holder.position.set((low[0] + high[0]) / 2, (low[1] + high[1]) / 2, (low[2] + high[2]) / 2);
        group.add(holder);
      }
      if (group.children.length) {
        this.boxGroup = group;
        this.scene.add(group);
      }
      this.requestDraw();
    },
  },
};
