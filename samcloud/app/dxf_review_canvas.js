// SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
// DXF review canvas for SAMcloud: background image + DXF vectors in one world transform.
// Culling: only entities registered in payload grid cells that intersect the viewport are drawn,
// batched per layer into one Path2D. Opacities use globalAlpha like samcloud.dxf.overlay.composite.
export default {
  template: `
    <div style="position:relative;width:100%;height:100%;min-height:420px;overflow:hidden;border:1px solid #28475b;border-radius:9px">
      <canvas ref="canvas" tabindex="0" style="display:block;width:100%;height:100%;touch-action:none;outline:none"
        @pointerdown="onDown" @pointermove="onMove" @pointerup="onUp" @pointerleave="onLeave" @contextmenu="onMenu" @wheel.prevent="onWheel"></canvas>
      <div ref="status" style="position:absolute;left:10px;bottom:8px;padding:4px 8px;border-radius:5px;background:rgba(9,19,29,.86);color:#b9ccda;font-size:12px;pointer-events:none"></div>
      <div ref="hint" style="position:absolute;right:10px;bottom:8px;padding:4px 8px;border-radius:5px;background:rgba(9,19,29,.86);color:#7f97ab;font-size:11px;pointer-events:none">{{ (strings && strings.hint) || 'Wheel: zoom · drag: pan · hold H: hide DXF' }}</div>
      <div v-if="message" style="position:absolute;inset:0;display:grid;place-items:center;color:#96aabe;font-size:14px;pointer-events:none">{{ message }}</div>
    </div>
  `,
  props: {
    payloadUrl: String,
    comparePayloadUrl: String,
    imageUrl: String,
    imageBounds: Array,
    imageOpacity: Number,
    dxfOpacity: Number,
    compareOpacity: Number,
    hiddenLayers: Array,
    tool: String,
    background: Array,
    strings: Object,
    // AI assistant (all off unless the page enables them): click picking and highlight overlays in world units.
    pickEnabled: Boolean,
    markMode: Boolean,
    selectionOverlay: Array,
    previewOverlay: Array,
  },
  data() {
    return { message: "" };
  },
  mounted() {
    this.view = { k: 1, ox: 0, oy: 0, fitted: false };
    this.layers = [];
    this.compareLayers = [];
    this.hideDxf = false;
    this.drag = null;
    this.measurePoints = [];
    this.frameRequested = false;
    this.stampFrame = 0;
    this.img = new Image();
    this.img.onload = () => this.requestDraw();
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(this.$el);
    this.keyDown = (event) => {
      if ((event.key === "h" || event.key === "H") && !this.isTyping(event) && !this.hideDxf) {
        this.hideDxf = true;
        this.requestDraw();
      }
    };
    this.keyUp = (event) => {
      if ((event.key === "h" || event.key === "H") && this.hideDxf) {
        this.hideDxf = false;
        this.requestDraw();
      }
    };
    this.blur = () => {
      if (this.hideDxf) {
        this.hideDxf = false;
        this.requestDraw();
      }
    };
    window.addEventListener("keydown", this.keyDown);
    window.addEventListener("keyup", this.keyUp);
    window.addEventListener("blur", this.blur);
    this.resize();
    this.loadImage();
    this.loadPayload();
    this.loadComparePayload();
  },
  unmounted() {
    if (this.observer) this.observer.disconnect();
    window.removeEventListener("keydown", this.keyDown);
    window.removeEventListener("keyup", this.keyUp);
    window.removeEventListener("blur", this.blur);
  },
  watch: {
    payloadUrl(url, before) {
      // the same plan with an assistant request switched off / on: the user compares, so the view must not move
      const plan = (value) => (value || "").replace(/&without=[^&]*/, "");
      if (plan(url) !== plan(before)) this.view.fitted = false;
      this.measurePoints = [];
      this.loadPayload();
    },
    comparePayloadUrl() {
      this.loadComparePayload();
    },
    imageUrl() {
      this.loadImage();
    },
    imageBounds() {
      this.requestDraw();
    },
    imageOpacity() {
      this.requestDraw();
    },
    dxfOpacity() {
      this.requestDraw();
    },
    compareOpacity() {
      this.requestDraw();
    },
    hiddenLayers() {
      this.requestDraw();
    },
    background() {
      this.requestDraw();
    },
    selectionOverlay() {
      this.requestDraw();
    },
    previewOverlay() {
      this.requestDraw();
    },
    markMode() {
      this.$refs.canvas.style.cursor = this.markMode || this.tool === "measure" ? "crosshair" : "grab";
    },
    tool() {
      this.measurePoints = [];
      this.$refs.canvas.style.cursor = this.tool === "measure" ? "crosshair" : "grab";
      this.requestDraw();
    },
  },
  methods: {
    isTyping(event) {
      const target = event.target;
      if (!target) return false;
      const tag = (target.tagName || "").toLowerCase();
      return tag === "input" || tag === "textarea" || target.isContentEditable;
    },
    absoluteUrl(url) {
      return (url.startsWith("/") ? window.path_prefix || "" : "") + url;
    },
    loadImage() {
      if (!this.imageUrl) {
        this.img.removeAttribute("src");
        this.requestDraw();
        return;
      }
      this.img.src = this.absoluteUrl(this.imageUrl);
    },
    async loadPayload() {
      // comparing with / without a request keeps the drawing until the other one is there
      const compared = this.view.fitted && this.layers.length > 0 && /&without=/.test(`${this.payloadUrl}${this.shownUrl || ""}`);
      if (!compared) this.layers = [];
      if (!this.payloadUrl) {
        this.message = (this.strings && this.strings.no_preview) || "No cached DXF preview.";
        this.requestDraw();
        return;
      }
      if (!compared) this.message = (this.strings && this.strings.loading) || "Loading cached DXF preview...";
      const url = this.payloadUrl;
      try {
        const response = await fetch(this.absoluteUrl(url), { cache: "no-store" });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const payload = await response.json();
        if (url !== this.payloadUrl) return;
        this.prepare(payload, "layers");
        this.shownUrl = url;
        this.message = "";
        let entities = 0;
        for (const layer of this.layers) entities += layer.entities.length;
        this.$emit("loaded", { entities, layers: this.layers.length });
      } catch (error) {
        if (url !== this.payloadUrl) return;
        if (compared) this.$emit("without_failed", {});
        else this.message = ((this.strings && this.strings.load_failed) || "Could not load the cached DXF preview ({error}).").replace("{error}", error.message);
      }
      if (!this.view.fitted) this.fit();
      this.requestDraw();
    },
    async loadComparePayload() {
      this.compareLayers = [];
      if (!this.comparePayloadUrl) {
        this.requestDraw();
        return;
      }
      const url = this.comparePayloadUrl;
      try {
        const response = await fetch(this.absoluteUrl(url), { cache: "no-store" });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const payload = await response.json();
        if (url !== this.comparePayloadUrl) return;
        this.prepare(payload, "compareLayers");
      } catch (error) {
        this.compareLayers = [];
      }
      this.requestDraw();
    },
    prepare(payload, target) {
      if (target === "layers") this.backgroundBounds = payload.background_bounds;
      this[target] = Object.entries(payload.layers || {}).map(([name, layer]) => ({
        name,
        color: `rgb(${layer.color[0]},${layer.color[1]},${layer.color[2]})`,
        entities: layer.entities || [],
        bounds: layer.bounds,
        cellSize: layer.cell_size,
        grid: layer.grid || {},
        stamps: new Uint32Array((layer.entities || []).length),
        fullPath: null,
        cellPath: null,
        cellKey: "",
        markers: (layer.entities || []).filter((entity) => entity.type === "point"),
        texts: (layer.entities || []).filter((entity) => entity.type === "text"),
      }));
    },
    resize() {
      const canvas = this.$refs.canvas;
      if (!canvas) return;
      // the canvas box (inside the 1 px border of $el) is what eventPoint() measures and what the bitmap is shown in
      const rect = canvas.getBoundingClientRect();
      const ratio = window.devicePixelRatio || 1;
      const oldWidth = this.cssWidth;
      const oldHeight = this.cssHeight;
      canvas.width = Math.max(1, Math.round(rect.width * ratio));
      canvas.height = Math.max(1, Math.round(rect.height * ratio));
      this.ratio = ratio;
      this.cssWidth = rect.width;
      this.cssHeight = rect.height;
      if (!this.view.fitted || !this.view.userMoved) this.fit();
      else if (oldWidth && oldHeight) {
        // keep the world point at the view centre fixed when the container changes size
        this.view.ox += (rect.width - oldWidth) / 2;
        this.view.oy += (rect.height - oldHeight) / 2;
      }
      this.requestDraw();
    },
    fit() {
      if (!this.cssWidth || !this.cssHeight) return;
      const b = this.backgroundBounds || this.imageBounds || [0, 0, 1, 1];
      const spanX = Math.max(1e-3, b[2] - b[0]);
      const spanY = Math.max(1e-3, b[3] - b[1]);
      const k = 0.94 * Math.min(this.cssWidth / spanX, this.cssHeight / spanY);
      this.view.k = k;
      this.view.ox = (this.cssWidth - spanX * k) / 2 - b[0] * k;
      this.view.oy = (this.cssHeight + spanY * k) / 2 + b[1] * k;
      this.view.fitted = true;
      this.view.userMoved = false;
      this.requestDraw();
    },
    focusOn([x0, y0, x1, y1]) {
      if (!this.cssWidth || !this.cssHeight) return;
      const span = Math.max(4, 3 * Math.max(x1 - x0, y1 - y0)); // world units: the place with its surroundings
      this.view.k = Math.min(this.cssWidth, this.cssHeight) / span;
      this.view.ox = this.cssWidth / 2 - ((x0 + x1) / 2) * this.view.k;
      this.view.oy = this.cssHeight / 2 + ((y0 + y1) / 2) * this.view.k;
      this.view.fitted = true;
      this.view.userMoved = true;
      this.requestDraw();
    },
    toWorld(x, y) {
      return [(x - this.view.ox) / this.view.k, (this.view.oy - y) / this.view.k];
    },
    toScreen(wx, wy) {
      return [this.view.ox + wx * this.view.k, this.view.oy - wy * this.view.k];
    },
    eventPoint(event) {
      const rect = this.$refs.canvas.getBoundingClientRect();
      return [event.clientX - rect.left, event.clientY - rect.top];
    },
    viewport() {
      const [x0, y1] = this.toWorld(0, 0);
      const [x1, y0] = this.toWorld(this.cssWidth || 0, this.cssHeight || 0);
      return [x0, y0, x1, y1];
    },
    appendEntity(path, entity) {
      const type = entity.type;
      if (type === "line") {
        path.moveTo(entity.start[0], entity.start[1]);
        path.lineTo(entity.end[0], entity.end[1]);
      } else if (type === "polyline" || type === "polyline3d") {
        const rings = [entity.points || [], ...(entity.holes || [])];
        rings.forEach((ring, index) => {
          if (ring.length < 2) return;
          path.moveTo(ring[0][0], ring[0][1]);
          for (let i = 1; i < ring.length; i += 1) path.lineTo(ring[i][0], ring[i][1]);
          if (index > 0 || entity.closed) path.closePath();
        });
      } else if (type === "circle") {
        const [cx, cy] = entity.center;
        path.moveTo(cx + entity.radius, cy);
        path.arc(cx, cy, entity.radius, 0, Math.PI * 2);
      } else if (type === "arc") {
        const [cx, cy] = entity.center;
        const start = (Number(entity.start_angle) * Math.PI) / 180;
        const end = (Number(entity.end_angle) * Math.PI) / 180;
        path.moveTo(cx + entity.radius * Math.cos(start), cy + entity.radius * Math.sin(start));
        path.arc(cx, cy, entity.radius, start, end, false);
      } else if (type === "insert") {
        const [px, py] = entity.point;
        const angle = (Number(entity.rotation || 0) * Math.PI) / 180;
        const sx = Number(entity.xscale || 1);
        const sy = Number(entity.yscale || 1);
        const cos = Math.cos(angle);
        const sin = Math.sin(angle);
        const corners = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([u, v]) => [px + u * sx * cos - v * sy * sin, py + u * sx * sin + v * sy * cos]);
        path.moveTo(corners[0][0], corners[0][1]);
        for (let i = 1; i < 4; i += 1) path.lineTo(corners[i][0], corners[i][1]);
        path.closePath();
      }
    },
    layerPath(layer, viewport) {
      if (!layer.bounds || !layer.cellSize) return null;
      const [left, bottom, right, top] = layer.bounds;
      const [vx0, vy0, vx1, vy1] = viewport;
      if (vx1 < left || vx0 > right || vy1 < bottom || vy0 > top) return null;
      const size = layer.cellSize;
      const lastCellX = Math.floor((right - left) / size);
      const lastCellY = Math.floor((top - bottom) / size);
      const firstX = Math.max(0, Math.floor((vx0 - left) / size));
      const lastX = Math.min(lastCellX, Math.floor((vx1 - left) / size));
      const firstY = Math.max(0, Math.floor((vy0 - bottom) / size));
      const lastY = Math.min(lastCellY, Math.floor((vy1 - bottom) / size));
      const visibleCells = (lastX - firstX + 1) * (lastY - firstY + 1);
      const totalCells = (lastCellX + 1) * (lastCellY + 1);
      if (visibleCells >= totalCells * 0.6) {
        if (!layer.fullPath) {
          layer.fullPath = new Path2D();
          for (const entity of layer.entities) this.appendEntity(layer.fullPath, entity);
        }
        return layer.fullPath;
      }
      const key = `${firstX}:${lastX}:${firstY}:${lastY}`;
      if (layer.cellKey === key && layer.cellPath) return layer.cellPath;
      this.stampFrame += 1;
      const stamp = this.stampFrame;
      const path = new Path2D();
      for (let x = firstX; x <= lastX; x += 1) {
        for (let y = firstY; y <= lastY; y += 1) {
          const indices = layer.grid[`${x}:${y}`];
          if (!indices) continue;
          for (const index of indices) {
            if (layer.stamps[index] === stamp) continue;
            layer.stamps[index] = stamp;
            this.appendEntity(path, layer.entities[index]);
          }
        }
      }
      layer.cellKey = key;
      layer.cellPath = path;
      return path;
    },
    requestDraw() {
      if (this.frameRequested) return;
      this.frameRequested = true;
      window.requestAnimationFrame(() => {
        this.frameRequested = false;
        this.draw();
      });
    },
    draw() {
      const canvas = this.$refs.canvas;
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      const ratio = this.ratio || 1;
      const bg = this.background && this.background.length === 3 ? this.background : [30, 34, 38];
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.globalAlpha = 1;
      ctx.fillStyle = `rgb(${bg[0]},${bg[1]},${bg[2]})`;
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      const imageOpacity = Math.max(0, Math.min(1, Number(this.imageOpacity ?? 1)));
      const dxfOpacity = Math.max(0, Math.min(1, Number(this.dxfOpacity ?? 1)));
      if (this.imageUrl && this.img.complete && this.img.naturalWidth && imageOpacity > 0) {
        const b = this.imageBounds || this.backgroundBounds;
        const [x0, y0] = this.toScreen(b[0], b[3]);
        const [x1, y1] = this.toScreen(b[2], b[1]);
        ctx.globalAlpha = imageOpacity;
        ctx.imageSmoothingEnabled = (x1 - x0) < this.img.naturalWidth * 2;
        ctx.drawImage(this.img, x0, y0, x1 - x0, y1 - y0);
      }
      if (!this.hideDxf) {
        const hidden = new Set(this.hiddenLayers || []);
        const viewport = this.viewport();
        this.drawLayers(ctx, this.layers, dxfOpacity, hidden, viewport, ratio);
        this.drawLayers(ctx, this.compareLayers, Math.max(0, Math.min(1, Number(this.compareOpacity ?? 1))), hidden, viewport, ratio);
      }
      ctx.globalAlpha = 1;
      if ((this.previewOverlay && this.previewOverlay.length) || (this.selectionOverlay && this.selectionOverlay.length)) {
        this.drawOverlays(ctx);
      }
      if (this.markRect) {
        const [[ax, ay], [bx, by]] = this.markRect.map(([x, y]) => this.toScreen(x, y));
        ctx.strokeStyle = "#ff6ad5";
        ctx.fillStyle = "rgba(255,106,213,.2)";
        ctx.lineWidth = 2;
        ctx.fillRect(ax, ay, bx - ax, by - ay);
        ctx.strokeRect(ax, ay, bx - ax, by - ay);
      }
      if (this.measurePoints.length) {
        ctx.strokeStyle = "#ffd23f";
        ctx.fillStyle = "#ffd23f";
        ctx.lineWidth = 2;
        ctx.font = "12px sans-serif";
        const screen = this.measurePoints.map(([x, y]) => this.toScreen(x, y));
        ctx.beginPath();
        screen.forEach(([x, y], index) => (index ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
        ctx.stroke();
        for (const [x, y] of screen) {
          ctx.beginPath();
          ctx.arc(x, y, 4, 0, Math.PI * 2);
          ctx.fill();
        }
        if (this.measurePoints.length === 2) {
          const [p1, p2] = this.measurePoints;
          const distance = Math.hypot(p2[0] - p1[0], p2[1] - p1[1]);
          ctx.fillText(`${distance.toFixed(3)} m`, (screen[0][0] + screen[1][0]) / 2 + 6, (screen[0][1] + screen[1][1]) / 2 - 6);
        }
      }
    },
    overlayRing(ctx, ring) {
      if (!Array.isArray(ring) || ring.length < 2) return false;
      ctx.beginPath();
      ring.forEach((point, index) => {
        const [sx, sy] = this.toScreen(Number(point[0]), Number(point[1]));
        if (index) ctx.lineTo(sx, sy);
        else ctx.moveTo(sx, sy);
      });
      ctx.closePath();
      return true;
    },
    drawOverlays(ctx) {
      // Assistant preview: added green, removed red, moved / modified amber; "before" dashed, "after" solid.
      // The selection is drawn first so the preview colours stay visible on selected elements.
      const colors = { added: "#4bc692", removed: "#ef6b73", moved: "#ffb74d", modified: "#ffb74d" };
      const fills = { added: "rgba(75,198,146,.22)", removed: "rgba(239,107,115,.20)", moved: "rgba(255,183,77,.22)", modified: "rgba(255,183,77,.22)" };
      ctx.save();
      ctx.lineJoin = "round";
      ctx.setLineDash([]);
      for (const item of this.selectionOverlay || []) {
        if (!item) continue;
        const color = item.color || "#26b7ef";
        if (item.ring && this.overlayRing(ctx, item.ring)) {
          ctx.fillStyle = `${color}33`;
          ctx.fill();
          ctx.lineWidth = 3;
          ctx.strokeStyle = color;
          ctx.stroke();
        } else if (item.label) {
          continue; // numbers are drawn last, above every outline
        } else if (Array.isArray(item.point) && item.point.length >= 2) {
          const [sx, sy] = this.toScreen(Number(item.point[0]), Number(item.point[1]));
          ctx.lineWidth = 2;
          ctx.strokeStyle = color;
          ctx.fillStyle = `${color}59`;
          ctx.beginPath();
          ctx.arc(sx, sy, 7, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(sx - 11, sy);
          ctx.lineTo(sx + 11, sy);
          ctx.moveTo(sx, sy - 11);
          ctx.lineTo(sx, sy + 11);
          ctx.stroke();
        }
      }
      for (const item of this.previewOverlay || []) {
        if (!item) continue;
        const change = colors[item.change] ? item.change : "modified";
        if (item.before && this.overlayRing(ctx, item.before)) {
          ctx.setLineDash([6, 4]);
          ctx.lineWidth = 2;
          ctx.strokeStyle = change === "removed" ? colors.removed : "#9aa7b3";
          if (change === "removed") {
            ctx.fillStyle = fills.removed;
            ctx.fill();
          }
          ctx.stroke();
        }
        if (item.after && this.overlayRing(ctx, item.after)) {
          ctx.setLineDash([]);
          ctx.lineWidth = 3;
          ctx.fillStyle = fills[change];
          ctx.fill();
          ctx.strokeStyle = colors[change];
          ctx.stroke();
        }
      }
      ctx.setLineDash([]);
      for (const item of this.selectionOverlay || []) {
        if (!item || !item.label) continue;
        const [px, sy] = this.toScreen(Number(item.point[0]), Number(item.point[1]));
        const sx = px + 22 * Number(item.shift || 0); // several requests at the same place stand side by side
        ctx.beginPath();
        ctx.arc(sx, sy, 10, 0, Math.PI * 2);
        ctx.fillStyle = "#07131d";
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = item.color || "#26b7ef";
        ctx.stroke();
        ctx.fillStyle = "#ffffff";
        ctx.font = "bold 11px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(item.label), sx, sy);
      }
      ctx.restore();
    },
    drawLayers(ctx, layers, opacity, hidden, viewport, ratio) {
      if (opacity <= 0 || !layers.length) return;
      ctx.globalAlpha = opacity;
      for (const layer of layers) {
        if (hidden.has(layer.name)) continue;
        const path = this.layerPath(layer, viewport);
        if (path) {
          ctx.save();
          ctx.setTransform(ratio * this.view.k, 0, 0, -ratio * this.view.k, ratio * this.view.ox, ratio * this.view.oy);
          ctx.lineWidth = 1.25 / this.view.k;
          ctx.strokeStyle = layer.color;
          ctx.stroke(path);
          ctx.restore();
        }
        if (layer.markers.length) {
          ctx.strokeStyle = layer.color;
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          for (const entity of layer.markers) {
            const [sx, sy] = this.toScreen(entity.point[0], entity.point[1]);
            if (sx < -5 || sy < -5 || sx > this.cssWidth + 5 || sy > this.cssHeight + 5) continue;
            ctx.moveTo(sx - 4, sy);
            ctx.lineTo(sx + 4, sy);
            ctx.moveTo(sx, sy - 4);
            ctx.lineTo(sx, sy + 4);
          }
          ctx.stroke();
        }
        if (layer.texts && layer.texts.length) {
          ctx.fillStyle = layer.color;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          for (const entity of layer.texts) {
            const pt = entity.point || [0, 0];
            const [sx, sy] = this.toScreen(pt[0], pt[1]);
            if (sx < -50 || sy < -50 || sx > this.cssWidth + 50 || sy > this.cssHeight + 50) continue;
            const fontSize = Math.max(6, Math.round(Number(entity.height || 0.12) * this.view.k));
            const rotation = (Number(entity.rotation || 0) * Math.PI) / 180;
            ctx.save();
            ctx.translate(sx, sy);
            if (rotation) ctx.rotate(-rotation);
            ctx.font = `${fontSize}px sans-serif`;
            ctx.fillText(String(entity.text || ""), 0, 0);
            ctx.restore();
          }
        }
      }
    },
    onDown(event) {
      // mark mode ("something is missing here"): the left button draws a rectangle, the middle / right button pans
      const marking = this.pickEnabled && this.markMode && this.tool !== "measure";
      if (event.button !== 0 && !marking) return;
      // measure before focusing, and never let focus() scroll the page: the canvas is often taller than the window and
      // a scroll between pointerdown and the coordinate read shifted measure / pick points by the scrolled distance
      const [x, y] = this.eventPoint(event);
      this.$refs.canvas.focus({ preventScroll: true });
      if (this.tool === "measure") {
        if (this.measurePoints.length >= 2) this.measurePoints = [];
        this.measurePoints.push(this.toWorld(x, y));
        if (this.measurePoints.length === 2) {
          const [p1, p2] = this.measurePoints;
          this.$emit("measure", { p1, p2, distance: Math.hypot(p2[0] - p1[0], p2[1] - p1[1]) });
        }
        this.requestDraw();
        return;
      }
      this.$refs.canvas.setPointerCapture(event.pointerId);
      this.drag = { x, y, ox: this.view.ox, oy: this.view.oy, t: performance.now(), moved: 0,
        cx: event.clientX, cy: event.clientY, world: this.toWorld(x, y), mark: marking && event.button === 0 };
      if (this.drag.mark) return;
      this.view.userMoved = true;
      this.$refs.canvas.style.cursor = "grabbing";
    },
    onMove(event) {
      const [x, y] = this.eventPoint(event);
      const [wx, wy] = this.toWorld(x, y);
      this.$refs.status.textContent = `X ${wx.toFixed(3)} m · Y ${wy.toFixed(3)} m`;
      if (this.drag) {
        this.drag.moved = Math.max(this.drag.moved || 0, Math.hypot(event.clientX - this.drag.cx, event.clientY - this.drag.cy));
        if (this.drag.mark) {
          this.markRect = this.drag.moved < 4 ? null : [this.drag.world, [wx, wy]];
          this.requestDraw();
          return;
        }
        this.view.ox = this.drag.ox + (x - this.drag.x);
        this.view.oy = this.drag.oy + (y - this.drag.y);
        this.requestDraw();
      }
    },
    onUp(event) {
      if (this.pickEnabled && this.drag && event.button === 0) {
        // a short click without dragging selects (AI assistant); a drag stays a pan.  The pick uses the world point
        // under the pointer at pointerdown (client-space movement test), so a page scroll in between cannot shift it.
        const moved = Math.max(this.drag.moved || 0, Math.hypot(event.clientX - this.drag.cx, event.clientY - this.drag.cy));
        const area = this.drag.mark && moved >= 4; // a dragged rectangle while marking
        if (area || (moved < 4 && performance.now() - this.drag.t < 400)) {
          const [wx, wy] = this.drag.world;
          const [x2, y2] = area ? this.toWorld(...this.eventPoint(event)) : [];
          this.$emit("pick", { x: wx, y: wy, ...(area && { x2, y2 }), ctrl: !area && !!(event.ctrlKey || event.metaKey) });
        }
      }
      if (this.drag && this.$refs.canvas.hasPointerCapture(event.pointerId)) {
        this.$refs.canvas.releasePointerCapture(event.pointerId);
      }
      this.drag = null;
      if (this.markRect) {
        this.markRect = null;
        this.requestDraw();
      }
      this.$refs.canvas.style.cursor = this.tool === "measure" || this.markMode ? "crosshair" : "grab";
    },
    onMenu(event) {
      if (this.markMode) event.preventDefault(); // the right button pans while marking
    },
    onLeave() {
      if (!this.drag) this.$refs.status.textContent = "";
    },
    onWheel(event) {
      const [x, y] = this.eventPoint(event);
      const factor = Math.exp(-event.deltaY * 0.0015);
      const k = Math.min(1e6, Math.max(1e-5, this.view.k * factor));
      const [wx, wy] = this.toWorld(x, y);
      this.view.userMoved = true;
      this.view.k = k;
      this.view.ox = x - wx * k;
      this.view.oy = y + wy * k;
      this.requestDraw();
    },
  },
};
