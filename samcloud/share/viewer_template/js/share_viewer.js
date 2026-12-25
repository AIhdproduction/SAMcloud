// SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
/* SAMcloud share viewer: static Potree page (RGB/class modes, class legend toggles, control point markers). */
(function () {
  "use strict";
  const byId = id => document.getElementById(id);
  const statusBox = byId("status");
  const legendBox = byId("legend");
  const markerColours = { pass: "#26b7ef", control: "#ffb020", disabled: "#6b7c8a", needs_review: "#ff5a5a",
    apriltag: "#b06cff", passpunkt: "#ff9f1a", kontrollpunkt: "#18d6e6" };
  const absolute = path => new URL(path, window.location.href).href;
  const getJson = path => fetch(absolute(path), { cache: "no-store" }).then(response => {
    if (!response.ok) throw new Error(path + ": " + response.status);
    return response.json();
  });
  const TEXT = {
    de: {
      cloud: "Punktwolke", points: "Punkte", all: "Alle", none: "Keine", close: "Schliessen",
      loading: "Punktwolke wird geladen …",
      loadFailed: "Punktwolke konnte nicht geladen werden ({error}). Die Seite muss über http(s) geöffnet werden.",
      legendFailed: "Legende nicht verfügbar: {error}",
      ifcFailed: "IFC-Modell konnte nicht geladen werden ({error})",
      unreachable: "Datei nicht erreichbar",
      noMarkers: "Keine Passpunkte vorhanden",
      reduced: "Darstellungsfehler – Punktdichte reduziert",
      contextLost: "Grafikkontext verloren – wird wiederhergestellt",
      contextRestored: "Grafikkontext wiederhergestellt – Punktdichte reduziert"
    },
    en: {
      cloud: "Point cloud", points: "points", all: "All", none: "None", close: "Close",
      loading: "Loading point cloud …",
      loadFailed: "The point cloud could not be loaded ({error}). The page must be opened over http(s).",
      legendFailed: "Legend not available: {error}",
      ifcFailed: "Could not load the IFC model ({error})",
      unreachable: "file not reachable",
      noMarkers: "No control points available",
      reduced: "Display error – point density reduced",
      contextLost: "Graphics context lost – restoring it",
      contextRestored: "Graphics context restored – point density reduced"
    }
  };

  /* Touch navigation (own controller; Potree's bundled handlers are blocked in the capture phase):
     1 finger = orbit around the pivot, 2 fingers = pinch zoom towards the pinch centre + parallel pan,
     double tap = zoom to the tapped point. Only listeners on the render area call preventDefault, so the
     toolbar and legend (siblings of the area) keep their normal tap and scroll behaviour. */
  function installTouchControls(viewer, area, onTouch) {
    const view = () => viewer.scene.view;
    const state = { span: 0, pivot: null, anchor: null, points: null, lastTap: null, moved: 0, startTime: 0 };
    const read = event => Array.from(event.touches).map(t => ({ x: t.clientX, y: t.clientY }));
    const info = points => {
      const cx = points.reduce((s, p) => s + p.x, 0) / points.length;
      const cy = points.reduce((s, p) => s + p.y, 0) / points.length;
      const dist = points.length > 1 ? Math.hypot(points[0].x - points[1].x, points[0].y - points[1].y) : 0;
      return { cx, cy, dist };
    };
    const stopMotion = () => {
      try { viewer.earthControls.stop(); viewer.earthControls.stopTweens(); } catch (_error) { /* optional */ }
      try { if (window.TWEEN) window.TWEEN.removeAll(); } catch (_error) { /* optional */ }
    };
    const pixelsToWorld = () => {
      const rect = area.getBoundingClientRect();
      const fov = (viewer.getFOV ? viewer.getFOV() : 60) * Math.PI / 180;
      return 2 * (state.span || view().radius) * Math.tan(fov / 2) / Math.max(rect.height, 1);
    };
    /* Verified call: canvas-relative pixels as THREE.Vector2, active camera, viewer, point clouds. */
    const flags = window.samcloudShareFlags = window.samcloudShareFlags || { pickingDisabled: false };
    const pickAt = (x, y) => {
      if (flags.pickingDisabled) return null;
      try {
        const canvas = viewer.renderer && viewer.renderer.domElement;
        const rect = (canvas && canvas.getBoundingClientRect ? canvas : area).getBoundingClientRect();
        const mouse = typeof THREE !== "undefined" && THREE.Vector2 ? new THREE.Vector2(x - rect.left, y - rect.top)
          : { x: x - rect.left, y: y - rect.top };
        const hit = Potree.Utils.getMousePointCloudIntersection(mouse, viewer.scene.getActiveCamera(), viewer,
          viewer.scene.pointclouds);
        return hit && hit.location ? hit.location.clone() : null;
      } catch (error) {
        /* e.g. the pick shader cannot compile on this GPU: never pick again, pivot falls back to node/bbox centres */
        state.pickError = String(error);
        flags.pickingDisabled = true;
        if (window.samcloudShareRobust && window.samcloudShareRobust.record) window.samcloudShareRobust.record("pick", error);
        return null;
      }
    };
    const vectorOf = (x, y, z) => view().position.clone().set(x, y, z);
    /* centre of the loaded octree nodes weighted by point count (follows the real data, not a loose octree cube) */
    const nodeCentre = () => {
      try {
        let sum = [0, 0, 0];
        let weight = 0;
        const info = { nodes: 0, withBox: 0, counted: 0 };
        for (const pc of viewer.scene.pointclouds) {
          pc.updateMatrixWorld && pc.updateMatrixWorld(true);
          for (const node of pc.visibleNodes || []) {
            info.nodes += 1;
            const geometry = node.geometryNode || {};
            let box = null;
            let matrix = pc.matrixWorld;
            if (node.getBoundingBox) box = node.getBoundingBox();
            box = box || node.boundingBox || geometry.boundingBox;
            if (!box && node.sceneNode && node.sceneNode.boundingBox) {  // already in the scene node's frame
              box = node.sceneNode.boundingBox;
              node.sceneNode.updateMatrixWorld && node.sceneNode.updateMatrixWorld(true);
              matrix = node.sceneNode.matrixWorld;
            }
            if (!box) continue;
            info.withBox += 1;
            let count = Number((node.getNumPoints ? node.getNumPoints() : 0) || node.numPoints || geometry.numPoints || 0);
            if (!(count > 0)) count = 1;  // size unknown (still -1 while loading): unweighted
            else info.counted += 1;
            const world = box.clone().applyMatrix4(matrix);
            sum = [sum[0] + count * (world.min.x + world.max.x) / 2, sum[1] + count * (world.min.y + world.max.y) / 2,
              sum[2] + count * (world.min.z + world.max.z) / 2];
            weight += count;
          }
        }
        state.nodeInfo = info;
        state.nodeWeight = weight;
        return weight > 0 ? vectorOf(sum[0] / weight, sum[1] / weight, sum[2] / weight) : null;
      } catch (error) { state.nodeError = String(error); return null; }
    };
    /* last resort: tight bounding box (else bounding box) of the clouds */
    const cloudCentre = () => {
      try {
        let box = null;
        const pc = viewer.scene.pointclouds[0];
        if (pc && pc.pcoGeometry && pc.pcoGeometry.tightBoundingBox) {
          box = pc.pcoGeometry.tightBoundingBox.clone().applyMatrix4(pc.matrixWorld);
        }
        box = box || viewer.getBoundingBox(viewer.scene.pointclouds);
        if (!box || !box.min || !box.max) return null;
        return vectorOf((box.min.x + box.max.x) / 2, (box.min.y + box.max.y) / 2, (box.min.z + box.max.z) / 2);
      } catch (_error) { return null; }
    };
    /* pick on a coarse grid, nearest to the screen centre first (the toolbar may hide the middle of the cloud) */
    const gridPick = () => {
      const rect = area.getBoundingClientRect();
      const cells = [];
      for (let i = 0; i < 7; i++) {
        for (let j = 0; j < 7; j++) cells.push([(i + 0.5) / 7, (j + 0.5) / 7]);
      }
      cells.sort((p, q) => Math.hypot(p[0] - 0.5, p[1] - 0.5) - Math.hypot(q[0] - 0.5, q[1] - 0.5));
      for (const [u, w] of cells) {
        const hit = pickAt(rect.left + u * rect.width, rect.top + w * rect.height);
        if (hit) return hit;
      }
      return null;
    };
    /* Pivot from the DATA: pick at the screen centre, else under the finger, else the bounding-box centre; the view
       radius is then the real distance to it (the fit may leave a meaningless radius). If the pivot is far off the
       view axis the camera turns to it so it stays on screen. */
    const determinePivot = (fingerX, fingerY) => {
      const v = view();
      const rect = area.getBoundingClientRect();
      const startPitch = v.pitch;
      const candidates = [
        () => pickAt(rect.left + rect.width / 2, rect.top + rect.height / 2),
        gridPick,
        () => (fingerX === undefined ? null : pickAt(fingerX, fingerY)),
        nodeCentre,
        cloudCentre,
      ];
      /* A pivot is only usable when it is in front of a camera that looks down: a pivot above the camera would flip
         the pitch to positive (view into empty space), so such candidates are discarded for the next fallback. */
      const usable = pivot => {
        if (!pivot || !(pivot.distanceTo(v.position) > 0.05)) return false;
        return !(startPitch < 0 && pivot.z >= v.position.z);
      };
      for (const candidate of candidates) {
        const picked = candidate();
        if (!usable(picked)) continue;
        /* The camera never turns here (a lookAt after a pan snapped the view back to the data centre): the pivot is
           the point of the data projected onto the current view axis, at the real depth of the data. */
        const depth = v.direction.clone().dot(picked.clone().sub(v.position));
        if (!(depth > 0.05)) continue;
        const pivot = v.position.clone().add(v.direction.clone().multiplyScalar(depth));
        v.radius = depth;
        return pivot;
      }
      return v.getPivot();
    };
    const livePivot = () => view().getPivot();
    const MAX_PITCH = Math.PI / 2 - 0.05;
    /* Orbit: the camera is moved back onto the sphere of ``radius`` around the pivot determined at touchstart. */
    const orbit = (dx, dy) => {
      const v = view();
      const pivot = state.pivot || livePivot();
      v.yaw -= dx * 0.006;
      v.pitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, v.pitch - dy * 0.006));
      v.position.copy(pivot).sub(v.direction.clone().multiplyScalar(v.radius));
    };
    /* Pinch: scale the camera position (and radius) about the anchor, then pan with the centre movement. */
    const zoomAndPan = (previous, current) => {
      const v = view();
      const scale = pixelsToWorld();
      if (previous.dist > 0 && current.dist > 0) {
        const factor = Math.min(Math.max(previous.dist / current.dist, 0.5), 2);
        if (v.radius * factor > 0.05) {
          const anchor = state.anchor || livePivot();
          v.position.sub(anchor).multiplyScalar(factor).add(anchor);
          v.radius *= factor;
          state.span = (state.span || v.radius) * factor;
        }
      }
      const beforePan = v.position.clone();
      v.pan(-(current.cx - previous.cx) * scale, (current.cy - previous.cy) * scale);
      /* the pan moves the pivot and the anchor with the camera: a following one-finger orbit must start HERE */
      const moved = v.position.clone().sub(beforePan);
      if (state.anchor) state.anchor.add(moved);
      state.pivot = livePivot();
    };
    const doubleTap = (x, y) => {
      const rect = area.getBoundingClientRect();
      const mouse = { x: x - rect.left, y: y - rect.top };
      try {
        if (flags.pickingDisabled) throw new Error("picking disabled");
        const before = view().position.clone();
        viewer.earthControls.zoomToLocation(mouse);
        if (before.equals(view().position) && !viewer.earthControls.tweens.length) throw new Error("no hit");
      } catch (_error) {
        view().radius = Math.max(view().radius * 0.5, 0.05);
        const pivot = view().getPivot();
        view().position.copy(pivot).sub(view().direction.multiplyScalar(view().radius));
      }
    };
    const guard = handler => event => {
      event.preventDefault();
      event.stopPropagation();
      handler(event);
    };
    const options = { passive: false, capture: true };
    area.addEventListener("touchstart", guard(event => {
      stopMotion();
      if (onTouch) onTouch();
      state.points = read(event);
      state.residual = false;
      const centre = info(state.points);
      state.pivot = determinePivot(centre.cx, centre.cy);  // from the data, not from a possibly meaningless radius
      state.span = view().position.distanceTo(state.pivot);
      state.anchor = event.touches.length === 2 ? (pickAt(centre.cx, centre.cy) || state.pivot) : null;
      if (state.anchor) state.span = view().position.distanceTo(state.anchor);
      if (event.touches.length === 1) { state.moved = 0; state.startTime = Date.now(); }
      else state.moved = Infinity;
    }), options);
    area.addEventListener("touchmove", guard(event => {
      const current = read(event);
      const previous = state.points;
      state.points = current;
      if (state.residual) return;  // remaining finger of a two-finger gesture: no accidental orbit around a stale pivot
      if (!previous || previous.length !== current.length || !current.length) return;
      if (current.length === 1) {
        const dx = current[0].x - previous[0].x;
        const dy = current[0].y - previous[0].y;
        state.moved += Math.hypot(dx, dy);
        orbit(dx, dy);
      } else {
        state.moved = Infinity;
        zoomAndPan(info(previous), info(current));
      }
    }), options);
    const finish = guard(event => {
      const touch = event.changedTouches && event.changedTouches[0];
      const isTap = event.type === "touchend" && touch && event.touches.length === 0 && state.moved < 10
        && Date.now() - state.startTime < 350;
      state.residual = event.touches.length > 0 && (state.residual || (!!state.points && state.points.length > 1));
      state.points = event.touches.length ? read(event) : null;
      if (!isTap) return;
      const now = Date.now();
      const last = state.lastTap;
      if (last && now - last.time < 350 && Math.hypot(touch.clientX - last.x, touch.clientY - last.y) < 40) {
        state.lastTap = null;
        doubleTap(touch.clientX, touch.clientY);
      } else {
        state.lastTap = { time: now, x: touch.clientX, y: touch.clientY };
      }
    });
    area.addEventListener("touchend", finish, options);
    area.addEventListener("touchcancel", finish, options);
    return { orbit, zoomAndPan, doubleTap, state, determinePivot };
  }

  /* Mobile robustness: device profile, crash guard (Potree's crash page only after repeated failures), WebGL context
     loss handling and an error log with a details panel (the stock crash page shows an empty console on phones). */
  function installRobustness(viewer, hooks, win) {
    win = win || window;
    const profile = {};
    const canvas = viewer.renderer && viewer.renderer.domElement;
    const gl = viewer.renderer && viewer.renderer.getContext ? viewer.renderer.getContext() : null;
    const agent = (win.navigator && win.navigator.userAgent) || "";
    /* iPhone/iPad, including iPadOS which reports a desktop (Macintosh) user agent */
    profile.ios = /iPhone|iPad|iPod/.test(agent)
      || (((win.navigator && win.navigator.maxTouchPoints) || 0) > 1 && /Macintosh/.test(agent));
    profile.coarse = profile.ios || !!((win.matchMedia && win.matchMedia("(pointer: coarse)").matches)
      || ("ontouchstart" in win && Math.min(win.screen.width, win.screen.height) < 900));
    const flags = win.samcloudShareFlags = win.samcloudShareFlags || { pickingDisabled: false };
    const webgl2 = typeof win.WebGL2RenderingContext !== "undefined" && gl instanceof win.WebGL2RenderingContext;
    const edlSupported = !!gl && (webgl2 || !!gl.getExtension("WEBGL_depth_texture"));
    /* iOS kills tabs silently under GPU memory pressure: smaller budget there */
    profile.budget = profile.ios ? 700000 : (profile.coarse ? 1000000 : 3000000);
    /* Potree's pick shader (paraboloid point shape) writes gl_FragDepthEXT: WebGL1 without EXT_frag_depth cannot
       compile it. Picks then use the CIRCLE shape (only Potree.PointCloudOctree.pick reads PointShape.PARABOLOID). */
    profile.fragDepth = webgl2 || (!!gl && !!gl.getExtension("EXT_frag_depth"));
    if (!profile.fragDepth && win.Potree && win.Potree.PointShape) {
      try { win.Potree.PointShape.PARABOLOID = win.Potree.PointShape.CIRCLE; } catch (_error) { flags.pickingDisabled = true; }
    }
    profile.edl = !profile.coarse && edlSupported;
    viewer.setPointBudget(profile.budget);
    viewer.setEDLEnabled(profile.edl);
    if (profile.coarse && viewer.renderer.setPixelRatio) viewer.renderer.setPixelRatio(Math.min(win.devicePixelRatio || 1, 1.5));

    const errors = win.samcloudShareViewerErrors = [];
    const record = (kind, error) => {
      const message = error && error.message ? String(error.message) : String(error);
      errors.push({ kind, message, stack: error && error.stack ? String(error.stack) : "", time: new Date().toISOString() });
      if (errors.length > 50) errors.shift();
      if (hooks && hooks.errorRecorded) hooks.errorRecorded();
    };
    const reduce = () => {
      profile.budget = Math.max(250000, Math.floor(profile.budget / 2));
      viewer.setPointBudget(profile.budget);
      viewer.setEDLEnabled(false);
      profile.edl = false;
    };
    const originalCrash = viewer.onCrash.bind(viewer);
    const crashTimes = [];
    let shaderReduced = false;
    viewer.onCrash = error => {
      const now = Date.now();
      record("render", error);
      if (/could not compile shader|frag_?depth/i.test(String((error && error.message) || error))) {
        /* a shader problem is not a memory problem: stop picking, reduce the budget at most once, keep rendering */
        flags.pickingDisabled = true;
        if (!shaderReduced) { shaderReduced = true; reduce(); }
        if (hooks && hooks.notify) hooks.notify("reduced");
        return;
      }
      crashTimes.push(now);
      while (crashTimes.length && now - crashTimes[0] > 10000) crashTimes.shift();
      if (crashTimes.length >= 3) { originalCrash(error); return; }  // persistent: Potree's own crash page
      reduce();
      if (hooks && hooks.notify) hooks.notify("reduced");
    };
    /* an exception in update() would leave the animation loop unscheduled; keep it running */
    const originalUpdate = viewer.update.bind(viewer);
    viewer.update = (delta, timestamp) => {
      try { originalUpdate(delta, timestamp); } catch (error) { viewer.onCrash(error); }
    };

    if (canvas && canvas.addEventListener) {
      canvas.addEventListener("webglcontextlost", event => {
        event.preventDefault();
        record("webglcontextlost", new Error("WebGL context lost"));
        if (hooks && hooks.notify) hooks.notify("contextLost");
      }, false);
      canvas.addEventListener("webglcontextrestored", () => {
        reduce();
        if (hooks && hooks.notify) hooks.notify("contextRestored");
      }, false);
    }
    win.addEventListener("error", event => {
      if (event.error || event.message) record("window.onerror", event.error || new Error(event.message));
    });
    win.addEventListener("unhandledrejection", event => record("unhandledrejection", event.reason || new Error("rejected")));

    const debugInfo = () => {
      const lines = ["SAMcloud share viewer error details", ""];
      for (const item of errors) lines.push(`[${item.time}] ${item.kind}: ${item.message}`, item.stack, "");
      if (!errors.length) lines.push("(no errors recorded)", "");
      lines.push(`userAgent: ${win.navigator ? win.navigator.userAgent : "?"}`, `devicePixelRatio: ${win.devicePixelRatio}`,
        `canvas: ${canvas ? `${canvas.width}x${canvas.height} (css ${canvas.clientWidth}x${canvas.clientHeight})` : "?"}`,
        `mobile profile: ${profile.coarse}`, `iOS: ${profile.ios}`, `EXT_frag_depth/WebGL2: ${profile.fragDepth}`,
        `picking disabled: ${flags.pickingDisabled}`, `point budget: ${profile.budget}`,
        `EDL: ${viewer.getEDLEnabled ? viewer.getEDLEnabled() : profile.edl}`);
      if (gl) {
        const pick = name => { try { return gl.getParameter(gl[name]); } catch (_error) { return "?"; } };
        lines.push(`WebGL VERSION: ${pick("VERSION")}`, `SHADING_LANGUAGE_VERSION: ${pick("SHADING_LANGUAGE_VERSION")}`);
        try {
          const debugInfoExt = gl.getExtension("WEBGL_debug_renderer_info");
          if (debugInfoExt) {
            lines.push(`UNMASKED_RENDERER: ${gl.getParameter(debugInfoExt.UNMASKED_RENDERER_WEBGL)}`,
              `UNMASKED_VENDOR: ${gl.getParameter(debugInfoExt.UNMASKED_VENDOR_WEBGL)}`);
          }
        } catch (_error) { /* optional */ }
        lines.push(`MAX_TEXTURE_SIZE: ${pick("MAX_TEXTURE_SIZE")}`, `MAX_VERTEX_ATTRIBS: ${pick("MAX_VERTEX_ATTRIBS")}`);
        for (const name of ["EXT_frag_depth", "WEBGL_depth_texture", "OES_texture_float", "OES_element_index_uint"]) {
          let available = false;
          try { available = !!gl.getExtension(name); } catch (_error) { /* ignore */ }
          lines.push(`${name}: ${available ? "yes" : "no"}`);
        }
      }
      return lines.join("\n");
    };
    return { profile, errors, record, debugInfo, reduce, flags };
  }
  window.samcloudInstallRobustness = installRobustness;

  /* iOS Safari ignores user-scalable=no and fires gesture events for page pinch-zoom: cancel them. */
  function blockPageZoom(doc) {
    if (!doc || !doc.addEventListener) return;
    for (const type of ["gesturestart", "gesturechange", "gestureend"]) {
      doc.addEventListener(type, event => event.preventDefault(), { passive: false });
    }
  }
  window.samcloudBlockPageZoom = blockPageZoom;
  blockPageZoom(document);
  window.samcloudInstallTouchControls = installTouchControls;
  function start() {
    if (typeof Potree === "undefined" || typeof THREE === "undefined") { setTimeout(start, 100); return; }
    const language = window.SAMLanguage;
    const t = language.texts(TEXT);
    const reason = error => (error && error.message) || t("unreachable");  // file loaders report an event without a message
    let status = null;  // returns the text or element, so it can be drawn again in the other language
    const drawStatus = () => statusBox.replaceChildren(...(status ? [status()] : []));
    const setStatus = render => { status = render; drawStatus(); };
    setStatus(() => t("loading"));
    language.bind(drawStatus);
    const viewer = new Potree.Viewer(byId("potree-area"));
    const errorButton = byId("error-button");
    const errorPanel = byId("error-panel");
    const errorText = byId("error-text");
    const robust = installRobustness(viewer, {
      notify: key => setStatus(() => {
        const text = document.createElement("span");
        text.textContent = t(key) + " ";
        const close = document.createElement("button");
        close.type = "button";
        close.textContent = "\u00d7";
        close.setAttribute("aria-label", t("close"));
        close.addEventListener("click", () => setStatus(null));
        text.append(close);
        return text;
      }),
      errorRecorded: () => { errorButton.hidden = false; if (!errorPanel.hidden) errorText.textContent = robust.debugInfo(); },
    });
    window.samcloudShareRobust = robust;
    errorButton.addEventListener("click", () => { errorText.textContent = robust.debugInfo(); errorPanel.hidden = !errorPanel.hidden; });
    byId("error-close").addEventListener("click", () => { errorPanel.hidden = true; });
    byId("error-copy").addEventListener("click", () => {
      const text = robust.debugInfo();
      const fallback = () => {
        const area = document.createElement("textarea");
        area.value = text;
        document.body.append(area);
        area.select();
        try { document.execCommand("copy"); } catch (_error) { /* ignore */ }
        area.remove();
      };
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).catch(fallback);
      else fallback();
    });
    viewer.setFOV(60);
    viewer.setBackground("black");
    const earth = viewer.earthControls;
    /* left drag rotates, right drag pans (same as the SAMcloud viewer); touch input is unaffected */
    const swapButtons = handler => event => {
      const drag = event.drag;
      if (!drag) return handler(event);
      const original = drag.mouse;
      if (original === Potree.MOUSE.LEFT) drag.mouse = Potree.MOUSE.RIGHT;
      else if (original === Potree.MOUSE.RIGHT) drag.mouse = Potree.MOUSE.LEFT;
      try { return handler(event); } finally { drag.mouse = original; }
    };
    for (const type of ["drag", "drop"]) earth._listeners[type] = (earth._listeners[type] || []).map(swapButtons);
    viewer.setControls(earth);
    window.samcloudShareViewer = viewer; // for diagnostics
    window.samcloudShareTouch = installTouchControls(viewer, byId("potree-area"), () => { touched = true; });

    const scheme = { DEFAULT: { visible: true, name: "Andere", color: [0.7, 0.7, 0.7, 1.0] } };
    let cloud = null;
    let markersVisible = true;
    const markerObjects = [];
    const ifcButton = byId("ifc-button");
    const ifcPanel = byId("ifc-panel");
    let toggleIfcOverlay = null;
    let getIfcGroup = () => null;
    const allClassesHidden = () => legendBox.querySelector("input[data-code]")
      && !legendBox.querySelector("input[data-code]:checked");

    function installIfcOverlay() {
      if (!ifcButton || !ifcPanel) return;
      const ifcScene = new THREE.Scene();
      ifcScene.add(new THREE.HemisphereLight(0xffffff, 0x50606e, 0.85));
      const sunlight = new THREE.DirectionalLight(0xffffff, 0.55);
      sunlight.position.set(0.45, -0.7, 1.0);
      ifcScene.add(sunlight);
      const state = { config: null, model: null, visible: false, loading: false, opacity: 0.6, hidden: new Set(), loader: null };
      getIfcGroup = () => state.model?.group;
      const text = key => String((state.config && (language.data(state.config, "texts") || {})[key]) || key);
      const applyVisibility = () => {
        if (!state.model) return;
        for (const [category, objects] of state.model.byCategory) {
          for (const object of objects) object.visible = !state.hidden.has(category);
        }
        state.model.group.visible = state.visible;
      };
      const applyOpacity = () => {
        if (!state.model) return;
        const transparent = state.opacity < 0.99;
        for (const material of state.model.materials.values()) {
          material.opacity = state.opacity;
          material.transparent = transparent;
          material.depthWrite = !transparent;
          material.needsUpdate = true;
        }
      };
      const disposeModel = () => {
        if (!state.model) return;
        ifcScene.remove(state.model.group);
        state.model.group.traverse(object => {
          if (object.geometry) object.geometry.dispose();
        });
        for (const material of state.model.materials.values()) material.dispose();
        state.model = null;
      };
      const renderPanel = () => {
        ifcPanel.replaceChildren();
        if (!state.model) return;
        const config = state.config;
        const model = state.model.payload;
        const title = document.createElement("strong");
        title.textContent = text("classes");
        ifcPanel.append(title);
        if ((config.models || []).length > 1) {
          const label = document.createElement("label");
          label.className = "share-ifc-model";
          label.append(document.createTextNode(text("model") + " "));
          const select = document.createElement("select");
          select.dataset.ifcModel = "1";
          for (const item of config.models) {
            const option = document.createElement("option");
            option.value = item.key;
            option.textContent = language.data(item, "label") || item.key;
            option.selected = item.key === model.key;
            select.append(option);
          }
          label.append(select);
          ifcPanel.append(label);
        }
        const opacity = document.createElement("label");
        opacity.className = "share-ifc-opacity";
        opacity.append(document.createTextNode(text("opacity") + " "));
        const slider = document.createElement("input");
        slider.type = "range";
        slider.min = "0.1";
        slider.max = "1";
        slider.step = "0.05";
        slider.value = String(state.opacity);
        slider.dataset.ifcOpacity = "1";
        opacity.append(slider);
        ifcPanel.append(opacity);
        const actions = document.createElement("div");
        actions.className = "share-ifc-actions";
        for (const [label, visible] of [[text("all"), true], [text("none"), false]]) {
          const button = document.createElement("button");
          button.type = "button";
          button.textContent = label;
          button.dataset.ifcAll = String(visible);
          actions.append(button);
        }
        ifcPanel.append(actions);
        for (const item of model.categories || []) {
          const row = document.createElement("label");
          const input = document.createElement("input");
          input.type = "checkbox";
          input.dataset.ifcCategory = item.key;
          input.checked = !state.hidden.has(item.key);
          const swatch = document.createElement("i");
          swatch.style.background = item.color || "#adb5bd";
          const name = document.createElement("span");
          name.textContent = language.data(item, "label") || item.key;
          const count = document.createElement("small");
          count.textContent = language.number(item.count);
          row.append(input, swatch, name, count);
          ifcPanel.append(row);
        }
        if (model.frame === "identity") {
          const note = document.createElement("p");
          note.className = "share-ifc-note";
          note.textContent = text("unaligned");
          ifcPanel.append(note);
        }
      };
      const buildModel = (payload, gltf) => {
        const group = new THREE.Group();
        const matrix = Array.isArray(payload.matrix) && payload.matrix.length === 16 ? payload.matrix : null;
        if (!matrix) throw new Error("Invalid IFC overlay matrix");
        group.matrixAutoUpdate = false;
        group.matrix.set(...matrix);
        group.add(gltf.scene);
        const colors = Object.fromEntries((payload.categories || []).map(item => [item.key, item.color]));
        const byCategory = new Map();
        const materials = new Map();
        const materialFor = category => {
          if (!materials.has(category)) {
            materials.set(category, new THREE.MeshLambertMaterial({ color: colors[category] || "#adb5bd", side: THREE.DoubleSide,
              polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -2 }));
          }
          return materials.get(category);
        };
        gltf.scene.traverse(mesh => {
          if (!mesh.isMesh) return;
          let node = mesh;
          let category = null;
          while (node && !category) {
            category = (payload.by_node || {})[node.name] || (node.userData && node.userData.category) || null;
            node = node.parent;
          }
          category = category || "other";
          if (mesh.material && mesh.material.dispose) mesh.material.dispose();
          mesh.material = materialFor(category);
          const meshes = byCategory.get(category) || [];
          meshes.push(mesh);
          byCategory.set(category, meshes);
        });
        group.updateMatrixWorld(true);
        ifcScene.add(group);
        state.model = { group, payload, byCategory, materials };
        state.hidden = new Set((payload.categories || []).filter(item => item.visible === false).map(item => item.key));
        applyOpacity();
        applyVisibility();
        renderPanel();
      };
      const loadModel = async key => {
        if (state.loading) return;
        state.loading = true;
        const oldStatus = status;
        try {
          if (!state.config) state.config = await getJson("data/ifc_overlay.json");
          setStatus(() => text("loading"));
          const payload = (state.config.models || []).find(item => item.key === key) || state.config.models[0];
          if (!payload) throw new Error("No IFC model is available");
          if (!state.loader) {
            const module = await import("../lib/three/loaders/GLTFLoader.js");
            state.loader = new module.GLTFLoader();
          }
          const gltf = await new Promise((resolve, reject) => state.loader.load(absolute(payload.glb_url), resolve, undefined, reject));
          disposeModel();
          buildModel(payload, gltf);
          setStatus(oldStatus);
        } catch (error) {
          setStatus(() => t("ifcFailed", { error: reason(error) }));
          state.visible = false;
          ifcButton.classList.remove("is-selected");
          ifcPanel.classList.remove("is-open");
        } finally {
          state.loading = false;
        }
      };
      language.bind(renderPanel);
      toggleIfcOverlay = async () => {
        state.visible = !state.visible;
        ifcButton.classList.toggle("is-selected", state.visible);
        ifcPanel.classList.toggle("is-open", state.visible);
        if (state.visible) legendBox.classList.remove("is-open");  // same place as the panel
        if (state.visible && !state.model) await loadModel(null);
        applyVisibility();
      };
      ifcPanel.addEventListener("change", event => {
        const target = event.target;
        if (target.dataset.ifcCategory !== undefined) {
          if (target.checked) state.hidden.delete(target.dataset.ifcCategory);
          else state.hidden.add(target.dataset.ifcCategory);
          applyVisibility();
        } else if (target.dataset.ifcModel !== undefined) {
          loadModel(target.value);
        }
      });
      ifcPanel.addEventListener("input", event => {
        if (event.target.dataset.ifcOpacity === undefined) return;
        state.opacity = Number(event.target.value);
        applyOpacity();
      });
      ifcPanel.addEventListener("click", event => {
        const all = event.target.dataset && event.target.dataset.ifcAll;
        if (all === undefined || !state.model) return;
        state.hidden.clear();
        if (all !== "true") for (const item of state.model.payload.categories || []) state.hidden.add(item.key);
        applyVisibility();
        renderPanel();
      });
      viewer.addEventListener("render.pass.scene", () => {
        if (!state.visible || !state.model) return;
        const renderer = viewer.renderer;
        const autoClear = renderer.autoClear;
        renderer.autoClear = false;
        renderer.render(ifcScene, viewer.scene.getActiveCamera());
        renderer.autoClear = autoClear;
      });
    }
    installIfcOverlay();
    installHiddenCloudNavigation(viewer, THREE, allClassesHidden, getIfcGroup);

    let touched = false;  // after the first user touch no automatic fit may overwrite the view
    /* The camera must start ABOVE the data looking down at 45 degrees: set that orientation, then fit. The first
       fit can run before the octree hierarchy is loaded (camera stays at the origin), so it is repeated until the
       camera has really left the origin. Never after the first user touch. */
    const defaultOrientation = () => { const v = viewer.scene.view; v.yaw = Math.PI / 4; v.pitch = -Math.PI / 4; };
    const established = () => {
      const v = viewer.scene.view;
      return v.position.length() > 1e-6 && v.pitch < 0;
    };
    /* Camera at the given angle so that the whole box fills the view below the toolbar, whatever its shape. */
    let viewBounds = null;  // [min, max] of legend.json
    const fitBox = () => {
      const pc = viewer.scene.pointclouds[0], view = viewer.scene.view, own = viewer.scene.cameraP;
      const box = (pc.pcoGeometry.tightBoundingBox || pc.boundingBox).clone().applyMatrix4(pc.matrixWorld);
      if (viewBounds) { box.min.fromArray(viewBounds[0]); box.max.fromArray(viewBounds[1]); }
      const stage = byId("potree-area"), { clientWidth: width, clientHeight: height } = stage;
      if (!width || !height || box.isEmpty()) return;
      const yaw = view.yaw, pitch = view.pitch, c = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)];
      const axes = [[c[0], c[1], 0], [c[1] * c[3], -c[0] * c[3], c[2]], [-c[1] * c[2], c[0] * c[2], c[3]]];  // right, up, ahead
      const middle = [(box.min.x + box.max.x) / 2, (box.min.y + box.max.y) / 2, (box.min.z + box.max.z) / 2];
      const tan = Math.tan(own.fov * Math.PI / 360), side = 0.94 * tan * width / height;
      const bar = document.querySelector(".share-toolbar").getBoundingClientRect().bottom - stage.getBoundingClientRect().top;
      const top = tan * (0.94 - 2 * Math.min(Math.max(bar, 0) / height, 0.4)), bottom = 0.94 * tan;
      const need = [-Infinity, -Infinity, -Infinity, -Infinity];  // right, left, top, bottom
      for (let i = 0; i < 8; i++) {
        const p = [(i & 1 ? box.max : box.min).x - middle[0], (i & 2 ? box.max : box.min).y - middle[1], (i & 4 ? box.max : box.min).z - middle[2]];
        const [x, y, z] = axes.map(axis => axis[0] * p[0] + axis[1] * p[1] + axis[2] * p[2]);
        [x / side - z, -x / side - z, y / top - z, -y / bottom - z].forEach((value, k) => { need[k] = Math.max(need[k], value); });
      }
      const shiftX = (need[0] - need[1]) * side / 2, shiftY = (need[2] - need[3]) / (1 / top + 1 / bottom);
      const distance = Math.max(need[0] - shiftX / side, need[2] - shiftY / top);
      const at = [0, 1, 2].map(k => middle[k] + axes[0][k] * shiftX + axes[1][k] * shiftY - axes[2][k] * distance);
      view.position.set(at[0], at[1], at[2]);
      view.radius = distance;
      viewer.controls.stop();
    };
    const fit = force => {
      if (touched && force !== true) return;
      if (force === true || !established()) defaultOrientation();
      try { fitBox(); } catch (_error) { /* not loaded yet */ }
    };
    /* The initial view is established exactly like the reset button, directly after the point cloud was added: its
       bounding box is known from metadata.json at once. (Waiting for visible octree nodes would deadlock: with the
       camera at the origin nothing is visible.) Repeated shortly after and never once the user has touched. */
    const cloudReady = () => {
      const clouds = viewer.scene.pointclouds;
      return clouds.length > 0 && !!clouds[0].boundingBox && !clouds[0].boundingBox.isEmpty();
    };
    const initialFit = () => {
      fit(true);
      for (const delay of [500, 1500]) setTimeout(() => { if (!touched) fit(true); }, delay);
    };
    const refitIfUntouched = () => { if (!touched && cloudReady()) fit(true); };
    window.addEventListener("resize", refitIfUntouched);
    window.addEventListener("orientationchange", () => setTimeout(refitIfUntouched, 300));
    const showLegend = legend => language.bind(() => {
      const title = legend.project_name || t("cloud");
      byId("project-name").textContent = title;
      const parts = [legend.created_at, legend.points === undefined ? "" : language.number(legend.points) + " " + t("points")];
      byId("project-meta").textContent = parts.filter(Boolean).join(" · ");
      document.title = title + " – SAMcloud";
      buildLegend(legend.classes || []);
    });
    getJson("data/legend.json").then(legend => {
      for (const item of legend.classes || []) {
        const hex = /^#[0-9A-Fa-f]{6}$/.test(item.color) ? item.color : "#b0b0b0";
        const rgb = [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255);
        scheme[item.code] = { visible: true, name: item.name, color: [rgb[0], rgb[1], rgb[2], 1.0], hex };
      }
      viewer.setClassifications(scheme);
      viewBounds = legend.view || null;
      refitIfUntouched();
      showLegend(legend);
    }).catch(error => {
      showLegend({});
      setStatus(() => t("legendFailed", { error: error.message }));
    });
    legendBox.addEventListener("change", event => {
      const code = event.target.dataset && event.target.dataset.code;
      if (code === undefined) return;
      scheme[code].visible = event.target.checked;
      viewer.setClassifications(scheme);
    });

    function buildLegend(classes) {
      legendBox.replaceChildren();
      const actions = document.createElement("div");
      actions.className = "share-legend-actions";
      for (const [label, value] of [[t("all"), true], [t("none"), false]]) {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = label;
        button.addEventListener("click", () => {
          for (const input of legendBox.querySelectorAll("input[data-code]")) {
            input.checked = value;
            scheme[input.dataset.code].visible = value;
          }
          viewer.setClassifications(scheme);
        });
        actions.append(button);
      }
      legendBox.append(actions);
      for (const item of classes) {
        const label = document.createElement("label");
        const input = document.createElement("input");
        input.type = "checkbox";
        input.checked = scheme[item.code].visible;
        input.dataset.code = String(item.code);
        const swatch = document.createElement("i");
        swatch.style.background = scheme[item.code].hex;
        const name = document.createElement("span");
        name.textContent = language.data(item, "name");
        const count = document.createElement("small");
        count.textContent = language.number(item.count);
        label.append(input, swatch, name, count);
        legendBox.append(label);
      }
    }

    Potree.loadPointCloud(absolute("pointcloud/metadata.json"), "cloud").then(event => {
      cloud = event.pointcloud;
      viewer.scene.addPointCloud(cloud);
      cloud.material.size = 1.5;
      cloud.material.pointSizeType = Potree.PointSizeType.ADAPTIVE;
      cloud.material.shape = Potree.PointShape.CIRCLE;
      cloud.material.activeAttributeName = "rgba";
      initialFit();
      setStatus(null);
      loadMarkers();
    }).catch(error => {
      setStatus(() => t("loadFailed", { error: reason(error) }));
    });

    function loadMarkers() {
      getJson("data/markers.json").then(payload => {
        for (const marker of payload.markers || []) {
          if (!Array.isArray(marker.coordinates) || marker.coordinates.length !== 3) continue;
          const colour = markerColours[marker.state_color] || markerColours[marker.kind] || markerColours.passpunkt;
          const isTag = marker.kind === "apriltag";
          const annotation = new Potree.Annotation({ position: new THREE.Vector3(...marker.coordinates), title: marker.name });
          viewer.scene.annotations.add(annotation);
          const sphere = new THREE.Mesh(new THREE.SphereGeometry(isTag ? 0.05 : 0.18, 20, 14),
            new THREE.MeshBasicMaterial({ color: colour, depthTest: false, transparent: true, opacity: 0.95 }));
          sphere.position.set(...marker.coordinates);
          sphere.renderOrder = 999;
          viewer.scene.scene.add(sphere);
          let square = null;
          if (Array.isArray(marker.corners) && marker.corners.length === 4) {
            const geometry = new THREE.BufferGeometry();
            geometry.setAttribute("position", new THREE.Float32BufferAttribute(marker.corners.flat(), 3));
            square = new THREE.LineLoop(geometry, new THREE.LineBasicMaterial({ color: colour, depthTest: false, transparent: true, opacity: 0.95 }));
            square.renderOrder = 998;
            viewer.scene.scene.add(square);
          }
          const element = annotation.domElement && annotation.domElement[0];
          if (element) {
            const titlebar = element.querySelector(".annotation-titlebar");
            if (titlebar) titlebar.style.background = colour;
          }
          markerObjects.push({ annotation, sphere, square });
        }
        if (!markerObjects.length) {
          const button = byId("markers-button");
          button.disabled = true;
          button.style.opacity = ".5";
          language.bind(() => { button.title = t("noMarkers"); });
        }
      }).catch(() => { /* markers are optional */ });
    }

    const select = (names, active) => names.forEach(name => {
      const button = document.querySelector(`[data-action="${name}"]`);
      if (button) button.classList.toggle("is-selected", name === active);
    });
    byId("toolbar").addEventListener("click", event => {
      const action = event.target.dataset && event.target.dataset.action;
      if (!action) return;
      if ((action === "rgb" || action === "classification") && cloud) {
        cloud.material.activeAttributeName = action === "rgb" ? "rgba" : "classification";
        select(["rgb", "classification"], action);
      }
      if (action === "ifc" && toggleIfcOverlay) toggleIfcOverlay();
      if (action === "legend") legendBox.classList.toggle("is-open");
      if (action === "reset") { touched = false; fit(true); touched = true; }
      if (action === "markers" && !event.target.disabled) {
        markersVisible = !markersVisible;
        for (const item of markerObjects) {
          item.sphere.visible = markersVisible;
          if (item.square) item.square.visible = markersVisible;
          const element = item.annotation.domElement && item.annotation.domElement[0];
          if (element) element.classList.toggle("is-hidden", !markersVisible);
        }
        event.target.classList.toggle("is-selected", markersVisible);
      }
    });
    byId("size-slider").addEventListener("input", event => { if (cloud) cloud.material.size = Number(event.target.value); });
  }
  start();
})();
