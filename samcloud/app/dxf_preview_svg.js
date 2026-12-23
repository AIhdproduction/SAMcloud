// SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
/* Outdoor DXF preview. The SVG is a transport format only. Like the review canvas,
 * we batch Path2D strokes by layer and grid cell, in local drawing coordinates.
 * The existing PNG fallback uses CSS transforms. */
(function () {
  const MIN_UNITS = 0.15;
  const CLICK_PX = 5;
  const OVERLAYS = Object.create(null);

  function labelOf(node) {
    const x = +node.getAttribute('x'), y = +node.getAttribute('y');
    const em = +node.getAttribute('font-size');
    const rotation = node.getAttribute('transform');
    const lines = node.children.length ? Array.from(node.children, span => span.textContent) : [node.textContent];
    // Conservative in all directions, including rotated and multi-line text.
    const radius = em * (2 * Math.max(...lines.map(line => line.length)) + 1.2 * lines.length);
    return {
      x, y, em, lines, radius, color: node.getAttribute('fill'),
      angle: rotation ? parseFloat(rotation.slice(7)) * Math.PI / 180 : 0,
      align: node.getAttribute('text-anchor') === 'middle' ? 'center' : node.getAttribute('text-anchor'),
      baseline: node.getAttribute('dominant-baseline') === 'central' ? 'middle' : node.getAttribute('dominant-baseline')
    };
  }

  function prepareLayer(group, step) {
    const cells = new Map();
    for (const node of group.children) {
      let bounds, path, label;
      if (node.localName === 'text') {
        label = labelOf(node);
        const {x, y, radius} = label;
        bounds = [x - radius, y - radius, x + radius, y + radius];
      } else if (node.localName === 'circle') {
        const x = +node.getAttribute('cx'), y = +node.getAttribute('cy'), r = +node.getAttribute('r');
        bounds = [x - r, y - r, x + r, y + r];
        const arc = 'A' + r + ' ' + r + ' 0 1 0 ';
        path = 'M' + (x + r) + ' ' + y + arc + (x - r) + ' ' + y + arc + (x + r) + ' ' + y + 'Z';
      } else if (node.localName === 'path') {
        bounds = node.getAttribute('data-bounds').split(' ').map(Number);
        path = node.getAttribute('d');
      } else continue;
      // Assign each feature once by centre, but cull using the union of its actual bounds.
      // A line crossing the viewport remains visible even when both endpoints are outside.
      const [x0, y0, x1, y1] = bounds;
      // Small drawings keep the exact SVG paint order even for overlapping colours and labels.
      const key = step ? Math.floor((x0 + x1) / (2 * step)) + ':' + Math.floor((y0 + y1) / (2 * step)) : cells.size;
      let cell = cells.get(key);
      if (!cell) {
        cell = {x0, y0, x1, y1, paths: new Map(), labels: []};
        cells.set(key, cell);
      }
      cell.x0 = Math.min(cell.x0, x0);
      cell.y0 = Math.min(cell.y0, y0);
      cell.x1 = Math.max(cell.x1, x1);
      cell.y1 = Math.max(cell.y1, y1);
      if (label) {
        cell.labels.push(label);
        continue;
      }
      const color = node.getAttribute('stroke') || group.getAttribute('stroke');
      let batch = cell.paths.get(color);
      if (!batch) {
        batch = {full: '', coarse: ''};
        cell.paths.set(color, batch);
      }
      batch.full += path;
      const reduced = node.getAttribute('data-overview');
      batch.coarse += reduced || path;
    }
    return {name: group.getAttribute('data-layer'), cells: Array.from(cells.values())};
  }

  function drawLayers(vp, ctx, box, scale) {
    const margin = 1 / scale;
    const left = box.x - margin, right = box.x + box.w + margin;
    const top = box.y - margin, bottom = box.y + box.h + margin;
    const overview = vp._dense && vp._tolerance * scale <= 0.5;
    for (const layer of vp._layers) {
      if (vp._hidden.has(layer.name)) continue;
      for (const cell of layer.cells) {
        if (cell.x1 < left || cell.x0 > right || cell.y1 < top || cell.y0 > bottom) continue;
        for (const [color, batch] of cell.paths) {
          ctx.strokeStyle = color;
          if (typeof batch.full === 'string') {
            const full = new Path2D(batch.full);
            batch.coarse = batch.coarse === batch.full ? full : new Path2D(batch.coarse);
            batch.full = full;
          }
          ctx.stroke(overview ? batch.coarse : batch.full);
        }
        for (const label of cell.labels) {
          const {x, y, em, radius} = label;
          if ((vp._dense && em * scale < 1) || x + radius < left || x - radius > right ||
              y + radius < top || y - radius > bottom) continue;
          ctx.save();
          ctx.translate(x, y);
          ctx.rotate(label.angle);
          // A fixed font size avoids rounding sub-metre em sizes to zero.
          ctx.scale(em / 100, em / 100);
          ctx.font = '100px Arial, Helvetica, sans-serif';
          ctx.textAlign = label.align;
          ctx.textBaseline = label.baseline;
          ctx.fillStyle = label.color;
          label.lines.forEach((line, i) => ctx.fillText(line, 0, i * 120));
          ctx.restore();
        }
      }
    }
  }

  // The worker receives the layer data once. Keep only one render in flight:
  // the next request always uses the latest view, even after a long wheel gesture.
  function rasterWorker() {
    let layers;
    self.onmessage = ({data}) => {
      if (data.layers) {
        layers = data.layers;
        return;
      }
      const {box, width, height, ratio, hidden, tolerance} = data;
      const surface = new OffscreenCanvas(width, height);
      const ctx = surface.getContext('2d');
      const k = box.k;
      ctx.setTransform(k, 0, 0, k, -box.x * k, -box.y * k);
      ctx.lineWidth = ratio / k;
      ctx.lineCap = ctx.lineJoin = 'round';
      drawLayers({_layers: layers, _hidden: hidden, _dense: true, _tolerance: tolerance}, ctx, box, k);
      const image = surface.transferToImageBitmap();
      self.postMessage({box, image}, [image]);
    };
  }

  function startWorker(vp) {
    if (!window.Worker || !window.OffscreenCanvas) return;
    const source = drawLayers.toString() + '\n(' + rasterWorker.toString() + ')();';
    const url = URL.createObjectURL(new Blob([source], {type: 'text/javascript'}));
    function fallback(error) {
      console.warn('DXF preview will draw on the main thread.', error);
      if (vp._worker) vp._worker.terminate();
      vp._worker = null;
      setBox(vp);
    }
    try {
      const worker = vp._worker = new Worker(url);
      worker.onerror = fallback;
      worker.onmessage = ({data: {box, image}}) => {
        vp._busy = false;
        if (!vp.isConnected || box.version !== vp._version) {
          image.close();
        } else {
          const key = box.overview ? '_overview' : '_detail';
          if (vp[key]) vp[key].image.close();
          vp[key] = {...box, image};
        }
        setBox(vp);
      };
      worker.postMessage({layers: vp._layers});
    } catch (error) {
      fallback(error);
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  function invalidate(vp) {
    vp._version++;
    for (const key of ['_overview', '_detail']) {
      if (vp[key]) vp[key].image.close();
      vp[key] = null;
    }
  }

  function drawCached(vp, ctx, b, k, ratio) {
    const detail = vp._detail, base = vp._base;
    const covers = detail && b.x >= detail.x && b.y >= detail.y &&
      b.x + b.w <= detail.x + detail.w && b.y + b.h <= detail.y + detail.h;
    const fit = Math.min(ctx.canvas.width / base.w, ctx.canvas.height / base.h);
    const current = covers && Math.abs(Math.log(k / detail.k)) < Math.abs(Math.log(k / fit)) ? detail : vp._overview;
    const error = current ? Math.abs(Math.log(k / current.k)) : Infinity;
    if (!vp._busy && error > (vp._zooming ? 0.25 : 0.0001)) {
      const overview = !vp._overview;
      const scale = overview ? fit : k;
      const width = Math.ceil(overview ? base.w * fit : ctx.canvas.width * 1.5);
      const height = Math.ceil(overview ? base.h * fit : ctx.canvas.height * 1.5);
      const box = {overview, version: vp._version, k: scale, w: width / scale, h: height / scale,
        x: overview ? base.x : b.x - b.w / 4, y: overview ? base.y : b.y - b.h / 4};
      vp._busy = true;
      vp._worker.postMessage({box, width, height, ratio, hidden: vp._hidden, tolerance: vp._tolerance});
    }
    if (current) ctx.drawImage(current.image, (current.x - b.x) * k, (current.y - b.y) * k, current.w * k, current.h * k);
  }

  function paint(vp) {
    const canvas = vp._canvas, b = vp._box, ratio = window.devicePixelRatio || 1;
    const s = size(vp);
    const width = Math.round(s.w * ratio), height = Math.round(s.h * ratio);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      invalidate(vp);
    }
    const ctx = canvas.getContext('2d'), k = width / b.w;
    ctx.resetTransform();
    ctx.clearRect(0, 0, width, height);
    if (vp._worker) drawCached(vp, ctx, b, k, ratio);
    ctx.setTransform(k, 0, 0, k, -b.x * k, -b.y * k);
    ctx.lineWidth = ratio / k;
    ctx.lineCap = ctx.lineJoin = 'round';
    if (!vp._worker) drawLayers(vp, ctx, b, k);
    drawOverlay(vp, ctx, ratio / k);
  }

  function setBox(vp) {
    if (vp._frame) return;
    vp._frame = requestAnimationFrame(function () {
      vp._frame = null;
      if (vp.isConnected) paint(vp);
    });
  }

  function rawView(vp) { if (!vp._v) vp._v = {k: 1, x: 0, y: 0}; return vp._v; }
  function applyRaster(vp) {
    var v = rawView(vp);
    vp.firstElementChild.style.transform = 'translate(' + v.x + 'px,' + v.y + 'px) scale(' + v.k + ')';
  }

  function size(vp) { var r = vp.getBoundingClientRect(); return {w: Math.max(r.width, 1), h: Math.max(r.height, 1), left: r.left, top: r.top}; }
  function fitSvg(vp) {
    var base = vp._base, s = size(vp); if (!base) return;
    var k = Math.max(base.w / s.w, base.h / s.h);              // metres per pixel so that everything fits
    var w = s.w * k, h = s.h * k;
    vp._box = {x: base.x + base.w / 2 - w / 2, y: base.y + base.h / 2 - h / 2, w: w, h: h};
    setBox(vp);
  }

  const LIVE = new Set();

  // The page removes the viewport when it rebuilds or is left: stop the worker, observers and pending timers.
  function dispose(vp) {
    LIVE.delete(vp);
    if (vp._worker) vp._worker.terminate();
    vp._worker = null;
    invalidate(vp);
    if (vp._ro) vp._ro.disconnect();
    vp._ro = null;
    cancelAnimationFrame(vp._frame);
    vp._frame = null;
    clearTimeout(vp._settle);
    vp._zooming = false;
    vp._busy = false;
  }

  new MutationObserver(function () {
    for (const vp of LIVE) if (!vp.isConnected) dispose(vp);
  }).observe(document.documentElement, {childList: true, subtree: true});

  // The canvas has no text of its own: describe the plan and its visible layers for assistive technology.
  function describe(vp) {
    const names = vp._layers.filter(layer => !vp._hidden.has(layer.name)).map(layer => layer.name);
    vp._canvas.setAttribute('aria-label',
      (vp.getAttribute('aria-label') || 'DXF') + (names.length ? ': ' + names.join(', ') : ''));
  }

  async function load(vp, url) {
    const token = vp._hidden = new Set();
    const response = await fetch(url, {cache: 'no-cache'});
    if (!response.ok) throw new Error('HTTP ' + response.status);
    const svg = new DOMParser().parseFromString(await response.text(), 'image/svg+xml').documentElement;
    if (!vp.isConnected || vp._hidden !== token) return false;
    const vb = svg.localName === 'svg' && svg.viewBox.baseVal;
    if (!vb || !(vb.width > 0 && vb.height > 0)) throw new Error('not a DXF drawing');
    if (vp._worker) vp._worker.terminate();
    vp._worker = null;
    vp._busy = false;
    vp._version = vp._version || 0;
    invalidate(vp);
    vp._base = {x: vb.x, y: vb.y, w: vb.width, h: vb.height};
    vp._tolerance = +svg.getAttribute('data-tolerance');
    const groups = Array.from(svg.querySelectorAll('g[data-layer]'));
    const count = groups.reduce((n, group) => n + group.childElementCount, 0);
    vp._dense = count > 1000;
    const step = vp._dense ? Math.max(vb.width, vb.height) / Math.sqrt(count / 16) : 0;
    vp._layers = groups.map(group => prepareLayer(group, step));
    vp._canvas = document.createElement('canvas');
    vp._canvas.setAttribute('role', 'img');
    describe(vp);
    vp.querySelector('.sam-dxfp-svgbox').replaceChildren(vp._canvas);
    if (vp._dense) startWorker(vp);
    fitSvg(vp);
    if (window.ResizeObserver && !vp._ro) {
      vp._ro = new ResizeObserver(function () {
        const s = size(vp);
        vp._box.h = vp._box.w * s.h / s.w;
        setBox(vp);
      });
      vp._ro.observe(vp);
    }
    LIVE.add(vp);
    vp.setAttribute('data-ready', '1');
    return true;
  }

  // Resolves false (never throws) so the page can react: a failure is announced as the event "samdxferror".
  window.samDxfpLoad = async function (id, url) {
    const vp = document.getElementById(id);
    if (!vp) return false;
    try {
      return await load(vp, url);
    } catch (error) {
      vp.dispatchEvent(new CustomEvent('samdxferror', {detail: {message: String(error && error.message || error)}}));
      return false;
    }
  };

  function originOf(vp) {
    try {
      var o = JSON.parse(vp.getAttribute('data-sam-origin') || 'null');
      return (o && o.length >= 2) ? [Number(o[0]), Number(o[1])] : null;
    } catch (err) { return null; }
  }

  function drawOverlay(vp, ctx, unit) {
    const data = OVERLAYS[vp.id], origin = originOf(vp);
    if (!data || !origin) return;
    for (const items of [data.preview || [], data.selection || []]) {
      for (const item of items) {
        const path = new Path2D(), color = item.color || '#26b7ef';
        if (item.ring && item.ring.length > 1) {
          item.ring.forEach(([e, n], i) => {
            if (i) path.lineTo(e - origin[0], origin[1] - n);
            else path.moveTo(e - origin[0], origin[1] - n);
          });
          path.closePath();
          if (item.fill) {
            ctx.fillStyle = color;
            ctx.globalAlpha = Number(item.fill);
            ctx.fill(path);
            ctx.globalAlpha = 1;
          }
        } else if (item.label) {
          continue;                                       // numbers are drawn last, above every outline
        } else if (item.point && item.point.length >= 2) {
          const x = item.point[0] - origin[0], y = origin[1] - item.point[1], r = 0.35;
          path.moveTo(x - r, y);
          path.lineTo(x + r, y);
          path.moveTo(x, y - r);
          path.lineTo(x, y + r);
          path.moveTo(x + r, y);
          path.arc(x, y, r, 0, 2 * Math.PI);
        } else continue;
        ctx.strokeStyle = color;
        ctx.lineWidth = (item.width || 2.5) * unit;
        ctx.setLineDash(item.dashed ? [6 * unit, 4 * unit] : []);
        ctx.stroke(path);
      }
    }
    ctx.setLineDash([]);
    for (const item of data.selection || []) {
      if (!item.label) continue;
      ctx.save();
      ctx.translate(item.point[0] - origin[0], origin[1] - item.point[1]);
      ctx.scale(unit, unit);
      ctx.translate(22 * (item.shift || 0), 0);           // several requests at the same place stand side by side
      ctx.beginPath();
      ctx.arc(0, 0, 10, 0, 2 * Math.PI);
      ctx.fillStyle = '#07131d';
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = item.color || '#26b7ef';
      ctx.stroke();
      ctx.fillStyle = '#ffffff';
      ctx.font = 'bold 11px sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(item.label), 0, 0);
      ctx.restore();
    }
  }

  window.samDxfpFocus = function (id, bounds) {
    const vp = document.getElementById(id), origin = vp && originOf(vp);
    if (!vp || !vp._canvas || !origin) return;
    const s = size(vp), span = Math.max(12, 3 * Math.max(bounds[2] - bounds[0], bounds[3] - bounds[1]));
    const k = span / Math.min(s.w, s.h);
    const x = (bounds[0] + bounds[2]) / 2 - origin[0], y = origin[1] - (bounds[1] + bounds[3]) / 2;
    vp._box = {x: x - s.w * k / 2, y: y - s.h * k / 2, w: s.w * k, h: s.h * k};
    setBox(vp);
  };

  window.samDxfpOverlay = function (id, data) {
    OVERLAYS[id] = data || {};
    const vp = document.getElementById(id);
    if (vp && vp._canvas) setBox(vp);
  };

  window.samDxfpFit = function (id) {
    const vp = document.getElementById(id);
    if (!vp) return;
    if (vp._canvas) { fitSvg(vp); return; }
    vp._v = {k: 1, x: 0, y: 0}; applyRaster(vp);
  };

  window.samDxfpLayer = function (id, name, visible) {
    const vp = document.getElementById(id);
    if (!vp || !vp._hidden) return;
    if (visible) vp._hidden.delete(name);
    else vp._hidden.add(name);
    if (vp._canvas) { describe(vp); invalidate(vp); setBox(vp); }
  };

  window.samDxfpLayers = function (id, names, visible) {
    for (var i = 0; i < names.length; i++) window.samDxfpLayer(id, names[i], visible);
  };

  function zoomSvg(vp, e) {
    var b = vp._box, s = size(vp), px = e.clientX - s.left, py = e.clientY - s.top;
    var f = Math.exp(-e.deltaY * 0.0015);
    var w = Math.min(Math.max(b.w / f, MIN_UNITS), vp._base.w * 4);
    f = b.w / w;
    var ux = b.x + px * b.w / s.w, uy = b.y + py * b.h / s.h;
    var h = b.h / f;
    vp._box = {x: ux - px * w / s.w, y: uy - py * h / s.h, w: w, h: h};
    setBox(vp);
    if (vp._dense) {
      vp._zooming = true;
      clearTimeout(vp._settle);
      vp._settle = setTimeout(function () {
        vp._zooming = false;
        setBox(vp);
      }, 120);
    }
  }

  document.addEventListener('wheel', function (e) {
    var vp = e.target.closest && e.target.closest('.sam-dxfp'); if (!vp) return;
    e.preventDefault();
    if (vp._canvas) { zoomSvg(vp, e); return; }
    var v = rawView(vp), r = vp.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
    var k = Math.max(0.5, Math.min(200, v.k * Math.exp(-e.deltaY * 0.0015)));
    v.x = px - (px - v.x) * k / v.k; v.y = py - (py - v.y) * k / v.k; v.k = k; applyRaster(vp);
  }, {passive: false});

  var drag = null;
  document.addEventListener('pointerdown', function (e) {
    var vp = e.target.closest && e.target.closest('.sam-dxfp'); if (!vp || e.button !== 0) return;
    drag = {vp: vp, sx: e.clientX, sy: e.clientY, ctrl: !!(e.ctrlKey || e.metaKey)};
    if (vp._canvas) { drag.box = {x: vp._box.x, y: vp._box.y, w: vp._box.w, h: vp._box.h}; }
    else { var v = rawView(vp); drag.ox = v.x; drag.oy = v.y; }
    vp.classList.add('is-dragging');
  });
  document.addEventListener('pointermove', function (e) {
    if (!drag) return; var vp = drag.vp;
    if (drag.box) {
      var s = size(vp), b = drag.box;
      vp._box = {x: b.x - (e.clientX - drag.sx) * b.w / s.w, y: b.y - (e.clientY - drag.sy) * b.h / s.h, w: b.w, h: b.h};
      setBox(vp);
    } else {
      var v = rawView(vp); v.x = drag.ox + e.clientX - drag.sx; v.y = drag.oy + e.clientY - drag.sy; applyRaster(vp);
    }
  });
  function pickAt(d, e) {
    // read the coordinates first (from the view at pointer-down), focus afterwards without scrolling the page
    var vp = d.vp, b = d.box, origin = originOf(vp), s = size(vp);
    if (!b || !origin) return;
    var sx = b.x + (d.sx - s.left) * b.w / s.w, sy = b.y + (d.sy - s.top) * b.h / s.h;
    vp._box = {x: b.x, y: b.y, w: b.w, h: b.h}; setBox(vp);      // undo the few pixels of panning of the click
    var detail = {e: origin[0] + sx, n: origin[1] - sy, sx: sx, sy: sy, ctrl: d.ctrl || !!(e.ctrlKey || e.metaKey)};
    vp.dispatchEvent(new CustomEvent('sampick', {detail: detail}));
    if (vp.focus) vp.focus({preventScroll: true});
  }

  document.addEventListener('pointerup', function (e) {
    if (!drag) return;
    var d = drag; drag = null;
    d.vp.classList.remove('is-dragging');
    if (d.vp.getAttribute('data-sam-pick') === '1' && d.vp._canvas &&
        Math.abs(e.clientX - d.sx) < CLICK_PX && Math.abs(e.clientY - d.sy) < CLICK_PX) pickAt(d, e);
  });
  document.addEventListener('dblclick', function (e) {
    var vp = e.target.closest && e.target.closest('.sam-dxfp'); if (vp) window.samDxfpFit(vp.id);
  });
})();
