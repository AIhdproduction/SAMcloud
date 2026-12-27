// SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
/* Camera and input. Speeds, directions and damping follow Potree's first person controls ("eye", "free") and earth
   controls ("cloud"), so the splat moves like the point cloud viewer. The horizon is always level: the camera only
   has yaw and pitch, z is up. */
import * as THREE from "three";

const FAST = 3, WHEEL_SECONDS = 0.29;  // factor with Shift; one wheel notch walks as far as this time (0.4 m)
const LOOK = 2.4;  // rad per dragged screen width; the picture follows the hand
const MAX_PITCH = Math.PI / 2 - 0.05;
const NEAR_START = 0.6;  // m (times scene.unit) from a start view: eye level keeps the place, otherwise it goes to the start view
const BLENDED = 13;  // captures the floor is blended from; the last one only marks where the others fade out
const UP = new THREE.Vector3(0, 0, 1);
const KEYS = {
  KeyW: "forward", ArrowUp: "forward", KeyS: "back", ArrowDown: "back", KeyA: "left", ArrowLeft: "left", KeyD: "right", ArrowRight: "right",
  KeyE: "up", KeyR: "up", PageUp: "up", KeyQ: "down", KeyF: "down", PageDown: "down",
};
const clampPitch = pitch => Math.max(-MAX_PITCH, Math.min(MAX_PITCH, pitch));

/* scene: { starts: [{ position, yaw, pitch }], floors: [z], ground: [[x, y, z, floor]], aerial, eye, unit, speed, sight? };
   lengths in cloud units, unit = cloud units per metre; pick(ray, tolerance) -> Vector3 | null */
export function createNavigation(canvas, camera, scene, pick) {
  const view = { position: new THREE.Vector3(), yaw: 0, pitch: 0, radius: 3 };
  const held = new Map();  // key code -> movement; the on-screen pad uses the same codes
  const pointers = new Map();
  const zoom = new THREE.Vector3();  // rest of a wheel zoom in "cloud"
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  let mode = "eye", shift = false, wheel = 0, turnYaw = 0, turnPitch = 0, flight = null, drag = null, lastTap = null;

  const direction = () => new THREE.Vector3(-Math.sin(view.yaw) * Math.cos(view.pitch), Math.cos(view.yaw) * Math.cos(view.pitch), Math.sin(view.pitch));
  const side = () => new THREE.Vector3(Math.cos(view.yaw), Math.sin(view.yaw), 0);
  const applyCamera = () => {
    camera.position.copy(view.position);
    camera.rotation.set(Math.PI / 2 + view.pitch, 0, view.yaw, "ZXY");
    camera.updateMatrixWorld();
  };

  const raycaster = new THREE.Raycaster();
  const rayAt = (x, y) => {
    const box = canvas.getBoundingClientRect();
    applyCamera();
    raycaster.setFromCamera({ x: 2 * (x - box.left) / box.width - 1, y: 1 - 2 * (y - box.top) / box.height }, camera);
    return raycaster.ray.clone();
  };
  const pixelAngle = () => camera.fov * Math.PI / 180 / canvas.clientHeight;
  const pickAt = (x, y) => pick(rayAt(x, y), 12 * pixelAngle());
  /* the point under the cursor, else a point in the open at the last known distance */
  const pivotAt = (x, y) => {
    const ray = rayAt(x, y);
    const hit = pick(ray, 12 * pixelAngle());
    if (hit) view.radius = hit.distanceTo(view.position);
    return hit ?? ray.at(view.radius, new THREE.Vector3());
  };

  /* Eye height at p: the floor blended from the closest captures, which follows stairs, storeys and terrain; without them
     the storey p is on, else the height of the closest start view. Captures fade out a little beyond the closest one and
     before the next one takes their place: the height has no steps, and stairs do not reach into the room. How high the camera was held does not count, other storeys are far away. */
  const eyeHeight = p => {
    if (scene.ground.length) {
      const near = [];  // the closest, sorted
      for (const [x, y, , floor] of scene.ground) {
        const d2 = (x - p.x) ** 2 + (y - p.y) ** 2 + (scene.aerial ? 0 : 2 * (floor + scene.eye - p.z)) ** 2;
        if (near.length === BLENDED && d2 >= near[BLENDED - 1][0]) continue;
        near.push([d2, floor]);
        near.sort((a, b) => a[0] - b[0]);
        if (near.length > BLENDED) near.pop();
      }
      const soft = 0.1 * scene.unit ** 2;
      const reach = Math.min((1.5 * Math.sqrt(near[0][0]) + scene.unit) ** 2, near.length === BLENDED ? near.at(-1)[0] : Infinity);
      const base = near[0][1];  // differences to it: on an even floor the height is exactly the same everywhere
      let sum = 0, weight = 0;
      for (const [d2, floor] of near) { const w = Math.max(0, 1 / (d2 + soft) - 1 / (reach + soft)); sum += w * (floor - base); weight += w; }
      return base + (weight > 0 ? sum / weight : 0) + scene.eye;
    }
    if (scene.floors.length) {
      return scene.floors.map(z => z + scene.eye).reduce((best, z) => (Math.abs(z - p.z) < Math.abs(best - p.z) ? z : best));
    }
    return closestStart(p).position.z;
  };
  const closestStart = p => scene.starts.reduce((best, start) => (start.position.distanceTo(p) < best.position.distanceTo(p) ? start : best));

  const stop = () => { wheel = turnYaw = turnPitch = 0; zoom.set(0, 0, 0); flight = null; };
  const flyTo = (position, yaw, pitch, seconds) => {
    stop();
    const turn = Math.atan2(Math.sin(yaw - view.yaw), Math.cos(yaw - view.yaw));
    flight = { from: { position: view.position.clone(), yaw: view.yaw, pitch: view.pitch }, position: position.clone(), turn, pitch,
      time: 0, seconds: reducedMotion.matches ? 0 : seconds };
  };

  let jumped = false;  // the next update has to report the change, even when nothing else moves
  const goTo = start => {
    stop();
    held.clear();
    jumped = true;
    view.position.copy(start.position);
    view.yaw = start.yaw;
    view.pitch = start.pitch;
  };

  /* Returns the start view "eye" lands on. */
  const setMode = name => {
    stop();
    mode = name;
    if (name !== "eye") return null;
    // Eye level always ends at a free place: where we are only if that is a start view, never inside a wall.
    const start = closestStart(view.position);
    const here = Math.hypot(start.position.x - view.position.x, start.position.y - view.position.y) < NEAR_START * scene.unit;
    const place = start.position.clone();
    if (scene.aerial) place.z = eyeHeight(place);  // photographed from the air: down to the ground
    flyTo(place, here ? view.yaw : start.yaw, 0, here ? 0.3 : 0.8);
    return start;
  };

  /* ---------- one finger / left button: look or orbit; two fingers / right button: move ---------- */
  const look = (dx, dy, width) => {
    turnYaw += dx / width * LOOK;
    turnPitch += dy / width * LOOK;
  };
  const orbit = (dx, dy) => {
    const yaw = -dx / canvas.clientWidth * 5;
    const pitch = clampPitch(view.pitch - dy / canvas.clientHeight * 2) - view.pitch;
    const arm = view.position.clone().sub(drag.pivot).applyAxisAngle(side(), pitch).applyAxisAngle(UP, yaw);
    view.position.copy(drag.pivot).add(arm);
    view.yaw += yaw;
    view.pitch += pitch;
  };
  const beginPan = (x, y) => {
    drag.pivot = pivotAt(x, y);
    const ray = rayAt(x, y);
    // Grab the ground plane; with a level view that plane runs away, so grab a plane facing the camera.
    const normal = Math.abs(ray.direction.z) > 0.25 && mode === "cloud" ? UP : direction();
    drag.plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, drag.pivot);
    drag.start = view.position.clone();
  };
  const pan = (x, y) => {
    const ray = rayAt(x, y);
    ray.origin.copy(drag.start);
    const point = ray.intersectPlane(drag.plane, new THREE.Vector3());
    if (!point || point.distanceTo(drag.start) > 20 * drag.pivot.distanceTo(drag.start)) return;
    const to = drag.start.clone().add(drag.pivot).sub(point);
    if (mode === "eye") walk(to);
    else view.position.copy(to);
  };
  /* Eye level only: to `to`, or along the edge of what the photos show. From a place outside, every step towards the closest capture
     position is allowed, so it is always left again. The height follows the floor with the distance walked: softly on a floor and in the
     garden, and on stairs never more than 4 cm late, unless they are steeper than one can walk. */
  let turnFirst = 1;
  const walk = to => {
    const from = view.position.clone(), step = to.clone().sub(from).setZ(0);
    const stand = p => {
      const rise = eyeHeight(p.setZ(from.z)) - from.z, walked = Math.hypot(p.x - from.x, p.y - from.y);
      const soft = Math.abs(rise) * (1 - Math.exp(-walked / (0.5 * scene.unit)));
      p.z = from.z + Math.sign(rise) * Math.max(soft, Math.min(Math.abs(rise) - 0.04 * scene.unit, 1.2 * walked));
      return p;
    };
    stand(to);
    const allowed = p => !scene.sight || scene.sight.seen(p) || (!scene.sight.seen(from) && scene.sight.closer(from, p));
    if (!step.lengthSq()) return;
    if (allowed(to)) { view.position.copy(to); return; }
    for (const degrees of [20, 40, 60, 80]) {
      for (const sign of [turnFirst, -turnFirst]) {
        const angle = sign * degrees * Math.PI / 180;
        const beside = stand(step.clone().applyAxisAngle(UP, angle).multiplyScalar(Math.cos(angle)).add(from));
        if (allowed(beside)) { turnFirst = sign; view.position.copy(beside); return; }
      }
    }
  };
  const moveBy = (right, up, forward) => {
    const ahead = direction();
    if (mode === "eye") { ahead.z = 0; ahead.normalize(); up = 0; }
    const to = view.position.clone().addScaledVector(side(), right).addScaledVector(ahead, forward).addScaledVector(UP, up);
    if (mode === "eye") walk(to);
    else view.position.copy(to);
  };
  const fingers = () => {
    const [a, b] = [...pointers.values()];
    return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, span: Math.max(Math.hypot(a.x - b.x, a.y - b.y), 1) };
  };
  const flyToPoint = (x, y) => {
    const hit = pickAt(x, y);
    if (!hit) return;
    const distance = hit.distanceTo(view.position);
    view.radius = Math.max(0.2 * scene.unit, distance * 0.3);
    flyTo(hit.clone().addScaledVector(direction(), -view.radius), view.yaw, view.pitch, 0.6);
  };

  const beginDrag = event => {
    drag = { x: event.clientX, y: event.clientY, right: event.button === 2 || event.button === 1, moved: 0, time: performance.now() };
    if (pointers.size === 2) {
      drag.fingers = fingers();
      if (mode === "cloud") drag.pivot = pivotAt(drag.fingers.x, drag.fingers.y);
    } else if (drag.right) beginPan(event.clientX, event.clientY);
    else if (mode === "cloud") drag.pivot = pivotAt(event.clientX, event.clientY);
  };
  canvas.addEventListener("pointerdown", event => {
    canvas.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (pointers.size > 2) return;
    stop();
    canvas.classList.add("is-dragging");
    beginDrag(event);
  });
  canvas.addEventListener("pointermove", event => {
    if (!pointers.has(event.pointerId) || !drag) return;
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    if (drag.fingers) {
      if (pointers.size < 2) return;  // the finger left over from a two-finger gesture does nothing
      const now = fingers(), before = drag.fingers;
      drag.fingers = now;
      const metres = view.radius * 2 * Math.tan(camera.fov * Math.PI / 360) / canvas.clientHeight;
      if (mode === "cloud") {
        const factor = Math.min(2, Math.max(0.5, before.span / now.span));
        view.position.sub(drag.pivot).multiplyScalar(factor).add(drag.pivot);
        view.radius = Math.max(0.05, view.radius * factor);
        const shiftBy = side().multiplyScalar(-(now.x - before.x) * metres)
          .add(side().cross(direction()).multiplyScalar((now.y - before.y) * metres));
        view.position.add(shiftBy);
        drag.pivot.add(shiftBy);
      } else {
        const reach = 6 * scene.speed / canvas.clientHeight;  // m per pixel
        moveBy(-(now.x - before.x) * reach, (now.y - before.y) * reach, (now.span - before.span) * reach);
      }
      return;
    }
    const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
    drag.x = event.clientX;
    drag.y = event.clientY;
    drag.moved += Math.hypot(dx, dy);
    if (drag.right) pan(event.clientX, event.clientY);
    else if (mode === "cloud") orbit(dx, dy);
    else look(dx, dy, Math.max(canvas.clientWidth, canvas.clientHeight));
  });
  const endPointer = event => {
    if (!pointers.delete(event.pointerId)) return;
    if (pointers.size || !drag) return;
    canvas.classList.remove("is-dragging");
    const tap = event.type === "pointerup" && event.pointerType === "touch" && !drag.fingers && drag.moved < 10 && performance.now() - drag.time < 350;
    drag = null;
    if (!tap) return;
    if (lastTap && performance.now() - lastTap.time < 350 && Math.hypot(event.clientX - lastTap.x, event.clientY - lastTap.y) < 40) {
      lastTap = null;
      if (mode === "cloud") flyToPoint(event.clientX, event.clientY);
    } else lastTap = { x: event.clientX, y: event.clientY, time: performance.now() };
  };
  canvas.addEventListener("pointerup", endPointer);
  canvas.addEventListener("pointercancel", endPointer);
  canvas.addEventListener("contextmenu", event => event.preventDefault());
  canvas.addEventListener("dblclick", event => { if (mode === "cloud") flyToPoint(event.clientX, event.clientY); });
  canvas.addEventListener("wheel", event => {
    event.preventDefault();
    flight = null;
    const pixels = event.deltaY * (event.deltaMode === 1 ? 33 : event.deltaMode === 2 ? 400 : 1);
    const notches = -Math.max(-3, Math.min(3, pixels / 100));  // a touchpad sends many small steps
    if (mode !== "cloud") { wheel += notches * WHEEL_SECONDS * scene.speed * (shift ? FAST : 1); return; }
    const target = view.position.clone().add(zoom);
    const hit = pivotAt(event.clientX, event.clientY);
    const ahead = hit.clone().sub(view.position).normalize();
    target.addScaledVector(ahead, hit.distanceTo(target) * 0.2 * notches);
    zoom.subVectors(target, view.position);
    view.radius = hit.distanceTo(target);
  }, { passive: false });

  /* ---------- keyboard ---------- */
  window.addEventListener("keydown", event => {
    shift = event.shiftKey;
    if (event.ctrlKey || event.metaKey || event.altKey || !KEYS[event.code] || /^(SELECT|INPUT)$/.test(event.target.tagName)) return;
    event.preventDefault();
    flight = null;
    held.set(event.code, KEYS[event.code]);
  });
  window.addEventListener("keyup", event => { shift = event.shiftKey; held.delete(event.code); });
  window.addEventListener("blur", () => { held.clear(); shift = false; });  // without focus the release never arrives

  /* One frame; true while the picture still changes. */
  const before = new THREE.Vector3();
  const update = seconds => {
    const dt = Math.min(seconds, 0.25), changed = jumped;
    jumped = false;
    before.copy(view.position);
    const yaw = view.yaw, pitch = view.pitch;
    if (flight) {
      const f = flight;
      f.time += dt;
      const t = f.seconds ? Math.min(1, f.time / f.seconds) : 1, s = t * t * (3 - 2 * t);
      view.position.lerpVectors(f.from.position, f.position, s);
      view.yaw = f.from.yaw + f.turn * s;
      view.pitch = f.from.pitch + (f.pitch - f.from.pitch) * s;
      if (t === 1) flight = null;
    } else {
      const turn = 1 - Math.exp(-50 * dt);
      view.yaw += turnYaw * turn;
      view.pitch = clampPitch(view.pitch + turnPitch * turn);
      turnYaw *= 1 - turn;
      turnPitch *= 1 - turn;
      const moves = new Set(held.values());
      const axis = (plus, minus) => (moves.has(plus) ? 1 : 0) - (moves.has(minus) ? 1 : 0);
      const step = scene.speed * (shift ? FAST : 1) * dt;
      const roll = wheel * (1 - Math.exp(-10 * dt));
      wheel -= roll;
      if (moves.size || Math.abs(roll) > 1e-5) moveBy(axis("right", "left") * step, axis("up", "down") * step, axis("forward", "back") * step + roll);
      if (zoom.lengthSq() > 1e-8) {
        const fade = Math.pow(0.5, 20 * dt);
        view.position.addScaledVector(zoom, 1 - fade);
        zoom.multiplyScalar(fade);
      }
    }
    applyCamera();
    return Boolean(changed || flight || drag || held.size) || !before.equals(view.position) || yaw !== view.yaw || pitch !== view.pitch;
  };

  return { view, goTo, setMode, update, press: code => { flight = null; held.set(code, KEYS[code]); }, release: code => held.delete(code), get mode() { return mode; } };
}
