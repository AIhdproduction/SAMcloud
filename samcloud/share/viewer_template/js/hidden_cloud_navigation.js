// SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
function installHiddenCloudNavigation(viewer, THREE, cloudHidden, getIfcGroup) {
  const earth = viewer.earthControls;
  const canvas = viewer.renderer.domElement;
  const raycaster = new THREE.Raycaster();
  let lastPivot = null;
  let panPlane = null;
  let panStart = null;

  function rayAt(mouse, camera) {
    raycaster.setFromCamera({
      x: 2 * mouse.x / canvas.clientWidth - 1,
      y: 1 - 2 * mouse.y / canvas.clientHeight,
    }, camera);
    return raycaster.ray;
  }

  function ifcHit(mouse, camera) {
    rayAt(mouse, camera);
    const group = getIfcGroup();
    if (!group?.visible) return null;
    const meshes = [];
    group.traverseVisible(object => { if (object.isMesh) meshes.push(object); });
    const hits = raycaster.intersectObjects(meshes, false);
    return hits.find(({ point, object }) =>
      !object.material.clippingPlanes?.some(plane => plane.distanceToPoint(point) < 0))?.point;
  }

  function navigationPivot(hit) {
    if (hit) lastPivot = hit;
    if (!lastPivot) {
      const box = viewer.getBoundingBox(viewer.scene.pointclouds).clone();
      const group = getIfcGroup();
      if (group) box.expandByObject(group);
      lastPivot = box.isEmpty() ? viewer.scene.view.getPivot() : box.getCenter(new THREE.Vector3());
    }
    return lastPivot;
  }

  // EarthControls clears its drag pivot on mouseup. Keep it for the next gesture over empty space.
  const [mouseDown] = earth._listeners.mousedown;
  earth._listeners.mousedown[0] = event => {
    panPlane = null;
    if (!cloudHidden()) {
      mouseDown(event);
      if (earth.pivot) lastPivot = earth.pivot.clone();
      return;
    }
    const camera = viewer.scene.getActiveCamera();
    const hit = ifcHit(event.mouse, camera);
    const pivot = navigationPivot(hit);
    earth.pivot = pivot;
    earth.camStart = camera.clone();
    earth.pivotIndicator.position.copy(pivot);
    earth.pivotIndicator.visible = !!hit;

    // Panning needs an anchor under the pointer even when the orbit pivot is off centre.
    const ray = raycaster.ray;
    if (!hit || Math.abs(ray.direction.z) < 0.01) {
      panStart = hit || ray.at(camera.position.distanceTo(pivot), new THREE.Vector3());
      const normal = Math.abs(ray.direction.z) < 0.01 ? viewer.scene.view.direction : new THREE.Vector3(0, 0, 1);
      panPlane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, panStart);
    }
  };

  // Both viewers bind the physical right button to pan.
  const [drag] = earth._listeners.drag;
  earth._listeners.drag[0] = event => {
    if (!panPlane || !earth.camStart || event.drag.object !== null || event.drag.mouse !== Potree.MOUSE.RIGHT) {
      return drag(event);
    }
    if (event.drag.startHandled === undefined) {
      event.drag.startHandled = true;
      earth.dispatchEvent({ type: "start" });
    }
    const point = rayAt(event.drag.end, earth.camStart).intersectPlane(panPlane, new THREE.Vector3());
    if (point) {
      const offset = point.subVectors(panStart, point);
      viewer.scene.view.position.copy(earth.camStart.position).add(offset);
      lastPivot = earth.pivot.clone().add(offset);
    }
  };

  // Supply the wheel impulse at the same rate as EarthControls and let its update apply the damping.
  const update = earth.update.bind(earth);
  earth.update = delta => {
    if (earth.wheelDelta && cloudHidden()) {
      const view = viewer.scene.view;
      const hit = ifcHit(viewer.inputHandler.mouse, viewer.scene.getActiveCamera());
      const pivot = navigationPivot(hit);
      const target = view.position.clone().add(earth.zoomDelta);
      const direction = pivot.clone().sub(view.position).normalize();
      target.addScaledVector(direction, target.distanceTo(pivot) * 0.2 * earth.wheelDelta);
      earth.zoomDelta.subVectors(target, view.position);
      view.radius = target.distanceTo(pivot);
      viewer.setMoveSpeed(view.radius / 2.5);
      earth.wheelDelta = 0;
    }
    update(delta);
  };
}
