// SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
/* Where eye level may go. Behind a hedge or a wall that nobody photographed the splat is black or smeared: a place counts as
   seen when at least one of the closest capture positions is in straight sight. */
const CELL = 0.1, MARGIN = 6;  // m; the grid reaches this far beyond the capture positions
const MOST_CELLS = 1 << 26;  // bytes: 100 x 65 x 10 m with full detail, larger sites get coarser cells
const MOST = 4;  // more opaque splats than this in a cube of two cells block the view
const NEAREST = 8;

/* ground: [[x, y, z, floor]]. Returns { seen(p), closer(from, to) }: whether p is seen, and whether a step leads towards the capture closest to `from`. */
export function createSight(mesh, ground, bounds, unit) {
  const low = [0, 1, 2].map(axis => Math.min(...ground.map(row => row[axis])) - (axis < 2 ? MARGIN : 1) * unit);
  const high = [0, 1, 2].map(axis => Math.max(...ground.map(row => row[axis])) + (axis < 2 ? MARGIN : 1) * unit);
  if (bounds) for (const axis of [0, 1, 2]) {  // outside there is only background
    low[axis] = Math.max(low[axis], bounds.min.getComponent(axis));
    high[axis] = Math.min(high[axis], bounds.max.getComponent(axis));
  }
  const span = high.map((value, axis) => Math.max(value - low[axis], CELL * unit));
  const cell = Math.max(CELL * unit, Math.cbrt(span[0] * span[1] * span[2] / MOST_CELLS));
  const [nx, ny, nz] = span.map(length => Math.ceil(length / cell) + 1);
  const counts = new Uint8Array(nx * ny * nz);
  mesh.eachOpaque(0.4, (x, y, z) => {
    if (x < low[0] || y < low[1] || z < low[2] || x > high[0] || y > high[1] || z > high[2]) return;
    const at = (Math.floor((z - low[2]) / cell) * ny + Math.floor((y - low[1]) / cell)) * nx + Math.floor((x - low[0]) / cell);
    if (counts[at] < 255) counts[at] += 1;
  });

  const blocked = (x, y, z) => {
    const i = Math.round((x - low[0]) / cell), j = Math.round((y - low[1]) / cell), k = Math.round((z - low[2]) / cell);
    let sum = 0;
    for (let c = Math.max(0, k - 1); c <= k && c < nz; c++) {
      for (let b = Math.max(0, j - 1); b <= j && b < ny; b++) {
        for (let a = Math.max(0, i - 1); a <= i && a < nx; a++) sum += counts[(c * ny + b) * nx + a];
      }
    }
    return sum > MOST;
  };
  const free = (p, [x, y, z], distance) => {
    const steps = Math.max(1, Math.ceil(distance / cell));
    for (let s = 0; s <= steps; s++) {  // with p itself: inside a thin hedge the far side is no way on
      const t = s / steps;
      if (blocked(p.x + (x - p.x) * t, p.y + (y - p.y) * t, p.z + (z - p.z) * t)) return false;
    }
    return true;
  };
  const distanceTo = (p, row) => Math.hypot(row[0] - p.x, row[1] - p.y, row[2] - p.z);
  return {
    seen(p) {
      const rows = ground.map(row => [distanceTo(p, row), row]).sort((a, b) => a[0] - b[0]).slice(0, NEAREST);
      return rows.some(([distance, row]) => free(p, row, distance));
    },
    closer(from, to) {
      const row = ground.reduce((best, next) => (distanceTo(from, next) < distanceTo(from, best) ? next : best));
      return distanceTo(to, row) < distanceTo(from, row) - 1e-6;
    },
  };
}
