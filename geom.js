// Pure geometry for hand mode (no imports, so it's unit-testable in Node).
export const THUMB_TIP = 4, INDEX_MCP = 5, WRIST = 0;

// Homography H mapping src[i] -> dst[i] (four points each). Returns h[8] (h8 = 1).
export function solveHomography(src, dst) {
  const A = [], b = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i], [u, vv] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
    A.push([0, 0, 0, x, y, 1, -vv * x, -vv * y]); b.push(vv);
  }
  const n = 8, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const d = M[c][c] || 1e-9;
    for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c] / d; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  return M.map((r, i) => r[n] / (r[i] || 1e-9));
}
export function applyH(h, [x, y]) {
  const w = h[6] * x + h[7] * y + 1;
  return [(h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w];
}

// A tap = the thumb tip dwells (velocity dips) after moving. push() returns the point on a tap.
export class TapDetector {
  constructor({ moveThresh = 0.015, dwellThresh = 0.004, cooldownMs = 250 } = {}) {
    Object.assign(this, { moveThresh, dwellThresh, cooldownMs });
    this.prev = null; this.armed = false; this.last = -1e9;
  }
  push(pt, now) {
    if (!pt) { this.prev = null; return null; }
    let tap = null;
    if (this.prev) {
      const d = Math.hypot(pt[0] - this.prev[0], pt[1] - this.prev[1]);
      if (d > this.moveThresh) this.armed = true;
      else if (this.armed && d < this.dwellThresh && now - this.last > this.cooldownMs) { tap = pt; this.armed = false; this.last = now; }
    }
    this.prev = pt; return tap;
  }
}
