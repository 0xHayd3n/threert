// Blood-accelerated 2D Tactical Grid Pathfinding (JPS, Lazy Theta*) and Exact 2D Euclidean
// Distance Transform (Felzenszwalb-Huttenlocher) with zero-dependency JS fallbacks (`three-rattle/grid-nav`).
import { bloodEngine, bloodScratch } from './engine_abi.mjs';

const f32 = Math.fround;
const distance = (dx, dy) => f32(Math.sqrt(f32(f32(dx * dx) + f32(dy * dy))));

// Match grid_los_impl's sampling and float32 cell-boundary decisions. Ordinary
// Bresenham can visit different cells, making an otherwise valid path fail LOS.
function jsGridLos(pass, n, x0, y0, x1, y1) {
  const sx = x0 | 0, sy = y0 | 0, tx = x1 | 0, ty = y1 | 0;
  if (sx < 0 || sy < 0 || tx < 0 || ty < 0 || sx >= n || sy >= n || tx >= n || ty >= n) return false;
  if (!pass[sy * n + sx]) return false;
  const dx = tx - sx, dy = ty - sy;
  const steps = Math.max(2, Math.floor(f32(f32(distance(dx, dy) * 2.25) + f32(0.999999))));
  const inv = f32(1 / steps);
  let px = sx, py = sy;
  for (let i = 1; i <= steps; i++) {
    const t = f32(i * inv);
    const x = Math.floor(f32(f32(sx + f32(dx * t)) + 0.5));
    const y = Math.floor(f32(f32(sy + f32(dy * t)) + 0.5));
    if (!pass[y * n + x]) return false;
    if (x !== px && y !== py && (!pass[y * n + px] || !pass[py * n + x])) return false;
    px = x; py = y;
  }
  return true;
}

/**
 * Supercover line-of-sight check on an `n x n` passability grid (`passable[i] !== 0`).
 */
export function hasGridLineOfSight(passable, size, x0, y0, x1, y1) {
  const n = size | 0;
  if (n <= 0 || !passable || passable.length < n * n) return false;
  const bw = bloodEngine;
  if (bw?.blood_grid_los) {
    const total = n * n;
    const hit = bloodScratch(total, (ptr, w) => {
      new Uint8Array(w.memory.buffer, ptr, total).set(passable.subarray ? passable.subarray(0, total) : passable.slice(0, total));
      return w.blood_grid_los(ptr, total, n >>> 0, x0 | 0, y0 | 0, x1 | 0, y1 | 0);
    });
    if (hit !== null && hit >= 0) return hit === 1;
  }
  return jsGridLos(passable, n, x0, y0, x1, y1);
}

function jsAStar2D(pass, n, sx, sy, gx, gy, maxExp, anyAngle) {
  if (sx < 0 || sy < 0 || gx < 0 || gy < 0 || sx >= n || sy >= n || gx >= n || gy >= n) return null;
  if (!pass[sy * n + sx] || !pass[gy * n + gx]) return null;
  if (sx === gx && sy === gy) return [{ x: sx, y: sy }];
  if (anyAngle && jsGridLos(pass, n, sx, sy, gx, gy)) return [{ x: sx, y: sy }, { x: gx, y: gy }];
  const total = n * n;
  const gScore = new Float32Array(total).fill(Infinity);
  const parent = new Int32Array(total).fill(-1);
  const closed = new Uint8Array(total);
  const startId = sy * n + sx;
  const goalId = gy * n + gx;
  gScore[startId] = 0;
  parent[startId] = startId;
  const heapId = [startId];
  const heapF = [distance(gx - sx, gy - sy)];
  const push = (id, f) => {
    let i = heapId.length;
    heapId.push(id); heapF.push(f);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (heapF[p] <= f) break;
      heapId[i] = heapId[p]; heapF[i] = heapF[p];
      i = p;
    }
    heapId[i] = id; heapF[i] = f;
  };
  const pop = () => {
    const id = heapId[0];
    const lastId = heapId.pop(), lastF = heapF.pop();
    if (heapId.length) {
      let i = 0;
      const len = heapId.length;
      while (i < (len >> 1)) {
        let child = (i << 1) + 1;
        if (child + 1 < len && heapF[child + 1] < heapF[child]) child++;
        if (lastF <= heapF[child]) break;
        heapId[i] = heapId[child]; heapF[i] = heapF[child];
        i = child;
      }
      heapId[i] = lastId; heapF[i] = lastF;
    }
    return id;
  };
  const DIRS = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]];
  const canStep = (x, y, nx, ny) => nx >= 0 && ny >= 0 && nx < n && ny < n && pass[ny * n + nx]
    && (x === nx || y === ny || (pass[y * n + nx] && pass[ny * n + x]));
  let expanded = 0;
  while (heapId.length && expanded < maxExp) {
    const cur = pop();
    if (closed[cur]) continue;
    const cx = cur % n, cy = (cur / n) | 0, par = parent[cur];
    // Lazy Theta* assumes LOS on expansion. Validate that edge when popped,
    // including at the goal, before any further node can inherit it.
    if (anyAngle && cur !== startId && !jsGridLos(pass, n, par % n, (par / n) | 0, cx, cy)) {
      let best = Infinity, bestParent = -1;
      for (let d = 0; d < 8; d++) {
        const nx = cx + DIRS[d][0], ny = cy + DIRS[d][1], id = ny * n + nx;
        if (!closed[id] || !canStep(cx, cy, nx, ny)) continue;
        const cost = f32(gScore[id] + (d < 4 ? 1 : f32(Math.SQRT2)));
        if (cost < best) { best = cost; bestParent = id; }
      }
      if (bestParent < 0) continue;
      gScore[cur] = best;
      parent[cur] = bestParent;
    }
    closed[cur] = 1;
    expanded++;
    if (cur === goalId) {
      const pts = [];
      let p = goalId, guard = 0;
      while (p >= 0 && guard++ < total) {
        pts.push({ x: p % n, y: (p / n) | 0 });
        if (p === startId || parent[p] === p) break;
        p = parent[p];
      }
      pts.reverse();
      return pts;
    }
    const pEff = anyAngle ? parent[cur] : cur;
    const pex = pEff % n, pey = (pEff / n) | 0;
    const pg = gScore[pEff];
    for (let d = 0; d < 8; d++) {
      const dx = DIRS[d][0], dy = DIRS[d][1];
      const nx = cx + dx, ny = cy + dy;
      if (!canStep(cx, cy, nx, ny)) continue;
      const nid = ny * n + nx;
      if (closed[nid]) continue;
      const ng = f32(pg + distance(nx - pex, ny - pey));
      if (f32(ng + f32(1e-5)) < gScore[nid]) {
        gScore[nid] = ng;
        parent[nid] = pEff;
        push(nid, f32(ng + distance(gx - nx, gy - ny)));
      }
    }
  }
  return null;
}

function runBloodGridSearch(fnName, passable, size, sx, sy, gx, gy, opts = null) {
  const n = size | 0;
  const maxExp = (opts?.maxExpansions ?? Math.max(4096, n * n)) >>> 0;
  if (n <= 0 || !passable || passable.length < n * n) return null;
  const bw = bloodEngine;
  if (bw?.[fnName]) {
    const total = n * n;
    const heapCap = Math.max(256, total * 2);
    const maxPts = Math.min(4096, total);
    const align16 = v => (v + 15) & ~15;
    let o = 0;
    const offPass = o; o = align16(o + total);
    const offG = o; o = align16(o + total * 4);
    const offPar = o; o = align16(o + total * 4);
    const offClo = o; o = align16(o + total);
    const offHId = o; o = align16(o + heapCap * 4);
    const offHF = o; o = align16(o + heapCap * 4);
    const offOut = o; o = align16(o + maxPts * 8);
    const offSt = o; o = align16(o + 16);
    const res = bloodScratch(o, (ptr, w) => {
      new Uint8Array(w.memory.buffer, ptr + offPass, total).set(passable.subarray ? passable.subarray(0, total) : passable.slice(0, total));
      const count = w[fnName](
        ptr + offPass, total, n >>> 0,
        sx | 0, sy | 0, gx | 0, gy | 0, maxExp,
        ptr + offG, total,
        ptr + offPar, total,
        ptr + offClo, total,
        ptr + offHId, heapCap,
        ptr + offHF, heapCap,
        ptr + offOut, maxPts * 2,
        ptr + offSt, 2
      );
      if (count < 0) return undefined;
      if (count === 0) return null;
      const xy = new Int32Array(w.memory.buffer, ptr + offOut, count * 2);
      const pts = new Array(count);
      for (let i = 0; i < count; i++) pts[i] = { x: xy[i * 2], y: xy[i * 2 + 1] };
      return pts;
    });
    if (res !== undefined) return res;
  }
  return jsAStar2D(passable, n, sx | 0, sy | 0, gx | 0, gy | 0, maxExp, fnName === 'blood_lazy_theta_find_path');
}

/** Jump Point Search on an `n x n` uniform passability grid (`passable[i] !== 0`). */
export function findPathJPS(passable, size, sx, sy, gx, gy, opts = null) {
  return runBloodGridSearch('blood_jps_find_path', passable, size, sx, sy, gx, gy, opts);
}

/** Any-angle Lazy Theta* pathfinding on an `n x n` passability grid (`passable[i] !== 0`). */
export function findPathLazyTheta(passable, size, sx, sy, gx, gy, opts = null) {
  return runBloodGridSearch('blood_lazy_theta_find_path', passable, size, sx, sy, gx, gy, opts);
}

function jsEdt1D(f, d, len, v, z) {
  const INF = 1e12;
  let k = 0;
  v[0] = 0;
  z[0] = -INF;
  z[1] = INF;
  for (let q = 1; q < len; q++) {
    let s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = INF;
  }
  k = 0;
  for (let q = 0; q < len; q++) {
    while (z[k + 1] < q) k++;
    const diff = q - v[k];
    d[q] = diff * diff + f[v[k]];
  }
}

/**
 * Exact Felzenszwalb-Huttenlocher 2D Euclidean Distance Transform on an `n x n` obstacle grid
 * (`blocked[i] !== 0` = obstacle). Outputs clearance distance in `cellSize` units.
 */
export function computeDistanceField2D(blocked, size, cellSize = 1, out = null) {
  const n = size | 0;
  const total = n * n;
  const dst = out && out.length >= total ? out : new Float32Array(total);
  if (n < 2 || !blocked || blocked.length < total) return dst;
  const bw = bloodEngine;
  if (bw?.blood_edt_2d) {
    const align16 = v => (v + 15) & ~15;
    let o = 0;
    const offBlk = o; o = align16(o + total);
    const offGrid = o; o = align16(o + total * 8);
    const offF = o; o = align16(o + n * 8);
    const offD = o; o = align16(o + n * 8);
    const offV = o; o = align16(o + n * 4);
    const offZ = o; o = align16(o + (n + 1) * 8);
    const offOut = o; o = align16(o + total * 4);
    const ok = bloodScratch(o, (ptr, w) => {
      new Uint8Array(w.memory.buffer, ptr + offBlk, total).set(blocked.subarray ? blocked.subarray(0, total) : blocked.slice(0, total));
      const rc = w.blood_edt_2d(
        ptr + offBlk, total, n >>> 0, cellSize,
        ptr + offGrid, total,
        ptr + offF, n,
        ptr + offD, n,
        ptr + offV, n,
        ptr + offZ, n + 1,
        ptr + offOut, total
      );
      if (rc < 0) return false;
      dst.set(new Float32Array(w.memory.buffer, ptr + offOut, total), 0);
      return true;
    });
    if (ok) return dst;
  }
  const INF = 1e12;
  const grid = new Float64Array(total);
  let anyBlocked = false;
  for (let i = 0; i < total; i++) {
    if (blocked[i]) { grid[i] = 0; anyBlocked = true; }
    else grid[i] = INF;
  }
  if (!anyBlocked) { dst.fill(10000); return dst; }
  const f = new Float64Array(n), d = new Float64Array(n), v = new Int32Array(n), z = new Float64Array(n + 1);
  for (let x = 0; x < n; x++) {
    for (let y = 0; y < n; y++) f[y] = grid[y * n + x];
    jsEdt1D(f, d, n, v, z);
    for (let y = 0; y < n; y++) grid[y * n + x] = d[y];
  }
  for (let y = 0; y < n; y++) {
    const row = y * n;
    for (let x = 0; x < n; x++) f[x] = grid[row + x];
    jsEdt1D(f, d, n, v, z);
    for (let x = 0; x < n; x++) dst[row + x] = Math.sqrt(Math.max(0, d[x])) * cellSize;
  }
  return dst;
}

/** Convenience stateful wrapper for 2D grid navigation + cached clearance EDT. */
export class GridNavMap {
  constructor(size, { cellSize = 1, passable = null } = {}) {
    this.size = size | 0;
    this.cellSize = cellSize;
    this.passable = passable ? new Uint8Array(passable) : new Uint8Array(this.size * this.size).fill(1);
    this.blocked = new Uint8Array(this.size * this.size);
    this.clearance = new Float32Array(this.size * this.size);
    this._syncBlocked();
    this._clearanceDirty = true;
  }
  _syncBlocked() {
    for (let i = 0; i < this.passable.length; i++) this.blocked[i] = this.passable[i] ? 0 : 1;
  }
  setBlocked(x, y, isBlocked = true) {
    const ix = x | 0, iy = y | 0;
    if (ix < 0 || iy < 0 || ix >= this.size || iy >= this.size) return this;
    const idx = iy * this.size + ix;
    this.blocked[idx] = isBlocked ? 1 : 0;
    this.passable[idx] = isBlocked ? 0 : 1;
    this._clearanceDirty = true;
    return this;
  }
  updateClearance() {
    computeDistanceField2D(this.blocked, this.size, this.cellSize, this.clearance);
    this._clearanceDirty = false;
    return this.clearance;
  }
  clearanceAt(x, y) {
    if (this._clearanceDirty) this.updateClearance();
    const ix = x | 0, iy = y | 0;
    if (ix < 0 || iy < 0 || ix >= this.size || iy >= this.size) return 0;
    return this.clearance[iy * this.size + ix];
  }
  hasLineOfSight(x0, y0, x1, y1) {
    return hasGridLineOfSight(this.passable, this.size, x0, y0, x1, y1);
  }
  findPath(sx, sy, gx, gy, { mode = 'theta', maxExpansions } = {}) {
    const opts = maxExpansions ? { maxExpansions } : null;
    return mode === 'jps'
      ? findPathJPS(this.passable, this.size, sx, sy, gx, gy, opts)
      : findPathLazyTheta(this.passable, this.size, sx, sy, gx, gy, opts);
  }
}
