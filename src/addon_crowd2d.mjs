// Blood-accelerated 2D Crowd Steering Suite (`three-rattle/crowd2d`):
//   - RVO2 2D ORCA linear-programming velocity obstacles (`blood_orca_batch`)
//   - Helbing anisotropic Social Force + giant-unit parting + hazard scatter (`blood_social_force_batch`)
//   - Fused single-pass crowd steering (`blood_land_crowd_step`)
//   - Priority Inheritance with Backtracking cooperative grid unjamming (`blood_pibt_step`)
// Zero-dependency JS fallbacks included when Blood WASM is not attached.
import { bloodEngine, bloodScratch } from './engine_abi.mjs';

const EPS = 1e-6;
const det2 = (ax, ay, bx, by) => ax * by - ay * bx;

function orcaResp(aCls, aMov, bCls, bMov) {
  const aH = aCls > 6, bH = bCls > 6;
  if (!aH && bH) return bMov ? 0.94 : 0.82;
  if (aH && !bH) return 0.08;
  if (aMov && !bMov) return 0.85;
  if (!aMov && bMov) return 0.15;
  return 0.5;
}

function jsOrcaSingle(a, agents, horizon) {
  const invH = 1 / horizon;
  const pvx = Number.isFinite(a.prefVx) ? a.prefVx : (a.vx || 0);
  const pvy = Number.isFinite(a.prefVy) ? a.prefVy : (a.vy || 0);
  const avx = Number.isFinite(a.vx) ? a.vx : pvx;
  const avy = Number.isFinite(a.vy) ? a.vy : pvy;
  const maxSpeed = Math.max(1, a.maxSpeed || Math.hypot(pvx, pvy) || 30);
  const rA = Math.max(2, a.radius || 5);
  const lx = [], ly = [], dx = [], dy = [];
  for (let i = 0; i < agents.length && lx.length < 16; i++) {
    const b = agents[i];
    if (!b || b === a) continue;
    const rx = (b.x || 0) - (a.x || 0), ry = (b.y || 0) - (a.y || 0);
    const d2 = rx * rx + ry * ry;
    const cr = rA + Math.max(2, b.radius || 5);
    const bvx = Number.isFinite(b.vx) ? b.vx : 0, bvy = Number.isFinite(b.vy) ? b.vy : 0;
    const reach = cr + (maxSpeed + Math.hypot(bvx, bvy)) * horizon;
    if (d2 > reach * reach) continue;
    const rvx = avx - bvx, rvy = avy - bvy;
    let ux = 0, uy = 0, dirX = 0, dirY = 0;
    if (d2 > cr * cr) {
      const wx = rvx - invH * rx, wy = rvy - invH * ry;
      const w2 = wx * wx + wy * wy, dp = wx * rx + wy * ry;
      if (dp < 0 && dp * dp > cr * cr * w2) {
        const wl = Math.sqrt(w2) || EPS;
        dirX = wy / wl; dirY = -wx / wl;
        const push = cr * invH - wl;
        ux = push * (wx / wl); uy = push * (wy / wl);
      } else {
        const leg = Math.sqrt(Math.max(0, d2 - cr * cr));
        let cross = det2(rx, ry, wx, wy);
        if (Math.abs(cross) < 1e-4) cross = -1;
        if (cross > 0) { dirX = (rx * leg - ry * cr) / d2; dirY = (rx * cr + ry * leg) / d2; }
        else { dirX = -(rx * leg + ry * cr) / d2; dirY = -(-rx * cr + ry * leg) / d2; }
        const proj = rvx * dirX + rvy * dirY;
        ux = proj * dirX - rvx; uy = proj * dirY - rvy;
      }
    } else {
      const invS = 1 / 0.35;
      const wx = rvx - invS * rx, wy = rvy - invS * ry;
      let wl = Math.hypot(wx, wy), uwx, uwy;
      if (wl < EPS) {
        const ang = ((((a.id || 0) * 2654435761) >>> 0) % 360) * (Math.PI / 180);
        uwx = Math.cos(ang); uwy = Math.sin(ang); wl = 0;
      } else { uwx = wx / wl; uwy = wy / wl; }
      dirX = uwy; dirY = -uwx;
      const push = cr * invS - wl;
      ux = push * uwx; uy = push * uwy;
    }
    const resp = orcaResp(a.cls || 5, a.moving !== false, b.cls || 5, b.moving !== false);
    lx.push(avx + resp * ux); ly.push(avy + resp * uy); dx.push(dirX); dy.push(dirY);
  }
  const n = lx.length;
  if (!n) return [pvx, pvy, 0];
  let vx = pvx, vy = pvy;
  const pm = Math.hypot(vx, vy);
  if (pm > maxSpeed && pm > EPS) { vx *= maxSpeed / pm; vy *= maxSpeed / pm; }
  for (let i = 0; i < n; i++) {
    if (det2(dx[i], dy[i], vx - lx[i], vy - ly[i]) >= -EPS) continue;
    const dp = lx[i] * dx[i] + ly[i] * dy[i];
    const disc = dp * dp + maxSpeed * maxSpeed - (lx[i] * lx[i] + ly[i] * ly[i]);
    if (disc < 0) {
      const nx = -dy[i], ny = dx[i];
      const push = Math.min(maxSpeed, Math.max(0, -(nx * (vx - lx[i]) + ny * (vy - ly[i]))));
      vx += nx * push; vy += ny * push;
      continue;
    }
    const sd = Math.sqrt(disc);
    let tl = -dp - sd, tr = -dp + sd, infeas = false;
    for (let j = 0; j < i; j++) {
      const den = det2(dx[i], dy[i], dx[j], dy[j]);
      const num = det2(dx[j], dy[j], lx[i] - lx[j], ly[i] - ly[j]);
      if (Math.abs(den) <= EPS) { if (num < 0) { infeas = true; break; } continue; }
      const t = num / den;
      if (den >= 0) tr = Math.min(tr, t); else tl = Math.max(tl, t);
      if (tl > tr) { infeas = true; break; }
    }
    if (infeas) { vx = vx * 0.6 + (-dy[i]) * maxSpeed * 0.4; vy = vy * 0.6 + dx[i] * maxSpeed * 0.4; }
    else {
      const tOpt = dx[i] * (pvx - lx[i]) + dy[i] * (pvy - ly[i]);
      const tc = tOpt < tl ? tl : tOpt > tr ? tr : tOpt;
      vx = lx[i] + tc * dx[i]; vy = ly[i] + tc * dy[i];
    }
  }
  const fm = Math.hypot(vx, vy);
  if (fm > maxSpeed && fm > EPS) { vx *= maxSpeed / fm; vy *= maxSpeed / fm; }
  return [vx, vy, n];
}

/** Batch 2D ORCA velocity-obstacle LP solver (`[vx, vy, lines]` per agent). */
export function stepOrcaBatch(agents, opts = null, out = null) {
  const n = agents?.length || 0;
  const dst = out && out.length >= n * 3 ? out : new Float32Array(n * 3);
  if (!n) return dst;
  const horizon = opts?.horizon > 0 ? opts.horizon : 1.65;
  const bw = bloodEngine;
  if (bw?.blood_orca_batch && n >= 2) {
    const aBytes = ((n * 11 * 4 + 15) & ~15);
    const pBytes = 16;
    const oBytes = n * 3 * 4;
    const ok = bloodScratch(aBytes + pBytes + oBytes, (ptr, w) => {
      const buf = w.memory.buffer;
      const aArr = new Float32Array(buf, ptr, n * 11);
      for (let i = 0; i < n; i++) {
        const a = agents[i], b = i * 11;
        const pvx = Number.isFinite(a.prefVx) ? a.prefVx : (a.vx || 0);
        const pvy = Number.isFinite(a.prefVy) ? a.prefVy : (a.vy || 0);
        aArr[b] = a.x || 0; aArr[b + 1] = a.y || 0;
        aArr[b + 2] = Number.isFinite(a.vx) ? a.vx : pvx;
        aArr[b + 3] = Number.isFinite(a.vy) ? a.vy : pvy;
        aArr[b + 4] = pvx; aArr[b + 5] = pvy;
        aArr[b + 6] = a.radius || 5; aArr[b + 7] = a.maxSpeed || 0;
        aArr[b + 8] = a.cls ?? 5; aArr[b + 9] = a.moving === false ? 0 : 1;
        aArr[b + 10] = (a.id ?? i) >>> 0;
      }
      new Float32Array(buf, ptr + aBytes, 1)[0] = horizon;
      const rc = w.blood_orca_batch(ptr, n * 11, n >>> 0, ptr + aBytes, 1, ptr + aBytes + pBytes, n * 3);
      if (rc !== n) return false;
      dst.set(new Float32Array(w.memory.buffer, ptr + aBytes + pBytes, n * 3), 0);
      return true;
    });
    if (ok) return dst;
  }
  for (let i = 0; i < n; i++) {
    const [vx, vy, lines] = jsOrcaSingle(agents[i], agents, horizon);
    dst[i * 3] = vx; dst[i * 3 + 1] = vy; dst[i * 3 + 2] = lines;
  }
  return dst;
}

/** Batch Helbing Social Force Model (`[fx, fy, flags]` per agent). */
export function stepSocialForceBatch(agents, hazards = null, opts = null, out = null) {
  const n = agents?.length || 0;
  const dst = out && out.length >= n * 3 ? out : new Float32Array(n * 3);
  if (!n) return dst;
  const lambda = opts?.lambda ?? 0.35;
  const strength = opts?.socialStrength ?? 1.4;
  const range = opts?.socialRange ?? 14.0;
  const maxForce = opts?.maxForce ?? 2.6;
  const nh = hazards?.length || 0;
  const bw = bloodEngine;
  if (bw?.blood_social_force_batch) {
    const aBytes = ((n * 7 * 4 + 15) & ~15);
    const hBytes = ((Math.max(1, nh) * 3 * 4 + 15) & ~15);
    const pBytes = 16;
    const oBytes = n * 3 * 4;
    const ok = bloodScratch(aBytes + hBytes + pBytes + oBytes, (ptr, w) => {
      const buf = w.memory.buffer;
      const aArr = new Float32Array(buf, ptr, n * 7);
      for (let i = 0; i < n; i++) {
        const a = agents[i], b = i * 7;
        aArr[b] = a.x || 0; aArr[b + 1] = a.y || 0;
        aArr[b + 2] = a.vx || 0; aArr[b + 3] = a.vy || 0;
        aArr[b + 4] = Number.isFinite(a.heading) ? a.heading : 0;
        aArr[b + 5] = a.radius || 5; aArr[b + 6] = a.cls ?? 5;
      }
      if (nh > 0) {
        const hArr = new Float32Array(buf, ptr + aBytes, nh * 3);
        for (let i = 0; i < nh; i++) {
          hArr[i * 3] = hazards[i].x || 0; hArr[i * 3 + 1] = hazards[i].y || 0; hArr[i * 3 + 2] = hazards[i].radius || 24;
        }
      }
      const pArr = new Float32Array(buf, ptr + aBytes + hBytes, 4);
      pArr[0] = lambda; pArr[1] = strength; pArr[2] = range; pArr[3] = maxForce;
      const rc = w.blood_social_force_batch(
        ptr, n * 7, n >>> 0,
        ptr + aBytes, Math.max(3, nh * 3), nh >>> 0,
        ptr + aBytes + hBytes, 4,
        ptr + aBytes + hBytes + pBytes, n * 3
      );
      if (rc !== n) return false;
      dst.set(new Float32Array(w.memory.buffer, ptr + aBytes + hBytes + pBytes, n * 3), 0);
      return true;
    });
    if (ok) return dst;
  }
  for (let i = 0; i < n; i++) {
    const a = agents[i], ax = a.x || 0, ay = a.y || 0, ra = Math.max(3, a.radius || 5);
    const avx = a.vx || 0, avy = a.vy || 0, vm = Math.hypot(avx, avy);
    const fx0 = vm > 1 ? avx / vm : Math.cos(a.heading || 0);
    const fy0 = vm > 1 ? avy / vm : Math.sin(a.heading || 0);
    let fx = 0, fy = 0, fl = 0;
    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      const b = agents[j], dx = ax - (b.x || 0), dy = ay - (b.y || 0), d2 = dx * dx + dy * dy;
      if (d2 <= 1e-10) continue;
      const rb = Math.max(3, b.radius || 5), isW = (b.cls ?? 5) > 6 || rb >= 20;
      const cut = ra + rb + (isW ? 48 : 26);
      if (d2 > cut * cut) continue;
      const dist = Math.sqrt(d2), nx = dx / dist, ny = dy / dist;
      const cosP = fx0 * -nx + fy0 * -ny;
      const fov = lambda + (1 - lambda) * ((1 + cosP) * 0.5);
      const mag = (isW ? strength * 2.15 : strength) * Math.exp(Math.min(2.2, (ra + rb - dist) / (isW ? range * 1.65 : range))) * fov;
      fx += nx * mag; fy += ny * mag;
      if (isW && (a.cls ?? 5) <= 6) fl |= 1;
    }
    for (let h = 0; h < nh; h++) {
      const hz = hazards[h], dx = ax - (hz.x || 0), dy = ay - (hz.y || 0), rad = Math.max(24, hz.radius || 24), lim = rad * 1.45;
      const d2 = dx * dx + dy * dy;
      if (d2 > lim * lim) continue;
      const dist = Math.sqrt(d2), nx = dist > 1e-5 ? dx / dist : 1, ny = dist > 1e-5 ? dy / dist : 0;
      const urg = Math.exp(Math.min(2, (rad - dist) / Math.max(12, rad * 0.45))) * 1.9;
      fx += nx * urg; fy += ny * urg; fl |= 2;
    }
    const fm = Math.hypot(fx, fy);
    if (fm > maxForce) { fx *= maxForce / fm; fy *= maxForce / fm; }
    dst[i * 3] = fx; dst[i * 3 + 1] = fy; dst[i * 3 + 2] = fl;
  }
  return dst;
}

/** Fused single-pass crowd steering (`[orcaVx, orcaVy, orcaLines, sfFx, sfFy, flags]` per agent). */
export function stepFusedCrowdBatch(agents, hazards = null, opts = null, out = null) {
  const n = agents?.length || 0;
  const dst = out && out.length >= n * 6 ? out : new Float32Array(n * 6);
  if (!n) return dst;
  const nh = hazards?.length || 0;
  const bw = bloodEngine;
  if (bw?.blood_land_crowd_step) {
    const aBytes = ((n * 13 * 4 + 15) & ~15);
    const hBytes = ((Math.max(1, nh) * 3 * 4 + 15) & ~15);
    const pBytes = 32;
    const oBytes = n * 6 * 4;
    const ok = bloodScratch(aBytes + hBytes + pBytes + oBytes, (ptr, w) => {
      const buf = w.memory.buffer;
      const aArr = new Float32Array(buf, ptr, n * 13);
      for (let i = 0; i < n; i++) {
        const a = agents[i], b = i * 13;
        const pvx = Number.isFinite(a.prefVx) ? a.prefVx : (a.vx || 0);
        const pvy = Number.isFinite(a.prefVy) ? a.prefVy : (a.vy || 0);
        aArr[b] = a.x || 0; aArr[b + 1] = a.y || 0;
        aArr[b + 2] = Number.isFinite(a.vx) ? a.vx : pvx;
        aArr[b + 3] = Number.isFinite(a.vy) ? a.vy : pvy;
        aArr[b + 4] = pvx; aArr[b + 5] = pvy;
        aArr[b + 6] = Number.isFinite(a.heading) ? a.heading : 0;
        aArr[b + 7] = a.radius || 5; aArr[b + 8] = a.maxSpeed || 30;
        aArr[b + 9] = a.cls ?? 5;
        aArr[b + 10] = (a.moving === false ? 0 : 1) | (a.wantSteer === false ? 0 : 2);
        aArr[b + 11] = (a.id ?? i) >>> 0;
        aArr[b + 12] = a.team ?? 0;
      }
      if (nh > 0) {
        const hArr = new Float32Array(buf, ptr + aBytes, nh * 3);
        for (let i = 0; i < nh; i++) {
          hArr[i * 3] = hazards[i].x || 0; hArr[i * 3 + 1] = hazards[i].y || 0; hArr[i * 3 + 2] = hazards[i].radius || 24;
        }
      }
      const pArr = new Float32Array(buf, ptr + aBytes + hBytes, 6);
      pArr[0] = opts?.lambda ?? 0.35; pArr[1] = opts?.socialStrength ?? 1.4;
      pArr[2] = opts?.socialRange ?? 14.0; pArr[3] = opts?.maxForce ?? 2.6;
      pArr[4] = opts?.horizonInf ?? 1.35; pArr[5] = opts?.horizonVeh ?? 1.6;
      const rc = w.blood_land_crowd_step(
        ptr, n * 13, n >>> 0,
        ptr + aBytes, Math.max(3, nh * 3), nh >>> 0,
        ptr + aBytes + hBytes, 6,
        ptr + aBytes + hBytes + pBytes, n * 6
      );
      if (rc !== n) return false;
      dst.set(new Float32Array(w.memory.buffer, ptr + aBytes + hBytes + pBytes, n * 6), 0);
      return true;
    });
    if (ok) return dst;
  }
  const orca = stepOrcaBatch(agents, { horizon: opts?.horizonInf ?? 1.35 });
  const sf = stepSocialForceBatch(agents, hazards, opts);
  for (let i = 0; i < n; i++) {
    dst[i * 6] = orca[i * 3]; dst[i * 6 + 1] = orca[i * 3 + 1]; dst[i * 6 + 2] = orca[i * 3 + 2];
    dst[i * 6 + 3] = sf[i * 3]; dst[i * 6 + 4] = sf[i * 3 + 1];
    dst[i * 6 + 5] = (orca[i * 3 + 2] > 0 ? 1 : 0) | ((sf[i * 3 + 2] & 1) ? 8 : 0) | ((sf[i * 3 + 2] & 2) ? 16 : 0);
  }
  return dst;
}

/** Deterministic PIBT cooperative grid unjamming (`[nextX, nextY, inherited]` per agent). */
export function stepPibtBatch(passable, gridSize, agents, out = null) {
  const n = agents?.length || 0;
  const gn = gridSize | 0;
  const dst = out && out.length >= n * 3 ? out : new Int32Array(n * 3);
  if (!n || gn < 1 || !passable || passable.length < gn * gn) return dst;
  const bw = bloodEngine;
  if (bw?.blood_pibt_step) {
    const total = gn * gn;
    const align16 = v => (v + 15) & ~15;
    let o = 0;
    const offPass = o; o = align16(o + total);
    const offAg = o; o = align16(o + n * 20);
    const offOccNow = o; o = align16(o + total * 4);
    const offOccNext = o; o = align16(o + total * 4);
    const offOut = o; o = align16(o + n * 12);
    const ok = bloodScratch(o, (ptr, w) => {
      const buf = w.memory.buffer;
      new Uint8Array(buf, ptr + offPass, total).set(passable.subarray ? passable.subarray(0, total) : passable.slice(0, total));
      const ag = new Int32Array(buf, ptr + offAg, n * 5);
      for (let i = 0; i < n; i++) {
        const a = agents[i], b = i * 5;
        ag[b] = a.cx | 0; ag[b + 1] = a.cy | 0;
        ag[b + 2] = a.gx | 0; ag[b + 3] = a.gy | 0;
        ag[b + 4] = a.movable === false ? 0 : 1;
      }
      const rc = w.blood_pibt_step(
        ptr + offPass, total, gn >>> 0,
        ptr + offAg, n * 5, n >>> 0, 1,
        ptr + offOccNow, total,
        ptr + offOccNext, total,
        ptr + offOut, n * 3
      );
      if (rc < 0) return false;
      dst.set(new Int32Array(w.memory.buffer, ptr + offOut, n * 3), 0);
      return true;
    });
    if (ok) return dst;
  }
  // Minimal JS fallback: greedy collision-free 4-neighbor step
  const occupied = new Set();
  for (let i = 0; i < n; i++) {
    const a = agents[i];
    let bx = a.cx | 0, by = a.cy | 0;
    if (a.movable !== false) {
      let bestD = Math.abs(bx - a.gx) + Math.abs(by - a.gy) + 0.08;
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const nx = (a.cx | 0) + dx, ny = (a.cy | 0) + dy;
        if (nx < 0 || ny < 0 || nx >= gn || ny >= gn || !passable[ny * gn + nx]) continue;
        if (occupied.has(ny * gn + nx)) continue;
        const d = Math.abs(nx - a.gx) + Math.abs(ny - a.gy);
        if (d < bestD) { bestD = d; bx = nx; by = ny; }
      }
    }
    occupied.add(by * gn + bx);
    dst[i * 3] = bx; dst[i * 3 + 1] = by; dst[i * 3 + 2] = 0;
  }
  return dst;
}

/** Stateful 2D crowd steering wrapper with reused output buffers. */
export class Crowd2D {
  constructor(opts = {}) {
    this.opts = opts;
    this._orcaOut = new Float32Array(0);
    this._sfOut = new Float32Array(0);
    this._fusedOut = new Float32Array(0);
    this._pibtOut = new Int32Array(0);
  }
  stepOrca(agents, opts = this.opts) {
    if (this._orcaOut.length < agents.length * 3) this._orcaOut = new Float32Array(agents.length * 3);
    return stepOrcaBatch(agents, opts, this._orcaOut).subarray(0, agents.length * 3);
  }
  stepSocialForce(agents, hazards = null, opts = this.opts) {
    if (this._sfOut.length < agents.length * 3) this._sfOut = new Float32Array(agents.length * 3);
    return stepSocialForceBatch(agents, hazards, opts, this._sfOut).subarray(0, agents.length * 3);
  }
  stepFused(agents, hazards = null, opts = this.opts) {
    if (this._fusedOut.length < agents.length * 6) this._fusedOut = new Float32Array(agents.length * 6);
    return stepFusedCrowdBatch(agents, hazards, opts, this._fusedOut).subarray(0, agents.length * 6);
  }
  stepPibt(passable, gridSize, agents) {
    if (this._pibtOut.length < agents.length * 3) this._pibtOut = new Int32Array(agents.length * 3);
    return stepPibtBatch(passable, gridSize, agents, this._pibtOut).subarray(0, agents.length * 3);
  }
}
