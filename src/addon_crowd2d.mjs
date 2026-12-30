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

const f32 = Math.fround;
const lengthSq32 = (x, y) => f32(f32(x * x) + f32(y * y));
const length32 = (x, y) => f32(Math.sqrt(lengthSq32(x, y)));
const ORCA_CAP = 16;

function orcaLines() {
  return { lx: new Float64Array(ORCA_CAP), ly: new Float64Array(ORCA_CAP),
    dx: new Float64Array(ORCA_CAP), dy: new Float64Array(ORCA_CAP), count: 0 };
}

function jsOrcaSingle(a, agents, horizon, lines) {
  const pvx = Number.isFinite(a.prefVx) ? a.prefVx : (a.vx || 0);
  const pvy = Number.isFinite(a.prefVy) ? a.prefVy : (a.vy || 0);
  const avx = Number.isFinite(a.vx) ? a.vx : pvx;
  const avy = Number.isFinite(a.vy) ? a.vy : pvy;
  const maxSpeed = Math.max(1, a.maxSpeed || Math.hypot(pvx, pvy) || 30);
  const rA = Math.max(2, a.radius || 5);
  lines.count = 0;
  for (let i = 0; i < agents.length && lines.count < ORCA_CAP; i++) {
    const b = agents[i];
    if (!b || b === a) continue;
    const rx = (b.x || 0) - (a.x || 0), ry = (b.y || 0) - (a.y || 0);
    const cr = rA + Math.max(2, b.radius || 5);
    const bvx = Number.isFinite(b.vx) ? b.vx : 0, bvy = Number.isFinite(b.vy) ? b.vy : 0;
    const resp = orcaResp(a.cls ?? 5, a.moving !== false, b.cls ?? 5, b.moving !== false);
    addOrcaLine(lines, rx, ry, avx, avy, bvx, bvy, cr, maxSpeed, horizon, resp, a.id);
  }
  return solveOrca(lines, maxSpeed, pvx, pvy);
}

// Both kernels construct and solve the half-planes in f64, after the fused
// kernel has applied its own f32 neighbor/radius rules.
function addOrcaLine(lines, rx, ry, avx, avy, bvx, bvy, cr, maxSpeed, horizon, resp, id) {
  const d2 = rx * rx + ry * ry;
  const reach = cr + (maxSpeed + Math.sqrt(bvx * bvx + bvy * bvy)) * horizon;
  if (d2 > reach * reach) return;
  const invH = 1 / horizon, rvx = avx - bvx, rvy = avy - bvy;
  let ux, uy, dirX, dirY;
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
    let wl = Math.sqrt(wx * wx + wy * wy), uwx, uwy;
    if (wl < EPS) {
      const ang = ((Math.imul(id, 2654435761) >>> 0) % 360) * (Math.PI / 180);
      uwx = Math.cos(ang); uwy = Math.sin(ang); wl = 0;
    } else { uwx = wx / wl; uwy = wy / wl; }
    dirX = uwy; dirY = -uwx;
    const push = cr * invS - wl;
    ux = push * uwx; uy = push * uwy;
  }
  const k = lines.count++;
  lines.lx[k] = avx + resp * ux; lines.ly[k] = avy + resp * uy;
  lines.dx[k] = dirX; lines.dy[k] = dirY;
}

function solveOrca({ lx, ly, dx, dy, count: n }, maxSpeed, pvx, pvy) {
  if (!n) return [pvx, pvy, 0];
  let vx = pvx, vy = pvy;
  const pm = Math.sqrt(vx * vx + vy * vy);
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
  const fm = Math.sqrt(vx * vx + vy * vy);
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
  const scratch = orcaLines();
  for (let i = 0; i < n; i++) {
    const [vx, vy, lines] = jsOrcaSingle(agents[i], agents, horizon, scratch);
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

// Match sim_exp_f32 (atmo_attenuate) including its range reduction and final
// rounding. Rounding only the summed forces can change the capped direction.
function crowdExp(x) {
  if (x <= -88.7) return 0;
  const k = Math.trunc(x * Math.LOG2E + (x < 0 ? -0.5 : 0.5));
  const r = (x - k * 0.6931471803691238) - k * 1.9082149292705877e-10;
  const p = 1 + r * (1 + r * (0.5 + r * (1 / 6 + r * (1 / 24 + r * (1 / 120 + r * (1 / 720 + r / 5040))))));
  return f32(p * 2 ** k);
}

// land_crowd.blood uses f32 for spatial tests and social forces, but f64 for
// ORCA. In particular, an exhausted line budget must not stop the force pass.
function jsFusedCrowd(agents, hazards, params, dst) {
  const [lambda, strength, range, maxForce, horizonInf, horizonVeh] = params;
  const lines = orcaLines();
  for (let a = 0, o = 0; a < agents.length; a += 13, o += 6) {
    const aFlags = agents[a + 10];
    if (!(aFlags & 2)) { dst.fill(0, o, o + 6); continue; }
    const ax = agents[a], ay = agents[a + 1], avx = agents[a + 2], avy = agents[a + 3];
    const heading = agents[a + 6], radius = agents[a + 7], maxSpeed = Math.max(1, agents[a + 8]);
    const cls = agents[a + 9], team = agents[a + 12] | 0, light = cls <= 6;
    const horizon = light ? horizonInf : horizonVeh, pad = light ? 44 : 70;
    const orcaRadius = Math.max(2, f32(radius * f32(1.05))), ra = Math.max(3, radius);
    const speed = length32(avx, avy);
    const fwdX = speed > 1 ? f32(avx / speed) : f32(Math.cos(heading));
    const fwdY = speed > 1 ? f32(avy / speed) : f32(Math.cos(f32(heading - f32(Math.PI / 2))));
    let fx = 0, fy = 0, flags = 0;
    lines.count = 0;
    for (let b = 0; b < agents.length; b += 13) {
      if (a === b) continue;
      const bCls = agents[b + 9], bTeam = agents[b + 12] | 0;
      if (!(team >= 0 && team === bTeam) && !(light && bCls <= 6)) continue;
      const rx = agents[b] - ax, ry = agents[b + 1] - ay;
      const dx = f32(rx), dy = f32(ry), d2 = lengthSq32(dx, dy);
      const bRadius = agents[b + 7], sum = f32(radius + bRadius);
      const interact = f32(sum + (bCls >= 7 ? 74 : pad));
      if (d2 > f32(interact * interact)) continue;
      flags |= 1;
      const close = f32(sum + (bCls >= 7 ? 46 : 22)), jam = f32(sum * f32(1.28));
      if (d2 <= f32(close * close)) flags |= 2;
      if (d2 <= f32(jam * jam)) flags |= 4;
      const bvx = agents[b + 2], bvy = agents[b + 3], inflated = f32(bRadius * f32(1.05));
      if (lines.count < ORCA_CAP) {
        const resp = orcaResp(cls, aFlags & 1, bCls, agents[b + 10] & 1);
        addOrcaLine(lines, rx, ry, avx, avy, bvx, bvy, orcaRadius + Math.max(2, inflated),
          maxSpeed, horizon, resp, agents[a + 11]);
      }
      if (!light || d2 <= f32(1e-10)) continue;
      const rb = Math.max(3, inflated), walker = bCls > 6 || rb >= 20;
      const cutoff = f32(f32(ra + rb) + (walker ? 48 : 26));
      if (d2 > f32(cutoff * cutoff)) continue;
      const dist = f32(Math.sqrt(d2)), nx = f32(-dx / dist), ny = f32(-dy / dist);
      const cos = f32(f32(fwdX * -nx) + f32(fwdY * -ny));
      const weight = f32(lambda + f32(f32(1 - lambda) * f32(1 + cos) * 0.5));
      const scale = walker ? f32(range * f32(1.65)) : range;
      const power = walker ? f32(strength * f32(2.15)) : strength;
      const arg = f32(f32(f32(ra + rb) - dist) / scale);
      const mag = f32(f32(power * crowdExp(Math.min(f32(2.2), arg))) * weight);
      fx = f32(fx + f32(nx * mag)); fy = f32(fy + f32(ny * mag));
      if (walker) {
        flags |= 8;
        const speedB = length32(bvx, bvy);
        if (speedB > 2) {
          const bx = f32(bvx / speedB), by = f32(bvy / speedB);
          const side = f32(f32(dx * by) - f32(dy * bx)) >= 0 ? 1 : -1;
          const push = f32(f32(0.85) * Math.max(0, f32(1 - f32(dist / cutoff))));
          fx = f32(fx + f32(-by * side * push)); fy = f32(fy + f32(bx * side * push));
        }
      }
    }
    if (light) {
      for (let h = 0; h < hazards.length; h += 3) {
        const dx = f32(ax - hazards[h]), dy = f32(ay - hazards[h + 1]);
        const rad = Math.max(24, hazards[h + 2]), limit = f32(rad * f32(1.45));
        const d2 = lengthSq32(dx, dy);
        if (d2 > f32(limit * limit)) continue;
        const dist = f32(Math.sqrt(d2));
        const nx = dist > f32(1e-5) ? f32(dx / dist) : 1, ny = dist > f32(1e-5) ? f32(dy / dist) : 0;
        const arg = f32(f32(rad - dist) / Math.max(12, f32(rad * f32(0.45))));
        const urgency = f32(crowdExp(Math.min(2, arg)) * f32(1.9));
        fx = f32(fx + f32(nx * urgency)); fy = f32(fy + f32(ny * urgency));
        flags |= 16;
      }
    }
    const force = length32(fx, fy);
    if (force > maxForce) {
      const s = f32(maxForce / force);
      fx = f32(fx * s); fy = f32(fy * s);
    }
    const [vx, vy, count] = solveOrca(lines, maxSpeed, agents[a + 4], agents[a + 5]);
    dst[o] = vx; dst[o + 1] = vy; dst[o + 2] = count;
    dst[o + 3] = fx; dst[o + 4] = fy; dst[o + 5] = flags;
  }
  return dst;
}

/** Fused single-pass crowd steering (`[orcaVx, orcaVy, orcaLines, sfFx, sfFy, flags]` per agent). */
export function stepFusedCrowdBatch(agents, hazards = null, opts = null, out = null) {
  const n = agents?.length || 0;
  const dst = out && out.length >= n * 6 ? out : new Float32Array(n * 6);
  if (!n) return dst;
  const nh = hazards?.length || 0;
  const aBytes = (n * 13 * 4 + 15) & ~15;
  const hBytes = (Math.max(1, nh) * 3 * 4 + 15) & ~15;
  const inputBytes = aBytes + hBytes + 32;
  // Pack exactly once for either backend so defaults and f32 inputs agree.
  const run = (ptr, w) => {
    const buf = w ? w.memory.buffer : new ArrayBuffer(inputBytes);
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
    const hArr = new Float32Array(buf, ptr + aBytes, nh * 3);
    for (let i = 0; i < nh; i++) {
      hArr[i * 3] = hazards[i].x || 0; hArr[i * 3 + 1] = hazards[i].y || 0; hArr[i * 3 + 2] = hazards[i].radius || 24;
    }
    const pArr = new Float32Array(buf, ptr + aBytes + hBytes, 6);
    pArr[0] = opts?.lambda ?? 0.35; pArr[1] = opts?.socialStrength ?? 1.4;
    pArr[2] = opts?.socialRange ?? 14.0; pArr[3] = opts?.maxForce ?? 2.6;
    pArr[4] = opts?.horizonInf ?? 1.35; pArr[5] = opts?.horizonVeh ?? 1.6;
    if (w && w.blood_land_crowd_step(ptr, n * 13, n, ptr + aBytes, Math.max(3, nh * 3), nh,
      ptr + aBytes + hBytes, 6, ptr + inputBytes, n * 6) === n) {
      dst.set(new Float32Array(w.memory.buffer, ptr + inputBytes, n * 6));
      return dst;
    }
    return jsFusedCrowd(aArr, hArr, pArr, dst);
  };
  return bloodEngine?.blood_land_crowd_step ? bloodScratch(inputBytes + n * 24, run) : run(0, null);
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
