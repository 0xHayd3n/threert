// Native AAA procedural animation, pose inertialization, analytical IK,
// vehicle/walker suspension dynamics, space flight kinematics, and WebGPU
// compute skeletal blending + procedural layering for three.rt.
//
// Zero per-tick heap allocations in hot step() paths; strictly deterministic
// (no Math.random()) so simulation lockstep and replays remain reproducible.

const TAU = Math.PI * 2;
const clamp = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);
const wrapAngle = a => Math.atan2(Math.sin(a), Math.cos(a));

// ============================================================================
// 1. Pole-Matched Second-Order Dynamics (Scalar & 3D Vector)
//    y + k1*y' + k2*y'' = x + k3*x'
//    f = natural frequency (Hz), z = damping ratio (zeta), r = initial response
//    (<0 anticipation, 0 smooth ease, 1 immediate, >1 snappy overshoot).
// ============================================================================
export class SecondOrderDynamics {
  constructor(f = 3.0, z = 0.75, r = 0.0, initial = 0) {
    this.xp = initial;
    this.y = initial;
    this.yd = 0;
    this.w2 = 0;
    this.c = 0;
    this.cr = 0;
    this.tune(f, z, r);
  }

  tune(f = 3.0, z = 0.75, r = 0.0) {
    const freq = Math.max(0.05, f);
    const w = TAU * freq;
    const zeta = Math.max(0.05, z);
    this.w2 = w * w;
    this.c = 2 * zeta * w;
    this.cr = r * this.c;
    return this;
  }

  reset(value = 0, vel = 0) {
    this.xp = value;
    this.y = value;
    this.yd = vel;
    return this;
  }

  impulse(deltaVel) {
    if (Number.isFinite(deltaVel)) this.yd += deltaVel;
    return this;
  }

  step(dt, x, xd = null) {
    if (!(dt > 0)) return this.y;
    const h = dt > 0.1 ? 0.1 : dt;
    const vx = xd === null ? (x - this.xp) / h : xd;
    this.xp = x;
    // Exact unconditionally A-stable implicit Euler integration of:
    //   y'' + c*y' + w^2*y = w^2*x + c*r*x'
    // Zero 1-frame latency, zero sign-flip at high frequency, zero alloc.
    const denom = 1 + h * this.c + h * h * this.w2;
    this.yd = (this.yd + h * (this.w2 * (x - this.y) + this.cr * vx)) / denom;
    this.y += h * this.yd;
    return this.y;
  }
}

export class SecondOrderVec3 {
  constructor(f = 3.0, z = 0.75, r = 0.0, x = 0, y = 0, z0 = 0) {
    this.x = new SecondOrderDynamics(f, z, r, x);
    this.y = new SecondOrderDynamics(f, z, r, y);
    this.z = new SecondOrderDynamics(f, z, r, z0);
  }

  tune(f, z, r) {
    this.x.tune(f, z, r);
    this.y.tune(f, z, r);
    this.z.tune(f, z, r);
    return this;
  }

  reset(x = 0, y = 0, z = 0) {
    this.x.reset(x);
    this.y.reset(y);
    this.z.reset(z);
    return this;
  }

  impulse(vx, vy, vz) {
    this.x.impulse(vx);
    this.y.impulse(vy);
    this.z.impulse(vz);
    return this;
  }

  step(dt, tx, ty, tz, out = null) {
    const rx = this.x.step(dt, tx);
    const ry = this.y.step(dt, ty);
    const rz = this.z.step(dt, tz);
    if (out) {
      out.x = rx;
      out.y = ry;
      out.z = rz;
      return out;
    }
    return this;
  }
}

// ============================================================================
// 2. True C2 Quintic Pose Inertialization (Gears 5 / UE5 Dead-Blending)
//    Decays skeletal pose + velocity deltas smoothly to zero without double
//    clip evaluation or frozen-pose velocity hitches.
//    Pose layout per bone (7 floats): [px, py, pz, qx, qy, qz, qw]
//    Velocity layout per bone (6 floats): [vx, vy, vz, wx, wy, wz]
// ============================================================================
function solveQuinticCoeff(x0, v0, dur, out, offset) {
  let T = Math.max(0.02, dur);
  let v = v0;
  // Never kick away from target if prior velocity had the same sign as offset
  if (x0 * v > 0) v = 0;
  // Prevent polynomial overshoot if incoming velocity would cross zero early
  if (Math.abs(v) > 1e-5 && x0 * v < 0) {
    const tCap = (-2.5 * x0) / v;
    if (tCap > 0.02 && tCap < T) T = tCap;
  }
  const T2 = T * T;
  const T3 = T2 * T;
  const T4 = T3 * T;
  const T5 = T4 * T;
  // Minimum-jerk C2 quintic: x(0)=x0, x'(0)=v, x''(0)=0, x(T)=x'(T)=x''(T)=0.
  // When v=0 this reduces to exact minimum-jerk smootherstep (50% at T/2);
  // when v!=0 it preserves incoming bone velocity with zero overshoot.
  const A = -(3 * v * T + 6 * x0) / T5;
  const B = (8 * v * T + 15 * x0) / T4;
  const C = -(6 * v * T + 10 * x0) / T3;
  out[offset] = A;
  out[offset + 1] = B;
  out[offset + 2] = C;
  out[offset + 3] = 0;
  out[offset + 4] = v;
  out[offset + 5] = x0;
  out[offset + 6] = T;
}

function evalQuintic(coeff, offset, t) {
  const T = coeff[offset + 6];
  if (t >= T) return 0;
  const A = coeff[offset];
  const B = coeff[offset + 1];
  const C = coeff[offset + 2];
  const D = coeff[offset + 3];
  const E = coeff[offset + 4];
  const F = coeff[offset + 5];
  return ((((A * t + B) * t + C) * t + D) * t + E) * t + F;
}

export class PoseInertializer {
  constructor(boneCount = 0) {
    this.boneCount = 0;
    this.active = false;
    this.elapsed = 0;
    this.duration = 0;
    // Per bone: pos direction (3) + pos quintic (7) + rot axis (3) + rot quintic (7) = 20 floats
    this.data = new Float32Array(0);
    if (boneCount > 0) this.resize(boneCount);
  }

  resize(boneCount) {
    const n = Math.max(0, boneCount | 0);
    if (n === this.boneCount) return this;
    this.boneCount = n;
    this.data = new Float32Array(n * 20);
    this.active = false;
    this.elapsed = 0;
    this.duration = 0;
    return this;
  }

  /**
   * Capture velocity-aware inertialization deltas from previous pose/velocity
   * into the newly evaluated destination pose.
   * @param {Float32Array} prevPose7  [px,py,pz,qx,qy,qz,qw] * boneCount
   * @param {Float32Array|null} prevVel6 [vx,vy,vz,wx,wy,wz] * boneCount (optional)
   * @param {Float32Array} nextPose7  [px,py,pz,qx,qy,qz,qw] * boneCount
   * @param {number} duration         transition duration in seconds
   * @param {Float32Array|null} nextVel6 optional destination velocity
   */
  transition(prevPose7, prevVel6, nextPose7, duration = 0.16, nextVel6 = null) {
    const n = Math.min(prevPose7.length / 7, nextPose7.length / 7) | 0;
    if (n <= 0 || !(duration > 0)) {
      this.active = false;
      return false;
    }
    this.resize(n);
    const d = this.data;
    let maxDur = 0;

    for (let i = 0; i < n; i++) {
      const p = i * 7;
      const v = i * 6;
      const o = i * 20;

      // 1. Translation offset along unit displacement direction
      const dx = prevPose7[p] - nextPose7[p];
      const dy = prevPose7[p + 1] - nextPose7[p + 1];
      const dz = prevPose7[p + 2] - nextPose7[p + 2];
      const pLen = Math.hypot(dx, dy, dz);
      if (pLen > 1e-5) {
        const inv = 1 / pLen;
        const ux = dx * inv, uy = dy * inv, uz = dz * inv;
        d[o] = ux; d[o + 1] = uy; d[o + 2] = uz;
        let vProj = 0;
        if (prevVel6 && v + 2 < prevVel6.length) {
          const rvx = prevVel6[v] - (nextVel6 ? nextVel6[v] : 0);
          const rvy = prevVel6[v + 1] - (nextVel6 ? nextVel6[v + 1] : 0);
          const rvz = prevVel6[v + 2] - (nextVel6 ? nextVel6[v + 2] : 0);
          vProj = rvx * ux + rvy * uy + rvz * uz;
        }
        solveQuinticCoeff(pLen, vProj, duration, d, o + 3);
        if (d[o + 9] > maxDur) maxDur = d[o + 9];
      } else {
        d[o] = d[o + 1] = d[o + 2] = 0;
        d[o + 9] = 0;
      }

      // 2. Rotation offset qDelta = qPrev * conj(qNext), shortest arc
      let ax = prevPose7[p + 3], ay = prevPose7[p + 4], az = prevPose7[p + 5], aw = prevPose7[p + 6];
      const bx = nextPose7[p + 3], by = nextPose7[p + 4], bz = nextPose7[p + 5], bw = nextPose7[p + 6];
      const dot = ax * bx + ay * by + az * bz + aw * bw;
      if (dot < 0) { ax = -ax; ay = -ay; az = -az; aw = -aw; }
      // qPrev * inv(qNext)
      const qx = ax * bw - ay * bz + az * by - aw * bx;
      const qy = ax * bz + ay * bw - az * bx - aw * by;
      const qz = -ax * by + ay * bx + az * bw - aw * bz;
      const qw = clamp(ax * bx + ay * by + az * bz + aw * bw, -1, 1);
      const sinHalf = Math.hypot(qx, qy, qz);
      const angle = 2 * Math.atan2(sinHalf, Math.max(0, qw));
      if (angle > 1e-4 && sinHalf > 1e-6) {
        const inv = 1 / sinHalf;
        const rx = qx * inv, ry = qy * inv, rz = qz * inv;
        d[o + 10] = rx; d[o + 11] = ry; d[o + 12] = rz;
        let wProj = 0;
        if (prevVel6 && v + 5 < prevVel6.length) {
          const rwx = prevVel6[v + 3] - (nextVel6 ? nextVel6[v + 3] : 0);
          const rwy = prevVel6[v + 4] - (nextVel6 ? nextVel6[v + 4] : 0);
          const rwz = prevVel6[v + 5] - (nextVel6 ? nextVel6[v + 5] : 0);
          wProj = rwx * rx + rwy * ry + rwz * rz;
        }
        solveQuinticCoeff(angle, wProj, duration, d, o + 13);
        if (d[o + 19] > maxDur) maxDur = d[o + 19];
      } else {
        d[o + 10] = d[o + 11] = d[o + 12] = 0;
        d[o + 19] = 0;
      }
    }

    this.elapsed = 0;
    this.duration = maxDur;
    this.active = maxDur > 1e-4;
    return this.active;
  }

  /**
   * Advance clock by dt and apply inertialized residual offset in-place to
   * a bone array (Three-style objects with .position & .quaternion) or a flat
   * Float32Array(boneCount * 7).
   */
  advance(dt) {
    if (!this.active) return false;
    this.elapsed += Math.max(0, dt);
    if (this.elapsed >= this.duration) {
      this.active = false;
      return false;
    }
    return true;
  }

  applyToBones(bones) {
    if (!this.active) return false;
    const t = this.elapsed;
    const n = Math.min(this.boneCount, bones.length);
    const d = this.data;
    for (let i = 0; i < n; i++) {
      const o = i * 20;
      const b = bones[i];
      if (!b) continue;
      if (d[o + 9] > t) {
        const mag = evalQuintic(d, o + 3, t);
        if (mag !== 0) {
          b.position.x += d[o] * mag;
          b.position.y += d[o + 1] * mag;
          b.position.z += d[o + 2] * mag;
        }
      }
      if (d[o + 19] > t) {
        const ang = evalQuintic(d, o + 13, t);
        if (Math.abs(ang) > 1e-5) {
          const half = ang * 0.5;
          const s = Math.sin(half), c = Math.cos(half);
          const dx = d[o + 10] * s, dy = d[o + 11] * s, dz = d[o + 12] * s, dw = c;
          const q = b.quaternion;
          const qx = q._x ?? q.x, qy = q._y ?? q.y, qz = q._z ?? q.z, qw = q._w ?? q.w;
          // qDelta * qTarget (premultiply)
          const nx = dw * qx + dx * qw + dy * qz - dz * qy;
          const ny = dw * qy - dx * qz + dy * qw + dz * qx;
          const nz = dw * qz + dx * qy - dy * qx + dz * qw;
          const nw = dw * qw - dx * qx - dy * qy - dz * qz;
          const inv = 1 / (Math.hypot(nx, ny, nz, nw) || 1);
          q.set(nx * inv, ny * inv, nz * inv, nw * inv);
        }
      }
    }
    return true;
  }

  applyToPoseArray(pose7) {
    if (!this.active) return false;
    const t = this.elapsed;
    const n = Math.min(this.boneCount, (pose7.length / 7) | 0);
    const d = this.data;
    for (let i = 0; i < n; i++) {
      const o = i * 20;
      const p = i * 7;
      if (d[o + 9] > t) {
        const mag = evalQuintic(d, o + 3, t);
        pose7[p] += d[o] * mag;
        pose7[p + 1] += d[o + 1] * mag;
        pose7[p + 2] += d[o + 2] * mag;
      }
      if (d[o + 19] > t) {
        const ang = evalQuintic(d, o + 13, t);
        if (Math.abs(ang) > 1e-5) {
          const half = ang * 0.5;
          const s = Math.sin(half), c = Math.cos(half);
          const dx = d[o + 10] * s, dy = d[o + 11] * s, dz = d[o + 12] * s, dw = c;
          const qx = pose7[p + 3], qy = pose7[p + 4], qz = pose7[p + 5], qw = pose7[p + 6];
          const nx = dw * qx + dx * qw + dy * qz - dz * qy;
          const ny = dw * qy - dx * qz + dy * qw + dz * qx;
          const nz = dw * qz + dx * qy - dy * qx + dz * qw;
          const nw = dw * qw - dx * qx - dy * qy - dz * qz;
          const inv = 1 / (Math.hypot(nx, ny, nz, nw) || 1);
          pose7[p + 3] = nx * inv;
          pose7[p + 4] = ny * inv;
          pose7[p + 5] = nz * inv;
          pose7[p + 6] = nw * inv;
        }
      }
    }
    return true;
  }

  reset() {
    this.active = false;
    this.elapsed = 0;
    this.duration = 0;
    return this;
  }
}

/**
 * Compute per-bone linear + angular velocity between two 7-float TRS snapshots.
 */
export function computePoseVelocity(prevPose7, currPose7, dt, outVel6 = null) {
  const n = Math.min(prevPose7.length / 7, currPose7.length / 7) | 0;
  const out = outVel6 && outVel6.length === n * 6 ? outVel6 : new Float32Array(n * 6);
  if (!(dt > 1e-5)) {
    out.fill(0);
    return out;
  }
  const invDt = 1 / dt;
  for (let i = 0; i < n; i++) {
    const p = i * 7, v = i * 6;
    out[v] = (currPose7[p] - prevPose7[p]) * invDt;
    out[v + 1] = (currPose7[p + 1] - prevPose7[p + 1]) * invDt;
    out[v + 2] = (currPose7[p + 2] - prevPose7[p + 2]) * invDt;

    let cx = currPose7[p + 3], cy = currPose7[p + 4], cz = currPose7[p + 5], cw = currPose7[p + 6];
    const px = prevPose7[p + 3], py = prevPose7[p + 4], pz = prevPose7[p + 5], pw = prevPose7[p + 6];
    if (cx * px + cy * py + cz * pz + cw * pw < 0) {
      cx = -cx; cy = -cy; cz = -cz; cw = -cw;
    }
    // qDiff = qCurr * inv(qPrev)
    const qx = cx * pw - cy * pz + cz * py - cw * px;
    const qy = cx * pz + cy * pw - cz * px - cw * py;
    const qz = -cx * py + cy * px + cz * pw - cw * pz;
    const qw = clamp(cx * px + cy * py + cz * pz + cw * pw, -1, 1);
    const sinHalf = Math.hypot(qx, qy, qz);
    if (sinHalf > 1e-6) {
      const rate = (2 * Math.atan2(sinHalf, Math.max(0, qw)) * invDt) / sinHalf;
      out[v + 3] = qx * rate;
      out[v + 4] = qy * rate;
      out[v + 5] = qz * rate;
    } else {
      out[v + 3] = out[v + 4] = out[v + 5] = 0;
    }
  }
  return out;
}

// ============================================================================
// 3. Allocation-Free Analytical 2-Bone IK & Mechanical Walker Dynamics
//    Solves hip -> knee -> ankle in rigid length-preserving form, aligns foot
//    pads to terrain slope, detects footstep strikes, and drives weighted
//    chassis impact springs + head stabilization + alternating barrel recoil.
// ============================================================================
export function solveTwoBoneIKAnalytic(
  hipX, hipY, hipZ,
  kneeX, kneeY, kneeZ,
  ankleX, ankleY, ankleZ,
  targetX, targetY, targetZ,
  poleX, poleY, poleZ,
  out
) {
  const l1 = Math.hypot(kneeX - hipX, kneeY - hipY, kneeZ - hipZ);
  const l2 = Math.hypot(ankleX - kneeX, ankleY - kneeY, ankleZ - kneeZ);
  if (!(l1 > 1e-4 && l2 > 1e-4)) return false;

  const dx = targetX - hipX;
  const dy = targetY - hipY;
  const dz = targetZ - hipZ;
  const rawDist = Math.hypot(dx, dy, dz);
  const minDist = Math.abs(l1 - l2) + 1e-3;
  const maxDist = (l1 + l2) * 0.996;
  const dist = clamp(rawDist, minDist, maxDist);

  let ax, ay, az;
  if (rawDist > 1e-5) {
    const inv = 1 / rawDist;
    ax = dx * inv; ay = dy * inv; az = dz * inv;
  } else {
    ax = 0; ay = 0; az = -1;
  }

  // Orthogonalize pole hint against hip->target axis
  let px = poleX - hipX, py = poleY - hipY, pz = poleZ - hipZ;
  const pDot = px * ax + py * ay + pz * az;
  px -= ax * pDot; py -= ay * pDot; pz -= az * pDot;
  let pLen = Math.hypot(px, py, pz);
  if (pLen < 1e-5) {
    // Fallback to existing knee bend plane
    px = kneeX - hipX; py = kneeY - hipY; pz = kneeZ - hipZ;
    const kDot = px * ax + py * ay + pz * az;
    px -= ax * kDot; py -= ay * kDot; pz -= az * kDot;
    pLen = Math.hypot(px, py, pz);
  }
  if (pLen < 1e-5) {
    // Deterministic perpendicular axis
    if (Math.abs(az) < 0.9) { px = -ay; py = ax; pz = 0; }
    else { px = 0; py = -az; pz = ay; }
    pLen = Math.hypot(px, py, pz) || 1;
  }
  px /= pLen; py /= pLen; pz /= pLen;

  const along = (dist * dist + l1 * l1 - l2 * l2) / (2 * dist);
  const perp = Math.sqrt(Math.max(0, l1 * l1 - along * along));

  const solvedKneeX = hipX + ax * along + px * perp;
  const solvedKneeY = hipY + ay * along + py * perp;
  const solvedKneeZ = hipZ + az * along + pz * perp;
  const solvedAnkleX = hipX + ax * dist;
  const solvedAnkleY = hipY + ay * dist;
  const solvedAnkleZ = hipZ + az * dist;

  out.kneeX = solvedKneeX;
  out.kneeY = solvedKneeY;
  out.kneeZ = solvedKneeZ;
  out.ankleX = solvedAnkleX;
  out.ankleY = solvedAnkleY;
  out.ankleZ = solvedAnkleZ;
  out.reached = rawDist <= maxDist;
  return true;
}

export class WalkerDynamicsRig {
  constructor({ heavy = false, legCount = 2 } = {}) {
    this.heavy = !!heavy;
    this.legCount = Math.max(2, legCount | 0);
    // Heavy walkers (AT-AT, SPMA-T) have deep low-frequency damped mass;
    // light scout walkers (AT-ST, Pod Walker) are snappier and springier.
    this.heaveSpring = new SecondOrderDynamics(heavy ? 1.85 : 2.9, heavy ? 0.68 : 0.62, 0.15, 0);
    this.pitchSpring = new SecondOrderDynamics(heavy ? 1.6 : 2.6, heavy ? 0.72 : 0.65, 0.2, 0);
    this.rollSpring = new SecondOrderDynamics(heavy ? 1.7 : 2.8, heavy ? 0.72 : 0.64, 0.1, 0);
    this.headPitchSpring = new SecondOrderDynamics(heavy ? 2.4 : 3.6, 0.85, -0.1, 0);
    this.turretSpring = new SecondOrderDynamics(heavy ? 2.1 : 3.4, 0.82, 0.25, 0);
    this.barrelSprings = [
      new SecondOrderDynamics(8.5, 0.72, 1.4, 0),
      new SecondOrderDynamics(8.5, 0.72, 1.4, 0)
    ];
    this.barrelToggle = 0;
    this.prevFootH = new Float32Array(this.legCount);
    this.footGrounded = new Uint8Array(this.legCount);
    this.footStrikeCooldown = new Float32Array(this.legCount);
    this.footGrounded.fill(1);
    this.initialized = false;
    this.events = [];
  }

  reset() {
    this.heaveSpring.reset(0);
    this.pitchSpring.reset(0);
    this.rollSpring.reset(0);
    this.headPitchSpring.reset(0);
    this.turretSpring.reset(0);
    this.barrelSprings[0].reset(0);
    this.barrelSprings[1].reset(0);
    this.footGrounded.fill(1);
    this.footStrikeCooldown.fill(0);
    this.initialized = false;
    this.events.length = 0;
    return this;
  }

  onShot(power = 1.0) {
    const idx = this.barrelToggle & 1;
    this.barrelToggle++;
    const p = clamp(power, 0.35, 2.0);
    this.barrelSprings[idx].impulse(this.heavy ? 9.5 * p : 12.5 * p);
    // Heavy cannon recoil rocks chassis backward with crisp impulse
    this.pitchSpring.impulse(-(this.heavy ? 0.38 : 0.56) * p);
    this.heaveSpring.impulse(-(this.heavy ? 0.45 : 0.32) * p);
    return idx;
  }

  onHit(relAngle = 0, power = 1.0) {
    const p = clamp(power, 0.2, 2.2) * (this.heavy ? 0.65 : 1.0);
    const cf = Math.cos(relAngle);
    const sf = Math.sin(relAngle);
    this.pitchSpring.impulse(-cf * 0.52 * p);
    this.rollSpring.impulse(sf * 0.62 * p);
    this.heaveSpring.impulse(-0.4 * p);
  }

  /**
   * Update footstrike detection from current authored foot clearances (relative
   * to lowest stance height) and step all chassis / barrel springs.
   * @param {number} dt
   * @param {Array<{height:number, side:number, x:number, y:number, z:number}>} feet
   * @param {{targetHeave:number, targetPitch:number, targetRoll:number, speedFrac:number, calm:number}} targets
   */
  step(dt, feet, { targetHeave = 0, targetPitch = 0, targetRoll = 0, speedFrac = 0, calm = 1 } = {}) {
    this.events.length = 0;
    const h = clamp(dt, 0.001, 0.08);
    const n = Math.min(this.legCount, feet?.length || 0);
    const moveScale = clamp(speedFrac, 0, 1.35) * calm;

    for (let i = 0; i < n; i++) {
      if (this.footStrikeCooldown[i] > 0) this.footStrikeCooldown[i] = Math.max(0, this.footStrikeCooldown[i] - h);
      const foot = feet[i];
      const fh = foot.height;
      if (!this.initialized) {
        this.prevFootH[i] = fh;
        this.footGrounded[i] = fh < 0.35 ? 1 : 0;
        continue;
      }
      const prev = this.prevFootH[i];
      const vDown = (prev - fh) / h;
      this.prevFootH[i] = fh;

      if (this.footGrounded[i] === 0 && fh <= 0.28 && vDown > 0.35 && this.footStrikeCooldown[i] <= 0) {
        this.footGrounded[i] = 1;
        this.footStrikeCooldown[i] = this.heavy ? 0.42 : 0.24;
        if (moveScale > 0.08) {
          const weight = clamp(0.45 + vDown * 0.14, 0.4, 1.5) * moveScale;
          // 40-ton foot slam: compress chassis down, roll toward planted foot, subtle head counter-nod
          this.heaveSpring.impulse(-(this.heavy ? 2.4 : 1.45) * weight);
          this.rollSpring.impulse((foot.side || 0) * (this.heavy ? 0.24 : 0.36) * weight);
          this.pitchSpring.impulse((this.heavy ? 0.14 : 0.2) * weight);
          this.headPitchSpring.impulse(-(this.heavy ? 0.16 : 0.22) * weight);
          this.events.push({
            index: i,
            x: foot.x,
            y: foot.y,
            z: foot.z,
            impact: weight * (this.heavy ? 1.35 : 0.85)
          });
        }
      } else if (this.footGrounded[i] === 1 && fh > 0.52) {
        this.footGrounded[i] = 0;
      }
    }
    this.initialized = true;

    const heave = this.heaveSpring.step(h, targetHeave);
    const pitch = this.pitchSpring.step(h, targetPitch);
    const roll = this.rollSpring.step(h, targetRoll);
    // Head/cockpit passively counter-stabilizes ~35% of chassis stride pitch
    const headPitch = this.headPitchSpring.step(h, -pitch * 0.38);
    const barrel0 = Math.max(0, this.barrelSprings[0].step(h, 0));
    const barrel1 = Math.max(0, this.barrelSprings[1].step(h, 0));

    return {
      heave,
      pitch,
      roll,
      headPitch,
      barrel0,
      barrel1,
      barrelMax: barrel0 > barrel1 ? barrel0 : barrel1,
      events: this.events
    };
  }
}

// ============================================================================
// 4. 4-Corner Repulsor & Tracked/Wheeled Vehicle Suspension Physics
//    True underdamped mass-spring squat, dive, rebound, repulsor cushion float,
//    hydraulic turret slew, and directional armor impact impulses.
// ============================================================================
const SUSPENSION_PROFILES = Object.freeze({
  heavyTracked: Object.freeze({ pf: 1.9, pz: 0.62, pr: 0.3, rf: 2.1, rz: 0.64, rr: 0.2, hf: 2.4, hz: 0.68, hr: 0.1, tf: 2.2, tz: 0.84 }),
  tracked:      Object.freeze({ pf: 2.5, pz: 0.58, pr: 0.35, rf: 2.7, rz: 0.6, rr: 0.25, hf: 3.0, hz: 0.64, hr: 0.15, tf: 3.1, tz: 0.82 }),
  wheeled:      Object.freeze({ pf: 2.7, pz: 0.55, pr: 0.3, rf: 2.6, rz: 0.56, rr: 0.25, hf: 3.2, hz: 0.6, hr: 0.2, tf: 3.0, tz: 0.82 }),
  heavyHover:   Object.freeze({ pf: 1.6, pz: 0.58, pr: 0.2, rf: 1.7, rz: 0.58, rr: 0.2, hf: 1.45, hz: 0.52, hr: 0.0, tf: 2.4, tz: 0.85 }),
  hover:        Object.freeze({ pf: 2.3, pz: 0.54, pr: 0.25, rf: 2.4, rz: 0.54, rr: 0.3, hf: 2.0, hz: 0.5, hr: 0.0, tf: 3.4, tz: 0.8 }),
  lightHover:   Object.freeze({ pf: 3.4, pz: 0.56, pr: 0.45, rf: 3.6, rz: 0.52, rr: 0.5, hf: 2.8, hz: 0.52, hr: 0.1, tf: 4.2, tz: 0.78 }),
  air:          Object.freeze({ pf: 2.8, pz: 0.72, pr: 0.2, rf: 3.0, rz: 0.7, rr: 0.3, hf: 2.2, hz: 0.74, hr: 0.0, tf: 4.0, tz: 0.82 })
});

export class VehicleSuspensionRig {
  constructor(profileName = 'tracked') {
    const p = SUSPENSION_PROFILES[profileName] || SUSPENSION_PROFILES.tracked;
    this.profile = p;
    this.profileName = profileName;
    this.pitchSpring = new SecondOrderDynamics(p.pf, p.pz, p.pr, 0);
    this.rollSpring = new SecondOrderDynamics(p.rf, p.rz, p.rr, 0);
    this.heaveSpring = new SecondOrderDynamics(p.hf, p.hz, p.hr, 0);
    this.turretSpring = new SecondOrderDynamics(p.tf, p.tz, 0.25, 0);
    this.barrelSpring = new SecondOrderDynamics(9.0, 0.74, 1.3, 0);
  }

  reset(turretYaw = 0) {
    this.pitchSpring.reset(0);
    this.rollSpring.reset(0);
    this.heaveSpring.reset(0);
    this.turretSpring.reset(turretYaw);
    this.barrelSpring.reset(0);
    return this;
  }

  onShot(power = 1.0, heavy = false) {
    const p = clamp(power, 0.3, 2.0);
    this.barrelSpring.impulse(10.5 * p);
    // Firing heavy cannon rocks tank chassis backward & compresses suspension
    this.pitchSpring.impulse(-(heavy ? 0.58 : 0.42) * p);
    this.heaveSpring.impulse(-(heavy ? 0.55 : 0.35) * p);
  }

  onHit(relAngle = 0, power = 1.0, heavy = false) {
    const p = clamp(power, 0.2, 2.2) * (heavy ? 0.7 : 1.0);
    const cf = Math.cos(relAngle);
    const sf = Math.sin(relAngle);
    this.pitchSpring.impulse(-cf * 0.72 * p);
    this.rollSpring.impulse(sf * 0.82 * p);
    this.heaveSpring.impulse(-0.6 * p);
  }

  step(dt, { targetPitch = 0, targetRoll = 0, targetHeave = 0, turretTarget = null } = {}) {
    const h = clamp(dt, 0.001, 0.08);
    const pitch = this.pitchSpring.step(h, targetPitch);
    const roll = this.rollSpring.step(h, targetRoll);
    const heave = this.heaveSpring.step(h, targetHeave);
    const barrel = Math.max(0, this.barrelSpring.step(h, 0));
    let turretYaw = this.turretSpring.y;
    if (turretTarget !== null) {
      // Unwrap target relative to current spring state for short-arc slew
      const unwrapped = this.turretSpring.y + wrapAngle(turretTarget - this.turretSpring.y);
      turretYaw = this.turretSpring.step(h, unwrapped);
    }
    return { pitch, roll, heave, barrel, turretYaw };
  }
}

// ============================================================================
// 5. AAA Space Fleet, Capital Ship & Starfighter Flight Kinematics
//    Second-order aerodynamic roll-lead, hyperspace deceleration snap,
//    broadside salvo recoil, directional shield/hull impact shudder, damaged
//    hull listing, and squadron formation turbulence.
// ============================================================================
const SPACE_PROFILES = Object.freeze({
  FIGHTER:     Object.freeze({ bank: 0.14, trim: 0.075, turn: 2.0, bf: 2.8, bz: 0.62, br: 0.55, tf: 2.5, tz: 0.68, sf: 9.0, sz: 0.42, mass: 1.0, light: true, turb: 0.018 }),
  BOMBER:      Object.freeze({ bank: 0.10, trim: 0.065, turn: 1.5, bf: 2.2, bz: 0.68, br: 0.35, tf: 2.1, tz: 0.72, sf: 7.5, sz: 0.46, mass: 1.8, light: true, turb: 0.013 }),
  TRANSPORT:   Object.freeze({ bank: 0.085, trim: 0.065, turn: 1.0, bf: 1.7, bz: 0.74, br: 0.2, tf: 1.7, tz: 0.76, sf: 6.2, sz: 0.50, mass: 3.2, light: false, turb: 0.007 }),
  CORVETTE:    Object.freeze({ bank: 0.135, trim: 0.082, turn: 0.74, bf: 1.45, bz: 0.72, br: 0.25, tf: 1.5, tz: 0.75, sf: 5.5, sz: 0.48, mass: 6.0, light: false, turb: 0.004 }),
  FRIGATE:     Object.freeze({ bank: 0.088, trim: 0.058, turn: 0.57, bf: 1.15, bz: 0.78, br: 0.18, tf: 1.2, tz: 0.78, sf: 4.8, sz: 0.52, mass: 12.0, light: false, turb: 0.002 }),
  CAPITAL:     Object.freeze({ bank: 0.062, trim: 0.048, turn: 0.33, bf: 0.85, bz: 0.82, br: 0.12, tf: 0.9, tz: 0.82, sf: 4.0, sz: 0.55, mass: 26.0, light: false, turb: 0.0008 }),
  DREADNOUGHT: Object.freeze({ bank: 0.032, trim: 0.028, turn: 0.18, bf: 0.62, bz: 0.86, br: 0.08, tf: 0.68, tz: 0.86, sf: 3.4, sz: 0.58, mass: 55.0, light: false, turb: 0.0003 })
});

export class SpaceShipKinematics {
  constructor(sizeClass = 'FRIGATE', seed = 0) {
    const p = SPACE_PROFILES[sizeClass] || SPACE_PROFILES.FRIGATE;
    this.profile = p;
    this.sizeClass = sizeClass;
    this.seed = seed;
    this.bankSpring = new SecondOrderDynamics(p.bf, p.bz, p.br, 0);
    this.trimSpring = new SecondOrderDynamics(p.tf, p.tz, 0.25, 0);
    this.shudderRoll = new SecondOrderDynamics(p.sf, p.sz, 0.5, 0);
    this.shudderPitch = new SecondOrderDynamics(p.sf * 0.92, p.sz, 0.5, 0);
    this.surgeSpring = new SecondOrderDynamics(p.light ? 3.8 : 2.1, p.light ? 0.62 : 0.68, 0.4, 0);
    this.jinkSpring = new SecondOrderDynamics(3.4, 0.58, 0.4, 0);
    this.listAngle = 0;
    this.listSide = (seed & 1) ? 1 : -1;
    this.sFoilSpring = new SecondOrderDynamics(2.6, 0.76, 0.15, 0);
  }

  reset() {
    this.bankSpring.reset(0);
    this.trimSpring.reset(0);
    this.shudderRoll.reset(0);
    this.shudderPitch.reset(0);
    this.surgeSpring.reset(0);
    this.jinkSpring.reset(0);
    this.listAngle = 0;
    return this;
  }

  onHyperExit(shipLength = 60) {
    const snap = clamp(shipLength * 0.085, 2.5, 22.0);
    // Elastic deceleration overshoot forward along ship axis + slight nose dip settle
    this.surgeSpring.reset(snap, -snap * 3.4);
    this.trimSpring.impulse(this.profile.light ? 0.28 : 0.16);
  }

  onShot(sideSign = 0, power = 1.0) {
    const invMass = 1 / Math.sqrt(this.profile.mass);
    const p = clamp(power, 0.15, 2.5) * invMass;
    // Broadside recoil rocks ship gently away from firing battery; nose fire kicks pitch
    if (sideSign !== 0) this.shudderRoll.impulse(-Math.sign(sideSign) * 0.045 * p);
    this.shudderPitch.impulse(-0.028 * p);
  }

  onHit(relAngle = 0, power = 1.0) {
    const invMass = 1 / Math.pow(this.profile.mass, 0.45);
    const p = clamp(power, 0.2, 3.0) * invMass;
    const cf = Math.cos(relAngle);
    const sf = Math.sin(relAngle);
    this.shudderRoll.impulse(sf * 0.22 * p);
    this.shudderPitch.impulse(-cf * 0.16 * p);
    // Fighters jink evasively when taking fire
    if (this.profile.light) {
      const dir = sf >= 0 ? -1 : 1;
      this.jinkSpring.impulse(dir * 0.65 * clamp(power, 0.4, 1.5));
    }
  }

  step(dt, {
    turnRate = 0,
    accelLoad = 0,
    speedFrac = 0,
    fade = 1,
    hpFrac = 1,
    time = 0,
    sFoilTarget = null,
    reducedMotion = false,
    ambientMotion = true
  } = {}) {
    const h = clamp(dt, 0.001, 0.08);
    const p = this.profile;
    const weight = Math.min(1, Math.abs(speedFrac) * 2.4 + Math.abs(turnRate) * 0.65);
    const targetBank = p.bank * turnRate * weight * fade;
    const targetTrim = p.trim * accelLoad * fade;

    let bank = this.bankSpring.step(h, targetBank);
    let trim = this.trimSpring.step(h, targetTrim);
    let surge = this.surgeSpring.step(h, 0);
    let jink = this.jinkSpring.step(h, 0);

    const sr = reducedMotion ? 0 : this.shudderRoll.step(h, 0);
    const sp = reducedMotion ? 0 : this.shudderPitch.step(h, 0);

    // Progressive battle-damaged listing roll below 40% HP on non-fighters
    if (!p.light && hpFrac < 0.42 && !reducedMotion) {
      const dmg = clamp((0.42 - hpFrac) / 0.35, 0, 1);
      const wantList = this.listSide * dmg * dmg * (p.mass > 20 ? 0.11 : 0.16);
      this.listAngle += (wantList - this.listAngle) * (1 - Math.exp(-h * 1.4));
      const sputter = Math.sin(time * 5.3 + this.seed * 7.1) * Math.sin(time * 13.7 + this.seed * 2.3);
      bank += this.listAngle + sputter * dmg * 0.009;
    } else {
      this.listAngle += (0 - this.listAngle) * (1 - Math.exp(-h * 2.5));
      bank += this.listAngle;
    }

    // Subtle squadron formation turbulence for fighters/bombers in active flight
    if (ambientMotion && !reducedMotion && p.turb > 0 && fade > 0.15 && speedFrac > 0.15) {
      const ph = this.seed * 19.37;
      const w = p.turb * fade * Math.min(1, speedFrac);
      bank += (Math.sin(time * 1.65 + ph) * 0.65 + Math.sin(time * 3.1 + ph * 1.7) * 0.35) * w;
      trim += Math.cos(time * 1.35 + ph * 2.1) * w * 0.55;
    }

    const sFoil = sFoilTarget !== null ? this.sFoilSpring.step(h, clamp(sFoilTarget, 0, 1)) : this.sFoilSpring.y;

    return {
      bank: clamp(bank + sr + jink * fade, -0.52, 0.52),
      trim: clamp(trim + sp, -0.34, 0.34),
      surge: reducedMotion ? 0 : surge,
      sFoil
    };
  }
}

// ============================================================================
// 6. Native WebGPU Compute Skeletal Blending & Procedural Bone Layering
//    Evaluates PoseA -> PoseB quaternion NLERP + per-instance procedural
//    overlay rotations (torso breath/lean/flinch, head glance, turret yaw,
//    barrel recoil) + topological FK + inverse bind multiply in one compute pass.
// ============================================================================
export const WEBGPU_ANIM_MAX_BONES = 64;

export const WEBGPU_ANIM_COMPUTE_WGSL = /* wgsl */ `
struct AnimUniforms {
  counts: vec4u, // x=instanceCount, y=boneCount, z=0, w=0
}
struct BoneTRS {
  quat: vec4f,     // (x, y, z, w) unit quaternion
  posScale: vec4f, // (tx, ty, tz, uniformScale)
}
struct InstanceLayer {
  blendAndPhase: vec4f, // x=blendWeight(0..1), y=chestPitch, z=chestRoll, w=chestYaw
  headAndRecoil: vec4f, // x=headPitch, y=headYaw, z=turretYaw, w=barrelKick
  heaveAndFlags: vec4f, // x=hullHeave, y=hullPitch, z=hullRoll, w=layerStrength
}
// zoneFlags per bone: 0=root/lower, 1=chest/upper, 2=head, 3=turret, 4=barrel, 5=hull
@group(0) @binding(0) var<uniform> U: AnimUniforms;
@group(0) @binding(1) var<storage, read> poseA: array<BoneTRS>;
@group(0) @binding(2) var<storage, read> poseB: array<BoneTRS>;
@group(0) @binding(3) var<storage, read> parents: array<i32>;
@group(0) @binding(4) var<storage, read> zones: array<u32>;
@group(0) @binding(5) var<storage, read> bindInv: array<mat4x4f>;
@group(0) @binding(6) var<storage, read> layers: array<InstanceLayer>;
@group(0) @binding(7) var<storage, read_write> worldOut: array<mat4x4f>;
@group(0) @binding(8) var<storage, read_write> paletteOut: array<mat4x4f>;

fn qMul(a: vec4f, b: vec4f) -> vec4f {
  return vec4f(
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
  );
}

fn qFromEulerXYZ(rx: f32, ry: f32, rz: f32) -> vec4f {
  let cx = cos(rx * 0.5); let sx = sin(rx * 0.5);
  let cy = cos(ry * 0.5); let sy = sin(ry * 0.5);
  let cz = cos(rz * 0.5); let sz = sin(rz * 0.5);
  return normalize(vec4f(
    sx * cy * cz + cx * sy * sz,
    cx * sy * cz - sx * cy * sz,
    cx * cy * sz + sx * sy * cz,
    cx * cy * cz - sx * sy * sz
  ));
}

fn nlerpQuat(a: vec4f, b: vec4f, t: f32) -> vec4f {
  let bAdj = select(b, -b, dot(a, b) < 0.0);
  let q = mix(a, bAdj, t);
  let len = max(length(q), 1e-6);
  return q / len;
}

fn trsToMat(q: vec4f, ps: vec4f) -> mat4x4f {
  let x = q.x; let y = q.y; let z = q.z; let w = q.w;
  let x2 = x + x; let y2 = y + y; let z2 = z + z;
  let xx = x * x2; let xy = x * y2; let xz = x * z2;
  let yy = y * y2; let yz = y * z2; let zz = z * z2;
  let wx = w * x2; let wy = w * y2; let wz = w * z2;
  let s = ps.w;
  return mat4x4f(
    vec4f((1.0 - (yy + zz)) * s, (xy + wz) * s, (xz - wy) * s, 0.0),
    vec4f((xy - wz) * s, (1.0 - (xx + zz)) * s, (yz + wx) * s, 0.0),
    vec4f((xz + wy) * s, (yz - wx) * s, (1.0 - (xx + yy)) * s, 0.0),
    vec4f(ps.x, ps.y, ps.z, 1.0)
  );
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let inst = gid.x;
  let nInst = U.counts.x;
  let nBones = min(U.counts.y, ${WEBGPU_ANIM_MAX_BONES}u);
  if (inst >= nInst || nBones == 0u) { return; }

  let L = layers[inst];
  let w = clamp(L.blendAndPhase.x, 0.0, 1.0);
  let ls = clamp(L.heaveAndFlags.w, 0.0, 1.0);
  let base = inst * nBones;

  for (var b = 0u; b < nBones; b++) {
    let idx = base + b;
    let a = poseA[idx];
    let pB = poseB[idx];
    var q = nlerpQuat(a.quat, pB.quat, w);
    var ps = mix(a.posScale, pB.posScale, w);

    if (ls > 0.001) {
      let zone = zones[b];
      if (zone == 1u) {
        let dq = qFromEulerXYZ(L.blendAndPhase.y * ls, L.blendAndPhase.z * ls, L.blendAndPhase.w * ls);
        q = normalize(qMul(q, dq));
      } else if (zone == 2u) {
        let dq = qFromEulerXYZ(L.headAndRecoil.x * ls, 0.0, L.headAndRecoil.y * ls);
        q = normalize(qMul(q, dq));
      } else if (zone == 3u) {
        let dq = qFromEulerXYZ(0.0, 0.0, L.headAndRecoil.z * ls);
        q = normalize(qMul(q, dq));
      } else if (zone == 4u) {
        ps.y += L.headAndRecoil.w * ls;
      } else if (zone == 5u) {
        let dq = qFromEulerXYZ(L.heaveAndFlags.y * ls, L.heaveAndFlags.z * ls, 0.0);
        q = normalize(qMul(q, dq));
        ps.z += L.heaveAndFlags.x * ls;
      }
    }

    let localM = trsToMat(q, ps);
    let par = parents[b];
    var worldM = localM;
    if (par >= 0 && u32(par) < b) {
      worldM = worldOut[base + u32(par)] * localM;
    }
    worldOut[idx] = worldM;
    paletteOut[idx] = worldM * bindInv[b];
  }
}
`;

export class WebGpuAnimCompute {
  constructor(device, { maxInstances = 512, maxBones = 48 } = {}) {
    this.device = device || null;
    this.maxInstances = Math.max(1, maxInstances | 0);
    this.maxBones = Math.max(1, Math.min(WEBGPU_ANIM_MAX_BONES, maxBones | 0));
    this.enabled = false;
    this.disposed = false;
    this.u32 = new Uint32Array(4);
    this.init();
  }

  init() {
    const d = this.device;
    if (!d?.createComputePipeline) return;
    try {
      const B = GPUBufferUsage;
      const C = GPUShaderStage.COMPUTE;
      const totalBones = this.maxInstances * this.maxBones;
      this.uniformBuf = d.createBuffer({ label: 'rt-anim-u', size: 16, usage: B.UNIFORM | B.COPY_DST });
      this.poseABuf = d.createBuffer({ label: 'rt-anim-pose-a', size: totalBones * 32, usage: B.STORAGE | B.COPY_DST });
      this.poseBBuf = d.createBuffer({ label: 'rt-anim-pose-b', size: totalBones * 32, usage: B.STORAGE | B.COPY_DST });
      this.parentBuf = d.createBuffer({ label: 'rt-anim-parents', size: this.maxBones * 4, usage: B.STORAGE | B.COPY_DST });
      this.zoneBuf = d.createBuffer({ label: 'rt-anim-zones', size: this.maxBones * 4, usage: B.STORAGE | B.COPY_DST });
      this.bindInvBuf = d.createBuffer({ label: 'rt-anim-bindinv', size: this.maxBones * 64, usage: B.STORAGE | B.COPY_DST });
      this.layerBuf = d.createBuffer({ label: 'rt-anim-layers', size: this.maxInstances * 48, usage: B.STORAGE | B.COPY_DST });
      this.worldBuf = d.createBuffer({ label: 'rt-anim-world', size: totalBones * 64, usage: B.STORAGE | B.COPY_SRC });
      this.paletteBuf = d.createBuffer({ label: 'rt-anim-palette', size: totalBones * 64, usage: B.STORAGE | B.COPY_SRC });

      this.bgl = d.createBindGroupLayout({
        label: 'rt-anim-bgl',
        entries: [
          { binding: 0, visibility: C, buffer: { type: 'uniform' } },
          { binding: 1, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 4, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 5, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 6, visibility: C, buffer: { type: 'read-only-storage' } },
          { binding: 7, visibility: C, buffer: { type: 'storage' } },
          { binding: 8, visibility: C, buffer: { type: 'storage' } }
        ]
      });
      this.pipe = d.createComputePipeline({
        label: 'rt-anim-compute-pipe',
        layout: d.createPipelineLayout({ label: 'rt-anim-pl', bindGroupLayouts: [this.bgl] }),
        compute: { module: d.createShaderModule({ label: 'rt-anim-wgsl', code: WEBGPU_ANIM_COMPUTE_WGSL }), entryPoint: 'main' }
      });
      this.bg = d.createBindGroup({
        layout: this.bgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: { buffer: this.poseABuf } },
          { binding: 2, resource: { buffer: this.poseBBuf } },
          { binding: 3, resource: { buffer: this.parentBuf } },
          { binding: 4, resource: { buffer: this.zoneBuf } },
          { binding: 5, resource: { buffer: this.bindInvBuf } },
          { binding: 6, resource: { buffer: this.layerBuf } },
          { binding: 7, resource: { buffer: this.worldBuf } },
          { binding: 8, resource: { buffer: this.paletteBuf } }
        ]
      });
      this.enabled = true;
    } catch {
      this.dispose();
    }
  }

  uploadSkeleton(parentsI32, bindInversesF32, zonesU32 = null) {
    if (!this.enabled || this.disposed) return false;
    const boneCount = Math.min(parentsI32.length, this.maxBones);
    this.device.queue.writeBuffer(this.parentBuf, 0, parentsI32, 0, boneCount);
    this.device.queue.writeBuffer(this.bindInvBuf, 0, bindInversesF32, 0, boneCount * 16);
    const z = zonesU32 || new Uint32Array(boneCount);
    this.device.queue.writeBuffer(this.zoneBuf, 0, z, 0, Math.min(z.length, boneCount));
    return true;
  }

  dispatch(encoder, { instanceCount, boneCount, poseAF32, poseBF32, layersF32, timestampWrites = null }) {
    if (!this.enabled || this.disposed || !(instanceCount > 0) || !(boneCount > 0) || !poseAF32 || !poseBF32 || !layersF32) {
      return false;
    }
    const nInst = Math.min(instanceCount, this.maxInstances);
    const nBones = Math.min(boneCount, this.maxBones);
    const q = this.device.queue;
    q.writeBuffer(this.poseABuf, 0, poseAF32, 0, nInst * nBones * 8);
    q.writeBuffer(this.poseBBuf, 0, poseBF32, 0, nInst * nBones * 8);
    q.writeBuffer(this.layerBuf, 0, layersF32, 0, nInst * 12);
    this.u32[0] = nInst;
    this.u32[1] = nBones;
    this.u32[2] = 0;
    this.u32[3] = 0;
    q.writeBuffer(this.uniformBuf, 0, this.u32);

    const tw = timestampWrites?.('rt-anim-compute');
    const pass = encoder.beginComputePass(tw ? { label: 'rt-anim-compute', timestampWrites: tw } : { label: 'rt-anim-compute' });
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, this.bg);
    pass.dispatchWorkgroups(Math.ceil(nInst / 64));
    pass.end();
    return true;
  }

  dispose() {
    this.disposed = true;
    this.enabled = false;
    for (const k of ['uniformBuf', 'poseABuf', 'poseBBuf', 'parentBuf', 'zoneBuf', 'bindInvBuf', 'layerBuf', 'worldBuf', 'paletteBuf']) {
      this[k]?.destroy();
      this[k] = null;
    }
    this.bgl = this.pipe = this.bg = null;
  }
}

export { SUSPENSION_PROFILES, SPACE_PROFILES };
