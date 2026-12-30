// Pure-Blood 3D & 2D deterministic physics and collision runtime (`three-rattle/physics`)
// backed by standalone zero-import `wasm/threert_physics.wasm` (Fletch v0.1.0-beta.18, MIT).
// Completely decoupled from `three-rattle/core` (adds 0 bytes to core bundles).

export let physicsEngine = null;
let compiledPhysicsModule = null;
let initPhysicsPromise = null;

// Per-engine fixed scratch slab (256 bytes, 16-byte aligned) for zero-alloc small outputs
// (step stats, body state, raycast/trace hits, character state).
const fixedScratch = new WeakMap();

export const BodyKind = Object.freeze({
  DYNAMIC: 0,
  STATIC: 1,
  KINEMATIC: 2,
});

export const DofLock = Object.freeze({
  NONE: 0,
  X: 1,
  Y: 2,
  Z: 4,
  ALL: 7,
});

export const SweepShapeKind = Object.freeze({
  SPHERE: 0,
  CIRCLE: 0,
  BOX: 1,
  CAPSULE: 2,
});

export const ClothPinMode = Object.freeze({
  NONE: 0,
  TOP_ROW: 1,
  CORNERS: 2,
  LEFT_EDGE: 3,
});

export const HitKind = Object.freeze({
  NONE: 0,
  BODY: 1,
  COLLIDER: 2,
});

function defaultPhysicsWasmUrl() {
  return new URL('../wasm/threert_physics.wasm', import.meta.url);
}

function isWasmExports(v) {
  return !!(v && typeof v === 'object' && v.memory instanceof WebAssembly.Memory && typeof v.phys3d_create === 'function');
}

function normalizeU64(v) {
  return BigInt.asUintN(64, typeof v === 'bigint' ? v : BigInt(v ?? 0));
}

function readVec3(v, dx = 0, dy = 0, dz = 0) {
  if (v == null) return [dx, dy, dz];
  if (Array.isArray(v) || ArrayBuffer.isView(v)) return [v[0] ?? dx, v[1] ?? dy, v[2] ?? dz];
  return [v.x ?? dx, v.y ?? dy, v.z ?? dz];
}

function readVec2(v, dx = 0, dy = 0) {
  if (v == null) return [dx, dy];
  if (Array.isArray(v) || ArrayBuffer.isView(v)) return [v[0] ?? dx, v[1] ?? dy];
  return [v.x ?? dx, v.y ?? dy];
}

function readQuat(q) {
  if (q == null) return [0, 0, 0, 1];
  if (Array.isArray(q) || ArrayBuffer.isView(q)) return [q[0] ?? 0, q[1] ?? 0, q[2] ?? 0, q[3] ?? 1];
  return [q.x ?? 0, q.y ?? 0, q.z ?? 0, q.w ?? 1];
}

function parseBodyKind(kind, mass) {
  if (typeof kind === 'number') return kind | 0;
  if (kind === 'static') return BodyKind.STATIC;
  if (kind === 'kinematic') return BodyKind.KINEMATIC;
  if (kind === 'dynamic') return BodyKind.DYNAMIC;
  return mass === 0 ? BodyKind.STATIC : BodyKind.DYNAMIC;
}

function parsePinMode(mode) {
  if (typeof mode === 'number') return mode | 0;
  if (mode === 'top' || mode === 'topRow') return ClothPinMode.TOP_ROW;
  if (mode === 'corners') return ClothPinMode.CORNERS;
  if (mode === 'left' || mode === 'leftEdge') return ClothPinMode.LEFT_EDGE;
  return ClothPinMode.NONE;
}

function getFixedScratch(engine) {
  let ptr = fixedScratch.get(engine);
  if (!ptr) {
    ptr = engine.blood_alloc(256, 16) >>> 0;
    if (!ptr) throw new Error('Failed to allocate physics WASM fixed scratch slab');
    fixedScratch.set(engine, ptr);
  }
  return ptr;
}

function allocTemp(engine, bytes) {
  const n = Math.max(16, bytes | 0);
  const ptr = engine.blood_alloc(n, 16) >>> 0;
  if (!ptr) throw new Error(`Failed to allocate ${n} bytes in physics WASM`);
  return { ptr, bytes: n };
}

function freeTemp(engine, slab) {
  if (slab && slab.ptr) {
    engine.blood_free(slab.ptr, slab.bytes);
    slab.ptr = 0;
  }
}

function requireEngine(engine) {
  const e = engine ?? physicsEngine;
  if (!isWasmExports(e)) {
    throw new Error('Physics WASM engine is not initialized. Call `await initPhysicsEngine()` first.');
  }
  return e;
}

function decodeHit3D(idRaw, f32) {
  const id = normalizeU64(idRaw);
  if (id === 0n || f32[0] === 0) return null;
  return {
    id,
    kind: f32[8] | 0,
    distance: f32[1],
    point: [f32[2], f32[3], f32[4]],
    normal: [f32[5], f32[6], f32[7]],
  };
}

function decodeHit2D(idRaw, f32) {
  const id = normalizeU64(idRaw);
  if (id === 0n || f32[0] === 0) return null;
  return {
    id,
    kind: f32[6] | 0,
    distance: f32[1],
    point: [f32[2], f32[3]],
    normal: [f32[4], f32[5]],
  };
}

function decodeChar3D(f32) {
  return {
    position: [f32[0], f32[1], f32[2]],
    velocity: [f32[3], f32[4], f32[5]],
    grounded: f32[6] !== 0,
    onSlope: f32[7] !== 0,
    crouching: f32[8] !== 0,
  };
}

function decodeChar2D(f32) {
  return {
    position: [f32[0], f32[1]],
    velocity: [f32[2], f32[3]],
    grounded: f32[4] !== 0,
    onSlope: f32[5] !== 0,
    crouching: f32[6] !== 0,
  };
}

async function loadWasmBytes(source) {
  if (source instanceof Uint8Array) return source;
  if (source instanceof ArrayBuffer) return new Uint8Array(source);
  if (ArrayBuffer.isView(source)) return new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
  const url = source instanceof URL ? source : new URL(String(source), import.meta.url);
  if (url.protocol === 'file:' && typeof process !== 'undefined' && process.versions?.node) {
    const { readFile } = await import('node:fs/promises');
    return new Uint8Array(await readFile(url));
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch physics WASM (${res.status}): ${url}`);
  return new Uint8Array(await res.arrayBuffer());
}

/** Returns `true` when `threert_physics.wasm` is initialized and ready. */
export function isPhysicsReady() {
  return isWasmExports(physicsEngine);
}

/** Returns the cached compiled `WebAssembly.Module` for zero-fetch worker sharing, if compiled. */
export function getCompiledPhysicsModule() {
  return compiledPhysicsModule;
}

/** Compiles `threert_physics.wasm` once (if needed) and returns the structured-cloneable module. */
export async function ensureCompiledPhysicsModule(wasmInput = undefined) {
  if (compiledPhysicsModule) return compiledPhysicsModule;
  await initPhysicsEngine(wasmInput, { required: false });
  return compiledPhysicsModule;
}

/**
 * Loads and instantiates the standalone zero-import `wasm/threert_physics.wasm` module.
 * Coalesces concurrent default init calls and caches the compiled `WebAssembly.Module`.
 */
export async function initPhysicsEngine(wasmInput = undefined, options = {}) {
  const { required = true } = options ?? {};
  if (wasmInput === undefined && isWasmExports(physicsEngine)) return physicsEngine;
  if (wasmInput === undefined && initPhysicsPromise) return initPhysicsPromise;

  const task = (async () => {
    try {
      if (isWasmExports(wasmInput)) {
        physicsEngine = wasmInput;
        return physicsEngine;
      }
      let mod;
      if (wasmInput instanceof WebAssembly.Module) {
        mod = wasmInput;
      } else {
        const bytes = await loadWasmBytes(wasmInput ?? defaultPhysicsWasmUrl());
        mod = await WebAssembly.compile(bytes);
      }
      const instance = await WebAssembly.instantiate(mod, {});
      const exp = instance.exports;
      if (!isWasmExports(exp)) {
        throw new Error('Provided WebAssembly module is missing required ThreeRT physics exports');
      }
      if (typeof exp.__wasm_call_ctors === 'function') {
        exp.__wasm_call_ctors();
      }
      compiledPhysicsModule = mod;
      physicsEngine = exp;
      return exp;
    } catch (err) {
      if (required) throw err;
      return null;
    }
  })();

  if (wasmInput === undefined) {
    initPhysicsPromise = task;
    try {
      return await task;
    } finally {
      if (initPhysicsPromise === task) initPhysicsPromise = null;
    }
  }
  return task;
}

// ---------------------------------------------------------------------------
// 3D Actors (bound to a PhysicsWorld3D)
// ---------------------------------------------------------------------------

export class CharacterState3D {
  constructor(world, slot) {
    this._world = world;
    this._slot = slot >>> 0;
    this._disposed = false;
  }

  get slot() { return this._slot; }
  get isDisposed() { return this._disposed || this._world.isDisposed; }

  _check() {
    if (this.isDisposed) throw new Error('CharacterState3D is disposed');
  }

  step(input = {}, dt = 1 / 60) {
    this._check();
    const e = this._world._e;
    const outPtr = getFixedScratch(e);
    const ok = e.phys3d_char_step(
      this._world._h,
      this._slot,
      input.moveX ?? 0,
      input.moveZ ?? 0,
      input.jump ? 1 : 0,
      input.crouch ? 1 : 0,
      dt,
      outPtr,
      9,
    );
    if (!ok) return null;
    return decodeChar3D(new Float32Array(e.memory.buffer, outPtr, 9));
  }

  getState() {
    this._check();
    const e = this._world._e;
    const outPtr = getFixedScratch(e);
    const ok = e.phys3d_char_get_state(this._world._h, this._slot, outPtr, 9);
    if (!ok) return null;
    return decodeChar3D(new Float32Array(e.memory.buffer, outPtr, 9));
  }

  setPosition(pos) {
    this._check();
    const [x, y, z] = readVec3(pos);
    return this._world._e.phys3d_char_set_position(this._world._h, this._slot, x, y, z) === 1;
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    if (!this._world.isDisposed) {
      this._world._e.phys3d_char_destroy(this._world._h, this._slot);
    }
  }
}

export class Ragdoll3D {
  constructor(world, slot) {
    this._world = world;
    this._slot = slot >>> 0;
    this._disposed = false;
  }

  get slot() { return this._slot; }
  get isDisposed() { return this._disposed || this._world.isDisposed; }

  _check() {
    if (this.isDisposed) throw new Error('Ragdoll3D is disposed');
  }

  get limbCount() {
    this._check();
    return this._world._e.phys3d_ragdoll_limb_count(this._world._h, this._slot) >>> 0;
  }

  get jointCount() {
    this._check();
    return this._world._e.phys3d_ragdoll_joint_count(this._world._h, this._slot) >>> 0;
  }

  isAlive() {
    if (this.isDisposed) return false;
    return this._world._e.phys3d_ragdoll_is_alive(this._world._h, this._slot) === 1;
  }

  activateDynamic(inheritVelocity = true) {
    this._check();
    return this._world._e.phys3d_ragdoll_activate_dynamic(this._world._h, this._slot, inheritVelocity ? 1 : 0) === 1;
  }

  deactivateKinematic() {
    this._check();
    return this._world._e.phys3d_ragdoll_deactivate_kinematic(this._world._h, this._slot) === 1;
  }

  applyLimbImpulse(limbIndex, impulse) {
    this._check();
    const [ix, iy, iz] = readVec3(impulse);
    return this._world._e.phys3d_ragdoll_apply_limb_impulse(this._world._h, this._slot, limbIndex >>> 0, ix, iy, iz) === 1;
  }

  /** Reads `7` floats `[px, py, pz, qx, qy, qz, qw]` per limb into `out` (or a new Float32Array). */
  readLimbTransforms(out = undefined) {
    this._check();
    const e = this._world._e;
    const limbs = this.limbCount;
    const count = limbs * 7;
    const target = out ?? new Float32Array(count);
    if (limbs === 0) return target;
    if (target.length < count) throw new RangeError(`Expected Float32Array of length >= ${count}`);
    const slab = allocTemp(e, count * 4);
    try {
      const written = e.phys3d_ragdoll_read_limb_transforms(this._world._h, this._slot, slab.ptr, count) >>> 0;
      const src = new Float32Array(e.memory.buffer, slab.ptr, written * 7);
      target.set(src, 0);
      return target;
    } finally {
      freeTemp(e, slab);
    }
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    if (!this._world.isDisposed) {
      this._world._e.phys3d_ragdoll_despawn(this._world._h, this._slot);
    }
  }
}

export class Cloth3D {
  constructor(world, slot) {
    this._world = world;
    this._slot = slot >>> 0;
    this._disposed = false;
  }

  get slot() { return this._slot; }
  get isDisposed() { return this._disposed || this._world.isDisposed; }

  _check() {
    if (this.isDisposed) throw new Error('Cloth3D is disposed');
  }

  get particleCount() {
    this._check();
    return this._world._e.phys3d_cloth_particle_count(this._world._h, this._slot) >>> 0;
  }

  pin(index) {
    this._check();
    return this._world._e.phys3d_cloth_pin(this._world._h, this._slot, index >>> 0) === 1;
  }

  unpin(index, mass = 0.05) {
    this._check();
    return this._world._e.phys3d_cloth_unpin(this._world._h, this._slot, index >>> 0, mass) === 1;
  }

  setPinnedPosition(index, pos) {
    this._check();
    const [x, y, z] = readVec3(pos);
    return this._world._e.phys3d_cloth_set_pinned_pos(this._world._h, this._slot, index >>> 0, x, y, z) === 1;
  }

  attachPinToBody(index, bodyId, localOffset = [0, 0, 0]) {
    this._check();
    const [ox, oy, oz] = readVec3(localOffset);
    return this._world._e.phys3d_cloth_attach_pin_to_body(
      this._world._h,
      this._slot,
      index >>> 0,
      normalizeU64(bodyId),
      ox, oy, oz,
    ) === 1;
  }

  step(dt = 1 / 60, options = {}) {
    this._check();
    const [gx, gy, gz] = readVec3(options.gravity, 0, -9.81, 0);
    const [wx, wy, wz] = readVec3(options.wind, 0, 0, 0);
    const substeps = options.substeps ?? 4;
    const collideWorld = options.collideWorld ? 1 : 0;
    return this._world._e.phys3d_cloth_step(
      this._world._h, this._slot, dt, gx, gy, gz, wx, wy, wz, substeps >>> 0, collideWorld,
    ) === 1;
  }

  /** Reads `3` floats `[x, y, z]` per cloth particle into `out` (or a new Float32Array). */
  readPositions(out = undefined) {
    this._check();
    const e = this._world._e;
    const n = this.particleCount;
    const count = n * 3;
    const target = out ?? new Float32Array(count);
    if (n === 0) return target;
    if (target.length < count) throw new RangeError(`Expected Float32Array of length >= ${count}`);
    const slab = allocTemp(e, count * 4);
    try {
      const written = e.phys3d_cloth_read_positions(this._world._h, this._slot, slab.ptr, count) >>> 0;
      const src = new Float32Array(e.memory.buffer, slab.ptr, written * 3);
      target.set(src, 0);
      return target;
    } finally {
      freeTemp(e, slab);
    }
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    if (!this._world.isDisposed) {
      this._world._e.phys3d_cloth_destroy(this._world._h, this._slot);
    }
  }
}

// ---------------------------------------------------------------------------
// PhysicsWorld3D
// ---------------------------------------------------------------------------

export class PhysicsWorld3D {
  constructor(options = {}) {
    const e = requireEngine(options.engine);
    const [gx, gy, gz] = readVec3(options.gravity, 0, -9.81, 0);
    const maxBodies = options.maxBodies ?? 512;
    const maxContacts = options.maxContacts ?? 2048;
    const h = normalizeU64(e.phys3d_create(gx, gy, gz, maxBodies >>> 0, maxContacts >>> 0));
    if (h === 0n) throw new Error('Failed to create PhysicsWorld3D');
    this._e = e;
    this._h = h;
    this._disposed = false;
    if (options.sleepEnabled !== undefined) this.setSleepEnabled(options.sleepEnabled);
    this.setTgsEnabled(options.tgsEnabled ?? true);
    if (options.speculativeMargin !== undefined) this.setSpeculativeMargin(options.speculativeMargin);
  }

  get handle() { return this._h; }
  get isDisposed() { return this._disposed; }

  _check() {
    if (this._disposed) throw new Error('PhysicsWorld3D is disposed');
  }

  get bodyCount() { this._check(); return this._e.phys3d_body_count(this._h) >>> 0; }
  get contactCount() { this._check(); return this._e.phys3d_contact_count(this._h) >>> 0; }
  get islandCount() { this._check(); return this._e.phys3d_island_count(this._h) >>> 0; }
  get jointCount() { this._check(); return this._e.phys3d_joint_count(this._h) >>> 0; }

  setGravity(gravity) {
    this._check();
    const [gx, gy, gz] = readVec3(gravity);
    return this._e.phys3d_set_gravity(this._h, gx, gy, gz) === 1;
  }

  setSleepEnabled(enabled) {
    this._check();
    return this._e.phys3d_set_sleep_enabled(this._h, enabled ? 1 : 0) === 1;
  }

  setTgsEnabled(enabled) {
    this._check();
    return this._e.phys3d_set_tgs_enabled(this._h, enabled ? 1 : 0) === 1;
  }

  setSpeculativeMargin(margin) {
    this._check();
    return this._e.phys3d_set_speculative_margin(this._h, margin) === 1;
  }

  step(dt = 1 / 60, iterations = 8) {
    this._check();
    const e = this._e;
    const outPtr = getFixedScratch(e);
    e.phys3d_step(this._h, dt, iterations >>> 0, outPtr, 4);
    const stats = new Uint32Array(e.memory.buffer, outPtr, 4);
    return {
      bodies: stats[0],
      active: stats[1],
      bodyContacts: stats[2],
      worldContacts: stats[3],
    };
  }

  clear() {
    this._check();
    return this._e.phys3d_clear(this._h) === 1;
  }

  // --- Shapes & static geometry ---

  registerConvexHull(pointsXyz) {
    this._check();
    const e = this._e;
    const len = pointsXyz.length >>> 0;
    const slab = allocTemp(e, len * 4);
    try {
      new Float32Array(e.memory.buffer, slab.ptr, len).set(pointsXyz);
      const slot = e.phys3d_register_convex_hull(this._h, slab.ptr, len) >>> 0;
      if (!slot) throw new Error('Failed to register 3D convex hull (need >= 4 non-coplanar points)');
      return slot;
    } finally {
      freeTemp(e, slab);
    }
  }

  addTriMesh(vertsXyz, indices, options = {}) {
    this._check();
    const e = this._e;
    const vLen = vertsXyz.length >>> 0;
    const iLen = indices.length >>> 0;
    const [px, py, pz] = readVec3(options.position);
    const [qx, qy, qz, qw] = readQuat(options.rotation);
    const vSlab = allocTemp(e, vLen * 4);
    const iSlab = allocTemp(e, iLen * 4);
    try {
      new Float32Array(e.memory.buffer, vSlab.ptr, vLen).set(vertsXyz);
      new Uint32Array(e.memory.buffer, iSlab.ptr, iLen).set(indices);
      return normalizeU64(e.phys3d_add_trimesh(this._h, vSlab.ptr, vLen, iSlab.ptr, iLen, px, py, pz, qx, qy, qz, qw));
    } finally {
      freeTemp(e, iSlab);
      freeTemp(e, vSlab);
    }
  }

  addHeightfield(cols, rows, cellSize, heights, origin = [0, 0, 0]) {
    this._check();
    const e = this._e;
    const hLen = heights.length >>> 0;
    const [ox, oy, oz] = readVec3(origin);
    const slab = allocTemp(e, hLen * 4);
    try {
      new Float32Array(e.memory.buffer, slab.ptr, hLen).set(heights);
      return normalizeU64(e.phys3d_add_heightfield(this._h, cols >>> 0, rows >>> 0, cellSize, slab.ptr, hLen, ox, oy, oz));
    } finally {
      freeTemp(e, slab);
    }
  }

  // --- Rigid bodies ---

  _applyCommonBodyOpts(id, opts) {
    if (id === 0n) return 0n;
    if (opts.rotation) this.setRotation(id, opts.rotation);
    if (opts.velocity) this.setVelocity(id, opts.velocity);
    if (opts.angularVelocity) this.setAngularVelocity(id, opts.angularVelocity);
    if (opts.gravityScale !== undefined) this.setGravityScale(id, opts.gravityScale);
    if (opts.linearDofLock !== undefined || opts.angularDofLock !== undefined) {
      this.setDofLocks(id, opts.linearDofLock ?? 0, opts.angularDofLock ?? 0);
    }
    return id;
  }

  addSphere(opts = {}) {
    this._check();
    const [x, y, z] = readVec3(opts.position);
    const r = opts.radius ?? 0.5;
    const mass = opts.mass ?? (opts.kind === 'static' || opts.kind === BodyKind.STATIC ? 0 : 1);
    const kind = parseBodyKind(opts.kind, mass);
    const id = normalizeU64(this._e.phys3d_spawn_sphere(
      this._h, x, y, z, r, mass, kind, opts.bullet ? 1 : 0, opts.friction ?? 0.5, opts.restitution ?? 0.2,
    ));
    return this._applyCommonBodyOpts(id, opts);
  }

  addBox(opts = {}) {
    this._check();
    const [x, y, z] = readVec3(opts.position);
    const [hx, hy, hz] = readVec3(opts.halfExtents, 0.5, 0.5, 0.5);
    const mass = opts.mass ?? (opts.kind === 'static' || opts.kind === BodyKind.STATIC ? 0 : 1);
    const kind = parseBodyKind(opts.kind, mass);
    const id = normalizeU64(this._e.phys3d_spawn_box(
      this._h, x, y, z, hx, hy, hz, mass, kind, opts.bullet ? 1 : 0, opts.friction ?? 0.5, opts.restitution ?? 0.2,
    ));
    return this._applyCommonBodyOpts(id, opts);
  }

  addCapsule(opts = {}) {
    this._check();
    const [x, y, z] = readVec3(opts.position);
    const r = opts.radius ?? 0.35;
    const halfH = opts.halfHeight ?? 0.5;
    const mass = opts.mass ?? (opts.kind === 'static' || opts.kind === BodyKind.STATIC ? 0 : 1);
    const kind = parseBodyKind(opts.kind, mass);
    const id = normalizeU64(this._e.phys3d_spawn_capsule(
      this._h, x, y, z, r, halfH, mass, kind, opts.bullet ? 1 : 0, opts.friction ?? 0.5, opts.restitution ?? 0.2,
    ));
    return this._applyCommonBodyOpts(id, opts);
  }

  addCylinder(opts = {}) {
    this._check();
    const [x, y, z] = readVec3(opts.position);
    const r = opts.radius ?? 0.5;
    const halfH = opts.halfHeight ?? 0.5;
    const mass = opts.mass ?? (opts.kind === 'static' || opts.kind === BodyKind.STATIC ? 0 : 1);
    const kind = parseBodyKind(opts.kind, mass);
    const id = normalizeU64(this._e.phys3d_spawn_cylinder(
      this._h, x, y, z, r, halfH, mass, kind, opts.bullet ? 1 : 0, opts.friction ?? 0.5, opts.restitution ?? 0.2,
    ));
    return this._applyCommonBodyOpts(id, opts);
  }

  addConvexHull(hullSlot, opts = {}) {
    this._check();
    const [x, y, z] = readVec3(opts.position);
    const mass = opts.mass ?? (opts.kind === 'static' || opts.kind === BodyKind.STATIC ? 0 : 1);
    const kind = parseBodyKind(opts.kind, mass);
    const id = normalizeU64(this._e.phys3d_spawn_convex_hull(
      this._h, hullSlot >>> 0, x, y, z, mass, kind, opts.bullet ? 1 : 0, opts.friction ?? 0.5, opts.restitution ?? 0.2,
    ));
    return this._applyCommonBodyOpts(id, opts);
  }

  removeBody(id) { this._check(); return this._e.phys3d_despawn(this._h, normalizeU64(id)) === 1; }
  isAlive(id) { this._check(); return this._e.phys3d_is_alive(this._h, normalizeU64(id)) === 1; }
  isSleeping(id) { this._check(); return this._e.phys3d_is_sleeping(this._h, normalizeU64(id)) === 1; }
  setBullet(id, enabled) { this._check(); return this._e.phys3d_set_bullet(this._h, normalizeU64(id), enabled ? 1 : 0) === 1; }
  wakeBody(id) { this._check(); return this._e.phys3d_wake_body(this._h, normalizeU64(id)) === 1; }
  wakeAll() { this._check(); return this._e.phys3d_wake_all(this._h) === 1; }

  setPosition(id, pos) {
    this._check();
    const [x, y, z] = readVec3(pos);
    return this._e.phys3d_set_position(this._h, normalizeU64(id), x, y, z) === 1;
  }

  setRotation(id, quat) {
    this._check();
    const [qx, qy, qz, qw] = readQuat(quat);
    return this._e.phys3d_set_rotation(this._h, normalizeU64(id), qx, qy, qz, qw) === 1;
  }

  setVelocity(id, vel) {
    this._check();
    const [vx, vy, vz] = readVec3(vel);
    return this._e.phys3d_set_velocity(this._h, normalizeU64(id), vx, vy, vz) === 1;
  }

  setAngularVelocity(id, angVel) {
    this._check();
    const [wx, wy, wz] = readVec3(angVel);
    return this._e.phys3d_set_angular_velocity(this._h, normalizeU64(id), wx, wy, wz) === 1;
  }

  setGravityScale(id, scale) {
    this._check();
    return this._e.phys3d_set_gravity_scale(this._h, normalizeU64(id), scale) === 1;
  }

  setDofLocks(id, linearMask = 0, angularMask = 0) {
    this._check();
    return this._e.phys3d_set_dof_locks(this._h, normalizeU64(id), linearMask >>> 0, angularMask >>> 0) === 1;
  }

  applyForce(id, force) {
    this._check();
    const [fx, fy, fz] = readVec3(force);
    return this._e.phys3d_apply_force(this._h, normalizeU64(id), fx, fy, fz) === 1;
  }

  applyImpulse(id, impulse) {
    this._check();
    const [ix, iy, iz] = readVec3(impulse);
    return this._e.phys3d_apply_impulse(this._h, normalizeU64(id), ix, iy, iz) === 1;
  }

  applyTorque(id, torque) {
    this._check();
    const [tx, ty, tz] = readVec3(torque);
    return this._e.phys3d_apply_torque(this._h, normalizeU64(id), tx, ty, tz) === 1;
  }

  applyTorqueImpulse(id, impulse) {
    this._check();
    const [ix, iy, iz] = readVec3(impulse);
    return this._e.phys3d_apply_torque_impulse(this._h, normalizeU64(id), ix, iy, iz) === 1;
  }

  applyImpulseAtPoint(id, impulse, worldPoint) {
    this._check();
    const [ix, iy, iz] = readVec3(impulse);
    const [px, py, pz] = readVec3(worldPoint);
    return this._e.phys3d_apply_impulse_at_point(this._h, normalizeU64(id), ix, iy, iz, px, py, pz) === 1;
  }

  getBodyState(id) {
    this._check();
    const e = this._e;
    const outPtr = getFixedScratch(e);
    const ok = e.phys3d_get_body_state(this._h, normalizeU64(id), outPtr, 14);
    if (!ok) return null;
    const f = new Float32Array(e.memory.buffer, outPtr, 14);
    return {
      position: [f[0], f[1], f[2]],
      rotation: [f[3], f[4], f[5], f[6]],
      velocity: [f[7], f[8], f[9]],
      angularVelocity: [f[10], f[11], f[12]],
      sleeping: f[13] !== 0,
    };
  }

  /** Reads `7` floats `[px, py, pz, qx, qy, qz, qw]` per body ID in a single bulk WASM call. */
  readTransforms(bodyIds, out = undefined) {
    this._check();
    const e = this._e;
    const n = bodyIds.length >>> 0;
    const target = out ?? new Float32Array(n * 7);
    if (n === 0) return target;
    if (target.length < n * 7) throw new RangeError(`Expected Float32Array of length >= ${n * 7}`);
    const idSlab = allocTemp(e, n * 8);
    const outSlab = allocTemp(e, n * 7 * 4);
    try {
      const idView = new BigUint64Array(e.memory.buffer, idSlab.ptr, n);
      for (let i = 0; i < n; i++) idView[i] = normalizeU64(bodyIds[i]);
      const rows = e.phys3d_read_transforms(this._h, idSlab.ptr, n, outSlab.ptr, n * 7) >>> 0;
      const src = new Float32Array(e.memory.buffer, outSlab.ptr, rows * 7);
      target.set(src, 0);
      return target;
    } finally {
      freeTemp(e, outSlab);
      freeTemp(e, idSlab);
    }
  }

  /** Copies bulk body transforms straight into Three.js / three.rt `Object3D` instances. */
  syncObject3Ds(bodyIds, objects, scratch = undefined) {
    const n = Math.min(bodyIds.length, objects.length);
    if (n === 0) return 0;
    const buf = this.readTransforms(bodyIds, scratch);
    for (let i = 0; i < n; i++) {
      const obj = objects[i];
      if (!obj) continue;
      const o = i * 7;
      obj.position?.set?.(buf[o], buf[o + 1], buf[o + 2]);
      obj.quaternion?.set?.(buf[o + 3], buf[o + 4], buf[o + 5], buf[o + 6]);
    }
    return n;
  }

  // --- Joints ---

  addDistanceJoint(bodyA, bodyB, anchorA, anchorB, restLength) {
    this._check();
    const [ax, ay, az] = readVec3(anchorA);
    const [bx, by, bz] = readVec3(anchorB);
    return normalizeU64(this._e.phys3d_add_distance_joint(
      this._h, normalizeU64(bodyA), normalizeU64(bodyB), ax, ay, az, bx, by, bz, restLength,
    ));
  }

  addSpringJoint(bodyA, bodyB, anchorA, anchorB, restLength, stiffness, damping) {
    this._check();
    const [ax, ay, az] = readVec3(anchorA);
    const [bx, by, bz] = readVec3(anchorB);
    return normalizeU64(this._e.phys3d_add_spring_joint(
      this._h, normalizeU64(bodyA), normalizeU64(bodyB), ax, ay, az, bx, by, bz, restLength, stiffness, damping,
    ));
  }

  addBallSocketJoint(bodyA, bodyB, anchorA, anchorB) {
    this._check();
    const [ax, ay, az] = readVec3(anchorA);
    const [bx, by, bz] = readVec3(anchorB);
    return normalizeU64(this._e.phys3d_add_ball_socket_joint(
      this._h, normalizeU64(bodyA), normalizeU64(bodyB), ax, ay, az, bx, by, bz,
    ));
  }

  addHingeJoint(bodyA, bodyB, anchorA, anchorB, axisA = [0, 1, 0], axisB = axisA) {
    this._check();
    const [ax, ay, az] = readVec3(anchorA);
    const [bx, by, bz] = readVec3(anchorB);
    const [aax, aay, aaz] = readVec3(axisA, 0, 1, 0);
    const [bax, bay, baz] = readVec3(axisB, aax, aay, aaz);
    return normalizeU64(this._e.phys3d_add_hinge_joint(
      this._h, normalizeU64(bodyA), normalizeU64(bodyB), ax, ay, az, bx, by, bz, aax, aay, aaz, bax, bay, baz,
    ));
  }

  addFixedJoint(bodyA, bodyB, anchorA = [0, 0, 0], anchorB = [0, 0, 0]) {
    this._check();
    const [ax, ay, az] = readVec3(anchorA);
    const [bx, by, bz] = readVec3(anchorB);
    return normalizeU64(this._e.phys3d_add_fixed_joint(
      this._h, normalizeU64(bodyA), normalizeU64(bodyB), ax, ay, az, bx, by, bz,
    ));
  }

  addSliderJoint(bodyA, bodyB, anchorA, anchorB, axis = [1, 0, 0], lower = -1, upper = 1) {
    this._check();
    const [ax, ay, az] = readVec3(anchorA);
    const [bx, by, bz] = readVec3(anchorB);
    const [sx, sy, sz] = readVec3(axis, 1, 0, 0);
    return normalizeU64(this._e.phys3d_add_slider_joint(
      this._h, normalizeU64(bodyA), normalizeU64(bodyB), ax, ay, az, bx, by, bz, sx, sy, sz, lower, upper,
    ));
  }

  addSwingTwistJoint(bodyA, bodyB, anchorA, anchorB, axis = [0, 1, 0], swingY = 0.785, swingZ = 0.785, twistLower = -0.5, twistUpper = 0.5) {
    this._check();
    const [ax, ay, az] = readVec3(anchorA);
    const [bx, by, bz] = readVec3(anchorB);
    const [sx, sy, sz] = readVec3(axis, 0, 1, 0);
    return normalizeU64(this._e.phys3d_add_swing_twist_joint(
      this._h, normalizeU64(bodyA), normalizeU64(bodyB), ax, ay, az, bx, by, bz, sx, sy, sz, swingY, swingZ, twistLower, twistUpper,
    ));
  }

  removeJoint(id) {
    this._check();
    return this._e.phys3d_remove_joint(this._h, normalizeU64(id)) === 1;
  }

  // --- Queries ---

  raycast(origin, direction, maxDist = 1000) {
    this._check();
    const e = this._e;
    const [ox, oy, oz] = readVec3(origin);
    const [dx, dy, dz] = readVec3(direction, 0, -1, 0);
    const outPtr = getFixedScratch(e);
    const id = e.phys3d_raycast(this._h, ox, oy, oz, dx, dy, dz, maxDist, outPtr, 9);
    return decodeHit3D(id, new Float32Array(e.memory.buffer, outPtr, 9));
  }

  sphereCast(origin, radius, direction, maxDist = 1000) {
    this._check();
    const e = this._e;
    const [ox, oy, oz] = readVec3(origin);
    const [dx, dy, dz] = readVec3(direction, 0, -1, 0);
    const outPtr = getFixedScratch(e);
    const id = e.phys3d_sphere_cast(this._h, ox, oy, oz, radius, dx, dy, dz, maxDist, outPtr, 9);
    return decodeHit3D(id, new Float32Array(e.memory.buffer, outPtr, 9));
  }

  queryAabb(min, max, maxResults = 128) {
    this._check();
    const e = this._e;
    const [minx, miny, minz] = readVec3(min);
    const [maxx, maxy, maxz] = readVec3(max);
    const cap = Math.max(1, maxResults >>> 0);
    const slab = allocTemp(e, cap * 8);
    try {
      const count = e.phys3d_query_aabb(this._h, minx, miny, minz, maxx, maxy, maxz, slab.ptr, cap) >>> 0;
      const view = new BigUint64Array(e.memory.buffer, slab.ptr, count);
      return BigUint64Array.from(view);
    } finally {
      freeTemp(e, slab);
    }
  }

  // --- Characters, Ragdolls & Cloth ---

  createCharacter(opts = {}) {
    this._check();
    const [x, y, z] = readVec3(opts.position);
    const slot = this._e.phys3d_char_create(
      this._h,
      x, y, z,
      opts.radius ?? 0.35,
      opts.height ?? 1.8,
      opts.maxSlopeDeg ?? 45,
      opts.stepHeight ?? 0.35,
      opts.jumpSpeed ?? 6.5,
      opts.moveSpeed ?? 6.0,
      opts.gravity ?? 20.0,
    ) >>> 0;
    if (!slot) throw new Error('Failed to create CharacterState3D');
    return new CharacterState3D(this, slot);
  }

  spawnHumanoidRagdoll(opts = {}) {
    this._check();
    const [x, y, z] = readVec3(opts.position, 0, 2, 0);
    const scale = opts.scale ?? 1.0;
    const slot = this._e.phys3d_ragdoll_spawn_humanoid(this._h, x, y, z, scale) >>> 0;
    if (!slot) throw new Error('Failed to spawn humanoid Ragdoll3D');
    return new Ragdoll3D(this, slot);
  }

  createClothGrid(opts = {}) {
    this._check();
    const [ox, oy, oz] = readVec3(opts.origin, 0, 3, 0);
    const slot = this._e.phys3d_cloth_create_grid(
      this._h,
      ox, oy, oz,
      (opts.cols ?? 6) >>> 0,
      (opts.rows ?? 6) >>> 0,
      opts.spacing ?? 0.2,
      opts.totalMass ?? 2.0,
      parsePinMode(opts.pinMode ?? ClothPinMode.TOP_ROW),
    ) >>> 0;
    if (!slot) throw new Error('Failed to create Cloth3D grid');
    return new Cloth3D(this, slot);
  }

  createClothRope(opts = {}) {
    this._check();
    const [x0, y0, z0] = readVec3(opts.start, 0, 3, 0);
    const [x1, y1, z1] = readVec3(opts.end, 2, 3, 0);
    const slot = this._e.phys3d_cloth_create_rope(
      this._h,
      x0, y0, z0, x1, y1, z1,
      (opts.segments ?? 8) >>> 0,
      opts.totalMass ?? 1.0,
      opts.pinStart === false ? 0 : 1,
    ) >>> 0;
    if (!slot) throw new Error('Failed to create Cloth3D rope');
    return new Cloth3D(this, slot);
  }

  // --- Deterministic "FPS3" Rollback Snapshots ---

  stateChecksum() {
    this._check();
    return normalizeU64(this._e.phys3d_state_checksum(this._h));
  }

  captureSnapshot() {
    this._check();
    const e = this._e;
    const len = e.phys3d_capture_snapshot(this._h) >>> 0;
    if (len === 0) return new Uint8Array(0);
    const slab = allocTemp(e, len);
    try {
      const read = e.phys3d_read_snapshot_bytes(this._h, slab.ptr, len) >>> 0;
      return Uint8Array.from(new Uint8Array(e.memory.buffer, slab.ptr, read));
    } finally {
      freeTemp(e, slab);
    }
  }

  restoreSnapshot(bytes) {
    this._check();
    const e = this._e;
    const src = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    if (src.length === 0) return false;
    const slab = allocTemp(e, src.length);
    try {
      new Uint8Array(e.memory.buffer, slab.ptr, src.length).set(src);
      return e.phys3d_restore_snapshot_bytes(this._h, slab.ptr, src.length) === 1;
    } finally {
      freeTemp(e, slab);
    }
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    this._e.phys3d_destroy(this._h);
    this._h = 0n;
  }
}

// ---------------------------------------------------------------------------
// Standalone CollisionWorld3D
// ---------------------------------------------------------------------------

export class CollisionWorld3D {
  constructor(options = {}) {
    const e = requireEngine(options.engine);
    const h = normalizeU64(e.col3d_create((options.maxColliders ?? 512) >>> 0));
    if (h === 0n) throw new Error('Failed to create CollisionWorld3D');
    this._e = e;
    this._h = h;
    this._disposed = false;
  }

  get handle() { return this._h; }
  get isDisposed() { return this._disposed; }
  get colliderCount() { this._check(); return this._e.col3d_collider_count(this._h) >>> 0; }

  _check() {
    if (this._disposed) throw new Error('CollisionWorld3D is disposed');
  }

  registerHull(pointsXyz) {
    this._check();
    const e = this._e;
    const len = pointsXyz.length >>> 0;
    const slab = allocTemp(e, len * 4);
    try {
      new Float32Array(e.memory.buffer, slab.ptr, len).set(pointsXyz);
      return normalizeU64(e.col3d_register_hull(this._h, slab.ptr, len));
    } finally {
      freeTemp(e, slab);
    }
  }

  registerTriMesh(vertsXyz, indices) {
    this._check();
    const e = this._e;
    const vLen = vertsXyz.length >>> 0;
    const iLen = indices.length >>> 0;
    const vSlab = allocTemp(e, vLen * 4);
    const iSlab = allocTemp(e, iLen * 4);
    try {
      new Float32Array(e.memory.buffer, vSlab.ptr, vLen).set(vertsXyz);
      new Uint32Array(e.memory.buffer, iSlab.ptr, iLen).set(indices);
      return normalizeU64(e.col3d_register_trimesh(this._h, vSlab.ptr, vLen, iSlab.ptr, iLen));
    } finally {
      freeTemp(e, iSlab);
      freeTemp(e, vSlab);
    }
  }

  registerHeightfield(cols, rows, cellSize, heights, origin = [0, 0, 0]) {
    this._check();
    const e = this._e;
    const hLen = heights.length >>> 0;
    const [ox, oy, oz] = readVec3(origin);
    const slab = allocTemp(e, hLen * 4);
    try {
      new Float32Array(e.memory.buffer, slab.ptr, hLen).set(heights);
      return normalizeU64(e.col3d_register_heightfield(this._h, cols >>> 0, rows >>> 0, cellSize, slab.ptr, hLen, ox, oy, oz));
    } finally {
      freeTemp(e, slab);
    }
  }

  addBox(opts = {}) {
    this._check();
    const [x, y, z] = readVec3(opts.position);
    const [hx, hy, hz] = readVec3(opts.halfExtents, 0.5, 0.5, 0.5);
    const id = normalizeU64(this._e.col3d_spawn_box(this._h, x, y, z, hx, hy, hz));
    if (id !== 0n && opts.rotation) this.setTransform(id, opts.position, opts.rotation);
    return id;
  }

  addSphere(opts = {}) {
    this._check();
    const [x, y, z] = readVec3(opts.position);
    return normalizeU64(this._e.col3d_spawn_sphere(this._h, x, y, z, opts.radius ?? 0.5));
  }

  addCapsule(opts = {}) {
    this._check();
    const [x, y, z] = readVec3(opts.position);
    const id = normalizeU64(this._e.col3d_spawn_capsule(this._h, x, y, z, opts.radius ?? 0.35, opts.halfHeight ?? 0.5));
    if (id !== 0n && opts.rotation) this.setTransform(id, opts.position, opts.rotation);
    return id;
  }

  addHull(assetId, opts = {}) {
    this._check();
    const [x, y, z] = readVec3(opts.position);
    const [qx, qy, qz, qw] = readQuat(opts.rotation);
    return normalizeU64(this._e.col3d_spawn_hull(this._h, normalizeU64(assetId), x, y, z, qx, qy, qz, qw));
  }

  addTriMesh(assetId, opts = {}) {
    this._check();
    const [x, y, z] = readVec3(opts.position);
    const [qx, qy, qz, qw] = readQuat(opts.rotation);
    return normalizeU64(this._e.col3d_spawn_trimesh(this._h, normalizeU64(assetId), x, y, z, qx, qy, qz, qw));
  }

  addHeightfield(assetId, position = [0, 0, 0]) {
    this._check();
    const [x, y, z] = readVec3(position);
    return normalizeU64(this._e.col3d_spawn_heightfield(this._h, normalizeU64(assetId), x, y, z));
  }

  removeCollider(id) { this._check(); return this._e.col3d_despawn(this._h, normalizeU64(id)) === 1; }

  setTransform(id, position, rotation = undefined) {
    this._check();
    const [x, y, z] = readVec3(position);
    const [qx, qy, qz, qw] = readQuat(rotation);
    return this._e.col3d_set_transform(this._h, normalizeU64(id), x, y, z, qx, qy, qz, qw) === 1;
  }

  sync() { this._check(); return this._e.col3d_sync(this._h) === 1; }
  clear() { this._check(); return this._e.col3d_clear(this._h) === 1; }

  traceRay(origin, direction, maxDist = 1000) {
    this._check();
    const e = this._e;
    const [ox, oy, oz] = readVec3(origin);
    const [dx, dy, dz] = readVec3(direction, 0, -1, 0);
    const outPtr = getFixedScratch(e);
    const id = e.col3d_trace_ray(this._h, ox, oy, oz, dx, dy, dz, maxDist, outPtr, 9);
    return decodeHit3D(id, new Float32Array(e.memory.buffer, outPtr, 9));
  }

  /** Sweeps a sphere, box, or capsule along displacement `delta`. */
  traceHull(shape, start, delta, rotation = undefined) {
    this._check();
    const e = this._e;
    let kind = SweepShapeKind.SPHERE, p0 = 0.5, p1 = 0, p2 = 0;
    if (shape.kind === 'box' || shape.kind === SweepShapeKind.BOX || shape.halfExtents) {
      kind = SweepShapeKind.BOX;
      [p0, p1, p2] = readVec3(shape.halfExtents, shape.hx ?? 0.5, shape.hy ?? 0.5, shape.hz ?? 0.5);
    } else if (shape.kind === 'capsule' || shape.kind === SweepShapeKind.CAPSULE || shape.halfHeight !== undefined) {
      kind = SweepShapeKind.CAPSULE;
      p0 = shape.radius ?? 0.35;
      p1 = shape.halfHeight ?? 0.5;
    } else {
      kind = SweepShapeKind.SPHERE;
      p0 = shape.radius ?? 0.5;
    }
    const [sx, sy, sz] = readVec3(start);
    const [qx, qy, qz, qw] = readQuat(rotation);
    const [dx, dy, dz] = readVec3(delta);
    const outPtr = getFixedScratch(e);
    const id = e.col3d_trace_hull(this._h, kind, p0, p1, p2, sx, sy, sz, qx, qy, qz, qw, dx, dy, dz, outPtr, 9);
    return decodeHit3D(id, new Float32Array(e.memory.buffer, outPtr, 9));
  }

  pointProject(point) {
    this._check();
    const e = this._e;
    const [px, py, pz] = readVec3(point);
    const outPtr = getFixedScratch(e);
    const id = e.col3d_point_project(this._h, px, py, pz, outPtr, 9);
    return decodeHit3D(id, new Float32Array(e.memory.buffer, outPtr, 9));
  }

  overlapAabb(min, max, maxResults = 128) {
    this._check();
    const e = this._e;
    const [minx, miny, minz] = readVec3(min);
    const [maxx, maxy, maxz] = readVec3(max);
    const cap = Math.max(1, maxResults >>> 0);
    const slab = allocTemp(e, cap * 8);
    try {
      const count = e.col3d_overlap_aabb(this._h, minx, miny, minz, maxx, maxy, maxz, slab.ptr, cap) >>> 0;
      return BigUint64Array.from(new BigUint64Array(e.memory.buffer, slab.ptr, count));
    } finally {
      freeTemp(e, slab);
    }
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    this._e.col3d_destroy(this._h);
    this._h = 0n;
  }
}

// ---------------------------------------------------------------------------
// 2D Character & PhysicsWorld2D
// ---------------------------------------------------------------------------

export class CharacterState2D {
  constructor(world, slot) {
    this._world = world;
    this._slot = slot >>> 0;
    this._disposed = false;
  }

  get slot() { return this._slot; }
  get isDisposed() { return this._disposed || this._world.isDisposed; }

  _check() {
    if (this.isDisposed) throw new Error('CharacterState2D is disposed');
  }

  step(input = {}, dt = 1 / 60) {
    this._check();
    const e = this._world._e;
    const outPtr = getFixedScratch(e);
    const ok = e.phys2d_char_step(
      this._world._h,
      this._slot,
      input.moveX ?? 0,
      input.jump ? 1 : 0,
      input.crouch ? 1 : 0,
      dt,
      outPtr,
      7,
    );
    if (!ok) return null;
    return decodeChar2D(new Float32Array(e.memory.buffer, outPtr, 7));
  }

  getState() {
    this._check();
    const e = this._world._e;
    const outPtr = getFixedScratch(e);
    const ok = e.phys2d_char_get_state(this._world._h, this._slot, outPtr, 7);
    if (!ok) return null;
    return decodeChar2D(new Float32Array(e.memory.buffer, outPtr, 7));
  }

  setPosition(pos) {
    this._check();
    const [x, y] = readVec2(pos);
    return this._world._e.phys2d_char_set_position(this._world._h, this._slot, x, y) === 1;
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    if (!this._world.isDisposed) {
      this._world._e.phys2d_char_destroy(this._world._h, this._slot);
    }
  }
}

export class PhysicsWorld2D {
  constructor(options = {}) {
    const e = requireEngine(options.engine);
    const [gx, gy] = readVec2(options.gravity, 0, -9.81);
    const h = normalizeU64(e.phys2d_create(
      gx, gy,
      (options.maxBodies ?? 512) >>> 0,
      (options.maxContacts ?? 2048) >>> 0,
      (options.maxJoints ?? 256) >>> 0,
    ));
    if (h === 0n) throw new Error('Failed to create PhysicsWorld2D');
    this._e = e;
    this._h = h;
    this._disposed = false;
  }

  get handle() { return this._h; }
  get isDisposed() { return this._disposed; }

  _check() {
    if (this._disposed) throw new Error('PhysicsWorld2D is disposed');
  }

  get bodyCount() { this._check(); return this._e.phys2d_body_count(this._h) >>> 0; }
  get awakeCount() { this._check(); return this._e.phys2d_awake_count(this._h) >>> 0; }
  get jointCount() { this._check(); return this._e.phys2d_joint_count(this._h) >>> 0; }

  setGravity(gravity) {
    this._check();
    const [gx, gy] = readVec2(gravity);
    return this._e.phys2d_set_gravity(this._h, gx, gy) === 1;
  }

  step(dt = 1 / 60) {
    this._check();
    const e = this._e;
    const outPtr = getFixedScratch(e);
    e.phys2d_step(this._h, dt, outPtr, 4);
    const stats = new Uint32Array(e.memory.buffer, outPtr, 4);
    return {
      bodies: stats[0],
      active: stats[1],
      totalContacts: stats[2],
      sensors: stats[3],
    };
  }

  clear() { this._check(); return this._e.phys2d_clear(this._h) === 1; }

  registerPoly(pointsXy, radius = 0) {
    this._check();
    const e = this._e;
    const len = pointsXy.length >>> 0;
    const slab = allocTemp(e, len * 4);
    try {
      new Float32Array(e.memory.buffer, slab.ptr, len).set(pointsXy);
      const slot = e.phys2d_register_poly(this._h, slab.ptr, len, radius) >>> 0;
      if (!slot) throw new Error('Failed to register 2D convex polygon');
      return slot;
    } finally {
      freeTemp(e, slab);
    }
  }

  addChain(pointsXy, options = {}) {
    this._check();
    const e = this._e;
    const len = pointsXy.length >>> 0;
    const slab = allocTemp(e, len * 4);
    try {
      new Float32Array(e.memory.buffer, slab.ptr, len).set(pointsXy);
      return normalizeU64(e.phys2d_add_chain(this._h, slab.ptr, len, options.closed ? 1 : 0, options.oneSided ? 1 : 0));
    } finally {
      freeTemp(e, slab);
    }
  }

  _applyCommon2D(id, opts) {
    if (id === 0n) return 0n;
    if (opts.velocity) this.setVelocity(id, opts.velocity);
    if (opts.angularVelocity !== undefined) this.setAngularVelocity(id, opts.angularVelocity);
    return id;
  }

  addCircle(opts = {}) {
    this._check();
    const [x, y] = readVec2(opts.position);
    const mass = opts.mass ?? (opts.kind === 'static' || opts.kind === BodyKind.STATIC ? 0 : 1);
    const kind = parseBodyKind(opts.kind, mass);
    const id = normalizeU64(this._e.phys2d_spawn_circle(
      this._h, x, y, opts.radius ?? 0.5, mass, kind,
      opts.angle ?? 0, opts.fixedRotation ? 1 : 0, opts.bullet ? 1 : 0,
      opts.friction ?? 0.5, opts.restitution ?? 0.2,
    ));
    return this._applyCommon2D(id, opts);
  }

  addBox(opts = {}) {
    this._check();
    const [x, y] = readVec2(opts.position);
    const [hx, hy] = readVec2(opts.halfExtents, 0.5, 0.5);
    const mass = opts.mass ?? (opts.kind === 'static' || opts.kind === BodyKind.STATIC ? 0 : 1);
    const kind = parseBodyKind(opts.kind, mass);
    const id = normalizeU64(this._e.phys2d_spawn_box(
      this._h, x, y, hx, hy, mass, kind,
      opts.angle ?? 0, opts.fixedRotation ? 1 : 0, opts.bullet ? 1 : 0,
      opts.friction ?? 0.5, opts.restitution ?? 0.2,
    ));
    return this._applyCommon2D(id, opts);
  }

  addCapsule(opts = {}) {
    this._check();
    const [x, y] = readVec2(opts.position);
    const mass = opts.mass ?? (opts.kind === 'static' || opts.kind === BodyKind.STATIC ? 0 : 1);
    const kind = parseBodyKind(opts.kind, mass);
    const id = normalizeU64(this._e.phys2d_spawn_capsule(
      this._h, x, y, opts.radius ?? 0.35, opts.halfHeight ?? 0.5, mass, kind,
      opts.angle ?? 0, opts.fixedRotation ? 1 : 0, opts.bullet ? 1 : 0,
      opts.friction ?? 0.5, opts.restitution ?? 0.2,
    ));
    return this._applyCommon2D(id, opts);
  }

  addPoly(polySlot, opts = {}) {
    this._check();
    const [x, y] = readVec2(opts.position);
    const mass = opts.mass ?? (opts.kind === 'static' || opts.kind === BodyKind.STATIC ? 0 : 1);
    const kind = parseBodyKind(opts.kind, mass);
    const id = normalizeU64(this._e.phys2d_spawn_poly(
      this._h, polySlot >>> 0, x, y, mass, kind,
      opts.angle ?? 0, opts.fixedRotation ? 1 : 0, opts.bullet ? 1 : 0,
      opts.friction ?? 0.5, opts.restitution ?? 0.2,
    ));
    return this._applyCommon2D(id, opts);
  }

  removeBody(id) { this._check(); return this._e.phys2d_despawn(this._h, normalizeU64(id)) === 1; }
  isAlive(id) { this._check(); return this._e.phys2d_is_alive(this._h, normalizeU64(id)) === 1; }
  isSleeping(id) { this._check(); return this._e.phys2d_is_sleeping(this._h, normalizeU64(id)) === 1; }
  setBullet(id, enabled) { this._check(); return this._e.phys2d_set_bullet(this._h, normalizeU64(id), enabled ? 1 : 0) === 1; }
  wakeBody(id) { this._check(); return this._e.phys2d_wake_body(this._h, normalizeU64(id)) === 1; }
  sleepBody(id) { this._check(); return this._e.phys2d_sleep_body(this._h, normalizeU64(id)) === 1; }

  setPosition(id, pos) {
    this._check();
    const [x, y] = readVec2(pos);
    return this._e.phys2d_set_position(this._h, normalizeU64(id), x, y) === 1;
  }

  setAngle(id, angle) {
    this._check();
    return this._e.phys2d_set_angle(this._h, normalizeU64(id), angle) === 1;
  }

  setVelocity(id, vel) {
    this._check();
    const [vx, vy] = readVec2(vel);
    return this._e.phys2d_set_velocity(this._h, normalizeU64(id), vx, vy) === 1;
  }

  setAngularVelocity(id, w) {
    this._check();
    return this._e.phys2d_set_angular_velocity(this._h, normalizeU64(id), w) === 1;
  }

  applyForce(id, force) {
    this._check();
    const [fx, fy] = readVec2(force);
    return this._e.phys2d_apply_force(this._h, normalizeU64(id), fx, fy) === 1;
  }

  applyImpulse(id, impulse) {
    this._check();
    const [ix, iy] = readVec2(impulse);
    return this._e.phys2d_apply_impulse(this._h, normalizeU64(id), ix, iy) === 1;
  }

  applyTorque(id, torque) {
    this._check();
    return this._e.phys2d_apply_torque(this._h, normalizeU64(id), torque) === 1;
  }

  getBodyState(id) {
    this._check();
    const e = this._e;
    const outPtr = getFixedScratch(e);
    const ok = e.phys2d_get_body_state(this._h, normalizeU64(id), outPtr, 7);
    if (!ok) return null;
    const f = new Float32Array(e.memory.buffer, outPtr, 7);
    return {
      position: [f[0], f[1]],
      angle: f[2],
      velocity: [f[3], f[4]],
      angularVelocity: f[5],
      sleeping: f[6] !== 0,
    };
  }

  /** Reads `3` floats `[px, py, angle]` per body ID in a single bulk WASM call. */
  readTransforms(bodyIds, out = undefined) {
    this._check();
    const e = this._e;
    const n = bodyIds.length >>> 0;
    const target = out ?? new Float32Array(n * 3);
    if (n === 0) return target;
    if (target.length < n * 3) throw new RangeError(`Expected Float32Array of length >= ${n * 3}`);
    const idSlab = allocTemp(e, n * 8);
    const outSlab = allocTemp(e, n * 3 * 4);
    try {
      const idView = new BigUint64Array(e.memory.buffer, idSlab.ptr, n);
      for (let i = 0; i < n; i++) idView[i] = normalizeU64(bodyIds[i]);
      const rows = e.phys2d_read_transforms(this._h, idSlab.ptr, n, outSlab.ptr, n * 3) >>> 0;
      target.set(new Float32Array(e.memory.buffer, outSlab.ptr, rows * 3), 0);
      return target;
    } finally {
      freeTemp(e, outSlab);
      freeTemp(e, idSlab);
    }
  }

  // --- Joints ---

  addDistanceJoint(bodyA, bodyB, restLength) {
    this._check();
    return normalizeU64(this._e.phys2d_add_distance_joint(this._h, normalizeU64(bodyA), normalizeU64(bodyB), restLength));
  }

  addSpringJoint(bodyA, bodyB, restLength, stiffness, damping) {
    this._check();
    return normalizeU64(this._e.phys2d_add_spring_joint(this._h, normalizeU64(bodyA), normalizeU64(bodyB), restLength, stiffness, damping));
  }

  addRevoluteJoint(bodyA, bodyB, anchorA = [0, 0], anchorB = [0, 0]) {
    this._check();
    const [ax, ay] = readVec2(anchorA);
    const [bx, by] = readVec2(anchorB);
    return normalizeU64(this._e.phys2d_add_revolute_joint(this._h, normalizeU64(bodyA), normalizeU64(bodyB), ax, ay, bx, by));
  }

  addPrismaticJoint(bodyA, bodyB, anchorA, anchorB, axis = [1, 0]) {
    this._check();
    const [ax, ay] = readVec2(anchorA);
    const [bx, by] = readVec2(anchorB);
    const [sx, sy] = readVec2(axis, 1, 0);
    return normalizeU64(this._e.phys2d_add_prismatic_joint(this._h, normalizeU64(bodyA), normalizeU64(bodyB), ax, ay, bx, by, sx, sy));
  }

  addWeldJoint(bodyA, bodyB, anchorA = [0, 0], anchorB = [0, 0]) {
    this._check();
    const [ax, ay] = readVec2(anchorA);
    const [bx, by] = readVec2(anchorB);
    return normalizeU64(this._e.phys2d_add_weld_joint(this._h, normalizeU64(bodyA), normalizeU64(bodyB), ax, ay, bx, by));
  }

  addRopeJoint(bodyA, bodyB, anchorA, anchorB, maxLength) {
    this._check();
    const [ax, ay] = readVec2(anchorA);
    const [bx, by] = readVec2(anchorB);
    return normalizeU64(this._e.phys2d_add_rope_joint(this._h, normalizeU64(bodyA), normalizeU64(bodyB), ax, ay, bx, by, maxLength));
  }

  removeJoint(id) {
    this._check();
    return this._e.phys2d_remove_joint(this._h, normalizeU64(id)) === 1;
  }

  // --- Queries ---

  raycast(origin, direction, maxDist = 1000) {
    this._check();
    const e = this._e;
    const [ox, oy] = readVec2(origin);
    const [dx, dy] = readVec2(direction, 1, 0);
    const outPtr = getFixedScratch(e);
    const id = e.phys2d_raycast(this._h, ox, oy, dx, dy, maxDist, outPtr, 7);
    return decodeHit2D(id, new Float32Array(e.memory.buffer, outPtr, 7));
  }

  circleCast(origin, radius, direction, maxDist = 1000) {
    this._check();
    const e = this._e;
    const [ox, oy] = readVec2(origin);
    const [dx, dy] = readVec2(direction, 1, 0);
    const outPtr = getFixedScratch(e);
    const id = e.phys2d_circle_cast(this._h, ox, oy, radius, dx, dy, maxDist, outPtr, 7);
    return decodeHit2D(id, new Float32Array(e.memory.buffer, outPtr, 7));
  }

  queryPoint(point) {
    this._check();
    const [x, y] = readVec2(point);
    const id = normalizeU64(this._e.phys2d_query_point(this._h, x, y));
    return id === 0n ? null : id;
  }

  queryAabb(min, max, maxResults = 128) {
    this._check();
    const e = this._e;
    const [minx, miny] = readVec2(min);
    const [maxx, maxy] = readVec2(max);
    const cap = Math.max(1, maxResults >>> 0);
    const slab = allocTemp(e, cap * 8);
    try {
      const count = e.phys2d_query_aabb(this._h, minx, miny, maxx, maxy, slab.ptr, cap) >>> 0;
      return BigUint64Array.from(new BigUint64Array(e.memory.buffer, slab.ptr, count));
    } finally {
      freeTemp(e, slab);
    }
  }

  createCharacter(opts = {}) {
    this._check();
    const [x, y] = readVec2(opts.position);
    const slot = this._e.phys2d_char_create(
      this._h,
      x, y,
      opts.radius ?? 0.35,
      opts.height ?? 1.6,
      opts.maxSlopeDeg ?? 45,
      opts.snapDistance ?? 0.25,
      opts.jumpSpeed ?? 8.0,
      opts.moveSpeed ?? 6.0,
      opts.gravity ?? 20.0,
    ) >>> 0;
    if (!slot) throw new Error('Failed to create CharacterState2D');
    return new CharacterState2D(this, slot);
  }

  // --- Deterministic "FPS2" Rollback Snapshots ---

  stateChecksum() {
    this._check();
    return normalizeU64(this._e.phys2d_state_checksum(this._h));
  }

  captureSnapshot() {
    this._check();
    const e = this._e;
    const len = e.phys2d_capture_snapshot(this._h) >>> 0;
    if (len === 0) return new Uint8Array(0);
    const slab = allocTemp(e, len);
    try {
      const read = e.phys2d_read_snapshot_bytes(this._h, slab.ptr, len) >>> 0;
      return Uint8Array.from(new Uint8Array(e.memory.buffer, slab.ptr, read));
    } finally {
      freeTemp(e, slab);
    }
  }

  restoreSnapshot(bytes) {
    this._check();
    const e = this._e;
    const src = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    if (src.length === 0) return false;
    const slab = allocTemp(e, src.length);
    try {
      new Uint8Array(e.memory.buffer, slab.ptr, src.length).set(src);
      return e.phys2d_restore_snapshot_bytes(this._h, slab.ptr, src.length) === 1;
    } finally {
      freeTemp(e, slab);
    }
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    this._e.phys2d_destroy(this._h);
    this._h = 0n;
  }
}

// ---------------------------------------------------------------------------
// Standalone CollisionWorld2D
// ---------------------------------------------------------------------------

export class CollisionWorld2D {
  constructor(options = {}) {
    const e = requireEngine(options.engine);
    const h = normalizeU64(e.col2d_create((options.maxColliders ?? 512) >>> 0));
    if (h === 0n) throw new Error('Failed to create CollisionWorld2D');
    this._e = e;
    this._h = h;
    this._disposed = false;
  }

  get handle() { return this._h; }
  get isDisposed() { return this._disposed; }
  get colliderCount() { this._check(); return this._e.col2d_collider_count(this._h) >>> 0; }

  _check() {
    if (this._disposed) throw new Error('CollisionWorld2D is disposed');
  }

  registerPoly(pointsXy, radius = 0) {
    this._check();
    const e = this._e;
    const len = pointsXy.length >>> 0;
    const slab = allocTemp(e, len * 4);
    try {
      new Float32Array(e.memory.buffer, slab.ptr, len).set(pointsXy);
      return normalizeU64(e.col2d_register_poly(this._h, slab.ptr, len, radius));
    } finally {
      freeTemp(e, slab);
    }
  }

  registerChain(pointsXy, options = {}) {
    this._check();
    const e = this._e;
    const len = pointsXy.length >>> 0;
    const slab = allocTemp(e, len * 4);
    try {
      new Float32Array(e.memory.buffer, slab.ptr, len).set(pointsXy);
      return normalizeU64(e.col2d_register_chain(this._h, slab.ptr, len, options.closed ? 1 : 0, options.oneSided ? 1 : 0));
    } finally {
      freeTemp(e, slab);
    }
  }

  addBox(opts = {}) {
    this._check();
    const [x, y] = readVec2(opts.position);
    const [hx, hy] = readVec2(opts.halfExtents, 0.5, 0.5);
    const id = normalizeU64(this._e.col2d_spawn_box(this._h, x, y, hx, hy));
    if (id !== 0n && opts.angle) this.setTransform(id, opts.position, opts.angle);
    return id;
  }

  addCircle(opts = {}) {
    this._check();
    const [x, y] = readVec2(opts.position);
    return normalizeU64(this._e.col2d_spawn_circle(this._h, x, y, opts.radius ?? 0.5));
  }

  addCapsule(opts = {}) {
    this._check();
    const [x, y] = readVec2(opts.position);
    const id = normalizeU64(this._e.col2d_spawn_capsule(this._h, x, y, opts.radius ?? 0.35, opts.halfHeight ?? 0.5));
    if (id !== 0n && opts.angle) this.setTransform(id, opts.position, opts.angle);
    return id;
  }

  addPoly(assetId, opts = {}) {
    this._check();
    const [x, y] = readVec2(opts.position);
    return normalizeU64(this._e.col2d_spawn_poly(this._h, normalizeU64(assetId), x, y, opts.angle ?? 0));
  }

  addChain(assetId) {
    this._check();
    return normalizeU64(this._e.col2d_spawn_chain(this._h, normalizeU64(assetId)));
  }

  removeCollider(id) { this._check(); return this._e.col2d_despawn(this._h, normalizeU64(id)) === 1; }

  setTransform(id, position, angle = 0) {
    this._check();
    const [x, y] = readVec2(position);
    return this._e.col2d_set_transform(this._h, normalizeU64(id), x, y, angle) === 1;
  }

  sync() { this._check(); return this._e.col2d_sync(this._h) === 1; }
  clear() { this._check(); return this._e.col2d_clear(this._h) === 1; }

  traceRay(origin, direction, maxDist = 1000) {
    this._check();
    const e = this._e;
    const [ox, oy] = readVec2(origin);
    const [dx, dy] = readVec2(direction, 1, 0);
    const outPtr = getFixedScratch(e);
    const id = e.col2d_trace_ray(this._h, ox, oy, dx, dy, maxDist, outPtr, 7);
    return decodeHit2D(id, new Float32Array(e.memory.buffer, outPtr, 7));
  }

  traceHull(shape, start, delta, angle = 0) {
    this._check();
    const e = this._e;
    let kind = SweepShapeKind.CIRCLE, p0 = 0.5, p1 = 0;
    if (shape.kind === 'box' || shape.kind === SweepShapeKind.BOX || shape.halfExtents) {
      kind = SweepShapeKind.BOX;
      [p0, p1] = readVec2(shape.halfExtents, shape.hx ?? 0.5, shape.hy ?? 0.5);
    } else if (shape.kind === 'capsule' || shape.kind === SweepShapeKind.CAPSULE || shape.halfHeight !== undefined) {
      kind = SweepShapeKind.CAPSULE;
      p0 = shape.radius ?? 0.35;
      p1 = shape.halfHeight ?? 0.5;
    } else {
      kind = SweepShapeKind.CIRCLE;
      p0 = shape.radius ?? 0.5;
    }
    const [sx, sy] = readVec2(start);
    const [dx, dy] = readVec2(delta);
    const outPtr = getFixedScratch(e);
    const id = e.col2d_trace_hull(this._h, kind, p0, p1, sx, sy, angle, dx, dy, outPtr, 7);
    return decodeHit2D(id, new Float32Array(e.memory.buffer, outPtr, 7));
  }

  pointProject(point) {
    this._check();
    const e = this._e;
    const [px, py] = readVec2(point);
    const outPtr = getFixedScratch(e);
    const id = e.col2d_point_project(this._h, px, py, outPtr, 7);
    return decodeHit2D(id, new Float32Array(e.memory.buffer, outPtr, 7));
  }

  overlapAabb(min, max, maxResults = 128) {
    this._check();
    const e = this._e;
    const [minx, miny] = readVec2(min);
    const [maxx, maxy] = readVec2(max);
    const cap = Math.max(1, maxResults >>> 0);
    const slab = allocTemp(e, cap * 8);
    try {
      const count = e.col2d_overlap_aabb(this._h, minx, miny, maxx, maxy, slab.ptr, cap) >>> 0;
      return BigUint64Array.from(new BigUint64Array(e.memory.buffer, slab.ptr, count));
    } finally {
      freeTemp(e, slab);
    }
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    this._e.col2d_destroy(this._h);
    this._h = 0n;
  }
}
