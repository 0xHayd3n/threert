import { engine as attachedEngine, bloodEngine as attachedBlood, wasm } from './engine_abi.mjs';
import { InstancedMesh, Matrix4 } from './scene.impl.mjs';

const NO_PARENT = 0xffffffff;
const EMPTY_U8 = new Uint8Array(0);
const EMPTY_U32 = new Uint32Array(0);
const EMPTY_F32 = new Float32Array(0);

function readVec3(v) {
  if (v?.x !== undefined) return [v.x, v.y, v.z];
  if (v?.length >= 3) return [v[0], v[1], v[2]];
  throw new TypeError('Expected a Vector3 or 3-element array');
}

class ScratchPool {
  constructor(w) { this.w = w; this.ptr = 0; this.bytes = 0; this._blood = typeof w.blood_alloc === 'function'; }
  ensure(bytes) {
    if (bytes <= this.bytes && this.ptr) return this.ptr;
    this.release();
    const alloc = Math.ceil(bytes / 64) * 64 || 64;
    const ptr = (this._blood ? this.w.blood_alloc(alloc, 16) : this.w.rattle_alloc(alloc)) >>> 0;
    if (!ptr) throw new Error(`Cannot allocate ${alloc} WASM bytes`);
    this.ptr = ptr; this.bytes = alloc;
    return ptr;
  }
  release() {
    if (this.ptr) {
      if (this._blood) this.w.blood_free(this.ptr, this.bytes);
      else this.w.rattle_free(this.ptr, this.bytes);
      this.ptr = 0; this.bytes = 0;
    }
  }
}

function writePlanes(out, frustumOrPlanes) {
  if (frustumOrPlanes?.planes?.length >= 6) {
    const planes = frustumOrPlanes.planes;
    for (let i = 0; i < 6; i++) {
      const p = planes[i], n = p.normal, o = i * 4;
      out[o] = n.x; out[o + 1] = n.y; out[o + 2] = n.z; out[o + 3] = p.constant;
    }
    return;
  }
  if (frustumOrPlanes?.length >= 24) {
    for (let i = 0; i < 24; i++) out[i] = frustumOrPlanes[i];
    return;
  }
  throw new TypeError('Expected a Frustum or 24-float plane array');
}

function resolveEngine(custom, exportName, bloodExportName) {
  if (custom === null) return null;
  if (custom !== undefined) {
    if (bloodExportName && typeof custom[bloodExportName] === 'function') return custom;
    return typeof custom[exportName] === 'function' ? custom : null;
  }
  if (bloodExportName && attachedBlood && typeof attachedBlood[bloodExportName] === 'function') {
    return attachedBlood;
  }
  return attachedEngine && typeof attachedEngine[exportName] === 'function' ? attachedEngine : null;
}

function requireEngine(custom, exportName) {
  const w = custom ?? wasm();
  if (!w || typeof w[exportName] !== 'function') {
    throw new Error(`WASM export ${exportName} is unavailable`);
  }
  return w;
}

function flattenMatrices(input, out) {
  if (ArrayBuffer.isView(input)) {
    const count = Math.floor(input.length / 16);
    if (out) { out.set(input.subarray ? input.subarray(0, count * 16) : input); return count; }
    return input instanceof Float32Array ? input : Float32Array.from(input);
  }
  if (typeof input[0] === 'number') {
    const count = Math.floor(input.length / 16);
    const dst = out ?? new Float32Array(count * 16);
    for (let i = 0; i < count * 16; i++) dst[i] = input[i];
    return out ? count : dst;
  }
  const count = input.length;
  const dst = out ?? new Float32Array(count * 16);
  for (let i = 0; i < count; i++) {
    const item = input[i];
    const src = (item?.matrixWorld ?? item)?.elements ?? item;
    if (!src || src.length < 16) throw new RangeError(`Incomplete matrix at index ${i}`);
    for (let k = 0; k < 16; k++) dst[i * 16 + k] = src[k];
  }
  return out ? count : dst;
}

function jsCullSpheres(planes, spheres, count, mask) {
  const x0 = planes[0], y0 = planes[1], z0 = planes[2], d0 = planes[3];
  const x1 = planes[4], y1 = planes[5], z1 = planes[6], d1 = planes[7];
  const x2 = planes[8], y2 = planes[9], z2 = planes[10], d2 = planes[11];
  const x3 = planes[12], y3 = planes[13], z3 = planes[14], d3 = planes[15];
  const x4 = planes[16], y4 = planes[17], z4 = planes[18], d4 = planes[19];
  const x5 = planes[20], y5 = planes[21], z5 = planes[22], d5 = planes[23];
  let visible = 0;
  for (let i = 0; i < count; i++) {
    const o = i * 4;
    const x = spheres[o], y = spheres[o + 1], z = spheres[o + 2], r = spheres[o + 3];
    if (r < 0) { mask[i] = 1; visible++; continue; }
    if (!Number.isFinite(x + y + z + r)) { mask[i] = 0; continue; }
    const nr = -r;
    const vis = (x0 * x + y0 * y + z0 * z + d0 >= nr) &&
      (x1 * x + y1 * y + z1 * z + d1 >= nr) &&
      (x2 * x + y2 * y + z2 * z + d2 >= nr) &&
      (x3 * x + y3 * y + z3 * z + d3 >= nr) &&
      (x4 * x + y4 * y + z4 * z + d4 >= nr) &&
      (x5 * x + y5 * y + z5 * z + d5 >= nr) ? 1 : 0;
    mask[i] = vis;
    visible += vis;
  }
  return visible;
}

const planeScratchJS = new Float32Array(24);

export class RattleSoaScene {
  constructor(options = {}) {
    const { capacity = 0, engine: customEngine } = options;
    if (!Number.isInteger(capacity) || capacity < 0) throw new RangeError('Expected non-negative capacity');
    const wantBlood = customEngine === undefined
      ? !!(attachedBlood?.blood_soa_update_and_cull && attachedBlood?.blood_aabb_raycast_batch)
      : !!(customEngine?.blood_soa_update_and_cull && customEngine?.blood_aabb_raycast_batch);
    if (wantBlood) {
      const bw = customEngine ?? attachedBlood;
      this._w = bw;
      this._isBlood = true;
      this.handle = 1;
      this.isDisposed = false;
      this._cap = Math.max(16, capacity);
      this._count = 0;
      this._freeList = [];
      this._meshes = [];
      this._visLen = 0;
      this._instLen = 0;
      this._cmdLen = 0;
      this._transformsDirty = true;
      this._fullRebuildNeeded = true;
      this._dirtyCount = 0;
      this._lastUpdatedNodes = 0;
      this._qbvhBuilt = false;
      this._qbvh = new ScratchPool(bw);
      this._nodeCount = 0;
      this._boxCount = 0; // SoA stride of the last update, independent of later spawns.
      this._qbvhHitsLen = 0;
      this._slab = { ptr: 0, bytes: 0, off: null };
      this._planes = new ScratchPool(bw);
      this._scratch = new ScratchPool(bw);
      this._allocBloodSlab(this._cap);
      return;
    }
    const w = requireEngine(customEngine, 'rattle_soa_create');
    const handle = w.rattle_soa_create(capacity);
    if (!handle) throw new Error('Failed to create Rattle SoA scene');
    this._w = w;
    this._isBlood = false;
    this.handle = handle;
    this.isDisposed = false;
    this._planes = new ScratchPool(w);
    this._scratch = new ScratchPool(w);
  }
  _allocBloodSlab(cap) {
    const bw = this._w;
    let o = 0;
    const take = (n, sz) => { o = (o + 15) & ~15; const a = o; o += Math.max(1, n) * sz; return a; };
    const off = {
      parents: take(cap, 4),
      firstChild: take(cap, 4),
      nextSibling: take(cap, 4),
      dirtyFlags: take(cap, 1),
      dirtyList: take(cap, 4),
      dfsStack: take(cap, 4),
      alive: take(cap, 1),
      visFlag: take(cap, 1),
      trs: take(cap * 10, 4),
      radii: take(cap, 4),
      meshIds: take(cap, 4),
      matIds: take(cap, 4),
      colors: take(cap * 4, 4),
      worldMats: take(cap * 16, 4),
      boxesSoa: take(cap * 7, 4), // six bounds columns + exact world radii for cached culling
      outVis: take(cap, 4),
      outInst: take(cap * 20, 4),
      outCmds: take(Math.max(16, this._meshes.length) * 5, 4),
      outCounts: take(4, 4),
      qbvhHits: take(cap, 4),
    };
    const need = Math.ceil(((o + 15) & ~15) / 4096) * 4096 || 4096;
    const ptr = bw.blood_alloc(need, 16) >>> 0;
    if (!ptr) throw new Error(`Cannot allocate ${need} Blood SoA bytes`);
    const prev = this._slab;
    const buf = bw.memory.buffer;
    new Uint8Array(buf, ptr, need).fill(0);
    new Int32Array(buf, ptr + off.parents, cap).fill(-1);
    new Int32Array(buf, ptr + off.firstChild, cap).fill(-1);
    new Int32Array(buf, ptr + off.nextSibling, cap).fill(-1);
    if (prev && prev.ptr) {
      const oldCap = this._cap;
      const oldOff = prev.off;
      const copy = (k, bytes) => new Uint8Array(buf, ptr + off[k], bytes).set(new Uint8Array(buf, prev.ptr + oldOff[k], bytes));
      copy('parents', oldCap * 4);
      copy('firstChild', oldCap * 4);
      copy('nextSibling', oldCap * 4);
      if (this._dirtyCount > 0) copy('dirtyList', Math.min(this._dirtyCount, oldCap) * 4);
      copy('alive', oldCap);
      copy('visFlag', oldCap);
      copy('trs', oldCap * 40);
      copy('radii', oldCap * 4);
      copy('meshIds', oldCap * 4);
      copy('matIds', oldCap * 4);
      copy('colors', oldCap * 16);
      copy('worldMats', oldCap * 64);
      copy('boxesSoa', oldCap * 28);
      if (this._qbvhHitsLen) copy('qbvhHits', this._qbvhHitsLen * 4);
      bw.blood_free(prev.ptr, prev.bytes);
    }
    this._slab = { ptr, bytes: need, off };
    this._cap = cap;
  }
  _live() {
    if (this.isDisposed || !this.handle) throw new Error('RattleSoaScene is disposed');
    return this._w;
  }
  get lastUpdatedNodes() {
    return this._lastUpdatedNodes ?? 0;
  }
  _attachChild(child, parent) {
    if (parent < 0) return;
    const buf = this._w.memory.buffer, base = this._slab.ptr, off = this._slab.off;
    const firstChild = new Int32Array(buf, base + off.firstChild, this._cap);
    const nextSibling = new Int32Array(buf, base + off.nextSibling, this._cap);
    nextSibling[child] = firstChild[parent];
    firstChild[parent] = child;
  }
  _detachChild(child) {
    const buf = this._w.memory.buffer, base = this._slab.ptr, off = this._slab.off;
    const parents = new Int32Array(buf, base + off.parents, this._cap);
    const parent = parents[child];
    const nextSibling = new Int32Array(buf, base + off.nextSibling, this._cap);
    if (parent >= 0 && parent < this._cap) {
      const firstChild = new Int32Array(buf, base + off.firstChild, this._cap);
      let cur = firstChild[parent], prev = -1;
      for (let steps = 0; cur >= 0 && steps < this._cap; steps++) {
        if (cur === child) {
          if (prev < 0) firstChild[parent] = nextSibling[child];
          else nextSibling[prev] = nextSibling[child];
          break;
        }
        prev = cur;
        cur = nextSibling[cur];
      }
    }
    parents[child] = -1;
    nextSibling[child] = -1;
  }
  _markDirty(idx) {
    this._transformsDirty = true;
    this._qbvhBuilt = false;
    if (this._fullRebuildNeeded) return;
    if (this._dirtyCount < this._cap) {
      new Uint32Array(this._w.memory.buffer, this._slab.ptr + this._slab.off.dirtyList, this._cap)[this._dirtyCount++] = idx >>> 0;
    } else {
      this._fullRebuildNeeded = true;
    }
  }
  _invalidateTransforms() {
    this._transformsDirty = true;
    this._fullRebuildNeeded = true;
    this._dirtyCount = 0;
    this._qbvhBuilt = false;
  }
  spawn({ parent = -1, meshId = 0, materialId = 0, radius = 1 } = {}) {
    const w = this._live();
    if (this._isBlood) {
      const reused = this._freeList.length > 0;
      const id = reused ? this._freeList.pop() : this._count++;
      if (id >= this._cap) this._allocBloodSlab(this._cap * 2);
      const buf = w.memory.buffer, base = this._slab.ptr, off = this._slab.off;
      const p = parent < 0 ? -1 : parent | 0;
      new Int32Array(buf, base + off.parents, this._cap)[id] = p;
      new Int32Array(buf, base + off.firstChild, this._cap)[id] = -1;
      new Int32Array(buf, base + off.nextSibling, this._cap)[id] = -1;
      if (p >= 0 && p < this._count && p !== id) this._attachChild(id, p);
      new Uint8Array(buf, base + off.alive, this._cap)[id] = 1;
      new Uint8Array(buf, base + off.visFlag, this._cap)[id] = 1;
      const trs = new Float32Array(buf, base + off.trs, this._cap * 10);
      const t = id * 10;
      trs[t] = 0; trs[t + 1] = 0; trs[t + 2] = 0;
      trs[t + 3] = 0; trs[t + 4] = 0; trs[t + 5] = 0; trs[t + 6] = 1;
      trs[t + 7] = 1; trs[t + 8] = 1; trs[t + 9] = 1;
      new Float32Array(buf, base + off.radii, this._cap)[id] = radius;
      new Uint32Array(buf, base + off.meshIds, this._cap)[id] = meshId >>> 0;
      new Uint32Array(buf, base + off.matIds, this._cap)[id] = materialId >>> 0;
      const col = new Float32Array(buf, base + off.colors, this._cap * 4);
      const c = id * 4;
      col[c] = 1; col[c + 1] = 1; col[c + 2] = 1; col[c + 3] = 1;
      if (reused && this._count === this._boxCount) this._markDirty(id);
      else this._invalidateTransforms();
      return id;
    }
    const p = parent < 0 ? NO_PARENT : parent >>> 0;
    const id = w.rattle_soa_spawn(this.handle, p, meshId >>> 0, materialId >>> 0, radius);
    if (id < 0) throw new Error('Failed to spawn SoA entity');
    return id;
  }
  despawn(index) {
    const w = this._live();
    if (this._isBlood) {
      const idx = index >>> 0;
      if (idx >= this._count) return false;
      const { ptr, off } = this._slab, buf = w.memory.buffer;
      const alive = new Uint8Array(buf, ptr + off.alive, this._cap);
      if (!alive[idx]) return false;
      alive[idx] = 0;
      this._detachChild(idx);
      const firstChild = new Int32Array(buf, ptr + off.firstChild, this._cap);
      const nextSibling = new Int32Array(buf, ptr + off.nextSibling, this._cap);
      const parents = new Int32Array(buf, ptr + off.parents, this._cap);
      // Detach direct children before another entity can reuse this slot.
      let ch = firstChild[idx];
      firstChild[idx] = -1;
      for (let steps = 0; ch >= 0 && steps < this._cap; steps++) {
        const nxt = nextSibling[ch];
        parents[ch] = -1;
        nextSibling[ch] = -1;
        this._markDirty(ch);
        ch = nxt;
      }
      if (idx < this._boxCount) {
        const boxes = new Float32Array(buf, ptr + off.boxesSoa, this._boxCount * 6);
        boxes[idx] = 1e30;
        boxes[this._boxCount + idx] = 1e30;
        boxes[2 * this._boxCount + idx] = 1e30;
        boxes[3 * this._boxCount + idx] = -1e30;
        boxes[4 * this._boxCount + idx] = -1e30;
        boxes[5 * this._boxCount + idx] = -1e30;
      }
      this._markDirty(idx);
      this._freeList.push(idx);
      return true;
    }
    return !!w.rattle_soa_despawn(this.handle, index >>> 0);
  }
  setParent(index, parent = -1) {
    const w = this._live();
    if (this._isBlood) {
      const idx = index >>> 0;
      if (idx >= this._count) return false;
      const buf = w.memory.buffer, base = this._slab.ptr, off = this._slab.off;
      const alive = new Uint8Array(buf, base + off.alive, this._count);
      const parents = new Int32Array(buf, base + off.parents, this._count);
      if (!alive[idx]) return false;
      const next = parent < 0 ? -1 : parent | 0;
      for (let p = next, depth = 0; p >= 0; p = parents[p]) {
        if (!alive[p] || p === idx || ++depth > this._count) return false;
      }
      if (parents[idx] === next) return true;
      this._detachChild(idx);
      parents[idx] = next;
      if (next >= 0) this._attachChild(idx, next);
      this._markDirty(idx);
      return true;
    }
    const p = parent < 0 ? NO_PARENT : parent >>> 0;
    return !!w.rattle_soa_set_parent(this.handle, index >>> 0, p);
  }
  setTransform(index, px, py, pz, qx = 0, qy = 0, qz = 0, qw = 1, sx = 1, sy = 1, sz = 1) {
    const w = this._live();
    if (this._isBlood) {
      const idx = index >>> 0;
      const buf = w.memory.buffer, base = this._slab.ptr, off = this._slab.off;
      if (idx >= this._count || !new Uint8Array(buf, base + off.alive, this._cap)[idx]) {
        throw new Error(`Invalid SoA transform update for entity ${index}`);
      }
      const trs = new Float32Array(buf, base + off.trs, this._cap * 10);
      const t = idx * 10;
      trs[t] = px; trs[t + 1] = py; trs[t + 2] = pz;
      trs[t + 3] = qx; trs[t + 4] = qy; trs[t + 5] = qz; trs[t + 6] = qw;
      trs[t + 7] = sx; trs[t + 8] = sy; trs[t + 9] = sz;
      this._markDirty(idx);
      return this;
    }
    const ok = w.rattle_soa_set_transform(
      this.handle, index >>> 0, px, py, pz, qx, qy, qz, qw, sx, sy, sz
    );
    if (!ok) throw new Error(`Invalid SoA transform update for entity ${index}`);
    return this;
  }
  setMeta(index, { visible = true, meshId = 0, materialId = 0, radius = 1, color = [1, 1, 1, 1] } = {}) {
    const w = this._live();
    const r = color?.r ?? color[0] ?? 1, g = color?.g ?? color[1] ?? 1;
    const b = color?.b ?? color[2] ?? 1, a = color?.a ?? color[3] ?? 1;
    if (this._isBlood) {
      const idx = index >>> 0;
      const buf = w.memory.buffer, base = this._slab.ptr, off = this._slab.off;
      if (idx >= this._count || !new Uint8Array(buf, base + off.alive, this._cap)[idx]) {
        throw new Error(`Invalid SoA metadata update for entity ${index}`);
      }
      new Uint8Array(buf, base + off.visFlag, this._cap)[idx] = visible ? 1 : 0;
      new Uint32Array(buf, base + off.meshIds, this._cap)[idx] = meshId >>> 0;
      new Uint32Array(buf, base + off.matIds, this._cap)[idx] = materialId >>> 0;
      new Float32Array(buf, base + off.radii, this._cap)[idx] = radius;
      const col = new Float32Array(buf, base + off.colors, this._cap * 4);
      const c = idx * 4;
      col[c] = r; col[c + 1] = g; col[c + 2] = b; col[c + 3] = a;
      this._markDirty(idx);
      return this;
    }
    const ok = w.rattle_soa_set_meta(
      this.handle, index >>> 0, visible ? 1 : 0, meshId >>> 0, materialId >>> 0, radius, r, g, b, a
    );
    if (!ok) throw new Error(`Invalid SoA metadata update for entity ${index}`);
    return this;
  }
  setMeshes(meshes) {
    const w = this._live(), n = meshes.length;
    if (this._isBlood) {
      this._meshes = Array.from(meshes, m => [m.indexCount >>> 0, (m.firstIndex ?? 0) >>> 0, (m.baseVertex ?? 0) >>> 0]);
      if (n > 16) this._allocBloodSlab(this._cap);
      return this;
    }
    if (!n) {
      if (!w.rattle_soa_set_meshes(this.handle, 0, 0)) throw new Error('Failed to clear SoA meshes');
      return this;
    }
    const ptr = this._scratch.ensure(n * 12);
    const view = new DataView(w.memory.buffer, ptr, n * 12);
    for (let i = 0; i < n; i++) {
      const m = meshes[i];
      view.setUint32(i * 12, m.indexCount >>> 0, true);
      view.setUint32(i * 12 + 4, (m.firstIndex ?? 0) >>> 0, true);
      view.setInt32(i * 12 + 8, (m.baseVertex ?? 0) | 0, true);
    }
    if (!w.rattle_soa_set_meshes(this.handle, ptr, n)) throw new Error('Invalid SoA mesh archetype list');
    return this;
  }
  applyDeltas(deltas, count) {
    const w = this._live();
    if (this._isBlood) {
      const buf = w.memory.buffer, base = this._slab.ptr, off = this._slab.off;
      const alive = new Uint8Array(buf, base + off.alive, this._cap);
      const vis = new Uint8Array(buf, base + off.visFlag, this._cap);
      const trs = new Float32Array(buf, base + off.trs, this._cap * 10);
      let changed = 0;
      if (ArrayBuffer.isView(deltas)) {
        const n = count ?? Math.floor(deltas.byteLength / 36);
        if (!n) return 0;
        const bytes = n * 36;
        if (deltas.byteLength < bytes) throw new RangeError('Delta buffer smaller than count * 36 bytes');
        const dv = new DataView(deltas.buffer, deltas.byteOffset, bytes);
        for (let i = 0; i < n; i++) {
          const b = i * 36, idx = dv.getUint32(b, true);
          if (idx >= this._count || !alive[idx]) continue;
          const t = idx * 10;
          trs[t] = dv.getFloat32(b + 4, true);
          trs[t + 1] = dv.getFloat32(b + 8, true);
          trs[t + 2] = dv.getFloat32(b + 12, true);
          const flags = dv.getUint32(b + 32, true);
          if (flags & 1) {
            trs[t + 3] = dv.getFloat32(b + 16, true);
            trs[t + 4] = dv.getFloat32(b + 20, true);
            trs[t + 5] = dv.getFloat32(b + 24, true);
            trs[t + 6] = dv.getFloat32(b + 28, true);
          }
          if (flags & 2) vis[idx] = (flags & 4) ? 1 : 0;
          this._markDirty(idx);
          changed++;
        }
        return changed;
      }
      const n = count ?? deltas.length;
      for (let i = 0; i < n; i++) {
        const d = deltas[i], idx = d.index >>> 0;
        if (idx >= this._count || !alive[idx]) continue;
        const t = idx * 10;
        trs[t] = d.px; trs[t + 1] = d.py; trs[t + 2] = d.pz;
        const hasRot = d.hasRot ?? (d.qx !== undefined || d.qw !== undefined);
        if (hasRot) {
          trs[t + 3] = d.qx ?? 0; trs[t + 4] = d.qy ?? 0; trs[t + 5] = d.qz ?? 0; trs[t + 6] = d.qw ?? 1;
        }
        if (d.visible !== undefined) vis[idx] = d.visible ? 1 : 0;
        this._markDirty(idx);
        changed++;
      }
      return changed;
    }
    if (ArrayBuffer.isView(deltas)) {
      const n = count ?? Math.floor(deltas.byteLength / 36);
      if (!n) return 0;
      const bytes = n * 36;
      if (deltas.byteLength < bytes) throw new RangeError('Delta buffer smaller than count * 36 bytes');
      const ptr = this._scratch.ensure(bytes);
      new Uint8Array(w.memory.buffer, ptr, bytes).set(new Uint8Array(deltas.buffer, deltas.byteOffset, bytes));
      const changed = w.rattle_soa_apply_deltas(this.handle, ptr, n);
      if (changed < 0) throw new Error('Invalid SoA delta payload');
      return changed;
    }
    const n = count ?? deltas.length;
    if (!n) return 0;
    const ptr = this._scratch.ensure(n * 36);
    const u32 = new Uint32Array(w.memory.buffer, ptr, n * 9);
    const f32 = new Float32Array(w.memory.buffer, ptr, n * 9);
    for (let i = 0; i < n; i++) {
      const d = deltas[i], o = i * 9;
      u32[o] = d.index >>> 0;
      f32[o + 1] = d.px; f32[o + 2] = d.py; f32[o + 3] = d.pz;
      const hasRot = d.hasRot ?? (d.qx !== undefined || d.qw !== undefined);
      f32[o + 4] = d.qx ?? 0; f32[o + 5] = d.qy ?? 0; f32[o + 6] = d.qz ?? 0; f32[o + 7] = d.qw ?? 1;
      let flags = hasRot ? 1 : 0;
      if (d.visible !== undefined) flags |= 2 | (d.visible ? 4 : 0);
      u32[o + 8] = flags;
    }
    const changed = w.rattle_soa_apply_deltas(this.handle, ptr, n);
    if (changed < 0) throw new Error('Invalid SoA delta payload');
    return changed;
  }
  updateDirtyTransforms() {
    const w = this._live();
    if (!this._isBlood || typeof w.blood_transform_graph_update_dirty !== 'function') {
      return 0;
    }
    const n = this._count;
    if (n === 0 || (!this._transformsDirty && !this._fullRebuildNeeded)) {
      this._lastUpdatedNodes = 0;
      return 0;
    }
    const base = this._slab.ptr, off = this._slab.off, cap = this._cap;
    let dc = this._dirtyCount;
    if (this._fullRebuildNeeded || this._boxCount !== n) {
      const list = new Uint32Array(w.memory.buffer, base + off.dirtyList, cap);
      for (let i = 0; i < n; i++) list[i] = i;
      dc = n;
    }
    const updated = w.blood_transform_graph_update_dirty(
      base + off.parents, cap,
      base + off.firstChild, cap,
      base + off.nextSibling, cap,
      base + off.alive, cap,
      base + off.trs, cap * 10,
      base + off.radii, cap,
      n,
      base + off.dirtyList, cap, dc,
      base + off.dirtyFlags, cap,
      base + off.dfsStack, cap,
      base + off.outVis, cap,
      base + off.worldMats, cap * 16,
      base + off.boxesSoa, cap * 7,
    );
    if (updated < 0) throw new Error('SoA sparse transform update failed');
    this._transformsDirty = false;
    this._fullRebuildNeeded = false;
    this._dirtyCount = 0;
    this._boxCount = n;
    this._qbvhBuilt = false;
    this._lastUpdatedNodes = updated;
    return updated;
  }
  updateAndCull(frustumOrPlanes, numMaterials = 0) {
    const w = this._live();
    const ptr = this._planes.ensure(96);
    writePlanes(new Float32Array(w.memory.buffer, ptr, 24), frustumOrPlanes);
    if (this._isBlood) {
      const n = this._count, mc = this._meshes.length;
      const mLen = Math.max(1, mc * 3);
      const mPtr = this._scratch.ensure(mLen * 4);
      if (mc) {
        const mArr = new Uint32Array(w.memory.buffer, mPtr, mc * 3);
        for (let i = 0; i < mc; i++) {
          mArr[i * 3] = this._meshes[i][0];
          mArr[i * 3 + 1] = this._meshes[i][1];
          mArr[i * 3 + 2] = this._meshes[i][2];
        }
      }
      const base = this._slab.ptr, off = this._slab.off, cap = this._cap;
      const cached = !this._transformsDirty && !this._fullRebuildNeeded && this._boxCount === n &&
        typeof w.blood_soa_cull_cached === 'function';
      const sparse = !cached && !this._fullRebuildNeeded && this._boxCount === n &&
        this._dirtyCount > 0 && this._dirtyCount * 4 <= n &&
        typeof w.blood_soa_update_dirty_and_cull === 'function';
      const visible = cached ? w.blood_soa_cull_cached(
        base + off.alive, cap, base + off.visFlag, cap,
        base + off.meshIds, cap, base + off.colors, cap * 4,
        n, ptr, 24, mPtr, mLen, mc,
        base + off.worldMats, cap * 16, base + off.boxesSoa, cap * 7,
        base + off.outVis, cap, base + off.outInst, cap * 20,
        base + off.outCmds, Math.max(16, mc) * 5, base + off.outCounts, 4
      ) : sparse ? w.blood_soa_update_dirty_and_cull(
        base + off.parents, cap,
        base + off.firstChild, cap,
        base + off.nextSibling, cap,
        base + off.alive, cap,
        base + off.visFlag, cap,
        base + off.trs, cap * 10,
        base + off.radii, cap,
        base + off.meshIds, cap,
        base + off.matIds, cap,
        base + off.colors, cap * 4,
        n,
        base + off.dirtyList, cap, this._dirtyCount,
        base + off.dirtyFlags, cap,
        base + off.dfsStack, cap,
        ptr, 24, mPtr, mLen, mc,
        base + off.worldMats, cap * 16,
        base + off.boxesSoa, cap * 7,
        base + off.outVis, cap,
        base + off.outInst, cap * 20,
        base + off.outCmds, Math.max(16, mc) * 5,
        base + off.outCounts, 4
      ) : w.blood_soa_update_and_cull(
        base + off.parents, cap,
        base + off.alive, cap,
        base + off.visFlag, cap,
        base + off.trs, cap * 10,
        base + off.radii, cap,
        base + off.meshIds, cap,
        base + off.matIds, cap,
        base + off.colors, cap * 4,
        n, ptr, 24, mPtr, mLen, mc,
        base + off.worldMats, cap * 16,
        base + off.boxesSoa, cap * 7,
        base + off.outVis, cap,
        base + off.outInst, cap * 20,
        base + off.outCmds, Math.max(16, mc) * 5,
        base + off.outCounts, 4
      );
      if (visible < 0) throw new Error('SoA update and cull failed');
      const counts = new Uint32Array(w.memory.buffer, base + off.outCounts, 4);
      if (!cached) this._qbvhBuilt = false;
      this._transformsDirty = false;
      this._fullRebuildNeeded = false;
      this._dirtyCount = 0;
      this._boxCount = n;
      this._visLen = visible;
      this._instLen = counts[0];
      this._cmdLen = counts[1];
      this._lastUpdatedNodes = cached ? 0 : (sparse ? counts[3] : n);
      return visible;
    }
    const visible = w.rattle_soa_update_and_cull(this.handle, ptr, numMaterials >>> 0);
    if (visible < 0) throw new Error('SoA update and cull failed');
    return visible;
  }
  visibleIndicesView() {
    const w = this._live();
    if (this._isBlood) return this._visLen ? new Uint32Array(w.memory.buffer, this._slab.ptr + this._slab.off.outVis, this._visLen) : EMPTY_U32;
    const len = w.rattle_soa_visible_len(this.handle);
    return len ? new Uint32Array(w.memory.buffer, w.rattle_soa_visible_ptr(this.handle), len) : EMPTY_U32;
  }
  worldMatricesView() {
    const w = this._live();
    if (this._isBlood) return this._count ? new Float32Array(w.memory.buffer, this._slab.ptr + this._slab.off.worldMats, this._count * 16) : EMPTY_F32;
    const len = w.rattle_soa_world_matrices_len(this.handle);
    return len ? new Float32Array(w.memory.buffer, w.rattle_soa_world_matrices_ptr(this.handle), len) : EMPTY_F32;
  }
  instancesBytesView() {
    const w = this._live();
    if (this._isBlood) return this._instLen ? new Uint8Array(w.memory.buffer, this._slab.ptr + this._slab.off.outInst, this._instLen * 80) : EMPTY_U8;
    const bytes = w.rattle_soa_instances_byte_len(this.handle);
    return bytes ? new Uint8Array(w.memory.buffer, w.rattle_soa_instances_ptr(this.handle), bytes) : EMPTY_U8;
  }
  commandsBytesView() {
    const w = this._live();
    if (this._isBlood) return this._cmdLen ? new Uint8Array(w.memory.buffer, this._slab.ptr + this._slab.off.outCmds, this._cmdLen * 20) : EMPTY_U8;
    const count = w.rattle_soa_commands_count(this.handle);
    return count ? new Uint8Array(w.memory.buffer, w.rattle_soa_commands_ptr(this.handle), count * 20) : EMPTY_U8;
  }
  bindIndirectMesh(mesh) {
    const cmds = this.commandsBytesView();
    if (!this._isBlood) return mesh.setIndirect(this.instancesBytesView(), cmds);
    const n = this._instLen;
    // A defaulted stride still reports length 2 on the built-in mesh. Don't
    // feed 80B data to old consumers (six records are also divisible by 96).
    if (mesh.setIndirect.length >= 3 || mesh.setIndirect === InstancedMesh.prototype.setIndirect) {
      try { return mesh.setIndirect(this.instancesBytesView(), cmds, 80); }
      catch { /* compatibility backend only accepts the padded layout */ }
    }
    if (!n) return mesh.setIndirect(EMPTY_U8, cmds);
    const w = this._live();
    const src = new Float32Array(w.memory.buffer, this._slab.ptr + this._slab.off.outInst, n * 20);
    if (!this._inst96 || this._inst96.length < n * 24) this._inst96 = new Float32Array(Math.max(n, this._cap) * 24);
    const dst = this._inst96;
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 20, d += 24) {
      dst[d] = src[s]; dst[d + 1] = src[s + 1]; dst[d + 2] = src[s + 2]; dst[d + 3] = src[s + 3];
      dst[d + 4] = src[s + 4]; dst[d + 5] = src[s + 5]; dst[d + 6] = src[s + 6]; dst[d + 7] = src[s + 7];
      dst[d + 8] = src[s + 8]; dst[d + 9] = src[s + 9]; dst[d + 10] = src[s + 10]; dst[d + 11] = src[s + 11];
      dst[d + 12] = src[s + 12]; dst[d + 13] = src[s + 13]; dst[d + 14] = src[s + 14]; dst[d + 15] = src[s + 15];
      dst[d + 16] = src[s + 16]; dst[d + 17] = src[s + 17]; dst[d + 18] = src[s + 18]; dst[d + 19] = src[s + 19];
      dst[d + 20] = 0; dst[d + 21] = 0; dst[d + 22] = 0; dst[d + 23] = 0;
    }
    return mesh.setIndirect(new Uint8Array(dst.buffer, 0, n * 96), cmds);
  }
  buildQbvh() {
    const w = this._live();
    if (this._isBlood) {
      const live = this._count - this._freeList.length;
      if (this._qbvhBuilt || live < 64 || this._transformsDirty || !w.blood_qbvh_build ||
          !w.blood_qbvh_raycast_batch || !w.blood_qbvh_query_box) return live;
      const n = this._boxCount;
      // Each level packs four children per node, including the partial tail.
      let nodes = 0;
      for (let width = n; width > 1;) { width = Math.ceil(width / 4); nodes += width; }
      const nodePtr = this._qbvh.ensure(nodes * 112);
      const work = this._scratch.ensure(n * 12);
      const built = w.blood_qbvh_build(this._slab.ptr + this._slab.off.boxesSoa, n * 6, n,
        nodePtr, nodes * 28, work, n, work + n * 4, n, work + n * 8, n);
      if (built < 0) throw new Error('Failed to build Blood QBVH');
      this._nodeCount = built;
      this._qbvhBuilt = built > 0;
      return live;
    }
    const count = w.rattle_soa_qbvh_build(this.handle);
    if (count < 0) throw new Error('Failed to build SoA QBVH');
    return count;
  }
  _bloodRaycast(rays, n, ids, distances) {
    const w = this._w;
    return this._qbvhBuilt
      ? w.blood_qbvh_raycast_batch(this._qbvh.ptr, this._nodeCount * 28, this._nodeCount,
          rays, n * 7, n, ids, n, distances, n)
      : w.blood_aabb_raycast_batch(this._slab.ptr + this._slab.off.boxesSoa, this._boxCount * 6, this._boxCount,
          rays, n * 7, n, ids, n, distances, n);
  }
  raycast(origin, direction) {
    const w = this._live();
    const [ox, oy, oz] = readVec3(origin);
    const [dx, dy, dz] = readVec3(direction);
    if (this._isBlood) {
      if (!this._boxCount) return null;
      const ptr = this._scratch.ensure(48);
      const buf = w.memory.buffer;
      const rArr = new Float32Array(buf, ptr, 7);
      rArr[0] = ox; rArr[1] = oy; rArr[2] = oz; rArr[3] = dx; rArr[4] = dy; rArr[5] = dz; rArr[6] = 0;
      const hits = this._bloodRaycast(ptr, 1, ptr + 32, ptr + 36);
      if (hits <= 0) return null;
      const id = new Int32Array(w.memory.buffer, ptr + 32, 1)[0];
      if (id < 0) return null;
      return { index: id, distance: new Float32Array(w.memory.buffer, ptr + 36, 1)[0] };
    }
    const outPtr = this._scratch.ensure(4);
    const id = w.rattle_soa_qbvh_raycast(this.handle, ox, oy, oz, dx, dy, dz, outPtr);
    if (id < 0) return null;
    return { index: id, distance: new Float32Array(w.memory.buffer, outPtr, 1)[0] };
  }
  raycastBatch(rays, outIds, outDistances) {
    const w = this._live();
    const count = Math.floor(rays.length / 6);
    const ids = outIds && outIds.length >= count ? outIds : new Int32Array(count);
    const wantDist = outDistances !== null;
    const distances = !wantDist ? null
      : (outDistances && outDistances.length >= count ? outDistances : new Float32Array(count));
    if (!count) {
      return { hitCount: 0, ids: ids.subarray(0, 0), distances: distances ? distances.subarray(0, 0) : null };
    }
    if (this._isBlood) {
      const raysBytes = count * 28, outBytes = count * 4;
      const total = raysBytes + outBytes + outBytes;
      const base = this._scratch.ensure(total);
      const raysPtr = base, idsPtr = base + raysBytes, distPtr = idsPtr + outBytes;
      const dst = new Float32Array(w.memory.buffer, raysPtr, count * 7);
      for (let i = 0; i < count; i++) {
        const si = i * 6, di = i * 7;
        dst[di] = rays[si]; dst[di + 1] = rays[si + 1]; dst[di + 2] = rays[si + 2];
        dst[di + 3] = rays[si + 3]; dst[di + 4] = rays[si + 4]; dst[di + 5] = rays[si + 5];
        dst[di + 6] = 0;
      }
      const hitCount = this._bloodRaycast(raysPtr, count, idsPtr, distPtr);
      if (hitCount < 0) throw new Error('SoA QBVH batch raycast failed');
      ids.set(new Int32Array(w.memory.buffer, idsPtr, count));
      if (distances) distances.set(new Float32Array(w.memory.buffer, distPtr, count));
      return { hitCount, ids: ids.subarray(0, count), distances: distances ? distances.subarray(0, count) : null };
    }
    const raysBytes = count * 24, outBytes = count * 4;
    const total = raysBytes + outBytes + outBytes;
    const base = this._scratch.ensure(total);
    const raysPtr = base, idsPtr = base + raysBytes, distPtr = idsPtr + outBytes;
    const dst = new Float32Array(w.memory.buffer, raysPtr, count * 6);
    if (rays instanceof Float32Array) dst.set(rays.length === count * 6 ? rays : rays.subarray(0, count * 6));
    else for (let i = 0; i < count * 6; i++) dst[i] = rays[i];
    const hitCount = w.rattle_soa_qbvh_raycast_batch(this.handle, raysPtr, count, idsPtr, wantDist ? distPtr : 0);
    if (hitCount < 0) throw new Error('SoA QBVH batch raycast failed');
    ids.set(new Int32Array(w.memory.buffer, idsPtr, count));
    if (distances) distances.set(new Float32Array(w.memory.buffer, distPtr, count));
    return { hitCount, ids: ids.subarray(0, count), distances: distances ? distances.subarray(0, count) : null };
  }
  queryBox(minOrBox, max) {
    const w = this._live();
    const [minX, minY, minZ] = readVec3(minOrBox?.min ?? minOrBox);
    const [maxX, maxY, maxZ] = readVec3(max ?? minOrBox?.max);
    if (this._isBlood) {
      if (!this._boxCount) { this._qbvhHitsLen = 0; return EMPTY_U32; }
      const out = this._slab.ptr + this._slab.off.qbvhHits;
      const count = this._qbvhBuilt
        ? w.blood_qbvh_query_box(this._qbvh.ptr, this._nodeCount * 28, this._nodeCount,
            minX, minY, minZ, maxX, maxY, maxZ, out, this._cap)
        : w.blood_aabb_query_box(this._slab.ptr + this._slab.off.boxesSoa, this._boxCount * 6, this._boxCount,
            minX, minY, minZ, maxX, maxY, maxZ, out, this._cap);
      if (count < 0) throw new Error('SoA QBVH box query failed');
      this._qbvhHitsLen = count;
      const hits = count ? new Uint32Array(w.memory.buffer, out, count) : EMPTY_U32;
      return this._qbvhBuilt && count > 1 ? hits.sort() : hits;
    }
    const count = w.rattle_soa_qbvh_query_box(this.handle, minX, minY, minZ, maxX, maxY, maxZ);
    if (count < 0) throw new Error('SoA QBVH box query failed');
    return count ? new Uint32Array(w.memory.buffer, w.rattle_soa_qbvh_hits_ptr(this.handle), count) : EMPTY_U32;
  }
  qbvhHitsView() {
    const w = this._live();
    if (this._isBlood) return this._qbvhHitsLen ? new Uint32Array(w.memory.buffer, this._slab.ptr + this._slab.off.qbvhHits, this._qbvhHitsLen) : EMPTY_U32;
    const len = w.rattle_soa_qbvh_hits_len(this.handle);
    return len ? new Uint32Array(w.memory.buffer, w.rattle_soa_qbvh_hits_ptr(this.handle), len) : EMPTY_U32;
  }
  dispose() {
    if (this.isDisposed) return;
    this.isDisposed = true;
    this._planes.release();
    this._scratch.release();
    if (this._isBlood) {
      this._qbvh.release();
      if (this._slab?.ptr) {
        this._w.blood_free(this._slab.ptr, this._slab.bytes);
        this._slab = null;
      }
      this.handle = 0;
      return;
    }
    if (this.handle) {
      this._w.rattle_soa_destroy(this.handle);
      this.handle = 0;
    }
  }
}

export class RattleSphereCuller {
  constructor(customEngine) {
    this._custom = customEngine;
    this._pool = null;
    this._poolEngine = null;
    this._planesBuf = null;
    this._planesView = null;
    this._spheresView = null;
    this._outView = null;
    this._viewCount = 0;
    this._viewBase = 0;
    this._resPool = null;
    this._resEngine = null;
    this._resSpheresJS = null;
    this._resCount = 0;
    this._resCap = 0;
    this._resPlanesPtr = 0;
    this._resSpheresPtr = 0;
    this._resOutPtr = 0;
    this._resBuf = null;
    this._resPlanesView = null;
    this._resSpheresView = null;
    this._resOutView = null;
    this.isDisposed = false;
  }
  _ensureResident(cap) {
    const w = resolveEngine(this._custom, 'rattle_cull_spheres', 'blood_cull_spheres');
    if (!w) {
      if (!this._resSpheresJS || this._resSpheresJS.length < cap * 4) {
        const next = new Float32Array(Math.max(cap, 256) * 4);
        if (this._resSpheresJS) next.set(this._resSpheresJS);
        this._resSpheresJS = next;
        this._resCap = next.length >> 2;
      }
      return null;
    }
    if (this._resEngine !== w) {
      this._resPool?.release();
      this._resPool = new ScratchPool(w);
      this._resEngine = w;
      this._resSpheresPtr = 0;
      this._resCap = 0;
      this._resBuf = null;
    }
    if (cap > this._resCap) {
      const nextCap = Math.max(cap, this._resCap ? this._resCap * 2 : 256);
      const oldCount = this._resCount;
      let saved = null;
      if (oldCount > 0 && this._resSpheresPtr) {
        saved = new Float32Array(w.memory.buffer, this._resSpheresPtr, oldCount * 4).slice();
      }
      const sphereBytes = nextCap * 16;
      const base = this._resPool.ensure(96 + sphereBytes + nextCap);
      this._resPlanesPtr = base;
      this._resSpheresPtr = base + 96;
      this._resOutPtr = base + 96 + sphereBytes;
      this._resCap = nextCap;
      this._resBuf = null;
      if (saved) new Float32Array(w.memory.buffer, this._resSpheresPtr, oldCount * 4).set(saved);
    }
    if (this._resBuf !== w.memory.buffer) {
      const buf = (this._resBuf = w.memory.buffer);
      this._resPlanesView = new Float32Array(buf, this._resPlanesPtr, 24);
      this._resSpheresView = new Float32Array(buf, this._resSpheresPtr, this._resCap * 4);
      this._resOutView = new Uint8Array(buf, this._resOutPtr, this._resCap);
    }
    return w;
  }
  setSpheres(spheres, count = Math.floor(spheres.length / 4)) {
    if (this.isDisposed) throw new Error('RattleSphereCuller is disposed');
    const n = count | 0;
    if (!n) { this._resCount = 0; return this; }
    // _ensureResident may copy the old allocation, so commit the new length last.
    const w = this._ensureResident(n);
    const dst = w ? this._resSpheresView : this._resSpheresJS;
    const len = n * 4;
    if (spheres instanceof Float32Array) dst.set(spheres.length === len ? spheres : spheres.subarray(0, len));
    else for (let i = 0; i < len; i++) dst[i] = spheres[i];
    this._resCount = n;
    return this;
  }
  updateSphere(index, x, y, z, r) {
    if (this.isDisposed) throw new Error('RattleSphereCuller is disposed');
    const i = index | 0;
    if (i < 0) throw new RangeError('Negative sphere index');
    const need = i + 1;
    const w = this._ensureResident(need);
    if (need > this._resCount) this._resCount = need;
    const dst = w ? this._resSpheresView : this._resSpheresJS;
    const o = i * 4;
    dst[o] = x; dst[o + 1] = y; dst[o + 2] = z; dst[o + 3] = r;
    return this;
  }
  cullResident(frustumOrPlanes, count = this._resCount, outMask) {
    if (this.isDisposed) throw new Error('RattleSphereCuller is disposed');
    const n = Math.min(count | 0, this._resCount);
    const mask = outMask && outMask.length >= n ? outMask : new Uint8Array(n);
    if (n <= 0) return { visibleCount: 0, mask: mask.subarray(0, 0) };
    const w = this._ensureResident(n);
    if (!w) {
      writePlanes(planeScratchJS, frustumOrPlanes);
      const visibleCount = jsCullSpheres(planeScratchJS, this._resSpheresJS, n, mask);
      return { visibleCount, mask: mask.subarray(0, n) };
    }
    writePlanes(this._resPlanesView, frustumOrPlanes);
    const visibleCount = typeof w.blood_cull_spheres === 'function'
      ? w.blood_cull_spheres(this._resPlanesPtr, 24, this._resSpheresPtr, n * 4, this._resOutPtr, n)
      : w.rattle_cull_spheres(this._resPlanesPtr, this._resSpheresPtr, n, this._resOutPtr);
    if (visibleCount < 0) throw new Error('WASM sphere culling failed');
    if (this._resBuf !== w.memory.buffer) {
      const buf = (this._resBuf = w.memory.buffer);
      this._resPlanesView = new Float32Array(buf, this._resPlanesPtr, 24);
      this._resSpheresView = new Float32Array(buf, this._resSpheresPtr, this._resCap * 4);
      this._resOutView = new Uint8Array(buf, this._resOutPtr, this._resCap);
    }
    mask.set(this._resOutView.subarray(0, n));
    return { visibleCount, mask: mask.subarray(0, n) };
  }
  cull(frustumOrPlanes, spheres, outMask) {
    if (this.isDisposed) throw new Error('RattleSphereCuller is disposed');
    const count = Math.floor(spheres.length / 4);
    const mask = outMask && outMask.length >= count ? outMask : new Uint8Array(count);
    if (!count) return { visibleCount: 0, mask: mask.subarray(0, 0) };
    const w = resolveEngine(this._custom, 'rattle_cull_spheres', 'blood_cull_spheres');
    if (!w) {
      writePlanes(planeScratchJS, frustumOrPlanes);
      const visibleCount = jsCullSpheres(planeScratchJS, spheres, count, mask);
      return { visibleCount, mask: mask.subarray(0, count) };
    }
    if (this._poolEngine !== w) {
      this._pool?.release();
      this._pool = new ScratchPool(w);
      this._poolEngine = w;
      this._planesBuf = null;
    }
    const sphereBytes = count * 16;
    const total = 96 + sphereBytes + count;
    const base = this._pool.ensure(total);
    const planesPtr = base, spheresPtr = base + 96, outPtr = spheresPtr + sphereBytes;
    if (this._planesBuf !== w.memory.buffer || this._viewBase !== base || this._viewCount !== count) {
      const buf = (this._planesBuf = w.memory.buffer);
      this._viewBase = base;
      this._viewCount = count;
      this._planesView = new Float32Array(buf, planesPtr, 24);
      this._spheresView = new Float32Array(buf, spheresPtr, count * 4);
      this._outView = new Uint8Array(buf, outPtr, count);
    }
    writePlanes(this._planesView, frustumOrPlanes);
    const dst = this._spheresView;
    if (spheres instanceof Float32Array) dst.set(spheres.length === count * 4 ? spheres : spheres.subarray(0, count * 4));
    else for (let i = 0; i < count * 4; i++) dst[i] = spheres[i];
    const visibleCount = typeof w.blood_cull_spheres === 'function'
      ? w.blood_cull_spheres(planesPtr, 24, spheresPtr, count * 4, outPtr, count)
      : w.rattle_cull_spheres(planesPtr, spheresPtr, count, outPtr);
    if (visibleCount < 0) throw new Error('WASM sphere culling failed');
    if (this._planesBuf !== w.memory.buffer) {
      const buf = (this._planesBuf = w.memory.buffer);
      this._planesView = new Float32Array(buf, planesPtr, 24);
      this._spheresView = new Float32Array(buf, spheresPtr, count * 4);
      this._outView = new Uint8Array(buf, outPtr, count);
    }
    mask.set(this._outView);
    return { visibleCount, mask: mask.subarray(0, count) };
  }
  dispose() {
    if (this.isDisposed) return;
    this.isDisposed = true;
    this._pool?.release();
    this._pool = null;
    this._poolEngine = null;
    this._planesBuf = null;
    this._resPool?.release();
    this._resPool = null;
    this._resEngine = null;
    this._resBuf = null;
    this._resSpheresJS = null;
    this._resCount = 0;
    this._resCap = 0;
  }
}

export function cullSpheresBatch(frustumOrPlanes, spheres, outMask, customEngine) {
  const culler = new RattleSphereCuller(customEngine);
  try { return culler.cull(frustumOrPlanes, spheres, outMask); }
  finally { culler.dispose(); }
}

function jsMulMat4Batch(units, locals, jobs, jobCount, out) {
  for (let i = 0; i < jobCount; i++) {
    const j = i * 3;
    const uo = jobs[j] * 16;
    const li = jobs[j + 1];
    const oo = jobs[j + 2] * 16;
    if (li === 0xffffffff) {
      for (let k = 0; k < 16; k++) out[oo + k] = units[uo + k];
      continue;
    }
    const lo = li * 16;
    const a11 = units[uo], a12 = units[uo + 4], a13 = units[uo + 8], a14 = units[uo + 12];
    const a21 = units[uo + 1], a22 = units[uo + 5], a23 = units[uo + 9], a24 = units[uo + 13];
    const a31 = units[uo + 2], a32 = units[uo + 6], a33 = units[uo + 10], a34 = units[uo + 14];
    const a41 = units[uo + 3], a42 = units[uo + 7], a43 = units[uo + 11], a44 = units[uo + 15];
    const b11 = locals[lo], b21 = locals[lo + 1], b31 = locals[lo + 2], b41 = locals[lo + 3];
    const b12 = locals[lo + 4], b22 = locals[lo + 5], b32 = locals[lo + 6], b42 = locals[lo + 7];
    const b13 = locals[lo + 8], b23 = locals[lo + 9], b33 = locals[lo + 10], b43 = locals[lo + 11];
    const b14 = locals[lo + 12], b24 = locals[lo + 13], b34 = locals[lo + 14], b44 = locals[lo + 15];
    out[oo]      = a11 * b11 + a12 * b21 + a13 * b31 + a14 * b41;
    out[oo + 1]  = a21 * b11 + a22 * b21 + a23 * b31 + a24 * b41;
    out[oo + 2]  = a31 * b11 + a32 * b21 + a33 * b31 + a34 * b41;
    out[oo + 3]  = a41 * b11 + a42 * b21 + a43 * b31 + a44 * b41;
    out[oo + 4]  = a11 * b12 + a12 * b22 + a13 * b32 + a14 * b42;
    out[oo + 5]  = a21 * b12 + a22 * b22 + a23 * b32 + a24 * b42;
    out[oo + 6]  = a31 * b12 + a32 * b22 + a33 * b32 + a34 * b42;
    out[oo + 7]  = a41 * b12 + a42 * b22 + a43 * b32 + a44 * b42;
    out[oo + 8]  = a11 * b13 + a12 * b23 + a13 * b33 + a14 * b43;
    out[oo + 9]  = a21 * b13 + a22 * b23 + a23 * b33 + a24 * b43;
    out[oo + 10] = a31 * b13 + a32 * b23 + a33 * b33 + a34 * b43;
    out[oo + 11] = a41 * b13 + a42 * b23 + a43 * b33 + a44 * b43;
    out[oo + 12] = a11 * b14 + a12 * b24 + a13 * b34 + a14 * b44;
    out[oo + 13] = a21 * b14 + a22 * b24 + a23 * b34 + a24 * b44;
    out[oo + 14] = a31 * b14 + a32 * b24 + a33 * b34 + a34 * b44;
    out[oo + 15] = a41 * b14 + a42 * b24 + a43 * b34 + a44 * b44;
  }
}

export class RattleMatrixBatch {
  constructor(customEngine) {
    this._custom = customEngine;
    this._w = null;
    this._unitsPool = null;
    this._localsPool = null;
    this._jobsPool = null;
    this._outPool = null;
    this._buf = null;
    this._unitsView = null;
    this._localsView = null;
    this._jobsView = null;
    this._outView = null;
    this._unitCap = 0;
    this._localCap = 0;
    this._jobCap = 0;
    this._outCap = 0;
    this.unitCount = 0;
    this.localCount = 0;
    this.jobCount = 0;
    this.isDisposed = false;
  }
  _syncEngine() {
    if (this.isDisposed) throw new Error('RattleMatrixBatch is disposed');
    this._syncBuffer();
    const w = resolveEngine(this._custom, 'rattle_mat4_mul_batch_simd', 'blood_mat4_mul_batch');
    if (w !== this._w) {
      // A switch can happen between enqueue and run, even after memory.grow.
      const prevUnits = this.unitCount ? this._unitsView.slice(0, this.unitCount * 16) : null;
      const prevLocals = this.localCount ? this._localsView.slice(0, this.localCount * 16) : null;
      const prevJobs = this.jobCount ? this._jobsView.slice(0, this.jobCount * 3) : null;
      this._releasePools();
      this._w = w;
      if (w) {
        this._unitsPool = new ScratchPool(w);
        this._localsPool = new ScratchPool(w);
        this._jobsPool = new ScratchPool(w);
        this._outPool = new ScratchPool(w);
      }
      if (prevLocals) {
        this._ensureLocals(this.localCount);
        this._localsView.set(prevLocals);
      }
      if (prevUnits) {
        this._ensureUnits(this.unitCount);
        this._unitsView.set(prevUnits);
      }
      if (prevJobs) {
        this._ensureJobs(this.jobCount);
        this._jobsView.set(prevJobs);
      }
    }
    return w;
  }
  _syncBuffer() {
    const w = this._w;
    if (w && this._buf !== w.memory.buffer) this._refreshViews(w);
  }
  _refreshViews(w) {
    const buf = (this._buf = w.memory.buffer);
    this._unitsView = this._unitCap ? new Float32Array(buf, this._unitsPool.ptr, this._unitCap * 16) : null;
    this._localsView = this._localCap ? new Float32Array(buf, this._localsPool.ptr, this._localCap * 16) : null;
    this._jobsView = this._jobCap ? new Uint32Array(buf, this._jobsPool.ptr, this._jobCap * 3) : null;
    this._outView = this._outCap ? new Float32Array(buf, this._outPool.ptr, this._outCap * 16) : null;
  }
  _ensureUnits(need) {
    if (need <= this._unitCap && this._unitsView) return;
    const cap = Math.max(need, this._unitCap ? this._unitCap * 2 : 512);
    const w = this._w;
    if (!w) {
      const next = new Float32Array(cap * 16);
      if (this._unitsView && this.unitCount) next.set(this._unitsView.subarray(0, this.unitCount * 16));
      this._unitsView = next; this._unitCap = cap;
      return;
    }
    const saved = this.unitCount > 0 && this._unitsPool.ptr
      ? new Float32Array(w.memory.buffer, this._unitsPool.ptr, this.unitCount * 16).slice() : null;
    const ptr = this._unitsPool.ensure(cap * 64);
    this._unitCap = cap;
    this._refreshViews(w);
    if (saved) new Float32Array(w.memory.buffer, ptr, saved.length).set(saved);
  }
  _ensureLocals(need) {
    if (need <= this._localCap && this._localsView) return;
    const cap = Math.max(need, this._localCap ? this._localCap * 2 : 1024);
    const w = this._w;
    if (!w) {
      const next = new Float32Array(cap * 16);
      if (this._localsView && this.localCount) next.set(this._localsView.subarray(0, this.localCount * 16));
      this._localsView = next; this._localCap = cap;
      return;
    }
    const saved = this.localCount > 0 && this._localsPool.ptr
      ? new Float32Array(w.memory.buffer, this._localsPool.ptr, this.localCount * 16).slice() : null;
    const ptr = this._localsPool.ensure(cap * 64);
    this._localCap = cap;
    this._refreshViews(w);
    if (saved) new Float32Array(w.memory.buffer, ptr, saved.length).set(saved);
  }
  _ensureJobs(need) {
    if (need <= this._jobCap && this._jobsView) return;
    const cap = Math.max(need, this._jobCap ? this._jobCap * 2 : 2048);
    const w = this._w;
    if (!w) {
      const next = new Uint32Array(cap * 3);
      if (this._jobsView && this.jobCount) next.set(this._jobsView.subarray(0, this.jobCount * 3));
      this._jobsView = next; this._jobCap = cap;
      return;
    }
    const saved = this.jobCount > 0 && this._jobsPool.ptr
      ? new Uint32Array(w.memory.buffer, this._jobsPool.ptr, this.jobCount * 3).slice() : null;
    const ptr = this._jobsPool.ensure(cap * 12);
    this._jobCap = cap;
    this._refreshViews(w);
    if (saved) new Uint32Array(w.memory.buffer, ptr, saved.length).set(saved);
  }
  _ensureOut(need) {
    if (need <= this._outCap && this._outView) return;
    const cap = Math.max(need, this._outCap ? this._outCap * 2 : 2048);
    const w = this._w;
    if (!w) {
      this._outView = new Float32Array(cap * 16); this._outCap = cap;
      return;
    }
    this._outPool.ensure(cap * 64);
    this._outCap = cap;
    this._refreshViews(w);
  }
  slot() {
    this._syncEngine();
    this._ensureLocals(this.localCount + 1);
    return this.localCount++;
  }
  setLocal(slot, elements) {
    this._syncEngine();
    const idx = slot | 0;
    if (idx < 0) throw new RangeError('Negative local slot');
    this._ensureLocals(idx + 1);
    if (idx >= this.localCount) this.localCount = idx + 1;
    const dst = this._localsView, o = idx * 16;
    dst[o] = elements[0]; dst[o + 1] = elements[1]; dst[o + 2] = elements[2]; dst[o + 3] = elements[3];
    dst[o + 4] = elements[4]; dst[o + 5] = elements[5]; dst[o + 6] = elements[6]; dst[o + 7] = elements[7];
    dst[o + 8] = elements[8]; dst[o + 9] = elements[9]; dst[o + 10] = elements[10]; dst[o + 11] = elements[11];
    dst[o + 12] = elements[12]; dst[o + 13] = elements[13]; dst[o + 14] = elements[14]; dst[o + 15] = elements[15];
  }
  begin() {
    this.unitCount = 0;
    this.jobCount = 0;
    this._syncEngine();
  }
  addUnit(elements) {
    this._syncBuffer();
    this._ensureUnits(this.unitCount + 1);
    const id = this.unitCount++;
    const dst = this._unitsView, o = id * 16;
    dst[o] = elements[0]; dst[o + 1] = elements[1]; dst[o + 2] = elements[2]; dst[o + 3] = elements[3];
    dst[o + 4] = elements[4]; dst[o + 5] = elements[5]; dst[o + 6] = elements[6]; dst[o + 7] = elements[7];
    dst[o + 8] = elements[8]; dst[o + 9] = elements[9]; dst[o + 10] = elements[10]; dst[o + 11] = elements[11];
    dst[o + 12] = elements[12]; dst[o + 13] = elements[13]; dst[o + 14] = elements[14]; dst[o + 15] = elements[15];
    return id;
  }
  add(unitIdx, localSlot, outIdx) {
    this._syncBuffer();
    this._ensureJobs(this.jobCount + 1);
    const id = this.jobCount++;
    const dst = this._jobsView, q = id * 3;
    dst[q] = unitIdx >>> 0;
    dst[q + 1] = localSlot < 0 ? 0xffffffff : localSlot >>> 0;
    dst[q + 2] = outIdx >>> 0;
  }
  run(outCount = this.jobCount) {
    const w = this._syncEngine();
    const jobs = this.jobCount;
    if (!jobs) return EMPTY_F32;
    const totalOut = Math.max(outCount | 0, 1);
    this._ensureOut(totalOut);
    if (!w) {
      jsMulMat4Batch(this._unitsView, this._localsView, this._jobsView, jobs, this._outView);
      return this._outView.subarray(0, totalOut * 16);
    }
    const ok = typeof w.blood_mat4_mul_batch === 'function'
      ? w.blood_mat4_mul_batch(
        this._unitsPool.ptr,
        this.unitCount * 16,
        this.localCount ? this._localsPool.ptr : 0,
        this.localCount * 16,
        this._jobsPool.ptr,
        jobs * 3,
        this._outPool.ptr,
        totalOut * 16,
      )
      : w.rattle_mat4_mul_batch_simd(
        this._unitsPool.ptr,
        this.unitCount,
        this.localCount ? this._localsPool.ptr : 0,
        this.localCount,
        this._jobsPool.ptr,
        jobs,
        this._outPool.ptr,
        totalOut,
      );
    if (ok !== jobs) throw new Error('WASM SIMD matrix batch multiply failed');
    if (this._buf !== w.memory.buffer) this._refreshViews(w);
    return this._outView.subarray(0, totalOut * 16);
  }
  _releasePools() {
    this._unitsPool?.release(); this._unitsPool = null;
    this._localsPool?.release(); this._localsPool = null;
    this._jobsPool?.release(); this._jobsPool = null;
    this._outPool?.release(); this._outPool = null;
    this._buf = null;
    this._unitsView = this._localsView = this._jobsView = this._outView = null;
    this._unitCap = this._localCap = this._jobCap = this._outCap = 0;
  }
  dispose() {
    if (this.isDisposed) return;
    this.isDisposed = true;
    this._releasePools();
    this._w = null;
    this.unitCount = this.localCount = this.jobCount = 0;
  }
}

const IDENTITY_16 = Float32Array.of(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1);

function isIdentityMat16(e) {
  return e[0] === 1 && e[5] === 1 && e[10] === 1 && e[15] === 1 &&
    e[1] === 0 && e[2] === 0 && e[3] === 0 && e[4] === 0 &&
    e[6] === 0 && e[7] === 0 && e[8] === 0 && e[9] === 0 &&
    e[11] === 0 && e[12] === 0 && e[13] === 0 && e[14] === 0;
}

function copyMat16At(dst, d, src, s) {
  dst[d] = src[s]; dst[d + 1] = src[s + 1]; dst[d + 2] = src[s + 2]; dst[d + 3] = src[s + 3];
  dst[d + 4] = src[s + 4]; dst[d + 5] = src[s + 5]; dst[d + 6] = src[s + 6]; dst[d + 7] = src[s + 7];
  dst[d + 8] = src[s + 8]; dst[d + 9] = src[s + 9]; dst[d + 10] = src[s + 10]; dst[d + 11] = src[s + 11];
  dst[d + 12] = src[s + 12]; dst[d + 13] = src[s + 13]; dst[d + 14] = src[s + 14]; dst[d + 15] = src[s + 15];
}

function mulMat16At(out, o, a, ai, b, bi) {
  const a11 = a[ai], a12 = a[ai + 4], a13 = a[ai + 8], a14 = a[ai + 12];
  const a21 = a[ai + 1], a22 = a[ai + 5], a23 = a[ai + 9], a24 = a[ai + 13];
  const a31 = a[ai + 2], a32 = a[ai + 6], a33 = a[ai + 10], a34 = a[ai + 14];
  const b11 = b[bi], b21 = b[bi + 1], b31 = b[bi + 2];
  const b12 = b[bi + 4], b22 = b[bi + 5], b32 = b[bi + 6];
  const b13 = b[bi + 8], b23 = b[bi + 9], b33 = b[bi + 10];
  const b14 = b[bi + 12], b24 = b[bi + 13], b34 = b[bi + 14];
  if (a[ai + 15] === 1 && b[bi + 15] === 1 && a[ai + 3] === 0 && a[ai + 7] === 0 && a[ai + 11] === 0 &&
      b[bi + 3] === 0 && b[bi + 7] === 0 && b[bi + 11] === 0) {
    out[o]      = a11 * b11 + a12 * b21 + a13 * b31;
    out[o + 1]  = a21 * b11 + a22 * b21 + a23 * b31;
    out[o + 2]  = a31 * b11 + a32 * b21 + a33 * b31;
    out[o + 3]  = 0;
    out[o + 4]  = a11 * b12 + a12 * b22 + a13 * b32;
    out[o + 5]  = a21 * b12 + a22 * b22 + a23 * b32;
    out[o + 6]  = a31 * b12 + a32 * b22 + a33 * b32;
    out[o + 7]  = 0;
    out[o + 8]  = a11 * b13 + a12 * b23 + a13 * b33;
    out[o + 9]  = a21 * b13 + a22 * b23 + a23 * b33;
    out[o + 10] = a31 * b13 + a32 * b23 + a33 * b33;
    out[o + 11] = 0;
    out[o + 12] = a11 * b14 + a12 * b24 + a13 * b34 + a14;
    out[o + 13] = a21 * b14 + a22 * b24 + a23 * b34 + a24;
    out[o + 14] = a31 * b14 + a32 * b24 + a33 * b34 + a34;
    out[o + 15] = 1;
    return;
  }
  const a41 = a[ai + 3], a42 = a[ai + 7], a43 = a[ai + 11], a44 = a[ai + 15];
  const b41 = b[bi + 3], b42 = b[bi + 7], b43 = b[bi + 11], b44 = b[bi + 15];
  out[o]      = a11 * b11 + a12 * b21 + a13 * b31 + a14 * b41;
  out[o + 1]  = a21 * b11 + a22 * b21 + a23 * b31 + a24 * b41;
  out[o + 2]  = a31 * b11 + a32 * b21 + a33 * b31 + a34 * b41;
  out[o + 3]  = a41 * b11 + a42 * b21 + a43 * b31 + a44 * b41;
  out[o + 4]  = a11 * b12 + a12 * b22 + a13 * b32 + a14 * b42;
  out[o + 5]  = a21 * b12 + a22 * b22 + a23 * b32 + a24 * b42;
  out[o + 6]  = a31 * b12 + a32 * b22 + a33 * b32 + a34 * b42;
  out[o + 7]  = a41 * b12 + a42 * b22 + a43 * b32 + a44 * b42;
  out[o + 8]  = a11 * b13 + a12 * b23 + a13 * b33 + a14 * b43;
  out[o + 9]  = a21 * b13 + a22 * b23 + a23 * b33 + a24 * b43;
  out[o + 10] = a31 * b13 + a32 * b23 + a33 * b33 + a34 * b43;
  out[o + 11] = a41 * b13 + a42 * b23 + a43 * b33 + a44 * b43;
  out[o + 12] = a11 * b14 + a12 * b24 + a13 * b34 + a14 * b44;
  out[o + 13] = a21 * b14 + a22 * b24 + a23 * b34 + a24 * b44;
  out[o + 14] = a31 * b14 + a32 * b24 + a33 * b34 + a34 * b44;
  out[o + 15] = a41 * b14 + a42 * b24 + a43 * b34 + a44 * b44;
}

const jsSkinTmp0 = new Float32Array(16), jsSkinTmp1 = new Float32Array(16);

function runSkinKernel(w, world, inv, bones, map, count, bind, out) {
  if (!map && !bind && typeof w.blood_skin_eval_contig === 'function') {
    return w.blood_skin_eval_contig(world, bones * 16, inv, bones * 16, count, out, count * 16);
  }
  if (typeof w.blood_skin_eval_batch === 'function') {
    return w.blood_skin_eval_batch(world, bones * 16, inv, bones * 16, bones,
      map, map ? count : 0, count, bind, bind ? 32 : 0, out, count * 16);
  }
  return w.rattle_skin_eval_batch(world, inv, bones, map, count, bind, out);
}

export class RattleSkinEvaluator {
  constructor(customEngine) {
    this._custom = customEngine;
    this._w = null;
    this._pool = null;
    this._buf = null;
    this._cap = 0;
    this._worldPtr = 0;
    this._invPtr = 0;
    this._bindPtr = 0;
    this._outPtr = 0;
    this._worldView = null;
    this._invView = null;
    this._bindView = null;
    this._outView = null;
    this._jsWorld = null;
    this._jsInv = null;
    this._invSrc = null;
    this._invMap = null;
    this._invCount = 0;
    this._invEngine = undefined;
    this.isDisposed = false;
  }
  _ensure(cap) {
    const w = resolveEngine(this._custom, 'rattle_skin_eval_batch', 'blood_skin_eval_batch');
    if (!w) {
      if (this._w) {
        this._pool?.release();
        this._pool = null;
        this._w = null;
        this._buf = null;
        this._cap = 0;
        this._invSrc = null;
      }
      if (!this._jsWorld || this._cap < cap) {
        const nextCap = Math.max(cap, this._cap ? this._cap * 2 : 32);
        this._jsWorld = new Float32Array(nextCap * 16);
        this._jsInv = new Float32Array(nextCap * 16);
        this._cap = nextCap;
        this._invSrc = null;
      }
      return null;
    }
    if (this._w !== w) {
      this._pool?.release();
      this._pool = new ScratchPool(w);
      this._w = w;
      this._buf = null;
      this._cap = 0;
      this._invSrc = null;
    }
    if (cap > this._cap) {
      const nextCap = Math.max(cap, this._cap ? this._cap * 2 : 32);
      const matBytes = nextCap * 64;
      const base = this._pool.ensure(matBytes * 3 + 128);
      this._worldPtr = base;
      this._invPtr = base + matBytes;
      this._bindPtr = base + matBytes * 2;
      this._outPtr = this._bindPtr + 128;
      this._cap = nextCap;
      this._buf = null;
      this._invSrc = null;
    }
    if (this._buf !== w.memory.buffer) {
      const buf = (this._buf = w.memory.buffer);
      this._worldView = new Float32Array(buf, this._worldPtr, this._cap * 16);
      this._invView = new Float32Array(buf, this._invPtr, this._cap * 16);
      this._bindView = new Float32Array(buf, this._bindPtr, 32);
      this._outView = new Float32Array(buf, this._outPtr, this._cap * 16);
    }
    return w;
  }
  invalidateCache() {
    this._invSrc = null;
    this._invMap = null;
    this._invCount = 0;
  }
  eval(worldMatrices, inverseBindMatrices, {
    boneMap = null, bindMatrix = null, bindMatrixInverse = null, out = null, staticInverseBind = false,
  } = {}) {
    if (this.isDisposed) throw new Error('RattleSkinEvaluator is disposed');
    const worldFlat = ArrayBuffer.isView(worldMatrices) || typeof worldMatrices[0] === 'number';
    const invFlat = ArrayBuffer.isView(inverseBindMatrices) || typeof inverseBindMatrices[0] === 'number';
    const boneCount = worldFlat ? Math.floor(worldMatrices.length / 16) : worldMatrices.length;
    const invCount = invFlat ? Math.floor(inverseBindMatrices.length / 16) : inverseBindMatrices.length;
    if (!boneCount || invCount < boneCount) {
      throw new RangeError('Expected matching non-empty world and inverse-bind matrices');
    }
    const paletteCount = boneMap ? boneMap.length : boneCount;
    if (!paletteCount) return out ? out.subarray(0, 0) : EMPTY_F32;
    const result = out && out.length >= paletteCount * 16 ? out : new Float32Array(paletteCount * 16);
    const bi = bindMatrixInverse ? (bindMatrixInverse.elements ?? bindMatrixInverse) : IDENTITY_16;
    const b = bindMatrix ? (bindMatrix.elements ?? bindMatrix) : IDENTITY_16;
    const hasBind = !!(bindMatrix || bindMatrixInverse) && (!isIdentityMat16(bi) || !isIdentityMat16(b));
    // For small JS object-array palettes (<= 32 bones), use Blood SIMD128 when active (which beats
    // JS even at 24 bones), or fall back to direct single-pass affine JS when only legacy Rust
    // `rattle_skin_eval_batch` is attached (avoiding Rust's double byte-copy validation overhead).
    const hasBloodSkin = this._custom === undefined && typeof attachedBlood?.blood_skin_eval_batch === 'function';
    const preferDirectJs = this._custom === undefined && !hasBloodSkin && !worldFlat && paletteCount <= 32;
    const w = preferDirectJs ? null : this._ensure(paletteCount);
    if (preferDirectJs) {
      if (!this._jsInv || this._jsInv.length < paletteCount * 16) {
        this._jsInv = new Float32Array(Math.max(paletteCount, 32) * 16);
        this._invSrc = null;
      }
      const invDst = this._jsInv;
      const needInv = !staticInverseBind || this._invSrc !== inverseBindMatrices ||
        this._invMap !== boneMap || this._invCount !== paletteCount || this._invEngine !== null;
      if (needInv) {
        for (let slot = 0; slot < paletteCount; slot++) {
          const idx = boneMap ? boneMap[slot] : slot;
          if (!Number.isInteger(idx) || idx < 0 || idx >= boneCount) throw new RangeError(`Missing bone ${idx}`);
          const d = slot * 16;
          if (invFlat) {
            copyMat16At(invDst, d, inverseBindMatrices, idx * 16);
          } else {
            const item = inverseBindMatrices[idx];
            const src = (item?.matrixWorld ?? item)?.elements ?? item;
            if (!src || src.length < 16) throw new RangeError(`Incomplete matrix at index ${idx}`);
            copyMat16At(invDst, d, src, 0);
          }
        }
        this._invSrc = staticInverseBind ? inverseBindMatrices : null;
        this._invMap = staticInverseBind ? boneMap : null;
        this._invCount = staticInverseBind ? paletteCount : 0;
        this._invEngine = null;
      }
      for (let slot = 0; slot < paletteCount; slot++) {
        const idx = boneMap ? boneMap[slot] : slot;
        const item = worldMatrices[idx];
        const src = (item?.matrixWorld ?? item)?.elements ?? item;
        if (!src || src.length < 16) throw new RangeError(`Incomplete matrix at index ${idx}`);
        const o = slot * 16;
        if (hasBind) {
          mulMat16At(jsSkinTmp0, 0, bi, 0, src, 0);
          mulMat16At(jsSkinTmp1, 0, jsSkinTmp0, 0, invDst, o);
          mulMat16At(result, o, jsSkinTmp1, 0, b, 0);
        } else {
          mulMat16At(result, o, src, 0, invDst, o);
        }
      }
      return result;
    }
    const worldDst = w ? this._worldView : this._jsWorld;
    const invDst = w ? this._invView : this._jsInv;
    const needInv = !staticInverseBind || this._invSrc !== inverseBindMatrices ||
      this._invMap !== boneMap || this._invCount !== paletteCount || this._invEngine !== w;

    for (let slot = 0; slot < paletteCount; slot++) {
      const idx = boneMap ? boneMap[slot] : slot;
      if (!Number.isInteger(idx) || idx < 0 || idx >= boneCount) throw new RangeError(`Missing bone ${idx}`);
      const d = slot * 16;
      if (worldFlat) {
        copyMat16At(worldDst, d, worldMatrices, idx * 16);
      } else {
        const item = worldMatrices[idx];
        const src = (item?.matrixWorld ?? item)?.elements ?? item;
        if (!src || src.length < 16) throw new RangeError(`Incomplete matrix at index ${idx}`);
        copyMat16At(worldDst, d, src, 0);
      }
      if (needInv) {
        if (invFlat) {
          copyMat16At(invDst, d, inverseBindMatrices, idx * 16);
        } else {
          const item = inverseBindMatrices[idx];
          const src = (item?.matrixWorld ?? item)?.elements ?? item;
          if (!src || src.length < 16) throw new RangeError(`Incomplete matrix at index ${idx}`);
          copyMat16At(invDst, d, src, 0);
        }
      }
    }
    if (needInv) {
      this._invSrc = staticInverseBind ? inverseBindMatrices : null;
      this._invMap = staticInverseBind ? boneMap : null;
      this._invCount = staticInverseBind ? paletteCount : 0;
      this._invEngine = w;
    }
    if (w) {
      let bindPtr = 0;
      if (hasBind) {
        bindPtr = this._bindPtr;
        copyMat16At(this._bindView, 0, bi, 0);
        copyMat16At(this._bindView, 16, b, 0);
      }
      // Both slabs are already in palette order, even for a non-identity source map.
      const count = runSkinKernel(w, this._worldPtr, this._invPtr, paletteCount,
        0, paletteCount, bindPtr, this._outPtr) >>> 0;
      if (count !== paletteCount) throw new RangeError('Batch skinning evaluation failed');
      if (this._buf !== w.memory.buffer) {
        const buf = (this._buf = w.memory.buffer);
        this._worldView = new Float32Array(buf, this._worldPtr, this._cap * 16);
        this._invView = new Float32Array(buf, this._invPtr, this._cap * 16);
        this._bindView = new Float32Array(buf, this._bindPtr, 32);
        this._outView = new Float32Array(buf, this._outPtr, this._cap * 16);
      }
      result.set(this._outView.subarray(0, paletteCount * 16), 0);
      return result;
    }
    for (let slot = 0; slot < paletteCount; slot++) {
      const o = slot * 16;
      if (hasBind) {
        mulMat16At(jsSkinTmp0, 0, bi, 0, worldDst, o);
        mulMat16At(jsSkinTmp1, 0, jsSkinTmp0, 0, invDst, o);
        mulMat16At(result, o, jsSkinTmp1, 0, b, 0);
      } else {
        mulMat16At(result, o, worldDst, o, invDst, o);
      }
    }
    return result;
  }
  dispose() {
    if (this.isDisposed) return;
    this.isDisposed = true;
    this._pool?.release();
    this._pool = null;
    this._w = null;
    this._buf = null;
    this._worldView = this._invView = this._bindView = this._outView = null;
    this._jsWorld = this._jsInv = null;
    this._cap = 0;
    this.invalidateCache();
  }
}

export class RattleRig {
  constructor(parents, { localMatrices, inverseBindMatrices, engine: customEngine } = {}) {
    const boneCount = parents?.length ?? 0;
    if (!boneCount) throw new RangeError('Expected at least one bone');
    const localFlat = localMatrices ? flattenMatrices(localMatrices) : null;
    const invFlat = inverseBindMatrices ? flattenMatrices(inverseBindMatrices) : null;
    if (localFlat && localFlat.length < boneCount * 16) throw new RangeError('Incomplete localMatrices');
    if (invFlat && invFlat.length < boneCount * 16) throw new RangeError('Incomplete inverseBindMatrices');

    const wantBlood = customEngine === undefined
      ? !!(attachedBlood?.blood_rig_update && attachedBlood?.blood_trs_to_mat4_batch && attachedBlood?.blood_rig_pack_palette)
      : !!(customEngine?.blood_rig_update && customEngine?.blood_trs_to_mat4_batch && customEngine?.blood_rig_pack_palette);
    if (wantBlood) {
      const bw = customEngine ?? attachedBlood;
      const pBytes = (boneCount * 4 + 15) & ~15;
      const mBytes = boneCount * 64;
      const off = {
        parents: 0,
        locals: pBytes,
        inv: pBytes + mBytes,
        world: pBytes + mBytes * 2,
        skin: pBytes + mBytes * 3,
        pal: pBytes + mBytes * 4,
      };
      const total = pBytes + mBytes * 5;
      const ptr = bw.blood_alloc(total, 16) >>> 0;
      if (!ptr) throw new Error(`Cannot allocate ${total} Blood Rig bytes`);
      const buf = bw.memory.buffer;
      const pView = new Int32Array(buf, ptr + off.parents, boneCount);
      for (let i = 0; i < boneCount; i++) pView[i] = parents[i] | 0;
      const locView = new Float32Array(buf, ptr + off.locals, boneCount * 16);
      const invView = new Float32Array(buf, ptr + off.inv, boneCount * 16);
      if (localFlat) locView.set(localFlat.subarray(0, boneCount * 16));
      else for (let i = 0; i < boneCount; i++) locView.set(IDENTITY_16, i * 16);
      if (invFlat) invView.set(invFlat.subarray(0, boneCount * 16));
      else for (let i = 0; i < boneCount; i++) invView.set(IDENTITY_16, i * 16);
      this._w = bw;
      this._isBlood = true;
      this._slab = { ptr, bytes: total, off };
      this._palLen = boneCount * 16;
      this.handle = 1;
      this.boneCount = boneCount;
      this.isDisposed = false;
      this._scratch = new ScratchPool(bw);
      this._rowScratch = null;
      try {
        // The first evaluation uses identity binds to obtain rest-world matrices
        // in the same hierarchy order and precision as all subsequent poses.
        this.update();
        if (!invFlat && localFlat) {
          const rest = this.worldMatricesView(), inverse = new Matrix4();
          const binds = new Float32Array(bw.memory.buffer, ptr + off.inv, boneCount * 16);
          for (let i = 0; i < boneCount * 16; i += 16) {
            inverse.fromArray(rest, i);
            // Rattle's singular-matrix fallback is identity.
            if (inverse.determinant() !== 0) inverse.invert().toArray(binds, i);
          }
          this.update();
        }
      } catch (error) {
        this.dispose();
        throw error;
      }
      return;
    }

    const w = requireEngine(customEngine, 'rattle_rig_create');
    const parentBytes = boneCount * 4;
    const matBytes = boneCount * 64;
    const total = parentBytes + (localFlat ? matBytes : 0) + (invFlat ? matBytes : 0);
    const ptr = w.rattle_alloc(total);
    if (!ptr) throw new Error(`Cannot allocate ${total} WASM bytes`);
    let handle = 0;
    try {
      let offset = ptr;
      const pView = new Int32Array(w.memory.buffer, offset, boneCount);
      for (let i = 0; i < boneCount; i++) pView[i] = parents[i] | 0;
      offset += parentBytes;
      let localsPtr = 0;
      if (localFlat) {
        localsPtr = offset;
        new Float32Array(w.memory.buffer, localsPtr, boneCount * 16).set(localFlat.subarray(0, boneCount * 16));
        offset += matBytes;
      }
      let invPtr = 0;
      if (invFlat) {
        invPtr = offset;
        new Float32Array(w.memory.buffer, invPtr, boneCount * 16).set(invFlat.subarray(0, boneCount * 16));
      }
      handle = w.rattle_rig_create(ptr, localsPtr, invPtr, boneCount);
    } finally {
      w.rattle_free(ptr, total);
    }
    if (!handle) throw new Error('Failed to create RattleRig');
    this._w = w;
    this._isBlood = false;
    this.handle = handle;
    this.boneCount = boneCount;
    this.isDisposed = false;
    this._scratch = new ScratchPool(w);
    this._rowScratch = null;
  }
  _live() {
    if (this.isDisposed || !this.handle) throw new Error('RattleRig is disposed');
    return this._w;
  }
  setLocals(matrices, startBone = 0, count) {
    const w = this._live();
    const flat = ArrayBuffer.isView(matrices) ? matrices : flattenMatrices(matrices);
    const n = count ?? Math.floor(flat.length / 16);
    if (!n) return this;
    if (this._isBlood) {
      const sb = startBone >>> 0;
      if (sb + n > this.boneCount) throw new Error('Failed to update rig local matrices');
      const dst = new Float32Array(w.memory.buffer, this._slab.ptr + this._slab.off.locals + sb * 64, n * 16);
      if (flat instanceof Float32Array) dst.set(flat.length === n * 16 ? flat : flat.subarray(0, n * 16));
      else for (let i = 0; i < n * 16; i++) dst[i] = flat[i];
      return this;
    }
    const ptr = this._scratch.ensure(n * 64);
    const dst = new Float32Array(w.memory.buffer, ptr, n * 16);
    if (flat instanceof Float32Array) dst.set(flat.length === n * 16 ? flat : flat.subarray(0, n * 16));
    else for (let i = 0; i < n * 16; i++) dst[i] = flat[i];
    if (!w.rattle_rig_set_locals(this.handle, ptr, startBone >>> 0, n >>> 0)) {
      throw new Error('Failed to update rig local matrices');
    }
    return this;
  }
  setTRS(trs, startBone = 0, count) {
    const w = this._live();
    const n = count ?? Math.floor(trs.length / 10);
    if (!n) return this;
    const ptr = this._scratch.ensure(n * 40);
    const dst = new Float32Array(w.memory.buffer, ptr, n * 10);
    if (trs instanceof Float32Array) dst.set(trs.length === n * 10 ? trs : trs.subarray(0, n * 10));
    else for (let i = 0; i < n * 10; i++) dst[i] = trs[i];
    if (this._isBlood) {
      const sb = startBone >>> 0;
      if (sb + n > this.boneCount) throw new Error('Failed to update rig TRS poses');
      const rc = w.blood_trs_to_mat4_batch(ptr, n * 10, n, this._slab.ptr + this._slab.off.locals + sb * 64, n * 16);
      if (rc !== n) throw new Error('Failed to update rig TRS poses');
      return this;
    }
    if (!w.rattle_rig_set_trs(this.handle, ptr, startBone >>> 0, n >>> 0)) {
      throw new Error('Failed to update rig TRS poses');
    }
    return this;
  }
  update() {
    const w = this._live();
    if (this._isBlood) {
      const bc = this.boneCount, base = this._slab.ptr, off = this._slab.off;
      const rc = w.blood_rig_update(
        base + off.parents, bc,
        base + off.locals, bc * 16,
        base + off.inv, bc * 16,
        bc,
        base + off.world, bc * 16,
        base + off.skin, bc * 16
      );
      if (rc <= 0) throw new Error('Failed to update RattleRig');
      new Float32Array(w.memory.buffer, base + off.pal, bc * 16).set(
        new Float32Array(w.memory.buffer, base + off.skin, bc * 16)
      );
      this._palLen = bc * 16;
      return bc;
    }
    const count = w.rattle_rig_update(this.handle);
    if (!count) throw new Error('Failed to update RattleRig');
    return count;
  }
  worldMatricesView() {
    const w = this._live();
    if (this._isBlood) return new Float32Array(w.memory.buffer, this._slab.ptr + this._slab.off.world, this.boneCount * 16);
    const len = w.rattle_rig_world_len(this.handle);
    return len ? new Float32Array(w.memory.buffer, w.rattle_rig_world_ptr(this.handle), len) : EMPTY_F32;
  }
  paletteView() {
    const w = this._live();
    if (this._isBlood) return this._palLen ? new Float32Array(w.memory.buffer, this._slab.ptr + this._slab.off.pal, this._palLen) : EMPTY_F32;
    const len = w.rattle_rig_palette_len(this.handle);
    return len ? new Float32Array(w.memory.buffer, w.rattle_rig_palette_ptr(this.handle), len) : EMPTY_F32;
  }
  packPalette(boneMap, out) {
    const w = this._live(), len = boneMap.length;
    if (!len) return out ? out.subarray(0, 0) : EMPTY_F32;
    const mapBytes = len * 4;
    if (this._isBlood) {
      const bc = this.boneCount, base = this._slab.ptr, off = this._slab.off;
      if (!out) {
        if (len > bc) throw new RangeError('Invalid boneMap for RattleRig');
        const mapPtr = this._scratch.ensure(mapBytes);
        const view = new Uint32Array(w.memory.buffer, mapPtr, len);
        for (let i = 0; i < len; i++) view[i] = boneMap[i] >>> 0;
        if (w.blood_rig_pack_palette(base + off.skin, bc * 16, bc, mapPtr, len, len, base + off.pal, len * 16) !== len) {
          throw new RangeError('Invalid boneMap for RattleRig');
        }
        this._palLen = len * 16;
        return this.paletteView();
      }
      if (out.length < len * 16) throw new RangeError('Output palette buffer is too small');
      const outBytes = len * 64;
      const sBase = this._scratch.ensure(mapBytes + outBytes);
      const mapPtr = sBase, outPtr = sBase + mapBytes;
      const view = new Uint32Array(w.memory.buffer, mapPtr, len);
      for (let i = 0; i < len; i++) view[i] = boneMap[i] >>> 0;
      if (w.blood_rig_pack_palette(base + off.skin, bc * 16, bc, mapPtr, len, len, outPtr, len * 16) !== len) {
        throw new RangeError('Invalid boneMap for RattleRig');
      }
      out.set(new Float32Array(w.memory.buffer, outPtr, len * 16));
      return out;
    }
    if (!out) {
      const mapPtr = this._scratch.ensure(mapBytes);
      const view = new Uint32Array(w.memory.buffer, mapPtr, len);
      for (let i = 0; i < len; i++) view[i] = boneMap[i] >>> 0;
      if (w.rattle_rig_pack_palette(this.handle, mapPtr, len, 0) !== len) {
        throw new RangeError('Invalid boneMap for RattleRig');
      }
      return this.paletteView();
    }
    if (out.length < len * 16) throw new RangeError('Output palette buffer is too small');
    const outBytes = len * 64;
    const base = this._scratch.ensure(mapBytes + outBytes);
    const mapPtr = base, outPtr = base + mapBytes;
    const view = new Uint32Array(w.memory.buffer, mapPtr, len);
    for (let i = 0; i < len; i++) view[i] = boneMap[i] >>> 0;
    if (w.rattle_rig_pack_palette(this.handle, mapPtr, len, outPtr) !== len) {
      throw new RangeError('Invalid boneMap for RattleRig');
    }
    out.set(new Float32Array(w.memory.buffer, outPtr, len * 16));
    return out;
  }
  writeAtlasRow(atlas, instanceIndex, boneMap) {
    const row = this._rowScratch ??= new Float32Array(24 * 16);
    const count = boneMap ? boneMap.length : Math.min(24, this.boneCount);
    if (count > 24) throw new RangeError('Atlas rows support at most 24 bones');
    const view = boneMap ? this.packPalette(boneMap) : this.paletteView();
    row.set(view.subarray(0, count * 16), 0);
    for (let i = count; i < 24; i++) row.set(IDENTITY_16, i * 16);
    atlas.updateRow(instanceIndex, row);
    return this;
  }
  dispose() {
    if (this.isDisposed) return;
    this.isDisposed = true;
    this._scratch.release();
    if (this._isBlood) {
      if (this._slab?.ptr) {
        this._w.blood_free(this._slab.ptr, this._slab.bytes);
        this._slab = null;
      }
      this.handle = 0;
      return;
    }
    if (this.handle) {
      this._w.rattle_rig_destroy(this.handle);
      this.handle = 0;
    }
  }
}

const jsSkinA = new Matrix4(), jsSkinB = new Matrix4(), jsSkinBind = new Matrix4(), jsSkinBindInv = new Matrix4();

export function evalSkinBatch(worldMatrices, inverseBindMatrices, {
  boneMap = null, bindMatrix = null, bindMatrixInverse = null, out = null, engine: customEngine
} = {}) {
  const worldFlat = flattenMatrices(worldMatrices);
  const invFlat = flattenMatrices(inverseBindMatrices);
  const boneCount = Math.floor(worldFlat.length / 16);
  if (!boneCount || Math.floor(invFlat.length / 16) < boneCount) {
    throw new RangeError('Expected matching non-empty world and inverse-bind matrices');
  }
  const paletteCount = boneMap ? boneMap.length : boneCount;
  if (!paletteCount) return out ? out.subarray(0, 0) : EMPTY_F32;
  const result = out && out.length >= paletteCount * 16 ? out : new Float32Array(paletteCount * 16);
  const bi = bindMatrixInverse ? (bindMatrixInverse.elements ?? bindMatrixInverse) : IDENTITY_16;
  const b = bindMatrix ? (bindMatrix.elements ?? bindMatrix) : IDENTITY_16;
  const hasBind = !!(bindMatrix || bindMatrixInverse) && (!isIdentityMat16(bi) || !isIdentityMat16(b));
  const w = resolveEngine(customEngine, 'rattle_skin_eval_batch', 'blood_skin_eval_batch');
  if (w) {
    const isBlood = typeof w.blood_skin_eval_batch === 'function';
    if (boneMap && paletteCount <= boneCount && !hasBind && typeof w.blood_skin_eval_contig === 'function') {
      let i = 0;
      while (i < paletteCount && boneMap[i] === i) i++;
      if (i === paletteCount) boneMap = null;
    }
    const boneBytes = boneCount * 64;
    const mapBytes = boneMap ? paletteCount * 4 : 0;
    const bindBytes = hasBind ? 128 : 0;
    const outBytes = paletteCount * 64;
    const total = boneBytes * 2 + mapBytes + bindBytes + outBytes;
    const base = (isBlood ? w.blood_alloc(total, 16) : w.rattle_alloc(total)) >>> 0;
    if (!base) throw new Error(`Cannot allocate ${total} WASM bytes`);
    try {
      const worldPtr = base;
      const invPtr = worldPtr + boneBytes;
      let cursor = invPtr + boneBytes;
      new Float32Array(w.memory.buffer, worldPtr, boneCount * 16).set(worldFlat.subarray(0, boneCount * 16));
      new Float32Array(w.memory.buffer, invPtr, boneCount * 16).set(invFlat.subarray(0, boneCount * 16));
      let mapPtr = 0;
      if (boneMap) {
        mapPtr = cursor; cursor += mapBytes;
        const mView = new Uint32Array(w.memory.buffer, mapPtr, paletteCount);
        for (let i = 0; i < paletteCount; i++) mView[i] = boneMap[i] >>> 0;
      }
      let bindPtr = 0;
      if (hasBind) {
        bindPtr = cursor; cursor += 128;
        const bView = new Float32Array(w.memory.buffer, bindPtr, 32);
        for (let i = 0; i < 16; i++) { bView[i] = bi[i]; bView[16 + i] = b[i]; }
      }
      const outPtr = cursor;
      const count = runSkinKernel(w, worldPtr, invPtr, boneCount, mapPtr, paletteCount, bindPtr, outPtr) >>> 0;
      if (count !== paletteCount) throw new RangeError('Batch skinning evaluation failed');
      result.set(new Float32Array(w.memory.buffer, outPtr, paletteCount * 16));
      return result;
    } finally {
      if (isBlood) w.blood_free(base, total);
      else w.rattle_free(base, total);
    }
  }
  if (hasBind) {
    jsSkinBindInv.fromArray(bi);
    jsSkinBind.fromArray(b);
  }
  for (let slot = 0; slot < paletteCount; slot++) {
    const idx = boneMap ? boneMap[slot] : slot;
    if (!Number.isInteger(idx) || idx < 0 || idx >= boneCount) throw new RangeError(`Missing bone ${idx}`);
    jsSkinA.fromArray(worldFlat, idx * 16);
    jsSkinB.fromArray(invFlat, idx * 16);
    if (hasBind) jsSkinA.premultiply(jsSkinBindInv).multiply(jsSkinB).multiply(jsSkinBind);
    else jsSkinA.multiply(jsSkinB);
    jsSkinA.toArray(result, slot * 16);
  }
  return result;
}

/**
 * Pooled Blood SIMD128 frame-prep accelerator:
 *  - `packInstancesTRS(trs, count, camLod, planes, outMats, outIndices, outLods)`
 *  - `radixSortU32(keys, count, outOrder)`
 *  - `packMat4Masked(srcMats, mask, count, dstMats, dstIndices)`
 * Falls back transparently to JS when Blood WASM is disabled.
 */
export class RattleFramePrep {
  constructor(customEngine = undefined) {
    this._custom = customEngine;
    this._pool = null;
    this._w = null;
    this._cap = 0;
    this._buf = null;
    this.isDisposed = false;
  }
  _ensure(w, count) {
    if (this._w !== w) {
      this._pool?.release();
      this._pool = new ScratchPool(w);
      this._w = w;
      this._cap = 0;
      this._buf = null;
    }
    const need = Math.max(count, 64);
    if (need > this._cap || !this._pool.ptr) {
      const cap = Math.max(need, this._cap * 2 || 256);
      // Layout: planes(24*4=96) + camLod(6*4=24->32) + trs(cap*48) + outMats(cap*64) + outIdx(cap*4) + outLods(cap) + sortKeys(cap*4) + sortOrder(cap*4) + sortScratch(cap*4)
      const total = 128 + cap * 128 + cap * 16;
      const base = this._pool.ensure(total);
      this._cap = cap;
      this._planesPtr = base;
      this._camPtr = base + 96;
      this._trsPtr = base + 128;
      this._matsPtr = this._trsPtr + cap * 48;
      this._idxPtr = this._matsPtr + cap * 64;
      this._lodsPtr = this._idxPtr + cap * 4;
      this._keysPtr = (this._lodsPtr + cap + 15) & ~15;
      this._orderPtr = this._keysPtr + cap * 4;
      this._scratchPtr = this._orderPtr + cap * 4;
      this._buf = null;
    }
    if (this._buf !== w.memory.buffer) {
      const buf = (this._buf = w.memory.buffer), cap = this._cap;
      this._planesView = new Float32Array(buf, this._planesPtr, 24);
      this._camView = new Float32Array(buf, this._camPtr, 6);
      this._trsView = new Float32Array(buf, this._trsPtr, cap * 12);
      this._matsView = new Float32Array(buf, this._matsPtr, cap * 16);
      this._idxView = new Uint32Array(buf, this._idxPtr, cap);
      this._lodsView = new Uint8Array(buf, this._lodsPtr, cap);
      this._keysView = new Uint32Array(buf, this._keysPtr, cap);
      this._orderView = new Uint32Array(buf, this._orderPtr, cap);
    }
  }
  packInstancesTRS(trs, count, camLod, planes, outMats, outIndices, outLods) {
    if (!count) return 0;
    const w = this._custom !== undefined ? this._custom : attachedBlood;
    if (w?.blood_pack_instances_trs) {
      this._ensure(w, count);
      const hasPlanes = !!(planes && planes.length >= 24);
      if (hasPlanes) this._planesView.set(planes.length === 24 ? planes : planes.subarray(0, 24), 0);
      this._camView.set(camLod.length === 6 ? camLod : camLod.subarray(0, 6), 0);
      this._trsView.set(trs.length === count * 12 ? trs : trs.subarray(0, count * 12), 0);
      const vis = w.blood_pack_instances_trs(
        hasPlanes ? this._planesPtr : 0, hasPlanes ? 24 : 0,
        this._camPtr, 6,
        this._trsPtr, count * 12,
        count >>> 0,
        this._matsPtr, count * 16,
        this._idxPtr, count,
        this._lodsPtr, count
      );
      if (vis < 0) throw new RangeError('blood_pack_instances_trs failed');
      if (this._buf !== w.memory.buffer) this._ensure(w, count);
      if (vis > 0) {
        outMats.set(this._matsView.subarray(0, vis * 16), 0);
        outIndices.set(this._idxView.subarray(0, vis), 0);
        outLods.set(this._lodsView.subarray(0, vis), 0);
      }
      return vis;
    }
    const useFrustum = !!(planes && planes.length >= 24);
    const cx = camLod[0], cy = camLod[1], cz = camLod[2], l0 = camLod[3], l1 = camLod[4], l2 = camLod[5];
    let vis = 0;
    for (let i = 0; i < count; i++) {
      const b = i * 12, px = trs[b], py = trs[b + 1], pz = trs[b + 2], r = trs[b + 10];
      if (useFrustum && r >= 0) {
        const nr = -r;
        let out = false;
        for (let p = 0; p < 24; p += 4) {
          if (planes[p] * px + planes[p + 1] * py + planes[p + 2] * pz + planes[p + 3] < nr) { out = true; break; }
        }
        if (out) continue;
      }
      let qx = trs[b + 3], qy = trs[b + 4], qz = trs[b + 5], qw = trs[b + 6];
      const sx = trs[b + 7], sy = trs[b + 8], sz = trs[b + 9], bias = trs[b + 11];
      const ql2 = qx * qx + qy * qy + qz * qz + qw * qw;
      if (ql2 <= 0) { qx = 0; qy = 0; qz = 0; qw = 1; }
      else if (ql2 < 0.99999 || ql2 > 1.00001) { const inv = 1 / Math.sqrt(ql2); qx *= inv; qy *= inv; qz *= inv; qw *= inv; }
      const x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
      const xx = qx * x2, xy = qx * y2, xz = qx * z2, yy = qy * y2, yz = qy * z2, zz = qz * z2;
      const wx = qw * x2, wy = qw * y2, wz = qw * z2;
      const d = vis * 16;
      outMats[d] = (1 - (yy + zz)) * sx; outMats[d + 1] = (xy + wz) * sx; outMats[d + 2] = (xz - wy) * sx; outMats[d + 3] = 0;
      outMats[d + 4] = (xy - wz) * sy; outMats[d + 5] = (1 - (xx + zz)) * sy; outMats[d + 6] = (yz + wx) * sy; outMats[d + 7] = 0;
      outMats[d + 8] = (xz + wy) * sz; outMats[d + 9] = (yz - wx) * sz; outMats[d + 10] = (1 - (xx + yy)) * sz; outMats[d + 11] = 0;
      outMats[d + 12] = px; outMats[d + 13] = py; outMats[d + 14] = pz; outMats[d + 15] = 1;
      const dx = px - cx, dy = py - cy, dz = pz - cz;
      let d2 = dx * dx + dy * dy + dz * dz;
      if (bias > 0) d2 *= bias;
      outIndices[vis] = i;
      outLods[vis] = d2 <= l0 ? 0 : d2 <= l1 ? 1 : d2 <= l2 ? 2 : 3;
      vis++;
    }
    return vis;
  }
  radixSortU32(keys, count, outOrder) {
    if (!count) return 0;
    const w = this._custom !== undefined ? this._custom : attachedBlood;
    if (w?.blood_radix_sort_u32) {
      this._ensure(w, count);
      this._keysView.set(keys.length === count ? keys : keys.subarray(0, count), 0);
      const rc = w.blood_radix_sort_u32(
        this._keysPtr, count,
        count >>> 0,
        this._orderPtr, count,
        this._scratchPtr, count
      );
      if (rc < 0) throw new RangeError('blood_radix_sort_u32 failed');
      if (this._buf !== w.memory.buffer) this._ensure(w, count);
      outOrder.set(this._orderView.subarray(0, count), 0);
      return rc;
    }
    let sorted = true;
    outOrder[0] = 0;
    for (let i = 1; i < count; i++) {
      outOrder[i] = i;
      if (keys[i] < keys[i - 1]) sorted = false;
    }
    if (sorted) return 0;
    const arr = Array.from(outOrder.subarray(0, count));
    arr.sort((a, b) => (keys[a] - keys[b]) || (a - b));
    for (let i = 0; i < count; i++) outOrder[i] = arr[i];
    return 1;
  }
  packMat4Masked(srcMats, mask, count, dstMats, dstIndices) {
    if (!count) return 0;
    const w = this._custom !== undefined ? this._custom : attachedBlood;
    if (w?.blood_pack_mat4_masked) {
      this._ensure(w, count);
      // Reuse _matsView for output and allocate src via _pool or pack directly when small:
      const srcBytes = count * 64, maskBytes = count, dstBytes = count * 64, idxBytes = count * 4;
      const total = srcBytes + ((maskBytes + 15) & ~15) + dstBytes + idxBytes;
      const base = this._pool.ensure(total);
      this._buf = null; this._cap = 0;
      const srcPtr = base, maskPtr = srcPtr + srcBytes;
      const dstPtr = maskPtr + ((maskBytes + 15) & ~15), idxPtr = dstPtr + dstBytes;
      new Float32Array(w.memory.buffer, srcPtr, count * 16).set(srcMats.subarray(0, count * 16), 0);
      new Uint8Array(w.memory.buffer, maskPtr, count).set(mask.subarray(0, count), 0);
      const n = w.blood_pack_mat4_masked(srcPtr, count * 16, maskPtr, count, count >>> 0, dstPtr, count * 16, idxPtr, count);
      if (n < 0) throw new RangeError('blood_pack_mat4_masked failed');
      if (n > 0) {
        dstMats.set(new Float32Array(w.memory.buffer, dstPtr, n * 16), 0);
        dstIndices.set(new Uint32Array(w.memory.buffer, idxPtr, n), 0);
      }
      return n;
    }
    let out = 0;
    for (let i = 0; i < count; i++) {
      if (!mask[i]) continue;
      dstMats.set(srcMats.subarray(i * 16, i * 16 + 16), out * 16);
      dstIndices[out++] = i;
    }
    return out;
  }
  dispose() {
    if (this.isDisposed) return;
    this.isDisposed = true;
    this._pool?.release();
    this._pool = null;
    this._w = null;
    this._buf = null;
    this._cap = 0;
  }
}

/**
 * Pooled SIMD128 4-wide AABB spatial query accelerator (`blood_aabb_raycast_batch` & `blood_aabb_query_box`).
 */
export class RattleSpatialQuery {
  constructor(customEngine = undefined) {
    this._custom = customEngine;
    this._pool = null;
    this._w = null;
    this.isDisposed = false;
  }
  raycastBatch(boxesSoa, boxCount, rays, rayCount, outIds, outTs) {
    if (!rayCount) return 0;
    const w = this._custom !== undefined ? this._custom : attachedBlood;
    if (w?.blood_aabb_raycast_batch) {
      if (this._w !== w) { this._pool?.release(); this._pool = new ScratchPool(w); this._w = w; }
      const boxBytes = boxCount * 24, rayBytes = rayCount * 28, idBytes = rayCount * 4, tBytes = rayCount * 4;
      const base = this._pool.ensure(boxBytes + rayBytes + idBytes + tBytes + 32);
      const boxPtr = base, rayPtr = (boxPtr + boxBytes + 15) & ~15;
      const idPtr = (rayPtr + rayBytes + 15) & ~15, tPtr = idPtr + idBytes;
      new Float32Array(w.memory.buffer, boxPtr, boxCount * 6).set(boxesSoa.subarray(0, boxCount * 6), 0);
      new Float32Array(w.memory.buffer, rayPtr, rayCount * 7).set(rays.subarray(0, rayCount * 7), 0);
      const hits = w.blood_aabb_raycast_batch(boxPtr, boxCount * 6, boxCount >>> 0, rayPtr, rayCount * 7, rayCount >>> 0, idPtr, rayCount, tPtr, rayCount);
      if (hits < 0) throw new RangeError('blood_aabb_raycast_batch failed');
      outIds.set(new Int32Array(w.memory.buffer, idPtr, rayCount), 0);
      outTs.set(new Float32Array(w.memory.buffer, tPtr, rayCount), 0);
      return hits;
    }
    let hits = 0;
    for (let r = 0; r < rayCount; r++) {
      const rb = r * 7, ox = rays[rb], oy = rays[rb + 1], oz = rays[rb + 2];
      const dx = rays[rb + 3], dy = rays[rb + 4], dz = rays[rb + 5];
      let bestT = rays[rb + 6] > 0 ? rays[rb + 6] : Infinity, bestId = -1;
      const ix = Math.abs(dx) > 1e-12 ? 1 / dx : 1e20;
      const iy = Math.abs(dy) > 1e-12 ? 1 / dy : 1e20;
      const iz = Math.abs(dz) > 1e-12 ? 1 / dz : 1e20;
      for (let i = 0; i < boxCount; i++) {
        const tx1 = (boxesSoa[i] - ox) * ix, tx2 = (boxesSoa[boxCount * 3 + i] - ox) * ix;
        let tmin = Math.min(tx1, tx2), tmax = Math.max(tx1, tx2);
        const ty1 = (boxesSoa[boxCount + i] - oy) * iy, ty2 = (boxesSoa[boxCount * 4 + i] - oy) * iy;
        tmin = Math.max(tmin, Math.min(ty1, ty2)); tmax = Math.min(tmax, Math.max(ty1, ty2));
        const tz1 = (boxesSoa[boxCount * 2 + i] - oz) * iz, tz2 = (boxesSoa[boxCount * 5 + i] - oz) * iz;
        tmin = Math.max(tmin, Math.min(tz1, tz2)); tmax = Math.min(tmax, Math.max(tz1, tz2));
        const th = Math.max(tmin, 0);
        if (tmax >= th && th < bestT) { bestT = th; bestId = i; }
      }
      outIds[r] = bestId; outTs[r] = bestId >= 0 ? bestT : -1;
      if (bestId >= 0) hits++;
    }
    return hits;
  }
  queryBox(boxesSoa, boxCount, minX, minY, minZ, maxX, maxY, maxZ, outHits) {
    if (!boxCount || !outHits.length) return 0;
    const w = this._custom !== undefined ? this._custom : attachedBlood;
    if (w?.blood_aabb_query_box) {
      if (this._w !== w) { this._pool?.release(); this._pool = new ScratchPool(w); this._w = w; }
      const boxBytes = boxCount * 24, outBytes = outHits.length * 4;
      const base = this._pool.ensure(boxBytes + outBytes + 16);
      const boxPtr = base, outPtr = (boxPtr + boxBytes + 15) & ~15;
      new Float32Array(w.memory.buffer, boxPtr, boxCount * 6).set(boxesSoa.subarray(0, boxCount * 6), 0);
      const n = w.blood_aabb_query_box(boxPtr, boxCount * 6, boxCount >>> 0, minX, minY, minZ, maxX, maxY, maxZ, outPtr, outHits.length);
      if (n < 0) throw new RangeError('blood_aabb_query_box failed');
      if (n > 0) outHits.set(new Uint32Array(w.memory.buffer, outPtr, n), 0);
      return n;
    }
    let hits = 0;
    for (let i = 0; i < boxCount && hits < outHits.length; i++) {
      if (boxesSoa[i] <= maxX && boxesSoa[boxCount * 3 + i] >= minX &&
          boxesSoa[boxCount + i] <= maxY && boxesSoa[boxCount * 4 + i] >= minY &&
          boxesSoa[boxCount * 2 + i] <= maxZ && boxesSoa[boxCount * 5 + i] >= minZ) {
        outHits[hits++] = i;
      }
    }
    return hits;
  }
  dispose() {
    if (this.isDisposed) return;
    this.isDisposed = true;
    this._pool?.release();
    this._pool = null;
    this._w = null;
  }
}
