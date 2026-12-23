// Blood-validated Binary Asset Pack (`BPK1`) Encoder & O(log N) Zero-Alloc Reader (`three-rattle/bpack`).
// Uses `threert_blood.wasm` (`blood_bpack_validate`, `blood_bpack_lookup_path`) when attached,
// with a bit-identical pure-JS fallback.
import { bloodEngine } from './engine_abi.mjs';

const BPK1_MAGIC = 0x314b5042; // "BPK1"
const BPK1_VERSION = 1;
const FNV64_OFFSET = 0xcbf29ce484222325n;
const FNV64_PRIME = 0x100000001b3n;
const FNV64_MASK = 0xffffffffffffffffn;
const FNV32_OFFSET = 0x811c9dc5;
const FNV32_PRIME = 0x01000193;
const TEXT_ENC = new TextEncoder();
const TEXT_DEC = new TextDecoder('utf-8');

/** Normalizes a virtual archive path (`/` -> `\`, collapsed slashes, uppercase ASCII). */
export function canonicalBpackPath(raw) {
  return String(raw || '').replace(/[\\/]+/g, '\\').replace(/^\\+/, '').toUpperCase();
}

/** Canonical 64-bit FNV-1a hash matching `blood_bpack_lookup_path` bit-for-bit. */
export function fnv1a64Path(raw) {
  const s = String(raw || '');
  let h = FNV64_OFFSET, emitted = 0, prevSlash = false;
  for (let i = 0; i < s.length; i++) {
    let c = s.charCodeAt(i) & 0xff;
    if (c === 47) c = 92;
    else if (c >= 97 && c <= 122) c -= 32;
    if (c === 92) {
      if (emitted === 0 || prevSlash) continue;
      prevSlash = true;
    } else prevSlash = false;
    h = ((h ^ BigInt(c)) * FNV64_PRIME) & FNV64_MASK;
    emitted++;
  }
  return h;
}

function fnv1a32(bytes, len) {
  let h = FNV32_OFFSET >>> 0;
  for (let i = 0; i < len; i++) h = Math.imul((h ^ bytes[i]) >>> 0, FNV32_PRIME) >>> 0;
  return h >>> 0;
}

/**
 * Encodes a map or array of `[path, Uint8Array | string | null]` entries into a canonical
 * `BPK1` binary asset pack sorted by FNV-1a-64 hash for O(log N) binary-search lookup.
 */
export function encodeBpack(entries, { flags = 0 } = {}) {
  const items = entries instanceof Map ? [...entries.entries()] : Array.isArray(entries) ? entries : Object.entries(entries || {});
  const rows = [];
  let fp = FNV64_OFFSET;
  for (let i = 0; i < items.length; i++) {
    const [rawKey, rawVal] = items[i];
    const key = canonicalBpackPath(rawKey);
    if (!key) continue;
    const hash = fnv1a64Path(key);
    fp = ((fp ^ hash) * FNV64_PRIME) & FNV64_MASK;
    const payload = rawVal == null ? null : typeof rawVal === 'string' ? TEXT_ENC.encode(rawVal) : new Uint8Array(rawVal.buffer ?? rawVal, rawVal.byteOffset ?? 0, rawVal.byteLength ?? rawVal.length);
    rows.push({ key, hash, payload });
  }
  rows.sort((a, b) => (a.hash < b.hash ? -1 : a.hash > b.hash ? 1 : a.key < b.key ? -1 : a.key > b.key ? 1 : 0));

  const n = rows.length;
  const keyBytes = new Array(n);
  const nameOffs = new Uint32Array(n);
  const payRelOffs = new Uint32Array(n);
  const payLens = new Uint32Array(n);
  let namesLen = 0, payloadLen = 0, embeddedCount = 0;
  for (let i = 0; i < n; i++) {
    const kb = TEXT_ENC.encode(rows[i].key);
    keyBytes[i] = kb;
    nameOffs[i] = namesLen;
    namesLen += kb.length;
    const p = rows[i].payload;
    if (p && p.byteLength > 0) {
      payRelOffs[i] = payloadLen;
      payLens[i] = p.byteLength;
      payloadLen += p.byteLength;
      embeddedCount++;
    }
  }

  const hashOff = 64;
  const metaOff = hashOff + n * 8;
  const namesOff = metaOff + n * 16;
  const tedOff = (namesOff + namesLen + 15) & ~15;
  const payloadOff = tedOff;
  const totalBytes = payloadOff + payloadLen;
  const out = new Uint8Array(totalBytes);
  const dv = new DataView(out.buffer);

  dv.setUint32(0, BPK1_MAGIC, true);
  dv.setUint32(4, BPK1_VERSION, true);
  dv.setUint32(8, ((flags >>> 0) | (embeddedCount > 0 ? 4 : 0)) >>> 0, true);
  dv.setUint32(12, n >>> 0, true);
  dv.setUint32(16, hashOff >>> 0, true);
  dv.setUint32(20, metaOff >>> 0, true);
  dv.setUint32(24, namesOff >>> 0, true);
  dv.setUint32(28, namesLen >>> 0, true);
  dv.setUint32(32, 0, true);
  dv.setUint32(36, tedOff >>> 0, true);
  dv.setUint32(40, payloadOff >>> 0, true);
  dv.setUint32(44, payloadLen >>> 0, true);
  dv.setUint32(48, Number(fp & 0xffffffffn) >>> 0, true);
  dv.setUint32(52, Number((fp >> 32n) & 0xffffffffn) >>> 0, true);
  dv.setUint32(56, totalBytes >>> 0, true);
  dv.setUint32(60, fnv1a32(out, 60), true);

  for (let i = 0; i < n; i++) {
    dv.setBigUint64(hashOff + i * 8, rows[i].hash, true);
    const mo = metaOff + i * 16;
    const plen = payLens[i];
    dv.setUint32(mo, plen > 0 ? (payloadOff + payRelOffs[i]) >>> 0 : 0, true);
    dv.setUint32(mo + 4, plen >>> 0, true);
    dv.setUint32(mo + 8, nameOffs[i] >>> 0, true);
    dv.setUint32(mo + 12, keyBytes[i].length >>> 0, true);
  }
  let cur = namesOff;
  for (let i = 0; i < n; i++) { out.set(keyBytes[i], cur); cur += keyBytes[i].length; }
  cur = payloadOff;
  for (let i = 0; i < n; i++) {
    const p = rows[i].payload;
    if (p && p.byteLength > 0) { out.set(p, cur); cur += p.byteLength; }
  }
  return { bytes: out, entryCount: n, embeddedCount, fingerprintHex: fp.toString(16).padStart(16, '0') };
}

/** Validated `BPK1` binary asset pack reader with Blood WASM O(log N) resident lookup. */
export class BpackArchive {
  constructor(bytes, header, validatedBy, wasmState = null) {
    this.bytes = bytes;
    this.header = header;
    this.entryCount = header.entryCount;
    this.validatedBy = validatedBy;
    this._dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    this._wasm = wasmState;
  }

  static fromBytes(input) {
    const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
    if (bytes.byteLength < 64) throw new Error('Invalid BPK1 archive: truncated header');
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const bw = bloodEngine;
    if (bw?.blood_bpack_validate && bw?.blood_bpack_lookup_path) {
      const dataLen = bytes.byteLength;
      const pathOff = (dataLen + 15) & ~15;
      const hdrOff = pathOff + 512;
      const total = hdrOff + 64;
      const ptr = bw.blood_alloc(total, 16) >>> 0;
      if (ptr) {
        new Uint8Array(bw.memory.buffer, ptr, dataLen).set(bytes);
        const rc = bw.blood_bpack_validate(ptr, dataLen, ptr + hdrOff, 12);
        if (rc !== 1) {
          try { bw.blood_free(ptr, total); } catch {}
          throw new Error(`Invalid BPK1 archive (Blood validation code=${rc})`);
        }
        const h = new Uint32Array(bw.memory.buffer, ptr + hdrOff, 12);
        const header = {
          version: h[0], flags: h[1], entryCount: h[2],
          hashOff: h[3], metaOff: h[4], namesOff: h[5], namesLen: h[6],
          tedCount: h[7], tedOff: h[8], payloadOff: h[9], payloadLen: h[10], totalBytes: h[11],
        };
        return new BpackArchive(bytes, header, 'blood-wasm', { bw, ptr, total, dataLen, pathOff, metaOutOff: hdrOff });
      }
    }
    if (dv.getUint32(0, true) !== BPK1_MAGIC || dv.getUint32(4, true) !== BPK1_VERSION) {
      throw new Error('Invalid BPK1 archive: bad magic or version');
    }
    if (dv.getUint32(56, true) !== bytes.byteLength || dv.getUint32(60, true) !== fnv1a32(bytes, 60)) {
      throw new Error('Invalid BPK1 archive: checksum or length mismatch');
    }
    const header = {
      version: dv.getUint32(4, true),
      flags: dv.getUint32(8, true),
      entryCount: dv.getUint32(12, true),
      hashOff: dv.getUint32(16, true),
      metaOff: dv.getUint32(20, true),
      namesOff: dv.getUint32(24, true),
      namesLen: dv.getUint32(28, true),
      tedCount: dv.getUint32(32, true),
      tedOff: dv.getUint32(36, true),
      payloadOff: dv.getUint32(40, true),
      payloadLen: dv.getUint32(44, true),
      totalBytes: dv.getUint32(56, true),
    };
    return new BpackArchive(bytes, header, 'js-fallback', null);
  }

  _lookup(rawPath) {
    const s = String(rawPath || '');
    if (!s) return null;
    if (this._wasm && this._wasm.bw === bloodEngine && s.length <= 510) {
      const { bw, ptr, dataLen, pathOff, metaOutOff } = this._wasm;
      const enc = TEXT_ENC.encode(s);
      if (enc.length <= 512) {
        new Uint8Array(bw.memory.buffer, ptr + pathOff, enc.length).set(enc);
        const rc = bw.blood_bpack_lookup_path(ptr, dataLen, ptr + pathOff, enc.length, ptr + metaOutOff, 5);
        if (rc <= 0) return null;
        const m = new Uint32Array(bw.memory.buffer, ptr + metaOutOff, 5);
        return { index: m[0], payloadOff: m[1], payloadLen: m[2] };
      }
    }
    const canon = canonicalBpackPath(s);
    const target = fnv1a64Path(canon);
    const { entryCount, hashOff, metaOff, namesOff } = this.header;
    let lo = 0, hi = entryCount;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      const mh = this._dv.getBigUint64(hashOff + mid * 8, true);
      if (mh < target) lo = mid + 1;
      else hi = mid;
    }
    for (let i = lo; i < entryCount; i++) {
      if (this._dv.getBigUint64(hashOff + i * 8, true) !== target) break;
      const mo = metaOff + i * 16;
      const nOff = this._dv.getUint32(mo + 8, true);
      const nLen = this._dv.getUint32(mo + 12, true);
      if (TEXT_DEC.decode(this.bytes.subarray(namesOff + nOff, namesOff + nOff + nLen)) === canon) {
        return { index: i, payloadOff: this._dv.getUint32(mo, true), payloadLen: this._dv.getUint32(mo + 4, true) };
      }
    }
    return null;
  }

  has(path) { return !!this._lookup(path); }
  readBytes(path) {
    const hit = this._lookup(path);
    if (!hit || !hit.payloadLen) return null;
    return this.bytes.subarray(hit.payloadOff, hit.payloadOff + hit.payloadLen);
  }
  readText(path) {
    const raw = this.readBytes(path);
    return raw ? TEXT_DEC.decode(raw) : null;
  }
  readJson(path) {
    const txt = this.readText(path);
    return txt ? JSON.parse(txt) : null;
  }
  dispose() {
    if (this._wasm) {
      try { this._wasm.bw.blood_free(this._wasm.ptr, this._wasm.total); } catch {}
      this._wasm = null;
    }
  }
}
