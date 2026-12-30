// Deterministic "FRPL" v1 binary input replay codec and RGBA8 golden-frame
// imageDiff helper (`three-rattle/replay`).
//
// Wire format cleanly adapted from jonathanperis/fletch@v0.1.0-beta.18
// (pkg/fletch_core/replay.blood, MIT License, Copyright (c) 2026 Jonathan Peris).
// Decoupled from `three-rattle/core` (0 B added to core). Accelerates via
// Blood WASM when attached, with bit-exact pure-JS fallback.
import { bloodEngine, bloodScratch } from './engine_abi.mjs';

export const REPLAY_MAGIC = 'FRPL';
export const REPLAY_VERSION = 1;
export const REPLAY_HEADER_BYTES = 20;
export const REPLAY_FRAME_BYTES = 44;
export const REPLAY_FRAME_WORDS = 11;
export const MAX_REPLAY_FRAMES = 432000;

export const REPLAY_FLAG_CLOSE = 1;
export const REPLAY_FLAG_GP_CONNECTED = 2;
export const REPLAY_FLAG_GP_POST_DZ = 4;

export const ReplayErrorCode = Object.freeze({
  INVALID_HEADER: -1,
  UNSUPPORTED_VERSION: -2,
  TRUNCATED: -3,
  FRAME_LIMIT_EXCEEDED: -4,
  INVALID_FRAME: -5,
  OUTPUT_TOO_SMALL: -6,
});

const ERROR_MESSAGES = Object.freeze({
  [-1]: 'Invalid FRPL replay header magic',
  [-2]: 'Unsupported FRPL replay version',
  [-3]: 'Truncated FRPL replay byte stream',
  [-4]: 'FRPL replay frame count exceeds MAX_REPLAY_FRAMES',
  [-5]: 'Invalid FRPL replay frame data or trailing bytes',
  [-6]: 'Output buffer too small for FRPL replay',
});

const FNV_OFFSET_64 = 0xcbf29ce484222325n;
const FNV_PRIME_64 = 0x100000001b3n;
const U64_MASK = 0xffffffffffffffffn;
const MAX_DIFF_PIXELS = 67108864;

const _f32Scratch = new Float32Array(1);
const _u32Scratch = new Uint32Array(_f32Scratch.buffer);

function f32ToBits(v) {
  _f32Scratch[0] = v;
  return _u32Scratch[0] >>> 0;
}

function bitsToF32(bits) {
  _u32Scratch[0] = bits >>> 0;
  return _f32Scratch[0];
}

function cleanFinite(v) {
  const f = Math.fround(Number(v ?? 0));
  return Number.isFinite(f) ? f : 0;
}

function clampAxis(v) {
  const f = cleanFinite(v);
  if (f < -1) return -1;
  if (f > 1) return 1;
  return f;
}

function clampDt(v) {
  const f = cleanFinite(v);
  return f > 0 ? f : 0;
}

function toSeedBigInt(seed) {
  if (typeof seed === 'bigint') return BigInt.asUintN(64, seed);
  if (typeof seed === 'number' && Number.isFinite(seed)) {
    return BigInt.asUintN(64, BigInt(Math.trunc(seed)));
  }
  return 0n;
}

function toBytesView(input) {
  if (input instanceof Uint8Array) return input;
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  throw new TypeError('Expected Uint8Array, ArrayBufferView, or ArrayBuffer');
}

export class ReplayDecodeError extends Error {
  constructor(code, message = ERROR_MESSAGES[code] || `FRPL decode error (${code})`) {
    super(message);
    this.name = 'ReplayDecodeError';
    this.code = code;
  }
}

export class ReplayFrame {
  constructor(init = null) {
    this.dt = clampDt(init?.dt ?? 0);
    this.mouseX = cleanFinite(init?.mouseX ?? init?.mouse_x ?? 0);
    this.mouseY = cleanFinite(init?.mouseY ?? init?.mouse_y ?? 0);
    this.wheel = cleanFinite(init?.wheel ?? 0);
    this.mouseButtons = (init?.mouseButtons ?? init?.mouse_buttons ?? 0) & 0xff;
    this.flags = (init?.flags ?? 0) & 0xff;
    this.gpButtons = (init?.gpButtons ?? init?.gp_buttons ?? 0) & 0xffff;
    this.gpAxisX = clampAxis(init?.gpAxisX ?? init?.gp_axis_x ?? 0);
    this.gpAxisY = clampAxis(init?.gpAxisY ?? init?.gp_axis_y ?? 0);
    this.keyBits = new Uint32Array(4);
    const kb = init?.keyBits ?? init?.key_bits;
    if (kb) {
      for (let i = 0; i < 4 && i < kb.length; i++) this.keyBits[i] = kb[i] >>> 0;
    }
  }

  static zero(dt = 0) {
    return new ReplayFrame({ dt });
  }

  setKey(keyIndex, down = true) {
    const k = keyIndex | 0;
    if (k < 0 || k >= 128) return this;
    const word = k >>> 5;
    const mask = (1 << (k & 31)) >>> 0;
    this.keyBits[word] = down ? ((this.keyBits[word] | mask) >>> 0) : ((this.keyBits[word] & ~mask) >>> 0);
    return this;
  }

  isKeyDown(keyIndex) {
    const k = keyIndex | 0;
    if (k < 0 || k >= 128) return false;
    return ((this.keyBits[k >>> 5] >>> (k & 31)) & 1) !== 0;
  }

  setMouseButton(button, down = true) {
    const b = button | 0;
    if (b < 0 || b >= 8) return this;
    const mask = 1 << b;
    this.mouseButtons = down ? (this.mouseButtons | mask) : (this.mouseButtons & ~mask);
    return this;
  }

  isMouseButtonDown(button) {
    const b = button | 0;
    if (b < 0 || b >= 8) return false;
    return ((this.mouseButtons >>> b) & 1) !== 0;
  }

  setGamepadButton(button, down = true) {
    const b = button | 0;
    if (b < 0 || b >= 16) return this;
    const mask = 1 << b;
    this.gpButtons = down ? (this.gpButtons | mask) : (this.gpButtons & ~mask);
    return this;
  }

  isGamepadButtonDown(button) {
    const b = button | 0;
    if (b < 0 || b >= 16) return false;
    return ((this.gpButtons >>> b) & 1) !== 0;
  }

  clone() {
    return new ReplayFrame(this);
  }

  packWords(dst, wordOffset = 0) {
    const o = wordOffset | 0;
    dst[o] = f32ToBits(clampDt(this.dt));
    dst[o + 1] = f32ToBits(cleanFinite(this.mouseX));
    dst[o + 2] = f32ToBits(cleanFinite(this.mouseY));
    dst[o + 3] = f32ToBits(cleanFinite(this.wheel));
    dst[o + 4] = ((this.mouseButtons & 0xff) | ((this.flags & 0xff) << 8) | ((this.gpButtons & 0xffff) << 16)) >>> 0;
    dst[o + 5] = f32ToBits(clampAxis(this.gpAxisX));
    dst[o + 6] = f32ToBits(clampAxis(this.gpAxisY));
    dst[o + 7] = this.keyBits[0] >>> 0;
    dst[o + 8] = this.keyBits[1] >>> 0;
    dst[o + 9] = this.keyBits[2] >>> 0;
    dst[o + 10] = this.keyBits[3] >>> 0;
    return dst;
  }

  static unpackWords(src, wordOffset = 0) {
    const o = wordOffset | 0;
    const packed = src[o + 4] >>> 0;
    const frame = new ReplayFrame();
    frame.dt = bitsToF32(src[o]);
    frame.mouseX = bitsToF32(src[o + 1]);
    frame.mouseY = bitsToF32(src[o + 2]);
    frame.wheel = bitsToF32(src[o + 3]);
    frame.mouseButtons = packed & 0xff;
    frame.flags = (packed >>> 8) & 0xff;
    frame.gpButtons = (packed >>> 16) & 0xffff;
    frame.gpAxisX = clampAxis(bitsToF32(src[o + 5]));
    frame.gpAxisY = clampAxis(bitsToF32(src[o + 6]));
    frame.keyBits[0] = src[o + 7] >>> 0;
    frame.keyBits[1] = src[o + 8] >>> 0;
    frame.keyBits[2] = src[o + 9] >>> 0;
    frame.keyBits[3] = src[o + 10] >>> 0;
    return frame;
  }
}

function fnv1a64Js(bytes) {
  let h = FNV_OFFSET_64;
  for (let i = 0; i < bytes.length; i++) {
    h ^= BigInt(bytes[i]);
    h = (h * FNV_PRIME_64) & U64_MASK;
  }
  return h;
}

/**
 * Computes the standard 64-bit FNV-1a checksum of a byte buffer (offset
 * `0xcbf29ce484222325n`, prime `0x100000001b3n`). Uses Blood WASM
 * `blood_replay_fnv1a64` when attached unless `preferWasm: false`.
 */
export function replayChecksum64(input, { preferWasm = true } = {}) {
  const bytes = toBytesView(input);
  const bw = preferWasm ? bloodEngine : null;
  if (bw?.blood_replay_fnv1a64) {
    const inLen = bytes.byteLength;
    const inAligned = (inLen + 15) & ~15;
    const res = bloodScratch(inAligned + 16, (ptr, w) => {
      if (inLen > 0) new Uint8Array(w.memory.buffer, ptr, inLen).set(bytes);
      const outPtr = ptr + inAligned;
      const ok = w.blood_replay_fnv1a64(ptr, inLen, outPtr, 2);
      if (ok !== 1) return null;
      const u32 = new Uint32Array(w.memory.buffer, outPtr, 2);
      return BigInt(u32[0]) | (BigInt(u32[1]) << 32n);
    });
    if (res !== null) return res;
  }
  return fnv1a64Js(bytes);
}

function encodeReplayJs(seed, frames, out) {
  const count = frames.length;
  if (count > MAX_REPLAY_FRAMES) {
    throw new ReplayDecodeError(ReplayErrorCode.FRAME_LIMIT_EXCEEDED);
  }
  const totalBytes = REPLAY_HEADER_BYTES + count * REPLAY_FRAME_BYTES;
  let dst;
  if (out) {
    if (out.byteLength < totalBytes) {
      throw new ReplayDecodeError(ReplayErrorCode.OUTPUT_TOO_SMALL);
    }
    dst = out.subarray(0, totalBytes);
  } else {
    dst = new Uint8Array(totalBytes);
  }
  const dv = new DataView(dst.buffer, dst.byteOffset, totalBytes);
  dst[0] = 0x46; // 'F'
  dst[1] = 0x52; // 'R'
  dst[2] = 0x50; // 'P'
  dst[3] = 0x4c; // 'L'
  dv.setUint32(4, REPLAY_VERSION, true);
  dv.setUint32(8, Number(seed & 0xffffffffn), true);
  dv.setUint32(12, Number((seed >> 32n) & 0xffffffffn), true);
  dv.setUint32(16, count >>> 0, true);
  for (let i = 0; i < count; i++) {
    const f = frames[i] instanceof ReplayFrame ? frames[i] : new ReplayFrame(frames[i]);
    const off = REPLAY_HEADER_BYTES + i * REPLAY_FRAME_BYTES;
    dv.setFloat32(off, clampDt(f.dt), true);
    dv.setFloat32(off + 4, cleanFinite(f.mouseX), true);
    dv.setFloat32(off + 8, cleanFinite(f.mouseY), true);
    dv.setFloat32(off + 12, cleanFinite(f.wheel), true);
    dst[off + 16] = f.mouseButtons & 0xff;
    dst[off + 17] = f.flags & 0xff;
    dv.setUint16(off + 18, f.gpButtons & 0xffff, true);
    dv.setFloat32(off + 20, clampAxis(f.gpAxisX), true);
    dv.setFloat32(off + 24, clampAxis(f.gpAxisY), true);
    dv.setUint32(off + 28, f.keyBits[0] >>> 0, true);
    dv.setUint32(off + 32, f.keyBits[1] >>> 0, true);
    dv.setUint32(off + 36, f.keyBits[2] >>> 0, true);
    dv.setUint32(off + 40, f.keyBits[3] >>> 0, true);
  }
  return dst;
}

/**
 * Serializes `{ seed, frames }` (or an `InputReplay` / `InputRecorder`) into
 * the compact little-endian `"FRPL"` v1 binary wire format.
 */
export function encodeReplay(replay, { preferWasm = true, out = null } = {}) {
  const seed = toSeedBigInt(replay?.seed ?? 0n);
  const rawFrames = replay?.frames ? Array.from(replay.frames) : [];
  const count = rawFrames.length;
  if (count > MAX_REPLAY_FRAMES) {
    throw new ReplayDecodeError(ReplayErrorCode.FRAME_LIMIT_EXCEEDED);
  }
  const totalBytes = REPLAY_HEADER_BYTES + count * REPLAY_FRAME_BYTES;
  if (out && out.byteLength < totalBytes) {
    throw new ReplayDecodeError(ReplayErrorCode.OUTPUT_TOO_SMALL);
  }
  const bw = preferWasm ? bloodEngine : null;
  if (bw?.blood_replay_encode) {
    const wordsCount = count * REPLAY_FRAME_WORDS;
    const wordsBytes = ((wordsCount * 4) + 15) & ~15;
    const outAligned = (totalBytes + 15) & ~15;
    const encoded = bloodScratch(wordsBytes + outAligned + 16, (ptr, w) => {
      const fPtr = ptr;
      const oPtr = ptr + wordsBytes;
      if (count > 0) {
        const u32 = new Uint32Array(w.memory.buffer, fPtr, wordsCount);
        for (let i = 0; i < count; i++) {
          const f = rawFrames[i] instanceof ReplayFrame ? rawFrames[i] : new ReplayFrame(rawFrames[i]);
          f.packWords(u32, i * REPLAY_FRAME_WORDS);
        }
      }
      const rc = w.blood_replay_encode(
        Number(seed & 0xffffffffn) >>> 0,
        Number((seed >> 32n) & 0xffffffffn) >>> 0,
        count >>> 0,
        fPtr, wordsCount,
        oPtr, totalBytes
      );
      if (rc !== totalBytes) return null;
      const dst = out ? out.subarray(0, totalBytes) : new Uint8Array(totalBytes);
      dst.set(new Uint8Array(w.memory.buffer, oPtr, totalBytes), 0);
      return dst;
    });
    if (encoded) return encoded;
  }
  return encodeReplayJs(seed, rawFrames, out);
}

function decodeReplayJs(bytes) {
  if (bytes.byteLength < REPLAY_HEADER_BYTES) {
    return { ok: false, errorCode: ReplayErrorCode.TRUNCATED };
  }
  if (bytes[0] !== 0x46 || bytes[1] !== 0x52 || bytes[2] !== 0x50 || bytes[3] !== 0x4c) {
    return { ok: false, errorCode: ReplayErrorCode.INVALID_HEADER };
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = dv.getUint32(4, true);
  if (version !== REPLAY_VERSION) {
    return { ok: false, errorCode: ReplayErrorCode.UNSUPPORTED_VERSION };
  }
  const seedLo = BigInt(dv.getUint32(8, true));
  const seedHi = BigInt(dv.getUint32(12, true));
  const seed = seedLo | (seedHi << 32n);
  const count = dv.getUint32(16, true);
  if (count > MAX_REPLAY_FRAMES) {
    return { ok: false, errorCode: ReplayErrorCode.FRAME_LIMIT_EXCEEDED };
  }
  const expected = REPLAY_HEADER_BYTES + count * REPLAY_FRAME_BYTES;
  if (bytes.byteLength < expected) {
    return { ok: false, errorCode: ReplayErrorCode.TRUNCATED };
  }
  if (bytes.byteLength !== expected) {
    return { ok: false, errorCode: ReplayErrorCode.INVALID_FRAME };
  }
  const frames = new Array(count);
  for (let i = 0; i < count; i++) {
    const off = REPLAY_HEADER_BYTES + i * REPLAY_FRAME_BYTES;
    const dt = dv.getFloat32(off, true);
    const mouseX = dv.getFloat32(off + 4, true);
    const mouseY = dv.getFloat32(off + 8, true);
    const wheel = dv.getFloat32(off + 12, true);
    const gpAxisX = dv.getFloat32(off + 20, true);
    const gpAxisY = dv.getFloat32(off + 24, true);
    if (
      !Number.isFinite(dt) || dt < 0 ||
      !Number.isFinite(mouseX) || !Number.isFinite(mouseY) ||
      !Number.isFinite(wheel) ||
      !Number.isFinite(gpAxisX) || !Number.isFinite(gpAxisY)
    ) {
      return { ok: false, errorCode: ReplayErrorCode.INVALID_FRAME };
    }
    const frame = new ReplayFrame();
    frame.dt = dt;
    frame.mouseX = mouseX;
    frame.mouseY = mouseY;
    frame.wheel = wheel;
    frame.mouseButtons = bytes[off + 16];
    frame.flags = bytes[off + 17];
    frame.gpButtons = dv.getUint16(off + 18, true);
    frame.gpAxisX = clampAxis(gpAxisX);
    frame.gpAxisY = clampAxis(gpAxisY);
    frame.keyBits[0] = dv.getUint32(off + 28, true);
    frame.keyBits[1] = dv.getUint32(off + 32, true);
    frame.keyBits[2] = dv.getUint32(off + 36, true);
    frame.keyBits[3] = dv.getUint32(off + 40, true);
    frames[i] = frame;
  }
  return { ok: true, errorCode: 0, replay: new InputReplay({ version, seed, frames }) };
}

/**
 * Non-throwing `"FRPL"` v1 decoder with strict header, bounds, and float validation.
 */
export function tryDecodeReplay(input, { preferWasm = true } = {}) {
  const bytes = toBytesView(input);
  const bw = preferWasm ? bloodEngine : null;
  if (bw?.blood_replay_decode) {
    const inLen = bytes.byteLength;
    const estFrames = inLen >= REPLAY_HEADER_BYTES
      ? Math.min(MAX_REPLAY_FRAMES, Math.floor((inLen - REPLAY_HEADER_BYTES) / REPLAY_FRAME_BYTES))
      : 0;
    const inAligned = (inLen + 15) & ~15;
    const metaBytes = 16;
    const frameWords = estFrames * REPLAY_FRAME_WORDS;
    const frameBytes = ((frameWords * 4) + 15) & ~15;
    const res = bloodScratch(inAligned + metaBytes + frameBytes + 16, (ptr, w) => {
      const bPtr = ptr;
      const mPtr = bPtr + inAligned;
      const fPtr = mPtr + metaBytes;
      if (inLen > 0) new Uint8Array(w.memory.buffer, bPtr, inLen).set(bytes);
      const rc = w.blood_replay_decode(bPtr, inLen, mPtr, 4, fPtr, frameWords);
      if (rc < 0) {
        return { ok: false, replay: null, errorCode: rc, error: ERROR_MESSAGES[rc] || `FRPL decode error (${rc})` };
      }
      const meta = new Uint32Array(w.memory.buffer, mPtr, 4);
      const version = meta[0] >>> 0;
      const seed = BigInt(meta[1]) | (BigInt(meta[2]) << 32n);
      const count = rc >>> 0;
      const words = new Uint32Array(w.memory.buffer, fPtr, count * REPLAY_FRAME_WORDS);
      const frames = new Array(count);
      for (let i = 0; i < count; i++) {
        frames[i] = ReplayFrame.unpackWords(words, i * REPLAY_FRAME_WORDS);
      }
      return { ok: true, replay: new InputReplay({ version, seed, frames }), errorCode: 0 };
    });
    if (res) return res;
  }
  const jsRes = decodeReplayJs(bytes);
  if (jsRes.ok) return jsRes;
  return {
    ok: false,
    replay: null,
    errorCode: jsRes.errorCode,
    error: ERROR_MESSAGES[jsRes.errorCode] || `FRPL decode error (${jsRes.errorCode})`,
  };
}

/**
 * Decodes and validates a `"FRPL"` v1 binary replay stream, throwing
 * `ReplayDecodeError` on invalid headers, versions, truncation, or NaN/negative-dt frames.
 */
export function decodeReplay(input, options = undefined) {
  const res = tryDecodeReplay(input, options);
  if (!res.ok) throw new ReplayDecodeError(res.errorCode, res.error);
  return res.replay;
}

export class InputReplay {
  constructor({ version = REPLAY_VERSION, seed = 0n, frames = [] } = {}) {
    this.version = version >>> 0;
    this.seed = toSeedBigInt(seed);
    this.frames = frames.map(f => (f instanceof ReplayFrame ? f : new ReplayFrame(f)));
    this.cursor = 0;
  }

  get length() { return this.frames.length; }
  get remaining() { return Math.max(0, this.frames.length - this.cursor); }
  isFinished() { return this.cursor >= this.frames.length; }

  reset() {
    this.cursor = 0;
    return this;
  }

  seek(index) {
    const idx = Math.max(0, Math.min(this.frames.length, index | 0));
    this.cursor = idx;
    return this;
  }

  peek() {
    return this.cursor < this.frames.length ? this.frames[this.cursor] : null;
  }

  nextFrame() {
    if (this.cursor >= this.frames.length) return null;
    return this.frames[this.cursor++];
  }

  toBytes(options = undefined) {
    return encodeReplay(this, options);
  }

  checksum64(options = undefined) {
    return replayChecksum64(this.toBytes(options), options);
  }

  static fromBytes(bytes, options = undefined) {
    return decodeReplay(bytes, options);
  }

  [Symbol.iterator]() {
    return this.frames[Symbol.iterator]();
  }
}

export class InputRecorder {
  constructor(seed = 0n) {
    this.seed = toSeedBigInt(seed);
    this.frames = [];
    this.droppedFrames = 0;
  }

  recordFrame(frame) {
    if (this.frames.length >= MAX_REPLAY_FRAMES) {
      this.droppedFrames++;
      return false;
    }
    this.frames.push(frame instanceof ReplayFrame ? frame.clone() : new ReplayFrame(frame));
    return true;
  }

  finish() {
    const replay = new InputReplay({ version: REPLAY_VERSION, seed: this.seed, frames: this.frames });
    this.frames = [];
    return replay;
  }

  toBytes(options = undefined) {
    return encodeReplay({ seed: this.seed, frames: this.frames }, options);
  }
}

function imageDiffJs(a, b, width, height, channelTolerance, writeDiff, diffOut) {
  const totalPixels = width * height;
  const byteLen = totalPixels * 4;
  let mismatchPixels = 0;
  let maxChannelDelta = 0;
  let sumSqErr = 0;
  const diffRgba = writeDiff
    ? (diffOut && diffOut.byteLength >= byteLen ? diffOut.subarray(0, byteLen) : new Uint8Array(byteLen))
    : null;
  for (let p = 0; p < totalPixels; p++) {
    const o = p * 4;
    const ar = a[o], ag = a[o + 1], ab = a[o + 2], aa = a[o + 3];
    const dr = Math.abs(ar - b[o]);
    const dg = Math.abs(ag - b[o + 1]);
    const db = Math.abs(ab - b[o + 2]);
    const da = Math.abs(aa - b[o + 3]);
    let pmax = dr > dg ? dr : dg;
    if (db > pmax) pmax = db;
    if (da > pmax) pmax = da;
    if (pmax > maxChannelDelta) maxChannelDelta = pmax;
    sumSqErr += dr * dr + dg * dg + db * db + da * da;
    const bad = pmax > channelTolerance;
    if (bad) mismatchPixels++;
    if (diffRgba) {
      if (bad) {
        const g = pmax * 4;
        diffRgba[o] = 255;
        diffRgba[o + 1] = g > 255 ? 255 : g;
        diffRgba[o + 2] = 32;
        diffRgba[o + 3] = 255;
      } else {
        diffRgba[o] = ar >>> 2;
        diffRgba[o + 1] = ag >>> 2;
        diffRgba[o + 2] = ab >>> 2;
        diffRgba[o + 3] = 255;
      }
    }
  }
  const mse = Math.fround(sumSqErr / byteLen);
  const psnrDb = sumSqErr === 0 ? 999 : Math.fround(10 * Math.log10((255 * 255) / (sumSqErr / byteLen)));
  const mismatchRatio = Math.fround(mismatchPixels / totalPixels);
  return { totalPixels, mismatchPixels, maxChannelDelta, mse, psnrDb, mismatchRatio, diffRgba };
}

/**
 * Compares two tightly-packed RGBA8 framebuffers (`width * height * 4` bytes)
 * for deterministic golden-frame visual regression testing. Computes exact
 * `mismatchPixels`, `maxChannelDelta`, `mse`, `psnrDb` (`999` on exact match),
 * `mismatchRatio`, and optional visual `diffRgba`.
 */
export function imageDiff(aInput, bInput, width, height, options = {}) {
  const a = toBytesView(aInput);
  const b = toBytesView(bInput);
  const w = width >>> 0;
  const h = height >>> 0;
  if (!w || !h || w * h > MAX_DIFF_PIXELS) {
    throw new RangeError(`Invalid RGBA8 dimensions: ${width}x${height}`);
  }
  const totalPixels = w * h;
  const byteLen = totalPixels * 4;
  if (a.byteLength < byteLen || b.byteLength < byteLen) {
    throw new RangeError(`RGBA8 buffers require at least ${byteLen} bytes (got ${a.byteLength} and ${b.byteLength})`);
  }
  const channelTolerance = Math.max(0, Math.min(255, (options.channelTolerance ?? 0) | 0));
  const maxMismatchRatio = Number.isFinite(options.maxMismatchRatio) ? options.maxMismatchRatio : 0;
  const minPsnrDb = Number.isFinite(options.minPsnrDb) ? options.minPsnrDb : 0;
  const maxAllowedDelta = Number.isFinite(options.maxAllowedDelta) ? options.maxAllowedDelta : 255;
  const writeDiff = !!(options.writeDiff || options.diffOut);
  const diffOut = options.diffOut ? toBytesView(options.diffOut) : null;
  if (diffOut && diffOut.byteLength < byteLen) {
    throw new RangeError(`diffOut requires at least ${byteLen} bytes`);
  }
  const preferWasm = options.preferWasm !== false;

  let metrics = null;
  const bw = preferWasm ? bloodEngine : null;
  if (bw?.blood_image_diff_rgba8) {
    const imgAligned = (byteLen + 15) & ~15;
    const metricsBytes = 32;
    const diffBytes = writeDiff ? imgAligned : 0;
    metrics = bloodScratch(imgAligned * 2 + metricsBytes + diffBytes + 16, (ptr, wasm) => {
      const aPtr = ptr;
      const bPtr = aPtr + imgAligned;
      const mPtr = bPtr + imgAligned;
      const dPtr = mPtr + metricsBytes;
      new Uint8Array(wasm.memory.buffer, aPtr, byteLen).set(a.subarray(0, byteLen));
      new Uint8Array(wasm.memory.buffer, bPtr, byteLen).set(b.subarray(0, byteLen));
      const ok = wasm.blood_image_diff_rgba8(
        aPtr, byteLen, bPtr, byteLen,
        w, h, channelTolerance >>> 0,
        mPtr, 6,
        writeDiff ? dPtr : mPtr, writeDiff ? byteLen : 0
      );
      if (ok !== 1) return null;
      const f = new Float32Array(wasm.memory.buffer, mPtr, 6);
      let diffRgba = null;
      if (writeDiff) {
        diffRgba = diffOut ? diffOut.subarray(0, byteLen) : new Uint8Array(byteLen);
        diffRgba.set(new Uint8Array(wasm.memory.buffer, dPtr, byteLen), 0);
      }
      return {
        totalPixels: f[0] | 0,
        mismatchPixels: f[1] | 0,
        maxChannelDelta: f[2] | 0,
        mse: f[3],
        psnrDb: f[4],
        mismatchRatio: f[5],
        diffRgba,
      };
    });
  }
  if (!metrics) {
    metrics = imageDiffJs(a, b, w, h, channelTolerance, writeDiff, diffOut);
  }
  const passed =
    metrics.mismatchRatio <= maxMismatchRatio &&
    metrics.psnrDb >= minPsnrDb &&
    metrics.maxChannelDelta <= maxAllowedDelta;
  return {
    width: w,
    height: h,
    totalPixels: metrics.totalPixels,
    mismatchPixels: metrics.mismatchPixels,
    maxChannelDelta: metrics.maxChannelDelta,
    mse: metrics.mse,
    psnrDb: metrics.psnrDb,
    mismatchRatio: metrics.mismatchRatio,
    passed,
    diffRgba: metrics.diffRgba,
  };
}
