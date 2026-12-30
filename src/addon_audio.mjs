// Pure-Blood 5-Codec Audio Mixer, 3D Spatialization, Adaptive Stems, Master/Bus DSP & AudioWorklet
// Runtime (`three-rattle/audio`), backed by standalone zero-import `wasm/threert_audio.wasm`
// (powered by Fletch v0.1.0-beta.18 `pkg/fletch_audio`, MIT).
// Completely decoupled from `three-rattle/core` (adds 0 bytes to core bundles).

export let audioEngine = null;
let compiledAudioModule = null;
let initAudioPromise = null;

const workletRegisteredContexts = new WeakMap();

export const AudioBus = Object.freeze({
  SFX: 0,
  MUSIC: 1,
  AMBIENCE: 2,
});

export const AudioDuckMode = Object.freeze({
  OFF: 0,
  MANUAL: 1,
  AUTO_ON_SFX: 2,
});

export const AudioAttenuation = Object.freeze({
  NONE: 0,
  LINEAR: 1,
  INVERSE: 2,
  EXPONENTIAL: 3,
});

export const AudioEffectKind = Object.freeze({
  NONE: 0,
  GAIN: 1,
  LOW_PASS: 2,
  HIGH_PASS: 3,
  DELAY: 4,
  REVERB: 5,
  CHORUS: 6,
  SOFT_CLIP: 7,
  LOW_PASS_Q: 8,
  HIGH_SHELF: 9,
});

export const AudioWaveKind = Object.freeze({
  SINE: 0,
  SQUARE: 1,
  TRIANGLE: 2,
  SAWTOOTH: 3,
  NOISE: 4,
});

export const AudioSfxPreset = Object.freeze({
  LASER: 0,
  JUMP: 1,
  COIN: 2,
  EXPLOSION: 3,
  POWERUP: 4,
  HIT: 5,
  BLIP: 6,
  ALARM: 7,
});

export const AudioEffect = Object.freeze({
  none: () => ({ kind: AudioEffectKind.NONE, p0: 0, p1: 0, p2: 0 }),
  gain: (gain = 1) => ({ kind: AudioEffectKind.GAIN, p0: gain, p1: 0, p2: 0 }),
  lowPass: (cutoffHz = 2000) => ({ kind: AudioEffectKind.LOW_PASS, p0: cutoffHz, p1: 0, p2: 0 }),
  highPass: (cutoffHz = 120) => ({ kind: AudioEffectKind.HIGH_PASS, p0: cutoffHz, p1: 0, p2: 0 }),
  delay: (delayMs = 250, feedback = 0.35, mix = 0.3) => ({ kind: AudioEffectKind.DELAY, p0: delayMs, p1: feedback, p2: mix }),
  reverb: (roomSize = 0.75, damping = 0.4, mix = 0.3) => ({ kind: AudioEffectKind.REVERB, p0: roomSize, p1: damping, p2: mix }),
  chorus: (rateHz = 1.5, depthMs = 3.0, mix = 0.3) => ({ kind: AudioEffectKind.CHORUS, p0: rateHz, p1: depthMs, p2: mix }),
  softClip: (drive = 2.0) => ({ kind: AudioEffectKind.SOFT_CLIP, p0: drive, p1: 0, p2: 0 }),
  lowPassQ: (cutoffHz = 2000, q = 0.7071) => ({ kind: AudioEffectKind.LOW_PASS_Q, p0: cutoffHz, p1: q, p2: 0 }),
  highShelf: (freqHz = 4000, gainDb = 0) => ({ kind: AudioEffectKind.HIGH_SHELF, p0: freqHz, p1: gainDb, p2: 0 }),
});

export const AUDIO_WORKLET_PROCESSOR_NAME = 'threert-audio-processor';
export const AUDIO_WORKLET_RING_FRAMES = 16384;
export const AUDIO_WORKLET_LOW_WATER_FRAMES = 1024;

// Self-contained AudioWorkletProcessor module adapted from Fletch v0.1.0-beta.18 (MIT):
// 16,384-frame stereo planar ring buffer with 1,024-frame low-water pull notifications.
export const AUDIO_WORKLET_PROCESSOR_SOURCE = `// Stereo ring-buffer AudioWorkletProcessor for streaming three.rt pure-Blood Wasm32 audio.
// Adapted from jonathanperis/fletch@v0.1.0-beta.18 pkg/fletch_web/web/audio_worklet.js (MIT).
const RING_FRAMES = ${AUDIO_WORKLET_RING_FRAMES};
const RING_MASK = RING_FRAMES - 1;
const LOW_WATER_FRAMES = ${AUDIO_WORKLET_LOW_WATER_FRAMES};

class ThreeRtAudioProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.left = new Float32Array(RING_FRAMES);
    this.right = new Float32Array(RING_FRAMES);
    this.readPos = 0;
    this.writePos = 0;
    this.queued = 0;
    this.droppedFrames = 0;
    this.underruns = 0;
    this.needPending = false;
    this.stopped = false;
    this.port.onmessage = (ev) => {
      const msg = ev.data;
      if (!msg || typeof msg !== "object") return;
      if (msg.type === "stop") {
        this.readPos = 0;
        this.writePos = 0;
        this.queued = 0;
        this.needPending = false;
        this.stopped = true;
        this.left = null;
        this.right = null;
        this.port.onmessage = null;
        try { this.port.close(); } catch {}
        return;
      }
      if (msg.type === "clear") {
        this.readPos = 0;
        this.writePos = 0;
        this.queued = 0;
        this.droppedFrames = 0;
        this.underruns = 0;
        this.needPending = false;
        return;
      }
      if (msg.type === "nack") {
        this.needPending = false;
        return;
      }
      if (msg.type === "push" && !this.stopped && this.left && this.right) {
        const l = msg.left;
        const r = msg.right;
        if (!ArrayBuffer.isView(l) || !ArrayBuffer.isView(r) || typeof l.length !== "number" || typeof r.length !== "number") {
          return;
        }
        const req = Math.min(l.length | 0, r.length | 0);
        if (req <= 0) return;
        const space = RING_FRAMES - this.queued;
        const count = Math.min(req, space);
        if (count < req) {
          this.droppedFrames += req - count;
        }
        if (count > 0) {
          const first = Math.min(count, RING_FRAMES - this.writePos);
          this.left.set(l.subarray(0, first), this.writePos);
          this.right.set(r.subarray(0, first), this.writePos);
          const second = count - first;
          if (second > 0) {
            this.left.set(l.subarray(first, count), 0);
            this.right.set(r.subarray(first, count), 0);
          }
          this.writePos = (this.writePos + count) & RING_MASK;
          this.queued += count;
        }
        this.needPending = false;
        if (msg.ack) {
          this.port.postMessage({ type: "ack", queued: this.queued, dropped: this.droppedFrames, underruns: this.underruns });
        }
      }
    };
  }

  process(_inputs, outputs) {
    if (this.stopped || !this.left || !this.right) return false;
    const out = outputs[0];
    if (!out || out.length === 0) return true;
    const outL = out[0];
    const outR = out.length > 1 ? out[1] : null;
    const n = outL.length;
    const take = Math.min(n, this.queued);
    if (take > 0) {
      const first = Math.min(take, RING_FRAMES - this.readPos);
      outL.set(this.left.subarray(this.readPos, this.readPos + first), 0);
      if (outR) outR.set(this.right.subarray(this.readPos, this.readPos + first), 0);
      const second = take - first;
      if (second > 0) {
        outL.set(this.left.subarray(0, second), first);
        if (outR) outR.set(this.right.subarray(0, second), first);
      }
      this.readPos = (this.readPos + take) & RING_MASK;
      this.queued -= take;
    }
    if (take < n) {
      this.underruns += 1;
      outL.fill(0, take);
      if (outR) outR.fill(0, take);
    }
    if (this.queued < LOW_WATER_FRAMES && !this.needPending) {
      this.needPending = true;
      this.port.postMessage({ type: "need", queued: this.queued, dropped: this.droppedFrames, underruns: this.underruns });
    }
    return true;
  }
}

registerProcessor("${AUDIO_WORKLET_PROCESSOR_NAME}", ThreeRtAudioProcessor);
`;

function defaultAudioWasmUrl() {
  return new URL('../wasm/threert_audio.wasm', import.meta.url);
}

function isAudioWasmExports(v) {
  return !!(
    v &&
    typeof v === 'object' &&
    v.memory instanceof WebAssembly.Memory &&
    typeof v.audio_mixer_create === 'function' &&
    typeof v.audio_render_interleaved === 'function'
  );
}

function requireEngine(engine) {
  const w = engine ?? audioEngine;
  if (!isAudioWasmExports(w)) {
    throw new Error('Audio WASM engine is not initialized. Call `await initAudioEngine()` first.');
  }
  return w;
}

function allocSlab(w, bytes) {
  const size = Math.max(16, (bytes + 15) & ~15);
  const ptr = w.blood_alloc(size, 16) >>> 0;
  if (!ptr) throw new Error(`Failed to allocate ${size} bytes in audio WASM`);
  return { ptr, size };
}

function freeSlab(w, slab) {
  if (slab && slab.ptr) {
    w.blood_free(slab.ptr, slab.size);
    slab.ptr = 0;
    slab.size = 0;
  }
}

function ensureSlab(w, slab, bytes) {
  const needed = Math.max(16, (bytes + 15) & ~15);
  if (slab.ptr && slab.size >= needed) return slab;
  freeSlab(w, slab);
  const next = allocSlab(w, needed);
  slab.ptr = next.ptr;
  slab.size = next.size;
  return slab;
}

function withSlabs(w, byteSizes, fn) {
  const slabs = [];
  try {
    for (const sz of byteSizes) slabs.push(sz > 0 ? allocSlab(w, sz) : { ptr: 0, size: 0 });
    return fn(slabs);
  } finally {
    for (let i = slabs.length - 1; i >= 0; i--) freeSlab(w, slabs[i]);
  }
}

function toU8(src) {
  if (src instanceof Uint8Array) return src;
  if (ArrayBuffer.isView(src)) return new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
  if (src instanceof ArrayBuffer) return new Uint8Array(src);
  return Uint8Array.from(src);
}

function toF32(src) {
  if (src instanceof Float32Array) return src;
  return Float32Array.from(src);
}

function vec3XYZ(v, dx = 0, dy = 0, dz = 0) {
  if (!v) return [dx, dy, dz];
  return Array.isArray(v) || ArrayBuffer.isView(v)
    ? [v[0] ?? dx, v[1] ?? dy, v[2] ?? dz]
    : [v.x ?? dx, v.y ?? dy, v.z ?? dz];
}

function parseBus(bus) {
  if (bus == null) return AudioBus.SFX;
  if (typeof bus === 'number') return bus >>> 0;
  const s = String(bus).toLowerCase();
  if (s === 'sfx') return AudioBus.SFX;
  if (s === 'music') return AudioBus.MUSIC;
  if (s === 'ambience' || s === 'ambient') return AudioBus.AMBIENCE;
  return 0xffffffff;
}

function parseDuckMode(mode) {
  if (mode == null) return AudioDuckMode.OFF;
  if (typeof mode === 'number') return mode >>> 0;
  const s = String(mode).toLowerCase();
  if (s === 'off') return AudioDuckMode.OFF;
  if (s === 'manual') return AudioDuckMode.MANUAL;
  if (s === 'auto' || s === 'autoonsfx' || s === 'auto_on_sfx') return AudioDuckMode.AUTO_ON_SFX;
  return 0xffffffff;
}

function parseAttenuation(att) {
  if (att == null) return AudioAttenuation.INVERSE;
  if (typeof att === 'number') return att >>> 0;
  const s = String(att).toLowerCase();
  if (s === 'none') return AudioAttenuation.NONE;
  if (s === 'linear') return AudioAttenuation.LINEAR;
  if (s === 'inverse') return AudioAttenuation.INVERSE;
  if (s === 'exponential' || s === 'exp') return AudioAttenuation.EXPONENTIAL;
  return 0xffffffff;
}

function parseSfxPreset(preset) {
  if (typeof preset === 'number') return preset >>> 0;
  const s = String(preset ?? '').toUpperCase();
  if (s in AudioSfxPreset) return AudioSfxPreset[s];
  return 0xffffffff;
}

function parseWaveKind(wave) {
  if (wave == null) return AudioWaveKind.SQUARE;
  if (typeof wave === 'number') return wave >>> 0;
  const s = String(wave).toUpperCase();
  if (s in AudioWaveKind) return AudioWaveKind[s];
  return 0xffffffff;
}

function parseEffect(effect) {
  if (!effect) return { kind: AudioEffectKind.NONE, p0: 0, p1: 0, p2: 0 };
  if (typeof effect.kind === 'number') {
    return { kind: effect.kind >>> 0, p0: effect.p0 ?? 0, p1: effect.p1 ?? 0, p2: effect.p2 ?? 0 };
  }
  const type = String(effect.type ?? effect.kind ?? 'none').toLowerCase();
  if (type === 'none') return AudioEffect.none();
  if (type === 'gain') return AudioEffect.gain(effect.gain ?? effect.p0 ?? 1);
  if (type === 'lowpass' || type === 'low_pass') return AudioEffect.lowPass(effect.cutoffHz ?? effect.p0 ?? 2000);
  if (type === 'highpass' || type === 'high_pass') return AudioEffect.highPass(effect.cutoffHz ?? effect.p0 ?? 120);
  if (type === 'delay') return AudioEffect.delay(effect.delayMs ?? effect.p0 ?? 250, effect.feedback ?? effect.p1 ?? 0.35, effect.mix ?? effect.p2 ?? 0.3);
  if (type === 'reverb') return AudioEffect.reverb(effect.roomSize ?? effect.p0 ?? 0.75, effect.damping ?? effect.p1 ?? 0.4, effect.mix ?? effect.p2 ?? 0.3);
  if (type === 'chorus') return AudioEffect.chorus(effect.rateHz ?? effect.p0 ?? 1.5, effect.depthMs ?? effect.p1 ?? 3.0, effect.mix ?? effect.p2 ?? 0.3);
  if (type === 'softclip' || type === 'soft_clip') return AudioEffect.softClip(effect.drive ?? effect.p0 ?? 2.0);
  if (type === 'lowpassq' || type === 'low_pass_q') return AudioEffect.lowPassQ(effect.cutoffHz ?? effect.p0 ?? 2000, effect.q ?? effect.p1 ?? 0.7071);
  if (type === 'highshelf' || type === 'high_shelf') return AudioEffect.highShelf(effect.freqHz ?? effect.p0 ?? 4000, effect.gainDb ?? effect.p1 ?? 0);
  return { kind: 0xffffffff, p0: 0, p1: 0, p2: 0 };
}

async function compileAudioWasm(source) {
  if (source instanceof WebAssembly.Module) return source;
  if (source instanceof ArrayBuffer) return WebAssembly.compile(source);
  if (ArrayBuffer.isView(source)) {
    return WebAssembly.compile(source.buffer.slice(source.byteOffset, source.byteOffset + source.byteLength));
  }
  const url = source ?? defaultAudioWasmUrl();
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch audio WASM (${res.status}): ${url}`);
  return WebAssembly.compile(await res.arrayBuffer());
}

export function isAudioReady() {
  return isAudioWasmExports(audioEngine);
}

export function getCompiledAudioModule() {
  return compiledAudioModule;
}

export async function ensureCompiledAudioModule(source) {
  if (compiledAudioModule && source === undefined) return compiledAudioModule;
  try {
    const mod = await compileAudioWasm(source);
    if (source === undefined || !compiledAudioModule) compiledAudioModule = mod;
    return mod;
  } catch {
    return null;
  }
}

export async function initAudioEngine(source, { required = false } = {}) {
  if (source === null) {
    audioEngine = null;
    initAudioPromise = null;
    return null;
  }
  if (isAudioWasmExports(source)) {
    audioEngine = source;
    return audioEngine;
  }
  if (audioEngine && source === undefined) return audioEngine;
  if (initAudioPromise && source === undefined) return initAudioPromise;

  const task = (async () => {
    try {
      const mod = await compileAudioWasm(source);
      compiledAudioModule = mod;
      const instance = await WebAssembly.instantiate(mod, {});
      const exports = instance.exports;
      if (typeof exports.__wasm_call_ctors === 'function') exports.__wasm_call_ctors();
      if (!isAudioWasmExports(exports)) {
        throw new Error('WASM module does not export the three.rt pure-Blood audio ABI');
      }
      audioEngine = exports;
      return exports;
    } catch (err) {
      if (required) throw err;
      return null;
    } finally {
      if (source === undefined) initAudioPromise = null;
    }
  })();

  if (source === undefined) initAudioPromise = task;
  return task;
}

export function getAudioCapabilities(engine = null) {
  const w = requireEngine(engine);
  return {
    maxVoices: w.audio_max_voices() >>> 0,
    maxMusicStreams: w.audio_max_music_streams() >>> 0,
    maxEffectSlots: w.audio_max_effect_slots() >>> 0,
  };
}

export class AudioListener3D {
  constructor(opts = {}) {
    this.position = vec3XYZ(opts.position, 0, 0, 0);
    this.forward = vec3XYZ(opts.forward, 0, 0, -1);
    this.up = vec3XYZ(opts.up, 0, 1, 0);
    this.velocity = vec3XYZ(opts.velocity, 0, 0, 0);
    this.speedOfSound = opts.speedOfSound ?? 343;
  }
}

export class AudioSource3D {
  constructor(opts = {}) {
    this.position = vec3XYZ(opts.position, 0, 0, 0);
    this.velocity = vec3XYZ(opts.velocity, 0, 0, 0);
    this.minDistance = opts.minDistance ?? 1;
    this.maxDistance = opts.maxDistance ?? 50;
    this.rolloff = opts.rolloff ?? 1;
    this.dopplerFactor = opts.dopplerFactor ?? 1;
    this.occlusion = opts.occlusion ?? 0;
    this.attenuation = parseAttenuation(opts.attenuation);
  }
}

export function encodeQoaStereo(sampleRate, stereoPcm, engine = null) {
  const w = requireEngine(engine);
  const f32 = toF32(stereoPcm);
  if (f32.length === 0 || (f32.length & 1) !== 0) {
    throw new RangeError('encodeQoaStereo requires non-empty interleaved stereo Float32 samples (even length)');
  }
  let handle = 0n;
  try {
    handle = withSlabs(w, [f32.byteLength], ([inSlab]) => {
      new Float32Array(w.memory.buffer, inSlab.ptr, f32.length).set(f32);
      return w.audio_qoa_encode_stereo_begin(sampleRate >>> 0, inSlab.ptr, f32.length);
    });
    if (!handle) {
      throw new Error('Failed to encode stereo PCM to QOA');
    }
    const byteLen = w.audio_bytes_len(handle) >>> 0;
    if (!byteLen) {
      throw new Error('QOA encoder returned empty payload');
    }
    return withSlabs(w, [byteLen], ([outSlab]) => {
      const ok = w.audio_bytes_read(handle, outSlab.ptr, byteLen) >>> 0;
      if (ok !== 1) throw new Error('Failed to read encoded QOA bytes');
      return new Uint8Array(w.memory.buffer, outSlab.ptr, byteLen).slice();
    });
  } finally {
    if (handle) w.audio_bytes_destroy(handle);
  }
}

export function deinterleaveStereo(interleaved, outLeft = null, outRight = null, engine = null) {
  const w = requireEngine(engine);
  const src = toF32(interleaved);
  const frames = Math.floor(src.length / 2);
  const left = outLeft instanceof Float32Array ? outLeft : new Float32Array(frames);
  const right = outRight instanceof Float32Array ? outRight : new Float32Array(frames);
  const count = Math.min(frames, left.length, right.length);
  if (count <= 0) return { left, right, frames: 0 };
  const written = withSlabs(w, [count * 8, count * 4, count * 4], ([inS, lS, rS]) => {
    new Float32Array(w.memory.buffer, inS.ptr, count * 2).set(src.subarray(0, count * 2));
    const got = w.audio_deinterleave_stereo(inS.ptr, count * 2, lS.ptr, count, rS.ptr, count, count) >>> 0;
    left.set(new Float32Array(w.memory.buffer, lS.ptr, got));
    right.set(new Float32Array(w.memory.buffer, rS.ptr, got));
    return got;
  });
  return { left, right, frames: written };
}

export function measurePeakRms(stereo, engine = null) {
  const w = requireEngine(engine);
  const src = toF32(stereo);
  if (src.length < 2) return { peakLeft: 0, peakRight: 0, rmsLeft: 0, rmsRight: 0 };
  const evenLen = src.length & ~1;
  return withSlabs(w, [evenLen * 4, 16], ([inS, outS]) => {
    new Float32Array(w.memory.buffer, inS.ptr, evenLen).set(src.subarray(0, evenLen));
    const ok = w.audio_measure_peak_rms(inS.ptr, evenLen, outS.ptr, 4) >>> 0;
    if (ok !== 1) return { peakLeft: 0, peakRight: 0, rmsLeft: 0, rmsRight: 0 };
    const v = new Float32Array(w.memory.buffer, outS.ptr, 4);
    return { peakLeft: v[0], peakRight: v[1], rmsLeft: v[2], rmsRight: v[3] };
  });
}

export function mixGainAccumulate(dstStereo, srcStereo, gain = 1, frames = null, engine = null) {
  const w = requireEngine(engine);
  if (!(dstStereo instanceof Float32Array)) {
    throw new TypeError('mixGainAccumulate requires a writable Float32Array destination');
  }
  const src = toF32(srcStereo);
  const maxFrames = Math.min(Math.floor(dstStereo.length / 2), Math.floor(src.length / 2));
  const count = frames == null ? maxFrames : Math.min(frames >>> 0, maxFrames);
  if (count <= 0) return 0;
  return withSlabs(w, [count * 8, count * 8], ([dstS, srcS]) => {
    new Float32Array(w.memory.buffer, dstS.ptr, count * 2).set(dstStereo.subarray(0, count * 2));
    new Float32Array(w.memory.buffer, srcS.ptr, count * 2).set(src.subarray(0, count * 2));
    const got = w.audio_mix_gain_accumulate(dstS.ptr, count * 2, srcS.ptr, count * 2, gain, count) >>> 0;
    dstStereo.set(new Float32Array(w.memory.buffer, dstS.ptr, got * 2));
    return got;
  });
}

export class AudioMixer {
  constructor(sampleRate = 48000, engine = null) {
    this._w = requireEngine(engine);
    const h = this._w.audio_mixer_create(sampleRate >>> 0);
    if (!h) {
      throw new RangeError(`Failed to create AudioMixer (sampleRate=${sampleRate}; expected 8000..192000)`);
    }
    this.handle = h;
    this.sampleRate = this._w.audio_mixer_sample_rate(h) >>> 0;
    this.maxVoices = this._w.audio_max_voices() >>> 0;
    this.maxMusicStreams = this._w.audio_max_music_streams() >>> 0;
    this.maxEffectSlots = this._w.audio_max_effect_slots() >>> 0;
    this.disposed = false;
    // Grow-only reusable WASM scratch slabs so steady-state rendering performs zero WASM allocs.
    this._infoSlab = allocSlab(this._w, 16);
    this._interleavedSlab = { ptr: 0, size: 0 };
    this._leftSlab = { ptr: 0, size: 0 };
    this._rightSlab = { ptr: 0, size: 0 };
  }

  _requireAlive() {
    if (this.disposed || !this.handle) throw new Error('AudioMixer has been disposed');
  }

  get activeVoiceCount() {
    if (this.disposed || !this.handle) return 0;
    return this._w.audio_mixer_active_voice_count(this.handle) >>> 0;
  }

  _loadEncodedBytes(fnName, bytes) {
    this._requireAlive();
    const u8 = toU8(bytes);
    if (u8.byteLength === 0) return 0;
    return withSlabs(this._w, [u8.byteLength], ([inSlab]) => {
      new Uint8Array(this._w.memory.buffer, inSlab.ptr, u8.byteLength).set(u8);
      return this._w[fnName](this.handle, inSlab.ptr, u8.byteLength) >>> 0;
    });
  }

  loadWav(bytes) { return this._loadEncodedBytes('audio_load_wav', bytes); }
  loadFlac(bytes) { return this._loadEncodedBytes('audio_load_flac', bytes); }
  loadQoa(bytes) { return this._loadEncodedBytes('audio_load_qoa', bytes); }
  loadOgg(bytes) { return this._loadEncodedBytes('audio_load_ogg', bytes); }
  loadMp3(bytes) { return this._loadEncodedBytes('audio_load_mp3', bytes); }

  loadMonoF32(sampleRate, mono) {
    this._requireAlive();
    const f32 = toF32(mono);
    if (f32.length === 0) return 0;
    return withSlabs(this._w, [f32.byteLength], ([inSlab]) => {
      new Float32Array(this._w.memory.buffer, inSlab.ptr, f32.length).set(f32);
      return this._w.audio_load_mono_f32(this.handle, sampleRate >>> 0, inSlab.ptr, f32.length) >>> 0;
    });
  }

  loadStereoF32(sampleRate, stereo) {
    this._requireAlive();
    const f32 = toF32(stereo);
    if (f32.length < 2 || (f32.length & 1) !== 0) return 0;
    return withSlabs(this._w, [f32.byteLength], ([inSlab]) => {
      new Float32Array(this._w.memory.buffer, inSlab.ptr, f32.length).set(f32);
      return this._w.audio_load_stereo_f32(this.handle, sampleRate >>> 0, inSlab.ptr, f32.length) >>> 0;
    });
  }

  loadSine(sampleRate, freqHz, durationSec, gain = 0.5) {
    this._requireAlive();
    return this._w.audio_load_sine(this.handle, sampleRate >>> 0, freqHz, durationSec, gain) >>> 0;
  }

  loadSfxPreset(preset, sampleRate = this.sampleRate) {
    this._requireAlive();
    return this._w.audio_load_sfx_preset(this.handle, sampleRate >>> 0, parseSfxPreset(preset)) >>> 0;
  }

  loadSfxCustom(params = {}, sampleRate = this.sampleRate) {
    this._requireAlive();
    const seed = typeof params.seed === 'bigint' ? params.seed : BigInt(params.seed ?? 1);
    return this._w.audio_load_sfx_custom(
      this.handle,
      sampleRate >>> 0,
      parseWaveKind(params.wave),
      params.freqStart ?? 440,
      params.freqEnd ?? 220,
      params.durationSec ?? 0.25,
      params.attackSec ?? 0.005,
      params.decaySec ?? 0.08,
      params.sustainLevel ?? 0.5,
      params.releaseSec ?? 0.08,
      params.duty ?? 0.5,
      params.vibratoHz ?? 0,
      params.vibratoDepth ?? 0,
      params.volume ?? 0.6,
      seed,
    ) >>> 0;
  }

  isSoundValid(soundId) {
    this._requireAlive();
    return (this._w.audio_sound_is_valid(this.handle, soundId >>> 0) >>> 0) === 1;
  }

  getSoundInfo(soundId) {
    this._requireAlive();
    const ok = this._w.audio_sound_info(this.handle, soundId >>> 0, this._infoSlab.ptr, 2) >>> 0;
    if (ok !== 1) return null;
    const out = new Uint32Array(this._w.memory.buffer, this._infoSlab.ptr, 2);
    return { sampleRate: out[0], frames: out[1] };
  }

  unloadSound(soundId) {
    this._requireAlive();
    return (this._w.audio_unload_sound(this.handle, soundId >>> 0) >>> 0) === 1;
  }

  setMasterVolume(volume) {
    this._requireAlive();
    this._w.audio_set_master_volume(this.handle, volume);
    return this;
  }

  setBusVolume(bus, volume) {
    this._requireAlive();
    this._w.audio_set_bus_volume(this.handle, parseBus(bus), volume);
    return this;
  }

  getBusVolume(bus) {
    this._requireAlive();
    return this._w.audio_get_bus_volume(this.handle, parseBus(bus));
  }

  setBusDucking(bus, mode, duckVolume = 0.25, attackSec = 0.02, releaseSec = 0.25) {
    this._requireAlive();
    this._w.audio_set_bus_ducking(this.handle, parseBus(bus), parseDuckMode(mode), duckVolume, attackSec, releaseSec);
    return this;
  }

  triggerBusDuck(active) {
    this._requireAlive();
    this._w.audio_trigger_bus_duck(this.handle, active ? 1 : 0);
    return this;
  }

  getBusDuckGain() {
    this._requireAlive();
    return this._w.audio_get_bus_duck_gain(this.handle);
  }

  setVoiceStealing(enabled) {
    this._requireAlive();
    this._w.audio_set_voice_stealing(this.handle, enabled ? 1 : 0);
    return this;
  }

  setVoicePriority(voiceIdx, priority) {
    this._requireAlive();
    return (this._w.audio_set_voice_priority(this.handle, voiceIdx | 0, priority | 0) >>> 0) === 1;
  }

  playSound(soundId, opts = {}) {
    this._requireAlive();
    return this._w.audio_play_sound(
      this.handle,
      soundId >>> 0,
      parseBus(opts.bus),
      opts.volume ?? 1,
      opts.pan ?? 0,
      opts.pitch ?? 1,
      opts.looping ? 1 : 0,
      (opts.priority ?? 0) | 0,
    ) | 0;
  }

  playSoundPriority(soundId, priority, opts = {}) {
    return this.playSound(soundId, { ...opts, priority });
  }

  stopVoice(voiceIdx) {
    this._requireAlive();
    return (this._w.audio_stop_voice(this.handle, voiceIdx | 0) >>> 0) === 1;
  }

  stopSound(soundId) {
    this._requireAlive();
    return (this._w.audio_stop_sound(this.handle, soundId >>> 0) >>> 0) === 1;
  }

  stopAll() {
    this._requireAlive();
    this._w.audio_stop_all(this.handle);
    return this;
  }

  pauseVoice(voiceIdx) {
    this._requireAlive();
    return (this._w.audio_pause_voice(this.handle, voiceIdx | 0) >>> 0) === 1;
  }

  resumeVoice(voiceIdx) {
    this._requireAlive();
    return (this._w.audio_resume_voice(this.handle, voiceIdx | 0) >>> 0) === 1;
  }

  isVoicePlaying(voiceIdx) {
    this._requireAlive();
    return (this._w.audio_is_voice_playing(this.handle, voiceIdx | 0) >>> 0) === 1;
  }

  isSoundPlaying(soundId) {
    this._requireAlive();
    return (this._w.audio_is_sound_playing(this.handle, soundId >>> 0) >>> 0) === 1;
  }

  setVoiceVolume(voiceIdx, volume) {
    this._requireAlive();
    return (this._w.audio_set_voice_volume(this.handle, voiceIdx | 0, volume) >>> 0) === 1;
  }

  setVoicePan(voiceIdx, pan) {
    this._requireAlive();
    return (this._w.audio_set_voice_pan(this.handle, voiceIdx | 0, pan) >>> 0) === 1;
  }

  setVoicePitch(voiceIdx, pitch) {
    this._requireAlive();
    return (this._w.audio_set_voice_pitch(this.handle, voiceIdx | 0, pitch) >>> 0) === 1;
  }

  setListener3D(listener = {}) {
    this._requireAlive();
    const [px, py, pz] = vec3XYZ(listener.position, 0, 0, 0);
    const [fx, fy, fz] = vec3XYZ(listener.forward, 0, 0, -1);
    const [ux, uy, uz] = vec3XYZ(listener.up, 0, 1, 0);
    const [vx, vy, vz] = vec3XYZ(listener.velocity, 0, 0, 0);
    const speedOfSound = listener.speedOfSound ?? 343;
    this._w.audio_set_listener_3d(this.handle, px, py, pz, fx, fy, fz, ux, uy, uz, vx, vy, vz, speedOfSound);
    return this;
  }

  playSound3D(soundId, source = {}, opts = {}) {
    this._requireAlive();
    const [px, py, pz] = vec3XYZ(source.position, 0, 0, 0);
    const [vx, vy, vz] = vec3XYZ(source.velocity, 0, 0, 0);
    return this._w.audio_play_sound_3d(
      this.handle,
      soundId >>> 0,
      parseBus(opts.bus),
      opts.volume ?? 1,
      opts.pitch ?? 1,
      opts.looping ? 1 : 0,
      (opts.priority ?? 0) | 0,
      px, py, pz,
      vx, vy, vz,
      source.minDistance ?? 1,
      source.maxDistance ?? 50,
      source.rolloff ?? 1,
      source.dopplerFactor ?? 1,
      source.occlusion ?? 0,
      parseAttenuation(source.attenuation),
    ) | 0;
  }

  playSound3DPriority(soundId, source, priority, opts = {}) {
    return this.playSound3D(soundId, source, { ...opts, priority });
  }

  updateVoice3D(voiceIdx, source = {}) {
    this._requireAlive();
    const [px, py, pz] = vec3XYZ(source.position, 0, 0, 0);
    const [vx, vy, vz] = vec3XYZ(source.velocity, 0, 0, 0);
    return (this._w.audio_update_voice_3d(
      this.handle,
      voiceIdx | 0,
      px, py, pz,
      vx, vy, vz,
      source.minDistance ?? 1,
      source.maxDistance ?? 50,
      source.rolloff ?? 1,
      source.dopplerFactor ?? 1,
      source.occlusion ?? 0,
      parseAttenuation(source.attenuation),
    ) >>> 0) === 1;
  }

  setMasterEffect(slot, effect) {
    this._requireAlive();
    const e = parseEffect(effect);
    return (this._w.audio_set_master_effect(this.handle, slot >>> 0, e.kind, e.p0, e.p1, e.p2) >>> 0) === 1;
  }

  clearMasterEffects() {
    this._requireAlive();
    this._w.audio_clear_master_effects(this.handle);
    return this;
  }

  setBusEffect(bus, slot, effect) {
    this._requireAlive();
    const e = parseEffect(effect);
    return (this._w.audio_set_bus_effect(this.handle, parseBus(bus), slot >>> 0, e.kind, e.p0, e.p1, e.p2) >>> 0) === 1;
  }

  clearBusEffects(bus) {
    this._requireAlive();
    this._w.audio_clear_bus_effects(this.handle, parseBus(bus));
    return this;
  }

  loadMusicWav(bytes) { return this._loadEncodedBytes('audio_load_music_wav', bytes); }
  loadMusicFlac(bytes) { return this._loadEncodedBytes('audio_load_music_flac', bytes); }
  loadMusicQoa(bytes) { return this._loadEncodedBytes('audio_load_music_qoa', bytes); }
  loadMusicOgg(bytes) { return this._loadEncodedBytes('audio_load_music_ogg', bytes); }
  loadMusicMp3(bytes) { return this._loadEncodedBytes('audio_load_music_mp3', bytes); }

  isMusicValid(musicId) {
    this._requireAlive();
    return (this._w.audio_music_is_valid(this.handle, musicId >>> 0) >>> 0) === 1;
  }

  getMusicInfo(musicId) {
    this._requireAlive();
    const ok = this._w.audio_music_info(this.handle, musicId >>> 0, this._infoSlab.ptr, 2) >>> 0;
    if (ok !== 1) return null;
    const out = new Uint32Array(this._w.memory.buffer, this._infoSlab.ptr, 2);
    return { sampleRate: out[0], totalFrames: out[1] };
  }

  unloadMusic(musicId) {
    this._requireAlive();
    return (this._w.audio_unload_music(this.handle, musicId >>> 0) >>> 0) === 1;
  }

  playMusic(musicId) {
    this._requireAlive();
    return (this._w.audio_play_music(this.handle, musicId >>> 0) >>> 0) === 1;
  }

  playMusicSync(musicIds) {
    this._requireAlive();
    const ids = musicIds instanceof Uint32Array ? musicIds : Uint32Array.from(musicIds ?? []);
    if (ids.length === 0) return 0;
    return withSlabs(this._w, [ids.byteLength], ([slab]) => {
      new Uint32Array(this._w.memory.buffer, slab.ptr, ids.length).set(ids);
      return this._w.audio_play_music_sync(this.handle, slab.ptr, ids.length) >>> 0;
    });
  }

  pauseMusic(musicId) {
    this._requireAlive();
    return (this._w.audio_pause_music(this.handle, musicId >>> 0) >>> 0) === 1;
  }

  resumeMusic(musicId) {
    this._requireAlive();
    return (this._w.audio_resume_music(this.handle, musicId >>> 0) >>> 0) === 1;
  }

  stopMusic(musicId) {
    this._requireAlive();
    return (this._w.audio_stop_music(this.handle, musicId >>> 0) >>> 0) === 1;
  }

  setMusicBus(musicId, bus) {
    this._requireAlive();
    return (this._w.audio_set_music_bus(this.handle, musicId >>> 0, parseBus(bus)) >>> 0) === 1;
  }

  setMusicLooping(musicId, looping) {
    this._requireAlive();
    return (this._w.audio_set_music_looping(this.handle, musicId >>> 0, looping ? 1 : 0) >>> 0) === 1;
  }

  setMusicLoopPoints(musicId, startSec, endSec = 0) {
    this._requireAlive();
    return (this._w.audio_set_music_loop_points(this.handle, musicId >>> 0, startSec, endSec) >>> 0) === 1;
  }

  fadeMusic(musicId, targetVolume, durationSec) {
    this._requireAlive();
    return (this._w.audio_fade_music(this.handle, musicId >>> 0, targetVolume, durationSec) >>> 0) === 1;
  }

  crossfadeMusic(fromMusicId, toMusicId, durationSec) {
    this._requireAlive();
    return (this._w.audio_crossfade_music(this.handle, fromMusicId >>> 0, toMusicId >>> 0, durationSec) >>> 0) === 1;
  }

  seekMusic(musicId, seconds) {
    this._requireAlive();
    return (this._w.audio_seek_music(this.handle, musicId >>> 0, seconds) >>> 0) === 1;
  }

  isMusicPlaying(musicId) {
    this._requireAlive();
    return (this._w.audio_is_music_playing(this.handle, musicId >>> 0) >>> 0) === 1;
  }

  setMusicVolume(musicId, volume) {
    this._requireAlive();
    return (this._w.audio_set_music_volume(this.handle, musicId >>> 0, volume) >>> 0) === 1;
  }

  setMusicPitch(musicId, pitch) {
    this._requireAlive();
    return (this._w.audio_set_music_pitch(this.handle, musicId >>> 0, pitch) >>> 0) === 1;
  }

  setMusicPan(musicId, pan) {
    this._requireAlive();
    return (this._w.audio_set_music_pan(this.handle, musicId >>> 0, pan) >>> 0) === 1;
  }

  getMusicTimeLength(musicId) {
    this._requireAlive();
    return this._w.audio_get_music_time_length(this.handle, musicId >>> 0);
  }

  getMusicTimePlayed(musicId) {
    this._requireAlive();
    return this._w.audio_get_music_time_played(this.handle, musicId >>> 0);
  }

  renderInterleaved(outOrFrames) {
    this._requireAlive();
    const out = outOrFrames instanceof Float32Array
      ? outOrFrames
      : new Float32Array(Math.max(0, (outOrFrames | 0) * 2));
    const floats = out.length & ~1;
    if (floats <= 0) return out;
    const slab = ensureSlab(this._w, this._interleavedSlab, floats * 4);
    const renderedFrames = this._w.audio_render_interleaved(this.handle, slab.ptr, floats) >>> 0;
    const renderedFloats = renderedFrames * 2;
    if (renderedFloats > 0) {
      out.set(new Float32Array(this._w.memory.buffer, slab.ptr, renderedFloats));
    }
    if (renderedFloats < out.length) out.fill(0, renderedFloats);
    return out;
  }

  renderPlanar(outLeftOrFrames, outRight = null) {
    this._requireAlive();
    let left;
    let right;
    if (outLeftOrFrames instanceof Float32Array) {
      left = outLeftOrFrames;
      right = outRight instanceof Float32Array ? outRight : new Float32Array(left.length);
    } else {
      const frames = Math.max(0, outLeftOrFrames | 0);
      left = new Float32Array(frames);
      right = new Float32Array(frames);
    }
    const frames = Math.min(left.length, right.length);
    if (frames <= 0) return { left, right, frames: 0 };
    const lSlab = ensureSlab(this._w, this._leftSlab, frames * 4);
    const rSlab = ensureSlab(this._w, this._rightSlab, frames * 4);
    const sSlab = ensureSlab(this._w, this._interleavedSlab, frames * 8);
    const got = this._w.audio_render_planar(
      this.handle,
      lSlab.ptr, frames,
      rSlab.ptr, frames,
      sSlab.ptr, frames * 2,
    ) >>> 0;
    if (got > 0) {
      left.set(new Float32Array(this._w.memory.buffer, lSlab.ptr, got));
      right.set(new Float32Array(this._w.memory.buffer, rSlab.ptr, got));
    }
    if (got < left.length) left.fill(0, got);
    if (got < right.length) right.fill(0, got);
    return { left, right, frames: got };
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    freeSlab(this._w, this._infoSlab);
    freeSlab(this._w, this._interleavedSlab);
    freeSlab(this._w, this._leftSlab);
    freeSlab(this._w, this._rightSlab);
    if (this.handle) {
      this._w.audio_mixer_destroy(this.handle);
      this.handle = 0n;
    }
  }
}

// Mirror of the AudioWorkletProcessor's 16,384-frame stereo planar ring + 1,024-frame low-water mark
// for deterministic offline/Node playback and unit testing without a DOM AudioContext.
export class AudioWorkletRingBuffer {
  constructor(capacityFrames = AUDIO_WORKLET_RING_FRAMES, lowWaterFrames = AUDIO_WORKLET_LOW_WATER_FRAMES) {
    let cap = 1;
    while (cap < Math.max(256, capacityFrames | 0)) cap <<= 1;
    this.capacityFrames = cap;
    this.mask = cap - 1;
    this.lowWaterFrames = Math.min(cap, Math.max(128, lowWaterFrames | 0));
    this.left = new Float32Array(cap);
    this.right = new Float32Array(cap);
    this.readPos = 0;
    this.writePos = 0;
    this.queued = 0;
    this.droppedFrames = 0;
    this.underruns = 0;
  }

  get needsData() {
    return this.queued < this.lowWaterFrames;
  }

  clear() {
    this.readPos = 0;
    this.writePos = 0;
    this.queued = 0;
    this.droppedFrames = 0;
    this.underruns = 0;
  }

  push(left, right) {
    const req = Math.min(left?.length | 0, right?.length | 0);
    if (req <= 0) return 0;
    const space = this.capacityFrames - this.queued;
    const count = Math.min(req, space);
    if (count < req) this.droppedFrames += req - count;
    if (count > 0) {
      const first = Math.min(count, this.capacityFrames - this.writePos);
      this.left.set(left.subarray(0, first), this.writePos);
      this.right.set(right.subarray(0, first), this.writePos);
      const second = count - first;
      if (second > 0) {
        this.left.set(left.subarray(first, count), 0);
        this.right.set(right.subarray(first, count), 0);
      }
      this.writePos = (this.writePos + count) & this.mask;
      this.queued += count;
    }
    return count;
  }

  process(outLeft, outRight = null) {
    const n = outLeft.length;
    const take = Math.min(n, this.queued);
    if (take > 0) {
      const first = Math.min(take, this.capacityFrames - this.readPos);
      outLeft.set(this.left.subarray(this.readPos, this.readPos + first), 0);
      if (outRight) outRight.set(this.right.subarray(this.readPos, this.readPos + first), 0);
      const second = take - first;
      if (second > 0) {
        outLeft.set(this.left.subarray(0, second), first);
        if (outRight) outRight.set(this.right.subarray(0, second), first);
      }
      this.readPos = (this.readPos + take) & this.mask;
      this.queued -= take;
    }
    if (take < n) {
      this.underruns += 1;
      outLeft.fill(0, take);
      if (outRight) outRight.fill(0, take);
    }
    return take;
  }
}

export class AudioWorkletStreamer {
  constructor(mixer, {
    mode = 'offline',
    node = null,
    audioContext = null,
    chunkFrames = 512,
    lowWaterFrames = AUDIO_WORKLET_LOW_WATER_FRAMES,
    ringFrames = AUDIO_WORKLET_RING_FRAMES,
  } = {}) {
    this.mixer = mixer;
    this.mode = mode;
    this.node = node;
    this.audioContext = audioContext;
    this.chunkFrames = Math.max(128, chunkFrames | 0);
    this.lowWaterFrames = Math.max(128, lowWaterFrames | 0);
    this.ring = mode === 'offline' ? new AudioWorkletRingBuffer(ringFrames, this.lowWaterFrames) : null;
    this.queuedFrames = 0;
    this.droppedFrames = 0;
    this.underruns = 0;
    this.disposed = false;
    this._scratchL = new Float32Array(this.chunkFrames);
    this._scratchR = new Float32Array(this.chunkFrames);

    if (this.mode === 'worklet' && this.node?.port) {
      this.node.port.onmessage = (ev) => {
        const msg = ev?.data;
        if (!msg || typeof msg !== 'object') return;
        if (typeof msg.queued === 'number') this.queuedFrames = msg.queued;
        if (typeof msg.dropped === 'number') this.droppedFrames = msg.dropped;
        if (typeof msg.underruns === 'number') this.underruns = msg.underruns;
        if (msg.type === 'need' && !this.disposed && !this.mixer.disposed) {
          this.pump(Math.max(this.chunkFrames, this.lowWaterFrames));
        }
      };
    }
  }

  pump(frames = this.chunkFrames) {
    if (this.disposed || this.mixer.disposed) return 0;
    let remaining = Math.max(0, frames | 0);
    let totalPushed = 0;
    while (remaining > 0) {
      const n = Math.min(remaining, this.chunkFrames);
      if (this.mode === 'worklet' && this.node?.port) {
        const left = new Float32Array(n);
        const right = new Float32Array(n);
        const { frames: rendered } = this.mixer.renderPlanar(left, right);
        if (rendered <= 0) break;
        const lBuf = rendered === n ? left : left.slice(0, rendered);
        const rBuf = rendered === n ? right : right.slice(0, rendered);
        this.node.port.postMessage(
          { type: 'push', left: lBuf, right: rBuf, ack: remaining <= n },
          [lBuf.buffer, rBuf.buffer],
        );
        this.queuedFrames = Math.min(AUDIO_WORKLET_RING_FRAMES, this.queuedFrames + rendered);
        totalPushed += rendered;
      } else if (this.ring) {
        const lView = n === this.chunkFrames ? this._scratchL : this._scratchL.subarray(0, n);
        const rView = n === this.chunkFrames ? this._scratchR : this._scratchR.subarray(0, n);
        const { frames: rendered } = this.mixer.renderPlanar(lView, rView);
        if (rendered <= 0) break;
        const pushed = this.ring.push(lView.subarray(0, rendered), rView.subarray(0, rendered));
        this.queuedFrames = this.ring.queued;
        this.droppedFrames = this.ring.droppedFrames;
        this.underruns = this.ring.underruns;
        totalPushed += pushed;
        if (pushed < rendered) break;
      } else {
        break;
      }
      remaining -= n;
    }
    return totalPushed;
  }

  readPlanar(outLeft, outRight) {
    if (this.disposed) return 0;
    if (!this.ring) {
      return this.mixer.renderPlanar(outLeft, outRight).frames;
    }
    if (this.ring.queued < outLeft.length) {
      const deficit = Math.max(outLeft.length - this.ring.queued, this.lowWaterFrames);
      this.pump(deficit);
    }
    const got = this.ring.process(outLeft, outRight);
    if (this.ring.needsData && !this.mixer.disposed) {
      this.pump(this.lowWaterFrames);
    }
    this.queuedFrames = this.ring.queued;
    this.droppedFrames = this.ring.droppedFrames;
    this.underruns = this.ring.underruns;
    return got;
  }

  readInterleaved(outOrFrames) {
    const out = outOrFrames instanceof Float32Array
      ? outOrFrames
      : new Float32Array(Math.max(0, (outOrFrames | 0) * 2));
    const frames = Math.floor(out.length / 2);
    if (frames <= 0 || this.disposed) return out;
    if (!this.ring) {
      return this.mixer.renderInterleaved(out);
    }
    const left = new Float32Array(frames);
    const right = new Float32Array(frames);
    this.readPlanar(left, right);
    for (let i = 0; i < frames; i++) {
      out[i * 2] = left[i];
      out[i * 2 + 1] = right[i];
    }
    return out;
  }

  clear() {
    if (this.disposed) return;
    if (this.mode === 'worklet' && this.node?.port) {
      this.node.port.postMessage({ type: 'clear' });
    }
    if (this.ring) this.ring.clear();
    this.queuedFrames = 0;
    this.droppedFrames = 0;
    this.underruns = 0;
  }

  connect(destination) {
    if (this.node && typeof this.node.connect === 'function') {
      this.node.connect(destination ?? this.audioContext?.destination);
    }
    return this;
  }

  disconnect() {
    if (this.node && typeof this.node.disconnect === 'function') {
      this.node.disconnect();
    }
    return this;
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    if (this.mode === 'worklet' && this.node) {
      try { this.node.port?.postMessage({ type: 'stop' }); } catch {}
      try { this.node.disconnect(); } catch {}
      if (this.node.port) this.node.port.onmessage = null;
      this.node = null;
    }
    if (this.ring) this.ring.clear();
  }
}

export async function createAudioWorkletStreamer(mixer, opts = {}) {
  const {
    audioContext = null,
    workletNodeCtor = globalThis.AudioWorkletNode,
    offline = false,
    chunkFrames = 512,
    primeFrames = 2048,
    lowWaterFrames = AUDIO_WORKLET_LOW_WATER_FRAMES,
    ringFrames = AUDIO_WORKLET_RING_FRAMES,
    autoConnect = true,
  } = opts;

  const canWorklet = !offline &&
    audioContext &&
    audioContext.audioWorklet &&
    typeof audioContext.audioWorklet.addModule === 'function' &&
    typeof workletNodeCtor === 'function';

  if (canWorklet) {
    let regPromise = workletRegisteredContexts.get(audioContext);
    if (!regPromise) {
      regPromise = (async () => {
        if (typeof Blob === 'function' && typeof URL !== 'undefined' && typeof URL.createObjectURL === 'function') {
          const blob = new Blob([AUDIO_WORKLET_PROCESSOR_SOURCE], { type: 'application/javascript' });
          const blobUrl = URL.createObjectURL(blob);
          try {
            await audioContext.audioWorklet.addModule(blobUrl);
          } finally {
            URL.revokeObjectURL(blobUrl);
          }
        } else {
          const dataUrl = `data:application/javascript;base64,${btoa(AUDIO_WORKLET_PROCESSOR_SOURCE)}`;
          await audioContext.audioWorklet.addModule(dataUrl);
        }
      })();
      workletRegisteredContexts.set(audioContext, regPromise);
    }
    await regPromise;
    const node = new workletNodeCtor(audioContext, AUDIO_WORKLET_PROCESSOR_NAME, {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [2],
    });
    const streamer = new AudioWorkletStreamer(mixer, {
      mode: 'worklet',
      node,
      audioContext,
      chunkFrames,
      lowWaterFrames,
      ringFrames,
    });
    if (primeFrames > 0) streamer.pump(primeFrames);
    if (autoConnect && audioContext.destination) streamer.connect(audioContext.destination);
    return streamer;
  }

  const streamer = new AudioWorkletStreamer(mixer, {
    mode: 'offline',
    chunkFrames,
    lowWaterFrames,
    ringFrames,
  });
  if (primeFrames > 0) streamer.pump(primeFrames);
  return streamer;
}
