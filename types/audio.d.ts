export interface AudioWasmExports {
  memory: WebAssembly.Memory;
  blood_alloc(bytes: number, align: number): number;
  blood_free(ptr: number, bytes: number): void;
  __wasm_call_ctors?: () => void;
  __blood_last_trap_ptr?: () => number;

  audio_max_voices(): number;
  audio_max_music_streams(): number;
  audio_max_effect_slots(): number;
  audio_mixer_create(sampleRate: number): bigint;
  audio_mixer_destroy(mixer: bigint): number;
  audio_mixer_sample_rate(mixer: bigint): number;
  audio_mixer_active_voice_count(mixer: bigint): number;

  audio_load_wav(mixer: bigint, ptr: number, len: number): number;
  audio_load_flac(mixer: bigint, ptr: number, len: number): number;
  audio_load_qoa(mixer: bigint, ptr: number, len: number): number;
  audio_load_ogg(mixer: bigint, ptr: number, len: number): number;
  audio_load_mp3(mixer: bigint, ptr: number, len: number): number;
  audio_sound_is_valid(mixer: bigint, sound: number): number;
  audio_sound_info(mixer: bigint, sound: number, outPtr: number, outLen: number): number;
  audio_unload_sound(mixer: bigint, sound: number): number;
  audio_load_mono_f32(mixer: bigint, sampleRate: number, ptr: number, len: number): number;
  audio_load_stereo_f32(mixer: bigint, sampleRate: number, ptr: number, len: number): number;
  audio_load_sine(mixer: bigint, sampleRate: number, freqHz: number, durationSec: number, gain: number): number;
  audio_load_sfx_preset(mixer: bigint, sampleRate: number, presetId: number): number;
  audio_load_sfx_custom(
    mixer: bigint, sampleRate: number, waveId: number,
    freqStart: number, freqEnd: number, durationSec: number,
    attackSec: number, decaySec: number, sustainLevel: number, releaseSec: number,
    duty: number, vibratoHz: number, vibratoDepth: number, volume: number, seed: bigint,
  ): number;

  audio_qoa_encode_stereo_begin(sampleRate: number, ptr: number, len: number): bigint;
  audio_bytes_len(handle: bigint): number;
  audio_bytes_read(handle: bigint, outPtr: number, outLen: number): number;
  audio_bytes_destroy(handle: bigint): number;

  audio_set_master_volume(mixer: bigint, volume: number): number;
  audio_set_bus_volume(mixer: bigint, bus: number, volume: number): number;
  audio_get_bus_volume(mixer: bigint, bus: number): number;
  audio_set_bus_ducking(mixer: bigint, bus: number, mode: number, duckVolume: number, attackSec: number, releaseSec: number): number;
  audio_trigger_bus_duck(mixer: bigint, active: number): number;
  audio_get_bus_duck_gain(mixer: bigint): number;
  audio_set_voice_stealing(mixer: bigint, enabled: number): number;
  audio_set_voice_priority(mixer: bigint, voiceIdx: number, priority: number): number;

  audio_play_sound(mixer: bigint, sound: number, bus: number, volume: number, pan: number, pitch: number, looping: number, priority: number): number;
  audio_stop_voice(mixer: bigint, voiceIdx: number): number;
  audio_stop_sound(mixer: bigint, sound: number): number;
  audio_stop_all(mixer: bigint): number;
  audio_pause_voice(mixer: bigint, voiceIdx: number): number;
  audio_resume_voice(mixer: bigint, voiceIdx: number): number;
  audio_is_voice_playing(mixer: bigint, voiceIdx: number): number;
  audio_is_sound_playing(mixer: bigint, sound: number): number;
  audio_set_voice_volume(mixer: bigint, voiceIdx: number, volume: number): number;
  audio_set_voice_pan(mixer: bigint, voiceIdx: number, pan: number): number;
  audio_set_voice_pitch(mixer: bigint, voiceIdx: number, pitch: number): number;

  audio_set_listener_3d(
    mixer: bigint,
    px: number, py: number, pz: number,
    fx: number, fy: number, fz: number,
    ux: number, uy: number, uz: number,
    vx: number, vy: number, vz: number,
    speedOfSound: number,
  ): number;
  audio_play_sound_3d(
    mixer: bigint, sound: number, bus: number, volume: number, pitch: number, looping: number, priority: number,
    px: number, py: number, pz: number,
    vx: number, vy: number, vz: number,
    minDist: number, maxDist: number, rolloff: number, doppler: number, occlusion: number, attenModel: number,
  ): number;
  audio_update_voice_3d(
    mixer: bigint, voiceIdx: number,
    px: number, py: number, pz: number,
    vx: number, vy: number, vz: number,
    minDist: number, maxDist: number, rolloff: number, doppler: number, occlusion: number, attenModel: number,
  ): number;

  audio_set_master_effect(mixer: bigint, slot: number, kind: number, p0: number, p1: number, p2: number): number;
  audio_clear_master_effects(mixer: bigint): number;
  audio_set_bus_effect(mixer: bigint, bus: number, slot: number, kind: number, p0: number, p1: number, p2: number): number;
  audio_clear_bus_effects(mixer: bigint, bus: number): number;

  audio_load_music_wav(mixer: bigint, ptr: number, len: number): number;
  audio_load_music_flac(mixer: bigint, ptr: number, len: number): number;
  audio_load_music_qoa(mixer: bigint, ptr: number, len: number): number;
  audio_load_music_ogg(mixer: bigint, ptr: number, len: number): number;
  audio_load_music_mp3(mixer: bigint, ptr: number, len: number): number;
  audio_music_is_valid(mixer: bigint, music: number): number;
  audio_music_info(mixer: bigint, music: number, outPtr: number, outLen: number): number;
  audio_unload_music(mixer: bigint, music: number): number;
  audio_play_music(mixer: bigint, music: number): number;
  audio_play_music_sync(mixer: bigint, idsPtr: number, idsLen: number): number;
  audio_pause_music(mixer: bigint, music: number): number;
  audio_resume_music(mixer: bigint, music: number): number;
  audio_stop_music(mixer: bigint, music: number): number;
  audio_set_music_bus(mixer: bigint, music: number, bus: number): number;
  audio_set_music_looping(mixer: bigint, music: number, looping: number): number;
  audio_set_music_loop_points(mixer: bigint, music: number, startSec: number, endSec: number): number;
  audio_fade_music(mixer: bigint, music: number, targetVolume: number, durationSec: number): number;
  audio_crossfade_music(mixer: bigint, fromMusic: number, toMusic: number, durationSec: number): number;
  audio_seek_music(mixer: bigint, music: number, seconds: number): number;
  audio_is_music_playing(mixer: bigint, music: number): number;
  audio_set_music_volume(mixer: bigint, music: number, volume: number): number;
  audio_set_music_pitch(mixer: bigint, music: number, pitch: number): number;
  audio_set_music_pan(mixer: bigint, music: number, pan: number): number;
  audio_get_music_time_length(mixer: bigint, music: number): number;
  audio_get_music_time_played(mixer: bigint, music: number): number;

  audio_render_interleaved(mixer: bigint, outPtr: number, outLen: number): number;
  audio_render_planar(mixer: bigint, lPtr: number, lLen: number, rPtr: number, rLen: number, sPtr: number, sLen: number): number;
  audio_deinterleave_stereo(inPtr: number, inLen: number, lPtr: number, lLen: number, rPtr: number, rLen: number, frames: number): number;
  audio_measure_peak_rms(inPtr: number, inLen: number, outPtr: number, outLen: number): number;
  audio_mix_gain_accumulate(dstPtr: number, dstLen: number, srcPtr: number, srcLen: number, gain: number, frames: number): number;
  [symbol: string]: WebAssembly.ExportValue | undefined;
}

export type AudioWasmSource = RequestInfo | URL | WebAssembly.Module | ArrayBuffer | ArrayBufferView | AudioWasmExports;
export type AudioBytesInput = Uint8Array | ArrayBuffer | ArrayBufferView | ArrayLike<number>;
export type AudioVec3Like = { x: number; y: number; z: number } | ArrayLike<number>;
export type AudioBusInput = number | 'sfx' | 'music' | 'ambience' | 'ambient';
export type AudioDuckModeInput = number | 'off' | 'manual' | 'auto' | 'autoOnSfx' | 'auto_on_sfx';
export type AudioAttenuationInput = number | 'none' | 'linear' | 'inverse' | 'exponential' | 'exp';
export type AudioSfxPresetInput = number | keyof typeof AudioSfxPreset | Lowercase<keyof typeof AudioSfxPreset>;
export type AudioWaveKindInput = number | keyof typeof AudioWaveKind | Lowercase<keyof typeof AudioWaveKind>;

export interface AudioEffectSpec {
  kind: number;
  p0: number;
  p1: number;
  p2: number;
}

export type AudioEffectInput =
  | AudioEffectSpec
  | { type: 'none' }
  | { type: 'gain'; gain?: number }
  | { type: 'lowPass' | 'low_pass'; cutoffHz?: number }
  | { type: 'highPass' | 'high_pass'; cutoffHz?: number }
  | { type: 'delay'; delayMs?: number; feedback?: number; mix?: number }
  | { type: 'reverb'; roomSize?: number; damping?: number; mix?: number }
  | { type: 'chorus'; rateHz?: number; depthMs?: number; mix?: number }
  | { type: 'softClip' | 'soft_clip'; drive?: number }
  | { type: 'lowPassQ' | 'low_pass_q'; cutoffHz?: number; q?: number }
  | { type: 'highShelf' | 'high_shelf'; freqHz?: number; gainDb?: number };

export interface AudioCapabilities {
  maxVoices: number;
  maxMusicStreams: number;
  maxEffectSlots: number;
}

export interface AudioSoundInfo {
  sampleRate: number;
  frames: number;
}

export interface AudioMusicInfo {
  sampleRate: number;
  totalFrames: number;
}

export interface AudioPeakRms {
  peakLeft: number;
  peakRight: number;
  rmsLeft: number;
  rmsRight: number;
}

export interface AudioPlanarResult {
  left: Float32Array;
  right: Float32Array;
  frames: number;
}

export interface AudioListener3DOptions {
  position?: AudioVec3Like;
  forward?: AudioVec3Like;
  up?: AudioVec3Like;
  velocity?: AudioVec3Like;
  speedOfSound?: number;
}

export interface AudioSource3DOptions {
  position?: AudioVec3Like;
  velocity?: AudioVec3Like;
  minDistance?: number;
  maxDistance?: number;
  rolloff?: number;
  dopplerFactor?: number;
  occlusion?: number;
  attenuation?: AudioAttenuationInput;
}

export interface AudioSfxCustomParams {
  wave?: AudioWaveKindInput;
  freqStart?: number;
  freqEnd?: number;
  durationSec?: number;
  attackSec?: number;
  decaySec?: number;
  sustainLevel?: number;
  releaseSec?: number;
  duty?: number;
  vibratoHz?: number;
  vibratoDepth?: number;
  volume?: number;
  seed?: number | bigint;
}

export interface PlaySoundOptions {
  bus?: AudioBusInput;
  volume?: number;
  pan?: number;
  pitch?: number;
  looping?: boolean;
  priority?: number;
}

export interface PlaySound3DOptions {
  bus?: AudioBusInput;
  volume?: number;
  pitch?: number;
  looping?: boolean;
  priority?: number;
}

export interface AudioWorkletStreamerOptions {
  audioContext?: {
    audioWorklet?: { addModule(url: string): Promise<void> };
    destination?: unknown;
  } | null;
  workletNodeCtor?: new (context: unknown, name: string, options?: Record<string, unknown>) => {
    port?: {
      onmessage: ((ev: { data: unknown }) => void) | null;
      postMessage(msg: unknown, transfer?: Transferable[]): void;
    };
    connect?(destination?: unknown): unknown;
    disconnect?(): void;
  };
  offline?: boolean;
  chunkFrames?: number;
  primeFrames?: number;
  lowWaterFrames?: number;
  ringFrames?: number;
  autoConnect?: boolean;
}

export declare let audioEngine: AudioWasmExports | null;

export declare const AudioBus: Readonly<{
  SFX: 0;
  MUSIC: 1;
  AMBIENCE: 2;
}>;

export declare const AudioDuckMode: Readonly<{
  OFF: 0;
  MANUAL: 1;
  AUTO_ON_SFX: 2;
}>;

export declare const AudioAttenuation: Readonly<{
  NONE: 0;
  LINEAR: 1;
  INVERSE: 2;
  EXPONENTIAL: 3;
}>;

export declare const AudioEffectKind: Readonly<{
  NONE: 0;
  GAIN: 1;
  LOW_PASS: 2;
  HIGH_PASS: 3;
  DELAY: 4;
  REVERB: 5;
  CHORUS: 6;
  SOFT_CLIP: 7;
  LOW_PASS_Q: 8;
  HIGH_SHELF: 9;
}>;

export declare const AudioWaveKind: Readonly<{
  SINE: 0;
  SQUARE: 1;
  TRIANGLE: 2;
  SAWTOOTH: 3;
  NOISE: 4;
}>;

export declare const AudioSfxPreset: Readonly<{
  LASER: 0;
  JUMP: 1;
  COIN: 2;
  EXPLOSION: 3;
  POWERUP: 4;
  HIT: 5;
  BLIP: 6;
  ALARM: 7;
}>;

export declare const AudioEffect: Readonly<{
  none(): AudioEffectSpec;
  gain(gain?: number): AudioEffectSpec;
  lowPass(cutoffHz?: number): AudioEffectSpec;
  highPass(cutoffHz?: number): AudioEffectSpec;
  delay(delayMs?: number, feedback?: number, mix?: number): AudioEffectSpec;
  reverb(roomSize?: number, damping?: number, mix?: number): AudioEffectSpec;
  chorus(rateHz?: number, depthMs?: number, mix?: number): AudioEffectSpec;
  softClip(drive?: number): AudioEffectSpec;
  lowPassQ(cutoffHz?: number, q?: number): AudioEffectSpec;
  highShelf(freqHz?: number, gainDb?: number): AudioEffectSpec;
}>;

export declare const AUDIO_WORKLET_PROCESSOR_NAME: 'threert-audio-processor';
export declare const AUDIO_WORKLET_RING_FRAMES: 16384;
export declare const AUDIO_WORKLET_LOW_WATER_FRAMES: 1024;
export declare const AUDIO_WORKLET_PROCESSOR_SOURCE: string;

export declare class AudioListener3D {
  position: [number, number, number];
  forward: [number, number, number];
  up: [number, number, number];
  velocity: [number, number, number];
  speedOfSound: number;
  constructor(opts?: AudioListener3DOptions);
}

export declare class AudioSource3D {
  position: [number, number, number];
  velocity: [number, number, number];
  minDistance: number;
  maxDistance: number;
  rolloff: number;
  dopplerFactor: number;
  occlusion: number;
  attenuation: number;
  constructor(opts?: AudioSource3DOptions);
}

export declare class AudioMixer {
  handle: bigint;
  readonly sampleRate: number;
  readonly maxVoices: number;
  readonly maxMusicStreams: number;
  readonly maxEffectSlots: number;
  readonly activeVoiceCount: number;
  disposed: boolean;

  constructor(sampleRate?: number, engine?: AudioWasmExports | null);

  loadWav(bytes: AudioBytesInput): number;
  loadFlac(bytes: AudioBytesInput): number;
  loadQoa(bytes: AudioBytesInput): number;
  loadOgg(bytes: AudioBytesInput): number;
  loadMp3(bytes: AudioBytesInput): number;
  loadMonoF32(sampleRate: number, mono: Float32Array | ArrayLike<number>): number;
  loadStereoF32(sampleRate: number, stereo: Float32Array | ArrayLike<number>): number;
  loadSine(sampleRate: number, freqHz: number, durationSec: number, gain?: number): number;
  loadSfxPreset(preset: AudioSfxPresetInput, sampleRate?: number): number;
  loadSfxCustom(params?: AudioSfxCustomParams, sampleRate?: number): number;
  isSoundValid(soundId: number): boolean;
  getSoundInfo(soundId: number): AudioSoundInfo | null;
  unloadSound(soundId: number): boolean;

  setMasterVolume(volume: number): this;
  setBusVolume(bus: AudioBusInput, volume: number): this;
  getBusVolume(bus: AudioBusInput): number;
  setBusDucking(bus: AudioBusInput, mode: AudioDuckModeInput, duckVolume?: number, attackSec?: number, releaseSec?: number): this;
  triggerBusDuck(active: boolean): this;
  getBusDuckGain(): number;
  setVoiceStealing(enabled: boolean): this;
  setVoicePriority(voiceIdx: number, priority: number): boolean;

  playSound(soundId: number, opts?: PlaySoundOptions): number;
  playSoundPriority(soundId: number, priority: number, opts?: Omit<PlaySoundOptions, 'priority'>): number;
  stopVoice(voiceIdx: number): boolean;
  stopSound(soundId: number): boolean;
  stopAll(): this;
  pauseVoice(voiceIdx: number): boolean;
  resumeVoice(voiceIdx: number): boolean;
  isVoicePlaying(voiceIdx: number): boolean;
  isSoundPlaying(soundId: number): boolean;
  setVoiceVolume(voiceIdx: number, volume: number): boolean;
  setVoicePan(voiceIdx: number, pan: number): boolean;
  setVoicePitch(voiceIdx: number, pitch: number): boolean;

  setListener3D(listener?: AudioListener3DOptions): this;
  playSound3D(soundId: number, source?: AudioSource3DOptions, opts?: PlaySound3DOptions): number;
  playSound3DPriority(soundId: number, source: AudioSource3DOptions, priority: number, opts?: Omit<PlaySound3DOptions, 'priority'>): number;
  updateVoice3D(voiceIdx: number, source?: AudioSource3DOptions): boolean;

  setMasterEffect(slot: number, effect: AudioEffectInput | null): boolean;
  clearMasterEffects(): this;
  setBusEffect(bus: AudioBusInput, slot: number, effect: AudioEffectInput | null): boolean;
  clearBusEffects(bus: AudioBusInput): this;

  loadMusicWav(bytes: AudioBytesInput): number;
  loadMusicFlac(bytes: AudioBytesInput): number;
  loadMusicQoa(bytes: AudioBytesInput): number;
  loadMusicOgg(bytes: AudioBytesInput): number;
  loadMusicMp3(bytes: AudioBytesInput): number;
  isMusicValid(musicId: number): boolean;
  getMusicInfo(musicId: number): AudioMusicInfo | null;
  unloadMusic(musicId: number): boolean;
  playMusic(musicId: number): boolean;
  playMusicSync(musicIds: Uint32Array | ArrayLike<number>): number;
  pauseMusic(musicId: number): boolean;
  resumeMusic(musicId: number): boolean;
  stopMusic(musicId: number): boolean;
  setMusicBus(musicId: number, bus: AudioBusInput): boolean;
  setMusicLooping(musicId: number, looping: boolean): boolean;
  setMusicLoopPoints(musicId: number, startSec: number, endSec?: number): boolean;
  fadeMusic(musicId: number, targetVolume: number, durationSec: number): boolean;
  crossfadeMusic(fromMusicId: number, toMusicId: number, durationSec: number): boolean;
  seekMusic(musicId: number, seconds: number): boolean;
  isMusicPlaying(musicId: number): boolean;
  setMusicVolume(musicId: number, volume: number): boolean;
  setMusicPitch(musicId: number, pitch: number): boolean;
  setMusicPan(musicId: number, pan: number): boolean;
  getMusicTimeLength(musicId: number): number;
  getMusicTimePlayed(musicId: number): number;

  renderInterleaved(outOrFrames: Float32Array | number): Float32Array;
  renderPlanar(outLeftOrFrames: Float32Array | number, outRight?: Float32Array | null): AudioPlanarResult;
  dispose(): void;
}

export declare class AudioWorkletRingBuffer {
  readonly capacityFrames: number;
  readonly mask: number;
  readonly lowWaterFrames: number;
  left: Float32Array;
  right: Float32Array;
  readPos: number;
  writePos: number;
  queued: number;
  droppedFrames: number;
  underruns: number;
  readonly needsData: boolean;

  constructor(capacityFrames?: number, lowWaterFrames?: number);
  clear(): void;
  push(left: Float32Array, right: Float32Array): number;
  process(outLeft: Float32Array, outRight?: Float32Array | null): number;
}

export declare class AudioWorkletStreamer {
  readonly mixer: AudioMixer;
  readonly mode: 'worklet' | 'offline';
  node: unknown;
  audioContext: unknown;
  readonly chunkFrames: number;
  readonly lowWaterFrames: number;
  readonly ring: AudioWorkletRingBuffer | null;
  queuedFrames: number;
  droppedFrames: number;
  underruns: number;
  disposed: boolean;

  constructor(mixer: AudioMixer, opts?: {
    mode?: 'worklet' | 'offline';
    node?: unknown;
    audioContext?: unknown;
    chunkFrames?: number;
    lowWaterFrames?: number;
    ringFrames?: number;
  });

  pump(frames?: number): number;
  readPlanar(outLeft: Float32Array, outRight: Float32Array): number;
  readInterleaved(outOrFrames: Float32Array | number): Float32Array;
  clear(): void;
  connect(destination?: unknown): this;
  disconnect(): this;
  dispose(): void;
}

export declare function initAudioEngine(source?: AudioWasmSource | null, opts?: { required?: boolean }): Promise<AudioWasmExports | null>;
export declare function isAudioReady(): boolean;
export declare function getCompiledAudioModule(): WebAssembly.Module | null;
export declare function ensureCompiledAudioModule(source?: AudioWasmSource): Promise<WebAssembly.Module | null>;
export declare function getAudioCapabilities(engine?: AudioWasmExports | null): AudioCapabilities;
export declare function encodeQoaStereo(sampleRate: number, stereoPcm: Float32Array | ArrayLike<number>, engine?: AudioWasmExports | null): Uint8Array;
export declare function deinterleaveStereo(interleaved: Float32Array | ArrayLike<number>, outLeft?: Float32Array | null, outRight?: Float32Array | null, engine?: AudioWasmExports | null): AudioPlanarResult;
export declare function measurePeakRms(stereo: Float32Array | ArrayLike<number>, engine?: AudioWasmExports | null): AudioPeakRms;
export declare function mixGainAccumulate(dstStereo: Float32Array, srcStereo: Float32Array | ArrayLike<number>, gain?: number, frames?: number | null, engine?: AudioWasmExports | null): number;
export declare function createAudioWorkletStreamer(mixer: AudioMixer, opts?: AudioWorkletStreamerOptions): Promise<AudioWorkletStreamer>;
