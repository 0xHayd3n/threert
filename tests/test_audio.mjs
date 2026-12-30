import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { afterEach, test } from 'node:test';
import {
  AUDIO_WORKLET_LOW_WATER_FRAMES,
  AUDIO_WORKLET_PROCESSOR_NAME,
  AUDIO_WORKLET_PROCESSOR_SOURCE,
  AUDIO_WORKLET_RING_FRAMES,
  AudioAttenuation,
  AudioBus,
  AudioDuckMode,
  AudioEffect,
  AudioEffectKind,
  AudioListener3D,
  AudioMixer,
  AudioSfxPreset,
  AudioSource3D,
  AudioWaveKind,
  AudioWorkletRingBuffer,
  AudioWorkletStreamer,
  createAudioWorkletStreamer,
  deinterleaveStereo,
  encodeQoaStereo,
  getAudioCapabilities,
  getCompiledAudioModule,
  initAudioEngine,
  isAudioReady,
  measurePeakRms,
  mixGainAccumulate,
} from 'three-rattle/audio';

const audioWasmBytes = await readFile(new URL('../wasm/threert_audio.wasm', import.meta.url));
const audioModule = await WebAssembly.compile(audioWasmBytes);

// Reuse the self-contained WAV, FLAC, Ogg Vorbis I, and MP3 test vectors from blood-audio-wasm.
const fixturesSource = await readFile(new URL('../tools/blood-audio-wasm/fixtures_tests.blood', import.meta.url), 'utf8');
function loadFixture(name) {
  const m = fixturesSource.match(new RegExp(`priv const ${name}: str = "([0-9a-f]+)"`));
  assert.ok(m, `Missing fixture ${name}`);
  return Uint8Array.from(Buffer.from(m[1], 'hex'));
}
const WAV_BYTES = loadFixture('WAV_HEX');
const FLAC_BYTES = loadFixture('FLAC_HEX');
const OGG_BYTES = loadFixture('OGG_HEX');
const MP3_BYTES = loadFixture('MP3_HEX');

afterEach(async () => {
  await initAudioEngine(null);
});

async function attachAudio() {
  return initAudioEngine(audioModule, { required: true });
}

test('threert_audio.wasm has zero host imports and exact capabilities', async () => {
  assert.deepEqual(WebAssembly.Module.imports(audioModule), []);
  const exports = WebAssembly.Module.exports(audioModule);
  assert.equal(exports.length, 85);
  assert.equal(isAudioReady(), false);

  const eng = await attachAudio();
  assert.ok(eng);
  assert.equal(isAudioReady(), true);
  assert.equal(getCompiledAudioModule(), audioModule);

  const caps = getAudioCapabilities();
  assert.deepEqual(caps, { maxVoices: 32, maxMusicStreams: 16, maxEffectSlots: 4 });
});

test('all 5 codecs (WAV, FLAC, QOA, Ogg Vorbis I, MP3) decode clips and streaming music', async () => {
  await attachAudio();

  // Pure-Blood QOA encode -> decode round-trip
  const stereo = new Float32Array(6000 * 2);
  for (let i = 0; i < 6000; i++) {
    const s = Math.sin(i * 0.0625) * 0.45;
    stereo[i * 2] = s;
    stereo[i * 2 + 1] = -s;
  }
  const qoaBytes = encodeQoaStereo(48000, stereo);
  assert.equal(qoaBytes[0], 0x71); // 'q'
  assert.equal(qoaBytes[1], 0x6f); // 'o'
  assert.equal(qoaBytes[2], 0x61); // 'a'
  assert.equal(qoaBytes[3], 0x66); // 'f'

  const mixer = new AudioMixer(44100);
  try {
    const cases = [
      ['wav', () => mixer.loadWav(WAV_BYTES), () => mixer.loadMusicWav(WAV_BYTES), 44100, 64],
      ['flac', () => mixer.loadFlac(FLAC_BYTES), () => mixer.loadMusicFlac(FLAC_BYTES), 44100, 88],
      ['qoa', () => mixer.loadQoa(qoaBytes), () => mixer.loadMusicQoa(qoaBytes), 48000, 6000],
      ['ogg', () => mixer.loadOgg(OGG_BYTES), () => mixer.loadMusicOgg(OGG_BYTES), 44100, 8820],
      ['mp3', () => mixer.loadMp3(MP3_BYTES), () => mixer.loadMusicMp3(MP3_BYTES), 44100, 4410],
    ];
    const buf = new Float32Array(512 * 2);
    for (const [name, loadClip, loadMusic, expectedSr, expectedFrames] of cases) {
      const soundId = loadClip();
      assert.ok(soundId > 0, `${name} clip should load`);
      assert.equal(mixer.isSoundValid(soundId), true);
      assert.deepEqual(mixer.getSoundInfo(soundId), { sampleRate: expectedSr, frames: expectedFrames });

      const v = mixer.playSound(soundId, { bus: AudioBus.SFX, volume: 1.0 });
      assert.ok(v >= 0, `${name} voice should start`);
      mixer.renderInterleaved(buf);
      const clipMeter = measurePeakRms(buf);
      assert.ok(Math.max(clipMeter.peakLeft, clipMeter.peakRight) > 0.005, `${name} clip should be audible`);
      assert.equal(mixer.unloadSound(soundId), true);
      assert.equal(mixer.isSoundValid(soundId), false);
      mixer.renderInterleaved(buf);

      const musicId = loadMusic();
      assert.ok(musicId > 0, `${name} music should load`);
      assert.equal(mixer.isMusicValid(musicId), true);
      assert.deepEqual(mixer.getMusicInfo(musicId), { sampleRate: expectedSr, totalFrames: expectedFrames });
      assert.equal(mixer.playMusic(musicId), true);
      assert.equal(mixer.isMusicPlaying(musicId), true);
      mixer.renderInterleaved(buf);
      const musicMeter = measurePeakRms(buf);
      assert.ok(Math.max(musicMeter.peakLeft, musicMeter.peakRight) > 0.005, `${name} music should be audible`);
      assert.equal(mixer.unloadMusic(musicId), true);
      assert.equal(mixer.isMusicValid(musicId), false);
      mixer.renderInterleaved(buf);
    }
  } finally {
    mixer.dispose();
  }
});

test('procedural SFX presets and custom waveforms synthesize finite audible PCM', async () => {
  await attachAudio();
  const mixer = new AudioMixer(24000);
  try {
    const out = new Float32Array(256 * 2);
    for (const preset of Object.values(AudioSfxPreset)) {
      const id = mixer.loadSfxPreset(preset);
      assert.ok(id > 0);
      assert.ok(mixer.playSound(id) >= 0);
      mixer.renderInterleaved(out);
      const m = measurePeakRms(out);
      assert.ok(Math.max(m.peakLeft, m.peakRight) > 0.005, `preset ${preset} audible`);
      mixer.stopSound(id);
    }
    for (const wave of Object.values(AudioWaveKind)) {
      const id = mixer.loadSfxCustom({
        wave,
        freqStart: 440,
        freqEnd: 880,
        durationSec: 0.15,
        volume: 0.6,
        seed: 42n,
      });
      assert.ok(id > 0);
      assert.ok(mixer.playSound(id) >= 0);
      mixer.renderInterleaved(out);
      const m = measurePeakRms(out);
      assert.ok(Math.max(m.peakLeft, m.peakRight) > 0.005, `wave ${wave} audible`);
      mixer.stopAll();
    }
  } finally {
    mixer.dispose();
  }
});

test('priority voice stealing, sub-buses, and automatic SFX ducking', async () => {
  await attachAudio();
  const mixer = new AudioMixer(48000);
  try {
    const tone = mixer.loadSine(48000, 440, 0.05, 0.35);
    assert.ok(tone > 0);

    // Fill all 32 voices at priority 5
    for (let i = 0; i < mixer.maxVoices; i++) {
      assert.equal(mixer.playSoundPriority(tone, 5, { looping: true }), i);
    }
    assert.equal(mixer.activeVoiceCount, 32);

    // Stealing disabled rejects even higher priority
    mixer.setVoiceStealing(false);
    assert.equal(mixer.playSoundPriority(tone, 10, { looping: true }), -1);

    // Re-enable stealing and drop voice 9 priority to 2
    mixer.setVoiceStealing(true);
    assert.equal(mixer.setVoicePriority(9, 2), true);
    assert.equal(mixer.playSoundPriority(tone, 1, { looping: true }), -1);
    assert.equal(mixer.playSoundPriority(tone, 4, { looping: true }), 9);
    assert.equal(mixer.activeVoiceCount, 32);

    mixer.stopAll();
    assert.equal(mixer.activeVoiceCount, 0);

    // Bus volumes & auto-on-SFX ducking
    mixer.setMasterVolume(0.9).setBusVolume(AudioBus.MUSIC, 0.6);
    assert.ok(Math.abs(mixer.getBusVolume(AudioBus.MUSIC) - 0.6) < 1e-5);
    mixer.setBusDucking(AudioBus.MUSIC, AudioDuckMode.AUTO_ON_SFX, 0.25, 0.001, 0.001);
    const v = mixer.playSound(tone, { bus: AudioBus.SFX, looping: true });
    assert.ok(v >= 0);
    mixer.renderInterleaved(1024);
    assert.ok(mixer.getBusDuckGain() < 0.3, `expected duck gain < 0.3, got ${mixer.getBusDuckGain()}`);

    mixer.stopVoice(v);
    mixer.renderInterleaved(1024);
    assert.ok(mixer.getBusDuckGain() > 0.99, `expected released duck gain > 0.99, got ${mixer.getBusDuckGain()}`);

    // Manual duck trigger
    mixer.setBusDucking(AudioBus.AMBIENCE, AudioDuckMode.MANUAL, 0.4, 0.001, 0.002).triggerBusDuck(true);
    mixer.renderInterleaved(1024);
    assert.ok(mixer.getBusDuckGain() < 0.45);
  } finally {
    mixer.dispose();
  }
});

test('3D spatialization pans L/R, applies Doppler pitch, and occlusion low-pass', async () => {
  await attachAudio();
  const mixer = new AudioMixer(48000);
  try {
    const tone = mixer.loadSine(48000, 1100, 0.1, 0.6);
    mixer.setListener3D(new AudioListener3D({
      position: [0, 0, 0],
      forward: [0, 0, -1],
      up: [0, 1, 0],
      speedOfSound: 340,
    }));

    const rightSource = new AudioSource3D({
      position: [4, 0, 0],
      velocity: [-85, 0, 0],
      attenuation: AudioAttenuation.NONE,
      occlusion: 0,
    });
    const v = mixer.playSound3DPriority(tone, rightSource, 2, { looping: true, pitch: 1.0 });
    assert.equal(v, 0);

    const out = new Float32Array(256 * 2);
    mixer.renderInterleaved(out);
    const mRight = measurePeakRms(out);
    assert.ok(mRight.peakRight > 0.5 && mRight.peakLeft < 0.01, 'source at +X pans strongly right');

    // Move to -X with full occlusion
    assert.equal(mixer.updateVoice3D(v, {
      position: [-4, 0, 0],
      velocity: [85, 0, 0],
      attenuation: AudioAttenuation.NONE,
      occlusion: 1.0,
    }), true);
    mixer.renderInterleaved(out);
    mixer.renderInterleaved(out);
    const mLeftOcc = measurePeakRms(out);
    assert.ok(mLeftOcc.peakLeft > 0.01 && mLeftOcc.peakLeft < 0.25 && mLeftOcc.peakRight < 0.01,
      'occluded source at -X pans left and is low-pass attenuated');
  } finally {
    mixer.dispose();
  }
});

test('frame-0 synced adaptive stems, loop points, seeking, and equal-power crossfade', async () => {
  await attachAudio();
  const mixer = new AudioMixer(44100);
  try {
    const stemA = mixer.loadMusicWav(WAV_BYTES);
    const stemB = mixer.loadMusicWav(WAV_BYTES);
    assert.ok(stemA > 0 && stemB > 0);
    mixer.setMusicLooping(stemA, true);
    mixer.setMusicLooping(stemB, true);
    mixer.setMusicPan(stemA, -1.0);
    mixer.setMusicPan(stemB, 1.0);
    mixer.seekMusic(stemA, 0.001);
    assert.ok(mixer.getMusicTimePlayed(stemA) > 0);

    // Sync starts both at exact frame 0 and ignores duplicates/invalid IDs
    const started = mixer.playMusicSync([stemA, stemA, 0, stemB, 999]);
    assert.equal(started, 2);
    assert.equal(mixer.getMusicTimePlayed(stemA), 0);
    assert.equal(mixer.getMusicTimePlayed(stemB), 0);

    // Equal-power crossfade from stemA -> stemB
    assert.equal(mixer.fadeMusic(stemB, 0, 0), true);
    assert.equal(mixer.crossfadeMusic(stemA, stemB, 0.01), true);
    const out = mixer.renderInterleaved(600);
    const l = out[440];
    const r = out[441];
    assert.ok(l > 0.17 && r > 0.17);
    assert.ok(Math.abs(l * l + r * r - 0.0625) < 0.0015, 'constant-power midpoint');
    assert.equal(mixer.isMusicPlaying(stemA), false);
    assert.equal(mixer.isMusicPlaying(stemB), true);
  } finally {
    mixer.dispose();
  }
});

test('master & bus DSP chains, planar render, deinterleave, and gain accumulation', async () => {
  await attachAudio();
  const mixer = new AudioMixer(48000);
  try {
    const tone = mixer.loadSine(48000, 440, 0.05, 0.45);
    assert.equal(mixer.playSound(tone, { bus: AudioBus.AMBIENCE, looping: true }), 0);

    assert.equal(mixer.setMasterEffect(0, AudioEffect.reverb(0.8, 0.4, 0.3)), true);
    assert.equal(mixer.setMasterEffect(1, AudioEffect.chorus(1.5, 3.0, 0.25)), true);
    assert.equal(mixer.setMasterEffect(2, AudioEffect.softClip(1.5)), true);
    assert.equal(mixer.setBusEffect(AudioBus.AMBIENCE, 0, AudioEffect.delay(2.0, 0.4, 0.25)), true);
    assert.equal(mixer.setBusEffect(AudioBus.AMBIENCE, 1, AudioEffect.lowPassQ(2200, 0.7)), true);
    assert.equal(mixer.setBusEffect(AudioBus.AMBIENCE, 2, AudioEffect.highShelf(4100, -3.0)), true);
    assert.equal(mixer.setBusEffect(AudioBus.AMBIENCE, 3, { type: 'gain', gain: 0 }), true);
    assert.equal(mixer.setMasterEffect(4, AudioEffect.softClip(1.5)), false); // out of range slot

    const left = new Float32Array(256);
    const right = new Float32Array(256);
    assert.equal(mixer.renderPlanar(left, right).frames, 256);
    assert.ok(left.every(s => Math.abs(s) < 1e-4), 'muted bus produces silence');

    // Clear mute slot -> audible stereo
    assert.equal(mixer.setBusEffect(AudioBus.AMBIENCE, 3, AudioEffect.none()), true);
    assert.equal(mixer.renderPlanar(left, right).frames, 256);
    assert.ok(left.some(s => Math.abs(s) > 0.01) && right.some(s => Math.abs(s) > 0.01));

    mixer.clearBusEffects(AudioBus.AMBIENCE).clearMasterEffects();

    // Standalone deinterleave + gain accumulate helpers
    const interleaved = new Float32Array([0.25, -0.5, 0.5, -0.25]);
    const split = deinterleaveStereo(interleaved);
    assert.equal(split.frames, 2);
    assert.deepEqual([...split.left], [0.25, 0.5]);
    assert.deepEqual([...split.right], [-0.5, -0.25]);

    const accum = new Float32Array([0.5, 0.5, 0.5, 0.5]);
    assert.equal(mixGainAccumulate(accum, interleaved, 1.0, 2), 2);
    assert.deepEqual([...accum], [0.75, 0.0, 1.0, 0.25]);
  } finally {
    mixer.dispose();
  }
});

test('AudioWorkletRingBuffer & createAudioWorkletStreamer (offline + mock browser AudioWorklet)', async () => {
  await attachAudio();

  // Verify worklet source string registers the expected processor name & 1024-frame low-water mark
  assert.match(AUDIO_WORKLET_PROCESSOR_SOURCE, new RegExp(`registerProcessor\\("${AUDIO_WORKLET_PROCESSOR_NAME}"`));
  assert.equal(AUDIO_WORKLET_RING_FRAMES, 16384);
  assert.equal(AUDIO_WORKLET_LOW_WATER_FRAMES, 1024);

  // Direct ring buffer wrap-around, underrun, and low-water checks
  const ring = new AudioWorkletRingBuffer(256, 128);
  assert.equal(ring.needsData, true);
  const inL = new Float32Array(200).fill(0.5);
  const inR = new Float32Array(200).fill(-0.25);
  assert.equal(ring.push(inL, inR), 200);
  assert.equal(ring.needsData, false);
  const outL = new Float32Array(128);
  const outR = new Float32Array(128);
  assert.equal(ring.process(outL, outR), 128);
  assert.equal(outL[0], 0.5);
  assert.equal(outR[0], -0.25);
  assert.equal(ring.queued, 72);
  assert.equal(ring.needsData, true);
  // Push past capacity wraps & records dropped frames
  assert.equal(ring.push(inL, inR), 184);
  assert.equal(ring.droppedFrames, 16);
  ring.clear();
  assert.equal(ring.process(outL, outR), 0);
  assert.equal(ring.underruns, 1);
  assert.equal(outL[0], 0);

  // Offline/Node streamer mode
  const mixer = new AudioMixer(48000);
  try {
    const tone = mixer.loadSine(48000, 440, 0.25, 0.5);
    mixer.playSound(tone, { looping: true });

    const offline = await createAudioWorkletStreamer(mixer, { offline: true, primeFrames: 2048 });
    assert.ok(offline instanceof AudioWorkletStreamer);
    assert.equal(offline.mode, 'offline');
    assert.equal(offline.queuedFrames, 2048);
    const block = offline.readInterleaved(512);
    assert.equal(block.length, 1024);
    assert.ok(measurePeakRms(block).peakLeft > 0.1);
    offline.dispose();

    // Mock browser AudioContext + AudioWorkletNode streaming mode
    const addedUrls = [];
    const posted = [];
    let connectedTo = null;
    class MockWorkletNode {
      constructor(_ctx, name, options) {
        this.name = name;
        this.options = options;
        this.port = {
          onmessage: null,
          postMessage: (msg, transfer) => posted.push({ msg, transfer }),
        };
      }
      connect(dest) { connectedTo = dest; }
      disconnect() { connectedTo = null; }
    }
    const mockCtx = {
      destination: { kind: 'speakers' },
      audioWorklet: { addModule: async (url) => { addedUrls.push(url); } },
    };
    const worklet = await createAudioWorkletStreamer(mixer, {
      audioContext: mockCtx,
      workletNodeCtor: MockWorkletNode,
      chunkFrames: 512,
      primeFrames: 1024,
    });
    assert.equal(worklet.mode, 'worklet');
    assert.equal(addedUrls.length, 1);
    assert.equal(connectedTo, mockCtx.destination);
    assert.equal(posted.filter(p => p.msg.type === 'push').length, 2);
    // Simulate low-water 'need' message from worklet thread -> pumps another 1024 frames (2x512)
    worklet.node.port.onmessage({ data: { type: 'need', queued: 512, dropped: 0, underruns: 0 } });
    assert.equal(posted.filter(p => p.msg.type === 'push').length, 4);
    worklet.dispose();
    assert.equal(posted.at(-1).msg.type, 'stop');
  } finally {
    mixer.dispose();
  }
});

test('truncated and arbitrary byte inputs return 0 cleanly across all 5 codecs without trapping', async () => {
  await attachAudio();
  const mixer = new AudioMixer(48000);
  try {
    const badInputs = [
      new Uint8Array(0),
      new Uint8Array([0, 1, 2, 3]),
      WAV_BYTES.subarray(0, 20),
      FLAC_BYTES.subarray(0, 16),
      OGG_BYTES.subarray(0, 40),
      MP3_BYTES.subarray(0, 24),
      new Uint8Array(128).fill(0xff),
    ];
    for (const bad of badInputs) {
      assert.equal(mixer.loadWav(bad), 0);
      assert.equal(mixer.loadFlac(bad), 0);
      assert.equal(mixer.loadQoa(bad), 0);
      assert.equal(mixer.loadOgg(bad), 0);
      assert.equal(mixer.loadMp3(bad), 0);
      assert.equal(mixer.loadMusicWav(bad), 0);
      assert.equal(mixer.loadMusicFlac(bad), 0);
      assert.equal(mixer.loadMusicQoa(bad), 0);
      assert.equal(mixer.loadMusicOgg(bad), 0);
      assert.equal(mixer.loadMusicMp3(bad), 0);
    }
    assert.equal(AudioEffectKind.REVERB, 5);
  } finally {
    mixer.dispose();
  }
});
