# ThreeRT audio · standalone Wasm32

Optional, pure-Blood mixer, synthesis, codecs and DSP. No device API, WASI, host imports or runtime npm packages. Uses [jonathanperis/fletch@v0.1.0-beta.18, pkg/fletch_audio](https://github.com/jonathanperis/fletch/tree/v0.1.0-beta.18/pkg/fletch_audio) (commit `a9c2123854b850b80b00e73265e8d0e8bb8b5610`), copyright (c) 2026 Jonathan Peris, [MIT](LICENSE-FLETCH). The Ogg and MP3 test vectors are from the same package. `package.lock` also pins Blood's `math`, transitive `flac` and test-only `verify` packages.

## Build and verify

Run here with Blood 0.0.22 in `%USERPROFILE%\.blood\bin`, LLVM 23 under `%USERPROFILE%\.llvm`, and Node 22.17.0. The build stages a temporary `wasm-ld.exe` from LLVM's `lld.exe` if needed.

```powershell
node run-audio-blood.mjs verify    # full gates, then install the smoke-tested binary
node run-audio-blood.mjs compare   # measure all three release variants, no install
node run-audio-blood.mjs smoke     # Node only: check the installed module
node run-audio-blood.mjs bench     # smoke and benchmark the installed module
./build.ps1 build -OptLevel 3 -Lto none
```

Both entry points support `check`, `test`, `prove`, `build`, `verify`, `compare`, `smoke` and `bench`. `-OptLevel` accepts `3`, `s`, `z`; `-Lto` accepts `none`, `thin`. Only `build` and `verify` replace `../../wasm/threert_audio.wasm`. Both check the source token restriction, fetch locked dependencies, run `blood check`, compile a `wasm32-unknown-unknown --emit cdylib --release` binary and smoke-test it before copying. The runner enables `--experimental-wasm-type-reflection`, checks the full export set and every function type against the declarations below, and instantiates with `{}`.

`verify` additionally runs 17 native tests and repeats five shrinking properties with `--seeds 0:64 -k property:` (320 trials per mode) under development, release, guard and ASan. The verdict cache is bypassed. Two budget tests check zero steady-state heap allocations for spatial updates, interleaved and planar render with eight active voices and Reverb/Chorus/SoftClip, deinterleaving, metering and gain accumulation. The JSON wasm32 proof gate requires every target in `prove_kernels.txt` to have a nonempty proof with no remaining checked sites: 18 wrapper kernels, 151 proved, 0 checked. This is not a proof of the codec or mixer internals.

## Measurements

Node 22.17.0. Each sample encodes 6,144 stereo frames to QOA, reads and decodes them, decodes Vorbis and MP3, starts eight looping spatial voices, then updates one source and renders 128 frames per block for 128 blocks with master Reverb, Chorus and SoftClip. Mixer and effect creation, fixture preparation, checksums and cleanup are not timed. Times are machine-dependent; the runner rotates the order for eight warmups and 21 measured samples per build. All samples matched the QOA byte checksum `2735986443` and rendered PCM bit checksum `3827990155`.

| Flags | Raw bytes | gzip -9 bytes | Imports | Exports | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`--opt 3`** | 417,802 | 154,622 | 0 | 85 | **5.503** |
| `--opt s --lto thin` | 330,836 | 128,962 | 0 | 85 | 5.766 |
| `--opt z --lto thin` | 323,940 | 127,700 | 0 | 85 | 6.428 |

The default prioritizes real-time performance: `--opt 3` was fastest. `s` saved 25,660 compressed bytes for a 4.8% longer median. `z` saved only another 1,262 compressed bytes.

## Calling convention

- Use `const { instance } = await WebAssembly.instantiate(bytes, {})` and call `instance.exports.__wasm_call_ctors()` once. Each instance owns an unshared linear memory and its own typed handle registry. Destroy the mixer and each encoded byte box exactly once, including on error. `u64` maps to Wasm `i64` (JS BigInt; preserve all bits, including a possible sign). `0n` denotes handle failure.
- `u32` and `i32` map to Wasm `i32`; `f32` maps to Wasm `f32`. Read unsigned results with `>>> 0`. **Each `[T]` expands in place to two Wasm `i32` parameters: byte offset, element count.** A stereo buffer of N frames has 2N elements, 8N bytes. Use valid, disjoint aligned allocations from `blood_alloc(bytes, 16)` and free each with `blood_free(ptr, bytes)`. `mut` means writable. Data is little-endian. Recreate typed arrays from `memory.buffer` after possible memory growth. No input buffer is retained.
- Sound and music IDs are independent, 1-based `u32` sequences scoped to a mixer. Unload invalidates an ID; reusing a slot does not reuse a handle. Load failure returns `0`. Status and predicate returns are `1` for success/true, `0` otherwise. Counts and scalar queries return zero for invalid handles. Nonzero flags mean true. Voice-returning calls are the exception: **0–31 are valid, -1 is failure**.

## Complete ABI

```text
memory : WebAssembly.Memory (wasm32, unshared)
__wasm_call_ctors() -> void
__blood_last_trap_ptr() -> i32
blood_alloc(bytes: i32, alignment: i32) -> i32
blood_free(ptr: i32, bytes: i32) -> void
```

### Mixer lifecycle

Supply 8,000–192,000 Hz. The mixer owns up to 32 voices, 16 music streams and four effect slots per chain. Destruction releases all loaded assets, but not independently encoded byte boxes.

```text
audio_max_voices() -> u32
audio_max_music_streams() -> u32
audio_max_effect_slots() -> u32
audio_mixer_create(sample_rate: u32) -> u64
audio_mixer_destroy(mixer: u64) -> u32
audio_mixer_sample_rate(mixer: u64) -> u32
audio_mixer_active_voice_count(mixer: u64) -> u32
```

### Sound clips

`audio_sound_info` writes `[sample_rate, frames]`. Clips are decoded eagerly. Input files are capped at 128 MiB; codec-specific limits also apply. Use complete files, including an EOS page for Ogg and complete, contiguous Layer III frames for MP3 (optional ID3v2/ID3v1). PCM is finite normalized mono or interleaved LR, nonempty, up to 28,800,000 frames. Source rates are 1–384,000 Hz; SFX accepts 8,000–96,000 Hz. Presets: 0 Laser, 1 Jump, 2 Coin, 3 Explosion, 4 Powerup, 5 Hit, 6 Blip, 7 Alarm. Waves: 0 Sine, 1 Square, 2 Triangle, 3 Sawtooth, 4 Noise. SFX uses Fletch's parameter clamps (including 5 ms–4 s duration).

```text
audio_load_wav(mixer: u64, bytes: [u8]) -> u32
audio_load_flac(mixer: u64, bytes: [u8]) -> u32
audio_load_qoa(mixer: u64, bytes: [u8]) -> u32
audio_load_ogg(mixer: u64, bytes: [u8]) -> u32
audio_load_mp3(mixer: u64, bytes: [u8]) -> u32
audio_sound_is_valid(mixer: u64, sound: u32) -> u32
audio_sound_info(mixer: u64, sound: u32, mut out_u32: [u32]) -> u32
audio_unload_sound(mixer: u64, sound: u32) -> u32
audio_load_mono_f32(mixer: u64, sample_rate: u32, mono: [f32]) -> u32
audio_load_stereo_f32(mixer: u64, sample_rate: u32, stereo: [f32]) -> u32
audio_load_sine(mixer: u64, sample_rate: u32, freq_hz: f32, duration_sec: f32, gain: f32) -> u32
audio_load_sfx_preset(mixer: u64, sample_rate: u32, preset_id: u32) -> u32
audio_load_sfx_custom(mixer: u64, sample_rate: u32, wave_id: u32, freq_start: f32, freq_end: f32, duration_sec: f32, attack_sec: f32, decay_sec: f32, sustain_level: f32, release_sec: f32, duty: f32, vibrato_hz: f32, vibrato_depth: f32, volume: f32, seed: u64) -> u32
```

### QOA encoder

Encode finite, normalized interleaved stereo. Allocate `audio_bytes_len` bytes and read the complete payload with `audio_bytes_read` (returns 1, not the byte count). A short output fails without writing. Reading does not consume the bytes; release with `audio_bytes_destroy`.

```text
audio_qoa_encode_stereo_begin(sample_rate: u32, stereo: [f32]) -> u64
audio_bytes_len(handle: u64) -> u32
audio_bytes_read(handle: u64, mut out: [u8]) -> u32
audio_bytes_destroy(handle: u64) -> u32
```

### Mix and routing

Bus IDs: 0 Sfx, 1 Music, 2 Ambience. Duck modes: 0 Off, 1 Manual, 2 AutoOnSfx. The mixer has one ducking envelope; pass the bus to attenuate, mode, target gain (0–1), attack seconds and release seconds. Volumes are linear (0–2). Higher priorities resist stealing; stealing defaults on.

```text
audio_set_master_volume(mixer: u64, volume: f32) -> u32
audio_set_bus_volume(mixer: u64, bus: u32, volume: f32) -> u32
audio_get_bus_volume(mixer: u64, bus: u32) -> f32
audio_set_bus_ducking(mixer: u64, bus: u32, mode: u32, duck_volume: f32, attack_sec: f32, release_sec: f32) -> u32
audio_trigger_bus_duck(mixer: u64, active: u32) -> u32
audio_get_bus_duck_gain(mixer: u64) -> f32
audio_set_voice_stealing(mixer: u64, enabled: u32) -> u32
audio_set_voice_priority(mixer: u64, voice_idx: i32, priority: i32) -> u32
```

### Voices

Pan runs from −1 left to +1 right, pitch is a rate multiplier clamped to 0.05–8. Voice slots can be reused or stolen. Paused voices retain their slots. `stop_all` stops sound voices; music has separate transport controls.

```text
audio_play_sound(mixer: u64, sound: u32, bus: u32, volume: f32, pan: f32, pitch: f32, looping: u32, priority: i32) -> i32
audio_stop_voice(mixer: u64, voice_idx: i32) -> u32
audio_stop_sound(mixer: u64, sound: u32) -> u32
audio_stop_all(mixer: u64) -> u32
audio_pause_voice(mixer: u64, voice_idx: i32) -> u32
audio_resume_voice(mixer: u64, voice_idx: i32) -> u32
audio_is_voice_playing(mixer: u64, voice_idx: i32) -> u32
audio_is_sound_playing(mixer: u64, sound: u32) -> u32
audio_set_voice_volume(mixer: u64, voice_idx: i32, volume: f32) -> u32
audio_set_voice_pan(mixer: u64, voice_idx: i32, pan: f32) -> u32
audio_set_voice_pitch(mixer: u64, voice_idx: i32, pitch: f32) -> u32
```

### Spatial audio

Right-handed coordinates, default forward −Z, up +Y, speed of sound 343 units/s. Source and listener velocities use world units/s. Attenuation: 0 None, 1 Linear, 2 Inverse, 3 Exponential. Occlusion 0–1 controls attenuation and low-pass filtering. Spatial updates multiply the voice's base pitch by the current Doppler scale; update each spatial voice after moving the listener.

```text
audio_set_listener_3d(mixer: u64, px: f32, py: f32, pz: f32, fx: f32, fy: f32, fz: f32, ux: f32, uy: f32, uz: f32, vx: f32, vy: f32, vz: f32, speed_of_sound: f32) -> u32
audio_play_sound_3d(mixer: u64, sound: u32, bus: u32, volume: f32, pitch: f32, looping: u32, priority: i32, px: f32, py: f32, pz: f32, vx: f32, vy: f32, vz: f32, min_dist: f32, max_dist: f32, rolloff: f32, doppler: f32, occlusion: f32, atten_model: u32) -> i32
audio_update_voice_3d(mixer: u64, voice_idx: i32, px: f32, py: f32, pz: f32, vx: f32, vy: f32, vz: f32, min_dist: f32, max_dist: f32, rolloff: f32, doppler: f32, occlusion: f32, atten_model: u32) -> u32
```

### DSP chains

Slots 0–3 run in order per bus, then on the master. Set up effects outside the render callback. Send zero for unused fields.

| Kind | Effect | p0 | p1 | p2 |
| ---: | --- | --- | --- | --- |
| 0 | None | | | |
| 1 | Gain | gain | | |
| 2 | LowPass | cutoff Hz | | |
| 3 | HighPass | cutoff Hz | | |
| 4 | Delay | delay ms | feedback | mix |
| 5 | Reverb | room size | damping | mix |
| 6 | Chorus | rate Hz | depth ms | mix |
| 7 | SoftClip | drive | | |
| 8 | LowPassQ | cutoff Hz | Q | |
| 9 | HighShelf | frequency Hz | gain dB | |

```text
audio_set_master_effect(mixer: u64, slot: u32, kind: u32, p0: f32, p1: f32, p2: f32) -> u32
audio_clear_master_effects(mixer: u64) -> u32
audio_set_bus_effect(mixer: u64, bus: u32, slot: u32, kind: u32, p0: f32, p1: f32, p2: f32) -> u32
audio_clear_bus_effects(mixer: u64, bus: u32) -> u32
```

### Music and adaptive stems

`audio_music_info` writes `[sample_rate, total_frames]`. QOA, Vorbis I and MP3 stream from owned compressed data. WAV and FLAC use decoded `SoundClip` storage via `insert_music_wav`. Times are seconds. Loop points use zero loop crossfade; end 0 selects the track end. Enable looping separately. `audio_play_music_sync` rewinds and starts distinct valid IDs at frame 0 and returns the number started; invalid IDs and duplicates are ignored. `audio_fade_music` does not stop a muted stem. Equal-power crossfades use the current gain for a playing destination, zero for a stopped one, and stop the source at completion. For synced stems, set the incoming stem's fade gain to 0 with duration 0 before crossfading.

```text
audio_load_music_wav(mixer: u64, bytes: [u8]) -> u32
audio_load_music_flac(mixer: u64, bytes: [u8]) -> u32
audio_load_music_qoa(mixer: u64, bytes: [u8]) -> u32
audio_load_music_ogg(mixer: u64, bytes: [u8]) -> u32
audio_load_music_mp3(mixer: u64, bytes: [u8]) -> u32
audio_music_is_valid(mixer: u64, music: u32) -> u32
audio_music_info(mixer: u64, music: u32, mut out_u32: [u32]) -> u32
audio_unload_music(mixer: u64, music: u32) -> u32
audio_play_music(mixer: u64, music: u32) -> u32
audio_play_music_sync(mixer: u64, musics: [u32]) -> u32
audio_pause_music(mixer: u64, music: u32) -> u32
audio_resume_music(mixer: u64, music: u32) -> u32
audio_stop_music(mixer: u64, music: u32) -> u32
audio_set_music_bus(mixer: u64, music: u32, bus: u32) -> u32
audio_set_music_looping(mixer: u64, music: u32, looping: u32) -> u32
audio_set_music_loop_points(mixer: u64, music: u32, start_sec: f32, end_sec: f32) -> u32
audio_fade_music(mixer: u64, music: u32, target_volume: f32, duration_sec: f32) -> u32
audio_crossfade_music(mixer: u64, from_music: u32, to_music: u32, duration_sec: f32) -> u32
audio_seek_music(mixer: u64, music: u32, seconds: f32) -> u32
audio_is_music_playing(mixer: u64, music: u32) -> u32
audio_set_music_volume(mixer: u64, music: u32, volume: f32) -> u32
audio_set_music_pitch(mixer: u64, music: u32, pitch: f32) -> u32
audio_set_music_pan(mixer: u64, music: u32, pan: f32) -> u32
audio_get_music_time_length(mixer: u64, music: u32) -> f32
audio_get_music_time_played(mixer: u64, music: u32) -> f32
```

### Rendering and post-processing

Render, deinterleave and gain accumulation return **frames** (0 on failure). Use an even nonempty LR buffer. Planar render takes equal-length left and right outputs and at least twice that many scratch floats; it renders only the needed prefix. For a 128-frame AudioWorklet block preallocate 128, 128 and 256 floats respectively. The deinterleaver copies sample bits unchanged. `audio_measure_peak_rms` returns **1** and writes `[peak_l, peak_r, rms_l, rms_r]` after clamping inputs to ±1 and replacing nonfinite values with silence. `audio_mix_gain_accumulate` computes `dst + src * gain` over the specified stereo frame count, clamping each result the same way.

```text
audio_render_interleaved(mixer: u64, mut out_stereo: [f32]) -> u32
audio_render_planar(mixer: u64, mut out_left: [f32], mut out_right: [f32], mut scratch_interleaved: [f32]) -> u32
audio_deinterleave_stereo(interleaved: [f32], mut out_left: [f32], mut out_right: [f32], frames: u32) -> u32
audio_measure_peak_rms(stereo: [f32], mut out_stats: [f32]) -> u32
audio_mix_gain_accumulate(mut dst: [f32], src: [f32], gain: f32, frames: u32) -> u32
```
