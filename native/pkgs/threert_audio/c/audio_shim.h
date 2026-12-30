#ifndef THREERT_AUDIO_SHIM_H
#define THREERT_AUDIO_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TR_AUDIO_MAX_SLOTS  256u
#define TR_AUDIO_MAX_VOICES 64u

// Phase 6C: Steam Audio acoustic environment presets
#define TR_AUDIO_REVERB_OFF    0u // Open space / vacuum (dry)
#define TR_AUDIO_REVERB_CANYON 1u // Arid canyon (long reflective rock decay)
#define TR_AUDIO_REVERB_FOREST 2u // Dense forest canopy (damped organic diffuse decay)
#define TR_AUDIO_REVERB_BRIDGE 3u // Command bridge / hangar deck (metallic reflections)

// Phase 6C: Acoustic surface materials for uploaded raytraced geometry
#define TR_AUDIO_MAT_ROCK      0u
#define TR_AUDIO_MAT_METAL     1u
#define TR_AUDIO_MAT_WOOD      2u
#define TR_AUDIO_MAT_CONCRETE  3u

typedef struct TrAudioAcousticsStats {
    uint32_t steam_audio_active; // 1 when phonon.dll v4.8.1 loaded & initialized
    uint32_t hrtf_active;        // 1 when Steam Audio KEMAR binaural HRTF active
    uint32_t reverb_preset;      // TR_AUDIO_REVERB_*
    uint32_t scene_meshes;       // uploaded static acoustic meshes
    uint32_t scene_triangles;    // total triangles in Steam Audio IPLScene
    uint32_t occluded_voices;    // cumulative 3D voices attenuated by raytraced occlusion
    uint64_t rays_traced;        // cumulative direct occlusion simulations executed
    float    last_occlusion;     // [0..1] last queried/played raytraced occlusion (1=clear, 0=blocked)
    float    last_reverb_wet;    // [0..1] active reverb wet mix level
    uint64_t last_dsp_us;        // microseconds spent in last Steam Audio DSP / raytrace pass
} TrAudioAcousticsStats; // 48 bytes exact

// Creates a miniaudio 3D spatial audio engine (+ dynamic Steam Audio v4.8.1 when phonon.dll is available).
uint64_t tr_audio_create(uint32_t sample_rate, uint32_t headless);

// Updates 3D listener position, forward direction, and up direction.
uint32_t tr_audio_set_listener(
    uint64_t handle,
    float px, float py, float pz,
    float fx, float fy, float fz,
    float ux, float uy, float uz
);

// Decodes raw WAV/MP3/FLAC bytes in memory into cached mono float32 PCM slot `0..63` (for 3D SFX & 2D barks).
// Returns decoded frame count (> 0) on success, 0 on error.
uint32_t tr_audio_load_encoded(
    uint64_t handle,
    uint32_t slot,
    const uint8_t *bytes,
    size_t len
);

// Decodes raw WAV/MP3/FLAC bytes in memory into cached 2-channel stereo float32 PCM slot `0..63` (for orchestral music).
uint32_t tr_audio_load_encoded_stereo(
    uint64_t handle,
    uint32_t slot,
    const uint8_t *bytes,
    size_t len
);

// Uploads raw interleaved float32 PCM samples into cached slot `0..63`.
uint32_t tr_audio_load_pcm_f32(
    uint64_t handle,
    uint32_t slot,
    const float *samples,
    size_t sample_count,
    uint32_t channels,
    uint32_t sample_rate
);

// Spawns a 3D spatialized sound voice from cached slot `0..63`. Returns 1 on success, 0 on error.
uint32_t tr_audio_play_3d(
    uint64_t handle,
    uint32_t slot,
    float x, float y, float z,
    float volume,
    float pitch,
    float min_dist,
    float max_dist,
    uint32_t looping
);

// Spawns a crisp non-spatialized 2D sound voice (UI feedback, voiceover barks) from cached slot `0..63`.
uint32_t tr_audio_play_2d(
    uint64_t handle,
    uint32_t slot,
    float volume,
    float pitch
);

// Plays a cached slot on the dedicated non-spatialized stereo music bus (replacing any previous music track).
uint32_t tr_audio_play_music(
    uint64_t handle,
    uint32_t slot,
    float volume,
    uint32_t looping
);

// Stops the dedicated background music bus.
void tr_audio_stop_music(uint64_t handle);

// Adjusts the live volume of the dedicated background music bus.
void tr_audio_set_music_volume(uint64_t handle, float volume);

// Pulls `frames` stereo float32 frames (2 * frames floats) from a headless engine for deterministic verification.
uint32_t tr_audio_read_pcm_f32(
    uint64_t handle,
    float *stereo_out,
    size_t stereo_floats_len
);

// Returns the number of currently playing voices.
uint32_t tr_audio_active_voices(uint64_t handle);

// Phase 6C: Selects Steam Audio environment reverb preset (TR_AUDIO_REVERB_OFF/CANYON/FOREST/BRIDGE).
uint32_t tr_audio_set_acoustics_preset(uint64_t handle, uint32_t preset_id);

// Phase 6C: Clears all uploaded static acoustic meshes from the Steam Audio scene.
uint32_t tr_audio_clear_acoustics_scene(uint64_t handle);

// Phase 6C: Uploads static triangle mesh (terrain ridge, canyon walls, capital-ship hull) into Steam Audio IPLScene.
uint32_t tr_audio_upload_acoustic_mesh(
    uint64_t handle,
    const float *verts_xyz,
    size_t vert_floats,
    const uint32_t *indices,
    size_t index_count,
    uint32_t material_id
);

// Phase 6C: Commits uploaded static meshes to the Steam Audio raytracer & simulator.
uint32_t tr_audio_commit_acoustics(uint64_t handle);

// Phase 6C: Traces direct raytraced occlusion between listener and (sx, sy, sz). Returns [0..1] (1=clear, 0=occluded).
float tr_audio_query_occlusion(uint64_t handle, float sx, float sy, float sz);

// Phase 6C: Copies current Steam Audio telemetry & stats into stats_out (48 bytes).
uint32_t tr_audio_acoustics_stats(uint64_t handle, TrAudioAcousticsStats *stats_out);

// Phase 7: Extended Raytraced Reflections, 3D Doppler & Cockpit Interior Filter telemetry (32 bytes).
typedef struct TrAudioPhase7Stats {
    uint32_t doppler_voices;
    uint32_t reflections_traced;
    uint32_t cockpit_filter_active;
    float    cockpit_cutoff_hz;
    float    last_doppler_pitch;
    float    early_reflection_energy;
    uint32_t reserved[2];
} TrAudioPhase7Stats;

// Sets listener 3D linear velocity (world units/sec) for relative Doppler computation.
uint32_t tr_audio_set_listener_velocity(uint64_t handle, float vx, float vy, float vz);

// Toggles enclosed cockpit / interior low-pass acoustic filter (cutoff_hz default 1850 Hz).
uint32_t tr_audio_set_cockpit_filter(uint64_t handle, uint32_t enabled, float cutoff_hz);

// Spawns a 3D spatialized sound voice with 3D source velocity (vx, vy, vz) for Doppler pitch shifting,
// real-time raytraced occlusion + early reflections, and optional cockpit interior filtering.
uint32_t tr_audio_play_3d_ex(
    uint64_t handle,
    uint32_t slot,
    float x, float y, float z,
    float vx, float vy, float vz,
    float volume,
    float pitch,
    float min_dist,
    float max_dist,
    uint32_t looping
);

// Copies Phase 7 extended audio telemetry (Doppler, reflections, cockpit filter) into stats_out.
uint32_t tr_audio_phase7_stats(uint64_t handle, TrAudioPhase7Stats *stats_out);

// Stereo frame counts, not individual float samples. Snapshot counters are cumulative.
typedef struct TrAudioRingStats {
    uint32_t ring_capacity_frames;
    uint32_t queued_frames;
    uint32_t device_active;     // live playback device is open and running
    uint32_t device_lost;       // disconnect or route change pending
    uint64_t frames_pushed;
    uint64_t frames_popped;     // excludes silence and recovery drains
    uint64_t underruns;         // short consumer pulls
    uint64_t overruns;          // clamped producer pushes
    uint64_t hotplug_events;
    uint64_t device_recoveries;
} TrAudioRingStats; // 64 bytes exact, align 8

uint32_t tr_audio_ring_stats(uint64_t handle, TrAudioRingStats *stats_out);
uint32_t tr_audio_push_ring_f32(uint64_t handle, const float *stereo_pcm, size_t stereo_floats_len);
// Headless/manual consumer only. Returns actual frames and pads short pulls with silence.
// While live, the device owns the consumer and this call returns 0 without consuming.
uint32_t tr_audio_pop_ring_f32(uint64_t handle, float *stereo_out, size_t stereo_floats_len);
// Render only as many frames as will fit, without advancing past the available space.
uint32_t tr_audio_pump_ring(uint64_t handle, uint32_t max_frames);
// Live devices also recover automatically. Headless polling performs a deterministic drain.
uint32_t tr_audio_poll_hotplug(uint64_t handle);
uint32_t tr_audio_simulate_hotplug(uint64_t handle);

// Stops all voices and frees all audio resources.
void tr_audio_destroy(uint64_t handle);

#ifdef __cplusplus
}
#endif

#endif // THREERT_AUDIO_SHIM_H
