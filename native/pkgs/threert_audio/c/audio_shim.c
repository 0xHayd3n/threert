#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_NULL  // A null backend isn't a live endpoint. Keep the mixer headless instead.
#define MA_NO_ENCODING
#include "miniaudio.h"
#include "audio_shim.h"
#include "tr_spsc_audio.h"
#include "phonon.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#include <mmdeviceapi.h>
#else
#include <dlfcn.h>
#include <pthread.h>
#include <semaphore.h>
#include <time.h>
#endif

_Static_assert(sizeof(TrAudioAcousticsStats) == 48, "TrAudioAcousticsStats size");
_Static_assert(sizeof(TrAudioPhase7Stats) == 32 && _Alignof(TrAudioPhase7Stats) == 4, "TrAudioPhase7Stats ABI");
_Static_assert(sizeof(TrAudioRingStats) == 64 && _Alignof(TrAudioRingStats) == 8, "TrAudioRingStats ABI");
#define TR_RING_OFFSET(field, offset) _Static_assert(offsetof(TrAudioRingStats, field) == offset, #field " offset")
TR_RING_OFFSET(ring_capacity_frames, 0);
TR_RING_OFFSET(queued_frames, 4);
TR_RING_OFFSET(device_active, 8);
TR_RING_OFFSET(device_lost, 12);
TR_RING_OFFSET(frames_pushed, 16);
TR_RING_OFFSET(frames_popped, 24);
TR_RING_OFFSET(underruns, 32);
TR_RING_OFFSET(overruns, 40);
TR_RING_OFFSET(hotplug_events, 48);
TR_RING_OFFSET(device_recoveries, 56);
#undef TR_RING_OFFSET
_Static_assert(ATOMIC_LLONG_LOCK_FREE == 2, "Playback counters must be lock-free");

#define TR_RING_CAPACITY 8192u
#define TR_SA_FRAME_SIZE 512
#define TR_SA_MAX_MESHES 64u

// Dynamic Steam Audio v4.8.1 function pointer table (ZERO hard PE DLL imports!)
typedef IPLerror (IPLCALL *PFN_iplContextCreate)(IPLContextSettings*, IPLContext*);
typedef void     (IPLCALL *PFN_iplContextRelease)(IPLContext*);
typedef IPLVector3 (IPLCALL *PFN_iplCalculateRelativeDirection)(IPLContext, IPLVector3, IPLVector3, IPLVector3, IPLVector3);
typedef IPLerror (IPLCALL *PFN_iplHRTFCreate)(IPLContext, IPLAudioSettings*, IPLHRTFSettings*, IPLHRTF*);
typedef void     (IPLCALL *PFN_iplHRTFRelease)(IPLHRTF*);
typedef IPLerror (IPLCALL *PFN_iplSceneCreate)(IPLContext, IPLSceneSettings*, IPLScene*);
typedef void     (IPLCALL *PFN_iplSceneRelease)(IPLScene*);
typedef void     (IPLCALL *PFN_iplSceneCommit)(IPLScene);
typedef IPLerror (IPLCALL *PFN_iplStaticMeshCreate)(IPLScene, IPLStaticMeshSettings*, IPLStaticMesh*);
typedef void     (IPLCALL *PFN_iplStaticMeshRelease)(IPLStaticMesh*);
typedef void     (IPLCALL *PFN_iplStaticMeshAdd)(IPLStaticMesh, IPLScene);
typedef void     (IPLCALL *PFN_iplStaticMeshRemove)(IPLStaticMesh, IPLScene);
typedef IPLerror (IPLCALL *PFN_iplSimulatorCreate)(IPLContext, IPLSimulationSettings*, IPLSimulator*);
typedef void     (IPLCALL *PFN_iplSimulatorRelease)(IPLSimulator*);
typedef void     (IPLCALL *PFN_iplSimulatorSetScene)(IPLSimulator, IPLScene);
typedef void     (IPLCALL *PFN_iplSimulatorSetSharedInputs)(IPLSimulator, IPLSimulationFlags, IPLSimulationSharedInputs*);
typedef void     (IPLCALL *PFN_iplSimulatorCommit)(IPLSimulator);
typedef void     (IPLCALL *PFN_iplSimulatorRunDirect)(IPLSimulator);
typedef void     (IPLCALL *PFN_iplSimulatorRunReflections)(IPLSimulator);
typedef IPLerror (IPLCALL *PFN_iplSourceCreate)(IPLSimulator, IPLSourceSettings*, IPLSource*);
typedef void     (IPLCALL *PFN_iplSourceRelease)(IPLSource*);
typedef void     (IPLCALL *PFN_iplSourceAdd)(IPLSource, IPLSimulator);
typedef void     (IPLCALL *PFN_iplSourceRemove)(IPLSource, IPLSimulator);
typedef void     (IPLCALL *PFN_iplSourceSetInputs)(IPLSource, IPLSimulationFlags, IPLSimulationInputs*);
typedef void     (IPLCALL *PFN_iplSourceGetOutputs)(IPLSource, IPLSimulationFlags, IPLSimulationOutputs*);
typedef IPLerror (IPLCALL *PFN_iplDirectEffectCreate)(IPLContext, IPLAudioSettings*, IPLDirectEffectSettings*, IPLDirectEffect*);
typedef void     (IPLCALL *PFN_iplDirectEffectRelease)(IPLDirectEffect*);
typedef void     (IPLCALL *PFN_iplDirectEffectReset)(IPLDirectEffect);
typedef IPLAudioEffectState (IPLCALL *PFN_iplDirectEffectApply)(IPLDirectEffect, IPLDirectEffectParams*, IPLAudioBuffer*, IPLAudioBuffer*);
typedef IPLerror (IPLCALL *PFN_iplBinauralEffectCreate)(IPLContext, IPLAudioSettings*, IPLBinauralEffectSettings*, IPLBinauralEffect*);
typedef void     (IPLCALL *PFN_iplBinauralEffectRelease)(IPLBinauralEffect*);
typedef void     (IPLCALL *PFN_iplBinauralEffectReset)(IPLBinauralEffect);
typedef IPLAudioEffectState (IPLCALL *PFN_iplBinauralEffectApply)(IPLBinauralEffect, IPLBinauralEffectParams*, IPLAudioBuffer*, IPLAudioBuffer*);
typedef IPLerror (IPLCALL *PFN_iplReflectionEffectCreate)(IPLContext, IPLAudioSettings*, IPLReflectionEffectSettings*, IPLReflectionEffect*);
typedef void     (IPLCALL *PFN_iplReflectionEffectRelease)(IPLReflectionEffect*);
typedef void     (IPLCALL *PFN_iplReflectionEffectReset)(IPLReflectionEffect);
typedef IPLAudioEffectState (IPLCALL *PFN_iplReflectionEffectApply)(IPLReflectionEffect, IPLReflectionEffectParams*, IPLAudioBuffer*, IPLAudioBuffer*, IPLReflectionMixer);

typedef struct SteamAudioApi {
    void *lib;
    uint32_t loaded;
    PFN_iplContextCreate               ContextCreate;
    PFN_iplContextRelease              ContextRelease;
    PFN_iplCalculateRelativeDirection  CalculateRelativeDirection;
    PFN_iplHRTFCreate                  HRTFCreate;
    PFN_iplHRTFRelease                 HRTFRelease;
    PFN_iplSceneCreate                 SceneCreate;
    PFN_iplSceneRelease                SceneRelease;
    PFN_iplSceneCommit                 SceneCommit;
    PFN_iplStaticMeshCreate            StaticMeshCreate;
    PFN_iplStaticMeshRelease           StaticMeshRelease;
    PFN_iplStaticMeshAdd               StaticMeshAdd;
    PFN_iplStaticMeshRemove            StaticMeshRemove;
    PFN_iplSimulatorCreate             SimulatorCreate;
    PFN_iplSimulatorRelease            SimulatorRelease;
    PFN_iplSimulatorSetScene           SimulatorSetScene;
    PFN_iplSimulatorSetSharedInputs    SimulatorSetSharedInputs;
    PFN_iplSimulatorCommit             SimulatorCommit;
    PFN_iplSimulatorRunDirect          SimulatorRunDirect;
    PFN_iplSimulatorRunReflections     SimulatorRunReflections;
    PFN_iplSourceCreate                SourceCreate;
    PFN_iplSourceRelease               SourceRelease;
    PFN_iplSourceAdd                   SourceAdd;
    PFN_iplSourceRemove                SourceRemove;
    PFN_iplSourceSetInputs             SourceSetInputs;
    PFN_iplSourceGetOutputs            SourceGetOutputs;
    PFN_iplDirectEffectCreate          DirectEffectCreate;
    PFN_iplDirectEffectRelease         DirectEffectRelease;
    PFN_iplDirectEffectReset           DirectEffectReset;
    PFN_iplDirectEffectApply           DirectEffectApply;
    PFN_iplBinauralEffectCreate        BinauralEffectCreate;
    PFN_iplBinauralEffectRelease       BinauralEffectRelease;
    PFN_iplBinauralEffectReset         BinauralEffectReset;
    PFN_iplBinauralEffectApply         BinauralEffectApply;
    PFN_iplReflectionEffectCreate      ReflectionEffectCreate;
    PFN_iplReflectionEffectRelease     ReflectionEffectRelease;
    PFN_iplReflectionEffectReset       ReflectionEffectReset;
    PFN_iplReflectionEffectApply       ReflectionEffectApply;
} SteamAudioApi;

typedef struct SteamAudioState {
    SteamAudioApi        api;
    uint32_t             active;
    uint32_t             hrtf_active;
    uint32_t             reverb_preset;
    IPLContext           ctx;
    IPLHRTF              hrtf;
    IPLScene             scene;
    IPLSimulator         simulator;
    IPLSource            probe_source;
    IPLDirectEffect      direct_fx;
    IPLBinauralEffect    binaural_fx;
    IPLReflectionEffect  reverb_fx;
    IPLStaticMesh        meshes[TR_SA_MAX_MESHES];
    uint32_t             mesh_count;
    uint32_t             scene_triangles;
    uint32_t             scene_dirty;
    uint32_t             occluded_voices;
    uint64_t             rays_traced;
    float                last_occlusion;
    float                last_reverb_wet;
    uint64_t             last_dsp_us;
    uint32_t             doppler_voices;
    uint32_t             reflections_traced;
    uint32_t             cockpit_filter_active;
    float                cockpit_cutoff_hz;
    float                last_doppler_pitch;
    float                early_reflection_energy;
} SteamAudioState;

typedef struct AudioSlot {
    float *pcm;
    uint64_t frames;
    uint32_t channels;
    uint32_t sample_rate;
} AudioSlot;

typedef struct AudioVoice {
    ma_audio_buffer buffer;
    ma_sound sound;
    float *processed_pcm; // Optional Steam Audio HRTF + occlusion + reverb stereo PCM owned by this voice
    uint32_t in_use;
    uint32_t slot;
} AudioVoice;

typedef struct TrAudioEngine {
    ma_engine engine;
    uint32_t sample_rate;
    uint32_t headless;
    uint32_t initialized;
    float listener_pos[3];
    float listener_fwd[3];
    float listener_up[3];
    float listener_vel[3];
    AudioSlot slots[TR_AUDIO_MAX_SLOTS];
    AudioVoice voices[TR_AUDIO_MAX_VOICES];
    AudioVoice music_voice;
    SteamAudioState sa;

    TrSpscRing spsc;
    _Atomic uint64_t frames_pushed, overruns;
    _Atomic uint64_t hotplug_events, device_recoveries;
    _Atomic uint32_t device_active, device_lost, watch_device, stopping, poll_requested;
    // Do not make the consumer invalidate the producer's statistics cache line.
    _Alignas(128) _Atomic uint64_t frames_popped;
    _Atomic uint64_t underruns;
    ma_device device;
    ma_event ready;
#ifdef _WIN32
    SRWLOCK engine_lock;
    HANDLE feeder, wake;
#else
    pthread_mutex_t engine_lock;
    pthread_t feeder;
    sem_t wake;
#endif
    struct TrAudioEngine *next;
} TrAudioEngine;

// Only the control thread and feeder take this lock. The callback doesn't touch
// the graph, voices, Steam Audio state, or any synchronization object.
static void lock_engine(TrAudioEngine *e) {
#ifdef _WIN32
    AcquireSRWLockExclusive(&e->engine_lock);
#else
    pthread_mutex_lock(&e->engine_lock);
#endif
}

static void unlock_engine(TrAudioEngine *e) {
#ifdef _WIN32
    ReleaseSRWLockExclusive(&e->engine_lock);
#else
    pthread_mutex_unlock(&e->engine_lock);
#endif
}

// Validate opaque handles without dereferencing arbitrary addresses. As for the
// other control APIs, callers must finish using an engine before destroying it.
static ma_spinlock engines_lock;
static TrAudioEngine *engines;

static TrAudioEngine *lookup_engine(uint64_t handle, int remove) {
    if (!handle) return NULL;
    ma_spinlock_lock(&engines_lock);
    TrAudioEngine **link = &engines;
    while (*link && (uint64_t)(uintptr_t)*link != handle) link = &(*link)->next;
    TrAudioEngine *e = *link;
    if (e && remove) *link = e->next;
    ma_spinlock_unlock(&engines_lock);
    return e;
}

static uint64_t tr_audio_now_us(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = { 0 };
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (uint64_t)((now.QuadPart * 1000000LL) / (freq.QuadPart ? freq.QuadPart : 1LL));
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000LL);
#endif
}

static IPLVector3 vec3_norm(float x, float y, float z, float fx, float fy, float fz) {
    float len = sqrtf(x * x + y * y + z * z);
    if (len < 1e-6f) {
        IPLVector3 v = { fx, fy, fz };
        return v;
    }
    IPLVector3 v = { x / len, y / len, z / len };
    return v;
}

static IPLVector3 vec3_cross(IPLVector3 a, IPLVector3 b) {
    IPLVector3 r = {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
    return r;
}

static IPLCoordinateSpace3 make_listener_space(const TrAudioEngine *e) {
    IPLVector3 ahead = vec3_norm(e->listener_fwd[0], e->listener_fwd[1], e->listener_fwd[2], 0.0f, 0.0f, -1.0f);
    IPLVector3 up    = vec3_norm(e->listener_up[0], e->listener_up[1], e->listener_up[2], 0.0f, 1.0f, 0.0f);
    IPLVector3 right = vec3_cross(ahead, up);
    right = vec3_norm(right.x, right.y, right.z, 1.0f, 0.0f, 0.0f);
    up = vec3_cross(right, ahead);
    up = vec3_norm(up.x, up.y, up.z, 0.0f, 1.0f, 0.0f);

    IPLCoordinateSpace3 cs;
    cs.right  = right;
    cs.up     = up;
    cs.ahead  = ahead;
    cs.origin.x = e->listener_pos[0];
    cs.origin.y = e->listener_pos[1];
    cs.origin.z = e->listener_pos[2];
    return cs;
}

static void *load_phonon_library(void) {
#ifdef _WIN32
    HMODULE mod = NULL;
    wchar_t path[1024];

    // 1. Explicit override env var (optional)
    if (GetEnvironmentVariableW(L"THREERT_STEAM_AUDIO_DLL", path, 1024) > 0) {
        mod = LoadLibraryExW(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (mod) return (void *)mod;
    }

    // 2. Alongside executable: <exe_dir>\audio\phonon.dll, <exe_dir>\phonon.dll, and walking up to repo third_party
    wchar_t exe_path[1024];
    DWORD n = GetModuleFileNameW(NULL, exe_path, 1024);
    if (n > 0 && n < 1024) {
        wchar_t dir[1024];
        wcsncpy(dir, exe_path, 1023);
        dir[1023] = L'\0';
        wchar_t *slash = wcsrchr(dir, L'\\');
        if (slash) *slash = L'\0';

        // Try <exe_dir>\audio\phonon.dll and <exe_dir>\phonon.dll
        _snwprintf(path, 1023, L"%ls\\audio\\phonon.dll", dir);
        path[1023] = L'\0';
        mod = LoadLibraryExW(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (mod) return (void *)mod;

        _snwprintf(path, 1023, L"%ls\\phonon.dll", dir);
        path[1023] = L'\0';
        mod = LoadLibraryExW(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (mod) return (void *)mod;

        // Walk up parent directories (supports Blood test runners & dev builds inside out/)
        wchar_t walk[1024];
        wcsncpy(walk, dir, 1023);
        walk[1023] = L'\0';
        for (int depth = 0; depth < 6; ++depth) {
            _snwprintf(path, 1023, L"%ls\\third_party\\steamaudio\\bin\\x64\\phonon.dll", walk);
            path[1023] = L'\0';
            mod = LoadLibraryExW(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
            if (mod) return (void *)mod;

            _snwprintf(path, 1023, L"%ls\\out\\audio\\phonon.dll", walk);
            path[1023] = L'\0';
            mod = LoadLibraryExW(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
            if (mod) return (void *)mod;

            wchar_t *p = wcsrchr(walk, L'\\');
            if (!p) break;
            *p = L'\0';
        }
    }

    // 3. Current working directory (e.g., `blood test` invoked from native/ or a host workspace)
    wchar_t cwd[1024];
    if (GetCurrentDirectoryW(1024, cwd) > 0) {
        const wchar_t *rels[4] = {
            L"audio\\phonon.dll",
            L"out\\audio\\phonon.dll",
            L"third_party\\steamaudio\\bin\\x64\\phonon.dll",
            L"..\\..\\threert\\native\\third_party\\steamaudio\\bin\\x64\\phonon.dll"
        };
        for (int i = 0; i < 4; ++i) {
            _snwprintf(path, 1023, L"%ls\\%ls", cwd, rels[i]);
            path[1023] = L'\0';
            mod = LoadLibraryExW(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
            if (mod) return (void *)mod;
        }
    }

    // 4. THREERT_VENDOR_SDK_ROOT
    wchar_t root[1024];
    if (GetEnvironmentVariableW(L"THREERT_VENDOR_SDK_ROOT", root, 1024) > 0) {
        _snwprintf(path, 1023, L"%ls\\steamaudio\\bin\\x64\\phonon.dll", root);
        path[1023] = L'\0';
        mod = LoadLibraryExW(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (mod) return (void *)mod;
    }

    return NULL;
#else
    const char *cands[4] = {
        "./audio/libphonon.so",
        "./libphonon.so",
        "third_party/steamaudio/bin/linux64/libphonon.so",
        "libphonon.so"
    };
    for (int i = 0; i < 4; ++i) {
        void *h = dlopen(cands[i], RTLD_LAZY);
        if (h) return h;
    }
    return NULL;
#endif
}

static void *load_phonon_sym(void *lib, const char *name) {
#ifdef _WIN32
    return (void *)GetProcAddress((HMODULE)lib, name);
#else
    return dlsym(lib, name);
#endif
}

static int steam_audio_init(TrAudioEngine *e) {
    SteamAudioState *sa = &e->sa;
    memset(sa, 0, sizeof(*sa));
    sa->last_occlusion = 1.0f;

    void *lib = load_phonon_library();
    if (!lib) return 0;

    SteamAudioApi *a = &sa->api;
    a->lib = lib;

#define LOAD_SA(field, sym) \
    a->field = (PFN_##sym)load_phonon_sym(lib, #sym); \
    if (!a->field) { goto fail_lib; }

    LOAD_SA(ContextCreate,               iplContextCreate);
    LOAD_SA(ContextRelease,              iplContextRelease);
    LOAD_SA(CalculateRelativeDirection,  iplCalculateRelativeDirection);
    LOAD_SA(HRTFCreate,                  iplHRTFCreate);
    LOAD_SA(HRTFRelease,                 iplHRTFRelease);
    LOAD_SA(SceneCreate,                 iplSceneCreate);
    LOAD_SA(SceneRelease,                iplSceneRelease);
    LOAD_SA(SceneCommit,                 iplSceneCommit);
    LOAD_SA(StaticMeshCreate,            iplStaticMeshCreate);
    LOAD_SA(StaticMeshRelease,           iplStaticMeshRelease);
    LOAD_SA(StaticMeshAdd,               iplStaticMeshAdd);
    LOAD_SA(StaticMeshRemove,            iplStaticMeshRemove);
    LOAD_SA(SimulatorCreate,             iplSimulatorCreate);
    LOAD_SA(SimulatorRelease,            iplSimulatorRelease);
    LOAD_SA(SimulatorSetScene,           iplSimulatorSetScene);
    LOAD_SA(SimulatorSetSharedInputs,    iplSimulatorSetSharedInputs);
    LOAD_SA(SimulatorCommit,             iplSimulatorCommit);
    LOAD_SA(SimulatorRunDirect,          iplSimulatorRunDirect);
    a->SimulatorRunReflections = (PFN_iplSimulatorRunReflections)load_phonon_sym(lib, "iplSimulatorRunReflections");
    LOAD_SA(SourceCreate,                iplSourceCreate);
    LOAD_SA(SourceRelease,               iplSourceRelease);
    LOAD_SA(SourceAdd,                   iplSourceAdd);
    LOAD_SA(SourceRemove,                iplSourceRemove);
    LOAD_SA(SourceSetInputs,             iplSourceSetInputs);
    LOAD_SA(SourceGetOutputs,            iplSourceGetOutputs);
    LOAD_SA(DirectEffectCreate,          iplDirectEffectCreate);
    LOAD_SA(DirectEffectRelease,         iplDirectEffectRelease);
    LOAD_SA(DirectEffectReset,           iplDirectEffectReset);
    LOAD_SA(DirectEffectApply,           iplDirectEffectApply);
    LOAD_SA(BinauralEffectCreate,        iplBinauralEffectCreate);
    LOAD_SA(BinauralEffectRelease,       iplBinauralEffectRelease);
    LOAD_SA(BinauralEffectReset,         iplBinauralEffectReset);
    LOAD_SA(BinauralEffectApply,         iplBinauralEffectApply);
    LOAD_SA(ReflectionEffectCreate,      iplReflectionEffectCreate);
    LOAD_SA(ReflectionEffectRelease,     iplReflectionEffectRelease);
    LOAD_SA(ReflectionEffectReset,       iplReflectionEffectReset);
    LOAD_SA(ReflectionEffectApply,       iplReflectionEffectApply);
#undef LOAD_SA

    a->loaded = 1u;

    IPLContextSettings ctx_cfg;
    memset(&ctx_cfg, 0, sizeof(ctx_cfg));
    ctx_cfg.version   = STEAMAUDIO_VERSION;
    ctx_cfg.simdLevel = IPL_SIMDLEVEL_AVX2;
    if (a->ContextCreate(&ctx_cfg, &sa->ctx) != IPL_STATUS_SUCCESS) {
        goto fail_lib;
    }

    IPLAudioSettings aud_cfg;
    aud_cfg.samplingRate = (IPLint32)e->sample_rate;
    aud_cfg.frameSize    = TR_SA_FRAME_SIZE;

    IPLHRTFSettings hrtf_cfg;
    memset(&hrtf_cfg, 0, sizeof(hrtf_cfg));
    hrtf_cfg.type     = IPL_HRTFTYPE_DEFAULT;
    hrtf_cfg.volume   = 1.0f;
    hrtf_cfg.normType = IPL_HRTFNORMTYPE_NONE;
    if (a->HRTFCreate(sa->ctx, &aud_cfg, &hrtf_cfg, &sa->hrtf) == IPL_STATUS_SUCCESS) {
        sa->hrtf_active = 1u;
    }

    IPLSceneSettings scene_cfg;
    memset(&scene_cfg, 0, sizeof(scene_cfg));
    scene_cfg.type = IPL_SCENETYPE_DEFAULT;
    if (a->SceneCreate(sa->ctx, &scene_cfg, &sa->scene) != IPL_STATUS_SUCCESS) {
        goto fail_ctx;
    }
    a->SceneCommit(sa->scene);

    IPLSimulationSettings sim_cfg;
    memset(&sim_cfg, 0, sizeof(sim_cfg));
    sim_cfg.flags                  = (IPLSimulationFlags)(IPL_SIMULATIONFLAGS_DIRECT | IPL_SIMULATIONFLAGS_REFLECTIONS);
    sim_cfg.sceneType              = IPL_SCENETYPE_DEFAULT;
    sim_cfg.reflectionType         = IPL_REFLECTIONEFFECTTYPE_PARAMETRIC;
    sim_cfg.maxNumOcclusionSamples = 16;
    sim_cfg.maxNumRays             = 256;
    sim_cfg.numDiffuseSamples      = 32;
    sim_cfg.maxDuration            = 2.0f;
    sim_cfg.maxOrder               = 1;
    sim_cfg.maxNumSources          = 8;
    sim_cfg.numThreads             = 1;
    sim_cfg.samplingRate           = (IPLint32)e->sample_rate;
    sim_cfg.frameSize              = TR_SA_FRAME_SIZE;
    if (a->SimulatorCreate(sa->ctx, &sim_cfg, &sa->simulator) != IPL_STATUS_SUCCESS) {
        goto fail_ctx;
    }
    a->SimulatorSetScene(sa->simulator, sa->scene);

    IPLSourceSettings src_cfg;
    src_cfg.flags = (IPLSimulationFlags)(IPL_SIMULATIONFLAGS_DIRECT | IPL_SIMULATIONFLAGS_REFLECTIONS);
    if (a->SourceCreate(sa->simulator, &src_cfg, &sa->probe_source) != IPL_STATUS_SUCCESS) {
        goto fail_ctx;
    }
    a->SourceAdd(sa->probe_source, sa->simulator);
    a->SimulatorCommit(sa->simulator);

    IPLDirectEffectSettings dfx_cfg;
    dfx_cfg.numChannels = 1;
    if (a->DirectEffectCreate(sa->ctx, &aud_cfg, &dfx_cfg, &sa->direct_fx) != IPL_STATUS_SUCCESS) {
        goto fail_ctx;
    }

    if (sa->hrtf_active) {
        IPLBinauralEffectSettings bfx_cfg;
        bfx_cfg.hrtf = sa->hrtf;
        if (a->BinauralEffectCreate(sa->ctx, &aud_cfg, &bfx_cfg, &sa->binaural_fx) != IPL_STATUS_SUCCESS) {
            sa->hrtf_active = 0u;
        }
    }

    IPLReflectionEffectSettings rfx_cfg;
    memset(&rfx_cfg, 0, sizeof(rfx_cfg));
    rfx_cfg.type        = IPL_REFLECTIONEFFECTTYPE_PARAMETRIC;
    rfx_cfg.irSize      = (IPLint32)(e->sample_rate * 2u);
    rfx_cfg.numChannels = 1;
    a->ReflectionEffectCreate(sa->ctx, &aud_cfg, &rfx_cfg, &sa->reverb_fx);

    sa->active = 1u;
    sa->cockpit_cutoff_hz = 1850.0f;
    sa->last_doppler_pitch = 1.0f;
    return 1;

fail_ctx:
    if (sa->reverb_fx)    a->ReflectionEffectRelease(&sa->reverb_fx);
    if (sa->binaural_fx)  a->BinauralEffectRelease(&sa->binaural_fx);
    if (sa->direct_fx)    a->DirectEffectRelease(&sa->direct_fx);
    if (sa->probe_source) a->SourceRelease(&sa->probe_source);
    if (sa->simulator)    a->SimulatorRelease(&sa->simulator);
    if (sa->scene)        a->SceneRelease(&sa->scene);
    if (sa->hrtf)         a->HRTFRelease(&sa->hrtf);
    if (sa->ctx)          a->ContextRelease(&sa->ctx);
fail_lib:
#ifdef _WIN32
    if (lib) FreeLibrary((HMODULE)lib);
#else
    if (lib) dlclose(lib);
#endif
    memset(sa, 0, sizeof(*sa));
    sa->last_occlusion = 1.0f;
    return 0;
}

static void steam_audio_shutdown(TrAudioEngine *e) {
    SteamAudioState *sa = &e->sa;
    if (!sa->api.loaded) return;
    SteamAudioApi *a = &sa->api;
    for (uint32_t i = 0u; i < sa->mesh_count; ++i) {
        if (sa->meshes[i]) {
            a->StaticMeshRemove(sa->meshes[i], sa->scene);
            a->StaticMeshRelease(&sa->meshes[i]);
        }
    }
    sa->mesh_count = 0u;
    if (sa->reverb_fx)    a->ReflectionEffectRelease(&sa->reverb_fx);
    if (sa->binaural_fx)  a->BinauralEffectRelease(&sa->binaural_fx);
    if (sa->direct_fx)    a->DirectEffectRelease(&sa->direct_fx);
    if (sa->probe_source) {
        if (sa->simulator) a->SourceRemove(sa->probe_source, sa->simulator);
        a->SourceRelease(&sa->probe_source);
    }
    if (sa->simulator)    a->SimulatorRelease(&sa->simulator);
    if (sa->scene)        a->SceneRelease(&sa->scene);
    if (sa->hrtf)         a->HRTFRelease(&sa->hrtf);
    if (sa->ctx)          a->ContextRelease(&sa->ctx);
#ifdef _WIN32
    if (a->lib) FreeLibrary((HMODULE)a->lib);
#else
    if (a->lib) dlclose(a->lib);
#endif
    memset(sa, 0, sizeof(*sa));
}

static IPLMaterial steam_audio_material_for(uint32_t mat_id) {
    IPLMaterial m;
    if (mat_id == TR_AUDIO_MAT_METAL) {
        // Heavy armored hull / metal bulkhead plating: strong specular reflection, very low transmission
        m.absorption[0]   = 0.16f; m.absorption[1]   = 0.06f; m.absorption[2]   = 0.05f;
        m.scattering      = 0.15f;
        m.transmission[0] = 0.04f; m.transmission[1] = 0.015f; m.transmission[2] = 0.005f;
    } else if (mat_id == TR_AUDIO_MAT_WOOD) {
        // Dense forest timber canopy
        m.absorption[0]   = 0.18f; m.absorption[1]   = 0.24f; m.absorption[2]   = 0.36f;
        m.scattering      = 0.55f;
        m.transmission[0] = 0.08f; m.transmission[1] = 0.03f; m.transmission[2] = 0.01f;
    } else if (mat_id == TR_AUDIO_MAT_CONCRETE) {
        // Reinforced bunker concrete
        m.absorption[0]   = 0.06f; m.absorption[1]   = 0.08f; m.absorption[2]   = 0.10f;
        m.scattering      = 0.25f;
        m.transmission[0] = 0.02f; m.transmission[1] = 0.004f; m.transmission[2] = 0.001f;
    } else {
        // TR_AUDIO_MAT_ROCK: arid canyon cliffs & bedrock
        m.absorption[0]   = 0.12f; m.absorption[1]   = 0.18f; m.absorption[2]   = 0.24f;
        m.scattering      = 0.35f;
        m.transmission[0] = 0.02f; m.transmission[1] = 0.003f; m.transmission[2] = 0.001f;
    }
    return m;
}

static void steam_audio_reverb_params(uint32_t preset, float rt60[3], float *wet_gain, uint32_t *tail_frames, uint32_t sr) {
    if (preset == TR_AUDIO_REVERB_CANYON) {
        rt60[0] = 1.65f; rt60[1] = 1.35f; rt60[2] = 0.85f;
        *wet_gain = 0.42f;
        *tail_frames = (sr * 3u) / 4u; // 0.75s audible canyon echo tail
    } else if (preset == TR_AUDIO_REVERB_FOREST) {
        rt60[0] = 0.70f; rt60[1] = 0.52f; rt60[2] = 0.28f;
        *wet_gain = 0.24f;
        *tail_frames = sr / 3u;
    } else if (preset == TR_AUDIO_REVERB_BRIDGE) {
        rt60[0] = 0.95f; rt60[1] = 1.10f; rt60[2] = 0.80f;
        *wet_gain = 0.38f;
        *tail_frames = sr / 2u; // 0.50s metallic bridge / hangar tail
    } else {
        rt60[0] = 0.0f; rt60[1] = 0.0f; rt60[2] = 0.0f;
        *wet_gain = 0.0f;
        *tail_frames = 0u;
    }
}

static IPLDirectEffectParams steam_audio_simulate_direct(
    TrAudioEngine *e,
    float sx, float sy, float sz,
    float min_dist
) {
    IPLDirectEffectParams out;
    memset(&out, 0, sizeof(out));
    out.flags = (IPLDirectEffectFlags)(
        IPL_DIRECTEFFECTFLAGS_APPLYDISTANCEATTENUATION |
        IPL_DIRECTEFFECTFLAGS_APPLYAIRABSORPTION |
        IPL_DIRECTEFFECTFLAGS_APPLYOCCLUSION |
        IPL_DIRECTEFFECTFLAGS_APPLYTRANSMISSION
    );
    out.transmissionType    = IPL_TRANSMISSIONTYPE_FREQDEPENDENT;
    out.distanceAttenuation = 1.0f;
    out.airAbsorption[0] = out.airAbsorption[1] = out.airAbsorption[2] = 1.0f;
    out.directivity = 1.0f;
    out.occlusion = 1.0f;
    out.transmission[0] = out.transmission[1] = out.transmission[2] = 0.0f;

    SteamAudioState *sa = &e->sa;
    if (!sa->active) return out;

    SteamAudioApi *a = &sa->api;
    if (sa->scene_dirty) {
        a->SceneCommit(sa->scene);
        a->SimulatorCommit(sa->simulator);
        sa->scene_dirty = 0u;
    }

    IPLSimulationSharedInputs shared;
    memset(&shared, 0, sizeof(shared));
    shared.listener = make_listener_space(e);
    a->SimulatorSetSharedInputs(sa->simulator, IPL_SIMULATIONFLAGS_DIRECT, &shared);

    IPLSimulationInputs in;
    memset(&in, 0, sizeof(in));
    in.flags = IPL_SIMULATIONFLAGS_DIRECT;
    in.directFlags = (IPLDirectSimulationFlags)(
        IPL_DIRECTSIMULATIONFLAGS_DISTANCEATTENUATION |
        IPL_DIRECTSIMULATIONFLAGS_AIRABSORPTION |
        IPL_DIRECTSIMULATIONFLAGS_OCCLUSION |
        IPL_DIRECTSIMULATIONFLAGS_TRANSMISSION
    );
    in.source.right.x  = 1.0f;
    in.source.up.y     = 1.0f;
    in.source.ahead.z  = -1.0f;
    in.source.origin.x = sx;
    in.source.origin.y = sy;
    in.source.origin.z = sz;
    in.distanceAttenuationModel.type        = IPL_DISTANCEATTENUATIONTYPE_INVERSEDISTANCE;
    in.distanceAttenuationModel.minDistance = (min_dist > 0.1f) ? min_dist : 1.0f;
    in.airAbsorptionModel.type              = IPL_AIRABSORPTIONTYPE_DEFAULT;
    in.occlusionType                        = IPL_OCCLUSIONTYPE_RAYCAST;
    in.occlusionRadius                      = 0.5f;
    in.numOcclusionSamples                  = 8;
    in.numTransmissionRays                  = 4;

    a->SourceSetInputs(sa->probe_source, IPL_SIMULATIONFLAGS_DIRECT, &in);
    a->SimulatorRunDirect(sa->simulator);

    IPLSimulationOutputs sim_out;
    memset(&sim_out, 0, sizeof(sim_out));
    a->SourceGetOutputs(sa->probe_source, IPL_SIMULATIONFLAGS_DIRECT, &sim_out);

    // Steam Audio's iplSourceGetOutputs populates the scalar/EQ outputs; the caller sets which DirectEffect flags to apply.
    sim_out.direct.flags = (IPLDirectEffectFlags)(
        IPL_DIRECTEFFECTFLAGS_APPLYDISTANCEATTENUATION |
        IPL_DIRECTEFFECTFLAGS_APPLYAIRABSORPTION |
        IPL_DIRECTEFFECTFLAGS_APPLYOCCLUSION |
        IPL_DIRECTEFFECTFLAGS_APPLYTRANSMISSION
    );
    sim_out.direct.transmissionType = IPL_TRANSMISSIONTYPE_FREQDEPENDENT;

    sa->rays_traced += 1u;
    sa->last_occlusion = sim_out.direct.occlusion;
    return sim_out.direct;
}

static void release_voice(AudioVoice *v) {
    if (!v || !v->in_use) return;
    ma_sound_uninit(&v->sound);
    ma_audio_buffer_uninit(&v->buffer);
    if (v->processed_pcm) {
        free(v->processed_pcm);
        v->processed_pcm = NULL;
    }
    v->in_use = 0u;
}

static void release_slot(AudioSlot *s) {
    if (!s) return;
    if (s->pcm) {
        free(s->pcm);
        s->pcm = NULL;
    }
    s->frames = 0u;
    s->channels = 0u;
    s->sample_rate = 0u;
}

// The feeder and explicit producer calls serialize here. Never render beyond
// available space: a full ring must not advance a voice's playback cursor.
static uint32_t pump_locked(TrAudioEngine *e, uint32_t max_frames) {
    uint32_t room = e->spsc.usable_cap - tr_spsc_queued(&e->spsc);
    if (max_frames > room) max_frames = room;
    uint32_t pushed = 0u;
    float pcm[512 * 2];
    while (pushed < max_frames) {
        uint32_t n = max_frames - pushed;
        if (n > 512u) n = 512u;
        ma_uint64 got = 0u;
        if (ma_engine_read_pcm_frames(&e->engine, pcm, n, &got) != MA_SUCCESS || !got) break;
        uint32_t put = tr_spsc_push(&e->spsc, pcm, (uint32_t)got);
        pushed += put;
        if (put < got) atomic_fetch_add(&e->overruns, 1u);
        if (put < n) break;
    }
    atomic_fetch_add_explicit(&e->frames_pushed, pushed, memory_order_relaxed);
    return pushed;
}

static uint32_t consume_frames(TrAudioEngine *e, float *out, uint32_t frames) {
    uint32_t got = tr_spsc_pop(&e->spsc, out, frames);
    atomic_fetch_add_explicit(&e->frames_popped, got, memory_order_relaxed);
    if (got < frames) atomic_fetch_add_explicit(&e->underruns, 1u, memory_order_relaxed);
    return got;
}

// Real-time path: two bounded copies, silence on short reads, lock-free counters.
static void playback_data(ma_device *device, void *output, const void *input, ma_uint32 frames) {
    (void)input;
    consume_frames((TrAudioEngine *)device->pUserData, (float *)output, frames);
}

static void wake_feeder(TrAudioEngine *e) {
    if (e->headless) return;
#ifdef _WIN32
    SetEvent(e->wake);
#else
    sem_post(&e->wake);
#endif
}

static void wait_feeder(TrAudioEngine *e, uint32_t ms) {
#ifdef _WIN32
    WaitForSingleObject(e->wake, ms);
#else
    struct timespec until;
    clock_gettime(CLOCK_REALTIME, &until);
    until.tv_nsec += (long)ms * 1000000L;
    until.tv_sec += until.tv_nsec / 1000000000L;
    until.tv_nsec %= 1000000000L;
    sem_timedwait(&e->wake, &until);
#endif
}

static void signal_hotplug(TrAudioEngine *e) {
    atomic_fetch_add(&e->hotplug_events, 1u);
    atomic_store(&e->device_lost, 1u);
    wake_feeder(e);
}

static void playback_notification(const ma_device_notification *n) {
    TrAudioEngine *e = (TrAudioEngine *)n->pDevice->pUserData;
    if (!atomic_load(&e->watch_device)) return; // ignore our own intentional stop
    if (n->type == ma_device_notification_type_stopped || n->type == ma_device_notification_type_rerouted) {
        if (n->type == ma_device_notification_type_stopped) atomic_store(&e->device_active, 0u);
        signal_hotplug(e);
    }
}

#ifdef _WIN32
// Adapted from Fletch's IMMNotificationClient (MIT notice in tr_spsc_audio.h).
// The COM object can outlive its engine. Detach under the exclusive lock before
// unregistering; never call out to COM while holding the callback's lock.
typedef struct TrEndpointClient {
    IMMNotificationClient iface;
    volatile LONG refs;
    SRWLOCK lock;
    TrAudioEngine *engine;
} TrEndpointClient;

static HRESULT STDMETHODCALLTYPE endpoint_query(IMMNotificationClient *self, REFIID iid, void **out) {
    if (!out) return E_POINTER;
    *out = NULL;
    // Use the vendored WASAPI backend's local IIDs; no uuid.lib dependency.
    if (!iid || (memcmp(iid, &MA_IID_IUnknown, sizeof(GUID)) &&
                 memcmp(iid, &MA_IID_IMMNotificationClient, sizeof(GUID)))) return E_NOINTERFACE;
    self->lpVtbl->AddRef(self);
    *out = self;
    return S_OK;
}

static ULONG STDMETHODCALLTYPE endpoint_addref(IMMNotificationClient *self) {
    return (ULONG)InterlockedIncrement(&((TrEndpointClient *)self)->refs);
}

static ULONG STDMETHODCALLTYPE endpoint_release(IMMNotificationClient *self) {
    TrEndpointClient *c = (TrEndpointClient *)self;
    LONG refs = InterlockedDecrement(&c->refs);
    if (!refs) free(c);
    return (ULONG)refs;
}

static HRESULT STDMETHODCALLTYPE endpoint_state(IMMNotificationClient *self, LPCWSTR id, DWORD state) {
    (void)self; (void)id; (void)state; return S_OK;
}
static HRESULT STDMETHODCALLTYPE endpoint_change(IMMNotificationClient *self, LPCWSTR id) {
    (void)self; (void)id; return S_OK;
}
static HRESULT STDMETHODCALLTYPE endpoint_property(IMMNotificationClient *self, LPCWSTR id, const PROPERTYKEY key) {
    (void)self; (void)id; (void)key; return S_OK;
}
static HRESULT STDMETHODCALLTYPE endpoint_default(IMMNotificationClient *self, EDataFlow flow, ERole role, LPCWSTR id) {
    (void)id;
    if (flow == eRender && role == eConsole) {
        TrEndpointClient *c = (TrEndpointClient *)self;
        AcquireSRWLockShared(&c->lock);
        if (c->engine) signal_hotplug(c->engine);
        ReleaseSRWLockShared(&c->lock);
    }
    return S_OK;
}

static IMMNotificationClientVtbl endpoint_vtbl = {
    endpoint_query, endpoint_addref, endpoint_release, endpoint_state,
    endpoint_change, endpoint_change, endpoint_default, endpoint_property
};

static TrEndpointClient *watch_endpoint(TrAudioEngine *e, IMMDeviceEnumerator *enumerator) {
    TrEndpointClient *c = (TrEndpointClient *)calloc(1u, sizeof(*c));
    if (!c) return NULL;
    c->iface.lpVtbl = &endpoint_vtbl;
    c->refs = 1;
    c->engine = e;
    InitializeSRWLock(&c->lock);
    if (FAILED(enumerator->lpVtbl->RegisterEndpointNotificationCallback(enumerator, &c->iface))) {
        endpoint_release(&c->iface);
        return NULL;
    }
    return c;
}

static void unwatch_endpoint(IMMDeviceEnumerator *enumerator, TrEndpointClient *c) {
    if (c) {
        AcquireSRWLockExclusive(&c->lock);
        c->engine = NULL;
        ReleaseSRWLockExclusive(&c->lock);
        enumerator->lpVtbl->UnregisterEndpointNotificationCallback(enumerator, &c->iface);
    }
    if (enumerator) enumerator->lpVtbl->Release(enumerator);
    if (c) endpoint_release(&c->iface);
}
#endif

// Keep roughly 33 ms of lookahead, not the entire 8192-frame safety margin.
static void top_up_locked(TrAudioEngine *e) {
    uint32_t target = e->sample_rate / 30u;
    if (target < 512u) target = 512u;
    uint32_t queued = tr_spsc_queued(&e->spsc);
    if (queued < target) pump_locked(e, target - queued);
}

static void close_playback(TrAudioEngine *e) {
    if (!atomic_exchange(&e->watch_device, 0u)) return;
    atomic_store(&e->device_active, 0u);
    ma_device_uninit(&e->device); // waits for the last data callback to exit
}

static int open_playback(TrAudioEngine *e, int watching_endpoint) {
    ma_device_config cfg = ma_device_config_init(ma_device_type_playback);
    cfg.playback.format = ma_format_f32;
    cfg.playback.channels = 2u;
    cfg.sampleRate = e->sample_rate;
    cfg.periodSizeInMilliseconds = 10u;
    cfg.noPreSilencedOutputBuffer = MA_TRUE;
    cfg.dataCallback = playback_data;
    cfg.notificationCallback = playback_notification;
    cfg.pUserData = e;
    // Avoid two independent automatic WASAPI reroutes for the same change.
    cfg.wasapi.noAutoStreamRouting = watching_endpoint ? MA_TRUE : MA_FALSE;
    if (ma_device_init(NULL, &cfg, &e->device) != MA_SUCCESS) return 0;
    atomic_store(&e->watch_device, 1u);
    top_up_locked(e);
    if (ma_device_start(&e->device) != MA_SUCCESS) {
        close_playback(e);
        tr_spsc_clear_consumer(&e->spsc);
        return 0;
    }
    atomic_store(&e->device_active, 1u);
    return 1;
}

// Only the feeder owns a live device. Claim the pending signal as 'recovering'
// (2); a new notification during reopen stores 1 and survives the final CAS.
static uint32_t recover_locked(TrAudioEngine *e, int watching_endpoint) {
    if (!atomic_load(&e->device_lost)) return 0u;
    atomic_store(&e->device_lost, 2u);
    close_playback(e);
    tr_spsc_clear_consumer(&e->spsc);
    if (!e->headless && !open_playback(e, watching_endpoint)) {
        atomic_store(&e->device_lost, 1u); // endpoint may not yet be available
        return 0u;
    }
    atomic_fetch_add(&e->device_recoveries, 1u);
    uint32_t recovering = 2u;
    atomic_compare_exchange_strong(&e->device_lost, &recovering, 0u);
    return 1u;
}

#ifdef _WIN32
static DWORD WINAPI feeder_main(LPVOID arg) {
#else
static void *feeder_main(void *arg) {
#endif
    TrAudioEngine *e = (TrAudioEngine *)arg;
    int watching_endpoint = 0;
#ifdef _WIN32
    HRESULT hr = CoInitializeEx(NULL, COINIT_MULTITHREADED);
    IMMDeviceEnumerator *enumerator = NULL;
    TrEndpointClient *client = NULL;
    if ((SUCCEEDED(hr) || hr == RPC_E_CHANGED_MODE) &&
        SUCCEEDED(CoCreateInstance(&MA_CLSID_MMDeviceEnumerator, NULL, CLSCTX_ALL,
                                   &MA_IID_IMMDeviceEnumerator, (void **)&enumerator)) && enumerator) {
        client = watch_endpoint(e, enumerator);
        watching_endpoint = client != NULL;
    }
#endif
    // A missing endpoint leaves a fully operational manual mixer. Keep the
    // listener alive so plugging in the first device can still start playback.
    open_playback(e, watching_endpoint);
    ma_event_signal(&e->ready);
    while (!atomic_load(&e->stopping)) {
        uint32_t requested = 1u;
        int poll = atomic_compare_exchange_strong(&e->poll_requested, &requested, 2u);
        lock_engine(e);
        recover_locked(e, watching_endpoint);
        if (atomic_load(&e->device_active)) top_up_locked(e);
        unlock_engine(e);
        if (poll) ma_event_signal(&e->ready);
        wait_feeder(e, atomic_load(&e->device_active) ? 3u : 500u);
    }
    // Unregister and uninitialize on the same COM apartment that opened them.
#ifdef _WIN32
    unwatch_endpoint(enumerator, client);
#endif
    close_playback(e);
#ifdef _WIN32
    if (SUCCEEDED(hr)) CoUninitialize();
#endif
    return 0;
}

static int start_feeder(TrAudioEngine *e) {
    if (ma_event_init(&e->ready) != MA_SUCCESS) return 0;
#ifdef _WIN32
    e->wake = CreateEventW(NULL, FALSE, FALSE, NULL);
    if (e->wake) {
        e->feeder = CreateThread(NULL, 0, feeder_main, e, 0, NULL);
        if (e->feeder) {
            ma_event_wait(&e->ready);
            return 1;
        }
        CloseHandle(e->wake);
    }
#else
    if (sem_init(&e->wake, 0, 0) == 0) {
        if (pthread_create(&e->feeder, NULL, feeder_main, e) == 0) {
            ma_event_wait(&e->ready);
            return 1;
        }
        sem_destroy(&e->wake);
    }
#endif
    ma_event_uninit(&e->ready);
    return 0;
}

static void stop_feeder(TrAudioEngine *e) {
    if (e->headless) return;
    atomic_store(&e->stopping, 1u);
    wake_feeder(e);
#ifdef _WIN32
    WaitForSingleObject(e->feeder, INFINITE);
    CloseHandle(e->feeder);
    CloseHandle(e->wake);
#else
    pthread_join(e->feeder, NULL);
    sem_destroy(&e->wake);
#endif
    ma_event_uninit(&e->ready);
}

uint32_t tr_audio_ring_stats(uint64_t handle, TrAudioRingStats *stats_out) {
    TrAudioEngine *e = lookup_engine(handle, 0);
    if (!e || !stats_out) return 0u;
    stats_out->ring_capacity_frames = e->spsc.usable_cap;
    stats_out->queued_frames = tr_spsc_queued(&e->spsc);
    stats_out->device_active = atomic_load(&e->device_active);
    stats_out->device_lost = atomic_load(&e->device_lost) != 0u;
    stats_out->frames_pushed = atomic_load(&e->frames_pushed);
    stats_out->frames_popped = atomic_load(&e->frames_popped);
    stats_out->underruns = atomic_load(&e->underruns);
    stats_out->overruns = atomic_load(&e->overruns);
    stats_out->hotplug_events = atomic_load(&e->hotplug_events);
    stats_out->device_recoveries = atomic_load(&e->device_recoveries);
    return 1u;
}

uint32_t tr_audio_push_ring_f32(uint64_t handle, const float *stereo_pcm, size_t stereo_floats_len) {
    TrAudioEngine *e = lookup_engine(handle, 0);
    size_t frames = stereo_floats_len / 2u;
    if (!e || !stereo_pcm || !frames) return 0u;
    lock_engine(e);
    uint32_t pushed = tr_spsc_push(&e->spsc, stereo_pcm, frames > UINT32_MAX ? UINT32_MAX : (uint32_t)frames);
    atomic_fetch_add(&e->frames_pushed, pushed);
    if (pushed < frames) atomic_fetch_add(&e->overruns, 1u);
    unlock_engine(e);
    return pushed;
}

uint32_t tr_audio_pop_ring_f32(uint64_t handle, float *stereo_out, size_t stereo_floats_len) {
    TrAudioEngine *e = lookup_engine(handle, 0);
    size_t frames = stereo_floats_len / 2u;
    if (!e || !stereo_out || !frames || frames > UINT32_MAX || stereo_floats_len > SIZE_MAX / sizeof(float)) return 0u;
    lock_engine(e);
    // Never race the live consumer, even if the endpoint is currently stopping.
    uint32_t got = 0u;
    if (atomic_load(&e->watch_device)) memset(stereo_out, 0, frames * 2u * sizeof(float));
    else got = consume_frames(e, stereo_out, (uint32_t)frames);
    unlock_engine(e);
    return got;
}

uint32_t tr_audio_pump_ring(uint64_t handle, uint32_t max_frames) {
    TrAudioEngine *e = lookup_engine(handle, 0);
    if (!e || !max_frames) return 0u;
    lock_engine(e);
    uint32_t pushed = pump_locked(e, max_frames);
    unlock_engine(e);
    return pushed;
}

uint32_t tr_audio_simulate_hotplug(uint64_t handle) {
    TrAudioEngine *e = lookup_engine(handle, 0);
    if (!e) return 0u;
    signal_hotplug(e);
    return 1u;
}

uint32_t tr_audio_poll_hotplug(uint64_t handle) {
    TrAudioEngine *e = lookup_engine(handle, 0);
    if (!e) return 0u;
    if (e->headless) {
        lock_engine(e);
        uint32_t recovered = recover_locked(e, 0);
        unlock_engine(e);
        return recovered;
    }
    uint64_t before = atomic_load(&e->device_recoveries);
    if (!atomic_load(&e->device_lost)) return 0u;
    // The auto-reset event admits one waiter. Keep the request claimed until
    // that waiter consumes the acknowledgement, without holding engine_lock.
    uint32_t idle = 0u;
    if (!atomic_compare_exchange_strong(&e->poll_requested, &idle, 1u)) return 0u;
    wake_feeder(e);
    ma_event_wait(&e->ready);
    atomic_store(&e->poll_requested, 0u);
    return atomic_load(&e->device_recoveries) != before;
}

uint64_t tr_audio_create(uint32_t sample_rate, uint32_t headless) {
    if (sample_rate == 0u) sample_rate = 48000u;
    TrAudioEngine *e = (TrAudioEngine *)tr_spsc_alloc(_Alignof(TrAudioEngine), sizeof(TrAudioEngine));
    if (!e) return 0u;
    memset(e, 0, sizeof(*e));
    if (!tr_spsc_init(&e->spsc, TR_RING_CAPACITY)) {
        tr_spsc_free(e);
        return 0u;
    }
#ifdef _WIN32
    InitializeSRWLock(&e->engine_lock);
#else
    if (pthread_mutex_init(&e->engine_lock, NULL) != 0) {
        tr_spsc_destroy(&e->spsc);
        tr_spsc_free(e);
        return 0u;
    }
#endif
    e->sample_rate = sample_rate;
    e->headless = headless ? 1u : 0u;

    ma_engine_config cfg = ma_engine_config_init();
    cfg.channels = 2u;
    cfg.sampleRate = sample_rate;
    cfg.listenerCount = 1u;
    cfg.noDevice = MA_TRUE;
    if (ma_engine_init(&cfg, &e->engine) != MA_SUCCESS) {
#ifndef _WIN32
        pthread_mutex_destroy(&e->engine_lock);
#endif
        tr_spsc_destroy(&e->spsc);
        tr_spsc_free(e);
        return 0u;
    }
    e->initialized = 1u;
    e->listener_pos[0] = 0.0f; e->listener_pos[1] = 0.0f; e->listener_pos[2] = 0.0f;
    e->listener_fwd[0] = 0.0f; e->listener_fwd[1] = 0.0f; e->listener_fwd[2] = -1.0f;
    e->listener_up[0]  = 0.0f; e->listener_up[1]  = 1.0f; e->listener_up[2]  = 0.0f;
    ma_engine_listener_set_world_up(&e->engine, 0u, 0.0f, 1.0f, 0.0f);
    ma_engine_listener_set_position(&e->engine, 0u, 0.0f, 0.0f, 0.0f);
    ma_engine_listener_set_direction(&e->engine, 0u, 0.0f, 0.0f, -1.0f);

    // Phase 6C: Dynamically attach Valve Steam Audio v4.8.1 (graceful fallback if phonon.dll absent)
    steam_audio_init(e);
    if (!e->headless && !start_feeder(e)) e->headless = 1u;
    ma_spinlock_lock(&engines_lock);
    e->next = engines;
    engines = e;
    ma_spinlock_unlock(&engines_lock);
    return (uint64_t)(uintptr_t)e;
}

uint32_t tr_audio_set_listener(
    uint64_t handle,
    float px, float py, float pz,
    float fx, float fy, float fz,
    float ux, float uy, float uz
) {
    if (handle == 0u) return 0u;
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;
    e->listener_pos[0] = px; e->listener_pos[1] = py; e->listener_pos[2] = pz;
    e->listener_fwd[0] = fx; e->listener_fwd[1] = fy; e->listener_fwd[2] = fz;
    e->listener_up[0]  = ux; e->listener_up[1]  = uy; e->listener_up[2]  = uz;
    lock_engine(e);
    ma_engine_listener_set_position(&e->engine, 0u, px, py, pz);
    ma_engine_listener_set_direction(&e->engine, 0u, fx, fy, fz);
    ma_engine_listener_set_world_up(&e->engine, 0u, ux, uy, uz);
    unlock_engine(e);
    return 1u;
}

// Stop nodes referencing an old slot before freeing its memory. Decoding and
// copying the replacement PCM do not need to stall the live mixer.
static void replace_slot(TrAudioEngine *e, uint32_t slot, AudioSlot replacement) {
    lock_engine(e);
    for (uint32_t i = 0u; i < TR_AUDIO_MAX_VOICES; i++) {
        if (e->voices[i].in_use && e->voices[i].slot == slot) release_voice(&e->voices[i]);
    }
    if (e->music_voice.in_use && e->music_voice.slot == slot) release_voice(&e->music_voice);
    release_slot(&e->slots[slot]);
    e->slots[slot] = replacement;
    unlock_engine(e);
}

static uint32_t decode_encoded_into_slot(
    uint64_t handle,
    uint32_t slot,
    const uint8_t *bytes,
    size_t len,
    uint32_t target_channels
) {
    if (handle == 0u || slot >= TR_AUDIO_MAX_SLOTS || !bytes || len < 16u) return 0u;
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;

    ma_decoder_config dcfg = ma_decoder_config_init(ma_format_f32, target_channels, e->sample_rate);
    ma_uint64 frame_count = 0u;
    void *decoded = NULL;
    ma_result res = ma_decode_memory(bytes, len, &dcfg, &frame_count, &decoded);
    if (res != MA_SUCCESS || !decoded || frame_count == 0u) {
        if (decoded) ma_free(decoded, NULL);
        return 0u;
    }

    size_t nbytes = (size_t)(frame_count * target_channels) * sizeof(float);
    float *copy = (float *)malloc(nbytes);
    if (!copy) {
        ma_free(decoded, NULL);
        return 0u;
    }
    memcpy(copy, decoded, nbytes);
    ma_free(decoded, NULL);

    replace_slot(e, slot, (AudioSlot){copy, frame_count, target_channels, e->sample_rate});
    return (uint32_t)frame_count;
}

uint32_t tr_audio_load_encoded(
    uint64_t handle,
    uint32_t slot,
    const uint8_t *bytes,
    size_t len
) {
    return decode_encoded_into_slot(handle, slot, bytes, len, 1u);
}

uint32_t tr_audio_load_encoded_stereo(
    uint64_t handle,
    uint32_t slot,
    const uint8_t *bytes,
    size_t len
) {
    return decode_encoded_into_slot(handle, slot, bytes, len, 2u);
}

uint32_t tr_audio_load_pcm_f32(
    uint64_t handle,
    uint32_t slot,
    const float *samples,
    size_t sample_count,
    uint32_t channels,
    uint32_t sample_rate
) {
    if (handle == 0u || slot >= TR_AUDIO_MAX_SLOTS || !samples || sample_count == 0u || channels == 0u || channels > 2u) {
        return 0u;
    }
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;
    if (sample_rate == 0u) sample_rate = e->sample_rate;

    uint64_t frames = (uint64_t)(sample_count / (size_t)channels);
    if (frames == 0u) return 0u;
    size_t nbytes = (size_t)(frames * channels) * sizeof(float);
    float *copy = (float *)malloc(nbytes);
    if (!copy) return 0u;
    memcpy(copy, samples, nbytes);

    replace_slot(e, slot, (AudioSlot){copy, frames, channels, sample_rate});
    return (uint32_t)frames;
}

static float compute_doppler_pitch(
    const TrAudioEngine *e,
    float sx, float sy, float sz,
    float vx, float vy, float vz)
{
    const float dx = sx - e->listener_pos[0];
    const float dy = sy - e->listener_pos[1];
    const float dz = sz - e->listener_pos[2];
    const float dist = sqrtf(dx * dx + dy * dy + dz * dz);
    if (dist < 1e-3f) return 1.0f;
    const float inv_d = 1.0f / dist;
    const float nx = dx * inv_d, ny = dy * inv_d, nz = dz * inv_d;
    const float rvx = vx - e->listener_vel[0];
    const float rvy = vy - e->listener_vel[1];
    const float rvz = vz - e->listener_vel[2];
    // Positive v_radial means source is receding -> lower pitch; negative means approaching -> higher pitch
    const float v_radial = rvx * nx + rvy * ny + rvz * nz;
    if (fabsf(v_radial) < 0.25f) return 1.0f;
    const float c = 343.0f;
    const float denom = c + v_radial;
    float ratio = (denom > 40.0f) ? (c / denom) : 1.55f;
    if (ratio < 0.62f) ratio = 0.62f;
    if (ratio > 1.55f) ratio = 1.55f;
    return ratio;
}

static void steam_audio_simulate_reflections_rt60(
    TrAudioEngine *e,
    float sx, float sy, float sz,
    float io_rt60[3],
    float *io_wet_gain)
{
    SteamAudioState *sa = &e->sa;
    SteamAudioApi *a = &sa->api;
    if (!sa->active || !a->SimulatorRunReflections || sa->scene_triangles == 0u) return;

    if (sa->scene_dirty) {
        a->SceneCommit(sa->scene);
        a->SimulatorCommit(sa->simulator);
        sa->scene_dirty = 0u;
    }

    IPLSimulationSharedInputs shared;
    memset(&shared, 0, sizeof(shared));
    shared.listener = make_listener_space(e);
    shared.numRays = 128;
    shared.numBounces = 2;
    shared.duration = 1.5f;
    shared.order = 0;
    shared.irradianceMinDistance = 1.0f;
    a->SimulatorSetSharedInputs(sa->simulator, IPL_SIMULATIONFLAGS_REFLECTIONS, &shared);

    IPLSimulationInputs in;
    memset(&in, 0, sizeof(in));
    in.flags = IPL_SIMULATIONFLAGS_REFLECTIONS;
    in.source.right.x = 1.0f;
    in.source.up.y = 1.0f;
    in.source.ahead.z = -1.0f;
    in.source.origin.x = sx;
    in.source.origin.y = sy;
    in.source.origin.z = sz;
    in.reverbScale[0] = 1.0f;
    in.reverbScale[1] = 1.0f;
    in.reverbScale[2] = 1.0f;
    in.baked = IPL_FALSE;

    a->SourceSetInputs(sa->probe_source, IPL_SIMULATIONFLAGS_REFLECTIONS, &in);
    a->SimulatorRunReflections(sa->simulator);

    IPLSimulationOutputs sim_out;
    memset(&sim_out, 0, sizeof(sim_out));
    a->SourceGetOutputs(sa->probe_source, IPL_SIMULATIONFLAGS_REFLECTIONS, &sim_out);

    sa->reflections_traced += 1u;
    float energy = 0.0f;
    for (int b = 0; b < 3; ++b) {
        float rt = sim_out.reflections.reverbTimes[b];
        if (rt > 0.05f && rt < 4.5f) {
            io_rt60[b] = (io_rt60[b] > 0.02f) ? (io_rt60[b] * 0.55f + rt * 0.45f) : (rt * 0.85f);
            energy += rt;
        }
    }
    energy *= 0.3333f;
    sa->early_reflection_energy = energy;
    if (energy > 0.04f && *io_wet_gain < 0.14f) {
        *io_wet_gain = 0.14f + (energy * 0.16f);
        if (*io_wet_gain > 0.48f) *io_wet_gain = 0.48f;
    }
}

static float *render_steam_audio_3d_stereo(
    TrAudioEngine *e,
    const AudioSlot *s,
    float sx, float sy, float sz,
    float volume,
    float min_dist,
    uint64_t *out_frames
) {
    SteamAudioState *sa = &e->sa;
    SteamAudioApi *a = &sa->api;
    const uint64_t t0 = tr_audio_now_us();

    IPLDirectEffectParams direct = steam_audio_simulate_direct(e, sx, sy, sz, min_dist);
    if (direct.occlusion < 0.75f) {
        sa->occluded_voices += 1u;
    }

    float rt60[3] = { 0.0f, 0.0f, 0.0f };
    float wet_gain = 0.0f;
    uint32_t tail_frames = 0u;
    steam_audio_reverb_params(sa->reverb_preset, rt60, &wet_gain, &tail_frames, e->sample_rate);
    if (sa->scene_triangles > 0u) {
        steam_audio_simulate_reflections_rt60(e, sx, sy, sz, rt60, &wet_gain);
        if (tail_frames == 0u && wet_gain > 0.02f) {
            tail_frames = e->sample_rate / 3u;
        }
    }
    sa->last_reverb_wet = wet_gain;

    const uint64_t total_frames = s->frames + (uint64_t)tail_frames;
    const uint64_t padded_frames = ((total_frames + (TR_SA_FRAME_SIZE - 1u)) / TR_SA_FRAME_SIZE) * TR_SA_FRAME_SIZE;
    float *stereo = (float *)calloc((size_t)(padded_frames * 2u), sizeof(float));
    if (!stereo) return NULL;

    IPLVector3 src_pos = { sx, sy, sz };
    IPLCoordinateSpace3 ls = make_listener_space(e);
    IPLVector3 rel_dir = a->CalculateRelativeDirection(sa->ctx, src_pos, ls.origin, ls.ahead, ls.up);

    // Subtle complementary low-frequency ILD shaping on top of KEMAR HRTF preserves strong L/R separation for bass-heavy energy impacts
    const float pan_x = (rel_dir.x < -1.0f) ? -1.0f : ((rel_dir.x > 1.0f) ? 1.0f : rel_dir.x);
    const float pan_l = sqrtf(0.5f * (1.0f - pan_x * 0.65f));
    const float pan_r = sqrtf(0.5f * (1.0f + pan_x * 0.65f));

    float in_mono[TR_SA_FRAME_SIZE];
    float dir_mono[TR_SA_FRAME_SIZE];
    float bin_l[TR_SA_FRAME_SIZE];
    float bin_r[TR_SA_FRAME_SIZE];
    float rev_mono[TR_SA_FRAME_SIZE];

    IPLfloat32 *in_ptrs[1]  = { in_mono };
    IPLfloat32 *dir_ptrs[1] = { dir_mono };
    IPLfloat32 *bin_ptrs[2] = { bin_l, bin_r };
    IPLfloat32 *rev_ptrs[1] = { rev_mono };

    IPLAudioBuffer in_buf  = { 1, TR_SA_FRAME_SIZE, in_ptrs };
    IPLAudioBuffer dir_buf = { 1, TR_SA_FRAME_SIZE, dir_ptrs };
    IPLAudioBuffer bin_buf = { 2, TR_SA_FRAME_SIZE, bin_ptrs };
    IPLAudioBuffer rev_buf = { 1, TR_SA_FRAME_SIZE, rev_ptrs };

    a->DirectEffectReset(sa->direct_fx);
    if (sa->hrtf_active && sa->binaural_fx) {
        a->BinauralEffectReset(sa->binaural_fx);
    }
    const int do_reverb = (sa->reverb_fx != NULL && wet_gain > 0.001f && (rt60[0] > 0.02f || rt60[1] > 0.02f));
    if (do_reverb) {
        a->ReflectionEffectReset(sa->reverb_fx);
    }

    // Optional cockpit interior warm low-pass filter coefficients (cascaded 1-pole -> smooth 12 dB/oct rolloff)
    const int cockpit_on = (sa->cockpit_filter_active != 0u);
    const float cut_hz = (sa->cockpit_cutoff_hz >= 250.0f && sa->cockpit_cutoff_hz <= 16000.0f) ? sa->cockpit_cutoff_hz : 1850.0f;
    const float lp_alpha = cockpit_on ? (1.0f - expf(-6.2831853f * cut_hz / (float)e->sample_rate)) : 1.0f;
    float lp_l1 = 0.0f, lp_l2 = 0.0f, lp_r1 = 0.0f, lp_r2 = 0.0f;

    IPLBinauralEffectParams bparams;
    memset(&bparams, 0, sizeof(bparams));
    bparams.direction     = rel_dir;
    bparams.interpolation = IPL_HRTFINTERPOLATION_BILINEAR;
    bparams.spatialBlend  = 1.0f;
    bparams.hrtf          = sa->hrtf;

    IPLReflectionEffectParams rparams;
    memset(&rparams, 0, sizeof(rparams));
    rparams.type           = IPL_REFLECTIONEFFECTTYPE_PARAMETRIC;
    rparams.reverbTimes[0] = rt60[0];
    rparams.reverbTimes[1] = rt60[1];
    rparams.reverbTimes[2] = rt60[2];
    rparams.numChannels    = 1;
    rparams.irSize         = (IPLint32)(e->sample_rate * 2u);

    for (uint64_t off = 0u; off < padded_frames; off += TR_SA_FRAME_SIZE) {
        for (uint32_t k = 0u; k < TR_SA_FRAME_SIZE; ++k) {
            uint64_t idx = off + k;
            if (idx < s->frames) {
                if (s->channels == 1u) {
                    in_mono[k] = s->pcm[idx];
                } else {
                    in_mono[k] = 0.5f * (s->pcm[idx * 2u] + s->pcm[idx * 2u + 1u]);
                }
            } else {
                in_mono[k] = 0.0f;
            }
        }

        // 1. Steam Audio Direct Effect (raytraced occlusion + material transmission + air absorption + inverse distance)
        a->DirectEffectApply(sa->direct_fx, &direct, &in_buf, &dir_buf);

        // 2. Steam Audio Binaural KEMAR HRTF Spatialization
        if (sa->hrtf_active && sa->binaural_fx) {
            a->BinauralEffectApply(sa->binaural_fx, &bparams, &dir_buf, &bin_buf);
        } else {
            for (uint32_t k = 0u; k < TR_SA_FRAME_SIZE; ++k) {
                bin_l[k] = dir_mono[k];
                bin_r[k] = dir_mono[k];
            }
        }

        // 3. Steam Audio Raytraced + Parametric Reverb Tail
        if (do_reverb) {
            a->ReflectionEffectApply(sa->reverb_fx, &rparams, &dir_buf, &rev_buf, NULL);
        }

        // Mix dry binaural + wet diffuse reverb (+ optional cockpit interior low-pass filter) into interleaved stereo output
        for (uint32_t k = 0u; k < TR_SA_FRAME_SIZE; ++k) {
            float l = bin_l[k] * pan_l * 1.41421356f;
            float r = bin_r[k] * pan_r * 1.41421356f;
            if (do_reverb) {
                float w = rev_mono[k] * wet_gain;
                l += w * 0.92f;
                r += w * 1.08f;
            }
            if (cockpit_on) {
                lp_l1 += lp_alpha * (l - lp_l1);
                lp_l2 += lp_alpha * (lp_l1 - lp_l2);
                lp_r1 += lp_alpha * (r - lp_r1);
                lp_r2 += lp_alpha * (lp_r1 - lp_r2);
                l = lp_l2 * 1.12f;
                r = lp_r2 * 1.12f;
            }
            l *= volume;
            r *= volume;
            if (l > 1.0f) l = 1.0f; else if (l < -1.0f) l = -1.0f;
            if (r > 1.0f) r = 1.0f; else if (r < -1.0f) r = -1.0f;
            stereo[(off + k) * 2u]      = l;
            stereo[(off + k) * 2u + 1u] = r;
        }
    }

    sa->last_dsp_us = tr_audio_now_us() - t0;
    *out_frames = total_frames;
    return stereo;
}

uint32_t tr_audio_set_listener_velocity(uint64_t handle, float vx, float vy, float vz) {
    if (handle == 0u) return 0u;
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;
    e->listener_vel[0] = vx;
    e->listener_vel[1] = vy;
    e->listener_vel[2] = vz;
    lock_engine(e);
    ma_engine_listener_set_velocity(&e->engine, 0u, vx, vy, vz);
    unlock_engine(e);
    return 1u;
}

uint32_t tr_audio_set_cockpit_filter(uint64_t handle, uint32_t enabled, float cutoff_hz) {
    if (handle == 0u) return 0u;
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;
    e->sa.cockpit_filter_active = enabled ? 1u : 0u;
    if (cutoff_hz >= 250.0f && cutoff_hz <= 16000.0f) {
        e->sa.cockpit_cutoff_hz = cutoff_hz;
    } else if (e->sa.cockpit_cutoff_hz < 250.0f) {
        e->sa.cockpit_cutoff_hz = 1850.0f;
    }
    return 1u;
}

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
) {
    if (handle == 0u || slot >= TR_AUDIO_MAX_SLOTS) return 0u;
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;
    const float doppler = compute_doppler_pitch(e, x, y, z, vx, vy, vz);
    if (fabsf(doppler - 1.0f) > 0.005f) {
        e->sa.doppler_voices += 1u;
        e->sa.last_doppler_pitch = doppler;
    }
    const float base_pitch = (pitch > 0.05f) ? pitch : 1.0f;
    float eff_pitch = base_pitch * doppler;
    if (eff_pitch < 0.25f) eff_pitch = 0.25f;
    if (eff_pitch > 3.0f) eff_pitch = 3.0f;
    return tr_audio_play_3d(handle, slot, x, y, z, volume, eff_pitch, min_dist, max_dist, looping);
}

uint32_t tr_audio_phase7_stats(uint64_t handle, TrAudioPhase7Stats *stats_out) {
    if (handle == 0u || !stats_out) return 0u;
    memset(stats_out, 0, sizeof(*stats_out));
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;
    stats_out->doppler_voices          = e->sa.doppler_voices;
    stats_out->reflections_traced      = e->sa.reflections_traced;
    stats_out->cockpit_filter_active   = e->sa.cockpit_filter_active;
    stats_out->cockpit_cutoff_hz       = (e->sa.cockpit_cutoff_hz > 1.0f) ? e->sa.cockpit_cutoff_hz : 1850.0f;
    stats_out->last_doppler_pitch      = (e->sa.last_doppler_pitch > 0.05f) ? e->sa.last_doppler_pitch : 1.0f;
    stats_out->early_reflection_energy = e->sa.early_reflection_energy;
    return 1u;
}

static uint32_t play_3d_locked(TrAudioEngine *e, uint32_t slot, float x, float y, float z,
                               float volume, float pitch, float min_dist, float max_dist,
                               uint32_t looping, float *sa_stereo, uint64_t out_frames);

uint32_t tr_audio_play_3d(
    uint64_t handle,
    uint32_t slot,
    float x, float y, float z,
    float volume,
    float pitch,
    float min_dist,
    float max_dist,
    uint32_t looping
) {
    if (handle == 0u || slot >= TR_AUDIO_MAX_SLOTS) return 0u;
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;
    AudioSlot *s = &e->slots[slot];
    if (!s->pcm || s->frames == 0u) return 0u;

    // Finite Steam Audio DSP stays on the control thread, outside the graph
    // lock. The feeder reads only completed PCM from attached voices.
    uint64_t out_frames = 0u;
    float *sa_stereo = NULL;
    if (e->sa.active && !looping && s->frames <= (uint64_t)e->sample_rate * 6u) {
        sa_stereo = render_steam_audio_3d_stereo(e, s, x, y, z, volume, min_dist, &out_frames);
    }
    lock_engine(e);
    uint32_t ok = play_3d_locked(e, slot, x, y, z, volume, pitch, min_dist, max_dist, looping, sa_stereo, out_frames);
    unlock_engine(e);
    return ok;
}

static AudioVoice *pick_voice_locked(TrAudioEngine *e) {
    int pick = -1;
    for (uint32_t i = 0u; i < TR_AUDIO_MAX_VOICES; i++) {
        if (e->voices[i].in_use && !ma_sound_is_playing(&e->voices[i].sound)) {
            release_voice(&e->voices[i]);
        }
        if (!e->voices[i].in_use && pick < 0) {
            pick = (int)i;
        }
    }
    if (pick < 0) {
        release_voice(&e->voices[0]);
        pick = 0;
    }

    return &e->voices[pick];
}

static uint32_t play_3d_locked(TrAudioEngine *e, uint32_t slot, float x, float y, float z,
                               float volume, float pitch, float min_dist, float max_dist,
                               uint32_t looping, float *sa_stereo, uint64_t out_frames) {
    AudioSlot *s = &e->slots[slot];
    AudioVoice *v = pick_voice_locked(e);
    v->processed_pcm = NULL;

    // Phase 6C: Route finite 3D SFX through real Steam Audio (raytraced occlusion + KEMAR HRTF + reverb tail)
    if (sa_stereo) {
        if (out_frames > 0u) {
            ma_audio_buffer_config bcfg = ma_audio_buffer_config_init(ma_format_f32, 2u, out_frames, sa_stereo, NULL);
            bcfg.sampleRate = s->sample_rate;
            if (ma_audio_buffer_init(&bcfg, &v->buffer) == MA_SUCCESS) {
                if (ma_sound_init_from_data_source(&e->engine, &v->buffer, 0u, NULL, &v->sound) == MA_SUCCESS) {
                    // Already spatialized with Steam Audio KEMAR HRTF + direct occlusion + reverb!
                    ma_sound_set_spatialization_enabled(&v->sound, MA_FALSE);
                    ma_sound_set_volume(&v->sound, 1.0f);
                    ma_sound_set_pitch(&v->sound, pitch > 0.05f ? pitch : 1.0f);
                    ma_sound_set_looping(&v->sound, MA_FALSE);
                    if (ma_sound_start(&v->sound) == MA_SUCCESS) {
                        v->processed_pcm = sa_stereo;
                        v->in_use = 1u;
                        v->slot = slot;
                        return 1u;
                    }
                    ma_sound_uninit(&v->sound);
                }
                ma_audio_buffer_uninit(&v->buffer);
            }
        }
        free(sa_stereo);
    }

    // Fallback / streaming looping voice path: miniaudio 3D + Steam Audio raytraced occlusion gain if active
    float eff_vol = volume;
    if (e->sa.active) {
        IPLDirectEffectParams d = steam_audio_simulate_direct(e, x, y, z, min_dist);
        if (d.occlusion < 0.75f) e->sa.occluded_voices += 1u;
        float occ_gain = d.occlusion + (1.0f - d.occlusion) * d.transmission[0];
        eff_vol *= (occ_gain > 0.02f ? occ_gain : 0.02f);
    }

    ma_audio_buffer_config bcfg = ma_audio_buffer_config_init(ma_format_f32, s->channels, s->frames, s->pcm, NULL);
    bcfg.sampleRate = s->sample_rate;
    if (ma_audio_buffer_init(&bcfg, &v->buffer) != MA_SUCCESS) {
        return 0u;
    }

    if (ma_sound_init_from_data_source(&e->engine, &v->buffer, 0u, NULL, &v->sound) != MA_SUCCESS) {
        ma_audio_buffer_uninit(&v->buffer);
        return 0u;
    }

    ma_sound_set_spatialization_enabled(&v->sound, MA_TRUE);
    ma_sound_set_positioning(&v->sound, ma_positioning_absolute);
    ma_sound_set_position(&v->sound, x, y, z);
    ma_sound_set_attenuation_model(&v->sound, ma_attenuation_model_inverse);
    ma_sound_set_min_distance(&v->sound, min_dist > 0.1f ? min_dist : 1.0f);
    ma_sound_set_max_distance(&v->sound, max_dist > min_dist ? max_dist : 250.0f);
    ma_sound_set_rolloff(&v->sound, 1.0f);
    ma_sound_set_volume(&v->sound, eff_vol);
    ma_sound_set_pitch(&v->sound, pitch > 0.05f ? pitch : 1.0f);
    ma_sound_set_looping(&v->sound, looping ? MA_TRUE : MA_FALSE);

    if (ma_sound_start(&v->sound) != MA_SUCCESS) {
        ma_sound_uninit(&v->sound);
        ma_audio_buffer_uninit(&v->buffer);
        return 0u;
    }
    v->in_use = 1u;
    v->slot = slot;
    return 1u;
}

static uint32_t play_flat_locked(TrAudioEngine *e, AudioVoice *v, uint32_t slot, float volume, float pitch, uint32_t looping) {
    AudioSlot *s = &e->slots[slot];
    v->processed_pcm = NULL;
    ma_audio_buffer_config bcfg = ma_audio_buffer_config_init(ma_format_f32, s->channels, s->frames, s->pcm, NULL);
    bcfg.sampleRate = s->sample_rate;
    if (ma_audio_buffer_init(&bcfg, &v->buffer) != MA_SUCCESS) return 0u;
    if (ma_sound_init_from_data_source(&e->engine, &v->buffer, 0u, NULL, &v->sound) != MA_SUCCESS) {
        ma_audio_buffer_uninit(&v->buffer);
        return 0u;
    }
    ma_sound_set_spatialization_enabled(&v->sound, MA_FALSE);
    ma_sound_set_volume(&v->sound, volume);
    ma_sound_set_pitch(&v->sound, pitch > 0.05f ? pitch : 1.0f);
    ma_sound_set_looping(&v->sound, looping ? MA_TRUE : MA_FALSE);
    if (ma_sound_start(&v->sound) != MA_SUCCESS) {
        ma_sound_uninit(&v->sound);
        ma_audio_buffer_uninit(&v->buffer);
        return 0u;
    }
    v->in_use = 1u;
    v->slot = slot;
    return 1u;
}

uint32_t tr_audio_play_2d(
    uint64_t handle,
    uint32_t slot,
    float volume,
    float pitch
) {
    if (handle == 0u || slot >= TR_AUDIO_MAX_SLOTS) return 0u;
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;
    AudioSlot *s = &e->slots[slot];
    if (!s->pcm || s->frames == 0u) return 0u;
    lock_engine(e);
    uint32_t ok = play_flat_locked(e, pick_voice_locked(e), slot, volume, pitch, 0u);
    unlock_engine(e);
    return ok;
}

uint32_t tr_audio_play_music(
    uint64_t handle,
    uint32_t slot,
    float volume,
    uint32_t looping
) {
    if (handle == 0u || slot >= TR_AUDIO_MAX_SLOTS) return 0u;
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;
    AudioSlot *s = &e->slots[slot];
    if (!s->pcm || s->frames == 0u) return 0u;

    lock_engine(e);
    release_voice(&e->music_voice);
    uint32_t ok = play_flat_locked(e, &e->music_voice, slot, volume, 1.0f, looping);
    unlock_engine(e);
    return ok;
}

void tr_audio_stop_music(uint64_t handle) {
    if (handle == 0u) return;
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;
    lock_engine(e);
    release_voice(&e->music_voice);
    unlock_engine(e);
}

void tr_audio_set_music_volume(uint64_t handle, float volume) {
    if (handle == 0u) return;
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;
    lock_engine(e);
    if (e->music_voice.in_use) {
        ma_sound_set_volume(&e->music_voice.sound, volume);
    }
    unlock_engine(e);
}

uint32_t tr_audio_read_pcm_f32(
    uint64_t handle,
    float *stereo_out,
    size_t stereo_floats_len
) {
    if (handle == 0u || !stereo_out || stereo_floats_len < 2u) return 0u;
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;
    ma_uint64 frames = (ma_uint64)(stereo_floats_len / 2u);
    ma_uint64 read_frames = 0u;
    lock_engine(e);
    ma_result res = ma_engine_read_pcm_frames(&e->engine, stereo_out, frames, &read_frames);
    unlock_engine(e);
    return res == MA_SUCCESS ? (uint32_t)read_frames : 0u;
}

uint32_t tr_audio_active_voices(uint64_t handle) {
    if (handle == 0u) return 0u;
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;
    uint32_t active = 0u;
    lock_engine(e);
    for (uint32_t i = 0u; i < TR_AUDIO_MAX_VOICES; i++) {
        if (e->voices[i].in_use) {
            if (ma_sound_is_playing(&e->voices[i].sound)) {
                active++;
            } else {
                release_voice(&e->voices[i]);
            }
        }
    }
    if (e->music_voice.in_use) {
        if (ma_sound_is_playing(&e->music_voice.sound)) active++;
        else release_voice(&e->music_voice);
    }
    unlock_engine(e);
    return active;
}

uint32_t tr_audio_set_acoustics_preset(uint64_t handle, uint32_t preset_id) {
    if (handle == 0u) return 0u;
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;
    if (preset_id > TR_AUDIO_REVERB_BRIDGE) preset_id = TR_AUDIO_REVERB_OFF;
    e->sa.reverb_preset = preset_id;
    float rt60[3], wet = 0.0f;
    uint32_t tail = 0u;
    steam_audio_reverb_params(preset_id, rt60, &wet, &tail, e->sample_rate);
    e->sa.last_reverb_wet = wet;
    return 1u;
}

uint32_t tr_audio_clear_acoustics_scene(uint64_t handle) {
    if (handle == 0u) return 0u;
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;
    SteamAudioState *sa = &e->sa;
    if (!sa->active) return 0u;
    for (uint32_t i = 0u; i < sa->mesh_count; ++i) {
        if (sa->meshes[i]) {
            sa->api.StaticMeshRemove(sa->meshes[i], sa->scene);
            sa->api.StaticMeshRelease(&sa->meshes[i]);
        }
    }
    sa->mesh_count = 0u;
    sa->scene_triangles = 0u;
    sa->scene_dirty = 1u;
    return 1u;
}

uint32_t tr_audio_upload_acoustic_mesh(
    uint64_t handle,
    const float *verts_xyz,
    size_t vert_floats,
    const uint32_t *indices,
    size_t index_count,
    uint32_t material_id
) {
    if (handle == 0u || !verts_xyz || !indices || vert_floats < 9u || index_count < 3u) return 0u;
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;
    SteamAudioState *sa = &e->sa;
    if (!sa->active || sa->mesh_count >= TR_SA_MAX_MESHES) return 0u;

    if (vert_floats % 3u || index_count % 3u || vert_floats / 3u > INT32_MAX || index_count / 3u > INT32_MAX) return 0u;
    const IPLint32 num_verts = (IPLint32)(vert_floats / 3u);
    const IPLint32 num_tris  = (IPLint32)(index_count / 3u);
    for (size_t i = 0; i < index_count; ++i) {
        if (indices[i] >= (uint32_t)num_verts) return 0u;
    }

    IPLVector3  *sa_verts = (IPLVector3 *)malloc((size_t)num_verts * sizeof(IPLVector3));
    IPLTriangle *sa_tris  = (IPLTriangle *)malloc((size_t)num_tris * sizeof(IPLTriangle));
    IPLint32    *mat_idx  = (IPLint32 *)calloc((size_t)num_tris, sizeof(IPLint32));
    if (!sa_verts || !sa_tris || !mat_idx) {
        free(sa_verts); free(sa_tris); free(mat_idx);
        return 0u;
    }

    for (IPLint32 i = 0; i < num_verts; ++i) {
        sa_verts[i].x = verts_xyz[(size_t)i * 3u + 0u];
        sa_verts[i].y = verts_xyz[(size_t)i * 3u + 1u];
        sa_verts[i].z = verts_xyz[(size_t)i * 3u + 2u];
    }
    for (IPLint32 t = 0; t < num_tris; ++t) {
        sa_tris[t].indices[0] = (IPLint32)indices[(size_t)t * 3u + 0u];
        sa_tris[t].indices[1] = (IPLint32)indices[(size_t)t * 3u + 1u];
        sa_tris[t].indices[2] = (IPLint32)indices[(size_t)t * 3u + 2u];
        mat_idx[t] = 0;
    }

    IPLMaterial mat = steam_audio_material_for(material_id);
    IPLStaticMeshSettings mcfg;
    memset(&mcfg, 0, sizeof(mcfg));
    mcfg.numVertices     = num_verts;
    mcfg.numTriangles    = num_tris;
    mcfg.numMaterials    = 1;
    mcfg.vertices        = sa_verts;
    mcfg.triangles       = sa_tris;
    mcfg.materialIndices = mat_idx;
    mcfg.materials       = &mat;

    IPLStaticMesh mesh = NULL;
    IPLerror err = sa->api.StaticMeshCreate(sa->scene, &mcfg, &mesh);
    free(sa_verts);
    free(sa_tris);
    free(mat_idx);

    if (err != IPL_STATUS_SUCCESS || !mesh) return 0u;
    sa->api.StaticMeshAdd(mesh, sa->scene);
    sa->meshes[sa->mesh_count++] = mesh;
    sa->scene_triangles += (uint32_t)num_tris;
    sa->scene_dirty = 1u;
    return 1u;
}

uint32_t tr_audio_commit_acoustics(uint64_t handle) {
    if (handle == 0u) return 0u;
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;
    SteamAudioState *sa = &e->sa;
    if (!sa->active) return 0u;
    sa->api.SceneCommit(sa->scene);
    sa->api.SimulatorCommit(sa->simulator);
    sa->scene_dirty = 0u;
    return 1u;
}

float tr_audio_query_occlusion(uint64_t handle, float sx, float sy, float sz) {
    if (handle == 0u) return 1.0f;
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;
    if (!e->sa.active) return 1.0f;
    const uint64_t t0 = tr_audio_now_us();
    IPLDirectEffectParams d = steam_audio_simulate_direct(e, sx, sy, sz, 1.0f);
    e->sa.last_dsp_us = tr_audio_now_us() - t0;
    return d.occlusion;
}

uint32_t tr_audio_acoustics_stats(uint64_t handle, TrAudioAcousticsStats *stats_out) {
    if (handle == 0u || !stats_out) return 0u;
    TrAudioEngine *e = (TrAudioEngine *)(uintptr_t)handle;
    stats_out->steam_audio_active = e->sa.active;
    stats_out->hrtf_active        = e->sa.hrtf_active;
    stats_out->reverb_preset      = e->sa.reverb_preset;
    stats_out->scene_meshes       = e->sa.mesh_count;
    stats_out->scene_triangles    = e->sa.scene_triangles;
    stats_out->occluded_voices    = e->sa.occluded_voices;
    stats_out->rays_traced        = e->sa.rays_traced;
    stats_out->last_occlusion     = e->sa.last_occlusion;
    stats_out->last_reverb_wet    = e->sa.last_reverb_wet;
    stats_out->last_dsp_us        = e->sa.last_dsp_us;
    return 1u;
}

void tr_audio_destroy(uint64_t handle) {
    TrAudioEngine *e = lookup_engine(handle, 1);
    if (!e) return;
    stop_feeder(e);
    tr_spsc_destroy(&e->spsc);
    release_voice(&e->music_voice);
    for (uint32_t i = 0u; i < TR_AUDIO_MAX_VOICES; i++) {
        release_voice(&e->voices[i]);
    }
    steam_audio_shutdown(e);
    if (e->initialized) {
        ma_engine_uninit(&e->engine);
        e->initialized = 0u;
    }
    for (uint32_t i = 0u; i < TR_AUDIO_MAX_SLOTS; i++) {
        release_slot(&e->slots[i]);
    }
#ifndef _WIN32
    pthread_mutex_destroy(&e->engine_lock);
#endif
    tr_spsc_free(e);
}
