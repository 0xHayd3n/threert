/* three.rt host contracts, MIT. Shared-header organization inspired by
 * Jonathan Peris, Fletch v0.1.0-beta.18 (MIT). No platform SDK required. */
#ifndef TR_PLATFORM_SHIM_H
#define TR_PLATFORM_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fixed-width tags keep the ABI independent of the compiler's enum size. */
typedef uint32_t TrPlatformTier;
enum { TR_PLATFORM_TIER_1 = 1, TR_PLATFORM_TIER_2 = 2 };

typedef uint32_t TrSurfaceKind;
enum {
    TR_SURFACE_HEADLESS = 0,
    TR_SURFACE_WIN32 = 1,
    TR_SURFACE_WAYLAND = 2,
    TR_SURFACE_X11 = 3,
    TR_SURFACE_METAL = 4,
    TR_SURFACE_ANDROID = 5
};

/* Hosts set only capabilities actually probed at runtime, not build targets. */
typedef struct TrPlatformCaps {
    TrPlatformTier tier;
    uint32_t surface_mask; /* bit (1u << TrSurfaceKind) */
    uint32_t vulkan_1_3;
    uint32_t metal;
    uint32_t input;
    uint32_t audio_pull;
} TrPlatformCaps;

typedef struct TrWindowDesc {
    const char *title_utf8;
    uint32_t width_px;
    uint32_t height_px;
    TrSurfaceKind kind;
    uint32_t resizable;
} TrWindowDesc;

/* Borrowed handles; the host keeps them alive through surface detachment.
 * window is a pointer-sized native handle, or an X11 Window (XID). */
typedef struct TrPlatformSurface {
    TrSurfaceKind kind;
    void *display;
    uintptr_t window;
} TrPlatformSurface;

static inline TrPlatformSurface tr_headless_surface(void) {
    TrPlatformSurface s = { TR_SURFACE_HEADLESS, NULL, 0 };
    return s;
}

typedef struct TrInputSnapshot {
    uint64_t timestamp_ns; /* monotonic */
    uint32_t keys[8]; /* 256 USB HID keyboard usage bits */
    uint32_t pointer_buttons;
    float pointer_x_px, pointer_y_px;
    float wheel_x, wheel_y;
    uint32_t gamepad_buttons;
    float gamepad_axes[6]; /* left/right stick XY, left/right triggers */
} TrInputSnapshot;

/* Fill all requested interleaved float frames, zeroing any underrun.
 * The host owns the output buffer; the callback must not allocate or block. */
typedef void (*TrAudioPull)(void *user, float *output, uint32_t frames);
typedef struct TrAudioPullConfig {
    uint32_t sample_rate_hz;
    uint32_t channels;
    uint32_t frames_per_buffer;
    TrAudioPull pull;
    void *user;
} TrAudioPullConfig;

#ifdef __cplusplus
}
#endif
#endif
