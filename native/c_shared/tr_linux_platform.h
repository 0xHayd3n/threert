/* Tier 1 / CI target: Linux and SteamOS. Descriptor contract only; no WSI,
 * evdev, PulseAudio or ALSA client libraries are linked by this header. */
#ifndef TR_LINUX_PLATFORM_H
#define TR_LINUX_PLATFORM_H
#include "tr_platform_shim.h"

struct wl_display;
struct wl_surface;
struct _XDisplay; /* Xlib's Display */

static inline TrPlatformSurface tr_linux_wayland_surface(struct wl_display *display, struct wl_surface *surface) {
    TrPlatformSurface s = { TR_SURFACE_WAYLAND, display, (uintptr_t)surface };
    return s;
}

static inline TrPlatformSurface tr_linux_x11_surface(struct _XDisplay *display, unsigned long window) {
    TrPlatformSurface s = { TR_SURFACE_X11, display, (uintptr_t)window };
    return s;
}

/* Vulkan 1.3 WSI additionally requires VK_KHR_surface + VK_KHR_swapchain.
 * Headless offscreen rendering uses neither and needs no native handles. */
static inline const char *tr_linux_vk_surface_extension(TrSurfaceKind kind) {
    switch (kind) {
    case TR_SURFACE_WAYLAND: return "VK_KHR_wayland_surface";
    case TR_SURFACE_X11: return "VK_KHR_xlib_surface";
    default: return NULL;
    }
}

enum { TR_LINUX_AUDIO_NONE = 0, TR_LINUX_AUDIO_PULSE = 1, TR_LINUX_AUDIO_ALSA = 2 };
typedef struct TrLinuxPlatform {
    TrPlatformSurface surface;
    int32_t evdev_fd; /* borrowed /dev/input/event* descriptor, -1 if unused */
    uint32_t audio_backend;
    const char *audio_device; /* PulseAudio sink or ALSA PCM name; NULL for default */
    TrAudioPullConfig audio;
} TrLinuxPlatform;
#endif
