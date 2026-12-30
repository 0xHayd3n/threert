/* Tier 2 experimental, compile-only blueprint. Untested on Apple Silicon.
 * The AppKit host owns the Objective-C objects and handles CoreAudio callbacks. */
#ifndef TR_MACOS_PLATFORM_H
#define TR_MACOS_PLATFORM_H
#include "tr_platform_shim.h"

static inline TrPlatformSurface tr_macos_metal_surface(void *ca_metal_layer) {
    TrPlatformSurface s = { TR_SURFACE_METAL, NULL, (uintptr_t)ca_metal_layer };
    return s;
}

typedef struct TrMacOSPlatform {
    void *ns_window; /* AppKit NSWindow */
    TrPlatformSurface surface; /* CAMetalLayer */
    void *metal_device; /* id<MTLDevice> */
    void *game_controller; /* GameController GCController */
    uint32_t core_audio_device_id;
    TrAudioPullConfig audio;
} TrMacOSPlatform;
#endif
