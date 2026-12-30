/* Tier 2 experimental, compile-only blueprint. Untested on Android hardware.
 * The NDK host owns window, input and AAudio lifetimes. */
#ifndef TR_ANDROID_PLATFORM_H
#define TR_ANDROID_PLATFORM_H
#include "tr_platform_shim.h"

struct ANativeWindow;
struct AInputEvent;
struct AAudioStreamStruct;

static inline TrPlatformSurface tr_android_vulkan_surface(struct ANativeWindow *window) {
    TrPlatformSurface s = { TR_SURFACE_ANDROID, NULL, (uintptr_t)window };
    return s; /* VK_KHR_android_surface */
}

typedef struct TrAndroidPlatform {
    TrPlatformSurface surface;
    void (*on_input)(void *user, const struct AInputEvent *event, TrInputSnapshot *snapshot);
    void *input_user;
    struct AAudioStreamStruct *audio_stream; /* AAudioStream */
    TrAudioPullConfig audio;
} TrAndroidPlatform;
#endif
