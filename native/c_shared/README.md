# Native platform shims

Edit canonical files here. From the repository root, `node tools/sync-shims.mjs --check` verifies required headers and compares each package mirror by SHA-256 without writing. `node tools/sync-shims.mjs` copies changed or missing mirrors **from this directory**. Add new pairs to the script's manifest.

- `tr_spsc_audio.h` → `native/pkgs/threert_audio/c/tr_spsc_audio.h` is the byte-identical C11 stereo ring. C++20 callers should include `tr_spsc_audio.hpp`: GCC does not accept the original C11 `_Atomic` spelling in C++20.
- `tr_platform_shim.h` defines borrowed surfaces, window descriptions, capability tags, input snapshots and audio pull callbacks. These are contracts, not device drivers. Hosts report only capabilities they have probed.
- **Tier 1 / CI target:** `tr_linux_platform.h` describes Linux/SteamOS Wayland and X11 handles, evdev and PulseAudio/ALSA. The Vulkan 1.3 RHI supports headless rendering without window libraries. C++ hosts can use `threert_rhi::attach_linux_surface` from `../pkgs/threert_rhi/cpp/rhi_linux.h` when the matching Vulkan WSI extensions are present. Headless and X11 smoke-tested on WSL Mesa Lavapipe, not Steam Deck hardware. Wayland presentation, input and audio devices are not verified here.
- **Tier 2 / experimental:** `tr_macos_platform.h` (AppKit, Metal, CoreAudio, GameController) and `tr_android_platform.h` (NDK, Vulkan, AAudio) are compile-only blueprints, not implemented backends. Untested on Apple Silicon and Android devices.

The layout and sync workflow are inspired by Jonathan Peris's [Fletch v0.1.0-beta.18](https://github.com/jonathanperis/fletch/tree/v0.1.0-beta.18) (MIT). The adapted ring retains the original MIT notice.
