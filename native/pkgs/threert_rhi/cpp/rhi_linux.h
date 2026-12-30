#pragma once

// Optional Linux C++ host extension. The existing Blood / C ABI in rhi_api.h
// only accepts HWNDs; never reinterpret an HWND as a pointer to a descriptor.
#include "../../../c_shared/tr_linux_platform.h"

namespace threert_rhi {
// Surface modes 0..2 are reserved by rhi_api.h. These identify Linux WSI
// swapchains in TrRhiCaps::surface_mode, not TrPlatformSurface::kind.
inline constexpr uint32_t kSurfaceWayland = 3u;
inline constexpr uint32_t kSurfaceX11 = 4u;

// Keep both borrowed native handles alive until tr_rhi_detach_surface or destroy.
bool attach_linux_surface(uint64_t handle, const TrPlatformSurface &surface,
                          uint32_t width, uint32_t height, uint32_t vsync);
} // namespace threert_rhi
