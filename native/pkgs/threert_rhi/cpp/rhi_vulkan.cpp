// Three-Rattle Native RHI — Phase 6D Cross-Platform NVRHI Vulkan 1.3 Backend
// Dynamically loads `vulkan-1.dll` (Windows) / `libvulkan.so.1` (Linux/SteamOS) at runtime:
//   - ZERO hard external PE DLL imports (VULKAN_HPP_DISPATCH_LOADER_DYNAMIC=1 + VK_NO_PROTOTYPES)
//   - Runs HLSL SM 6.6 -> Vulkan 1.3 SPIR-V shaders (PBR, CSM, VSM, Clustered
//     Lights, Brixel GI, Froxel Volumetrics, TAAU, AgX, Mesh Shaders, and VK_KHR_ray_query RT!)
//   - Headless offscreen rendering or optional Win32, Wayland and Xlib WSI.
#include "rhi_internal.h"

#ifndef VULKAN_HPP_DISPATCH_LOADER_DYNAMIC
#define VULKAN_HPP_DISPATCH_LOADER_DYNAMIC 1
#endif
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.hpp>
#include <nvrhi/vulkan.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#ifdef __linux__
#include "rhi_linux.h"
// Include just the Khronos C WSI declarations, not Xlib's macro-heavy headers.
// Resolve both optional entry points through the loader, not Vulkan-Hpp's
// platform-specific dispatch table (which must match the NVRHI build).
using Display = _XDisplay;
using Window = unsigned long;
using VisualID = unsigned long;
#include <vulkan/vulkan_xlib.h>
#include <vulkan/vulkan_wayland.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

// Single global storage for vulkan.hpp dynamic dispatcher (shared with static nvrhi_vk!)
VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

namespace threert_rhi {

namespace {

struct VulkanLoaderHost {
    std::mutex mtx;
    bool attempted = false;
    bool loaded = false;
    void *lib = nullptr;
    PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr;

    bool ensure_loaded() {
        std::lock_guard<std::mutex> lk(mtx);
        if (attempted) return loaded;
        attempted = true;
#ifdef _WIN32
        HMODULE mod = LoadLibraryW(L"vulkan-1.dll");
        if (!mod) return false;
        auto pfn = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(mod, "vkGetInstanceProcAddr"));
        if (!pfn) {
            FreeLibrary(mod);
            return false;
        }
        lib = static_cast<void *>(mod);
        get_instance_proc_addr = pfn;
#else
        void *mod = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!mod) mod = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!mod) return false;
        auto pfn = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(mod, "vkGetInstanceProcAddr"));
        if (!pfn) {
            dlclose(mod);
            return false;
        }
        lib = mod;
        get_instance_proc_addr = pfn;
#endif
        VULKAN_HPP_DEFAULT_DISPATCHER.init(get_instance_proc_addr);
        loaded = true;
        return true;
    }
};

VulkanLoaderHost &vk_loader() {
    static VulkanLoaderHost host;
    return host;
}

bool has_ext(const std::unordered_set<std::string> &exts, const char *name) {
    return exts.find(name) != exts.end();
}

} // namespace

struct VulkanRuntimeState {
    VkInstance       instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys_device = VK_NULL_HANDLE;
    VkDevice         device = VK_NULL_HANDLE;
    VkQueue          graphics_queue = VK_NULL_HANDLE;
    int              graphics_queue_family = -1;
    bool             has_surface_ext = false;
    bool             has_swapchain_ext = false;
#ifdef __linux__
    PFN_vkCreateXlibSurfaceKHR create_xlib = nullptr;
    PFN_vkCreateWaylandSurfaceKHR create_wayland = nullptr;
#endif

    // Optional native Vulkan window surface & swapchain
    static constexpr uint32_t kVkFramesInFlight = 2u;
    VkSurfaceKHR             surface = VK_NULL_HANDLE;
    VkSwapchainKHR           swapchain = VK_NULL_HANDLE;
    VkFormat                 swapchain_format = VK_FORMAT_B8G8R8A8_UNORM;
    std::vector<VkImage>     swapchain_images;
    std::vector<VkSemaphore> acquire_sems;
    std::vector<VkSemaphore> present_sems;
    std::vector<nvrhi::EventQueryHandle> frame_queries;
    std::vector<bool>        frame_query_armed;
    nvrhi::CommandListHandle present_signal_cmd;
    uint32_t                 frame_slot = 0u;
    uint32_t                 acquired_slot = 0u;
};

void VulkanRuntimeDeleter::operator()(VulkanRuntimeState *p) const {
    delete p;
}

void vulkan_detach_surface(RhiContext &ctx) {
    if (!ctx.vk_rt) return;
    auto &vk = *ctx.vk_rt;
    if (ctx.device) {
        ctx.device->waitForIdle();
    }
    if (vk.device != VK_NULL_HANDLE) {
        VULKAN_HPP_DEFAULT_DISPATCHER.vkDeviceWaitIdle(vk.device);
    }
    release_scene_surface_pipeline(ctx);
    ctx.surface_pipeline = nullptr;
    ctx.swapchain_fbs.clear();
    ctx.swapchain_textures.clear();
    if (ctx.device) {
        ctx.device->runGarbageCollection();
    }
    if (vk.device != VK_NULL_HANDLE) {
        for (VkSemaphore s : vk.acquire_sems) {
            if (s != VK_NULL_HANDLE) VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroySemaphore(vk.device, s, nullptr);
        }
        vk.acquire_sems.clear();
        for (VkSemaphore s : vk.present_sems) {
            if (s != VK_NULL_HANDLE) VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroySemaphore(vk.device, s, nullptr);
        }
        vk.present_sems.clear();
        if (vk.swapchain != VK_NULL_HANDLE) {
            VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroySwapchainKHR(vk.device, vk.swapchain, nullptr);
            vk.swapchain = VK_NULL_HANDLE;
        }
    }
    vk.frame_queries.clear();
    vk.frame_query_armed.clear();
    vk.present_signal_cmd = nullptr;
    vk.frame_slot = 0u;
    vk.acquired_slot = 0u;
    vk.swapchain_images.clear();
    if (vk.instance != VK_NULL_HANDLE && vk.surface != VK_NULL_HANDLE) {
        VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroySurfaceKHR(vk.instance, vk.surface, nullptr);
        vk.surface = VK_NULL_HANDLE;
    }
    ctx.surface_mode = TR_RHI_SURFACE_NONE;
    ctx.surface_w = 0u;
    ctx.surface_h = 0u;
    ctx.caps.surface_mode = TR_RHI_SURFACE_NONE;
}

namespace {

bool build_vulkan_swapchain_images(RhiContext &ctx, uint32_t width, uint32_t height, uint32_t vsync) {
    auto &vk = *ctx.vk_rt;
    if (vk.surface == VK_NULL_HANDLE || !vk.has_swapchain_ext) return false;

    VkSurfaceCapabilitiesKHR caps = {};
    if (VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPhysicalDeviceSurfaceCapabilitiesKHR(vk.phys_device, vk.surface, &caps) != VK_SUCCESS) {
        return false;
    }

    uint32_t fmt_count = 0u;
    VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPhysicalDeviceSurfaceFormatsKHR(vk.phys_device, vk.surface, &fmt_count, nullptr);
    if (fmt_count == 0u) return false;
    std::vector<VkSurfaceFormatKHR> fmts(fmt_count);
    VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPhysicalDeviceSurfaceFormatsKHR(vk.phys_device, vk.surface, &fmt_count, fmts.data());

    VkSurfaceFormatKHR chosen = fmts[0];
    nvrhi::Format nvrhi_fmt = nvrhi::Format::BGRA8_UNORM;
    for (const auto &f : fmts) {
        if (f.format == VK_FORMAT_B8G8R8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosen = f;
            nvrhi_fmt = nvrhi::Format::BGRA8_UNORM;
            break;
        }
        if (f.format == VK_FORMAT_R8G8B8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosen = f;
            nvrhi_fmt = nvrhi::Format::RGBA8_UNORM;
        }
    }
    if (chosen.format == VK_FORMAT_R8G8B8A8_UNORM) nvrhi_fmt = nvrhi::Format::RGBA8_UNORM;
    else if (chosen.format == VK_FORMAT_B8G8R8A8_SRGB) nvrhi_fmt = nvrhi::Format::SBGRA8_UNORM;
    else if (chosen.format == VK_FORMAT_R8G8B8A8_SRGB) nvrhi_fmt = nvrhi::Format::SRGBA8_UNORM;

    VkExtent2D ext = caps.currentExtent;
    if (ext.width == 0xFFFFFFFFu || ext.width == 0u) {
        ext.width  = std::clamp(width,  caps.minImageExtent.width,  caps.maxImageExtent.width);
        ext.height = std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    if (ext.width == 0u || ext.height == 0u) return false;

    uint32_t img_count = std::max(kSwapchainBuffers, caps.minImageCount);
    if (caps.maxImageCount > 0u && img_count > caps.maxImageCount) {
        img_count = caps.maxImageCount;
    }

    VkPresentModeKHR pm = VK_PRESENT_MODE_FIFO_KHR;
    if (!vsync) {
        uint32_t pm_count = 0u;
        VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPhysicalDeviceSurfacePresentModesKHR(vk.phys_device, vk.surface, &pm_count, nullptr);
        std::vector<VkPresentModeKHR> pms(pm_count);
        VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPhysicalDeviceSurfacePresentModesKHR(vk.phys_device, vk.surface, &pm_count, pms.data());
        for (auto m : pms) {
            if (m == VK_PRESENT_MODE_MAILBOX_KHR) { pm = m; break; }
            if (m == VK_PRESENT_MODE_IMMEDIATE_KHR) { pm = m; }
        }
    }

    VkSwapchainCreateInfoKHR sci = {};
    sci.sType            = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sci.surface          = vk.surface;
    sci.minImageCount    = img_count;
    sci.imageFormat      = chosen.format;
    sci.imageColorSpace  = chosen.colorSpace;
    sci.imageExtent      = ext;
    sci.imageArrayLayers = 1u;
    sci.imageUsage       = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform     = caps.currentTransform;
    sci.compositeAlpha   = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode      = pm;
    sci.clipped          = VK_TRUE;
    sci.oldSwapchain     = vk.swapchain;

    VkSwapchainKHR new_sc = VK_NULL_HANDLE;
    if (VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateSwapchainKHR(vk.device, &sci, nullptr, &new_sc) != VK_SUCCESS) {
        return false;
    }
    if (vk.swapchain != VK_NULL_HANDLE) {
        VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroySwapchainKHR(vk.device, vk.swapchain, nullptr);
    }
    vk.swapchain = new_sc;
    vk.swapchain_format = chosen.format;

    uint32_t real_count = 0u;
    VULKAN_HPP_DEFAULT_DISPATCHER.vkGetSwapchainImagesKHR(vk.device, vk.swapchain, &real_count, nullptr);
    if (!real_count) return false;
    vk.swapchain_images.resize(real_count);
    VULKAN_HPP_DEFAULT_DISPATCHER.vkGetSwapchainImagesKHR(vk.device, vk.swapchain, &real_count, vk.swapchain_images.data());

    ctx.surface_w = ext.width;
    ctx.surface_h = ext.height;
    ctx.surface_vsync = vsync;
    ctx.swapchain_nvrhi_fmt = nvrhi_fmt;
#ifdef _WIN32
    ctx.swapchain_dxgi_fmt = (nvrhi_fmt == nvrhi::Format::BGRA8_UNORM || nvrhi_fmt == nvrhi::Format::SBGRA8_UNORM)
        ? DXGI_FORMAT_B8G8R8A8_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM;
#endif
    ctx.swapchain_textures.resize(real_count);
    ctx.swapchain_fbs.resize(real_count);

    for (uint32_t i = 0u; i < real_count; ++i) {
        nvrhi::TextureDesc td;
        td.width = ext.width;
        td.height = ext.height;
        td.format = nvrhi_fmt;
        td.isRenderTarget = true;
        td.initialState = nvrhi::ResourceStates::Present;
        td.keepInitialState = true;
        td.debugName = "VkSwapchainBackbuffer";
        ctx.swapchain_textures[i] = ctx.device->createHandleForNativeTexture(
            nvrhi::ObjectTypes::VK_Image,
            nvrhi::Object(vk.swapchain_images[i]),
            td);
        if (!ctx.swapchain_textures[i]) return false;

        nvrhi::FramebufferDesc fbd;
        fbd.addColorAttachment(ctx.swapchain_textures[i]);
        ctx.swapchain_fbs[i] = ctx.device->createFramebuffer(fbd);
        if (!ctx.swapchain_fbs[i]) return false;
    }

    // Create per-frame-in-flight acquire semaphores, NVRHI event queries, and per-swapchain-image present semaphores
    for (VkSemaphore s : vk.acquire_sems) {
        if (s != VK_NULL_HANDLE) VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroySemaphore(vk.device, s, nullptr);
    }
    vk.acquire_sems.clear();
    for (VkSemaphore s : vk.present_sems) {
        if (s != VK_NULL_HANDLE) VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroySemaphore(vk.device, s, nullptr);
    }
    vk.present_sems.clear();
    vk.frame_queries.clear();
    vk.frame_query_armed.clear();
    vk.frame_slot = 0u;
    vk.acquired_slot = 0u;

    VkSemaphoreCreateInfo sci_sem = {};
    sci_sem.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    vk.acquire_sems.resize(VulkanRuntimeState::kVkFramesInFlight, VK_NULL_HANDLE);
    vk.frame_queries.resize(VulkanRuntimeState::kVkFramesInFlight);
    vk.frame_query_armed.assign(VulkanRuntimeState::kVkFramesInFlight, false);
    for (uint32_t i = 0u; i < VulkanRuntimeState::kVkFramesInFlight; ++i) {
        if (VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateSemaphore(vk.device, &sci_sem, nullptr, &vk.acquire_sems[i]) != VK_SUCCESS) {
            return false;
        }
        vk.frame_queries[i] = ctx.device->createEventQuery();
        if (!vk.frame_queries[i]) return false;
    }
    vk.present_sems.resize(real_count, VK_NULL_HANDLE);
    for (uint32_t i = 0u; i < real_count; ++i) {
        if (VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateSemaphore(vk.device, &sci_sem, nullptr, &vk.present_sems[i]) != VK_SUCCESS) {
            return false;
        }
    }
    if (!vk.present_signal_cmd) {
        vk.present_signal_cmd = ctx.device->createCommandList();
        if (!vk.present_signal_cmd) return false;
    }

    ctx.surface_pipeline = build_smoke_graphics_pipeline(ctx, ctx.swapchain_fbs[0]->getFramebufferInfo());
    if (!ctx.surface_pipeline) return false;
    if (ctx.scene && !rebuild_scene_surface_pipeline(ctx)) return false;
    return true;
}

bool finish_surface(RhiContext &ctx, uint32_t mode, uint32_t width, uint32_t height, uint32_t vsync) {
    auto &vk = *ctx.vk_rt;
    VkBool32 supported = VK_FALSE;
    VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPhysicalDeviceSurfaceSupportKHR(
        vk.phys_device, static_cast<uint32_t>(vk.graphics_queue_family), vk.surface, &supported);
    if (!supported || !build_vulkan_swapchain_images(ctx, width, height, vsync)) {
        vulkan_detach_surface(ctx);
        return false;
    }
    ctx.surface_mode = ctx.caps.surface_mode = mode;
    return true;
}

} // namespace

#ifdef _WIN32
bool vulkan_attach_hwnd(RhiContext &ctx, uint64_t hwnd_u64, uint32_t width, uint32_t height, uint32_t vsync) {
    if (!ctx.vk_rt || !hwnd_u64) return false;
    auto &vk = *ctx.vk_rt;
    if (!vk.has_surface_ext || !vk.has_swapchain_ext) return false;

    vulkan_detach_surface(ctx);

    VkWin32SurfaceCreateInfoKHR wci = {};
    wci.sType     = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR;
    wci.hinstance = GetModuleHandleW(nullptr);
    wci.hwnd      = reinterpret_cast<HWND>(static_cast<uintptr_t>(hwnd_u64));
    if (VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateWin32SurfaceKHR(vk.instance, &wci, nullptr, &vk.surface) != VK_SUCCESS) {
        return false;
    }

    return finish_surface(ctx, TR_RHI_SURFACE_HWND, width, height, vsync);
}
#elif defined(__linux__)
bool attach_linux_surface(uint64_t handle, const TrPlatformSurface &surface,
                          uint32_t width, uint32_t height, uint32_t vsync) {
    auto *ctx = reinterpret_cast<RhiContext *>(handle);
    if (!ctx || !ctx->vk_rt) return false;
    auto &vk = *ctx->vk_rt;
    if (surface.kind == TR_SURFACE_HEADLESS) {
        vulkan_detach_surface(*ctx);
        return true;
    }
    if (!width || !height || !surface.display || !surface.window || !vk.has_swapchain_ext) return false;
    VkSurfaceKHR next = VK_NULL_HANDLE;
    uint32_t mode;
    if (surface.kind == TR_SURFACE_WAYLAND && vk.create_wayland) {
        VkWaylandSurfaceCreateInfoKHR info = {};
        info.sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR;
        info.display = static_cast<wl_display *>(surface.display);
        info.surface = reinterpret_cast<wl_surface *>(surface.window);
        if (vk.create_wayland(vk.instance, &info, nullptr, &next) != VK_SUCCESS) return false;
        mode = kSurfaceWayland;
    } else if (surface.kind == TR_SURFACE_X11 && vk.create_xlib) {
        VkXlibSurfaceCreateInfoKHR info = {};
        info.sType = VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR;
        info.dpy = static_cast<Display *>(surface.display);
        info.window = surface.window;
        if (vk.create_xlib(vk.instance, &info, nullptr, &next) != VK_SUCCESS) return false;
        mode = kSurfaceX11;
    } else {
        return false;
    }
    vulkan_detach_surface(*ctx);
    vk.surface = next;
    return finish_surface(*ctx, mode, width, height, vsync);
}
#endif

bool vulkan_resize_surface(RhiContext &ctx, uint32_t width, uint32_t height, uint32_t vsync) {
    if (!ctx.vk_rt || ctx.vk_rt->surface == VK_NULL_HANDLE) return false;
    if (ctx.device) ctx.device->waitForIdle();
    VULKAN_HPP_DEFAULT_DISPATCHER.vkDeviceWaitIdle(ctx.vk_rt->device);
    release_scene_surface_pipeline(ctx);
    ctx.surface_pipeline = nullptr;
    ctx.swapchain_fbs.clear();
    ctx.swapchain_textures.clear();
    if (ctx.device) ctx.device->runGarbageCollection();
    if (build_vulkan_swapchain_images(ctx, width, height, vsync)) return true;
    // Do not leave partially recreated image or semaphore arrays accessible.
    vulkan_detach_surface(ctx);
    return false;
}

bool vulkan_acquire_backbuffer(RhiContext &ctx, uint32_t &out_index) {
    if (!ctx.vk_rt || ctx.vk_rt->swapchain == VK_NULL_HANDLE || !ctx.device || !ctx.raw_device) return false;
    auto &vk = *ctx.vk_rt;
    if (vk.acquire_sems.empty() || vk.frame_queries.empty()) return false;
    const uint32_t slot = vk.frame_slot % VulkanRuntimeState::kVkFramesInFlight;
    if (vk.frame_query_armed[slot]) {
        ctx.device->waitEventQuery(vk.frame_queries[slot]);
        ctx.device->resetEventQuery(vk.frame_queries[slot]);
        vk.frame_query_armed[slot] = false;
        ctx.device->runGarbageCollection();
    }
    uint32_t idx = 0u;
    VkResult res = VULKAN_HPP_DEFAULT_DISPATCHER.vkAcquireNextImageKHR(
        vk.device, vk.swapchain, 5000000000ULL, vk.acquire_sems[slot], VK_NULL_HANDLE, &idx);
    if (res != VK_SUCCESS && res != VK_SUBOPTIMAL_KHR) return false;
    if (idx >= ctx.swapchain_fbs.size() || idx >= vk.present_sems.size()) return false;
    auto *vk_dev = static_cast<nvrhi::vulkan::IDevice *>(ctx.raw_device.Get());
    vk_dev->queueWaitForSemaphore(nvrhi::CommandQueue::Graphics, vk.acquire_sems[slot], 0u);
    vk.acquired_slot = slot;
    out_index = idx;
    return true;
}

bool vulkan_present_backbuffer(RhiContext &ctx, uint32_t index) {
    if (!ctx.vk_rt || ctx.vk_rt->swapchain == VK_NULL_HANDLE || !ctx.device || !ctx.raw_device) return false;
    auto &vk = *ctx.vk_rt;
    if (index >= vk.present_sems.size() || !vk.present_signal_cmd) return false;
    const uint32_t slot = vk.acquired_slot % VulkanRuntimeState::kVkFramesInFlight;
    auto *vk_dev = static_cast<nvrhi::vulkan::IDevice *>(ctx.raw_device.Get());
    vk_dev->queueSignalSemaphore(nvrhi::CommandQueue::Graphics, vk.present_sems[index], 0u);
    vk.present_signal_cmd->open();
    vk.present_signal_cmd->close();
    ctx.device->executeCommandList(vk.present_signal_cmd);
    ctx.device->setEventQuery(vk.frame_queries[slot], nvrhi::CommandQueue::Graphics);
    vk.frame_query_armed[slot] = true;

    VkSemaphore wait_sem = vk.present_sems[index];
    VkPresentInfoKHR pi = {};
    pi.sType              = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.waitSemaphoreCount = 1u;
    pi.pWaitSemaphores    = &wait_sem;
    pi.swapchainCount     = 1u;
    pi.pSwapchains        = &vk.swapchain;
    pi.pImageIndices      = &index;
    VkResult res = VULKAN_HPP_DEFAULT_DISPATCHER.vkQueuePresentKHR(vk.graphics_queue, &pi);
    vk.frame_slot = (slot + 1u) % VulkanRuntimeState::kVkFramesInFlight;
    return (res == VK_SUCCESS || res == VK_SUBOPTIMAL_KHR);
}

void shutdown_vulkan_runtime(RhiContext &ctx) {
    if (!ctx.vk_rt) return;
    vulkan_detach_surface(ctx);
    // Destroy ALL NVRHI resources BEFORE destroying VkDevice / VkInstance!
    ctx.scene.reset();
    ctx.offscreen_pipeline = nullptr;
    ctx.readback_staging = nullptr;
    ctx.offscreen_fb = nullptr;
    ctx.offscreen_rt = nullptr;
    ctx.cs_pipeline = nullptr;
    ctx.cs_binding_set = nullptr;
    ctx.gfx_binding_set = nullptr;
    ctx.cs_layout = nullptr;
    ctx.gfx_layout = nullptr;
    ctx.compute_out_buf = nullptr;
    ctx.params_cb = nullptr;
    ctx.cs_smoke = nullptr;
    ctx.ps_smoke = nullptr;
    ctx.vs_smoke = nullptr;
    ctx.cmd_list = nullptr;
    if (ctx.device) {
        ctx.device->waitForIdle();
        ctx.device->runGarbageCollection();
    }
    ctx.device = nullptr;
    ctx.raw_device = nullptr;

    auto &vk = *ctx.vk_rt;
    if (vk.device != VK_NULL_HANDLE) {
        VULKAN_HPP_DEFAULT_DISPATCHER.vkDeviceWaitIdle(vk.device);
        VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyDevice(vk.device, nullptr);
        vk.device = VK_NULL_HANDLE;
    }
    if (vk.instance != VK_NULL_HANDLE) {
        VULKAN_HPP_DEFAULT_DISPATCHER.vkDestroyInstance(vk.instance, nullptr);
        vk.instance = VK_NULL_HANDLE;
    }
    ctx.vk_rt.reset();
}

} // namespace threert_rhi

extern "C" {

uint32_t tr_rhi_vulkan_available(void) {
    if (!threert_rhi::vk_loader().ensure_loaded()) return 0u;
    uint32_t api_ver = VK_API_VERSION_1_0;
    if (VULKAN_HPP_DEFAULT_DISPATCHER.vkEnumerateInstanceVersion) {
        VULKAN_HPP_DEFAULT_DISPATCHER.vkEnumerateInstanceVersion(&api_ver);
    }
    return (api_ver >= VK_API_VERSION_1_3) ? 1u : 0u;
}

uint64_t tr_rhi_create_vulkan(uint32_t width, uint32_t height, uint32_t enable_validation) {
    if (width == 0u || height == 0u) return 0u;
    if (!threert_rhi::vk_loader().ensure_loaded()) return 0u;

    uint32_t inst_ver = VK_API_VERSION_1_0;
    if (VULKAN_HPP_DEFAULT_DISPATCHER.vkEnumerateInstanceVersion) {
        VULKAN_HPP_DEFAULT_DISPATCHER.vkEnumerateInstanceVersion(&inst_ver);
    }
    if (inst_ver < VK_API_VERSION_1_3) return 0u;

    auto ctx = std::make_unique<threert_rhi::RhiContext>();
    ctx->width = width;
    ctx->height = height;
    ctx->validation_enabled = (enable_validation != 0u);
    ctx->vk_rt.reset(new threert_rhi::VulkanRuntimeState());
    auto &vk = *ctx->vk_rt;

    // 1. Enumerate instance extensions
    uint32_t iext_count = 0u;
    VULKAN_HPP_DEFAULT_DISPATCHER.vkEnumerateInstanceExtensionProperties(nullptr, &iext_count, nullptr);
    std::vector<VkExtensionProperties> iext_props(iext_count);
    if (iext_count > 0u) {
        VULKAN_HPP_DEFAULT_DISPATCHER.vkEnumerateInstanceExtensionProperties(nullptr, &iext_count, iext_props.data());
    }
    std::unordered_set<std::string> avail_iexts;
    for (const auto &p : iext_props) avail_iexts.insert(p.extensionName);

    std::vector<const char *> enabled_iexts;
#ifdef _WIN32
    if (threert_rhi::has_ext(avail_iexts, VK_KHR_SURFACE_EXTENSION_NAME) &&
        threert_rhi::has_ext(avail_iexts, VK_KHR_WIN32_SURFACE_EXTENSION_NAME)) {
        enabled_iexts.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
        enabled_iexts.push_back(VK_KHR_WIN32_SURFACE_EXTENSION_NAME);
        vk.has_surface_ext = true;
    }
#elif defined(__linux__)
    if (threert_rhi::has_ext(avail_iexts, VK_KHR_SURFACE_EXTENSION_NAME)) {
        for (TrSurfaceKind kind : {TR_SURFACE_WAYLAND, TR_SURFACE_X11}) {
            const char *name = tr_linux_vk_surface_extension(kind);
            if (!threert_rhi::has_ext(avail_iexts, name)) continue;
            if (!vk.has_surface_ext) enabled_iexts.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
            enabled_iexts.push_back(name);
            vk.has_surface_ext = true;
        }
    }
#endif

    VkApplicationInfo app_info = {};
    app_info.sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName   = "three.rt (3RT)";
    app_info.applicationVersion = VK_MAKE_API_VERSION(0, 1, 0, 0);
    app_info.pEngineName        = "threert_rhi";
    app_info.engineVersion      = VK_MAKE_API_VERSION(0, 6, 0, 0);
    app_info.apiVersion         = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici = {};
    ici.sType                   = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo        = &app_info;
    ici.enabledExtensionCount   = static_cast<uint32_t>(enabled_iexts.size());
    ici.ppEnabledExtensionNames = enabled_iexts.empty() ? nullptr : enabled_iexts.data();

    if (VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateInstance(&ici, nullptr, &vk.instance) != VK_SUCCESS || vk.instance == VK_NULL_HANDLE) {
        return 0u;
    }
    VULKAN_HPP_DEFAULT_DISPATCHER.init(vk::Instance(vk.instance));
#ifdef __linux__
    if (vk.has_surface_ext) {
        auto get = threert_rhi::vk_loader().get_instance_proc_addr;
        vk.create_xlib = reinterpret_cast<PFN_vkCreateXlibSurfaceKHR>(get(vk.instance, "vkCreateXlibSurfaceKHR"));
        vk.create_wayland = reinterpret_cast<PFN_vkCreateWaylandSurfaceKHR>(get(vk.instance, "vkCreateWaylandSurfaceKHR"));
    }
#endif

    // 2. Pick best Vulkan 1.3 physical device (prefer discrete GPU)
    uint32_t pd_count = 0u;
    VULKAN_HPP_DEFAULT_DISPATCHER.vkEnumeratePhysicalDevices(vk.instance, &pd_count, nullptr);
    if (pd_count == 0u) {
        threert_rhi::shutdown_vulkan_runtime(*ctx);
        return 0u;
    }
    std::vector<VkPhysicalDevice> pds(pd_count);
    VULKAN_HPP_DEFAULT_DISPATCHER.vkEnumeratePhysicalDevices(vk.instance, &pd_count, pds.data());

    VkPhysicalDevice best_pd = VK_NULL_HANDLE;
    int best_score = -1;
    int best_qfam = -1;
    VkPhysicalDeviceProperties best_props = {};

    for (VkPhysicalDevice pd : pds) {
        VkPhysicalDeviceProperties props = {};
        VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPhysicalDeviceProperties(pd, &props);
        if (props.apiVersion < VK_API_VERSION_1_3) continue;

        uint32_t qf_count = 0u;
        VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_count);
        VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, qfs.data());
        int qfam = -1;
        for (uint32_t i = 0u; i < qf_count; ++i) {
            if ((qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
                qfam = static_cast<int>(i);
                break;
            }
        }
        if (qfam < 0) continue;

        int score = 10;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 100;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 50;
        if (score > best_score) {
            best_score = score;
            best_pd = pd;
            best_qfam = qfam;
            best_props = props;
        }
    }

    if (best_pd == VK_NULL_HANDLE || best_qfam < 0) {
        threert_rhi::shutdown_vulkan_runtime(*ctx);
        return 0u;
    }

    vk.phys_device = best_pd;
    vk.graphics_queue_family = best_qfam;
    ctx->adapter_name = std::string(best_props.deviceName) + " (Vulkan 1.3)";

    VkPhysicalDeviceMemoryProperties mem_props = {};
    VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPhysicalDeviceMemoryProperties(best_pd, &mem_props);
    uint64_t vram_bytes = 0u;
    for (uint32_t i = 0u; i < mem_props.memoryHeapCount; ++i) {
        if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            vram_bytes = std::max(vram_bytes, static_cast<uint64_t>(mem_props.memoryHeaps[i].size));
        }
    }
    ctx->caps.dedicated_vram_mb = static_cast<uint32_t>(vram_bytes / (1024ull * 1024ull));

    // 3. Query device extensions & supported Vulkan 1.1 / 1.2 / 1.3 / Mesh / RT features
    uint32_t dext_count = 0u;
    VULKAN_HPP_DEFAULT_DISPATCHER.vkEnumerateDeviceExtensionProperties(best_pd, nullptr, &dext_count, nullptr);
    std::vector<VkExtensionProperties> dext_props(dext_count);
    if (dext_count > 0u) {
        VULKAN_HPP_DEFAULT_DISPATCHER.vkEnumerateDeviceExtensionProperties(best_pd, nullptr, &dext_count, dext_props.data());
    }
    std::unordered_set<std::string> avail_dexts;
    for (const auto &p : dext_props) avail_dexts.insert(p.extensionName);

    VkPhysicalDeviceFeatures2 sup_f2 = {};
    sup_f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    VkPhysicalDeviceVulkan11Features sup_11 = {};
    sup_11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceVulkan12Features sup_12 = {};
    sup_12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan13Features sup_13 = {};
    sup_13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceMeshShaderFeaturesEXT sup_mesh = {};
    sup_mesh.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR sup_as = {};
    sup_as.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    VkPhysicalDeviceRayQueryFeaturesKHR sup_rq = {};
    sup_rq.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;

    sup_f2.pNext = &sup_11;
    sup_11.pNext = &sup_12;
    sup_12.pNext = &sup_13;
    void **tail_next = &sup_13.pNext;

    const bool avail_mesh = threert_rhi::has_ext(avail_dexts, VK_EXT_MESH_SHADER_EXTENSION_NAME);
    const bool avail_rt =
        threert_rhi::has_ext(avail_dexts, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
        threert_rhi::has_ext(avail_dexts, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) &&
        threert_rhi::has_ext(avail_dexts, VK_KHR_RAY_QUERY_EXTENSION_NAME);

    if (avail_mesh) { *tail_next = &sup_mesh; tail_next = &sup_mesh.pNext; }
    if (avail_rt) {
        *tail_next = &sup_as; tail_next = &sup_as.pNext;
        *tail_next = &sup_rq; tail_next = &sup_rq.pNext;
    }
    VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPhysicalDeviceFeatures2(best_pd, &sup_f2);

    std::vector<const char *> enabled_dexts;
    if (vk.has_surface_ext && threert_rhi::has_ext(avail_dexts, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
        enabled_dexts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        vk.has_swapchain_ext = true;
    }

    VkPhysicalDeviceFeatures2 en_f2 = {};
    en_f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    en_f2.features.samplerAnisotropy              = sup_f2.features.samplerAnisotropy;
    en_f2.features.shaderClipDistance             = sup_f2.features.shaderClipDistance;
    en_f2.features.shaderInt64                    = sup_f2.features.shaderInt64;
    en_f2.features.fragmentStoresAndAtomics       = sup_f2.features.fragmentStoresAndAtomics;
    en_f2.features.vertexPipelineStoresAndAtomics = sup_f2.features.vertexPipelineStoresAndAtomics;
    en_f2.features.fillModeNonSolid               = sup_f2.features.fillModeNonSolid;
    en_f2.features.independentBlend               = sup_f2.features.independentBlend;
    en_f2.features.multiDrawIndirect              = sup_f2.features.multiDrawIndirect;
    en_f2.features.drawIndirectFirstInstance      = sup_f2.features.drawIndirectFirstInstance;
    en_f2.features.textureCompressionBC           = sup_f2.features.textureCompressionBC;
    en_f2.features.imageCubeArray                 = sup_f2.features.imageCubeArray;
    en_f2.features.shaderImageGatherExtended      = sup_f2.features.shaderImageGatherExtended;
    en_f2.features.shaderStorageImageExtendedFormats = sup_f2.features.shaderStorageImageExtendedFormats;

    VkPhysicalDeviceVulkan11Features en_11 = {};
    en_11.sType                = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    en_11.shaderDrawParameters = sup_11.shaderDrawParameters;

    VkPhysicalDeviceVulkan12Features en_12 = {};
    en_12.sType                                              = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    en_12.timelineSemaphore                                  = sup_12.timelineSemaphore;
    en_12.scalarBlockLayout                                  = sup_12.scalarBlockLayout;
    en_12.bufferDeviceAddress                                = sup_12.bufferDeviceAddress;
    en_12.descriptorIndexing                                 = sup_12.descriptorIndexing;
    en_12.runtimeDescriptorArray                             = sup_12.runtimeDescriptorArray;
    en_12.descriptorBindingPartiallyBound                    = sup_12.descriptorBindingPartiallyBound;
    en_12.descriptorBindingSampledImageUpdateAfterBind       = sup_12.descriptorBindingSampledImageUpdateAfterBind;
    en_12.descriptorBindingStorageImageUpdateAfterBind       = sup_12.descriptorBindingStorageImageUpdateAfterBind;
    en_12.descriptorBindingStorageBufferUpdateAfterBind      = sup_12.descriptorBindingStorageBufferUpdateAfterBind;
    en_12.descriptorBindingUniformBufferUpdateAfterBind      = sup_12.descriptorBindingUniformBufferUpdateAfterBind;
    en_12.descriptorBindingUpdateUnusedWhilePending          = sup_12.descriptorBindingUpdateUnusedWhilePending;
    en_12.shaderSampledImageArrayNonUniformIndexing          = sup_12.shaderSampledImageArrayNonUniformIndexing;
    en_12.shaderStorageBufferArrayNonUniformIndexing         = sup_12.shaderStorageBufferArrayNonUniformIndexing;
    en_12.hostQueryReset                                     = sup_12.hostQueryReset;
    en_12.imagelessFramebuffer                               = sup_12.imagelessFramebuffer;
    en_12.shaderInt8                                         = sup_12.shaderInt8;
    en_12.uniformAndStorageBuffer8BitAccess                  = sup_12.uniformAndStorageBuffer8BitAccess;
    en_12.shaderFloat16                                      = sup_12.shaderFloat16;
    en_12.drawIndirectCount                                  = sup_12.drawIndirectCount;

    VkPhysicalDeviceVulkan13Features en_13 = {};
    en_13.sType            = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    en_13.synchronization2 = sup_13.synchronization2;
    en_13.maintenance4     = sup_13.maintenance4;
    en_13.dynamicRendering = sup_13.dynamicRendering;
    en_13.shaderDemoteToHelperInvocation = sup_13.shaderDemoteToHelperInvocation;

    en_f2.pNext = &en_11;
    en_11.pNext = &en_12;
    en_12.pNext = &en_13;
    void **en_tail = &en_13.pNext;

    VkPhysicalDeviceMeshShaderFeaturesEXT en_mesh = {};
    en_mesh.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
    bool mesh_enabled = false;
    if (avail_mesh && sup_mesh.taskShader && sup_mesh.meshShader) {
        enabled_dexts.push_back(VK_EXT_MESH_SHADER_EXTENSION_NAME);
        en_mesh.taskShader = VK_TRUE;
        en_mesh.meshShader = VK_TRUE;
        *en_tail = &en_mesh;
        en_tail = &en_mesh.pNext;
        mesh_enabled = true;
    }

    VkPhysicalDeviceAccelerationStructureFeaturesKHR en_as = {};
    en_as.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    VkPhysicalDeviceRayQueryFeaturesKHR en_rq = {};
    en_rq.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    bool rt_enabled = false;
    if (avail_rt && sup_as.accelerationStructure && sup_rq.rayQuery && sup_12.bufferDeviceAddress) {
        enabled_dexts.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        enabled_dexts.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        enabled_dexts.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
        if (threert_rhi::has_ext(avail_dexts, VK_KHR_SPIRV_1_4_EXTENSION_NAME)) {
            enabled_dexts.push_back(VK_KHR_SPIRV_1_4_EXTENSION_NAME);
        }
        if (threert_rhi::has_ext(avail_dexts, VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME)) {
            enabled_dexts.push_back(VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME);
        }
        en_as.accelerationStructure = VK_TRUE;
        en_rq.rayQuery = VK_TRUE;
        *en_tail = &en_as; en_tail = &en_as.pNext;
        *en_tail = &en_rq; en_tail = &en_rq.pNext;
        rt_enabled = true;
    }

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci = {};
    qci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = static_cast<uint32_t>(best_qfam);
    qci.queueCount       = 1u;
    qci.pQueuePriorities = &qprio;

    VkDeviceCreateInfo dci = {};
    dci.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext                   = &en_f2;
    dci.queueCreateInfoCount    = 1u;
    dci.pQueueCreateInfos       = &qci;
    dci.enabledExtensionCount   = static_cast<uint32_t>(enabled_dexts.size());
    dci.ppEnabledExtensionNames = enabled_dexts.empty() ? nullptr : enabled_dexts.data();

    if (VULKAN_HPP_DEFAULT_DISPATCHER.vkCreateDevice(best_pd, &dci, nullptr, &vk.device) != VK_SUCCESS || vk.device == VK_NULL_HANDLE) {
        threert_rhi::shutdown_vulkan_runtime(*ctx);
        return 0u;
    }
    VULKAN_HPP_DEFAULT_DISPATCHER.init(vk::Device(vk.device));
    VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceQueue(vk.device, static_cast<uint32_t>(best_qfam), 0u, &vk.graphics_queue);

    // 4. Populate TrRhiCaps
    ctx->caps.backend_id        = TR_RHI_BACKEND_VULKAN;
    ctx->caps.shader_model      = 0x66u; // SM 6.6 -> Vulkan 1.3 SPIR-V
    ctx->caps.mesh_shader_tier  = mesh_enabled ? 10u : 0u;
    ctx->caps.raytracing_tier   = rt_enabled ? 11u : 0u;
    ctx->caps.enhanced_barriers = en_13.synchronization2 ? 1u : 0u;
    ctx->caps.bindless_tier     = en_12.descriptorIndexing ? 3u : 1u;
    ctx->caps.tearing_supported = vk.has_swapchain_ext ? 1u : 0u;
    ctx->caps.hdr_supported     = 0u;
    ctx->caps.agility_sdk_ver   = 0u;
    ctx->caps.vendor_dll_flags  = tr_rhi_probe_vendor_dlls();
    ctx->caps.dcomp_supported   = 0u;
    ctx->caps.nvrhi_header_ver  = nvrhi::c_HeaderVersion;

    // 5. Wrap in NVIDIA NVRHI Vulkan Device
    nvrhi::vulkan::DeviceDesc nd;
    nd.errorCB                                        = &ctx->message_cb;
    nd.instance                                       = vk.instance;
    nd.physicalDevice                                 = vk.phys_device;
    nd.device                                         = vk.device;
    nd.graphicsQueue                                  = vk.graphics_queue;
    nd.graphicsQueueIndex                             = vk.graphics_queue_family;
    nd.instanceExtensions                             = enabled_iexts.empty() ? nullptr : enabled_iexts.data();
    nd.numInstanceExtensions                          = enabled_iexts.size();
    nd.deviceExtensions                               = enabled_dexts.empty() ? nullptr : enabled_dexts.data();
    nd.numDeviceExtensions                            = enabled_dexts.size();
    nd.bufferDeviceAddressSupported                   = (en_12.bufferDeviceAddress == VK_TRUE);
    nd.descriptorBindingUniformBufferUpdateAfterBind  = (en_12.descriptorBindingUniformBufferUpdateAfterBind == VK_TRUE);

    ctx->raw_device = nvrhi::vulkan::createDevice(nd);
    if (!ctx->raw_device) {
        threert_rhi::shutdown_vulkan_runtime(*ctx);
        return 0u;
    }
    ctx->device = ctx->validation_enabled
        ? nvrhi::validation::createValidationLayer(ctx->raw_device)
        : ctx->raw_device;

    if (!threert_rhi::init_smoke_resources(*ctx)) {
        threert_rhi::shutdown_vulkan_runtime(*ctx);
        return 0u;
    }

    return reinterpret_cast<uint64_t>(ctx.release());
}

uint64_t tr_rhi_create_scene_vulkan(
    uint32_t width,
    uint32_t height,
    uint32_t instance_cap,
    uint32_t enable_validation)
{
    uint64_t handle = tr_rhi_create_vulkan(width, height, enable_validation);
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!threert_rhi::init_scene_state(*ctx, instance_cap > 0u ? instance_cap : 64u)) {
        tr_rhi_destroy(handle);
        return 0u;
    }
    return handle;
}

} // extern "C"
