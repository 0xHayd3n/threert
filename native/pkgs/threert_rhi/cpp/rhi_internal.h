#pragma once

#include "rhi_api.h"
#include "rhi_hitch.h"
#include "rhi_placed_heap.h"
#include "rhi_update_list.h"

#include <nvrhi/utils.h>
#include <nvrhi/validation.h>

#ifdef _WIN32
#include <nvrhi/d3d12.h>
#include <dxgi1_6.h>
#include <dcomp.h>
#include <wrl/client.h>
#endif

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace threert_rhi {

#ifdef _WIN32
using Microsoft::WRL::ComPtr;
#endif

constexpr uint32_t kSwapchainBuffers = 3u;
constexpr uint32_t kAgilitySdkVersion = 621u;
constexpr uint32_t kShadowMapSize = 2048u;
constexpr uint32_t kBindlessInitialCap = 1024u;
constexpr uint32_t kMaxHizMips = 12u;
constexpr uint32_t kPassTimerRingSlots = 6u;

enum PassTimerId : uint32_t {
    kPassTimerTotal = 0u,
    kPassTimerCull,
    kPassTimerVsmZpre,
    kPassTimerOpaquePass1,
    kPassTimerHizPass2,
    kPassTimerSky,
    kPassTimerRt,
    kPassTimerTransparentVfx,
    kPassTimerGtaoVol,
    kPassTimerUpscaler,
    kPassTimerPost,
    kPassTimerCount
};

struct PassTimerRingSlot {
    nvrhi::TimerQueryHandle queries[kPassTimerCount];
    bool active[kPassTimerCount] = {};
    bool in_flight = false;
    uint32_t frame_index = 0u;
    uint32_t cpu_encode_us = 0u;
};

uint64_t now_us();

class RhiMessageCallback final : public nvrhi::IMessageCallback {
public:
    void message(nvrhi::MessageSeverity severity, const char *messageText) override;
};

// ============================================================================
// GPU Struct Layouts Matching HLSL SM 6.6 Shaders
// ============================================================================

struct alignas(16) GpuSceneParamsV2 {
    TrRhiSceneParams base;            // 464B — exact Phase 1/2 layout
    float unjittered_vp[16];          // +64B
    float prev_unjittered_vp[16];     // +64B
    float prev_cam_pos[4];            // xyz = prev cam pos, w = prev_time_sec
    float jitter_params[4];           // xy = jitter_px, zw = prev_jitter_px
    float viewport_params[4];         // xy = render_wh, zw = display_wh
    float camera_params[4];           // x = near, y = far, z = fov_y_rad, w = frame_delta_ms
    float hdr_params[4];              // x = peak_nits, y = paper_white_nits, z = sharpness, w = exposure_bias
    uint32_t temporal_meta[4];        // x = upscaler_active, y = debug_view, z = frame_idx, w = reset_history
    // Native Weather & Atmosphere v1 (+160B -> 848B total, exact match to TrRhiWeatherConfig)
    TrRhiWeatherConfig weather;
    // Reactive Foliage & Battlefield Stamp Map bounds (+16B -> 864B total)
    float foliage_stamp_bounds[4]; // x = world_min_x, y = world_min_z, z = inv_world_span, w = active
    // Phase 6 Cluster LOD, HDR calibration, Volumetric Clouds & Planetary Rings (+48B -> 912B total)
    float phase6_lod_hdr[4];       // x = cluster_lod_error_px, y = hdr_shadow_lift, z = tonemap_mode, w = cloud_shadow_half_ext
    float phase6_clouds[4];        // x = coverage, y = base_alt, z = top_alt, w = density
    float phase6_rings[4];         // x = ring_intensity, y = ring_tilt_rad, z = cloud_shadow_strength, w = cloud_cam_x_or_flags
    // Phase 7 GPU Terrain Crater Displacement & Deferred Battle-Scar Decal Ring (+32B -> 944B total)
    float crater_map_bounds[4];    // x = world_min_x, y = world_min_z, z = inv_world_span, w = active_depth_scale (0=off)
    float phase7_scars[4];         // x = active_scar_count, y = scar_heat_scale, z = crater_tex_res, w = flags
    // Phase 23 GPU Virtual Terrain Clipmap & True Refractive Water (+48B -> 992B total)
    float phase23_vt_near[4];      // x = min_x, y = min_z, z = inv_span, w = active (0/1)
    float phase23_vt_far[4];       // x = min_x, y = min_z, z = inv_span, w = active (0/1)
    float phase23_water[4];        // x = refract_active (0/1), y = inv_render_w, z = inv_render_h, w = skirt_blend_enabled
};
static_assert(sizeof(GpuSceneParamsV2) == 992u, "GpuSceneParamsV2 size mismatch");

struct alignas(16) GpuUpscaleParams {
    uint32_t render_w;
    uint32_t render_h;
    uint32_t display_w;
    uint32_t display_h;
    float    jitter_x;
    float    jitter_y;
    float    sharpness;
    uint32_t reset_flag;
};
static_assert(sizeof(GpuUpscaleParams) == 32u, "GpuUpscaleParams size mismatch");

// Phase 4 Lighting Constant Buffer (register(b2), 720B)
struct alignas(16) GpuLightingParams {
    float    vsm_vp[TR_RHI_VSM_CLIPMAPS][16];      // 256B: 4 snapped directional clipmap matrices
    float    vsm_extents[4];                       // 16B: world half-extents (18, 52, 144, 340)
    int32_t  vsm_shift_xy[TR_RHI_VSM_CLIPMAPS][4]; // 64B: xyz=one-shot scroll/invalidate, w=packed absolute owner origin
    float    gi_near_origin[4];                    // 16B: xyz = cascade0 min world pos, w = voxel size (2.0)
    float    gi_far_origin[4];                     // 16B: xyz = cascade1 min world pos, w = voxel size (8.0)
    float    gi_params[4];                         // 16B: x=intensity, y=ao_strength, z=temporal_alpha, w=vsm_bias
    float    vol_params[4];                        // 16B: x=density, y=height_falloff, z=scatter_g, w=smoke_gain
    float    vol_color[4];                         // 16B: xyz=tint, w=nebula_gain
    float    cluster_params[4];                    // 16B: x=z_near, y=z_far, z=log_scale, w=log_bias
    uint32_t lighting_flags[4];                    // 16B: x=p4_bits, y=split bit + static count (or unified page cap), z=active_lights, w=frame_idx
    float    vsm_tuning[4];                        // 16B: x=bias, y=softness, z=moving_bounds_count, w=reset_gi
    uint32_t terrain_layers[64];                   // 256B: 64 packed (albedo_id | (normal_id << 16)) .TED terrain splat slots
};
static_assert(sizeof(GpuLightingParams) == 720u, "GpuLightingParams size mismatch");

struct alignas(16) GpuVsmDirtyPage {
    uint32_t clip_idx;
    uint32_t vx;
    uint32_t vy;
    uint32_t phys_idx;
};
static_assert(sizeof(GpuVsmDirtyPage) == 16u, "GpuVsmDirtyPage size mismatch");

struct alignas(8) GpuVsmPageDrawPair {
    uint32_t instance_idx;
    uint32_t dirty_page_idx;
};
static_assert(sizeof(GpuVsmPageDrawPair) == 8u, "GpuVsmPageDrawPair size mismatch");

struct alignas(16) GpuMovingSphere {
    float x, y, z, radius;
};
static_assert(sizeof(GpuMovingSphere) == 16u, "GpuMovingSphere size mismatch");

struct alignas(16) GpuClusterAabb {
    float min_xyz_w[4];
    float max_xyz_w[4];
};
static_assert(sizeof(GpuClusterAabb) == 32u, "GpuClusterAabb size mismatch");

struct Phase4State;
struct Phase4Deleter {
    void operator()(Phase4State *p) const;
};

// Phase 5 Hardware Ray Tracing & DirectStorage Async Streaming
struct alignas(16) GpuRtParams {
    uint32_t rt_flags[4];     // x=flags(1=refl,2=shad,4=gi,8=half_res), y=trace_w, z=trace_h, w=frame_idx
    float    rt_tuning[4];    // x=refl_intensity, y=rough_cutoff, z=max_dist, w=sun_radius
    float    rt_denoise[4];   // x=shadow_blend, y=rt_gi_intensity, z=temporal_alpha, w=normal_bias
    uint32_t rt_aux[4];       // x=atrous_step, y=reset_history, z=tlas_count, w=render_w
    uint32_t rt_aux2[4];      // x=render_h, y=z_near_bits, z=z_far_bits, w=pad
};
static_assert(sizeof(GpuRtParams) == 80u, "GpuRtParams size mismatch");

struct alignas(16) GpuRtMeshInfo {
    uint32_t base_vertex;
    uint32_t first_index;
    uint32_t mesh_kind;    // 0=rigid, 1=skinned, 2=pbr_ext
    uint32_t skin_slot;
    uint32_t vertex_count;
    uint32_t index_count;
    uint32_t albedo_slot;
    uint32_t pbr_flags;
};
static_assert(sizeof(GpuRtMeshInfo) == 32u, "GpuRtMeshInfo size mismatch");

struct Phase5RtState;
struct Phase5RtDeleter {
    void operator()(Phase5RtState *p) const;
};

struct StreamQueueState;
struct StreamQueueDeleter {
    void operator()(StreamQueueState *p) const;
};

struct GalaxyState;
struct GalaxyDeleter {
    void operator()(GalaxyState *p) const;
};

struct VulkanRuntimeState;
struct VulkanRuntimeDeleter {
    void operator()(VulkanRuntimeState *p) const;
};

struct Bc7EncoderState;
struct Bc7EncoderDeleter {
    void operator()(Bc7EncoderState *p) const;
};

struct SdfGenState;
struct SdfGenDeleter {
    void operator()(SdfGenState *p) const;
};

struct PrevModelEntry {
    uint64_t key = 0ull;
    float model[16] = {};
    uint64_t last_frame = 0ull;
    uint8_t state = 0u; // 0 = empty, 1 = occupied, 2 = tombstone
};

// Phase 5.1: Cache-friendly power-of-2 open-addressed hash table for dynamic entity prev-model history.
// Eliminates per-frame std::unordered_map node allocations & pointer chasing.
struct FlatEntityHistory {
    std::vector<PrevModelEntry> slots;
    size_t count = 0u;
    size_t tombstones = 0u;

    static inline uint64_t mix64(uint64_t k) {
        k ^= k >> 33u;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33u;
        k *= 0xc4ceb9fe1a85ec53ULL;
        k ^= k >> 33u;
        return k;
    }

    void clear() {
        slots.clear();
        count = 0u;
        tombstones = 0u;
    }

    void rehash(size_t new_cap) {
        size_t cap = 1024u;
        while (cap < new_cap) cap <<= 1u;
        std::vector<PrevModelEntry> next(cap);
        const size_t mask = cap - 1u;
        size_t live = 0u;
        for (const auto &e : slots) {
            if (e.state != 1u) continue;
            size_t idx = static_cast<size_t>(mix64(e.key)) & mask;
            while (next[idx].state == 1u) idx = (idx + 1u) & mask;
            next[idx] = e;
            ++live;
        }
        slots.swap(next);
        count = live;
        tombstones = 0u;
    }

    PrevModelEntry *find(uint64_t key) {
        if (slots.empty()) return nullptr;
        const size_t mask = slots.size() - 1u;
        size_t idx = static_cast<size_t>(mix64(key)) & mask;
        for (size_t probe = 0u; probe < slots.size(); ++probe) {
            auto &s = slots[idx];
            if (s.state == 0u) return nullptr;
            if (s.state == 1u && s.key == key) return &s;
            idx = (idx + 1u) & mask;
        }
        return nullptr;
    }

    PrevModelEntry &upsert(uint64_t key) {
        if (slots.empty() || (count + tombstones + 1u) * 10u >= slots.size() * 7u) {
            size_t want = std::max<size_t>(slots.empty() ? 2048u : (count * 2u + 512u), 2048u);
            if (!slots.empty() && count * 10u >= slots.size() * 5u) want = slots.size() * 2u;
            rehash(want);
        }
        const size_t mask = slots.size() - 1u;
        size_t idx = static_cast<size_t>(mix64(key)) & mask;
        size_t first_tomb = SIZE_MAX;
        for (;;) {
            auto &s = slots[idx];
            if (s.state == 0u) {
                size_t dst = (first_tomb != SIZE_MAX) ? first_tomb : idx;
                if (first_tomb != SIZE_MAX && tombstones > 0u) --tombstones;
                auto &d = slots[dst];
                d.key = key;
                d.state = 1u;
                ++count;
                return d;
            }
            if (s.state == 1u && s.key == key) {
                return s;
            }
            if (s.state == 2u && first_tomb == SIZE_MAX) {
                first_tomb = idx;
            }
            idx = (idx + 1u) & mask;
        }
    }

    void prune_older_than(uint64_t min_frame) {
        if (slots.empty()) return;
        for (auto &s : slots) {
            if (s.state == 1u && s.last_frame < min_frame) {
                s.state = 2u;
                if (count > 0u) --count;
                ++tombstones;
            }
        }
        if (tombstones * 4u > slots.size()) {
            rehash(std::max<size_t>(count * 2u + 512u, 2048u));
        }
    }
};

// Phase 5.1: Persistent background CPU prep worker (zero per-frame thread creation overhead)
struct Phase5CpuWorker {
    std::thread worker;
    std::mutex mu;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    std::function<void()> task;
    bool has_task = false;
    bool stop = false;
    bool started = false;

    void ensure_started() {
        if (started) return;
        started = true;
        worker = std::thread([this]() {
            for (;;) {
                std::function<void()> fn;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv_start.wait(lk, [this]() { return stop || has_task; });
                    if (stop) break;
                    fn = std::move(task);
                }
                if (fn) fn();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    has_task = false;
                }
                cv_done.notify_one();
            }
        });
    }

    void run_async(std::function<void()> fn) {
        ensure_started();
        {
            std::lock_guard<std::mutex> lk(mu);
            task = std::move(fn);
            has_task = true;
        }
        cv_start.notify_one();
    }

    void wait() {
        if (!started) return;
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [this]() { return !has_task; });
    }

    ~Phase5CpuWorker() {
        if (!started) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_start.notify_one();
        if (worker.joinable()) worker.join();
    }
};

struct GpuVfxState;
struct GpuVfxDeleter {
    void operator()(GpuVfxState *p) const;
};

struct GpuSkinState;
struct GpuSkinDeleter {
    void operator()(GpuSkinState *p) const;
};

struct TerrainVtState;
struct TerrainVtDeleter {
    void operator()(TerrainVtState *p) const;
};

struct GpuFloraState;
struct GpuFloraDeleter {
    void operator()(GpuFloraState *p) const;
};

struct RetainedDynamicEntity {
    uint64_t      entity_id = 0ull;
    uint32_t      mesh_slot = 0u;
    uint32_t      flags = 0u;
    TrRhiInstance inst = {};
};

struct UpscalerState;

struct alignas(16) GpuDrawMeta {
    uint32_t mesh_offset;
    uint32_t mesh_id;
    uint32_t skin_base;
    uint32_t pbr_flags;
    uint32_t pbr_albedo_slot;
    uint32_t pbr_normal_slot;
    uint32_t pbr_orm_slot;
    uint32_t pbr_wear_slot;
    float uv_scale;
    float metallic_override;
    float roughness_override;
    float pad_m0;
    float base_color[4];
    float emissive_rgb[4];
};
static_assert(sizeof(GpuDrawMeta) == 80u, "GpuDrawMeta size mismatch");

// Phase 2 + 16: Small 128-byte Cull CB (frustum planes + Hi-Z + strategic icon cutoff) paired with StructuredBuffer<GpuCullMeshMeta>
struct alignas(16) GpuCullUniforms {
    float planes[6][4];
    float hiz_params[4]; // x=hiz_w, y=hiz_h, z=hiz_mips, w=use_hiz (0/1)
    uint32_t max_meshes;
    uint32_t pass_static;            // bit0 = pass_index (0/1), bits[1..31] = static_instance_count
    float    icon_cutoff_px;         // Phase 16: >0 culls small dynamic 3D entities below px diameter
    float    icon_cutoff_max_radius; // Phase 16: max world bound_radius eligible for icon cutoff
};
static_assert(sizeof(GpuCullUniforms) == 128u, "GpuCullUniforms size mismatch");

struct GpuCullMeshMeta {
    uint32_t mesh_offset;
    float bound_radius;
    uint32_t base_vertex;
    uint32_t first_index;
    uint32_t index_count;
    uint32_t first_meshlet;
    uint32_t meshlet_count;
    uint32_t mesh_kind;
    uint32_t bucket_capacity;
};
static_assert(sizeof(GpuCullMeshMeta) == 36u, "GpuCullMeshMeta size mismatch");

struct Phase6CloudsState;
struct Phase6CloudsDeleter {
    void operator()(Phase6CloudsState *p) const;
};

struct GpuMeshletDesc {
    uint32_t vertex_offset;   // Offset into mega_meshlet_vertices
    uint32_t triangle_offset; // Byte/uint32 offset into mega_meshlet_triangles (4 bytes per uint32)
    uint32_t vertex_count;    // <= 64
    uint32_t triangle_count;  // <= 124
    float center[3];
    float radius;
    float cone_axis[3];
    float cone_cutoff;
    // Phase 6.1 Continuous Cluster LOD DAG crack-free cut spheres & monotonic error bounds
    float group_center[3];
    float group_radius;
    float parent_center[3];
    float parent_radius;
    float cluster_error;      // 0.0f for LOD0 leaves; strictly monotonic with LOD level
    float parent_error;       // 1e30f for coarsest roots; equals parent cluster_error bit-for-bit
    uint32_t lod_level;       // 0 = finest, 1..3 = coarser simplified DAG levels
    uint32_t lod_tri_equiv;   // equivalent LOD0 triangles represented by this cluster
};
static_assert(sizeof(GpuMeshletDesc) == 96u, "GpuMeshletDesc size mismatch");

struct alignas(16) GpuHizParams {
    uint32_t src_w;
    uint32_t src_h;
    uint32_t dst_w;
    uint32_t dst_h;
};
static_assert(sizeof(GpuHizParams) == 16u, "GpuHizParams size mismatch");

struct alignas(16) GpuShadowPass {
    float light_vp[16];
    float time_sec[4];
};
static_assert(sizeof(GpuShadowPass) == 80u, "GpuShadowPass size mismatch");

struct alignas(16) GpuPmremParams {
    float sun_dir_intensity[4];
    float fog_color_mode[4];
    float mip_params[4];
    float atmo_rayleigh[4];
    float atmo_mie_clouds[4];
    float atmo_ground_tint[4];
    float wx_meta[4];      // x = enabled, y = storm_level, z = volcanic_glow, w = night_factor
    float wx_zenith[4];    // rgb = linear zenith, w = fog weight
    float wx_horizon[4];   // rgb = linear horizon, w = cloud cover
    float wx_lightning[4]; // xyz = flash dir, w = flash intensity
    float wx_optics[4];    // x = sunGlare, y = stretch, z = dust, w = starVis
    float wx_surface[4];   // x = groundFrost, y = rainLens, z = dustLens, w = nightFactor
};
static_assert(sizeof(GpuPmremParams) == 192u, "GpuPmremParams size mismatch");

struct alignas(16) GpuBloomParams {
    float inv_src_w;
    float inv_src_h;
    float threshold;
    float knee;
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t mode;
    uint32_t pad;
};
static_assert(sizeof(GpuBloomParams) == 32u, "GpuBloomParams size mismatch");

struct GpuDrawIndexedIndirectArgs {
    uint32_t index_count;
    uint32_t instance_count;
    uint32_t first_index;
    int32_t  base_vertex;
    uint32_t first_instance;
};
static_assert(sizeof(GpuDrawIndexedIndirectArgs) == 20u, "GpuDrawIndexedIndirectArgs size mismatch");

struct GpuDispatchMeshIndirectArgs {
    uint32_t groups_x;
    uint32_t groups_y;
    uint32_t groups_z;
};
static_assert(sizeof(GpuDispatchMeshIndirectArgs) == 12u, "GpuDispatchMeshIndirectArgs size mismatch");

struct MeshSlot {
    uint32_t base_vertex = 0u;
    uint32_t first_index = 0u;
    uint32_t vertex_count = 0u;
    uint32_t index_count = 0u;
    uint32_t first_meshlet = 0u;
    uint32_t meshlet_count = 0u;
    uint32_t lod0_meshlet_count = 0u;
    uint32_t lod_levels = 1u;
    uint32_t alloc_vertex_cap = 0u;
    uint32_t alloc_index_cap = 0u;
    uint32_t alloc_meshlet_cap = 0u;
    uint32_t alloc_mvert_base = 0u;
    uint32_t alloc_mvert_cap = 0u;
    uint32_t alloc_mtri_base = 0u;
    uint32_t alloc_mtri_cap = 0u;
    uint32_t mesh_kind = 0u; // 0 = rigid 32B, 1 = skinned 64B, 2 = extended PBR 48B
    uint32_t skin_slot = 0u;
    float bound_radius = 4.5f;
    bool loaded = false;
    TrRhiMeshMaterial mat = {};
};

inline bool use_foliage_shader(const MeshSlot &mesh) {
    constexpr uint32_t incompatible = TR_RHI_PBR_FLAG_TERRAIN_SPLAT | TR_RHI_PBR_FLAG_WATER | TR_RHI_PBR_FLAG_PLANET_ORBITAL;
    return mesh.mesh_kind == 2u && (mesh.mat.pbr_flags & (TR_RHI_PBR_FLAG_FOLIAGE | incompatible)) == TR_RHI_PBR_FLAG_FOLIAGE;
}

struct BindlessTexEntry {
    nvrhi::TextureHandle texture;
#ifdef _WIN32
    ComPtr<ID3D12Resource> d3d_owned_res;
#endif
    PlacedTexAlloc placed_alloc;
    uint32_t format_id = 0u;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t mip_count = 0u;
    uint64_t vram_bytes = 0u;
    uint64_t last_used_frame = 0u;
    uint32_t generation = 0u;
    bool alive = false;
};

struct MeshCpuCacheEntry {
    std::vector<TrRhiPbrVertex> verts;
    std::vector<uint32_t>       indices;
    size_t                      byte_size = 0u;
};

struct CraterVsmInvalidation {
    float    x = 0.0f;
    float    y = 0.0f;
    float    z = 0.0f;
    float    radius = 0.0f;
    uint32_t frames_left = 2u;
};

struct GrowableMegaBuffer {
    nvrhi::BufferHandle buf;
    uint32_t stride = 0u;
    uint32_t count = 0u;
    uint32_t capacity = 0u;
    bool is_vertex = false;
    bool is_index = false;
    bool is_structured = false;
    const char *debug_name = "MegaBuf";
};

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4324)
#endif
struct SceneState {
    SceneState();
    ~SceneState();
    uint32_t instance_cap = 0u;
    uint32_t vfx_count = 0u;
    uint32_t alpha_blend_verts = 0u;
    uint32_t alpha_add_verts = 0u;
    uint32_t alpha_quad_blend_count = 0u;
    uint32_t alpha_quad_add_count = 0u;
    uint32_t static_alpha_blend_verts = 0u;
    uint32_t static_alpha_add_verts = 0u;
    uint32_t line_verts = 0u;
    uint32_t overlay_verts = 0u;
    std::vector<TrRhiVfxInstance> staged_vfx;
    bool staged_vfx_dirty = false;
    std::vector<TrRhiAlphaVertex> staged_alpha;
    const TrRhiAlphaVertex *staged_alpha_ref = nullptr;
    bool staged_alpha_dirty = false;
    std::vector<TrRhiAlphaQuad> staged_alpha_quads;
    const TrRhiAlphaQuad *staged_alpha_quads_ref = nullptr;
    bool staged_alpha_quads_dirty = false;
    std::vector<TrRhiAlphaVertex> staged_static_alpha;
    bool staged_static_alpha_dirty = false;
    std::vector<TrRhiLineVertex> staged_lines;
    bool staged_lines_dirty = false;
    std::vector<TrRhiOverlayVertex> staged_overlay;
    const TrRhiOverlayVertex *staged_overlay_ref = nullptr;
    bool staged_overlay_dirty = false;
    bool any_skin_active = false;

    // Phase 1: Retained static instances (live in GPU instance_buf[0..static_inst_count))
    std::vector<TrRhiInstance> static_instances_cpu;
    std::vector<uint32_t> static_mesh_offsets;
    std::vector<uint32_t> static_mesh_counts;
    std::vector<uint32_t> merged_mesh_offsets_scratch;
    std::vector<uint32_t> merged_mesh_counts_scratch;
    std::vector<TrRhiInstance> combined_instances_rt_scratch;
    bool static_gpu_dirty = false;
    bool static_tlas_dirty = true;
    bool upload_batch_active = false;
    bool upload_batch_cmd_open = false;
    uint32_t render_w = 1u;
    uint32_t render_h = 1u;
    uint32_t display_w = 1u;
    uint32_t display_h = 1u;
    uint32_t gtao_w = 1u;
    uint32_t gtao_h = 1u;
    uint32_t bloom_w[4] = {};
    uint32_t bloom_h[4] = {};
    uint32_t hiz_w = 1u;
    uint32_t hiz_h = 1u;
    uint32_t hiz_mips = 1u;
    bool hiz_prev_valid = false;
    bool mesh_shader_ready = false;
    bool pmrem_valid = false;
    float pmrem_key[24] = {};

    // Native Weather & Atmosphere State
    TrRhiWeatherConfig weather_cfg = {};

    // Phase 3 Temporal / Motion Vector / Upscaler / HDR State
    TrRhiTemporalConfig temporal_cfg = {};
    TrRhiTemporalStats temporal_stats = {};
    bool has_prev_frame = false;
    bool temporal_reset_pending = true;
    uint32_t taa_history_idx = 0u;
    uint64_t frame_index = 0u;
    float prev_unjittered_vp[16] = {};
    float prev_cam_pos[4] = {};
    float prev_jitter[2] = {};
    float prev_time_sec = 0.0f;
    FlatEntityHistory entity_history;
    std::vector<uint64_t> pending_entity_ids;
    std::vector<float> prev_models_scratch;
    std::vector<float> skin_mats_curr;
    std::vector<float> skin_mats_prev;
    bool skin_slot_seen[TR_RHI_MAX_SKIN_SLOTS] = {};
    uint16_t skin_slot_bone_count[TR_RHI_MAX_SKIN_SLOTS] = {};
    uint64_t skin_slot_dirty_curr[(TR_RHI_MAX_SKIN_SLOTS + 63u) / 64u] = {};
    uint64_t skin_slot_dirty_prev[(TR_RHI_MAX_SKIN_SLOTS + 63u) / 64u] = {};
    uint64_t skin_slot_updated_frame[(TR_RHI_MAX_SKIN_SLOTS + 63u) / 64u] = {};
    bool skin_mats_dirty = false;
    std::unique_ptr<UpscalerState> upscaler;

    // Phase 4 Dual-Scale AAA Lighting State (VSM + Clustered 4096 Lights + Brixel GI + Froxel Volumetrics)
    TrRhiLightingConfig lighting_cfg = {};
    TrRhiLightingStats lighting_stats = {};
    std::vector<GpuMovingSphere> moving_spheres_scratch;
    std::unique_ptr<Phase4State, Phase4Deleter> p4;

    // Phase 5 Hardware DXR 1.1 / Vulkan RayQuery & DirectStorage Async Streaming State
    TrRhiRayTracingConfig rt_cfg = {};
    TrRhiRayTracingStats rt_stats = {};
    TrRhiStreamStats stream_stats = {};
    bool rt_blas_all_dirty = true;
    std::unique_ptr<Phase5RtState, Phase5RtDeleter> p5_rt;
    std::unique_ptr<StreamQueueState, StreamQueueDeleter> stream_q;
    std::unique_ptr<GalaxyState, GalaxyDeleter> galaxy;

    // Dedicated upload command list + Phase 2.2 Pooled Multi-Frame Command Lists & DX12 Async Compute / Copy Queues
    static constexpr uint32_t kFramesInFlight = 3u;
    nvrhi::CommandListHandle upload_cmd;
    nvrhi::CommandListHandle frame_cmd_s1;
    nvrhi::CommandListHandle frame_cmd_s2;
    nvrhi::CommandListHandle frame_cmd_s3;
    nvrhi::CommandListHandle async_compute_cmd;
    nvrhi::CommandListHandle async_copy_cmd;
    bool async_compute_ready = false;
    bool async_copy_ready = false;
    uint64_t pending_copy_fence_id = 0ull;
    uint32_t frame_ring_idx = 0u;

    // Samplers
    nvrhi::SamplerHandle lin_sampler;
    nvrhi::SamplerHandle shadow_sampler;
    nvrhi::SamplerHandle albedo_sampler;
    nvrhi::SamplerHandle pbr_sampler;
    nvrhi::SamplerHandle pbr_clamp_sampler;
    nvrhi::SamplerHandle point_clamp_sampler;

    // Legacy Phase 1 Texture Arrays (hardware BC3_UNORM_SRGB / BC3_UNORM)
    nvrhi::TextureHandle albedo_array;
    nvrhi::TextureHandle normal_array;
    nvrhi::TextureHandle pbr_albedo_array;
    nvrhi::TextureHandle pbr_normal_array;
    nvrhi::TextureHandle pbr_aux_array;

    // Phase 2 SM 6.6 Unbounded Bindless Texture Heap (register(t0, space1))
    nvrhi::BindingLayoutHandle bl_bindless;
    nvrhi::DescriptorTableHandle bindless_table;
    uint64_t bindless_stream_write_frame = 0u;
    uint32_t bindless_capacity = 0u;
    std::vector<BindlessTexEntry> bindless_entries;
    std::vector<uint32_t> bindless_free_list;
    std::unordered_map<uint64_t, std::vector<TrRhiAssetOverride>> asset_overrides;

    // Phase 2 Unified Growable Mega-Buffers + meshoptimizer Meshlets
    GrowableMegaBuffer mega_vb_rigid;
    GrowableMegaBuffer mega_vb_skinned;
    GrowableMegaBuffer mega_vb_pbr;
    GrowableMegaBuffer mega_ib;
    GrowableMegaBuffer mega_meshlets;
    GrowableMegaBuffer mega_meshlet_verts;
    GrowableMegaBuffer mega_meshlet_tris;
    uint32_t mesh_slots_used = 0u;
    bool meshlet_bs_dirty = true;

    // Render Targets & Intermediate Compute Textures
    nvrhi::TextureHandle shadow_tex;
    nvrhi::FramebufferHandle shadow_fbs[TR_RHI_CSM_CASCADES];

    nvrhi::TextureHandle env_pmrem;
    nvrhi::TextureHandle hdr_tex;
    nvrhi::TextureHandle motion_tex;
    nvrhi::TextureHandle reactive_tex;
    nvrhi::TextureHandle gbuf_nrm_tex; // Phase 5: RGBA16F (oct_normal.xy, roughness, metallic)
    nvrhi::TextureHandle vbuf_tex;     // Phase 5.2: RG32_UINT 64-bit Visibility Buffer (x=mid|inst<<14, y=(ml+1)<<7|prim)
    nvrhi::TextureHandle linear_depth_tex;
    nvrhi::TextureHandle depth_tex;
    nvrhi::FramebufferHandle hdr_fb;
    nvrhi::FramebufferHandle vbuf_fb;

    // Phase 3 Display-Resolution Upscaled HDR + Ping-Pong TAAU History
    nvrhi::TextureHandle upscaled_hdr_tex;
    nvrhi::TextureHandle taa_history_tex[2];

    // Phase 2 Conservative MAX-Depth Hi-Z Pyramid (R32_FLOAT)
    nvrhi::TextureHandle hiz_tex;
    nvrhi::BufferHandle hiz_cbs[kMaxHizMips];

    nvrhi::TextureHandle gtao_raw_tex;
    nvrhi::TextureHandle gtao_blur_tex;

    nvrhi::TextureHandle bloom_down_tex[4];
    nvrhi::TextureHandle bloom_up_tex[3];

    nvrhi::TextureHandle ldr_tex;
    nvrhi::FramebufferHandle ldr_fb;
    nvrhi::StagingTextureHandle ldr_staging;

    // Buffers
    nvrhi::BufferHandle scene_cb;
    nvrhi::BufferHandle upscale_cb;
    nvrhi::BufferHandle cull_cb;
    nvrhi::BufferHandle cull_cb_pass2;
    nvrhi::BufferHandle shadow_pass_cbs[TR_RHI_CSM_CASCADES];
    nvrhi::BufferHandle pmrem_cbs[TR_RHI_PMREM_MIPS];
    nvrhi::BufferHandle bloom_cbs[7];

    nvrhi::BufferHandle instance_buf;
    nvrhi::BufferHandle visible_idx_buf;
    nvrhi::BufferHandle visible_idx_pass2_buf;
    nvrhi::BufferHandle occluded_idx_buf;
    nvrhi::BufferHandle occluded_count_buf;
    nvrhi::BufferHandle cull_mesh_meta_buf;
    nvrhi::BufferHandle indirect_buf;
    nvrhi::BufferHandle indirect_pass2_buf;
    nvrhi::BufferHandle meshlet_indirect_buf;
    nvrhi::BufferHandle meshlet_indirect_pass2_buf;
    nvrhi::BufferHandle lights_buf;
    nvrhi::BufferHandle skin_mats_buf;
    nvrhi::BufferHandle prev_skin_mats_buf;
    nvrhi::BufferHandle prev_instance_buf;
    nvrhi::BufferHandle vfx_buf;
    nvrhi::BufferHandle alpha_verts_buf;
    nvrhi::BufferHandle alpha_quads_buf;
    nvrhi::BufferHandle static_alpha_verts_buf;
    nvrhi::BufferHandle line_verts_buf;
    nvrhi::BufferHandle overlay_verts_buf;
    nvrhi::BufferHandle ui_prims_buf;
    nvrhi::BufferHandle host_ui_prims_buf;
    nvrhi::BufferHandle draw_meta_buf;
    nvrhi::BufferHandle auto_exp_hist_buf;
    nvrhi::BufferHandle auto_exp_buf;

    // CPU scratch arrays (zero per-frame heap allocations!)
    std::vector<GpuDrawMeta> draw_meta_scratch;
    uint32_t terrain_layers[64] = {};
    std::vector<GpuCullMeshMeta> cull_meta_scratch;
    std::vector<GpuDrawIndexedIndirectArgs> indirect_scratch;
    std::vector<GpuDispatchMeshIndirectArgs> meshlet_indirect_scratch;
    std::vector<MeshSlot> meshes;

    // Input Layouts
    nvrhi::InputLayoutHandle il_rigid;
    nvrhi::InputLayoutHandle il_skinned;
    nvrhi::InputLayoutHandle il_pbr_ext;

    // Shaders
    nvrhi::ShaderHandle cs_cull;
    nvrhi::ShaderHandle cs_cull_pass2;
    nvrhi::ShaderHandle cs_hiz_mip0;
    nvrhi::ShaderHandle cs_hiz_down;
    nvrhi::ShaderHandle cs_pmrem;
    nvrhi::ShaderHandle vs_shadow;
    nvrhi::ShaderHandle vs_shadow_skinned;
    nvrhi::ShaderHandle vs_shadow_pbr;
    nvrhi::ShaderHandle vs_sky;
    nvrhi::ShaderHandle fs_sky;
    nvrhi::ShaderHandle vs_pbr;
    nvrhi::ShaderHandle vs_pbr_skinned;
    nvrhi::ShaderHandle fs_pbr;
    nvrhi::ShaderHandle vs_pbr_ext;
    nvrhi::ShaderHandle fs_pbr_ext;
    nvrhi::ShaderHandle fs_pbr_foliage;
    nvrhi::ShaderHandle as_meshlet;
    nvrhi::ShaderHandle ms_pbr_meshlet;
    nvrhi::ShaderHandle ms_pbr_ext_meshlet;
    nvrhi::ShaderHandle vs_vfx;
    nvrhi::ShaderHandle fs_vfx;
    nvrhi::ShaderHandle vs_alpha;
    nvrhi::ShaderHandle fs_alpha;
    nvrhi::ShaderHandle vs_alpha_inst;
    nvrhi::ShaderHandle fs_alpha_inst;
    nvrhi::ShaderHandle vs_line;
    nvrhi::ShaderHandle fs_line;
    nvrhi::ShaderHandle cs_gtao;
    nvrhi::ShaderHandle cs_gtao_blur;
    nvrhi::ShaderHandle cs_bloom;
    nvrhi::ShaderHandle cs_linear_depth;
    nvrhi::ShaderHandle cs_taau;
    nvrhi::ShaderHandle cs_rcas;
    nvrhi::ShaderHandle cs_luma_hist;
    nvrhi::ShaderHandle cs_luma_adapt;
    nvrhi::ShaderHandle vs_post;
    nvrhi::ShaderHandle fs_post;
    nvrhi::ShaderHandle vs_overlay;
    nvrhi::ShaderHandle fs_overlay;
    nvrhi::ShaderHandle vs_ui_vector;
    nvrhi::ShaderHandle fs_ui_vector;

    // Binding Layouts
    nvrhi::BindingLayoutHandle bl_cull;
    nvrhi::BindingLayoutHandle bl_cull_pass2;
    nvrhi::BindingLayoutHandle bl_hiz;
    nvrhi::BindingLayoutHandle bl_pmrem;
    nvrhi::BindingLayoutHandle bl_shadow;
    nvrhi::BindingLayoutHandle bl_scene;
    nvrhi::BindingLayoutHandle bl_meshlet_geom;
    nvrhi::BindingLayoutHandle bl_vfx;
    nvrhi::BindingLayoutHandle bl_alpha;
    nvrhi::BindingLayoutHandle bl_alpha_inst;
    nvrhi::BindingLayoutHandle bl_gtao;
    nvrhi::BindingLayoutHandle bl_gtao_blur;
    nvrhi::BindingLayoutHandle bl_bloom;
    nvrhi::BindingLayoutHandle bl_linear_depth;
    nvrhi::BindingLayoutHandle bl_taau;
    nvrhi::BindingLayoutHandle bl_rcas;
    nvrhi::BindingLayoutHandle bl_luma_hist;
    nvrhi::BindingLayoutHandle bl_luma_adapt;
    nvrhi::BindingLayoutHandle bl_post;
    nvrhi::BindingLayoutHandle bl_overlay;
    nvrhi::BindingLayoutHandle bl_ui_vector;

    // Binding Sets
    nvrhi::BindingSetHandle bs_cull;
    nvrhi::BindingSetHandle bs_cull_pass2;
    nvrhi::BindingSetHandle bs_hiz[kMaxHizMips];
    nvrhi::BindingSetHandle bs_pmrem[TR_RHI_PMREM_MIPS];
    nvrhi::BindingSetHandle bs_shadow[TR_RHI_CSM_CASCADES];
    nvrhi::BindingSetHandle bs_scene;
    nvrhi::BindingSetHandle bs_scene_pass2;
    nvrhi::BindingSetHandle bs_flora_draw;
    nvrhi::TextureHandle    water_refract_hdr_tex;
    nvrhi::TextureHandle    water_refract_depth_tex;
    TrRhiPhase23Config      phase23_cfg = { 1u, 1u, 1u, 1u, { 0u, 0u, 0u, 0u } };
    TrRhiPhase23Stats       phase23_stats = {};
    uint32_t                bindless_stream_commit_seq = 0u;
    std::unique_ptr<TerrainVtState, TerrainVtDeleter> terrain_vt;
    std::unique_ptr<GpuFloraState, GpuFloraDeleter>   gpu_flora;
    nvrhi::BindingSetHandle bs_meshlet_geom;
    nvrhi::BindingSetHandle bs_vfx;
    nvrhi::BindingSetHandle bs_alpha;
    nvrhi::BindingSetHandle bs_static_alpha;
    nvrhi::BindingSetHandle bs_alpha_inst;
    nvrhi::BindingSetHandle bs_gtao;
    nvrhi::BindingSetHandle bs_gtao_async;
    nvrhi::BindingSetHandle bs_gtao_blur;
    nvrhi::BindingSetHandle bs_bloom[7];
    nvrhi::BindingSetHandle bs_bloom_upscaled[7];
    nvrhi::BindingSetHandle bs_linear_depth;
    nvrhi::BindingSetHandle bs_taau[2];
    nvrhi::BindingSetHandle bs_rcas[2];
    nvrhi::BindingSetHandle bs_luma_hist;
    nvrhi::BindingSetHandle bs_luma_hist_upscaled;
    nvrhi::BindingSetHandle bs_luma_adapt;
    nvrhi::BindingSetHandle bs_post;
    nvrhi::BindingSetHandle bs_post_upscaled;
    nvrhi::BindingSetHandle bs_overlay;
    nvrhi::BindingSetHandle bs_ui_vector;
    nvrhi::BindingSetHandle bs_host_ui_vector;

    // Pipelines
    nvrhi::ComputePipelineHandle pso_cull;
    nvrhi::ComputePipelineHandle pso_cull_pass2;
    nvrhi::ComputePipelineHandle pso_hiz_mip0;
    nvrhi::ComputePipelineHandle pso_hiz_down;
    nvrhi::ComputePipelineHandle pso_pmrem;
    nvrhi::ComputePipelineHandle pso_gtao;
    nvrhi::ComputePipelineHandle pso_gtao_blur;
    nvrhi::ComputePipelineHandle pso_bloom;
    nvrhi::ComputePipelineHandle pso_linear_depth;
    nvrhi::ComputePipelineHandle pso_taau;
    nvrhi::ComputePipelineHandle pso_rcas;
    nvrhi::ComputePipelineHandle pso_luma_hist;
    nvrhi::ComputePipelineHandle pso_luma_adapt;

    nvrhi::GraphicsPipelineHandle pso_shadow;
    nvrhi::GraphicsPipelineHandle pso_shadow_skinned;
    nvrhi::GraphicsPipelineHandle pso_shadow_pbr;
    nvrhi::GraphicsPipelineHandle pso_sky;
    nvrhi::GraphicsPipelineHandle pso_pbr;
    nvrhi::GraphicsPipelineHandle pso_pbr_skinned;
    nvrhi::GraphicsPipelineHandle pso_pbr_ext;
    nvrhi::GraphicsPipelineHandle pso_pbr_foliage;
    nvrhi::MeshletPipelineHandle pso_meshlet_pbr_foliage;
    nvrhi::MeshletPipelineHandle pso_meshlet_pbr;
    nvrhi::MeshletPipelineHandle pso_meshlet_pbr_ext;
    nvrhi::MeshletPipelineHandle pso_meshlet_pbr_earlyz;
    nvrhi::MeshletPipelineHandle pso_meshlet_pbr_ext_earlyz;
    nvrhi::GraphicsPipelineHandle pso_vfx;
    nvrhi::GraphicsPipelineHandle pso_alpha_blend;
    nvrhi::GraphicsPipelineHandle pso_alpha_add;
    nvrhi::GraphicsPipelineHandle pso_alpha_inst_blend;
    nvrhi::GraphicsPipelineHandle pso_alpha_inst_add;
    nvrhi::GraphicsPipelineHandle pso_lines;
    nvrhi::GraphicsPipelineHandle pso_post_ldr;
    nvrhi::GraphicsPipelineHandle pso_post_surface;
    nvrhi::GraphicsPipelineHandle pso_overlay_ldr;
    nvrhi::GraphicsPipelineHandle pso_overlay_surface;
    nvrhi::GraphicsPipelineHandle pso_ui_vector_ldr;
    nvrhi::GraphicsPipelineHandle pso_ui_vector_surface;

    // Phase 4 Next-Gen Visuals configuration & telemetry (DLSS RR/FG, RT Water, Foliage Stamps, Multi-Fluid, Overrides)
    TrRhiNextGenConfig nextgen_cfg = { 1u, TR_RHI_FG_OFF, 1u, TR_RHI_MAX_SMOKE_DOMAINS, 2u, 1u, { 0u, 0u } };
    TrRhiNextGenStats  nextgen_stats = {};
    uint32_t asset_overrides_applied = 0u;

    // GPU-driven 512x512 RGBA16F Reactive Biome Foliage & Battlefield Stamp Map
    static constexpr uint32_t kFoliageStampRes = 512u;
    nvrhi::TextureHandle foliage_stamp_tex[2];
    nvrhi::BufferHandle  foliage_stamp_buf;
    nvrhi::ShaderHandle  cs_foliage_stamps;
    nvrhi::BindingLayoutHandle bl_foliage_stamps;
    nvrhi::BindingSetHandle    bs_foliage_stamps[2];
    nvrhi::ComputePipelineHandle pso_foliage_stamps;
    uint32_t foliage_stamp_idx = 0u;
    float    foliage_world_min_x = -2048.0f;
    float    foliage_world_min_z = -2048.0f;
    float    foliage_world_span  = 4096.0f;
    float    foliage_dt_sec      = 0.0167f;
    bool     foliage_stamps_reset = true;
    bool     foliage_stamps_dirty = false;
    std::vector<TrRhiFoliageStamp> staged_foliage_stamps;

    // Non-blocking 3-frame GPU pass timestamp profiler ring
    PassTimerRingSlot pass_timer_ring[kPassTimerRingSlots];
    uint32_t pass_timer_write_idx = 0u;
    bool pass_timers_ready = false;
    TrRhiPassTimings pass_timings = {};

    // Phase 5 Core Engine State: Config, Stats, Retained Delta Entities, Parallel Worker, V-Buffer, GPU VFX & Meshlet Cache
    TrRhiPhase5Config phase5_cfg = { 1u, 1u, 1u, 1u, TR_RHI_DEFAULT_GPU_PARTICLES, 1536u, { 0u, 0u } };
    TrRhiPhase5Stats  phase5_stats = {};
    Phase5CpuWorker   phase5_worker;

    // 5.1 Retained Dynamic Entities (delta-updated in C++, merged with transient per-frame instances)
    std::vector<RetainedDynamicEntity> retained_entities;
    std::unordered_map<uint64_t, size_t> retained_entity_index;
    bool retained_entities_dirty = false;
    uint32_t retained_delta_updates_acc = 0u;
    std::vector<TrRhiInstance> merged_dyn_instances_scratch;
    std::vector<uint64_t>      merged_dyn_eids_scratch;
    std::vector<uint32_t>      merged_dyn_offsets_scratch;
    std::vector<uint32_t>      merged_dyn_counts_scratch;

    // 5.2 64-bit Visibility Buffer + Compute Deferred Shading Pipelines & Bindings
    nvrhi::ShaderHandle          ms_vbuf_rigid;
    nvrhi::ShaderHandle          ms_vbuf_pbr_ext;
    nvrhi::ShaderHandle          ps_vbuf_opaque;
    nvrhi::ShaderHandle          ps_vbuf_alpha;
    nvrhi::ShaderHandle          cs_vbuf_shade;
    nvrhi::MeshletPipelineHandle pso_vbuf_rigid;
    nvrhi::MeshletPipelineHandle pso_vbuf_rigid_alpha;
    nvrhi::MeshletPipelineHandle pso_vbuf_pbr_ext;
    nvrhi::MeshletPipelineHandle pso_vbuf_pbr_ext_alpha;
    nvrhi::BindingLayoutHandle   bl_vbuf_shade;
    nvrhi::BindingSetHandle      bs_vbuf_shade;
    nvrhi::ComputePipelineHandle pso_vbuf_shade;
    nvrhi::ShaderHandle          cs_vbuf_classify, cs_vbuf_shade_terrain, cs_vbuf_shade_tiled;
    nvrhi::ComputePipelineHandle pso_vbuf_classify, pso_vbuf_shade_terrain, pso_vbuf_shade_tiled;
    nvrhi::BufferHandle          vbuf_terrain_tiles_buf, vbuf_generic_tiles_buf, vbuf_indirect_args;
    nvrhi::BindingLayoutHandle   bl_vbuf_classify, bl_vbuf_tiles;
    nvrhi::BindingSetHandle      bs_vbuf_classify, bs_vbuf_terrain_tiles, bs_vbuf_generic_tiles;
    bool vbuf_shade_bs_dirty = true;

    // 5.3 GPU Compute Particle / Ribbon VFX Simulator
    std::unique_ptr<GpuVfxState, GpuVfxDeleter> gpu_vfx;

    // 5.4 Persistent Binary Meshlet Disk Cache & Bindless LRU Telemetry
    std::string meshlet_cache_dir;
    std::atomic<uint32_t> meshlet_cache_hits{ 0u };
    std::atomic<uint32_t> meshlet_cache_misses{ 0u };
    std::shared_ptr<std::atomic<uint32_t>> meshlet_cache_writes = std::make_shared<std::atomic<uint32_t>>(0u);
    uint32_t bindless_evictions_total = 0u;

    // Phase 6: Cluster LOD DAG, ReSTIR DI/GI, 3D Volumetric Clouds + Planetary Rings, HDR10/scRGB & Path Tracing
    TrRhiPhase6Config phase6_cfg = {
        1u, 1u, 1u, 1u, 0u, 4u, 0u, 1u,
        1.25f, 0.0f, -1.0f, 180.0f, 340.0f, 1.0f, 0.68f, -1.0f, 0.34f, 0.0f, 60.0f, 0.0f,
        TR_RHI_TONEMAP_AGX, 1u, { 0u, 0u }
    };
    TrRhiPhase6Stats phase6_stats = {};
    uint32_t lod_dag_meshes = 0u;
    uint32_t lod_dag_total_clusters = 0u;
    nvrhi::BufferHandle     lod_stats_buf;
    nvrhi::BufferHandle     lod_stats_staging[2];
    nvrhi::EventQueryHandle lod_stats_event[2];
    bool                    lod_stats_in_flight[2] = { false, false };
    uint32_t                lod_stats_write_idx = 0u;
    int32_t                 lod_stats_pending_slot = -1;
    std::unique_ptr<Phase6CloudsState, Phase6CloudsDeleter> p6_clouds;

    // Phase 7: Plane-Clipped Mesh Fracture CPU Cache, 1024x1024 GPU Crater Map & 1,024-Slot Battle-Scar Decal Ring
    TrRhiPhase7Config phase7_cfg = { 1u, 1u, 1u, 1.0f, 1.0f, { 0u, 0u, 0u } };
    TrRhiPhase7Stats  phase7_stats = {};

    // Phase 9: Native 2D Analytic SDF Vector UI Primitive Overlay Pass
    TrRhiPhase9Config phase9_cfg = { 1u, 0.0f, 1.0f, { 0u, 0u, 0u, 0u, 0u } };
    TrRhiPhase9Stats  phase9_stats = {};
    std::vector<TrRhiUiPrim> staged_ui_prims;
    uint32_t ui_prim_count = 0u;
    uint32_t ui_glyph_prim_count = 0u;
    bool     staged_ui_prims_dirty = false;
    // Phase 15: Host-owned analytic vector overlay & scale telemetry
    std::vector<TrRhiUiPrim> staged_host_ui_prims;
    uint32_t host_ui_prim_count = 0u;
    bool     staged_host_ui_prims_dirty = false;
    TrRhiPhase15Stats phase15_stats = {};
    std::unordered_map<uint32_t, MeshCpuCacheEntry> mesh_cpu_cache;
    size_t mesh_cpu_cache_bytes = 0u;

    nvrhi::TextureHandle         terrain_crater_tex[2]; // 1024x1024 RGBA16F ping-pong (R=dH, GB=dNormal.xz, A=scorch)
    nvrhi::BufferHandle          terrain_crater_buf;    // 64 x TrRhiTerrainCrater staging batch
    nvrhi::ShaderHandle          cs_crater_stamp;
    nvrhi::BindingLayoutHandle   bl_crater_stamp;
    nvrhi::BindingSetHandle      bs_crater_stamp;
    nvrhi::ComputePipelineHandle pso_crater_stamp;
    float    crater_world_min_x = -2048.0f;
    float    crater_world_min_z = -2048.0f;
    float    crater_world_span  = 4096.0f;
    bool     crater_map_configured = false;
    bool     crater_map_reset = true;
    std::vector<TrRhiTerrainCrater> pending_craters;
    std::vector<CraterVsmInvalidation> crater_vsm_invalidations;

    nvrhi::BufferHandle          battle_scar_buf;       // 1,024 x TrRhiBattleScar StructuredBuffer (register t24)
    std::vector<TrRhiBattleScar> battle_scars_ring;
    uint32_t battle_scar_write_cursor = 0u;
    bool     battle_scars_dirty = false;

    // Phase 11: GPU Hyper-Throughput (ExecuteIndirect MDI, Static/Dynamic VSM Split,
    //           Checkerboard Half-Res RT, Async GTAO, Tier-2 VRS & Dynamic Resolution Scaling)
    TrRhiPhase11Config phase11_cfg = { 1u, 1u, 1u, 1u, 1u, 0u, 0.70f, 110.0f };
    TrRhiPhase11Stats  phase11_stats = {};

    // 11.2 GPU-Driven ExecuteIndirect Multi-Draw-Indirect (MDI) Meshlet Packing Buffers
    // Four V-Buffer buckets; forward also has a dedicated foliage cutout bucket.
    static constexpr uint32_t kMdiMaxBuckets = 5u;
    static constexpr uint32_t kMdiSlotStride = TR_RHI_MAX_MESHES;
    nvrhi::BufferHandle          mdi_bucket_entries_buf;   // TR_RHI_MAX_MESHES x { uint mesh_id, uint bucket_idx } (Forward / Pass 2)
    nvrhi::BufferHandle          mdi_vbuf_entries_buf;     // Phase 14.2: Dedicated V-Buffer MDI entries buffer (zero cache thrash!)
    nvrhi::BufferHandle          mdi_meshlet_args_buf;     // (kMdiMaxBuckets * TR_RHI_MAX_MESHES) x 16B GpuMdiMeshletCmd
    nvrhi::BufferHandle          mdi_meshlet_counts_buf;   // kMdiMaxBuckets x uint32 (ExecuteIndirect count buffer)
    nvrhi::BufferHandle          mdi_pass2_args_buf;       // Separate args buffer for Hi-Z Pass 2
    nvrhi::BufferHandle          mdi_pass2_counts_buf;     // Separate counts buffer for Hi-Z Pass 2
    nvrhi::ShaderHandle          cs_mdi_pack_meshlet;
    nvrhi::BindingLayoutHandle   bl_mdi_pack;
    nvrhi::BindingSetHandle      bs_mdi_pack_vbuf;
    nvrhi::BindingSetHandle      bs_mdi_pack_pass1;
    nvrhi::BindingSetHandle      bs_mdi_pack_pass2;
    nvrhi::ComputePipelineHandle pso_mdi_pack_meshlet;
    std::vector<uint32_t>        mdi_entries_scratch;      // pairs of (mesh_id, bucket_idx)

    // 11.4 Tier-2 Hardware Variable Rate Shading (VRS) Screen-Space Shading Rate Image
    nvrhi::TextureHandle         vrs_rate_tex;             // ceil(render_w/tile) x ceil(render_h/tile) R8_UINT
    nvrhi::FramebufferHandle     hdr_fb_vrs;               // hdr_fb with ShadingRateAttachment bound
    nvrhi::ShaderHandle          cs_vrs_rate;
    nvrhi::BindingLayoutHandle   bl_vrs_rate;
    nvrhi::BindingSetHandle      bs_vrs_rate;
    nvrhi::ComputePipelineHandle pso_vrs_rate;
    uint32_t                     vrs_img_w = 0u;
    uint32_t                     vrs_img_h = 0u;

    // 11.4 Smooth Closed-Loop Dynamic Resolution Scaling (DRS) Controller
    float    drs_scale_curr = 1.0f;
    float    drs_gpu_ema_ms = 0.0f;
    uint32_t drs_cooldown_frames = 0u;
    uint32_t drs_base_render_w = 0u;
    uint32_t drs_base_render_h = 0u;

    // Phase 12.2 GPU Compute Matrix-Palette Skinning (`cs_skin_pose`)
    std::unique_ptr<GpuSkinState, GpuSkinDeleter> gpu_skin;
    TrRhiPhase12Config phase12_cfg = { 1u, { 0u, 0u, 0u, 0u, 0u, 0u, 0u } };
    TrRhiPhase12Stats  phase12_stats = {};

    // Phase 14: Free-Running Presentation, GPU Pose Interpolation, GPU Indirect Reset,
    //           GPU TLAS Build/Refit, GPU Bolt Point Lights & Sub-0.6ms CPU Encode Caching
    TrRhiPhase14Config phase14_cfg = {
        1u, 1u, 1u, 1u, 1u, TR_RHI_MAX_GPU_BOLT_LIGHTS, 32u, 0u
    };
    TrRhiPhase14Stats  phase14_stats = {};

    // 14.1 GPU Pose Snapshot Buffers & Compute Shaders
    nvrhi::BufferHandle          pose_prev_buf;
    nvrhi::BufferHandle          pose_curr_buf;
    nvrhi::ShaderHandle          cs_interp_instances;
    nvrhi::ShaderHandle          cs_reset_indirect;
    nvrhi::BindingLayoutHandle   bl_interp_instances;
    nvrhi::BindingSetHandle      bs_interp_instances;
    nvrhi::ComputePipelineHandle pso_interp_instances;
    nvrhi::BindingLayoutHandle   bl_reset_indirect;
    nvrhi::BindingSetHandle      bs_reset_indirect;
    nvrhi::ComputePipelineHandle pso_reset_indirect;

    // 14.1 Staged Pose Snapshots & Cached Scene State for Free-Running Frames
    bool     pose_snap_active = false;
    bool     pose_snap_dirty = false;
    bool     pose_snap_reset_prev = true;
    size_t   pose_snap_count = 0u;
    float    pose_snap_sim_dt = 0.033333f;
    float    pose_snap_prev_alpha = 0.0f;
    std::vector<TrRhiPoseSample> pose_prev_cpu;
    std::vector<TrRhiPoseSample> pose_curr_cpu;
    std::vector<uint32_t>        pose_mesh_offsets;
    std::vector<uint32_t>        pose_mesh_counts;

    bool                         free_frame_ready = false;
    TrRhiSceneParams             cached_params = {};
    float                        cached_frustum_planes[24] = {};
    bool                         cached_has_frustum = false;
    std::vector<TrRhiPointLight> cached_lights;
    std::vector<uint32_t>        cached_mesh_offsets;
    std::vector<uint32_t>        cached_mesh_counts;
    size_t                       cached_n_dyn = 0u;
    bool                         cached_dyn_uses_poses = false;

    // 14.2 Sub-0.6ms CPU Encode Dirty-Epoch Caches
    uint64_t       mesh_meta_epoch = 1ull;
    uint64_t       cached_meta_epoch = 0ull;
    uint64_t       cached_meta_offsets_hash = 0ull;
    size_t         cached_meta_upload_slots = 0u;
    uint64_t       cached_mdi_epoch = 0ull;
    uint64_t       cached_mdi_hash = 0ull;
    uint32_t       cached_mdi_mode = 0u; // 0=none, 2=fwd, 3=pass2
    uint32_t       cached_mdi_entry_count = 0u;
    uint32_t       cached_mdi_bucket_counts[kMdiMaxBuckets] = {};
    uint64_t       cached_vbuf_mdi_epoch = 0ull;
    uint64_t       cached_vbuf_mdi_hash = 0ull;
    uint32_t       cached_vbuf_mdi_entry_count = 0u;
    uint32_t       cached_vbuf_mdi_bucket_caps[kMdiMaxBuckets] = {};
    std::vector<uint32_t> cached_alpha_blend_meshes;
    std::vector<uint32_t> cached_alpha_add_meshes;
    bool           cached_alpha_lists_valid = false;
    std::vector<uint32_t> cached_fwd_opaque_meshes;
    bool           cached_fwd_opaque_valid = false;
    bool           cached_merged_valid = false;
    size_t         cached_merged_n_meshes = 0u;
    uint32_t       cached_upscale_key[8] = {};
    bool           cached_upscale_cb_valid = false;
    GpuLightingParams cached_lp = {};
    bool           cached_lp_valid = false;
    GpuCullUniforms cached_cull_cb = {};
    bool           cached_cull_cb_valid = false;
    GpuBloomParams cached_bloom0 = {};
    GpuBloomParams cached_bloom5 = {};
    bool           bloom_cbs_cached = false;

    // Phase 16: Anti-Hitch DX12 Core (Placed Texture Heaps, <=1ms Deferred Graveyard, rdtsc Hitch Profiler)
    //           & Persistent GPU Entity State SSBO (Zero-CPU HUD, Ground AO Plates & Strategic Icon Cutoff)
    TrRhiPhase16Config phase16_cfg = {
        1u, 1000u, 1u, 0u, 16.0f, 1u, 1u, 0.85f, 0.0f, 18.0f, { 0u, 0u }
    };
    TrRhiPhase16Stats  phase16_stats = {};
    PlacedTextureHeapPool placed_tex_pool;
    DeferredReleaseQueue deferred_release;
    HitchTracker         hitch;

    nvrhi::BufferHandle          entity_hud_buf;
    nvrhi::ShaderHandle          vs_entity_ao;
    nvrhi::ShaderHandle          fs_entity_ao;
    nvrhi::ShaderHandle          vs_entity_hud;
    nvrhi::ShaderHandle          fs_entity_hud;
    nvrhi::BindingLayoutHandle   bl_entity_overlay;
    nvrhi::BindingSetHandle      bs_entity_overlay;
    nvrhi::GraphicsPipelineHandle pso_entity_ao;
    nvrhi::GraphicsPipelineHandle pso_entity_hud_ldr;
    nvrhi::GraphicsPipelineHandle pso_entity_hud_surface;

    std::vector<TrRhiEntityHudState>        entity_hud_cpu;
    std::unordered_map<uint32_t, uint32_t>  entity_hud_id_to_slot;
    std::vector<uint32_t>                   entity_hud_free_slots;
    DirtySpanUpdateList                     entity_hud_ul;
    std::vector<std::pair<uint32_t, uint32_t>> entity_hud_spans_scratch;
    uint32_t entity_hud_high_water = 0u;
    uint32_t entity_hud_active_count = 0u;
    uint32_t entity_hud_ao_count = 0u;
    float    entity_hud_safe_tl_x = 0.0f;
    float    entity_hud_safe_tl_y = 0.0f;
    float    entity_hud_safe_br_x = 1e9f;
    float    entity_hud_safe_br_y = 1e9f;
    float    entity_hud_cur_time_sec = 0.0f;

    // Phase 17: Real Native Frame Generation (DLSS-G / MFG, FSR 3.1/4 FI, XeSS-FG / XeLL)
    //           & HUD-Less Color + Isolated Transparent UI Overlay Split
    TrRhiPhase17Config phase17_cfg = {
        TR_RHI_FG_OFF, 0u, 1u, 1u, 1u, 1u, { 0u, 0u }
    };
    TrRhiPhase17Stats phase17_stats = {};
    nvrhi::TextureHandle          fg_hudless_tex;
    nvrhi::TextureHandle          fg_ui_tex;
    nvrhi::FramebufferHandle      fg_ui_fb;
    nvrhi::ShaderHandle           vs_ui_composite;
    nvrhi::ShaderHandle           fs_ui_composite;
    nvrhi::BindingLayoutHandle    bl_ui_composite;
    nvrhi::BindingSetHandle       bs_ui_composite;
    nvrhi::GraphicsPipelineHandle pso_ui_composite_surface;
    uint32_t                      fg_tex_w = 0u;
    uint32_t                      fg_tex_h = 0u;
    nvrhi::Format                 fg_tex_fmt = nvrhi::Format::UNKNOWN;

    // Phase 20: GPU Compute Mipmap + BC7 Auto-Transcoder & Async Readback Ring
    TrRhiPhase20Config phase20_cfg = { 1u, 128u, 1u, 1u, { 0u, 0u, 0u, 0u } };
    TrRhiPhase20Stats  phase20_stats = {};
    std::unique_ptr<Bc7EncoderState, Bc7EncoderDeleter> bc7_enc;

    // Phase 21: GPU Compute Two-Bone IK, GPU SDF Surface Nets Organic Generator & Triplanar Relief
    TrRhiPhase21Config phase21_cfg = { 1u, 1u, 1u, 1u, { 0u, 0u, 0u, 0u } };
    TrRhiPhase21Stats  phase21_stats = {};
    std::unique_ptr<SdfGenState, SdfGenDeleter> sdf_gen;
};
#ifdef _MSC_VER
#pragma warning(pop)
#endif

struct D3D12PsoCacheState;
struct D3D12PsoCacheDeleter {
    void operator()(D3D12PsoCacheState *p) const;
};

// Covers both backends, including partially constructed contexts on initialization failure.
struct MeshletWriterLease {
    MeshletWriterLease();
    ~MeshletWriterLease();
    MeshletWriterLease(const MeshletWriterLease &) = delete;
    MeshletWriterLease &operator=(const MeshletWriterLease &) = delete;
};

struct RhiContext {
    MeshletWriterLease meshlet_writer_lease;
    uint32_t width = 320u;
    uint32_t height = 180u;
    bool validation_enabled = false;

    RhiMessageCallback message_cb;

#ifdef _WIN32
    ComPtr<IDXGIFactory6> dxgi_factory;
    ComPtr<IDXGIAdapter4> adapter;
    ComPtr<ID3D12Device> d3d_device;
    ComPtr<ID3D12CommandQueue> graphics_queue;
    ComPtr<ID3D12CommandQueue> compute_queue;
    ComPtr<ID3D12CommandQueue> copy_queue;
#endif

    nvrhi::DeviceHandle raw_device;
    nvrhi::DeviceHandle device;
    nvrhi::CommandListHandle cmd_list;

    // Phase 0 smoke pipeline
    nvrhi::ShaderHandle vs_smoke;
    nvrhi::ShaderHandle ps_smoke;
    nvrhi::ShaderHandle cs_smoke;
    nvrhi::BindingLayoutHandle gfx_layout;
    nvrhi::BindingLayoutHandle cs_layout;
    nvrhi::BufferHandle params_cb;
    nvrhi::BufferHandle compute_out_buf;
    nvrhi::BindingSetHandle gfx_binding_set;
    nvrhi::BindingSetHandle cs_binding_set;
    nvrhi::ComputePipelineHandle cs_pipeline;

    nvrhi::TextureHandle offscreen_rt;
    nvrhi::FramebufferHandle offscreen_fb;
    nvrhi::StagingTextureHandle readback_staging;
    nvrhi::GraphicsPipelineHandle offscreen_pipeline;

    // Attached surface (HWND Flip-Model or DirectComposition)
    uint32_t surface_mode = TR_RHI_SURFACE_NONE;
    uint32_t surface_w = 0u;
    uint32_t surface_h = 0u;
    uint32_t surface_hdr_mode = TR_RHI_HDR_OFF;
    uint32_t surface_vsync = 1u;
    uint64_t attached_hwnd_u64 = 0ull;
    bool dcomp_topmost = false;
    float hdr_output_min_nits = 0.0f;
    bool swapchain_occluded = false;
    nvrhi::Format swapchain_nvrhi_fmt = nvrhi::Format::RGBA8_UNORM;
    uint32_t fg_proxy_kind = TR_RHI_FG_PROXY_RAW;

#ifdef _WIN32
    DXGI_FORMAT swapchain_dxgi_fmt = DXGI_FORMAT_UNKNOWN;
    ComPtr<IDXGISwapChain3> swapchain;
    ComPtr<IDCompositionDevice> dcomp_device;
    ComPtr<IDCompositionTarget> dcomp_target;
    ComPtr<IDCompositionVisual> dcomp_visual;
    std::vector<ComPtr<ID3D12Resource>> swapchain_resources;
#endif
    std::vector<nvrhi::TextureHandle> swapchain_textures;
    std::vector<nvrhi::FramebufferHandle> swapchain_fbs;
    nvrhi::GraphicsPipelineHandle surface_pipeline;

    // Phase 6D Cross-Platform Vulkan 1.3 Runtime State (dynamic vulkan-1.dll / libvulkan.so.1)
    std::unique_ptr<VulkanRuntimeState, VulkanRuntimeDeleter> vk_rt;

    // Phase 1/2 full scene state (populated by tr_rhi_create_scene / tr_rhi_create_scene_vulkan)
    std::unique_ptr<SceneState> scene;

    std::string adapter_name;
    TrRhiCaps caps = {};

    // Phase 11.1 Persistent D3D12 PSO Pipeline Library (.dxilpso) & 11.4 VRS Hardware Capabilities
#ifdef _WIN32
    std::unique_ptr<D3D12PsoCacheState, D3D12PsoCacheDeleter> pso_cache;
#endif
    uint32_t vrs_tier = 0u;
    uint32_t vrs_tile_size = 16u;
    uint32_t pso_init_us = 0u;

    // Phase 14.1: Hard 2-frame-in-flight DX12 CPU-GPU latency fence (prevents unbounded DComp queue pileup,
    // guarantees minimum input latency, and gates safe GPU BLAS/resource retirement!)
#ifdef _WIN32
    ComPtr<ID3D12Fence> frame_fence;
    HANDLE frame_fence_event = nullptr;
    bool has_frame_fence() const { return frame_fence != nullptr; }
    uint64_t completed_fence() const { return frame_fence ? frame_fence->GetCompletedValue() : UINT64_MAX; }
    bool device_removed() const { return d3d_device && FAILED(d3d_device->GetDeviceRemovedReason()); }
#else
    // Vulkan uses NVRHI command-list lifetimes and per-surface event queries.
    bool has_frame_fence() const { return false; }
    uint64_t completed_fence() const { return UINT64_MAX; }
    bool device_removed() const { return false; }
#endif
    uint64_t frame_fence_value = 0ull;
    static constexpr uint64_t kMaxFramesInFlight = 2ull;
};

#ifdef _WIN32
inline void wait_frame_latency_fence(RhiContext &ctx) {
    if (!ctx.frame_fence || !ctx.frame_fence_event) return;
    if (ctx.frame_fence_value >= RhiContext::kMaxFramesInFlight) {
        const uint64_t target = ctx.frame_fence_value - RhiContext::kMaxFramesInFlight + 1ull;
        if (ctx.frame_fence->GetCompletedValue() < target) {
            if (SUCCEEDED(ctx.frame_fence->SetEventOnCompletion(target, ctx.frame_fence_event))) {
                WaitForSingleObject(ctx.frame_fence_event, 2000u);
            }
        }
    }
}

inline void signal_frame_latency_fence(RhiContext &ctx) {
    if (!ctx.frame_fence || !ctx.graphics_queue) return;
    const uint64_t next = ++ctx.frame_fence_value;
    ctx.graphics_queue->Signal(ctx.frame_fence.Get(), next);
}
#else
inline void wait_frame_latency_fence(RhiContext &) {}
inline void signal_frame_latency_fence(RhiContext &) {}
#endif

inline uint64_t next_retire_fence(const RhiContext &ctx) {
    return ctx.has_frame_fence() ? (ctx.frame_fence_value + RhiContext::kMaxFramesInFlight) : 0ull;
}

// The descriptor itself, not just the texture backing it, must outlive prior GPU reads.
inline void recycle_bindless_slot(RhiContext &ctx, uint32_t slot) {
    auto &sc = *ctx.scene;
    if (slot < 3u || slot >= sc.bindless_entries.size()) return;
    ctx.device->writeDescriptorTable(sc.bindless_table,
        nvrhi::BindingSetItem::Texture_SRV(slot, sc.bindless_entries[TR_RHI_BINDLESS_WHITE].texture));
    sc.bindless_free_list.push_back(slot);
}

inline uint32_t drain_deferred_releases(RhiContext &ctx, uint32_t budget_us) {
    if (!ctx.scene) return 0u;
    auto &sc = *ctx.scene;
    if (sc.deferred_release.pending_count() == 0u) return 0u;
    const uint64_t completed = ctx.completed_fence();
    const uint32_t freed = sc.deferred_release.drain(
        completed,
        budget_us,
        []() -> uint64_t { return now_us(); },
#ifdef _WIN32
        &sc.placed_tex_pool,
#endif
        [&ctx](uint32_t slot) { recycle_bindless_slot(ctx, slot); });
    return freed;
}

inline void flush_all_deferred_and_pools(RhiContext &ctx) {
    if (!ctx.scene) return;
    auto &sc = *ctx.scene;
    sc.deferred_release.flush_all(
#ifdef _WIN32
        &sc.placed_tex_pool,
#endif
        [&ctx](uint32_t slot) { recycle_bindless_slot(ctx, slot); });
    for (auto &e : sc.bindless_entries) {
        e.texture = nullptr;
#ifdef _WIN32
        e.d3d_owned_res.Reset();
        if (e.placed_alloc.valid()) {
            sc.placed_tex_pool.free_allocation(e.placed_alloc);
            e.placed_alloc.reset();
        }
#endif
        e.alive = false;
    }
#ifdef _WIN32
    sc.placed_tex_pool.shutdown();
#endif
}

// DXC names the two arrays <symbol> and <symbol>_spv. Keep each byte count
// tied to its own array, and never reference a DXIL symbol in SPIR-V-only builds.
struct ShaderBytes {
    const unsigned char *data;
    size_t size;
};
#ifdef THREERT_HAS_DXIL
#define TR_SHADER_BYTES(ctx, symbol) ((ctx).caps.backend_id == TR_RHI_BACKEND_VULKAN \
    ? ShaderBytes{symbol##_spv, sizeof(symbol##_spv)} : ShaderBytes{symbol, sizeof(symbol)})
#else
#define TR_SHADER_BYTES(ctx, symbol) ShaderBytes{symbol##_spv, sizeof(symbol##_spv)}
#endif

inline nvrhi::ShaderHandle create_dual_shader(
    RhiContext &ctx, nvrhi::ShaderType ty, const char *entry, ShaderBytes bytes)
{
    return ctx.device->createShader(
        nvrhi::ShaderDesc().setShaderType(ty).setEntryName(entry).setDebugName(entry),
        bytes.data, bytes.size);
}

inline nvrhi::Format depth_srv_format(const RhiContext &ctx) {
    return (ctx.caps.backend_id == TR_RHI_BACKEND_VULKAN)
        ? nvrhi::Format::D32
        : nvrhi::Format::R32_FLOAT;
}

// Internal cross-module hooks
bool init_smoke_resources(RhiContext &ctx);
nvrhi::GraphicsPipelineHandle build_smoke_graphics_pipeline(RhiContext &ctx, const nvrhi::FramebufferInfo &fb_info);
void shutdown_vulkan_runtime(RhiContext &ctx);
bool vulkan_attach_hwnd(RhiContext &ctx, uint64_t hwnd_u64, uint32_t width, uint32_t height, uint32_t vsync);
bool vulkan_resize_surface(RhiContext &ctx, uint32_t width, uint32_t height, uint32_t vsync);
void vulkan_detach_surface(RhiContext &ctx);
bool vulkan_acquire_backbuffer(RhiContext &ctx, uint32_t &out_index);
bool vulkan_present_backbuffer(RhiContext &ctx, uint32_t index);
bool init_scene_state(RhiContext &ctx, uint32_t instance_cap);
bool rebuild_scene_surface_pipeline(RhiContext &ctx);
void release_scene_surface_pipeline(RhiContext &ctx);
bool init_scene_texture_arrays(RhiContext &ctx);
bool init_bindless_heap(RhiContext &ctx);
bool init_mega_mesh_system(RhiContext &ctx);
bool rebuild_meshlet_geom_binding_set(RhiContext &ctx);
uint32_t upload_mesh_to_mega_rigid(RhiContext &ctx, uint32_t slot, const TrRhiVertex *vertices, size_t vertex_count, const uint32_t *indices, size_t index_count);
uint32_t upload_mesh_to_mega_skinned(RhiContext &ctx, uint32_t slot, uint32_t skin_slot, float bound_radius, const TrRhiSkinnedVertex *vertices, size_t vertex_count, const uint32_t *indices, size_t index_count);
uint32_t upload_mesh_to_mega_pbr(RhiContext &ctx, uint32_t slot, const TrRhiPbrVertex *vertices, size_t vertex_count, const uint32_t *indices, size_t index_count);

// Phase 3 Upscaler & Resolution Management Hooks
bool init_upscaler_system(RhiContext &ctx);
void shutdown_upscaler_system(RhiContext &ctx);
uint32_t select_active_upscaler(const RhiContext &ctx, uint32_t requested);
void compute_render_resolution(uint32_t display_w, uint32_t display_h, uint32_t active_upscaler, uint32_t quality_mode, uint32_t &out_w, uint32_t &out_h);
void compute_halton_jitter(uint64_t frame_idx, uint32_t render_w, uint32_t display_w, float &out_jx, float &out_jy);
bool configure_upscaler_backend(RhiContext &ctx, uint32_t active_upscaler, uint32_t quality_mode, uint32_t render_w, uint32_t render_h, uint32_t display_w, uint32_t display_h);
bool dispatch_upscaler_pass(RhiContext &ctx, nvrhi::ICommandList *cmd, const GpuSceneParamsV2 &sp, bool reset_history, uint32_t &out_active_used);
bool upscaler_reflex_sleep(RhiContext &ctx);
void upscaler_reflex_marker(RhiContext &ctx, uint32_t marker_kind, uint64_t frame_idx);
bool upscaler_reflex_set_fps_cap(RhiContext &ctx, uint32_t fps_cap);
uint32_t upscaler_available_mask(const RhiContext &ctx);
bool upscaler_reflex_active(const RhiContext &ctx);
bool upscaler_rr_supported(const RhiContext &ctx);
bool upscaler_rr_will_run(const RhiContext &ctx, bool any_rt_active);
uint32_t upscaler_frame_gen_supported_mask(const RhiContext &ctx);
uint32_t upscaler_frame_gen_active(const RhiContext &ctx);
void upscaler_sync_nextgen_stats(RhiContext &ctx);
void upscaler_invalidate_caches(RhiContext &ctx);
bool rebuild_scene_resolution_targets(RhiContext &ctx, uint32_t render_w, uint32_t render_h, uint32_t display_w, uint32_t display_h);
#ifdef _WIN32
std::wstring find_upscaler_dll_path(const wchar_t *dll_name, const wchar_t *dev_subdir);
bool fg_create_hwnd_swapchain(RhiContext &ctx, HWND hwnd, const DXGI_SWAP_CHAIN_DESC1 &scd, uint32_t want_backend);
#endif

// Phase 17 Frame Generation Swapchain & HUD-Less UI Split Hooks
uint32_t fg_resolve_desired_backend(const RhiContext &ctx);
void fg_before_swapchain_resize(RhiContext &ctx);
void fg_after_swapchain_resize(RhiContext &ctx);
void fg_destroy_swapchain_proxy(RhiContext &ctx);
void fg_before_surface_release(RhiContext &ctx);
bool fg_wants_hudless_ui_split(const RhiContext &ctx);
bool fg_swapchain_composites_ui(const RhiContext &ctx);
void fg_prepare_and_tag_frame(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    const GpuSceneParamsV2 &sp,
    bool reset_history,
    nvrhi::ITexture *present_tex,
    bool ui_drawn);
void fg_post_present_sync(RhiContext &ctx, uint64_t frame_idx, bool present_succeeded, bool present_occluded = false);
void fg_sync_phase17_stats(RhiContext &ctx);
bool ensure_fg_split_targets(RhiContext &ctx, uint32_t w, uint32_t h, nvrhi::Format fmt);
void release_fg_split_targets(RhiContext &ctx);
bool fg_xell_sleep(RhiContext &ctx);
void fg_begin_frame(RhiContext &ctx);
void fg_xell_marker(RhiContext &ctx, uint32_t marker_kind, uint64_t frame_idx);
bool fg_xell_set_fps_cap(RhiContext &ctx, uint32_t fps_cap);

// Phase 4 VSM, Clustered Forward+ Lighting, Brixel GI & Froxel Volumetrics Hooks
bool init_phase4_lighting(RhiContext &ctx);
void shutdown_phase4_lighting(RhiContext &ctx);
bool rebuild_phase4_resolution_bindings(RhiContext &ctx);
void reset_phase4_history(RhiContext &ctx);
struct VsmCasterInputs {
    const TrRhiInstance *instances; // Regular dynamic transforms; null on free frames.
    size_t instance_count;
    const uint32_t *mesh_offsets;
    const uint32_t *mesh_counts;   // Before static/dynamic bucket merging.
    size_t mesh_count;
    size_t pose_count;
    bool poses_changed;
    bool reuse_membership;
};
void prepare_phase4_frame_params(
    RhiContext &ctx,
    const GpuSceneParamsV2 &sp,
    const float unjittered_inv_vp[16],
    bool reset_history,
    GpuLightingParams &out_lp);
void prepare_vsm_invalidations(RhiContext &ctx, uint32_t feature_flags, const float cam_pos[3], const VsmCasterInputs &casters,
    bool is_free_frame, GpuLightingParams &lp);
void encode_phase4_pre_scene_passes(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    const GpuSceneParamsV2 &sp,
    const GpuLightingParams &lp,
    const VsmCasterInputs &casters,
    size_t n_meshes,
    const uint32_t *mesh_counts,
    bool use_gpu_cull,
    bool use_meshlets,
    bool use_vsm,
    bool use_clustered,
    bool use_gi,
    bool skip_opaque_zprepass,
    uint32_t &out_vsm_draws,
    bool &out_did_zprepass,
    bool is_free_frame = false,
    bool cam_static = false);
struct Phase4AsyncVolHandoff {
    static constexpr uint32_t kMaxSmokeDomains = TR_RHI_MAX_SMOKE_DOMAINS;
    bool run_vol_apply = false;
    uint32_t active_smoke_count = 0u;
    uint32_t smoke_domain_idx[kMaxSmokeDomains] = {};
    uint32_t smoke_nxt[kMaxSmokeDomains] = {};
    float smoke_push[kMaxSmokeDomains][16] = {};
};

bool get_phase4_cluster_resources(
    const SceneState &sc,
    nvrhi::IBuffer *&out_lighting_cb,
    nvrhi::IBuffer *&out_cl_grid,
    nvrhi::IBuffer *&out_cl_indices);
bool init_foliage_stamp_map(RhiContext &ctx);
void encode_foliage_stamp_pass(RhiContext &ctx, nvrhi::ICommandList *cmd);
nvrhi::ITexture *get_active_foliage_stamp_tex(const SceneState &sc);

// Phase 7 GPU Terrain Crater Map & Battle-Scar Decal Ring Hooks
bool init_phase7_destruction(RhiContext &ctx);
void encode_phase7_destruction_pass(RhiContext &ctx, nvrhi::ICommandList *cmd);
nvrhi::ITexture *get_phase7_crater_tex(const SceneState &sc);
nvrhi::IBuffer  *get_phase7_battle_scar_buf(const SceneState &sc);

void flush_phase4_post_execute(RhiContext &ctx);
// Returns whether compute work was recorded. A cached handoff still needs compositing.
bool encode_phase4_async_volumetrics(
    RhiContext &ctx,
    nvrhi::ICommandList *compute_cmd,
    const GpuSceneParamsV2 &sp,
    const TrRhiPointLight *lights,
    size_t light_count,
    bool use_volumetrics,
    bool is_free_frame,
    bool cam_static,
    Phase4AsyncVolHandoff &out_handoff);
void encode_phase4_composite_volumetrics(
    RhiContext &ctx,
    nvrhi::ICommandList *gfx_cmd,
    const Phase4AsyncVolHandoff &handoff);
void encode_phase4_post_scene_volumetrics(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    const GpuSceneParamsV2 &sp,
    const GpuLightingParams &lp,
    const TrRhiPointLight *lights,
    size_t light_count,
    bool use_volumetrics,
    bool is_free_frame = false,
    bool cam_static = false);
void populate_phase4_scene_bindings(const RhiContext &ctx, const SceneState &sc, nvrhi::BindingSetDesc &bsd);
void populate_phase4_scene_layout(nvrhi::BindingLayoutDesc &ld);
void populate_phase4_post_bindings(const SceneState &sc, nvrhi::BindingSetDesc &bsd);
void populate_phase4_post_layout(nvrhi::BindingLayoutDesc &ld);

// Phase 5 Hardware DXR 1.1 / RayQuery & DirectStorage Async Streaming Hooks
bool init_phase5_rt(RhiContext &ctx);
void shutdown_phase5_rt(RhiContext &ctx);
bool rebuild_phase5_rt_resolution_bindings(RhiContext &ctx);
void reset_phase5_rt_history(RhiContext &ctx);
void reset_phase5_rt_meshes(RhiContext &ctx);
void reset_mega_meshes(RhiContext &ctx);
void rt_mark_mesh_blas_dirty(RhiContext &ctx, uint32_t slot);
void rt_mark_mesh_info_dirty(RhiContext &ctx);
void rt_mark_skin_slot_dirty(RhiContext &ctx, uint32_t skin_slot);
void rt_dump_dred_diag(RhiContext &ctx);
void encode_phase5_rt_passes(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    const GpuSceneParamsV2 &sp,
    const TrRhiInstance *static_instances,
    size_t n_static,
    const TrRhiInstance *dyn_instances,
    size_t n_dyn,
    bool use_rt_refl,
    bool use_rt_shadows,
    bool use_rt_gi,
    bool reset_history,
    const uint32_t *eff_offsets = nullptr,
    const uint32_t *eff_counts = nullptr,
    size_t n_meshes = 0u,
    bool gpu_interp_active = false,
    bool is_free_frame = false);
void poll_phase5_rt_stats(RhiContext &ctx);

// Phase 5.3 GPU Compute Particle / Ribbon VFX Simulator Hooks
bool init_gpu_vfx_system(RhiContext &ctx);
void shutdown_gpu_vfx_system(RhiContext &ctx);
bool rebuild_gpu_vfx_resolution_bindings(RhiContext &ctx);
void set_gpu_vfx_emitters(RhiContext &ctx, const TrRhiGpuVfxEmitter *emitters, size_t count, float dt_sec, bool reset);
void encode_gpu_vfx_sim_pass(RhiContext &ctx, nvrhi::ICommandList *cmd, bool reset_sim);
void encode_gpu_vfx_draw_pass(RhiContext &ctx, nvrhi::ICommandList *cmd, const nvrhi::Viewport &vp, uint32_t &io_draws);

// Phase 12.2 GPU Compute Matrix-Palette Skinning (`cs_skin_pose`) Hooks
bool init_gpu_skin_system(RhiContext &ctx);
void shutdown_gpu_skin_system(RhiContext &ctx);
void encode_gpu_skin_pose_pass(RhiContext &ctx, nvrhi::ICommandList *cmd);

// Phase 6 Volumetric 3D Clouds, 512x512 Cloud Shadow Map & Orbital Planetary Rings Hooks
bool init_phase6_clouds(RhiContext &ctx);
void shutdown_phase6_clouds(RhiContext &ctx);
bool rebuild_phase6_clouds_resolution_bindings(RhiContext &ctx);
void encode_phase6_cloud_shadow_pass(RhiContext &ctx, nvrhi::ICommandList *cmd, const GpuSceneParamsV2 &sp);
bool encode_phase6_clouds_async(RhiContext &ctx, nvrhi::ICommandList *compute_cmd, const GpuSceneParamsV2 &sp);
void encode_phase6_clouds_composite(RhiContext &ctx, nvrhi::ICommandList *gfx_cmd, const GpuSceneParamsV2 &sp);
nvrhi::ITexture *get_phase6_cloud_shadow_tex(const SceneState &sc);

// Phase 6 Unbiased Multi-Bounce DXR 1.1 Path-Traced Photo Mode & Live HDR Probe Hooks
bool encode_phase6_pathtrace_pass(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    const GpuSceneParamsV2 &sp,
    const TrRhiInstance *static_instances,
    size_t n_static,
    const TrRhiInstance *dyn_instances,
    size_t n_dyn);
void reset_phase6_pathtrace_accum(RhiContext &ctx);
void refresh_display_hdr_caps(RhiContext &ctx);

// Phase 5.4 Persistent Binary Meshlet Cache & Bindless LRU Eviction
void touch_bindless_slots_for_mesh(SceneState &sc, const TrRhiMeshMaterial &mm, uint64_t frame_idx);
uint32_t evict_unused_bindless_internal(RhiContext &ctx, uint64_t target_vram_bytes, uint32_t min_age_frames);
void populate_phase5_post_bindings(const SceneState &sc, nvrhi::BindingSetDesc &bsd);
void populate_phase5_post_layout(nvrhi::BindingLayoutDesc &ld);

// Bindless helpers for DirectStorage async slot reservation + descriptor swap
uint32_t reserve_bindless_slot(RhiContext &ctx, uint32_t *out_generation = nullptr);
uint32_t register_placed_bindless_texture(
    RhiContext &ctx,
    nvrhi::TextureHandle tex,
#ifdef _WIN32
    ComPtr<ID3D12Resource> d3d_owned_res,
#endif
    const PlacedTexAlloc &placed_alloc,
    uint32_t format_id,
    uint32_t width,
    uint32_t height,
    uint32_t mip_count,
    uint64_t vram_bytes);
bool bind_streamed_bindless_texture(
    RhiContext &ctx,
    uint32_t slot,
    uint32_t expected_generation,
    nvrhi::TextureHandle tex,
#ifdef _WIN32
    ComPtr<ID3D12Resource> d3d_owned_res,
#endif
    const PlacedTexAlloc &placed_alloc,
    uint32_t format_id,
    uint32_t width,
    uint32_t height,
    uint32_t mip_count,
    uint64_t vram_bytes);
void cancel_pending_stream_slot(RhiContext &ctx, uint32_t slot);
bool parse_dds_header_info(
    const uint8_t *hdr_bytes,
    size_t hdr_len,
    uint32_t is_srgb,
    uint32_t &out_format_id,
    uint32_t &out_width,
    uint32_t &out_height,
    uint32_t &out_mip_count,
    uint32_t &out_data_offset,
    uint64_t &out_payload_bytes);

bool init_stream_queue(RhiContext &ctx);
void shutdown_stream_queue(RhiContext &ctx);
void shutdown_bc7_encoder(RhiContext &ctx);
void shutdown_sdf_generator(RhiContext &ctx);
void flush_stream_submits(RhiContext &ctx);
uint32_t poll_stream_queue_on_cmd(RhiContext &ctx, nvrhi::ICommandList *cmd);
bool dstorage_runtime_available(const RhiContext &ctx);

// Synchronizes any pending async Copy-queue DMA before Graphics queue consumes or transitions the target resources.
inline void wait_pending_copy_on_graphics(RhiContext &ctx) {
    if (ctx.scene && ctx.scene->pending_copy_fence_id != 0ull && ctx.device) {
        ctx.device->queueWaitForCommandList(
            nvrhi::CommandQueue::Graphics,
            nvrhi::CommandQueue::Copy,
            ctx.scene->pending_copy_fence_id);
        ctx.scene->pending_copy_fence_id = 0ull;
    }
}

// Batched upload command-list helpers (eliminates per-mesh/per-texture executeCommandList storms)
inline nvrhi::ICommandList *begin_upload_cmd(RhiContext &ctx) {
    auto &sc = *ctx.scene;
    if (sc.upload_batch_active) {
        if (!sc.upload_batch_cmd_open) {
            sc.upload_cmd->open();
            sc.upload_batch_cmd_open = true;
        }
    } else {
        sc.upload_cmd->open();
    }
    return sc.upload_cmd.Get();
}

inline void end_upload_cmd(RhiContext &ctx) {
    auto &sc = *ctx.scene;
    if (!sc.upload_batch_active) {
        wait_pending_copy_on_graphics(ctx);
        sc.upload_cmd->close();
        ctx.device->executeCommandList(sc.upload_cmd);
    }
}

inline void flush_upload_batch(RhiContext &ctx) {
    if (!ctx.scene) return;
    flush_stream_submits(ctx);
    if (!ctx.scene->upload_batch_cmd_open) return;
    wait_pending_copy_on_graphics(ctx);
    ctx.scene->upload_cmd->close();
    ctx.device->executeCommandList(ctx.scene->upload_cmd);
    ctx.scene->upload_batch_cmd_open = false;
}

// Phase 11.1 Persistent D3D12 PSO Library hooks
void query_pso_cache_stats(const RhiContext &ctx, uint32_t &active, uint32_t &hits, uint32_t &misses, uint32_t &cache_kb);
bool flush_pso_cache_internal(RhiContext &ctx);

// Astrophysical 3D Volumetric Galaxy & 768K GPU Starfield Hooks
bool init_galaxy_renderer(RhiContext &ctx);
void shutdown_galaxy_renderer(RhiContext &ctx);
void bake_galaxy_if_needed(RhiContext &ctx, nvrhi::ICommandList *cmd, const GpuSceneParamsV2 &sp);
void encode_galaxy_passes(RhiContext &ctx, nvrhi::ICommandList *cmd, const nvrhi::Viewport &vp, uint32_t &out_draws);

// Phase 23: GPU 2-Level Virtual Terrain Clipmap, True Refractive Water & GPU Compute Procedural Flora
nvrhi::IBuffer *get_phase4_lighting_cb(const SceneState &sc);
bool init_terrain_vt_system(RhiContext &ctx);
void shutdown_terrain_vt_system(RhiContext &ctx);
void invalidate_terrain_vt(RhiContext &ctx);
nvrhi::ITexture *get_terrain_vt_albedo_tex(const SceneState &sc);
nvrhi::ITexture *get_terrain_vt_normal_tex(const SceneState &sc);
nvrhi::ITexture *get_terrain_vt_geom_tex(const SceneState &sc);
void get_terrain_vt_focus(const SceneState &sc, float &out_x, float &out_z);
void prepare_phase23_terrain_vt_params(RhiContext &ctx, GpuSceneParamsV2 &sp, size_t n_meshes, const uint32_t *eff_counts);
void encode_phase23_terrain_vt_pass(RhiContext &ctx, nvrhi::ICommandList *cmd, const uint32_t *eff_offsets, const uint32_t *eff_counts, bool is_free_frame);

bool init_gpu_flora_system(RhiContext &ctx);
void shutdown_gpu_flora_system(RhiContext &ctx);
nvrhi::IBuffer *get_gpu_flora_instance_buf(const SceneState &sc);
nvrhi::IBuffer *get_gpu_flora_prev_mats_buf(const SceneState &sc);
void encode_phase23_gpu_flora_scatter(RhiContext &ctx, nvrhi::ICommandList *cmd, const GpuSceneParamsV2 &sp);
void mark_gpu_flora_readback_event(RhiContext &ctx);
void encode_phase23_gpu_flora_draw(RhiContext &ctx, nvrhi::ICommandList *cmd, const nvrhi::Viewport &vp, bool use_vrs, uint32_t &io_draws);

} // namespace threert_rhi
