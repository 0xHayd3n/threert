// Three-Rattle Native RHI — Phase 4 Dual-Scale AAA Lighting Engine
// Implements:
//   1. 16K Virtual Shadow Maps (4 snapped directional clipmaps x 32x32 virtual pages x 128x128,
//      4096x2048 D32_FLOAT physical page atlas, Z-Prepass depth-driven page marking, static page
//      caching, moving-entity invalidation, dirty-tile depth clear, SV_ClipDistance hardware raster)
//   2. 4,096+ Clustered Forward+ Lighting (16x9x24 logarithmic 3D frustum clusters, parallel culling)
//   3. Real-Time 2-Cascade Compute SDF & Radiance Brick GI (Brixelizer architecture, zero RT HW needed)
//   4. 160x90x64 Temporal Froxel Volumetric Fog, Battle Smoke & Space Nebulae (VSM god rays + lights)
#include "rhi_internal.h"
#include "rhi_pso_parallel.h"
#ifdef _WIN32
#include <nvrhi/d3d12.h>
#endif

#include "g_vsm_scroll_cs_dxil.h"
#include "g_vsm_mark_cs_dxil.h"
#include "g_vsm_alloc_cs_dxil.h"
#include "g_vsm_args_cs_dxil.h"
#include "g_vsm_build_cs_dxil.h"
#include "g_vsm_clear_vs_dxil.h"
#include "g_vsm_clear_static_vs_dxil.h"
#include "g_vsm_copy_static_ps_dxil.h"
#include "g_mdi_pack_indexed_cs_dxil.h"
#include "g_vsm_rigid_vs_dxil.h"
#include "g_vsm_skinned_vs_dxil.h"
#include "g_vsm_pbr_vs_dxil.h"
#include "g_zpre_rigid_vs_dxil.h"
#include "g_zpre_skinned_vs_dxil.h"
#include "g_zpre_pbr_vs_dxil.h"

#include "g_cluster_aabb_cs_dxil.h"
#include "g_cluster_cull_cs_dxil.h"
#include "g_cluster_cull_scars_cs_dxil.h"
#include "g_emit_bolt_lights_cs_dxil.h"

#include "g_gi_clear_cs_dxil.h"
#include "g_gi_splat_inst_cs_dxil.h"
#include "g_gi_splat_lgt_cs_dxil.h"
#include "g_gi_prop_cs_dxil.h"

#include "g_froxel_inject_cs_dxil.h"
#include "g_froxel_int_cs_dxil.h"
#include "g_vol_apply_cs_dxil.h"
#include "g_smoke_advect_cs_dxil.h"
#include "g_smoke_div_cs_dxil.h"
#include "g_smoke_jacobi_cs_dxil.h"
#include "g_smoke_proj_cs_dxil.h"
#include "g_smoke_comp_cs_dxil.h"

#include "g_vsm_scroll_cs_spv.h"
#include "g_vsm_mark_cs_spv.h"
#include "g_vsm_alloc_cs_spv.h"
#include "g_vsm_args_cs_spv.h"
#include "g_vsm_build_cs_spv.h"
#include "g_vsm_clear_vs_spv.h"
#include "g_vsm_clear_static_vs_spv.h"
#include "g_vsm_copy_static_ps_spv.h"
#include "g_mdi_pack_indexed_cs_spv.h"
#include "g_vsm_rigid_vs_spv.h"
#include "g_vsm_skinned_vs_spv.h"
#include "g_vsm_pbr_vs_spv.h"
#include "g_zpre_rigid_vs_spv.h"
#include "g_zpre_skinned_vs_spv.h"
#include "g_zpre_pbr_vs_spv.h"

#include "g_cluster_aabb_cs_spv.h"
#include "g_cluster_cull_cs_spv.h"
#include "g_cluster_cull_scars_cs_spv.h"
#include "g_emit_bolt_lights_cs_spv.h"

#include "g_gi_clear_cs_spv.h"
#include "g_gi_splat_inst_cs_spv.h"
#include "g_gi_splat_lgt_cs_spv.h"
#include "g_gi_prop_cs_spv.h"

#include "g_froxel_inject_cs_spv.h"
#include "g_froxel_int_cs_spv.h"
#include "g_vol_apply_cs_spv.h"
#include "g_smoke_advect_cs_spv.h"
#include "g_smoke_div_cs_spv.h"
#include "g_smoke_jacobi_cs_spv.h"
#include "g_smoke_proj_cs_spv.h"
#include "g_smoke_comp_cs_spv.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace threert_rhi {

namespace {

constexpr uint32_t kVsmTotalPairs = 524288u; // 4.0 MB dynamic per-mesh sliced pair pool (prevents Land base shadow dropout!)
constexpr uint32_t kVsmMaxDirtyPages = 512u;
// Byte offsets in the shared DX12/Vulkan command stream written by cs_vsm_build_indirect_args.
struct VsmWorkArgs {
    nvrhi::DrawIndirectArguments clear_static, copy_static, clear_unified;
    nvrhi::DispatchIndirectArguments build_static, build_dynamic, build_unified;
};
static_assert(sizeof(VsmWorkArgs) == 84u && offsetof(VsmWorkArgs, build_static) == 48u);
constexpr uint32_t kClusterTotal = TR_RHI_CLUSTER_X * TR_RHI_CLUSTER_Y * TR_RHI_CLUSTER_Z; // 3,456
constexpr uint32_t kGiVoxelsPerCascade = TR_RHI_GI_DIM_XZ * TR_RHI_GI_DIM_Y * TR_RHI_GI_DIM_XZ; // 16,384

void v3_normalize(const float in[3], float out[3]) {
    float l = std::sqrt(in[0] * in[0] + in[1] * in[1] + in[2] * in[2]);
    if (l < 1e-6f) {
        out[0] = 0.0f; out[1] = 1.0f; out[2] = 0.0f;
    } else {
        float inv = 1.0f / l;
        out[0] = in[0] * inv; out[1] = in[1] * inv; out[2] = in[2] * inv;
    }
}

void v3_cross(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

float v3_dot(const float a[3], const float b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// Column-major right-handed ortho [0,1] matching Blood `Mat4.ortho_zo * Mat4.look_at`
// Snapped to exact virtual page boundaries (`2*ext / 32`) so static pages never swim when panning!
void build_snapped_vsm_clipmap(
    const float sun_dir[3],
    const float focus[3],
    float extent,
    float z_range,
    int32_t &out_ix,
    int32_t &out_iy,
    int32_t &out_iz,
    float out_vp[16])
{
    float s[3];
    v3_normalize(sun_dir, s);
    float up_ref[3] = { 0.0f, 1.0f, 0.0f };
    if (std::fabs(s[1]) > 0.96f) {
        up_ref[0] = 0.0f; up_ref[1] = 0.0f; up_ref[2] = 1.0f;
    }
    // In look_at(eye = center + s*d, target = center): forward f = -s, side r = normalize(cross(f, up)), u = cross(r, f)
    float f[3] = { -s[0], -s[1], -s[2] };
    float r_raw[3];
    v3_cross(f, up_ref, r_raw);
    float r[3];
    v3_normalize(r_raw, r);
    float u[3];
    v3_cross(r, f, u);

    // Project camera focus onto light (r, u, s) frame and snap ALL THREE axes!
    // Snapping s (light depth axis) is mandatory so cached physical tiles never compare against a drifting depth plane!
    const float page_world = (2.0f * extent) / static_cast<float>(TR_RHI_VSM_VIRTUAL_PAGES);
    const float z_snap     = std::max(z_range * 0.125f, 64.0f);
    const float lx = v3_dot(focus, r);
    const float ly = v3_dot(focus, u);
    const float lz = v3_dot(focus, s);
    out_ix = static_cast<int32_t>(std::floor(lx / page_world));
    out_iy = static_cast<int32_t>(std::floor(ly / page_world));
    out_iz = static_cast<int32_t>(std::floor(lz / z_snap + 0.5f));

    const float snap_x = static_cast<float>(out_ix) * page_world;
    const float snap_y = static_cast<float>(out_iy) * page_world;
    const float snap_z = static_cast<float>(out_iz) * z_snap;
    // Reconstruct snapped world center along (r, u, s)
    float center[3] = {
        r[0] * snap_x + u[0] * snap_y + s[0] * snap_z,
        r[1] * snap_x + u[1] * snap_y + s[1] * snap_z,
        r[2] * snap_x + u[2] * snap_y + s[2] * snap_z
    };
    const float half_z = z_range * 0.5f;
    float eye[3] = {
        center[0] + s[0] * half_z,
        center[1] + s[1] * half_z,
        center[2] + s[2] * half_z
    };

    // View matrix (column-major):
    // row0 = (r, -dot(r,eye)), row1 = (u, -dot(u,eye)), row2 = (-f, dot(f,eye)) = (s, -dot(s,eye))
    const float inv_ext = 1.0f / std::max(extent, 1.0f);
    const float inv_z   = 1.0f / std::max(z_range, 10.0f);
    const float tx = -v3_dot(r, eye);
    const float ty = -v3_dot(u, eye);
    const float tz = -v3_dot(s, eye);

    // Ortho_zo(-ext, ext, -ext, ext, 0, z_range):
    // ndc_x = x_v * inv_ext, ndc_y = y_v * inv_ext, ndc_z = -z_v * inv_z
    // (Note: z_v = dot(s, p - eye) is in [-z_range, 0], so -z_v * inv_z is in [0, 1]!)
    out_vp[0]  =  r[0] * inv_ext;
    out_vp[1]  =  u[0] * inv_ext;
    out_vp[2]  = -s[0] * inv_z;
    out_vp[3]  =  0.0f;

    out_vp[4]  =  r[1] * inv_ext;
    out_vp[5]  =  u[1] * inv_ext;
    out_vp[6]  = -s[1] * inv_z;
    out_vp[7]  =  0.0f;

    out_vp[8]  =  r[2] * inv_ext;
    out_vp[9]  =  u[2] * inv_ext;
    out_vp[10] = -s[2] * inv_z;
    out_vp[11] =  0.0f;

    out_vp[12] =  tx * inv_ext;
    out_vp[13] =  ty * inv_ext;
    out_vp[14] = -tz * inv_z;
    out_vp[15] =  1.0f;
}

} // namespace

struct Phase4State {
    GpuLightingParams cached_lp = {}; // Exact contents of the GPU lighting CB.
    // Persistent VSM & GI temporal state
    bool vsm_valid = false;
    bool gi_reset_pending = true;
    uint32_t vsm_pt_idx = 0u;  // ping-pong index for page table [0..1]
    uint32_t gi_rad_idx = 0u;  // ping-pong index for GI radiance [0..1]
    uint32_t frox_idx = 0u;    // ping-pong index for froxel scatter [0..1]
    float prev_sun_dir[3] = {};
    float prev_cam_fwd[3] = {};
    int32_t prev_vsm_ix[TR_RHI_VSM_CLIPMAPS] = {};
    int32_t prev_vsm_iy[TR_RHI_VSM_CLIPMAPS] = {};
    int32_t prev_vsm_iz[TR_RHI_VSM_CLIPMAPS] = {};
    float prev_vsm_ext[TR_RHI_VSM_CLIPMAPS] = {};
    uint32_t vsm_pool_est = 0u;
    bool vsm_full_reset = true;
    bool vsm_need_zprepass = true;
    uint32_t vsm_counters_write_idx = 0u;
    int32_t vsm_counters_pending_slot = -1;
    bool vsm_counters_in_flight[2] = { false, false };

    // Shared Phase 4 Lighting CB (b2)
    nvrhi::BufferHandle lighting_cb;

    // --- 1. 16K Virtual Shadow Maps (VSM) ---
    nvrhi::TextureHandle vsm_phys_atlas;       // 32x32 physical tiles of 128x128
    nvrhi::FramebufferHandle vsm_phys_fb;
    nvrhi::TextureHandle vsm_static_atlas;     // Cached static-only depth, same dimensions as physical atlas
    nvrhi::FramebufferHandle vsm_static_fb;
    nvrhi::FramebufferHandle zpre_fb;          // depth-only FB wrapping sc.depth_tex
    nvrhi::TextureHandle vsm_page_table[2];    // 32x32x4 R32_UINT ping-pong
    nvrhi::BufferHandle vsm_counters_buf;      // 6 telemetry words + private reservation counter
    nvrhi::BufferHandle vsm_work_args;         // 3 draws (0/16/32), 3 dispatches (48/60/72)
    nvrhi::BufferHandle vsm_counters_staging[2];  // 2-frame non-blocking readback ring
    nvrhi::EventQueryHandle vsm_counters_event[2];
    nvrhi::BufferHandle vsm_dirty_buf;         // all dirty pages, then compact static subset
    nvrhi::BufferHandle vsm_phys_owner_buf;    // One owner tag per physical page
    nvrhi::BufferHandle vsm_moving_buf;        // 512 x GpuMovingSphere
    nvrhi::BufferHandle vsm_pairs_buf;         // 524,288 x GpuVsmPageDrawPair (4 MB dynamic sliced pool)
    struct VsmCasterTable {
        nvrhi::BufferHandle slices_buf, entries_buf;
        nvrhi::BindingSetHandle build, pack, raster;
        std::vector<uint32_t> counts, slices, entries;
        uint32_t bucket_caps[3] = {};
        uint32_t filters = 0;
        uint64_t mesh_epoch = 0;
        uint64_t last_frame = 0;
    } vsm_tables[3]; // Unified, static and dynamic tables stay resident independently.
    nvrhi::BufferHandle vsm_indirect_template;
    uint64_t vsm_template_epoch = 0;
    std::vector<GpuMovingSphere> vsm_skin_bounds, vsm_pose_bounds, vsm_pose_skin_bounds;
    size_t vsm_pose_count = 0u;
    nvrhi::BufferHandle vsm_indirect_buf;      // TR_RHI_MAX_MESHES x GpuDrawIndexedIndirectArgs
    // Phase 11.2/11.3: 3-Call VSM ExecuteIndirect Multi-Draw-Indirect (rigid, skinned, pbr)
    nvrhi::BufferHandle vsm_mdi_args_buf;      // (3 * TR_RHI_MAX_MESHES) x 24B MdiDrawIndexedCmdOut
    nvrhi::BufferHandle vsm_mdi_counts_buf;    // 4 x uint32
    std::vector<GpuDrawIndexedIndirectArgs> vsm_ind_scratch;
    uint32_t vsm_static_pages_saved_total = 0u;

    // --- 2. 4,096+ Clustered Forward+ Lighting, Phase 13 Clustered Scars & Phase 14 GPU Bolt Point Lights ---
    nvrhi::BufferHandle cluster_aabb_buf;         // 3,456 x GpuClusterAabb
    nvrhi::BufferHandle cluster_grid_buf;         // 3,456 x uint2
    nvrhi::BufferHandle cluster_indices_buf;      // 3,456 * 128 x uint32
    nvrhi::BufferHandle scar_cluster_grid_buf;    // 3,456 x uint2 (Phase 13.1 O(1) battle scars)
    nvrhi::BufferHandle scar_cluster_indices_buf; // 3,456 * 32 x uint32
    nvrhi::BufferHandle gpu_light_count_buf;      // 4 x uint32 ([0]=total_lights, [1]=gpu_bolts_emitted)
    nvrhi::BufferHandle bolt_count_staging[2];    // 2-slot non-blocking readback ring
    nvrhi::EventQueryHandle bolt_count_event[2];
    bool                bolt_count_in_flight[2] = { false, false };
    uint32_t            bolt_count_write_idx = 0u;
    int32_t             bolt_count_pending_slot = -1;
    bool                scar_cluster_dirty_clear = false;
    bool                cluster_valid = false;
    bool                froxel_valid = false;
    bool                cached_lp_valid = false;
    Phase4AsyncVolHandoff cached_vol_handoff = {};

    // --- 3. 2-Cascade Compute Brixel GI ---
    nvrhi::BufferHandle gi_accum_buf;          // 16,384 x uint4 atomic accumulator
    nvrhi::TextureHandle gi_rad_tex[2][2];     // [cascade 0..1][ping-pong 0..1] 32x16x32 RGBA16F

    // --- 4. 160x90x64 Temporal Froxel Volumetrics ---
    nvrhi::TextureHandle froxel_scat_tex[2];   // 160x90x64 RGBA16F ping-pong
    nvrhi::TextureHandle froxel_int_tex;       // 160x90x64 RGBA16F integrated

    // --- 5. Multi-Domain 32x32x32 3D Navier-Stokes Volumetric Fluid Smoke (4 Pooled Domains + Froxel Injection) ---
    static constexpr uint32_t kSmokeDim = 32u;
    static constexpr uint32_t kSmokeDomains = TR_RHI_MAX_SMOKE_DOMAINS;
    struct alignas(16) SmokePush {
        float domain_center_half[4];
        float emitter_pos_rad[4];
        float sim_params[4];
        float shift_and_gain[4];
    };
    struct alignas(16) GpuSmokeDomainsParams {
        float center_half[kSmokeDomains][4];
        float gain_mode[kSmokeDomains][4];
    };
    struct SmokeDomainSlot {
        bool initialized = false;
        float domain_center[3] = {};
        float emitter_pos[3] = {};
        float emitter_rad = 24.0f;
        float cooldown_sec = 0.0f;
        nvrhi::TextureHandle vel_tex[2]; // [0] = canonical current, [1] = prev snapshot
        nvrhi::TextureHandle den_tex[2]; // [0] = canonical current (density, heat, curl), [1] = prev snapshot
        nvrhi::BindingSetHandle bs_advect;
        nvrhi::BindingSetHandle bs_proj;
        nvrhi::BindingSetHandle bs_comp;
    };
    float smoke_last_time = 0.0f;
    SmokeDomainSlot smoke_domains[kSmokeDomains];
    nvrhi::TextureHandle smoke_vel_tmp;        // shared 32x32x32 RGBA16F advected scratch
    nvrhi::TextureHandle smoke_div_tex;        // shared 32x32x32 R16F velocity divergence
    nvrhi::TextureHandle smoke_pres_tex[2];    // shared 32x32x32 R16F Jacobi pressure ping-pong
    nvrhi::BufferHandle  smoke_domains_cb;     // 128B CB for cs_froxel_inject (register(b3))

    // Shaders
    nvrhi::ShaderHandle cs_vsm_scroll, cs_vsm_mark, cs_vsm_alloc, cs_vsm_args, cs_vsm_build, cs_mdi_pack_indexed;
    nvrhi::ShaderHandle vs_vsm_clear, vs_vsm_clear_static, ps_vsm_copy_static, vs_vsm_rigid, vs_vsm_skinned, vs_vsm_pbr;
    nvrhi::ShaderHandle vs_zpre_rigid, vs_zpre_skinned, vs_zpre_pbr;
    nvrhi::ShaderHandle cs_cluster_aabb, cs_cluster_cull, cs_cluster_scars, cs_emit_bolt_lights;
    nvrhi::ShaderHandle cs_gi_clear, cs_gi_splat_inst, cs_gi_splat_lgt, cs_gi_prop;
    nvrhi::ShaderHandle cs_froxel_inject, cs_froxel_int, cs_vol_apply;
    nvrhi::ShaderHandle cs_smoke_advect, cs_smoke_div, cs_smoke_jacobi, cs_smoke_proj, cs_smoke_comp;

    // Binding Layouts
    nvrhi::BindingLayoutHandle bl_vsm_scroll, bl_vsm_mark, bl_vsm_alloc, bl_vsm_args, bl_vsm_build, bl_vsm_mdi_pack;
    nvrhi::BindingLayoutHandle bl_vsm_clear, bl_vsm_copy_static, bl_vsm_rast, bl_zpre;
    nvrhi::BindingLayoutHandle bl_cluster_aabb, bl_cluster_cull, bl_emit_bolt_lights;
    nvrhi::BindingLayoutHandle bl_gi_clear, bl_gi_splat_inst, bl_gi_splat_lgt, bl_gi_prop;
    nvrhi::BindingLayoutHandle bl_froxel_inject, bl_froxel_int, bl_vol_apply;
    nvrhi::BindingLayoutHandle bl_smoke_advect, bl_smoke_div, bl_smoke_jacobi, bl_smoke_proj, bl_smoke_comp;

    // Binding Sets
    nvrhi::BindingSetHandle bs_vsm_scroll[2], bs_vsm_mark[2], bs_vsm_alloc[2], bs_vsm_args;
    nvrhi::BindingSetHandle bs_vsm_clear, bs_vsm_copy_static, bs_zpre;
    nvrhi::BindingSetHandle bs_cluster_aabb, bs_cluster_cull, bs_cluster_scars, bs_emit_bolt_lights;
    nvrhi::BindingSetHandle bs_gi_clear, bs_gi_splat_inst, bs_gi_splat_lgt;
    nvrhi::BindingSetHandle bs_gi_prop[2][2];  // [cascade][write_idx]
    nvrhi::BindingSetHandle bs_froxel_inject[2][2][2]; // [vsm_pt][gi_rad][frox_write] -> simplified: rebuild or index [frox_write] after copying? Wait: we only need [2] if we copy or [8]! 8 tiny binding sets is <2KB and ZERO per-frame allocation!
    nvrhi::BindingSetHandle bs_froxel_int[2];
    nvrhi::BindingSetHandle bs_vol_apply;
    nvrhi::BindingSetHandle bs_smoke_div;
    nvrhi::BindingSetHandle bs_smoke_jacobi[2];

    // Pipelines
    nvrhi::ComputePipelineHandle pso_vsm_scroll, pso_vsm_mark, pso_vsm_alloc, pso_vsm_args, pso_vsm_build, pso_vsm_mdi_pack;
    nvrhi::GraphicsPipelineHandle pso_vsm_clear, pso_vsm_clear_static, pso_vsm_copy_static, pso_vsm_rigid, pso_vsm_skinned, pso_vsm_pbr;
    nvrhi::GraphicsPipelineHandle pso_zpre_rigid, pso_zpre_skinned, pso_zpre_pbr;
    nvrhi::MeshletPipelineHandle pso_zpre_meshlet_pbr, pso_zpre_meshlet_pbr_ext;
    nvrhi::ComputePipelineHandle pso_cluster_aabb, pso_cluster_cull, pso_cluster_scars, pso_emit_bolt_lights;
    nvrhi::ComputePipelineHandle pso_gi_clear, pso_gi_splat_inst, pso_gi_splat_lgt, pso_gi_prop;
    nvrhi::ComputePipelineHandle pso_froxel_inject, pso_froxel_int, pso_vol_apply;
    nvrhi::ComputePipelineHandle pso_smoke_advect, pso_smoke_div, pso_smoke_jacobi, pso_smoke_proj, pso_smoke_comp;
};

void Phase4Deleter::operator()(Phase4State *p) const {
    delete p;
}

bool init_phase4_lighting(RhiContext &ctx) {
    if (!ctx.scene) return false;
    auto &sc = *ctx.scene;
    sc.p4.reset(new Phase4State());
    auto &p = *sc.p4;

    // Default Phase 4 config (off unless feature bits or tr_rhi_configure_lighting enables them)
    sc.lighting_cfg.vsm_bias = 1.0f;
    sc.lighting_cfg.vsm_softness = 1.0f;
    sc.lighting_cfg.gi_intensity = 1.0f;
    sc.lighting_cfg.gi_ao_strength = 0.65f;
    sc.lighting_cfg.vol_density = 1.0f;
    sc.lighting_cfg.vol_height_falloff = 0.045f;
    sc.lighting_cfg.vol_scattering_g = 0.65f;
    sc.lighting_cfg.vol_smoke_intensity = 1.0f;
    sc.lighting_cfg.vol_nebula_intensity = 0.45f;

    sc.lighting_stats.vsm_virtual_res = 16384u;
    sc.lighting_stats.vsm_phys_pages_total = TR_RHI_VSM_PHYS_TOTAL;
    sc.lighting_stats.total_clusters = kClusterTotal;
    sc.lighting_stats.gi_voxels_total = kGiVoxelsPerCascade * 2u;
    sc.lighting_stats.froxels_total = TR_RHI_FROXEL_X * TR_RHI_FROXEL_Y * TR_RHI_FROXEL_Z;

    // 1. Constant Buffer
    {
        nvrhi::BufferDesc d;
        d.byteSize = sizeof(GpuLightingParams);
        d.isConstantBuffer = true;
        d.initialState = nvrhi::ResourceStates::ConstantBuffer;
        d.keepInitialState = true;
        d.debugName = "LightingParamsCB";
        p.lighting_cb = ctx.device->createBuffer(d);
        if (!p.lighting_cb) return false;
    }

    // 2. VSM Resources (D32_FLOAT physical atlas + 32x32x4 R32_UINT page tables)
    {
        nvrhi::TextureDesc ad;
        ad.width = TR_RHI_VSM_PHYS_PAGES_X * TR_RHI_VSM_PAGE_SIZE;
        ad.height = TR_RHI_VSM_PHYS_PAGES_Y * TR_RHI_VSM_PAGE_SIZE;
        ad.format = nvrhi::Format::D32;
        ad.isRenderTarget = true;
        ad.isShaderResource = true;
        ad.isTypeless = true;
        ad.setClearValue(nvrhi::Color(1.0f, 0.0f, 0.0f, 0.0f));
        // Phase 2.2: NonPixelShaderResource is 100% Compute-queue legal (no PIXEL_SHADER_RESOURCE bit on Async Compute!)
        ad.enableAutomaticStateTracking(nvrhi::ResourceStates::NonPixelShaderResource);
        ad.debugName = "VsmPhysAtlas4096x4096";
        p.vsm_phys_atlas = ctx.device->createTexture(ad);
        if (!p.vsm_phys_atlas) return false;

        nvrhi::FramebufferDesc fbd;
        fbd.setDepthAttachment(p.vsm_phys_atlas);
        p.vsm_phys_fb = ctx.device->createFramebuffer(fbd);
        if (!p.vsm_phys_fb) return false;

        // Phase 11.3: Dedicated Static-Only VSM Shadow Atlas (eliminates static re-rasterization when dynamic units move!)
        nvrhi::TextureDesc sad = ad;
        sad.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        sad.debugName = "VsmStaticAtlas4096x2048";
        p.vsm_static_atlas = ctx.device->createTexture(sad);
        if (!p.vsm_static_atlas) return false;
        nvrhi::FramebufferDesc sfbd;
        sfbd.setDepthAttachment(p.vsm_static_atlas);
        p.vsm_static_fb = ctx.device->createFramebuffer(sfbd);
        if (!p.vsm_static_fb) return false;

        nvrhi::TextureDesc ptd;
        ptd.width = TR_RHI_VSM_VIRTUAL_PAGES;
        ptd.height = TR_RHI_VSM_VIRTUAL_PAGES;
        ptd.arraySize = TR_RHI_VSM_CLIPMAPS;
        ptd.dimension = nvrhi::TextureDimension::Texture2DArray;
        ptd.format = nvrhi::Format::R32_UINT;
        ptd.isShaderResource = true;
        ptd.isUAV = true;
        ptd.enableAutomaticStateTracking(nvrhi::ResourceStates::NonPixelShaderResource);
        for (int i = 0; i < 2; ++i) {
            ptd.debugName = (i == 0) ? "VsmPageTable0" : "VsmPageTable1";
            p.vsm_page_table[i] = ctx.device->createTexture(ptd);
            if (!p.vsm_page_table[i]) return false;
        }

        auto make_rw_buf = [&](uint64_t bytes, uint32_t stride, bool draw_ind, const char *name) {
            nvrhi::BufferDesc bd;
            bd.byteSize = bytes;
            bd.structStride = stride;
            bd.canHaveUAVs = true;
            bd.isDrawIndirectArgs = draw_ind;
            bd.enableAutomaticStateTracking(nvrhi::ResourceStates::Common);
            bd.debugName = name;
            return ctx.device->createBuffer(bd);
        };
        p.vsm_counters_buf    = make_rw_buf(28u, 4u, false, "VsmCounters");
        p.vsm_work_args       = make_rw_buf(sizeof(VsmWorkArgs), 4u, true, "VsmWorkArgs");
        p.vsm_dirty_buf       = make_rw_buf(2u * kVsmMaxDirtyPages * sizeof(GpuVsmDirtyPage), sizeof(GpuVsmDirtyPage), false, "VsmDirtyPages");
        p.vsm_phys_owner_buf  = make_rw_buf(TR_RHI_VSM_PHYS_TOTAL * 4u, 4u, false, "VsmPhysOwners");
        p.vsm_moving_buf      = make_rw_buf(512u * sizeof(GpuMovingSphere), sizeof(GpuMovingSphere), false, "VsmMovingSpheres");
        p.vsm_pairs_buf       = make_rw_buf(static_cast<uint64_t>(kVsmTotalPairs) * sizeof(GpuVsmPageDrawPair), sizeof(GpuVsmPageDrawPair), false, "VsmDrawPairs");
        for (auto &table : p.vsm_tables) {
            table.slices_buf = make_rw_buf(TR_RHI_MAX_MESHES * 8u, 8u, false, "VsmMeshSlices");
            table.entries_buf = make_rw_buf(TR_RHI_MAX_MESHES * 8u, 8u, false, "VsmMdiEntries");
            if (!table.slices_buf || !table.entries_buf) return false;
        }
        p.vsm_indirect_buf    = make_rw_buf(TR_RHI_MAX_MESHES * sizeof(GpuDrawIndexedIndirectArgs), sizeof(GpuDrawIndexedIndirectArgs), true, "VsmIndirectArgs");
        p.vsm_indirect_template = make_rw_buf(TR_RHI_MAX_MESHES * sizeof(GpuDrawIndexedIndirectArgs), sizeof(GpuDrawIndexedIndirectArgs), false, "VsmZeroInstanceTemplate");
        p.vsm_mdi_args_buf    = make_rw_buf(3ull * TR_RHI_MAX_MESHES * 24u, 24u, true, "VsmMdiArgs");
        p.vsm_mdi_counts_buf  = make_rw_buf(16u, 4u, true, "VsmMdiCounts");

        nvrhi::BufferDesc stg;
        stg.byteSize = 24u;
        stg.cpuAccess = nvrhi::CpuAccessMode::Read;
        for (int i = 0; i < 2; ++i) {
            stg.debugName = (i == 0) ? "VsmCountersStaging0" : "VsmCountersStaging1";
            p.vsm_counters_staging[i] = ctx.device->createBuffer(stg);
            p.vsm_counters_event[i]   = ctx.device->createEventQuery();
            p.vsm_counters_in_flight[i] = false;
        }
        p.vsm_counters_write_idx = 0u;
        p.vsm_counters_pending_slot = -1;

        if (!p.vsm_counters_buf || !p.vsm_dirty_buf || !p.vsm_phys_owner_buf || !p.vsm_moving_buf ||
            !p.vsm_pairs_buf || !p.vsm_indirect_template || !p.vsm_indirect_buf ||
            !p.vsm_work_args || !p.vsm_mdi_args_buf || !p.vsm_mdi_counts_buf ||
            !p.vsm_counters_staging[0] || !p.vsm_counters_staging[1] ||
            !p.vsm_counters_event[0] || !p.vsm_counters_event[1]) return false;

        // 3. Clustered Forward+ Lighting Buffers
        // Use NonPixelShaderResource initialState (matching sc.lights_buf) so concurrent Async Compute
        // (cs_froxel_inject) and Stage 2 Graphics Compute (cs_rt_trace) emit ZERO conflicting state barriers!
        p.cluster_aabb_buf    = make_rw_buf(kClusterTotal * sizeof(GpuClusterAabb), sizeof(GpuClusterAabb), false, "ClusterAabbs");
        auto make_cluster_shared_buf = [&](uint64_t bytes, uint32_t stride, const char *name) {
            nvrhi::BufferDesc bd;
            bd.byteSize = bytes;
            bd.structStride = stride;
            bd.canHaveUAVs = true;
            bd.enableAutomaticStateTracking(nvrhi::ResourceStates::NonPixelShaderResource);
            bd.debugName = name;
            return ctx.device->createBuffer(bd);
        };
        p.cluster_grid_buf         = make_cluster_shared_buf(kClusterTotal * 8u, 8u, "ClusterLightGrid");
        p.cluster_indices_buf      = make_cluster_shared_buf(kClusterTotal * TR_RHI_CLUSTER_MAX_LIGHTS * 4u, 4u, "ClusterLightIndices");
        p.scar_cluster_grid_buf    = make_cluster_shared_buf(kClusterTotal * 8u, 8u, "ClusterScarGrid");
        p.scar_cluster_indices_buf = make_cluster_shared_buf(kClusterTotal * 32u * 4u, 4u, "ClusterScarIndices");
        p.gpu_light_count_buf      = make_cluster_shared_buf(16u, 4u, "GpuLightCountBuf");
        {
            nvrhi::BufferDesc bstg;
            bstg.byteSize = 16u;
            bstg.cpuAccess = nvrhi::CpuAccessMode::Read;
            for (int i = 0; i < 2; ++i) {
                bstg.debugName = (i == 0) ? "GpuBoltLightCountStaging0" : "GpuBoltLightCountStaging1";
                p.bolt_count_staging[i] = ctx.device->createBuffer(bstg);
                p.bolt_count_event[i]   = ctx.device->createEventQuery();
                p.bolt_count_in_flight[i] = false;
            }
            p.bolt_count_write_idx = 0u;
            p.bolt_count_pending_slot = -1;
        }
        if (!p.cluster_aabb_buf || !p.cluster_grid_buf || !p.cluster_indices_buf ||
            !p.scar_cluster_grid_buf || !p.scar_cluster_indices_buf || !p.gpu_light_count_buf) return false;

        // 4. 2-Cascade Brixel GI Buffers & 3D Textures (32x16x32 RGBA16F)
        p.gi_accum_buf = make_rw_buf(kGiVoxelsPerCascade * 16u, 16u, false, "GiVoxelAccum");
        if (!p.gi_accum_buf) return false;

        nvrhi::TextureDesc gd;
        gd.width = TR_RHI_GI_DIM_XZ;
        gd.height = TR_RHI_GI_DIM_Y;
        gd.depth = TR_RHI_GI_DIM_XZ;
        gd.dimension = nvrhi::TextureDimension::Texture3D;
        gd.format = nvrhi::Format::RGBA16_FLOAT;
        gd.isShaderResource = true;
        gd.isUAV = true;
        gd.enableAutomaticStateTracking(nvrhi::ResourceStates::NonPixelShaderResource);
        for (int c = 0; c < 2; ++c) {
            for (int b = 0; b < 2; ++b) {
                gd.debugName = (c == 0) ? (b == 0 ? "GiNear0" : "GiNear1") : (b == 0 ? "GiFar0" : "GiFar1");
                p.gi_rad_tex[c][b] = ctx.device->createTexture(gd);
                if (!p.gi_rad_tex[c][b]) return false;
            }
        }

        // 5. 160x90x64 Froxel Volumetric 3D Textures (Compute-only -> Async Compute compatible state)
        nvrhi::TextureDesc fd;
        fd.width = TR_RHI_FROXEL_X;
        fd.height = TR_RHI_FROXEL_Y;
        fd.depth = TR_RHI_FROXEL_Z;
        fd.dimension = nvrhi::TextureDimension::Texture3D;
        fd.format = nvrhi::Format::RGBA16_FLOAT;
        fd.isShaderResource = true;
        fd.isUAV = true;
        fd.enableAutomaticStateTracking(nvrhi::ResourceStates::NonPixelShaderResource);
        fd.debugName = "FroxelScatter0"; p.froxel_scat_tex[0] = ctx.device->createTexture(fd);
        fd.debugName = "FroxelScatter1"; p.froxel_scat_tex[1] = ctx.device->createTexture(fd);
        fd.debugName = "FroxelIntegrated"; p.froxel_int_tex = ctx.device->createTexture(fd);
        if (!p.froxel_scat_tex[0] || !p.froxel_scat_tex[1] || !p.froxel_int_tex) return false;

        // 5b. Multi-Domain 32x32x32 3D Navier-Stokes Fluid Smoke Pool (4 domains + shared scratch -> Compute-only)
        nvrhi::TextureDesc sd4;
        sd4.width = Phase4State::kSmokeDim;
        sd4.height = Phase4State::kSmokeDim;
        sd4.depth = Phase4State::kSmokeDim;
        sd4.dimension = nvrhi::TextureDimension::Texture3D;
        sd4.format = nvrhi::Format::RGBA16_FLOAT;
        sd4.isShaderResource = true;
        sd4.isUAV = true;
        sd4.enableAutomaticStateTracking(nvrhi::ResourceStates::NonPixelShaderResource);
        for (uint32_t d = 0u; d < Phase4State::kSmokeDomains; ++d) {
            sd4.debugName = "SmokeNsVel0"; p.smoke_domains[d].vel_tex[0] = ctx.device->createTexture(sd4);
            sd4.debugName = "SmokeNsVel1"; p.smoke_domains[d].vel_tex[1] = ctx.device->createTexture(sd4);
            sd4.debugName = "SmokeNsDen0"; p.smoke_domains[d].den_tex[0] = ctx.device->createTexture(sd4);
            sd4.debugName = "SmokeNsDen1"; p.smoke_domains[d].den_tex[1] = ctx.device->createTexture(sd4);
            if (!p.smoke_domains[d].vel_tex[0] || !p.smoke_domains[d].vel_tex[1] ||
                !p.smoke_domains[d].den_tex[0] || !p.smoke_domains[d].den_tex[1]) return false;
        }
        sd4.debugName = "SmokeNsVelTmp"; p.smoke_vel_tmp = ctx.device->createTexture(sd4);

        nvrhi::TextureDesc sd1 = sd4;
        sd1.format = nvrhi::Format::R16_FLOAT;
        sd1.debugName = "SmokeNsDiv"; p.smoke_div_tex = ctx.device->createTexture(sd1);
        sd1.debugName = "SmokeNsPres0"; p.smoke_pres_tex[0] = ctx.device->createTexture(sd1);
        sd1.debugName = "SmokeNsPres1"; p.smoke_pres_tex[1] = ctx.device->createTexture(sd1);
        if (!p.smoke_vel_tmp || !p.smoke_div_tex || !p.smoke_pres_tex[0] || !p.smoke_pres_tex[1]) return false;

        nvrhi::BufferDesc scbd;
        scbd.byteSize = sizeof(Phase4State::GpuSmokeDomainsParams);
        scbd.isConstantBuffer = true;
        scbd.initialState = nvrhi::ResourceStates::ConstantBuffer;
        scbd.keepInitialState = true;
        scbd.debugName = "SmokeDomainsCB";
        p.smoke_domains_cb = ctx.device->createBuffer(scbd);
        if (!p.smoke_domains_cb) return false;
    }

    // Clear initial GPU buffers & 3D textures so uninitialized reads never occur
    {
        auto *cmd = sc.upload_cmd.Get();
        cmd->open();
        cmd->clearDepthStencilTexture(p.vsm_phys_atlas, nvrhi::AllSubresources, true, 1.0f, false, 0u);
        cmd->clearDepthStencilTexture(p.vsm_static_atlas, nvrhi::AllSubresources, true, 1.0f, false, 0u);
        for (int i = 0; i < 2; ++i) {
            cmd->clearTextureUInt(p.vsm_page_table[i], nvrhi::AllSubresources, 0u);
            cmd->clearTextureFloat(p.froxel_scat_tex[i], nvrhi::AllSubresources, nvrhi::Color(0.0f));
            cmd->clearTextureFloat(p.smoke_pres_tex[i], nvrhi::AllSubresources, nvrhi::Color(0.0f));
            for (uint32_t d = 0u; d < Phase4State::kSmokeDomains; ++d) {
                cmd->clearTextureFloat(p.smoke_domains[d].vel_tex[i], nvrhi::AllSubresources, nvrhi::Color(0.0f));
                cmd->clearTextureFloat(p.smoke_domains[d].den_tex[i], nvrhi::AllSubresources, nvrhi::Color(0.0f));
            }
            for (int c = 0; c < 2; ++c) {
                cmd->clearTextureFloat(p.gi_rad_tex[c][i], nvrhi::AllSubresources, nvrhi::Color(0.0f));
            }
        }
        Phase4State::GpuSmokeDomainsParams zero_sd = {};
        cmd->writeBuffer(p.smoke_domains_cb, &zero_sd, sizeof(zero_sd));
        cmd->clearTextureFloat(p.smoke_vel_tmp, nvrhi::AllSubresources, nvrhi::Color(0.0f));
        cmd->clearTextureFloat(p.smoke_div_tex, nvrhi::AllSubresources, nvrhi::Color(0.0f));
        cmd->clearTextureFloat(p.froxel_int_tex, nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 1.0f));
        const uint32_t zeros[7] = {};
        cmd->writeBuffer(p.vsm_counters_buf, zeros, sizeof(zeros));
        std::vector<uint32_t> z_own(TR_RHI_VSM_PHYS_TOTAL, 0u);
        cmd->writeBuffer(p.vsm_phys_owner_buf, z_own.data(), z_own.size() * 4u);
        std::vector<uint32_t> z_grid(kClusterTotal * 2u, 0u);
        cmd->writeBuffer(p.cluster_grid_buf, z_grid.data(), z_grid.size() * 4u);
        cmd->writeBuffer(p.scar_cluster_grid_buf, z_grid.data(), z_grid.size() * 4u);
        uint32_t z4[4] = { 0u, 0u, 0u, 0u };
        cmd->writeBuffer(p.gpu_light_count_buf, z4, sizeof(z4));
        cmd->close();
        ctx.device->executeCommandList(cmd);
        ++sc.deferred_release.wait_for_idle_avoided;
    }

    // 6. Create Dual SM 6.6 Shaders (DXIL on DX12, Vulkan 1.3 SPIR-V on Vulkan)
    auto mk_cs = [&](const unsigned char *dxil, size_t dsz, const unsigned char *spv, size_t ssz, const char *entry) {
        return create_dual_shader(ctx, nvrhi::ShaderType::Compute, entry, dxil, dsz, spv, ssz);
    };
    auto mk_vs = [&](const unsigned char *dxil, size_t dsz, const unsigned char *spv, size_t ssz, const char *entry) {
        return create_dual_shader(ctx, nvrhi::ShaderType::Vertex, entry, dxil, dsz, spv, ssz);
    };

    p.cs_vsm_scroll       = mk_cs(g_vsm_scroll_cs, sizeof(g_vsm_scroll_cs), g_vsm_scroll_cs_spv, sizeof(g_vsm_scroll_cs_spv), "cs_vsm_scroll_invalidate");
    p.cs_vsm_mark         = mk_cs(g_vsm_mark_cs,   sizeof(g_vsm_mark_cs),   g_vsm_mark_cs_spv,   sizeof(g_vsm_mark_cs_spv),   "cs_vsm_mark_pages");
    p.cs_vsm_alloc        = mk_cs(g_vsm_alloc_cs,  sizeof(g_vsm_alloc_cs),  g_vsm_alloc_cs_spv,  sizeof(g_vsm_alloc_cs_spv),  "cs_vsm_alloc_pages");
    p.cs_vsm_args         = mk_cs(g_vsm_args_cs, sizeof(g_vsm_args_cs), g_vsm_args_cs_spv, sizeof(g_vsm_args_cs_spv), "cs_vsm_build_indirect_args");
    p.cs_vsm_build        = mk_cs(g_vsm_build_cs,  sizeof(g_vsm_build_cs),  g_vsm_build_cs_spv,  sizeof(g_vsm_build_cs_spv),  "cs_vsm_build_draws");
    p.cs_mdi_pack_indexed = mk_cs(g_mdi_pack_indexed_cs, sizeof(g_mdi_pack_indexed_cs), g_mdi_pack_indexed_cs_spv, sizeof(g_mdi_pack_indexed_cs_spv), "cs_mdi_pack_indexed");
    p.vs_vsm_clear        = mk_vs(g_vsm_clear_vs,  sizeof(g_vsm_clear_vs),  g_vsm_clear_vs_spv,  sizeof(g_vsm_clear_vs_spv),  "vs_vsm_clear_tile");
    p.vs_vsm_clear_static = mk_vs(g_vsm_clear_static_vs, sizeof(g_vsm_clear_static_vs), g_vsm_clear_static_vs_spv, sizeof(g_vsm_clear_static_vs_spv), "vs_vsm_clear_static_tile");
    p.ps_vsm_copy_static  = create_dual_shader(ctx, nvrhi::ShaderType::Pixel, "ps_vsm_copy_static", g_vsm_copy_static_ps, sizeof(g_vsm_copy_static_ps), g_vsm_copy_static_ps_spv, sizeof(g_vsm_copy_static_ps_spv));
    p.vs_vsm_rigid    = mk_vs(g_vsm_rigid_vs,  sizeof(g_vsm_rigid_vs),  g_vsm_rigid_vs_spv,  sizeof(g_vsm_rigid_vs_spv),  "vs_vsm_rigid");
    p.vs_vsm_skinned  = mk_vs(g_vsm_skinned_vs,sizeof(g_vsm_skinned_vs),g_vsm_skinned_vs_spv,sizeof(g_vsm_skinned_vs_spv),"vs_vsm_skinned");
    p.vs_vsm_pbr      = mk_vs(g_vsm_pbr_vs,    sizeof(g_vsm_pbr_vs),    g_vsm_pbr_vs_spv,    sizeof(g_vsm_pbr_vs_spv),    "vs_vsm_pbr");
    p.vs_zpre_rigid   = mk_vs(g_zpre_rigid_vs, sizeof(g_zpre_rigid_vs), g_zpre_rigid_vs_spv, sizeof(g_zpre_rigid_vs_spv), "vs_zpre_rigid");
    p.vs_zpre_skinned = mk_vs(g_zpre_skinned_vs,sizeof(g_zpre_skinned_vs),g_zpre_skinned_vs_spv,sizeof(g_zpre_skinned_vs_spv),"vs_zpre_skinned");
    p.vs_zpre_pbr     = mk_vs(g_zpre_pbr_vs,   sizeof(g_zpre_pbr_vs),   g_zpre_pbr_vs_spv,   sizeof(g_zpre_pbr_vs_spv),   "vs_zpre_pbr");

    p.cs_cluster_aabb     = mk_cs(g_cluster_aabb_cs,       sizeof(g_cluster_aabb_cs),       g_cluster_aabb_cs_spv,       sizeof(g_cluster_aabb_cs_spv),       "cs_cluster_build_aabb");
    p.cs_cluster_cull     = mk_cs(g_cluster_cull_cs,       sizeof(g_cluster_cull_cs),       g_cluster_cull_cs_spv,       sizeof(g_cluster_cull_cs_spv),       "cs_cluster_cull_lights");
    p.cs_cluster_scars    = mk_cs(g_cluster_cull_scars_cs, sizeof(g_cluster_cull_scars_cs), g_cluster_cull_scars_cs_spv, sizeof(g_cluster_cull_scars_cs_spv), "cs_cluster_cull_scars");
    p.cs_emit_bolt_lights = mk_cs(g_emit_bolt_lights_cs,   sizeof(g_emit_bolt_lights_cs),   g_emit_bolt_lights_cs_spv,   sizeof(g_emit_bolt_lights_cs_spv),   "cs_emit_bolt_lights");

    p.cs_gi_clear      = mk_cs(g_gi_clear_cs,      sizeof(g_gi_clear_cs),      g_gi_clear_cs_spv,      sizeof(g_gi_clear_cs_spv),      "cs_gi_clear");
    p.cs_gi_splat_inst = mk_cs(g_gi_splat_inst_cs, sizeof(g_gi_splat_inst_cs), g_gi_splat_inst_cs_spv, sizeof(g_gi_splat_inst_cs_spv), "cs_gi_splat_instances");
    p.cs_gi_splat_lgt  = mk_cs(g_gi_splat_lgt_cs,  sizeof(g_gi_splat_lgt_cs),  g_gi_splat_lgt_cs_spv,  sizeof(g_gi_splat_lgt_cs_spv),  "cs_gi_splat_lights");
    p.cs_gi_prop       = mk_cs(g_gi_prop_cs,       sizeof(g_gi_prop_cs),       g_gi_prop_cs_spv,       sizeof(g_gi_prop_cs_spv),       "cs_gi_propagate");

    p.cs_froxel_inject = mk_cs(g_froxel_inject_cs, sizeof(g_froxel_inject_cs), g_froxel_inject_cs_spv, sizeof(g_froxel_inject_cs_spv), "cs_froxel_inject");
    p.cs_froxel_int    = mk_cs(g_froxel_int_cs,    sizeof(g_froxel_int_cs),    g_froxel_int_cs_spv,    sizeof(g_froxel_int_cs_spv),    "cs_froxel_integrate");
    p.cs_vol_apply     = mk_cs(g_vol_apply_cs,     sizeof(g_vol_apply_cs),     g_vol_apply_cs_spv,     sizeof(g_vol_apply_cs_spv),     "cs_volumetric_apply");

    p.cs_smoke_advect  = mk_cs(g_smoke_advect_cs, sizeof(g_smoke_advect_cs), g_smoke_advect_cs_spv, sizeof(g_smoke_advect_cs_spv), "cs_smoke_advect");
    p.cs_smoke_div     = mk_cs(g_smoke_div_cs,    sizeof(g_smoke_div_cs),    g_smoke_div_cs_spv,    sizeof(g_smoke_div_cs_spv),    "cs_smoke_divergence");
    p.cs_smoke_jacobi  = mk_cs(g_smoke_jacobi_cs, sizeof(g_smoke_jacobi_cs), g_smoke_jacobi_cs_spv, sizeof(g_smoke_jacobi_cs_spv), "cs_smoke_jacobi");
    p.cs_smoke_proj    = mk_cs(g_smoke_proj_cs,   sizeof(g_smoke_proj_cs),   g_smoke_proj_cs_spv,   sizeof(g_smoke_proj_cs_spv),   "cs_smoke_project");
    p.cs_smoke_comp    = mk_cs(g_smoke_comp_cs,   sizeof(g_smoke_comp_cs),   g_smoke_comp_cs_spv,   sizeof(g_smoke_comp_cs_spv),   "cs_smoke_composite");

    if (!p.cs_vsm_scroll || !p.cs_vsm_mark || !p.cs_vsm_alloc || !p.cs_vsm_args || !p.cs_vsm_build ||
        !p.vs_vsm_clear || !p.vs_vsm_rigid || !p.vs_vsm_skinned || !p.vs_vsm_pbr ||
        !p.vs_zpre_rigid || !p.vs_zpre_skinned || !p.vs_zpre_pbr ||
        !p.cs_cluster_aabb || !p.cs_cluster_cull || !p.cs_cluster_scars ||
        !p.cs_gi_clear || !p.cs_gi_splat_inst || !p.cs_gi_splat_lgt || !p.cs_gi_prop ||
        !p.cs_froxel_inject || !p.cs_froxel_int || !p.cs_vol_apply) {
        return false;
    }

    // 7. Create Binding Layouts & Compute/Graphics Pipelines
    {
        nvrhi::BindingLayoutDesc ld;
        ld.setVisibility(nvrhi::ShaderType::Compute)
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(2))
          .addItem(nvrhi::BindingLayoutItem::Texture_SRV(0))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1))
          .addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        p.bl_vsm_scroll = ctx.device->createBindingLayout(ld);
        p.pso_vsm_scroll = ctx.device->createComputePipeline(nvrhi::ComputePipelineDesc().setComputeShader(p.cs_vsm_scroll).addBindingLayout(p.bl_vsm_scroll));
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.setVisibility(nvrhi::ShaderType::Compute)
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0))
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(2))
          .addItem(nvrhi::BindingLayoutItem::Texture_SRV(2))
          .addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        p.bl_vsm_mark = ctx.device->createBindingLayout(ld);
    }
    ParallelPsoBatch p4_pso;
    p4_pso.reserve(28u);
    auto p4_add_cs = [&](nvrhi::ComputePipelineHandle &dst, nvrhi::IShader *cs, nvrhi::IBindingLayout *bl) {
        if (!cs || !bl) return;
        nvrhi::ComputePipelineDesc cpd;
        cpd.setComputeShader(cs).addBindingLayout(bl);
        p4_pso.add([&ctx, &dst, cpd]() { dst = ctx.device->createComputePipeline(cpd); });
    };
    auto p4_add_gfx = [&](nvrhi::GraphicsPipelineHandle &dst, nvrhi::GraphicsPipelineDesc gpd, const nvrhi::FramebufferInfo &fbi) {
        p4_pso.add([&ctx, &dst, gpd, fbi]() { dst = ctx.device->createGraphicsPipeline(gpd, fbi); });
    };
    p4_add_cs(p.pso_vsm_mark, p.cs_vsm_mark, p.bl_vsm_mark);
    {
        nvrhi::BindingLayoutDesc ld;
        ld.setVisibility(nvrhi::ShaderType::Compute)
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(2))
          .addItem(nvrhi::BindingLayoutItem::Texture_UAV(0))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(1))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(2))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(3));
        p.bl_vsm_alloc = ctx.device->createBindingLayout(ld);
        p4_add_cs(p.pso_vsm_alloc, p.cs_vsm_alloc, p.bl_vsm_alloc);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.setVisibility(nvrhi::ShaderType::Compute)
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0))
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(2))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(6))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(6));
        p.bl_vsm_args = ctx.device->createBindingLayout(ld);
        p4_add_cs(p.pso_vsm_args, p.cs_vsm_args, p.bl_vsm_args);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.setVisibility(nvrhi::ShaderType::Compute)
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0))
          .addItem(nvrhi::BindingLayoutItem::PushConstants(1, sizeof(uint32_t)))
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(2))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(3))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(4))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(5))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(6))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(7))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(11))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(4))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(5));
        p.bl_vsm_build = ctx.device->createBindingLayout(ld);
        p4_add_cs(p.pso_vsm_build, p.cs_vsm_build, p.bl_vsm_build);
    }
    if (p.cs_mdi_pack_indexed) {
        nvrhi::BindingLayoutDesc ld;
        ld.setVisibility(nvrhi::ShaderType::Compute)
          .addItem(nvrhi::BindingLayoutItem::PushConstants(0, 16u))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(2))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(1))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(2));
        p.bl_vsm_mdi_pack = ctx.device->createBindingLayout(ld);
        p4_add_cs(p.pso_vsm_mdi_pack, p.cs_mdi_pack_indexed, p.bl_vsm_mdi_pack);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.setVisibility(nvrhi::ShaderType::Vertex)
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(5));
        p.bl_vsm_clear = ctx.device->createBindingLayout(ld);
        nvrhi::GraphicsPipelineDesc gpd;
        gpd.VS = p.vs_vsm_clear;
        gpd.primType = nvrhi::PrimitiveType::TriangleList;
        gpd.bindingLayouts = { p.bl_vsm_clear };
        gpd.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
        gpd.renderState.depthStencilState.depthTestEnable = true;
        gpd.renderState.depthStencilState.depthWriteEnable = true;
        gpd.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::Always;
        p4_add_gfx(p.pso_vsm_clear, gpd, p.vsm_phys_fb->getFramebufferInfo());

        if (p.vs_vsm_clear_static) {
            gpd.VS = p.vs_vsm_clear_static;
            p4_add_gfx(p.pso_vsm_clear_static, gpd, p.vsm_static_fb->getFramebufferInfo());
        }
        if (p.ps_vsm_copy_static) {
            nvrhi::BindingLayoutDesc cld;
            cld.setVisibility(nvrhi::ShaderType::AllGraphics)
               .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(5))
               .addItem(nvrhi::BindingLayoutItem::Texture_SRV(12));
            p.bl_vsm_copy_static = ctx.device->createBindingLayout(cld);
            nvrhi::GraphicsPipelineDesc cgpd = gpd;
            cgpd.VS = p.vs_vsm_clear;
            cgpd.PS = p.ps_vsm_copy_static;
            cgpd.bindingLayouts = { p.bl_vsm_copy_static };
            p4_add_gfx(p.pso_vsm_copy_static, cgpd, p.vsm_phys_fb->getFramebufferInfo());
        }
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.setVisibility(nvrhi::ShaderType::Vertex)
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0))
          .addItem(nvrhi::BindingLayoutItem::PushConstants(1, sizeof(uint32_t)))
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(2))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(3))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(5))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(7))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(8))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(9))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(11));
        p.bl_vsm_rast = ctx.device->createBindingLayout(ld);

        auto add_vsm_pso = [&](nvrhi::GraphicsPipelineHandle &dst, nvrhi::IShader *vs, nvrhi::IInputLayout *il) {
            nvrhi::GraphicsPipelineDesc gpd;
            gpd.VS = vs;
            gpd.inputLayout = il;
            gpd.primType = nvrhi::PrimitiveType::TriangleList;
            gpd.bindingLayouts = { p.bl_vsm_rast };
            gpd.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
            gpd.renderState.rasterState.depthBias = 16;
            gpd.renderState.rasterState.slopeScaledDepthBias = 1.6f;
            gpd.renderState.depthStencilState.depthTestEnable = true;
            gpd.renderState.depthStencilState.depthWriteEnable = true;
            gpd.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::LessOrEqual;
            p4_add_gfx(dst, gpd, p.vsm_phys_fb->getFramebufferInfo());
        };
        add_vsm_pso(p.pso_vsm_rigid,   p.vs_vsm_rigid,   sc.il_rigid);
        add_vsm_pso(p.pso_vsm_skinned, p.vs_vsm_skinned, sc.il_skinned);
        add_vsm_pso(p.pso_vsm_pbr,     p.vs_vsm_pbr,     sc.il_pbr_ext);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.setVisibility(nvrhi::ShaderType::Vertex)
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0))
          .addItem(nvrhi::BindingLayoutItem::PushConstants(1, sizeof(uint32_t)))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(3))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(7))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(8))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(10));
        p.bl_zpre = ctx.device->createBindingLayout(ld);
    }

    // Clustered Forward+ Layouts & Pipelines
    {
        nvrhi::BindingLayoutDesc ld;
        ld.setVisibility(nvrhi::ShaderType::Compute)
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0))
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(2))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        p.bl_cluster_aabb = ctx.device->createBindingLayout(ld);
        p4_add_cs(p.pso_cluster_aabb, p.cs_cluster_aabb, p.bl_cluster_aabb);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.setVisibility(nvrhi::ShaderType::Compute)
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(2))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(1))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(2));
        p.bl_cluster_cull = ctx.device->createBindingLayout(ld);
        p4_add_cs(p.pso_cluster_cull,  p.cs_cluster_cull,  p.bl_cluster_cull);
        p4_add_cs(p.pso_cluster_scars, p.cs_cluster_scars, p.bl_cluster_cull);
    }
    if (p.cs_emit_bolt_lights) {
        nvrhi::BindingLayoutDesc ld;
        ld.setVisibility(nvrhi::ShaderType::Compute)
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0))
          .addItem(nvrhi::BindingLayoutItem::PushConstants(1, 16u))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(3))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(3))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(4));
        p.bl_emit_bolt_lights = ctx.device->createBindingLayout(ld);
        p4_add_cs(p.pso_emit_bolt_lights, p.cs_emit_bolt_lights, p.bl_emit_bolt_lights);
    }

    // Brixel GI Layouts & Pipelines
    {
        nvrhi::BindingLayoutDesc ld;
        ld.setVisibility(nvrhi::ShaderType::Compute)
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        p.bl_gi_clear = ctx.device->createBindingLayout(ld);
        p4_add_cs(p.pso_gi_clear, p.cs_gi_clear, p.bl_gi_clear);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.setVisibility(nvrhi::ShaderType::Compute)
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0))
          .addItem(nvrhi::BindingLayoutItem::PushConstants(1, sizeof(uint32_t)))
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(2))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(2))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        p.bl_gi_splat_inst = ctx.device->createBindingLayout(ld);
        p4_add_cs(p.pso_gi_splat_inst, p.cs_gi_splat_inst, p.bl_gi_splat_inst);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.setVisibility(nvrhi::ShaderType::Compute)
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0))
          .addItem(nvrhi::BindingLayoutItem::PushConstants(1, sizeof(uint32_t)))
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(2))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(3))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        p.bl_gi_splat_lgt = ctx.device->createBindingLayout(ld);
        p4_add_cs(p.pso_gi_splat_lgt, p.cs_gi_splat_lgt, p.bl_gi_splat_lgt);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.setVisibility(nvrhi::ShaderType::Compute)
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0))
          .addItem(nvrhi::BindingLayoutItem::PushConstants(1, sizeof(uint32_t)))
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(2))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(4))
          .addItem(nvrhi::BindingLayoutItem::Texture_SRV(5))
          .addItem(nvrhi::BindingLayoutItem::Texture_SRV(6))
          .addItem(nvrhi::BindingLayoutItem::Sampler(0))
          .addItem(nvrhi::BindingLayoutItem::Texture_UAV(1));
        p.bl_gi_prop = ctx.device->createBindingLayout(ld);
        p4_add_cs(p.pso_gi_prop, p.cs_gi_prop, p.bl_gi_prop);
    }

    // Froxel Volumetrics Layouts & Pipelines (with 4-domain Navier-Stokes smoke injection at b3, t12..t15)
    {
        nvrhi::BindingLayoutDesc ld;
        ld.setVisibility(nvrhi::ShaderType::Compute)
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0))
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(2))
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(3))
          .addItem(nvrhi::BindingLayoutItem::Texture_SRV(0))
          .addItem(nvrhi::BindingLayoutItem::Texture_SRV(1))
          .addItem(nvrhi::BindingLayoutItem::Texture_SRV(2))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(3))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(4))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(5))
          .addItem(nvrhi::BindingLayoutItem::Texture_SRV(6))
          .addItem(nvrhi::BindingLayoutItem::Texture_SRV(7))
          .addItem(nvrhi::BindingLayoutItem::Texture_SRV(8))
          .addItem(nvrhi::BindingLayoutItem::Texture_SRV(12))
          .addItem(nvrhi::BindingLayoutItem::Texture_SRV(13))
          .addItem(nvrhi::BindingLayoutItem::Texture_SRV(14))
          .addItem(nvrhi::BindingLayoutItem::Texture_SRV(15))
          .addItem(nvrhi::BindingLayoutItem::Sampler(0))
          .addItem(nvrhi::BindingLayoutItem::Sampler(1))
          .addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        p.bl_froxel_inject = ctx.device->createBindingLayout(ld);
        p4_add_cs(p.pso_froxel_inject, p.cs_froxel_inject, p.bl_froxel_inject);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.setVisibility(nvrhi::ShaderType::Compute)
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(2))
          .addItem(nvrhi::BindingLayoutItem::Texture_SRV(9))
          .addItem(nvrhi::BindingLayoutItem::Texture_UAV(1));
        p.bl_froxel_int = ctx.device->createBindingLayout(ld);
        p4_add_cs(p.pso_froxel_int, p.cs_froxel_int, p.bl_froxel_int);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.setVisibility(nvrhi::ShaderType::Compute)
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0))
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(2))
          .addItem(nvrhi::BindingLayoutItem::Texture_SRV(10))
          .addItem(nvrhi::BindingLayoutItem::Texture_SRV(11))
          .addItem(nvrhi::BindingLayoutItem::Sampler(1))
          .addItem(nvrhi::BindingLayoutItem::Texture_UAV(2));
        p.bl_vol_apply = ctx.device->createBindingLayout(ld);
        p4_add_cs(p.pso_vol_apply, p.cs_vol_apply, p.bl_vol_apply);
    }

    // D4: 3D Navier-Stokes Fluid Smoke Layouts & Pipelines
    if (p.cs_smoke_advect && p.cs_smoke_div && p.cs_smoke_jacobi && p.cs_smoke_proj && p.cs_smoke_comp) {
        p.bl_smoke_advect = ctx.device->createBindingLayout(nvrhi::BindingLayoutDesc()
            .setVisibility(nvrhi::ShaderType::Compute)
            .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0))
            .addItem(nvrhi::BindingLayoutItem::PushConstants(1, sizeof(Phase4State::SmokePush)))
            .addItem(nvrhi::BindingLayoutItem::Texture_SRV(0))
            .addItem(nvrhi::BindingLayoutItem::Texture_SRV(1))
            .addItem(nvrhi::BindingLayoutItem::Sampler(0))
            .addItem(nvrhi::BindingLayoutItem::Texture_UAV(0))
            .addItem(nvrhi::BindingLayoutItem::Texture_UAV(1)));
        p4_add_cs(p.pso_smoke_advect, p.cs_smoke_advect, p.bl_smoke_advect);

        p.bl_smoke_div = ctx.device->createBindingLayout(nvrhi::BindingLayoutDesc()
            .setVisibility(nvrhi::ShaderType::Compute)
            .addItem(nvrhi::BindingLayoutItem::Texture_SRV(0))
            .addItem(nvrhi::BindingLayoutItem::Texture_UAV(2))
            .addItem(nvrhi::BindingLayoutItem::Texture_UAV(3)));
        p4_add_cs(p.pso_smoke_div, p.cs_smoke_div, p.bl_smoke_div);

        p.bl_smoke_jacobi = ctx.device->createBindingLayout(nvrhi::BindingLayoutDesc()
            .setVisibility(nvrhi::ShaderType::Compute)
            .addItem(nvrhi::BindingLayoutItem::Texture_SRV(2))
            .addItem(nvrhi::BindingLayoutItem::Texture_SRV(3))
            .addItem(nvrhi::BindingLayoutItem::Texture_UAV(3)));
        p4_add_cs(p.pso_smoke_jacobi, p.cs_smoke_jacobi, p.bl_smoke_jacobi);

        p.bl_smoke_proj = ctx.device->createBindingLayout(nvrhi::BindingLayoutDesc()
            .setVisibility(nvrhi::ShaderType::Compute)
            .addItem(nvrhi::BindingLayoutItem::Texture_SRV(0))
            .addItem(nvrhi::BindingLayoutItem::Texture_SRV(3))
            .addItem(nvrhi::BindingLayoutItem::Texture_UAV(0)));
        p4_add_cs(p.pso_smoke_proj, p.cs_smoke_proj, p.bl_smoke_proj);

        p.bl_smoke_comp = ctx.device->createBindingLayout(nvrhi::BindingLayoutDesc()
            .setVisibility(nvrhi::ShaderType::Compute)
            .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0))
            .addItem(nvrhi::BindingLayoutItem::PushConstants(1, sizeof(Phase4State::SmokePush)))
            .addItem(nvrhi::BindingLayoutItem::Texture_SRV(1))
            .addItem(nvrhi::BindingLayoutItem::Texture_SRV(4))
            .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(5))
            .addItem(nvrhi::BindingLayoutItem::Sampler(0))
            .addItem(nvrhi::BindingLayoutItem::Texture_UAV(4)));
        p4_add_cs(p.pso_smoke_comp, p.cs_smoke_comp, p.bl_smoke_comp);
    }

    p4_pso.run(ctx.caps.backend_id == TR_RHI_BACKEND_D3D12);
    if (!p.pso_vsm_args) return false;

    if (p.cs_smoke_advect && p.cs_smoke_div && p.cs_smoke_jacobi && p.cs_smoke_proj && p.cs_smoke_comp) {

        for (uint32_t d = 0u; d < Phase4State::kSmokeDomains; ++d) {
            auto &dom = p.smoke_domains[d];
            // Canonical read/write pattern: copy [0]->[1], advect reads [1] & writes [0], proj writes vel[0]
            dom.bs_advect = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
                .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
                .addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(Phase4State::SmokePush)))
                .addItem(nvrhi::BindingSetItem::Texture_SRV(0, dom.vel_tex[1]))
                .addItem(nvrhi::BindingSetItem::Texture_SRV(1, dom.den_tex[1]))
                .addItem(nvrhi::BindingSetItem::Sampler(0, sc.pbr_clamp_sampler))
                .addItem(nvrhi::BindingSetItem::Texture_UAV(0, p.smoke_vel_tmp))
                .addItem(nvrhi::BindingSetItem::Texture_UAV(1, dom.den_tex[0])),
                p.bl_smoke_advect);
            dom.bs_proj = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
                .addItem(nvrhi::BindingSetItem::Texture_SRV(0, p.smoke_vel_tmp))
                .addItem(nvrhi::BindingSetItem::Texture_SRV(3, p.smoke_pres_tex[0]))
                .addItem(nvrhi::BindingSetItem::Texture_UAV(0, dom.vel_tex[0])),
                p.bl_smoke_proj);
        }
        for (int i = 0; i < 2; ++i) {
            int nxt = i ^ 1;
            p.bs_smoke_jacobi[i] = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
                .addItem(nvrhi::BindingSetItem::Texture_SRV(2, p.smoke_div_tex))
                .addItem(nvrhi::BindingSetItem::Texture_SRV(3, p.smoke_pres_tex[i]))
                .addItem(nvrhi::BindingSetItem::Texture_UAV(3, p.smoke_pres_tex[nxt])),
                p.bl_smoke_jacobi);
        }
        p.bs_smoke_div = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
            .addItem(nvrhi::BindingSetItem::Texture_SRV(0, p.smoke_vel_tmp))
            .addItem(nvrhi::BindingSetItem::Texture_UAV(2, p.smoke_div_tex))
            .addItem(nvrhi::BindingSetItem::Texture_UAV(3, p.smoke_pres_tex[0])),
            p.bl_smoke_div);
    }

    // 8. Static (resolution-independent) Binding Sets
    for (int i = 0; i < 2; ++i) {
        int prev = i ^ 1;
        p.bs_vsm_scroll[i] = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
            .addItem(nvrhi::BindingSetItem::ConstantBuffer(2, p.lighting_cb))
            .addItem(nvrhi::BindingSetItem::Texture_SRV(0, p.vsm_page_table[prev]))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, p.vsm_moving_buf))
            .addItem(nvrhi::BindingSetItem::Texture_UAV(0, p.vsm_page_table[i])),
            p.bl_vsm_scroll);

        p.bs_vsm_alloc[i] = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
            .addItem(nvrhi::BindingSetItem::ConstantBuffer(2, p.lighting_cb))
            .addItem(nvrhi::BindingSetItem::Texture_UAV(0, p.vsm_page_table[i]))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(1, p.vsm_counters_buf))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(2, p.vsm_dirty_buf))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(3, p.vsm_phys_owner_buf)),
            p.bl_vsm_alloc);

        p.bs_froxel_int[i] = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
            .addItem(nvrhi::BindingSetItem::ConstantBuffer(2, p.lighting_cb))
            .addItem(nvrhi::BindingSetItem::Texture_SRV(9, p.froxel_scat_tex[i]))
            .addItem(nvrhi::BindingSetItem::Texture_UAV(1, p.froxel_int_tex)),
            p.bl_froxel_int);
    }

    p.bs_vsm_args = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
        .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
        .addItem(nvrhi::BindingSetItem::ConstantBuffer(2, p.lighting_cb))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(6, p.vsm_counters_buf))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(6, p.vsm_work_args)), p.bl_vsm_args);
    if (!p.bs_vsm_args) return false;
    for (auto &table : p.vsm_tables) {
        table.build = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
            .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
            .addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(uint32_t)))
            .addItem(nvrhi::BindingSetItem::ConstantBuffer(2, p.lighting_cb))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(3, sc.instance_buf))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(4, sc.cull_mesh_meta_buf))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(5, p.vsm_dirty_buf))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(6, p.vsm_counters_buf))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(7, sc.draw_meta_buf))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(11, table.slices_buf))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(4, p.vsm_pairs_buf))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(5, p.vsm_indirect_buf)), p.bl_vsm_build);
        if (p.bl_vsm_mdi_pack) {
            table.pack = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
                .addItem(nvrhi::BindingSetItem::PushConstants(0, 16u))
                .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, table.entries_buf))
                .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(2, p.vsm_indirect_buf))
                .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(1, p.vsm_mdi_counts_buf))
                .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(2, p.vsm_mdi_args_buf)), p.bl_vsm_mdi_pack);
        }
        table.raster = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
            .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
            .addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(uint32_t)))
            .addItem(nvrhi::BindingSetItem::ConstantBuffer(2, p.lighting_cb))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(3, sc.instance_buf))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(5, p.vsm_dirty_buf))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(7, sc.draw_meta_buf))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(8, sc.skin_mats_buf))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(9, p.vsm_pairs_buf))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(11, table.slices_buf)), p.bl_vsm_rast);
        if (!table.build || !table.raster) return false;
    }

    p.bs_vsm_clear = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(5, p.vsm_dirty_buf)), p.bl_vsm_clear);

    if (p.bl_vsm_copy_static) {
        p.bs_vsm_copy_static = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(5, p.vsm_dirty_buf))
            .addItem(nvrhi::BindingSetItem::Texture_SRV(12, p.vsm_static_atlas, depth_srv_format(ctx))),
            p.bl_vsm_copy_static);
    }

    p.bs_zpre = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
        .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
        .addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(uint32_t)))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(3, sc.instance_buf))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(7, sc.draw_meta_buf))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(8, sc.skin_mats_buf))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(10, sc.visible_idx_buf)),
        p.bl_zpre);

    p.bs_cluster_aabb = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
        .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
        .addItem(nvrhi::BindingSetItem::ConstantBuffer(2, p.lighting_cb))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, p.cluster_aabb_buf)),
        p.bl_cluster_aabb);

    p.bs_cluster_cull = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
        .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.lights_buf))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, p.cluster_aabb_buf))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(2, p.gpu_light_count_buf))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(1, p.cluster_grid_buf))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(2, p.cluster_indices_buf)),
        p.bl_cluster_cull);

    if (p.bl_emit_bolt_lights) {
        p.bs_emit_bolt_lights = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
            .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
            .addItem(nvrhi::BindingSetItem::PushConstants(1, 16u))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(3, sc.vfx_buf))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(3, sc.lights_buf))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(4, p.gpu_light_count_buf)),
            p.bl_emit_bolt_lights);
    }

    p.bs_gi_clear = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, p.gi_accum_buf)),
        p.bl_gi_clear);

    p.bs_gi_splat_inst = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
        .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
        .addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(uint32_t)))
        .addItem(nvrhi::BindingSetItem::ConstantBuffer(2, p.lighting_cb))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.instance_buf))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sc.cull_mesh_meta_buf))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(2, sc.draw_meta_buf))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, p.gi_accum_buf)),
        p.bl_gi_splat_inst);

    p.bs_gi_splat_lgt = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
        .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
        .addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(uint32_t)))
        .addItem(nvrhi::BindingSetItem::ConstantBuffer(2, p.lighting_cb))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(3, sc.lights_buf))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, p.gi_accum_buf)),
        p.bl_gi_splat_lgt);

    for (int c = 0; c < 2; ++c) {
        for (int w = 0; w < 2; ++w) {
            p.bs_gi_prop[c][w] = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
                .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
                .addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(uint32_t)))
                .addItem(nvrhi::BindingSetItem::ConstantBuffer(2, p.lighting_cb))
                .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(4, p.gi_accum_buf))
                .addItem(nvrhi::BindingSetItem::Texture_SRV(5, p.gi_rad_tex[c][w ^ 1]))
                .addItem(nvrhi::BindingSetItem::Texture_SRV(6, sc.env_pmrem))
                .addItem(nvrhi::BindingSetItem::Sampler(0, sc.pbr_clamp_sampler))
                .addItem(nvrhi::BindingSetItem::Texture_UAV(1, p.gi_rad_tex[c][w])),
                p.bl_gi_prop);
        }
    }

    for (int vp = 0; vp < 2; ++vp) {
        for (int gi = 0; gi < 2; ++gi) {
            for (int fw = 0; fw < 2; ++fw) {
                p.bs_froxel_inject[vp][gi][fw] = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
                    .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
                    .addItem(nvrhi::BindingSetItem::ConstantBuffer(2, p.lighting_cb))
                    .addItem(nvrhi::BindingSetItem::ConstantBuffer(3, p.smoke_domains_cb))
                    .addItem(nvrhi::BindingSetItem::Texture_SRV(0, p.vsm_phys_atlas, depth_srv_format(ctx)))
                    .addItem(nvrhi::BindingSetItem::Texture_SRV(1, p.vsm_page_table[vp]))
                    .addItem(nvrhi::BindingSetItem::Texture_SRV(2, sc.shadow_tex, depth_srv_format(ctx)))
                    .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(3, sc.lights_buf))
                    .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(4, p.cluster_grid_buf))
                    .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(5, p.cluster_indices_buf))
                    .addItem(nvrhi::BindingSetItem::Texture_SRV(6, p.gi_rad_tex[0][gi]))
                    .addItem(nvrhi::BindingSetItem::Texture_SRV(7, p.gi_rad_tex[1][gi]))
                    .addItem(nvrhi::BindingSetItem::Texture_SRV(8, p.froxel_scat_tex[fw ^ 1]))
                    .addItem(nvrhi::BindingSetItem::Texture_SRV(12, p.smoke_domains[0].den_tex[0]))
                    .addItem(nvrhi::BindingSetItem::Texture_SRV(13, p.smoke_domains[1].den_tex[0]))
                    .addItem(nvrhi::BindingSetItem::Texture_SRV(14, p.smoke_domains[2].den_tex[0]))
                    .addItem(nvrhi::BindingSetItem::Texture_SRV(15, p.smoke_domains[3].den_tex[0]))
                    .addItem(nvrhi::BindingSetItem::Sampler(0, sc.shadow_sampler))
                    .addItem(nvrhi::BindingSetItem::Sampler(1, sc.pbr_clamp_sampler))
                    .addItem(nvrhi::BindingSetItem::Texture_UAV(0, p.froxel_scat_tex[fw])),
                    p.bl_froxel_inject);
            }
        }
    }

    return true;
}

bool rebuild_phase4_resolution_bindings(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->p4) return true;
    auto &sc = *ctx.scene;
    auto &p = *sc.p4;

    nvrhi::FramebufferDesc zfbd;
    zfbd.setDepthAttachment(sc.depth_tex);
    p.zpre_fb = ctx.device->createFramebuffer(zfbd);
    if (!p.zpre_fb) return false;

    auto mk_zpre = [&](nvrhi::IShader *vs, nvrhi::IInputLayout *il) {
        nvrhi::GraphicsPipelineDesc gpd;
        gpd.VS = vs;
        gpd.inputLayout = il;
        gpd.primType = nvrhi::PrimitiveType::TriangleList;
        gpd.bindingLayouts = { p.bl_zpre };
        gpd.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
        gpd.renderState.depthStencilState.depthTestEnable = true;
        gpd.renderState.depthStencilState.depthWriteEnable = true;
        gpd.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::LessOrEqual;
        return ctx.device->createGraphicsPipeline(gpd, p.zpre_fb->getFramebufferInfo());
    };
    if (!p.pso_zpre_rigid) {
        p.pso_zpre_rigid   = mk_zpre(p.vs_zpre_rigid,   sc.il_rigid);
        p.pso_zpre_skinned = mk_zpre(p.vs_zpre_skinned, sc.il_skinned);
        p.pso_zpre_pbr     = mk_zpre(p.vs_zpre_pbr,     sc.il_pbr_ext);
    }
    p.pso_zpre_meshlet_pbr = nullptr;
    p.pso_zpre_meshlet_pbr_ext = nullptr;

    for (int i = 0; i < 2; ++i) {
        p.bs_vsm_mark[i] = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
            .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
            .addItem(nvrhi::BindingSetItem::ConstantBuffer(2, p.lighting_cb))
            .addItem(nvrhi::BindingSetItem::Texture_SRV(2, sc.depth_tex, depth_srv_format(ctx)))
            .addItem(nvrhi::BindingSetItem::Texture_UAV(0, p.vsm_page_table[i])),
            p.bl_vsm_mark);
    }

    p.bs_vol_apply = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
        .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
        .addItem(nvrhi::BindingSetItem::ConstantBuffer(2, p.lighting_cb))
        .addItem(nvrhi::BindingSetItem::Texture_SRV(10, p.froxel_int_tex))
        .addItem(nvrhi::BindingSetItem::Texture_SRV(11, sc.linear_depth_tex))
        .addItem(nvrhi::BindingSetItem::Sampler(1, sc.pbr_clamp_sampler))
        .addItem(nvrhi::BindingSetItem::Texture_UAV(2, sc.hdr_tex)),
        p.bl_vol_apply);

    if (p.bl_smoke_comp) {
        for (uint32_t d = 0u; d < Phase4State::kSmokeDomains; ++d) {
            p.smoke_domains[d].bs_comp = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
                .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
                .addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(Phase4State::SmokePush)))
                .addItem(nvrhi::BindingSetItem::Texture_SRV(1, p.smoke_domains[d].den_tex[0]))
                .addItem(nvrhi::BindingSetItem::Texture_SRV(4, sc.linear_depth_tex))
                .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(5, sc.lights_buf))
                .addItem(nvrhi::BindingSetItem::Sampler(0, sc.pbr_clamp_sampler))
                .addItem(nvrhi::BindingSetItem::Texture_UAV(4, sc.hdr_tex)),
                p.bl_smoke_comp);
        }
    }

    p.vsm_valid = false;
    p.gi_reset_pending = true;
    p.cluster_valid = false;
    p.froxel_valid = false;
    p.cached_lp_valid = false;
    for (uint32_t d = 0u; d < Phase4State::kSmokeDomains; ++d) {
        p.smoke_domains[d].initialized = false;
    }
    return p.bs_vsm_mark[0] && p.bs_vsm_mark[1] && p.bs_vol_apply;
}

void reset_phase4_history(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->p4) return;
    ctx.scene->cached_lp_valid = false;
    ctx.scene->p4->vsm_valid = false;
    ctx.scene->p4->gi_reset_pending = true;
    ctx.scene->p4->cluster_valid = false;
    ctx.scene->p4->froxel_valid = false;
    ctx.scene->p4->cached_lp_valid = false;
    for (uint32_t d = 0u; d < Phase4State::kSmokeDomains; ++d) {
        ctx.scene->p4->smoke_domains[d].initialized = false;
        ctx.scene->p4->smoke_domains[d].cooldown_sec = 0.0f;
    }
}

bool get_phase4_cluster_resources(
    const SceneState &sc,
    nvrhi::IBuffer *&out_lighting_cb,
    nvrhi::IBuffer *&out_cl_grid,
    nvrhi::IBuffer *&out_cl_indices)
{
    if (!sc.p4 || !sc.p4->lighting_cb || !sc.p4->cluster_grid_buf || !sc.p4->cluster_indices_buf) {
        out_lighting_cb = nullptr;
        out_cl_grid = nullptr;
        out_cl_indices = nullptr;
        return false;
    }
    out_lighting_cb = sc.p4->lighting_cb.Get();
    out_cl_grid = sc.p4->cluster_grid_buf.Get();
    out_cl_indices = sc.p4->cluster_indices_buf.Get();
    return true;
}

void shutdown_phase4_lighting(RhiContext &ctx) {
    if (!ctx.scene) return;
    ctx.scene->p4.reset();
}

nvrhi::IBuffer *get_phase4_lighting_cb(const SceneState &sc) {
    return (sc.p4 && sc.p4->lighting_cb) ? sc.p4->lighting_cb.Get() : nullptr;
}

void populate_phase4_scene_layout(nvrhi::BindingLayoutDesc &ld) {
    ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(2))
      .addItem(nvrhi::BindingLayoutItem::Texture_SRV(14))
      .addItem(nvrhi::BindingLayoutItem::Texture_SRV(15))
      .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(16))
      .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(17))
      .addItem(nvrhi::BindingLayoutItem::Texture_SRV(18))
      .addItem(nvrhi::BindingLayoutItem::Texture_SRV(19))
      .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(25))
      .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(26));
}

void populate_phase4_scene_bindings(const RhiContext &ctx, const SceneState &sc, nvrhi::BindingSetDesc &bsd) {
    const auto &p = *sc.p4;
    // Always bind index 0 in scene binding sets; Phase 4 copies active page table / GI cascade cleanly
    // into index 0 whenever ping-pong lands on 1 (or keeps index 0 as the canonical read slot!).
    bsd.addItem(nvrhi::BindingSetItem::ConstantBuffer(2, p.lighting_cb))
       .addItem(nvrhi::BindingSetItem::Texture_SRV(14, p.vsm_phys_atlas, depth_srv_format(ctx)))
       .addItem(nvrhi::BindingSetItem::Texture_SRV(15, p.vsm_page_table[0]))
       .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(16, p.cluster_grid_buf))
       .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(17, p.cluster_indices_buf))
       .addItem(nvrhi::BindingSetItem::Texture_SRV(18, p.gi_rad_tex[0][0]))
       .addItem(nvrhi::BindingSetItem::Texture_SRV(19, p.gi_rad_tex[1][0]))
       .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(25, p.scar_cluster_grid_buf))
       .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(26, p.scar_cluster_indices_buf));
}

void populate_phase4_post_layout(nvrhi::BindingLayoutDesc &ld) {
    ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(2))
      .addItem(nvrhi::BindingLayoutItem::Texture_SRV(6))
      .addItem(nvrhi::BindingLayoutItem::Texture_SRV(7))
      .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(8))
      .addItem(nvrhi::BindingLayoutItem::Texture_SRV(9));
}

void populate_phase4_post_bindings(const SceneState &sc, nvrhi::BindingSetDesc &bsd) {
    const auto &p = *sc.p4;
    bsd.addItem(nvrhi::BindingSetItem::ConstantBuffer(2, p.lighting_cb))
       .addItem(nvrhi::BindingSetItem::Texture_SRV(6, p.froxel_int_tex))
       .addItem(nvrhi::BindingSetItem::Texture_SRV(7, p.gi_rad_tex[0][0]))
       .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(8, p.cluster_grid_buf))
       .addItem(nvrhi::BindingSetItem::Texture_SRV(9, p.vsm_page_table[0]));
}

void prepare_phase4_frame_params(
    RhiContext &ctx,
    const GpuSceneParamsV2 &sp,
    const float unjittered_inv_vp[16],
    bool reset_history,
    GpuLightingParams &out_lp)
{
    auto &sc = *ctx.scene;
    auto &p = *sc.p4;
    std::memset(&out_lp, 0, sizeof(out_lp));

    const float sun_dir[3] = {
        sp.base.sun_dir_intensity[0],
        sp.base.sun_dir_intensity[1],
        sp.base.sun_dir_intensity[2]
    };
    float sun_n[3];
    v3_normalize(sun_dir, sun_n);
    const bool sun_moved = !p.vsm_valid || reset_history ||
        (std::fabs(sun_n[0] - p.prev_sun_dir[0]) +
         std::fabs(sun_n[1] - p.prev_sun_dir[1]) +
         std::fabs(sun_n[2] - p.prev_sun_dir[2]) > 0.002f);

    // Derive camera forward vector from inv_unjittered_vp center ray for tight Battlefront + RTS framing
    const float *m = unjittered_inv_vp;
    float p_far[4] = { m[8] + m[12], m[9] + m[13], m[10] + m[14], m[11] + m[15] };
    float inv_w = (std::fabs(p_far[3]) > 1e-6f) ? (1.0f / p_far[3]) : 1.0f;
    float fwd[3] = {
        p_far[0] * inv_w - sp.base.cam_pos[0],
        p_far[1] * inv_w - sp.base.cam_pos[1],
        p_far[2] * inv_w - sp.base.cam_pos[2]
    };
    v3_normalize(fwd, fwd);

    const bool rts_scale_world = (sp.base.csm_splits[2] > 400.0f);
    float exts[4]   = { 18.0f, 52.0f, 144.0f, 340.0f };
    float z_rng[4]  = { 160.0f, 240.0f, 380.0f, 560.0f };
    float f_push[4] = { 10.0f, 28.0f, 64.0f, 96.0f };
    if (rts_scale_world) {
        const float s0 = std::max(sp.base.csm_splits[0], 180.0f);
        const float s1 = std::max(sp.base.csm_splits[1], s0 * 2.4f);
        const float s2 = std::max(sp.base.csm_splits[2], s1 * 2.4f);
        exts[0]   = s0 * 0.55f;
        exts[1]   = s0 * 1.35f;
        exts[2]   = s1 * 0.95f;
        exts[3]   = s2 * 0.85f;
        for (int c = 0; c < 4; ++c) {
            z_rng[c]  = std::max(1200.0f, exts[c] * 3.2f);
            f_push[c] = s0 * 1.10f;
        }
    }

    int32_t next_ix[TR_RHI_VSM_CLIPMAPS] = {};
    int32_t next_iy[TR_RHI_VSM_CLIPMAPS] = {};
    int32_t next_iz[TR_RHI_VSM_CLIPMAPS] = {};
    bool any_clip_reset = false;
    uint32_t shift_mag = 0u;
    for (uint32_t c = 0u; c < TR_RHI_VSM_CLIPMAPS; ++c) {
        out_lp.vsm_extents[c] = exts[c];
        float focus[3] = {
            sp.base.cam_pos[0] + fwd[0] * f_push[c],
            sp.base.cam_pos[1] + fwd[1] * f_push[c],
            sp.base.cam_pos[2] + fwd[2] * f_push[c]
        };
        build_snapped_vsm_clipmap(sun_n, focus, exts[c], z_rng[c], next_ix[c], next_iy[c], next_iz[c], out_lp.vsm_vp[c]);
        if (std::fabs(exts[c] - p.prev_vsm_ext[c]) > 1e-3f || next_iz[c] != p.prev_vsm_iz[c]) {
            any_clip_reset = true;
        }
        shift_mag += static_cast<uint32_t>(std::abs(next_ix[c] - p.prev_vsm_ix[c]) + std::abs(next_iy[c] - p.prev_vsm_iy[c]));
    }

    const float cam_move =
        std::fabs(sp.base.cam_pos[0] - sp.prev_cam_pos[0]) +
        std::fabs(sp.base.cam_pos[1] - sp.prev_cam_pos[1]) +
        std::fabs(sp.base.cam_pos[2] - sp.prev_cam_pos[2]);
    const float fwd_dot = v3_dot(fwd, p.prev_cam_fwd);
    if (!p.vsm_valid || sun_moved) {
        p.vsm_pool_est = 0u;
    } else if (shift_mag > 0u || cam_move > 0.05f || fwd_dot < 0.9999f) {
        p.vsm_pool_est += std::min<uint32_t>(12u + shift_mag * 20u, 96u);
    }

    // Trigger a clean atomic pool reset well before the 1024-tile monotonic allocator can ever fill
    const bool full_vsm_reset = sun_moved || any_clip_reset || (p.vsm_pool_est >= (TR_RHI_VSM_PHYS_TOTAL - 280u));
    p.vsm_full_reset = full_vsm_reset;
    if (full_vsm_reset) {
        p.vsm_pool_est = 160u;
    }

    for (uint32_t c = 0u; c < TR_RHI_VSM_CLIPMAPS; ++c) {
        if (full_vsm_reset) {
            out_lp.vsm_shift_xy[c][0] = 0;
            out_lp.vsm_shift_xy[c][1] = 0;
            out_lp.vsm_shift_xy[c][2] = 1; // invalidate all pages cleanly in lockstep
        } else {
            out_lp.vsm_shift_xy[c][0] = next_ix[c] - p.prev_vsm_ix[c];
            out_lp.vsm_shift_xy[c][1] = -(next_iy[c] - p.prev_vsm_iy[c]);
            out_lp.vsm_shift_xy[c][2] = 0;
        }
        out_lp.vsm_shift_xy[c][3] = ((next_ix[c] & 0xFFF) << 12) | ((-next_iy[c]) & 0xFFF);
        p.prev_vsm_ix[c] = next_ix[c];
        p.prev_vsm_iy[c] = next_iy[c];
        p.prev_vsm_iz[c] = next_iz[c];
        p.prev_vsm_ext[c] = exts[c];
    }
    p.vsm_need_zprepass = !p.vsm_valid || reset_history || full_vsm_reset || (cam_move > 0.005f) || (fwd_dot < 0.99999f);
    std::memcpy(p.prev_cam_fwd, fwd, sizeof(fwd));
    std::memcpy(p.prev_sun_dir, sun_n, sizeof(sun_n));

    const bool split_enabled = (sc.phase11_cfg.vsm_static_split != 0u);

    // 2-Cascade Brixel GI snapped camera-centered world origins
    const float gi_vs0 = rts_scale_world ? 8.0f : 2.0f;
    const float gi_vs1 = rts_scale_world ? 28.0f : 8.0f;
    const float gi_fwd = rts_scale_world ? std::max(sp.base.csm_splits[0], 180.0f) * 1.05f : 14.0f;
    float gi_c0[3] = {
        sp.base.cam_pos[0] + fwd[0] * gi_fwd,
        sp.base.cam_pos[1] + fwd[1] * (rts_scale_world ? gi_fwd : 8.0f),
        sp.base.cam_pos[2] + fwd[2] * gi_fwd
    };
    out_lp.gi_near_origin[0] = std::floor(gi_c0[0] / gi_vs0) * gi_vs0 - gi_vs0 * (TR_RHI_GI_DIM_XZ * 0.5f);
    out_lp.gi_near_origin[1] = std::floor(gi_c0[1] / gi_vs0) * gi_vs0 - gi_vs0 * (TR_RHI_GI_DIM_Y  * 0.5f);
    out_lp.gi_near_origin[2] = std::floor(gi_c0[2] / gi_vs0) * gi_vs0 - gi_vs0 * (TR_RHI_GI_DIM_XZ * 0.5f);
    out_lp.gi_near_origin[3] = gi_vs0;

    out_lp.gi_far_origin[0] = std::floor(gi_c0[0] / gi_vs1) * gi_vs1 - gi_vs1 * (TR_RHI_GI_DIM_XZ * 0.5f);
    out_lp.gi_far_origin[1] = std::floor(gi_c0[1] / gi_vs1) * gi_vs1 - gi_vs1 * (TR_RHI_GI_DIM_Y  * 0.5f);
    out_lp.gi_far_origin[2] = std::floor(gi_c0[2] / gi_vs1) * gi_vs1 - gi_vs1 * (TR_RHI_GI_DIM_XZ * 0.5f);
    out_lp.gi_far_origin[3] = gi_vs1;

    out_lp.gi_params[0] = (sc.lighting_cfg.gi_intensity > 0.001f) ? sc.lighting_cfg.gi_intensity : 1.0f;
    out_lp.gi_params[1] = std::clamp(sc.lighting_cfg.gi_ao_strength, 0.0f, 1.0f);
    out_lp.gi_params[2] = 0.24f;
    out_lp.gi_params[3] = (sc.lighting_cfg.vsm_bias > 0.01f) ? sc.lighting_cfg.vsm_bias : 1.0f;

    out_lp.vol_params[0] = (sc.lighting_cfg.vol_density >= 0.0f) ? sc.lighting_cfg.vol_density : 1.0f;
    out_lp.vol_params[1] = (sc.lighting_cfg.vol_height_falloff > 0.001f) ? sc.lighting_cfg.vol_height_falloff : 0.045f;
    out_lp.vol_params[2] = std::clamp(sc.lighting_cfg.vol_scattering_g, -0.75f, 0.88f);
    out_lp.vol_params[3] = (sc.lighting_cfg.vol_smoke_intensity >= 0.0f) ? sc.lighting_cfg.vol_smoke_intensity : 1.0f;

    out_lp.vol_color[0] = sc.lighting_cfg.vol_color_r;
    out_lp.vol_color[1] = sc.lighting_cfg.vol_color_g;
    out_lp.vol_color[2] = sc.lighting_cfg.vol_color_b;
    out_lp.vol_color[3] = (sc.lighting_cfg.vol_nebula_intensity >= 0.0f) ? sc.lighting_cfg.vol_nebula_intensity : 0.45f;

    const float z_near = std::max(sp.camera_params[0], 0.20f);
    const float z_far  = std::max(sp.camera_params[1], z_near + 10.0f);
    out_lp.cluster_params[0] = z_near;
    out_lp.cluster_params[1] = z_far;
    out_lp.cluster_params[2] = static_cast<float>(TR_RHI_CLUSTER_Z) / std::log(z_far / z_near);
    out_lp.cluster_params[3] = -out_lp.cluster_params[2] * std::log(z_near);

    const size_t n_static_vsm = std::min<size_t>(sc.static_instances_cpu.size(), sc.instance_cap);
    out_lp.lighting_flags[0] = sp.base.feature_flags & (TR_RHI_FEAT_VSM | TR_RHI_FEAT_CLUSTERED_LIGHTS | TR_RHI_FEAT_GI | TR_RHI_FEAT_VOLUMETRICS);
    out_lp.lighting_flags[1] = (split_enabled && n_static_vsm > 0u)
        ? (static_cast<uint32_t>(n_static_vsm) | 0x80000000u)
        : kVsmMaxDirtyPages;
    out_lp.lighting_flags[2] = sp.base.light_count;
    out_lp.lighting_flags[3] = static_cast<uint32_t>(sc.frame_index & 0xFFFFFFFFu);

    out_lp.vsm_tuning[0] = (sc.lighting_cfg.vsm_bias > 0.01f) ? sc.lighting_cfg.vsm_bias : 1.0f;
    out_lp.vsm_tuning[1] = (sc.lighting_cfg.vsm_softness > 0.01f) ? sc.lighting_cfg.vsm_softness : 1.0f;
    out_lp.vsm_tuning[2] = 0.0f; // Per-update invalidations are not part of clipmap identity.
    out_lp.vsm_tuning[3] = (reset_history || p.gi_reset_pending) ? 1.0f : 0.0f;
    std::memcpy(out_lp.terrain_layers, sc.terrain_layers, sizeof(out_lp.terrain_layers));
}

// Never silently drop the tail of a busy frame. Conservatively grow the last
// bound on overflow; a negative radius also invalidates the static depth layer.
static void append_vsm_bound(std::vector<GpuMovingSphere> &bounds, GpuMovingSphere b) {
    if (bounds.size() < 512u) {
        bounds.push_back(b);
        return;
    }
    auto &last = bounds.back();
    const float dx = last.x - b.x, dy = last.y - b.y, dz = last.z - b.z;
    const float r = std::max(std::fabs(last.radius), std::sqrt(dx*dx + dy*dy + dz*dz) + std::fabs(b.radius));
    last.radius = (last.radius < 0.0f || b.radius < 0.0f) ? -r : r;
}

void prepare_vsm_invalidations(RhiContext &ctx, uint32_t feature_flags, const float cam_pos[3], const VsmCasterInputs &casters,
    bool is_free_frame, GpuLightingParams &lp)
{
    auto &sc = *ctx.scene;
    auto &p = *sc.p4;
    auto &moving = sc.moving_spheres_scratch;
    moving.clear();
    const bool split = (lp.lighting_flags[1] & 0x80000000u) != 0u;
    const bool is_open_space_vsm = ((feature_flags & TR_RHI_FEAT_SPACE_SKY) != 0u) &&
                                   ((feature_flags & (TR_RHI_FEAT_ATMO_SKY | TR_RHI_FEAT_LOW_ORBIT | TR_RHI_FEAT_STUDIO_SKY)) == 0u);
    const float threshold = split ? 0.045f : 0.008f;
    constexpr uint32_t excluded = TR_RHI_PBR_FLAG_TERRAIN_SPLAT | TR_RHI_PBR_FLAG_WATER |
        TR_RHI_PBR_FLAG_FOLIAGE | TR_RHI_PBR_FLAG_PLANET_ORBITAL | TR_RHI_PBR_FLAG_ALPHA_BLEND | TR_RHI_PBR_FLAG_ADDITIVE;
    auto sphere = [](const float *m, float radius) {
        const float scale2 = std::max({ v3_dot(m, m), v3_dot(m+4, m+4), v3_dot(m+8, m+8) });
        return GpuMovingSphere{ m[12], m[13], m[14], std::max(radius * std::sqrt(scale2), 1.2f) };
    };
    auto near_cam_skin = [&](float x, float y, float z) {
        const float cdx = x - cam_pos[0], cdy = y - cam_pos[1], cdz = z - cam_pos[2];
        return (cdx * cdx + cdy * cdy + cdz * cdz) < (65.0f * 65.0f);
    };
    // Only committed simulation frames emit rigid, pose and near-camera skinned caster invalidations;
    // sub-frame free ticks keep committed shadow pages warm unless craters or camera motion occur.
    if (!is_free_frame) {
        p.vsm_skin_bounds.clear();
        if (sc.any_skin_active) {
            for (const auto &inst : sc.static_instances_cpu) {
                const auto mid = static_cast<uint32_t>(std::max(inst.mat_meta[2], 0.0f) + 0.5f);
                if (mid >= sc.meshes.size() || sc.meshes[mid].mesh_kind != 1u) continue;
                if (split && !near_cam_skin(inst.model[12], inst.model[13], inst.model[14])) continue;
                auto b = sphere(inst.model, sc.meshes[mid].bound_radius);
                if (split) b.radius = -b.radius;
                append_vsm_bound(p.vsm_skin_bounds, b);
            }
        }
        for (size_t i = 0; casters.instances && i < casters.instance_count; ++i) {
            const auto &inst = casters.instances[i];
            const auto mid = static_cast<uint32_t>(std::max(inst.mat_meta[2], 0.0f) + 0.5f);
            if (mid >= sc.meshes.size() || (sc.meshes[mid].mat.pbr_flags & excluded)) continue;
            const auto &mesh = sc.meshes[mid];
            if (is_open_space_vsm && mesh.bound_radius > 0.0f && mesh.bound_radius < 8.0f) continue;
            const float *cm = inst.model;
            const bool animated = mesh.mesh_kind == 1u && sc.any_skin_active;
            float diff = 0.0f;
            const bool has_prev = !p.vsm_full_reset && (i + 1u) * 16u <= sc.prev_models_scratch.size();
            const float *pm = has_prev ? (sc.prev_models_scratch.data() + i * 16u) : nullptr;
            if (pm) {
                diff = std::fabs(cm[12] - pm[12]) + std::fabs(cm[13] - pm[13]) + std::fabs(cm[14] - pm[14]) +
                       std::fabs(cm[0] - pm[0]) + std::fabs(cm[5] - pm[5]) + std::fabs(cm[10] - pm[10]);
            }
            const bool emit_skinned = animated && (!split || diff > 0.035f || near_cam_skin(cm[12], cm[13], cm[14]));
            if (emit_skinned) append_vsm_bound(p.vsm_skin_bounds, sphere(cm, mesh.bound_radius));
            if (pm && diff > threshold) {
                if (!emit_skinned) append_vsm_bound(moving, sphere(cm, mesh.bound_radius));
                append_vsm_bound(moving, sphere(pm, mesh.bound_radius));
            }
        }
        // The GPU linearly interpolates translation and scale. One swept sphere per
        // moving pose covers both endpoints and every intermediate rotation/alpha.
        const bool pose_set_changed = sc.pose_snap_dirty || p.vsm_pose_count != casters.pose_count;
        if (pose_set_changed) {
            for (const auto &b : p.vsm_pose_bounds) append_vsm_bound(moving, b);
            for (const auto &b : p.vsm_pose_skin_bounds) append_vsm_bound(moving, b);
        }
        p.vsm_pose_count = casters.pose_count;
        p.vsm_pose_bounds.clear();
        p.vsm_pose_skin_bounds.clear();
        for (size_t i = 0; i < casters.pose_count; ++i) {
            const auto &a = sc.pose_prev_cpu[i];
            const auto &b = sc.pose_curr_cpu[i];
            if (b.mesh_slot >= sc.meshes.size()) continue;
            const auto &mesh = sc.meshes[b.mesh_slot];
            if (mesh.mat.pbr_flags & excluded) continue;
            if (is_open_space_vsm && mesh.bound_radius > 0.0f && mesh.bound_radius < 8.0f) continue;
            const bool animated = mesh.mesh_kind == 1u && sc.any_skin_active;
            const bool pose_unchanged = std::memcmp(a.pos, b.pos, sizeof(a.pos)) == 0 && a.mesh_slot == b.mesh_slot &&
                std::memcmp(a.quat, b.quat, sizeof(a.quat)) == 0 && std::memcmp(a.scale, b.scale, sizeof(a.scale)) == 0;
            if (pose_unchanged && (!animated || (split && !near_cam_skin(b.pos[0], b.pos[1], b.pos[2])))) continue;
            float scale = 0.0f;
            for (int k = 0; k < 3; ++k) scale = std::max({ scale, std::fabs(a.scale[k]), std::fabs(b.scale[k]) });
            const float dx = b.pos[0] - a.pos[0], dy = b.pos[1] - a.pos[1], dz = b.pos[2] - a.pos[2];
            const float r = std::max(1.2f, mesh.bound_radius * scale) + 0.5f * std::sqrt(dx*dx + dy*dy + dz*dz);
            append_vsm_bound(animated ? p.vsm_pose_skin_bounds : p.vsm_pose_bounds,
                { a.pos[0] + dx * 0.5f, a.pos[1] + dy * 0.5f, a.pos[2] + dz * 0.5f, r });
        }
        const bool poses_moving = (casters.poses_changed || pose_set_changed) && !p.vsm_pose_bounds.empty();
        if (poses_moving) {
            for (const auto &b : p.vsm_pose_bounds) append_vsm_bound(moving, b);
        }
        for (const auto &b : p.vsm_pose_skin_bounds) append_vsm_bound(moving, b);
        for (const auto &b : p.vsm_skin_bounds) append_vsm_bound(moving, b);
    }
    for (const auto &cr : sc.crater_vsm_invalidations) {
        append_vsm_bound(moving, { cr.x, cr.y, cr.z, split ? -cr.radius : cr.radius });
    }
    if (p.vsm_full_reset) moving.clear(); // The reset already invalidates every page.
    lp.vsm_tuning[2] = static_cast<float>(moving.size());
}

static void poll_vsm_counters_internal(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->p4 || !ctx.device) return;
    auto &sc = *ctx.scene;
    auto &p = *sc.p4;
    for (uint32_t off = 0u; off < 2u; ++off) {
        const uint32_t slot = (p.vsm_counters_write_idx + off) & 1u;
        if (p.vsm_counters_in_flight[slot] && p.vsm_counters_event[slot] && p.vsm_counters_staging[slot]) {
            if (ctx.device->pollEventQuery(p.vsm_counters_event[slot])) {
                if (const auto *mapped = static_cast<const uint32_t *>(ctx.device->mapBuffer(p.vsm_counters_staging[slot], nvrhi::CpuAccessMode::Read))) {
                    sc.lighting_stats.vsm_pages_requested = mapped[0];
                    sc.lighting_stats.vsm_pages_cached    = mapped[1];
                    sc.lighting_stats.vsm_pages_dirty     = std::min(mapped[2], kVsmMaxDirtyPages);
                    sc.phase11_stats.vsm_dyn_only_pages   = std::min(mapped[4], kVsmMaxDirtyPages);
                    p.vsm_static_pages_saved_total       += std::min(mapped[4], kVsmMaxDirtyPages);
                    sc.phase11_stats.vsm_static_pages_saved = p.vsm_static_pages_saved_total;
                    ctx.device->unmapBuffer(p.vsm_counters_staging[slot]);
                }
                ctx.device->resetEventQuery(p.vsm_counters_event[slot]);
                p.vsm_counters_in_flight[slot] = false;
            }
        }
    }
}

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
    bool is_free_frame,
    bool cam_static)
{
    auto &sc = *ctx.scene;
    auto &p = *sc.p4;
    out_vsm_draws = 0u;
    out_did_zprepass = false;
    sc.phase11_stats.mdi_vsm_calls = 0u;
    sc.phase11_stats.vsm_static_split_active = 0u;
    if (!is_free_frame || (sc.frame_index & 15u) == 0u) {
        poll_vsm_counters_internal(ctx);
    }

    const uint64_t tp0 = now_us();
    if (!p.cached_lp_valid || std::memcmp(&lp, &p.cached_lp, sizeof(lp)) != 0) {
        cmd->writeBuffer(p.lighting_cb, &lp, sizeof(lp));
        p.cached_lp = lp;
        p.cached_lp_valid = true;
    }

    // Lazy-build depth-only Hardware Mesh Shader Z-prepass PSOs once sc.mesh_shader_ready is true.
    // Using identical AS + MS geometry guarantees bit-exact depth matching Pass 3 for hardware Early-Z!
    if (use_meshlets && sc.mesh_shader_ready && p.zpre_fb && !p.pso_zpre_meshlet_pbr && sc.as_meshlet && sc.ms_pbr_meshlet && sc.ms_pbr_ext_meshlet) {
        nvrhi::MeshletPipelineDesc mpd;
        mpd.AS = sc.as_meshlet;
        mpd.primType = nvrhi::PrimitiveType::TriangleList;
        mpd.bindingLayouts = { sc.bl_scene, sc.bl_bindless, sc.bl_meshlet_geom };
        mpd.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
        mpd.renderState.depthStencilState.depthTestEnable = true;
        mpd.renderState.depthStencilState.depthWriteEnable = true;
        mpd.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::LessOrEqual;
        const auto &zfbi = p.zpre_fb->getFramebufferInfo();
        mpd.MS = sc.ms_pbr_meshlet;     mpd.PS = nullptr; p.pso_zpre_meshlet_pbr     = ctx.device->createMeshletPipeline(mpd, zfbi);
        mpd.MS = sc.ms_pbr_ext_meshlet; mpd.PS = nullptr; p.pso_zpre_meshlet_pbr_ext = ctx.device->createMeshletPipeline(mpd, zfbi);
    }

    // ------------------------------------------------------------------------
    // 1. 16K Virtual Shadow Maps (Mesh Shader Z-Prepass / Prev-Depth Reuse -> Mark -> Alloc -> Build -> Hardware D32 Raster)
    // ------------------------------------------------------------------------
    if (use_vsm && sp.base.total_instances > 0u) {
        if (!sc.moving_spheres_scratch.empty()) {
            cmd->writeBuffer(p.vsm_moving_buf, sc.moving_spheres_scratch.data(),
                             sc.moving_spheres_scratch.size() * sizeof(GpuMovingSphere));
        }

        // 1a. Run explicit Z-Prepass on cold start / camera cut / pan; skip opaque draws when Phase 5.2 V-Buffer already populated depth_tex!
        if (skip_opaque_zprepass) {
            out_did_zprepass = true;
            if (p.vsm_need_zprepass && sc.any_skin_active && p.zpre_fb && p.pso_zpre_skinned) {
                nvrhi::Viewport zvp(static_cast<float>(sc.render_w), static_cast<float>(sc.render_h));
                for (size_t m = 0u; m < n_meshes; ++m) {
                    const auto &ms = sc.meshes[m];
                    if (!ms.loaded || mesh_counts[m] == 0u || ms.index_count == 0u || ms.mesh_kind != 1u) continue;
                    const uint32_t mid = static_cast<uint32_t>(m);
                    nvrhi::GraphicsState gs;
                    gs.pipeline = p.pso_zpre_skinned;
                    gs.framebuffer = p.zpre_fb;
                    gs.viewport.addViewportAndScissorRect(zvp);
                    gs.bindings = { p.bs_zpre };
                    gs.vertexBuffers = { { sc.mega_vb_skinned.buf.Get(), 0u, 0u } };
                    gs.indexBuffer = { sc.mega_ib.buf, nvrhi::Format::R32_UINT, 0u };
                    if (use_gpu_cull) gs.indirectParams = sc.indirect_buf;
                    cmd->setGraphicsState(gs);
                    cmd->setPushConstants(&mid, sizeof(mid));
                    if (use_gpu_cull) {
                        cmd->drawIndexedIndirect(static_cast<uint32_t>(m * sizeof(GpuDrawIndexedIndirectArgs)), 1u);
                    } else {
                        nvrhi::DrawArguments da;
                        da.vertexCount = ms.index_count;
                        da.instanceCount = mesh_counts[m];
                        da.startIndexLocation = ms.first_index;
                        da.startVertexLocation = ms.base_vertex;
                        cmd->drawIndexed(da);
                    }
                }
            }
        } else if (p.vsm_need_zprepass) {
            const bool ms_zpre_ok = use_meshlets && sc.mesh_shader_ready && sc.bs_meshlet_geom &&
                                    p.pso_zpre_meshlet_pbr && p.pso_zpre_meshlet_pbr_ext;
            out_did_zprepass = ms_zpre_ok;
            cmd->clearDepthStencilTexture(sc.depth_tex, nvrhi::AllSubresources, true, 1.0f, false, 0u);
            nvrhi::Viewport zvp(static_cast<float>(sc.render_w), static_cast<float>(sc.render_h));
            for (size_t m = 0u; m < n_meshes; ++m) {
                const auto &ms = sc.meshes[m];
                if (!ms.loaded || mesh_counts[m] == 0u || ms.index_count == 0u) continue;
                // Skip alpha-tested foliage & shallow-discard water in Z-prepass so cutout edges render cleanly in main pass
                if ((ms.mat.pbr_flags & (TR_RHI_PBR_FLAG_FOLIAGE | TR_RHI_PBR_FLAG_WATER | TR_RHI_PBR_FLAG_ALPHA_BLEND | TR_RHI_PBR_FLAG_ADDITIVE)) != 0u) continue;

                const uint32_t mid = static_cast<uint32_t>(m);
                if (ms_zpre_ok && ms.meshlet_count > 0u && ms.mesh_kind != 1u) {
                    nvrhi::MeshletState mls;
                    mls.pipeline = (ms.mesh_kind == 2u) ? p.pso_zpre_meshlet_pbr_ext : p.pso_zpre_meshlet_pbr;
                    mls.framebuffer = p.zpre_fb;
                    mls.viewport.addViewportAndScissorRect(zvp);
                    mls.bindings = { sc.bs_scene, sc.bindless_table, sc.bs_meshlet_geom };
                    if (use_gpu_cull) mls.indirectParams = sc.meshlet_indirect_buf;
                    cmd->setMeshletState(mls);
                    cmd->setPushConstants(&mid, sizeof(mid));
                    if (use_gpu_cull) {
                        cmd->dispatchMeshIndirect(static_cast<uint32_t>(m * sizeof(GpuDispatchMeshIndirectArgs)), 1u);
                    } else {
                        const uint32_t groups_y = (ms.meshlet_count + 31u) / 32u;
                        cmd->dispatchMesh(mesh_counts[m], groups_y, 1u);
                    }
                    continue;
                }

                nvrhi::IBuffer *vb = (ms.mesh_kind == 1u) ? sc.mega_vb_skinned.buf.Get()
                                   : (ms.mesh_kind == 2u) ? sc.mega_vb_pbr.buf.Get()
                                                          : sc.mega_vb_rigid.buf.Get();
                nvrhi::GraphicsState gs;
                gs.pipeline = (ms.mesh_kind == 1u) ? p.pso_zpre_skinned
                            : (ms.mesh_kind == 2u) ? p.pso_zpre_pbr
                                                   : p.pso_zpre_rigid;
                gs.framebuffer = p.zpre_fb;
                gs.viewport.addViewportAndScissorRect(zvp);
                gs.bindings = { p.bs_zpre };
                gs.vertexBuffers = { { vb, 0u, 0u } };
                gs.indexBuffer = { sc.mega_ib.buf, nvrhi::Format::R32_UINT, 0u };
                if (use_gpu_cull) gs.indirectParams = sc.indirect_buf;
                cmd->setGraphicsState(gs);
                cmd->setPushConstants(&mid, sizeof(mid));
                if (use_gpu_cull) {
                    cmd->drawIndexedIndirect(static_cast<uint32_t>(m * sizeof(GpuDrawIndexedIndirectArgs)), 1u);
                } else {
                    nvrhi::DrawArguments da;
                    da.vertexCount = ms.index_count;
                    da.instanceCount = mesh_counts[m];
                    da.startIndexLocation = ms.first_index;
                    da.startVertexLocation = ms.base_vertex;
                    cmd->drawIndexed(da);
                }
            }
        }

        // 1b. Preserve the physical cursor on normal frames. Word 6 is the per-frame dirty budget.
        if (p.vsm_full_reset || lp.vsm_shift_xy[0][2] != 0) {
            const uint32_t zeros[7] = {};
            cmd->writeBuffer(p.vsm_counters_buf, zeros, sizeof(zeros), 0u);
            std::vector<uint32_t> z_own(TR_RHI_VSM_PHYS_TOTAL, 0u);
            cmd->writeBuffer(p.vsm_phys_owner_buf, z_own.data(), z_own.size() * 4u);
            cmd->clearDepthStencilTexture(p.vsm_phys_atlas, nvrhi::AllSubresources, true, 1.0f, false, 0u);
            if (p.vsm_static_atlas) {
                cmd->clearDepthStencilTexture(p.vsm_static_atlas, nvrhi::AllSubresources, true, 1.0f, false, 0u);
            }
        } else {
            uint32_t z3[3] = { 0u, 0u, 0u };
            cmd->writeBuffer(p.vsm_counters_buf, z3, sizeof(z3), 0u);
            cmd->writeBuffer(p.vsm_counters_buf, z3, sizeof(z3), 16u);
        }

        // 1c. Scroll & invalidate static cache into vsm_page_table[0] (canonical read slot!)
        // Copy all 4 clipmap slices of previous canonical page table [0] -> [1], then scroll [1] -> [0]!
        for (uint32_t c = 0u; c < TR_RHI_VSM_CLIPMAPS; ++c) {
            nvrhi::TextureSlice sl = nvrhi::TextureSlice().setArraySlice(c);
            cmd->copyTexture(p.vsm_page_table[1], sl, p.vsm_page_table[0], sl);
        }
        {
            nvrhi::ComputeState cs;
            cs.pipeline = p.pso_vsm_scroll;
            cs.bindings = { p.bs_vsm_scroll[0] };
            cmd->setComputeState(cs);
            cmd->dispatch(TR_RHI_VSM_VIRTUAL_PAGES / 8u, TR_RHI_VSM_VIRTUAL_PAGES / 8u, TR_RHI_VSM_CLIPMAPS);
        }

        // 1d. Half-res 2x2 temporal-strided depth-driven page marking on Z-prepass depth
        {
            nvrhi::ComputeState cs;
            cs.pipeline = p.pso_vsm_mark;
            cs.bindings = { p.bs_vsm_mark[0] };
            cmd->setComputeState(cs);
            const uint32_t mw = (sc.render_w + 1u) / 2u;
            const uint32_t mh = (sc.render_h + 1u) / 2u;
            cmd->dispatch((mw + 7u) / 8u, (mh + 7u) / 8u, 1u);
        }

        // 1e. Physical page allocator (preserves static cached tiles, queues dirty tiles into vsm_dirty_buf)
        {
            nvrhi::ComputeState cs;
            cs.pipeline = p.pso_vsm_alloc;
            cs.bindings = { p.bs_vsm_alloc[0] };
            cmd->setComputeState(cs);
            cmd->dispatch(TR_RHI_VSM_VIRTUAL_PAGES / 8u, TR_RHI_VSM_VIRTUAL_PAGES / 8u, TR_RHI_VSM_CLIPMAPS);
        }

        // Consume the current GPU counts, never delayed telemetry. Separate SRV
        // and UAV bindings let NVRHI insert the allocator -> indirect barriers.
        {
            nvrhi::ComputeState cs;
            cs.pipeline = p.pso_vsm_args;
            cs.bindings = { p.bs_vsm_args };
            cmd->setComputeState(cs);
            cmd->dispatch(1u, 1u, 1u);
        }

        // Snapshot counters into free staging ring slot for zero-stall non-blocking readback
        p.vsm_counters_pending_slot = -1;
        const uint32_t wslot = p.vsm_counters_write_idx & 1u;
        if (!p.vsm_counters_in_flight[wslot] && p.vsm_counters_staging[wslot]) {
            cmd->copyBuffer(p.vsm_counters_staging[wslot], 0u, p.vsm_counters_buf, 0u, 24u);
            p.vsm_counters_pending_slot = static_cast<int32_t>(wslot);
        }

        // 1f + 1g. Per-Page Light-Space Culling + Static/Dynamic VSM Split + 3-Call VSM ExecuteIndirect MDI!
        const size_t upload_m = std::max<size_t>(n_meshes, 1u);
        const float aw = static_cast<float>(TR_RHI_VSM_PHYS_PAGES_X * TR_RHI_VSM_PAGE_SIZE);
        const float ah = static_cast<float>(TR_RHI_VSM_PHYS_PAGES_Y * TR_RHI_VSM_PAGE_SIZE);
        nvrhi::Viewport avp(aw, ah);

        const bool is_open_space_vsm = ((sp.base.feature_flags & TR_RHI_FEAT_SPACE_SKY) != 0u) &&
                                       ((sp.base.feature_flags & (TR_RHI_FEAT_ATMO_SKY | TR_RHI_FEAT_LOW_ORBIT | TR_RHI_FEAT_STUDIO_SKY)) == 0u);
        auto is_vsm_caster_mesh = [&](size_t m) -> bool {
            const auto &ms = sc.meshes[m];
            if (!ms.loaded || ms.index_count == 0u) return false;
            if (m == 4u && (sp.base.feature_flags & TR_RHI_FEAT_GRID) != 0u) return false;
            if ((ms.mat.pbr_flags & (TR_RHI_PBR_FLAG_TERRAIN_SPLAT | TR_RHI_PBR_FLAG_WATER | TR_RHI_PBR_FLAG_FOLIAGE | TR_RHI_PBR_FLAG_PLANET_ORBITAL | TR_RHI_PBR_FLAG_ALPHA_BLEND | TR_RHI_PBR_FLAG_ADDITIVE)) != 0u) return false;
            // Phase 13.1: In open space scenes, exclude tiny fighter/debris meshes from 16K VSM casters!
            if (is_open_space_vsm && ms.bound_radius > 0.0f && ms.bound_radius < 8.0f) return false;
            return true;
        };

        // Index ranges do not depend on the split mode. Keep an immutable GPU
        // template; each pass copies it even when its dispatch count will be zero.
        const size_t template_bytes = upload_m * sizeof(GpuDrawIndexedIndirectArgs);
        if (p.vsm_template_epoch != sc.mesh_meta_epoch || p.vsm_ind_scratch.size() != upload_m) {
            p.vsm_ind_scratch.resize(upload_m);
            for (size_t m = 0u; m < upload_m; ++m) {
                const auto &ms = sc.meshes[m];
                p.vsm_ind_scratch[m] = { ms.index_count, 0u, ms.first_index, static_cast<int32_t>(ms.base_vertex), 0u };
            }
            cmd->writeBuffer(p.vsm_indirect_template, p.vsm_ind_scratch.data(), template_bytes);
            p.vsm_template_epoch = sc.mesh_meta_epoch;
        }
        const uint32_t filters = (is_open_space_vsm ? 1u : 0u) | (sp.base.feature_flags & TR_RHI_FEAT_GRID);
        auto live_count = [](uint32_t count, uint32_t offset, size_t limit) {
            return offset < limit ? std::min(count, static_cast<uint32_t>(limit - offset)) : 0u;
        };
        auto update_caster_table = [&](uint32_t mode) {
            auto &table = p.vsm_tables[mode];
            bool changed = table.mesh_epoch != sc.mesh_meta_epoch || table.filters != filters || table.counts.size() != upload_m;
            const bool consecutive = table.last_frame + 1u == sc.frame_index;
            table.last_frame = sc.frame_index;
            if (!changed && consecutive && casters.reuse_membership) return;
            table.counts.resize(upload_m);
            for (size_t m = 0u; m < upload_m; ++m) {
                // The merged forward bucket can contain only the static range
                // even if this same mesh also has dynamic instances.
                const uint32_t scnt = m < sc.static_mesh_counts.size() && m < sc.static_mesh_offsets.size()
                    ? live_count(sc.static_mesh_counts[m], sc.static_mesh_offsets[m], sc.static_instances_cpu.size()) : 0u;
                const uint32_t dcnt = m < casters.mesh_count && casters.mesh_counts && casters.mesh_offsets
                    ? live_count(casters.mesh_counts[m], casters.mesh_offsets[m], casters.instance_count) : 0u;
                const uint32_t pcnt = m < sc.pose_mesh_counts.size() && m < sc.pose_mesh_offsets.size()
                    ? live_count(sc.pose_mesh_counts[m], sc.pose_mesh_offsets[m], casters.pose_count) : 0u;
                const uint32_t cnt = (mode == 2u ? 0u : scnt) + (mode == 1u ? 0u : dcnt + pcnt);
                if (table.counts[m] != cnt) {
                    changed = true;
                    table.counts[m] = cnt;
                }
            }
            if (!changed) return;
            table.mesh_epoch = sc.mesh_meta_epoch;
            table.filters = filters;
            table.slices.resize(upload_m * 2u);
            table.entries.clear();
            std::fill_n(table.bucket_caps, 3u, 0u);
            uint64_t total_req = 0u;
            for (size_t m = 0u; m < upload_m; ++m) {
                const uint32_t cnt = table.counts[m];
                uint32_t want = 0u;
                if (m < n_meshes && cnt && is_vsm_caster_mesh(m)) {
                    want = std::max<uint32_t>(cnt * 24u, kVsmMaxDirtyPages);
                    const uint32_t bkt = std::min<uint32_t>(sc.meshes[m].mesh_kind, 2u);
                    table.entries.push_back(static_cast<uint32_t>(m));
                    table.entries.push_back(bkt);
                    ++table.bucket_caps[bkt];
                }
                table.slices[m * 2u + 1u] = want;
                total_req += want;
            }
            uint32_t cursor = 0u;
            for (size_t m = 0u; m < upload_m; ++m) {
                const uint32_t want = table.slices[m * 2u + 1u];
                uint32_t cap = want;
                if (want > 0u && total_req > kVsmTotalPairs) {
                    cap = std::max<uint32_t>(static_cast<uint32_t>((static_cast<uint64_t>(want) * kVsmTotalPairs) / total_req), 16u);
                }
                if (cursor + cap > kVsmTotalPairs) {
                    cap = (cursor < kVsmTotalPairs) ? (kVsmTotalPairs - cursor) : 0u;
                }
                table.slices[m * 2u] = cursor;
                table.slices[m * 2u + 1u] = cap;
                cursor += cap;
            }
            cmd->writeBuffer(table.slices_buf, table.slices.data(), upload_m * 8u);
            if (!table.entries.empty()) {
                cmd->writeBuffer(table.entries_buf, table.entries.data(), table.entries.size() * sizeof(uint32_t));
            }
        };
        auto build_draws = [&](uint32_t mode, uint32_t offset) {
            update_caster_table(mode);
            cmd->copyBuffer(p.vsm_indirect_buf, 0u, p.vsm_indirect_template, 0u, template_bytes);
            nvrhi::ComputeState cs;
            cs.pipeline = p.pso_vsm_build;
            cs.bindings = { p.vsm_tables[mode].build };
            cs.indirectParams = p.vsm_work_args;
            cmd->setComputeState(cs);
            cmd->setPushConstants(&mode, sizeof(mode));
            cmd->dispatchIndirect(offset);
        };
        auto draw_tiles = [&](nvrhi::IGraphicsPipeline *pipeline, nvrhi::IFramebuffer *fb, nvrhi::IBindingSet *bindings, uint32_t offset) {
            nvrhi::GraphicsState gs;
            gs.pipeline = pipeline;
            gs.framebuffer = fb;
            gs.viewport.addViewportAndScissorRect(avp);
            gs.bindings = { bindings };
            gs.indirectParams = p.vsm_work_args;
            cmd->setGraphicsState(gs);
            cmd->drawIndirect(offset);
        };

#ifdef _WIN32
        nvrhi::d3d12::ICommandList *d3d_cl = (ctx.caps.backend_id == TR_RHI_BACKEND_D3D12)
            ? static_cast<nvrhi::d3d12::ICommandList *>(cmd->getNativeObject(nvrhi::ObjectTypes::Nvrhi_D3D12_CommandList))
            : nullptr;
#else
        void *d3d_cl = nullptr;
#endif
        const bool use_vsm_mdi = (sc.phase11_cfg.mdi_enabled != 0u) && (d3d_cl != nullptr) &&
                                 p.pso_vsm_mdi_pack && p.vsm_mdi_args_buf && p.vsm_mdi_counts_buf;

        auto raster_vsm_meshes = [&](nvrhi::IFramebuffer *target_fb, uint32_t filter_mode) {
            const auto &table = p.vsm_tables[filter_mode];
            const uint32_t entry_count = static_cast<uint32_t>(table.entries.size() / 2u);
            if (!entry_count) return;
            if (use_vsm_mdi && table.pack) {
                nvrhi::IGraphicsPipeline *bucket_psos[3] = { p.pso_vsm_rigid.Get(), p.pso_vsm_skinned.Get(), p.pso_vsm_pbr.Get() };
                nvrhi::IBuffer *bucket_vbs[3] = { sc.mega_vb_rigid.buf.Get(), sc.mega_vb_skinned.buf.Get(), sc.mega_vb_pbr.buf.Get() };
                const auto &bucket_caps = table.bucket_caps;
                cmd->clearBufferUInt(p.vsm_mdi_counts_buf, 0u);
                {
                    uint32_t pp[4] = { entry_count, TR_RHI_MAX_MESHES, 0u, 0u };
                    nvrhi::ComputeState cs;
                    cs.pipeline = p.pso_vsm_mdi_pack;
                    cs.bindings = { table.pack };
                    cmd->setComputeState(cs);
                    cmd->setPushConstants(pp, sizeof(pp));
                    cmd->dispatch((entry_count + 63u) / 64u, 1u, 1u);
                }
#ifdef _WIN32
                for (uint32_t b = 0u; b < 3u; ++b) {
                    if (bucket_caps[b] == 0u || !bucket_psos[b] || !bucket_vbs[b]) continue;
                    nvrhi::GraphicsState gs;
                    gs.pipeline = bucket_psos[b];
                    gs.framebuffer = target_fb;
                    gs.viewport.addViewportAndScissorRect(avp);
                    gs.bindings = { table.raster };
                    gs.vertexBuffers = { { bucket_vbs[b], 0u, 0u } };
                    gs.indexBuffer = { sc.mega_ib.buf, nvrhi::Format::R32_UINT, 0u };
                    gs.indirectParams = p.vsm_mdi_args_buf;
                    gs.indirectCountBuffer = p.vsm_mdi_counts_buf;
                    cmd->setGraphicsState(gs);
                    d3d_cl->drawIndexedMultiIndirectCount(
                        b * TR_RHI_MAX_MESHES * 24u,
                        b * sizeof(uint32_t),
                        bucket_caps[b]);
                    ++out_vsm_draws;
                    ++sc.phase11_stats.mdi_vsm_calls;
                }
#endif
                return;
            }

            for (uint32_t entry = 0u; entry < entry_count; ++entry) {
                const uint32_t m = table.entries[entry * 2u];
                const auto &ms = sc.meshes[m];
                nvrhi::IBuffer *vb = (ms.mesh_kind == 1u) ? sc.mega_vb_skinned.buf.Get()
                                   : (ms.mesh_kind == 2u) ? sc.mega_vb_pbr.buf.Get()
                                                          : sc.mega_vb_rigid.buf.Get();
                nvrhi::GraphicsState gs;
                gs.pipeline = (ms.mesh_kind == 1u) ? p.pso_vsm_skinned
                            : (ms.mesh_kind == 2u) ? p.pso_vsm_pbr
                                                   : p.pso_vsm_rigid;
                gs.framebuffer = target_fb;
                gs.viewport.addViewportAndScissorRect(avp);
                gs.bindings = { table.raster };
                gs.vertexBuffers = { { vb, 0u, 0u } };
                gs.indexBuffer = { sc.mega_ib.buf, nvrhi::Format::R32_UINT, 0u };
                gs.indirectParams = p.vsm_indirect_buf;
                cmd->setGraphicsState(gs);
                uint32_t mid = static_cast<uint32_t>(m);
                cmd->setPushConstants(&mid, sizeof(mid));
                cmd->drawIndexedIndirect(static_cast<uint32_t>(m * sizeof(GpuDrawIndexedIndirectArgs)), 1u);
                ++out_vsm_draws;
            }
        };

        const bool split_active = ((lp.lighting_flags[1] & 0x80000000u) != 0u) &&
                                  p.vsm_static_fb && p.pso_vsm_clear_static &&
                                  p.pso_vsm_copy_static && p.bs_vsm_copy_static;
        sc.phase11_stats.vsm_static_split_active = split_active ? 1u : 0u;

        if (split_active) {
            const uint32_t n_static_vsm = lp.lighting_flags[1] & 0x7FFFFFFFu;
            const uint32_t n_dyn_vsm = (sp.base.total_instances > n_static_vsm) ? (sp.base.total_instances - n_static_vsm) : 0u;

            // Sub-pass A: Static casters -> vsm_static_atlas (skipped entirely on GPU for DYN_ONLY dirty tiles!)
            build_draws(1u, offsetof(VsmWorkArgs, build_static));
            draw_tiles(p.pso_vsm_clear_static, p.vsm_static_fb, p.bs_vsm_clear, offsetof(VsmWorkArgs, clear_static));
            raster_vsm_meshes(p.vsm_static_fb, 1u);

            // Sub-pass Copy: Blit cached static depth for ALL dirty tiles into vsm_phys_atlas (1 hardware depth quad!)
            draw_tiles(p.pso_vsm_copy_static, p.vsm_phys_fb, p.bs_vsm_copy_static, offsetof(VsmWorkArgs, copy_static));

            // Sub-pass B: Dynamic casters -> vsm_phys_atlas on top of cached static depth!
            if (n_dyn_vsm > 0u) {
                build_draws(2u, offsetof(VsmWorkArgs, build_dynamic));
                raster_vsm_meshes(p.vsm_phys_fb, 2u);
            }
        } else {
            build_draws(0u, offsetof(VsmWorkArgs, build_unified));
            draw_tiles(p.pso_vsm_clear, p.vsm_phys_fb, p.bs_vsm_clear, offsetof(VsmWorkArgs, clear_unified));
            raster_vsm_meshes(p.vsm_phys_fb, 0u);
        }
        p.vsm_valid = true;
        p.vsm_full_reset = false;
        p.vsm_need_zprepass = false;
        // Only the reusable CPU snapshot is scrubbed. p.cached_lp must continue
        // to describe the exact GPU CB so the next upload cannot be elided.
        for (auto &shift : sc.cached_lp.vsm_shift_xy) {
            shift[0] = shift[1] = shift[2] = 0; // .w is the absolute owner origin.
        }
        sc.cached_lp.vsm_tuning[2] = 0.0f;
        sc.moving_spheres_scratch.clear();
        auto &craters = sc.crater_vsm_invalidations;
        sc.phase7_stats.crater_vsm_invalidations += static_cast<uint32_t>(craters.size());
        for (auto &cr : craters) if (cr.frames_left > 0u) --cr.frames_left;
        craters.erase(std::remove_if(craters.begin(), craters.end(), [](const CraterVsmInvalidation &cr) {
            return cr.frames_left == 0u;
        }), craters.end());
    } else {
        // Clipmap preparation without a VSM pass cannot advance GPU history.
        p.vsm_valid = false;
    }

    // ------------------------------------------------------------------------
    // 2. 4,096+ Clustered Forward+ Lighting (16x9x24 frustum clusters)
    //    + Phase 14 GPU Bolt Point Lights (zero-CPU emission directly from sc.vfx_buf!)
    // ------------------------------------------------------------------------
    const bool sample_bolt_stats = (!is_free_frame || (sc.frame_index & 15u) == 0u);
    if (sample_bolt_stats) {
        for (uint32_t off = 0u; off < 2u; ++off) {
            const uint32_t slot = (p.bolt_count_write_idx + off) & 1u;
            if (p.bolt_count_in_flight[slot] && p.bolt_count_event[slot] && p.bolt_count_staging[slot]) {
                if (ctx.device->pollEventQuery(p.bolt_count_event[slot])) {
                    if (const auto *m = static_cast<const uint32_t *>(ctx.device->mapBuffer(p.bolt_count_staging[slot], nvrhi::CpuAccessMode::Read))) {
                        const uint32_t cap = sc.phase14_cfg.max_bolt_lights ? sc.phase14_cfg.max_bolt_lights : TR_RHI_MAX_GPU_BOLT_LIGHTS;
                        sc.phase14_stats.gpu_bolt_lights_emitted = std::min<uint32_t>(m[1], cap);
                        ctx.device->unmapBuffer(p.bolt_count_staging[slot]);
                    }
                    ctx.device->resetEventQuery(p.bolt_count_event[slot]);
                    p.bolt_count_in_flight[slot] = false;
                }
            }
        }
    }
    if (use_clustered) {
        const bool use_gpu_bolts =
            (sc.phase14_cfg.gpu_bolt_lights_enabled != 0u) &&
            ((sp.base.feature_flags & TR_RHI_FEAT_GPU_BOLT_LIGHTS) != 0u) &&
            (sc.vfx_count > 0u) &&
            (p.pso_emit_bolt_lights != nullptr) &&
            (p.bs_emit_bolt_lights != nullptr);
        sc.phase14_stats.gpu_bolt_lights_active = use_gpu_bolts ? 1u : 0u;
        if (!use_gpu_bolts) {
            sc.phase14_stats.gpu_bolt_lights_emitted = 0u;
        }

        // Phase 14.2: On static-camera free-run frames, vfx_buf, lights_buf, and frustum cluster AABBs are
        // bit-for-bit identical to the last committed frame -> reuse cluster_grid_buf + scar_cluster_grid_buf with 0 dispatches!
        const bool reuse_clusters = is_free_frame && cam_static && p.cluster_valid;
        if (!reuse_clusters) {
            const uint32_t base_lc = std::min<uint32_t>(sp.base.light_count, TR_RHI_MAX_LIGHTS);
            uint32_t init_lc[4] = { base_lc, 0u, 0u, 0u };
            cmd->writeBuffer(p.gpu_light_count_buf, init_lc, sizeof(init_lc));

            if (use_gpu_bolts) {
                struct BoltLightPushCpu {
                    uint32_t vfx_count;
                    uint32_t base_light_count;
                    uint32_t max_bolt_lights;
                    uint32_t max_total_lights;
                } bp = {
                    sc.vfx_count,
                    base_lc,
                    std::clamp<uint32_t>(sc.phase14_cfg.max_bolt_lights ? sc.phase14_cfg.max_bolt_lights : TR_RHI_MAX_GPU_BOLT_LIGHTS, 16u, TR_RHI_MAX_LIGHTS),
                    TR_RHI_MAX_LIGHTS
                };
                nvrhi::ComputeState cs;
                cs.pipeline = p.pso_emit_bolt_lights;
                cs.bindings = { p.bs_emit_bolt_lights };
                cmd->setComputeState(cs);
                cmd->setPushConstants(&bp, sizeof(bp));
                cmd->dispatch((sc.vfx_count + 63u) / 64u, 1u, 1u);

                if (sample_bolt_stats) {
                    const uint32_t bslot = p.bolt_count_write_idx & 1u;
                    if (!p.bolt_count_in_flight[bslot] && p.bolt_count_staging[bslot]) {
                        cmd->copyBuffer(p.bolt_count_staging[bslot], 0u, p.gpu_light_count_buf, 0u, 16u);
                        p.bolt_count_pending_slot = static_cast<int32_t>(bslot);
                    }
                }
            }

            {
                nvrhi::ComputeState cs;
                cs.pipeline = p.pso_cluster_aabb;
                cs.bindings = { p.bs_cluster_aabb };
                cmd->setComputeState(cs);
                cmd->dispatch((kClusterTotal + 63u) / 64u, 1u, 1u);
            }
            {
                nvrhi::ComputeState cs;
                cs.pipeline = p.pso_cluster_cull;
                cs.bindings = { p.bs_cluster_cull };
                cmd->setComputeState(cs);
                cmd->dispatch(kClusterTotal, 1u, 1u);
            }
            // Phase 13.1: Parallel 3D Frustum-Cluster Culling of Deferred Battle Scars (O(0..4) per pixel vs O(1,024)!)
            if (sp.phase7_scars[0] > 0.5f && p.pso_cluster_scars) {
                nvrhi::IBuffer *scar_buf = get_phase7_battle_scar_buf(sc);
                if (scar_buf && !p.bs_cluster_scars) {
                    p.bs_cluster_scars = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
                        .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
                        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, scar_buf))
                        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, p.cluster_aabb_buf))
                        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(2, p.gpu_light_count_buf))
                        .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(1, p.scar_cluster_grid_buf))
                        .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(2, p.scar_cluster_indices_buf)),
                        p.bl_cluster_cull);
                }
                if (p.bs_cluster_scars) {
                    nvrhi::ComputeState cs;
                    cs.pipeline = p.pso_cluster_scars;
                    cs.bindings = { p.bs_cluster_scars };
                    cmd->setComputeState(cs);
                    cmd->dispatch(kClusterTotal, 1u, 1u);
                    p.scar_cluster_dirty_clear = true;
                }
            } else if (p.scar_cluster_dirty_clear && p.scar_cluster_grid_buf) {
                cmd->clearBufferUInt(p.scar_cluster_grid_buf, 0u);
                p.scar_cluster_dirty_clear = false;
            }
            p.cluster_valid = true;
        }
    }

    // ------------------------------------------------------------------------
    // 3. Real-Time 2-Cascade Compute Brixel GI (Near 2u + Far 8u cascades -> canonical [0])
    //    Phase 14.2: Reuse fresh 60 Hz voxel radiance field on free-running frames (10x fewer dispatches & zero visual loss!)
    // ------------------------------------------------------------------------
    if (use_gi && (!is_free_frame || p.gi_reset_pending)) {
        for (uint32_t c = 0u; c < 2u; ++c) {
            // Copy previous canonical [0] -> [1] so cs_gi_propagate reads [1] and writes canonical [0]!
            cmd->copyTexture(p.gi_rad_tex[c][1], nvrhi::TextureSlice(), p.gi_rad_tex[c][0], nvrhi::TextureSlice());

            {
                nvrhi::ComputeState cs;
                cs.pipeline = p.pso_gi_clear;
                cs.bindings = { p.bs_gi_clear };
                cmd->setComputeState(cs);
                cmd->dispatch((kGiVoxelsPerCascade + 63u) / 64u, 1u, 1u);
            }
            if (sp.base.total_instances > 0u) {
                nvrhi::ComputeState cs;
                cs.pipeline = p.pso_gi_splat_inst;
                cs.bindings = { p.bs_gi_splat_inst };
                cmd->setComputeState(cs);
                cmd->setPushConstants(&c, sizeof(c));
                cmd->dispatch((sp.base.total_instances + 63u) / 64u, 1u, 1u);
            }
            if (sp.base.light_count > 0u) {
                nvrhi::ComputeState cs;
                cs.pipeline = p.pso_gi_splat_lgt;
                cs.bindings = { p.bs_gi_splat_lgt };
                cmd->setComputeState(cs);
                cmd->setPushConstants(&c, sizeof(c));
                cmd->dispatch((sp.base.light_count + 63u) / 64u, 1u, 1u);
            }
            {
                nvrhi::ComputeState cs;
                cs.pipeline = p.pso_gi_prop;
                cs.bindings = { p.bs_gi_prop[c][0] };
                cmd->setComputeState(cs);
                cmd->setPushConstants(&c, sizeof(c));
                cmd->dispatch(TR_RHI_GI_DIM_XZ / 4u, TR_RHI_GI_DIM_Y / 4u, TR_RHI_GI_DIM_XZ / 4u);
            }
        }
        p.gi_reset_pending = false;
    }

    sc.lighting_stats.vsm_active = use_vsm ? 1u : 0u;
    sc.lighting_stats.clustered_active = use_clustered ? 1u : 0u;
    sc.lighting_stats.active_lights = sp.base.light_count + (sc.phase14_stats.gpu_bolt_lights_active ? sc.phase14_stats.gpu_bolt_lights_emitted : 0u);
    sc.lighting_stats.gi_active = use_gi ? 1u : 0u;
    sc.lighting_stats.vsm_draws = out_vsm_draws;
    sc.lighting_stats.lighting_pass_us = now_us() - tp0;
}

bool encode_phase4_async_volumetrics(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    const GpuSceneParamsV2 &sp,
    const TrRhiPointLight *lights,
    size_t light_count,
    bool use_volumetrics,
    bool is_free_frame,
    bool cam_static,
    Phase4AsyncVolHandoff &out_handoff)
{
    out_handoff = {};
    auto &sc = *ctx.scene;
    auto &p = *sc.p4;
    sc.lighting_stats.volumetrics_active = use_volumetrics ? 1u : 0u;
    sc.nextgen_stats.smoke_active_domains = 0u;
    sc.nextgen_stats.smoke_froxel_injected = 0u;
    if (!use_volumetrics) {
        p.froxel_valid = false;
        return false;
    }

    const uint64_t tv0 = now_us();

    // 1. Multi-Domain 3D Navier-Stokes Fluid Smoke (up to 4 spatially separated 32^3 domains on Async Compute)
    //    Runs BEFORE cs_froxel_inject so curling smoke density & blackbody fire inject directly into Froxels!
    Phase4State::GpuSmokeDomainsParams dom_cb = {};
    uint32_t active_domains = 0u;
    bool smoke_stepped = false;
    const bool is_space = ((sp.base.feature_flags & TR_RHI_FEAT_SPACE_SKY) != 0u) || ((sp.base.feature_flags & TR_RHI_FEAT_LOW_ORBIT) != 0u);
    const bool is_land  = ((sp.base.feature_flags & TR_RHI_FEAT_ATMO_SKY) != 0u);
    const uint32_t max_doms = std::clamp<uint32_t>(sc.nextgen_cfg.max_smoke_domains ? sc.nextgen_cfg.max_smoke_domains : Phase4State::kSmokeDomains, 1u, Phase4State::kSmokeDomains);

    if ((is_space || is_land) && p.pso_smoke_advect && p.pso_smoke_div && p.pso_smoke_jacobi && p.pso_smoke_proj && p.pso_smoke_comp && p.smoke_domains[0].bs_comp) {
        float dt = (p.smoke_last_time > 0.0f) ? (sp.base.time_sec - p.smoke_last_time) : 0.0167f;
        p.smoke_last_time = sp.base.time_sec;
        if (!(dt > 0.0005f && dt < 0.15f)) dt = 0.0167f;

        const float half_ext = is_space ? 170.0f : 68.0f;
        const float min_sep2 = (half_ext * 0.85f) * (half_ext * 0.85f);
        const float score_thresh = is_land ? 0.45f : 1.8f;

        struct EmitterCand {
            float score;
            float pos[3];
            float rad;
            float power;
        };
        std::vector<EmitterCand> cands;
        if (lights && light_count > 0u) {
            const size_t cap = std::min<size_t>(light_count, TR_RHI_MAX_LIGHTS);
            cands.reserve(32u);
            for (size_t i = 0u; i < cap; ++i) {
                const auto &L = lights[i];
                const float raw_i = L.color_intensity[3];
                const float rad = L.pos_radius[3];
                const bool explicit_combust = (raw_i <= -2.01f);
                // Strictly require explicit combustion markers (`intensity <= -2.0`) in both Land & Space
                // so healthy ship thrusters, headlights & base floodlights never spawn smoke domains!
                if (!explicit_combust) continue;
                const float inten = -(raw_i + 2.0f);
                if (inten <= 0.12f || rad <= 2.5f) continue;
                const float warmth = explicit_combust ? 1.0f : std::max(0.0f, L.color_intensity[0] - L.color_intensity[2] * 0.65f);
                const float dx = L.pos_radius[0] - sp.base.cam_pos[0];
                const float dy = L.pos_radius[1] - sp.base.cam_pos[1];
                const float dz = L.pos_radius[2] - sp.base.cam_pos[2];
                const float cdist = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (cdist > (is_space ? 3800.0f : 1400.0f)) continue;
                const float score = explicit_combust
                    ? (inten * 2.2f * std::min(2.2f, std::max(0.6f, rad / 22.0f)))
                    : (inten * (0.28f + warmth * 1.45f) * std::min(2.2f, rad / 90.0f));
                if (score > score_thresh) {
                    EmitterCand ec = {};
                    ec.score = score;
                    ec.pos[0] = L.pos_radius[0];
                    ec.pos[1] = L.pos_radius[1];
                    ec.pos[2] = L.pos_radius[2];
                    ec.rad = std::clamp(rad * (is_space ? 0.24f : 0.32f), is_space ? 22.0f : 7.0f, is_space ? 78.0f : 26.0f);
                    ec.power = std::clamp(explicit_combust ? (inten * 0.55f) : (score * 0.14f), 0.28f, 2.0f);
                    cands.push_back(ec);
                }
            }
        }
        std::sort(cands.begin(), cands.end(), [](const EmitterCand &a, const EmitterCand &b) {
            return a.score > b.score;
        });

        // Greedy spatial clustering: select up to max_doms well-separated combustion plumes
        EmitterCand selected[Phase4State::kSmokeDomains] = {};
        uint32_t sel_count = 0u;
        for (const auto &ec : cands) {
            if (sel_count >= max_doms) break;
            bool too_close = false;
            for (uint32_t j = 0u; j < sel_count; ++j) {
                float dx = ec.pos[0] - selected[j].pos[0];
                float dy = ec.pos[1] - selected[j].pos[1];
                float dz = ec.pos[2] - selected[j].pos[2];
                if (dx * dx + dy * dy + dz * dz < min_sep2) {
                    too_close = true;
                    break;
                }
            }
            if (!too_close) {
                selected[sel_count++] = ec;
            }
        }

        // Match selected emitters to existing active domains by proximity to prevent domain-swap pops
        bool dom_claimed[Phase4State::kSmokeDomains] = {};
        float dom_power[Phase4State::kSmokeDomains] = {};
        bool sel_assigned[Phase4State::kSmokeDomains] = {};
        for (uint32_t s = 0u; s < sel_count; ++s) {
            int best_d = -1;
            float best_d2 = (half_ext * 1.15f) * (half_ext * 1.15f);
            for (uint32_t d = 0u; d < max_doms; ++d) {
                if (dom_claimed[d] || !p.smoke_domains[d].initialized || p.smoke_domains[d].cooldown_sec <= 0.01f) continue;
                float dx = selected[s].pos[0] - p.smoke_domains[d].emitter_pos[0];
                float dy = selected[s].pos[1] - p.smoke_domains[d].emitter_pos[1];
                float dz = selected[s].pos[2] - p.smoke_domains[d].emitter_pos[2];
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_d = static_cast<int>(d);
                }
            }
            if (best_d >= 0) {
                auto &dom = p.smoke_domains[best_d];
                dom.emitter_pos[0] = selected[s].pos[0];
                dom.emitter_pos[1] = selected[s].pos[1];
                dom.emitter_pos[2] = selected[s].pos[2];
                dom.emitter_rad    = selected[s].rad;
                dom.cooldown_sec   = is_land ? 4.5f : 5.5f;
                dom_claimed[best_d] = true;
                dom_power[best_d]   = selected[s].power;
                sel_assigned[s]     = true;
            }
        }
        // Assign remaining emitters to idle or lowest-cooldown domains
        for (uint32_t s = 0u; s < sel_count; ++s) {
            if (sel_assigned[s]) continue;
            int pick_d = -1;
            float min_cd = 1e9f;
            for (uint32_t d = 0u; d < max_doms; ++d) {
                if (dom_claimed[d]) continue;
                if (p.smoke_domains[d].cooldown_sec < min_cd) {
                    min_cd = p.smoke_domains[d].cooldown_sec;
                    pick_d = static_cast<int>(d);
                }
            }
            if (pick_d >= 0) {
                auto &dom = p.smoke_domains[pick_d];
                dom.emitter_pos[0] = selected[s].pos[0];
                dom.emitter_pos[1] = selected[s].pos[1];
                dom.emitter_pos[2] = selected[s].pos[2];
                dom.emitter_rad    = selected[s].rad;
                dom.cooldown_sec   = is_land ? 4.5f : 5.5f;
                dom_claimed[pick_d] = true;
                dom_power[pick_d]   = selected[s].power;
            }
        }
        for (uint32_t d = 0u; d < Phase4State::kSmokeDomains; ++d) {
            if (d >= max_doms) {
                p.smoke_domains[d].cooldown_sec = 0.0f;
                continue;
            }
            if (!dom_claimed[d]) {
                p.smoke_domains[d].cooldown_sec = std::max(0.0f, p.smoke_domains[d].cooldown_sec - dt);
            }
        }

        const uint32_t dg = Phase4State::kSmokeDim / 4u;
        for (uint32_t d = 0u; d < max_doms; ++d) {
            auto &dom = p.smoke_domains[d];
            if (dom.cooldown_sec <= 0.01f) continue;
            smoke_stepped = true; // Includes first-frame/reset advection before a domain is composited.

            float target_c[3] = {
                dom.emitter_pos[0],
                dom.emitter_pos[1] + (is_space ? 0.0f : half_ext * 0.52f),
                dom.emitter_pos[2]
            };
            float shift_uvw[3] = { 0.0f, 0.0f, 0.0f };
            bool need_reset = !dom.initialized;
            if (!need_reset) {
                float dx = target_c[0] - dom.domain_center[0];
                float dy = target_c[1] - dom.domain_center[1];
                float dz = target_c[2] - dom.domain_center[2];
                float jump = std::sqrt(dx * dx + dy * dy + dz * dz);
                if (jump > half_ext * 1.15f) {
                    need_reset = true;
                } else {
                    float lerp_f = std::min(1.0f, dt * 3.0f);
                    float next_c[3] = {
                        dom.domain_center[0] + dx * lerp_f,
                        dom.domain_center[1] + dy * lerp_f,
                        dom.domain_center[2] + dz * lerp_f
                    };
                    float inv_span = 0.5f / half_ext;
                    shift_uvw[0] = (next_c[0] - dom.domain_center[0]) * inv_span;
                    shift_uvw[1] = (next_c[1] - dom.domain_center[1]) * inv_span;
                    shift_uvw[2] = (next_c[2] - dom.domain_center[2]) * inv_span;
                    dom.domain_center[0] = next_c[0];
                    dom.domain_center[1] = next_c[1];
                    dom.domain_center[2] = next_c[2];
                }
            }
            if (need_reset) {
                dom.domain_center[0] = target_c[0];
                dom.domain_center[1] = target_c[1];
                dom.domain_center[2] = target_c[2];
                dom.initialized = true;
            }

            // Copy canonical [0] -> snapshot [1] so advection reads [1] and writes canonical [0]
            cmd->copyTexture(dom.vel_tex[1], nvrhi::TextureSlice(), dom.vel_tex[0], nvrhi::TextureSlice());
            cmd->copyTexture(dom.den_tex[1], nvrhi::TextureSlice(), dom.den_tex[0], nvrhi::TextureSlice());

            Phase4State::SmokePush push = {};
            push.domain_center_half[0] = dom.domain_center[0];
            push.domain_center_half[1] = dom.domain_center[1];
            push.domain_center_half[2] = dom.domain_center[2];
            push.domain_center_half[3] = half_ext;
            push.emitter_pos_rad[0] = dom.emitter_pos[0];
            push.emitter_pos_rad[1] = dom.emitter_pos[1];
            push.emitter_pos_rad[2] = dom.emitter_pos[2];
            push.emitter_pos_rad[3] = dom.emitter_rad;
            push.sim_params[0] = dt;
            push.sim_params[1] = is_space ? 1.0f : 0.0f;
            push.sim_params[2] = dom_power[d];
            push.sim_params[3] = need_reset ? 1.0f : 0.0f;
            push.shift_and_gain[0] = shift_uvw[0];
            push.shift_and_gain[1] = shift_uvw[1];
            push.shift_and_gain[2] = shift_uvw[2];
            push.shift_and_gain[3] = std::min(1.0f, dom.cooldown_sec * 0.45f) * (is_space ? 0.85f : 1.05f);

            {
                nvrhi::ComputeState cs;
                cs.pipeline = p.pso_smoke_advect;
                cs.bindings = { dom.bs_advect };
                cmd->setComputeState(cs);
                cmd->setPushConstants(&push, sizeof(push));
                cmd->dispatch(dg, dg, dg);
            }
            if (!need_reset) {
                {
                    nvrhi::ComputeState cs;
                    cs.pipeline = p.pso_smoke_div;
                    cs.bindings = { p.bs_smoke_div };
                    cmd->setComputeState(cs);
                    cmd->dispatch(dg, dg, dg);
                }
                for (int it = 0; it < 4; ++it) {
                    nvrhi::ComputeState cs;
                    cs.pipeline = p.pso_smoke_jacobi;
                    cs.bindings = { p.bs_smoke_jacobi[it & 1] };
                    cmd->setComputeState(cs);
                    cmd->dispatch(dg, dg, dg);
                }
                {
                    nvrhi::ComputeState cs;
                    cs.pipeline = p.pso_smoke_proj;
                    cs.bindings = { dom.bs_proj };
                    cmd->setComputeState(cs);
                    cmd->dispatch(dg, dg, dg);
                }
                if (out_handoff.active_smoke_count < Phase4AsyncVolHandoff::kMaxSmokeDomains) {
                    const uint32_t hk = out_handoff.active_smoke_count++;
                    out_handoff.smoke_domain_idx[hk] = d;
                    out_handoff.smoke_nxt[hk] = 0u;
                    static_assert(sizeof(out_handoff.smoke_push[0]) == sizeof(Phase4State::SmokePush), "SmokePush handoff size mismatch");
                    std::memcpy(out_handoff.smoke_push[hk], &push, sizeof(push));
                }
                dom_cb.center_half[d][0] = dom.domain_center[0];
                dom_cb.center_half[d][1] = dom.domain_center[1];
                dom_cb.center_half[d][2] = dom.domain_center[2];
                dom_cb.center_half[d][3] = half_ext;
                dom_cb.gain_mode[d][0]   = push.shift_and_gain[3];
                dom_cb.gain_mode[d][1]   = is_space ? 1.0f : 0.0f;
                dom_cb.gain_mode[d][2]   = is_space ? 0.018f : 0.032f;
                dom_cb.gain_mode[d][3]   = is_space ? 0.14f : 0.22f;
                ++active_domains;
            } else {
                cmd->clearTextureFloat(dom.vel_tex[0], nvrhi::AllSubresources, nvrhi::Color(0.0f));
            }
        }
    }
    // Check after emitter matching and cooldown, including a final clean inject
    // when the last plume expires. Reuse never rotates the scatter history.
    if (is_free_frame && cam_static && p.froxel_valid && !smoke_stepped && p.cached_vol_handoff.active_smoke_count == 0u) {
        out_handoff = p.cached_vol_handoff;
        return false; // No queue submission; composite still runs against this frame's depth and HDR.
    }
    cmd->writeBuffer(p.smoke_domains_cb, &dom_cb, sizeof(dom_cb));
    sc.nextgen_stats.smoke_active_domains = active_domains;
    sc.nextgen_stats.smoke_froxel_injected = (active_domains > 0u) ? 1u : 0u;

    // 2. 160x90x64 Froxel Volumetric Fog & God-Rays (consumes all 4 freshly-advected Navier-Stokes smoke domains!)
    const uint32_t fw = p.frox_idx;
    {
        nvrhi::ComputeState cs;
        cs.pipeline = p.pso_froxel_inject;
        cs.bindings = { p.bs_froxel_inject[0][0][fw] };
        cmd->setComputeState(cs);
        cmd->dispatch((TR_RHI_FROXEL_X + 3u) / 4u, (TR_RHI_FROXEL_Y + 3u) / 4u, (TR_RHI_FROXEL_Z + 3u) / 4u);
    }
    {
        nvrhi::ComputeState cs;
        cs.pipeline = p.pso_froxel_int;
        cs.bindings = { p.bs_froxel_int[fw] };
        cmd->setComputeState(cs);
        cmd->dispatch((TR_RHI_FROXEL_X + 7u) / 8u, (TR_RHI_FROXEL_Y + 7u) / 8u, 1u);
    }
    p.frox_idx ^= 1u;
    out_handoff.run_vol_apply = true;
    p.cached_vol_handoff = out_handoff;
    p.froxel_valid = true;

    sc.lighting_stats.lighting_pass_us += (now_us() - tv0);
    return true;
}

void encode_phase4_composite_volumetrics(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    const Phase4AsyncVolHandoff &handoff)
{
    if (!handoff.run_vol_apply && handoff.active_smoke_count == 0u) return;
    auto &sc = *ctx.scene;
    auto &p = *sc.p4;
    const uint64_t tv0 = now_us();
    if (handoff.run_vol_apply && p.pso_vol_apply && p.bs_vol_apply) {
        nvrhi::ComputeState cs;
        cs.pipeline = p.pso_vol_apply;
        cs.bindings = { p.bs_vol_apply };
        cmd->setComputeState(cs);
        cmd->dispatch((sc.render_w + 7u) / 8u, (sc.render_h + 7u) / 8u, 1u);
    }
    for (uint32_t k = 0u; k < handoff.active_smoke_count && k < Phase4AsyncVolHandoff::kMaxSmokeDomains; ++k) {
        const uint32_t d = handoff.smoke_domain_idx[k];
        if (d < Phase4State::kSmokeDomains && p.pso_smoke_comp && p.smoke_domains[d].bs_comp) {
            nvrhi::ComputeState cs;
            cs.pipeline = p.pso_smoke_comp;
            cs.bindings = { p.smoke_domains[d].bs_comp };
            cmd->setComputeState(cs);
            cmd->setPushConstants(handoff.smoke_push[k], sizeof(handoff.smoke_push[k]));
            cmd->dispatch((sc.render_w + 7u) / 8u, (sc.render_h + 7u) / 8u, 1u);
        }
    }
    sc.lighting_stats.lighting_pass_us += (now_us() - tv0);
}

void encode_phase4_post_scene_volumetrics(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    const GpuSceneParamsV2 &sp,
    const GpuLightingParams &,
    const TrRhiPointLight *lights,
    size_t light_count,
    bool use_volumetrics,
    bool is_free_frame,
    bool cam_static)
{
    Phase4AsyncVolHandoff handoff = {};
    encode_phase4_async_volumetrics(ctx, cmd, sp, lights, light_count, use_volumetrics, is_free_frame, cam_static, handoff);
    encode_phase4_composite_volumetrics(ctx, cmd, handoff);
}

void flush_phase4_post_execute(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->p4 || !ctx.device) return;
    auto &p = *ctx.scene->p4;
    if (p.vsm_counters_pending_slot >= 0) {
        const uint32_t slot = static_cast<uint32_t>(p.vsm_counters_pending_slot) & 1u;
        if (p.vsm_counters_event[slot]) {
            ctx.device->setEventQuery(p.vsm_counters_event[slot], nvrhi::CommandQueue::Graphics);
            p.vsm_counters_in_flight[slot] = true;
            p.vsm_counters_write_idx = slot ^ 1u;
        }
        p.vsm_counters_pending_slot = -1;
    }
    if (p.bolt_count_pending_slot >= 0) {
        const uint32_t slot = static_cast<uint32_t>(p.bolt_count_pending_slot) & 1u;
        if (p.bolt_count_event[slot]) {
            ctx.device->setEventQuery(p.bolt_count_event[slot], nvrhi::CommandQueue::Graphics);
            p.bolt_count_in_flight[slot] = true;
            p.bolt_count_write_idx = slot ^ 1u;
        }
        p.bolt_count_pending_slot = -1;
    }
}

} // namespace threert_rhi

extern "C" {

uint32_t tr_rhi_set_terrain_layers(uint64_t handle, const uint32_t *packed_layers, uint32_t count) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    std::memset(ctx->scene->terrain_layers, 0, sizeof(ctx->scene->terrain_layers));
    if (packed_layers && count > 0u) {
        const uint32_t n = std::min<uint32_t>(count, 64u);
        std::memcpy(ctx->scene->terrain_layers, packed_layers, static_cast<size_t>(n) * sizeof(uint32_t));
    }
    return 1u;
}

uint32_t tr_rhi_configure_lighting(uint64_t handle, const TrRhiLightingConfig *cfg) {
    if (!handle || !cfg) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->p4) return 0u;
    auto &sc = *ctx->scene;
    const bool toggled_vsm = (cfg->enable_vsm != sc.lighting_cfg.enable_vsm);
    const bool toggled_gi  = (cfg->enable_gi  != sc.lighting_cfg.enable_gi);
    if (std::memcmp(&sc.lighting_cfg, cfg, sizeof(*cfg)) != 0) {
        sc.cached_lp_valid = false;
        sc.p4->froxel_valid = false;
    }
    sc.lighting_cfg = *cfg;
    if (toggled_vsm || toggled_gi) {
        threert_rhi::reset_phase4_history(*ctx);
    }
    return 1u;
}

uint32_t tr_rhi_lighting_stats(uint64_t handle, TrRhiLightingStats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->p4) return 0u;
    threert_rhi::poll_vsm_counters_internal(*ctx);
    *stats_out = ctx->scene->lighting_stats;
    return 1u;
}

} // extern "C"
