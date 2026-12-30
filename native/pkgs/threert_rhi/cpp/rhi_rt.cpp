// Three-Rattle Native RHI — Phase 5 Hardware Ray Tracing (DXR 1.1 / Vulkan 1.3 RayQuery)
// Implements:
//   1. Budgeted On-Demand Static BLAS Build & Compaction (zero-copy over Phase 2 unified mega-buffers)
//   2. Dynamic GPU-Skinned Compute Vertex Skinning + BLAS Refit (`PerformUpdate`) for Skinned Characters/Walkers
//   3. Per-Frame TLAS Rebuild over live tactical instances with exact instanceID -> InstanceData mapping
//   4. Inline RayQuery Specular Reflections (full mega-buffer vertex/index/bindless texture hit shading +
//      1-tap reflected shadows + dynamic combat lights), Soft Area-Light Sun Shadows, and Hybrid 1-Bounce RTGI
//   5. NRD/SVGF-Architecture Motion-Vector Spatiotemporal Denoiser + 2-Pass Edge-Stopping A-Trous Filter
//   6. Graceful non-RT GPU fallback (zero crashes, clean Raster + 16K VSM + Brixel GI continuity)
#include "rhi_internal.h"
#include "rhi_pso_parallel.h"

#include "g_rt_skin_cs_dxil.h"
#include "g_rt_trace_cs_dxil.h"
#include "g_rt_temporal_cs_dxil.h"
#include "g_rt_atrous_cs_dxil.h"
#include "g_rt_composite_cs_dxil.h"
#include "g_restir_di_temp_cs_dxil.h"
#include "g_restir_di_spat_cs_dxil.h"
#include "g_restir_gi_temp_cs_dxil.h"
#include "g_restir_gi_spat_cs_dxil.h"
#include "g_pathtrace_cs_dxil.h"
#include "g_tlas_build_cs_dxil.h"

#include "g_rt_skin_cs_spv.h"
#include "g_rt_trace_cs_spv.h"
#include "g_rt_temporal_cs_spv.h"
#include "g_rt_atrous_cs_spv.h"
#include "g_rt_composite_cs_spv.h"
#include "g_restir_di_temp_cs_spv.h"
#include "g_restir_di_spat_cs_spv.h"
#include "g_restir_gi_temp_cs_spv.h"
#include "g_restir_gi_spat_cs_spv.h"
#include "g_pathtrace_cs_spv.h"
#include "g_tlas_build_cs_spv.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace threert_rhi {

namespace {

struct alignas(16) RtSkinPushCpu {
    uint32_t base_vertex;
    uint32_t vertex_count;
    uint32_t skin_base;
    uint32_t dst_offset;
};
static_assert(sizeof(RtSkinPushCpu) == 16u, "RtSkinPushCpu size mismatch");

struct alignas(16) GpuRestirDiReservoir {
    uint32_t light_idx;
    float    weight_sum;
    float    W;
    float    M;
    float    light_pos[3];
    float    vis_conf;
};
static_assert(sizeof(GpuRestirDiReservoir) == 32u, "GpuRestirDiReservoir size mismatch");

struct alignas(16) GpuRestirDiTmpReservoir {
    uint32_t light_idx;
    float    weight_sum;
    float    W;
    float    M;
};
static_assert(sizeof(GpuRestirDiTmpReservoir) == 16u, "GpuRestirDiTmpReservoir size mismatch");

struct alignas(16) GpuRestirGiReservoir {
    float sample_pos[3];
    float W;
    float sample_nrm[3];
    float M;
    float radiance[3];
    float weight_sum;
};
static_assert(sizeof(GpuRestirGiReservoir) == 48u, "GpuRestirGiReservoir size mismatch");

struct alignas(16) GpuPathtraceParams {
    uint32_t pt_meta[4]; // x=w, y=h, z=sample_idx, w=max_bounces
    float    pt_lens[4]; // x=aperture, y=focus_dist, z=exposure_override, w=frame_seed
};
static_assert(sizeof(GpuPathtraceParams) == 32u, "GpuPathtraceParams size mismatch");

struct alignas(16) GpuBlasMetaCpu {
    uint32_t blas_va_lo;
    uint32_t blas_va_hi;
    float    bound_radius;
    uint32_t pbr_flags;
};
static_assert(sizeof(GpuBlasMetaCpu) == 16u, "GpuBlasMetaCpu size mismatch");

struct alignas(16) TlasBuildPushCpu {
    float    cam_pos_prune[4];
    uint32_t instance_count;
    uint32_t max_meshes;
    uint32_t flags;
    uint32_t pad0;
};
static_assert(sizeof(TlasBuildPushCpu) == 32u, "TlasBuildPushCpu size mismatch");

inline uint64_t hash_bytes_64(uint64_t h, const void *p, size_t n) {
    const auto *b = reinterpret_cast<const uint8_t *>(p);
    for (size_t i = 0u; i < n; ++i) {
        h ^= static_cast<uint64_t>(b[i]);
        h *= 0x00000100000001b3ull;
    }
    return h;
}

struct BlasEntry {
    nvrhi::rt::AccelStructHandle blas;
    nvrhi::BufferHandle          posed_vb;       // Only used for skinned meshes (float3 * vertex_count)
    nvrhi::BindingSetHandle      bs_skin;        // Bound to posed_vb + mega_vb_skinned + skin_mats_buf
    uint32_t                     built_base_v = 0u;
    uint32_t                     built_first_i = 0u;
    uint32_t                     built_vcount = 0u;
    uint32_t                     built_icount = 0u;
    uint32_t                     built_kind = 0u;
    uint32_t                     last_skin_slot = 0u;
    bool                         dirty = true;
    bool                         compacted = false;
    bool                         skinned_needs_refit = true;
};

struct SkinnedRefitCandidate {
    uint32_t mesh_id;
    uint32_t skin_base;
    float    dist_sq;
};

void model_col_to_affine_row3x4(const float col_m[16], nvrhi::rt::AffineTransform &out_t) {
    out_t[0]  = col_m[0];  out_t[1]  = col_m[4];  out_t[2]  = col_m[8];  out_t[3]  = col_m[12];
    out_t[4]  = col_m[1];  out_t[5]  = col_m[5];  out_t[6]  = col_m[9];  out_t[7]  = col_m[13];
    out_t[8]  = col_m[2];  out_t[9]  = col_m[6];  out_t[10] = col_m[10]; out_t[11] = col_m[14];
}

uint32_t float_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

void set_default_rt_config(TrRhiRayTracingConfig &cfg) {
    cfg.enable_rt_reflections = 0u;
    cfg.enable_rt_shadows     = 0u;
    cfg.enable_rt_gi          = 0u;
    cfg.half_res              = 1u;
    cfg.max_tlas_instances    = 8192u;
    cfg.blas_build_budget     = 128u;
    cfg.denoise_passes        = 2u;
    cfg.reset_history         = 1u;
    cfg.reflection_intensity  = 1.0f;
    cfg.roughness_cutoff      = 0.72f;
    cfg.max_ray_distance      = 180.0f;
    cfg.shadow_sun_radius     = 0.018f;
    cfg.shadow_blend          = 0.85f;
    cfg.rt_gi_intensity       = 0.75f;
    cfg.temporal_alpha        = 0.14f;
    cfg.normal_bias           = 0.06f;
}

} // namespace

struct Phase5RtState {
    bool hw_supported = false;
    uint32_t trace_w = 0u;
    uint32_t trace_h = 0u;
    uint32_t hist_idx = 0u;
    bool hist_reset_pending = true;
    bool mesh_info_dirty = true;
    bool trace_bs_dirty = true;

    // Acceleration Structures
    std::vector<BlasEntry> blas_entries;
    nvrhi::rt::AccelStructHandle tlas;
    size_t tlas_cap = 0u;
    std::vector<nvrhi::rt::InstanceDesc> tlas_inst_scratch;
    std::vector<uint8_t> seen_mesh_scratch;
    std::vector<SkinnedRefitCandidate> refit_candidates_scratch;
    std::vector<int32_t> refit_slot_map_scratch;
    // Phase 5.1 + 11.3: Cached static TLAS instance descriptors with camera-cell distance/radius pruning!
    std::vector<nvrhi::rt::InstanceDesc> static_tlas_cache;
    size_t static_tlas_source_count = 0u;
    bool static_tlas_valid = false;
    bool static_tlas_complete = false;
    float static_tlas_prune_cam[3] = { 0.0f, 0.0f, 0.0f };
    float static_tlas_prune_dist = 0.0f;
    uint32_t static_tlas_pruned_count = 0u;
    uint32_t last_pruned_count = 0u;
    // Deferred fence-gated retirement rings (8 slots) so replaced BLAS/posed_vb/binding sets are NEVER freed while GPU frames are in flight!
    std::vector<nvrhi::rt::AccelStructHandle> retired_blas[8];
    std::vector<nvrhi::BufferHandle>          retired_bufs[8];
    std::vector<nvrhi::BindingSetHandle>      retired_bsets[8];
    uint64_t                                  retired_slot_fence[8] = {};
    uint64_t diag_frame = 0u;
    uint32_t diag_tlas_n = 0u;
    uint32_t diag_built_static = 0u;
    uint32_t diag_built_skinned = 0u;
    uint32_t diag_refits = 0u;
    float    diag_max_pos = 0.0f;
    float    diag_max_scale = 0.0f;
    float    diag_min_det = 1e9f;

    // GPU Buffers
    nvrhi::BufferHandle rt_cb;
    nvrhi::BufferHandle rt_atrous_cb[3];
    nvrhi::BufferHandle rt_mesh_info_buf;
    std::vector<GpuRtMeshInfo> rt_mesh_info_scratch;

    // Shaders
    nvrhi::ShaderHandle cs_rt_skin;
    nvrhi::ShaderHandle cs_rt_trace;
    nvrhi::ShaderHandle cs_rt_temporal;
    nvrhi::ShaderHandle cs_rt_atrous;
    nvrhi::ShaderHandle cs_rt_composite;

    // Binding Layouts
    nvrhi::BindingLayoutHandle bl_rt_skin;
    nvrhi::BindingLayoutHandle bl_rt_trace;
    nvrhi::BindingLayoutHandle bl_rt_temporal;
    nvrhi::BindingLayoutHandle bl_rt_atrous;
    nvrhi::BindingLayoutHandle bl_rt_composite;

    // Pipelines
    nvrhi::ComputePipelineHandle pso_rt_skin;
    nvrhi::ComputePipelineHandle pso_rt_trace;
    nvrhi::ComputePipelineHandle pso_rt_temporal;
    nvrhi::ComputePipelineHandle pso_rt_atrous;
    nvrhi::ComputePipelineHandle pso_rt_composite;

    // Resolution-Dependent Textures & Binding Sets
    nvrhi::TextureHandle rt_raw_tex;
    nvrhi::TextureHandle rt_gi_raw_tex;
    nvrhi::TextureHandle rt_hist_tex[2];
    nvrhi::TextureHandle rt_gi_hist_tex[2];
    nvrhi::TextureHandle rt_depth_hist_tex[2];
    nvrhi::TextureHandle rt_atrous_tmp_tex;
    nvrhi::TextureHandle rt_denoised_tex;
    nvrhi::TextureHandle rt_dummy_tex;

    nvrhi::BindingSetHandle bs_rt_trace;
    nvrhi::BindingSetHandle bs_rt_temporal[2];
    nvrhi::BindingSetHandle bs_rt_atrous_h0_to_tmp;
    nvrhi::BindingSetHandle bs_rt_atrous_h1_to_tmp;
    nvrhi::BindingSetHandle bs_rt_atrous_h0_to_den;
    nvrhi::BindingSetHandle bs_rt_atrous_h1_to_den;
    nvrhi::BindingSetHandle bs_rt_atrous_tmp_to_den;
    nvrhi::BindingSetHandle bs_rt_atrous_den_to_tmp;
    nvrhi::BindingSetHandle bs_rt_composite[2];
    nvrhi::BindingSetHandle bs_rt_composite_raw[2];
    bool last_composite_raw = false;
    struct PostBindings {
        nvrhi::BindingSetHandle native;
        nvrhi::BindingSetHandle upscaled;
    } post_filtered, post_raw[2];

    // Phase 6.2 ReSTIR DI & ReSTIR GI Spatiotemporal Reservoir Resources
    nvrhi::ShaderHandle          cs_restir_di_temp;
    nvrhi::ShaderHandle          cs_restir_di_spat;
    nvrhi::ShaderHandle          cs_restir_gi_temp;
    nvrhi::ShaderHandle          cs_restir_gi_spat;
    nvrhi::BindingLayoutHandle   bl_restir_di_temp;
    nvrhi::BindingLayoutHandle   bl_restir_di_spat;
    nvrhi::BindingLayoutHandle   bl_restir_gi_temp;
    nvrhi::BindingLayoutHandle   bl_restir_gi_spat;
    nvrhi::ComputePipelineHandle pso_restir_di_temp;
    nvrhi::ComputePipelineHandle pso_restir_di_spat;
    nvrhi::ComputePipelineHandle pso_restir_gi_temp;
    nvrhi::ComputePipelineHandle pso_restir_gi_spat;
    nvrhi::BufferHandle          restir_di_buf[2];
    nvrhi::BufferHandle          restir_di_tmp_buf;
    nvrhi::TextureHandle         restir_di_tex;
    nvrhi::BufferHandle          restir_gi_buf[2];
    nvrhi::BufferHandle          restir_gi_tmp_buf;
    nvrhi::BindingSetHandle      bs_restir_di_temp[2];
    nvrhi::BindingSetHandle      bs_restir_di_spat[2];
    nvrhi::BindingSetHandle      bs_restir_gi_temp[2];
    nvrhi::BindingSetHandle      bs_restir_gi_spat[2];

    // Phase 6.5 Unbiased Multi-Bounce DXR 1.1 Progressive Path Tracer
    nvrhi::ShaderHandle          cs_pathtrace;
    nvrhi::BindingLayoutHandle   bl_pathtrace;
    nvrhi::ComputePipelineHandle pso_pathtrace;
    nvrhi::BufferHandle          pt_cb;
    nvrhi::TextureHandle         pt_accum_tex;
    nvrhi::BindingSetHandle      bs_pathtrace;
    uint32_t                     pt_w = 0u;
    uint32_t                     pt_h = 0u;
    uint32_t                     pt_sample_count = 0u;
    uint64_t                     pt_last_scene_hash = 0ull;
    bool                         pt_reset_pending = true;

    // Phase 14.2: GPU TLAS Descriptor Build (`cs_tlas_build`) & In-Place PerformUpdate Refit
    nvrhi::BufferHandle          gpu_tlas_descs_buf;
    nvrhi::BufferHandle          gpu_blas_meta_buf;
    nvrhi::BufferHandle          gpu_tlas_stats_buf;
    nvrhi::BufferHandle          gpu_tlas_stats_staging[2];
    nvrhi::EventQueryHandle      gpu_tlas_stats_event[2];
    bool                         gpu_tlas_stats_in_flight[2] = { false, false };
    uint32_t                     gpu_tlas_stats_write_idx = 0u;
    int32_t                      gpu_tlas_stats_pending_slot = -1;
    uint32_t                     gpu_tlas_last_pruned = 0u;
    uint32_t                     gpu_tlas_last_active = 0u;
    nvrhi::ShaderHandle          cs_tlas_build;
    nvrhi::BindingLayoutHandle   bl_tlas_build;
    nvrhi::BindingSetHandle      bs_tlas_build;
    nvrhi::ComputePipelineHandle pso_tlas_build;
    std::vector<GpuBlasMetaCpu>  gpu_blas_meta_scratch;
    bool                         blas_meta_dirty = true;
    uint64_t                     blas_epoch = 1ull;
    bool                         gpu_tlas_built_once = false;
    size_t                       gpu_tlas_last_count = 0u;
    uint64_t                     gpu_tlas_last_topo_hash = 0ull;
    uint64_t                     gpu_tlas_last_blas_epoch = 0ull;
    uint64_t                     gpu_tlas_last_mesh_epoch = 0ull;
    size_t                       gpu_tlas_last_scan_m = 0u;
    size_t                       gpu_tlas_last_n_static = 0u;
    size_t                       gpu_tlas_last_n_dyn = 0u;
    bool                         gpu_tlas_last_has_skinned = false;
    size_t                       gpu_tlas_last_pose_count = 0u;
    uint32_t                     gpu_tlas_last_pose_instances = 0u;
    float                        gpu_tlas_last_pose_alpha = 0.0f;
    bool                         gpu_tlas_last_do_prune = false;
    float                        gpu_tlas_last_prune_dist = 0.0f;
    float                        gpu_tlas_last_cam_pos[3] = {};
    uint32_t                     gpu_tlas_refit_streak = 0u;
    uint32_t                     blas_built_total_cache = 0u;
    uint32_t                     blas_compacted_total_cache = 0u;
};

void Phase5RtDeleter::operator()(Phase5RtState *p) const {
    delete p;
}

namespace {

bool ensure_tlas_capacity(RhiContext &ctx, Phase5RtState &rt, size_t needed) {
    if (rt.tlas && rt.gpu_tlas_descs_buf && needed <= rt.tlas_cap) return true;
    size_t cap = std::max<size_t>(rt.tlas_cap ? rt.tlas_cap : 8192u, 8192u);
    while (cap < needed) cap *= 2u;

    nvrhi::rt::AccelStructDesc desc;
    desc.setTopLevelMaxInstances(cap)
        .setBuildFlags(
            nvrhi::rt::AccelStructBuildFlags::AllowUpdate |
            nvrhi::rt::AccelStructBuildFlags::PreferFastBuild |
            nvrhi::rt::AccelStructBuildFlags::AllowEmptyInstances)
        .setDebugName("Phase5_TLAS");
    auto new_tlas = ctx.device->createAccelStruct(desc);
    if (!new_tlas) return false;

    nvrhi::BufferDesc tbd;
    tbd.byteSize = static_cast<uint64_t>(cap) * 64u;
    tbd.structStride = 64u;
    tbd.canHaveUAVs = true;
    tbd.isAccelStructBuildInput = true;
    tbd.enableAutomaticStateTracking(nvrhi::ResourceStates::AccelStructBuildInput);
    tbd.debugName = "Phase14_GpuTlasDescs";
    auto new_descs = ctx.device->createBuffer(tbd);
    if (!new_descs) return false;

    rt.tlas = new_tlas;
    rt.gpu_tlas_descs_buf = new_descs;
    rt.tlas_cap = cap;
    rt.trace_bs_dirty = true;
    rt.gpu_tlas_built_once = false;
    rt.gpu_tlas_refit_streak = 0u;

    if (ctx.scene && rt.bl_tlas_build && rt.gpu_blas_meta_buf && rt.gpu_tlas_stats_buf) {
        nvrhi::BindingSetDesc bdt;
        bdt.addItem(nvrhi::BindingSetItem::PushConstants(0, sizeof(TlasBuildPushCpu)));
        bdt.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, ctx.scene->instance_buf));
        bdt.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, rt.gpu_blas_meta_buf));
        bdt.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, rt.gpu_tlas_descs_buf));
        bdt.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(1, rt.gpu_tlas_stats_buf));
        rt.bs_tlas_build = ctx.device->createBindingSet(bdt, rt.bl_tlas_build);
    }
    return true;
}

bool rebuild_rt_trace_binding_set(RhiContext &ctx, Phase5RtState &rt) {
    auto &sc = *ctx.scene;
    if (!rt.hw_supported || !rt.bl_rt_trace || !rt.tlas || !rt.rt_raw_tex || !rt.rt_gi_raw_tex) return false;
    if (!sc.mega_vb_rigid.buf || !sc.mega_vb_pbr.buf || !sc.mega_vb_skinned.buf || !sc.mega_ib.buf || !sc.skin_mats_buf) return false;

    nvrhi::IBuffer *lcb = nullptr;
    nvrhi::IBuffer *cl_grid = nullptr;
    nvrhi::IBuffer *cl_indices = nullptr;
    get_phase4_cluster_resources(sc, lcb, cl_grid, cl_indices);
    if (!lcb || !cl_grid || !cl_indices) return false;

    nvrhi::BindingSetDesc bd;
    bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
    bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(1, rt.rt_cb));
    bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(2, lcb));
    bd.addItem(nvrhi::BindingSetItem::RayTracingAccelStruct(0, rt.tlas));
    bd.addItem(nvrhi::BindingSetItem::Texture_SRV(1, sc.linear_depth_tex));
    bd.addItem(nvrhi::BindingSetItem::Texture_SRV(2, sc.gbuf_nrm_tex));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(3, sc.instance_buf));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(4, sc.draw_meta_buf));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(5, rt.rt_mesh_info_buf));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(6, sc.mega_vb_rigid.buf));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(7, sc.mega_vb_pbr.buf));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(8, sc.mega_ib.buf));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(9, sc.lights_buf));
    bd.addItem(nvrhi::BindingSetItem::Texture_SRV(10, sc.env_pmrem));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(11, sc.mega_vb_skinned.buf));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(12, sc.skin_mats_buf));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(13, cl_grid));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(14, cl_indices));
    bd.addItem(nvrhi::BindingSetItem::Sampler(0, sc.lin_sampler));
    bd.addItem(nvrhi::BindingSetItem::Sampler(1, sc.pbr_sampler));
    bd.addItem(nvrhi::BindingSetItem::Texture_UAV(0, rt.rt_raw_tex));
    bd.addItem(nvrhi::BindingSetItem::Texture_UAV(1, rt.rt_gi_raw_tex));
    rt.bs_rt_trace = ctx.device->createBindingSet(bd, rt.bl_rt_trace);
    if (!rt.bs_rt_trace) return false;

    // Rebuild ReSTIR DI & ReSTIR GI binding sets (depend on TLAS + cluster + mega-buffers)
    if (rt.bl_restir_di_temp && rt.bl_restir_di_spat && rt.restir_di_buf[0] && rt.restir_di_buf[1] && rt.restir_di_tmp_buf && rt.restir_di_tex) {
        for (uint32_t p = 0u; p < 2u; ++p) {
            uint32_t prev = p ^ 1u;
            nvrhi::BindingSetDesc bdt;
            bdt.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
            bdt.addItem(nvrhi::BindingSetItem::ConstantBuffer(1, rt.rt_cb));
            bdt.addItem(nvrhi::BindingSetItem::ConstantBuffer(2, lcb));
            bdt.addItem(nvrhi::BindingSetItem::RayTracingAccelStruct(0, rt.tlas));
            bdt.addItem(nvrhi::BindingSetItem::Texture_SRV(1, sc.linear_depth_tex));
            bdt.addItem(nvrhi::BindingSetItem::Texture_SRV(2, sc.gbuf_nrm_tex));
            bdt.addItem(nvrhi::BindingSetItem::Texture_SRV(3, sc.motion_tex));
            bdt.addItem(nvrhi::BindingSetItem::Texture_SRV(4, rt.rt_depth_hist_tex[prev]));
            bdt.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(5, sc.lights_buf));
            bdt.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(6, cl_grid));
            bdt.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(7, cl_indices));
            bdt.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(8, rt.restir_di_buf[prev]));
            bdt.addItem(nvrhi::BindingSetItem::Sampler(0, sc.lin_sampler));
            bdt.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, rt.restir_di_tmp_buf));
            rt.bs_restir_di_temp[p] = ctx.device->createBindingSet(bdt, rt.bl_restir_di_temp);

            nvrhi::BindingSetDesc bds;
            bds.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
            bds.addItem(nvrhi::BindingSetItem::ConstantBuffer(1, rt.rt_cb));
            bds.addItem(nvrhi::BindingSetItem::RayTracingAccelStruct(0, rt.tlas));
            bds.addItem(nvrhi::BindingSetItem::Texture_SRV(1, sc.linear_depth_tex));
            bds.addItem(nvrhi::BindingSetItem::Texture_SRV(2, sc.gbuf_nrm_tex));
            bds.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(5, sc.lights_buf));
            bds.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(8, rt.restir_di_tmp_buf));
            bds.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, rt.restir_di_buf[p]));
            bds.addItem(nvrhi::BindingSetItem::Texture_UAV(1, rt.restir_di_tex));
            rt.bs_restir_di_spat[p] = ctx.device->createBindingSet(bds, rt.bl_restir_di_spat);
            if (!rt.bs_restir_di_temp[p] || !rt.bs_restir_di_spat[p]) return false;
        }
    }
    if (rt.bl_restir_gi_temp && rt.bl_restir_gi_spat && rt.restir_gi_buf[0] && rt.restir_gi_buf[1] && rt.restir_gi_tmp_buf) {
        for (uint32_t p = 0u; p < 2u; ++p) {
            uint32_t prev = p ^ 1u;
            nvrhi::BindingSetDesc bdt;
            bdt.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
            bdt.addItem(nvrhi::BindingSetItem::ConstantBuffer(1, rt.rt_cb));
            bdt.addItem(nvrhi::BindingSetItem::RayTracingAccelStruct(0, rt.tlas));
            bdt.addItem(nvrhi::BindingSetItem::Texture_SRV(1, sc.linear_depth_tex));
            bdt.addItem(nvrhi::BindingSetItem::Texture_SRV(2, sc.gbuf_nrm_tex));
            bdt.addItem(nvrhi::BindingSetItem::Texture_SRV(3, sc.motion_tex));
            bdt.addItem(nvrhi::BindingSetItem::Texture_SRV(4, rt.rt_depth_hist_tex[prev]));
            bdt.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(5, sc.instance_buf));
            bdt.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(6, sc.draw_meta_buf));
            bdt.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(7, rt.rt_mesh_info_buf));
            bdt.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(8, sc.mega_vb_rigid.buf));
            bdt.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(9, sc.mega_vb_pbr.buf));
            bdt.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(10, sc.mega_ib.buf));
            bdt.addItem(nvrhi::BindingSetItem::Texture_SRV(11, sc.env_pmrem));
            bdt.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(12, rt.restir_gi_buf[prev]));
            bdt.addItem(nvrhi::BindingSetItem::Sampler(0, sc.lin_sampler));
            bdt.addItem(nvrhi::BindingSetItem::Sampler(1, sc.pbr_sampler));
            bdt.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, rt.restir_gi_tmp_buf));
            rt.bs_restir_gi_temp[p] = ctx.device->createBindingSet(bdt, rt.bl_restir_gi_temp);

            nvrhi::BindingSetDesc bds;
            bds.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
            bds.addItem(nvrhi::BindingSetItem::ConstantBuffer(1, rt.rt_cb));
            bds.addItem(nvrhi::BindingSetItem::RayTracingAccelStruct(0, rt.tlas));
            bds.addItem(nvrhi::BindingSetItem::Texture_SRV(1, sc.linear_depth_tex));
            bds.addItem(nvrhi::BindingSetItem::Texture_SRV(2, sc.gbuf_nrm_tex));
            bds.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(12, rt.restir_gi_tmp_buf));
            bds.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, rt.restir_gi_buf[p]));
            bds.addItem(nvrhi::BindingSetItem::Texture_UAV(1, rt.rt_gi_raw_tex));
            rt.bs_restir_gi_spat[p] = ctx.device->createBindingSet(bds, rt.bl_restir_gi_spat);
            if (!rt.bs_restir_gi_temp[p] || !rt.bs_restir_gi_spat[p]) return false;
        }
    }
    if (rt.bl_pathtrace && rt.pt_cb && rt.pt_accum_tex && sc.hdr_tex) {
        nvrhi::BindingSetDesc bdp;
        bdp.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bdp.addItem(nvrhi::BindingSetItem::ConstantBuffer(1, rt.pt_cb));
        bdp.addItem(nvrhi::BindingSetItem::RayTracingAccelStruct(0, rt.tlas));
        bdp.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sc.instance_buf));
        bdp.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(2, sc.draw_meta_buf));
        bdp.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(3, rt.rt_mesh_info_buf));
        bdp.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(4, sc.mega_vb_rigid.buf));
        bdp.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(5, sc.mega_vb_pbr.buf));
        bdp.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(6, sc.mega_ib.buf));
        bdp.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(7, sc.lights_buf));
        bdp.addItem(nvrhi::BindingSetItem::Texture_SRV(8, sc.env_pmrem));
        bdp.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(9, sc.mega_vb_skinned.buf));
        bdp.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(10, sc.skin_mats_buf));
        bdp.addItem(nvrhi::BindingSetItem::Sampler(0, sc.lin_sampler));
        bdp.addItem(nvrhi::BindingSetItem::Sampler(1, sc.pbr_sampler));
        bdp.addItem(nvrhi::BindingSetItem::Texture_UAV(0, rt.pt_accum_tex));
        bdp.addItem(nvrhi::BindingSetItem::Texture_UAV(1, sc.hdr_tex));
        rt.bs_pathtrace = ctx.device->createBindingSet(bdp, rt.bl_pathtrace);
    }

    rt.trace_bs_dirty = false;
    return true;
}

bool rebuild_rt_resolution_targets(RhiContext &ctx, Phase5RtState &rt, uint32_t tw, uint32_t th) {
    auto &sc = *ctx.scene;
    if (!rt.hw_supported) return true;
    tw = std::max(tw, 1u);
    th = std::max(th, 1u);

    auto make_rt_tex = [&](nvrhi::Format fmt, const char *name) {
        nvrhi::TextureDesc td;
        td.width = tw;
        td.height = th;
        td.format = fmt;
        td.isShaderResource = true;
        td.isUAV = true;
        td.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        td.debugName = name;
        return ctx.device->createTexture(td);
    };

    rt.rt_raw_tex        = make_rt_tex(nvrhi::Format::RGBA16_FLOAT, "Phase5_RtRaw");
    rt.rt_gi_raw_tex     = make_rt_tex(nvrhi::Format::RGBA16_FLOAT, "Phase5_RtGiRaw");
    rt.rt_hist_tex[0]    = make_rt_tex(nvrhi::Format::RGBA16_FLOAT, "Phase5_RtHist0");
    rt.rt_hist_tex[1]    = make_rt_tex(nvrhi::Format::RGBA16_FLOAT, "Phase5_RtHist1");
    rt.rt_gi_hist_tex[0] = make_rt_tex(nvrhi::Format::RGBA16_FLOAT, "Phase5_RtGiHist0");
    rt.rt_gi_hist_tex[1] = make_rt_tex(nvrhi::Format::RGBA16_FLOAT, "Phase5_RtGiHist1");
    rt.rt_depth_hist_tex[0] = make_rt_tex(nvrhi::Format::R32_FLOAT, "Phase5_RtDepth0");
    rt.rt_depth_hist_tex[1] = make_rt_tex(nvrhi::Format::R32_FLOAT, "Phase5_RtDepth1");
    rt.rt_atrous_tmp_tex = make_rt_tex(nvrhi::Format::RGBA16_FLOAT, "Phase5_RtAtrousTmp");
    rt.rt_denoised_tex   = make_rt_tex(nvrhi::Format::RGBA16_FLOAT, "Phase5_RtDenoised");
    rt.restir_di_tex     = make_rt_tex(nvrhi::Format::RGBA16_FLOAT, "Phase6_RestirDi");

    const uint64_t trace_pixels = static_cast<uint64_t>(tw) * static_cast<uint64_t>(th);
    auto make_res_sb = [&](uint32_t stride, const char *name) {
        nvrhi::BufferDesc b;
        b.byteSize = trace_pixels * stride;
        b.structStride = stride;
        b.canHaveUAVs = true;
        b.enableAutomaticStateTracking(nvrhi::ResourceStates::UnorderedAccess);
        b.debugName = name;
        return ctx.device->createBuffer(b);
    };
    rt.restir_di_buf[0]  = make_res_sb(sizeof(GpuRestirDiReservoir), "Phase6_RestirDiBuf0");
    rt.restir_di_buf[1]  = make_res_sb(sizeof(GpuRestirDiReservoir), "Phase6_RestirDiBuf1");
    rt.restir_di_tmp_buf = make_res_sb(sizeof(GpuRestirDiTmpReservoir), "Phase6_RestirDiTmp");
    rt.restir_gi_buf[0]  = make_res_sb(sizeof(GpuRestirGiReservoir), "Phase6_RestirGiBuf0");
    rt.restir_gi_buf[1]  = make_res_sb(sizeof(GpuRestirGiReservoir), "Phase6_RestirGiBuf1");
    rt.restir_gi_tmp_buf = make_res_sb(sizeof(GpuRestirGiReservoir), "Phase6_RestirGiTmp");

    // Full render-resolution RGBA32F progressive accumulator for Path-Traced Photo Mode
    {
        nvrhi::TextureDesc ptd;
        ptd.width = std::max(sc.render_w, 1u);
        ptd.height = std::max(sc.render_h, 1u);
        ptd.format = nvrhi::Format::RGBA32_FLOAT;
        ptd.isShaderResource = true;
        ptd.isUAV = true;
        ptd.enableAutomaticStateTracking(nvrhi::ResourceStates::UnorderedAccess);
        ptd.debugName = "Phase6_PathtraceAccum";
        rt.pt_accum_tex = ctx.device->createTexture(ptd);
        rt.pt_w = ptd.width;
        rt.pt_h = ptd.height;
        rt.pt_sample_count = 0u;
        rt.pt_reset_pending = true;
    }

    if (!rt.rt_raw_tex || !rt.rt_gi_raw_tex || !rt.rt_hist_tex[0] || !rt.rt_hist_tex[1] ||
        !rt.rt_gi_hist_tex[0] || !rt.rt_gi_hist_tex[1] || !rt.rt_depth_hist_tex[0] || !rt.rt_depth_hist_tex[1] ||
        !rt.rt_atrous_tmp_tex || !rt.rt_denoised_tex || !rt.restir_di_tex ||
        !rt.restir_di_buf[0] || !rt.restir_di_buf[1] || !rt.restir_di_tmp_buf ||
        !rt.restir_gi_buf[0] || !rt.restir_gi_buf[1] || !rt.restir_gi_tmp_buf || !rt.pt_accum_tex) {
        return false;
    }

    flush_upload_batch(ctx);
    auto &cmd = sc.upload_cmd;
    cmd->open();
    cmd->clearTextureFloat(rt.rt_raw_tex,           nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 1.0f));
    cmd->clearTextureFloat(rt.rt_gi_raw_tex,        nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 0.0f));
    cmd->clearTextureFloat(rt.rt_hist_tex[0],       nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 1.0f));
    cmd->clearTextureFloat(rt.rt_hist_tex[1],       nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 1.0f));
    cmd->clearTextureFloat(rt.rt_gi_hist_tex[0],    nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 0.0f));
    cmd->clearTextureFloat(rt.rt_gi_hist_tex[1],    nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 0.0f));
    cmd->clearTextureFloat(rt.rt_depth_hist_tex[0], nvrhi::AllSubresources, nvrhi::Color(360.0f, 0.0f, 0.0f, 0.0f));
    cmd->clearTextureFloat(rt.rt_depth_hist_tex[1], nvrhi::AllSubresources, nvrhi::Color(360.0f, 0.0f, 0.0f, 0.0f));
    cmd->clearTextureFloat(rt.rt_atrous_tmp_tex,    nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 1.0f));
    cmd->clearTextureFloat(rt.rt_denoised_tex,      nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 1.0f));
    cmd->clearTextureFloat(rt.restir_di_tex,        nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 0.0f));
    cmd->clearTextureFloat(rt.pt_accum_tex,         nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 0.0f));
    cmd->clearBufferUInt(rt.restir_di_buf[0], 0u);
    cmd->clearBufferUInt(rt.restir_di_buf[1], 0u);
    cmd->clearBufferUInt(rt.restir_di_tmp_buf, 0u);
    cmd->clearBufferUInt(rt.restir_gi_buf[0], 0u);
    cmd->clearBufferUInt(rt.restir_gi_buf[1], 0u);
    cmd->clearBufferUInt(rt.restir_gi_tmp_buf, 0u);
    cmd->close();
    ctx.device->executeCommandList(cmd);
    ++sc.deferred_release.wait_for_idle_avoided;

    rt.trace_w = tw;
    rt.trace_h = th;
    rt.hist_idx = 0u;
    rt.hist_reset_pending = true;
    rt.trace_bs_dirty = true;

    // Rebuild Temporal Denoiser Binding Sets (ping-pong 0/1)
    for (uint32_t p = 0u; p < 2u; ++p) {
        uint32_t prev = p ^ 1u;
        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(1, rt.rt_cb));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(0, rt.rt_raw_tex));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(1, rt.rt_hist_tex[prev]));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(2, sc.motion_tex));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(3, sc.linear_depth_tex));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(4, sc.gbuf_nrm_tex));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(5, rt.rt_depth_hist_tex[prev]));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(6, rt.rt_gi_raw_tex));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(7, rt.rt_gi_hist_tex[prev]));
        bd.addItem(nvrhi::BindingSetItem::Sampler(0, sc.lin_sampler));
        bd.addItem(nvrhi::BindingSetItem::Texture_UAV(0, rt.rt_hist_tex[p]));
        bd.addItem(nvrhi::BindingSetItem::Texture_UAV(1, rt.rt_depth_hist_tex[p]));
        bd.addItem(nvrhi::BindingSetItem::Texture_UAV(2, rt.rt_gi_hist_tex[p]));
        rt.bs_rt_temporal[p] = ctx.device->createBindingSet(bd, rt.bl_rt_temporal);
        if (!rt.bs_rt_temporal[p]) return false;
    }

    auto make_atrous_bs = [&](nvrhi::IBuffer *cb, nvrhi::ITexture *in_t, nvrhi::ITexture *out_t) {
        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(1, cb));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(0, in_t));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(1, sc.linear_depth_tex));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(2, sc.gbuf_nrm_tex));
        bd.addItem(nvrhi::BindingSetItem::Texture_UAV(0, out_t));
        return ctx.device->createBindingSet(bd, rt.bl_rt_atrous);
    };
    rt.bs_rt_atrous_h0_to_tmp  = make_atrous_bs(rt.rt_atrous_cb[0], rt.rt_hist_tex[0], rt.rt_atrous_tmp_tex);
    rt.bs_rt_atrous_h1_to_tmp  = make_atrous_bs(rt.rt_atrous_cb[0], rt.rt_hist_tex[1], rt.rt_atrous_tmp_tex);
    rt.bs_rt_atrous_h0_to_den  = make_atrous_bs(rt.rt_atrous_cb[0], rt.rt_hist_tex[0], rt.rt_denoised_tex);
    rt.bs_rt_atrous_h1_to_den  = make_atrous_bs(rt.rt_atrous_cb[0], rt.rt_hist_tex[1], rt.rt_denoised_tex);
    rt.bs_rt_atrous_tmp_to_den = make_atrous_bs(rt.rt_atrous_cb[1], rt.rt_atrous_tmp_tex, rt.rt_denoised_tex);
    rt.bs_rt_atrous_den_to_tmp = make_atrous_bs(rt.rt_atrous_cb[2], rt.rt_denoised_tex, rt.rt_atrous_tmp_tex);

    auto make_composite_bs = [&](uint32_t p, nvrhi::ITexture *reflection_shadow) {
        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(1, rt.rt_cb));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(0, reflection_shadow));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(1, sc.linear_depth_tex));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(2, sc.gbuf_nrm_tex));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(3, rt.rt_gi_hist_tex[p]));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(4, sc.env_pmrem));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(5, rt.restir_di_tex));
        bd.addItem(nvrhi::BindingSetItem::Sampler(0, sc.lin_sampler));
        bd.addItem(nvrhi::BindingSetItem::Texture_UAV(0, sc.hdr_tex));
        return ctx.device->createBindingSet(bd, rt.bl_rt_composite);
    };
    for (uint32_t p = 0u; p < 2u; ++p) {
        rt.bs_rt_composite[p] = make_composite_bs(p, rt.rt_denoised_tex);
        rt.bs_rt_composite_raw[p] = make_composite_bs(p, rt.rt_hist_tex[p]);
        if (!rt.bs_rt_composite[p] || !rt.bs_rt_composite_raw[p]) return false;
    }

    if (!rt.bs_rt_atrous_h0_to_tmp || !rt.bs_rt_atrous_h1_to_tmp ||
        !rt.bs_rt_atrous_h0_to_den || !rt.bs_rt_atrous_h1_to_den ||
        !rt.bs_rt_atrous_tmp_to_den || !rt.bs_rt_atrous_den_to_tmp) {
        return false;
    }

    // Post debug views 8/9 must sample the composite's t0 source at t10, even without A-Trous.
    if (sc.bl_post && sc.hdr_tex && sc.upscaled_hdr_tex && sc.bloom_up_tex[0] && sc.gtao_blur_tex &&
        sc.motion_tex && sc.linear_depth_tex && sc.reactive_tex) {
        auto build_post_bs = [&](nvrhi::ITexture *src_hdr, nvrhi::ITexture *rt_debug) {
            nvrhi::BindingSetDesc bd;
            bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
            bd.addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(uint32_t)));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(0, src_hdr));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(1, sc.bloom_up_tex[0]));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(2, sc.gtao_blur_tex));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(3, sc.motion_tex));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(4, sc.linear_depth_tex));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(5, sc.reactive_tex));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(11, sc.auto_exp_buf));
            bd.addItem(nvrhi::BindingSetItem::Sampler(0, sc.lin_sampler));
            if (sc.p4) populate_phase4_post_bindings(sc, bd);
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(10, rt_debug));
            return ctx.device->createBindingSet(bd, sc.bl_post);
        };
        auto build_post_pair = [&](Phase5RtState::PostBindings &pair, nvrhi::ITexture *rt_debug) {
            pair.native = build_post_bs(sc.hdr_tex, rt_debug);
            pair.upscaled = build_post_bs(sc.upscaled_hdr_tex, rt_debug);
            return pair.native && pair.upscaled;
        };
        if (!build_post_pair(rt.post_filtered, rt.rt_denoised_tex) ||
            !build_post_pair(rt.post_raw[0], rt.rt_hist_tex[0]) ||
            !build_post_pair(rt.post_raw[1], rt.rt_hist_tex[1])) return false;
        sc.bs_post = rt.post_filtered.native;
        sc.bs_post_upscaled = rt.post_filtered.upscaled;
    }

    return rebuild_rt_trace_binding_set(ctx, rt);
}

void sync_rt_mesh_info_buffer(RhiContext &ctx, nvrhi::ICommandList *cmd, Phase5RtState &rt) {
    auto &sc = *ctx.scene;
    if (!rt.mesh_info_dirty && !sc.rt_blas_all_dirty) return;
    if (rt.rt_mesh_info_scratch.size() < TR_RHI_MAX_MESHES) {
        rt.rt_mesh_info_scratch.resize(TR_RHI_MAX_MESHES);
    }
    size_t n = std::min<size_t>(sc.meshes.size(), TR_RHI_MAX_MESHES);
    for (size_t i = 0u; i < n; ++i) {
        const auto &ms = sc.meshes[i];
        auto &mi = rt.rt_mesh_info_scratch[i];
        mi.base_vertex  = ms.base_vertex;
        mi.first_index  = ms.first_index;
        mi.mesh_kind    = ms.mesh_kind;
        mi.skin_slot    = ms.skin_slot;
        mi.vertex_count = ms.vertex_count;
        mi.index_count  = ms.index_count;
        mi.albedo_slot  = ms.mat.pbr_albedo_slot;
        mi.pbr_flags    = ms.mat.pbr_flags;
    }
    cmd->writeBuffer(rt.rt_mesh_info_buf, rt.rt_mesh_info_scratch.data(), n * sizeof(GpuRtMeshInfo));
    rt.mesh_info_dirty = false;
}

} // namespace

bool init_phase5_rt(RhiContext &ctx) {
    auto &sc = *ctx.scene;
    set_default_rt_config(sc.rt_cfg);
    std::memset(&sc.rt_stats, 0, sizeof(sc.rt_stats));

    auto rt = std::make_unique<Phase5RtState>();
    const bool has_rq = ctx.device->queryFeatureSupport(nvrhi::Feature::RayQuery);
    rt->hw_supported = has_rq && (ctx.caps.raytracing_tier >= 11u);
    sc.rt_stats.hw_supported = rt->hw_supported ? 1u : 0u;

    // Always create 1x1 neutral fallback texture for post.hlsl t10 (rt_dbg_tex)
    {
        nvrhi::TextureDesc td;
        td.width = 1u; td.height = 1u;
        td.format = nvrhi::Format::RGBA16_FLOAT;
        td.isShaderResource = true; td.isUAV = true;
        td.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        td.debugName = "Phase5_RtDummy";
        rt->rt_dummy_tex = ctx.device->createTexture(td);
        if (!rt->rt_dummy_tex) return false;
        auto &cmd = sc.upload_cmd;
        cmd->open();
        cmd->clearTextureFloat(rt->rt_dummy_tex, nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 1.0f));
        cmd->close();
        ctx.device->executeCommandList(cmd);
        ++sc.deferred_release.wait_for_idle_avoided;
    }

    if (!rt->hw_supported) {
        sc.p5_rt.reset(rt.release());
        return true;
    }

    rt->blas_entries.resize(TR_RHI_MAX_MESHES);
    rt->seen_mesh_scratch.resize(TR_RHI_MAX_MESHES, 0u);
    rt->refit_slot_map_scratch.resize(TR_RHI_MAX_MESHES, -1);
    rt->refit_candidates_scratch.reserve(128u);
    rt->tlas_inst_scratch.reserve(4096u);
    rt->rt_mesh_info_scratch.resize(TR_RHI_MAX_MESHES);

    // 1. Constant & Structured Buffers
    {
        nvrhi::BufferDesc cbd;
        cbd.byteSize = sizeof(GpuRtParams);
        cbd.isConstantBuffer = true;
        cbd.enableAutomaticStateTracking(nvrhi::ResourceStates::ConstantBuffer);
        cbd.debugName = "Phase5_RtCB";
        rt->rt_cb = ctx.device->createBuffer(cbd);
        if (!rt->rt_cb) return false;

        for (int i = 0; i < 3; ++i) {
            cbd.debugName = "Phase5_RtAtrousCB";
            rt->rt_atrous_cb[i] = ctx.device->createBuffer(cbd);
            if (!rt->rt_atrous_cb[i]) return false;
        }

        nvrhi::BufferDesc mbd;
        mbd.byteSize = static_cast<uint64_t>(TR_RHI_MAX_MESHES) * sizeof(GpuRtMeshInfo);
        mbd.structStride = sizeof(GpuRtMeshInfo);
        mbd.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        mbd.debugName = "Phase5_RtMeshInfoBuf";
        rt->rt_mesh_info_buf = ctx.device->createBuffer(mbd);
        if (!rt->rt_mesh_info_buf) return false;

        nvrhi::BufferDesc pcbd;
        pcbd.byteSize = sizeof(GpuPathtraceParams);
        pcbd.isConstantBuffer = true;
        pcbd.enableAutomaticStateTracking(nvrhi::ResourceStates::ConstantBuffer);
        pcbd.debugName = "Phase6_PathtraceCB";
        rt->pt_cb = ctx.device->createBuffer(pcbd);
        if (!rt->pt_cb) return false;

        // Phase 14.2: GPU BLAS Meta & TLAS Stats Readback Ring
        nvrhi::BufferDesc bmd;
        bmd.byteSize = static_cast<uint64_t>(TR_RHI_MAX_MESHES) * sizeof(GpuBlasMetaCpu);
        bmd.structStride = sizeof(GpuBlasMetaCpu);
        bmd.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        bmd.debugName = "Phase14_GpuBlasMeta";
        rt->gpu_blas_meta_buf = ctx.device->createBuffer(bmd);
        rt->gpu_blas_meta_scratch.resize(TR_RHI_MAX_MESHES);

        nvrhi::BufferDesc tsd;
        tsd.byteSize = 16u;
        tsd.structStride = 4u;
        tsd.canHaveUAVs = true;
        tsd.enableAutomaticStateTracking(nvrhi::ResourceStates::UnorderedAccess);
        tsd.debugName = "Phase14_GpuTlasStats";
        rt->gpu_tlas_stats_buf = ctx.device->createBuffer(tsd);

        nvrhi::BufferDesc stg;
        stg.byteSize = 16u;
        stg.cpuAccess = nvrhi::CpuAccessMode::Read;
        for (int i = 0; i < 2; ++i) {
            stg.debugName = (i == 0) ? "Phase14_TlasStatsStg0" : "Phase14_TlasStatsStg1";
            rt->gpu_tlas_stats_staging[i] = ctx.device->createBuffer(stg);
            rt->gpu_tlas_stats_event[i] = ctx.device->createEventQuery();
            rt->gpu_tlas_stats_in_flight[i] = false;
        }
        if (!rt->gpu_blas_meta_buf || !rt->gpu_tlas_stats_buf) return false;
    }

    // 2. Create Dual SM 6.6 Shaders (DXIL on DX12, Vulkan 1.3 SPIR-V on Vulkan)
    auto make_cs = [&](const unsigned char *dxil, size_t dsz, const unsigned char *spv, size_t ssz, const char *entry) {
        return create_dual_shader(ctx, nvrhi::ShaderType::Compute, entry, dxil, dsz, spv, ssz);
    };
    rt->cs_rt_skin        = make_cs(g_rt_skin_cs,        sizeof(g_rt_skin_cs),        g_rt_skin_cs_spv,        sizeof(g_rt_skin_cs_spv),        "cs_rt_skin_verts");
    rt->cs_rt_trace       = make_cs(g_rt_trace_cs,       sizeof(g_rt_trace_cs),       g_rt_trace_cs_spv,       sizeof(g_rt_trace_cs_spv),       "cs_rt_trace");
    rt->cs_rt_temporal    = make_cs(g_rt_temporal_cs,    sizeof(g_rt_temporal_cs),    g_rt_temporal_cs_spv,    sizeof(g_rt_temporal_cs_spv),    "cs_rt_temporal");
    rt->cs_rt_atrous      = make_cs(g_rt_atrous_cs,      sizeof(g_rt_atrous_cs),      g_rt_atrous_cs_spv,      sizeof(g_rt_atrous_cs_spv),      "cs_rt_atrous");
    rt->cs_rt_composite   = make_cs(g_rt_composite_cs,   sizeof(g_rt_composite_cs),   g_rt_composite_cs_spv,   sizeof(g_rt_composite_cs_spv),   "cs_rt_composite");
    rt->cs_restir_di_temp = make_cs(g_restir_di_temp_cs, sizeof(g_restir_di_temp_cs), g_restir_di_temp_cs_spv, sizeof(g_restir_di_temp_cs_spv), "cs_restir_di_temporal");
    rt->cs_restir_di_spat = make_cs(g_restir_di_spat_cs, sizeof(g_restir_di_spat_cs), g_restir_di_spat_cs_spv, sizeof(g_restir_di_spat_cs_spv), "cs_restir_di_spatial");
    rt->cs_restir_gi_temp = make_cs(g_restir_gi_temp_cs, sizeof(g_restir_gi_temp_cs), g_restir_gi_temp_cs_spv, sizeof(g_restir_gi_temp_cs_spv), "cs_restir_gi_temporal");
    rt->cs_restir_gi_spat = make_cs(g_restir_gi_spat_cs, sizeof(g_restir_gi_spat_cs), g_restir_gi_spat_cs_spv, sizeof(g_restir_gi_spat_cs_spv), "cs_restir_gi_spatial");
    rt->cs_pathtrace      = make_cs(g_pathtrace_cs,      sizeof(g_pathtrace_cs),      g_pathtrace_cs_spv,      sizeof(g_pathtrace_cs_spv),      "cs_pathtrace_accum");
    rt->cs_tlas_build     = make_cs(g_tlas_build_cs,     sizeof(g_tlas_build_cs),     g_tlas_build_cs_spv,     sizeof(g_tlas_build_cs_spv),     "cs_tlas_build");
    if (!rt->cs_rt_skin || !rt->cs_rt_trace || !rt->cs_rt_temporal || !rt->cs_rt_atrous || !rt->cs_rt_composite ||
        !rt->cs_restir_di_temp || !rt->cs_restir_di_spat || !rt->cs_restir_gi_temp || !rt->cs_restir_gi_spat || !rt->cs_pathtrace || !rt->cs_tlas_build) {
        return false;
    }

    // 3. Binding Layouts & Compute Pipelines (Phase 23: parallelized on D3D12)
    ParallelPsoBatch rt_pso;
    rt_pso.reserve(12u);
    auto add_rt_cs = [&](nvrhi::ComputePipelineHandle &dst, nvrhi::IShader *cs, std::initializer_list<nvrhi::BindingLayoutHandle> layouts) {
        nvrhi::ComputePipelineDesc pd;
        pd.CS = cs;
        for (const auto &bl : layouts) pd.bindingLayouts.push_back(bl);
        rt_pso.add([&ctx, &dst, pd]() { dst = ctx.device->createComputePipeline(pd); });
    };
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::PushConstants(0, sizeof(RtSkinPushCpu)));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        rt->bl_rt_skin = ctx.device->createBindingLayout(ld);
        add_rt_cs(rt->pso_rt_skin, rt->cs_rt_skin, { rt->bl_rt_skin });
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(1));
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(2));
        ld.addItem(nvrhi::BindingLayoutItem::RayTracingAccelStruct(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(2));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(3));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(4));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(5));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(6));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(7));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(8));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(9));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(10));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(11));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(12));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(13));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(14));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(0));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(1));
        rt->bl_rt_trace = ctx.device->createBindingLayout(ld);
        add_rt_cs(rt->pso_rt_trace, rt->cs_rt_trace, { rt->bl_rt_trace, sc.bl_bindless });
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(2));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(3));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(4));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(5));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(6));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(7));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(2));
        rt->bl_rt_temporal = ctx.device->createBindingLayout(ld);
        add_rt_cs(rt->pso_rt_temporal, rt->cs_rt_temporal, { rt->bl_rt_temporal });
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(2));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        rt->bl_rt_atrous = ctx.device->createBindingLayout(ld);
        add_rt_cs(rt->pso_rt_atrous, rt->cs_rt_atrous, { rt->bl_rt_atrous });
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(2));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(3));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(4));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(5));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        rt->bl_rt_composite = ctx.device->createBindingLayout(ld);
        add_rt_cs(rt->pso_rt_composite, rt->cs_rt_composite, { rt->bl_rt_composite });
    }
    // Phase 6.2 ReSTIR DI Binding Layout & Pipelines
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(1));
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(2));
        ld.addItem(nvrhi::BindingLayoutItem::RayTracingAccelStruct(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(2));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(3));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(4));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(5));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(6));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(7));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(8));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        rt->bl_restir_di_temp = ctx.device->createBindingLayout(ld);
        add_rt_cs(rt->pso_restir_di_temp, rt->cs_restir_di_temp, { rt->bl_restir_di_temp });
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(1));
        ld.addItem(nvrhi::BindingLayoutItem::RayTracingAccelStruct(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(2));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(5));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(8));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(1));
        rt->bl_restir_di_spat = ctx.device->createBindingLayout(ld);
        add_rt_cs(rt->pso_restir_di_spat, rt->cs_restir_di_spat, { rt->bl_restir_di_spat });
    }
    // Phase 6.2 ReSTIR GI Binding Layout & Pipelines
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(1));
        ld.addItem(nvrhi::BindingLayoutItem::RayTracingAccelStruct(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(2));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(3));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(4));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(5));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(6));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(7));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(8));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(9));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(10));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(11));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(12));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(0));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(1));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        rt->bl_restir_gi_temp = ctx.device->createBindingLayout(ld);
        add_rt_cs(rt->pso_restir_gi_temp, rt->cs_restir_gi_temp, { rt->bl_restir_gi_temp, sc.bl_bindless });
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(1));
        ld.addItem(nvrhi::BindingLayoutItem::RayTracingAccelStruct(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(2));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(12));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(1));
        rt->bl_restir_gi_spat = ctx.device->createBindingLayout(ld);
        add_rt_cs(rt->pso_restir_gi_spat, rt->cs_restir_gi_spat, { rt->bl_restir_gi_spat });
    }
    // Phase 6.5 Progressive Path Tracer Binding Layout & Pipeline
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(1));
        ld.addItem(nvrhi::BindingLayoutItem::RayTracingAccelStruct(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(2));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(3));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(4));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(5));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(6));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(7));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(8));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(9));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(10));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(0));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(1));
        rt->bl_pathtrace = ctx.device->createBindingLayout(ld);
        // Phase 25: Lazy-create pso_pathtrace on first Path Tracing activation (saves boot PSO compile/load on standard battles!)
    }
    // Phase 14.2 GPU TLAS Descriptor Builder Binding Layout & Pipeline
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::PushConstants(0, sizeof(TlasBuildPushCpu)));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(1));
        rt->bl_tlas_build = ctx.device->createBindingLayout(ld);
        add_rt_cs(rt->pso_tlas_build, rt->cs_tlas_build, { rt->bl_tlas_build });
    }

    rt_pso.run(ctx.caps.backend_id == TR_RHI_BACKEND_D3D12);
    if (!rt->pso_rt_skin || !rt->pso_rt_trace || !rt->pso_rt_temporal || !rt->pso_rt_atrous ||
        !rt->pso_rt_composite || !rt->pso_restir_di_temp || !rt->pso_restir_di_spat ||
        !rt->pso_restir_gi_temp || !rt->pso_restir_gi_spat || !rt->bl_pathtrace || !rt->pso_tlas_build) {
        return false;
    }

    if (!ensure_tlas_capacity(ctx, *rt, 16384u)) return false;

    uint32_t init_tw = sc.rt_cfg.half_res ? std::max(sc.render_w / 2u, 1u) : sc.render_w;
    uint32_t init_th = sc.rt_cfg.half_res ? std::max(sc.render_h / 2u, 1u) : sc.render_h;
    sc.p5_rt.reset(rt.release());
    if (sc.linear_depth_tex && sc.gbuf_nrm_tex && sc.motion_tex && sc.hdr_tex) {
        return rebuild_rt_resolution_targets(ctx, *sc.p5_rt, init_tw, init_th);
    }
    return true;
}

void shutdown_phase5_rt(RhiContext &ctx) {
    if (ctx.scene) {
        ctx.scene->p5_rt.reset();
    }
}

bool rebuild_phase5_rt_resolution_bindings(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->p5_rt) return true;
    auto &sc = *ctx.scene;
    auto &rt = *sc.p5_rt;
    if (!rt.hw_supported) return true;
    uint32_t tw = sc.rt_cfg.half_res ? std::max(sc.render_w / 2u, 1u) : sc.render_w;
    uint32_t th = sc.rt_cfg.half_res ? std::max(sc.render_h / 2u, 1u) : sc.render_h;
    return rebuild_rt_resolution_targets(ctx, rt, tw, th);
}

void reset_phase5_rt_history(RhiContext &ctx) {
    if (ctx.scene && ctx.scene->p5_rt) {
        ctx.scene->p5_rt->hist_reset_pending = true;
        ctx.scene->p5_rt->pt_reset_pending = true;
    }
}

void reset_phase6_pathtrace_accum(RhiContext &ctx) {
    if (ctx.scene && ctx.scene->p5_rt) {
        ctx.scene->p5_rt->pt_sample_count = 0u;
        ctx.scene->p5_rt->pt_reset_pending = true;
    }
}

void reset_phase5_rt_meshes(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->p5_rt) return;
    if (ctx.device) ctx.device->waitForIdle();
    auto &rt = *ctx.scene->p5_rt;
    for (auto &be : rt.blas_entries) {
        be = {};
    }
    for (int i = 0; i < 8; ++i) {
        rt.retired_blas[i].clear();
        rt.retired_bufs[i].clear();
        rt.retired_bsets[i].clear();
        rt.retired_slot_fence[i] = 0ull;
    }
    rt.static_tlas_cache.clear();
    rt.static_tlas_source_count = 0u;
    rt.static_tlas_valid = false;
    rt.static_tlas_complete = false;
    rt.static_tlas_pruned_count = 0u;
    rt.last_pruned_count = 0u;
    rt.diag_tlas_n = 0u;
    ctx.scene->static_tlas_dirty = true;
    rt.mesh_info_dirty = true;
    rt.blas_meta_dirty = true;
    ++rt.blas_epoch;
    rt.gpu_tlas_built_once = false;
    rt.gpu_tlas_last_count = 0u;
    rt.gpu_tlas_last_topo_hash = 0ull;
    rt.gpu_tlas_last_blas_epoch = 0ull;
    rt.gpu_tlas_refit_streak = 0u;
    rt.gpu_tlas_last_pruned = 0u;
    rt.gpu_tlas_last_active = 0u;
    rt.gpu_tlas_stats_pending_slot = -1;
    for (int i = 0; i < 2; ++i) {
        if (rt.gpu_tlas_stats_in_flight[i] && rt.gpu_tlas_stats_event[i] && ctx.device) {
            ctx.device->resetEventQuery(rt.gpu_tlas_stats_event[i]);
        }
        rt.gpu_tlas_stats_in_flight[i] = false;
    }
    rt.blas_built_total_cache = 0u;
    rt.blas_compacted_total_cache = 0u;
    rt.hist_reset_pending = true;
}

void rt_mark_mesh_blas_dirty(RhiContext &ctx, uint32_t slot) {
    if (!ctx.scene || !ctx.scene->p5_rt) return;
    auto &rt = *ctx.scene->p5_rt;
    if (slot < rt.blas_entries.size()) {
        rt.blas_entries[slot].dirty = true;
        rt.blas_entries[slot].skinned_needs_refit = true;
    }
    rt.static_tlas_valid = false;
    rt.static_tlas_complete = false;
    ctx.scene->static_tlas_dirty = true;
    rt.mesh_info_dirty = true;
    rt.blas_meta_dirty = true;
    ++rt.blas_epoch;
    rt.gpu_tlas_built_once = false;
}

void rt_mark_mesh_info_dirty(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->p5_rt) return;
    ctx.scene->p5_rt->mesh_info_dirty = true;
}

void rt_dump_dred_diag(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->p5_rt) return;
    const auto &sc = *ctx.scene;
    const auto &rt = *sc.p5_rt;
    std::fprintf(stderr,
        "[threert_rhi][DRED-RT] rtFrame=%llu tlasN=%u cap=%zu builtStatic=%u builtSkin=%u refits=%u maxPos=%.2f maxScale=%.2f minDet=%.6g megaR=%u/%u megaS=%u/%u megaP=%u/%u megaI=%u/%u\n",
        static_cast<unsigned long long>(rt.diag_frame), rt.diag_tlas_n, rt.tlas_cap,
        rt.diag_built_static, rt.diag_built_skinned, rt.diag_refits,
        rt.diag_max_pos, rt.diag_max_scale, rt.diag_min_det,
        sc.mega_vb_rigid.count, sc.mega_vb_rigid.capacity,
        sc.mega_vb_skinned.count, sc.mega_vb_skinned.capacity,
        sc.mega_vb_pbr.count, sc.mega_vb_pbr.capacity,
        sc.mega_ib.count, sc.mega_ib.capacity);
}

void rt_mark_skin_slot_dirty(RhiContext &ctx, uint32_t skin_slot) {
    if (!ctx.scene || !ctx.scene->p5_rt) return;
    auto &sc = *ctx.scene;
    auto &rt = *sc.p5_rt;
    if (!rt.hw_supported) return;
    size_t n = std::min(sc.meshes.size(), rt.blas_entries.size());
    for (size_t i = 0u; i < n; ++i) {
        if (sc.meshes[i].loaded && sc.meshes[i].mesh_kind == 1u &&
            (sc.meshes[i].skin_slot == skin_slot || rt.blas_entries[i].last_skin_slot == skin_slot)) {
            rt.blas_entries[i].skinned_needs_refit = true;
        }
    }
}

void populate_phase5_post_layout(nvrhi::BindingLayoutDesc &ld) {
    ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(10));
}

void populate_phase5_post_bindings(const SceneState &sc, nvrhi::BindingSetDesc &bsd) {
    nvrhi::ITexture *tex = nullptr;
    if (sc.p5_rt) {
        tex = sc.p5_rt->rt_denoised_tex ? sc.p5_rt->rt_denoised_tex.Get() : sc.p5_rt->rt_dummy_tex.Get();
    }
    if (tex) {
        bsd.addItem(nvrhi::BindingSetItem::Texture_SRV(10, tex));
    }
}

namespace {

// Shared BLAS/TLAS builder used by both realtime DXR/ReSTIR passes and Path-Traced Photo Mode
bool build_rt_tlas_and_blases(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    Phase5RtState &rt,
    const GpuSceneParamsV2 &sp,
    const TrRhiInstance *static_instances,
    size_t n_static,
    const TrRhiInstance *dyn_instances,
    size_t n_dyn,
    bool enable_distance_prune,
    uint32_t &out_refits,
    uint32_t &out_pruned,
    const uint32_t *eff_offsets = nullptr,
    const uint32_t *eff_counts = nullptr,
    size_t n_meshes = 0u,
    bool gpu_interp_active = false,
    bool is_free_frame = false)
{
    auto &sc = *ctx.scene;
    out_refits = 0u;
    out_pruned = 0u;
    const uint32_t retire_slot = static_cast<uint32_t>(sc.frame_index & 7u);
    const uint64_t gpu_done_fence = ctx.frame_fence ? ctx.frame_fence->GetCompletedValue() : UINT64_MAX;
    for (uint32_t rs = 0u; rs < 8u; ++rs) {
        if (rt.retired_slot_fence[rs] != 0ull && gpu_done_fence >= rt.retired_slot_fence[rs]) {
            const uint64_t rfv = rt.retired_slot_fence[rs];
            for (auto &b : rt.retired_blas[rs]) {
                if (b) {
                    DeferredReleaseEntry dre;
                    dre.fence_value = rfv;
                    dre.blas = std::move(b);
                    sc.deferred_release.enqueue(std::move(dre));
                }
            }
            for (auto &bf : rt.retired_bufs[rs]) {
                if (bf) {
                    DeferredReleaseEntry dre;
                    dre.fence_value = rfv;
                    dre.buf = std::move(bf);
                    sc.deferred_release.enqueue(std::move(dre));
                }
            }
            for (auto &bs : rt.retired_bsets[rs]) {
                if (bs) {
                    DeferredReleaseEntry dre;
                    dre.fence_value = rfv;
                    dre.bset = std::move(bs);
                    sc.deferred_release.enqueue(std::move(dre));
                }
            }
            rt.retired_blas[rs].clear();
            rt.retired_bufs[rs].clear();
            rt.retired_bsets[rs].clear();
            rt.retired_slot_fence[rs] = 0ull;
        }
    }
    const uint64_t retire_fence_target = ctx.frame_fence_value + RhiContext::kMaxFramesInFlight + 1ull;

    if (sc.rt_blas_all_dirty) {
        for (auto &be : rt.blas_entries) {
            if (be.bs_skin) {
                rt.retired_bsets[retire_slot].push_back(std::move(be.bs_skin));
                rt.retired_slot_fence[retire_slot] = std::max(rt.retired_slot_fence[retire_slot], retire_fence_target);
                be.skinned_needs_refit = true;
            }
        }
        rt.trace_bs_dirty = true;
        rt.mesh_info_dirty = true;
        rt.blas_meta_dirty = true;
        rt.static_tlas_valid = false;
        rt.static_tlas_complete = false;
        sc.rt_blas_all_dirty = false;
    }

    sync_rt_mesh_info_buffer(ctx, cmd, rt);

    const uint32_t max_tlas = (sc.rt_cfg.max_tlas_instances > 0u) ? sc.rt_cfg.max_tlas_instances : 8192u;
    const uint32_t blas_budget = std::min<uint32_t>((sc.rt_cfg.blas_build_budget > 0u) ? sc.rt_cfg.blas_build_budget : 32u, 32u);
    uint32_t built_this_frame = 0u;
    uint32_t skinned_built_this_frame = 0u;
    uint32_t refits_this_frame = 0u;
    bool did_new_static_blas = false;

    const bool is_space_rt = ((sp.base.feature_flags & TR_RHI_FEAT_SPACE_SKY) != 0u) ||
                             ((sp.base.feature_flags & TR_RHI_FEAT_LOW_ORBIT) != 0u);
    const size_t total_inst = n_static + n_dyn;
    const bool dense_space_swarm = is_space_rt && (total_inst > 1024u);
    const bool mega_scale_swarm  = is_space_rt && (total_inst > 12000u);
    sc.phase15_stats.mega_scale_tlas_active = mega_scale_swarm ? 1u : 0u;
    const float base_prune_d = std::clamp(sc.phase11_cfg.rt_tlas_prune_dist, 20.0f, 2000.0f);
    const bool do_prune = enable_distance_prune && (base_prune_d < 1990.0f);
    const float eff_prune_d = is_space_rt
        ? (mega_scale_swarm ? (base_prune_d * 0.72f) : (dense_space_swarm ? (base_prune_d * 1.25f) : (base_prune_d * 4.0f)))
        : base_prune_d;

    // Phase 14.2: Zero-CPU-Loop GPU TLAS Build & In-Place PerformUpdate Refit!
    // Scans ONLY O(n_meshes) buckets instead of O(n_instances) (~10,000+), builds descriptors on GPU via `cs_tlas_build`,
    // and calls `buildTopLevelAccelStructFromBuffer` with `PerformUpdate` whenever mesh bucket topology is unchanged.
    const bool try_gpu_tlas =
        (sc.phase14_cfg.gpu_tlas_enabled != 0u) &&
        (rt.pso_tlas_build != nullptr) &&
        (rt.bs_tlas_build != nullptr) &&
        (eff_offsets != nullptr) &&
        (eff_counts != nullptr) &&
        (n_meshes > 0u) &&
        (total_inst > 0u);

    if (try_gpu_tlas) {
        const size_t want_tlas = std::min<size_t>(total_inst, static_cast<size_t>(max_tlas));
        if (want_tlas > rt.tlas_cap) {
            if (!ensure_tlas_capacity(ctx, rt, want_tlas)) return false;
        }
        const size_t gpu_actual_cap = std::min<size_t>(static_cast<size_t>(max_tlas), rt.tlas_cap);
        const size_t num_tlas = std::min<size_t>(total_inst, gpu_actual_cap);

        bool has_active_skinned = false;
        bool any_valid_blas = false;
        uint64_t topo_hash = 0xcbf29ce484222325ull;
        const size_t scan_m = std::min<size_t>(n_meshes, std::min(sc.meshes.size(), rt.blas_entries.size()));
        const bool fast_free_refit =
            is_free_frame &&
            rt.gpu_tlas_built_once &&
            !rt.blas_meta_dirty && !rt.gpu_tlas_last_has_skinned &&
            rt.gpu_tlas_last_count == num_tlas &&
            rt.gpu_tlas_last_n_static == n_static && rt.gpu_tlas_last_n_dyn == n_dyn &&
            rt.gpu_tlas_last_scan_m == scan_m && rt.gpu_tlas_last_mesh_epoch == sc.mesh_meta_epoch &&
            rt.gpu_tlas_last_blas_epoch == rt.blas_epoch &&
            rt.gpu_tlas_last_pose_count == sc.pose_snap_count &&
            rt.gpu_tlas_last_pose_instances == sc.phase14_stats.gpu_interp_instances;
        if (fast_free_refit) {
            topo_hash = rt.gpu_tlas_last_topo_hash;
            any_valid_blas = true;
        } else {
        topo_hash ^= (static_cast<uint64_t>(n_static) << 32) ^ static_cast<uint64_t>(n_dyn);
        topo_hash *= 0x100000001b3ull;
        topo_hash ^= static_cast<uint64_t>(sc.pose_snap_count);
        topo_hash *= 0x100000001b3ull;
        for (size_t m = 0u; m < scan_m; ++m) {
            if (eff_counts[m] == 0u) continue;
            const auto &ms = sc.meshes[m];
            if (!ms.loaded || ms.index_count < 3u || (ms.index_count % 3u) != 0u || ms.vertex_count == 0u) continue;
            if ((ms.mat.pbr_flags & (TR_RHI_PBR_FLAG_PLANET_ORBITAL | TR_RHI_PBR_FLAG_WATER | TR_RHI_PBR_FLAG_FOLIAGE | TR_RHI_PBR_FLAG_ALPHA_BLEND | TR_RHI_PBR_FLAG_ADDITIVE)) != 0u) continue;
            if (ms.mesh_kind == 1u) {
                has_active_skinned = true;
                continue;
            }
            topo_hash ^= (static_cast<uint64_t>(m) << 40) ^ (static_cast<uint64_t>(eff_offsets[m]) << 20) ^ static_cast<uint64_t>(eff_counts[m]);
            topo_hash *= 0x100000001b3ull;

            auto &be = rt.blas_entries[m];
            const bool need_static_blas = (be.dirty || !be.blas || be.built_kind != ms.mesh_kind ||
                be.built_base_v != ms.base_vertex || be.built_first_i != ms.first_index ||
                be.built_vcount != ms.vertex_count || be.built_icount != ms.index_count);
            // Amortize mid-battle BLAS builds (2/frame once TLAS is live) so late-streamed meshes never hitch 1% lows.
            const uint32_t live_blas_budget = rt.gpu_tlas_built_once ? std::min<uint32_t>(blas_budget, 2u) : blas_budget;
            if (!is_free_frame && need_static_blas && built_this_frame < live_blas_budget) {
                nvrhi::IBuffer *vb = (ms.mesh_kind == 2u) ? sc.mega_vb_pbr.buf.Get() : sc.mega_vb_rigid.buf.Get();
                uint32_t vstride = (ms.mesh_kind == 2u) ? sizeof(TrRhiPbrVertex) : sizeof(TrRhiVertex);
                nvrhi::rt::GeometryTriangles tris;
                tris.setVertexBuffer(vb)
                    .setVertexFormat(nvrhi::Format::RGB32_FLOAT)
                    .setVertexOffset(static_cast<uint64_t>(ms.base_vertex) * vstride)
                    .setVertexCount(ms.vertex_count)
                    .setVertexStride(vstride)
                    .setIndexBuffer(sc.mega_ib.buf)
                    .setIndexFormat(nvrhi::Format::R32_UINT)
                    .setIndexOffset(static_cast<uint64_t>(ms.first_index) * sizeof(uint32_t))
                    .setIndexCount(ms.index_count);
                nvrhi::rt::GeometryDesc gdesc;
                gdesc.setTriangles(tris).setFlags(nvrhi::rt::GeometryFlags::Opaque);
                nvrhi::rt::AccelStructDesc asd;
                asd.addBottomLevelGeometry(gdesc)
                   .setBuildFlags(nvrhi::rt::AccelStructBuildFlags::PreferFastTrace | nvrhi::rt::AccelStructBuildFlags::AllowCompaction)
                   .setDebugName("Phase5_StaticBLAS");
                if (ctx.d3d_device && FAILED(ctx.d3d_device->GetDeviceRemovedReason())) {
                    rt.hw_supported = false;
                    return false;
                }
                const bool had_old = (be.blas != nullptr);
                const bool old_comp = be.compacted;
                if (be.blas) {
                    rt.retired_blas[retire_slot].push_back(std::move(be.blas));
                    rt.retired_slot_fence[retire_slot] = std::max(rt.retired_slot_fence[retire_slot], retire_fence_target);
                }
                be.blas = ctx.device->createAccelStruct(asd);
                if (be.blas) {
                    cmd->buildBottomLevelAccelStruct(be.blas, &gdesc, 1u,
                        nvrhi::rt::AccelStructBuildFlags::PreferFastTrace | nvrhi::rt::AccelStructBuildFlags::AllowCompaction);
                    be.built_base_v  = ms.base_vertex;
                    be.built_first_i = ms.first_index;
                    be.built_vcount  = ms.vertex_count;
                    be.built_icount  = ms.index_count;
                    be.built_kind    = ms.mesh_kind;
                    be.dirty         = false;
                    be.compacted     = true;
                    if (!had_old) ++rt.blas_built_total_cache;
                    if (!old_comp) ++rt.blas_compacted_total_cache;
                    did_new_static_blas = true;
                    ++built_this_frame;
                    rt.blas_meta_dirty = true;
                    ++rt.blas_epoch;
                }
            }
            if (be.blas && !be.dirty && be.built_kind == ms.mesh_kind) {
                any_valid_blas = true;
            }
        }
        } // end !fast_free_refit
        rt.gpu_tlas_last_has_skinned = has_active_skinned;
        if (did_new_static_blas) {
            cmd->compactBottomLevelAccelStructs();
        }

        // Use GPU TLAS whenever no active skinned BLAS refits are needed and no brand-new BLAS was written in this command list
        // (avoids any intra-frame BLAS-write-to-TLAS-read UAV hazard under D3D12 validation!).
        if (!has_active_skinned && !did_new_static_blas && any_valid_blas) {
            // Sync BLAS GPU VA metadata table whenever any live slot's BLAS VA, bound radius, or exclusion flags changed
            // (~140 meshes = <1 us CPU scan on commit frames; skipped on free-run frames where BLASes cannot change!).
            if (!fast_free_refit) {
                const size_t sync_n = std::max<size_t>(scan_m, 1u);
                bool meta_changed = rt.blas_meta_dirty;
                for (size_t m = 0u; m < sync_n; ++m) {
                    const auto &ms = sc.meshes[m];
                    const auto &be = rt.blas_entries[m];
                    GpuBlasMetaCpu next_bm = {};
                    const bool excluded = (ms.mat.pbr_flags & (TR_RHI_PBR_FLAG_PLANET_ORBITAL | TR_RHI_PBR_FLAG_WATER | TR_RHI_PBR_FLAG_FOLIAGE | TR_RHI_PBR_FLAG_ALPHA_BLEND | TR_RHI_PBR_FLAG_ADDITIVE)) != 0u;
                    if (ms.loaded && !excluded && be.blas && !be.dirty && be.built_kind == ms.mesh_kind) {
                        const uint64_t va = be.blas->getDeviceAddress();
                        next_bm.blas_va_lo   = static_cast<uint32_t>(va & 0xFFFFFFFFull);
                        next_bm.blas_va_hi   = static_cast<uint32_t>((va >> 32) & 0xFFFFFFFFull);
                        next_bm.bound_radius = (ms.bound_radius > 0.0f) ? ms.bound_radius : 1.0f;
                        next_bm.pbr_flags    = ms.mat.pbr_flags;
                    }
                    auto &cur_bm = rt.gpu_blas_meta_scratch[m];
                    if (cur_bm.blas_va_lo != next_bm.blas_va_lo ||
                        cur_bm.blas_va_hi != next_bm.blas_va_hi ||
                        cur_bm.pbr_flags  != next_bm.pbr_flags  ||
                        cur_bm.bound_radius != next_bm.bound_radius) {
                        cur_bm = next_bm;
                        meta_changed = true;
                    }
                }
                if (meta_changed) {
                    cmd->writeBuffer(rt.gpu_blas_meta_buf, rt.gpu_blas_meta_scratch.data(), sync_n * sizeof(GpuBlasMetaCpu));
                    rt.blas_meta_dirty = false;
                    ++rt.blas_epoch;
                }
            }

            const bool sample_tlas_stats = (!is_free_frame || (sc.frame_index & 15u) == 0u);
            if (sample_tlas_stats) {
                // Poll non-blocking 2-slot GPU TLAS pruned/active readback
                for (uint32_t off = 0u; off < 2u; ++off) {
                    const uint32_t slot = (rt.gpu_tlas_stats_write_idx + off) & 1u;
                    if (rt.gpu_tlas_stats_in_flight[slot] && rt.gpu_tlas_stats_event[slot] && rt.gpu_tlas_stats_staging[slot]) {
                        if (ctx.device->pollEventQuery(rt.gpu_tlas_stats_event[slot])) {
                            if (const auto *m = static_cast<const uint32_t *>(ctx.device->mapBuffer(rt.gpu_tlas_stats_staging[slot], nvrhi::CpuAccessMode::Read))) {
                                rt.gpu_tlas_last_pruned = m[0];
                                rt.gpu_tlas_last_active = m[1];
                                ctx.device->unmapBuffer(rt.gpu_tlas_stats_staging[slot]);
                            }
                            ctx.device->resetEventQuery(rt.gpu_tlas_stats_event[slot]);
                            rt.gpu_tlas_stats_in_flight[slot] = false;
                        }
                    }
                }
            }

            auto finish_gpu_tlas = [&]() {
                rt.diag_frame = sc.frame_index;
                rt.diag_tlas_n = rt.gpu_tlas_last_active ? rt.gpu_tlas_last_active : static_cast<uint32_t>(num_tlas);
                rt.diag_built_static = rt.diag_built_skinned = rt.diag_refits = 0u;
                out_pruned = rt.gpu_tlas_last_pruned;
                rt.last_pruned_count = out_pruned;
                sc.phase14_stats.gpu_tlas_active = 1u;
                return (!rt.trace_bs_dirty && rt.bs_rt_trace) || rebuild_rt_trace_binding_set(ctx, rt);
            };

            // Free frames retain the committed instance data. Only interpolated poses and
            // distance masks can change without a topology/metadata change. Compare against
            // the last actual build, never against a previously skipped frame.
            if (fast_free_refit && do_prune == rt.gpu_tlas_last_do_prune &&
                (sc.pose_snap_count == 0u || std::fabs(sc.phase14_stats.gpu_interp_alpha - rt.gpu_tlas_last_pose_alpha) < 1e-6f)) {
                const float dx = sp.base.cam_pos[0] - rt.gpu_tlas_last_cam_pos[0];
                const float dy = sp.base.cam_pos[1] - rt.gpu_tlas_last_cam_pos[1];
                const float dz = sp.base.cam_pos[2] - rt.gpu_tlas_last_cam_pos[2];
                if (!do_prune || (std::fabs(eff_prune_d - rt.gpu_tlas_last_prune_dist) < 1e-4f &&
                                  dx * dx + dy * dy + dz * dz < 1e-4f)) {
                    return finish_gpu_tlas();
                }
            }

            if (sample_tlas_stats) cmd->clearBufferUInt(rt.gpu_tlas_stats_buf, 0u);
            {
                TlasBuildPushCpu pc = {};
                pc.cam_pos_prune[0] = sp.base.cam_pos[0];
                pc.cam_pos_prune[1] = sp.base.cam_pos[1];
                pc.cam_pos_prune[2] = sp.base.cam_pos[2];
                pc.cam_pos_prune[3] = do_prune ? eff_prune_d : 0.0f;
                pc.instance_count   = static_cast<uint32_t>(num_tlas);
                pc.max_meshes       = static_cast<uint32_t>(std::max<size_t>(scan_m, 1u));
                pc.flags            = (do_prune ? 1u : 0u) | (sample_tlas_stats ? 2u : 0u);
                pc.pad0             = 0u;

                nvrhi::ComputeState cs;
                cs.pipeline = rt.pso_tlas_build;
                cs.bindings = { rt.bs_tlas_build };
                cmd->setComputeState(cs);
                cmd->setPushConstants(&pc, sizeof(pc));
                cmd->dispatch((static_cast<uint32_t>(num_tlas) + 63u) / 64u, 1u, 1u);
            }

            if (sample_tlas_stats) {
                const uint32_t sslot = rt.gpu_tlas_stats_write_idx & 1u;
                if (!rt.gpu_tlas_stats_in_flight[sslot] && rt.gpu_tlas_stats_staging[sslot]) {
                    cmd->copyBuffer(rt.gpu_tlas_stats_staging[sslot], 0u, rt.gpu_tlas_stats_buf, 0u, 8u);
                    rt.gpu_tlas_stats_pending_slot = static_cast<int32_t>(sslot);
                }
            }

            // DXR 1.1 PerformUpdate spec: ONLY refit on free-running frames where every single index in `instances_buf`
            // is guaranteed to keep its exact mesh_slot & BLAS VA (only smoothly interpolated TRS transforms changed).
            // On commit frames, always execute a clean full GPU TLAS rebuild (~0.08 ms) so unit spawns/deaths/shifts
            // can never swap a BLAS VA under PerformUpdate and cause DXGI_ERROR_DEVICE_HUNG!
            const uint32_t refit_interval = std::clamp<uint32_t>(
                sc.phase14_cfg.tlas_refit_interval ? sc.phase14_cfg.tlas_refit_interval : 32u, 1u, 256u);
            const bool can_refit =
                is_free_frame && rt.gpu_tlas_built_once &&
                rt.gpu_tlas_last_count == num_tlas && rt.gpu_tlas_last_scan_m == scan_m &&
                rt.gpu_tlas_last_pose_instances == sc.phase14_stats.gpu_interp_instances &&
                rt.gpu_tlas_last_topo_hash == topo_hash && rt.gpu_tlas_last_blas_epoch == rt.blas_epoch &&
                rt.gpu_tlas_refit_streak < refit_interval;

            auto build_flags =
                nvrhi::rt::AccelStructBuildFlags::AllowUpdate |
                nvrhi::rt::AccelStructBuildFlags::PreferFastBuild |
                nvrhi::rt::AccelStructBuildFlags::AllowEmptyInstances;
            if (can_refit) {
                build_flags = build_flags | nvrhi::rt::AccelStructBuildFlags::PerformUpdate;
                ++rt.gpu_tlas_refit_streak;
                ++sc.phase14_stats.gpu_tlas_refits;
            } else {
                rt.gpu_tlas_refit_streak = 0u;
                ++sc.phase14_stats.gpu_tlas_rebuilds;
            }

            cmd->buildTopLevelAccelStructFromBuffer(rt.tlas, rt.gpu_tlas_descs_buf, 0u, num_tlas, build_flags);

            rt.gpu_tlas_built_once      = true;
            rt.gpu_tlas_last_count      = num_tlas;
            rt.gpu_tlas_last_topo_hash  = topo_hash;
            rt.gpu_tlas_last_blas_epoch = rt.blas_epoch;
            rt.gpu_tlas_last_mesh_epoch = sc.mesh_meta_epoch;
            rt.gpu_tlas_last_scan_m = scan_m;
            rt.gpu_tlas_last_n_static = n_static;
            rt.gpu_tlas_last_n_dyn = n_dyn;
            rt.gpu_tlas_last_pose_count = sc.pose_snap_count;
            rt.gpu_tlas_last_pose_instances = sc.phase14_stats.gpu_interp_instances;
            rt.gpu_tlas_last_pose_alpha = sc.phase14_stats.gpu_interp_alpha;
            rt.gpu_tlas_last_do_prune = do_prune;
            rt.gpu_tlas_last_prune_dist = eff_prune_d;
            std::memcpy(rt.gpu_tlas_last_cam_pos, sp.base.cam_pos, sizeof(rt.gpu_tlas_last_cam_pos));
            return finish_gpu_tlas();
        }
        // On free-running frames with active skinned meshes (e.g. animated characters where dynamic CPU arrays are not re-sent),
        // reuse the live TLAS built on the latest commit frame (0 CPU build cost, continuous RT reflections/shadows/GI!).
        if (is_free_frame && has_active_skinned && !did_new_static_blas && rt.tlas && rt.diag_tlas_n > 0u) {
            out_pruned = rt.last_pruned_count;
            sc.phase5_stats.static_tlas_cached = (rt.static_tlas_valid && rt.static_tlas_complete) ? 1u : 0u;
            if (rt.trace_bs_dirty || !rt.bs_rt_trace) {
                if (!rebuild_rt_trace_binding_set(ctx, rt)) return false;
            }
            return true;
        }
        // If GPU pose interpolation is active on a free frame (no CPU dynamic array) and we couldn't run GPU TLAS
        // (e.g. brand-new BLASes on a load frame), skip RT for this single frame so frame+1 traces cleanly.
        const size_t n_poses_avail = std::min<size_t>(
            static_cast<size_t>(sc.phase14_stats.gpu_interp_instances),
            std::min(sc.pose_curr_cpu.size(), n_dyn));
        const size_t n_reg_dyn_need = n_dyn - n_poses_avail;
        if (gpu_interp_active && (is_free_frame || (!dyn_instances && n_reg_dyn_need > 0u))) {
            rt.gpu_tlas_built_once = false;
            rt.gpu_tlas_refit_streak = 0u;
            return false;
        }
    }
    sc.phase14_stats.gpu_tlas_active = 0u;
    rt.gpu_tlas_built_once = false;
    rt.gpu_tlas_refit_streak = 0u;

    const size_t actual_cap = std::min<size_t>(static_cast<size_t>(max_tlas), rt.tlas_cap);
    rt.tlas_inst_scratch.clear();
    rt.refit_candidates_scratch.clear();
    std::fill(rt.seen_mesh_scratch.begin(), rt.seen_mesh_scratch.end(), 0u);
    std::fill(rt.refit_slot_map_scratch.begin(), rt.refit_slot_map_scratch.end(), -1);

    auto process_instance = [&](const TrRhiInstance &inst, size_t global_idx, bool &out_pending_static_blas, uint32_t &io_pruned) {
        uint32_t mid = static_cast<uint32_t>(std::max(inst.mat_meta[2], 0.0f) + 0.5f);
        if (mid >= sc.meshes.size() || mid >= rt.blas_entries.size()) return;
        const auto &ms = sc.meshes[mid];
        if (!ms.loaded || ms.index_count < 3u || (ms.index_count % 3u) != 0u || ms.vertex_count == 0u) return;
        if ((ms.mat.pbr_flags & (TR_RHI_PBR_FLAG_PLANET_ORBITAL | TR_RHI_PBR_FLAG_WATER | TR_RHI_PBR_FLAG_FOLIAGE | TR_RHI_PBR_FLAG_ALPHA_BLEND | TR_RHI_PBR_FLAG_ADDITIVE)) != 0u) return;

        // Phase 11.3: Distance/radius prune tiny distant props from RT TLAS (never prunes terrain, large buildings or ships!)
        if (do_prune && (ms.mat.pbr_flags & TR_RHI_PBR_FLAG_TERRAIN_SPLAT) == 0u) {
            const float dx = inst.model[12] - sp.base.cam_pos[0];
            const float dy = inst.model[13] - sp.base.cam_pos[1];
            const float dz = inst.model[14] - sp.base.cam_pos[2];
            const float d2 = dx * dx + dy * dy + dz * dz;
            const float s0 = inst.model[0] * inst.model[0] + inst.model[1] * inst.model[1] + inst.model[2] * inst.model[2];
            const float s1 = inst.model[4] * inst.model[4] + inst.model[5] * inst.model[5] + inst.model[6] * inst.model[6];
            const float s2 = inst.model[8] * inst.model[8] + inst.model[9] * inst.model[9] + inst.model[10] * inst.model[10];
            const float max_s = std::sqrt(std::max({ s0, s1, s2, 1e-4f }));
            const float wr = std::max(ms.bound_radius, 0.5f) * max_s;
            if ((wr < 1.35f && d2 > (eff_prune_d * 0.50f) * (eff_prune_d * 0.50f)) ||
                (wr < 4.20f && d2 > eff_prune_d * eff_prune_d) ||
                (wr < 9.00f && d2 > (eff_prune_d * 2.20f) * (eff_prune_d * 2.20f))) {
                ++io_pruned;
                return;
            }
        }

        auto &be = rt.blas_entries[mid];
        if (ms.mesh_kind == 1u) {
            const uint32_t packed_meta = static_cast<uint32_t>(std::max(inst.mat_meta[3], 0.0f) + 0.5f);
            const uint32_t inst_skin_1 = (packed_meta >> 10u) & 0xFFFu;
            const uint32_t eff_skin_slot = std::min<uint32_t>(
                (inst_skin_1 > 0u) ? (inst_skin_1 - 1u) : ms.skin_slot,
                TR_RHI_MAX_SKIN_SLOTS - 1u);
            const float dx = inst.model[12] - sp.base.cam_pos[0];
            const float dy = inst.model[13] - sp.base.cam_pos[1];
            const float dz = inst.model[14] - sp.base.cam_pos[2];
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (be.blas && !be.dirty && be.built_kind == 1u && be.posed_vb &&
                be.built_base_v == ms.base_vertex && be.built_first_i == ms.first_index &&
                be.built_vcount == ms.vertex_count && be.built_icount == ms.index_count &&
                (be.skinned_needs_refit || be.last_skin_slot != eff_skin_slot)) {
                int32_t idx_c = rt.refit_slot_map_scratch[mid];
                if (idx_c < 0) {
                    rt.refit_slot_map_scratch[mid] = static_cast<int32_t>(rt.refit_candidates_scratch.size());
                    rt.refit_candidates_scratch.push_back({ mid, eff_skin_slot * TR_RHI_MAX_BONES, d2 });
                } else if (d2 < rt.refit_candidates_scratch[static_cast<size_t>(idx_c)].dist_sq) {
                    rt.refit_candidates_scratch[static_cast<size_t>(idx_c)].dist_sq = d2;
                    rt.refit_candidates_scratch[static_cast<size_t>(idx_c)].skin_base = eff_skin_slot * TR_RHI_MAX_BONES;
                }
            }
        }
        if (!rt.seen_mesh_scratch[mid]) {
            rt.seen_mesh_scratch[mid] = 1u;
            if (ms.mesh_kind == 1u) {
                if (be.dirty || !be.blas || be.built_kind != 1u ||
                    be.built_base_v != ms.base_vertex || be.built_first_i != ms.first_index ||
                    be.built_vcount != ms.vertex_count || be.built_icount != ms.index_count) {
                    if (built_this_frame < blas_budget && skinned_built_this_frame < 8u) {
                        const uint32_t packed_meta = static_cast<uint32_t>(std::max(inst.mat_meta[3], 0.0f) + 0.5f);
                        const uint32_t inst_skin_1 = (packed_meta >> 10u) & 0xFFFu;
                        const uint32_t eff_skin_slot = std::min<uint32_t>(
                            (inst_skin_1 > 0u) ? (inst_skin_1 - 1u) : ms.skin_slot,
                            TR_RHI_MAX_SKIN_SLOTS - 1u);
                        if (be.blas)     { rt.retired_blas[retire_slot].push_back(std::move(be.blas));     rt.retired_slot_fence[retire_slot] = std::max(rt.retired_slot_fence[retire_slot], retire_fence_target); }
                        if (be.posed_vb) { rt.retired_bufs[retire_slot].push_back(std::move(be.posed_vb)); rt.retired_slot_fence[retire_slot] = std::max(rt.retired_slot_fence[retire_slot], retire_fence_target); }
                        if (be.bs_skin)  { rt.retired_bsets[retire_slot].push_back(std::move(be.bs_skin)); rt.retired_slot_fence[retire_slot] = std::max(rt.retired_slot_fence[retire_slot], retire_fence_target); }
                        nvrhi::BufferDesc pbd;
                        pbd.byteSize = static_cast<uint64_t>(ms.vertex_count) * 12u;
                        pbd.structStride = 12u;
                        pbd.canHaveUAVs = true;
                        pbd.isVertexBuffer = true;
                        pbd.isAccelStructBuildInput = true;
                        pbd.enableAutomaticStateTracking(nvrhi::ResourceStates::UnorderedAccess);
                        pbd.debugName = "Phase5_SkinnedPosedVB";
                        be.posed_vb = ctx.device->createBuffer(pbd);

                        nvrhi::BindingSetDesc sbd;
                        sbd.addItem(nvrhi::BindingSetItem::PushConstants(0, sizeof(RtSkinPushCpu)));
                        sbd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.mega_vb_skinned.buf));
                        sbd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sc.skin_mats_buf));
                        sbd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, be.posed_vb));
                        be.bs_skin = ctx.device->createBindingSet(sbd, rt.bl_rt_skin);

                        if (be.posed_vb && be.bs_skin) {
                            nvrhi::rt::GeometryTriangles tris;
                            tris.setVertexBuffer(be.posed_vb)
                                .setVertexFormat(nvrhi::Format::RGB32_FLOAT)
                                .setVertexOffset(0u)
                                .setVertexCount(ms.vertex_count)
                                .setVertexStride(12u)
                                .setIndexBuffer(sc.mega_ib.buf)
                                .setIndexFormat(nvrhi::Format::R32_UINT)
                                .setIndexOffset(static_cast<uint64_t>(ms.first_index) * sizeof(uint32_t))
                                .setIndexCount(ms.index_count);
                            nvrhi::rt::GeometryDesc gdesc;
                            gdesc.setTriangles(tris).setFlags(nvrhi::rt::GeometryFlags::Opaque);

                            nvrhi::rt::AccelStructDesc asd;
                            asd.addBottomLevelGeometry(gdesc)
                               .setBuildFlags(nvrhi::rt::AccelStructBuildFlags::AllowUpdate | nvrhi::rt::AccelStructBuildFlags::PreferFastBuild)
                               .setDebugName("Phase5_SkinnedBLAS");
                            if (ctx.d3d_device && FAILED(ctx.d3d_device->GetDeviceRemovedReason())) {
                                rt.hw_supported = false;
                                return;
                            }
                            be.blas = ctx.device->createAccelStruct(asd);
                            if (be.blas) {
                                nvrhi::ComputeState cs;
                                cs.pipeline = rt.pso_rt_skin;
                                cs.bindings = { be.bs_skin };
                                cmd->setComputeState(cs);
                                RtSkinPushCpu pc = { ms.base_vertex, ms.vertex_count, eff_skin_slot * TR_RHI_MAX_BONES, 0u };
                                cmd->setPushConstants(&pc, sizeof(pc));
                                cmd->dispatch((ms.vertex_count + 63u) / 64u, 1u, 1u);

                                cmd->buildBottomLevelAccelStruct(be.blas, &gdesc, 1u,
                                    nvrhi::rt::AccelStructBuildFlags::AllowUpdate | nvrhi::rt::AccelStructBuildFlags::PreferFastBuild);
                                be.built_base_v  = ms.base_vertex;
                                be.built_first_i = ms.first_index;
                                be.built_vcount  = ms.vertex_count;
                                be.built_icount  = ms.index_count;
                                be.built_kind    = 1u;
                                be.last_skin_slot = eff_skin_slot;
                                be.dirty         = false;
                                be.compacted     = false;
                                be.skinned_needs_refit = false;
                                ++built_this_frame;
                                ++skinned_built_this_frame;
                            }
                        }
                    }
                }
            } else {
                const bool need_static_blas = (be.dirty || !be.blas || be.built_kind != ms.mesh_kind ||
                     be.built_base_v != ms.base_vertex || be.built_first_i != ms.first_index ||
                     be.built_vcount != ms.vertex_count || be.built_icount != ms.index_count);
                if (need_static_blas) {
                    if (built_this_frame < blas_budget) {
                        nvrhi::IBuffer *vb = (ms.mesh_kind == 2u) ? sc.mega_vb_pbr.buf.Get() : sc.mega_vb_rigid.buf.Get();
                        uint32_t vstride = (ms.mesh_kind == 2u) ? sizeof(TrRhiPbrVertex) : sizeof(TrRhiVertex);

                        nvrhi::rt::GeometryTriangles tris;
                        tris.setVertexBuffer(vb)
                            .setVertexFormat(nvrhi::Format::RGB32_FLOAT)
                            .setVertexOffset(static_cast<uint64_t>(ms.base_vertex) * vstride)
                            .setVertexCount(ms.vertex_count)
                            .setVertexStride(vstride)
                            .setIndexBuffer(sc.mega_ib.buf)
                            .setIndexFormat(nvrhi::Format::R32_UINT)
                            .setIndexOffset(static_cast<uint64_t>(ms.first_index) * sizeof(uint32_t))
                            .setIndexCount(ms.index_count);
                        nvrhi::rt::GeometryDesc gdesc;
                        gdesc.setTriangles(tris).setFlags(nvrhi::rt::GeometryFlags::Opaque);

                        nvrhi::rt::AccelStructDesc asd;
                        asd.addBottomLevelGeometry(gdesc)
                           .setBuildFlags(nvrhi::rt::AccelStructBuildFlags::PreferFastTrace | nvrhi::rt::AccelStructBuildFlags::AllowCompaction)
                           .setDebugName("Phase5_StaticBLAS");
                        if (ctx.d3d_device && FAILED(ctx.d3d_device->GetDeviceRemovedReason())) {
                            rt.hw_supported = false;
                            return;
                        }
                        if (be.blas) {
                    rt.retired_blas[retire_slot].push_back(std::move(be.blas));
                    rt.retired_slot_fence[retire_slot] = std::max(rt.retired_slot_fence[retire_slot], retire_fence_target);
                }
                        const bool had_old = (be.built_vcount > 0u);
                        const bool old_comp = be.compacted;
                        be.blas = ctx.device->createAccelStruct(asd);
                        if (be.blas) {
                            cmd->buildBottomLevelAccelStruct(be.blas, &gdesc, 1u,
                                nvrhi::rt::AccelStructBuildFlags::PreferFastTrace | nvrhi::rt::AccelStructBuildFlags::AllowCompaction);
                            be.built_base_v  = ms.base_vertex;
                            be.built_first_i = ms.first_index;
                            be.built_vcount  = ms.vertex_count;
                            be.built_icount  = ms.index_count;
                            be.built_kind    = ms.mesh_kind;
                            be.dirty         = false;
                            be.compacted     = true;
                            if (!had_old) ++rt.blas_built_total_cache;
                            if (!old_comp) ++rt.blas_compacted_total_cache;
                            rt.blas_meta_dirty = true;
                            ++rt.blas_epoch;
                            did_new_static_blas = true;
                            ++built_this_frame;
                        }
                    } else {
                        out_pending_static_blas = true;
                    }
                }
            }
        }

        if (be.blas && !be.dirty && be.built_kind == ms.mesh_kind) {
            nvrhi::rt::AffineTransform xform = {};
            model_col_to_affine_row3x4(inst.model, xform);
            bool xform_ok = true;
            for (int k = 0; k < 12; ++k) {
                if (!std::isfinite(xform[k]) || std::fabs(xform[k]) > 1e6f) {
                    xform_ok = false;
                    break;
                }
            }
            const float basis_energy =
                xform[0] * xform[0] + xform[1] * xform[1] + xform[2] * xform[2] +
                xform[4] * xform[4] + xform[5] * xform[5] + xform[6] * xform[6] +
                xform[8] * xform[8] + xform[9] * xform[9] + xform[10] * xform[10];
            if (xform_ok && basis_energy > 1e-8f) {
                nvrhi::rt::InstanceDesc idesc;
                idesc.setTransform(xform)
                     .setInstanceID(static_cast<uint32_t>(global_idx))
                     .setInstanceMask(0xFFu)
                     .setFlags(nvrhi::rt::InstanceFlags::ForceOpaque)
                     .setBLAS(be.blas);
                rt.tlas_inst_scratch.push_back(idesc);
            }
        } else if (ms.mesh_kind != 1u) {
            out_pending_static_blas = true;
        }
    };

    const float cdx = sp.base.cam_pos[0] - rt.static_tlas_prune_cam[0];
    const float cdy = sp.base.cam_pos[1] - rt.static_tlas_prune_cam[1];
    const float cdz = sp.base.cam_pos[2] - rt.static_tlas_prune_cam[2];
    const bool prune_cell_moved = do_prune &&
        ((cdx * cdx + cdy * cdy + cdz * cdz) > (24.0f * 24.0f) ||
         std::fabs(rt.static_tlas_prune_dist - eff_prune_d) > 0.5f);

    const bool can_use_static_cache =
        (sc.phase5_cfg.parallel_encode != 0u) &&
        (n_static > 0u) &&
        !sc.static_tlas_dirty &&
        !prune_cell_moved &&
        rt.static_tlas_valid &&
        rt.static_tlas_complete &&
        (rt.static_tlas_source_count == n_static) &&
        (rt.static_tlas_cache.size() <= actual_cap);

    uint32_t static_pruned = 0u;
    if (can_use_static_cache) {
        rt.tlas_inst_scratch = rt.static_tlas_cache;
        static_pruned = rt.static_tlas_pruned_count;
        sc.phase5_stats.static_tlas_cached = 1u;
    } else {
        bool pending_static = false;
        if (n_static > 0u && static_instances) {
            for (size_t i = 0u; i < n_static && rt.tlas_inst_scratch.size() < actual_cap; ++i) {
                process_instance(static_instances[i], i, pending_static, static_pruned);
                if (!rt.hw_supported) return false;
            }
            rt.static_tlas_cache = rt.tlas_inst_scratch;
            rt.static_tlas_source_count = n_static;
            rt.static_tlas_valid = true;
            rt.static_tlas_complete = !pending_static;
            rt.static_tlas_prune_cam[0] = sp.base.cam_pos[0];
            rt.static_tlas_prune_cam[1] = sp.base.cam_pos[1];
            rt.static_tlas_prune_cam[2] = sp.base.cam_pos[2];
            rt.static_tlas_prune_dist = do_prune ? eff_prune_d : 0.0f;
            rt.static_tlas_pruned_count = static_pruned;
            sc.static_tlas_dirty = pending_static;
        } else {
            rt.static_tlas_cache.clear();
            rt.static_tlas_source_count = 0u;
            rt.static_tlas_valid = false;
            rt.static_tlas_complete = false;
            rt.static_tlas_pruned_count = 0u;
            sc.static_tlas_dirty = false;
        }
        sc.phase5_stats.static_tlas_cached = 0u;
    }

    bool dummy_pending = false;
    uint32_t dyn_pruned = 0u;
    const size_t n_poses_rt = std::min<size_t>(
        static_cast<size_t>(sc.phase14_stats.gpu_interp_instances),
        std::min(sc.pose_curr_cpu.size(), n_dyn));
    const size_t n_reg_dyn_rt = n_dyn - n_poses_rt;
    if (n_reg_dyn_rt > 0u && dyn_instances) {
        for (size_t i = 0u; i < n_reg_dyn_rt && rt.tlas_inst_scratch.size() < actual_cap; ++i) {
            process_instance(dyn_instances[i], n_static + i, dummy_pending, dyn_pruned);
            if (!rt.hw_supported) return false;
        }
    }
    if (n_poses_rt > 0u) {
        const auto &pose_src = (sc.phase14_stats.gpu_interp_alpha < 0.5f && sc.pose_prev_cpu.size() >= n_poses_rt)
            ? sc.pose_prev_cpu
            : sc.pose_curr_cpu;
        for (size_t pi = 0u; pi < n_poses_rt && rt.tlas_inst_scratch.size() < actual_cap; ++pi) {
            const auto &ps = pose_src[pi];
            const float qlen2 = ps.quat[0]*ps.quat[0] + ps.quat[1]*ps.quat[1] + ps.quat[2]*ps.quat[2] + ps.quat[3]*ps.quat[3];
            const float inv_q = (qlen2 > 1e-8f) ? (1.0f / std::sqrt(qlen2)) : 0.0f;
            const float qx = (inv_q > 0.0f) ? ps.quat[0] * inv_q : 0.0f;
            const float qy = (inv_q > 0.0f) ? ps.quat[1] * inv_q : 0.0f;
            const float qz = (inv_q > 0.0f) ? ps.quat[2] * inv_q : 0.0f;
            const float qw = (inv_q > 0.0f) ? ps.quat[3] * inv_q : 1.0f;
            const float x2 = qx + qx, y2 = qy + qy, z2 = qz + qz;
            const float xx = qx * x2, xy = qx * y2, xz = qx * z2;
            const float yy = qy * y2, yz = qy * z2, zz = qz * z2;
            const float wx = qw * x2, wy = qw * y2, wz = qw * z2;
            TrRhiInstance inst = {};
            inst.model[0]  = (1.0f - (yy + zz)) * ps.scale[0];
            inst.model[1]  = (xy + wz) * ps.scale[0];
            inst.model[2]  = (xz - wy) * ps.scale[0];
            inst.model[4]  = (xy - wz) * ps.scale[1];
            inst.model[5]  = (1.0f - (xx + zz)) * ps.scale[1];
            inst.model[6]  = (yz + wx) * ps.scale[1];
            inst.model[8]  = (xz + wy) * ps.scale[2];
            inst.model[9]  = (yz - wx) * ps.scale[2];
            inst.model[10] = (1.0f - (xx + yy)) * ps.scale[2];
            inst.model[12] = ps.pos[0];
            inst.model[13] = ps.pos[1];
            inst.model[14] = ps.pos[2];
            inst.model[15] = 1.0f;
            inst.mat_meta[2] = static_cast<float>(ps.mesh_slot);
            inst.mat_meta[3] = static_cast<float>(ps.flags_skin);
            process_instance(inst, n_static + n_reg_dyn_rt + pi, dummy_pending, dyn_pruned);
            if (!rt.hw_supported) return false;
        }
    }
    out_pruned = static_pruned + dyn_pruned;
    rt.last_pruned_count = out_pruned;

    if (!rt.refit_candidates_scratch.empty()) {
        const size_t max_refits = std::min<size_t>(rt.refit_candidates_scratch.size(), 8u);
        std::partial_sort(
            rt.refit_candidates_scratch.begin(),
            rt.refit_candidates_scratch.begin() + static_cast<ptrdiff_t>(max_refits),
            rt.refit_candidates_scratch.end(),
            [](const SkinnedRefitCandidate &a, const SkinnedRefitCandidate &b) {
                return a.dist_sq < b.dist_sq;
            });
        for (size_t ri = 0u; ri < max_refits; ++ri) {
            const auto &cand = rt.refit_candidates_scratch[ri];
            const auto &ms = sc.meshes[cand.mesh_id];
            auto &be = rt.blas_entries[cand.mesh_id];
            if (!be.blas || !be.posed_vb) continue;
            const uint32_t refit_slot = cand.skin_base / TR_RHI_MAX_BONES;
            if (refit_slot >= TR_RHI_MAX_SKIN_SLOTS || !sc.skin_slot_seen[refit_slot]) {
                be.skinned_needs_refit = false;
                continue;
            }
            const size_t mat_off = static_cast<size_t>(cand.skin_base) * 16u;
            if (mat_off + 16u <= sc.skin_mats_curr.size()) {
                const float *bm = sc.skin_mats_curr.data() + mat_off;
                bool bm_ok = true;
                for (int k = 0; k < 16; ++k) {
                    if (!std::isfinite(bm[k]) || std::fabs(bm[k]) > 1e4f) { bm_ok = false; break; }
                }
                const float be_nrg = bm[0]*bm[0] + bm[1]*bm[1] + bm[2]*bm[2]
                                   + bm[4]*bm[4] + bm[5]*bm[5] + bm[6]*bm[6]
                                   + bm[8]*bm[8] + bm[9]*bm[9] + bm[10]*bm[10];
                if (!bm_ok || be_nrg < 1e-3f || be_nrg > 1e4f) {
                    be.skinned_needs_refit = false;
                    continue;
                }
            }
            if (!be.bs_skin) {
                nvrhi::BindingSetDesc sbd;
                sbd.addItem(nvrhi::BindingSetItem::PushConstants(0, sizeof(RtSkinPushCpu)));
                sbd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.mega_vb_skinned.buf));
                sbd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sc.skin_mats_buf));
                sbd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, be.posed_vb));
                be.bs_skin = ctx.device->createBindingSet(sbd, rt.bl_rt_skin);
                if (!be.bs_skin) continue;
            }
            nvrhi::ComputeState cs;
            cs.pipeline = rt.pso_rt_skin;
            cs.bindings = { be.bs_skin };
            cmd->setComputeState(cs);
            RtSkinPushCpu pc = { ms.base_vertex, ms.vertex_count, cand.skin_base, 0u };
            cmd->setPushConstants(&pc, sizeof(pc));
            cmd->dispatch((ms.vertex_count + 63u) / 64u, 1u, 1u);

            nvrhi::rt::GeometryTriangles tris;
            tris.setVertexBuffer(be.posed_vb)
                .setVertexFormat(nvrhi::Format::RGB32_FLOAT)
                .setVertexOffset(0u)
                .setVertexCount(ms.vertex_count)
                .setVertexStride(12u)
                .setIndexBuffer(sc.mega_ib.buf)
                .setIndexFormat(nvrhi::Format::R32_UINT)
                .setIndexOffset(static_cast<uint64_t>(ms.first_index) * sizeof(uint32_t))
                .setIndexCount(ms.index_count);
            nvrhi::rt::GeometryDesc gdesc;
            gdesc.setTriangles(tris).setFlags(nvrhi::rt::GeometryFlags::Opaque);

            cmd->buildBottomLevelAccelStruct(be.blas, &gdesc, 1u,
                nvrhi::rt::AccelStructBuildFlags::AllowUpdate |
                nvrhi::rt::AccelStructBuildFlags::PreferFastBuild |
                nvrhi::rt::AccelStructBuildFlags::PerformUpdate);
            be.last_skin_slot = cand.skin_base / TR_RHI_MAX_BONES;
            be.skinned_needs_refit = false;
            ++refits_this_frame;
        }
    }

    if (did_new_static_blas) {
        cmd->compactBottomLevelAccelStructs();
    }
    if (rt.tlas_inst_scratch.empty()) {
        return false;
    }

    rt.diag_frame = sc.frame_index;
    rt.diag_tlas_n = static_cast<uint32_t>(rt.tlas_inst_scratch.size());
    rt.diag_built_static = built_this_frame - skinned_built_this_frame;
    rt.diag_built_skinned = skinned_built_this_frame;
    rt.diag_refits = refits_this_frame;
    out_refits = refits_this_frame;

    cmd->buildTopLevelAccelStruct(
        rt.tlas,
        rt.tlas_inst_scratch.data(),
        rt.tlas_inst_scratch.size(),
        nvrhi::rt::AccelStructBuildFlags::AllowUpdate |
        nvrhi::rt::AccelStructBuildFlags::PreferFastBuild |
        nvrhi::rt::AccelStructBuildFlags::AllowEmptyInstances);

    if (rt.trace_bs_dirty || !rt.bs_rt_trace) {
        if (!rebuild_rt_trace_binding_set(ctx, rt)) return false;
    }
    return true;
}

} // namespace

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
    const uint32_t *eff_offsets,
    const uint32_t *eff_counts,
    size_t n_meshes,
    bool gpu_interp_active,
    bool is_free_frame)
{
    auto &sc = *ctx.scene;
    auto &st = sc.rt_stats;
    st.rt_reflections_active = 0u;
    st.rt_shadows_active     = 0u;
    st.rt_gi_active          = 0u;
    st.blas_skinned_refits   = 0u;
    st.tlas_instances        = 0u;
    st.fallback_active       = 0u;
    st.blas_tlas_us          = 0u;
    st.rt_pass_us            = 0u;
    sc.nextgen_stats.rt_water_active = 0u;
    sc.nextgen_stats.rt_clustered_lights_active = 0u;
    sc.nextgen_stats.rt_skinned_hit_shading_active = 0u;
    sc.nextgen_stats.dlss_rr_bypassed_atrous = 0u;
    sc.phase5_stats.static_tlas_cached = 0u;
    sc.phase6_stats.restir_di_active = 0u;
    sc.phase6_stats.restir_gi_active = 0u;
    sc.phase6_stats.restir_lights_sampled = 0u;
    sc.phase6_stats.restir_pass_us = 0u;

    const bool use_restir_di = (sc.phase6_cfg.restir_di_enabled != 0u) && ((sp.base.feature_flags & TR_RHI_FEAT_RESTIR_DI) != 0u) && (sp.base.light_count > 0u);
    const bool use_restir_gi = use_rt_gi && (sc.phase6_cfg.restir_gi_enabled != 0u) && ((sp.base.feature_flags & TR_RHI_FEAT_RESTIR_GI) != 0u);
    const bool any_rt = use_rt_refl || use_rt_shadows || use_rt_gi || use_restir_di;
    if (!sc.p5_rt) return;

    auto &rt = *sc.p5_rt;
    // A skipped commit may replace instance data. A newly staged pose pair can also
    // have identical counts/alpha: set_sim_pose_snapshots invalidates the draw lists
    // until the alpha pass (after RT), whereas pose_snap_dirty is consumed before RT.
    if ((!is_free_frame && !any_rt) || (is_free_frame && sc.pose_snap_count && !sc.cached_alpha_lists_valid)) {
        rt.gpu_tlas_built_once = false;
    }
    if (!any_rt) return;
    st.hw_supported = rt.hw_supported ? 1u : 0u;
    if (!rt.hw_supported) {
        st.fallback_active = 1u;
        return;
    }

    const uint64_t t_as0 = now_us();

    const uint32_t want_tw = sc.rt_cfg.half_res ? std::max(sc.render_w / 2u, 1u) : sc.render_w;
    const uint32_t want_th = sc.rt_cfg.half_res ? std::max(sc.render_h / 2u, 1u) : sc.render_h;
    if (rt.trace_w != want_tw || rt.trace_h != want_th) {
        return;
    }

    const bool do_reset = reset_history || rt.hist_reset_pending || (sc.rt_cfg.reset_history != 0u);
    const bool is_open_space_rt = ((sp.base.feature_flags & TR_RHI_FEAT_SPACE_SKY) != 0u) &&
                                  ((sp.base.feature_flags & (TR_RHI_FEAT_ATMO_SKY | TR_RHI_FEAT_LOW_ORBIT | TR_RHI_FEAT_STUDIO_SKY)) == 0u);
    const uint32_t prev_h = (rt.hist_idx ^ 1u) & 1u;
    const bool reuse_rt_half_cadence =
        is_free_frame && is_open_space_rt && ((n_static + n_dyn) > 1024u) &&
        !do_reset && rt.gpu_tlas_built_once && ((sc.frame_index & 3u) != 0u) &&
        rt.pso_rt_composite && rt.bs_rt_composite[prev_h];
    if (reuse_rt_half_cadence) {
        // Dense high-refresh free-run frame (340-420 Hz): trace hardware DXR 1.1 RT + ReSTIR DI + GPU TLAS refit
        // at ~90-105 Hz (3x sim rate!) and composite the freshly denoised RT buffer at full display refresh rate!
        nvrhi::ComputeState cs;
        cs.pipeline = rt.pso_rt_composite;
        cs.bindings = { rt.last_composite_raw ? rt.bs_rt_composite_raw[prev_h] : rt.bs_rt_composite[prev_h] };
        cmd->setComputeState(cs);
        cmd->dispatch((sc.render_w + 7u) / 8u, (sc.render_h + 7u) / 8u, 1u);

        const bool rr_will_run = upscaler_rr_will_run(ctx, any_rt);
        const bool use_rt_water = use_rt_refl && (sc.nextgen_cfg.rt_water_enabled != 0u);
        sc.phase11_stats.rt_checkerboard_active = (use_rt_refl && (sc.phase11_cfg.rt_checkerboard != 0u)) ? 1u : 0u;
        sc.nextgen_stats.dlss_rr_bypassed_atrous = rr_will_run ? 1u : 0u;
        sc.nextgen_stats.rt_water_active = use_rt_water ? 1u : 0u;
        sc.nextgen_stats.rt_clustered_lights_active = ((sp.base.feature_flags & TR_RHI_FEAT_CLUSTERED_LIGHTS) != 0u) ? 1u : 0u;
        sc.nextgen_stats.rt_skinned_hit_shading_active = 1u;
        sc.phase14_stats.gpu_tlas_active = 1u;
        st.rt_reflections_active = use_rt_refl ? 1u : 0u;
        st.rt_shadows_active     = use_rt_shadows ? 1u : 0u;
        st.rt_gi_active          = use_rt_gi ? 1u : 0u;
        st.blas_built_total      = rt.blas_built_total_cache;
        st.blas_compacted        = rt.blas_compacted_total_cache;
        st.tlas_instances        = rt.diag_tlas_n;
        st.trace_width           = rt.trace_w;
        st.trace_height          = rt.trace_h;
        st.denoise_passes        = rr_will_run ? 0u : std::min<uint32_t>(sc.rt_cfg.denoise_passes, 3u);
        st.blas_tlas_us          = 0u;
        st.rt_pass_us            = now_us() - t_as0;
        return;
    }

    uint32_t refits_this_frame = 0u;
    uint32_t pruned_this_frame = 0u;
    if (!build_rt_tlas_and_blases(ctx, cmd, rt, sp, static_instances, n_static, dyn_instances, n_dyn, true, refits_this_frame, pruned_this_frame, eff_offsets, eff_counts, n_meshes, gpu_interp_active, is_free_frame)) {
        return;
    }
    sc.phase11_stats.rt_tlas_pruned_count = pruned_this_frame;

    const uint64_t t_as1 = now_us();

    // 3. Upload RT Uniforms
    const bool use_rt_water = use_rt_refl && (sc.nextgen_cfg.rt_water_enabled != 0u);
    const bool use_rt_cb = use_rt_refl && (sc.phase11_cfg.rt_checkerboard != 0u);
    sc.phase11_stats.rt_checkerboard_active = use_rt_cb ? 1u : 0u;
    const uint32_t rt_bits =
        (use_rt_refl ? 1u : 0u) |
        (use_rt_shadows ? 2u : 0u) |
        (use_rt_gi ? 4u : 0u) |
        (sc.rt_cfg.half_res ? 8u : 0u) |
        (use_rt_water ? 16u : 0u) |
        (use_restir_di ? 32u : 0u) |
        (use_restir_gi ? 64u : 0u) |
        ((sc.phase6_cfg.restir_spatial_passes > 0u) ? 128u : 0u) |
        (use_rt_cb ? 256u : 0u);

    GpuRtParams rtp = {};
    rtp.rt_flags[0]   = rt_bits;
    rtp.rt_flags[1]   = rt.trace_w;
    rtp.rt_flags[2]   = rt.trace_h;
    rtp.rt_flags[3]   = static_cast<uint32_t>(sc.frame_index & 0xFFFFFFFFu);
    rtp.rt_tuning[0]  = (sc.rt_cfg.reflection_intensity > 0.0f) ? sc.rt_cfg.reflection_intensity : 1.0f;
    rtp.rt_tuning[1]  = (sc.rt_cfg.roughness_cutoff > 0.05f) ? sc.rt_cfg.roughness_cutoff : 0.72f;
    rtp.rt_tuning[2]  = (sc.rt_cfg.max_ray_distance > 10.0f) ? sc.rt_cfg.max_ray_distance : 180.0f;
    rtp.rt_tuning[3]  = (sc.rt_cfg.shadow_sun_radius > 0.0005f) ? sc.rt_cfg.shadow_sun_radius : 0.018f;
    rtp.rt_denoise[0] = (sc.rt_cfg.shadow_blend > 0.0f) ? sc.rt_cfg.shadow_blend : 0.85f;
    rtp.rt_denoise[1] = (sc.rt_cfg.rt_gi_intensity > 0.0f) ? sc.rt_cfg.rt_gi_intensity : 0.75f;
    rtp.rt_denoise[2] = (sc.rt_cfg.temporal_alpha > 0.01f) ? sc.rt_cfg.temporal_alpha : 0.14f;
    rtp.rt_denoise[3] = (sc.rt_cfg.normal_bias > 0.005f) ? sc.rt_cfg.normal_bias : 0.06f;
    rtp.rt_aux[0]     = 1u;
    rtp.rt_aux[1]     = do_reset ? 1u : 0u;
    rtp.rt_aux[2]     = rt.diag_tlas_n;
    rtp.rt_aux[3]     = sc.render_w;
    rtp.rt_aux2[0]    = sc.render_h;
    rtp.rt_aux2[1]    = float_bits(std::max(sp.camera_params[0], 0.05f));
    rtp.rt_aux2[2]    = float_bits(std::max(sp.camera_params[1], 10.0f));
    rtp.rt_aux2[3]    = 0u;
    cmd->writeBuffer(rt.rt_cb, &rtp, sizeof(rtp));

    const uint32_t tg_x = (rt.trace_w + 7u) / 8u;
    const uint32_t tg_y = (rt.trace_h + 7u) / 8u;
    const uint32_t cur_h = rt.hist_idx & 1u;

    // Pass RT-1: DXR 1.1 / Vulkan RayQuery Reflections, Soft Shadows & Water Refraction
    {
        nvrhi::ComputeState cs;
        cs.pipeline = rt.pso_rt_trace;
        cs.bindings = { rt.bs_rt_trace, sc.bindless_table };
        cmd->setComputeState(cs);
        cmd->dispatch(tg_x, tg_y, 1u);
    }

    // Pass RT-1b (Phase 6.2): ReSTIR Direct Illumination + ReSTIR Global Illumination
    const uint64_t t_res0 = now_us();
    if (use_restir_di && rt.pso_restir_di_temp && rt.pso_restir_di_spat && rt.bs_restir_di_temp[cur_h] && rt.bs_restir_di_spat[cur_h]) {
        nvrhi::ComputeState cs;
        cs.pipeline = rt.pso_restir_di_temp;
        cs.bindings = { rt.bs_restir_di_temp[cur_h] };
        cmd->setComputeState(cs);
        cmd->dispatch(tg_x, tg_y, 1u);

        cs.pipeline = rt.pso_restir_di_spat;
        cs.bindings = { rt.bs_restir_di_spat[cur_h] };
        cmd->setComputeState(cs);
        cmd->dispatch(tg_x, tg_y, 1u);

        sc.phase6_stats.restir_di_active = 1u;
        sc.phase6_stats.restir_lights_sampled = sp.base.light_count;
    }
    if (use_restir_gi && rt.pso_restir_gi_temp && rt.pso_restir_gi_spat && rt.bs_restir_gi_temp[cur_h] && rt.bs_restir_gi_spat[cur_h]) {
        nvrhi::ComputeState cs;
        cs.pipeline = rt.pso_restir_gi_temp;
        cs.bindings = { rt.bs_restir_gi_temp[cur_h], sc.bindless_table };
        cmd->setComputeState(cs);
        cmd->dispatch(tg_x, tg_y, 1u);

        cs.pipeline = rt.pso_restir_gi_spat;
        cs.bindings = { rt.bs_restir_gi_spat[cur_h] };
        cmd->setComputeState(cs);
        cmd->dispatch(tg_x, tg_y, 1u);

        sc.phase6_stats.restir_gi_active = 1u;
    }
    if (use_restir_di || use_restir_gi) {
        sc.phase6_stats.restir_pass_us = static_cast<uint32_t>(now_us() - t_res0);
    }

    // Pass RT-2: Motion-Vector Spatiotemporal Variance-Guided Reprojection
    {
        nvrhi::ComputeState cs;
        cs.pipeline = rt.pso_rt_temporal;
        cs.bindings = { rt.bs_rt_temporal[cur_h] };
        cmd->setComputeState(cs);
        cmd->dispatch(tg_x, tg_y, 1u);
    }

    // Pass RT-3: Edge-Stopping A-Trous Wavelet Denoiser (bypassed automatically when DLSS 3.5+ Ray Reconstruction runs!)
    const bool rr_will_run = upscaler_rr_will_run(ctx, any_rt);
    const uint32_t dp = rr_will_run ? 0u : std::min<uint32_t>(sc.rt_cfg.denoise_passes, 3u);
    sc.nextgen_stats.dlss_rr_bypassed_atrous      = rr_will_run ? 1u : 0u;
    sc.nextgen_stats.rt_water_active              = use_rt_water ? 1u : 0u;
    sc.nextgen_stats.rt_clustered_lights_active   = ((sp.base.feature_flags & TR_RHI_FEAT_CLUSTERED_LIGHTS) != 0u) ? 1u : 0u;
    sc.nextgen_stats.rt_skinned_hit_shading_active = 1u;
    if (dp == 1u) {
        GpuRtParams p0 = rtp; p0.rt_aux[0] = 1u;
        cmd->writeBuffer(rt.rt_atrous_cb[0], &p0, sizeof(p0));
        nvrhi::ComputeState cs;
        cs.pipeline = rt.pso_rt_atrous;
        cs.bindings = { cur_h == 0u ? rt.bs_rt_atrous_h0_to_den : rt.bs_rt_atrous_h1_to_den };
        cmd->setComputeState(cs);
        cmd->dispatch(tg_x, tg_y, 1u);
    } else if (dp == 2u) {
        GpuRtParams p0 = rtp; p0.rt_aux[0] = 1u;
        GpuRtParams p1 = rtp; p1.rt_aux[0] = 2u;
        cmd->writeBuffer(rt.rt_atrous_cb[0], &p0, sizeof(p0));
        cmd->writeBuffer(rt.rt_atrous_cb[1], &p1, sizeof(p1));
        nvrhi::ComputeState cs;
        cs.pipeline = rt.pso_rt_atrous;
        cs.bindings = { cur_h == 0u ? rt.bs_rt_atrous_h0_to_tmp : rt.bs_rt_atrous_h1_to_tmp };
        cmd->setComputeState(cs);
        cmd->dispatch(tg_x, tg_y, 1u);

        cs.bindings = { rt.bs_rt_atrous_tmp_to_den };
        cmd->setComputeState(cs);
        cmd->dispatch(tg_x, tg_y, 1u);
    } else if (dp == 3u) {
        GpuRtParams p0 = rtp; p0.rt_aux[0] = 1u;
        GpuRtParams p1 = rtp; p1.rt_aux[0] = 2u;
        GpuRtParams p2 = rtp; p2.rt_aux[0] = 4u;
        cmd->writeBuffer(rt.rt_atrous_cb[0], &p0, sizeof(p0));
        cmd->writeBuffer(rt.rt_atrous_cb[2], &p1, sizeof(p1));
        cmd->writeBuffer(rt.rt_atrous_cb[1], &p2, sizeof(p2));
        nvrhi::ComputeState cs;
        cs.pipeline = rt.pso_rt_atrous;
        cs.bindings = { cur_h == 0u ? rt.bs_rt_atrous_h0_to_den : rt.bs_rt_atrous_h1_to_den };
        cmd->setComputeState(cs);
        cmd->dispatch(tg_x, tg_y, 1u);

        cs.bindings = { rt.bs_rt_atrous_den_to_tmp };
        cmd->setComputeState(cs);
        cmd->dispatch(tg_x, tg_y, 1u);

        cs.bindings = { rt.bs_rt_atrous_tmp_to_den };
        cmd->setComputeState(cs);
        cmd->dispatch(tg_x, tg_y, 1u);
    }

    // Pass RT-4: Full-Res Bilateral Edge-Aware HDR Composite into hdr_tex
    {
        nvrhi::ComputeState cs;
        cs.pipeline = rt.pso_rt_composite;
        cs.bindings = { dp == 0u ? rt.bs_rt_composite_raw[cur_h] : rt.bs_rt_composite[cur_h] };
        cmd->setComputeState(cs);
        cmd->dispatch((sc.render_w + 7u) / 8u, (sc.render_h + 7u) / 8u, 1u);
    }

    rt.last_composite_raw = dp == 0u;
    const auto &post = rt.last_composite_raw ? rt.post_raw[cur_h] : rt.post_filtered;
    if (post.native && sc.bs_post.Get() != post.native.Get()) {
        sc.bs_post = post.native;
        sc.bs_post_upscaled = post.upscaled;
    }
    rt.hist_idx ^= 1u;
    rt.hist_reset_pending = false;
    sc.rt_cfg.reset_history = 0u;

    // Update live telemetry (O(1) cached BLAS counts instead of scanning 16,384 slots every frame!)
    uint32_t blas_total = rt.blas_built_total_cache;
    uint32_t blas_comp = rt.blas_compacted_total_cache;
    if (blas_total == 0u && rt.diag_tlas_n > 0u) {
        const size_t scan_n = std::min<size_t>(std::max<size_t>(sc.mesh_slots_used, 1u), rt.blas_entries.size());
        for (size_t bi = 0u; bi < scan_n; ++bi) {
            if (rt.blas_entries[bi].blas) {
                ++blas_total;
                if (rt.blas_entries[bi].compacted) ++blas_comp;
            }
        }
        rt.blas_built_total_cache = blas_total;
        rt.blas_compacted_total_cache = blas_comp;
    }
    st.rt_reflections_active = use_rt_refl ? 1u : 0u;
    st.rt_shadows_active     = use_rt_shadows ? 1u : 0u;
    st.rt_gi_active          = use_rt_gi ? 1u : 0u;
    st.blas_built_total      = blas_total;
    st.blas_compacted        = blas_comp;
    st.blas_skinned_refits   = refits_this_frame;
    st.tlas_instances        = rt.diag_tlas_n;
    st.trace_width           = rt.trace_w;
    st.trace_height          = rt.trace_h;
    st.denoise_passes        = dp;
    st.blas_tlas_us          = t_as1 - t_as0;
    st.rt_pass_us            = now_us() - t_as0;
}

void poll_phase5_rt_stats(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->p5_rt || !ctx.device) return;
    auto &rt = *ctx.scene->p5_rt;
    if (rt.gpu_tlas_stats_pending_slot >= 0) {
        const uint32_t slot = static_cast<uint32_t>(rt.gpu_tlas_stats_pending_slot) & 1u;
        if (rt.gpu_tlas_stats_event[slot]) {
            ctx.device->setEventQuery(rt.gpu_tlas_stats_event[slot], nvrhi::CommandQueue::Graphics);
            rt.gpu_tlas_stats_in_flight[slot] = true;
            rt.gpu_tlas_stats_write_idx = slot ^ 1u;
        }
        rt.gpu_tlas_stats_pending_slot = -1;
    }
}

bool encode_phase6_pathtrace_pass(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    const GpuSceneParamsV2 &sp,
    const TrRhiInstance *static_instances,
    size_t n_static,
    const TrRhiInstance *dyn_instances,
    size_t n_dyn)
{
    auto &sc = *ctx.scene;
    sc.phase6_stats.pathtrace_active = 0u;
    sc.phase6_stats.pathtrace_pass_us = 0u;

    if (!sc.p5_rt || !sc.p5_rt->hw_supported || !sc.p5_rt->cs_pathtrace || !sc.p5_rt->bl_pathtrace) {
        return false;
    }
    auto &rt = *sc.p5_rt;
    if (!rt.pso_pathtrace) {
        nvrhi::ComputePipelineDesc pd;
        pd.CS = rt.cs_pathtrace;
        pd.bindingLayouts = { rt.bl_pathtrace, sc.bl_bindless };
        rt.pso_pathtrace = ctx.device->createComputePipeline(pd);
        if (!rt.pso_pathtrace) return false;
        flush_pso_cache_internal(ctx);
    }
    if (rt.pt_w != sc.render_w || rt.pt_h != sc.render_h || !rt.pt_accum_tex) {
        return false;
    }

    const uint64_t t0 = now_us();
    uint32_t refits = 0u;
    uint32_t pt_pruned = 0u;
    if (!build_rt_tlas_and_blases(ctx, cmd, rt, sp, static_instances, n_static, dyn_instances, n_dyn, false, refits, pt_pruned)) {
        return false;
    }
    if (!rt.bs_pathtrace) {
        if (!rebuild_rt_trace_binding_set(ctx, rt) || !rt.bs_pathtrace) return false;
    }

    const uint32_t max_bounces = std::clamp<uint32_t>(
        sc.phase6_cfg.pathtrace_max_bounces ? sc.phase6_cfg.pathtrace_max_bounces : 4u, 1u, 4u);
    const float aperture = std::clamp(sc.phase6_cfg.pathtrace_aperture, 0.0f, 8.0f);
    const float focus_dist = (sc.phase6_cfg.pathtrace_focus_dist > 0.5f) ? sc.phase6_cfg.pathtrace_focus_dist : 60.0f;

    // Hash quantized camera/sun/lens/TLAS state so progressive accumulation auto-resets on any change
    uint64_t sh = 0xcbf29ce484222325ull;
    auto q_arr = [&](const float *arr, size_t n) {
        for (size_t i = 0u; i < n; ++i) {
            int32_t q = static_cast<int32_t>(std::round(arr[i] * 1000.0f));
            sh = hash_bytes_64(sh, &q, sizeof(q));
        }
    };
    q_arr(sp.unjittered_vp, 16u);
    q_arr(sp.base.cam_pos, 3u);
    q_arr(sp.base.sun_dir_intensity, 4u);
    int32_t q_lens[3] = {
        static_cast<int32_t>(std::round(aperture * 1000.0f)),
        static_cast<int32_t>(std::round(focus_dist * 100.0f)),
        static_cast<int32_t>(max_bounces)
    };
    sh = hash_bytes_64(sh, q_lens, sizeof(q_lens));
    uint32_t tlas_n = rt.diag_tlas_n;
    sh = hash_bytes_64(sh, &tlas_n, sizeof(tlas_n));

    if (rt.pt_reset_pending || sc.phase6_cfg.pathtrace_reset != 0u || sh != rt.pt_last_scene_hash) {
        rt.pt_sample_count = 0u;
        rt.pt_last_scene_hash = sh;
        rt.pt_reset_pending = false;
        sc.phase6_cfg.pathtrace_reset = 0u;
    }

    GpuPathtraceParams ptp = {};
    ptp.pt_meta[0] = sc.render_w;
    ptp.pt_meta[1] = sc.render_h;
    ptp.pt_meta[2] = rt.pt_sample_count;
    ptp.pt_meta[3] = max_bounces;
    ptp.pt_lens[0] = aperture;
    ptp.pt_lens[1] = focus_dist;
    ptp.pt_lens[2] = (sc.phase6_cfg.pathtrace_exposure > 0.01f) ? sc.phase6_cfg.pathtrace_exposure : 1.0f;
    ptp.pt_lens[3] = static_cast<float>(sc.frame_index & 0xFFFFu);
    cmd->writeBuffer(rt.pt_cb, &ptp, sizeof(ptp));

    {
        nvrhi::ComputeState cs;
        cs.pipeline = rt.pso_pathtrace;
        cs.bindings = { rt.bs_pathtrace, sc.bindless_table };
        cmd->setComputeState(cs);
        cmd->dispatch((sc.render_w + 7u) / 8u, (sc.render_h + 7u) / 8u, 1u);
    }

    ++rt.pt_sample_count;
    sc.phase6_stats.pathtrace_active    = 1u;
    sc.phase6_stats.pathtrace_samples   = rt.pt_sample_count;
    sc.phase6_stats.pathtrace_bounces   = max_bounces;
    sc.phase6_stats.pathtrace_converged = (rt.pt_sample_count >= 64u) ? 1u : 0u;
    sc.phase6_stats.pathtrace_pass_us   = static_cast<uint32_t>(now_us() - t0);
    return true;
}

} // namespace threert_rhi

extern "C" {

uint32_t tr_rhi_configure_raytracing(uint64_t handle, const TrRhiRayTracingConfig *cfg) {
    if (!handle || !cfg) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->p5_rt) return 0u;

    auto &sc = *ctx->scene;
    auto &rt = *sc.p5_rt;
    const uint32_t old_half = sc.rt_cfg.half_res;
    const uint32_t old_max  = sc.rt_cfg.max_tlas_instances;
    sc.rt_cfg = *cfg;

    if (sc.rt_cfg.max_tlas_instances == 0u) sc.rt_cfg.max_tlas_instances = 4096u;
    if (sc.rt_cfg.blas_build_budget == 0u)  sc.rt_cfg.blas_build_budget  = 128u;
    if (sc.rt_cfg.denoise_passes > 3u)      sc.rt_cfg.denoise_passes     = 3u;
    if (sc.rt_cfg.reflection_intensity <= 0.0f) sc.rt_cfg.reflection_intensity = 1.0f;
    if (sc.rt_cfg.roughness_cutoff <= 0.05f)    sc.rt_cfg.roughness_cutoff     = 0.72f;
    if (sc.rt_cfg.max_ray_distance <= 10.0f)    sc.rt_cfg.max_ray_distance     = 180.0f;
    if (sc.rt_cfg.shadow_sun_radius <= 0.0005f) sc.rt_cfg.shadow_sun_radius    = 0.018f;
    if (sc.rt_cfg.shadow_blend <= 0.0f)         sc.rt_cfg.shadow_blend         = 0.85f;
    if (sc.rt_cfg.rt_gi_intensity <= 0.0f)      sc.rt_cfg.rt_gi_intensity      = 0.75f;
    if (sc.rt_cfg.temporal_alpha <= 0.01f)      sc.rt_cfg.temporal_alpha       = 0.14f;
    if (sc.rt_cfg.normal_bias <= 0.005f)        sc.rt_cfg.normal_bias          = 0.06f;

    if (!rt.hw_supported) {
        sc.rt_stats.hw_supported = 0u;
        sc.rt_stats.fallback_active = (cfg->enable_rt_reflections || cfg->enable_rt_shadows || cfg->enable_rt_gi) ? 1u : 0u;
        return 1u;
    }

    if (sc.rt_cfg.max_tlas_instances > rt.tlas_cap || sc.rt_cfg.max_tlas_instances != old_max) {
        if (ctx->device) ctx->device->waitForIdle();
        if (!threert_rhi::ensure_tlas_capacity(*ctx, rt, sc.rt_cfg.max_tlas_instances)) return 0u;
    }
    if (sc.rt_cfg.half_res != old_half) {
        if (ctx->device) ctx->device->waitForIdle();
        if (!threert_rhi::rebuild_phase5_rt_resolution_bindings(*ctx)) return 0u;
    }
    if (cfg->reset_history != 0u) {
        rt.hist_reset_pending = true;
    }
    return 1u;
}

uint32_t tr_rhi_raytracing_stats(uint64_t handle, TrRhiRayTracingStats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    *stats_out = ctx->scene->rt_stats;
    return 1u;
}

} // extern "C"
