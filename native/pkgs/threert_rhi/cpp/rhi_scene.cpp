// Three-Rattle Native RHI — Phase 1 + Phase 2 Full NVRHI DX12 PBR, CSM, PMREM, GTAO, Bloom, VFX,
// SM 6.6 Uncapped Bindless Heap, Unified Mega-Buffers, 2-Pass Hi-Z Occlusion Culling & Hardware Mesh Shaders
#include "rhi_internal.h"
#ifdef _WIN32
#include <nvrhi/d3d12.h>
#endif
#include <intrin.h>

#include "g_cull_cs_dxil.h"
#include "g_cull_pass2_cs_dxil.h"
#include "g_hiz_mip0_cs_dxil.h"
#include "g_hiz_down_cs_dxil.h"
#include "g_pmrem_cs_dxil.h"
#include "g_shadow_vs_dxil.h"
#include "g_shadow_skinned_vs_dxil.h"
#include "g_shadow_pbr_vs_dxil.h"
#include "g_sky_vs_dxil.h"
#include "g_sky_fs_dxil.h"
#include "g_pbr_vs_dxil.h"
#include "g_pbr_skinned_vs_dxil.h"
#include "g_pbr_fs_dxil.h"
#include "g_pbr_ext_vs_dxil.h"
#include "g_pbr_ext_fs_dxil.h"
#include "g_meshlet_as_dxil.h"
#include "g_meshlet_pbr_ms_dxil.h"
#include "g_meshlet_pbr_ext_ms_dxil.h"
#include "g_vfx_vs_dxil.h"
#include "g_vfx_fs_dxil.h"
#include "g_alpha_vs_dxil.h"
#include "g_alpha_fs_dxil.h"
#include "g_line_vs_dxil.h"
#include "g_line_fs_dxil.h"
#include "g_gtao_cs_dxil.h"
#include "g_gtao_blur_cs_dxil.h"
#include "g_bloom_cs_dxil.h"
#include "g_linear_depth_cs_dxil.h"
#include "g_taau_cs_dxil.h"
#include "g_rcas_cs_dxil.h"
#include "g_luma_hist_cs_dxil.h"
#include "g_luma_adapt_cs_dxil.h"
#include "g_post_vs_dxil.h"
#include "g_post_fs_dxil.h"
#include "g_overlay_vs_dxil.h"
#include "g_overlay_fs_dxil.h"
#include "g_foliage_stamps_cs_dxil.h"
#include "g_vbuf_rigid_ms_dxil.h"
#include "g_vbuf_pbr_ext_ms_dxil.h"
#include "g_vbuf_opaque_ps_dxil.h"
#include "g_vbuf_alpha_ps_dxil.h"
#include "g_vbuf_shade_cs_dxil.h"
#include "g_crater_stamp_cs_dxil.h"
#include "g_ui_vector_vs_dxil.h"
#include "g_ui_vector_fs_dxil.h"
#include "g_mdi_pack_meshlet_cs_dxil.h"
#include "g_vrs_rate_cs_dxil.h"

#include "g_cull_cs_spv.h"
#include "g_cull_pass2_cs_spv.h"
#include "g_hiz_mip0_cs_spv.h"
#include "g_hiz_down_cs_spv.h"
#include "g_pmrem_cs_spv.h"
#include "g_shadow_vs_spv.h"
#include "g_shadow_skinned_vs_spv.h"
#include "g_shadow_pbr_vs_spv.h"
#include "g_sky_vs_spv.h"
#include "g_sky_fs_spv.h"
#include "g_pbr_vs_spv.h"
#include "g_pbr_skinned_vs_spv.h"
#include "g_pbr_fs_spv.h"
#include "g_pbr_ext_vs_spv.h"
#include "g_pbr_ext_fs_spv.h"
#include "g_meshlet_as_spv.h"
#include "g_meshlet_pbr_ms_spv.h"
#include "g_meshlet_pbr_ext_ms_spv.h"
#include "g_vfx_vs_spv.h"
#include "g_vfx_fs_spv.h"
#include "g_alpha_vs_spv.h"
#include "g_alpha_fs_spv.h"
#include "g_line_vs_spv.h"
#include "g_line_fs_spv.h"
#include "g_gtao_cs_spv.h"
#include "g_gtao_blur_cs_spv.h"
#include "g_bloom_cs_spv.h"
#include "g_linear_depth_cs_spv.h"
#include "g_taau_cs_spv.h"
#include "g_rcas_cs_spv.h"
#include "g_luma_hist_cs_spv.h"
#include "g_luma_adapt_cs_spv.h"
#include "g_post_vs_spv.h"
#include "g_post_fs_spv.h"
#include "g_overlay_vs_spv.h"
#include "g_overlay_fs_spv.h"
#include "g_foliage_stamps_cs_spv.h"
#include "g_vbuf_rigid_ms_spv.h"
#include "g_vbuf_pbr_ext_ms_spv.h"
#include "g_vbuf_opaque_ps_spv.h"
#include "g_vbuf_alpha_ps_spv.h"
#include "g_vbuf_shade_cs_spv.h"
#include "g_crater_stamp_cs_spv.h"
#include "g_ui_vector_vs_spv.h"
#include "g_ui_vector_fs_spv.h"
#include "g_mdi_pack_meshlet_cs_spv.h"
#include "g_vrs_rate_cs_spv.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace threert_rhi {

namespace {

// Exact 4x4 matrix inversion (column-major, matches Blood `Mat4.invert`)
bool invert_mat4_col(const float m[16], float inv_out[16]) {
    float inv[16];
    inv[0] = m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
    inv[4] = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
    inv[8] = m[4]*m[9]*m[15] - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
    inv[12] = -m[4]*m[9]*m[14] + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
    inv[1] = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
    inv[5] = m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
    inv[9] = -m[0]*m[9]*m[15] + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
    inv[13] = m[0]*m[9]*m[14] - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
    inv[2] = m[1]*m[6]*m[15] - m[1]*m[7]*m[14] - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7] - m[13]*m[3]*m[6];
    inv[6] = -m[0]*m[6]*m[15] + m[0]*m[7]*m[14] + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7] + m[12]*m[3]*m[6];
    inv[10] = m[0]*m[5]*m[15] - m[0]*m[7]*m[13] - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7] - m[12]*m[3]*m[5];
    inv[14] = -m[0]*m[5]*m[14] + m[0]*m[6]*m[13] + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6] + m[12]*m[2]*m[5];
    inv[3] = -m[1]*m[6]*m[11] + m[1]*m[7]*m[10] + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7] + m[9]*m[3]*m[6];
    inv[7] = m[0]*m[6]*m[11] - m[0]*m[7]*m[10] - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7] - m[8]*m[3]*m[6];
    inv[11] = -m[0]*m[5]*m[11] + m[0]*m[7]*m[9] + m[4]*m[1]*m[11] - m[4]*m[3]*m[9] - m[8]*m[1]*m[7] + m[8]*m[3]*m[5];
    inv[15] = m[0]*m[5]*m[10] - m[0]*m[6]*m[9] - m[4]*m[1]*m[10] + m[4]*m[2]*m[9] + m[8]*m[1]*m[6] - m[8]*m[2]*m[5];
    float det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
    if (std::fabs(det) < 1e-12f) return false;
    float inv_det = 1.0f / det;
    for (int i = 0; i < 16; ++i) inv_out[i] = inv[i] * inv_det;
    return true;
}

nvrhi::GraphicsPipelineHandle build_post_pipeline(
    RhiContext &ctx,
    const nvrhi::FramebufferInfo &fb_info)
{
    auto &sc = *ctx.scene;
    nvrhi::GraphicsPipelineDesc desc;
    desc.VS = sc.vs_post;
    desc.PS = sc.fs_post;
    desc.primType = nvrhi::PrimitiveType::TriangleList;
    desc.bindingLayouts = { sc.bl_post };
    desc.renderState.depthStencilState.depthTestEnable = false;
    desc.renderState.depthStencilState.depthWriteEnable = false;
    desc.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
    return ctx.device->createGraphicsPipeline(desc, fb_info);
}

nvrhi::GraphicsPipelineHandle build_overlay_pipeline(
    RhiContext &ctx,
    const nvrhi::FramebufferInfo &fb_info)
{
    auto &sc = *ctx.scene;
    nvrhi::GraphicsPipelineDesc desc;
    desc.VS = sc.vs_overlay;
    desc.PS = sc.fs_overlay;
    desc.primType = nvrhi::PrimitiveType::TriangleList;
    desc.bindingLayouts = { sc.bl_overlay, sc.bl_bindless };
    desc.renderState.depthStencilState.depthTestEnable = false;
    desc.renderState.depthStencilState.depthWriteEnable = false;
    desc.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
    desc.renderState.blendState.targets[0]
        .enableBlend()
        .setSrcBlend(nvrhi::BlendFactor::SrcAlpha)
        .setDestBlend(nvrhi::BlendFactor::InvSrcAlpha)
        .setBlendOp(nvrhi::BlendOp::Add)
        .setSrcBlendAlpha(nvrhi::BlendFactor::One)
        .setDestBlendAlpha(nvrhi::BlendFactor::InvSrcAlpha)
        .setBlendOpAlpha(nvrhi::BlendOp::Add);
    return ctx.device->createGraphicsPipeline(desc, fb_info);
}

nvrhi::GraphicsPipelineHandle build_ui_vector_pipeline(
    RhiContext &ctx,
    const nvrhi::FramebufferInfo &fb_info)
{
    auto &sc = *ctx.scene;
    nvrhi::GraphicsPipelineDesc desc;
    desc.VS = sc.vs_ui_vector;
    desc.PS = sc.fs_ui_vector;
    desc.primType = nvrhi::PrimitiveType::TriangleList;
    desc.bindingLayouts = { sc.bl_ui_vector };
    desc.renderState.depthStencilState.depthTestEnable = false;
    desc.renderState.depthStencilState.depthWriteEnable = false;
    desc.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
    desc.renderState.blendState.targets[0]
        .enableBlend()
        .setSrcBlend(nvrhi::BlendFactor::SrcAlpha)
        .setDestBlend(nvrhi::BlendFactor::InvSrcAlpha)
        .setBlendOp(nvrhi::BlendOp::Add)
        .setSrcBlendAlpha(nvrhi::BlendFactor::One)
        .setDestBlendAlpha(nvrhi::BlendFactor::InvSrcAlpha)
        .setBlendOpAlpha(nvrhi::BlendOp::Add);
    return ctx.device->createGraphicsPipeline(desc, fb_info);
}

void encode_build_hiz(SceneState &sc, nvrhi::ICommandList *cmd) {
    if (!sc.hiz_tex || !sc.pso_hiz_mip0 || !sc.pso_hiz_down) return;
    for (uint32_t m = 0u; m < sc.hiz_mips; ++m) {
        const uint32_t dw = std::max(sc.hiz_w >> m, 1u);
        const uint32_t dh = std::max(sc.hiz_h >> m, 1u);
        nvrhi::ComputeState cs;
        cs.pipeline = (m == 0u) ? sc.pso_hiz_mip0 : sc.pso_hiz_down;
        cs.bindings = { sc.bs_hiz[m] };
        cmd->setComputeState(cs);
        cmd->dispatch((dw + 7u) / 8u, (dh + 7u) / 8u, 1u);
    }
}

inline bool is_vbuffer_eligible_mesh(const MeshSlot &ms) {
    if (ms.mesh_kind == 1u || ms.meshlet_count == 0u) return false;
    if ((ms.mat.pbr_flags & (TR_RHI_PBR_FLAG_WATER | TR_RHI_PBR_FLAG_PLANET_ORBITAL)) != 0u) return false;
    return true;
}

struct MdiPackPushCpu {
    uint32_t entry_count;
    uint32_t bucket_stride;
    uint32_t pad0;
    uint32_t pad1;
};

struct VrsPushCpu {
    uint32_t render_w;
    uint32_t render_h;
    uint32_t tile_size;
    uint32_t vrs_mode;
};

inline nvrhi::d3d12::ICommandList *get_d3d12_mdi_cmd_list(const RhiContext &ctx, nvrhi::ICommandList *cmd) {
#ifdef _WIN32
    if (ctx.caps.backend_id != TR_RHI_BACKEND_D3D12 || !cmd) return nullptr;
    return static_cast<nvrhi::d3d12::ICommandList *>(
        cmd->getNativeObject(nvrhi::ObjectTypes::Nvrhi_D3D12_CommandList));
#else
    (void)ctx;
    (void)cmd;
    return nullptr;
#endif
}

inline void apply_vrs_graphics_state(const SceneState &sc, bool use_vrs, nvrhi::GraphicsState &gs) {
    if (use_vrs && sc.hdr_fb_vrs) {
        gs.framebuffer = sc.hdr_fb_vrs;
        gs.shadingRateState
            .setEnabled(true)
            .setShadingRate(nvrhi::VariableShadingRate::e1x1)
            .setPipelinePrimitiveCombiner(nvrhi::ShadingRateCombiner::Passthrough)
            .setImageCombiner(nvrhi::ShadingRateCombiner::Override);
    } else {
        gs.framebuffer = sc.hdr_fb;
    }
}

uint32_t encode_vbuffer_geometry_pass(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    const nvrhi::Viewport &vp,
    size_t n_meshes,
    const uint32_t *mesh_offsets,
    const uint32_t *mesh_counts,
    const TrRhiInstance *dyn_instances,
    size_t n_static,
    size_t n_dyn,
    bool use_gpu_cull,
    uint32_t &out_mdi_vbuf_calls,
    uint32_t &out_mdi_meshes_batched)
{
    auto &sc = *ctx.scene;
    uint32_t draws = 0u;
    out_mdi_vbuf_calls = 0u;

    auto *d3d_cl = get_d3d12_mdi_cmd_list(ctx, cmd);
    const bool use_mdi = use_gpu_cull && (sc.phase11_cfg.mdi_enabled != 0u) && (d3d_cl != nullptr) &&
                         sc.pso_mdi_pack_meshlet && sc.bs_mdi_pack_pass1 &&
                         sc.mdi_bucket_entries_buf && sc.mdi_meshlet_args_buf && sc.mdi_meshlet_counts_buf;

    if (use_mdi) {
        nvrhi::IMeshletPipeline *bucket_psos[SceneState::kMdiMaxBuckets] = {
            sc.pso_vbuf_rigid.Get(),
            sc.pso_vbuf_rigid_alpha.Get(),
            sc.pso_vbuf_pbr_ext.Get(),
            sc.pso_vbuf_pbr_ext_alpha.Get()
        };
        uint32_t bucket_caps[SceneState::kMdiMaxBuckets] = {};
        sc.mdi_entries_scratch.clear();
        for (size_t m = 0u; m < n_meshes; ++m) {
            const auto &ms = sc.meshes[m];
            if (!ms.loaded || mesh_counts[m] == 0u || ms.index_count == 0u) continue;
            if (!is_vbuffer_eligible_mesh(ms)) continue;

            uint32_t bkt = 0u;
            if (ms.mesh_kind == 2u) {
                bkt = ((ms.mat.pbr_flags & TR_RHI_PBR_FLAG_FOLIAGE) != 0u) ? 3u : 2u;
            } else {
                bool rigid_alpha = false;
                const uint32_t off = mesh_offsets[m];
                const TrRhiInstance *first_inst = nullptr;
                if (off < n_static) {
                    first_inst = &sc.static_instances_cpu[off];
                } else if (dyn_instances && (off - n_static) < n_dyn) {
                    first_inst = &dyn_instances[off - n_static];
                }
                if (first_inst) {
                    const uint32_t f_u = static_cast<uint32_t>(std::max(first_inst->mat_meta[3], 0.0f) + 0.5f);
                    rigid_alpha = (f_u & 256u) != 0u;
                }
                bkt = (rigid_alpha && bucket_psos[1]) ? 1u : 0u;
            }
            if (!bucket_psos[bkt]) continue;
            sc.mdi_entries_scratch.push_back(static_cast<uint32_t>(m));
            sc.mdi_entries_scratch.push_back(bkt);
            ++bucket_caps[bkt];
        }

        const uint32_t entry_count = static_cast<uint32_t>(sc.mdi_entries_scratch.size() / 2u);
        if (entry_count == 0u) return 0u;

        cmd->writeBuffer(sc.mdi_bucket_entries_buf, sc.mdi_entries_scratch.data(), sc.mdi_entries_scratch.size() * sizeof(uint32_t));
        cmd->clearBufferUInt(sc.mdi_meshlet_counts_buf, 0u);
        {
            MdiPackPushCpu pp = { entry_count, SceneState::kMdiSlotStride, 0u, 0u };
            nvrhi::ComputeState cs;
            cs.pipeline = sc.pso_mdi_pack_meshlet;
            cs.bindings = { sc.bs_mdi_pack_pass1 };
            cmd->setComputeState(cs);
            cmd->setPushConstants(&pp, sizeof(pp));
            cmd->dispatch((entry_count + 63u) / 64u, 1u, 1u);
        }

        for (uint32_t b = 0u; b < SceneState::kMdiMaxBuckets; ++b) {
            if (bucket_caps[b] == 0u || !bucket_psos[b]) continue;
            nvrhi::MeshletState mls;
            mls.pipeline = bucket_psos[b];
            mls.framebuffer = sc.vbuf_fb;
            mls.viewport.addViewportAndScissorRect(vp);
            mls.bindings = { sc.bs_scene, sc.bindless_table, sc.bs_meshlet_geom };
            mls.indirectParams = sc.mdi_meshlet_args_buf;
            mls.indirectCountBuffer = sc.mdi_meshlet_counts_buf;
            cmd->setMeshletState(mls);
            d3d_cl->dispatchMeshMultiIndirectCount(
                b * SceneState::kMdiSlotStride * 16u,
                b * sizeof(uint32_t),
                bucket_caps[b]);
            ++draws;
            ++out_mdi_vbuf_calls;
        }
        out_mdi_meshes_batched += entry_count;
        return draws;
    }

    for (size_t m = 0u; m < n_meshes; ++m) {
        const auto &ms = sc.meshes[m];
        if (!ms.loaded || mesh_counts[m] == 0u || ms.index_count == 0u) continue;
        if (!is_vbuffer_eligible_mesh(ms)) continue;

        nvrhi::IMeshletPipeline *pipe = nullptr;
        if (ms.mesh_kind == 2u) {
            pipe = ((ms.mat.pbr_flags & TR_RHI_PBR_FLAG_FOLIAGE) != 0u)
                ? sc.pso_vbuf_pbr_ext_alpha.Get()
                : sc.pso_vbuf_pbr_ext.Get();
        } else {
            bool rigid_alpha = false;
            const uint32_t off = mesh_offsets[m];
            const TrRhiInstance *first_inst = nullptr;
            if (off < n_static) {
                first_inst = &sc.static_instances_cpu[off];
            } else if (dyn_instances && (off - n_static) < n_dyn) {
                first_inst = &dyn_instances[off - n_static];
            }
            if (first_inst) {
                const uint32_t f_u = static_cast<uint32_t>(std::max(first_inst->mat_meta[3], 0.0f) + 0.5f);
                rigid_alpha = (f_u & 256u) != 0u;
            }
            pipe = (rigid_alpha && sc.pso_vbuf_rigid_alpha) ? sc.pso_vbuf_rigid_alpha.Get() : sc.pso_vbuf_rigid.Get();
        }
        if (!pipe) continue;

        const uint32_t mid = static_cast<uint32_t>(m);
        nvrhi::MeshletState mls;
        mls.pipeline = pipe;
        mls.framebuffer = sc.vbuf_fb;
        mls.viewport.addViewportAndScissorRect(vp);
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
        ++draws;
    }
    return draws;
}

uint32_t encode_opaque_geometry_pass(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    const nvrhi::Viewport &vp,
    size_t n_meshes,
    const uint32_t *mesh_counts,
    bool use_gpu_cull,
    bool use_meshlets,
    bool use_earlyz,
    bool skip_vbuffer_meshes,
    bool use_vrs,
    bool is_pass2,
    nvrhi::IBindingSet *scene_bs,
    nvrhi::IBuffer *indirect_buf,
    nvrhi::IBuffer *meshlet_indirect_buf,
    uint32_t &io_mdi_calls,
    uint32_t &io_mdi_meshes_batched)
{
    auto &sc = *ctx.scene;
    uint32_t draws = 0u;

    auto *d3d_cl = get_d3d12_mdi_cmd_list(ctx, cmd);
    nvrhi::IBindingSet *pack_bs = is_pass2 ? sc.bs_mdi_pack_pass2.Get() : sc.bs_mdi_pack_pass1.Get();
    nvrhi::IBuffer *mdi_args = is_pass2 ? sc.mdi_pass2_args_buf.Get() : sc.mdi_meshlet_args_buf.Get();
    nvrhi::IBuffer *mdi_cnts = is_pass2 ? sc.mdi_pass2_counts_buf.Get() : sc.mdi_meshlet_counts_buf.Get();
    const bool can_mdi_meshlet = use_gpu_cull && use_meshlets && sc.mesh_shader_ready && sc.bs_meshlet_geom &&
                                 (sc.phase11_cfg.mdi_enabled != 0u) && (d3d_cl != nullptr) &&
                                 sc.pso_mdi_pack_meshlet && pack_bs && sc.mdi_bucket_entries_buf && mdi_args && mdi_cnts;

    bool did_mdi_meshlets = false;
    if (can_mdi_meshlet) {
        nvrhi::IMeshletPipeline *bucket_psos[SceneState::kMdiMaxBuckets] = {
            sc.pso_meshlet_pbr.Get(),
            sc.pso_meshlet_pbr_ext.Get(),
            sc.pso_meshlet_pbr_earlyz.Get(),
            sc.pso_meshlet_pbr_ext_earlyz.Get()
        };
        uint32_t bucket_caps[SceneState::kMdiMaxBuckets] = {};
        sc.mdi_entries_scratch.clear();
        for (size_t m = 0u; m < n_meshes; ++m) {
            const auto &ms = sc.meshes[m];
            if (!ms.loaded || mesh_counts[m] == 0u || ms.index_count == 0u) continue;
            if (skip_vbuffer_meshes && is_vbuffer_eligible_mesh(ms)) continue;
            if (ms.meshlet_count == 0u || ms.mesh_kind == 1u) continue;

            const bool slot_earlyz = use_earlyz &&
                                     ((ms.mat.pbr_flags & (TR_RHI_PBR_FLAG_FOLIAGE | TR_RHI_PBR_FLAG_WATER)) == 0u) &&
                                     bucket_psos[2] && bucket_psos[3];
            uint32_t bkt = (ms.mesh_kind == 2u) ? (slot_earlyz ? 3u : 1u) : (slot_earlyz ? 2u : 0u);
            if (!bucket_psos[bkt]) continue;
            sc.mdi_entries_scratch.push_back(static_cast<uint32_t>(m));
            sc.mdi_entries_scratch.push_back(bkt);
            ++bucket_caps[bkt];
        }

        const uint32_t entry_count = static_cast<uint32_t>(sc.mdi_entries_scratch.size() / 2u);
        if (entry_count >= (is_pass2 ? 1u : 2u)) {
            cmd->writeBuffer(sc.mdi_bucket_entries_buf, sc.mdi_entries_scratch.data(), sc.mdi_entries_scratch.size() * sizeof(uint32_t));
            cmd->clearBufferUInt(mdi_cnts, 0u);
            {
                MdiPackPushCpu pp = { entry_count, SceneState::kMdiSlotStride, 0u, 0u };
                nvrhi::ComputeState cs;
                cs.pipeline = sc.pso_mdi_pack_meshlet;
                cs.bindings = { pack_bs };
                cmd->setComputeState(cs);
                cmd->setPushConstants(&pp, sizeof(pp));
                cmd->dispatch((entry_count + 63u) / 64u, 1u, 1u);
            }
            for (uint32_t b = 0u; b < SceneState::kMdiMaxBuckets; ++b) {
                if (bucket_caps[b] == 0u || !bucket_psos[b]) continue;
                nvrhi::MeshletState mls;
                mls.pipeline = bucket_psos[b];
                mls.framebuffer = sc.hdr_fb;
                mls.viewport.addViewportAndScissorRect(vp);
                mls.bindings = { scene_bs, sc.bindless_table, sc.bs_meshlet_geom };
                mls.indirectParams = mdi_args;
                mls.indirectCountBuffer = mdi_cnts;
                cmd->setMeshletState(mls);
                d3d_cl->dispatchMeshMultiIndirectCount(
                    b * SceneState::kMdiSlotStride * 16u,
                    b * sizeof(uint32_t),
                    bucket_caps[b]);
                ++draws;
                ++io_mdi_calls;
            }
            io_mdi_meshes_batched += entry_count;
            did_mdi_meshlets = true;
        }
    }

    for (size_t m = 0u; m < n_meshes; ++m) {
        const auto &ms = sc.meshes[m];
        if (!ms.loaded || mesh_counts[m] == 0u || ms.index_count == 0u) continue;
        if (skip_vbuffer_meshes && is_vbuffer_eligible_mesh(ms)) continue;

        const uint32_t mid = static_cast<uint32_t>(m);
        const bool dispatch_as_meshlet = use_meshlets && sc.mesh_shader_ready &&
                                         sc.bs_meshlet_geom && (ms.meshlet_count > 0u) &&
                                         (ms.mesh_kind != 1u);

        if (dispatch_as_meshlet) {
            if (did_mdi_meshlets) continue;
            const bool slot_earlyz = use_earlyz &&
                                     ((ms.mat.pbr_flags & (TR_RHI_PBR_FLAG_FOLIAGE | TR_RHI_PBR_FLAG_WATER)) == 0u) &&
                                     sc.pso_meshlet_pbr_earlyz && sc.pso_meshlet_pbr_ext_earlyz;
            nvrhi::MeshletState mls;
            if (slot_earlyz) {
                mls.pipeline = (ms.mesh_kind == 2u) ? sc.pso_meshlet_pbr_ext_earlyz : sc.pso_meshlet_pbr_earlyz;
            } else {
                mls.pipeline = (ms.mesh_kind == 2u) ? sc.pso_meshlet_pbr_ext : sc.pso_meshlet_pbr;
            }
            mls.framebuffer = sc.hdr_fb;
            mls.viewport.addViewportAndScissorRect(vp);
            mls.bindings = { scene_bs, sc.bindless_table, sc.bs_meshlet_geom };
            if (use_gpu_cull) {
                mls.indirectParams = meshlet_indirect_buf;
            }
            cmd->setMeshletState(mls);
            cmd->setPushConstants(&mid, sizeof(mid));

            if (use_gpu_cull) {
                cmd->dispatchMeshIndirect(static_cast<uint32_t>(m * sizeof(GpuDispatchMeshIndirectArgs)), 1u);
            } else {
                const uint32_t groups_y = (ms.meshlet_count + 31u) / 32u;
                cmd->dispatchMesh(mesh_counts[m], groups_y, 1u);
            }
            ++draws;
            continue;
        }

        nvrhi::IBuffer *vb = (ms.mesh_kind == 1u) ? sc.mega_vb_skinned.buf.Get()
                           : (ms.mesh_kind == 2u) ? sc.mega_vb_pbr.buf.Get()
                                                  : sc.mega_vb_rigid.buf.Get();
        nvrhi::GraphicsState gs;
        gs.pipeline = (ms.mesh_kind == 1u) ? sc.pso_pbr_skinned
                    : (ms.mesh_kind == 2u) ? sc.pso_pbr_ext
                                           : sc.pso_pbr;
        apply_vrs_graphics_state(sc, use_vrs, gs);
        gs.viewport.addViewportAndScissorRect(vp);
        gs.bindings = { scene_bs, sc.bindless_table };
        gs.vertexBuffers = { { vb, 0u, 0u } };
        gs.indexBuffer = { sc.mega_ib.buf, nvrhi::Format::R32_UINT, 0u };
        if (use_gpu_cull) {
            gs.indirectParams = indirect_buf;
        }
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
        ++draws;
    }
    return draws;
}

static inline uint32_t sec_to_clamped_us(float sec) {
    if (!std::isfinite(sec) || sec <= 0.0f) return 0u;
    const double us = static_cast<double>(sec) * 1e6;
    if (us >= 10000000.0) return 10000000u;
    return static_cast<uint32_t>(us + 0.5);
}

void poll_pass_timer_ring(RhiContext &ctx) {
    if (!ctx.scene || !ctx.device || !ctx.scene->pass_timers_ready) return;
    auto &sc = *ctx.scene;
    // Walk oldest -> newest submission order so pass_timings holds the freshest resolved frame.
    for (uint32_t off = 0u; off < kPassTimerRingSlots; ++off) {
        const uint32_t idx = (sc.pass_timer_write_idx + off) % kPassTimerRingSlots;
        auto &slot = sc.pass_timer_ring[idx];
        if (!slot.in_flight) continue;

        bool all_ready = true;
        for (uint32_t k = 0u; k < kPassTimerCount; ++k) {
            if (slot.active[k] && slot.queries[k]) {
                if (!ctx.device->pollTimerQuery(slot.queries[k])) {
                    all_ready = false;
                    break;
                }
            }
        }
        if (!all_ready) continue;

        uint32_t us[kPassTimerCount] = {};
        for (uint32_t k = 0u; k < kPassTimerCount; ++k) {
            if (slot.active[k] && slot.queries[k]) {
                us[k] = sec_to_clamped_us(ctx.device->getTimerQueryTime(slot.queries[k]));
                ctx.device->resetTimerQuery(slot.queries[k]);
                slot.active[k] = false;
            }
        }
        slot.in_flight = false;

        sc.pass_timings.valid              = 1u;
        sc.pass_timings.frame_index        = slot.frame_index;
        sc.pass_timings.total_gpu_us       = us[kPassTimerTotal];
        sc.pass_timings.cull_us            = us[kPassTimerCull];
        sc.pass_timings.vsm_zpre_us        = us[kPassTimerVsmZpre];
        sc.pass_timings.opaque_pass1_us    = us[kPassTimerOpaquePass1];
        sc.pass_timings.hiz_pass2_us       = us[kPassTimerHizPass2];
        sc.pass_timings.sky_us             = us[kPassTimerSky];
        sc.pass_timings.rt_us              = us[kPassTimerRt];
        sc.pass_timings.transparent_vfx_us = us[kPassTimerTransparentVfx];
        sc.pass_timings.gtao_vol_us        = us[kPassTimerGtaoVol];
        sc.pass_timings.upscaler_us        = us[kPassTimerUpscaler];
        sc.pass_timings.post_us            = us[kPassTimerPost];
        sc.pass_timings.cpu_encode_us      = slot.cpu_encode_us;
    }
}

struct ScopedPassTimer {
    nvrhi::ICommandList *cmd = nullptr;
    PassTimerRingSlot *slot = nullptr;
    PassTimerId id = kPassTimerTotal;
    bool running = false;

    ScopedPassTimer(nvrhi::ICommandList *c, PassTimerRingSlot *s, PassTimerId pid, bool enabled = true)
        : cmd(c), slot(s), id(pid)
    {
        if (enabled && cmd && slot && slot->queries[pid]) {
            slot->active[pid] = true;
            cmd->beginTimerQuery(slot->queries[pid]);
            running = true;
        }
    }
    ~ScopedPassTimer() {
        if (running) {
            cmd->endTimerQuery(slot->queries[id]);
        }
    }
};

uint32_t encode_scene_frame(
    RhiContext &ctx,
    const TrRhiSceneParams *params,
    const float *frustum_planes,
    size_t frustum_planes_len,
    const TrRhiInstance *instances,
    size_t instance_count,
    const uint32_t *mesh_offsets,
    size_t mesh_offsets_len,
    const uint32_t *mesh_counts,
    size_t mesh_counts_len,
    const TrRhiPointLight *lights,
    size_t light_count,
    bool copy_to_staging,
    bool upload_static_data,
    nvrhi::IFramebuffer *present_fb,
    nvrhi::IGraphicsPipeline *present_pso,
    uint32_t present_w,
    uint32_t present_h,
    uint32_t post_output_mode)
{
    auto &sc = *ctx.scene;
    const uint64_t enc_t0 = now_us();
    poll_pass_timer_ring(ctx);

    // Phase 11.4: Smooth Closed-Loop Dynamic Resolution Scaling (DRS) before opening command lists
    {
        const uint32_t drs_up = select_active_upscaler(ctx, sc.temporal_cfg.upscaler_mode);
        if (drs_up != TR_RHI_UPSCALER_OFF && !copy_to_staging) {
            if (sc.drs_base_render_w == 0u || sc.drs_base_render_h == 0u) {
                compute_render_resolution(
                    sc.display_w, sc.display_h, drs_up, sc.temporal_cfg.quality_mode,
                    sc.drs_base_render_w, sc.drs_base_render_h);
            }
            if (sc.phase11_cfg.drs_target_fps == 0u) {
                if (std::fabs(sc.drs_scale_curr - 1.0f) > 0.005f ||
                    sc.render_w != sc.drs_base_render_w || sc.render_h != sc.drs_base_render_h) {
                    sc.drs_scale_curr = 1.0f;
                    sc.drs_gpu_ema_ms = 0.0f;
                    sc.drs_cooldown_frames = 0u;
                    if (sc.drs_base_render_w > 0u && sc.drs_base_render_h > 0u &&
                        (sc.render_w != sc.drs_base_render_w || sc.render_h != sc.drs_base_render_h)) {
                        rebuild_scene_resolution_targets(ctx, sc.drs_base_render_w, sc.drs_base_render_h, sc.display_w, sc.display_h);
                        configure_upscaler_backend(ctx, drs_up, sc.temporal_cfg.quality_mode,
                            sc.drs_base_render_w, sc.drs_base_render_h, sc.display_w, sc.display_h);
                    }
                }
            } else if (sc.pass_timings.valid && sc.pass_timings.total_gpu_us > 0u) {
                const float min_scale = std::clamp(sc.phase11_cfg.drs_min_scale, 0.50f, 1.0f);
                const float gpu_ms = static_cast<float>(sc.pass_timings.total_gpu_us) * 0.001f;
                sc.drs_gpu_ema_ms = (sc.drs_gpu_ema_ms <= 0.01f) ? gpu_ms : (sc.drs_gpu_ema_ms * 0.85f + gpu_ms * 0.15f);
                const float budget_ms = 1000.0f / static_cast<float>(std::clamp(sc.phase11_cfg.drs_target_fps, 30u, 360u));
                if (sc.drs_cooldown_frames > 0u) {
                    --sc.drs_cooldown_frames;
                } else {
                    float next_scale = sc.drs_scale_curr;
                    if (sc.drs_gpu_ema_ms > budget_ms * 0.92f && sc.drs_scale_curr > min_scale + 0.005f) {
                        next_scale = std::max(min_scale, std::round((sc.drs_scale_curr - 0.05f) * 20.0f) * 0.05f);
                    } else if (sc.drs_gpu_ema_ms < budget_ms * 0.72f && sc.drs_scale_curr < 0.995f) {
                        next_scale = std::min(1.0f, std::round((sc.drs_scale_curr + 0.05f) * 20.0f) * 0.05f);
                    } else if (sc.drs_scale_curr < min_scale - 0.005f) {
                        next_scale = min_scale;
                    }
                    if (std::fabs(next_scale - sc.drs_scale_curr) > 0.005f) {
                        uint32_t nrw = static_cast<uint32_t>(std::round(static_cast<float>(sc.drs_base_render_w) * next_scale));
                        uint32_t nrh = static_cast<uint32_t>(std::round(static_cast<float>(sc.drs_base_render_h) * next_scale));
                        nrw = std::clamp((nrw + 1u) & ~1u, 320u, sc.display_w);
                        nrh = std::clamp((nrh + 1u) & ~1u, 180u, sc.display_h);
                        sc.drs_scale_curr = next_scale;
                        sc.drs_cooldown_frames = 24u;
                        if (nrw != sc.render_w || nrh != sc.render_h) {
                            rebuild_scene_resolution_targets(ctx, nrw, nrh, sc.display_w, sc.display_h);
                            configure_upscaler_backend(ctx, drs_up, sc.temporal_cfg.quality_mode, nrw, nrh, sc.display_w, sc.display_h);
                        }
                    }
                }
            }
        } else if (sc.phase11_cfg.drs_target_fps == 0u) {
            sc.drs_scale_curr = 1.0f;
        }
    }

    PassTimerRingSlot *tslot = nullptr;
    if (sc.pass_timers_ready) {
        auto &cand = sc.pass_timer_ring[sc.pass_timer_write_idx];
        if (!cand.in_flight) {
            tslot = &cand;
            for (uint32_t k = 0u; k < kPassTimerCount; ++k) tslot->active[k] = false;
            tslot->frame_index = static_cast<uint32_t>(sc.frame_index & 0xFFFFFFFFu);
        }
    }
    if (sc.meshlet_bs_dirty) {
        rebuild_meshlet_geom_binding_set(ctx);
    }

    const size_t n_static = std::min<size_t>(sc.static_instances_cpu.size(), sc.instance_cap);
    const size_t dyn_cap  = sc.instance_cap - n_static;
    const size_t raw_dyn_meshes = std::min<size_t>({ mesh_counts_len, mesh_offsets_len, static_cast<size_t>(TR_RHI_MAX_MESHES) });
    const size_t static_n_meshes = std::min<size_t>({ sc.static_mesh_counts.size(), sc.static_mesh_offsets.size(), static_cast<size_t>(TR_RHI_MAX_MESHES) });

    // Phase 5.1: Merge retained dynamic entities (delta-updated in C++) with per-frame transient dynamic instances
    const TrRhiInstance *dyn_inst_ptr = instances;
    size_t n_dyn = std::min<size_t>(instance_count, dyn_cap);
    const uint32_t *dyn_offsets_ptr = mesh_offsets;
    const uint32_t *dyn_counts_ptr = mesh_counts;
    size_t dyn_n_meshes = raw_dyn_meshes;
    const uint64_t *dyn_eids_ptr = (!sc.pending_entity_ids.empty() && sc.pending_entity_ids.size() == n_dyn) ? sc.pending_entity_ids.data() : nullptr;

    uint32_t active_retained_count = 0u;
    if (!sc.retained_entities.empty()) {
        size_t max_m = raw_dyn_meshes;
        for (const auto &re : sc.retained_entities) {
            if ((re.flags & 1u) != 0u && re.mesh_slot < TR_RHI_MAX_MESHES) {
                ++active_retained_count;
                if (static_cast<size_t>(re.mesh_slot) + 1u > max_m) max_m = static_cast<size_t>(re.mesh_slot) + 1u;
            }
        }
        if (active_retained_count > 0u) {
            dyn_n_meshes = std::min<size_t>(max_m, TR_RHI_MAX_MESHES);
            sc.merged_dyn_counts_scratch.assign(dyn_n_meshes, 0u);
            sc.merged_dyn_offsets_scratch.assign(dyn_n_meshes, 0u);
            for (size_t m = 0u; m < raw_dyn_meshes && m < dyn_n_meshes; ++m) {
                sc.merged_dyn_counts_scratch[m] = mesh_counts[m];
            }
            for (const auto &re : sc.retained_entities) {
                if ((re.flags & 1u) != 0u && re.mesh_slot < dyn_n_meshes) {
                    ++sc.merged_dyn_counts_scratch[re.mesh_slot];
                }
            }
            uint32_t cur_off = 0u;
            for (size_t m = 0u; m < dyn_n_meshes; ++m) {
                sc.merged_dyn_offsets_scratch[m] = cur_off;
                uint32_t c = sc.merged_dyn_counts_scratch[m];
                if (cur_off + c > dyn_cap) {
                    c = (cur_off < dyn_cap) ? static_cast<uint32_t>(dyn_cap - cur_off) : 0u;
                    sc.merged_dyn_counts_scratch[m] = c;
                }
                cur_off += c;
            }
            const size_t merged_total = static_cast<size_t>(cur_off);
            sc.merged_dyn_instances_scratch.resize(merged_total);
            sc.merged_dyn_eids_scratch.assign(merged_total, 0ull);
            // Copy transient instances per mesh slot first, then append retained entities into each slot's cursor
            std::vector<uint32_t> write_cur = sc.merged_dyn_offsets_scratch;
            const bool have_raw_eids = (sc.pending_entity_ids.size() == instance_count);
            for (size_t m = 0u; m < raw_dyn_meshes && m < dyn_n_meshes; ++m) {
                const uint32_t cnt = mesh_counts[m];
                if (cnt == 0u || !instances) continue;
                const uint32_t src_off = mesh_offsets[m];
                const uint32_t dst_off = write_cur[m];
                const uint32_t lim = sc.merged_dyn_offsets_scratch[m] + sc.merged_dyn_counts_scratch[m];
                const uint32_t copy_n = (dst_off < lim && src_off < instance_count)
                    ? std::min<uint32_t>({ cnt, lim - dst_off, static_cast<uint32_t>(instance_count - src_off) })
                    : 0u;
                if (copy_n > 0u) {
                    std::memcpy(sc.merged_dyn_instances_scratch.data() + dst_off, instances + src_off, copy_n * sizeof(TrRhiInstance));
                    if (have_raw_eids) {
                        std::memcpy(sc.merged_dyn_eids_scratch.data() + dst_off, sc.pending_entity_ids.data() + src_off, copy_n * sizeof(uint64_t));
                    }
                    write_cur[m] += copy_n;
                }
            }
            for (const auto &re : sc.retained_entities) {
                if ((re.flags & 1u) == 0u || re.mesh_slot >= dyn_n_meshes) continue;
                const uint32_t lim = sc.merged_dyn_offsets_scratch[re.mesh_slot] + sc.merged_dyn_counts_scratch[re.mesh_slot];
                if (write_cur[re.mesh_slot] < lim) {
                    const uint32_t idx = write_cur[re.mesh_slot]++;
                    sc.merged_dyn_instances_scratch[idx] = re.inst;
                    sc.merged_dyn_eids_scratch[idx] = re.entity_id;
                }
            }
            dyn_inst_ptr = sc.merged_dyn_instances_scratch.data();
            n_dyn = merged_total;
            dyn_offsets_ptr = sc.merged_dyn_offsets_scratch.data();
            dyn_counts_ptr = sc.merged_dyn_counts_scratch.data();
            dyn_eids_ptr = sc.merged_dyn_eids_scratch.data();
        }
    }

    const size_t n_inst = n_static + n_dyn;
    const size_t n_lights = std::min<size_t>(light_count, TR_RHI_MAX_LIGHTS);
    const size_t n_meshes = std::max(dyn_n_meshes, static_n_meshes);

    // Merge retained static mesh ranges [0..n_static) with per-frame dynamic ranges [n_static..n_inst)
    const uint32_t *eff_offsets = dyn_offsets_ptr;
    const uint32_t *eff_counts = dyn_counts_ptr;
    if (n_static > 0u) {
        if (sc.merged_mesh_offsets_scratch.size() < n_meshes) sc.merged_mesh_offsets_scratch.resize(n_meshes, 0u);
        if (sc.merged_mesh_counts_scratch.size() < n_meshes)  sc.merged_mesh_counts_scratch.resize(n_meshes, 0u);
        for (size_t m = 0u; m < n_meshes; ++m) {
            const uint32_t scnt = (m < static_n_meshes) ? sc.static_mesh_counts[m] : 0u;
            if (scnt > 0u) {
                sc.merged_mesh_offsets_scratch[m] = sc.static_mesh_offsets[m];
                sc.merged_mesh_counts_scratch[m]  = scnt;
            } else if (m < dyn_n_meshes && dyn_counts_ptr[m] > 0u) {
                sc.merged_mesh_offsets_scratch[m] = static_cast<uint32_t>(n_static) + dyn_offsets_ptr[m];
                sc.merged_mesh_counts_scratch[m]  = dyn_counts_ptr[m];
            } else {
                sc.merged_mesh_offsets_scratch[m] = 0u;
                sc.merged_mesh_counts_scratch[m]  = 0u;
            }
        }
        eff_offsets = sc.merged_mesh_offsets_scratch.data();
        eff_counts  = sc.merged_mesh_counts_scratch.data();
    }

    // Phase 3: Build ABI v2 SceneParamsV2 with Halton(2,3) jitter, prev_view_proj, HDR nits & debug mode
    const uint32_t selected_upscaler = select_active_upscaler(ctx, sc.temporal_cfg.upscaler_mode);
    const bool use_temporal = (selected_upscaler != TR_RHI_UPSCALER_OFF);
    const bool reset_history = sc.temporal_reset_pending || (sc.temporal_cfg.reset_history != 0u) || !sc.has_prev_frame;

    GpuSceneParamsV2 sp = {};
    sp.base = *params;
    sp.base.total_instances = static_cast<uint32_t>(n_inst);
    sp.base.light_count = static_cast<uint32_t>(n_lights);
    std::memcpy(sp.unjittered_vp, params->view_proj, 16u * sizeof(float));

    float jx = 0.0f, jy = 0.0f;
    if (use_temporal) {
        compute_halton_jitter(sc.frame_index, sc.render_w, sc.display_w, jx, jy);
        const float dx_ndc = -2.0f * jx / static_cast<float>(std::max(sc.render_w, 1u));
        const float dy_ndc = +2.0f * jy / static_cast<float>(std::max(sc.render_h, 1u));
        for (int c = 0; c < 4; ++c) {
            sp.base.view_proj[c * 4 + 0] += dx_ndc * sp.base.view_proj[c * 4 + 3];
            sp.base.view_proj[c * 4 + 1] += dy_ndc * sp.base.view_proj[c * 4 + 3];
        }
        float inv_j[16] = {};
        if (invert_mat4_col(sp.base.view_proj, inv_j)) {
            std::memcpy(sp.base.inv_view_proj, inv_j, 16u * sizeof(float));
        }
    }

    if (reset_history) {
        std::memcpy(sp.prev_unjittered_vp, sp.unjittered_vp, 16u * sizeof(float));
        sp.prev_cam_pos[0] = sp.base.cam_pos[0];
        sp.prev_cam_pos[1] = sp.base.cam_pos[1];
        sp.prev_cam_pos[2] = sp.base.cam_pos[2];
        sp.prev_cam_pos[3] = sp.base.time_sec;
    } else {
        std::memcpy(sp.prev_unjittered_vp, sc.prev_unjittered_vp, 16u * sizeof(float));
        sp.prev_cam_pos[0] = sc.prev_cam_pos[0];
        sp.prev_cam_pos[1] = sc.prev_cam_pos[1];
        sp.prev_cam_pos[2] = sc.prev_cam_pos[2];
        sp.prev_cam_pos[3] = sc.prev_time_sec;
    }

    sp.jitter_params[0] = jx;
    sp.jitter_params[1] = jy;
    sp.jitter_params[2] = reset_history ? jx : sc.prev_jitter[0];
    sp.jitter_params[3] = reset_history ? jy : sc.prev_jitter[1];
    sp.viewport_params[0] = static_cast<float>(sc.render_w);
    sp.viewport_params[1] = static_cast<float>(sc.render_h);
    sp.viewport_params[2] = static_cast<float>(sc.display_w);
    sp.viewport_params[3] = static_cast<float>(sc.display_h);
    sp.camera_params[0] = (sc.temporal_cfg.camera_near > 0.001f) ? sc.temporal_cfg.camera_near : 0.25f;
    sp.camera_params[1] = (sc.temporal_cfg.camera_far > sp.camera_params[0] + 1.0f) ? sc.temporal_cfg.camera_far : 360.0f;
    {
        // Auto-extract exact camera near/far from inv_view_proj so depth, clusters & froxels stay exact for any projection!
        const float *im = sp.base.inv_view_proj;
        float wn = im[15];
        float wf = im[11] + im[15];
        if (std::fabs(wn) > 1e-6f && std::fabs(wf) > 1e-6f) {
            float pnx = im[12] / wn - sp.base.cam_pos[0];
            float pny = im[13] / wn - sp.base.cam_pos[1];
            float pnz = im[14] / wn - sp.base.cam_pos[2];
            float pfx = (im[8]  + im[12]) / wf - sp.base.cam_pos[0];
            float pfy = (im[9]  + im[13]) / wf - sp.base.cam_pos[1];
            float pfz = (im[10] + im[14]) / wf - sp.base.cam_pos[2];
            float dn = std::sqrt(pnx * pnx + pny * pny + pnz * pnz);
            float df = std::sqrt(pfx * pfx + pfy * pfy + pfz * pfz);
            if (dn > 0.01f && df > dn + 1.0f && df < 500000.0f) {
                sp.camera_params[0] = dn;
                sp.camera_params[1] = df;
            }
        }
    }
    sp.camera_params[2] = (sc.temporal_cfg.camera_fov_y > 0.05f) ? sc.temporal_cfg.camera_fov_y : 0.86f;
    sp.camera_params[3] = (sc.temporal_cfg.frame_delta_ms > 0.1f) ? sc.temporal_cfg.frame_delta_ms : 16.67f;
    sp.hdr_params[0] = (sc.temporal_cfg.hdr_peak_nits > 100.0f) ? sc.temporal_cfg.hdr_peak_nits : 1000.0f;
    sp.hdr_params[1] = (sc.temporal_cfg.hdr_paper_white > 40.0f) ? sc.temporal_cfg.hdr_paper_white : 250.0f;
    sp.hdr_params[2] = std::clamp(sc.temporal_cfg.sharpness, 0.0f, 1.0f);
    sp.hdr_params[3] = (sc.temporal_cfg.exposure_bias > 0.001f) ? sc.temporal_cfg.exposure_bias : 1.0f;
    sp.temporal_meta[0] = use_temporal ? selected_upscaler : 0u;
    sp.temporal_meta[1] = sc.temporal_cfg.debug_view;
    sp.temporal_meta[2] = static_cast<uint32_t>(sc.frame_index & 0xFFFFFFFFu);
    sp.temporal_meta[3] = reset_history ? 1u : 0u;
    sp.weather = sc.weather_cfg;
    const bool use_foliage_stamps = (sc.nextgen_cfg.foliage_stamps_enabled != 0u) &&
                                    ((sp.base.feature_flags & TR_RHI_FEAT_ATMO_SKY) != 0u) &&
                                    (sc.pso_foliage_stamps != nullptr);
    sp.foliage_stamp_bounds[0] = sc.foliage_world_min_x;
    sp.foliage_stamp_bounds[1] = sc.foliage_world_min_z;
    sp.foliage_stamp_bounds[2] = 1.0f / std::max(sc.foliage_world_span, 1.0f);
    sp.foliage_stamp_bounds[3] = use_foliage_stamps ? 1.0f : 0.0f;

    // Phase 6: Cluster LOD, HDR Shadow Calibration, 3D Volumetric Clouds + Cloud Shadows & Planetary Rings
    const bool use_cluster_lod = (sc.phase6_cfg.cluster_lod_enabled != 0u) && ((sp.base.feature_flags & TR_RHI_FEAT_CLUSTER_LOD) != 0u);
    const bool use_vol_clouds  = (sc.phase6_cfg.vol_clouds_enabled != 0u) && ((sp.base.feature_flags & TR_RHI_FEAT_VOL_CLOUDS) != 0u) && (sc.p6_clouds != nullptr);
    const bool use_pathtrace   = (sc.phase6_cfg.pathtrace_enabled != 0u) && ((sp.base.feature_flags & TR_RHI_FEAT_PATHTRACE) != 0u) && (sc.p5_rt != nullptr);
    const float auto_cov = (sc.weather_cfg.enabled != 0u)
        ? std::max(sc.weather_cfg.wx_horizon[3], sp.base.atmo_mie_clouds[2])
        : sp.base.atmo_mie_clouds[2];
    const float eff_cov = (sc.phase6_cfg.cloud_coverage >= 0.0f)
        ? std::clamp(sc.phase6_cfg.cloud_coverage, 0.0f, 1.0f)
        : std::clamp(auto_cov, 0.0f, 1.0f);
    const float eff_ring = (sc.phase6_cfg.ring_intensity >= 0.0f)
        ? std::clamp(sc.phase6_cfg.ring_intensity, 0.0f, 1.5f)
        : ((sc.weather_cfg.enabled != 0u) ? std::clamp(sc.weather_cfg.wx_sky_flow[3], 0.0f, 1.5f) : 0.0f);
    const bool use_cloud_shadow = use_vol_clouds && (sc.phase6_cfg.cloud_shadow_enabled != 0u) &&
                                  ((sp.base.feature_flags & TR_RHI_FEAT_ATMO_SKY) != 0u) && (eff_cov > 0.02f);

    sp.phase6_lod_hdr[0] = use_cluster_lod ? std::clamp(sc.phase6_cfg.cluster_lod_error_px, 0.1f, 32.0f) : 0.0f;
    sp.phase6_lod_hdr[1] = std::clamp(sc.phase6_cfg.hdr_shadow_lift, -1.0f, 1.0f);
    sp.phase6_lod_hdr[2] = (sc.phase6_cfg.tonemap_mode == TR_RHI_TONEMAP_ACES2) ? 1.0f : 0.0f;
    sp.phase6_lod_hdr[3] = use_cloud_shadow ? 900.0f : 0.0f;
    sp.phase6_clouds[0]  = use_vol_clouds ? eff_cov : 0.0f;
    sp.phase6_clouds[1]  = (sc.phase6_cfg.cloud_base_alt > 20.0f) ? sc.phase6_cfg.cloud_base_alt : 180.0f;
    sp.phase6_clouds[2]  = (sc.phase6_cfg.cloud_top_alt > sp.phase6_clouds[1] + 20.0f) ? sc.phase6_cfg.cloud_top_alt : (sp.phase6_clouds[1] + 160.0f);
    sp.phase6_clouds[3]  = (sc.phase6_cfg.cloud_density > 0.05f) ? std::clamp(sc.phase6_cfg.cloud_density, 0.1f, 2.5f) : 1.0f;
    sp.phase6_rings[0]   = use_vol_clouds ? eff_ring : 0.0f;
    sp.phase6_rings[1]   = std::clamp(sc.phase6_cfg.ring_tilt_rad, -1.2f, 1.2f);
    sp.phase6_rings[2]   = std::clamp(sc.phase6_cfg.cloud_shadow_strength, 0.0f, 1.0f);
    sp.phase6_rings[3]   = use_pathtrace ? 1.0f : 0.0f;

    // Phase 7: 1024x1024 GPU Crater Displacement Map & 1,024-Slot Deferred Battle-Scar Decal Ring
    const bool use_crater_map = (sc.phase7_cfg.crater_map_enabled != 0u) && sc.crater_map_configured &&
                                ((sp.base.feature_flags & TR_RHI_FEAT_ATMO_SKY) != 0u) && (sc.pso_crater_stamp != nullptr);
    const bool use_battle_scars = (sc.phase7_cfg.battle_scars_enabled != 0u) && (sc.battle_scar_buf != nullptr);
    sp.crater_map_bounds[0] = sc.crater_world_min_x;
    sp.crater_map_bounds[1] = sc.crater_world_min_z;
    sp.crater_map_bounds[2] = 1.0f / std::max(sc.crater_world_span, 1.0f);
    sp.crater_map_bounds[3] = use_crater_map ? std::clamp(sc.phase7_cfg.crater_depth_scale, 0.0f, 2.5f) : 0.0f;
    sp.phase7_scars[0]      = use_battle_scars ? static_cast<float>(sc.battle_scars_ring.size()) : 0.0f;
    sp.phase7_scars[1]      = std::clamp(sc.phase7_cfg.scar_heat_scale, 0.0f, 3.0f);
    sp.phase7_scars[2]      = static_cast<float>(TR_RHI_CRATER_MAP_RES);
    sp.phase7_scars[3]      = (sc.phase7_cfg.hull_fracture_enabled != 0u) ? 1.0f : 0.0f;

    TrRhiSceneParams &p_copy = sp.base;

    const bool use_shadows     = (p_copy.feature_flags & TR_RHI_FEAT_SHADOWS)       != 0u;
    const bool use_bloom       = (p_copy.feature_flags & TR_RHI_FEAT_BLOOM)         != 0u;
    const bool use_gpu_cull    = (p_copy.feature_flags & TR_RHI_FEAT_GPU_CULL)      != 0u;
    const bool use_gtao        = (p_copy.feature_flags & TR_RHI_FEAT_GTAO)          != 0u;
    const bool use_hiz         = (p_copy.feature_flags & TR_RHI_FEAT_HIZ_OCCLUSION) != 0u && use_gpu_cull;
    const bool use_meshlets    = (p_copy.feature_flags & TR_RHI_FEAT_MESHLETS)      != 0u && sc.mesh_shader_ready;
    const bool use_vsm         = use_shadows && sc.p4 && (((p_copy.feature_flags & TR_RHI_FEAT_VSM) != 0u) || (sc.lighting_cfg.enable_vsm != 0u));
    const bool use_clustered   = sc.p4 && (((p_copy.feature_flags & TR_RHI_FEAT_CLUSTERED_LIGHTS) != 0u) || (sc.lighting_cfg.enable_clustered != 0u));
    const bool use_gi          = sc.p4 && (((p_copy.feature_flags & TR_RHI_FEAT_GI) != 0u) || (sc.lighting_cfg.enable_gi != 0u));
    const bool use_volumetrics = sc.p4 && (((p_copy.feature_flags & TR_RHI_FEAT_VOLUMETRICS) != 0u) || (sc.lighting_cfg.enable_volumetrics != 0u));
    const bool use_rt_refl     = sc.p5_rt && (((p_copy.feature_flags & TR_RHI_FEAT_RT_REFLECTIONS) != 0u) || (sc.rt_cfg.enable_rt_reflections != 0u));
    const bool use_rt_shadows  = use_shadows && sc.p5_rt && (((p_copy.feature_flags & TR_RHI_FEAT_RT_SHADOWS) != 0u) || (sc.rt_cfg.enable_rt_shadows != 0u));
    const bool use_rt_gi       = sc.p5_rt && (((p_copy.feature_flags & TR_RHI_FEAT_RT_GI) != 0u) || (sc.rt_cfg.enable_rt_gi != 0u));
    if (use_vsm)         p_copy.feature_flags |= TR_RHI_FEAT_VSM;
    if (use_clustered)   p_copy.feature_flags |= TR_RHI_FEAT_CLUSTERED_LIGHTS;
    if (use_gi)          p_copy.feature_flags |= TR_RHI_FEAT_GI;
    if (use_volumetrics) p_copy.feature_flags |= TR_RHI_FEAT_VOLUMETRICS;
    if (use_rt_refl)     p_copy.feature_flags |= TR_RHI_FEAT_RT_REFLECTIONS;
    if (use_rt_shadows)  p_copy.feature_flags |= TR_RHI_FEAT_RT_SHADOWS;
    if (use_rt_gi)       p_copy.feature_flags |= TR_RHI_FEAT_RT_GI;
    const bool any_phase4      = use_vsm || use_clustered || use_gi || use_volumetrics || (sc.temporal_cfg.debug_view >= TR_RHI_DEBUG_VSM_PAGES && sc.temporal_cfg.debug_view <= TR_RHI_DEBUG_VOLUMETRICS);
    const bool any_phase5_rt   = use_rt_refl || use_rt_shadows || use_rt_gi;
    const bool use_auto_exp    = ((p_copy.feature_flags & TR_RHI_FEAT_AUTO_EXPOSURE) != 0u) && sc.pso_luma_hist && sc.pso_luma_adapt;
    const bool use_cinema_dof  = ((p_copy.feature_flags & TR_RHI_FEAT_CINEMA_DOF) != 0u);
    const bool use_gpu_vfx     = (sc.phase5_cfg.gpu_vfx_enabled != 0u) && (sc.gpu_vfx != nullptr);
    const bool use_vbuffer     = (sc.phase5_cfg.vbuffer_enabled != 0u) && use_meshlets && sc.mesh_shader_ready &&
                                 sc.pso_vbuf_shade && sc.bs_vbuf_shade && sc.vbuf_fb &&
                                 sc.pso_vbuf_rigid && sc.pso_vbuf_pbr_ext && sc.pso_vbuf_pbr_ext_alpha &&
                                 sc.bs_meshlet_geom && (n_inst > 0u) && (sc.p4 != nullptr);
    const bool need_lin_depth  = use_temporal || use_volumetrics || use_vol_clouds || any_phase5_rt || use_cinema_dof || use_gpu_vfx || ((p_copy.feature_flags & TR_RHI_FEAT_GALAXY_SKY) != 0u) || (sc.temporal_cfg.debug_view != TR_RHI_DEBUG_NONE);

    if (!use_hiz) {
        sc.hiz_prev_valid = false;
    }

    // Phase 5.1: Cache-friendly FlatEntityHistory prev-model table ONLY for dynamic instances (zero node allocations!)
    if (n_dyn > 0u && dyn_inst_ptr && upload_static_data) {
        if (reset_history) {
            sc.entity_history.clear();
        }
        for (size_t i = 0u; i < n_dyn; ++i) {
            uint64_t uid = 0u;
            if (dyn_eids_ptr && dyn_eids_ptr[i] != 0u) {
                uid = dyn_eids_ptr[i];
            } else {
                uint32_t mid_k = static_cast<uint32_t>(std::max(dyn_inst_ptr[i].mat_meta[2], 0.0f) + 0.5f);
                uid = (uint64_t(1u) << 62) | (static_cast<uint64_t>(mid_k) << 32) | static_cast<uint64_t>(i);
            }
            float *dst_prev = sc.prev_models_scratch.data() + i * 16u;
            PrevModelEntry *existing = (!reset_history) ? sc.entity_history.find(uid) : nullptr;
            if (existing) {
                std::memcpy(dst_prev, existing->model, 16u * sizeof(float));
                std::memcpy(existing->model, dyn_inst_ptr[i].model, 16u * sizeof(float));
                existing->last_frame = sc.frame_index;
            } else {
                std::memcpy(dst_prev, dyn_inst_ptr[i].model, 16u * sizeof(float));
                PrevModelEntry &e = sc.entity_history.upsert(uid);
                std::memcpy(e.model, dyn_inst_ptr[i].model, 16u * sizeof(float));
                e.last_frame = sc.frame_index;
            }
        }
        if ((sc.frame_index & 63u) == 63u && sc.entity_history.count > n_dyn * 2u + 256u && sc.frame_index > 8u) {
            sc.entity_history.prune_older_than(sc.frame_index - 8u);
        }
        sc.pending_entity_ids.clear();
    } else if (upload_static_data) {
        sc.pending_entity_ids.clear();
    }

    // Phase 5.1: Parallel CPU prep overlap — persistent worker computes VSM clipmaps/moving spheres/GI origins
    // concurrently while main thread populates DrawMeta, CullMeshMeta, IndirectArgs & bindless LRU timestamps!
    GpuLightingParams lp = {};
    const bool use_parallel_prep = (sc.phase5_cfg.parallel_encode != 0u) && any_phase4 && (sc.p4 != nullptr) && (n_meshes >= 16u);
    if (use_parallel_prep) {
        sc.phase5_worker.run_async([&]() {
            prepare_phase4_frame_params(ctx, sp, dyn_inst_ptr, n_dyn, reset_history, lp);
        });
    } else if (any_phase4 && sc.p4) {
        prepare_phase4_frame_params(ctx, sp, dyn_inst_ptr, n_dyn, reset_history, lp);
    }

    // Prepare CPU-side per-mesh DrawMeta + CullMeshMeta + IndirectArgs tables (zero per-frame heap allocations)
    const size_t upload_slots = std::max<size_t>(n_meshes, 1u);
    std::memset(sc.draw_meta_scratch.data(), 0, upload_slots * sizeof(GpuDrawMeta));
    std::memset(sc.cull_meta_scratch.data(), 0, upload_slots * sizeof(GpuCullMeshMeta));
    if (use_gpu_cull) {
        std::memset(sc.indirect_scratch.data(), 0, upload_slots * sizeof(GpuDrawIndexedIndirectArgs));
        std::memset(sc.meshlet_indirect_scratch.data(), 0, upload_slots * sizeof(GpuDispatchMeshIndirectArgs));
    }
    for (size_t m = 0u; m < n_meshes; ++m) {
        const auto &ms = sc.meshes[m];
        const auto &mm = ms.mat;
        auto &dm = sc.draw_meta_scratch[m];
        dm.mesh_offset = eff_offsets[m];
        dm.mesh_id = static_cast<uint32_t>(m);
        dm.skin_base = (ms.mesh_kind == 1u) ? (ms.skin_slot * TR_RHI_MAX_BONES) : 0u;
        dm.pbr_flags = mm.pbr_flags;
        dm.pbr_albedo_slot = mm.pbr_albedo_slot;
        dm.pbr_normal_slot = mm.pbr_normal_slot;
        dm.pbr_orm_slot = mm.pbr_orm_slot;
        dm.pbr_wear_slot = mm.pbr_wear_slot;
        dm.uv_scale = (mm.uv_scale > 0.0f) ? mm.uv_scale : 1.0f;
        dm.metallic_override = mm.metallic_override;
        dm.roughness_override = mm.roughness_override;
        std::memcpy(dm.base_color, mm.base_color, 4u * sizeof(float));
        std::memcpy(dm.emissive_rgb, mm.emissive_rgb, 4u * sizeof(float));

        auto &cm = sc.cull_meta_scratch[m];
        cm.mesh_offset = eff_offsets[m];
        cm.bound_radius = (ms.bound_radius > 0.0f) ? ms.bound_radius : 4.5f;
        cm.base_vertex = ms.base_vertex;
        cm.first_index = ms.first_index;
        cm.index_count = ms.index_count;
        cm.first_meshlet = ms.first_meshlet;
        cm.meshlet_count = ms.meshlet_count;
        cm.mesh_kind = ms.mesh_kind;

        if (use_gpu_cull) {
            sc.indirect_scratch[m].index_count = ms.index_count;
            sc.indirect_scratch[m].instance_count = 0u;
            sc.indirect_scratch[m].first_index = ms.first_index;
            sc.indirect_scratch[m].base_vertex = static_cast<int32_t>(ms.base_vertex);
            sc.indirect_scratch[m].first_instance = 0u;

            sc.meshlet_indirect_scratch[m].groups_x = 0u;
            sc.meshlet_indirect_scratch[m].groups_y = (ms.meshlet_count > 0u) ? ((ms.meshlet_count + 31u) / 32u) : 1u;
            sc.meshlet_indirect_scratch[m].groups_z = 1u;
        }
        if (eff_counts[m] > 0u && ms.loaded) {
            touch_bindless_slots_for_mesh(sc, mm, sc.frame_index);
        }
    }
    if (use_parallel_prep) {
        sc.phase5_worker.wait();
    }

    // Phase 2.2 + 11.4: Pooled multi-frame command lists + DX12 Async Compute (Volumetrics + 3D Clouds + GTAO)
    sc.frame_ring_idx = (sc.frame_ring_idx + 1u) % SceneState::kFramesInFlight;
    const bool use_vrs = (ctx.vrs_tier >= 2u) && (sc.phase11_cfg.vrs_mode != 0u) &&
                         (sc.pso_vrs_rate != nullptr) && (sc.bs_vrs_rate != nullptr) &&
                         (sc.hdr_fb_vrs != nullptr) && !use_pathtrace;
    const bool use_async_gtao = sc.async_compute_ready && use_gtao && use_hiz && (n_inst > 0u) &&
                                (sc.phase11_cfg.async_gtao_enabled != 0u) && (sc.bs_gtao_async != nullptr) &&
                                !use_pathtrace && !copy_to_staging &&
                                sc.frame_cmd_s1 && sc.frame_cmd_s2 && sc.frame_cmd_s3 && sc.async_compute_cmd;
    const bool use_async_vol = sc.async_compute_ready && !use_pathtrace && !copy_to_staging &&
                               sc.frame_cmd_s1 && sc.frame_cmd_s2 && sc.frame_cmd_s3 && sc.async_compute_cmd &&
                               ((sc.p4 && (use_volumetrics || use_vol_clouds)) || use_async_gtao);
    uint32_t mdi_vbuf_calls = 0u;
    uint32_t mdi_meshlet_calls = 0u;
    uint32_t mdi_meshes_batched = 0u;
    wait_pending_copy_on_graphics(ctx);
    nvrhi::ICommandList *cmd = sc.frame_cmd_s1 ? sc.frame_cmd_s1.Get() : ctx.cmd_list.Get();
    cmd->open();
    if (sc.lod_stats_buf) {
        cmd->clearBufferUInt(sc.lod_stats_buf, 0u);
    }
    if (tslot && tslot->queries[kPassTimerTotal]) {
        tslot->active[kPassTimerTotal] = true;
        cmd->beginTimerQuery(tslot->queries[kPassTimerTotal]);
    }

    // Upload per-frame uniforms & metadata tables
    cmd->writeBuffer(sc.scene_cb, &sp, sizeof(sp));
    cmd->writeBuffer(sc.draw_meta_buf, sc.draw_meta_scratch.data(), upload_slots * sizeof(GpuDrawMeta));
    cmd->writeBuffer(sc.cull_mesh_meta_buf, sc.cull_meta_scratch.data(), upload_slots * sizeof(GpuCullMeshMeta));

    const uint32_t bloom_src_w = use_temporal ? sc.display_w : sc.render_w;
    const uint32_t bloom_src_h = use_temporal ? sc.display_h : sc.render_h;
    GpuBloomParams bp0 = {};
    bp0.inv_src_w = 1.0f / static_cast<float>(bloom_src_w);
    bp0.inv_src_h = 1.0f / static_cast<float>(bloom_src_h);
    bp0.threshold = (p_copy.post_params[3] > 0.0f) ? p_copy.post_params[3] : 1.15f;
    bp0.knee = 0.45f;
    bp0.dst_w = sc.bloom_w[0];
    bp0.dst_h = sc.bloom_h[0];
    bp0.mode = 0u;
    cmd->writeBuffer(sc.bloom_cbs[0], &bp0, sizeof(bp0));

    // G6: Update bloom step 5 (1/8 -> 1/4 Karis upsample) with dynamic horizontal anamorphic streak gain
    {
        const bool is_space_sky = (p_copy.feature_flags & TR_RHI_FEAT_SPACE_SKY) != 0u;
        const float sg = is_space_sky ? std::clamp(p_copy.atmo_ground_tint[3], 0.0f, 1.5f) : 0.0f;
        GpuBloomParams bp5 = {};
        bp5.inv_src_w = 1.0f / static_cast<float>(std::max(sc.bloom_w[2], 1u));
        bp5.inv_src_h = 1.0f / static_cast<float>(std::max(sc.bloom_h[2], 1u));
        bp5.threshold = 0.0f;
        bp5.knee = 0.0f;
        bp5.dst_w = sc.bloom_w[1];
        bp5.dst_h = sc.bloom_h[1];
        bp5.mode = 2u;
        bp5.pad = static_cast<uint32_t>(sg * 100.0f + 0.5f);
        cmd->writeBuffer(sc.bloom_cbs[5], &bp5, sizeof(bp5));
    }

    if (need_lin_depth) {
        GpuUpscaleParams up = {};
        up.render_w   = sc.render_w;
        up.render_h   = sc.render_h;
        up.display_w  = sc.display_w;
        up.display_h  = sc.display_h;
        up.jitter_x   = jx;
        up.jitter_y   = jy;
        up.sharpness  = sp.hdr_params[2];
        up.reset_flag = reset_history ? 1u : 0u;
        cmd->writeBuffer(sc.upscale_cb, &up, sizeof(up));
    }

    // Bind newly completed DirectStorage / async streamed textures into bindless heap with zero stalls!
    if (sc.stream_q) {
        poll_stream_queue_on_cmd(ctx, cmd);
    }

    if (upload_static_data) {
        if (sc.static_gpu_dirty && n_static > 0u) {
            cmd->writeBuffer(sc.instance_buf, sc.static_instances_cpu.data(), n_static * sizeof(TrRhiInstance), 0u);
            std::vector<float> static_prev(n_static * 16u);
            for (size_t i = 0u; i < n_static; ++i) {
                std::memcpy(static_prev.data() + i * 16u, sc.static_instances_cpu[i].model, 16u * sizeof(float));
            }
            cmd->writeBuffer(sc.prev_instance_buf, static_prev.data(), static_prev.size() * sizeof(float), 0u);
            sc.static_gpu_dirty = false;
        }
        if (n_dyn > 0u && dyn_inst_ptr) {
            cmd->writeBuffer(sc.instance_buf, dyn_inst_ptr, n_dyn * sizeof(TrRhiInstance), n_static * sizeof(TrRhiInstance));
            cmd->writeBuffer(sc.prev_instance_buf, sc.prev_models_scratch.data(), n_dyn * 16u * sizeof(float), n_static * 16u * sizeof(float));
        }
        if (n_lights > 0u && lights) {
            cmd->writeBuffer(sc.lights_buf, lights, n_lights * sizeof(TrRhiPointLight));
        }
        auto upload_dirty_skin_ranges = [&](nvrhi::IBuffer *dst_buf, const std::vector<float> &src_vec, uint64_t (&dirty_words)[(TR_RHI_MAX_SKIN_SLOTS + 63u) / 64u]) {
            constexpr size_t kSkinWords = (TR_RHI_MAX_SKIN_SLOTS + 63u) / 64u;
            uint32_t run_start = UINT32_MAX;
            uint32_t run_end = 0u;
            auto flush_run = [&]() {
                if (run_start == UINT32_MAX) return;
                const size_t byte_off = static_cast<size_t>(run_start) * TR_RHI_MAX_BONES * 64u;
                const size_t float_off = static_cast<size_t>(run_start) * TR_RHI_MAX_BONES * 16u;
                size_t copy_bytes = 0u;
                if (run_start == run_end) {
                    const uint32_t nb = sc.skin_slot_bone_count[run_start] > 0u ? sc.skin_slot_bone_count[run_start] : TR_RHI_MAX_BONES;
                    copy_bytes = static_cast<size_t>(nb) * 64u;
                } else {
                    const uint32_t tail_nb = sc.skin_slot_bone_count[run_end] > 0u ? sc.skin_slot_bone_count[run_end] : TR_RHI_MAX_BONES;
                    copy_bytes = static_cast<size_t>(run_end - run_start) * TR_RHI_MAX_BONES * 64u + static_cast<size_t>(tail_nb) * 64u;
                }
                cmd->writeBuffer(dst_buf, src_vec.data() + float_off, copy_bytes, byte_off);
                run_start = UINT32_MAX;
            };
            for (size_t w = 0u; w < kSkinWords; ++w) {
                uint64_t mask = dirty_words[w];
                dirty_words[w] = 0ull;
                while (mask != 0ull) {
                    unsigned long bit = 0u;
                    _BitScanForward64(&bit, mask);
                    mask &= (mask - 1ull);
                    const uint32_t s = static_cast<uint32_t>(w * 64u + bit);
                    if (run_start == UINT32_MAX) {
                        run_start = run_end = s;
                    } else if (s == run_end + 1u) {
                        run_end = s;
                    } else {
                        flush_run();
                        run_start = run_end = s;
                    }
                }
            }
            flush_run();
        };
        if (sc.any_skin_active && !sc.skin_mats_prev.empty()) {
            upload_dirty_skin_ranges(sc.prev_skin_mats_buf, sc.skin_mats_prev, sc.skin_slot_dirty_prev);
        }
        if (sc.skin_mats_dirty && !sc.skin_mats_curr.empty()) {
            upload_dirty_skin_ranges(sc.skin_mats_buf, sc.skin_mats_curr, sc.skin_slot_dirty_curr);
            sc.skin_mats_dirty = false;
        }
        // Phase 12.2: Evaluate GPU-skinned matrix palettes directly into skin_mats_buf & prev_skin_mats_buf
        // BEFORE VSM shadows, Z-prepass, Opaque PBR, and DXR RT skinning read them!
        encode_gpu_skin_pose_pass(ctx, cmd);
    }
    if (sc.staged_vfx_dirty && sc.vfx_count > 0u) {
        cmd->writeBuffer(sc.vfx_buf, sc.staged_vfx.data(), static_cast<size_t>(sc.vfx_count) * sizeof(TrRhiVfxInstance));
        sc.staged_vfx_dirty = false;
    }
    if (sc.staged_alpha_dirty) {
        const size_t total_a = static_cast<size_t>(sc.alpha_blend_verts) + static_cast<size_t>(sc.alpha_add_verts);
        const TrRhiAlphaVertex *alpha_src = sc.staged_alpha_ref ? sc.staged_alpha_ref : (sc.staged_alpha.empty() ? nullptr : sc.staged_alpha.data());
        if (total_a > 0u && alpha_src) {
            cmd->writeBuffer(sc.alpha_verts_buf, alpha_src, total_a * sizeof(TrRhiAlphaVertex));
        }
        sc.staged_alpha_ref = nullptr;
        sc.staged_alpha_dirty = false;
    }
    if (sc.staged_static_alpha_dirty) {
        const size_t total_sa = static_cast<size_t>(sc.static_alpha_blend_verts) + static_cast<size_t>(sc.static_alpha_add_verts);
        if (total_sa > 0u && sc.staged_static_alpha.size() >= total_sa && sc.static_alpha_verts_buf) {
            cmd->writeBuffer(sc.static_alpha_verts_buf, sc.staged_static_alpha.data(), total_sa * sizeof(TrRhiAlphaVertex));
        }
        sc.staged_static_alpha.clear();
        sc.staged_static_alpha.shrink_to_fit();
        sc.staged_static_alpha_dirty = false;
    }
    if (sc.staged_lines_dirty && sc.line_verts >= 2u) {
        cmd->writeBuffer(sc.line_verts_buf, sc.staged_lines.data(), static_cast<size_t>(sc.line_verts) * sizeof(TrRhiLineVertex));
        sc.staged_lines_dirty = false;
    }
    if (sc.staged_overlay_dirty && sc.overlay_verts >= 3u) {
        const TrRhiOverlayVertex *ov_src = sc.staged_overlay_ref ? sc.staged_overlay_ref : (sc.staged_overlay.empty() ? nullptr : sc.staged_overlay.data());
        if (ov_src) {
            cmd->writeBuffer(sc.overlay_verts_buf, ov_src, static_cast<size_t>(sc.overlay_verts) * sizeof(TrRhiOverlayVertex));
        }
        sc.staged_overlay_ref = nullptr;
        sc.staged_overlay_dirty = false;
    }
    if (sc.staged_ui_prims_dirty && sc.ui_prim_count > 0u && !sc.staged_ui_prims.empty() && sc.ui_prims_buf) {
        cmd->writeBuffer(sc.ui_prims_buf, sc.staged_ui_prims.data(), static_cast<size_t>(sc.ui_prim_count) * sizeof(TrRhiUiPrim));
        sc.staged_ui_prims_dirty = false;
    }

    const bool run_hiz_pass2 = use_hiz && sc.hiz_prev_valid && n_inst > 0u;

    if (use_gpu_cull) {
        GpuCullUniforms cu1 = {};
        if (frustum_planes && frustum_planes_len >= 24u) {
            std::memcpy(cu1.planes, frustum_planes, 24u * sizeof(float));
        }
        cu1.hiz_params[0] = static_cast<float>(sc.hiz_w);
        cu1.hiz_params[1] = static_cast<float>(sc.hiz_h);
        cu1.hiz_params[2] = static_cast<float>(sc.hiz_mips);
        cu1.hiz_params[3] = run_hiz_pass2 ? 1.0f : 0.0f;
        cu1.max_meshes = static_cast<uint32_t>(upload_slots);
        cu1.pass_index = 0u;
        cmd->writeBuffer(sc.cull_cb, &cu1, sizeof(cu1));
        cmd->writeBuffer(sc.indirect_buf, sc.indirect_scratch.data(), upload_slots * sizeof(GpuDrawIndexedIndirectArgs));
        cmd->writeBuffer(sc.meshlet_indirect_buf, sc.meshlet_indirect_scratch.data(), upload_slots * sizeof(GpuDispatchMeshIndirectArgs));

        if (run_hiz_pass2) {
            GpuCullUniforms cu2 = cu1;
            cu2.hiz_params[3] = 1.0f;
            cu2.pass_index = 1u;
            cmd->writeBuffer(sc.cull_cb_pass2, &cu2, sizeof(cu2));

            uint32_t zero_count[4] = { 0u, 0u, 0u, 0u };
            cmd->writeBuffer(sc.occluded_count_buf, zero_count, sizeof(zero_count));
            cmd->writeBuffer(sc.indirect_pass2_buf, sc.indirect_scratch.data(), upload_slots * sizeof(GpuDrawIndexedIndirectArgs));
            cmd->writeBuffer(sc.meshlet_indirect_pass2_buf, sc.meshlet_indirect_scratch.data(), upload_slots * sizeof(GpuDispatchMeshIndirectArgs));
        }
    }

    uint32_t draw_calls = 0u;

    // ------------------------------------------------------------------------
    // Pass 0: Cached 64x64x6 x 5-Mip RGBA16F PMREM Cubemap Pre-Filtering
    // Pass 1: GPU Frustum + Prev-Frame Hi-Z Culling -> Indirect + Meshlet Args
    // ------------------------------------------------------------------------
    {
    ScopedPassTimer pt_cull(cmd, tslot, kPassTimerCull);
    {
        const bool is_gal_sky = (p_copy.feature_flags & TR_RHI_FEAT_GALAXY_SKY) != 0u;
        float sky_mode = ((p_copy.feature_flags & TR_RHI_FEAT_STUDIO_SKY) != 0u) ? 2.0f
                       : ((p_copy.feature_flags & TR_RHI_FEAT_SPACE_SKY)  != 0u) ? 1.0f
                       : ((p_copy.feature_flags & TR_RHI_FEAT_LOW_ORBIT)  != 0u) ? 4.0f
                       : ((p_copy.feature_flags & TR_RHI_FEAT_ATMO_SKY)   != 0u) ? 3.0f
                       : is_gal_sky ? 5.0f : 0.0f;
        auto q64 = [](float v) -> float { return std::floor(v * 64.0f + 0.5f) * (1.0f / 64.0f); };
        const auto &wx = sc.weather_cfg;
        float cur_key[24] = {
            p_copy.sun_dir_intensity[0], p_copy.sun_dir_intensity[1], p_copy.sun_dir_intensity[2], p_copy.sun_dir_intensity[3],
            is_gal_sky ? 0.01f : p_copy.fog_color_density[0],
            is_gal_sky ? 0.015f : p_copy.fog_color_density[1],
            is_gal_sky ? 0.03f : p_copy.fog_color_density[2],
            sky_mode,
            is_gal_sky ? 0.0f : p_copy.atmo_rayleigh[0],
            is_gal_sky ? 0.0f : p_copy.atmo_rayleigh[1],
            is_gal_sky ? 0.0f : p_copy.atmo_rayleigh[2],
            is_gal_sky ? 0.0f : p_copy.atmo_mie_clouds[0],
            is_gal_sky ? 0.0f : p_copy.atmo_mie_clouds[2],
            is_gal_sky ? 0.0f : p_copy.atmo_ground_tint[0],
            is_gal_sky ? 0.0f : p_copy.atmo_ground_tint[1],
            is_gal_sky ? 0.0f : p_copy.atmo_ground_tint[2],
            (is_gal_sky || !wx.enabled) ? 0.0f : 1.0f,
            (is_gal_sky || !wx.enabled) ? 0.0f : q64(wx.wx_zenith[0]),
            (is_gal_sky || !wx.enabled) ? 0.0f : q64(wx.wx_zenith[1]),
            (is_gal_sky || !wx.enabled) ? 0.0f : q64(wx.wx_zenith[2]),
            (is_gal_sky || !wx.enabled) ? 0.0f : q64(wx.wx_horizon[0] + wx.wx_horizon[1] * 0.5f + wx.wx_horizon[2] * 0.25f),
            (is_gal_sky || !wx.enabled) ? 0.0f : q64(wx.wx_horizon[3]),
            (is_gal_sky || !wx.enabled) ? 0.0f : q64(wx.wx_surface[3] + wx.volcanic_glow * 2.0f),
            (is_gal_sky || !wx.enabled) ? 0.0f : std::floor(wx.wx_lightning[3] * 12.0f + 0.5f) * (1.0f / 12.0f)
        };
        bool dirty = !sc.pmrem_valid;
        if (!dirty) {
            for (int k = 0; k < 24; ++k) {
                if (std::fabs(cur_key[k] - sc.pmrem_key[k]) > 1e-4f) {
                    dirty = true;
                    break;
                }
            }
        }
        if (dirty) {
            std::memcpy(sc.pmrem_key, cur_key, sizeof(cur_key));
            sc.pmrem_valid = true;
            for (uint32_t m = 0u; m < TR_RHI_PMREM_MIPS; ++m) {
                uint32_t mdim = TR_RHI_PMREM_SIZE >> m;
                GpuPmremParams pm = {};
                std::memcpy(pm.sun_dir_intensity, p_copy.sun_dir_intensity, 4u * sizeof(float));
                pm.fog_color_mode[0] = p_copy.fog_color_density[0];
                pm.fog_color_mode[1] = p_copy.fog_color_density[1];
                pm.fog_color_mode[2] = p_copy.fog_color_density[2];
                pm.fog_color_mode[3] = sky_mode;
                pm.mip_params[0] = static_cast<float>(mdim);
                pm.mip_params[1] = static_cast<float>(m) / static_cast<float>(TR_RHI_PMREM_MIPS - 1u);
                pm.mip_params[2] = static_cast<float>(m);
                std::memcpy(pm.atmo_rayleigh, p_copy.atmo_rayleigh, 4u * sizeof(float));
                std::memcpy(pm.atmo_mie_clouds, p_copy.atmo_mie_clouds, 4u * sizeof(float));
                std::memcpy(pm.atmo_ground_tint, p_copy.atmo_ground_tint, 4u * sizeof(float));
                pm.wx_meta[0] = wx.enabled ? 1.0f : 0.0f;
                pm.wx_meta[1] = wx.storm_level;
                pm.wx_meta[2] = wx.volcanic_glow;
                pm.wx_meta[3] = wx.wx_surface[3];
                std::memcpy(pm.wx_zenith, wx.wx_zenith, 4u * sizeof(float));
                std::memcpy(pm.wx_horizon, wx.wx_horizon, 4u * sizeof(float));
                std::memcpy(pm.wx_lightning, wx.wx_lightning, 4u * sizeof(float));
                std::memcpy(pm.wx_optics, wx.wx_optics, 4u * sizeof(float));
                std::memcpy(pm.wx_surface, wx.wx_surface, 4u * sizeof(float));
                cmd->writeBuffer(sc.pmrem_cbs[m], &pm, sizeof(pm));

                nvrhi::ComputeState cs;
                cs.pipeline = sc.pso_pmrem;
                cs.bindings = { sc.bs_pmrem[m] };
                cmd->setComputeState(cs);
                uint32_t wg = (mdim + 7u) / 8u;
                cmd->dispatch(wg, wg, 6u);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Pass 1: GPU Frustum + Prev-Frame Hi-Z Culling -> Indirect + Meshlet Args
    // ------------------------------------------------------------------------
    if (use_gpu_cull && n_inst > 0u) {
        nvrhi::ComputeState cs;
        cs.pipeline = sc.pso_cull;
        cs.bindings = { sc.bs_cull };
        cmd->setComputeState(cs);
        cmd->dispatch(static_cast<uint32_t>((n_inst + 63u) / 64u), 1u, 1u);
    }
    } // end pt_cull

    // Pass 0b: One-time GPU Compute Bake for Astrophysical 3D Galaxy Volume + 768K Stars
    if ((p_copy.feature_flags & TR_RHI_FEAT_GALAXY_SKY) != 0u && sc.galaxy) {
        bake_galaxy_if_needed(ctx, cmd, sp);
    }

    // Pass 0c: GPU-Driven 512x512 RGBA16F Reactive Biome Foliage & Battlefield Stamp Map Update
    // Runs BEFORE Visibility Buffer & VSM so meshlet foliage wind + stamp displacement match identically!
    if (use_foliage_stamps) {
        encode_foliage_stamp_pass(ctx, cmd);
    } else {
        sc.nextgen_stats.foliage_stamps_active = 0u;
        sc.nextgen_stats.foliage_stamp_count = 0u;
    }

    // Pass 0c2 (Phase 7): 1024x1024 RGBA16F GPU Crater Displacement & Soot Map + Battle-Scar Ring Sync
    encode_phase7_destruction_pass(ctx, cmd);

    // Pass 0d (Phase 6.3): 512x512 Live Volumetric Cloud Shadow Map (sampled by terrain, foliage, units & water!)
    if (!use_vol_clouds) {
        sc.phase6_stats.vol_clouds_active = 0u;
        sc.phase6_stats.cloud_shadow_active = 0u;
        sc.phase6_stats.planetary_rings_active = 0u;
        sc.phase6_stats.clouds_pass_us = 0u;
    }
    encode_phase6_cloud_shadow_pass(ctx, cmd, sp);

    // ------------------------------------------------------------------------
    // Pass 1b (Phase 5.2 + Phase 4):
    //   - Optional 64-bit Visibility Buffer Geometry Raster (populates vbuf_tex + exact depth_tex for VSM!)
    //   - 16K VSM + 4,096+ Clustered Lights + 2-Cascade Brixel GI (skips redundant opaque Z-Prepass when V-Buffer ran!)
    //   - 3-Cascade 2048x2048x3 Directional CSM Shadow Maps (skipped when VSM active)
    // ------------------------------------------------------------------------
    bool did_zprepass = false;
    uint32_t vbuf_draws = 0u;
    nvrhi::Viewport render_vp(static_cast<float>(sc.render_w), static_cast<float>(sc.render_h));
    {
    ScopedPassTimer pt_vsm(cmd, tslot, kPassTimerVsmZpre, use_vbuffer || (any_phase4 && sc.p4) || (use_shadows && !use_vsm && n_inst > 0u));
    if (use_vbuffer) {
        cmd->clearTextureUInt(sc.vbuf_tex, nvrhi::AllSubresources, 0u);
        cmd->clearDepthStencilTexture(sc.depth_tex, nvrhi::AllSubresources, true, 1.0f, false, 0u);
        vbuf_draws = encode_vbuffer_geometry_pass(
            ctx, cmd, render_vp, n_meshes, eff_offsets, eff_counts,
            dyn_inst_ptr, n_static, n_dyn, use_gpu_cull,
            mdi_vbuf_calls, mdi_meshes_batched);
        draw_calls += vbuf_draws;
        did_zprepass = true;
    }
    if (any_phase4 && sc.p4) {
        uint32_t vsm_draws = 0u;
        encode_phase4_pre_scene_passes(
            ctx, cmd, sp, lp, n_meshes, eff_counts,
            use_gpu_cull, use_meshlets, use_vsm, use_clustered, use_gi,
            use_vbuffer, vsm_draws, did_zprepass);
        draw_calls += vsm_draws;
    }

    // ------------------------------------------------------------------------
    // Pass 2: 3-Cascade 2048x2048x3 Directional CSM Shadow Maps (Mega-Buffers, skipped when VSM active)
    // ------------------------------------------------------------------------
    if (use_shadows && !use_vsm && n_inst > 0u) {
        uint32_t n_cascades = (p_copy.csm_splits[0] > 0.0f) ? TR_RHI_CSM_CASCADES : 1u;
        const float *c_vps[3] = { p_copy.light_vp, p_copy.light_vp1, p_copy.light_vp2 };
        for (uint32_t c = 0u; c < n_cascades; ++c) {
            GpuShadowPass shadow_p = {};
            std::memcpy(shadow_p.light_vp, c_vps[c], 16u * sizeof(float));
            shadow_p.time_sec[0] = p_copy.time_sec;
            cmd->writeBuffer(sc.shadow_pass_cbs[c], &shadow_p, sizeof(shadow_p));

            cmd->clearDepthStencilTexture(
                sc.shadow_tex,
                nvrhi::TextureSubresourceSet(0u, 1u, c, 1u),
                true, 1.0f, false, 0u);

            nvrhi::Viewport vp(static_cast<float>(kShadowMapSize), static_cast<float>(kShadowMapSize));
            for (size_t m = 0u; m < n_meshes; ++m) {
                const auto &ms = sc.meshes[m];
                if (!ms.loaded || eff_counts[m] == 0u || ms.index_count == 0u) continue;
                if (m == 4u && (p_copy.feature_flags & TR_RHI_FEAT_GRID) != 0u) continue;
                if ((ms.mat.pbr_flags & (TR_RHI_PBR_FLAG_TERRAIN_SPLAT | TR_RHI_PBR_FLAG_WATER | TR_RHI_PBR_FLAG_FOLIAGE | TR_RHI_PBR_FLAG_PLANET_ORBITAL)) != 0u) continue;

                nvrhi::IBuffer *vb = (ms.mesh_kind == 1u) ? sc.mega_vb_skinned.buf.Get()
                                   : (ms.mesh_kind == 2u) ? sc.mega_vb_pbr.buf.Get()
                                                          : sc.mega_vb_rigid.buf.Get();
                nvrhi::GraphicsState gs;
                gs.pipeline = (ms.mesh_kind == 1u) ? sc.pso_shadow_skinned
                            : (ms.mesh_kind == 2u) ? sc.pso_shadow_pbr
                                                   : sc.pso_shadow;
                gs.framebuffer = sc.shadow_fbs[c];
                gs.viewport.addViewportAndScissorRect(vp);
                gs.bindings = { sc.bs_shadow[c] };
                gs.vertexBuffers = { { vb, 0u, 0u } };
                gs.indexBuffer = { sc.mega_ib.buf, nvrhi::Format::R32_UINT, 0u };
                cmd->setGraphicsState(gs);

                uint32_t mid = static_cast<uint32_t>(m);
                cmd->setPushConstants(&mid, sizeof(mid));

                nvrhi::DrawArguments da;
                da.vertexCount = ms.index_count;
                da.instanceCount = eff_counts[m];
                da.startIndexLocation = ms.first_index;
                da.startVertexLocation = ms.base_vertex;
                cmd->drawIndexed(da);
                ++draw_calls;
            }
        }
    }
    } // end pt_vsm

    // ------------------------------------------------------------------------
    // Pass 3: HDR RGBA16F + RG16F Motion Vectors + R8 Reactive Mask Main 3D Scene (at render_w x render_h)
    // ------------------------------------------------------------------------
    bool async_vol_submitted = false;
    bool async_gtao_submitted = false;
    bool async_any_submitted = false;
    uint64_t async_vol_fence_id = 0ull;
    bool pathtrace_ran = false;
    {
        // Phase 11.4: Generate Tier-2 Hardware VRS rate image from previous frame's HDR contrast & motion BEFORE clearing!
        if (use_vrs) {
            VrsPushCpu vp_push = {
                sc.render_w,
                sc.render_h,
                std::max(ctx.vrs_tile_size, 8u),
                reset_history ? 0u : sc.phase11_cfg.vrs_mode
            };
            nvrhi::ComputeState cs_vrs;
            cs_vrs.pipeline = sc.pso_vrs_rate;
            cs_vrs.bindings = { sc.bs_vrs_rate };
            cmd->setComputeState(cs_vrs);
            cmd->setPushConstants(&vp_push, sizeof(vp_push));
            cmd->dispatch((sc.vrs_img_w + 7u) / 8u, (sc.vrs_img_h + 7u) / 8u, 1u);
        }

        cmd->clearTextureFloat(sc.hdr_tex,      nvrhi::AllSubresources, nvrhi::Color(0.015f, 0.025f, 0.055f, 1.0f));
        cmd->clearTextureFloat(sc.motion_tex,   nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 0.0f));
        cmd->clearTextureFloat(sc.reactive_tex, nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 0.0f));
        cmd->clearTextureFloat(sc.gbuf_nrm_tex, nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 1.0f, 0.0f));
        // Phase 1.4 / 5.2: Preserve depth_tex whenever V-Buffer or bit-exact Mesh Shader Z-prepass populated it!
        if (!did_zprepass && !use_vbuffer) {
            cmd->clearDepthStencilTexture(sc.depth_tex, nvrhi::AllSubresources, true, 1.0f, false, 0u);
        }

        nvrhi::Viewport vp = render_vp;

        // 3a. Phase 5.2 Deferred Compute Visibility Buffer Shading (1x per visible pixel!) + Remaining Forward (Skinned/Water/Orbital)
        if (n_inst > 0u) {
            ScopedPassTimer pt_op1(cmd, tslot, kPassTimerOpaquePass1);
            if (use_vbuffer && vbuf_draws > 0u) {
                nvrhi::ComputeState cs_vb;
                cs_vb.pipeline = sc.pso_vbuf_shade;
                cs_vb.bindings = { sc.bs_vbuf_shade, sc.bindless_table, sc.bs_meshlet_geom };
                cmd->setComputeState(cs_vb);
                cmd->dispatch((sc.render_w + 7u) / 8u, (sc.render_h + 7u) / 8u, 1u);
            }
            draw_calls += encode_opaque_geometry_pass(
                ctx, cmd, vp, n_meshes, eff_counts,
                use_gpu_cull, use_meshlets, did_zprepass && !use_vbuffer, use_vbuffer,
                use_vrs, false,
                sc.bs_scene, sc.indirect_buf, sc.meshlet_indirect_buf,
                mdi_meshlet_calls, mdi_meshes_batched);
        }

        // 3a-hiz. Build current-frame Conservative Hi-Z pyramid & run Zero-Popping Disocclusion Pass 2
        if (use_hiz && n_inst > 0u) {
            ScopedPassTimer pt_hiz(cmd, tslot, kPassTimerHizPass2);
            encode_build_hiz(sc, cmd);

            if (run_hiz_pass2) {
                nvrhi::ComputeState cs2;
                cs2.pipeline = sc.pso_cull_pass2;
                cs2.bindings = { sc.bs_cull_pass2 };
                cmd->setComputeState(cs2);
                cmd->dispatch(static_cast<uint32_t>((n_inst + 63u) / 64u), 1u, 1u);

                draw_calls += encode_opaque_geometry_pass(
                    ctx, cmd, vp, n_meshes, eff_counts,
                    true, use_meshlets, false, false,
                    use_vrs, true,
                    sc.bs_scene_pass2, sc.indirect_pass2_buf, sc.meshlet_indirect_pass2_buf,
                    mdi_meshlet_calls, mdi_meshes_batched);
            }
            sc.hiz_prev_valid = true;
        }

        // 3b-sky. Atmospheric / Space / Astrophysical 3D Galaxy / Studio Sky (z = 0.99999, depth LessOrEqual, write=false)
        {
            ScopedPassTimer pt_sky(cmd, tslot, kPassTimerSky);
            if ((p_copy.feature_flags & TR_RHI_FEAT_GALAXY_SKY) != 0u && sc.galaxy) {
                encode_galaxy_passes(ctx, cmd, vp, draw_calls);
            } else {
                nvrhi::GraphicsState gs;
                gs.pipeline = sc.pso_sky;
                apply_vrs_graphics_state(sc, use_vrs, gs);
                gs.viewport.addViewportAndScissorRect(vp);
                gs.bindings = { sc.bs_scene };
                cmd->setGraphicsState(gs);
                uint32_t sky_mid = 0u;
                cmd->setPushConstants(&sky_mid, sizeof(sky_mid));
                nvrhi::DrawArguments da;
                da.vertexCount = 3u;
                cmd->draw(da);
                ++draw_calls;
            }
        }

        // Phase 2.2 + 11.4: Submit Stage 1 + Async Compute eagerly so GPU overlaps GTAO + Volumetrics + 3D Clouds with Stage 2 RT/VFX!
        Phase4AsyncVolHandoff async_vol_handoff = {};
        bool async_clouds_submitted = false;
        if (use_async_vol) {
            cmd->close();
            const uint64_t id_s1 = ctx.device->executeCommandList(cmd, nvrhi::CommandQueue::Graphics);
            flush_phase4_post_execute(ctx);

            nvrhi::ICommandList *acmd = sc.async_compute_cmd.Get();
            acmd->open();
            if (use_async_gtao) {
                nvrhi::ComputeState cs1;
                cs1.pipeline = sc.pso_gtao;
                cs1.bindings = { sc.bs_gtao_async };
                acmd->setComputeState(cs1);
                acmd->dispatch((sc.gtao_w + 7u) / 8u, (sc.gtao_h + 7u) / 8u, 1u);

                nvrhi::ComputeState cs2;
                cs2.pipeline = sc.pso_gtao_blur;
                cs2.bindings = { sc.bs_gtao_blur };
                acmd->setComputeState(cs2);
                acmd->dispatch((sc.gtao_w + 7u) / 8u, (sc.gtao_h + 7u) / 8u, 1u);
                async_gtao_submitted = true;
            }
            if (sc.p4 && use_volumetrics) {
                async_vol_submitted = encode_phase4_async_volumetrics(
                    ctx, acmd, sp, lights, n_lights, use_volumetrics, async_vol_handoff);
            }
            if (use_vol_clouds) {
                async_clouds_submitted = encode_phase6_clouds_async(ctx, acmd, sp);
            }
            acmd->close();
            if (async_vol_submitted || async_clouds_submitted || async_gtao_submitted) {
                ctx.device->queueWaitForCommandList(nvrhi::CommandQueue::Compute, nvrhi::CommandQueue::Graphics, id_s1);
                async_vol_fence_id = ctx.device->executeCommandList(acmd, nvrhi::CommandQueue::Compute);
                async_any_submitted = true;
            }

            cmd = sc.frame_cmd_s2.Get();
            cmd->open();
        }

        // 3b-rt (Phase 5 + Phase 6.2 ReSTIR DI/GI + Phase 6.5 Unbiased Path-Traced Photo Mode)
        pathtrace_ran = false;
        {
            ScopedPassTimer pt_rt(cmd, tslot, kPassTimerRt, need_lin_depth || (sc.p5_rt && (any_phase5_rt || use_pathtrace)));
            if (need_lin_depth) {
                nvrhi::ComputeState cs_ld;
                cs_ld.pipeline = sc.pso_linear_depth;
                cs_ld.bindings = { sc.bs_linear_depth };
                cmd->setComputeState(cs_ld);
                cmd->dispatch((sc.render_w + 7u) / 8u, (sc.render_h + 7u) / 8u, 1u);
            }
            if (use_pathtrace && sc.p5_rt) {
                pathtrace_ran = encode_phase6_pathtrace_pass(
                    ctx, cmd, sp,
                    sc.static_instances_cpu.data(), n_static,
                    dyn_inst_ptr, n_dyn);
            } else {
                sc.phase6_stats.pathtrace_active = 0u;
                sc.phase6_stats.pathtrace_pass_us = 0u;
                if (sc.p5_rt) {
                    // Phase 5.1 + 6.2: Zero-copy static + dynamic TLAS split + ReSTIR DI/GI
                    encode_phase5_rt_passes(
                        ctx, cmd, sp,
                        sc.static_instances_cpu.data(), n_static,
                        dyn_inst_ptr, n_dyn,
                        use_rt_refl, use_rt_shadows, use_rt_gi, reset_history);
                }
            }
        }

        // 3b-vfx, 3b-gpu-vfx, 3b-alpha, 3b-lines: Additive HDR Volumetric VFX, 1M GPU Compute Particles, Alpha Triangles & Tactical Lines
        if (!pathtrace_ran) {
            const bool any_trans = (sc.vfx_count > 0u) || use_gpu_vfx ||
                (sc.static_alpha_blend_verts >= 3u) || (sc.static_alpha_add_verts >= 3u) ||
                (sc.alpha_blend_verts >= 3u) || (sc.alpha_add_verts >= 3u) || (sc.line_verts >= 2u);
            ScopedPassTimer pt_trans(cmd, tslot, kPassTimerTransparentVfx, any_trans);
            if (use_gpu_vfx) {
                encode_gpu_vfx_sim_pass(ctx, cmd, false);
                encode_gpu_vfx_draw_pass(ctx, cmd, vp, draw_calls);
            } else {
                sc.phase5_stats.gpu_vfx_active = 0u;
                sc.phase5_stats.gpu_vfx_emitters = 0u;
            }
            if (sc.vfx_count > 0u) {
            nvrhi::GraphicsState gs;
            gs.pipeline = sc.pso_vfx;
            apply_vrs_graphics_state(sc, use_vrs, gs);
            gs.viewport.addViewportAndScissorRect(vp);
            gs.bindings = { sc.bs_vfx };
            cmd->setGraphicsState(gs);
            nvrhi::DrawArguments da;
            da.vertexCount = 6u;
            da.instanceCount = sc.vfx_count;
            cmd->draw(da);
            ++draw_calls;
        }

        // 3b-alpha. World-Space Alpha-Blended & Additive Textured Triangles (retained static first, then dynamic)
        if (sc.static_alpha_blend_verts >= 3u && sc.bs_static_alpha) {
            nvrhi::GraphicsState gs;
            gs.pipeline = sc.pso_alpha_blend;
            apply_vrs_graphics_state(sc, use_vrs, gs);
            gs.viewport.addViewportAndScissorRect(vp);
            gs.bindings = { sc.bs_static_alpha, sc.bindless_table };
            cmd->setGraphicsState(gs);
            uint32_t base_v = 0u;
            cmd->setPushConstants(&base_v, sizeof(base_v));
            nvrhi::DrawArguments da;
            da.vertexCount = sc.static_alpha_blend_verts;
            cmd->draw(da);
            ++draw_calls;
        }
        if (sc.alpha_blend_verts >= 3u) {
            nvrhi::GraphicsState gs;
            gs.pipeline = sc.pso_alpha_blend;
            apply_vrs_graphics_state(sc, use_vrs, gs);
            gs.viewport.addViewportAndScissorRect(vp);
            gs.bindings = { sc.bs_alpha, sc.bindless_table };
            cmd->setGraphicsState(gs);
            uint32_t base_v = 0u;
            cmd->setPushConstants(&base_v, sizeof(base_v));
            nvrhi::DrawArguments da;
            da.vertexCount = sc.alpha_blend_verts;
            cmd->draw(da);
            ++draw_calls;
        }
        if (sc.static_alpha_add_verts >= 3u && sc.bs_static_alpha) {
            nvrhi::GraphicsState gs;
            gs.pipeline = sc.pso_alpha_add;
            apply_vrs_graphics_state(sc, use_vrs, gs);
            gs.viewport.addViewportAndScissorRect(vp);
            gs.bindings = { sc.bs_static_alpha, sc.bindless_table };
            cmd->setGraphicsState(gs);
            uint32_t base_v = sc.static_alpha_blend_verts;
            cmd->setPushConstants(&base_v, sizeof(base_v));
            nvrhi::DrawArguments da;
            da.vertexCount = sc.static_alpha_add_verts;
            cmd->draw(da);
            ++draw_calls;
        }
        if (sc.alpha_add_verts >= 3u) {
            nvrhi::GraphicsState gs;
            gs.pipeline = sc.pso_alpha_add;
            apply_vrs_graphics_state(sc, use_vrs, gs);
            gs.viewport.addViewportAndScissorRect(vp);
            gs.bindings = { sc.bs_alpha, sc.bindless_table };
            cmd->setGraphicsState(gs);
            uint32_t base_v = sc.alpha_blend_verts;
            cmd->setPushConstants(&base_v, sizeof(base_v));
            nvrhi::DrawArguments da;
            da.vertexCount = sc.alpha_add_verts;
            cmd->draw(da);
            ++draw_calls;
        }

        // 3b-lines. World-Space Tactical Lines (order lines, formation facing arrows, wireframes)
        if (sc.line_verts >= 2u) {
            nvrhi::GraphicsState gs;
            gs.pipeline = sc.pso_lines;
            gs.framebuffer = sc.hdr_fb;
            gs.viewport.addViewportAndScissorRect(vp);
            gs.bindings = { sc.bs_alpha, sc.bindless_table };
            cmd->setGraphicsState(gs);
            uint32_t base_v = 0u;
            cmd->setPushConstants(&base_v, sizeof(base_v));
            nvrhi::DrawArguments da;
            da.vertexCount = sc.line_verts;
            cmd->draw(da);
            ++draw_calls;
        }
        } // end pt_trans

        // ------------------------------------------------------------------------
        // Pass 3c & 3d: Half-Res Horizon-Based GTAO + 5x5 Depth-Aware Bilateral Blur
        // Pass 3e: Phase 4 Froxel Volumetrics + Navier-Stokes Smoke Composite (joins Async Compute!)
        // ------------------------------------------------------------------------
        const bool gv_timer_on = (use_gtao || (sc.p4 && use_volumetrics)) && tslot && tslot->queries[kPassTimerGtaoVol];
        if (gv_timer_on) {
            tslot->active[kPassTimerGtaoVol] = true;
            cmd->beginTimerQuery(tslot->queries[kPassTimerGtaoVol]);
        }
        if (use_gtao && !async_gtao_submitted) {
            nvrhi::ComputeState cs1;
            cs1.pipeline = sc.pso_gtao;
            cs1.bindings = { sc.bs_gtao };
            cmd->setComputeState(cs1);
            cmd->dispatch((sc.gtao_w + 7u) / 8u, (sc.gtao_h + 7u) / 8u, 1u);

            nvrhi::ComputeState cs2;
            cs2.pipeline = sc.pso_gtao_blur;
            cs2.bindings = { sc.bs_gtao_blur };
            cmd->setComputeState(cs2);
            cmd->dispatch((sc.gtao_w + 7u) / 8u, (sc.gtao_h + 7u) / 8u, 1u);
        }
        if (use_async_vol) {
            cmd->close();
            ctx.device->executeCommandList(cmd, nvrhi::CommandQueue::Graphics);
            cmd = sc.frame_cmd_s3.Get();
            cmd->open();
            if (sc.p4 && async_vol_submitted) {
                encode_phase4_composite_volumetrics(ctx, cmd, async_vol_handoff);
            }
            if (use_vol_clouds && !pathtrace_ran) {
                encode_phase6_clouds_composite(ctx, cmd, sp);
            }
        } else {
            if (sc.p4 && !pathtrace_ran) {
                encode_phase4_post_scene_volumetrics(ctx, cmd, sp, lp, lights, n_lights, use_volumetrics);
            }
            if (use_vol_clouds && !pathtrace_ran) {
                encode_phase6_clouds_async(ctx, cmd, sp);
                encode_phase6_clouds_composite(ctx, cmd, sp);
            }
        }
        if (gv_timer_on) {
            cmd->endTimerQuery(tslot->queries[kPassTimerGtaoVol]);
        }

        // Phase 6.1: Non-blocking GPU Cluster LOD counter readback copy into ping-pong staging slot
        if (use_meshlets && sc.lod_stats_buf) {
            const uint32_t lslot = sc.lod_stats_write_idx & 1u;
            if (!sc.lod_stats_in_flight[lslot] && sc.lod_stats_staging[lslot]) {
                cmd->copyBuffer(sc.lod_stats_staging[lslot], 0u, sc.lod_stats_buf, 0u, 16u);
                sc.lod_stats_pending_slot = static_cast<int32_t>(lslot);
            }
        }
    }

    const bool run_upscaler = use_temporal && !pathtrace_ran;
    uint32_t active_upscaler_used = TR_RHI_UPSCALER_OFF;
    uint64_t upscale_encode_us = 0u;
    if (run_upscaler) {
        ScopedPassTimer pt_up(cmd, tslot, kPassTimerUpscaler);
        const uint64_t tu0 = now_us();
        dispatch_upscaler_pass(ctx, cmd, sp, reset_history, active_upscaler_used);
        upscale_encode_us = now_us() - tu0;
    }

    // ------------------------------------------------------------------------
    // Pass 4 & 5: Karis-Kawase HDR Bloom Pyramid (4 down + 3 tent up)
    // Pass 5b: D5 256-Bin Log-Luminance Histogram Auto-Exposure
    // Pass 6: Filmic AgX / ACES + True HDR10/scRGB + 2D Overlay
    // ------------------------------------------------------------------------
    {
    ScopedPassTimer pt_post(cmd, tslot, kPassTimerPost);
    if (use_bloom) {
        uint32_t dst_ws[7] = { sc.bloom_w[0], sc.bloom_w[1], sc.bloom_w[2], sc.bloom_w[3], sc.bloom_w[2], sc.bloom_w[1], sc.bloom_w[0] };
        uint32_t dst_hs[7] = { sc.bloom_h[0], sc.bloom_h[1], sc.bloom_h[2], sc.bloom_h[3], sc.bloom_h[2], sc.bloom_h[1], sc.bloom_h[0] };
        for (int s = 0; s < 7; ++s) {
            nvrhi::ComputeState cs;
            cs.pipeline = sc.pso_bloom;
            cs.bindings = { run_upscaler ? sc.bs_bloom_upscaled[s] : sc.bs_bloom[s] };
            cmd->setComputeState(cs);
            cmd->dispatch((dst_ws[s] + 7u) / 8u, (dst_hs[s] + 7u) / 8u, 1u);
        }
    }

    // ------------------------------------------------------------------------
    // Pass 5b: D5 256-Bin Log-Luminance Histogram Auto-Exposure + Temporal Eye Adaptation
    // ------------------------------------------------------------------------
    if (use_auto_exp) {
        const uint32_t hw = run_upscaler ? sc.display_w : sc.render_w;
        const uint32_t hh = run_upscaler ? sc.display_h : sc.render_h;
        nvrhi::ComputeState csh;
        csh.pipeline = sc.pso_luma_hist;
        csh.bindings = { run_upscaler ? sc.bs_luma_hist_upscaled : sc.bs_luma_hist };
        cmd->setComputeState(csh);
        cmd->dispatch(((hw + 1u) / 2u + 15u) / 16u, ((hh + 1u) / 2u + 15u) / 16u, 1u);

        nvrhi::ComputeState csa;
        csa.pipeline = sc.pso_luma_adapt;
        csa.bindings = { sc.bs_luma_adapt };
        cmd->setComputeState(csa);
        cmd->dispatch(1u, 1u, 1u);
    }

    // ------------------------------------------------------------------------
    // Pass 6: Filmic AgX / ACES + True HDR10/scRGB + Debug Views -> Swapchain OR Offscreen SRGBA8
    // ------------------------------------------------------------------------
    {
        nvrhi::IFramebuffer *target_fb = present_fb ? present_fb : sc.ldr_fb.Get();
        nvrhi::IGraphicsPipeline *target_pso = (present_fb && present_pso) ? present_pso : sc.pso_post_ldr.Get();
        uint32_t tw = present_fb ? present_w : sc.display_w;
        uint32_t th = present_fb ? present_h : sc.display_h;

        nvrhi::utils::ClearColorAttachment(cmd, target_fb, 0u, nvrhi::Color(0.0f, 0.0f, 0.0f, 1.0f));
        nvrhi::GraphicsState gs;
        gs.pipeline = target_pso;
        gs.framebuffer = target_fb;
        gs.viewport.addViewportAndScissorRect(nvrhi::Viewport(static_cast<float>(tw), static_cast<float>(th)));
        gs.bindings = { run_upscaler ? sc.bs_post_upscaled : sc.bs_post };
        cmd->setGraphicsState(gs);
        cmd->setPushConstants(&post_output_mode, sizeof(post_output_mode));

        nvrhi::DrawArguments da;
        da.vertexCount = 3u;
        cmd->draw(da);
        ++draw_calls;

        // Pass 6b: Native 2D Screen-Space Textured Overlay Pass (zero-trail world-locked HUD!)
        if (sc.overlay_verts >= 3u) {
            nvrhi::IGraphicsPipeline *ov_pso = present_fb ? sc.pso_overlay_surface.Get() : sc.pso_overlay_ldr.Get();
            if (ov_pso && sc.bs_overlay && sc.bindless_table) {
                nvrhi::GraphicsState ogs;
                ogs.pipeline = ov_pso;
                ogs.framebuffer = target_fb;
                ogs.viewport.addViewportAndScissorRect(nvrhi::Viewport(static_cast<float>(tw), static_cast<float>(th)));
                ogs.bindings = { sc.bs_overlay, sc.bindless_table };
                cmd->setGraphicsState(ogs);
                cmd->setPushConstants(&post_output_mode, sizeof(post_output_mode));
                nvrhi::DrawArguments oda;
                oda.vertexCount = sc.overlay_verts;
                cmd->draw(oda);
                ++draw_calls;
            }
        }

        // Pass 6c: Phase 9 Game-Agnostic Native 2D Analytic SDF Vector UI Primitive Overlay Pass
        const bool draw_ui_vec = (sc.phase9_cfg.ui_vector_enabled != 0u) && (sc.ui_prim_count > 0u);
        sc.phase9_stats.ui_vector_active = draw_ui_vec ? 1u : 0u;
        sc.phase9_stats.ui_prims_count = draw_ui_vec ? sc.ui_prim_count : 0u;
        sc.phase9_stats.ui_glyph_prims_count = draw_ui_vec ? sc.ui_glyph_prim_count : 0u;
        sc.phase9_stats.ui_draw_calls = 0u;
        sc.phase9_stats.ui_pass_us = 0u;
        sc.phase9_stats.hdr_paper_white_nits = (sc.phase9_cfg.hdr_paper_white_nits > 1.0f)
            ? sc.phase9_cfg.hdr_paper_white_nits
            : std::max(sp.hdr_params[1], 80.0f);
        if (draw_ui_vec) {
            nvrhi::IGraphicsPipeline *ui_pso = present_fb ? sc.pso_ui_vector_surface.Get() : sc.pso_ui_vector_ldr.Get();
            if (ui_pso && sc.bs_ui_vector) {
                const uint64_t t_ui0 = now_us();
                struct UiVecPushCpu {
                    uint32_t output_mode;
                    float    inv_vp_w;
                    float    inv_vp_h;
                    float    paper_white_override;
                } uip = {
                    post_output_mode,
                    1.0f / static_cast<float>(std::max(tw, 1u)),
                    1.0f / static_cast<float>(std::max(th, 1u)),
                    sc.phase9_cfg.hdr_paper_white_nits
                };
                nvrhi::GraphicsState ugs;
                ugs.pipeline = ui_pso;
                ugs.framebuffer = target_fb;
                ugs.viewport.addViewportAndScissorRect(nvrhi::Viewport(static_cast<float>(tw), static_cast<float>(th)));
                ugs.bindings = { sc.bs_ui_vector };
                cmd->setGraphicsState(ugs);
                cmd->setPushConstants(&uip, sizeof(uip));
                nvrhi::DrawArguments uda;
                uda.vertexCount = 6u;
                uda.instanceCount = sc.ui_prim_count;
                cmd->draw(uda);
                ++draw_calls;
                sc.phase9_stats.ui_draw_calls = 1u;
                sc.phase9_stats.ui_pass_us = static_cast<uint32_t>(now_us() - t_ui0);
            }
        }
    }
    } // end pt_post

    if (copy_to_staging && !present_fb) {
        nvrhi::TextureSlice slice;
        slice.width = sc.display_w;
        slice.height = sc.display_h;
        cmd->copyTexture(sc.ldr_staging, slice, sc.ldr_tex, slice);
    }

    if (tslot && tslot->active[kPassTimerTotal] && tslot->queries[kPassTimerTotal]) {
        cmd->endTimerQuery(tslot->queries[kPassTimerTotal]);
    }
    cmd->close();
    if (use_async_vol) {
        // Stage 1, Async Compute, and Stage 2 are already running on GPU; fence Async Compute -> submit Stage 3!
        if (async_any_submitted && async_vol_fence_id != 0ull) {
            ctx.device->queueWaitForCommandList(nvrhi::CommandQueue::Graphics, nvrhi::CommandQueue::Compute, async_vol_fence_id);
        }
        ctx.device->executeCommandList(sc.frame_cmd_s3.Get(), nvrhi::CommandQueue::Graphics);
    } else {
        ctx.device->executeCommandList(cmd);
        flush_phase4_post_execute(ctx);
    }
    if (sc.lod_stats_pending_slot >= 0) {
        const uint32_t lslot = static_cast<uint32_t>(sc.lod_stats_pending_slot) & 1u;
        if (sc.lod_stats_event[lslot]) {
            ctx.device->setEventQuery(sc.lod_stats_event[lslot], nvrhi::CommandQueue::Graphics);
            sc.lod_stats_in_flight[lslot] = true;
            sc.lod_stats_write_idx = lslot ^ 1u;
        }
        sc.lod_stats_pending_slot = -1;
    }
    {
        const uint32_t enc_us = static_cast<uint32_t>(now_us() - enc_t0);
        if (tslot) {
            tslot->cpu_encode_us = enc_us;
            tslot->in_flight = true;
            sc.pass_timer_write_idx = (sc.pass_timer_write_idx + 1u) % kPassTimerRingSlots;
        }
        if (!sc.pass_timings.valid) {
            sc.pass_timings.cpu_encode_us = enc_us;
        }
    }
    ctx.device->runGarbageCollection();
    if (ctx.d3d_device) {
        static bool logged_dev_removed = false;
        HRESULT dr = ctx.d3d_device->GetDeviceRemovedReason();
        if (FAILED(dr) && !logged_dev_removed) {
            logged_dev_removed = true;
            std::fprintf(stderr, "[threert_rhi][DRED] DeviceRemovedReason=0x%08X frame=%llu meshes=%u inst=%zu\n",
                static_cast<unsigned>(dr), static_cast<unsigned long long>(sc.frame_index),
                sc.mesh_slots_used, n_inst);
            rt_dump_dred_diag(ctx);
            ComPtr<ID3D12DeviceRemovedExtendedData1> dred;
            if (SUCCEEDED(ctx.d3d_device->QueryInterface(IID_PPV_ARGS(&dred))) && dred) {
                D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1 bc = {};
                if (SUCCEEDED(dred->GetAutoBreadcrumbsOutput1(&bc))) {
                    const D3D12_AUTO_BREADCRUMB_NODE1 *node = bc.pHeadAutoBreadcrumbNode;
                    int ni = 0;
                    int printed = 0;
                    while (node && ni < 64) {
                        uint32_t last = node->pLastBreadcrumbValue ? *node->pLastBreadcrumbValue : 0u;
                        const bool interesting = (last > 0u && last < node->BreadcrumbCount) || (node->BreadcrumbCount > 12u) || (printed < 2);
                        if (interesting && printed < 10) {
                            const char *cl_name = node->pCommandListDebugNameA ? node->pCommandListDebugNameA : "(unnamed)";
                            std::fprintf(stderr, "[threert_rhi][DRED] node[%d] cl=%s total=%u lastCompleted=%u\n",
                                ni, cl_name, node->BreadcrumbCount, last);
                            if (node->pCommandHistory && node->BreadcrumbCount > 0u) {
                                uint32_t s = (last > 10u) ? (last - 10u) : 0u;
                                uint32_t e = std::min<uint32_t>(node->BreadcrumbCount, last + 10u);
                                for (uint32_t k = s; k < e; ++k) {
                                    std::fprintf(stderr, "  op[%u]=%u%s\n", k,
                                        static_cast<unsigned>(node->pCommandHistory[k]),
                                        (k == last) ? "  <-- FAULT" : "");
                                }
                            }
                            ++printed;
                        }
                        node = node->pNext;
                        ++ni;
                    }
                }
                D3D12_DRED_PAGE_FAULT_OUTPUT1 pf = {};
                if (SUCCEEDED(dred->GetPageFaultAllocationOutput1(&pf)) && pf.PageFaultVA != 0ull) {
                    std::fprintf(stderr, "[threert_rhi][DRED] PageFaultVA=0x%llX\n",
                        static_cast<unsigned long long>(pf.PageFaultVA));
                }
            }
            std::fflush(stderr);
        }
    }

    // Advance temporal history for the next frame (prev_view_proj, prev_cam_pos, prev_skin_mats)
    std::memcpy(sc.prev_unjittered_vp, sp.unjittered_vp, 16u * sizeof(float));
    std::memcpy(sc.prev_cam_pos, sp.base.cam_pos, 4u * sizeof(float));
    sc.prev_jitter[0] = jx;
    sc.prev_jitter[1] = jy;
    sc.prev_time_sec  = sp.base.time_sec;
    sc.has_prev_frame = true;
    sc.temporal_reset_pending = false;
    sc.temporal_cfg.reset_history = 0u;
    if (upload_static_data && sc.any_skin_active && !sc.skin_mats_curr.empty()) {
        constexpr size_t kSkinWords = (TR_RHI_MAX_SKIN_SLOTS + 63u) / 64u;
        for (size_t w = 0u; w < kSkinWords; ++w) {
            uint64_t mask = sc.skin_slot_updated_frame[w];
            sc.skin_slot_updated_frame[w] = 0ull;
            sc.skin_slot_dirty_prev[w] |= mask;
            while (mask != 0ull) {
                unsigned long bit = 0u;
                _BitScanForward64(&bit, mask);
                mask &= (mask - 1ull);
                const uint32_t s = static_cast<uint32_t>(w * 64u + bit);
                const uint32_t nb = sc.skin_slot_bone_count[s] > 0u ? sc.skin_slot_bone_count[s] : TR_RHI_MAX_BONES;
                const size_t float_off = static_cast<size_t>(s) * TR_RHI_MAX_BONES * 16u;
                std::memcpy(sc.skin_mats_prev.data() + float_off, sc.skin_mats_curr.data() + float_off, static_cast<size_t>(nb) * 16u * sizeof(float));
            }
        }
    }
    ++sc.frame_index;

    sc.temporal_stats.frame_index       = sc.frame_index;
    sc.temporal_stats.upscale_us        = upscale_encode_us;
    sc.temporal_stats.requested_upscaler= sc.temporal_cfg.upscaler_mode;
    sc.temporal_stats.active_upscaler   = active_upscaler_used;
    sc.temporal_stats.quality_mode      = sc.temporal_cfg.quality_mode;
    sc.temporal_stats.render_width      = sc.render_w;
    sc.temporal_stats.render_height     = sc.render_h;
    sc.temporal_stats.display_width     = sc.display_w;
    sc.temporal_stats.display_height    = sc.display_h;
    sc.temporal_stats.available_backends= upscaler_available_mask(ctx);
    sc.temporal_stats.reflex_active     = upscaler_reflex_active(ctx) ? 1u : 0u;
    sc.temporal_stats.tracked_entities  = static_cast<uint32_t>(sc.entity_history.count);
    sc.temporal_stats.jitter_x          = jx;
    sc.temporal_stats.jitter_y          = jy;
    upscaler_sync_nextgen_stats(ctx);
    sc.nextgen_stats.asset_overrides_registered = static_cast<uint32_t>(sc.asset_overrides.size());
    sc.nextgen_stats.asset_overrides_applied    = sc.asset_overrides_applied;

    // Update Phase 5 Core Engine telemetry
    sc.phase5_stats.vbuffer_active           = (use_vbuffer && vbuf_draws > 0u) ? 1u : 0u;
    sc.phase5_stats.vbuffer_draws            = vbuf_draws;
    sc.phase5_stats.retained_entities_active = active_retained_count;
    sc.phase5_stats.retained_delta_updates   = sc.retained_delta_updates_acc;
    sc.phase5_stats.parallel_encode_active   = use_parallel_prep ? 1u : 0u;
    sc.phase5_stats.meshlet_cache_hits       = sc.meshlet_cache_hits.load(std::memory_order_relaxed);
    sc.phase5_stats.meshlet_cache_misses     = sc.meshlet_cache_misses.load(std::memory_order_relaxed);
    sc.phase5_stats.meshlet_cache_writes     = sc.meshlet_cache_writes.load(std::memory_order_relaxed);
    sc.phase5_stats.bindless_evictions       = sc.bindless_evictions_total;

    // Update Phase 6 non-readback telemetry fields
    sc.phase6_stats.cluster_lod_active         = (use_cluster_lod && use_meshlets) ? 1u : 0u;
    sc.phase6_stats.cluster_lod_meshes         = sc.lod_dag_meshes;
    sc.phase6_stats.cluster_lod_total_clusters = sc.lod_dag_total_clusters;
    sc.phase6_stats.hdr_display_supported      = ctx.caps.hdr_supported;
    sc.phase6_stats.hdr_active_mode            = ctx.surface_hdr_mode;
    sc.phase6_stats.hdr_output_max_nits        = ctx.caps.hdr_max_nits;
    sc.phase6_stats.hdr_output_min_nits        = ctx.hdr_output_min_nits;

    // Update Phase 11 GPU Hyper-Throughput telemetry
    {
        uint32_t p_act = 0u, p_hits = 0u, p_miss = 0u, p_kb = 0u;
        query_pso_cache_stats(ctx, p_act, p_hits, p_miss, p_kb);
        sc.phase11_stats.pso_cache_active     = p_act;
        sc.phase11_stats.pso_cache_hits       = p_hits;
        sc.phase11_stats.pso_cache_misses     = p_miss;
        sc.phase11_stats.pso_cache_kb         = p_kb;
        sc.phase11_stats.pso_init_us          = ctx.pso_init_us;
        sc.phase11_stats.mdi_active           = ((mdi_vbuf_calls + mdi_meshlet_calls + sc.phase11_stats.mdi_vsm_calls) > 0u) ? 1u : 0u;
        sc.phase11_stats.mdi_vbuf_calls       = mdi_vbuf_calls;
        sc.phase11_stats.mdi_vbuf_buckets     = mdi_meshes_batched;
        sc.phase11_stats.mdi_opaque_calls     = mdi_meshlet_calls;
        sc.phase11_stats.async_gtao_active    = async_gtao_submitted ? 1u : 0u;
        sc.phase11_stats.vrs_tier             = ctx.vrs_tier;
        sc.phase11_stats.vrs_active           = use_vrs ? 1u : 0u;
        sc.phase11_stats.drs_active           = (sc.phase11_cfg.drs_target_fps > 0u && use_temporal) ? 1u : 0u;
        sc.phase11_stats.drs_current_scale    = sc.drs_scale_curr;
    }

    return draw_calls;
}

} // namespace

bool init_foliage_stamp_map(RhiContext &ctx) {
    if (!ctx.scene) return false;
    auto &sc = *ctx.scene;
    nvrhi::TextureDesc td;
    td.width = SceneState::kFoliageStampRes;
    td.height = SceneState::kFoliageStampRes;
    td.format = nvrhi::Format::RGBA16_FLOAT;
    td.isShaderResource = true;
    td.isUAV = true;
    td.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
    td.debugName = "FoliageStampMap0";
    sc.foliage_stamp_tex[0] = ctx.device->createTexture(td);
    td.debugName = "FoliageStampMap1";
    sc.foliage_stamp_tex[1] = ctx.device->createTexture(td);
    if (!sc.foliage_stamp_tex[0] || !sc.foliage_stamp_tex[1]) return false;

    nvrhi::BufferDesc bd;
    bd.byteSize = static_cast<uint64_t>(TR_RHI_MAX_FOLIAGE_STAMPS) * sizeof(TrRhiFoliageStamp);
    bd.structStride = sizeof(TrRhiFoliageStamp);
    bd.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
    bd.debugName = "FoliageStampsSB";
    sc.foliage_stamp_buf = ctx.device->createBuffer(bd);
    if (!sc.foliage_stamp_buf) return false;

    sc.cs_foliage_stamps = create_dual_shader(
        ctx, nvrhi::ShaderType::Compute, "cs_foliage_stamp_update",
        g_foliage_stamps_cs, sizeof(g_foliage_stamps_cs),
        g_foliage_stamps_cs_spv, sizeof(g_foliage_stamps_cs_spv));
    if (!sc.cs_foliage_stamps) return false;

    nvrhi::BindingLayoutDesc ld;
    ld.setVisibility(nvrhi::ShaderType::Compute)
      .addItem(nvrhi::BindingLayoutItem::PushConstants(0, 32u))
      .addItem(nvrhi::BindingLayoutItem::Texture_SRV(0))
      .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1))
      .addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
    sc.bl_foliage_stamps = ctx.device->createBindingLayout(ld);
    if (!sc.bl_foliage_stamps) return false;

    sc.bs_foliage_stamps[0] = ctx.device->createBindingSet(
        nvrhi::BindingSetDesc()
            .addItem(nvrhi::BindingSetItem::PushConstants(0, 32u))
            .addItem(nvrhi::BindingSetItem::Texture_SRV(0, sc.foliage_stamp_tex[1]))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sc.foliage_stamp_buf))
            .addItem(nvrhi::BindingSetItem::Texture_UAV(0, sc.foliage_stamp_tex[0])),
        sc.bl_foliage_stamps);
    if (!sc.bs_foliage_stamps[0]) return false;

    sc.pso_foliage_stamps = ctx.device->createComputePipeline(
        nvrhi::ComputePipelineDesc()
            .setComputeShader(sc.cs_foliage_stamps)
            .addBindingLayout(sc.bl_foliage_stamps));
    if (!sc.pso_foliage_stamps) return false;

    auto *cmd = sc.upload_cmd.Get();
    cmd->open();
    cmd->clearTextureFloat(sc.foliage_stamp_tex[0], nvrhi::AllSubresources, nvrhi::Color(0.0f));
    cmd->clearTextureFloat(sc.foliage_stamp_tex[1], nvrhi::AllSubresources, nvrhi::Color(0.0f));
    cmd->close();
    ctx.device->executeCommandList(cmd);
    ctx.device->waitForIdle();
    sc.foliage_stamps_reset = true;
    return true;
}

void encode_foliage_stamp_pass(RhiContext &ctx, nvrhi::ICommandList *cmd) {
    if (!ctx.scene || !cmd) return;
    auto &sc = *ctx.scene;
    if (!sc.pso_foliage_stamps || !sc.bs_foliage_stamps[0] || !sc.foliage_stamp_tex[0] || !sc.foliage_stamp_tex[1]) return;

    const uint32_t stamp_n = static_cast<uint32_t>(std::min<size_t>(sc.staged_foliage_stamps.size(), TR_RHI_MAX_FOLIAGE_STAMPS));
    if (sc.foliage_stamps_dirty && stamp_n > 0u) {
        cmd->writeBuffer(sc.foliage_stamp_buf, sc.staged_foliage_stamps.data(), static_cast<size_t>(stamp_n) * sizeof(TrRhiFoliageStamp));
        sc.foliage_stamps_dirty = false;
    }

    // Copy canonical [0] -> prev snapshot [1], then update [0] in-place so bl_scene t20 never churns
    cmd->copyTexture(sc.foliage_stamp_tex[1], nvrhi::TextureSlice(), sc.foliage_stamp_tex[0], nvrhi::TextureSlice());

    struct alignas(16) FoliageStampPushCpu {
        float world_bounds[4];
        uint32_t meta[4];
    };
    FoliageStampPushCpu push = {};
    push.world_bounds[0] = sc.foliage_world_min_x;
    push.world_bounds[1] = sc.foliage_world_min_z;
    push.world_bounds[2] = std::max(sc.foliage_world_span, 1.0f);
    push.world_bounds[3] = std::clamp(sc.foliage_dt_sec, 0.001f, 0.10f);
    push.meta[0] = stamp_n;
    push.meta[1] = sc.foliage_stamps_reset ? 1u : 0u;
    push.meta[2] = SceneState::kFoliageStampRes;
    push.meta[3] = 0u;

    nvrhi::ComputeState cs;
    cs.pipeline = sc.pso_foliage_stamps;
    cs.bindings = { sc.bs_foliage_stamps[0] };
    cmd->setComputeState(cs);
    cmd->setPushConstants(&push, sizeof(push));
    const uint32_t tg = (SceneState::kFoliageStampRes + 7u) / 8u;
    cmd->dispatch(tg, tg, 1u);

    sc.foliage_stamps_reset = false;
    sc.nextgen_stats.foliage_stamps_active = 1u;
    sc.nextgen_stats.foliage_stamp_count   = stamp_n;
}

nvrhi::ITexture *get_active_foliage_stamp_tex(const SceneState &sc) {
    return sc.foliage_stamp_tex[0].Get();
}

// ============================================================================
// Phase 7: 1024x1024 RGBA16F GPU Terrain Crater Map & 1,024-Slot Battle-Scar Ring
// ============================================================================

bool init_phase7_destruction(RhiContext &ctx) {
    auto &sc = *ctx.scene;
    nvrhi::TextureDesc td;
    td.width = TR_RHI_CRATER_MAP_RES;
    td.height = TR_RHI_CRATER_MAP_RES;
    td.format = nvrhi::Format::RGBA16_FLOAT;
    td.isUAV = true;
    td.keepInitialState = true;
    td.initialState = nvrhi::ResourceStates::ShaderResource;
    td.debugName = "TerrainCraterMap_0";
    sc.terrain_crater_tex[0] = ctx.device->createTexture(td);
    td.debugName = "TerrainCraterMap_1";
    sc.terrain_crater_tex[1] = ctx.device->createTexture(td);
    if (!sc.terrain_crater_tex[0] || !sc.terrain_crater_tex[1]) return false;

    nvrhi::BufferDesc cbd;
    cbd.byteSize = static_cast<uint64_t>(TR_RHI_MAX_CRATER_STAMP_BATCH) * sizeof(TrRhiTerrainCrater);
    cbd.structStride = sizeof(TrRhiTerrainCrater);
    cbd.keepInitialState = true;
    cbd.initialState = nvrhi::ResourceStates::ShaderResource;
    cbd.debugName = "TerrainCraterBatchBuf";
    sc.terrain_crater_buf = ctx.device->createBuffer(cbd);
    if (!sc.terrain_crater_buf) return false;

    nvrhi::BufferDesc sbd;
    sbd.byteSize = static_cast<uint64_t>(TR_RHI_MAX_BATTLE_SCARS) * sizeof(TrRhiBattleScar);
    sbd.structStride = sizeof(TrRhiBattleScar);
    sbd.keepInitialState = true;
    sbd.initialState = nvrhi::ResourceStates::ShaderResource;
    sbd.debugName = "BattleScarRingBuf";
    sc.battle_scar_buf = ctx.device->createBuffer(sbd);
    if (!sc.battle_scar_buf) return false;

    sc.cs_crater_stamp = create_dual_shader(
        ctx, nvrhi::ShaderType::Compute, "cs_crater_stamp",
        g_crater_stamp_cs, sizeof(g_crater_stamp_cs),
        g_crater_stamp_cs_spv, sizeof(g_crater_stamp_cs_spv));
    if (!sc.cs_crater_stamp) return false;

    nvrhi::BindingLayoutDesc ld;
    ld.visibility = nvrhi::ShaderType::Compute;
    ld.addItem(nvrhi::BindingLayoutItem::PushConstants(0, 32u));
    ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(0));
    ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1));
    ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
    sc.bl_crater_stamp = ctx.device->createBindingLayout(ld);
    if (!sc.bl_crater_stamp) return false;

    sc.bs_crater_stamp = ctx.device->createBindingSet(
        nvrhi::BindingSetDesc()
            .addItem(nvrhi::BindingSetItem::PushConstants(0, 32u))
            .addItem(nvrhi::BindingSetItem::Texture_SRV(0, sc.terrain_crater_tex[1]))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sc.terrain_crater_buf))
            .addItem(nvrhi::BindingSetItem::Texture_UAV(0, sc.terrain_crater_tex[0])),
        sc.bl_crater_stamp);
    if (!sc.bs_crater_stamp) return false;

    sc.pso_crater_stamp = ctx.device->createComputePipeline(
        nvrhi::ComputePipelineDesc()
            .setComputeShader(sc.cs_crater_stamp)
            .addBindingLayout(sc.bl_crater_stamp));
    if (!sc.pso_crater_stamp) return false;

    auto *cmd = begin_upload_cmd(ctx);
    cmd->clearTextureFloat(sc.terrain_crater_tex[0], nvrhi::AllSubresources, nvrhi::Color(0.0f));
    cmd->clearTextureFloat(sc.terrain_crater_tex[1], nvrhi::AllSubresources, nvrhi::Color(0.0f));
    end_upload_cmd(ctx);
    sc.crater_map_reset = false;
    return true;
}

void encode_phase7_destruction_pass(RhiContext &ctx, nvrhi::ICommandList *cmd) {
    auto &sc = *ctx.scene;
    if (!cmd) return;

    // 1. Upload dirty Deferred Battle-Scar Decal Ring entries (zero cost when unchanged!)
    if (sc.battle_scars_dirty && sc.battle_scar_buf) {
        if (!sc.battle_scars_ring.empty()) {
            const size_t n = std::min<size_t>(sc.battle_scars_ring.size(), TR_RHI_MAX_BATTLE_SCARS);
            cmd->writeBuffer(sc.battle_scar_buf, sc.battle_scars_ring.data(), n * sizeof(TrRhiBattleScar));
        }
        sc.battle_scars_dirty = false;
    }
    sc.phase7_stats.battle_scars_active = (sc.phase7_cfg.battle_scars_enabled != 0u && !sc.battle_scars_ring.empty()) ? 1u : 0u;
    sc.phase7_stats.battle_scars_count  = static_cast<uint32_t>(sc.battle_scars_ring.size());

    // 2. Dispatch GPU 1024x1024 Crater Stamp Compute ONLY on reset or when new craters arrive (zero idle GPU cost!)
    sc.phase7_stats.crater_map_active  = (sc.phase7_cfg.crater_map_enabled != 0u && sc.crater_map_configured) ? 1u : 0u;
    sc.phase7_stats.crater_world_min_x = sc.crater_world_min_x;
    sc.phase7_stats.crater_world_min_z = sc.crater_world_min_z;
    sc.phase7_stats.crater_world_span  = sc.crater_world_span;

    if (!sc.pso_crater_stamp || !sc.bs_crater_stamp || !sc.terrain_crater_tex[0] || !sc.terrain_crater_tex[1]) {
        return;
    }
    const bool need_reset = sc.crater_map_reset;
    const uint32_t batch_n = static_cast<uint32_t>(std::min<size_t>(sc.pending_craters.size(), TR_RHI_MAX_CRATER_STAMP_BATCH));
    if (!need_reset && batch_n == 0u) return;

    const uint64_t t0 = now_us();
    if (batch_n > 0u) {
        cmd->writeBuffer(sc.terrain_crater_buf, sc.pending_craters.data(), static_cast<size_t>(batch_n) * sizeof(TrRhiTerrainCrater));
        sc.pending_craters.erase(sc.pending_craters.begin(), sc.pending_craters.begin() + batch_n);
    }
    cmd->copyTexture(sc.terrain_crater_tex[1], nvrhi::TextureSlice(), sc.terrain_crater_tex[0], nvrhi::TextureSlice());

    struct alignas(16) CraterPushCpu {
        float    bounds[4];
        uint32_t meta[4];
    };
    CraterPushCpu push = {};
    push.bounds[0] = sc.crater_world_min_x;
    push.bounds[1] = sc.crater_world_min_z;
    push.bounds[2] = std::max(sc.crater_world_span, 1.0f);
    push.bounds[3] = static_cast<float>(TR_RHI_CRATER_MAP_RES);
    push.meta[0]   = batch_n;
    push.meta[1]   = need_reset ? 1u : 0u;
    push.meta[2]   = 0u;
    push.meta[3]   = 0u;

    nvrhi::ComputeState cs;
    cs.pipeline = sc.pso_crater_stamp;
    cs.bindings = { sc.bs_crater_stamp };
    cmd->setComputeState(cs);
    cmd->setPushConstants(&push, sizeof(push));
    const uint32_t tg = (TR_RHI_CRATER_MAP_RES + 7u) / 8u;
    cmd->dispatch(tg, tg, 1u);

    sc.crater_map_reset = false;
    sc.phase7_stats.crater_pass_us = static_cast<uint32_t>(now_us() - t0);
}

nvrhi::ITexture *get_phase7_crater_tex(const SceneState &sc) {
    return sc.terrain_crater_tex[0].Get();
}

nvrhi::IBuffer *get_phase7_battle_scar_buf(const SceneState &sc) {
    return sc.battle_scar_buf.Get();
}

bool rebuild_scene_surface_pipeline(RhiContext &ctx) {
    if (!ctx.scene || ctx.swapchain_fbs.empty()) return true;
    const auto &fbi = ctx.swapchain_fbs[0]->getFramebufferInfo();
    ctx.scene->pso_post_surface      = build_post_pipeline(ctx, fbi);
    ctx.scene->pso_overlay_surface   = build_overlay_pipeline(ctx, fbi);
    ctx.scene->pso_ui_vector_surface = build_ui_vector_pipeline(ctx, fbi);
    return ctx.scene->pso_post_surface != nullptr &&
           ctx.scene->pso_overlay_surface != nullptr &&
           ctx.scene->pso_ui_vector_surface != nullptr;
}

void release_scene_surface_pipeline(RhiContext &ctx) {
    if (ctx.scene) {
        ctx.scene->pso_post_surface      = nullptr;
        ctx.scene->pso_overlay_surface   = nullptr;
        ctx.scene->pso_ui_vector_surface = nullptr;
    }
}

bool rebuild_scene_resolution_targets(
    RhiContext &ctx,
    uint32_t render_w,
    uint32_t render_h,
    uint32_t display_w,
    uint32_t display_h)
{
    if (!ctx.scene || render_w == 0u || render_h == 0u || display_w == 0u || display_h == 0u) return false;
    auto &sc = *ctx.scene;
    if (ctx.device) ctx.device->waitForIdle();

    sc.render_w  = render_w;
    sc.render_h  = render_h;
    sc.display_w = display_w;
    sc.display_h = display_h;
    ctx.width    = display_w;
    ctx.height   = display_h;

    sc.gtao_w = std::max(render_w / 2u, 1u);
    sc.gtao_h = std::max(render_h / 2u, 1u);

    uint32_t bw = std::max(display_w / 2u, 1u);
    uint32_t bh = std::max(display_h / 2u, 1u);
    for (int i = 0; i < 4; ++i) {
        sc.bloom_w[i] = bw;
        sc.bloom_h[i] = bh;
        bw = std::max(bw / 2u, 1u);
        bh = std::max(bh / 2u, 1u);
    }

    sc.hiz_w = std::max(render_w / 2u, 1u);
    sc.hiz_h = std::max(render_h / 2u, 1u);
    sc.hiz_mips = 1u;
    while (sc.hiz_mips < kMaxHizMips && ((sc.hiz_w >> sc.hiz_mips) > 0u || (sc.hiz_h >> sc.hiz_mips) > 0u)) {
        ++sc.hiz_mips;
    }
    sc.hiz_prev_valid = false;
    sc.temporal_reset_pending = true;
    sc.taa_history_idx = 0u;

    // 1. Main Render-Res MRT: HDR (RGBA16F) + Motion Vectors (RG16F) + Reactive Mask (R8_UNORM) + Depth (D32)
    {
        nvrhi::TextureDesc hd;
        hd.width = render_w; hd.height = render_h;
        hd.format = nvrhi::Format::RGBA16_FLOAT;
        hd.isRenderTarget = true; hd.isShaderResource = true; hd.isUAV = true;
        hd.setClearValue(nvrhi::Color(0.015f, 0.025f, 0.055f, 1.0f));
        hd.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        hd.debugName = "MainHDR";
        sc.hdr_tex = ctx.device->createTexture(hd);

        nvrhi::TextureDesc md;
        md.width = render_w; md.height = render_h;
        md.format = nvrhi::Format::RG16_FLOAT;
        md.isRenderTarget = true; md.isShaderResource = true; md.isUAV = true;
        md.setClearValue(nvrhi::Color(0.0f, 0.0f, 0.0f, 0.0f));
        md.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        md.debugName = "MotionVectorsRG16F";
        sc.motion_tex = ctx.device->createTexture(md);

        nvrhi::TextureDesc rd;
        rd.width = render_w; rd.height = render_h;
        rd.format = nvrhi::Format::R8_UNORM;
        rd.isRenderTarget = true; rd.isShaderResource = true; rd.isUAV = true;
        rd.setClearValue(nvrhi::Color(0.0f, 0.0f, 0.0f, 0.0f));
        rd.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        rd.debugName = "ReactiveMaskR8";
        sc.reactive_tex = ctx.device->createTexture(rd);

        nvrhi::TextureDesc gnd;
        gnd.width = render_w; gnd.height = render_h;
        gnd.format = nvrhi::Format::RGBA16_FLOAT;
        gnd.isRenderTarget = true; gnd.isShaderResource = true; gnd.isUAV = true;
        gnd.setClearValue(nvrhi::Color(0.0f, 0.0f, 1.0f, 0.0f));
        gnd.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        gnd.debugName = "GBufNormalRoughMetal";
        sc.gbuf_nrm_tex = ctx.device->createTexture(gnd);

        nvrhi::TextureDesc vbd;
        vbd.width = render_w; vbd.height = render_h;
        vbd.format = nvrhi::Format::RG32_UINT;
        vbd.isRenderTarget = true; vbd.isShaderResource = true;
        vbd.setClearValue(nvrhi::Color(0.0f, 0.0f, 0.0f, 0.0f));
        vbd.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        vbd.debugName = "VisibilityBufferRG32U";
        sc.vbuf_tex = ctx.device->createTexture(vbd);

        nvrhi::TextureDesc ldd;
        ldd.width = render_w; ldd.height = render_h;
        ldd.format = nvrhi::Format::R32_FLOAT;
        ldd.isShaderResource = true; ldd.isUAV = true;
        ldd.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        ldd.debugName = "LinearDepthR32F";
        sc.linear_depth_tex = ctx.device->createTexture(ldd);

        nvrhi::TextureDesc dd;
        dd.width = render_w; dd.height = render_h;
        dd.format = nvrhi::Format::D32;
        dd.isRenderTarget = true; dd.isShaderResource = true; dd.isTypeless = true;
        dd.setClearValue(nvrhi::Color(1.0f, 0.0f, 0.0f, 0.0f));
        dd.enableAutomaticStateTracking(nvrhi::ResourceStates::DepthWrite);
        dd.debugName = "MainDepth32";
        sc.depth_tex = ctx.device->createTexture(dd);

        if (!sc.hdr_tex || !sc.motion_tex || !sc.reactive_tex || !sc.gbuf_nrm_tex || !sc.vbuf_tex || !sc.linear_depth_tex || !sc.depth_tex) return false;
        nvrhi::FramebufferDesc fbd;
        fbd.addColorAttachment(sc.hdr_tex)
           .addColorAttachment(sc.motion_tex)
           .addColorAttachment(sc.reactive_tex)
           .addColorAttachment(sc.gbuf_nrm_tex)
           .setDepthAttachment(sc.depth_tex);
        sc.hdr_fb = ctx.device->createFramebuffer(fbd);
        if (!sc.hdr_fb) return false;

        nvrhi::FramebufferDesc vfbd;
        vfbd.addColorAttachment(sc.vbuf_tex)
            .setDepthAttachment(sc.depth_tex);
        sc.vbuf_fb = ctx.device->createFramebuffer(vfbd);
        if (!sc.vbuf_fb) return false;

        // Phase 11.4: Tier-2 Hardware Variable Rate Shading (VRS) Rate Image & HDR Framebuffer
        sc.vrs_rate_tex = nullptr;
        sc.hdr_fb_vrs = nullptr;
        sc.vrs_img_w = 0u;
        sc.vrs_img_h = 0u;
        if (ctx.vrs_tier >= 2u) {
            const uint32_t ts = std::max(ctx.vrs_tile_size, 8u);
            sc.vrs_img_w = (render_w + ts - 1u) / ts;
            sc.vrs_img_h = (render_h + ts - 1u) / ts;
            nvrhi::TextureDesc vrsd;
            vrsd.width = sc.vrs_img_w;
            vrsd.height = sc.vrs_img_h;
            vrsd.format = nvrhi::Format::R8_UINT;
            vrsd.isUAV = true;
            vrsd.isShadingRateSurface = true;
            vrsd.enableAutomaticStateTracking(nvrhi::ResourceStates::ShadingRateSurface);
            vrsd.debugName = "Phase11_VrsRateImage";
            sc.vrs_rate_tex = ctx.device->createTexture(vrsd);
            if (sc.vrs_rate_tex) {
                nvrhi::FramebufferDesc vfbd_vrs = fbd;
                vfbd_vrs.setShadingRateAttachment(sc.vrs_rate_tex);
                sc.hdr_fb_vrs = ctx.device->createFramebuffer(vfbd_vrs);
            }
        }
    }

    // 2. Display-Res Upscaled HDR + Ping-Pong TAAU History + Hi-Z + GTAO + Bloom + Offscreen LDR
    auto make_uav_2d = [&](uint32_t w, uint32_t h, const char *name) {
        nvrhi::TextureDesc td;
        td.width = w; td.height = h;
        td.format = nvrhi::Format::RGBA16_FLOAT;
        td.isShaderResource = true; td.isUAV = true;
        td.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        td.debugName = name;
        return ctx.device->createTexture(td);
    };
    sc.upscaled_hdr_tex   = make_uav_2d(display_w, display_h, "UpscaledHDR");
    sc.taa_history_tex[0] = make_uav_2d(display_w, display_h, "TaaHistory0");
    sc.taa_history_tex[1] = make_uav_2d(display_w, display_h, "TaaHistory1");
    if (!sc.upscaled_hdr_tex || !sc.taa_history_tex[0] || !sc.taa_history_tex[1]) return false;

    {
        nvrhi::TextureDesc hzd;
        hzd.width = sc.hiz_w; hzd.height = sc.hiz_h;
        hzd.mipLevels = sc.hiz_mips;
        hzd.format = nvrhi::Format::R32_FLOAT;
        hzd.isShaderResource = true; hzd.isUAV = true;
        // Phase 11.4: NonPixelShaderResource so Async Compute GTAO reads mip 0 with zero invalid barriers!
        hzd.enableAutomaticStateTracking(nvrhi::ResourceStates::NonPixelShaderResource);
        hzd.debugName = "HiZPyramid";
        sc.hiz_tex = ctx.device->createTexture(hzd);
        if (!sc.hiz_tex) return false;
    }

    auto make_async_uav_2d = [&](uint32_t w, uint32_t h, const char *name) {
        nvrhi::TextureDesc td;
        td.width = w; td.height = h;
        td.format = nvrhi::Format::RGBA16_FLOAT;
        td.isShaderResource = true; td.isUAV = true;
        td.enableAutomaticStateTracking(nvrhi::ResourceStates::NonPixelShaderResource);
        td.debugName = name;
        return ctx.device->createTexture(td);
    };
    sc.gtao_raw_tex  = make_async_uav_2d(sc.gtao_w, sc.gtao_h, "GtaoRaw");
    sc.gtao_blur_tex = make_async_uav_2d(sc.gtao_w, sc.gtao_h, "GtaoBlur");
    if (!sc.gtao_raw_tex || !sc.gtao_blur_tex) return false;
    for (int i = 0; i < 4; ++i) {
        sc.bloom_down_tex[i] = make_uav_2d(sc.bloom_w[i], sc.bloom_h[i], "BloomDown");
        if (!sc.bloom_down_tex[i]) return false;
    }
    for (int i = 0; i < 3; ++i) {
        sc.bloom_up_tex[i] = make_uav_2d(sc.bloom_w[i], sc.bloom_h[i], "BloomUp");
        if (!sc.bloom_up_tex[i]) return false;
    }

    {
        nvrhi::TextureDesc ld;
        ld.width = display_w; ld.height = display_h;
        ld.format = nvrhi::Format::SRGBA8_UNORM;
        ld.isRenderTarget = true; ld.isShaderResource = true;
        ld.setClearValue(nvrhi::Color(0.0f, 0.0f, 0.0f, 1.0f));
        ld.enableAutomaticStateTracking(nvrhi::ResourceStates::RenderTarget);
        ld.debugName = "OffscreenLDR_SRGB";
        sc.ldr_tex = ctx.device->createTexture(ld);

        nvrhi::FramebufferDesc fbd;
        fbd.addColorAttachment(sc.ldr_tex);
        sc.ldr_fb = ctx.device->createFramebuffer(fbd);

        nvrhi::TextureDesc st;
        st.width = display_w; st.height = display_h;
        st.format = nvrhi::Format::SRGBA8_UNORM;
        st.debugName = "OffscreenLDR_Staging";
        sc.ldr_staging = ctx.device->createStagingTexture(st, nvrhi::CpuAccessMode::Read);
        if (!sc.ldr_tex || !sc.ldr_fb || !sc.ldr_staging) return false;
    }

    // 3. Ensure Hi-Z CBs exist & initialize Bloom/Hi-Z CBs and clean textures
    for (uint32_t m = 0u; m < sc.hiz_mips; ++m) {
        if (!sc.hiz_cbs[m]) {
            nvrhi::BufferDesc bd;
            bd.byteSize = sizeof(GpuHizParams);
            bd.isConstantBuffer = true;
            bd.enableAutomaticStateTracking(nvrhi::ResourceStates::ConstantBuffer);
            bd.debugName = "HizCB";
            sc.hiz_cbs[m] = ctx.device->createBuffer(bd);
            if (!sc.hiz_cbs[m]) return false;
        }
    }
    {
        uint32_t src_ws[7] = { display_w,  sc.bloom_w[0], sc.bloom_w[1], sc.bloom_w[2], sc.bloom_w[3], sc.bloom_w[2], sc.bloom_w[1] };
        uint32_t src_hs[7] = { display_h, sc.bloom_h[0], sc.bloom_h[1], sc.bloom_h[2], sc.bloom_h[3], sc.bloom_h[2], sc.bloom_h[1] };
        uint32_t dst_ws[7] = { sc.bloom_w[0], sc.bloom_w[1], sc.bloom_w[2], sc.bloom_w[3], sc.bloom_w[2], sc.bloom_w[1], sc.bloom_w[0] };
        uint32_t dst_hs[7] = { sc.bloom_h[0], sc.bloom_h[1], sc.bloom_h[2], sc.bloom_h[3], sc.bloom_h[2], sc.bloom_h[1], sc.bloom_h[0] };
        uint32_t modes[7]  = { 0u, 1u, 1u, 1u, 2u, 2u, 2u };

        flush_upload_batch(ctx);
        auto &cmd = sc.upload_cmd;
        cmd->open();
        for (int s = 0; s < 7; ++s) {
            GpuBloomParams bp = {};
            bp.inv_src_w = 1.0f / static_cast<float>(src_ws[s]);
            bp.inv_src_h = 1.0f / static_cast<float>(src_hs[s]);
            bp.threshold = 1.15f;
            bp.knee = 0.45f;
            bp.dst_w = dst_ws[s];
            bp.dst_h = dst_hs[s];
            bp.mode = modes[s];
            cmd->writeBuffer(sc.bloom_cbs[s], &bp, sizeof(bp));
        }
        for (uint32_t m = 0u; m < sc.hiz_mips; ++m) {
            GpuHizParams hp = {};
            hp.src_w = (m == 0u) ? render_w : std::max(sc.hiz_w >> (m - 1u), 1u);
            hp.src_h = (m == 0u) ? render_h : std::max(sc.hiz_h >> (m - 1u), 1u);
            hp.dst_w = std::max(sc.hiz_w >> m, 1u);
            hp.dst_h = std::max(sc.hiz_h >> m, 1u);
            cmd->writeBuffer(sc.hiz_cbs[m], &hp, sizeof(hp));
        }
        cmd->clearTextureFloat(sc.hiz_tex,            nvrhi::AllSubresources, nvrhi::Color(1.0f, 1.0f, 1.0f, 1.0f));
        cmd->clearTextureFloat(sc.gtao_raw_tex,       nvrhi::AllSubresources, nvrhi::Color(1.0f, 1000.0f, 0.0f, 1.0f));
        cmd->clearTextureFloat(sc.gtao_blur_tex,      nvrhi::AllSubresources, nvrhi::Color(1.0f, 1000.0f, 0.0f, 1.0f));
        cmd->clearTextureFloat(sc.bloom_up_tex[0],    nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 1.0f));
        cmd->clearTextureFloat(sc.upscaled_hdr_tex,   nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 1.0f));
        cmd->clearTextureFloat(sc.taa_history_tex[0], nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 1.0f));
        cmd->clearTextureFloat(sc.taa_history_tex[1], nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 1.0f));
        cmd->clearTextureFloat(sc.linear_depth_tex,   nvrhi::AllSubresources, nvrhi::Color(360.0f, 0.0f, 0.0f, 0.0f));
        cmd->clearTextureUInt(sc.vbuf_tex,            nvrhi::AllSubresources, 0u);
        if (sc.vrs_rate_tex) {
            cmd->clearTextureUInt(sc.vrs_rate_tex,    nvrhi::AllSubresources, 0u);
        }
        cmd->close();
        ctx.device->executeCommandList(cmd);
        ctx.device->waitForIdle();
    }

    // 4. Rebuild Resolution-Dependent Binding Sets (when layouts already exist)
    if (sc.bl_cull && sc.bl_cull_pass2) {
        nvrhi::BindingSetDesc bd1;
        bd1.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd1.addItem(nvrhi::BindingSetItem::ConstantBuffer(1, sc.cull_cb));
        bd1.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.instance_buf));
        bd1.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sc.cull_mesh_meta_buf));
        bd1.addItem(nvrhi::BindingSetItem::Texture_SRV(2, sc.hiz_tex));
        bd1.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, sc.visible_idx_buf));
        bd1.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(1, sc.indirect_buf));
        bd1.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(2, sc.occluded_idx_buf));
        bd1.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(3, sc.occluded_count_buf));
        bd1.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(4, sc.meshlet_indirect_buf));
        sc.bs_cull = ctx.device->createBindingSet(bd1, sc.bl_cull);

        nvrhi::BindingSetDesc bd2;
        bd2.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd2.addItem(nvrhi::BindingSetItem::ConstantBuffer(1, sc.cull_cb_pass2));
        bd2.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.instance_buf));
        bd2.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sc.cull_mesh_meta_buf));
        bd2.addItem(nvrhi::BindingSetItem::Texture_SRV(2, sc.hiz_tex));
        bd2.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(3, sc.occluded_idx_buf));
        bd2.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(4, sc.occluded_count_buf));
        bd2.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, sc.visible_idx_pass2_buf));
        bd2.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(1, sc.indirect_pass2_buf));
        bd2.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(4, sc.meshlet_indirect_pass2_buf));
        sc.bs_cull_pass2 = ctx.device->createBindingSet(bd2, sc.bl_cull_pass2);
    }
    if (sc.bl_hiz) {
        for (uint32_t m = 0u; m < sc.hiz_mips; ++m) {
            nvrhi::BindingSetDesc bd;
            bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.hiz_cbs[m]));
            if (m == 0u) {
                bd.addItem(nvrhi::BindingSetItem::Texture_SRV(0, sc.depth_tex, depth_srv_format(ctx)));
            } else {
                bd.addItem(nvrhi::BindingSetItem::Texture_SRV(
                    0, sc.hiz_tex, nvrhi::Format::R32_FLOAT,
                    nvrhi::TextureSubresourceSet(m - 1u, 1u, 0u, 1u)));
            }
            bd.addItem(nvrhi::BindingSetItem::Texture_UAV(
                0, sc.hiz_tex, nvrhi::Format::R32_FLOAT,
                nvrhi::TextureSubresourceSet(m, 1u, 0u, 1u)));
            sc.bs_hiz[m] = ctx.device->createBindingSet(bd, sc.bl_hiz);
            if (!sc.bs_hiz[m]) return false;
        }
    }
    if (sc.bl_gtao && sc.bl_gtao_blur) {
        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(0, sc.depth_tex, depth_srv_format(ctx)));
        bd.addItem(nvrhi::BindingSetItem::Texture_UAV(0, sc.gtao_raw_tex));
        sc.bs_gtao = ctx.device->createBindingSet(bd, sc.bl_gtao);

        nvrhi::BindingSetDesc bda;
        bda.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bda.addItem(nvrhi::BindingSetItem::Texture_SRV(
            0, sc.hiz_tex, nvrhi::Format::R32_FLOAT,
            nvrhi::TextureSubresourceSet(0u, 1u, 0u, 1u)));
        bda.addItem(nvrhi::BindingSetItem::Texture_UAV(0, sc.gtao_raw_tex));
        sc.bs_gtao_async = ctx.device->createBindingSet(bda, sc.bl_gtao);

        nvrhi::BindingSetDesc bd2;
        bd2.addItem(nvrhi::BindingSetItem::Texture_SRV(0, sc.gtao_raw_tex));
        bd2.addItem(nvrhi::BindingSetItem::Texture_UAV(0, sc.gtao_blur_tex));
        sc.bs_gtao_blur = ctx.device->createBindingSet(bd2, sc.bl_gtao_blur);
    }
    if (sc.bl_vrs_rate && sc.vrs_rate_tex && sc.hdr_tex && sc.motion_tex) {
        nvrhi::BindingSetDesc bdv;
        bdv.addItem(nvrhi::BindingSetItem::PushConstants(0, sizeof(VrsPushCpu)));
        bdv.addItem(nvrhi::BindingSetItem::Texture_SRV(0, sc.hdr_tex));
        bdv.addItem(nvrhi::BindingSetItem::Texture_SRV(1, sc.motion_tex));
        bdv.addItem(nvrhi::BindingSetItem::Texture_UAV(0, sc.vrs_rate_tex));
        sc.bs_vrs_rate = ctx.device->createBindingSet(bdv, sc.bl_vrs_rate);
    } else {
        sc.bs_vrs_rate = nullptr;
    }
    if (sc.bl_bloom) {
        auto build_bloom_chain = [&](nvrhi::ITexture *src0, nvrhi::BindingSetHandle out_bs[7]) {
            nvrhi::ITexture *src_t[7] = { src0, sc.bloom_down_tex[0], sc.bloom_down_tex[1], sc.bloom_down_tex[2], sc.bloom_down_tex[3], sc.bloom_up_tex[2], sc.bloom_up_tex[1] };
            nvrhi::ITexture *add_t[7] = { src0, sc.bloom_down_tex[0], sc.bloom_down_tex[1], sc.bloom_down_tex[2], sc.bloom_down_tex[2], sc.bloom_down_tex[1], sc.bloom_down_tex[0] };
            nvrhi::ITexture *dst_t[7] = { sc.bloom_down_tex[0], sc.bloom_down_tex[1], sc.bloom_down_tex[2], sc.bloom_down_tex[3], sc.bloom_up_tex[2], sc.bloom_up_tex[1], sc.bloom_up_tex[0] };
            for (int s = 0; s < 7; ++s) {
                nvrhi::BindingSetDesc bd;
                bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.bloom_cbs[s]));
                bd.addItem(nvrhi::BindingSetItem::Texture_SRV(0, src_t[s]));
                bd.addItem(nvrhi::BindingSetItem::Texture_SRV(1, add_t[s]));
                bd.addItem(nvrhi::BindingSetItem::Sampler(0, sc.lin_sampler));
                bd.addItem(nvrhi::BindingSetItem::Texture_UAV(0, dst_t[s]));
                out_bs[s] = ctx.device->createBindingSet(bd, sc.bl_bloom);
            }
        };
        build_bloom_chain(sc.hdr_tex, sc.bs_bloom);
        build_bloom_chain(sc.upscaled_hdr_tex, sc.bs_bloom_upscaled);
    }
    if (sc.bl_linear_depth) {
        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(1, sc.upscale_cb));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(0, sc.depth_tex, depth_srv_format(ctx)));
        bd.addItem(nvrhi::BindingSetItem::Texture_UAV(0, sc.linear_depth_tex));
        sc.bs_linear_depth = ctx.device->createBindingSet(bd, sc.bl_linear_depth);
    }
    if (sc.bl_taau && sc.bl_rcas) {
        for (uint32_t p = 0u; p < 2u; ++p) {
            uint32_t read_p = p ^ 1u;
            nvrhi::BindingSetDesc bdt;
            bdt.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
            bdt.addItem(nvrhi::BindingSetItem::ConstantBuffer(1, sc.upscale_cb));
            bdt.addItem(nvrhi::BindingSetItem::Texture_SRV(0, sc.hdr_tex));
            bdt.addItem(nvrhi::BindingSetItem::Texture_SRV(1, sc.depth_tex, depth_srv_format(ctx)));
            bdt.addItem(nvrhi::BindingSetItem::Texture_SRV(2, sc.motion_tex));
            bdt.addItem(nvrhi::BindingSetItem::Texture_SRV(3, sc.reactive_tex));
            bdt.addItem(nvrhi::BindingSetItem::Texture_SRV(4, sc.taa_history_tex[read_p]));
            bdt.addItem(nvrhi::BindingSetItem::Sampler(0, sc.lin_sampler));
            bdt.addItem(nvrhi::BindingSetItem::Texture_UAV(0, sc.taa_history_tex[p]));
            sc.bs_taau[p] = ctx.device->createBindingSet(bdt, sc.bl_taau);

            nvrhi::BindingSetDesc bdr;
            bdr.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
            bdr.addItem(nvrhi::BindingSetItem::ConstantBuffer(1, sc.upscale_cb));
            bdr.addItem(nvrhi::BindingSetItem::Texture_SRV(0, sc.taa_history_tex[p]));
            bdr.addItem(nvrhi::BindingSetItem::Texture_UAV(0, sc.upscaled_hdr_tex));
            sc.bs_rcas[p] = ctx.device->createBindingSet(bdr, sc.bl_rcas);
        }
    }
    if (sc.bl_luma_hist) {
        auto build_hist_bs = [&](nvrhi::ITexture *src_hdr) {
            nvrhi::BindingSetDesc bd;
            bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(0, src_hdr));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, sc.auto_exp_hist_buf));
            return ctx.device->createBindingSet(bd, sc.bl_luma_hist);
        };
        sc.bs_luma_hist          = build_hist_bs(sc.hdr_tex);
        sc.bs_luma_hist_upscaled = build_hist_bs(sc.upscaled_hdr_tex);
    }
    if (sc.bl_post) {
        auto build_post_bs = [&](nvrhi::ITexture *src_hdr) {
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
            if (sc.p4) {
                populate_phase4_post_bindings(sc, bd);
            }
            if (sc.p5_rt) {
                populate_phase5_post_bindings(sc, bd);
            }
            return ctx.device->createBindingSet(bd, sc.bl_post);
        };
        sc.bs_post          = build_post_bs(sc.hdr_tex);
        sc.bs_post_upscaled = build_post_bs(sc.upscaled_hdr_tex);
    }
    if (sc.bl_vbuf_shade && sc.p4 && sc.vbuf_tex && sc.foliage_stamp_tex[0]) {
        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.instance_buf));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sc.visible_idx_buf));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(2, sc.lights_buf));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(3, sc.shadow_tex, depth_srv_format(ctx)));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(4, sc.albedo_array));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(6, sc.normal_array));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(7, sc.pbr_albedo_array));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(8, sc.pbr_normal_array));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(9, sc.pbr_aux_array));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(10, sc.env_pmrem));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(11, sc.draw_meta_buf));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(12, sc.prev_instance_buf));
        bd.addItem(nvrhi::BindingSetItem::Sampler(0, sc.shadow_sampler));
        bd.addItem(nvrhi::BindingSetItem::Sampler(1, sc.albedo_sampler));
        bd.addItem(nvrhi::BindingSetItem::Sampler(2, sc.pbr_sampler));
        bd.addItem(nvrhi::BindingSetItem::Sampler(3, sc.pbr_clamp_sampler));
        populate_phase4_scene_bindings(ctx, sc, bd);
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(20, sc.foliage_stamp_tex[0]));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(21, sc.vbuf_tex));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(22, get_phase6_cloud_shadow_tex(sc)));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(23, get_phase7_crater_tex(sc)));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(24, get_phase7_battle_scar_buf(sc)));
        bd.addItem(nvrhi::BindingSetItem::Texture_UAV(0, sc.hdr_tex));
        bd.addItem(nvrhi::BindingSetItem::Texture_UAV(1, sc.motion_tex));
        bd.addItem(nvrhi::BindingSetItem::Texture_UAV(2, sc.reactive_tex));
        bd.addItem(nvrhi::BindingSetItem::Texture_UAV(3, sc.gbuf_nrm_tex));
        sc.bs_vbuf_shade = ctx.device->createBindingSet(bd, sc.bl_vbuf_shade);
        sc.vbuf_shade_bs_dirty = false;
    }
    if (sc.p4 && !rebuild_phase4_resolution_bindings(ctx)) {
        return false;
    }
    if (sc.p5_rt && !rebuild_phase5_rt_resolution_bindings(ctx)) {
        return false;
    }
    if (sc.gpu_vfx && !rebuild_gpu_vfx_resolution_bindings(ctx)) {
        return false;
    }
    if (sc.p6_clouds && !rebuild_phase6_clouds_resolution_bindings(ctx)) {
        return false;
    }
    sc.meshlet_bs_dirty = true;
    return true;
}

bool init_scene_state(RhiContext &ctx, uint32_t instance_cap) {
    ctx.scene = std::make_unique<SceneState>();
    auto &sc = *ctx.scene;
    sc.instance_cap = std::max(instance_cap, 16u);
    sc.render_w = ctx.width;
    sc.render_h = ctx.height;
    sc.display_w = ctx.width;
    sc.display_h = ctx.height;
    sc.hiz_prev_valid = false;
    sc.mesh_shader_ready = false;

    // Default Phase 3 config: Upscaler OFF (bit-exact Phase 1/2 parity until enabled!)
    sc.temporal_cfg.upscaler_mode   = TR_RHI_UPSCALER_OFF;
    sc.temporal_cfg.quality_mode    = TR_RHI_QUALITY_QUALITY;
    sc.temporal_cfg.display_width   = ctx.width;
    sc.temporal_cfg.display_height  = ctx.height;
    sc.temporal_cfg.hdr_mode        = TR_RHI_HDR_OFF;
    sc.temporal_cfg.debug_view      = TR_RHI_DEBUG_NONE;
    sc.temporal_cfg.reflex_mode     = 0u;
    sc.temporal_cfg.reset_history   = 1u;
    sc.temporal_cfg.sharpness       = 0.35f;
    sc.temporal_cfg.hdr_peak_nits   = (ctx.caps.hdr_max_nits > 200.0f) ? ctx.caps.hdr_max_nits : 1000.0f;
    sc.temporal_cfg.hdr_paper_white = 250.0f;
    sc.temporal_cfg.camera_near     = 0.25f;
    sc.temporal_cfg.camera_far      = 360.0f;
    sc.temporal_cfg.camera_fov_y    = 0.86f;
    sc.temporal_cfg.frame_delta_ms  = 16.67f;
    sc.temporal_cfg.exposure_bias   = 1.0f;

    sc.draw_meta_scratch.resize(TR_RHI_MAX_MESHES);
    sc.cull_meta_scratch.resize(TR_RHI_MAX_MESHES);
    sc.indirect_scratch.resize(TR_RHI_MAX_MESHES);
    sc.meshlet_indirect_scratch.resize(TR_RHI_MAX_MESHES);
    sc.prev_models_scratch.resize(static_cast<size_t>(sc.instance_cap) * 16u, 0.0f);
    for (size_t i = 0u; i < sc.instance_cap; ++i) {
        sc.prev_models_scratch[i * 16u + 0u]  = 1.0f;
        sc.prev_models_scratch[i * 16u + 5u]  = 1.0f;
        sc.prev_models_scratch[i * 16u + 10u] = 1.0f;
        sc.prev_models_scratch[i * 16u + 15u] = 1.0f;
    }
    sc.meshes.resize(TR_RHI_MAX_MESHES);
    for (auto &ms : sc.meshes) {
        ms.mat.uv_scale = 1.0f;
        ms.mat.metallic_override = -1.0f;
        ms.mat.roughness_override = -1.0f;
        ms.mat.base_color[0] = 1.0f;
        ms.mat.base_color[1] = 1.0f;
        ms.mat.base_color[2] = 1.0f;
        ms.mat.base_color[3] = 0.0f;
    }

    sc.upload_cmd = ctx.device->createCommandList();
    if (!sc.upload_cmd) return false;

    // Phase 2.2: Pooled Graphics stage command lists (each internally pools D3D12 allocators across frames in flight)
    // + DX12 Async Compute & Copy command lists with right-sized staging chunks (eliminates 3x UploadManager/DxrScratch bloat!)
    {
        nvrhi::CommandListParameters gp1;
        gp1.setQueueType(nvrhi::CommandQueue::Graphics)
           .setUploadChunkSize(4u * 1024u * 1024u)
           .setScratchChunkSize(64u * 1024u);
        nvrhi::CommandListParameters gp2;
        gp2.setQueueType(nvrhi::CommandQueue::Graphics)
           .setUploadChunkSize(2u * 1024u * 1024u)
           .setScratchChunkSize(4u * 1024u * 1024u);
        nvrhi::CommandListParameters gp3;
        gp3.setQueueType(nvrhi::CommandQueue::Graphics)
           .setUploadChunkSize(256u * 1024u)
           .setScratchChunkSize(64u * 1024u);
        sc.frame_cmd_s1 = ctx.device->createCommandList(gp1);
        sc.frame_cmd_s2 = ctx.device->createCommandList(gp2);
        sc.frame_cmd_s3 = ctx.device->createCommandList(gp3);
        if (!sc.frame_cmd_s1 || !sc.frame_cmd_s2 || !sc.frame_cmd_s3) return false;
    }
    sc.async_compute_ready = false;
    sc.async_copy_ready = false;
    if (ctx.caps.backend_id == TR_RHI_BACKEND_D3D12) {
        if (ctx.compute_queue) {
            nvrhi::CommandListParameters cp;
            cp.setQueueType(nvrhi::CommandQueue::Compute)
              .setUploadChunkSize(64u * 1024u)
              .setScratchChunkSize(64u * 1024u);
            sc.async_compute_cmd = ctx.device->createCommandList(cp);
            sc.async_compute_ready = (sc.async_compute_cmd != nullptr);
        }
        if (ctx.copy_queue) {
            nvrhi::CommandListParameters cpy;
            cpy.setQueueType(nvrhi::CommandQueue::Copy)
               .setUploadChunkSize(4u * 1024u * 1024u)
               .setScratchChunkSize(64u * 1024u);
            sc.async_copy_cmd = ctx.device->createCommandList(cpy);
            sc.async_copy_ready = (sc.async_copy_cmd != nullptr);
        }
    }

    // 1. Samplers
    {
        nvrhi::SamplerDesc sd;
        sd.setAllFilters(true).setAllAddressModes(nvrhi::SamplerAddressMode::Clamp);
        sc.lin_sampler = ctx.device->createSampler(sd);

        sd.setReductionType(nvrhi::SamplerReductionType::Comparison);
        sc.shadow_sampler = ctx.device->createSampler(sd);

        nvrhi::SamplerDesc asd;
        asd.setAllFilters(true).setAllAddressModes(nvrhi::SamplerAddressMode::Wrap).setMaxAnisotropy(4.0f);
        sc.albedo_sampler = ctx.device->createSampler(asd);

        nvrhi::SamplerDesc psd;
        psd.setAllFilters(true).setAllAddressModes(nvrhi::SamplerAddressMode::Wrap).setMaxAnisotropy(8.0f);
        sc.pbr_sampler = ctx.device->createSampler(psd);

        psd.setAllAddressModes(nvrhi::SamplerAddressMode::Clamp);
        sc.pbr_clamp_sampler = ctx.device->createSampler(psd);

        nvrhi::SamplerDesc ptsd;
        ptsd.setAllFilters(false).setAllAddressModes(nvrhi::SamplerAddressMode::Clamp);
        sc.point_clamp_sampler = ctx.device->createSampler(ptsd);
    }
    if (!sc.lin_sampler || !sc.shadow_sampler || !sc.albedo_sampler ||
        !sc.pbr_sampler || !sc.pbr_clamp_sampler || !sc.point_clamp_sampler) {
        return false;
    }

    // 2. Legacy BC3 Hardware Texture Arrays + Phase 2 Bindless Heap + Mega-Buffers + Phase 3 Upscaler Discovery
    if (!init_scene_texture_arrays(ctx)) return false;
    if (!init_bindless_heap(ctx)) return false;
    if (!init_mega_mesh_system(ctx)) return false;
    if (!init_upscaler_system(ctx)) return false;

    // 3. Resolution-Independent Targets (CSM Shadow Map + PMREM Cubemap)
    {
        nvrhi::TextureDesc sd;
        sd.width = kShadowMapSize;
        sd.height = kShadowMapSize;
        sd.arraySize = TR_RHI_CSM_CASCADES;
        sd.format = nvrhi::Format::D32;
        sd.dimension = nvrhi::TextureDimension::Texture2DArray;
        sd.isRenderTarget = true;
        sd.isShaderResource = true;
        sd.isTypeless = true;
        sd.setClearValue(nvrhi::Color(1.0f, 0.0f, 0.0f, 0.0f));
        sd.enableAutomaticStateTracking(nvrhi::ResourceStates::NonPixelShaderResource);
        sd.debugName = "ShadowMapCSM";
        sc.shadow_tex = ctx.device->createTexture(sd);
        if (!sc.shadow_tex) return false;
        for (uint32_t c = 0u; c < TR_RHI_CSM_CASCADES; ++c) {
            nvrhi::FramebufferDesc fbd;
            fbd.setDepthAttachment(nvrhi::FramebufferAttachment().setTexture(sc.shadow_tex).setArraySlice(c));
            sc.shadow_fbs[c] = ctx.device->createFramebuffer(fbd);
            if (!sc.shadow_fbs[c]) return false;
        }
    }
    {
        nvrhi::TextureDesc pd;
        pd.width = TR_RHI_PMREM_SIZE;
        pd.height = TR_RHI_PMREM_SIZE;
        pd.arraySize = 6u;
        pd.mipLevels = TR_RHI_PMREM_MIPS;
        pd.format = nvrhi::Format::RGBA16_FLOAT;
        pd.dimension = nvrhi::TextureDimension::TextureCube;
        pd.isShaderResource = true;
        pd.isUAV = true;
        pd.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        pd.debugName = "EnvPMREMCube";
        sc.env_pmrem = ctx.device->createTexture(pd);
        if (!sc.env_pmrem) return false;
    }

    // 4. Buffers
    auto make_cb = [&](size_t sz, const char *name) {
        nvrhi::BufferDesc bd;
        bd.byteSize = sz;
        bd.isConstantBuffer = true;
        bd.enableAutomaticStateTracking(nvrhi::ResourceStates::ConstantBuffer);
        bd.debugName = name;
        return ctx.device->createBuffer(bd);
    };
    auto make_sb = [&](size_t count, uint32_t stride, bool uav, bool indirect, nvrhi::ResourceStates st, const char *name) {
        nvrhi::BufferDesc bd;
        bd.byteSize = count * stride;
        bd.structStride = stride;
        bd.canHaveUAVs = uav;
        bd.isDrawIndirectArgs = indirect;
        bd.enableAutomaticStateTracking(st);
        bd.debugName = name;
        return ctx.device->createBuffer(bd);
    };

    sc.scene_cb      = make_cb(sizeof(GpuSceneParamsV2), "SceneCB_V2");
    sc.upscale_cb    = make_cb(sizeof(GpuUpscaleParams), "UpscaleCB");
    sc.cull_cb       = make_cb(sizeof(GpuCullUniforms),  "CullCB");
    sc.cull_cb_pass2 = make_cb(sizeof(GpuCullUniforms),  "CullCBPass2");
    for (uint32_t c = 0u; c < TR_RHI_CSM_CASCADES; ++c) sc.shadow_pass_cbs[c] = make_cb(sizeof(GpuShadowPass), "ShadowPassCB");
    for (uint32_t m = 0u; m < TR_RHI_PMREM_MIPS; ++m)   sc.pmrem_cbs[m]       = make_cb(sizeof(GpuPmremParams), "PmremCB");
    for (int s = 0; s < 7; ++s)                         sc.bloom_cbs[s]       = make_cb(sizeof(GpuBloomParams), "BloomCB");

    sc.instance_buf               = make_sb(sc.instance_cap, sizeof(TrRhiInstance), false, false, nvrhi::ResourceStates::ShaderResource, "InstancesSB");
    sc.prev_instance_buf          = make_sb(sc.instance_cap, 64u, false, false, nvrhi::ResourceStates::ShaderResource, "PrevModelsSB");
    sc.visible_idx_buf            = make_sb(sc.instance_cap, sizeof(uint32_t), true, false, nvrhi::ResourceStates::ShaderResource, "VisibleIdxSB");
    sc.visible_idx_pass2_buf      = make_sb(sc.instance_cap, sizeof(uint32_t), true, false, nvrhi::ResourceStates::ShaderResource, "VisibleIdxPass2SB");
    sc.occluded_idx_buf           = make_sb(sc.instance_cap, sizeof(uint32_t), true, false, nvrhi::ResourceStates::ShaderResource, "OccludedIdxSB");
    sc.occluded_count_buf         = make_sb(4u, sizeof(uint32_t), true, false, nvrhi::ResourceStates::ShaderResource, "OccludedCountSB");
    sc.cull_mesh_meta_buf         = make_sb(TR_RHI_MAX_MESHES, sizeof(GpuCullMeshMeta), false, false, nvrhi::ResourceStates::ShaderResource, "CullMeshMetaSB");
    sc.indirect_buf               = make_sb(TR_RHI_MAX_MESHES, sizeof(GpuDrawIndexedIndirectArgs), true, true, nvrhi::ResourceStates::IndirectArgument, "IndirectArgsSB");
    sc.indirect_pass2_buf         = make_sb(TR_RHI_MAX_MESHES, sizeof(GpuDrawIndexedIndirectArgs), true, true, nvrhi::ResourceStates::IndirectArgument, "IndirectArgsPass2SB");
    sc.meshlet_indirect_buf       = make_sb(TR_RHI_MAX_MESHES, sizeof(GpuDispatchMeshIndirectArgs), true, true, nvrhi::ResourceStates::IndirectArgument, "MeshletIndirectSB");
    sc.meshlet_indirect_pass2_buf = make_sb(TR_RHI_MAX_MESHES, sizeof(GpuDispatchMeshIndirectArgs), true, true, nvrhi::ResourceStates::IndirectArgument, "MeshletIndirectPass2SB");
    sc.lights_buf                 = make_sb(TR_RHI_MAX_LIGHTS, sizeof(TrRhiPointLight), false, false, nvrhi::ResourceStates::NonPixelShaderResource, "LightsSB");
    sc.skin_mats_buf              = make_sb(static_cast<size_t>(TR_RHI_MAX_SKIN_SLOTS) * TR_RHI_MAX_BONES, 64u, true, false, nvrhi::ResourceStates::ShaderResource, "SkinMatsSB");
    sc.prev_skin_mats_buf         = make_sb(static_cast<size_t>(TR_RHI_MAX_SKIN_SLOTS) * TR_RHI_MAX_BONES, 64u, true, false, nvrhi::ResourceStates::ShaderResource, "PrevSkinMatsSB");
    sc.vfx_buf                    = make_sb(TR_RHI_MAX_VFX, sizeof(TrRhiVfxInstance), false, false, nvrhi::ResourceStates::ShaderResource, "VfxSB");
    sc.alpha_verts_buf            = make_sb(TR_RHI_MAX_ALPHA_VERTS, sizeof(TrRhiAlphaVertex), false, false, nvrhi::ResourceStates::ShaderResource, "AlphaVertsSB");
    sc.static_alpha_verts_buf     = make_sb(TR_RHI_MAX_STATIC_ALPHA_VERTS, sizeof(TrRhiAlphaVertex), false, false, nvrhi::ResourceStates::ShaderResource, "StaticAlphaVertsSB");
    sc.line_verts_buf             = make_sb(TR_RHI_MAX_LINE_VERTS, sizeof(TrRhiLineVertex), false, false, nvrhi::ResourceStates::ShaderResource, "LineVertsSB");
    sc.overlay_verts_buf          = make_sb(TR_RHI_MAX_OVERLAY_VERTS, sizeof(TrRhiOverlayVertex), false, false, nvrhi::ResourceStates::ShaderResource, "OverlayVertsSB");
    sc.ui_prims_buf               = make_sb(TR_RHI_MAX_UI_PRIMS, sizeof(TrRhiUiPrim), false, false, nvrhi::ResourceStates::ShaderResource, "UiPrimsSB");
    sc.draw_meta_buf              = make_sb(TR_RHI_MAX_MESHES, sizeof(GpuDrawMeta), false, false, nvrhi::ResourceStates::ShaderResource, "DrawMetaSB");
    sc.auto_exp_hist_buf          = make_sb(256u, sizeof(uint32_t), true, false, nvrhi::ResourceStates::UnorderedAccess, "AutoExpHistSB");
    sc.auto_exp_buf               = make_sb(1u, sizeof(float), true, false, nvrhi::ResourceStates::ShaderResource, "AutoExpSB");
    // Phase 11.2: GPU-Driven ExecuteIndirect Multi-Draw-Indirect (MDI) Meshlet Buffers
    sc.mdi_bucket_entries_buf     = make_sb(TR_RHI_MAX_MESHES, 8u, false, false, nvrhi::ResourceStates::ShaderResource, "MdiBucketEntriesSB");
    sc.mdi_meshlet_args_buf       = make_sb(static_cast<size_t>(SceneState::kMdiMaxBuckets) * SceneState::kMdiSlotStride, 16u, true, true, nvrhi::ResourceStates::IndirectArgument, "MdiMeshletArgsSB");
    sc.mdi_meshlet_counts_buf     = make_sb(SceneState::kMdiMaxBuckets, sizeof(uint32_t), true, true, nvrhi::ResourceStates::IndirectArgument, "MdiMeshletCountsSB");
    sc.mdi_pass2_args_buf         = make_sb(static_cast<size_t>(SceneState::kMdiMaxBuckets) * SceneState::kMdiSlotStride, 16u, true, true, nvrhi::ResourceStates::IndirectArgument, "MdiPass2ArgsSB");
    sc.mdi_pass2_counts_buf       = make_sb(SceneState::kMdiMaxBuckets, sizeof(uint32_t), true, true, nvrhi::ResourceStates::IndirectArgument, "MdiPass2CountsSB");
    sc.mdi_entries_scratch.reserve(static_cast<size_t>(TR_RHI_MAX_MESHES) * 2u);

    if (!sc.scene_cb || !sc.upscale_cb || !sc.cull_cb || !sc.cull_cb_pass2 ||
        !sc.instance_buf || !sc.prev_instance_buf || !sc.visible_idx_buf || !sc.visible_idx_pass2_buf ||
        !sc.occluded_idx_buf || !sc.occluded_count_buf || !sc.cull_mesh_meta_buf ||
        !sc.indirect_buf || !sc.indirect_pass2_buf || !sc.meshlet_indirect_buf || !sc.meshlet_indirect_pass2_buf ||
        !sc.lights_buf || !sc.skin_mats_buf || !sc.prev_skin_mats_buf || !sc.vfx_buf ||
        !sc.alpha_verts_buf || !sc.static_alpha_verts_buf || !sc.line_verts_buf || !sc.overlay_verts_buf || !sc.ui_prims_buf || !sc.draw_meta_buf || !sc.auto_exp_hist_buf || !sc.auto_exp_buf ||
        !sc.mdi_bucket_entries_buf || !sc.mdi_meshlet_args_buf || !sc.mdi_meshlet_counts_buf || !sc.mdi_pass2_args_buf || !sc.mdi_pass2_counts_buf) {
        return false;
    }

    // Initialize identity current & previous bone palettes + prev_models buffer + auto-exposure buffers
    {
        const size_t total_bones = static_cast<size_t>(TR_RHI_MAX_SKIN_SLOTS) * TR_RHI_MAX_BONES;
        sc.skin_mats_curr.assign(total_bones * 16u, 0.0f);
        for (size_t b = 0u; b < total_bones; ++b) {
            sc.skin_mats_curr[b * 16u + 0u]  = 1.0f;
            sc.skin_mats_curr[b * 16u + 5u]  = 1.0f;
            sc.skin_mats_curr[b * 16u + 10u] = 1.0f;
            sc.skin_mats_curr[b * 16u + 15u] = 1.0f;
        }
        sc.skin_mats_prev = sc.skin_mats_curr;
        uint32_t z_hist[256] = {};
        float init_exp = 1.0f;
        auto &cmd = sc.upload_cmd;
        cmd->open();
        cmd->writeBuffer(sc.skin_mats_buf, sc.skin_mats_curr.data(), sc.skin_mats_curr.size() * sizeof(float));
        cmd->writeBuffer(sc.prev_skin_mats_buf, sc.skin_mats_prev.data(), sc.skin_mats_prev.size() * sizeof(float));
        cmd->writeBuffer(sc.prev_instance_buf, sc.prev_models_scratch.data(), sc.prev_models_scratch.size() * sizeof(float));
        cmd->writeBuffer(sc.auto_exp_hist_buf, z_hist, sizeof(z_hist));
        cmd->writeBuffer(sc.auto_exp_buf, &init_exp, sizeof(init_exp));
        cmd->close();
        ctx.device->executeCommandList(cmd);
        ctx.device->waitForIdle();
    }

    // 4b. Create Resolution-Dependent Targets (HDR MRT, Depth, Hi-Z, GTAO, Bloom, TAAU, Upscaled HDR, LDR)
    if (!rebuild_scene_resolution_targets(ctx, ctx.width, ctx.height, ctx.width, ctx.height)) {
        return false;
    }

    // 5. Shaders (Dual SM 6.6: DXIL on DX12, Vulkan 1.3 SPIR-V on Vulkan)
    auto mk_sh = [&](nvrhi::ShaderType ty, const char *entry, const unsigned char *dxil, size_t dsz, const unsigned char *spv, size_t ssz) {
        return create_dual_shader(ctx, ty, entry, dxil, dsz, spv, ssz);
    };
    sc.cs_cull           = mk_sh(nvrhi::ShaderType::Compute, "cs_cull_indirect",  g_cull_cs,           sizeof(g_cull_cs),           g_cull_cs_spv,           sizeof(g_cull_cs_spv));
    sc.cs_cull_pass2     = mk_sh(nvrhi::ShaderType::Compute, "cs_cull_pass2",     g_cull_pass2_cs,     sizeof(g_cull_pass2_cs),     g_cull_pass2_cs_spv,     sizeof(g_cull_pass2_cs_spv));
    sc.cs_hiz_mip0       = mk_sh(nvrhi::ShaderType::Compute, "cs_hiz_mip0",       g_hiz_mip0_cs,       sizeof(g_hiz_mip0_cs),       g_hiz_mip0_cs_spv,       sizeof(g_hiz_mip0_cs_spv));
    sc.cs_hiz_down       = mk_sh(nvrhi::ShaderType::Compute, "cs_hiz_down",       g_hiz_down_cs,       sizeof(g_hiz_down_cs),       g_hiz_down_cs_spv,       sizeof(g_hiz_down_cs_spv));
    sc.cs_pmrem          = mk_sh(nvrhi::ShaderType::Compute, "cs_bake_pmrem",     g_pmrem_cs,          sizeof(g_pmrem_cs),          g_pmrem_cs_spv,          sizeof(g_pmrem_cs_spv));
    sc.vs_shadow         = mk_sh(nvrhi::ShaderType::Vertex,  "vs_shadow",         g_shadow_vs,         sizeof(g_shadow_vs),         g_shadow_vs_spv,         sizeof(g_shadow_vs_spv));
    sc.vs_shadow_skinned = mk_sh(nvrhi::ShaderType::Vertex,  "vs_shadow_skinned", g_shadow_skinned_vs, sizeof(g_shadow_skinned_vs), g_shadow_skinned_vs_spv, sizeof(g_shadow_skinned_vs_spv));
    sc.vs_shadow_pbr     = mk_sh(nvrhi::ShaderType::Vertex,  "vs_shadow_pbr",     g_shadow_pbr_vs,     sizeof(g_shadow_pbr_vs),     g_shadow_pbr_vs_spv,     sizeof(g_shadow_pbr_vs_spv));
    sc.vs_sky            = mk_sh(nvrhi::ShaderType::Vertex,  "vs_sky",            g_sky_vs,            sizeof(g_sky_vs),            g_sky_vs_spv,            sizeof(g_sky_vs_spv));
    sc.fs_sky            = mk_sh(nvrhi::ShaderType::Pixel,   "fs_sky",            g_sky_fs,            sizeof(g_sky_fs),            g_sky_fs_spv,            sizeof(g_sky_fs_spv));
    sc.vs_pbr            = mk_sh(nvrhi::ShaderType::Vertex,  "vs_pbr",            g_pbr_vs,            sizeof(g_pbr_vs),            g_pbr_vs_spv,            sizeof(g_pbr_vs_spv));
    sc.vs_pbr_skinned    = mk_sh(nvrhi::ShaderType::Vertex,  "vs_pbr_skinned",    g_pbr_skinned_vs,    sizeof(g_pbr_skinned_vs),    g_pbr_skinned_vs_spv,    sizeof(g_pbr_skinned_vs_spv));
    sc.fs_pbr            = mk_sh(nvrhi::ShaderType::Pixel,   "fs_pbr",            g_pbr_fs,            sizeof(g_pbr_fs),            g_pbr_fs_spv,            sizeof(g_pbr_fs_spv));
    sc.vs_pbr_ext        = mk_sh(nvrhi::ShaderType::Vertex,  "vs_pbr_ext",        g_pbr_ext_vs,        sizeof(g_pbr_ext_vs),        g_pbr_ext_vs_spv,        sizeof(g_pbr_ext_vs_spv));
    sc.fs_pbr_ext        = mk_sh(nvrhi::ShaderType::Pixel,   "fs_pbr_ext",        g_pbr_ext_fs,        sizeof(g_pbr_ext_fs),        g_pbr_ext_fs_spv,        sizeof(g_pbr_ext_fs_spv));
    sc.vs_vfx            = mk_sh(nvrhi::ShaderType::Vertex,  "vs_vfx",            g_vfx_vs,            sizeof(g_vfx_vs),            g_vfx_vs_spv,            sizeof(g_vfx_vs_spv));
    sc.fs_vfx            = mk_sh(nvrhi::ShaderType::Pixel,   "fs_vfx",            g_vfx_fs,            sizeof(g_vfx_fs),            g_vfx_fs_spv,            sizeof(g_vfx_fs_spv));
    sc.vs_alpha          = mk_sh(nvrhi::ShaderType::Vertex,  "vs_alpha",          g_alpha_vs,          sizeof(g_alpha_vs),          g_alpha_vs_spv,          sizeof(g_alpha_vs_spv));
    sc.fs_alpha          = mk_sh(nvrhi::ShaderType::Pixel,   "fs_alpha",          g_alpha_fs,          sizeof(g_alpha_fs),          g_alpha_fs_spv,          sizeof(g_alpha_fs_spv));
    sc.vs_line           = mk_sh(nvrhi::ShaderType::Vertex,  "vs_line",           g_line_vs,           sizeof(g_line_vs),           g_line_vs_spv,           sizeof(g_line_vs_spv));
    sc.fs_line           = mk_sh(nvrhi::ShaderType::Pixel,   "fs_line",           g_line_fs,           sizeof(g_line_fs),           g_line_fs_spv,           sizeof(g_line_fs_spv));
    sc.cs_gtao           = mk_sh(nvrhi::ShaderType::Compute, "cs_gtao",           g_gtao_cs,           sizeof(g_gtao_cs),           g_gtao_cs_spv,           sizeof(g_gtao_cs_spv));
    sc.cs_gtao_blur      = mk_sh(nvrhi::ShaderType::Compute, "cs_gtao_blur",      g_gtao_blur_cs,      sizeof(g_gtao_blur_cs),      g_gtao_blur_cs_spv,      sizeof(g_gtao_blur_cs_spv));
    sc.cs_bloom          = mk_sh(nvrhi::ShaderType::Compute, "cs_bloom",          g_bloom_cs,          sizeof(g_bloom_cs),          g_bloom_cs_spv,          sizeof(g_bloom_cs_spv));
    sc.cs_linear_depth   = mk_sh(nvrhi::ShaderType::Compute, "cs_linear_depth",   g_linear_depth_cs,   sizeof(g_linear_depth_cs),   g_linear_depth_cs_spv,   sizeof(g_linear_depth_cs_spv));
    sc.cs_taau           = mk_sh(nvrhi::ShaderType::Compute, "cs_taau",           g_taau_cs,           sizeof(g_taau_cs),           g_taau_cs_spv,           sizeof(g_taau_cs_spv));
    sc.cs_rcas           = mk_sh(nvrhi::ShaderType::Compute, "cs_rcas",           g_rcas_cs,           sizeof(g_rcas_cs),           g_rcas_cs_spv,           sizeof(g_rcas_cs_spv));
    sc.cs_luma_hist      = mk_sh(nvrhi::ShaderType::Compute, "cs_luma_histogram", g_luma_hist_cs,      sizeof(g_luma_hist_cs),      g_luma_hist_cs_spv,      sizeof(g_luma_hist_cs_spv));
    sc.cs_luma_adapt     = mk_sh(nvrhi::ShaderType::Compute, "cs_luma_adapt",     g_luma_adapt_cs,     sizeof(g_luma_adapt_cs),     g_luma_adapt_cs_spv,     sizeof(g_luma_adapt_cs_spv));
    sc.vs_post           = mk_sh(nvrhi::ShaderType::Vertex,  "vs_post",           g_post_vs,           sizeof(g_post_vs),           g_post_vs_spv,           sizeof(g_post_vs_spv));
    sc.fs_post           = mk_sh(nvrhi::ShaderType::Pixel,   "fs_post",           g_post_fs,           sizeof(g_post_fs),           g_post_fs_spv,           sizeof(g_post_fs_spv));
    sc.vs_overlay        = mk_sh(nvrhi::ShaderType::Vertex,  "vs_overlay",        g_overlay_vs,        sizeof(g_overlay_vs),        g_overlay_vs_spv,        sizeof(g_overlay_vs_spv));
    sc.fs_overlay        = mk_sh(nvrhi::ShaderType::Pixel,   "fs_overlay",        g_overlay_fs,        sizeof(g_overlay_fs),        g_overlay_fs_spv,        sizeof(g_overlay_fs_spv));
    sc.vs_ui_vector        = mk_sh(nvrhi::ShaderType::Vertex,  "vs_ui_vector",        g_ui_vector_vs,         sizeof(g_ui_vector_vs),         g_ui_vector_vs_spv,         sizeof(g_ui_vector_vs_spv));
    sc.fs_ui_vector        = mk_sh(nvrhi::ShaderType::Pixel,   "fs_ui_vector",        g_ui_vector_fs,         sizeof(g_ui_vector_fs),         g_ui_vector_fs_spv,         sizeof(g_ui_vector_fs_spv));
    sc.cs_mdi_pack_meshlet = mk_sh(nvrhi::ShaderType::Compute, "cs_mdi_pack_meshlet", g_mdi_pack_meshlet_cs,  sizeof(g_mdi_pack_meshlet_cs),  g_mdi_pack_meshlet_cs_spv,  sizeof(g_mdi_pack_meshlet_cs_spv));
    sc.cs_vrs_rate         = mk_sh(nvrhi::ShaderType::Compute, "cs_vrs_rate_image",   g_vrs_rate_cs,          sizeof(g_vrs_rate_cs),          g_vrs_rate_cs_spv,          sizeof(g_vrs_rate_cs_spv));

    if (!sc.cs_cull || !sc.cs_cull_pass2 || !sc.cs_hiz_mip0 || !sc.cs_hiz_down || !sc.cs_pmrem ||
        !sc.vs_shadow || !sc.vs_shadow_skinned || !sc.vs_shadow_pbr ||
        !sc.vs_sky || !sc.fs_sky || !sc.vs_pbr || !sc.vs_pbr_skinned || !sc.fs_pbr ||
        !sc.vs_pbr_ext || !sc.fs_pbr_ext || !sc.vs_vfx || !sc.fs_vfx ||
        !sc.vs_alpha || !sc.fs_alpha || !sc.vs_line || !sc.fs_line ||
        !sc.cs_gtao || !sc.cs_gtao_blur || !sc.cs_bloom ||
        !sc.cs_linear_depth || !sc.cs_taau || !sc.cs_rcas || !sc.vs_post || !sc.fs_post ||
        !sc.vs_overlay || !sc.fs_overlay || !sc.vs_ui_vector || !sc.fs_ui_vector) {
        return false;
    }

    if (ctx.caps.mesh_shader_tier >= 10u) {
        sc.as_meshlet         = mk_sh(nvrhi::ShaderType::Amplification, "as_meshlet_cull",    g_meshlet_as,         sizeof(g_meshlet_as),         g_meshlet_as_spv,         sizeof(g_meshlet_as_spv));
        sc.ms_pbr_meshlet     = mk_sh(nvrhi::ShaderType::Mesh,          "ms_pbr_meshlet",     g_meshlet_pbr_ms,     sizeof(g_meshlet_pbr_ms),     g_meshlet_pbr_ms_spv,     sizeof(g_meshlet_pbr_ms_spv));
        sc.ms_pbr_ext_meshlet = mk_sh(nvrhi::ShaderType::Mesh,          "ms_pbr_ext_meshlet", g_meshlet_pbr_ext_ms, sizeof(g_meshlet_pbr_ext_ms), g_meshlet_pbr_ext_ms_spv, sizeof(g_meshlet_pbr_ext_ms_spv));
        sc.ms_vbuf_rigid      = mk_sh(nvrhi::ShaderType::Mesh,          "ms_vbuf_rigid",      g_vbuf_rigid_ms,      sizeof(g_vbuf_rigid_ms),      g_vbuf_rigid_ms_spv,      sizeof(g_vbuf_rigid_ms_spv));
        sc.ms_vbuf_pbr_ext    = mk_sh(nvrhi::ShaderType::Mesh,          "ms_vbuf_pbr_ext",    g_vbuf_pbr_ext_ms,    sizeof(g_vbuf_pbr_ext_ms),    g_vbuf_pbr_ext_ms_spv,    sizeof(g_vbuf_pbr_ext_ms_spv));
        sc.ps_vbuf_opaque     = mk_sh(nvrhi::ShaderType::Pixel,         "ps_vbuf_opaque",     g_vbuf_opaque_ps,     sizeof(g_vbuf_opaque_ps),     g_vbuf_opaque_ps_spv,     sizeof(g_vbuf_opaque_ps_spv));
        sc.ps_vbuf_alpha      = mk_sh(nvrhi::ShaderType::Pixel,         "ps_vbuf_alpha",      g_vbuf_alpha_ps,      sizeof(g_vbuf_alpha_ps),      g_vbuf_alpha_ps_spv,      sizeof(g_vbuf_alpha_ps_spv));
        sc.cs_vbuf_shade      = mk_sh(nvrhi::ShaderType::Compute,       "cs_vbuffer_shade",   g_vbuf_shade_cs,      sizeof(g_vbuf_shade_cs),      g_vbuf_shade_cs_spv,      sizeof(g_vbuf_shade_cs_spv));
    }

    // 6. Input Layouts
    {
        nvrhi::VertexAttributeDesc rigid_attrs[3] = {
            nvrhi::VertexAttributeDesc().setName("POSITION").setFormat(nvrhi::Format::RGB32_FLOAT).setOffset(0u).setElementStride(sizeof(TrRhiVertex)),
            nvrhi::VertexAttributeDesc().setName("NORMAL")  .setFormat(nvrhi::Format::RGB32_FLOAT).setOffset(12u).setElementStride(sizeof(TrRhiVertex)),
            nvrhi::VertexAttributeDesc().setName("TEXCOORD").setFormat(nvrhi::Format::RG32_FLOAT) .setOffset(24u).setElementStride(sizeof(TrRhiVertex)),
        };
        sc.il_rigid = ctx.device->createInputLayout(rigid_attrs, 3u);

        nvrhi::VertexAttributeDesc skin_attrs[5] = {
            nvrhi::VertexAttributeDesc().setName("POSITION")    .setFormat(nvrhi::Format::RGB32_FLOAT) .setOffset(0u) .setElementStride(sizeof(TrRhiSkinnedVertex)),
            nvrhi::VertexAttributeDesc().setName("NORMAL")      .setFormat(nvrhi::Format::RGB32_FLOAT) .setOffset(12u).setElementStride(sizeof(TrRhiSkinnedVertex)),
            nvrhi::VertexAttributeDesc().setName("TEXCOORD")    .setFormat(nvrhi::Format::RG32_FLOAT)  .setOffset(24u).setElementStride(sizeof(TrRhiSkinnedVertex)),
            nvrhi::VertexAttributeDesc().setName("BLENDINDICES").setFormat(nvrhi::Format::RGBA32_UINT) .setOffset(32u).setElementStride(sizeof(TrRhiSkinnedVertex)),
            nvrhi::VertexAttributeDesc().setName("BLENDWEIGHT") .setFormat(nvrhi::Format::RGBA32_FLOAT).setOffset(48u).setElementStride(sizeof(TrRhiSkinnedVertex)),
        };
        sc.il_skinned = ctx.device->createInputLayout(skin_attrs, 5u);

        nvrhi::VertexAttributeDesc pbr_attrs[4] = {
            nvrhi::VertexAttributeDesc().setName("POSITION").setFormat(nvrhi::Format::RGB32_FLOAT).setOffset(0u) .setElementStride(sizeof(TrRhiPbrVertex)),
            nvrhi::VertexAttributeDesc().setName("NORMAL")  .setFormat(nvrhi::Format::RGB32_FLOAT).setOffset(12u).setElementStride(sizeof(TrRhiPbrVertex)),
            nvrhi::VertexAttributeDesc().setName("TEXCOORD").setFormat(nvrhi::Format::RG32_FLOAT) .setArraySize(2u).setOffset(24u).setElementStride(sizeof(TrRhiPbrVertex)),
            nvrhi::VertexAttributeDesc().setName("COLOR")   .setFormat(nvrhi::Format::R32_UINT)   .setOffset(40u).setElementStride(sizeof(TrRhiPbrVertex)),
        };
        sc.il_pbr_ext = ctx.device->createInputLayout(pbr_attrs, 4u);
    }
    if (!sc.il_rigid || !sc.il_skinned || !sc.il_pbr_ext) return false;
    if (!init_phase4_lighting(ctx)) return false;
    if (!init_galaxy_renderer(ctx)) return false;
    if (!init_foliage_stamp_map(ctx)) return false;

    // 7. Binding Layouts & Cached Binding Sets
    {
        // Pass 1 Cull: reads t0..t2, writes u0..u4 (zero SRV/UAV aliasing!)
        nvrhi::BindingLayoutDesc ld1;
        ld1.visibility = nvrhi::ShaderType::Compute;
        ld1.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld1.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(1));
        ld1.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        ld1.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1));
        ld1.addItem(nvrhi::BindingLayoutItem::Texture_SRV(2));
        ld1.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        ld1.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(1));
        ld1.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(2));
        ld1.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(3));
        ld1.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(4));
        sc.bl_cull = ctx.device->createBindingLayout(ld1);

        nvrhi::BindingSetDesc bd1;
        bd1.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd1.addItem(nvrhi::BindingSetItem::ConstantBuffer(1, sc.cull_cb));
        bd1.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.instance_buf));
        bd1.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sc.cull_mesh_meta_buf));
        bd1.addItem(nvrhi::BindingSetItem::Texture_SRV(2, sc.hiz_tex));
        bd1.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, sc.visible_idx_buf));
        bd1.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(1, sc.indirect_buf));
        bd1.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(2, sc.occluded_idx_buf));
        bd1.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(3, sc.occluded_count_buf));
        bd1.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(4, sc.meshlet_indirect_buf));
        sc.bs_cull = ctx.device->createBindingSet(bd1, sc.bl_cull);

        // Pass 2 Cull (Hi-Z disocclusion re-test): reads t0..t4, writes u0, u1, u4 (zero SRV/UAV aliasing!)
        nvrhi::BindingLayoutDesc ld2;
        ld2.visibility = nvrhi::ShaderType::Compute;
        ld2.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld2.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(1));
        ld2.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        ld2.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1));
        ld2.addItem(nvrhi::BindingLayoutItem::Texture_SRV(2));
        ld2.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(3));
        ld2.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(4));
        ld2.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        ld2.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(1));
        ld2.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(4));
        sc.bl_cull_pass2 = ctx.device->createBindingLayout(ld2);

        nvrhi::BindingSetDesc bd2;
        bd2.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd2.addItem(nvrhi::BindingSetItem::ConstantBuffer(1, sc.cull_cb_pass2));
        bd2.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.instance_buf));
        bd2.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sc.cull_mesh_meta_buf));
        bd2.addItem(nvrhi::BindingSetItem::Texture_SRV(2, sc.hiz_tex));
        bd2.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(3, sc.occluded_idx_buf));
        bd2.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(4, sc.occluded_count_buf));
        bd2.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, sc.visible_idx_pass2_buf));
        bd2.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(1, sc.indirect_pass2_buf));
        bd2.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(4, sc.meshlet_indirect_pass2_buf));
        sc.bs_cull_pass2 = ctx.device->createBindingSet(bd2, sc.bl_cull_pass2);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        sc.bl_hiz = ctx.device->createBindingLayout(ld);

        for (uint32_t m = 0u; m < sc.hiz_mips; ++m) {
            nvrhi::BindingSetDesc bd;
            bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.hiz_cbs[m]));
            if (m == 0u) {
                bd.addItem(nvrhi::BindingSetItem::Texture_SRV(0, sc.depth_tex, depth_srv_format(ctx)));
            } else {
                bd.addItem(nvrhi::BindingSetItem::Texture_SRV(
                    0, sc.hiz_tex, nvrhi::Format::R32_FLOAT,
                    nvrhi::TextureSubresourceSet(m - 1u, 1u, 0u, 1u)));
            }
            bd.addItem(nvrhi::BindingSetItem::Texture_UAV(
                0, sc.hiz_tex, nvrhi::Format::R32_FLOAT,
                nvrhi::TextureSubresourceSet(m, 1u, 0u, 1u)));
            sc.bs_hiz[m] = ctx.device->createBindingSet(bd, sc.bl_hiz);
            if (!sc.bs_hiz[m]) return false;
        }
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        sc.bl_pmrem = ctx.device->createBindingLayout(ld);
        for (uint32_t m = 0u; m < TR_RHI_PMREM_MIPS; ++m) {
            nvrhi::BindingSetDesc bd;
            bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.pmrem_cbs[m]));
            bd.addItem(nvrhi::BindingSetItem::Texture_UAV(
                0, sc.env_pmrem, nvrhi::Format::RGBA16_FLOAT,
                nvrhi::TextureSubresourceSet(m, 1u, 0u, 6u),
                nvrhi::TextureDimension::Texture2DArray));
            sc.bs_pmrem[m] = ctx.device->createBindingSet(bd, sc.bl_pmrem);
        }
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Vertex;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::PushConstants(1, sizeof(uint32_t)));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(2));
        sc.bl_shadow = ctx.device->createBindingLayout(ld);
        for (uint32_t c = 0u; c < TR_RHI_CSM_CASCADES; ++c) {
            nvrhi::BindingSetDesc bd;
            bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.shadow_pass_cbs[c]));
            bd.addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(uint32_t)));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.instance_buf));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sc.skin_mats_buf));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(2, sc.draw_meta_buf));
            sc.bs_shadow[c] = ctx.device->createBindingSet(bd, sc.bl_shadow);
        }
    }
    {
        nvrhi::BindingLayoutDesc ld;
        // ShaderType::All is required so Vulkan 1.3 VK_EXT_mesh_shader Task/Mesh stages
        // receive descriptor set 0 and PushConstants (VK_SHADER_STAGE_ALL_GRAPHICS omits Task/Mesh!).
        ld.visibility = nvrhi::ShaderType::All;
        ld.setRegisterSpaceAndDescriptorSet(0u);
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::PushConstants(1, sizeof(uint32_t)));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(2));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(3));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(4));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(5));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(6));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(7));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(8));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(9));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(10));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(11));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(12));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(13));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(0));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(1));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(2));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(3));
        populate_phase4_scene_layout(ld);
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(20));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(22));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(23));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(24));
        sc.bl_scene = ctx.device->createBindingLayout(ld);

        // Initialize Phase 6.3 Clouds & Phase 7 Destruction early so t22..t24 exist for bl_scene!
        if (!init_phase6_clouds(ctx)) return false;
        if (!init_phase7_destruction(ctx)) return false;

        auto build_scene_bs = [&](nvrhi::IBuffer *vis_buf) {
            nvrhi::BindingSetDesc bd;
            bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
            bd.addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(uint32_t)));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.instance_buf));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, vis_buf));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(2, sc.lights_buf));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(3, sc.shadow_tex, depth_srv_format(ctx)));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(4, sc.albedo_array));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(5, sc.skin_mats_buf));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(6, sc.normal_array));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(7, sc.pbr_albedo_array));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(8, sc.pbr_normal_array));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(9, sc.pbr_aux_array));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(10, sc.env_pmrem));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(11, sc.draw_meta_buf));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(12, sc.prev_instance_buf));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(13, sc.prev_skin_mats_buf));
            bd.addItem(nvrhi::BindingSetItem::Sampler(0, sc.shadow_sampler));
            bd.addItem(nvrhi::BindingSetItem::Sampler(1, sc.albedo_sampler));
            bd.addItem(nvrhi::BindingSetItem::Sampler(2, sc.pbr_sampler));
            bd.addItem(nvrhi::BindingSetItem::Sampler(3, sc.pbr_clamp_sampler));
            populate_phase4_scene_bindings(ctx, sc, bd);
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(20, sc.foliage_stamp_tex[0]));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(22, get_phase6_cloud_shadow_tex(sc)));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(23, get_phase7_crater_tex(sc)));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(24, get_phase7_battle_scar_buf(sc)));
            return ctx.device->createBindingSet(bd, sc.bl_scene);
        };
        sc.bs_scene       = build_scene_bs(sc.visible_idx_buf);
        sc.bs_scene_pass2 = build_scene_bs(sc.visible_idx_pass2_buf);
    }
    {
        // Space 2: Unified mega-buffers + meshoptimizer meshlet tables + Hi-Z + Phase 6.1 Cluster LOD stats UAV
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::All;
        ld.setRegisterSpaceAndDescriptorSet(2u);
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(2));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(3));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(4));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(5));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(6));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        sc.bl_meshlet_geom = ctx.device->createBindingLayout(ld);
        if (!sc.bl_meshlet_geom || !rebuild_meshlet_geom_binding_set(ctx)) return false;
    }
    if (sc.cs_vbuf_shade) {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.setRegisterSpaceAndDescriptorSet(0u);
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(2));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(3));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(4));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(6));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(7));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(8));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(9));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(10));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(11));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(12));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(0));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(1));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(2));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(3));
        populate_phase4_scene_layout(ld);
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(20));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(21));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(22));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(23));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(24));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(2));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(3));
        sc.bl_vbuf_shade = ctx.device->createBindingLayout(ld);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::AllGraphics;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        sc.bl_vfx = ctx.device->createBindingLayout(ld);

        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.vfx_buf));
        sc.bs_vfx = ctx.device->createBindingSet(bd, sc.bl_vfx);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::AllGraphics;
        ld.setRegisterSpaceAndDescriptorSet(0u);
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::PushConstants(1, sizeof(uint32_t)));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(0));
        sc.bl_alpha = ctx.device->createBindingLayout(ld);

        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd.addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(uint32_t)));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.alpha_verts_buf));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sc.line_verts_buf));
        bd.addItem(nvrhi::BindingSetItem::Sampler(0, sc.pbr_sampler));
        sc.bs_alpha = ctx.device->createBindingSet(bd, sc.bl_alpha);

        nvrhi::BindingSetDesc bds;
        bds.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bds.addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(uint32_t)));
        bds.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.static_alpha_verts_buf));
        bds.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sc.line_verts_buf));
        bds.addItem(nvrhi::BindingSetItem::Sampler(0, sc.pbr_sampler));
        sc.bs_static_alpha = ctx.device->createBindingSet(bds, sc.bl_alpha);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        sc.bl_gtao = ctx.device->createBindingLayout(ld);

        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(0, sc.depth_tex, depth_srv_format(ctx)));
        bd.addItem(nvrhi::BindingSetItem::Texture_UAV(0, sc.gtao_raw_tex));
        sc.bs_gtao = ctx.device->createBindingSet(bd, sc.bl_gtao);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        sc.bl_gtao_blur = ctx.device->createBindingLayout(ld);

        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(0, sc.gtao_raw_tex));
        bd.addItem(nvrhi::BindingSetItem::Texture_UAV(0, sc.gtao_blur_tex));
        sc.bs_gtao_blur = ctx.device->createBindingSet(bd, sc.bl_gtao_blur);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        sc.bl_bloom = ctx.device->createBindingLayout(ld);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        sc.bl_linear_depth = ctx.device->createBindingLayout(ld);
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
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        sc.bl_taau = ctx.device->createBindingLayout(ld);

        nvrhi::BindingLayoutDesc ldr;
        ldr.visibility = nvrhi::ShaderType::Compute;
        ldr.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ldr.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(1));
        ldr.addItem(nvrhi::BindingLayoutItem::Texture_SRV(0));
        ldr.addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        sc.bl_rcas = ctx.device->createBindingLayout(ldr);
    }
    {
        nvrhi::BindingLayoutDesc ldh;
        ldh.visibility = nvrhi::ShaderType::Compute;
        ldh.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ldh.addItem(nvrhi::BindingLayoutItem::Texture_SRV(0));
        ldh.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        sc.bl_luma_hist = ctx.device->createBindingLayout(ldh);

        nvrhi::BindingLayoutDesc lda;
        lda.visibility = nvrhi::ShaderType::Compute;
        lda.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        lda.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        lda.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(1));
        sc.bl_luma_adapt = ctx.device->createBindingLayout(lda);

        nvrhi::BindingSetDesc bda;
        bda.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bda.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, sc.auto_exp_hist_buf));
        bda.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(1, sc.auto_exp_buf));
        sc.bs_luma_adapt = ctx.device->createBindingSet(bda, sc.bl_luma_adapt);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::AllGraphics;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::PushConstants(1, sizeof(uint32_t)));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(2));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(3));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(4));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(5));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(11));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(0));
        populate_phase4_post_layout(ld);
        populate_phase5_post_layout(ld);
        sc.bl_post = ctx.device->createBindingLayout(ld);
    }
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::AllGraphics;
        ld.setRegisterSpaceAndDescriptorSet(0u);
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::PushConstants(1, sizeof(uint32_t)));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(0));
        sc.bl_overlay = ctx.device->createBindingLayout(ld);

        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd.addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(uint32_t)));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.overlay_verts_buf));
        bd.addItem(nvrhi::BindingSetItem::Sampler(0, sc.lin_sampler));
        sc.bs_overlay = ctx.device->createBindingSet(bd, sc.bl_overlay);
    }
    // Phase 9: Native 2D Analytic SDF Vector UI binding layout & set
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::All;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::PushConstants(1, 16u));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        sc.bl_ui_vector = ctx.device->createBindingLayout(ld);

        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd.addItem(nvrhi::BindingSetItem::PushConstants(1, 16u));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.ui_prims_buf));
        sc.bs_ui_vector = ctx.device->createBindingSet(bd, sc.bl_ui_vector);
    }
    // Phase 11.2 MDI Pack & Phase 11.4 Tier-2 VRS Rate Image Binding Layouts
    if (sc.cs_mdi_pack_meshlet) {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::PushConstants(0, sizeof(MdiPackPushCpu)));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(1));
        sc.bl_mdi_pack = ctx.device->createBindingLayout(ld);

        auto build_mdi_pack_bs = [&](nvrhi::IBuffer *src_args, nvrhi::IBuffer *dst_args, nvrhi::IBuffer *dst_cnts) {
            nvrhi::BindingSetDesc bd;
            bd.addItem(nvrhi::BindingSetItem::PushConstants(0, sizeof(MdiPackPushCpu)));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.mdi_bucket_entries_buf));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, src_args));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, dst_args));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(1, dst_cnts));
            return ctx.device->createBindingSet(bd, sc.bl_mdi_pack);
        };
        sc.bs_mdi_pack_pass1 = build_mdi_pack_bs(sc.meshlet_indirect_buf,       sc.mdi_meshlet_args_buf, sc.mdi_meshlet_counts_buf);
        sc.bs_mdi_pack_pass2 = build_mdi_pack_bs(sc.meshlet_indirect_pass2_buf, sc.mdi_pass2_args_buf,   sc.mdi_pass2_counts_buf);
    }
    if (sc.cs_vrs_rate) {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::PushConstants(0, sizeof(VrsPushCpu)));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        sc.bl_vrs_rate = ctx.device->createBindingLayout(ld);
    }
    // Phase 5: Initialize Hardware DXR 1.1 / RayQuery, DirectStorage Async Streaming & 1M GPU Compute VFX before building resolution bindings!
    if (!init_phase5_rt(ctx)) return false;
    if (!init_stream_queue(ctx)) return false;
    init_gpu_vfx_system(ctx);
    init_gpu_skin_system(ctx);

    // Now populate all resolution-dependent binding sets (Bloom, LinearDepth, TAAU, RCAS, Post, Hi-Z, GTAO, Phase 4 & Phase 5 RT)
    if (!rebuild_scene_resolution_targets(ctx, ctx.width, ctx.height, ctx.width, ctx.height)) {
        return false;
    }

    // 8. Compute, Graphics & SM 6.6 Hardware Meshlet Pipelines
    {
        nvrhi::ComputePipelineDesc cpd;
        cpd.CS = sc.cs_cull;         cpd.bindingLayouts = { sc.bl_cull };         sc.pso_cull         = ctx.device->createComputePipeline(cpd);
        cpd.CS = sc.cs_cull_pass2;   cpd.bindingLayouts = { sc.bl_cull_pass2 };   sc.pso_cull_pass2   = ctx.device->createComputePipeline(cpd);
        cpd.CS = sc.cs_hiz_mip0;     cpd.bindingLayouts = { sc.bl_hiz };          sc.pso_hiz_mip0     = ctx.device->createComputePipeline(cpd);
        cpd.CS = sc.cs_hiz_down;     cpd.bindingLayouts = { sc.bl_hiz };          sc.pso_hiz_down     = ctx.device->createComputePipeline(cpd);
        cpd.CS = sc.cs_pmrem;        cpd.bindingLayouts = { sc.bl_pmrem };        sc.pso_pmrem        = ctx.device->createComputePipeline(cpd);
        cpd.CS = sc.cs_gtao;         cpd.bindingLayouts = { sc.bl_gtao };         sc.pso_gtao         = ctx.device->createComputePipeline(cpd);
        cpd.CS = sc.cs_gtao_blur;    cpd.bindingLayouts = { sc.bl_gtao_blur };    sc.pso_gtao_blur    = ctx.device->createComputePipeline(cpd);
        cpd.CS = sc.cs_bloom;        cpd.bindingLayouts = { sc.bl_bloom };        sc.pso_bloom        = ctx.device->createComputePipeline(cpd);
        cpd.CS = sc.cs_linear_depth; cpd.bindingLayouts = { sc.bl_linear_depth }; sc.pso_linear_depth = ctx.device->createComputePipeline(cpd);
        cpd.CS = sc.cs_taau;         cpd.bindingLayouts = { sc.bl_taau };         sc.pso_taau         = ctx.device->createComputePipeline(cpd);
        cpd.CS = sc.cs_rcas;         cpd.bindingLayouts = { sc.bl_rcas };         sc.pso_rcas         = ctx.device->createComputePipeline(cpd);
        if (sc.cs_luma_hist && sc.bl_luma_hist) {
            cpd.CS = sc.cs_luma_hist; cpd.bindingLayouts = { sc.bl_luma_hist }; sc.pso_luma_hist = ctx.device->createComputePipeline(cpd);
        }
        if (sc.cs_luma_adapt && sc.bl_luma_adapt) {
            cpd.CS = sc.cs_luma_adapt; cpd.bindingLayouts = { sc.bl_luma_adapt }; sc.pso_luma_adapt = ctx.device->createComputePipeline(cpd);
        }
        if (sc.cs_vbuf_shade && sc.bl_vbuf_shade && sc.bl_bindless && sc.bl_meshlet_geom) {
            cpd.CS = sc.cs_vbuf_shade;
            cpd.bindingLayouts = { sc.bl_vbuf_shade, sc.bl_bindless, sc.bl_meshlet_geom };
            sc.pso_vbuf_shade = ctx.device->createComputePipeline(cpd);
        }
        if (sc.cs_mdi_pack_meshlet && sc.bl_mdi_pack) {
            cpd.CS = sc.cs_mdi_pack_meshlet;
            cpd.bindingLayouts = { sc.bl_mdi_pack };
            sc.pso_mdi_pack_meshlet = ctx.device->createComputePipeline(cpd);
        }
        if (sc.cs_vrs_rate && sc.bl_vrs_rate) {
            cpd.CS = sc.cs_vrs_rate;
            cpd.bindingLayouts = { sc.bl_vrs_rate };
            sc.pso_vrs_rate = ctx.device->createComputePipeline(cpd);
        }
    }
    {
        const auto &sh_fbi = sc.shadow_fbs[0]->getFramebufferInfo();
        nvrhi::GraphicsPipelineDesc gpd;
        gpd.primType = nvrhi::PrimitiveType::TriangleList;
        gpd.bindingLayouts = { sc.bl_shadow };
        gpd.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
        gpd.renderState.rasterState.depthBias = 2;
        gpd.renderState.rasterState.slopeScaledDepthBias = 2.0f;
        gpd.renderState.depthStencilState.depthTestEnable = true;
        gpd.renderState.depthStencilState.depthWriteEnable = true;
        gpd.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::Less;

        gpd.VS = sc.vs_shadow;         gpd.inputLayout = sc.il_rigid;   sc.pso_shadow         = ctx.device->createGraphicsPipeline(gpd, sh_fbi);
        gpd.VS = sc.vs_shadow_skinned; gpd.inputLayout = sc.il_skinned; sc.pso_shadow_skinned = ctx.device->createGraphicsPipeline(gpd, sh_fbi);
        gpd.VS = sc.vs_shadow_pbr;     gpd.inputLayout = sc.il_pbr_ext; sc.pso_shadow_pbr     = ctx.device->createGraphicsPipeline(gpd, sh_fbi);
    }
    {
        const auto &hdr_fbi = sc.hdr_fb->getFramebufferInfo();

        // Sky
        nvrhi::GraphicsPipelineDesc sky_d;
        sky_d.VS = sc.vs_sky;
        sky_d.PS = sc.fs_sky;
        sky_d.primType = nvrhi::PrimitiveType::TriangleList;
        sky_d.bindingLayouts = { sc.bl_scene };
        sky_d.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
        sky_d.renderState.depthStencilState.depthTestEnable = true;
        sky_d.renderState.depthStencilState.depthWriteEnable = false;
        sky_d.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::LessOrEqual;
        sc.pso_sky = ctx.device->createGraphicsPipeline(sky_d, hdr_fbi);

        // Opaque PBR (rigid, skinned, extended) with space 0 (scene) + space 1 (uncapped SM 6.6 bindless heap)
        nvrhi::GraphicsPipelineDesc pbr_d;
        pbr_d.primType = nvrhi::PrimitiveType::TriangleList;
        pbr_d.bindingLayouts = { sc.bl_scene, sc.bl_bindless };
        pbr_d.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
        pbr_d.renderState.rasterState.frontCounterClockwise = true;
        pbr_d.renderState.depthStencilState.depthTestEnable = true;
        pbr_d.renderState.depthStencilState.depthWriteEnable = true;
        pbr_d.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::LessOrEqual;

        pbr_d.VS = sc.vs_pbr;         pbr_d.PS = sc.fs_pbr;     pbr_d.inputLayout = sc.il_rigid;   sc.pso_pbr         = ctx.device->createGraphicsPipeline(pbr_d, hdr_fbi);
        pbr_d.VS = sc.vs_pbr_skinned; pbr_d.PS = sc.fs_pbr;     pbr_d.inputLayout = sc.il_skinned; sc.pso_pbr_skinned = ctx.device->createGraphicsPipeline(pbr_d, hdr_fbi);
        pbr_d.VS = sc.vs_pbr_ext;     pbr_d.PS = sc.fs_pbr_ext; pbr_d.inputLayout = sc.il_pbr_ext; sc.pso_pbr_ext     = ctx.device->createGraphicsPipeline(pbr_d, hdr_fbi);

        // Hardware SM 6.6 Meshlet Pipelines (AS + MS + PS) when Mesh Shader Tier 1 is supported
        if (sc.as_meshlet && sc.ms_pbr_meshlet && sc.ms_pbr_ext_meshlet) {
            nvrhi::MeshletPipelineDesc mpd;
            mpd.primType = nvrhi::PrimitiveType::TriangleList;
            mpd.AS = sc.as_meshlet;
            mpd.bindingLayouts = { sc.bl_scene, sc.bl_bindless, sc.bl_meshlet_geom };
            mpd.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
            mpd.renderState.rasterState.frontCounterClockwise = true;
            mpd.renderState.depthStencilState.depthTestEnable = true;
            mpd.renderState.depthStencilState.depthWriteEnable = true;
            mpd.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::LessOrEqual;

            mpd.MS = sc.ms_pbr_meshlet;     mpd.PS = sc.fs_pbr;     sc.pso_meshlet_pbr     = ctx.device->createMeshletPipeline(mpd, hdr_fbi);
            mpd.MS = sc.ms_pbr_ext_meshlet; mpd.PS = sc.fs_pbr_ext; sc.pso_meshlet_pbr_ext = ctx.device->createMeshletPipeline(mpd, hdr_fbi);

            // Phase 1.4: Hardware Early-Z meshlet PSOs paired with bit-exact Mesh Shader Z-Prepass
            mpd.renderState.depthStencilState.depthWriteEnable = false;
            mpd.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::Equal;
            mpd.MS = sc.ms_pbr_meshlet;     mpd.PS = sc.fs_pbr;     sc.pso_meshlet_pbr_earlyz     = ctx.device->createMeshletPipeline(mpd, hdr_fbi);
            mpd.MS = sc.ms_pbr_ext_meshlet; mpd.PS = sc.fs_pbr_ext; sc.pso_meshlet_pbr_ext_earlyz = ctx.device->createMeshletPipeline(mpd, hdr_fbi);

            // Phase 5.2: 64-Bit Visibility Buffer Meshlet Pipelines (zero overdraw shading!)
            if (sc.ms_vbuf_rigid && sc.ms_vbuf_pbr_ext && sc.ps_vbuf_opaque && sc.ps_vbuf_alpha && sc.vbuf_fb) {
                nvrhi::MeshletPipelineDesc vpd;
                vpd.primType = nvrhi::PrimitiveType::TriangleList;
                vpd.AS = sc.as_meshlet;
                vpd.bindingLayouts = { sc.bl_scene, sc.bl_bindless, sc.bl_meshlet_geom };
                vpd.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
                vpd.renderState.rasterState.frontCounterClockwise = true;
                vpd.renderState.depthStencilState.depthTestEnable = true;
                vpd.renderState.depthStencilState.depthWriteEnable = true;
                vpd.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::LessOrEqual;
                const auto &vb_fbi = sc.vbuf_fb->getFramebufferInfo();
                vpd.MS = sc.ms_vbuf_rigid;   vpd.PS = sc.ps_vbuf_opaque; sc.pso_vbuf_rigid         = ctx.device->createMeshletPipeline(vpd, vb_fbi);
                vpd.MS = sc.ms_vbuf_rigid;   vpd.PS = sc.ps_vbuf_alpha;  sc.pso_vbuf_rigid_alpha   = ctx.device->createMeshletPipeline(vpd, vb_fbi);
                vpd.MS = sc.ms_vbuf_pbr_ext; vpd.PS = sc.ps_vbuf_opaque; sc.pso_vbuf_pbr_ext       = ctx.device->createMeshletPipeline(vpd, vb_fbi);
                vpd.MS = sc.ms_vbuf_pbr_ext; vpd.PS = sc.ps_vbuf_alpha;  sc.pso_vbuf_pbr_ext_alpha = ctx.device->createMeshletPipeline(vpd, vb_fbi);
            }

            sc.mesh_shader_ready = (sc.pso_meshlet_pbr != nullptr && sc.pso_meshlet_pbr_ext != nullptr);
        }

        // Additive HDR VFX (RT0 = additive HDR, RT1 = write-masked off to preserve opaque MVs, RT2 = max reactive mask)
        nvrhi::GraphicsPipelineDesc vfx_d;
        vfx_d.VS = sc.vs_vfx;
        vfx_d.PS = sc.fs_vfx;
        vfx_d.primType = nvrhi::PrimitiveType::TriangleList;
        vfx_d.bindingLayouts = { sc.bl_vfx };
        vfx_d.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
        vfx_d.renderState.depthStencilState.depthTestEnable = true;
        vfx_d.renderState.depthStencilState.depthWriteEnable = false;
        vfx_d.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::Less;
        vfx_d.renderState.blendState.targets[0]
            .enableBlend()
            .setSrcBlend(nvrhi::BlendFactor::One)
            .setDestBlend(nvrhi::BlendFactor::One)
            .setBlendOp(nvrhi::BlendOp::Add)
            .setSrcBlendAlpha(nvrhi::BlendFactor::One)
            .setDestBlendAlpha(nvrhi::BlendFactor::One)
            .setBlendOpAlpha(nvrhi::BlendOp::Add);
        vfx_d.renderState.blendState.targets[1]
            .disableBlend()
            .setColorWriteMask(static_cast<nvrhi::ColorMask>(0));
        vfx_d.renderState.blendState.targets[2]
            .enableBlend()
            .setSrcBlend(nvrhi::BlendFactor::One)
            .setDestBlend(nvrhi::BlendFactor::One)
            .setBlendOp(nvrhi::BlendOp::Max)
            .setSrcBlendAlpha(nvrhi::BlendFactor::One)
            .setDestBlendAlpha(nvrhi::BlendFactor::One)
            .setBlendOpAlpha(nvrhi::BlendOp::Max);
        vfx_d.renderState.blendState.targets[3]
            .disableBlend()
            .setColorWriteMask(static_cast<nvrhi::ColorMask>(0));
        sc.pso_vfx = ctx.device->createGraphicsPipeline(vfx_d, hdr_fbi);

        // General World-Space Alpha-Blended Triangles (selection rings, water, smoke, clouds, hyperlanes)
        nvrhi::GraphicsPipelineDesc ab_d;
        ab_d.VS = sc.vs_alpha;
        ab_d.PS = sc.fs_alpha;
        ab_d.primType = nvrhi::PrimitiveType::TriangleList;
        ab_d.bindingLayouts = { sc.bl_alpha, sc.bl_bindless };
        ab_d.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
        ab_d.renderState.depthStencilState.depthTestEnable = true;
        ab_d.renderState.depthStencilState.depthWriteEnable = false;
        ab_d.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::LessOrEqual;
        ab_d.renderState.blendState.targets[0]
            .enableBlend()
            .setSrcBlend(nvrhi::BlendFactor::SrcAlpha)
            .setDestBlend(nvrhi::BlendFactor::InvSrcAlpha)
            .setBlendOp(nvrhi::BlendOp::Add)
            .setSrcBlendAlpha(nvrhi::BlendFactor::One)
            .setDestBlendAlpha(nvrhi::BlendFactor::InvSrcAlpha)
            .setBlendOpAlpha(nvrhi::BlendOp::Add);
        ab_d.renderState.blendState.targets[1]
            .disableBlend()
            .setColorWriteMask(static_cast<nvrhi::ColorMask>(0));
        ab_d.renderState.blendState.targets[2]
            .enableBlend()
            .setSrcBlend(nvrhi::BlendFactor::One)
            .setDestBlend(nvrhi::BlendFactor::One)
            .setBlendOp(nvrhi::BlendOp::Max)
            .setSrcBlendAlpha(nvrhi::BlendFactor::One)
            .setDestBlendAlpha(nvrhi::BlendFactor::One)
            .setBlendOpAlpha(nvrhi::BlendOp::Max);
        ab_d.renderState.blendState.targets[3]
            .disableBlend()
            .setColorWriteMask(static_cast<nvrhi::ColorMask>(0));
        sc.pso_alpha_blend = ctx.device->createGraphicsPipeline(ab_d, hdr_fbi);

        // General World-Space Additive HDR Triangles (shields, plumes, sparks, holograms, muzzle flashes)
        nvrhi::GraphicsPipelineDesc aa_d = ab_d;
        aa_d.renderState.blendState.targets[0]
            .enableBlend()
            .setSrcBlend(nvrhi::BlendFactor::One)
            .setDestBlend(nvrhi::BlendFactor::One)
            .setBlendOp(nvrhi::BlendOp::Add)
            .setSrcBlendAlpha(nvrhi::BlendFactor::One)
            .setDestBlendAlpha(nvrhi::BlendFactor::One)
            .setBlendOpAlpha(nvrhi::BlendOp::Add);
        sc.pso_alpha_add = ctx.device->createGraphicsPipeline(aa_d, hdr_fbi);

        // World-Space Tactical Lines (order lines, formation facing arrows, debug/wireframe)
        nvrhi::GraphicsPipelineDesc ln_d = ab_d;
        ln_d.VS = sc.vs_line;
        ln_d.PS = sc.fs_line;
        ln_d.primType = nvrhi::PrimitiveType::LineList;
        sc.pso_lines = ctx.device->createGraphicsPipeline(ln_d, hdr_fbi);
    }

    sc.pso_post_ldr      = build_post_pipeline(ctx, sc.ldr_fb->getFramebufferInfo());
    sc.pso_overlay_ldr   = build_overlay_pipeline(ctx, sc.ldr_fb->getFramebufferInfo());
    sc.pso_ui_vector_ldr = build_ui_vector_pipeline(ctx, sc.ldr_fb->getFramebufferInfo());

    // Initialize 3-frame non-blocking GPU pass timestamp query ring
    bool all_timers_ok = true;
    for (uint32_t s = 0u; s < kPassTimerRingSlots; ++s) {
        sc.pass_timer_ring[s].in_flight = false;
        for (uint32_t k = 0u; k < kPassTimerCount; ++k) {
            sc.pass_timer_ring[s].active[k] = false;
            sc.pass_timer_ring[s].queries[k] = ctx.device->createTimerQuery();
            if (!sc.pass_timer_ring[s].queries[k]) all_timers_ok = false;
        }
    }
    sc.pass_timers_ready = all_timers_ok;
    sc.pass_timer_write_idx = 0u;
    sc.pass_timings = {};

    return sc.pso_cull && sc.pso_cull_pass2 && sc.pso_hiz_mip0 && sc.pso_hiz_down &&
           sc.pso_pmrem && sc.pso_gtao && sc.pso_gtao_blur && sc.pso_bloom &&
           sc.pso_linear_depth && sc.pso_taau && sc.pso_rcas &&
           sc.pso_shadow && sc.pso_shadow_skinned && sc.pso_shadow_pbr &&
           sc.pso_sky && sc.pso_pbr && sc.pso_pbr_skinned && sc.pso_pbr_ext &&
           sc.pso_vfx && sc.pso_alpha_blend && sc.pso_alpha_add && sc.pso_lines &&
           sc.pso_post_ldr && sc.pso_overlay_ldr && sc.pso_ui_vector_ldr;
}

} // namespace threert_rhi

extern "C" {

uint32_t tr_rhi_upload_mesh(
    uint64_t handle,
    uint32_t slot,
    const TrRhiVertex *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    return threert_rhi::upload_mesh_to_mega_rigid(*ctx, slot, vertices, vertex_count, indices, index_count);
}

uint32_t tr_rhi_upload_skinned_mesh(
    uint64_t handle,
    uint32_t slot,
    uint32_t skin_slot,
    float bound_radius,
    const TrRhiSkinnedVertex *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    return threert_rhi::upload_mesh_to_mega_skinned(*ctx, slot, skin_slot, bound_radius, vertices, vertex_count, indices, index_count);
}

uint32_t tr_rhi_update_skin_palette(
    uint64_t handle,
    uint32_t skin_slot,
    const float *mat_floats,
    size_t float_count)
{
    if (!handle || skin_slot >= TR_RHI_MAX_SKIN_SLOTS || !mat_floats || float_count < 16u) {
        return 0u;
    }
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->skin_mats_buf) return 0u;
    auto &sc = *ctx->scene;
    const size_t max_floats = static_cast<size_t>(TR_RHI_MAX_BONES) * 16u;
    const size_t copy_floats = std::min(float_count, max_floats) & ~size_t(15u);
    if (copy_floats < 16u) return 0u;
    const size_t base_f = static_cast<size_t>(skin_slot) * TR_RHI_MAX_BONES * 16u;

    if (sc.skin_mats_curr.size() >= base_f + copy_floats) {
        float *dst_ptr = sc.skin_mats_curr.data() + base_f;
        std::memcpy(dst_ptr, mat_floats, copy_floats * sizeof(float));
        // Sanitize any non-finite / exploded bone matrix to identity so DXR skinned BLAS never sees NaN/Inf.
        const size_t n_bones = copy_floats / 16u;
        for (size_t b = 0u; b < n_bones; ++b) {
            float *bm = dst_ptr + b * 16u;
            bool ok = true;
            for (int k = 0; k < 16; ++k) {
                if (!std::isfinite(bm[k]) || std::fabs(bm[k]) > 1e5f) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                std::memset(bm, 0, 16u * sizeof(float));
                bm[0] = 1.0f; bm[5] = 1.0f; bm[10] = 1.0f; bm[15] = 1.0f;
            }
        }
        const uint16_t nb16 = static_cast<uint16_t>(n_bones);
        if (nb16 > sc.skin_slot_bone_count[skin_slot]) {
            sc.skin_slot_bone_count[skin_slot] = nb16;
        }
        const size_t word = skin_slot >> 6u;
        const uint64_t bit = 1ull << (skin_slot & 63u);
        if (!sc.skin_slot_seen[skin_slot]) {
            std::memcpy(sc.skin_mats_prev.data() + base_f, dst_ptr, copy_floats * sizeof(float));
            sc.skin_slot_seen[skin_slot] = true;
            sc.skin_slot_dirty_prev[word] |= bit;
        }
        sc.skin_slot_dirty_curr[word] |= bit;
        sc.skin_slot_updated_frame[word] |= bit;
        sc.skin_mats_dirty = true;
        sc.any_skin_active = true;
    }

    threert_rhi::rt_mark_skin_slot_dirty(*ctx, skin_slot);
    return 1u;
}

uint32_t tr_rhi_upload_pbr_mesh(
    uint64_t handle,
    uint32_t slot,
    const TrRhiPbrVertex *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    return threert_rhi::upload_mesh_to_mega_pbr(*ctx, slot, vertices, vertex_count, indices, index_count);
}

uint32_t tr_rhi_set_mesh_material(
    uint64_t handle,
    uint32_t slot,
    const TrRhiMeshMaterial *mat)
{
    if (!handle || slot >= TR_RHI_MAX_MESHES || !mat) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    ctx->scene->meshes[slot].mat = *mat;
    threert_rhi::rt_mark_mesh_info_dirty(*ctx);
    return 1u;
}

uint32_t tr_rhi_set_vfx(
    uint64_t handle,
    const TrRhiVfxInstance *vfx,
    size_t vfx_count)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    if (vfx_count == 0u || !vfx) {
        sc.vfx_count = 0u;
        sc.staged_vfx_dirty = false;
        return 1u;
    }
    const size_t n = std::min<size_t>(vfx_count, TR_RHI_MAX_VFX);
    sc.staged_vfx.resize(n);
    std::memcpy(sc.staged_vfx.data(), vfx, n * sizeof(TrRhiVfxInstance));
    sc.vfx_count = static_cast<uint32_t>(n);
    sc.staged_vfx_dirty = true;
    return 1u;
}

uint32_t tr_rhi_set_alpha_verts(
    uint64_t handle,
    const TrRhiAlphaVertex *verts,
    size_t alpha_vert_count,
    size_t additive_vert_count)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->alpha_verts_buf) return 0u;
    auto &sc = *ctx->scene;
    if (!verts || (alpha_vert_count == 0u && additive_vert_count == 0u)) {
        sc.alpha_blend_verts = 0u;
        sc.alpha_add_verts = 0u;
        sc.staged_alpha_dirty = false;
        return 1u;
    }
    const size_t n_blend = std::min<size_t>(alpha_vert_count, TR_RHI_MAX_ALPHA_VERTS);
    const size_t rem = TR_RHI_MAX_ALPHA_VERTS - n_blend;
    const size_t n_add = std::min<size_t>(additive_vert_count, rem);
    const size_t total = n_blend + n_add;
    if (total > 0u) {
        sc.staged_alpha.resize(total);
        std::memcpy(sc.staged_alpha.data(), verts, total * sizeof(TrRhiAlphaVertex));
        sc.staged_alpha_ref = nullptr;
        sc.staged_alpha_dirty = true;
    } else {
        sc.staged_alpha_ref = nullptr;
        sc.staged_alpha_dirty = false;
    }
    sc.alpha_blend_verts = static_cast<uint32_t>(n_blend);
    sc.alpha_add_verts = static_cast<uint32_t>(n_add);
    return 1u;
}

uint32_t tr_rhi_set_alpha_verts_ref(
    uint64_t handle,
    const TrRhiAlphaVertex *verts,
    size_t alpha_vert_count,
    size_t additive_vert_count)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->alpha_verts_buf) return 0u;
    auto &sc = *ctx->scene;
    if (!verts || (alpha_vert_count == 0u && additive_vert_count == 0u)) {
        sc.alpha_blend_verts = 0u;
        sc.alpha_add_verts = 0u;
        sc.staged_alpha_ref = nullptr;
        sc.staged_alpha_dirty = false;
        return 1u;
    }
    const size_t n_blend = std::min<size_t>(alpha_vert_count, TR_RHI_MAX_ALPHA_VERTS);
    const size_t rem = TR_RHI_MAX_ALPHA_VERTS - n_blend;
    const size_t n_add = std::min<size_t>(additive_vert_count, rem);
    sc.staged_alpha_ref = (n_blend + n_add > 0u) ? verts : nullptr;
    sc.staged_alpha_dirty = (sc.staged_alpha_ref != nullptr);
    sc.alpha_blend_verts = static_cast<uint32_t>(n_blend);
    sc.alpha_add_verts = static_cast<uint32_t>(n_add);
    return 1u;
}

uint32_t tr_rhi_set_static_alpha_verts(
    uint64_t handle,
    const TrRhiAlphaVertex *verts,
    size_t alpha_vert_count,
    size_t additive_vert_count)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->static_alpha_verts_buf) return 0u;
    auto &sc = *ctx->scene;
    if (!verts || (alpha_vert_count == 0u && additive_vert_count == 0u)) {
        sc.static_alpha_blend_verts = 0u;
        sc.static_alpha_add_verts = 0u;
        sc.staged_static_alpha.clear();
        sc.staged_static_alpha.shrink_to_fit();
        sc.staged_static_alpha_dirty = false;
        return 1u;
    }
    const size_t n_blend = std::min<size_t>(alpha_vert_count, TR_RHI_MAX_STATIC_ALPHA_VERTS);
    const size_t rem = TR_RHI_MAX_STATIC_ALPHA_VERTS - n_blend;
    const size_t n_add = std::min<size_t>(additive_vert_count, rem);
    const size_t total = n_blend + n_add;
    if (total > 0u) {
        sc.staged_static_alpha.resize(total);
        std::memcpy(sc.staged_static_alpha.data(), verts, total * sizeof(TrRhiAlphaVertex));
        sc.staged_static_alpha_dirty = true;
    } else {
        sc.staged_static_alpha.clear();
        sc.staged_static_alpha.shrink_to_fit();
        sc.staged_static_alpha_dirty = false;
    }
    sc.static_alpha_blend_verts = static_cast<uint32_t>(n_blend);
    sc.static_alpha_add_verts = static_cast<uint32_t>(n_add);
    return 1u;
}

uint32_t tr_rhi_clear_static_alpha_verts(uint64_t handle) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    sc.static_alpha_blend_verts = 0u;
    sc.static_alpha_add_verts = 0u;
    sc.staged_static_alpha.clear();
    sc.staged_static_alpha.shrink_to_fit();
    sc.staged_static_alpha_dirty = false;
    return 1u;
}

uint32_t tr_rhi_set_line_verts(
    uint64_t handle,
    const TrRhiLineVertex *verts,
    size_t vert_count)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->line_verts_buf) return 0u;
    auto &sc = *ctx->scene;
    if (!verts || vert_count < 2u) {
        sc.line_verts = 0u;
        sc.staged_lines_dirty = false;
        return 1u;
    }
    const size_t n = std::min<size_t>(vert_count, TR_RHI_MAX_LINE_VERTS) & ~size_t(1u);
    if (n >= 2u) {
        sc.staged_lines.resize(n);
        std::memcpy(sc.staged_lines.data(), verts, n * sizeof(TrRhiLineVertex));
        sc.staged_lines_dirty = true;
    } else {
        sc.staged_lines_dirty = false;
    }
    sc.line_verts = static_cast<uint32_t>(n);
    return 1u;
}

uint32_t tr_rhi_set_overlay_verts(
    uint64_t handle,
    const TrRhiOverlayVertex *verts,
    size_t vert_count)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->overlay_verts_buf) return 0u;
    auto &sc = *ctx->scene;
    if (!verts || vert_count < 3u) {
        sc.overlay_verts = 0u;
        sc.staged_overlay_dirty = false;
        return 1u;
    }
    const size_t n = std::min<size_t>(vert_count, TR_RHI_MAX_OVERLAY_VERTS);
    const size_t tri_n = n - (n % 3u);
    if (tri_n >= 3u) {
        sc.staged_overlay.resize(tri_n);
        std::memcpy(sc.staged_overlay.data(), verts, tri_n * sizeof(TrRhiOverlayVertex));
        sc.staged_overlay_ref = nullptr;
        sc.staged_overlay_dirty = true;
    } else {
        sc.staged_overlay_ref = nullptr;
        sc.staged_overlay_dirty = false;
    }
    sc.overlay_verts = static_cast<uint32_t>(tri_n);
    return 1u;
}

uint32_t tr_rhi_set_overlay_verts_ref(
    uint64_t handle,
    const TrRhiOverlayVertex *verts,
    size_t vert_count)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->overlay_verts_buf) return 0u;
    auto &sc = *ctx->scene;
    if (!verts || vert_count < 3u) {
        sc.overlay_verts = 0u;
        sc.staged_overlay_ref = nullptr;
        sc.staged_overlay_dirty = false;
        return 1u;
    }
    const size_t n = std::min<size_t>(vert_count, TR_RHI_MAX_OVERLAY_VERTS);
    const size_t tri_n = n - (n % 3u);
    sc.staged_overlay_ref = (tri_n >= 3u) ? verts : nullptr;
    sc.staged_overlay_dirty = (sc.staged_overlay_ref != nullptr);
    sc.overlay_verts = static_cast<uint32_t>(tri_n);
    return 1u;
}

uint32_t tr_rhi_set_static_instances(
    uint64_t handle,
    const TrRhiInstance *instances,
    size_t instance_count,
    const uint32_t *mesh_offsets,
    size_t mesh_offsets_len,
    const uint32_t *mesh_counts,
    size_t mesh_counts_len)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    if (!instances || instance_count == 0u || !mesh_offsets || !mesh_counts) {
        sc.static_instances_cpu.clear();
        sc.static_mesh_offsets.clear();
        sc.static_mesh_counts.clear();
        sc.static_gpu_dirty = false;
        sc.static_tlas_dirty = true;
        return 1u;
    }
    const size_t n_inst = std::min<size_t>(instance_count, sc.instance_cap);
    const size_t n_m = std::min<size_t>({ mesh_offsets_len, mesh_counts_len, static_cast<size_t>(TR_RHI_MAX_MESHES) });
    sc.static_instances_cpu.assign(instances, instances + n_inst);
    sc.static_mesh_offsets.assign(mesh_offsets, mesh_offsets + n_m);
    sc.static_mesh_counts.assign(mesh_counts, mesh_counts + n_m);
    sc.static_gpu_dirty = true;
    sc.static_tlas_dirty = true;
    return 1u;
}

uint32_t tr_rhi_clear_static_instances(uint64_t handle) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    sc.static_instances_cpu.clear();
    sc.static_mesh_offsets.clear();
    sc.static_mesh_counts.clear();
    sc.static_gpu_dirty = false;
    sc.static_tlas_dirty = true;
    return 1u;
}

uint32_t tr_rhi_render_scene_rgba8(
    uint64_t handle,
    const TrRhiSceneParams *params,
    const float *frustum_planes,
    size_t frustum_planes_len,
    const TrRhiInstance *instances,
    size_t instance_count,
    const uint32_t *mesh_offsets,
    size_t mesh_offsets_len,
    const uint32_t *mesh_counts,
    size_t mesh_counts_len,
    const TrRhiPointLight *lights,
    size_t light_count,
    uint8_t *rgba_out,
    size_t rgba_len,
    TrRhiFrameStats *stats_out)
{
    if (!handle || !params || !rgba_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    const size_t need = static_cast<size_t>(ctx->width) * ctx->height * 4u;
    if (rgba_len < need) return 0u;

    const uint64_t t0 = threert_rhi::now_us();
    const uint32_t draws = threert_rhi::encode_scene_frame(
        *ctx, params, frustum_planes, frustum_planes_len,
        instances, instance_count, mesh_offsets, mesh_offsets_len,
        mesh_counts, mesh_counts_len, lights, light_count,
        true, true, nullptr, nullptr, ctx->width, ctx->height, 0u);
    ctx->device->waitForIdle();
    const uint64_t t1 = threert_rhi::now_us();

    size_t row_pitch = 0u;
    nvrhi::TextureSlice slice;
    slice.width = ctx->width;
    slice.height = ctx->height;
    void *mapped = ctx->device->mapStagingTexture(ctx->scene->ldr_staging, slice, nvrhi::CpuAccessMode::Read, &row_pitch);
    if (!mapped) return 0u;

    const size_t dst_row = static_cast<size_t>(ctx->width) * 4u;
    const auto *src = static_cast<const uint8_t *>(mapped);
    for (uint32_t y = 0u; y < ctx->height; ++y) {
        std::memcpy(rgba_out + static_cast<size_t>(y) * dst_row, src + static_cast<size_t>(y) * row_pitch, dst_row);
    }
    ctx->device->unmapStagingTexture(ctx->scene->ldr_staging);
    const uint64_t t2 = threert_rhi::now_us();

    if (stats_out) {
        stats_out->compute_render_us = t1 - t0;
        stats_out->readback_us = t2 - t1;
        stats_out->total_us = t2 - t0;
        stats_out->instance_count = static_cast<uint32_t>(std::min<size_t>(
            ctx->scene->static_instances_cpu.size() + instance_count + ctx->scene->phase5_stats.retained_entities_active,
            ctx->scene->instance_cap));
        stats_out->draw_calls = draws;
        stats_out->backend_id = ctx->caps.backend_id;
        stats_out->status = 0u;
    }
    return 1u;
}

uint32_t tr_rhi_render_scene_present(
    uint64_t handle,
    const TrRhiSceneParams *params,
    const float *frustum_planes,
    size_t frustum_planes_len,
    const TrRhiInstance *instances,
    size_t instance_count,
    const uint32_t *mesh_offsets,
    size_t mesh_offsets_len,
    const uint32_t *mesh_counts,
    size_t mesh_counts_len,
    const TrRhiPointLight *lights,
    size_t light_count,
    TrRhiFrameStats *stats_out)
{
    if (!handle || !params) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || ctx->swapchain_fbs.empty() || !ctx->scene->pso_post_surface) {
        return 0u;
    }

    if (ctx->caps.backend_id == TR_RHI_BACKEND_VULKAN) {
        const uint64_t t0 = threert_rhi::now_us();
        uint32_t idx = 0u;
        if (!threert_rhi::vulkan_acquire_backbuffer(*ctx, idx)) return 0u;
        uint32_t output_mode = (ctx->swapchain_nvrhi_fmt == nvrhi::Format::SRGBA8_UNORM ||
                                ctx->swapchain_nvrhi_fmt == nvrhi::Format::SBGRA8_UNORM) ? 0u : 1u;
        const uint32_t draws = threert_rhi::encode_scene_frame(
            *ctx, params, frustum_planes, frustum_planes_len,
            instances, instance_count, mesh_offsets, mesh_offsets_len,
            mesh_counts, mesh_counts_len, lights, light_count,
            false, true, ctx->swapchain_fbs[idx], ctx->scene->pso_post_surface,
            ctx->surface_w, ctx->surface_h, output_mode);
        if (!threert_rhi::vulkan_present_backbuffer(*ctx, idx)) return 0u;
        const uint64_t t1 = threert_rhi::now_us();
        if (stats_out) {
            stats_out->compute_render_us = t1 - t0;
            stats_out->readback_us = 0u;
            stats_out->total_us = t1 - t0;
            stats_out->instance_count = static_cast<uint32_t>(std::min<size_t>(
                ctx->scene->static_instances_cpu.size() + instance_count + ctx->scene->phase5_stats.retained_entities_active,
                ctx->scene->instance_cap));
            stats_out->draw_calls = draws;
            stats_out->backend_id = ctx->caps.backend_id;
            stats_out->status = 0u;
        }
        return 1u;
    }

    if (!ctx->swapchain) {
        return 0u;
    }

    const uint64_t t0 = threert_rhi::now_us();
    const uint32_t idx = ctx->swapchain->GetCurrentBackBufferIndex();
    if (idx >= ctx->swapchain_fbs.size()) return 0u;

    uint32_t output_mode = 1u; // RGBA8_UNORM manual sRGB encode
    if (ctx->swapchain_dxgi_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT)     output_mode = 2u; // scRGB linear
    else if (ctx->swapchain_dxgi_fmt == DXGI_FORMAT_R10G10B10A2_UNORM) output_mode = 3u; // HDR10 PQ

    const uint64_t fidx = ctx->scene->frame_index;
    threert_rhi::upscaler_reflex_marker(*ctx, TR_RHI_REFLEX_MARKER_SUBMIT_START, fidx);
    const uint32_t draws = threert_rhi::encode_scene_frame(
        *ctx, params, frustum_planes, frustum_planes_len,
        instances, instance_count, mesh_offsets, mesh_offsets_len,
        mesh_counts, mesh_counts_len, lights, light_count,
        false, true, ctx->swapchain_fbs[idx], ctx->scene->pso_post_surface,
        ctx->surface_w, ctx->surface_h, output_mode);
    threert_rhi::upscaler_reflex_marker(*ctx, TR_RHI_REFLEX_MARKER_SUBMIT_END, fidx);
    const uint64_t t_enc = threert_rhi::now_us();

    UINT sync_interval = (ctx->surface_mode == TR_RHI_SURFACE_DCOMP) ? 0u : (ctx->surface_vsync ? 1u : 0u);
    // With triple-buffered FLIP_DISCARD on DirectComposition, Present(0, 0) never blocks the UI thread
    // and guarantees the latest 3D camera frame is never dropped by DXGI_ERROR_WAS_STILL_DRAWING.
    UINT present_flags = (ctx->surface_mode == TR_RHI_SURFACE_DCOMP)
        ? 0u
        : ((ctx->surface_mode == TR_RHI_SURFACE_HWND && sync_interval == 0u && ctx->caps.tearing_supported)
            ? DXGI_PRESENT_ALLOW_TEARING
            : 0u);
    threert_rhi::upscaler_reflex_marker(*ctx, TR_RHI_REFLEX_MARKER_PRESENT_START, fidx);
    HRESULT hr = S_OK;
    if (ctx->swapchain_occluded) {
        hr = ctx->swapchain->Present(0u, DXGI_PRESENT_TEST);
        if (hr != DXGI_STATUS_OCCLUDED) {
            ctx->swapchain_occluded = false;
            hr = ctx->swapchain->Present(sync_interval, present_flags);
        }
    } else {
        hr = ctx->swapchain->Present(sync_interval, present_flags);
        if (hr == DXGI_STATUS_OCCLUDED) {
            ctx->swapchain_occluded = true;
        }
    }
    threert_rhi::upscaler_reflex_marker(*ctx, TR_RHI_REFLEX_MARKER_PRESENT_END, fidx);
    if (hr == DXGI_ERROR_WAS_STILL_DRAWING || hr == DXGI_STATUS_OCCLUDED) {
        // Window occluded or DWM flip queue throttled; skip Commit() so UI thread stays 100% responsive.
    } else if (FAILED(hr)) {
        return 0u;
    } else if (ctx->dcomp_device) {
        ctx->dcomp_device->Commit();
    }
    const uint64_t t1 = threert_rhi::now_us();

    if (stats_out) {
        stats_out->compute_render_us = t_enc - t0;
        stats_out->readback_us = 0u; // Zero CPU readback!
        stats_out->total_us = t1 - t0;
        stats_out->instance_count = static_cast<uint32_t>(std::min<size_t>(
            ctx->scene->static_instances_cpu.size() + instance_count + ctx->scene->phase5_stats.retained_entities_active,
            ctx->scene->instance_cap));
        stats_out->draw_calls = draws;
        stats_out->backend_id = ctx->caps.backend_id;
        stats_out->status = 0u;
    }
    return 1u;
}

uint32_t tr_rhi_bench_scene_gpu(
    uint64_t handle,
    uint32_t frames,
    const TrRhiSceneParams *params,
    const float *frustum_planes,
    size_t frustum_planes_len,
    const TrRhiInstance *instances,
    size_t instance_count,
    const uint32_t *mesh_offsets,
    size_t mesh_offsets_len,
    const uint32_t *mesh_counts,
    size_t mesh_counts_len,
    const TrRhiPointLight *lights,
    size_t light_count,
    TrRhiFrameStats *stats_out)
{
    if (!handle || !params || frames == 0u) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;

    // Warmup frame: uploads static scene instances/lights, bakes cached PMREM, primes Hi-Z pyramid
    uint32_t draws = threert_rhi::encode_scene_frame(
        *ctx, params, frustum_planes, frustum_planes_len,
        instances, instance_count, mesh_offsets, mesh_offsets_len,
        mesh_counts, mesh_counts_len, lights, light_count,
        false, true, nullptr, nullptr, ctx->width, ctx->height, 0u);
    ctx->device->waitForIdle();

    const uint64_t t0 = threert_rhi::now_us();
    for (uint32_t f = 0u; f < frames; ++f) {
        draws = threert_rhi::encode_scene_frame(
            *ctx, params, frustum_planes, frustum_planes_len,
            instances, instance_count, mesh_offsets, mesh_offsets_len,
            mesh_counts, mesh_counts_len, lights, light_count,
            false, false, nullptr, nullptr, ctx->width, ctx->height, 0u);
    }
    ctx->device->waitForIdle();
    const uint64_t elapsed = threert_rhi::now_us() - t0;
    const uint64_t avg_us = std::max<uint64_t>(elapsed / frames, 1u);

    if (stats_out) {
        stats_out->compute_render_us = avg_us;
        stats_out->readback_us = 0u;
        stats_out->total_us = avg_us;
        stats_out->instance_count = static_cast<uint32_t>(std::min<size_t>(instance_count, ctx->scene->instance_cap));
        stats_out->draw_calls = draws;
        stats_out->backend_id = ctx->caps.backend_id;
        stats_out->status = 0u;
    }
    return 1u;
}

// ============================================================================
// Phase 3 C-ABI Entry Points — Temporal Upscaler, Motion Vectors, Reflex & True HDR
// ============================================================================

uint32_t tr_rhi_configure_temporal(uint64_t handle, const TrRhiTemporalConfig *cfg) {
    if (!handle || !cfg) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;

    TrRhiTemporalConfig next = *cfg;
    if (next.display_width == 0u)  next.display_width  = sc.display_w;
    if (next.display_height == 0u) next.display_height = sc.display_h;
    if (next.hdr_peak_nits < 100.0f)   next.hdr_peak_nits   = (ctx->caps.hdr_max_nits > 200.0f) ? ctx->caps.hdr_max_nits : 1000.0f;
    if (next.hdr_paper_white < 40.0f)  next.hdr_paper_white = 250.0f;
    if (next.camera_near <= 0.001f)    next.camera_near     = 0.25f;
    if (next.camera_far <= next.camera_near + 1.0f) next.camera_far = 360.0f;
    if (next.camera_fov_y <= 0.05f)    next.camera_fov_y    = 0.86f;
    if (next.frame_delta_ms <= 0.1f)   next.frame_delta_ms  = 16.67f;
    if (next.exposure_bias <= 0.001f)  next.exposure_bias   = 1.0f;
    next.sharpness = std::clamp(next.sharpness, 0.0f, 1.0f);

    const uint32_t active_up = threert_rhi::select_active_upscaler(*ctx, next.upscaler_mode);
    uint32_t rw = next.display_width, rh = next.display_height;
    threert_rhi::compute_render_resolution(next.display_width, next.display_height, active_up, next.quality_mode, rw, rh);
    sc.drs_base_render_w = rw;
    sc.drs_base_render_h = rh;
    if (sc.phase11_cfg.drs_target_fps > 0u && active_up != TR_RHI_UPSCALER_OFF) {
        const float s = std::clamp(sc.drs_scale_curr, std::clamp(sc.phase11_cfg.drs_min_scale, 0.50f, 1.0f), 1.0f);
        rw = std::clamp((static_cast<uint32_t>(std::round(static_cast<float>(rw) * s)) + 1u) & ~1u, 320u, next.display_width);
        rh = std::clamp((static_cast<uint32_t>(std::round(static_cast<float>(rh) * s)) + 1u) & ~1u, 180u, next.display_height);
    } else {
        sc.drs_scale_curr = 1.0f;
    }

    const bool res_changed = (rw != sc.render_w || rh != sc.render_h ||
                              next.display_width != sc.display_w || next.display_height != sc.display_h);
    const bool mode_changed = (next.upscaler_mode != sc.temporal_cfg.upscaler_mode ||
                               next.quality_mode != sc.temporal_cfg.quality_mode);

    sc.temporal_cfg = next;
    if (res_changed) {
        if (!threert_rhi::rebuild_scene_resolution_targets(*ctx, rw, rh, next.display_width, next.display_height)) {
            return 0u;
        }
    }
    if (res_changed || mode_changed || next.reset_history != 0u) {
        sc.temporal_reset_pending = true;
    }

    threert_rhi::configure_upscaler_backend(*ctx, active_up, next.quality_mode, rw, rh, next.display_width, next.display_height);

    sc.temporal_stats.requested_upscaler = next.upscaler_mode;
    sc.temporal_stats.active_upscaler    = active_up;
    sc.temporal_stats.quality_mode       = next.quality_mode;
    sc.temporal_stats.render_width       = sc.render_w;
    sc.temporal_stats.render_height      = sc.render_h;
    sc.temporal_stats.display_width      = sc.display_w;
    sc.temporal_stats.display_height     = sc.display_h;
    sc.temporal_stats.available_backends = threert_rhi::upscaler_available_mask(*ctx);
    sc.temporal_stats.reflex_active      = threert_rhi::upscaler_reflex_active(*ctx) ? 1u : 0u;
    return 1u;
}

uint32_t tr_rhi_set_instance_ids(uint64_t handle, const uint64_t *entity_ids, size_t count) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    if (!entity_ids || count == 0u) {
        ctx->scene->pending_entity_ids.clear();
        return 1u;
    }
    const size_t n = std::min<size_t>(count, ctx->scene->instance_cap);
    ctx->scene->pending_entity_ids.assign(entity_ids, entity_ids + n);
    return 1u;
}

uint32_t tr_rhi_reset_temporal_history(uint64_t handle) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    ctx->scene->temporal_reset_pending = true;
    ctx->scene->has_prev_frame = false;
    ctx->scene->entity_history.clear();
    ctx->scene->foliage_stamps_reset = true;
    ctx->scene->staged_foliage_stamps.clear();
    threert_rhi::reset_phase4_history(*ctx);
    threert_rhi::reset_phase5_rt_history(*ctx);
    return 1u;
}

uint32_t tr_rhi_temporal_stats(uint64_t handle, TrRhiTemporalStats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    *stats_out = ctx->scene->temporal_stats;
    return 1u;
}

uint32_t tr_rhi_reflex_sleep(uint64_t handle) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    return threert_rhi::upscaler_reflex_sleep(*ctx) ? 1u : 0u;
}

uint32_t tr_rhi_reflex_set_fps_cap(uint64_t handle, uint32_t fps_cap) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    return threert_rhi::upscaler_reflex_set_fps_cap(*ctx, fps_cap) ? 1u : 0u;
}

uint32_t tr_rhi_reflex_marker(uint64_t handle, uint32_t marker_kind) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    threert_rhi::upscaler_reflex_marker(*ctx, marker_kind, ctx->scene->frame_index);
    return 1u;
}

uint32_t tr_rhi_configure_weather(uint64_t handle, const TrRhiWeatherConfig *cfg) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    if (!cfg) {
        ctx->scene->weather_cfg = {};
    } else {
        ctx->scene->weather_cfg = *cfg;
    }
    return 1u;
}

uint32_t tr_rhi_query_pass_timings(uint64_t handle, TrRhiPassTimings *timings_out) {
    if (!handle || !timings_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) {
        *timings_out = {};
        return 0u;
    }
    threert_rhi::poll_pass_timer_ring(*ctx);
    *timings_out = ctx->scene->pass_timings;
    return 1u;
}

uint32_t tr_rhi_configure_nextgen(uint64_t handle, const TrRhiNextGenConfig *cfg) {
    if (!handle || !cfg) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    TrRhiNextGenConfig next = *cfg;
    if (next.frame_gen_mode > TR_RHI_FG_FSR3) next.frame_gen_mode = TR_RHI_FG_OFF;
    if (next.max_smoke_domains == 0u || next.max_smoke_domains > TR_RHI_MAX_SMOKE_DOMAINS) {
        next.max_smoke_domains = TR_RHI_MAX_SMOKE_DOMAINS;
    }
    if (next.asset_override_max_scope > 2u) next.asset_override_max_scope = 2u;
    const bool fg_changed = (next.frame_gen_mode != sc.nextgen_cfg.frame_gen_mode);
    const bool rr_changed = (next.ray_reconstruction_mode != sc.nextgen_cfg.ray_reconstruction_mode);
    const bool scope_changed = (next.asset_override_max_scope != sc.nextgen_cfg.asset_override_max_scope);
    sc.nextgen_cfg = next;
    if (scope_changed) {
        sc.asset_overrides_applied = 0u;
    }
    sc.nextgen_stats.asset_override_max_scope = sc.nextgen_cfg.asset_override_max_scope;
    if (fg_changed || rr_changed) {
        const uint32_t active_up = threert_rhi::select_active_upscaler(*ctx, sc.temporal_cfg.upscaler_mode);
        threert_rhi::configure_upscaler_backend(*ctx, active_up, sc.temporal_cfg.quality_mode, sc.render_w, sc.render_h, sc.display_w, sc.display_h);
    }
    threert_rhi::upscaler_sync_nextgen_stats(*ctx);
    return 1u;
}

uint32_t tr_rhi_nextgen_stats(uint64_t handle, TrRhiNextGenStats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) {
        *stats_out = {};
        return 0u;
    }
    threert_rhi::upscaler_sync_nextgen_stats(*ctx);
    ctx->scene->nextgen_stats.asset_overrides_registered = static_cast<uint32_t>(ctx->scene->asset_overrides.size());
    ctx->scene->nextgen_stats.asset_overrides_applied    = ctx->scene->asset_overrides_applied;
    ctx->scene->nextgen_stats.asset_override_max_scope   = ctx->scene->nextgen_cfg.asset_override_max_scope;
    *stats_out = ctx->scene->nextgen_stats;
    return 1u;
}

uint32_t tr_rhi_set_foliage_stamps(
    uint64_t handle,
    float world_min_x,
    float world_min_z,
    float world_span,
    float dt_sec,
    const TrRhiFoliageStamp *stamps,
    uint32_t count,
    uint32_t reset)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    if (world_span > 1.0f && std::isfinite(world_min_x) && std::isfinite(world_min_z) && std::isfinite(world_span)) {
        const bool bounds_changed =
            std::fabs(sc.foliage_world_min_x - world_min_x) > 1.0f ||
            std::fabs(sc.foliage_world_min_z - world_min_z) > 1.0f ||
            std::fabs(sc.foliage_world_span - world_span) > 1.0f;
        sc.foliage_world_min_x = world_min_x;
        sc.foliage_world_min_z = world_min_z;
        sc.foliage_world_span  = world_span;
        if (bounds_changed) sc.foliage_stamps_reset = true;
    }
    if (dt_sec > 0.0001f && dt_sec < 0.25f) {
        sc.foliage_dt_sec = dt_sec;
    }
    if (reset != 0u) {
        sc.foliage_stamps_reset = true;
    }
    const size_t n = (stamps && count > 0u) ? std::min<size_t>(static_cast<size_t>(count), TR_RHI_MAX_FOLIAGE_STAMPS) : 0u;
    sc.staged_foliage_stamps.resize(n);
    if (n > 0u) {
        std::memcpy(sc.staged_foliage_stamps.data(), stamps, n * sizeof(TrRhiFoliageStamp));
    }
    sc.foliage_stamps_dirty = true;
    return 1u;
}

// ============================================================================
// Phase 5 Core Engine C-ABI — Config, Stats & Retained Delta Scene Graph
// ============================================================================

uint32_t tr_rhi_configure_phase5(uint64_t handle, const TrRhiPhase5Config *cfg) {
    if (!handle || !cfg) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    TrRhiPhase5Config next = *cfg;
    if (next.gpu_vfx_max_particles == 0u) next.gpu_vfx_max_particles = TR_RHI_DEFAULT_GPU_PARTICLES;
    next.gpu_vfx_max_particles = std::clamp(next.gpu_vfx_max_particles, 4096u, TR_RHI_MAX_GPU_PARTICLES);
    if (next.vram_budget_mb == 0u) next.vram_budget_mb = 1536u;
    sc.phase5_cfg = next;
    return 1u;
}

uint32_t tr_rhi_phase5_stats(uint64_t handle, TrRhiPhase5Stats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) {
        *stats_out = {};
        return 0u;
    }
    auto &sc = *ctx->scene;
    sc.phase5_stats.meshlet_cache_hits   = sc.meshlet_cache_hits.load(std::memory_order_relaxed);
    sc.phase5_stats.meshlet_cache_misses = sc.meshlet_cache_misses.load(std::memory_order_relaxed);
    sc.phase5_stats.meshlet_cache_writes = sc.meshlet_cache_writes.load(std::memory_order_relaxed);
    sc.phase5_stats.bindless_evictions   = sc.bindless_evictions_total;
    uint64_t vram_bytes = 0ull;
    for (const auto &e : sc.bindless_entries) {
        if (e.alive) vram_bytes += e.vram_bytes;
    }
    sc.phase5_stats.vram_bindless_mb = static_cast<uint32_t>(vram_bytes / (1024ull * 1024ull));
    *stats_out = sc.phase5_stats;
    return 1u;
}

uint32_t tr_rhi_entity_upsert_batch(uint64_t handle, const TrRhiEntityUpsert *items, size_t count) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    if (!items || count == 0u) return 1u;
    auto &sc = *ctx->scene;
    for (size_t i = 0u; i < count; ++i) {
        const auto &it = items[i];
        if (it.entity_id == 0ull || it.mesh_slot >= TR_RHI_MAX_MESHES) continue;
        auto found = sc.retained_entity_index.find(it.entity_id);
        if (found != sc.retained_entity_index.end()) {
            auto &dst = sc.retained_entities[found->second];
            dst.mesh_slot = it.mesh_slot;
            dst.flags = it.flags;
            dst.inst = it.inst;
            dst.inst.mat_meta[2] = static_cast<float>(it.mesh_slot);
        } else if (sc.retained_entities.size() < sc.instance_cap) {
            const size_t idx = sc.retained_entities.size();
            threert_rhi::RetainedDynamicEntity e = {};
            e.entity_id = it.entity_id;
            e.mesh_slot = it.mesh_slot;
            e.flags = it.flags;
            e.inst = it.inst;
            e.inst.mat_meta[2] = static_cast<float>(it.mesh_slot);
            sc.retained_entities.push_back(e);
            sc.retained_entity_index[it.entity_id] = idx;
        }
    }
    sc.retained_entities_dirty = true;
    return 1u;
}

uint32_t tr_rhi_entity_remove_batch(uint64_t handle, const uint64_t *entity_ids, size_t count) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    if (!entity_ids || count == 0u) return 1u;
    auto &sc = *ctx->scene;
    for (size_t i = 0u; i < count; ++i) {
        auto found = sc.retained_entity_index.find(entity_ids[i]);
        if (found == sc.retained_entity_index.end()) continue;
        const size_t idx = found->second;
        const size_t last = sc.retained_entities.size() - 1u;
        if (idx != last) {
            sc.retained_entities[idx] = sc.retained_entities[last];
            sc.retained_entity_index[sc.retained_entities[idx].entity_id] = idx;
        }
        sc.retained_entities.pop_back();
        sc.retained_entity_index.erase(found);
    }
    sc.retained_entities_dirty = true;
    return 1u;
}

uint32_t tr_rhi_entity_update_transforms(uint64_t handle, const TrRhiEntityDelta *deltas, size_t count) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    if (!deltas || count == 0u) return 1u;
    auto &sc = *ctx->scene;
    uint32_t applied = 0u;
    for (size_t i = 0u; i < count; ++i) {
        const auto &d = deltas[i];
        auto found = sc.retained_entity_index.find(d.entity_id);
        if (found == sc.retained_entity_index.end()) continue;
        auto &dst = sc.retained_entities[found->second];
        if ((d.flags & 1u) != 0u) {
            float *m = dst.inst.model;
            m[0] = d.model_3x4[0];  m[1] = d.model_3x4[1];  m[2] = d.model_3x4[2];   m[3] = 0.0f;
            m[4] = d.model_3x4[3];  m[5] = d.model_3x4[4];  m[6] = d.model_3x4[5];   m[7] = 0.0f;
            m[8] = d.model_3x4[6];  m[9] = d.model_3x4[7];  m[10] = d.model_3x4[8];  m[11] = 0.0f;
            m[12] = d.model_3x4[9]; m[13] = d.model_3x4[10]; m[14] = d.model_3x4[11]; m[15] = 1.0f;
        }
        if ((d.flags & 2u) != 0u) {
            dst.inst.color_emissive[3] = d.emissive_w;
        }
        ++applied;
    }
    sc.retained_delta_updates_acc += applied;
    return 1u;
}

uint32_t tr_rhi_entity_clear_all(uint64_t handle) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    sc.retained_entities.clear();
    sc.retained_entity_index.clear();
    sc.retained_entities_dirty = false;
    sc.retained_delta_updates_acc = 0u;
    return 1u;
}

// ============================================================================
// Phase 6 Lighting, Atmosphere, HDR & Path-Traced Photo Mode C-ABI
// ============================================================================

uint32_t tr_rhi_configure_phase6(uint64_t handle, const TrRhiPhase6Config *cfg) {
    if (!handle || !cfg) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    const bool pt_toggled = (cfg->pathtrace_enabled != sc.phase6_cfg.pathtrace_enabled);
    TrRhiPhase6Config next = *cfg;
    if (next.pathtrace_max_bounces == 0u) next.pathtrace_max_bounces = 4u;
    next.pathtrace_max_bounces = std::clamp(next.pathtrace_max_bounces, 1u, 4u);
    if (next.restir_spatial_passes > 2u) next.restir_spatial_passes = 2u;
    if (next.cluster_lod_error_px <= 0.0f) next.cluster_lod_error_px = 1.25f;
    next.hdr_shadow_lift = std::clamp(next.hdr_shadow_lift, -1.0f, 1.0f);
    if (next.cloud_base_alt <= 0.0f) next.cloud_base_alt = 180.0f;
    if (next.cloud_top_alt <= next.cloud_base_alt + 20.0f) next.cloud_top_alt = next.cloud_base_alt + 160.0f;
    if (next.cloud_density <= 0.0f) next.cloud_density = 1.0f;
    next.cloud_shadow_strength = std::clamp(next.cloud_shadow_strength, 0.0f, 1.0f);
    if (next.pathtrace_focus_dist <= 0.5f) next.pathtrace_focus_dist = 60.0f;
    sc.phase6_cfg = next;
    if (pt_toggled || next.pathtrace_reset != 0u) {
        threert_rhi::reset_phase6_pathtrace_accum(*ctx);
    }
    return 1u;
}

uint32_t tr_rhi_phase6_stats(uint64_t handle, TrRhiPhase6Stats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) {
        *stats_out = {};
        return 0u;
    }
    auto &sc = *ctx->scene;
    // Non-blocking 2-slot Cluster LOD GPU counter readback (zero waitForIdle stalls!)
    for (uint32_t off = 0u; off < 2u; ++off) {
        const uint32_t slot = (sc.lod_stats_write_idx + off) & 1u;
        if (sc.lod_stats_in_flight[slot] && sc.lod_stats_event[slot] && sc.lod_stats_staging[slot]) {
            if (ctx->device->pollEventQuery(sc.lod_stats_event[slot])) {
                if (const auto *m = static_cast<const uint32_t *>(ctx->device->mapBuffer(sc.lod_stats_staging[slot], nvrhi::CpuAccessMode::Read))) {
                    const uint32_t lod0_c   = m[0];
                    const uint32_t coarse_c = m[1];
                    const uint32_t tris_out = m[2];
                    const uint32_t tris_eq  = m[3];
                    sc.phase6_stats.cluster_lod0_emitted       = lod0_c;
                    sc.phase6_stats.cluster_lod_coarse_emitted = coarse_c;
                    if (tris_eq > tris_out && tris_eq > 0u) {
                        uint64_t saved = (static_cast<uint64_t>(tris_eq - tris_out) * 100ull) / tris_eq;
                        sc.phase6_stats.cluster_lod_tris_saved_pct = static_cast<uint32_t>(std::min<uint64_t>(saved, 99ull));
                    } else {
                        sc.phase6_stats.cluster_lod_tris_saved_pct = 0u;
                    }
                    ctx->device->unmapBuffer(sc.lod_stats_staging[slot]);
                }
                ctx->device->resetEventQuery(sc.lod_stats_event[slot]);
                sc.lod_stats_in_flight[slot] = false;
            }
        }
    }
    sc.phase6_stats.cluster_lod_meshes         = sc.lod_dag_meshes;
    sc.phase6_stats.cluster_lod_total_clusters = sc.lod_dag_total_clusters;
    sc.phase6_stats.hdr_display_supported      = ctx->caps.hdr_supported;
    sc.phase6_stats.hdr_active_mode            = ctx->surface_hdr_mode;
    sc.phase6_stats.hdr_output_max_nits        = ctx->caps.hdr_max_nits;
    sc.phase6_stats.hdr_output_min_nits        = ctx->hdr_output_min_nits;
    *stats_out = sc.phase6_stats;
    return 1u;
}

// ============================================================================
// Phase 7 Visceral Destruction C-ABI (GPU Crater Map + Deferred Battle Scars)
// ============================================================================

uint32_t tr_rhi_configure_phase7(uint64_t handle, const TrRhiPhase7Config *cfg) {
    if (!handle || !cfg) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    TrRhiPhase7Config next = *cfg;
    if (next.crater_depth_scale < 0.0f) next.crater_depth_scale = 1.0f;
    next.crater_depth_scale = std::clamp(next.crater_depth_scale, 0.0f, 2.5f);
    if (next.scar_heat_scale < 0.0f) next.scar_heat_scale = 1.0f;
    next.scar_heat_scale = std::clamp(next.scar_heat_scale, 0.0f, 3.0f);
    sc.phase7_cfg = next;
    return 1u;
}

uint32_t tr_rhi_phase7_stats(uint64_t handle, TrRhiPhase7Stats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) {
        *stats_out = {};
        return 0u;
    }
    *stats_out = ctx->scene->phase7_stats;
    return 1u;
}

uint32_t tr_rhi_configure_crater_map(
    uint64_t handle,
    float world_min_x,
    float world_min_z,
    float world_span,
    uint32_t reset)
{
    if (!handle || !(world_span > 1.0f)) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    const bool bounds_changed =
        !sc.crater_map_configured ||
        std::fabs(sc.crater_world_min_x - world_min_x) > 1.0f ||
        std::fabs(sc.crater_world_min_z - world_min_z) > 1.0f ||
        std::fabs(sc.crater_world_span - world_span) > 1.0f;
    sc.crater_world_min_x = world_min_x;
    sc.crater_world_min_z = world_min_z;
    sc.crater_world_span  = world_span;
    sc.crater_map_configured = true;
    if (reset || bounds_changed) {
        sc.crater_map_reset = true;
        sc.pending_craters.clear();
        sc.crater_vsm_invalidations.clear();
        sc.phase7_stats.craters_stamped_total = 0u;
        sc.phase7_stats.crater_vsm_invalidations = 0u;
    }
    return 1u;
}

uint32_t tr_rhi_stamp_terrain_craters(
    uint64_t handle,
    const TrRhiTerrainCrater *craters,
    uint32_t count)
{
    if (!handle || !craters || count == 0u) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    const uint32_t n = std::min<uint32_t>(count, TR_RHI_MAX_CRATER_STAMP_BATCH);
    for (uint32_t i = 0u; i < n; ++i) {
        if (sc.pending_craters.size() >= TR_RHI_MAX_CRATER_STAMP_BATCH * 4u) break;
        const auto &c = craters[i];
        if (!(c.radius > 0.1f) || !(c.depth > 0.005f)) continue;
        sc.pending_craters.push_back(c);
        ++sc.phase7_stats.craters_stamped_total;
        // Enqueue selective VSM page invalidation sphere covering the crater & raised lip for 2 frames
        if (sc.crater_vsm_invalidations.size() < 128u) {
            sc.crater_vsm_invalidations.push_back({ c.world_x, 0.0f, c.world_z, std::max(c.radius * 1.65f, 4.0f), 2u });
        }
    }
    return 1u;
}

uint32_t tr_rhi_add_battle_scars(
    uint64_t handle,
    const TrRhiBattleScar *scars,
    uint32_t count,
    uint32_t reset)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    if (reset) {
        sc.battle_scars_ring.clear();
        sc.battle_scar_write_cursor = 0u;
        sc.battle_scars_dirty = true;
    }
    if (scars && count > 0u) {
        for (uint32_t i = 0u; i < count; ++i) {
            if (sc.battle_scars_ring.size() < TR_RHI_MAX_BATTLE_SCARS) {
                sc.battle_scars_ring.push_back(scars[i]);
            } else {
                sc.battle_scars_ring[sc.battle_scar_write_cursor % TR_RHI_MAX_BATTLE_SCARS] = scars[i];
            }
            sc.battle_scar_write_cursor = (sc.battle_scar_write_cursor + 1u) % TR_RHI_MAX_BATTLE_SCARS;
        }
        sc.battle_scars_dirty = true;
    }
    return 1u;
}

// ============================================================================
// Phase 9: Native 2D Analytic SDF Vector UI Primitive Overlay C-ABI
// ============================================================================

uint32_t tr_rhi_set_ui_primitives(uint64_t handle, const TrRhiUiPrim *prims, uint32_t count) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    if (!prims || count == 0u) {
        sc.ui_prim_count = 0u;
        sc.ui_glyph_prim_count = 0u;
        sc.staged_ui_prims.clear();
        sc.staged_ui_prims_dirty = false;
        sc.phase9_stats.ui_vector_active = 0u;
        sc.phase9_stats.ui_prims_count = 0u;
        sc.phase9_stats.ui_glyph_prims_count = 0u;
        sc.phase9_stats.ui_draw_calls = 0u;
        sc.phase9_stats.ui_pass_us = 0u;
        return 1u;
    }
    const uint32_t n = std::min<uint32_t>(count, TR_RHI_MAX_UI_PRIMS);
    sc.staged_ui_prims.assign(prims, prims + n);
    uint32_t glyphs = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        if ((prims[i].flags & TR_RHI_UI_FLAG_GLYPH_STROKE) != 0u) ++glyphs;
    }
    sc.ui_prim_count = n;
    sc.ui_glyph_prim_count = glyphs;
    sc.staged_ui_prims_dirty = true;
    return 1u;
}

uint32_t tr_rhi_configure_phase9(uint64_t handle, const TrRhiPhase9Config *cfg) {
    if (!handle || !cfg) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    TrRhiPhase9Config next = *cfg;
    if (next.hdr_paper_white_nits < 0.0f) next.hdr_paper_white_nits = 0.0f;
    if (next.hdr_paper_white_nits > 1000.0f) next.hdr_paper_white_nits = 1000.0f;
    if (!(next.aa_softness > 0.1f)) next.aa_softness = 1.0f;
    next.aa_softness = std::clamp(next.aa_softness, 0.25f, 3.0f);
    sc.phase9_cfg = next;
    return 1u;
}

uint32_t tr_rhi_phase9_stats(uint64_t handle, TrRhiPhase9Stats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) {
        *stats_out = {};
        return 0u;
    }
    *stats_out = ctx->scene->phase9_stats;
    return 1u;
}

// ============================================================================
// Phase 11: GPU Hyper-Throughput C-ABI (PSO Library, MDI, VSM Split, RT, Async GTAO, VRS, DRS)
// ============================================================================

uint32_t tr_rhi_configure_phase11(uint64_t handle, const TrRhiPhase11Config *cfg) {
    if (!handle || !cfg) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    TrRhiPhase11Config next = *cfg;
    next.mdi_enabled        = next.mdi_enabled        ? 1u : 0u;
    next.vsm_static_split   = next.vsm_static_split   ? 1u : 0u;
    next.rt_checkerboard    = next.rt_checkerboard    ? 1u : 0u;
    next.async_gtao_enabled = next.async_gtao_enabled ? 1u : 0u;
    next.vrs_mode           = std::min<uint32_t>(next.vrs_mode, 2u);
    if (next.drs_target_fps != 0u) {
        next.drs_target_fps = std::clamp<uint32_t>(next.drs_target_fps, 30u, 360u);
    }
    if (!(next.drs_min_scale > 0.1f)) next.drs_min_scale = 0.70f;
    next.drs_min_scale = std::clamp(next.drs_min_scale, 0.50f, 1.0f);
    if (!(next.rt_tlas_prune_dist > 1.0f)) next.rt_tlas_prune_dist = 110.0f;
    next.rt_tlas_prune_dist = std::clamp(next.rt_tlas_prune_dist, 20.0f, 2000.0f);

    const bool drs_changed = (next.drs_target_fps != sc.phase11_cfg.drs_target_fps) ||
                             (std::fabs(next.drs_min_scale - sc.phase11_cfg.drs_min_scale) > 0.005f);
    const bool tlas_prune_changed = (std::fabs(next.rt_tlas_prune_dist - sc.phase11_cfg.rt_tlas_prune_dist) > 0.5f);
    sc.phase11_cfg = next;
    if (drs_changed) {
        sc.drs_cooldown_frames = 0u;
        if (next.drs_target_fps == 0u) {
            sc.drs_gpu_ema_ms = 0.0f;
        }
    }
    if (tlas_prune_changed) {
        sc.static_tlas_dirty = true;
    }
    return 1u;
}

uint32_t tr_rhi_phase11_stats(uint64_t handle, TrRhiPhase11Stats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) {
        *stats_out = {};
        uint32_t p_act = 0u, p_hits = 0u, p_miss = 0u, p_kb = 0u;
        threert_rhi::query_pso_cache_stats(*ctx, p_act, p_hits, p_miss, p_kb);
        stats_out->pso_cache_active = p_act;
        stats_out->pso_cache_hits   = p_hits;
        stats_out->pso_cache_misses = p_miss;
        stats_out->pso_cache_kb     = p_kb;
        stats_out->pso_init_us      = ctx->pso_init_us;
        stats_out->vrs_tier          = ctx->vrs_tier;
        stats_out->drs_current_scale = 1.0f;
        return 1u;
    }
    auto &sc = *ctx->scene;
    uint32_t p_act = 0u, p_hits = 0u, p_miss = 0u, p_kb = 0u;
    threert_rhi::query_pso_cache_stats(*ctx, p_act, p_hits, p_miss, p_kb);
    sc.phase11_stats.pso_cache_active = p_act;
    sc.phase11_stats.pso_cache_hits   = p_hits;
    sc.phase11_stats.pso_cache_misses = p_miss;
    sc.phase11_stats.pso_cache_kb     = p_kb;
    sc.phase11_stats.pso_init_us      = ctx->pso_init_us;
    sc.phase11_stats.vrs_tier         = ctx->vrs_tier;
    *stats_out = sc.phase11_stats;
    return 1u;
}

} // extern "C"
