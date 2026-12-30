// Three-Rattle Native RHI — Phase 1 + Phase 2 Full NVRHI DX12 PBR, CSM, PMREM, GTAO, Bloom, VFX,
// SM 6.6 Uncapped Bindless Heap, Unified Mega-Buffers, 2-Pass Hi-Z Occlusion Culling & Hardware Mesh Shaders
#include "rhi_internal.h"
#include "rhi_pso_parallel.h"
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
#include "g_pbr_foliage_fs_dxil.h"
#include "g_meshlet_as_dxil.h"
#include "g_meshlet_pbr_ms_dxil.h"
#include "g_meshlet_pbr_ext_ms_dxil.h"
#include "g_vfx_vs_dxil.h"
#include "g_vfx_fs_dxil.h"
#include "g_alpha_vs_dxil.h"
#include "g_alpha_fs_dxil.h"
#include "g_alpha_inst_vs_dxil.h"
#include "g_alpha_inst_fs_dxil.h"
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
#include "g_vbuf_classify_cs_dxil.h"
#include "g_vbuf_shade_terrain_cs_dxil.h"
#include "g_vbuf_shade_tiled_cs_dxil.h"
#include "g_crater_stamp_cs_dxil.h"
#include "g_ui_vector_vs_dxil.h"
#include "g_ui_vector_fs_dxil.h"
#include "g_mdi_pack_meshlet_cs_dxil.h"
#include "g_vrs_rate_cs_dxil.h"
#include "g_interp_instances_cs_dxil.h"
#include "g_reset_indirect_cs_dxil.h"
#include "g_entity_ao_vs_dxil.h"
#include "g_entity_ao_fs_dxil.h"
#include "g_entity_hud_vs_dxil.h"
#include "g_entity_hud_fs_dxil.h"
#include "g_ui_composite_vs_dxil.h"
#include "g_ui_composite_fs_dxil.h"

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
#include "g_pbr_foliage_fs_spv.h"
#include "g_meshlet_as_spv.h"
#include "g_meshlet_pbr_ms_spv.h"
#include "g_meshlet_pbr_ext_ms_spv.h"
#include "g_vfx_vs_spv.h"
#include "g_vfx_fs_spv.h"
#include "g_alpha_vs_spv.h"
#include "g_alpha_fs_spv.h"
#include "g_alpha_inst_vs_spv.h"
#include "g_alpha_inst_fs_spv.h"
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
#include "g_vbuf_classify_cs_spv.h"
#include "g_vbuf_shade_terrain_cs_spv.h"
#include "g_vbuf_shade_tiled_cs_spv.h"
#include "g_crater_stamp_cs_spv.h"
#include "g_ui_vector_vs_spv.h"
#include "g_ui_vector_fs_spv.h"
#include "g_mdi_pack_meshlet_cs_spv.h"
#include "g_vrs_rate_cs_spv.h"
#include "g_interp_instances_cs_spv.h"
#include "g_reset_indirect_cs_spv.h"
#include "g_entity_ao_vs_spv.h"
#include "g_entity_ao_fs_spv.h"
#include "g_entity_hud_vs_spv.h"
#include "g_entity_hud_fs_spv.h"
#include "g_ui_composite_vs_spv.h"
#include "g_ui_composite_fs_spv.h"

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

struct EntityOverlayPushCpu {
    uint32_t output_mode;
    float    vp_w;
    float    vp_h;
    float    paper_white_override;
    float    icon_cutoff_px;
    float    cur_time_sec;
    float    safe_top_left_x;
    float    safe_top_left_y;
    float    safe_bot_right_x;
    float    safe_bot_right_y;
    float    ao_global_strength;
    uint32_t flags;
};
static_assert(sizeof(EntityOverlayPushCpu) == 48u, "EntityOverlayPushCpu size mismatch");

nvrhi::GraphicsPipelineHandle build_entity_hud_pipeline(
    RhiContext &ctx,
    const nvrhi::FramebufferInfo &fb_info)
{
    auto &sc = *ctx.scene;
    if (!sc.vs_entity_hud || !sc.fs_entity_hud || !sc.bl_entity_overlay) return nullptr;
    nvrhi::GraphicsPipelineDesc desc;
    desc.VS = sc.vs_entity_hud;
    desc.PS = sc.fs_entity_hud;
    desc.primType = nvrhi::PrimitiveType::TriangleList;
    desc.bindingLayouts = { sc.bl_entity_overlay };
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

nvrhi::GraphicsPipelineHandle build_ui_composite_pipeline(
    RhiContext &ctx,
    const nvrhi::FramebufferInfo &fb_info)
{
    auto &sc = *ctx.scene;
    if (!sc.vs_ui_composite || !sc.fs_ui_composite || !sc.bl_ui_composite) return nullptr;
    nvrhi::GraphicsPipelineDesc desc;
    desc.VS = sc.vs_ui_composite;
    desc.PS = sc.fs_ui_composite;
    desc.primType = nvrhi::PrimitiveType::TriangleList;
    desc.bindingLayouts = { sc.bl_ui_composite };
    desc.renderState.depthStencilState.depthTestEnable = false;
    desc.renderState.depthStencilState.depthWriteEnable = false;
    desc.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
    // Exact premultiplied Porter-Duff Over blend (matches Pass 6b/6c2/6c alpha accumulation over transparent 0)
    desc.renderState.blendState.targets[0]
        .enableBlend()
        .setSrcBlend(nvrhi::BlendFactor::One)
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

inline bool is_transparent_inst_mesh(const MeshSlot &ms) {
    return (ms.mat.pbr_flags & (TR_RHI_PBR_FLAG_ALPHA_BLEND | TR_RHI_PBR_FLAG_ADDITIVE)) != 0u;
}

inline bool is_vbuffer_eligible_mesh(const MeshSlot &ms) {
    if (ms.mesh_kind == 1u || ms.meshlet_count == 0u) return false;
    if ((ms.mat.pbr_flags & (TR_RHI_PBR_FLAG_WATER | TR_RHI_PBR_FLAG_PLANET_ORBITAL | TR_RHI_PBR_FLAG_ALPHA_BLEND | TR_RHI_PBR_FLAG_ADDITIVE)) != 0u) return false;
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

struct alignas(16) Phase14PushCpu {
    uint32_t count;
    uint32_t dst_offset;
    float    alpha_curr;
    float    alpha_prev;
    uint32_t flags;
    uint32_t max_meshes;
    uint32_t clear_pass2;
    uint32_t pad0;
};
static_assert(sizeof(Phase14PushCpu) == 32u, "Phase14PushCpu size mismatch");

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

void encode_vbuffer_shading(SceneState &sc, nvrhi::ICommandList *cmd) {
    const uint32_t cols = (sc.render_w + 7u) / 8u;
    const uint32_t rows = (sc.render_h + 7u) / 8u;
    nvrhi::ComputeState shade;
    shade.bindings = { sc.bs_vbuf_shade, sc.bindless_table, sc.bs_meshlet_geom };
    if (!sc.pso_vbuf_classify || !sc.pso_vbuf_shade_terrain || !sc.pso_vbuf_shade_tiled ||
        !sc.bs_vbuf_classify || !sc.bs_vbuf_terrain_tiles || !sc.bs_vbuf_generic_tiles ||
        !sc.vbuf_terrain_tiles_buf || !sc.vbuf_generic_tiles_buf || !sc.vbuf_indirect_args) {
        shade.pipeline = sc.pso_vbuf_shade;
        cmd->setComputeState(shade);
        cmd->dispatch(cols, rows, 1u);
        return;
    }

    // DispatchIndirect X is limited to 65535 on both backends. Each strip can
    // safely be entirely terrain or entirely generic, even at native 4K/8K.
    const uint32_t strip_rows = std::max(1u, 65535u / cols);
    nvrhi::ComputeState classify;
    classify.pipeline = sc.pso_vbuf_classify;
    classify.bindings = { sc.bs_vbuf_classify };
    shade.indirectParams = sc.vbuf_indirect_args;
    shade.bindings.push_back(sc.bs_vbuf_terrain_tiles);
    for (uint32_t row = 0u; row < rows; row += strip_rows) {
        const uint32_t args[] = { 0u, 1u, 1u, 0u, 1u, 1u };
        cmd->writeBuffer(sc.vbuf_indirect_args, args, sizeof(args));
        cmd->setComputeState(classify);
        cmd->setPushConstants(&row, sizeof(row));
        cmd->dispatch(cols, std::min(rows - row, strip_rows), 1u);

        shade.pipeline = sc.pso_vbuf_shade_terrain;
        shade.bindings[3] = sc.bs_vbuf_terrain_tiles;
        cmd->setComputeState(shade);
        cmd->dispatchIndirect(0u);
        shade.pipeline = sc.pso_vbuf_shade_tiled;
        shade.bindings[3] = sc.bs_vbuf_generic_tiles;
        cmd->setComputeState(shade);
        cmd->dispatchIndirect(12u);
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
    uint32_t &out_mdi_meshes_batched,
    bool is_free_frame = false)
{
    auto &sc = *ctx.scene;
    uint32_t draws = 0u;
    out_mdi_vbuf_calls = 0u;

    auto *d3d_cl = get_d3d12_mdi_cmd_list(ctx, cmd);
    const bool use_mdi = use_gpu_cull && (sc.phase11_cfg.mdi_enabled != 0u) && (d3d_cl != nullptr) &&
                         sc.pso_mdi_pack_meshlet && sc.bs_mdi_pack_vbuf &&
                         sc.mdi_vbuf_entries_buf && sc.mdi_meshlet_args_buf && sc.mdi_meshlet_counts_buf;

    if (use_mdi) {
        nvrhi::IMeshletPipeline *bucket_psos[SceneState::kMdiMaxBuckets] = {
            sc.pso_vbuf_rigid.Get(),
            sc.pso_vbuf_rigid_alpha.Get(),
            sc.pso_vbuf_pbr_ext.Get(),
            sc.pso_vbuf_pbr_ext_alpha.Get()
        };
        uint32_t bucket_caps[SceneState::kMdiMaxBuckets] = {};
        uint32_t entry_count = 0u;

        // Phase 14.2: Dedicated V-Buffer MDI entry buffer — zero cache thrash & O(1) reuse on free-run frames!
        if (is_free_frame && sc.cached_vbuf_mdi_epoch == sc.mesh_meta_epoch && sc.cached_vbuf_mdi_entry_count > 0u) {
            entry_count = sc.cached_vbuf_mdi_entry_count;
            std::memcpy(bucket_caps, sc.cached_vbuf_mdi_bucket_caps, sizeof(bucket_caps));
        } else {
            uint64_t mdi_hash = 0xcbf29ce484222325ull;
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
                    } else if (sc.pose_snap_active && m < sc.pose_mesh_counts.size() && sc.pose_mesh_counts[m] > 0u) {
                        const uint32_t poff = (m < sc.pose_mesh_offsets.size()) ? sc.pose_mesh_offsets[m] : 0u;
                        if (poff < sc.pose_curr_cpu.size()) {
                            rigid_alpha = (sc.pose_curr_cpu[poff].flags_skin & 256u) != 0u;
                        }
                    }
                    bkt = (rigid_alpha && bucket_psos[1]) ? 1u : 0u;
                }
                if (!bucket_psos[bkt]) continue;
                sc.mdi_entries_scratch.push_back(static_cast<uint32_t>(m));
                sc.mdi_entries_scratch.push_back(bkt);
                mdi_hash ^= (static_cast<uint64_t>(m) << 4) | static_cast<uint64_t>(bkt);
                mdi_hash *= 0x100000001b3ull;
                ++bucket_caps[bkt];
            }

            entry_count = static_cast<uint32_t>(sc.mdi_entries_scratch.size() / 2u);
            if (entry_count == 0u) return 0u;

            if (sc.cached_vbuf_mdi_epoch != sc.mesh_meta_epoch ||
                sc.cached_vbuf_mdi_hash != mdi_hash || sc.cached_vbuf_mdi_entry_count != entry_count) {
                cmd->writeBuffer(sc.mdi_vbuf_entries_buf, sc.mdi_entries_scratch.data(), sc.mdi_entries_scratch.size() * sizeof(uint32_t));
                sc.cached_vbuf_mdi_epoch = sc.mesh_meta_epoch;
                sc.cached_vbuf_mdi_hash = mdi_hash;
                sc.cached_vbuf_mdi_entry_count = entry_count;
            }
            std::memcpy(sc.cached_vbuf_mdi_bucket_caps, bucket_caps, sizeof(bucket_caps));
        }
        cmd->clearBufferUInt(sc.mdi_meshlet_counts_buf, 0u);
        {
            MdiPackPushCpu pp = { entry_count, SceneState::kMdiSlotStride, 0u, 0u };
            nvrhi::ComputeState cs;
            cs.pipeline = sc.pso_mdi_pack_meshlet;
            cs.bindings = { sc.bs_mdi_pack_vbuf };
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
    uint32_t &io_mdi_meshes_batched,
    bool is_free_frame = false,
    uint32_t water_mode = 0u)
{
    auto &sc = *ctx.scene;
    uint32_t draws = 0u;

    // Phase 14.2: O(1) free-run fast path when V-Buffer handles opaque meshes and cached non-V-Buffer list is empty/small!
    const bool is_water_only = (water_mode == 1u);
    const bool skip_water    = (water_mode == 0u);
    const bool use_cached_fwd_list = is_free_frame && !is_pass2 && !is_water_only && skip_vbuffer_meshes && sc.cached_fwd_opaque_valid;
    if (use_cached_fwd_list && sc.cached_fwd_opaque_meshes.empty()) {
        return 0u;
    }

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
            sc.pso_meshlet_pbr_ext_earlyz.Get(),
            sc.pso_meshlet_pbr_foliage.Get()
        };
        uint32_t bucket_caps[SceneState::kMdiMaxBuckets] = {};
        uint64_t mdi_hash = 0xcbf29ce484222325ull;
        sc.mdi_entries_scratch.clear();
        auto consider_mdi = [&](size_t m) {
            const auto &ms = sc.meshes[m];
            if (!ms.loaded || mesh_counts[m] == 0u || ms.index_count == 0u) return;
            if (is_transparent_inst_mesh(ms)) return;
            const bool ms_water = (ms.mat.pbr_flags & TR_RHI_PBR_FLAG_WATER) != 0u;
            if (skip_water && ms_water) return;
            if (is_water_only && !ms_water) return;
            if (skip_vbuffer_meshes && is_vbuffer_eligible_mesh(ms)) return;
            if (ms.meshlet_count == 0u || ms.mesh_kind == 1u) return;

            const bool slot_earlyz = use_earlyz &&
                                     ((ms.mat.pbr_flags & (TR_RHI_PBR_FLAG_FOLIAGE | TR_RHI_PBR_FLAG_WATER)) == 0u) &&
                                     bucket_psos[2] && bucket_psos[3];
            uint32_t bkt = (use_foliage_shader(ms) && bucket_psos[4]) ? 4u
                         : (ms.mesh_kind == 2u) ? (slot_earlyz ? 3u : 1u) : (slot_earlyz ? 2u : 0u);
            if (!bucket_psos[bkt]) return;
            sc.mdi_entries_scratch.push_back(static_cast<uint32_t>(m));
            sc.mdi_entries_scratch.push_back(bkt);
            mdi_hash ^= (static_cast<uint64_t>(m) << 4) | static_cast<uint64_t>(bkt);
            mdi_hash *= 0x100000001b3ull;
            ++bucket_caps[bkt];
        };
        if (use_cached_fwd_list) {
            for (uint32_t mid : sc.cached_fwd_opaque_meshes) {
                if (mid < n_meshes) consider_mdi(mid);
            }
        } else {
            for (size_t m = 0u; m < n_meshes; ++m) consider_mdi(m);
        }

        const uint32_t entry_count = static_cast<uint32_t>(sc.mdi_entries_scratch.size() / 2u);
        if (entry_count >= (is_pass2 ? 1u : 2u)) {
            const uint32_t mode_tag = is_pass2 ? 3u : 2u;
            if (sc.cached_mdi_mode != mode_tag || sc.cached_mdi_epoch != sc.mesh_meta_epoch ||
                sc.cached_mdi_hash != mdi_hash || sc.cached_mdi_entry_count != entry_count) {
                cmd->writeBuffer(sc.mdi_bucket_entries_buf, sc.mdi_entries_scratch.data(), sc.mdi_entries_scratch.size() * sizeof(uint32_t));
                sc.cached_mdi_mode = mode_tag;
                sc.cached_mdi_epoch = sc.mesh_meta_epoch;
                sc.cached_mdi_hash = mdi_hash;
                sc.cached_mdi_entry_count = entry_count;
            }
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

    const bool record_fwd_cache = !is_free_frame && !is_pass2 && !is_water_only && skip_vbuffer_meshes;
    if (record_fwd_cache) {
        sc.cached_fwd_opaque_meshes.clear();
    }
    nvrhi::IGraphicsPipeline *last_gfx_pipe = nullptr;
    nvrhi::IBuffer *last_gfx_vb = nullptr;
    nvrhi::IMeshletPipeline *last_ml_pipe = nullptr;

    auto draw_one_opaque = [&](size_t m) {
        const auto &ms = sc.meshes[m];
        if (!ms.loaded || mesh_counts[m] == 0u || ms.index_count == 0u) return;
        if (is_transparent_inst_mesh(ms)) return;
        const bool ms_water = (ms.mat.pbr_flags & TR_RHI_PBR_FLAG_WATER) != 0u;
        if (skip_water && ms_water) return;
        if (is_water_only && !ms_water) return;
        if (skip_vbuffer_meshes && is_vbuffer_eligible_mesh(ms)) return;

        const uint32_t mid = static_cast<uint32_t>(m);
        if (record_fwd_cache) {
            sc.cached_fwd_opaque_meshes.push_back(mid);
        }
        const bool dispatch_as_meshlet = use_meshlets && sc.mesh_shader_ready &&
                                         sc.bs_meshlet_geom && (ms.meshlet_count > 0u) &&
                                         (ms.mesh_kind != 1u);

        if (dispatch_as_meshlet) {
            if (did_mdi_meshlets) return;
            const bool slot_earlyz = use_earlyz &&
                                     ((ms.mat.pbr_flags & (TR_RHI_PBR_FLAG_FOLIAGE | TR_RHI_PBR_FLAG_WATER)) == 0u) &&
                                     sc.pso_meshlet_pbr_earlyz && sc.pso_meshlet_pbr_ext_earlyz;
            nvrhi::IMeshletPipeline *ml_pipe = (use_foliage_shader(ms) && sc.pso_meshlet_pbr_foliage)
                ? sc.pso_meshlet_pbr_foliage.Get()
                : slot_earlyz ? ((ms.mesh_kind == 2u) ? sc.pso_meshlet_pbr_ext_earlyz.Get() : sc.pso_meshlet_pbr_earlyz.Get())
                : ((ms.mesh_kind == 2u) ? sc.pso_meshlet_pbr_ext.Get() : sc.pso_meshlet_pbr.Get());
            if (ml_pipe != last_ml_pipe) {
                nvrhi::MeshletState mls;
                mls.pipeline = ml_pipe;
                mls.framebuffer = sc.hdr_fb;
                mls.viewport.addViewportAndScissorRect(vp);
                mls.bindings = { scene_bs, sc.bindless_table, sc.bs_meshlet_geom };
                if (use_gpu_cull) {
                    mls.indirectParams = meshlet_indirect_buf;
                }
                cmd->setMeshletState(mls);
                last_ml_pipe = ml_pipe;
                last_gfx_pipe = nullptr;
                last_gfx_vb = nullptr;
            }
            cmd->setPushConstants(&mid, sizeof(mid));

            if (use_gpu_cull) {
                cmd->dispatchMeshIndirect(static_cast<uint32_t>(m * sizeof(GpuDispatchMeshIndirectArgs)), 1u);
            } else {
                const uint32_t groups_y = (ms.meshlet_count + 31u) / 32u;
                cmd->dispatchMesh(mesh_counts[m], groups_y, 1u);
            }
            ++draws;
            return;
        }

        nvrhi::IBuffer *vb = (ms.mesh_kind == 1u) ? sc.mega_vb_skinned.buf.Get()
                           : (ms.mesh_kind == 2u) ? sc.mega_vb_pbr.buf.Get()
                                                  : sc.mega_vb_rigid.buf.Get();
        nvrhi::IGraphicsPipeline *pipe = (ms.mesh_kind == 1u) ? sc.pso_pbr_skinned.Get()
                                       : (use_foliage_shader(ms) && sc.pso_pbr_foliage) ? sc.pso_pbr_foliage.Get()
                                       : (ms.mesh_kind == 2u) ? sc.pso_pbr_ext.Get()
                                                              : sc.pso_pbr.Get();
        if (pipe != last_gfx_pipe || vb != last_gfx_vb) {
            nvrhi::GraphicsState gs;
            gs.pipeline = pipe;
            apply_vrs_graphics_state(sc, use_vrs, gs);
            gs.viewport.addViewportAndScissorRect(vp);
            gs.bindings = { scene_bs, sc.bindless_table };
            gs.vertexBuffers = { { vb, 0u, 0u } };
            gs.indexBuffer = { sc.mega_ib.buf, nvrhi::Format::R32_UINT, 0u };
            if (use_gpu_cull) {
                gs.indirectParams = indirect_buf;
            }
            cmd->setGraphicsState(gs);
            last_gfx_pipe = pipe;
            last_gfx_vb = vb;
            last_ml_pipe = nullptr;
        }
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
    };

    if (use_cached_fwd_list) {
        for (uint32_t mid : sc.cached_fwd_opaque_meshes) {
            if (mid < n_meshes) draw_one_opaque(mid);
        }
    } else {
        for (size_t m = 0u; m < n_meshes; ++m) draw_one_opaque(m);
        if (record_fwd_cache) {
            sc.cached_fwd_opaque_valid = true;
        }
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
    uint32_t post_output_mode,
    bool is_free_frame = false,
    float free_alpha = 1.0f,
    nvrhi::ITexture *present_tex = nullptr)
{
    auto &sc = *ctx.scene;
    const uint64_t enc_t0 = now_us();
    sc.hitch.begin_frame();
    {
        ScopedHitch _hd(&sc.hitch, kHitchDeferredFree);
        drain_deferred_releases(ctx, sc.phase16_cfg.deferred_release_budget_us);
    }
    static int s_prof_enc = -1;
    if (s_prof_enc < 0) {
        char b[8] = {};
        s_prof_enc = (GetEnvironmentVariableA("THREERT_PROFILE_ENCODE", b, sizeof(b)) > 0 && b[0] == '1') ? 1 : 0;
    }
    const bool prof_enc = (s_prof_enc == 1);
    uint64_t prof_open = 0, prof_cull = 0, prof_vbuf_p4 = 0, prof_opaque = 0, prof_rt = 0, prof_vfx = 0, prof_up = 0, prof_post = 0, prof_sub = 0;
    // Sample GPU pass timers every 15th free-run frame (coprime to 2, 4, 16 so even/odd cadence frames sample unbiased!)
    const bool sample_pass_timers = !is_free_frame || ((sc.frame_index % 15u) == 0u) || !sc.pass_timings.valid;
    if (sample_pass_timers) {
        poll_pass_timer_ring(ctx);
    }

    // Phase 11.4: Smooth Closed-Loop Dynamic Resolution Scaling (DRS) before opening command lists (skip on free-run frames!)
    if (!is_free_frame) {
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
                        nrw = std::clamp((nrw + 1u) & ~1u, std::min(320u, sc.display_w), sc.display_w);
                        nrh = std::clamp((nrh + 1u) & ~1u, std::min(180u, sc.display_h), sc.display_h);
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
    if (sc.pass_timers_ready && sample_pass_timers) {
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
    if (!is_free_frame && !sc.retained_entities.empty()) {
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

    // Phase 14.1: Append GPU pose-interpolated instances directly after [n_static .. n_static + n_reg_dyn)
    const size_t n_reg_dyn = n_dyn;
    const bool use_gpu_pose_interp =
        (sc.phase14_cfg.gpu_interp_enabled != 0u) &&
        sc.pose_snap_active &&
        (sc.pose_snap_count > 0u) &&
        (sc.pso_interp_instances != nullptr) &&
        (sc.bs_interp_instances != nullptr);
    const size_t pose_avail_cap = (sc.instance_cap > n_static + n_reg_dyn) ? (sc.instance_cap - n_static - n_reg_dyn) : 0u;
    const size_t n_poses = use_gpu_pose_interp ? std::min<size_t>(sc.pose_snap_count, pose_avail_cap) : 0u;
    const size_t pose_n_meshes = (n_poses > 0u) ? std::min<size_t>(sc.pose_mesh_counts.size(), static_cast<size_t>(TR_RHI_MAX_MESHES)) : 0u;

    const size_t n_dyn_total = n_reg_dyn + n_poses;
    const size_t n_inst = n_static + n_dyn_total;
    const size_t n_lights = std::min<size_t>(light_count, TR_RHI_MAX_LIGHTS);
    const size_t n_meshes = std::max({ dyn_n_meshes, static_n_meshes, pose_n_meshes });

    // Merge retained static [0..n_static), regular dynamic [n_static..n_static+n_reg_dyn),
    // and GPU pose-interpolated [n_static+n_reg_dyn..n_inst) mesh bucket ranges!
    const uint32_t *eff_offsets = dyn_offsets_ptr;
    const uint32_t *eff_counts = dyn_counts_ptr;
    const bool reuse_buckets = is_free_frame && sc.cached_merged_valid && sc.cached_merged_n_meshes == n_meshes && (n_poses > 0u || n_static > 0u);
    if (reuse_buckets) {
        eff_offsets = sc.merged_mesh_offsets_scratch.data();
        eff_counts  = sc.merged_mesh_counts_scratch.data();
    } else if (n_poses > 0u) {
        if (sc.merged_mesh_offsets_scratch.size() < n_meshes) sc.merged_mesh_offsets_scratch.resize(n_meshes, 0u);
        if (sc.merged_mesh_counts_scratch.size() < n_meshes)  sc.merged_mesh_counts_scratch.resize(n_meshes, 0u);
        uint32_t running_off = 0u;
        for (size_t m = 0u; m < n_meshes; ++m) {
            const uint32_t scnt = (m < static_n_meshes) ? sc.static_mesh_counts[m] : 0u;
            const uint32_t dcnt = (m < dyn_n_meshes && dyn_counts_ptr) ? dyn_counts_ptr[m] : 0u;
            const uint32_t pcnt = (m < pose_n_meshes) ? sc.pose_mesh_counts[m] : 0u;
            const uint32_t tot  = scnt + dcnt + pcnt;
            sc.merged_mesh_offsets_scratch[m] = running_off;
            sc.merged_mesh_counts_scratch[m]  = tot;
            running_off += tot;
        }
        eff_offsets = sc.merged_mesh_offsets_scratch.data();
        eff_counts  = sc.merged_mesh_counts_scratch.data();
        sc.cached_merged_n_meshes = n_meshes;
        sc.cached_merged_valid = true;
    } else if (n_static > 0u) {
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
        sc.cached_merged_n_meshes = n_meshes;
        sc.cached_merged_valid = true;
    } else {
        sc.cached_merged_valid = false;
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
    // Resolve VT and scatter ground focus from the original inverse VP before Halton offsets.
    prepare_phase23_terrain_vt_params(ctx, sp, n_meshes, eff_counts);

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
    const bool is_open_space   = ((p_copy.feature_flags & TR_RHI_FEAT_SPACE_SKY) != 0u) &&
                                 ((p_copy.feature_flags & (TR_RHI_FEAT_ATMO_SKY | TR_RHI_FEAT_LOW_ORBIT | TR_RHI_FEAT_STUDIO_SKY)) == 0u);
    const bool use_hiz         = (p_copy.feature_flags & TR_RHI_FEAT_HIZ_OCCLUSION) != 0u && use_gpu_cull && !(is_open_space && n_inst > 1024u);
    const bool use_meshlets    = (p_copy.feature_flags & TR_RHI_FEAT_MESHLETS)      != 0u && sc.mesh_shader_ready;
    const bool cam_static      = !reset_history && sc.has_prev_frame &&
                                 (std::memcmp(sp.unjittered_vp, sc.prev_unjittered_vp, 64u) == 0) &&
                                 (std::memcmp(sp.base.cam_pos, sc.prev_cam_pos, 12u) == 0);
    const bool space_vsm_bypass = is_open_space && (n_inst > 1024u) &&
                                  (sc.temporal_cfg.debug_view != TR_RHI_DEBUG_VSM_PAGES);
    const bool use_vsm         = use_shadows && sc.p4 && !space_vsm_bypass &&
                                 (((p_copy.feature_flags & TR_RHI_FEAT_VSM) != 0u) || (sc.lighting_cfg.enable_vsm != 0u));
    const bool use_gpu_bolt_lights = sc.p4 && (sc.phase14_cfg.gpu_bolt_lights_enabled != 0u) && (sc.vfx_count > 0u);
    const bool use_clustered   = sc.p4 && (((p_copy.feature_flags & TR_RHI_FEAT_CLUSTERED_LIGHTS) != 0u) || (sc.lighting_cfg.enable_clustered != 0u) || use_gpu_bolt_lights);
    if (use_gpu_bolt_lights) {
        p_copy.feature_flags |= TR_RHI_FEAT_LIGHTS | TR_RHI_FEAT_CLUSTERED_LIGHTS | TR_RHI_FEAT_GPU_BOLT_LIGHTS;
    } else {
        p_copy.feature_flags &= ~TR_RHI_FEAT_GPU_BOLT_LIGHTS;
    }
    const bool use_gi          = sc.p4 && (((p_copy.feature_flags & TR_RHI_FEAT_GI) != 0u) || (sc.lighting_cfg.enable_gi != 0u));
    const bool use_volumetrics = sc.p4 && (((p_copy.feature_flags & TR_RHI_FEAT_VOLUMETRICS) != 0u) || (sc.lighting_cfg.enable_volumetrics != 0u));
    const bool use_rt_refl     = sc.p5_rt && (((p_copy.feature_flags & TR_RHI_FEAT_RT_REFLECTIONS) != 0u) || (sc.rt_cfg.enable_rt_reflections != 0u));
    const bool use_rt_shadows  = use_shadows && sc.p5_rt && (((p_copy.feature_flags & TR_RHI_FEAT_RT_SHADOWS) != 0u) || (sc.rt_cfg.enable_rt_shadows != 0u));
    const bool use_rt_gi       = sc.p5_rt && (((p_copy.feature_flags & TR_RHI_FEAT_RT_GI) != 0u) || (sc.rt_cfg.enable_rt_gi != 0u));
    if (use_vsm)         p_copy.feature_flags |= TR_RHI_FEAT_VSM;
    else                 p_copy.feature_flags &= ~TR_RHI_FEAT_VSM;
    if (space_vsm_bypass) {
        // Phase 13.1: Skip redundant 27-tap 3-cascade CSM sampling in opaque shaders when
        // DXR RT sun shadows are active (csm_splits[0] < 0), or sample only cascade 0 on non-DXR (0.0).
        p_copy.csm_splits[0] = use_rt_shadows ? -1.0f : 0.0f;
    }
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

    // Phase 5.1: Cache-friendly FlatEntityHistory prev-model table ONLY for regular dynamic instances on non-free frames!
    if (!is_free_frame && n_reg_dyn > 0u && dyn_inst_ptr && upload_static_data) {
        if (reset_history) {
            sc.entity_history.clear();
        }
        for (size_t i = 0u; i < n_reg_dyn; ++i) {
            const uint32_t mid_k = static_cast<uint32_t>(std::max(dyn_inst_ptr[i].mat_meta[2], 0.0f) + 0.5f);
            float *dst_prev = sc.prev_models_scratch.data() + i * 16u;
            if (mid_k < sc.meshes.size() && is_transparent_inst_mesh(sc.meshes[mid_k])) {
                std::memcpy(dst_prev, dyn_inst_ptr[i].model, 16u * sizeof(float));
                continue;
            }
            uint64_t uid = 0u;
            if (dyn_eids_ptr && dyn_eids_ptr[i] != 0u) {
                uid = dyn_eids_ptr[i];
            } else {
                uid = (uint64_t(1u) << 62) | (static_cast<uint64_t>(mid_k) << 32) | static_cast<uint64_t>(i);
            }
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
        if ((sc.frame_index & 63u) == 63u && sc.entity_history.count > n_reg_dyn * 2u + 256u && sc.frame_index > 8u) {
            sc.entity_history.prune_older_than(sc.frame_index - 8u);
        }
        sc.pending_entity_ids.clear();
    } else if (!is_free_frame && upload_static_data) {
        sc.pending_entity_ids.clear();
    }

    // Phase 5.1: Parallel CPU prep overlap — persistent worker computes VSM clipmaps/moving spheres/GI origins
    // concurrently while main thread checks dirty-epoch metadata cache!
    GpuLightingParams lp = {};
    const bool continuous_free = !is_free_frame && sc.phase14_cfg.free_run_enabled != 0u &&
                                 sc.phase14_stats.free_run_active != 0u && !copy_to_staging;
    const float pose_alpha = std::clamp(is_free_frame ? free_alpha : (continuous_free ? 0.0f : 1.0f), 0.0f, 1.0f);
    const VsmCasterInputs casters = { is_free_frame ? nullptr : dyn_inst_ptr, n_reg_dyn, dyn_offsets_ptr, dyn_counts_ptr,
        dyn_n_meshes, n_poses, n_poses > 0u && (sc.pose_snap_dirty || pose_alpha != sc.pose_snap_prev_alpha), reuse_buckets };
    const bool reuse_lighting = is_free_frame && cam_static && sc.cached_lp_valid;
    auto prep_lighting = [&]() {
        // Only the persistent clipmap survives a consumed update. Moving casters
        // and queued crater stamps are evaluated even on a cached camera.
        if (reuse_lighting) lp = sc.cached_lp;
        else prepare_phase4_frame_params(ctx, sp, params->inv_view_proj, reset_history, lp);
        if (use_vsm && n_inst > 0u) prepare_vsm_invalidations(ctx, sp.base.feature_flags, sp.base.cam_pos, casters, is_free_frame, lp);
    };
    const bool use_parallel_prep = (sc.phase5_cfg.parallel_encode != 0u) && use_vsm && any_phase4 && (sc.p4 != nullptr) && (n_meshes >= 16u) && !is_free_frame;
    if (use_parallel_prep) sc.phase5_worker.run_async(prep_lighting);
    else if (any_phase4 && sc.p4) prep_lighting();

    // Phase 14.2: Dirty-epoch cached DrawMeta + CullMeshMeta + GPU Indirect Reset (eliminates 6x writeBuffer + memset/frame!)
    const size_t upload_slots = std::max<size_t>(n_meshes, 1u);
    const bool use_gpu_indirect_reset = use_gpu_cull && (sc.pso_reset_indirect != nullptr) && (sc.bs_reset_indirect != nullptr);
    uint64_t off_hash = sc.cached_meta_offsets_hash;
    bool meta_cache_hit = false;
    if (reuse_buckets && sc.cached_meta_epoch == sc.mesh_meta_epoch && sc.cached_meta_upload_slots == upload_slots) {
        meta_cache_hit = true;
    } else {
        off_hash = 0xcbf29ce484222325ull;
        for (size_t m = 0u; m < n_meshes; ++m) {
            uint32_t dm_off = (eff_offsets ? eff_offsets[m] : 0u);
            if (n_poses > 0u && is_transparent_inst_mesh(sc.meshes[m]) && m < dyn_n_meshes && dyn_offsets_ptr) {
                dm_off = static_cast<uint32_t>(n_static) + dyn_offsets_ptr[m];
            }
            off_hash ^= (static_cast<uint64_t>(dm_off) << 32) ^ static_cast<uint64_t>(eff_offsets ? eff_offsets[m] : 0u);
            off_hash *= 0x100000001b3ull;
            off_hash ^= eff_counts ? eff_counts[m] : 0u;
            off_hash *= 0x100000001b3ull;
        }
        meta_cache_hit =
            (sc.cached_meta_epoch == sc.mesh_meta_epoch) &&
            (sc.cached_meta_offsets_hash == off_hash) &&
            (sc.cached_meta_upload_slots == upload_slots);
    }

    if (!meta_cache_hit) {
        std::memset(sc.draw_meta_scratch.data(), 0, upload_slots * sizeof(GpuDrawMeta));
        std::memset(sc.cull_meta_scratch.data(), 0, upload_slots * sizeof(GpuCullMeshMeta));
        if (use_gpu_cull && !use_gpu_indirect_reset) {
            std::memset(sc.indirect_scratch.data(), 0, upload_slots * sizeof(GpuDrawIndexedIndirectArgs));
            std::memset(sc.meshlet_indirect_scratch.data(), 0, upload_slots * sizeof(GpuDispatchMeshIndirectArgs));
        }
        for (size_t m = 0u; m < n_meshes; ++m) {
            const auto &ms = sc.meshes[m];
            const auto &mm = ms.mat;
            auto &dm = sc.draw_meta_scratch[m];
            uint32_t dm_off = (eff_offsets ? eff_offsets[m] : 0u);
            if (n_poses > 0u && is_transparent_inst_mesh(ms) && m < dyn_n_meshes && dyn_offsets_ptr) {
                dm_off = static_cast<uint32_t>(n_static) + dyn_offsets_ptr[m];
            }
            dm.mesh_offset = dm_off;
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
            cm.mesh_offset = (eff_offsets ? eff_offsets[m] : 0u);
            cm.bound_radius = (ms.bound_radius > 0.0f) ? ms.bound_radius : 4.5f;
            cm.base_vertex = ms.base_vertex;
            cm.first_index = ms.first_index;
            cm.index_count = ms.index_count;
            cm.first_meshlet = ms.first_meshlet;
            cm.meshlet_count = ms.meshlet_count;
            cm.mesh_kind = ms.mesh_kind;
            cm.bucket_capacity = eff_counts ? eff_counts[m] : 0u;

            if (use_gpu_cull && !use_gpu_indirect_reset) {
                sc.indirect_scratch[m].index_count = ms.index_count;
                sc.indirect_scratch[m].instance_count = 0u;
                sc.indirect_scratch[m].first_index = ms.first_index;
                sc.indirect_scratch[m].base_vertex = static_cast<int32_t>(ms.base_vertex);
                sc.indirect_scratch[m].first_instance = 0u;

                sc.meshlet_indirect_scratch[m].groups_x = 0u;
                sc.meshlet_indirect_scratch[m].groups_y = (ms.meshlet_count > 0u) ? ((ms.meshlet_count + 31u) / 32u) : 1u;
                sc.meshlet_indirect_scratch[m].groups_z = 1u;
            }
        }
        sc.cached_meta_epoch = sc.mesh_meta_epoch;
        sc.cached_meta_offsets_hash = off_hash;
        sc.cached_meta_upload_slots = upload_slots;
    } else {
        ++sc.phase14_stats.meta_cache_hits;
        if (use_gpu_cull && !use_gpu_indirect_reset) {
            for (size_t m = 0u; m < n_meshes; ++m) {
                const auto &ms = sc.meshes[m];
                sc.indirect_scratch[m].index_count = ms.index_count;
                sc.indirect_scratch[m].instance_count = 0u;
                sc.indirect_scratch[m].first_index = ms.first_index;
                sc.indirect_scratch[m].base_vertex = static_cast<int32_t>(ms.base_vertex);
                sc.indirect_scratch[m].first_instance = 0u;
                sc.meshlet_indirect_scratch[m].groups_x = 0u;
                sc.meshlet_indirect_scratch[m].groups_y = (ms.meshlet_count > 0u) ? ((ms.meshlet_count + 31u) / 32u) : 1u;
                sc.meshlet_indirect_scratch[m].groups_z = 1u;
            }
        }
    }
    if (!is_free_frame && ((sc.frame_index & 15u) == 0u || !meta_cache_hit) && eff_counts) {
        for (size_t m = 0u; m < n_meshes; ++m) {
            if (eff_counts[m] > 0u && sc.meshes[m].loaded) {
                touch_bindless_slots_for_mesh(sc, sc.meshes[m].mat, sc.frame_index);
            }
        }
    }
    if (use_parallel_prep) {
        sc.phase5_worker.wait();
    }
    if (any_phase4 && sc.p4 && !reuse_lighting) {
        sc.cached_lp = lp;
        sc.cached_lp_valid = true;
    }

    // Phase 2.2 + 11.4 + 14.2: Pooled multi-frame command lists; single-CL fast path on Open Space & Free-Run
    // eliminates 3x redundant ExecuteCommandLists + 2x cross-queue WDDM fences while preserving Land Async GTAO/Clouds!
    sc.frame_ring_idx = (sc.frame_ring_idx + 1u) % SceneState::kFramesInFlight;
    const bool use_vrs = (ctx.vrs_tier >= 2u) && (sc.phase11_cfg.vrs_mode != 0u) &&
                         (sc.pso_vrs_rate != nullptr) && (sc.bs_vrs_rate != nullptr) &&
                         (sc.hdr_fb_vrs != nullptr) && !use_pathtrace;
    // Phase 14.2 + 25: Single-CL fast path on Open Space eliminates 3x ExecuteCommandLists + 2x WDDM cross-queue
    // fences AND avoids RT/GTAO SM contention (Space GTAO is trimmed directly in gtao.hlsl), while Land retains
    // full Async Compute GTAO + Volumetrics + 3D Volumetric Clouds overlap with Land RT!
    const bool allow_async_split = !is_open_space;
    const bool use_async_gtao = allow_async_split && sc.async_compute_ready && use_gtao && use_hiz && (n_inst > 0u) &&
                                (sc.phase11_cfg.async_gtao_enabled != 0u) && (sc.bs_gtao_async != nullptr) &&
                                !use_pathtrace && !copy_to_staging &&
                                sc.frame_cmd_s1 && sc.frame_cmd_s2 && sc.frame_cmd_s3 && sc.async_compute_cmd;
    const bool use_async_vol = allow_async_split && sc.async_compute_ready && !use_pathtrace && !copy_to_staging &&
                               sc.frame_cmd_s1 && sc.frame_cmd_s2 && sc.frame_cmd_s3 && sc.async_compute_cmd &&
                               ((sc.p4 && (use_volumetrics || use_vol_clouds)) || use_async_gtao);
    uint32_t mdi_vbuf_calls = 0u;
    uint32_t mdi_meshlet_calls = 0u;
    uint32_t mdi_meshes_batched = 0u;
    wait_pending_copy_on_graphics(ctx);
    nvrhi::ICommandList *cmd = sc.frame_cmd_s1 ? sc.frame_cmd_s1.Get() : ctx.cmd_list.Get();
    cmd->open();
    if (prof_enc) prof_open = now_us();
    if (sc.lod_stats_buf && sample_pass_timers) {
        cmd->clearBufferUInt(sc.lod_stats_buf, 0u);
    }
    if (tslot && tslot->queries[kPassTimerTotal]) {
        tslot->active[kPassTimerTotal] = true;
        cmd->beginTimerQuery(tslot->queries[kPassTimerTotal]);
    }

    // Phase 23: Prepare refractive water parameters before SceneCB upload.
    bool has_water_meshes = false;
    if (n_inst > 0u && eff_counts) {
        for (size_t m = 0u; m < n_meshes && m < sc.meshes.size(); ++m) {
            const auto &ms = sc.meshes[m];
            if (ms.loaded && eff_counts[m] > 0u && ms.index_count > 0u &&
                (ms.mat.pbr_flags & TR_RHI_PBR_FLAG_WATER) != 0u) {
                has_water_meshes = true;
                break;
            }
        }
    }
    const bool allow_water_refract =
        has_water_meshes &&
        (sc.phase23_cfg.water_refract_enabled != 0u) &&
        (sc.water_refract_hdr_tex != nullptr) &&
        (sc.water_refract_depth_tex != nullptr) &&
        ((p_copy.feature_flags & (TR_RHI_FEAT_SPACE_SKY | TR_RHI_FEAT_STUDIO_SKY | TR_RHI_FEAT_GALAXY_SKY)) == 0u);
    sp.phase23_water[0] = allow_water_refract ? 1.0f : 0.0f;
    sc.phase23_stats.water_refract_active = allow_water_refract ? 1u : 0u;

    // Upload per-frame uniforms & dirty-cached metadata tables
    cmd->writeBuffer(sc.scene_cb, &sp, sizeof(sp));
    if (!meta_cache_hit) {
        cmd->writeBuffer(sc.draw_meta_buf, sc.draw_meta_scratch.data(), upload_slots * sizeof(GpuDrawMeta));
        cmd->writeBuffer(sc.cull_mesh_meta_buf, sc.cull_meta_scratch.data(), upload_slots * sizeof(GpuCullMeshMeta));
    }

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

    GpuBloomParams bp5 = {};
    {
        const bool is_space_sky = (p_copy.feature_flags & TR_RHI_FEAT_SPACE_SKY) != 0u;
        const float sg = is_space_sky ? std::clamp(p_copy.atmo_ground_tint[3], 0.0f, 1.5f) : 0.0f;
        bp5.inv_src_w = 1.0f / static_cast<float>(std::max(sc.bloom_w[2], 1u));
        bp5.inv_src_h = 1.0f / static_cast<float>(std::max(sc.bloom_h[2], 1u));
        bp5.threshold = 0.0f;
        bp5.knee = 0.0f;
        bp5.dst_w = sc.bloom_w[1];
        bp5.dst_h = sc.bloom_h[1];
        bp5.mode = 2u;
        bp5.pad = static_cast<uint32_t>(sg * 100.0f + 0.5f);
    }
    if (!sc.bloom_cbs_cached || std::memcmp(&bp0, &sc.cached_bloom0, sizeof(bp0)) != 0) {
        cmd->writeBuffer(sc.bloom_cbs[0], &bp0, sizeof(bp0));
        sc.cached_bloom0 = bp0;
    }
    if (!sc.bloom_cbs_cached || std::memcmp(&bp5, &sc.cached_bloom5, sizeof(bp5)) != 0) {
        cmd->writeBuffer(sc.bloom_cbs[5], &bp5, sizeof(bp5));
        sc.cached_bloom5 = bp5;
    }
    sc.bloom_cbs_cached = true;

    if (need_lin_depth) {
        const bool taau_reads_jitter = (selected_upscaler == TR_RHI_UPSCALER_TAAU);
        GpuUpscaleParams up = {};
        up.render_w   = sc.render_w;
        up.render_h   = sc.render_h;
        up.display_w  = sc.display_w;
        up.display_h  = sc.display_h;
        up.jitter_x   = taau_reads_jitter ? jx : 0.0f;
        up.jitter_y   = taau_reads_jitter ? jy : 0.0f;
        up.sharpness  = sp.hdr_params[2];
        up.reset_flag = reset_history ? 1u : 0u;
        static_assert(sizeof(GpuUpscaleParams) == sizeof(sc.cached_upscale_key), "GpuUpscaleParams size");
        if (!sc.cached_upscale_cb_valid || std::memcmp(&up, sc.cached_upscale_key, sizeof(up)) != 0) {
            cmd->writeBuffer(sc.upscale_cb, &up, sizeof(up));
            std::memcpy(sc.cached_upscale_key, &up, sizeof(up));
            sc.cached_upscale_cb_valid = true;
        }
    }

    // Bind newly completed DirectStorage / async streamed textures into bindless heap with zero stalls!
    if (sc.stream_q && !is_free_frame) {
        poll_stream_queue_on_cmd(ctx, cmd);
    }

    if (upload_static_data && !is_free_frame) {
        if (sc.static_gpu_dirty && n_static > 0u) {
            cmd->writeBuffer(sc.instance_buf, sc.static_instances_cpu.data(), n_static * sizeof(TrRhiInstance), 0u);
            std::vector<float> static_prev(n_static * 16u);
            for (size_t i = 0u; i < n_static; ++i) {
                std::memcpy(static_prev.data() + i * 16u, sc.static_instances_cpu[i].model, 16u * sizeof(float));
            }
            cmd->writeBuffer(sc.prev_instance_buf, static_prev.data(), static_prev.size() * sizeof(float), 0u);
            sc.static_gpu_dirty = false;
        }
        if (n_reg_dyn > 0u && dyn_inst_ptr) {
            cmd->writeBuffer(sc.instance_buf, dyn_inst_ptr, n_reg_dyn * sizeof(TrRhiInstance), n_static * sizeof(TrRhiInstance));
            cmd->writeBuffer(sc.prev_instance_buf, sc.prev_models_scratch.data(), n_reg_dyn * 16u * sizeof(float), n_static * 16u * sizeof(float));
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

    // Phase 14.1: GPU Pose Interpolation (`cs_interp_instances`) — uploads 64B pose snapshots ONLY when dirty
    // (0 bytes uploaded on free-running frames!) and writes both current & previous 4x4 matrices directly in VRAM!
    if (n_poses > 0u) {
        if (sc.pose_snap_dirty) {
            cmd->writeBuffer(sc.pose_prev_buf, sc.pose_prev_cpu.data(), n_poses * sizeof(TrRhiPoseSample));
            cmd->writeBuffer(sc.pose_curr_buf, sc.pose_curr_cpu.data(), n_poses * sizeof(TrRhiPoseSample));
            sc.pose_snap_dirty = false;
        }
        const float ac = pose_alpha;
        const float ap = (reset_history || sc.pose_snap_reset_prev) ? ac
            : std::clamp(is_free_frame ? sc.pose_snap_prev_alpha : 0.0f, 0.0f, 1.0f);
        Phase14PushCpu pp = {};
        pp.count       = static_cast<uint32_t>(n_poses);
        pp.dst_offset  = static_cast<uint32_t>(n_static + n_reg_dyn);
        pp.alpha_curr  = ac;
        pp.alpha_prev  = ap;
        pp.flags       = (reset_history || sc.pose_snap_reset_prev) ? 1u : 0u;
        pp.max_meshes  = static_cast<uint32_t>(upload_slots);
        pp.clear_pass2 = 0u;
        pp.pad0        = 0u;

        nvrhi::ComputeState cs;
        cs.pipeline = sc.pso_interp_instances;
        cs.bindings = { sc.bs_interp_instances };
        cmd->setComputeState(cs);
        cmd->setPushConstants(&pp, sizeof(pp));
        cmd->dispatch(static_cast<uint32_t>((n_poses + 63u) / 64u), 1u, 1u);

        sc.pose_snap_prev_alpha = ac;
        sc.pose_snap_reset_prev = false;
        sc.phase14_stats.gpu_interp_active    = 1u;
        sc.phase14_stats.gpu_interp_instances = static_cast<uint32_t>(n_poses);
        sc.phase14_stats.gpu_interp_alpha     = ac;
    } else {
        sc.phase14_stats.gpu_interp_active    = 0u;
        sc.phase14_stats.gpu_interp_instances = 0u;
        sc.phase14_stats.gpu_interp_alpha     = 1.0f;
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
    if (sc.staged_alpha_quads_dirty) {
        const size_t total = sc.alpha_quad_blend_count + sc.alpha_quad_add_count;
        const TrRhiAlphaQuad *src = sc.staged_alpha_quads_ref ? sc.staged_alpha_quads_ref : sc.staged_alpha_quads.data();
        cmd->writeBuffer(sc.alpha_quads_buf, src, total * sizeof(TrRhiAlphaQuad));
        sc.staged_alpha_quads_ref = nullptr;
        sc.staged_alpha_quads_dirty = false;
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
    if (sc.staged_host_ui_prims_dirty && sc.host_ui_prim_count > 0u && !sc.staged_host_ui_prims.empty() && sc.host_ui_prims_buf) {
        cmd->writeBuffer(sc.host_ui_prims_buf, sc.staged_host_ui_prims.data(), static_cast<size_t>(sc.host_ui_prim_count) * sizeof(TrRhiUiPrim));
        sc.staged_host_ui_prims_dirty = false;
    }

    // Phase 16: Dirty-Span Ring SSBO Upload for GPU Entity HUD + Contact Ground AO Plates (0 B/frame when idle!)
    {
        uint32_t dirty_elems = 0u;
        uint32_t dirty_spans = 0u;
        if (sc.entity_hud_buf && sc.entity_hud_ul.any_dirty() && sc.entity_hud_high_water > 0u) {
            dirty_elems = sc.entity_hud_ul.collect_and_decrement_spans(
                sc.entity_hud_high_water, sc.entity_hud_spans_scratch, 4u);
            dirty_spans = static_cast<uint32_t>(sc.entity_hud_spans_scratch.size());
            for (const auto &sp_rng : sc.entity_hud_spans_scratch) {
                const size_t off_elems = static_cast<size_t>(sp_rng.first);
                const size_t cnt_elems = static_cast<size_t>(sp_rng.second);
                if (cnt_elems > 0u && off_elems + cnt_elems <= sc.entity_hud_cpu.size()) {
                    cmd->writeBuffer(
                        sc.entity_hud_buf,
                        sc.entity_hud_cpu.data() + off_elems,
                        cnt_elems * sizeof(TrRhiEntityHudState),
                        off_elems * sizeof(TrRhiEntityHudState));
                }
            }
        }
        sc.phase16_stats.entity_hud_dirty_spans = dirty_spans;
        sc.phase16_stats.entity_hud_dirty_elems = dirty_elems;
    }

    const bool run_hiz_pass2 = use_hiz && sc.hiz_prev_valid && n_inst > 0u;
    const float eff_icon_cutoff_px =
        (sc.phase16_cfg.entity_hud_enabled != 0u && sc.phase16_cfg.icon_cutoff_px > 0.5f && sc.entity_hud_active_count > 0u)
            ? sc.phase16_cfg.icon_cutoff_px
            : 0.0f;
    const float eff_icon_max_rad =
        (sc.phase16_cfg.icon_cutoff_max_radius > 0.5f) ? sc.phase16_cfg.icon_cutoff_max_radius : 18.0f;
    sc.phase16_stats.icon_cutoff_active = (eff_icon_cutoff_px > 0.5f) ? 1u : 0u;
    sc.phase16_stats.icon_cutoff_px     = eff_icon_cutoff_px;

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
        cu1.pass_static = (static_cast<uint32_t>(n_static) << 1u) | 0u;
        cu1.icon_cutoff_px = eff_icon_cutoff_px;
        cu1.icon_cutoff_max_radius = eff_icon_max_rad;
        if (!sc.cached_cull_cb_valid || std::memcmp(&cu1, &sc.cached_cull_cb, sizeof(cu1)) != 0) {
            cmd->writeBuffer(sc.cull_cb, &cu1, sizeof(cu1));
            sc.cached_cull_cb = cu1;
            sc.cached_cull_cb_valid = true;
        }

        if (run_hiz_pass2) {
            GpuCullUniforms cu2 = cu1;
            cu2.hiz_params[3] = 1.0f;
            cu2.pass_static = (static_cast<uint32_t>(n_static) << 1u) | 1u;
            cmd->writeBuffer(sc.cull_cb_pass2, &cu2, sizeof(cu2));
        }

        if (use_gpu_indirect_reset) {
            Phase14PushCpu rp = {};
            rp.max_meshes  = static_cast<uint32_t>(upload_slots);
            rp.clear_pass2 = run_hiz_pass2 ? 1u : 0u;
            nvrhi::ComputeState cs;
            cs.pipeline = sc.pso_reset_indirect;
            cs.bindings = { sc.bs_reset_indirect };
            cmd->setComputeState(cs);
            cmd->setPushConstants(&rp, sizeof(rp));
            cmd->dispatch(static_cast<uint32_t>((upload_slots + 63u) / 64u), 1u, 1u);
            ++sc.phase14_stats.gpu_indirect_resets;
        } else {
            cmd->writeBuffer(sc.indirect_buf, sc.indirect_scratch.data(), upload_slots * sizeof(GpuDrawIndexedIndirectArgs));
            cmd->writeBuffer(sc.meshlet_indirect_buf, sc.meshlet_indirect_scratch.data(), upload_slots * sizeof(GpuDispatchMeshIndirectArgs));
            if (run_hiz_pass2) {
                uint32_t zero_count[4] = { 0u, 0u, 0u, 0u };
                cmd->writeBuffer(sc.occluded_count_buf, zero_count, sizeof(zero_count));
                cmd->writeBuffer(sc.indirect_pass2_buf, sc.indirect_scratch.data(), upload_slots * sizeof(GpuDrawIndexedIndirectArgs));
                cmd->writeBuffer(sc.meshlet_indirect_pass2_buf, sc.meshlet_indirect_scratch.data(), upload_slots * sizeof(GpuDispatchMeshIndirectArgs));
            }
        }
    }

    uint32_t draw_calls = 0u;

    // ------------------------------------------------------------------------
    // Pass 0: Cached 64x64x6 x 5-Mip RGBA16F PMREM Cubemap Pre-Filtering
    // Pass 1: GPU Frustum + Prev-Frame Hi-Z Culling -> Indirect + Meshlet Args
    // ------------------------------------------------------------------------
    {
    ScopedPassTimer pt_cull(cmd, tslot, kPassTimerCull);
    if (!is_free_frame || !sc.pmrem_valid) {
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
    if (prof_enc) prof_cull = now_us();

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
            mdi_vbuf_calls, mdi_meshes_batched, is_free_frame);
        draw_calls += vbuf_draws;
        did_zprepass = true;
    }
    if (any_phase4 && sc.p4) {
        uint32_t vsm_draws = 0u;
        encode_phase4_pre_scene_passes(
            ctx, cmd, sp, lp, casters, n_meshes, eff_counts,
            use_gpu_cull, use_meshlets, use_vsm, use_clustered, use_gi,
            use_vbuffer, vsm_draws, did_zprepass, is_free_frame, cam_static);
        draw_calls += vsm_draws;
    }

    // Phase 23: Bake dirty GPU Terrain Clipmap slice(s) (0.00 ms when cached!) & run GPU Compute Procedural Flora Scatter
    encode_phase23_terrain_vt_pass(ctx, cmd, eff_offsets, eff_counts, is_free_frame);
    encode_phase23_gpu_flora_scatter(ctx, cmd, sp);

    // ------------------------------------------------------------------------
    // Pass 2: 3-Cascade 2048x2048x3 Directional CSM Shadow Maps (Mega-Buffers, skipped when VSM active)
    // Phase 13.1: Under Space VSM Bypass, skip CSM when DXR 1.1 RT sun shadows handle shadowing (clear to 1.0),
    // or rasterize a single 2048px capital-ship-only cascade (bound_radius >= 8) on non-DXR hardware!
    // ------------------------------------------------------------------------
    if (use_shadows && !use_vsm && n_inst > 0u) {
        if (space_vsm_bypass && use_rt_shadows) {
            // DXR RT sun shadows handle all shadowing; pbr_shading early-outs on csm_splits.x < 0.0.
        } else {
        uint32_t n_cascades = space_vsm_bypass ? 1u : ((p_copy.csm_splits[0] > 0.0f) ? TR_RHI_CSM_CASCADES : 1u);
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
                if ((ms.mat.pbr_flags & (TR_RHI_PBR_FLAG_TERRAIN_SPLAT | TR_RHI_PBR_FLAG_WATER | TR_RHI_PBR_FLAG_FOLIAGE | TR_RHI_PBR_FLAG_PLANET_ORBITAL | TR_RHI_PBR_FLAG_ALPHA_BLEND | TR_RHI_PBR_FLAG_ADDITIVE)) != 0u) continue;
                if (space_vsm_bypass && ms.bound_radius > 0.0f && ms.bound_radius < 8.0f) continue;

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
    }
    } // end pt_vsm
    if (prof_enc) prof_vbuf_p4 = now_us();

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
        // On high-refresh free-run frames (300-400 Hz), refresh 16x16 VRS tiles at 150-200 Hz (alternating frames).
        if (use_vrs && (!is_free_frame || reset_history || ((sc.frame_index & 1u) == 0u))) {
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
        uint32_t opq_fwd_draws = 0u;
        if (n_inst > 0u) {
            ScopedPassTimer pt_op1(cmd, tslot, kPassTimerOpaquePass1);
            if (use_vbuffer && vbuf_draws > 0u) {
                encode_vbuffer_shading(sc, cmd);
            }
            opq_fwd_draws = encode_opaque_geometry_pass(
                ctx, cmd, vp, n_meshes, eff_counts,
                use_gpu_cull, use_meshlets, did_zprepass && !use_vbuffer, use_vbuffer,
                use_vrs, false,
                sc.bs_scene, sc.indirect_buf, sc.meshlet_indirect_buf,
                mdi_meshlet_calls, mdi_meshes_batched, is_free_frame, 0u);
            draw_calls += opq_fwd_draws;
            encode_phase23_gpu_flora_draw(ctx, cmd, vp, use_vrs, draw_calls);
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
        // 3b-water. Phase 23: Snapshot opaque HDR + Depth for True Depth-Refraction Water & Glowing Lava!
        if (has_water_meshes && n_inst > 0u) {
            if (allow_water_refract) {
                cmd->copyTexture(sc.water_refract_hdr_tex, nvrhi::TextureSlice(), sc.hdr_tex, nvrhi::TextureSlice());
                cmd->copyTexture(sc.water_refract_depth_tex, nvrhi::TextureSlice(), sc.depth_tex, nvrhi::TextureSlice());
            }
            draw_calls += encode_opaque_geometry_pass(
                ctx, cmd, vp, n_meshes, eff_counts,
                use_gpu_cull, use_meshlets, false, false,
                use_vrs, false,
                sc.bs_scene, sc.indirect_buf, sc.meshlet_indirect_buf,
                mdi_meshlet_calls, mdi_meshes_batched, is_free_frame, 1u);
        }
        if (prof_enc) prof_opaque = now_us();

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
                    ctx, acmd, sp, lights, n_lights, use_volumetrics, is_free_frame, cam_static, async_vol_handoff);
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
                    // Phase 5.1 + 6.2 + 14.2: GPU TLAS Descriptor Build & PerformUpdate Refit + ReSTIR DI/GI
                    encode_phase5_rt_passes(
                        ctx, cmd, sp,
                        sc.static_instances_cpu.data(), n_static,
                        is_free_frame ? nullptr : dyn_inst_ptr, n_dyn_total,
                        use_rt_refl, use_rt_shadows, use_rt_gi, reset_history,
                        eff_offsets, eff_counts, n_meshes, (n_poses > 0u || is_free_frame), is_free_frame);
                }
            }
        }
        if (prof_enc) prof_rt = now_us();

        // 3b-vfx, 3b-gpu-vfx, 3b-alpha, 3b-lines: Additive HDR Volumetric VFX, 1M GPU Compute Particles, Alpha Triangles & Tactical Lines
        if (!pathtrace_ran) {
            if (!is_free_frame || !sc.cached_alpha_lists_valid) {
                sc.cached_alpha_blend_meshes.clear();
                sc.cached_alpha_add_meshes.clear();
                if (n_inst > 0u && sc.bs_alpha_inst && sc.pso_alpha_inst_blend && sc.pso_alpha_inst_add && eff_counts) {
                    for (size_t m = 0u; m < n_meshes; ++m) {
                        const auto &ms = sc.meshes[m];
                        if (!ms.loaded || eff_counts[m] == 0u || ms.index_count == 0u || ms.mesh_kind != 0u) continue;
                        if ((ms.mat.pbr_flags & TR_RHI_PBR_FLAG_ALPHA_BLEND) != 0u) sc.cached_alpha_blend_meshes.push_back(static_cast<uint32_t>(m));
                        if ((ms.mat.pbr_flags & TR_RHI_PBR_FLAG_ADDITIVE) != 0u)    sc.cached_alpha_add_meshes.push_back(static_cast<uint32_t>(m));
                    }
                }
                sc.cached_alpha_lists_valid = true;
            }
            const bool any_inst_alpha_blend = !sc.cached_alpha_blend_meshes.empty();
            const bool any_inst_alpha_add   = !sc.cached_alpha_add_meshes.empty();
            const bool any_trans = (sc.vfx_count > 0u) || use_gpu_vfx ||
                any_inst_alpha_blend || any_inst_alpha_add ||
                (sc.static_alpha_blend_verts >= 3u) || (sc.static_alpha_add_verts >= 3u) ||
                (sc.alpha_blend_verts >= 3u) || (sc.alpha_add_verts >= 3u) ||
                (sc.alpha_quad_blend_count + sc.alpha_quad_add_count > 0u) || (sc.line_verts >= 2u);
            ScopedPassTimer pt_trans(cmd, tslot, kPassTimerTransparentVfx, any_trans);
            if (use_gpu_vfx) {
                if (!is_free_frame) {
                    encode_gpu_vfx_sim_pass(ctx, cmd, false);
                }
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

        // 3b-ao. Phase 16: Single-Draw GPU World-Space Contact Ground AO Plates (depth-tested on HDR RT0)
        sc.phase16_stats.ground_ao_draw_calls = 0u;
        if (sc.phase16_cfg.ground_ao_enabled != 0u && sc.entity_hud_ao_count > 0u &&
            sc.entity_hud_high_water > 0u && sc.pso_entity_ao && sc.bs_entity_overlay) {
            EntityOverlayPushCpu eop = {};
            eop.output_mode        = 0u;
            eop.vp_w               = static_cast<float>(sc.render_w);
            eop.vp_h               = static_cast<float>(sc.render_h);
            eop.cur_time_sec       = (sc.entity_hud_cur_time_sec > 0.0f) ? sc.entity_hud_cur_time_sec : sp.base.time_sec;
            eop.ao_global_strength = std::clamp(sc.phase16_cfg.ground_ao_strength, 0.0f, 1.5f);
            eop.flags              = 4u; // bit2 = draw_ao
            nvrhi::GraphicsState aogs;
            aogs.pipeline = sc.pso_entity_ao;
            apply_vrs_graphics_state(sc, use_vrs, aogs);
            aogs.viewport.addViewportAndScissorRect(vp);
            aogs.bindings = { sc.bs_entity_overlay };
            cmd->setGraphicsState(aogs);
            cmd->setPushConstants(&eop, sizeof(eop));
            nvrhi::DrawArguments aoda;
            aoda.vertexCount   = 6u;
            aoda.instanceCount = sc.entity_hud_high_water;
            cmd->draw(aoda);
            ++draw_calls;
            sc.phase16_stats.ground_ao_draw_calls = 1u;
        }

        // 3b-alpha. Per blend mode: static triangles, dynamic triangles, expanded quads, then rigid instances.
        auto draw_dynamic_alpha = [&](const nvrhi::GraphicsPipelineHandle &pipeline,
                                      uint32_t base_vert, uint32_t vert_count,
                                      uint32_t base_quad, uint32_t quad_count) {
            if (vert_count < 3u && quad_count == 0u) return;
            nvrhi::GraphicsState gs;
            gs.pipeline = pipeline;
            apply_vrs_graphics_state(sc, use_vrs, gs);
            gs.viewport.addViewportAndScissorRect(vp);
            gs.bindings = { sc.bs_alpha, sc.bindless_table };
            cmd->setGraphicsState(gs);
            if (vert_count >= 3u) {
                cmd->setPushConstants(&base_vert, sizeof(base_vert));
                nvrhi::DrawArguments da;
                da.vertexCount = vert_count;
                cmd->draw(da);
                ++draw_calls;
            }
            if (quad_count > 0u) {
                // The high bit selects descriptor expansion in vs_alpha; both draw IDs start at zero.
                const uint32_t quad_push = 0x80000000u | base_quad;
                cmd->setPushConstants(&quad_push, sizeof(quad_push));
                nvrhi::DrawArguments da;
                da.vertexCount = 6u;
                da.instanceCount = quad_count;
                da.startVertexLocation = 0u;
                da.startInstanceLocation = 0u;
                cmd->draw(da);
                ++draw_calls;
            }
        };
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
        draw_dynamic_alpha(sc.pso_alpha_blend, 0u, sc.alpha_blend_verts, 0u, sc.alpha_quad_blend_count);
        if (any_inst_alpha_blend) {
            nvrhi::GraphicsState gs;
            gs.pipeline = sc.pso_alpha_inst_blend;
            apply_vrs_graphics_state(sc, use_vrs, gs);
            gs.viewport.addViewportAndScissorRect(vp);
            gs.bindings = { sc.bs_alpha_inst, sc.bindless_table };
            gs.vertexBuffers = { { sc.mega_vb_rigid.buf.Get(), 0u, 0u } };
            gs.indexBuffer = { sc.mega_ib.buf, nvrhi::Format::R32_UINT, 0u };
            cmd->setGraphicsState(gs);
            for (uint32_t mid : sc.cached_alpha_blend_meshes) {
                const auto &ms = sc.meshes[mid];
                if (!ms.loaded || mid >= n_meshes || eff_counts[mid] == 0u || ms.index_count == 0u) continue;
                cmd->setPushConstants(&mid, sizeof(mid));
                nvrhi::DrawArguments da;
                da.vertexCount = ms.index_count;
                da.instanceCount = eff_counts[mid];
                da.startIndexLocation = ms.first_index;
                da.startVertexLocation = ms.base_vertex;
                cmd->drawIndexed(da);
                ++draw_calls;
            }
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
        draw_dynamic_alpha(sc.pso_alpha_add, sc.alpha_blend_verts, sc.alpha_add_verts,
                           sc.alpha_quad_blend_count, sc.alpha_quad_add_count);
        if (any_inst_alpha_add) {
            nvrhi::GraphicsState gs;
            gs.pipeline = sc.pso_alpha_inst_add;
            apply_vrs_graphics_state(sc, use_vrs, gs);
            gs.viewport.addViewportAndScissorRect(vp);
            gs.bindings = { sc.bs_alpha_inst, sc.bindless_table };
            gs.vertexBuffers = { { sc.mega_vb_rigid.buf.Get(), 0u, 0u } };
            gs.indexBuffer = { sc.mega_ib.buf, nvrhi::Format::R32_UINT, 0u };
            cmd->setGraphicsState(gs);
            for (uint32_t mid : sc.cached_alpha_add_meshes) {
                const auto &ms = sc.meshes[mid];
                if (!ms.loaded || mid >= n_meshes || eff_counts[mid] == 0u || ms.index_count == 0u) continue;
                cmd->setPushConstants(&mid, sizeof(mid));
                nvrhi::DrawArguments da;
                da.vertexCount = ms.index_count;
                da.instanceCount = eff_counts[mid];
                da.startIndexLocation = ms.first_index;
                da.startVertexLocation = ms.base_vertex;
                cmd->drawIndexed(da);
                ++draw_calls;
            }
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
        const bool run_sync_gtao_now = use_gtao && !async_gtao_submitted &&
            (!is_free_frame || !is_open_space || n_inst <= 1024u || reset_history || ((sc.frame_index & 1u) == 0u));
        if (run_sync_gtao_now) {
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
            if (sc.p4 && async_vol_handoff.run_vol_apply) {
                encode_phase4_composite_volumetrics(ctx, cmd, async_vol_handoff);
            }
            if (use_vol_clouds && !pathtrace_ran) {
                encode_phase6_clouds_composite(ctx, cmd, sp);
            }
        } else {
            if (sc.p4 && !pathtrace_ran) {
                encode_phase4_post_scene_volumetrics(ctx, cmd, sp, lp, lights, n_lights, use_volumetrics, is_free_frame, cam_static);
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
        if (use_meshlets && sc.lod_stats_buf && sample_pass_timers) {
            const uint32_t lslot = sc.lod_stats_write_idx & 1u;
            if (!sc.lod_stats_in_flight[lslot] && sc.lod_stats_staging[lslot]) {
                cmd->copyBuffer(sc.lod_stats_staging[lslot], 0u, sc.lod_stats_buf, 0u, 16u);
                sc.lod_stats_pending_slot = static_cast<int32_t>(lslot);
            }
        }
        if (prof_enc) prof_vfx = now_us();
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
    if (prof_enc) prof_up = now_us();

    // ------------------------------------------------------------------------
    // Pass 4 & 5: Karis-Kawase HDR Bloom Pyramid (4 down + 3 tent up)
    // Pass 5b: D5 256-Bin Log-Luminance Histogram Auto-Exposure
    // Pass 6: Filmic AgX / ACES + True HDR10/scRGB + 2D Overlay
    // ------------------------------------------------------------------------
    bool fg_any_ui_drawn = false;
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
    //   At 300-400 Hz free-run, eye adaptation updates cleanly at ~85-100 Hz (every 4th frame)!
    // ------------------------------------------------------------------------
    if (use_auto_exp && (!is_free_frame || reset_history || ((sc.frame_index & 3u) == 0u))) {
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
    // Phase 17: When Frame Generation is active on HWND swapchain, separate HUD-less 3D (`fg_hudless_tex`)
    //           from isolated premultiplied-alpha UI (`fg_ui_tex`) for zero HUD ghosting!
    // ------------------------------------------------------------------------
    {
        nvrhi::IFramebuffer *target_fb = present_fb ? present_fb : sc.ldr_fb.Get();
        nvrhi::IGraphicsPipeline *target_pso = (present_fb && present_pso) ? present_pso : sc.pso_post_ldr.Get();
        uint32_t tw = present_fb ? present_w : sc.display_w;
        uint32_t th = present_fb ? present_h : sc.display_h;

        // Opaque full-screen triangle overwrites 100% of target_fb pixels (no ClearColorAttachment barrier needed!)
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

        const bool use_fg_split =
            (present_fb != nullptr) &&
            (present_tex != nullptr) &&
            fg_wants_hudless_ui_split(ctx) &&
            ensure_fg_split_targets(ctx, tw, th, ctx.swapchain_nvrhi_fmt);
        nvrhi::IFramebuffer *ui_target_fb = target_fb;
        if (use_fg_split) {
            // Capture pure HUD-less 3D image before any 2D overlay / HUD passes run
            nvrhi::TextureSlice hl_slice;
            hl_slice.width = tw;
            hl_slice.height = th;
            cmd->copyTexture(sc.fg_hudless_tex, hl_slice, present_tex, hl_slice);
            nvrhi::utils::ClearColorAttachment(cmd, sc.fg_ui_fb, 0u, nvrhi::Color(0.0f, 0.0f, 0.0f, 0.0f));
            ui_target_fb = sc.fg_ui_fb.Get();
        }

        // Pass 6b: Native 2D Screen-Space Textured Overlay Pass (zero-trail world-locked HUD!)
        if (sc.overlay_verts >= 3u) {
            nvrhi::IGraphicsPipeline *ov_pso = present_fb ? sc.pso_overlay_surface.Get() : sc.pso_overlay_ldr.Get();
            if (ov_pso && sc.bs_overlay && sc.bindless_table) {
                nvrhi::GraphicsState ogs;
                ogs.pipeline = ov_pso;
                ogs.framebuffer = ui_target_fb;
                ogs.viewport.addViewportAndScissorRect(nvrhi::Viewport(static_cast<float>(tw), static_cast<float>(th)));
                ogs.bindings = { sc.bs_overlay, sc.bindless_table };
                cmd->setGraphicsState(ogs);
                cmd->setPushConstants(&post_output_mode, sizeof(post_output_mode));
                nvrhi::DrawArguments oda;
                oda.vertexCount = sc.overlay_verts;
                cmd->draw(oda);
                ++draw_calls;
                fg_any_ui_drawn = true;
            }
        }

        // Pass 6c2: Phase 16 Zero-CPU GPU-Projected Entity HUD Bars & Strategic-Zoom SDF Tactical Icons
        // Drawn right BEFORE 2D vector HUD so telemetry pill, radar minimap & F3 card always layer cleanly on top.
        sc.phase16_stats.entity_hud_active       = 0u;
        sc.phase16_stats.entity_hud_active_count = sc.entity_hud_active_count;
        sc.phase16_stats.entity_hud_high_water   = sc.entity_hud_high_water;
        sc.phase16_stats.entity_hud_draw_calls   = 0u;
        if (sc.phase16_cfg.entity_hud_enabled != 0u && sc.entity_hud_active_count > 0u &&
            sc.entity_hud_high_water > 0u && sc.bs_entity_overlay) {
            nvrhi::IGraphicsPipeline *eh_pso = present_fb ? sc.pso_entity_hud_surface.Get() : sc.pso_entity_hud_ldr.Get();
            if (eh_pso) {
                EntityOverlayPushCpu eop = {};
                eop.output_mode          = post_output_mode;
                eop.vp_w                 = static_cast<float>(std::max(tw, 1u));
                eop.vp_h                 = static_cast<float>(std::max(th, 1u));
                eop.paper_white_override = sc.phase9_cfg.hdr_paper_white_nits;
                eop.icon_cutoff_px       = eff_icon_cutoff_px;
                eop.cur_time_sec         = (sc.entity_hud_cur_time_sec > 0.0f) ? sc.entity_hud_cur_time_sec : sp.base.time_sec;
                eop.safe_top_left_x      = sc.entity_hud_safe_tl_x;
                eop.safe_top_left_y      = sc.entity_hud_safe_tl_y;
                eop.safe_bot_right_x     = sc.entity_hud_safe_br_x;
                eop.safe_bot_right_y     = sc.entity_hud_safe_br_y;
                eop.ao_global_strength   = std::clamp(sc.phase16_cfg.ground_ao_strength, 0.0f, 1.5f);
                eop.flags                = 3u; // bit0=draw_bars, bit1=draw_icons
                nvrhi::GraphicsState ehgs;
                ehgs.pipeline    = eh_pso;
                ehgs.framebuffer = ui_target_fb;
                ehgs.viewport.addViewportAndScissorRect(nvrhi::Viewport(static_cast<float>(tw), static_cast<float>(th)));
                ehgs.bindings    = { sc.bs_entity_overlay };
                cmd->setGraphicsState(ehgs);
                cmd->setPushConstants(&eop, sizeof(eop));
                nvrhi::DrawArguments ehda;
                ehda.vertexCount   = 6u;
                ehda.instanceCount = sc.entity_hud_high_water;
                cmd->draw(ehda);
                ++draw_calls;
                sc.phase16_stats.entity_hud_active     = 1u;
                sc.phase16_stats.entity_hud_draw_calls = 1u;
                fg_any_ui_drawn = true;
            }
        }

        // Pass 6c: Phase 9 + Phase 15 Game-Agnostic Native 2D Analytic SDF Vector UI Primitive Overlay Pass
        const bool draw_ui_vec = (sc.phase9_cfg.ui_vector_enabled != 0u) && (sc.ui_prim_count > 0u);
        const bool draw_host_ui_vec = (sc.host_ui_prim_count > 0u);
        sc.phase9_stats.ui_vector_active = draw_ui_vec ? 1u : 0u;
        sc.phase9_stats.ui_prims_count = draw_ui_vec ? sc.ui_prim_count : 0u;
        sc.phase9_stats.ui_glyph_prims_count = draw_ui_vec ? sc.ui_glyph_prim_count : 0u;
        sc.phase9_stats.ui_draw_calls = 0u;
        sc.phase9_stats.ui_pass_us = 0u;
        sc.phase9_stats.hdr_paper_white_nits = (sc.phase9_cfg.hdr_paper_white_nits > 1.0f)
            ? sc.phase9_cfg.hdr_paper_white_nits
            : std::max(sp.hdr_params[1], 80.0f);
        sc.phase15_stats.instance_cap       = sc.instance_cap;
        sc.phase15_stats.max_pose_instances = TR_RHI_MAX_POSE_INSTANCES;
        sc.phase15_stats.max_vfx            = TR_RHI_MAX_VFX;
        sc.phase15_stats.max_ui_prims       = TR_RHI_MAX_UI_PRIMS;
        sc.phase15_stats.max_host_ui_prims  = TR_RHI_MAX_HOST_UI_PRIMS;
        sc.phase15_stats.host_ui_active     = 0u;
        sc.phase15_stats.host_ui_prims_count = 0u;
        sc.phase15_stats.host_ui_draw_calls = 0u;
        if (draw_ui_vec || draw_host_ui_vec) {
            nvrhi::IGraphicsPipeline *ui_pso = present_fb ? sc.pso_ui_vector_surface.Get() : sc.pso_ui_vector_ldr.Get();
            if (ui_pso) {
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
                if (draw_ui_vec && sc.bs_ui_vector) {
                    nvrhi::GraphicsState ugs;
                    ugs.pipeline = ui_pso;
                    ugs.framebuffer = ui_target_fb;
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
                    fg_any_ui_drawn = true;
                }
                if (draw_host_ui_vec && sc.bs_host_ui_vector) {
                    nvrhi::GraphicsState hgs;
                    hgs.pipeline = ui_pso;
                    hgs.framebuffer = ui_target_fb;
                    hgs.viewport.addViewportAndScissorRect(nvrhi::Viewport(static_cast<float>(tw), static_cast<float>(th)));
                    hgs.bindings = { sc.bs_host_ui_vector };
                    cmd->setGraphicsState(hgs);
                    cmd->setPushConstants(&uip, sizeof(uip));
                    nvrhi::DrawArguments hda;
                    hda.vertexCount = 6u;
                    hda.instanceCount = sc.host_ui_prim_count;
                    cmd->draw(hda);
                    ++draw_calls;
                    sc.phase15_stats.host_ui_active = 1u;
                    sc.phase15_stats.host_ui_prims_count = sc.host_ui_prim_count;
                    sc.phase15_stats.host_ui_draw_calls = 1u;
                    fg_any_ui_drawn = true;
                }
                sc.phase9_stats.ui_pass_us = static_cast<uint32_t>(now_us() - t_ui0);
            }
        }

        // Pass 6d: Phase 17 Premultiplied-Alpha UI Composite onto real backbuffer for XeSS-FG / DLSS-G
        // (FSR 3.1/4 composites `fg_ui_tex` onto BOTH real and generated frames inside its swapchain!)
        if (use_fg_split && fg_any_ui_drawn && !fg_swapchain_composites_ui(ctx) &&
            sc.pso_ui_composite_surface && sc.bs_ui_composite) {
            nvrhi::GraphicsState cgs;
            cgs.pipeline = sc.pso_ui_composite_surface;
            cgs.framebuffer = target_fb;
            cgs.viewport.addViewportAndScissorRect(nvrhi::Viewport(static_cast<float>(tw), static_cast<float>(th)));
            cgs.bindings = { sc.bs_ui_composite };
            cmd->setGraphicsState(cgs);
            nvrhi::DrawArguments cda;
            cda.vertexCount = 3u;
            cmd->draw(cda);
            ++draw_calls;
        }
    }
    } // end pt_post
    if (prof_enc) prof_post = now_us();

    // Phase 17: Prepare & Tag Frame Generation buffers (FSR 3.1/4 PrepareV2, XeSS-FG TagFrameResource, DLSS-G Tags)
    if (present_fb && ctx.surface_mode == TR_RHI_SURFACE_HWND) {
        fg_prepare_and_tag_frame(ctx, cmd, sp, reset_history, present_tex, fg_any_ui_drawn);
    }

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
    {
        ScopedHitch _hsub(&sc.hitch, kHitchSubmit);
        if (use_async_vol) {
            // Stage 1, Async Compute, and Stage 2 are already running on GPU; fence Async Compute -> submit Stage 3!
            if (async_any_submitted && async_vol_fence_id != 0ull) {
                ctx.device->queueWaitForCommandList(nvrhi::CommandQueue::Graphics, nvrhi::CommandQueue::Compute, async_vol_fence_id);
            }
            ctx.device->executeCommandList(sc.frame_cmd_s3.Get(), nvrhi::CommandQueue::Graphics);
        } else {
            ctx.device->executeCommandList(cmd);
        }
    }
    flush_phase4_post_execute(ctx);
    if (sample_pass_timers) {
        poll_phase5_rt_stats(ctx);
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
    mark_gpu_flora_readback_event(ctx);
    {
        const uint32_t enc_us = static_cast<uint32_t>(now_us() - enc_t0);
        sc.phase14_stats.cpu_encode_us = enc_us;
        if (tslot) {
            tslot->cpu_encode_us = enc_us;
            tslot->in_flight = true;
            sc.pass_timer_write_idx = (sc.pass_timer_write_idx + 1u) % kPassTimerRingSlots;
        }
        if (!sc.pass_timings.valid) {
            sc.pass_timings.cpu_encode_us = enc_us;
        }
    }
    if (!is_free_frame || (sc.frame_index & 63u) == 0u) {
        ctx.device->runGarbageCollection();
    }
    if (prof_enc) {
        prof_sub = now_us();
        const uint32_t fm = static_cast<uint32_t>(sc.frame_index & 127u);
        if (fm == 0u || fm == 1u || fm == 2u) {
            std::fprintf(stderr,
                "[ENC_PROF] f=%llu free=%d draws=%u(vb=%u,ab=%zu,aa=%zu) inst=%zu | prep=%llu cull=%llu vbuf_p4=%llu opq=%llu rt=%llu vfx_vol=%llu up=%llu post=%llu sub_gc=%llu | tot=%llu us\n",
                static_cast<unsigned long long>(sc.frame_index), is_free_frame ? 1 : 0, draw_calls,
                vbuf_draws, sc.cached_alpha_blend_meshes.size(), sc.cached_alpha_add_meshes.size(), n_inst,
                static_cast<unsigned long long>(prof_open - enc_t0),
                static_cast<unsigned long long>(prof_cull - prof_open),
                static_cast<unsigned long long>(prof_vbuf_p4 - prof_cull),
                static_cast<unsigned long long>(prof_opaque - prof_vbuf_p4),
                static_cast<unsigned long long>(prof_rt - prof_opaque),
                static_cast<unsigned long long>(prof_vfx - prof_rt),
                static_cast<unsigned long long>(prof_up - prof_vfx),
                static_cast<unsigned long long>(prof_post - prof_up),
                static_cast<unsigned long long>(prof_sub - prof_post),
                static_cast<unsigned long long>(prof_sub - enc_t0));
            std::fflush(stderr);
        }
    }
    if (ctx.d3d_device && (!is_free_frame || (sc.frame_index & 63u) == 17u)) {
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

    // Update Phase 5 Core Engine telemetry (preserve commit-frame retained/parallel telemetry on free-run frames)
    sc.phase5_stats.vbuffer_active           = (use_vbuffer && vbuf_draws > 0u) ? 1u : 0u;
    sc.phase5_stats.vbuffer_draws            = vbuf_draws;
    if (!is_free_frame) {
        sc.phase5_stats.retained_entities_active = active_retained_count;
        sc.phase5_stats.parallel_encode_active   = use_parallel_prep ? 1u : 0u;
    }
    sc.phase5_stats.retained_delta_updates   = sc.retained_delta_updates_acc;
    sc.phase5_stats.meshlet_cache_hits       = sc.meshlet_cache_hits.load(std::memory_order_relaxed);
    sc.phase5_stats.meshlet_cache_misses     = sc.meshlet_cache_misses.load(std::memory_order_relaxed);
    sc.phase5_stats.meshlet_cache_writes     = sc.meshlet_cache_writes->load(std::memory_order_relaxed);
    sc.phase5_stats.bindless_evictions       = sc.bindless_evictions_total;

    // Update Phase 6 non-readback telemetry fields
    sc.phase6_stats.cluster_lod_active         = (use_cluster_lod && use_meshlets) ? 1u : 0u;
    sc.phase6_stats.cluster_lod_meshes         = sc.lod_dag_meshes;
    sc.phase6_stats.cluster_lod_total_clusters = sc.lod_dag_total_clusters;
    sc.phase6_stats.hdr_display_supported      = ctx.caps.hdr_supported;
    sc.phase6_stats.hdr_active_mode            = ctx.surface_hdr_mode;
    sc.phase6_stats.hdr_output_max_nits        = ctx.caps.hdr_max_nits;
    sc.phase6_stats.hdr_output_min_nits        = ctx.hdr_output_min_nits;

    // Update Phase 11 GPU Hyper-Throughput telemetry (skip mutex lock on non-sampled free-run frames!)
    {
        if (!is_free_frame || (sc.frame_index & 15u) == 0u) {
            uint32_t p_act = 0u, p_hits = 0u, p_miss = 0u, p_kb = 0u;
            query_pso_cache_stats(ctx, p_act, p_hits, p_miss, p_kb);
            sc.phase11_stats.pso_cache_active     = p_act;
            sc.phase11_stats.pso_cache_hits       = p_hits;
            sc.phase11_stats.pso_cache_misses     = p_miss;
            sc.phase11_stats.pso_cache_kb         = p_kb;
            sc.phase11_stats.pso_init_us          = ctx.pso_init_us;
        }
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

    sc.hitch.end_frame(sc.frame_index);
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
    ++sc.deferred_release.wait_for_idle_avoided;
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

bool ensure_fg_split_targets(RhiContext &ctx, uint32_t w, uint32_t h, nvrhi::Format fmt) {
    if (!ctx.scene || !ctx.device || w == 0u || h == 0u || fmt == nvrhi::Format::UNKNOWN) return false;
    auto &sc = *ctx.scene;
    if (sc.fg_hudless_tex && sc.fg_ui_tex && sc.fg_ui_fb && sc.bs_ui_composite &&
        sc.fg_tex_w == w && sc.fg_tex_h == h && sc.fg_tex_fmt == fmt) {
        return true;
    }
    release_fg_split_targets(ctx);

    nvrhi::TextureDesc hd;
    hd.width = w;
    hd.height = h;
    hd.format = fmt;
    hd.isRenderTarget = true;
    hd.isShaderResource = true;
    hd.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
    hd.debugName = "Phase17_FgHudlessColor";
    sc.fg_hudless_tex = ctx.device->createTexture(hd);

    nvrhi::TextureDesc ud;
    ud.width = w;
    ud.height = h;
    ud.format = fmt;
    ud.isRenderTarget = true;
    ud.isShaderResource = true;
    ud.setClearValue(nvrhi::Color(0.0f, 0.0f, 0.0f, 0.0f));
    ud.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
    ud.debugName = "Phase17_FgIsolatedUiOverlay";
    sc.fg_ui_tex = ctx.device->createTexture(ud);

    if (!sc.fg_hudless_tex || !sc.fg_ui_tex) {
        release_fg_split_targets(ctx);
        return false;
    }

    nvrhi::FramebufferDesc fbd;
    fbd.addColorAttachment(sc.fg_ui_tex);
    sc.fg_ui_fb = ctx.device->createFramebuffer(fbd);
    if (!sc.fg_ui_fb) {
        release_fg_split_targets(ctx);
        return false;
    }

    if (sc.bl_ui_composite) {
        nvrhi::BindingSetDesc bsd;
        bsd.addItem(nvrhi::BindingSetItem::Texture_SRV(0, sc.fg_ui_tex));
        sc.bs_ui_composite = ctx.device->createBindingSet(bsd, sc.bl_ui_composite);
    }

    sc.fg_tex_w = w;
    sc.fg_tex_h = h;
    sc.fg_tex_fmt = fmt;
    return true;
}

void release_fg_split_targets(RhiContext &ctx) {
    if (!ctx.scene) return;
    auto &sc = *ctx.scene;
    sc.bs_ui_composite = nullptr;
    sc.fg_ui_fb        = nullptr;
    sc.fg_ui_tex       = nullptr;
    sc.fg_hudless_tex  = nullptr;
    sc.fg_tex_w        = 0u;
    sc.fg_tex_h        = 0u;
    sc.fg_tex_fmt      = nvrhi::Format::UNKNOWN;
}

bool rebuild_scene_surface_pipeline(RhiContext &ctx) {
    if (!ctx.scene || ctx.swapchain_fbs.empty()) return true;
    const auto &fbi = ctx.swapchain_fbs[0]->getFramebufferInfo();
    ctx.scene->pso_post_surface         = build_post_pipeline(ctx, fbi);
    ctx.scene->pso_overlay_surface      = build_overlay_pipeline(ctx, fbi);
    ctx.scene->pso_ui_vector_surface    = build_ui_vector_pipeline(ctx, fbi);
    ctx.scene->pso_entity_hud_surface   = build_entity_hud_pipeline(ctx, fbi);
    ctx.scene->pso_ui_composite_surface = build_ui_composite_pipeline(ctx, fbi);
    return ctx.scene->pso_post_surface != nullptr &&
           ctx.scene->pso_overlay_surface != nullptr &&
           ctx.scene->pso_ui_vector_surface != nullptr;
}

void release_scene_surface_pipeline(RhiContext &ctx) {
    if (ctx.scene) {
        ctx.scene->pso_post_surface         = nullptr;
        ctx.scene->pso_overlay_surface      = nullptr;
        ctx.scene->pso_ui_vector_surface    = nullptr;
        ctx.scene->pso_entity_hud_surface   = nullptr;
        ctx.scene->pso_ui_composite_surface = nullptr;
        release_fg_split_targets(ctx);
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
    sc.cached_upscale_cb_valid = false;
    sc.bloom_cbs_cached = false;
    sc.cached_lp_valid = false;
    sc.cached_cull_cb_valid = false;
    upscaler_invalidate_caches(ctx);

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

        // Phase 23: Pre-water opaque HDR & Depth snapshot targets for True Depth-Refraction Water & Lava
        nvrhi::TextureDesc whd;
        whd.width = render_w; whd.height = render_h;
        whd.format = nvrhi::Format::RGBA16_FLOAT;
        whd.isShaderResource = true;
        whd.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        whd.debugName = "Phase23_WaterRefractHDR";
        sc.water_refract_hdr_tex = ctx.device->createTexture(whd);

        nvrhi::TextureDesc wdd;
        wdd.width = render_w; wdd.height = render_h;
        wdd.format = nvrhi::Format::D32;
        wdd.isRenderTarget = true; wdd.isShaderResource = true; wdd.isTypeless = true;
        wdd.setClearValue(nvrhi::Color(1.0f, 0.0f, 0.0f, 0.0f));
        wdd.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        wdd.debugName = "Phase23_WaterRefractDepth";
        sc.water_refract_depth_tex = ctx.device->createTexture(wdd);

        if (!sc.hdr_tex || !sc.motion_tex || !sc.reactive_tex || !sc.gbuf_nrm_tex || !sc.vbuf_tex || !sc.linear_depth_tex || !sc.depth_tex || !sc.water_refract_hdr_tex || !sc.water_refract_depth_tex) return false;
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
        ++sc.deferred_release.wait_for_idle_avoided;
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
    if (sc.bl_scene && sc.p4 && sc.foliage_stamp_tex[0] && sc.water_refract_hdr_tex && sc.water_refract_depth_tex) {
        auto build_scene_bs_res = [&](nvrhi::IBuffer *inst_buf, nvrhi::IBuffer *vis_buf, nvrhi::IBuffer *prev_buf) {
            nvrhi::BindingSetDesc bd;
            bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
            bd.addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(uint32_t)));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, inst_buf));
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
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(12, prev_buf));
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
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(27, sc.water_refract_hdr_tex));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(28, sc.water_refract_depth_tex, depth_srv_format(ctx)));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(29, get_terrain_vt_albedo_tex(sc)));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(30, get_terrain_vt_normal_tex(sc)));
            bd.addItem(nvrhi::BindingSetItem::Texture_SRV(31, get_terrain_vt_geom_tex(sc)));
            return ctx.device->createBindingSet(bd, sc.bl_scene);
        };
        sc.bs_scene       = build_scene_bs_res(sc.instance_buf, sc.visible_idx_buf, sc.prev_instance_buf);
        sc.bs_scene_pass2 = build_scene_bs_res(sc.instance_buf, sc.visible_idx_pass2_buf, sc.prev_instance_buf);
        sc.bs_flora_draw  = build_scene_bs_res(get_gpu_flora_instance_buf(sc), sc.visible_idx_buf, get_gpu_flora_prev_mats_buf(sc));
        if (!sc.bs_scene || !sc.bs_scene_pass2 || !sc.bs_flora_draw) return false;
    }
    // Invalidate the entire tiled route on resize before making replacement sets.
    sc.bs_vbuf_classify = nullptr;
    sc.bs_vbuf_terrain_tiles = nullptr;
    sc.bs_vbuf_generic_tiles = nullptr;
    if (sc.bl_vbuf_classify && sc.bl_vbuf_tiles && sc.vbuf_tex) {
        const uint64_t tile_count = uint64_t((render_w + 7u) / 8u) * ((render_h + 7u) / 8u);
        auto make_tiles = [&](const char *name, uint64_t count, bool indirect) {
            nvrhi::BufferDesc desc;
            desc.debugName = name;
            desc.byteSize = count * sizeof(uint32_t);
            desc.structStride = sizeof(uint32_t);
            desc.canHaveUAVs = true;
            desc.isDrawIndirectArgs = indirect;
            desc.enableAutomaticStateTracking(indirect ? nvrhi::ResourceStates::IndirectArgument : nvrhi::ResourceStates::ShaderResource);
            return ctx.device->createBuffer(desc);
        };
        sc.vbuf_terrain_tiles_buf = make_tiles("VBufferTerrainTiles", tile_count, false);
        sc.vbuf_generic_tiles_buf = make_tiles("VBufferGenericTiles", tile_count, false);
        sc.vbuf_indirect_args = make_tiles("VBufferShadeArgs", 6u, true);
        if (sc.vbuf_terrain_tiles_buf && sc.vbuf_generic_tiles_buf && sc.vbuf_indirect_args) {
            sc.bs_vbuf_classify = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
                .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
                .addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(uint32_t)))
                .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(11, sc.draw_meta_buf))
                .addItem(nvrhi::BindingSetItem::Texture_SRV(21, sc.vbuf_tex))
                .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(32, sc.cull_mesh_meta_buf))
                .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(4, sc.vbuf_terrain_tiles_buf))
                .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(5, sc.vbuf_generic_tiles_buf))
                .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(6, sc.vbuf_indirect_args)), sc.bl_vbuf_classify);
            sc.bs_vbuf_terrain_tiles = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
                .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.vbuf_terrain_tiles_buf)), sc.bl_vbuf_tiles);
            sc.bs_vbuf_generic_tiles = ctx.device->createBindingSet(nvrhi::BindingSetDesc()
                .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.vbuf_generic_tiles_buf)), sc.bl_vbuf_tiles);
        }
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
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(29, get_terrain_vt_albedo_tex(sc)));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(30, get_terrain_vt_normal_tex(sc)));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(31, get_terrain_vt_geom_tex(sc)));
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

    // Phase 16: Initialize 64 MiB Placed D3D12 Texture Heap Pool & zero-overhead rdtsc Hitch Profiler
    {
        bool log_hitch = false;
#ifdef _WIN32
        char hb[8] = {};
        if (GetEnvironmentVariableA("THREERT_HITCH_LOG", hb, sizeof(hb)) > 0 && hb[0] == '1') {
            log_hitch = true;
        }
        if (ctx.caps.backend_id == TR_RHI_BACKEND_D3D12 && ctx.d3d_device) {
            sc.placed_tex_pool.init(ctx.d3d_device.Get(), true);
        }
#endif
        sc.phase16_cfg.hitch_log_stderr = log_hitch ? 1u : 0u;
        sc.hitch.init(log_hitch, sc.phase16_cfg.hitch_threshold_ms);
        sc.entity_hud_cpu.resize(TR_RHI_MAX_ENTITY_HUD);
        sc.entity_hud_ul.resize(TR_RHI_MAX_ENTITY_HUD, 1u);
        sc.entity_hud_spans_scratch.reserve(256u);
    }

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

    sc.instance_buf               = make_sb(sc.instance_cap, sizeof(TrRhiInstance), true, false, nvrhi::ResourceStates::ShaderResource, "InstancesSB");
    sc.prev_instance_buf          = make_sb(sc.instance_cap, 64u, true, false, nvrhi::ResourceStates::ShaderResource, "PrevModelsSB");
    sc.visible_idx_buf            = make_sb(sc.instance_cap, sizeof(uint32_t), true, false, nvrhi::ResourceStates::ShaderResource, "VisibleIdxSB");
    sc.visible_idx_pass2_buf      = make_sb(sc.instance_cap, sizeof(uint32_t), true, false, nvrhi::ResourceStates::ShaderResource, "VisibleIdxPass2SB");
    sc.occluded_idx_buf           = make_sb(sc.instance_cap, sizeof(uint32_t), true, false, nvrhi::ResourceStates::ShaderResource, "OccludedIdxSB");
    sc.occluded_count_buf         = make_sb(4u, sizeof(uint32_t), true, false, nvrhi::ResourceStates::ShaderResource, "OccludedCountSB");
    sc.cull_mesh_meta_buf         = make_sb(TR_RHI_MAX_MESHES, sizeof(GpuCullMeshMeta), false, false, nvrhi::ResourceStates::ShaderResource, "CullMeshMetaSB");
    sc.indirect_buf               = make_sb(TR_RHI_MAX_MESHES, sizeof(GpuDrawIndexedIndirectArgs), true, true, nvrhi::ResourceStates::IndirectArgument, "IndirectArgsSB");
    sc.indirect_pass2_buf         = make_sb(TR_RHI_MAX_MESHES, sizeof(GpuDrawIndexedIndirectArgs), true, true, nvrhi::ResourceStates::IndirectArgument, "IndirectArgsPass2SB");
    sc.meshlet_indirect_buf       = make_sb(TR_RHI_MAX_MESHES, sizeof(GpuDispatchMeshIndirectArgs), true, true, nvrhi::ResourceStates::IndirectArgument, "MeshletIndirectSB");
    sc.meshlet_indirect_pass2_buf = make_sb(TR_RHI_MAX_MESHES, sizeof(GpuDispatchMeshIndirectArgs), true, true, nvrhi::ResourceStates::IndirectArgument, "MeshletIndirectPass2SB");
    sc.lights_buf                 = make_sb(TR_RHI_MAX_LIGHTS, sizeof(TrRhiPointLight), true, false, nvrhi::ResourceStates::NonPixelShaderResource, "LightsSB");
    sc.skin_mats_buf              = make_sb(static_cast<size_t>(TR_RHI_MAX_SKIN_SLOTS) * TR_RHI_MAX_BONES, 64u, true, false, nvrhi::ResourceStates::ShaderResource, "SkinMatsSB");
    sc.prev_skin_mats_buf         = make_sb(static_cast<size_t>(TR_RHI_MAX_SKIN_SLOTS) * TR_RHI_MAX_BONES, 64u, true, false, nvrhi::ResourceStates::ShaderResource, "PrevSkinMatsSB");
    sc.vfx_buf                    = make_sb(TR_RHI_MAX_VFX, sizeof(TrRhiVfxInstance), false, false, nvrhi::ResourceStates::ShaderResource, "VfxSB");
    sc.alpha_verts_buf            = make_sb(TR_RHI_MAX_ALPHA_VERTS, sizeof(TrRhiAlphaVertex), false, false, nvrhi::ResourceStates::ShaderResource, "AlphaVertsSB");
    sc.alpha_quads_buf            = make_sb(TR_RHI_MAX_ALPHA_QUADS, sizeof(TrRhiAlphaQuad), false, false, nvrhi::ResourceStates::ShaderResource, "AlphaQuadsSB");
    sc.static_alpha_verts_buf     = make_sb(TR_RHI_MAX_STATIC_ALPHA_VERTS, sizeof(TrRhiAlphaVertex), false, false, nvrhi::ResourceStates::ShaderResource, "StaticAlphaVertsSB");
    sc.line_verts_buf             = make_sb(TR_RHI_MAX_LINE_VERTS, sizeof(TrRhiLineVertex), false, false, nvrhi::ResourceStates::ShaderResource, "LineVertsSB");
    sc.overlay_verts_buf          = make_sb(TR_RHI_MAX_OVERLAY_VERTS, sizeof(TrRhiOverlayVertex), false, false, nvrhi::ResourceStates::ShaderResource, "OverlayVertsSB");
    sc.ui_prims_buf               = make_sb(TR_RHI_MAX_UI_PRIMS, sizeof(TrRhiUiPrim), false, false, nvrhi::ResourceStates::ShaderResource, "UiPrimsSB");
    sc.host_ui_prims_buf          = make_sb(TR_RHI_MAX_HOST_UI_PRIMS, sizeof(TrRhiUiPrim), false, false, nvrhi::ResourceStates::ShaderResource, "HostUiPrimsSB");
    sc.draw_meta_buf              = make_sb(TR_RHI_MAX_MESHES, sizeof(GpuDrawMeta), false, false, nvrhi::ResourceStates::ShaderResource, "DrawMetaSB");
    sc.auto_exp_hist_buf          = make_sb(256u, sizeof(uint32_t), true, false, nvrhi::ResourceStates::UnorderedAccess, "AutoExpHistSB");
    sc.auto_exp_buf               = make_sb(1u, sizeof(float), true, false, nvrhi::ResourceStates::ShaderResource, "AutoExpSB");
    // Phase 11.2 + 14.2: GPU-Driven ExecuteIndirect Multi-Draw-Indirect (MDI) Meshlet Buffers
    sc.mdi_bucket_entries_buf     = make_sb(TR_RHI_MAX_MESHES, 8u, false, false, nvrhi::ResourceStates::ShaderResource, "MdiBucketEntriesSB");
    sc.mdi_vbuf_entries_buf       = make_sb(TR_RHI_MAX_MESHES, 8u, false, false, nvrhi::ResourceStates::ShaderResource, "MdiVbufEntriesSB");
    sc.mdi_meshlet_args_buf       = make_sb(static_cast<size_t>(SceneState::kMdiMaxBuckets) * SceneState::kMdiSlotStride, 16u, true, true, nvrhi::ResourceStates::IndirectArgument, "MdiMeshletArgsSB");
    sc.mdi_meshlet_counts_buf     = make_sb(SceneState::kMdiMaxBuckets, sizeof(uint32_t), true, true, nvrhi::ResourceStates::IndirectArgument, "MdiMeshletCountsSB");
    sc.mdi_pass2_args_buf         = make_sb(static_cast<size_t>(SceneState::kMdiMaxBuckets) * SceneState::kMdiSlotStride, 16u, true, true, nvrhi::ResourceStates::IndirectArgument, "MdiPass2ArgsSB");
    sc.mdi_pass2_counts_buf       = make_sb(SceneState::kMdiMaxBuckets, sizeof(uint32_t), true, true, nvrhi::ResourceStates::IndirectArgument, "MdiPass2CountsSB");
    sc.mdi_entries_scratch.reserve(static_cast<size_t>(TR_RHI_MAX_MESHES) * 2u);
    // Phase 14.1: GPU Pose Snapshot Buffers (compact 64B TRS samples for zero-CPU free-running interpolation)
    sc.pose_prev_buf              = make_sb(TR_RHI_MAX_POSE_INSTANCES, sizeof(TrRhiPoseSample), false, false, nvrhi::ResourceStates::ShaderResource, "Phase14_PosePrevSB");
    sc.pose_curr_buf              = make_sb(TR_RHI_MAX_POSE_INSTANCES, sizeof(TrRhiPoseSample), false, false, nvrhi::ResourceStates::ShaderResource, "Phase14_PoseCurrSB");
    // Phase 16: Persistent GPU Entity HUD + Ground AO SSBO (16,384 x 64B = 1 MiB, updated on dirty spans only)
    sc.entity_hud_buf             = make_sb(TR_RHI_MAX_ENTITY_HUD, sizeof(TrRhiEntityHudState), false, false, nvrhi::ResourceStates::ShaderResource, "Phase16_EntityHudSB");

    if (!sc.scene_cb || !sc.upscale_cb || !sc.cull_cb || !sc.cull_cb_pass2 ||
        !sc.instance_buf || !sc.prev_instance_buf || !sc.visible_idx_buf || !sc.visible_idx_pass2_buf ||
        !sc.occluded_idx_buf || !sc.occluded_count_buf || !sc.cull_mesh_meta_buf ||
        !sc.indirect_buf || !sc.indirect_pass2_buf || !sc.meshlet_indirect_buf || !sc.meshlet_indirect_pass2_buf ||
        !sc.lights_buf || !sc.skin_mats_buf || !sc.prev_skin_mats_buf || !sc.vfx_buf ||
        !sc.alpha_verts_buf || !sc.alpha_quads_buf || !sc.static_alpha_verts_buf || !sc.line_verts_buf || !sc.overlay_verts_buf ||
        !sc.ui_prims_buf || !sc.host_ui_prims_buf || !sc.draw_meta_buf || !sc.auto_exp_hist_buf || !sc.auto_exp_buf ||
        !sc.mdi_bucket_entries_buf || !sc.mdi_vbuf_entries_buf || !sc.mdi_meshlet_args_buf || !sc.mdi_meshlet_counts_buf || !sc.mdi_pass2_args_buf || !sc.mdi_pass2_counts_buf) {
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
        ++sc.deferred_release.wait_for_idle_avoided;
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
    sc.fs_pbr_foliage    = mk_sh(nvrhi::ShaderType::Pixel,   "fs_pbr_foliage",    g_pbr_foliage_fs,    sizeof(g_pbr_foliage_fs),    g_pbr_foliage_fs_spv,    sizeof(g_pbr_foliage_fs_spv));
    sc.vs_vfx            = mk_sh(nvrhi::ShaderType::Vertex,  "vs_vfx",            g_vfx_vs,            sizeof(g_vfx_vs),            g_vfx_vs_spv,            sizeof(g_vfx_vs_spv));
    sc.fs_vfx            = mk_sh(nvrhi::ShaderType::Pixel,   "fs_vfx",            g_vfx_fs,            sizeof(g_vfx_fs),            g_vfx_fs_spv,            sizeof(g_vfx_fs_spv));
    sc.vs_alpha          = mk_sh(nvrhi::ShaderType::Vertex,  "vs_alpha",          g_alpha_vs,          sizeof(g_alpha_vs),          g_alpha_vs_spv,          sizeof(g_alpha_vs_spv));
    sc.fs_alpha          = mk_sh(nvrhi::ShaderType::Pixel,   "fs_alpha",          g_alpha_fs,          sizeof(g_alpha_fs),          g_alpha_fs_spv,          sizeof(g_alpha_fs_spv));
    sc.vs_alpha_inst     = mk_sh(nvrhi::ShaderType::Vertex,  "vs_alpha_inst",     g_alpha_inst_vs,     sizeof(g_alpha_inst_vs),     g_alpha_inst_vs_spv,     sizeof(g_alpha_inst_vs_spv));
    sc.fs_alpha_inst     = mk_sh(nvrhi::ShaderType::Pixel,   "fs_alpha_inst",     g_alpha_inst_fs,     sizeof(g_alpha_inst_fs),     g_alpha_inst_fs_spv,     sizeof(g_alpha_inst_fs_spv));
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
    sc.cs_interp_instances = mk_sh(nvrhi::ShaderType::Compute, "cs_interp_instances", g_interp_instances_cs,  sizeof(g_interp_instances_cs),  g_interp_instances_cs_spv,  sizeof(g_interp_instances_cs_spv));
    sc.vs_entity_ao        = mk_sh(nvrhi::ShaderType::Vertex,  "vs_entity_ground_ao", g_entity_ao_vs,         sizeof(g_entity_ao_vs),         g_entity_ao_vs_spv,         sizeof(g_entity_ao_vs_spv));
    sc.fs_entity_ao        = mk_sh(nvrhi::ShaderType::Pixel,   "fs_entity_ground_ao", g_entity_ao_fs,         sizeof(g_entity_ao_fs),         g_entity_ao_fs_spv,         sizeof(g_entity_ao_fs_spv));
    sc.vs_entity_hud       = mk_sh(nvrhi::ShaderType::Vertex,  "vs_entity_hud_gpu",   g_entity_hud_vs,        sizeof(g_entity_hud_vs),        g_entity_hud_vs_spv,        sizeof(g_entity_hud_vs_spv));
    sc.fs_entity_hud       = mk_sh(nvrhi::ShaderType::Pixel,   "fs_entity_hud_gpu",   g_entity_hud_fs,        sizeof(g_entity_hud_fs),        g_entity_hud_fs_spv,        sizeof(g_entity_hud_fs_spv));
    sc.vs_ui_composite     = mk_sh(nvrhi::ShaderType::Vertex,  "vs_ui_composite",     g_ui_composite_vs,      sizeof(g_ui_composite_vs),      g_ui_composite_vs_spv,      sizeof(g_ui_composite_vs_spv));
    sc.fs_ui_composite     = mk_sh(nvrhi::ShaderType::Pixel,   "fs_ui_composite",     g_ui_composite_fs,      sizeof(g_ui_composite_fs),      g_ui_composite_fs_spv,      sizeof(g_ui_composite_fs_spv));
    sc.cs_reset_indirect   = mk_sh(nvrhi::ShaderType::Compute, "cs_reset_indirect",   g_reset_indirect_cs,    sizeof(g_reset_indirect_cs),    g_reset_indirect_cs_spv,    sizeof(g_reset_indirect_cs_spv));

    if (!sc.cs_cull || !sc.cs_cull_pass2 || !sc.cs_hiz_mip0 || !sc.cs_hiz_down || !sc.cs_pmrem ||
        !sc.vs_shadow || !sc.vs_shadow_skinned || !sc.vs_shadow_pbr ||
        !sc.vs_sky || !sc.fs_sky || !sc.vs_pbr || !sc.vs_pbr_skinned || !sc.fs_pbr ||
        !sc.vs_pbr_ext || !sc.fs_pbr_ext || !sc.vs_vfx || !sc.fs_vfx ||
        !sc.vs_alpha || !sc.fs_alpha || !sc.vs_alpha_inst || !sc.fs_alpha_inst || !sc.vs_line || !sc.fs_line ||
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
        sc.cs_vbuf_classify = mk_sh(nvrhi::ShaderType::Compute, "cs_vbuffer_classify", g_vbuf_classify_cs, sizeof(g_vbuf_classify_cs), g_vbuf_classify_cs_spv, sizeof(g_vbuf_classify_cs_spv));
        sc.cs_vbuf_shade_terrain = mk_sh(nvrhi::ShaderType::Compute, "cs_vbuffer_shade_terrain", g_vbuf_shade_terrain_cs, sizeof(g_vbuf_shade_terrain_cs), g_vbuf_shade_terrain_cs_spv, sizeof(g_vbuf_shade_terrain_cs_spv));
        sc.cs_vbuf_shade_tiled = mk_sh(nvrhi::ShaderType::Compute, "cs_vbuffer_shade_tiled", g_vbuf_shade_tiled_cs, sizeof(g_vbuf_shade_tiled_cs), g_vbuf_shade_tiled_cs_spv, sizeof(g_vbuf_shade_tiled_cs_spv));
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
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(27));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(28));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(29));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(30));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(31));
        sc.bl_scene = ctx.device->createBindingLayout(ld);

        // Initialize Phase 6.3 Clouds & Phase 7 Destruction early so t22..t24 exist for bl_scene!
        // Note: sc.bs_scene, sc.bs_scene_pass2, and sc.bs_flora_draw are created in rebuild_scene_resolution_targets
        // once Phase 23 water_refract targets, terrain_vt, and gpu_flora buffers are initialized.
        if (!init_phase6_clouds(ctx)) return false;
        if (!init_phase7_destruction(ctx)) return false;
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
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(29));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(30));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(31));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(2));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(3));
        sc.bl_vbuf_shade = ctx.device->createBindingLayout(ld);
        nvrhi::BindingLayoutDesc classify;
        classify.setVisibility(nvrhi::ShaderType::Compute).setRegisterSpaceAndDescriptorSet(0u)
            .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0))
            .addItem(nvrhi::BindingLayoutItem::PushConstants(1, sizeof(uint32_t)))
            .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(11))
            .addItem(nvrhi::BindingLayoutItem::Texture_SRV(21))
            .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(32))
            .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(4))
            .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(5))
            .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(6));
        sc.bl_vbuf_classify = ctx.device->createBindingLayout(classify);
        nvrhi::BindingLayoutDesc tiles;
        tiles.setVisibility(nvrhi::ShaderType::Compute).setRegisterSpaceAndDescriptorSet(3u)
            .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        sc.bl_vbuf_tiles = ctx.device->createBindingLayout(tiles);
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
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(2));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(0));
        sc.bl_alpha = ctx.device->createBindingLayout(ld);

        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd.addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(uint32_t)));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.alpha_verts_buf));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sc.line_verts_buf));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(2, sc.alpha_quads_buf));
        bd.addItem(nvrhi::BindingSetItem::Sampler(0, sc.pbr_sampler));
        sc.bs_alpha = ctx.device->createBindingSet(bd, sc.bl_alpha);

        nvrhi::BindingSetDesc bds;
        bds.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bds.addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(uint32_t)));
        bds.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.static_alpha_verts_buf));
        bds.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sc.line_verts_buf));
        bds.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(2, sc.alpha_quads_buf));
        bds.addItem(nvrhi::BindingSetItem::Sampler(0, sc.pbr_sampler));
        sc.bs_static_alpha = ctx.device->createBindingSet(bds, sc.bl_alpha);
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
        sc.bl_alpha_inst = ctx.device->createBindingLayout(ld);

        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd.addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(uint32_t)));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.instance_buf));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sc.draw_meta_buf));
        bd.addItem(nvrhi::BindingSetItem::Sampler(0, sc.pbr_sampler));
        sc.bs_alpha_inst = ctx.device->createBindingSet(bd, sc.bl_alpha_inst);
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

        nvrhi::BindingSetDesc hbd;
        hbd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        hbd.addItem(nvrhi::BindingSetItem::PushConstants(1, 16u));
        hbd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.host_ui_prims_buf));
        sc.bs_host_ui_vector = ctx.device->createBindingSet(hbd, sc.bl_ui_vector);
    }
    // Phase 16: Persistent GPU Entity HUD & World-Space Ground AO binding layout & set
    if (sc.entity_hud_buf) {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::All;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::PushConstants(1, sizeof(EntityOverlayPushCpu)));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        sc.bl_entity_overlay = ctx.device->createBindingLayout(ld);

        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd.addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(EntityOverlayPushCpu)));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.entity_hud_buf));
        sc.bs_entity_overlay = ctx.device->createBindingSet(bd, sc.bl_entity_overlay);
    }
    // Phase 17: Premultiplied-Alpha Fullscreen UI Composite binding layout (for HUD-less Frame Generation)
    if (sc.vs_ui_composite && sc.fs_ui_composite) {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Pixel;
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(0));
        sc.bl_ui_composite = ctx.device->createBindingLayout(ld);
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

        auto build_mdi_pack_bs = [&](nvrhi::IBuffer *entries_buf, nvrhi::IBuffer *src_args, nvrhi::IBuffer *dst_args, nvrhi::IBuffer *dst_cnts) {
            nvrhi::BindingSetDesc bd;
            bd.addItem(nvrhi::BindingSetItem::PushConstants(0, sizeof(MdiPackPushCpu)));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, entries_buf));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, src_args));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, dst_args));
            bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(1, dst_cnts));
            return ctx.device->createBindingSet(bd, sc.bl_mdi_pack);
        };
        sc.bs_mdi_pack_vbuf  = build_mdi_pack_bs(sc.mdi_vbuf_entries_buf,   sc.meshlet_indirect_buf,       sc.mdi_meshlet_args_buf, sc.mdi_meshlet_counts_buf);
        sc.bs_mdi_pack_pass1 = build_mdi_pack_bs(sc.mdi_bucket_entries_buf, sc.meshlet_indirect_buf,       sc.mdi_meshlet_args_buf, sc.mdi_meshlet_counts_buf);
        sc.bs_mdi_pack_pass2 = build_mdi_pack_bs(sc.mdi_bucket_entries_buf, sc.meshlet_indirect_pass2_buf, sc.mdi_pass2_args_buf,   sc.mdi_pass2_counts_buf);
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
    // Phase 14.1 GPU Pose Interpolation & Phase 14.2 GPU Indirect Reset Binding Layouts & Sets
    if (sc.cs_interp_instances && sc.pose_prev_buf && sc.pose_curr_buf) {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::PushConstants(0, sizeof(Phase14PushCpu)));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(1));
        sc.bl_interp_instances = ctx.device->createBindingLayout(ld);

        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::PushConstants(0, sizeof(Phase14PushCpu)));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.pose_prev_buf));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sc.pose_curr_buf));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, sc.instance_buf));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(1, sc.prev_instance_buf));
        sc.bs_interp_instances = ctx.device->createBindingSet(bd, sc.bl_interp_instances);
    }
    if (sc.cs_reset_indirect) {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::PushConstants(0, sizeof(Phase14PushCpu)));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(2));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(2));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(3));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(4));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(5));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(6));
        sc.bl_reset_indirect = ctx.device->createBindingLayout(ld);

        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::PushConstants(0, sizeof(Phase14PushCpu)));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(2, sc.cull_mesh_meta_buf));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(2, sc.indirect_buf));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(3, sc.meshlet_indirect_buf));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(4, sc.indirect_pass2_buf));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(5, sc.meshlet_indirect_pass2_buf));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(6, sc.occluded_count_buf));
        sc.bs_reset_indirect = ctx.device->createBindingSet(bd, sc.bl_reset_indirect);
    }
    // Phase 5: Initialize Hardware DXR 1.1 / RayQuery, DirectStorage Async Streaming & 1M GPU Compute VFX before building resolution bindings!
    if (!init_phase5_rt(ctx)) return false;
    if (!init_stream_queue(ctx)) return false;
    init_gpu_vfx_system(ctx);
    init_gpu_skin_system(ctx);
    init_terrain_vt_system(ctx);
    init_gpu_flora_system(ctx);

    // Now populate all resolution-dependent binding sets (Scene, Flora, Bloom, LinearDepth, TAAU, RCAS, Post, Hi-Z, GTAO, Phase 4 & Phase 5 RT)
    if (!rebuild_scene_resolution_targets(ctx, ctx.width, ctx.height, ctx.width, ctx.height)) {
        return false;
    }

    // 8. Compute, Graphics & SM 6.6 Hardware Meshlet Pipelines (Phase 23: parallelized across worker threads on D3D12)
    {
        const bool parallel_pso = (ctx.caps.backend_id == TR_RHI_BACKEND_D3D12);
        ParallelPsoBatch pso_batch;
        pso_batch.reserve(48u);

        auto add_cs = [&](nvrhi::ComputePipelineHandle &dst, nvrhi::IShader *cs, std::initializer_list<nvrhi::BindingLayoutHandle> layouts) {
            if (!cs) return;
            nvrhi::ComputePipelineDesc cpd;
            cpd.CS = cs;
            for (const auto &bl : layouts) cpd.bindingLayouts.push_back(bl);
            pso_batch.add([&ctx, &dst, cpd]() { dst = ctx.device->createComputePipeline(cpd); });
        };
        auto add_gfx = [&](nvrhi::GraphicsPipelineHandle &dst, nvrhi::GraphicsPipelineDesc gpd, const nvrhi::FramebufferInfo &fbi) {
            pso_batch.add([&ctx, &dst, gpd, fbi]() { dst = ctx.device->createGraphicsPipeline(gpd, fbi); });
        };
        auto add_ml = [&](nvrhi::MeshletPipelineHandle &dst, nvrhi::MeshletPipelineDesc mpd, const nvrhi::FramebufferInfo &fbi) {
            pso_batch.add([&ctx, &dst, mpd, fbi]() { dst = ctx.device->createMeshletPipeline(mpd, fbi); });
        };

        add_cs(sc.pso_cull,         sc.cs_cull,         { sc.bl_cull });
        add_cs(sc.pso_cull_pass2,   sc.cs_cull_pass2,   { sc.bl_cull_pass2 });
        add_cs(sc.pso_hiz_mip0,     sc.cs_hiz_mip0,     { sc.bl_hiz });
        add_cs(sc.pso_hiz_down,     sc.cs_hiz_down,     { sc.bl_hiz });
        add_cs(sc.pso_pmrem,        sc.cs_pmrem,        { sc.bl_pmrem });
        add_cs(sc.pso_gtao,         sc.cs_gtao,         { sc.bl_gtao });
        add_cs(sc.pso_gtao_blur,    sc.cs_gtao_blur,    { sc.bl_gtao_blur });
        add_cs(sc.pso_bloom,        sc.cs_bloom,        { sc.bl_bloom });
        add_cs(sc.pso_linear_depth, sc.cs_linear_depth, { sc.bl_linear_depth });
        add_cs(sc.pso_taau,         sc.cs_taau,         { sc.bl_taau });
        add_cs(sc.pso_rcas,         sc.cs_rcas,         { sc.bl_rcas });
        if (sc.cs_luma_hist && sc.bl_luma_hist) add_cs(sc.pso_luma_hist, sc.cs_luma_hist, { sc.bl_luma_hist });
        if (sc.cs_luma_adapt && sc.bl_luma_adapt) add_cs(sc.pso_luma_adapt, sc.cs_luma_adapt, { sc.bl_luma_adapt });
        if (sc.cs_vbuf_shade && sc.bl_vbuf_shade && sc.bl_bindless && sc.bl_meshlet_geom) {
            add_cs(sc.pso_vbuf_shade, sc.cs_vbuf_shade, { sc.bl_vbuf_shade, sc.bl_bindless, sc.bl_meshlet_geom });
            if (sc.bl_vbuf_classify && sc.bl_vbuf_tiles) {
                add_cs(sc.pso_vbuf_classify, sc.cs_vbuf_classify, { sc.bl_vbuf_classify });
                add_cs(sc.pso_vbuf_shade_terrain, sc.cs_vbuf_shade_terrain, { sc.bl_vbuf_shade, sc.bl_bindless, sc.bl_meshlet_geom, sc.bl_vbuf_tiles });
                add_cs(sc.pso_vbuf_shade_tiled, sc.cs_vbuf_shade_tiled, { sc.bl_vbuf_shade, sc.bl_bindless, sc.bl_meshlet_geom, sc.bl_vbuf_tiles });
            }
        }
        if (sc.cs_mdi_pack_meshlet && sc.bl_mdi_pack) add_cs(sc.pso_mdi_pack_meshlet, sc.cs_mdi_pack_meshlet, { sc.bl_mdi_pack });
        if (sc.cs_vrs_rate && sc.bl_vrs_rate) add_cs(sc.pso_vrs_rate, sc.cs_vrs_rate, { sc.bl_vrs_rate });
        if (sc.cs_interp_instances && sc.bl_interp_instances) add_cs(sc.pso_interp_instances, sc.cs_interp_instances, { sc.bl_interp_instances });
        if (sc.cs_reset_indirect && sc.bl_reset_indirect) add_cs(sc.pso_reset_indirect, sc.cs_reset_indirect, { sc.bl_reset_indirect });

        const auto &sh_fbi = sc.shadow_fbs[0]->getFramebufferInfo();
        {
            nvrhi::GraphicsPipelineDesc gpd;
            gpd.primType = nvrhi::PrimitiveType::TriangleList;
            gpd.bindingLayouts = { sc.bl_shadow };
            gpd.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
            gpd.renderState.rasterState.depthBias = 2;
            gpd.renderState.rasterState.slopeScaledDepthBias = 2.0f;
            gpd.renderState.depthStencilState.depthTestEnable = true;
            gpd.renderState.depthStencilState.depthWriteEnable = true;
            gpd.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::Less;

            gpd.VS = sc.vs_shadow;         gpd.inputLayout = sc.il_rigid;   add_gfx(sc.pso_shadow,         gpd, sh_fbi);
            gpd.VS = sc.vs_shadow_skinned; gpd.inputLayout = sc.il_skinned; add_gfx(sc.pso_shadow_skinned, gpd, sh_fbi);
            gpd.VS = sc.vs_shadow_pbr;     gpd.inputLayout = sc.il_pbr_ext; add_gfx(sc.pso_shadow_pbr,     gpd, sh_fbi);
        }

        const auto &hdr_fbi = sc.hdr_fb->getFramebufferInfo();
        {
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
            add_gfx(sc.pso_sky, sky_d, hdr_fbi);

            // Opaque PBR (rigid, skinned, extended)
            nvrhi::GraphicsPipelineDesc pbr_d;
            pbr_d.primType = nvrhi::PrimitiveType::TriangleList;
            pbr_d.bindingLayouts = { sc.bl_scene, sc.bl_bindless };
            pbr_d.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
            pbr_d.renderState.rasterState.frontCounterClockwise = true;
            pbr_d.renderState.depthStencilState.depthTestEnable = true;
            pbr_d.renderState.depthStencilState.depthWriteEnable = true;
            pbr_d.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::LessOrEqual;

            pbr_d.VS = sc.vs_pbr;         pbr_d.PS = sc.fs_pbr;     pbr_d.inputLayout = sc.il_rigid;   add_gfx(sc.pso_pbr,         pbr_d, hdr_fbi);
            pbr_d.VS = sc.vs_pbr_skinned; pbr_d.PS = sc.fs_pbr;     pbr_d.inputLayout = sc.il_skinned; add_gfx(sc.pso_pbr_skinned, pbr_d, hdr_fbi);
            pbr_d.VS = sc.vs_pbr_ext;     pbr_d.PS = sc.fs_pbr_ext; pbr_d.inputLayout = sc.il_pbr_ext; add_gfx(sc.pso_pbr_ext,     pbr_d, hdr_fbi);

            if (sc.fs_pbr_foliage) {
                pbr_d.PS = sc.fs_pbr_foliage;
                add_gfx(sc.pso_pbr_foliage, pbr_d, hdr_fbi);
            }

            // Hardware SM 6.6 Meshlet Pipelines (AS + MS + PS)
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

                mpd.MS = sc.ms_pbr_meshlet;     mpd.PS = sc.fs_pbr;     add_ml(sc.pso_meshlet_pbr,     mpd, hdr_fbi);
                mpd.MS = sc.ms_pbr_ext_meshlet; mpd.PS = sc.fs_pbr_ext; add_ml(sc.pso_meshlet_pbr_ext, mpd, hdr_fbi);

                if (sc.fs_pbr_foliage) {
                    mpd.PS = sc.fs_pbr_foliage;
                    add_ml(sc.pso_meshlet_pbr_foliage, mpd, hdr_fbi);
                }
                mpd.renderState.depthStencilState.depthWriteEnable = false;
                mpd.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::Equal;
                mpd.MS = sc.ms_pbr_meshlet;     mpd.PS = sc.fs_pbr;     add_ml(sc.pso_meshlet_pbr_earlyz,     mpd, hdr_fbi);
                mpd.MS = sc.ms_pbr_ext_meshlet; mpd.PS = sc.fs_pbr_ext; add_ml(sc.pso_meshlet_pbr_ext_earlyz, mpd, hdr_fbi);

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
                    vpd.MS = sc.ms_vbuf_rigid;   vpd.PS = sc.ps_vbuf_opaque; add_ml(sc.pso_vbuf_rigid,         vpd, vb_fbi);
                    vpd.MS = sc.ms_vbuf_rigid;   vpd.PS = sc.ps_vbuf_alpha;  add_ml(sc.pso_vbuf_rigid_alpha,   vpd, vb_fbi);
                    vpd.MS = sc.ms_vbuf_pbr_ext; vpd.PS = sc.ps_vbuf_opaque; add_ml(sc.pso_vbuf_pbr_ext,       vpd, vb_fbi);
                    vpd.MS = sc.ms_vbuf_pbr_ext; vpd.PS = sc.ps_vbuf_alpha;  add_ml(sc.pso_vbuf_pbr_ext_alpha, vpd, vb_fbi);
                }
            }

            // Additive HDR VFX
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
            add_gfx(sc.pso_vfx, vfx_d, hdr_fbi);

            // World-Space Alpha-Blended & Additive Triangles + Instanced Alpha + Lines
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
            add_gfx(sc.pso_alpha_blend, ab_d, hdr_fbi);

            nvrhi::GraphicsPipelineDesc aa_d = ab_d;
            aa_d.renderState.blendState.targets[0]
                .enableBlend()
                .setSrcBlend(nvrhi::BlendFactor::One)
                .setDestBlend(nvrhi::BlendFactor::One)
                .setBlendOp(nvrhi::BlendOp::Add)
                .setSrcBlendAlpha(nvrhi::BlendFactor::One)
                .setDestBlendAlpha(nvrhi::BlendFactor::One)
                .setBlendOpAlpha(nvrhi::BlendOp::Add);
            add_gfx(sc.pso_alpha_add, aa_d, hdr_fbi);

            nvrhi::GraphicsPipelineDesc aib_d = ab_d;
            aib_d.VS = sc.vs_alpha_inst;
            aib_d.PS = sc.fs_alpha_inst;
            aib_d.inputLayout = sc.il_rigid;
            aib_d.bindingLayouts = { sc.bl_alpha_inst, sc.bl_bindless };
            add_gfx(sc.pso_alpha_inst_blend, aib_d, hdr_fbi);

            nvrhi::GraphicsPipelineDesc aia_d = aa_d;
            aia_d.VS = sc.vs_alpha_inst;
            aia_d.PS = sc.fs_alpha_inst;
            aia_d.inputLayout = sc.il_rigid;
            aia_d.bindingLayouts = { sc.bl_alpha_inst, sc.bl_bindless };
            add_gfx(sc.pso_alpha_inst_add, aia_d, hdr_fbi);

            nvrhi::GraphicsPipelineDesc ln_d = ab_d;
            ln_d.VS = sc.vs_line;
            ln_d.PS = sc.fs_line;
            ln_d.primType = nvrhi::PrimitiveType::LineList;
            add_gfx(sc.pso_lines, ln_d, hdr_fbi);

            if (sc.vs_entity_ao && sc.fs_entity_ao && sc.bl_entity_overlay) {
                nvrhi::GraphicsPipelineDesc ao_d;
                ao_d.VS = sc.vs_entity_ao;
                ao_d.PS = sc.fs_entity_ao;
                ao_d.primType = nvrhi::PrimitiveType::TriangleList;
                ao_d.bindingLayouts = { sc.bl_entity_overlay };
                ao_d.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
                ao_d.renderState.depthStencilState.depthTestEnable = true;
                ao_d.renderState.depthStencilState.depthWriteEnable = false;
                ao_d.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::LessOrEqual;
                ao_d.renderState.blendState.targets[0]
                    .enableBlend()
                    .setSrcBlend(nvrhi::BlendFactor::SrcAlpha)
                    .setDestBlend(nvrhi::BlendFactor::InvSrcAlpha)
                    .setBlendOp(nvrhi::BlendOp::Add)
                    .setSrcBlendAlpha(nvrhi::BlendFactor::Zero)
                    .setDestBlendAlpha(nvrhi::BlendFactor::One)
                    .setBlendOpAlpha(nvrhi::BlendOp::Add);
                ao_d.renderState.blendState.targets[1].disableBlend().setColorWriteMask(static_cast<nvrhi::ColorMask>(0));
                ao_d.renderState.blendState.targets[2].disableBlend().setColorWriteMask(static_cast<nvrhi::ColorMask>(0));
                ao_d.renderState.blendState.targets[3].disableBlend().setColorWriteMask(static_cast<nvrhi::ColorMask>(0));
                add_gfx(sc.pso_entity_ao, ao_d, hdr_fbi);
            }
        }

        const auto &ldr_fbi = sc.ldr_fb->getFramebufferInfo();
        pso_batch.add([&ctx, &sc, ldr_fbi]() { sc.pso_post_ldr       = build_post_pipeline(ctx, ldr_fbi); });
        pso_batch.add([&ctx, &sc, ldr_fbi]() { sc.pso_overlay_ldr    = build_overlay_pipeline(ctx, ldr_fbi); });
        pso_batch.add([&ctx, &sc, ldr_fbi]() { sc.pso_ui_vector_ldr  = build_ui_vector_pipeline(ctx, ldr_fbi); });
        pso_batch.add([&ctx, &sc, ldr_fbi]() { sc.pso_entity_hud_ldr = build_entity_hud_pipeline(ctx, ldr_fbi); });

        pso_batch.run(parallel_pso);
        sc.mesh_shader_ready = (sc.pso_meshlet_pbr != nullptr && sc.pso_meshlet_pbr_ext != nullptr);
    }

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
           sc.pso_vfx && sc.pso_alpha_blend && sc.pso_alpha_add && sc.pso_alpha_inst_blend && sc.pso_alpha_inst_add && sc.pso_lines &&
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
    ++ctx->scene->mesh_meta_epoch;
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

static uint32_t stage_alpha_quads(
    uint64_t handle,
    const TrRhiAlphaQuad *quads,
    size_t blend_count,
    size_t additive_count,
    bool by_ref)
{
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx || !ctx->scene || !ctx->scene->alpha_quads_buf) return 0u;
    auto &sc = *ctx->scene;
    const size_t n_blend = quads ? std::min<size_t>(blend_count, TR_RHI_MAX_ALPHA_QUADS) : 0u;
    const size_t n_add = quads ? std::min<size_t>(additive_count, TR_RHI_MAX_ALPHA_QUADS - n_blend) : 0u;
    const size_t total = n_blend + n_add;
    if (!by_ref && total > 0u) {
        sc.staged_alpha_quads.assign(quads, quads + total);
    } else {
        sc.staged_alpha_quads.clear();
    }
    sc.staged_alpha_quads_ref = (by_ref && total > 0u) ? quads : nullptr;
    sc.staged_alpha_quads_dirty = total > 0u;
    sc.alpha_quad_blend_count = static_cast<uint32_t>(n_blend);
    sc.alpha_quad_add_count = static_cast<uint32_t>(n_add);
    return 1u;
}

uint32_t tr_rhi_set_alpha_quads(
    uint64_t handle,
    const TrRhiAlphaQuad *quads,
    size_t blend_count,
    size_t additive_count)
{
    return stage_alpha_quads(handle, quads, blend_count, additive_count, false);
}

uint32_t tr_rhi_set_alpha_quads_ref(
    uint64_t handle,
    const TrRhiAlphaQuad *quads,
    size_t blend_count,
    size_t additive_count)
{
    return stage_alpha_quads(handle, quads, blend_count, additive_count, true);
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
    sc.cached_merged_valid = false;
    sc.cached_fwd_opaque_valid = false;
    sc.cached_alpha_lists_valid = false;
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
    sc.cached_merged_valid = false;
    sc.cached_fwd_opaque_valid = false;
    sc.cached_alpha_lists_valid = false;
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
    threert_rhi::signal_frame_latency_fence(*ctx);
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

    auto snapshot_free_frame_state = [&]() {
        auto &sc = *ctx->scene;
        sc.cached_params = *params;
        if (frustum_planes && frustum_planes_len >= 24u) {
            std::memcpy(sc.cached_frustum_planes, frustum_planes, 24u * sizeof(float));
            sc.cached_has_frustum = true;
        } else {
            sc.cached_has_frustum = false;
        }
        const size_t n_l = (lights && light_count > 0u) ? std::min<size_t>(light_count, TR_RHI_MAX_LIGHTS) : 0u;
        sc.cached_lights.assign(lights, lights + n_l);
        const size_t n_m = std::min<size_t>({ mesh_offsets_len, mesh_counts_len, static_cast<size_t>(TR_RHI_MAX_MESHES) });
        if (mesh_offsets && mesh_counts && n_m > 0u) {
            sc.cached_mesh_offsets.assign(mesh_offsets, mesh_offsets + n_m);
            sc.cached_mesh_counts.assign(mesh_counts, mesh_counts + n_m);
        } else {
            sc.cached_mesh_offsets.clear();
            sc.cached_mesh_counts.clear();
        }
        const size_t n_st = std::min<size_t>(sc.static_instances_cpu.size(), sc.instance_cap);
        const size_t reg_dyn = (!sc.retained_entities.empty() && sc.phase5_stats.retained_entities_active > 0u)
            ? sc.merged_dyn_instances_scratch.size()
            : std::min<size_t>(instance_count, sc.instance_cap - n_st);
        if (!sc.retained_entities.empty() && sc.phase5_stats.retained_entities_active > 0u) {
            sc.cached_mesh_offsets = sc.merged_dyn_offsets_scratch;
            sc.cached_mesh_counts  = sc.merged_dyn_counts_scratch;
        }
        sc.cached_n_dyn = reg_dyn;
        sc.cached_dyn_uses_poses = (sc.pose_snap_active && sc.pose_snap_count > 0u);
        sc.free_frame_ready = true;
    };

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
        snapshot_free_frame_state();
        if (stats_out) {
            stats_out->compute_render_us = t1 - t0;
            stats_out->readback_us = 0u;
            stats_out->total_us = t1 - t0;
            const size_t pose_n = (ctx->scene->pose_snap_active && ctx->scene->phase14_cfg.gpu_interp_enabled)
                ? ctx->scene->pose_snap_count : 0u;
            stats_out->instance_count = static_cast<uint32_t>(std::min<size_t>(
                ctx->scene->static_instances_cpu.size() + instance_count + ctx->scene->phase5_stats.retained_entities_active + pose_n,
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

    threert_rhi::wait_frame_latency_fence(*ctx);
    const uint64_t t0 = threert_rhi::now_us();
    const uint32_t idx = ctx->swapchain->GetCurrentBackBufferIndex();
    if (idx >= ctx->swapchain_fbs.size()) return 0u;

    uint32_t output_mode = 1u; // RGBA8_UNORM manual sRGB encode
    if (ctx->swapchain_dxgi_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT)     output_mode = 2u; // scRGB linear
    else if (ctx->swapchain_dxgi_fmt == DXGI_FORMAT_R10G10B10A2_UNORM) output_mode = 3u; // HDR10 PQ

    const uint64_t fidx = ctx->scene->frame_index;
    threert_rhi::upscaler_reflex_marker(*ctx, TR_RHI_REFLEX_MARKER_SUBMIT_START, fidx);
    threert_rhi::fg_begin_frame(*ctx);
    nvrhi::ITexture *bb_tex = (idx < ctx->swapchain_textures.size()) ? ctx->swapchain_textures[idx].Get() : nullptr;
    const uint32_t draws = threert_rhi::encode_scene_frame(
        *ctx, params, frustum_planes, frustum_planes_len,
        instances, instance_count, mesh_offsets, mesh_offsets_len,
        mesh_counts, mesh_counts_len, lights, light_count,
        false, true, ctx->swapchain_fbs[idx], ctx->scene->pso_post_surface,
        ctx->surface_w, ctx->surface_h, output_mode, false, 1.0f, bb_tex);
    threert_rhi::upscaler_reflex_marker(*ctx, TR_RHI_REFLEX_MARKER_SUBMIT_END, fidx);
    threert_rhi::fg_xell_marker(*ctx, TR_RHI_REFLEX_MARKER_SUBMIT_END, fidx);
    const uint64_t t_enc = threert_rhi::now_us();

    UINT sync_interval = (ctx->surface_mode == TR_RHI_SURFACE_DCOMP) ? 0u : (ctx->surface_vsync ? 1u : 0u);
    const bool tearing_ok = (ctx->surface_mode == TR_RHI_SURFACE_HWND && sync_interval == 0u &&
                             ctx->caps.tearing_supported && ctx->scene->phase17_cfg.allow_tearing != 0u);
    UINT present_flags = (ctx->surface_mode == TR_RHI_SURFACE_DCOMP)
        ? 0u
        : (tearing_ok ? DXGI_PRESENT_ALLOW_TEARING : 0u);
    threert_rhi::upscaler_reflex_marker(*ctx, TR_RHI_REFLEX_MARKER_PRESENT_START, fidx);
    threert_rhi::fg_xell_marker(*ctx, TR_RHI_REFLEX_MARKER_PRESENT_START, fidx);
    HRESULT hr = S_OK;
    if (ctx->swapchain_occluded && ctx->fg_proxy_kind == TR_RHI_FG_PROXY_RAW) {
        hr = ctx->swapchain->Present(0u, DXGI_PRESENT_TEST);
        if (hr != DXGI_STATUS_OCCLUDED) {
            ctx->swapchain_occluded = false;
            hr = ctx->swapchain->Present(sync_interval, present_flags);
        }
    } else {
        hr = ctx->swapchain->Present(sync_interval, present_flags);
        if (hr == DXGI_ERROR_INVALID_CALL && (present_flags & DXGI_PRESENT_ALLOW_TEARING) != 0u) {
            present_flags &= ~DXGI_PRESENT_ALLOW_TEARING;
            hr = ctx->swapchain->Present(sync_interval, present_flags);
        }
        if (hr == DXGI_STATUS_OCCLUDED && ctx->fg_proxy_kind == TR_RHI_FG_PROXY_RAW) {
            ctx->swapchain_occluded = true;
        }
    }
    if (FAILED(hr) && ctx->fg_proxy_kind != TR_RHI_FG_PROXY_RAW) {
        static uint32_t s_fg_present_logs = 0u;
        if (s_fg_present_logs < 8u) {
            ++s_fg_present_logs;
            std::fprintf(stderr, "[threert_rhi][FG] Present(si=%u flags=0x%X proxy=%u) FAILED hr=0x%08X\n",
                static_cast<unsigned>(sync_interval), static_cast<unsigned>(present_flags),
                static_cast<unsigned>(ctx->fg_proxy_kind), static_cast<unsigned>(hr));
            std::fflush(stderr);
        }
    }
    threert_rhi::upscaler_reflex_marker(*ctx, TR_RHI_REFLEX_MARKER_PRESENT_END, fidx);
    threert_rhi::fg_xell_marker(*ctx, TR_RHI_REFLEX_MARKER_PRESENT_END, fidx);
    const bool presented_ok = SUCCEEDED(hr) && hr != DXGI_ERROR_WAS_STILL_DRAWING;
    threert_rhi::fg_post_present_sync(*ctx, fidx, presented_ok, hr == DXGI_STATUS_OCCLUDED);
    if (hr == DXGI_ERROR_WAS_STILL_DRAWING || hr == DXGI_STATUS_OCCLUDED) {
        // Window occluded or DWM flip queue throttled; skip Commit() so UI thread stays 100% responsive.
    } else if (FAILED(hr)) {
        return 0u;
    } else if (ctx->dcomp_device) {
        ctx->dcomp_device->Commit();
    }
    threert_rhi::signal_frame_latency_fence(*ctx);
    const uint64_t t1 = threert_rhi::now_us();
    ctx->scene->hitch.last_bucket_us[threert_rhi::kHitchPresent] = static_cast<uint32_t>(t1 - t_enc);

    // Phase 14.1: Snapshot last committed scene state so `tr_rhi_render_free_frame` can drive
    // 200-360+ FPS free-running GPU interpolation & RawInput camera updates between JS ticks!
    snapshot_free_frame_state();

    if (stats_out) {
        stats_out->compute_render_us = t_enc - t0;
        stats_out->readback_us = 0u; // Zero CPU readback!
        stats_out->total_us = t1 - t0;
        const size_t pose_n = (ctx->scene->pose_snap_active && ctx->scene->phase14_cfg.gpu_interp_enabled)
            ? ctx->scene->pose_snap_count : 0u;
        stats_out->instance_count = static_cast<uint32_t>(std::min<size_t>(
            ctx->scene->static_instances_cpu.size() + instance_count + ctx->scene->phase5_stats.retained_entities_active + pose_n,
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
    threert_rhi::signal_frame_latency_fence(*ctx);
    if (!ctx->device->waitForIdle()) return 0u;

    const uint64_t t0 = threert_rhi::now_us();
    for (uint32_t f = 0u; f < frames; ++f) {
        draws = threert_rhi::encode_scene_frame(
            *ctx, params, frustum_planes, frustum_planes_len,
            instances, instance_count, mesh_offsets, mesh_offsets_len,
            mesh_counts, mesh_counts_len, lights, light_count,
            false, false, nullptr, nullptr, ctx->width, ctx->height, 0u);
        threert_rhi::signal_frame_latency_fence(*ctx);
    }
    if (!ctx->device->waitForIdle()) return 0u;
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
        rw = std::clamp((static_cast<uint32_t>(std::round(static_cast<float>(rw) * s)) + 1u) & ~1u, std::min(320u, next.display_width), next.display_width);
        rh = std::clamp((static_cast<uint32_t>(std::round(static_cast<float>(rh) * s)) + 1u) & ~1u, std::min(180u, next.display_height), next.display_height);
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
    ctx->scene->cached_upscale_cb_valid = false;
    ctx->scene->cached_lp_valid = false;
    ctx->scene->cached_cull_cb_valid = false;
    threert_rhi::upscaler_invalidate_caches(*ctx);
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
    if (threert_rhi::fg_xell_sleep(*ctx)) return 1u;
    return threert_rhi::upscaler_reflex_sleep(*ctx) ? 1u : 0u;
}

uint32_t tr_rhi_reflex_set_fps_cap(uint64_t handle, uint32_t fps_cap) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    const bool x_ok = threert_rhi::fg_xell_set_fps_cap(*ctx, fps_cap);
    const bool r_ok = threert_rhi::upscaler_reflex_set_fps_cap(*ctx, fps_cap);
    return (x_ok || r_ok) ? 1u : 0u;
}

uint32_t tr_rhi_reflex_marker(uint64_t handle, uint32_t marker_kind) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    threert_rhi::upscaler_reflex_marker(*ctx, marker_kind, ctx->scene->frame_index);
    threert_rhi::fg_xell_marker(*ctx, marker_kind, ctx->scene->frame_index);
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
    if (next.frame_gen_mode > TR_RHI_FG_XESS_FG) next.frame_gen_mode = TR_RHI_FG_OFF;
    if (next.max_smoke_domains == 0u || next.max_smoke_domains > TR_RHI_MAX_SMOKE_DOMAINS) {
        next.max_smoke_domains = TR_RHI_MAX_SMOKE_DOMAINS;
    }
    if (next.asset_override_max_scope > 2u) next.asset_override_max_scope = 2u;
    const bool fg_changed = (next.frame_gen_mode != sc.nextgen_cfg.frame_gen_mode);
    const bool rr_changed = (next.ray_reconstruction_mode != sc.nextgen_cfg.ray_reconstruction_mode);
    const bool scope_changed = (next.asset_override_max_scope != sc.nextgen_cfg.asset_override_max_scope);
    sc.nextgen_cfg = next;
    if (fg_changed) {
        sc.phase17_cfg.fg_mode = next.frame_gen_mode;
    }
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
    sc.phase5_stats.meshlet_cache_writes = sc.meshlet_cache_writes->load(std::memory_order_relaxed);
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
    if (next.vsm_static_split != sc.phase11_cfg.vsm_static_split) {
        sc.cached_lp_valid = false;
    }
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

// ============================================================================
// Phase 14: Free-Running Async Presentation, GPU Pose Interpolation,
//           GPU TLAS Build/Refit & GPU Bolt Point Lights C-ABI
// ============================================================================

uint32_t tr_rhi_configure_phase14(uint64_t handle, const TrRhiPhase14Config *cfg) {
    if (!handle || !cfg) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    TrRhiPhase14Config next = *cfg;
    next.free_run_enabled        = next.free_run_enabled        ? 1u : 0u;
    next.gpu_interp_enabled      = next.gpu_interp_enabled      ? 1u : 0u;
    next.gpu_tlas_enabled        = next.gpu_tlas_enabled        ? 1u : 0u;
    next.gpu_bolt_lights_enabled = next.gpu_bolt_lights_enabled ? 1u : 0u;
    next.direct_bridge_enabled   = next.direct_bridge_enabled   ? 1u : 0u;
    if (next.max_bolt_lights == 0u) next.max_bolt_lights = TR_RHI_MAX_GPU_BOLT_LIGHTS;
    next.max_bolt_lights = std::clamp<uint32_t>(next.max_bolt_lights, 16u, TR_RHI_MAX_LIGHTS);
    if (next.tlas_refit_interval == 0u) next.tlas_refit_interval = 32u;
    next.tlas_refit_interval = std::clamp<uint32_t>(next.tlas_refit_interval, 1u, 256u);
    sc.phase14_cfg = next;
    if (next.free_run_enabled == 0u) {
        sc.phase14_stats.free_run_active = 0u;
    }
    return 1u;
}

uint32_t tr_rhi_phase14_stats(uint64_t handle, TrRhiPhase14Stats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) {
        *stats_out = {};
        return 0u;
    }
    *stats_out = ctx->scene->phase14_stats;
    return 1u;
}

uint32_t tr_rhi_set_sim_pose_snapshots(
    uint64_t handle,
    const TrRhiPoseSample *prev_poses,
    const TrRhiPoseSample *curr_poses,
    size_t count,
    const uint32_t *mesh_offsets,
    const uint32_t *mesh_counts,
    size_t bucket_count,
    float sim_dt_sec)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    if (!curr_poses || count == 0u || !mesh_offsets || !mesh_counts || bucket_count == 0u) {
        sc.pose_snap_active = false;
        sc.pose_snap_dirty = false;
        sc.pose_snap_count = 0u;
        sc.pose_mesh_offsets.clear();
        sc.pose_mesh_counts.clear();
        sc.phase14_stats.direct_bridge_active = 0u;
        sc.phase14_stats.direct_bridge_instances = 0u;
        return 1u;
    }
    const size_t n = std::min<size_t>(count, TR_RHI_MAX_POSE_INSTANCES);
    const size_t bm = std::min<size_t>(bucket_count, static_cast<size_t>(TR_RHI_MAX_MESHES));
    sc.pose_curr_cpu.assign(curr_poses, curr_poses + n);
    if (prev_poses) {
        sc.pose_prev_cpu.assign(prev_poses, prev_poses + n);
    } else {
        sc.pose_prev_cpu.assign(curr_poses, curr_poses + n);
    }
    sc.pose_mesh_offsets.assign(mesh_offsets, mesh_offsets + bm);
    sc.pose_mesh_counts.assign(mesh_counts, mesh_counts + bm);
    sc.pose_snap_count = n;
    sc.pose_snap_sim_dt = (sim_dt_sec > 0.002f && sim_dt_sec < 0.5f) ? sim_dt_sec : 0.033333f;
    sc.pose_snap_active = true;
    sc.pose_snap_dirty = true;
    sc.pose_snap_prev_alpha = 0.0f;
    sc.cached_merged_valid = false;
    sc.cached_fwd_opaque_valid = false;
    sc.cached_alpha_lists_valid = false;
    sc.phase14_stats.direct_bridge_active = 1u;
    sc.phase14_stats.direct_bridge_instances = static_cast<uint32_t>(n);
    return 1u;
}

uint32_t tr_rhi_clear_sim_pose_snapshots(uint64_t handle) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    sc.pose_snap_active = false;
    sc.pose_snap_dirty = false;
    sc.pose_snap_count = 0u;
    sc.pose_prev_cpu.clear();
    sc.pose_curr_cpu.clear();
    sc.pose_mesh_offsets.clear();
    sc.pose_mesh_counts.clear();
    sc.cached_merged_valid = false;
    sc.cached_fwd_opaque_valid = false;
    sc.cached_alpha_lists_valid = false;
    sc.phase14_stats.gpu_interp_active = 0u;
    sc.phase14_stats.gpu_interp_instances = 0u;
    sc.phase14_stats.direct_bridge_active = 0u;
    sc.phase14_stats.direct_bridge_instances = 0u;
    return 1u;
}

uint32_t tr_rhi_render_free_frame(
    uint64_t handle,
    float alpha,
    float time_sec,
    const TrRhiCameraOverride *cam_override,
    TrRhiFrameStats *stats_out)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->free_frame_ready || ctx->swapchain_fbs.empty() || !ctx->scene->pso_post_surface) {
        return 0u;
    }
    auto &sc = *ctx->scene;
    if (sc.phase14_cfg.free_run_enabled == 0u) return 0u;

    TrRhiSceneParams p = sc.cached_params;
    if (time_sec > 0.0f) {
        p.time_sec = time_sec;
    }
    const float *frustum_ptr = sc.cached_has_frustum ? sc.cached_frustum_planes : nullptr;
    size_t frustum_len = sc.cached_has_frustum ? 24u : 0u;
    if (cam_override && cam_override->active != 0u) {
        std::memcpy(p.view_proj, cam_override->view_proj, 16u * sizeof(float));
        std::memcpy(p.inv_view_proj, cam_override->inv_view_proj, 16u * sizeof(float));
        p.cam_pos[0] = cam_override->cam_pos[0];
        p.cam_pos[1] = cam_override->cam_pos[1];
        p.cam_pos[2] = cam_override->cam_pos[2];
        if (cam_override->cam_pos[3] > 0.0f) {
            p.cam_pos[3] = cam_override->cam_pos[3];
        }
        frustum_ptr = cam_override->frustum_planes;
        frustum_len = 24u;
    }

    const float clamped_alpha = std::clamp(alpha, 0.0f, 1.0f);
    if (ctx->caps.backend_id == TR_RHI_BACKEND_VULKAN) {
        const uint64_t t0 = threert_rhi::now_us();
        uint32_t idx = 0u;
        if (!threert_rhi::vulkan_acquire_backbuffer(*ctx, idx)) return 0u;
        uint32_t output_mode = (ctx->swapchain_nvrhi_fmt == nvrhi::Format::SRGBA8_UNORM ||
                                ctx->swapchain_nvrhi_fmt == nvrhi::Format::SBGRA8_UNORM) ? 0u : 1u;
        const uint32_t draws = threert_rhi::encode_scene_frame(
            *ctx, &p, frustum_ptr, frustum_len,
            nullptr, sc.cached_n_dyn,
            sc.cached_mesh_offsets.empty() ? nullptr : sc.cached_mesh_offsets.data(), sc.cached_mesh_offsets.size(),
            sc.cached_mesh_counts.empty() ? nullptr : sc.cached_mesh_counts.data(), sc.cached_mesh_counts.size(),
            sc.cached_lights.empty() ? nullptr : sc.cached_lights.data(), sc.cached_lights.size(),
            false, false, ctx->swapchain_fbs[idx], sc.pso_post_surface,
            ctx->surface_w, ctx->surface_h, output_mode, true, clamped_alpha);
        if (!threert_rhi::vulkan_present_backbuffer(*ctx, idx)) return 0u;
        const uint64_t t1 = threert_rhi::now_us();
        sc.phase14_stats.free_run_active = 1u;
        ++sc.phase14_stats.free_run_frames;
        if (stats_out) {
            const size_t pose_n = (sc.pose_snap_active && sc.phase14_cfg.gpu_interp_enabled) ? sc.pose_snap_count : 0u;
            stats_out->compute_render_us = t1 - t0;
            stats_out->readback_us = 0u;
            stats_out->total_us = t1 - t0;
            stats_out->instance_count = static_cast<uint32_t>(std::min<size_t>(
                sc.static_instances_cpu.size() + sc.cached_n_dyn + pose_n, sc.instance_cap));
            stats_out->draw_calls = draws;
            stats_out->backend_id = ctx->caps.backend_id;
            stats_out->status = 0u;
        }
        return 1u;
    }

    if (!ctx->swapchain) return 0u;

    threert_rhi::wait_frame_latency_fence(*ctx);
    const uint64_t t0 = threert_rhi::now_us();
    const uint32_t idx = ctx->swapchain->GetCurrentBackBufferIndex();
    if (idx >= ctx->swapchain_fbs.size()) return 0u;

    uint32_t output_mode = 1u;
    if (ctx->swapchain_dxgi_fmt == DXGI_FORMAT_R16G16B16A16_FLOAT)     output_mode = 2u;
    else if (ctx->swapchain_dxgi_fmt == DXGI_FORMAT_R10G10B10A2_UNORM) output_mode = 3u;

    const uint64_t fidx = sc.frame_index;
    threert_rhi::upscaler_reflex_marker(*ctx, TR_RHI_REFLEX_MARKER_SUBMIT_START, fidx);
    threert_rhi::fg_begin_frame(*ctx);
    nvrhi::ITexture *bb_tex = (idx < ctx->swapchain_textures.size()) ? ctx->swapchain_textures[idx].Get() : nullptr;
    const uint32_t draws = threert_rhi::encode_scene_frame(
        *ctx, &p, frustum_ptr, frustum_len,
        nullptr, sc.cached_n_dyn,
        sc.cached_mesh_offsets.empty() ? nullptr : sc.cached_mesh_offsets.data(), sc.cached_mesh_offsets.size(),
        sc.cached_mesh_counts.empty() ? nullptr : sc.cached_mesh_counts.data(), sc.cached_mesh_counts.size(),
        sc.cached_lights.empty() ? nullptr : sc.cached_lights.data(), sc.cached_lights.size(),
        false, false, ctx->swapchain_fbs[idx], sc.pso_post_surface,
        ctx->surface_w, ctx->surface_h, output_mode, true, clamped_alpha, bb_tex);
    threert_rhi::upscaler_reflex_marker(*ctx, TR_RHI_REFLEX_MARKER_SUBMIT_END, fidx);
    threert_rhi::fg_xell_marker(*ctx, TR_RHI_REFLEX_MARKER_SUBMIT_END, fidx);
    const uint64_t t_enc = threert_rhi::now_us();

    UINT sync_interval = (ctx->surface_mode == TR_RHI_SURFACE_DCOMP) ? 0u : (ctx->surface_vsync ? 1u : 0u);
    const bool tearing_ok = (ctx->surface_mode == TR_RHI_SURFACE_HWND && sync_interval == 0u &&
                             ctx->caps.tearing_supported && sc.phase17_cfg.allow_tearing != 0u);
    UINT present_flags = (ctx->surface_mode == TR_RHI_SURFACE_DCOMP)
        ? 0u
        : (tearing_ok ? DXGI_PRESENT_ALLOW_TEARING : 0u);
    threert_rhi::upscaler_reflex_marker(*ctx, TR_RHI_REFLEX_MARKER_PRESENT_START, fidx);
    threert_rhi::fg_xell_marker(*ctx, TR_RHI_REFLEX_MARKER_PRESENT_START, fidx);
    HRESULT hr = S_OK;
    if (ctx->swapchain_occluded && ctx->fg_proxy_kind == TR_RHI_FG_PROXY_RAW) {
        hr = ctx->swapchain->Present(0u, DXGI_PRESENT_TEST);
        if (hr != DXGI_STATUS_OCCLUDED) {
            ctx->swapchain_occluded = false;
            hr = ctx->swapchain->Present(sync_interval, present_flags);
        }
    } else {
        hr = ctx->swapchain->Present(sync_interval, present_flags);
        if (hr == DXGI_ERROR_INVALID_CALL && (present_flags & DXGI_PRESENT_ALLOW_TEARING) != 0u) {
            present_flags &= ~DXGI_PRESENT_ALLOW_TEARING;
            hr = ctx->swapchain->Present(sync_interval, present_flags);
        }
        if (hr == DXGI_STATUS_OCCLUDED && ctx->fg_proxy_kind == TR_RHI_FG_PROXY_RAW) {
            ctx->swapchain_occluded = true;
        }
    }
    if (FAILED(hr) && ctx->fg_proxy_kind != TR_RHI_FG_PROXY_RAW) {
        static uint32_t s_fg_present_logs = 0u;
        if (s_fg_present_logs < 8u) {
            ++s_fg_present_logs;
            std::fprintf(stderr, "[threert_rhi][FG] Present(si=%u flags=0x%X proxy=%u) FAILED hr=0x%08X\n",
                static_cast<unsigned>(sync_interval), static_cast<unsigned>(present_flags),
                static_cast<unsigned>(ctx->fg_proxy_kind), static_cast<unsigned>(hr));
            std::fflush(stderr);
        }
    }
    threert_rhi::upscaler_reflex_marker(*ctx, TR_RHI_REFLEX_MARKER_PRESENT_END, fidx);
    threert_rhi::fg_xell_marker(*ctx, TR_RHI_REFLEX_MARKER_PRESENT_END, fidx);
    const bool presented_ok = SUCCEEDED(hr) && hr != DXGI_ERROR_WAS_STILL_DRAWING;
    threert_rhi::fg_post_present_sync(*ctx, fidx, presented_ok, hr == DXGI_STATUS_OCCLUDED);
    if (hr == DXGI_ERROR_WAS_STILL_DRAWING || hr == DXGI_STATUS_OCCLUDED) {
    } else if (FAILED(hr)) {
        return 0u;
    } else if (ctx->dcomp_device) {
        ctx->dcomp_device->Commit();
    }
    threert_rhi::signal_frame_latency_fence(*ctx);
    const uint64_t t1 = threert_rhi::now_us();
    ctx->scene->hitch.last_bucket_us[threert_rhi::kHitchPresent] = static_cast<uint32_t>(t1 - t_enc);

    sc.phase14_stats.free_run_active = 1u;
    ++sc.phase14_stats.free_run_frames;
    if (stats_out) {
        const size_t pose_n = (sc.pose_snap_active && sc.phase14_cfg.gpu_interp_enabled) ? sc.pose_snap_count : 0u;
        stats_out->compute_render_us = t_enc - t0;
        stats_out->readback_us = 0u;
        stats_out->total_us = t1 - t0;
        stats_out->instance_count = static_cast<uint32_t>(std::min<size_t>(
            sc.static_instances_cpu.size() + sc.cached_n_dyn + pose_n, sc.instance_cap));
        stats_out->draw_calls = draws;
        stats_out->backend_id = ctx->caps.backend_id;
        stats_out->status = 0u;
    }
    return 1u;
}

// ============================================================================
// Phase 15: Host-Owned Analytic Vector Overlay & Scale Telemetry C-ABI
// ============================================================================

uint32_t tr_rhi_set_host_ui_primitives(uint64_t handle, const TrRhiUiPrim *prims, uint32_t count) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    if (!prims || count == 0u) {
        sc.host_ui_prim_count = 0u;
        sc.staged_host_ui_prims.clear();
        sc.staged_host_ui_prims_dirty = false;
        sc.phase15_stats.host_ui_active = 0u;
        sc.phase15_stats.host_ui_prims_count = 0u;
        sc.phase15_stats.host_ui_draw_calls = 0u;
        return 1u;
    }
    const uint32_t n = std::min<uint32_t>(count, TR_RHI_MAX_HOST_UI_PRIMS);
    sc.staged_host_ui_prims.assign(prims, prims + n);
    sc.host_ui_prim_count = n;
    sc.staged_host_ui_prims_dirty = true;
    return 1u;
}

uint32_t tr_rhi_mark_direct_feed_frame(uint64_t handle, uint32_t pose_count, uint32_t vfx_count) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    ++sc.phase15_stats.direct_feed_frames;
    sc.phase15_stats.direct_feed_poses = pose_count;
    sc.phase15_stats.direct_feed_vfx   = vfx_count;
    return 1u;
}

uint32_t tr_rhi_phase15_stats(uint64_t handle, TrRhiPhase15Stats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) {
        *stats_out = {};
        return 0u;
    }
    auto &sc = *ctx->scene;
    sc.phase15_stats.instance_cap       = sc.instance_cap;
    sc.phase15_stats.max_pose_instances = TR_RHI_MAX_POSE_INSTANCES;
    sc.phase15_stats.max_vfx            = TR_RHI_MAX_VFX;
    sc.phase15_stats.max_ui_prims       = TR_RHI_MAX_UI_PRIMS;
    sc.phase15_stats.max_host_ui_prims  = TR_RHI_MAX_HOST_UI_PRIMS;
    *stats_out = sc.phase15_stats;
    return 1u;
}

// ============================================================================
// Phase 16: Anti-Hitch DX12 Core & Persistent GPU Entity State SSBO C-ABI
// ============================================================================

uint32_t tr_rhi_configure_phase16(uint64_t handle, const TrRhiPhase16Config *cfg) {
    if (!handle || !cfg) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;

    TrRhiPhase16Config next = *cfg;
    next.placed_tex_pool_enabled = next.placed_tex_pool_enabled ? 1u : 0u;
    if (next.deferred_release_budget_us == 0u) next.deferred_release_budget_us = 1000u;
    next.deferred_release_budget_us = std::clamp<uint32_t>(next.deferred_release_budget_us, 100u, 10000u);
    next.hitch_profiler_enabled = next.hitch_profiler_enabled ? 1u : 0u;
    next.hitch_log_stderr       = next.hitch_log_stderr ? 1u : 0u;
    if (!(next.hitch_threshold_ms > 1.0f)) next.hitch_threshold_ms = 16.0f;
    next.hitch_threshold_ms     = std::clamp(next.hitch_threshold_ms, 2.0f, 500.0f);
    next.entity_hud_enabled     = next.entity_hud_enabled ? 1u : 0u;
    next.ground_ao_enabled      = next.ground_ao_enabled ? 1u : 0u;
    next.ground_ao_strength     = std::clamp(next.ground_ao_strength, 0.0f, 1.5f);
    next.icon_cutoff_px         = std::clamp(next.icon_cutoff_px, 0.0f, 64.0f);
    if (!(next.icon_cutoff_max_radius > 0.5f)) next.icon_cutoff_max_radius = 18.0f;
    next.icon_cutoff_max_radius = std::clamp(next.icon_cutoff_max_radius, 1.0f, 250.0f);

    sc.phase16_cfg = next;
#ifdef _WIN32
    sc.placed_tex_pool.set_enabled(next.placed_tex_pool_enabled != 0u);
#endif
    sc.hitch.enabled      = (next.hitch_profiler_enabled != 0u);
    sc.hitch.log_stderr   = (next.hitch_log_stderr != 0u);
    sc.hitch.threshold_ms = next.hitch_threshold_ms;
    sc.cached_cull_cb_valid = false;
    return 1u;
}

uint32_t tr_rhi_phase16_stats(uint64_t handle, TrRhiPhase16Stats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) {
        *stats_out = {};
        return 0u;
    }
    auto &sc = *ctx->scene;
    auto &st = sc.phase16_stats;
#ifdef _WIN32
    const auto ps = sc.placed_tex_pool.stats();
    st.placed_tex_pool_active  = sc.placed_tex_pool.is_enabled() ? 1u : 0u;
    st.placed_tex_heaps        = ps.heap_count;
    st.placed_tex_live_allocs  = ps.live_allocs;
    st.placed_tex_total_allocs = ps.total_allocs;
    st.placed_tex_total_frees  = ps.total_frees;
    st.placed_tex_fallbacks    = ps.committed_fallbacks;
    st.placed_tex_used_mb      = static_cast<uint32_t>((ps.used_bytes + (512ull * 1024ull)) / (1024ull * 1024ull));
    st.placed_tex_cap_mb       = static_cast<uint32_t>(ps.capacity_bytes / (1024ull * 1024ull));
#else
    st.placed_tex_pool_active  = 0u;
    st.placed_tex_heaps        = 0u;
    st.placed_tex_live_allocs  = 0u;
    st.placed_tex_total_allocs = 0u;
    st.placed_tex_total_frees  = 0u;
    st.placed_tex_fallbacks    = 0u;
    st.placed_tex_used_mb      = 0u;
    st.placed_tex_cap_mb       = 0u;
#endif
    st.deferred_pending           = static_cast<uint32_t>(sc.deferred_release.pending_count());
    st.deferred_total_queued      = static_cast<uint32_t>(sc.deferred_release.total_queued);
    st.deferred_total_freed       = static_cast<uint32_t>(sc.deferred_release.total_freed);
    st.deferred_budget_deferrals  = sc.deferred_release.budget_deferrals;
    st.wait_for_idle_avoided      = sc.deferred_release.wait_for_idle_avoided;

    st.hitch_profiler_active        = sc.hitch.enabled ? 1u : 0u;
    st.hitch_frames_over_16ms       = sc.hitch.frames_over_16ms;
    st.hitch_frames_over_25ms       = sc.hitch.frames_over_25ms;
    st.hitch_worst_frame_us         = sc.hitch.worst_frame_us;
    st.hitch_worst_bucket           = sc.hitch.worst_bucket;
    st.hitch_last_frame_us          = sc.hitch.last_frame_us;
    st.hitch_last_submit_us         = sc.hitch.last_bucket_us[threert_rhi::kHitchSubmit];
    st.hitch_last_present_us        = sc.hitch.last_bucket_us[threert_rhi::kHitchPresent];
    st.hitch_last_deferred_free_us  = sc.hitch.last_bucket_us[threert_rhi::kHitchDeferredFree];

    st.entity_hud_active_count = sc.entity_hud_active_count;
    st.entity_hud_high_water   = sc.entity_hud_high_water;
    *stats_out = st;
    return 1u;
}

uint32_t tr_rhi_upsert_entity_hud_batch(uint64_t handle, const TrRhiEntityHudState *items, uint32_t count) {
    if (!handle || !items || count == 0u) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    if (sc.entity_hud_cpu.size() < TR_RHI_MAX_ENTITY_HUD) {
        sc.entity_hud_cpu.resize(TR_RHI_MAX_ENTITY_HUD);
        sc.entity_hud_ul.resize(TR_RHI_MAX_ENTITY_HUD, 1u);
    }

    uint32_t updated = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const TrRhiEntityHudState &in = items[i];
        if (in.entity_id == 0u) continue;
        uint32_t slot = 0xFFFFFFFFu;
        auto it = sc.entity_hud_id_to_slot.find(in.entity_id);
        if (it != sc.entity_hud_id_to_slot.end()) {
            slot = it->second;
        } else {
            if (!sc.entity_hud_free_slots.empty()) {
                slot = sc.entity_hud_free_slots.back();
                sc.entity_hud_free_slots.pop_back();
                if (slot + 1u > sc.entity_hud_high_water) {
                    sc.entity_hud_high_water = slot + 1u;
                }
            } else if (sc.entity_hud_high_water < TR_RHI_MAX_ENTITY_HUD) {
                slot = sc.entity_hud_high_water++;
            } else {
                continue;
            }
            sc.entity_hud_id_to_slot[in.entity_id] = slot;
        }
        const auto &prev = sc.entity_hud_cpu[slot];
        const bool was_active = (prev.flags & TR_RHI_ENTITY_HUD_ACTIVE) != 0u;
        const bool was_ao     = was_active && ((prev.flags & TR_RHI_ENTITY_HUD_SHOW_GROUND_AO) != 0u);
        TrRhiEntityHudState next = in;
        next.flags |= TR_RHI_ENTITY_HUD_ACTIVE;
        const bool now_ao = (next.flags & TR_RHI_ENTITY_HUD_SHOW_GROUND_AO) != 0u;

        if (!was_active) ++sc.entity_hud_active_count;
        if (!was_ao && now_ao) ++sc.entity_hud_ao_count;
        else if (was_ao && !now_ao && sc.entity_hud_ao_count > 0u) --sc.entity_hud_ao_count;

        if (!was_active || std::memcmp(&prev, &next, sizeof(TrRhiEntityHudState)) != 0) {
            sc.entity_hud_cpu[slot] = next;
            sc.entity_hud_ul.mark_dirty(slot);
            ++updated;
        }
    }
    return updated;
}

uint32_t tr_rhi_remove_entity_hud_batch(uint64_t handle, const uint32_t *entity_ids, uint32_t count) {
    if (!handle || !entity_ids || count == 0u) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;

    uint32_t removed = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        auto it = sc.entity_hud_id_to_slot.find(entity_ids[i]);
        if (it == sc.entity_hud_id_to_slot.end()) continue;
        const uint32_t slot = it->second;
        sc.entity_hud_id_to_slot.erase(it);
        if (slot < sc.entity_hud_cpu.size()) {
            const uint32_t prev_flags = sc.entity_hud_cpu[slot].flags;
            if ((prev_flags & TR_RHI_ENTITY_HUD_ACTIVE) != 0u && sc.entity_hud_active_count > 0u) {
                --sc.entity_hud_active_count;
            }
            if ((prev_flags & TR_RHI_ENTITY_HUD_ACTIVE) != 0u &&
                (prev_flags & TR_RHI_ENTITY_HUD_SHOW_GROUND_AO) != 0u &&
                sc.entity_hud_ao_count > 0u) {
                --sc.entity_hud_ao_count;
            }
            sc.entity_hud_cpu[slot] = {};
            sc.entity_hud_ul.mark_dirty(slot);
            sc.entity_hud_free_slots.push_back(slot);
            ++removed;
        }
    }
    // Trim trailing inactive slots from high_water to keep GPU instanced draw tight
    while (sc.entity_hud_high_water > 0u &&
           (sc.entity_hud_cpu[sc.entity_hud_high_water - 1u].flags & TR_RHI_ENTITY_HUD_ACTIVE) == 0u) {
        --sc.entity_hud_high_water;
    }
    if (sc.entity_hud_high_water == 0u) {
        sc.entity_hud_free_slots.clear();
    }
    return removed;
}

uint32_t tr_rhi_clear_entity_hud(uint64_t handle) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    if (sc.entity_hud_high_water > 0u) {
        const size_t n = std::min<size_t>(sc.entity_hud_high_water, sc.entity_hud_cpu.size());
        std::memset(sc.entity_hud_cpu.data(), 0, n * sizeof(TrRhiEntityHudState));
    }
    sc.entity_hud_id_to_slot.clear();
    sc.entity_hud_free_slots.clear();
    sc.entity_hud_ul.clear();
    sc.entity_hud_high_water = 0u;
    sc.entity_hud_active_count = 0u;
    sc.entity_hud_ao_count = 0u;
    sc.phase16_stats.entity_hud_active = 0u;
    sc.phase16_stats.entity_hud_active_count = 0u;
    sc.phase16_stats.entity_hud_high_water = 0u;
    sc.phase16_stats.entity_hud_draw_calls = 0u;
    sc.phase16_stats.ground_ao_draw_calls = 0u;
    return 1u;
}

uint32_t tr_rhi_set_entity_hud_safe_rects(
    uint64_t handle,
    float top_left_x,
    float top_left_y,
    float bot_right_x,
    float bot_right_y,
    float cur_time_sec)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    sc.entity_hud_safe_tl_x    = top_left_x;
    sc.entity_hud_safe_tl_y    = top_left_y;
    sc.entity_hud_safe_br_x    = bot_right_x;
    sc.entity_hud_safe_br_y    = bot_right_y;
    sc.entity_hud_cur_time_sec = cur_time_sec;
    return 1u;
}

// ============================================================================
// Phase 17: Real Native Frame Generation & HUD-Less / UI Split C-ABI
// ============================================================================

uint32_t tr_rhi_configure_phase17(uint64_t handle, const TrRhiPhase17Config *cfg) {
    if (!handle || !cfg) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;

    TrRhiPhase17Config next = *cfg;
    if (next.fg_mode > TR_RHI_FG_XESS_FG) next.fg_mode = TR_RHI_FG_OFF;
    if (next.fg_multiplier != 0u) {
        next.fg_multiplier = std::clamp<uint32_t>(next.fg_multiplier, 2u, 4u);
    }
    next.hudless_ui_split    = next.hudless_ui_split ? 1u : 0u;
    next.allow_async_fg      = next.allow_async_fg ? 1u : 0u;
    next.auto_hwnd_swapchain = next.auto_hwnd_swapchain ? 1u : 0u;
    next.allow_tearing       = next.allow_tearing ? 1u : 0u;

    const bool mode_changed = (next.fg_mode != sc.phase17_cfg.fg_mode);
    const bool mult_changed = (next.fg_multiplier != sc.phase17_cfg.fg_multiplier);
    sc.phase17_cfg = next;
    sc.nextgen_cfg.frame_gen_mode = next.fg_mode;

    if (mode_changed || mult_changed) {
        const uint32_t active_up = threert_rhi::select_active_upscaler(*ctx, sc.temporal_cfg.upscaler_mode);
        threert_rhi::configure_upscaler_backend(
            *ctx, active_up, sc.temporal_cfg.quality_mode,
            sc.render_w, sc.render_h, sc.display_w, sc.display_h);
    }

    // If currently on an HWND swapchain and the desired FG proxy backend changed, seamlessly rebuild the HWND swapchain proxy.
    if (ctx->surface_mode == TR_RHI_SURFACE_HWND && ctx->attached_hwnd_u64 != 0ull &&
        ctx->surface_w > 0u && ctx->surface_h > 0u) {
        const uint32_t want_fg = threert_rhi::fg_resolve_desired_backend(*ctx);
        if (want_fg != ctx->fg_proxy_kind) {
            tr_rhi_set_surface_mode(handle, TR_RHI_SURFACE_HWND, ctx->surface_vsync);
        }
    }

    threert_rhi::upscaler_sync_nextgen_stats(*ctx);
    threert_rhi::fg_sync_phase17_stats(*ctx);
    return 1u;
}

uint32_t tr_rhi_phase17_stats(uint64_t handle, TrRhiPhase17Stats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) {
        *stats_out = {};
        return 0u;
    }
    threert_rhi::fg_sync_phase17_stats(*ctx);
    *stats_out = ctx->scene->phase17_stats;
    return 1u;
}

uint32_t tr_rhi_copy_fg_surface_rgba8(
    uint64_t handle,
    uint32_t which_surface,
    uint8_t *rgba_out,
    size_t rgba_len)
{
    if (!handle || !rgba_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->device) return 0u;
    auto &sc = *ctx->scene;
    nvrhi::ITexture *src_tex = (which_surface == 1u) ? sc.fg_ui_tex.Get() : sc.fg_hudless_tex.Get();
    if (!src_tex || sc.fg_tex_w == 0u || sc.fg_tex_h == 0u) return 0u;

    const uint32_t w = sc.fg_tex_w;
    const uint32_t h = sc.fg_tex_h;
    const size_t need = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
    if (rgba_len < need) return 0u;

    nvrhi::TextureDesc sd;
    sd.width = w;
    sd.height = h;
    sd.format = sc.fg_tex_fmt;
    sd.debugName = "Phase17_FgReadbackStaging";
    nvrhi::StagingTextureHandle staging = ctx->device->createStagingTexture(sd, nvrhi::CpuAccessMode::Read);
    if (!staging) return 0u;

    threert_rhi::flush_upload_batch(*ctx);
    ctx->device->waitForIdle();
    auto *cmd = sc.upload_cmd.Get();
    cmd->open();
    nvrhi::TextureSlice sl;
    sl.width = w;
    sl.height = h;
    cmd->copyTexture(staging, sl, src_tex, sl);
    cmd->close();
    ctx->device->executeCommandList(cmd);
    ctx->device->waitForIdle();

    size_t row_pitch = 0u;
    void *mapped = ctx->device->mapStagingTexture(staging, sl, nvrhi::CpuAccessMode::Read, &row_pitch);
    if (!mapped) return 0u;

    const auto *src_bytes = static_cast<const uint8_t *>(mapped);
    if (sc.fg_tex_fmt == nvrhi::Format::RGBA8_UNORM || sc.fg_tex_fmt == nvrhi::Format::SRGBA8_UNORM) {
        const size_t dst_row = static_cast<size_t>(w) * 4u;
        for (uint32_t y = 0u; y < h; ++y) {
            std::memcpy(rgba_out + static_cast<size_t>(y) * dst_row, src_bytes + static_cast<size_t>(y) * row_pitch, dst_row);
        }
    } else if (sc.fg_tex_fmt == nvrhi::Format::BGRA8_UNORM || sc.fg_tex_fmt == nvrhi::Format::SBGRA8_UNORM) {
        for (uint32_t y = 0u; y < h; ++y) {
            const uint8_t *srow = src_bytes + static_cast<size_t>(y) * row_pitch;
            uint8_t *drow = rgba_out + static_cast<size_t>(y) * static_cast<size_t>(w) * 4u;
            for (uint32_t x = 0u; x < w; ++x) {
                drow[x * 4u + 0u] = srow[x * 4u + 2u];
                drow[x * 4u + 1u] = srow[x * 4u + 1u];
                drow[x * 4u + 2u] = srow[x * 4u + 0u];
                drow[x * 4u + 3u] = srow[x * 4u + 3u];
            }
        }
    } else if (sc.fg_tex_fmt == nvrhi::Format::R10G10B10A2_UNORM) {
        for (uint32_t y = 0u; y < h; ++y) {
            const auto *srow = reinterpret_cast<const uint32_t *>(src_bytes + static_cast<size_t>(y) * row_pitch);
            uint8_t *drow = rgba_out + static_cast<size_t>(y) * static_cast<size_t>(w) * 4u;
            for (uint32_t x = 0u; x < w; ++x) {
                const uint32_t p = srow[x];
                drow[x * 4u + 0u] = static_cast<uint8_t>(((p >>  0u) & 0x3FFu) >> 2u);
                drow[x * 4u + 1u] = static_cast<uint8_t>(((p >> 10u) & 0x3FFu) >> 2u);
                drow[x * 4u + 2u] = static_cast<uint8_t>(((p >> 20u) & 0x3FFu) >> 2u);
                drow[x * 4u + 3u] = static_cast<uint8_t>(((p >> 30u) & 0x3u) * 85u);
            }
        }
    } else {
        ctx->device->unmapStagingTexture(staging);
        return 0u;
    }

    ctx->device->unmapStagingTexture(staging);
    return 1u;
}

} // extern "C"
