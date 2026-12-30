// Three-Rattle Native RHI — Phase 6.3 Volumetric 3D Cloudscapes, 512x512 Cloud Shadow Map & Planetary Rings
// Runs quarter-res multi-scattering 3D clouds on Async Compute and composites depth-aware with orbital rings.
#include "rhi_internal.h"
#include "rhi_pso_parallel.h"

#include "g_cloud_shadow_cs_dxil.h"
#include "g_clouds_march_cs_dxil.h"
#include "g_clouds_comp_cs_dxil.h"

#include "g_cloud_shadow_cs_spv.h"
#include "g_clouds_march_cs_spv.h"
#include "g_clouds_comp_cs_spv.h"

#include <algorithm>
#include <cstring>

namespace threert_rhi {

namespace {

struct alignas(16) GpuCloudParams {
    uint32_t dims[4];       // x=cloud_w, y=cloud_h, z=render_w, w=render_h
    float    shadow_box[4]; // xy=cam_xz, z=half_extent, w=shadow_strength
    float    meta[4];       // x=z_near, y=z_far, z=reset_history, w=frame_idx_f
    float    planet_geo[4];
};
static_assert(sizeof(GpuCloudParams) == 64u, "GpuCloudParams size mismatch");

} // namespace

struct Phase6CloudsState {
    static constexpr uint32_t kShadowRes = 512u;

    uint32_t cloud_w = 1u;
    uint32_t cloud_h = 1u;
    uint32_t hist_idx = 0u;
    bool     reset_pending = true;

    nvrhi::BufferHandle          cloud_shadow_cb;
    nvrhi::BufferHandle          cloud_march_cb;
    nvrhi::BufferHandle          cloud_comp_cb;
    nvrhi::TextureHandle         cloud_shadow_tex;
    nvrhi::TextureHandle         cloud_tex[2];

    nvrhi::ShaderHandle          cs_shadow;
    nvrhi::ShaderHandle          cs_march;
    nvrhi::ShaderHandle          cs_comp;

    nvrhi::BindingLayoutHandle   bl_shadow;
    nvrhi::BindingLayoutHandle   bl_march;
    nvrhi::BindingLayoutHandle   bl_comp;
    nvrhi::ComputePipelineHandle pso_shadow;
    nvrhi::ComputePipelineHandle pso_march;
    nvrhi::ComputePipelineHandle pso_comp;

    nvrhi::BindingSetHandle      bs_shadow;
    nvrhi::BindingSetHandle      bs_march[2];
    nvrhi::BindingSetHandle      bs_comp[2];
};

void Phase6CloudsDeleter::operator()(Phase6CloudsState *p) const {
    delete p;
}

bool init_phase6_clouds(RhiContext &ctx) {
    if (!ctx.scene) return false;
    auto &sc = *ctx.scene;
    auto st = std::make_unique<Phase6CloudsState>();

    // Separate constant buffers per queue/stage so Graphics & Async Compute never race on a shared CB
    {
        nvrhi::BufferDesc cbd;
        cbd.byteSize = sizeof(GpuCloudParams);
        cbd.isConstantBuffer = true;
        cbd.enableAutomaticStateTracking(nvrhi::ResourceStates::ConstantBuffer);
        cbd.debugName = "Phase6_CloudShadowCB";
        st->cloud_shadow_cb = ctx.device->createBuffer(cbd);
        cbd.debugName = "Phase6_CloudMarchCB";
        st->cloud_march_cb = ctx.device->createBuffer(cbd);
        cbd.debugName = "Phase6_CloudCompCB";
        st->cloud_comp_cb = ctx.device->createBuffer(cbd);
        if (!st->cloud_shadow_cb || !st->cloud_march_cb || !st->cloud_comp_cb) return false;
    }

    // 512x512 R16_FLOAT Live Cloud Shadow Map (always initialized to 1.0 so scene t22 is always valid!)
    {
        nvrhi::TextureDesc td;
        td.width = Phase6CloudsState::kShadowRes;
        td.height = Phase6CloudsState::kShadowRes;
        td.format = nvrhi::Format::R16_FLOAT;
        td.isShaderResource = true;
        td.isUAV = true;
        td.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        td.debugName = "Phase6_CloudShadowMap512";
        st->cloud_shadow_tex = ctx.device->createTexture(td);
        if (!st->cloud_shadow_tex) return false;
    }

    st->cs_shadow = create_dual_shader(ctx, nvrhi::ShaderType::Compute, "cs_cloud_shadow_map",
        g_cloud_shadow_cs, sizeof(g_cloud_shadow_cs), g_cloud_shadow_cs_spv, sizeof(g_cloud_shadow_cs_spv));
    st->cs_march  = create_dual_shader(ctx, nvrhi::ShaderType::Compute, "cs_clouds_raymarch",
        g_clouds_march_cs, sizeof(g_clouds_march_cs), g_clouds_march_cs_spv, sizeof(g_clouds_march_cs_spv));
    st->cs_comp   = create_dual_shader(ctx, nvrhi::ShaderType::Compute, "cs_clouds_composite",
        g_clouds_comp_cs, sizeof(g_clouds_comp_cs), g_clouds_comp_cs_spv, sizeof(g_clouds_comp_cs_spv));
    if (!st->cs_shadow || !st->cs_march || !st->cs_comp) return false;

    // Disjoint per-pass binding layouts so Async Compute NEVER touches Graphics-owned HDR/Depth textures!
    {
        nvrhi::BindingLayoutDesc lds;
        lds.visibility = nvrhi::ShaderType::Compute;
        lds.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        lds.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(1));
        lds.addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        st->bl_shadow = ctx.device->createBindingLayout(lds);

        nvrhi::BindingLayoutDesc ldm;
        ldm.visibility = nvrhi::ShaderType::Compute;
        ldm.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ldm.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(1));
        ldm.addItem(nvrhi::BindingLayoutItem::Texture_SRV(0));
        ldm.addItem(nvrhi::BindingLayoutItem::Sampler(0));
        ldm.addItem(nvrhi::BindingLayoutItem::Texture_UAV(1));
        st->bl_march = ctx.device->createBindingLayout(ldm);

        nvrhi::BindingLayoutDesc ldc;
        ldc.visibility = nvrhi::ShaderType::Compute;
        ldc.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ldc.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(1));
        ldc.addItem(nvrhi::BindingLayoutItem::Texture_SRV(0));
        ldc.addItem(nvrhi::BindingLayoutItem::Texture_SRV(1));
        ldc.addItem(nvrhi::BindingLayoutItem::Sampler(0));
        ldc.addItem(nvrhi::BindingLayoutItem::Texture_UAV(2));
        st->bl_comp = ctx.device->createBindingLayout(ldc);

        if (!st->bl_shadow || !st->bl_march || !st->bl_comp) return false;

        ParallelPsoBatch cl_pso;
        cl_pso.reserve(3u);
        auto add_cl = [&](nvrhi::ComputePipelineHandle &dst, nvrhi::IShader *cs, nvrhi::IBindingLayout *bl) {
            nvrhi::ComputePipelineDesc pd;
            pd.CS = cs;
            pd.bindingLayouts = { bl };
            cl_pso.add([&ctx, &dst, pd]() { dst = ctx.device->createComputePipeline(pd); });
        };
        add_cl(st->pso_shadow, st->cs_shadow, st->bl_shadow);
        add_cl(st->pso_march,  st->cs_march,  st->bl_march);
        add_cl(st->pso_comp,   st->cs_comp,   st->bl_comp);
        cl_pso.run(ctx.caps.backend_id == TR_RHI_BACKEND_D3D12);
        if (!st->pso_shadow || !st->pso_march || !st->pso_comp) return false;
    }

    auto &cmd = sc.upload_cmd;
    cmd->open();
    cmd->clearTextureFloat(st->cloud_shadow_tex, nvrhi::AllSubresources, nvrhi::Color(1.0f, 1.0f, 1.0f, 1.0f));
    cmd->close();
    ctx.device->executeCommandList(cmd);
    ++sc.deferred_release.wait_for_idle_avoided;

    sc.p6_clouds.reset(st.release());
    return true;
}

void shutdown_phase6_clouds(RhiContext &ctx) {
    if (ctx.scene) {
        ctx.scene->p6_clouds.reset();
    }
}

bool rebuild_phase6_clouds_resolution_bindings(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->p6_clouds) return true;
    auto &sc = *ctx.scene;
    auto &cl = *sc.p6_clouds;
    if (!sc.linear_depth_tex || !sc.hdr_tex || !sc.env_pmrem || !sc.lin_sampler) return true;

    cl.cloud_w = std::max((sc.render_w + 3u) / 4u, 1u);
    cl.cloud_h = std::max((sc.render_h + 3u) / 4u, 1u);

    auto make_ctex = [&](const char *name) {
        nvrhi::TextureDesc td;
        td.width = cl.cloud_w;
        td.height = cl.cloud_h;
        td.format = nvrhi::Format::RGBA16_FLOAT;
        td.isShaderResource = true;
        td.isUAV = true;
        // CRITICAL for DX12 Async Compute Queue: never include PIXEL_SHADER_RESOURCE in automatic state!
        td.enableAutomaticStateTracking(nvrhi::ResourceStates::NonPixelShaderResource);
        td.debugName = name;
        return ctx.device->createTexture(td);
    };
    cl.cloud_tex[0] = make_ctex("Phase6_Clouds0");
    cl.cloud_tex[1] = make_ctex("Phase6_Clouds1");
    if (!cl.cloud_tex[0] || !cl.cloud_tex[1]) return false;

    flush_upload_batch(ctx);
    auto &cmd = sc.upload_cmd;
    cmd->open();
    cmd->clearTextureFloat(cl.cloud_tex[0], nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 1.0f));
    cmd->clearTextureFloat(cl.cloud_tex[1], nvrhi::AllSubresources, nvrhi::Color(0.0f, 0.0f, 0.0f, 1.0f));
    cmd->close();
    ctx.device->executeCommandList(cmd);
    ++sc.deferred_release.wait_for_idle_avoided;

    // C1 (Graphics pre-scene): writes only cloud_shadow_tex
    {
        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(1, cl.cloud_shadow_cb));
        bd.addItem(nvrhi::BindingSetItem::Texture_UAV(0, cl.cloud_shadow_tex));
        cl.bs_shadow = ctx.device->createBindingSet(bd, cl.bl_shadow);
        if (!cl.bs_shadow) return false;
    }

    for (uint32_t p = 0u; p < 2u; ++p) {
        uint32_t prev = p ^ 1u;
        // C2 (Async Compute): touches ONLY NonPixelShaderResource/UAV cloud_tex[0..1] + CBs — 100% Compute Queue legal!
        nvrhi::BindingSetDesc bdm;
        bdm.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bdm.addItem(nvrhi::BindingSetItem::ConstantBuffer(1, cl.cloud_march_cb));
        bdm.addItem(nvrhi::BindingSetItem::Texture_SRV(0, cl.cloud_tex[prev]));
        bdm.addItem(nvrhi::BindingSetItem::Sampler(0, sc.lin_sampler));
        bdm.addItem(nvrhi::BindingSetItem::Texture_UAV(1, cl.cloud_tex[p]));
        cl.bs_march[p] = ctx.device->createBindingSet(bdm, cl.bl_march);

        // C3 (Graphics Stage 3 after Async Compute fence): reads cloud_tex[p] + linear_depth_tex, writes hdr_tex
        nvrhi::BindingSetDesc bdc;
        bdc.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bdc.addItem(nvrhi::BindingSetItem::ConstantBuffer(1, cl.cloud_comp_cb));
        bdc.addItem(nvrhi::BindingSetItem::Texture_SRV(0, cl.cloud_tex[p]));
        bdc.addItem(nvrhi::BindingSetItem::Texture_SRV(1, sc.linear_depth_tex));
        bdc.addItem(nvrhi::BindingSetItem::Sampler(0, sc.lin_sampler));
        bdc.addItem(nvrhi::BindingSetItem::Texture_UAV(2, sc.hdr_tex));
        cl.bs_comp[p] = ctx.device->createBindingSet(bdc, cl.bl_comp);
        if (!cl.bs_march[p] || !cl.bs_comp[p]) return false;
    }

    cl.hist_idx = 0u;
    cl.reset_pending = true;
    return true;
}

static void write_cloud_cb(SceneState &sc, Phase6CloudsState &cl, nvrhi::IBuffer *dst_cb, nvrhi::ICommandList *cmd, const GpuSceneParamsV2 &sp) {
    GpuCloudParams cp = {};
    cp.dims[0] = cl.cloud_w;
    cp.dims[1] = cl.cloud_h;
    cp.dims[2] = sc.render_w;
    cp.dims[3] = sc.render_h;
    cp.shadow_box[0] = sp.base.cam_pos[0];
    cp.shadow_box[1] = sp.base.cam_pos[2];
    cp.shadow_box[2] = sp.phase6_lod_hdr[3];
    cp.shadow_box[3] = std::clamp(sc.phase6_cfg.cloud_shadow_strength, 0.0f, 1.0f);
    cp.meta[0] = std::max(sp.camera_params[0], 0.1f);
    cp.meta[1] = std::max(sp.camera_params[1], 100.0f);
    cp.meta[2] = cl.reset_pending ? 1.0f : 0.0f;
    cp.meta[3] = static_cast<float>(sc.frame_index & 0xFFFFu);
    cmd->writeBuffer(dst_cb, &cp, sizeof(cp));
}

void encode_phase6_cloud_shadow_pass(RhiContext &ctx, nvrhi::ICommandList *cmd, const GpuSceneParamsV2 &sp) {
    if (!ctx.scene || !ctx.scene->p6_clouds || !cmd) return;
    auto &sc = *ctx.scene;
    auto &cl = *sc.p6_clouds;
    sc.phase6_stats.cloud_shadow_active = 0u;

    const bool vol_clouds_on = (sc.phase6_cfg.vol_clouds_enabled != 0u) && ((sp.base.feature_flags & TR_RHI_FEAT_VOL_CLOUDS) != 0u);
    const bool is_atmo = ((sp.base.feature_flags & TR_RHI_FEAT_ATMO_SKY) != 0u);
    if (!vol_clouds_on || !is_atmo || sc.phase6_cfg.cloud_shadow_enabled == 0u || sp.phase6_clouds[0] <= 0.02f) {
        return;
    }
    if (!cl.pso_shadow || !cl.bs_shadow) return;

    write_cloud_cb(sc, cl, cl.cloud_shadow_cb.Get(), cmd, sp);
    nvrhi::ComputeState cs;
    cs.pipeline = cl.pso_shadow;
    cs.bindings = { cl.bs_shadow };
    cmd->setComputeState(cs);
    cmd->dispatch(Phase6CloudsState::kShadowRes / 8u, Phase6CloudsState::kShadowRes / 8u, 1u);
    sc.phase6_stats.cloud_shadow_active = 1u;
}

bool encode_phase6_clouds_async(RhiContext &ctx, nvrhi::ICommandList *compute_cmd, const GpuSceneParamsV2 &sp) {
    if (!ctx.scene || !ctx.scene->p6_clouds || !compute_cmd) return false;
    auto &sc = *ctx.scene;
    auto &cl = *sc.p6_clouds;
    sc.phase6_stats.vol_clouds_active = 0u;
    sc.phase6_stats.clouds_pass_us = 0u;

    const bool vol_clouds_on = (sc.phase6_cfg.vol_clouds_enabled != 0u) && ((sp.base.feature_flags & TR_RHI_FEAT_VOL_CLOUDS) != 0u);
    const bool is_atmo_or_low = ((sp.base.feature_flags & (TR_RHI_FEAT_ATMO_SKY | TR_RHI_FEAT_LOW_ORBIT)) != 0u);
    if (!vol_clouds_on || !is_atmo_or_low || sp.phase6_clouds[0] <= 0.02f || !cl.pso_march) {
        return false;
    }

    const uint64_t t0 = now_us();
    const uint32_t cur = cl.hist_idx & 1u;
    if (!cl.bs_march[cur]) return false;

    write_cloud_cb(sc, cl, cl.cloud_march_cb.Get(), compute_cmd, sp);
    nvrhi::ComputeState cs;
    cs.pipeline = cl.pso_march;
    cs.bindings = { cl.bs_march[cur] };
    compute_cmd->setComputeState(cs);
    compute_cmd->dispatch((cl.cloud_w + 7u) / 8u, (cl.cloud_h + 7u) / 8u, 1u);

    cl.reset_pending = false;
    sc.phase6_stats.vol_clouds_active = 1u;
    sc.phase6_stats.clouds_pass_us = static_cast<uint32_t>(now_us() - t0);
    return true;
}

void encode_phase6_clouds_composite(RhiContext &ctx, nvrhi::ICommandList *gfx_cmd, const GpuSceneParamsV2 &sp) {
    if (!ctx.scene || !ctx.scene->p6_clouds || !gfx_cmd) return;
    auto &sc = *ctx.scene;
    auto &cl = *sc.p6_clouds;
    sc.phase6_stats.planetary_rings_active = 0u;

    const bool vol_clouds_on = (sc.phase6_cfg.vol_clouds_enabled != 0u) && ((sp.base.feature_flags & TR_RHI_FEAT_VOL_CLOUDS) != 0u);
    if (!vol_clouds_on || !cl.pso_comp) return;

    const bool do_clouds = (sc.phase6_stats.vol_clouds_active != 0u);
    const bool do_rings  = ((sp.base.feature_flags & (TR_RHI_FEAT_SPACE_SKY | TR_RHI_FEAT_LOW_ORBIT)) != 0u) && (sp.phase6_rings[0] > 0.01f);
    if (!do_clouds && !do_rings) return;

    const uint64_t t0 = now_us();
    const uint32_t cur = cl.hist_idx & 1u;
    if (!cl.bs_comp[cur]) return;

    write_cloud_cb(sc, cl, cl.cloud_comp_cb.Get(), gfx_cmd, sp);
    nvrhi::ComputeState cs;
    cs.pipeline = cl.pso_comp;
    cs.bindings = { cl.bs_comp[cur] };
    gfx_cmd->setComputeState(cs);
    gfx_cmd->dispatch((sc.render_w + 7u) / 8u, (sc.render_h + 7u) / 8u, 1u);

    if (do_clouds) cl.hist_idx ^= 1u;
    if (do_rings)  sc.phase6_stats.planetary_rings_active = 1u;
    sc.phase6_stats.clouds_pass_us += static_cast<uint32_t>(now_us() - t0);
}

nvrhi::ITexture *get_phase6_cloud_shadow_tex(const SceneState &sc) {
    return (sc.p6_clouds && sc.p6_clouds->cloud_shadow_tex) ? sc.p6_clouds->cloud_shadow_tex.Get() : nullptr;
}

} // namespace threert_rhi
