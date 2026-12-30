// Three-Rattle Native RHI — Astrophysical 3D Volumetric Galaxy & 416K Sparkling Deep-3D Starfield
// Manages GPU resources & passes for Galactic Conquest:
//   - 512x512x64 RGBA16F 3D volumetric galaxy macro-envelope (molecular dust, continuum, H-II, OB glow)
//   - 425,984 GPU-generated deep-3D multi-population stars with sightline dust extinction & streaks
//   - Full-screen 56-step volumetric raymarch + zoom-adaptive 5-octave procedural detail + 8 sculpted 3D nebulae
#include "rhi_internal.h"
#include "rhi_pso_parallel.h"

#include "g_galaxy_vol_cs_dxil.h"
#include "g_galaxy_stars_cs_dxil.h"
#include "g_galaxy_vol_vs_dxil.h"
#include "g_galaxy_vol_fs_dxil.h"
#include "g_galaxy_stars_vs_dxil.h"
#include "g_galaxy_stars_fs_dxil.h"

#include "g_galaxy_vol_cs_spv.h"
#include "g_galaxy_stars_cs_spv.h"
#include "g_galaxy_vol_vs_spv.h"
#include "g_galaxy_vol_fs_spv.h"
#include "g_galaxy_stars_vs_spv.h"
#include "g_galaxy_stars_fs_spv.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace threert_rhi {

namespace {

constexpr uint32_t kGalVolXY    = 512u;
constexpr uint32_t kGalVolZ     = 64u;
constexpr uint32_t kGalStars    = 425984u;

struct alignas(16) GpuGalaxyBakeParams {
    float    form[4];     // arms, pitch, phase, bar
    float    arm_tint[4]; // rgb, seed
    uint32_t dims[4];     // vol_x, vol_y, vol_z, star_count
};
static_assert(sizeof(GpuGalaxyBakeParams) == 48u, "GpuGalaxyBakeParams size mismatch");

struct GpuGalaxyStar {
    float pos_size[4];
    float col_meta[4];
};
static_assert(sizeof(GpuGalaxyStar) == 32u, "GpuGalaxyStar size mismatch");

bool same_f(float a, float b) {
    return std::fabs(a - b) <= 1e-3f;
}

} // namespace

struct GalaxyState {
    bool baked = false;
    float baked_form[4] = {};
    float baked_tint[4] = {};

    nvrhi::TextureHandle vol_tex;       // 512x512x64 RGBA16_FLOAT Texture3D
    nvrhi::BufferHandle  stars_buf;     // 425,984 x 32B StructuredBuffer<GalaxyStar>
    nvrhi::BufferHandle  bake_cb;       // 48B constant buffer
    nvrhi::SamplerHandle lin_clamp;

    nvrhi::ShaderHandle cs_vol;
    nvrhi::ShaderHandle cs_stars;
    nvrhi::ShaderHandle vs_vol;
    nvrhi::ShaderHandle fs_vol;
    nvrhi::ShaderHandle vs_stars;
    nvrhi::ShaderHandle fs_stars;

    nvrhi::BindingLayoutHandle bl_bake_vol;
    nvrhi::BindingLayoutHandle bl_bake_stars;
    nvrhi::BindingLayoutHandle bl_render;

    nvrhi::BindingSetHandle bs_bake_vol;
    nvrhi::BindingSetHandle bs_bake_stars;
    nvrhi::BindingSetHandle bs_render;

    nvrhi::ComputePipelineHandle  pso_bake_vol;
    nvrhi::ComputePipelineHandle  pso_bake_stars;
    nvrhi::GraphicsPipelineHandle pso_vol;
    nvrhi::GraphicsPipelineHandle pso_stars;
};

void GalaxyDeleter::operator()(GalaxyState *p) const {
    delete p;
}

bool init_galaxy_renderer(RhiContext &ctx) {
    if (!ctx.device || !ctx.scene) return false;
    auto &sc = *ctx.scene;
    if (!sc.hdr_fb || !sc.scene_cb) return false;

    std::unique_ptr<GalaxyState, GalaxyDeleter> gs(new GalaxyState());

    auto mk_sh = [&](nvrhi::ShaderType ty, const char *entry,
                     const unsigned char *dxil, size_t dxil_sz,
                     const unsigned char *spv, size_t spv_sz) {
        return create_dual_shader(ctx, ty, entry, dxil, dxil_sz, spv, spv_sz);
    };

    gs->cs_vol   = mk_sh(nvrhi::ShaderType::Compute, "cs_galaxy_volume", g_galaxy_vol_cs,   sizeof(g_galaxy_vol_cs),   g_galaxy_vol_cs_spv,   sizeof(g_galaxy_vol_cs_spv));
    gs->cs_stars = mk_sh(nvrhi::ShaderType::Compute, "cs_galaxy_stars",  g_galaxy_stars_cs, sizeof(g_galaxy_stars_cs), g_galaxy_stars_cs_spv, sizeof(g_galaxy_stars_cs_spv));
    gs->vs_vol   = mk_sh(nvrhi::ShaderType::Vertex,  "vs_galaxy_vol",    g_galaxy_vol_vs,   sizeof(g_galaxy_vol_vs),   g_galaxy_vol_vs_spv,   sizeof(g_galaxy_vol_vs_spv));
    gs->fs_vol   = mk_sh(nvrhi::ShaderType::Pixel,   "fs_galaxy_vol",    g_galaxy_vol_fs,   sizeof(g_galaxy_vol_fs),   g_galaxy_vol_fs_spv,   sizeof(g_galaxy_vol_fs_spv));
    gs->vs_stars = mk_sh(nvrhi::ShaderType::Vertex,  "vs_galaxy_stars",  g_galaxy_stars_vs, sizeof(g_galaxy_stars_vs), g_galaxy_stars_vs_spv, sizeof(g_galaxy_stars_vs_spv));
    gs->fs_stars = mk_sh(nvrhi::ShaderType::Pixel,   "fs_galaxy_stars",  g_galaxy_stars_fs, sizeof(g_galaxy_stars_fs), g_galaxy_stars_fs_spv, sizeof(g_galaxy_stars_fs_spv));
    if (!gs->cs_vol || !gs->cs_stars || !gs->vs_vol || !gs->fs_vol || !gs->vs_stars || !gs->fs_stars) {
        return false;
    }

    // 512x512x64 RGBA16F 3D Volumetric Galaxy Atlas (~128 MiB VRAM)
    {
        nvrhi::TextureDesc td;
        td.dimension = nvrhi::TextureDimension::Texture3D;
        td.width = kGalVolXY;
        td.height = kGalVolXY;
        td.depth = kGalVolZ;
        td.mipLevels = 1u;
        td.format = nvrhi::Format::RGBA16_FLOAT;
        td.isUAV = true;
        td.initialState = nvrhi::ResourceStates::ShaderResource;
        td.keepInitialState = true;
        td.debugName = "GalaxyVolAtlas3D";
        gs->vol_tex = ctx.device->createTexture(td);
        if (!gs->vol_tex) return false;
    }

    // 425,984 x 32B GPU-Resident Sparkling Deep-3D Star Catalog (~13.6 MiB VRAM)
    {
        nvrhi::BufferDesc bd;
        bd.byteSize = static_cast<uint64_t>(kGalStars) * sizeof(GpuGalaxyStar);
        bd.structStride = sizeof(GpuGalaxyStar);
        bd.canHaveUAVs = true;
        bd.initialState = nvrhi::ResourceStates::ShaderResource;
        bd.keepInitialState = true;
        bd.debugName = "GalaxyStars416K";
        gs->stars_buf = ctx.device->createBuffer(bd);
        if (!gs->stars_buf) return false;
    }

    // Bake Constant Buffer
    {
        nvrhi::BufferDesc cbd;
        cbd.byteSize = sizeof(GpuGalaxyBakeParams);
        cbd.isConstantBuffer = true;
        cbd.initialState = nvrhi::ResourceStates::ConstantBuffer;
        cbd.keepInitialState = true;
        cbd.debugName = "GalaxyBakeCB";
        gs->bake_cb = ctx.device->createBuffer(cbd);
        if (!gs->bake_cb) return false;
    }

    // Trilinear Clamp Sampler for 3D Galaxy Volume
    {
        nvrhi::SamplerDesc sd;
        sd.setAllFilters(true);
        sd.setAllAddressModes(nvrhi::SamplerAddressMode::ClampToEdge);
        gs->lin_clamp = ctx.device->createSampler(sd);
        if (!gs->lin_clamp) return false;
    }

    // Compute Bake Binding Layout + Set: Volume
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_UAV(0));
        gs->bl_bake_vol = ctx.device->createBindingLayout(ld);

        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, gs->bake_cb));
        bd.addItem(nvrhi::BindingSetItem::Texture_UAV(0, gs->vol_tex));
        gs->bs_bake_vol = ctx.device->createBindingSet(bd, gs->bl_bake_vol);
    }

    // Compute Bake Binding Layout + Set: Stars
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        gs->bl_bake_stars = ctx.device->createBindingLayout(ld);

        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, gs->bake_cb));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, gs->stars_buf));
        gs->bs_bake_stars = ctx.device->createBindingSet(bd, gs->bl_bake_stars);
    }

    // Graphics Render Binding Layout + Set (shared by Volumetric Raymarch & 768K Stars)
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::AllGraphics;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(0));
        gs->bl_render = ctx.device->createBindingLayout(ld);

        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(0, gs->vol_tex));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, gs->stars_buf));
        bd.addItem(nvrhi::BindingSetItem::Sampler(0, gs->lin_clamp));
        gs->bs_render = ctx.device->createBindingSet(bd, gs->bl_render);
    }

    // Phase 25: Parallelized Galaxy Compute + Graphics Pipelines
    {
        ParallelPsoBatch gal_pso;
        gal_pso.reserve(4u);

        nvrhi::ComputePipelineDesc cpd;
        cpd.CS = gs->cs_vol;
        cpd.bindingLayouts = { gs->bl_bake_vol };
        gal_pso.add([&ctx, &gs, cpd]() { gs->pso_bake_vol = ctx.device->createComputePipeline(cpd); });

        nvrhi::ComputePipelineDesc spd;
        spd.CS = gs->cs_stars;
        spd.bindingLayouts = { gs->bl_bake_stars };
        gal_pso.add([&ctx, &gs, spd]() { gs->pso_bake_stars = ctx.device->createComputePipeline(spd); });

        const auto &hdr_fbi = sc.hdr_fb->getFramebufferInfo();

        // Volumetric Galaxy Backdrop (z = 0.99999, depth LessOrEqual, write = false -> cleanly behind planets/ships!)
        nvrhi::GraphicsPipelineDesc vd;
        vd.VS = gs->vs_vol;
        vd.PS = gs->fs_vol;
        vd.primType = nvrhi::PrimitiveType::TriangleList;
        vd.bindingLayouts = { gs->bl_render };
        vd.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
        vd.renderState.depthStencilState.depthTestEnable = true;
        vd.renderState.depthStencilState.depthWriteEnable = false;
        vd.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::LessOrEqual;
        gal_pso.add([&ctx, &gs, vd, hdr_fbi]() { gs->pso_vol = ctx.device->createGraphicsPipeline(vd, hdr_fbi); });

        // 768K Additive HDR 3D Stars (RT0 = additive HDR, RT1/RT3 = masked off, RT2 = Max reactive mask)
        nvrhi::GraphicsPipelineDesc sd;
        sd.VS = gs->vs_stars;
        sd.PS = gs->fs_stars;
        sd.primType = nvrhi::PrimitiveType::TriangleList;
        sd.bindingLayouts = { gs->bl_render };
        sd.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
        sd.renderState.depthStencilState.depthTestEnable = true;
        sd.renderState.depthStencilState.depthWriteEnable = false;
        sd.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::LessOrEqual;
        sd.renderState.blendState.targets[0]
            .enableBlend()
            .setSrcBlend(nvrhi::BlendFactor::One)
            .setDestBlend(nvrhi::BlendFactor::One)
            .setBlendOp(nvrhi::BlendOp::Add)
            .setSrcBlendAlpha(nvrhi::BlendFactor::One)
            .setDestBlendAlpha(nvrhi::BlendFactor::One)
            .setBlendOpAlpha(nvrhi::BlendOp::Add);
        sd.renderState.blendState.targets[1]
            .disableBlend()
            .setColorWriteMask(static_cast<nvrhi::ColorMask>(0));
        sd.renderState.blendState.targets[2]
            .enableBlend()
            .setSrcBlend(nvrhi::BlendFactor::One)
            .setDestBlend(nvrhi::BlendFactor::One)
            .setBlendOp(nvrhi::BlendOp::Max)
            .setSrcBlendAlpha(nvrhi::BlendFactor::One)
            .setDestBlendAlpha(nvrhi::BlendFactor::One)
            .setBlendOpAlpha(nvrhi::BlendOp::Max);
        sd.renderState.blendState.targets[3]
            .disableBlend()
            .setColorWriteMask(static_cast<nvrhi::ColorMask>(0));
        gal_pso.add([&ctx, &gs, sd, hdr_fbi]() { gs->pso_stars = ctx.device->createGraphicsPipeline(sd, hdr_fbi); });

        gal_pso.run(ctx.caps.backend_id == TR_RHI_BACKEND_D3D12);
    }

    if (!gs->pso_bake_vol || !gs->pso_bake_stars || !gs->pso_vol || !gs->pso_stars) {
        return false;
    }

    sc.galaxy = std::move(gs);
    return true;
}

void shutdown_galaxy_renderer(RhiContext &ctx) {
    if (ctx.scene) {
        ctx.scene->galaxy.reset();
    }
}

void bake_galaxy_if_needed(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    const GpuSceneParamsV2 &sp)
{
    if (!ctx.scene || !ctx.scene->galaxy || !cmd) return;
    auto &gs = *ctx.scene->galaxy;

    // Extract campaign spiral parameters (with safe defaults when unconfigured)
    const bool has_packed = (sp.base.atmo_rayleigh[3] > 10.0f);
    const float form[4] = {
        has_packed ? std::max(sp.base.atmo_mie_clouds[0], 2.0f) : 4.0f,
        has_packed ? ((std::fabs(sp.base.atmo_mie_clouds[1]) > 0.5f) ? sp.base.atmo_mie_clouds[1] : -3.15f) : -3.15f,
        has_packed ? sp.base.atmo_mie_clouds[2] : 0.58f,
        has_packed ? std::clamp(sp.base.atmo_mie_clouds[3], 0.2f, 1.8f) : 0.92f
    };
    const float tint_sum = sp.base.fog_color_density[0] + sp.base.fog_color_density[1] + sp.base.fog_color_density[2];
    const float tint[4] = {
        (has_packed && tint_sum > 0.05f) ? sp.base.fog_color_density[0] : 0.14f,
        (has_packed && tint_sum > 0.05f) ? sp.base.fog_color_density[1] : 0.64f,
        (has_packed && tint_sum > 0.05f) ? sp.base.fog_color_density[2] : 1.18f,
        has_packed ? sp.base.csm_splits[3] : 1.0f // campaign seed
    };

    const bool need_bake = !gs.baked ||
        !same_f(gs.baked_form[0], form[0]) || !same_f(gs.baked_form[1], form[1]) ||
        !same_f(gs.baked_form[2], form[2]) || !same_f(gs.baked_form[3], form[3]) ||
        !same_f(gs.baked_tint[0], tint[0]) || !same_f(gs.baked_tint[1], tint[1]) ||
        !same_f(gs.baked_tint[2], tint[2]) || !same_f(gs.baked_tint[3], tint[3]);

    if (!need_bake) return;

    GpuGalaxyBakeParams bp = {};
    std::memcpy(bp.form, form, sizeof(form));
    std::memcpy(bp.arm_tint, tint, sizeof(tint));
    bp.dims[0] = kGalVolXY;
    bp.dims[1] = kGalVolXY;
    bp.dims[2] = kGalVolZ;
    bp.dims[3] = kGalStars;
    cmd->writeBuffer(gs.bake_cb, &bp, sizeof(bp));

    // Bake 320x320x48 3D Volumetric Dust / Continuum / H-II / OB Atlas
    nvrhi::ComputeState cv;
    cv.pipeline = gs.pso_bake_vol;
    cv.bindings = { gs.bs_bake_vol };
    cmd->setComputeState(cv);
    cmd->dispatch((kGalVolXY + 7u) / 8u, (kGalVolXY + 7u) / 8u, (kGalVolZ + 3u) / 4u);

    // Bake 786,432 Multi-Population 3D GPU Stars
    nvrhi::ComputeState cs;
    cs.pipeline = gs.pso_bake_stars;
    cs.bindings = { gs.bs_bake_stars };
    cmd->setComputeState(cs);
    cmd->dispatch((kGalStars + 255u) / 256u, 1u, 1u);

    std::memcpy(gs.baked_form, form, sizeof(form));
    std::memcpy(gs.baked_tint, tint, sizeof(tint));
    gs.baked = true;
}

void encode_galaxy_passes(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    const nvrhi::Viewport &vp,
    uint32_t &out_draws)
{
    if (!ctx.scene || !ctx.scene->galaxy || !cmd) return;
    auto &sc = *ctx.scene;
    auto &gs = *sc.galaxy;

    // 1. Full-screen 44-step 3D Volumetric Galaxy Raymarch + Cartography Contours
    {
        nvrhi::GraphicsState gsv;
        gsv.pipeline = gs.pso_vol;
        gsv.framebuffer = sc.hdr_fb;
        gsv.viewport.addViewportAndScissorRect(vp);
        gsv.bindings = { gs.bs_render };
        cmd->setGraphicsState(gsv);
        nvrhi::DrawArguments da;
        da.vertexCount = 3u;
        cmd->draw(da);
        ++out_draws;
    }

    // 2. 786,432 Instanced HDR 3D Stars with Sightline Dust Extinction & Velocity Streaks
    {
        nvrhi::GraphicsState gss;
        gss.pipeline = gs.pso_stars;
        gss.framebuffer = sc.hdr_fb;
        gss.viewport.addViewportAndScissorRect(vp);
        gss.bindings = { gs.bs_render };
        cmd->setGraphicsState(gss);
        nvrhi::DrawArguments da;
        da.vertexCount = 6u;
        da.instanceCount = kGalStars;
        cmd->draw(da);
        ++out_draws;
    }
}

} // namespace threert_rhi
