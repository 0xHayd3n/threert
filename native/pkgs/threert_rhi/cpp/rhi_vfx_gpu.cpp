// Three-Rattle Native RHI — Phase 5.3 1M-Particle GPU Compute VFX & Ribbon Simulator
#include "rhi_internal.h"
#include "rhi_pso_parallel.h"

#include "g_gpu_vfx_emit_cs_dxil.h"
#include "g_gpu_vfx_sim_cs_dxil.h"
#include "g_gpu_vfx_draw_vs_dxil.h"
#include "g_gpu_vfx_draw_fs_dxil.h"

#include "g_gpu_vfx_emit_cs_spv.h"
#include "g_gpu_vfx_sim_cs_spv.h"
#include "g_gpu_vfx_draw_vs_spv.h"
#include "g_gpu_vfx_draw_fs_spv.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace threert_rhi {

namespace {

struct alignas(16) GpuVfxParamsCpu {
    uint32_t emitter_count;
    uint32_t max_particles;
    uint32_t active_sim_count;
    uint32_t frame_seed;
    float    dt_sec;
    float    time_sec;
    float    gravity_y;
    uint32_t reset_flag;
};
static_assert(sizeof(GpuVfxParamsCpu) == 32u, "GpuVfxParamsCpu size mismatch");

struct alignas(16) GpuParticleCpu {
    float pos_age[4];
    float vel_life[4];
    float color_int[4];
    float size_misc[4];
};
static_assert(sizeof(GpuParticleCpu) == 64u, "GpuParticleCpu size mismatch");

struct GpuDrawArgsCpu {
    uint32_t vertex_count;
    uint32_t instance_count;
    uint32_t start_vertex;
    uint32_t start_instance;
};
static_assert(sizeof(GpuDrawArgsCpu) == 16u, "GpuDrawArgsCpu size mismatch");

} // namespace

struct GpuVfxState {
    uint32_t capacity = TR_RHI_DEFAULT_GPU_PARTICLES;
    uint32_t active_high_water = 0u;
    uint32_t frame_seed = 1u;
    float    pending_dt = 0.0167f;
    bool     reset_pending = true;
    bool     emitters_dirty = false;
    uint32_t spawned_total = 0u;
    std::vector<TrRhiGpuVfxEmitter> staged_emitters;

    nvrhi::BufferHandle params_cb;
    nvrhi::BufferHandle emitters_buf;
    nvrhi::BufferHandle particles_buf;
    nvrhi::BufferHandle alive_idx_buf;
    nvrhi::BufferHandle counters_buf;
    nvrhi::BufferHandle draw_args_buf;

    nvrhi::ShaderHandle cs_emit;
    nvrhi::ShaderHandle cs_sim;
    nvrhi::ShaderHandle vs_draw;
    nvrhi::ShaderHandle fs_draw;

    nvrhi::BindingLayoutHandle bl_emit;
    nvrhi::BindingLayoutHandle bl_sim;
    nvrhi::BindingLayoutHandle bl_draw;

    nvrhi::BindingSetHandle bs_emit;
    nvrhi::BindingSetHandle bs_sim;
    nvrhi::BindingSetHandle bs_draw;

    nvrhi::ComputePipelineHandle  pso_emit;
    nvrhi::ComputePipelineHandle  pso_sim;
    nvrhi::GraphicsPipelineHandle pso_draw;
};

void GpuVfxDeleter::operator()(GpuVfxState *p) const {
    delete p;
}

bool init_gpu_vfx_system(RhiContext &ctx) {
    if (!ctx.scene) return false;
    auto &sc = *ctx.scene;
    sc.gpu_vfx.reset(new GpuVfxState());
    auto &v = *sc.gpu_vfx;

    uint32_t want_cap = sc.phase5_cfg.gpu_vfx_max_particles;
    if (want_cap == 0u) want_cap = TR_RHI_DEFAULT_GPU_PARTICLES;
    v.capacity = std::clamp(want_cap, 4096u, TR_RHI_MAX_GPU_PARTICLES);

    {
        nvrhi::BufferDesc cbd;
        cbd.byteSize = sizeof(GpuVfxParamsCpu);
        cbd.isConstantBuffer = true;
        cbd.enableAutomaticStateTracking(nvrhi::ResourceStates::ConstantBuffer);
        cbd.debugName = "GpuVfxParamsCB";
        v.params_cb = ctx.device->createBuffer(cbd);
    }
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

    v.emitters_buf  = make_sb(TR_RHI_MAX_GPU_VFX_EMITTERS, sizeof(TrRhiGpuVfxEmitter), false, false, nvrhi::ResourceStates::ShaderResource, "GpuVfxEmittersSB");
    v.particles_buf = make_sb(v.capacity, sizeof(GpuParticleCpu), true, false, nvrhi::ResourceStates::UnorderedAccess, "GpuVfxParticlesSB");
    v.alive_idx_buf = make_sb(v.capacity, sizeof(uint32_t), true, false, nvrhi::ResourceStates::UnorderedAccess, "GpuVfxAliveIdxSB");
    v.counters_buf  = make_sb(4u, sizeof(uint32_t), true, false, nvrhi::ResourceStates::UnorderedAccess, "GpuVfxCountersSB");
    v.draw_args_buf = make_sb(1u, sizeof(GpuDrawArgsCpu), true, true, nvrhi::ResourceStates::IndirectArgument, "GpuVfxDrawArgsSB");

    if (!v.params_cb || !v.emitters_buf || !v.particles_buf || !v.alive_idx_buf || !v.counters_buf || !v.draw_args_buf) {
        sc.gpu_vfx.reset();
        return false;
    }

    // Clear counters & draw args cleanly on GPU
    {
        auto *cmd = sc.upload_cmd.Get();
        cmd->open();
        uint32_t z4[4] = { 0u, 0u, 0u, 0u };
        cmd->writeBuffer(v.counters_buf, z4, sizeof(z4));
        GpuDrawArgsCpu init_args = { 6u, 0u, 0u, 0u };
        cmd->writeBuffer(v.draw_args_buf, &init_args, sizeof(init_args));
        cmd->close();
        ctx.device->executeCommandList(cmd);
        ctx.device->waitForIdle();
    }

    v.cs_emit = create_dual_shader(ctx, nvrhi::ShaderType::Compute, "cs_gpu_vfx_emit", g_gpu_vfx_emit_cs, sizeof(g_gpu_vfx_emit_cs), g_gpu_vfx_emit_cs_spv, sizeof(g_gpu_vfx_emit_cs_spv));
    v.cs_sim  = create_dual_shader(ctx, nvrhi::ShaderType::Compute, "cs_gpu_vfx_sim",  g_gpu_vfx_sim_cs,  sizeof(g_gpu_vfx_sim_cs),  g_gpu_vfx_sim_cs_spv,  sizeof(g_gpu_vfx_sim_cs_spv));
    v.vs_draw = create_dual_shader(ctx, nvrhi::ShaderType::Vertex,  "vs_gpu_vfx_draw", g_gpu_vfx_draw_vs, sizeof(g_gpu_vfx_draw_vs), g_gpu_vfx_draw_vs_spv, sizeof(g_gpu_vfx_draw_vs_spv));
    v.fs_draw = create_dual_shader(ctx, nvrhi::ShaderType::Pixel,   "fs_gpu_vfx_draw", g_gpu_vfx_draw_fs, sizeof(g_gpu_vfx_draw_fs), g_gpu_vfx_draw_fs_spv, sizeof(g_gpu_vfx_draw_fs_spv));
    if (!v.cs_emit || !v.cs_sim || !v.vs_draw || !v.fs_draw) {
        sc.gpu_vfx.reset();
        return false;
    }

    // Emit layout + binding set + PSO
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0))
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(1))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(2));
        v.bl_emit = ctx.device->createBindingLayout(ld);
        v.bs_emit = ctx.device->createBindingSet(
            nvrhi::BindingSetDesc()
                .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
                .addItem(nvrhi::BindingSetItem::ConstantBuffer(1, v.params_cb))
                .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, v.emitters_buf))
                .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, v.particles_buf))
                .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(2, v.counters_buf)),
            v.bl_emit);
    }

    // Sim layout (binding set rebuilt in rebuild_gpu_vfx_resolution_bindings)
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0))
          .addItem(nvrhi::BindingLayoutItem::ConstantBuffer(1))
          .addItem(nvrhi::BindingLayoutItem::Texture_SRV(1))
          .addItem(nvrhi::BindingLayoutItem::Texture_SRV(2))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(1))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(3));
        v.bl_sim = ctx.device->createBindingLayout(ld);
    }

    // Draw layout + binding set + parallel Graphics/Compute PSO creation (Phase 25)
    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::AllGraphics;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(3))
          .addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(4));
        v.bl_draw = ctx.device->createBindingLayout(ld);
        v.bs_draw = ctx.device->createBindingSet(
            nvrhi::BindingSetDesc()
                .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
                .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(3, v.particles_buf))
                .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(4, v.alive_idx_buf)),
            v.bl_draw);

        nvrhi::GraphicsPipelineDesc gpd;
        gpd.VS = v.vs_draw;
        gpd.PS = v.fs_draw;
        gpd.primType = nvrhi::PrimitiveType::TriangleList;
        gpd.bindingLayouts = { v.bl_draw };
        gpd.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
        gpd.renderState.depthStencilState.depthTestEnable = true;
        gpd.renderState.depthStencilState.depthWriteEnable = false;
        gpd.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::LessOrEqual;
        gpd.renderState.blendState.targets[0]
            .enableBlend()
            .setSrcBlend(nvrhi::BlendFactor::One)
            .setDestBlend(nvrhi::BlendFactor::One)
            .setBlendOp(nvrhi::BlendOp::Add)
            .setSrcBlendAlpha(nvrhi::BlendFactor::One)
            .setDestBlendAlpha(nvrhi::BlendFactor::One)
            .setBlendOpAlpha(nvrhi::BlendOp::Add);
        gpd.renderState.blendState.targets[1]
            .disableBlend()
            .setColorWriteMask(static_cast<nvrhi::ColorMask>(0));
        gpd.renderState.blendState.targets[2]
            .enableBlend()
            .setSrcBlend(nvrhi::BlendFactor::One)
            .setDestBlend(nvrhi::BlendFactor::One)
            .setBlendOp(nvrhi::BlendOp::Max)
            .setSrcBlendAlpha(nvrhi::BlendFactor::One)
            .setDestBlendAlpha(nvrhi::BlendFactor::One)
            .setBlendOpAlpha(nvrhi::BlendOp::Max);
        gpd.renderState.blendState.targets[3]
            .disableBlend()
            .setColorWriteMask(static_cast<nvrhi::ColorMask>(0));
        const auto &hdr_fbi = sc.hdr_fb->getFramebufferInfo();
        ParallelPsoBatch vfx_pso;
        vfx_pso.reserve(3u);
        vfx_pso.add([&ctx, &v]() {
            v.pso_emit = ctx.device->createComputePipeline(
                nvrhi::ComputePipelineDesc().setComputeShader(v.cs_emit).addBindingLayout(v.bl_emit));
        });
        vfx_pso.add([&ctx, &v]() {
            v.pso_sim = ctx.device->createComputePipeline(
                nvrhi::ComputePipelineDesc().setComputeShader(v.cs_sim).addBindingLayout(v.bl_sim));
        });
        vfx_pso.add([&ctx, &v, gpd, hdr_fbi]() {
            v.pso_draw = ctx.device->createGraphicsPipeline(gpd, hdr_fbi);
        });
        vfx_pso.run(ctx.caps.backend_id == TR_RHI_BACKEND_D3D12);
    }

    if (!v.pso_emit || !v.pso_sim || !v.pso_draw || !v.bs_emit || !v.bs_draw) {
        sc.gpu_vfx.reset();
        return false;
    }
    if (!rebuild_gpu_vfx_resolution_bindings(ctx)) {
        sc.gpu_vfx.reset();
        return false;
    }
    sc.phase5_stats.gpu_vfx_capacity = v.capacity;
    return true;
}

void shutdown_gpu_vfx_system(RhiContext &ctx) {
    if (!ctx.scene) return;
    ctx.scene->gpu_vfx.reset();
}

bool rebuild_gpu_vfx_resolution_bindings(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->gpu_vfx) return true;
    auto &sc = *ctx.scene;
    auto &v = *sc.gpu_vfx;
    if (!v.bl_sim || !sc.linear_depth_tex || !sc.gbuf_nrm_tex) return true;
    v.bs_sim = ctx.device->createBindingSet(
        nvrhi::BindingSetDesc()
            .addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb))
            .addItem(nvrhi::BindingSetItem::ConstantBuffer(1, v.params_cb))
            .addItem(nvrhi::BindingSetItem::Texture_SRV(1, sc.linear_depth_tex))
            .addItem(nvrhi::BindingSetItem::Texture_SRV(2, sc.gbuf_nrm_tex))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, v.particles_buf))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(1, v.alive_idx_buf))
            .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(3, v.draw_args_buf)),
        v.bl_sim);
    return v.bs_sim != nullptr;
}

void set_gpu_vfx_emitters(RhiContext &ctx, const TrRhiGpuVfxEmitter *emitters, size_t count, float dt_sec, bool reset) {
    if (!ctx.scene || !ctx.scene->gpu_vfx) return;
    auto &v = *ctx.scene->gpu_vfx;
    if (dt_sec > 0.0001f && dt_sec < 0.25f) {
        v.pending_dt = dt_sec;
    }
    if (reset) {
        v.reset_pending = true;
        v.active_high_water = 0u;
    }
    const size_t n = (emitters && count > 0u) ? std::min<size_t>(count, TR_RHI_MAX_GPU_VFX_EMITTERS) : 0u;
    v.staged_emitters.resize(n);
    if (n > 0u) {
        std::memcpy(v.staged_emitters.data(), emitters, n * sizeof(TrRhiGpuVfxEmitter));
    }
    v.emitters_dirty = true;
}

void encode_gpu_vfx_sim_pass(RhiContext &ctx, nvrhi::ICommandList *cmd, bool reset_sim) {
    if (!ctx.scene || !ctx.scene->gpu_vfx || !cmd) return;
    auto &sc = *ctx.scene;
    auto &v = *sc.gpu_vfx;
    if (sc.phase5_cfg.gpu_vfx_enabled == 0u || !v.bs_sim || !v.pso_sim || !v.pso_emit) {
        sc.phase5_stats.gpu_vfx_active = 0u;
        sc.phase5_stats.gpu_vfx_emitters = 0u;
        return;
    }

    const bool do_reset = reset_sim || v.reset_pending;
    const uint32_t em_n = static_cast<uint32_t>(std::min<size_t>(v.staged_emitters.size(), TR_RHI_MAX_GPU_VFX_EMITTERS));
    uint32_t burst_sum = 0u;
    if (em_n > 0u) {
        for (uint32_t i = 0u; i < em_n; ++i) {
            burst_sum += std::min<uint32_t>(v.staged_emitters[i].burst_count, 256u);
        }
    }
    if (do_reset) {
        uint32_t z4[4] = { 0u, 0u, 0u, 0u };
        cmd->writeBuffer(v.counters_buf, z4, sizeof(z4));
        v.active_high_water = v.capacity; // clear all slots on reset pass
    }

    const uint32_t prev_hw = v.active_high_water;
    const uint32_t next_hw = do_reset ? v.capacity : std::min<uint32_t>(v.capacity, prev_hw + burst_sum);

    // If no particles exist yet and no emitters active, skip all compute work at zero GPU cost
    if (!do_reset && em_n == 0u && prev_hw == 0u) {
        sc.phase5_stats.gpu_vfx_active = 0u;
        sc.phase5_stats.gpu_vfx_emitters = 0u;
        sc.phase5_stats.gpu_vfx_capacity = v.capacity;
        return;
    }

    if (v.emitters_dirty && em_n > 0u) {
        cmd->writeBuffer(v.emitters_buf, v.staged_emitters.data(), static_cast<size_t>(em_n) * sizeof(TrRhiGpuVfxEmitter));
        v.emitters_dirty = false;
    }

    GpuVfxParamsCpu p = {};
    p.emitter_count    = do_reset ? 0u : em_n;
    p.max_particles    = v.capacity;
    p.active_sim_count = next_hw;
    p.frame_seed       = ++v.frame_seed;
    p.dt_sec           = std::clamp(v.pending_dt, 0.001f, 0.05f);
    p.time_sec         = sc.prev_time_sec;
    p.gravity_y        = -18.0f;
    p.reset_flag       = do_reset ? 1u : 0u;
    cmd->writeBuffer(v.params_cb, &p, sizeof(p));

    // Reset indirect draw instance_count to 0 before sim compaction
    GpuDrawArgsCpu zero_args = { 6u, 0u, 0u, 0u };
    cmd->writeBuffer(v.draw_args_buf, &zero_args, sizeof(zero_args));

    // 1. Spawn burst particles from emitters
    if (!do_reset && em_n > 0u && burst_sum > 0u) {
        nvrhi::ComputeState cs;
        cs.pipeline = v.pso_emit;
        cs.bindings = { v.bs_emit };
        cmd->setComputeState(cs);
        cmd->dispatch(em_n, 1u, 1u);
        v.spawned_total += burst_sum;
    }

    // 2. Integrate, collide against linear depth + G-buffer normal, and compact visible indices
    if (next_hw > 0u) {
        nvrhi::ComputeState cs;
        cs.pipeline = v.pso_sim;
        cs.bindings = { v.bs_sim };
        cmd->setComputeState(cs);
        cmd->dispatch((next_hw + 63u) / 64u, 1u, 1u);
    }

    if (do_reset) {
        v.reset_pending = false;
        v.active_high_water = 0u;
    } else {
        v.active_high_water = next_hw;
    }
    // Single-frame burst semantics: emitters persist until caller replaces or clears them
    sc.phase5_stats.gpu_vfx_active        = (v.active_high_water > 0u || em_n > 0u) ? 1u : 0u;
    sc.phase5_stats.gpu_vfx_emitters      = em_n;
    sc.phase5_stats.gpu_vfx_capacity      = v.capacity;
    sc.phase5_stats.gpu_vfx_spawned_total = v.spawned_total;
}

void encode_gpu_vfx_draw_pass(RhiContext &ctx, nvrhi::ICommandList *cmd, const nvrhi::Viewport &vp, uint32_t &io_draws) {
    if (!ctx.scene || !ctx.scene->gpu_vfx || !cmd) return;
    auto &sc = *ctx.scene;
    auto &v = *sc.gpu_vfx;
    if (sc.phase5_cfg.gpu_vfx_enabled == 0u || v.active_high_water == 0u || !v.pso_draw || !v.bs_draw) return;

    nvrhi::GraphicsState gs;
    gs.pipeline = v.pso_draw;
    gs.framebuffer = sc.hdr_fb;
    gs.viewport.addViewportAndScissorRect(vp);
    gs.bindings = { v.bs_draw };
    gs.indirectParams = v.draw_args_buf;
    cmd->setGraphicsState(gs);
    cmd->drawIndirect(0u, 1u);
    ++io_draws;
}

} // namespace threert_rhi

extern "C" {

uint32_t tr_rhi_set_gpu_vfx_emitters(
    uint64_t handle,
    const TrRhiGpuVfxEmitter *emitters,
    size_t count,
    float dt_sec,
    uint32_t reset)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    threert_rhi::set_gpu_vfx_emitters(*ctx, emitters, count, dt_sec, reset != 0u);
    return 1u;
}

} // extern "C"
