// Three-Rattle Native RHI — Phase 23 GPU Compute Procedural Ground Clutter & Foliage Scatterer
// Scatters up to 8 layers x 4,096 instances (= 32,768 GPU-generated 3D tufts/ferns/shrubs/scree/pebbles)
// in <0.1 ms GPU using the Virtual Terrain Clipmap (height/normal/soil RGB) + suitability mask,
// drawing directly via DrawIndexedIndirect into Pass 3a Opaque PBR with full wind, trampling & backlit SSS.
// Strictly game-agnostic; dual DXIL + Vulkan 1.3 SPIR-V SM 6.6.
#include "rhi_internal.h"

#include "g_flora_scatter_cs_dxil.h"
#include "g_flora_scatter_cs_spv.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace threert_rhi {

namespace {

constexpr uint32_t kFloraGridDim = 160u;

struct alignas(16) GpuFloraLayerShader {
    uint32_t mesh_slot;
    uint32_t mask_channel;
    uint32_t seed;
    uint32_t flags;
    float    spacing;
    float    density;
    float    min_grade;
    float    max_grade;
    float    scale_min;
    float    scale_max;
    float    width_gain;
    float    max_dist;
    float    base_rgb[3];
    float    tint_mix;
    float    water_level;
    float    water_margin;
    float    min_dist;
    float    mask_threshold;
};
static_assert(sizeof(GpuFloraLayerShader) == sizeof(TrRhiGpuFloraLayer), "GpuFloraLayerShader size mismatch");

struct alignas(16) GpuFloraCBCpu {
    float               frustum[6][4];
    float               focus_params[4];
    float               mask_bounds[4];
    float               vt_near[4];
    float               vt_far[4];
    uint32_t            meta[4];
    GpuFloraLayerShader layers[TR_RHI_GPU_FLORA_MAX_LAYERS];
};
static_assert(sizeof(GpuFloraCBCpu) == 816u, "GpuFloraCBCpu size mismatch");

struct alignas(16) FloraScatterPushCpu {
    uint32_t layer_idx;
    uint32_t index_count;
    uint32_t first_index;
    int32_t  base_vertex;
};
static_assert(sizeof(FloraScatterPushCpu) == 16u, "FloraScatterPushCpu size mismatch");

struct DrawIndexedIndirectArgsCpu {
    uint32_t indexCount;
    uint32_t instanceCount;
    uint32_t startIndexLocation;
    int32_t  baseVertexLocation;
    uint32_t startInstanceLocation;
};
static_assert(sizeof(DrawIndexedIndirectArgsCpu) == 20u, "DrawIndexedIndirectArgsCpu size mismatch");

inline void extract_frustum_planes_col(const float vp[16], uint32_t width, uint32_t height, float planes[6][4]) {
    auto row = [&](int r, float out[4]) {
        out[0] = vp[0 + r];
        out[1] = vp[4 + r];
        out[2] = vp[8 + r];
        out[3] = vp[12 + r];
    };
    float r0[4], r1[4], r2[4], r3[4];
    row(0, r0); row(1, r1); row(2, r2); row(3, r3);
    // Expand the four sides by one render pixel, enclosing every subpixel jitter.
    const float sx = float(width) / (float(width) + 2.0f);
    const float sy = float(height) / (float(height) + 2.0f);
    for (int i = 0; i < 4; ++i) { r0[i] *= sx; r1[i] *= sy; }
    auto set_p = [&](int idx, float a, float b, float c, float d) {
        const float l = std::sqrt(a * a + b * b + c * c);
        const float inv = (l > 1e-6f) ? (1.0f / l) : 1.0f;
        planes[idx][0] = a * inv;
        planes[idx][1] = b * inv;
        planes[idx][2] = c * inv;
        planes[idx][3] = d * inv;
    };
    set_p(0, r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]); // Left
    set_p(1, r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]); // Right
    set_p(2, r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]); // Bottom
    set_p(3, r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]); // Top
    set_p(4, r2[0],         r2[1],         r2[2],         r2[3]);         // Near (DX [0,1])
    set_p(5, r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]); // Far
}

} // namespace

struct GpuFloraState {
    TrRhiGpuFloraConfig cfg = {};
    TrRhiGpuFloraLayer  layers[TR_RHI_GPU_FLORA_MAX_LAYERS] = {};
    uint32_t            active_layer_count = 0u;
    bool                has_mask = false;
    uint32_t            mask_w = 1u;
    uint32_t            mask_h = 1u;
    bool                bs_scatter_dirty = true;
    bool                has_scattered_valid = false;
    bool                dirty_scatter = true;
    uint32_t            last_vt_bakes = 0u;
    float               last_vp[16] = {};
    float               last_focus_x = 0.0f, last_focus_z = 0.0f;
    uint32_t            last_width = 0u, last_height = 0u;
    uint64_t            last_mesh_epoch = 0u;
    uint32_t            last_instances_readback = 0u;

    nvrhi::BufferHandle  flora_cb;
    nvrhi::BufferHandle  instance_buf;     // 32,768 x InstanceData (96B)
    nvrhi::BufferHandle  prev_mats_buf;    // 32,768 x Mat4Cols (64B)
    nvrhi::BufferHandle  indirect_buf;     // 8 x DrawIndexedIndirectArgs (20B)
    nvrhi::TextureHandle mask_tex;         // RGBA8_UNORM suitability & exclusion mask
    nvrhi::BufferHandle  count_staging[2]; // Non-blocking telemetry readback
    nvrhi::EventQueryHandle count_event[2];
    bool                 count_in_flight[2] = { false, false };
    uint32_t             count_write_idx = 0u;
    int                  count_pending_slot = -1;

    nvrhi::ShaderHandle          cs_scatter;
    nvrhi::BindingLayoutHandle   bl_scatter;
    nvrhi::BindingSetHandle      bs_scatter;
    nvrhi::ComputePipelineHandle pso_scatter;
};

void GpuFloraDeleter::operator()(GpuFloraState *p) const {
    delete p;
}

static bool rebuild_flora_scatter_bs(RhiContext &ctx, GpuFloraState &fl) {
    auto &sc = *ctx.scene;
    if (!fl.bl_scatter || !fl.flora_cb || !fl.mask_tex || !sc.foliage_stamp_tex[0]) return false;
    nvrhi::BindingSetDesc bd;
    bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, fl.flora_cb));
    bd.addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(FloraScatterPushCpu)));
    bd.addItem(nvrhi::BindingSetItem::Texture_SRV(0, get_terrain_vt_albedo_tex(sc)));
    bd.addItem(nvrhi::BindingSetItem::Texture_SRV(1, get_terrain_vt_geom_tex(sc)));
    bd.addItem(nvrhi::BindingSetItem::Texture_SRV(2, fl.mask_tex));
    bd.addItem(nvrhi::BindingSetItem::Texture_SRV(3, sc.foliage_stamp_tex[0]));
    bd.addItem(nvrhi::BindingSetItem::Sampler(0, sc.pbr_clamp_sampler));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, fl.instance_buf));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(1, fl.prev_mats_buf));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(2, fl.indirect_buf));
    fl.bs_scatter = ctx.device->createBindingSet(bd, fl.bl_scatter);
    fl.bs_scatter_dirty = false;
    return fl.bs_scatter != nullptr;
}

bool init_gpu_flora_system(RhiContext &ctx) {
    if (!ctx.scene || !ctx.device) return false;
    auto &sc = *ctx.scene;
    auto fl = std::unique_ptr<GpuFloraState, GpuFloraDeleter>(new GpuFloraState());

    {
        nvrhi::BufferDesc cbd;
        cbd.byteSize = sizeof(GpuFloraCBCpu);
        cbd.isConstantBuffer = true;
        cbd.enableAutomaticStateTracking(nvrhi::ResourceStates::ConstantBuffer);
        cbd.debugName = "Phase23_GpuFloraCB";
        fl->flora_cb = ctx.device->createBuffer(cbd);

        nvrhi::BufferDesc ibd;
        ibd.byteSize = static_cast<uint64_t>(TR_RHI_GPU_FLORA_MAX_INSTANCES) * sizeof(TrRhiInstance);
        ibd.structStride = sizeof(TrRhiInstance);
        ibd.canHaveUAVs = true;
        ibd.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        ibd.debugName = "Phase23_GpuFloraInstances";
        fl->instance_buf = ctx.device->createBuffer(ibd);

        nvrhi::BufferDesc pbd;
        pbd.byteSize = static_cast<uint64_t>(TR_RHI_GPU_FLORA_MAX_INSTANCES) * 64u;
        pbd.structStride = 64u;
        pbd.canHaveUAVs = true;
        pbd.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        pbd.debugName = "Phase23_GpuFloraPrevMats";
        fl->prev_mats_buf = ctx.device->createBuffer(pbd);

        nvrhi::BufferDesc argd;
        argd.byteSize = static_cast<uint64_t>(TR_RHI_GPU_FLORA_MAX_LAYERS) * sizeof(DrawIndexedIndirectArgsCpu);
        argd.structStride = sizeof(DrawIndexedIndirectArgsCpu);
        argd.canHaveUAVs = true;
        argd.isDrawIndirectArgs = true;
        argd.enableAutomaticStateTracking(nvrhi::ResourceStates::IndirectArgument);
        argd.debugName = "Phase23_GpuFloraIndirectArgs";
        fl->indirect_buf = ctx.device->createBuffer(argd);

        for (int s = 0; s < 2; ++s) {
            nvrhi::BufferDesc stg;
            stg.byteSize = argd.byteSize;
            stg.cpuAccess = nvrhi::CpuAccessMode::Read;
            stg.enableAutomaticStateTracking(nvrhi::ResourceStates::CopyDest);
            stg.debugName = "Phase23_GpuFloraCountStaging";
            fl->count_staging[s] = ctx.device->createBuffer(stg);
            fl->count_event[s] = ctx.device->createEventQuery();
        }

        nvrhi::TextureDesc md;
        md.width = 1u;
        md.height = 1u;
        md.format = nvrhi::Format::RGBA8_UNORM;
        md.isShaderResource = true;
        md.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        md.debugName = "Phase23_GpuFloraMaskDefault";
        fl->mask_tex = ctx.device->createTexture(md);

        if (!fl->flora_cb || !fl->instance_buf || !fl->prev_mats_buf || !fl->indirect_buf || !fl->mask_tex) return false;
    }

    // Initialize default 1x1 white mask
    {
        const uint8_t white[4] = { 255u, 255u, 255u, 255u };
        auto *ucmd = begin_upload_cmd(ctx);
        ucmd->writeTexture(fl->mask_tex, 0u, 0u, white, 4u);
        end_upload_cmd(ctx);
    }

    const bool use_spv = (ctx.caps.backend_id == TR_RHI_BACKEND_VULKAN);
    nvrhi::ShaderDesc sd;
    sd.shaderType = nvrhi::ShaderType::Compute;
    sd.entryName  = "cs_flora_scatter";
    fl->cs_scatter = ctx.device->createShader(
        sd,
        use_spv ? static_cast<const void *>(g_flora_scatter_cs_spv) : static_cast<const void *>(g_flora_scatter_cs),
        use_spv ? sizeof(g_flora_scatter_cs_spv) : sizeof(g_flora_scatter_cs));
    if (!fl->cs_scatter) return false;

    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::PushConstants(1, sizeof(FloraScatterPushCpu)));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(2));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(3));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(1));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(2));
        fl->bl_scatter = ctx.device->createBindingLayout(ld);
        if (!fl->bl_scatter) return false;

        nvrhi::ComputePipelineDesc cpd;
        cpd.CS = fl->cs_scatter;
        cpd.bindingLayouts = { fl->bl_scatter };
        fl->pso_scatter = ctx.device->createComputePipeline(cpd);
        if (!fl->pso_scatter) return false;
    }

    if (!rebuild_flora_scatter_bs(ctx, *fl)) return false;

    sc.gpu_flora = std::move(fl);
    return true;
}

void shutdown_gpu_flora_system(RhiContext &ctx) {
    if (!ctx.scene) return;
    ctx.scene->gpu_flora.reset();
}

nvrhi::IBuffer *get_gpu_flora_instance_buf(const SceneState &sc) {
    return (sc.gpu_flora && sc.gpu_flora->instance_buf) ? sc.gpu_flora->instance_buf.Get() : sc.instance_buf.Get();
}

nvrhi::IBuffer *get_gpu_flora_prev_mats_buf(const SceneState &sc) {
    return (sc.gpu_flora && sc.gpu_flora->prev_mats_buf) ? sc.gpu_flora->prev_mats_buf.Get() : sc.prev_instance_buf.Get();
}

void encode_phase23_gpu_flora_scatter(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    const GpuSceneParamsV2 &sp)
{
    if (!ctx.scene || !cmd) return;
    auto &sc = *ctx.scene;
    sc.phase23_stats.gpu_flora_active = 0u;
    sc.phase23_stats.gpu_flora_layers = 0u;
    if (!sc.gpu_flora || sc.phase23_cfg.gpu_flora_enabled == 0u || sc.phase23_stats.vt_active == 0u) {
        if (sc.gpu_flora) sc.gpu_flora->has_scattered_valid = false;
        sc.phase23_stats.gpu_flora_instances = 0u;
        return;
    }
    auto &fl = *sc.gpu_flora;
    if (fl.cfg.enabled == 0u || fl.active_layer_count == 0u) {
        fl.has_scattered_valid = false;
        sc.phase23_stats.gpu_flora_instances = 0u;
        return;
    }
    if ((sp.base.feature_flags & (TR_RHI_FEAT_SPACE_SKY | TR_RHI_FEAT_STUDIO_SKY | TR_RHI_FEAT_GALAXY_SKY)) != 0u) {
        fl.has_scattered_valid = false;
        sc.phase23_stats.gpu_flora_instances = 0u;
        return;
    }
    if (fl.bs_scatter_dirty) {
        if (!rebuild_flora_scatter_bs(ctx, fl)) return;
    }

    // Non-blocking poll of prior indirect-count telemetry readback
    for (int s = 0; s < 2; ++s) {
        if (fl.count_in_flight[s] && fl.count_event[s] && ctx.device->pollEventQuery(fl.count_event[s])) {
            const auto *args = static_cast<const DrawIndexedIndirectArgsCpu *>(
                ctx.device->mapBuffer(fl.count_staging[s], nvrhi::CpuAccessMode::Read));
            if (args) {
                uint32_t sum = 0u;
                const uint32_t lim = std::min<uint32_t>(fl.active_layer_count, TR_RHI_GPU_FLORA_MAX_LAYERS);
                for (uint32_t i = 0u; i < lim; ++i) {
                    sum += std::min<uint32_t>(args[i].instanceCount, TR_RHI_GPU_FLORA_LAYER_CAP);
                }
                ctx.device->unmapBuffer(fl.count_staging[s]);
                fl.last_instances_readback = sum;
            }
            fl.count_in_flight[s] = false;
        }
    }

    // Zero-cost steady-state cache: if camera view-proj, VT clipmap & flora config/mask haven't changed,
    // reuse GPU instance_buf + indirect_buf with 0.000 ms compute & 0 buffer writes!
    float fx = 0.0f, fz = 0.0f;
    get_terrain_vt_focus(sc, fx, fz);
    const bool cam_unchanged = fl.has_scattered_valid && !fl.dirty_scatter &&
        sc.phase23_stats.vt_bakes_total == fl.last_vt_bakes && sc.mesh_meta_epoch == fl.last_mesh_epoch &&
        sc.render_w == fl.last_width && sc.render_h == fl.last_height &&
        fx == fl.last_focus_x && fz == fl.last_focus_z &&
        std::memcmp(sp.unjittered_vp, fl.last_vp, sizeof(fl.last_vp)) == 0;
    if (cam_unchanged) {
        sc.phase23_stats.gpu_flora_active = 1u;
        sc.phase23_stats.gpu_flora_layers = fl.active_layer_count;
        sc.phase23_stats.gpu_flora_pass_us = 0u;
        sc.phase23_stats.gpu_flora_instances = fl.last_instances_readback;
        return;
    }

    const uint64_t t0 = now_us();

    // Prepare DrawIndexedIndirectArgs with real mesh index/vertex offsets and 0 instanceCount
    DrawIndexedIndirectArgsCpu init_args[TR_RHI_GPU_FLORA_MAX_LAYERS] = {};
    uint32_t runnable_layers = 0u;
    for (uint32_t li = 0u; li < fl.active_layer_count && li < TR_RHI_GPU_FLORA_MAX_LAYERS; ++li) {
        const auto &L = fl.layers[li];
        if ((L.flags & TR_RHI_FLORA_FLAG_ACTIVE) == 0u || L.mesh_slot == 0u || L.mesh_slot >= sc.meshes.size()) continue;
        const auto &ms = sc.meshes[L.mesh_slot];
        if (!ms.loaded || ms.index_count == 0u || ms.mesh_kind == 1u) continue;
        init_args[li].indexCount = ms.index_count;
        init_args[li].instanceCount = 0u;
        init_args[li].startIndexLocation = ms.first_index;
        init_args[li].baseVertexLocation = static_cast<int32_t>(ms.base_vertex);
        init_args[li].startInstanceLocation = 0u;
        ++runnable_layers;
    }
    if (runnable_layers == 0u) {
        fl.has_scattered_valid = false;
        sc.phase23_stats.gpu_flora_instances = 0u;
        return;
    }

    GpuFloraCBCpu cb = {};
    extract_frustum_planes_col(sp.unjittered_vp, sc.render_w, sc.render_h, cb.frustum);
    cb.focus_params[0] = fx;
    cb.focus_params[1] = fz;
    cb.focus_params[2] = std::clamp(fl.cfg.global_density_scale > 0.01f ? fl.cfg.global_density_scale : 1.0f, 0.15f, 1.5f);
    cb.focus_params[3] = fl.cfg.water_level;

    cb.mask_bounds[0] = fl.cfg.world_min_x;
    cb.mask_bounds[1] = fl.cfg.world_min_z;
    cb.mask_bounds[2] = (fl.cfg.world_span > 1.0f) ? (1.0f / fl.cfg.world_span) : 0.0f;
    cb.mask_bounds[3] = fl.has_mask ? 1.0f : 0.0f;

    std::memcpy(cb.vt_near, sp.phase23_vt_near, 4u * sizeof(float));
    std::memcpy(cb.vt_far,  sp.phase23_vt_far,  4u * sizeof(float));
    cb.meta[0] = fl.active_layer_count;
    cb.meta[1] = kFloraGridDim;
    cb.meta[2] = TR_RHI_GPU_FLORA_LAYER_CAP;
    cb.meta[3] = static_cast<uint32_t>(sc.frame_index & 0xFFFFFFFFu);
    std::memcpy(cb.layers, fl.layers, sizeof(cb.layers));

    cmd->writeBuffer(fl.flora_cb, &cb, sizeof(cb));
    cmd->writeBuffer(fl.indirect_buf, init_args, sizeof(init_args));

    nvrhi::ComputeState cs;
    cs.pipeline = fl.pso_scatter;
    cs.bindings = { fl.bs_scatter };
    cmd->setComputeState(cs);

    const uint32_t groups = (kFloraGridDim + 7u) / 8u;
    for (uint32_t li = 0u; li < fl.active_layer_count && li < TR_RHI_GPU_FLORA_MAX_LAYERS; ++li) {
        if (init_args[li].indexCount == 0u) continue;
        FloraScatterPushCpu push = {};
        push.layer_idx   = li;
        push.index_count = init_args[li].indexCount;
        push.first_index = init_args[li].startIndexLocation;
        push.base_vertex = init_args[li].baseVertexLocation;
        cmd->setPushConstants(&push, sizeof(push));
        cmd->dispatch(groups, groups, 1u);
    }

    // Periodic non-blocking readback (every 8th frame) for live telemetry without stalls
    if ((sc.frame_index & 7u) == 0u && fl.count_pending_slot < 0) {
        const uint32_t slot = fl.count_write_idx & 1u;
        if (!fl.count_in_flight[slot] && fl.count_staging[slot] && fl.count_event[slot]) {
            cmd->copyBuffer(fl.count_staging[slot], 0u, fl.indirect_buf, 0u, sizeof(init_args));
            fl.count_pending_slot = static_cast<int>(slot);
        }
    }

    fl.has_scattered_valid = true;
    fl.dirty_scatter = false;
    fl.last_vt_bakes = sc.phase23_stats.vt_bakes_total;
    fl.last_mesh_epoch = sc.mesh_meta_epoch;
    fl.last_width = sc.render_w;
    fl.last_height = sc.render_h;
    fl.last_focus_x = fx;
    fl.last_focus_z = fz;
    std::memcpy(fl.last_vp, sp.unjittered_vp, sizeof(fl.last_vp));
    sc.phase23_stats.gpu_flora_active = 1u;
    sc.phase23_stats.gpu_flora_layers = runnable_layers;
    sc.phase23_stats.gpu_flora_pass_us = static_cast<uint32_t>(std::min<uint64_t>(now_us() - t0, 0xFFFFFFFFull));
    sc.phase23_stats.gpu_flora_instances = fl.last_instances_readback;
}

void mark_gpu_flora_readback_event(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->gpu_flora) return;
    auto &fl = *ctx.scene->gpu_flora;
    if (fl.count_pending_slot >= 0) {
        const uint32_t slot = static_cast<uint32_t>(fl.count_pending_slot) & 1u;
        if (fl.count_event[slot]) {
            ctx.device->resetEventQuery(fl.count_event[slot]);
            ctx.device->setEventQuery(fl.count_event[slot], nvrhi::CommandQueue::Graphics);
            fl.count_in_flight[slot] = true;
            fl.count_write_idx = slot ^ 1u;
        }
        fl.count_pending_slot = -1;
    }
}

void encode_phase23_gpu_flora_draw(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    const nvrhi::Viewport &vp,
    bool use_vrs,
    uint32_t &io_draws)
{
    if (!ctx.scene || !cmd) return;
    auto &sc = *ctx.scene;
    if (!sc.gpu_flora || !sc.gpu_flora->has_scattered_valid || !sc.bs_flora_draw) return;
    auto &fl = *sc.gpu_flora;

    nvrhi::IGraphicsPipeline *last_pipe = nullptr;
    nvrhi::IBuffer *last_vb = nullptr;
    for (uint32_t li = 0u; li < fl.active_layer_count && li < TR_RHI_GPU_FLORA_MAX_LAYERS; ++li) {
        const auto &L = fl.layers[li];
        if ((L.flags & TR_RHI_FLORA_FLAG_ACTIVE) == 0u || L.mesh_slot == 0u || L.mesh_slot >= sc.meshes.size()) continue;
        const auto &ms = sc.meshes[L.mesh_slot];
        if (!ms.loaded || ms.index_count == 0u || ms.mesh_kind == 1u) continue;

        nvrhi::IGraphicsPipeline *pipe = (use_foliage_shader(ms) && sc.pso_pbr_foliage) ? sc.pso_pbr_foliage.Get()
                                      : (ms.mesh_kind == 2u) ? sc.pso_pbr_ext.Get() : sc.pso_pbr.Get();
        nvrhi::IBuffer *vb = (ms.mesh_kind == 2u) ? sc.mega_vb_pbr.buf.Get() : sc.mega_vb_rigid.buf.Get();
        if (!pipe || !vb) continue;

        if (pipe != last_pipe || vb != last_vb) {
            nvrhi::GraphicsState gs;
            gs.pipeline = pipe;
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
            gs.viewport.addViewportAndScissorRect(vp);
            gs.bindings = { sc.bs_flora_draw, sc.bindless_table };
            gs.vertexBuffers = { { vb, 0u, 0u } };
            gs.indexBuffer = { sc.mega_ib.buf, nvrhi::Format::R32_UINT, 0u };
            gs.indirectParams = fl.indirect_buf;
            cmd->setGraphicsState(gs);
            last_pipe = pipe;
            last_vb = vb;
        }
        const uint32_t packed_push = 0x80000000u | ((li & 0x7Fu) << 16u) | (L.mesh_slot & 0xFFFFu);
        cmd->setPushConstants(&packed_push, sizeof(packed_push));
        cmd->drawIndexedIndirect(li * sizeof(DrawIndexedIndirectArgsCpu), 1u);
        ++io_draws;
    }
}

} // namespace threert_rhi

extern "C" {

uint32_t tr_rhi_configure_phase23(uint64_t handle, const TrRhiPhase23Config *cfg) {
    if (!handle || !cfg) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    ctx->scene->phase23_cfg = *cfg;
    if (cfg->vt_enabled == 0u) {
        threert_rhi::invalidate_terrain_vt(*ctx);
    }
    return 1u;
}

uint32_t tr_rhi_phase23_stats(uint64_t handle, TrRhiPhase23Stats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    *stats_out = ctx->scene->phase23_stats;
    return 1u;
}

uint32_t tr_rhi_set_gpu_flora(
    uint64_t handle,
    const TrRhiGpuFloraConfig *cfg,
    const TrRhiGpuFloraLayer *layers)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->gpu_flora) return 0u;
    auto &fl = *ctx->scene->gpu_flora;
    if (!cfg) {
        fl.cfg = {};
        fl.active_layer_count = 0u;
        std::memset(fl.layers, 0, sizeof(fl.layers));
        fl.has_scattered_valid = false;
        fl.last_instances_readback = 0u;
        fl.has_mask = false;
        ctx->scene->phase23_stats.gpu_flora_active = 0u;
        ctx->scene->phase23_stats.gpu_flora_layers = 0u;
        ctx->scene->phase23_stats.gpu_flora_instances = 0u;
        return 1u;
    }
    fl.cfg = *cfg;
    const uint32_t n = std::min<uint32_t>(cfg->layer_count, TR_RHI_GPU_FLORA_MAX_LAYERS);
    fl.active_layer_count = (cfg->enabled != 0u) ? n : 0u;
    std::memset(fl.layers, 0, sizeof(fl.layers));
    if (layers && n > 0u) {
        std::memcpy(fl.layers, layers, static_cast<size_t>(n) * sizeof(TrRhiGpuFloraLayer));
    }
    if (cfg->enabled == 0u || n == 0u) {
        fl.has_scattered_valid = false;
        fl.last_instances_readback = 0u;
        ctx->scene->phase23_stats.gpu_flora_active = 0u;
        ctx->scene->phase23_stats.gpu_flora_layers = 0u;
        ctx->scene->phase23_stats.gpu_flora_instances = 0u;
    }
    fl.dirty_scatter = true;
    return 1u;
}

uint32_t tr_rhi_upload_gpu_flora_mask(
    uint64_t handle,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba8)
{
    if (!handle || !rgba8 || width == 0u || height == 0u || width > 2048u || height > 2048u) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->gpu_flora || !ctx->device) return 0u;
    auto &sc = *ctx->scene;
    auto &fl = *sc.gpu_flora;

    if (!fl.mask_tex || fl.mask_w != width || fl.mask_h != height) {
        if (fl.mask_tex) {
            threert_rhi::DeferredReleaseEntry dre;
            dre.fence_value = threert_rhi::next_retire_fence(*ctx);
            dre.tex = std::move(fl.mask_tex);
            sc.deferred_release.enqueue(std::move(dre));
        }
        nvrhi::TextureDesc md;
        md.width = width;
        md.height = height;
        md.format = nvrhi::Format::RGBA8_UNORM;
        md.isShaderResource = true;
        md.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
        md.debugName = "Phase23_GpuFloraMask";
        fl.mask_tex = ctx->device->createTexture(md);
        if (!fl.mask_tex) return 0u;
        fl.mask_w = width;
        fl.mask_h = height;
        fl.bs_scatter_dirty = true;
    }

    auto *ucmd = threert_rhi::begin_upload_cmd(*ctx);
    ucmd->writeTexture(fl.mask_tex, 0u, 0u, rgba8, static_cast<size_t>(width) * 4u);
    threert_rhi::end_upload_cmd(*ctx);
    fl.has_mask = true;
    fl.dirty_scatter = true;
    return 1u;
}

} // extern "C"
