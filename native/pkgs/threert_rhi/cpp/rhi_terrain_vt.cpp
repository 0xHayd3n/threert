// Three-Rattle Native RHI — Phase 23 GPU 2-Level Virtual Terrain Clipmap Surface Cache
// Rasterizes TR_RHI_PBR_FLAG_TERRAIN_SPLAT PBR meshes top-down into 2 camera-centered clipmap slices
// (Slice 0 = 512u high-res near detail, Slice 1 = 2560u wide battlefield) ONLY when camera focus crosses
// a snap hysteresis threshold or terrain textures/layers change, reducing per-pixel terrain shading from
// ~27 divergent bindless fetches to 2 coherent bilinear clipmap fetches while also feeding GPU Compute Flora
// and ground-skirt contact blending with exact world height, geometric normal, and local soil albedo.
// Strictly game-agnostic; dual DXIL + Vulkan 1.3 SPIR-V SM 6.6.
#include "rhi_internal.h"

#include "g_terrain_vt_bake_vs_dxil.h"
#include "g_terrain_vt_bake_fs_dxil.h"
#include "g_terrain_vt_bake_vs_spv.h"
#include "g_terrain_vt_bake_fs_spv.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace threert_rhi {

namespace {

constexpr uint32_t kVtRes       = 2048u;
constexpr uint32_t kVtSlices    = 2u;
constexpr float    kVtSpan[2]   = { 512.0f, 2560.0f };
constexpr float    kVtSnap[2]   = { 32.0f,  128.0f };
constexpr float    kVtHyst[2]   = { 48.0f,  256.0f };

struct alignas(16) VtBakePushCpu {
    uint32_t draw_mesh_id;
    float    min_x;
    float    min_z;
    float    inv_span;
    float    texel_world;
    uint32_t inst_offset;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(VtBakePushCpu) == 32u, "VtBakePushCpu size mismatch");

inline uint64_t vt_fnv1a(uint64_t h, const void *data, size_t len) {
    const auto *p = static_cast<const uint8_t *>(data);
    for (size_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

inline void compute_camera_ground_focus(const GpuSceneParamsV2 &sp, float &out_x, float &out_z) {
    // Reconstruct camera center view ray from inv_view_proj at NDC (0, 0)
    const float *m = sp.base.inv_view_proj;
    auto mul4 = [&](float x, float y, float z, float w, float o[4]) {
        o[0] = m[0] * x + m[4] * y + m[8]  * z + m[12] * w;
        o[1] = m[1] * x + m[5] * y + m[9]  * z + m[13] * w;
        o[2] = m[2] * x + m[6] * y + m[10] * z + m[14] * w;
        o[3] = m[3] * x + m[7] * y + m[11] * z + m[15] * w;
    };
    float p0[4], p1[4];
    mul4(0.0f, 0.0f, 0.0f, 1.0f, p0);
    mul4(0.0f, 0.0f, 1.0f, 1.0f, p1);
    const float iw0 = (std::fabs(p0[3]) > 1e-6f) ? (1.0f / p0[3]) : 1.0f;
    const float iw1 = (std::fabs(p1[3]) > 1e-6f) ? (1.0f / p1[3]) : 1.0f;
    float dx = p1[0] * iw1 - p0[0] * iw0;
    float dy = p1[1] * iw1 - p0[1] * iw0;
    float dz = p1[2] * iw1 - p0[2] * iw0;
    const float l = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (l > 1e-5f) { dx /= l; dy /= l; dz /= l; }

    const float cx = sp.base.cam_pos[0];
    const float cy = sp.base.cam_pos[1];
    const float cz = sp.base.cam_pos[2];
    if (dy < -0.08f && cy > 2.0f) {
        const float t = std::clamp(cy / (-dy), 0.0f, 640.0f);
        out_x = cx + dx * t;
        out_z = cz + dz * t;
    } else {
        out_x = cx + dx * 120.0f;
        out_z = cz + dz * 120.0f;
    }
    if (!std::isfinite(out_x) || !std::isfinite(out_z)) {
        out_x = cx;
        out_z = cz;
    }
}

} // namespace

struct TerrainVtState {
    nvrhi::TextureHandle albedo_h_tex; // 2048x2048x2 RGBA8_UNORM (RGB=albedo, A=height)
    nvrhi::TextureHandle nrm_rgh_tex;  // 2048x2048x2 RGBA8_UNORM (RG=nrm.xy, B=ao, A=rough)
    nvrhi::TextureHandle geom_tex;     // 2048x2048x2 RGBA16_FLOAT (R=world_y, GB=N_geom.xz, A=valid)
    nvrhi::TextureHandle depth_tex;    // 2048x2048 D32
    nvrhi::FramebufferHandle fb[kVtSlices];

    nvrhi::ShaderHandle vs_bake;
    nvrhi::ShaderHandle fs_bake;
    nvrhi::BindingLayoutHandle bl_bake;
    nvrhi::BindingSetHandle    bs_bake;
    nvrhi::GraphicsPipelineHandle pso_bake;

    // Slice state
    float    center_x[kVtSlices] = { 0.0f, 0.0f };
    float    center_z[kVtSlices] = { 0.0f, 0.0f };
    float    min_x[kVtSlices]    = { -256.0f, -1280.0f };
    float    min_z[kVtSlices]    = { -256.0f, -1280.0f };
    bool     valid[kVtSlices]    = { false, false };
    bool     dirty[kVtSlices]    = { true, true };
    uint64_t last_sig            = 0ull;
    uint32_t last_stream_seq     = 0u;
    bool     stream_rebake_pend  = false;
    uint64_t last_stream_bake_fi = 0ull;
    uint32_t bakes_total         = 0u;
    uint32_t last_bake_us        = 0u;
    float    last_focus_x        = 0.0f;
    float    last_focus_z        = 0.0f;
    std::vector<uint32_t> terrain_mesh_ids;
};

void TerrainVtDeleter::operator()(TerrainVtState *p) const {
    delete p;
}

bool init_terrain_vt_system(RhiContext &ctx) {
    if (!ctx.scene || !ctx.device) return false;
    auto &sc = *ctx.scene;
    auto vt = std::unique_ptr<TerrainVtState, TerrainVtDeleter>(new TerrainVtState());

    {
        nvrhi::TextureDesc td;
        td.width = kVtRes;
        td.height = kVtRes;
        td.arraySize = kVtSlices;
        td.dimension = nvrhi::TextureDimension::Texture2DArray;
        td.isRenderTarget = true;
        td.isShaderResource = true;
        td.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);

        td.format = nvrhi::Format::RGBA8_UNORM;
        td.setClearValue(nvrhi::Color(0.0f, 0.0f, 0.0f, 0.5f));
        td.debugName = "Phase23_TerrainVT_AlbedoHeight";
        vt->albedo_h_tex = ctx.device->createTexture(td);

        td.format = nvrhi::Format::RGBA8_UNORM;
        td.setClearValue(nvrhi::Color(0.5f, 0.5f, 1.0f, 0.85f));
        td.debugName = "Phase23_TerrainVT_NormalRough";
        vt->nrm_rgh_tex = ctx.device->createTexture(td);

        td.format = nvrhi::Format::RGBA16_FLOAT;
        td.setClearValue(nvrhi::Color(0.0f, 0.0f, 0.0f, 0.0f));
        td.debugName = "Phase23_TerrainVT_Geom";
        vt->geom_tex = ctx.device->createTexture(td);

        nvrhi::TextureDesc dd;
        dd.width = kVtRes;
        dd.height = kVtRes;
        dd.format = nvrhi::Format::D32;
        dd.isRenderTarget = true;
        dd.setClearValue(nvrhi::Color(1.0f, 0.0f, 0.0f, 0.0f));
        dd.enableAutomaticStateTracking(nvrhi::ResourceStates::DepthWrite);
        dd.debugName = "Phase23_TerrainVT_Depth";
        vt->depth_tex = ctx.device->createTexture(dd);

        if (!vt->albedo_h_tex || !vt->nrm_rgh_tex || !vt->geom_tex || !vt->depth_tex) return false;
    }

    for (uint32_t s = 0u; s < kVtSlices; ++s) {
        nvrhi::TextureSubresourceSet sub(0u, 1u, s, 1u);
        nvrhi::FramebufferDesc fbd;
        fbd.addColorAttachment(vt->albedo_h_tex, sub)
           .addColorAttachment(vt->nrm_rgh_tex,  sub)
           .addColorAttachment(vt->geom_tex,     sub)
           .setDepthAttachment(vt->depth_tex);
        vt->fb[s] = ctx.device->createFramebuffer(fbd);
        if (!vt->fb[s]) return false;
    }

    const bool use_spv = (ctx.caps.backend_id == TR_RHI_BACKEND_VULKAN);
    auto mk_sh = [&](nvrhi::ShaderType st, const char *entry, const void *dx, size_t dxl, const void *sp, size_t spl) {
        nvrhi::ShaderDesc sd;
        sd.shaderType = st;
        sd.entryName  = entry;
        return ctx.device->createShader(sd, use_spv ? sp : dx, use_spv ? spl : dxl);
    };
    vt->vs_bake = mk_sh(nvrhi::ShaderType::Vertex, "vs_terrain_vt_bake",
        g_terrain_vt_bake_vs, sizeof(g_terrain_vt_bake_vs), g_terrain_vt_bake_vs_spv, sizeof(g_terrain_vt_bake_vs_spv));
    vt->fs_bake = mk_sh(nvrhi::ShaderType::Pixel,  "fs_terrain_vt_bake",
        g_terrain_vt_bake_fs, sizeof(g_terrain_vt_bake_fs), g_terrain_vt_bake_fs_spv, sizeof(g_terrain_vt_bake_fs_spv));
    if (!vt->vs_bake || !vt->fs_bake) return false;

    nvrhi::IBuffer *lcb = get_phase4_lighting_cb(sc);
    if (!lcb || !sc.bl_bindless || !sc.il_pbr_ext) return false;

    {
        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::AllGraphics;
        ld.setRegisterSpaceAndDescriptorSet(0u);
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::PushConstants(1, sizeof(VtBakePushCpu)));
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(2));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(2));
        ld.addItem(nvrhi::BindingLayoutItem::Texture_SRV(3));
        ld.addItem(nvrhi::BindingLayoutItem::Sampler(0));
        vt->bl_bake = ctx.device->createBindingLayout(ld);
        if (!vt->bl_bake) return false;

        nvrhi::BindingSetDesc bd;
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sc.scene_cb));
        bd.addItem(nvrhi::BindingSetItem::PushConstants(1, sizeof(VtBakePushCpu)));
        bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(2, lcb));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sc.instance_buf));
        bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sc.draw_meta_buf));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(2, sc.pbr_albedo_array));
        bd.addItem(nvrhi::BindingSetItem::Texture_SRV(3, sc.pbr_normal_array));
        bd.addItem(nvrhi::BindingSetItem::Sampler(0, sc.pbr_sampler));
        vt->bs_bake = ctx.device->createBindingSet(bd, vt->bl_bake);
        if (!vt->bs_bake) return false;
    }

    {
        nvrhi::GraphicsPipelineDesc gpd;
        gpd.VS = vt->vs_bake;
        gpd.PS = vt->fs_bake;
        gpd.inputLayout = sc.il_pbr_ext;
        gpd.primType = nvrhi::PrimitiveType::TriangleList;
        gpd.bindingLayouts = { vt->bl_bake, sc.bl_bindless };
        gpd.renderState.rasterState.cullMode = nvrhi::RasterCullMode::None;
        gpd.renderState.depthStencilState.depthTestEnable = true;
        gpd.renderState.depthStencilState.depthWriteEnable = true;
        gpd.renderState.depthStencilState.depthFunc = nvrhi::ComparisonFunc::LessOrEqual;
        vt->pso_bake = ctx.device->createGraphicsPipeline(gpd, vt->fb[0]->getFramebufferInfo());
        if (!vt->pso_bake) return false;
    }

    sc.terrain_vt = std::move(vt);
    return true;
}

void shutdown_terrain_vt_system(RhiContext &ctx) {
    if (!ctx.scene) return;
    ctx.scene->terrain_vt.reset();
}

void invalidate_terrain_vt(RhiContext &ctx) {
    if (!ctx.scene || !ctx.scene->terrain_vt) return;
    auto &vt = *ctx.scene->terrain_vt;
    vt.dirty[0] = true;
    vt.dirty[1] = true;
}

nvrhi::ITexture *get_terrain_vt_albedo_tex(const SceneState &sc) {
    return (sc.terrain_vt && sc.terrain_vt->albedo_h_tex) ? sc.terrain_vt->albedo_h_tex.Get() : sc.pbr_albedo_array.Get();
}

nvrhi::ITexture *get_terrain_vt_normal_tex(const SceneState &sc) {
    return (sc.terrain_vt && sc.terrain_vt->nrm_rgh_tex) ? sc.terrain_vt->nrm_rgh_tex.Get() : sc.pbr_normal_array.Get();
}

nvrhi::ITexture *get_terrain_vt_geom_tex(const SceneState &sc) {
    return (sc.terrain_vt && sc.terrain_vt->geom_tex) ? sc.terrain_vt->geom_tex.Get() : sc.pbr_aux_array.Get();
}

void get_terrain_vt_focus(const SceneState &sc, float &out_x, float &out_z) {
    if (sc.terrain_vt) {
        out_x = sc.terrain_vt->last_focus_x;
        out_z = sc.terrain_vt->last_focus_z;
    } else {
        out_x = 0.0f;
        out_z = 0.0f;
    }
}

void prepare_phase23_terrain_vt_params(
    RhiContext &ctx,
    GpuSceneParamsV2 &sp,
    size_t n_meshes,
    const uint32_t *eff_counts)
{
    auto &sc = *ctx.scene;
    sp.phase23_vt_near[0] = 0.0f; sp.phase23_vt_near[1] = 0.0f; sp.phase23_vt_near[2] = 0.0f; sp.phase23_vt_near[3] = 0.0f;
    sp.phase23_vt_far[0]  = 0.0f; sp.phase23_vt_far[1]  = 0.0f; sp.phase23_vt_far[2]  = 0.0f; sp.phase23_vt_far[3]  = 0.0f;
    sp.phase23_water[0]   = 0.0f;
    sp.phase23_water[1]   = 1.0f / static_cast<float>(std::max(sc.render_w, 1u));
    sp.phase23_water[2]   = 1.0f / static_cast<float>(std::max(sc.render_h, 1u));
    sp.phase23_water[3]   = (sc.phase23_cfg.skirt_blend_enabled != 0u) ? 1.0f : 0.0f;

    sc.phase23_stats.vt_active = 0u;
    if (!sc.terrain_vt || sc.phase23_cfg.vt_enabled == 0u) return;
    if ((sp.base.feature_flags & (TR_RHI_FEAT_SPACE_SKY | TR_RHI_FEAT_STUDIO_SKY | TR_RHI_FEAT_GALAXY_SKY)) != 0u) return;

    auto &vt = *sc.terrain_vt;
    vt.terrain_mesh_ids.clear();
    uint64_t sig = 14695981039346656037ull;
    for (size_t m = 0u; m < n_meshes && m < sc.meshes.size(); ++m) {
        const auto &ms = sc.meshes[m];
        if (!ms.loaded || !eff_counts || eff_counts[m] == 0u || ms.index_count == 0u || ms.mesh_kind != 2u) continue;
        if ((ms.mat.pbr_flags & TR_RHI_PBR_FLAG_TERRAIN_SPLAT) == 0u) continue;
        vt.terrain_mesh_ids.push_back(static_cast<uint32_t>(m));
        const uint32_t mid_u = static_cast<uint32_t>(m);
        sig = vt_fnv1a(sig, &mid_u, sizeof(mid_u));
        sig = vt_fnv1a(sig, &ms.base_vertex, sizeof(ms.base_vertex));
        sig = vt_fnv1a(sig, &ms.index_count, sizeof(ms.index_count));
        sig = vt_fnv1a(sig, &ms.mat.pbr_flags, sizeof(ms.mat.pbr_flags));
        sig = vt_fnv1a(sig, &ms.mat.uv_scale, sizeof(ms.mat.uv_scale));
        sig = vt_fnv1a(sig, ms.mat.base_color, sizeof(ms.mat.base_color));
    }
    if (vt.terrain_mesh_ids.empty()) {
        vt.valid[0] = vt.valid[1] = false;
        vt.dirty[0] = vt.dirty[1] = true;
        return;
    }
    sig = vt_fnv1a(sig, sc.terrain_layers, sizeof(sc.terrain_layers));

    if (sig != vt.last_sig) {
        vt.last_sig = sig;
        vt.last_stream_seq = sc.bindless_stream_commit_seq;
        vt.stream_rebake_pend = false;
        vt.last_stream_bake_fi = sc.frame_index;
        vt.dirty[0] = true;
        vt.dirty[1] = true;
    } else if (sc.bindless_stream_commit_seq != vt.last_stream_seq) {
        vt.last_stream_seq = sc.bindless_stream_commit_seq;
        vt.stream_rebake_pend = true;
    }
    if (vt.stream_rebake_pend && (sc.frame_index >= vt.last_stream_bake_fi + 45ull || vt.bakes_total < 4u)) {
        vt.stream_rebake_pend = false;
        vt.last_stream_bake_fi = sc.frame_index;
        vt.dirty[0] = true;
        vt.dirty[1] = true;
    }

    float fx = 0.0f, fz = 0.0f;
    compute_camera_ground_focus(sp, fx, fz);
    vt.last_focus_x = fx;
    vt.last_focus_z = fz;

    for (uint32_t s = 0u; s < kVtSlices; ++s) {
        const float snap = kVtSnap[s];
        const float hyst = kVtHyst[s];
        const float target_cx = std::floor(fx / snap + 0.5f) * snap;
        const float target_cz = std::floor(fz / snap + 0.5f) * snap;
        if (!vt.valid[s] || vt.dirty[s] ||
            std::fabs(target_cx - vt.center_x[s]) >= hyst ||
            std::fabs(target_cz - vt.center_z[s]) >= hyst) {
            vt.center_x[s] = target_cx;
            vt.center_z[s] = target_cz;
            vt.min_x[s]    = target_cx - 0.5f * kVtSpan[s];
            vt.min_z[s]    = target_cz - 0.5f * kVtSpan[s];
            vt.dirty[s]    = true;
        }
    }

    sp.phase23_vt_near[0] = vt.min_x[0];
    sp.phase23_vt_near[1] = vt.min_z[0];
    sp.phase23_vt_near[2] = 1.0f / kVtSpan[0];
    sp.phase23_vt_near[3] = 1.0f;

    sp.phase23_vt_far[0]  = vt.min_x[1];
    sp.phase23_vt_far[1]  = vt.min_z[1];
    sp.phase23_vt_far[2]  = 1.0f / kVtSpan[1];
    sp.phase23_vt_far[3]  = 1.0f;

    sc.phase23_stats.vt_active = 1u;
    sc.phase23_stats.vt_bakes_total = vt.bakes_total;
    sc.phase23_stats.vt_last_bake_us = vt.last_bake_us;
}

void encode_phase23_terrain_vt_pass(
    RhiContext &ctx,
    nvrhi::ICommandList *cmd,
    const uint32_t *eff_offsets,
    const uint32_t *eff_counts,
    bool is_free_frame)
{
    if (!ctx.scene || !cmd || is_free_frame) return;
    auto &sc = *ctx.scene;
    if (!sc.terrain_vt || sc.phase23_cfg.vt_enabled == 0u) return;
    auto &vt = *sc.terrain_vt;
    if (vt.terrain_mesh_ids.empty() || !vt.pso_bake || !vt.bs_bake) return;
    if (!vt.dirty[0] && !vt.dirty[1]) return;

    const uint64_t t0 = now_us();
    const bool cold_both = (!vt.valid[0] && !vt.valid[1]);
    uint32_t slices_baked = 0u;
    const nvrhi::Viewport vp(static_cast<float>(kVtRes), static_cast<float>(kVtRes));

    for (uint32_t s = 0u; s < kVtSlices; ++s) {
        if (!vt.dirty[s]) continue;
        // Amortize steady-state pan bakes to at most 1 slice per frame (cold boot bakes both slices immediately)
        if (!cold_both && slices_baked >= 1u) break;

        nvrhi::TextureSubresourceSet sub(0u, 1u, s, 1u);
        cmd->clearTextureFloat(vt.albedo_h_tex, sub, nvrhi::Color(0.0f, 0.0f, 0.0f, 0.5f));
        cmd->clearTextureFloat(vt.nrm_rgh_tex,  sub, nvrhi::Color(0.5f, 0.5f, 1.0f, 0.85f));
        cmd->clearTextureFloat(vt.geom_tex,     sub, nvrhi::Color(0.0f, 0.0f, 0.0f, 0.0f));
        cmd->clearDepthStencilTexture(vt.depth_tex, nvrhi::AllSubresources, true, 1.0f, false, 0u);

        nvrhi::GraphicsState gs;
        gs.pipeline = vt.pso_bake;
        gs.framebuffer = vt.fb[s];
        gs.viewport.addViewportAndScissorRect(vp);
        gs.bindings = { vt.bs_bake, sc.bindless_table };
        gs.vertexBuffers = { { sc.mega_vb_pbr.buf, 0u, 0u } };
        gs.indexBuffer = { sc.mega_ib.buf, nvrhi::Format::R32_UINT, 0u };
        cmd->setGraphicsState(gs);

        for (uint32_t mid : vt.terrain_mesh_ids) {
            const auto &ms = sc.meshes[mid];
            if (!ms.loaded || !eff_counts || eff_counts[mid] == 0u || ms.index_count == 0u) continue;
            VtBakePushCpu push = {};
            push.draw_mesh_id = mid;
            push.min_x        = vt.min_x[s];
            push.min_z        = vt.min_z[s];
            push.inv_span     = 1.0f / kVtSpan[s];
            push.texel_world  = kVtSpan[s] / static_cast<float>(kVtRes);
            push.inst_offset  = eff_offsets ? eff_offsets[mid] : 0u;
            cmd->setPushConstants(&push, sizeof(push));

            nvrhi::DrawArguments da;
            da.vertexCount        = ms.index_count;
            da.instanceCount      = eff_counts[mid];
            da.startIndexLocation = ms.first_index;
            da.startVertexLocation = static_cast<int32_t>(ms.base_vertex);
            cmd->drawIndexed(da);
        }

        vt.dirty[s] = false;
        vt.valid[s] = true;
        ++vt.bakes_total;
        ++slices_baked;
    }

    if (slices_baked > 0u) {
        vt.last_bake_us = static_cast<uint32_t>(std::min<uint64_t>(now_us() - t0, 0xFFFFFFFFull));
        sc.phase23_stats.vt_bakes_total = vt.bakes_total;
        sc.phase23_stats.vt_last_bake_us = vt.last_bake_us;
    }
}

} // namespace threert_rhi
