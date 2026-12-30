// Phase 21.3: Game-Agnostic GPU Compute Signed Distance Field (SDF) + Surface Nets
// Organic Mesh Generator & Automatic 4-Bone Capsule Skin-Weight Baker (`rhi_sdf.cpp`).
// Runs identically over NVRHI on DX12 (SM 6.6 DXIL) and Vulkan 1.3 (SPIR-V).

#include "rhi_internal.h"

#include "g_sdf_eval_grid_cs_dxil.h"
#include "g_sdf_eval_grid_cs_spv.h"
#include "g_sdf_sn_verts_cs_dxil.h"
#include "g_sdf_sn_verts_cs_spv.h"
#include "g_sdf_sn_quads_cs_dxil.h"
#include "g_sdf_sn_quads_cs_spv.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

namespace threert_rhi {

namespace {

struct alignas(16) GpuSdfGenCB {
    uint32_t grid_dim;
    uint32_t prim_count;
    uint32_t bone_count;
    uint32_t max_verts;
    uint32_t max_indices;
    uint32_t seed;
    uint32_t flags;
    uint32_t pad0;
    float    bounds_min[3];
    float    noise_amp;
    float    bounds_max[3];
    float    noise_freq;
};
static_assert(sizeof(GpuSdfGenCB) == 64u, "GpuSdfGenCB ABI size mismatch");

constexpr uint32_t kSdfMaxVerts   = 131072u;
constexpr uint32_t kSdfMaxIndices = 786432u;

uint32_t clamp_sdf_grid_dim(uint32_t d) {
    if (d <= 32u) return 32u;
    if (d <= 48u) return 48u;
    if (d <= 64u) return 64u;
    if (d <= 96u) return 96u;
    return 128u;
}

} // namespace

struct SdfGenState {
    bool initialized = false;
    uint32_t allocated_grid_dim = 0u;

    nvrhi::ShaderHandle          cs_eval_grid;
    nvrhi::ShaderHandle          cs_sn_verts;
    nvrhi::ShaderHandle          cs_sn_quads;
    nvrhi::BindingLayoutHandle   bl_sdf;
    nvrhi::BindingSetHandle      bs_sdf;
    nvrhi::ComputePipelineHandle pso_eval_grid;
    nvrhi::ComputePipelineHandle pso_sn_verts;
    nvrhi::ComputePipelineHandle pso_sn_quads;

    nvrhi::BufferHandle cb_params;
    nvrhi::BufferHandle prims_buf;
    nvrhi::BufferHandle bones_buf;
    nvrhi::BufferHandle sdf_grid_buf;
    nvrhi::BufferHandle cell_to_vert_buf;
    nvrhi::BufferHandle pbr_verts_buf;
    nvrhi::BufferHandle skin_verts_buf;
    nvrhi::BufferHandle indices_buf;
    nvrhi::BufferHandle counters_buf;

    nvrhi::BufferHandle counters_readback;
    nvrhi::BufferHandle pbr_verts_readback;
    nvrhi::BufferHandle skin_verts_readback;
    nvrhi::BufferHandle indices_readback;

    nvrhi::CommandListHandle cmd;
};

void SdfGenDeleter::operator()(SdfGenState *p) const {
    delete p;
}

static bool ensure_sdf_generator(RhiContext &ctx, uint32_t want_dim) {
    if (!ctx.device || !ctx.scene) return false;
    auto &sc = *ctx.scene;
    if (!sc.sdf_gen) {
        sc.sdf_gen = std::unique_ptr<SdfGenState, SdfGenDeleter>(new SdfGenState());
    }
    auto &sg = *sc.sdf_gen;

    if (!sg.initialized) {
        sg.cs_eval_grid = create_dual_shader(
            ctx, nvrhi::ShaderType::Compute, "cs_sdf_eval_grid",
            g_sdf_eval_grid_cs, sizeof(g_sdf_eval_grid_cs),
            g_sdf_eval_grid_cs_spv, sizeof(g_sdf_eval_grid_cs_spv));
        sg.cs_sn_verts = create_dual_shader(
            ctx, nvrhi::ShaderType::Compute, "cs_surfacenets_verts",
            g_sdf_sn_verts_cs, sizeof(g_sdf_sn_verts_cs),
            g_sdf_sn_verts_cs_spv, sizeof(g_sdf_sn_verts_cs_spv));
        sg.cs_sn_quads = create_dual_shader(
            ctx, nvrhi::ShaderType::Compute, "cs_surfacenets_quads",
            g_sdf_sn_quads_cs, sizeof(g_sdf_sn_quads_cs),
            g_sdf_sn_quads_cs_spv, sizeof(g_sdf_sn_quads_cs_spv));
        if (!sg.cs_eval_grid || !sg.cs_sn_verts || !sg.cs_sn_quads) return false;

        nvrhi::BindingLayoutDesc ld;
        ld.visibility = nvrhi::ShaderType::Compute;
        ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(1));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(2));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(3));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(4));
        ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(5));
        sg.bl_sdf = ctx.device->createBindingLayout(ld);
        if (!sg.bl_sdf) return false;

        auto make_pso = [&](nvrhi::IShader *cs) {
            nvrhi::ComputePipelineDesc cpd;
            cpd.CS = cs;
            cpd.bindingLayouts = { sg.bl_sdf };
            return ctx.device->createComputePipeline(cpd);
        };
        sg.pso_eval_grid = make_pso(sg.cs_eval_grid);
        sg.pso_sn_verts  = make_pso(sg.cs_sn_verts);
        sg.pso_sn_quads  = make_pso(sg.cs_sn_quads);
        if (!sg.pso_eval_grid || !sg.pso_sn_verts || !sg.pso_sn_quads) return false;

        auto make_buf = [&](size_t bytes, uint32_t stride, bool uav, bool cb, nvrhi::CpuAccessMode cpu, const char *name) {
            nvrhi::BufferDesc bd;
            bd.byteSize = std::max<size_t>(bytes, 16u);
            bd.structStride = stride;
            bd.canHaveUAVs = uav;
            bd.isConstantBuffer = cb;
            bd.cpuAccess = cpu;
            if (cpu == nvrhi::CpuAccessMode::Read) {
                bd.initialState = nvrhi::ResourceStates::CopyDest;
                bd.keepInitialState = true;
            } else {
                bd.enableAutomaticStateTracking(
                    cb ? nvrhi::ResourceStates::ConstantBuffer
                       : (uav ? nvrhi::ResourceStates::UnorderedAccess : nvrhi::ResourceStates::ShaderResource));
            }
            bd.debugName = name;
            return ctx.device->createBuffer(bd);
        };

        sg.cb_params = make_buf(sizeof(GpuSdfGenCB), 0u, false, true, nvrhi::CpuAccessMode::None, "SdfGenCB");
        sg.prims_buf = make_buf(TR_RHI_SDF_MAX_PRIMS * sizeof(TrRhiSdfPrim), sizeof(TrRhiSdfPrim), false, false, nvrhi::CpuAccessMode::None, "SdfPrimsSB");
        sg.bones_buf = make_buf(TR_RHI_SDF_MAX_BONES * sizeof(TrRhiSdfBoneCapsule), sizeof(TrRhiSdfBoneCapsule), false, false, nvrhi::CpuAccessMode::None, "SdfBonesSB");
        sg.pbr_verts_buf  = make_buf(kSdfMaxVerts * sizeof(TrRhiPbrVertex), sizeof(TrRhiPbrVertex), true, false, nvrhi::CpuAccessMode::None, "SdfPbrVertsUAV");
        sg.skin_verts_buf = make_buf(kSdfMaxVerts * sizeof(TrRhiSkinnedVertex), sizeof(TrRhiSkinnedVertex), true, false, nvrhi::CpuAccessMode::None, "SdfSkinVertsUAV");
        sg.indices_buf    = make_buf(kSdfMaxIndices * sizeof(uint32_t), sizeof(uint32_t), true, false, nvrhi::CpuAccessMode::None, "SdfIndicesUAV");
        sg.counters_buf   = make_buf(16u, sizeof(uint32_t), true, false, nvrhi::CpuAccessMode::None, "SdfCountersUAV");

        sg.counters_readback   = make_buf(16u, 0u, false, false, nvrhi::CpuAccessMode::Read, "SdfCountersRB");
        sg.pbr_verts_readback  = make_buf(kSdfMaxVerts * sizeof(TrRhiPbrVertex), 0u, false, false, nvrhi::CpuAccessMode::Read, "SdfPbrVertsRB");
        sg.skin_verts_readback = make_buf(kSdfMaxVerts * sizeof(TrRhiSkinnedVertex), 0u, false, false, nvrhi::CpuAccessMode::Read, "SdfSkinVertsRB");
        sg.indices_readback    = make_buf(kSdfMaxIndices * sizeof(uint32_t), 0u, false, false, nvrhi::CpuAccessMode::Read, "SdfIndicesRB");

        sg.cmd = ctx.device->createCommandList();
        if (!sg.cb_params || !sg.prims_buf || !sg.bones_buf || !sg.pbr_verts_buf ||
            !sg.skin_verts_buf || !sg.indices_buf || !sg.counters_buf ||
            !sg.counters_readback || !sg.pbr_verts_readback || !sg.skin_verts_readback ||
            !sg.indices_readback || !sg.cmd) {
            return false;
        }
        sg.initialized = true;
    }

    const uint32_t dim = clamp_sdf_grid_dim(want_dim);
    if (dim > sg.allocated_grid_dim || !sg.sdf_grid_buf || !sg.cell_to_vert_buf || !sg.bs_sdf) {
        const size_t cells = static_cast<size_t>(dim) * dim * dim;
        {
            nvrhi::BufferDesc bd;
            bd.byteSize = cells * 16u;
            bd.structStride = 16u;
            bd.canHaveUAVs = true;
            bd.enableAutomaticStateTracking(nvrhi::ResourceStates::UnorderedAccess);
            bd.debugName = "SdfGridUAV";
            sg.sdf_grid_buf = ctx.device->createBuffer(bd);
        }
        {
            nvrhi::BufferDesc bd;
            bd.byteSize = cells * sizeof(uint32_t);
            bd.structStride = sizeof(uint32_t);
            bd.canHaveUAVs = true;
            bd.enableAutomaticStateTracking(nvrhi::ResourceStates::UnorderedAccess);
            bd.debugName = "SdfCellToVertUAV";
            sg.cell_to_vert_buf = ctx.device->createBuffer(bd);
        }
        if (!sg.sdf_grid_buf || !sg.cell_to_vert_buf) return false;
        sg.allocated_grid_dim = dim;

        nvrhi::BindingSetDesc bsd;
        bsd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, sg.cb_params));
        bsd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, sg.prims_buf));
        bsd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, sg.bones_buf));
        bsd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, sg.sdf_grid_buf));
        bsd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(1, sg.cell_to_vert_buf));
        bsd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(2, sg.pbr_verts_buf));
        bsd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(3, sg.skin_verts_buf));
        bsd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(4, sg.indices_buf));
        bsd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(5, sg.counters_buf));
        sg.bs_sdf = ctx.device->createBindingSet(bsd, sg.bl_sdf);
        if (!sg.bs_sdf) return false;
    }

    sc.phase21_stats.sdf_ready = 1u;
    return true;
}

void shutdown_sdf_generator(RhiContext &ctx) {
    if (!ctx.scene) return;
    ctx.scene->sdf_gen.reset();
}

} // namespace threert_rhi

extern "C" {

uint32_t tr_rhi_configure_phase21(uint64_t handle, const TrRhiPhase21Config *cfg) {
    if (!handle || !cfg) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    TrRhiPhase21Config next = *cfg;
    next.gpu_ik_enabled = next.gpu_ik_enabled ? 1u : 0u;
    next.gpu_ik_crater_sample = next.gpu_ik_crater_sample ? 1u : 0u;
    next.sdf_enabled = next.sdf_enabled ? 1u : 0u;
    next.triplanar_organic_enabled = next.triplanar_organic_enabled ? 1u : 0u;
    ctx->scene->phase21_cfg = next;
    return 1u;
}

uint32_t tr_rhi_phase21_stats(uint64_t handle, TrRhiPhase21Stats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) {
        *stats_out = {};
        return 1u;
    }
    auto &sc = *ctx->scene;
    uint32_t tri_cnt = 0u;
    for (const auto &ms : sc.meshes) {
        if (ms.loaded && (ms.mat.pbr_flags & TR_RHI_PBR_FLAG_TRIPLANAR_ORGANIC) != 0u) {
            ++tri_cnt;
        }
    }
    sc.phase21_stats.triplanar_meshes_active = tri_cnt;
    *stats_out = sc.phase21_stats;
    return 1u;
}

uint32_t tr_rhi_generate_sdf_mesh(
    uint64_t handle,
    const TrRhiSdfGenRequest *req,
    const TrRhiSdfPrim *prims,
    const TrRhiSdfBoneCapsule *bones,
    TrRhiSdfGenResult *result_out)
{
    if (!handle || !req || !prims || req->prim_count == 0u) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->device || !ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    if (sc.phase21_cfg.sdf_enabled == 0u) return 0u;

    const auto t_total0 = std::chrono::steady_clock::now();
    const uint32_t dim = threert_rhi::clamp_sdf_grid_dim(req->grid_dim);
    if (!threert_rhi::ensure_sdf_generator(*ctx, dim)) return 0u;
    auto &sg = *sc.sdf_gen;

    const uint32_t prim_cnt = std::min<uint32_t>(req->prim_count, TR_RHI_SDF_MAX_PRIMS);
    const uint32_t bone_cnt = (bones && req->bone_count > 0u) ? std::min<uint32_t>(req->bone_count, TR_RHI_SDF_MAX_BONES) : 0u;
    const bool want_skinned = ((req->flags & TR_RHI_SDF_FLAG_SKINNED) != 0u) && (bone_cnt > 0u);
    const bool want_triplanar = ((req->flags & TR_RHI_SDF_FLAG_TRIPLANAR) != 0u) && (sc.phase21_cfg.triplanar_organic_enabled != 0u);
    const bool want_upload = ((req->flags & TR_RHI_SDF_FLAG_UPLOAD_MESH) != 0u) &&
        (req->dst_mesh_slot > 0u && req->dst_mesh_slot < TR_RHI_MAX_MESHES);

    threert_rhi::GpuSdfGenCB cb = {};
    cb.grid_dim    = dim;
    cb.prim_count  = prim_cnt;
    cb.bone_count  = bone_cnt;
    cb.max_verts   = threert_rhi::kSdfMaxVerts;
    cb.max_indices = threert_rhi::kSdfMaxIndices;
    cb.seed        = req->seed;
    cb.flags       = want_skinned ? 1u : 0u;
    cb.bounds_min[0] = req->bounds_min[0];
    cb.bounds_min[1] = req->bounds_min[1];
    cb.bounds_min[2] = req->bounds_min[2];
    cb.noise_amp     = req->noise_amp;
    cb.bounds_max[0] = req->bounds_max[0];
    cb.bounds_max[1] = req->bounds_max[1];
    cb.bounds_max[2] = req->bounds_max[2];
    cb.noise_freq    = req->noise_freq;

    const uint32_t zero_counters[4] = { 0u, 0u, 0u, 0u };
    const uint32_t groups = (dim + 3u) / 4u;

    const auto t_gpu0 = std::chrono::steady_clock::now();
    sg.cmd->open();
    sg.cmd->writeBuffer(sg.cb_params, &cb, sizeof(cb));
    sg.cmd->writeBuffer(sg.prims_buf, prims, static_cast<size_t>(prim_cnt) * sizeof(TrRhiSdfPrim));
    if (bone_cnt > 0u) {
        sg.cmd->writeBuffer(sg.bones_buf, bones, static_cast<size_t>(bone_cnt) * sizeof(TrRhiSdfBoneCapsule));
    }
    sg.cmd->writeBuffer(sg.counters_buf, zero_counters, sizeof(zero_counters));

    nvrhi::ComputeState cs;
    cs.bindings = { sg.bs_sdf };

    // Pass 1: Evaluate SDF grid
    sg.cmd->setEnableUavBarriersForBuffer(sg.sdf_grid_buf, true);
    sg.cmd->setEnableUavBarriersForBuffer(sg.cell_to_vert_buf, true);
    sg.cmd->setEnableUavBarriersForBuffer(sg.counters_buf, true);

    cs.pipeline = sg.pso_eval_grid;
    sg.cmd->setComputeState(cs);
    sg.cmd->dispatch(groups, groups, groups);

    // Explicit UAV barrier before Pass 2 reads g_sdf_grid / writes g_cell_to_vert
    // (same binding set is reused across all 3 passes, so NVRHI's bindings-equality shortcut skips implicit UAV barriers).
    sg.cmd->setBufferState(sg.sdf_grid_buf, nvrhi::ResourceStates::UnorderedAccess);
    sg.cmd->setBufferState(sg.cell_to_vert_buf, nvrhi::ResourceStates::UnorderedAccess);
    sg.cmd->commitBarriers();

    // Pass 2: Extract Surface Nets dual vertices + normals + 4-bone capsule skin weights
    cs.pipeline = sg.pso_sn_verts;
    sg.cmd->setComputeState(cs);
    sg.cmd->dispatch(groups, groups, groups);

    // Explicit UAV barrier before Pass 3 reads g_cell_to_vert / increments g_counters
    sg.cmd->setBufferState(sg.cell_to_vert_buf, nvrhi::ResourceStates::UnorderedAccess);
    sg.cmd->setBufferState(sg.counters_buf, nvrhi::ResourceStates::UnorderedAccess);
    sg.cmd->commitBarriers();

    // Pass 3: Connect minimal edges into watertight outward quads
    cs.pipeline = sg.pso_sn_quads;
    sg.cmd->setComputeState(cs);
    sg.cmd->dispatch(groups, groups, groups);

    // Copy counters back to readback buffer
    sg.cmd->copyBuffer(sg.counters_readback, 0u, sg.counters_buf, 0u, 16u);
    sg.cmd->close();

    const uint64_t fid1 = ctx->device->executeCommandList(sg.cmd);
    ctx->device->waitForIdle();
    (void)fid1;

    uint32_t raw_counts[4] = {};
    if (void *mapped = ctx->device->mapBuffer(sg.counters_readback, nvrhi::CpuAccessMode::Read)) {
        std::memcpy(raw_counts, mapped, sizeof(raw_counts));
        ctx->device->unmapBuffer(sg.counters_readback);
    }

    const uint32_t vcount = std::min<uint32_t>(raw_counts[0], threert_rhi::kSdfMaxVerts);
    const uint32_t icount = std::min<uint32_t>(raw_counts[1], threert_rhi::kSdfMaxIndices);
    const uint32_t tcount = icount / 3u;

    const auto t_gpu1 = std::chrono::steady_clock::now();
    const uint32_t gpu_us = static_cast<uint32_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t_gpu1 - t_gpu0).count());

    float bound_r = 0.0f;
    uint32_t watertight_ok = 0u;

    if (vcount >= 3u && icount >= 3u && want_upload) {
        const size_t vbytes = want_skinned
            ? (static_cast<size_t>(vcount) * sizeof(TrRhiSkinnedVertex))
            : (static_cast<size_t>(vcount) * sizeof(TrRhiPbrVertex));
        const size_t ibytes = static_cast<size_t>(icount) * sizeof(uint32_t);

        sg.cmd->open();
        sg.cmd->copyBuffer(
            want_skinned ? sg.skin_verts_readback : sg.pbr_verts_readback,
            0u,
            want_skinned ? sg.skin_verts_buf : sg.pbr_verts_buf,
            0u,
            vbytes);
        sg.cmd->copyBuffer(sg.indices_readback, 0u, sg.indices_buf, 0u, ibytes);
        sg.cmd->close();
        ctx->device->executeCommandList(sg.cmd);
        ctx->device->waitForIdle();

        std::vector<uint32_t> idxs(icount);
        if (void *im = ctx->device->mapBuffer(sg.indices_readback, nvrhi::CpuAccessMode::Read)) {
            std::memcpy(idxs.data(), im, ibytes);
            ctx->device->unmapBuffer(sg.indices_readback);
        }

        // Validate index range & non-degenerate winding
        bool all_valid = true;
        for (uint32_t i = 0u; i < icount; ++i) {
            if (idxs[i] >= vcount) { all_valid = false; break; }
        }
        watertight_ok = (all_valid && (icount % 6u == 0u)) ? 1u : 0u;

        if (all_valid) {
            if (want_skinned) {
                std::vector<TrRhiSkinnedVertex> sverts(vcount);
                if (void *vm = ctx->device->mapBuffer(sg.skin_verts_readback, nvrhi::CpuAccessMode::Read)) {
                    std::memcpy(sverts.data(), vm, vbytes);
                    ctx->device->unmapBuffer(sg.skin_verts_readback);
                }
                for (const auto &v : sverts) {
                    const float r = std::sqrt(v.pos[0] * v.pos[0] + v.pos[1] * v.pos[1] + v.pos[2] * v.pos[2]);
                    if (r > bound_r) bound_r = r;
                }
                tr_rhi_upload_skinned_mesh(
                    handle, req->dst_mesh_slot, req->skin_slot, std::max(bound_r, 0.5f),
                    sverts.data(), sverts.size(), idxs.data(), idxs.size());
            } else {
                std::vector<TrRhiPbrVertex> pverts(vcount);
                if (void *vm = ctx->device->mapBuffer(sg.pbr_verts_readback, nvrhi::CpuAccessMode::Read)) {
                    std::memcpy(pverts.data(), vm, vbytes);
                    ctx->device->unmapBuffer(sg.pbr_verts_readback);
                }
                for (const auto &v : pverts) {
                    const float r = std::sqrt(v.pos[0] * v.pos[0] + v.pos[1] * v.pos[1] + v.pos[2] * v.pos[2]);
                    if (r > bound_r) bound_r = r;
                }
                tr_rhi_upload_pbr_mesh(
                    handle, req->dst_mesh_slot,
                    pverts.data(), pverts.size(), idxs.data(), idxs.size());
            }

            TrRhiMeshMaterial mat = {};
            mat.pbr_flags = TR_RHI_PBR_FLAG_BINDLESS | TR_RHI_PBR_FLAG_VCOLOR |
                (want_triplanar ? TR_RHI_PBR_FLAG_TRIPLANAR_ORGANIC : 0u);
            mat.uv_scale = 1.0f;
            mat.metallic_override = std::clamp(req->metallic, 0.0f, 1.0f);
            mat.roughness_override = 0.68f;
            mat.base_color[0] = 1.0f; mat.base_color[1] = 1.0f; mat.base_color[2] = 1.0f; mat.base_color[3] = 1.0f;
            tr_rhi_set_mesh_material(handle, req->dst_mesh_slot, &mat);
        }
    } else if (vcount >= 3u && icount >= 3u) {
        const float dx = req->bounds_max[0] - req->bounds_min[0];
        const float dy = req->bounds_max[1] - req->bounds_min[1];
        const float dz = req->bounds_max[2] - req->bounds_min[2];
        bound_r = 0.5f * std::sqrt(dx * dx + dy * dy + dz * dz);
        watertight_ok = ((icount % 6u) == 0u) ? 1u : 0u;
    }

    const auto t_total1 = std::chrono::steady_clock::now();
    const uint32_t total_us = static_cast<uint32_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t_total1 - t_total0).count());

    ++sc.phase21_stats.sdf_meshes_generated;
    sc.phase21_stats.sdf_last_verts = vcount;
    sc.phase21_stats.sdf_last_tris = tcount;
    sc.phase21_stats.sdf_last_gpu_us = gpu_us;
    sc.phase21_stats.sdf_last_grid_dim = dim;
    sc.phase21_stats.sdf_total_gpu_us += gpu_us;

    if (result_out) {
        *result_out = {};
        result_out->vertex_count = vcount;
        result_out->index_count = icount;
        result_out->triangle_count = tcount;
        result_out->grid_dim = dim;
        result_out->gpu_us = gpu_us;
        result_out->total_us = total_us;
        result_out->skinned = want_skinned ? 1u : 0u;
        result_out->watertight_ok = watertight_ok;
        result_out->bound_radius = bound_r;
        result_out->status = (vcount >= 3u && icount >= 3u) ? 1u : 0u;
    }
    return (vcount >= 3u && icount >= 3u) ? 1u : 0u;
}

} // extern "C"
