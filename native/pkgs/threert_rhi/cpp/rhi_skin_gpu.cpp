// Phase 12.2: GPU Compute Matrix-Palette Skinning (`cs_skin_pose`)
// 100% game-agnostic skeletal rig, animation clip, and compute pose evaluation pipeline.
// Evaluates keyframe interpolation, 2-clip cross-fade blending, bone hierarchy traversal,
// and inverse-bind multiplication on GPU, writing directly into `sc.skin_mats_buf` &
// `sc.prev_skin_mats_buf` for downstream rendering, VSM shadows, and DXR RT skinning.

#include "rhi_internal.h"

#include "g_skin_pose_cs_dxil.h"
#include "g_skin_pose_cs_spv.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

namespace threert_rhi {

namespace {

struct GpuSkinRigHeader {
    uint32_t bone_offset;
    uint32_t bone_count;
    uint32_t map_offset;
    uint32_t map_count;
};
static_assert(sizeof(GpuSkinRigHeader) == 16u, "GpuSkinRigHeader ABI size mismatch");

struct GpuSkinClipHeader {
    uint32_t key_offset;
    uint32_t bone_count;
    uint32_t frame_count;
    float    fps;
};
static_assert(sizeof(GpuSkinClipHeader) == 16u, "GpuSkinClipHeader ABI size mismatch");

struct GpuSkinPoseCB {
    uint32_t eval_count;
    uint32_t rig_count;
    uint32_t clip_count;
    uint32_t pad0;
};
static_assert(sizeof(GpuSkinPoseCB) == 16u, "GpuSkinPoseCB ABI size mismatch");

constexpr uint32_t kInitialRigBonesCap  = 4096u;
constexpr uint32_t kInitialBoneMapsCap  = 4096u;
constexpr uint32_t kInitialKeyframesCap = 65536u;

nvrhi::BufferHandle create_skin_sb(
    nvrhi::IDevice *dev,
    size_t count,
    uint32_t stride,
    const char *name)
{
    nvrhi::BufferDesc bd;
    bd.byteSize = std::max<size_t>(count, 1u) * stride;
    bd.structStride = stride;
    bd.enableAutomaticStateTracking(nvrhi::ResourceStates::ShaderResource);
    bd.debugName = name;
    return dev->createBuffer(bd);
}

} // namespace

struct GpuSkinState {
    nvrhi::ShaderHandle          cs_skin_pose;
    nvrhi::BindingLayoutHandle   bl_skin_pose;
    nvrhi::BindingSetHandle      bs_skin_pose;
    nvrhi::ComputePipelineHandle pso_skin_pose;

    nvrhi::BufferHandle cb_params;
    nvrhi::BufferHandle rig_bones_buf;
    nvrhi::BufferHandle rig_headers_buf;
    nvrhi::BufferHandle bone_maps_buf;
    nvrhi::BufferHandle clip_headers_buf;
    nvrhi::BufferHandle keyframes_buf;
    nvrhi::BufferHandle eval_reqs_buf;

    uint32_t rig_bones_cap  = 0u;
    uint32_t bone_maps_cap  = 0u;
    uint32_t keyframes_cap  = 0u;

    std::vector<TrRhiSkinRigBone>    cpu_rig_bones;
    std::vector<GpuSkinRigHeader>    cpu_rig_headers;
    std::vector<uint32_t>            cpu_bone_maps;
    std::vector<GpuSkinClipHeader>   cpu_clip_headers;
    std::vector<TrRhiSkinKeyframe>   cpu_keyframes;
    std::vector<TrRhiGpuSkinEvalReq> pending_evals;

    bool rig_bones_dirty    = false;
    bool rig_headers_dirty  = false;
    bool bone_maps_dirty    = false;
    bool clip_headers_dirty = false;
    bool keyframes_dirty    = false;
    bool bs_dirty           = true;

    uint32_t rigs_registered  = 0u;
    uint32_t clips_registered = 0u;
    uint32_t last_eval_count  = 0u;
    uint32_t last_pass_us     = 0u;
};

void GpuSkinDeleter::operator()(GpuSkinState *p) const {
    delete p;
}

static bool rebuild_gpu_skin_binding_set(RhiContext &ctx, GpuSkinState &gs) {
    if (!ctx.device || !ctx.scene || !gs.bl_skin_pose) return false;
    auto &sc = *ctx.scene;
    if (!sc.skin_mats_buf || !sc.prev_skin_mats_buf) return false;
    if (!gs.cb_params || !gs.rig_bones_buf || !gs.rig_headers_buf || !gs.bone_maps_buf ||
        !gs.clip_headers_buf || !gs.keyframes_buf || !gs.eval_reqs_buf) {
        return false;
    }
    nvrhi::BindingSetDesc bd;
    bd.addItem(nvrhi::BindingSetItem::ConstantBuffer(0, gs.cb_params));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0, gs.rig_bones_buf));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1, gs.rig_headers_buf));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(2, gs.bone_maps_buf));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(3, gs.clip_headers_buf));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(4, gs.keyframes_buf));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(5, gs.eval_reqs_buf));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0, sc.skin_mats_buf));
    bd.addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(1, sc.prev_skin_mats_buf));
    gs.bs_skin_pose = ctx.device->createBindingSet(bd, gs.bl_skin_pose);
    gs.bs_dirty = (gs.bs_skin_pose == nullptr);
    return gs.bs_skin_pose != nullptr;
}

bool init_gpu_skin_system(RhiContext &ctx) {
    if (!ctx.device || !ctx.scene) return false;
    auto &sc = *ctx.scene;
    auto gs = std::make_unique<GpuSkinState>();

    gs->cs_skin_pose = create_dual_shader(
        ctx, nvrhi::ShaderType::Compute, "cs_skin_pose",
        g_skin_pose_cs, sizeof(g_skin_pose_cs),
        g_skin_pose_cs_spv, sizeof(g_skin_pose_cs_spv));
    if (!gs->cs_skin_pose) return false;

    nvrhi::BindingLayoutDesc ld;
    ld.visibility = nvrhi::ShaderType::Compute;
    ld.addItem(nvrhi::BindingLayoutItem::ConstantBuffer(0));
    ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(0));
    ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(1));
    ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(2));
    ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(3));
    ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(4));
    ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_SRV(5));
    ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0));
    ld.addItem(nvrhi::BindingLayoutItem::StructuredBuffer_UAV(1));
    gs->bl_skin_pose = ctx.device->createBindingLayout(ld);
    if (!gs->bl_skin_pose) return false;

    nvrhi::ComputePipelineDesc cpd;
    cpd.CS = gs->cs_skin_pose;
    cpd.bindingLayouts = { gs->bl_skin_pose };
    gs->pso_skin_pose = ctx.device->createComputePipeline(cpd);
    if (!gs->pso_skin_pose) return false;

    {
        nvrhi::BufferDesc cbd;
        cbd.byteSize = sizeof(GpuSkinPoseCB);
        cbd.isConstantBuffer = true;
        cbd.enableAutomaticStateTracking(nvrhi::ResourceStates::ConstantBuffer);
        cbd.debugName = "GpuSkinPoseCB";
        gs->cb_params = ctx.device->createBuffer(cbd);
    }
    gs->rig_bones_cap  = kInitialRigBonesCap;
    gs->bone_maps_cap  = kInitialBoneMapsCap;
    gs->keyframes_cap  = kInitialKeyframesCap;
    gs->rig_bones_buf    = create_skin_sb(ctx.device, gs->rig_bones_cap, sizeof(TrRhiSkinRigBone), "GpuSkinRigBonesSB");
    gs->rig_headers_buf  = create_skin_sb(ctx.device, TR_RHI_MAX_SKIN_RIGS, sizeof(GpuSkinRigHeader), "GpuSkinRigHeadersSB");
    gs->bone_maps_buf    = create_skin_sb(ctx.device, gs->bone_maps_cap, sizeof(uint32_t), "GpuSkinBoneMapsSB");
    gs->clip_headers_buf = create_skin_sb(ctx.device, TR_RHI_MAX_SKIN_CLIPS, sizeof(GpuSkinClipHeader), "GpuSkinClipHeadersSB");
    gs->keyframes_buf    = create_skin_sb(ctx.device, gs->keyframes_cap, sizeof(TrRhiSkinKeyframe), "GpuSkinKeyframesSB");
    gs->eval_reqs_buf    = create_skin_sb(ctx.device, TR_RHI_MAX_SKIN_SLOTS, sizeof(TrRhiGpuSkinEvalReq), "GpuSkinEvalReqsSB");

    if (!gs->cb_params || !gs->rig_bones_buf || !gs->rig_headers_buf || !gs->bone_maps_buf ||
        !gs->clip_headers_buf || !gs->keyframes_buf || !gs->eval_reqs_buf) {
        return false;
    }

    gs->cpu_rig_headers.assign(TR_RHI_MAX_SKIN_RIGS, GpuSkinRigHeader{});
    gs->cpu_clip_headers.assign(TR_RHI_MAX_SKIN_CLIPS, GpuSkinClipHeader{});
    gs->cpu_rig_bones.reserve(kInitialRigBonesCap);
    gs->cpu_bone_maps.reserve(kInitialBoneMapsCap);
    gs->cpu_keyframes.reserve(kInitialKeyframesCap);
    gs->pending_evals.reserve(TR_RHI_MAX_SKIN_SLOTS);

    if (!rebuild_gpu_skin_binding_set(ctx, *gs)) return false;

    sc.gpu_skin = std::unique_ptr<GpuSkinState, GpuSkinDeleter>(gs.release());
    sc.phase12_stats.gpu_skin_max_slots = TR_RHI_MAX_SKIN_SLOTS;
    return true;
}

void shutdown_gpu_skin_system(RhiContext &ctx) {
    if (!ctx.scene) return;
    ctx.scene->gpu_skin.reset();
}

void encode_gpu_skin_pose_pass(RhiContext &ctx, nvrhi::ICommandList *cmd) {
    if (!ctx.scene || !ctx.scene->gpu_skin || !cmd) return;
    auto &sc = *ctx.scene;
    auto &gs = *sc.gpu_skin;

    const bool enabled = (sc.phase12_cfg.gpu_skin_enabled != 0u);
    const uint32_t n_evals = enabled
        ? static_cast<uint32_t>(std::min<size_t>(gs.pending_evals.size(), TR_RHI_MAX_SKIN_SLOTS))
        : 0u;

    sc.phase12_stats.gpu_skin_rigs_registered  = gs.rigs_registered;
    sc.phase12_stats.gpu_skin_clips_registered = gs.clips_registered;
    sc.phase12_stats.gpu_skin_max_slots        = TR_RHI_MAX_SKIN_SLOTS;

    if (n_evals == 0u || !gs.pso_skin_pose) {
        gs.last_eval_count = 0u;
        gs.last_pass_us = 0u;
        sc.phase12_stats.gpu_skin_active = 0u;
        sc.phase12_stats.gpu_skin_slots_evaluated = 0u;
        sc.phase12_stats.gpu_skin_pass_us = 0u;
        return;
    }

    const auto t0 = std::chrono::steady_clock::now();

    // Grow persistent GPU structured buffers if needed before writing dirty asset tables
    auto ensure_cap = [&](nvrhi::BufferHandle &buf, uint32_t &cap, size_t need, uint32_t stride, const char *name, bool &dirty) {
        if (need <= cap) return true;
        uint32_t next_cap = std::max<uint32_t>(cap * 2u, static_cast<uint32_t>(need + 256u));
        auto nb = create_skin_sb(ctx.device, next_cap, stride, name);
        if (!nb) return false;
        buf = nb;
        cap = next_cap;
        dirty = true;
        gs.bs_dirty = true;
        return true;
    };

    if (!ensure_cap(gs.rig_bones_buf, gs.rig_bones_cap, gs.cpu_rig_bones.size(), sizeof(TrRhiSkinRigBone), "GpuSkinRigBonesSB", gs.rig_bones_dirty)) return;
    if (!ensure_cap(gs.bone_maps_buf, gs.bone_maps_cap, gs.cpu_bone_maps.size(), sizeof(uint32_t), "GpuSkinBoneMapsSB", gs.bone_maps_dirty)) return;
    if (!ensure_cap(gs.keyframes_buf, gs.keyframes_cap, gs.cpu_keyframes.size(), sizeof(TrRhiSkinKeyframe), "GpuSkinKeyframesSB", gs.keyframes_dirty)) return;

    if (gs.bs_dirty || !gs.bs_skin_pose) {
        if (!rebuild_gpu_skin_binding_set(ctx, gs)) return;
    }

    if (gs.rig_bones_dirty && !gs.cpu_rig_bones.empty()) {
        cmd->writeBuffer(gs.rig_bones_buf, gs.cpu_rig_bones.data(), gs.cpu_rig_bones.size() * sizeof(TrRhiSkinRigBone));
        gs.rig_bones_dirty = false;
    }
    if (gs.rig_headers_dirty && !gs.cpu_rig_headers.empty()) {
        cmd->writeBuffer(gs.rig_headers_buf, gs.cpu_rig_headers.data(), gs.cpu_rig_headers.size() * sizeof(GpuSkinRigHeader));
        gs.rig_headers_dirty = false;
    }
    if (gs.bone_maps_dirty && !gs.cpu_bone_maps.empty()) {
        cmd->writeBuffer(gs.bone_maps_buf, gs.cpu_bone_maps.data(), gs.cpu_bone_maps.size() * sizeof(uint32_t));
        gs.bone_maps_dirty = false;
    }
    if (gs.clip_headers_dirty && !gs.cpu_clip_headers.empty()) {
        cmd->writeBuffer(gs.clip_headers_buf, gs.cpu_clip_headers.data(), gs.cpu_clip_headers.size() * sizeof(GpuSkinClipHeader));
        gs.clip_headers_dirty = false;
    }
    if (gs.keyframes_dirty && !gs.cpu_keyframes.empty()) {
        cmd->writeBuffer(gs.keyframes_buf, gs.cpu_keyframes.data(), gs.cpu_keyframes.size() * sizeof(TrRhiSkinKeyframe));
        gs.keyframes_dirty = false;
    }

    GpuSkinPoseCB cb = {};
    cb.eval_count = n_evals;
    cb.rig_count  = TR_RHI_MAX_SKIN_RIGS;
    cb.clip_count = TR_RHI_MAX_SKIN_CLIPS;
    cb.pad0       = 0u;
    cmd->writeBuffer(gs.cb_params, &cb, sizeof(cb));
    cmd->writeBuffer(gs.eval_reqs_buf, gs.pending_evals.data(), static_cast<size_t>(n_evals) * sizeof(TrRhiGpuSkinEvalReq));

    nvrhi::ComputeState cs;
    cs.pipeline = gs.pso_skin_pose;
    cs.bindings = { gs.bs_skin_pose };
    cmd->setComputeState(cs);
    cmd->dispatch(n_evals, 1u, 1u);

    const auto t1 = std::chrono::steady_clock::now();
    const uint32_t elapsed_us = static_cast<uint32_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());

    gs.last_eval_count = n_evals;
    gs.last_pass_us = elapsed_us;
    sc.phase12_stats.gpu_skin_active = 1u;
    sc.phase12_stats.gpu_skin_slots_evaluated = n_evals;
    sc.phase12_stats.gpu_skin_pass_us = elapsed_us;
    sc.phase12_stats.gpu_skin_total_evals += n_evals;
}

} // namespace threert_rhi

extern "C" {

uint32_t tr_rhi_register_skin_rig(
    uint64_t handle,
    uint32_t rig_id,
    const TrRhiSkinRigBone *bones,
    uint32_t bone_count,
    const uint32_t *bone_map,
    uint32_t bone_map_count)
{
    if (!handle || rig_id >= TR_RHI_MAX_SKIN_RIGS || !bones || bone_count == 0u || bone_count > TR_RHI_MAX_BONES) {
        return 0u;
    }
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->gpu_skin) return 0u;
    auto &gs = *ctx->scene->gpu_skin;

    auto &hdr = gs.cpu_rig_headers[rig_id];
    const bool was_registered = (hdr.bone_count > 0u);

    // Append or reuse in-place if same/smaller bone_count
    uint32_t bone_off = 0u;
    if (was_registered && bone_count <= hdr.bone_count &&
        static_cast<size_t>(hdr.bone_offset) + bone_count <= gs.cpu_rig_bones.size())
    {
        bone_off = hdr.bone_offset;
        std::memcpy(gs.cpu_rig_bones.data() + bone_off, bones, static_cast<size_t>(bone_count) * sizeof(TrRhiSkinRigBone));
    } else {
        bone_off = static_cast<uint32_t>(gs.cpu_rig_bones.size());
        gs.cpu_rig_bones.insert(gs.cpu_rig_bones.end(), bones, bones + bone_count);
    }

    uint32_t map_off = 0u;
    uint32_t map_cnt = 0u;
    if (bone_map && bone_map_count > 0u) {
        map_cnt = std::min<uint32_t>(bone_map_count, TR_RHI_MAX_BONES);
        if (was_registered && map_cnt <= hdr.map_count &&
            static_cast<size_t>(hdr.map_offset) + map_cnt <= gs.cpu_bone_maps.size())
        {
            map_off = hdr.map_offset;
            std::memcpy(gs.cpu_bone_maps.data() + map_off, bone_map, static_cast<size_t>(map_cnt) * sizeof(uint32_t));
        } else {
            map_off = static_cast<uint32_t>(gs.cpu_bone_maps.size());
            gs.cpu_bone_maps.insert(gs.cpu_bone_maps.end(), bone_map, bone_map + map_cnt);
        }
        gs.bone_maps_dirty = true;
    }

    hdr.bone_offset = bone_off;
    hdr.bone_count  = bone_count;
    hdr.map_offset  = map_off;
    hdr.map_count   = map_cnt;

    if (!was_registered) ++gs.rigs_registered;
    gs.rig_bones_dirty = true;
    gs.rig_headers_dirty = true;
    ctx->scene->phase12_stats.gpu_skin_rigs_registered = gs.rigs_registered;
    return 1u;
}

uint32_t tr_rhi_register_skin_clip(
    uint64_t handle,
    uint32_t clip_id,
    uint32_t bone_count,
    uint32_t frame_count,
    float fps,
    const TrRhiSkinKeyframe *keyframes,
    size_t keyframe_count)
{
    if (!handle || clip_id >= TR_RHI_MAX_SKIN_CLIPS || !keyframes ||
        bone_count == 0u || bone_count > TR_RHI_MAX_BONES || frame_count == 0u) {
        return 0u;
    }
    const size_t expected = static_cast<size_t>(bone_count) * static_cast<size_t>(frame_count);
    if (expected == 0u || keyframe_count < expected || expected > 524288u) {
        return 0u;
    }
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->gpu_skin) return 0u;
    auto &gs = *ctx->scene->gpu_skin;

    auto &hdr = gs.cpu_clip_headers[clip_id];
    const bool was_registered = (hdr.frame_count > 0u);
    const size_t prev_count = static_cast<size_t>(hdr.bone_count) * static_cast<size_t>(hdr.frame_count);

    uint32_t key_off = 0u;
    if (was_registered && expected <= prev_count &&
        static_cast<size_t>(hdr.key_offset) + expected <= gs.cpu_keyframes.size())
    {
        key_off = hdr.key_offset;
        std::memcpy(gs.cpu_keyframes.data() + key_off, keyframes, expected * sizeof(TrRhiSkinKeyframe));
    } else {
        // Hard guard against unbounded VRAM growth (max 16M keyframes = 512 MiB)
        if (gs.cpu_keyframes.size() + expected > 8388608u) return 0u;
        key_off = static_cast<uint32_t>(gs.cpu_keyframes.size());
        gs.cpu_keyframes.insert(gs.cpu_keyframes.end(), keyframes, keyframes + expected);
    }

    hdr.key_offset  = key_off;
    hdr.bone_count  = bone_count;
    hdr.frame_count = frame_count;
    hdr.fps         = (fps > 0.1f && std::isfinite(fps)) ? fps : 30.0f;

    if (!was_registered) ++gs.clips_registered;
    gs.keyframes_dirty = true;
    gs.clip_headers_dirty = true;
    ctx->scene->phase12_stats.gpu_skin_clips_registered = gs.clips_registered;
    return 1u;
}

uint32_t tr_rhi_set_gpu_skin_evals(
    uint64_t handle,
    const TrRhiGpuSkinEvalReq *reqs,
    uint32_t count)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->gpu_skin) return 0u;
    auto &sc = *ctx->scene;
    auto &gs = *sc.gpu_skin;

    gs.pending_evals.clear();
    if (!reqs || count == 0u) return 1u;

    const uint32_t n = std::min<uint32_t>(count, TR_RHI_MAX_SKIN_SLOTS);
    gs.pending_evals.reserve(n);
    uint64_t seen_eval[(TR_RHI_MAX_SKIN_SLOTS + 63u) / 64u] = {};
    for (uint32_t i = 0u; i < n; ++i) {
        const auto &r = reqs[i];
        if (r.skin_slot >= TR_RHI_MAX_SKIN_SLOTS || r.rig_id >= TR_RHI_MAX_SKIN_RIGS) continue;
        if (gs.cpu_rig_headers[r.rig_id].bone_count == 0u) continue;
        const size_t word = r.skin_slot >> 6u;
        const uint64_t bit = 1ull << (r.skin_slot & 63u);
        if ((seen_eval[word] & bit) != 0ull) continue;
        seen_eval[word] |= bit;
        TrRhiGpuSkinEvalReq copy = r;
        if (!sc.skin_slot_seen[r.skin_slot]) {
            copy.flags |= 1u; // reset_prev on first frame seen so TAAU motion vectors start clean
            sc.skin_slot_seen[r.skin_slot] = true;
        }
        const uint16_t nb = static_cast<uint16_t>(
            ((copy.flags & 2u) != 0u && gs.cpu_rig_headers[r.rig_id].map_count > 0u)
                ? gs.cpu_rig_headers[r.rig_id].map_count
                : gs.cpu_rig_headers[r.rig_id].bone_count);
        if (nb > sc.skin_slot_bone_count[r.skin_slot]) {
            sc.skin_slot_bone_count[r.skin_slot] = nb;
        }
        // Prevent any stale CPU dirty bit from clobbering a GPU-evaluated skin slot
        sc.skin_slot_dirty_curr[word] &= ~bit;
        sc.skin_slot_dirty_prev[word] &= ~bit;
        sc.skin_slot_updated_frame[word] &= ~bit;
        sc.any_skin_active = true;
        threert_rhi::rt_mark_skin_slot_dirty(*ctx, r.skin_slot);
        gs.pending_evals.push_back(copy);
    }
    return 1u;
}

uint32_t tr_rhi_clear_gpu_skin_assets(uint64_t handle) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->gpu_skin) return 0u;
    auto &gs = *ctx->scene->gpu_skin;
    gs.cpu_rig_bones.clear();
    gs.cpu_bone_maps.clear();
    gs.cpu_keyframes.clear();
    std::fill(gs.cpu_rig_headers.begin(), gs.cpu_rig_headers.end(), threert_rhi::GpuSkinRigHeader{});
    std::fill(gs.cpu_clip_headers.begin(), gs.cpu_clip_headers.end(), threert_rhi::GpuSkinClipHeader{});
    gs.pending_evals.clear();
    std::memset(ctx->scene->skin_slot_seen, 0, sizeof(ctx->scene->skin_slot_seen));
    gs.rigs_registered = 0u;
    gs.clips_registered = 0u;
    gs.last_eval_count = 0u;
    gs.last_pass_us = 0u;
    gs.rig_headers_dirty = true;
    gs.clip_headers_dirty = true;
    ctx->scene->phase12_stats.gpu_skin_active = 0u;
    ctx->scene->phase12_stats.gpu_skin_rigs_registered = 0u;
    ctx->scene->phase12_stats.gpu_skin_clips_registered = 0u;
    ctx->scene->phase12_stats.gpu_skin_slots_evaluated = 0u;
    ctx->scene->phase12_stats.gpu_skin_pass_us = 0u;
    return 1u;
}

uint32_t tr_rhi_configure_phase12(uint64_t handle, const TrRhiPhase12Config *cfg) {
    if (!handle || !cfg) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    TrRhiPhase12Config next = *cfg;
    next.gpu_skin_enabled = next.gpu_skin_enabled ? 1u : 0u;
    ctx->scene->phase12_cfg = next;
    return 1u;
}

uint32_t tr_rhi_phase12_stats(uint64_t handle, TrRhiPhase12Stats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) {
        *stats_out = {};
        stats_out->gpu_skin_max_slots = TR_RHI_MAX_SKIN_SLOTS;
        return 1u;
    }
    *stats_out = ctx->scene->phase12_stats;
    return 1u;
}

} // extern "C"
