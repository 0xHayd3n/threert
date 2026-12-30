// Three-Rattle Native Physics (`threert_physics`) — Phase 6B Jolt Physics v5.3.0 C-ABI Backend
// Multithreaded rigid-body dynamics, Steam .TED HeightFieldShape + walkable blast craters,
// breaking capital-ship hull sections, vehicle wreck pushing, and articulated SwingTwist ragdolls.
#include "jolt_api.h"

#include <Jolt/Jolt.h>
#include <Jolt/RegisterTypes.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/HeightFieldShape.h>
#include <Jolt/Physics/Collision/RayCast.h>
#include <Jolt/Physics/Collision/CastResult.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Body/BodyActivationListener.h>
#include <Jolt/Physics/Constraints/SwingTwistConstraint.h>
#include <Jolt/Physics/Constraints/HingeConstraint.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace threert_jolt {

namespace Layers {
static constexpr JPH::ObjectLayer NON_MOVING = 0;
static constexpr JPH::ObjectLayer MOVING     = 1;
static constexpr JPH::ObjectLayer NUM_LAYERS = 2;
} // namespace Layers

namespace BroadPhaseLayers {
static constexpr JPH::BroadPhaseLayer NON_MOVING(0);
static constexpr JPH::BroadPhaseLayer MOVING(1);
static constexpr uint32_t NUM_LAYERS = 2;
} // namespace BroadPhaseLayers

class BPLayerInterfaceImpl final : public JPH::BroadPhaseLayerInterface {
public:
    BPLayerInterfaceImpl() {
        m_map[Layers::NON_MOVING] = BroadPhaseLayers::NON_MOVING;
        m_map[Layers::MOVING]     = BroadPhaseLayers::MOVING;
    }
    JPH::uint GetNumBroadPhaseLayers() const override { return BroadPhaseLayers::NUM_LAYERS; }
    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer inLayer) const override {
        return m_map[inLayer < Layers::NUM_LAYERS ? inLayer : 0];
    }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char *GetBroadPhaseLayerName(JPH::BroadPhaseLayer inLayer) const override {
        return (inLayer == BroadPhaseLayers::NON_MOVING) ? "NON_MOVING" : "MOVING";
    }
#endif
private:
    JPH::BroadPhaseLayer m_map[Layers::NUM_LAYERS];
};

class ObjectVsBroadPhaseLayerFilterImpl final : public JPH::ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer inLayer1, JPH::BroadPhaseLayer inLayer2) const override {
        if (inLayer1 == Layers::NON_MOVING) return inLayer2 == BroadPhaseLayers::MOVING;
        return true;
    }
};

class ObjectLayerPairFilterImpl final : public JPH::ObjectLayerPairFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer inObject1, JPH::ObjectLayer inObject2) const override {
        if (inObject1 == Layers::NON_MOVING) return inObject2 == Layers::MOVING;
        return true;
    }
};

static std::mutex g_jolt_init_mtx;
static uint32_t   g_jolt_refcount = 0u;

static void jolt_trace_impl(const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    std::fprintf(stderr, "[threert_jolt] ");
    std::vfprintf(stderr, fmt, args);
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
    va_end(args);
}

#ifdef JPH_ENABLE_ASSERTS
static bool jolt_assert_failed_impl(const char *expr, const char *msg, const char *file, JPH::uint line) {
    std::fprintf(stderr, "[threert_jolt][ASSERT] %s:%u: (%s) %s\n", file, line, expr, msg ? msg : "");
    std::fflush(stderr);
    return true;
}
#endif

static void jolt_global_acquire() {
    std::lock_guard<std::mutex> lk(g_jolt_init_mtx);
    if (g_jolt_refcount == 0u) {
        JPH::RegisterDefaultAllocator();
        JPH::Trace = jolt_trace_impl;
#ifdef JPH_ENABLE_ASSERTS
        JPH::AssertFailed = jolt_assert_failed_impl;
#endif
        JPH::Factory::sInstance = new JPH::Factory();
        JPH::RegisterTypes();
    }
    ++g_jolt_refcount;
}

static void jolt_global_release() {
    std::lock_guard<std::mutex> lk(g_jolt_init_mtx);
    if (g_jolt_refcount == 0u) return;
    --g_jolt_refcount;
    if (g_jolt_refcount == 0u) {
        JPH::UnregisterTypes();
        delete JPH::Factory::sInstance;
        JPH::Factory::sInstance = nullptr;
    }
}

static inline uint64_t now_us() {
    auto t = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t).count());
}

struct BodyEntry {
    JPH::BodyID jid;
    uint32_t    flags = 0u; // bit0=valid, bit1=dynamic, bit2=debris, bit3=ragdoll
};

struct JoltContext {
    JPH_OVERRIDE_NEW_DELETE

    std::unique_ptr<JPH::TempAllocatorImplWithMallocFallback> temp_alloc;
    std::unique_ptr<JPH::JobSystemThreadPool>                 job_sys;
    BPLayerInterfaceImpl                        bp_layer;
    ObjectVsBroadPhaseLayerFilterImpl           obj_vs_bp;
    ObjectLayerPairFilterImpl                   obj_vs_obj;
    JPH::PhysicsSystem                          physics;

    uint32_t worker_threads = 1u;
    uint32_t next_id = 1u;
    std::unordered_map<uint32_t, BodyEntry>     bodies;
    std::unordered_map<uint32_t, uint32_t>      jolt_raw_to_user;
    std::vector<JPH::Ref<JPH::Constraint>>      constraints;

    // Heightfield state for walkable blast crater carving
    bool               has_terrain = false;
    JPH::BodyID        terrain_jid;
    uint32_t           terrain_user_id = 0u;
    uint32_t           hf_size = 0u;
    float              hf_world_size = 100.0f;
    float              hf_scale = 1.0f;
    float              hf_mean = 0.0f;
    float              hf_y_offset = 0.0f;
    std::vector<float> hf_samples; // world-space Y heights (size * size)

    uint32_t dynamic_count = 0u;
    uint32_t static_count = 0u;
    uint32_t hull_debris_pieces = 0u;
    uint32_t craters_carved = 0u;
    uint32_t articulated_rigs_spawned = 0u;
    uint32_t articulated_bodies_total = 0u;
    uint32_t split_pairs_spawned = 0u;
    uint64_t last_step_us = 0u;
    uint64_t total_steps = 0u;

    ~JoltContext() {
        auto &bi = physics.GetBodyInterface();
        for (auto &c : constraints) {
            if (c) physics.RemoveConstraint(c.GetPtr());
        }
        constraints.clear();
        for (auto &kv : bodies) {
            if (!kv.second.jid.IsInvalid()) {
                bi.RemoveBody(kv.second.jid);
                bi.DestroyBody(kv.second.jid);
            }
        }
        bodies.clear();
    }
};

static uint32_t register_body(JoltContext &ctx, JPH::BodyID jid, uint32_t flags) {
    uint32_t uid = ctx.next_id++;
    ctx.bodies[uid] = { jid, flags | 1u };
    ctx.jolt_raw_to_user[jid.GetIndexAndSequenceNumber()] = uid;
    if (flags & 2u) ++ctx.dynamic_count;
    else ++ctx.static_count;
    return uid;
}

static bool rebuild_heightfield_body(JoltContext &ctx) {
    if (ctx.hf_size < 2u || ctx.hf_samples.size() < static_cast<size_t>(ctx.hf_size) * ctx.hf_size) {
        return false;
    }
    auto &bi = ctx.physics.GetBodyInterface();
    if (ctx.has_terrain && !ctx.terrain_jid.IsInvalid()) {
        bi.RemoveBody(ctx.terrain_jid);
        bi.DestroyBody(ctx.terrain_jid);
        ctx.jolt_raw_to_user.erase(ctx.terrain_jid.GetIndexAndSequenceNumber());
        ctx.bodies.erase(ctx.terrain_user_id);
        if (ctx.static_count > 0u) --ctx.static_count;
        ctx.has_terrain = false;
    }

    const float half = ctx.hf_world_size * 0.5f;
    const float step = ctx.hf_world_size / static_cast<float>(ctx.hf_size - 1u);
    JPH::HeightFieldShapeSettings hf_settings(
        ctx.hf_samples.data(),
        JPH::Vec3(-half, 0.0f, -half),
        JPH::Vec3(step, 1.0f, step),
        ctx.hf_size);
    hf_settings.SetEmbedded();
    hf_settings.mBlockSize = 2u;
    hf_settings.mBitsPerSample = 8u;

    JPH::ShapeSettings::ShapeResult res = hf_settings.Create();
    if (res.HasError()) return false;

    JPH::BodyCreationSettings bcs(
        res.Get(),
        JPH::RVec3::sZero(),
        JPH::Quat::sIdentity(),
        JPH::EMotionType::Static,
        Layers::NON_MOVING);
    bcs.mFriction = 0.75f;
    bcs.mRestitution = 0.15f;

    JPH::BodyID jid = bi.CreateAndAddBody(bcs, JPH::EActivation::DontActivate);
    if (jid.IsInvalid()) return false;

    ctx.terrain_jid = jid;
    ctx.terrain_user_id = register_body(ctx, jid, 0u);
    ctx.has_terrain = true;
    ctx.physics.OptimizeBroadPhase();
    return true;
}

static uint32_t add_shape_body(
    JoltContext &ctx,
    JPH::ShapeRefC shape,
    uint32_t motion_type,
    float px, float py, float pz,
    float mass, float restitution, float friction,
    uint32_t extra_flags)
{
    JPH::EMotionType mt = JPH::EMotionType::Static;
    JPH::ObjectLayer layer = Layers::NON_MOVING;
    JPH::EActivation act = JPH::EActivation::DontActivate;
    uint32_t flags = extra_flags;
    if (motion_type == TR_JOLT_MOTION_KINEMATIC) {
        mt = JPH::EMotionType::Kinematic;
        layer = Layers::MOVING;
        act = JPH::EActivation::Activate;
    } else if (motion_type == TR_JOLT_MOTION_DYNAMIC) {
        mt = JPH::EMotionType::Dynamic;
        layer = Layers::MOVING;
        act = JPH::EActivation::Activate;
        flags |= 2u;
    }

    JPH::BodyCreationSettings bcs(shape, JPH::RVec3(px, py, pz), JPH::Quat::sIdentity(), mt, layer);
    bcs.mRestitution = std::clamp(restitution, 0.0f, 1.0f);
    bcs.mFriction = std::clamp(friction, 0.0f, 2.0f);
    if (mt == JPH::EMotionType::Dynamic) {
        bcs.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
        bcs.mMassPropertiesOverride.mMass = (mass > 0.001f) ? mass : 1.0f;
        bcs.mLinearDamping = 0.04f;
        bcs.mAngularDamping = 0.06f;
    }

    auto &bi = ctx.physics.GetBodyInterface();
    JPH::BodyID jid = bi.CreateAndAddBody(bcs, act);
    if (jid.IsInvalid()) return 0u;
    return register_body(ctx, jid, flags);
}

} // namespace threert_jolt

extern "C" {

uint64_t tr_jolt_create(float gravity_y, uint32_t max_bodies, uint32_t worker_threads) {
    threert_jolt::jolt_global_acquire();
    auto ctx = std::make_unique<threert_jolt::JoltContext>();

    const uint32_t hw = std::max(1u, std::thread::hardware_concurrency());
    uint32_t threads = (worker_threads > 0u) ? worker_threads : std::min(std::max(hw - 1u, 1u), 8u);
    ctx->worker_threads = threads;

    ctx->temp_alloc = std::make_unique<JPH::TempAllocatorImplWithMallocFallback>(16u * 1024u * 1024u);
    ctx->job_sys    = std::make_unique<JPH::JobSystemThreadPool>(JPH::cMaxPhysicsJobs, JPH::cMaxPhysicsBarriers, static_cast<int>(threads));

    const uint32_t mb = std::max(max_bodies, 2048u);
    const uint32_t max_pairs = mb * 4u;
    const uint32_t max_contacts = mb * 4u;
    ctx->physics.Init(mb, 0u, max_pairs, max_contacts, ctx->bp_layer, ctx->obj_vs_bp, ctx->obj_vs_obj);
    ctx->physics.SetGravity(JPH::Vec3(0.0f, gravity_y, 0.0f));
    return reinterpret_cast<uint64_t>(ctx.release());
}

void tr_jolt_destroy(uint64_t handle) {
    if (!handle) return;
    auto *ctx = reinterpret_cast<threert_jolt::JoltContext *>(handle);
    delete ctx;
    threert_jolt::jolt_global_release();
}

uint32_t tr_jolt_set_heightfield(
    uint64_t handle,
    uint32_t size,
    float world_size,
    float height_scale,
    float mean_h,
    float y_offset,
    const float *heights,
    size_t height_count)
{
    if (!handle || !heights || size < 2u) return 0u;
    auto *ctx = reinterpret_cast<threert_jolt::JoltContext *>(handle);
    const size_t needed = static_cast<size_t>(size) * size;
    if (height_count < needed) return 0u;

    // Jolt HeightFieldShape requires power-of-2 sample count; Steam .TED maps are often 2^N+1 (e.g. 65, 129).
    uint32_t target_sz = size;
    if ((size & (size - 1u)) != 0u) {
        uint32_t p = 4u;
        while (p * 2u <= size && p < 256u) p *= 2u;
        target_sz = p;
    }

    ctx->hf_size = target_sz;
    ctx->hf_world_size = (world_size > 1.0f) ? world_size : 100.0f;
    ctx->hf_scale = height_scale;
    ctx->hf_mean = mean_h;
    ctx->hf_y_offset = y_offset;
    ctx->hf_samples.resize(static_cast<size_t>(target_sz) * target_sz);
    if (target_sz == size) {
        for (size_t i = 0u; i < needed; ++i) {
            ctx->hf_samples[i] = y_offset + (heights[i] - mean_h) * height_scale;
        }
    } else {
        const float inv = static_cast<float>(size - 1u) / static_cast<float>(target_sz - 1u);
        for (uint32_t z = 0u; z < target_sz; ++z) {
            const float fz = static_cast<float>(z) * inv;
            const uint32_t z0 = std::min(static_cast<uint32_t>(fz), size - 1u);
            const uint32_t z1 = std::min(z0 + 1u, size - 1u);
            const float tz = fz - static_cast<float>(z0);
            for (uint32_t x = 0u; x < target_sz; ++x) {
                const float fx = static_cast<float>(x) * inv;
                const uint32_t x0 = std::min(static_cast<uint32_t>(fx), size - 1u);
                const uint32_t x1 = std::min(x0 + 1u, size - 1u);
                const float tx = fx - static_cast<float>(x0);
                const float h00 = heights[static_cast<size_t>(z0) * size + x0];
                const float h10 = heights[static_cast<size_t>(z0) * size + x1];
                const float h01 = heights[static_cast<size_t>(z1) * size + x0];
                const float h11 = heights[static_cast<size_t>(z1) * size + x1];
                const float h0 = h00 + (h10 - h00) * tx;
                const float h1 = h01 + (h11 - h01) * tx;
                const float h = h0 + (h1 - h0) * tz;
                ctx->hf_samples[static_cast<size_t>(z) * target_sz + x] = y_offset + (h - mean_h) * height_scale;
            }
        }
    }
    return threert_jolt::rebuild_heightfield_body(*ctx) ? 1u : 0u;
}

uint32_t tr_jolt_carve_crater(uint64_t handle, float cx, float cz, float radius, float depth) {
    if (!handle || radius <= 0.1f || depth <= 0.01f) return 0u;
    auto *ctx = reinterpret_cast<threert_jolt::JoltContext *>(handle);
    if (!ctx->has_terrain || ctx->hf_size < 2u) return 0u;

    const float half = ctx->hf_world_size * 0.5f;
    const float step = ctx->hf_world_size / static_cast<float>(ctx->hf_size - 1u);
    const float rim_outer = radius * 1.32f;
    bool touched = false;

    for (uint32_t z = 0u; z < ctx->hf_size; ++z) {
        const float wz = -half + static_cast<float>(z) * step;
        const float dz = wz - cz;
        if (std::fabs(dz) > rim_outer) continue;
        for (uint32_t x = 0u; x < ctx->hf_size; ++x) {
            const float wx = -half + static_cast<float>(x) * step;
            const float dx = wx - cx;
            const float dist = std::sqrt(dx * dx + dz * dz);
            if (dist >= rim_outer) continue;
            float &h = ctx->hf_samples[static_cast<size_t>(z) * ctx->hf_size + x];
            if (dist < radius) {
                // Smooth parabolic blast bowl
                const float t = dist / radius;
                const float bowl = (1.0f - t * t);
                h -= depth * bowl;
            } else {
                // Subtle raised earthen crater lip
                const float rt = (dist - radius) / (rim_outer - radius);
                const float rim = std::sin(rt * 3.14159265f);
                h += depth * 0.16f * rim;
            }
            touched = true;
        }
    }
    if (!touched) return 0u;
    if (!threert_jolt::rebuild_heightfield_body(*ctx)) return 0u;

    // Wake nearby dynamic bodies so units/wrecks settle naturally into the freshly carved crater!
    auto &bi = ctx->physics.GetBodyInterface();
    for (const auto &kv : ctx->bodies) {
        if ((kv.second.flags & 2u) != 0u) {
            JPH::RVec3 p = bi.GetCenterOfMassPosition(kv.second.jid);
            float dx = static_cast<float>(p.GetX()) - cx;
            float dz = static_cast<float>(p.GetZ()) - cz;
            if (dx * dx + dz * dz <= rim_outer * rim_outer * 2.0f) {
                bi.ActivateBody(kv.second.jid);
            }
        }
    }
    ++ctx->craters_carved;
    return 1u;
}

uint32_t tr_jolt_add_box(
    uint64_t handle, uint32_t motion_type,
    float px, float py, float pz,
    float hx, float hy, float hz,
    float mass, float restitution, float friction)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_jolt::JoltContext *>(handle);
    JPH::ShapeRefC sh = new JPH::BoxShape(JPH::Vec3(std::max(hx, 0.05f), std::max(hy, 0.05f), std::max(hz, 0.05f)));
    return threert_jolt::add_shape_body(*ctx, sh, motion_type, px, py, pz, mass, restitution, friction, 0u);
}

uint32_t tr_jolt_add_sphere(
    uint64_t handle, uint32_t motion_type,
    float px, float py, float pz,
    float radius,
    float mass, float restitution, float friction)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_jolt::JoltContext *>(handle);
    JPH::ShapeRefC sh = new JPH::SphereShape(std::max(radius, 0.05f));
    return threert_jolt::add_shape_body(*ctx, sh, motion_type, px, py, pz, mass, restitution, friction, 0u);
}

uint32_t tr_jolt_add_capsule(
    uint64_t handle, uint32_t motion_type,
    float px, float py, float pz,
    float radius, float half_height,
    float mass, float restitution, float friction)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_jolt::JoltContext *>(handle);
    JPH::ShapeRefC sh = new JPH::CapsuleShape(std::max(half_height, 0.05f), std::max(radius, 0.05f));
    return threert_jolt::add_shape_body(*ctx, sh, motion_type, px, py, pz, mass, restitution, friction, 0u);
}

uint32_t tr_jolt_spawn_hull_breakage(
    uint64_t handle,
    float cx, float cy, float cz,
    float hull_hx, float hull_hy, float hull_hz,
    uint32_t piece_count,
    float explosion_impulse,
    uint32_t *out_ids,
    size_t out_cap)
{
    if (!handle || piece_count == 0u) return 0u;
    auto *ctx = reinterpret_cast<threert_jolt::JoltContext *>(handle);
    const uint32_t count = std::clamp(piece_count, 2u, 256u);
    const uint32_t cols = (count <= 4u)
        ? ((count >= 4u) ? 2u : 1u)
        : std::max(2u, static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(count)))));
    const uint32_t rows = (count + cols - 1u) / cols;

    const float sub_hx = std::max(hull_hx / static_cast<float>(cols) * 0.85f, 0.25f);
    const float sub_hy = std::max(hull_hy * 0.72f, 0.20f);
    const float sub_hz = std::max(hull_hz / static_cast<float>(rows) * 0.85f, 0.25f);

    auto &bi = ctx->physics.GetBodyInterface();
    uint32_t spawned = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t c = i % cols;
        const uint32_t r = i / cols;
        const float fx = (cols > 1u) ? ((static_cast<float>(c) / (cols - 1u)) * 2.0f - 1.0f) : 0.0f;
        const float fz = (rows > 1u) ? ((static_cast<float>(r) / (rows - 1u)) * 2.0f - 1.0f) : 0.0f;
        const float ox = fx * (hull_hx * 0.55f);
        const float oy = ((i & 1u) ? 0.35f : -0.25f) * hull_hy;
        const float oz = fz * (hull_hz * 0.55f);

        JPH::ShapeRefC sh = new JPH::BoxShape(JPH::Vec3(sub_hx, sub_hy, sub_hz));
        const float mass = std::max(sub_hx * sub_hy * sub_hz * 18.0f, 8.0f);
        uint32_t uid = threert_jolt::add_shape_body(*ctx, sh, TR_JOLT_MOTION_DYNAMIC, cx + ox, cy + oy, cz + oz, mass, 0.22f, 0.65f, 4u);
        if (uid == 0u) break;

        auto it = ctx->bodies.find(uid);
        if (it != ctx->bodies.end()) {
            JPH::Vec3 dir(ox, oy + 0.35f, oz);
            float dlen = dir.Length();
            dir = (dlen > 0.01f) ? (dir / dlen) : JPH::Vec3(0.0f, 1.0f, 0.0f);
            bi.AddImpulse(it->second.jid, dir * (explosion_impulse * mass));
            // Deterministic off-axis spin so fractured hull debris sections tumble dynamically
            JPH::Vec3 spin(
                (static_cast<float>((i * 37u) % 11u) - 5.0f) * 0.45f,
                (static_cast<float>((i * 53u) % 11u) - 5.0f) * 0.35f,
                (static_cast<float>((i * 71u) % 11u) - 5.0f) * 0.55f);
            bi.SetAngularVelocity(it->second.jid, spin);
        }
        if (out_ids && spawned < out_cap) out_ids[spawned] = uid;
        ++spawned;
        ++ctx->hull_debris_pieces;
    }
    return spawned;
}

uint32_t tr_jolt_spawn_ragdoll(
    uint64_t handle,
    float px, float py, float pz,
    float imp_x, float imp_y, float imp_z,
    uint32_t *out_ids,
    size_t out_cap)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_jolt::JoltContext *>(handle);

    // 5-part articulated humanoid ragdoll: pelvis, torso, head, left leg, right leg
    struct PartSpec {
        float ox, oy, oz;
        float r, hh, mass;
    };
    const PartSpec parts[5] = {
        {  0.00f, 0.90f, 0.00f, 0.16f, 0.10f, 18.0f }, // 0: pelvis
        {  0.00f, 1.32f, 0.00f, 0.17f, 0.18f, 24.0f }, // 1: torso
        {  0.00f, 1.72f, 0.00f, 0.12f, 0.06f,  6.0f }, // 2: head
        { -0.14f, 0.44f, 0.00f, 0.09f, 0.28f, 12.0f }, // 3: left leg
        {  0.14f, 0.44f, 0.00f, 0.09f, 0.28f, 12.0f }, // 4: right leg
    };

    uint32_t uids[5] = {};
    JPH::BodyID jids[5];
    for (int i = 0; i < 5; ++i) {
        JPH::ShapeRefC sh = new JPH::CapsuleShape(parts[i].hh, parts[i].r);
        uids[i] = threert_jolt::add_shape_body(
            *ctx, sh, TR_JOLT_MOTION_DYNAMIC,
            px + parts[i].ox, py + parts[i].oy, pz + parts[i].oz,
            parts[i].mass, 0.18f, 0.72f, 8u);
        if (uids[i] == 0u) return 0u;
        jids[i] = ctx->bodies[uids[i]].jid;
        if (out_ids && static_cast<size_t>(i) < out_cap) out_ids[i] = uids[i];
    }

    auto &bi = ctx->physics.GetBodyInterface();
    auto &lock_if = ctx->physics.GetBodyLockInterfaceNoLock();

    auto connect_joint = [&](int a, int b, float ax, float ay, float az, float half_cone_rad) {
        JPH::BodyLockWrite la(lock_if, jids[a]);
        JPH::BodyLockWrite lb(lock_if, jids[b]);
        if (!la.Succeeded() || !lb.Succeeded()) return;
        JPH::SwingTwistConstraintSettings cs;
        cs.SetEmbedded();
        cs.mSpace = JPH::EConstraintSpace::WorldSpace;
        cs.mPosition1 = cs.mPosition2 = JPH::RVec3(ax, ay, az);
        cs.mTwistAxis1 = cs.mTwistAxis2 = JPH::Vec3(0.0f, 1.0f, 0.0f);
        cs.mPlaneAxis1 = cs.mPlaneAxis2 = JPH::Vec3(1.0f, 0.0f, 0.0f);
        cs.mNormalHalfConeAngle = half_cone_rad;
        cs.mPlaneHalfConeAngle  = half_cone_rad;
        cs.mTwistMinAngle = -0.45f;
        cs.mTwistMaxAngle =  0.45f;
        JPH::Ref<JPH::Constraint> c = cs.Create(la.GetBody(), lb.GetBody());
        if (c) {
            ctx->physics.AddConstraint(c.GetPtr());
            ctx->constraints.push_back(c);
        }
    };

    connect_joint(0, 1, px,          py + 1.10f, pz, 0.55f); // pelvis -> torso
    connect_joint(1, 2, px,          py + 1.56f, pz, 0.65f); // torso  -> head
    connect_joint(0, 3, px - 0.14f,  py + 0.78f, pz, 0.85f); // pelvis -> L leg
    connect_joint(0, 4, px + 0.14f,  py + 0.78f, pz, 0.85f); // pelvis -> R leg

    if (imp_x != 0.0f || imp_y != 0.0f || imp_z != 0.0f) {
        bi.AddImpulse(jids[1], JPH::Vec3(imp_x, imp_y, imp_z));
        bi.AddImpulse(jids[0], JPH::Vec3(imp_x * 0.55f, imp_y * 0.55f, imp_z * 0.55f));
    }
    return 5u;
}

uint32_t tr_jolt_spawn_articulated_rig(
    uint64_t handle,
    float px, float py, float pz,
    float chassis_hx, float chassis_hy, float chassis_hz,
    uint32_t leg_count,
    float leg_length,
    float imp_x, float imp_y, float imp_z,
    uint32_t *out_ids,
    size_t out_cap)
{
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_jolt::JoltContext *>(handle);
    const uint32_t legs = (leg_count >= 4u) ? 4u : 2u;
    const float hx = std::max(chassis_hx, 0.8f);
    const float hy = std::max(chassis_hy, 0.6f);
    const float hz = std::max(chassis_hz, 0.8f);
    const float llen = std::max(leg_length, 1.5f);
    const float seg_hh = std::max(llen * 0.24f, 0.25f);
    const float leg_r  = std::max(std::min(hx, hz) * 0.16f, 0.18f);

    const float chassis_y = py + llen + hy * 0.65f;
    const float chassis_mass = std::clamp(hx * hy * hz * 22.0f, 35.0f, 1800.0f);
    const float limb_mass = std::max(chassis_mass * 0.07f, 6.0f);

    std::vector<uint32_t> uids;
    std::vector<JPH::BodyID> jids;
    uids.reserve(1u + legs * 2u);
    jids.reserve(1u + legs * 2u);

    JPH::ShapeRefC chassis_sh = new JPH::BoxShape(JPH::Vec3(hx, hy, hz));
    const uint32_t chassis_uid = threert_jolt::add_shape_body(
        *ctx, chassis_sh, TR_JOLT_MOTION_DYNAMIC,
        px, chassis_y, pz,
        chassis_mass, 0.12f, 0.78f,
        TR_JOLT_FLAG_ARTICULATED_CHASSIS | TR_JOLT_FLAG_DEBRIS);
    if (chassis_uid == 0u) return 0u;
    uids.push_back(chassis_uid);
    jids.push_back(ctx->bodies[chassis_uid].jid);

    auto &bi = ctx->physics.GetBodyInterface();
    auto &lock_if = ctx->physics.GetBodyLockInterfaceNoLock();

    auto connect_hip = [&](JPH::BodyID a, JPH::BodyID b, float ax, float ay, float az) {
        JPH::BodyLockWrite la(lock_if, a);
        JPH::BodyLockWrite lb(lock_if, b);
        if (!la.Succeeded() || !lb.Succeeded()) return;
        JPH::SwingTwistConstraintSettings cs;
        cs.SetEmbedded();
        cs.mSpace = JPH::EConstraintSpace::WorldSpace;
        cs.mPosition1 = cs.mPosition2 = JPH::RVec3(ax, ay, az);
        cs.mTwistAxis1 = cs.mTwistAxis2 = JPH::Vec3(0.0f, -1.0f, 0.0f);
        cs.mPlaneAxis1 = cs.mPlaneAxis2 = JPH::Vec3(1.0f, 0.0f, 0.0f);
        cs.mNormalHalfConeAngle = 0.78f;
        cs.mPlaneHalfConeAngle  = 0.52f;
        cs.mTwistMinAngle = -0.35f;
        cs.mTwistMaxAngle =  0.35f;
        JPH::Ref<JPH::Constraint> c = cs.Create(la.GetBody(), lb.GetBody());
        if (c) {
            ctx->physics.AddConstraint(c.GetPtr());
            ctx->constraints.push_back(c);
        }
    };

    auto connect_knee = [&](JPH::BodyID a, JPH::BodyID b, float ax, float ay, float az) {
        JPH::BodyLockWrite la(lock_if, a);
        JPH::BodyLockWrite lb(lock_if, b);
        if (!la.Succeeded() || !lb.Succeeded()) return;
        JPH::HingeConstraintSettings hs;
        hs.SetEmbedded();
        hs.mSpace = JPH::EConstraintSpace::WorldSpace;
        hs.mPoint1 = hs.mPoint2 = JPH::RVec3(ax, ay, az);
        hs.mHingeAxis1 = hs.mHingeAxis2 = JPH::Vec3(1.0f, 0.0f, 0.0f);
        hs.mNormalAxis1 = hs.mNormalAxis2 = JPH::Vec3(0.0f, 0.0f, 1.0f);
        hs.mLimitsMin = -1.65f;
        hs.mLimitsMax =  0.35f;
        hs.mMaxFrictionTorque = limb_mass * 2.5f;
        JPH::Ref<JPH::Constraint> c = hs.Create(la.GetBody(), lb.GetBody());
        if (c) {
            ctx->physics.AddConstraint(c.GetPtr());
            ctx->constraints.push_back(c);
        }
    };

    for (uint32_t i = 0u; i < legs; ++i) {
        const float side_x = ((i & 1u) == 0u) ? -hx * 0.78f : hx * 0.78f;
        const float fore_z = (legs == 4u) ? ((i < 2u) ? (hz * 0.65f) : (-hz * 0.65f)) : 0.0f;
        const float hip_x = px + side_x;
        const float hip_y = chassis_y - hy * 0.75f;
        const float hip_z = pz + fore_z;
        const float knee_y = hip_y - llen * 0.50f;
        const float upper_y = hip_y - llen * 0.25f;
        const float lower_y = knee_y - llen * 0.25f;

        JPH::ShapeRefC limb_sh = new JPH::CapsuleShape(seg_hh, leg_r);
        const uint32_t upper_uid = threert_jolt::add_shape_body(
            *ctx, limb_sh, TR_JOLT_MOTION_DYNAMIC,
            hip_x, upper_y, hip_z,
            limb_mass, 0.14f, 0.80f,
            TR_JOLT_FLAG_ARTICULATED_LIMB | TR_JOLT_FLAG_RAGDOLL);
        const uint32_t lower_uid = threert_jolt::add_shape_body(
            *ctx, limb_sh, TR_JOLT_MOTION_DYNAMIC,
            hip_x, lower_y, hip_z,
            limb_mass * 0.85f, 0.14f, 0.86f,
            TR_JOLT_FLAG_ARTICULATED_LIMB | TR_JOLT_FLAG_RAGDOLL);
        if (upper_uid == 0u || lower_uid == 0u) break;

        const JPH::BodyID upper_jid = ctx->bodies[upper_uid].jid;
        const JPH::BodyID lower_jid = ctx->bodies[lower_uid].jid;
        connect_hip(jids[0], upper_jid, hip_x, hip_y, hip_z);
        connect_knee(upper_jid, lower_jid, hip_x, knee_y, hip_z);

        // Slight outward buckle on rear/struck legs so the rig collapses dramatically under gravity
        const float buckle_dir = ((i & 1u) == 0u) ? -1.0f : 1.0f;
        bi.AddImpulse(lower_jid, JPH::Vec3(buckle_dir * limb_mass * 4.5f, -limb_mass * 2.0f, fore_z * 0.35f * limb_mass));

        uids.push_back(upper_uid);
        uids.push_back(lower_uid);
        jids.push_back(upper_jid);
        jids.push_back(lower_jid);
    }

    // Apply destabilizing topple impulse & angular pitch/roll torque to the heavy chassis
    JPH::Vec3 topple_imp(
        (imp_x != 0.0f) ? imp_x : (chassis_mass * 2.2f),
        (imp_y != 0.0f) ? imp_y : (-chassis_mass * 1.4f),
        (imp_z != 0.0f) ? imp_z : (chassis_mass * 1.6f));
    bi.AddImpulse(jids[0], topple_imp);
    bi.SetAngularVelocity(jids[0], JPH::Vec3(0.45f, 0.18f, -0.68f));

    for (size_t i = 0u; i < uids.size(); ++i) {
        if (out_ids && i < out_cap) out_ids[i] = uids[i];
    }
    ++ctx->articulated_rigs_spawned;
    ctx->articulated_bodies_total += static_cast<uint32_t>(uids.size());
    ctx->hull_debris_pieces += static_cast<uint32_t>(uids.size());
    return static_cast<uint32_t>(uids.size());
}

uint32_t tr_jolt_spawn_split_bodies(
    uint64_t handle,
    float px, float py, float pz,
    const float rot_xyzw[4],
    float vx, float vy, float vz,
    const float plane_normal[3],
    float hx, float hy, float hz,
    float sep_impulse,
    uint32_t out_pair_ids[2])
{
    if (!handle || !out_pair_ids) return 0u;
    out_pair_ids[0] = 0u;
    out_pair_ids[1] = 0u;
    auto *ctx = reinterpret_cast<threert_jolt::JoltContext *>(handle);

    JPH::Vec3 pn(
        plane_normal ? plane_normal[0] : 0.0f,
        plane_normal ? plane_normal[1] : 0.0f,
        plane_normal ? plane_normal[2] : 1.0f);
    float plen = pn.Length();
    pn = (plen > 1e-5f) ? (pn / plen) : JPH::Vec3(0.0f, 0.0f, 1.0f);

    JPH::Quat q = JPH::Quat::sIdentity();
    if (rot_xyzw) {
        JPH::Vec4 qv(rot_xyzw[0], rot_xyzw[1], rot_xyzw[2], rot_xyzw[3]);
        float ql = qv.Length();
        if (ql > 1e-5f) q = JPH::Quat(qv.GetX() / ql, qv.GetY() / ql, qv.GetZ() / ql, qv.GetW() / ql);
    }

    const JPH::Vec3 world_n = q * pn;
    const float half_hx = std::max(hx * 0.55f, 0.5f);
    const float half_hy = std::max(hy * 0.72f, 0.4f);
    const float half_hz = std::max(hz * 0.55f, 0.5f);
    const float half_mass = std::clamp(half_hx * half_hy * half_hz * 16.0f, 20.0f, 4000.0f);
    const float sep_off = std::clamp(std::max(hx, hz) * 0.14f, 0.4f, 6.0f);
    const float imp_mag = std::max(sep_impulse, 4.0f);

    auto &bi = ctx->physics.GetBodyInterface();
    for (int side = 0; side < 2; ++side) {
        const float sgn = (side == 0) ? 1.0f : -1.0f;
        JPH::ShapeRefC sh = new JPH::BoxShape(JPH::Vec3(half_hx, half_hy, half_hz));
        const JPH::Vec3 off = world_n * (sgn * sep_off);
        const uint32_t uid = threert_jolt::add_shape_body(
            *ctx, sh, TR_JOLT_MOTION_DYNAMIC,
            px + off.GetX(), py + off.GetY(), pz + off.GetZ(),
            half_mass, 0.18f, 0.65f,
            TR_JOLT_FLAG_DEBRIS | TR_JOLT_FLAG_SPLIT_HALF);
        if (uid == 0u) return static_cast<uint32_t>(side);
        out_pair_ids[side] = uid;

        const JPH::BodyID jid = ctx->bodies[uid].jid;
        bi.SetRotation(jid, q, JPH::EActivation::Activate);
        bi.SetLinearVelocity(jid, JPH::Vec3(vx, vy, vz) + world_n * (sgn * imp_mag * 0.35f));
        // Equal-and-opposite seam separation recoil + realistic slow counter-roll torque
        JPH::Vec3 perp = world_n.Cross(JPH::Vec3(0.0f, 1.0f, 0.0f));
        if (perp.LengthSq() < 1e-4f) perp = world_n.Cross(JPH::Vec3(1.0f, 0.0f, 0.0f));
        perp = perp.Normalized();
        bi.SetAngularVelocity(jid, perp * (sgn * 0.38f) + world_n * (sgn * 0.16f));
        ++ctx->hull_debris_pieces;
    }

    ++ctx->split_pairs_spawned;
    return 2u;
}

uint32_t tr_jolt_extended_stats(uint64_t handle, TrJoltExtendedStats *stats_out) {
    if (!handle || !stats_out) return 0u;
    std::memset(stats_out, 0, sizeof(*stats_out));
    auto *ctx = reinterpret_cast<threert_jolt::JoltContext *>(handle);
    stats_out->articulated_rigs_spawned = ctx->articulated_rigs_spawned;
    stats_out->articulated_bodies_total = ctx->articulated_bodies_total;
    stats_out->split_pairs_spawned      = ctx->split_pairs_spawned;
    stats_out->active_constraints       = static_cast<uint32_t>(ctx->constraints.size());
    return 1u;
}

uint32_t tr_jolt_set_velocity(uint64_t handle, uint32_t body_id, float vx, float vy, float vz) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_jolt::JoltContext *>(handle);
    auto it = ctx->bodies.find(body_id);
    if (it == ctx->bodies.end()) return 0u;
    ctx->physics.GetBodyInterface().SetLinearVelocity(it->second.jid, JPH::Vec3(vx, vy, vz));
    return 1u;
}

uint32_t tr_jolt_apply_impulse(uint64_t handle, uint32_t body_id, float ix, float iy, float iz) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_jolt::JoltContext *>(handle);
    auto it = ctx->bodies.find(body_id);
    if (it == ctx->bodies.end()) return 0u;
    ctx->physics.GetBodyInterface().AddImpulse(it->second.jid, JPH::Vec3(ix, iy, iz));
    return 1u;
}

uint32_t tr_jolt_apply_explosion(uint64_t handle, float cx, float cy, float cz, float radius, float strength) {
    if (!handle || radius <= 0.1f) return 0u;
    auto *ctx = reinterpret_cast<threert_jolt::JoltContext *>(handle);
    auto &bi = ctx->physics.GetBodyInterface();
    uint32_t affected = 0u;
    for (const auto &kv : ctx->bodies) {
        if ((kv.second.flags & 2u) == 0u) continue;
        JPH::RVec3 p = bi.GetCenterOfMassPosition(kv.second.jid);
        JPH::Vec3 d(static_cast<float>(p.GetX()) - cx, static_cast<float>(p.GetY()) - cy, static_cast<float>(p.GetZ()) - cz);
        float dist = d.Length();
        if (dist >= radius) continue;
        float falloff = 1.0f - (dist / radius);
        JPH::Vec3 dir = (dist > 0.01f) ? (d / dist) : JPH::Vec3(0.0f, 1.0f, 0.0f);
        dir = (dir + JPH::Vec3(0.0f, 0.45f, 0.0f)).Normalized();
        bi.AddImpulse(kv.second.jid, dir * (strength * falloff));
        ++affected;
    }
    return affected;
}

uint32_t tr_jolt_step(uint64_t handle, float dt, uint32_t collision_steps) {
    if (!handle || dt <= 0.0f) return 0u;
    auto *ctx = reinterpret_cast<threert_jolt::JoltContext *>(handle);
    const uint64_t t0 = threert_jolt::now_us();
    const int steps = static_cast<int>(std::clamp(collision_steps, 1u, 4u));
    const JPH::EPhysicsUpdateError errors = ctx->physics.Update(dt, steps, ctx->temp_alloc.get(), ctx->job_sys.get());
    ctx->last_step_us = threert_jolt::now_us() - t0;
    if (errors != JPH::EPhysicsUpdateError::None) {
        std::fprintf(stderr, "[threert_jolt] PhysicsSystem::Update error bits: 0x%08X\n", static_cast<unsigned>(errors));
        return 0u;
    }
    ++ctx->total_steps;
    return 1u;
}

uint32_t tr_jolt_get_body_state(uint64_t handle, uint32_t body_id, TrJoltBodyState *state_out) {
    if (!handle || !state_out) return 0u;
    std::memset(state_out, 0, sizeof(*state_out));
    auto *ctx = reinterpret_cast<threert_jolt::JoltContext *>(handle);
    auto it = ctx->bodies.find(body_id);
    if (it == ctx->bodies.end()) return 0u;

    auto &bi = ctx->physics.GetBodyInterface();
    JPH::RVec3 p = bi.GetPosition(it->second.jid);
    JPH::Quat  q = bi.GetRotation(it->second.jid);
    JPH::Vec3  v = bi.GetLinearVelocity(it->second.jid);
    JPH::Vec3  w = bi.GetAngularVelocity(it->second.jid);

    state_out->pos[0] = static_cast<float>(p.GetX());
    state_out->pos[1] = static_cast<float>(p.GetY());
    state_out->pos[2] = static_cast<float>(p.GetZ());
    state_out->rot[0] = q.GetX();
    state_out->rot[1] = q.GetY();
    state_out->rot[2] = q.GetZ();
    state_out->rot[3] = q.GetW();
    state_out->lin_vel[0] = v.GetX();
    state_out->lin_vel[1] = v.GetY();
    state_out->lin_vel[2] = v.GetZ();
    state_out->ang_vel[0] = w.GetX();
    state_out->ang_vel[1] = w.GetY();
    state_out->ang_vel[2] = w.GetZ();
    state_out->body_id = body_id;
    state_out->is_active = bi.IsActive(it->second.jid) ? 1u : 0u;
    state_out->flags = it->second.flags;
    return 1u;
}

uint32_t tr_jolt_raycast(
    uint64_t handle,
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float max_dist,
    TrJoltRaycastHit *hit_out)
{
    if (!handle || !hit_out || max_dist <= 0.0f) return 0u;
    std::memset(hit_out, 0, sizeof(*hit_out));
    auto *ctx = reinterpret_cast<threert_jolt::JoltContext *>(handle);

    JPH::Vec3 dir(dx, dy, dz);
    float dlen = dir.Length();
    if (dlen < 1e-6f) return 0u;
    dir /= dlen;

    JPH::RRayCast ray(JPH::RVec3(ox, oy, oz), dir * max_dist);
    JPH::RayCastResult res;
    if (!ctx->physics.GetNarrowPhaseQuery().CastRay(ray, res)) {
        return 0u;
    }

    JPH::RVec3 hp = ray.GetPointOnRay(res.mFraction);
    JPH::Vec3 hn(0.0f, 1.0f, 0.0f);
    {
        JPH::BodyLockRead lk(ctx->physics.GetBodyLockInterfaceNoLock(), res.mBodyID);
        if (lk.Succeeded()) {
            hn = lk.GetBody().GetWorldSpaceSurfaceNormal(res.mSubShapeID2, hp);
        }
    }

    uint32_t uid = 0u;
    auto it = ctx->jolt_raw_to_user.find(res.mBodyID.GetIndexAndSequenceNumber());
    if (it != ctx->jolt_raw_to_user.end()) uid = it->second;

    hit_out->point[0] = static_cast<float>(hp.GetX());
    hit_out->point[1] = static_cast<float>(hp.GetY());
    hit_out->point[2] = static_cast<float>(hp.GetZ());
    hit_out->normal[0] = hn.GetX();
    hit_out->normal[1] = hn.GetY();
    hit_out->normal[2] = hn.GetZ();
    hit_out->fraction = res.mFraction;
    hit_out->distance = res.mFraction * max_dist;
    hit_out->body_id = uid;
    hit_out->hit_terrain = (ctx->has_terrain && res.mBodyID == ctx->terrain_jid) ? 1u : 0u;
    hit_out->hit = 1u;
    return 1u;
}

uint32_t tr_jolt_stats(uint64_t handle, TrJoltStats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_jolt::JoltContext *>(handle);
    stats_out->worker_threads     = ctx->worker_threads;
    stats_out->total_bodies       = static_cast<uint32_t>(ctx->bodies.size());
    stats_out->active_bodies      = ctx->physics.GetNumActiveBodies(JPH::EBodyType::RigidBody);
    stats_out->dynamic_bodies     = ctx->dynamic_count;
    stats_out->static_bodies      = ctx->static_count;
    stats_out->constraints        = static_cast<uint32_t>(ctx->constraints.size());
    stats_out->hull_debris_pieces = ctx->hull_debris_pieces;
    stats_out->craters_carved     = ctx->craters_carved;
    stats_out->step_us            = ctx->last_step_us;
    stats_out->total_steps        = ctx->total_steps;
    return 1u;
}

} // extern "C"
