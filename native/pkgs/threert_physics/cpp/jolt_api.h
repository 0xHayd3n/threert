#ifndef THREERT_JOLT_API_H
#define THREERT_JOLT_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__cplusplus)
#define TR_JOLT_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define TR_JOLT_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

// Body motion types
#define TR_JOLT_MOTION_STATIC    0u
#define TR_JOLT_MOTION_KINEMATIC 1u
#define TR_JOLT_MOTION_DYNAMIC   2u

// TrJoltBodyState.flags bits
#define TR_JOLT_FLAG_VALID               (1u << 0)
#define TR_JOLT_FLAG_DYNAMIC             (1u << 1)
#define TR_JOLT_FLAG_DEBRIS              (1u << 2)
#define TR_JOLT_FLAG_RAGDOLL             (1u << 3)
#define TR_JOLT_FLAG_ARTICULATED_CHASSIS (1u << 4)
#define TR_JOLT_FLAG_ARTICULATED_LIMB    (1u << 5)
#define TR_JOLT_FLAG_SPLIT_HALF          (1u << 6)

// Exact 32-byte extended dynamics telemetry (`@repr(C, nopad)`).
typedef struct TrJoltExtendedStats {
    uint32_t articulated_rigs_spawned;
    uint32_t articulated_bodies_total;
    uint32_t split_pairs_spawned;
    uint32_t active_constraints;
    uint32_t reserved[4];
} TrJoltExtendedStats;
TR_JOLT_STATIC_ASSERT(sizeof(TrJoltExtendedStats) == 32u, "TrJoltExtendedStats ABI size mismatch");

// Exact 64-byte rigid body kinematic snapshot (`@repr(C, nopad)`).
typedef struct TrJoltBodyState {
    float    pos[3];
    float    rot[4];      // xyzw unit quaternion
    float    lin_vel[3];
    float    ang_vel[3];
    uint32_t body_id;
    uint32_t is_active;
    uint32_t flags;       // bit0=valid, bit1=dynamic, bit2=debris, bit3=ragdoll
} TrJoltBodyState;
TR_JOLT_STATIC_ASSERT(sizeof(TrJoltBodyState) == 64u, "TrJoltBodyState ABI size mismatch");

// Exact 48-byte narrow-phase raycast hit result (`@repr(C, nopad)`).
typedef struct TrJoltRaycastHit {
    float    point[3];
    float    normal[3];
    float    distance;
    float    fraction;
    uint32_t body_id;
    uint32_t hit_terrain;
    uint32_t hit;
    uint32_t pad0;
} TrJoltRaycastHit;
TR_JOLT_STATIC_ASSERT(sizeof(TrJoltRaycastHit) == 48u, "TrJoltRaycastHit ABI size mismatch");

// Exact 48-byte Jolt physics world telemetry (`@repr(C, nopad)`).
typedef struct TrJoltStats {
    uint32_t worker_threads;
    uint32_t total_bodies;
    uint32_t active_bodies;
    uint32_t dynamic_bodies;
    uint32_t static_bodies;
    uint32_t constraints;
    uint32_t hull_debris_pieces;
    uint32_t craters_carved;
    uint64_t step_us;
    uint64_t total_steps;
} TrJoltStats;
TR_JOLT_STATIC_ASSERT(sizeof(TrJoltStats) == 48u, "TrJoltStats ABI size mismatch");

// Lifecycle
uint64_t tr_jolt_create(float gravity_y, uint32_t max_bodies, uint32_t worker_threads);
void     tr_jolt_destroy(uint64_t handle);

// Terrain Heightfield (Steam .TED compatible) + Dynamic Walkable Blast Craters
uint32_t tr_jolt_set_heightfield(
    uint64_t handle,
    uint32_t size,
    float world_size,
    float height_scale,
    float mean_h,
    float y_offset,
    const float *heights,
    size_t height_count
);
uint32_t tr_jolt_carve_crater(uint64_t handle, float cx, float cz, float radius, float depth);

// Primitives
uint32_t tr_jolt_add_box(
    uint64_t handle,
    uint32_t motion_type,
    float px, float py, float pz,
    float hx, float hy, float hz,
    float mass, float restitution, float friction
);
uint32_t tr_jolt_add_sphere(
    uint64_t handle,
    uint32_t motion_type,
    float px, float py, float pz,
    float radius,
    float mass, float restitution, float friction
);
uint32_t tr_jolt_add_capsule(
    uint64_t handle,
    uint32_t motion_type,
    float px, float py, float pz,
    float radius, float half_height,
    float mass, float restitution, float friction
);

// Multi-Body Battlefield Dynamics: Fracture Debris, Coupled Split Halves & Articulated Rigs
uint32_t tr_jolt_spawn_hull_breakage(
    uint64_t handle,
    float cx, float cy, float cz,
    float hull_hx, float hull_hy, float hull_hz,
    uint32_t piece_count,
    float explosion_impulse,
    uint32_t *out_ids,
    size_t out_cap
);
uint32_t tr_jolt_spawn_ragdoll(
    uint64_t handle,
    float px, float py, float pz,
    float imp_x, float imp_y, float imp_z,
    uint32_t *out_ids,
    size_t out_cap
);
// Spawns an articulated heavy multi-legged rig (chassis + 2 or 4 upper/lower hinged legs) with collapse impulse.
uint32_t tr_jolt_spawn_articulated_rig(
    uint64_t handle,
    float px, float py, float pz,
    float chassis_hx, float chassis_hy, float chassis_hz,
    uint32_t leg_count,
    float leg_length,
    float imp_x, float imp_y, float imp_z,
    uint32_t *out_ids,
    size_t out_cap
);
// Spawns a coupled split-mesh fracture pair (positive/negative half) inheriting pose & velocity with opposing seam recoil.
uint32_t tr_jolt_spawn_split_bodies(
    uint64_t handle,
    float px, float py, float pz,
    const float rot_xyzw[4],
    float vx, float vy, float vz,
    const float plane_normal[3],
    float hx, float hy, float hz,
    float sep_impulse,
    uint32_t out_pair_ids[2]
);
uint32_t tr_jolt_extended_stats(uint64_t handle, TrJoltExtendedStats *stats_out);

// Forces, Velocity, Stepping & Queries
uint32_t tr_jolt_set_velocity(uint64_t handle, uint32_t body_id, float vx, float vy, float vz);
uint32_t tr_jolt_apply_impulse(uint64_t handle, uint32_t body_id, float ix, float iy, float iz);
uint32_t tr_jolt_apply_explosion(uint64_t handle, float cx, float cy, float cz, float radius, float strength);
uint32_t tr_jolt_step(uint64_t handle, float dt, uint32_t collision_steps);
uint32_t tr_jolt_get_body_state(uint64_t handle, uint32_t body_id, TrJoltBodyState *state_out);
uint32_t tr_jolt_raycast(
    uint64_t handle,
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float max_dist,
    TrJoltRaycastHit *hit_out
);
uint32_t tr_jolt_stats(uint64_t handle, TrJoltStats *stats_out);

#ifdef __cplusplus
}
#endif

#endif // THREERT_JOLT_API_H
