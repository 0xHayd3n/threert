# ThreeRT physics · standalone Wasm32

Blood 0.0.22; Fletch `v0.1.0-beta.18` (`a9c2123854b850b80b00e73265e8d0e8bb8b5610`).
The `package.lock` pins the Git workspace subpackages and their content hashes. No host imports.

## Build and verify

Run these from this directory. The Windows build uses `%USERPROFILE%\.blood\bin\blood.exe`, LLVM in `%USERPROFILE%\.llvm\bin`, and Node 22. It fetches the frozen lockfile and stages a matching `wasm-ld.exe` from `lld.exe` only when needed. Do not commit Blood's generated `.blood/` cache.

```powershell
node run-physics-blood.mjs verify   # check, dev + release tests, proof gate, build, ABI/smoke, install
node run-physics-blood.mjs compare  # build and benchmark all three; does not replace the installed file
node run-physics-blood.mjs smoke    # test the installed binary without a compiler
node run-physics-blood.mjs bench    # smoke and benchmark the installed binary
```

`./build.ps1` also accepts `check`, `test`, `prove`, `build` (default), `bench`, `compare`, and `verify`. `build` and `verify` install `../../wasm/threert_physics.wasm` only after verifying the export list, all parameter and return types via Node 22 Wasm type reflection, zero imports and simulation smoke tests. To deliberately refresh a pin, run `blood pkg lock` followed by `blood pkg fetch` and review `package.lock`.

### Measurements

Node 22.17.0 on an Intel Core i7-12700KF; `wasm32-unknown-unknown --emit cdylib --release`. Median of 21 interleaved samples per binary after 8 warmups each. Each sample starts with fresh worlds, 31 boxes and a floor in each dimension. Timing covers 200 3D steps at 8 iterations, 200 2D steps, and 100 3D raycasts. Setup and checksums are outside the timed region. Every run checks both final world checksums for parity. Times depend on machine load.

| Flags | Raw bytes | gzip -9 bytes | Imports | Exports | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`--opt 3`** | 2,241,527 | 665,278 | 0 | 170 | **71.947** |
| `--opt s --lto thin` | 1,379,946 | 518,695 | 0 | 170 | 87.652 |
| `--opt z --lto thin` | 1,328,923 | 509,634 | 0 | 170 | 130.776 |

Installed `--opt 3`: the `s` build saved 22.0% compressed but took 21.8% longer. `z` took 81.8% longer. The wrapper manifest in `prove_kernels.txt` covers 32 kernels with 211 proved sites and no remaining checked sites; this is not a claim about Fletch internals.

## Calling convention

- Instantiate with `{}`; call `__wasm_call_ctors()` once. `u64` = Wasm `i64` = JS BigInt (may appear signed, including world handles). Preserve its bits. `u32`/`i32` = Wasm `i32`; `f32` = Wasm `f32`. **Every `[T]` parameter expands in place to two `i32` parameters: byte pointer and element count**, not byte length. `mut` denotes output. Use disjoint aligned ranges allocated by `blood_alloc(bytes, 16)` and released with `blood_free(ptr, bytes)`. Refresh typed arrays from `memory.buffer` after calls that may grow memory. Never pass out-of-range pointers.
- `h` is a typed, persistent world handle. Body, joint, collider and collision-asset IDs pack `(generation << 32) | index`; ID spaces are local to the world and type. `0n` is invalid. Integrated hull/poly and actor slots start at 1. `clear` invalidates scene objects and resets slot numbering; standalone registered collision assets survive `clear` until `destroy`. A stale body ID never becomes a fresh body just because its index was reused. Destroy each world once.
- Status returns are `1` for success/true, `0` otherwise. Nonzero input flags mean true. `kind`: 0 dynamic, 1 static, 2 kinematic. Box dimensions are half-extents. Angles are radians except named degree fields; quaternions are XYZW. `linear`/`angular` DOF lock bits are X=1, Y=2, Z=4. Joint anchors and axes are local. Supply a positive `dt` in seconds (Fletch clamps to 0.05).
- 3D step writes 4 u32: `[bodies, active, bodyContacts, worldContacts]`. 2D: `[bodies, active, totalContacts, sensors]`. Rigid body state is 14 floats in 3D `[px,py,pz,qx,qy,qz,qw,vx,vy,vz,wx,wy,wz,sleeping]` and 7 in 2D `[px,py,angle,vx,vy,angularVelocity,sleeping]`. Bulk transforms use the first 7 or 3 floats per requested ID, preserving order with zero rows for dead IDs. Return value is the row count, or zero for insufficient output.
- Casts, traces and projections return the ID and write 9 floats in 3D `[hit,distance,px,py,pz,nx,ny,nz,kind]`, 7 in 2D `[hit,distance,px,py,nx,ny,kind]`. Kind 1 = body, 2 = collider. Miss returns zero and clears the row. Integrated casts select the closest hit of either kind. `trace_hull` uses displacement, not a unit vector: 0 sphere/circle (`p0` radius), 1 box (`p0,p1[,p2]` half-extents), 2 capsule (`p0` radius, `p1` half-height). AABB queries write up to the output capacity and return the count: `phys*` returns bodies, `col*` returns colliders. 2D `query_point` returns one body. Call `set_transform` for rotated primitive colliders; `sync` eagerly refreshes the broad phase. Height samples are row-major, with the origin embedded in the asset; spawn it at zero for no extra translation.
- Character output is `[position...,velocity...,grounded,onSlope,crouching]` (9/7 floats). 3D uses foot position, Y up. 2D uses center position and Y down unless the world gravity has negative Y at character creation. Move input is multiplied by move speed. Controllers and world-colliding cloth lazily mirror rigid bodies with owner IDs; ordinary body-body contacts do not require mirrors. Fletch `step_with_collision` handles body pairs, joints, terrain/mesh or chain contacts, sleep and CCD in one step when the collision world is populated.
- Humanoids start dynamic. Read 7 floats per limb (XYZ, XYZW) and 3 per cloth particle (XYZ); both return row counts. Grid extends +X and down -Y, row-major; pin mode 0 free, 1 top, 2 top corners, 3 left. `total_mass` is distributed over the particles, bounded by Fletch’s per-particle mass range. Rope has segments + 1 particles.
- Capture returns the length in bytes. Read into that many `u8` elements. Restore checks Fletch’s `FPS3`/`FPS2` payload and compatibility, returning 0 on failure. These snapshots and checksums cover Fletch rigid-body simulation state, **not** wrapper actors or standalone collision geometry. Restore against matching world capacities and assets; keep character, ragdoll and cloth lifecycle consistent separately.

## Complete ABI

```text
memory : WebAssembly.Memory (wasm32, unshared)
__wasm_call_ctors() -> void
__blood_last_trap_ptr() -> i32
blood_alloc(bytes: i32, alignment: i32) -> i32
blood_free(ptr: i32, bytes: i32) -> void
```

### phys3d (78)

```text
phys3d_add_ball_socket_joint(h: u64, body_a: u64, body_b: u64, ax: f32, ay: f32, az: f32, bx: f32, by: f32, bz: f32) -> u64
phys3d_add_distance_joint(h: u64, body_a: u64, body_b: u64, ax: f32, ay: f32, az: f32, bx: f32, by: f32, bz: f32, rest_length: f32) -> u64
phys3d_add_fixed_joint(h: u64, body_a: u64, body_b: u64, ax: f32, ay: f32, az: f32, bx: f32, by: f32, bz: f32) -> u64
phys3d_add_heightfield(h: u64, cols: u32, rows: u32, cell_size: f32, heights: [f32], ox: f32, oy: f32, oz: f32) -> u64
phys3d_add_hinge_joint(h: u64, body_a: u64, body_b: u64, ax: f32, ay: f32, az: f32, bx: f32, by: f32, bz: f32, axis_a_x: f32, axis_a_y: f32, axis_a_z: f32, axis_b_x: f32, axis_b_y: f32, axis_b_z: f32) -> u64
phys3d_add_slider_joint(h: u64, body_a: u64, body_b: u64, ax: f32, ay: f32, az: f32, bx: f32, by: f32, bz: f32, axis_x: f32, axis_y: f32, axis_z: f32, lower: f32, upper: f32) -> u64
phys3d_add_spring_joint(h: u64, body_a: u64, body_b: u64, ax: f32, ay: f32, az: f32, bx: f32, by: f32, bz: f32, rest_length: f32, stiffness: f32, damping: f32) -> u64
phys3d_add_swing_twist_joint(h: u64, body_a: u64, body_b: u64, ax: f32, ay: f32, az: f32, bx: f32, by: f32, bz: f32, axis_x: f32, axis_y: f32, axis_z: f32, swing_y: f32, swing_z: f32, twist_lower: f32, twist_upper: f32) -> u64
phys3d_add_trimesh(h: u64, verts_xyz: [f32], indices: [u32], px: f32, py: f32, pz: f32, qx: f32, qy: f32, qz: f32, qw: f32) -> u64
phys3d_apply_force(h: u64, id: u64, fx: f32, fy: f32, fz: f32) -> i32
phys3d_apply_impulse(h: u64, id: u64, ix: f32, iy: f32, iz: f32) -> i32
phys3d_apply_impulse_at_point(h: u64, id: u64, ix: f32, iy: f32, iz: f32, px: f32, py: f32, pz: f32) -> i32
phys3d_apply_torque(h: u64, id: u64, tx: f32, ty: f32, tz: f32) -> i32
phys3d_apply_torque_impulse(h: u64, id: u64, ix: f32, iy: f32, iz: f32) -> i32
phys3d_body_count(h: u64) -> u32
phys3d_capture_snapshot(h: u64) -> u32
phys3d_char_create(h: u64, x: f32, y: f32, z: f32, radius: f32, height: f32, max_slope_deg: f32, step_height: f32, jump_speed: f32, move_speed: f32, gravity: f32) -> u32
phys3d_char_destroy(h: u64, slot: u32) -> i32
phys3d_char_get_state(h: u64, slot: u32, mut out: [f32]) -> i32
phys3d_char_set_position(h: u64, slot: u32, x: f32, y: f32, z: f32) -> i32
phys3d_char_step(h: u64, slot: u32, move_x: f32, move_z: f32, jump: u32, crouch: u32, dt: f32, mut out: [f32]) -> i32
phys3d_clear(h: u64) -> i32
phys3d_cloth_attach_pin_to_body(h: u64, slot: u32, idx: u32, body_id: u64, ox: f32, oy: f32, oz: f32) -> i32
phys3d_cloth_create_grid(h: u64, ox: f32, oy: f32, oz: f32, cols: u32, rows: u32, spacing: f32, total_mass: f32, pin_mode: u32) -> u32
phys3d_cloth_create_rope(h: u64, x0: f32, y0: f32, z0: f32, x1: f32, y1: f32, z1: f32, segments: u32, total_mass: f32, pin_start: u32) -> u32
phys3d_cloth_destroy(h: u64, slot: u32) -> i32
phys3d_cloth_particle_count(h: u64, slot: u32) -> u32
phys3d_cloth_pin(h: u64, slot: u32, idx: u32) -> i32
phys3d_cloth_read_positions(h: u64, slot: u32, mut out_xyz: [f32]) -> u32
phys3d_cloth_set_pinned_pos(h: u64, slot: u32, idx: u32, x: f32, y: f32, z: f32) -> i32
phys3d_cloth_step(h: u64, slot: u32, dt: f32, gx: f32, gy: f32, gz: f32, wind_x: f32, wind_y: f32, wind_z: f32, substeps: u32, collide_world: u32) -> i32
phys3d_cloth_unpin(h: u64, slot: u32, idx: u32, mass: f32) -> i32
phys3d_contact_count(h: u64) -> u32
phys3d_create(gx: f32, gy: f32, gz: f32, max_bodies: u32, max_contacts: u32) -> u64
phys3d_despawn(h: u64, id: u64) -> i32
phys3d_destroy(h: u64) -> i32
phys3d_get_body_state(h: u64, id: u64, mut out: [f32]) -> i32
phys3d_is_alive(h: u64, id: u64) -> i32
phys3d_is_sleeping(h: u64, id: u64) -> i32
phys3d_island_count(h: u64) -> u32
phys3d_joint_count(h: u64) -> u32
phys3d_query_aabb(h: u64, minx: f32, miny: f32, minz: f32, maxx: f32, maxy: f32, maxz: f32, mut out_ids: [u64]) -> u32
phys3d_ragdoll_activate_dynamic(h: u64, slot: u32, inherit_vel: u32) -> i32
phys3d_ragdoll_apply_limb_impulse(h: u64, slot: u32, limb_idx: u32, ix: f32, iy: f32, iz: f32) -> i32
phys3d_ragdoll_deactivate_kinematic(h: u64, slot: u32) -> i32
phys3d_ragdoll_despawn(h: u64, slot: u32) -> u32
phys3d_ragdoll_is_alive(h: u64, slot: u32) -> i32
phys3d_ragdoll_joint_count(h: u64, slot: u32) -> u32
phys3d_ragdoll_limb_count(h: u64, slot: u32) -> u32
phys3d_ragdoll_read_limb_transforms(h: u64, slot: u32, mut out: [f32]) -> u32
phys3d_ragdoll_spawn_humanoid(h: u64, x: f32, y: f32, z: f32, scale: f32) -> u32
phys3d_raycast(h: u64, ox: f32, oy: f32, oz: f32, dx: f32, dy: f32, dz: f32, max_dist: f32, mut out: [f32]) -> u64
phys3d_read_snapshot_bytes(h: u64, mut out: [u8]) -> u32
phys3d_read_transforms(h: u64, body_ids: [u64], mut out: [f32]) -> u32
phys3d_register_convex_hull(h: u64, pts_xyz: [f32]) -> u32
phys3d_remove_joint(h: u64, id: u64) -> i32
phys3d_restore_snapshot_bytes(h: u64, bytes: [u8]) -> i32
phys3d_set_angular_velocity(h: u64, id: u64, wx: f32, wy: f32, wz: f32) -> i32
phys3d_set_bullet(h: u64, id: u64, en: u32) -> i32
phys3d_set_dof_locks(h: u64, id: u64, linear: u32, angular: u32) -> i32
phys3d_set_gravity(h: u64, gx: f32, gy: f32, gz: f32) -> i32
phys3d_set_gravity_scale(h: u64, id: u64, scale: f32) -> i32
phys3d_set_position(h: u64, id: u64, x: f32, y: f32, z: f32) -> i32
phys3d_set_rotation(h: u64, id: u64, qx: f32, qy: f32, qz: f32, qw: f32) -> i32
phys3d_set_sleep_enabled(h: u64, en: u32) -> i32
phys3d_set_speculative_margin(h: u64, margin: f32) -> i32
phys3d_set_tgs_enabled(h: u64, en: u32) -> i32
phys3d_set_velocity(h: u64, id: u64, vx: f32, vy: f32, vz: f32) -> i32
phys3d_spawn_box(h: u64, x: f32, y: f32, z: f32, hx: f32, hy: f32, hz: f32, mass: f32, kind: u32, bullet: u32, friction: f32, restitution: f32) -> u64
phys3d_spawn_capsule(h: u64, x: f32, y: f32, z: f32, r: f32, half_h: f32, mass: f32, kind: u32, bullet: u32, friction: f32, restitution: f32) -> u64
phys3d_spawn_convex_hull(h: u64, hull_slot: u32, x: f32, y: f32, z: f32, mass: f32, kind: u32, bullet: u32, friction: f32, restitution: f32) -> u64
phys3d_spawn_cylinder(h: u64, x: f32, y: f32, z: f32, r: f32, half_h: f32, mass: f32, kind: u32, bullet: u32, friction: f32, restitution: f32) -> u64
phys3d_spawn_sphere(h: u64, x: f32, y: f32, z: f32, r: f32, mass: f32, kind: u32, bullet: u32, friction: f32, restitution: f32) -> u64
phys3d_sphere_cast(h: u64, ox: f32, oy: f32, oz: f32, r: f32, dx: f32, dy: f32, dz: f32, max_dist: f32, mut out: [f32]) -> u64
phys3d_state_checksum(h: u64) -> u64
phys3d_step(h: u64, dt: f32, iterations: u32, mut out_stats: [u32]) -> i32
phys3d_wake_all(h: u64) -> i32
phys3d_wake_body(h: u64, id: u64) -> i32
```

### col3d (20)

```text
col3d_clear(h: u64) -> i32
col3d_collider_count(h: u64) -> u32
col3d_create(max_colliders: u32) -> u64
col3d_despawn(h: u64, id: u64) -> i32
col3d_destroy(h: u64) -> i32
col3d_overlap_aabb(h: u64, minx: f32, miny: f32, minz: f32, maxx: f32, maxy: f32, maxz: f32, mut out_ids: [u64]) -> u32
col3d_point_project(h: u64, px: f32, py: f32, pz: f32, mut out: [f32]) -> u64
col3d_register_heightfield(h: u64, cols: u32, rows: u32, cell_size: f32, heights: [f32], ox: f32, oy: f32, oz: f32) -> u64
col3d_register_hull(h: u64, pts_xyz: [f32]) -> u64
col3d_register_trimesh(h: u64, verts_xyz: [f32], indices: [u32]) -> u64
col3d_set_transform(h: u64, id: u64, x: f32, y: f32, z: f32, qx: f32, qy: f32, qz: f32, qw: f32) -> i32
col3d_spawn_box(h: u64, x: f32, y: f32, z: f32, hx: f32, hy: f32, hz: f32) -> u64
col3d_spawn_capsule(h: u64, x: f32, y: f32, z: f32, r: f32, half_h: f32) -> u64
col3d_spawn_heightfield(h: u64, asset: u64, x: f32, y: f32, z: f32) -> u64
col3d_spawn_hull(h: u64, asset: u64, x: f32, y: f32, z: f32, qx: f32, qy: f32, qz: f32, qw: f32) -> u64
col3d_spawn_sphere(h: u64, x: f32, y: f32, z: f32, r: f32) -> u64
col3d_spawn_trimesh(h: u64, asset: u64, x: f32, y: f32, z: f32, qx: f32, qy: f32, qz: f32, qw: f32) -> u64
col3d_sync(h: u64) -> i32
col3d_trace_hull(h: u64, shape_kind: u32, p0: f32, p1: f32, p2: f32, sx: f32, sy: f32, sz: f32, qx: f32, qy: f32, qz: f32, qw: f32, dx: f32, dy: f32, dz: f32, mut out: [f32]) -> u64
col3d_trace_ray(h: u64, ox: f32, oy: f32, oz: f32, dx: f32, dy: f32, dz: f32, max_dist: f32, mut out: [f32]) -> u64
```

### phys2d (49)

```text
phys2d_add_chain(h: u64, pts_xy: [f32], closed: u32, one_sided: u32) -> u64
phys2d_add_distance_joint(h: u64, body_a: u64, body_b: u64, rest_length: f32) -> u64
phys2d_add_prismatic_joint(h: u64, body_a: u64, body_b: u64, ax: f32, ay: f32, bx: f32, by: f32, axis_x: f32, axis_y: f32) -> u64
phys2d_add_revolute_joint(h: u64, body_a: u64, body_b: u64, ax: f32, ay: f32, bx: f32, by: f32) -> u64
phys2d_add_rope_joint(h: u64, body_a: u64, body_b: u64, ax: f32, ay: f32, bx: f32, by: f32, max_length: f32) -> u64
phys2d_add_spring_joint(h: u64, body_a: u64, body_b: u64, rest_length: f32, stiffness: f32, damping: f32) -> u64
phys2d_add_weld_joint(h: u64, body_a: u64, body_b: u64, ax: f32, ay: f32, bx: f32, by: f32) -> u64
phys2d_apply_force(h: u64, id: u64, fx: f32, fy: f32) -> i32
phys2d_apply_impulse(h: u64, id: u64, ix: f32, iy: f32) -> i32
phys2d_apply_torque(h: u64, id: u64, torque: f32) -> i32
phys2d_awake_count(h: u64) -> u32
phys2d_body_count(h: u64) -> u32
phys2d_capture_snapshot(h: u64) -> u32
phys2d_char_create(h: u64, x: f32, y: f32, radius: f32, height: f32, max_slope_deg: f32, snap_distance: f32, jump_speed: f32, move_speed: f32, gravity: f32) -> u32
phys2d_char_destroy(h: u64, slot: u32) -> i32
phys2d_char_get_state(h: u64, slot: u32, mut out: [f32]) -> i32
phys2d_char_set_position(h: u64, slot: u32, x: f32, y: f32) -> i32
phys2d_char_step(h: u64, slot: u32, move_x: f32, jump: u32, crouch: u32, dt: f32, mut out: [f32]) -> i32
phys2d_circle_cast(h: u64, ox: f32, oy: f32, r: f32, dx: f32, dy: f32, max_dist: f32, mut out: [f32]) -> u64
phys2d_clear(h: u64) -> i32
phys2d_create(gx: f32, gy: f32, max_bodies: u32, max_contacts: u32, max_joints: u32) -> u64
phys2d_despawn(h: u64, id: u64) -> i32
phys2d_destroy(h: u64) -> i32
phys2d_get_body_state(h: u64, id: u64, mut out: [f32]) -> i32
phys2d_is_alive(h: u64, id: u64) -> i32
phys2d_is_sleeping(h: u64, id: u64) -> i32
phys2d_joint_count(h: u64) -> u32
phys2d_query_aabb(h: u64, minx: f32, miny: f32, maxx: f32, maxy: f32, mut out_ids: [u64]) -> u32
phys2d_query_point(h: u64, x: f32, y: f32) -> u64
phys2d_raycast(h: u64, ox: f32, oy: f32, dx: f32, dy: f32, max_dist: f32, mut out: [f32]) -> u64
phys2d_read_snapshot_bytes(h: u64, mut out: [u8]) -> u32
phys2d_read_transforms(h: u64, body_ids: [u64], mut out: [f32]) -> u32
phys2d_register_poly(h: u64, pts_xy: [f32], radius: f32) -> u32
phys2d_remove_joint(h: u64, id: u64) -> i32
phys2d_restore_snapshot_bytes(h: u64, bytes: [u8]) -> i32
phys2d_set_angle(h: u64, id: u64, angle: f32) -> i32
phys2d_set_angular_velocity(h: u64, id: u64, w: f32) -> i32
phys2d_set_bullet(h: u64, id: u64, en: u32) -> i32
phys2d_set_gravity(h: u64, gx: f32, gy: f32) -> i32
phys2d_set_position(h: u64, id: u64, x: f32, y: f32) -> i32
phys2d_set_velocity(h: u64, id: u64, vx: f32, vy: f32) -> i32
phys2d_sleep_body(h: u64, id: u64) -> i32
phys2d_spawn_box(h: u64, x: f32, y: f32, hx: f32, hy: f32, mass: f32, kind: u32, angle: f32, fixed_rot: u32, bullet: u32, friction: f32, restitution: f32) -> u64
phys2d_spawn_capsule(h: u64, x: f32, y: f32, r: f32, half_h: f32, mass: f32, kind: u32, angle: f32, fixed_rot: u32, bullet: u32, friction: f32, restitution: f32) -> u64
phys2d_spawn_circle(h: u64, x: f32, y: f32, r: f32, mass: f32, kind: u32, angle: f32, fixed_rot: u32, bullet: u32, friction: f32, restitution: f32) -> u64
phys2d_spawn_poly(h: u64, poly_slot: u32, x: f32, y: f32, mass: f32, kind: u32, angle: f32, fixed_rot: u32, bullet: u32, friction: f32, restitution: f32) -> u64
phys2d_state_checksum(h: u64) -> u64
phys2d_step(h: u64, dt: f32, mut out_stats: [u32]) -> i32
phys2d_wake_body(h: u64, id: u64) -> i32
```

### col2d (18)

```text
col2d_clear(h: u64) -> i32
col2d_collider_count(h: u64) -> u32
col2d_create(max_colliders: u32) -> u64
col2d_despawn(h: u64, id: u64) -> i32
col2d_destroy(h: u64) -> i32
col2d_overlap_aabb(h: u64, minx: f32, miny: f32, maxx: f32, maxy: f32, mut out_ids: [u64]) -> u32
col2d_point_project(h: u64, px: f32, py: f32, mut out: [f32]) -> u64
col2d_register_chain(h: u64, pts_xy: [f32], closed: u32, one_sided: u32) -> u64
col2d_register_poly(h: u64, pts_xy: [f32], radius: f32) -> u64
col2d_set_transform(h: u64, id: u64, x: f32, y: f32, angle: f32) -> i32
col2d_spawn_box(h: u64, x: f32, y: f32, hx: f32, hy: f32) -> u64
col2d_spawn_capsule(h: u64, x: f32, y: f32, r: f32, half_h: f32) -> u64
col2d_spawn_chain(h: u64, asset: u64) -> u64
col2d_spawn_circle(h: u64, x: f32, y: f32, r: f32) -> u64
col2d_spawn_poly(h: u64, asset: u64, x: f32, y: f32, angle: f32) -> u64
col2d_sync(h: u64) -> i32
col2d_trace_hull(h: u64, shape_kind: u32, p0: f32, p1: f32, sx: f32, sy: f32, angle: f32, dx: f32, dy: f32, mut out: [f32]) -> u64
col2d_trace_ray(h: u64, ox: f32, oy: f32, dx: f32, dy: f32, max_dist: f32, mut out: [f32]) -> u64
```
