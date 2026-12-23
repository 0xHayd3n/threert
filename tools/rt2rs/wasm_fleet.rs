//! Single-instance WebGPU bridge for ../../src/ENGINE_WASM_ABI.md.
//! Only this cdylib links std (including its allocator). Both engine rlibs are no_std.

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
compile_error!("the EaW ABI requires wasm32 with +simd128");

use std::cell::RefCell;
use std::mem::{size_of, size_of_val};
use threers_core::{
    DrawIndexedIndirectCmd, GpuInstanceTransform, IndirectFrameBuilder, MeshArchetype,
    ReactiveUnitDelta, SoaScene, SOA_NO_PARENT,
};
use threers_math::scalar::{cos_f32, cos_f64, sin_f32, sin_f64, sqrt_f32, PI, TAU};
use threers_math::{Frustum, Matrix4, Quaternion, Vector3};

const _: () = assert!(size_of::<GpuInstanceTransform>() == 96);
const _: () = assert!(size_of::<DrawIndexedIndirectCmd>() == 20);
const MESHES: usize = 6;
const SQUAD: usize = 12;

struct Orbit {
    radius: f32,
    angle: f32,
    height: f32,
    speed: f32,
}

struct Battle {
    ships: usize,
    field_r: f32,
    orbits: Vec<Orbit>,
    meshes: [MeshArchetype; MESHES],
    scene: SoaScene,
    deltas: Vec<ReactiveUnitDelta>,
    visible: Vec<u32>,
    frame: IndirectFrameBuilder,
}

fn delta(index: usize, p: Vector3, q: Quaternion) -> ReactiveUnitDelta {
    ReactiveUnitDelta {
        index: index as u32,
        px: p.x,
        py: p.y,
        pz: p.z,
        qx: q.x,
        qy: q.y,
        qz: q.z,
        qw: q.w,
        has_rot: true,
    }
}

impl Battle {
    fn new(
        ships: usize,
        meshes: [MeshArchetype; MESHES],
        radii: [f32; MESHES],
        colors: [f32; MESHES * 4],
    ) -> Self {
        let squads = ships.div_ceil(SQUAD);
        let mut scene = SoaScene::with_capacity(squads + ships);
        let mut orbits = Vec::with_capacity(squads);
        let field_r = 22.0 + sqrt_f32(ships as f32) * 3.1;
        // Allocate all roots first so the dense ship IDs are squads + ship_idx.
        for _ in 0..squads {
            let root = scene.spawn(SOA_NO_PARENT);
            scene.visible[root.index as usize] = 0;
        }
        for s in 0..squads {
            let faction = s & 1;
            let mesh = faction * 3 + (s >> 1) % 3;
            let hash =
                |mul, add| (s as u32).wrapping_mul(mul).wrapping_add(add) as f32 / 4294967296.0;
            let h1 = hash(2654435761, 0);
            let h2 = hash(2246822519, 3266489917);
            let h3 = hash(668265263, 374761393);
            let radius = field_r * (0.20 + 0.78 * sqrt_f32(h1));
            let dir = if faction == 0 { 1.0 } else { -1.0 };
            orbits.push(Orbit {
                radius,
                angle: h2 * TAU,
                height: (h3 - 0.5) * field_r * 0.34,
                speed: dir * (0.14 + 0.16 * (1.0 - radius / field_r)),
            });
            let tint = (0.90 + 0.18 * h3).min(1.0);
            let mut color = std::array::from_fn(|i| colors[mesh * 4 + i]);
            for channel in &mut color[..3] {
                *channel *= tint;
            }
            for _ in 0..SQUAD.min(ships - s * SQUAD) {
                let id = scene.spawn(s as u32).index as usize;
                scene.mesh_id[id] = mesh as u32;
                scene.local_radius[id] = radii[mesh];
                scene.color_rgba[id] = color;
            }
        }
        Self {
            ships,
            field_r,
            orbits,
            meshes,
            scene,
            deltas: Vec::with_capacity(squads + ships),
            visible: Vec::with_capacity(ships),
            frame: IndirectFrameBuilder::with_capacity(ships, MESHES),
        }
    }

    fn animate(&mut self, time: f32) {
        self.deltas.clear();
        for (s, orbit) in self.orbits.iter().enumerate() {
            let angle = orbit.angle + time * orbit.speed;
            let p = Vector3::new(
                cos_f32(angle) * orbit.radius,
                orbit.height + sin_f32(time * 0.6 + orbit.angle) * 2.5,
                sin_f32(angle) * orbit.radius,
            );
            let yaw = if orbit.speed > 0.0 {
                -angle
            } else {
                -angle + PI
            };
            self.deltas
                .push(delta(s, p, Quaternion::from_axis_angle(Vector3::UP, yaw)));
        }
        // Banking depends only on faction and slot, not on squad or ship ID.
        let mut banks = [Quaternion::IDENTITY; 2 * SQUAD];
        for slot in 0..SQUAD {
            let wave = sin_f32(time * 1.9 + slot as f32 * 0.9) * 0.22;
            banks[slot] = Quaternion::from_axis_angle(Vector3::FORWARD, 0.28 + wave);
            banks[slot + SQUAD] = Quaternion::from_axis_angle(Vector3::FORWARD, -0.28 + wave);
        }
        for i in 0..self.ships {
            let slot = i % SQUAD;
            let row = (slot / 2) as f32;
            let side = if slot & 1 == 0 { -1.0 } else { 1.0 };
            // Keep the large ship-index phases in f64 like JS until after range reduction.
            let p = Vector3::new(
                side * (2.6 + row * 2.2),
                ((slot % 3) as f32 - 1.0) * 1.6
                    + sin_f64(time as f64 * 2.1 + i as f64 * 0.37) as f32 * 0.65,
                -row * 2.8 + cos_f64(time as f64 * 1.7 + i as f64 * 0.53) as f32 * 0.55,
            );
            self.deltas
                .push(delta(self.orbits.len() + i, p, banks[i % banks.len()]));
        }
        self.scene.apply_reactive_deltas(&self.deltas);
        self.scene.update_world_matrices();
    }

    fn step(&mut self, time: f32, projection: Matrix4, camera: &mut [u32; 36]) -> u32 {
        self.animate(time);
        let dist = self.field_r * 1.18;
        let angle = 0.45 + time * 0.11;
        let eye = Vector3::new(sin_f32(angle) * dist, dist * 0.34, cos_f32(angle) * dist);
        let view = Matrix4::look_at(eye, Vector3::ZERO, Vector3::UP);
        let vp = projection.multiply(&view);
        camera[..16].copy_from_slice(&vp.elements.map(f32::to_bits));
        camera[16..32].copy_from_slice(&view.elements.map(f32::to_bits));
        camera[32..].copy_from_slice(&[eye.x, eye.y, eye.z, time].map(f32::to_bits));
        let frustum = Frustum::from_projection_matrix(&vp);
        self.scene.cull_frustum_4wide(&frustum, &mut self.visible);
        let (visible, _) = self
            .frame
            .build(&self.scene, &self.visible, &self.meshes, 1);
        visible as u32
    }
}

// Keep host allocations distinct from engine-owned output views. Word-aligned
// subranges (including packed inputs) are checked against live allocations;
// neither stale offsets nor arbitrary linear-memory addresses become Rust refs.
struct Buffer {
    bytes: u32,
    words: Vec<u32>,
}

fn words<const N: usize>(buffers: &mut [Buffer], ptr: u32) -> Option<&mut [u32; N]> {
    if ptr % 4 != 0 {
        return None;
    }
    buffers.iter_mut().find_map(|b| {
        let offset = ptr.checked_sub(b.words.as_ptr() as u32)?;
        if b.bytes.checked_sub(offset)? < (N * 4) as u32 {
            return None;
        }
        let start = (offset / 4) as usize;
        (&mut b.words[start..start + N]).try_into().ok()
    })
}

struct State {
    buffers: Vec<Buffer>,
    battle: Option<Battle>,
}

thread_local! {
    static STATE: RefCell<State> = const { RefCell::new(State { buffers: Vec::new(), battle: None }) };
}

fn find_range(buffers: &[Buffer], ptr: u32, len: u32) -> Option<(usize, usize)> {
    if len == 0 {
        return None;
    }
    buffers.iter().enumerate().find_map(|(idx, b)| {
        let start = ptr.checked_sub(b.words.as_ptr() as u32)?;
        if len > b.bytes.checked_sub(start)? {
            return None;
        }
        Some((idx, start as usize))
    })
}

// The combined engine uses this same allocation registry for byte-oriented
// parsers and aligned GLB outputs. Neither API accepts engine-owned pointers.
pub fn parse_buffer<T>(ptr: u32, len: u32, parse: impl FnOnce(&[u8]) -> Option<T>) -> Option<T> {
    STATE.with_borrow(|state| {
        let (idx, start) = find_range(&state.buffers, ptr, len)?;
        // SAFETY: all words are initialized and padding-free. The checked
        // range is inside this allocation, which stays borrowed during parse.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                state.buffers[idx].words.as_ptr().cast::<u8>().add(start),
                len as usize,
            )
        };
        parse(bytes)
    })
}

pub fn with_read_ranges<const K: usize, T>(
    reqs: [(u32, u32, bool); K],
    f: impl FnOnce([Option<&[u8]>; K]) -> Option<T>,
) -> Option<T> {
    STATE.with_borrow(|state| {
        let mut slices: [Option<&[u8]>; K] = [None; K];
        for i in 0..K {
            let (ptr, len, optional) = reqs[i];
            if optional && ptr == 0 {
                continue;
            }
            let (idx, start) = find_range(&state.buffers, ptr, len)?;
            // SAFETY: validated live subrange of an initialized Vec<u32> borrowed for this call.
            slices[i] = Some(unsafe {
                std::slice::from_raw_parts(
                    state.buffers[idx].words.as_ptr().cast::<u8>().add(start),
                    len as usize,
                )
            });
        }
        f(slices)
    })
}

pub fn with_io_ranges<const R: usize, T>(
    reads: [(u32, u32, bool); R],
    out_ptr: u32,
    out_len: u32,
    f: impl FnOnce([Option<&[u8]>; R], &mut [u8]) -> Option<T>,
) -> Option<T> {
    STATE.with_borrow_mut(|state| {
        let (out_idx, out_start) = find_range(&state.buffers, out_ptr, out_len)?;
        let out_end = out_start + out_len as usize;
        let mut resolved: [Option<(usize, usize, usize)>; R] = [None; R];
        for i in 0..R {
            let (ptr, len, optional) = reads[i];
            if optional && ptr == 0 {
                continue;
            }
            let (idx, start) = find_range(&state.buffers, ptr, len)?;
            let end = start + len as usize;
            if idx == out_idx && !(end <= out_start || start >= out_end) {
                return None;
            }
            resolved[i] = Some((idx, start, len as usize));
        }
        // Derive every raw pointer for the output buffer from a single mutable
        // base pointer so disjoint read/write slices inside one packed allocation
        // retain valid provenance.
        let out_base = state.buffers[out_idx].words.as_mut_ptr().cast::<u8>();
        let mut read_ptrs: [Option<(*const u8, usize)>; R] = [None; R];
        for i in 0..R {
            if let Some((idx, start, len)) = resolved[i] {
                let base: *const u8 = if idx == out_idx {
                    out_base as *const u8
                } else {
                    state.buffers[idx].words.as_ptr().cast::<u8>()
                };
                // SAFETY: start + len <= b.bytes was checked above.
                read_ptrs[i] = Some((unsafe { base.add(start) }, len));
            }
        }
        // SAFETY: out_start + out_len <= b.bytes and strictly disjoint from every read range.
        let out_slice = unsafe { std::slice::from_raw_parts_mut(out_base.add(out_start), out_len as usize) };
        let mut in_slices: [Option<&[u8]>; R] = [None; R];
        for i in 0..R {
            if let Some((p, len)) = read_ptrs[i] {
                // SAFETY: validated live, initialized, and non-overlapping with out_slice.
                in_slices[i] = Some(unsafe { std::slice::from_raw_parts(p, len) });
            }
        }
        f(in_slices, out_slice)
    })
}

pub fn with_mut_range<T>(
    ptr: u32,
    len: u32,
    f: impl FnOnce(&mut [u8]) -> Option<T>,
) -> Option<T> {
    STATE.with_borrow_mut(|state| {
        let (idx, start) = find_range(&state.buffers, ptr, len)?;
        let base = state.buffers[idx].words.as_mut_ptr().cast::<u8>();
        // SAFETY: start + len <= b.bytes was checked above; sole mutable borrow of this buffer.
        let slice = unsafe { std::slice::from_raw_parts_mut(base.add(start), len as usize) };
        f(slice)
    })
}

pub fn with_io2_ranges<const R: usize, T>(
    reads: [(u32, u32, bool); R],
    out0: (u32, u32, bool),
    out1: (u32, u32, bool),
    f: impl FnOnce([Option<&[u8]>; R], Option<&mut [u8]>, Option<&mut [u8]>) -> Option<T>,
) -> Option<T> {
    STATE.with_borrow_mut(|state| {
        let resolve = |req: (u32, u32, bool)| -> Option<Option<(usize, usize, usize)>> {
            let (ptr, len, optional) = req;
            if optional && ptr == 0 {
                return Some(None);
            }
            let (idx, start) = find_range(&state.buffers, ptr, len)?;
            Some(Some((idx, start, len as usize)))
        };
        let o0 = resolve(out0)?;
        let o1 = resolve(out1)?;
        let overlaps = |a: (usize, usize, usize), b: (usize, usize, usize)| {
            a.0 == b.0 && !(a.1 + a.2 <= b.1 || a.1 >= b.1 + b.2)
        };
        if let (Some(a), Some(b)) = (o0, o1) {
            if overlaps(a, b) {
                return None;
            }
        }
        let mut r_res: [Option<(usize, usize, usize)>; R] = [None; R];
        for i in 0..R {
            if let Some(r) = resolve(reads[i])? {
                if o0.is_some_and(|a| overlaps(r, a)) || o1.is_some_and(|b| overlaps(r, b)) {
                    return None;
                }
                r_res[i] = Some(r);
            }
        }
        let base0 = o0.map(|(idx, _, _)| (idx, state.buffers[idx].words.as_mut_ptr().cast::<u8>()));
        let base1 = o1.map(|(idx, _, _)| {
            if let Some((b_idx, ptr)) = base0 {
                if b_idx == idx {
                    return (idx, ptr);
                }
            }
            (idx, state.buffers[idx].words.as_mut_ptr().cast::<u8>())
        });
        let mut read_ptrs: [Option<(*const u8, usize)>; R] = [None; R];
        for i in 0..R {
            if let Some((idx, start, len)) = r_res[i] {
                let base: *const u8 = if let Some((b_idx, ptr)) = base0.filter(|(b, _)| *b == idx) {
                    let _ = b_idx;
                    ptr as *const u8
                } else if let Some((_, ptr)) = base1.filter(|(b, _)| *b == idx) {
                    ptr as *const u8
                } else {
                    state.buffers[idx].words.as_ptr().cast::<u8>()
                };
                // SAFETY: start + len <= b.bytes was checked above.
                read_ptrs[i] = Some((unsafe { base.add(start) }, len));
            }
        }
        // SAFETY: validated live subranges that are mutually disjoint.
        let s0 = o0.map(|(_, start, len)| unsafe {
            std::slice::from_raw_parts_mut(base0.unwrap().1.add(start), len)
        });
        let s1 = o1.map(|(_, start, len)| unsafe {
            std::slice::from_raw_parts_mut(base1.unwrap().1.add(start), len)
        });
        let mut in_slices: [Option<&[u8]>; R] = [None; R];
        for i in 0..R {
            if let Some((p, len)) = read_ptrs[i] {
                // SAFETY: validated live, initialized, and non-overlapping with s0 and s1.
                in_slices[i] = Some(unsafe { std::slice::from_raw_parts(p, len) });
            }
        }
        f(in_slices, s0, s1)
    })
}

pub fn write_floats<const N: usize>(ptr: u32, data: [f32; N]) -> u32 {
    STATE.with_borrow_mut(|state| {
        let Some(out) = words(&mut state.buffers, ptr) else {
            return 0;
        };
        *out = data.map(f32::to_bits);
        1
    })
}

#[no_mangle]
pub extern "C" fn eaw_alloc(bytes: u32) -> u32 {
    let len = (bytes as usize).div_ceil(4);
    let mut words = Vec::new();
    if len == 0 || words.try_reserve_exact(len).is_err() {
        return 0;
    }
    words.resize(len, 0);
    let ptr = words.as_mut_ptr() as u32;
    STATE.with_borrow_mut(|state| state.buffers.push(Buffer { bytes, words }));
    ptr
}

#[no_mangle]
pub extern "C" fn eaw_free(ptr: u32, bytes: u32) {
    STATE.with_borrow_mut(|state| {
        if let Some(i) = state
            .buffers
            .iter()
            .position(|b| b.words.as_ptr() as u32 == ptr && b.bytes == bytes)
        {
            state.buffers.swap_remove(i);
        }
    });
}

#[no_mangle]
pub extern "C" fn eaw_init(
    num_ships: u32,
    _seed: u32, // Reserved: the shared hashes are functions of squad ID alone.
    index_counts_ptr: u32,
    first_indices_ptr: u32,
    base_vertices_ptr: u32,
    radii_ptr: u32,
    colors_rgba_ptr: u32,
    num_meshes: u32,
) -> u32 {
    // Budget 384 bytes/ship for SoA columns, roots, deltas and GPU output
    // before computing any vector capacities in a 32-bit address space.
    const MAX_SHIPS: u32 = u32::MAX / 384;
    if num_ships == 0 || num_ships > MAX_SHIPS || num_meshes != MESHES as u32 {
        return 0;
    }
    STATE
        .with_borrow_mut(|state| {
            let b = &mut state.buffers;
            let counts = *words::<MESHES>(b, index_counts_ptr)?;
            let first = *words::<MESHES>(b, first_indices_ptr)?;
            let base = *words::<MESHES>(b, base_vertices_ptr)?;
            let radii = words::<MESHES>(b, radii_ptr)?.map(f32::from_bits);
            let colors = words::<{ MESHES * 4 }>(b, colors_rgba_ptr)?.map(f32::from_bits);
            if counts.contains(&0)
                || radii.iter().any(|r| !r.is_finite() || *r <= 0.0)
                || colors.iter().any(|c| !c.is_finite())
            {
                return None;
            }
            let meshes = std::array::from_fn(|i| MeshArchetype {
                index_count: counts[i],
                first_index: first[i],
                base_vertex: base[i] as i32,
            });
            state.battle = Some(Battle::new(num_ships as usize, meshes, radii, colors));
            Some(num_ships)
        })
        .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn eaw_step_frame(
    time_s: f32,
    aspect: f32,
    fov_rad: f32,
    near: f32,
    far: f32,
    cam_out_ptr: u32,
) -> u32 {
    if !time_s.is_finite()
        || !aspect.is_finite()
        || !far.is_finite()
        || !(aspect > 0.0 && fov_rad > 0.0 && fov_rad < PI && near > 0.0 && far > near)
    {
        return 0;
    }
    STATE
        .with_borrow_mut(|state| {
            let battle = state.battle.as_mut()?;
            let camera = words(&mut state.buffers, cam_out_ptr)?;
            Some(battle.step(
                time_s,
                Matrix4::perspective(fov_rad, aspect, near, far),
                camera,
            ))
        })
        .unwrap_or(0)
}

// Borrowed outputs remain valid through upload, until the next step or init.
fn query(f: impl FnOnce(&Battle) -> u32) -> u32 {
    STATE.with_borrow(|state| state.battle.as_ref().map_or(0, f))
}

#[no_mangle]
pub extern "C" fn eaw_instances_ptr() -> u32 {
    query(|b| b.frame.instances.as_ptr() as u32)
}

#[no_mangle]
pub extern "C" fn eaw_instances_byte_len() -> u32 {
    query(|b| size_of_val(b.frame.instances.as_slice()) as u32)
}

#[no_mangle]
pub extern "C" fn eaw_commands_ptr() -> u32 {
    query(|b| b.frame.commands.as_ptr() as u32)
}

#[no_mangle]
pub extern "C" fn eaw_commands_count() -> u32 {
    query(|b| b.frame.commands.len() as u32)
}

#[no_mangle]
pub extern "C" fn eaw_visible_triangles() -> u32 {
    query(|b| {
        b.frame
            .commands
            .iter()
            .map(|c| (c.index_count / 3) * c.instance_count)
            .sum()
    })
}

#[no_mangle]
pub extern "C" fn eaw_total_ships() -> u32 {
    query(|b| b.ships as u32)
}
