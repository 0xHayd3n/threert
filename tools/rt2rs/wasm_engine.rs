//! Single-instance bridge for ../../src/ENGINE_WASM_ABI.md. All getters borrow
//! engine storage. Copy/upload before replacing a slot; refresh JS views after growth.

#[path = "wasm_fleet.rs"]
mod fleet;

use core::arch::wasm32::*;
use std::cell::RefCell;
use std::mem::size_of_val;
use threers_core::{
    build_meshlets, build_navmesh_from_triangles, build_tet_box, decode_bc1_rgba, decode_bc3_rgba,
    decode_bc4_r8, decode_bc5_rg8, encode_png_rgba, find_nav_path, find_nearest_poly, parse_alo,
    parse_glb, parse_glb_full, parse_obj, parse_ply, parse_rgbe_hdr, parse_stl,
    select_meshlet_cut, step_crowd_agents, AloModel, AloSubmesh, BasicMaterial, BoxGeometry,
    BufferAttribute, BufferGeometry, CapsuleGeometry, CircleGeometry, ConeGeometry, CrowdAgent,
    CubeTexture, CylinderGeometry, DataTexture, DrawIndexedIndirectCmd, GltfAsset, GltfFullAsset,
    GpuInstanceTransform, HierarchyBone, HierarchyRig, IcosahedronGeometry, IndirectFrameBuilder,
    Material, MeshArchetype, MeshletHierarchy, NavMesh, PMREMGenerator, PhysicalMaterial,
    PlaneGeometry, PmremEnvMap, Qbvh4, ReactiveUnitDelta, RgbeImage, RingGeometry, Skeleton,
    SkinnedMesh, SoaHandle, SoaScene, SoftBodySim, SphereGeometry, Texture2D, TorusGeometry,
    TorusKnotGeometry, SOA_NO_PARENT,
};
use threers_math::{
    eval_easing, oklab_lerp_color, scalar::TAU, smoothstep, Color, Easing, Frustum, Matrix4, Plane,
    Quaternion, Ray, Vector3,
};

#[no_mangle]
pub extern "C" fn rattle_alloc(bytes: u32) -> u32 {
    fleet::eaw_alloc(bytes)
}

#[no_mangle]
pub extern "C" fn rattle_free(ptr: u32, bytes: u32) {
    fleet::eaw_free(ptr, bytes)
}

struct Skin {
    indices: Vec<[u16; 4]>,
    weights: Vec<[f32; 4]>,
}

enum GlbSlot {
    Basic(GltfAsset),
    Full(GltfFullAsset),
}

impl GlbSlot {
    fn primitive_geometry(&self, i: usize) -> Option<&BufferGeometry> {
        match self {
            GlbSlot::Basic(a) => Some(&a.primitives.get(i)?.geometry),
            GlbSlot::Full(a) => Some(&a.primitives.get(i)?.geometry),
        }
    }

    fn primitive_matrix(&self, i: usize) -> Option<&Matrix4> {
        match self {
            GlbSlot::Basic(a) => Some(&a.primitives.get(i)?.node_matrix),
            GlbSlot::Full(a) => Some(&a.primitives.get(i)?.node_matrix),
        }
    }

    fn primitive_material(&self, i: usize) -> Option<PhysicalMaterial> {
        let (mat_idx, mats) = match self {
            GlbSlot::Basic(a) => (a.primitives.get(i)?.material_index, &a.materials),
            GlbSlot::Full(a) => (a.primitives.get(i)?.material_index, &a.materials),
        };
        Some(match mat_idx {
            Some(index) => mats[index],
            None => PhysicalMaterial {
                roughness: 1.0,
                metalness: 1.0,
                ..PhysicalMaterial::new(Color::WHITE)
            },
        })
    }

    fn full(&self) -> Option<&GltfFullAsset> {
        match self {
            GlbSlot::Full(a) => Some(a),
            GlbSlot::Basic(_) => None,
        }
    }
}

struct AloFlatSub {
    mesh_bone: i32,
    sub: AloSubmesh,
}

struct AloSlot {
    bone_count: u32,
    mesh_count: u32,
    proxy_count: u32,
    subs: Vec<AloFlatSub>,
}

impl AloSlot {
    fn from_model(model: AloModel) -> Self {
        let bone_count = model.rig.bones.len() as u32;
        let mesh_count = model.meshes.len() as u32;
        let proxy_count = model.proxies.len() as u32;
        let mut subs = Vec::new();
        for mesh in model.meshes {
            let mesh_bone = mesh.bone;
            for mut sub in mesh.submeshes {
                prepare_geometry(&mut sub.geometry);
                subs.push(AloFlatSub { mesh_bone, sub });
            }
        }
        Self {
            bone_count,
            mesh_count,
            proxy_count,
            subs,
        }
    }
}

#[derive(Default)]
struct Engine {
    obj: Option<BufferGeometry>,
    skin: Option<Skin>,
    glb: Option<GlbSlot>,
    alo: Option<AloSlot>,
    textures: Option<[Texture2D; 3]>,
    rig: Option<Skeleton>,
    pmrem: Option<PmremEnvMap>,
    brdf_lut: Option<DataTexture>,
    png_out: Vec<u8>,
    bc_out: Vec<u8>,
    atmosphere: Option<threers_core::AtmosphereParams>,
    luts: Option<AtmosphereLuts>,
    clouds: CloudMaps,
    stars: Option<Vec<f32>>,
    terrain: Option<TerrainGrid>,
    rgbe: Option<RgbeImage>,
    soa_scenes: Vec<Option<ManagedSoaScene>>,
    rigs: Vec<Option<ManagedRig>>,
    meshlets: Option<MeshletSlot>,
    softbodies: Vec<Option<ManagedSoftBody>>,
    navmeshes: Vec<Option<ManagedNavMesh>>,
}

thread_local! {
    static ENGINE: RefCell<Engine> = RefCell::new(Engine::default());
}

// The host always draws indexed triangles and binds a two-float UV stream.
fn prepare_geometry(g: &mut BufferGeometry) -> u32 {
    let count = g.vertex_count();
    if g.index.as_ref().is_none_or(Vec::is_empty) {
        g.set_index((0..count as u32).collect());
    }
    if g.uv.is_none() {
        g.set_attribute("uv", BufferAttribute::new(vec![0.0; count * 2], 2));
    }
    count as u32
}

impl Engine {
    fn publish(&mut self, mut geometry: BufferGeometry, skin: Option<Skin>) -> u32 {
        let count = prepare_geometry(&mut geometry);
        self.obj = Some(geometry);
        self.skin = skin;
        count
    }

    fn primitive_geom(&self, i: u32) -> Option<&BufferGeometry> {
        self.glb.as_ref()?.primitive_geometry(i as usize)
    }
}

#[no_mangle]
pub extern "C" fn rattle_parse_obj(ptr: u32, len: u32) -> u32 {
    let Some(g) = fleet::parse_buffer(ptr, len, parse_obj) else {
        return 0;
    };
    ENGINE.with_borrow_mut(|s| s.publish(g, None));
    1
}

#[no_mangle]
pub extern "C" fn rattle_parse_stl(ptr: u32, len: u32) -> u32 {
    let Some(g) = fleet::parse_buffer(ptr, len, parse_stl) else {
        return 0;
    };
    ENGINE.with_borrow_mut(|s| s.publish(g, None));
    1
}

#[no_mangle]
pub extern "C" fn rattle_parse_ply(ptr: u32, len: u32) -> u32 {
    let Some(g) = fleet::parse_buffer(ptr, len, parse_ply) else {
        return 0;
    };
    ENGINE.with_borrow_mut(|s| s.publish(g, None));
    1
}

#[no_mangle]
pub extern "C" fn rattle_parse_glb(ptr: u32, len: u32) -> u32 {
    let Some(mut asset) = fleet::parse_buffer(ptr, len, parse_glb) else {
        return 0;
    };
    let count = asset.primitives.len() as u32;
    for p in &mut asset.primitives {
        prepare_geometry(&mut p.geometry);
    }
    ENGINE.with_borrow_mut(|s| s.glb = Some(GlbSlot::Basic(asset)));
    count
}

#[no_mangle]
pub extern "C" fn rattle_parse_glb_full(ptr: u32, len: u32) -> u32 {
    let Some(mut asset) = fleet::parse_buffer(ptr, len, parse_glb_full) else {
        return 0;
    };
    let count = asset.primitives.len() as u32;
    for p in &mut asset.primitives {
        prepare_geometry(&mut p.geometry);
    }
    ENGINE.with_borrow_mut(|s| s.glb = Some(GlbSlot::Full(asset)));
    count
}

// Both exports project the same contiguous slice. Missing slots or out-of-range
// primitive IDs return (0, 0). Lengths count scalar elements, not bytes.
macro_rules! view {
    ($ptr:ident, $len:ident; |$s:ident $(, $i:ident)?| $values:expr) => {
        #[no_mangle]
        pub extern "C" fn $ptr($($i: u32)?) -> u32 {
            ENGINE.with_borrow(|$s| Some(($values).as_ptr() as u32)).unwrap_or(0)
        }
        #[no_mangle]
        pub extern "C" fn $len($($i: u32)?) -> u32 {
            ENGINE.with_borrow(|$s| Some(($values).len() as u32)).unwrap_or(0)
        }
    };
}

view!(rattle_obj_positions_ptr, rattle_obj_positions_len;
    |s| s.obj.as_ref()?.position.as_ref()?.array);
view!(rattle_obj_normals_ptr, rattle_obj_normals_len;
    |s| s.obj.as_ref()?.normal.as_ref()?.array);
view!(rattle_obj_uvs_ptr, rattle_obj_uvs_len;
    |s| s.obj.as_ref()?.uv.as_ref()?.array);
view!(rattle_obj_indices_ptr, rattle_obj_indices_len;
    |s| s.obj.as_ref()?.index.as_ref()?);

view!(rattle_glb_prim_positions_ptr, rattle_glb_prim_positions_len;
    |s, i| s.primitive_geom(i)?.position.as_ref()?.array);
view!(rattle_glb_prim_normals_ptr, rattle_glb_prim_normals_len;
    |s, i| s.primitive_geom(i)?.normal.as_ref()?.array);
view!(rattle_glb_prim_uvs_ptr, rattle_glb_prim_uvs_len;
    |s, i| s.primitive_geom(i)?.uv.as_ref()?.array);
view!(rattle_glb_prim_indices_ptr, rattle_glb_prim_indices_len;
    |s, i| s.primitive_geom(i)?.index.as_ref()?);

// Flatten in place: four Uint16Array indices and four Float32Array weights per vertex.
view!(rattle_skin_indices_ptr, rattle_skin_indices_len;
    |s| s.skin.as_ref()?.indices.as_flattened());
view!(rattle_skin_weights_ptr, rattle_skin_weights_len;
    |s| s.skin.as_ref()?.weights.as_flattened());

#[no_mangle]
pub extern "C" fn rattle_glb_prim_material_out(i: u32, ptr: u32) -> u32 {
    ENGINE.with_borrow(|s| {
        let Some(m) = s.glb.as_ref().and_then(|g| g.primitive_material(i as usize)) else {
            return 0;
        };
        fleet::write_floats(
            ptr,
            [
                m.color.r,
                m.color.g,
                m.color.b,
                m.opacity,
                m.roughness,
                m.metalness,
                m.emissive.r,
                m.emissive.g,
                m.emissive.b,
                m.clearcoat,
                m.clearcoat_roughness,
                1.0,
            ],
        )
    })
}

#[no_mangle]
pub extern "C" fn rattle_glb_prim_matrix_out(i: u32, ptr: u32) -> u32 {
    ENGINE.with_borrow(|s| {
        let Some(m) = s.glb.as_ref().and_then(|g| g.primitive_matrix(i as usize)) else {
            return 0;
        };
        fleet::write_floats(ptr, m.elements)
    })
}

#[no_mangle]
pub extern "C" fn rattle_glb_image_count() -> u32 {
    ENGINE.with_borrow(|s| {
        s.glb
            .as_ref()
            .and_then(GlbSlot::full)
            .map_or(0, |a| a.images.len() as u32)
    })
}

#[no_mangle]
pub extern "C" fn rattle_glb_image_width(idx: u32) -> u32 {
    ENGINE.with_borrow(|s| {
        s.glb
            .as_ref()
            .and_then(GlbSlot::full)
            .and_then(|a| a.images.get(idx as usize))
            .map_or(0, |img| img.width)
    })
}

#[no_mangle]
pub extern "C" fn rattle_glb_image_height(idx: u32) -> u32 {
    ENGINE.with_borrow(|s| {
        s.glb
            .as_ref()
            .and_then(GlbSlot::full)
            .and_then(|a| a.images.get(idx as usize))
            .map_or(0, |img| img.height)
    })
}

#[no_mangle]
pub extern "C" fn rattle_glb_image_rgba_ptr(idx: u32) -> u32 {
    ENGINE.with_borrow(|s| {
        s.glb
            .as_ref()
            .and_then(GlbSlot::full)
            .and_then(|a| a.images.get(idx as usize))
            .map_or(0, |img| img.data.as_ptr() as u32)
    })
}

#[no_mangle]
pub extern "C" fn rattle_glb_image_rgba_len(idx: u32) -> u32 {
    ENGINE.with_borrow(|s| {
        s.glb
            .as_ref()
            .and_then(GlbSlot::full)
            .and_then(|a| a.images.get(idx as usize))
            .map_or(0, |img| img.data.len() as u32)
    })
}

#[no_mangle]
pub extern "C" fn rattle_glb_prim_base_tex(prim_idx: u32) -> i32 {
    ENGINE.with_borrow(|s| {
        s.glb
            .as_ref()
            .and_then(GlbSlot::full)
            .and_then(|a| a.primitives.get(prim_idx as usize))
            .and_then(|p| p.base_color_image)
            .map_or(-1, |idx| idx as i32)
    })
}

#[no_mangle]
pub extern "C" fn rattle_glb_skin_count() -> u32 {
    ENGINE.with_borrow(|s| {
        s.glb
            .as_ref()
            .and_then(GlbSlot::full)
            .map_or(0, |a| a.skins.len() as u32)
    })
}

#[no_mangle]
pub extern "C" fn rattle_glb_anim_count() -> u32 {
    ENGINE.with_borrow(|s| {
        s.glb
            .as_ref()
            .and_then(GlbSlot::full)
            .map_or(0, |a| a.animations.len() as u32)
    })
}

#[no_mangle]
pub extern "C" fn rattle_gen_hull_textures(size: u32) -> u32 {
    // Bound all three RGBA8 allocations together (192 MiB at 4096²).
    if !(1..=4096).contains(&size) {
        return 0;
    }
    let (albedo, normal, orm) = Texture2D::procedural_hull_pbr_set(size);
    ENGINE.with_borrow_mut(|s| s.textures = Some([albedo, normal, orm]));
    size * size * 4
}

fn texture_ptr(i: usize) -> u32 {
    ENGINE.with_borrow(|s| {
        s.textures
            .as_ref()
            .map_or(0, |maps| maps[i].data.as_ptr() as u32)
    })
}

#[no_mangle]
pub extern "C" fn rattle_tex_albedo_ptr() -> u32 {
    texture_ptr(0)
}

#[no_mangle]
pub extern "C" fn rattle_tex_normal_ptr() -> u32 {
    texture_ptr(1)
}

#[no_mangle]
pub extern "C" fn rattle_tex_orm_ptr() -> u32 {
    texture_ptr(2)
}

#[no_mangle]
pub extern "C" fn rattle_build_geometry(kind: u32, p0: f32, p1: f32, p2: f32, p3: f32) -> u32 {
    if ![p0, p1, p2, p3].into_iter().all(f32::is_finite) {
        return 0;
    }
    // Constructor order matches the JS shim. Bound quadratic tessellation before
    // entering the wasm32 generators, including the 60*(detail+1)^2 ico vertices.
    let segments = |n: f32, default| {
        if n < 1.0 {
            default
        } else {
            (n as usize).min(1024)
        }
    };
    let radius = if p0 > 0.0 { p0 } else { 1.0 };
    let g = match kind {
        0 => BoxGeometry::new(p0, p1, p2),
        1 => SphereGeometry::new(radius, segments(p1, 32), segments(p2, 16)),
        2 => PlaneGeometry::with_segments(p0, p1, segments(p2, 1), segments(p3, 1)),
        3 => CylinderGeometry::new(p0, p1, p2, segments(p3, 32).max(3), 1, false, 0.0, TAU),
        4 => ConeGeometry::new(
            radius,
            p1,
            segments(p2, 32).max(3),
            segments(p3, 1),
            false,
            0.0,
            TAU,
        ),
        5 => TorusGeometry::new(
            radius,
            p1,
            segments(p2, 12).max(3),
            segments(p3, 48).max(3),
            TAU,
        ),
        6 => CapsuleGeometry::new(radius, p1, segments(p2, 8), segments(p3, 24)),
        7 => TorusKnotGeometry::new(radius, p1, segments(p2, 96), segments(p3, 12), 2, 3),
        8 => IcosahedronGeometry::new(radius, (p1 as usize).min(128)),
        9 => CircleGeometry::new(
            radius,
            segments(p1, 32),
            p2,
            if p3 == 0.0 { TAU } else { p3 },
        ),
        10 => RingGeometry::new(p0, p1, segments(p2, 32), segments(p3, 1)),
        _ => return 0,
    };
    ENGINE.with_borrow_mut(|s| s.publish(g, None))
}

#[no_mangle]
pub extern "C" fn rattle_build_skinned_walker_mesh() -> u32 {
    let walker =
        SkinnedMesh::build_skinned_walker(Material::Basic(BasicMaterial::new(Color::WHITE)));
    let skin = Skin {
        indices: walker.skin_indices,
        weights: walker.skin_weights,
    };
    ENGINE.with_borrow_mut(|s| {
        s.rig.get_or_insert(walker.skeleton);
        s.publish(walker.geometry, Some(skin))
    })
}

#[no_mangle]
pub extern "C" fn rattle_eval_walker_skeleton(time_s: f32) -> u32 {
    if !time_s.is_finite() {
        return 0;
    }
    ENGINE.with_borrow_mut(|s| {
        let rig = s.rig.get_or_insert_with(Skeleton::build_walker_rig);
        rig.animate_walker_rig(time_s);
        rig.bone_palette.len() as u32
    })
}

#[no_mangle]
pub extern "C" fn rattle_bone_palette_ptr() -> u32 {
    ENGINE.with_borrow(|s| s.rig.as_ref().map_or(0, |r| r.bone_palette.as_ptr() as u32))
}

#[no_mangle]
pub extern "C" fn rattle_bone_palette_byte_len() -> u32 {
    ENGINE.with_borrow(|s| {
        s.rig
            .as_ref()
            .map_or(0, |r| size_of_val(r.bone_palette.as_slice()) as u32)
    })
}

#[no_mangle]
pub extern "C" fn rattle_gen_pmrem_ibl(base_size: u32) -> u32 {
    if !(4..=256).contains(&base_size) {
        return 0;
    }
    let src = CubeTexture::procedural_space_ibl(base_size);
    let pmrem = PMREMGenerator::from_cubemap(&src, 5);
    let mips = pmrem.mip_sizes.len() as u32;
    ENGINE.with_borrow_mut(|s| s.pmrem = Some(pmrem));
    mips
}

#[no_mangle]
pub extern "C" fn rattle_pmrem_mip_size(mip: u32) -> u32 {
    ENGINE.with_borrow(|s| {
        s.pmrem
            .as_ref()
            .and_then(|p| p.mip_sizes.get(mip as usize))
            .copied()
            .unwrap_or(0)
    })
}

#[no_mangle]
pub extern "C" fn rattle_pmrem_face_ptr(mip: u32, face: u32) -> u32 {
    ENGINE.with_borrow(|s| {
        if face >= 6 {
            return 0;
        }
        s.pmrem
            .as_ref()
            .and_then(|p| p.mip_faces.get(mip as usize))
            .map_or(0, |faces| faces[face as usize].as_ptr() as u32)
    })
}

#[no_mangle]
pub extern "C" fn rattle_pmrem_face_byte_len(mip: u32, face: u32) -> u32 {
    ENGINE.with_borrow(|s| {
        if face >= 6 {
            return 0;
        }
        s.pmrem
            .as_ref()
            .and_then(|p| p.mip_faces.get(mip as usize))
            .map_or(0, |faces| faces[face as usize].len() as u32)
    })
}

#[no_mangle]
pub extern "C" fn rattle_gen_brdf_lut(size: u32) -> u32 {
    if !(4..=256).contains(&size) {
        return 0;
    }
    let lut = PMREMGenerator::generate_brdf_lut(size);
    let len = lut.data.len() as u32;
    ENGINE.with_borrow_mut(|s| s.brdf_lut = Some(lut));
    len
}

#[no_mangle]
pub extern "C" fn rattle_brdf_lut_ptr() -> u32 {
    ENGINE.with_borrow(|s| s.brdf_lut.as_ref().map_or(0, |l| l.data.as_ptr() as u32))
}

#[no_mangle]
pub extern "C" fn rattle_brdf_lut_byte_len() -> u32 {
    ENGINE.with_borrow(|s| s.brdf_lut.as_ref().map_or(0, |l| l.data.len() as u32))
}

#[no_mangle]
pub extern "C" fn rattle_encode_png_rgba(rgba_ptr: u32, width: u32, height: u32) -> u32 {
    let Some(byte_len) = width.checked_mul(height).and_then(|n| n.checked_mul(4)) else {
        return 0;
    };
    let Some(png) = fleet::parse_buffer(rgba_ptr, byte_len, |slice| {
        encode_png_rgba(slice, width, height)
    }) else {
        return 0;
    };
    let out_len = png.len() as u32;
    ENGINE.with_borrow_mut(|s| s.png_out = png);
    out_len
}

#[no_mangle]
pub extern "C" fn rattle_png_out_ptr() -> u32 {
    ENGINE.with_borrow(|s| {
        if s.png_out.is_empty() {
            0
        } else {
            s.png_out.as_ptr() as u32
        }
    })
}

#[no_mangle]
pub extern "C" fn rattle_png_out_len() -> u32 {
    ENGINE.with_borrow(|s| s.png_out.len() as u32)
}

#[no_mangle]
pub extern "C" fn rattle_eval_easing(kind: u32, t: f32) -> f32 {
    if !t.is_finite() {
        return 0.0;
    }
    match kind {
        0 => eval_easing(Easing::Linear, t),
        1 => eval_easing(Easing::QuadInOut, t),
        2 => eval_easing(Easing::CubicInOut, t),
        3 => eval_easing(Easing::SineInOut, t),
        4 => eval_easing(Easing::ExpoOut, t),
        5 => eval_easing(Easing::BackOut, t),
        6 => smoothstep(0.0, 1.0, t),
        _ => eval_easing(Easing::Linear, t),
    }
}

#[no_mangle]
pub extern "C" fn rattle_oklab_lerp_rgb(
    r0: f32,
    g0: f32,
    b0: f32,
    r1: f32,
    g1: f32,
    b1: f32,
    t: f32,
    out_f32_ptr: u32,
) -> u32 {
    if ![r0, g0, b0, r1, g1, b1, t].into_iter().all(f32::is_finite) {
        return 0;
    }
    let c = oklab_lerp_color(Color::new(r0, g0, b0), Color::new(r1, g1, b1), t);
    fleet::write_floats(out_f32_ptr, [c.r, c.g, c.b])
}

#[no_mangle]
pub extern "C" fn rattle_parse_alo(ptr: u32, len: u32) -> u32 {
    let Some(model) = fleet::parse_buffer(ptr, len, parse_alo) else {
        return 0;
    };
    let slot = AloSlot::from_model(model);
    let count = slot.subs.len() as u32;
    ENGINE.with_borrow_mut(|s| s.alo = Some(slot));
    if count > 0 { count } else { 1 }
}

#[no_mangle]
pub extern "C" fn rattle_alo_submesh_count() -> u32 {
    ENGINE.with_borrow(|s| s.alo.as_ref().map_or(0, |a| a.subs.len() as u32))
}

#[no_mangle]
pub extern "C" fn rattle_alo_bone_count() -> u32 {
    ENGINE.with_borrow(|s| s.alo.as_ref().map_or(0, |a| a.bone_count))
}

#[no_mangle]
pub extern "C" fn rattle_alo_mesh_count() -> u32 {
    ENGINE.with_borrow(|s| s.alo.as_ref().map_or(0, |a| a.mesh_count))
}

#[no_mangle]
pub extern "C" fn rattle_alo_proxy_count() -> u32 {
    ENGINE.with_borrow(|s| s.alo.as_ref().map_or(0, |a| a.proxy_count))
}

#[no_mangle]
pub extern "C" fn rattle_alo_submesh_bone_index(i: u32) -> i32 {
    ENGINE.with_borrow(|s| {
        s.alo
            .as_ref()
            .and_then(|a| a.subs.get(i as usize))
            .map_or(-1, |f| f.mesh_bone)
    })
}

view!(rattle_alo_sub_positions_ptr, rattle_alo_sub_positions_len;
    |s, i| s.alo.as_ref()?.subs.get(i as usize)?.sub.geometry.position.as_ref()?.array);
view!(rattle_alo_sub_normals_ptr, rattle_alo_sub_normals_len;
    |s, i| s.alo.as_ref()?.subs.get(i as usize)?.sub.geometry.normal.as_ref()?.array);
view!(rattle_alo_sub_uvs_ptr, rattle_alo_sub_uvs_len;
    |s, i| s.alo.as_ref()?.subs.get(i as usize)?.sub.geometry.uv.as_ref()?.array);
view!(rattle_alo_sub_indices_ptr, rattle_alo_sub_indices_len;
    |s, i| s.alo.as_ref()?.subs.get(i as usize)?.sub.geometry.index.as_ref()?);
view!(rattle_alo_sub_skin_indices_ptr, rattle_alo_sub_skin_indices_len;
    |s, i| s.alo.as_ref()?.subs.get(i as usize)?.sub.skin_indices.as_flattened());
view!(rattle_alo_sub_skin_weights_ptr, rattle_alo_sub_skin_weights_len;
    |s, i| s.alo.as_ref()?.subs.get(i as usize)?.sub.skin_weights.as_flattened());
view!(rattle_alo_sub_bone_map_ptr, rattle_alo_sub_bone_map_len;
    |s, i| s.alo.as_ref()?.subs.get(i as usize)?.sub.bone_map);
view!(rattle_alo_sub_shader_ptr, rattle_alo_sub_shader_len;
    |s, i| s.alo.as_ref()?.subs.get(i as usize)?.sub.shader_name);

#[no_mangle]
pub extern "C" fn rattle_decode_bc(fmt: u32, ptr: u32, len: u32, width: u32, height: u32) -> u32 {
    let decoded = fleet::parse_buffer(ptr, len, |slice| match fmt {
        1 => decode_bc1_rgba(slice, width, height),
        3 => decode_bc3_rgba(slice, width, height),
        4 => decode_bc4_r8(slice, width, height),
        5 => decode_bc5_rg8(slice, width, height),
        _ => None,
    });
    let Some(bytes) = decoded else { return 0 };
    let out_len = bytes.len() as u32;
    ENGINE.with_borrow_mut(|s| s.bc_out = bytes);
    out_len
}

#[no_mangle]
pub extern "C" fn rattle_bc_out_ptr() -> u32 {
    ENGINE.with_borrow(|s| if s.bc_out.is_empty() { 0 } else { s.bc_out.as_ptr() as u32 })
}

#[no_mangle]
pub extern "C" fn rattle_bc_out_len() -> u32 {
    ENGINE.with_borrow(|s| s.bc_out.len() as u32)
}

// Section 11: publish complete results only. Replacing an Option drops its
// previous allocation; clearing one group never invalidates another group.
struct AtmosphereLuts {
    transmittance: Vec<u16>,
    irradiance: Vec<u16>,
    scattering: Vec<u16>,
}

#[no_mangle]
pub extern "C" fn atmo_set_planet_preset(planet_id: u32) -> u32 {
    if planet_id > 5 {
        return 0;
    }
    let params = threers_core::AtmosphereParams::for_planet(planet_id);
    ENGINE.with_borrow_mut(|s| s.atmosphere = Some(params));
    1
}

#[no_mangle]
pub extern "C" fn atmo_set_custom_params(ptr: u32, len: u32) -> u32 {
    // Length counts f32s. Decode little-endian words, never a Rust repr or
    // an unchecked reference into host memory, including for packed offsets.
    if len != 25 {
        return 0;
    }
    let Some(params) = fleet::parse_buffer(ptr, len * 4, |bytes| {
        let mut a = [0.0; 25];
        for (value, word) in a.iter_mut().zip(bytes.chunks_exact(4)) {
            *value = f32::from_le_bytes(word.try_into().ok()?);
        }
        if a.iter().enumerate().any(|(i, x)| !x.is_finite() || (i != 13 && *x < 0.0))
            || a[0] == 0.0 || a[1] <= a[0] || a[5] == 0.0 || a[12] == 0.0
            || a[13].abs() >= 1.0 || a[18] == 0.0 || a[19..22].iter().any(|x| *x > 1.0)
            || (0..3).any(|i| a[6 + i] > a[9 + i])
        {
            return None;
        }
        Some(threers_core::AtmosphereParams {
            bottom_radius_km: a[0], top_radius_km: a[1],
            rayleigh_scattering: [a[2], a[3], a[4]], rayleigh_scale_height_km: a[5],
            mie_scattering: [a[6], a[7], a[8]], mie_extinction: [a[9], a[10], a[11]],
            mie_scale_height_km: a[12], mie_phase_g: a[13],
            ozone_absorption: [a[14], a[15], a[16]], ozone_center_km: a[17], ozone_width_km: a[18],
            ground_albedo: [a[19], a[20], a[21]], solar_irradiance: [a[22], a[23], a[24]],
        })
    }) else {
        return 0;
    };
    ENGINE.with_borrow_mut(|s| s.atmosphere = Some(params));
    1
}

#[no_mangle]
pub extern "C" fn atmo_generate_luts(
    trans_w: u32, trans_h: u32, irr_w: u32, irr_h: u32,
    r_slices: u32, mu_h: u32, mu_s_w: u32, nu_slices: u32,
) -> u32 {
    // Bound each upload to 32 MiB. Check the axes before multiplying on wasm32.
    if [trans_w, trans_h, irr_w, irr_h, r_slices, mu_h, mu_s_w, nu_slices]
        .iter().any(|n| !(1..=2048).contains(n))
        || mu_s_w * nu_slices > 2048 || mu_s_w * nu_slices > 4_194_304 / mu_h / r_slices
    {
        return 0;
    }
    let p = ENGINE.with_borrow(|s| s.atmosphere).unwrap_or_else(threers_core::AtmosphereParams::earth_default);
    let (w, h) = (trans_w as usize, trans_h as usize);
    let transmittance = threers_core::compute_transmittance_lut_f16(&p, w, h);
    let irradiance = threers_core::compute_irradiance_lut_f16(
        &p, &transmittance, w, h, irr_w as usize, irr_h as usize,
    );
    let scattering = threers_core::compute_scattering_lut_f16(
        &p, &transmittance, w, h, r_slices as usize, mu_h as usize, mu_s_w as usize, nu_slices as usize,
    );
    // Finite custom inputs can still overflow the binary16 output range.
    for lut in [&transmittance, &irradiance, &scattering] {
        if lut.is_empty() || lut.iter().any(|v| v & 0x7c00 == 0x7c00) {
            return 0;
        }
    }
    ENGINE.with_borrow_mut(|s| s.luts = Some(AtmosphereLuts { transmittance, irradiance, scattering }));
    1
}

view!(atmo_transmittance_ptr, atmo_transmittance_len; |s| s.luts.as_ref()?.transmittance);
view!(atmo_irradiance_ptr, atmo_irradiance_len; |s| s.luts.as_ref()?.irradiance);
view!(atmo_scattering_ptr, atmo_scattering_len; |s| s.luts.as_ref()?.scattering);

#[no_mangle]
pub extern "C" fn atmo_clear() -> u32 {
    ENGINE.with_borrow_mut(|s| s.luts = None);
    1
}

#[derive(Default)]
struct CloudMaps {
    shape: Option<Vec<u8>>,
    detail: Option<Vec<u8>>,
    curl: Option<Vec<u8>>,
    weather: Option<Vec<u8>>,
}

// These generators return the element count directly rather than via a getter.
fn publish_buffer<T>(slot: &mut Option<Vec<T>>, data: Vec<T>) -> u32 {
    let n = data.len() as u32;
    if n != 0 {
        *slot = Some(data);
    }
    n
}

macro_rules! buffer_ptr {
    ($ptr:ident; |$s:ident| $slot:expr) => {
        #[no_mangle]
        pub extern "C" fn $ptr() -> u32 {
            ENGINE.with_borrow(|$s| $slot.as_ref().map_or(0, |v| v.as_ptr() as u32))
        }
    };
}

#[no_mangle]
pub extern "C" fn clouds_generate_shape_3d(size: u32, seed: u32) -> u32 {
    if !(8..=128).contains(&size) {
        return 0;
    }
    let pixels = threers_core::generate_cloud_shape_3d_rgba8(size as usize, seed);
    ENGINE.with_borrow_mut(|s| publish_buffer(&mut s.clouds.shape, pixels))
}

#[no_mangle]
pub extern "C" fn clouds_generate_detail_3d(size: u32, seed: u32) -> u32 {
    if !(8..=128).contains(&size) {
        return 0;
    }
    let pixels = threers_core::generate_cloud_detail_3d_rgba8(size as usize, seed);
    ENGINE.with_borrow_mut(|s| publish_buffer(&mut s.clouds.detail, pixels))
}

#[no_mangle]
pub extern "C" fn clouds_generate_curl_2d(size: u32, seed: u32) -> u32 {
    if !(8..=4096).contains(&size) {
        return 0;
    }
    let pixels = threers_core::generate_cloud_curl_2d_rgba8(size as usize, seed);
    ENGINE.with_borrow_mut(|s| publish_buffer(&mut s.clouds.curl, pixels))
}

#[no_mangle]
pub extern "C" fn clouds_generate_weather_2d(
    size: u32, seed: u32, coverage_bias: f32, anvil_bias: f32,
) -> u32 {
    if !(8..=4096).contains(&size) || !coverage_bias.is_finite() || !anvil_bias.is_finite() {
        return 0;
    }
    let pixels = threers_core::generate_local_weather_2d_rgba8(size as usize, seed, coverage_bias, anvil_bias);
    ENGINE.with_borrow_mut(|s| publish_buffer(&mut s.clouds.weather, pixels))
}

buffer_ptr!(clouds_shape_ptr; |s| s.clouds.shape);
buffer_ptr!(clouds_detail_ptr; |s| s.clouds.detail);
buffer_ptr!(clouds_curl_ptr; |s| s.clouds.curl);
buffer_ptr!(clouds_weather_ptr; |s| s.clouds.weather);

#[no_mangle]
pub extern "C" fn clouds_clear() -> u32 {
    ENGINE.with_borrow_mut(|s| s.clouds = CloudMaps::default());
    1
}

#[no_mangle]
pub extern "C" fn sky_generate_stars(count: u32, seed: u32) -> u32 {
    let stars = threers_core::generate_star_catalog_f32(count as usize, seed);
    ENGINE.with_borrow_mut(|s| publish_buffer(&mut s.stars, stars))
}

buffer_ptr!(sky_stars_ptr; |s| s.stars);

struct TerrainGrid {
    vertices: Vec<f32>,
    indices: Vec<u32>,
}

#[no_mangle]
pub extern "C" fn terrain_build_curved_grid(
    grid_res: u32, outer_radius: f32, planet_radius: f32, altitude: f32,
) -> u32 {
    let vertices = threers_core::build_curved_terrain_grid_f32(
        grid_res as usize, outer_radius, planet_radius, altitude,
    );
    if vertices.is_empty() || !vertices.iter().all(|v| v.is_finite()) {
        return 0;
    }
    let indices = threers_core::build_grid_indices_u32(grid_res as usize);
    let count = (vertices.len() / 8) as u32;
    ENGINE.with_borrow_mut(|s| s.terrain = Some(TerrainGrid { vertices, indices }));
    count
}

view!(terrain_vertices_ptr, terrain_vertices_len; |s| s.terrain.as_ref()?.vertices);
view!(terrain_indices_ptr, terrain_indices_len; |s| s.terrain.as_ref()?.indices);

#[no_mangle]
pub extern "C" fn sky_terrain_clear() -> u32 {
    ENGINE.with_borrow_mut(|s| {
        s.stars = None;
        s.terrain = None;
    });
    1
}

#[cfg(not(threert_no_tests))]
#[no_mangle]
pub extern "C" fn test_atmosphere_clouds_sky() -> u32 {
    threers_core::run_atmosphere_clouds_sky_tests() as u32
}

// Section 12: Pure-Rattle Radiance RGBE (.hdr) decoder & v0.4 parity self-test.
#[no_mangle]
pub extern "C" fn rattle_parse_rgbe_hdr(ptr: u32, len: u32) -> u32 {
    let Some(img) = fleet::parse_buffer(ptr, len, parse_rgbe_hdr) else {
        return 0;
    };
    ENGINE.with_borrow_mut(|s| s.rgbe = Some(img));
    1
}

#[no_mangle]
pub extern "C" fn rattle_rgbe_width() -> u32 {
    ENGINE.with_borrow(|s| s.rgbe.as_ref().map_or(0, |i| i.width))
}

#[no_mangle]
pub extern "C" fn rattle_rgbe_height() -> u32 {
    ENGINE.with_borrow(|s| s.rgbe.as_ref().map_or(0, |i| i.height))
}

view!(rattle_rgbe_data_ptr, rattle_rgbe_data_len; |s| s.rgbe.as_ref()?.data);

#[no_mangle]
pub extern "C" fn rattle_rgbe_clear() -> u32 {
    ENGINE.with_borrow_mut(|s| s.rgbe = None);
    1
}

#[cfg(not(threert_no_tests))]
#[no_mangle]
pub extern "C" fn test_v04_parity() -> u32 {
    threers_core::run_v04_parity_tests() as u32
}

// Section 13: Pure-Rattle engine crates (Gaussian splat radix sort + self-tests).
#[no_mangle]
pub extern "C" fn rattle_sort_splats(
    xyz_ptr: u32,
    count: u32,
    vx: f32,
    vy: f32,
    vz: f32,
    vw: f32,
    near: f32,
    far: f32,
    out_ptr: u32,
) -> u32 {
    if count == 0 || xyz_ptr == 0 || out_ptr == 0 {
        return 0;
    }
    let n = count as usize;
    let Some(floats) = n.checked_mul(3) else {
        return 0;
    };
    // SAFETY: Caller allocates xyz_ptr (3*count f32s) and out_ptr (count u32s) via rattle_alloc.
    let centers = unsafe { core::slice::from_raw_parts(xyz_ptr as *const f32, floats) };
    let res = threers_core::sort_splats_back_to_front(centers, [vx, vy, vz, vw], near, far);
    let vis = res.visible_count.min(n);
    let out = unsafe { core::slice::from_raw_parts_mut(out_ptr as *mut u32, n) };
    out[..vis].copy_from_slice(&res.sorted_indices[..vis]);
    vis as u32
}

#[cfg(not(threert_no_tests))]
#[no_mangle]
pub extern "C" fn test_crates_a() -> u32 {
    threers_core::run_crates_a_tests() as u32
}

#[cfg(not(threert_no_tests))]
#[no_mangle]
pub extern "C" fn test_crates_b() -> u32 {
    threers_core::run_crates_b_tests() as u32
}

// Section 14: General-purpose SoA scene, frustum culling, and indirect draw packing.
struct ManagedSoaScene {
    scene: SoaScene,
    handles: Vec<Option<SoaHandle>>,
    meshes: Vec<MeshArchetype>,
    deltas: Vec<ReactiveUnitDelta>,
    visible: Vec<u32>,
    frame: IndirectFrameBuilder,
    indirect_built: bool,
    qbvh: Qbvh4,
    qbvh_hits: Vec<u32>,
}

impl ManagedSoaScene {
    fn new(capacity: usize) -> Self {
        Self {
            scene: SoaScene::with_capacity(capacity),
            handles: Vec::with_capacity(capacity),
            meshes: Vec::new(),
            deltas: Vec::with_capacity(capacity),
            visible: Vec::with_capacity(capacity),
            frame: IndirectFrameBuilder::with_capacity(capacity, 8),
            indirect_built: false,
            qbvh: Qbvh4::with_capacity(capacity),
            qbvh_hits: Vec::new(),
        }
    }

    fn handle(&self, index: u32) -> Option<SoaHandle> {
        *self.handles.get(index as usize)?
    }
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([bytes[offset], bytes[offset + 1], bytes[offset + 2], bytes[offset + 3]])
}

fn read_f32_le(bytes: &[u8], offset: usize) -> f32 {
    f32::from_bits(read_u32_le(bytes, offset))
}

fn write_f32_le(bytes: &mut [u8], offset: usize, value: f32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_bits().to_le_bytes());
}

fn write_i32_le(bytes: &mut [u8], offset: usize, value: i32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn read_matrix4_le(bytes: &[u8], offset: usize) -> Option<Matrix4> {
    let mut elements = [0.0f32; 16];
    for (i, dst) in elements.iter_mut().enumerate() {
        let v = read_f32_le(bytes, offset + i * 4);
        if !v.is_finite() {
            return None;
        }
        *dst = v;
    }
    Some(Matrix4 { elements })
}

fn write_matrix4_le(bytes: &mut [u8], offset: usize, m: &[f32; 16]) {
    for (i, &v) in m.iter().enumerate() {
        write_f32_le(bytes, offset + i * 4, v);
    }
}

fn soa_slot_mut<T>(scene_id: u32, f: impl FnOnce(&mut ManagedSoaScene) -> T) -> Option<T> {
    if scene_id == 0 {
        return None;
    }
    ENGINE.with_borrow_mut(|s| {
        let slot = s.soa_scenes.get_mut((scene_id - 1) as usize)?.as_mut()?;
        Some(f(slot))
    })
}

fn soa_slot<T>(scene_id: u32, f: impl FnOnce(&ManagedSoaScene) -> T) -> Option<T> {
    if scene_id == 0 {
        return None;
    }
    ENGINE.with_borrow(|s| {
        let slot = s.soa_scenes.get((scene_id - 1) as usize)?.as_ref()?;
        Some(f(slot))
    })
}

#[no_mangle]
pub extern "C" fn rattle_soa_create(capacity: u32) -> u32 {
    const MAX_CAPACITY: u32 = 1_000_000;
    if capacity > MAX_CAPACITY {
        return 0;
    }
    let managed = ManagedSoaScene::new(capacity as usize);
    ENGINE.with_borrow_mut(|s| {
        if let Some((i, slot)) = s.soa_scenes.iter_mut().enumerate().find(|(_, x)| x.is_none()) {
            *slot = Some(managed);
            (i + 1) as u32
        } else {
            s.soa_scenes.push(Some(managed));
            s.soa_scenes.len() as u32
        }
    })
}

#[no_mangle]
pub extern "C" fn rattle_soa_destroy(scene_id: u32) -> u32 {
    if scene_id == 0 {
        return 0;
    }
    ENGINE.with_borrow_mut(|s| {
        let Some(slot) = s.soa_scenes.get_mut((scene_id - 1) as usize) else {
            return 0;
        };
        if slot.take().is_some() { 1 } else { 0 }
    })
}

#[no_mangle]
pub extern "C" fn rattle_soa_spawn(
    scene_id: u32,
    parent: u32,
    mesh_id: u32,
    material_id: u32,
    local_radius: f32,
) -> i32 {
    if !local_radius.is_finite() || local_radius < 0.0 {
        return -1;
    }
    soa_slot_mut(scene_id, |m| {
        if parent != SOA_NO_PARENT && m.handle(parent).is_none() {
            return -1;
        }
        let h = m.scene.spawn(parent);
        let idx = h.index as usize;
        if idx >= m.handles.len() {
            m.handles.resize(idx + 1, None);
        }
        m.handles[idx] = Some(h);
        m.scene.mesh_id[idx] = mesh_id;
        m.scene.material_id[idx] = material_id;
        m.scene.local_radius[idx] = local_radius;
        h.index as i32
    })
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn rattle_soa_despawn(scene_id: u32, index: u32) -> u32 {
    soa_slot_mut(scene_id, |m| {
        let Some(h) = m.handle(index) else {
            return 0;
        };
        if m.scene.despawn(h) {
            m.handles[index as usize] = None;
            1
        } else {
            0
        }
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_soa_set_parent(scene_id: u32, index: u32, parent: u32) -> u32 {
    soa_slot_mut(scene_id, |m| {
        let Some(h) = m.handle(index) else {
            return 0;
        };
        if parent != SOA_NO_PARENT && m.handle(parent).is_none() {
            return 0;
        }
        u32::from(m.scene.set_parent(h, parent))
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_soa_set_transform(
    scene_id: u32,
    index: u32,
    px: f32, py: f32, pz: f32,
    qx: f32, qy: f32, qz: f32, qw: f32,
    sx: f32, sy: f32, sz: f32,
) -> u32 {
    if ![px, py, pz, qx, qy, qz, qw, sx, sy, sz].iter().all(|v| v.is_finite()) {
        return 0;
    }
    soa_slot_mut(scene_id, |m| {
        if m.handle(index).is_none() {
            return 0;
        }
        let i = index as usize;
        m.scene.px[i] = px; m.scene.py[i] = py; m.scene.pz[i] = pz;
        m.scene.qx[i] = qx; m.scene.qy[i] = qy; m.scene.qz[i] = qz; m.scene.qw[i] = qw;
        m.scene.sx[i] = sx; m.scene.sy[i] = sy; m.scene.sz[i] = sz;
        m.scene.dirty[i] = 1;
        1
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_soa_set_meta(
    scene_id: u32,
    index: u32,
    visible: u32,
    mesh_id: u32,
    material_id: u32,
    local_radius: f32,
    r: f32, g: f32, b: f32, a: f32,
) -> u32 {
    if ![local_radius, r, g, b, a].iter().all(|v| v.is_finite()) || local_radius < 0.0 {
        return 0;
    }
    soa_slot_mut(scene_id, |m| {
        if m.handle(index).is_none() {
            return 0;
        }
        let i = index as usize;
        m.scene.visible[i] = u8::from(visible != 0);
        m.scene.mesh_id[i] = mesh_id;
        m.scene.material_id[i] = material_id;
        if m.scene.local_radius[i] != local_radius {
            m.scene.local_radius[i] = local_radius;
            m.scene.dirty[i] = 1;
        }
        m.scene.color_rgba[i] = [r, g, b, a];
        1
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_soa_apply_deltas(scene_id: u32, ptr: u32, count: u32) -> i32 {
    if count == 0 {
        return soa_slot(scene_id, |_| 0).unwrap_or(-1);
    }
    let Some(byte_len) = count.checked_mul(36) else {
        return -1;
    };
    let Some(parsed) = fleet::parse_buffer(ptr, byte_len, |bytes| {
        let mut items = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            let base = i * 36;
            let index = read_u32_le(bytes, base);
            let px = read_f32_le(bytes, base + 4);
            let py = read_f32_le(bytes, base + 8);
            let pz = read_f32_le(bytes, base + 12);
            let qx = read_f32_le(bytes, base + 16);
            let qy = read_f32_le(bytes, base + 20);
            let qz = read_f32_le(bytes, base + 24);
            let qw = read_f32_le(bytes, base + 28);
            let flags = read_u32_le(bytes, base + 32);
            let has_rot = (flags & 1) != 0;
            if ![px, py, pz].iter().all(|v| v.is_finite())
                || (has_rot && ![qx, qy, qz, qw].iter().all(|v| v.is_finite()))
            {
                return None;
            }
            items.push((
                ReactiveUnitDelta { index, px, py, pz, qx, qy, qz, qw, has_rot },
                flags,
            ));
        }
        Some(items)
    }) else {
        return -1;
    };
    soa_slot_mut(scene_id, |m| {
        m.deltas.clear();
        let mut vis_changed = 0usize;
        for &(delta, flags) in &parsed {
            if (flags & 2) != 0 && m.handle(delta.index).is_some() {
                let idx = delta.index as usize;
                let v = u8::from((flags & 4) != 0);
                if m.scene.visible[idx] != v {
                    m.scene.visible[idx] = v;
                    vis_changed += 1;
                }
            }
            m.deltas.push(delta);
        }
        let changed = m.scene.apply_reactive_deltas(&m.deltas);
        (changed + vis_changed) as i32
    })
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn rattle_soa_set_meshes(scene_id: u32, ptr: u32, count: u32) -> u32 {
    if count == 0 {
        return soa_slot_mut(scene_id, |m| {
            m.meshes.clear();
            m.indirect_built = false;
            1
        })
        .unwrap_or(0);
    }
    let Some(byte_len) = count.checked_mul(12) else {
        return 0;
    };
    let Some(meshes) = fleet::parse_buffer(ptr, byte_len, |bytes| {
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            let base = i * 12;
            let index_count = read_u32_le(bytes, base);
            if index_count == 0 {
                return None;
            }
            out.push(MeshArchetype {
                index_count,
                first_index: read_u32_le(bytes, base + 4),
                base_vertex: read_u32_le(bytes, base + 8) as i32,
            });
        }
        Some(out)
    }) else {
        return 0;
    };
    soa_slot_mut(scene_id, |m| {
        m.meshes = meshes;
        m.indirect_built = false;
        1
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_soa_update_and_cull(
    scene_id: u32,
    planes_ptr: u32,
    num_materials: u32,
) -> i32 {
    let Some(frustum) = fleet::parse_buffer(planes_ptr, 96, |bytes| {
        let mut planes = [Plane::default(); 6];
        for (i, dst) in planes.iter_mut().enumerate() {
            let nx = read_f32_le(bytes, i * 16);
            let ny = read_f32_le(bytes, i * 16 + 4);
            let nz = read_f32_le(bytes, i * 16 + 8);
            let c = read_f32_le(bytes, i * 16 + 12);
            if ![nx, ny, nz, c].iter().all(|v| v.is_finite()) {
                return None;
            }
            *dst = Plane { normal: Vector3::new(nx, ny, nz), constant: c };
        }
        Some(Frustum::new(planes))
    }) else {
        return -1;
    };
    soa_slot_mut(scene_id, |m| {
        m.scene.update_world_matrices();
        m.scene.cull_frustum_4wide(&frustum, &mut m.visible);
        if num_materials > 0 && !m.meshes.is_empty() {
            m.frame.build(&m.scene, &m.visible, &m.meshes, num_materials);
            m.indirect_built = true;
        } else {
            m.frame.instances.clear();
            m.frame.commands.clear();
            m.indirect_built = false;
        }
        m.visible.len() as i32
    })
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn rattle_soa_visible_ptr(scene_id: u32) -> u32 {
    soa_slot(scene_id, |m| {
        if m.visible.is_empty() { 0 } else { m.visible.as_ptr() as u32 }
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_soa_visible_len(scene_id: u32) -> u32 {
    soa_slot(scene_id, |m| m.visible.len() as u32).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_soa_world_matrices_ptr(scene_id: u32) -> u32 {
    soa_slot(scene_id, |m| {
        if m.scene.world_m.is_empty() { 0 } else { m.scene.world_m.as_ptr() as u32 }
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_soa_world_matrices_len(scene_id: u32) -> u32 {
    soa_slot(scene_id, |m| m.scene.world_m.len() as u32).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_soa_instances_ptr(scene_id: u32) -> u32 {
    soa_slot(scene_id, |m| {
        if !m.indirect_built || m.frame.instances.is_empty() {
            0
        } else {
            m.frame.instances.as_ptr() as u32
        }
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_soa_instances_byte_len(scene_id: u32) -> u32 {
    soa_slot(scene_id, |m| {
        if !m.indirect_built {
            0
        } else {
            (m.frame.instances.len() * std::mem::size_of::<GpuInstanceTransform>()) as u32
        }
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_soa_commands_ptr(scene_id: u32) -> u32 {
    soa_slot(scene_id, |m| {
        if !m.indirect_built || m.frame.commands.is_empty() {
            0
        } else {
            m.frame.commands.as_ptr() as u32
        }
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_soa_commands_count(scene_id: u32) -> u32 {
    soa_slot(scene_id, |m| {
        if !m.indirect_built {
            0
        } else {
            let _ = std::mem::size_of::<DrawIndexedIndirectCmd>();
            m.frame.commands.len() as u32
        }
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_soa_qbvh_build(scene_id: u32) -> i32 {
    soa_slot_mut(scene_id, |m| {
        m.scene.update_world_matrices();
        m.qbvh.build_from_soa(&m.scene);
        m.qbvh_hits.clear();
        m.qbvh.prim_ids.len() as i32
    })
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn rattle_soa_qbvh_raycast(
    scene_id: u32,
    ox: f32, oy: f32, oz: f32,
    dx: f32, dy: f32, dz: f32,
    out_t_ptr: u32,
) -> i32 {
    if ![ox, oy, oz, dx, dy, dz].iter().all(|v| v.is_finite())
        || dx * dx + dy * dy + dz * dz == 0.0
    {
        return -1;
    }
    let ray = Ray::new(Vector3::new(ox, oy, oz), Vector3::new(dx, dy, dz));
    if out_t_ptr == 0 {
        return soa_slot(scene_id, |m| match m.qbvh.raycast_first(&ray) {
            Some((id, _)) => id as i32,
            None => -1,
        })
        .unwrap_or(-1);
    }
    fleet::with_mut_range(out_t_ptr, 4, |out| {
        soa_slot(scene_id, |m| match m.qbvh.raycast_first(&ray) {
            Some((id, t)) => {
                write_f32_le(out, 0, t);
                id as i32
            }
            None => {
                write_f32_le(out, 0, f32::INFINITY);
                -1
            }
        })
    })
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn rattle_soa_qbvh_raycast_batch(
    scene_id: u32,
    rays_ptr: u32,
    count: u32,
    out_ids_ptr: u32,
    out_t_ptr: u32,
) -> i32 {
    if count == 0 {
        return soa_slot(scene_id, |_| 0).unwrap_or(-1);
    }
    let Some(rays_bytes) = count.checked_mul(24) else {
        return -1;
    };
    let Some(out_bytes) = count.checked_mul(4) else {
        return -1;
    };
    fleet::with_io2_ranges(
        [(rays_ptr, rays_bytes, false)],
        (out_ids_ptr, out_bytes, false),
        (out_t_ptr, out_bytes, true),
        |ins, out_ids, mut out_ts| {
            let rays_buf = ins[0]?;
            let ids_buf = out_ids?;
            let n = count as usize;
            // Pre-validate finite ray inputs before writing outputs.
            for i in 0..n {
                let b = i * 24;
                for k in 0..6 {
                    if !read_f32_le(rays_buf, b + k * 4).is_finite() {
                        return None;
                    }
                }
            }
            soa_slot(scene_id, |m| {
                let mut hits = 0i32;
                for i in 0..n {
                    let b = i * 24;
                    let ox = read_f32_le(rays_buf, b);
                    let oy = read_f32_le(rays_buf, b + 4);
                    let oz = read_f32_le(rays_buf, b + 8);
                    let dx = read_f32_le(rays_buf, b + 12);
                    let dy = read_f32_le(rays_buf, b + 16);
                    let dz = read_f32_le(rays_buf, b + 20);
                    let res = if dx * dx + dy * dy + dz * dz > 0.0 {
                        m.qbvh.raycast_first(&Ray::new(
                            Vector3::new(ox, oy, oz),
                            Vector3::new(dx, dy, dz),
                        ))
                    } else {
                        None
                    };
                    match res {
                        Some((id, t)) => {
                            write_i32_le(ids_buf, i * 4, id as i32);
                            if let Some(ts) = out_ts.as_deref_mut() {
                                write_f32_le(ts, i * 4, t);
                            }
                            hits += 1;
                        }
                        None => {
                            write_i32_le(ids_buf, i * 4, -1);
                            if let Some(ts) = out_ts.as_deref_mut() {
                                write_f32_le(ts, i * 4, f32::INFINITY);
                            }
                        }
                    }
                }
                hits
            })
        },
    )
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn rattle_soa_qbvh_query_box(
    scene_id: u32,
    min_x: f32, min_y: f32, min_z: f32,
    max_x: f32, max_y: f32, max_z: f32,
) -> i32 {
    if ![min_x, min_y, min_z, max_x, max_y, max_z].iter().all(|v| v.is_finite()) {
        return -1;
    }
    soa_slot_mut(scene_id, |m| {
        if min_x > max_x || min_y > max_y || min_z > max_z {
            m.qbvh_hits.clear();
            return 0;
        }
        let (count, _) = m.qbvh.query_box_overlaps(
            min_x, min_y, min_z, max_x, max_y, max_z, &mut m.qbvh_hits,
        );
        count as i32
    })
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn rattle_soa_qbvh_hits_ptr(scene_id: u32) -> u32 {
    soa_slot(scene_id, |m| {
        if m.qbvh_hits.is_empty() { 0 } else { m.qbvh_hits.as_ptr() as u32 }
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_soa_qbvh_hits_len(scene_id: u32) -> u32 {
    soa_slot(scene_id, |m| m.qbvh_hits.len() as u32).unwrap_or(0)
}

#[inline(always)]
unsafe fn mat4_mul_ptrs_simd(a: *const f32, b: *const f32, out: *mut f32) {
    let a0 = core::ptr::read_unaligned(a as *const v128);
    let a1 = core::ptr::read_unaligned(a.add(4) as *const v128);
    let a2 = core::ptr::read_unaligned(a.add(8) as *const v128);
    let a3 = core::ptr::read_unaligned(a.add(12) as *const v128);
    let mut c = 0usize;
    while c < 16 {
        let b0 = f32x4_splat(core::ptr::read_unaligned(b.add(c)));
        let b1 = f32x4_splat(core::ptr::read_unaligned(b.add(c + 1)));
        let b2 = f32x4_splat(core::ptr::read_unaligned(b.add(c + 2)));
        let b3 = f32x4_splat(core::ptr::read_unaligned(b.add(c + 3)));
        let col = f32x4_add(
            f32x4_add(f32x4_mul(a0, b0), f32x4_mul(a1, b1)),
            f32x4_add(f32x4_mul(a2, b2), f32x4_mul(a3, b3)),
        );
        core::ptr::write_unaligned(out.add(c) as *mut v128, col);
        c += 4;
    }
}

#[inline(always)]
fn mat4_mul_simd(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    // SAFETY: all slices are 16 contiguous f32 values.
    unsafe {
        mat4_mul_ptrs_simd(a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
    }
    out
}

#[no_mangle]
pub extern "C" fn rattle_cull_spheres(
    planes_ptr: u32,
    spheres_ptr: u32,
    count: u32,
    out_mask_ptr: u32,
) -> i32 {
    if count == 0 {
        return 0;
    }
    let Some(spheres_bytes) = count.checked_mul(16) else {
        return -1;
    };
    fleet::with_io_ranges(
        [(planes_ptr, 96, false), (spheres_ptr, spheres_bytes, false)],
        out_mask_ptr,
        count,
        |ins, out| {
            let p_bytes = ins[0]?;
            let s_bytes = ins[1]?;
            let mut pl = [0.0f32; 24];
            for (i, dst) in pl.iter_mut().enumerate() {
                let v = read_f32_le(p_bytes, i * 4);
                if !v.is_finite() {
                    return None;
                }
                *dst = v;
            }
            let (x0, y0, z0, d0) = (pl[0], pl[1], pl[2], pl[3]);
            let (x1, y1, z1, d1) = (pl[4], pl[5], pl[6], pl[7]);
            let (x2, y2, z2, d2) = (pl[8], pl[9], pl[10], pl[11]);
            let (x3, y3, z3, d3) = (pl[12], pl[13], pl[14], pl[15]);
            let (x4, y4, z4, d4) = (pl[16], pl[17], pl[18], pl[19]);
            let (x5, y5, z5, d5) = (pl[20], pl[21], pl[22], pl[23]);
            let n = count as usize;
            let mut visible = 0u32;
            let mut i = 0usize;
            // SIMD128 4-wide sphere frustum test (transposes 4 AoS xyzw spheres into SoA lanes).
            let vx0 = f32x4_splat(x0); let vy0 = f32x4_splat(y0); let vz0 = f32x4_splat(z0); let vd0 = f32x4_splat(d0);
            let vx1 = f32x4_splat(x1); let vy1 = f32x4_splat(y1); let vz1 = f32x4_splat(z1); let vd1 = f32x4_splat(d1);
            let vx2 = f32x4_splat(x2); let vy2 = f32x4_splat(y2); let vz2 = f32x4_splat(z2); let vd2 = f32x4_splat(d2);
            let vx3 = f32x4_splat(x3); let vy3 = f32x4_splat(y3); let vz3 = f32x4_splat(z3); let vd3 = f32x4_splat(d3);
            let vx4 = f32x4_splat(x4); let vy4 = f32x4_splat(y4); let vz4 = f32x4_splat(z4); let vd4 = f32x4_splat(d4);
            let vx5 = f32x4_splat(x5); let vy5 = f32x4_splat(y5); let vz5 = f32x4_splat(z5); let vd5 = f32x4_splat(d5);
            let vzero = f32x4_splat(0.0);
            let vinf = f32x4_splat(f32::INFINITY);
            let s_ptr = s_bytes.as_ptr();
            while i + 4 <= n {
                // SAFETY: (i + 4) * 16 <= n * 16 == s_bytes.len(); read_unaligned allows any byte alignment.
                let (s0, s1, s2, s3) = unsafe {
                    let base = s_ptr.add(i * 16);
                    (
                        core::ptr::read_unaligned(base as *const v128),
                        core::ptr::read_unaligned(base.add(16) as *const v128),
                        core::ptr::read_unaligned(base.add(32) as *const v128),
                        core::ptr::read_unaligned(base.add(48) as *const v128),
                    )
                };
                let t0 = i32x4_shuffle::<0, 4, 1, 5>(s0, s1);
                let t1 = i32x4_shuffle::<2, 6, 3, 7>(s0, s1);
                let t2 = i32x4_shuffle::<0, 4, 1, 5>(s2, s3);
                let t3 = i32x4_shuffle::<2, 6, 3, 7>(s2, s3);
                let xs = i32x4_shuffle::<0, 1, 4, 5>(t0, t2);
                let ys = i32x4_shuffle::<2, 3, 6, 7>(t0, t2);
                let zs = i32x4_shuffle::<0, 1, 4, 5>(t1, t3);
                let rs = i32x4_shuffle::<2, 3, 6, 7>(t1, t3);
                let neg_r = f32x4_neg(rs);
                let unbounded = f32x4_lt(rs, vzero);
                let finite = v128_and(
                    v128_and(f32x4_lt(f32x4_abs(xs), vinf), f32x4_lt(f32x4_abs(ys), vinf)),
                    v128_and(f32x4_lt(f32x4_abs(zs), vinf), f32x4_lt(f32x4_abs(rs), vinf)),
                );
                let p0 = f32x4_ge(f32x4_add(f32x4_add(f32x4_mul(vx0, xs), f32x4_mul(vy0, ys)), f32x4_add(f32x4_mul(vz0, zs), vd0)), neg_r);
                let p1 = f32x4_ge(f32x4_add(f32x4_add(f32x4_mul(vx1, xs), f32x4_mul(vy1, ys)), f32x4_add(f32x4_mul(vz1, zs), vd1)), neg_r);
                let p2 = f32x4_ge(f32x4_add(f32x4_add(f32x4_mul(vx2, xs), f32x4_mul(vy2, ys)), f32x4_add(f32x4_mul(vz2, zs), vd2)), neg_r);
                let p3 = f32x4_ge(f32x4_add(f32x4_add(f32x4_mul(vx3, xs), f32x4_mul(vy3, ys)), f32x4_add(f32x4_mul(vz3, zs), vd3)), neg_r);
                let p4 = f32x4_ge(f32x4_add(f32x4_add(f32x4_mul(vx4, xs), f32x4_mul(vy4, ys)), f32x4_add(f32x4_mul(vz4, zs), vd4)), neg_r);
                let p5 = f32x4_ge(f32x4_add(f32x4_add(f32x4_mul(vx5, xs), f32x4_mul(vy5, ys)), f32x4_add(f32x4_mul(vz5, zs), vd5)), neg_r);
                let inside = v128_and(v128_and(v128_and(p0, p1), v128_and(p2, p3)), v128_and(p4, p5));
                let vis = v128_or(unbounded, v128_and(finite, inside));
                let bits = i32x4_bitmask(vis) as u32;
                out[i] = (bits & 1) as u8;
                out[i + 1] = ((bits >> 1) & 1) as u8;
                out[i + 2] = ((bits >> 2) & 1) as u8;
                out[i + 3] = ((bits >> 3) & 1) as u8;
                visible += bits.count_ones();
                i += 4;
            }
            while i < n {
                let base = i * 16;
                let x = read_f32_le(s_bytes, base);
                let y = read_f32_le(s_bytes, base + 4);
                let z = read_f32_le(s_bytes, base + 8);
                let r = read_f32_le(s_bytes, base + 12);
                let vis = if r < 0.0 {
                    1u8
                } else if x.is_finite() && y.is_finite() && z.is_finite() && r.is_finite() {
                    let neg_r = -r;
                    let outside = (x0 * x + y0 * y + z0 * z + d0 < neg_r)
                        | (x1 * x + y1 * y + z1 * z + d1 < neg_r)
                        | (x2 * x + y2 * y + z2 * z + d2 < neg_r)
                        | (x3 * x + y3 * y + z3 * z + d3 < neg_r)
                        | (x4 * x + y4 * y + z4 * z + d4 < neg_r)
                        | (x5 * x + y5 * y + z5 * z + d5 < neg_r);
                    u8::from(!outside)
                } else {
                    0u8
                };
                out[i] = vis;
                visible += vis as u32;
                i += 1;
            }
            Some(visible as i32)
        },
    )
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn rattle_mat4_mul_batch_simd(
    units_ptr: u32,
    unit_count: u32,
    locals_ptr: u32,
    local_count: u32,
    jobs_ptr: u32,
    job_count: u32,
    out_ptr: u32,
    out_count: u32,
) -> i32 {
    if job_count == 0 {
        return 0;
    }
    let Some(unit_bytes) = unit_count.checked_mul(64) else {
        return -1;
    };
    let Some(local_bytes) = local_count.checked_mul(64) else {
        return -1;
    };
    let Some(job_bytes) = job_count.checked_mul(12) else {
        return -1;
    };
    let Some(out_bytes) = out_count.checked_mul(64) else {
        return -1;
    };
    if unit_count == 0 || out_count == 0 {
        return -1;
    }
    fleet::with_io_ranges(
        [
            (units_ptr, unit_bytes, false),
            (locals_ptr, local_bytes, local_count == 0),
            (jobs_ptr, job_bytes, false),
        ],
        out_ptr,
        out_bytes,
        |ins, out| {
            let u_bytes = ins[0]?;
            let l_bytes = ins[1];
            let j_bytes = ins[2]?;
            let u_cap = unit_count as usize;
            let l_cap = local_count as usize;
            let o_cap = out_count as usize;
            let count = job_count as usize;
            // Pre-validate every job index so failed calls never partially write output.
            for i in 0..count {
                let off = i * 12;
                let ui = read_u32_le(j_bytes, off) as usize;
                let li = read_u32_le(j_bytes, off + 4);
                let oi = read_u32_le(j_bytes, off + 8) as usize;
                if ui >= u_cap || oi >= o_cap || (li != u32::MAX && (l_bytes.is_none() || (li as usize) >= l_cap)) {
                    return None;
                }
            }
            let u_ptr = u_bytes.as_ptr() as *const f32;
            let l_ptr = l_bytes.map_or(core::ptr::null(), |b| b.as_ptr() as *const f32);
            let o_ptr = out.as_mut_ptr() as *mut f32;
            for i in 0..count {
                let off = i * 12;
                let ui = read_u32_le(j_bytes, off) as usize;
                let li = read_u32_le(j_bytes, off + 4);
                let oi = read_u32_le(j_bytes, off + 8) as usize;
                // SAFETY: all indices were bounds-checked against u_cap, l_cap, and o_cap above.
                unsafe {
                    let up = u_ptr.add(ui * 16);
                    let op = o_ptr.add(oi * 16);
                    if li == u32::MAX {
                        core::ptr::write_unaligned(op as *mut v128, core::ptr::read_unaligned(up as *const v128));
                        core::ptr::write_unaligned(op.add(4) as *mut v128, core::ptr::read_unaligned(up.add(4) as *const v128));
                        core::ptr::write_unaligned(op.add(8) as *mut v128, core::ptr::read_unaligned(up.add(8) as *const v128));
                        core::ptr::write_unaligned(op.add(12) as *mut v128, core::ptr::read_unaligned(up.add(12) as *const v128));
                    } else {
                        mat4_mul_ptrs_simd(up, l_ptr.add((li as usize) * 16), op);
                    }
                }
            }
            Some(job_count as i32)
        },
    )
    .unwrap_or(-1)
}

// Section 15: Batched skeletal hierarchy & compact skin palette evaluation.
struct ManagedRig {
    rig: HierarchyRig,
    inv_bind: Vec<Matrix4>,
    world_flat: Vec<f32>,
    skin_flat: Vec<f32>,
    palette_flat: Vec<f32>,
}

impl ManagedRig {
    fn refresh(&mut self) {
        self.rig.update_world_matrices();
        let count = self.rig.world_matrices.len();
        self.world_flat.resize(count * 16, 0.0);
        self.skin_flat.resize(count * 16, 0.0);
        for i in 0..count {
            let world = &self.rig.world_matrices[i].elements;
            self.world_flat[i * 16..(i + 1) * 16].copy_from_slice(world);
            let skin = mat4_mul_simd(world, &self.inv_bind[i].elements);
            self.skin_flat[i * 16..(i + 1) * 16].copy_from_slice(&skin);
        }
        self.palette_flat.clear();
        self.palette_flat.extend_from_slice(&self.skin_flat);
    }
}

fn rig_slot_mut<T>(rig_id: u32, f: impl FnOnce(&mut ManagedRig) -> T) -> Option<T> {
    if rig_id == 0 {
        return None;
    }
    ENGINE.with_borrow_mut(|s| {
        let slot = s.rigs.get_mut((rig_id - 1) as usize)?.as_mut()?;
        Some(f(slot))
    })
}

fn rig_slot<T>(rig_id: u32, f: impl FnOnce(&ManagedRig) -> T) -> Option<T> {
    if rig_id == 0 {
        return None;
    }
    ENGINE.with_borrow(|s| {
        let slot = s.rigs.get((rig_id - 1) as usize)?.as_ref()?;
        Some(f(slot))
    })
}

#[no_mangle]
pub extern "C" fn rattle_rig_create(
    parents_ptr: u32,
    local_mats_ptr: u32,
    inv_bind_ptr: u32,
    bone_count: u32,
) -> u32 {
    const MAX_BONES: u32 = 65_536;
    if bone_count == 0 || bone_count > MAX_BONES {
        return 0;
    }
    let parent_bytes = bone_count * 4;
    let mat_bytes = bone_count * 64;
    let Some(mut managed) = fleet::with_read_ranges(
        [
            (parents_ptr, parent_bytes, false),
            (local_mats_ptr, mat_bytes, true),
            (inv_bind_ptr, mat_bytes, true),
        ],
        |ins| {
            let parents = ins[0]?;
            let locals = ins[1];
            let inv_binds = ins[2];
            let count = bone_count as usize;
            let mut bones = Vec::with_capacity(count);
            for i in 0..count {
                let parent = read_u32_le(parents, i * 4) as i32;
                let local_matrix = match locals {
                    Some(buf) => read_matrix4_le(buf, i * 64)?,
                    None => Matrix4::identity(),
                };
                bones.push(HierarchyBone {
                    name: Vec::new(),
                    parent,
                    visible: true,
                    billboard: 0,
                    local_matrix,
                });
            }
            let rig = HierarchyRig::new(bones);
            let mut inv_bind = Vec::with_capacity(count);
            match inv_binds {
                Some(buf) => {
                    for i in 0..count {
                        inv_bind.push(read_matrix4_le(buf, i * 64)?);
                    }
                }
                None => {
                    for i in 0..count {
                        inv_bind.push(rig.world_matrices[i].invert());
                    }
                }
            }
            Some(ManagedRig {
                rig,
                inv_bind,
                world_flat: Vec::with_capacity(count * 16),
                skin_flat: Vec::with_capacity(count * 16),
                palette_flat: Vec::with_capacity(count * 16),
            })
        },
    ) else {
        return 0;
    };
    managed.refresh();
    ENGINE.with_borrow_mut(|s| {
        if let Some((i, slot)) = s.rigs.iter_mut().enumerate().find(|(_, x)| x.is_none()) {
            *slot = Some(managed);
            (i + 1) as u32
        } else {
            s.rigs.push(Some(managed));
            s.rigs.len() as u32
        }
    })
}

#[no_mangle]
pub extern "C" fn rattle_rig_destroy(rig_id: u32) -> u32 {
    if rig_id == 0 {
        return 0;
    }
    ENGINE.with_borrow_mut(|s| {
        let Some(slot) = s.rigs.get_mut((rig_id - 1) as usize) else {
            return 0;
        };
        if slot.take().is_some() { 1 } else { 0 }
    })
}

#[no_mangle]
pub extern "C" fn rattle_rig_set_locals(
    rig_id: u32,
    mats_ptr: u32,
    start_bone: u32,
    count: u32,
) -> u32 {
    if count == 0 {
        return rig_slot(rig_id, |r| u32::from((start_bone as usize) <= r.rig.bones.len())).unwrap_or(0);
    }
    let Some(byte_len) = count.checked_mul(64) else {
        return 0;
    };
    let Some(mats) = fleet::parse_buffer(mats_ptr, byte_len, |bytes| {
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            out.push(read_matrix4_le(bytes, i * 64)?);
        }
        Some(out)
    }) else {
        return 0;
    };
    rig_slot_mut(rig_id, |r| {
        let start = start_bone as usize;
        let Some(end) = start.checked_add(mats.len()) else {
            return 0;
        };
        if end > r.rig.bones.len() {
            return 0;
        }
        for (i, mat) in mats.into_iter().enumerate() {
            r.rig.bones[start + i].local_matrix = mat;
        }
        1
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_rig_set_trs(
    rig_id: u32,
    trs_ptr: u32,
    start_bone: u32,
    count: u32,
) -> u32 {
    if count == 0 {
        return rig_slot(rig_id, |r| u32::from((start_bone as usize) <= r.rig.bones.len())).unwrap_or(0);
    }
    let Some(byte_len) = count.checked_mul(40) else {
        return 0;
    };
    let Some(mats) = fleet::parse_buffer(trs_ptr, byte_len, |bytes| {
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            let b = i * 40;
            let px = read_f32_le(bytes, b);
            let py = read_f32_le(bytes, b + 4);
            let pz = read_f32_le(bytes, b + 8);
            let qx = read_f32_le(bytes, b + 12);
            let qy = read_f32_le(bytes, b + 16);
            let qz = read_f32_le(bytes, b + 20);
            let qw = read_f32_le(bytes, b + 24);
            let sx = read_f32_le(bytes, b + 28);
            let sy = read_f32_le(bytes, b + 32);
            let sz = read_f32_le(bytes, b + 36);
            if ![px, py, pz, qx, qy, qz, qw, sx, sy, sz].iter().all(|v| v.is_finite()) {
                return None;
            }
            out.push(Matrix4::compose(
                Vector3::new(px, py, pz),
                Quaternion::new(qx, qy, qz, qw),
                Vector3::new(sx, sy, sz),
            ));
        }
        Some(out)
    }) else {
        return 0;
    };
    rig_slot_mut(rig_id, |r| {
        let start = start_bone as usize;
        let Some(end) = start.checked_add(mats.len()) else {
            return 0;
        };
        if end > r.rig.bones.len() {
            return 0;
        }
        for (i, mat) in mats.into_iter().enumerate() {
            r.rig.bones[start + i].local_matrix = mat;
        }
        1
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_rig_update(rig_id: u32) -> u32 {
    rig_slot_mut(rig_id, |r| {
        r.refresh();
        r.rig.bones.len() as u32
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_rig_pack_palette(
    rig_id: u32,
    map_ptr: u32,
    map_len: u32,
    out_ptr: u32,
) -> u32 {
    if map_len == 0 {
        return 0;
    }
    let Some(map_bytes) = map_len.checked_mul(4) else {
        return 0;
    };
    if out_ptr == 0 {
        let Some(indices) = fleet::parse_buffer(map_ptr, map_bytes, |bytes| {
            let mut out = Vec::with_capacity(map_len as usize);
            for i in 0..map_len as usize {
                out.push(read_u32_le(bytes, i * 4));
            }
            Some(out)
        }) else {
            return 0;
        };
        return rig_slot_mut(rig_id, |r| {
            let bones = r.rig.bones.len();
            if indices.iter().any(|&idx| idx as usize >= bones) {
                return 0;
            }
            r.palette_flat.resize(indices.len() * 16, 0.0);
            for (slot, &idx) in indices.iter().enumerate() {
                let src = idx as usize * 16;
                let dst = slot * 16;
                r.palette_flat[dst..dst + 16].copy_from_slice(&r.skin_flat[src..src + 16]);
            }
            map_len
        })
        .unwrap_or(0);
    }
    let Some(out_bytes) = map_len.checked_mul(64) else {
        return 0;
    };
    let Some(bone_count) = rig_slot(rig_id, |r| r.rig.bones.len()) else {
        return 0;
    };
    fleet::with_io_ranges([(map_ptr, map_bytes, false)], out_ptr, out_bytes, |ins, out| {
        let map_buf = ins[0]?;
        for slot in 0..map_len as usize {
            if read_u32_le(map_buf, slot * 4) as usize >= bone_count {
                return None;
            }
        }
        rig_slot(rig_id, |r| {
            for slot in 0..map_len as usize {
                let idx = read_u32_le(map_buf, slot * 4) as usize;
                let src = &r.skin_flat[idx * 16..(idx + 1) * 16];
                for (k, &v) in src.iter().enumerate() {
                    write_f32_le(out, slot * 64 + k * 4, v);
                }
            }
            map_len
        })
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_rig_world_ptr(rig_id: u32) -> u32 {
    rig_slot(rig_id, |r| if r.world_flat.is_empty() { 0 } else { r.world_flat.as_ptr() as u32 })
        .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_rig_world_len(rig_id: u32) -> u32 {
    rig_slot(rig_id, |r| r.world_flat.len() as u32).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_rig_palette_ptr(rig_id: u32) -> u32 {
    rig_slot(rig_id, |r| if r.palette_flat.is_empty() { 0 } else { r.palette_flat.as_ptr() as u32 })
        .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_rig_palette_len(rig_id: u32) -> u32 {
    rig_slot(rig_id, |r| r.palette_flat.len() as u32).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_skin_eval_batch(
    world_ptr: u32,
    inv_bind_ptr: u32,
    bone_count: u32,
    bone_map_ptr: u32,
    palette_count: u32,
    bind_pair_ptr: u32,
    out_ptr: u32,
) -> u32 {
    if bone_count == 0 || palette_count == 0 {
        return 0;
    }
    if bone_map_ptr == 0 && palette_count > bone_count {
        return 0;
    }
    let Some(bone_bytes) = bone_count.checked_mul(64) else {
        return 0;
    };
    let Some(map_bytes) = palette_count.checked_mul(4) else {
        return 0;
    };
    let Some(out_bytes) = palette_count.checked_mul(64) else {
        return 0;
    };
    fleet::with_io_ranges(
        [
            (world_ptr, bone_bytes, false),
            (inv_bind_ptr, bone_bytes, false),
            (bone_map_ptr, map_bytes, true),
            (bind_pair_ptr, 128, true),
        ],
        out_ptr,
        out_bytes,
        |ins, out| {
            let world_buf = ins[0]?;
            let inv_buf = ins[1]?;
            let map_buf = ins[2];
            let bind_pair = match ins[3] {
                Some(buf) => Some((read_matrix4_le(buf, 0)?, read_matrix4_le(buf, 64)?)),
                None => None,
            };
            let bones = bone_count as usize;
            // Pre-validate map indices and finite matrices so failed calls never partially write output.
            for slot in 0..palette_count as usize {
                let idx = match map_buf {
                    Some(mb) => {
                        let i = read_u32_le(mb, slot * 4) as usize;
                        if i >= bones { return None; }
                        i
                    }
                    None => slot,
                };
                read_matrix4_le(world_buf, idx * 64)?;
                read_matrix4_le(inv_buf, idx * 64)?;
            }
            for slot in 0..palette_count as usize {
                let idx = match map_buf {
                    Some(mb) => read_u32_le(mb, slot * 4) as usize,
                    None => slot,
                };
                let w = read_matrix4_le(world_buf, idx * 64)?;
                let ib = read_matrix4_le(inv_buf, idx * 64)?;
                let skin = match &bind_pair {
                    Some((bind_inv, bind)) => {
                        let t0 = mat4_mul_simd(&bind_inv.elements, &w.elements);
                        let t1 = mat4_mul_simd(&t0, &ib.elements);
                        mat4_mul_simd(&t1, &bind.elements)
                    }
                    None => mat4_mul_simd(&w.elements, &ib.elements),
                };
                write_matrix4_le(out, slot * 64, &skin);
            }
            Some(palette_count)
        },
    )
    .unwrap_or(0)
}

// Section 16: Meshlet cluster / LOD hierarchy builder and cut selector (meshlet.rt).
struct MeshletSlot {
    hier: MeshletHierarchy,
    headers_flat: Vec<u32>,
    cut_out: Vec<u32>,
}

impl MeshletSlot {
    fn from_hierarchy(hier: MeshletHierarchy) -> Self {
        let mut headers_flat = Vec::with_capacity(hier.meshlets.len() * 15);
        for m in &hier.meshlets {
            headers_flat.push(m.vertex_offset);
            headers_flat.push(m.vertex_count);
            headers_flat.push(m.triangle_offset);
            headers_flat.push(m.triangle_count);
            headers_flat.push(m.bound_center[0].to_bits());
            headers_flat.push(m.bound_center[1].to_bits());
            headers_flat.push(m.bound_center[2].to_bits());
            headers_flat.push(m.bound_radius.to_bits());
            headers_flat.push(m.cone_axis[0].to_bits());
            headers_flat.push(m.cone_axis[1].to_bits());
            headers_flat.push(m.cone_axis[2].to_bits());
            headers_flat.push(m.cone_cutoff.to_bits());
            headers_flat.push(m.lod_level);
            headers_flat.push(m.parent_error.to_bits());
            headers_flat.push(m.cluster_error.to_bits());
        }
        Self { hier, headers_flat, cut_out: Vec::new() }
    }
}

#[no_mangle]
pub extern "C" fn rattle_meshlet_build(
    pos_ptr: u32,
    pos_floats: u32,
    idx_ptr: u32,
    idx_count: u32,
    max_verts: u32,
    max_tris: u32,
) -> i32 {
    const MAX_VERTS: u32 = 4_194_304;
    const MAX_INDICES: u32 = 16_777_216;
    if pos_floats == 0 || pos_floats % 3 != 0 || pos_floats / 3 > MAX_VERTS {
        return -1;
    }
    if (idx_ptr == 0 && idx_count != 0) || (idx_ptr != 0 && (idx_count == 0 || idx_count > MAX_INDICES)) {
        return -1;
    }
    let Some(pos_bytes) = pos_floats.checked_mul(4) else {
        return -1;
    };
    let Some(idx_bytes) = idx_count.checked_mul(4) else {
        return -1;
    };
    let Some(slot) = fleet::with_read_ranges(
        [(pos_ptr, pos_bytes, false), (idx_ptr, idx_bytes, true)],
        |ins| {
            let p_buf = ins[0]?;
            let mut positions = Vec::with_capacity(pos_floats as usize);
            for i in 0..pos_floats as usize {
                positions.push(read_f32_le(p_buf, i * 4));
            }
            let vert_count = (pos_floats / 3) as usize;
            let indices: Vec<u32> = match ins[1] {
                Some(i_buf) => {
                    let mut out = Vec::with_capacity(idx_count as usize);
                    for i in 0..idx_count as usize {
                        out.push(read_u32_le(i_buf, i * 4));
                    }
                    out
                }
                None => (0..vert_count as u32).collect(),
            };
            let hier = build_meshlets(&positions, &indices, max_verts as usize, max_tris as usize);
            Some(MeshletSlot::from_hierarchy(hier))
        },
    ) else {
        return -1;
    };
    let count = slot.hier.meshlets.len() as i32;
    ENGINE.with_borrow_mut(|s| s.meshlets = Some(slot));
    count
}

#[no_mangle]
pub extern "C" fn rattle_meshlet_count() -> u32 {
    ENGINE.with_borrow(|s| s.meshlets.as_ref().map_or(0, |m| m.hier.meshlets.len() as u32))
}

#[no_mangle]
pub extern "C" fn rattle_meshlet_lod_count() -> u32 {
    ENGINE.with_borrow(|s| s.meshlets.as_ref().map_or(0, |m| m.hier.lod_count))
}

#[no_mangle]
pub extern "C" fn rattle_meshlet_headers_ptr() -> u32 {
    ENGINE.with_borrow(|s| {
        s.meshlets
            .as_ref()
            .filter(|m| !m.headers_flat.is_empty())
            .map_or(0, |m| m.headers_flat.as_ptr() as u32)
    })
}

#[no_mangle]
pub extern "C" fn rattle_meshlet_headers_len() -> u32 {
    ENGINE.with_borrow(|s| s.meshlets.as_ref().map_or(0, |m| m.headers_flat.len() as u32))
}

#[no_mangle]
pub extern "C" fn rattle_meshlet_vertices_ptr() -> u32 {
    ENGINE.with_borrow(|s| {
        s.meshlets
            .as_ref()
            .filter(|m| !m.hier.meshlet_vertices.is_empty())
            .map_or(0, |m| m.hier.meshlet_vertices.as_ptr() as u32)
    })
}

#[no_mangle]
pub extern "C" fn rattle_meshlet_vertices_len() -> u32 {
    ENGINE.with_borrow(|s| {
        s.meshlets
            .as_ref()
            .map_or(0, |m| m.hier.meshlet_vertices.len() as u32)
    })
}

#[no_mangle]
pub extern "C" fn rattle_meshlet_triangles_ptr() -> u32 {
    ENGINE.with_borrow(|s| {
        s.meshlets
            .as_ref()
            .filter(|m| !m.hier.meshlet_triangles.is_empty())
            .map_or(0, |m| m.hier.meshlet_triangles.as_ptr() as u32)
    })
}

#[no_mangle]
pub extern "C" fn rattle_meshlet_triangles_len() -> u32 {
    ENGINE.with_borrow(|s| {
        s.meshlets
            .as_ref()
            .map_or(0, |m| m.hier.meshlet_triangles.len() as u32)
    })
}

#[no_mangle]
pub extern "C" fn rattle_meshlet_select_cut(
    cx: f32, cy: f32, cz: f32,
    proj_scale: f32,
    error_px: f32,
    backface_cull: u32,
) -> i32 {
    if ![cx, cy, cz, proj_scale, error_px].iter().all(|v| v.is_finite()) || proj_scale <= 0.0 || error_px < 0.0 {
        return -1;
    }
    ENGINE.with_borrow_mut(|s| {
        let Some(slot) = s.meshlets.as_mut() else {
            return -1;
        };
        slot.cut_out = select_meshlet_cut(
            &slot.hier,
            [cx, cy, cz],
            proj_scale,
            error_px,
            backface_cull != 0,
        );
        slot.cut_out.len() as i32
    })
}

#[no_mangle]
pub extern "C" fn rattle_meshlet_cut_ptr() -> u32 {
    ENGINE.with_borrow(|s| {
        s.meshlets
            .as_ref()
            .filter(|m| !m.cut_out.is_empty())
            .map_or(0, |m| m.cut_out.as_ptr() as u32)
    })
}

#[no_mangle]
pub extern "C" fn rattle_meshlet_cut_len() -> u32 {
    ENGINE.with_borrow(|s| s.meshlets.as_ref().map_or(0, |m| m.cut_out.len() as u32))
}

#[no_mangle]
pub extern "C" fn rattle_meshlet_clear() -> u32 {
    ENGINE.with_borrow_mut(|s| s.meshlets = None);
    1
}

// Section 17: XPBD tetrahedral soft-body solver (softbody.rt).
struct ManagedSoftBody {
    sim: SoftBodySim,
    positions_flat: Vec<f32>,
    velocities_flat: Vec<f32>,
    torn_edges: Vec<u8>,
    torn_tets: Vec<u8>,
}

impl ManagedSoftBody {
    fn from_sim(sim: SoftBodySim) -> Self {
        let v = sim.positions.len();
        let e = sim.edges.len();
        let t = sim.tets.len();
        let mut out = Self {
            sim,
            positions_flat: Vec::with_capacity(v * 3),
            velocities_flat: Vec::with_capacity(v * 3),
            torn_edges: Vec::with_capacity(e),
            torn_tets: Vec::with_capacity(t),
        };
        out.refresh();
        out
    }

    fn refresh(&mut self) {
        self.positions_flat.clear();
        for p in &self.sim.positions {
            self.positions_flat.extend_from_slice(&[p.x, p.y, p.z]);
        }
        self.velocities_flat.clear();
        for v in &self.sim.velocities {
            self.velocities_flat.extend_from_slice(&[v.x, v.y, v.z]);
        }
        self.torn_edges.clear();
        for e in &self.sim.edges {
            self.torn_edges.push(u8::from(e.torn));
        }
        self.torn_tets.clear();
        for t in &self.sim.tets {
            self.torn_tets.push(u8::from(t.torn));
        }
    }
}

fn sb_slot_mut<T>(id: u32, f: impl FnOnce(&mut ManagedSoftBody) -> T) -> Option<T> {
    if id == 0 {
        return None;
    }
    ENGINE.with_borrow_mut(|s| Some(f(s.softbodies.get_mut((id - 1) as usize)?.as_mut()?)))
}

fn sb_slot<T>(id: u32, f: impl FnOnce(&ManagedSoftBody) -> T) -> Option<T> {
    if id == 0 {
        return None;
    }
    ENGINE.with_borrow(|s| Some(f(s.softbodies.get((id - 1) as usize)?.as_ref()?)))
}

#[no_mangle]
pub extern "C" fn rattle_softbody_create_box(
    nx: u32, ny: u32, nz: u32,
    spacing: f32,
    ox: f32, oy: f32, oz: f32,
    edge_comp: f32,
    vol_comp: f32,
    max_stretch: f32,
) -> u32 {
    if nx > 64 || ny > 64 || nz > 64 {
        return 0;
    }
    let verts = (nx as u64 + 1) * (ny as u64 + 1) * (nz as u64 + 1);
    if verts > 262_144 {
        return 0;
    }
    if ![spacing, ox, oy, oz, edge_comp, vol_comp, max_stretch]
        .iter()
        .all(|v| v.is_finite())
        || spacing <= 0.0
        || edge_comp < 0.0
        || vol_comp < 0.0
        || max_stretch <= 0.0
    {
        return 0;
    }
    let mut sim = build_tet_box(nx as usize, ny as usize, nz as usize, spacing);
    if ox != 0.0 || oy != 0.0 || oz != 0.0 {
        let offset = Vector3::new(ox, oy, oz);
        for p in &mut sim.positions {
            *p = *p + offset;
        }
    }
    for e in &mut sim.edges {
        e.compliance = edge_comp;
        e.max_stretch = max_stretch;
    }
    for t in &mut sim.tets {
        t.compliance = vol_comp;
    }
    let managed = ManagedSoftBody::from_sim(sim);
    ENGINE.with_borrow_mut(|s| {
        if let Some((i, slot)) = s.softbodies.iter_mut().enumerate().find(|(_, x)| x.is_none()) {
            *slot = Some(managed);
            (i + 1) as u32
        } else {
            s.softbodies.push(Some(managed));
            s.softbodies.len() as u32
        }
    })
}

#[no_mangle]
pub extern "C" fn rattle_softbody_destroy(id: u32) -> u32 {
    if id == 0 {
        return 0;
    }
    ENGINE.with_borrow_mut(|s| {
        let Some(slot) = s.softbodies.get_mut((id - 1) as usize) else {
            return 0;
        };
        if slot.take().is_some() { 1 } else { 0 }
    })
}

#[no_mangle]
pub extern "C" fn rattle_softbody_set_params(
    id: u32,
    gx: f32, gy: f32, gz: f32,
    floor_y: f32,
    restitution: f32,
    damping: f32,
    substeps: u32,
    iterations: u32,
) -> u32 {
    if ![gx, gy, gz, floor_y, restitution, damping].iter().all(|v| v.is_finite())
        || restitution < 0.0
        || damping < 0.0
        || substeps == 0
        || substeps > 256
        || iterations == 0
        || iterations > 256
    {
        return 0;
    }
    sb_slot_mut(id, |m| {
        m.sim.gravity = Vector3::new(gx, gy, gz);
        m.sim.floor_y = floor_y;
        m.sim.restitution = restitution;
        m.sim.damping = damping;
        m.sim.substeps = substeps as usize;
        m.sim.iterations = iterations as usize;
        1
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_softbody_set_state(
    id: u32,
    pos_ptr: u32,
    vel_ptr: u32,
    inv_mass_ptr: u32,
    vert_count: u32,
) -> u32 {
    let Some(expected) = sb_slot(id, |m| m.sim.positions.len()) else {
        return 0;
    };
    if vert_count as usize != expected {
        return 0;
    }
    if pos_ptr == 0 && vel_ptr == 0 && inv_mass_ptr == 0 {
        return 1;
    }
    let Some(vec_bytes) = vert_count.checked_mul(12) else {
        return 0;
    };
    let Some(mass_bytes) = vert_count.checked_mul(4) else {
        return 0;
    };
    let Some((pos_opt, vel_opt, mass_opt)) = fleet::with_read_ranges(
        [
            (pos_ptr, vec_bytes, true),
            (vel_ptr, vec_bytes, true),
            (inv_mass_ptr, mass_bytes, true),
        ],
        |ins| {
            let n = vert_count as usize;
            let pos = match ins[0] {
                Some(buf) => {
                    let mut out = Vec::with_capacity(n);
                    for i in 0..n {
                        let x = read_f32_le(buf, i * 12);
                        let y = read_f32_le(buf, i * 12 + 4);
                        let z = read_f32_le(buf, i * 12 + 8);
                        if ![x, y, z].iter().all(|v| v.is_finite()) {
                            return None;
                        }
                        out.push(Vector3::new(x, y, z));
                    }
                    Some(out)
                }
                None => None,
            };
            let vel = match ins[1] {
                Some(buf) => {
                    let mut out = Vec::with_capacity(n);
                    for i in 0..n {
                        let x = read_f32_le(buf, i * 12);
                        let y = read_f32_le(buf, i * 12 + 4);
                        let z = read_f32_le(buf, i * 12 + 8);
                        if ![x, y, z].iter().all(|v| v.is_finite()) {
                            return None;
                        }
                        out.push(Vector3::new(x, y, z));
                    }
                    Some(out)
                }
                None => None,
            };
            let mass = match ins[2] {
                Some(buf) => {
                    let mut out = Vec::with_capacity(n);
                    for i in 0..n {
                        let w = read_f32_le(buf, i * 4);
                        if !w.is_finite() || w < 0.0 {
                            return None;
                        }
                        out.push(w);
                    }
                    Some(out)
                }
                None => None,
            };
            Some((pos, vel, mass))
        },
    ) else {
        return 0;
    };
    sb_slot_mut(id, |m| {
        if let Some(p) = pos_opt {
            m.sim.positions = p;
        }
        if let Some(v) = vel_opt {
            m.sim.velocities = v;
        }
        if let Some(w) = mass_opt {
            m.sim.inv_mass = w;
        }
        m.refresh();
        1
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_softbody_set_spheres(id: u32, ptr: u32, count: u32) -> u32 {
    if count == 0 {
        return sb_slot_mut(id, |m| {
            m.sim.spheres.clear();
            1
        })
        .unwrap_or(0);
    }
    let Some(bytes) = count.checked_mul(16) else {
        return 0;
    };
    let Some(spheres) = fleet::parse_buffer(ptr, bytes, |buf| {
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            let b = i * 16;
            let cx = read_f32_le(buf, b);
            let cy = read_f32_le(buf, b + 4);
            let cz = read_f32_le(buf, b + 8);
            let r = read_f32_le(buf, b + 12);
            if ![cx, cy, cz, r].iter().all(|v| v.is_finite()) || r < 0.0 {
                return None;
            }
            out.push((Vector3::new(cx, cy, cz), r));
        }
        Some(out)
    }) else {
        return 0;
    };
    sb_slot_mut(id, |m| {
        m.sim.spheres = spheres;
        1
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_softbody_regrow(id: u32) -> u32 {
    sb_slot_mut(id, |m| {
        m.sim.regrow_torn_constraints();
        m.refresh();
        1
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_softbody_step(id: u32, dt: f32) -> u32 {
    if !dt.is_finite() || dt < 0.0 {
        return 0;
    }
    sb_slot_mut(id, |m| {
        if dt > 0.0 {
            m.sim.step(dt);
        }
        m.refresh();
        1
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_softbody_volume(id: u32) -> f32 {
    sb_slot(id, |m| m.sim.volume()).unwrap_or(0.0)
}

#[no_mangle]
pub extern "C" fn rattle_softbody_positions_ptr(id: u32) -> u32 {
    sb_slot(id, |m| {
        if m.positions_flat.is_empty() { 0 } else { m.positions_flat.as_ptr() as u32 }
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_softbody_positions_len(id: u32) -> u32 {
    sb_slot(id, |m| m.positions_flat.len() as u32).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_softbody_velocities_ptr(id: u32) -> u32 {
    sb_slot(id, |m| {
        if m.velocities_flat.is_empty() { 0 } else { m.velocities_flat.as_ptr() as u32 }
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_softbody_velocities_len(id: u32) -> u32 {
    sb_slot(id, |m| m.velocities_flat.len() as u32).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_softbody_torn_edges_ptr(id: u32) -> u32 {
    sb_slot(id, |m| {
        if m.torn_edges.is_empty() { 0 } else { m.torn_edges.as_ptr() as u32 }
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_softbody_torn_edges_len(id: u32) -> u32 {
    sb_slot(id, |m| m.torn_edges.len() as u32).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_softbody_torn_tets_ptr(id: u32) -> u32 {
    sb_slot(id, |m| {
        if m.torn_tets.is_empty() { 0 } else { m.torn_tets.as_ptr() as u32 }
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_softbody_torn_tets_len(id: u32) -> u32 {
    sb_slot(id, |m| m.torn_tets.len() as u32).unwrap_or(0)
}

// Section 18: NavMesh builder, A* + funnel pathfinding, and crowd avoidance (navmesh.rt).
struct ManagedNavMesh {
    nav: NavMesh,
    poly_verts: Vec<u32>,
    poly_neighbors: Vec<i32>,
    poly_normals: Vec<Vector3>,
    path_out: Vec<f32>,
}

fn nav_point(positions: &[f32], id: u32) -> Vector3 {
    let i = id as usize * 3;
    Vector3::new(positions[i], positions[i + 1], positions[i + 2])
}

fn nav_side_xz(a: Vector3, b: Vector3, c: Vector3) -> f32 {
    (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x)
}

fn nav_project_tri(p: Vector3, a: Vector3, b: Vector3, c: Vector3, n: Vector3) -> (f32, Vector3) {
    let h = (p.x - a.x) * n.x + (p.y - a.y) * n.y + (p.z - a.z) * n.z;
    let q = Vector3::new(p.x - n.x * h, p.y - n.y * h, p.z - n.z * h);
    if nav_side_xz(a, b, q) <= 0.0 && nav_side_xz(b, c, q) <= 0.0 && nav_side_xz(c, a, q) <= 0.0 {
        return (h * h, q);
    }
    let verts = [a, b, c];
    let mut best_d = f32::INFINITY;
    let mut best_p = q;
    for j in 0..3 {
        let u = verts[j];
        let v = verts[(j + 1) % 3];
        let dx = v.x - u.x;
        let dy = v.y - u.y;
        let dz = v.z - u.z;
        let denom = dx * dx + dy * dy + dz * dz;
        let t = if denom > 0.0 {
            (((p.x - u.x) * dx + (p.y - u.y) * dy + (p.z - u.z) * dz) / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let cx = u.x + dx * t;
        let cy = u.y + dy * t;
        let cz = u.z + dz * t;
        let d = (p.x - cx) * (p.x - cx) + (p.y - cy) * (p.y - cy) + (p.z - cz) * (p.z - cz);
        if d < best_d {
            best_d = d;
            best_p = Vector3::new(cx, cy, cz);
        }
    }
    (best_d, best_p)
}

impl ManagedNavMesh {
    fn from_nav(nav: NavMesh) -> Self {
        let n = nav.polys.len();
        let mut poly_verts = Vec::with_capacity(n * 3);
        let mut poly_neighbors = Vec::with_capacity(n * 3);
        let mut poly_normals = Vec::with_capacity(n);
        for poly in &nav.polys {
            let v0 = poly.vertices[0];
            let v1 = poly.vertices[1];
            let v2 = poly.vertices[2];
            poly_verts.extend_from_slice(&[v0, v1, v2]);
            poly_neighbors.extend_from_slice(&[
                poly.neighbors[0],
                poly.neighbors[1],
                poly.neighbors[2],
            ]);
            let a = nav_point(&nav.positions, v0);
            let b = nav_point(&nav.positions, v1);
            let c = nav_point(&nav.positions, v2);
            poly_normals.push((b - a).cross(c - a).normalize());
        }
        Self {
            nav,
            poly_verts,
            poly_neighbors,
            poly_normals,
            path_out: Vec::new(),
        }
    }

    fn project_point(&self, p: Vector3) -> Option<Vector3> {
        let mut best_d = f32::INFINITY;
        let mut best_p = p;
        for (i, poly) in self.nav.polys.iter().enumerate() {
            let a = nav_point(&self.nav.positions, poly.vertices[0]);
            let b = nav_point(&self.nav.positions, poly.vertices[1]);
            let c = nav_point(&self.nav.positions, poly.vertices[2]);
            let (d, q) = nav_project_tri(p, a, b, c, self.poly_normals[i]);
            if d < best_d {
                best_d = d;
                best_p = q;
                if best_d == 0.0 {
                    break;
                }
            }
        }
        if best_d.is_finite() { Some(best_p) } else { None }
    }
}

fn nav_slot_mut<T>(id: u32, f: impl FnOnce(&mut ManagedNavMesh) -> T) -> Option<T> {
    if id == 0 {
        return None;
    }
    ENGINE.with_borrow_mut(|s| Some(f(s.navmeshes.get_mut((id - 1) as usize)?.as_mut()?)))
}

fn nav_slot<T>(id: u32, f: impl FnOnce(&ManagedNavMesh) -> T) -> Option<T> {
    if id == 0 {
        return None;
    }
    ENGINE.with_borrow(|s| Some(f(s.navmeshes.get((id - 1) as usize)?.as_ref()?)))
}

#[no_mangle]
pub extern "C" fn rattle_nav_build(
    pos_ptr: u32,
    pos_floats: u32,
    idx_ptr: u32,
    idx_count: u32,
    max_slope_cos: f32,
) -> u32 {
    const MAX_VERTS: u32 = 4_194_304;
    const MAX_INDICES: u32 = 16_777_216;
    if pos_floats == 0
        || pos_floats % 3 != 0
        || pos_floats / 3 > MAX_VERTS
        || !max_slope_cos.is_finite()
        || !(0.0..=1.0).contains(&max_slope_cos)
    {
        return 0;
    }
    if (idx_ptr == 0 && idx_count != 0) || (idx_ptr != 0 && (idx_count == 0 || idx_count > MAX_INDICES)) {
        return 0;
    }
    let Some(pos_bytes) = pos_floats.checked_mul(4) else {
        return 0;
    };
    let Some(idx_bytes) = idx_count.checked_mul(4) else {
        return 0;
    };
    let Some(managed) = fleet::with_read_ranges(
        [(pos_ptr, pos_bytes, false), (idx_ptr, idx_bytes, true)],
        |ins| {
            let p_buf = ins[0]?;
            let mut positions = Vec::with_capacity(pos_floats as usize);
            for i in 0..pos_floats as usize {
                let v = read_f32_le(p_buf, i * 4);
                if !v.is_finite() {
                    return None;
                }
                positions.push(v);
            }
            let vert_count = (pos_floats / 3) as usize;
            let indices: Vec<u32> = match ins[1] {
                Some(i_buf) => {
                    let mut out = Vec::with_capacity(idx_count as usize);
                    for i in 0..idx_count as usize {
                        let idx = read_u32_le(i_buf, i * 4);
                        if idx as usize >= vert_count {
                            return None;
                        }
                        out.push(idx);
                    }
                    out
                }
                None => (0..vert_count as u32).collect(),
            };
            let nav = build_navmesh_from_triangles(&positions, &indices, max_slope_cos);
            Some(ManagedNavMesh::from_nav(nav))
        },
    ) else {
        return 0;
    };
    ENGINE.with_borrow_mut(|s| {
        if let Some((i, slot)) = s.navmeshes.iter_mut().enumerate().find(|(_, x)| x.is_none()) {
            *slot = Some(managed);
            (i + 1) as u32
        } else {
            s.navmeshes.push(Some(managed));
            s.navmeshes.len() as u32
        }
    })
}

#[no_mangle]
pub extern "C" fn rattle_nav_destroy(id: u32) -> u32 {
    if id == 0 {
        return 0;
    }
    ENGINE.with_borrow_mut(|s| {
        let Some(slot) = s.navmeshes.get_mut((id - 1) as usize) else {
            return 0;
        };
        if slot.take().is_some() { 1 } else { 0 }
    })
}

#[no_mangle]
pub extern "C" fn rattle_nav_poly_count(id: u32) -> u32 {
    nav_slot(id, |m| m.nav.polys.len() as u32).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_nav_poly_verts_ptr(id: u32) -> u32 {
    nav_slot(id, |m| {
        if m.poly_verts.is_empty() { 0 } else { m.poly_verts.as_ptr() as u32 }
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_nav_poly_neighbors_ptr(id: u32) -> u32 {
    nav_slot(id, |m| {
        if m.poly_neighbors.is_empty() { 0 } else { m.poly_neighbors.as_ptr() as u32 }
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_nav_find_nearest(id: u32, x: f32, y: f32, z: f32) -> i32 {
    if ![x, y, z].iter().all(|v| v.is_finite()) {
        return -1;
    }
    nav_slot(id, |m| match find_nearest_poly(&m.nav, [x, y, z]) {
        Some(idx) => idx as i32,
        None => -1,
    })
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn rattle_nav_find_path(
    id: u32,
    sx: f32, sy: f32, sz: f32,
    gx: f32, gy: f32, gz: f32,
) -> i32 {
    if ![sx, sy, sz, gx, gy, gz].iter().all(|v| v.is_finite()) {
        return -1;
    }
    nav_slot_mut(id, |m| {
        let waypoints = find_nav_path(&m.nav, [sx, sy, sz], [gx, gy, gz]);
        m.path_out.clear();
        m.path_out.reserve(waypoints.len() * 3);
        for w in &waypoints {
            m.path_out.extend_from_slice(w);
        }
        waypoints.len() as i32
    })
    .unwrap_or(-1)
}

#[no_mangle]
pub extern "C" fn rattle_nav_path_ptr(id: u32) -> u32 {
    nav_slot(id, |m| {
        if m.path_out.is_empty() { 0 } else { m.path_out.as_ptr() as u32 }
    })
    .unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_nav_path_len(id: u32) -> u32 {
    nav_slot(id, |m| m.path_out.len() as u32).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn rattle_nav_step_crowd(
    nav_id: u32,
    agents_ptr: u32,
    count: u32,
    dt: f32,
) -> i32 {
    if !dt.is_finite() || dt < 0.0 {
        return -1;
    }
    if nav_id != 0 && nav_slot(nav_id, |_| ()).is_none() {
        return -1;
    }
    if count == 0 || dt == 0.0 {
        return 0;
    }
    let Some(byte_len) = count.checked_mul(44) else {
        return -1;
    };
    fleet::with_mut_range(agents_ptr, byte_len, |bytes| {
        let n = count as usize;
        let mut agents = Vec::with_capacity(n);
        let mut orig_pos = if nav_id != 0 { Vec::with_capacity(n) } else { Vec::new() };
        for i in 0..n {
            let b = i * 44;
            let px = read_f32_le(bytes, b);
            let py = read_f32_le(bytes, b + 4);
            let pz = read_f32_le(bytes, b + 8);
            let vx = read_f32_le(bytes, b + 12);
            let vy = read_f32_le(bytes, b + 16);
            let vz = read_f32_le(bytes, b + 20);
            let dvx = read_f32_le(bytes, b + 24);
            let dvy = read_f32_le(bytes, b + 28);
            let dvz = read_f32_le(bytes, b + 32);
            let radius = read_f32_le(bytes, b + 36);
            let max_speed = read_f32_le(bytes, b + 40);
            if ![px, py, pz, vx, vy, vz, dvx, dvy, dvz, radius, max_speed]
                .iter()
                .all(|v| v.is_finite())
                || radius < 0.0
                || max_speed < 0.0
            {
                return None;
            }
            if nav_id != 0 {
                orig_pos.push([px, py, pz]);
            }
            agents.push(CrowdAgent {
                pos: [px, py, pz],
                vel: [vx, vy, vz],
                desired_vel: [dvx, dvy, dvz],
                radius,
                max_speed,
            });
        }
        step_crowd_agents(&mut agents, dt);
        if nav_id != 0 {
            nav_slot(nav_id, |m| {
                if m.nav.polys.is_empty() {
                    for (a, p0) in agents.iter_mut().zip(orig_pos.iter()) {
                        a.pos = *p0;
                    }
                } else {
                    for (a, p0) in agents.iter_mut().zip(orig_pos.iter()) {
                        let speed_sq = a.vel[0] * a.vel[0] + a.vel[1] * a.vel[1] + a.vel[2] * a.vel[2];
                        if speed_sq == 0.0 {
                            a.pos = *p0;
                            continue;
                        }
                        if let Some(proj) = m.project_point(Vector3::new(a.pos[0], a.pos[1], a.pos[2])) {
                            a.pos = proj.to_array();
                        } else {
                            a.pos = *p0;
                        }
                    }
                }
            })?;
        }
        for (i, a) in agents.iter().enumerate() {
            let b = i * 44;
            write_f32_le(bytes, b, a.pos[0]);
            write_f32_le(bytes, b + 4, a.pos[1]);
            write_f32_le(bytes, b + 8, a.pos[2]);
            write_f32_le(bytes, b + 12, a.vel[0]);
            write_f32_le(bytes, b + 16, a.vel[1]);
            write_f32_le(bytes, b + 20, a.vel[2]);
        }
        Some(count as i32)
    })
    .unwrap_or(-1)
}
