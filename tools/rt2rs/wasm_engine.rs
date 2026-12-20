//! Single-instance bridge for ../../src/ENGINE_WASM_ABI.md. All getters borrow
//! engine storage. Copy/upload before replacing a slot; refresh JS views after growth.

#[path = "wasm_fleet.rs"]
mod fleet;

use std::cell::RefCell;
use std::mem::size_of_val;
use threers_core::{
    decode_bc1_rgba, decode_bc3_rgba, decode_bc4_r8, decode_bc5_rg8, encode_png_rgba, parse_alo,
    parse_glb, parse_glb_full, parse_obj, parse_ply, parse_rgbe_hdr, parse_stl, AloModel,
    AloSubmesh, RgbeImage,
    BasicMaterial, BoxGeometry, BufferAttribute, BufferGeometry, CapsuleGeometry, CircleGeometry,
    ConeGeometry, CubeTexture, CylinderGeometry, DataTexture, GltfAsset, GltfFullAsset,
    IcosahedronGeometry, Material, PMREMGenerator, PhysicalMaterial, PlaneGeometry, PmremEnvMap,
    RingGeometry, Skeleton, SkinnedMesh, SphereGeometry, Texture2D, TorusGeometry,
    TorusKnotGeometry,
};
use threers_math::{
    eval_easing, oklab_lerp_color, scalar::TAU, smoothstep, Color, Easing, Matrix4,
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

#[no_mangle]
pub extern "C" fn test_crates_a() -> u32 {
    threers_core::run_crates_a_tests() as u32
}

#[no_mangle]
pub extern "C" fn test_crates_b() -> u32 {
    threers_core::run_crates_b_tests() as u32
}
