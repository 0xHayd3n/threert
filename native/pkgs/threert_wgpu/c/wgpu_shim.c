#include "wgpu_shim.h"

#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#endif

#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>

#define SHADOW_MAP_SIZE 2048u
#define BLOOM_MIPS 4u

static uint64_t now_us(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = {0};
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    LARGE_INTEGER ctr;
    QueryPerformanceCounter(&ctr);
    return (uint64_t)((ctr.QuadPart * 1000000LL) / freq.QuadPart);
#else
    return 0u;
#endif
}

static WGPUStringView make_sv(const char *s) {
    WGPUStringView v = WGPU_STRING_VIEW_INIT;
    v.data = s;
    v.length = s ? strlen(s) : 0u;
    return v;
}

typedef struct CullUniforms {
    float planes[24];
    uint32_t mesh_offsets[TR_WGPU_MAX_MESHES];
    float mesh_radii[TR_WGPU_MAX_MESHES];
} CullUniforms;

_Static_assert(sizeof(CullUniforms) == 16480u, "CullUniforms must be 16480 bytes");

typedef struct DrawIndexedIndirectArgs {
    uint32_t index_count;
    uint32_t instance_count;
    uint32_t first_index;
    int32_t base_vertex;
    uint32_t first_instance;
} DrawIndexedIndirectArgs;

_Static_assert(sizeof(DrawIndexedIndirectArgs) == 20u, "DrawIndexedIndirectArgs must be 20 bytes");

typedef struct BloomStepParams {
    float inv_src_w;
    float inv_src_h;
    float threshold;
    float knee;
    uint32_t dst_w;
    uint32_t dst_h;
    uint32_t mode; // 0 = karis threshold down, 1 = box down, 2 = tent up
    uint32_t pad;
} BloomStepParams;

_Static_assert(sizeof(BloomStepParams) == 32u, "BloomStepParams must be 32 bytes");

typedef struct ShadowPassParams {
    float light_vp[16];
    float time_sec[4];
} ShadowPassParams;

_Static_assert(sizeof(ShadowPassParams) == 80u, "ShadowPassParams must be 80 bytes");

typedef struct PmremParams {
    float sun_dir_intensity[4];
    float fog_color_mode[4];   // xyz = fog_color, w = sky_mode (0=land, 1=space, 2=studio, 3=atmo_land, 4=low_orbit)
    float mip_params[4];       // x = dim, y = roughness (0..1), z = mip_idx, w = 0
    float atmo_rayleigh[4];    // xyz = Rayleigh beta_R, w = altitude_km
    float atmo_mie_clouds[4];  // x = mie_density, y = mie_g, z = cloud_coverage, w = cloud_speed
    float atmo_ground_tint[4]; // xyz = ground bounce albedo, w = cloud_altitude
} PmremParams;

_Static_assert(sizeof(PmremParams) == 96u, "PmremParams must be 96 bytes");

typedef struct DrawMetaSlot {
    uint32_t mesh_offset;
    uint32_t mesh_id;
    uint32_t skin_base; // skin_slot * TR_WGPU_MAX_BONES (for GPU-skinned meshes)
    uint32_t pbr_flags;
    uint32_t pbr_albedo_slot;
    uint32_t pbr_normal_slot;
    uint32_t pbr_orm_slot;
    uint32_t pbr_wear_slot;
    float uv_scale;
    float metallic_override;
    float roughness_override;
    float pad_m0;
    float base_color[4];
    float emissive_rgb[4];
    uint8_t align_pad[176]; // 80 + 176 = 256-byte dynamic uniform buffer stride
} DrawMetaSlot;

_Static_assert(sizeof(DrawMetaSlot) == 256u, "DrawMetaSlot must be 256 bytes");

typedef struct MeshSlot {
    WGPUBuffer vbuf;
    WGPUBuffer ibuf;
    uint32_t vertex_count;
    uint32_t index_count;
    float bound_radius;
    uint32_t skin_slot;
    uint32_t mesh_kind; // 0 = rigid 32B, 1 = skinned 64B, 2 = extended PBR 48B
    bool is_skinned;
    TrWgpuMeshMaterial mat;
} MeshSlot;

typedef struct AdapterWait {
    atomic_bool done;
    WGPUAdapter adapter;
} AdapterWait;

static void on_adapter(
    WGPURequestAdapterStatus status,
    WGPUAdapter adapter,
    WGPUStringView msg,
    void *u1,
    void *u2
) {
    (void)u2;
    AdapterWait *w = (AdapterWait *)u1;
    if (!w) { if (adapter) wgpuAdapterRelease(adapter); return; }
    if (status == WGPURequestAdapterStatus_Success) {
        w->adapter = adapter;
    } else {
        if (adapter) wgpuAdapterRelease(adapter);
        fprintf(stderr, "threert_wgpu: adapter request failed (%d): %.*s\n",
                (int)status, (int)msg.length, msg.data ? msg.data : "");
    }
    atomic_store_explicit(&w->done, true, memory_order_release);
}

typedef struct DeviceWait {
    atomic_bool done;
    WGPUDevice device;
} DeviceWait;

static void on_device(
    WGPURequestDeviceStatus status,
    WGPUDevice device,
    WGPUStringView msg,
    void *u1,
    void *u2
) {
    (void)u2;
    DeviceWait *w = (DeviceWait *)u1;
    if (!w) { if (device) wgpuDeviceRelease(device); return; }
    if (status == WGPURequestDeviceStatus_Success) {
        w->device = device;
    } else {
        if (device) wgpuDeviceRelease(device);
        fprintf(stderr, "threert_wgpu: device request failed (%d): %.*s\n",
                (int)status, (int)msg.length, msg.data ? msg.data : "");
    }
    atomic_store_explicit(&w->done, true, memory_order_release);
}

static void on_uncaptured_error(
    WGPUDevice const *device,
    WGPUErrorType type,
    WGPUStringView msg,
    void *u1,
    void *u2
) {
    (void)device; (void)u1; (void)u2;
    fprintf(stderr, "threert_wgpu error (%d): %.*s\n",
            (int)type, (int)msg.length, msg.data ? msg.data : "");
}

typedef struct MapWait {
    atomic_bool done;
    WGPUMapAsyncStatus status;
} MapWait;

static void on_buffer_map(WGPUMapAsyncStatus status, WGPUStringView msg, void *u1, void *u2) {
    (void)msg; (void)u2;
    MapWait *w = (MapWait *)u1;
    if (!w) return;
    w->status = status;
    atomic_store_explicit(&w->done, true, memory_order_release);
}

// ============================================================================
// WGSL Shader Modules (100% standard WebGPU WGSL executed natively on DX12)
// ============================================================================

// 1. GPU Compute Frustum Culling + Indirect Draw Compaction
static const char *k_wgsl_cull =
"struct SceneParams {\n"
"    view_proj: mat4x4<f32>,\n"
"    inv_view_proj: mat4x4<f32>,\n"
"    light_vp: mat4x4<f32>,\n"
"    cam_pos: vec4<f32>,\n"
"    sun_dir_intensity: vec4<f32>,\n"
"    fog_color_density: vec4<f32>,\n"
"    post_params: vec4<f32>,\n"
"    feature_flags: u32,\n"
"    light_count: u32,\n"
"    total_instances: u32,\n"
"    time_sec: f32,\n"
"    light_vp1: mat4x4<f32>,\n"
"    light_vp2: mat4x4<f32>,\n"
"    csm_splits: vec4<f32>,\n"
"    atmo_rayleigh: vec4<f32>,\n"
"    atmo_mie_clouds: vec4<f32>,\n"
"    atmo_ground_tint: vec4<f32>,\n"
"};\n"
"struct CullUniforms {\n"
"    planes: array<vec4<f32>, 6>,\n"
"    mesh_offsets: array<vec4<u32>, 512>,\n"
"    mesh_radii: array<vec4<f32>, 512>,\n"
"};\n"
"struct InstanceData {\n"
"    m0: vec4<f32>,\n"
"    m1: vec4<f32>,\n"
"    m2: vec4<f32>,\n"
"    m3: vec4<f32>,\n"
"    color_emissive: vec4<f32>,\n"
"    mat_meta: vec4<f32>,\n"
"};\n"
"struct IndirectArgs {\n"
"    index_count: u32,\n"
"    instance_count: atomic<u32>,\n"
"    first_index: u32,\n"
"    base_vertex: i32,\n"
"    first_instance: u32,\n"
"};\n"
"@group(0) @binding(0) var<uniform> scene: SceneParams;\n"
"@group(0) @binding(1) var<uniform> cull: CullUniforms;\n"
"@group(0) @binding(2) var<storage, read> instances: array<InstanceData>;\n"
"@group(0) @binding(3) var<storage, read_write> visible_indices: array<u32>;\n"
"@group(0) @binding(4) var<storage, read_write> indirect: array<IndirectArgs>;\n"
"\n"
"fn get_mesh_offset(mid: u32) -> u32 {\n"
"    let v = cull.mesh_offsets[mid >> 2u];\n"
"    let lane = mid & 3u;\n"
"    if (lane == 0u) { return v.x; }\n"
"    if (lane == 1u) { return v.y; }\n"
"    if (lane == 2u) { return v.z; }\n"
"    return v.w;\n"
"}\n"
"fn get_mesh_radius(mid: u32) -> f32 {\n"
"    let v = cull.mesh_radii[mid >> 2u];\n"
"    let lane = mid & 3u;\n"
"    if (lane == 0u) { return v.x; }\n"
"    if (lane == 1u) { return v.y; }\n"
"    if (lane == 2u) { return v.z; }\n"
"    return v.w;\n"
"}\n"
"\n"
"@compute @workgroup_size(64)\n"
"fn cs_cull_indirect(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
"    let idx = gid.x;\n"
"    if (idx >= scene.total_instances) { return; }\n"
"    let inst = instances[idx];\n"
"    let mid = min(u32(inst.mat_meta.z + 0.5), 2047u);\n"
"    let center = inst.m3.xyz;\n"
"    let sx = length(inst.m0.xyz);\n"
"    let sy = length(inst.m1.xyz);\n"
"    let sz = length(inst.m2.xyz);\n"
"    let local_r = max(get_mesh_radius(mid), 1.0);\n"
"    let radius = max(sx, max(sy, sz)) * local_r;\n"
"    var vis = true;\n"
"    for (var p = 0u; p < 6u; p = p + 1u) {\n"
"        let pl = cull.planes[p];\n"
"        if (dot(pl.xyz, center) + pl.w < -radius) {\n"
"            vis = false;\n"
"            break;\n"
"        }\n"
"    }\n"
"    if (vis) {\n"
"        let local_slot = atomicAdd(&indirect[mid].instance_count, 1u);\n"
"        let dst = get_mesh_offset(mid) + local_slot;\n"
"        visible_indices[dst] = idx;\n"
"    }\n"
"}\n";

// 2. Sky + HDR PBR Multi-Light + 4-Layer Splat Terrain + Reflective Water + Foliage + PMREM + 3-Cascade CSM
static const char *k_wgsl_scene =
"struct SceneParams {\n"
"    view_proj: mat4x4<f32>,\n"
"    inv_view_proj: mat4x4<f32>,\n"
"    light_vp: mat4x4<f32>,\n"
"    cam_pos: vec4<f32>,\n"
"    sun_dir_intensity: vec4<f32>,\n"
"    fog_color_density: vec4<f32>,\n"
"    post_params: vec4<f32>,\n"
"    feature_flags: u32,\n"
"    light_count: u32,\n"
"    total_instances: u32,\n"
"    time_sec: f32,\n"
"    light_vp1: mat4x4<f32>,\n"
"    light_vp2: mat4x4<f32>,\n"
"    csm_splits: vec4<f32>,\n"
"    atmo_rayleigh: vec4<f32>,\n"
"    atmo_mie_clouds: vec4<f32>,\n"
"    atmo_ground_tint: vec4<f32>,\n"
"};\n"
"struct InstanceData {\n"
"    m0: vec4<f32>,\n"
"    m1: vec4<f32>,\n"
"    m2: vec4<f32>,\n"
"    m3: vec4<f32>,\n"
"    color_emissive: vec4<f32>,\n"
"    mat_meta: vec4<f32>,\n"
"};\n"
"struct PointLight {\n"
"    pos_radius: vec4<f32>,\n"
"    color_intensity: vec4<f32>,\n"
"};\n"
"struct VertIn {\n"
"    @location(0) pos: vec3<f32>,\n"
"    @location(1) normal: vec3<f32>,\n"
"    @location(2) uv: vec2<f32>,\n"
"};\n"
"struct SkinnedVertIn {\n"
"    @location(0) pos: vec3<f32>,\n"
"    @location(1) normal: vec3<f32>,\n"
"    @location(2) uv: vec2<f32>,\n"
"    @location(3) joints: vec4<u32>,\n"
"    @location(4) weights: vec4<f32>,\n"
"};\n"
"struct PbrVertIn {\n"
"    @location(0) pos: vec3<f32>,\n"
"    @location(1) normal: vec3<f32>,\n"
"    @location(2) uv: vec2<f32>,\n"
"    @location(3) uv2: vec2<f32>,\n"
"    @location(4) color: u32,\n"
"    @location(5) pad: u32,\n"
"};\n"
"\n"
"struct DrawMeta {\n"
"    mesh_offset: u32,\n"
"    mesh_id: u32,\n"
"    skin_base: u32,\n"
"    pbr_flags: u32,\n"
"    pbr_albedo_slot: u32,\n"
"    pbr_normal_slot: u32,\n"
"    pbr_orm_slot: u32,\n"
"    pbr_wear_slot: u32,\n"
"    uv_scale: f32,\n"
"    metallic_override: f32,\n"
"    roughness_override: f32,\n"
"    pad_m0: f32,\n"
"    base_color: vec4<f32>,\n"
"    emissive_rgb: vec4<f32>,\n"
"};\n"
"\n"
"@group(0) @binding(0) var<uniform> scene: SceneParams;\n"
"@group(0) @binding(1) var<storage, read> instances: array<InstanceData>;\n"
"@group(0) @binding(2) var<storage, read> visible_indices: array<u32>;\n"
"@group(0) @binding(3) var<storage, read> lights: array<PointLight>;\n"
"@group(0) @binding(4) var shadow_map: texture_depth_2d_array;\n"
"@group(0) @binding(5) var shadow_sampler: sampler_comparison;\n"
"@group(0) @binding(6) var albedo_array: texture_2d_array<f32>;\n"
"@group(0) @binding(7) var albedo_sampler: sampler;\n"
"@group(0) @binding(8) var<storage, read> skin_mats: array<mat4x4<f32>>;\n"
"@group(0) @binding(9) var normal_array: texture_2d_array<f32>;\n"
"@group(0) @binding(10) var pbr_albedo_array: texture_2d_array<f32>;\n"
"@group(0) @binding(11) var pbr_normal_array: texture_2d_array<f32>;\n"
"@group(0) @binding(12) var pbr_aux_array: texture_2d_array<f32>;\n"
"@group(0) @binding(13) var pbr_sampler: sampler;\n"
"@group(0) @binding(14) var pbr_clamp_sampler: sampler;\n"
"@group(0) @binding(15) var env_pmrem: texture_cube<f32>;\n"
"@group(1) @binding(0) var<uniform> draw_meta: DrawMeta;\n"
"\n"
"// --- Shared Fast Procedural Noise, Bruneton Spherical Atmosphere & Volumetric Moving Clouds ---\n"
"fn hash21(p: vec2<f32>) -> f32 {\n"
"    let q = fract(p * vec2<f32>(123.34, 456.21));\n"
"    let r = q + dot(q, q + 45.32);\n"
"    return fract(r.x * r.y);\n"
"}\n"
"fn vnoise2(p: vec2<f32>) -> f32 {\n"
"    let i = floor(p);\n"
"    let f = fract(p);\n"
"    let u = f * f * (3.0 - 2.0 * f);\n"
"    let a = hash21(i);\n"
"    let b = hash21(i + vec2<f32>(1.0, 0.0));\n"
"    let c = hash21(i + vec2<f32>(0.0, 1.0));\n"
"    let d = hash21(i + vec2<f32>(1.0, 1.0));\n"
"    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);\n"
"}\n"
"fn fbm2_cloud(p_in: vec2<f32>) -> f32 {\n"
"    var v = 0.0;\n"
"    var a = 0.52;\n"
"    var p = p_in;\n"
"    for (var i = 0u; i < 4u; i = i + 1u) {\n"
"        v += a * vnoise2(p);\n"
"        p = vec2<f32>(p.x * 1.66 - p.y * 1.14 + 4.3, p.x * 1.14 + p.y * 1.66 + 2.1);\n"
"        a *= 0.49;\n"
"    }\n"
"    return v;\n"
"}\n"
"fn atmo_ray_sphere(ro: vec3<f32>, rd: vec3<f32>, rad: f32) -> vec2<f32> {\n"
"    let b = dot(ro, rd);\n"
"    let c = dot(ro, ro) - rad * rad;\n"
"    let d = b * b - c;\n"
"    if (d < 0.0) { return vec2<f32>(-1.0, -1.0); }\n"
"    let s = sqrt(d);\n"
"    return vec2<f32>(-b - s, -b + s);\n"
"}\n"
"fn eval_bruneton_sky(dir: vec3<f32>, sun: vec3<f32>, ray_km: vec3<f32>, alt_km: f32, mie_den: f32, mie_g: f32, gnd_alb: vec3<f32>, sun_pow: f32) -> vec3<f32> {\n"
"    let R_bot = 6360.0;\n"
"    let R_top = 6420.0;\n"
"    let beta_r = select(vec3<f32>(5.802, 13.558, 33.1), ray_km, dot(ray_km, vec3<f32>(1.0)) > 0.1) * 0.001;\n"
"    let ms = max(mie_den, 0.20) * 0.003996;\n"
"    let me = max(mie_den, 0.20) * 0.004440;\n"
"    let beta_o = vec3<f32>(0.650, 1.881, 0.085) * 0.001;\n"
"    let alt = clamp(alt_km, 0.02, 42.0);\n"
"    let ro = vec3<f32>(0.0, R_bot + alt, 0.0);\n"
"    let hit_top = atmo_ray_sphere(ro, dir, R_top);\n"
"    let hit_gnd = atmo_ray_sphere(ro, dir, R_bot);\n"
"    let t_max = select(hit_top.y, min(hit_top.y, hit_gnd.x), hit_gnd.x > 0.0);\n"
"    if (t_max <= 0.0) { return vec3<f32>(0.005, 0.008, 0.018); }\n"
"    var sum_r = vec3<f32>(0.0);\n"
"    var sum_m = vec3<f32>(0.0);\n"
"    var opt_r = 0.0;\n"
"    var opt_m = 0.0;\n"
"    var opt_o = 0.0;\n"
"    var t_prev = 0.0;\n"
"    for (var i = 1u; i <= 8u; i = i + 1u) {\n"
"        let f = f32(i) / 8.0;\n"
"        let t_cur = t_max * (0.28 * f + 0.72 * f * f);\n"
"        let ds = t_cur - t_prev;\n"
"        let tm = 0.5 * (t_prev + t_cur);\n"
"        let p = ro + dir * tm;\n"
"        let h = max(length(p) - R_bot, 0.0);\n"
"        let dr = exp(-h / 8.0);\n"
"        let dm = exp(-h / 1.2);\n"
"        let doz = max(0.0, 1.0 - abs(h - 25.0) / 15.0);\n"
"        opt_r += dr * ds;\n"
"        opt_m += dm * ds;\n"
"        opt_o += doz * ds;\n"
"        // 4-step sun transmittance along spherical shell\n"
"        let sh = atmo_ray_sphere(p, sun, R_top);\n"
"        let sg = atmo_ray_sphere(p, sun, R_bot);\n"
"        if (sg.x <= 0.0 && sh.y > 0.0) {\n"
"            var sr = 0.0; var sm = 0.0; var so = 0.0;\n"
"            let sds = sh.y * 0.25;\n"
"            for (var j = 0u; j < 4u; j = j + 1u) {\n"
"                let sp = p + sun * ((f32(j) + 0.5) * sds);\n"
"                let sh_km = max(length(sp) - R_bot, 0.0);\n"
"                sr += exp(-sh_km / 8.0) * sds;\n"
"                sm += exp(-sh_km / 1.2) * sds;\n"
"                so += max(0.0, 1.0 - abs(sh_km - 25.0) / 15.0) * sds;\n"
"            }\n"
"            let tau = beta_r * (opt_r + sr) + vec3<f32>(me) * (opt_m + sm) + beta_o * (opt_o + so);\n"
"            let att = exp(-tau);\n"
"            sum_r += att * dr * ds;\n"
"            sum_m += att * dm * ds;\n"
"        }\n"
"        t_prev = t_cur;\n"
"    }\n"
"    let mu = clamp(dot(dir, sun), -1.0, 1.0);\n"
"    let ph_r = (3.0 / (16.0 * 3.14159265)) * (1.0 + mu * mu);\n"
"    let g = clamp(select(0.78, mie_g, mie_g > 0.05), 0.1, 0.94);\n"
"    let g2 = g * g;\n"
"    let ph_m = (3.0 / (8.0 * 3.14159265)) * ((1.0 - g2) * (1.0 + mu * mu)) / ((2.0 + g2) * pow(max(1.0 + g2 - 2.0 * g * mu, 0.001), 1.5));\n"
"    let solar = vec3<f32>(1.04, 0.98, 0.92) * (sun_pow * 4.4);\n"
"    var col = (sum_r * beta_r * ph_r + sum_m * vec3<f32>(ms) * ph_m) * solar;\n"
"    // Multi-scattering isotropic sky + ground bounce lift (eliminates dark horizon gaps)\n"
"    let trans_view = exp(-(beta_r * opt_r + vec3<f32>(me) * opt_m + beta_o * opt_o));\n"
"    let sun_vis = smoothstep(-0.14, 0.22, sun.y);\n"
"    let alt_fade = exp(-max(alt - 2.0, 0.0) / 14.0);\n"
"    let ms_sky = normalize(beta_r + vec3<f32>(0.001)) * (0.09 + 0.14 * (1.0 - trans_view.z)) * sun_vis * sun_pow * 0.36 * (0.28 + 0.72 * alt_fade);\n"
"    col += ms_sky + gnd_alb * (1.0 - trans_view) * 0.18 * sun_vis * alt_fade;\n"
"    // Solar disc\n"
"    if (hit_gnd.x <= 0.0) {\n"
"        col += trans_view * vec3<f32>(1.4, 1.25, 0.98) * smoothstep(0.99935, 0.99985, mu) * sun_pow * 3.2;\n"
"    }\n"
"    return max(col, vec3<f32>(0.0));\n"
"}\n"
"fn cloud_density_at(xz: vec2<f32>, h_frac: f32, cov: f32, t_sec: f32, spd: f32) -> f32 {\n"
"    let wind = vec2<f32>(t_sec * 0.030 * spd, t_sec * 0.014 * spd);\n"
"    let p = xz * 0.034 + wind + vec2<f32>(h_frac * 0.16, -h_frac * 0.12);\n"
"    let warp = vec2<f32>(vnoise2(p * 1.10 + vec2<f32>(2.4, 7.1)), vnoise2(p * 1.10 + vec2<f32>(6.8, 1.9))) - vec2<f32>(0.5);\n"
"    let base = fbm2_cloud(p + warp * 0.65);\n"
"    let billow = fbm2_cloud(p * 2.65 - wind * 0.55 + warp * 0.32);\n"
"    let shape = base * 0.76 + billow * 0.24 - h_frac * (1.0 - billow) * 0.20;\n"
"    let h_prof = smoothstep(0.0, 0.26, h_frac) * smoothstep(1.0, 0.32, h_frac);\n"
"    let thresh = mix(0.76, 0.34, clamp(cov, 0.0, 1.0));\n"
"    return max(shape - thresh, 0.0) * h_prof * 4.6;\n"
"}\n"
"fn march_cloud_slab(ro: vec3<f32>, rd: vec3<f32>, y_bot: f32, y_top: f32, max_dist: f32, sun: vec3<f32>, cov: f32, t_sec: f32, spd: f32, sky_amb: vec3<f32>, sun_col: vec3<f32>, frag_xy: vec2<f32>) -> vec4<f32> {\n"
"    if (abs(rd.y) < 0.025 || cov <= 0.01) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }\n"
"    let t0 = (y_bot - ro.y) / rd.y;\n"
"    let t1 = (y_top - ro.y) / rd.y;\n"
"    let ta = max(min(t0, t1), 0.5);\n"
"    let tb = min(max(t0, t1), max_dist);\n"
"    if (tb <= ta) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }\n"
"    let slab_h = max(y_top - y_bot, 1.0);\n"
"    // Cap grazing raymarch span + Interleaved Gradient Noise ray-start jitter -> ZERO stair-stepping!\n"
"    let march_len = min(tb - ta, slab_h * 5.2);\n"
"    let steps = 18u;\n"
"    let dt = march_len / f32(steps);\n"
"    let inv_h = 1.0 / slab_h;\n"
"    let jitter = fract(52.9829189 * fract(dot(frag_xy, vec2<f32>(0.06711056, 0.00583715))));\n"
"    let mu = clamp(dot(rd, sun), -1.0, 1.0);\n"
"    let hg = mix(0.30, 1.48, pow(clamp(mu * 0.5 + 0.5, 0.0, 1.0), 3.6)) + pow(max(mu, 0.0), 14.0) * 0.95;\n"
"    var light = vec3<f32>(0.0);\n"
"    var trans = 1.0;\n"
"    for (var i = 0u; i < steps; i = i + 1u) {\n"
"        let tc = ta + (f32(i) + jitter) * dt;\n"
"        let pos = ro + rd * tc;\n"
"        let hf = clamp((pos.y - y_bot) * inv_h, 0.0, 1.0);\n"
"        let d = cloud_density_at(pos.xz, hf, cov, t_sec, spd);\n"
"        if (d > 0.004) {\n"
"            // 2-step sun self-shadow march for realistic sunlit domes & shadowed undersides\n"
"            let s1 = pos + sun * (slab_h * 0.36);\n"
"            let s2 = pos + sun * (slab_h * 0.85);\n"
"            let ds1 = cloud_density_at(s1.xz, clamp((s1.y - y_bot) * inv_h, 0.0, 1.0), cov, t_sec, spd);\n"
"            let ds2 = cloud_density_at(s2.xz, clamp((s2.y - y_bot) * inv_h, 0.0, 1.0), cov, t_sec, spd);\n"
"            let sun_tau = (ds1 * 0.52 + ds2 * 0.78) * 2.05;\n"
"            let beer = exp(-sun_tau);\n"
"            let powder = 1.0 - exp(-d * 2.4) * 0.52;\n"
"            let c_sun = sun_col * (0.20 + 0.80 * beer) * powder * hg * 0.58;\n"
"            let c_amb = sky_amb * (0.30 + 0.70 * hf);\n"
"            let step_a = 1.0 - exp(-d * dt * 0.22);\n"
"            light += trans * (c_sun + c_amb) * step_a;\n"
"            trans *= (1.0 - step_a);\n"
"            if (trans < 0.025) { break; }\n"
"        }\n"
"    }\n"
"    let dist_fade = exp(-max(ta - 48.0, 0.0) * 0.0026);\n"
"    let final_a = 1.0 - (1.0 - trans) * dist_fade;\n"
"    return vec4<f32>(light * dist_fade, final_a);\n"
"}\n"
"\n"
"// --- Atmospheric HDR Sky Pass ---\n"
"struct SkyOut {\n"
"    @builtin(position) pos: vec4<f32>,\n"
"    @location(0) ndc: vec2<f32>,\n"
"};\n"
"@vertex\n"
"fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {\n"
"    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));\n"
"    var out: SkyOut;\n"
"    out.pos = vec4<f32>(p[vid], 0.99999, 1.0);\n"
"    out.ndc = p[vid];\n"
"    return out;\n"
"}\n"
"@fragment\n"
"fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {\n"
"    let near_h = scene.inv_view_proj * vec4<f32>(in.ndc, 0.0, 1.0);\n"
"    let far_h  = scene.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);\n"
"    let dir = normalize(far_h.xyz / far_h.w - near_h.xyz / near_h.w);\n"
"    let sun = normalize(scene.sun_dir_intensity.xyz);\n"
"    if ((scene.feature_flags & 64u) != 0u) {\n"
"        // Clean studio neutral-cool backdrop (AgX-calibrated to match Universal #EEF2F7 preview-iso)\n"
"        let gy = clamp(in.ndc.y * 0.5 + 0.5, 0.0, 1.0);\n"
"        let studio = mix(vec3<f32>(2.45, 2.55, 2.75), vec3<f32>(3.05, 3.15, 3.35), gy);\n"
"        return vec4<f32>(studio, 1.0);\n"
"    }\n"
"    if ((scene.feature_flags & 1024u) != 0u) {\n"
"        // Browser Nightly Iconic Silky 3D Swirling Cyan/Teal Spiral Galaxy Backdrop (matches Galactic Conquest map.png!)\n"
"        let d = dir;\n"
"        var col = vec3<f32>(0.003, 0.008, 0.018);\n"
"        if (d.y < -0.020) {\n"
"            let t_plane = (-22.0 - scene.cam_pos.y) / d.y;\n"
"            let hit_xz = scene.cam_pos.xz + d.xz * min(t_plane, 480.0);\n"
"            let gx = hit_xz.x * 0.0175;\n"
"            let gz = (hit_xz.y - 3.0) * 0.0205;\n"
"            let r = sqrt(gx * gx + gz * gz) + 0.001;\n"
"            let ang = atan2(gz, gx);\n"
"            // Silky multi-harmonic smooth logarithmic spiral arms (zero blocky hash facets!)\n"
"            let log_r = log(r + 0.16);\n"
"            let twist = ang + log_r * 3.25 - scene.time_sec * 0.007;\n"
"            // Smooth trigonometric domain warp (C-infinity smooth, zero seams, billowing cosmic gas look)\n"
"            let sw1 = sin(gx * 2.1 + gz * 1.4 + sin(gz * 1.8 - gx * 1.2) * 1.15);\n"
"            let sw2 = cos(gz * 2.3 - gx * 1.7 + cos(gx * 1.9 + gz * 1.5) * 1.10);\n"
"            let sw3 = sin(gx * 4.4 - gz * 3.6 + sw1 * 1.45) * 0.5 + 0.5;\n"
"            let sw4 = cos(gx * 7.2 + gz * 6.5 - sw2 * 1.35) * 0.5 + 0.5;\n"
"            let arm_a = 0.5 + 0.5 * cos(twist * 2.0 + sw1 * 0.85 + sw2 * 0.45);\n"
"            let arm_b = 0.5 + 0.5 * cos(twist * 3.0 - sw2 * 0.72 + 1.15);\n"
"            let arm_fine = 0.5 + 0.5 * cos(twist * 4.0 + sw1 * 1.10 - 0.60);\n"
"            let radial_env = exp(-r * r * 0.34) * (1.0 - smoothstep(1.65, 3.10, r));\n"
"            let arm_density = (pow(arm_a, 1.55) * 0.62 + pow(arm_b, 1.80) * 0.26 + pow(arm_fine, 2.2) * 0.18);\n"
"            let wisp = 0.58 + 0.42 * (sw3 * 0.65 + sw4 * 0.35);\n"
"            let dust = mix(0.32, 1.08, smoothstep(0.18, 0.84, 0.5 + 0.32 * sw1 + 0.26 * (sw3 - 0.5) + 0.22 * arm_a));\n"
"            let core_glow = exp(-r * r * 2.85) * (0.78 + 0.22 * sw3);\n"
"            let deep_navy  = vec3<f32>(0.008, 0.036, 0.075);\n"
"            let mid_teal   = vec3<f32>(0.028, 0.245, 0.355);\n"
"            let bright_cyn = vec3<f32>(0.180, 0.640, 0.760);\n"
"            let core_col   = vec3<f32>(0.640, 0.920, 1.000);\n"
"            var neb = mix(deep_navy, mid_teal, clamp(arm_density * 1.25 * wisp, 0.0, 1.0)) * (0.18 + 1.05 * radial_env);\n"
"            neb += bright_cyn * (arm_density * wisp * radial_env * 0.78);\n"
"            neb *= dust;\n"
"            neb += core_col * core_glow * 0.82;\n"
"            let hor_fade = smoothstep(-0.020, -0.22, d.y);\n"
"            col += neb * hor_fade;\n"
"        }\n"
"        // Dense pinpoint crisp galaxy starfield (two octaves for rich starlight depth)\n"
"        let p_g = d * 185.0;\n"
"        let c_g = floor(p_g);\n"
"        let f_g = fract(p_g) - vec3<f32>(0.5);\n"
"        let h_g = fract(sin(dot(c_g, vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453);\n"
"        let j_g = vec3<f32>(fract(h_g * 13.7), fract(h_g * 29.3), fract(h_g * 53.1)) - vec3<f32>(0.5);\n"
"        let d_g = length(f_g - j_g * 0.42);\n"
"        let s_g = smoothstep(0.946, 0.999, h_g) * exp(-d_g * d_g * 58.0);\n"
"        col += mix(vec3<f32>(0.68, 0.90, 1.0), vec3<f32>(1.0, 0.94, 0.82), fract(h_g * 137.0)) * s_g * 1.45;\n"
"        return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(12.0)), 1.0);\n"
"    }\n"
"    if ((scene.feature_flags & 32u) != 0u) {\n"
"        // Full-sphere 360-deg deep-space starfield & cosmic nebula backdrop\n"
"        let d = dir;\n"
"        let band = exp(-abs(d.y * 1.9 + d.x * 0.55 - d.z * 0.35) * 3.4);\n"
"        let n1 = sin(d.x * 5.2 + d.z * 3.8) * cos(d.y * 6.4 - d.x * 2.9) * 0.5 + 0.5;\n"
"        let n2 = sin(d.z * 11.0 - d.y * 8.5 + d.x * 4.2) * 0.5 + 0.5;\n"
"        let neb_a = vec3<f32>(0.012, 0.036, 0.072) * band * n1;\n"
"        let neb_b = vec3<f32>(0.048, 0.024, 0.014) * band * pow(n2, 2.2) * 0.55;\n"
"        var col = vec3<f32>(0.0018, 0.0028, 0.0065) + neb_a + neb_b;\n"
"        // Dense crisp circular pinpoint stars across entire sphere\n"
"        let p_lo = d * 190.0;\n"
"        let c_lo = floor(p_lo);\n"
"        let f_lo = fract(p_lo) - vec3<f32>(0.5);\n"
"        let h_lo = fract(sin(dot(c_lo, vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453);\n"
"        let j_lo = vec3<f32>(fract(h_lo * 13.7), fract(h_lo * 29.3), fract(h_lo * 53.1)) - vec3<f32>(0.5);\n"
"        let d_lo = length(f_lo - j_lo * 0.45);\n"
"        let s_lo = smoothstep(0.955, 0.999, h_lo) * exp(-d_lo * d_lo * 46.0);\n"
"        col += mix(vec3<f32>(0.72, 0.85, 1.0), vec3<f32>(1.0, 0.91, 0.76), fract(h_lo * 137.0)) * s_lo * 1.45;\n"
"        // Bright circular hero stars\n"
"        let p_hi = d * 95.0 + vec3<f32>(19.3, 7.1, 41.7);\n"
"        let c_hi = floor(p_hi);\n"
"        let f_hi = fract(p_hi) - vec3<f32>(0.5);\n"
"        let h_hi = fract(sin(dot(c_hi, vec3<f32>(39.346, 11.135, 83.155))) * 24634.6345);\n"
"        let j_hi = vec3<f32>(fract(h_hi * 17.3), fract(h_hi * 41.9), fract(h_hi * 71.7)) - vec3<f32>(0.5);\n"
"        let d_hi = length(f_hi - j_hi * 0.42);\n"
"        let s_hi = smoothstep(0.978, 0.9995, h_hi) * exp(-d_hi * d_hi * 58.0);\n"
"        col += mix(vec3<f32>(0.68, 0.86, 1.0), vec3<f32>(1.0, 0.84, 0.62), fract(h_hi * 91.0)) * s_hi * 3.4;\n"
"        let sdot = max(dot(d, sun), 0.0);\n"
"        col += vec3<f32>(0.95, 0.82, 0.62) * (pow(sdot, 18.0) * 0.14 + pow(sdot, 260.0) * 2.2);\n"
"        return vec4<f32>(col, 1.0);\n"
"    }\n"
"    let is_atmo = (scene.feature_flags & 128u) != 0u;\n"
"    let is_low_orb = (scene.feature_flags & 256u) != 0u;\n"
"    if (is_atmo || is_low_orb) {\n"
"        let alt_km = select(max(scene.atmo_rayleigh.w, 0.05), max(scene.atmo_rayleigh.w, 18.0), is_low_orb);\n"
"        let mie_d = select(1.15, scene.atmo_mie_clouds.x, scene.atmo_mie_clouds.x > 0.01);\n"
"        let mie_g = select(0.78, scene.atmo_mie_clouds.y, scene.atmo_mie_clouds.y > 0.01);\n"
"        let cov   = scene.atmo_mie_clouds.z;\n"
"        let spd   = select(1.0, scene.atmo_mie_clouds.w, scene.atmo_mie_clouds.w > 0.001);\n"
"        let gnd_a = select(vec3<f32>(0.22, 0.22, 0.20), scene.atmo_ground_tint.xyz, dot(scene.atmo_ground_tint.xyz, vec3<f32>(1.0)) > 0.01);\n"
"        // Clamp downward limb rays gently to the stratospheric tangent horizon so curved planet rim & sky fuse seamlessly!\n"
"        let eval_dir = select(dir, normalize(vec3<f32>(dir.x, max(dir.y, -0.082), dir.z)), is_low_orb);\n"
"        var col = eval_bruneton_sky(eval_dir, sun, scene.atmo_rayleigh.xyz, alt_km, mie_d, mie_g, gnd_a, scene.sun_dir_intensity.w);\n"
"        if (is_low_orb) {\n"
"            // Smooth stratospheric gradient: bright cerulean curved atmospheric limb -> deep indigo upper space + pinpoint stars\n"
"            let limb_glow = exp(-pow((dir.y + 0.085) * 9.5, 2.0));\n"
"            let limb_col = vec3<f32>(0.34, 0.72, 1.0) * (0.48 + 0.35 * max(dot(dir, sun), 0.0)) * scene.sun_dir_intensity.w * 0.38;\n"
"            col = col * mix(1.0, 0.16, smoothstep(0.00, 0.28, dir.y)) + limb_col * limb_glow;\n"
"            let p_st = dir * 165.0;\n"
"            let c_st = floor(p_st);\n"
"            let f_st = fract(p_st) - vec3<f32>(0.5);\n"
"            let h_st = fract(sin(dot(c_st, vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453);\n"
"            let j_st = vec3<f32>(fract(h_st * 13.7), fract(h_st * 29.3), fract(h_st * 53.1)) - vec3<f32>(0.5);\n"
"            let d_st = length(f_st - j_st * 0.42);\n"
"            let star = smoothstep(0.962, 0.999, h_st) * exp(-d_st * d_st * 50.0) * smoothstep(0.01, 0.28, dir.y);\n"
"            col += mix(vec3<f32>(0.78, 0.88, 1.0), vec3<f32>(1.0, 0.92, 0.78), fract(h_st * 91.0)) * star * 1.95;\n"
"            // Delicate stratospheric high cirrus wisps far above the battle plane\n"
"            if (dir.y > 0.02 && cov > 0.05) {\n"
"                let c_uv = (dir.xz / max(dir.y, 0.08)) * 0.38 + vec2<f32>(scene.time_sec * 0.005 * spd, -scene.time_sec * 0.002 * spd);\n"
"                let cir = smoothstep(0.58, 0.86, fbm2_cloud(c_uv) * 0.65 + fbm2_cloud(c_uv * 2.4 + vec2<f32>(3.1, 1.4)) * 0.35);\n"
"                let cir_a = cir * smoothstep(0.02, 0.14, dir.y) * smoothstep(0.52, 0.18, dir.y) * cov * 0.22;\n"
"                col = mix(col, vec3<f32>(0.90, 0.95, 1.0) * (0.38 + 0.42 * max(sun.y, 0.1)) * scene.sun_dir_intensity.w * 0.34, cir_a);\n"
"            }\n"
"        } else if (dir.y > 0.025 && cov > 0.02) {\n"
"            // Land overhead 3D volumetric cumulus + high wispy cirrus drifting live with time_sec!\n"
"            let c_bot = select(24.0, scene.atmo_ground_tint.w, scene.atmo_ground_tint.w > 4.0);\n"
"            let c_top = c_bot + 14.0;\n"
"            let sky_a = mix(scene.fog_color_density.xyz * 0.55, vec3<f32>(0.24, 0.44, 0.76), 0.65);\n"
"            let sun_c = vec3<f32>(1.20, 1.04, 0.86) * scene.sun_dir_intensity.w;\n"
"            let cld = march_cloud_slab(vec3<f32>(0.0, 0.0, 0.0), dir, c_bot, c_top, 460.0, sun, cov, scene.time_sec, spd, sky_a, sun_c, in.pos.xy);\n"
"            let hor_fade = smoothstep(0.025, 0.14, dir.y);\n"
"            let cld_a = (1.0 - cld.a) * hor_fade;\n"
"            col = col * (1.0 - cld_a) + cld.rgb * hor_fade;\n"
"            // Delicate high-altitude wispy cirrus streaks\n"
"            let ci_uv = (dir.xz / max(dir.y, 0.08)) * 0.34 + vec2<f32>(scene.time_sec * 0.008 * spd, scene.time_sec * 0.004 * spd);\n"
"            let cir = smoothstep(0.58, 0.86, fbm2_cloud(ci_uv * vec2<f32>(1.6, 0.7)) * 0.7 + fbm2_cloud(ci_uv * 2.9) * 0.3);\n"
"            let cir_m = cir * cld.a * smoothstep(0.06, 0.25, dir.y) * cov * 0.24;\n"
"            col = mix(col, vec3<f32>(0.98, 0.96, 0.94) * (0.42 + 0.32 * scene.sun_dir_intensity.w), cir_m);\n"
"        }\n"
"        return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(64.0)), 1.0);\n"
"    }\n"
"    let h = clamp(dir.y, 0.0, 1.0);\n"
"    let fog_lum = dot(scene.fog_color_density.xyz, vec3<f32>(0.299, 0.587, 0.114));\n"
"    let day_t = smoothstep(0.14, 0.52, fog_lum);\n"
"    let zenith  = mix(vec3<f32>(0.020, 0.022, 0.042), vec3<f32>(0.095, 0.255, 0.580), day_t);\n"
"    let mid_sky = mix(vec3<f32>(0.075, 0.055, 0.055), vec3<f32>(0.240, 0.440, 0.720), day_t);\n"
"    let horizon = scene.fog_color_density.xyz * mix(1.35, 1.12, day_t);\n"
"    var col = mix(horizon, mid_sky, smoothstep(0.0, 0.26, h));\n"
"    col = mix(col, zenith, smoothstep(0.22, 0.85, h));\n"
"    let sdot = max(dot(dir, sun), 0.0);\n"
"    col += vec3<f32>(1.25, 0.88, 0.52) * (pow(sdot, 10.0) * 0.38 + pow(sdot, 220.0) * 4.2);\n"
"    // Subtle stars near zenith on twilight/volcanic worlds\n"
"    let star_cell = floor(dir * 260.0);\n"
"    let sh = fract(sin(dot(star_cell, vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453);\n"
"    col += vec3<f32>(0.8, 0.9, 1.0) * smoothstep(0.9965, 0.9998, sh) * smoothstep(0.18, 0.62, h) * (1.2 - day_t * 0.95);\n"
"    return vec4<f32>(col, 1.0);\n"
"}\n"
"\n"
"// --- HDR Cook-Torrance GGX PBR + PCF3x3 Shadows + 128 Point Lights ---\n"
"struct PbrOut {\n"
"    @builtin(position) clip_pos: vec4<f32>,\n"
"    @location(0) world_pos: vec3<f32>,\n"
"    @location(1) world_n: vec3<f32>,\n"
"    @location(2) uv: vec2<f32>,\n"
"    @location(3) color: vec3<f32>,\n"
"    @location(4) mat_info: vec4<f32>, // x=emissive, y=metallic, z=roughness, w=mesh_id\n"
"    @location(5) tex_flags: f32,      // bits 0..7 = tex_slot (0..255), bit 8 = alpha_cutout\n"
"};\n"
"\n"
"@vertex\n"
"fn vs_pbr(v: VertIn, @builtin(instance_index) iid: u32) -> PbrOut {\n"
"    let use_gpu_cull = (scene.feature_flags & 4u) != 0u;\n"
"    let slot_idx = draw_meta.mesh_offset + iid;\n"
"    let idx = select(slot_idx, visible_indices[slot_idx], use_gpu_cull);\n"
"    let inst = instances[idx];\n"
"    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);\n"
"    let world = model * vec4<f32>(v.pos, 1.0);\n"
"    // Normal matrix via normalized basis columns (supports uniform & gentle non-uniform scale)\n"
"    let n0 = inst.m0.xyz / max(dot(inst.m0.xyz, inst.m0.xyz), 1e-6);\n"
"    let n1 = inst.m1.xyz / max(dot(inst.m1.xyz, inst.m1.xyz), 1e-6);\n"
"    let n2 = inst.m2.xyz / max(dot(inst.m2.xyz, inst.m2.xyz), 1e-6);\n"
"    let wn_raw = n0 * v.normal.x + n1 * v.normal.y + n2 * v.normal.z;\n"
"    let wn_l2 = dot(wn_raw, wn_raw);\n"
"    let wn = select(vec3<f32>(0.0, 1.0, 0.0), wn_raw * inverseSqrt(wn_l2), wn_l2 > 1e-8);\n"
"    var out: PbrOut;\n"
"    out.clip_pos = scene.view_proj * world;\n"
"    out.world_pos = world.xyz;\n"
"    out.world_n = wn;\n"
"    out.uv = v.uv;\n"
"    out.color = inst.color_emissive.xyz;\n"
"    out.mat_info = vec4<f32>(inst.color_emissive.w, inst.mat_meta.x, inst.mat_meta.y, inst.mat_meta.z);\n"
"    out.tex_flags = inst.mat_meta.w;\n"
"    return out;\n"
"}\n"
"\n"
"@vertex\n"
"fn vs_pbr_skinned(v: SkinnedVertIn, @builtin(instance_index) iid: u32) -> PbrOut {\n"
"    let use_gpu_cull = (scene.feature_flags & 4u) != 0u;\n"
"    let slot_idx = draw_meta.mesh_offset + iid;\n"
"    let idx = select(slot_idx, visible_indices[slot_idx], use_gpu_cull);\n"
"    let inst = instances[idx];\n"
"    let sb = draw_meta.skin_base;\n"
"    let j0 = sb + min(v.joints.x, 127u);\n"
"    let j1 = sb + min(v.joints.y, 127u);\n"
"    let j2 = sb + min(v.joints.z, 127u);\n"
"    let j3 = sb + min(v.joints.w, 127u);\n"
"    let skin_m = skin_mats[j0] * v.weights.x + skin_mats[j1] * v.weights.y + skin_mats[j2] * v.weights.z + skin_mats[j3] * v.weights.w;\n"
"    let local_p = (skin_m * vec4<f32>(v.pos, 1.0)).xyz;\n"
"    let sn_raw = (skin_m * vec4<f32>(v.normal, 0.0)).xyz;\n"
"    let sn_l2 = dot(sn_raw, sn_raw);\n"
"    let sn = select(vec3<f32>(0.0, 1.0, 0.0), sn_raw * inverseSqrt(sn_l2), sn_l2 > 1e-8);\n"
"    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);\n"
"    let world = model * vec4<f32>(local_p, 1.0);\n"
"    let n0 = inst.m0.xyz / max(dot(inst.m0.xyz, inst.m0.xyz), 1e-6);\n"
"    let n1 = inst.m1.xyz / max(dot(inst.m1.xyz, inst.m1.xyz), 1e-6);\n"
"    let n2 = inst.m2.xyz / max(dot(inst.m2.xyz, inst.m2.xyz), 1e-6);\n"
"    let wn_raw = n0 * sn.x + n1 * sn.y + n2 * sn.z;\n"
"    let wn_l2 = dot(wn_raw, wn_raw);\n"
"    let wn = select(vec3<f32>(0.0, 1.0, 0.0), wn_raw * inverseSqrt(wn_l2), wn_l2 > 1e-8);\n"
"    var out: PbrOut;\n"
"    out.clip_pos = scene.view_proj * world;\n"
"    out.world_pos = world.xyz;\n"
"    out.world_n = wn;\n"
"    out.uv = v.uv;\n"
"    out.color = inst.color_emissive.xyz;\n"
"    out.mat_info = vec4<f32>(inst.color_emissive.w, inst.mat_meta.x, inst.mat_meta.y, inst.mat_meta.z);\n"
"    out.tex_flags = inst.mat_meta.w;\n"
"    return out;\n"
"}\n"
"\n"
"fn sample_albedo_slot(slot: u32, uv: vec2<f32>) -> vec4<f32> {\n"
"    return textureSampleLevel(albedo_array, albedo_sampler, uv, i32(min(slot, 255u)), 0.0);\n"
"}\n"
"\n"
"fn sample_normal_slot(slot: u32, uv: vec2<f32>) -> vec4<f32> {\n"
"    return textureSampleLevel(normal_array, albedo_sampler, uv, i32(min(slot, 255u)), 0.0);\n"
"}\n"
"\n"
"// Screen-space cotangent-frame normal perturbation (Schuler) using precomputed uniform-flow derivatives.\n"
"fn perturb_normal_cotangent(N: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, duvx: vec2<f32>, duvy: vec2<f32>, tn: vec3<f32>) -> vec3<f32> {\n"
"    let dp2perp = cross(dpy, N);\n"
"    let dp1perp = cross(N, dpx);\n"
"    let T = dp2perp * duvx.x + dp1perp * duvy.x;\n"
"    let B = dp2perp * duvx.y + dp1perp * duvy.y;\n"
"    let max_l2 = max(dot(T, T), dot(B, B));\n"
"    if (max_l2 <= 1e-10) { return N; }\n"
"    let invmax = inverseSqrt(max_l2);\n"
"    let out_n = T * (invmax * tn.x) + B * (invmax * tn.y) + N * tn.z;\n"
"    let ol2 = dot(out_n, out_n);\n"
"    return select(N, out_n * inverseSqrt(ol2), ol2 > 1e-8);\n"
"}\n"
"\n"
"fn brdf_ggx(N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, albedo: vec3<f32>, metallic: f32, rough: f32) -> vec3<f32> {\n"
"    let ndl = max(dot(N, L), 0.0);\n"
"    if (ndl <= 0.0) { return vec3<f32>(0.0); }\n"
"    let H = normalize(L + V);\n"
"    let ndv = max(dot(N, V), 0.001);\n"
"    let ndh = max(dot(N, H), 0.0);\n"
"    let vdh = max(dot(V, H), 0.0);\n"
"    let a = max(rough * rough, 0.02);\n"
"    let a2 = a * a;\n"
"    let denom = ndh * ndh * (a2 - 1.0) + 1.0;\n"
"    let D = a2 / (3.14159265 * denom * denom + 0.0001);\n"
"    let k = (rough + 1.0) * (rough + 1.0) * 0.125;\n"
"    let G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));\n"
"    let F0 = mix(vec3<f32>(0.04), albedo, metallic);\n"
"    let F = F0 + (vec3<f32>(1.0) - F0) * pow(clamp(1.0 - vdh, 0.0, 1.0), 5.0);\n"
"    let spec = (D * G * F) / max(4.0 * ndv * ndl, 0.001);\n"
"    let kd = (vec3<f32>(1.0) - F) * (1.0 - metallic);\n"
"    return (kd * albedo * 0.31830989 + spec) * ndl;\n"
"}\n"
"\n"
"fn sample_cascade_pcf3x3(c_idx: i32, lvp: mat4x4<f32>, bias_scale: f32, world_pos: vec3<f32>, N: vec3<f32>, L: vec3<f32>) -> vec2<f32> {\n"
"    let bias_pos = world_pos + N * (0.09 * bias_scale) + L * (0.045 * bias_scale);\n"
"    let lp = lvp * vec4<f32>(bias_pos, 1.0);\n"
"    let ndc = lp.xyz / lp.w;\n"
"    let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);\n"
"    let edge = min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y));\n"
"    let in_bounds = edge > 0.004 && ndc.z > 0.0 && ndc.z < 1.0;\n"
"    let texel = 1.0 / 2048.0;\n"
"    let ref_z = clamp(ndc.z - 0.00045 * bias_scale, 0.0, 1.0);\n"
"    var sum = 0.0;\n"
"    for (var dy = -1; dy <= 1; dy = dy + 1) {\n"
"        for (var dx = -1; dx <= 1; dx = dx + 1) {\n"
"            let off = vec2<f32>(f32(dx), f32(dy)) * texel;\n"
"            sum += textureSampleCompareLevel(shadow_map, shadow_sampler, clamp(suv + off, vec2<f32>(0.0), vec2<f32>(1.0)), c_idx, ref_z);\n"
"        }\n"
"    }\n"
"    let vis = select(1.0, sum * 0.11111111, in_bounds);\n"
"    let cov = select(0.0, smoothstep(0.004, 0.065, edge), in_bounds);\n"
"    return vec2<f32>(vis, cov);\n"
"}\n"
"\n"
"fn sample_shadow_pcf3x3(world_pos: vec3<f32>, N: vec3<f32>, L: vec3<f32>) -> f32 {\n"
"    if ((scene.feature_flags & 1u) == 0u) { return 1.0; }\n"
"    if (scene.csm_splits.x <= 0.0) {\n"
"        return sample_cascade_pcf3x3(0, scene.light_vp, 1.15, world_pos, N, L).x;\n"
"    }\n"
"    let s0 = sample_cascade_pcf3x3(0, scene.light_vp,  0.62, world_pos, N, L);\n"
"    let s1 = sample_cascade_pcf3x3(1, scene.light_vp1, 1.15, world_pos, N, L);\n"
"    let s2 = sample_cascade_pcf3x3(2, scene.light_vp2, 2.35, world_pos, N, L);\n"
"    let far_vis = mix(1.0, s2.x, s2.y);\n"
"    let mid_vis = mix(far_vis, s1.x, s1.y);\n"
"    return mix(mid_vis, s0.x, s0.y);\n"
"}\n"
"\n"
"@fragment\n"
"fn fs_pbr(in: PbrOut) -> @location(0) vec4<f32> {\n"
"    // Uniform-control-flow screen-space derivatives for cotangent-frame normal mapping\n"
"    let dpx = dpdx(in.world_pos);\n"
"    let dpy = dpdy(in.world_pos);\n"
"    let duvx = dpdx(in.uv);\n"
"    let duvy = dpdy(in.uv);\n"
"    let n_l2 = dot(in.world_n, in.world_n);\n"
"    let N_geom = select(vec3<f32>(0.0, 1.0, 0.0), in.world_n * inverseSqrt(n_l2), n_l2 > 1e-8);\n"
"    let v_raw = scene.cam_pos.xyz - in.world_pos;\n"
"    let v_l2 = dot(v_raw, v_raw);\n"
"    let V = select(vec3<f32>(0.0, 0.0, 1.0), v_raw * inverseSqrt(v_l2), v_l2 > 1e-8);\n"
"    let L = normalize(scene.sun_dir_intensity.xyz);\n"
"    let shadow = sample_shadow_pcf3x3(in.world_pos, N_geom, L);\n"
"\n"
"    let flags_u = u32(in.tex_flags + 0.5);\n"
"    let tex_slot = flags_u & 255u;\n"
"    let tex_sample = sample_albedo_slot(tex_slot, in.uv);\n"
"    if ((flags_u & 256u) != 0u && tex_sample.a < 0.35) {\n"
"        discard;\n"
"    }\n"
"\n"
"    var albedo = in.color * tex_sample.rgb;\n"
"    var emissive = in.mat_info.x;\n"
"    var metallic = clamp(in.mat_info.y, 0.0, 1.0);\n"
"    var rough = clamp(in.mat_info.z, 0.05, 1.0);\n"
"    var N = N_geom;\n"
"    let normal_slot = (flags_u >> 9u) & 255u;\n"
"    if (normal_slot > 0u) {\n"
"        let nm = sample_normal_slot(normal_slot, in.uv);\n"
"        let tn = vec3<f32>(nm.x * 2.0 - 1.0, nm.y * 2.0 - 1.0, max(nm.z * 2.0 - 1.0, 0.08));\n"
"        N = perturb_normal_cotangent(N_geom, dpx, dpy, duvx, duvy, tn);\n"
"        if ((flags_u & 131072u) != 0u) {\n"
"            rough = clamp(rough * mix(1.22, 0.45, nm.a), 0.08, 0.96);\n"
"        }\n"
"    }\n"
"    let mesh_id = u32(in.mat_info.w + 0.5);\n"
"\n"
"    // Procedural tactical grid + radial ring overlay on terrain mesh (slot 4)\n"
"    if (mesh_id == 4u && (scene.feature_flags & 16u) != 0u) {\n"
"        let gp = in.world_pos.xz;\n"
"        let minor_c = abs(fract(gp * 0.25 - 0.5) - 0.5) / max(fwidth(gp * 0.25), vec2<f32>(0.001));\n"
"        let minor = 1.0 - min(min(minor_c.x, minor_c.y), 1.0);\n"
"        let major_c = abs(fract(gp * 0.05 - 0.5) - 0.5) / max(fwidth(gp * 0.05), vec2<f32>(0.001));\n"
"        let major = 1.0 - min(min(major_c.x, major_c.y), 1.0);\n"
"        let radial = length(gp);\n"
"        let ring = smoothstep(0.12, 0.0, abs(fract(radial * 0.0625) - 0.5)) * smoothstep(55.0, 8.0, radial);\n"
"        let grid_e = vec3<f32>(0.10, 0.55, 0.95) * (minor * 0.14 + major * 0.45) + vec3<f32>(1.0, 0.62, 0.20) * ring * 0.35;\n"
"        albedo = mix(albedo, vec3<f32>(0.16, 0.22, 0.30), major * 0.35);\n"
"        rough = mix(rough, 0.32, major * 0.5);\n"
"        // Add subtle emissive grid glow into lit output below via emissive trick\n"
"        let ndv = max(dot(N, V), 0.001);\n"
"        let sun_col = vec3<f32>(1.05, 0.90, 0.72) * scene.sun_dir_intensity.w;\n"
"        let hemi = mix(vec3<f32>(0.04, 0.06, 0.11), vec3<f32>(0.24, 0.38, 0.62), N.y * 0.5 + 0.5);\n"
"        var lit = albedo * hemi * 0.72 + brdf_ggx(N, V, L, albedo, metallic, rough) * sun_col * shadow + grid_e * (0.45 + 0.55 * shadow);\n"
"        if ((scene.feature_flags & 8u) != 0u) {\n"
"            let lc = min(scene.light_count, 128u);\n"
"            for (var li = 0u; li < lc; li = li + 1u) {\n"
"                let pt = lights[li];\n"
"                let to_l = pt.pos_radius.xyz - in.world_pos;\n"
"                let d2 = dot(to_l, to_l);\n"
"                let r = pt.pos_radius.w;\n"
"                if (d2 < r * r) {\n"
"                    let d = sqrt(max(d2, 0.0001));\n"
"                    let ratio = d / r;\n"
"                    let win = max(1.0 - ratio * ratio * ratio * ratio, 0.0);\n"
"                    let att = (win * win) / (d2 + 1.0);\n"
"                    lit += brdf_ggx(N, V, to_l / d, albedo, metallic, rough) * pt.color_intensity.xyz * (pt.color_intensity.w * att);\n"
"                }\n"
"            }\n"
"        }\n"
"        let dist = length(scene.cam_pos.xyz - in.world_pos);\n"
"        let fog = 1.0 - exp(-dist * scene.fog_color_density.w);\n"
"        let out_c = mix(lit, scene.fog_color_density.xyz, clamp(fog, 0.0, 0.85));\n"
"        return vec4<f32>(out_c, 1.0);\n"
"    }\n"
"\n"
"    // PMREM Cubemap IBL + directional CSM shadowed sun\n"
"    let sun_col = vec3<f32>(1.15, 0.96, 0.76) * scene.sun_dir_intensity.w;\n"
"    let pmrem_diff = textureSampleLevel(env_pmrem, pbr_clamp_sampler, N, 4.0).rgb;\n"
"    let hemi = mix(mix(vec3<f32>(0.05, 0.08, 0.14), vec3<f32>(0.32, 0.52, 0.84), N.y * 0.5 + 0.5), pmrem_diff, 0.72);\n"
"    let ndv = clamp(dot(N, V), 0.001, 1.0);\n"
"    let R_leg = reflect(-V, N);\n"
"    let env_leg = textureSampleLevel(env_pmrem, pbr_clamp_sampler, R_leg, rough * 4.0).rgb;\n"
"    let F0_leg = mix(vec3<f32>(0.04), albedo, metallic);\n"
"    let F_leg = F0_leg + (max(vec3<f32>(1.0 - rough), F0_leg) - F0_leg) * pow(1.0 - ndv, 5.0);\n"
"    var lit = albedo * hemi * (0.72 - 0.35 * metallic) + brdf_ggx(N, V, L, albedo, metallic, rough) * sun_col * shadow;\n"
"    lit += env_leg * F_leg * (0.28 + 0.42 * metallic);\n"
"\n"
"    // Dynamic point lights (up to 128)\n"
"    if ((scene.feature_flags & 8u) != 0u) {\n"
"        let lc = min(scene.light_count, 128u);\n"
"        for (var li = 0u; li < lc; li = li + 1u) {\n"
"            let pt = lights[li];\n"
"            let to_l = pt.pos_radius.xyz - in.world_pos;\n"
"            let d2 = dot(to_l, to_l);\n"
"            let r = pt.pos_radius.w;\n"
"            if (d2 < r * r) {\n"
"                let d = sqrt(max(d2, 0.0001));\n"
"                let ratio = d / r;\n"
"                let win = max(1.0 - ratio * ratio * ratio * ratio, 0.0);\n"
"                let att = (win * win) / (d2 + 1.0);\n"
"                lit += brdf_ggx(N, V, to_l / d, albedo, metallic, rough) * pt.color_intensity.xyz * (pt.color_intensity.w * att);\n"
"            }\n"
"        }\n"
"    }\n"
"\n"
"    // High-HDR emissive radiance (drives Karis-Kawase bloom)\n"
"    lit += in.color * (emissive * 2.8);\n"
"\n"
"    // Exponential aerial perspective fog\n"
"    let dist = length(scene.cam_pos.xyz - in.world_pos);\n"
"    let fog = 1.0 - exp(-dist * scene.fog_color_density.w);\n"
"    let final_hdr = mix(lit, scene.fog_color_density.xyz, clamp(fog, 0.0, 0.85));\n"
"    let safe_hdr = select(vec3<f32>(0.0), clamp(final_hdr, vec3<f32>(0.0), vec3<f32>(64.0)), final_hdr == final_hdr);\n"
"    return vec4<f32>(safe_hdr, 1.0);\n"
"}\n"
"\n"
"// --- Extended High-Res Mipmapped PBR + Wear + ORM + Vertex AO + Analytic IBL ---\n"
"struct PbrExtOut {\n"
"    @builtin(position) clip_pos: vec4<f32>,\n"
"    @location(0) world_pos: vec3<f32>,\n"
"    @location(1) world_n: vec3<f32>,\n"
"    @location(2) uv: vec2<f32>,\n"
"    @location(3) uv2: vec2<f32>,\n"
"    @location(4) vcolor: vec4<f32>,\n"
"    @location(5) inst_color: vec3<f32>,\n"
"    @location(6) mat_info: vec4<f32>,\n"
"};\n"
"\n"
"@vertex\n"
"fn vs_pbr_ext(v: PbrVertIn, @builtin(instance_index) iid: u32) -> PbrExtOut {\n"
"    let use_gpu_cull = (scene.feature_flags & 4u) != 0u;\n"
"    let slot_idx = draw_meta.mesh_offset + iid;\n"
"    let idx = select(slot_idx, visible_indices[slot_idx], use_gpu_cull);\n"
"    let inst = instances[idx];\n"
"    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);\n"
"    var world = model * vec4<f32>(v.pos, 1.0);\n"
"    if ((draw_meta.pbr_flags & 512u) != 0u) {\n"
"        // Gentle world-phased wind sway on canopy & grass vertices\n"
"        let sway_h = max(v.pos.y, 0.0) * 0.065;\n"
"        let ph = scene.time_sec * 1.85 + world.x * 0.32 + world.z * 0.25;\n"
"        world.x += sin(ph) * sway_h;\n"
"        world.z += cos(ph * 0.82 + 1.1) * sway_h * 0.72;\n"
"    }\n"
"    let n0 = inst.m0.xyz / max(dot(inst.m0.xyz, inst.m0.xyz), 1e-6);\n"
"    let n1 = inst.m1.xyz / max(dot(inst.m1.xyz, inst.m1.xyz), 1e-6);\n"
"    let n2 = inst.m2.xyz / max(dot(inst.m2.xyz, inst.m2.xyz), 1e-6);\n"
"    let wn_raw = n0 * v.normal.x + n1 * v.normal.y + n2 * v.normal.z;\n"
"    let wn_l2 = dot(wn_raw, wn_raw);\n"
"    let wn = select(vec3<f32>(0.0, 1.0, 0.0), wn_raw * inverseSqrt(wn_l2), wn_l2 > 1e-8);\n"
"    var out: PbrExtOut;\n"
"    out.clip_pos = scene.view_proj * world;\n"
"    out.world_pos = world.xyz;\n"
"    out.world_n = wn;\n"
"    out.uv = v.uv;\n"
"    out.uv2 = v.uv2;\n"
"    out.vcolor = unpack4x8unorm(v.color);\n"
"    out.inst_color = inst.color_emissive.xyz;\n"
"    out.mat_info = vec4<f32>(inst.color_emissive.w, inst.mat_meta.x, inst.mat_meta.y, inst.mat_meta.z);\n"
"    return out;\n"
"}\n"
"\n"
"fn lava_fbm(p: vec2<f32>) -> f32 {\n"
"    var v = 0.0;\n"
"    var a = 0.52;\n"
"    var q = p;\n"
"    for (var i = 0u; i < 4u; i = i + 1u) {\n"
"        v += a * vnoise2(q);\n"
"        q = vec2<f32>(q.x * 1.62 - q.y * 1.18 + 3.1, q.x * 1.18 + q.y * 1.62 + 1.7);\n"
"        a *= 0.50;\n"
"    }\n"
"    return v;\n"
"}\n"
"fn water_wave_normal(xz: vec2<f32>, t: f32) -> vec3<f32> {\n"
"    let w0 = vnoise2(xz * 0.22 + vec2<f32>(t * 0.18, -t * 0.14)) * 2.2;\n"
"    let p0 = dot(xz, vec2<f32>( 0.62,  0.41)) + t * 1.25 + w0 * 0.45;\n"
"    let p1 = dot(xz, vec2<f32>(-0.48,  0.79)) - t * 1.05 + w0 * 0.35;\n"
"    let p2 = dot(xz, vec2<f32>( 1.35, -0.92)) + t * 1.95 - w0 * 0.30;\n"
"    let p3 = dot(xz, vec2<f32>(-1.75, -1.42)) + t * 2.45 + w0 * 0.25;\n"
"    let p4 = dot(xz, vec2<f32>( 2.90,  2.15)) - t * 3.10;\n"
"    let p5 = dot(xz, vec2<f32>(-3.40,  1.85)) + t * 3.65;\n"
"    let dx = cos(p0) * 0.026 - cos(p1) * 0.022 + cos(p2) * 0.020 - cos(p3) * 0.018 + cos(p4) * 0.015 - cos(p5) * 0.012;\n"
"    let dz = cos(p0) * 0.018 + cos(p1) * 0.028 - cos(p2) * 0.015 - cos(p3) * 0.016 + cos(p4) * 0.012 + cos(p5) * 0.010;\n"
"    return normalize(vec3<f32>(-dx, 1.0, -dz));\n"
"}\n"
"\n"
"@fragment\n"
"fn fs_pbr_ext(in: PbrExtOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {\n"
"    let dpx = dpdx(in.world_pos);\n"
"    let dpy = dpdy(in.world_pos);\n"
"    let uv_scale = select(1.0, draw_meta.uv_scale, draw_meta.uv_scale > 0.001);\n"
"    let uv_tiled = in.uv * uv_scale;\n"
"    let duvx = dpdx(uv_tiled);\n"
"    let duvy = dpdy(uv_tiled);\n"
"    let pf = draw_meta.pbr_flags;\n"
"    let is_terrain  = (pf & 128u) != 0u;\n"
"    let is_water    = (pf & 256u) != 0u;\n"
"    let is_foliage  = (pf & 512u) != 0u;\n"
"    let is_orbital  = (pf & 1024u) != 0u;\n"
"    let is_glass    = (pf & 8u) != 0u;\n"
"    let is_thruster = (pf & 16u) != 0u;\n"
"    let is_metal_fl = (pf & 32u) != 0u;\n"
"    let is_lightmap = (pf & 2048u) != 0u;\n"
"    let is_obsidian = (pf & 4096u) != 0u;\n"
"    let is_unlit_em = (pf & 8192u) != 0u;\n"
"    let is_space    = (scene.feature_flags & 32u) != 0u;\n"
"    let is_studio   = (scene.feature_flags & 64u) != 0u;\n"
"\n"
"    let n_l2 = dot(in.world_n, in.world_n);\n"
"    var N_geom = select(vec3<f32>(0.0, 1.0, 0.0), in.world_n * inverseSqrt(n_l2), n_l2 > 1e-8);\n"
"    if (is_foliage && !is_front) { N_geom = -N_geom; }\n"
"    let v_raw = scene.cam_pos.xyz - in.world_pos;\n"
"    let v_l2 = dot(v_raw, v_raw);\n"
"    let cam_dist = sqrt(max(v_l2, 1e-6));\n"
"    let V = v_raw / cam_dist;\n"
"    let L = normalize(scene.sun_dir_intensity.xyz);\n"
"    let shadow = select(sample_shadow_pcf3x3(in.world_pos, N_geom, L), 1.0, is_studio);\n"
"    let sun_col = select(vec3<f32>(1.15, 0.98, 0.82), vec3<f32>(1.05, 1.02, 0.98), is_studio) * scene.sun_dir_intensity.w;\n"
"\n"
"    // --- Path A: 4-Layer Height-Weighted Splat PBR Terrain + Anti-Tiling Macro Blend ---\n"
"    if (is_terrain) {\n"
"        let l0 = i32(min(draw_meta.pbr_albedo_slot, 79u));\n"
"        let l1 = i32(min(draw_meta.pbr_normal_slot, 79u));\n"
"        let l2 = i32(min(draw_meta.pbr_orm_slot,    79u));\n"
"        let l3 = i32(min(draw_meta.pbr_wear_slot,   79u));\n"
"        let a0 = textureSampleGrad(pbr_albedo_array, pbr_sampler, uv_tiled, l0, duvx, duvy);\n"
"        let a1 = textureSampleGrad(pbr_albedo_array, pbr_sampler, uv_tiled, l1, duvx, duvy);\n"
"        let a2 = textureSampleGrad(pbr_albedo_array, pbr_sampler, uv_tiled, l2, duvx, duvy);\n"
"        let a3 = textureSampleGrad(pbr_albedo_array, pbr_sampler, uv_tiled, l3, duvx, duvy);\n"
"        let n0 = textureSampleGrad(pbr_normal_array, pbr_sampler, uv_tiled, l0, duvx, duvy);\n"
"        let n1 = textureSampleGrad(pbr_normal_array, pbr_sampler, uv_tiled, l1, duvx, duvy);\n"
"        let n2 = textureSampleGrad(pbr_normal_array, pbr_sampler, uv_tiled, l2, duvx, duvy);\n"
"        let n3 = textureSampleGrad(pbr_normal_array, pbr_sampler, uv_tiled, l3, duvx, duvy);\n"
"\n"
"        // Anti-tiling rotated macro octave to break up repetition across plains & outskirts\n"
"        let uv_mac = vec2<f32>(uv_tiled.x * 0.19 - uv_tiled.y * 0.11 + 0.37, uv_tiled.x * 0.11 + uv_tiled.y * 0.19 + 0.21);\n"
"        let dmx = vec2<f32>(duvx.x * 0.19 - duvx.y * 0.11, duvx.x * 0.11 + duvx.y * 0.19);\n"
"        let dmy = vec2<f32>(duvy.x * 0.19 - duvy.y * 0.11, duvy.x * 0.11 + duvy.y * 0.19);\n"
"        let m0 = textureSampleGrad(pbr_albedo_array, pbr_sampler, uv_mac, l0, dmx, dmy).rgb;\n"
"        let m3 = textureSampleGrad(pbr_albedo_array, pbr_sampler, uv_mac, l3, dmx, dmy).rgb;\n"
"\n"
"        // Height-weighted splat blending + steep-slope rock cliff auto-exposure (layer 3)\n"
"        var w = in.vcolor;\n"
"        let cliff = smoothstep(0.18, 0.48, 1.0 - N_geom.y);\n"
"        w.w = max(w.w, cliff * 1.35);\n"
"        let h0 = a0.a * 0.38 + w.x;\n"
"        let h1 = a1.a * 0.38 + w.y;\n"
"        let h2 = a2.a * 0.38 + w.z;\n"
"        let h3 = a3.a * 0.38 + w.w;\n"
"        let hmax = max(max(h0, h1), max(h2, h3)) - 0.22;\n"
"        let bw0 = max(h0 - hmax, 0.001) * (0.04 + w.x);\n"
"        let bw1 = max(h1 - hmax, 0.001) * (0.04 + w.y);\n"
"        let bw2 = max(h2 - hmax, 0.001) * (0.04 + w.z);\n"
"        let bw3 = max(h3 - hmax, 0.001) * (0.04 + w.w);\n"
"        let inv_w = 1.0 / (bw0 + bw1 + bw2 + bw3);\n"
"        let sw0 = bw0 * inv_w; let sw1 = bw1 * inv_w; let sw2 = bw2 * inv_w; let sw3 = bw3 * inv_w;\n"
"\n"
"        let base_tint = select(vec3<f32>(1.0), draw_meta.base_color.xyz, draw_meta.base_color.w > 0.5);\n"
"        var albedo = (a0.rgb * sw0 + a1.rgb * sw1 + a2.rgb * sw2 + a3.rgb * sw3);\n"
"        let macro_col = mix(m0, m3, clamp(sw3 + cliff * 0.5, 0.0, 1.0));\n"
"        let macro_mix = smoothstep(14.0, 96.0, cam_dist) * 0.42 + 0.14;\n"
"        albedo = mix(albedo, albedo * (0.68 + macro_col * 0.68), macro_mix) * base_tint * in.inst_color;\n"
"\n"
"        let n_blend = n0 * sw0 + n1 * sw1 + n2 * sw2 + n3 * sw3;\n"
"        let tn = vec3<f32>(n_blend.x * 2.0 - 1.0, n_blend.y * 2.0 - 1.0, max(n_blend.z * 2.0 - 1.0, 0.12));\n"
"        let N = perturb_normal_cotangent(N_geom, dpx, dpy, duvx, duvy, tn);\n"
"        let rough = clamp(mix(n_blend.a, 0.88, smoothstep(55.0, 190.0, cam_dist) * 0.45), 0.35, 0.98);\n"
"        let ao = clamp(in.uv2.y, 0.45, 1.15);\n"
"        let env_diff = textureSampleLevel(env_pmrem, pbr_clamp_sampler, N, 4.0).rgb;\n"
"        let R = reflect(-V, N);\n"
"        let env_spec = textureSampleLevel(env_pmrem, pbr_clamp_sampler, R, rough * 4.0).rgb;\n"
"        let ndv = clamp(dot(N, V), 0.001, 1.0);\n"
"        let F_t = 0.03 + (max(1.0 - rough, 0.03) - 0.03) * pow(1.0 - ndv, 5.0);\n"
"        var lit = albedo * env_diff * ao * 0.82\n"
"                + brdf_ggx(N, V, L, albedo, 0.02, rough) * sun_col * shadow\n"
"                + env_spec * F_t * 0.25 * ao;\n"
"        if ((scene.feature_flags & 8u) != 0u) {\n"
"            let lc = min(scene.light_count, 128u);\n"
"            for (var li = 0u; li < lc; li = li + 1u) {\n"
"                let pt = lights[li];\n"
"                let to_l = pt.pos_radius.xyz - in.world_pos;\n"
"                let d2 = dot(to_l, to_l);\n"
"                let r = pt.pos_radius.w;\n"
"                if (d2 < r * r) {\n"
"                    let d = sqrt(max(d2, 0.0001));\n"
"                    let ratio = d / r;\n"
"                    let win = max(1.0 - ratio * ratio * ratio * ratio, 0.0);\n"
"                    let att = (win * win) / (d2 + 1.0);\n"
"                    lit += brdf_ggx(N, V, to_l / d, albedo, 0.02, rough) * pt.color_intensity.xyz * (pt.color_intensity.w * att);\n"
"                }\n"
"            }\n"
"        }\n"
"        let fog = 1.0 - exp(-cam_dist * scene.fog_color_density.w);\n"
"        let out_t = mix(lit, scene.fog_color_density.xyz, clamp(fog, 0.0, 0.88));\n"
"        return vec4<f32>(select(vec3<f32>(0.0), clamp(out_t, vec3<f32>(0.0), vec3<f32>(64.0)), out_t == out_t), 1.0);\n"
"    }\n"
"\n"
"    // --- Path B: Reflective Animated Water / Glowing Molten Lava Surface ---\n"
"    if (is_water) {\n"
"        let depth = clamp(in.vcolor.r, 0.0, 1.0);\n"
"        if (draw_meta.emissive_rgb.w > 0.5) {\n"
"            // Molten lava river: 70% dark cooled volcanic obsidian basalt crust plates + 30% sharp crimson-orange-gold magma fissures\n"
"            let flow = vec2<f32>(scene.time_sec * 0.14, -scene.time_sec * 0.09);\n"
"            let uv0 = in.world_pos.xz * 0.14 + flow;\n"
"            let warp = vec2<f32>(lava_fbm(uv0 + vec2<f32>(1.7, 9.2)), lava_fbm(uv0 + vec2<f32>(8.3, 2.8)));\n"
"            let plate_f = lava_fbm(uv0 * 1.45 + warp * 1.55);\n"
"            let fine_f  = lava_fbm(uv0 * 3.80 - warp * 1.25 + flow * 0.6);\n"
"            // Tight contour-line fracture cracks so dark basalt crust dominates and glowing magma veins blaze cleanly between plates!\n"
"            let c_major = 1.0 - smoothstep(0.0, 0.095, abs(plate_f - 0.51));\n"
"            let c_minor = (1.0 - smoothstep(0.0, 0.055, abs(fine_f - 0.50))) * 0.72;\n"
"            let hot_core = (1.0 - smoothstep(0.0, 0.032, abs(plate_f - 0.51))) * smoothstep(0.25, 0.95, depth);\n"
"            let molten = clamp(c_major * 0.92 + c_minor + hot_core * 0.45, 0.0, 1.0) * (0.28 + 0.72 * smoothstep(0.02, 0.42, depth));\n"
"            let crust_n = normalize(vec3<f32>((fine_f - 0.5) * 0.55, 1.0, (plate_f - 0.5) * 0.55));\n"
"            let crust_col = vec3<f32>(0.024, 0.018, 0.018) + vec3<f32>(0.065, 0.020, 0.008) * pow(max(dot(crust_n, L), 0.0), 2.5);\n"
"            let deep_red = vec3<f32>(0.68, 0.045, 0.006);\n"
"            let molten_org = vec3<f32>(1.0, 0.24, 0.015);\n"
"            let hot_gold = vec3<f32>(1.0, 0.78, 0.18);\n"
"            let magma_col = mix(mix(deep_red, molten_org, smoothstep(0.18, 0.62, molten)), hot_gold, smoothstep(0.74, 0.98, molten));\n"
"            let lit_l = mix(crust_col * (0.55 + 0.45 * shadow), magma_col * draw_meta.emissive_rgb.w * 1.15, smoothstep(0.08, 0.82, molten));\n"
"            let fog_l = 1.0 - exp(-cam_dist * scene.fog_color_density.w);\n"
"            let out_l = mix(lit_l, scene.fog_color_density.xyz, clamp(fog_l, 0.0, 0.85));\n"
"            return vec4<f32>(clamp(out_l, vec3<f32>(0.0), vec3<f32>(64.0)), 1.0);\n"
"        }\n"
"        // Physically-based animated lake/river water: multi-octave Gerstner ripples + Schlick Fresnel + PMREM sky reflection + shoreline foam\n"
"        let N = water_wave_normal(in.world_pos.xz, scene.time_sec);\n"
"        let ndv = clamp(dot(N, V), 0.001, 1.0);\n"
"        let R = reflect(-V, N);\n"
"        let env_refl = textureSampleLevel(env_pmrem, pbr_clamp_sampler, vec3<f32>(R.x, max(R.y, 0.06), R.z), 0.14).rgb;\n"
"        let deep_col = select(vec3<f32>(0.015, 0.085, 0.145), draw_meta.base_color.xyz, draw_meta.base_color.w > 0.5);\n"
"        let shallow_col = deep_col * 2.4 + vec3<f32>(0.045, 0.155, 0.145);\n"
"        let water_body = mix(shallow_col, deep_col, smoothstep(0.03, 0.62, depth)) * (0.48 + 0.52 * shadow);\n"
"        let fresnel = clamp(0.04 + 0.82 * pow(1.0 - ndv, 4.2), 0.04, 0.82);\n"
"        let sun_spec = brdf_ggx(N, V, L, vec3<f32>(0.04), 0.0, 0.055) * sun_col * shadow * 2.25;\n"
"        let fn1 = vnoise2(in.world_pos.xz * 0.95 + vec2<f32>(scene.time_sec * 0.45, -scene.time_sec * 0.35));\n"
"        let fn2 = vnoise2(in.world_pos.xz * 2.40 - vec2<f32>(scene.time_sec * 0.60, scene.time_sec * 0.42));\n"
"        let foam = smoothstep(0.16, 0.01, depth) * smoothstep(0.32, 0.78, fn1 * 0.6 + fn2 * 0.4) * 0.68;\n"
"        var lit_w = mix(water_body, env_refl * 1.05, fresnel) + sun_spec;\n"
"        lit_w = mix(lit_w, vec3<f32>(0.88, 0.93, 0.96) * (0.58 + 0.42 * shadow), foam);\n"
"        let fog_w = 1.0 - exp(-cam_dist * scene.fog_color_density.w);\n"
"        let out_w = mix(lit_w, scene.fog_color_density.xyz, clamp(fog_w, 0.0, 0.82));\n"
"        return vec4<f32>(clamp(out_w, vec3<f32>(0.0), vec3<f32>(64.0)), 1.0);\n"
"    }\n"
"\n"
"    // --- Path D: High Orbit 1024px Planet Globes (Clouds, Ocean Glint, Night Cities/Lava, Bruneton Limb) & Curved Low Orbit Horizons ---\n"
"    if (is_orbital) {\n"
"        let a_sl = i32(min(draw_meta.pbr_albedo_slot, 79u));\n"
"        let n_sl = i32(min(draw_meta.pbr_normal_slot, 79u));\n"
"        let c_sl = i32(min(draw_meta.pbr_orm_slot,    79u));\n"
"        let alb_s = textureSampleGrad(pbr_albedo_array, pbr_sampler, uv_tiled, a_sl, duvx, duvy);\n"
"        let srf_s = textureSampleGrad(pbr_normal_array, pbr_sampler, uv_tiled, n_sl, duvx, duvy);\n"
"        let is_low_hor = draw_meta.base_color.w >= 1.5;\n"
"        var N_o = N_geom;\n"
"        if (n_sl > 0) {\n"
"            let tn_o = vec3<f32>(srf_s.x * 2.0 - 1.0, srf_s.y * 2.0 - 1.0, max(srf_s.z * 2.0 - 1.0, 0.14));\n"
"            N_o = perturb_normal_cotangent(N_geom, dpx, dpy, duvx, duvy, tn_o);\n"
"        }\n"
"        let ndl_g = dot(N_geom, L);\n"
"        let ndl = max(dot(N_o, L), 0.0);\n"
"        let ndv = clamp(dot(N_geom, V), 0.001, 1.0);\n"
"        if (is_low_hor) {\n"
"            // Curved Low Orbit Planetary Horizon below battle plane + live cloud shadows + 3D volumetric cloud deck + Bruneton aerial perspective\n"
"            let cov = scene.atmo_mie_clouds.z;\n"
"            let spd = select(1.0, scene.atmo_mie_clouds.w, scene.atmo_mie_clouds.w > 0.001);\n"
"            let det_n = fbm2_cloud(in.world_pos.xz * 0.045);\n"
"            let base_c = alb_s.rgb * in.inst_color * (0.82 + det_n * 0.36);\n"
"            // Cast live moving volumetric cloud shadows down onto the curved terrain!\n"
"            let sh_pos = in.world_pos.xz + L.xz * (26.0 / max(L.y, 0.25));\n"
"            let cld_sh = clamp(cloud_density_at(sh_pos, 0.45, cov, scene.time_sec, spd) * 0.55, 0.0, 0.72);\n"
"            let ocean_m = smoothstep(0.55, 0.92, srf_s.a);\n"
"            let rough_o = mix(0.84, 0.18, ocean_m);\n"
"            let env_d = textureSampleLevel(env_pmrem, pbr_clamp_sampler, N_o, 4.0).rgb;\n"
"            let direct_o = brdf_ggx(N_o, V, L, base_c, 0.02, rough_o) * sun_col * (1.0 - cld_sh);\n"
"            var surf_c = base_c * env_d * 0.52 + direct_o;\n"
"            // Bruneton horizon aerial perspective matching fs_sky seamlessly (ZERO seam at curved rim)!\n"
"            let alt_km = max(scene.atmo_rayleigh.w, 18.0);\n"
"            let mie_d = select(1.15, scene.atmo_mie_clouds.x, scene.atmo_mie_clouds.x > 0.01);\n"
"            let mie_g = select(0.78, scene.atmo_mie_clouds.y, scene.atmo_mie_clouds.y > 0.01);\n"
"            let gnd_a = select(vec3<f32>(0.22, 0.22, 0.20), scene.atmo_ground_tint.xyz, dot(scene.atmo_ground_tint.xyz, vec3<f32>(1.0)) > 0.01);\n"
"            let vdir = -V;\n"
"            let eval_dir = normalize(vec3<f32>(vdir.x, max(vdir.y, -0.082), vdir.z));\n"
"            let limb_glow = exp(-pow((vdir.y + 0.085) * 9.5, 2.0));\n"
"            let limb_col = vec3<f32>(0.36, 0.72, 1.0) * (0.45 + 0.35 * max(dot(vdir, L), 0.0)) * scene.sun_dir_intensity.w * 0.35;\n"
"            let sky_h = eval_bruneton_sky(eval_dir, L, scene.atmo_rayleigh.xyz, alt_km, mie_d, mie_g, gnd_a, scene.sun_dir_intensity.w) + limb_col * limb_glow;\n"
"            let ring_t = clamp(in.uv2.x, 0.0, 1.0);\n"
"            let haze = clamp(1.0 - exp(-cam_dist * 0.0014) + smoothstep(0.62, 0.99, ring_t) * 0.98, 0.0, 1.0);\n"
"            surf_c = mix(surf_c, sky_h, haze);\n"
"            // Raymarch live 3D volumetric cumulus cloud deck floating ABOVE the curved surface & BELOW the starships!\n"
"            if (cov > 0.02) {\n"
"                let c_bot = select(-24.0, scene.atmo_ground_tint.w - 6.0, scene.atmo_ground_tint.w < -4.0);\n"
"                let c_top = c_bot + 12.0;\n"
"                let cld_amb = mix(sky_h * 0.36, vec3<f32>(0.28, 0.44, 0.68), 0.45);\n"
"                let cld = march_cloud_slab(scene.cam_pos.xyz, vdir, c_bot, c_top, cam_dist, L, cov, scene.time_sec, spd, cld_amb, sun_col, in.clip_pos.xy);\n"
"                let c_fade = 1.0 - smoothstep(0.56, 0.94, ring_t);\n"
"                surf_c = mix(surf_c, surf_c * cld.a + cld.rgb, c_fade);\n"
"            }\n"
"            return vec4<f32>(clamp(surf_c, vec3<f32>(0.0), vec3<f32>(64.0)), 1.0);\n"
"        }\n"
"        // High Orbit 3D Planet Globe: authored surface + drifting clouds + cloud parallax shadow + ocean glint + night lights/lava + Bruneton limb!\n"
"        let cld_uv = vec2<f32>(uv_tiled.x + scene.time_sec * 0.0025, uv_tiled.y);\n"
"        let cld_sh_uv = cld_uv - vec2<f32>(0.0045, -0.0025);\n"
"        let cld_s = select(vec4<f32>(0.0), textureSampleGrad(pbr_aux_array, pbr_sampler, cld_uv, c_sl, duvx, duvy), c_sl > 0);\n"
"        let cld_sh_a = select(0.0, textureSampleGrad(pbr_aux_array, pbr_sampler, cld_sh_uv, c_sl, duvx, duvy).a, c_sl > 0);\n"
"        let term = smoothstep(-0.14, 0.22, ndl_g);\n"
"        let ocean_m = smoothstep(0.45, 0.92, srf_s.a);\n"
"        let rough_g = mix(0.86, 0.16, ocean_m);\n"
"        let day_surf = brdf_ggx(N_o, V, L, alb_s.rgb * in.inst_color, 0.02, rough_g) * sun_col * (1.0 - cld_sh_a * 0.58) * (0.25 + 0.75 * term);\n"
"        let amb_surf = alb_s.rgb * in.inst_color * vec3<f32>(0.015, 0.022, 0.036) * (0.35 + 0.65 * term);\n"
"        var p_col = day_surf + amb_surf;\n"
"        // Night-side terminator city lights (glittering golden arteries) or volcanic magma glow (molten lava rivers)\n"
"        if (draw_meta.emissive_rgb.w > 0.05) {\n"
"            let night_m = smoothstep(0.14, -0.26, ndl_g);\n"
"            let is_lava_world = draw_meta.emissive_rgb.x > 0.8 && draw_meta.emissive_rgb.y < 0.40;\n"
"            if (is_lava_world) {\n"
"                let lava_mask = smoothstep(0.16, 0.52, alb_s.r - alb_s.b * 0.55);\n"
"                p_col += draw_meta.emissive_rgb.xyz * draw_meta.emissive_rgb.w * (0.35 + 0.65 * night_m) * lava_mask * 1.15;\n"
"            } else {\n"
"                let alb_lum = dot(alb_s.rgb, vec3<f32>(0.30, 0.59, 0.11));\n"
"                let city_hubs = smoothstep(0.20, 0.56, alb_lum);\n"
"                let grid_a = vnoise2(uv_tiled * vec2<f32>(260.0, 130.0));\n"
"                let grid_b = vnoise2(uv_tiled * vec2<f32>(740.0, 370.0));\n"
"                let sparkle = pow(smoothstep(0.46, 0.86, grid_a * 0.45 + grid_b * 0.55), 1.85);\n"
"                let arteries = smoothstep(0.32, 0.68, city_hubs) * (0.18 + 0.82 * sparkle);\n"
"                p_col += draw_meta.emissive_rgb.xyz * (draw_meta.emissive_rgb.w * 0.88) * night_m * arteries * (1.0 - cld_s.a * 0.55);\n"
"            }\n"
"        }\n"
"        // Composite drifting sunlit atmospheric cloud layer over surface\n"
"        let cld_lit = cld_s.rgb * (sun_col * 0.34 * max(ndl_g, 0.0) * (0.2 + 0.8 * term) + vec3<f32>(0.022, 0.028, 0.042));\n"
"        p_col = mix(p_col, cld_lit, clamp(cld_s.a * 0.88, 0.0, 0.92));\n"
"        // Physical Bruneton Rayleigh/Mie Fresnel atmospheric limb halo + golden sunset terminator scatter!\n"
"        let limb_hue = select(vec3<f32>(0.36, 0.68, 1.0), draw_meta.base_color.xyz, draw_meta.base_color.w > 0.5);\n"
"        let fres_limb = pow(1.0 - ndv, 3.2);\n"
"        let term_band = exp(-ndl_g * ndl_g * 14.0) * fres_limb;\n"
"        let day_limb = fres_limb * smoothstep(-0.24, 0.38, ndl_g);\n"
"        p_col += limb_hue * day_limb * (0.65 + 0.35 * scene.sun_dir_intensity.w * 0.45);\n"
"        p_col += vec3<f32>(1.0, 0.46, 0.16) * term_band * 0.55;\n"
"        return vec4<f32>(clamp(p_col, vec3<f32>(0.0), vec3<f32>(64.0)), 1.0);\n"
"    }\n"
"\n"
"    // --- Path C: 1024px PBR Units, Architecture, Command Bridge Interior (UV2 GI Lightmaps) & Wind-Swayed Foliage ---\n"
"    let a_slot = min(draw_meta.pbr_albedo_slot, 79u);\n"
"    let n_slot = min(draw_meta.pbr_normal_slot, 79u);\n"
"    let o_slot = min(draw_meta.pbr_orm_slot, 79u);\n"
"    let w_slot = min(draw_meta.pbr_wear_slot, 79u);\n"
"    let tex_albedo = textureSampleGrad(pbr_albedo_array, pbr_sampler, uv_tiled, i32(a_slot), duvx, duvy);\n"
"    let tex_normal = textureSampleGrad(pbr_normal_array, pbr_sampler, uv_tiled, i32(n_slot), duvx, duvy);\n"
"    let tex_orm    = textureSampleGrad(pbr_aux_array, pbr_sampler, uv_tiled, i32(o_slot), duvx, duvy);\n"
"    let duv2x = dpdx(in.uv2);\n"
"    let duv2y = dpdy(in.uv2);\n"
"    let tex_wear   = textureSampleGrad(pbr_aux_array, pbr_clamp_sampler, in.uv2, i32(w_slot), duv2x, duv2y);\n"
"\n"
"    if (is_unlit_em) {\n"
"        let em_base = select(vec3<f32>(1.0), tex_albedo.rgb, a_slot > 0u);\n"
"        let em_hdr = em_base * draw_meta.emissive_rgb.xyz * max(draw_meta.emissive_rgb.w, 1.0);\n"
"        return vec4<f32>(clamp(em_hdr, vec3<f32>(0.0), vec3<f32>(24.0)), 1.0);\n"
"    }\n"
"\n"
"    if (is_foliage && a_slot > 0u && tex_albedo.a < 0.34) { discard; }\n"
"\n"
"    // Material base color, metallic, roughness\n"
"    let base_tint = select(vec3<f32>(1.0), draw_meta.base_color.xyz, draw_meta.base_color.w > 0.5);\n"
"    var albedo = tex_albedo.rgb * base_tint * in.inst_color;\n"
"    var metallic = clamp(select(in.mat_info.y, draw_meta.metallic_override, draw_meta.metallic_override >= 0.0), 0.0, 1.0);\n"
"    var rough = clamp(select(in.mat_info.z, draw_meta.roughness_override, draw_meta.roughness_override >= 0.0), 0.05, 0.98);\n"
"    var ao = 1.0;\n"
"\n"
"    // Normal perturbation from 1024px mipmapped sw-pbr normal+gloss sheet\n"
"    var N = N_geom;\n"
"    if (n_slot > 0u && !is_glass && !is_thruster) {\n"
"        let tn = vec3<f32>(tex_normal.x * 2.0 - 1.0, tex_normal.y * 2.0 - 1.0, max(tex_normal.z * 2.0 - 1.0, 0.08));\n"
"        N = perturb_normal_cotangent(N_geom, dpx, dpy, duvx, duvy, tn);\n"
"    }\n"
"\n"
"    // ORM map (R=AO, G=Roughness micro-detail, B=Metallic micro-detail) — modulates around authored values\n"
"    if ((pf & 4u) != 0u && o_slot > 0u && !is_thruster && !is_foliage) {\n"
"        ao *= mix(0.55, 1.0, tex_orm.r);\n"
"        rough = clamp(rough + (tex_orm.g - 0.5) * 0.28, 0.08, 0.98);\n"
"        metallic = clamp(metallic + (tex_orm.b - 0.5) * 0.14 * step(0.05, metallic), 0.0, 1.0);\n"
"    }\n"
"\n"
"    // Exact Universal UNIT_WEAR equation (R=BVH AO, G=panel shade/soot, B=chipped edge wear)\n"
"    if ((pf & 2u) != 0u && w_slot > 0u && !is_glass && !is_thruster) {\n"
"        let uWearAo = clamp(tex_wear.r, 0.0, 1.0);\n"
"        let uWearChip = clamp(tex_wear.b, 0.0, 1.0);\n"
"        let uWearSoot = clamp((0.46 - tex_wear.g) * 2.4, 0.0, 1.0);\n"
"        let uWearMod = clamp(0.42 + tex_wear.g * 1.16, 0.34, 1.24) * mix(0.28, 1.0, uWearAo);\n"
"        albedo *= uWearMod;\n"
"        albedo = mix(albedo, vec3<f32>(0.22, 0.24, 0.28), uWearChip * 0.72);\n"
"        metallic = mix(metallic, 0.74, uWearChip * 0.65);\n"
"        rough = clamp(mix(rough, 0.34, uWearChip * 0.55) + uWearSoot * 0.14, 0.08, 0.98);\n"
"        ao *= mix(0.42, 1.0, uWearAo);\n"
"    } else if ((pf & 1u) != 0u && !is_glass && !is_thruster) {\n"
"        // Per-vertex BVH ambient occlusion / leaf tint / weathering (COLOR_0)\n"
"        albedo *= in.vcolor.rgb;\n"
"        ao *= clamp(dot(in.vcolor.rgb, vec3<f32>(0.3333)), 0.35, 1.0);\n"
"    }\n"
"\n"
"    if (is_glass) {\n"
"        rough = min(rough, 0.12);\n"
"        metallic = max(metallic, 0.12);\n"
"    }\n"
"\n"
"    let ndv = clamp(dot(N, V), 0.001, 1.0);\n"
"    let R = reflect(-V, N);\n"
"    // True pre-filtered GGX PMREM cubemap specular reflection & diffuse irradiance!\n"
"    let env_spec = textureSampleLevel(env_pmrem, pbr_clamp_sampler, R, rough * 4.0).rgb;\n"
"    let env_diff = textureSampleLevel(env_pmrem, pbr_clamp_sampler, N, 4.0).rgb;\n"
"    let F0 = mix(vec3<f32>(0.04), albedo, metallic);\n"
"    let F_ibl = F0 + (max(vec3<f32>(1.0 - rough), F0) - F0) * pow(1.0 - ndv, 5.0);\n"
"    let ibl_gain = select(select(0.26, 0.72, is_metal_fl || metallic > 0.55), 0.96, is_glass) * (1.0 - rough * 0.52);\n"
"\n"
"    // Sun key + opposing bounce fill + PMREM diffuse irradiance + pre-filtered GGX IBL\n"
"    let fill_dir = normalize(vec3<f32>(-L.x, max(-L.y, 0.28), -L.z));\n"
"    let fill_col = select(select(vec3<f32>(0.34, 0.28, 0.22), vec3<f32>(0.24, 0.34, 0.52), is_space), vec3<f32>(0.44, 0.48, 0.56), is_studio);\n"
"    let diff_ibl_scale = select(0.76, 0.58, is_studio);\n"
"\n"
"    var lit = albedo * env_diff * diff_ibl_scale * ao * (1.0 - metallic * 0.58)\n"
"            + brdf_ggx(N, V, L, albedo, metallic, rough) * sun_col * shadow\n"
"            + brdf_ggx(N, V, fill_dir, albedo, metallic, rough) * fill_col * ao\n"
"            + env_spec * F_ibl * ibl_gain * ao;\n"
"\n"
"    if (is_foliage) {\n"
"        // Sun-backlit foliage subsurface translucency\n"
"        let back = pow(max(dot(V, -L), 0.0), 3.0) * 0.55 + 0.14;\n"
"        lit += albedo * sun_col * back * (0.42 + 0.58 * shadow) * 0.48;\n"
"    }\n"
"\n"
"    // Dynamic point lights (up to 128)\n"
"    if ((scene.feature_flags & 8u) != 0u && !is_studio) {\n"
"        let lc = min(scene.light_count, 128u);\n"
"        for (var li = 0u; li < lc; li = li + 1u) {\n"
"            let pt = lights[li];\n"
"            let to_l = pt.pos_radius.xyz - in.world_pos;\n"
"            let d2 = dot(to_l, to_l);\n"
"            let r = pt.pos_radius.w;\n"
"            if (d2 < r * r) {\n"
"                let d = sqrt(max(d2, 0.0001));\n"
"                let ratio = d / r;\n"
"                let win = max(1.0 - ratio * ratio * ratio * ratio, 0.0);\n"
"                let att = (win * win) / (d2 + 1.0);\n"
"                lit += brdf_ggx(N, V, to_l / d, albedo, metallic, rough) * pt.color_intensity.xyz * (pt.color_intensity.w * att);\n"
"            }\n"
"        }\n"
"    }\n"
"\n"
"    // Material & Thruster HDR Emissive (matches Universal UNIT_THRUSTER hot white-core plasma)\n"
"    if (is_lightmap) {\n"
"        // Command bridge interior: UV2 baked GI lightmap + glossy obsidian walkway Fresnel!\n"
"        let lm_raw = select(vec3<f32>(0.18, 0.22, 0.28), tex_wear.rgb, w_slot > 0u);\n"
"        let lm_lin = pow(max(lm_raw, vec3<f32>(0.002)), vec3<f32>(2.1));\n"
"        let lm_gain = select(1.48, 0.92, is_obsidian);\n"
"        var b_lit = albedo * (lm_lin * lm_gain + vec3<f32>(0.012, 0.017, 0.026));\n"
"        b_lit += brdf_ggx(N, V, normalize(vec3<f32>(0.0, 0.85, -0.52)), albedo, metallic, rough) * vec3<f32>(0.36, 0.44, 0.56);\n"
"        b_lit += env_spec * F_ibl * select(0.28, 0.65, is_obsidian);\n"
"        if (is_obsidian) {\n"
"            let seam_x = smoothstep(0.008, 0.024, abs(fract(in.world_pos.x * 1.05 + 0.5) - 0.5));\n"
"            let seam_z = smoothstep(0.006, 0.020, abs(fract(in.world_pos.z * 0.82) - 0.5));\n"
"            let panel_m = 0.78 + 0.22 * seam_x * seam_z;\n"
"            let fres_f = mix(0.22, 1.0, pow(1.0 - ndv, 2.6));\n"
"            let strip_glint = exp(-pow(in.world_pos.x * 1.15, 2.0)) * smoothstep(5.5, -3.5, in.world_pos.z);\n"
"            let vp_refl = vec3<f32>(0.38, 0.56, 0.78) * strip_glint * fres_f * 0.48;\n"
"            let ceil_band = pow(0.5 + 0.5 * cos(in.world_pos.z * 1.75 + 0.4), 6.0) * exp(-pow(in.world_pos.x * 0.95, 2.0));\n"
"            let ceil_refl = vec3<f32>(0.72, 0.84, 1.0) * ceil_band * fres_f * 0.42;\n"
"            b_lit = b_lit * panel_m + (vp_refl + ceil_refl) * panel_m;\n"
"        }\n"
"        if ((scene.feature_flags & 8u) != 0u) {\n"
"            let lc_b = min(scene.light_count, 32u);\n"
"            for (var li = 0u; li < lc_b; li = li + 1u) {\n"
"                let pt = lights[li];\n"
"                let to_l = pt.pos_radius.xyz - in.world_pos;\n"
"                let d2 = dot(to_l, to_l);\n"
"                let r = pt.pos_radius.w;\n"
"                if (d2 < r * r) {\n"
"                    let d = sqrt(max(d2, 0.0001));\n"
"                    let ratio = d / r;\n"
"                    let win = max(1.0 - ratio * ratio * ratio * ratio, 0.0);\n"
"                    let att = (win * win) / (d2 + 0.65);\n"
"                    b_lit += brdf_ggx(N, V, to_l / d, albedo, metallic, rough) * pt.color_intensity.xyz * (pt.color_intensity.w * att);\n"
"                }\n"
"            }\n"
"        }\n"
"        b_lit += draw_meta.emissive_rgb.xyz * draw_meta.emissive_rgb.w;\n"
"        return vec4<f32>(clamp(b_lit, vec3<f32>(0.0), vec3<f32>(24.0)), 1.0);\n"
"    }\n"
"    var em_term = draw_meta.emissive_rgb.xyz * draw_meta.emissive_rgb.w + in.inst_color * (in.mat_info.x * 2.4);\n"
"    if (is_thruster) {\n"
"        let thrust_core = pow(ndv, 2.2) * 0.48;\n"
"        let thrust_peak = max(em_term.r, max(em_term.g, em_term.b));\n"
"        em_term = mix(em_term, vec3<f32>(1.0, 0.96, 0.90) * thrust_peak, thrust_core) * 2.2;\n"
"    }\n"
"    lit += em_term;\n"
"\n"
"    // Exponential aerial perspective fog (disabled in studio comparison mode)\n"
"    var final_hdr = lit;\n"
"    if (!is_studio) {\n"
"        let fog = 1.0 - exp(-cam_dist * scene.fog_color_density.w);\n"
"        final_hdr = mix(lit, scene.fog_color_density.xyz, clamp(fog, 0.0, 0.85));\n"
"    }\n"
"    let safe_hdr = select(vec3<f32>(0.0), clamp(final_hdr, vec3<f32>(0.0), vec3<f32>(64.0)), final_hdr == final_hdr);\n"
"    return vec4<f32>(safe_hdr, 1.0);\n"
"}\n";

// 2b. Unified 3-Cascade CSM Shadow Depth Vertex Passes (rigid + GPU-skinned + extended PBR/wind-foliage)
static const char *k_wgsl_shadow_skin =
"struct ShadowPass {\n"
"    light_vp: mat4x4<f32>,\n"
"    time_sec: vec4<f32>,\n"
"};\n"
"struct InstanceData {\n"
"    m0: vec4<f32>,\n"
"    m1: vec4<f32>,\n"
"    m2: vec4<f32>,\n"
"    m3: vec4<f32>,\n"
"    color_emissive: vec4<f32>,\n"
"    mat_meta: vec4<f32>,\n"
"};\n"
"struct VertIn {\n"
"    @location(0) pos: vec3<f32>,\n"
"    @location(1) normal: vec3<f32>,\n"
"    @location(2) uv: vec2<f32>,\n"
"};\n"
"struct SkinnedVertIn {\n"
"    @location(0) pos: vec3<f32>,\n"
"    @location(1) normal: vec3<f32>,\n"
"    @location(2) uv: vec2<f32>,\n"
"    @location(3) joints: vec4<u32>,\n"
"    @location(4) weights: vec4<f32>,\n"
"};\n"
"struct PbrVertIn {\n"
"    @location(0) pos: vec3<f32>,\n"
"    @location(1) normal: vec3<f32>,\n"
"    @location(2) uv: vec2<f32>,\n"
"    @location(3) uv2: vec2<f32>,\n"
"    @location(4) color: u32,\n"
"    @location(5) pad: u32,\n"
"};\n"
"struct DrawMeta {\n"
"    mesh_offset: u32,\n"
"    mesh_id: u32,\n"
"    skin_base: u32,\n"
"    pbr_flags: u32,\n"
"    pbr_albedo_slot: u32,\n"
"    pbr_normal_slot: u32,\n"
"    pbr_orm_slot: u32,\n"
"    pbr_wear_slot: u32,\n"
"    uv_scale: f32,\n"
"    metallic_override: f32,\n"
"    roughness_override: f32,\n"
"    pad_m0: f32,\n"
"    base_color: vec4<f32>,\n"
"    emissive_rgb: vec4<f32>,\n"
"};\n"
"@group(0) @binding(0) var<uniform> sh_cam: ShadowPass;\n"
"@group(0) @binding(1) var<storage, read> instances: array<InstanceData>;\n"
"@group(0) @binding(2) var<storage, read> skin_mats: array<mat4x4<f32>>;\n"
"@group(1) @binding(0) var<uniform> draw_meta: DrawMeta;\n"
"@vertex\n"
"fn vs_shadow(v: VertIn, @builtin(instance_index) iid: u32) -> @builtin(position) vec4<f32> {\n"
"    let inst = instances[draw_meta.mesh_offset + iid];\n"
"    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);\n"
"    let world = model * vec4<f32>(v.pos, 1.0);\n"
"    return sh_cam.light_vp * world;\n"
"}\n"
"@vertex\n"
"fn vs_shadow_skinned(v: SkinnedVertIn, @builtin(instance_index) iid: u32) -> @builtin(position) vec4<f32> {\n"
"    let inst = instances[draw_meta.mesh_offset + iid];\n"
"    let sb = draw_meta.skin_base;\n"
"    let j0 = sb + min(v.joints.x, 127u);\n"
"    let j1 = sb + min(v.joints.y, 127u);\n"
"    let j2 = sb + min(v.joints.z, 127u);\n"
"    let j3 = sb + min(v.joints.w, 127u);\n"
"    let skin_m = skin_mats[j0] * v.weights.x + skin_mats[j1] * v.weights.y + skin_mats[j2] * v.weights.z + skin_mats[j3] * v.weights.w;\n"
"    let local_p = (skin_m * vec4<f32>(v.pos, 1.0)).xyz;\n"
"    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);\n"
"    let world = model * vec4<f32>(local_p, 1.0);\n"
"    return sh_cam.light_vp * world;\n"
"}\n"
"@vertex\n"
"fn vs_shadow_pbr(v: PbrVertIn, @builtin(instance_index) iid: u32) -> @builtin(position) vec4<f32> {\n"
"    let inst = instances[draw_meta.mesh_offset + iid];\n"
"    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);\n"
"    var world = model * vec4<f32>(v.pos, 1.0);\n"
"    if ((draw_meta.pbr_flags & 512u) != 0u) {\n"
"        let sway_h = max(v.pos.y, 0.0) * 0.065;\n"
"        let ph = sh_cam.time_sec.x * 1.85 + world.x * 0.32 + world.z * 0.25;\n"
"        world.x += sin(ph) * sway_h;\n"
"        world.z += cos(ph * 0.82 + 1.1) * sway_h * 0.72;\n"
"    }\n"
"    return sh_cam.light_vp * world;\n"
"}\n";

// 2c. WGSL Compute Pre-Filtered Radiance Environment IBL (64x64x6 x 5-Mip Rgba16Float PMREM Cubemap)
static const char *k_wgsl_pmrem =
"struct PmremParams {\n"
"    sun_dir_intensity: vec4<f32>,\n"
"    fog_color_mode: vec4<f32>,\n"
"    mip_params: vec4<f32>,\n"
"    atmo_rayleigh: vec4<f32>,\n"
"    atmo_mie_clouds: vec4<f32>,\n"
"    atmo_ground_tint: vec4<f32>,\n"
"};\n"
"@group(0) @binding(0) var<uniform> pp: PmremParams;\n"
"@group(0) @binding(1) var dst_cube: texture_storage_2d_array<rgba16float, write>;\n"
"\n"
"fn cube_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {\n"
"    let s = uv.x * 2.0 - 1.0;\n"
"    let t = 1.0 - uv.y * 2.0;\n"
"    if (face == 0u) { return normalize(vec3<f32>( 1.0,    t,   -s)); }\n"
"    if (face == 1u) { return normalize(vec3<f32>(-1.0,    t,    s)); }\n"
"    if (face == 2u) { return normalize(vec3<f32>(   s,  1.0,   -t)); }\n"
"    if (face == 3u) { return normalize(vec3<f32>(   s, -1.0,    t)); }\n"
"    if (face == 4u) { return normalize(vec3<f32>(   s,    t,  1.0)); }\n"
"    return normalize(vec3<f32>(-s, t, -1.0));\n"
"}\n"
"fn pmrem_ray_sphere(ro: vec3<f32>, rd: vec3<f32>, rad: f32) -> vec2<f32> {\n"
"    let b = dot(ro, rd);\n"
"    let c = dot(ro, ro) - rad * rad;\n"
"    let d = b * b - c;\n"
"    if (d < 0.0) { return vec2<f32>(-1.0, -1.0); }\n"
"    let s = sqrt(d);\n"
"    return vec2<f32>(-b - s, -b + s);\n"
"}\n"
"fn eval_sky_radiance(d: vec3<f32>) -> vec3<f32> {\n"
"    let sun = normalize(pp.sun_dir_intensity.xyz);\n"
"    let fog = pp.fog_color_mode.xyz;\n"
"    let mode = pp.fog_color_mode.w;\n"
"    let h = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);\n"
"    let sdot = max(dot(d, sun), 0.0);\n"
"    if (mode > 2.5) {\n"
"        // Bruneton physically-based planetary atmosphere IBL (Land mode=3, Low Orbit mode=4)\n"
"        let is_lo = mode > 3.5;\n"
"        let gnd_a = select(vec3<f32>(0.22, 0.22, 0.20), pp.atmo_ground_tint.xyz, dot(pp.atmo_ground_tint.xyz, vec3<f32>(1.0)) > 0.01);\n"
"        if (d.y < -0.04) {\n"
"            let g_bounce = mix(gnd_a * 0.72, fog * 0.65, 0.35) * (0.45 + 0.55 * max(sun.y, 0.1)) * pp.sun_dir_intensity.w * 0.42;\n"
"            return select(g_bounce, mix(g_bounce, vec3<f32>(0.55, 0.62, 0.72), pp.atmo_mie_clouds.z * 0.45), is_lo);\n"
"        }\n"
"        let R_bot = 6360.0;\n"
"        let R_top = 6420.0;\n"
"        let beta_r = select(vec3<f32>(5.802, 13.558, 33.1), pp.atmo_rayleigh.xyz, dot(pp.atmo_rayleigh.xyz, vec3<f32>(1.0)) > 0.1) * 0.001;\n"
"        let mie_d = select(1.15, pp.atmo_mie_clouds.x, pp.atmo_mie_clouds.x > 0.01);\n"
"        let ms = mie_d * 0.003996;\n"
"        let me = mie_d * 0.004440;\n"
"        let alt = select(max(pp.atmo_rayleigh.w, 0.05), max(pp.atmo_rayleigh.w, 14.0), is_lo);\n"
"        let ro = vec3<f32>(0.0, R_bot + alt, 0.0);\n"
"        let rd = normalize(vec3<f32>(d.x, max(d.y, 0.015), d.z));\n"
"        let ht = pmrem_ray_sphere(ro, rd, R_top);\n"
"        var sr_acc = vec3<f32>(0.0); var sm_acc = vec3<f32>(0.0);\n"
"        var or_acc = 0.0; var om_acc = 0.0;\n"
"        let ds = ht.y * 0.25;\n"
"        for (var i = 0u; i < 4u; i = i + 1u) {\n"
"            let p = ro + rd * ((f32(i) + 0.5) * ds);\n"
"            let hk = max(length(p) - R_bot, 0.0);\n"
"            let dr = exp(-hk / 8.0); let dm = exp(-hk / 1.2);\n"
"            or_acc += dr * ds; om_acc += dm * ds;\n"
"            let sh = pmrem_ray_sphere(p, sun, R_top);\n"
"            let s_opt = exp(-hk / 8.0) * sh.y * 0.42;\n"
"            let m_opt = exp(-hk / 1.2) * sh.y * 0.22;\n"
"            let att = exp(-(beta_r * (or_acc + s_opt) + vec3<f32>(me) * (om_acc + m_opt)));\n"
"            sr_acc += att * dr * ds;\n"
"            sm_acc += att * dm * ds;\n"
"        }\n"
"        let mu = clamp(dot(rd, sun), -1.0, 1.0);\n"
"        let ph_r = (3.0 / (16.0 * 3.14159265)) * (1.0 + mu * mu);\n"
"        let ph_m = 0.14 + pow(max(mu, 0.0), 8.0) * 1.15;\n"
"        var sky = (sr_acc * beta_r * ph_r + sm_acc * vec3<f32>(ms) * ph_m) * (pp.sun_dir_intensity.w * 4.2);\n"
"        sky += normalize(beta_r + vec3<f32>(0.001)) * 0.22 * smoothstep(-0.1, 0.25, sun.y);\n"
"        // Add subtle cloud brightness lift into PMREM so water & hulls catch sunlit cloud bounce!\n"
"        sky = mix(sky, vec3<f32>(0.82, 0.85, 0.90) * (0.35 + 0.25 * pp.sun_dir_intensity.w), pp.atmo_mie_clouds.z * 0.24 * smoothstep(0.05, 0.45, rd.y));\n"
"        return clamp(sky, vec3<f32>(0.02), vec3<f32>(8.0));\n"
"    }\n"
"    if (mode > 1.5) {\n"
"        // Studio neutral softbox dome\n"
"        let dome = mix(vec3<f32>(0.42, 0.44, 0.48), vec3<f32>(0.92, 0.96, 1.04), smoothstep(0.08, 0.92, h));\n"
"        let key = vec3<f32>(1.45, 1.40, 1.32) * pow(sdot, 18.0);\n"
"        return dome + key;\n"
"    }\n"
"    if (mode > 0.5) {\n"
"        // Deep space cosmic nebula + key star radiance\n"
"        let band = exp(-abs(d.y * 1.8 + d.x * 0.5) * 3.0);\n"
"        let neb = mix(vec3<f32>(0.05, 0.08, 0.16), vec3<f32>(0.20, 0.28, 0.44), h) + vec3<f32>(0.10, 0.14, 0.22) * band;\n"
"        let star = vec3<f32>(1.85, 1.65, 1.38) * pow(sdot, 24.0);\n"
"        return neb + star;\n"
"    }\n"
"    // Physical planetary sky + sunlit horizon haze + ground albedo bounce (matches fs_sky!)\n"
"    let fog_lum = dot(fog, vec3<f32>(0.299, 0.587, 0.114));\n"
"    let day_t = smoothstep(0.14, 0.52, fog_lum);\n"
"    let zenith = mix(vec3<f32>(0.06, 0.05, 0.07), vec3<f32>(0.11, 0.30, 0.68), day_t);\n"
"    let horiz = clamp(fog * mix(1.30, 1.08, day_t) + vec3<f32>(0.08, 0.09, 0.11) * day_t, vec3<f32>(0.04), vec3<f32>(1.45));\n"
"    let sky = mix(horiz, zenith, pow(clamp(d.y, 0.0, 1.0), 0.55));\n"
"    let gnd = mix(fog * 0.48, vec3<f32>(0.16, 0.14, 0.11), 0.35) * (0.65 + 0.35 * clamp(-d.y, 0.0, 1.0));\n"
"    let env = mix(gnd, sky, smoothstep(-0.08, 0.10, d.y));\n"
"    let mie = vec3<f32>(1.40, 1.15, 0.82) * (pow(sdot, 9.0) * 0.48 + pow(sdot, 96.0) * 2.2);\n"
"    return env + mie;\n"
"}\n"
"\n"
"@compute @workgroup_size(8, 8, 1)\n"
"fn cs_bake_pmrem(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
"    let dim = u32(pp.mip_params.x + 0.5);\n"
"    let face = gid.z;\n"
"    if (gid.x >= dim || gid.y >= dim || face >= 6u) { return; }\n"
"    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) / f32(dim);\n"
"    let N = cube_dir(face, uv);\n"
"    let rough = clamp(pp.mip_params.y, 0.02, 1.0);\n"
"    let up_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(N.y) < 0.95);\n"
"    let T = normalize(cross(up_ref, N));\n"
"    let B = cross(N, T);\n"
"    let a = rough * rough;\n"
"    var acc = vec3<f32>(0.0);\n"
"    var wsum = 0.0;\n"
"    for (var i = 0u; i < 24u; i = i + 1u) {\n"
"        let fi = (f32(i) + 0.5) / 24.0;\n"
"        let phi = f32(i) * 2.39996323;\n"
"        let cos_t = sqrt((1.0 - fi) / (1.0 + (a * a - 1.0) * fi));\n"
"        let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));\n"
"        let H = T * (cos(phi) * sin_t) + B * (sin(phi) * sin_t) + N * cos_t;\n"
"        let L = normalize(2.0 * dot(N, H) * H - N);\n"
"        let ndl = max(dot(N, L), 0.0);\n"
"        if (ndl > 0.0) {\n"
"            acc += eval_sky_radiance(L) * ndl;\n"
"            wsum += ndl;\n"
"        }\n"
"    }\n"
"    let col = select(eval_sky_radiance(N), acc / max(wsum, 0.001), rough > 0.06);\n"
"    textureStore(dst_cube, vec2<i32>(i32(gid.x), i32(gid.y)), i32(face), vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(32.0)), 1.0));\n"
"}\n";

// 3. WGSL Compute Karis-Weighted HDR Bloom Downsample + Tent Upsample
static const char *k_wgsl_bloom =
"struct BloomParams {\n"
"    inv_src_w: f32,\n"
"    inv_src_h: f32,\n"
"    threshold: f32,\n"
"    knee: f32,\n"
"    dst_w: u32,\n"
"    dst_h: u32,\n"
"    mode: u32,\n"
"    pad: u32,\n"
"};\n"
"@group(0) @binding(0) var<uniform> bp: BloomParams;\n"
"@group(0) @binding(1) var src_tex: texture_2d<f32>;\n"
"@group(0) @binding(2) var add_tex: texture_2d<f32>;\n"
"@group(0) @binding(3) var lin_samp: sampler;\n"
"@group(0) @binding(4) var dst_tex: texture_storage_2d<rgba16float, write>;\n"
"\n"
"fn soft_threshold(c_in: vec3<f32>, th: f32, knee: f32) -> vec3<f32> {\n"
"    let c = select(vec3<f32>(0.0), clamp(c_in, vec3<f32>(0.0), vec3<f32>(64.0)), c_in == c_in);\n"
"    let br = max(c.r, max(c.g, c.b));\n"
"    let rq = clamp(br - th + knee, 0.0, 2.0 * knee);\n"
"    let soft = (rq * rq) / max(4.0 * knee, 0.0001);\n"
"    let contrib = max(soft, br - th) / max(br, 0.0001);\n"
"    return c * max(contrib, 0.0);\n"
"}\n"
"\n"
"fn karis_weight(c: vec3<f32>) -> f32 {\n"
"    let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));\n"
"    return 1.0 / (1.0 + l);\n"
"}\n"
"\n"
"@compute @workgroup_size(8, 8)\n"
"fn cs_bloom(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
"    if (gid.x >= bp.dst_w || gid.y >= bp.dst_h) { return; }\n"
"    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) / vec2<f32>(f32(bp.dst_w), f32(bp.dst_h));\n"
"    let dx = bp.inv_src_w;\n"
"    let dy = bp.inv_src_h;\n"
"    var out_col = vec3<f32>(0.0);\n"
"\n"
"    if (bp.mode == 0u) {\n"
"        // Mode 0: Karis-weighted 5-tap threshold downsample (suppresses specular fireflies)\n"
"        let c0 = soft_threshold(textureSampleLevel(src_tex, lin_samp, uv, 0.0).rgb, bp.threshold, bp.knee);\n"
"        let c1 = soft_threshold(textureSampleLevel(src_tex, lin_samp, uv + vec2<f32>(-dx, -dy), 0.0).rgb, bp.threshold, bp.knee);\n"
"        let c2 = soft_threshold(textureSampleLevel(src_tex, lin_samp, uv + vec2<f32>( dx, -dy), 0.0).rgb, bp.threshold, bp.knee);\n"
"        let c3 = soft_threshold(textureSampleLevel(src_tex, lin_samp, uv + vec2<f32>(-dx,  dy), 0.0).rgb, bp.threshold, bp.knee);\n"
"        let c4 = soft_threshold(textureSampleLevel(src_tex, lin_samp, uv + vec2<f32>( dx,  dy), 0.0).rgb, bp.threshold, bp.knee);\n"
"        let w0 = karis_weight(c0) * 0.5;\n"
"        let w1 = karis_weight(c1) * 0.125;\n"
"        let w2 = karis_weight(c2) * 0.125;\n"
"        let w3 = karis_weight(c3) * 0.125;\n"
"        let w4 = karis_weight(c4) * 0.125;\n"
"        out_col = (c0*w0 + c1*w1 + c2*w2 + c3*w3 + c4*w4) / max(w0+w1+w2+w3+w4, 0.0001);\n"
"    } else if (bp.mode == 1u) {\n"
"        // Mode 1: Smooth Kawase 5-tap downsample\n"
"        let c0 = textureSampleLevel(src_tex, lin_samp, uv, 0.0).rgb;\n"
"        let c1 = textureSampleLevel(src_tex, lin_samp, uv + vec2<f32>(-dx, -dy), 0.0).rgb;\n"
"        let c2 = textureSampleLevel(src_tex, lin_samp, uv + vec2<f32>( dx, -dy), 0.0).rgb;\n"
"        let c3 = textureSampleLevel(src_tex, lin_samp, uv + vec2<f32>(-dx,  dy), 0.0).rgb;\n"
"        let c4 = textureSampleLevel(src_tex, lin_samp, uv + vec2<f32>( dx,  dy), 0.0).rgb;\n"
"        out_col = c0 * 0.36 + (c1 + c2 + c3 + c4) * 0.16;\n"
"    } else {\n"
"        // Mode 2: 9-tap tent filter upsample + additive blend with finer mip\n"
"        var tent = vec3<f32>(0.0);\n"
"        tent += textureSampleLevel(src_tex, lin_samp, uv + vec2<f32>(-dx, -dy), 0.0).rgb * 1.0;\n"
"        tent += textureSampleLevel(src_tex, lin_samp, uv + vec2<f32>(0.0, -dy), 0.0).rgb * 2.0;\n"
"        tent += textureSampleLevel(src_tex, lin_samp, uv + vec2<f32>( dx, -dy), 0.0).rgb * 1.0;\n"
"        tent += textureSampleLevel(src_tex, lin_samp, uv + vec2<f32>(-dx, 0.0), 0.0).rgb * 2.0;\n"
"        tent += textureSampleLevel(src_tex, lin_samp, uv,                       0.0).rgb * 4.0;\n"
"        tent += textureSampleLevel(src_tex, lin_samp, uv + vec2<f32>( dx, 0.0), 0.0).rgb * 2.0;\n"
"        tent += textureSampleLevel(src_tex, lin_samp, uv + vec2<f32>(-dx,  dy), 0.0).rgb * 1.0;\n"
"        tent += textureSampleLevel(src_tex, lin_samp, uv + vec2<f32>(0.0,  dy), 0.0).rgb * 2.0;\n"
"        tent += textureSampleLevel(src_tex, lin_samp, uv + vec2<f32>( dx,  dy), 0.0).rgb * 1.0;\n"
"        let base = textureSampleLevel(add_tex, lin_samp, uv, 0.0).rgb;\n"
"        out_col = base + tent * (1.0 / 16.0);\n"
"    }\n"
"    textureStore(dst_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(out_col, 1.0));\n"
"}\n";

// 3b. WGSL Compute Half-Res Horizon-Based GTAO (Ground-Truth Ambient Occlusion) + Depth-Aware Bilateral Blur
static const char *k_wgsl_gtao =
"struct SceneParams {\n"
"    view_proj: mat4x4<f32>,\n"
"    inv_view_proj: mat4x4<f32>,\n"
"    light_vp: mat4x4<f32>,\n"
"    cam_pos: vec4<f32>,\n"
"    sun_dir_intensity: vec4<f32>,\n"
"    fog_color_density: vec4<f32>,\n"
"    post_params: vec4<f32>,\n"
"    feature_flags: u32,\n"
"    light_count: u32,\n"
"    total_instances: u32,\n"
"    time_sec: f32,\n"
"    light_vp1: mat4x4<f32>,\n"
"    light_vp2: mat4x4<f32>,\n"
"    csm_splits: vec4<f32>,\n"
"    atmo_rayleigh: vec4<f32>,\n"
"    atmo_mie_clouds: vec4<f32>,\n"
"    atmo_ground_tint: vec4<f32>,\n"
"};\n"
"@group(0) @binding(0) var<uniform> scene: SceneParams;\n"
"@group(0) @binding(1) var depth_tex: texture_depth_2d;\n"
"@group(0) @binding(2) var dst_ao: texture_storage_2d<rgba16float, write>;\n"
"\n"
"fn gtao_world_px(px: vec2<i32>, full_dim: vec2<i32>) -> vec4<f32> {\n"
"    let cpx = clamp(px, vec2<i32>(0), full_dim - vec2<i32>(1));\n"
"    let d = textureLoad(depth_tex, cpx, 0);\n"
"    let uv = (vec2<f32>(cpx) + vec2<f32>(0.5)) / vec2<f32>(full_dim);\n"
"    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);\n"
"    let hp = scene.inv_view_proj * vec4<f32>(ndc, d, 1.0);\n"
"    return vec4<f32>(hp.xyz / max(abs(hp.w), 1e-6) * sign(select(hp.w, 1.0, abs(hp.w) < 1e-6)), d);\n"
"}\n"
"\n"
"@compute @workgroup_size(8, 8)\n"
"fn cs_gtao(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
"    let out_dim = textureDimensions(dst_ao);\n"
"    if (gid.x >= out_dim.x || gid.y >= out_dim.y) { return; }\n"
"    let full_dim = vec2<i32>(textureDimensions(depth_tex));\n"
"    let fc = vec2<i32>(i32(gid.x) * 2, i32(gid.y) * 2);\n"
"    let c = gtao_world_px(fc, full_dim);\n"
"    if (c.w >= 0.99985) {\n"
"        textureStore(dst_ao, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(1.0, 1000.0, 0.0, 1.0));\n"
"        return;\n"
"    }\n"
"    let P = c.xyz;\n"
"    let cam_v = scene.cam_pos.xyz - P;\n"
"    let cam_d = max(length(cam_v), 0.15);\n"
"    let V = cam_v / cam_d;\n"
"    // Minimum-depth-gradient geometric normal reconstruction (eliminates silhouette dark halos)\n"
"    let pr = gtao_world_px(fc + vec2<i32>( 2, 0), full_dim);\n"
"    let pl = gtao_world_px(fc + vec2<i32>(-2, 0), full_dim);\n"
"    let pd = gtao_world_px(fc + vec2<i32>( 0, 2), full_dim);\n"
"    let pu = gtao_world_px(fc + vec2<i32>( 0,-2), full_dim);\n"
"    let dx = select(P - pl.xyz, pr.xyz - P, abs(pr.w - c.w) < abs(pl.w - c.w));\n"
"    let dy = select(P - pu.xyz, pd.xyz - P, abs(pd.w - c.w) < abs(pu.w - c.w));\n"
"    let cr = cross(dy, dx);\n"
"    let cr_l2 = dot(cr, cr);\n"
"    var N = select(V, cr * inverseSqrt(cr_l2), cr_l2 > 1e-10);\n"
"    if (dot(N, V) < 0.0) { N = -N; }\n"
"\n"
"    let world_rad = clamp(cam_d * 0.11, 1.15, 5.50);\n"
"    let px_rad = clamp(32.0 * (22.0 / max(cam_d, 4.0)), 8.0, 38.0);\n"
"    let ign = fract(52.9829189 * fract(dot(vec2<f32>(gid.xy), vec2<f32>(0.06711056, 0.00583715))));\n"
"    let base_ang = ign * 0.78539816;\n"
"    var vis_sum = 0.0;\n"
"    for (var slice = 0u; slice < 4u; slice = slice + 1u) {\n"
"        let ang = base_ang + f32(slice) * 0.78539816;\n"
"        let dir2 = vec2<f32>(cos(ang), sin(ang));\n"
"        var occ_p = 0.0;\n"
"        var occ_n = 0.0;\n"
"        for (var st = 1u; st <= 4u; st = st + 1u) {\n"
"            let frac = (f32(st) - 0.35 + ign * 0.35) * 0.25;\n"
"            let step_px = vec2<i32>(round(dir2 * (px_rad * frac)));\n"
"            let qp = gtao_world_px(fc + step_px, full_dim);\n"
"            if (qp.w < 0.99985) {\n"
"                let dp = qp.xyz - P;\n"
"                let d2 = dot(dp, dp);\n"
"                if (d2 > 0.001 && d2 < world_rad * world_rad) {\n"
"                    let dd = sqrt(d2);\n"
"                    let fall = 1.0 - (dd / world_rad) * (dd / world_rad);\n"
"                    let elev = max(dot(N, dp / dd) - 0.10, 0.0);\n"
"                    occ_p = max(occ_p, elev * fall);\n"
"                }\n"
"            }\n"
"            let qn = gtao_world_px(fc - step_px, full_dim);\n"
"            if (qn.w < 0.99985) {\n"
"                let dn = qn.xyz - P;\n"
"                let d2 = dot(dn, dn);\n"
"                if (d2 > 0.001 && d2 < world_rad * world_rad) {\n"
"                    let dd = sqrt(d2);\n"
"                    let fall = 1.0 - (dd / world_rad) * (dd / world_rad);\n"
"                    let elev = max(dot(N, dn / dd) - 0.10, 0.0);\n"
"                    occ_n = max(occ_n, elev * fall);\n"
"                }\n"
"            }\n"
"        }\n"
"        let slice_occ = clamp((occ_p + occ_n) * 0.85, 0.0, 1.0);\n"
"        vis_sum += 1.0 - slice_occ;\n"
"    }\n"
"    let ao = pow(clamp(vis_sum * 0.25, 0.0, 1.0), 1.85);\n"
"    textureStore(dst_ao, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(ao, cam_d, 0.0, 1.0));\n"
"}\n";

static const char *k_wgsl_gtao_blur =
"@group(0) @binding(0) var src_ao: texture_2d<f32>;\n"
"@group(0) @binding(1) var dst_ao: texture_storage_2d<rgba16float, write>;\n"
"\n"
"@compute @workgroup_size(8, 8)\n"
"fn cs_gtao_blur(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
"    let dim = vec2<i32>(textureDimensions(dst_ao));\n"
"    if (i32(gid.x) >= dim.x || i32(gid.y) >= dim.y) { return; }\n"
"    let cxy = vec2<i32>(i32(gid.x), i32(gid.y));\n"
"    let center = textureLoad(src_ao, cxy, 0);\n"
"    if (center.y > 900.0) {\n"
"        textureStore(dst_ao, cxy, vec4<f32>(1.0, center.y, 0.0, 1.0));\n"
"        return;\n"
"    }\n"
"    let inv_sig = 1.0 / max(center.y * 0.042, 0.22);\n"
"    var sum = 0.0;\n"
"    var wsum = 0.0;\n"
"    for (var dy = -2; dy <= 2; dy = dy + 1) {\n"
"        for (var dx = -2; dx <= 2; dx = dx + 1) {\n"
"            let p = clamp(cxy + vec2<i32>(dx, dy), vec2<i32>(0), dim - vec2<i32>(1));\n"
"            let s = textureLoad(src_ao, p, 0);\n"
"            let sp_w = exp(-f32(dx * dx + dy * dy) * 0.22);\n"
"            let dp_w = exp(-abs(s.y - center.y) * inv_sig);\n"
"            let w = sp_w * dp_w;\n"
"            sum += s.x * w;\n"
"            wsum += w;\n"
"        }\n"
"    }\n"
"    let out_ao = sum / max(wsum, 1e-4);\n"
"    textureStore(dst_ao, cxy, vec4<f32>(clamp(out_ao, 0.12, 1.0), center.y, 0.0, 1.0));\n"
"}\n";

// 4. Filmic AgX / ACES Post-Process Pass (HDR + GTAO + Bloom -> RGBA8UnormSrgb)
static const char *k_wgsl_post =
"struct SceneParams {\n"
"    view_proj: mat4x4<f32>,\n"
"    inv_view_proj: mat4x4<f32>,\n"
"    light_vp: mat4x4<f32>,\n"
"    cam_pos: vec4<f32>,\n"
"    sun_dir_intensity: vec4<f32>,\n"
"    fog_color_density: vec4<f32>,\n"
"    post_params: vec4<f32>,\n"
"    feature_flags: u32,\n"
"    light_count: u32,\n"
"    total_instances: u32,\n"
"    time_sec: f32,\n"
"    light_vp1: mat4x4<f32>,\n"
"    light_vp2: mat4x4<f32>,\n"
"    csm_splits: vec4<f32>,\n"
"    atmo_rayleigh: vec4<f32>,\n"
"    atmo_mie_clouds: vec4<f32>,\n"
"    atmo_ground_tint: vec4<f32>,\n"
"};\n"
"@group(0) @binding(0) var<uniform> scene: SceneParams;\n"
"@group(0) @binding(1) var hdr_tex: texture_2d<f32>;\n"
"@group(0) @binding(2) var bloom_tex: texture_2d<f32>;\n"
"@group(0) @binding(3) var lin_samp: sampler;\n"
"@group(0) @binding(4) var gtao_tex: texture_2d<f32>;\n"
"\n"
"struct PostOut {\n"
"    @builtin(position) pos: vec4<f32>,\n"
"    @location(0) uv: vec2<f32>,\n"
"};\n"
"@vertex\n"
"fn vs_post(@builtin(vertex_index) vid: u32) -> PostOut {\n"
"    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));\n"
"    var out: PostOut;\n"
"    out.pos = vec4<f32>(p[vid], 0.0, 1.0);\n"
"    out.uv = vec2<f32>(p[vid].x * 0.5 + 0.5, 0.5 - p[vid].y * 0.5);\n"
"    return out;\n"
"}\n"
"\n"
"fn agx_default_contrast(x: vec3<f32>) -> vec3<f32> {\n"
"    let x2 = x * x;\n"
"    let x4 = x2 * x2;\n"
"    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;\n"
"}\n"
"\n"
"fn tonemap_agx(col_in: vec3<f32>) -> vec3<f32> {\n"
"    let agx_mat = mat3x3<f32>(\n"
"        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),\n"
"        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),\n"
"        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104)\n"
"    );\n"
"    let agx_inv = mat3x3<f32>(\n"
"        vec3<f32>( 1.19687900512017, -0.0528968517574562, -0.0529716355144438),\n"
"        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),\n"
"        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116)\n"
"    );\n"
"    var v = agx_mat * max(col_in, vec3<f32>(1e-6));\n"
"    v = clamp(log2(v), vec3<f32>(-12.47393), vec3<f32>(4.026069));\n"
"    v = (v - (-12.47393)) / (4.026069 - (-12.47393));\n"
"    v = agx_default_contrast(v);\n"
"    v = agx_inv * v;\n"
"    // Convert back to linear (since render target is RGBA8UnormSrgb hardware-encoded!)\n"
"    let c = clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));\n"
"    return pow(c, vec3<f32>(2.2));\n"
"}\n"
"\n"
"fn tonemap_aces(x: vec3<f32>) -> vec3<f32> {\n"
"    let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;\n"
"    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));\n"
"}\n"
"\n"
"@fragment\n"
"fn fs_post(in: PostOut) -> @location(0) vec4<f32> {\n"
"    let hdr_raw = textureSampleLevel(hdr_tex, lin_samp, in.uv, 0.0).rgb;\n"
"    var hdr = select(vec3<f32>(0.0), clamp(hdr_raw, vec3<f32>(0.0), vec3<f32>(64.0)), hdr_raw == hdr_raw);\n"
"    if ((scene.feature_flags & 512u) != 0u) {\n"
"        // Luminance-preserving Horizon-Based GTAO contact darkening (preserves bright emissives, engines & lasers!)\n"
"        let ao = clamp(textureSampleLevel(gtao_tex, lin_samp, in.uv, 0.0).r, 0.15, 1.0);\n"
"        let luma = dot(hdr, vec3<f32>(0.2126, 0.7152, 0.0722));\n"
"        let em_protect = smoothstep(1.35, 3.60, luma);\n"
"        let ao_gain = mix(mix(0.32, 1.0, ao), 1.0, em_protect);\n"
"        hdr *= ao_gain;\n"
"    }\n"
"    if ((scene.feature_flags & 2u) != 0u) {\n"
"        let bloom_raw = textureSampleLevel(bloom_tex, lin_samp, in.uv, 0.0).rgb;\n"
"        let bloom = select(vec3<f32>(0.0), clamp(bloom_raw, vec3<f32>(0.0), vec3<f32>(32.0)), bloom_raw == bloom_raw);\n"
"        hdr += bloom * scene.post_params.y;\n"
"    }\n"
"    hdr *= scene.post_params.x;\n"
"    // Subtle optical vignette\n"
"    let d = in.uv - vec2<f32>(0.5);\n"
"    hdr *= 1.0 - dot(d, d) * 0.28;\n"
"    let mapped = select(tonemap_agx(hdr), tonemap_aces(hdr), scene.post_params.z > 0.5);\n"
"    return vec4<f32>(mapped, 1.0);\n"
"}\n";

// 4b. Additive HDR Volumetric VFX Shader (Plasma Bolts, Glows, Shockwaves, Hex-Ripple Shields, Volumetric Fireballs & Scorch Decals -> RGBA16Float)
static const char *k_wgsl_vfx =
"struct SceneParams {\n"
"    view_proj: mat4x4<f32>,\n"
"    inv_view_proj: mat4x4<f32>,\n"
"    light_vp: mat4x4<f32>,\n"
"    cam_pos: vec4<f32>,\n"
"    sun_dir_intensity: vec4<f32>,\n"
"    fog_color_density: vec4<f32>,\n"
"    post_params: vec4<f32>,\n"
"    feature_flags: u32,\n"
"    light_count: u32,\n"
"    total_instances: u32,\n"
"    time_sec: f32,\n"
"    light_vp1: mat4x4<f32>,\n"
"    light_vp2: mat4x4<f32>,\n"
"    csm_splits: vec4<f32>,\n"
"    atmo_rayleigh: vec4<f32>,\n"
"    atmo_mie_clouds: vec4<f32>,\n"
"    atmo_ground_tint: vec4<f32>,\n"
"};\n"
"struct VfxInstance {\n"
"    p0_rad: vec4<f32>,\n"
"    p1_kind: vec4<f32>,\n"
"    color_intensity: vec4<f32>,\n"
"};\n"
"@group(0) @binding(0) var<uniform> scene: SceneParams;\n"
"@group(0) @binding(1) var<storage, read> vfx_items: array<VfxInstance>;\n"
"struct VfxOut {\n"
"    @builtin(position) clip_pos: vec4<f32>,\n"
"    @location(0) local_uv: vec2<f32>,\n"
"    @location(1) color_int: vec4<f32>,\n"
"    @location(2) kind_f: f32,\n"
"    @location(3) seed_f: f32,\n"
"};\n"
"fn vfx_h21(p: vec2<f32>) -> f32 {\n"
"    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453123);\n"
"}\n"
"fn vfx_noise(p: vec2<f32>) -> f32 {\n"
"    let i = floor(p);\n"
"    let f = fract(p);\n"
"    let u = f * f * (3.0 - 2.0 * f);\n"
"    return mix(mix(vfx_h21(i), vfx_h21(i + vec2<f32>(1.0, 0.0)), u.x), mix(vfx_h21(i + vec2<f32>(0.0, 1.0)), vfx_h21(i + vec2<f32>(1.0, 1.0)), u.x), u.y);\n"
"}\n"
"fn vfx_fbm(p_in: vec2<f32>) -> f32 {\n"
"    var v = 0.0; var a = 0.52; var p = p_in;\n"
"    for (var i = 0u; i < 4u; i = i + 1u) {\n"
"        v += a * vfx_noise(p);\n"
"        p = vec2<f32>(p.x * 1.68 - p.y * 1.12 + 2.7, p.x * 1.12 + p.y * 1.68 + 1.9);\n"
"        a *= 0.48;\n"
"    }\n"
"    return v;\n"
"}\n"
"fn hex_edge_dist(p_in: vec2<f32>) -> f32 {\n"
"    let r = vec2<f32>(1.0, 1.7320508);\n"
"    let h = r * 0.5;\n"
"    let a = (p_in - r * floor(p_in / r)) - h;\n"
"    let pb = p_in - h;\n"
"    let b = (pb - r * floor(pb / r)) - h;\n"
"    let gv = select(b, a, dot(a, a) < dot(b, b));\n"
"    let ag = abs(gv);\n"
"    return max(dot(ag, normalize(r)), ag.x);\n"
"}\n"
"@vertex\n"
"fn vs_vfx(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VfxOut {\n"
"    var corners = array<vec2<f32>, 6>(\n"
"        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0),\n"
"        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0,  1.0), vec2<f32>(-1.0,  1.0)\n"
"    );\n"
"    let c = corners[vid];\n"
"    let item = vfx_items[iid];\n"
"    let p0 = item.p0_rad.xyz;\n"
"    let rad = max(item.p0_rad.w, 0.02);\n"
"    let p1 = item.p1_kind.xyz;\n"
"    let kind = u32(item.p1_kind.w + 0.5);\n"
"    var world = p0;\n"
"    if (kind == 0u) {\n"
"        let axis = p1 - p0;\n"
"        let alen = length(axis);\n"
"        let dir = select(vec3<f32>(0.0, 0.0, 1.0), axis / max(alen, 1e-4), alen > 1e-4);\n"
"        let mid = (p0 + p1) * 0.5;\n"
"        let tc_raw = scene.cam_pos.xyz - mid;\n"
"        let tc_l2 = dot(tc_raw, tc_raw);\n"
"        let to_cam = select(vec3<f32>(0.0, 0.0, 1.0), tc_raw * inverseSqrt(tc_l2), tc_l2 > 1e-6);\n"
"        var side = cross(to_cam, dir);\n"
"        if (dot(side, side) < 1e-5) { side = cross(vec3<f32>(0.0, 1.0, 0.0), dir); }\n"
"        if (dot(side, side) < 1e-5) { side = vec3<f32>(1.0, 0.0, 0.0); }\n"
"        side = normalize(side);\n"
"        let end_p = select(p0 - dir * rad * 0.5, p1 + dir * rad * 0.5, c.y > 0.0);\n"
"        world = end_p + side * (c.x * rad);\n"
"    } else if (kind == 2u || kind == 5u) {\n"
"        let nlen = length(p1);\n"
"        let nrm = select(vec3<f32>(0.0, 1.0, 0.0), p1 / max(nlen, 1e-4), nlen > 1e-4);\n"
"        let ref_u = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(nrm.y) < 0.9);\n"
"        let t0 = normalize(cross(ref_u, nrm));\n"
"        let t1 = cross(nrm, t0);\n"
"        world = p0 + (t0 * c.x + t1 * c.y) * rad;\n"
"    } else {\n"
"        let tc_raw = scene.cam_pos.xyz - p0;\n"
"        let tc_l2 = dot(tc_raw, tc_raw);\n"
"        let to_cam = select(vec3<f32>(0.0, 0.0, 1.0), tc_raw * inverseSqrt(tc_l2), tc_l2 > 1e-6);\n"
"        let ref_u = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(to_cam.y) < 0.95);\n"
"        let right = normalize(cross(ref_u, to_cam));\n"
"        let up = cross(to_cam, right);\n"
"        world = p0 + (right * c.x + up * c.y) * rad;\n"
"    }\n"
"    var out: VfxOut;\n"
"    out.clip_pos = scene.view_proj * vec4<f32>(world, 1.0);\n"
"    out.local_uv = c;\n"
"    out.color_int = item.color_intensity;\n"
"    out.kind_f = item.p1_kind.w;\n"
"    out.seed_f = fract(dot(p0, vec3<f32>(0.37, 0.71, 0.19)) + f32(iid) * 0.137);\n"
"    return out;\n"
"}\n"
"@fragment\n"
"fn fs_vfx(in: VfxOut) -> @location(0) vec4<f32> {\n"
"    let kind = u32(in.kind_f + 0.5);\n"
"    let col = in.color_int.xyz;\n"
"    let inten = in.color_int.w;\n"
"    let t = scene.time_sec;\n"
"    if (kind == 0u) {\n"
"        // Razor-sharp optical energy bolt (tight hot core, saturated edge, zero whiteout blob)\n"
"        let u2 = in.local_uv.x * in.local_uv.x;\n"
"        let tip = smoothstep(1.0, 0.78, abs(in.local_uv.y));\n"
"        let core = exp(-u2 * 22.0) * tip;\n"
"        let halo = exp(-u2 * 5.2) * tip;\n"
"        let hdr = (col * halo * 0.92 + vec3<f32>(1.0, 0.98, 0.94) * core * 0.88) * inten;\n"
"        return vec4<f32>(clamp(hdr, vec3<f32>(0.0), vec3<f32>(14.0)), 1.0);\n"
"    } else if (kind == 2u) {\n"
"        let r = length(in.local_uv);\n"
"        if (r > 1.0) { discard; }\n"
"        let d = (r - 0.88) * 22.0;\n"
"        let ring = exp(-d * d);\n"
"        let fill = smoothstep(1.0, 0.35, r) * 0.04;\n"
"        let hdr = (col * (ring * 1.15 + fill) + vec3<f32>(1.0) * ring * 0.18) * inten;\n"
"        return vec4<f32>(clamp(hdr, vec3<f32>(0.0), vec3<f32>(32.0)), 1.0);\n"
"    } else if (kind == 3u) {\n"
"        // Subtle Hull-Hugging Deflector Shield Impact Flash (crisp thin hex ripple rim, never an opaque ball hiding ships!)\n"
"        let r2 = dot(in.local_uv, in.local_uv);\n"
"        if (r2 >= 1.0) { discard; }\n"
"        let r = sqrt(r2);\n"
"        let z = sqrt(max(1.0 - r2, 0.0));\n"
"        let sph_uv = in.local_uv / (0.62 + 0.48 * z);\n"
"        let hd = hex_edge_dist(sph_uv * 7.2 + vec2<f32>(in.seed_f * 4.0, -in.seed_f * 3.0));\n"
"        let hex_line = smoothstep(0.43, 0.496, hd);\n"
"        let wave_r = fract(t * 1.15 + in.seed_f);\n"
"        let ripple = exp(-pow((r - wave_r) * 14.0, 2.0)) * (1.0 - wave_r * 0.72);\n"
"        let impact_core = exp(-r2 * 28.0) * 0.48;\n"
"        let fres = pow(r, 4.2) * smoothstep(1.0, 0.92, r);\n"
"        let energy = (fres * 0.55 + hex_line * (0.08 + ripple * 0.72 + fres * 0.48) + ripple * 0.24 + impact_core * 0.42);\n"
"        let hdr = (col * energy + vec3<f32>(0.82, 0.94, 1.0) * (impact_core * 0.36 + ripple * hex_line * 0.34)) * (inten * 0.55) * smoothstep(1.0, 0.88, r);\n"
"        return vec4<f32>(clamp(hdr, vec3<f32>(0.0), vec3<f32>(10.0)), 1.0);\n"
"    } else if (kind == 4u) {\n"
"        // Volumetric 3D Billowing Fireball & Plasma Detonation + Radial Sparks\n"
"        let r2 = dot(in.local_uv, in.local_uv);\n"
"        if (r2 >= 1.0) { discard; }\n"
"        let r = sqrt(r2);\n"
"        let ang = atan2(in.local_uv.y, in.local_uv.x);\n"
"        let p = in.local_uv * 2.6 + vec2<f32>(in.seed_f * 13.7, -in.seed_f * 9.3);\n"
"        let w = vec2<f32>(vfx_fbm(p + vec2<f32>(t * 1.1, -t * 0.8)), vfx_fbm(p + vec2<f32>(-t * 0.9, t * 1.2) + vec2<f32>(4.2, 1.7)));\n"
"        let turb = vfx_fbm(p * 1.35 + w * 1.45 - in.local_uv * (t * 0.55));\n"
"        let shape = smoothstep(0.96, 0.16, r + (turb - 0.5) * 0.58);\n"
"        let heat = clamp(shape * (1.25 - r * 0.82) + (turb - 0.35) * 0.45 * shape, 0.0, 1.0);\n"
"        let deep_fire = mix(vec3<f32>(0.45, 0.03, 0.005), col, 0.65);\n"
"        let mid_fire  = vec3<f32>(1.0, 0.36, 0.035);\n"
"        let hot_core  = vec3<f32>(1.0, 0.94, 0.72);\n"
"        var fire_c = mix(mix(deep_fire, mid_fire, smoothstep(0.15, 0.55, heat)), hot_core, smoothstep(0.62, 0.95, heat));\n"
"        let spark_ray = pow(vfx_noise(vec2<f32>(ang * 9.5 + in.seed_f * 20.0, r * 6.0 - t * 2.8)), 5.0);\n"
"        let sparks = spark_ray * smoothstep(0.20, 0.65, r) * smoothstep(0.98, 0.70, r) * 1.65;\n"
"        let hdr = (fire_c * shape * (0.65 + heat * 1.35) + vec3<f32>(1.0, 0.78, 0.32) * sparks) * inten;\n"
"        return vec4<f32>(clamp(hdr, vec3<f32>(0.0), vec3<f32>(32.0)), 1.0);\n"
"    } else if (kind == 5u) {\n"
"        // Ground-Projected Battle-Scorch & Glowing Crater Ember Fissures\n"
"        let r2 = dot(in.local_uv, in.local_uv);\n"
"        if (r2 >= 1.0) { discard; }\n"
"        let r = sqrt(r2);\n"
"        let ang = atan2(in.local_uv.y, in.local_uv.x);\n"
"        let n = vfx_fbm(in.local_uv * 3.8 + vec2<f32>(in.seed_f * 17.3, in.seed_f * 8.9));\n"
"        let cracks = 1.0 - smoothstep(0.0, 0.14, abs(n - 0.50));\n"
"        let rays = pow(0.5 + 0.5 * sin(ang * 11.0 + n * 5.2), 3.0) * smoothstep(0.95, 0.20, r);\n"
"        let rim = exp(-pow((r - 0.68) * 7.5, 2.0)) * (0.45 + 0.55 * n);\n"
"        let pulse = 0.80 + 0.20 * sin(t * 3.6 + in.seed_f * 12.0);\n"
"        let ember = (cracks * 0.95 + rays * 0.45 + rim * 0.75) * smoothstep(1.0, 0.18, r) * pulse;\n"
"        let hdr = mix(col, vec3<f32>(1.0, 0.72, 0.22), clamp(cracks * 0.85, 0.0, 1.0)) * ember * inten;\n"
"        return vec4<f32>(clamp(hdr, vec3<f32>(0.0), vec3<f32>(24.0)), 1.0);\n"
"    } else {\n"
"        let r2 = dot(in.local_uv, in.local_uv);\n"
"        if (r2 >= 1.0) { discard; }\n"
"        let fall = pow(max(1.0 - r2, 0.0), 2.2);\n"
"        let core = exp(-r2 * 8.5);\n"
"        let hdr = (col * fall * 1.2 + vec3<f32>(1.0, 0.96, 0.86) * core * 0.9) * inten;\n"
"        let safe = select(vec3<f32>(0.0), clamp(hdr, vec3<f32>(0.0), vec3<f32>(32.0)), hdr == hdr);\n"
"        return vec4<f32>(safe, 1.0);\n"
"    }\n"
"}\n";

typedef struct TrWgpuRenderer {
    uint32_t width;
    uint32_t height;
    uint32_t instance_cap;
    uint32_t backend_id;
    uint32_t padded_row_bytes;
    uint64_t staging_size;
    char adapter_desc[256];

    WGPUInstance instance;
    WGPUAdapter adapter;
    WGPUDevice device;
    WGPUQueue queue;

    WGPUShaderModule sh_cull;
    WGPUShaderModule sh_scene;
    WGPUShaderModule sh_shadow_skin;
    WGPUShaderModule sh_pmrem;
    WGPUShaderModule sh_vfx;
    WGPUShaderModule sh_gtao;
    WGPUShaderModule sh_gtao_blur;
    WGPUShaderModule sh_bloom;
    WGPUShaderModule sh_post;

    WGPUBindGroupLayout cull_bgl;
    WGPUBindGroupLayout shadow_bgl;
    WGPUBindGroupLayout pmrem_bgl;
    WGPUBindGroupLayout scene_bgl;
    WGPUBindGroupLayout draw_meta_bgl;
    WGPUBindGroupLayout vfx_bgl;
    WGPUBindGroupLayout gtao_bgl;
    WGPUBindGroupLayout gtao_blur_bgl;
    WGPUBindGroupLayout bloom_bgl;
    WGPUBindGroupLayout post_bgl;

    WGPUPipelineLayout cull_pl;
    WGPUPipelineLayout shadow_pl;
    WGPUPipelineLayout pmrem_pl;
    WGPUPipelineLayout scene_pl;
    WGPUPipelineLayout vfx_pl;
    WGPUPipelineLayout gtao_pl;
    WGPUPipelineLayout gtao_blur_pl;
    WGPUPipelineLayout bloom_pl;
    WGPUPipelineLayout post_pl;

    WGPUComputePipeline cull_pso;
    WGPUComputePipeline pmrem_pso;
    WGPUComputePipeline gtao_pso;
    WGPUComputePipeline gtao_blur_pso;
    WGPUComputePipeline bloom_pso;
    WGPURenderPipeline shadow_pso;
    WGPURenderPipeline shadow_skinned_pso;
    WGPURenderPipeline shadow_pbr_pso;
    WGPURenderPipeline sky_pso;
    WGPURenderPipeline pbr_pso;
    WGPURenderPipeline pbr_skinned_pso;
    WGPURenderPipeline pbr_ext_pso;
    WGPURenderPipeline vfx_pso;
    WGPURenderPipeline post_pso;

    WGPUBuffer scene_ubo;
    WGPUBuffer cull_ubo;
    WGPUBuffer draw_meta_ubo;
    WGPUBuffer instance_buf;
    WGPUBuffer visible_idx_buf;
    WGPUBuffer indirect_buf;
    WGPUBuffer lights_buf;
    WGPUBuffer skin_mats_buf;
    WGPUBuffer vfx_buf;
    uint32_t vfx_count;
    WGPUBuffer staging_buf;
    WGPUBuffer shadow_pass_ubos[TR_WGPU_CSM_CASCADES];
    WGPUBuffer pmrem_ubos[TR_WGPU_PMREM_MIPS];
    WGPUBuffer bloom_step_ubos[7]; // 4 down + 3 up

    WGPUSampler lin_sampler;
    WGPUSampler shadow_sampler;
    WGPUSampler albedo_sampler;
    WGPUSampler pbr_sampler;
    WGPUSampler pbr_clamp_sampler;

    WGPUTexture albedo_array_tex;
    WGPUTextureView albedo_array_view;
    WGPUTexture normal_array_tex;
    WGPUTextureView normal_array_view;
    WGPUTexture pbr_albedo_array_tex;
    WGPUTextureView pbr_albedo_array_view;
    WGPUTexture pbr_normal_array_tex;
    WGPUTextureView pbr_normal_array_view;
    WGPUTexture pbr_aux_array_tex;
    WGPUTextureView pbr_aux_array_view;
    bool has_bc_compression;

    WGPUTexture shadow_tex;
    WGPUTextureView shadow_view;
    WGPUTextureView shadow_cascade_views[TR_WGPU_CSM_CASCADES];
    WGPUTexture env_pmrem_tex;
    WGPUTextureView env_pmrem_cube_view;
    WGPUTextureView env_pmrem_mip_views[TR_WGPU_PMREM_MIPS];
    bool pmrem_valid;
    float pmrem_key[12];
    WGPUTexture hdr_tex;
    WGPUTextureView hdr_view;
    WGPUTexture depth_tex;
    WGPUTextureView depth_view;
    WGPUTexture ldr_tex;
    WGPUTextureView ldr_view;

    uint32_t gtao_w;
    uint32_t gtao_h;
    WGPUTexture gtao_raw_tex;
    WGPUTextureView gtao_raw_view;
    WGPUTexture gtao_blur_tex;
    WGPUTextureView gtao_blur_view;

    uint32_t bloom_w[BLOOM_MIPS];
    uint32_t bloom_h[BLOOM_MIPS];
    WGPUTexture bloom_down_tex[BLOOM_MIPS];
    WGPUTextureView bloom_down_view[BLOOM_MIPS];
    WGPUTexture bloom_up_tex[BLOOM_MIPS - 1u];
    WGPUTextureView bloom_up_view[BLOOM_MIPS - 1u];

    WGPUBindGroup cull_bg;
    WGPUBindGroup shadow_bgs[TR_WGPU_CSM_CASCADES];
    WGPUBindGroup pmrem_bgs[TR_WGPU_PMREM_MIPS];
    WGPUBindGroup scene_bg;
    WGPUBindGroup draw_meta_bg;
    WGPUBindGroup vfx_bg;
    WGPUBindGroup gtao_bg;
    WGPUBindGroup gtao_blur_bg;
    WGPUBindGroup bloom_bgs[7];
    WGPUBindGroup post_bg;

    // Heap-allocated per-frame CPU staging scratch (avoids >128 KB stack frames with 512 meshes)
    DrawMetaSlot *draw_meta_scratch;
    DrawIndexedIndirectArgs *indirect_scratch;

    // Optional zero-readback native swapchain surface (Win32 HWND DX12)
    WGPUSurface surface;
    WGPURenderPipeline surface_post_pso;
    WGPUTextureFormat surface_format;
    WGPUCompositeAlphaMode surface_alpha_mode;
    WGPUPresentMode surface_present_mode;
    uint32_t surface_width;
    uint32_t surface_height;
    uint32_t surface_vsync;
    bool surface_configured;
    bool surface_needs_reconfig;

    MeshSlot meshes[TR_WGPU_MAX_MESHES];
} TrWgpuRenderer;

static const char *backend_str(WGPUBackendType b) {
    switch (b) {
        case WGPUBackendType_D3D12: return "D3D12";
        case WGPUBackendType_D3D11: return "D3D11";
        case WGPUBackendType_Vulkan: return "Vulkan";
        case WGPUBackendType_Metal: return "Metal";
        case WGPUBackendType_OpenGL: return "OpenGL";
        case WGPUBackendType_OpenGLES: return "OpenGLES";
        case WGPUBackendType_WebGPU: return "WebGPU";
        default: return "Unknown";
    }
}

static const char *adapter_type_str(WGPUAdapterType t) {
    switch (t) {
        case WGPUAdapterType_DiscreteGPU: return "DiscreteGPU";
        case WGPUAdapterType_IntegratedGPU: return "IntegratedGPU";
        case WGPUAdapterType_CPU: return "Software";
        default: return "Adapter";
    }
}

static WGPUAdapter request_adapter_sync(WGPUInstance inst, WGPUBackendType backend) {
    WGPURequestAdapterOptions opts = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    opts.backendType = backend;
    opts.powerPreference = WGPUPowerPreference_HighPerformance;
    AdapterWait wait = {0};
    atomic_init(&wait.done, false);
    WGPURequestAdapterCallbackInfo cb = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    cb.mode = WGPUCallbackMode_AllowSpontaneous;
    cb.callback = on_adapter;
    cb.userdata1 = &wait;
    wgpuInstanceRequestAdapter(inst, &opts, cb);
    for (int i = 0; i < 2000 && !atomic_load_explicit(&wait.done, memory_order_acquire); i++) {
        wgpuInstanceProcessEvents(inst);
#ifdef _WIN32
        if (i >= 16) Sleep(1);
#endif
    }
    return wait.adapter;
}

static WGPUShaderModule make_wgsl(WGPUDevice dev, const char *label, const char *code) {
    WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
    wgsl.code = make_sv(code);
    WGPUShaderModuleDescriptor smd = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    smd.label = make_sv(label);
    smd.nextInChain = &wgsl.chain;
    return wgpuDeviceCreateShaderModule(dev, &smd);
}

static void release_surface_state(TrWgpuRenderer *r) {
    if (!r) return;
    if (r->surface_post_pso) {
        wgpuRenderPipelineRelease(r->surface_post_pso);
        r->surface_post_pso = NULL;
    }
    if (r->surface) {
        if (r->surface_configured) {
            wgpuSurfaceUnconfigure(r->surface);
            r->surface_configured = false;
        }
        wgpuSurfaceRelease(r->surface);
        r->surface = NULL;
    }
    r->surface_format = WGPUTextureFormat_Undefined;
    r->surface_alpha_mode = WGPUCompositeAlphaMode_Auto;
    r->surface_present_mode = WGPUPresentMode_Fifo;
    r->surface_width = 0u;
    r->surface_height = 0u;
    r->surface_vsync = 1u;
    r->surface_needs_reconfig = false;
}

static void destroy_renderer(TrWgpuRenderer *r) {
    if (!r) return;
    if (r->device) wgpuDevicePoll(r->device, true, NULL);
    release_surface_state(r);
    free(r->draw_meta_scratch);
    r->draw_meta_scratch = NULL;
    free(r->indirect_scratch);
    r->indirect_scratch = NULL;
    for (uint32_t i = 0u; i < TR_WGPU_MAX_MESHES; i++) {
        if (r->meshes[i].vbuf) wgpuBufferRelease(r->meshes[i].vbuf);
        if (r->meshes[i].ibuf) wgpuBufferRelease(r->meshes[i].ibuf);
    }
    if (r->post_bg) wgpuBindGroupRelease(r->post_bg);
    if (r->gtao_blur_bg) wgpuBindGroupRelease(r->gtao_blur_bg);
    if (r->gtao_bg) wgpuBindGroupRelease(r->gtao_bg);
    for (int i = 0; i < 7; i++) {
        if (r->bloom_bgs[i]) wgpuBindGroupRelease(r->bloom_bgs[i]);
        if (r->bloom_step_ubos[i]) wgpuBufferRelease(r->bloom_step_ubos[i]);
    }
    if (r->vfx_bg) wgpuBindGroupRelease(r->vfx_bg);
    if (r->draw_meta_bg) wgpuBindGroupRelease(r->draw_meta_bg);
    if (r->scene_bg) wgpuBindGroupRelease(r->scene_bg);
    for (uint32_t c = 0u; c < TR_WGPU_CSM_CASCADES; c++) {
        if (r->shadow_bgs[c]) wgpuBindGroupRelease(r->shadow_bgs[c]);
        if (r->shadow_pass_ubos[c]) wgpuBufferRelease(r->shadow_pass_ubos[c]);
        if (r->shadow_cascade_views[c]) wgpuTextureViewRelease(r->shadow_cascade_views[c]);
    }
    for (uint32_t m = 0u; m < TR_WGPU_PMREM_MIPS; m++) {
        if (r->pmrem_bgs[m]) wgpuBindGroupRelease(r->pmrem_bgs[m]);
        if (r->pmrem_ubos[m]) wgpuBufferRelease(r->pmrem_ubos[m]);
        if (r->env_pmrem_mip_views[m]) wgpuTextureViewRelease(r->env_pmrem_mip_views[m]);
    }
    if (r->env_pmrem_cube_view) wgpuTextureViewRelease(r->env_pmrem_cube_view);
    if (r->env_pmrem_tex) wgpuTextureRelease(r->env_pmrem_tex);
    if (r->cull_bg) wgpuBindGroupRelease(r->cull_bg);
    for (uint32_t i = 0u; i < BLOOM_MIPS - 1u; i++) {
        if (r->bloom_up_view[i]) wgpuTextureViewRelease(r->bloom_up_view[i]);
        if (r->bloom_up_tex[i]) wgpuTextureRelease(r->bloom_up_tex[i]);
    }
    for (uint32_t i = 0u; i < BLOOM_MIPS; i++) {
        if (r->bloom_down_view[i]) wgpuTextureViewRelease(r->bloom_down_view[i]);
        if (r->bloom_down_tex[i]) wgpuTextureRelease(r->bloom_down_tex[i]);
    }
    if (r->gtao_blur_view) wgpuTextureViewRelease(r->gtao_blur_view);
    if (r->gtao_blur_tex) wgpuTextureRelease(r->gtao_blur_tex);
    if (r->gtao_raw_view) wgpuTextureViewRelease(r->gtao_raw_view);
    if (r->gtao_raw_tex) wgpuTextureRelease(r->gtao_raw_tex);
    if (r->ldr_view) wgpuTextureViewRelease(r->ldr_view);
    if (r->ldr_tex) wgpuTextureRelease(r->ldr_tex);
    if (r->depth_view) wgpuTextureViewRelease(r->depth_view);
    if (r->depth_tex) wgpuTextureRelease(r->depth_tex);
    if (r->hdr_view) wgpuTextureViewRelease(r->hdr_view);
    if (r->hdr_tex) wgpuTextureRelease(r->hdr_tex);
    if (r->shadow_view) wgpuTextureViewRelease(r->shadow_view);
    if (r->shadow_tex) wgpuTextureRelease(r->shadow_tex);
    if (r->pbr_aux_array_view) wgpuTextureViewRelease(r->pbr_aux_array_view);
    if (r->pbr_aux_array_tex) wgpuTextureRelease(r->pbr_aux_array_tex);
    if (r->pbr_normal_array_view) wgpuTextureViewRelease(r->pbr_normal_array_view);
    if (r->pbr_normal_array_tex) wgpuTextureRelease(r->pbr_normal_array_tex);
    if (r->pbr_albedo_array_view) wgpuTextureViewRelease(r->pbr_albedo_array_view);
    if (r->pbr_albedo_array_tex) wgpuTextureRelease(r->pbr_albedo_array_tex);
    if (r->normal_array_view) wgpuTextureViewRelease(r->normal_array_view);
    if (r->normal_array_tex) wgpuTextureRelease(r->normal_array_tex);
    if (r->albedo_array_view) wgpuTextureViewRelease(r->albedo_array_view);
    if (r->albedo_array_tex) wgpuTextureRelease(r->albedo_array_tex);
    if (r->pbr_clamp_sampler) wgpuSamplerRelease(r->pbr_clamp_sampler);
    if (r->pbr_sampler) wgpuSamplerRelease(r->pbr_sampler);
    if (r->albedo_sampler) wgpuSamplerRelease(r->albedo_sampler);
    if (r->shadow_sampler) wgpuSamplerRelease(r->shadow_sampler);
    if (r->lin_sampler) wgpuSamplerRelease(r->lin_sampler);
    if (r->staging_buf) wgpuBufferRelease(r->staging_buf);
    if (r->vfx_buf) wgpuBufferRelease(r->vfx_buf);
    if (r->skin_mats_buf) wgpuBufferRelease(r->skin_mats_buf);
    if (r->lights_buf) wgpuBufferRelease(r->lights_buf);
    if (r->indirect_buf) wgpuBufferRelease(r->indirect_buf);
    if (r->visible_idx_buf) wgpuBufferRelease(r->visible_idx_buf);
    if (r->instance_buf) wgpuBufferRelease(r->instance_buf);
    if (r->draw_meta_ubo) wgpuBufferRelease(r->draw_meta_ubo);
    if (r->cull_ubo) wgpuBufferRelease(r->cull_ubo);
    if (r->scene_ubo) wgpuBufferRelease(r->scene_ubo);
    if (r->post_pso) wgpuRenderPipelineRelease(r->post_pso);
    if (r->vfx_pso) wgpuRenderPipelineRelease(r->vfx_pso);
    if (r->pbr_ext_pso) wgpuRenderPipelineRelease(r->pbr_ext_pso);
    if (r->pbr_skinned_pso) wgpuRenderPipelineRelease(r->pbr_skinned_pso);
    if (r->pbr_pso) wgpuRenderPipelineRelease(r->pbr_pso);
    if (r->sky_pso) wgpuRenderPipelineRelease(r->sky_pso);
    if (r->shadow_pbr_pso) wgpuRenderPipelineRelease(r->shadow_pbr_pso);
    if (r->shadow_skinned_pso) wgpuRenderPipelineRelease(r->shadow_skinned_pso);
    if (r->shadow_pso) wgpuRenderPipelineRelease(r->shadow_pso);
    if (r->bloom_pso) wgpuComputePipelineRelease(r->bloom_pso);
    if (r->gtao_blur_pso) wgpuComputePipelineRelease(r->gtao_blur_pso);
    if (r->gtao_pso) wgpuComputePipelineRelease(r->gtao_pso);
    if (r->pmrem_pso) wgpuComputePipelineRelease(r->pmrem_pso);
    if (r->cull_pso) wgpuComputePipelineRelease(r->cull_pso);
    if (r->post_pl) wgpuPipelineLayoutRelease(r->post_pl);
    if (r->bloom_pl) wgpuPipelineLayoutRelease(r->bloom_pl);
    if (r->gtao_blur_pl) wgpuPipelineLayoutRelease(r->gtao_blur_pl);
    if (r->gtao_pl) wgpuPipelineLayoutRelease(r->gtao_pl);
    if (r->vfx_pl) wgpuPipelineLayoutRelease(r->vfx_pl);
    if (r->scene_pl) wgpuPipelineLayoutRelease(r->scene_pl);
    if (r->pmrem_pl) wgpuPipelineLayoutRelease(r->pmrem_pl);
    if (r->shadow_pl) wgpuPipelineLayoutRelease(r->shadow_pl);
    if (r->cull_pl) wgpuPipelineLayoutRelease(r->cull_pl);
    if (r->post_bgl) wgpuBindGroupLayoutRelease(r->post_bgl);
    if (r->bloom_bgl) wgpuBindGroupLayoutRelease(r->bloom_bgl);
    if (r->gtao_blur_bgl) wgpuBindGroupLayoutRelease(r->gtao_blur_bgl);
    if (r->gtao_bgl) wgpuBindGroupLayoutRelease(r->gtao_bgl);
    if (r->vfx_bgl) wgpuBindGroupLayoutRelease(r->vfx_bgl);
    if (r->draw_meta_bgl) wgpuBindGroupLayoutRelease(r->draw_meta_bgl);
    if (r->scene_bgl) wgpuBindGroupLayoutRelease(r->scene_bgl);
    if (r->pmrem_bgl) wgpuBindGroupLayoutRelease(r->pmrem_bgl);
    if (r->shadow_bgl) wgpuBindGroupLayoutRelease(r->shadow_bgl);
    if (r->cull_bgl) wgpuBindGroupLayoutRelease(r->cull_bgl);
    if (r->sh_post) wgpuShaderModuleRelease(r->sh_post);
    if (r->sh_bloom) wgpuShaderModuleRelease(r->sh_bloom);
    if (r->sh_gtao_blur) wgpuShaderModuleRelease(r->sh_gtao_blur);
    if (r->sh_gtao) wgpuShaderModuleRelease(r->sh_gtao);
    if (r->sh_vfx) wgpuShaderModuleRelease(r->sh_vfx);
    if (r->sh_pmrem) wgpuShaderModuleRelease(r->sh_pmrem);
    if (r->sh_shadow_skin) wgpuShaderModuleRelease(r->sh_shadow_skin);
    if (r->sh_scene) wgpuShaderModuleRelease(r->sh_scene);
    if (r->sh_cull) wgpuShaderModuleRelease(r->sh_cull);
    if (r->queue) wgpuQueueRelease(r->queue);
    if (r->device) wgpuDeviceRelease(r->device);
    if (r->adapter) wgpuAdapterRelease(r->adapter);
    if (r->instance) wgpuInstanceRelease(r->instance);
    free(r);
}

static bool create_tex_2d(
    WGPUDevice dev,
    uint32_t w,
    uint32_t h,
    WGPUTextureFormat fmt,
    WGPUTextureUsage usage,
    WGPUTexture *out_tex,
    WGPUTextureView *out_view
) {
    WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
    td.usage = usage;
    td.dimension = WGPUTextureDimension_2D;
    td.size = (WGPUExtent3D){ .width = w, .height = h, .depthOrArrayLayers = 1u };
    td.format = fmt;
    td.mipLevelCount = 1u;
    td.sampleCount = 1u;
    *out_tex = wgpuDeviceCreateTexture(dev, &td);
    if (!*out_tex) return false;
    *out_view = wgpuTextureCreateView(*out_tex, NULL);
    return *out_view != NULL;
}

static bool create_tex_2d_array_mips(
    WGPUDevice dev,
    uint32_t w,
    uint32_t h,
    uint32_t layers,
    uint32_t mip_levels,
    WGPUTextureFormat fmt,
    WGPUTextureUsage usage,
    WGPUTexture *out_tex,
    WGPUTextureView *out_view
) {
    WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
    td.usage = usage;
    td.dimension = WGPUTextureDimension_2D;
    td.size = (WGPUExtent3D){ .width = w, .height = h, .depthOrArrayLayers = layers };
    td.format = fmt;
    td.mipLevelCount = mip_levels;
    td.sampleCount = 1u;
    *out_tex = wgpuDeviceCreateTexture(dev, &td);
    if (!*out_tex) return false;
    WGPUTextureViewDescriptor vd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
    vd.format = fmt;
    vd.dimension = WGPUTextureViewDimension_2DArray;
    vd.baseMipLevel = 0u;
    vd.mipLevelCount = mip_levels;
    vd.baseArrayLayer = 0u;
    vd.arrayLayerCount = layers;
    vd.aspect = WGPUTextureAspect_All;
    *out_view = wgpuTextureCreateView(*out_tex, &vd);
    return *out_view != NULL;
}

static bool create_tex_2d_array(
    WGPUDevice dev,
    uint32_t w,
    uint32_t h,
    uint32_t layers,
    WGPUTextureFormat fmt,
    WGPUTextureUsage usage,
    WGPUTexture *out_tex,
    WGPUTextureView *out_view
) {
    return create_tex_2d_array_mips(dev, w, h, layers, 1u, fmt, usage, out_tex, out_view);
}

static bool rebuild_scene_bg(TrWgpuRenderer *r) {
    if (!r || !r->device || !r->scene_bgl || !r->albedo_array_view || !r->normal_array_view ||
        !r->pbr_albedo_array_view || !r->pbr_normal_array_view || !r->pbr_aux_array_view ||
        !r->env_pmrem_cube_view) return false;
    if (r->scene_bg) {
        wgpuBindGroupRelease(r->scene_bg);
        r->scene_bg = NULL;
    }
    WGPUBindGroupEntry e[16];
    for (int i = 0; i < 16; i++) e[i] = WGPU_BIND_GROUP_ENTRY_INIT;
    e[0].binding = 0u;  e[0].buffer = r->scene_ubo;       e[0].size = sizeof(TrWgpuSceneParams);
    e[1].binding = 1u;  e[1].buffer = r->instance_buf;    e[1].size = (uint64_t)r->instance_cap * sizeof(TrWgpuInstance);
    e[2].binding = 2u;  e[2].buffer = r->visible_idx_buf; e[2].size = (uint64_t)r->instance_cap * sizeof(uint32_t);
    e[3].binding = 3u;  e[3].buffer = r->lights_buf;      e[3].size = (uint64_t)TR_WGPU_MAX_LIGHTS * sizeof(TrWgpuPointLight);
    e[4].binding = 4u;  e[4].textureView = r->shadow_view;
    e[5].binding = 5u;  e[5].sampler = r->shadow_sampler;
    e[6].binding = 6u;  e[6].textureView = r->albedo_array_view;
    e[7].binding = 7u;  e[7].sampler = r->albedo_sampler;
    e[8].binding = 8u;  e[8].buffer = r->skin_mats_buf;   e[8].size = (uint64_t)TR_WGPU_MAX_SKIN_SLOTS * TR_WGPU_MAX_BONES * 16u * sizeof(float);
    e[9].binding = 9u;  e[9].textureView = r->normal_array_view;
    e[10].binding = 10u; e[10].textureView = r->pbr_albedo_array_view;
    e[11].binding = 11u; e[11].textureView = r->pbr_normal_array_view;
    e[12].binding = 12u; e[12].textureView = r->pbr_aux_array_view;
    e[13].binding = 13u; e[13].sampler = r->pbr_sampler;
    e[14].binding = 14u; e[14].sampler = r->pbr_clamp_sampler;
    e[15].binding = 15u; e[15].textureView = r->env_pmrem_cube_view;
    WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    d.layout = r->scene_bgl; d.entryCount = 16u; d.entries = e;
    r->scene_bg = wgpuDeviceCreateBindGroup(r->device, &d);
    return r->scene_bg != NULL;
}

uint64_t tr_wgpu_create(uint32_t width, uint32_t height, uint32_t instance_cap) {
    if (width == 0u || height == 0u || width > 4096u || height > 4096u) return 0u;
    if (instance_cap == 0u) instance_cap = 4096u;
    if (instance_cap > 65536u) instance_cap = 65536u;

    TrWgpuRenderer *r = (TrWgpuRenderer *)calloc(1u, sizeof(TrWgpuRenderer));
    if (!r) return 0u;
    r->width = width;
    r->height = height;
    r->instance_cap = instance_cap;
    r->draw_meta_scratch = (DrawMetaSlot *)calloc(TR_WGPU_MAX_MESHES, sizeof(DrawMetaSlot));
    r->indirect_scratch = (DrawIndexedIndirectArgs *)calloc(TR_WGPU_MAX_MESHES, sizeof(DrawIndexedIndirectArgs));
    if (!r->draw_meta_scratch || !r->indirect_scratch) { destroy_renderer(r); return 0u; }

    WGPUInstanceDescriptor idesc = WGPU_INSTANCE_DESCRIPTOR_INIT;
    r->instance = wgpuCreateInstance(&idesc);
    if (!r->instance) { destroy_renderer(r); return 0u; }

#ifdef _WIN32
    r->adapter = request_adapter_sync(r->instance, WGPUBackendType_D3D12);
#endif
    if (!r->adapter) r->adapter = request_adapter_sync(r->instance, WGPUBackendType_Undefined);
    if (!r->adapter) { destroy_renderer(r); return 0u; }

    WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
    if (wgpuAdapterGetInfo(r->adapter, &info) == WGPUStatus_Success) {
        r->backend_id = (uint32_t)info.backendType;
        int dlen = (info.device.data && info.device.length > 0u) ? (int)info.device.length : 0;
        const char *dstr = dlen > 0 ? info.device.data : "GPU";
        snprintf(r->adapter_desc, sizeof(r->adapter_desc), "%.*s (%s) [%s]",
                 dlen > 0 ? dlen : 3, dstr, adapter_type_str(info.adapterType), backend_str(info.backendType));
        wgpuAdapterInfoFreeMembers(info);
    } else {
        snprintf(r->adapter_desc, sizeof(r->adapter_desc), "Native WebGPU Adapter");
    }

    DeviceWait dwait = {0};
    atomic_init(&dwait.done, false);
    WGPUDeviceDescriptor ddesc = WGPU_DEVICE_DESCRIPTOR_INIT;
    ddesc.label = make_sv("threert_phase1_device");
    ddesc.uncapturedErrorCallbackInfo.callback = on_uncaptured_error;
    WGPUFeatureName req_bc = WGPUFeatureName_TextureCompressionBC;
    if (wgpuAdapterHasFeature(r->adapter, WGPUFeatureName_TextureCompressionBC)) {
        ddesc.requiredFeatureCount = 1u;
        ddesc.requiredFeatures = &req_bc;
        r->has_bc_compression = true;
    }
    WGPURequestDeviceCallbackInfo dcb = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    dcb.mode = WGPUCallbackMode_AllowSpontaneous;
    dcb.callback = on_device;
    dcb.userdata1 = &dwait;
    wgpuAdapterRequestDevice(r->adapter, &ddesc, dcb);
    for (int i = 0; i < 2000 && !atomic_load_explicit(&dwait.done, memory_order_acquire); i++) {
        wgpuInstanceProcessEvents(r->instance);
#ifdef _WIN32
        if (i >= 16) Sleep(1);
#endif
    }
    r->device = dwait.device;
    if (!r->device) { destroy_renderer(r); return 0u; }
    r->queue = wgpuDeviceGetQueue(r->device);
    if (!r->queue) { destroy_renderer(r); return 0u; }

    // Compile all 9 WGSL modules
    r->sh_cull        = make_wgsl(r->device, "threert_cull", k_wgsl_cull);
    r->sh_scene       = make_wgsl(r->device, "threert_scene", k_wgsl_scene);
    r->sh_shadow_skin = make_wgsl(r->device, "threert_shadow_csm", k_wgsl_shadow_skin);
    r->sh_pmrem       = make_wgsl(r->device, "threert_pmrem", k_wgsl_pmrem);
    r->sh_vfx         = make_wgsl(r->device, "threert_vfx", k_wgsl_vfx);
    r->sh_gtao        = make_wgsl(r->device, "threert_gtao", k_wgsl_gtao);
    r->sh_gtao_blur   = make_wgsl(r->device, "threert_gtao_blur", k_wgsl_gtao_blur);
    r->sh_bloom       = make_wgsl(r->device, "threert_bloom", k_wgsl_bloom);
    r->sh_post        = make_wgsl(r->device, "threert_post", k_wgsl_post);
    if (!r->sh_cull || !r->sh_scene || !r->sh_shadow_skin || !r->sh_pmrem || !r->sh_vfx || !r->sh_gtao || !r->sh_gtao_blur || !r->sh_bloom || !r->sh_post) { destroy_renderer(r); return 0u; }

    // Persistent GPU buffers
    {
        WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
        bd.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
        bd.size = sizeof(TrWgpuSceneParams);
        r->scene_ubo = wgpuDeviceCreateBuffer(r->device, &bd);
        bd.size = sizeof(CullUniforms);
        r->cull_ubo = wgpuDeviceCreateBuffer(r->device, &bd);
        bd.size = (uint64_t)TR_WGPU_MAX_MESHES * sizeof(DrawMetaSlot);
        r->draw_meta_ubo = wgpuDeviceCreateBuffer(r->device, &bd);
        bd.size = sizeof(ShadowPassParams);
        for (uint32_t c = 0u; c < TR_WGPU_CSM_CASCADES; c++) {
            r->shadow_pass_ubos[c] = wgpuDeviceCreateBuffer(r->device, &bd);
        }
        bd.size = sizeof(PmremParams);
        for (uint32_t m = 0u; m < TR_WGPU_PMREM_MIPS; m++) {
            r->pmrem_ubos[m] = wgpuDeviceCreateBuffer(r->device, &bd);
        }
        bd.size = sizeof(BloomStepParams);
        for (int i = 0; i < 7; i++) {
            r->bloom_step_ubos[i] = wgpuDeviceCreateBuffer(r->device, &bd);
        }
    }
    {
        WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
        bd.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst;
        bd.size = (uint64_t)instance_cap * sizeof(TrWgpuInstance);
        r->instance_buf = wgpuDeviceCreateBuffer(r->device, &bd);

        bd.size = (uint64_t)instance_cap * sizeof(uint32_t);
        r->visible_idx_buf = wgpuDeviceCreateBuffer(r->device, &bd);

        bd.size = (uint64_t)TR_WGPU_MAX_LIGHTS * sizeof(TrWgpuPointLight);
        r->lights_buf = wgpuDeviceCreateBuffer(r->device, &bd);

        uint64_t skin_bytes = (uint64_t)TR_WGPU_MAX_SKIN_SLOTS * TR_WGPU_MAX_BONES * 16u * sizeof(float);
        bd.size = skin_bytes;
        r->skin_mats_buf = wgpuDeviceCreateBuffer(r->device, &bd);
        if (r->skin_mats_buf) {
            size_t n_mats = (size_t)TR_WGPU_MAX_SKIN_SLOTS * (size_t)TR_WGPU_MAX_BONES;
            float *id_mats = (float *)calloc(n_mats * 16u, sizeof(float));
            if (id_mats) {
                for (size_t mi = 0u; mi < n_mats; mi++) {
                    id_mats[mi * 16u + 0u] = 1.0f;
                    id_mats[mi * 16u + 5u] = 1.0f;
                    id_mats[mi * 16u + 10u] = 1.0f;
                    id_mats[mi * 16u + 15u] = 1.0f;
                }
                wgpuQueueWriteBuffer(r->queue, r->skin_mats_buf, 0u, id_mats, (size_t)skin_bytes);
                free(id_mats);
            }
        }

        bd.size = (uint64_t)TR_WGPU_MAX_VFX * sizeof(TrWgpuVfxInstance);
        r->vfx_buf = wgpuDeviceCreateBuffer(r->device, &bd);

        bd.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_Indirect | WGPUBufferUsage_CopyDst;
        bd.size = (uint64_t)TR_WGPU_MAX_MESHES * sizeof(DrawIndexedIndirectArgs);
        r->indirect_buf = wgpuDeviceCreateBuffer(r->device, &bd);
    }
    uint32_t unpadded = width * 4u;
    r->padded_row_bytes = (unpadded + 255u) & ~255u;
    r->staging_size = (uint64_t)r->padded_row_bytes * (uint64_t)height;
    {
        WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
        bd.usage = WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead;
        bd.size = r->staging_size;
        r->staging_buf = wgpuDeviceCreateBuffer(r->device, &bd);
    }

    // Samplers
    {
        WGPUSamplerDescriptor sd = WGPU_SAMPLER_DESCRIPTOR_INIT;
        sd.addressModeU = WGPUAddressMode_ClampToEdge;
        sd.addressModeV = WGPUAddressMode_ClampToEdge;
        sd.addressModeW = WGPUAddressMode_ClampToEdge;
        sd.magFilter = WGPUFilterMode_Linear;
        sd.minFilter = WGPUFilterMode_Linear;
        sd.mipmapFilter = WGPUMipmapFilterMode_Linear;
        r->lin_sampler = wgpuDeviceCreateSampler(r->device, &sd);

        sd.compare = WGPUCompareFunction_Less;
        r->shadow_sampler = wgpuDeviceCreateSampler(r->device, &sd);

        WGPUSamplerDescriptor asd = WGPU_SAMPLER_DESCRIPTOR_INIT;
        asd.addressModeU = WGPUAddressMode_Repeat;
        asd.addressModeV = WGPUAddressMode_Repeat;
        asd.addressModeW = WGPUAddressMode_Repeat;
        asd.magFilter = WGPUFilterMode_Linear;
        asd.minFilter = WGPUFilterMode_Linear;
        asd.mipmapFilter = WGPUMipmapFilterMode_Linear;
        asd.maxAnisotropy = 4u;
        r->albedo_sampler = wgpuDeviceCreateSampler(r->device, &asd);

        WGPUSamplerDescriptor psd = WGPU_SAMPLER_DESCRIPTOR_INIT;
        psd.addressModeU = WGPUAddressMode_Repeat;
        psd.addressModeV = WGPUAddressMode_Repeat;
        psd.addressModeW = WGPUAddressMode_Repeat;
        psd.magFilter = WGPUFilterMode_Linear;
        psd.minFilter = WGPUFilterMode_Linear;
        psd.mipmapFilter = WGPUMipmapFilterMode_Linear;
        psd.maxAnisotropy = 8u;
        r->pbr_sampler = wgpuDeviceCreateSampler(r->device, &psd);

        psd.addressModeU = WGPUAddressMode_ClampToEdge;
        psd.addressModeV = WGPUAddressMode_ClampToEdge;
        psd.addressModeW = WGPUAddressMode_ClampToEdge;
        r->pbr_clamp_sampler = wgpuDeviceCreateSampler(r->device, &psd);
    }

    // 256-layer 512x512 sRGB Albedo Array + 256-layer 512x512 Linear Normal+Gloss Array
    // + Dedicated 64-layer 1024x1024 Mipmapped PBR Albedo/Normal Arrays + 64-layer 512x512 ORM/Wear Array!
    WGPUTextureFormat albedo_fmt = r->has_bc_compression ? WGPUTextureFormat_BC3RGBAUnormSrgb : WGPUTextureFormat_RGBA8UnormSrgb;
    WGPUTextureFormat normal_fmt = r->has_bc_compression ? WGPUTextureFormat_BC3RGBAUnorm     : WGPUTextureFormat_RGBA8Unorm;
    if (!create_tex_2d_array(r->device, TR_WGPU_TEX_ARRAY_SIZE, TR_WGPU_TEX_ARRAY_SIZE, TR_WGPU_MAX_TEXTURES,
                             albedo_fmt,
                             WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst,
                             &r->albedo_array_tex, &r->albedo_array_view) ||
        !create_tex_2d_array(r->device, TR_WGPU_TEX_ARRAY_SIZE, TR_WGPU_TEX_ARRAY_SIZE, TR_WGPU_MAX_TEXTURES,
                             normal_fmt,
                             WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst,
                             &r->normal_array_tex, &r->normal_array_view) ||
        !create_tex_2d_array_mips(r->device, TR_WGPU_PBR_TEX_SIZE, TR_WGPU_PBR_TEX_SIZE, TR_WGPU_PBR_LAYERS, TR_WGPU_PBR_MIPS,
                                  albedo_fmt,
                                  WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst,
                                  &r->pbr_albedo_array_tex, &r->pbr_albedo_array_view) ||
        !create_tex_2d_array_mips(r->device, TR_WGPU_PBR_TEX_SIZE, TR_WGPU_PBR_TEX_SIZE, TR_WGPU_PBR_LAYERS, TR_WGPU_PBR_MIPS,
                                  normal_fmt,
                                  WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst,
                                  &r->pbr_normal_array_tex, &r->pbr_normal_array_view) ||
        !create_tex_2d_array_mips(r->device, TR_WGPU_PBR_AUX_SIZE, TR_WGPU_PBR_AUX_SIZE, TR_WGPU_PBR_LAYERS, TR_WGPU_PBR_AUX_MIPS,
                                  normal_fmt,
                                  WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst,
                                  &r->pbr_aux_array_tex, &r->pbr_aux_array_view)) {
        destroy_renderer(r);
        return 0u;
    }
    // Initialize Layer 0 fallback: solid white albedo + flat tangent-space normal (128, 128, 255, 255)
    {
        if (r->has_bc_compression) {
            const uint32_t bw = TR_WGPU_TEX_ARRAY_SIZE / 4u;
            const uint32_t bh = TR_WGPU_TEX_ARRAY_SIZE / 4u;
            const size_t bc_bytes = (size_t)bw * (size_t)bh * 16u;
            uint8_t *buf = (uint8_t *)malloc(bc_bytes);
            if (!buf) { destroy_renderer(r); return 0u; }
            // Solid white BC3 block: alpha=(255,255,0), color=(0xFFFF,0xFFFF,0)
            for (size_t bi = 0u; bi < (size_t)bw * (size_t)bh; bi++) {
                uint8_t *blk = buf + bi * 16u;
                blk[0] = 0xFFu; blk[1] = 0xFFu;
                memset(blk + 2u, 0, 6u);
                blk[8] = 0xFFu; blk[9] = 0xFFu; blk[10] = 0xFFu; blk[11] = 0xFFu;
                memset(blk + 12u, 0, 4u);
            }
            WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
            dst.texture = r->albedo_array_tex;
            dst.mipLevel = 0u;
            dst.origin = (WGPUOrigin3D){ .x = 0u, .y = 0u, .z = 0u };
            dst.aspect = WGPUTextureAspect_All;
            WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
            layout.bytesPerRow = bw * 16u;
            layout.rowsPerImage = bh;
            WGPUExtent3D ext = { .width = TR_WGPU_TEX_ARRAY_SIZE, .height = TR_WGPU_TEX_ARRAY_SIZE, .depthOrArrayLayers = 1u };
            wgpuQueueWriteTexture(r->queue, &dst, buf, bc_bytes, &layout, &ext);

            // Flat normal (128, 128, 255, 255) in RGB565: r5=16 (0x8000), g6=32 (0x0400), b5=31 (0x001F) -> 0x841F
            for (size_t bi = 0u; bi < (size_t)bw * (size_t)bh; bi++) {
                uint8_t *blk = buf + bi * 16u;
                blk[0] = 0xFFu; blk[1] = 0xFFu;
                memset(blk + 2u, 0, 6u);
                blk[8] = 0x1Fu; blk[9] = 0x84u; blk[10] = 0x1Fu; blk[11] = 0x84u;
                memset(blk + 12u, 0, 4u);
            }
            dst.texture = r->normal_array_tex;
            wgpuQueueWriteTexture(r->queue, &dst, buf, bc_bytes, &layout, &ext);
            free(buf);
        } else {
            size_t layer_bytes = (size_t)TR_WGPU_TEX_ARRAY_SIZE * (size_t)TR_WGPU_TEX_ARRAY_SIZE * 4u;
            uint8_t *layer_buf = (uint8_t *)malloc(layer_bytes);
            if (!layer_buf) { destroy_renderer(r); return 0u; }
            memset(layer_buf, 0xFF, layer_bytes);
            WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
            dst.texture = r->albedo_array_tex;
            dst.mipLevel = 0u;
            dst.origin = (WGPUOrigin3D){ .x = 0u, .y = 0u, .z = 0u };
            dst.aspect = WGPUTextureAspect_All;
            WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
            layout.bytesPerRow = TR_WGPU_TEX_ARRAY_SIZE * 4u;
            layout.rowsPerImage = TR_WGPU_TEX_ARRAY_SIZE;
            WGPUExtent3D ext = { .width = TR_WGPU_TEX_ARRAY_SIZE, .height = TR_WGPU_TEX_ARRAY_SIZE, .depthOrArrayLayers = 1u };
            wgpuQueueWriteTexture(r->queue, &dst, layer_buf, layer_bytes, &layout, &ext);

            for (size_t p = 0u; p < (size_t)TR_WGPU_TEX_ARRAY_SIZE * (size_t)TR_WGPU_TEX_ARRAY_SIZE; p++) {
                layer_buf[p * 4u + 0u] = 128u;
                layer_buf[p * 4u + 1u] = 128u;
                layer_buf[p * 4u + 2u] = 255u;
                layer_buf[p * 4u + 3u] = 255u;
            }
            dst.texture = r->normal_array_tex;
            wgpuQueueWriteTexture(r->queue, &dst, layer_buf, layer_bytes, &layout, &ext);
            free(layer_buf);
        }
        // Initialize Layer 0 across all mip levels for dedicated 1024px PBR Albedo/Normal + 512px ORM/Wear arrays
        {
            const uint32_t max_dim = TR_WGPU_PBR_TEX_SIZE;
            size_t max_bytes = r->has_bc_compression ? ((size_t)(max_dim / 4u) * (size_t)(max_dim / 4u) * 16u) : ((size_t)max_dim * (size_t)max_dim * 4u);
            uint8_t *buf = (uint8_t *)malloc(max_bytes);
            if (!buf) { destroy_renderer(r); return 0u; }
            for (uint32_t bank = 0u; bank < 3u; bank++) {
                WGPUTexture ttex = (bank == 0u) ? r->pbr_albedo_array_tex : (bank == 1u) ? r->pbr_normal_array_tex : r->pbr_aux_array_tex;
                uint32_t base_dim = (bank == 2u) ? TR_WGPU_PBR_AUX_SIZE : TR_WGPU_PBR_TEX_SIZE;
                uint32_t mips = (bank == 2u) ? TR_WGPU_PBR_AUX_MIPS : TR_WGPU_PBR_MIPS;
                for (uint32_t mip = 0u; mip < mips; mip++) {
                    uint32_t dim = base_dim >> mip;
                    WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
                    dst.texture = ttex;
                    dst.mipLevel = mip;
                    dst.origin = (WGPUOrigin3D){ .x = 0u, .y = 0u, .z = 0u };
                    dst.aspect = WGPUTextureAspect_All;
                    WGPUExtent3D ext = { .width = dim, .height = dim, .depthOrArrayLayers = 1u };
                    if (r->has_bc_compression) {
                        uint32_t bw = dim / 4u;
                        size_t n_blk = (size_t)bw * (size_t)bw;
                        uint16_t c565 = (bank == 0u) ? 0xFFFFu : (bank == 1u) ? 0x841Fu : 0xFFE0u;
                        for (size_t bi = 0u; bi < n_blk; bi++) {
                            uint8_t *blk = buf + bi * 16u;
                            blk[0] = 0xFFu; blk[1] = 0xFFu;
                            memset(blk + 2u, 0, 6u);
                            blk[8] = (uint8_t)(c565 & 0xFFu); blk[9] = (uint8_t)(c565 >> 8u);
                            blk[10] = blk[8]; blk[11] = blk[9];
                            memset(blk + 12u, 0, 4u);
                        }
                        WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
                        layout.bytesPerRow = bw * 16u;
                        layout.rowsPerImage = bw;
                        wgpuQueueWriteTexture(r->queue, &dst, buf, n_blk * 16u, &layout, &ext);
                    } else {
                        size_t np = (size_t)dim * (size_t)dim;
                        uint8_t rr = (bank == 1u) ? 128u : 255u;
                        uint8_t gg = (bank == 1u) ? 128u : 255u;
                        uint8_t bb = (bank == 2u) ? 0u : 255u;
                        for (size_t p = 0u; p < np; p++) {
                            buf[p * 4u + 0u] = rr; buf[p * 4u + 1u] = gg; buf[p * 4u + 2u] = bb; buf[p * 4u + 3u] = 255u;
                        }
                        WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
                        layout.bytesPerRow = dim * 4u;
                        layout.rowsPerImage = dim;
                        wgpuQueueWriteTexture(r->queue, &dst, buf, np * 4u, &layout, &ext);
                    }
                }
            }
            free(buf);
        }
    }

    // Render target textures: 2048x2048x3 Depth32Float CSM shadow array, 64x64x6x5 Rgba16Float PMREM cubemap, HDR RGBA16Float, Depth24Plus, Bloom pyramid, LDR RGBA8UnormSrgb
    r->gtao_w = (width > 1u) ? (width >> 1u) : 1u;
    r->gtao_h = (height > 1u) ? (height >> 1u) : 1u;
    if (!create_tex_2d_array(r->device, SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, TR_WGPU_CSM_CASCADES, WGPUTextureFormat_Depth32Float,
                             WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding, &r->shadow_tex, &r->shadow_view) ||
        !create_tex_2d(r->device, width, height, WGPUTextureFormat_RGBA16Float,
                       WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding, &r->hdr_tex, &r->hdr_view) ||
        !create_tex_2d(r->device, width, height, WGPUTextureFormat_Depth24Plus,
                       WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding, &r->depth_tex, &r->depth_view) ||
        !create_tex_2d(r->device, r->gtao_w, r->gtao_h, WGPUTextureFormat_RGBA16Float,
                       WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding, &r->gtao_raw_tex, &r->gtao_raw_view) ||
        !create_tex_2d(r->device, r->gtao_w, r->gtao_h, WGPUTextureFormat_RGBA16Float,
                       WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding, &r->gtao_blur_tex, &r->gtao_blur_view) ||
        !create_tex_2d(r->device, width, height, WGPUTextureFormat_RGBA8UnormSrgb,
                       WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc, &r->ldr_tex, &r->ldr_view)) {
        destroy_renderer(r);
        return 0u;
    }
    for (uint32_t c = 0u; c < TR_WGPU_CSM_CASCADES; c++) {
        WGPUTextureViewDescriptor vd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
        vd.format = WGPUTextureFormat_Depth32Float;
        vd.dimension = WGPUTextureViewDimension_2D;
        vd.baseMipLevel = 0u; vd.mipLevelCount = 1u;
        vd.baseArrayLayer = c; vd.arrayLayerCount = 1u;
        vd.aspect = WGPUTextureAspect_DepthOnly;
        r->shadow_cascade_views[c] = wgpuTextureCreateView(r->shadow_tex, &vd);
        if (!r->shadow_cascade_views[c]) { destroy_renderer(r); return 0u; }
    }
    {
        WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
        td.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_StorageBinding;
        td.dimension = WGPUTextureDimension_2D;
        td.size = (WGPUExtent3D){ .width = TR_WGPU_PMREM_SIZE, .height = TR_WGPU_PMREM_SIZE, .depthOrArrayLayers = 6u };
        td.format = WGPUTextureFormat_RGBA16Float;
        td.mipLevelCount = TR_WGPU_PMREM_MIPS;
        td.sampleCount = 1u;
        r->env_pmrem_tex = wgpuDeviceCreateTexture(r->device, &td);
        if (!r->env_pmrem_tex) { destroy_renderer(r); return 0u; }
        WGPUTextureViewDescriptor cvd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
        cvd.format = WGPUTextureFormat_RGBA16Float;
        cvd.dimension = WGPUTextureViewDimension_Cube;
        cvd.baseMipLevel = 0u; cvd.mipLevelCount = TR_WGPU_PMREM_MIPS;
        cvd.baseArrayLayer = 0u; cvd.arrayLayerCount = 6u;
        cvd.aspect = WGPUTextureAspect_All;
        r->env_pmrem_cube_view = wgpuTextureCreateView(r->env_pmrem_tex, &cvd);
        if (!r->env_pmrem_cube_view) { destroy_renderer(r); return 0u; }
        for (uint32_t m = 0u; m < TR_WGPU_PMREM_MIPS; m++) {
            WGPUTextureViewDescriptor mvd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
            mvd.format = WGPUTextureFormat_RGBA16Float;
            mvd.dimension = WGPUTextureViewDimension_2DArray;
            mvd.baseMipLevel = m; mvd.mipLevelCount = 1u;
            mvd.baseArrayLayer = 0u; mvd.arrayLayerCount = 6u;
            mvd.aspect = WGPUTextureAspect_All;
            r->env_pmrem_mip_views[m] = wgpuTextureCreateView(r->env_pmrem_tex, &mvd);
            if (!r->env_pmrem_mip_views[m]) { destroy_renderer(r); return 0u; }
        }
    }

    for (uint32_t m = 0u; m < BLOOM_MIPS; m++) {
        uint32_t mw = width >> (m + 1u);
        uint32_t mh = height >> (m + 1u);
        if (mw < 1u) mw = 1u;
        if (mh < 1u) mh = 1u;
        r->bloom_w[m] = mw;
        r->bloom_h[m] = mh;
        if (!create_tex_2d(r->device, mw, mh, WGPUTextureFormat_RGBA16Float,
                           WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding,
                           &r->bloom_down_tex[m], &r->bloom_down_view[m])) {
            destroy_renderer(r);
            return 0u;
        }
        if (m < BLOOM_MIPS - 1u) {
            if (!create_tex_2d(r->device, mw, mh, WGPUTextureFormat_RGBA16Float,
                               WGPUTextureUsage_StorageBinding | WGPUTextureUsage_TextureBinding,
                               &r->bloom_up_tex[m], &r->bloom_up_view[m])) {
                destroy_renderer(r);
                return 0u;
            }
        }
    }

    // --- Bind Group Layouts & Pipeline Layouts ---
    // 1. Cull compute BGL
    {
        WGPUBindGroupLayoutEntry e[5];
        for (int i = 0; i < 5; i++) e[i] = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        e[0].binding = 0u; e[0].visibility = WGPUShaderStage_Compute; e[0].buffer.type = WGPUBufferBindingType_Uniform;
        e[1].binding = 1u; e[1].visibility = WGPUShaderStage_Compute; e[1].buffer.type = WGPUBufferBindingType_Uniform;
        e[2].binding = 2u; e[2].visibility = WGPUShaderStage_Compute; e[2].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        e[3].binding = 3u; e[3].visibility = WGPUShaderStage_Compute; e[3].buffer.type = WGPUBufferBindingType_Storage;
        e[4].binding = 4u; e[4].visibility = WGPUShaderStage_Compute; e[4].buffer.type = WGPUBufferBindingType_Storage;
        WGPUBindGroupLayoutDescriptor d = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        d.entryCount = 5u; d.entries = e;
        r->cull_bgl = wgpuDeviceCreateBindGroupLayout(r->device, &d);
        WGPUPipelineLayoutDescriptor pl = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
        pl.bindGroupLayoutCount = 1u; pl.bindGroupLayouts = &r->cull_bgl;
        r->cull_pl = wgpuDeviceCreatePipelineLayout(r->device, &pl);
    }
    // 1a. Per-mesh dynamic uniform offset BGL (group 1: works on all DX12/Vulkan/Metal without IndirectFirstInstance)
    {
        WGPUBindGroupLayoutEntry e[1];
        e[0] = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        e[0].binding = 0u;
        e[0].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
        e[0].buffer.type = WGPUBufferBindingType_Uniform;
        e[0].buffer.hasDynamicOffset = WGPU_TRUE;
        e[0].buffer.minBindingSize = 80u;
        WGPUBindGroupLayoutDescriptor d = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        d.entryCount = 1u; d.entries = e;
        r->draw_meta_bgl = wgpuDeviceCreateBindGroupLayout(r->device, &d);
    }
    // 1b. Shadow depth-only BGL (group 0: scene_ubo + instance_buf + skin_mats_buf; group 1: draw_meta_bgl)
    {
        WGPUBindGroupLayoutEntry e[3];
        for (int i = 0; i < 3; i++) e[i] = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        e[0].binding = 0u; e[0].visibility = WGPUShaderStage_Vertex; e[0].buffer.type = WGPUBufferBindingType_Uniform;
        e[1].binding = 1u; e[1].visibility = WGPUShaderStage_Vertex; e[1].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        e[2].binding = 2u; e[2].visibility = WGPUShaderStage_Vertex; e[2].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        WGPUBindGroupLayoutDescriptor d = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        d.entryCount = 3u; d.entries = e;
        r->shadow_bgl = wgpuDeviceCreateBindGroupLayout(r->device, &d);
        WGPUBindGroupLayout bgls[2] = { r->shadow_bgl, r->draw_meta_bgl };
        WGPUPipelineLayoutDescriptor pl = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
        pl.bindGroupLayoutCount = 2u; pl.bindGroupLayouts = bgls;
        r->shadow_pl = wgpuDeviceCreatePipelineLayout(r->device, &pl);
    }
    // 1c. PMREM Environment Cubemap Compute BGL
    {
        WGPUBindGroupLayoutEntry e[2];
        for (int i = 0; i < 2; i++) e[i] = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        e[0].binding = 0u; e[0].visibility = WGPUShaderStage_Compute; e[0].buffer.type = WGPUBufferBindingType_Uniform;
        e[1].binding = 1u; e[1].visibility = WGPUShaderStage_Compute;
        e[1].storageTexture.access = WGPUStorageTextureAccess_WriteOnly;
        e[1].storageTexture.format = WGPUTextureFormat_RGBA16Float;
        e[1].storageTexture.viewDimension = WGPUTextureViewDimension_2DArray;
        WGPUBindGroupLayoutDescriptor d = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        d.entryCount = 2u; d.entries = e;
        r->pmrem_bgl = wgpuDeviceCreateBindGroupLayout(r->device, &d);
        WGPUPipelineLayoutDescriptor pl = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
        pl.bindGroupLayoutCount = 1u; pl.bindGroupLayouts = &r->pmrem_bgl;
        r->pmrem_pl = wgpuDeviceCreatePipelineLayout(r->device, &pl);
    }
    // 2. Scene render BGL (group 0: 16 bindings incl. 3-cascade CSM shadow array + 1024px PBR arrays + PMREM cube; group 1: draw_meta_bgl)
    {
        WGPUBindGroupLayoutEntry e[16];
        for (int i = 0; i < 16; i++) e[i] = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        e[0].binding = 0u;  e[0].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment; e[0].buffer.type = WGPUBufferBindingType_Uniform;
        e[1].binding = 1u;  e[1].visibility = WGPUShaderStage_Vertex; e[1].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        e[2].binding = 2u;  e[2].visibility = WGPUShaderStage_Vertex; e[2].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        e[3].binding = 3u;  e[3].visibility = WGPUShaderStage_Fragment; e[3].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        e[4].binding = 4u;  e[4].visibility = WGPUShaderStage_Fragment; e[4].texture.sampleType = WGPUTextureSampleType_Depth; e[4].texture.viewDimension = WGPUTextureViewDimension_2DArray;
        e[5].binding = 5u;  e[5].visibility = WGPUShaderStage_Fragment; e[5].sampler.type = WGPUSamplerBindingType_Comparison;
        e[6].binding = 6u;  e[6].visibility = WGPUShaderStage_Fragment; e[6].texture.sampleType = WGPUTextureSampleType_Float; e[6].texture.viewDimension = WGPUTextureViewDimension_2DArray;
        e[7].binding = 7u;  e[7].visibility = WGPUShaderStage_Fragment; e[7].sampler.type = WGPUSamplerBindingType_Filtering;
        e[8].binding = 8u;  e[8].visibility = WGPUShaderStage_Vertex; e[8].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        e[9].binding = 9u;  e[9].visibility = WGPUShaderStage_Fragment; e[9].texture.sampleType = WGPUTextureSampleType_Float; e[9].texture.viewDimension = WGPUTextureViewDimension_2DArray;
        e[10].binding = 10u; e[10].visibility = WGPUShaderStage_Fragment; e[10].texture.sampleType = WGPUTextureSampleType_Float; e[10].texture.viewDimension = WGPUTextureViewDimension_2DArray;
        e[11].binding = 11u; e[11].visibility = WGPUShaderStage_Fragment; e[11].texture.sampleType = WGPUTextureSampleType_Float; e[11].texture.viewDimension = WGPUTextureViewDimension_2DArray;
        e[12].binding = 12u; e[12].visibility = WGPUShaderStage_Fragment; e[12].texture.sampleType = WGPUTextureSampleType_Float; e[12].texture.viewDimension = WGPUTextureViewDimension_2DArray;
        e[13].binding = 13u; e[13].visibility = WGPUShaderStage_Fragment; e[13].sampler.type = WGPUSamplerBindingType_Filtering;
        e[14].binding = 14u; e[14].visibility = WGPUShaderStage_Fragment; e[14].sampler.type = WGPUSamplerBindingType_Filtering;
        e[15].binding = 15u; e[15].visibility = WGPUShaderStage_Fragment; e[15].texture.sampleType = WGPUTextureSampleType_Float; e[15].texture.viewDimension = WGPUTextureViewDimension_Cube;
        WGPUBindGroupLayoutDescriptor d = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        d.entryCount = 16u; d.entries = e;
        r->scene_bgl = wgpuDeviceCreateBindGroupLayout(r->device, &d);
        WGPUBindGroupLayout bgls[2] = { r->scene_bgl, r->draw_meta_bgl };
        WGPUPipelineLayoutDescriptor pl = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
        pl.bindGroupLayoutCount = 2u; pl.bindGroupLayouts = bgls;
        r->scene_pl = wgpuDeviceCreatePipelineLayout(r->device, &pl);
    }
    // 2b. Additive HDR VFX BGL & PL (scene_ubo visible in both VS and FS for animated shield/fireball VFX)
    {
        WGPUBindGroupLayoutEntry e[2];
        for (int i = 0; i < 2; i++) e[i] = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        e[0].binding = 0u; e[0].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment; e[0].buffer.type = WGPUBufferBindingType_Uniform;
        e[1].binding = 1u; e[1].visibility = WGPUShaderStage_Vertex; e[1].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
        WGPUBindGroupLayoutDescriptor d = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        d.entryCount = 2u; d.entries = e;
        r->vfx_bgl = wgpuDeviceCreateBindGroupLayout(r->device, &d);
        WGPUPipelineLayoutDescriptor pl = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
        pl.bindGroupLayoutCount = 1u; pl.bindGroupLayouts = &r->vfx_bgl;
        r->vfx_pl = wgpuDeviceCreatePipelineLayout(r->device, &pl);
    }
    // 2c. GTAO Horizon Compute BGL & Depth-Aware Bilateral Blur BGL
    {
        WGPUBindGroupLayoutEntry e[3];
        for (int i = 0; i < 3; i++) e[i] = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        e[0].binding = 0u; e[0].visibility = WGPUShaderStage_Compute; e[0].buffer.type = WGPUBufferBindingType_Uniform;
        e[1].binding = 1u; e[1].visibility = WGPUShaderStage_Compute; e[1].texture.sampleType = WGPUTextureSampleType_Depth; e[1].texture.viewDimension = WGPUTextureViewDimension_2D;
        e[2].binding = 2u; e[2].visibility = WGPUShaderStage_Compute; e[2].storageTexture.access = WGPUStorageTextureAccess_WriteOnly; e[2].storageTexture.format = WGPUTextureFormat_RGBA16Float; e[2].storageTexture.viewDimension = WGPUTextureViewDimension_2D;
        WGPUBindGroupLayoutDescriptor d = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        d.entryCount = 3u; d.entries = e;
        r->gtao_bgl = wgpuDeviceCreateBindGroupLayout(r->device, &d);
        WGPUPipelineLayoutDescriptor pl = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
        pl.bindGroupLayoutCount = 1u; pl.bindGroupLayouts = &r->gtao_bgl;
        r->gtao_pl = wgpuDeviceCreatePipelineLayout(r->device, &pl);
    }
    {
        WGPUBindGroupLayoutEntry e[2];
        for (int i = 0; i < 2; i++) e[i] = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        e[0].binding = 0u; e[0].visibility = WGPUShaderStage_Compute; e[0].texture.sampleType = WGPUTextureSampleType_Float; e[0].texture.viewDimension = WGPUTextureViewDimension_2D;
        e[1].binding = 1u; e[1].visibility = WGPUShaderStage_Compute; e[1].storageTexture.access = WGPUStorageTextureAccess_WriteOnly; e[1].storageTexture.format = WGPUTextureFormat_RGBA16Float; e[1].storageTexture.viewDimension = WGPUTextureViewDimension_2D;
        WGPUBindGroupLayoutDescriptor d = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        d.entryCount = 2u; d.entries = e;
        r->gtao_blur_bgl = wgpuDeviceCreateBindGroupLayout(r->device, &d);
        WGPUPipelineLayoutDescriptor pl = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
        pl.bindGroupLayoutCount = 1u; pl.bindGroupLayouts = &r->gtao_blur_bgl;
        r->gtao_blur_pl = wgpuDeviceCreatePipelineLayout(r->device, &pl);
    }
    // 3. Bloom compute BGL
    {
        WGPUBindGroupLayoutEntry e[5];
        for (int i = 0; i < 5; i++) e[i] = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        e[0].binding = 0u; e[0].visibility = WGPUShaderStage_Compute; e[0].buffer.type = WGPUBufferBindingType_Uniform;
        e[1].binding = 1u; e[1].visibility = WGPUShaderStage_Compute; e[1].texture.sampleType = WGPUTextureSampleType_Float; e[1].texture.viewDimension = WGPUTextureViewDimension_2D;
        e[2].binding = 2u; e[2].visibility = WGPUShaderStage_Compute; e[2].texture.sampleType = WGPUTextureSampleType_Float; e[2].texture.viewDimension = WGPUTextureViewDimension_2D;
        e[3].binding = 3u; e[3].visibility = WGPUShaderStage_Compute; e[3].sampler.type = WGPUSamplerBindingType_Filtering;
        e[4].binding = 4u; e[4].visibility = WGPUShaderStage_Compute; e[4].storageTexture.access = WGPUStorageTextureAccess_WriteOnly; e[4].storageTexture.format = WGPUTextureFormat_RGBA16Float; e[4].storageTexture.viewDimension = WGPUTextureViewDimension_2D;
        WGPUBindGroupLayoutDescriptor d = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        d.entryCount = 5u; d.entries = e;
        r->bloom_bgl = wgpuDeviceCreateBindGroupLayout(r->device, &d);
        WGPUPipelineLayoutDescriptor pl = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
        pl.bindGroupLayoutCount = 1u; pl.bindGroupLayouts = &r->bloom_bgl;
        r->bloom_pl = wgpuDeviceCreatePipelineLayout(r->device, &pl);
    }
    // 4. Post-process BGL (HDR + Bloom + GTAO)
    {
        WGPUBindGroupLayoutEntry e[5];
        for (int i = 0; i < 5; i++) e[i] = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        e[0].binding = 0u; e[0].visibility = WGPUShaderStage_Fragment; e[0].buffer.type = WGPUBufferBindingType_Uniform;
        e[1].binding = 1u; e[1].visibility = WGPUShaderStage_Fragment; e[1].texture.sampleType = WGPUTextureSampleType_Float; e[1].texture.viewDimension = WGPUTextureViewDimension_2D;
        e[2].binding = 2u; e[2].visibility = WGPUShaderStage_Fragment; e[2].texture.sampleType = WGPUTextureSampleType_Float; e[2].texture.viewDimension = WGPUTextureViewDimension_2D;
        e[3].binding = 3u; e[3].visibility = WGPUShaderStage_Fragment; e[3].sampler.type = WGPUSamplerBindingType_Filtering;
        e[4].binding = 4u; e[4].visibility = WGPUShaderStage_Fragment; e[4].texture.sampleType = WGPUTextureSampleType_Float; e[4].texture.viewDimension = WGPUTextureViewDimension_2D;
        WGPUBindGroupLayoutDescriptor d = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
        d.entryCount = 5u; d.entries = e;
        r->post_bgl = wgpuDeviceCreateBindGroupLayout(r->device, &d);
        WGPUPipelineLayoutDescriptor pl = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
        pl.bindGroupLayoutCount = 1u; pl.bindGroupLayouts = &r->post_bgl;
        r->post_pl = wgpuDeviceCreatePipelineLayout(r->device, &pl);
    }

    // --- Bind Groups (cached once!) ---
    {
        WGPUBindGroupEntry e[5];
        for (int i = 0; i < 5; i++) e[i] = WGPU_BIND_GROUP_ENTRY_INIT;
        e[0].binding = 0u; e[0].buffer = r->scene_ubo;       e[0].size = sizeof(TrWgpuSceneParams);
        e[1].binding = 1u; e[1].buffer = r->cull_ubo;        e[1].size = sizeof(CullUniforms);
        e[2].binding = 2u; e[2].buffer = r->instance_buf;    e[2].size = (uint64_t)instance_cap * sizeof(TrWgpuInstance);
        e[3].binding = 3u; e[3].buffer = r->visible_idx_buf; e[3].size = (uint64_t)instance_cap * sizeof(uint32_t);
        e[4].binding = 4u; e[4].buffer = r->indirect_buf;    e[4].size = (uint64_t)TR_WGPU_MAX_MESHES * sizeof(DrawIndexedIndirectArgs);
        WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
        d.layout = r->cull_bgl; d.entryCount = 5u; d.entries = e;
        r->cull_bg = wgpuDeviceCreateBindGroup(r->device, &d);
    }
    {
        WGPUBindGroupEntry e[1];
        e[0] = WGPU_BIND_GROUP_ENTRY_INIT;
        e[0].binding = 0u; e[0].buffer = r->draw_meta_ubo; e[0].size = 80u;
        WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
        d.layout = r->draw_meta_bgl; d.entryCount = 1u; d.entries = e;
        r->draw_meta_bg = wgpuDeviceCreateBindGroup(r->device, &d);
    }
    for (uint32_t c = 0u; c < TR_WGPU_CSM_CASCADES; c++) {
        WGPUBindGroupEntry e[3];
        for (int i = 0; i < 3; i++) e[i] = WGPU_BIND_GROUP_ENTRY_INIT;
        e[0].binding = 0u; e[0].buffer = r->shadow_pass_ubos[c]; e[0].size = sizeof(ShadowPassParams);
        e[1].binding = 1u; e[1].buffer = r->instance_buf;        e[1].size = (uint64_t)instance_cap * sizeof(TrWgpuInstance);
        e[2].binding = 2u; e[2].buffer = r->skin_mats_buf;       e[2].size = (uint64_t)TR_WGPU_MAX_SKIN_SLOTS * TR_WGPU_MAX_BONES * 16u * sizeof(float);
        WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
        d.layout = r->shadow_bgl; d.entryCount = 3u; d.entries = e;
        r->shadow_bgs[c] = wgpuDeviceCreateBindGroup(r->device, &d);
    }
    for (uint32_t m = 0u; m < TR_WGPU_PMREM_MIPS; m++) {
        WGPUBindGroupEntry e[2];
        for (int i = 0; i < 2; i++) e[i] = WGPU_BIND_GROUP_ENTRY_INIT;
        e[0].binding = 0u; e[0].buffer = r->pmrem_ubos[m]; e[0].size = sizeof(PmremParams);
        e[1].binding = 1u; e[1].textureView = r->env_pmrem_mip_views[m];
        WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
        d.layout = r->pmrem_bgl; d.entryCount = 2u; d.entries = e;
        r->pmrem_bgs[m] = wgpuDeviceCreateBindGroup(r->device, &d);
    }
    if (!rebuild_scene_bg(r)) {
        destroy_renderer(r);
        return 0u;
    }
    {
        WGPUBindGroupEntry e[2];
        for (int i = 0; i < 2; i++) e[i] = WGPU_BIND_GROUP_ENTRY_INIT;
        e[0].binding = 0u; e[0].buffer = r->scene_ubo; e[0].size = sizeof(TrWgpuSceneParams);
        e[1].binding = 1u; e[1].buffer = r->vfx_buf;   e[1].size = (uint64_t)TR_WGPU_MAX_VFX * sizeof(TrWgpuVfxInstance);
        WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
        d.layout = r->vfx_bgl; d.entryCount = 2u; d.entries = e;
        r->vfx_bg = wgpuDeviceCreateBindGroup(r->device, &d);
    }
    // 7 bloom pyramid bind groups: 0..3 downsample, 4..6 upsample
    {
        WGPUTextureView src_views[7] = {
            r->hdr_view,
            r->bloom_down_view[0],
            r->bloom_down_view[1],
            r->bloom_down_view[2],
            r->bloom_down_view[3],
            r->bloom_up_view[2],
            r->bloom_up_view[1],
        };
        WGPUTextureView add_views[7] = {
            r->hdr_view,
            r->bloom_down_view[0],
            r->bloom_down_view[1],
            r->bloom_down_view[2],
            r->bloom_down_view[2],
            r->bloom_down_view[1],
            r->bloom_down_view[0],
        };
        WGPUTextureView dst_views[7] = {
            r->bloom_down_view[0],
            r->bloom_down_view[1],
            r->bloom_down_view[2],
            r->bloom_down_view[3],
            r->bloom_up_view[2],
            r->bloom_up_view[1],
            r->bloom_up_view[0],
        };
        uint32_t src_ws[7] = { width, r->bloom_w[0], r->bloom_w[1], r->bloom_w[2], r->bloom_w[3], r->bloom_w[2], r->bloom_w[1] };
        uint32_t src_hs[7] = { height, r->bloom_h[0], r->bloom_h[1], r->bloom_h[2], r->bloom_h[3], r->bloom_h[2], r->bloom_h[1] };
        uint32_t dst_ws[7] = { r->bloom_w[0], r->bloom_w[1], r->bloom_w[2], r->bloom_w[3], r->bloom_w[2], r->bloom_w[1], r->bloom_w[0] };
        uint32_t dst_hs[7] = { r->bloom_h[0], r->bloom_h[1], r->bloom_h[2], r->bloom_h[3], r->bloom_h[2], r->bloom_h[1], r->bloom_h[0] };
        uint32_t modes[7]  = { 0u, 1u, 1u, 1u, 2u, 2u, 2u };

        for (int i = 0; i < 7; i++) {
            BloomStepParams bp = {
                .inv_src_w = 1.0f / (float)src_ws[i],
                .inv_src_h = 1.0f / (float)src_hs[i],
                .threshold = 1.15f,
                .knee = 0.45f,
                .dst_w = dst_ws[i],
                .dst_h = dst_hs[i],
                .mode = modes[i],
                .pad = 0u,
            };
            wgpuQueueWriteBuffer(r->queue, r->bloom_step_ubos[i], 0u, &bp, sizeof(bp));

            WGPUBindGroupEntry e[5];
            for (int k = 0; k < 5; k++) e[k] = WGPU_BIND_GROUP_ENTRY_INIT;
            e[0].binding = 0u; e[0].buffer = r->bloom_step_ubos[i]; e[0].size = sizeof(BloomStepParams);
            e[1].binding = 1u; e[1].textureView = src_views[i];
            e[2].binding = 2u; e[2].textureView = add_views[i];
            e[3].binding = 3u; e[3].sampler = r->lin_sampler;
            e[4].binding = 4u; e[4].textureView = dst_views[i];
            WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
            d.layout = r->bloom_bgl; d.entryCount = 5u; d.entries = e;
            r->bloom_bgs[i] = wgpuDeviceCreateBindGroup(r->device, &d);
        }
    }
    {
        WGPUBindGroupEntry e[3];
        for (int i = 0; i < 3; i++) e[i] = WGPU_BIND_GROUP_ENTRY_INIT;
        e[0].binding = 0u; e[0].buffer = r->scene_ubo; e[0].size = sizeof(TrWgpuSceneParams);
        e[1].binding = 1u; e[1].textureView = r->depth_view;
        e[2].binding = 2u; e[2].textureView = r->gtao_raw_view;
        WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
        d.layout = r->gtao_bgl; d.entryCount = 3u; d.entries = e;
        r->gtao_bg = wgpuDeviceCreateBindGroup(r->device, &d);
    }
    {
        WGPUBindGroupEntry e[2];
        for (int i = 0; i < 2; i++) e[i] = WGPU_BIND_GROUP_ENTRY_INIT;
        e[0].binding = 0u; e[0].textureView = r->gtao_raw_view;
        e[1].binding = 1u; e[1].textureView = r->gtao_blur_view;
        WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
        d.layout = r->gtao_blur_bgl; d.entryCount = 2u; d.entries = e;
        r->gtao_blur_bg = wgpuDeviceCreateBindGroup(r->device, &d);
    }
    {
        WGPUBindGroupEntry e[5];
        for (int i = 0; i < 5; i++) e[i] = WGPU_BIND_GROUP_ENTRY_INIT;
        e[0].binding = 0u; e[0].buffer = r->scene_ubo; e[0].size = sizeof(TrWgpuSceneParams);
        e[1].binding = 1u; e[1].textureView = r->hdr_view;
        e[2].binding = 2u; e[2].textureView = r->bloom_up_view[0];
        e[3].binding = 3u; e[3].sampler = r->lin_sampler;
        e[4].binding = 4u; e[4].textureView = r->gtao_blur_view;
        WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
        d.layout = r->post_bgl; d.entryCount = 5u; d.entries = e;
        r->post_bg = wgpuDeviceCreateBindGroup(r->device, &d);
    }

    // --- Pipelines ---
    {
        WGPUComputePipelineDescriptor cpd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
        cpd.layout = r->cull_pl;
        cpd.compute.module = r->sh_cull;
        cpd.compute.entryPoint = make_sv("cs_cull_indirect");
        r->cull_pso = wgpuDeviceCreateComputePipeline(r->device, &cpd);

        cpd.layout = r->pmrem_pl;
        cpd.compute.module = r->sh_pmrem;
        cpd.compute.entryPoint = make_sv("cs_bake_pmrem");
        r->pmrem_pso = wgpuDeviceCreateComputePipeline(r->device, &cpd);

        cpd.layout = r->gtao_pl;
        cpd.compute.module = r->sh_gtao;
        cpd.compute.entryPoint = make_sv("cs_gtao");
        r->gtao_pso = wgpuDeviceCreateComputePipeline(r->device, &cpd);

        cpd.layout = r->gtao_blur_pl;
        cpd.compute.module = r->sh_gtao_blur;
        cpd.compute.entryPoint = make_sv("cs_gtao_blur");
        r->gtao_blur_pso = wgpuDeviceCreateComputePipeline(r->device, &cpd);

        cpd.layout = r->bloom_pl;
        cpd.compute.module = r->sh_bloom;
        cpd.compute.entryPoint = make_sv("cs_bloom");
        r->bloom_pso = wgpuDeviceCreateComputePipeline(r->device, &cpd);
    }

    WGPUVertexAttribute vattrs[3];
    for (int i = 0; i < 3; i++) vattrs[i] = WGPU_VERTEX_ATTRIBUTE_INIT;
    vattrs[0].format = WGPUVertexFormat_Float32x3; vattrs[0].offset = 0u;  vattrs[0].shaderLocation = 0u;
    vattrs[1].format = WGPUVertexFormat_Float32x3; vattrs[1].offset = 12u; vattrs[1].shaderLocation = 1u;
    vattrs[2].format = WGPUVertexFormat_Float32x2; vattrs[2].offset = 24u; vattrs[2].shaderLocation = 2u;
    WGPUVertexBufferLayout vbl = WGPU_VERTEX_BUFFER_LAYOUT_INIT;
    vbl.stepMode = WGPUVertexStepMode_Vertex;
    vbl.arrayStride = sizeof(TrWgpuVertex);
    vbl.attributeCount = 3u;
    vbl.attributes = vattrs;

    WGPUVertexAttribute svattrs[5];
    for (int i = 0; i < 5; i++) svattrs[i] = WGPU_VERTEX_ATTRIBUTE_INIT;
    svattrs[0].format = WGPUVertexFormat_Float32x3; svattrs[0].offset = 0u;  svattrs[0].shaderLocation = 0u;
    svattrs[1].format = WGPUVertexFormat_Float32x3; svattrs[1].offset = 12u; svattrs[1].shaderLocation = 1u;
    svattrs[2].format = WGPUVertexFormat_Float32x2; svattrs[2].offset = 24u; svattrs[2].shaderLocation = 2u;
    svattrs[3].format = WGPUVertexFormat_Uint32x4;  svattrs[3].offset = 32u; svattrs[3].shaderLocation = 3u;
    svattrs[4].format = WGPUVertexFormat_Float32x4; svattrs[4].offset = 48u; svattrs[4].shaderLocation = 4u;
    WGPUVertexBufferLayout svbl = WGPU_VERTEX_BUFFER_LAYOUT_INIT;
    svbl.stepMode = WGPUVertexStepMode_Vertex;
    svbl.arrayStride = sizeof(TrWgpuSkinnedVertex);
    svbl.attributeCount = 5u;
    svbl.attributes = svattrs;

    WGPUVertexAttribute pvattrs[6];
    for (int i = 0; i < 6; i++) pvattrs[i] = WGPU_VERTEX_ATTRIBUTE_INIT;
    pvattrs[0].format = WGPUVertexFormat_Float32x3; pvattrs[0].offset = 0u;  pvattrs[0].shaderLocation = 0u;
    pvattrs[1].format = WGPUVertexFormat_Float32x3; pvattrs[1].offset = 12u; pvattrs[1].shaderLocation = 1u;
    pvattrs[2].format = WGPUVertexFormat_Float32x2; pvattrs[2].offset = 24u; pvattrs[2].shaderLocation = 2u;
    pvattrs[3].format = WGPUVertexFormat_Float32x2; pvattrs[3].offset = 32u; pvattrs[3].shaderLocation = 3u;
    pvattrs[4].format = WGPUVertexFormat_Uint32;    pvattrs[4].offset = 40u; pvattrs[4].shaderLocation = 4u;
    pvattrs[5].format = WGPUVertexFormat_Uint32;    pvattrs[5].offset = 44u; pvattrs[5].shaderLocation = 5u;
    WGPUVertexBufferLayout pvbl = WGPU_VERTEX_BUFFER_LAYOUT_INIT;
    pvbl.stepMode = WGPUVertexStepMode_Vertex;
    pvbl.arrayStride = sizeof(TrWgpuPbrVertex);
    pvbl.attributeCount = 6u;
    pvbl.attributes = pvattrs;

    // Shadow depth-only pipelines (rigid + GPU-skinned + extended PBR 48B)
    {
        WGPUDepthStencilState ds = WGPU_DEPTH_STENCIL_STATE_INIT;
        ds.format = WGPUTextureFormat_Depth32Float;
        ds.depthWriteEnabled = WGPUOptionalBool_True;
        ds.depthCompare = WGPUCompareFunction_Less;
        ds.depthBias = 2;
        ds.depthBiasSlopeScale = 2.0f;

        WGPURenderPipelineDescriptor rpd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        rpd.layout = r->shadow_pl;
        rpd.vertex.module = r->sh_shadow_skin;
        rpd.vertex.entryPoint = make_sv("vs_shadow");
        rpd.vertex.bufferCount = 1u;
        rpd.vertex.buffers = &vbl;
        rpd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
        rpd.primitive.cullMode = WGPUCullMode_None;
        rpd.depthStencil = &ds;
        rpd.multisample.count = 1u;
        rpd.multisample.mask = 0xFFFFFFFFu;
        rpd.fragment = NULL;
        r->shadow_pso = wgpuDeviceCreateRenderPipeline(r->device, &rpd);

        rpd.vertex.module = r->sh_shadow_skin;
        rpd.vertex.entryPoint = make_sv("vs_shadow_skinned");
        rpd.vertex.buffers = &svbl;
        r->shadow_skinned_pso = wgpuDeviceCreateRenderPipeline(r->device, &rpd);

        rpd.vertex.module = r->sh_shadow_skin;
        rpd.vertex.entryPoint = make_sv("vs_shadow_pbr");
        rpd.vertex.buffers = &pvbl;
        r->shadow_pbr_pso = wgpuDeviceCreateRenderPipeline(r->device, &rpd);
    }
    // HDR Sky pipeline
    {
        WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
        target.format = WGPUTextureFormat_RGBA16Float;
        target.writeMask = WGPUColorWriteMask_All;
        WGPUFragmentState frag = WGPU_FRAGMENT_STATE_INIT;
        frag.module = r->sh_scene; frag.entryPoint = make_sv("fs_sky");
        frag.targetCount = 1u; frag.targets = &target;
        WGPUDepthStencilState ds = WGPU_DEPTH_STENCIL_STATE_INIT;
        ds.format = WGPUTextureFormat_Depth24Plus;
        ds.depthWriteEnabled = WGPUOptionalBool_False;
        ds.depthCompare = WGPUCompareFunction_LessEqual;

        WGPURenderPipelineDescriptor rpd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        rpd.layout = r->scene_pl;
        rpd.vertex.module = r->sh_scene; rpd.vertex.entryPoint = make_sv("vs_sky");
        rpd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
        rpd.primitive.cullMode = WGPUCullMode_None;
        rpd.depthStencil = &ds;
        rpd.multisample.count = 1u; rpd.multisample.mask = 0xFFFFFFFFu;
        rpd.fragment = &frag;
        r->sky_pso = wgpuDeviceCreateRenderPipeline(r->device, &rpd);
    }
    // HDR Instanced PBR pipeline
    {
        WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
        target.format = WGPUTextureFormat_RGBA16Float;
        target.writeMask = WGPUColorWriteMask_All;
        WGPUFragmentState frag = WGPU_FRAGMENT_STATE_INIT;
        frag.module = r->sh_scene; frag.entryPoint = make_sv("fs_pbr");
        frag.targetCount = 1u; frag.targets = &target;
        WGPUDepthStencilState ds = WGPU_DEPTH_STENCIL_STATE_INIT;
        ds.format = WGPUTextureFormat_Depth24Plus;
        ds.depthWriteEnabled = WGPUOptionalBool_True;
        ds.depthCompare = WGPUCompareFunction_Less;

        WGPURenderPipelineDescriptor rpd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        rpd.layout = r->scene_pl;
        rpd.vertex.module = r->sh_scene; rpd.vertex.entryPoint = make_sv("vs_pbr");
        rpd.vertex.bufferCount = 1u; rpd.vertex.buffers = &vbl;
        rpd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
        rpd.primitive.frontFace = WGPUFrontFace_CCW;
        rpd.primitive.cullMode = WGPUCullMode_None;
        rpd.depthStencil = &ds;
        rpd.multisample.count = 1u; rpd.multisample.mask = 0xFFFFFFFFu;
        rpd.fragment = &frag;
        r->pbr_pso = wgpuDeviceCreateRenderPipeline(r->device, &rpd);

        rpd.vertex.entryPoint = make_sv("vs_pbr_skinned");
        rpd.vertex.buffers = &svbl;
        r->pbr_skinned_pso = wgpuDeviceCreateRenderPipeline(r->device, &rpd);

        frag.entryPoint = make_sv("fs_pbr_ext");
        rpd.vertex.entryPoint = make_sv("vs_pbr_ext");
        rpd.vertex.buffers = &pvbl;
        r->pbr_ext_pso = wgpuDeviceCreateRenderPipeline(r->device, &rpd);
    }
    // Additive HDR Volumetric VFX pipeline (Pass 3b: depth-tested, depthWrite=false, additive One+One -> RGBA16Float)
    {
        WGPUBlendState blend = {
            .color = { .operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One, .dstFactor = WGPUBlendFactor_One },
            .alpha = { .operation = WGPUBlendOperation_Add, .srcFactor = WGPUBlendFactor_One, .dstFactor = WGPUBlendFactor_One },
        };
        WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
        target.format = WGPUTextureFormat_RGBA16Float;
        target.blend = &blend;
        target.writeMask = WGPUColorWriteMask_All;
        WGPUFragmentState frag = WGPU_FRAGMENT_STATE_INIT;
        frag.module = r->sh_vfx; frag.entryPoint = make_sv("fs_vfx");
        frag.targetCount = 1u; frag.targets = &target;
        WGPUDepthStencilState ds = WGPU_DEPTH_STENCIL_STATE_INIT;
        ds.format = WGPUTextureFormat_Depth24Plus;
        ds.depthWriteEnabled = WGPUOptionalBool_False;
        ds.depthCompare = WGPUCompareFunction_Less;

        WGPURenderPipelineDescriptor rpd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        rpd.layout = r->vfx_pl;
        rpd.vertex.module = r->sh_vfx; rpd.vertex.entryPoint = make_sv("vs_vfx");
        rpd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
        rpd.primitive.cullMode = WGPUCullMode_None;
        rpd.depthStencil = &ds;
        rpd.multisample.count = 1u; rpd.multisample.mask = 0xFFFFFFFFu;
        rpd.fragment = &frag;
        r->vfx_pso = wgpuDeviceCreateRenderPipeline(r->device, &rpd);
    }
    // Filmic AgX/ACES Post pipeline -> RGBA8UnormSrgb
    {
        WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
        target.format = WGPUTextureFormat_RGBA8UnormSrgb;
        target.writeMask = WGPUColorWriteMask_All;
        WGPUFragmentState frag = WGPU_FRAGMENT_STATE_INIT;
        frag.module = r->sh_post; frag.entryPoint = make_sv("fs_post");
        frag.targetCount = 1u; frag.targets = &target;

        WGPURenderPipelineDescriptor rpd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        rpd.layout = r->post_pl;
        rpd.vertex.module = r->sh_post; rpd.vertex.entryPoint = make_sv("vs_post");
        rpd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
        rpd.primitive.cullMode = WGPUCullMode_None;
        rpd.multisample.count = 1u; rpd.multisample.mask = 0xFFFFFFFFu;
        rpd.fragment = &frag;
        r->post_pso = wgpuDeviceCreateRenderPipeline(r->device, &rpd);
    }

    if (!r->cull_pso || !r->pmrem_pso || !r->gtao_pso || !r->gtao_blur_pso || !r->bloom_pso || !r->shadow_pso || !r->shadow_skinned_pso || !r->shadow_pbr_pso ||
        !r->sky_pso || !r->pbr_pso || !r->pbr_skinned_pso || !r->pbr_ext_pso || !r->vfx_pso || !r->post_pso) {
        destroy_renderer(r);
        return 0u;
    }
    return (uint64_t)(uintptr_t)r;
}

uint64_t tr_wgpu_adapter_info(uint64_t handle, uint8_t *out, size_t out_len) {
    if (handle == 0u || !out || out_len == 0u) return 0u;
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    size_t n = strlen(r->adapter_desc);
    if (n > out_len) n = out_len;
    memcpy(out, r->adapter_desc, n);
    return (uint64_t)n;
}

uint32_t tr_wgpu_backend_id(uint64_t handle) {
    if (handle == 0u) return 0u;
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    return r->backend_id;
}

uint32_t tr_wgpu_upload_mesh(
    uint64_t handle,
    uint32_t slot,
    const TrWgpuVertex *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count
) {
    if (handle == 0u || slot >= TR_WGPU_MAX_MESHES || !vertices || !indices || vertex_count == 0u || index_count == 0u) {
        return 0u;
    }
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    MeshSlot *ms = &r->meshes[slot];
    if (ms->vbuf) { wgpuBufferRelease(ms->vbuf); ms->vbuf = NULL; }
    if (ms->ibuf) { wgpuBufferRelease(ms->ibuf); ms->ibuf = NULL; }

    size_t vsize = vertex_count * sizeof(TrWgpuVertex);
    size_t isize = index_count * sizeof(uint32_t);
    WGPUBufferDescriptor vbd = WGPU_BUFFER_DESCRIPTOR_INIT;
    vbd.usage = WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst;
    vbd.size = (uint64_t)((vsize + 3u) & ~3u);
    ms->vbuf = wgpuDeviceCreateBuffer(r->device, &vbd);

    WGPUBufferDescriptor ibd = WGPU_BUFFER_DESCRIPTOR_INIT;
    ibd.usage = WGPUBufferUsage_Index | WGPUBufferUsage_CopyDst;
    ibd.size = (uint64_t)((isize + 3u) & ~3u);
    ms->ibuf = wgpuDeviceCreateBuffer(r->device, &ibd);
    if (!ms->vbuf || !ms->ibuf) return 0u;

    wgpuQueueWriteBuffer(r->queue, ms->vbuf, 0u, vertices, vsize);
    wgpuQueueWriteBuffer(r->queue, ms->ibuf, 0u, indices, isize);
    ms->vertex_count = (uint32_t)vertex_count;
    ms->index_count = (uint32_t)index_count;
    float max_r2 = 1.0f;
    for (size_t i = 0u; i < vertex_count; i++) {
        float px = vertices[i].pos[0];
        float py = vertices[i].pos[1];
        float pz = vertices[i].pos[2];
        float r2 = px * px + py * py + pz * pz;
        if (r2 > max_r2) max_r2 = r2;
    }
    ms->bound_radius = sqrtf(max_r2) * 1.1f;
    ms->mesh_kind = 0u;
    ms->is_skinned = false;
    ms->skin_slot = 0u;
    return 1u;
}

uint32_t tr_wgpu_upload_pbr_mesh(
    uint64_t handle,
    uint32_t slot,
    const TrWgpuPbrVertex *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count
) {
    if (handle == 0u || slot >= TR_WGPU_MAX_MESHES || !vertices || !indices || vertex_count == 0u || index_count == 0u) {
        return 0u;
    }
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    MeshSlot *ms = &r->meshes[slot];
    if (ms->vbuf) { wgpuBufferRelease(ms->vbuf); ms->vbuf = NULL; }
    if (ms->ibuf) { wgpuBufferRelease(ms->ibuf); ms->ibuf = NULL; }

    size_t vsize = vertex_count * sizeof(TrWgpuPbrVertex);
    size_t isize = index_count * sizeof(uint32_t);
    WGPUBufferDescriptor vbd = WGPU_BUFFER_DESCRIPTOR_INIT;
    vbd.usage = WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst;
    vbd.size = (uint64_t)((vsize + 3u) & ~3u);
    ms->vbuf = wgpuDeviceCreateBuffer(r->device, &vbd);

    WGPUBufferDescriptor ibd = WGPU_BUFFER_DESCRIPTOR_INIT;
    ibd.usage = WGPUBufferUsage_Index | WGPUBufferUsage_CopyDst;
    ibd.size = (uint64_t)((isize + 3u) & ~3u);
    ms->ibuf = wgpuDeviceCreateBuffer(r->device, &ibd);
    if (!ms->vbuf || !ms->ibuf) return 0u;

    wgpuQueueWriteBuffer(r->queue, ms->vbuf, 0u, vertices, vsize);
    wgpuQueueWriteBuffer(r->queue, ms->ibuf, 0u, indices, isize);
    ms->vertex_count = (uint32_t)vertex_count;
    ms->index_count = (uint32_t)index_count;
    float max_r2 = 1.0f;
    for (size_t i = 0u; i < vertex_count; i++) {
        float px = vertices[i].pos[0];
        float py = vertices[i].pos[1];
        float pz = vertices[i].pos[2];
        float r2 = px * px + py * py + pz * pz;
        if (r2 > max_r2) max_r2 = r2;
    }
    ms->bound_radius = sqrtf(max_r2) * 1.1f;
    ms->mesh_kind = 2u;
    ms->is_skinned = false;
    ms->skin_slot = 0u;
    return 1u;
}

uint32_t tr_wgpu_set_mesh_material(
    uint64_t handle,
    uint32_t slot,
    const TrWgpuMeshMaterial *mat
) {
    if (handle == 0u || slot >= TR_WGPU_MAX_MESHES || !mat) return 0u;
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    r->meshes[slot].mat = *mat;
    return 1u;
}

uint32_t tr_wgpu_upload_skinned_mesh(
    uint64_t handle,
    uint32_t slot,
    uint32_t skin_slot,
    float bound_radius,
    const TrWgpuSkinnedVertex *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count
) {
    if (handle == 0u || slot >= TR_WGPU_MAX_MESHES || skin_slot >= TR_WGPU_MAX_SKIN_SLOTS ||
        !vertices || !indices || vertex_count == 0u || index_count == 0u) {
        return 0u;
    }
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    MeshSlot *ms = &r->meshes[slot];
    if (ms->vbuf) { wgpuBufferRelease(ms->vbuf); ms->vbuf = NULL; }
    if (ms->ibuf) { wgpuBufferRelease(ms->ibuf); ms->ibuf = NULL; }

    size_t vsize = vertex_count * sizeof(TrWgpuSkinnedVertex);
    size_t isize = index_count * sizeof(uint32_t);
    WGPUBufferDescriptor vbd = WGPU_BUFFER_DESCRIPTOR_INIT;
    vbd.usage = WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst;
    vbd.size = (uint64_t)((vsize + 3u) & ~3u);
    ms->vbuf = wgpuDeviceCreateBuffer(r->device, &vbd);

    WGPUBufferDescriptor ibd = WGPU_BUFFER_DESCRIPTOR_INIT;
    ibd.usage = WGPUBufferUsage_Index | WGPUBufferUsage_CopyDst;
    ibd.size = (uint64_t)((isize + 3u) & ~3u);
    ms->ibuf = wgpuDeviceCreateBuffer(r->device, &ibd);
    if (!ms->vbuf || !ms->ibuf) return 0u;

    wgpuQueueWriteBuffer(r->queue, ms->vbuf, 0u, vertices, vsize);
    wgpuQueueWriteBuffer(r->queue, ms->ibuf, 0u, indices, isize);
    ms->vertex_count = (uint32_t)vertex_count;
    ms->index_count = (uint32_t)index_count;
    ms->skin_slot = skin_slot;
    ms->mesh_kind = 1u;
    ms->is_skinned = true;
    if (bound_radius > 0.0f) {
        ms->bound_radius = bound_radius;
    } else {
        float max_r2 = 1.0f;
        for (size_t i = 0u; i < vertex_count; i++) {
            float px = vertices[i].pos[0];
            float py = vertices[i].pos[1];
            float pz = vertices[i].pos[2];
            float r2 = px * px + py * py + pz * pz;
            if (r2 > max_r2) max_r2 = r2;
        }
        ms->bound_radius = sqrtf(max_r2) * 1.1f;
    }
    return 1u;
}

uint32_t tr_wgpu_update_skin_palette(
    uint64_t handle,
    uint32_t skin_slot,
    const float *mat_floats,
    size_t float_count
) {
    if (handle == 0u || skin_slot >= TR_WGPU_MAX_SKIN_SLOTS || !mat_floats || float_count < 16u) {
        return 0u;
    }
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    if (!r->skin_mats_buf) return 0u;
    size_t max_floats = (size_t)TR_WGPU_MAX_BONES * 16u;
    size_t copy_floats = float_count > max_floats ? max_floats : (float_count & ~15u);
    if (copy_floats < 16u) return 0u;
    uint64_t dst_off = (uint64_t)skin_slot * (uint64_t)TR_WGPU_MAX_BONES * 16u * sizeof(float);
    wgpuQueueWriteBuffer(r->queue, r->skin_mats_buf, dst_off, mat_floats, copy_floats * sizeof(float));
    return 1u;
}

static inline uint16_t pack_rgb565_u8(uint8_t cr, uint8_t cg, uint8_t cb) {
    return (uint16_t)((((uint32_t)cr >> 3u) << 11u) | (((uint32_t)cg >> 2u) << 5u) | ((uint32_t)cb >> 3u));
}

static inline void unpack_rgb565_u8(uint16_t c, uint8_t *or_, uint8_t *og, uint8_t *ob) {
    uint32_t r5 = ((uint32_t)c >> 11u) & 31u;
    uint32_t g6 = ((uint32_t)c >> 5u) & 63u;
    uint32_t b5 = (uint32_t)c & 31u;
    *or_ = (uint8_t)((r5 << 3u) | (r5 >> 2u));
    *og  = (uint8_t)((g6 << 2u) | (g6 >> 4u));
    *ob  = (uint8_t)((b5 << 3u) | (b5 >> 2u));
}

static inline uint32_t rd_u32_le(const uint8_t *p, size_t off) {
    return (uint32_t)p[off] | ((uint32_t)p[off + 1u] << 8u) | ((uint32_t)p[off + 2u] << 16u) | ((uint32_t)p[off + 3u] << 24u);
}

static inline uint16_t rd_u16_le(const uint8_t *p, size_t off) {
    return (uint16_t)((uint32_t)p[off] | ((uint32_t)p[off + 1u] << 8u));
}

// Fast bounding-box 4x4 BC3 (DXT5) block compressor (exact on solid colors & smooth gradients).
static void encode_block_4x4_bc3(const uint8_t block_rgba[64], uint8_t out[16]) {
    uint8_t min_r = 255u, min_g = 255u, min_b = 255u, min_a = 255u;
    uint8_t max_r = 0u,   max_g = 0u,   max_b = 0u,   max_a = 0u;
    for (uint32_t p = 0u; p < 16u; p++) {
        uint8_t pr = block_rgba[p * 4u + 0u];
        uint8_t pg = block_rgba[p * 4u + 1u];
        uint8_t pb = block_rgba[p * 4u + 2u];
        uint8_t pa = block_rgba[p * 4u + 3u];
        if (pr < min_r) min_r = pr;
        if (pr > max_r) max_r = pr;
        if (pg < min_g) min_g = pg;
        if (pg > max_g) max_g = pg;
        if (pb < min_b) min_b = pb;
        if (pb > max_b) max_b = pb;
        if (pa < min_a) min_a = pa;
        if (pa > max_a) max_a = pa;
    }

    // 1. Alpha block (8 bytes, 8-level interpolation when max_a > min_a)
    out[0] = max_a;
    out[1] = min_a;
    if (max_a == min_a) {
        memset(out + 2u, 0, 6u);
    } else {
        uint32_t atbl[8];
        atbl[0] = max_a;
        atbl[1] = min_a;
        atbl[2] = (6u * max_a + 1u * min_a) / 7u;
        atbl[3] = (5u * max_a + 2u * min_a) / 7u;
        atbl[4] = (4u * max_a + 3u * min_a) / 7u;
        atbl[5] = (3u * max_a + 4u * min_a) / 7u;
        atbl[6] = (2u * max_a + 5u * min_a) / 7u;
        atbl[7] = (1u * max_a + 6u * min_a) / 7u;
        uint64_t asel = 0u;
        for (uint32_t p = 0u; p < 16u; p++) {
            int32_t av = (int32_t)block_rgba[p * 4u + 3u];
            uint32_t best_ai = 0u;
            int32_t best_ad = 1000000;
            for (uint32_t ai = 0u; ai < 8u; ai++) {
                int32_t d = av - (int32_t)atbl[ai];
                if (d < 0) d = -d;
                if (d < best_ad) { best_ad = d; best_ai = ai; }
            }
            asel |= ((uint64_t)best_ai << (p * 3u));
        }
        for (uint32_t ab = 0u; ab < 6u; ab++) {
            out[2u + ab] = (uint8_t)((asel >> (ab * 8u)) & 0xFFu);
        }
    }

    // 2. Color block (8 bytes, van Waveren inset bounding box + 4-color palette)
    uint8_t ir = (uint8_t)((max_r - min_r) >> 4u);
    uint8_t ig = (uint8_t)((max_g - min_g) >> 4u);
    uint8_t ib = (uint8_t)((max_b - min_b) >> 4u);
    uint8_t hi_r = (uint8_t)(max_r - ir);
    uint8_t hi_g = (uint8_t)(max_g - ig);
    uint8_t hi_b = (uint8_t)(max_b - ib);
    uint8_t lo_r = (uint8_t)(min_r + ir);
    uint8_t lo_g = (uint8_t)(min_g + ig);
    uint8_t lo_b = (uint8_t)(min_b + ib);
    uint16_t c0 = pack_rgb565_u8(hi_r, hi_g, hi_b);
    uint16_t c1 = pack_rgb565_u8(lo_r, lo_g, lo_b);
    if (c0 < c1) {
        uint16_t tmp = c0; c0 = c1; c1 = tmp;
    }
    out[8]  = (uint8_t)(c0 & 0xFFu);
    out[9]  = (uint8_t)(c0 >> 8u);
    out[10] = (uint8_t)(c1 & 0xFFu);
    out[11] = (uint8_t)(c1 >> 8u);
    if (c0 == c1) {
        memset(out + 12u, 0, 4u);
    } else {
        uint8_t pr[4], pg[4], pb[4];
        unpack_rgb565_u8(c0, &pr[0], &pg[0], &pb[0]);
        unpack_rgb565_u8(c1, &pr[1], &pg[1], &pb[1]);
        pr[2] = (uint8_t)((2u * pr[0] + pr[1]) / 3u);
        pg[2] = (uint8_t)((2u * pg[0] + pg[1]) / 3u);
        pb[2] = (uint8_t)((2u * pb[0] + pb[1]) / 3u);
        pr[3] = (uint8_t)((pr[0] + 2u * pr[1]) / 3u);
        pg[3] = (uint8_t)((pg[0] + 2u * pg[1]) / 3u);
        pb[3] = (uint8_t)((pb[0] + 2u * pb[1]) / 3u);
        uint32_t codes = 0u;
        for (uint32_t p = 0u; p < 16u; p++) {
            int32_t vr = (int32_t)block_rgba[p * 4u + 0u];
            int32_t vg = (int32_t)block_rgba[p * 4u + 1u];
            int32_t vb = (int32_t)block_rgba[p * 4u + 2u];
            uint32_t best_ci = 0u;
            int32_t best_cd = 1000000000;
            for (uint32_t ci = 0u; ci < 4u; ci++) {
                int32_t dr = vr - (int32_t)pr[ci];
                int32_t dg = vg - (int32_t)pg[ci];
                int32_t db = vb - (int32_t)pb[ci];
                int32_t d2 = dr * dr + dg * dg + db * db;
                if (d2 < best_cd) { best_cd = d2; best_ci = ci; }
            }
            codes |= (best_ci << (p * 2u));
        }
        out[12] = (uint8_t)(codes & 0xFFu);
        out[13] = (uint8_t)((codes >> 8u) & 0xFFu);
        out[14] = (uint8_t)((codes >> 16u) & 0xFFu);
        out[15] = (uint8_t)((codes >> 24u) & 0xFFu);
    }
}

static void encode_image_512_bc3(const uint8_t *rgba, uint8_t *out_bc3) {
    const uint32_t tw = TR_WGPU_TEX_ARRAY_SIZE;
    const uint32_t bw = tw / 4u;
    uint8_t blk_rgba[64];
    for (uint32_t by = 0u; by < bw; by++) {
        for (uint32_t bx = 0u; bx < bw; bx++) {
            for (uint32_t py = 0u; py < 4u; py++) {
                const uint8_t *src = rgba + ((size_t)(by * 4u + py) * (size_t)tw + (size_t)(bx * 4u)) * 4u;
                memcpy(blk_rgba + py * 16u, src, 16u);
            }
            encode_block_4x4_bc3(blk_rgba, out_bc3 + ((size_t)by * (size_t)bw + (size_t)bx) * 16u);
        }
    }
}

static uint32_t upload_rgba_layer(
    TrWgpuRenderer *r,
    WGPUTexture target_tex,
    uint32_t slot,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba,
    size_t rgba_len
) {
    if (!r || !target_tex || slot == 0u || slot >= TR_WGPU_MAX_TEXTURES ||
        width == 0u || height == 0u || width > 4096u || height > 4096u || !rgba) {
        return 0u;
    }
    size_t need = (size_t)width * (size_t)height * 4u;
    if (rgba_len < need) return 0u;

    const uint32_t tw = TR_WGPU_TEX_ARRAY_SIZE;
    const uint32_t th = TR_WGPU_TEX_ARRAY_SIZE;
    const size_t dst_bytes = (size_t)tw * (size_t)th * 4u;
    const uint8_t *upload_ptr = rgba;
    uint8_t *resampled = NULL;

    if (width != tw || height != th) {
        resampled = (uint8_t *)malloc(dst_bytes);
        if (!resampled) return 0u;
        const float sx_scale = (float)width / (float)tw;
        const float sy_scale = (float)height / (float)th;
        for (uint32_t y = 0u; y < th; y++) {
            float fy = ((float)y + 0.5f) * sy_scale - 0.5f;
            if (fy < 0.0f) fy = 0.0f;
            uint32_t y0 = (uint32_t)fy;
            if (y0 >= height) y0 = height - 1u;
            uint32_t y1 = (y0 + 1u < height) ? (y0 + 1u) : (height - 1u);
            float wy = fy - (float)y0;
            if (wy < 0.0f) wy = 0.0f;
            if (wy > 1.0f) wy = 1.0f;
            const uint8_t *row0 = rgba + (size_t)y0 * (size_t)width * 4u;
            const uint8_t *row1 = rgba + (size_t)y1 * (size_t)width * 4u;
            uint8_t *dst_row = resampled + (size_t)y * (size_t)tw * 4u;
            for (uint32_t x = 0u; x < tw; x++) {
                float fx = ((float)x + 0.5f) * sx_scale - 0.5f;
                if (fx < 0.0f) fx = 0.0f;
                uint32_t x0 = (uint32_t)fx;
                if (x0 >= width) x0 = width - 1u;
                uint32_t x1 = (x0 + 1u < width) ? (x0 + 1u) : (width - 1u);
                float wx = fx - (float)x0;
                if (wx < 0.0f) wx = 0.0f;
                if (wx > 1.0f) wx = 1.0f;
                const uint8_t *p00 = row0 + (size_t)x0 * 4u;
                const uint8_t *p10 = row0 + (size_t)x1 * 4u;
                const uint8_t *p01 = row1 + (size_t)x0 * 4u;
                const uint8_t *p11 = row1 + (size_t)x1 * 4u;
                float w00 = (1.0f - wx) * (1.0f - wy);
                float w10 = wx * (1.0f - wy);
                float w01 = (1.0f - wx) * wy;
                float w11 = wx * wy;
                uint8_t *dp = dst_row + (size_t)x * 4u;
                for (uint32_t c = 0u; c < 4u; c++) {
                    float v = (float)p00[c] * w00 + (float)p10[c] * w10 + (float)p01[c] * w01 + (float)p11[c] * w11;
                    int iv = (int)(v + 0.5f);
                    if (iv < 0) iv = 0;
                    if (iv > 255) iv = 255;
                    dp[c] = (uint8_t)iv;
                }
            }
        }
        upload_ptr = resampled;
    }

    WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    dst.texture = target_tex;
    dst.mipLevel = 0u;
    dst.origin = (WGPUOrigin3D){ .x = 0u, .y = 0u, .z = slot };
    dst.aspect = WGPUTextureAspect_All;
    WGPUExtent3D ext = { .width = tw, .height = th, .depthOrArrayLayers = 1u };

    if (r->has_bc_compression) {
        const uint32_t bw = tw / 4u;
        const uint32_t bh = th / 4u;
        const size_t bc_bytes = (size_t)bw * (size_t)bh * 16u;
        uint8_t *bc_buf = (uint8_t *)malloc(bc_bytes);
        if (!bc_buf) {
            if (resampled) free(resampled);
            return 0u;
        }
        encode_image_512_bc3(upload_ptr, bc_buf);
        WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
        layout.offset = 0u;
        layout.bytesPerRow = bw * 16u;
        layout.rowsPerImage = bh;
        wgpuQueueWriteTexture(r->queue, &dst, bc_buf, bc_bytes, &layout, &ext);
        free(bc_buf);
    } else {
        WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
        layout.offset = 0u;
        layout.bytesPerRow = tw * 4u;
        layout.rowsPerImage = th;
        wgpuQueueWriteTexture(r->queue, &dst, upload_ptr, dst_bytes, &layout, &ext);
    }
    if (resampled) free(resampled);
    return 1u;
}

static void decode_bc1_block_rgba(const uint8_t blk[8], uint8_t out[64]) {
    uint16_t c0 = rd_u16_le(blk, 0u);
    uint16_t c1 = rd_u16_le(blk, 2u);
    uint32_t codes = rd_u32_le(blk, 4u);
    uint8_t cr[4], cg[4], cb[4], ca[4] = { 255u, 255u, 255u, 0u };
    unpack_rgb565_u8(c0, &cr[0], &cg[0], &cb[0]);
    unpack_rgb565_u8(c1, &cr[1], &cg[1], &cb[1]);
    if (c0 > c1) {
        cr[2] = (uint8_t)((2u * cr[0] + cr[1]) / 3u);
        cg[2] = (uint8_t)((2u * cg[0] + cg[1]) / 3u);
        cb[2] = (uint8_t)((2u * cb[0] + cb[1]) / 3u);
        cr[3] = (uint8_t)((cr[0] + 2u * cr[1]) / 3u);
        cg[3] = (uint8_t)((cg[0] + 2u * cg[1]) / 3u);
        cb[3] = (uint8_t)((cb[0] + 2u * cb[1]) / 3u);
        ca[3] = 255u;
    } else {
        cr[2] = (uint8_t)((cr[0] + cr[1]) >> 1u);
        cg[2] = (uint8_t)((cg[0] + cg[1]) >> 1u);
        cb[2] = (uint8_t)((cb[0] + cb[1]) >> 1u);
        cr[3] = 0u; cg[3] = 0u; cb[3] = 0u;
    }
    for (uint32_t p = 0u; p < 16u; p++) {
        uint32_t ci = (codes >> (p * 2u)) & 3u;
        out[p * 4u + 0u] = cr[ci];
        out[p * 4u + 1u] = cg[ci];
        out[p * 4u + 2u] = cb[ci];
        out[p * 4u + 3u] = ca[ci];
    }
}

static void decode_bc3_block_rgba(const uint8_t blk[16], uint8_t out[64]) {
    uint8_t a0 = blk[0];
    uint8_t a1 = blk[1];
    uint8_t atbl[8];
    atbl[0] = a0; atbl[1] = a1;
    if (a0 > a1) {
        atbl[2] = (uint8_t)((6u * a0 + 1u * a1) / 7u);
        atbl[3] = (uint8_t)((5u * a0 + 2u * a1) / 7u);
        atbl[4] = (uint8_t)((4u * a0 + 3u * a1) / 7u);
        atbl[5] = (uint8_t)((3u * a0 + 4u * a1) / 7u);
        atbl[6] = (uint8_t)((2u * a0 + 5u * a1) / 7u);
        atbl[7] = (uint8_t)((1u * a0 + 6u * a1) / 7u);
    } else {
        atbl[2] = (uint8_t)((4u * a0 + 1u * a1) / 5u);
        atbl[3] = (uint8_t)((3u * a0 + 2u * a1) / 5u);
        atbl[4] = (uint8_t)((2u * a0 + 3u * a1) / 5u);
        atbl[5] = (uint8_t)((1u * a0 + 4u * a1) / 5u);
        atbl[6] = 0u;
        atbl[7] = 255u;
    }
    uint64_t asel = (uint64_t)rd_u32_le(blk, 2u) | ((uint64_t)rd_u16_le(blk, 6u) << 32u);
    uint16_t c0 = rd_u16_le(blk, 8u);
    uint16_t c1 = rd_u16_le(blk, 10u);
    uint32_t codes = rd_u32_le(blk, 12u);
    uint8_t cr[4], cg[4], cb[4];
    unpack_rgb565_u8(c0, &cr[0], &cg[0], &cb[0]);
    unpack_rgb565_u8(c1, &cr[1], &cg[1], &cb[1]);
    cr[2] = (uint8_t)((2u * cr[0] + cr[1]) / 3u);
    cg[2] = (uint8_t)((2u * cg[0] + cg[1]) / 3u);
    cb[2] = (uint8_t)((2u * cb[0] + cb[1]) / 3u);
    cr[3] = (uint8_t)((cr[0] + 2u * cr[1]) / 3u);
    cg[3] = (uint8_t)((cg[0] + 2u * cg[1]) / 3u);
    cb[3] = (uint8_t)((cb[0] + 2u * cb[1]) / 3u);
    for (uint32_t p = 0u; p < 16u; p++) {
        uint32_t ci = (codes >> (p * 2u)) & 3u;
        out[p * 4u + 0u] = cr[ci];
        out[p * 4u + 1u] = cg[ci];
        out[p * 4u + 2u] = cb[ci];
        out[p * 4u + 3u] = atbl[(asel >> (p * 3u)) & 7u];
    }
}

static void decode_bc5_block_rgba(const uint8_t blk[16], uint8_t out[64]) {
    uint8_t ch[2][16];
    for (uint32_t c = 0u; c < 2u; c++) {
        const uint8_t *cb = blk + c * 8u;
        uint8_t a0 = cb[0], a1 = cb[1];
        uint8_t tbl[8];
        tbl[0] = a0; tbl[1] = a1;
        if (a0 > a1) {
            tbl[2] = (uint8_t)((6u * a0 + 1u * a1) / 7u);
            tbl[3] = (uint8_t)((5u * a0 + 2u * a1) / 7u);
            tbl[4] = (uint8_t)((4u * a0 + 3u * a1) / 7u);
            tbl[5] = (uint8_t)((3u * a0 + 4u * a1) / 7u);
            tbl[6] = (uint8_t)((2u * a0 + 5u * a1) / 7u);
            tbl[7] = (uint8_t)((1u * a0 + 6u * a1) / 7u);
        } else {
            tbl[2] = (uint8_t)((4u * a0 + 1u * a1) / 5u);
            tbl[3] = (uint8_t)((3u * a0 + 2u * a1) / 5u);
            tbl[4] = (uint8_t)((2u * a0 + 3u * a1) / 5u);
            tbl[5] = (uint8_t)((1u * a0 + 4u * a1) / 5u);
            tbl[6] = 0u; tbl[7] = 255u;
        }
        uint64_t sel = (uint64_t)rd_u32_le(cb, 2u) | ((uint64_t)rd_u16_le(cb, 6u) << 32u);
        for (uint32_t p = 0u; p < 16u; p++) {
            ch[c][p] = tbl[(sel >> (p * 3u)) & 7u];
        }
    }
    for (uint32_t p = 0u; p < 16u; p++) {
        float nx = (float)ch[0][p] / 127.5f - 1.0f;
        float ny = (float)ch[1][p] / 127.5f - 1.0f;
        float z2 = 1.0f - nx * nx - ny * ny;
        float nz = z2 > 0.0f ? sqrtf(z2) : 0.0f;
        int zb = (int)(nz * 127.5f + 127.5f);
        if (zb < 0) zb = 0;
        if (zb > 255) zb = 255;
        out[p * 4u + 0u] = ch[0][p];
        out[p * 4u + 1u] = ch[1][p];
        out[p * 4u + 2u] = (uint8_t)zb;
        out[p * 4u + 3u] = 255u;
    }
}

uint32_t tr_wgpu_has_bc_compression(uint64_t handle) {
    if (handle == 0u) return 0u;
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    return r->has_bc_compression ? 1u : 0u;
}

uint32_t tr_wgpu_upload_texture(
    uint64_t handle,
    uint32_t slot,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba,
    size_t rgba_len
) {
    if (handle == 0u) return 0u;
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    return upload_rgba_layer(r, r->albedo_array_tex, slot, width, height, rgba, rgba_len);
}

uint32_t tr_wgpu_upload_normal_texture(
    uint64_t handle,
    uint32_t slot,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba,
    size_t rgba_len
) {
    if (handle == 0u) return 0u;
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    return upload_rgba_layer(r, r->normal_array_tex, slot, width, height, rgba, rgba_len);
}

uint32_t tr_wgpu_upload_dds_texture(
    uint64_t handle,
    uint32_t slot,
    uint32_t is_normal,
    const uint8_t *dds_bytes,
    size_t dds_len
) {
    if (handle == 0u || slot == 0u || slot >= TR_WGPU_MAX_TEXTURES || !dds_bytes || dds_len < 128u) {
        return 0u;
    }
    if (rd_u32_le(dds_bytes, 0u) != 0x20534444u) return 0u; // "DDS "
    uint32_t height = rd_u32_le(dds_bytes, 12u);
    uint32_t width  = rd_u32_le(dds_bytes, 16u);
    if (width == 0u || height == 0u || width > 4096u || height > 4096u) return 0u;

    uint32_t pf_flags = rd_u32_le(dds_bytes, 80u);
    uint32_t fourcc   = rd_u32_le(dds_bytes, 84u);
    size_t data_off = 128u;
    uint32_t bc_kind = 0u; // 1=BC1, 3=BC3, 5=BC5

    if ((pf_flags & 4u) != 0u) {
        if (fourcc == 0x31545844u) { bc_kind = 1u; }      // DXT1
        else if (fourcc == 0x35545844u) { bc_kind = 3u; } // DXT5
        else if (fourcc == 0x32495441u) { bc_kind = 5u; } // ATI2 / BC5
        else if (fourcc == 0x30315844u) {                 // DX10 header
            if (dds_len < 148u) return 0u;
            uint32_t dxgi = rd_u32_le(dds_bytes, 128u);
            data_off = 148u;
            if (dxgi >= 70u && dxgi <= 72u) bc_kind = 1u;
            else if (dxgi >= 76u && dxgi <= 78u) bc_kind = 3u;
            else if (dxgi >= 82u && dxgi <= 84u) bc_kind = 5u;
        }
    }
    if (bc_kind == 0u) return 0u; // Caller falls back to general decoder (BC2/BC4/BC7/uncompressed/TGA)

    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    WGPUTexture target_tex = is_normal ? r->normal_array_tex : r->albedo_array_tex;
    if (!target_tex) return 0u;

    uint32_t bx = (width + 3u) / 4u;
    uint32_t by = (height + 3u) / 4u;
    size_t bsize = (bc_kind == 1u) ? 8u : 16u;
    size_t src_bytes = (size_t)bx * (size_t)by * bsize;
    if (dds_len < data_off + src_bytes) return 0u;
    const uint8_t *blocks = dds_bytes + data_off;

    // Fast Path #1: Zero-Decode Direct DX12 Hardware BC3 Pass-Through for 512x512 DXT5/BC3!
    if (r->has_bc_compression && width == TR_WGPU_TEX_ARRAY_SIZE && height == TR_WGPU_TEX_ARRAY_SIZE && bc_kind == 3u) {
        WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
        dst.texture = target_tex;
        dst.mipLevel = 0u;
        dst.origin = (WGPUOrigin3D){ .x = 0u, .y = 0u, .z = slot };
        dst.aspect = WGPUTextureAspect_All;
        WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
        layout.offset = 0u;
        layout.bytesPerRow = bx * 16u;
        layout.rowsPerImage = by;
        WGPUExtent3D ext = { .width = width, .height = height, .depthOrArrayLayers = 1u };
        wgpuQueueWriteTexture(r->queue, &dst, blocks, src_bytes, &layout, &ext);
        return 2u;
    }

    // Fast Path #2: Zero-Requantization BC1 -> BC3 Pass-Through for 512x512 DXT1/BC1!
    if (r->has_bc_compression && width == TR_WGPU_TEX_ARRAY_SIZE && height == TR_WGPU_TEX_ARRAY_SIZE && bc_kind == 1u) {
        size_t n_blocks = (size_t)bx * (size_t)by;
        size_t bc3_bytes = n_blocks * 16u;
        uint8_t *bc3_buf = (uint8_t *)malloc(bc3_bytes);
        if (!bc3_buf) return 0u;
        uint8_t tmp_rgba[64];
        for (size_t bi = 0u; bi < n_blocks; bi++) {
            const uint8_t *sblk = blocks + bi * 8u;
            uint8_t *dblk = bc3_buf + bi * 16u;
            uint16_t c0 = rd_u16_le(sblk, 0u);
            uint16_t c1 = rd_u16_le(sblk, 2u);
            if (c0 > c1) {
                // Opaque 4-color BC1 block: wrap losslessly with constant 0xFF alpha block!
                dblk[0] = 0xFFu; dblk[1] = 0xFFu;
                memset(dblk + 2u, 0, 6u);
                memcpy(dblk + 8u, sblk, 8u);
            } else {
                // 1-bit punchthrough alpha BC1 block: decode & pack accurately into BC3
                decode_bc1_block_rgba(sblk, tmp_rgba);
                encode_block_4x4_bc3(tmp_rgba, dblk);
            }
        }
        WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
        dst.texture = target_tex;
        dst.mipLevel = 0u;
        dst.origin = (WGPUOrigin3D){ .x = 0u, .y = 0u, .z = slot };
        dst.aspect = WGPUTextureAspect_All;
        WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
        layout.offset = 0u;
        layout.bytesPerRow = bx * 16u;
        layout.rowsPerImage = by;
        WGPUExtent3D ext = { .width = width, .height = height, .depthOrArrayLayers = 1u };
        wgpuQueueWriteTexture(r->queue, &dst, bc3_buf, bc3_bytes, &layout, &ext);
        free(bc3_buf);
        return 2u;
    }

    // General Path: C23 decode BC1/BC3/BC5 -> bilinear resample to 512x512 -> hardware BC3 (or RGBA8) upload
    size_t rgba_bytes = (size_t)width * (size_t)height * 4u;
    uint8_t *rgba = (uint8_t *)malloc(rgba_bytes);
    if (!rgba) return 0u;
    uint8_t blk_out[64];
    for (uint32_t gy = 0u; gy < by; gy++) {
        for (uint32_t gx = 0u; gx < bx; gx++) {
            const uint8_t *sblk = blocks + ((size_t)gy * (size_t)bx + (size_t)gx) * bsize;
            if (bc_kind == 1u) decode_bc1_block_rgba(sblk, blk_out);
            else if (bc_kind == 3u) decode_bc3_block_rgba(sblk, blk_out);
            else decode_bc5_block_rgba(sblk, blk_out);
            for (uint32_t py = 0u; py < 4u; py++) {
                uint32_t dy = gy * 4u + py;
                if (dy >= height) continue;
                for (uint32_t px = 0u; px < 4u; px++) {
                    uint32_t dx = gx * 4u + px;
                    if (dx >= width) continue;
                    memcpy(rgba + ((size_t)dy * (size_t)width + (size_t)dx) * 4u, blk_out + (py * 4u + px) * 4u, 4u);
                }
            }
        }
    }
    uint32_t ok = upload_rgba_layer(r, target_tex, slot, width, height, rgba, rgba_bytes);
    free(rgba);
    return ok;
}

static void encode_image_dim_bc3(uint32_t dim, const uint8_t *rgba, uint8_t *out_bc3) {
    const uint32_t bw = dim / 4u;
    uint8_t blk_rgba[64];
    for (uint32_t by = 0u; by < bw; by++) {
        for (uint32_t bx = 0u; bx < bw; bx++) {
            for (uint32_t py = 0u; py < 4u; py++) {
                const uint8_t *src = rgba + ((size_t)(by * 4u + py) * (size_t)dim + (size_t)(bx * 4u)) * 4u;
                memcpy(blk_rgba + py * 16u, src, 16u);
            }
            encode_block_4x4_bc3(blk_rgba, out_bc3 + ((size_t)by * (size_t)bw + (size_t)bx) * 16u);
        }
    }
}

uint32_t tr_wgpu_upload_pbr_bc3_mips(
    uint64_t handle,
    uint32_t bank,
    uint32_t slot,
    uint32_t mip_count,
    const uint8_t *bc3_bytes,
    size_t bc3_len
) {
    if (handle == 0u || bank > 2u || slot == 0u || slot >= TR_WGPU_PBR_LAYERS || mip_count == 0u || !bc3_bytes) {
        return 0u;
    }
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    WGPUTexture target_tex = (bank == 0u) ? r->pbr_albedo_array_tex
                           : (bank == 1u) ? r->pbr_normal_array_tex
                                          : r->pbr_aux_array_tex;
    if (!target_tex) return 0u;
    uint32_t base_dim = (bank == 2u) ? TR_WGPU_PBR_AUX_SIZE : TR_WGPU_PBR_TEX_SIZE;
    uint32_t max_mips = (bank == 2u) ? TR_WGPU_PBR_AUX_MIPS : TR_WGPU_PBR_MIPS;
    uint32_t use_mips = mip_count > max_mips ? max_mips : mip_count;

    size_t off = 0u;
    for (uint32_t m = 0u; m < use_mips; m++) {
        uint32_t dim = base_dim >> m;
        uint32_t bw = dim / 4u;
        size_t need = (size_t)bw * (size_t)bw * 16u;
        if (off + need > bc3_len) return 0u;

        WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
        dst.texture = target_tex;
        dst.mipLevel = m;
        dst.origin = (WGPUOrigin3D){ .x = 0u, .y = 0u, .z = slot };
        dst.aspect = WGPUTextureAspect_All;
        WGPUExtent3D ext = { .width = dim, .height = dim, .depthOrArrayLayers = 1u };

        if (r->has_bc_compression) {
            WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
            layout.offset = 0u;
            layout.bytesPerRow = bw * 16u;
            layout.rowsPerImage = bw;
            wgpuQueueWriteTexture(r->queue, &dst, bc3_bytes + off, need, &layout, &ext);
        } else {
            size_t rgba_bytes = (size_t)dim * (size_t)dim * 4u;
            uint8_t *rgba = (uint8_t *)malloc(rgba_bytes);
            if (!rgba) return 0u;
            uint8_t blk_out[64];
            for (uint32_t gy = 0u; gy < bw; gy++) {
                for (uint32_t gx = 0u; gx < bw; gx++) {
                    decode_bc3_block_rgba(bc3_bytes + off + ((size_t)gy * (size_t)bw + (size_t)gx) * 16u, blk_out);
                    for (uint32_t py = 0u; py < 4u; py++) {
                        memcpy(rgba + ((size_t)(gy * 4u + py) * (size_t)dim + (size_t)(gx * 4u)) * 4u, blk_out + py * 16u, 16u);
                    }
                }
            }
            WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
            layout.offset = 0u;
            layout.bytesPerRow = dim * 4u;
            layout.rowsPerImage = dim;
            wgpuQueueWriteTexture(r->queue, &dst, rgba, rgba_bytes, &layout, &ext);
            free(rgba);
        }
        off += need;
    }
    return r->has_bc_compression ? 2u : 1u;
}

uint32_t tr_wgpu_upload_pbr_rgba(
    uint64_t handle,
    uint32_t bank,
    uint32_t slot,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba,
    size_t rgba_len
) {
    if (handle == 0u || bank > 2u || slot == 0u || slot >= TR_WGPU_PBR_LAYERS ||
        width == 0u || height == 0u || width > 4096u || height > 4096u || !rgba) {
        return 0u;
    }
    if (rgba_len < (size_t)width * (size_t)height * 4u) return 0u;
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    WGPUTexture target_tex = (bank == 0u) ? r->pbr_albedo_array_tex
                           : (bank == 1u) ? r->pbr_normal_array_tex
                                          : r->pbr_aux_array_tex;
    if (!target_tex) return 0u;
    uint32_t base_dim = (bank == 2u) ? TR_WGPU_PBR_AUX_SIZE : TR_WGPU_PBR_TEX_SIZE;
    uint32_t mips = (bank == 2u) ? TR_WGPU_PBR_AUX_MIPS : TR_WGPU_PBR_MIPS;

    uint8_t *cur = (uint8_t *)malloc((size_t)base_dim * (size_t)base_dim * 4u);
    if (!cur) return 0u;
    if (width == base_dim && height == base_dim) {
        memcpy(cur, rgba, (size_t)base_dim * (size_t)base_dim * 4u);
    } else {
        float sx = (float)width / (float)base_dim;
        float sy = (float)height / (float)base_dim;
        for (uint32_t y = 0u; y < base_dim; y++) {
            uint32_t sy0 = (uint32_t)((float)y * sy); if (sy0 >= height) sy0 = height - 1u;
            for (uint32_t x = 0u; x < base_dim; x++) {
                uint32_t sx0 = (uint32_t)((float)x * sx); if (sx0 >= width) sx0 = width - 1u;
                memcpy(cur + ((size_t)y * (size_t)base_dim + (size_t)x) * 4u,
                       rgba + ((size_t)sy0 * (size_t)width + (size_t)sx0) * 4u, 4u);
            }
        }
    }

    uint8_t *bc_buf = r->has_bc_compression ? (uint8_t *)malloc((size_t)(base_dim / 4u) * (size_t)(base_dim / 4u) * 16u) : NULL;
    if (r->has_bc_compression && !bc_buf) { free(cur); return 0u; }

    uint32_t dim = base_dim;
    for (uint32_t m = 0u; m < mips; m++) {
        WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
        dst.texture = target_tex;
        dst.mipLevel = m;
        dst.origin = (WGPUOrigin3D){ .x = 0u, .y = 0u, .z = slot };
        dst.aspect = WGPUTextureAspect_All;
        WGPUExtent3D ext = { .width = dim, .height = dim, .depthOrArrayLayers = 1u };
        if (r->has_bc_compression) {
            uint32_t bw = dim / 4u;
            encode_image_dim_bc3(dim, cur, bc_buf);
            WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
            layout.bytesPerRow = bw * 16u;
            layout.rowsPerImage = bw;
            wgpuQueueWriteTexture(r->queue, &dst, bc_buf, (size_t)bw * (size_t)bw * 16u, &layout, &ext);
        } else {
            WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
            layout.bytesPerRow = dim * 4u;
            layout.rowsPerImage = dim;
            wgpuQueueWriteTexture(r->queue, &dst, cur, (size_t)dim * (size_t)dim * 4u, &layout, &ext);
        }
        if (m + 1u < mips) {
            uint32_t ndim = dim >> 1u;
            for (uint32_t y = 0u; y < ndim; y++) {
                for (uint32_t x = 0u; x < ndim; x++) {
                    const uint8_t *p00 = cur + ((size_t)(y * 2u) * (size_t)dim + (size_t)(x * 2u)) * 4u;
                    const uint8_t *p10 = p00 + 4u;
                    const uint8_t *p01 = cur + ((size_t)(y * 2u + 1u) * (size_t)dim + (size_t)(x * 2u)) * 4u;
                    const uint8_t *p11 = p01 + 4u;
                    uint8_t *dp = cur + ((size_t)y * (size_t)ndim + (size_t)x) * 4u;
                    for (uint32_t c = 0u; c < 4u; c++) {
                        dp[c] = (uint8_t)(((uint32_t)p00[c] + p10[c] + p01[c] + p11[c] + 2u) >> 2u);
                    }
                }
            }
            dim = ndim;
        }
    }
    if (bc_buf) free(bc_buf);
    free(cur);
    return 1u;
}

uint32_t tr_wgpu_set_vfx(
    uint64_t handle,
    const TrWgpuVfxInstance *vfx,
    size_t vfx_count
) {
    if (handle == 0u) return 0u;
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    if (vfx_count == 0u || !vfx) {
        r->vfx_count = 0u;
        return 1u;
    }
    size_t n = vfx_count > TR_WGPU_MAX_VFX ? TR_WGPU_MAX_VFX : vfx_count;
    wgpuQueueWriteBuffer(r->queue, r->vfx_buf, 0u, vfx, n * sizeof(TrWgpuVfxInstance));
    r->vfx_count = (uint32_t)n;
    return 1u;
}

static uint32_t encode_scene_frame(
    TrWgpuRenderer *r,
    const TrWgpuSceneParams *params,
    const float *frustum_planes,
    size_t frustum_planes_len,
    const TrWgpuInstance *instances,
    size_t instance_count,
    const uint32_t *mesh_offsets,
    size_t mesh_offsets_len,
    const uint32_t *mesh_counts,
    size_t mesh_counts_len,
    const TrWgpuPointLight *lights,
    size_t light_count,
    bool copy_to_staging,
    bool upload_static_data,
    WGPUTextureView present_view,
    WGPURenderPipeline present_pso
) {
    size_t n_inst = instance_count > r->instance_cap ? r->instance_cap : instance_count;
    size_t n_lights = light_count > TR_WGPU_MAX_LIGHTS ? TR_WGPU_MAX_LIGHTS : light_count;
    size_t n_meshes = mesh_counts_len < mesh_offsets_len ? mesh_counts_len : mesh_offsets_len;
    if (n_meshes > TR_WGPU_MAX_MESHES) n_meshes = TR_WGPU_MAX_MESHES;

    TrWgpuSceneParams p_copy = *params;
    p_copy.total_instances = (uint32_t)n_inst;
    p_copy.light_count = (uint32_t)n_lights;
    wgpuQueueWriteBuffer(r->queue, r->scene_ubo, 0u, &p_copy, sizeof(p_copy));

    // Update threshold uniform for bloom mip 0 if caller customized it
    BloomStepParams bp0 = {
        .inv_src_w = 1.0f / (float)r->width,
        .inv_src_h = 1.0f / (float)r->height,
        .threshold = p_copy.post_params[3] > 0.0f ? p_copy.post_params[3] : 1.15f,
        .knee = 0.45f,
        .dst_w = r->bloom_w[0],
        .dst_h = r->bloom_h[0],
        .mode = 0u,
        .pad = 0u,
    };
    wgpuQueueWriteBuffer(r->queue, r->bloom_step_ubos[0], 0u, &bp0, sizeof(bp0));

    if (upload_static_data) {
        if (n_inst > 0u && instances) {
            wgpuQueueWriteBuffer(r->queue, r->instance_buf, 0u, instances, n_inst * sizeof(TrWgpuInstance));
        }
        if (n_lights > 0u && lights) {
            wgpuQueueWriteBuffer(r->queue, r->lights_buf, 0u, lights, n_lights * sizeof(TrWgpuPointLight));
        }
    }

    bool use_shadows = (p_copy.feature_flags & TR_WGPU_FEAT_SHADOWS) != 0u;
    bool use_bloom   = (p_copy.feature_flags & TR_WGPU_FEAT_BLOOM) != 0u;
    bool use_gpu_cull = (p_copy.feature_flags & TR_WGPU_FEAT_GPU_CULL) != 0u;

    // Upload per-mesh dynamic uniform offsets (256B-aligned, works with first_instance = 0 everywhere!)
    {
        size_t upload_slots = n_meshes > 0u ? n_meshes : 1u;
        memset(r->draw_meta_scratch, 0, upload_slots * sizeof(DrawMetaSlot));
        for (size_t m = 0u; m < n_meshes; m++) {
            const TrWgpuMeshMaterial *mm = &r->meshes[m].mat;
            r->draw_meta_scratch[m].mesh_offset = mesh_offsets[m];
            r->draw_meta_scratch[m].mesh_id = (uint32_t)m;
            r->draw_meta_scratch[m].skin_base = r->meshes[m].is_skinned ? (r->meshes[m].skin_slot * TR_WGPU_MAX_BONES) : 0u;
            r->draw_meta_scratch[m].pbr_flags = mm->pbr_flags;
            r->draw_meta_scratch[m].pbr_albedo_slot = mm->pbr_albedo_slot;
            r->draw_meta_scratch[m].pbr_normal_slot = mm->pbr_normal_slot;
            r->draw_meta_scratch[m].pbr_orm_slot = mm->pbr_orm_slot;
            r->draw_meta_scratch[m].pbr_wear_slot = mm->pbr_wear_slot;
            r->draw_meta_scratch[m].uv_scale = mm->uv_scale > 0.0f ? mm->uv_scale : 1.0f;
            r->draw_meta_scratch[m].metallic_override = mm->metallic_override;
            r->draw_meta_scratch[m].roughness_override = mm->roughness_override;
            memcpy(r->draw_meta_scratch[m].base_color, mm->base_color, 4u * sizeof(float));
            memcpy(r->draw_meta_scratch[m].emissive_rgb, mm->emissive_rgb, 4u * sizeof(float));
        }
        wgpuQueueWriteBuffer(r->queue, r->draw_meta_ubo, 0u, r->draw_meta_scratch, upload_slots * sizeof(DrawMetaSlot));
    }

    if (use_gpu_cull) {
        CullUniforms cu = {0};
        if (frustum_planes && frustum_planes_len >= 24u) {
            memcpy(cu.planes, frustum_planes, 24u * sizeof(float));
        }
        for (size_t m = 0u; m < n_meshes; m++) {
            cu.mesh_offsets[m] = mesh_offsets[m];
            cu.mesh_radii[m] = r->meshes[m].bound_radius > 0.0f ? r->meshes[m].bound_radius : 4.5f;
        }
        wgpuQueueWriteBuffer(r->queue, r->cull_ubo, 0u, &cu, sizeof(cu));

        memset(r->indirect_scratch, 0, (size_t)TR_WGPU_MAX_MESHES * sizeof(DrawIndexedIndirectArgs));
        for (size_t m = 0u; m < n_meshes; m++) {
            r->indirect_scratch[m].index_count = r->meshes[m].index_count;
            r->indirect_scratch[m].instance_count = 0u; // incremented atomically on GPU by cs_cull_indirect!
            r->indirect_scratch[m].first_index = 0u;
            r->indirect_scratch[m].base_vertex = 0;
            r->indirect_scratch[m].first_instance = 0u; // always 0 -> offset comes from dynamic uniform draw_meta_bg!
        }
        wgpuQueueWriteBuffer(r->queue, r->indirect_buf, 0u, r->indirect_scratch, (size_t)TR_WGPU_MAX_MESHES * sizeof(DrawIndexedIndirectArgs));
    }

    WGPUCommandEncoderDescriptor ced = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(r->device, &ced);
    uint32_t draw_calls = 0u;

    // Pass 0: Cached PMREM Environment Cubemap Pre-Filtering (64x64x6 x 5 mips; 0.00ms steady-state!)
    {
        float sky_mode = ((p_copy.feature_flags & TR_WGPU_FEAT_STUDIO_SKY) != 0u) ? 2.0f
                       : ((p_copy.feature_flags & TR_WGPU_FEAT_SPACE_SKY)  != 0u) ? 1.0f
                       : ((p_copy.feature_flags & TR_WGPU_FEAT_LOW_ORBIT)  != 0u) ? 4.0f
                       : ((p_copy.feature_flags & TR_WGPU_FEAT_ATMO_SKY)   != 0u) ? 3.0f : 0.0f;
        float cur_key[12] = {
            p_copy.sun_dir_intensity[0], p_copy.sun_dir_intensity[1], p_copy.sun_dir_intensity[2], p_copy.sun_dir_intensity[3],
            p_copy.fog_color_density[0], p_copy.fog_color_density[1], p_copy.fog_color_density[2], sky_mode,
            p_copy.atmo_rayleigh[0], p_copy.atmo_rayleigh[2], p_copy.atmo_mie_clouds[0], p_copy.atmo_mie_clouds[2]
        };
        bool dirty = !r->pmrem_valid;
        if (!dirty) {
            for (int k = 0; k < 12; k++) {
                float d = cur_key[k] - r->pmrem_key[k];
                if (d < -1e-4f || d > 1e-4f) { dirty = true; break; }
            }
        }
        if (dirty) {
            for (int k = 0; k < 12; k++) r->pmrem_key[k] = cur_key[k];
            r->pmrem_valid = true;
            for (uint32_t m = 0u; m < TR_WGPU_PMREM_MIPS; m++) {
                uint32_t mdim = TR_WGPU_PMREM_SIZE >> m;
                PmremParams pm = {
                    .sun_dir_intensity = { p_copy.sun_dir_intensity[0], p_copy.sun_dir_intensity[1], p_copy.sun_dir_intensity[2], p_copy.sun_dir_intensity[3] },
                    .fog_color_mode    = { p_copy.fog_color_density[0], p_copy.fog_color_density[1], p_copy.fog_color_density[2], sky_mode },
                    .mip_params        = { (float)mdim, (float)m / (float)(TR_WGPU_PMREM_MIPS - 1u), (float)m, 0.0f },
                    .atmo_rayleigh     = { p_copy.atmo_rayleigh[0], p_copy.atmo_rayleigh[1], p_copy.atmo_rayleigh[2], p_copy.atmo_rayleigh[3] },
                    .atmo_mie_clouds   = { p_copy.atmo_mie_clouds[0], p_copy.atmo_mie_clouds[1], p_copy.atmo_mie_clouds[2], p_copy.atmo_mie_clouds[3] },
                    .atmo_ground_tint  = { p_copy.atmo_ground_tint[0], p_copy.atmo_ground_tint[1], p_copy.atmo_ground_tint[2], p_copy.atmo_ground_tint[3] },
                };
                wgpuQueueWriteBuffer(r->queue, r->pmrem_ubos[m], 0u, &pm, sizeof(pm));
                WGPUComputePassDescriptor cpd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
                WGPUComputePassEncoder cp = wgpuCommandEncoderBeginComputePass(enc, &cpd);
                wgpuComputePassEncoderSetPipeline(cp, r->pmrem_pso);
                wgpuComputePassEncoderSetBindGroup(cp, 0u, r->pmrem_bgs[m], 0u, NULL);
                uint32_t wg = (mdim + 7u) / 8u;
                wgpuComputePassEncoderDispatchWorkgroups(cp, wg, wg, 6u);
                wgpuComputePassEncoderEnd(cp);
                wgpuComputePassEncoderRelease(cp);
            }
        }
    }

    // Pass 1: WGSL Compute GPU Frustum Culling + Indirect Draw Compaction
    if (use_gpu_cull && n_inst > 0u) {
        WGPUComputePassDescriptor cpd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
        WGPUComputePassEncoder cp = wgpuCommandEncoderBeginComputePass(enc, &cpd);
        wgpuComputePassEncoderSetPipeline(cp, r->cull_pso);
        wgpuComputePassEncoderSetBindGroup(cp, 0u, r->cull_bg, 0u, NULL);
        wgpuComputePassEncoderDispatchWorkgroups(cp, (uint32_t)((n_inst + 63u) / 64u), 1u, 1u);
        wgpuComputePassEncoderEnd(cp);
        wgpuComputePassEncoderRelease(cp);
    }

    // Pass 2: 3-Cascade 2048x2048x3 Directional CSM Shadow Map Array (Depth32Float, depth-only)
    if (use_shadows && n_inst > 0u) {
        uint32_t n_cascades = (p_copy.csm_splits[0] > 0.0f) ? TR_WGPU_CSM_CASCADES : 1u;
        const float *c_vps[3] = { p_copy.light_vp, p_copy.light_vp1, p_copy.light_vp2 };
        for (uint32_t c = 0u; c < n_cascades; c++) {
            ShadowPassParams sp = {0};
            memcpy(sp.light_vp, c_vps[c], 16u * sizeof(float));
            sp.time_sec[0] = p_copy.time_sec;
            wgpuQueueWriteBuffer(r->queue, r->shadow_pass_ubos[c], 0u, &sp, sizeof(sp));

            WGPURenderPassDepthStencilAttachment da = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
            da.view = r->shadow_cascade_views[c];
            da.depthLoadOp = WGPULoadOp_Clear;
            da.depthStoreOp = WGPUStoreOp_Store;
            da.depthClearValue = 1.0f;

            WGPURenderPassDescriptor rpd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
            rpd.colorAttachmentCount = 0u;
            rpd.colorAttachments = NULL;
            rpd.depthStencilAttachment = &da;

            WGPURenderPassEncoder rp = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
            uint32_t cur_sh_kind = 0u;
            wgpuRenderPassEncoderSetPipeline(rp, r->shadow_pso);
            wgpuRenderPassEncoderSetBindGroup(rp, 0u, r->shadow_bgs[c], 0u, NULL);
            for (size_t m = 0u; m < n_meshes; m++) {
                if (mesh_counts[m] == 0u || !r->meshes[m].vbuf || r->meshes[m].index_count == 0u) continue;
                // Skip procedural grid pad (slot 4) and water planes from casting false shadow sheets
                if (m == 4u && (p_copy.feature_flags & TR_WGPU_FEAT_GRID) != 0u) continue;
                if ((r->meshes[m].mat.pbr_flags & (TR_WGPU_PBR_FLAG_WATER | TR_WGPU_PBR_FLAG_PLANET_ORBITAL)) != 0u) continue;
                if (r->meshes[m].mesh_kind != cur_sh_kind) {
                    cur_sh_kind = r->meshes[m].mesh_kind;
                    WGPURenderPipeline sh_pso = (cur_sh_kind == 1u) ? r->shadow_skinned_pso
                                              : (cur_sh_kind == 2u) ? r->shadow_pbr_pso
                                                                    : r->shadow_pso;
                    wgpuRenderPassEncoderSetPipeline(rp, sh_pso);
                }
                uint32_t dyn_off = (uint32_t)(m * sizeof(DrawMetaSlot));
                wgpuRenderPassEncoderSetBindGroup(rp, 1u, r->draw_meta_bg, 1u, &dyn_off);
                wgpuRenderPassEncoderSetVertexBuffer(rp, 0u, r->meshes[m].vbuf, 0u, WGPU_WHOLE_SIZE);
                wgpuRenderPassEncoderSetIndexBuffer(rp, r->meshes[m].ibuf, WGPUIndexFormat_Uint32, 0u, WGPU_WHOLE_SIZE);
                wgpuRenderPassEncoderDrawIndexed(rp, r->meshes[m].index_count, mesh_counts[m], 0u, 0, 0u);
                draw_calls++;
            }
            wgpuRenderPassEncoderEnd(rp);
            wgpuRenderPassEncoderRelease(rp);
        }
    }

    // Pass 3: HDR Rgba16Float Main 3D Scene Pass (Sky + Multi-Mesh PBR + PCF Shadows + 64 Point Lights)
    {
        WGPURenderPassColorAttachment ca = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
        ca.view = r->hdr_view;
        ca.loadOp = WGPULoadOp_Clear;
        ca.storeOp = WGPUStoreOp_Store;
        ca.clearValue = (WGPUColor){ 0.015, 0.025, 0.055, 1.0 };

        WGPURenderPassDepthStencilAttachment da = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
        da.view = r->depth_view;
        da.depthLoadOp = WGPULoadOp_Clear;
        da.depthStoreOp = WGPUStoreOp_Store;
        da.depthClearValue = 1.0f;

        WGPURenderPassDescriptor rpd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        rpd.colorAttachmentCount = 1u;
        rpd.colorAttachments = &ca;
        rpd.depthStencilAttachment = &da;

        WGPURenderPassEncoder rp = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
        // Draw each active mesh bucket FIRST so Hardware Early-Z skips Bruneton/Volumetric sky shading on occluded pixels!
        if (n_inst > 0u) {
            uint32_t cur_pbr_kind = 0u;
            wgpuRenderPassEncoderSetPipeline(rp, r->pbr_pso);
            wgpuRenderPassEncoderSetBindGroup(rp, 0u, r->scene_bg, 0u, NULL);
            for (size_t m = 0u; m < n_meshes; m++) {
                if (mesh_counts[m] == 0u || !r->meshes[m].vbuf || r->meshes[m].index_count == 0u) continue;
                if (r->meshes[m].mesh_kind != cur_pbr_kind) {
                    cur_pbr_kind = r->meshes[m].mesh_kind;
                    WGPURenderPipeline pso = (cur_pbr_kind == 1u) ? r->pbr_skinned_pso
                                           : (cur_pbr_kind == 2u) ? r->pbr_ext_pso
                                                                  : r->pbr_pso;
                    wgpuRenderPassEncoderSetPipeline(rp, pso);
                }
                uint32_t dyn_off = (uint32_t)(m * sizeof(DrawMetaSlot));
                wgpuRenderPassEncoderSetBindGroup(rp, 1u, r->draw_meta_bg, 1u, &dyn_off);
                wgpuRenderPassEncoderSetVertexBuffer(rp, 0u, r->meshes[m].vbuf, 0u, WGPU_WHOLE_SIZE);
                wgpuRenderPassEncoderSetIndexBuffer(rp, r->meshes[m].ibuf, WGPUIndexFormat_Uint32, 0u, WGPU_WHOLE_SIZE);
                if (use_gpu_cull) {
                    wgpuRenderPassEncoderDrawIndexedIndirect(rp, r->indirect_buf, (uint64_t)m * sizeof(DrawIndexedIndirectArgs));
                } else {
                    wgpuRenderPassEncoderDrawIndexed(rp, r->meshes[m].index_count, mesh_counts[m], 0u, 0, 0u);
                }
                draw_calls++;
            }
        }
        // Draw Sky AFTER opaque geometry with depthCompare=LessEqual (z=0.99999) for free Early-Z sky rejection!
        uint32_t sky_off = 0u;
        wgpuRenderPassEncoderSetPipeline(rp, r->sky_pso);
        wgpuRenderPassEncoderSetBindGroup(rp, 0u, r->scene_bg, 0u, NULL);
        wgpuRenderPassEncoderSetBindGroup(rp, 1u, r->draw_meta_bg, 1u, &sky_off);
        wgpuRenderPassEncoderDraw(rp, 3u, 1u, 0u, 0u);
        draw_calls++;
        // Pass 3b: Additive HDR Volumetric VFX (single instanced draw for all bolts, fireballs, shockwaves!)
        if (r->vfx_count > 0u) {
            wgpuRenderPassEncoderSetPipeline(rp, r->vfx_pso);
            wgpuRenderPassEncoderSetBindGroup(rp, 0u, r->vfx_bg, 0u, NULL);
            wgpuRenderPassEncoderDraw(rp, 6u, r->vfx_count, 0u, 0u);
            draw_calls++;
        }
        wgpuRenderPassEncoderEnd(rp);
        wgpuRenderPassEncoderRelease(rp);
    }

    // Pass 3c & 3d: Half-Res Horizon-Based GTAO + Depth-Aware Bilateral Denoise
    if ((params->feature_flags & TR_WGPU_FEAT_GTAO) != 0u) {
        WGPUComputePassDescriptor cpd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
        WGPUComputePassEncoder cp = wgpuCommandEncoderBeginComputePass(enc, &cpd);
        wgpuComputePassEncoderSetPipeline(cp, r->gtao_pso);
        wgpuComputePassEncoderSetBindGroup(cp, 0u, r->gtao_bg, 0u, NULL);
        wgpuComputePassEncoderDispatchWorkgroups(cp, (r->gtao_w + 7u) / 8u, (r->gtao_h + 7u) / 8u, 1u);
        wgpuComputePassEncoderEnd(cp);
        wgpuComputePassEncoderRelease(cp);

        WGPUComputePassEncoder cp2 = wgpuCommandEncoderBeginComputePass(enc, &cpd);
        wgpuComputePassEncoderSetPipeline(cp2, r->gtao_blur_pso);
        wgpuComputePassEncoderSetBindGroup(cp2, 0u, r->gtao_blur_bg, 0u, NULL);
        wgpuComputePassEncoderDispatchWorkgroups(cp2, (r->gtao_w + 7u) / 8u, (r->gtao_h + 7u) / 8u, 1u);
        wgpuComputePassEncoderEnd(cp2);
        wgpuComputePassEncoderRelease(cp2);
    }

    // Pass 4 & 5: WGSL Compute Karis-Kawase HDR Bloom Pyramid (4 down + 3 tent up)
    if (use_bloom) {
        uint32_t dst_ws[7] = { r->bloom_w[0], r->bloom_w[1], r->bloom_w[2], r->bloom_w[3], r->bloom_w[2], r->bloom_w[1], r->bloom_w[0] };
        uint32_t dst_hs[7] = { r->bloom_h[0], r->bloom_h[1], r->bloom_h[2], r->bloom_h[3], r->bloom_h[2], r->bloom_h[1], r->bloom_h[0] };
        for (int s = 0; s < 7; s++) {
            WGPUComputePassDescriptor cpd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
            WGPUComputePassEncoder cp = wgpuCommandEncoderBeginComputePass(enc, &cpd);
            wgpuComputePassEncoderSetPipeline(cp, r->bloom_pso);
            wgpuComputePassEncoderSetBindGroup(cp, 0u, r->bloom_bgs[s], 0u, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cp, (dst_ws[s] + 7u) / 8u, (dst_hs[s] + 7u) / 8u, 1u);
            wgpuComputePassEncoderEnd(cp);
            wgpuComputePassEncoderRelease(cp);
        }
    }

    // Pass 6: Filmic AgX / ACES Post-Process -> Swapchain Surface OR Offscreen RGBA8UnormSrgb
    {
        WGPURenderPassColorAttachment ca = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
        ca.view = present_view ? present_view : r->ldr_view;
        ca.loadOp = WGPULoadOp_Clear;
        ca.storeOp = WGPUStoreOp_Store;
        ca.clearValue = (WGPUColor){ 0.0, 0.0, 0.0, 1.0 };

        WGPURenderPassDescriptor rpd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        rpd.colorAttachmentCount = 1u;
        rpd.colorAttachments = &ca;
        rpd.depthStencilAttachment = NULL;

        WGPURenderPassEncoder rp = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
        wgpuRenderPassEncoderSetPipeline(rp, (present_view && present_pso) ? present_pso : r->post_pso);
        wgpuRenderPassEncoderSetBindGroup(rp, 0u, r->post_bg, 0u, NULL);
        wgpuRenderPassEncoderDraw(rp, 3u, 1u, 0u, 0u);
        draw_calls++;
        wgpuRenderPassEncoderEnd(rp);
        wgpuRenderPassEncoderRelease(rp);
    }

    if (copy_to_staging && !present_view) {
        WGPUTexelCopyTextureInfo src = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
        src.texture = r->ldr_tex;
        src.mipLevel = 0u;
        src.aspect = WGPUTextureAspect_All;

        WGPUTexelCopyBufferInfo dst = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
        dst.buffer = r->staging_buf;
        dst.layout.offset = 0u;
        dst.layout.bytesPerRow = r->padded_row_bytes;
        dst.layout.rowsPerImage = r->height;

        WGPUExtent3D ext = { .width = r->width, .height = r->height, .depthOrArrayLayers = 1u };
        wgpuCommandEncoderCopyTextureToBuffer(enc, &src, &dst, &ext);
    }

    WGPUCommandBufferDescriptor cbd = WGPU_COMMAND_BUFFER_DESCRIPTOR_INIT;
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, &cbd);
    wgpuQueueSubmit(r->queue, 1u, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuCommandEncoderRelease(enc);
    return draw_calls;
}

uint32_t tr_wgpu_render_scene_rgba8(
    uint64_t handle,
    const TrWgpuSceneParams *params,
    const float *frustum_planes,
    size_t frustum_planes_len,
    const TrWgpuInstance *instances,
    size_t instance_count,
    const uint32_t *mesh_offsets,
    size_t mesh_offsets_len,
    const uint32_t *mesh_counts,
    size_t mesh_counts_len,
    const TrWgpuPointLight *lights,
    size_t light_count,
    uint8_t *rgba_out,
    size_t rgba_len,
    TrWgpuFrameStats *stats_out
) {
    if (handle == 0u || !params || !rgba_out) return 0u;
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    size_t need = (size_t)r->width * (size_t)r->height * 4u;
    if (rgba_len < need) return 0u;

    uint64_t t0 = now_us();
    uint32_t draws = encode_scene_frame(
        r, params, frustum_planes, frustum_planes_len,
        instances, instance_count, mesh_offsets, mesh_offsets_len,
        mesh_counts, mesh_counts_len, lights, light_count, true, true, NULL, NULL
    );
    uint64_t t1 = now_us();

    MapWait mw = {0};
    atomic_init(&mw.done, false);
    WGPUBufferMapCallbackInfo mci = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    mci.mode = WGPUCallbackMode_AllowSpontaneous;
    mci.callback = on_buffer_map;
    mci.userdata1 = &mw;
    wgpuBufferMapAsync(r->staging_buf, WGPUMapMode_Read, 0u, (size_t)r->staging_size, mci);
    wgpuDevicePoll(r->device, true, NULL);
    for (int i = 0; i < 64 && !atomic_load_explicit(&mw.done, memory_order_acquire); i++) {
        wgpuInstanceProcessEvents(r->instance);
        if (!atomic_load_explicit(&mw.done, memory_order_acquire)) wgpuDevicePoll(r->device, true, NULL);
    }
    if (!atomic_load_explicit(&mw.done, memory_order_acquire) || mw.status != WGPUMapAsyncStatus_Success) {
        if (stats_out) stats_out->status = 2u;
        return 0u;
    }

    const uint8_t *mapped = (const uint8_t *)wgpuBufferGetConstMappedRange(r->staging_buf, 0u, (size_t)r->staging_size);
    if (!mapped) {
        wgpuBufferUnmap(r->staging_buf);
        if (stats_out) stats_out->status = 3u;
        return 0u;
    }
    size_t tight_row = (size_t)r->width * 4u;
    if (r->padded_row_bytes == tight_row) {
        memcpy(rgba_out, mapped, need);
    } else {
        for (uint32_t y = 0u; y < r->height; y++) {
            memcpy(rgba_out + (size_t)y * tight_row, mapped + (size_t)y * r->padded_row_bytes, tight_row);
        }
    }
    wgpuBufferUnmap(r->staging_buf);
    uint64_t t2 = now_us();

    if (stats_out) {
        stats_out->compute_render_us = t1 - t0;
        stats_out->readback_us = t2 - t1;
        stats_out->total_us = t2 - t0;
        stats_out->instance_count = (uint32_t)(instance_count > r->instance_cap ? r->instance_cap : instance_count);
        stats_out->draw_calls = draws;
        stats_out->backend_id = r->backend_id;
        stats_out->status = 0u;
    }
    return 1u;
}

uint32_t tr_wgpu_bench_scene_gpu(
    uint64_t handle,
    uint32_t frames,
    const TrWgpuSceneParams *params,
    const float *frustum_planes,
    size_t frustum_planes_len,
    const TrWgpuInstance *instances,
    size_t instance_count,
    const uint32_t *mesh_offsets,
    size_t mesh_offsets_len,
    const uint32_t *mesh_counts,
    size_t mesh_counts_len,
    const TrWgpuPointLight *lights,
    size_t light_count,
    TrWgpuFrameStats *stats_out
) {
    if (handle == 0u || !params || frames == 0u) return 0u;
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;

    // Warmup upload + 2 GPU frames
    encode_scene_frame(r, params, frustum_planes, frustum_planes_len,
                       instances, instance_count, mesh_offsets, mesh_offsets_len,
                       mesh_counts, mesh_counts_len, lights, light_count, false, true, NULL, NULL);
    encode_scene_frame(r, params, frustum_planes, frustum_planes_len,
                       instances, instance_count, mesh_offsets, mesh_offsets_len,
                       mesh_counts, mesh_counts_len, lights, light_count, false, false, NULL, NULL);
    wgpuDevicePoll(r->device, true, NULL);

    uint64_t t0 = now_us();
    uint32_t draws = 0u;
    for (uint32_t f = 0u; f < frames; f++) {
        draws = encode_scene_frame(r, params, frustum_planes, frustum_planes_len,
                                   instances, instance_count, mesh_offsets, mesh_offsets_len,
                                   mesh_counts, mesh_counts_len, lights, light_count, false, false, NULL, NULL);
    }
    wgpuDevicePoll(r->device, true, NULL);
    uint64_t t1 = now_us();

    uint64_t elapsed = t1 > t0 ? (t1 - t0) : 1u;
    if (stats_out) {
        stats_out->compute_render_us = elapsed / (uint64_t)frames;
        stats_out->readback_us = 0u;
        stats_out->total_us = elapsed;
        stats_out->instance_count = (uint32_t)(instance_count > r->instance_cap ? r->instance_cap : instance_count);
        stats_out->draw_calls = draws;
        stats_out->backend_id = r->backend_id;
        stats_out->status = 0u;
    }
    return 1u;
}

static bool configure_attached_surface(TrWgpuRenderer *r, uint32_t width, uint32_t height, uint32_t vsync) {
    if (!r || !r->surface || !r->device || !r->adapter || width == 0u || height == 0u || width > 4096u || height > 4096u) {
        return false;
    }
    WGPUSurfaceCapabilities caps = WGPU_SURFACE_CAPABILITIES_INIT;
    if (wgpuSurfaceGetCapabilities(r->surface, r->adapter, &caps) != WGPUStatus_Success || caps.formatCount == 0u) {
        wgpuSurfaceCapabilitiesFreeMembers(caps);
        return false;
    }

    // Prefer hardware sRGB swapchain formats so Pass 6 matches RGBA8UnormSrgb AgX/ACES output exactly
    WGPUTextureFormat chosen_fmt = caps.formats[0];
    for (size_t i = 0u; i < caps.formatCount; i++) {
        if (caps.formats[i] == WGPUTextureFormat_BGRA8UnormSrgb ||
            caps.formats[i] == WGPUTextureFormat_RGBA8UnormSrgb) {
            chosen_fmt = caps.formats[i];
            break;
        }
    }

    WGPUPresentMode chosen_pm = WGPUPresentMode_Fifo;
    if (vsync == 0u) {
        bool has_imm = false;
        bool has_mbox = false;
        for (size_t i = 0u; i < caps.presentModeCount; i++) {
            if (caps.presentModes[i] == WGPUPresentMode_Immediate) has_imm = true;
            if (caps.presentModes[i] == WGPUPresentMode_Mailbox) has_mbox = true;
        }
        if (has_imm) chosen_pm = WGPUPresentMode_Immediate;
        else if (has_mbox) chosen_pm = WGPUPresentMode_Mailbox;
    }

    WGPUCompositeAlphaMode chosen_alpha = WGPUCompositeAlphaMode_Auto;
    if (caps.alphaModeCount > 0u) {
        chosen_alpha = caps.alphaModes[0];
        for (size_t i = 0u; i < caps.alphaModeCount; i++) {
            if (caps.alphaModes[i] == WGPUCompositeAlphaMode_Opaque) {
                chosen_alpha = WGPUCompositeAlphaMode_Opaque;
                break;
            }
        }
    }
    wgpuSurfaceCapabilitiesFreeMembers(caps);

    bool need_pso = (!r->surface_post_pso || r->surface_format != chosen_fmt);
    if (need_pso) {
        if (r->surface_post_pso) {
            wgpuRenderPipelineRelease(r->surface_post_pso);
            r->surface_post_pso = NULL;
        }
        WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
        target.format = chosen_fmt;
        target.writeMask = WGPUColorWriteMask_All;
        WGPUFragmentState frag = WGPU_FRAGMENT_STATE_INIT;
        frag.module = r->sh_post;
        frag.entryPoint = make_sv("fs_post");
        frag.targetCount = 1u;
        frag.targets = &target;

        WGPURenderPipelineDescriptor rpd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        rpd.layout = r->post_pl;
        rpd.vertex.module = r->sh_post;
        rpd.vertex.entryPoint = make_sv("vs_post");
        rpd.primitive.topology = WGPUPrimitiveTopology_TriangleList;
        rpd.primitive.cullMode = WGPUCullMode_None;
        rpd.multisample.count = 1u;
        rpd.multisample.mask = 0xFFFFFFFFu;
        rpd.fragment = &frag;
        r->surface_post_pso = wgpuDeviceCreateRenderPipeline(r->device, &rpd);
        if (!r->surface_post_pso) return false;
    }

    WGPUSurfaceConfiguration cfg = WGPU_SURFACE_CONFIGURATION_INIT;
    cfg.device = r->device;
    cfg.format = chosen_fmt;
    cfg.usage = WGPUTextureUsage_RenderAttachment;
    cfg.width = width;
    cfg.height = height;
    cfg.alphaMode = chosen_alpha;
    cfg.presentMode = chosen_pm;
    wgpuSurfaceConfigure(r->surface, &cfg);

    r->surface_format = chosen_fmt;
    r->surface_alpha_mode = chosen_alpha;
    r->surface_present_mode = chosen_pm;
    r->surface_width = width;
    r->surface_height = height;
    r->surface_vsync = vsync;
    r->surface_configured = true;
    r->surface_needs_reconfig = false;
    return true;
}

uint32_t tr_wgpu_attach_surface_hwnd(
    uint64_t handle,
    uint64_t hwnd,
    uint64_t hinstance,
    uint32_t width,
    uint32_t height,
    uint32_t vsync
) {
#ifdef _WIN32
    if (handle == 0u || hwnd == 0u || width == 0u || height == 0u || width > 4096u || height > 4096u) {
        return 0u;
    }
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    if (!r->instance || !r->adapter || !r->device) return 0u;

    wgpuDevicePoll(r->device, true, NULL);
    release_surface_state(r);

    WGPUSurfaceSourceWindowsHWND src = WGPU_SURFACE_SOURCE_WINDOWS_HWND_INIT;
    src.hwnd = (void *)(uintptr_t)hwnd;
    src.hinstance = hinstance != 0u ? (void *)(uintptr_t)hinstance : (void *)GetModuleHandleW(NULL);

    WGPUSurfaceDescriptor sd = WGPU_SURFACE_DESCRIPTOR_INIT;
    sd.label = make_sv("threert_hwnd_surface");
    sd.nextInChain = &src.chain;
    r->surface = wgpuInstanceCreateSurface(r->instance, &sd);
    if (!r->surface) return 0u;

    if (!configure_attached_surface(r, width, height, vsync)) {
        release_surface_state(r);
        return 0u;
    }
    return 1u;
#else
    (void)handle; (void)hwnd; (void)hinstance; (void)width; (void)height; (void)vsync;
    return 0u;
#endif
}

uint32_t tr_wgpu_resize_surface(
    uint64_t handle,
    uint32_t width,
    uint32_t height,
    uint32_t vsync
) {
    if (handle == 0u || width == 0u || height == 0u || width > 4096u || height > 4096u) return 0u;
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    if (!r->surface || !r->device) return 0u;
    wgpuDevicePoll(r->device, true, NULL);
    return configure_attached_surface(r, width, height, vsync) ? 1u : 0u;
}

void tr_wgpu_detach_surface(uint64_t handle) {
    if (handle == 0u) return;
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    if (r->device) wgpuDevicePoll(r->device, true, NULL);
    release_surface_state(r);
}

uint32_t tr_wgpu_surface_format(uint64_t handle) {
    if (handle == 0u) return 0u;
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    return r->surface_configured ? (uint32_t)r->surface_format : 0u;
}

uint32_t tr_wgpu_render_scene_present(
    uint64_t handle,
    const TrWgpuSceneParams *params,
    const float *frustum_planes,
    size_t frustum_planes_len,
    const TrWgpuInstance *instances,
    size_t instance_count,
    const uint32_t *mesh_offsets,
    size_t mesh_offsets_len,
    const uint32_t *mesh_counts,
    size_t mesh_counts_len,
    const TrWgpuPointLight *lights,
    size_t light_count,
    TrWgpuFrameStats *stats_out
) {
    if (handle == 0u || !params) return 0u;
    TrWgpuRenderer *r = (TrWgpuRenderer *)(uintptr_t)handle;
    if (!r->surface || !r->surface_configured || !r->surface_post_pso) {
        if (stats_out) stats_out->status = 4u;
        return 0u;
    }

    if (r->surface_needs_reconfig) {
        if (!configure_attached_surface(r, r->surface_width, r->surface_height, r->surface_vsync)) {
            if (stats_out) stats_out->status = 4u;
            return 0u;
        }
    }

    uint64_t t0 = now_us();
    WGPUSurfaceTexture stex = WGPU_SURFACE_TEXTURE_INIT;
    wgpuSurfaceGetCurrentTexture(r->surface, &stex);
    if (stex.status == WGPUSurfaceGetCurrentTextureStatus_Outdated ||
        stex.status == WGPUSurfaceGetCurrentTextureStatus_Lost) {
        if (stex.texture) wgpuTextureRelease(stex.texture);
        if (!configure_attached_surface(r, r->surface_width, r->surface_height, r->surface_vsync)) {
            if (stats_out) stats_out->status = 4u;
            return 0u;
        }
        stex = WGPU_SURFACE_TEXTURE_INIT;
        wgpuSurfaceGetCurrentTexture(r->surface, &stex);
    }

    if (!stex.texture ||
        (stex.status != WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal &&
         stex.status != WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal)) {
        if (stex.texture) wgpuTextureRelease(stex.texture);
        if (stats_out) stats_out->status = 5u;
        return 0u;
    }

    WGPUTextureView surf_view = wgpuTextureCreateView(stex.texture, NULL);
    if (!surf_view) {
        wgpuTextureRelease(stex.texture);
        if (stats_out) stats_out->status = 6u;
        return 0u;
    }

    uint32_t draws = encode_scene_frame(
        r, params, frustum_planes, frustum_planes_len,
        instances, instance_count, mesh_offsets, mesh_offsets_len,
        mesh_counts, mesh_counts_len, lights, light_count,
        false, true, surf_view, r->surface_post_pso
    );
    wgpuTextureViewRelease(surf_view);

    WGPUStatus pstat = wgpuSurfacePresent(r->surface);
    wgpuTextureRelease(stex.texture);

    if (stex.status == WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal) {
        r->surface_needs_reconfig = true;
    }
    uint64_t t1 = now_us();

    if (pstat != WGPUStatus_Success) {
        if (stats_out) stats_out->status = 7u;
        return 0u;
    }

    uint64_t elapsed = t1 > t0 ? (t1 - t0) : 1u;
    if (stats_out) {
        stats_out->compute_render_us = elapsed;
        stats_out->readback_us = 0u;
        stats_out->total_us = elapsed;
        stats_out->instance_count = (uint32_t)(instance_count > r->instance_cap ? r->instance_cap : instance_count);
        stats_out->draw_calls = draws;
        stats_out->backend_id = r->backend_id;
        stats_out->status = 0u;
    }
    return 1u;
}

uint64_t tr_wgpu_create_hidden_hwnd(uint32_t width, uint32_t height) {
#ifdef _WIN32
    if (width == 0u || height == 0u) return 0u;
    HWND hw = CreateWindowExA(
        0u,
        "STATIC",
        "threert_wgpu_surface",
        WS_POPUP,
        0,
        0,
        (int)width,
        (int)height,
        NULL,
        NULL,
        GetModuleHandleA(NULL),
        NULL
    );
    return (uint64_t)(uintptr_t)hw;
#else
    (void)width; (void)height;
    return 0u;
#endif
}

void tr_wgpu_destroy_hidden_hwnd(uint64_t hwnd) {
#ifdef _WIN32
    if (hwnd != 0u) {
        DestroyWindow((HWND)(uintptr_t)hwnd);
    }
#else
    (void)hwnd;
#endif
}

void tr_wgpu_destroy(uint64_t handle) {
    if (handle == 0u) return;
    destroy_renderer((TrWgpuRenderer *)(uintptr_t)handle);
}
