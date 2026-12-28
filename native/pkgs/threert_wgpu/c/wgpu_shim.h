#ifndef THREERT_WGPU_SHIM_H
#define THREERT_WGPU_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TR_WGPU_MAX_MESHES 2048u
#define TR_WGPU_MAX_TEXTURES 256u
#define TR_WGPU_TEX_ARRAY_SIZE 512u
#define TR_WGPU_PBR_LAYERS 80u
#define TR_WGPU_PBR_TEX_SIZE 1024u
#define TR_WGPU_PBR_MIPS 5u
#define TR_WGPU_PBR_AUX_SIZE 512u
#define TR_WGPU_PBR_AUX_MIPS 4u
#define TR_WGPU_PBR_BANK_ALBEDO 0u
#define TR_WGPU_PBR_BANK_NORMAL 1u
#define TR_WGPU_PBR_BANK_AUX 2u
#define TR_WGPU_MAX_LIGHTS 128u
#define TR_WGPU_MAX_VFX 4096u
#define TR_WGPU_MAX_BONES 128u
#define TR_WGPU_MAX_SKIN_SLOTS 32u

// Per-mesh PBR material flags in TrWgpuMeshMaterial.pbr_flags
#define TR_WGPU_PBR_FLAG_VCOLOR     1u
#define TR_WGPU_PBR_FLAG_WEAR       2u
#define TR_WGPU_PBR_FLAG_ORM        4u
#define TR_WGPU_PBR_FLAG_GLASS      8u
#define TR_WGPU_PBR_FLAG_THRUSTER   16u
#define TR_WGPU_PBR_FLAG_BARE_METAL    32u
#define TR_WGPU_PBR_FLAG_HIRES_PBR     64u
#define TR_WGPU_PBR_FLAG_TERRAIN_SPLAT 128u
#define TR_WGPU_PBR_FLAG_WATER         256u
#define TR_WGPU_PBR_FLAG_FOLIAGE       512u
#define TR_WGPU_PBR_FLAG_PLANET_ORBITAL 1024u
#define TR_WGPU_PBR_FLAG_LIGHTMAP       2048u
#define TR_WGPU_PBR_FLAG_OBSIDIAN_FLOOR 4096u
#define TR_WGPU_PBR_FLAG_UNLIT_EMISSIVE 8192u
#define TR_WGPU_CSM_CASCADES           3u
#define TR_WGPU_PMREM_SIZE             64u
#define TR_WGPU_PMREM_MIPS             5u

// VFX primitive kinds in TrWgpuVfxInstance.p1_kind[3]
#define TR_WGPU_VFX_BEAM          0u
#define TR_WGPU_VFX_GLOW          1u
#define TR_WGPU_VFX_RING          2u
#define TR_WGPU_VFX_SHIELD_RIPPLE 3u
#define TR_WGPU_VFX_EXPLOSION     4u
#define TR_WGPU_VFX_SCORCH_DECAL  5u

// Feature bitflags in TrWgpuSceneParams.feature_flags
#define TR_WGPU_FEAT_SHADOWS    1u
#define TR_WGPU_FEAT_BLOOM      2u
#define TR_WGPU_FEAT_GPU_CULL   4u
#define TR_WGPU_FEAT_LIGHTS     8u
#define TR_WGPU_FEAT_GRID       16u
#define TR_WGPU_FEAT_SPACE_SKY  32u
#define TR_WGPU_FEAT_STUDIO_SKY 64u
#define TR_WGPU_FEAT_ATMO_SKY   128u
#define TR_WGPU_FEAT_LOW_ORBIT  256u
#define TR_WGPU_FEAT_GTAO       512u
#define TR_WGPU_FEAT_GALAXY_SKY 1024u

// Exact C-ABI frame telemetry matching `threert_wgpu.FrameStats` (`@repr(C, nopad)`).
typedef struct TrWgpuFrameStats {
    uint64_t compute_render_us;
    uint64_t readback_us;
    uint64_t total_us;
    uint32_t instance_count;
    uint32_t draw_calls;
    uint32_t backend_id;
    uint32_t status;
} TrWgpuFrameStats;

_Static_assert(sizeof(TrWgpuFrameStats) == 40u, "TrWgpuFrameStats ABI size mismatch");

// 32-byte vertex layout matching `threert_wgpu.VertexGpu` (`@repr(C, nopad)`).
typedef struct TrWgpuVertex {
    float pos[3];
    float normal[3];
    float uv[2];
} TrWgpuVertex;

_Static_assert(sizeof(TrWgpuVertex) == 32u, "TrWgpuVertex ABI size mismatch");

// 64-byte GPU-skinned vertex layout matching `threert_wgpu.SkinnedVertexGpu` (`@repr(C, nopad)`).
typedef struct TrWgpuSkinnedVertex {
    float pos[3];
    float normal[3];
    float uv[2];
    uint32_t joints[4];
    float weights[4];
} TrWgpuSkinnedVertex;

_Static_assert(sizeof(TrWgpuSkinnedVertex) == 64u, "TrWgpuSkinnedVertex ABI size mismatch");

// 48-byte extended PBR vertex layout matching `threert_wgpu.PbrVertexGpu` (`@repr(C, nopad)`).
// Carries primary tiling UV, secondary wear/AO atlas UV2, and packed RGBA8 unorm vertex color (BVH AO).
typedef struct TrWgpuPbrVertex {
    float pos[3];
    float normal[3];
    float uv[2];
    float uv2[2];
    uint32_t color;
    uint32_t pad;
} TrWgpuPbrVertex;

_Static_assert(sizeof(TrWgpuPbrVertex) == 48u, "TrWgpuPbrVertex ABI size mismatch");

// 64-byte per-mesh PBR material descriptor matching `threert_wgpu.MeshMaterialGpu` (`@repr(C, nopad)`).
typedef struct TrWgpuMeshMaterial {
    uint32_t pbr_albedo_slot;
    uint32_t pbr_normal_slot;
    uint32_t pbr_orm_slot;
    uint32_t pbr_wear_slot;
    uint32_t pbr_flags;
    float uv_scale;
    float metallic_override;
    float roughness_override;
    float base_color[4];
    float emissive_rgb[4];
} TrWgpuMeshMaterial;

_Static_assert(sizeof(TrWgpuMeshMaterial) == 64u, "TrWgpuMeshMaterial ABI size mismatch");

// 96-byte instance layout matching `threert_scene.InstanceGpu` (`@repr(C, nopad)`).
typedef struct TrWgpuInstance {
    float model[16];
    float color_emissive[4];
    float mat_meta[4]; // x=metallic, y=roughness, z=mesh_id, w=flags
} TrWgpuInstance;

_Static_assert(sizeof(TrWgpuInstance) == 96u, "TrWgpuInstance ABI size mismatch");

// 32-byte dynamic point light matching `threert_scene.PointLightGpu` (`@repr(C, nopad)`).
typedef struct TrWgpuPointLight {
    float pos_radius[4];
    float color_intensity[4];
} TrWgpuPointLight;

_Static_assert(sizeof(TrWgpuPointLight) == 32u, "TrWgpuPointLight ABI size mismatch");

// 48-byte additive HDR VFX primitive matching `threert_wgpu.VfxInstanceGpu` (`@repr(C, nopad)`).
typedef struct TrWgpuVfxInstance {
    float p0_rad[4];          // xyz = start/center pos, w = radius / half-width
    float p1_kind[4];         // xyz = end pos (beam) or ring normal, w = kind (0=beam, 1=glow, 2=ring)
    float color_intensity[4]; // rgb = linear HDR color, w = HDR intensity multiplier
} TrWgpuVfxInstance;

_Static_assert(sizeof(TrWgpuVfxInstance) == 48u, "TrWgpuVfxInstance ABI size mismatch");

// 464-byte scene frame parameters matching `threert_wgpu.SceneParamsGpu` (`@repr(C, nopad)`).
typedef struct TrWgpuSceneParams {
    float view_proj[16];
    float inv_view_proj[16];
    float light_vp[16];
    float cam_pos[4];
    float sun_dir_intensity[4];
    float fog_color_density[4];
    float post_params[4]; // x=exposure, y=bloom_strength, z=tonemap(0=AgX,1=ACES), w=bloom_threshold
    uint32_t feature_flags;
    uint32_t light_count;
    uint32_t total_instances;
    float time_sec;
    float light_vp1[16];  // CSM Cascade 1 (mid tactical)
    float light_vp2[16];  // CSM Cascade 2 (far outskirts)
    float csm_splits[4];  // x=split0, y=split1, z=split2, w=pmrem_strength (<=0 disables extra cascades)
    float atmo_rayleigh[4];    // xyz = Rayleigh beta_R (x1e-3 km^-1), w = altitude_km
    float atmo_mie_clouds[4];  // x = mie_density, y = mie_g, z = cloud_coverage, w = cloud_speed
    float atmo_ground_tint[4]; // xyz = multi-scatter ground bounce albedo, w = cloud_altitude
} TrWgpuSceneParams;

_Static_assert(sizeof(TrWgpuSceneParams) == 464u, "TrWgpuSceneParams ABI size mismatch");

// Creates a headless DX12/WebGPU Phase 1 PBR + Compute engine renderer. Returns opaque handle or 0.
uint64_t tr_wgpu_create(uint32_t width, uint32_t height, uint32_t instance_cap);

// Writes UTF-8 GPU adapter description into `out`. Returns bytes written.
uint64_t tr_wgpu_adapter_info(uint64_t handle, uint8_t *out, size_t out_len);

// Returns WGPUBackendType enum value (4 = D3D12, 6 = Vulkan, 5 = Metal, etc.).
uint32_t tr_wgpu_backend_id(uint64_t handle);

// Returns 1 if hardware BC1-BC7 compressed texture arrays (BC3RGBAUnormSrgb / BC3RGBAUnorm) are active, 0 if RGBA8 fallback.
uint32_t tr_wgpu_has_bc_compression(uint64_t handle);

// Uploads an indexed 3D mesh into slot `0..511` (`vertices` = TrWgpuVertex array, `indices` = uint32 array).
// Returns 1 on success, 0 on error.
uint32_t tr_wgpu_upload_mesh(
    uint64_t handle,
    uint32_t slot,
    const TrWgpuVertex *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count
);

// Uploads a static bind-pose GPU-skinned 3D mesh into mesh slot `0..511`, bound to bone palette `skin_slot` (`0..31`).
// Pass `bound_radius > 0` to override auto-computed culling radius (useful when bone palette applies normalization scale).
// Returns 1 on success, 0 on error.
uint32_t tr_wgpu_upload_skinned_mesh(
    uint64_t handle,
    uint32_t slot,
    uint32_t skin_slot,
    float bound_radius,
    const TrWgpuSkinnedVertex *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count
);

// Updates the persistent GPU bone matrix palette for `skin_slot` (`0..31`) with `mat_floats` (`bone_count * 16` column-major f32s).
// Zero GPU buffer allocations per frame. Returns 1 on success, 0 on error.
uint32_t tr_wgpu_update_skin_palette(
    uint64_t handle,
    uint32_t skin_slot,
    const float *mat_floats,
    size_t float_count
);

// Uploads an RGBA8 sRGB 2D albedo texture into layer `1..255` of the 512x512 2D texture array
// (layer 0 is reserved solid white fallback). Automatically resamples & BC3-compresses when hardware BC is active.
// Returns 1 on success, 0 on error.
uint32_t tr_wgpu_upload_texture(
    uint64_t handle,
    uint32_t slot,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba,
    size_t rgba_len
);

// Uploads a linear RGBA8 tangent-space normal (+ optional gloss/roughness alpha) map into layer `1..255`
// of the 512x512 normal_array (layer 0 is reserved flat tangent normal `(128, 128, 255, 255)`).
// Automatically resamples & BC3-compresses when hardware BC is active. Returns 1 on success, 0 on error.
uint32_t tr_wgpu_upload_normal_texture(
    uint64_t handle,
    uint32_t slot,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba,
    size_t rgba_len
);

// Uploads a raw `.DDS` file directly into albedo (`is_normal == 0`) or normal (`is_normal != 0`) layer `1..255`.
// Performs zero-decode hardware GPU pass-through for 512x512 BC3/DXT5 and lossless BC1/DXT1->BC3 wrap when BC is active
// (returns 2 for zero-decode pass-through, 1 for C23 decode+resample upload, 0 if unsupported/error).
uint32_t tr_wgpu_upload_dds_texture(
    uint64_t handle,
    uint32_t slot,
    uint32_t is_normal,
    const uint8_t *dds_bytes,
    size_t dds_len
);

// Uploads an extended 48-byte PBR vertex mesh (UV + UV2 + packed RGBA8 vertex color) into mesh slot `0..1023`.
// Returns 1 on success, 0 on error.
uint32_t tr_wgpu_upload_pbr_mesh(
    uint64_t handle,
    uint32_t slot,
    const TrWgpuPbrVertex *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count
);

// Assigns a 64-byte per-mesh PBR material descriptor (1024px mipmapped albedo/normal, ORM, wear, glass, thruster, emissive)
// to mesh slot `0..1023`. Returns 1 on success, 0 on error.
uint32_t tr_wgpu_set_mesh_material(
    uint64_t handle,
    uint32_t slot,
    const TrWgpuMeshMaterial *mat
);

// Zero-decode hardware BC3 mip-chain upload into the dedicated high-res PBR texture arrays:
// bank 0 = pbr_albedo_array (1024x1024 sRGB, up to 5 mips), bank 1 = pbr_normal_array (1024x1024 linear, up to 5 mips),
// bank 2 = pbr_aux_array (512x512 linear ORM/wear, up to 4 mips). Slot `1..63` (0 is neutral fallback).
// Returns 2 on zero-decode hardware BC3 upload, 1 on RGBA8 fallback decode, 0 on error.
uint32_t tr_wgpu_upload_pbr_bc3_mips(
    uint64_t handle,
    uint32_t bank,
    uint32_t slot,
    uint32_t mip_count,
    const uint8_t *bc3_bytes,
    size_t bc3_len
);

// Uploads an RGBA8 image into PBR texture array `bank` (`0=albedo`, `1=normal`, `2=aux`), auto-resampling,
// generating a full box-filtered mip chain, and hardware BC3-compressing. Returns 1 on success, 0 on error.
uint32_t tr_wgpu_upload_pbr_rgba(
    uint64_t handle,
    uint32_t bank,
    uint32_t slot,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba,
    size_t rgba_len
);

// Uploads up to 4096 additive HDR VFX primitives (bolts, fireballs, shockwaves) rendered in Pass 3b.
// Pass `vfx_count == 0` to clear active VFX. Returns 1 on success, 0 on error.
uint32_t tr_wgpu_set_vfx(
    uint64_t handle,
    const TrWgpuVfxInstance *vfx,
    size_t vfx_count
);

// Renders a full scene frame (GPU indirect frustum cull + 2048px PCF shadows + HDR Rgba16Float PBR
// + up to 128 point lights + WGSL Compute Karis-Kawase bloom + AgX/ACES post-process) and reads back sRGB RGBA8.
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
);

// Attaches (or replaces) a native Win32 HWND DX12 swapchain surface for zero-readback presentation.
// Pass `hinstance == 0` to default to `GetModuleHandleW(NULL)`. Returns 1 on success, 0 on failure.
uint32_t tr_wgpu_attach_surface_hwnd(
    uint64_t handle,
    uint64_t hwnd,
    uint64_t hinstance,
    uint32_t width,
    uint32_t height,
    uint32_t vsync
);

// Reconfigures an attached native swapchain surface to new dimensions / vsync mode. Returns 1 on success.
uint32_t tr_wgpu_resize_surface(
    uint64_t handle,
    uint32_t width,
    uint32_t height,
    uint32_t vsync
);

// Unconfigures and detaches the active native swapchain surface (safe to call if none attached).
void tr_wgpu_detach_surface(uint64_t handle);

// Returns active swapchain `WGPUTextureFormat` enum value (0 when no surface is attached).
uint32_t tr_wgpu_surface_format(uint64_t handle);

// Renders a full scene frame directly into the attached native swapchain surface and presents (zero CPU readback).
// Returns 1 on success, 0 on error.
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
);

// Creates a hidden offscreen Win32 HWND suitable for headless swapchain surface testing (returns 0 on non-Windows/error).
uint64_t tr_wgpu_create_hidden_hwnd(uint32_t width, uint32_t height);

// Destroys a hidden Win32 HWND created by `tr_wgpu_create_hidden_hwnd`.
void tr_wgpu_destroy_hidden_hwnd(uint64_t hwnd);

// Benchmarks `frames` consecutive full-pipeline scene frames on DX12 with zero CPU readback.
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
);

// Waits for queued GPU work and releases all WebGPU resources.
void tr_wgpu_destroy(uint64_t handle);

#ifdef __cplusplus
}
#endif

#endif // THREERT_WGPU_SHIM_H
