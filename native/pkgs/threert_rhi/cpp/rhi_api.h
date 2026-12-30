#ifndef THREERT_RHI_API_H
#define THREERT_RHI_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Phase 0 + Phase 1 Constants
// ============================================================================

// Backend IDs returned by TrRhiCaps.backend_id / tr_rhi_backend_id
#define TR_RHI_BACKEND_NONE   0u
#define TR_RHI_BACKEND_D3D12  4u
#define TR_RHI_BACKEND_VULKAN 6u

// Optional vendor DLL availability bitflags (dynamically loaded via LoadLibraryW; zero hard PE imports)
#define TR_RHI_DLL_AGILITY_SDK  (1u << 0)
#define TR_RHI_DLL_STREAMLINE   (1u << 1)
#define TR_RHI_DLL_FIDELITYFX   (1u << 2)
#define TR_RHI_DLL_XESS         (1u << 3)
#define TR_RHI_DLL_DSTORAGE     (1u << 4)

// Swapchain HDR modes for tr_rhi_attach_hwnd / tr_rhi_attach_dcomp_hwnd
#define TR_RHI_HDR_OFF   0u // RGBA8_UNORM (SDR)
#define TR_RHI_HDR_HDR10 1u // R10G10B10A2_UNORM + G2084_NONE_P2020
#define TR_RHI_HDR_SCRGB 2u // R16G16B16A16_FLOAT + G10_NONE_P709

// Surface attachment modes
#define TR_RHI_SURFACE_NONE  0u
#define TR_RHI_SURFACE_HWND  1u
#define TR_RHI_SURFACE_DCOMP 2u

// Scene renderer resource capacities (Phase 2 uncapped via SM 6.6 bindless + mega-buffers; Phase 15 65,536 instance scale)
#define TR_RHI_MAX_INSTANCES         65536u
#define TR_RHI_MAX_MESHES            16384u
#define TR_RHI_MAX_BINDLESS_TEXTURES 16384u
#define TR_RHI_BINDLESS_WHITE        0u
#define TR_RHI_BINDLESS_FLAT_NORMAL  1u
#define TR_RHI_BINDLESS_NEUTRAL_ORM  2u
#define TR_RHI_MAX_TEXTURES          256u // Legacy Phase 1 array capacity (use bindless for uncapped!)
#define TR_RHI_TEX_ARRAY_SIZE        512u
#define TR_RHI_PBR_LAYERS            80u  // Legacy Phase 1 PBR array capacity (use bindless for uncapped!)
#define TR_RHI_PBR_TEX_SIZE          1024u
#define TR_RHI_PBR_MIPS              5u
#define TR_RHI_PBR_AUX_SIZE          512u
#define TR_RHI_PBR_AUX_MIPS          4u
#define TR_RHI_PBR_BANK_ALBEDO       0u
#define TR_RHI_PBR_BANK_NORMAL       1u
#define TR_RHI_PBR_BANK_AUX          2u
#define TR_RHI_MAX_LIGHTS            4096u
#define TR_RHI_MAX_VFX               16384u
#define TR_RHI_MAX_ALPHA_VERTS       131072u
#define TR_RHI_MAX_ALPHA_QUADS       21845u // TR_RHI_MAX_ALPHA_VERTS / 6
#define TR_RHI_MAX_STATIC_ALPHA_VERTS 262144u
#define TR_RHI_MAX_LINE_VERTS        65536u
#define TR_RHI_MAX_OVERLAY_VERTS     65536u
#define TR_RHI_MAX_BONES             128u
#define TR_RHI_MAX_SKIN_SLOTS        2048u
#define TR_RHI_MAX_SKIN_RIGS         512u
#define TR_RHI_MAX_SKIN_CLIPS        4096u
#define TR_RHI_CSM_CASCADES          3u
#define TR_RHI_VSM_CLIPMAPS          4u
#define TR_RHI_VSM_VIRTUAL_PAGES     32u
#define TR_RHI_VSM_PAGE_SIZE         128u
#define TR_RHI_VSM_PHYS_PAGES_X      32u
#define TR_RHI_VSM_PHYS_PAGES_Y      32u
#define TR_RHI_VSM_PHYS_TOTAL        1024u
#define TR_RHI_CLUSTER_X             16u
#define TR_RHI_CLUSTER_Y             9u
#define TR_RHI_CLUSTER_Z             24u
#define TR_RHI_CLUSTER_MAX_LIGHTS    128u
#define TR_RHI_GI_DIM_XZ             32u
#define TR_RHI_GI_DIM_Y              16u
#define TR_RHI_FROXEL_X              160u
#define TR_RHI_FROXEL_Y              90u
#define TR_RHI_FROXEL_Z              64u
#define TR_RHI_PMREM_SIZE            64u
#define TR_RHI_PMREM_MIPS            5u

// Native GPU texture formats for tr_rhi_upload_compressed_bindless
#define TR_RHI_FMT_RGBA8_UNORM   1u
#define TR_RHI_FMT_SRGBA8_UNORM  2u
#define TR_RHI_FMT_BC1_UNORM     3u
#define TR_RHI_FMT_BC1_SRGB      4u
#define TR_RHI_FMT_BC2_UNORM     5u
#define TR_RHI_FMT_BC2_SRGB      6u
#define TR_RHI_FMT_BC3_UNORM     7u
#define TR_RHI_FMT_BC3_SRGB      8u
#define TR_RHI_FMT_BC4_UNORM     9u
#define TR_RHI_FMT_BC5_UNORM     10u
#define TR_RHI_FMT_BC6H_UF16     11u
#define TR_RHI_FMT_BC7_UNORM     12u
#define TR_RHI_FMT_BC7_SRGB      13u
#define TR_RHI_FMT_RGBA16_FLOAT  14u

// Per-mesh PBR material flags in TrRhiMeshMaterial.pbr_flags
#define TR_RHI_PBR_FLAG_VCOLOR          1u
#define TR_RHI_PBR_FLAG_WEAR            2u
#define TR_RHI_PBR_FLAG_ORM             4u
#define TR_RHI_PBR_FLAG_GLASS           8u
#define TR_RHI_PBR_FLAG_THRUSTER        16u
#define TR_RHI_PBR_FLAG_BARE_METAL      32u
#define TR_RHI_PBR_FLAG_HIRES_PBR       64u
#define TR_RHI_PBR_FLAG_TERRAIN_SPLAT   128u
#define TR_RHI_PBR_FLAG_WATER           256u
#define TR_RHI_PBR_FLAG_FOLIAGE         512u
#define TR_RHI_PBR_FLAG_PLANET_ORBITAL  1024u
#define TR_RHI_PBR_FLAG_LIGHTMAP        2048u
#define TR_RHI_PBR_FLAG_OBSIDIAN_FLOOR  4096u
#define TR_RHI_PBR_FLAG_UNLIT_EMISSIVE  8192u
#define TR_RHI_PBR_FLAG_BINDLESS        16384u
#define TR_RHI_PBR_FLAG_NORMAL_BC5      32768u
#define TR_RHI_PBR_FLAG_SELF_ILLUM_ALPHA 65536u
#define TR_RHI_PBR_FLAG_GLOSS_IN_NORM_A  131072u
#define TR_RHI_PBR_FLAG_HULL_DETAIL      262144u
#define TR_RHI_PBR_FLAG_SPECGLOW         524288u
#define TR_RHI_PBR_FLAG_ALPHA_BLEND      1048576u
#define TR_RHI_PBR_FLAG_ADDITIVE         2097152u
#define TR_RHI_PBR_FLAG_TRIPLANAR_ORGANIC 4194304u

// VFX primitive kinds in TrRhiVfxInstance.p1_kind[3]
#define TR_RHI_VFX_BEAM          0u
#define TR_RHI_VFX_GLOW          1u
#define TR_RHI_VFX_RING          2u
#define TR_RHI_VFX_SHIELD_RIPPLE 3u
#define TR_RHI_VFX_EXPLOSION     4u
#define TR_RHI_VFX_SCORCH_DECAL  5u
#define TR_RHI_VFX_ION_PLUME     6u
#define TR_RHI_VFX_SHOCKWAVE     7u
#define TR_RHI_VFX_HEAT_RING     8u
#define TR_RHI_VFX_CRONAU_STREAK 9u
#define TR_RHI_VFX_ESCAPE_POD    10u

// Feature bitflags in TrRhiSceneParams.feature_flags
#define TR_RHI_FEAT_SHADOWS        1u
#define TR_RHI_FEAT_BLOOM          2u
#define TR_RHI_FEAT_GPU_CULL       4u
#define TR_RHI_FEAT_LIGHTS         8u
#define TR_RHI_FEAT_GRID           16u
#define TR_RHI_FEAT_SPACE_SKY      32u
#define TR_RHI_FEAT_STUDIO_SKY     64u
#define TR_RHI_FEAT_ATMO_SKY       128u
#define TR_RHI_FEAT_LOW_ORBIT      256u
#define TR_RHI_FEAT_GTAO           512u
#define TR_RHI_FEAT_GALAXY_SKY     1024u
#define TR_RHI_FEAT_HIZ_OCCLUSION  2048u
#define TR_RHI_FEAT_MESHLETS       4096u
#define TR_RHI_FEAT_TEMPORAL       8192u
#define TR_RHI_FEAT_REFLEX         16384u
#define TR_RHI_FEAT_VSM            32768u
#define TR_RHI_FEAT_CLUSTERED_LIGHTS 65536u
#define TR_RHI_FEAT_GI             131072u
#define TR_RHI_FEAT_VOLUMETRICS    262144u
#define TR_RHI_FEAT_RT_REFLECTIONS 524288u
#define TR_RHI_FEAT_RT_SHADOWS     1048576u
#define TR_RHI_FEAT_RT_GI          2097152u
#define TR_RHI_FEAT_AUTO_EXPOSURE  4194304u
#define TR_RHI_FEAT_CINEMA_DOF     8388608u
#define TR_RHI_FEAT_CLUSTER_LOD    16777216u
#define TR_RHI_FEAT_RESTIR_DI      33554432u
#define TR_RHI_FEAT_RESTIR_GI      67108864u
#define TR_RHI_FEAT_VOL_CLOUDS     134217728u
#define TR_RHI_FEAT_PATHTRACE      268435456u
#define TR_RHI_FEAT_GPU_BOLT_LIGHTS 536870912u

// Phase 3 Upscaler Backend IDs
#define TR_RHI_UPSCALER_OFF   0u
#define TR_RHI_UPSCALER_AUTO  1u
#define TR_RHI_UPSCALER_TAAU  2u
#define TR_RHI_UPSCALER_FSR   3u
#define TR_RHI_UPSCALER_DLSS  4u
#define TR_RHI_UPSCALER_XESS  5u

// Phase 3 Upscaler Quality Modes
#define TR_RHI_QUALITY_NATIVE      0u // 1.00x (TAA / DLAA / FSR Native AA / XeSS Native AA)
#define TR_RHI_QUALITY_QUALITY     1u // 1.50x (e.g. 2560x1440 -> 3840x2160)
#define TR_RHI_QUALITY_BALANCED    2u // 1.70x (e.g. 2258x1270 -> 3840x2160)
#define TR_RHI_QUALITY_PERFORMANCE 3u // 2.00x (e.g. 1920x1080 -> 3840x2160)
#define TR_RHI_QUALITY_ULTRA_PERF  4u // 3.00x (e.g. 1280x720  -> 3840x2160)

// Phase 3 + Phase 4 Debug View Modes
#define TR_RHI_DEBUG_NONE           0u
#define TR_RHI_DEBUG_MOTION_VECTORS 1u
#define TR_RHI_DEBUG_LINEAR_DEPTH   2u
#define TR_RHI_DEBUG_REACTIVE_MASK  3u
#define TR_RHI_DEBUG_VSM_PAGES      4u
#define TR_RHI_DEBUG_LIGHT_HEATMAP  5u
#define TR_RHI_DEBUG_GI_RADIANCE    6u
#define TR_RHI_DEBUG_VOLUMETRICS    7u
#define TR_RHI_DEBUG_RT_REFLECTIONS 8u
#define TR_RHI_DEBUG_RT_SHADOWS     9u

// Phase 5 DirectStorage Compression Formats
#define TR_RHI_COMPRESS_NONE        0u
#define TR_RHI_COMPRESS_GDEFLATE    1u

#ifdef __cplusplus
#define TR_RHI_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#define TR_RHI_ALIGNAS(n) alignas(n)
#else
#define TR_RHI_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#define TR_RHI_ALIGNAS(n) _Alignas(n)
#endif

// ============================================================================
// Phase 0 ABI Structs
// ============================================================================

// Exact 64-byte hardware capability report matching `threert_rhi.RhiCaps` (`@repr(C, nopad)`).
typedef struct TrRhiCaps {
    uint32_t backend_id;
    uint32_t shader_model;       // e.g. 0x66 = SM 6.6, 0x68 = SM 6.8
    uint32_t mesh_shader_tier;   // 0 = none, 10 = D3D12_MESH_SHADER_TIER_1
    uint32_t raytracing_tier;    // 0 = none, 10 = 1.0, 11 = 1.1
    uint32_t enhanced_barriers;  // 1 if D3D12 Enhanced Barriers supported
    uint32_t bindless_tier;      // D3D12_RESOURCE_BINDING_TIER (1..3)
    uint32_t tearing_supported;  // 1 if DXGI_FEATURE_PRESENT_ALLOW_TEARING
    uint32_t hdr_supported;      // 1 if any attached output supports HDR10/2084
    float    hdr_max_nits;       // Reported output MaxLuminance (0 if unknown/SDR)
    uint32_t dedicated_vram_mb;  // Dedicated GPU video memory in MiB
    uint32_t agility_sdk_ver;    // Active Agility SDK version (e.g. 621) or 0
    uint32_t vendor_dll_flags;   // Bitmask of TR_RHI_DLL_* discovered dynamically
    uint32_t dcomp_supported;    // 1 if DirectComposition device creation succeeded
    uint32_t nvrhi_header_ver;   // nvrhi::c_HeaderVersion
    uint32_t surface_mode;       // TR_RHI_SURFACE_*
    uint32_t reserved0;
} TrRhiCaps;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiCaps) == 64u, "TrRhiCaps ABI size mismatch");

// Exact 40-byte smoke/frame telemetry matching `threert_rhi.SmokeStats` (`@repr(C, nopad)`).
typedef struct TrRhiSmokeStats {
    uint64_t gpu_us;
    uint64_t readback_us;
    uint64_t total_us;
    uint32_t draw_calls;
    uint32_t compute_dispatches;
    uint32_t swapchain_format;
    uint32_t status;
} TrRhiSmokeStats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiSmokeStats) == 40u, "TrRhiSmokeStats ABI size mismatch");

// Exact 16-byte meshlet build probe matching `threert_rhi.MeshletStats` (`@repr(C, nopad)`).
typedef struct TrRhiMeshletStats {
    uint32_t meshlet_count;
    uint32_t total_vertices;
    uint32_t total_triangles;
    uint32_t status;
} TrRhiMeshletStats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiMeshletStats) == 16u, "TrRhiMeshletStats ABI size mismatch");

// Exact 16-byte Win32 thread window probe for DirectComposition / pkg/ui integration.
typedef struct TrRhiWindowProbe {
    uint64_t hwnd;
    uint32_t style;
    uint32_t ex_style;
} TrRhiWindowProbe;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiWindowProbe) == 16u, "TrRhiWindowProbe ABI size mismatch");

// ============================================================================
// Phase 1 Scene Renderer ABI Structs (Byte-Identical to threert_wgpu / threert_scene)
// ============================================================================

// Exact 40-byte frame telemetry matching `threert_rhi.FrameStats` (`@repr(C, nopad)`).
typedef struct TrRhiFrameStats {
    uint64_t compute_render_us;
    uint64_t readback_us;
    uint64_t total_us;
    uint32_t instance_count;
    uint32_t draw_calls;
    uint32_t backend_id;
    uint32_t status;
} TrRhiFrameStats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiFrameStats) == 40u, "TrRhiFrameStats ABI size mismatch");

// 32-byte standard PBR vertex (`pos: float3, normal: float3, uv: float2`).
typedef struct TrRhiVertex {
    float pos[3];
    float normal[3];
    float uv[2];
} TrRhiVertex;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiVertex) == 32u, "TrRhiVertex ABI size mismatch");

// 64-byte GPU-skinned vertex.
typedef struct TrRhiSkinnedVertex {
    float pos[3];
    float normal[3];
    float uv[2];
    uint32_t joints[4];
    float weights[4];
} TrRhiSkinnedVertex;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiSkinnedVertex) == 64u, "TrRhiSkinnedVertex ABI size mismatch");

// 48-byte extended PBR vertex (primary UV, wear/lightmap UV2, packed RGBA8 vertex color).
typedef struct TrRhiPbrVertex {
    float pos[3];
    float normal[3];
    float uv[2];
    float uv2[2];
    uint32_t color;
    uint32_t pad;
} TrRhiPbrVertex;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPbrVertex) == 48u, "TrRhiPbrVertex ABI size mismatch");

// 64-byte per-mesh PBR material descriptor.
typedef struct TrRhiMeshMaterial {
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
} TrRhiMeshMaterial;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiMeshMaterial) == 64u, "TrRhiMeshMaterial ABI size mismatch");

// 96-byte instance layout matching `threert_scene.InstanceGpu`.
typedef struct TrRhiInstance {
    float model[16];
    float color_emissive[4];
    float mat_meta[4]; // x=metallic, y=roughness, z=mesh_id, w=flags
} TrRhiInstance;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiInstance) == 96u, "TrRhiInstance ABI size mismatch");

// 32-byte dynamic point light matching `threert_scene.PointLightGpu`.
typedef struct TrRhiPointLight {
    float pos_radius[4];
    float color_intensity[4];
} TrRhiPointLight;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPointLight) == 32u, "TrRhiPointLight ABI size mismatch");

// 48-byte additive HDR VFX primitive.
typedef struct TrRhiVfxInstance {
    float p0_rad[4];
    float p1_kind[4];
    float color_intensity[4];
} TrRhiVfxInstance;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiVfxInstance) == 48u, "TrRhiVfxInstance ABI size mismatch");

// 464-byte scene frame parameters.
typedef struct TrRhiSceneParams {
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
    float light_vp1[16];
    float light_vp2[16];
    float csm_splits[4];
    float atmo_rayleigh[4];
    float atmo_mie_clouds[4];
    float atmo_ground_tint[4];
} TrRhiSceneParams;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiSceneParams) == 464u, "TrRhiSceneParams ABI size mismatch");

// ============================================================================
// Phase 0 Device / Surface / Probe API
// ============================================================================

uint64_t tr_rhi_create(uint32_t width, uint32_t height, uint32_t enable_validation);
uint64_t tr_rhi_create_vulkan(uint32_t width, uint32_t height, uint32_t enable_validation);
uint32_t tr_rhi_vulkan_available(void);
void     tr_rhi_destroy(uint64_t handle);
uint32_t tr_rhi_query_caps(uint64_t handle, TrRhiCaps *caps_out);
uint64_t tr_rhi_adapter_info(uint64_t handle, uint8_t *out, size_t out_len);
uint32_t tr_rhi_backend_id(uint64_t handle);
uint32_t tr_rhi_has_bc_compression(uint64_t handle);
uint32_t tr_rhi_surface_format(uint64_t handle);

uint32_t tr_rhi_render_smoke_rgba8(
    uint64_t handle,
    float time_sec,
    uint8_t *rgba_out,
    size_t rgba_len,
    TrRhiSmokeStats *stats_out
);

uint32_t tr_rhi_attach_hwnd(
    uint64_t handle,
    uint64_t hwnd,
    uint32_t width,
    uint32_t height,
    uint32_t hdr_mode,
    uint32_t vsync
);

uint32_t tr_rhi_attach_dcomp_hwnd(
    uint64_t handle,
    uint64_t hwnd,
    uint32_t width,
    uint32_t height,
    uint32_t hdr_mode
);

// Attaches a DirectComposition visual swapchain as the `topmost = FALSE` underlay beneath
// an existing `topmost = TRUE` DirectComposition UI window (such as Blood `pkg/ui` Standard/OverlayHud).
uint32_t tr_rhi_attach_dcomp_underlay_hwnd(
    uint64_t handle,
    uint64_t hwnd,
    uint32_t width,
    uint32_t height,
    uint32_t hdr_mode
);

uint32_t tr_rhi_probe_hwnd_dcomp(uint64_t hwnd);

uint32_t tr_rhi_resize_surface(
    uint64_t handle,
    uint32_t width,
    uint32_t height,
    uint32_t vsync
);

void tr_rhi_detach_surface(uint64_t handle);

uint32_t tr_rhi_present_smoke(
    uint64_t handle,
    float time_sec,
    TrRhiSmokeStats *stats_out
);

uint64_t tr_rhi_create_test_hwnd(uint32_t width, uint32_t height, uint32_t layered_dcomp);
void     tr_rhi_destroy_test_hwnd(uint64_t hwnd);

uint32_t tr_rhi_build_meshlets_probe(
    const float *positions_xyz,
    size_t float_count,
    const uint32_t *indices,
    size_t index_count,
    TrRhiMeshletStats *stats_out
);

uint32_t tr_rhi_probe_vendor_dlls(void);
uint32_t tr_rhi_probe_thread_window(TrRhiWindowProbe *out);

// ============================================================================
// Phase 1 Full Scene Renderer Parity API
// ============================================================================

// Creates an NVRHI DX12 device with the complete 7-pass HDR PBR + CSM + PMREM + GTAO + Bloom + VFX scene pipeline.
uint64_t tr_rhi_create_scene(
    uint32_t width,
    uint32_t height,
    uint32_t instance_cap,
    uint32_t enable_validation
);

// Phase 6D: Creates an NVRHI Vulkan 1.3 device (dynamic vulkan-1.dll / libvulkan.so.1, zero hard PE imports)
// running the identical full scene pipeline over dual-compiled Vulkan 1.3 SPIR-V SM 6.6 shaders.
uint64_t tr_rhi_create_scene_vulkan(
    uint32_t width,
    uint32_t height,
    uint32_t instance_cap,
    uint32_t enable_validation
);

uint32_t tr_rhi_upload_mesh(
    uint64_t handle,
    uint32_t slot,
    const TrRhiVertex *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count
);

uint32_t tr_rhi_upload_skinned_mesh(
    uint64_t handle,
    uint32_t slot,
    uint32_t skin_slot,
    float bound_radius,
    const TrRhiSkinnedVertex *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count
);

uint32_t tr_rhi_update_skin_palette(
    uint64_t handle,
    uint32_t skin_slot,
    const float *mat_floats,
    size_t float_count
);

uint32_t tr_rhi_upload_pbr_mesh(
    uint64_t handle,
    uint32_t slot,
    const TrRhiPbrVertex *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count
);

uint32_t tr_rhi_set_mesh_material(
    uint64_t handle,
    uint32_t slot,
    const TrRhiMeshMaterial *mat
);

// Sets up to 64 packed (albedo_bindless_id | (normal_bindless_id << 16)) entries for
// single-draw multi-layer bindless .TED terrain splatting (Path A: TERRAIN_SPLAT | BINDLESS).
uint32_t tr_rhi_set_terrain_layers(
    uint64_t handle,
    const uint32_t *packed_layers,
    uint32_t count
);

uint32_t tr_rhi_upload_texture(
    uint64_t handle,
    uint32_t slot,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba,
    size_t rgba_len
);

uint32_t tr_rhi_upload_normal_texture(
    uint64_t handle,
    uint32_t slot,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba,
    size_t rgba_len
);

uint32_t tr_rhi_upload_dds_texture(
    uint64_t handle,
    uint32_t slot,
    uint32_t is_normal,
    const uint8_t *dds_bytes,
    size_t dds_len
);

uint32_t tr_rhi_upload_pbr_bc3_mips(
    uint64_t handle,
    uint32_t bank,
    uint32_t slot,
    uint32_t mip_count,
    const uint8_t *bc3_bytes,
    size_t bc3_len
);

uint32_t tr_rhi_upload_pbr_rgba(
    uint64_t handle,
    uint32_t bank,
    uint32_t slot,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba,
    size_t rgba_len
);

uint32_t tr_rhi_set_vfx(
    uint64_t handle,
    const TrRhiVfxInstance *vfx,
    size_t vfx_count
);

uint32_t tr_rhi_render_scene_rgba8(
    uint64_t handle,
    const TrRhiSceneParams *params,
    const float *frustum_planes,
    size_t frustum_planes_len,
    const TrRhiInstance *instances,
    size_t instance_count,
    const uint32_t *mesh_offsets,
    size_t mesh_offsets_len,
    const uint32_t *mesh_counts,
    size_t mesh_counts_len,
    const TrRhiPointLight *lights,
    size_t light_count,
    uint8_t *rgba_out,
    size_t rgba_len,
    TrRhiFrameStats *stats_out
);

uint32_t tr_rhi_render_scene_present(
    uint64_t handle,
    const TrRhiSceneParams *params,
    const float *frustum_planes,
    size_t frustum_planes_len,
    const TrRhiInstance *instances,
    size_t instance_count,
    const uint32_t *mesh_offsets,
    size_t mesh_offsets_len,
    const uint32_t *mesh_counts,
    size_t mesh_counts_len,
    const TrRhiPointLight *lights,
    size_t light_count,
    TrRhiFrameStats *stats_out
);

uint32_t tr_rhi_bench_scene_gpu(
    uint64_t handle,
    uint32_t frames,
    const TrRhiSceneParams *params,
    const float *frustum_planes,
    size_t frustum_planes_len,
    const TrRhiInstance *instances,
    size_t instance_count,
    const uint32_t *mesh_offsets,
    size_t mesh_offsets_len,
    const uint32_t *mesh_counts,
    size_t mesh_counts_len,
    const TrRhiPointLight *lights,
    size_t light_count,
    TrRhiFrameStats *stats_out
);

// ============================================================================
// Phase 2 ABI Structs & Functions — SM 6.6 Bindless, Mega-Buffers, Meshlets, Hi-Z & Asset Overrides
// ============================================================================

// Exact 48-byte bindless descriptor heap telemetry (`@repr(C, nopad)`).
typedef struct TrRhiBindlessStats {
    uint64_t vram_bytes;
    uint32_t live_textures;
    uint32_t heap_capacity;
    uint32_t max_capacity;
    uint32_t bc7_count;
    uint32_t bc6h_count;
    uint32_t bc5_count;
    uint32_t bc3_count;
    uint32_t bc1_count;
    uint32_t bc4_count;
    uint32_t rgba_count;
} TrRhiBindlessStats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiBindlessStats) == 48u, "TrRhiBindlessStats ABI size mismatch");

// Exact 48-byte unified mega-buffer, meshlet & Hi-Z telemetry (`@repr(C, nopad)`).
typedef struct TrRhiMegaMeshStats {
    uint64_t mega_vram_bytes;
    uint32_t mesh_slots_used;
    uint32_t total_meshlets;
    uint32_t rigid_vertices;
    uint32_t skinned_vertices;
    uint32_t pbr_vertices;
    uint32_t total_indices;
    uint32_t mesh_shader_active;
    uint32_t hiz_mips;
    uint32_t hiz_pass2_enabled;
    uint32_t reserved0;
} TrRhiMegaMeshStats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiMegaMeshStats) == 48u, "TrRhiMegaMeshStats ABI size mismatch");

// Exact 40-byte asset key/hash override entry (RTX Remix pattern: stock/Workshop -> remaster override).
typedef struct TrRhiAssetOverride {
    uint64_t key_hash;        // Normalized FNV-1a-64 hash from tr_rhi_hash_asset_key
    uint32_t scope;           // 0 = stock, 1 = remaster, 2 = workshop_mod
    uint32_t priority;        // Higher wins when multiple overrides match within max_scope
    uint32_t mesh_slot;       // 0xFFFFFFFF if no mesh override
    uint32_t bindless_albedo; // 0 if no albedo override
    uint32_t bindless_normal; // 0 if no normal override
    uint32_t bindless_orm;    // 0 if no ORM override
    uint32_t bindless_wear;   // 0 if no wear override
    uint32_t pbr_flags;       // TR_RHI_PBR_FLAG_*
} TrRhiAssetOverride;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiAssetOverride) == 40u, "TrRhiAssetOverride ABI size mismatch");

// Uploads a native DDS file (Legacy FourCC DXT1/DXT3/DXT5/ATI1/ATI2 or DX10 BC1/BC3/BC4/BC5/BC6H/BC7/RGBA8/RGBA16F)
// at any resolution + full mip chain with zero CPU resampling into the SM 6.6 bindless heap.
// Returns opaque bindless texture ID (>= 3), or 0 on error.
uint32_t tr_rhi_upload_dds_bindless(
    uint64_t handle,
    const uint8_t *dds_bytes,
    size_t dds_len,
    uint32_t is_srgb
);

// Uploads raw cooked compressed/uncompressed mip data (`TR_RHI_FMT_*`) directly into the bindless heap.
uint32_t tr_rhi_upload_compressed_bindless(
    uint64_t handle,
    uint32_t format_id,
    uint32_t width,
    uint32_t height,
    uint32_t mip_count,
    const uint8_t *data,
    size_t data_len
);

// Uploads an arbitrary-resolution RGBA8 image into the bindless heap (with optional box-filter mipmap chain).
uint32_t tr_rhi_upload_rgba_bindless(
    uint64_t handle,
    uint32_t width,
    uint32_t height,
    uint32_t is_srgb,
    uint32_t gen_mips,
    const uint8_t *rgba,
    size_t rgba_len
);

uint32_t tr_rhi_update_bindless_subrect_rgba(
    uint64_t handle,
    uint32_t tex_id,
    uint32_t x,
    uint32_t y,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba,
    size_t rgba_len
);

uint32_t tr_rhi_release_bindless_texture(uint64_t handle, uint32_t tex_id);
uint32_t tr_rhi_bindless_stats(uint64_t handle, TrRhiBindlessStats *stats_out);
uint32_t tr_rhi_mega_mesh_stats(uint64_t handle, TrRhiMegaMeshStats *stats_out);
uint32_t tr_rhi_reset_mega_meshes(uint64_t handle);

uint64_t tr_rhi_hash_asset_key(const uint8_t *key, size_t key_len);
uint32_t tr_rhi_register_asset_override(uint64_t handle, const TrRhiAssetOverride *override_in);
uint32_t tr_rhi_resolve_asset_override(uint64_t handle, uint64_t key_hash, uint32_t max_scope, TrRhiAssetOverride *override_out);
void     tr_rhi_clear_asset_overrides(uint64_t handle);

// ============================================================================
// Phase 3 ABI v2 — Temporal Motion Vectors, DLSS / FSR / XeSS / TAAU Upscaling & True HDR
// ============================================================================

// Exact 64-byte temporal upscaler & HDR display configuration (`@repr(C, nopad)`).
typedef struct TrRhiTemporalConfig {
    uint32_t upscaler_mode;   // TR_RHI_UPSCALER_* (0=Off, 1=Auto, 2=TAAU, 3=FSR, 4=DLSS, 5=XeSS)
    uint32_t quality_mode;    // TR_RHI_QUALITY_* (0=Native..4=UltraPerf)
    uint32_t display_width;   // Output width in pixels (0 = keep current)
    uint32_t display_height;  // Output height in pixels (0 = keep current)
    uint32_t hdr_mode;        // TR_RHI_HDR_OFF / HDR10 / SCRGB
    uint32_t debug_view;      // TR_RHI_DEBUG_* (0=Off, 1=MotionVectors, 2=LinearDepth, 3=Reactive)
    uint32_t reflex_mode;     // 0=Off, 1=LowLatency, 2=LowLatency+Boost
    uint32_t reset_history;   // 1 = force clean history reset on next frame
    float    sharpness;       // RCAS / FSR sharpening [0.0..1.0]
    float    hdr_peak_nits;   // Target display peak luminance (default 1000.0 nits)
    float    hdr_paper_white; // Reference SDR/UI white luminance (default 250.0 nits)
    float    camera_near;     // Perspective near plane (default 0.25)
    float    camera_far;      // Perspective far plane (default 360.0)
    float    camera_fov_y;    // Vertical FOV in radians (default 0.86)
    float    frame_delta_ms;  // Frame delta time in ms (default 16.67)
    float    exposure_bias;   // Optional pre-exposure scale (default 1.0)
} TrRhiTemporalConfig;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiTemporalConfig) == 64u, "TrRhiTemporalConfig ABI size mismatch");

// Exact 64-byte temporal upscaler telemetry (`@repr(C, nopad)`).
typedef struct TrRhiTemporalStats {
    uint64_t frame_index;
    uint64_t upscale_us;
    uint32_t requested_upscaler;
    uint32_t active_upscaler;    // Actual running backend (0=Off, 2=TAAU, 3=FSR, 4=DLSS, 5=XeSS)
    uint32_t quality_mode;
    uint32_t render_width;
    uint32_t render_height;
    uint32_t display_width;
    uint32_t display_height;
    uint32_t available_backends; // Bitmask: (1<<2) TAAU | (1<<3) FSR | (1<<4) DLSS | (1<<5) XeSS
    uint32_t reflex_active;
    uint32_t tracked_entities;
    float    jitter_x;
    float    jitter_y;
} TrRhiTemporalStats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiTemporalStats) == 64u, "TrRhiTemporalStats ABI size mismatch");

uint32_t tr_rhi_configure_temporal(uint64_t handle, const TrRhiTemporalConfig *cfg);
uint32_t tr_rhi_set_instance_ids(uint64_t handle, const uint64_t *entity_ids, size_t count);
uint32_t tr_rhi_reset_temporal_history(uint64_t handle);
uint32_t tr_rhi_temporal_stats(uint64_t handle, TrRhiTemporalStats *stats_out);
uint32_t tr_rhi_reflex_sleep(uint64_t handle);

// ============================================================================
// Phase 4 ABI — 16K Virtual Shadow Maps, 4,096+ Clustered Lights, Brixel GI & Froxel Volumetrics
// ============================================================================

// Exact 64-byte Phase 4 lighting & atmosphere configuration (`@repr(C, nopad)`).
typedef struct TrRhiLightingConfig {
    uint32_t enable_vsm;          // 1 = 16K Virtual Shadow Maps (depth-driven paging + static cache)
    uint32_t enable_clustered;    // 1 = 16x9x24 Clustered Forward+ lighting (up to 4,096 lights)
    uint32_t enable_gi;           // 1 = 2-Cascade Compute SDF + Radiance Brick GI (Brixelizer-arch)
    uint32_t enable_volumetrics;  // 1 = 160x90x64 Temporal Froxel volumetric fog, smoke & nebulae
    float    vsm_bias;            // VSM normal/receiver shadow bias multiplier (default 1.0)
    float    vsm_softness;        // VSM PCF/PCSS filter radius multiplier (default 1.0)
    float    gi_intensity;        // Indirect diffuse bounce intensity (default 1.0)
    float    gi_ao_strength;      // 3D SDF indirect occlusion strength (default 0.65)
    float    vol_density;         // Base froxel fog/mist density multiplier (default 1.0)
    float    vol_height_falloff;  // Exponential height falloff on land/low-orbit (default 0.045)
    float    vol_scattering_g;    // Henyey-Greenstein anisotropy [-0.8..0.9] (default 0.65)
    float    vol_smoke_intensity; // Battle smoke & explosion light-scatter gain (default 1.0)
    float    vol_nebula_intensity;// Space battle nebula wisp gain (default 0.45)
    float    vol_color_r;         // Optional volumetric scattering tint RGB (0 = derive from fog/sky)
    float    vol_color_g;
    float    vol_color_b;
} TrRhiLightingConfig;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiLightingConfig) == 64u, "TrRhiLightingConfig ABI size mismatch");

// Exact 64-byte Phase 4 live lighting telemetry (`@repr(C, nopad)`).
typedef struct TrRhiLightingStats {
    uint32_t vsm_active;
    uint32_t vsm_virtual_res;       // 16384 (4 clipmaps x 4096^2 effective multi-scale footprint)
    uint32_t vsm_phys_pages_total;  // 512 (32x16 physical 128x128 tiles in 4096x2048 D32_FLOAT atlas)
    uint32_t vsm_pages_requested;   // Pages marked visible by depth buffer (tracked per frame)
    uint32_t vsm_pages_cached;      // Static pages reused without re-rasterization
    uint32_t vsm_pages_dirty;       // Dynamic/newly revealed pages re-rasterized
    uint32_t clustered_active;
    uint32_t active_lights;         // Uploaded dynamic lights (up to 4,096)
    uint32_t total_clusters;        // 3,456 (16x9x24)
    uint32_t gi_active;
    uint32_t gi_voxels_total;       // 32,768 (2 cascades x 32x16x32)
    uint32_t volumetrics_active;
    uint32_t froxels_total;         // 921,600 (160x90x64)
    uint32_t vsm_draws;             // Indirect VSM draws executed
    uint64_t lighting_pass_us;      // Combined Phase 4 GPU/encode telemetry
} TrRhiLightingStats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiLightingStats) == 64u, "TrRhiLightingStats ABI size mismatch");

uint32_t tr_rhi_configure_lighting(uint64_t handle, const TrRhiLightingConfig *cfg);
uint32_t tr_rhi_lighting_stats(uint64_t handle, TrRhiLightingStats *stats_out);

// Exact 160-byte live Weather & Atmosphere configuration (`@repr(C, nopad)`).
// Drives native DX12/Vulkan sky dome, PMREM IBL, volumetric fog, aerial perspective,
// ground frost/snow accumulation, lightning flashes, and visor rain/dust optics.
typedef struct TrRhiWeatherConfig {
    uint32_t enabled;         // 1 = ImmersiveWeather / planet atmosphere active
    uint32_t storm_mode;      // STORM_MODE 0..36 (land) or SPACE_STORM_MODE 0..11 (space)
    float    storm_level;     // [0..1] live weather / storm intensity
    float    volcanic_glow;   // [0..1] volcanic magma cloud under-lighting
    float    wx_zenith[4];    // rgb = linear zenith sky color, w = fog tint weight
    float    wx_horizon[4];   // rgb = linear horizon sky color, w = cloud cover [0..1]
    float    wx_optics[4];    // x = sunGlare, y = windStretch, z = dust/haboob [0..1], w = starVis [0..1]
    float    wx_formation[4]; // xyz = cloud morph (detail, billow, rolls), w = low storm deck [0..1]
    float    wx_phenomena[4]; // x = rainShafts, y = halo(>1.15 prism), z = aurora/special(0..5), w = haze(>1.15 meteors/>2.1 comets)
    float    wx_lightning[4]; // xyz = Y-up flash direction, w = live sheet-lightning intensity [0..2]
    float    wx_sky_flow[4];  // xy = wind-driven sky/cloud UV flow, z = planet sky seed, w = planetary rings [0..1]
    float    wx_surface[4];   // x = groundFrost [0..1], y = rainLens [0..1], z = dustLens [0..1], w = nightFactor [0..1]
    float    wx_wind_fog[4];  // xy = live wind (wx, wz) Y-up, z = fogStart, w = fogEnd
} TrRhiWeatherConfig;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiWeatherConfig) == 160u, "TrRhiWeatherConfig ABI size mismatch");

// Configures live weather & atmosphere parameters (passing NULL resets to clear defaults).
uint32_t tr_rhi_configure_weather(uint64_t handle, const TrRhiWeatherConfig *cfg);

// ============================================================================
// Phase 5 ABI — Hardware DXR 1.1 / Vulkan RayQuery & DirectStorage GPU Streaming
// ============================================================================

// Exact 64-byte Phase 5 hardware ray tracing configuration (`@repr(C, nopad)`).
typedef struct TrRhiRayTracingConfig {
    uint32_t enable_rt_reflections; // 1 = DXR 1.1 / RayQuery reflections
    uint32_t enable_rt_shadows;     // 1 = DXR 1.1 / RayQuery soft sun area-light shadows
    uint32_t enable_rt_gi;          // 1 = Hybrid 1-bounce RayQuery diffuse GI augment
    uint32_t half_res;              // 1 = trace at half render res + edge-aware upsample (default 1)
    uint32_t max_tlas_instances;    // TLAS instance cap (0 = default 4096)
    uint32_t blas_build_budget;     // Max new BLAS builds per frame (0 = default 64)
    uint32_t denoise_passes;        // Edge-stopping A-Trous passes [0..3] (default 2)
    uint32_t reset_history;         // 1 = reset spatiotemporal denoiser history
    float    reflection_intensity;  // Specular RT reflection blend strength (default 1.0)
    float    roughness_cutoff;      // Max roughness to trace RT reflections (default 0.72)
    float    max_ray_distance;      // Max RT reflection trace distance (default 180.0)
    float    shadow_sun_radius;     // Sun angular radius in radians for soft penumbra (default 0.018)
    float    shadow_blend;          // Blend weight [0..1] vs VSM/CSM (default 0.85)
    float    rt_gi_intensity;       // Hybrid RTGI diffuse bounce gain (default 0.75)
    float    temporal_alpha;        // Base temporal denoiser blend alpha (default 0.14)
    float    normal_bias;           // Ray origin normal offset bias (default 0.06)
} TrRhiRayTracingConfig;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiRayTracingConfig) == 64u, "TrRhiRayTracingConfig ABI size mismatch");

// Exact 64-byte Phase 5 live hardware ray tracing telemetry (`@repr(C, nopad)`).
typedef struct TrRhiRayTracingStats {
    uint32_t hw_supported;          // 1 if GPU supports DXR 1.1 / RayQuery
    uint32_t rt_reflections_active; // 1 if RT reflections executed this frame
    uint32_t rt_shadows_active;     // 1 if RT soft shadows executed this frame
    uint32_t rt_gi_active;          // 1 if hybrid RTGI executed this frame
    uint32_t blas_built_total;      // Total resident BLAS count (rigid + PBR + skinned)
    uint32_t blas_compacted;        // Compacted static BLAS count
    uint32_t blas_skinned_refits;   // Skinned BLAS refits executed this frame
    uint32_t tlas_instances;        // Live TLAS instances built this frame
    uint32_t trace_width;           // Actual trace dispatch width
    uint32_t trace_height;          // Actual trace dispatch height
    uint32_t denoise_passes;        // Active A-Trous passes executed
    uint32_t fallback_active;       // 1 if RT requested on non-RT GPU (clean raster fallback)
    uint64_t blas_tlas_us;          // CPU/encode time for BLAS/TLAS updates
    uint64_t rt_pass_us;            // Combined RT trace + denoise pass timing
} TrRhiRayTracingStats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiRayTracingStats) == 64u, "TrRhiRayTracingStats ABI size mismatch");

// Exact 64-byte Phase 5 DirectStorage / async IStreamQueue telemetry (`@repr(C, nopad)`).
typedef struct TrRhiStreamStats {
    uint32_t dstorage_active;        // 1 if Microsoft DirectStorage DLL loaded & active
    uint32_t gpu_decompression;      // 1 if DirectStorage GPU GDeflate decompression active
    uint32_t requests_submitted;     // Total async stream requests submitted
    uint32_t requests_completed;     // Total async stream requests completed & bound
    uint32_t pending_requests;       // In-flight requests awaiting GPU fence
    uint32_t gdeflate_requests;      // Requests decompressed via DirectStorage GDeflate
    uint64_t bytes_streamed;         // Total uncompressed bytes streamed to VRAM
    uint64_t gdeflate_bytes_in;      // Total GDeflate compressed input bytes
    uint64_t gdeflate_bytes_out;     // Total GDeflate decompressed output bytes
    uint64_t last_submit_us;         // Last submit batch CPU latency (microseconds)
    uint64_t peak_submit_us;         // Peak submit batch CPU latency (microseconds)
} TrRhiStreamStats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiStreamStats) == 64u, "TrRhiStreamStats ABI size mismatch");

// Exact 32-byte world-space dynamic transparent / additive triangle vertex (`@repr(C, nopad)`).
// flags: bit0 = additive(1) vs alpha-blend(0), bit1 = hdr_emissive_boost, bit2 = mask_from_luma
typedef struct TrRhiAlphaVertex {
    float    pos[3];
    float    uv[2];
    uint32_t color;
    uint32_t tex_id;
    uint32_t flags;
} TrRhiAlphaVertex;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiAlphaVertex) == 32u, "TrRhiAlphaVertex ABI size mismatch");

// GPU-expanded world-space quad. Axes are half-extents; color, tex_id and flags match TrRhiAlphaVertex.
typedef struct TrRhiAlphaQuad {
    TR_RHI_ALIGNAS(16) float center[3];
    uint32_t color;
    float    axis_u[3];
    uint32_t tex_id;
    float    axis_v[3];
    uint32_t flags;
    float    uv_rect[4]; // u0, v0, u1, v1
} TrRhiAlphaQuad;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiAlphaQuad) == 64u, "TrRhiAlphaQuad ABI size mismatch");
#ifdef __cplusplus
static_assert(alignof(TrRhiAlphaQuad) == 16u, "TrRhiAlphaQuad ABI alignment mismatch");
static_assert(offsetof(TrRhiAlphaQuad, center)  ==  0u, "TrRhiAlphaQuad.center offset mismatch");
static_assert(offsetof(TrRhiAlphaQuad, color)   == 12u, "TrRhiAlphaQuad.color offset mismatch");
static_assert(offsetof(TrRhiAlphaQuad, axis_u)  == 16u, "TrRhiAlphaQuad.axis_u offset mismatch");
static_assert(offsetof(TrRhiAlphaQuad, tex_id)  == 28u, "TrRhiAlphaQuad.tex_id offset mismatch");
static_assert(offsetof(TrRhiAlphaQuad, axis_v)  == 32u, "TrRhiAlphaQuad.axis_v offset mismatch");
static_assert(offsetof(TrRhiAlphaQuad, flags)   == 44u, "TrRhiAlphaQuad.flags offset mismatch");
static_assert(offsetof(TrRhiAlphaQuad, uv_rect) == 48u, "TrRhiAlphaQuad.uv_rect offset mismatch");
#endif

// Exact 16-byte world-space line segment vertex (`@repr(C, nopad)`).
typedef struct TrRhiLineVertex {
    float    pos[3];
    uint32_t color;
} TrRhiLineVertex;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiLineVertex) == 16u, "TrRhiLineVertex ABI size mismatch");

// Exact 24-byte 2D screen-space textured overlay vertex (`@repr(C, nopad)`).
// pos: normalized viewport [0..1, 0..1] top-left origin; tex_id: 0 = solid white or bindless RGBA8 atlas.
typedef struct TrRhiOverlayVertex {
    float    pos[2];
    float    uv[2];
    uint32_t color;
    uint32_t tex_id;
} TrRhiOverlayVertex;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiOverlayVertex) == 24u, "TrRhiOverlayVertex ABI size mismatch");

uint32_t tr_rhi_set_alpha_verts(
    uint64_t handle,
    const TrRhiAlphaVertex *verts,
    size_t alpha_vert_count,
    size_t additive_vert_count
);

// Blend descriptors first, then additive. NULL or two zero counts clears only the quad stream.
uint32_t tr_rhi_set_alpha_quads(
    uint64_t handle,
    const TrRhiAlphaQuad *quads,
    size_t blend_count,
    size_t additive_count
);

uint32_t tr_rhi_set_line_verts(
    uint64_t handle,
    const TrRhiLineVertex *verts,
    size_t vert_count
);

uint32_t tr_rhi_set_overlay_verts(
    uint64_t handle,
    const TrRhiOverlayVertex *verts,
    size_t vert_count
);

uint32_t tr_rhi_configure_raytracing(uint64_t handle, const TrRhiRayTracingConfig *cfg);
uint32_t tr_rhi_raytracing_stats(uint64_t handle, TrRhiRayTracingStats *stats_out);

uint32_t tr_rhi_stream_submit_file_dds(
    uint64_t handle,
    const uint8_t *path_utf8,
    size_t path_len,
    uint64_t file_offset,
    uint32_t file_bytes,
    uint32_t is_srgb
);

uint32_t tr_rhi_stream_submit_memory_texture(
    uint64_t handle,
    uint32_t format_id,
    uint32_t width,
    uint32_t height,
    uint32_t mip_count,
    uint32_t compression_fmt,
    uint32_t uncompressed_bytes,
    const uint8_t *data,
    size_t data_len
);

uint32_t tr_rhi_stream_gdeflate_compress(
    uint64_t handle,
    const uint8_t *src,
    size_t src_len,
    uint8_t *dst_out,
    size_t dst_cap,
    size_t *out_len
);

// Parses a memory-resident DDS file header and streams its full mip chain via DirectStorage / async IStreamQueue.
uint32_t tr_rhi_stream_submit_memory_dds(
    uint64_t handle,
    const uint8_t *dds_bytes,
    size_t dds_len,
    uint32_t is_srgb
);

// Streams a pre-cooked GDeflate-compressed, D3D12 copyable-footprint texture slice directly from disk -> GPU VRAM.
uint32_t tr_rhi_stream_submit_file_gdeflate(
    uint64_t handle,
    const uint8_t *path_utf8,
    size_t path_len,
    uint64_t file_offset,
    uint32_t compressed_bytes,
    uint32_t format_id,
    uint32_t width,
    uint32_t height,
    uint32_t mip_count,
    uint32_t uncompressed_footprint_bytes
);

// Thread-safe helper: packs tightly-packed raw mips into exact D3D12 GetCopyableFootprints layout and GDeflate-compresses.
// Pass dst_out == NULL to query required buffer bound (out_compressed_len) and exact footprint size (out_footprint_bytes).
uint32_t tr_rhi_stream_cook_gdeflate_texture(
    uint64_t handle,
    uint32_t format_id,
    uint32_t width,
    uint32_t height,
    uint32_t mip_count,
    const uint8_t *raw_mips,
    size_t raw_len,
    uint8_t *dst_out,
    size_t dst_cap,
    size_t *out_compressed_len,
    uint32_t *out_footprint_bytes
);

uint32_t tr_rhi_stream_poll(uint64_t handle);
uint32_t tr_rhi_stream_flush(uint64_t handle);
uint32_t tr_rhi_stream_stats(uint64_t handle, TrRhiStreamStats *stats_out);

// Exact 64-byte hardware GPU pass-level timestamp breakdown (microseconds, non-blocking 3-frame ring).
typedef struct TrRhiPassTimings {
    uint32_t valid;              // 1 once at least one GPU frame ring slot has resolved
    uint32_t frame_index;        // Low 32 bits of the profiled frame index
    uint32_t cull_us;            // Pass 0 PMREM + Pass 1 GPU Frustum/Hi-Z Culling
    uint32_t vsm_zpre_us;        // Pass 1b Phase 4 Pre-Scene (Z-Prepass, VSM, Clustered, GI) + Pass 2 CSM
    uint32_t opaque_pass1_us;    // Pass 3a Opaque PBR / Mesh Shader Geometry Pass 1
    uint32_t hiz_pass2_us;       // Pass 3a-hiz Conservative Hi-Z Pyramid + Pass 2 Disocclusion
    uint32_t sky_us;             // Pass 3b-sky Atmospheric / Space / Galaxy Sky
    uint32_t rt_us;              // Pass 3b-rt Linear Depth + Hardware DXR 1.1 / RayQuery + Denoise
    uint32_t transparent_vfx_us; // Pass 3b-vfx + Alpha Blend/Add + Tactical Lines
    uint32_t gtao_vol_us;        // Pass 3c/3d GTAO + Pass 3e Froxel Volumetrics / 3D Fluid Smoke
    uint32_t upscaler_us;        // Pass 3e DLSS / FSR / XeSS / TAAU + RCAS
    uint32_t post_us;            // Pass 4/5 Bloom + Auto-Exposure + Pass 6 Filmic Post + 2D Overlay
    uint32_t total_gpu_us;       // Hardware GPU frame total (first timestamp -> final timestamp)
    uint32_t cpu_encode_us;      // CPU encode_scene_frame() duration (microseconds)
    uint32_t reserved[2];        // Pads struct to exact 64 bytes (16 x uint32_t)
} TrRhiPassTimings;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPassTimings) == 64u, "TrRhiPassTimings ABI size mismatch");

uint32_t tr_rhi_query_pass_timings(uint64_t handle, TrRhiPassTimings *timings_out);

// Batched mega-buffer uploads: records multiple mesh uploads into a single command list submit.
uint32_t tr_rhi_begin_upload_batch(uint64_t handle);
uint32_t tr_rhi_end_upload_batch(uint64_t handle);

// Zero-copy transient views (caller must keep pointer valid until next tr_rhi_render_scene_* returns).
uint32_t tr_rhi_set_alpha_verts_ref(
    uint64_t handle,
    const TrRhiAlphaVertex *verts,
    size_t alpha_vert_count,
    size_t additive_vert_count
);
uint32_t tr_rhi_set_alpha_quads_ref(
    uint64_t handle,
    const TrRhiAlphaQuad *quads,
    size_t blend_count,
    size_t additive_count
);
uint32_t tr_rhi_set_overlay_verts_ref(
    uint64_t handle,
    const TrRhiOverlayVertex *verts,
    size_t vert_count
);

// Retained static scene instances: uploaded once to GPU instance_buf[0..S-1], merged with per-frame dynamic instances.
uint32_t tr_rhi_set_static_instances(
    uint64_t handle,
    const TrRhiInstance *instances,
    size_t instance_count,
    const uint32_t *mesh_offsets,
    size_t mesh_offsets_len,
    const uint32_t *mesh_counts,
    size_t mesh_counts_len
);
uint32_t tr_rhi_clear_static_instances(uint64_t handle);

// Retained static world-space alpha/additive vertices: uploaded once to a persistent GPU buffer
// and drawn in Pass 3b-alpha ahead of per-frame dynamic alpha/additive vertices (zero per-frame upload).
uint32_t tr_rhi_set_static_alpha_verts(
    uint64_t handle,
    const TrRhiAlphaVertex *verts,
    size_t alpha_vert_count,
    size_t additive_vert_count
);
uint32_t tr_rhi_clear_static_alpha_verts(uint64_t handle);

// NVIDIA Reflex / PCL markers & frame-interval limiter (fps_cap=0 disables host limit).
#define TR_RHI_REFLEX_MARKER_SIM_START     0u
#define TR_RHI_REFLEX_MARKER_SIM_END       1u
#define TR_RHI_REFLEX_MARKER_SUBMIT_START  2u
#define TR_RHI_REFLEX_MARKER_SUBMIT_END    3u
#define TR_RHI_REFLEX_MARKER_PRESENT_START 4u
#define TR_RHI_REFLEX_MARKER_PRESENT_END   5u

uint32_t tr_rhi_reflex_set_fps_cap(uint64_t handle, uint32_t fps_cap);
uint32_t tr_rhi_reflex_marker(uint64_t handle, uint32_t marker_kind);

// ============================================================================
// Phase 4 Next-Gen Visuals ABI — DLSS RR/FG, RT Water, Reactive Foliage Stamps & Multi-Fluid
// ============================================================================

#define TR_RHI_FG_OFF     0u
#define TR_RHI_FG_AUTO    1u
#define TR_RHI_FG_DLSS_G  2u
#define TR_RHI_FG_FSR3    3u
#define TR_RHI_FG_XESS_FG 4u

#define TR_RHI_FG_PROXY_RAW        0u
#define TR_RHI_FG_PROXY_STREAMLINE 1u
#define TR_RHI_FG_PROXY_FSR3       2u
#define TR_RHI_FG_PROXY_XESS_FG    3u

#define TR_RHI_MAX_FOLIAGE_STAMPS 256u
#define TR_RHI_MAX_SMOKE_DOMAINS  4u

// Foliage stamp kinds in TrRhiFoliageStamp.kind
#define TR_RHI_STAMP_HOVER_WASH  0u // Radial outward push + subtle flatten
#define TR_RHI_STAMP_FOOT_TREAD  1u // Directional bend + persistent trample crush
#define TR_RHI_STAMP_BLAST_SHOCK 2u // Strong radial shockwave + permanent scorch char
#define TR_RHI_STAMP_CRATER_CHAR 3u // Permanent flattened + charred crater perimeter

// Exact 32-byte world-space foliage/surface interaction stamp (`@repr(C, nopad)`).
typedef struct TrRhiFoliageStamp {
    float    world_x;
    float    world_z;
    float    radius;
    uint32_t kind;     // TR_RHI_STAMP_*
    float    dir_x;    // Optional movement / blast direction XZ
    float    dir_z;
    float    strength; // [0..2]
    float    char_amt; // [0..1] permanent scorch/char intensity
} TrRhiFoliageStamp;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiFoliageStamp) == 32u, "TrRhiFoliageStamp ABI size mismatch");

// Exact 32-byte Next-Gen Visuals configuration (`@repr(C, nopad)`).
typedef struct TrRhiNextGenConfig {
    uint32_t ray_reconstruction_mode; // 0 = off, 1 = auto/on (DLSS 3.5+ RR when RT active)
    uint32_t frame_gen_mode;          // TR_RHI_FG_* (0=Off, 1=Auto, 2=DLSS-G, 3=FSR3-FI)
    uint32_t rt_water_enabled;        // 1 = DXR 1.1 Water reflections + Beer-Lambert refraction + caustics
    uint32_t max_smoke_domains;       // 0 = default (4), 1..4 pooled 32^3 Navier-Stokes domains
    uint32_t asset_override_max_scope;// 0 = Stock only (Original), 1 = Remaster, 2 = Workshop
    uint32_t foliage_stamps_enabled;  // 1 = GPU 512x512 RGBA16F reactive foliage stamp map
    uint32_t reserved[2];
} TrRhiNextGenConfig;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiNextGenConfig) == 32u, "TrRhiNextGenConfig ABI size mismatch");

// Exact 64-byte Next-Gen Visuals telemetry (`@repr(C, nopad)`).
typedef struct TrRhiNextGenStats {
    uint32_t dlss_rr_supported;
    uint32_t dlss_rr_active;
    uint32_t frame_gen_supported_mask; // bit0=DLSS-G, bit1=FSR3-FI
    uint32_t frame_gen_active;         // 0=off, 1=DLSS-G, 2=FSR3-FI
    uint32_t frame_gen_multiplier;     // 1 or 2
    uint32_t rt_water_active;
    uint32_t rt_clustered_lights_active;
    uint32_t rt_skinned_hit_shading_active;
    uint32_t foliage_stamps_active;
    uint32_t foliage_stamp_count;
    uint32_t smoke_active_domains;
    uint32_t smoke_froxel_injected;
    uint32_t asset_overrides_registered;
    uint32_t asset_overrides_applied;
    uint32_t asset_override_max_scope;
    uint32_t dlss_rr_bypassed_atrous;
} TrRhiNextGenStats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiNextGenStats) == 64u, "TrRhiNextGenStats ABI size mismatch");

uint32_t tr_rhi_configure_nextgen(uint64_t handle, const TrRhiNextGenConfig *cfg);
uint32_t tr_rhi_nextgen_stats(uint64_t handle, TrRhiNextGenStats *stats_out);
uint32_t tr_rhi_asset_override_count(uint64_t handle);
uint32_t tr_rhi_set_foliage_stamps(
    uint64_t handle,
    float world_min_x,
    float world_min_z,
    float world_span,
    float dt_sec,
    const TrRhiFoliageStamp *stamps,
    uint32_t count,
    uint32_t reset
);

// ============================================================================
// Phase 5 Core Engine ABI — Retained Delta Entities, Visibility Buffer,
// 1M GPU Compute VFX/Particles, Persistent Meshlet Cache & Bindless LRU
// ============================================================================

#define TR_RHI_MAX_GPU_VFX_EMITTERS   1024u
#define TR_RHI_DEFAULT_GPU_PARTICLES  262144u
#define TR_RHI_MAX_GPU_PARTICLES      1048576u

// GPU Compute Particle Emitter kinds in TrRhiGpuVfxEmitter.kind
#define TR_RHI_GPU_VFX_THRUSTER_WAKE  0u // Directional velocity-stretched ion/exhaust sparks
#define TR_RHI_GPU_VFX_IMPACT_SPARKS  1u // Radial burst with screen-space depth+normal collision bounce
#define TR_RHI_GPU_VFX_FLAK_EMBERS    2u // Turbulent glowing embers / flak debris with drag
#define TR_RHI_GPU_VFX_WEATHER_MOTE   3u // Directional rain/snow/ash motes with depth bounce
#define TR_RHI_GPU_VFX_AMBIENT_DUST   4u // View-space/world parallax suspended dust motes
#define TR_RHI_GPU_VFX_RIBBON_TRAIL   5u // Continuous velocity-aligned wake/trail streak

// Exact 112-byte retained dynamic entity upsert (`@repr(C, nopad)`).
typedef struct TrRhiEntityUpsert {
    uint64_t      entity_id;
    uint32_t      mesh_slot;
    uint32_t      flags; // bit0=active
    TrRhiInstance inst;  // 96B
} TrRhiEntityUpsert;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiEntityUpsert) == 112u, "TrRhiEntityUpsert ABI size mismatch");

// Exact 64-byte compact dirty transform delta (`@repr(C, nopad)`).
// model_3x4 packs columns 0..3 xyz: [m0.xyz, m1.xyz, m2.xyz, m3.xyz] (w components are implicit 0,0,0,1).
typedef struct TrRhiEntityDelta {
    uint64_t entity_id;
    uint32_t flags;         // bit0=update_model, bit1=update_emissive_w
    float    emissive_w;    // optional override for color_emissive[3] when bit1 set
    float    model_3x4[12]; // 48B
} TrRhiEntityDelta;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiEntityDelta) == 64u, "TrRhiEntityDelta ABI size mismatch");

// Exact 80-byte GPU Compute VFX Emitter descriptor (`@repr(C, nopad)`).
typedef struct TrRhiGpuVfxEmitter {
    float    pos_rad[4];    // xyz = world pos (Y-up), w = spawn sphere radius
    float    vel_spread[4]; // xyz = base velocity (Y-up), w = random cone/radial spread speed
    float    color_int[4];  // rgb = linear color, w = HDR intensity
    float    size_life[4];  // x = start_size, y = end_size, z = life_sec, w = drag (0..6)
    uint32_t kind;          // TR_RHI_GPU_VFX_*
    uint32_t burst_count;   // particles to spawn this frame (1..256)
    uint32_t flags;         // bit0=depth_collide, bit1=gravity, bit2=velocity_stretch
    uint32_t seed;          // per-emitter RNG seed
} TrRhiGpuVfxEmitter;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiGpuVfxEmitter) == 80u, "TrRhiGpuVfxEmitter ABI size mismatch");

// Exact 32-byte Phase 5 Core Engine configuration (`@repr(C, nopad)`).
typedef struct TrRhiPhase5Config {
    uint32_t vbuffer_enabled;       // 1 = 64-bit Visibility Buffer + deferred compute meshlet shading
    uint32_t gpu_vfx_enabled;       // 1 = GPU compute particle simulation + indirect draw
    uint32_t parallel_encode;       // 1 = async worker CPU prep overlap + cached static TLAS
    uint32_t meshlet_cache_enabled; // 1 = persistent disk binary meshlet cache
    uint32_t gpu_vfx_max_particles; // 0 = default (262144), up to 1048576
    uint32_t vram_budget_mb;        // 0 = default (1536 MB) for bindless LRU eviction
    uint32_t reserved[2];
} TrRhiPhase5Config;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase5Config) == 32u, "TrRhiPhase5Config ABI size mismatch");

// Exact 64-byte Phase 5 Core Engine telemetry (`@repr(C, nopad)`).
typedef struct TrRhiPhase5Stats {
    uint32_t vbuffer_active;
    uint32_t vbuffer_draws;
    uint32_t retained_entities_active;
    uint32_t retained_delta_updates;
    uint32_t parallel_encode_active;
    uint32_t static_tlas_cached;
    uint32_t gpu_vfx_active;
    uint32_t gpu_vfx_emitters;
    uint32_t gpu_vfx_capacity;
    uint32_t meshlet_cache_hits;
    uint32_t meshlet_cache_misses;
    uint32_t meshlet_cache_writes;
    uint32_t bindless_evictions;
    uint32_t vram_bindless_mb;
    uint32_t gpu_vfx_spawned_total;
    uint32_t reserved0;
} TrRhiPhase5Stats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase5Stats) == 64u, "TrRhiPhase5Stats ABI size mismatch");

uint32_t tr_rhi_configure_phase5(uint64_t handle, const TrRhiPhase5Config *cfg);
uint32_t tr_rhi_phase5_stats(uint64_t handle, TrRhiPhase5Stats *stats_out);

uint32_t tr_rhi_entity_upsert_batch(uint64_t handle, const TrRhiEntityUpsert *items, size_t count);
uint32_t tr_rhi_entity_remove_batch(uint64_t handle, const uint64_t *entity_ids, size_t count);
uint32_t tr_rhi_entity_update_transforms(uint64_t handle, const TrRhiEntityDelta *deltas, size_t count);
uint32_t tr_rhi_entity_clear_all(uint64_t handle);

uint32_t tr_rhi_set_gpu_vfx_emitters(
    uint64_t handle,
    const TrRhiGpuVfxEmitter *emitters,
    size_t count,
    float dt_sec,
    uint32_t reset
);

uint32_t tr_rhi_set_meshlet_cache_dir(uint64_t handle, const uint8_t *path_utf8, size_t path_len);
uint32_t tr_rhi_evict_unused_bindless(uint64_t handle, uint64_t target_vram_bytes, uint32_t min_age_frames);

// ============================================================================
// Phase 6 Lighting, Atmosphere, HDR & Path-Traced Photo Mode ABI
// Continuous Meshlet Cluster LOD DAG, ReSTIR DI/GI, 3D Volumetric Clouds &
// Cloud Shadows + Planetary Rings, Live HDR10/scRGB & Unbiased Path Tracing
// ============================================================================

// Tonemapper curves for TrRhiPhase6Config.tonemap_mode
#define TR_RHI_TONEMAP_AGX    0u
#define TR_RHI_TONEMAP_ACES2  1u

// Exact 96-byte Phase 6 configuration (`@repr(C, nopad)`).
typedef struct TrRhiPhase6Config {
    uint32_t cluster_lod_enabled;    // 1 = continuous screen-space error meshlet DAG selection
    uint32_t restir_di_enabled;      // 1 = ReSTIR Direct Illumination (spatiotemporal RIS over clustered lights)
    uint32_t restir_gi_enabled;      // 1 = ReSTIR Global Illumination (1-bounce reservoir resampling)
    uint32_t vol_clouds_enabled;     // 1 = 3D multi-scattering volumetric clouds + planetary rings
    uint32_t pathtrace_enabled;      // 1 = unbiased multi-bounce DXR 1.1 progressive path tracer
    uint32_t pathtrace_max_bounces;  // 1..4 bounces (default 4)
    uint32_t pathtrace_reset;        // 1 = force reset progressive accumulation buffer
    uint32_t restir_spatial_passes;  // 0..2 spatial reuse iterations (default 1)
    float    cluster_lod_error_px;   // Screen-space pixel error threshold (default 1.25 px)
    float    hdr_shadow_lift;        // [-1.0..+1.0] display shadow detail calibration (default 0.0)
    float    cloud_coverage;         // < 0.0 = auto from weather state, else [0.0..1.0]
    float    cloud_base_alt;         // Cloud layer bottom altitude in world units (default 180.0)
    float    cloud_top_alt;          // Cloud layer top altitude in world units (default 340.0)
    float    cloud_density;          // Optical extinction multiplier [0.1..2.5] (default 1.0)
    float    cloud_shadow_strength;  // Cloud shadow map attenuation strength [0.0..1.0] (default 0.68)
    float    ring_intensity;         // < 0.0 = auto from sky state, else [0.0..1.5]
    float    ring_tilt_rad;          // Orbital planetary ring plane inclination (default 0.34)
    float    pathtrace_aperture;     // Thin-lens DoF aperture radius in world units (0.0 = pinhole)
    float    pathtrace_focus_dist;   // Thin-lens focus plane distance in world units (default 60.0)
    float    pathtrace_exposure;     // <= 0.0 = inherit scene exposure, else explicit multiplier
    uint32_t tonemap_mode;           // TR_RHI_TONEMAP_AGX (0) or TR_RHI_TONEMAP_ACES2 (1)
    uint32_t cloud_shadow_enabled;   // 1 = 512x512 live volumetric cloud shadow map
    uint32_t reserved[2];
} TrRhiPhase6Config;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase6Config) == 96u, "TrRhiPhase6Config ABI size mismatch");

// Exact 96-byte Phase 6 telemetry (`@repr(C, nopad)`).
typedef struct TrRhiPhase6Stats {
    uint32_t cluster_lod_active;
    uint32_t cluster_lod_meshes;
    uint32_t cluster_lod_total_clusters;
    uint32_t cluster_lod0_emitted;
    uint32_t cluster_lod_coarse_emitted;
    uint32_t cluster_lod_tris_saved_pct;
    uint32_t restir_di_active;
    uint32_t restir_gi_active;
    uint32_t restir_lights_sampled;
    uint32_t vol_clouds_active;
    uint32_t cloud_shadow_active;
    uint32_t planetary_rings_active;
    uint32_t hdr_display_supported;
    uint32_t hdr_active_mode;
    float    hdr_output_max_nits;
    float    hdr_output_min_nits;
    uint32_t pathtrace_active;
    uint32_t pathtrace_samples;
    uint32_t pathtrace_bounces;
    uint32_t pathtrace_converged;
    uint32_t restir_pass_us;
    uint32_t clouds_pass_us;
    uint32_t pathtrace_pass_us;
    uint32_t reserved0;
} TrRhiPhase6Stats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase6Stats) == 96u, "TrRhiPhase6Stats ABI size mismatch");

uint32_t tr_rhi_configure_phase6(uint64_t handle, const TrRhiPhase6Config *cfg);
uint32_t tr_rhi_phase6_stats(uint64_t handle, TrRhiPhase6Stats *stats_out);
uint32_t tr_rhi_query_display_hdr(uint64_t handle, uint32_t *supported_out, float *max_nits_out, float *min_nits_out);
uint32_t tr_rhi_set_surface_hdr_mode(uint64_t handle, uint32_t hdr_mode, uint32_t force_enable);

// ============================================================================
// Phase 7 Visceral Destruction ABI — Plane-Clipped Mesh Fracture,
// Deferred Battle-Scar Decal Ring (1,024) & 1024^2 GPU Crater Displacement Map
// ============================================================================

#define TR_RHI_MAX_BATTLE_SCARS       1024u
#define TR_RHI_MAX_CRATER_STAMP_BATCH 64u
#define TR_RHI_CRATER_MAP_RES         1024u

// Exact 64-byte projected/object-space battle scar decal (`@repr(C, nopad)`).
typedef struct TrRhiBattleScar {
    float pos_radius[4];            // xyz = world pos (Y-up), w = decal radius
    float normal_temp[4];           // xyz = unit hit normal, w = initial heat [0..2] (0=cold soot, >1=molten)
    float birth_cool_seed_flags[4]; // x=birth_time_sec, y=cool_duration_sec, z=seed, w=flags (bit0=active,bit1=armor,bit2=crater,bit3=ion)
    float color_tint[4];            // rgb = emissive core color, a = opacity [0..1]
} TrRhiBattleScar;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiBattleScar) == 64u, "TrRhiBattleScar ABI size mismatch");

// Exact 32-byte GPU terrain crater / footfall stamp (`@repr(C, nopad)`).
typedef struct TrRhiTerrainCrater {
    float    world_x;    // World X (Y-up)
    float    world_z;    // World Z (Y-up)
    float    radius;     // Excavation bowl radius
    float    depth;      // Excavation bowl depth (positive downward)
    float    lip_height; // Raised outer earthen rim height
    float    scorch;     // [0..1] blast soot/char amount (0 for unscorched footfall depression)
    uint32_t flags;      // bit0=blast_crater, bit1=footfall_print
    uint32_t pad0;
} TrRhiTerrainCrater;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiTerrainCrater) == 32u, "TrRhiTerrainCrater ABI size mismatch");

// Exact 32-byte Phase 7 configuration (`@repr(C, nopad)`).
typedef struct TrRhiPhase7Config {
    uint32_t crater_map_enabled;    // 1 = 1024x1024 RGBA16F GPU terrain crater displacement + VSM invalidation
    uint32_t battle_scars_enabled;  // 1 = deferred blackbody cooling battle-scar decal ring
    uint32_t hull_fracture_enabled; // 1 = plane-clipped split-mesh submeshes with glowing cross-section caps
    float    crater_depth_scale;    // Multiplier for GPU crater vertex displacement (default 1.0)
    float    scar_heat_scale;       // Multiplier for molten battle-scar emissive glow (default 1.0)
    uint32_t reserved[3];
} TrRhiPhase7Config;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase7Config) == 32u, "TrRhiPhase7Config ABI size mismatch");

// Exact 64-byte Phase 7 telemetry (`@repr(C, nopad)`).
typedef struct TrRhiPhase7Stats {
    uint32_t crater_map_active;
    uint32_t craters_stamped_total;
    uint32_t crater_vsm_invalidations;
    uint32_t battle_scars_active;
    uint32_t battle_scars_count;
    uint32_t fracture_splits_total;
    uint32_t fracture_cap_tris_total;
    uint32_t crater_pass_us;
    float    crater_world_min_x;
    float    crater_world_min_z;
    float    crater_world_span;
    uint32_t reserved[5];
} TrRhiPhase7Stats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase7Stats) == 64u, "TrRhiPhase7Stats ABI size mismatch");

uint32_t tr_rhi_configure_phase7(uint64_t handle, const TrRhiPhase7Config *cfg);
uint32_t tr_rhi_phase7_stats(uint64_t handle, TrRhiPhase7Stats *stats_out);

// Configures world-space bounds of the 1024x1024 RGBA16F GPU crater displacement & soot map.
uint32_t tr_rhi_configure_crater_map(
    uint64_t handle,
    float world_min_x,
    float world_min_z,
    float world_span,
    uint32_t reset
);

// Stamps 1..64 blast craters or footfall depressions onto the GPU crater map & invalidates overlapping VSM pages.
uint32_t tr_rhi_stamp_terrain_craters(
    uint64_t handle,
    const TrRhiTerrainCrater *craters,
    uint32_t count
);

// Appends (or resets) entries in the 1,024-slot GPU deferred blackbody battle-scar decal ring.
uint32_t tr_rhi_add_battle_scars(
    uint64_t handle,
    const TrRhiBattleScar *scars,
    uint32_t count,
    uint32_t reset
);

// Clips a resident mesh by a local-space fracture plane into two new mesh slots with glowing cross-section caps.
uint32_t tr_rhi_split_mesh_by_plane(
    uint64_t handle,
    uint32_t src_slot,
    uint32_t dst_pos_slot,
    uint32_t dst_neg_slot,
    const float plane_origin[3],
    const float plane_normal[3],
    float cap_emissive_scale
);

// ============================================================================
// Phase 9: Native 2D Analytic SDF Vector UI Primitive Overlay Pass
// ============================================================================
#define TR_RHI_MAX_UI_PRIMS           16384u
#define TR_RHI_MAX_HOST_UI_PRIMS      4096u

#define TR_RHI_UI_PRIM_ROUNDED_RECT   0u
#define TR_RHI_UI_PRIM_BEVEL_RECT     1u
#define TR_RHI_UI_PRIM_CAPSULE_LINE   2u
#define TR_RHI_UI_PRIM_CIRCLE_RING    3u
#define TR_RHI_UI_PRIM_GRADIENT_RECT  4u
#define TR_RHI_UI_PRIM_SPARKLINE_COL  5u

#define TR_RHI_UI_FLAG_TOP_HIGHLIGHT  (1u << 0)
#define TR_RHI_UI_FLAG_SOFT_GLOW      (1u << 1)
#define TR_RHI_UI_FLAG_GLYPH_STROKE   (1u << 2)

// Exact 48-byte instanced 2D vector primitive (`@repr(C, nopad)`).
typedef struct TrRhiUiPrim {
    float    x0;
    float    y0;
    float    x1;
    float    y1;
    float    radius;
    float    border_px;
    uint32_t fill_rgba;
    uint32_t stroke_rgba;
    uint32_t kind;
    uint32_t flags;
    float    param0;
    float    param1;
} TrRhiUiPrim;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiUiPrim) == 48u, "TrRhiUiPrim ABI size mismatch");

// Exact 32-byte Phase 9 vector overlay config (`@repr(C, nopad)`).
typedef struct TrRhiPhase9Config {
    uint32_t ui_vector_enabled;     // 1 = render Pass 6c analytic vector UI overlay
    float    hdr_paper_white_nits;  // 0 = inherit scene.hdr_params.y; > 0 explicit paper-white nits
    float    aa_softness;           // 1.0 default pixel AA softness
    uint32_t reserved[5];
} TrRhiPhase9Config;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase9Config) == 32u, "TrRhiPhase9Config ABI size mismatch");

// Exact 48-byte Phase 9 telemetry (`@repr(C, nopad)`).
typedef struct TrRhiPhase9Stats {
    uint32_t ui_vector_active;
    uint32_t ui_prims_count;
    uint32_t ui_glyph_prims_count;
    uint32_t ui_draw_calls;
    uint32_t ui_pass_us;
    float    hdr_paper_white_nits;
    uint32_t reserved[6];
} TrRhiPhase9Stats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase9Stats) == 48u, "TrRhiPhase9Stats ABI size mismatch");

uint32_t tr_rhi_set_ui_primitives(uint64_t handle, const TrRhiUiPrim *prims, uint32_t count);
uint32_t tr_rhi_configure_phase9(uint64_t handle, const TrRhiPhase9Config *cfg);
uint32_t tr_rhi_phase9_stats(uint64_t handle, TrRhiPhase9Stats *stats_out);

// ============================================================================
// Phase 11: GPU Hyper-Throughput (Persistent PSO Library, ExecuteIndirect MDI,
//           Static/Dynamic VSM Split, Checkerboard Half-Res RT, Async Compute,
//           Tier-2 Hardware VRS & Dynamic Resolution Scaling)
// ============================================================================

// Exact 32-byte Phase 11 GPU Hyper-Throughput configuration (`@repr(C, nopad)`).
typedef struct TrRhiPhase11Config {
    uint32_t mdi_enabled;           // 1 = Single-call ExecuteIndirect MDI for Meshlets/V-Buffer/VSM (default 1)
    uint32_t vsm_static_split;      // 1 = Static/Dynamic VSM page split & stationary hysteresis (default 1)
    uint32_t rt_checkerboard;       // 1 = 2x1 Checkerboard half-res RT reflections + TLAS distance pruning (default 1)
    uint32_t async_gtao_enabled;    // 1 = Overlap GTAO + Blur on DX12 Async Compute queue (default 1)
    uint32_t vrs_mode;              // 0 = Off, 1 = Tier-2 Adaptive VRS (1x1 center/edges, 2x2 smooth periphery)
    uint32_t drs_target_fps;        // 0 = Off, else target FPS (e.g. 60, 120, 144, 240) for Dynamic Resolution Scaling
    float    drs_min_scale;         // Minimum DRS scale factor (default 0.70, clamped [0.55, 1.0])
    float    rt_tlas_prune_dist;    // Distance threshold for pruning small props from RT TLAS (default 110.0)
} TrRhiPhase11Config;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase11Config) == 32u, "TrRhiPhase11Config ABI size mismatch");

// Exact 80-byte Phase 11 GPU Hyper-Throughput telemetry (`@repr(C, nopad)`).
typedef struct TrRhiPhase11Stats {
    uint32_t pso_cache_active;       // 1 = ID3D12PipelineLibrary1 active
    uint32_t pso_cache_hits;         // PSOs loaded directly from persistent .dxilpso library
    uint32_t pso_cache_misses;       // PSOs freshly compiled and stored into library
    uint32_t pso_cache_kb;           // On-disk serialized .dxilpso library size (KB)
    uint32_t pso_init_us;            // Scene PSO creation wall time (us)
    uint32_t mdi_active;             // 1 = ExecuteIndirect MDI executed this frame
    uint32_t mdi_vbuf_calls;         // Total MDI ExecuteIndirect calls for Visibility Buffer pass (<= 4)
    uint32_t mdi_vbuf_buckets;       // Logical mesh buckets collapsed into those MDI calls
    uint32_t mdi_opaque_calls;       // Total MDI ExecuteIndirect calls for Forward Opaque meshlets
    uint32_t mdi_vsm_calls;          // Total MDI ExecuteIndirect calls for VSM shadow rasterization (<= 3)
    uint32_t vsm_static_split_active;// 1 = Static/Dynamic VSM page split active
    uint32_t vsm_dyn_only_pages;     // Dirty VSM pages that reused cached static depth
    uint32_t vsm_static_pages_saved; // Static instances skipped in VSM build via dynamic-only pages
    uint32_t rt_checkerboard_active; // 1 = Checkerboard half-res RT reflections active
    uint32_t rt_tlas_pruned_count;   // Small distant static instances pruned from RT TLAS
    uint32_t async_gtao_active;      // 1 = GTAO + Blur overlapped on DX12 Async Compute queue
    uint32_t vrs_tier;               // Hardware D3D12 VRS Tier (0, 1, or 2)
    uint32_t vrs_active;             // 1 = Tier-2 VRS Shading Rate Image bound on main scene pass
    float    drs_current_scale;      // Active Dynamic Resolution Scale factor [0.55 .. 1.00]
    uint32_t drs_active;             // 1 = DRS controller active (drs_target_fps > 0)
} TrRhiPhase11Stats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase11Stats) == 80u, "TrRhiPhase11Stats ABI size mismatch");

// Set directory for persistent D3D12 PSO Pipeline Library (.dxilpso). Call BEFORE tr_rhi_create_scene().
uint32_t tr_rhi_set_pso_cache_dir(const char *dir_utf8);
// Flush newly compiled PSOs to the on-disk .dxilpso library atomically.
uint32_t tr_rhi_flush_pso_cache(uint64_t handle);
// Configure Phase 11 GPU Hyper-Throughput features at runtime.
uint32_t tr_rhi_configure_phase11(uint64_t handle, const TrRhiPhase11Config *cfg);
// Query live Phase 11 GPU Hyper-Throughput telemetry.
uint32_t tr_rhi_phase11_stats(uint64_t handle, TrRhiPhase11Stats *stats_out);

// ============================================================================
// Phase 12: GPU Compute Matrix-Palette Skinning (`cs_skin_pose`)
// ============================================================================

// Exact 112-byte 16-byte-aligned skeletal bone definition (`@repr(C, nopad)`).
typedef struct TrRhiSkinRigBone {
    float    rest_pos[3];      // Default local translation
    int32_t  parent_index;     // -1 = root, else parent bone index [0..TR_RHI_MAX_BONES-1]
    float    rest_quat[4];     // Default local rotation quaternion (x, y, z, w)
    float    rest_scale[3];    // Default local scale (x, y, z)
    uint32_t flags;            // bit0 = hidden_by_default
    float    inv_bind_mat[16]; // Column-major 4x4 inverse bind matrix
} TrRhiSkinRigBone;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiSkinRigBone) == 112u, "TrRhiSkinRigBone ABI size mismatch");

// Exact 32-byte packed animation keyframe per (frame, bone) (`@repr(C, nopad)`).
typedef struct TrRhiSkinKeyframe {
    float pos[3];  // Local translation (x, y, z)
    float vis;     // Visibility (>= 0.5 visible, < 0.5 collapsed)
    float quat[4]; // Normalized local quaternion (x, y, z, w)
} TrRhiSkinKeyframe;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiSkinKeyframe) == 32u, "TrRhiSkinKeyframe ABI size mismatch");

// Exact 48-byte per-frame GPU skinning evaluation request (`@repr(C, nopad)`).
typedef struct TrRhiGpuSkinEvalReq {
    uint32_t skin_slot;    // Target palette slot [0..TR_RHI_MAX_SKIN_SLOTS-1]
    uint32_t rig_id;       // Registered skeleton rig ID [0..TR_RHI_MAX_SKIN_RIGS-1]
    uint32_t clip_a;       // Primary animation clip ID (0xFFFFFFFF = rest pose)
    uint32_t frame_a0;     // Primary clip keyframe index 0
    uint32_t frame_a1;     // Primary clip keyframe index 1
    float    alpha_a;      // Primary clip frame interpolation [0..1]
    uint32_t clip_b;       // Secondary cross-fade clip ID (0xFFFFFFFF = none)
    uint32_t frame_b0;     // Secondary clip keyframe index 0
    uint32_t frame_b1;     // Secondary clip keyframe index 1
    float    alpha_b;      // Secondary clip frame interpolation [0..1]
    float    blend_weight; // Cross-fade weight [0..1] (0 = 100% clip_a)
    uint32_t flags;        // bit0 = reset_prev, bit1 = use_bone_map
} TrRhiGpuSkinEvalReq;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiGpuSkinEvalReq) == 48u, "TrRhiGpuSkinEvalReq ABI size mismatch");

// Exact 32-byte Phase 12 runtime configuration (`@repr(C, nopad)`).
typedef struct TrRhiPhase12Config {
    uint32_t gpu_skin_enabled; // 1 = evaluate skeletal poses via `cs_skin_pose` compute shader (default 1)
    uint32_t reserved[7];
} TrRhiPhase12Config;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase12Config) == 32u, "TrRhiPhase12Config ABI size mismatch");

// Exact 64-byte Phase 12 GPU Compute Skinning telemetry (`@repr(C, nopad)`).
typedef struct TrRhiPhase12Stats {
    uint32_t gpu_skin_active;           // 1 = cs_skin_pose evaluated >= 1 slot this frame
    uint32_t gpu_skin_rigs_registered;  // Total unique skeleton rigs resident in VRAM
    uint32_t gpu_skin_clips_registered; // Total unique animation clips resident in VRAM
    uint32_t gpu_skin_slots_evaluated;  // Active slots evaluated by cs_skin_pose this frame
    uint32_t gpu_skin_max_slots;        // Capacity (TR_RHI_MAX_SKIN_SLOTS = 2048)
    uint32_t gpu_skin_pass_us;          // CPU/encode duration of cs_skin_pose pass (us)
    uint64_t gpu_skin_total_evals;      // Cumulative GPU skin slot evaluations
    uint32_t reserved[8];
} TrRhiPhase12Stats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase12Stats) == 64u, "TrRhiPhase12Stats ABI size mismatch");

uint32_t tr_rhi_register_skin_rig(
    uint64_t handle,
    uint32_t rig_id,
    const TrRhiSkinRigBone *bones,
    uint32_t bone_count,
    const uint32_t *bone_map,
    uint32_t bone_map_count
);
uint32_t tr_rhi_register_skin_clip(
    uint64_t handle,
    uint32_t clip_id,
    uint32_t bone_count,
    uint32_t frame_count,
    float fps,
    const TrRhiSkinKeyframe *keyframes,
    size_t keyframe_count
);
uint32_t tr_rhi_set_gpu_skin_evals(
    uint64_t handle,
    const TrRhiGpuSkinEvalReq *reqs,
    uint32_t count
);
uint32_t tr_rhi_clear_gpu_skin_assets(uint64_t handle);
uint32_t tr_rhi_configure_phase12(uint64_t handle, const TrRhiPhase12Config *cfg);
uint32_t tr_rhi_phase12_stats(uint64_t handle, TrRhiPhase12Stats *stats_out);

// ============================================================================
// Phase 14: Free-Running Async Presentation, GPU Pose Interpolation,
//           GPU TLAS Build/Refit & GPU Bolt Point Lights
// ============================================================================

#define TR_RHI_MAX_POSE_INSTANCES  65536u
#define TR_RHI_MAX_GPU_BOLT_LIGHTS 512u

// Exact 64-byte compact TRS pose snapshot per dynamic instance (`@repr(C, nopad)`).
typedef struct TrRhiPoseSample {
    float    pos[3];        // 12B world position (Y-up)
    uint32_t mesh_slot;     // 4B  resident mesh slot
    float    quat[4];       // 16B unit rotation quaternion (x, y, z, w)
    float    scale[3];      // 12B world scale (sx, sy, sz)
    uint32_t flags_skin;    // 4B  packed mat_meta.w (skin_slot << 10 | tex_flags)
    uint32_t color_rgba8;   // 4B  packed RGBA8 tint (r|g<<8|b<<16|a<<24)
    float    emissive;      // 4B  emissive scalar
    float    metallic;      // 4B  metallic override
    float    roughness;     // 4B  roughness override
} TrRhiPoseSample;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPoseSample) == 64u, "TrRhiPoseSample ABI size mismatch");

// Optional per-free-frame camera override (e.g. direct high-Hz raw input camera delta).
typedef struct TrRhiCameraOverride {
    uint32_t active;             // 1 = override cached camera view_proj/inv_view_proj/cam_pos/frustum
    uint32_t pad[3];
    float    view_proj[16];      // Unjittered column-major view-projection matrix
    float    inv_view_proj[16];  // Column-major inverse view-projection matrix
    float    cam_pos[4];         // xyz = camera world pos, w = sun tint pack (0 = keep cached)
    float    frustum_planes[24]; // 6 frustum planes (nx, ny, nz, d)
} TrRhiCameraOverride;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiCameraOverride) == 256u, "TrRhiCameraOverride ABI size mismatch");

// Exact 32-byte Phase 14 runtime configuration (`@repr(C, nopad)`).
typedef struct TrRhiPhase14Config {
    uint32_t free_run_enabled;        // 1 = allow AsyncRenderThread free-running presentation (default 1)
    uint32_t gpu_interp_enabled;      // 1 = enable GPU TRS pose interpolation (`cs_interp_instances`, default 1)
    uint32_t gpu_tlas_enabled;        // 1 = enable GPU TLAS descriptor build + PerformUpdate refit (default 1)
    uint32_t gpu_bolt_lights_enabled; // 1 = emit clustered point lights from GPU VFX buffer (default 1)
    uint32_t direct_bridge_enabled;   // 1 = Direct Flat Transform Bridge enabled (default 1)
    uint32_t max_bolt_lights;         // Cap on GPU-emitted bolt point lights (default 512)
    uint32_t tlas_refit_interval;     // Full TLAS rebuild cadence in frames (default 32)
    uint32_t reserved;
} TrRhiPhase14Config;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase14Config) == 32u, "TrRhiPhase14Config ABI size mismatch");

// Exact 64-byte Phase 14 telemetry report (`@repr(C, nopad)`).
typedef struct TrRhiPhase14Stats {
    uint32_t free_run_active;
    uint32_t free_run_frames;
    uint32_t gpu_interp_active;
    uint32_t gpu_interp_instances;
    float    gpu_interp_alpha;
    uint32_t gpu_tlas_active;
    uint32_t gpu_tlas_refits;
    uint32_t gpu_tlas_rebuilds;
    uint32_t gpu_bolt_lights_active;
    uint32_t gpu_bolt_lights_emitted;
    uint32_t meta_cache_hits;
    uint32_t gpu_indirect_resets;
    uint32_t cpu_encode_us;
    uint32_t direct_bridge_active;
    uint32_t direct_bridge_instances;
    uint32_t reserved;
} TrRhiPhase14Stats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase14Stats) == 64u, "TrRhiPhase14Stats ABI size mismatch");

uint32_t tr_rhi_configure_phase14(uint64_t handle, const TrRhiPhase14Config *cfg);
uint32_t tr_rhi_phase14_stats(uint64_t handle, TrRhiPhase14Stats *stats_out);
uint32_t tr_rhi_set_sim_pose_snapshots(
    uint64_t handle,
    const TrRhiPoseSample *prev_poses,
    const TrRhiPoseSample *curr_poses,
    size_t count,
    const uint32_t *mesh_offsets,
    const uint32_t *mesh_counts,
    size_t bucket_count,
    float sim_dt_sec
);
uint32_t tr_rhi_clear_sim_pose_snapshots(uint64_t handle);
uint32_t tr_rhi_render_free_frame(
    uint64_t handle,
    float alpha,
    float time_sec,
    const TrRhiCameraOverride *cam_override,
    TrRhiFrameStats *stats_out
);

// ============================================================================
// Phase 15: 65,536-Instance Mega-Scale, Host-Owned Analytic Vector Overlay &
//           Zero-Copy Direct-Feed Telemetry
// ============================================================================

// Exact 64-byte Phase 15 capacity & host overlay telemetry (`@repr(C, nopad)`).
typedef struct TrRhiPhase15Stats {
    uint32_t instance_cap;          // Active scene instance buffer capacity (up to TR_RHI_MAX_INSTANCES = 65536)
    uint32_t max_pose_instances;    // GPU pose snapshot capacity (TR_RHI_MAX_POSE_INSTANCES = 65536)
    uint32_t max_vfx;               // GPU VFX capacity (TR_RHI_MAX_VFX = 16384)
    uint32_t max_ui_prims;          // Scene vector UI primitive capacity (TR_RHI_MAX_UI_PRIMS = 16384)
    uint32_t max_host_ui_prims;     // Independent host overlay primitive capacity (TR_RHI_MAX_HOST_UI_PRIMS = 4096)
    uint32_t host_ui_active;        // 1 = host vector overlay rendered this frame
    uint32_t host_ui_prims_count;   // Active host vector primitives submitted
    uint32_t host_ui_draw_calls;    // Draw calls spent on host vector overlay (0 or 1)
    uint32_t direct_feed_frames;    // Cumulative host-driven direct-feed simulation frames
    uint32_t direct_feed_poses;     // Most recent direct-feed pose snapshot count
    uint32_t direct_feed_vfx;       // Most recent direct-feed VFX record count
    uint32_t mega_scale_tlas_active;// 1 = mega-scale (>12k instances) TLAS distance-pruning profile active
    uint32_t reserved[4];
} TrRhiPhase15Stats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase15Stats) == 64u, "TrRhiPhase15Stats ABI size mismatch");

// Upload independent host-owned 2D analytic SDF vector primitives rendered after scene UI primitives.
// Always composited at full swapchain rate (including free-running presentation frames).
uint32_t tr_rhi_set_host_ui_primitives(uint64_t handle, const TrRhiUiPrim *prims, uint32_t count);
// Record a host-driven direct-feed simulation upload for telemetry.
uint32_t tr_rhi_mark_direct_feed_frame(uint64_t handle, uint32_t pose_count, uint32_t vfx_count);
// Query live Phase 15 capacity, host overlay, and direct-feed telemetry.
uint32_t tr_rhi_phase15_stats(uint64_t handle, TrRhiPhase15Stats *stats_out);

// ============================================================================
// Phase 16: Anti-Hitch DX12 Core (64 MiB Placed Texture Heap Pool, <=1ms
//           Deferred Release Graveyard, rdtsc Exclusive Hitch Profiler) &
//           Persistent GPU Entity State SSBO (Zero-CPU HUD, Ground AO Plates
//           & Strategic-Zoom Analytic SDF Icon Cutoff)
// ============================================================================

#define TR_RHI_MAX_ENTITY_HUD               16384u

#define TR_RHI_ENTITY_HUD_ACTIVE            (1u << 0)
#define TR_RHI_ENTITY_HUD_SELECTED          (1u << 1)
#define TR_RHI_ENTITY_HUD_SHOW_BARS         (1u << 2)
#define TR_RHI_ENTITY_HUD_SHOW_RING         (1u << 3)
#define TR_RHI_ENTITY_HUD_SHOW_GROUND_AO    (1u << 4)
#define TR_RHI_ENTITY_HUD_ALLOW_ICON_CUTOFF (1u << 5)
#define TR_RHI_ENTITY_HUD_DAMAGED           (1u << 6)

#define TR_RHI_ENTITY_ICON_CHEVRON          0u
#define TR_RHI_ENTITY_ICON_DIAMOND          1u
#define TR_RHI_ENTITY_ICON_SQUARE           2u
#define TR_RHI_ENTITY_ICON_TRIANGLE         3u
#define TR_RHI_ENTITY_ICON_HEX              4u

// Exact 64-byte persistent GPU entity overlay state (`@repr(C, nopad)`).
// Synced via dirty-span ring updates (0 B/frame when idle) and projected on GPU.
typedef struct TrRhiEntityHudState {
    float    pos[3];         // World position (Y-up)
    float    radius;         // Bounding sphere radius
    float    vel[3];         // World velocity for smooth free-frame extrapolation
    float    bar_height_off; // Vertical offset above `pos.y` for overhead bar anchor
    float    hp_frac;        // [0..1] hull / health fraction
    float    shield_frac;    // <0 = no shield bar, [0..1] shield fraction
    uint32_t color_rgba;     // Packed RGBA8 tint (r | g<<8 | b<<16 | a<<24)
    uint32_t flags;          // TR_RHI_ENTITY_HUD_* | (rank_pips << 8) | (icon_shape << 12)
    float    ao_alpha;       // Contact ground AO plate opacity [0..1]
    float    icon_scale;     // Strategic-zoom icon scale multiplier (default 1.0)
    float    sim_time_base;  // Simulation timestamp (sec) when `pos` was sampled
    uint32_t entity_id;      // Stable caller-assigned entity ID (>0)
} TrRhiEntityHudState;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiEntityHudState) == 64u, "TrRhiEntityHudState ABI size mismatch");

// Exact 48-byte Phase 16 runtime configuration (`@repr(C, nopad)`).
typedef struct TrRhiPhase16Config {
    uint32_t placed_tex_pool_enabled;    // 1 = 64 MiB ID3D12Heap placed texture pool (default 1)
    uint32_t deferred_release_budget_us; // CPU budget/frame for graveyard frees (default 1000 us)
    uint32_t hitch_profiler_enabled;     // 1 = rdtsc exclusive hitch-bucket profiler (default 1)
    uint32_t hitch_log_stderr;           // 1 = log frames exceeding hitch_threshold_ms to stderr (default 0)
    float    hitch_threshold_ms;         // Threshold for hitch stderr logging (default 16.0 ms)
    uint32_t entity_hud_enabled;         // 1 = GPU-projected entity HUD SSBO pass (default 1)
    uint32_t ground_ao_enabled;          // 1 = GPU world-space contact ground AO plates (default 1)
    float    ground_ao_strength;         // Global ground AO opacity multiplier [0..1] (default 0.85)
    float    icon_cutoff_px;             // >0: strategic-zoom icon cutoff diameter in px (default 0 = off)
    float    icon_cutoff_max_radius;     // Max entity bound_radius eligible for 3D icon cull (default 18.0)
    uint32_t reserved[2];
} TrRhiPhase16Config;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase16Config) == 48u, "TrRhiPhase16Config ABI size mismatch");

// Exact 128-byte Phase 16 live telemetry (`@repr(C, nopad)`).
typedef struct TrRhiPhase16Stats {
    uint32_t placed_tex_pool_active;
    uint32_t placed_tex_heaps;
    uint32_t placed_tex_live_allocs;
    uint32_t placed_tex_total_allocs;
    uint32_t placed_tex_total_frees;
    uint32_t placed_tex_fallbacks;
    uint32_t placed_tex_used_mb;
    uint32_t placed_tex_cap_mb;
    uint32_t deferred_pending;
    uint32_t deferred_total_queued;
    uint32_t deferred_total_freed;
    uint32_t deferred_budget_deferrals;
    uint32_t wait_for_idle_avoided;
    uint32_t hitch_profiler_active;
    uint32_t hitch_frames_over_16ms;
    uint32_t hitch_frames_over_25ms;
    uint32_t hitch_worst_frame_us;
    uint32_t hitch_worst_bucket;
    uint32_t hitch_last_frame_us;
    uint32_t hitch_last_submit_us;
    uint32_t hitch_last_present_us;
    uint32_t hitch_last_deferred_free_us;
    uint32_t entity_hud_active;
    uint32_t entity_hud_active_count;
    uint32_t entity_hud_high_water;
    uint32_t entity_hud_dirty_spans;
    uint32_t entity_hud_dirty_elems;
    uint32_t entity_hud_draw_calls;
    uint32_t ground_ao_draw_calls;
    uint32_t icon_cutoff_active;
    float    icon_cutoff_px;
    uint32_t reserved0;
} TrRhiPhase16Stats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase16Stats) == 128u, "TrRhiPhase16Stats ABI size mismatch");

uint32_t tr_rhi_configure_phase16(uint64_t handle, const TrRhiPhase16Config *cfg);
uint32_t tr_rhi_phase16_stats(uint64_t handle, TrRhiPhase16Stats *stats_out);
uint32_t tr_rhi_upsert_entity_hud_batch(uint64_t handle, const TrRhiEntityHudState *items, uint32_t count);
uint32_t tr_rhi_remove_entity_hud_batch(uint64_t handle, const uint32_t *entity_ids, uint32_t count);
uint32_t tr_rhi_clear_entity_hud(uint64_t handle);
uint32_t tr_rhi_set_entity_hud_safe_rects(
    uint64_t handle,
    float top_left_x,
    float top_left_y,
    float bot_right_x,
    float bot_right_y,
    float cur_time_sec
);

// ============================================================================
// Phase 17: Real Native Frame Generation (DLSS-G / MFG, FSR 3.1/4 FI, XeSS-FG / XeLL)
//           & HUD-Less / UI Surface Split + OptiScaler / MFG-Unlocker Interop
// ============================================================================

// Exact 32-byte Phase 17 Frame Generation configuration (`@repr(C, nopad)`).
typedef struct TrRhiPhase17Config {
    uint32_t fg_mode;             // TR_RHI_FG_* (0=Off, 1=Auto, 2=DLSS-G, 3=FSR3, 4=XeSS-FG)
    uint32_t fg_multiplier;       // 0 = auto (2x), or 2..4 (clamped to hardware/backend max)
    uint32_t hudless_ui_split;    // 1 = separate HUD-less color + transparent UI overlay (zero HUD ghosting)
    uint32_t allow_async_fg;      // 1 = enable async compute frame interpolation where supported
    uint32_t auto_hwnd_swapchain; // 1 = host auto-switches to TR_RHI_SURFACE_HWND while FG is enabled
    uint32_t allow_tearing;       // 1 = allow DXGI_PRESENT_ALLOW_TEARING on HWND when vsync=0
    uint32_t reserved[2];
} TrRhiPhase17Config;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase17Config) == 32u, "TrRhiPhase17Config ABI size mismatch");

// Exact 112-byte Phase 17 Frame Generation telemetry (`@repr(C, nopad)`).
typedef struct TrRhiPhase17Stats {
    uint32_t fg_supported_mask;        // bit0=DLSS-G, bit1=FSR3-FI, bit2=XeSS-FG
    uint32_t fg_active_backend;        // 0=off, 1=DLSS-G, 2=FSR3-FI, 3=XeSS-FG
    uint32_t fg_requested_mode;        // TR_RHI_FG_*
    uint32_t fg_multiplier;            // Active total frame multiplier (1..4)
    uint32_t fg_max_multiplier;        // Max supported multiplier for active backend (1..6)
    uint32_t surface_mode;             // TR_RHI_SURFACE_* (0=none, 1=HWND, 2=DComp)
    uint32_t swapchain_proxy_kind;     // TR_RHI_FG_PROXY_* (0=raw, 1=SL, 2=FSR3, 3=XeSS-FG)
    uint32_t hudless_ui_split_active;  // 1 when HUD-less color + UI texture split ran on latest frame
    uint32_t xell_active;              // 1 when Intel XeLL low-latency sleep/markers are active
    uint32_t reflex_active;            // 1 when NVIDIA Reflex/PCL low-latency markers are active
    uint32_t optiscaler_detected;      // 1 when external OptiScaler/dxgi interop proxy is detected
    uint32_t mfg_unlocker_detected;    // 1 when MFG-Unlocker / >2x DLSS-G override is detected
    uint32_t fg_last_status;           // 0 = ok, otherwise last vendor FG status code
    uint32_t fg_ui_pixels_drawn;       // Non-zero when Pass 6b/6c2/6c wrote into isolated fg_ui_tex
    uint64_t fg_real_frames;           // Real rendered frames presented through HWND/FG swapchain
    uint64_t fg_generated_frames;      // Total interpolated frames generated by FG backend
    uint64_t fg_total_presented_frames;// Total frames presented (real + generated)
    uint64_t reserved[4];
} TrRhiPhase17Stats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase17Stats) == 112u, "TrRhiPhase17Stats ABI size mismatch");

uint32_t tr_rhi_configure_phase17(uint64_t handle, const TrRhiPhase17Config *cfg);
uint32_t tr_rhi_phase17_stats(uint64_t handle, TrRhiPhase17Stats *stats_out);
uint32_t tr_rhi_set_surface_mode(uint64_t handle, uint32_t surface_mode, uint32_t vsync);
uint32_t tr_rhi_copy_fg_surface_rgba8(
    uint64_t handle,
    uint32_t which_surface, // 0 = HUD-less color, 1 = isolated UI overlay
    uint8_t *rgba_out,
    size_t rgba_len
);

// ============================================================================
// Phase 20: GPU Compute Mipmap + BC7 Auto-Transcoder & Async Readback for
//           DirectStorage GDeflate Disk Caching (4x VRAM reduction on RGBA8)
// ============================================================================

// Exact 32-byte Phase 20 GPU Compute BC7 configuration (`@repr(C, nopad)`).
typedef struct TrRhiPhase20Config {
    uint32_t auto_bc7_enabled;       // 1 = GPU-compute encode eligible RGBA8 uploads to BC7 (default 1)
    uint32_t auto_bc7_min_dim;       // Minimum width & height to auto-BC7 (default 128, must be multiple of 4)
    uint32_t bc7_try_mode5;          // 1 = evaluate BC7 Mode 5 channel rotations alongside Mode 6 (default 1)
    uint32_t bc7_gdeflate_readback;  // 1 = async fence-polled readback for DirectStorage GDeflate cache (default 1)
    uint32_t reserved[4];
} TrRhiPhase20Config;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase20Config) == 32u, "TrRhiPhase20Config ABI size mismatch");

// Exact 80-byte Phase 20 GPU Compute BC7 telemetry (`@repr(C, nopad)`).
typedef struct TrRhiPhase20Stats {
    uint32_t bc7_encoder_ready;
    uint32_t auto_bc7_enabled;
    uint32_t bc7_gpu_encoded_count;
    uint32_t bc7_gdeflate_warm_hits;
    uint32_t bc7_readbacks_completed;
    uint32_t bc7_readbacks_pending;
    uint64_t bc7_gpu_encode_us_total;
    uint64_t bc7_vram_saved_bytes;
    uint64_t bc7_total_vram_bytes;
    uint64_t rgba_fallback_count;
    uint64_t reserved[3];
} TrRhiPhase20Stats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase20Stats) == 80u, "TrRhiPhase20Stats ABI size mismatch");

// Exact 32-byte async BC7 readback metadata (`@repr(C, nopad)`).
typedef struct TrRhiBc7ReadbackMeta {
    uint64_t tex_hash;
    uint32_t format_id;
    uint32_t width;
    uint32_t height;
    uint32_t mip_count;
    uint32_t byte_size;
    uint32_t reserved0;
} TrRhiBc7ReadbackMeta;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiBc7ReadbackMeta) == 32u, "TrRhiBc7ReadbackMeta ABI size mismatch");

uint32_t tr_rhi_configure_phase20(uint64_t handle, const TrRhiPhase20Config *cfg);
uint32_t tr_rhi_phase20_stats(uint64_t handle, TrRhiPhase20Stats *stats_out);
uint32_t tr_rhi_upload_rgba_as_bc7_bindless(
    uint64_t handle,
    uint32_t width,
    uint32_t height,
    uint32_t is_srgb,
    uint32_t gen_mips,
    uint64_t tex_hash,
    const uint8_t *rgba,
    size_t rgba_len
);
uint32_t tr_rhi_poll_bc7_readback(
    uint64_t handle,
    TrRhiBc7ReadbackMeta *meta_out,
    uint8_t *dst_out,
    size_t dst_cap
);
void tr_rhi_note_bc7_gdeflate_hit(uint64_t handle, uint32_t width, uint32_t height, uint32_t mip_count);

// ============================================================================
// Phase 21: GPU Compute Two-Bone Skeletal IK (`cs_skin_pose`), GPU Compute SDF
//           Surface Nets Organic Mesh Generator & Triplanar Organic Relief
// ============================================================================

#define TR_RHI_MAX_SKIN_IK_CHAINS       2048u
#define TR_RHI_SKIN_IK_FLAG_ACTIVE      (1u << 0)
#define TR_RHI_SKIN_IK_FLAG_CRATER_TEX  (1u << 1)
#define TR_RHI_SKIN_IK_FLAG_ANKLE_SLOPE (1u << 2)
#define TR_RHI_SKIN_IK_FLAG_Y_UP        (1u << 3)

// Exact 80-byte per-leg GPU analytic 2-bone IK chain (`@repr(C, nopad)`).
typedef struct TrRhiSkinIkChain {
    uint32_t skin_slot;          // Target skeleton slot [0..TR_RHI_MAX_SKIN_SLOTS-1]
    uint32_t pelvis_bone;        // Pelvis/root bone index (0xFFFFFFFF = none)
    uint32_t hip_bone;           // Upper leg bone index
    uint32_t knee_bone;          // Lower leg / shin bone index
    uint32_t ankle_bone;         // Foot / ankle bone index
    uint32_t flags;              // TR_RHI_SKIN_IK_FLAG_*
    float    weight;             // Blend weight [0..1]
    float    pelvis_drop;        // Vertical pelvis offset along model up axis (<= 0 drops)
    float    target_model[3];    // Desired foot target position in model local space
    float    max_reach_frac;     // Max leg extension ratio (default 0.996)
    float    pole_model[3];      // Knee bend pole hint in model local space
    float    ankle_slope_pitch;  // Foot pad pitch alignment (radians)
    float    foot_world_xz[2];   // Foot world XZ (Y-up) for live GPU crater displacement lookup
    float    ankle_slope_roll;   // Foot pad roll alignment (radians)
    float    crater_scale;       // Multiplier for GPU crater map vertical displacement (0 = off)
} TrRhiSkinIkChain;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiSkinIkChain) == 80u, "TrRhiSkinIkChain ABI size mismatch");

// GPU Compute SDF + Surface Nets organic geometry primitives & operators
#define TR_RHI_SDF_MAX_PRIMS            256u
#define TR_RHI_SDF_MAX_BONES            64u

#define TR_RHI_SDF_PRIM_SPHERE          0u
#define TR_RHI_SDF_PRIM_CAPSULE         1u
#define TR_RHI_SDF_PRIM_ELLIPSOID       2u
#define TR_RHI_SDF_PRIM_ROUND_BOX       3u
#define TR_RHI_SDF_PRIM_TORUS           4u

#define TR_RHI_SDF_OP_UNION             0u
#define TR_RHI_SDF_OP_SMOOTH_UNION      1u
#define TR_RHI_SDF_OP_SUBTRACT          2u
#define TR_RHI_SDF_OP_SMOOTH_SUBTRACT   3u
#define TR_RHI_SDF_OP_INTERSECT         4u

#define TR_RHI_SDF_FLAG_SKINNED         (1u << 0)
#define TR_RHI_SDF_FLAG_TRIPLANAR       (1u << 1)
#define TR_RHI_SDF_FLAG_UPLOAD_MESH     (1u << 2)

// Exact 64-byte analytic SDF primitive descriptor (`@repr(C, nopad)`).
typedef struct TrRhiSdfPrim {
    uint32_t kind;        // TR_RHI_SDF_PRIM_*
    uint32_t op;          // TR_RHI_SDF_OP_*
    uint32_t bone_index;  // Hint bone index for organic weighting
    float    smooth_k;    // Polynomial smooth-min / smooth-max blend radius
    float    p0[4];       // Center (or capsule endpoint A) + w=radius / major radius
    float    p1[4];       // Capsule endpoint B / ellipsoid radii / box half-extents + w=corner/minor radius
    float    color[4];    // Linear RGB tint + w=roughness hint
} TrRhiSdfPrim;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiSdfPrim) == 64u, "TrRhiSdfPrim ABI size mismatch");

// Exact 48-byte bone capsule descriptor for automatic 4-bone GPU skin weight baking (`@repr(C, nopad)`).
typedef struct TrRhiSdfBoneCapsule {
    float    a[3];        // Capsule segment start (model space)
    uint32_t bone_index;  // Target skeleton bone index [0..127]
    float    b[3];        // Capsule segment end (model space)
    float    radius;      // Influence falloff radius
    float    falloff;     // Sharpness exponent (default 2.0)
    uint32_t reserved[3];
} TrRhiSdfBoneCapsule;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiSdfBoneCapsule) == 48u, "TrRhiSdfBoneCapsule ABI size mismatch");

// Exact 64-byte GPU SDF + Surface Nets generation request (`@repr(C, nopad)`).
typedef struct TrRhiSdfGenRequest {
    uint32_t dst_mesh_slot;  // Target mesh slot [1..TR_RHI_MAX_MESHES-1] when UPLOAD_MESH is set
    uint32_t skin_slot;      // Target skin palette slot when SKINNED is set
    uint32_t grid_dim;       // Voxel grid resolution along each axis (32, 48, 64, 96, or 128)
    uint32_t prim_count;     // Number of TrRhiSdfPrim entries (1..TR_RHI_SDF_MAX_PRIMS)
    uint32_t bone_count;     // Number of TrRhiSdfBoneCapsule entries (0..TR_RHI_SDF_MAX_BONES)
    uint32_t flags;          // TR_RHI_SDF_FLAG_*
    float    bounds_min[3];  // Domain min XYZ in model space
    float    noise_amp;      // 3D organic FBM surface displacement amplitude (0 = smooth)
    float    bounds_max[3];  // Domain max XYZ in model space
    float    noise_freq;     // 3D organic FBM frequency
    uint32_t seed;           // Deterministic noise seed
    float    metallic;       // Material metallic default when uploading
} TrRhiSdfGenRequest;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiSdfGenRequest) == 64u, "TrRhiSdfGenRequest ABI size mismatch");

// Exact 48-byte GPU SDF + Surface Nets generation result (`@repr(C, nopad)`).
typedef struct TrRhiSdfGenResult {
    uint32_t vertex_count;
    uint32_t index_count;
    uint32_t triangle_count;
    uint32_t grid_dim;
    uint32_t gpu_us;
    uint32_t total_us;
    uint32_t skinned;
    uint32_t watertight_ok;
    float    bound_radius;
    uint32_t status;
    uint32_t reserved[2];
} TrRhiSdfGenResult;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiSdfGenResult) == 48u, "TrRhiSdfGenResult ABI size mismatch");

// Exact 32-byte Phase 21 configuration (`@repr(C, nopad)`).
typedef struct TrRhiPhase21Config {
    uint32_t gpu_ik_enabled;            // 1 = apply analytic 2-bone IK inside cs_skin_pose (default 1)
    uint32_t gpu_ik_crater_sample;      // 1 = sample live GPU crater displacement map in cs_skin_pose (default 1)
    uint32_t sdf_enabled;               // 1 = enable GPU Compute SDF + Surface Nets generator (default 1)
    uint32_t triplanar_organic_enabled; // 1 = enable triplanar organic micro-relief flag in PBR shading (default 1)
    uint32_t reserved[4];
} TrRhiPhase21Config;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase21Config) == 32u, "TrRhiPhase21Config ABI size mismatch");

// Exact 80-byte Phase 21 telemetry (`@repr(C, nopad)`).
typedef struct TrRhiPhase21Stats {
    uint32_t gpu_ik_active;
    uint32_t gpu_ik_chains_submitted;
    uint32_t gpu_ik_slots_solved;
    uint32_t gpu_ik_pass_us;
    uint32_t sdf_ready;
    uint32_t sdf_meshes_generated;
    uint32_t sdf_last_verts;
    uint32_t sdf_last_tris;
    uint32_t sdf_last_gpu_us;
    uint32_t sdf_last_grid_dim;
    uint64_t sdf_total_gpu_us;
    uint32_t triplanar_meshes_active;
    uint32_t reserved[7];
} TrRhiPhase21Stats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase21Stats) == 80u, "TrRhiPhase21Stats ABI size mismatch");

uint32_t tr_rhi_configure_phase21(uint64_t handle, const TrRhiPhase21Config *cfg);
uint32_t tr_rhi_phase21_stats(uint64_t handle, TrRhiPhase21Stats *stats_out);
uint32_t tr_rhi_set_gpu_skin_ik_chains(
    uint64_t handle,
    const TrRhiSkinIkChain *chains,
    uint32_t count
);
uint32_t tr_rhi_generate_sdf_mesh(
    uint64_t handle,
    const TrRhiSdfGenRequest *req,
    const TrRhiSdfPrim *prims,
    const TrRhiSdfBoneCapsule *bones,
    TrRhiSdfGenResult *result_out
);

// ============================================================================
// Phase 23 — GPU Virtual Terrain Clipmap, True Refractive Water & GPU Compute Flora
// (Strictly game-agnostic engine primitives; dual-compiled DXIL + Vulkan 1.3 SPIR-V)
// ============================================================================

#define TR_RHI_GPU_FLORA_MAX_LAYERS    8u
#define TR_RHI_GPU_FLORA_LAYER_CAP     4096u
#define TR_RHI_GPU_FLORA_MAX_INSTANCES 32768u

#define TR_RHI_FLORA_FLAG_ACTIVE       (1u << 0)
#define TR_RHI_FLORA_FLAG_IS_PLANT     (1u << 1)
#define TR_RHI_FLORA_FLAG_ALIGN_SLOPE  (1u << 2)
#define TR_RHI_FLORA_FLAG_ZUP_MESH     (1u << 3)

// Exact 32-byte Phase 23 feature configuration (`@repr(C, nopad)`).
typedef struct TrRhiPhase23Config {
    uint32_t vt_enabled;            // 1 = enable 2-level GPU Virtual Terrain Clipmap cache (default 1)
    uint32_t water_refract_enabled; // 1 = enable true depth-refraction water & lava shoreline glow (default 1)
    uint32_t gpu_flora_enabled;     // 1 = enable GPU Compute procedural flora/clutter scatter (default 1)
    uint32_t skirt_blend_enabled;   // 1 = enable clipmap ground-skirt contact blending on structures/rocks (default 1)
    uint32_t reserved[4];
} TrRhiPhase23Config;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase23Config) == 32u, "TrRhiPhase23Config ABI size mismatch");

// Exact 64-byte Phase 23 telemetry (`@repr(C, nopad)`).
typedef struct TrRhiPhase23Stats {
    uint32_t vt_active;
    uint32_t vt_bakes_total;
    uint32_t vt_last_bake_us;
    uint32_t water_refract_active;
    uint32_t gpu_flora_active;
    uint32_t gpu_flora_layers;
    uint32_t gpu_flora_pass_us;
    uint32_t gpu_flora_instances;
    uint32_t reserved[8];
} TrRhiPhase23Stats;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiPhase23Stats) == 64u, "TrRhiPhase23Stats ABI size mismatch");

// Exact 80-byte GPU Compute procedural surface-scatter layer descriptor (`@repr(C, nopad)`).
typedef struct TrRhiGpuFloraLayer {
    uint32_t mesh_slot;     // Uploaded PBR mesh slot [1..TR_RHI_MAX_MESHES-1]
    uint32_t mask_channel;  // 0=R, 1=G, 2=B, 3=always-allow
    uint32_t seed;          // Deterministic scatter seed
    uint32_t flags;         // TR_RHI_FLORA_FLAG_*
    float    spacing;       // World-space grid cell spacing
    float    density;       // Acceptance probability [0..1]
    float    min_grade;     // Min surface slope sin(theta) [0..1]
    float    max_grade;     // Max surface slope sin(theta) [0..1]
    float    scale_min;     // Min instance scale
    float    scale_max;     // Max instance scale
    float    width_gain;    // Horizontal XZ scale multiplier
    float    max_dist;      // Max scatter radius from camera focus
    float    base_rgb[3];   // Linear base species albedo tint
    float    tint_mix;      // Blend weight toward local ground albedo [0..1]
    float    water_level;   // Reject placements below water_level + water_margin
    float    water_margin;  // Vertical margin above water_level
    float    min_dist;      // Optional inner cutout radius (0 = none)
    float    mask_threshold;// Minimum suitability mask value [0..1]
} TrRhiGpuFloraLayer;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiGpuFloraLayer) == 80u, "TrRhiGpuFloraLayer ABI size mismatch");

// Exact 48-byte GPU Compute procedural surface-scatter configuration header (`@repr(C, nopad)`).
typedef struct TrRhiGpuFloraConfig {
    uint32_t enabled;              // 0 = off / instant rollback, 1 = active
    uint32_t layer_count;          // [0..TR_RHI_GPU_FLORA_MAX_LAYERS]
    uint32_t mask_w;               // Suitability mask width (0 = no mask)
    uint32_t mask_h;               // Suitability mask height
    float    world_min_x;          // Suitability mask world min X
    float    world_min_z;          // Suitability mask world min Z (Y-up)
    float    world_span;           // Suitability mask world span
    float    global_density_scale; // Quality-tier multiplier [0.25..1.5]
    float    water_level;          // Global water level Y (-1e9 = no water)
    float    reserved[3];
} TrRhiGpuFloraConfig;
TR_RHI_STATIC_ASSERT(sizeof(TrRhiGpuFloraConfig) == 48u, "TrRhiGpuFloraConfig ABI size mismatch");

uint32_t tr_rhi_configure_phase23(uint64_t handle, const TrRhiPhase23Config *cfg);
uint32_t tr_rhi_phase23_stats(uint64_t handle, TrRhiPhase23Stats *stats_out);
uint32_t tr_rhi_set_gpu_flora(
    uint64_t handle,
    const TrRhiGpuFloraConfig *cfg,
    const TrRhiGpuFloraLayer *layers
);
uint32_t tr_rhi_upload_gpu_flora_mask(
    uint64_t handle,
    uint32_t width,
    uint32_t height,
    const uint8_t *rgba8
);

#ifdef __cplusplus
}
#endif

#endif // THREERT_RHI_API_H
