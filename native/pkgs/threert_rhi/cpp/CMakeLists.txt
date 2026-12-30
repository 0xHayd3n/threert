cmake_minimum_required(VERSION 3.20)
project(threert_rhi LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Match Blood Windows dynamic CRT (/MD) so lld-link merges seamlessly with Blood packages
if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
endif()

set(THREERT_NATIVE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
set(THREERT_THIRD_PARTY "${THREERT_NATIVE_ROOT}/third_party")
set(THREERT_RHI_LIB_OUT "${CMAKE_CURRENT_SOURCE_DIR}/../lib")

# ---------------------------------------------------------------------------
# 1. Vendored DirectX-Headers (Windows) & Khronos Vulkan-Headers (Windows + Linux/SteamOS)
# ---------------------------------------------------------------------------
if(WIN32)
    set(DXHEADERS_BUILD_TEST OFF CACHE BOOL "" FORCE)
    set(DXHEADERS_BUILD_GOOGLE_TEST OFF CACHE BOOL "" FORCE)
    add_subdirectory("${THREERT_THIRD_PARTY}/DirectX-Headers" "${CMAKE_BINARY_DIR}/DirectX-Headers" EXCLUDE_FROM_ALL)
endif()

set(VULKAN_HEADERS_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(VULKAN_HEADERS_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(VULKAN_HEADERS_ENABLE_MODULE OFF CACHE BOOL "" FORCE)
add_subdirectory("${THREERT_THIRD_PARTY}/vulkan-headers" "${CMAKE_BINARY_DIR}/vulkan-headers" EXCLUDE_FROM_ALL)

# ---------------------------------------------------------------------------
# 2. Vendored NVIDIA NVRHI (MIT, static, DX12 on Windows + Vulkan 1.3 cross-platform)
# ---------------------------------------------------------------------------
set(NVRHI_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(NVRHI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(NVRHI_INSTALL OFF CACHE BOOL "" FORCE)
if(WIN32)
    set(NVRHI_WITH_DX12 ON CACHE BOOL "" FORCE)
else()
    set(NVRHI_WITH_DX12 OFF CACHE BOOL "" FORCE)
endif()
set(NVRHI_WITH_VULKAN ON CACHE BOOL "" FORCE)
set(NVRHI_FETCH_VULKAN_HEADERS OFF CACHE BOOL "" FORCE)
set(NVRHI_WITH_VALIDATION ON CACHE BOOL "" FORCE)
set(NVRHI_WITH_RTXMU OFF CACHE BOOL "" FORCE)
set(NVRHI_WITH_AFTERMATH OFF CACHE BOOL "" FORCE)
set(NVRHI_WITH_NVAPI OFF CACHE BOOL "" FORCE)
set(NVRHI_FETCH_DIRECTX_HEADERS OFF CACHE BOOL "" FORCE)
add_subdirectory("${THREERT_THIRD_PARTY}/nvrhi" "${CMAKE_BINARY_DIR}/nvrhi" EXCLUDE_FROM_ALL)

# ---------------------------------------------------------------------------
# 3. Vendored meshoptimizer v1.3 (MIT, static)
# ---------------------------------------------------------------------------
set(MESHOPT_BUILD_DEMO OFF CACHE BOOL "" FORCE)
set(MESHOPT_BUILD_GLTFPACK OFF CACHE BOOL "" FORCE)
set(MESHOPT_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(MESHOPT_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory("${THREERT_THIRD_PARTY}/meshoptimizer" "${CMAKE_BINARY_DIR}/meshoptimizer" EXCLUDE_FROM_ALL)

# ---------------------------------------------------------------------------
# 4. DXC Dual Compilation: HLSL SM 6.6 -> DXIL C Headers + Vulkan 1.3 SPIR-V C Headers
# ---------------------------------------------------------------------------
if(NOT DXC_EXECUTABLE)
    find_program(DXC_EXECUTABLE
        NAMES dxc dxc.exe
        HINTS
            "${THREERT_THIRD_PARTY}/dxc/bin/x64"
            "$ENV{WindowsSdkDir}/bin/$ENV{WindowsSDKVersion}/x64"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\Windows Kits\\Installed Roots;KitsRoot10]/bin/10.0.26100.0/x64"
            "[HKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\Windows Kits\\Installed Roots;KitsRoot10]/bin/10.0.22621.0/x64"
    )
endif()
if(NOT DXC_EXECUTABLE)
    message(FATAL_ERROR "dxc.exe / dxc not found; pass -DDXC_EXECUTABLE=<path> or ensure third_party/dxc/bin/x64 exists.")
endif()
message(STATUS "threert_rhi: using DXC = ${DXC_EXECUTABLE}")

# Rebuild shader headers when DXC is upgraded in place, not only when its path changes.
set(DXC_INPUTS "${DXC_EXECUTABLE}")
get_filename_component(DXC_BIN_DIR "${DXC_EXECUTABLE}" DIRECTORY)
foreach(dll dxcompiler.dll dxil.dll)
    if(EXISTS "${DXC_BIN_DIR}/${dll}")
        list(APPEND DXC_INPUTS "${DXC_BIN_DIR}/${dll}")
    endif()
endforeach()
set(SHADER_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(SHADER_GEN_DIR "${CMAKE_BINARY_DIR}/generated_shaders")
set(COMMON_HLSLI   "${SHADER_SRC_DIR}/common.hlsli")
set(PBR_SHADING_HLSLI "${SHADER_SRC_DIR}/pbr_shading.hlsli")
file(MAKE_DIRECTORY "${SHADER_GEN_DIR}")

function(threert_compile_hlsl_dual SHADER_FILE ENTRY PROFILE SYMBOL)
    set(DXIL_HEADER "${SHADER_GEN_DIR}/${SYMBOL}_dxil.h")
    set(SPV_HEADER  "${SHADER_GEN_DIR}/${SYMBOL}_spv.h")
    set(SPV_OUT     "${SHADER_GEN_DIR}/${SYMBOL}.spv")
    add_custom_command(
        OUTPUT "${DXIL_HEADER}" "${SPV_HEADER}" "${SPV_OUT}"
        COMMAND "${DXC_EXECUTABLE}" -nologo -WX -O3 -I "${SHADER_SRC_DIR}" -E "${ENTRY}" -T "${PROFILE}" -Fh "${DXIL_HEADER}" -Vn "${SYMBOL}" "${SHADER_FILE}"
        COMMAND "${DXC_EXECUTABLE}" -nologo -WX -O3 -I "${SHADER_SRC_DIR}" -spirv -fspv-target-env=vulkan1.3 -fvk-use-dx-layout -fvk-t-shift 0 0 -fvk-s-shift 128 0 -fvk-b-shift 256 0 -fvk-u-shift 384 0 -E "${ENTRY}" -T "${PROFILE}" -Fh "${SPV_HEADER}" -Vn "${SYMBOL}_spv" -Fo "${SPV_OUT}" "${SHADER_FILE}"
        DEPENDS ${DXC_INPUTS} "${SHADER_FILE}" "${COMMON_HLSLI}" "${PBR_SHADING_HLSLI}"
        COMMENT "DXC SM 6.6 dual compile (${PROFILE} ${ENTRY} -> DXIL + Vulkan 1.3 SPIR-V)"
        VERBATIM
    )
    list(APPEND THREERT_SHADER_OUTPUTS "${DXIL_HEADER}" "${SPV_HEADER}" "${SPV_OUT}")
    set(THREERT_SHADER_OUTPUTS "${THREERT_SHADER_OUTPUTS}" PARENT_SCOPE)
endfunction()

function(threert_compile_hlsl_mesh_dual SHADER_FILE ENTRY PROFILE SYMBOL)
    set(DXIL_HEADER "${SHADER_GEN_DIR}/${SYMBOL}_dxil.h")
    set(SPV_HEADER  "${SHADER_GEN_DIR}/${SYMBOL}_spv.h")
    set(SPV_OUT     "${SHADER_GEN_DIR}/${SYMBOL}.spv")
    add_custom_command(
        OUTPUT "${DXIL_HEADER}" "${SPV_HEADER}" "${SPV_OUT}"
        COMMAND "${DXC_EXECUTABLE}" -nologo -WX -O3 -I "${SHADER_SRC_DIR}" -E "${ENTRY}" -T "${PROFILE}" -Fh "${DXIL_HEADER}" -Vn "${SYMBOL}" "${SHADER_FILE}"
        COMMAND "${DXC_EXECUTABLE}" -nologo -WX -O3 -I "${SHADER_SRC_DIR}" -spirv -fspv-target-env=vulkan1.3 -fvk-use-dx-layout -fspv-extension=SPV_EXT_mesh_shader -fspv-extension=SPV_EXT_descriptor_indexing -fvk-t-shift 0 0 -fvk-s-shift 128 0 -fvk-b-shift 256 0 -fvk-u-shift 384 0 -E "${ENTRY}" -T "${PROFILE}" -Fh "${SPV_HEADER}" -Vn "${SYMBOL}_spv" -Fo "${SPV_OUT}" "${SHADER_FILE}"
        DEPENDS ${DXC_INPUTS} "${SHADER_FILE}" "${COMMON_HLSLI}" "${PBR_SHADING_HLSLI}"
        COMMENT "DXC SM 6.6 mesh-shader dual compile (${PROFILE} ${ENTRY} -> DXIL + Vulkan 1.3 SPIR-V)"
        VERBATIM
    )
    list(APPEND THREERT_SHADER_OUTPUTS "${DXIL_HEADER}" "${SPV_HEADER}" "${SPV_OUT}")
    set(THREERT_SHADER_OUTPUTS "${THREERT_SHADER_OUTPUTS}" PARENT_SCOPE)
endfunction()

function(threert_compile_hlsl_rayquery_dual SHADER_FILE ENTRY PROFILE SYMBOL)
    set(DXIL_HEADER "${SHADER_GEN_DIR}/${SYMBOL}_dxil.h")
    set(SPV_HEADER  "${SHADER_GEN_DIR}/${SYMBOL}_spv.h")
    set(SPV_OUT     "${SHADER_GEN_DIR}/${SYMBOL}.spv")
    add_custom_command(
        OUTPUT "${DXIL_HEADER}" "${SPV_HEADER}" "${SPV_OUT}"
        COMMAND "${DXC_EXECUTABLE}" -nologo -WX -O3 -I "${SHADER_SRC_DIR}" -E "${ENTRY}" -T "${PROFILE}" -Fh "${DXIL_HEADER}" -Vn "${SYMBOL}" "${SHADER_FILE}"
        COMMAND "${DXC_EXECUTABLE}" -nologo -WX -O3 -I "${SHADER_SRC_DIR}" -spirv -fspv-target-env=vulkan1.3 -fvk-use-dx-layout -fspv-extension=SPV_KHR_ray_query -fspv-extension=SPV_EXT_descriptor_indexing -fvk-t-shift 0 0 -fvk-s-shift 128 0 -fvk-b-shift 256 0 -fvk-u-shift 384 0 -E "${ENTRY}" -T "${PROFILE}" -Fh "${SPV_HEADER}" -Vn "${SYMBOL}_spv" -Fo "${SPV_OUT}" "${SHADER_FILE}"
        DEPENDS ${DXC_INPUTS} "${SHADER_FILE}" "${COMMON_HLSLI}"
        COMMENT "DXC SM 6.6 RayQuery dual compile (${PROFILE} ${ENTRY} -> DXIL + Vulkan 1.3 SPIR-V)"
        VERBATIM
    )
    list(APPEND THREERT_SHADER_OUTPUTS "${DXIL_HEADER}" "${SPV_HEADER}" "${SPV_OUT}")
    set(THREERT_SHADER_OUTPUTS "${THREERT_SHADER_OUTPUTS}" PARENT_SCOPE)
endfunction()

set(THREERT_SHADER_OUTPUTS "")

# Phase 0 smoke shaders
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/phase0_smoke.hlsl" "VSMain" "vs_6_6" "g_phase0_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/phase0_smoke.hlsl" "PSMain" "ps_6_6" "g_phase0_ps")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/phase0_smoke.hlsl" "CSMain" "cs_6_6" "g_phase0_cs")

# Phase 1 + Phase 2 full scene shaders (25 entry points -> DXIL + Vulkan 1.3 SPIR-V)
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/cull.hlsl"      "cs_cull_indirect"  "cs_6_6" "g_cull_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/cull.hlsl"      "cs_cull_pass2"     "cs_6_6" "g_cull_pass2_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/hiz.hlsl"       "cs_hiz_mip0"       "cs_6_6" "g_hiz_mip0_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/hiz.hlsl"       "cs_hiz_down"       "cs_6_6" "g_hiz_down_cs")
threert_compile_hlsl_mesh_dual("${SHADER_SRC_DIR}/meshlet.hlsl" "as_meshlet_cull"    "as_6_6" "g_meshlet_as")
threert_compile_hlsl_mesh_dual("${SHADER_SRC_DIR}/meshlet.hlsl" "ms_pbr_meshlet"     "ms_6_6" "g_meshlet_pbr_ms")
threert_compile_hlsl_mesh_dual("${SHADER_SRC_DIR}/meshlet.hlsl" "ms_pbr_ext_meshlet" "ms_6_6" "g_meshlet_pbr_ext_ms")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/pmrem.hlsl"     "cs_bake_pmrem"     "cs_6_6" "g_pmrem_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/shadow.hlsl"    "vs_shadow"         "vs_6_6" "g_shadow_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/shadow.hlsl"    "vs_shadow_skinned" "vs_6_6" "g_shadow_skinned_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/shadow.hlsl"    "vs_shadow_pbr"     "vs_6_6" "g_shadow_pbr_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/sky.hlsl"       "vs_sky"            "vs_6_6" "g_sky_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/sky.hlsl"       "fs_sky"            "ps_6_6" "g_sky_fs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/pbr.hlsl"       "vs_pbr"            "vs_6_6" "g_pbr_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/pbr.hlsl"       "vs_pbr_skinned"    "vs_6_6" "g_pbr_skinned_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/pbr.hlsl"       "fs_pbr"            "ps_6_6" "g_pbr_fs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/pbr.hlsl"       "vs_pbr_ext"        "vs_6_6" "g_pbr_ext_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/pbr.hlsl"       "fs_pbr_ext"        "ps_6_6" "g_pbr_ext_fs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/pbr.hlsl"       "fs_pbr_foliage"    "ps_6_6" "g_pbr_foliage_fs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vfx.hlsl"       "vs_vfx"            "vs_6_6" "g_vfx_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vfx.hlsl"       "fs_vfx"            "ps_6_6" "g_vfx_fs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/alpha.hlsl"     "vs_alpha"          "vs_6_6" "g_alpha_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/alpha.hlsl"     "fs_alpha"          "ps_6_6" "g_alpha_fs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/alpha_inst.hlsl" "vs_alpha_inst"    "vs_6_6" "g_alpha_inst_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/alpha_inst.hlsl" "fs_alpha_inst"    "ps_6_6" "g_alpha_inst_fs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/alpha.hlsl"     "vs_line"           "vs_6_6" "g_line_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/alpha.hlsl"     "fs_line"           "ps_6_6" "g_line_fs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/gtao.hlsl"      "cs_gtao"           "cs_6_6" "g_gtao_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/gtao_blur.hlsl" "cs_gtao_blur"      "cs_6_6" "g_gtao_blur_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/bloom.hlsl"     "cs_bloom"          "cs_6_6" "g_bloom_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/temporal_upscale.hlsl" "cs_linear_depth" "cs_6_6" "g_linear_depth_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/temporal_upscale.hlsl" "cs_taau"         "cs_6_6" "g_taau_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/temporal_upscale.hlsl" "cs_rcas"         "cs_6_6" "g_rcas_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/auto_exposure.hlsl"    "cs_luma_histogram" "cs_6_6" "g_luma_hist_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/auto_exposure.hlsl"    "cs_luma_adapt"     "cs_6_6" "g_luma_adapt_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/post.hlsl"      "vs_post"           "vs_6_6" "g_post_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/post.hlsl"      "fs_post"           "ps_6_6" "g_post_fs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/overlay.hlsl"   "vs_overlay"        "vs_6_6" "g_overlay_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/overlay.hlsl"   "fs_overlay"        "ps_6_6" "g_overlay_fs")

# Phase 4 Dual-Scale AAA Lighting shaders (20 entry points -> DXIL + Vulkan 1.3 SPIR-V; 48 total SM 6.6 shaders!)
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vsm.hlsl"              "cs_vsm_scroll_invalidate" "cs_6_6" "g_vsm_scroll_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vsm.hlsl"              "cs_vsm_mark_pages"        "cs_6_6" "g_vsm_mark_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vsm.hlsl"              "cs_vsm_alloc_pages"       "cs_6_6" "g_vsm_alloc_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vsm.hlsl"              "cs_vsm_build_indirect_args" "cs_6_6" "g_vsm_args_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vsm.hlsl"              "cs_vsm_build_draws"       "cs_6_6" "g_vsm_build_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vsm.hlsl"              "vs_vsm_clear_tile"        "vs_6_6" "g_vsm_clear_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vsm.hlsl"              "vs_vsm_clear_static_tile" "vs_6_6" "g_vsm_clear_static_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vsm.hlsl"              "ps_vsm_copy_static"       "ps_6_6" "g_vsm_copy_static_ps")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vsm.hlsl"              "vs_vsm_rigid"             "vs_6_6" "g_vsm_rigid_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vsm.hlsl"              "vs_vsm_skinned"           "vs_6_6" "g_vsm_skinned_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vsm.hlsl"              "vs_vsm_pbr"               "vs_6_6" "g_vsm_pbr_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vsm.hlsl"              "vs_zpre_rigid"            "vs_6_6" "g_zpre_rigid_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vsm.hlsl"              "vs_zpre_skinned"          "vs_6_6" "g_zpre_skinned_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vsm.hlsl"              "vs_zpre_pbr"              "vs_6_6" "g_zpre_pbr_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/clustered_lights.hlsl" "cs_cluster_build_aabb"    "cs_6_6" "g_cluster_aabb_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/clustered_lights.hlsl" "cs_cluster_cull_lights"   "cs_6_6" "g_cluster_cull_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/clustered_lights.hlsl" "cs_cluster_cull_scars"    "cs_6_6" "g_cluster_cull_scars_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/brixel_gi.hlsl"        "cs_gi_clear"              "cs_6_6" "g_gi_clear_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/brixel_gi.hlsl"        "cs_gi_splat_instances"    "cs_6_6" "g_gi_splat_inst_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/brixel_gi.hlsl"        "cs_gi_splat_lights"       "cs_6_6" "g_gi_splat_lgt_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/brixel_gi.hlsl"        "cs_gi_propagate"          "cs_6_6" "g_gi_prop_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/volumetrics.hlsl"      "cs_froxel_inject"         "cs_6_6" "g_froxel_inject_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/volumetrics.hlsl"      "cs_froxel_integrate"      "cs_6_6" "g_froxel_int_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/volumetrics.hlsl"      "cs_volumetric_apply"      "cs_6_6" "g_vol_apply_cs")
# D4: Native DX12/Vulkan Compute 3D Navier-Stokes Fluid Smoke (5 entry points)
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/smoke_ns.hlsl"         "cs_smoke_advect"          "cs_6_6" "g_smoke_advect_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/smoke_ns.hlsl"         "cs_smoke_divergence"      "cs_6_6" "g_smoke_div_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/smoke_ns.hlsl"         "cs_smoke_jacobi"          "cs_6_6" "g_smoke_jacobi_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/smoke_ns.hlsl"         "cs_smoke_project"         "cs_6_6" "g_smoke_proj_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/smoke_ns.hlsl"         "cs_smoke_composite"       "cs_6_6" "g_smoke_comp_cs")
# GPU-Driven Reactive Foliage & Battlefield Stamp Map (512x512 RGBA16F)
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/foliage_stamps.hlsl"   "cs_foliage_stamp_update"  "cs_6_6" "g_foliage_stamps_cs")

# Phase 5 Hardware DXR 1.1 / Vulkan RayQuery & Spatiotemporal Denoiser shaders (5 entry points; 53 total SM 6.6 shaders!)
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/rt_skin_vb.hlsl"          "cs_rt_skin_verts"         "cs_6_6" "g_rt_skin_cs")
threert_compile_hlsl_rayquery_dual("${SHADER_SRC_DIR}/rt_reflections.hlsl" "cs_rt_trace"          "cs_6_6" "g_rt_trace_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/rt_denoise.hlsl"          "cs_rt_temporal"           "cs_6_6" "g_rt_temporal_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/rt_denoise.hlsl"          "cs_rt_atrous"             "cs_6_6" "g_rt_atrous_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/rt_denoise.hlsl"          "cs_rt_composite"          "cs_6_6" "g_rt_composite_cs")

# Astrophysical 3D Volumetric Galaxy & 768K GPU Starfield shaders (6 entry points -> DXIL + Vulkan 1.3 SPIR-V!)
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/galaxy.hlsl"              "cs_galaxy_volume"         "cs_6_6" "g_galaxy_vol_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/galaxy.hlsl"              "cs_galaxy_stars"          "cs_6_6" "g_galaxy_stars_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/galaxy.hlsl"              "vs_galaxy_vol"            "vs_6_6" "g_galaxy_vol_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/galaxy.hlsl"              "fs_galaxy_vol"            "ps_6_6" "g_galaxy_vol_fs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/galaxy.hlsl"              "vs_galaxy_stars"          "vs_6_6" "g_galaxy_stars_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/galaxy.hlsl"              "fs_galaxy_stars"          "ps_6_6" "g_galaxy_stars_fs")

# Phase 5.2: 64-Bit Visibility Buffer Mesh Shaders + Compute Deferred PBR Shading (5 entry points)
threert_compile_hlsl_mesh_dual("${SHADER_SRC_DIR}/vbuffer.hlsl"        "ms_vbuf_rigid"            "ms_6_6" "g_vbuf_rigid_ms")
threert_compile_hlsl_mesh_dual("${SHADER_SRC_DIR}/vbuffer.hlsl"        "ms_vbuf_pbr_ext"          "ms_6_6" "g_vbuf_pbr_ext_ms")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vbuffer.hlsl"             "ps_vbuf_opaque"           "ps_6_6" "g_vbuf_opaque_ps")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vbuffer.hlsl"             "ps_vbuf_alpha"            "ps_6_6" "g_vbuf_alpha_ps")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vbuffer.hlsl"             "cs_vbuffer_shade"         "cs_6_6" "g_vbuf_shade_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vbuffer.hlsl"             "cs_vbuffer_classify"      "cs_6_6" "g_vbuf_classify_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vbuffer.hlsl"             "cs_vbuffer_shade_terrain" "cs_6_6" "g_vbuf_shade_terrain_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vbuffer.hlsl"             "cs_vbuffer_shade_tiled"   "cs_6_6" "g_vbuf_shade_tiled_cs")

# Phase 5.3: 1M-Particle GPU Compute VFX & Ribbon Simulator (4 entry points)
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vfx_sim.hlsl"             "cs_gpu_vfx_emit"          "cs_6_6" "g_gpu_vfx_emit_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vfx_sim.hlsl"             "cs_gpu_vfx_sim"           "cs_6_6" "g_gpu_vfx_sim_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vfx_sim.hlsl"             "vs_gpu_vfx_draw"          "vs_6_6" "g_gpu_vfx_draw_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vfx_sim.hlsl"             "fs_gpu_vfx_draw"          "ps_6_6" "g_gpu_vfx_draw_fs")

# Phase 6: ReSTIR DI/GI, 3D Volumetric Clouds + Planetary Rings & Multi-Bounce Path Tracer (8 entry points)
threert_compile_hlsl_rayquery_dual("${SHADER_SRC_DIR}/restir_di.hlsl"  "cs_restir_di_temporal"    "cs_6_6" "g_restir_di_temp_cs")
threert_compile_hlsl_rayquery_dual("${SHADER_SRC_DIR}/restir_di.hlsl"  "cs_restir_di_spatial"     "cs_6_6" "g_restir_di_spat_cs")
threert_compile_hlsl_rayquery_dual("${SHADER_SRC_DIR}/restir_gi.hlsl"  "cs_restir_gi_temporal"    "cs_6_6" "g_restir_gi_temp_cs")
threert_compile_hlsl_rayquery_dual("${SHADER_SRC_DIR}/restir_gi.hlsl"  "cs_restir_gi_spatial"     "cs_6_6" "g_restir_gi_spat_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/clouds.hlsl"              "cs_cloud_shadow_map"      "cs_6_6" "g_cloud_shadow_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/clouds.hlsl"              "cs_clouds_raymarch"       "cs_6_6" "g_clouds_march_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/clouds.hlsl"              "cs_clouds_composite"      "cs_6_6" "g_clouds_comp_cs")
threert_compile_hlsl_rayquery_dual("${SHADER_SRC_DIR}/pathtrace.hlsl"  "cs_pathtrace_accum"       "cs_6_6" "g_pathtrace_cs")

# Phase 7: Real-Time GPU Terrain Crater Displacement & Soot Map (1 entry point)
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/terrain_crater.hlsl"      "cs_crater_stamp"          "cs_6_6" "g_crater_stamp_cs")

# Phase 9: Native 2D Analytic SDF Vector UI Primitive Overlay Pass (2 entry points)
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/ui_vector.hlsl"           "vs_ui_vector"             "vs_6_6" "g_ui_vector_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/ui_vector.hlsl"           "fs_ui_vector"             "ps_6_6" "g_ui_vector_fs")

# Phase 11: GPU Hyper-Throughput (ExecuteIndirect MDI Argument Compaction + Tier-2 VRS Shading Rate Image, 3 entry points)
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/mdi_pack.hlsl"            "cs_mdi_pack_meshlet"      "cs_6_6" "g_mdi_pack_meshlet_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/mdi_pack.hlsl"            "cs_mdi_pack_indexed"      "cs_6_6" "g_mdi_pack_indexed_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/vrs_rate.hlsl"            "cs_vrs_rate_image"        "cs_6_6" "g_vrs_rate_cs")

# Phase 12: GPU Compute Matrix-Palette Skinning (1 entry point)
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/skin_pose.hlsl"           "cs_skin_pose"             "cs_6_6" "g_skin_pose_cs")

# Phase 14: GPU Pose Interpolation, GPU Indirect Reset, GPU TLAS Build & GPU Bolt Point Lights (4 entry points)
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/interp_instances.hlsl"    "cs_interp_instances"      "cs_6_6" "g_interp_instances_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/interp_instances.hlsl"    "cs_reset_indirect"        "cs_6_6" "g_reset_indirect_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/tlas_build.hlsl"          "cs_tlas_build"            "cs_6_6" "g_tlas_build_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/clustered_lights.hlsl"    "cs_emit_bolt_lights"      "cs_6_6" "g_emit_bolt_lights_cs")

# Phase 16: GPU-Driven Entity State Overlays (World-Space Ground AO Plates + Projected HUD Bars & Strategic SDF Icons, 4 entry points)
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/entity_overlay.hlsl"      "vs_entity_ground_ao"      "vs_6_6" "g_entity_ao_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/entity_overlay.hlsl"      "fs_entity_ground_ao"      "ps_6_6" "g_entity_ao_fs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/entity_overlay.hlsl"      "vs_entity_hud_gpu"        "vs_6_6" "g_entity_hud_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/entity_overlay.hlsl"      "fs_entity_hud_gpu"        "ps_6_6" "g_entity_hud_fs")

# Phase 17: Premultiplied-Alpha Fullscreen UI Composite for HUD-Less Frame Generation (2 entry points)
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/ui_composite.hlsl"        "vs_ui_composite"          "vs_6_6" "g_ui_composite_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/ui_composite.hlsl"        "fs_ui_composite"          "ps_6_6" "g_ui_composite_fs")

# Phase 20: GPU Compute Mipmap Generator & BC7 Block Encoder (2 entry points -> DXIL + Vulkan 1.3 SPIR-V)
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/bc7_encode.hlsl"          "cs_bc7_downsample"        "cs_6_6" "g_bc7_downsample_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/bc7_encode.hlsl"          "cs_bc7_encode"            "cs_6_6" "g_bc7_encode_cs")

# Phase 21: GPU Compute SDF + Surface Nets Organic Mesh Generator (3 entry points -> DXIL + Vulkan 1.3 SPIR-V)
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/sdf_surfacenets.hlsl"     "cs_sdf_eval_grid"         "cs_6_6" "g_sdf_eval_grid_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/sdf_surfacenets.hlsl"     "cs_surfacenets_verts"     "cs_6_6" "g_sdf_sn_verts_cs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/sdf_surfacenets.hlsl"     "cs_surfacenets_quads"     "cs_6_6" "g_sdf_sn_quads_cs")

# Phase 23: GPU 2-Level Virtual Terrain Clipmap Ortho Baker & GPU Compute Procedural Flora Scatter (3 entry points -> DXIL + SPIR-V)
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/terrain_vt_bake.hlsl"     "vs_terrain_vt_bake"       "vs_6_6" "g_terrain_vt_bake_vs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/terrain_vt_bake.hlsl"     "fs_terrain_vt_bake"       "ps_6_6" "g_terrain_vt_bake_fs")
threert_compile_hlsl_dual("${SHADER_SRC_DIR}/flora_scatter.hlsl"       "cs_flora_scatter"         "cs_6_6" "g_flora_scatter_cs")

add_custom_target(threert_rhi_shaders DEPENDS ${THREERT_SHADER_OUTPUTS})

# ---------------------------------------------------------------------------
# 5. threert_rhi_core static library (DX12 on Windows + Vulkan 1.3 cross-platform)
# ---------------------------------------------------------------------------
add_library(threert_rhi_core STATIC
    rhi_api.h
    rhi_internal.h
    rhi_hitch.h
    rhi_placed_heap.h
    rhi_pso_parallel.h
    rhi_update_list.h
    rhi_device.cpp
    rhi_vulkan.cpp
    rhi_textures.cpp
    rhi_bindless.cpp
    rhi_bc7.cpp
    rhi_sdf.cpp
    rhi_terrain_vt.cpp
    rhi_flora_gpu.cpp
    rhi_meshlets.cpp
    rhi_upscaler.cpp
    rhi_lighting.cpp
    rhi_galaxy.cpp
    rhi_rt.cpp
    rhi_streaming.cpp
    rhi_vfx_gpu.cpp
    rhi_skin_gpu.cpp
    rhi_clouds.cpp
    rhi_scene.cpp
)
add_dependencies(threert_rhi_core threert_rhi_shaders)
target_include_directories(threert_rhi_core
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
    PRIVATE
        "${SHADER_GEN_DIR}"
        "${THREERT_THIRD_PARTY}/fidelityfx/api/include"
        "${THREERT_THIRD_PARTY}/fidelityfx/upscalers/include"
        "${THREERT_THIRD_PARTY}/fidelityfx/framegeneration/include"
        "${THREERT_THIRD_PARTY}/streamline/include"
        "${THREERT_THIRD_PARTY}/xess/inc"
        "${THREERT_THIRD_PARTY}/xess/inc/xess_fg"
        "${THREERT_THIRD_PARTY}/xess/inc/xell"
        "${THREERT_THIRD_PARTY}/dstorage/include"
)
target_compile_definitions(threert_rhi_core PRIVATE
    VULKAN_HPP_DISPATCH_LOADER_DYNAMIC=1
    VK_NO_PROTOTYPES
)
if(WIN32)
    target_compile_definitions(threert_rhi_core PRIVATE
        WIN32_LEAN_AND_MEAN NOMINMAX UNICODE _UNICODE
        VK_USE_PLATFORM_WIN32_KHR
        THREERT_VENDOR_SDK_ROOT=L"${THREERT_THIRD_PARTY}"
    )
endif()
if(MSVC)
    target_compile_options(threert_rhi_core PRIVATE /W4 /EHsc)
else()
    target_compile_options(threert_rhi_core PRIVATE -O2 -Wall -Wextra)
endif()
target_link_libraries(threert_rhi_core PUBLIC
    nvrhi
    nvrhi_vk
    meshoptimizer
    Vulkan::Headers
)
if(WIN32)
    target_link_libraries(threert_rhi_core PUBLIC
        nvrhi_d3d12
        Microsoft::DirectX-Headers
        Microsoft::DirectX-Guids
    )
endif()

# ---------------------------------------------------------------------------
# 6. Merge static libraries into a single Blood-linkable `../lib/threert_rhi.lib` / `libthreert_rhi.a`
# ---------------------------------------------------------------------------
if(WIN32)
    if(NOT LIB_TOOL)
        find_program(LIB_TOOL NAMES llvm-lib llvm-lib.exe lib lib.exe)
    endif()
    if(NOT LIB_TOOL)
        message(FATAL_ERROR "Neither llvm-lib.exe nor lib.exe found to bundle threert_rhi.lib")
    endif()

    set(THREERT_RHI_MERGED_LIB "${THREERT_RHI_LIB_OUT}/threert_rhi.lib")
    add_custom_command(
        OUTPUT "${THREERT_RHI_MERGED_LIB}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${THREERT_RHI_LIB_OUT}"
        COMMAND "${LIB_TOOL}" /NOLOGO "/OUT:${THREERT_RHI_MERGED_LIB}"
            "$<TARGET_FILE:threert_rhi_core>"
            "$<TARGET_FILE:nvrhi_d3d12>"
            "$<TARGET_FILE:nvrhi_vk>"
            "$<TARGET_FILE:nvrhi>"
            "$<TARGET_FILE:meshoptimizer>"
            "$<TARGET_FILE:DirectX-Guids>"
        DEPENDS threert_rhi_core nvrhi_d3d12 nvrhi_vk nvrhi meshoptimizer DirectX-Guids
        COMMENT "Bundling merged static archive ${THREERT_RHI_MERGED_LIB}"
        VERBATIM
    )
    add_custom_target(threert_rhi_bundle ALL DEPENDS "${THREERT_RHI_MERGED_LIB}")
else()
    set(THREERT_RHI_MERGED_LIB "${THREERT_RHI_LIB_OUT}/libthreert_rhi.a")
    add_custom_command(
        OUTPUT "${THREERT_RHI_MERGED_LIB}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${THREERT_RHI_LIB_OUT}"
        COMMAND "${CMAKE_AR}" rcsT "${THREERT_RHI_MERGED_LIB}"
            "$<TARGET_FILE:threert_rhi_core>"
            "$<TARGET_FILE:nvrhi_vk>"
            "$<TARGET_FILE:nvrhi>"
            "$<TARGET_FILE:meshoptimizer>"
        DEPENDS threert_rhi_core nvrhi_vk nvrhi meshoptimizer
        COMMENT "Bundling static archive ${THREERT_RHI_MERGED_LIB}"
        VERBATIM
    )
    add_custom_target(threert_rhi_bundle ALL DEPENDS "${THREERT_RHI_MERGED_LIB}")
endif()
