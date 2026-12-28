cmake_minimum_required(VERSION 3.24)
project(threert_jolt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

get_filename_component(THREERT_NATIVE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(THREERT_JOLT_DIR "${THREERT_NATIVE_ROOT}/third_party/jolt")

if(NOT EXISTS "${THREERT_JOLT_DIR}/Build/CMakeLists.txt")
    message(FATAL_ERROR "JoltPhysics source not found at ${THREERT_JOLT_DIR}")
endif()

# Lean, deterministic, zero-debug-bloat static Jolt build matching Blood / threert_rhi dynamic UCRT (/MD)
set(USE_STATIC_MSVC_RUNTIME_LIBRARY OFF CACHE BOOL "" FORCE)
set(INTERPROCEDURAL_OPTIMIZATION OFF CACHE BOOL "" FORCE)
set(GENERATE_DEBUG_SYMBOLS OFF CACHE BOOL "" FORCE)
set(FLOATING_POINT_EXCEPTIONS_ENABLED OFF CACHE BOOL "" FORCE)
set(CROSS_PLATFORM_DETERMINISTIC ON CACHE BOOL "" FORCE)
set(DEBUG_RENDERER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
set(DEBUG_RENDERER_IN_DISTRIBUTION OFF CACHE BOOL "" FORCE)
set(PROFILER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
set(PROFILER_IN_DISTRIBUTION OFF CACHE BOOL "" FORCE)
set(ENABLE_OBJECT_STREAM OFF CACHE BOOL "" FORCE)
set(USE_ASSERTS OFF CACHE BOOL "" FORCE)
set(TARGET_UNIT_TESTS OFF CACHE BOOL "" FORCE)
set(TARGET_HELLO_WORLD OFF CACHE BOOL "" FORCE)
set(TARGET_PERFORMANCE_TESTS OFF CACHE BOOL "" FORCE)
set(TARGET_SAMPLES OFF CACHE BOOL "" FORCE)
set(TARGET_VIEWER OFF CACHE BOOL "" FORCE)
set(ENABLE_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
set(CPP_EXCEPTIONS_ENABLED OFF CACHE BOOL "" FORCE)
set(CPP_RTTI_ENABLED OFF CACHE BOOL "" FORCE)
set(OVERRIDE_CXX_FLAGS OFF CACHE BOOL "" FORCE)

add_subdirectory("${THREERT_JOLT_DIR}/Build" "${CMAKE_CURRENT_BINARY_DIR}/jolt" EXCLUDE_FROM_ALL)

add_library(threert_jolt_core STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/jolt_shim.cpp"
)
target_include_directories(threert_jolt_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(threert_jolt_core PUBLIC Jolt)

if(MSVC)
    target_compile_options(threert_jolt_core PRIVATE /W4 /O2 /MD)
else()
    target_compile_options(threert_jolt_core PRIVATE -O2 -Wall -Wextra)
endif()

set(THREERT_JOLT_OUT_LIB "${CMAKE_CURRENT_SOURCE_DIR}/../lib/threert_jolt.lib")
if(WIN32)
    add_custom_target(threert_jolt_bundle ALL
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_SOURCE_DIR}/../lib"
        COMMAND lib.exe /NOLOGO /OUT:${THREERT_JOLT_OUT_LIB} $<TARGET_FILE:threert_jolt_core> $<TARGET_FILE:Jolt>
        DEPENDS threert_jolt_core Jolt
        COMMENT "Bundling merged static archive ${THREERT_JOLT_OUT_LIB}"
    )
else()
    set(THREERT_JOLT_OUT_LIB "${CMAKE_CURRENT_SOURCE_DIR}/../lib/libthreert_jolt.a")
    add_custom_target(threert_jolt_bundle ALL
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_SOURCE_DIR}/../lib"
        COMMAND ${CMAKE_AR} rcsT "${THREERT_JOLT_OUT_LIB}" $<TARGET_FILE:threert_jolt_core> $<TARGET_FILE:Jolt>
        DEPENDS threert_jolt_core Jolt
        COMMENT "Bundling static archive ${THREERT_JOLT_OUT_LIB}"
    )
endif()
