#!/usr/bin/env bash
# Three-Rattle Native Engine — Phase 6D Cross-Platform Linux / SteamOS (Vulkan 1.3 + Jolt + Steam Audio) Build Script
# Experimental/incomplete: the shared RHI still includes Win32/D3D12 code. Intended targets:
#   1. pkgs/threert_rhi/lib/libthreert_rhi.a    (NVRHI Vulkan 1.3 + meshoptimizer + SM 6.6 SPIR-V shaders, dynamic libvulkan.so.1)
#   2. pkgs/threert_physics/lib/libthreert_jolt.a (Jolt Physics v5.3.0 deterministic multithreaded static archive)
#   3. Stages Steam Audio libphonon.so -> out/audio/libphonon.so (when present)
#   4. Runs `blood check` / `blood test` / `blood build threert_app.main --release`
set -euo pipefail

ACTION="${1:-build}"
CONFIG="${2:-Release}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/out"

echo "==> [Linux/SteamOS] Three-Rattle Native Build (action=${ACTION}, config=${CONFIG})"

# 1. Build libthreert_rhi.a (NVRHI Vulkan 1.3 + SPIR-V + meshoptimizer)
RHI_BUILD="${OUT_DIR}/rhi-build-linux"
cmake -S "${SCRIPT_DIR}/pkgs/threert_rhi/cpp" -B "${RHI_BUILD}" -G Ninja \
    -DCMAKE_BUILD_TYPE="${CONFIG}"
cmake --build "${RHI_BUILD}" --target threert_rhi_bundle

# 2. Build libthreert_jolt.a (Jolt Physics v5.3.0 static archive)
JOLT_BUILD="${OUT_DIR}/jolt-build-linux"
cmake -S "${SCRIPT_DIR}/pkgs/threert_physics/cpp" -B "${JOLT_BUILD}" -G Ninja \
    -DCMAKE_BUILD_TYPE="${CONFIG}"
cmake --build "${JOLT_BUILD}" --target threert_jolt_bundle

# 3. Stage optional Steam Audio runtime library (zero hard ELF DT_NEEDED imports; loaded via dlopen)
PHONON_SO="${SCRIPT_DIR}/third_party/steamaudio/bin/linux64/libphonon.so"
if [[ -f "${PHONON_SO}" ]]; then
    mkdir -p "${OUT_DIR}/audio"
    cp -f "${PHONON_SO}" "${OUT_DIR}/audio/libphonon.so"
fi

# 4. Run Blood compiler target
cd "${SCRIPT_DIR}"
case "${ACTION}" in
    check)
        blood check
        ;;
    test)
        blood check
        blood test
        ;;
    build)
        mkdir -p "${OUT_DIR}"
        blood build threert_app.main --release -o "${OUT_DIR}/threert_app"
        echo "==> Built ${OUT_DIR}/threert_app (Vulkan 1.3 + Jolt + Steam Audio)"
        ;;
    *)
        echo "Usage: $0 [check|test|build] [Release|Debug]" >&2
        exit 2
        ;;
esac
