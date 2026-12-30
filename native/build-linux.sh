#!/usr/bin/env bash
# Linux / SteamOS: NVRHI Vulkan 1.3 + meshoptimizer, SPIR-V only by default.
# No Vulkan SDK, X11, Wayland or Windows SDK required at build time. Runtime
# loads libvulkan.so.1 (or libvulkan.so). Blood and Jolt are separate targets.
#   bash native/build-linux.sh rhi -DDXC_EXECUTABLE=/opt/dxc/bin/dxc
#   bash native/build-linux.sh rhi Release -DTHREERT_PREBUILT_SHADERS_DIR=/path/to/generated_shaders
set -euo pipefail

usage() {
    echo "Usage: $0 [rhi|jolt|check|test|build] [Release|RelWithDebInfo|Debug] [-Dname=value ...]" >&2
    exit 2
}

action=${1:-build}
if (($#)); then shift; fi
case "$action" in rhi|jolt|check|test|build) ;; *) usage ;; esac
config=Release
case "${1:-}" in Release|RelWithDebInfo|Debug) config=$1; shift ;; esac
for arg in "$@"; do [[ "$arg" == -D*=* ]] || usage; done

root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
out="$root/out"
generator='Unix Makefiles'
if command -v ninja >/dev/null 2>&1; then generator=Ninja; fi

build_native() {
    local pkg=$1 name=$2
    shift 2
    local dir="$out/$name-build-linux"
    cmake -S "$root/pkgs/threert_$pkg/cpp" -B "$dir" -G "$generator" -DCMAKE_BUILD_TYPE="$config" "$@"
    cmake --build "$dir" --target "threert_${name}_bundle" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-6}"
}

case "$action" in
    rhi) build_native rhi rhi "$@"; exit 0 ;;
    jolt) build_native physics jolt "$@"; exit 0 ;;
    check) cd "$root"; exec blood check ;;
esac

# Linked Blood targets require both archives. Shader options apply only to RHI.
build_native rhi rhi "$@"
build_native physics jolt
phonon="$root/third_party/steamaudio/bin/linux64/libphonon.so"
if [[ -f "$phonon" ]]; then
    mkdir -p "$out/audio"
    cp -f "$phonon" "$out/audio/libphonon.so"
fi
cd "$root"
if [[ "$action" == test ]]; then
    blood check
    blood test
else
    blood build threert_app.main --release -o "$out/threert_app"
fi
