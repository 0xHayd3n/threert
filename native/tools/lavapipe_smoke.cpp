// Headless Vulkan 1.3 Lavapipe smoke & determinism verifier for `libthreert_rhi.a`.
// Exercises `tr_rhi_vulkan_available`, `tr_rhi_create_vulkan`, `tr_rhi_query_caps`,
// `tr_rhi_adapter_info`, and two deterministic `tr_rhi_render_smoke_rgba8` frames,
// optionally writing raw RGBA8 buffers (`--out-a`, `--out-b`) for `three-rattle/replay`
// golden-frame `imageDiff` checks.
#include "rhi_api.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static bool write_rgba(const char *path, const std::vector<uint8_t> &buf) {
    FILE *f = std::fopen(path, "wb");
    if (!f) return false;
    const bool ok = std::fwrite(buf.data(), 1, buf.size(), f) == buf.size();
    std::fclose(f);
    return ok;
}

int main(int argc, char **argv) {
    const char *out_a = nullptr;
    const char *out_b = nullptr;
    uint32_t width = 64u;
    uint32_t height = 64u;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out-a") == 0 && i + 1 < argc) {
            out_a = argv[++i];
        } else if (std::strcmp(argv[i], "--out-b") == 0 && i + 1 < argc) {
            out_b = argv[++i];
        } else if (std::strcmp(argv[i], "--size") == 0 && i + 1 < argc) {
            const int s = std::atoi(argv[++i]);
            if (s >= 16 && s <= 1024) { width = static_cast<uint32_t>(s); height = static_cast<uint32_t>(s); }
        }
    }

    if (!tr_rhi_vulkan_available()) {
        std::fprintf(stderr, "lavapipe_smoke: tr_rhi_vulkan_available() returned 0\n");
        return 1;
    }

    const uint64_t handle = tr_rhi_create_vulkan(width, height, 0u);
    if (!handle) {
        std::fprintf(stderr, "lavapipe_smoke: tr_rhi_create_vulkan(%u, %u) failed\n", width, height);
        return 2;
    }

    TrRhiCaps caps{};
    if (!tr_rhi_query_caps(handle, &caps) || caps.backend_id != TR_RHI_BACKEND_VULKAN) {
        std::fprintf(stderr, "lavapipe_smoke: unexpected backend_id=%u\n", caps.backend_id);
        tr_rhi_destroy(handle);
        return 3;
    }

    uint8_t adapter_buf[256] = {};
    const uint64_t adapter_len = tr_rhi_adapter_info(handle, adapter_buf, sizeof(adapter_buf) - 1u);
    adapter_buf[adapter_len < sizeof(adapter_buf) ? adapter_len : sizeof(adapter_buf) - 1u] = 0;

    std::vector<uint8_t> frame_a(static_cast<size_t>(width) * height * 4u, 0u);
    std::vector<uint8_t> frame_b(static_cast<size_t>(width) * height * 4u, 0u);
    TrRhiSmokeStats stats_a{};
    TrRhiSmokeStats stats_b{};

    if (!tr_rhi_render_smoke_rgba8(handle, 0.5f, frame_a.data(), frame_a.size(), &stats_a) || stats_a.status != 1u) {
        std::fprintf(stderr, "lavapipe_smoke: frame A render failed (status=%u)\n", stats_a.status);
        tr_rhi_destroy(handle);
        return 4;
    }
    if (!tr_rhi_render_smoke_rgba8(handle, 0.5f, frame_b.data(), frame_b.size(), &stats_b) || stats_b.status != 1u) {
        std::fprintf(stderr, "lavapipe_smoke: frame B render failed (status=%u)\n", stats_b.status);
        tr_rhi_destroy(handle);
        return 5;
    }

    uint64_t non_zero = 0u;
    for (uint8_t b : frame_a) { if (b != 0u) ++non_zero; }
    if (non_zero == 0u) {
        std::fprintf(stderr, "lavapipe_smoke: frame A readback is completely blank\n");
        tr_rhi_destroy(handle);
        return 6;
    }

    if (frame_a != frame_b) {
        std::fprintf(stderr, "lavapipe_smoke: deterministic smoke render mismatch between frame A and B\n");
        tr_rhi_destroy(handle);
        return 7;
    }

    if (out_a && !write_rgba(out_a, frame_a)) {
        std::fprintf(stderr, "lavapipe_smoke: failed writing %s\n", out_a);
        tr_rhi_destroy(handle);
        return 8;
    }
    if (out_b && !write_rgba(out_b, frame_b)) {
        std::fprintf(stderr, "lavapipe_smoke: failed writing %s\n", out_b);
        tr_rhi_destroy(handle);
        return 9;
    }

    std::printf(
        "lavapipe_smoke: PASS adapter=\"%s\" backend=%u sm=0x%x bindless=%u mesh=%u rt=%u "
        "size=%ux%u draws=%u dispatches=%u non_zero_bytes=%llu\n",
        reinterpret_cast<const char *>(adapter_buf),
        caps.backend_id, caps.shader_model, caps.bindless_tier,
        caps.mesh_shader_tier, caps.raytracing_tier,
        width, height, stats_a.draw_calls, stats_a.compute_dispatches,
        static_cast<unsigned long long>(non_zero)
    );

    tr_rhi_destroy(handle);
    return 0;
}
