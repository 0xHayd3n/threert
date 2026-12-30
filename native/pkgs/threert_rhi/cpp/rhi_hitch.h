// Three-Rattle Native RHI — Phase 16 Zero-Overhead `rdtsc` Exclusive Hitch-Bucket Profiler
// Inspired by lock-free hardware-counter hitch bucketing: measures nested exclusive CPU
// intervals (~7 ns per scope via `__rdtsc`), auto-tracks frames exceeding configurable
// hitch thresholds (16 ms / 25 ms), and identifies the exact dominating bucket on spikes.
// Strictly 100% game-agnostic.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#else
#include <chrono>
#endif

namespace threert_rhi {

enum HitchBucket : uint32_t {
    kHitchUploadDrain  = 0u, // Static upload ring drain & DirectStorage poll
    kHitchTexCreate    = 1u, // Placed/committed D3D12 texture allocation
    kHitchMeshUpload   = 2u, // Meshlet & mega-buffer upload/growth
    kHitchRtBuild      = 3u, // DXR BLAS builds & TLAS update
    kHitchCullEncode   = 4u, // Frustum/Hi-Z culling, MDI & VSM command encoding
    kHitchMainEncode   = 5u, // Opaque/V-Buffer/lighting/RT/post/UI command encoding
    kHitchSubmit       = 6u, // Driver ExecuteCommandLists & queue fences
    kHitchPresent      = 7u, // Swapchain Present / DComp commit
    kHitchDeferredFree = 8u, // Time-budgeted deferred resource destruction drain
    kHitchWaitSync     = 9u, // Explicit fence / frame-in-flight waits
    kHitchBucketCount  = 10u
};

inline const char *hitch_bucket_name(uint32_t b) {
    static const char *kNames[kHitchBucketCount] = {
        "upload_drain", "tex_create", "mesh_upload", "rt_build", "cull_encode",
        "main_encode",  "submit",     "present",     "deferred_free", "wait_sync"
    };
    return (b < kHitchBucketCount) ? kNames[b] : "none";
}

inline uint64_t rdtsc_now() {
#ifndef _WIN32
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    return __rdtsc();
#elif defined(__x86_64__) || defined(__i386__)
    uint32_t lo = 0u, hi = 0u;
    __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi));
    return (static_cast<uint64_t>(hi) << 32) | lo;
#else
    return 0ull;
#endif
}

// Calibrates ticks-per-microsecond once lazily using QPC (~1 ms calibration window).
inline double rdtsc_ticks_per_us() {
    static double cached = []() -> double {
#ifdef _WIN32
        LARGE_INTEGER freq = {};
        if (!QueryPerformanceFrequency(&freq) || freq.QuadPart <= 0) return 3000.0;
        LARGE_INTEGER q0 = {}, q1 = {};
        QueryPerformanceCounter(&q0);
        const uint64_t t0 = rdtsc_now();
        // Spin briefly (~1.5 ms) for an accurate TSC-to-QPC ratio without sleeping jitter.
        const int64_t target_q = q0.QuadPart + std::max<int64_t>(freq.QuadPart / 650, 1);
        do {
            YieldProcessor();
            QueryPerformanceCounter(&q1);
        } while (q1.QuadPart < target_q);
        const uint64_t t1 = rdtsc_now();
        const double elapsed_us = static_cast<double>(q1.QuadPart - q0.QuadPart) * 1e6 / static_cast<double>(freq.QuadPart);
        if (elapsed_us > 10.0 && t1 > t0) {
            const double ratio = static_cast<double>(t1 - t0) / elapsed_us;
            if (ratio > 100.0 && ratio < 20000.0) return ratio;
        }
        return 3000.0;
#else
        return 1000.0; // steady_clock nanoseconds per microsecond
#endif
    }();
    return cached;
}

struct HitchTracker {
    bool     enabled = true;
    bool     log_stderr = false;
    float    threshold_ms = 16.0f;
    double   inv_ticks_per_us = 1.0 / 3000.0;

    // Per-frame exclusive accumulators (ticks)
    uint64_t frame_t0 = 0ull;
    uint64_t bucket_ticks[kHitchBucketCount] = {};
    uint32_t stack_depth = 0u;
    static constexpr uint32_t kMaxStack = 16u;
    uint32_t stack_bucket[kMaxStack] = {};
    uint64_t stack_start[kMaxStack] = {};
    uint64_t stack_child_ticks[kMaxStack] = {};

    // Last-frame & cumulative telemetry
    uint32_t last_bucket_us[kHitchBucketCount] = {};
    uint32_t last_frame_us = 0u;
    uint32_t frames_over_16ms = 0u;
    uint32_t frames_over_25ms = 0u;
    uint32_t worst_frame_us = 0u;
    uint32_t worst_bucket = 0u;
    uint64_t total_frames = 0ull;

    void init(bool log_on = false, float thresh_ms = 16.0f) {
        enabled = true;
        log_stderr = log_on;
        threshold_ms = std::clamp(thresh_ms, 2.0f, 500.0f);
        inv_ticks_per_us = 1.0 / std::max(rdtsc_ticks_per_us(), 100.0);
        reset_stats();
    }

    void reset_stats() {
        std::memset(bucket_ticks, 0, sizeof(bucket_ticks));
        std::memset(last_bucket_us, 0, sizeof(last_bucket_us));
        stack_depth = 0u;
        last_frame_us = 0u;
        frames_over_16ms = 0u;
        frames_over_25ms = 0u;
        worst_frame_us = 0u;
        worst_bucket = 0u;
        total_frames = 0ull;
    }

    void begin_frame() {
        if (!enabled) return;
        std::memset(bucket_ticks, 0, sizeof(bucket_ticks));
        stack_depth = 0u;
        frame_t0 = rdtsc_now();
    }

    inline void push(uint32_t bucket) {
        if (!enabled || bucket >= kHitchBucketCount) return;
        if (stack_depth < kMaxStack) {
            stack_bucket[stack_depth] = bucket;
            stack_start[stack_depth] = rdtsc_now();
            stack_child_ticks[stack_depth] = 0ull;
            ++stack_depth;
        }
    }

    inline void pop() {
        if (!enabled || stack_depth == 0u) return;
        --stack_depth;
        const uint64_t now = rdtsc_now();
        const uint64_t start = stack_start[stack_depth];
        const uint64_t total = (now >= start) ? (now - start) : 0ull;
        const uint64_t child = stack_child_ticks[stack_depth];
        const uint64_t excl = (total >= child) ? (total - child) : 0ull;
        bucket_ticks[stack_bucket[stack_depth]] += excl;
        if (stack_depth > 0u) {
            stack_child_ticks[stack_depth - 1u] += total;
        }
    }

    void end_frame(uint64_t frame_idx) {
        if (!enabled) return;
        const uint64_t now = rdtsc_now();
        const uint64_t frame_ticks = (now >= frame_t0) ? (now - frame_t0) : 0ull;
        const uint32_t frame_us = static_cast<uint32_t>(static_cast<double>(frame_ticks) * inv_ticks_per_us);
        last_frame_us = frame_us;
        ++total_frames;

        uint32_t dom_b = 0u;
        uint32_t dom_us = 0u;
        for (uint32_t b = 0u; b < kHitchBucketCount; ++b) {
            const uint32_t us = static_cast<uint32_t>(static_cast<double>(bucket_ticks[b]) * inv_ticks_per_us);
            last_bucket_us[b] = us;
            if (us > dom_us) {
                dom_us = us;
                dom_b = b;
            }
        }
        // Skip frame 0 warmup spikes from steady-state worst-frame tracking
        if (total_frames > 2ull) {
            if (frame_us >= 16000u) ++frames_over_16ms;
            if (frame_us >= 25000u) ++frames_over_25ms;
            if (frame_us > worst_frame_us) {
                worst_frame_us = frame_us;
                worst_bucket = dom_b;
            }
        }
        if (log_stderr && static_cast<float>(frame_us) >= threshold_ms * 1000.0f) {
            std::fprintf(
                stderr,
                "[threert_rhi:hitch] f=%llu total=%.2fms dom=%s(%.2fms) up=%.2f tex=%.2f mesh=%.2f rt=%.2f cull=%.2f main=%.2f sub=%.2f pres=%.2f free=%.2f wait=%.2f\n",
                static_cast<unsigned long long>(frame_idx),
                frame_us * 0.001,
                hitch_bucket_name(dom_b),
                dom_us * 0.001,
                last_bucket_us[kHitchUploadDrain] * 0.001,
                last_bucket_us[kHitchTexCreate] * 0.001,
                last_bucket_us[kHitchMeshUpload] * 0.001,
                last_bucket_us[kHitchRtBuild] * 0.001,
                last_bucket_us[kHitchCullEncode] * 0.001,
                last_bucket_us[kHitchMainEncode] * 0.001,
                last_bucket_us[kHitchSubmit] * 0.001,
                last_bucket_us[kHitchPresent] * 0.001,
                last_bucket_us[kHitchDeferredFree] * 0.001,
                last_bucket_us[kHitchWaitSync] * 0.001
            );
        }
    }
};

struct ScopedHitch {
    HitchTracker *tracker = nullptr;
    ScopedHitch(HitchTracker *t, uint32_t bucket) : tracker(t) {
        if (tracker && tracker->enabled) tracker->push(bucket);
    }
    ~ScopedHitch() {
        if (tracker && tracker->enabled) tracker->pop();
    }
    ScopedHitch(const ScopedHitch &) = delete;
    ScopedHitch &operator=(const ScopedHitch &) = delete;
};

} // namespace threert_rhi
