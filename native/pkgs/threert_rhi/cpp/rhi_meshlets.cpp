// Three-Rattle Native RHI — Phase 2 Unified Growable Mega-Buffers + meshoptimizer Meshlets
#include "rhi_internal.h"

#include <meshoptimizer.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace threert_rhi {

namespace {

constexpr uint32_t kMeshletCacheMagic = 0x314D5254u; // 'TRM1'
constexpr uint32_t kMeshletCacheVersion = 2u;        // v2: 96B GpuMeshletDesc + multi-level Cluster LOD DAG

struct MeshletCacheHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t mesh_kind;
    uint32_t vertex_count;
    uint32_t index_count;
    uint32_t meshlet_count;
    uint32_t mvert_count;
    uint32_t mtri_words;
    float    bound_radius;
    uint32_t lod_meta; // low 16 bits = lod_levels, high 16 bits = lod0_meshlet_count (clamped)
};
static_assert(sizeof(MeshletCacheHeader) == 40u, "MeshletCacheHeader size mismatch");

inline uint32_t expand_bits_10(uint32_t v) {
    v &= 0x3FFu;
    v = (v | (v << 16u)) & 0x030000FFu;
    v = (v | (v << 8u))  & 0x0300F00Fu;
    v = (v | (v << 4u))  & 0x030C30C3u;
    v = (v | (v << 2u))  & 0x09249249u;
    return v;
}

inline uint32_t morton_code_3d(float nx, float ny, float nz) {
    uint32_t x = static_cast<uint32_t>(std::clamp(nx, 0.0f, 1.0f) * 1023.0f);
    uint32_t y = static_cast<uint32_t>(std::clamp(ny, 0.0f, 1.0f) * 1023.0f);
    uint32_t z = static_cast<uint32_t>(std::clamp(nz, 0.0f, 1.0f) * 1023.0f);
    return (expand_bits_10(x) << 2u) | (expand_bits_10(y) << 1u) | expand_bits_10(z);
}

inline void compute_group_enclosing_sphere(
    const std::vector<GpuMeshletDesc> &all_ml,
    const std::vector<uint32_t> &indices,
    float out_center[3],
    float &out_radius)
{
    if (indices.empty()) {
        out_center[0] = out_center[1] = out_center[2] = 0.0f;
        out_radius = 1.0f;
        return;
    }
    float min_p[3] = { 1e30f, 1e30f, 1e30f };
    float max_p[3] = { -1e30f, -1e30f, -1e30f };
    for (uint32_t idx : indices) {
        const auto &m = all_ml[idx];
        for (int a = 0; a < 3; ++a) {
            min_p[a] = std::min(min_p[a], m.center[a] - m.radius);
            max_p[a] = std::max(max_p[a], m.center[a] + m.radius);
        }
    }
    for (int a = 0; a < 3; ++a) out_center[a] = 0.5f * (min_p[a] + max_p[a]);
    float r = 0.01f;
    for (uint32_t idx : indices) {
        const auto &m = all_ml[idx];
        float dx = m.center[0] - out_center[0];
        float dy = m.center[1] - out_center[1];
        float dz = m.center[2] - out_center[2];
        r = std::max(r, std::sqrt(dx * dx + dy * dy + dz * dz) + m.radius);
    }
    out_radius = std::max(r, 0.01f);
}

template <typename VertexT>
void append_meshlets_for_indices(
    const VertexT *src_verts,
    size_t vertex_count,
    const std::vector<uint32_t> &level_indices,
    uint32_t lod_level,
    float cluster_error,
    const float group_center[3],
    float group_radius,
    uint32_t total_lod0_tri_equiv,
    std::vector<uint32_t> &io_mverts,
    std::vector<uint8_t> &io_mtris,
    std::vector<GpuMeshletDesc> &io_ml,
    std::vector<uint32_t> &out_new_indices)
{
    constexpr size_t kMaxVerts = 64u;
    constexpr size_t kMaxTris  = 124u;
    constexpr float  kConeWeight = 0.25f;

    if (level_indices.size() < 3u || (level_indices.size() % 3u) != 0u) return;

    const size_t max_ml = meshopt_buildMeshletsBound(level_indices.size(), kMaxVerts, kMaxTris);
    std::vector<meshopt_Meshlet> raw_ml(max_ml);
    std::vector<unsigned int> ml_verts(max_ml * kMaxVerts);
    std::vector<unsigned char> ml_tris(max_ml * kMaxTris * 3u);

    const size_t count_ml = meshopt_buildMeshlets(
        raw_ml.data(),
        ml_verts.data(),
        ml_tris.data(),
        level_indices.data(),
        level_indices.size(),
        &src_verts[0].pos[0],
        vertex_count,
        sizeof(VertexT),
        kMaxVerts,
        kMaxTris,
        kConeWeight);
    if (count_ml == 0u) return;

    const meshopt_Meshlet &last = raw_ml[count_ml - 1u];
    const size_t used_mverts = last.vertex_offset + last.vertex_count;
    const size_t used_mtris_bytes = last.triangle_offset + ((last.triangle_count * 3u + 3u) & ~3u);

    const uint32_t base_mvert = static_cast<uint32_t>(io_mverts.size());
    // Keep triangle byte stream 4-byte aligned between appended groups
    while ((io_mtris.size() & 3u) != 0u) io_mtris.push_back(0u);
    const uint32_t base_mtri_byte = static_cast<uint32_t>(io_mtris.size());

    io_mverts.insert(io_mverts.end(), ml_verts.begin(), ml_verts.begin() + used_mverts);
    io_mtris.insert(io_mtris.end(), ml_tris.begin(), ml_tris.begin() + std::min(used_mtris_bytes, ml_tris.size()));
    while ((io_mtris.size() & 3u) != 0u) io_mtris.push_back(0u);

    uint32_t total_new_tris = 0u;
    for (size_t i = 0u; i < count_ml; ++i) total_new_tris += raw_ml[i].triangle_count;

    out_new_indices.reserve(out_new_indices.size() + count_ml);
    for (size_t i = 0u; i < count_ml; ++i) {
        const meshopt_Meshlet &m = raw_ml[i];
        meshopt_Bounds b = meshopt_computeMeshletBounds(
            &ml_verts[m.vertex_offset],
            &ml_tris[m.triangle_offset],
            m.triangle_count,
            &src_verts[0].pos[0],
            vertex_count,
            sizeof(VertexT));

        GpuMeshletDesc g = {};
        g.vertex_offset = base_mvert + m.vertex_offset;
        g.triangle_offset = base_mtri_byte + m.triangle_offset;
        g.vertex_count = m.vertex_count;
        g.triangle_count = m.triangle_count;
        g.center[0] = b.center[0];
        g.center[1] = b.center[1];
        g.center[2] = b.center[2];
        g.radius = std::max(b.radius, 0.01f);
        g.cone_axis[0] = b.cone_axis[0];
        g.cone_axis[1] = b.cone_axis[1];
        g.cone_axis[2] = b.cone_axis[2];

        uint32_t agree = 0u, valid_tris = 0u;
        for (uint32_t t = 0u; t < m.triangle_count; ++t) {
            uint32_t i0 = ml_verts[m.vertex_offset + ml_tris[m.triangle_offset + t * 3u + 0u]];
            uint32_t i1 = ml_verts[m.vertex_offset + ml_tris[m.triangle_offset + t * 3u + 1u]];
            uint32_t i2 = ml_verts[m.vertex_offset + ml_tris[m.triangle_offset + t * 3u + 2u]];
            const auto &v0 = src_verts[i0];
            const auto &v1 = src_verts[i1];
            const auto &v2 = src_verts[i2];
            float e1x = v1.pos[0] - v0.pos[0], e1y = v1.pos[1] - v0.pos[1], e1z = v1.pos[2] - v0.pos[2];
            float e2x = v2.pos[0] - v0.pos[0], e2y = v2.pos[1] - v0.pos[1], e2z = v2.pos[2] - v0.pos[2];
            float gx = e1y * e2z - e1z * e2y;
            float gy = e1z * e2x - e1x * e2z;
            float gz = e1x * e2y - e1y * e2x;
            float gl2 = gx * gx + gy * gy + gz * gz;
            if (gl2 > 1e-12f) {
                ++valid_tris;
                float nx = v0.normal[0] + v1.normal[0] + v2.normal[0];
                float ny = v0.normal[1] + v1.normal[1] + v2.normal[1];
                float nz = v0.normal[2] + v1.normal[2] + v2.normal[2];
                if (gx * nx + gy * ny + gz * nz > 0.0f) {
                    ++agree;
                }
            }
        }
        const bool ccw_consistent = (valid_tris > 0u) && (agree * 10u >= valid_tris * 9u);
        g.cone_cutoff = ccw_consistent ? b.cone_cutoff : 1.0f;

        if (lod_level == 0u) {
            g.group_center[0] = g.center[0];
            g.group_center[1] = g.center[1];
            g.group_center[2] = g.center[2];
            g.group_radius = g.radius;
            g.cluster_error = 0.0f;
            g.lod_tri_equiv = m.triangle_count;
        } else {
            g.group_center[0] = group_center[0];
            g.group_center[1] = group_center[1];
            g.group_center[2] = group_center[2];
            g.group_radius = group_radius;
            g.cluster_error = cluster_error;
            const uint32_t share = (total_new_tris > 0u)
                ? std::max<uint32_t>(m.triangle_count, static_cast<uint32_t>((static_cast<uint64_t>(total_lod0_tri_equiv) * m.triangle_count + total_new_tris / 2u) / total_new_tris))
                : m.triangle_count;
            g.lod_tri_equiv = share;
        }
        g.parent_center[0] = g.group_center[0];
        g.parent_center[1] = g.group_center[1];
        g.parent_center[2] = g.group_center[2];
        g.parent_radius = g.group_radius;
        g.parent_error = 1e30f; // Root until promoted by a parent simplification group
        g.lod_level = lod_level;

        out_new_indices.push_back(static_cast<uint32_t>(io_ml.size()));
        io_ml.push_back(g);
    }
}

template <typename VertexT>
void build_cluster_lod_dag_cpu(
    const VertexT *src_verts,
    size_t vertex_count,
    const std::vector<uint32_t> &opt_indices,
    std::vector<uint32_t> &out_mverts,
    std::vector<uint32_t> &out_mtris_words,
    std::vector<GpuMeshletDesc> &out_ml,
    uint32_t &out_lod0_count,
    uint32_t &out_lod_levels)
{
    out_mverts.clear();
    out_mtris_words.clear();
    out_ml.clear();
    out_lod0_count = 0u;
    out_lod_levels = 1u;

    std::vector<uint8_t> mtris_bytes;
    std::vector<uint32_t> cur_level;
    float zero_c[3] = { 0.0f, 0.0f, 0.0f };
    append_meshlets_for_indices(
        src_verts, vertex_count, opt_indices, 0u, 0.0f, zero_c, 1.0f,
        static_cast<uint32_t>(opt_indices.size() / 3u),
        out_mverts, mtris_bytes, out_ml, cur_level);
    out_lod0_count = static_cast<uint32_t>(cur_level.size());
    if (cur_level.empty()) return;

    // Build up to 4 coarser DAG levels (LOD1..LOD4) for meshes with >= 4 clusters using spatial Morton grouping + locked borders
    constexpr uint32_t kMaxDagLevels = 5u;
    constexpr size_t   kGroupSize    = 8u;
    std::vector<int32_t> global_to_local;
    if (cur_level.size() >= 4u) {
        global_to_local.assign(vertex_count, -1);
    }

    for (uint32_t lod = 1u; lod < kMaxDagLevels && cur_level.size() >= 4u; ++lod) {
        // Spatial Morton sort of current-level clusters so adjacent meshlets merge into contiguous watertight groups
        float bmin[3] = { 1e30f, 1e30f, 1e30f };
        float bmax[3] = { -1e30f, -1e30f, -1e30f };
        for (uint32_t idx : cur_level) {
            const auto &m = out_ml[idx];
            for (int a = 0; a < 3; ++a) {
                bmin[a] = std::min(bmin[a], m.center[a]);
                bmax[a] = std::max(bmax[a], m.center[a]);
            }
        }
        float inv_ext[3] = {
            1.0f / std::max(bmax[0] - bmin[0], 1e-4f),
            1.0f / std::max(bmax[1] - bmin[1], 1e-4f),
            1.0f / std::max(bmax[2] - bmin[2], 1e-4f)
        };
        std::vector<std::pair<uint32_t, uint32_t>> sorted;
        sorted.reserve(cur_level.size());
        for (uint32_t idx : cur_level) {
            const auto &m = out_ml[idx];
            uint32_t code = morton_code_3d(
                (m.center[0] - bmin[0]) * inv_ext[0],
                (m.center[1] - bmin[1]) * inv_ext[1],
                (m.center[2] - bmin[2]) * inv_ext[2]);
            sorted.push_back({ code, idx });
        }
        std::sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) {
            return a.first < b.first;
        });

        std::vector<uint32_t> next_level;
        std::vector<uint32_t> grp_members;
        std::vector<uint32_t> local_to_global;
        std::vector<float>    local_pos;
        std::vector<uint32_t> local_tris;
        std::vector<uint32_t> simp_local;
        std::vector<uint32_t> simp_global;

        const size_t total_cur = sorted.size();
        for (size_t gs = 0u; gs < total_cur; ) {
            size_t ge = std::min(gs + kGroupSize, total_cur);
            // Avoid tiny 1-cluster trailing remainder by absorbing it into the previous/current group
            if (total_cur - ge > 0u && total_cur - ge < 3u) {
                ge = total_cur;
            }
            grp_members.clear();
            for (size_t k = gs; k < ge; ++k) grp_members.push_back(sorted[k].second);
            gs = ge;
            if (grp_members.size() < 2u) continue;

            local_to_global.clear();
            local_pos.clear();
            local_tris.clear();
            float max_child_err = 0.0f;
            uint32_t grp_lod0_equiv = 0u;

            for (uint32_t midx : grp_members) {
                const auto &m = out_ml[midx];
                max_child_err = std::max(max_child_err, m.cluster_error);
                grp_lod0_equiv += m.lod_tri_equiv;
                for (uint32_t t = 0u; t < m.triangle_count; ++t) {
                    const uint32_t tb = m.triangle_offset + t * 3u;
                    for (uint32_t c = 0u; c < 3u; ++c) {
                        const uint32_t gv = out_mverts[m.vertex_offset + mtris_bytes[tb + c]];
                        if (gv >= vertex_count) continue;
                        int32_t lv = global_to_local[gv];
                        if (lv < 0) {
                            lv = static_cast<int32_t>(local_to_global.size());
                            global_to_local[gv] = lv;
                            local_to_global.push_back(gv);
                            local_pos.push_back(src_verts[gv].pos[0]);
                            local_pos.push_back(src_verts[gv].pos[1]);
                            local_pos.push_back(src_verts[gv].pos[2]);
                        }
                        local_tris.push_back(static_cast<uint32_t>(lv));
                    }
                }
            }
            // Reset sparse global->local entries cleanly in O(local_vcount)
            for (uint32_t gv : local_to_global) global_to_local[gv] = -1;

            const size_t src_idx_cnt = local_tris.size();
            const size_t local_vcount = local_to_global.size();
            if (src_idx_cnt < 18u || (src_idx_cnt % 3u) != 0u || local_vcount < 4u) continue;

            const size_t target_idx_cnt = std::max<size_t>(12u, ((src_idx_cnt / 6u) * 3u)); // ~50% triangle reduction
            simp_local.resize(src_idx_cnt);
            float rel_err = 0.0f;
            const bool is_whole_mesh = (grp_members.size() == total_cur);
            const unsigned int simp_opts = is_whole_mesh ? 0u : static_cast<unsigned>(meshopt_SimplifyLockBorder);
            const size_t out_idx_cnt = meshopt_simplify(
                simp_local.data(),
                local_tris.data(),
                src_idx_cnt,
                local_pos.data(),
                local_vcount,
                sizeof(float) * 3u,
                target_idx_cnt,
                0.25f,
                simp_opts,
                &rel_err);

            // Accept parent level only when it achieved meaningful reduction (>= 20% fewer triangles)
            if (out_idx_cnt < 3u || (out_idx_cnt % 3u) != 0u || out_idx_cnt * 10u > src_idx_cnt * 8u) {
                continue;
            }

            float grp_center[3] = {};
            float grp_radius = 1.0f;
            compute_group_enclosing_sphere(out_ml, grp_members, grp_center, grp_radius);

            const float pos_scale = std::max(meshopt_simplifyScale(local_pos.data(), local_vcount, sizeof(float) * 3u), 0.01f);
            const float abs_err = std::isfinite(rel_err) ? (rel_err * pos_scale) : (grp_radius * 0.05f);
            // Strictly monotonic error guarantee: parent_error > max_child_error on every edge!
            const float min_step = std::max(grp_radius * (0.006f * static_cast<float>(lod)), 0.002f);
            const float grp_err = std::max(max_child_err * 1.15f + 1e-4f, max_child_err + std::max(abs_err, min_step));

            simp_global.resize(out_idx_cnt);
            for (size_t i = 0u; i < out_idx_cnt; ++i) {
                simp_global[i] = local_to_global[simp_local[i]];
            }

            std::vector<uint32_t> parent_ml;
            append_meshlets_for_indices(
                src_verts, vertex_count, simp_global, lod, grp_err, grp_center, grp_radius,
                grp_lod0_equiv, out_mverts, mtris_bytes, out_ml, parent_ml);

            if (!parent_ml.empty()) {
                // Stamp BIT-EXACT parent sphere & parent_error on every child in this group so DAG cuts are 100% crack-free!
                for (uint32_t cidx : grp_members) {
                    auto &c = out_ml[cidx];
                    c.parent_center[0] = grp_center[0];
                    c.parent_center[1] = grp_center[1];
                    c.parent_center[2] = grp_center[2];
                    c.parent_radius    = grp_radius;
                    c.parent_error     = grp_err;
                }
                next_level.insert(next_level.end(), parent_ml.begin(), parent_ml.end());
            }
        }

        if (next_level.empty()) break;
        out_lod_levels = lod + 1u;
        cur_level.swap(next_level);
    }

    const size_t used_words = (mtris_bytes.size() + 3u) / 4u;
    out_mtris_words.assign(used_words, 0u);
    if (!mtris_bytes.empty()) {
        std::memcpy(out_mtris_words.data(), mtris_bytes.data(), mtris_bytes.size());
    }
}

inline uint64_t fnv1a_hash_bytes(uint64_t h, const void *data, size_t len) {
    const auto *p = reinterpret_cast<const uint8_t *>(data);
    for (size_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x00000100000001b3ull;
    }
    return h;
}

inline std::filesystem::path meshlet_cache_path(const std::string &dir, uint64_t hash) {
    char hex[32];
    std::snprintf(hex, sizeof(hex), "%016llx.trmesh", static_cast<unsigned long long>(hash));
    return std::filesystem::path(dir) / hex;
}

// Background async disk writer for persistent binary meshlet cache (zero main-thread I/O stall!)
class AsyncMeshletDiskWriter {
public:
    struct Job {
        std::filesystem::path path;
        std::vector<uint8_t> bytes;
        std::shared_ptr<std::atomic<uint32_t>> write_counter;
    };

    void acquire() {
        std::lock_guard<std::mutex> lock(lifetime_mu_);
        ++contexts_;
    }

    void release() {
        // Serialize the last join against a concurrent create. The worker only needs mu_.
        std::lock_guard<std::mutex> lock(lifetime_mu_);
        if (--contexts_ == 0u) stop();
    }

    void enqueue(std::filesystem::path p, std::vector<uint8_t> data, const std::shared_ptr<std::atomic<uint32_t>> &counter) {
        std::lock_guard<std::mutex> lk(mu_);
        if (stopped_ || queue_.size() >= 2048u) return;
        if (!started_) {
            started_ = true;
            thread_ = std::thread([this]() { run(); });
        }
        queue_.push_back({ std::move(p), std::move(data), counter });
        cv_.notify_one();
    }

    void stop() {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) return;
            stopped_ = true;
            cv_.notify_all();
            to_join = std::move(thread_);
            started_ = false;
        }
        if (to_join.joinable()) to_join.join();
        {
            std::lock_guard<std::mutex> lk(mu_);
            stopped_ = false;
        }
    }

    ~AsyncMeshletDiskWriter() { stop(); }

private:
    void run() {
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stopped_ || !queue_.empty(); });
                if (stopped_ && queue_.empty()) break;
                job = std::move(queue_.front());
                queue_.pop_front();
            }
            try {
                std::error_code ec;
                std::filesystem::create_directories(job.path.parent_path(), ec);
                auto tmp = job.path;
                tmp += ".tmp";
                std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
                if (ofs.good()) {
                    ofs.write(reinterpret_cast<const char *>(job.bytes.data()), static_cast<std::streamsize>(job.bytes.size()));
                    ofs.close();
                    if (ofs.good()) {
                        std::filesystem::rename(tmp, job.path, ec);
                        if (ec) {
                            std::filesystem::remove(job.path, ec);
                            std::filesystem::rename(tmp, job.path, ec);
                        }
                        if (!ec && job.write_counter) {
                            job.write_counter->fetch_add(1u, std::memory_order_relaxed);
                        }
                    } else {
                        std::filesystem::remove(tmp, ec);
                    }
                }
            } catch (...) {
            }
        }
    }

    std::mutex lifetime_mu_;
    size_t contexts_ = 0u;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Job> queue_;
    std::thread thread_;
    bool started_ = false;
    bool stopped_ = false;
};

AsyncMeshletDiskWriter &meshlet_disk_writer() {
    static AsyncMeshletDiskWriter w;
    return w;
}

bool ensure_mega_capacity(RhiContext &ctx, GrowableMegaBuffer &mb, uint32_t needed_count) {
    if (needed_count <= mb.capacity && mb.buf) return true;
    // Flush any pending batched writes before reallocating & copying the mega-buffer.
    flush_upload_batch(ctx);

    // Keep StructuredBuffer SRV byte sizes strictly below D3D12's 2 GiB / 2^27 element cliff.
    constexpr uint64_t kMaxMegaBytes = 1024ull * 1024ull * 1024ull; // 1 GiB safety ceiling per mega-buffer
    const uint32_t max_elems = static_cast<uint32_t>(kMaxMegaBytes / std::max<uint32_t>(mb.stride, 1u));
    if (needed_count > max_elems) {
        std::fprintf(stderr, "[threert_rhi][mega] %s hit 1 GiB ceiling (needed=%u max=%u stride=%u)\n",
            mb.debug_name ? mb.debug_name : "MegaBuf", needed_count, max_elems, mb.stride);
        return false;
    }

    uint64_t new_cap64 = std::max<uint64_t>(mb.capacity ? mb.capacity : 1024ull, 1024ull);
    while (new_cap64 < needed_count) {
        new_cap64 *= 2ull;
    }
    const uint32_t new_cap = static_cast<uint32_t>(std::min<uint64_t>(new_cap64, max_elems));

    nvrhi::BufferDesc bd;
    bd.byteSize = static_cast<uint64_t>(new_cap) * mb.stride;
    bd.structStride = mb.is_structured ? mb.stride : 0u;
    bd.isVertexBuffer = mb.is_vertex;
    bd.isIndexBuffer = mb.is_index;
    const bool rt_input = (mb.is_vertex || mb.is_index) && (ctx.caps.raytracing_tier >= 10u);
    bd.isAccelStructBuildInput = rt_input;
    bd.canHaveRawViews = false;
    // Allow simultaneous Vertex/Index + ShaderResource + AccelStructBuildInput reading
    nvrhi::ResourceStates state = nvrhi::ResourceStates::ShaderResource;
    if (mb.is_vertex) state = state | nvrhi::ResourceStates::VertexBuffer;
    if (mb.is_index)  state = state | nvrhi::ResourceStates::IndexBuffer;
    if (rt_input)     state = state | nvrhi::ResourceStates::AccelStructBuildInput;
    bd.initialState = state;
    bd.keepInitialState = true;
    bd.debugName = mb.debug_name;

    auto new_buf = ctx.device->createBuffer(bd);
    if (!new_buf) return false;

    if (mb.buf && mb.count > 0u) {
        ScopedHitch _h(&ctx.scene->hitch, kHitchMeshUpload);
        auto &cmd = ctx.scene->upload_cmd;
        cmd->open();
        cmd->copyBuffer(new_buf, 0u, mb.buf, 0u, static_cast<uint64_t>(mb.count) * mb.stride);
        cmd->close();
        ctx.device->executeCommandList(cmd);
        if (ctx.has_frame_fence()) {
            DeferredReleaseEntry dre;
            dre.fence_value = next_retire_fence(ctx);
            dre.buf = std::move(mb.buf);
            ctx.scene->deferred_release.enqueue(std::move(dre));
            ++ctx.scene->deferred_release.wait_for_idle_avoided;
        } else {
            ctx.device->waitForIdle();
            ctx.device->runGarbageCollection();
        }
    }

    mb.buf = new_buf;
    mb.capacity = new_cap;
    ctx.scene->meshlet_bs_dirty = true;
    if (mb.is_vertex || mb.is_index) {
        ctx.scene->rt_blas_all_dirty = true;
    }
    return true;
}

bool write_mega_slice_or_append(
    RhiContext &ctx,
    GrowableMegaBuffer &mb,
    const void *data,
    uint32_t elem_count,
    bool can_reuse,
    uint32_t &io_offset,
    uint32_t &io_alloc_cap)
{
    if (elem_count == 0u) {
        if (!can_reuse) {
            io_offset = mb.count;
            io_alloc_cap = 0u;
        }
        return true;
    }
    // Fast path 1: overwrite the mesh slot's existing mega-buffer slice in-place (ZERO VRAM growth!)
    if (can_reuse && io_alloc_cap >= elem_count && mb.buf &&
        static_cast<uint64_t>(io_offset) + elem_count <= mb.capacity)
    {
        auto *cmd = begin_upload_cmd(ctx);
        cmd->writeBuffer(mb.buf, data, static_cast<uint64_t>(elem_count) * mb.stride, static_cast<uint64_t>(io_offset) * mb.stride);
        end_upload_cmd(ctx);
        return true;
    }
    // Fast path 2: slot is currently at the tail of the mega-buffer -> rewind cursor before re-appending!
    if (can_reuse && io_alloc_cap > 0u && (io_offset + io_alloc_cap) == mb.count) {
        mb.count = io_offset;
    }
    // Reserve +25% growth headroom for dynamic re-uploaded meshes (e.g. crater/relief patches) so they stay in-place!
    uint32_t reserve_count = elem_count;
    if (can_reuse) {
        uint64_t grown = static_cast<uint64_t>(elem_count) + (static_cast<uint64_t>(elem_count) >> 2u);
        grown = (grown + 63ull) & ~63ull;
        constexpr uint64_t kMaxSingleReserve = 32ull * 1024ull * 1024ull;
        reserve_count = static_cast<uint32_t>(std::min<uint64_t>(grown, kMaxSingleReserve));
        if (reserve_count < elem_count) reserve_count = elem_count;
    }
    const uint32_t needed = mb.count + reserve_count;
    if (!ensure_mega_capacity(ctx, mb, needed)) return false;

    const uint32_t out_offset = mb.count;
    auto *cmd = begin_upload_cmd(ctx);
    cmd->writeBuffer(mb.buf, data, static_cast<uint64_t>(elem_count) * mb.stride, static_cast<uint64_t>(out_offset) * mb.stride);
    end_upload_cmd(ctx);

    mb.count = needed;
    io_offset = out_offset;
    io_alloc_cap = reserve_count;
    return true;
}

template <typename VertexT>
uint32_t upload_mesh_mega_impl(
    RhiContext &ctx,
    GrowableMegaBuffer &vb_mega,
    uint32_t slot,
    uint32_t mesh_kind,
    uint32_t skin_slot,
    float bound_radius_override,
    const VertexT *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count,
    bool build_meshlets)
{
    if (!ctx.scene || slot >= TR_RHI_MAX_MESHES || !vertices || !indices || vertex_count == 0u || index_count == 0u) {
        return 0u;
    }
    if (mesh_kind == 1u && skin_slot >= TR_RHI_MAX_SKIN_SLOTS) return 0u;

    auto &sc = *ctx.scene;
    if (slot >= sc.meshes.size()) {
        sc.meshes.resize(slot + 1u);
    }

    // 1. Check persistent binary meshlet disk cache BEFORE CPU meshoptimizer build (warm loads skip all CPU baking!)
    const bool use_disk_cache =
        build_meshlets &&
        (sc.phase5_cfg.meshlet_cache_enabled != 0u) &&
        !sc.meshlet_cache_dir.empty() &&
        index_count >= 120u &&
        (index_count % 3u) == 0u;
    uint64_t content_hash = 0ull;
    bool cache_hit = false;
    std::vector<uint32_t> opt_indices;
    std::vector<uint32_t> cached_ml_verts;
    std::vector<uint32_t> cached_mtri_words;
    std::vector<GpuMeshletDesc> cached_gpu_ml;
    uint32_t cached_lod0_count = 0u;
    uint32_t cached_lod_levels = 1u;
    float radius = 1.0f;

    if (use_disk_cache) {
        uint64_t h = 0xcbf29ce484222325ull;
        uint32_t hdr_key[4] = { mesh_kind, static_cast<uint32_t>(vertex_count), static_cast<uint32_t>(index_count), static_cast<uint32_t>(sizeof(VertexT)) };
        h = fnv1a_hash_bytes(h, hdr_key, sizeof(hdr_key));
        h = fnv1a_hash_bytes(h, vertices, vertex_count * sizeof(VertexT));
        h = fnv1a_hash_bytes(h, indices, index_count * sizeof(uint32_t));
        content_hash = h;

        try {
            auto cp = meshlet_cache_path(sc.meshlet_cache_dir, content_hash);
            std::ifstream ifs(cp, std::ios::binary);
            if (ifs.good()) {
                MeshletCacheHeader ch = {};
                ifs.read(reinterpret_cast<char *>(&ch), sizeof(ch));
                if (ifs.good() &&
                    ch.magic == kMeshletCacheMagic &&
                    ch.version == kMeshletCacheVersion &&
                    ch.mesh_kind == mesh_kind &&
                    ch.vertex_count == vertex_count &&
                    ch.index_count == index_count &&
                    ch.meshlet_count > 0u && ch.meshlet_count <= 262144u &&
                    ch.mvert_count <= 16777216u && ch.mtri_words <= 16777216u)
                {
                    opt_indices.resize(ch.index_count);
                    cached_ml_verts.resize(ch.mvert_count);
                    cached_mtri_words.resize(ch.mtri_words);
                    cached_gpu_ml.resize(ch.meshlet_count);
                    ifs.read(reinterpret_cast<char *>(opt_indices.data()), static_cast<std::streamsize>(ch.index_count * sizeof(uint32_t)));
                    ifs.read(reinterpret_cast<char *>(cached_ml_verts.data()), static_cast<std::streamsize>(ch.mvert_count * sizeof(uint32_t)));
                    ifs.read(reinterpret_cast<char *>(cached_mtri_words.data()), static_cast<std::streamsize>(ch.mtri_words * sizeof(uint32_t)));
                    ifs.read(reinterpret_cast<char *>(cached_gpu_ml.data()), static_cast<std::streamsize>(ch.meshlet_count * sizeof(GpuMeshletDesc)));
                    if (ifs.good()) {
                        radius = (bound_radius_override > 0.0f && std::isfinite(bound_radius_override))
                            ? bound_radius_override
                            : std::max(ch.bound_radius, 1.0f);
                        cached_lod_levels = std::max<uint32_t>(1u, ch.lod_meta & 0xFFFFu);
                        cached_lod0_count = (ch.lod_meta >> 16u) & 0xFFFFu;
                        if (cached_lod0_count == 0u || cached_lod0_count > ch.meshlet_count) {
                            cached_lod0_count = ch.meshlet_count;
                        }
                        cache_hit = true;
                        sc.meshlet_cache_hits.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            }
        } catch (...) {
            cache_hit = false;
        }
        if (!cache_hit) {
            sc.meshlet_cache_misses.fetch_add(1u, std::memory_order_relaxed);
        }
    }

    // Sanitize any non-finite positions so DXR BLAS builds never receive NaN/Inf
    bool any_bad_vert = false;
    float max_r2 = 0.0f;
    if (!cache_hit) {
        for (size_t i = 0u; i < vertex_count; ++i) {
            float px = vertices[i].pos[0];
            float py = vertices[i].pos[1];
            float pz = vertices[i].pos[2];
            if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz) ||
                std::fabs(px) > 1e5f || std::fabs(py) > 1e5f || std::fabs(pz) > 1e5f) {
                any_bad_vert = true;
                continue;
            }
            float r2 = px * px + py * py + pz * pz;
            if (r2 > max_r2) max_r2 = r2;
        }
    }
    std::vector<VertexT> clean_verts;
    const VertexT *src_verts = vertices;
    if (any_bad_vert) {
        clean_verts.assign(vertices, vertices + vertex_count);
        for (size_t i = 0u; i < vertex_count; ++i) {
            for (int c = 0; c < 3; ++c) {
                float v = clean_verts[i].pos[c];
                if (!std::isfinite(v) || std::fabs(v) > 1e5f) clean_verts[i].pos[c] = 0.0f;
            }
        }
        src_verts = clean_verts.data();
    }
    if (!cache_hit) {
        radius = (bound_radius_override > 0.0f && std::isfinite(bound_radius_override))
            ? bound_radius_override
            : std::max(std::sqrt(max_r2) * 1.05f, 1.0f);

        // 2. Clamp out-of-bounds indices & optimize triangle index buffer for post-transform vertex cache via meshoptimizer
        std::vector<uint32_t> safe_indices(index_count);
        const uint32_t vcount_u32 = static_cast<uint32_t>(vertex_count);
        for (size_t i = 0u; i < index_count; ++i) {
            safe_indices[i] = (indices[i] < vcount_u32) ? indices[i] : 0u;
        }
        opt_indices.resize(index_count);
        if (index_count >= 3u && (index_count % 3u) == 0u) {
            meshopt_optimizeVertexCache(opt_indices.data(), safe_indices.data(), index_count, vertex_count);
        } else {
            std::memcpy(opt_indices.data(), safe_indices.data(), index_count * sizeof(uint32_t));
        }
    }

    // 3. Reuse existing slot allocation in-place when possible, else append into unified growable mega-buffers
    auto &prev_ms = sc.meshes[slot];
    const bool reuse_vb = prev_ms.loaded && (prev_ms.mesh_kind == mesh_kind);
    const bool reuse_ib = prev_ms.loaded;
    uint32_t base_vertex = reuse_vb ? prev_ms.base_vertex : 0u;
    uint32_t alloc_vcap  = reuse_vb ? prev_ms.alloc_vertex_cap : 0u;
    uint32_t first_index = reuse_ib ? prev_ms.first_index : 0u;
    uint32_t alloc_icap  = reuse_ib ? prev_ms.alloc_index_cap : 0u;
    if (!write_mega_slice_or_append(ctx, vb_mega, src_verts, static_cast<uint32_t>(vertex_count), reuse_vb, base_vertex, alloc_vcap)) return 0u;
    if (!write_mega_slice_or_append(ctx, sc.mega_ib, opt_indices.data(), static_cast<uint32_t>(index_count), reuse_ib, first_index, alloc_icap)) return 0u;

    // 4. Upload prebaked cached meshlets OR build via meshoptimizer & asynchronously persist to disk cache
    const bool reuse_ml = prev_ms.loaded && (prev_ms.alloc_meshlet_cap > 0u);
    uint32_t first_meshlet = reuse_ml ? prev_ms.first_meshlet : 0u;
    uint32_t alloc_ml_cap  = reuse_ml ? prev_ms.alloc_meshlet_cap : 0u;
    uint32_t mvert_base    = reuse_ml ? prev_ms.alloc_mvert_base : 0u;
    uint32_t mvert_cap     = reuse_ml ? prev_ms.alloc_mvert_cap : 0u;
    uint32_t mtri_word_base = reuse_ml ? prev_ms.alloc_mtri_base : 0u;
    uint32_t mtri_word_cap  = reuse_ml ? prev_ms.alloc_mtri_cap : 0u;
    uint32_t meshlet_count = 0u;
    uint32_t lod0_meshlet_count = 0u;
    uint32_t lod_levels = 1u;

    if (cache_hit && !cached_gpu_ml.empty()) {
        if (write_mega_slice_or_append(ctx, sc.mega_meshlet_verts, cached_ml_verts.data(), static_cast<uint32_t>(cached_ml_verts.size()), reuse_ml, mvert_base, mvert_cap) &&
            write_mega_slice_or_append(ctx, sc.mega_meshlet_tris, cached_mtri_words.data(), static_cast<uint32_t>(cached_mtri_words.size()), reuse_ml, mtri_word_base, mtri_word_cap))
        {
            // Relocate relative offsets stored on disk into current mega-buffer slices
            for (auto &g : cached_gpu_ml) {
                g.vertex_offset += mvert_base;
                g.triangle_offset += mtri_word_base * 4u;
            }
            if (write_mega_slice_or_append(ctx, sc.mega_meshlets, cached_gpu_ml.data(), static_cast<uint32_t>(cached_gpu_ml.size()), reuse_ml, first_meshlet, alloc_ml_cap)) {
                meshlet_count = static_cast<uint32_t>(cached_gpu_ml.size());
                lod0_meshlet_count = cached_lod0_count;
                lod_levels = cached_lod_levels;
            }
        }
    } else if (build_meshlets && index_count >= 3u && (index_count % 3u) == 0u) {
        std::vector<uint32_t> ml_verts_dag;
        std::vector<uint32_t> mtris_words_dag;
        std::vector<GpuMeshletDesc> disk_ml;
        build_cluster_lod_dag_cpu(
            src_verts, vertex_count, opt_indices,
            ml_verts_dag, mtris_words_dag, disk_ml,
            lod0_meshlet_count, lod_levels);

        if (!disk_ml.empty()) {
            const size_t used_mverts = ml_verts_dag.size();
            const size_t used_mtris_words = mtris_words_dag.size();
            if (write_mega_slice_or_append(ctx, sc.mega_meshlet_verts, ml_verts_dag.data(), static_cast<uint32_t>(used_mverts), reuse_ml, mvert_base, mvert_cap) &&
                write_mega_slice_or_append(ctx, sc.mega_meshlet_tris, mtris_words_dag.data(), static_cast<uint32_t>(used_mtris_words), reuse_ml, mtri_word_base, mtri_word_cap))
            {
                std::vector<GpuMeshletDesc> gpu_ml = disk_ml;
                for (auto &g : gpu_ml) {
                    g.vertex_offset += mvert_base;
                    g.triangle_offset += mtri_word_base * 4u;
                }
                if (write_mega_slice_or_append(ctx, sc.mega_meshlets, gpu_ml.data(), static_cast<uint32_t>(gpu_ml.size()), reuse_ml, first_meshlet, alloc_ml_cap)) {
                    meshlet_count = static_cast<uint32_t>(gpu_ml.size());
                    if (use_disk_cache && content_hash != 0ull) {
                        MeshletCacheHeader ch = {};
                        ch.magic = kMeshletCacheMagic;
                        ch.version = kMeshletCacheVersion;
                        ch.mesh_kind = mesh_kind;
                        ch.vertex_count = static_cast<uint32_t>(vertex_count);
                        ch.index_count = static_cast<uint32_t>(index_count);
                        ch.meshlet_count = meshlet_count;
                        ch.mvert_count = static_cast<uint32_t>(used_mverts);
                        ch.mtri_words = static_cast<uint32_t>(used_mtris_words);
                        ch.bound_radius = radius;
                        ch.lod_meta = (lod_levels & 0xFFFFu) | ((std::min<uint32_t>(lod0_meshlet_count, 65535u)) << 16u);
                        const size_t total_bytes = sizeof(ch)
                            + opt_indices.size() * sizeof(uint32_t)
                            + used_mverts * sizeof(uint32_t)
                            + used_mtris_words * sizeof(uint32_t)
                            + disk_ml.size() * sizeof(GpuMeshletDesc);
                        std::vector<uint8_t> blob(total_bytes);
                        size_t p = 0u;
                        auto append_raw = [&](const void *src, size_t n) {
                            if (n > 0u) { std::memcpy(blob.data() + p, src, n); p += n; }
                        };
                        append_raw(&ch, sizeof(ch));
                        append_raw(opt_indices.data(), opt_indices.size() * sizeof(uint32_t));
                        append_raw(ml_verts_dag.data(), used_mverts * sizeof(uint32_t));
                        append_raw(mtris_words_dag.data(), used_mtris_words * sizeof(uint32_t));
                        append_raw(disk_ml.data(), disk_ml.size() * sizeof(GpuMeshletDesc));
                        meshlet_disk_writer().enqueue(meshlet_cache_path(sc.meshlet_cache_dir, content_hash), std::move(blob), sc.meshlet_cache_writes);
                    }
                }
            }
        }
    }

    auto &ms = sc.meshes[slot];
    const bool prev_had_dag = ms.loaded && (ms.lod_levels > 1u);
    const uint32_t prev_clusters = ms.loaded ? ms.meshlet_count : 0u;
    if (!ms.loaded) {
        ++sc.mesh_slots_used;
    }
    if (prev_had_dag && sc.lod_dag_meshes > 0u) --sc.lod_dag_meshes;
    if (sc.lod_dag_total_clusters >= prev_clusters) sc.lod_dag_total_clusters -= prev_clusters;
    if (lod_levels > 1u) ++sc.lod_dag_meshes;
    sc.lod_dag_total_clusters += meshlet_count;

    ms.base_vertex = base_vertex;
    ms.first_index = first_index;
    ms.vertex_count = static_cast<uint32_t>(vertex_count);
    ms.index_count = static_cast<uint32_t>(index_count);
    ms.first_meshlet = first_meshlet;
    ms.meshlet_count = meshlet_count;
    ms.lod0_meshlet_count = lod0_meshlet_count;
    ms.lod_levels = lod_levels;
    ms.alloc_vertex_cap = alloc_vcap;
    ms.alloc_index_cap = alloc_icap;
    ms.alloc_meshlet_cap = alloc_ml_cap;
    ms.alloc_mvert_base = mvert_base;
    ms.alloc_mvert_cap = mvert_cap;
    ms.alloc_mtri_base = mtri_word_base;
    ms.alloc_mtri_cap = mtri_word_cap;
    ms.mesh_kind = mesh_kind;
    ms.skin_slot = skin_slot;
    ms.bound_radius = radius;
    ms.loaded = true;
    ++sc.mesh_meta_epoch;
    rt_mark_mesh_blas_dirty(ctx, slot);
    return 1u;
}

} // namespace

bool init_mega_mesh_system(RhiContext &ctx) {
    auto &sc = *ctx.scene;
    sc.mega_vb_rigid      = { nullptr, sizeof(TrRhiVertex),        0u, 0u, true,  false, true, "MegaVB_Rigid" };
    sc.mega_vb_skinned    = { nullptr, sizeof(TrRhiSkinnedVertex), 0u, 0u, true,  false, true, "MegaVB_Skinned" };
    sc.mega_vb_pbr        = { nullptr, sizeof(TrRhiPbrVertex),     0u, 0u, true,  false, true, "MegaVB_Pbr" };
    sc.mega_ib            = { nullptr, sizeof(uint32_t),           0u, 0u, false, true,  true, "MegaIB" };
    sc.mega_meshlets      = { nullptr, sizeof(GpuMeshletDesc),     0u, 0u, false, false, true, "MegaMeshlets" };
    sc.mega_meshlet_verts = { nullptr, sizeof(uint32_t),           0u, 0u, false, false, true, "MegaMeshletVerts" };
    sc.mega_meshlet_tris  = { nullptr, sizeof(uint32_t),           0u, 0u, false, false, true, "MegaMeshletTris" };

    // Pre-allocate sensible initial capacities so startup uploads avoid redundant copies
    if (!ensure_mega_capacity(ctx, sc.mega_vb_rigid,      65536u)) return false;
    if (!ensure_mega_capacity(ctx, sc.mega_vb_skinned,    32768u)) return false;
    if (!ensure_mega_capacity(ctx, sc.mega_vb_pbr,       262144u)) return false;
    if (!ensure_mega_capacity(ctx, sc.mega_ib,          1048576u)) return false;
    if (!ensure_mega_capacity(ctx, sc.mega_meshlets,      65536u)) return false;
    if (!ensure_mega_capacity(ctx, sc.mega_meshlet_verts,1048576u)) return false;
    if (!ensure_mega_capacity(ctx, sc.mega_meshlet_tris, 1048576u)) return false;

    // Phase 6.1: GPU Cluster LOD emission counter buffer + 2-slot non-blocking staging readback
    {
        nvrhi::BufferDesc lbd;
        lbd.byteSize = 16u; // 4 x uint32: [lod0_emitted, coarse_emitted, tris_emitted, tris_lod0_equiv]
        lbd.structStride = 4u;
        lbd.canHaveUAVs = true;
        lbd.enableAutomaticStateTracking(nvrhi::ResourceStates::UnorderedAccess);
        lbd.debugName = "Phase6_LodStatsUAV";
        sc.lod_stats_buf = ctx.device->createBuffer(lbd);
        if (!sc.lod_stats_buf) return false;

        nvrhi::BufferDesc sbd;
        sbd.byteSize = 16u;
        sbd.cpuAccess = nvrhi::CpuAccessMode::Read;
        sbd.enableAutomaticStateTracking(nvrhi::ResourceStates::CopyDest);
        sbd.debugName = "Phase6_LodStatsStaging";
        for (int s = 0; s < 2; ++s) {
            sc.lod_stats_staging[s] = ctx.device->createBuffer(sbd);
            sc.lod_stats_event[s] = ctx.device->createEventQuery();
            sc.lod_stats_in_flight[s] = false;
            if (!sc.lod_stats_staging[s] || !sc.lod_stats_event[s]) return false;
        }
        sc.lod_stats_write_idx = 0u;
        sc.lod_stats_pending_slot = -1;
    }

    sc.mesh_slots_used = 0u;
    sc.lod_dag_meshes = 0u;
    sc.lod_dag_total_clusters = 0u;
    sc.meshlet_bs_dirty = true;
    ++sc.mesh_meta_epoch;
    return true;
}

bool rebuild_meshlet_geom_binding_set(RhiContext &ctx) {
    auto &sc = *ctx.scene;
    if (!sc.bl_meshlet_geom) return true;
    if (!sc.mega_vb_rigid.buf || !sc.mega_vb_pbr.buf || !sc.mega_meshlets.buf ||
        !sc.mega_meshlet_verts.buf || !sc.mega_meshlet_tris.buf || !sc.cull_mesh_meta_buf ||
        !sc.hiz_tex || !sc.lod_stats_buf) {
        return false;
    }

    auto bsd = nvrhi::BindingSetDesc()
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(0u, sc.mega_vb_rigid.buf))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(1u, sc.mega_vb_pbr.buf))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(2u, sc.mega_meshlets.buf))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(3u, sc.mega_meshlet_verts.buf))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(4u, sc.mega_meshlet_tris.buf))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_SRV(5u, sc.cull_mesh_meta_buf))
        .addItem(nvrhi::BindingSetItem::Texture_SRV(6u, sc.hiz_tex))
        .addItem(nvrhi::BindingSetItem::StructuredBuffer_UAV(0u, sc.lod_stats_buf));

    sc.bs_meshlet_geom = ctx.device->createBindingSet(bsd, sc.bl_meshlet_geom);
    if (!sc.bs_meshlet_geom) return false;
    sc.meshlet_bs_dirty = false;
    return true;
}

uint32_t upload_mesh_to_mega_rigid(
    RhiContext &ctx,
    uint32_t slot,
    const TrRhiVertex *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count)
{
    uint32_t ok = upload_mesh_mega_impl(ctx, ctx.scene->mega_vb_rigid, slot, 0u, 0u, 0.0f, vertices, vertex_count, indices, index_count, true);
    if (ok && vertices && indices && vertex_count <= 24000u && index_count <= 96000u) {
        auto &sc = *ctx.scene;
        constexpr size_t kMaxCacheBytes = 64u * 1024u * 1024u;
        const size_t need_bytes = vertex_count * sizeof(TrRhiPbrVertex) + index_count * sizeof(uint32_t);
        auto old = sc.mesh_cpu_cache.find(slot);
        if (old != sc.mesh_cpu_cache.end()) {
            if (sc.mesh_cpu_cache_bytes >= old->second.byte_size) sc.mesh_cpu_cache_bytes -= old->second.byte_size;
            sc.mesh_cpu_cache.erase(old);
        }
        if (sc.mesh_cpu_cache_bytes + need_bytes <= kMaxCacheBytes) {
            MeshCpuCacheEntry e;
            e.verts.resize(vertex_count);
            for (size_t i = 0u; i < vertex_count; ++i) {
                TrRhiPbrVertex pv = {};
                pv.pos[0] = vertices[i].pos[0]; pv.pos[1] = vertices[i].pos[1]; pv.pos[2] = vertices[i].pos[2];
                pv.normal[0] = vertices[i].normal[0]; pv.normal[1] = vertices[i].normal[1]; pv.normal[2] = vertices[i].normal[2];
                pv.uv[0] = vertices[i].uv[0]; pv.uv[1] = vertices[i].uv[1];
                pv.uv2[0] = vertices[i].uv[0]; pv.uv2[1] = vertices[i].uv[1];
                pv.color = 0xFFFFFFFFu;
                e.verts[i] = pv;
            }
            e.indices.assign(indices, indices + index_count);
            e.byte_size = need_bytes;
            sc.mesh_cpu_cache_bytes += need_bytes;
            sc.mesh_cpu_cache[slot] = std::move(e);
        }
    }
    return ok;
}

uint32_t upload_mesh_to_mega_skinned(
    RhiContext &ctx,
    uint32_t slot,
    uint32_t skin_slot,
    float bound_radius,
    const TrRhiSkinnedVertex *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count)
{
    uint32_t ok = upload_mesh_mega_impl(ctx, ctx.scene->mega_vb_skinned, slot, 1u, skin_slot, bound_radius, vertices, vertex_count, indices, index_count, false);
    if (ok && vertices && indices && vertex_count <= 24000u && index_count <= 96000u) {
        auto &sc = *ctx.scene;
        constexpr size_t kMaxCacheBytes = 64u * 1024u * 1024u;
        const size_t need_bytes = vertex_count * sizeof(TrRhiPbrVertex) + index_count * sizeof(uint32_t);
        auto old = sc.mesh_cpu_cache.find(slot);
        if (old != sc.mesh_cpu_cache.end()) {
            if (sc.mesh_cpu_cache_bytes >= old->second.byte_size) sc.mesh_cpu_cache_bytes -= old->second.byte_size;
            sc.mesh_cpu_cache.erase(old);
        }
        if (sc.mesh_cpu_cache_bytes + need_bytes <= kMaxCacheBytes) {
            MeshCpuCacheEntry e;
            e.verts.resize(vertex_count);
            for (size_t i = 0u; i < vertex_count; ++i) {
                TrRhiPbrVertex pv = {};
                pv.pos[0] = vertices[i].pos[0]; pv.pos[1] = vertices[i].pos[1]; pv.pos[2] = vertices[i].pos[2];
                pv.normal[0] = vertices[i].normal[0]; pv.normal[1] = vertices[i].normal[1]; pv.normal[2] = vertices[i].normal[2];
                pv.uv[0] = vertices[i].uv[0]; pv.uv[1] = vertices[i].uv[1];
                pv.uv2[0] = vertices[i].uv[0]; pv.uv2[1] = vertices[i].uv[1];
                pv.color = 0xFFFFFFFFu;
                e.verts[i] = pv;
            }
            e.indices.assign(indices, indices + index_count);
            e.byte_size = need_bytes;
            sc.mesh_cpu_cache_bytes += need_bytes;
            sc.mesh_cpu_cache[slot] = std::move(e);
        }
    }
    return ok;
}

uint32_t upload_mesh_to_mega_pbr(
    RhiContext &ctx,
    uint32_t slot,
    const TrRhiPbrVertex *vertices,
    size_t vertex_count,
    const uint32_t *indices,
    size_t index_count)
{
    uint32_t ok = upload_mesh_mega_impl(ctx, ctx.scene->mega_vb_pbr, slot, 2u, 0u, 0.0f, vertices, vertex_count, indices, index_count, true);
    if (ok && vertices && indices && vertex_count <= 24000u && index_count <= 96000u) {
        auto &sc = *ctx.scene;
        constexpr size_t kMaxCacheBytes = 64u * 1024u * 1024u;
        const size_t need_bytes = vertex_count * sizeof(TrRhiPbrVertex) + index_count * sizeof(uint32_t);
        auto old = sc.mesh_cpu_cache.find(slot);
        if (old != sc.mesh_cpu_cache.end()) {
            if (sc.mesh_cpu_cache_bytes >= old->second.byte_size) sc.mesh_cpu_cache_bytes -= old->second.byte_size;
            sc.mesh_cpu_cache.erase(old);
        }
        if (sc.mesh_cpu_cache_bytes + need_bytes <= kMaxCacheBytes) {
            MeshCpuCacheEntry e;
            e.verts.assign(vertices, vertices + vertex_count);
            e.indices.assign(indices, indices + index_count);
            e.byte_size = need_bytes;
            sc.mesh_cpu_cache_bytes += need_bytes;
            sc.mesh_cpu_cache[slot] = std::move(e);
        }
    }
    return ok;
}

void reset_mega_meshes(RhiContext &ctx) {
    if (!ctx.scene) return;
    if (ctx.device) {
        ctx.device->waitForIdle();
        ctx.device->runGarbageCollection();
    }
    auto &sc = *ctx.scene;
    sc.mega_vb_rigid.count      = 0u;
    sc.mega_vb_skinned.count    = 0u;
    sc.mega_vb_pbr.count        = 0u;
    sc.mega_ib.count            = 0u;
    sc.mega_meshlets.count      = 0u;
    sc.mega_meshlet_verts.count = 0u;
    sc.mega_meshlet_tris.count  = 0u;
    sc.mesh_slots_used          = 0u;
    sc.lod_dag_meshes           = 0u;
    sc.lod_dag_total_clusters   = 0u;
    sc.mesh_cpu_cache.clear();
    sc.mesh_cpu_cache_bytes     = 0u;
    for (auto &ms : sc.meshes) {
        ms = {};
        ms.mat.uv_scale = 1.0f;
        ms.mat.metallic_override = -1.0f;
        ms.mat.roughness_override = -1.0f;
        ms.mat.base_color[0] = 1.0f;
        ms.mat.base_color[1] = 1.0f;
        ms.mat.base_color[2] = 1.0f;
        ms.mat.base_color[3] = 0.0f;
    }
    ++sc.mesh_meta_epoch;
    sc.cached_meta_epoch = 0ull;
    sc.cached_mdi_epoch = 0ull;
    sc.cached_vbuf_mdi_epoch = 0ull;
    sc.cached_vbuf_mdi_entry_count = 0u;
    sc.cached_alpha_lists_valid = false;
    sc.cached_alpha_blend_meshes.clear();
    sc.cached_alpha_add_meshes.clear();
    sc.cached_fwd_opaque_valid = false;
    sc.cached_fwd_opaque_meshes.clear();
    sc.cached_merged_valid = false;
    sc.cached_merged_n_meshes = 0u;
    sc.cached_upscale_cb_valid = false;
    sc.bloom_cbs_cached = false;
    sc.cached_lp_valid = false;
    sc.cached_cull_cb_valid = false;
    sc.free_frame_ready = false;
    sc.pose_snap_active = false;
    sc.pose_snap_count = 0u;
    upscaler_invalidate_caches(ctx);
    reset_phase5_rt_meshes(ctx);
}

MeshletWriterLease::MeshletWriterLease() { meshlet_disk_writer().acquire(); }
MeshletWriterLease::~MeshletWriterLease() { meshlet_disk_writer().release(); }

} // namespace threert_rhi

extern "C" {

uint32_t tr_rhi_set_meshlet_cache_dir(uint64_t handle, const uint8_t *path_utf8, size_t path_len) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    if (!path_utf8 || path_len == 0u) {
        ctx->scene->meshlet_cache_dir.clear();
        return 1u;
    }
    ctx->scene->meshlet_cache_dir.assign(reinterpret_cast<const char *>(path_utf8), path_len);
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(ctx->scene->meshlet_cache_dir), ec);
    return 1u;
}

uint32_t tr_rhi_begin_upload_batch(uint64_t handle) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene || !ctx->scene->upload_cmd) return 0u;
    ctx->scene->upload_batch_active = true;
    return 1u;
}

uint32_t tr_rhi_end_upload_batch(uint64_t handle) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    threert_rhi::flush_upload_batch(*ctx);
    ctx->scene->upload_batch_active = false;
    return 1u;
}

uint32_t tr_rhi_reset_mega_meshes(uint64_t handle) {
    if (!handle) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    threert_rhi::flush_upload_batch(*ctx);
    threert_rhi::reset_mega_meshes(*ctx);
    return 1u;
}

uint32_t tr_rhi_mega_mesh_stats(uint64_t handle, TrRhiMegaMeshStats *stats_out) {
    if (!handle || !stats_out) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;

    TrRhiMegaMeshStats st = {};
    st.mesh_slots_used = sc.mesh_slots_used;
    st.total_meshlets = sc.mega_meshlets.count;
    st.rigid_vertices = sc.mega_vb_rigid.count;
    st.skinned_vertices = sc.mega_vb_skinned.count;
    st.pbr_vertices = sc.mega_vb_pbr.count;
    st.total_indices = sc.mega_ib.count;
    st.mega_vram_bytes =
        static_cast<uint64_t>(sc.mega_vb_rigid.capacity) * sc.mega_vb_rigid.stride +
        static_cast<uint64_t>(sc.mega_vb_skinned.capacity) * sc.mega_vb_skinned.stride +
        static_cast<uint64_t>(sc.mega_vb_pbr.capacity) * sc.mega_vb_pbr.stride +
        static_cast<uint64_t>(sc.mega_ib.capacity) * sc.mega_ib.stride +
        static_cast<uint64_t>(sc.mega_meshlets.capacity) * sc.mega_meshlets.stride +
        static_cast<uint64_t>(sc.mega_meshlet_verts.capacity) * sc.mega_meshlet_verts.stride +
        static_cast<uint64_t>(sc.mega_meshlet_tris.capacity) * sc.mega_meshlet_tris.stride;
    st.mesh_shader_active = sc.mesh_shader_ready ? 1u : 0u;
    st.hiz_mips = sc.hiz_mips;
    st.hiz_pass2_enabled = 1u;
    *stats_out = st;
    return 1u;
}

uint32_t tr_rhi_split_mesh_by_plane(
    uint64_t handle,
    uint32_t src_slot,
    uint32_t dst_pos_slot,
    uint32_t dst_neg_slot,
    const float plane_origin[3],
    const float plane_normal[3],
    float cap_emissive_scale)
{
    if (!handle || src_slot >= TR_RHI_MAX_MESHES || dst_pos_slot >= TR_RHI_MAX_MESHES || dst_neg_slot >= TR_RHI_MAX_MESHES) {
        return 0u;
    }
    if (dst_pos_slot == dst_neg_slot || dst_pos_slot == src_slot || dst_neg_slot == src_slot) return 0u;
    auto *ctx = reinterpret_cast<threert_rhi::RhiContext *>(handle);
    if (!ctx->scene) return 0u;
    auto &sc = *ctx->scene;
    if (sc.phase7_cfg.hull_fracture_enabled == 0u) return 0u;

    auto cit = sc.mesh_cpu_cache.find(src_slot);
    if (cit == sc.mesh_cpu_cache.end() || cit->second.verts.size() < 3u || cit->second.indices.size() < 3u) {
        return 0u;
    }

    const auto &src_v = cit->second.verts;
    const auto &src_i = cit->second.indices;

    // Normalize fracture plane; if origin is all zeros, center on mesh bounding centroid
    float ox = plane_origin ? plane_origin[0] : 0.0f;
    float oy = plane_origin ? plane_origin[1] : 0.0f;
    float oz = plane_origin ? plane_origin[2] : 0.0f;
    if (!plane_origin || (std::fabs(ox) < 1e-6f && std::fabs(oy) < 1e-6f && std::fabs(oz) < 1e-6f)) {
        double sx = 0.0, sy = 0.0, sz = 0.0;
        for (const auto &v : src_v) { sx += v.pos[0]; sy += v.pos[1]; sz += v.pos[2]; }
        const double inv_n = 1.0 / static_cast<double>(src_v.size());
        ox = static_cast<float>(sx * inv_n);
        oy = static_cast<float>(sy * inv_n);
        oz = static_cast<float>(sz * inv_n);
    }
    float nx = plane_normal ? plane_normal[0] : 0.0f;
    float ny = plane_normal ? plane_normal[1] : 0.0f;
    float nz = plane_normal ? plane_normal[2] : 1.0f;
    float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (nlen < 1e-5f) { nx = 0.0f; ny = 0.0f; nz = 1.0f; }
    else { nx /= nlen; ny /= nlen; nz /= nlen; }

    auto eval_dist = [&](const TrRhiPbrVertex &v) -> float {
        return (v.pos[0] - ox) * nx + (v.pos[1] - oy) * ny + (v.pos[2] - oz) * nz;
    };

    auto lerp_rgba8 = [](uint32_t c0, uint32_t c1, float t) -> uint32_t {
        uint32_t out = 0u;
        for (uint32_t ch = 0u; ch < 4u; ++ch) {
            float a = static_cast<float>((c0 >> (ch * 8u)) & 0xFFu);
            float b = static_cast<float>((c1 >> (ch * 8u)) & 0xFFu);
            uint32_t v = static_cast<uint32_t>(std::clamp(a + (b - a) * t, 0.0f, 255.0f) + 0.5f);
            out |= (v << (ch * 8u));
        }
        return out;
    };

    auto lerp_vert = [&](const TrRhiPbrVertex &a, const TrRhiPbrVertex &b, float da, float db) -> TrRhiPbrVertex {
        const float denom = da - db;
        const float t = (std::fabs(denom) > 1e-6f) ? std::clamp(da / denom, 0.0f, 1.0f) : 0.5f;
        TrRhiPbrVertex o = {};
        for (int k = 0; k < 3; ++k) {
            o.pos[k] = a.pos[k] + (b.pos[k] - a.pos[k]) * t;
            o.normal[k] = a.normal[k] + (b.normal[k] - a.normal[k]) * t;
        }
        float nl = std::sqrt(o.normal[0] * o.normal[0] + o.normal[1] * o.normal[1] + o.normal[2] * o.normal[2]);
        if (nl > 1e-5f) { o.normal[0] /= nl; o.normal[1] /= nl; o.normal[2] /= nl; }
        else { o.normal[0] = 0.0f; o.normal[1] = 1.0f; o.normal[2] = 0.0f; }
        o.uv[0] = a.uv[0] + (b.uv[0] - a.uv[0]) * t;
        o.uv[1] = a.uv[1] + (b.uv[1] - a.uv[1]) * t;
        o.uv2[0] = a.uv2[0] + (b.uv2[0] - a.uv2[0]) * t;
        o.uv2[1] = a.uv2[1] + (b.uv2[1] - a.uv2[1]) * t;
        o.color = lerp_rgba8(a.color, b.color, t);
        return o;
    };

    struct SideMesh {
        std::vector<TrRhiPbrVertex> verts;
        std::vector<uint32_t>       indices;
        void push_tri(const TrRhiPbrVertex &a, const TrRhiPbrVertex &b, const TrRhiPbrVertex &c) {
            const uint32_t base = static_cast<uint32_t>(verts.size());
            verts.push_back(a);
            verts.push_back(b);
            verts.push_back(c);
            indices.push_back(base);
            indices.push_back(base + 1u);
            indices.push_back(base + 2u);
        }
    };

    SideMesh pos_m, neg_m;
    pos_m.verts.reserve(src_v.size());
    neg_m.verts.reserve(src_v.size());
    pos_m.indices.reserve(src_i.size());
    neg_m.indices.reserve(src_i.size());

    struct CutSeg {
        float ax, ay, az;
        float bx, by, bz;
    };
    std::vector<CutSeg> cut_segs;
    cut_segs.reserve(512u);

    const size_t tri_count = src_i.size() / 3u;
    for (size_t t = 0u; t < tri_count; ++t) {
        const uint32_t i0 = src_i[t * 3u + 0u];
        const uint32_t i1 = src_i[t * 3u + 1u];
        const uint32_t i2 = src_i[t * 3u + 2u];
        if (i0 >= src_v.size() || i1 >= src_v.size() || i2 >= src_v.size()) continue;
        const TrRhiPbrVertex v[3] = { src_v[i0], src_v[i1], src_v[i2] };
        const float d[3] = { eval_dist(v[0]), eval_dist(v[1]), eval_dist(v[2]) };
        const int p_cnt = (d[0] >= 0.0f) + (d[1] >= 0.0f) + (d[2] >= 0.0f);

        if (p_cnt == 3) {
            pos_m.push_tri(v[0], v[1], v[2]);
        } else if (p_cnt == 0) {
            neg_m.push_tri(v[0], v[1], v[2]);
        } else {
            // Find the lone vertex on one side (either 1 pos or 1 neg) preserving original triangle winding
            const bool lone_is_pos = (p_cnt == 1);
            int lone = 0;
            for (int k = 0; k < 3; ++k) {
                if ((d[k] >= 0.0f) == lone_is_pos) { lone = k; break; }
            }
            const int k1 = (lone + 1) % 3;
            const int k2 = (lone + 2) % 3;
            const TrRhiPbrVertex c1 = lerp_vert(v[lone], v[k1], d[lone], d[k1]);
            const TrRhiPbrVertex c2 = lerp_vert(v[lone], v[k2], d[lone], d[k2]);

            if (lone_is_pos) {
                pos_m.push_tri(v[lone], c1, c2);
                neg_m.push_tri(c1, v[k1], v[k2]);
                neg_m.push_tri(c1, v[k2], c2);
                cut_segs.push_back({ c1.pos[0], c1.pos[1], c1.pos[2], c2.pos[0], c2.pos[1], c2.pos[2] });
            } else {
                neg_m.push_tri(v[lone], c1, c2);
                pos_m.push_tri(c1, v[k1], v[k2]);
                pos_m.push_tri(c1, v[k2], c2);
                cut_segs.push_back({ c2.pos[0], c2.pos[1], c2.pos[2], c1.pos[0], c1.pos[1], c1.pos[2] });
            }
        }
    }

    if (pos_m.indices.size() < 3u || neg_m.indices.size() < 3u) {
        return 0u;
    }

    // Generate glowing internal bulkhead cross-section cap fan along the cut plane for both halves
    uint32_t cap_tris = 0u;
    if (cut_segs.size() >= 3u) {
        double cx = 0.0, cy = 0.0, cz = 0.0;
        for (const auto &s : cut_segs) {
            cx += s.ax + s.bx;
            cy += s.ay + s.by;
            cz += s.az + s.bz;
        }
        const double inv = 1.0 / static_cast<double>(cut_segs.size() * 2u);
        const float cent[3] = {
            static_cast<float>(cx * inv),
            static_cast<float>(cy * inv),
            static_cast<float>(cz * inv)
        };
        const float glow = std::clamp(cap_emissive_scale > 0.0f ? cap_emissive_scale : 1.0f, 0.25f, 2.0f);
        const uint32_t rim_col  = 0xFF2C6EFFu; // Molten amber-orange bulkhead rim (RGBA8)
        const uint32_t core_col = (glow > 0.75f) ? 0xFF88D8FFu : 0xFF3A82FFu; // Incandescent hot interior core

        auto make_cap_v = [](float x, float y, float z, float fnx, float fny, float fnz, uint32_t col, float u, float v) {
            TrRhiPbrVertex pv = {};
            pv.pos[0] = x; pv.pos[1] = y; pv.pos[2] = z;
            pv.normal[0] = fnx; pv.normal[1] = fny; pv.normal[2] = fnz;
            pv.uv[0] = u; pv.uv[1] = v;
            pv.uv2[0] = u; pv.uv2[1] = v;
            pv.color = col;
            return pv;
        };

        const TrRhiPbrVertex cp_pos = make_cap_v(cent[0], cent[1], cent[2], -nx, -ny, -nz, core_col, 0.5f, 0.5f);
        const TrRhiPbrVertex cp_neg = make_cap_v(cent[0], cent[1], cent[2],  nx,  ny,  nz, core_col, 0.5f, 0.5f);

        const size_t cap_lim = std::min<size_t>(cut_segs.size(), 1024u);
        for (size_t i = 0u; i < cap_lim; ++i) {
            const auto &s = cut_segs[i];
            const TrRhiPbrVertex pa = make_cap_v(s.ax, s.ay, s.az, -nx, -ny, -nz, rim_col, 0.0f, 0.0f);
            const TrRhiPbrVertex pb = make_cap_v(s.bx, s.by, s.bz, -nx, -ny, -nz, rim_col, 1.0f, 0.0f);
            pos_m.push_tri(cp_pos, pb, pa);

            const TrRhiPbrVertex na = make_cap_v(s.ax, s.ay, s.az,  nx,  ny,  nz, rim_col, 0.0f, 0.0f);
            const TrRhiPbrVertex nb = make_cap_v(s.bx, s.by, s.bz,  nx,  ny,  nz, rim_col, 1.0f, 0.0f);
            neg_m.push_tri(cp_neg, na, nb);
            cap_tris += 2u;
        }
    }

    const uint32_t ok_p = threert_rhi::upload_mesh_to_mega_pbr(*ctx, dst_pos_slot, pos_m.verts.data(), pos_m.verts.size(), pos_m.indices.data(), pos_m.indices.size());
    const uint32_t ok_n = threert_rhi::upload_mesh_to_mega_pbr(*ctx, dst_neg_slot, neg_m.verts.data(), neg_m.verts.size(), neg_m.indices.data(), neg_m.indices.size());
    if (!ok_p || !ok_n) return 0u;

    // Inherit source mesh material onto both fractured halves so UVs, textures, and PBR match 1:1
    TrRhiMeshMaterial mat = sc.meshes[src_slot].mat;
    mat.pbr_flags |= TR_RHI_PBR_FLAG_VCOLOR;
    sc.meshes[dst_pos_slot].mat = mat;
    sc.meshes[dst_neg_slot].mat = mat;

    ++sc.phase7_stats.fracture_splits_total;
    sc.phase7_stats.fracture_cap_tris_total += cap_tris;
    return 1u;
}

} // extern "C"
