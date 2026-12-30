// Three-Rattle Native RHI — Phase 16 Placed D3D12 Texture Heap Pool & Time-Budgeted Deferred Graveyard
// Eliminates per-texture CreateCommittedResource kernel stalls by sub-allocating streamed non-RT/DS
// textures inside pre-grown 64 MiB ID3D12Heap chunks with O(log N) address-sorted coalescing, and
// drains retired GPU resources within a strict <=1.0 ms per-frame CPU budget after fence completion.
// Strictly 100% game-agnostic.
#pragma once

#include <algorithm>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>

#include <nvrhi/nvrhi.h>

#ifdef _WIN32
#include <d3d12.h>
#include <wrl/client.h>
#endif

namespace threert_rhi {

struct PlacedTexAlloc {
    uint32_t heap_id = 0xFFFFFFFFu;
    uint64_t offset  = 0ull;
    uint64_t size    = 0ull;
    bool valid() const { return heap_id != 0xFFFFFFFFu && size > 0ull; }
    void reset() { heap_id = 0xFFFFFFFFu; offset = 0ull; size = 0ull; }
};

class PlacedTextureHeapPool {
public:
#ifdef _WIN32
    static constexpr uint64_t kChunkBytes     = 64ull * 1024ull * 1024ull; // 64 MiB per ID3D12Heap
    static constexpr uint64_t kMaxPooledTex   = 32ull * 1024ull * 1024ull; // >32 MiB falls back to committed
    static constexpr uint64_t kDefaultAlign   = 65536ull;                  // D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT

    struct FreeRange {
        uint64_t offset;
        uint64_t size;
    };

    struct HeapChunk {
        Microsoft::WRL::ComPtr<ID3D12Heap> heap;
        uint64_t capacity = 0ull;
        uint64_t used_bytes = 0ull;
        std::vector<FreeRange> free_ranges; // Always sorted by offset, coalesced on free
    };

#endif
    struct Stats {
        uint32_t heap_count = 0u;
        uint32_t live_allocs = 0u;
        uint32_t total_allocs = 0u;
        uint32_t total_frees = 0u;
        uint32_t committed_fallbacks = 0u;
        uint64_t used_bytes = 0ull;
        uint64_t capacity_bytes = 0ull;
    };

#ifndef _WIN32
    // Vulkan textures are allocated by NVRHI, never by this DX12 heap pool.
    void init(void *, bool = true) {}
    void shutdown() {}
    void set_enabled(bool) {}
    bool is_enabled() const { return false; }
    void free_allocation(const PlacedTexAlloc &) {}
    Stats stats() const { return {}; }
#else
    void init(ID3D12Device *dev, bool prewarm = true) {
        std::lock_guard<std::mutex> lk(mu_);
        device_ = dev;
        enabled_ = (dev != nullptr);
        if (dev && prewarm && chunks_.empty()) {
            grow_locked();
        }
    }

    void shutdown() {
        std::lock_guard<std::mutex> lk(mu_);
        chunks_.clear();
        device_ = nullptr;
        enabled_ = false;
        live_allocs_ = 0u;
    }

    void set_enabled(bool on) {
        std::lock_guard<std::mutex> lk(mu_);
        enabled_ = on && (device_ != nullptr);
    }

    bool is_enabled() const {
        std::lock_guard<std::mutex> lk(mu_);
        return enabled_;
    }

    // Allocates a D3D12 non-RT/DS texture from a 64 MiB placed heap (or falls back cleanly to
    // CreateCommittedResource for oversized textures or when pooling is disabled).
    Microsoft::WRL::ComPtr<ID3D12Resource> create_texture(
        ID3D12Device *dev,
        const D3D12_RESOURCE_DESC &rd,
        D3D12_RESOURCE_STATES initial_state,
        PlacedTexAlloc &out_alloc)
    {
        out_alloc.reset();
        if (!dev) return nullptr;

        std::lock_guard<std::mutex> lk(mu_);
        if (!device_) device_ = dev;

        if (enabled_ && rd.Flags == D3D12_RESOURCE_FLAG_NONE && rd.SampleDesc.Count <= 1u) {
            D3D12_RESOURCE_ALLOCATION_INFO ai = dev->GetResourceAllocationInfo(0u, 1u, &rd);
            const uint64_t align = std::max<uint64_t>(ai.Alignment, kDefaultAlign);
            if (ai.SizeInBytes > 0ull && ai.SizeInBytes <= kMaxPooledTex && align <= kDefaultAlign) {
                const uint64_t aligned_sz = (ai.SizeInBytes + kDefaultAlign - 1ull) & ~(kDefaultAlign - 1ull);
                PlacedTexAlloc alloc;
                if (allocate_range_locked(aligned_sz, align, alloc)) {
                    Microsoft::WRL::ComPtr<ID3D12Resource> res;
                    HRESULT hr = dev->CreatePlacedResource(
                        chunks_[alloc.heap_id].heap.Get(),
                        alloc.offset,
                        &rd,
                        initial_state,
                        nullptr,
                        IID_PPV_ARGS(&res));
                    if (SUCCEEDED(hr) && res) {
                        out_alloc = alloc;
                        ++live_allocs_;
                        ++total_allocs_;
                        return res;
                    }
                    free_range_locked(alloc);
                }
            }
        }

        // Safe fallback: committed resource
        D3D12_HEAP_PROPERTIES hp = {};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        Microsoft::WRL::ComPtr<ID3D12Resource> res;
        if (FAILED(dev->CreateCommittedResource(
                &hp, D3D12_HEAP_FLAG_NONE, &rd, initial_state, nullptr, IID_PPV_ARGS(&res)))) {
            return nullptr;
        }
        ++committed_fallbacks_;
        return res;
    }

    // Must be called ONLY after the ID3D12Resource created at `alloc` has been destroyed and GPU fence completed.
    void free_allocation(const PlacedTexAlloc &alloc) {
        if (!alloc.valid()) return;
        std::lock_guard<std::mutex> lk(mu_);
        free_range_locked(alloc);
        if (live_allocs_ > 0u) --live_allocs_;
        ++total_frees_;
    }

    Stats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        Stats s;
        s.heap_count = static_cast<uint32_t>(chunks_.size());
        s.live_allocs = live_allocs_;
        s.total_allocs = total_allocs_;
        s.total_frees = total_frees_;
        s.committed_fallbacks = committed_fallbacks_;
        for (const auto &c : chunks_) {
            s.used_bytes += c.used_bytes;
            s.capacity_bytes += c.capacity;
        }
        return s;
    }

private:
    bool grow_locked() {
        if (!device_) return false;
        D3D12_HEAP_DESC hd = {};
        hd.SizeInBytes = kChunkBytes;
        hd.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
        hd.Properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
        hd.Properties.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
        hd.Properties.CreationNodeMask = 1u;
        hd.Properties.VisibleNodeMask = 1u;
        hd.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
        // Compatible across ResourceHeapTier 1 & 2 for sampled non-RT/DS textures.
        hd.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES;

        Microsoft::WRL::ComPtr<ID3D12Heap> heap;
        if (FAILED(device_->CreateHeap(&hd, IID_PPV_ARGS(&heap))) || !heap) {
            return false;
        }
        HeapChunk chunk;
        chunk.heap = std::move(heap);
        chunk.capacity = kChunkBytes;
        chunk.used_bytes = 0ull;
        chunk.free_ranges.push_back({ 0ull, kChunkBytes });
        chunks_.push_back(std::move(chunk));
        return true;
    }

    bool allocate_range_locked(uint64_t size, uint64_t align, PlacedTexAlloc &out) {
        auto try_chunk = [&](size_t ci) -> bool {
            auto &c = chunks_[ci];
            for (size_t ri = 0u; ri < c.free_ranges.size(); ++ri) {
                const FreeRange r = c.free_ranges[ri];
                const uint64_t aligned_off = (r.offset + align - 1ull) & ~(align - 1ull);
                const uint64_t pad = aligned_off - r.offset;
                if (pad + size > r.size) continue;

                const uint64_t tail_off = aligned_off + size;
                const uint64_t tail_sz  = (r.offset + r.size) - tail_off;
                if (pad == 0ull && tail_sz == 0ull) {
                    c.free_ranges.erase(c.free_ranges.begin() + static_cast<ptrdiff_t>(ri));
                } else if (pad == 0ull) {
                    c.free_ranges[ri] = { tail_off, tail_sz };
                } else if (tail_sz == 0ull) {
                    c.free_ranges[ri] = { r.offset, pad };
                } else {
                    c.free_ranges[ri] = { r.offset, pad };
                    c.free_ranges.insert(c.free_ranges.begin() + static_cast<ptrdiff_t>(ri + 1u), { tail_off, tail_sz });
                }
                c.used_bytes += size;
                out.heap_id = static_cast<uint32_t>(ci);
                out.offset  = aligned_off;
                out.size    = size;
                return true;
            }
            return false;
        };

        for (size_t ci = 0u; ci < chunks_.size(); ++ci) {
            if (try_chunk(ci)) return true;
        }
        if (grow_locked()) {
            return try_chunk(chunks_.size() - 1u);
        }
        return false;
    }

    // O(log N) address-sorted insertion with immediate left/right coalescing (never resorts entire list).
    void free_range_locked(const PlacedTexAlloc &alloc) {
        if (alloc.heap_id >= chunks_.size()) return;
        auto &c = chunks_[alloc.heap_id];
        c.used_bytes = (c.used_bytes >= alloc.size) ? (c.used_bytes - alloc.size) : 0ull;

        auto it = std::lower_bound(
            c.free_ranges.begin(), c.free_ranges.end(), alloc.offset,
            [](const FreeRange &r, uint64_t off) { return r.offset < off; });
        it = c.free_ranges.insert(it, { alloc.offset, alloc.size });

        // Merge with next range if contiguous
        if (it + 1 != c.free_ranges.end() && it->offset + it->size == (it + 1)->offset) {
            it->size += (it + 1)->size;
            c.free_ranges.erase(it + 1);
        }
        // Merge with previous range if contiguous
        if (it != c.free_ranges.begin() && (it - 1)->offset + (it - 1)->size == it->offset) {
            (it - 1)->size += it->size;
            c.free_ranges.erase(it);
        }
    }

    mutable std::mutex mu_;
    ID3D12Device *device_ = nullptr;
    bool enabled_ = false;
    std::vector<HeapChunk> chunks_;
    uint32_t live_allocs_ = 0u;
    uint32_t total_allocs_ = 0u;
    uint32_t total_frees_ = 0u;
    uint32_t committed_fallbacks_ = 0u;
#endif
};

// ============================================================================
// Phase 16.2: Fence-Guarded, Time-Budgeted Deferred Resource Graveyard
// Drains retired textures, buffers, BLASes, binding sets, and placed-heap ranges
// strictly after GPU fence completion within a configurable <=1.0 ms/frame budget.
// ============================================================================
struct DeferredReleaseEntry {
    uint64_t fence_value = 0ull;
    nvrhi::TextureHandle         tex;
    nvrhi::BufferHandle          buf;
    nvrhi::BindingSetHandle      bset;
    nvrhi::rt::AccelStructHandle blas;
#ifdef _WIN32
    Microsoft::WRL::ComPtr<IUnknown> d3d_obj;
#endif
    PlacedTexAlloc placed_alloc;
    uint32_t recycle_bindless_slot = 0xFFFFFFFFu;
};

class DeferredReleaseQueue {
public:
    uint64_t total_queued = 0ull;
    uint64_t total_freed  = 0ull;
    uint32_t budget_deferrals = 0u;
    uint32_t wait_for_idle_avoided = 0u;

    void enqueue(DeferredReleaseEntry &&entry) {
        queue_.push_back(std::move(entry));
        ++total_queued;
    }

    size_t pending_count() const { return queue_.size(); }

    // Drains entries whose `fence_value <= completed_fence` within `budget_us` (0 = unlimited).
    // Returns number of items freed. Calls `on_slot_recycle(slot)` and returns placed allocations
    // ONLY AFTER destroying the underlying GPU handles.
    template <typename RecycleFn, typename NowUsFn>
    uint32_t drain(
        uint64_t completed_fence,
        uint32_t budget_us,
        NowUsFn &&now_us_fn,
#ifdef _WIN32
        PlacedTextureHeapPool *tex_pool,
#endif
        RecycleFn &&on_slot_recycle)
    {
        if (queue_.empty()) return 0u;
        const uint64_t t0 = now_us_fn();
        uint32_t freed = 0u;
        size_t i = 0u;
        while (i < queue_.size()) {
            if (queue_[i].fence_value > completed_fence) {
                ++i;
                continue;
            }
            if (budget_us > 0u && freed > 0u && (now_us_fn() - t0) >= static_cast<uint64_t>(budget_us)) {
                ++budget_deferrals;
                break;
            }
            DeferredReleaseEntry e = std::move(queue_[i]);
            if (i + 1u < queue_.size()) {
                queue_[i] = std::move(queue_.back());
            }
            queue_.pop_back();

            const uint32_t slot = e.recycle_bindless_slot;
            // Destroy GPU handles strictly BEFORE returning placed heap range or bindless slot
            e.bset = nullptr;
            e.blas = nullptr;
            e.buf  = nullptr;
            e.tex  = nullptr;
#ifdef _WIN32
            e.d3d_obj.Reset();
            if (tex_pool && e.placed_alloc.valid()) {
                tex_pool->free_allocation(e.placed_alloc);
            }
#endif
            if (slot != 0xFFFFFFFFu) {
                on_slot_recycle(slot);
            }
            ++freed;
            ++total_freed;
        }
        return freed;
    }

    template <typename RecycleFn>
    void flush_all(
#ifdef _WIN32
        PlacedTextureHeapPool *tex_pool,
#endif
        RecycleFn &&on_slot_recycle)
    {
        auto dummy_now = []() -> uint64_t { return 0ull; };
        drain(UINT64_MAX, 0u, dummy_now,
#ifdef _WIN32
            tex_pool,
#endif
            std::forward<RecycleFn>(on_slot_recycle));
        queue_.clear();
    }

private:
    std::vector<DeferredReleaseEntry> queue_;
};

} // namespace threert_rhi
