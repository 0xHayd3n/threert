// Three-Rattle Native RHI — Phase 16 Dirty-Span Ring UpdateList (BAR / RecoilEngine Pattern)
// Tracks per-element dirty countdowns across triple-buffered persistent GPU SSBO frames and
// coalesces adjacent modified elements into minimal contiguous upload spans (0 B/frame when idle).
// Strictly 100% game-agnostic.
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace threert_rhi {

class DirtySpanUpdateList {
public:
    static constexpr uint8_t kDefaultRingFrames = 1u;

    void resize(size_t count, uint8_t ring_frames = kDefaultRingFrames) {
        ring_frames_ = std::max<uint8_t>(ring_frames, 1u);
        dirty_.assign(count, 0u);
        any_dirty_ = false;
    }

    void clear() {
        std::fill(dirty_.begin(), dirty_.end(), 0u);
        any_dirty_ = false;
    }

    size_t size() const { return dirty_.size(); }
    bool any_dirty() const { return any_dirty_; }

    inline void mark_dirty(size_t idx) {
        if (idx >= dirty_.size()) return;
        dirty_[idx] = ring_frames_;
        any_dirty_ = true;
    }

    inline void mark_range_dirty(size_t first, size_t count) {
        if (count == 0u || first >= dirty_.size()) return;
        const size_t end = std::min(first + count, dirty_.size());
        for (size_t i = first; i < end; ++i) {
            dirty_[i] = ring_frames_;
        }
        any_dirty_ = true;
    }

    void mark_all_dirty() {
        if (dirty_.empty()) return;
        std::fill(dirty_.begin(), dirty_.end(), ring_frames_);
        any_dirty_ = true;
    }

    // Collects coalesced contiguous dirty spans [offset, count] (merging tiny <=gap_merge holes
    // to minimize D3D12 upload command calls) and decrements each visited slot's dirty countdown.
    uint32_t collect_and_decrement_spans(
        size_t active_limit,
        std::vector<std::pair<uint32_t, uint32_t>> &out_spans,
        uint32_t gap_merge = 4u)
    {
        out_spans.clear();
        if (!any_dirty_ || dirty_.empty()) return 0u;
        const size_t n = std::min(active_limit, dirty_.size());
        uint32_t total_dirty_elems = 0u;
        bool still_dirty = false;

        size_t i = 0u;
        while (i < n) {
            if (dirty_[i] == 0u) {
                ++i;
                continue;
            }
            const size_t span_start = i;
            size_t span_end = i;
            while (i < n) {
                if (dirty_[i] > 0u) {
                    --dirty_[i];
                    if (dirty_[i] > 0u) still_dirty = true;
                    ++total_dirty_elems;
                    span_end = i + 1u;
                    ++i;
                } else {
                    // Look ahead up to gap_merge slots to coalesce nearby dirty writes into one copy
                    size_t next_dirty = i;
                    const size_t look_end = std::min(n, i + static_cast<size_t>(gap_merge));
                    while (next_dirty < look_end && dirty_[next_dirty] == 0u) {
                        ++next_dirty;
                    }
                    if (next_dirty < look_end) {
                        i = next_dirty;
                    } else {
                        break;
                    }
                }
            }
            out_spans.emplace_back(
                static_cast<uint32_t>(span_start),
                static_cast<uint32_t>(span_end - span_start));
        }

        // Check if any tail slots beyond active_limit remain dirty
        if (!still_dirty) {
            for (size_t k = n; k < dirty_.size(); ++k) {
                if (dirty_[k] > 0u) {
                    still_dirty = true;
                    break;
                }
            }
        }
        any_dirty_ = still_dirty;
        return total_dirty_elems;
    }

private:
    std::vector<uint8_t> dirty_;
    uint8_t ring_frames_ = 1u;
    bool any_dirty_ = false;
};

} // namespace threert_rhi
