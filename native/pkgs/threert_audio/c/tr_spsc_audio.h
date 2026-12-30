/* Stereo float32 SPSC ring adapted from jonathanperis/fletch@v0.1.0-beta.18,
 * c_shared/fletch_spsc_audio.h. The Windows notification pattern in audio_shim.c
 * is also adapted from pkg/fletch_win/win/fletch_win.c under this license.
 *
 * MIT License
 * Copyright (c) 2026 Jonathan Peris
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
#ifndef TR_SPSC_AUDIO_H
#define TR_SPSC_AUDIO_H

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <malloc.h>
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#include <windows.h>
#define TR_SPSC_ALIGN128 __declspec(align(128))
typedef volatile LONG TrSpscIndex;
static inline uint32_t tr_spsc_acquire(const TrSpscIndex *p) { return (uint32_t)ReadAcquire(p); }
static inline uint32_t tr_spsc_relaxed(const TrSpscIndex *p) { return (uint32_t)ReadNoFence(p); }
static inline void tr_spsc_release(TrSpscIndex *p, uint32_t v) { WriteRelease(p, (LONG)v); }
#else
#include <stdatomic.h>
#define TR_SPSC_ALIGN128 _Alignas(128)
_Static_assert(ATOMIC_INT_LOCK_FREE == 2, "SPSC needs lock-free 32-bit indices");
typedef _Atomic uint32_t TrSpscIndex;
static inline uint32_t tr_spsc_acquire(const TrSpscIndex *p) { return atomic_load_explicit(p, memory_order_acquire); }
static inline uint32_t tr_spsc_relaxed(const TrSpscIndex *p) { return atomic_load_explicit(p, memory_order_relaxed); }
static inline void tr_spsc_release(TrSpscIndex *p, uint32_t v) { atomic_store_explicit(p, v, memory_order_release); }
#endif

// Enclosing heap objects must also be allocated with 128-byte alignment.
typedef struct TrSpscRing {
    float *buf;
    uint32_t usable_cap;
    uint32_t mask;
    TR_SPSC_ALIGN128 TrSpscIndex head;
    TR_SPSC_ALIGN128 TrSpscIndex tail;
} TrSpscRing;
#undef TR_SPSC_ALIGN128
_Static_assert(offsetof(TrSpscRing, tail) - offsetof(TrSpscRing, head) >= 128, "SPSC cache separation");

static inline void *tr_spsc_alloc(size_t alignment, size_t bytes) {
#ifdef _WIN32
    return _aligned_malloc(bytes, alignment);
#else
    void *p = NULL;
    return posix_memalign(&p, alignment, bytes) == 0 ? p : NULL;
#endif
}

static inline void tr_spsc_free(void *p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

// Unsigned monotonic cursors let us use every slot, including across uint32 wrap.
static inline int tr_spsc_init(TrSpscRing *r, uint32_t capacity) {
    if (!r || !capacity || capacity > (1u << 24)) return 0;
    uint32_t slots = 1u;
    while (slots < capacity) slots <<= 1;
    size_t bytes = (size_t)slots * 2u * sizeof(float);
    r->buf = (float *)tr_spsc_alloc(64u, bytes);
    if (!r->buf) return 0;
    memset(r->buf, 0, bytes);
    r->mask = slots - 1u;
    r->usable_cap = capacity;
    tr_spsc_release(&r->head, 0u);
    tr_spsc_release(&r->tail, 0u);
    return 1;
}

// Both producer and consumer must have stopped.
static inline void tr_spsc_destroy(TrSpscRing *r) {
    if (!r) return;
    tr_spsc_free(r->buf);
    r->buf = NULL;
    r->mask = r->usable_cap = 0u;
}

static inline uint32_t tr_spsc_push(TrSpscRing *r, const float *pcm, uint32_t frames) {
    if (!r || !r->buf || !pcm || !frames) return 0u;
    uint32_t h = tr_spsc_relaxed(&r->head);
    uint32_t used = h - tr_spsc_acquire(&r->tail);
    if (used >= r->usable_cap) return 0u;
    uint32_t take = r->usable_cap - used;
    if (take > frames) take = frames;
    uint32_t off = h & r->mask;
    uint32_t first = r->mask + 1u - off;
    if (first > take) first = take;
    memcpy(r->buf + off * 2u, pcm, first * 2u * sizeof(float));
    if (first < take) memcpy(r->buf, pcm + first * 2u, (take - first) * 2u * sizeof(float));
    tr_spsc_release(&r->head, h + take);
    return take;
}

// Always fill the requested stereo output, but only count real frames.
static inline uint32_t tr_spsc_pop(TrSpscRing *r, float *out, uint32_t frames) {
    if (!r || !out || !frames) return 0u;
    uint32_t take = 0u;
    if (r->buf) {
        uint32_t t = tr_spsc_relaxed(&r->tail);
        take = tr_spsc_acquire(&r->head) - t;
        if (take > frames) take = frames;
        if (take) {
            uint32_t off = t & r->mask;
            uint32_t first = r->mask + 1u - off;
            if (first > take) first = take;
            memcpy(out, r->buf + off * 2u, first * 2u * sizeof(float));
            if (first < take) memcpy(out + first * 2u, r->buf, (take - first) * 2u * sizeof(float));
            tr_spsc_release(&r->tail, t + take);
        }
    }
    if (take < frames) memset(out + take * 2u, 0, (size_t)(frames - take) * 2u * sizeof(float));
    return take;
}

// Advisory for an outside observer: a preempted snapshot can overestimate.
static inline uint32_t tr_spsc_queued(const TrSpscRing *r) {
    if (!r || !r->buf) return 0u;
    uint32_t t = tr_spsc_acquire(&r->tail);
    uint32_t queued = tr_spsc_acquire(&r->head) - t;
    return queued < r->usable_cap ? queued : r->usable_cap;
}

// Consumer only, or after the playback device has synchronously stopped.
static inline void tr_spsc_clear_consumer(TrSpscRing *r) {
    if (r && r->buf) tr_spsc_release(&r->tail, tr_spsc_acquire(&r->head));
}
#endif
