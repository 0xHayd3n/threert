// C++20 adapter for the byte-identical C11 audio shim. GCC's C++20
// <stdatomic.h> does not implement C's prefix form of _Atomic.
#pragma once
#include <atomic>
#include <cstdint>

#if defined(__GNUC__) && !defined(__clang__)
namespace tr_spsc_detail {
using uint32_t = std::atomic<std::uint32_t>;
}
#define _Atomic tr_spsc_detail::
#define _Static_assert static_assert
#define _Alignas alignas
#define memory_order_acquire std::memory_order_acquire
#define memory_order_release std::memory_order_release
#define memory_order_relaxed std::memory_order_relaxed
#include "tr_spsc_audio.h"
#undef memory_order_relaxed
#undef memory_order_release
#undef memory_order_acquire
#undef _Alignas
#undef _Static_assert
#undef _Atomic
#else
#include "tr_spsc_audio.h"
#endif
