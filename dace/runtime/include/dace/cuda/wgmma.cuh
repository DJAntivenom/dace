// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// Warpgroup MMA (wgmma) helpers for the ``MMA`` and ``MMAFragmentCopy``
// library nodes. Included through the ``WarpgroupMMA`` environment by the
// device code.
//
// For now only f32 outputs are supported. The calculations below assume this.
//
// Layouts (PTX ISA, "Asynchronous Warpgroup Level Matrix Multiply-Accumulate"):
// - A warpgroup is 128 consecutive threads (linear thread index / 128). Each
//   warpgroup computes 64-row subtiles. Warp ``w`` of a warpgroup owns one
//   subfragment consisting of ``64 / 4 = 16`` rows and ``N`` columns:
//   ``[16 w, 16 w + 15] x [0, N)`` of the fragment.
//
// - Accumulator fragment of an ``m64nN`` subtile: ``N / 2`` floats per thread.
//   Each subfragment is split into subtiles consisting of ``4 x 8`` "packs",
//   where each pack holds 2 values. (1 Reg for .f16, 2 Reg for .f32 and .s32).
//   Element ``i`` of the ``N/2`` floats belongs to row
//   ``16 w + lane / 4 + 8 ((i % 4) / 2)`` and column
//   ``8 (i / 4) + 2 (lane % 4) + i % 2``.
//   See https://docs.nvidia.com/cuda/parallel-thread-execution/#wgmma-64n16-d
//
// - A fragment of an ``m64k16`` f16 step: 8 halves (4 registers) per thread.
//   Half ``h`` holds row ``16 w + lane / 4 + 8 ((h / 2) % 2)`` and column
//   ``2 (lane % 4) + h % 2 + 8 (h / 4)``.
//
// - A fragment of an ``m64k8`` tf32 step: 4 floats per thread. Element ``r``
//   holds row ``16 w + lane / 4 + 8 (r % 2)`` and column
//   ``lane % 4 + 4 (r / 2)``.
//
// - Shared memory operands are K-major tiles whose rows are exactly one
//   swizzle span (32, 64 or 128 bytes) long, as the memory engine writes them
//   with the same swizzle (see ``swizzled_offset``).

#ifndef __DACE_WGMMA_CUH
#define __DACE_WGMMA_CUH

#if defined(__HIPCC__) || defined(WITH_HIP)
#error "Warpgroup MMA is not implemented for AMD GPUs"
#endif

#include <cuda_runtime.h>

#include <cassert>
#include <cstdint>

#include "../cpputil.h"
#include "cudacommon.cuh"

// The wgmma instructions only exist on sm_90a. Code for other architectures
// still compiles (e.g., the ``pure`` expansions), but traps if it reaches one.
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define DACE_WGMMA_ENABLED 1
#endif

namespace dace {
namespace cuda {
namespace wgmma {

/// Number of threads in a warpgroup
static constexpr int WARPGROUP_THREADS = 128;

/// Rows per warpgroup, equivalent to fragment rows
static constexpr int WARPGROUP_ROWS = 64;
/// Rows per warp, equivalent to subfragment rows
static constexpr int WARP_ROWS =
    WARPGROUP_ROWS / (WARPGROUP_THREADS / WARP_THREADS);

namespace detail {
struct Coordinate {
  int row, col;
};

enum class SwizzleLayout : uint64_t {
  NO_SWIZZLE = 0,
  SWIZZLE_128B = 1,
  SWIZZLE_64B = 2,
  SWIZZLE_32B = 3
};

__device__ __host__ static constexpr SwizzleLayout bytes_to_swizzle(int bytes) {
  switch (bytes) {
    case 0:
      return SwizzleLayout::NO_SWIZZLE;
    case 32:
      return SwizzleLayout::SWIZZLE_32B;
    case 64:
      return SwizzleLayout::SWIZZLE_64B;
    case 128:
      return SwizzleLayout::SWIZZLE_128B;
    default:
      assert(!"Unsupported swizzle width");
      return SwizzleLayout::NO_SWIZZLE;
  }
}

}  // namespace detail

#ifdef __CUDACC__

/// Index of the warpgroup of the calling thread within the block.
__device__ __forceinline__ int warpgroup_index() {
  return linear_thread_index() / WARPGROUP_THREADS;
}

/// Index of the calling thread within its warpgroup.
__device__ __forceinline__ int warpgroup_thread() {
  return linear_thread_index() % WARPGROUP_THREADS;
}

/// Row and column (within a 64 x N subtile) of element ``i`` of the
/// accumulator fragment of the calling thread.
__device__ __forceinline__ detail::Coordinate acc_coord(int i) {
  // The accumulator layout for .f32 groups two consecutive elements into one
  // "pack"
  static constexpr int ELEMENTS_PER_PACK = 2;
  // Each quad is given one row per subtile of a subfragment
  static constexpr int ROWS_PER_SUBTILE = WARP_THREADS / QUAD_LANES;
  static constexpr int COLS_PER_SUBTILE = 8;

  const int t = warpgroup_thread();
  const int warp = t / WARP_THREADS, lane = t % WARP_THREADS;

  // The ``% 4`` comes from the fact that there are 2 elements per pack and
  // 2 packs in row-direction before the pattern repeats (because there are
  // 2 subtiles per warp in row-direction and each holds 1 pack).
  const int row = WARP_ROWS * warp + lane / QUAD_LANES +
                  ROWS_PER_SUBTILE * ((i % 4) / ELEMENTS_PER_PACK);
  // The ``/ 4`` comes from the same reason as described above, it describes
  // the number of elements before the pattern of subtiles repeats.
  const int col = COLS_PER_SUBTILE * (i / 4) +
                  ELEMENTS_PER_PACK * (lane % QUAD_LANES) +
                  i % ELEMENTS_PER_PACK;

  return {row, col};
}

/// Row and column (within a 64 x K-step subtile) of element ``e`` of one
/// K-step of the A fragment of the calling thread. A K-step is 16 halves
/// (``elements == 8``) or 8 tf32 values (``elements == 4``).
template <int elementsK>
__device__ __forceinline__ detail::Coordinate a_coord(int e) {
  static_assert(one_of(elementsK, 8, 4), "f16 or tf32 A fragments");

  // Each quad is given one row per subtile of a subfragment
  static constexpr int ROWS_PER_SUBTILE = WARP_THREADS / QUAD_LANES;

  const int t = warpgroup_thread();
  const int warp = t / WARP_THREADS, lane = t % WARP_THREADS;
  int row, col;
  if constexpr (elementsK == 8) {  // fp16
    static constexpr int COLS_PER_SUBTILE = 8;
    row =
        WARP_ROWS * warp + lane / QUAD_LANES + ROWS_PER_SUBTILE * ((e / 2) % 2);
    col = 2 * (lane % QUAD_LANES) + e % 2 + COLS_PER_SUBTILE * (e / 4);
  } else {
    static constexpr int COLS_PER_SUBTILE = 4;
    row = WARP_ROWS * warp + lane / QUAD_LANES + ROWS_PER_SUBTILE * (e % 2);
    col = lane % QUAD_LANES + COLS_PER_SUBTILE * (e / 2);
  }

  return {row, col};
}

#endif  // __CUDACC__

/// Element offset of (``row``, ``col``) in a K-major tile whose rows are
/// ``sizzle_bytes`` bytes long and swizzled as the memory engine writes them:
/// address bits ``[4, 4 + log2(SpanBytes / 16))`` are XORed with the bits
/// from bit 7 up.
template <int swizzle_bytes, typename T>
__host__ __device__ __forceinline__ int swizzled_offset(int row, int col,
                                                        int row_elements) {
  if (swizzle_bytes == 0) {
    return row * row_elements + col;
  }
  static constexpr auto mask = [&]() constexpr {
    static constexpr auto swizzle = detail::bytes_to_swizzle(swizzle_bytes);
    switch (swizzle) {
      case detail::SwizzleLayout::NO_SWIZZLE:
        return 0;
      case detail::SwizzleLayout::SWIZZLE_32B:
        return 0x10;
      case detail::SwizzleLayout::SWIZZLE_64B:
        return 0x30;
      case detail::SwizzleLayout::SWIZZLE_128B:
        return 0x70;
    }
  }();

  const int bytes = row * swizzle_bytes + col * static_cast<int>(sizeof(T));
  const int swizzled = bytes ^ ((bytes >> 3) & mask);
  return swizzled / static_cast<int>(sizeof(T));
}

#ifdef __CUDACC__

/// The layout type bit of a shared memory matrix descriptor for a swizzle span.
template <int swizzle_bytes>
__device__ __forceinline__ constexpr uint64_t layout_type() {
  static_assert(one_of(swizzle_bytes, 32, 64, 128),
                "wgmma operands need a 32, 64 or 128 byte swizzle");
  return static_cast<uint64_t>(detail::bytes_to_swizzle(swizzle_bytes));
}

/// Shared memory matrix descriptor of a K-major tile at ``smem`` whose rows
/// are one ``SpanBytes`` swizzle span long. Eight rows form a swizzle atom;
/// atoms are stacked densely (stride byte offset ``8 * SpanBytes``). The
/// leading byte offset is unused for swizzled K-major layouts. ``smem`` must
/// lie in an atom aligned to ``8 * SpanBytes`` bytes plus an offset along K
/// within the row (which the hardware swizzles like the memory engine did).
template <int swizzle_bytes>
__device__ __forceinline__ uint64_t make_smem_desc(const void* smem) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  uint64_t desc = 0;
  desc |= static_cast<uint64_t>((addr & 0x3FFFF) >> 4);
  desc |= static_cast<uint64_t>(1) << 16;  // leading byte offset (unused)
  desc |= static_cast<uint64_t>((8 * swizzle_bytes) >> 4) << 32;
  desc |= layout_type<swizzle_bytes>() << 62;
  return desc;
}

/// Order the register and shared memory accesses of the calling thread
/// before the wgmma operations that follow.
__device__ __forceinline__ void fence() {
#ifdef DACE_WGMMA_ENABLED
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}

/// Close the group of the wgmma operations issued since the previous commit.
__device__ __forceinline__ void commit_group() {
#ifdef DACE_WGMMA_ENABLED
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}

/// Wait until at most ``Pending`` committed groups of the warpgroup are
/// in flight.
template <int Pending>
__device__ __forceinline__ void wait_group() {
#ifdef DACE_WGMMA_ENABLED
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(Pending) : "memory");
#endif
}

/// Keep the compiler from moving accesses to the fragment register ``reg``
/// across the asynchronous wgmma operations that read or write it.
__device__ __forceinline__ void fence_operand(float& reg) {
  asm volatile("" : "+f"(reg)::"memory");
}

/// Keep the compiler from moving the definition of the A fragment register
/// ``reg`` past the ``wgmma.fence`` that orders it before the MMA.
__device__ __forceinline__ void fence_operand(uint32_t& reg) {
  asm volatile("" : "+r"(reg)::"memory");
}

/// Make the generic-proxy shared memory writes of the calling thread visible
/// to the async proxy (wgmma reads shared memory operands through it).
__device__ __forceinline__ void fence_proxy_async_shared() {
#ifdef DACE_WGMMA_ENABLED
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}

/// Called where a wgmma instruction would run on an architecture without it.
__device__ __forceinline__ void unsupported() { __trap(); }

#endif  // __CUDACC__

}  // namespace wgmma
}  // namespace cuda
}  // namespace dace

#endif  // __DACE_WGMMA_CUH
