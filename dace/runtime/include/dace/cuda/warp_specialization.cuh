// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// Helpers for warp-specialized regions (see doc/design/warp_specialization.md):
// register budgets per warpgroup (``setmaxnreg``) and barriers over parts of
// the thread block. Included through the ``WarpSpecialization`` environment.
#ifndef __DACE_WARP_SPECIALIZATION_CUH
#define __DACE_WARP_SPECIALIZATION_CUH

#include <cuda_runtime.h>

#include "cudacommon.cuh"

// setmaxnreg only exists on architecture-specific targets (sm_90a, sm_100a).
#if defined(__CUDA_ARCH__) && \
    (defined(__CUDA_ARCH_FEAT_SM90_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
#define DACE_SETMAXNREG_ENABLED 1
#endif

namespace dace {
namespace cuda {
namespace warp_specialization {

/// Number of threads in a warpgroup
static constexpr int WARPGROUP_THREADS = 128;

#ifdef __CUDACC__

/// Index of the warpgroup of the calling thread within the block.
__device__ __forceinline__ int warpgroup_index() {
  return linear_thread_index() / WARPGROUP_THREADS;
}

/// Index of the calling thread within its warpgroup.
__device__ __forceinline__ int warpgroup_thread() {
  return linear_thread_index() % WARPGROUP_THREADS;
}

/// Raise the register count of the calling warpgroup to ``Registers`` (a
/// multiple of 8 from 24 to 256). Waits until the block's pool holds enough.
/// Every thread of the warpgroup must call it.
template <int Registers>
__device__ __forceinline__ void setmaxnreg_inc() {
  static_assert(Registers >= 24 && Registers <= 256 && Registers % 8 == 0,
                "setmaxnreg takes a multiple of 8 from 24 to 256");
#ifdef DACE_SETMAXNREG_ENABLED
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Registers));
#endif
}

/// Lower the register count of the calling warpgroup to ``Registers``,
/// releasing the rest to the block's pool. Every thread of the warpgroup must
/// call it.
template <int Registers>
__device__ __forceinline__ void setmaxnreg_dec() {
  static_assert(Registers >= 24 && Registers <= 256 && Registers % 8 == 0,
                "setmaxnreg takes a multiple of 8 from 24 to 256");
#ifdef DACE_SETMAXNREG_ENABLED
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Registers));
#endif
}

/// Synchronize ``Threads`` threads (a multiple of the warp size) on named
/// barrier ``Id`` (1 to 15; 0 is ``__syncthreads``). Uses ``barrier.sync``
/// without ``.aligned``, which may be executed in conditional code that not
/// every thread of the block reaches.
template <int Id, int Threads>
__device__ __forceinline__ void named_barrier_sync() {
  static_assert(Id > 0 && Id < 16, "named barrier IDs are 1 to 15");
  static_assert(Threads > 0 && Threads % 32 == 0,
                "a named barrier counts whole warps");
  asm volatile("barrier.sync %0, %1;\n" ::"n"(Id), "n"(Threads) : "memory");
}

#endif  // __CUDACC__

}  // namespace warp_specialization
}  // namespace cuda
}  // namespace dace

#endif  // __DACE_WARP_SPECIALIZATION_CUH
