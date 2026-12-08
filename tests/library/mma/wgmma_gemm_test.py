# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A blocked GEMM on the Hopper async path: TMA loads swizzled K tiles, warpgroup MMA accumulates in registers, and
the K loop is multiple-buffered (``pipeline_depth``) with the MMAs waited for only when their slot is reused.

Code generation tests need no GPU. The ``gpu`` tests need compute capability 9.0.
"""

import numpy as np
import pytest

import dace
from dace.libraries.standard import MMA
from tests.library.mma.mma_node_test import IMPLEMENTATIONS, cuda_code, hopper, mma_gemm_sdfg, operands, require_wgmma


@pytest.mark.parametrize("depth", [2, 3])
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_pipelined_code_structure(depth, implementation):
    """Prologue loads, then per main loop iteration: wait for the MMA of the previous one, the slot-reuse barrier,
    the loads into the freed slot, the wait for this tile and the MMA (issued only). Then the epilogue MMAs and one
    wait for all of them before the accumulator is stored."""
    sdfg = mma_gemm_sdfg(depth, name=f"wgmma_gemm_structure_{depth}_{implementation}")
    cuda, frame = cuda_code(sdfg, implementation)
    assert f"__shared__ __align__(1024) dace::float16 a_tile[{depth * 64 * 64}];" in cuda
    assert f"__shared__ __align__(1024) dace::float16 b_tile[{depth * 64 * 64}];" in cuda
    assert frame.count("CU_TENSOR_MAP_SWIZZLE_128B") == 4  # Prologue and main loop, A and B
    assert cuda.count("dace::cuda::tma_load_async_leader<2>") == 4
    assert cuda.count("dace::cuda::mbarrier_wait_parity") == 2
    assert cuda.count("dace::cuda::wgmma::commit_group();") == 2  # Main loop and epilogue
    assert cuda.count("dace::cuda::wgmma::wait_group<0>();") == 2  # Slot reuse and after the epilogue
    assert "fence_proxy_async_shared" not in cuda
    main = cuda.index("dace::cuda::wgmma::wait_group<0>();")
    positions = [
        cuda.index("dace::cuda::mbarrier_init_array"),
        cuda.index("dace::cuda::tma_load_async_leader<2>"),  # Prologue
        main,
        cuda.index("__syncthreads();", main),  # Slot reuse
        cuda.index("dace::cuda::tma_load_async_leader<2>", main),
        cuda.index("dace::cuda::mbarrier_wait_parity", main),
        cuda.index("wgmma.mma_async", main),
        cuda.index("dace::cuda::wgmma::commit_group();", main),
        cuda.index("dace::cuda::wgmma::wait_group<0>();", main + 1),  # After the epilogue
        cuda.index("dace::cuda::mbarrier_inval_array"),
        cuda.index("dace::cuda::wgmma::acc_coord"),
    ]
    assert positions == sorted(positions)


def test_unpipelined_waits_in_loop():
    """Without multiple buffering, the MMA is waited for in the loop iteration that issued it."""
    sdfg = mma_gemm_sdfg(0, name="wgmma_gemm_unpipelined")
    cuda, _ = cuda_code(sdfg)
    assert cuda.count("dace::cuda::wgmma::commit_group();") == 1
    assert cuda.count("dace::cuda::wgmma::wait_group<0>();") == 1
    assert cuda.index("dace::cuda::wgmma::commit_group();") < cuda.index("dace::cuda::wgmma::wait_group<0>();")


def test_pure_needs_no_mma_wait():
    sdfg = mma_gemm_sdfg(2, implementation="pure", name="mma_gemm_pure_structure")
    for node in (n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, MMA)):
        node.swizzle_a = node.swizzle_b = None
    cuda, _ = cuda_code(sdfg)
    assert "wait_group" not in cuda and "wgmma.mma_async" not in cuda


@pytest.mark.gpu
@pytest.mark.parametrize("depth", [0, 2, 3])
@pytest.mark.parametrize("K", [64, 128, 192, 640, 104])
def test_gemm(depth, K):
    """Blocked GEMM over several K tiles (fewer, as many and more than the pipeline depth, and a partial last tile
    that TMA zero-fills), with partial tiles at the M and N edges."""
    cp = require_wgmma()
    sdfg = mma_gemm_sdfg(depth, name=f"wgmma_gemm_{depth}")
    M, N = 200, 136
    a, bt, expected = operands(cp, M, N, K, dace.float16)
    c = cp.zeros((M, N), dtype=cp.float32)
    with hopper():
        sdfg(A=a, Bt=bt, C=c, M=M, N=N, K=K)
    np.testing.assert_array_equal(cp.asnumpy(c), expected)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "bm, bn, bk, dtype, warpgroups",
    [
        (128, 128, 64, dace.float16, 2),
        (128, 64, 32, dace.float16, 1),
        (64, 128, 32, dace.float32, 1),
        (128, 64, 16, dace.float32, 2),
    ],
)
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_gemm_shapes(bm, bn, bk, dtype, warpgroups, implementation):
    cp = require_wgmma()
    sdfg = mma_gemm_sdfg(
        2, bm, bn, bk, dtype, warpgroups, name=f"wgmma_gemm_{bm}x{bn}x{bk}_{dtype.to_string()}_{implementation}"
    )
    M, N, K = 3 * bm - 8, 2 * bn + 8, 7 * bk
    a, bt, expected = operands(cp, M, N, K, dtype)
    c = cp.zeros((M, N), dtype=cp.float32)
    with hopper(implementation):
        sdfg(A=a, Bt=bt, C=c, M=M, N=N, K=K)
    np.testing.assert_array_equal(cp.asnumpy(c), expected)


if __name__ == "__main__":
    for impl in IMPLEMENTATIONS:
        test_pipelined_code_structure(2, impl)
    test_unpipelined_waits_in_loop()
    test_pure_needs_no_mma_wait()
    test_gemm(2, 640)
    test_gemm(3, 104)
    test_gemm_shapes(128, 128, 64, dace.float16, 2, "experimental")
