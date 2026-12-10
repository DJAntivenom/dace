# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The first target of warp specialization end to end: a blocked GEMM whose K loop is marked, lowered to one TMA
producer warpgroup and two ``wgmma`` consumer warpgroups (384 threads).

Code generation tests need no GPU. The compile test needs ``nvcc`` with ``sm_90a``, and checks the machine code for
local memory instructions, which the SDFG estimate of the register budgets cannot rule out. The ``gpu`` test needs
compute capability 9.0.
"""

import os
import re
import shutil
import subprocess

import numpy as np
import pytest

import dace
from tests.library.mma.mma_node_test import cuda_code, hopper, mma_gemm_sdfg, operands, require_wgmma


def _gemm(name: str, depth: int = 2, bn: int = 256) -> dace.SDFG:
    return mma_gemm_sdfg(depth, bm=128, bn=bn, warpgroups=3, warp_specialize=True, name=name)


def _nvcc() -> str | None:
    found = shutil.which("nvcc")
    if found is None and os.path.exists("/usr/local/cuda/bin/nvcc"):
        found = "/usr/local/cuda/bin/nvcc"
    return found


@pytest.mark.new_gpu_codegen_only
def test_code_structure():
    cuda, _ = cuda_code(_gemm("ws_gemm_structure"))
    assert "__maxnreg__(168)" in cuda
    assert "dace::cuda::linear_thread_index<384, 1, 1>() / 32" in cuda
    producer = cuda.index("if (((0 <= __dace_warp) && (__dace_warp < 4)))")
    consumer = cuda.index("} else if (((4 <= __dace_warp) && (__dace_warp < 12)))")
    end = cuda.index("dace::cuda::mbarrier_inval_array", consumer)
    positions = [
        cuda.index("dace::cuda::mbarrier_init_array(ktiles_full_bar, 2, 2);"),
        cuda.index("dace::cuda::mbarrier_init_array(ktiles_empty_bar, 2, 2);"),
        producer,
        cuda.index("setmaxnreg_dec<40>();", producer),
        cuda.index("dace::cuda::mbarrier_wait_parity((ktiles_empty_bar", producer),
        cuda.index("dace::cuda::tma_load_async_leader<2>", producer),
        cuda.index("setmaxnreg_inc<168>();", producer),
        consumer,
        cuda.index("setmaxnreg_inc<232>();", consumer),
        cuda.index("dace::cuda::mbarrier_wait_parity((ktiles_full_bar", consumer),
        cuda.index("wgmma.mma_async", consumer),
        cuda.index("dace::cuda::wgmma::wait_group<0>();", consumer),
        cuda.index("named_barrier_sync<1, 128>", consumer),
        cuda.index("dace::cuda::mbarrier_arrive(ktiles_empty_bar", consumer),
        cuda.index("setmaxnreg_dec<168>();", consumer),
        cuda.index("__syncthreads();", consumer),
        end,
    ]
    assert positions == sorted(positions)
    # Only the warps of a branch reach it: no block barriers inside
    assert "__syncthreads" not in cuda[producer : cuda.index("__syncthreads();", consumer)]
    # The MMAs act on the consumer warpgroups only
    assert "dace::cuda::wgmma::warpgroup_index() - 1;" in cuda


def test_legacy_backend_is_rejected():
    with pytest.raises(ValueError, match="only the experimental CUDA backend"):
        cuda_code(_gemm("ws_gemm_legacy"), "legacy")


@pytest.mark.new_gpu_codegen_only
def test_compiles_without_local_memory(tmp_path):
    nvcc = _nvcc()
    if nvcc is None:
        pytest.skip("nvcc is not available")
    cuda, _ = cuda_code(_gemm("ws_gemm_compile"))
    source = tmp_path / "ws_gemm.cu"
    source.write_text(cuda)
    obj = tmp_path / "ws_gemm.o"
    include = os.path.join(os.path.dirname(dace.__file__), "runtime", "include")
    build = subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-arch=sm_90a",
            "--expt-relaxed-constexpr",
            f"-I{include}",
            "-Xptxas",
            "-v",
            "-c",
            str(source),
            "-o",
            str(obj),
        ],
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, build.stderr
    cuobjdump = os.path.join(os.path.dirname(nvcc), "cuobjdump")
    sass = subprocess.run([cuobjdump, "-sass", str(obj)], capture_output=True, text=True, check=True).stdout
    assert re.search(r"USETMAXREG\.DEALLOC\.CTAPOOL 0x28", sass)  # The producer's 40 registers
    assert re.search(r"USETMAXREG\.TRY_ALLOC\.CTAPOOL UP\d+, 0xe8", sass)  # The consumers' 232
    local = re.findall(r"\b(?:STL|LDL)\b", sass)
    assert not local, f"{len(local)} local memory instructions:\n{build.stderr}"


@pytest.mark.gpu
@pytest.mark.new_gpu_codegen_only
@pytest.mark.parametrize("depth", [2, 3])
@pytest.mark.parametrize("K", [64, 128, 640, 104])
def test_gemm(depth, K):
    """Fewer, as many and more K tiles than slots, and a partial last tile; partial tiles at the M and N edges."""
    cp = require_wgmma()
    # The planner does not reuse shared memory: the ring of ``depth`` stages (``(bm + bn) * 64 * 2`` bytes each) and the
    # ``bm x bn`` fp32 tile of C must fit in the 227 KiB of a thread-block together. That holds for 256 columns at depth
    # 2 (96 + 128 KiB) but not at depth 3 (144 + 128 KiB), which uses 128 columns (96 + 64 KiB).
    sdfg = _gemm(f"ws_gemm_{depth}_{K}", depth, bn=256 if depth == 2 else 128)
    M, N = 200, 300
    a, bt, expected = operands(cp, M, N, K, dace.float16)
    c = cp.zeros((M, N), dtype=cp.float32)
    with hopper():
        sdfg(A=a, Bt=bt, C=c, M=M, N=N, K=K)
    np.testing.assert_array_equal(cp.asnumpy(c), expected)


if __name__ == "__main__":
    test_code_structure()
    test_legacy_backend_is_rejected()
    # test_compiles_without_local_memory needs pytest's tmp_path, and test_gemm a GPU
